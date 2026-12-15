//! `pcai-tb fabric discover`: key-verified link observations from this host.
//!
//! [`plan_routes`](super::plan_routes) ranks routes from the inventory plus observations; this module
//! makes the observations. From one host it probes every other inventory host over each route that applies
//! at the location:
//!
//! - the LAN kinds and the tailnet, at their declared addresses;
//! - USB4, at the target's address on a cable between the two hosts (the pairwise /30 both ends derive from
//!   their names), when this host has a live USB4 interface. A cable nobody declared is found this way.
//!
//! Each probe opens TCP to the SSH port and reads the host key ([`probe_host_key`]), with the same code as
//! `pcai-tb connect`, not the ssh client. A hop is `up` when a key was read and `down` otherwise. The key is
//! judged against the inventory's `hostKeyFingerprints` or, failing those, the `known_hosts` pins for the
//! host's alias. Every probe is bounded by `--timeout-ms`. Run it on each host and give every file to
//! `fabric routes --links`: relays need the relay's own view of its cables.
//!
//! [`probe_host_key`]: crate::ssh_wire::probe_host_key

use super::{applies, KeyCheck, LinkObservation, LinkState, PlanError};
use crate::identity::compute_commutative_pairwise_ipv4;
use crate::inventory::{Host, HostStatus, Inventory, Location, PeerLinkKind, Route, RouteKind};
use crate::known_hosts::{verdict, KeyVerdict, PinnedKeys};
use crate::ssh_connect::{BoxFuture, Dialer, Usb4Interface};
use crate::ssh_wire::{host_key_algorithms_for, HostKeyProbe, ProbeError};
use std::collections::{BTreeMap, HashSet};
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

/// The SSH port used when a route names none.
const SSH_PORT: u16 = 22;

/// Host key types asked for when nothing is pinned or the inventory's fingerprints govern, best first:
/// every host key type the shared probe can name ([`host_key_algorithms_for`]).
const ALL_KEY_TYPES: [&str; 5] = [
    "ssh-ed25519",
    "ecdsa-sha2-nistp256",
    "ecdsa-sha2-nistp384",
    "ecdsa-sha2-nistp521",
    "ssh-rsa",
];

/// Delay between starting attempts at successive addresses of one name, as `connect` staggers them
/// (RFC 8305 "Connection Attempt Delay"), so a black-holed first answer cannot use up the probe budget.
const ADDRESS_STAGGER: Duration = Duration::from_millis(250);

/// One probe: reach `to` over `kind` at `address:port`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Probe {
    /// Canonical inventory name of the host probed.
    pub to: String,
    pub kind: RouteKind,
    /// A DNS name or an address literal.
    pub address: String,
    pub port: u16,
    /// Set when the hop is known to be absent without dialling (a declared USB4 link whose /30 is not on
    /// this host's live USB4 interfaces); the observation is `down` with this reason.
    pub absent: Option<String>,
}

/// Note on a declared USB4 link that has no cable here now.
pub const NO_CABLE_NOTE: &str = "declared, but this host's end of the USB4 /30 is not on a live USB4 interface";

/// Note on a USB4 /30 whose end is on a live USB4 interface here while the OS routes the peer's end out
/// another interface, so a probe would not cross the cable.
pub const NOT_OVER_CABLE_NOTE: &str =
    "this host's end of the USB4 /30 is on a live USB4 interface, but the OS routes the peer's end elsewhere";

/// Resolves a name or literal. Production uses the system resolver; tests use fakes.
pub trait Resolve: Send + Sync + 'static {
    fn resolve(&self, host: String, port: u16) -> BoxFuture<Vec<SocketAddr>>;
}

/// The system resolver.
pub struct SystemResolve;

impl Resolve for SystemResolve {
    fn resolve(&self, host: String, port: u16) -> BoxFuture<Vec<SocketAddr>> {
        Box::pin(async move {
            tokio::net::lookup_host((host.as_str(), port))
                .await
                .map(Iterator::collect)
                .unwrap_or_default()
        })
    }
}

/// What a host's key is checked against.
#[derive(Debug, Clone, Default)]
pub struct HostPins {
    /// `hostKeyFingerprints` from the inventory.
    pub fingerprints: Vec<String>,
    /// `known_hosts` pins for the host's alias.
    pub known: PinnedKeys,
}

impl HostPins {
    /// Host-key algorithms to offer first. The inventory's fingerprints govern when it lists any, and they
    /// carry no key type, so every type is offered: a stale known_hosts entry of another type must not narrow
    /// the negotiation away from the pinned key.
    fn algorithms(&self) -> Vec<String> {
        let types = self.known.key_types();
        if types.is_empty() || !self.fingerprints.is_empty() {
            let all: Vec<String> = ALL_KEY_TYPES.iter().map(|s| (*s).to_string()).collect();
            host_key_algorithms_for(&all)
        } else {
            host_key_algorithms_for(&types)
        }
    }

    fn check(&self, probe: &HostKeyProbe) -> KeyCheck {
        if !self.fingerprints.is_empty() {
            let fp = probe.fingerprint();
            return if self.fingerprints.contains(&fp) {
                KeyCheck::Match
            } else {
                KeyCheck::Mismatch
            };
        }
        match verdict(&self.known, &probe.key_blob) {
            KeyVerdict::Match => KeyCheck::Match,
            // A revoked key is never acceptable, whichever host's line revoked it.
            KeyVerdict::Revoked => KeyCheck::Mismatch,
            // `known_hosts` revocations are global, so an unrelated `@revoked` line must not turn an alias with no
            // pin into a mismatch; only an alias that is pinned can see a different key.
            KeyVerdict::Mismatch if self.known.alias_pinned => KeyCheck::Mismatch,
            KeyVerdict::Mismatch => KeyCheck::Unpinned,
        }
    }
}

/// The SSH port to probe `host` on over `route` (of `kind`), or `None` when its SSH service does not allow
/// that kind. The route's own `services.ssh` replaces the host's when it sets one; the port is that
/// service's primary port, else 22.
pub(super) fn ssh_port(host: &Host, route: Option<&Route>, kind: RouteKind) -> Option<u16> {
    let ssh = route
        .and_then(|r| r.services.as_ref())
        .and_then(|s| s.ssh.as_ref())
        .or(host.services.ssh.as_ref());
    if ssh.is_some_and(|s| !s.via.is_empty() && !s.via.contains(&kind)) {
        return None;
    }
    Some(ssh.and_then(|s| s.ports.first().copied()).unwrap_or(SSH_PORT))
}

/// The probes from `origin` at `location`, sorted by host and kind, each to the SSH port that applies to
/// the route (see [`ssh_port`]) and only over the kinds that SSH service allows.
///
/// USB4 is probed at the target's end of the pairwise /30 only when this host's end of that /30 is in
/// `usb4_local`, the addresses on its live USB4 interfaces (a cable to the target puts it there), and
/// `egress_source` says the OS sends to the target's end from it. Without those checks, a /30 reachable
/// over a routed or transit path would be recorded as a cable. When this host's end is there but the OS
/// routes the target's end elsewhere, USB4 is recorded down without a dial (see [`NOT_OVER_CABLE_NOTE`]). The target's
/// own USB4 route, if it declares one, must also apply at the location. A `usb4` peer link between the
/// two hosts whose /30 is not there is recorded down without a dial (see [`NO_CABLE_NOTE`]).
///
/// `usb4_local` is `None` when USB4 was not measured (`--no-usb4`, or the live interfaces could not be
/// read, see [`usb4_local_addresses`]): then nothing about USB4 is planned, because "not measured" must not
/// read as "down". `Some` of an empty set is a measurement: every cable is unplugged.
///
/// # Errors
/// [`PlanError::UnknownHost`] when `origin` or `only` is not in the inventory.
pub fn probe_plan(
    inv: &Inventory,
    origin: &str,
    location: Location,
    usb4_local: Option<&HashSet<IpAddr>>,
    only: Option<&str>,
    egress_source: &dyn Fn(IpAddr) -> Option<IpAddr>,
) -> Result<Vec<Probe>, PlanError> {
    let origin = inv
        .find_host(origin)
        .ok_or_else(|| PlanError::UnknownHost(origin.to_string()))?
        .name
        .to_ascii_lowercase();
    let only = match only {
        Some(o) => Some(
            inv.find_host(o)
                .ok_or_else(|| PlanError::UnknownHost(o.to_string()))?
                .name
                .to_ascii_lowercase(),
        ),
        None => None,
    };
    let mut out = Vec::new();
    for host in &inv.hosts {
        let to = host.name.to_ascii_lowercase();
        if to == origin || only.as_ref().is_some_and(|o| *o != to) || matches!(host.status, Some(HostStatus::Retiring))
        {
            continue;
        }
        for r in &host.routes {
            let probed_kind = r.kind.is_lan_family() || r.kind == RouteKind::Tailnet;
            if !probed_kind || !applies(&r.locations, location) {
                continue;
            }
            let Some(port) = ssh_port(host, Some(r), r.kind) else {
                continue;
            };
            if let Some(address) = r.address.as_deref().map(str::trim).filter(|a| !a.is_empty()) {
                out.push(Probe {
                    to: to.clone(),
                    kind: r.kind,
                    address: address.to_string(),
                    port,
                    absent: None,
                });
            }
        }
        let usb4_declared: Vec<_> = host.routes.iter().filter(|r| r.kind == RouteKind::Usb4).collect();
        let usb4_route = usb4_declared.iter().copied().find(|r| applies(&r.locations, location));
        let usb4_port = if usb4_declared.is_empty() || usb4_route.is_some() {
            ssh_port(host, usb4_route, RouteKind::Usb4)
        } else {
            None
        };
        if let (Some(usb4_local), Some(port)) = (usb4_local, usb4_port) {
            let pair = compute_commutative_pairwise_ipv4(&origin, &to).ok();
            let local_end = pair
                .as_ref()
                .and_then(|p| p.local_ipv4_address.parse::<IpAddr>().ok())
                .filter(|local| usb4_local.contains(local));
            let peer_end = pair.as_ref().and_then(|p| p.peer_ipv4_address.parse::<IpAddr>().ok());
            // Holding this host's end is not enough: the OS must also send to the peer's end from it, or a
            // more specific LAN or VPN route would carry the probe and record another path as the cable.
            let routed_elsewhere = local_end.is_some() && peer_end.and_then(egress_source) != local_end;
            let cabled = local_end.is_some() && !routed_elsewhere;
            // A USB4 peer link the inventory declares between these two hosts, with no cable here, is
            // recorded down so the planner does not rank it on trust. A `usb4` route on the target names
            // no peer, so it alone does not declare a cable to this host.
            let declared = inv.peer_links.iter().any(|l| {
                let end = |n: &str| inv.find_host(n).map(|h| h.name.to_ascii_lowercase());
                let (a, b) = (end(&l.a), end(&l.b));
                l.kind == PeerLinkKind::Usb4
                    && ((a.as_deref() == Some(origin.as_str()) && b.as_deref() == Some(to.as_str()))
                        || (a.as_deref() == Some(to.as_str()) && b.as_deref() == Some(origin.as_str())))
            });
            if let Some(pair) = pair.filter(|_| cabled || declared || routed_elsewhere) {
                out.push(Probe {
                    to: to.clone(),
                    kind: RouteKind::Usb4,
                    address: pair.peer_ipv4_address,
                    port,
                    absent: if cabled {
                        None
                    } else if routed_elsewhere {
                        Some(NOT_OVER_CABLE_NOTE.to_string())
                    } else {
                        Some(NO_CABLE_NOTE.to_string())
                    },
                });
            }
        }
    }
    out.sort_by(|a, b| (&a.to, a.kind.as_str(), &a.address).cmp(&(&b.to, b.kind.as_str(), &b.address)));
    out.dedup();
    Ok(out)
}

/// The `usb4_local` argument of [`probe_plan`] from what was measured. Three cases stay distinct:
///
/// - USB4 discovery disabled (`--no-usb4`): `None`, nothing is read or recorded about USB4;
/// - the interfaces could not be read (`live` is `None`): `None`, "not measured" must not read as "down";
/// - the interfaces were read and none is up (`Some(empty)`): `Some(empty set)`, so a declared USB4 link is
///   recorded down (its cable is unplugged) instead of staying selectable.
///
/// `read` is called only when discovery is enabled.
pub fn usb4_local_addresses(
    enabled: bool,
    read: impl FnOnce() -> Option<Vec<Usb4Interface>>,
) -> Option<HashSet<IpAddr>> {
    if !enabled {
        return None;
    }
    read().map(|live| live.into_iter().flat_map(|i| i.addresses).collect())
}

/// Runs the probes concurrently, each bounded by `timeout`, and returns one observation per probe.
/// `pins` maps a canonical host name to its pins; a host missing from it is judged `unpinned`.
pub async fn observe<D: Dialer, R: Resolve>(
    dialer: Arc<D>,
    resolver: Arc<R>,
    origin: &str,
    probes: Vec<Probe>,
    pins: &BTreeMap<String, HostPins>,
    timeout: Duration,
    observed_at_utc: &str,
) -> Vec<LinkObservation> {
    let mut tasks = tokio::task::JoinSet::new();
    for (i, probe) in probes.into_iter().enumerate() {
        let host_pins = Arc::new(pins.get(&probe.to).cloned().unwrap_or_default());
        let dialer = Arc::clone(&dialer);
        let resolver = Arc::clone(&resolver);
        tasks.spawn(async move {
            if let Some(why) = probe.absent.clone() {
                return (i, probe, LinkState::Down, None, None, Some(why));
            }
            let result = tokio::time::timeout(timeout, probe_one(dialer, resolver, &probe, &host_pins, timeout)).await;
            let (state, fingerprint, key_check, notes) = match result {
                Ok(Ok(found)) => (
                    LinkState::Up,
                    Some(found.fingerprint()),
                    Some(host_pins.check(&found)),
                    None,
                ),
                Ok(Err(why)) => (LinkState::Down, None, None, Some(why)),
                Err(_) => (
                    LinkState::Down,
                    None,
                    None,
                    Some(format!("no host key within {} ms", timeout.as_millis())),
                ),
            };
            (i, probe, state, fingerprint, key_check, notes)
        });
    }
    let mut done = Vec::new();
    while let Some(joined) = tasks.join_next().await {
        if let Ok(item) = joined {
            done.push(item);
        }
    }
    done.sort_by_key(|item| item.0);
    done.into_iter()
        .map(|(_, probe, state, fingerprint, key_check, notes)| LinkObservation {
            from: origin.to_string(),
            to: probe.to,
            kind: probe.kind,
            address: Some(probe.address),
            port: Some(probe.port),
            state,
            fingerprint,
            key_check,
            observed_at_utc: Some(observed_at_utc.to_string()),
            notes,
        })
        .collect()
}

async fn probe_one<D: Dialer, R: Resolve>(
    dialer: Arc<D>,
    resolver: Arc<R>,
    probe: &Probe,
    pins: &HostPins,
    budget: Duration,
) -> Result<HostKeyProbe, String> {
    let addrs = resolver.resolve(probe.address.clone(), probe.port).await;
    if addrs.is_empty() {
        return Err(format!("{} did not resolve", probe.address));
    }
    // Race the first four answers, each started ADDRESS_STAGGER after the previous one. A key that matches
    // the pins wins at once; a mismatching key is kept and returned only when no address matches, so a
    // stale record pointing at another host cannot hide the right one. Each attempt ends by nine tenths
    // of the budget, so a black-holed answer cannot outlast the probe and drop a mismatch already found.
    let attempts_end = budget.saturating_sub(budget / 10);
    let mut attempts = tokio::task::JoinSet::new();
    for (n, addr) in addrs.into_iter().take(4).enumerate() {
        let dialer = Arc::clone(&dialer);
        let pins = pins.clone();
        let delay = ADDRESS_STAGGER * u32::try_from(n).unwrap_or(u32::MAX);
        attempts.spawn(async move {
            // The stagger delay counts against the deadline too, so a late start cannot outlast the probe.
            let attempt = async {
                tokio::time::sleep(delay).await;
                probe_addr(&*dialer, addr, &pins).await.map_err(|e| e.to_string())
            };
            let result = match tokio::time::timeout(attempts_end, attempt).await {
                Ok(r) => r,
                Err(_) => Err(format!(
                    "no host key within {} ms from {addr}",
                    attempts_end.as_millis()
                )),
            };
            (n, result)
        });
    }
    let mut mismatched: Option<(usize, HostKeyProbe)> = None;
    let mut errors: Vec<(usize, String)> = Vec::new();
    while let Some(joined) = attempts.join_next().await {
        match joined {
            Ok((_, Ok(found))) if pins.check(&found) != KeyCheck::Mismatch => {
                attempts.abort_all();
                return Ok(found);
            }
            Ok((n, Ok(found))) => {
                if mismatched.as_ref().is_none_or(|(m, _)| n < *m) {
                    mismatched = Some((n, found));
                }
            }
            Ok((n, Err(e))) => errors.push((n, e)),
            Err(_) => {}
        }
    }
    if let Some((_, found)) = mismatched {
        return Ok(found);
    }
    errors.sort();
    Err(errors
        .pop()
        .map(|(_, e)| e)
        .unwrap_or_else(|| "every probe task failed".to_string()))
}

/// Reads `addr`'s host key. The server picks one of the offered algorithms, so when the inventory pins
/// fingerprints and the key it chose is not among them, each other key type is asked for in turn: a host
/// with an ed25519 and an RSA key, pinned by its RSA fingerprint, is still found. The first key read is
/// returned when none matches, so the observation records the mismatch.
async fn probe_addr<D: Dialer>(dialer: &D, addr: SocketAddr, pins: &HostPins) -> Result<HostKeyProbe, ProbeError> {
    let first = dialer.probe(addr, pins.algorithms()).await?;
    if pins.fingerprints.is_empty() || pins.fingerprints.contains(&first.fingerprint()) {
        return Ok(first);
    }
    // RSA keys negotiate as `rsa-sha2-*`; the key type is `ssh-rsa`.
    let first_type = if first.algorithm.starts_with("rsa-sha2-") {
        "ssh-rsa"
    } else {
        first.algorithm.as_str()
    };
    for key_type in ALL_KEY_TYPES.iter().filter(|t| **t != first_type) {
        let only = host_key_algorithms_for(&[(*key_type).to_string()]);
        if let Ok(found) = dialer.probe(addr, only).await {
            if pins.fingerprints.contains(&found.fingerprint()) {
                return Ok(found);
            }
        }
    }
    Ok(first)
}

#[cfg(test)]
mod tests;
