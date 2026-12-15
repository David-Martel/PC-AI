//! Multi-hop fleet route graph, `pcai-tb fabric routes`.
//!
//! For one origin host this lists every way to reach each other inventory host and ranks them:
//!
//! - **Direct routes**: the target's own inventory routes (LAN kinds, tailnet, tunnel), plus USB4 when a
//!   cabled link joins origin and target. A USB4 link counts when the inventory declares it
//!   (`peerLinks`) or a link observation reports it up, so a newly cabled pair is found without a hand
//!   edit.
//! - **Relay routes**: one hop to another fleet host, then from that host to the target (an `ssh -W`
//!   hop, the same thing ProxyJump does). Explicit `jump` routes in the inventory are always listed.
//!   Inferred relays are listed only when at least one of their two hops is a cabled USB4 link: a relay
//!   that uses only LAN or tailnet hops is never better than the origin's own LAN or tailnet path. The
//!   relay's first hop is never the tailnet, and relays are one hop deep.
//!
//! Routes are ranked by the inventory's route order for the location (owner ruling 2026-12-10: at home
//! USB4, the same-segment LAN, the routed LAN, a jump host, the tailnet last; away USB4, the tailnet,
//! then a jump host). Relays take the `jump` position and among themselves prefer a USB4 second hop.
//!
//! Live state arrives as link observations (`pcai.fabric-links/1`): a hop observed down, or a hop whose
//! observed host key does not match the target's pins, is kept in the report with its reason but is
//! never selected. A route nothing contradicts stays selectable; whether a key was actually seen is
//! reported per route (`verified`).
//!
//! Pure: this module never touches the network; [`discover`] makes the observations it reads.
//! Design: `docs/networking/fabric-routes.md`.

pub mod cli;
pub mod discover;

use crate::inventory::{canonical_address, Host, HostStatus, Inventory, Location, PeerLinkKind, RouteKind};
use serde::{Deserialize, Serialize};

/// Schema of a link observation file.
pub const LINKS_SCHEMA: &str = "pcai.fabric-links/1";
/// Schema of the `fabric routes` report.
pub const ROUTES_SCHEMA: &str = "pcai.fabric-routes/1";

/// Whether an observed hop worked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LinkState {
    Up,
    Down,
}

/// What the prober concluded about the host key the far end presented.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum KeyCheck {
    /// The key matched the pin for the far end's host-key alias.
    Match,
    /// The key did not match: the hop reaches a different machine, or an impostor.
    Mismatch,
    /// No key is pinned for the far end, so the prober could not judge.
    Unpinned,
}

/// One observed hop: `from` reached, or failed to reach, `to` over `kind`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct LinkObservation {
    /// Host the probe ran on (name or alias).
    pub from: String,
    /// Host probed (name or alias).
    pub to: String,
    /// Route kind of the hop.
    pub kind: RouteKind,
    /// The address probed, as the inventory route names it. When set, the observation applies only to hops
    /// at that address, so one failed address of several does not block the others.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub address: Option<String>,
    /// The SSH port probed. When set, the observation applies only to hops that dial that port, so a closed
    /// port on one route does not block another route to the same address on a different port.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port: Option<u16>,
    /// Whether the hop answered.
    pub state: LinkState,
    /// SHA-256 fingerprint (OpenSSH form) the far end presented, when one was read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<String>,
    /// The prober's own verdict against its known_hosts pins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_check: Option<KeyCheck>,
    /// RFC 3339 time of the probe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_at_utc: Option<String>,
    /// Free-form notes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

/// A link observation file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct LinkSet {
    /// Must be [`LINKS_SCHEMA`].
    pub schema: String,
    /// The hops.
    pub links: Vec<LinkObservation>,
}

/// Where a hop came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum HopSource {
    /// A route of the target in the inventory.
    InventoryRoute,
    /// A USB4 link declared in the inventory's `peerLinks`.
    PeerLink,
    /// A USB4 link reported up by an observation and not declared in the inventory.
    ObservedLink,
}

/// One hop of a route.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Hop {
    pub from: String,
    pub to: String,
    pub kind: RouteKind,
    /// What `from` dials. `None` for USB4: the address is found at connect time on the live interface
    /// (link-local, ULA or the pairwise /30 derived from the two host names).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub address: Option<String>,
    /// The SSH port `from` dials for a LAN-family or tailnet hop (the route's own service port, else the
    /// host's, else 22); `None` for other kinds. It only matches observations and is not in the report.
    #[serde(skip)]
    pub port: Option<u16>,
    pub source: HopSource,
}

/// Why a route can or cannot be selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RouteStatus {
    /// Nothing observed contradicts the route.
    Viable,
    /// An observation reports one of its hops down.
    LinkDown,
    /// An observation saw a host key on one of its hops that does not match the pins.
    KeyMismatch,
}

/// One ranked route to a target.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RankedRoute {
    /// 1-based position after ranking.
    pub rank: usize,
    /// `relay` for a route through another host, else the kind of the single hop.
    pub class: String,
    /// The relay host, for relay routes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub via: Option<String>,
    pub hops: Vec<Hop>,
    pub status: RouteStatus,
    /// True when an observation saw the pinned key on every hop.
    pub verified: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Every route from the origin to one target.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TargetRoutes {
    pub host: String,
    pub host_key_alias: String,
    /// Rank of the first viable route.
    pub selected: Option<usize>,
    pub routes: Vec<RankedRoute>,
}

/// A difference between the inventory's declared USB4 links and the observations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LinkDrift {
    pub a: String,
    pub b: String,
    /// `observed-not-declared` or `declared-observed-down`.
    pub issue: String,
}

/// The `fabric routes` report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RoutesReport {
    pub schema: &'static str,
    pub origin: String,
    pub location: Location,
    pub targets: Vec<TargetRoutes>,
    pub link_drift: Vec<LinkDrift>,
}

/// Errors that stop planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanError {
    UnknownHost(String),
    BadLocation,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownHost(h) => write!(f, "host '{h}' is not in the inventory"),
            Self::BadLocation => write!(f, "location must be home or away"),
        }
    }
}

impl std::error::Error for PlanError {}

/// Sort key of a route: order position, then second-hop position (0 for direct routes), then first-hop
/// position (the route priority for direct routes), then the relay name.
type RankKey = (usize, usize, usize, String);

struct Graph<'a> {
    inv: &'a Inventory,
    location: Location,
    order: &'a [RouteKind],
    /// Observations with canonical host names.
    links: Vec<LinkObservation>,
    /// USB4 adjacency: (low, high) canonical names, with where it came from.
    usb4: Vec<(String, String, HopSource)>,
}

fn canonical(inv: &Inventory, name: &str) -> Option<String> {
    inv.find_host(name).map(|h| h.name.to_ascii_lowercase())
}

fn pair(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

fn applies(locations: &[Location], at: Location) -> bool {
    locations.iter().any(|l| *l == Location::Any || *l == at)
}

impl<'a> Graph<'a> {
    fn new(inv: &'a Inventory, location: Location, observations: &[LinkObservation]) -> Self {
        let order = match location {
            Location::Away => inv.policy.route_order_default.away.as_slice(),
            _ => inv.policy.route_order_default.home.as_slice(),
        };
        let links: Vec<LinkObservation> = observations
            .iter()
            .filter_map(|o| {
                let from = canonical(inv, &o.from)?;
                let to = canonical(inv, &o.to)?;
                Some(LinkObservation { from, to, ..o.clone() })
            })
            .collect();
        let mut usb4: Vec<(String, String, HopSource)> = Vec::new();
        for l in &inv.peer_links {
            if l.kind != PeerLinkKind::Usb4 {
                continue;
            }
            if let (Some(a), Some(b)) = (canonical(inv, &l.a), canonical(inv, &l.b)) {
                let (a, b) = pair(&a, &b);
                if !usb4.iter().any(|(x, y, _)| *x == a && *y == b) {
                    usb4.push((a, b, HopSource::PeerLink));
                }
            }
        }
        for o in &links {
            if o.kind == RouteKind::Usb4 && o.state == LinkState::Up {
                let (a, b) = pair(&o.from, &o.to);
                if !usb4.iter().any(|(x, y, _)| *x == a && *y == b) {
                    usb4.push((a, b, HopSource::ObservedLink));
                }
            }
        }
        Self {
            inv,
            location,
            order,
            links,
            usb4,
        }
    }

    fn host(&self, canonical: &str) -> Option<&'a Host> {
        self.inv.find_host(canonical)
    }

    fn order_pos(&self, kind: RouteKind) -> Option<usize> {
        self.order.iter().position(|k| *k == kind)
    }

    fn usb4_link(&self, a: &str, b: &str) -> Option<HopSource> {
        let (a, b) = pair(a, b);
        self.usb4
            .iter()
            .find(|(x, y, _)| *x == a && *y == b)
            .map(|(_, _, s)| *s)
    }

    /// Direct hops `from -> to`, best first, with their sort key (order position, route priority).
    /// `lan_and_usb4_only` drops tailnet, tunnel and jump kinds (used for relay hops).
    fn direct_hops(&self, from: &str, to: &str, lan_and_usb4_only: bool) -> Vec<((usize, u32), Hop)> {
        let Some(target) = self.host(to) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let link = self.usb4_link(from, to);
        let mut usb4_listed = false;
        for r in &target.routes {
            if r.kind == RouteKind::Jump || !applies(&r.locations, self.location) {
                continue;
            }
            if lan_and_usb4_only && !(r.kind == RouteKind::Usb4 || r.kind.is_lan_family()) {
                continue;
            }
            // USB4 is a mesh of cables: only the two ends of a link may use it.
            if r.kind == RouteKind::Usb4 {
                if link.is_none() || usb4_listed {
                    continue;
                }
                usb4_listed = true;
            }
            let Some(mut pos) = self.order_pos(r.kind) else {
                continue;
            };
            // A tailnet route that says why it comes first (`tailnetFirstReason`, a roaming laptop) joins
            // the LAN block, where its lower priority puts it ahead.
            if r.kind == RouteKind::Tailnet && r.tailnet_first_reason.as_deref().is_some_and(|s| !s.trim().is_empty()) {
                if let Some(lan) = self.order.iter().position(|k| k.is_lan_family()) {
                    pos = pos.min(lan);
                }
            }
            let source = if r.kind == RouteKind::Usb4 {
                link.unwrap_or(HopSource::InventoryRoute)
            } else {
                HopSource::InventoryRoute
            };
            out.push((
                (pos, r.priority),
                Hop {
                    from: from.to_string(),
                    to: to.to_string(),
                    kind: r.kind,
                    address: if r.kind == RouteKind::Usb4 {
                        None
                    } else {
                        r.address.clone()
                    },
                    port: if r.kind.is_lan_family() || r.kind == RouteKind::Tailnet {
                        discover::ssh_port(target, Some(r), r.kind)
                    } else {
                        None
                    },
                    source,
                },
            ));
        }
        // A cabled link to a host that declares no USB4 route at all (newly discovered) still counts. A
        // declared USB4 route that does not apply here (its `locations`) is not re-created without them.
        let usb4_declared = target.routes.iter().any(|r| r.kind == RouteKind::Usb4);
        if let (Some(source), false) = (link, usb4_listed || usb4_declared) {
            if let Some(pos) = self.order_pos(RouteKind::Usb4) {
                out.push((
                    (pos, 0),
                    Hop {
                        from: from.to_string(),
                        to: to.to_string(),
                        kind: RouteKind::Usb4,
                        address: None,
                        port: None,
                        source,
                    },
                ));
            }
        }
        out.sort_by_key(|a| a.0);
        out
    }

    /// Relay routes `origin -> via -> target`, best first, with their sort key.
    fn relay_routes(&self, origin: &str, target: &str) -> Vec<(RankKey, Vec<Hop>)> {
        let Some(jump_pos) = self.order_pos(RouteKind::Jump) else {
            return Vec::new();
        };
        let Some(target_host) = self.host(target) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        // Explicit jump routes from the inventory.
        for r in &target_host.routes {
            if r.kind != RouteKind::Jump || !applies(&r.locations, self.location) {
                continue;
            }
            let Some(via) = r.via_host.as_deref().and_then(|v| canonical(self.inv, v)) else {
                continue;
            };
            if via == origin || via == target {
                continue;
            }
            // The best first hop that nothing rules out, else the best one (reported with its reason).
            let firsts: Vec<_> = self
                .direct_hops(origin, &via, false)
                .into_iter()
                .filter(|(_, h)| !matches!(h.kind, RouteKind::Tailnet | RouteKind::CloudflareTunnel))
                .collect();
            let Some((first_key, first)) = firsts
                .iter()
                .find(|(_, h)| self.hop_viable(h))
                .or_else(|| firsts.first())
                .cloned()
            else {
                continue;
            };
            let second = Hop {
                from: via.clone(),
                to: target.to_string(),
                kind: RouteKind::Jump,
                address: r.address.clone(),
                port: None,
                source: HopSource::InventoryRoute,
            };
            out.push((
                (jump_pos, self.order.len(), first_key.0, via.clone()),
                vec![first, second],
            ));
        }
        // Inferred relays: at least one hop must be a cabled USB4 link.
        for relay in &self.inv.hosts {
            let via = relay.name.to_ascii_lowercase();
            if via == origin || via == target || matches!(relay.status, Some(HostStatus::Retiring)) {
                continue;
            }
            let firsts = self.direct_hops(origin, &via, true);
            let seconds = self.direct_hops(&via, target, true);
            // One route per relay: the best pair of hops that nothing rules out, else the best pair
            // (listed with its reason). A down USB4 first hop must not hide a working LAN first hop.
            let mut best: Option<(bool, RankKey, Vec<Hop>)> = None;
            for (fk, first) in &firsts {
                for (sk, second) in &seconds {
                    if first.kind != RouteKind::Usb4 && second.kind != RouteKind::Usb4 {
                        continue;
                    }
                    let blocked = !(self.hop_viable(first) && self.hop_viable(second));
                    let key = (jump_pos, sk.0, fk.0, via.clone());
                    if best.as_ref().is_none_or(|(b, k, _)| (blocked, &key) < (*b, k)) {
                        best = Some((blocked, key, vec![first.clone(), second.clone()]));
                    }
                }
            }
            if let Some((_, key, hops)) = best {
                out.push((key, hops));
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    fn hop_viable(&self, hop: &Hop) -> bool {
        self.hop_status(hop).0 == RouteStatus::Viable
    }

    /// Status of a hop from the observations: down wins over everything, then a key mismatch.
    fn hop_status(&self, hop: &Hop) -> (RouteStatus, bool, Option<String>) {
        let target = self.host(&hop.to);
        let pins: Vec<&str> = target
            .map(|h| h.identity.host_key_fingerprints.iter().map(String::as_str).collect())
            .unwrap_or_default();
        let kind_matches =
            |o: &LinkObservation| o.kind == hop.kind || (hop.kind == RouteKind::Jump && o.kind != RouteKind::Tailnet);
        // An observation that names its address applies only to a hop at that address, compared as the
        // inventory compares addresses: an IP literal in any spelling, a name without case or padding.
        let address_matches = |o: &LinkObservation| match (o.address.as_deref(), hop.address.as_deref()) {
            (Some(seen), Some(hop)) => canonical_address(seen) == canonical_address(hop),
            _ => true,
        };
        // An observation that names its port applies only to a hop that dials that port.
        let port_matches = |o: &LinkObservation| match (o.port, hop.port) {
            (Some(seen), Some(dialed)) => seen == dialed,
            _ => true,
        };
        let mut verified = false;
        for o in self.links.iter().filter(|o| {
            o.from == hop.from && o.to == hop.to && kind_matches(o) && address_matches(o) && port_matches(o)
        }) {
            if o.state == LinkState::Down {
                return (
                    RouteStatus::LinkDown,
                    false,
                    Some(format!(
                        "{} -> {} over {} observed down",
                        hop.from,
                        hop.to,
                        hop.kind.as_str()
                    )),
                );
            }
            let pinned_mismatch = o
                .fingerprint
                .as_deref()
                .is_some_and(|fp| !pins.is_empty() && !pins.contains(&fp));
            if o.key_check == Some(KeyCheck::Mismatch) || pinned_mismatch {
                return (
                    RouteStatus::KeyMismatch,
                    false,
                    Some(format!(
                        "{} -> {} over {}: host key {} is not pinned for {}",
                        hop.from,
                        hop.to,
                        hop.kind.as_str(),
                        o.fingerprint.as_deref().unwrap_or("(unknown)"),
                        hop.to
                    )),
                );
            }
            let pinned_match = o.fingerprint.as_deref().is_some_and(|fp| pins.contains(&fp));
            if o.key_check == Some(KeyCheck::Match) || pinned_match {
                verified = true;
            }
        }
        (RouteStatus::Viable, verified, None)
    }

    fn route(&self, class: String, via: Option<String>, hops: Vec<Hop>) -> RankedRoute {
        let mut status = RouteStatus::Viable;
        let mut verified = true;
        let mut reason = None;
        for h in &hops {
            let (s, v, r) = self.hop_status(h);
            verified &= v;
            if s != RouteStatus::Viable && status == RouteStatus::Viable {
                status = s;
                reason = r;
            }
        }
        RankedRoute {
            rank: 0,
            class,
            via,
            hops,
            status,
            verified: verified && status == RouteStatus::Viable,
            reason,
        }
    }

    fn target_routes(&self, origin: &str, target: &Host) -> TargetRoutes {
        let to = target.name.to_ascii_lowercase();
        let mut keyed: Vec<(RankKey, RankedRoute)> = Vec::new();
        for (k, hop) in self.direct_hops(origin, &to, false) {
            let class = hop.kind.as_str().to_string();
            keyed.push((
                (k.0, 0, k.1 as usize, String::new()),
                self.route(class, None, vec![hop]),
            ));
        }
        for (k, hops) in self.relay_routes(origin, &to) {
            let via = hops[0].to.clone();
            keyed.push((k, self.route("relay".to_string(), Some(via), hops)));
        }
        keyed.sort_by(|a, b| a.0.cmp(&b.0));
        let mut routes: Vec<RankedRoute> = keyed.into_iter().map(|(_, r)| r).collect();
        for (i, r) in routes.iter_mut().enumerate() {
            r.rank = i + 1;
        }
        let selected = routes.iter().find(|r| r.status == RouteStatus::Viable).map(|r| r.rank);
        TargetRoutes {
            host: to,
            host_key_alias: target.identity.host_key_alias.clone(),
            selected,
            routes,
        }
    }

    fn drift(&self) -> Vec<LinkDrift> {
        let mut out = Vec::new();
        for (a, b, source) in &self.usb4 {
            if *source == HopSource::ObservedLink {
                out.push(LinkDrift {
                    a: a.clone(),
                    b: b.clone(),
                    issue: "observed-not-declared".to_string(),
                });
                continue;
            }
            let down = self.links.iter().any(|o| {
                o.kind == RouteKind::Usb4
                    && o.state == LinkState::Down
                    && pair(&o.from, &o.to) == (a.clone(), b.clone())
            });
            let up = self.links.iter().any(|o| {
                o.kind == RouteKind::Usb4 && o.state == LinkState::Up && pair(&o.from, &o.to) == (a.clone(), b.clone())
            });
            if down && !up {
                out.push(LinkDrift {
                    a: a.clone(),
                    b: b.clone(),
                    issue: "declared-observed-down".to_string(),
                });
            }
        }
        out
    }
}

/// Ranks every route from `origin` to each other active host (or only `only_target`).
///
/// # Errors
/// [`PlanError::UnknownHost`] when the origin or the target is not in the inventory;
/// [`PlanError::BadLocation`] for `Location::Any`.
pub fn plan_routes(
    inv: &Inventory,
    origin: &str,
    location: Location,
    observations: &[LinkObservation],
    only_target: Option<&str>,
) -> Result<RoutesReport, PlanError> {
    if location == Location::Any {
        return Err(PlanError::BadLocation);
    }
    let origin = canonical(inv, origin).ok_or_else(|| PlanError::UnknownHost(origin.to_string()))?;
    let only = match only_target {
        Some(t) => Some(canonical(inv, t).ok_or_else(|| PlanError::UnknownHost(t.to_string()))?),
        None => None,
    };
    let graph = Graph::new(inv, location, observations);
    let targets = inv
        .hosts
        .iter()
        .filter(|h| !h.name.eq_ignore_ascii_case(&origin))
        .filter(|h| only.as_deref().is_none_or(|t| h.name.eq_ignore_ascii_case(t)))
        .map(|h| graph.target_routes(&origin, h))
        .collect();
    Ok(RoutesReport {
        schema: ROUTES_SCHEMA,
        origin,
        location,
        targets,
        link_drift: graph.drift(),
    })
}

#[cfg(test)]
mod tests;
