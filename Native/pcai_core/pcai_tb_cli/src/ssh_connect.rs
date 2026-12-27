//! `pcai-tb connect <host>`: an ssh `ProxyCommand` that finds a working path to a fleet host by
//! observation, proves each path presents the host's pinned SSH key, and relays stdio over it.
//!
//! Candidate classes, in order (docs/networking/ssh-resolution.md):
//!
//! 1. **USB4.** On each Up USB4/Thunderbolt interface, the peer's registry short link-local
//!    address and its SHA-256-derived link-local address, scoped to that interface's *current*
//!    index; then link-local neighbours already seen on that interface (leads only: the key check
//!    decides who they are); then the peer's ULAs, only when the OS would send to them from an
//!    address of a live USB4 interface (egress proof).
//! 2. **LAN.** `<host>.<lan domain>.` AAAA and A records, families interleaved (RFC 8305 s4).
//! 3. **Tailnet.** `<host>.<tailnet domain>.`.
//!
//! Names are always fully qualified with a trailing dot: a bare fleet name resolves through a
//! Tailscale-written hosts section with a week-long lifetime, which is exactly the stale cache
//! this resolver replaces.
//!
//! TCP connects race with a staggered start (RFC 8305 s5). The first connected candidate is
//! verified: a separate probe connection reads the server's host key (see [`crate::ssh_wire`])
//! and compares it with the `known_hosts` pins for the `HostKeyAlias`. The raced connection is
//! held untouched meanwhile and becomes the relay on a match. A mismatch is always reported on
//! stderr and the candidate is discarded. ssh itself then authenticates the host with
//! `StrictHostKeyChecking yes`; the probe only selects the path.

use crate::address_plane::PairwisePool;
use crate::identity::{
    canonicalize_peer_name, compute_commutative_pairwise_ipv4_in, load_peer_registry_checked, local_hostname,
    resolve_peer_identity, PeerRegistryEntry, ThunderboltPeerIdentity,
};
use crate::known_hosts::{
    default_known_hosts_files, load_known_hosts, pinned_keys_for, verdict, KeyVerdict, PinnedKeys,
};
use crate::ssh_relay::{
    contain_relay_children, hand_over, phase_plan, relay_command, relay_depth_reached, select_route, Budgets, Phase,
    RelayAttempt, RelayPassthrough, RelayPlan, RelaySpec, Selected, SshRelayLauncher,
};
use crate::ssh_wire::{host_key_algorithms_for, probe_host_key, HostKeyProbe, ProbeError};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV6};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;
use tokio::task::JoinSet;
use tokio::time::Instant;

mod source;

/// Default domain that carries the UDM's LAN records (TTL 0).
pub const DEFAULT_LAN_DOMAIN: &str = "lan.dtmventures.com";
/// Default domain that carries MagicDNS tailnet records.
pub const DEFAULT_TAILNET_DOMAIN: &str = "vpn.dtmventures.com";

/// A boxed, sendable future (the crate has no `futures` dependency).
pub type BoxFuture<T> = Pin<Box<dyn Future<Output = T> + Send + 'static>>;

/// The path class a candidate belongs to; `--path` restricts the set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PathClass {
    Usb4,
    Lan,
    Tailnet,
}

impl PathClass {
    /// Parses `usb4`, `lan` or `tailnet` (`tb` and `ts` are accepted aliases).
    ///
    /// # Errors
    /// Fails on any other name.
    pub fn parse(raw: &str) -> anyhow::Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "usb4" | "tb" | "thunderbolt" => Ok(Self::Usb4),
            "lan" => Ok(Self::Lan),
            "tailnet" | "ts" | "vpn" => Ok(Self::Tailnet),
            other => anyhow::bail!("unknown path class '{other}' (expected usb4, lan or tailnet)"),
        }
    }
}

/// Where a candidate address came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CandidateSource {
    Usb4ShortLinkLocal,
    Usb4HashLinkLocal,
    Usb4Neighbor,
    Usb4Ula,
    /// The peer's end of the pairwise /30 both hosts derive from their names.
    Usb4PairwiseIpv4,
    /// The peer's end of the pairwise /30 it derives with a third fleet host, when this host routes it over USB4.
    Usb4Routed,
    LanDns,
    TailnetDns,
}

/// The interface a USB4 candidate is bound to, as observed in this run.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InterfaceRef {
    pub index: u32,
    pub guid: String,
    pub alias: String,
}

/// One address to try.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Candidate {
    pub addr: SocketAddr,
    pub class: PathClass,
    pub source: CandidateSource,
    pub interface: Option<InterfaceRef>,
    /// True when this candidate came from the last-good-path hint.
    pub hinted: bool,
}

impl Candidate {
    fn label(&self) -> String {
        format!("{} {} {:?}", class_name(self.class), self.addr, self.source)
    }
}

fn class_name(c: PathClass) -> &'static str {
    match c {
        PathClass::Usb4 => "usb4",
        PathClass::Lan => "lan",
        PathClass::Tailnet => "tailnet",
    }
}

/// A live USB4/Thunderbolt interface as seen now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Usb4Interface {
    pub index: u32,
    pub guid: String,
    pub alias: String,
    pub addresses: Vec<IpAddr>,
    /// Link-local neighbours with a resolved link-layer address.
    pub neighbors: Vec<Ipv6Addr>,
}

impl Usb4Interface {
    fn reference(&self) -> InterfaceRef {
        InterfaceRef {
            index: self.index,
            guid: self.guid.clone(),
            alias: self.alias.clone(),
        }
    }
}

/// The addresses the registry derives for a peer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerTarget {
    pub canonical: String,
    pub known: bool,
    pub port: u16,
    /// Short alias first, then the hash-derived address.
    pub link_locals: Vec<(Ipv6Addr, CandidateSource)>,
    pub ulas: Vec<Ipv6Addr>,
    /// This host's and the peer's ends of their pairwise /30, when this host's name is known.
    pub pairwise_v4: Option<(Ipv4Addr, Ipv4Addr)>,
    /// The peer's end of the /30 it derives with each other registry host; see [`Self::with_routed_v4_in`].
    pub routed_v4: Vec<Ipv4Addr>,
}

impl PeerTarget {
    /// Builds the target from a resolved registry identity.
    #[must_use]
    pub fn from_identity(id: &ThunderboltPeerIdentity, port: u16) -> Self {
        let mut link_locals = Vec::new();
        for addr in &id.all_link_local_addresses {
            if let Ok(ip) = addr.parse::<Ipv6Addr>() {
                let source = if id.short_link_local.as_deref() == Some(addr.as_str()) {
                    CandidateSource::Usb4ShortLinkLocal
                } else {
                    CandidateSource::Usb4HashLinkLocal
                };
                link_locals.push((ip, source));
            }
        }
        let ulas = id
            .all_ula_addresses
            .iter()
            .filter_map(|a| a.parse::<Ipv6Addr>().ok())
            .collect();
        Self {
            canonical: id.computer_name.clone(),
            known: id.is_known_fleet_peer,
            port,
            link_locals,
            ulas,
            pairwise_v4: None,
            routed_v4: Vec::new(),
        }
    }

    /// Adds the pairwise /30 between local (this host's canonical name) and the peer. A cable between
    /// the two carries it when this host's end is on the USB4 interface; see [`usb4_candidates`].
    #[must_use]
    pub fn with_pairwise_v4(self, local: &str) -> Self {
        self.with_pairwise_v4_in(local, &PairwisePool::builtin())
    }

    /// Like [`Self::with_pairwise_v4`] for the pool the registry assigns (`pairwiseIpv4Pool`).
    #[must_use]
    pub fn with_pairwise_v4_in(mut self, local: &str, pool: &PairwisePool) -> Self {
        self.pairwise_v4 = compute_commutative_pairwise_ipv4_in(local, &self.canonical, pool)
            .ok()
            .and_then(|p| Some((p.local_ipv4_address.parse().ok()?, p.peer_ipv4_address.parse().ok()?)));
        self
    }

    /// Adds the peer's end of the /30 it derives with each of `others` (canonical registry names), for a
    /// peer reached through a third host. This host and the peer itself contribute nothing. Each end is only
    /// a lead until [`usb4_candidates`] sees the OS route it out of a USB4 interface.
    #[must_use]
    pub fn with_routed_v4_in(mut self, local: &str, others: &[String], pool: &PairwisePool) -> Self {
        if local.eq_ignore_ascii_case(&self.canonical) {
            return self;
        }
        for other in others.iter().filter(|o| !o.eq_ignore_ascii_case(local)) {
            // Equal names (the peer itself) derive no pair.
            let Ok(pair) = compute_commutative_pairwise_ipv4_in(other, &self.canonical, pool) else {
                continue;
            };
            if let Ok(end) = pair.peer_ipv4_address.parse() {
                if !self.routed_v4.contains(&end) {
                    self.routed_v4.push(end);
                }
            }
        }
        self
    }
}

/// Most neighbour leads tried per interface.
const MAX_NEIGHBOR_LEADS: usize = 4;

/// Builds the USB4 candidates, in this order:
///
/// 1. the peer's end of the pairwise /30, per live interface that holds this host's end of it and only when
///    the OS routes the peer's end out from that end;
/// 2. routed ends ([`PeerTarget::routed_v4`]) that pass the egress proof, ahead of the link-local attempts,
///    which cannot reach a peer one hop away;
/// 3. per interface, the deterministic link-locals and neighbour leads, scoped to its current index;
/// 4. ULAs that pass the egress proof.
///
/// The /30 is tried first because a cable that carries only IPv4 would otherwise fail every attempt.
///
/// The egress proof covers this host's hop only: how a transit host forwards a routed address is its own
/// routing, and the pinned host key still decides who answered.
pub fn usb4_candidates(
    peer: &PeerTarget,
    interfaces: &[Usb4Interface],
    egress_source: &dyn Fn(IpAddr) -> Option<IpAddr>,
) -> Vec<Candidate> {
    let mut out = Vec::new();
    if let Some((local, peer_v4)) = peer.pairwise_v4 {
        for iface in interfaces {
            let own: HashSet<IpAddr> = iface.addresses.iter().copied().collect();
            // Holding this host's end is not enough: a more specific LAN or VPN route could still carry
            // the peer's end, so the OS must pick this host's end as the source (the ULA egress proof).
            if own.contains(&IpAddr::V4(local))
                && !own.contains(&IpAddr::V4(peer_v4))
                && egress_source(IpAddr::V4(peer_v4)) == Some(IpAddr::V4(local))
            {
                out.push(Candidate {
                    addr: SocketAddr::new(IpAddr::V4(peer_v4), peer.port),
                    class: PathClass::Usb4,
                    source: CandidateSource::Usb4PairwiseIpv4,
                    interface: Some(iface.reference()),
                    hinted: false,
                });
            }
        }
    }
    for end in &peer.routed_v4 {
        let dst = IpAddr::V4(*end);
        if out.iter().any(|c| c.addr.ip() == dst) {
            continue;
        }
        out.extend(egress_proven(
            dst,
            CandidateSource::Usb4Routed,
            peer.port,
            interfaces,
            egress_source,
        ));
    }
    for iface in interfaces {
        for (ip, source) in &peer.link_locals {
            if iface.addresses.contains(&IpAddr::V6(*ip)) {
                continue;
            }
            out.push(Candidate {
                addr: SocketAddr::V6(SocketAddrV6::new(*ip, peer.port, 0, iface.index)),
                class: PathClass::Usb4,
                source: *source,
                interface: Some(iface.reference()),
                hinted: false,
            });
        }
        out.extend(neighbor_leads(peer, iface, &HashSet::new()));
    }
    for ula in &peer.ulas {
        out.extend(egress_proven(
            IpAddr::V6(*ula),
            CandidateSource::Usb4Ula,
            peer.port,
            interfaces,
            egress_source,
        ));
    }
    out
}

/// A routed address as a USB4 candidate, only when the OS would send to it from an address of a live USB4
/// interface (the egress proof) and no USB4 interface holds it (that would be this host).
fn egress_proven(
    dst: IpAddr,
    source: CandidateSource,
    port: u16,
    interfaces: &[Usb4Interface],
    egress_source: &dyn Fn(IpAddr) -> Option<IpAddr>,
) -> Option<Candidate> {
    if interfaces.iter().any(|i| i.addresses.contains(&dst)) {
        return None;
    }
    let from = egress_source(dst)?;
    let iface = interfaces.iter().find(|i| i.addresses.contains(&from))?;
    Some(Candidate {
        addr: SocketAddr::new(dst, port),
        class: PathClass::Usb4,
        source,
        interface: Some(iface.reference()),
        hinted: false,
    })
}

fn neighbor_leads(peer: &PeerTarget, iface: &Usb4Interface, skip: &HashSet<Ipv6Addr>) -> Vec<Candidate> {
    iface
        .neighbors
        .iter()
        .filter(|n| is_unicast_link_local(n))
        .filter(|n| !iface.addresses.contains(&IpAddr::V6(**n)))
        .filter(|n| !peer.link_locals.iter().any(|(ip, _)| ip == *n))
        .filter(|n| !skip.contains(n))
        .take(MAX_NEIGHBOR_LEADS)
        .map(|n| Candidate {
            addr: SocketAddr::V6(SocketAddrV6::new(*n, peer.port, 0, iface.index)),
            class: PathClass::Usb4,
            source: CandidateSource::Usb4Neighbor,
            interface: Some(iface.reference()),
            hinted: false,
        })
        .collect()
}

fn is_unicast_link_local(ip: &Ipv6Addr) -> bool {
    (ip.segments()[0] & 0xffc0) == 0xfe80
}

/// The fully qualified, absolute DNS names for a host's LAN and tailnet records.
#[must_use]
pub fn dns_names(canonical: &str, lan_domain: &str, tailnet_domain: &str) -> Vec<(PathClass, String)> {
    let fq = |domain: &str| format!("{}.{}.", canonical.trim_end_matches('.'), domain.trim_matches('.'));
    vec![
        (PathClass::Lan, fq(lan_domain)),
        (PathClass::Tailnet, fq(tailnet_domain)),
    ]
}

/// Orders resolved addresses for one name: link-local and unspecified dropped, duplicates
/// removed, IPv6 first, families alternating (RFC 8305 section 4).
#[must_use]
pub fn interleave_families(addrs: &[IpAddr]) -> Vec<IpAddr> {
    let mut seen = HashSet::new();
    let usable: Vec<IpAddr> = addrs
        .iter()
        .copied()
        .filter(|a| !a.is_unspecified() && !a.is_loopback())
        .filter(|a| !matches!(a, IpAddr::V6(v6) if is_unicast_link_local(v6)))
        .filter(|a| seen.insert(*a))
        .collect();
    let v6: Vec<IpAddr> = usable.iter().copied().filter(IpAddr::is_ipv6).collect();
    let v4: Vec<IpAddr> = usable.iter().copied().filter(IpAddr::is_ipv4).collect();
    let mut out = Vec::with_capacity(usable.len());
    for i in 0..v6.len().max(v4.len()) {
        if let Some(a) = v6.get(i) {
            out.push(*a);
        }
        if let Some(a) = v4.get(i) {
            out.push(*a);
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Last-good-path hint
// ---------------------------------------------------------------------------------------------

/// The remembered winner for one host. A hint only reorders candidates: it is verified like any
/// other candidate, and it is dropped when it fails or when its interface instance is gone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PathHint {
    pub class: PathClass,
    pub source: CandidateSource,
    /// The address without a zone.
    pub address: IpAddr,
    pub port: u16,
    /// Interface GUID and index the winner used; both must still match.
    pub interface_guid: Option<String>,
    pub interface_index: Option<u32>,
    pub fingerprint: String,
    pub recorded_utc: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct HintFile {
    schema: String,
    hosts: BTreeMap<String, PathHint>,
}

const HINT_SCHEMA: &str = "pcai.ssh-path-hints/v1";

/// Default hint file: `%LOCALAPPDATA%\PC-AI\ssh-resolver\path-hints.json`, or
/// `$XDG_STATE_HOME/pcai/ssh-resolver/path-hints.json` (`~/.local/state` without it).
#[must_use]
pub fn default_hint_file() -> Option<PathBuf> {
    if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .map(|p| p.join("PC-AI").join("ssh-resolver").join("path-hints.json"))
    } else {
        std::env::var_os("XDG_STATE_HOME")
            .map(PathBuf::from)
            .or_else(|| crate::known_hosts::home_dir().map(|h| h.join(".local").join("state")))
            .map(|p| p.join("pcai").join("ssh-resolver").join("path-hints.json"))
    }
}

/// The hint key: host plus the allowed path classes, so `<host>-ts` and `<host>` keep separate
/// winners.
#[must_use]
pub fn hint_key(host: &str, paths: &[PathClass]) -> String {
    let mut names: Vec<&str> = paths.iter().map(|p| class_name(*p)).collect();
    names.sort_unstable();
    format!("{}|{}", host.to_ascii_lowercase(), names.join(","))
}

/// Reads the hint for `host` (a [`hint_key`]); an unreadable file counts as no hint.
#[must_use]
pub fn read_hint(path: &Path, host: &str) -> Option<PathHint> {
    let text = std::fs::read_to_string(path).ok()?;
    let file: HintFile = serde_json::from_str(&text).ok()?;
    (file.schema == HINT_SCHEMA).then_some(())?;
    file.hosts.get(&host.to_ascii_lowercase()).cloned()
}

/// Stores (`Some`) or drops (`None`) the hint for `host`. Writes go through a temporary file and
/// a rename so concurrent ssh sessions never read a torn file.
///
/// # Errors
/// Fails when the directory or file cannot be written.
pub fn write_hint(path: &Path, host: &str, hint: Option<&PathHint>) -> std::io::Result<()> {
    let mut file: HintFile = std::fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .filter(|f: &HintFile| f.schema == HINT_SCHEMA)
        .unwrap_or_default();
    file.schema = HINT_SCHEMA.to_string();
    let key = host.to_ascii_lowercase();
    match hint {
        Some(h) => {
            file.hosts.insert(key, h.clone());
        }
        None => {
            if file.hosts.remove(&key).is_none() {
                return Ok(());
            }
        }
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    std::fs::write(&tmp, serde_json::to_vec_pretty(&file).unwrap_or_default())?;
    std::fs::rename(&tmp, path)
}

/// What happened to the hint in this run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum HintStatus {
    None,
    Used,
    /// The hint's interface GUID/index is not live any more (replug, new adapter instance).
    DroppedInterfaceChanged,
    DroppedPathExcluded,
    DroppedPortChanged,
    /// A LAN/tailnet hint is not tried first while a live USB4 interface offers candidates, so a
    /// replugged link wins again instead of the last fallback sticking. The hint is kept.
    SkippedUsb4Available,
    /// A USB4 ULA hint that this run's egress proof did not produce: the OS would now send to
    /// that address over another interface (LAN, VPN), so it is not a USB4 path.
    DroppedEgressUnproven,
}

/// Turns a hint into a first candidate, or explains why it was dropped. `usb4_built` are the USB4
/// candidates this run built (and egress-proved); a routed (non-link-local) USB4 hint must be one
/// of them on the same interface.
#[must_use]
pub fn hint_candidate(
    hint: &PathHint,
    port: u16,
    allowed: &[PathClass],
    interfaces: &[Usb4Interface],
    usb4_built: &[Candidate],
) -> (Option<Candidate>, HintStatus) {
    if hint.port != port {
        return (None, HintStatus::DroppedPortChanged);
    }
    if !allowed.contains(&hint.class) {
        return (None, HintStatus::DroppedPathExcluded);
    }
    if hint.class != PathClass::Usb4 && allowed.contains(&PathClass::Usb4) && !interfaces.is_empty() {
        return (None, HintStatus::SkippedUsb4Available);
    }
    let interface = match (&hint.interface_guid, hint.interface_index) {
        (Some(guid), Some(index)) => {
            match interfaces
                .iter()
                .find(|i| i.guid.eq_ignore_ascii_case(guid) && i.index == index)
            {
                Some(i) => Some(i.reference()),
                None => return (None, HintStatus::DroppedInterfaceChanged),
            }
        }
        (None, None) => None,
        _ => return (None, HintStatus::DroppedInterfaceChanged),
    };
    if hint.class == PathClass::Usb4 && interface.is_none() {
        return (None, HintStatus::DroppedInterfaceChanged);
    }
    let addr = match (hint.address, &interface) {
        (IpAddr::V6(v6), Some(i)) if is_unicast_link_local(&v6) => {
            SocketAddr::V6(SocketAddrV6::new(v6, port, 0, i.index))
        }
        (IpAddr::V6(v6), None) if is_unicast_link_local(&v6) => return (None, HintStatus::DroppedInterfaceChanged),
        (ip, _) => SocketAddr::new(ip, port),
    };
    // A link-local hint is pinned to its interface by the zone. A routed USB4 address (a ULA) is
    // not: the OS picks the egress, so it counts only if this run's egress proof built it on the
    // same interface instance.
    let routed = !matches!(addr.ip(), IpAddr::V6(v6) if is_unicast_link_local(&v6));
    if hint.class == PathClass::Usb4 && routed {
        let proven = usb4_built.iter().any(|c| {
            c.class == PathClass::Usb4
                && c.addr.ip() == addr.ip()
                && c.interface.as_ref().map(|i| (&i.guid, i.index)) == interface.as_ref().map(|i| (&i.guid, i.index))
        });
        if !proven {
            return (None, HintStatus::DroppedEgressUnproven);
        }
    }
    (
        Some(Candidate {
            addr,
            class: hint.class,
            source: hint.source,
            interface,
            hinted: true,
        }),
        HintStatus::Used,
    )
}

// ---------------------------------------------------------------------------------------------
// Race
// ---------------------------------------------------------------------------------------------

/// Opens connections and runs host-key probes. The production dialer uses TCP; tests use fakes.
pub trait Dialer: Send + Sync + 'static {
    type Stream: Send + 'static;
    /// Connects to `addr`.
    fn connect(&self, addr: SocketAddr) -> BoxFuture<std::io::Result<Self::Stream>>;
    /// Opens a separate connection to `addr` and reads its host key.
    fn probe(&self, addr: SocketAddr, algorithms: Vec<String>) -> BoxFuture<Result<HostKeyProbe, ProbeError>>;
    /// Verify the same path as the held stream, including an explicit source when used.
    fn probe_for(
        &self,
        addr: SocketAddr,
        _stream: &Self::Stream,
        algorithms: Vec<String>,
    ) -> BoxFuture<Result<HostKeyProbe, ProbeError>> {
        self.probe(addr, algorithms)
    }
}

/// Race timing. Defaults suit a healthy fleet; the verify budget is long because a loaded
/// Windows sshd can take tens of seconds to send its banner.
#[derive(Debug, Clone)]
pub struct RaceConfig {
    /// RFC 8305 connection attempt delay.
    pub stagger: Duration,
    pub connect_timeout: Duration,
    pub verify_timeout: Duration,
    /// After this long verifying one candidate, a second connected candidate may be verified too.
    pub hedge_after: Duration,
    pub max_verifying: usize,
    /// How long a tailnet address waits to be dialled while a USB4 or LAN path can still appear. MagicDNS answers
    /// from a local cache, so without this head start the first name to resolve wins, whatever its path.
    pub tailnet_delay: Duration,
    pub deadline: Duration,
}

impl Default for RaceConfig {
    fn default() -> Self {
        Self {
            stagger: Duration::from_millis(250),
            connect_timeout: Duration::from_millis(3000),
            verify_timeout: Duration::from_millis(30_000),
            hedge_after: Duration::from_millis(2000),
            tailnet_delay: Duration::from_millis(300),
            max_verifying: 2,
            deadline: Duration::from_millis(50_000),
        }
    }
}

/// One candidate's fate, for `-v` and `--resolve-only`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AttemptRecord {
    pub candidate: Candidate,
    pub outcome: String,
    pub connect_ms: Option<u64>,
    pub verify_ms: Option<u64>,
    pub fingerprint: Option<String>,
}

/// The verified winner.
pub struct RaceWin<S> {
    pub candidate: Candidate,
    pub stream: S,
    pub probe: HostKeyProbe,
    pub connect_ms: u64,
    pub verify_ms: u64,
    pub attempts: Vec<AttemptRecord>,
}

/// No candidate verified.
#[derive(Debug, Clone, Serialize)]
pub struct RaceFailure {
    pub reason: String,
    pub attempts: Vec<AttemptRecord>,
}

/// Late candidates (DNS answers, neighbours found after a wake) and the path class they belong to, which tells
/// [`race`] whether a USB4 or LAN path can still appear.
pub type LateCandidates = (PathClass, BoxFuture<Vec<Candidate>>);

/// Diagnostics sink: verbose lines only with `-v`; security warnings always.
#[derive(Debug, Clone, Default)]
pub struct Diagnostics {
    pub verbose: bool,
}

impl Diagnostics {
    fn verbose(&self, line: impl FnOnce() -> String) {
        if self.verbose {
            eprintln!("pcai-tb connect: {}", line());
        }
    }

    fn warn(&self, line: &str) {
        eprintln!("pcai-tb connect: WARNING {line}");
    }
}

fn ms(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

struct Ranked<T> {
    rank: (u8, usize),
    item: T,
}

fn rank_of(c: &Candidate, seq: usize) -> (u8, usize) {
    // A remembered tailnet address is not put first: it would be dialled before any lookup answers, so one tailnet
    // win would repeat for good.
    if c.hinted && c.class != PathClass::Tailnet {
        return (0, seq);
    }
    let class = match c.class {
        PathClass::Usb4 => 1,
        PathClass::Lan => 2,
        PathClass::Tailnet => 3,
    };
    (class, seq)
}

fn insert_ranked<T>(list: &mut Vec<Ranked<T>>, item: Ranked<T>) {
    let pos = list.partition_point(|r| r.rank <= item.rank);
    list.insert(pos, item);
}

type ConnectDone<S> = (Candidate, (u8, usize), std::io::Result<S>, Duration);
type ConnectedPath<S> = (Candidate, S, Duration);
type VerifyDone<S> = (
    Candidate,
    S,
    Duration,
    Result<HostKeyProbe, ProbeError>,
    Duration,
    Instant,
    bool,
);

/// Races candidates and returns the first one whose host key matches the pins.
///
/// # Errors
/// Returns a [`RaceFailure`] with every attempt when no candidate verifies before the deadline.
pub async fn race<D: Dialer>(
    dialer: Arc<D>,
    initial: Vec<Candidate>,
    late: Vec<LateCandidates>,
    pinned: &PinnedKeys,
    cfg: &RaceConfig,
    diag: &Diagnostics,
) -> Result<RaceWin<D::Stream>, RaceFailure> {
    let algorithms = host_key_algorithms_for(&pinned.key_types());
    let start = Instant::now();
    let deadline = start + cfg.deadline;
    let mut attempts: Vec<AttemptRecord> = Vec::new();
    if algorithms.is_empty() {
        return Err(RaceFailure {
            reason: "no usable host key is pinned for this alias in the known_hosts files".to_string(),
            attempts,
        });
    }
    let mut seen: HashSet<SocketAddr> = HashSet::new();
    let mut seq = 0usize;
    let mut pending: Vec<Ranked<Candidate>> = Vec::new();
    let mut add = |pending: &mut Vec<Ranked<Candidate>>, seen: &mut HashSet<SocketAddr>, c: Candidate| {
        if seen.insert(c.addr) {
            seq += 1;
            insert_ranked(
                pending,
                Ranked {
                    rank: rank_of(&c, seq),
                    item: c,
                },
            );
        }
    };
    for c in initial {
        add(&mut pending, &mut seen, c);
    }
    let mut late_set: JoinSet<(PathClass, Vec<Candidate>)> = JoinSet::new();
    // USB4 and LAN lookups and connects still running: what the tailnet's head start waits for.
    let mut higher_lookups = 0usize;
    let mut higher_connecting = 0usize;
    for (class, f) in late {
        higher_lookups += usize::from(class != PathClass::Tailnet);
        late_set.spawn(async move { (class, f.await) });
    }
    let mut connecting: JoinSet<ConnectDone<D::Stream>> = JoinSet::new();
    let mut connected: Vec<Ranked<ConnectedPath<D::Stream>>> = Vec::new();
    let mut retry_hedges = VecDeque::<ConnectedPath<D::Stream>>::new();
    let mut verifying: JoinSet<VerifyDone<D::Stream>> = JoinSet::new();
    let mut verify_starts: Vec<Instant> = Vec::new();
    let mut last_connect: Option<Instant> = None;

    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err(RaceFailure {
                reason: format!("no candidate verified within {} ms", ms(cfg.deadline)),
                attempts,
            });
        }
        // Verify the best connected candidate; hedge with a second after `hedge_after`.
        let oldest_verify = verify_starts.iter().min().copied();
        while verifying.len() < cfg.max_verifying.max(1) {
            let may_hedge = oldest_verify.is_none_or(|t| now.duration_since(t) >= cfg.hedge_after);
            if !verifying.is_empty() && !may_hedge {
                break;
            }
            // Untested paths retain priority. A shortened hedge gets one full retry once
            // no known untested candidate remains. An outstanding lookup might never finish.
            let ((cand, stream, connect_dur), retry) = if !connected.is_empty() {
                (connected.remove(0).item, false)
            } else if pending.is_empty() && connecting.is_empty() {
                let Some(path) = retry_hedges.pop_front() else { break };
                (path, true)
            } else {
                break;
            };
            diag.verbose(|| format!("verify {} (connected in {} ms)", cand.label(), ms(connect_dur)));
            let probe = dialer.probe_for(cand.addr, &stream, algorithms.clone());
            let more_candidates =
                !connected.is_empty() || !pending.is_empty() || !connecting.is_empty() || !late_set.is_empty();
            // Let the first slot wait for a loaded sshd. Rotate a stalled hedge while another
            // path can still be tried so the primary and hedge cannot consume the deadline together.
            let verify_timeout = if !retry && more_candidates && (!verifying.is_empty() || cfg.max_verifying <= 1) {
                cfg.verify_timeout.min(cfg.hedge_after.max(Duration::from_millis(1)))
            } else {
                cfg.verify_timeout
            };
            let started = Instant::now();
            let shortened = verify_timeout < cfg.verify_timeout;
            verify_starts.push(started);
            verifying.spawn(async move {
                let t0 = started;
                let (result, retryable) = match tokio::time::timeout(verify_timeout, probe).await {
                    Ok(r) => (r, false),
                    Err(_) => (
                        Err(ProbeError::Io(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            format!("no host key within {} ms", ms(verify_timeout)),
                        ))),
                        shortened,
                    ),
                };
                (cand, stream, connect_dur, result, t0.elapsed(), started, retryable)
            });
            if verifying.len() >= 2 {
                break;
            }
        }
        // Start the next connect: none while a fresh verification runs or a connected candidate
        // waits (a loaded sshd should not see more probes than needed); otherwise one per stagger.
        // Re-read: the loop above may have just started the first verification.
        let oldest_verify = verify_starts.iter().min().copied();
        let hedging = oldest_verify.is_some_and(|t| now.duration_since(t) >= cfg.hedge_after);
        let verification_blocks = (!verifying.is_empty() && !hedging) || !connected.is_empty();
        let stagger_due = last_connect.is_none_or(|t| now.duration_since(t) >= cfg.stagger) || connecting.is_empty();
        // MagicDNS answers from a local cache, so a tailnet name is often the first to resolve. While a USB4 or LAN
        // path can still appear, its address waits for the head start; otherwise the first name to resolve wins.
        let tailnet_due = start + cfg.tailnet_delay;
        let held = now < tailnet_due
            && pending.first().is_some_and(|r| r.item.class == PathClass::Tailnet)
            && (higher_lookups > 0 || higher_connecting > 0);
        if !pending.is_empty() && !held && !verification_blocks && stagger_due {
            let Ranked { rank, item: cand } = pending.remove(0);
            diag.verbose(|| format!("connect {}", cand.label()));
            let fut = dialer.connect(cand.addr);
            let connect_timeout = cfg.connect_timeout;
            last_connect = Some(Instant::now());
            higher_connecting += usize::from(cand.class != PathClass::Tailnet);
            connecting.spawn(async move {
                let t0 = Instant::now();
                let r = match tokio::time::timeout(connect_timeout, fut).await {
                    Ok(r) => r,
                    Err(_) => Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "connect timed out")),
                };
                (cand, rank, r, t0.elapsed())
            });
            continue;
        }
        if pending.is_empty()
            && connecting.is_empty()
            && connected.is_empty()
            && retry_hedges.is_empty()
            && verifying.is_empty()
            && late_set.is_empty()
        {
            return Err(RaceFailure {
                reason: "every candidate failed".to_string(),
                attempts,
            });
        }
        // Sleep until the next stagger or hedge point, or the deadline.
        let mut wake = deadline;
        if !pending.is_empty() && !verification_blocks {
            if held {
                wake = wake.min(tailnet_due);
            } else if let Some(t) = last_connect {
                wake = wake.min(t + cfg.stagger);
            }
        }
        if let Some(t) = oldest_verify {
            if !hedging {
                wake = wake.min(t + cfg.hedge_after);
            }
        }
        tokio::select! {
            Some(done) = connecting.join_next(), if !connecting.is_empty() => {
                let Ok((cand, rank, result, dur)) = done else { continue };
                higher_connecting -= usize::from(cand.class != PathClass::Tailnet);
                match result {
                    Ok(stream) => insert_ranked(&mut connected, Ranked { rank, item: (cand, stream, dur) }),
                    Err(e) => {
                        diag.verbose(|| format!("connect failed {} after {} ms: {e}", cand.label(), ms(dur)));
                        attempts.push(AttemptRecord { candidate: cand, outcome: format!("connect failed: {e}"), connect_ms: Some(ms(dur)), verify_ms: None, fingerprint: None });
                    }
                }
            }
            Some(done) = verifying.join_next(), if !verifying.is_empty() => {
                // A completed verification leaves the hedge clock to the one still running.
                let Ok((cand, stream, connect_dur, result, verify_dur, started, retryable)) = done else {
                    if !verify_starts.is_empty() {
                        verify_starts.remove(0);
                    }
                    continue;
                };
                if let Some(pos) = verify_starts.iter().position(|t| *t == started) {
                    verify_starts.remove(pos);
                }
                if retryable {
                    diag.verbose(|| format!("defer {} after shortened verification timed out", cand.label()));
                    attempts.push(AttemptRecord {
                        candidate: cand.clone(),
                        outcome: "shortened verification timed out; eligible for retry".to_string(),
                        connect_ms: Some(ms(connect_dur)),
                        verify_ms: Some(ms(verify_dur)),
                        fingerprint: None,
                    });
                    retry_hedges.push_back((cand, stream, connect_dur));
                    continue;
                }
                match result {
                    Ok(probe) => {
                        let fp = probe.fingerprint();
                        match verdict(pinned, &probe.key_blob) {
                            KeyVerdict::Match => {
                                diag.verbose(|| format!("verified {} {fp} in {} ms", cand.label(), ms(verify_dur)));
                                attempts.push(AttemptRecord { candidate: cand.clone(), outcome: "verified".to_string(), connect_ms: Some(ms(connect_dur)), verify_ms: Some(ms(verify_dur)), fingerprint: Some(fp) });
                                return Ok(RaceWin { candidate: cand, stream, probe, connect_ms: ms(connect_dur), verify_ms: ms(verify_dur), attempts });
                            }
                            KeyVerdict::Mismatch | KeyVerdict::Revoked => {
                                let what = if verdict(pinned, &probe.key_blob) == KeyVerdict::Revoked { "a REVOKED key" } else { "a key that is not pinned for this host" };
                                diag.warn(&format!("{} presented {what} ({} {fp}); candidate discarded", cand.label(), probe.algorithm));
                                attempts.push(AttemptRecord { candidate: cand, outcome: format!("host key mismatch ({})", probe.algorithm), connect_ms: Some(ms(connect_dur)), verify_ms: Some(ms(verify_dur)), fingerprint: Some(fp) });
                            }
                        }
                    }
                    Err(e) => {
                        diag.verbose(|| format!("unverified {} after {} ms: {e}", cand.label(), ms(verify_dur)));
                        attempts.push(AttemptRecord { candidate: cand, outcome: format!("unverified: {e}"), connect_ms: Some(ms(connect_dur)), verify_ms: Some(ms(verify_dur)), fingerprint: None });
                    }
                }
                drop(stream);
            }
            Some(done) = late_set.join_next(), if !late_set.is_empty() => {
                if let Ok((class, cands)) = done {
                    higher_lookups -= usize::from(class != PathClass::Tailnet);
                    for c in cands {
                        add(&mut pending, &mut seen, c);
                    }
                }
            }
            () = tokio::time::sleep_until(wake) => {}
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Production plumbing
// ---------------------------------------------------------------------------------------------

/// TCP dialer.
pub struct TcpDialer;

impl Dialer for TcpDialer {
    type Stream = tokio::net::TcpStream;

    fn connect(&self, addr: SocketAddr) -> BoxFuture<std::io::Result<Self::Stream>> {
        Box::pin(async move {
            let s = tokio::net::TcpStream::connect(addr).await?;
            let _ = s.set_nodelay(true);
            Ok(s)
        })
    }

    fn probe(&self, addr: SocketAddr, algorithms: Vec<String>) -> BoxFuture<Result<HostKeyProbe, ProbeError>> {
        Box::pin(async move {
            let mut s = tokio::net::TcpStream::connect(addr).await?;
            let _ = s.set_nodelay(true);
            probe_host_key(&mut s, &algorithms).await
        })
    }
}

/// Live interfaces from the platform snapshot (Up USB4/Thunderbolt adapters only).
#[must_use]
pub fn live_usb4_interfaces() -> Vec<Usb4Interface> {
    try_live_usb4_interfaces().unwrap_or_default()
}

/// Like [`live_usb4_interfaces`], but `None` when the platform snapshot could not be read, so a caller can
/// tell "no adapter is up" (`Some(empty)`) from "could not look" (`None`).
#[must_use]
pub fn try_live_usb4_interfaces() -> Option<Vec<Usb4Interface>> {
    let snapshot = crate::platform::collect_platform_snapshot(false).ok()?;
    Some(live_from_snapshot(snapshot))
}

fn live_from_snapshot(snapshot: crate::platform::PlatformThunderboltSnapshot) -> Vec<Usb4Interface> {
    snapshot
        .adapters
        .into_iter()
        .filter(|a| a.operational_status == "Up")
        .map(|a| Usb4Interface {
            index: a.interface_index,
            guid: a
                .adapter_guid
                .trim_matches(|c| c == '{' || c == '}')
                .to_ascii_lowercase(),
            alias: a.interface_alias,
            addresses: a
                .addresses
                .iter()
                .filter_map(|e| e.address.split('%').next().and_then(|s| s.parse().ok()))
                .collect(),
            neighbors: a
                .neighbors
                .iter()
                .filter(|n| {
                    let mac = n.link_layer_address.replace(['-', ':'], "");
                    !mac.is_empty() && mac.chars().any(|c| c != '0')
                })
                .filter_map(|n| n.ip_address.split('%').next().and_then(|s| s.parse().ok()))
                .collect(),
        })
        .collect()
}

/// The source address the OS would use to reach `dst`: a connected UDP socket sends nothing, but
/// the OS runs its route and source selection for it. Windows uses the strong host model, so the
/// source belongs to the egress interface.
#[must_use]
pub fn os_egress_source(dst: IpAddr) -> Option<IpAddr> {
    let bind: SocketAddr = match dst {
        IpAddr::V4(_) => SocketAddr::new(IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED), 0),
        IpAddr::V6(_) => SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0),
    };
    let sock = std::net::UdpSocket::bind(bind).ok()?;
    sock.connect(SocketAddr::new(dst, 9)).ok()?;
    sock.local_addr().ok().map(|a| a.ip())
}

/// Resolves an absolute name; blocking (getaddrinfo).
pub trait NameResolver: Send + Sync + 'static {
    fn resolve(&self, fqdn: &str) -> Vec<IpAddr>;
}

/// getaddrinfo through the standard library.
pub struct SystemResolver;

impl NameResolver for SystemResolver {
    fn resolve(&self, fqdn: &str) -> Vec<IpAddr> {
        use std::net::ToSocketAddrs;
        (fqdn, 0u16)
            .to_socket_addrs()
            .map(|it| it.map(|a| a.ip()).collect())
            .unwrap_or_default()
    }
}

/// The host names to look up under the LAN and tailnet domains: the peer's name, its registry aliases that are
/// single labels, and the name the caller typed. A name is only a lead: the pinned key decides who answered.
#[must_use]
pub fn lookup_labels(canonical: &str, typed: &str, peers: &[PeerRegistryEntry]) -> Vec<String> {
    let aliases = peers
        .iter()
        .find(|p| p.name.eq_ignore_ascii_case(canonical))
        .into_iter()
        .flat_map(|p| p.aliases.iter().map(String::as_str));
    let mut labels = vec![canonical.to_ascii_lowercase()];
    for name in aliases.chain([typed]) {
        let label = name.to_ascii_lowercase();
        let single = !label.is_empty()
            && !label.starts_with('-')
            && label.chars().all(|c| c.is_ascii_alphanumeric() || c == '-');
        if single && !labels.contains(&label) {
            labels.push(label);
        }
    }
    labels
}

/// Builds the late DNS lookups for the allowed classes.
pub fn dns_lookups(
    resolver: Arc<dyn NameResolver>,
    hosts: &[String],
    port: u16,
    allowed: &[PathClass],
    lan_domain: &str,
    tailnet_domain: &str,
) -> Vec<LateCandidates> {
    hosts
        .iter()
        .flat_map(|host| dns_names(host, lan_domain, tailnet_domain))
        .filter(|(class, _)| allowed.contains(class))
        .map(|(class, name)| {
            let resolver = Arc::clone(&resolver);
            let fut: BoxFuture<Vec<Candidate>> = Box::pin(async move {
                let addrs = tokio::task::spawn_blocking(move || resolver.resolve(&name))
                    .await
                    .unwrap_or_default();
                interleave_families(&addrs)
                    .into_iter()
                    .map(|ip| Candidate {
                        addr: SocketAddr::new(ip, port),
                        class,
                        source: if class == PathClass::Lan {
                            CandidateSource::LanDns
                        } else {
                            CandidateSource::TailnetDns
                        },
                        interface: None,
                        hinted: false,
                    })
                    .collect()
            });
            (class, fut)
        })
        .collect()
}

/// Fires `ping ff02::1%<zone>` on each interface where no deterministic peer address is a known
/// neighbour, then after `settle` returns the neighbour leads that appeared. The SYN to a
/// deterministic address already triggers neighbour discovery, so this only matters for a peer
/// that has not re-applied its deterministic addresses (for example after a replug).
pub fn wake_and_rescan(peer: PeerTarget, interfaces: Vec<Usb4Interface>, settle: Duration) -> Option<LateCandidates> {
    let cold: Vec<&Usb4Interface> = interfaces
        .iter()
        .filter(|i| !peer.link_locals.iter().any(|(ip, _)| i.neighbors.contains(ip)))
        .collect();
    if cold.is_empty() {
        return None;
    }
    for iface in &cold {
        let mut cmd = if cfg!(windows) {
            let mut c = crate::platform::hidden_command("ping");
            c.args(["-6", "-n", "1", "-w", "500", &format!("ff02::1%{}", iface.index)]);
            c
        } else {
            let mut c = crate::platform::hidden_command("ping");
            c.args(["-6", "-c", "1", "-W", "1", &format!("ff02::1%{}", iface.alias)]);
            c
        };
        cmd.stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        // Reaped by a detached thread; the result does not matter, only the neighbour entries.
        if let Ok(mut child) = cmd.spawn() {
            std::thread::spawn(move || {
                let _ = child.wait();
            });
        }
    }
    let known: HashSet<Ipv6Addr> = interfaces.iter().flat_map(|i| i.neighbors.iter().copied()).collect();
    let rescan: BoxFuture<Vec<Candidate>> = Box::pin(async move {
        tokio::time::sleep(settle).await;
        let now = tokio::task::spawn_blocking(live_usb4_interfaces)
            .await
            .unwrap_or_default();
        now.iter().flat_map(|i| neighbor_leads(&peer, i, &known)).collect()
    });
    Some((PathClass::Usb4, rescan))
}

/// Copies stdin to the socket and the socket to stdout until the server closes, then exits.
/// stdout carries only SSH bytes and is flushed after every write.
pub fn relay_stdio(stream: std::net::TcpStream) -> ! {
    use std::io::{Read, Write};
    let upstream = stream.try_clone();
    if let Ok(mut up) = upstream {
        std::thread::spawn(move || {
            let mut stdin = std::io::stdin().lock();
            let mut buf = vec![0u8; 64 * 1024];
            loop {
                match stdin.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        if up.write_all(&buf[..n]).is_err() {
                            break;
                        }
                    }
                }
            }
            let _ = up.shutdown(std::net::Shutdown::Write);
        });
    }
    let mut down = stream;
    let mut stdout = std::io::stdout().lock();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        match down.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if stdout.write_all(&buf[..n]).and_then(|()| stdout.flush()).is_err() {
                    break;
                }
            }
        }
    }
    let _ = stdout.flush();
    std::process::exit(0)
}

// ---------------------------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------------------------

/// Parsed `connect` options.
#[derive(Debug, Clone)]
pub struct ConnectArgs {
    pub host: String,
    pub port: Option<u16>,
    pub paths: Vec<PathClass>,
    /// True when `--path` was given; see `ConnectArgs::effective_paths`.
    pub paths_explicit: bool,
    pub host_key_alias: Option<String>,
    pub known_hosts: Vec<PathBuf>,
    pub registry: Option<PathBuf>,
    pub hint_file: Option<PathBuf>,
    pub no_hint: bool,
    pub resolve_only: bool,
    pub verbose: bool,
    pub lan_domain: String,
    pub tailnet_domain: String,
    pub race: RaceConfig,
    /// Relays to try in the specified order (`--via`).
    pub via: Vec<RelaySpec>,
    /// At home try a cable to a relay before using the local LAN.
    pub prefer_usb4_relay: bool,
    /// Budget of each non-final direct phase.
    pub direct_budget: Duration,
    /// Budget of each relay.
    pub relay_timeout: Duration,
    /// The ssh client that runs relay tunnels.
    pub ssh_program: PathBuf,
    /// `--location away`: the tailnet before the relays (owner route order away from home).
    pub away: bool,
    /// True when `--location` was given; otherwise [`LOCATION_ENV`] decides.
    pub location_explicit: bool,
    /// `--no-routed`: only what a cable to this host carries; see `ConnectArgs::scoped`.
    pub no_routed: bool,
}

impl ConnectArgs {
    /// The path classes of this run: what `--path` says, else the registry's `paths` for the peer, else all.
    fn effective_paths(&self, peers: &[PeerRegistryEntry], canonical: &str) -> Vec<PathClass> {
        let registry = peers
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(canonical))
            .and_then(|p| p.paths.as_ref());
        match registry {
            Some(allowed) if !self.paths_explicit => {
                self.paths.iter().copied().filter(|c| allowed.contains(c)).collect()
            }
            _ => self.paths.clone(),
        }
    }

    /// The `known_hosts` name this run checks the host key against: `--host-key-alias`, else the registry's
    /// `hostKeyAlias` for the peer, else its name. `ssh-config` writes the same registry value as `HostKeyAlias`.
    /// Exactly this name is looked up: a key stored under another spelling is not accepted.
    fn key_alias(&self, peers: &[PeerRegistryEntry], canonical: &str) -> String {
        if let Some(explicit) = &self.host_key_alias {
            return explicit.clone();
        }
        peers
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(canonical))
            .map_or_else(|| canonical.to_string(), PeerRegistryEntry::key_name)
    }

    /// With `--no-routed`, keeps only what a cable to this host itself carries: the direct pairwise address,
    /// the link-locals and the neighbour leads. Routed /30 ends and ULAs are dropped, since either can be
    /// reached through another host.
    fn scoped(&self, mut target: PeerTarget) -> PeerTarget {
        if self.no_routed {
            target.routed_v4.clear();
            target.ulas.clear();
        }
        target
    }

    /// The hint file, unless this run neither reads nor writes one. `--no-routed` is such a run: hints are
    /// keyed by host and path classes, so a narrowed run would drop or replace the plain `connect`'s.
    fn hint_path(&self) -> Option<PathBuf> {
        if self.no_hint || self.no_routed {
            return None;
        }
        self.hint_file.clone().or_else(default_hint_file)
    }

    /// Return both the phase order and the first-hop constraint for this connection.
    pub(crate) fn relay_plan(&self, depth_reached: bool, away: bool) -> (Vec<Phase>, bool) {
        if self.prefer_usb4_relay && !away && !depth_reached && !self.via.is_empty() {
            (crate::ssh_relay::usb4_relay_phases(&self.paths), true)
        } else {
            (phase_plan(&self.paths, &self.via, depth_reached, away), false)
        }
    }
}

/// Usage for `connect`; printed to stderr so stdout stays an SSH stream.
pub const CONNECT_USAGE: &str = "USAGE: pcai-tb connect <host> [OPTIONS]   (an ssh ProxyCommand)

  --port <n>                 Port (ssh passes %p); default: registry sshPort, else 22
  --path <list>              Restrict path classes: usb4,lan,tailnet (default: all)
  --no-routed                Only addresses on a cable to this host: no routed /30 end, no ULA, no --via, and
                             no hint is read or written
  --host-key-alias <alias>   known_hosts name to verify against (default: canonical host)
  --known-hosts <file>       known_hosts file to read (repeatable; default ~/.ssh/known_hosts{,2})
  --registry <path>          thunderbolt-peers.json (then env PCAI_TB_REGISTRY, then the per-OS default)
  --hint-file <path>         Last-good-path hint file; --no-hint disables hints
  --lan-domain <d>           Default lan.dtmventures.com
  --tailnet-domain <d>       Default vpn.dtmventures.com
  --connect-timeout-ms <ms>  Per-candidate TCP connect timeout (default 3000)
  --verify-timeout-ms <ms>   Host-key probe timeout ceiling (default: the deadline; a hedge
                             uses a shorter timeout while other candidates are waiting)
  --deadline-ms <ms>         Whole selection budget (default 50000); keep below ssh ConnectTimeout
  --stagger-ms <ms>          RFC 8305 connection attempt delay (default 250)
  --via <relay>[:usb4|:lan]  After direct usb4/lan and before the tailnet, reach the host through this fleet host
                             (repeatable, tried in order). usb4 (default): the relay dials the pairwise /30 of its
                             USB4 link to the host; lan: the host's LAN name. The relay's own first hop is
                             direct usb4/lan only. Ignored inside a relay hop (one hop deep).
  --prefer-usb4-relay        At home with --via, try direct USB4, then a USB4 first hop to the relay,
                             then direct LAN and finally tailnet. Away keeps the usual order.
  --direct-budget-ms <ms>    With --via: budget per non-final direct phase (default 15000)
  --relay-timeout-ms <ms>    With --via: time for each relay, including its host-key probe (default 15000)
  --ssh-program <path>       ssh client for relay tunnels (default: ssh on PATH)
  --location home|away       With --via: home (default) tries relays before the tailnet, away after it.
                             Without the flag, env PCAI_FLEET_LOCATION (home|away) decides
  --resolve-only             Print the verified path as JSON instead of relaying
  -v                         Diagnostics on stderr";

/// Environment variable that sets `--location` when the flag is absent, so the static ssh config that
/// `ssh-config` writes can follow a roaming host (gateway-MAC detection is not wired in yet).
pub const LOCATION_ENV: &str = "PCAI_FLEET_LOCATION";

/// `--location` when given, else [`LOCATION_ENV`] (`home` or `away`; unset or empty is home).
///
/// # Errors
/// Fails on any other value of the variable: a mistyped location must not silently pick the home order.
pub fn resolve_away(flag: Option<bool>, env: Option<&str>) -> anyhow::Result<bool> {
    if let Some(away) = flag {
        return Ok(away);
    }
    match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "home") => Ok(false),
        Some("away") => Ok(true),
        Some(other) => anyhow::bail!("{LOCATION_ENV} must be home or away, not '{other}'"),
    }
}

/// The route order a `connect` run uses. The location only orders relays against the tailnet, so it is
/// read (and [`LOCATION_ENV`] validated) only when relays apply: `--via` given, outside a relay hop. A
/// mistyped variable then fails only the relayed aliases, not every ssh to the fleet.
///
/// # Errors
/// Fails when relays apply and the variable holds something other than `home` or `away`.
pub fn effective_away(args: &ConnectArgs, depth_reached: bool, env: Option<&str>) -> anyhow::Result<bool> {
    if args.via.is_empty() || depth_reached {
        return Ok(args.away);
    }
    resolve_away(args.location_explicit.then_some(args.away), env)
}

#[cfg(test)]
mod location_tests;

/// Parses `connect` arguments (everything after the subcommand).
///
/// # Errors
/// Fails on unknown options, missing values or an invalid number.
pub fn parse_connect_args(args: &[String]) -> anyhow::Result<ConnectArgs> {
    let mut host = None;
    let mut parsed = ConnectArgs {
        host: String::new(),
        port: None,
        paths: vec![PathClass::Usb4, PathClass::Lan, PathClass::Tailnet],
        paths_explicit: false,
        host_key_alias: None,
        known_hosts: Vec::new(),
        registry: None,
        hint_file: None,
        no_hint: false,
        resolve_only: false,
        verbose: false,
        lan_domain: DEFAULT_LAN_DOMAIN.to_string(),
        tailnet_domain: DEFAULT_TAILNET_DOMAIN.to_string(),
        race: RaceConfig::default(),
        via: Vec::new(),
        prefer_usb4_relay: false,
        direct_budget: Duration::from_millis(15_000),
        relay_timeout: Duration::from_millis(15_000),
        ssh_program: PathBuf::from("ssh"),
        away: false,
        location_explicit: false,
        no_routed: false,
    };
    let mut i = 0;
    let mut verify_explicit = false;
    let value = |i: &mut usize, flag: &str| -> anyhow::Result<String> {
        *i += 1;
        args.get(*i)
            .filter(|v| !v.starts_with("--"))
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("missing value for {flag}"))
    };
    let millis = |raw: String, flag: &str| -> anyhow::Result<Duration> {
        let n: u64 = raw
            .parse()
            .map_err(|e| anyhow::anyhow!("invalid {flag} '{raw}': {e}"))?;
        anyhow::ensure!((1..=600_000).contains(&n), "{flag} must be 1..=600000 ms");
        Ok(Duration::from_millis(n))
    };
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--port" | "-p" => {
                let raw = value(&mut i, flag)?;
                let port: u16 = raw.parse().map_err(|e| anyhow::anyhow!("invalid port '{raw}': {e}"))?;
                anyhow::ensure!(port != 0, "port must be 1..=65535");
                parsed.port = Some(port);
            }
            "--path" => {
                parsed.paths_explicit = true;
                let raw = value(&mut i, flag)?;
                if raw.eq_ignore_ascii_case("auto") || raw.eq_ignore_ascii_case("all") {
                    continue_paths_all(&mut parsed.paths);
                } else {
                    let mut list = Vec::new();
                    for part in raw.split(',').filter(|p| !p.trim().is_empty()) {
                        let class = PathClass::parse(part)?;
                        if !list.contains(&class) {
                            list.push(class);
                        }
                    }
                    anyhow::ensure!(!list.is_empty(), "--path needs at least one class");
                    parsed.paths = list;
                }
            }
            "--host-key-alias" => parsed.host_key_alias = Some(value(&mut i, flag)?),
            "--known-hosts" => parsed.known_hosts.push(PathBuf::from(value(&mut i, flag)?)),
            "--registry" => parsed.registry = Some(PathBuf::from(value(&mut i, flag)?)),
            "--hint-file" => parsed.hint_file = Some(PathBuf::from(value(&mut i, flag)?)),
            "--no-hint" => parsed.no_hint = true,
            "--no-routed" => parsed.no_routed = true,
            "--lan-domain" => parsed.lan_domain = value(&mut i, flag)?,
            "--tailnet-domain" => parsed.tailnet_domain = value(&mut i, flag)?,
            "--connect-timeout-ms" => parsed.race.connect_timeout = millis(value(&mut i, flag)?, flag)?,
            "--verify-timeout-ms" => {
                parsed.race.verify_timeout = millis(value(&mut i, flag)?, flag)?;
                verify_explicit = true;
            }
            "--deadline-ms" => parsed.race.deadline = millis(value(&mut i, flag)?, flag)?,
            "--stagger-ms" => parsed.race.stagger = millis(value(&mut i, flag)?, flag)?,
            "--prefer-usb4-relay" => parsed.prefer_usb4_relay = true,
            "--via" => {
                let spec = RelaySpec::parse(&value(&mut i, flag)?)?;
                if !parsed.via.contains(&spec) {
                    parsed.via.push(spec);
                }
            }
            "--direct-budget-ms" => parsed.direct_budget = millis(value(&mut i, flag)?, flag)?,
            "--relay-timeout-ms" => parsed.relay_timeout = millis(value(&mut i, flag)?, flag)?,
            "--ssh-program" => parsed.ssh_program = PathBuf::from(value(&mut i, flag)?),
            "--location" => {
                parsed.location_explicit = true;
                parsed.away = match value(&mut i, flag)?.to_ascii_lowercase().as_str() {
                    "home" => false,
                    "away" => true,
                    other => anyhow::bail!("--location must be home or away, not '{other}'"),
                }
            }
            "--resolve-only" => parsed.resolve_only = true,
            "-v" | "--verbose" => parsed.verbose = true,
            other if other.starts_with('-') => anyhow::bail!("unknown connect option '{other}'"),
            other => {
                anyhow::ensure!(host.is_none(), "unexpected argument '{other}'");
                host = Some(other.to_string());
            }
        }
        i += 1;
    }
    if !verify_explicit {
        // A loaded Windows sshd took 39 s to send its banner on 2026-12-01; a fixed 30 s probe
        // timeout would fail every candidate while the selection deadline still had time.
        parsed.race.verify_timeout = parsed.race.deadline;
    }
    parsed.host = host.ok_or_else(|| anyhow::anyhow!("connect needs a host name"))?;
    anyhow::ensure!(
        !parsed.prefer_usb4_relay || !parsed.via.is_empty(),
        "--prefer-usb4-relay requires at least one --via"
    );
    anyhow::ensure!(
        !parsed.no_routed || parsed.via.is_empty(),
        "--no-routed leaves out paths through another host, so it takes no --via"
    );
    anyhow::ensure!(
        parsed.host.parse::<IpAddr>().is_err(),
        "connect takes a fleet host name, not an IP address"
    );
    Ok(parsed)
}

fn continue_paths_all(paths: &mut Vec<PathClass>) {
    *paths = vec![PathClass::Usb4, PathClass::Lan, PathClass::Tailnet];
}

/// Output of `--resolve-only`.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolveReport {
    pub schema: &'static str,
    pub host: String,
    pub host_key_alias: String,
    pub port: u16,
    pub paths: Vec<PathClass>,
    pub hint: HintStatus,
    pub selected: Option<Candidate>,
    pub fingerprint: Option<String>,
    pub server_ident: Option<String>,
    pub connect_ms: Option<u64>,
    pub verify_ms: Option<u64>,
    pub total_ms: u64,
    pub error: Option<String>,
    pub attempts: Vec<AttemptRecord>,
    /// The relay that carried the session (--via), when one did.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub via: Option<RelayAttempt>,
    /// Every relay tried, in order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub relay_attempts: Vec<RelayAttempt>,
}

/// This host's canonical fleet name (the OS host name matched against the registry, as `ssh-config` and the
/// handshake derive it, so both ends compute the same pairwise /30) and the registry's hosts.
fn fleet(registry: Option<&Path>) -> (String, Vec<PeerRegistryEntry>) {
    let peers = load_peer_registry_checked(registry)
        .ok()
        .and_then(|(r, _)| r)
        .map(|r| r.fleet_peers)
        .unwrap_or_default();
    (canonicalize_peer_name(&local_hostname(), &peers), peers)
}

/// Runs `pcai-tb connect`. On success with relaying this never returns.
///
/// # Errors
/// Fails on bad arguments or registry errors; selection failures exit with status 255.
pub async fn run_connect(raw_args: &[String]) -> anyhow::Result<()> {
    if raw_args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("{CONNECT_USAGE}");
        return Ok(());
    }
    let mut args = parse_connect_args(raw_args)?;
    let t0 = std::time::Instant::now();
    let diag = Diagnostics { verbose: args.verbose };
    let id = resolve_peer_identity(Some(&args.host), None, args.registry.as_deref())?;
    let port = args.port.unwrap_or(id.ssh_port);
    let (local_name, peers) = fleet(args.registry.as_deref());
    let fleet: Vec<String> = peers.iter().map(|p| p.name.to_ascii_lowercase()).collect();
    let target = PeerTarget::from_identity(&id, port)
        .with_pairwise_v4_in(&local_name, &id.pool())
        .with_routed_v4_in(&local_name, &fleet, &id.pool());
    let target = args.scoped(target);
    args.paths = args.effective_paths(&peers, &target.canonical);
    let alias = args.key_alias(&peers, &target.canonical);
    let files = if args.known_hosts.is_empty() {
        default_known_hosts_files()
    } else {
        args.known_hosts.clone()
    };
    let pinned = pinned_keys_for(&alias, &load_known_hosts(&files));
    diag.verbose(|| {
        format!(
            "{} (alias {alias}, port {port}, known peer {}): pinned types [{}] from {} file(s)",
            target.canonical,
            target.known,
            pinned.key_types().join(","),
            files.len()
        )
    });

    let depth_reached = relay_depth_reached();
    if depth_reached && !args.via.is_empty() {
        diag.verbose(|| "inside a relay's first hop: --via ignored (relays are one hop deep)".to_string());
    }
    let away = effective_away(&args, depth_reached, std::env::var(LOCATION_ENV).ok().as_deref())?;
    let (phases, prefer_cable) = args.relay_plan(depth_reached, away);
    let interfaces = if args.paths.contains(&PathClass::Usb4) {
        live_usb4_interfaces()
    } else {
        Vec::new()
    };
    let hint_path = args.hint_path();
    let key = hint_key(&target.canonical, &args.paths);
    let hint = hint_path.as_deref().and_then(|p| read_hint(p, &key));
    let mut hint_status = HintStatus::None;
    let mut hinted_addr = None;
    // Builds one direct phase's candidates. The hint joins the first phase that allows its class.
    let candidates_for = |classes: &[PathClass]| -> (Vec<Candidate>, Vec<LateCandidates>) {
        let mut initial = if classes.contains(&PathClass::Usb4) {
            usb4_candidates(&target, &interfaces, &os_egress_source)
        } else {
            Vec::new()
        };
        if let (Some(path), Some(h)) = (&hint_path, &hint) {
            if hinted_addr.is_none() {
                let (cand, status) = hint_candidate(h, port, classes, &interfaces, &initial);
                if status != HintStatus::DroppedPathExcluded || hint_status == HintStatus::None {
                    hint_status = status.clone();
                }
                if let Some(c) = cand {
                    hinted_addr = Some(c.addr);
                    initial.retain(|x| x.addr != c.addr);
                    initial.insert(0, c);
                } else if !matches!(
                    status,
                    HintStatus::DroppedPathExcluded | HintStatus::SkippedUsb4Available
                ) {
                    diag.verbose(|| format!("hint dropped: {status:?}"));
                    let _ = write_hint(path, &key, None);
                }
            }
        }
        let mut late = dns_lookups(
            Arc::new(SystemResolver),
            &lookup_labels(&target.canonical, &args.host, &peers),
            port,
            classes,
            &args.lan_domain,
            &args.tailnet_domain,
        );
        if classes.contains(&PathClass::Usb4) {
            if let Some(w) = wake_and_rescan(target.clone(), interfaces.clone(), Duration::from_millis(600)) {
                late.push(w);
            }
        }
        diag.verbose(|| {
            format!(
                "phase {classes:?}: {} usb4 interface(s), {} immediate candidate(s)",
                interfaces.len(),
                initial.len()
            )
        });
        (initial, late)
    };
    let relay_plans: Vec<RelayPlan> = if phases.contains(&Phase::Relays) {
        let self_exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("pcai-tb"));
        let pass = RelayPassthrough {
            usb4_only: prefer_cable,
            registry: args.registry.clone(),
            known_hosts: args.known_hosts.clone(),
            lan_domain: (args.lan_domain != DEFAULT_LAN_DOMAIN).then(|| args.lan_domain.clone()),
        };
        // Aliases resolve to the registry name, as the target did, before any address is derived.
        let known_peers = load_peer_registry_checked(args.registry.as_deref())?
            .0
            .map(|r| r.fleet_peers)
            .unwrap_or_default();
        args.via
            .iter()
            .map(|spec| {
                let spec = spec.clone().canonicalized(&known_peers);
                let plan = spec
                    .target_address_in(&target.canonical, &args.lan_domain, &id.pool())
                    .and_then(|address| {
                        let cmd = relay_command(
                            &args.ssh_program,
                            &self_exe,
                            &spec,
                            &address,
                            port,
                            args.relay_timeout,
                            &pass,
                        )?;
                        Ok((address, cmd))
                    });
                (spec, plan)
            })
            .collect()
    } else {
        Vec::new()
    };
    let budgets = Budgets {
        total: args.race.deadline,
        direct: args.direct_budget,
        per_relay: args.relay_timeout,
    };

    if phases.contains(&Phase::Relays) {
        contain_relay_children();
    }
    let outcome = select_route(
        Arc::new(source::ScopedDialer::new(
            &target,
            &interfaces,
            args.registry.as_deref(),
            args.race.connect_timeout,
        )),
        Arc::new(SshRelayLauncher),
        &phases,
        candidates_for,
        relay_plans,
        &pinned,
        &args.race,
        &budgets,
        &diag,
    )
    .await;
    diag.verbose(|| format!("hint {hint_status:?}"));
    let total_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    match outcome {
        Ok(Selected::Relay(win)) => {
            diag.verbose(|| {
                format!(
                    "selected relay {} ({:?}) in {total_ms} ms",
                    win.spec.relay, win.spec.second_hop
                )
            });
            if args.resolve_only {
                let report = ResolveReport {
                    schema: "pcai.ssh-resolve/v1",
                    host: target.canonical,
                    host_key_alias: alias,
                    port,
                    paths: args.paths,
                    hint: hint_status,
                    fingerprint: Some(win.probe.fingerprint()),
                    server_ident: Some(win.probe.server_ident.clone()),
                    selected: None,
                    via: win.attempts.last().cloned(),
                    connect_ms: None,
                    verify_ms: Some(win.probe_ms),
                    total_ms,
                    error: None,
                    attempts: Vec::new(),
                    relay_attempts: win.attempts,
                };
                println!("{}", serde_json::to_string_pretty(&report)?);
                return Ok(());
            }
            hand_over(&win.command)
        }
        Ok(Selected::Direct(win, relays_tried)) => {
            if let Some(path) = &hint_path {
                let hint = PathHint {
                    class: win.candidate.class,
                    source: win.candidate.source,
                    address: win.candidate.addr.ip(),
                    port,
                    interface_guid: win.candidate.interface.as_ref().map(|i| i.guid.clone()),
                    interface_index: win.candidate.interface.as_ref().map(|i| i.index),
                    fingerprint: win.probe.fingerprint(),
                    recorded_utc: chrono::Utc::now().to_rfc3339(),
                };
                let _ = write_hint(path, &key, Some(&hint));
            }
            diag.verbose(|| {
                format!(
                    "selected {} from {:?} in {total_ms} ms (connect {} ms, verify {} ms)",
                    win.candidate.label(),
                    win.stream.local_addr().ok(),
                    win.connect_ms,
                    win.verify_ms
                )
            });
            if args.resolve_only {
                let report = ResolveReport {
                    schema: "pcai.ssh-resolve/v1",
                    host: target.canonical,
                    host_key_alias: alias,
                    port,
                    paths: args.paths,
                    hint: hint_status,
                    fingerprint: Some(win.probe.fingerprint()),
                    server_ident: Some(win.probe.server_ident.clone()),
                    selected: Some(win.candidate),
                    via: None,
                    connect_ms: Some(win.connect_ms),
                    verify_ms: Some(win.verify_ms),
                    total_ms,
                    error: None,
                    attempts: win.attempts,
                    relay_attempts: relays_tried,
                };
                println!("{}", serde_json::to_string_pretty(&report)?);
                return Ok(());
            }
            let std_stream = win.stream.into_std()?;
            std_stream.set_nonblocking(false)?;
            relay_stdio(std_stream)
        }
        Err(failure) => {
            if let (Some(path), Some(addr)) = (&hint_path, hinted_addr) {
                if failure.direct_attempts().iter().any(|a| a.candidate.addr == addr) {
                    let _ = write_hint(path, &key, None);
                }
            }
            if args.resolve_only {
                let report = ResolveReport {
                    schema: "pcai.ssh-resolve/v1",
                    host: target.canonical.clone(),
                    host_key_alias: alias.clone(),
                    port,
                    paths: args.paths.clone(),
                    hint: hint_status,
                    selected: None,
                    via: None,
                    fingerprint: None,
                    server_ident: None,
                    connect_ms: None,
                    verify_ms: None,
                    total_ms,
                    error: Some(failure.reason()),
                    attempts: failure.direct_attempts(),
                    relay_attempts: failure.relays.clone(),
                };
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
            eprintln!(
                "pcai-tb connect: no verified path to {} (alias {alias}, port {port}) after {total_ms} ms: {}; {} attempt(s){}",
                target.canonical,
                failure.reason(),
                failure.direct_attempts().len() + failure.relays.len(),
                if args.verbose { "" } else { "; rerun with -v for details" }
            );
            if pinned.accepted.is_empty() {
                eprintln!(
                    "pcai-tb connect: no key is pinned for '{alias}'; copy a trusted key with `pcai-tb ssh-known-hosts --seed`"
                );
            }
            std::process::exit(if args.resolve_only { 1 } else { 255 });
        }
    }
}

#[cfg(test)]
mod usb4_pairwise_tests;

#[cfg(test)]
mod usb4_routed_tests;

/// Tests for candidate building, hints and the race. Review register:
/// tests/ssh-resolver-review.json.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::known_hosts::parse_known_hosts;
    use std::sync::Mutex;

    fn ll(s: &str) -> Ipv6Addr {
        s.parse().unwrap()
    }

    fn gen9() -> PeerTarget {
        PeerTarget {
            canonical: "dtm-p1gen9".to_string(),
            known: true,
            port: 22,
            link_locals: vec![
                (ll("fe80::5e:53:1"), CandidateSource::Usb4ShortLinkLocal),
                (ll("fe80::5e:53:3"), CandidateSource::Usb4HashLinkLocal),
            ],
            ulas: vec![ll("fd00:db8:1::1")],
            pairwise_v4: None,
            routed_v4: Vec::new(),
        }
    }

    fn usb4(index: u32, guid: &str, neighbors: &[&str]) -> Usb4Interface {
        Usb4Interface {
            index,
            guid: guid.to_string(),
            alias: format!("Ethernet {index}"),
            addresses: vec![IpAddr::V6(ll("fe80::5e:53:4")), IpAddr::V6(ll("fd00:db8:1::8"))],
            neighbors: neighbors.iter().map(|n| ll(n)).collect(),
        }
    }

    fn scope_of(c: &Candidate) -> u32 {
        match c.addr {
            SocketAddr::V6(v6) => v6.scope_id(),
            SocketAddr::V4(_) => 0,
        }
    }

    // Protects: link-local candidates carry the interface's CURRENT index and the deterministic
    // addresses come first, then neighbour leads. A replug (new ifIndex and GUID) yields
    // candidates on the new index only. Detects: a stale zone (the #459 failure: ssh pinned to an
    // interface instance that no longer exists). Needs: nothing (fake interface table).
    // Breadcrumb: src/ssh_connect.rs usb4_candidates.
    #[test]
    fn replug_moves_link_local_candidates_to_the_new_interface_index() {
        let before = usb4_candidates(&gen9(), &[usb4(6, "old-guid", &["fe80::5e:53:5"])], &|_| None);
        assert!(before.iter().all(|c| scope_of(c) == 6));
        assert_eq!(before[0].source, CandidateSource::Usb4ShortLinkLocal);
        assert_eq!(before[1].source, CandidateSource::Usb4HashLinkLocal);
        assert_eq!(before[2].source, CandidateSource::Usb4Neighbor);
        let after = usb4_candidates(
            &gen9(),
            &[usb4(23, "new-guid", &["fe80::f21c:71ff:fe93:eb7b"])],
            &|_| None,
        );
        assert!(after.iter().all(|c| scope_of(c) == 23), "{after:?}");
        assert!(after.iter().all(|c| c.interface.as_ref().unwrap().guid == "new-guid"));
        assert!(after
            .iter()
            .any(|c| c.addr.ip() == IpAddr::V6(ll("fe80::f21c:71ff:fe93:eb7b"))));
    }

    // Protects: a ULA is a candidate only when the OS would send to it from an address of a live
    // USB4 interface. Detects: a ULA connect that leaves through LAN or VPN on a network that
    // routes the same prefix (an unrelated host answering as "the peer"). Needs: nothing.
    // Breadcrumb: usb4_candidates.
    #[test]
    fn ula_requires_egress_proof_over_a_live_usb4_interface() {
        let ifaces = [usb4(6, "g", &[])];
        let via_usb4 = usb4_candidates(&gen9(), &ifaces, &|_| Some(IpAddr::V6(ll("fd00:db8:1::8"))));
        assert!(via_usb4.iter().any(|c| c.source == CandidateSource::Usb4Ula));
        let via_lan = usb4_candidates(&gen9(), &ifaces, &|_| Some(IpAddr::V6(ll("2001:db8::5"))));
        assert!(!via_lan.iter().any(|c| c.source == CandidateSource::Usb4Ula));
        let no_route = usb4_candidates(&gen9(), &ifaces, &|_| None);
        assert!(!no_route.iter().any(|c| c.source == CandidateSource::Usb4Ula));
    }

    // Protects: DNS names are absolute FQDNs under the LAN and tailnet domains, never the bare
    // host name. Detects: a lookup that hits the Tailscale hosts section (a 7-day stale cache)
    // or a search-suffix guess. Needs: nothing. Breadcrumb: dns_names, dns_lookups.
    #[tokio::test]
    async fn dns_lookups_use_only_absolute_fleet_domains() {
        struct Recording(Mutex<Vec<String>>);
        impl NameResolver for Recording {
            fn resolve(&self, fqdn: &str) -> Vec<IpAddr> {
                self.0.lock().unwrap().push(fqdn.to_string());
                Vec::new()
            }
        }
        let rec = Arc::new(Recording(Mutex::new(Vec::new())));
        let all = [PathClass::Usb4, PathClass::Lan, PathClass::Tailnet];
        for (_, f) in dns_lookups(
            Arc::clone(&rec) as Arc<dyn NameResolver>,
            &["dtm-p1gen9".to_string()],
            22,
            &all,
            DEFAULT_LAN_DOMAIN,
            DEFAULT_TAILNET_DOMAIN,
        ) {
            f.await;
        }
        let names = rec.0.lock().unwrap().clone();
        assert_eq!(
            names,
            ["dtm-p1gen9.lan.dtmventures.com.", "dtm-p1gen9.vpn.dtmventures.com."]
        );
        assert!(names
            .iter()
            .all(|n| n.ends_with('.') && n != "dtm-p1gen9" && n != "dtm-p1gen9."));
        // --path usb4 resolves nothing.
        rec.0.lock().unwrap().clear();
        assert!(dns_lookups(
            Arc::clone(&rec) as Arc<dyn NameResolver>,
            &["dtm-p1gen9".to_string()],
            22,
            &[PathClass::Usb4],
            "a",
            "b"
        )
        .is_empty());
    }

    // Protects: `connect` refuses an IP literal as the host. Detects: generated or hand-written
    // configs that smuggle an address back in. Needs: nothing. Breadcrumb: parse_connect_args.
    #[test]
    fn connect_refuses_ip_literal_hosts_and_parses_path_modes() {
        let args = |v: &[&str]| v.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        assert!(parse_connect_args(&args(&["192.0.2.1"])).is_err());
        assert!(parse_connect_args(&args(&["fe80::1"])).is_err());
        let p = parse_connect_args(&args(&["dtm-work", "--port", "31415", "--path", "lan,ts"])).unwrap();
        assert_eq!(p.port, Some(31415));
        assert_eq!(p.paths, [PathClass::Lan, PathClass::Tailnet]);
        assert!(parse_connect_args(&args(&["dtm-work", "--path", "wifi"])).is_err());
        // The probe timeout follows the deadline unless given, so a 39 s banner fits a 55 s budget.
        let p = parse_connect_args(&args(&["dtm-p1gen9", "--deadline-ms", "55000"])).unwrap();
        assert_eq!(p.race.verify_timeout, Duration::from_millis(55_000));
        let p = parse_connect_args(&args(&[
            "dtm-p1gen9",
            "--deadline-ms",
            "55000",
            "--verify-timeout-ms",
            "9000",
        ]))
        .unwrap();
        assert_eq!(p.race.verify_timeout, Duration::from_millis(9_000));
    }

    // Protects: LAN answers interleave families with IPv6 first and drop link-local/loopback.
    // Detects: an all-IPv6 wait before any IPv4 attempt. Needs: nothing.
    // Breadcrumb: interleave_families.
    #[test]
    fn dns_answers_interleave_families_ipv6_first() {
        let a: Vec<IpAddr> = ["192.0.2.1", "2001:db8::1", "2001:db8::2", "fe80::1", "192.0.2.1"]
            .iter()
            .map(|s| s.parse().unwrap())
            .collect();
        let out: Vec<String> = interleave_families(&a).iter().map(ToString::to_string).collect();
        assert_eq!(out, ["2001:db8::1", "192.0.2.1", "2001:db8::2"]);
    }

    fn hint(guid: Option<&str>, index: Option<u32>, address: &str, class: PathClass) -> PathHint {
        PathHint {
            class,
            source: CandidateSource::Usb4ShortLinkLocal,
            address: address.parse().unwrap(),
            port: 22,
            interface_guid: guid.map(str::to_string),
            interface_index: index,
            fingerprint: "SHA256:x".into(),
            recorded_utc: "2026-12-01T00:00:00Z".into(),
        }
    }

    // Protects: a USB4 hint is used only while its interface GUID AND index are live; a new
    // adapter instance drops it. Detects: a cached zone surviving a replug. Needs: nothing.
    // Breadcrumb: hint_candidate.
    #[test]
    fn hint_is_dropped_when_the_interface_instance_changes() {
        let all = [PathClass::Usb4, PathClass::Lan, PathClass::Tailnet];
        let h = hint(Some("old-guid"), Some(6), "fe80::5e:53:1", PathClass::Usb4);
        let (c, s) = hint_candidate(&h, 22, &all, &[usb4(6, "old-guid", &[])], &[]);
        assert_eq!(s, HintStatus::Used);
        assert_eq!(scope_of(&c.unwrap()), 6);
        let (c, s) = hint_candidate(&h, 22, &all, &[usb4(23, "new-guid", &[])], &[]);
        assert!(c.is_none());
        assert_eq!(s, HintStatus::DroppedInterfaceChanged);
        // Same GUID but a new index is also a different instance binding.
        let (_, s) = hint_candidate(&h, 22, &all, &[usb4(7, "old-guid", &[])], &[]);
        assert_eq!(s, HintStatus::DroppedInterfaceChanged);
        let (_, s) = hint_candidate(&h, 22, &[PathClass::Lan], &[usb4(6, "old-guid", &[])], &[]);
        assert_eq!(s, HintStatus::DroppedPathExcluded);
        let (_, s) = hint_candidate(&h, 2222, &all, &[usb4(6, "old-guid", &[])], &[]);
        assert_eq!(s, HintStatus::DroppedPortChanged);
        // A tailnet fallback hint is not tried first once a USB4 link is live again.
        let ts = hint(None, None, "198.51.100.2", PathClass::Tailnet);
        let (c, s) = hint_candidate(&ts, 22, &all, &[usb4(6, "old-guid", &[])], &[]);
        assert!(c.is_none());
        assert_eq!(s, HintStatus::SkippedUsb4Available);
        let (c, s) = hint_candidate(&ts, 22, &all, &[], &[]);
        assert_eq!((c.map(|c| c.class), s), (Some(PathClass::Tailnet), HintStatus::Used));
        assert_ne!(
            hint_key("dtm-p1gen9", &[PathClass::Tailnet]),
            hint_key("dtm-p1gen9", &all)
        );
    }

    // Protects: a cached USB4 ULA hint is used only when this run's egress proof built that same
    // ULA candidate on the same interface. Detects: `--path usb4` (or the USB4-first order)
    // connecting to a remembered ULA that the OS would now route over LAN or VPN, after the link
    // went away while its interface instance stayed. Needs: nothing. Breadcrumb: hint_candidate.
    #[test]
    fn usb4_ula_hint_requires_this_runs_egress_proof() {
        let all = [PathClass::Usb4, PathClass::Lan, PathClass::Tailnet];
        let mut h = hint(Some("g"), Some(6), "fd00:db8:1::1", PathClass::Usb4);
        h.source = CandidateSource::Usb4Ula;
        let ifaces = [usb4(6, "g", &[])];
        // Egress proof failed: usb4_candidates built only the link-locals.
        let unproven = usb4_candidates(&gen9(), &ifaces, &|_| Some(IpAddr::V6(ll("2001:db8::5"))));
        let (c, s) = hint_candidate(&h, 22, &[PathClass::Usb4], &ifaces, &unproven);
        assert!(c.is_none(), "{c:?}");
        assert_eq!(s, HintStatus::DroppedEgressUnproven);
        // Egress proof passed: the hint is the proven candidate, moved first.
        let proven = usb4_candidates(&gen9(), &ifaces, &|_| Some(IpAddr::V6(ll("fd00:db8:1::8"))));
        let (c, s) = hint_candidate(&h, 22, &all, &ifaces, &proven);
        assert_eq!(s, HintStatus::Used);
        assert_eq!(c.unwrap().addr.ip(), IpAddr::V6(ll("fd00:db8:1::1")));
    }

    // Protects: hints round-trip and a drop removes only that host. Detects: a corrupt or shared
    // hint file breaking every host. Needs: a temp directory. Breadcrumb: read_hint, write_hint.
    #[test]
    fn hint_file_round_trips_and_drops_per_host() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sub").join("hints.json");
        let h = hint(None, None, "198.51.100.2", PathClass::Tailnet);
        write_hint(&path, "dtm-p1gen9", Some(&h)).unwrap();
        write_hint(&path, "dtm-work", Some(&h)).unwrap();
        assert_eq!(read_hint(&path, "DTM-P1GEN9"), Some(h.clone()));
        write_hint(&path, "dtm-p1gen9", None).unwrap();
        assert_eq!(read_hint(&path, "dtm-p1gen9"), None);
        assert_eq!(read_hint(&path, "dtm-work"), Some(h));
        std::fs::write(&path, "not json").unwrap();
        assert_eq!(read_hint(&path, "dtm-work"), None);
    }

    // ---- race -------------------------------------------------------------------------------

    #[derive(Clone)]
    enum Conn {
        Ok(u64),
        Refused(u64),
        Hang,
    }

    #[derive(Clone)]
    struct Behaviour {
        connect: Conn,
        probe_ms: u64,
        key: Option<Vec<u8>>,
    }

    struct FakeDialer {
        by_addr: BTreeMap<String, Behaviour>,
        probes: Mutex<Vec<String>>,
    }

    impl FakeDialer {
        fn new(entries: &[(&str, Behaviour)]) -> Arc<Self> {
            Arc::new(Self {
                by_addr: entries.iter().map(|(a, b)| ((*a).to_string(), b.clone())).collect(),
                probes: Mutex::new(Vec::new()),
            })
        }
    }

    impl Dialer for FakeDialer {
        type Stream = String;

        fn connect(&self, addr: SocketAddr) -> BoxFuture<std::io::Result<String>> {
            let b = self.by_addr.get(&addr.to_string()).cloned();
            Box::pin(async move {
                match b.map(|b| b.connect) {
                    Some(Conn::Ok(ms)) => {
                        tokio::time::sleep(Duration::from_millis(ms)).await;
                        Ok(addr.to_string())
                    }
                    Some(Conn::Refused(ms)) => {
                        tokio::time::sleep(Duration::from_millis(ms)).await;
                        Err(std::io::Error::from(std::io::ErrorKind::ConnectionRefused))
                    }
                    Some(Conn::Hang) | None => {
                        std::future::pending::<()>().await;
                        unreachable!()
                    }
                }
            })
        }

        fn probe(&self, addr: SocketAddr, _algorithms: Vec<String>) -> BoxFuture<Result<HostKeyProbe, ProbeError>> {
            self.probes.lock().unwrap().push(addr.to_string());
            let b = self.by_addr.get(&addr.to_string()).cloned();
            Box::pin(async move {
                let b = b.expect("probe of unknown address");
                tokio::time::sleep(Duration::from_millis(b.probe_ms)).await;
                match b.key {
                    Some(key_blob) => Ok(HostKeyProbe {
                        server_ident: "SSH-2.0-fake".into(),
                        algorithm: "ssh-ed25519".into(),
                        key_blob,
                    }),
                    None => Err(ProbeError::Io(std::io::Error::from(std::io::ErrorKind::TimedOut))),
                }
            })
        }
    }

    fn cand(addr: &str, class: PathClass, source: CandidateSource) -> Candidate {
        Candidate {
            addr: addr.parse().unwrap(),
            class,
            source,
            interface: None,
            hinted: false,
        }
    }

    fn gen9_pins() -> PinnedKeys {
        let key = base64::Engine::encode(
            &base64::engine::general_purpose::STANDARD,
            crate::ssh_wire::tests::ed25519_blob(9),
        );
        pinned_keys_for(
            "dtm-p1gen9",
            &parse_known_hosts(&format!("dtm-p1gen9 ssh-ed25519 {key}\n"), Path::new("kh")),
        )
    }

    fn good(connect_ms: u64, probe_ms: u64) -> Behaviour {
        Behaviour {
            connect: Conn::Ok(connect_ms),
            probe_ms,
            key: Some(crate::ssh_wire::tests::ed25519_blob(9)),
        }
    }

    // Protects: a candidate that answers with another host's key is discarded and the race falls
    // back to the next candidate, with the mismatch recorded. Detects: a wrong host (an address
    // reused on another network, a VLAN leak) carrying the ssh session or ending the selection.
    // Needs: nothing (fake dialer, paused clock). Breadcrumb: race.
    #[tokio::test(start_paused = true)]
    async fn wrong_host_key_is_rejected_and_next_candidate_wins() {
        let wrong = Behaviour {
            connect: Conn::Ok(5),
            probe_ms: 20,
            key: Some(crate::ssh_wire::tests::ed25519_blob(66)),
        };
        let dialer = FakeDialer::new(&[("[fe80::5e:53:1%6]:22", wrong), ("[2001:db8::9]:22", good(10, 30))]);
        let win = race(
            Arc::clone(&dialer),
            vec![
                cand(
                    "[fe80::5e:53:1%6]:22",
                    PathClass::Usb4,
                    CandidateSource::Usb4ShortLinkLocal,
                ),
                cand("[2001:db8::9]:22", PathClass::Lan, CandidateSource::LanDns),
            ],
            Vec::new(),
            &gen9_pins(),
            &RaceConfig::default(),
            &Diagnostics::default(),
        )
        .await
        .map_err(|f| f.reason)
        .expect("fallback wins");
        assert_eq!(win.candidate.addr.to_string(), "[2001:db8::9]:22");
        assert_eq!(win.stream, "[2001:db8::9]:22");
        assert!(
            win.attempts[0].outcome.starts_with("host key mismatch"),
            "{:?}",
            win.attempts[0]
        );
    }

    // Protects: a caller asking about this host's own cable (pcai-link-names, the NUC storage repair) finds it
    // although a routed path to the same peer answers first. Here the cable carries no IPv4 and connects slower
    // than the route through another host. Detects: the direct link reported as absent because a `usb4-routed`
    // winner is not a cable. Positive control: without the flag the same candidates give the routed one. Needs:
    // nothing (fake dialer, injected route table, paused clock). Breadcrumb: ConnectArgs::scoped, race.
    #[tokio::test(start_paused = true)]
    async fn no_routed_finds_the_cable_when_a_routed_path_answers_first() {
        let pair = crate::identity::compute_commutative_pairwise_ipv4("example-relay", "dtm-p1gen9").unwrap();
        let end: Ipv4Addr = pair.peer_ipv4_address.parse().unwrap();
        let source = IpAddr::V6(ll("fd00:db8:1::8"));
        let target = PeerTarget {
            routed_v4: vec![end],
            ..gen9()
        };
        let ports = [usb4(6, "g", &[])];
        let routed = format!("{end}:22");
        let cable = "[fe80::5e:53:1%6]:22";
        for (argv, winner) in [
            (vec!["dtm-p1gen9"], routed.as_str()),
            (vec!["dtm-p1gen9", "--no-routed"], cable),
        ] {
            let argv: Vec<String> = argv.into_iter().map(String::from).collect();
            let args = parse_connect_args(&argv).expect("parses");
            // The OS would send both the routed end and the ULA out of the USB4 interface.
            let built = usb4_candidates(&args.scoped(target.clone()), &ports, &|_| Some(source));
            let dialer = FakeDialer::new(&[(routed.as_str(), good(5, 20)), (cable, good(400, 20))]);
            let win = race(
                dialer,
                built.clone(),
                Vec::new(),
                &gen9_pins(),
                &RaceConfig::default(),
                &Diagnostics::default(),
            )
            .await
            .map_err(|f| f.reason)
            .expect("one path verifies");
            assert_eq!(win.candidate.addr.to_string(), winner, "{argv:?} {built:?}");
        }
    }

    // Protects: `--no-routed` offers only addresses on a cable to this host, and leaves the plain connect's
    // memory alone. A ULA can be reached through another host as a routed /30 end can, so both go; relays are
    // refused, being another host by definition; and no hint is read or written, because the hint is keyed by
    // host and path classes only. Detects: a narrowed run dropping or replacing the plain run's hint. Positive
    // control: without the flag the ULA is listed and the hint file is used. Needs: nothing. Breadcrumb:
    // ConnectArgs::scoped, ConnectArgs::hint_path, parse_connect_args.
    #[test]
    fn no_routed_drops_ulas_relays_and_the_hint() {
        let args = |v: &[&str]| parse_connect_args(&v.iter().map(|s| (*s).to_string()).collect::<Vec<_>>());
        let plain = args(&["dtm-p1gen9", "--hint-file", "h.json"]).expect("parses");
        let narrowed = args(&["dtm-p1gen9", "--hint-file", "h.json", "--no-routed"]).expect("parses");
        assert!(!plain.scoped(gen9()).ulas.is_empty());
        assert!(narrowed.scoped(gen9()).ulas.is_empty());
        assert_eq!(narrowed.scoped(gen9()).link_locals, gen9().link_locals);
        assert_eq!(plain.hint_path(), Some(PathBuf::from("h.json")));
        assert_eq!(narrowed.hint_path(), None);
        assert!(args(&["dtm-p1gen9", "--no-routed", "--via", "example-relay"]).is_err());
    }

    /// A peer whose other-port server has its key under a bracketed name, and one without the field.
    fn aliased_peers() -> Vec<PeerRegistryEntry> {
        serde_json::from_value(serde_json::json!([
            {"name": "Example-Server", "sshPort": 31415, "hostKeyAlias": "[example-server.example.test]:31415"},
            {"name": "example-plain", "sshPort": 22}
        ]))
        .expect("entries parse")
    }

    fn connect_args(v: &[&str]) -> ConnectArgs {
        parse_connect_args(&v.iter().map(|s| (*s).to_string()).collect::<Vec<_>>()).expect("parses")
    }

    // Protects: `connect` and the config `ssh-config` writes check the same known_hosts name, the peer's
    // `hostKeyAlias`. Detects: `connect` picking a path that ssh, which does the real check, then refuses.
    // Positive control: a peer without the field keeps its bare name in both. Needs: nothing.
    // Breadcrumb: ConnectArgs::key_alias, ssh_config::render_fragment.
    #[test]
    fn connect_and_ssh_config_use_the_registrys_host_key_alias() {
        let peers = aliased_peers();
        let opts = crate::ssh_config::RenderOptions {
            pcai_tb: PathBuf::from("/fixture/pcai-tb"),
            known_hosts: PathBuf::from("/fixture/known_hosts"),
            connect_timeout_s: 60,
            lan_domain: "lan.example.test".into(),
            registry_path: PathBuf::from("/fixture/thunderbolt-peers.json"),
            skip_host: None,
            relays: crate::ssh_config::RelayMap::new(),
            relay_source: None,
            identity_file: None,
        };
        let fragment = crate::ssh_config::render_fragment(&peers, &opts).expect("renders");
        let written: Vec<&str> = fragment
            .lines()
            .filter_map(|l| l.trim().strip_prefix("HostKeyAlias "))
            .collect();
        let checked: Vec<String> = ["example-server", "example-plain"]
            .iter()
            .map(|h| connect_args(&[h]).key_alias(&peers, h))
            .collect();
        assert_eq!(written, ["[example-server.example.test]:31415", "example-plain"]);
        assert_eq!(checked, written);
    }

    // Protects: a peer's registry `paths` limits what `connect` tries, and `--path` wins. Detects: USB4 leads
    // built and waited for against a peer that has no USB4, or a command-line choice overridden. Positive
    // control: a peer without the field keeps every class. Needs: nothing. Breadcrumb:
    // ConnectArgs::effective_paths.
    #[test]
    fn the_registrys_paths_apply_unless_path_is_given() {
        let peers: Vec<PeerRegistryEntry> = serde_json::from_value(serde_json::json!([
            {"name": "Example-NAS", "paths": ["lan", "tailnet"]},
            {"name": "example-plain"}
        ]))
        .expect("entries parse");
        let all = [PathClass::Usb4, PathClass::Lan, PathClass::Tailnet];
        let run = |v: &[&str], host: &str| connect_args(v).effective_paths(&peers, host);
        assert_eq!(
            run(&["example-nas"], "example-nas"),
            [PathClass::Lan, PathClass::Tailnet]
        );
        assert_eq!(
            run(&["example-nas", "--path", "usb4"], "example-nas"),
            [PathClass::Usb4]
        );
        assert_eq!(run(&["example-nas", "--path", "all"], "example-nas"), all);
        assert_eq!(run(&["example-plain"], "example-plain"), all);
        assert_eq!(run(&["example-unknown"], "example-unknown"), all);
    }

    // Protects: `--host-key-alias` wins over the registry. Detects: an explicit choice silently replaced.
    // Positive control: without the flag the same peer gives the registry value. Needs: nothing.
    // Breadcrumb: ConnectArgs::key_alias.
    #[test]
    fn an_explicit_host_key_alias_wins_over_the_registry() {
        let peers = aliased_peers();
        let plain = connect_args(&["example-server"]);
        assert_eq!(
            plain.key_alias(&peers, "example-server"),
            "[example-server.example.test]:31415"
        );
        let explicit = connect_args(&["example-server", "--host-key-alias", "chosen.example.test"]);
        assert_eq!(explicit.key_alias(&peers, "example-server"), "chosen.example.test");
    }

    // Protects: with `hostKeyAlias` set, only the key stored under it is accepted; the key under the bare name
    // belongs to another server. Detects: a fall back to the bare name, or an unknown key taken. Positive
    // control: the key stored under the alias verifies. Needs: nothing (fake dialer, paused clock).
    // Breadcrumb: ConnectArgs::key_alias, race.
    #[tokio::test(start_paused = true)]
    async fn a_key_that_differs_from_the_aliased_one_is_refused() {
        let key = |seed| {
            base64::Engine::encode(
                &base64::engine::general_purpose::STANDARD,
                crate::ssh_wire::tests::ed25519_blob(seed),
            )
        };
        let file = format!(
            "example-server ssh-ed25519 {}\n[example-server.example.test]:31415 ssh-ed25519 {}\n",
            key(22),
            key(31)
        );
        let alias = connect_args(&["example-server"]).key_alias(&aliased_peers(), "example-server");
        let pinned = pinned_keys_for(&alias, &parse_known_hosts(&file, Path::new("kh")));
        for (offered, accepted) in [(22, false), (31, true)] {
            let behaviour = Behaviour {
                connect: Conn::Ok(5),
                probe_ms: 20,
                key: Some(crate::ssh_wire::tests::ed25519_blob(offered)),
            };
            let outcome = race(
                FakeDialer::new(&[("[2001:db8::9]:31415", behaviour)]),
                vec![cand("[2001:db8::9]:31415", PathClass::Lan, CandidateSource::LanDns)],
                Vec::new(),
                &pinned,
                &RaceConfig::default(),
                &Diagnostics::default(),
            )
            .await;
            assert_eq!(outcome.is_ok(), accepted, "key {offered}");
        }
    }

    // Protects: a routed USB4 end is identified by the pinned host key alone. A machine with another key at that
    // address is discarded and the LAN wins; the same address with the pinned key wins. Detects: trusting a
    // derived address because a route leads to it. Needs: nothing (fake dialer, injected route table, paused
    // clock). Breadcrumb: usb4_candidates, race.
    #[tokio::test(start_paused = true)]
    async fn a_routed_usb4_end_with_the_wrong_host_key_is_rejected() {
        let pair = crate::identity::compute_commutative_pairwise_ipv4("example-relay", "dtm-p1gen9").unwrap();
        let end: Ipv4Addr = pair.peer_ipv4_address.parse().unwrap();
        let source = IpAddr::V6(ll("fe80::5e:53:4"));
        let target = PeerTarget {
            link_locals: Vec::new(),
            ulas: Vec::new(),
            routed_v4: vec![end],
            ..gen9()
        };
        let ports = [usb4(6, "g", &[])];
        let built = usb4_candidates(&target, &ports, &|dst| (dst == IpAddr::V4(end)).then_some(source));
        assert_eq!(built.len(), 1, "{built:?}");
        let routed = built[0].addr.to_string();
        let lan = "[2001:db8::9]:22";
        for (key, winner) in [(66u8, lan), (9, routed.as_str())] {
            let behaviour = Behaviour {
                connect: Conn::Ok(5),
                probe_ms: 20,
                key: Some(crate::ssh_wire::tests::ed25519_blob(key)),
            };
            let dialer = FakeDialer::new(&[(routed.as_str(), behaviour), (lan, good(10, 30))]);
            let mut candidates = built.clone();
            candidates.push(cand(lan, PathClass::Lan, CandidateSource::LanDns));
            let win = race(
                dialer,
                candidates,
                Vec::new(),
                &gen9_pins(),
                &RaceConfig::default(),
                &Diagnostics::default(),
            )
            .await
            .map_err(|f| f.reason)
            .expect("one path verifies");
            assert_eq!(win.candidate.addr.to_string(), winner);
            let rejected = win.attempts.iter().any(|a| {
                a.candidate.source == CandidateSource::Usb4Routed && a.outcome.starts_with("host key mismatch")
            });
            assert_eq!(rejected, key == 66, "{:?}", win.attempts);
        }
    }

    // Protects: a dead LAN AAAA (foreign prefix from the RA leak: the connect never completes)
    // loses to a live IPv4 answer within the stagger, without waiting for its timeout.
    // Detects: a resolver that serialises on a black-holed address. Needs: nothing.
    // Breadcrumb: race.
    #[tokio::test(start_paused = true)]
    async fn dead_lan_aaaa_loses_the_race_to_a_live_address() {
        let dialer = FakeDialer::new(&[
            (
                "[2001:db8:100:1::9]:22",
                Behaviour {
                    connect: Conn::Hang,
                    probe_ms: 0,
                    key: None,
                },
            ),
            ("192.0.2.9:22", good(8, 15)),
        ]);
        let started = Instant::now();
        let win = race(
            Arc::clone(&dialer),
            Vec::new(),
            vec![(
                PathClass::Lan,
                Box::pin(async {
                    vec![
                        cand("[2001:db8:100:1::9]:22", PathClass::Lan, CandidateSource::LanDns),
                        cand("192.0.2.9:22", PathClass::Lan, CandidateSource::LanDns),
                    ]
                }),
            )],
            &gen9_pins(),
            &RaceConfig::default(),
            &Diagnostics::default(),
        )
        .await
        .map_err(|f| f.reason)
        .expect("live address wins");
        assert_eq!(win.candidate.addr.to_string(), "192.0.2.9:22");
        // stagger (250) + connect (8) + verify (15), far below the 3 s connect timeout.
        assert!(
            started.elapsed() < Duration::from_millis(400),
            "{:?}",
            started.elapsed()
        );
        assert_eq!(dialer.probes.lock().unwrap().as_slice(), ["192.0.2.9:22"]);
    }

    // Protects: USB4 wins when it works even if a LAN answer connects faster, because the first
    // connected candidate is verified before later ones are started. Detects: the resolver
    // preferring LAN/tailnet over a working USB4 link. Needs: nothing. Breadcrumb: race.
    #[tokio::test(start_paused = true)]
    async fn usb4_link_local_is_preferred_when_it_connects() {
        let dialer = FakeDialer::new(&[("[fe80::5e:53:1%23]:22", good(40, 100)), ("192.0.2.9:22", good(1, 1))]);
        let win = race(
            Arc::clone(&dialer),
            vec![cand(
                "[fe80::5e:53:1%23]:22",
                PathClass::Usb4,
                CandidateSource::Usb4ShortLinkLocal,
            )],
            vec![(
                PathClass::Lan,
                Box::pin(async { vec![cand("192.0.2.9:22", PathClass::Lan, CandidateSource::LanDns)] }),
            )],
            &gen9_pins(),
            &RaceConfig::default(),
            &Diagnostics::default(),
        )
        .await
        .map_err(|f| f.reason)
        .expect("usb4 wins");
        assert_eq!(win.candidate.class, PathClass::Usb4);
        assert_eq!(dialer.probes.lock().unwrap().len(), 1);
    }

    // Protects: with no pinned key the resolver refuses before touching the network. Detects:
    // trust on first use through the ProxyCommand. Needs: nothing. Breadcrumb: race.
    #[tokio::test(start_paused = true)]
    async fn no_pinned_key_fails_closed_without_connecting() {
        let dialer = FakeDialer::new(&[("192.0.2.9:22", good(1, 1))]);
        let err = race(
            Arc::clone(&dialer),
            vec![cand("192.0.2.9:22", PathClass::Lan, CandidateSource::LanDns)],
            Vec::new(),
            &PinnedKeys::default(),
            &RaceConfig::default(),
            &Diagnostics::default(),
        )
        .await
        .err()
        .expect("refused");
        assert!(err.reason.contains("no usable host key"), "{}", err.reason);
        assert!(dialer.probes.lock().unwrap().is_empty());
    }

    // Protects: a slow verification (loaded sshd) is hedged by verifying a second connected path
    // after `hedge_after`, and refused/hanging candidates do not end the race. Detects: one
    // stalled banner consuming the whole deadline while another path works. Needs: nothing.
    // Breadcrumb: race.
    #[tokio::test(start_paused = true)]
    async fn slow_verification_is_hedged_by_a_second_path() {
        let dialer = FakeDialer::new(&[
            ("[fe80::5e:53:1%6]:22", good(5, 20_000)),
            (
                "[fe80::5e:53:3%6]:22",
                Behaviour {
                    connect: Conn::Refused(2),
                    probe_ms: 0,
                    key: None,
                },
            ),
            ("198.51.100.2:22", good(30, 500)),
        ]);
        let started = Instant::now();
        let win = race(
            Arc::clone(&dialer),
            vec![
                cand(
                    "[fe80::5e:53:1%6]:22",
                    PathClass::Usb4,
                    CandidateSource::Usb4ShortLinkLocal,
                ),
                cand(
                    "[fe80::5e:53:3%6]:22",
                    PathClass::Usb4,
                    CandidateSource::Usb4HashLinkLocal,
                ),
                cand("198.51.100.2:22", PathClass::Tailnet, CandidateSource::TailnetDns),
            ],
            Vec::new(),
            &gen9_pins(),
            &RaceConfig::default(),
            &Diagnostics::default(),
        )
        .await
        .map_err(|f| f.reason)
        .expect("hedged path wins");
        assert_eq!(win.candidate.class, PathClass::Tailnet);
        assert!(started.elapsed() < Duration::from_secs(4), "{:?}", started.elapsed());
    }

    // Protects: an unresponsive primary and hedge leave time to verify a third path.
    // Detects: full-deadline probes occupying both slots and starving later candidates.
    // Needs: a fake dialer and paused Tokio clock. Breadcrumb: race.
    #[tokio::test(start_paused = true)]
    async fn stalled_hedge_leaves_time_for_later_candidate() {
        let primary = "[fe80::5e:53:1%6]:22";
        let hedge = "192.0.2.9:22";
        let fallback = "198.51.100.2:22";
        let dialer = FakeDialer::new(&[
            (primary, good(5, 60_000)),
            (hedge, good(5, 60_000)),
            (fallback, good(5, 5)),
        ]);
        let deadline = Duration::from_secs(50);
        let cfg = RaceConfig {
            verify_timeout: deadline,
            deadline,
            ..RaceConfig::default()
        };
        let started = Instant::now();
        let win = race(
            Arc::clone(&dialer),
            vec![
                cand(primary, PathClass::Usb4, CandidateSource::Usb4ShortLinkLocal),
                cand(hedge, PathClass::Lan, CandidateSource::LanDns),
                cand(fallback, PathClass::Tailnet, CandidateSource::TailnetDns),
            ],
            Vec::new(),
            &gen9_pins(),
            &cfg,
            &Diagnostics::default(),
        )
        .await
        .map_err(|f| f.reason)
        .expect("the third candidate wins");
        assert_eq!(win.candidate.class, PathClass::Tailnet);
        assert!(started.elapsed() < Duration::from_secs(5), "{:?}", started.elapsed());
        assert_eq!(dialer.probes.lock().unwrap().as_slice(), [primary, hedge, fallback]);
    }

    // Protects: a shortened hedge can still win after the remaining path refuses, even
    // while a lookup is unresolved. Detects: losing the sole valid path to rotation or DNS.
    // Needs: a fake dialer and paused Tokio clock. Breadcrumb: race.
    #[tokio::test(start_paused = true)]
    async fn retries_shortened_hedge_when_untried_paths_fail() {
        let primary = "[fe80::5e:53:1%6]:22";
        let hedge = "192.0.2.9:22";
        let fallback = "198.51.100.2:22";
        let deadline = Duration::from_secs(10);
        let cfg = RaceConfig {
            verify_timeout: deadline,
            deadline,
            ..RaceConfig::default()
        };
        let unresolved: LateCandidates = (PathClass::Lan, Box::pin(std::future::pending()));
        for late in [Vec::new(), vec![unresolved]] {
            let dialer = FakeDialer::new(&[
                (primary, good(5, 60_000)),
                (hedge, good(5, 3_000)),
                (
                    fallback,
                    Behaviour {
                        connect: Conn::Refused(20),
                        probe_ms: 0,
                        key: None,
                    },
                ),
            ]);
            let started = Instant::now();
            let win = race(
                Arc::clone(&dialer),
                vec![
                    cand(primary, PathClass::Usb4, CandidateSource::Usb4ShortLinkLocal),
                    cand(hedge, PathClass::Lan, CandidateSource::LanDns),
                    cand(fallback, PathClass::Tailnet, CandidateSource::TailnetDns),
                ],
                late,
                &gen9_pins(),
                &cfg,
                &Diagnostics::default(),
            )
            .await
            .map_err(|failure| failure.reason)
            .expect("the sole pinned path wins after the refused alternative");
            assert_eq!(win.candidate.class, PathClass::Lan);
            assert_eq!(dialer.probes.lock().unwrap().as_slice(), [primary, hedge, hedge]);
            assert!(started.elapsed() < deadline);
        }
    }

    async fn loopback_sshd(key_seed: u8) -> (SocketAddr, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind(SocketAddr::new(IpAddr::V4(std::net::Ipv4Addr::LOCALHOST), 0))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            // Each accepted connection is either the held relay stream or a probe; serve both.
            while let Ok((sock, _)) = listener.accept().await {
                tokio::spawn(crate::ssh_wire::tests::fake_server(
                    sock,
                    &["SSH-2.0-OpenSSH_for_Windows_10.4"],
                    "ssh-ed25519",
                    crate::ssh_wire::tests::ed25519_blob(key_seed),
                ));
            }
        });
        (addr, task)
    }

    // Protects: the production TCP dialer, the wire probe and the race work together over real
    // sockets: a listener presenting another host's key is skipped and the next one carries the
    // session. Detects: an integration gap between the fakes and real sockets (framing, held
    // relay stream, probe on a second connection). Needs: loopback TCP.
    // Breadcrumb: race, TcpDialer, ssh_wire::probe_host_key.
    #[tokio::test]
    async fn real_sockets_skip_wrong_host_and_verify_the_pinned_one() {
        let (wrong, t1) = loopback_sshd(66).await;
        let (right, t2) = loopback_sshd(9).await;
        let win = race(
            Arc::new(TcpDialer),
            vec![Candidate {
                addr: wrong,
                class: PathClass::Lan,
                source: CandidateSource::LanDns,
                interface: None,
                hinted: false,
            }],
            vec![(
                PathClass::Tailnet,
                Box::pin(async move {
                    vec![Candidate {
                        addr: right,
                        class: PathClass::Tailnet,
                        source: CandidateSource::TailnetDns,
                        interface: None,
                        hinted: false,
                    }]
                }),
            )],
            &gen9_pins(),
            &RaceConfig::default(),
            &Diagnostics::default(),
        )
        .await
        .map_err(|f| f.reason)
        .expect("pinned listener wins");
        assert_eq!(win.candidate.addr, right);
        assert_eq!(win.stream.peer_addr().unwrap(), right);
        assert!(win
            .attempts
            .iter()
            .any(|a| a.candidate.addr == wrong && a.outcome.contains("mismatch")));
        t1.abort();
        t2.abort();
    }

    /// A lookup that answers after `ms` with `found`.
    fn after(class: PathClass, ms: u64, found: Vec<Candidate>) -> LateCandidates {
        let answer: BoxFuture<Vec<Candidate>> = Box::pin(async move {
            tokio::time::sleep(Duration::from_millis(ms)).await;
            found
        });
        (class, answer)
    }

    const LAN_ADDR: &str = "192.0.2.10:22";
    const TAILNET_ADDR: &str = "198.51.100.2:22";

    fn lan() -> Candidate {
        cand(LAN_ADDR, PathClass::Lan, CandidateSource::LanDns)
    }

    fn tailnet() -> Candidate {
        cand(TAILNET_ADDR, PathClass::Tailnet, CandidateSource::TailnetDns)
    }

    /// The winner and how long selection took, with the timings seen on a fleet host at home: the tailnet name
    /// answers at once and the LAN name later, and the tailnet probe is a little the quicker.
    async fn select(lan_path: Behaviour, initial: Vec<Candidate>, late: Vec<LateCandidates>) -> (String, Duration) {
        let dialer = FakeDialer::new(&[(LAN_ADDR, lan_path), (TAILNET_ADDR, good(3, 126))]);
        let started = Instant::now();
        let win = race(
            dialer,
            initial,
            late,
            &gen9_pins(),
            &RaceConfig::default(),
            &Diagnostics::default(),
        )
        .await
        .map_err(|f| f.reason)
        .expect("one path verifies");
        (win.candidate.addr.to_string(), started.elapsed())
    }

    // Protects: at home the LAN carries the session although the tailnet name resolves first and its path
    // verifies slightly sooner. Detects: the first name to resolve winning whatever its class, which sent fleet
    // hosts on one LAN through the tailnet. Positive control: both paths verify (the away test uses the tailnet
    // one). Needs: nothing (fake dialer and lookups, paused clock). Breadcrumb: race, RaceConfig::tailnet_delay.
    #[tokio::test(start_paused = true)]
    async fn a_verified_lan_path_beats_a_slightly_faster_tailnet_path() {
        let late = vec![
            after(PathClass::Tailnet, 1, vec![tailnet()]),
            after(PathClass::Lan, 50, vec![lan()]),
        ];
        let (winner, _) = select(good(1, 140), Vec::new(), late).await;
        assert_eq!(winner, LAN_ADDR);
    }

    // Protects: a remembered tailnet path does not keep a host off the LAN. Detects: the hint being dialled
    // before any lookup answers, so one tailnet win repeats for good. Needs: nothing. Breadcrumb: rank_of, race.
    #[tokio::test(start_paused = true)]
    async fn a_tailnet_hint_does_not_keep_a_host_off_the_lan() {
        let hinted = Candidate {
            hinted: true,
            ..tailnet()
        };
        let late = vec![
            after(PathClass::Tailnet, 1, vec![tailnet()]),
            after(PathClass::Lan, 50, vec![lan()]),
        ];
        let (winner, _) = select(good(1, 140), vec![hinted], late).await;
        assert_eq!(winner, LAN_ADDR);
    }

    // Protects: a host that is away connects over the tailnet without a long wait: at once when the LAN name has
    // no address, and after the head start when its address is dead or the lookup never answers. Detects: the
    // head start applied when nothing else can appear, or a dead LAN holding the tailnet until the 3 s connect
    // timeout. Needs: nothing. Breadcrumb: race.
    #[tokio::test(start_paused = true)]
    async fn an_away_host_reaches_the_tailnet_without_a_long_wait() {
        let head_start = RaceConfig::default().tailnet_delay;
        let dead = Behaviour {
            connect: Conn::Hang,
            probe_ms: 0,
            key: None,
        };
        let (winner, took) = select(
            dead.clone(),
            Vec::new(),
            vec![
                after(PathClass::Tailnet, 1, vec![tailnet()]),
                after(PathClass::Lan, 5, Vec::new()),
            ],
        )
        .await;
        assert_eq!(winner, TAILNET_ADDR);
        assert!(took < head_start, "no LAN address: {took:?}");
        let unanswered: LateCandidates = (PathClass::Lan, Box::pin(std::future::pending()));
        for late in [after(PathClass::Lan, 5, vec![lan()]), unanswered] {
            let (winner, took) = select(
                dead.clone(),
                Vec::new(),
                vec![after(PathClass::Tailnet, 1, vec![tailnet()]), late],
            )
            .await;
            assert_eq!(winner, TAILNET_ADDR);
            assert!(took < head_start * 2, "{took:?}");
        }
    }

    // Protects: the head start is for USB4 and LAN paths only. A tailnet address that is already there is dialled
    // at once when the only thing outstanding is another tailnet lookup. Detects: a `--path tailnet` run, or the
    // tailnet phase after relays, sitting out the head start and missing a deadline shorter than it. Needs:
    // nothing (fake dialer, paused clock). Breadcrumb: race.
    #[tokio::test(start_paused = true)]
    async fn an_outstanding_tailnet_lookup_does_not_hold_a_tailnet_address() {
        let cfg = RaceConfig {
            deadline: RaceConfig::default().tailnet_delay * 2 / 3,
            ..RaceConfig::default()
        };
        let unanswered: LateCandidates = (PathClass::Tailnet, Box::pin(std::future::pending()));
        let win = race(
            FakeDialer::new(&[(TAILNET_ADDR, good(3, 126))]),
            vec![tailnet()],
            vec![unanswered],
            &gen9_pins(),
            &cfg,
            &Diagnostics::default(),
        )
        .await
        .map_err(|f| f.reason)
        .expect("the tailnet address is dialled within the deadline");
        assert_eq!(win.candidate.addr.to_string(), TAILNET_ADDR);
    }

    // Protects: a host is found under the names its registry aliases and the typed name give, each with the same
    // pinned key. Detects: `connect` asking only for the main name although only the alias has DNS records.
    // Positive control: the main name is still asked first; dotted aliases are not turned into names. Needs:
    // nothing (recording resolver). Breadcrumb: lookup_labels, dns_lookups.
    #[tokio::test]
    async fn single_label_aliases_and_the_typed_name_are_looked_up() {
        let peers: Vec<PeerRegistryEntry> = serde_json::from_value(serde_json::json!([
            {"name": "example-server", "aliases": ["example-server-bmc", "Example-S1", "example-server.local"]}
        ]))
        .expect("entries parse");
        let labels = lookup_labels("example-server", "example-typed", &peers);
        assert_eq!(
            labels,
            ["example-server", "example-server-bmc", "example-s1", "example-typed"]
        );
        assert_eq!(
            lookup_labels("example-server", "example-server.lan.example.test", &[]),
            ["example-server"]
        );
        let rec = Arc::new(Recorder::default());
        for (_, f) in dns_lookups(
            Arc::clone(&rec) as Arc<dyn NameResolver>,
            &labels,
            22,
            &[PathClass::Lan],
            "lan.example.test",
            "vpn.example.test",
        ) {
            f.await;
        }
        let mut asked = rec.0.lock().unwrap().clone();
        asked.sort();
        assert_eq!(
            asked,
            [
                "example-s1.lan.example.test.",
                "example-server-bmc.lan.example.test.",
                "example-server.lan.example.test.",
                "example-typed.lan.example.test.",
            ]
        );
    }

    /// Records the names it is asked for.
    #[derive(Default)]
    struct Recorder(Mutex<Vec<String>>);

    impl NameResolver for Recorder {
        fn resolve(&self, fqdn: &str) -> Vec<IpAddr> {
            self.0.lock().unwrap().push(fqdn.to_string());
            Vec::new()
        }
    }

    // Protects: the deadline bounds the whole selection and every attempt is reported.
    // Detects: a ProxyCommand that outlives ssh's ConnectTimeout. Needs: nothing. Breadcrumb: race.
    #[tokio::test(start_paused = true)]
    async fn deadline_bounds_selection_and_reports_attempts() {
        let dialer = FakeDialer::new(&[("192.0.2.9:22", good(1, 60_000))]);
        let cfg = RaceConfig {
            deadline: Duration::from_secs(5),
            ..RaceConfig::default()
        };
        let err = race(
            dialer,
            vec![cand("192.0.2.9:22", PathClass::Lan, CandidateSource::LanDns)],
            Vec::new(),
            &gen9_pins(),
            &cfg,
            &Diagnostics::default(),
        )
        .await
        .err()
        .expect("deadline");
        assert!(err.reason.contains("within 5000 ms"), "{}", err.reason);
    }
}
