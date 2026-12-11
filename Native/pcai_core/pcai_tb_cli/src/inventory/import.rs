//! Converts the two hand-maintained host tables into one `pcai.fleet-inventory/1` file.
//!
//! Inputs: `fleet-paths.json` (`pcai.fleet-paths/1`: LAN and tailnet addresses, service ports and
//! home gateways, measured) and `thunderbolt-peers.json` (`fleetPeers`: names, USB4 node ids, SSH
//! user and port, LAN addresses). The two disagree about many addresses. The importer never picks a
//! side silently: every disagreement is a [`Conflict`] in the report, and without an explicit
//! `--prefer` choice a conflicted import writes nothing and fails. With `--prefer`, the winning side
//! is used and the report still lists each conflict with its resolution.
//!
//! Retired hosts in either input stop the import (nothing is written).

use super::{
    canonical_address, is_retired_name, normalize_mac, Gateway, Host, Identity, Inventory, Issue, IssueCode, Location,
    LocationDetection, LocationMethod, OsFamily, PeerLink, PeerLinkKind, Policy, Route, RouteKind, RouteOrder, Service,
    Services, SCHEMA_ID,
};
use crate::identity::PeerRegistryEntry;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;
use std::path::Path;

/// Schema id of the importer's report.
pub const REPORT_SCHEMA_ID: &str = "pcai.fleet-inventory-import/1";

/// Probe budget the importer writes into the policy, in milliseconds.
pub const DEFAULT_PROBE_BUDGET_MS: u32 = 500;

/// Largest input file the importer reads.
const MAX_INPUT_BYTES: u64 = 4 * 1024 * 1024;

/// Which input wins a conflict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Source {
    /// `fleet-paths.json`.
    #[serde(rename = "fleet-paths")]
    FleetPaths,
    /// `thunderbolt-peers.json`.
    #[serde(rename = "thunderbolt-peers")]
    ThunderboltPeers,
}

impl Source {
    /// Parses the command-line spelling.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "fleet-paths" => Some(Self::FleetPaths),
            "thunderbolt-peers" => Some(Self::ThunderboltPeers),
            _ => None,
        }
    }
}

/// What the two files disagree about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ConflictKind {
    /// The LAN address sets differ (an empty set on one side counts: `lan: []` means "no LAN route").
    LanAddress,
    /// The tailnet address differs.
    TailnetAddress,
    /// `sshPort` is not among the SSH ports of the other file.
    SshPort,
    /// A name matches more than one host on the other side. Never resolvable by `--prefer`.
    AmbiguousHostMatch,
    /// `thunderbolt-peers.json` gives a LAN address to one host that `fleet-paths.json` gives to another.
    /// `fleetPaths` holds the host `fleet-paths.json` assigns it to, `thunderboltPeers` the address.
    AddressOwner,
}

/// One disagreement between the two files about one host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Conflict {
    /// Canonical host name.
    pub host: String,
    /// What disagrees.
    pub kind: ConflictKind,
    /// The values `fleet-paths.json` holds.
    pub fleet_paths: Vec<String>,
    /// The values `thunderbolt-peers.json` holds.
    pub thunderbolt_peers: Vec<String>,
    /// The side used, or `null` when no `--prefer` was given.
    pub resolution: Option<Source>,
}

/// A fact worth knowing that is not a disagreement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Note {
    /// Host the note is about.
    pub host: String,
    /// Detail.
    pub message: String,
}

/// A retired host found in an input; the import refuses to continue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Refusal {
    /// The input that names it.
    pub source: Source,
    /// The offending name.
    pub name: String,
}

/// Result of an import. `inventory` is `None` when the import was refused or has unresolved conflicts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportOutcome {
    /// The merged inventory, present only when it is safe to write.
    pub inventory: Option<Inventory>,
    /// Every conflict, resolved or not.
    pub conflicts: Vec<Conflict>,
    /// Hosts found in one input only, and similar facts.
    pub notes: Vec<Note>,
    /// Retired hosts found in the inputs.
    pub refused: Vec<Refusal>,
    /// Problems with the inputs or with the merged inventory.
    pub errors: Vec<Issue>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct FleetPathsFile {
    schema: String,
    #[serde(default)]
    gateways: Vec<FpGateway>,
    hosts: BTreeMap<String, FpHost>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct FpGateway {
    name: String,
    ip: String,
    mac: String,
    #[serde(default)]
    probe_ports: Vec<u16>,
    notes: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct FpHost {
    tailnet: Option<String>,
    magic_dns: Option<String>,
    preferred_lan: Option<String>,
    #[serde(default)]
    lan: Vec<String>,
    #[serde(default)]
    services: BTreeMap<String, FpService>,
    notes: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct FpService {
    #[serde(default)]
    ports: Vec<u16>,
    #[serde(default)]
    via: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PeersFile {
    #[serde(default)]
    fleet_peers: Vec<PeerRegistryEntry>,
    #[serde(default)]
    topology_links: Vec<TopologyLink>,
}

/// One entry of `topologyLinks` in thunderbolt-peers.json; only the fields the importer reads.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TopologyLink {
    #[serde(default)]
    link_id: String,
    #[serde(default)]
    source_host: String,
    #[serde(default)]
    target_host: String,
    #[serde(default)]
    link_intent: String,
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path, what: &str) -> Result<T, Issue> {
    use std::io::Read;
    let fail = |why: String| Issue::new(IssueCode::ReadFailed, None, format!("{what} {}: {why}", path.display()));
    let file = std::fs::File::open(path).map_err(|e| fail(e.to_string()))?;
    if !file.metadata().map_err(|e| fail(e.to_string()))?.is_file() {
        return Err(fail("not a regular file".into()));
    }
    let mut bytes = Vec::new();
    file.take(MAX_INPUT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| fail(e.to_string()))?;
    if bytes.len() as u64 > MAX_INPUT_BYTES {
        return Err(fail(format!("larger than {MAX_INPUT_BYTES} bytes")));
    }
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&bytes);
    serde_json::from_slice(bytes)
        .map_err(|e| Issue::new(IssueCode::Parse, None, format!("{what} {}: {e}", path.display())))
}

/// Reads both inputs from disk and merges them. See [`merge`].
#[must_use]
pub fn import_files(fleet_paths: &Path, thunderbolt_peers: &Path, prefer: Option<Source>) -> ImportOutcome {
    let fp = read_json::<FleetPathsFile>(fleet_paths, "fleet-paths");
    let tb = read_json::<PeersFile>(thunderbolt_peers, "thunderbolt-peers");
    match (fp, tb) {
        (Ok(fp), Ok(tb)) => merge(&fp, &tb, prefer),
        (fp, tb) => ImportOutcome {
            inventory: None,
            conflicts: Vec::new(),
            notes: Vec::new(),
            refused: Vec::new(),
            errors: fp.err().into_iter().chain(tb.err()).collect(),
        },
    }
}

/// Reads one fleet-paths `via` entry. `magicdns` is the legacy spelling of the tailnet that Test-FleetPath.ps1
/// still accepts, so it maps to [`RouteKind::Tailnet`]; the caller removes the duplicate when both are listed.
fn parse_via(raw: &str) -> Option<RouteKind> {
    if raw.trim().eq_ignore_ascii_case("magicdns") {
        Some(RouteKind::Tailnet)
    } else {
        RouteKind::parse(raw)
    }
}

/// The first DNS label, lower-cased: `Dtm-Work.radius.example.invalid` becomes `dtm-work`.
fn first_label(raw: &str) -> String {
    raw.trim()
        .to_ascii_lowercase()
        .split('.')
        .next()
        .unwrap_or("")
        .to_string()
}

/// True for the CGNAT range tailnets use, `100.64.0.0/10`.
fn is_tailnet_ip(raw: &str) -> bool {
    match raw.trim().parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => v4.octets()[0] == 100 && (v4.octets()[1] & 0xC0) == 0x40,
        _ => false,
    }
}

fn sorted_set(values: &[String]) -> BTreeSet<String> {
    values.iter().map(|v| canonical_address(v)).collect()
}

fn dedup_keep_order(values: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    values
        .into_iter()
        .filter(|v| !v.trim().is_empty() && seen.insert(canonical_address(v)))
        .collect()
}

/// Base priority of a kind in the default order: 10, 20, 30 ... by position.
fn base_priority(order: &[RouteKind], kind: RouteKind) -> u32 {
    let index = order.iter().position(|k| *k == kind).unwrap_or(order.len());
    u32::try_from(index + 1).unwrap_or(u32::MAX).saturating_mul(10)
}

fn default_order() -> Vec<RouteKind> {
    vec![
        RouteKind::Usb4,
        RouteKind::Lan10g,
        RouteKind::Lan,
        RouteKind::Iot,
        RouteKind::Jump,
        RouteKind::Tailnet,
        RouteKind::CloudflareTunnel,
    ]
}

/// A host being assembled from its two sources.
struct Pair<'a> {
    key: String,
    fp: Option<&'a FpHost>,
    tb: Option<&'a PeerRegistryEntry>,
}

fn pair_hosts<'a>(fp: &'a FleetPathsFile, tb: &'a PeersFile, conflicts: &mut Vec<Conflict>) -> Vec<Pair<'a>> {
    let mut fp_to_tb: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    let mut tb_to_fp: Vec<Vec<&str>> = vec![Vec::new(); tb.fleet_peers.len()];
    for (i, peer) in tb.fleet_peers.iter().enumerate() {
        let labels: BTreeSet<String> = std::iter::once(peer.name.as_str())
            .chain(peer.aliases.iter().map(String::as_str))
            .map(first_label)
            .collect();
        for key in fp.hosts.keys() {
            if labels.contains(&first_label(key)) {
                fp_to_tb.entry(key.as_str()).or_default().push(i);
                tb_to_fp[i].push(key.as_str());
            }
        }
    }
    let mut ambiguous_tb: BTreeSet<usize> = BTreeSet::new();
    let mut ambiguous_fp: BTreeSet<&str> = BTreeSet::new();
    for (key, peers) in &fp_to_tb {
        if peers.len() > 1 {
            ambiguous_fp.insert(key);
            ambiguous_tb.extend(peers.iter().copied());
            conflicts.push(Conflict {
                host: (*key).to_string(),
                kind: ConflictKind::AmbiguousHostMatch,
                fleet_paths: vec![(*key).to_string()],
                thunderbolt_peers: peers.iter().map(|i| tb.fleet_peers[*i].name.clone()).collect(),
                resolution: None,
            });
        }
    }
    for (i, keys) in tb_to_fp.iter().enumerate() {
        if keys.len() > 1 {
            ambiguous_tb.insert(i);
            ambiguous_fp.extend(keys.iter().copied());
            conflicts.push(Conflict {
                host: tb.fleet_peers[i].name.clone(),
                kind: ConflictKind::AmbiguousHostMatch,
                fleet_paths: keys.iter().map(|k| (*k).to_string()).collect(),
                thunderbolt_peers: vec![tb.fleet_peers[i].name.clone()],
                resolution: None,
            });
        }
    }
    let mut pairs = Vec::new();
    for (key, entry) in &fp.hosts {
        if ambiguous_fp.contains(key.as_str()) {
            continue;
        }
        let tb_entry = fp_to_tb
            .get(key.as_str())
            .and_then(|v| v.first())
            .map(|i| &tb.fleet_peers[*i]);
        pairs.push(Pair {
            key: key.trim().to_ascii_lowercase(),
            fp: Some(entry),
            tb: tb_entry,
        });
    }
    for (i, peer) in tb.fleet_peers.iter().enumerate() {
        if tb_to_fp[i].is_empty() && !ambiguous_tb.contains(&i) {
            pairs.push(Pair {
                key: peer.name.trim().to_ascii_lowercase(),
                fp: None,
                tb: Some(peer),
            });
        }
    }
    pairs.sort_by(|a, b| a.key.cmp(&b.key));
    pairs
}

/// Turns the `routed-p2p` entries of `topologyLinks` into USB4 peer links between canonical host names.
/// Bridged links (`transparent-bridge`) are layer-2 and are not USB4 point-to-point links. A link whose end
/// matches no known host is skipped with a note, and one pair of hosts yields one link however many
/// `topologyLinks` entries describe it.
fn derive_peer_links(tb: &PeersFile, pairs: &[Pair<'_>], notes: &mut Vec<Note>) -> Vec<PeerLink> {
    let mut canonical: BTreeMap<String, String> = BTreeMap::new();
    for pair in pairs {
        canonical.insert(first_label(&pair.key), pair.key.clone());
        if let Some(peer) = pair.tb {
            for name in std::iter::once(&peer.name).chain(peer.aliases.iter()) {
                canonical.entry(first_label(name)).or_insert_with(|| pair.key.clone());
            }
        }
    }
    let mut seen = BTreeSet::new();
    let mut links = Vec::new();
    for link in tb.topology_links.iter().filter(|l| l.link_intent == "routed-p2p") {
        let ends = [&link.source_host, &link.target_host].map(|n| canonical.get(&first_label(n)));
        let [Some(a), Some(b)] = ends else {
            notes.push(Note {
                host: link.link_id.clone(),
                message: "topology link skipped: an end matches no imported host".into(),
            });
            continue;
        };
        if a == b {
            continue;
        }
        let mut key = [a.clone(), b.clone()];
        key.sort();
        if seen.insert(key) {
            links.push(PeerLink {
                id: link.link_id.clone(),
                kind: PeerLinkKind::Usb4,
                a: a.clone(),
                b: b.clone(),
                notes: Some("from topologyLinks in thunderbolt-peers".into()),
            });
        }
    }
    links
}

/// Reports a LAN address that `thunderbolt-peers` lists under one host and `fleet-paths` under another.
/// The per-host `lan-address` conflicts show only that two sets differ; this names the clash.
fn report_address_owners(
    fp: &FleetPathsFile,
    pairs: &[Pair<'_>],
    prefer: Option<Source>,
    conflicts: &mut Vec<Conflict>,
) {
    let mut owner: BTreeMap<String, &str> = BTreeMap::new();
    for (key, host) in &fp.hosts {
        for addr in &host.lan {
            owner.entry(canonical_address(addr)).or_insert(key.as_str());
        }
    }
    for pair in pairs {
        let Some(peer) = pair.tb else { continue };
        for addr in peer.lan_addresses.iter().filter(|a| !is_tailnet_ip(a)) {
            if let Some(holder) = owner.get(&canonical_address(addr)) {
                if !holder.eq_ignore_ascii_case(&pair.key) {
                    conflicts.push(Conflict {
                        host: pair.key.clone(),
                        kind: ConflictKind::AddressOwner,
                        fleet_paths: vec![(*holder).to_string()],
                        thunderbolt_peers: vec![addr.clone()],
                        resolution: prefer,
                    });
                }
            }
        }
    }
}

fn refusals(fp: &FleetPathsFile, tb: &PeersFile) -> Vec<Refusal> {
    let mut out = Vec::new();
    for (key, host) in &fp.hosts {
        let names = std::iter::once(key.as_str())
            .chain(host.magic_dns.as_deref())
            .chain(host.lan.iter().map(String::as_str));
        for name in names {
            if is_retired_name(name) {
                out.push(Refusal {
                    source: Source::FleetPaths,
                    name: name.to_string(),
                });
            }
        }
    }
    for peer in &tb.fleet_peers {
        let names = std::iter::once(peer.name.as_str())
            .chain(peer.aliases.iter().map(String::as_str))
            .chain(peer.tb_host_alias.as_deref());
        for name in names {
            if is_retired_name(name) {
                out.push(Refusal {
                    source: Source::ThunderboltPeers,
                    name: name.to_string(),
                });
            }
        }
    }
    out
}

/// Merges the two parsed inputs.
fn merge(fp: &FleetPathsFile, tb: &PeersFile, prefer: Option<Source>) -> ImportOutcome {
    let mut outcome = ImportOutcome {
        inventory: None,
        conflicts: Vec::new(),
        notes: Vec::new(),
        refused: refusals(fp, tb),
        errors: Vec::new(),
    };
    if fp.schema != "pcai.fleet-paths/1" {
        outcome.errors.push(Issue {
            code: IssueCode::SchemaMismatch,
            host: None,
            message: format!("fleet-paths schema is '{}', expected 'pcai.fleet-paths/1'", fp.schema),
        });
    }
    if tb.fleet_peers.is_empty() {
        outcome.errors.push(Issue {
            code: IssueCode::Parse,
            host: None,
            message: "thunderbolt-peers has no fleetPeers".into(),
        });
    }
    if !outcome.refused.is_empty() || !outcome.errors.is_empty() {
        return outcome;
    }

    let order = default_order();
    let pairs = pair_hosts(fp, tb, &mut outcome.conflicts);
    report_address_owners(fp, &pairs, prefer, &mut outcome.conflicts);
    let peer_links = derive_peer_links(tb, &pairs, &mut outcome.notes);
    let linked: BTreeSet<String> = peer_links.iter().flat_map(|l| [l.a.clone(), l.b.clone()]).collect();
    let mut hosts = Vec::new();
    for pair in &pairs {
        let host = build_host(pair, &order, &linked, prefer, &mut outcome);
        if host.routes.is_empty() {
            outcome.notes.push(Note {
                host: host.name,
                message: "skipped: neither file gives a route (no LAN or tailnet address, no USB4 link)".into(),
            });
        } else {
            hosts.push(host);
        }
    }

    let gateways = fp
        .gateways
        .iter()
        .map(|g| {
            let mac = normalize_mac(&g.mac).unwrap_or_else(|| g.mac.clone());
            Gateway {
                name: g.name.clone(),
                address: g.ip.clone(),
                mac,
                probe_ports: g.probe_ports.clone(),
                notes: g.notes.clone(),
            }
        })
        .collect();
    let inventory = Inventory {
        json_schema: None,
        schema: SCHEMA_ID.to_string(),
        policy: Policy {
            route_order_default: RouteOrder {
                away: vec![
                    RouteKind::Usb4,
                    RouteKind::Tailnet,
                    RouteKind::Jump,
                    RouteKind::CloudflareTunnel,
                ],
                home: order,
            },
            probe_budget_ms: DEFAULT_PROBE_BUDGET_MS,
            location: LocationDetection {
                method: LocationMethod::GatewayMac,
                gateways,
            },
        },
        hosts,
        peer_links,
    };
    outcome.errors.extend(inventory.validate());
    let unresolved = outcome.conflicts.iter().any(|c| c.resolution.is_none());
    if !unresolved && outcome.errors.is_empty() {
        outcome.inventory = Some(inventory);
    }
    outcome
}

fn build_host(
    pair: &Pair<'_>,
    order: &[RouteKind],
    linked: &BTreeSet<String>,
    prefer: Option<Source>,
    outcome: &mut ImportOutcome,
) -> Host {
    let name = pair.key.clone();
    // Records a disagreement and returns the side `--prefer` picked, if any.
    let record = |outcome: &mut ImportOutcome, kind: ConflictKind, fp_vals: Vec<String>, tb_vals: Vec<String>| {
        outcome.conflicts.push(Conflict {
            host: name.clone(),
            kind,
            fleet_paths: fp_vals,
            thunderbolt_peers: tb_vals,
            resolution: prefer,
        });
        prefer
    };

    // LAN addresses: when both files know the host, `lan: []` is a statement, not a gap.
    let fp_lan: Option<Vec<String>> = pair.fp.map(|h| dedup_keep_order(h.lan.iter().cloned()));
    let tb_all: Option<Vec<String>> = pair.tb.map(|p| dedup_keep_order(p.lan_addresses.iter().cloned()));
    let tb_lan: Option<Vec<String>> = tb_all
        .as_ref()
        .map(|all| all.iter().filter(|a| !is_tailnet_ip(a)).cloned().collect());
    let tb_tailnet: Vec<String> = tb_all
        .as_ref()
        .map(|all| all.iter().filter(|a| is_tailnet_ip(a)).cloned().collect())
        .unwrap_or_default();

    let lan: Vec<String> = match (&fp_lan, &tb_lan) {
        (Some(f), Some(t)) => {
            if sorted_set(f) == sorted_set(t) {
                f.clone()
            } else {
                match record(outcome, ConflictKind::LanAddress, f.clone(), t.clone()) {
                    Some(Source::ThunderboltPeers) => t.clone(),
                    _ => f.clone(),
                }
            }
        }
        (Some(f), None) => f.clone(),
        (None, Some(t)) => t.clone(),
        (None, None) => Vec::new(),
    };

    // Tailnet: the name is preferred over the address when fleet-paths has both.
    let fp_ts_ip = pair.fp.and_then(|h| h.tailnet.clone()).filter(|v| !v.trim().is_empty());
    let fp_ts_name = pair
        .fp
        .and_then(|h| h.magic_dns.clone())
        .filter(|v| !v.trim().is_empty());
    let mut tailnet_addr: Option<String> = fp_ts_name.clone().or_else(|| fp_ts_ip.clone());
    if pair.fp.is_some() && !tb_tailnet.is_empty() {
        let fp_set: BTreeSet<String> = fp_ts_ip.iter().map(|v| canonical_address(v)).collect();
        if sorted_set(&tb_tailnet) != fp_set {
            let fp_vals: Vec<String> = fp_ts_ip.iter().cloned().collect();
            if record(outcome, ConflictKind::TailnetAddress, fp_vals, tb_tailnet.clone())
                == Some(Source::ThunderboltPeers)
            {
                tailnet_addr = tb_tailnet.first().cloned();
            }
        }
    } else if pair.fp.is_none() {
        tailnet_addr = tb_tailnet.first().cloned();
    }

    // Services.
    let mut services = Services::default();
    if let Some(fp_host) = pair.fp {
        for (svc_name, svc) in &fp_host.services {
            let parsed_via: Vec<Option<RouteKind>> = svc.via.iter().map(|v| parse_via(v)).collect();
            let mut via: Vec<RouteKind> = parsed_via.iter().flatten().copied().collect();
            let mut seen_via = BTreeSet::new();
            via.retain(|k| seen_via.insert(*k));
            if parsed_via.iter().any(Option::is_none) || svc.ports.is_empty() {
                outcome.errors.push(Issue {
                    code: IssueCode::Parse,
                    host: Some(name.clone()),
                    message: format!("fleet-paths service '{svc_name}' has an unknown `via` kind or no ports"),
                });
                continue;
            }
            let entry = Some(Service {
                ports: svc.ports.clone(),
                via,
                notes: None,
                ..Service::default()
            });
            match svc_name.as_str() {
                "ssh" => services.ssh = entry,
                "smb" => services.smb = entry,
                "rdp" => services.rdp = entry,
                "winrm" => services.winrm = entry,
                "agentbus" => services.agentbus = entry,
                "iperf" => services.iperf = entry,
                "https" => services.https = entry,
                other => outcome.errors.push(Issue {
                    code: IssueCode::Parse,
                    host: Some(name.clone()),
                    message: format!(
                        "fleet-paths service '{other}' is not one of ssh, smb, rdp, winrm, agentbus, iperf, https"
                    ),
                }),
            }
        }
    }
    if let Some(peer) = pair.tb {
        if let Some(port) = peer.ssh_port {
            match services.ssh.as_ref() {
                Some(existing) if !existing.ports.contains(&port) => {
                    let fp_vals = existing.ports.iter().map(u16::to_string).collect();
                    if record(outcome, ConflictKind::SshPort, fp_vals, vec![port.to_string()])
                        == Some(Source::ThunderboltPeers)
                    {
                        services.ssh = Some(Service {
                            ports: vec![port],
                            via: Vec::new(),
                            notes: None,
                            ..Service::default()
                        });
                    }
                }
                Some(_) => {}
                None => {
                    services.ssh = Some(Service {
                        ports: vec![port],
                        via: Vec::new(),
                        notes: None,
                        ..Service::default()
                    });
                }
            }
        }
        // The registry carries a default WinRM port for every peer, but only Windows hosts run WinRM.
        let is_windows = peer
            .os_family
            .as_deref()
            .is_some_and(|os| os.eq_ignore_ascii_case("windows"));
        if let (true, None, Some(port)) = (is_windows, services.winrm.as_ref(), peer.win_rm_port) {
            services.winrm = Some(Service {
                ports: vec![port],
                via: Vec::new(),
                notes: None,
                ..Service::default()
            });
        }
    }

    // Routes.
    let mut routes = Vec::new();
    // USB4 is point to point: only a host that is an end of a declared link gets a usb4 route.
    if pair.tb.is_some() && linked.contains(&pair.key) {
        routes.push(Route {
            kind: RouteKind::Usb4,
            address: None,
            probe: None,
            priority: base_priority(order, RouteKind::Usb4),
            locations: vec![Location::Any],
            tailnet_first_reason: None,
            via_host: None,
            target_port: None,
            allowed_services: Vec::new(),
            vlan: None,
            l2_domain: None,
            bandwidth_mbps: None,
            services: None,
            notes: Some("address derives from the Thunderbolt registry node id".into()),
        });
    }
    let preferred_lan = pair.fp.and_then(|h| h.preferred_lan.clone());
    for (i, addr) in lan.iter().enumerate() {
        let is_preferred = preferred_lan.as_deref() == Some(addr.as_str());
        routes.push(Route {
            kind: RouteKind::Lan,
            address: Some(addr.clone()),
            probe: None,
            priority: base_priority(order, RouteKind::Lan) + u32::try_from(i).unwrap_or(0),
            locations: vec![Location::Home],
            tailnet_first_reason: None,
            via_host: None,
            target_port: None,
            allowed_services: Vec::new(),
            vlan: None,
            l2_domain: None,
            bandwidth_mbps: None,
            services: None,
            notes: is_preferred.then(|| "preferredLan in fleet-paths".to_string()),
        });
    }
    if let Some(addr) = tailnet_addr {
        routes.push(Route {
            kind: RouteKind::Tailnet,
            address: Some(addr),
            probe: None,
            priority: base_priority(order, RouteKind::Tailnet),
            locations: vec![Location::Any],
            tailnet_first_reason: None,
            via_host: None,
            target_port: None,
            allowed_services: Vec::new(),
            vlan: None,
            l2_domain: None,
            bandwidth_mbps: None,
            services: None,
            notes: None,
        });
    }

    match (pair.fp, pair.tb) {
        (Some(_), None) => outcome.notes.push(Note {
            host: name.clone(),
            message: "only in fleet-paths: no USB4 route, user, OS or WinRM port".into(),
        }),
        (None, Some(_)) => outcome.notes.push(Note {
            host: name.clone(),
            message: "only in thunderbolt-peers: no tailnet name or service ports beyond SSH and WinRM".into(),
        }),
        _ => {}
    }

    let aliases = pair.tb.map_or_else(Vec::new, |p| {
        dedup_keep_order(
            std::iter::once(p.name.clone())
                .chain(p.aliases.iter().cloned())
                .filter(|a| !a.eq_ignore_ascii_case(&name)),
        )
    });
    Host {
        name: name.clone(),
        aliases,
        host_kind: None,
        parent_host: None,
        wsl_distro: None,
        shell: None,
        status: None,
        os: pair.tb.and_then(
            |p| match p.os_family.as_deref().map(str::to_ascii_lowercase).as_deref() {
                Some("windows") => Some(OsFamily::Windows),
                Some("linux") => Some(OsFamily::Linux),
                _ => None,
            },
        ),
        user: pair.tb.and_then(|p| p.ssh_user.clone()),
        identity: Identity {
            host_key_alias: name,
            host_key_fingerprints: Vec::new(),
            rdp_cert_thumbprint: None,
            usb4_node_id: pair.tb.and_then(|p| p.node_id_hex.clone()),
        },
        routes,
        services,
        wake: None,
        notes: pair.fp.and_then(|h| h.notes.clone()),
    }
}
