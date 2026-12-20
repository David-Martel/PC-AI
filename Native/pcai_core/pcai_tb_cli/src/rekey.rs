//! Re-keys this host's block of a recorded USB4 route plan after Windows re-enumerates an adapter.
//!
//! Windows gives a USB4 P2P adapter a new ifIndex, and after a hub-port change a new GUID, MAC
//! and alias too. A recorded route plan names the adapter by those values, so link health used
//! to refuse it (`InstanceChanged`) until every host was recollected. The derived /30 and the
//! host routes depend only on the two host names, so only the adapter tuple has to move. This
//! module keys the move on the verified peer: an endpoint is re-keyed only when the adapter
//! now carrying that planned peer (proved by the NTLM handshake of `register`/`discover`, not
//! by a MAC) is the only candidate. A peer that changed behind the same adapter, an unverified
//! peer and an ambiguous hub are reported and never re-keyed. See `docs/usb4/link-health.md`.

use crate::route_plan::{HostRoutePlan, PlannedEdgeEnd, RouteActionKind, RoutePlan, ROUTE_PLAN_SCHEMA};
use anyhow::{ensure, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::net::Ipv4Addr;

pub const REKEY_SCHEMA: &str = "pcai.usb4-route-rekey/v1";

/// One IPv4 address a live adapter holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveIpv4 {
    pub address: String,
    pub prefix_length: u8,
}

/// One live USB4 adapter with the peer verified behind it, if any.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveAdapter {
    pub interface_index: u32,
    pub interface_guid: String,
    pub mac: String,
    pub interface_alias: String,
    pub up: bool,
    /// Host name proved by a handshake on this adapter; `None` when nothing was verified.
    pub verified_peer: Option<String>,
    /// The IPv4 addresses the adapter holds now. A recorded plan that relied on the derived /30
    /// being present is only re-keyed to an adapter that still holds it.
    pub ipv4: Vec<LiveIpv4>,
}

/// Maps every known spelling of a host to one canonical name.
#[derive(Debug, Clone, Default)]
pub struct PeerNames {
    map: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AdapterTuple {
    pub interface_index: u32,
    pub interface_guid: String,
    pub mac: String,
    pub interface_alias: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum EndpointOutcome {
    Unchanged,
    Rekeyed {
        to: AdapterTuple,
    },
    /// The adapter is present but a different host answers behind it.
    PeerChanged {
        verified_peer: String,
    },
    /// The adapter is present and nothing was verified behind it.
    PeerUnverified,
    /// Several adapters carry the planned peer and none is the planned one.
    Ambiguous {
        candidates: usize,
    },
    /// No live adapter carries the planned identity or the planned peer.
    AdapterGone,
    /// The planned peer is behind exactly one adapter, but the recorded plan relied on the derived
    /// /30 already being on the old adapter (no apply command, an address guard) and the new one
    /// does not hold it. Re-keying would emit a plan whose guard aborts and that cannot assign it.
    AddressMissing {
        address: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EndpointRekey {
    pub edge_id: String,
    pub peer: String,
    pub planned: AdapterTuple,
    #[serde(flatten)]
    pub outcome: EndpointOutcome,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RekeyReport {
    pub schema: String,
    pub host: String,
    pub endpoints: Vec<EndpointRekey>,
    pub warnings: Vec<String>,
    /// A host-scoped plan, present only when every local endpoint is Unchanged or Rekeyed and
    /// at least one was re-keyed.
    pub plan: Option<RoutePlan>,
}

impl PeerNames {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `canonical` and each alias, case-insensitively.
    pub fn insert(&mut self, canonical: &str, aliases: &[String]) {
        let canonical = canonical.trim().to_ascii_lowercase();
        self.map.insert(canonical.clone(), canonical.clone());
        for alias in aliases {
            self.map.insert(alias.trim().to_ascii_lowercase(), canonical.clone());
        }
    }

    pub fn canonical(&self, name: &str) -> String {
        let lower = name.trim().to_ascii_lowercase();
        self.map.get(&lower).cloned().unwrap_or(lower)
    }

    pub fn is_known(&self, name: &str) -> bool {
        self.map.contains_key(&name.trim().to_ascii_lowercase())
    }
}

/// What a re-keyed plan records about where it came from.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RekeyProvenance {
    pub schema: String,
    pub host: String,
    /// When the plan this one was derived from was evaluated.
    pub previous_evaluated_at_utc: DateTime<Utc>,
    pub moves: Vec<RekeyMove>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RekeyMove {
    pub peer: String,
    pub from: AdapterTuple,
    pub to: AdapterTuple,
}

/// Rewrites every ifIndex a generated PowerShell line names, in one pass so swaps cannot chain.
/// The planner only writes an index after `-InterfaceIndex `, `ifIndex ` or `|` (journal keys).
fn remap_indices(text: &str, map: &BTreeMap<u32, u32>) -> String {
    const PREFIXES: [&str; 3] = ["-InterfaceIndex ", "ifIndex ", "|"];
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < bytes.len() {
        let prefix = PREFIXES.iter().find(|p| text[i..].starts_with(**p));
        let Some(prefix) = prefix else {
            let ch = text[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
            continue;
        };
        out.push_str(prefix);
        i += prefix.len();
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        let digits = &text[start..i];
        let followed_by_number = bytes.get(i).is_some_and(|b| b.is_ascii_digit() || *b == b'.');
        match digits.parse::<u32>().ok().and_then(|n| map.get(&n)) {
            Some(new) if !digits.is_empty() && !followed_by_number => out.push_str(&new.to_string()),
            _ => out.push_str(digits),
        }
    }
    out
}

fn tuple_of(end: &crate::route_plan::PlannedEdgeEnd) -> AdapterTuple {
    AdapterTuple {
        interface_index: end.interface_index,
        interface_guid: end.interface_guid.clone(),
        mac: end.mac.clone(),
        interface_alias: end.interface_alias.clone(),
    }
}

fn same_identity(a: &AdapterTuple, live: &LiveAdapter) -> bool {
    a.interface_guid
        .eq_ignore_ascii_case(live.interface_guid.trim_matches(|c| c == '{' || c == '}'))
        && a.mac.eq_ignore_ascii_case(&live.mac.replace(':', "-"))
}

/// The tuple a live adapter would be re-keyed to. Its GUID and MAC are spliced into single-quoted
/// PowerShell guard and rollback commands, and `--input` is a file, so both must be well-formed
/// before they reach a command line (the same checks `fabric_plan` applies to an observation).
fn validated_tuple(live: &LiveAdapter) -> Result<AdapterTuple> {
    let guid = crate::fabric_plan::normalized_guid(&live.interface_guid)
        .map_err(|e| anyhow::anyhow!("Live adapter ifIndex {}: {e}", live.interface_index))?;
    let mac = crate::fabric_plan::normalized_mac(&live.mac)
        .map_err(|e| anyhow::anyhow!("Live adapter ifIndex {}: {e}", live.interface_index))?;
    ensure!(live.interface_index > 0, "Live adapter has ifIndex 0");
    ensure!(
        !live.interface_alias.is_empty()
            && live.interface_alias.len() <= 256
            && !live.interface_alias.chars().any(char::is_control),
        "Live adapter ifIndex {} has an invalid alias",
        live.interface_index
    );
    Ok(AdapterTuple {
        interface_index: live.interface_index,
        interface_guid: guid,
        mac: mac.replace(':', "-").to_ascii_uppercase(),
        interface_alias: live.interface_alias.clone(),
    })
}

/// The derived address the recorded plan relied on but did not own (its address action was
/// `already_present`), when the live adapter does not hold it as the planned /30.
fn missing_planned_address(block: &HostRoutePlan, local: &PlannedEdgeEnd, live: &LiveAdapter) -> Option<String> {
    let relied_on = block.actions.iter().any(|a| {
        a.kind == RouteActionKind::EdgeAddress
            && a.interface_index == local.interface_index
            && a.already_present
            && a.target == format!("{}/30", local.ipv4_address)
    });
    if !relied_on {
        return None;
    }
    let wanted = local.ipv4_address.parse::<Ipv4Addr>().ok();
    let held = live
        .ipv4
        .iter()
        .any(|a| a.prefix_length == 30 && a.address.parse::<Ipv4Addr>().ok() == wanted && wanted.is_some());
    (!held).then(|| local.ipv4_address.clone())
}

/// Classifies this host's endpoints of `previous` against the live adapters and, when every
/// endpoint is unchanged or re-keyable, returns a host-scoped plan valid from `now` to
/// `expires_at`. Only this host's block is carried: the other hosts' blocks were not observed
/// again, so they are not re-issued.
///
/// # Errors
///
/// Fails when the previous plan has an unsupported schema, was itself re-keyed for another host,
/// names this host on an edge without carrying its host block, or an endpoint's adapter tuple
/// would collide with another local endpoint after the move.
pub fn rekey_plan(
    previous: &RoutePlan,
    host: &str,
    live: &[LiveAdapter],
    names: &PeerNames,
    now: DateTime<Utc>,
    expires_at: DateTime<Utc>,
) -> Result<RekeyReport> {
    ensure!(previous.schema == ROUTE_PLAN_SCHEMA, "Unsupported route plan schema");
    // A plan the address-plane check refused (an overlap with Tailscale, Docker or a live route) says "do not use
    // this plan"; re-keying it must not launder it into a fresh one with a valid lifetime.
    ensure!(
        !previous.address_plane.refused,
        "The recorded plan was refused by the address-plane check and must not be re-keyed; fix the overlap and record a new plan"
    );
    ensure!(expires_at > now, "The re-keyed plan must expire after it is evaluated");
    let host = names.canonical(host);
    // A re-keyed plan keeps both endpoints of its edges but only its own host's block, so the
    // peer's address guard and actions are not in it. Re-keying it for the peer would skip the
    // /30 check and emit a plan with no host block.
    if let Some(scope) = &previous.rekey {
        let scoped = names.canonical(&scope.host);
        ensure!(
            scoped == host,
            "The recorded plan was re-keyed for {scoped} only and carries no block for {host}; re-key the plan recorded for every host"
        );
    }
    let on_an_edge = previous
        .edges
        .iter()
        .any(|e| e.endpoints.iter().any(|p| names.canonical(&p.host) == host));
    let block = previous.hosts.iter().find(|h| names.canonical(&h.host) == host);
    ensure!(
        !on_an_edge || block.is_some(),
        "The recorded plan names {host} on an edge but carries no host block for it, so its guard and actions are unknown; re-key the plan recorded for every host"
    );
    let mut report = RekeyReport {
        schema: REKEY_SCHEMA.into(),
        host: host.clone(),
        endpoints: vec![],
        warnings: vec![],
        plan: None,
    };
    let mut moves: Vec<RekeyMove> = vec![];
    for edge in &previous.edges {
        let Some(local) = edge.endpoints.iter().find(|e| names.canonical(&e.host) == host) else {
            continue;
        };
        let peer_end = edge.endpoints.iter().find(|e| names.canonical(&e.host) != host);
        let peer = peer_end.map_or_else(String::new, |e| names.canonical(&e.host));
        if !peer.is_empty() && !names.is_known(&peer) {
            report
                .warnings
                .push(format!("Peer '{peer}' is not in the name map; compared by exact name"));
        }
        let planned = tuple_of(local);
        let candidates: Vec<&LiveAdapter> = live
            .iter()
            .filter(|a| a.up && a.verified_peer.as_deref().is_some_and(|p| names.canonical(p) == peer))
            .collect();
        let outcome = if candidates
            .iter()
            .any(|a| same_identity(&planned, a) && a.interface_index == planned.interface_index)
        {
            EndpointOutcome::Unchanged
        } else if candidates.len() == 1 {
            let to = validated_tuple(candidates[0])?;
            let address = block.and_then(|b| missing_planned_address(b, local, candidates[0]));
            if let Some(address) = address {
                EndpointOutcome::AddressMissing { address }
            } else {
                moves.push(RekeyMove {
                    peer: peer.clone(),
                    from: planned.clone(),
                    to: to.clone(),
                });
                EndpointOutcome::Rekeyed { to }
            }
        } else if candidates.len() > 1 {
            EndpointOutcome::Ambiguous {
                candidates: candidates.len(),
            }
        } else if let Some(same) = live.iter().find(|a| same_identity(&planned, a)) {
            match &same.verified_peer {
                Some(other) => EndpointOutcome::PeerChanged {
                    verified_peer: names.canonical(other),
                },
                None => EndpointOutcome::PeerUnverified,
            }
        } else {
            EndpointOutcome::AdapterGone
        };
        report.endpoints.push(EndpointRekey {
            edge_id: edge.edge_id.clone(),
            peer,
            planned,
            outcome,
        });
    }
    let all_resolved = report
        .endpoints
        .iter()
        .all(|e| matches!(e.outcome, EndpointOutcome::Unchanged | EndpointOutcome::Rekeyed { .. }));
    if report.endpoints.is_empty() {
        report.warnings.push(format!("The plan has no endpoint on {host}"));
    }
    if !all_resolved || moves.is_empty() {
        return Ok(report);
    }
    let mut finals: Vec<u32> = report
        .endpoints
        .iter()
        .map(|e| match &e.outcome {
            EndpointOutcome::Rekeyed { to } => to.interface_index,
            _ => e.planned.interface_index,
        })
        .collect();
    finals.sort_unstable();
    finals.dedup();
    ensure!(
        finals.len() == report.endpoints.len(),
        "Two local endpoints would share one ifIndex after the move"
    );
    report.plan = Some(apply_moves(previous, &host, &moves, names, now, expires_at)?);
    Ok(report)
}

/// Every plan id a host block's commands journal under. The block is found by canonical name,
/// because a plan recorded under a registry alias names the host by that alias; missing it would
/// leave the re-keyed commands writing the previous plan's journal.
fn journal_ids(plan: &RoutePlan, host: &str, names: &PeerNames) -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    for block in plan.hosts.iter().filter(|h| names.canonical(&h.host) == host) {
        for line in block
            .actions
            .iter()
            .flat_map(|a| [a.apply.as_deref(), a.rollback.as_deref()])
            .flatten()
        {
            for (end, _) in line.match_indices(".journal") {
                if let Some(id) = end.checked_sub(16).and_then(|start| line.get(start..end)) {
                    if id.bytes().all(|b| b.is_ascii_hexdigit()) {
                        ids.insert(id.to_string());
                    }
                }
            }
        }
    }
    ids
}

/// Replaces every adapter MAC and GUID a generated line names, in one pass, so two adapters that
/// exchange identities (A to B while B to A) or a chain (A to B while B to C) never rewrite a value
/// twice. Index moves get the same treatment from `remap_indices`.
fn remap_identities(text: &str, pairs: &[(String, String)]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        if let Some((from, to)) = pairs
            .iter()
            .find(|(from, _)| !from.is_empty() && text[i..].starts_with(from.as_str()))
        {
            out.push_str(to);
            i += from.len();
            continue;
        }
        let ch = text[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn apply_moves(
    previous: &RoutePlan,
    host: &str,
    moves: &[RekeyMove],
    names: &PeerNames,
    now: DateTime<Utc>,
    expires_at: DateTime<Utc>,
) -> Result<RoutePlan> {
    use sha2::{Digest, Sha256};
    let mut plan = previous.clone();
    plan.edges
        .retain(|e| e.endpoints.iter().any(|p| names.canonical(&p.host) == host));
    plan.paths.retain(|p| names.canonical(&p.from) == host);
    plan.hosts.retain(|h| names.canonical(&h.host) == host);
    let index_map: BTreeMap<u32, u32> = moves
        .iter()
        .map(|m| (m.from.interface_index, m.to.interface_index))
        .collect();
    for edge in &mut plan.edges {
        for end in &mut edge.endpoints {
            if names.canonical(&end.host) != host {
                continue;
            }
            if let Some(m) = moves
                .iter()
                .find(|m| m.from.interface_guid == end.interface_guid && m.from.interface_index == end.interface_index)
            {
                end.interface_index = m.to.interface_index;
                end.interface_guid.clone_from(&m.to.interface_guid);
                end.mac.clone_from(&m.to.mac);
                end.interface_alias.clone_from(&m.to.interface_alias);
                // The edge identity hashes the adapter GUID and MAC, not the ifIndex: an
                // index-only move keeps the edge, a new instance is a new edge.
                if m.from.interface_guid != m.to.interface_guid || m.from.mac != m.to.mac {
                    let digest = Sha256::digest(format!("{}|{}|{}", edge.edge_id, m.to.interface_guid, m.to.mac));
                    edge.edge_id = hex::encode(digest);
                }
            }
        }
    }
    let old_ids = journal_ids(previous, host, names);
    // The recorded id hashed only its evaluation time and edge ids. An index-only move keeps
    // every edge id, so a host on every edge re-keyed at that instant would get the old id back.
    // The re-key id is domain-separated and also hashes the recorded plan's time and each move.
    let new_id = {
        let mut hasher = Sha256::new();
        let (recorded_at, rekeyed_at) = (previous.evaluated_at_utc.to_rfc3339(), now.to_rfc3339());
        for part in [REKEY_SCHEMA, host, recorded_at.as_str(), rekeyed_at.as_str()] {
            hasher.update(part.as_bytes());
            hasher.update(b"\n");
        }
        for m in moves {
            for tuple in [&m.from, &m.to] {
                hasher.update(
                    format!(
                        "{}|{}|{}|{}\n",
                        tuple.interface_index, tuple.interface_guid, tuple.mac, tuple.interface_alias
                    )
                    .as_bytes(),
                );
            }
        }
        for edge in &plan.edges {
            hasher.update(edge.edge_id.as_bytes());
            hasher.update(b"\n");
        }
        hex::encode(hasher.finalize())[..16].to_string()
    };
    ensure!(
        !old_ids.contains(&new_id),
        "The re-keyed plan id {new_id} equals the recorded plan's; refusing to share its journal"
    );
    let old_clock = crate::route_plan::apply_clock_guard(previous.evaluated_at_utc, previous.expires_at_utc);
    let new_clock = crate::route_plan::apply_clock_guard(now, expires_at);
    let identity_pairs: Vec<(String, String)> = moves
        .iter()
        .flat_map(|m| {
            [
                (m.from.mac.clone(), m.to.mac.clone()),
                (m.from.interface_guid.clone(), m.to.interface_guid.clone()),
            ]
        })
        .collect();
    let rewrite = |text: &str| -> String {
        let mut text = remap_identities(text, &identity_pairs).replace(&old_clock, &new_clock);
        for old_id in &old_ids {
            text = text.replace(old_id.as_str(), &new_id);
        }
        remap_indices(&text, &index_map)
    };
    for block in &mut plan.hosts {
        block.guard = block.guard.iter().map(|l| rewrite(l)).collect();
        block.preflight = block.preflight.iter().map(|l| rewrite(l)).collect();
        for action in &mut block.actions {
            if let Some(&to) = index_map.get(&action.interface_index) {
                action.interface_index = to;
            }
            // A forwarding target names its ifIndex ("IPv4 forwarding on ifIndex 19").
            action.target = remap_indices(&action.target, &index_map);
            action.apply = action.apply.as_deref().map(&rewrite);
            action.rollback = action.rollback.as_deref().map(&rewrite);
            action.note = action.note.as_deref().map(&rewrite);
        }
        block
            .actions
            .sort_by_key(|a| (a.kind, a.interface_index, a.target.clone()));
        let mut keyed: BTreeMap<u32, ()> = BTreeMap::new();
        keyed.extend(index_map.values().map(|v| (*v, ())));
    }
    plan.evaluated_at_utc = now;
    plan.expires_at_utc = expires_at;
    plan.warnings.push(format!(
        "Re-keyed from the plan evaluated at {} for {host} only: the adapter identity moved while the verified peer stayed the same. The other hosts' blocks were not re-issued.",
        previous.evaluated_at_utc.to_rfc3339()
    ));
    plan.rekey = Some(RekeyProvenance {
        schema: REKEY_SCHEMA.into(),
        host: host.to_string(),
        previous_evaluated_at_utc: previous.evaluated_at_utc,
        moves: moves.to_vec(),
    });
    Ok(plan)
}

/// Refuses a `register` report written on another host. Two hosts that face the same peer both
/// verify it, so another host's report would re-key this host's block onto that host's adapter.
///
/// # Errors
///
/// Fails when the report's computer name is not `host` under canonical names.
pub fn ensure_report_host(report_host: &str, host: &str, names: &PeerNames) -> Result<()> {
    let (from, to) = (names.canonical(report_host), names.canonical(host));
    ensure!(
        !from.is_empty() && from == to,
        "The register report was written on '{from}', but route-rekey is re-keying '{to}'; use that host's own report"
    );
    Ok(())
}

impl PeerNames {
    /// Every inventory host name maps to itself and each alias to it.
    #[must_use]
    pub fn from_inventory(inventory: &crate::inventory::Inventory) -> Self {
        let mut names = Self::new();
        for host in &inventory.hosts {
            names.insert(&host.name, &host.aliases);
        }
        names
    }
}

/// Reads the adapters of a `register` report and the peer each one verified by handshake.
/// An adapter whose handshakes name two different hosts verifies none.
#[must_use]
pub fn live_adapters_from_report(report: &crate::configure::ThunderboltRegistrationReport) -> Vec<LiveAdapter> {
    report
        .adapters
        .iter()
        .map(|adapter| {
            let mut peers: Vec<String> = report
                .discovered_peers
                .iter()
                .filter(|p| {
                    p.interface_index == adapter.interface_index
                        && crate::handshake::is_admissible_for_route_mutation(p)
                })
                .filter_map(|p| p.peer_name.clone())
                .map(|name| name.to_ascii_lowercase())
                .collect();
            peers.sort();
            peers.dedup();
            LiveAdapter {
                interface_index: adapter.interface_index,
                interface_guid: adapter.adapter_guid.clone(),
                mac: adapter.mac_address.clone(),
                interface_alias: adapter.interface_alias.clone(),
                up: adapter.operational_status.eq_ignore_ascii_case("up"),
                verified_peer: if peers.len() == 1 { peers.pop() } else { None },
                ipv4: adapter
                    .addresses
                    .iter()
                    .filter(|a| a.address_family.eq_ignore_ascii_case("ipv4"))
                    .map(|a| LiveIpv4 {
                        address: a.address.clone(),
                        prefix_length: a.prefix_length,
                    })
                    .collect(),
            }
        })
        .collect()
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::fabric_plan::FabricObservation;
    use crate::route_plan::{build_route_plan, RoutePolicy, ROUTE_POLICY_SCHEMA};

    const HUB_CHAIN: &str = include_str!("../tests/fixtures/usb4-hub-chain-observation.json");
    const GEN9_GUID: &str = "a0000000-0000-4000-8000-000000000928";
    const GEN9_MAC: &str = "02-00-00-09-00-28";

    fn t0() -> DateTime<Utc> {
        "2026-11-21T09:31:00Z".parse().unwrap()
    }
    fn expires() -> DateTime<Utc> {
        "2026-11-21T09:33:00Z".parse().unwrap()
    }
    fn fleet() -> BTreeSet<String> {
        ["dtm-p1gen7", "dtm-p1gen9", "dtm-super-nuc"]
            .into_iter()
            .map(String::from)
            .collect()
    }
    fn policy() -> RoutePolicy {
        RoutePolicy {
            schema: ROUTE_POLICY_SCHEMA.into(),
            transit_hosts: vec!["dtm-super-nuc".into()],
            route_metric: 5,
        }
    }
    /// The fixture holds a placeholder for the NUC's derived gen9 address (scrubbed in #561);
    /// it is filled from the same derivation the planner uses.
    fn plan_from(text: &str) -> RoutePlan {
        let nuc = crate::identity::compute_commutative_pairwise_ipv4("dtm-p1gen9", "dtm-super-nuc")
            .unwrap()
            .peer_ipv4_address;
        let observation: FabricObservation = serde_json::from_str(&text.replace("@NUC_POOL_ADDRESS@", &nuc)).unwrap();
        build_route_plan(&observation, &policy(), &fleet(), t0()).unwrap()
    }
    /// The same recorded chain after Windows moved gen9's adapter: `moved` rewrites its tuple.
    fn moved_observation(index: u32, guid: &str, mac: &str, alias: &str) -> String {
        HUB_CHAIN
            .replace("\"interface_index\": 28", &format!("\"interface_index\": {index}"))
            .replace("%28", &format!("%{index}"))
            .replace(GEN9_GUID, guid)
            .replace(&GEN9_MAC.replace('-', ":"), &mac.replace('-', ":"))
            .replace(GEN9_MAC, mac)
            .replace("Ethernet 18", alias)
    }
    fn adapter(index: u32, guid: &str, mac: &str, alias: &str, peer: Option<&str>) -> LiveAdapter {
        LiveAdapter {
            interface_index: index,
            interface_guid: guid.into(),
            mac: mac.into(),
            interface_alias: alias.into(),
            up: true,
            verified_peer: peer.map(String::from),
            ipv4: vec![],
        }
    }
    fn holding(mut live: LiveAdapter, end: &PlannedEdgeEnd, prefix_length: u8) -> LiveAdapter {
        live.ipv4.push(LiveIpv4 {
            address: end.ipv4_address.clone(),
            prefix_length,
        });
        live
    }
    /// Each of the NUC's recorded endpoints with the peer it faces.
    fn nuc_ends(plan: &RoutePlan) -> Vec<(String, PlannedEdgeEnd)> {
        plan.edges
            .iter()
            .flat_map(|e| e.endpoints.iter().map(move |p| (e, p)))
            .filter(|(_, p)| p.host == "dtm-super-nuc")
            .map(|(e, p)| {
                let peer = e.endpoints.iter().find(|q| q.host != "dtm-super-nuc").unwrap();
                (peer.host.clone(), p.clone())
            })
            .collect()
    }
    /// The NUC after Windows re-enumerated its ifIndex 19 adapter as 20 while the link to gen7 stayed;
    /// `moved_prefix` is the prefix of the derived address the moved adapter holds (`None`: none).
    fn nuc_live(plan: &RoutePlan, moved_prefix: Option<u8>) -> Vec<LiveAdapter> {
        nuc_ends(plan)
            .iter()
            .map(|(peer, end)| {
                let moved = end.interface_index == 19;
                let index = if moved { 20 } else { end.interface_index };
                let live = adapter(index, &end.interface_guid, &end.mac, &end.interface_alias, Some(peer));
                match (moved, moved_prefix) {
                    (true, None) => live,
                    (true, Some(prefix)) => holding(live, end, prefix),
                    (false, _) => holding(live, end, 30),
                }
            })
            .collect()
    }
    fn names() -> PeerNames {
        let mut names = PeerNames::new();
        for host in ["dtm-p1gen7", "dtm-p1gen9", "dtm-super-nuc"] {
            names.insert(host, &[]);
        }
        names
    }
    /// Edge and plan identifiers hash the adapter tuple, so a fresh plan and a re-keyed one
    /// differ there by construction; everything else must be identical.
    fn comparable(plan: &RoutePlan, host: &str) -> serde_json::Value {
        let mut value = serde_json::to_value(plan).unwrap();
        let text = serde_json::to_string(&value).unwrap();
        let mut text = text;
        for edge in &plan.edges {
            let other = edge
                .endpoints
                .iter()
                .find(|e| e.host != host)
                .map_or("none", |e| e.host.as_str());
            text = text.replace(edge.edge_id.as_str(), &format!("EDGE-{other}"));
        }
        for h in &plan.hosts {
            for a in &h.actions {
                for line in [a.apply.as_deref(), a.rollback.as_deref()].into_iter().flatten() {
                    if let Some(pos) = line.find(".journal") {
                        let id = &line[pos - 16..pos];
                        text = text.replace(id, "PLANID");
                    }
                }
            }
        }
        value = serde_json::from_str(&text).unwrap();
        // Host scope: only this host's block and the edges and paths it takes part in.
        value["hosts"] = serde_json::Value::Array(
            value["hosts"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|h| h["host"] == host)
                .cloned()
                .collect(),
        );
        value["edges"] = serde_json::Value::Array(
            value["edges"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|e| e["endpoints"].as_array().unwrap().iter().any(|p| p["host"] == host))
                .cloned()
                .collect(),
        );
        value["paths"] = serde_json::Value::Array(
            value["paths"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|p| p["from"] == host)
                .cloned()
                .collect(),
        );
        value.as_object_mut().unwrap().remove("warnings");
        value.as_object_mut().unwrap().remove("rekey");
        value
    }

    // Protects: an ifIndex-only move with the same verified peer (the NUC case on 2026-12-14,
    // ifIndex 19 -> 20) yields exactly the host block a fresh plan would. Detects: a rewrite
    // that misses an index token, journal key, guard or clock line. Needs: the recorded hub
    // chain fixture. Breadcrumb: rekey_plan.
    #[test]
    fn index_only_move_matches_a_fresh_plan() {
        let before = plan_from(HUB_CHAIN);
        let fresh = plan_from(&moved_observation(40, GEN9_GUID, GEN9_MAC, "Ethernet 18"));
        let live = [adapter(40, GEN9_GUID, GEN9_MAC, "Ethernet 18", Some("dtm-super-nuc"))];
        let report = rekey_plan(&before, "dtm-p1gen9", &live, &names(), t0(), fresh.expires_at_utc).unwrap();
        assert!(matches!(report.endpoints[0].outcome, EndpointOutcome::Rekeyed { .. }));
        let rekeyed = report.plan.expect("a re-keyed plan");
        assert_eq!(comparable(&rekeyed, "dtm-p1gen9"), comparable(&fresh, "dtm-p1gen9"));
    }

    // Protects: a brand-new instance (new index, GUID, MAC and alias after a hub-port change)
    // behind the same verified peer is re-keyed to what a fresh plan would contain.
    #[test]
    fn new_instance_with_the_same_verified_peer_matches_a_fresh_plan() {
        let before = plan_from(HUB_CHAIN);
        let new_guid = "a0000000-0000-4000-8000-000000000999";
        let new_mac = "02-00-00-09-00-99";
        let fresh = plan_from(&moved_observation(41, new_guid, new_mac, "Ethernet 22"));
        let live = [adapter(41, new_guid, new_mac, "Ethernet 22", Some("dtm-super-nuc"))];
        let report = rekey_plan(&before, "dtm-p1gen9", &live, &names(), t0(), fresh.expires_at_utc).unwrap();
        let rekeyed = report.plan.expect("a re-keyed plan");
        assert_eq!(comparable(&rekeyed, "dtm-p1gen9"), comparable(&fresh, "dtm-p1gen9"));
        let guard = rekeyed
            .hosts
            .iter()
            .find(|h| h.host == "dtm-p1gen9")
            .unwrap()
            .guard
            .join(" ");
        assert!(guard.contains(new_guid) && !guard.contains(GEN9_GUID));
    }

    // Protects: the 2026-12-14 gen9 case. The planned adapter is back, but a different host
    // answers behind it, so nothing is re-keyed and the peer is named.
    #[test]
    fn a_different_peer_behind_the_same_adapter_is_never_rekeyed() {
        let before = plan_from(HUB_CHAIN);
        let live = [adapter(28, GEN9_GUID, GEN9_MAC, "Ethernet 18", Some("dtm-p1gen7"))];
        let report = rekey_plan(&before, "dtm-p1gen9", &live, &names(), t0(), expires()).unwrap();
        assert!(report.plan.is_none());
        assert_eq!(
            report.endpoints[0].outcome,
            EndpointOutcome::PeerChanged {
                verified_peer: "dtm-p1gen7".into()
            }
        );
    }

    // Protects: an adapter with the planned identity but no verified peer is not trusted by MAC
    // alone when its index moved; and a missing adapter is reported as gone.
    #[test]
    fn unverified_and_missing_adapters_are_reported_not_rekeyed() {
        let before = plan_from(HUB_CHAIN);
        let moved = [adapter(40, GEN9_GUID, GEN9_MAC, "Ethernet 18", None)];
        let report = rekey_plan(&before, "dtm-p1gen9", &moved, &names(), t0(), expires()).unwrap();
        assert!(report.plan.is_none());
        assert_eq!(report.endpoints[0].outcome, EndpointOutcome::PeerUnverified);
        let report = rekey_plan(&before, "dtm-p1gen9", &[], &names(), t0(), expires()).unwrap();
        assert_eq!(report.endpoints[0].outcome, EndpointOutcome::AdapterGone);
    }

    // Protects: two adapters carrying the planned peer (a hub with parallel segments) is
    // ambiguous unless one already is the planned adapter.
    #[test]
    fn two_candidates_for_the_planned_peer_are_ambiguous() {
        let before = plan_from(HUB_CHAIN);
        let live = [
            adapter(
                40,
                "a0000000-0000-4000-8000-000000000a01",
                "02-00-00-09-00-a1",
                "Ethernet 30",
                Some("dtm-super-nuc"),
            ),
            adapter(
                41,
                "a0000000-0000-4000-8000-000000000a02",
                "02-00-00-09-00-a2",
                "Ethernet 31",
                Some("dtm-super-nuc"),
            ),
        ];
        let report = rekey_plan(&before, "dtm-p1gen9", &live, &names(), t0(), expires()).unwrap();
        assert!(report.plan.is_none());
        assert_eq!(
            report.endpoints[0].outcome,
            EndpointOutcome::Ambiguous { candidates: 2 }
        );
    }

    // Protects: the registry and inventory spell ms01 differently (`minisforum` vs
    // `minisforum-ms01`); a verified peer is compared by canonical name, not by spelling.
    #[test]
    fn peer_aliases_compare_by_canonical_name() {
        let mut names = names();
        names.insert(
            "dtm-super-nuc",
            &["super-nuc".to_string(), "dtm-super-nuc.local".to_string()],
        );
        let before = plan_from(HUB_CHAIN);
        let live = [adapter(40, GEN9_GUID, GEN9_MAC, "Ethernet 18", Some("Super-NUC"))];
        let report = rekey_plan(&before, "dtm-p1gen9", &live, &names, t0(), expires()).unwrap();
        assert!(matches!(report.endpoints[0].outcome, EndpointOutcome::Rekeyed { .. }));
    }

    // Protects: simultaneous index swaps on one host (19 -> 20 while 20 -> 21) never chain.
    #[test]
    fn simultaneous_index_moves_do_not_chain() {
        let mut map = BTreeMap::new();
        map.insert(19, 20);
        map.insert(20, 21);
        assert_eq!(
            remap_indices(
                "Get-NetAdapter -InterfaceIndex 19; ifIndex 20 x; EdgeAddress|20|192.0.2.1/30",
                &map
            ),
            "Get-NetAdapter -InterfaceIndex 20; ifIndex 21 x; EdgeAddress|21|192.0.2.1/30"
        );
    }

    // Protects: the NUC on 2026-12-14. Its plan named ifIndex 19 for the link to gen9; Windows
    // re-enumerated the same adapter as ifIndex 20 while the link to gen7 stayed at 12. Detects:
    // a host with two edges being refused because one of them moved. Needs: the recorded chain.
    #[test]
    fn a_host_with_two_edges_rekeys_only_the_one_that_moved() {
        let before = plan_from(HUB_CHAIN);
        assert_eq!(nuc_ends(&before).len(), 2);
        let live = nuc_live(&before, Some(30));
        let report = rekey_plan(&before, "dtm-super-nuc", &live, &names(), t0(), expires()).unwrap();
        let outcomes: Vec<_> = report.endpoints.iter().map(|e| &e.outcome).collect();
        assert_eq!(
            outcomes
                .iter()
                .filter(|o| matches!(o, EndpointOutcome::Rekeyed { .. }))
                .count(),
            1
        );
        assert_eq!(
            outcomes
                .iter()
                .filter(|o| matches!(o, EndpointOutcome::Unchanged))
                .count(),
            1
        );
        let plan = report.plan.expect("a re-keyed plan");
        let block = plan.hosts.iter().find(|h| h.host == "dtm-super-nuc").unwrap();
        let text = block.guard.join(" ");
        assert!(
            text.contains("-InterfaceIndex 20 ") && text.contains("-InterfaceIndex 12 "),
            "{text}"
        );
        assert!(!text.contains("-InterfaceIndex 19 "), "{text}");
        assert_eq!(plan.rekey.as_ref().unwrap().moves.len(), 1);
        // The transit host's forwarding actions name the ifIndex in their target too.
        let forwarding: Vec<_> = block
            .actions
            .iter()
            .filter(|a| a.kind == crate::route_plan::RouteActionKind::Forwarding)
            .collect();
        assert!(forwarding.iter().any(|a| a.interface_index == 20), "{forwarding:?}");
        for action in forwarding {
            assert_eq!(
                action.target,
                format!("IPv4 forwarding on ifIndex {}", action.interface_index)
            );
        }
    }

    // Protects: the recorded plan relied on the derived /30 being on the NUC's old adapter (its
    // address action is already_present, with no apply command and an address guard). Moving to
    // an adapter that does not hold it would emit a plan that aborts at that guard, so the
    // endpoint is refused and the address named. Positive control: the same move onto an adapter
    // that holds the /30 re-keys. Detects: dropping the live-address check.
    #[test]
    fn a_moved_adapter_without_the_relied_on_address_is_refused() {
        let before = plan_from(HUB_CHAIN);
        let (_, moved_end) = nuc_ends(&before)
            .into_iter()
            .find(|(_, e)| e.interface_index == 19)
            .unwrap();
        let block = before.hosts.iter().find(|h| h.host == "dtm-super-nuc").unwrap();
        let relied = block
            .actions
            .iter()
            .find(|a| a.kind == crate::route_plan::RouteActionKind::EdgeAddress && a.interface_index == 19)
            .unwrap();
        assert!(relied.already_present && relied.apply.is_none(), "premise: {relied:?}");
        for prefix in [None, Some(24)] {
            let live = nuc_live(&before, prefix);
            let report = rekey_plan(&before, "dtm-super-nuc", &live, &names(), t0(), expires()).unwrap();
            assert!(report.plan.is_none(), "{prefix:?}");
            assert!(
                report.endpoints.iter().any(|e| e.outcome
                    == EndpointOutcome::AddressMissing {
                        address: moved_end.ipv4_address.clone()
                    }),
                "{prefix:?}: {:?}",
                report.endpoints
            );
        }
        let live = nuc_live(&before, Some(30));
        let report = rekey_plan(&before, "dtm-super-nuc", &live, &names(), t0(), expires()).unwrap();
        assert!(report.plan.is_some());
    }

    /// Guard and rollback texts that name `index`: each must carry that adapter's MAC and GUID only.
    fn assert_identity(
        block: &crate::route_plan::HostRoutePlan,
        index: u32,
        tuple: &AdapterTuple,
        other: &AdapterTuple,
    ) {
        let marker = format!("-InterfaceIndex {index} ");
        let texts: Vec<&str> = block
            .guard
            .iter()
            .map(String::as_str)
            .chain(block.actions.iter().filter_map(|a| a.rollback.as_deref()))
            .filter(|t| t.contains(&marker) && t.contains("MacAddress"))
            .collect();
        assert!(!texts.is_empty(), "no guard or rollback names ifIndex {index}");
        for text in texts {
            assert!(
                text.contains(&tuple.mac) && text.contains(&tuple.interface_guid),
                "ifIndex {index} lost its identity: {text}"
            );
            assert!(
                !text.contains(&other.mac) && !text.contains(&other.interface_guid),
                "ifIndex {index} kept another adapter's identity: {text}"
            );
        }
    }
    fn rekeyed_nuc(live_for: impl Fn(&[(String, PlannedEdgeEnd)]) -> Vec<LiveAdapter>) -> (RoutePlan, RekeyReport) {
        let before = plan_from(HUB_CHAIN);
        let live = live_for(&nuc_ends(&before));
        let report = rekey_plan(&before, "dtm-super-nuc", &live, &names(), t0(), expires()).unwrap();
        (before, report)
    }
    fn tuple(end: &PlannedEdgeEnd) -> AdapterTuple {
        tuple_of(end)
    }

    // Protects: two local adapters that exchange peers (ifIndex 19 now carries the identity that
    // 12 had, and the reverse). The guard and rollback checks must name each adapter's new
    // identity, not the one both collapse to when replacements run one after another. Detects:
    // sequential replace of the MAC and GUID. Positive control: assert_identity needs non-empty
    // guard texts per index.
    #[test]
    fn adapters_that_swap_identities_are_rekeyed_simultaneously() {
        let (_, report) = rekeyed_nuc(|ends| {
            let a = ends.iter().find(|(_, e)| e.interface_index == 19).unwrap();
            let b = ends.iter().find(|(_, e)| e.interface_index == 12).unwrap();
            vec![
                holding(
                    adapter(19, &b.1.interface_guid, &b.1.mac, "Ethernet 5", Some(&a.0)),
                    &a.1,
                    30,
                ),
                holding(
                    adapter(12, &a.1.interface_guid, &a.1.mac, "Ethernet 6", Some(&b.0)),
                    &b.1,
                    30,
                ),
            ]
        });
        let plan = report.plan.expect("both endpoints resolve");
        let before = plan_from(HUB_CHAIN);
        let ends = nuc_ends(&before);
        let a = tuple(&ends.iter().find(|(_, e)| e.interface_index == 19).unwrap().1);
        let b = tuple(&ends.iter().find(|(_, e)| e.interface_index == 12).unwrap().1);
        let block = plan.hosts.iter().find(|h| h.host == "dtm-super-nuc").unwrap();
        assert_identity(block, 19, &b, &a);
        assert_identity(block, 12, &a, &b);
    }

    // Protects: a chain (one adapter takes the identity the other had while the other takes a new
    // one). The first replacement must not be rewritten again by the second. Both directions run,
    // because which move is listed first depends on the edge order. Detects: sequential replace.
    #[test]
    fn adapters_that_chain_identities_are_rekeyed_simultaneously() {
        let new_guid = "a0000000-0000-4000-8000-0000000009c3";
        let new_mac = "02-00-00-09-00-C3";
        for (takes_other, takes_new) in [(19_u32, 12_u32), (12, 19)] {
            let (before, report) = rekeyed_nuc(|ends| {
                let first = ends.iter().find(|(_, e)| e.interface_index == takes_other).unwrap();
                let second = ends.iter().find(|(_, e)| e.interface_index == takes_new).unwrap();
                vec![
                    holding(
                        adapter(
                            takes_other,
                            &second.1.interface_guid,
                            &second.1.mac,
                            "Ethernet 5",
                            Some(&first.0),
                        ),
                        &first.1,
                        30,
                    ),
                    holding(
                        adapter(takes_new, new_guid, new_mac, "Ethernet 7", Some(&second.0)),
                        &second.1,
                        30,
                    ),
                ]
            });
            let plan = report.plan.expect("both endpoints resolve");
            let ends = nuc_ends(&before);
            let first = tuple(&ends.iter().find(|(_, e)| e.interface_index == takes_other).unwrap().1);
            let second = tuple(&ends.iter().find(|(_, e)| e.interface_index == takes_new).unwrap().1);
            let fresh = AdapterTuple {
                interface_index: takes_new,
                interface_guid: new_guid.into(),
                mac: new_mac.into(),
                interface_alias: "Ethernet 7".into(),
            };
            let block = plan.hosts.iter().find(|h| h.host == "dtm-super-nuc").unwrap();
            assert_identity(block, takes_other, &second, &first);
            assert_identity(block, takes_new, &fresh, &first);
            assert_identity(block, takes_new, &fresh, &second);
        }
    }

    // Protects: a plan recorded under a registry alias. The journal id is found by canonical
    // host name, so the re-keyed commands journal under a new plan id instead of the previous
    // plan's file. Detects: comparing the raw host name when looking the block up.
    #[test]
    fn a_plan_recorded_under_an_alias_gets_a_new_journal_id() {
        let mut names = names();
        names.insert("dtm-p1gen9", &["gen9-alias".to_string()]);
        let canonical = plan_from(HUB_CHAIN);
        let old = journal_ids(&canonical, "dtm-p1gen9", &names);
        assert!(!old.is_empty(), "premise: gen9's block journals its changes");
        let aliased = serde_json::to_string(&canonical)
            .unwrap()
            .replace("\"dtm-p1gen9\"", "\"gen9-alias\"");
        let before: RoutePlan = serde_json::from_str(&aliased).unwrap();
        let live = [adapter(40, GEN9_GUID, GEN9_MAC, "Ethernet 18", Some("dtm-super-nuc"))];
        let report = rekey_plan(&before, "dtm-p1gen9", &live, &names, t0(), expires()).unwrap();
        let plan = report.plan.expect("a re-keyed plan");
        let new = journal_ids(&plan, "dtm-p1gen9", &names);
        assert!(!new.is_empty());
        assert!(new.is_disjoint(&old), "re-keyed commands still use {old:?}: {new:?}");
    }

    // Protects: the live GUID and MAC come from a file and are spliced into single-quoted
    // PowerShell, so a malformed value is an error, never a command. Positive control: braces,
    // upper case and colons normalize to the plan's spelling and re-key.
    #[test]
    fn malformed_live_identities_are_rejected_before_any_command_is_built() {
        let before = plan_from(HUB_CHAIN);
        let good_guid = "a0000000-0000-4000-8000-000000000999";
        let good_mac = "02-00-00-09-00-99";
        for (guid, mac) in [
            ("a0000000-0000-4000-8000-000000000999'; Remove-Item C:\\x; '", good_mac),
            (good_guid, "02-00-00-09-00-99'; Remove-Item C:\\x; '"),
            ("", good_mac),
            (good_guid, ""),
            ("00000000-0000-0000-0000-000000000000", good_mac),
            (good_guid, "FF-FF-FF-FF-FF-FF"),
        ] {
            let live = [adapter(41, guid, mac, "Ethernet 22", Some("dtm-super-nuc"))];
            let error = rekey_plan(&before, "dtm-p1gen9", &live, &names(), t0(), expires()).unwrap_err();
            assert!(error.to_string().contains("ifIndex 41"), "{guid:?} {mac:?}: {error}");
        }
        let live = [adapter(
            41,
            "{A0000000-0000-4000-8000-000000000999}",
            "02:00:00:09:00:99",
            "Ethernet 22",
            Some("dtm-super-nuc"),
        )];
        let report = rekey_plan(&before, "dtm-p1gen9", &live, &names(), t0(), expires()).unwrap();
        assert_eq!(
            report.endpoints[0].outcome,
            EndpointOutcome::Rekeyed {
                to: AdapterTuple {
                    interface_index: 41,
                    interface_guid: good_guid.into(),
                    mac: good_mac.into(),
                    interface_alias: "Ethernet 22".into(),
                }
            }
        );
    }

    /// gen9's block of the recorded chain re-keyed onto a new adapter instance at ifIndex 41.
    fn gen9_scoped_plan() -> RoutePlan {
        let before = plan_from(HUB_CHAIN);
        let live = [adapter(
            41,
            "a0000000-0000-4000-8000-000000000999",
            "02-00-00-09-00-99",
            "Ethernet 22",
            Some("dtm-super-nuc"),
        )];
        let report = rekey_plan(&before, "dtm-p1gen9", &live, &names(), t0(), expires()).unwrap();
        report.plan.expect("a gen9-scoped plan")
    }

    /// The NUC's adapters as `plan` names them, each holding its /30; `shift` moves every ifIndex.
    fn nuc_live_from(plan: &RoutePlan, shift: u32) -> Vec<LiveAdapter> {
        nuc_ends(plan)
            .iter()
            .map(|(peer, end)| {
                let live = adapter(
                    end.interface_index + shift,
                    &end.interface_guid,
                    &end.mac,
                    &end.interface_alias,
                    Some(peer),
                );
                holding(live, end, 30)
            })
            .collect()
    }

    // Protects: a host-scoped plan only re-keys the host it was scoped to. Its edges still name
    // the peer's endpoint, but its hosts hold no block for the peer, so the peer's address guard
    // and actions are unknown. Detects: the 2026-12-15 review case, where gen9's scoped plan fed
    // to the NUC exited 0 as unchanged or returned a plan with no host block. Positive control:
    // the same scoped plan still re-keys again for gen9, and the full plan still re-keys the NUC.
    #[test]
    fn a_host_scoped_plan_is_refused_for_another_host() {
        let scoped = gen9_scoped_plan();
        assert_eq!(scoped.hosts.len(), 1, "premise: only gen9's block is carried");
        assert!(
            !nuc_ends(&scoped).is_empty(),
            "premise: the scoped edges still name the NUC"
        );
        for shift in [0, 100] {
            let error = rekey_plan(
                &scoped,
                "dtm-super-nuc",
                &nuc_live_from(&scoped, shift),
                &names(),
                t0(),
                expires(),
            )
            .expect_err("a gen9-scoped plan must not re-key the NUC");
            assert!(error.to_string().contains("dtm-p1gen9"), "shift {shift}: {error}");
        }
        let again = [adapter(
            42,
            "a0000000-0000-4000-8000-000000000999",
            "02-00-00-09-00-99",
            "Ethernet 22",
            Some("dtm-super-nuc"),
        )];
        let report = rekey_plan(&scoped, "dtm-p1gen9", &again, &names(), t0(), expires()).unwrap();
        assert!(report.plan.is_some(), "a scoped plan re-keys again for its own host");
        let full = plan_from(HUB_CHAIN);
        let report = rekey_plan(
            &full,
            "dtm-super-nuc",
            &nuc_live(&full, Some(30)),
            &names(),
            t0(),
            expires(),
        )
        .unwrap();
        assert_eq!(report.plan.expect("the full plan re-keys the NUC").hosts.len(), 1);
    }

    // Protects: a recorded plan that the address-plane check refused is never re-keyed into a usable one. Detects:
    // route-rekey exiting 0 with a fresh plan derived from a plan that overlaps Tailscale, Docker or a live route.
    // Positive control: the same plan without the refusal re-keys.
    #[test]
    fn a_plan_refused_by_the_address_plane_check_is_not_rekeyed() {
        let mut plan = plan_from(HUB_CHAIN);
        let live = nuc_live(&plan, Some(30));
        assert!(
            rekey_plan(&plan, "dtm-super-nuc", &live, &names(), t0(), expires())
                .unwrap()
                .plan
                .is_some(),
            "premise: the unrefused plan re-keys"
        );
        plan.address_plane.refused = true;
        let error = rekey_plan(&plan, "dtm-super-nuc", &live, &names(), t0(), expires())
            .expect_err("a refused plan must not be re-keyed");
        assert!(error.to_string().contains("address-plane"), "{error}");
    }

    // Protects: a plan whose edges name this host but that carries no block for it is refused,
    // because the block holds the address guard and the actions a re-key rewrites. Detects: the
    // fail-open lookup that skipped the /30 check and emitted a plan with no host block.
    // Positive control: the same plan with the block present re-keys.
    #[test]
    fn a_plan_without_this_hosts_block_is_refused() {
        let full = plan_from(HUB_CHAIN);
        let mut stripped = full.clone();
        stripped.hosts.retain(|h| h.host != "dtm-super-nuc");
        for shift in [0, 100] {
            let error = rekey_plan(
                &stripped,
                "dtm-super-nuc",
                &nuc_live_from(&full, shift),
                &names(),
                t0(),
                expires(),
            )
            .expect_err("no block for the NUC");
            assert!(error.to_string().contains("dtm-super-nuc"), "shift {shift}: {error}");
        }
        let report = rekey_plan(
            &full,
            "dtm-super-nuc",
            &nuc_live_from(&full, 100),
            &names(),
            t0(),
            expires(),
        )
        .unwrap();
        assert!(report.plan.is_some());
    }

    // Protects: a re-keyed plan never journals under the recorded plan's id. The id used to hash
    // only the run time and the edge ids, and an index-only move keeps every edge id, so a host on
    // every edge (the NUC) re-keyed at the recorded instant got the old id back and would have
    // shared its journal. `comparable` masks ids, so the differential tests could not see this.
    // Positive control: the recorded plan's own block does journal under an id.
    #[test]
    fn a_rekey_at_the_recorded_instant_still_gets_a_new_journal_id() {
        let before = plan_from(HUB_CHAIN);
        let old = journal_ids(&before, "dtm-super-nuc", &names());
        assert!(!old.is_empty(), "premise: the NUC's block journals its changes");
        assert_eq!(
            before.evaluated_at_utc,
            t0(),
            "premise: re-keyed at the recorded instant"
        );
        let report = rekey_plan(
            &before,
            "dtm-super-nuc",
            &nuc_live(&before, Some(30)),
            &names(),
            t0(),
            expires(),
        )
        .unwrap();
        let plan = report.plan.expect("a re-keyed plan");
        assert_eq!(
            plan.edges.len(),
            before.edges.len(),
            "premise: the NUC is on every edge"
        );
        let new = journal_ids(&plan, "dtm-super-nuc", &names());
        assert!(!new.is_empty());
        assert!(new.is_disjoint(&old), "re-keyed commands still use {old:?}: {new:?}");
    }

    // Protects: a register report re-keys only the host that wrote it, compared by canonical
    // name. Detects: accepting another host's report or an empty computer name. Positive control:
    // the host's own report, in another case or under a registry alias, is accepted.
    #[test]
    fn a_report_from_another_host_is_refused() {
        let mut names = names();
        names.insert("dtm-p1gen9", &["gen9-alias".to_string()]);
        for own in ["dtm-p1gen9", "DTM-P1GEN9", "gen9-alias"] {
            ensure_report_host(own, "dtm-p1gen9", &names).unwrap();
        }
        for other in ["dtm-p1gen7", "", "  "] {
            let error = ensure_report_host(other, "dtm-p1gen9", &names).unwrap_err();
            assert!(error.to_string().contains("dtm-p1gen9"), "{other:?}: {error}");
        }
    }

    #[test]
    fn live_adapters_from_report_rejects_eui64_fallback_peers() {
        let make_report = |discovery_source: &str| crate::configure::ThunderboltRegistrationReport {
            computer_name: "dtm-p1gen9".to_string(),
            os_family: "windows".to_string(),
            architecture: "x86_64".to_string(),
            apply_mode: false,
            overall_success: true,
            failed_action_count: 0,
            rolled_back: false,
            rollback_actions: Vec::new(),
            local_identity: crate::identity::ThunderboltPeerIdentity {
                computer_name: "dtm-p1gen9".to_string(),
                input_name: "dtm-p1gen9".to_string(),
                os_family: "windows".to_string(),
                is_known_fleet_peer: true,
                node_token_hextets: "0001".to_string(),
                deterministic_link_local: "fe80::1".to_string(),
                deterministic_ula: "fd00:db8:1::1".to_string(),
                short_link_local: None,
                short_ula: None,
                primary_link_local: "fe80::1".to_string(),
                primary_ula: "fd00:db8:1::1".to_string(),
                all_link_local_addresses: Vec::new(),
                all_ula_addresses: Vec::new(),
                tb_host_alias: "dtm-p1gen9-tb".to_string(),
                ssh_port: 22,
                ssh_user: "david".to_string(),
                win_rm_port: 5985,
                lan_addresses: Vec::new(),
                default_shares: Vec::new(),
                peer_computer_name: None,
                pairwise_ipv4: None,
                registry_path: None,
                pairwise_ipv4_pool: "192.0.2.0/24".to_string(),
            },
            adapters: vec![crate::platform::ThunderboltAdapterState {
                interface_index: 22,
                interface_alias: "Ethernet 5".to_string(),
                interface_description: "USB4".to_string(),
                adapter_guid: GEN9_GUID.to_string(),
                mac_address: GEN9_MAC.to_string(),
                operational_status: "Up".to_string(),
                speed_known: true,
                transmit_link_speed_bps: 20_000_000_000,
                receive_link_speed_bps: 20_000_000_000,
                link_speed_gbps: 20.0,
                ipv4_mtu_bytes: 62000,
                ipv6_mtu_bytes: 62000,
                metric_known: true,
                ipv4_metric: 5,
                ipv6_metric: 5,
                xdomain_peer_device_name: None,
                xdomain_peer_unique_id: None,
                external_owner: None,
                pnp_instance_id: None,
                parent_hub_chain: Vec::new(),
                topology_path_class: None,
                addresses: Vec::new(),
                neighbors: Vec::new(),
            }],
            discovered_peers: vec![crate::handshake::DiscoveredThunderboltPeer {
                local_computer: "dtm-p1gen9".to_string(),
                peer_name: Some("dtm-p1gen7".to_string()),
                is_known_fleet_peer: true,
                interface_index: 22,
                interface_alias: "Ethernet 5".to_string(),
                interface_description: "USB4".to_string(),
                link_speed_gbps: 20.0,
                candidate_address: "fe80::200:5eff:fe00:5307%22".to_string(),
                address_family: "IPv6".to_string(),
                scope_type: "IPv6LinkLocal".to_string(),
                discovery_source: discovery_source.to_string(),
                neighbor_state: "Reachable".to_string(),
                link_layer_address: None,
                ssh_open: true,
                ssh_banner: Some("SSH-2.0-OpenSSH".to_string()),
                win_rm_open: false,
                ntlm_computer_name: None,
                ntlm_dns_name: None,
                verified_handshake: true,
                handshake_method: "SSH-HostKey-Pin".to_string(),
                probe_latency_us: 1000,
                ssh_probe_latency_us: None,
                winrm_probe_latency_us: None,
                preferred_transport_address: "fe80::200:5eff:fe00:5307%22".to_string(),
                expected_peer_ula: None,
                expected_peer_link_local: None,
                pairwise_ipv4: None,
            }],
            actions: Vec::new(),
            address_plane: crate::address_plane::AddressPlaneReport::default(),
        };

        let eui_adapters = live_adapters_from_report(&make_report("NeighborEui64LLA"));
        assert_eq!(eui_adapters.len(), 1);
        assert!(eui_adapters[0].verified_peer.is_none());

        let ok_adapters = live_adapters_from_report(&make_report("NeighborTable"));
        assert_eq!(ok_adapters.len(), 1);
        assert_eq!(ok_adapters[0].verified_peer.as_deref(), Some("dtm-p1gen7"));
    }

    #[test]
    fn schema_constants_are_stable() {
        assert_eq!(REKEY_SCHEMA, "pcai.usb4-route-rekey/v1");
    }
}
