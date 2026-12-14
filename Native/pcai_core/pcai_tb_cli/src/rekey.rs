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

use crate::route_plan::{RoutePlan, ROUTE_PLAN_SCHEMA};
use anyhow::{ensure, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const REKEY_SCHEMA: &str = "pcai.usb4-route-rekey/v1";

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

fn live_tuple(live: &LiveAdapter) -> AdapterTuple {
    AdapterTuple {
        interface_index: live.interface_index,
        interface_guid: live
            .interface_guid
            .trim_matches(|c| c == '{' || c == '}')
            .to_ascii_lowercase(),
        mac: live.mac.replace(':', "-").to_ascii_uppercase(),
        interface_alias: live.interface_alias.clone(),
    }
}

/// Classifies this host's endpoints of `previous` against the live adapters and, when every
/// endpoint is unchanged or re-keyable, returns a host-scoped plan valid from `now` to
/// `expires_at`. Only this host's block is carried: the other hosts' blocks were not observed
/// again, so they are not re-issued.
///
/// # Errors
///
/// Fails when the previous plan has an unsupported schema or an endpoint's adapter tuple would
/// collide with another local endpoint after the move.
pub fn rekey_plan(
    previous: &RoutePlan,
    host: &str,
    live: &[LiveAdapter],
    names: &PeerNames,
    now: DateTime<Utc>,
    expires_at: DateTime<Utc>,
) -> Result<RekeyReport> {
    ensure!(previous.schema == ROUTE_PLAN_SCHEMA, "Unsupported route plan schema");
    ensure!(expires_at > now, "The re-keyed plan must expire after it is evaluated");
    let host = names.canonical(host);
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
            let to = live_tuple(candidates[0]);
            moves.push(RekeyMove {
                peer: peer.clone(),
                from: planned.clone(),
                to: to.clone(),
            });
            EndpointOutcome::Rekeyed { to }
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
    report.plan = Some(apply_moves(previous, &host, &moves, names, now, expires_at));
    Ok(report)
}

fn journal_id(plan: &RoutePlan, host: &str) -> Option<String> {
    let block = plan.hosts.iter().find(|h| h.host == host)?;
    block
        .actions
        .iter()
        .flat_map(|a| [a.apply.as_deref(), a.rollback.as_deref()])
        .flatten()
        .find_map(|line| {
            let end = line.find(".journal")?;
            let id = line.get(end.checked_sub(16)?..end)?;
            id.bytes().all(|b| b.is_ascii_hexdigit()).then(|| id.to_string())
        })
}

fn apply_moves(
    previous: &RoutePlan,
    host: &str,
    moves: &[RekeyMove],
    names: &PeerNames,
    now: DateTime<Utc>,
    expires_at: DateTime<Utc>,
) -> RoutePlan {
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
    let old_id = journal_id(previous, host);
    let new_id = {
        let mut hasher = Sha256::new();
        hasher.update(now.to_rfc3339().as_bytes());
        for edge in &plan.edges {
            hasher.update(edge.edge_id.as_bytes());
        }
        hex::encode(hasher.finalize())[..16].to_string()
    };
    let old_clock = crate::route_plan::apply_clock_guard(previous.evaluated_at_utc, previous.expires_at_utc);
    let new_clock = crate::route_plan::apply_clock_guard(now, expires_at);
    let rewrite = |text: &str| -> String {
        let mut text = text.to_string();
        for m in moves {
            text = text
                .replace(&m.from.mac, &m.to.mac)
                .replace(&m.from.interface_guid, &m.to.interface_guid);
        }
        text = text.replace(&old_clock, &new_clock);
        if let Some(old_id) = &old_id {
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
    plan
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
                .filter(|p| p.interface_index == adapter.interface_index && p.verified_handshake)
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
            }
        })
        .collect()
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::fabric_plan::FabricObservation;
    use crate::route_plan::{build_route_plan, RoutePolicy, ROUTE_POLICY_SCHEMA};
    use std::collections::BTreeSet;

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
    fn plan_from(text: &str) -> RoutePlan {
        let observation: FabricObservation = serde_json::from_str(text).unwrap();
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
        }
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
        let nuc: Vec<_> = before
            .edges
            .iter()
            .flat_map(|e| e.endpoints.iter().map(move |p| (e, p)))
            .filter(|(_, p)| p.host == "dtm-super-nuc")
            .collect();
        assert_eq!(nuc.len(), 2);
        let live: Vec<LiveAdapter> = nuc
            .iter()
            .map(|(edge, end)| {
                let peer = edge
                    .endpoints
                    .iter()
                    .find(|p| p.host != "dtm-super-nuc")
                    .unwrap()
                    .host
                    .clone();
                let index = if end.interface_index == 19 {
                    20
                } else {
                    end.interface_index
                };
                adapter(index, &end.interface_guid, &end.mac, &end.interface_alias, Some(&peer))
            })
            .collect();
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
    }
    #[test]
    fn schema_constants_are_stable() {
        assert_eq!(REKEY_SCHEMA, "pcai.usb4-route-rekey/v1");
    }
}
