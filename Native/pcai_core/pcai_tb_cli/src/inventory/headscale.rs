//! Cross-check of the inventory's tailnet routes against headscale-ops `inventory/nodes.yml`.
//!
//! `nodes.yml` is the tailnet's source of truth for node names (`tailnet_name`), so the fleet inventory
//! must not retype them by hand. `pcai-tb inventory validate --headscale-nodes <nodes.yml>` reports
//! every tailnet name the inventory uses that the tailnet does not know, every tailnet node no
//! inventory host accounts for, and every host named like a node that has no tailnet route.
//!
//! The reader is deliberately tiny: it understands only the `- name:` / `tailnet_name:` / `role:` /
//! `os:` lines of that file and skips everything else (comments, `advertised_routes` lists). It adds no
//! YAML dependency to this crate. If `nodes.yml` ever stops being line oriented, replace it with a real
//! YAML parser rather than extending this one.

use super::{Inventory, Issue, IssueCode, RouteKind};
use std::collections::BTreeSet;
use std::net::IpAddr;

/// One node of `nodes.yml`, reduced to the fields the cross-check uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Node {
    /// `name`: the node's own name.
    pub name: String,
    /// `tailnet_name`: its MagicDNS name.
    pub tailnet_name: String,
}

/// Reads the nodes of a headscale-ops `nodes.yml`.
///
/// # Errors
/// Fails when the file has no `nodes:` list, no nodes, or a node without a `tailnet_name`.
///
/// ```
/// use pcai_tb::inventory::headscale::parse_nodes;
/// let text = "nodes:\n  - name: a\n    role: operator\n    tailnet_name: a.tailnet.example.invalid\n";
/// let nodes = parse_nodes(text).unwrap();
/// assert_eq!(nodes[0].tailnet_name, "a.tailnet.example.invalid");
/// assert!(parse_nodes("nodes:\n  - name: b\n").is_err());
/// ```
pub fn parse_nodes(text: &str) -> Result<Vec<Node>, String> {
    let mut in_nodes = false;
    let mut nodes = Vec::new();
    let mut current: Option<(String, Option<String>)> = None;
    let finish = |current: &mut Option<(String, Option<String>)>, nodes: &mut Vec<Node>| -> Result<(), String> {
        if let Some((name, tailnet)) = current.take() {
            let tailnet_name = tailnet.ok_or_else(|| format!("node '{name}' has no tailnet_name"))?;
            nodes.push(Node { name, tailnet_name });
        }
        Ok(())
    };
    for raw in text.lines() {
        let line = raw.trim_end();
        let trimmed = line.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !line.starts_with(' ') && !line.starts_with('\t') {
            in_nodes = trimmed == "nodes:";
            continue;
        }
        if !in_nodes {
            continue;
        }
        let value = |key: &str| {
            trimmed
                .strip_prefix(key)
                .map(|v| v.trim().trim_matches(|c| c == '"' || c == '\'').to_string())
        };
        if let Some(name) = value("- name:") {
            finish(&mut current, &mut nodes)?;
            current = Some((name, None));
        } else if let (Some(tailnet), Some(cur)) = (value("tailnet_name:"), current.as_mut()) {
            cur.1 = Some(tailnet);
        }
    }
    finish(&mut current, &mut nodes)?;
    if nodes.is_empty() {
        return Err("no nodes found under a top-level `nodes:` key".into());
    }
    Ok(nodes)
}

/// Compares the inventory's tailnet routes with the nodes.
#[must_use]
pub fn cross_check(inv: &Inventory, nodes: &[Node]) -> Vec<Issue> {
    let mut issues = Vec::new();
    let known: BTreeSet<String> = nodes.iter().map(|n| n.tailnet_name.to_ascii_lowercase()).collect();
    let mut used = BTreeSet::new();
    for host in &inv.hosts {
        for route in host.routes.iter().filter(|r| r.kind == RouteKind::Tailnet) {
            let Some(address) = route.address.as_deref() else {
                continue;
            };
            if address.parse::<IpAddr>().is_ok() {
                continue; // an address cannot be matched to a MagicDNS name
            }
            let lower = address.to_ascii_lowercase();
            if !known.contains(&lower) {
                issues.push(Issue::new(
                    IssueCode::TailnetNameUnknown,
                    Some(&host.name),
                    format!("tailnet name '{address}' is not a tailnet_name in nodes.yml"),
                ));
            }
            used.insert(lower);
        }
    }
    for node in nodes {
        let by_name = inv.find_host(&node.name);
        let by_address = used.contains(&node.tailnet_name.to_ascii_lowercase());
        match by_name {
            None if !by_address => issues.push(Issue::new(
                IssueCode::TailnetNodeUnmatched,
                None,
                format!(
                    "headscale node '{}' matches no inventory host or tailnet route",
                    node.name
                ),
            )),
            Some(host) if !host.routes.iter().any(|r| r.kind == RouteKind::Tailnet) => issues.push(Issue::new(
                IssueCode::TailnetRouteMissing,
                Some(&host.name),
                format!(
                    "headscale has a node '{}' for this host but it has no tailnet route",
                    node.name
                ),
            )),
            _ => {}
        }
    }
    issues
}
