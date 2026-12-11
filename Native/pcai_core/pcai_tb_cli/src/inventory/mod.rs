//! Fleet host inventory, schema `pcai.fleet-inventory/1`.
//!
//! One file per operator describes every fleet host: its names, its host-key identity, an ordered
//! list of routes (USB4, LAN, 10 GbE LAN, IoT VLAN, tailnet, jump host, Cloudflare tunnel) with the
//! locations where each applies and an optional probe name that gates it, per-service ports and
//! Wake-on-LAN MACs. A global policy fixes the default route order, the per-probe time budget and
//! how home is told from away (the MAC of the on-link default gateway).
//!
//! This module holds the data model, the loader and the validator. It never touches the network and
//! `pcai-tb connect` does not read it yet; later changes feed `resolve`/`connect`, the ssh config
//! generator and the launchers from the same file. The design and every rule are in
//! [`docs/networking/fleet-inventory.md`](../../../../docs/networking/fleet-inventory.md).
//!
//! The repository carries only the JSON Schema ([`Config/fleet-inventory.schema.json`]) and a fully
//! synthetic example. Real addresses, MACs and fingerprints live in `~/.machine/fleet-inventory.json`
//! and are never committed.
//!
//! [`Config/fleet-inventory.schema.json`]: ../../../../Config/fleet-inventory.schema.json

pub mod cli;
pub mod import;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;
use std::path::{Path, PathBuf};

/// The schema identifier every inventory file must carry.
pub const SCHEMA_ID: &str = "pcai.fleet-inventory/1";

/// Largest inventory file the loader reads.
pub const MAX_INVENTORY_BYTES: u64 = 1024 * 1024;

/// Where the real (private, never committed) inventory lives by default: `~/.machine/fleet-inventory.json`.
#[must_use]
pub fn default_inventory_path() -> Option<PathBuf> {
    crate::known_hosts::home_dir().map(|home| home.join(".machine").join("fleet-inventory.json"))
}

/// The kind of path a route describes. The kind decides how a later resolver dials it and where it
/// sits in the default order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
pub enum RouteKind {
    /// Point-to-point USB4/Thunderbolt link. The address is derived from the Thunderbolt registry, so it may be omitted.
    #[serde(rename = "usb4")]
    Usb4,
    /// Ordinary wired or Wi-Fi LAN.
    #[serde(rename = "lan")]
    Lan,
    /// The 10 GbE LAN segment, preferred over the ordinary LAN when it answers.
    #[serde(rename = "lan10g")]
    Lan10g,
    /// The IoT VLAN.
    #[serde(rename = "iot")]
    Iot,
    /// Tailnet (Tailscale/headscale). A fallback only, unless a route carries `tailnetFirstReason`.
    #[serde(rename = "tailnet")]
    Tailnet,
    /// Reach the host through another inventory host. `address` names that host.
    #[serde(rename = "jump")]
    Jump,
    /// A Cloudflare tunnel hostname.
    #[serde(rename = "cloudflare-tunnel")]
    CloudflareTunnel,
}

impl RouteKind {
    /// True for the three on-premises LAN kinds, which must rank ahead of the tailnet.
    #[must_use]
    pub fn is_lan_family(self) -> bool {
        matches!(self, Self::Lan | Self::Lan10g | Self::Iot)
    }

    /// The schema spelling of the kind.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Usb4 => "usb4",
            Self::Lan => "lan",
            Self::Lan10g => "lan10g",
            Self::Iot => "iot",
            Self::Tailnet => "tailnet",
            Self::Jump => "jump",
            Self::CloudflareTunnel => "cloudflare-tunnel",
        }
    }

    /// Parses the schema spelling.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "usb4" => Some(Self::Usb4),
            "lan" => Some(Self::Lan),
            "lan10g" => Some(Self::Lan10g),
            "iot" => Some(Self::Iot),
            "tailnet" => Some(Self::Tailnet),
            "jump" => Some(Self::Jump),
            "cloudflare-tunnel" => Some(Self::CloudflareTunnel),
            _ => None,
        }
    }
}

/// Where a route applies. Home and away are told apart by the policy's gateway MACs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Location {
    /// On a known home network.
    Home,
    /// Anywhere else.
    Away,
    /// Both. May not be combined with `home` or `away` in one list.
    Any,
}

/// Operating-system family of a host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum OsFamily {
    Windows,
    Linux,
    /// Appliances such as a router or NAS.
    Other,
}

/// How location is detected. `/1` knows one method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum LocationMethod {
    /// Home when the MAC of the on-link default gateway equals one of `gateways[].mac`; away otherwise.
    /// The subnet alone never proves home, because a hotel LAN can reuse the same range.
    GatewayMac,
}

/// A gateway whose MAC proves the host is on a home network.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Gateway {
    /// Short label, unique in the file.
    pub name: String,
    /// Gateway IP address.
    pub address: String,
    /// Gateway MAC, six hex octets separated by `:` or `-`.
    pub mac: String,
    /// TCP ports used to confirm the gateway answers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub probe_ports: Vec<u16>,
    /// Free-form notes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

/// Home/away detection settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct LocationDetection {
    /// Detection method.
    pub method: LocationMethod,
    /// Gateways that mean home. Required as soon as any route is limited to `home` or `away`.
    #[serde(default)]
    pub gateways: Vec<Gateway>,
}

/// Default order of route kinds per location, first dialled first (owner ruling 2026-12-10).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct RouteOrder {
    /// At home: `usb4`, the same-segment LAN (`lan10g` before `lan`), the routed LAN (`iot`), `jump`,
    /// and the tailnet last, a fallback only.
    pub home: Vec<RouteKind>,
    /// Away: `usb4` if cabled, then the direct tailnet first, then `jump` and `cloudflare-tunnel`.
    /// Bare LAN names are not tried away from home, so no LAN kind may appear here.
    pub away: Vec<RouteKind>,
}

/// File-wide policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Policy {
    /// Default route order per location. Used to give routes their priorities (the importer does);
    /// each route's own `priority` is what resolution follows.
    pub route_order_default: RouteOrder,
    /// Time budget for one reachability probe, in milliseconds (50 to 10000).
    pub probe_budget_ms: u32,
    /// How home is told from away.
    pub location: LocationDetection,
}

/// SSH host-key and certificate identity of a host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Identity {
    /// The `HostKeyAlias` that pins this host's key in `known_hosts`, unique across hosts.
    pub host_key_alias: String,
    /// Expected SSH host-key fingerprints as `SHA256:<43 base64 characters>`. Optional: the pin
    /// itself lives in `known_hosts`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub host_key_fingerprints: Vec<String>,
    /// Thumbprint of the host's RDP certificate (40 or 64 hex digits).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rdp_cert_thumbprint: Option<String>,
    /// Node id (hex) that derives this host's deterministic USB4 addresses in the Thunderbolt registry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usb4_node_id: Option<String>,
}

fn default_locations() -> Vec<Location> {
    vec![Location::Any]
}

/// One way to reach a host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Route {
    /// Kind of path.
    pub kind: RouteKind,
    /// DNS name or IP literal. For `jump`, the name of the host to go through. May be omitted for `usb4` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub address: Option<String>,
    /// Name or address whose reachability gates this route, when that differs from `address`.
    /// Example: a host's LAN address on another subnet is used only while its own LAN name answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe: Option<String>,
    /// Lower is tried first. Unique among a host's routes whose locations overlap.
    pub priority: u32,
    /// Where the route applies. Defaults to `any`.
    #[serde(default = "default_locations")]
    pub locations: Vec<Location>,
    /// Explicit override that lets a tailnet route outrank a LAN-family route. Present and non-blank,
    /// or the tailnet may not rank ahead of the LAN.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tailnet_first_reason: Option<String>,
    /// Free-form notes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

/// Ports of one service.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Service {
    /// TCP ports, primary first. Never empty, never 0.
    pub ports: Vec<u16>,
    /// When set, the service is reachable only over these route kinds (the agent-bus hub is tailnet-only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub via: Vec<RouteKind>,
    /// Free-form notes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

/// Per-service ports. A fixed set of services keeps the JSON field order stable.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Services {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssh: Option<Service>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smb: Option<Service>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rdp: Option<Service>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub winrm: Option<Service>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agentbus: Option<Service>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iperf: Option<Service>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub https: Option<Service>,
}

impl Services {
    /// The services that are set, in schema order, as `(name, service)`.
    #[must_use]
    pub fn entries(&self) -> Vec<(&'static str, &Service)> {
        [
            ("ssh", &self.ssh),
            ("smb", &self.smb),
            ("rdp", &self.rdp),
            ("winrm", &self.winrm),
            ("agentbus", &self.agentbus),
            ("iperf", &self.iperf),
            ("https", &self.https),
        ]
        .into_iter()
        .filter_map(|(name, svc)| svc.as_ref().map(|s| (name, s)))
        .collect()
    }
}

/// One fleet host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Host {
    /// Canonical host name, unique (with the aliases) across the file, case-insensitively.
    pub name: String,
    /// Other names the host answers to.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    /// Operating-system family.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub os: Option<OsFamily>,
    /// Default login user.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    /// Host-key and certificate identity.
    pub identity: Identity,
    /// Routes, resolved in ascending `priority` for the current location.
    pub routes: Vec<Route>,
    /// Service ports.
    #[serde(default)]
    pub services: Services,
    /// MACs to send a Wake-on-LAN magic packet to.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wake_on_lan: Vec<String>,
    /// Free-form notes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

/// The whole inventory file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Inventory {
    /// Editor hint; the path or URL of the JSON Schema.
    #[serde(rename = "$schema", default, skip_serializing_if = "Option::is_none")]
    pub json_schema: Option<String>,
    /// Must be `pcai.fleet-inventory/1`.
    pub schema: String,
    /// File-wide policy.
    pub policy: Policy,
    /// The hosts.
    pub hosts: Vec<Host>,
}

/// What a validation issue is about. The kebab-case spelling is part of the JSON contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum IssueCode {
    /// The file could not be read.
    ReadFailed,
    /// The file is not valid JSON for the schema (unknown route kind, unknown field, wrong type, ...).
    Parse,
    /// The `schema` field is not [`SCHEMA_ID`].
    SchemaMismatch,
    /// The file lists no hosts.
    NoHosts,
    /// A host has no routes.
    NoRoutes,
    /// A host name or alias is used twice.
    DuplicateHost,
    /// Two hosts share a `hostKeyAlias`.
    DuplicateHostKeyAlias,
    /// A MAC is used by two hosts or gateways.
    DuplicateMac,
    /// The same route address (other than a jump host name) is listed for two hosts.
    DuplicateAddress,
    /// A host name, alias or address is not a valid DNS name or IP address.
    InvalidName,
    /// A host (or an address naming one) is retired and may not appear in a fleet inventory.
    RetiredHost,
    /// A route that needs an address has none.
    RouteAddressRequired,
    /// Two overlapping routes of one host share a priority.
    DuplicatePriority,
    /// A tailnet route outranks a LAN-family route without an explicit override.
    TailnetBeforeLan,
    /// `tailnetFirstReason` on a route that is not tailnet.
    TailnetOverrideMisplaced,
    /// A jump or tunnel route outranks the tailnet in a location where the direct tailnet should come first (away).
    RelayBeforeTailnet,
    /// A `locations` list is empty or mixes `any` with `home`/`away`.
    InvalidLocations,
    /// A route is limited to home or away but the policy has no gateways to tell them apart.
    LocationUndetectable,
    /// A jump route names an unknown host.
    JumpTargetUnknown,
    /// A jump route names its own host.
    JumpSelf,
    /// Jump routes form a cycle.
    JumpCycle,
    /// A port is 0, or a service has no ports.
    InvalidPort,
    /// A MAC is not six hex octets.
    InvalidMac,
    /// A fingerprint is not `SHA256:` plus 43 base64 characters.
    InvalidFingerprint,
    /// A certificate thumbprint or node id is malformed.
    InvalidIdentity,
    /// The policy is inconsistent (route order, probe budget, gateways).
    InvalidPolicy,
}

/// One validation finding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Issue {
    /// What kind of finding.
    pub code: IssueCode,
    /// The host the finding is about, when it is about one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    /// Human-readable detail.
    pub message: String,
}

impl Issue {
    /// The kebab-case spelling of [`Issue::code`], as it appears in JSON output.
    #[must_use]
    pub fn code_name(&self) -> String {
        serde_json::to_value(self.code)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_default()
    }

    fn new(code: IssueCode, host: Option<&str>, message: impl Into<String>) -> Self {
        Self {
            code,
            host: host.map(str::to_string),
            message: message.into(),
        }
    }
}

const RETIRED_EXACT: &[&str] = &["asuspro13", "vigil1", "vigil2", "millylaptop1", "milly"];
const RETIRED_PREFIX: &[&str] = &["spark-"];

/// True when `raw` names a retired fleet host: its first DNS label equals a retired name, or starts
/// with `<retired>-` (so `milly-tb` and `asuspro13-ts` count) or with `spark-`.
///
/// ```
/// use pcai_tb::inventory::is_retired_name;
/// assert!(is_retired_name("Spark-0060.lan.example.invalid"));
/// assert!(is_retired_name("vigil1-tb"));
/// assert!(!is_retired_name("sentinel-spark"));
/// ```
#[must_use]
pub fn is_retired_name(raw: &str) -> bool {
    let lower = raw.trim().to_ascii_lowercase();
    let label = lower.split('.').next().unwrap_or("");
    RETIRED_EXACT
        .iter()
        .any(|r| label == *r || label.strip_prefix(r).is_some_and(|rest| rest.starts_with('-')))
        || RETIRED_PREFIX.iter().any(|p| label.starts_with(p))
}

/// True for a syntactically valid DNS name: dot-separated labels of letters, digits, `-` and `_`,
/// none empty and none starting or ending with `-`, at most 253 bytes, and a last label that is not
/// all digits (which also rejects a mistyped IPv4 literal such as `192.0.2.300`).
#[must_use]
pub fn is_valid_dns_name(raw: &str) -> bool {
    let name = raw.strip_suffix('.').unwrap_or(raw);
    if name.is_empty() || name.len() > 253 {
        return false;
    }
    let labels: Vec<&str> = name.split('.').collect();
    let label_ok = |l: &&str| {
        !l.is_empty()
            && l.len() <= 63
            && !l.starts_with('-')
            && !l.ends_with('-')
            && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    };
    labels.iter().all(label_ok) && !labels.last().is_some_and(|l| l.bytes().all(|b| b.is_ascii_digit()))
}

/// True for an IP literal or a valid DNS name.
#[must_use]
pub fn is_valid_address(raw: &str) -> bool {
    raw.parse::<IpAddr>().is_ok() || is_valid_dns_name(raw)
}

/// Normalises a MAC written as six hex octets separated by `:` or `-` to upper-case colon form.
///
/// ```
/// use pcai_tb::inventory::normalize_mac;
/// assert_eq!(normalize_mac("00-00-5e-00-53-01").as_deref(), Some("00:00:5E:00:53:01"));
/// assert_eq!(normalize_mac("00:00:5E:00:53"), None);
/// assert_eq!(normalize_mac("00:00-5E:00:53:01"), None);
/// ```
#[must_use]
pub fn normalize_mac(raw: &str) -> Option<String> {
    let sep = if raw.contains(':') { ':' } else { '-' };
    let parts: Vec<&str> = raw.trim().split(sep).collect();
    if parts.len() != 6
        || !parts
            .iter()
            .all(|p| p.len() == 2 && p.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return None;
    }
    Some(parts.join(":").to_ascii_uppercase())
}

fn is_valid_fingerprint(raw: &str) -> bool {
    raw.strip_prefix("SHA256:")
        .is_some_and(|b| b.len() == 43 && b.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'+' || c == b'/'))
}

fn is_hex(raw: &str) -> bool {
    !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_hexdigit())
}

fn applies_at(locations: &[Location], at: Location) -> bool {
    locations.contains(&Location::Any) || locations.contains(&at)
}

fn locations_overlap(a: &[Location], b: &[Location]) -> bool {
    a.contains(&Location::Any) || b.contains(&Location::Any) || a.iter().any(|l| b.contains(l))
}

fn blank(s: Option<&str>) -> bool {
    s.is_none_or(|v| v.trim().is_empty())
}

impl Inventory {
    /// Finds a host by canonical name or alias, case-insensitively.
    #[must_use]
    pub fn find_host(&self, name: &str) -> Option<&Host> {
        let wanted = name.trim().to_ascii_lowercase();
        self.hosts
            .iter()
            .find(|h| h.name.eq_ignore_ascii_case(&wanted) || h.aliases.iter().any(|a| a.eq_ignore_ascii_case(&wanted)))
    }

    /// Checks every rule and returns all findings, not only the first. An empty list means valid.
    ///
    /// ```
    /// use pcai_tb::inventory::{parse_inventory, Inventory};
    /// let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../Config/fleet-inventory.example.json")).unwrap();
    /// let inv: Inventory = parse_inventory(text.as_bytes()).unwrap();
    /// assert!(inv.validate().is_empty());
    /// ```
    #[must_use]
    pub fn validate(&self) -> Vec<Issue> {
        let mut issues = Vec::new();
        if self.schema != SCHEMA_ID {
            issues.push(Issue::new(
                IssueCode::SchemaMismatch,
                None,
                format!("schema is '{}', expected '{SCHEMA_ID}'", self.schema),
            ));
        }
        self.validate_policy(&mut issues);
        if self.hosts.is_empty() {
            issues.push(Issue::new(IssueCode::NoHosts, None, "the inventory lists no hosts"));
        }
        self.validate_uniqueness(&mut issues);
        for host in &self.hosts {
            self.validate_host(host, &mut issues);
        }
        self.validate_jump_cycles(&mut issues);
        issues
    }

    fn validate_policy(&self, issues: &mut Vec<Issue>) {
        let policy = &self.policy;
        let bad = |msg: String| Issue::new(IssueCode::InvalidPolicy, None, msg);
        let order = &policy.route_order_default;
        for (label, list) in [("home", &order.home), ("away", &order.away)] {
            if list.is_empty() {
                issues.push(bad(format!("policy.routeOrderDefault.{label} is empty")));
            }
            let mut seen = BTreeSet::new();
            for kind in list {
                if !seen.insert(*kind) {
                    issues.push(bad(format!(
                        "policy.routeOrderDefault.{label} lists '{}' twice",
                        kind.as_str()
                    )));
                }
            }
            if label == "away" && list.iter().any(|k| k.is_lan_family()) {
                issues.push(bad(
                    "policy.routeOrderDefault.away lists a LAN kind; bare LAN names are not tried away from home"
                        .into(),
                ));
            }
            let Some(tailnet_at) = list.iter().position(|k| *k == RouteKind::Tailnet) else {
                continue;
            };
            for (i, kind) in list.iter().enumerate() {
                let must_precede_tailnet = match label {
                    "home" => kind.is_lan_family() || matches!(kind, RouteKind::Usb4 | RouteKind::Jump),
                    _ => *kind == RouteKind::Usb4,
                };
                let must_follow_tailnet =
                    label == "away" && matches!(kind, RouteKind::Jump | RouteKind::CloudflareTunnel);
                if must_precede_tailnet && i > tailnet_at {
                    issues.push(bad(format!(
                        "policy.routeOrderDefault.{label} puts the tailnet ahead of '{}'; at home the tailnet is a fallback only",
                        kind.as_str()
                    )));
                }
                if must_follow_tailnet && i < tailnet_at {
                    issues.push(bad(format!(
                        "policy.routeOrderDefault.{label} puts '{}' ahead of the tailnet; away, the direct tailnet comes first",
                        kind.as_str()
                    )));
                }
            }
        }
        if !(50..=10_000).contains(&policy.probe_budget_ms) {
            issues.push(bad(format!(
                "policy.probeBudgetMs is {}, expected 50 to 10000",
                policy.probe_budget_ms
            )));
        }
        let mut names = BTreeSet::new();
        for gw in &policy.location.gateways {
            if gw.name.trim().is_empty() || !names.insert(gw.name.to_ascii_lowercase()) {
                issues.push(bad(format!("gateway name '{}' is blank or repeated", gw.name)));
            }
            if gw.address.parse::<IpAddr>().is_err() {
                issues.push(bad(format!(
                    "gateway '{}' address '{}' is not an IP address",
                    gw.name, gw.address
                )));
            }
            // Several gateways on one router share its MAC, so a repeated MAC among gateways is fine.
            if normalize_mac(&gw.mac).is_none() {
                issues.push(Issue::new(
                    IssueCode::InvalidMac,
                    None,
                    format!("gateway '{}' MAC '{}' is not six hex octets", gw.name, gw.mac),
                ));
            }
            if gw.probe_ports.contains(&0) {
                issues.push(Issue::new(
                    IssueCode::InvalidPort,
                    None,
                    format!("gateway '{}' has probe port 0", gw.name),
                ));
            }
        }
    }

    fn validate_uniqueness(&self, issues: &mut Vec<Issue>) {
        let mut names: BTreeMap<String, &str> = BTreeMap::new();
        let mut key_aliases: BTreeMap<String, &str> = BTreeMap::new();
        let mut macs: BTreeMap<String, &str> = BTreeMap::new();
        let mut addresses: BTreeMap<String, &str> = BTreeMap::new();
        for host in &self.hosts {
            for route in host.routes.iter().filter(|r| r.kind != RouteKind::Jump) {
                let Some(address) = route.address.as_deref() else {
                    continue;
                };
                let lower = address.trim().to_ascii_lowercase();
                if let Some(owner) = addresses.insert(lower, host.name.as_str()) {
                    if owner != host.name {
                        issues.push(Issue::new(
                            IssueCode::DuplicateAddress,
                            Some(&host.name),
                            format!("route address '{address}' is also listed for host '{owner}'"),
                        ));
                    }
                }
            }
            for name in std::iter::once(&host.name).chain(host.aliases.iter()) {
                let lower = name.trim().to_ascii_lowercase();
                if let Some(owner) = names.insert(lower.clone(), host.name.as_str()) {
                    let message = if owner == host.name {
                        format!("name '{name}' is listed twice for this host")
                    } else {
                        format!("name '{name}' is also used by host '{owner}'")
                    };
                    issues.push(Issue::new(IssueCode::DuplicateHost, Some(&host.name), message));
                }
            }
            let alias = host.identity.host_key_alias.trim().to_ascii_lowercase();
            if let Some(owner) = key_aliases.insert(alias, host.name.as_str()) {
                issues.push(Issue::new(
                    IssueCode::DuplicateHostKeyAlias,
                    Some(&host.name),
                    format!(
                        "hostKeyAlias '{}' is also used by host '{owner}'; one pinned key per alias",
                        host.identity.host_key_alias
                    ),
                ));
            }
            for mac in &host.wake_on_lan {
                if let Some(norm) = normalize_mac(mac) {
                    if let Some(owner) = macs.insert(norm, host.name.as_str()) {
                        issues.push(Issue::new(
                            IssueCode::DuplicateMac,
                            Some(&host.name),
                            format!("Wake-on-LAN MAC '{mac}' is also used by host '{owner}'"),
                        ));
                    }
                }
            }
        }
    }

    fn validate_host(&self, host: &Host, issues: &mut Vec<Issue>) {
        let h = Some(host.name.as_str());
        let mut push = |code, message: String| issues.push(Issue::new(code, h, message));

        for name in std::iter::once(&host.name).chain(host.aliases.iter()) {
            if !is_valid_dns_name(name.trim()) {
                push(IssueCode::InvalidName, format!("'{name}' is not a valid host name"));
            }
            if is_retired_name(name) {
                push(IssueCode::RetiredHost, format!("'{name}' is a retired host"));
            }
        }
        if is_retired_name(&host.identity.host_key_alias) {
            push(
                IssueCode::RetiredHost,
                format!("hostKeyAlias '{}' names a retired host", host.identity.host_key_alias),
            );
        }
        if !is_valid_dns_name(host.identity.host_key_alias.trim())
            && host.identity.host_key_alias.parse::<IpAddr>().is_err()
        {
            push(
                IssueCode::InvalidName,
                format!("hostKeyAlias '{}' is not a valid name", host.identity.host_key_alias),
            );
        }
        for fp in &host.identity.host_key_fingerprints {
            if !is_valid_fingerprint(fp) {
                push(
                    IssueCode::InvalidFingerprint,
                    format!("fingerprint '{fp}' is not SHA256:<43 base64 characters>"),
                );
            }
        }
        if let Some(t) = &host.identity.rdp_cert_thumbprint {
            if !(is_hex(t) && (t.len() == 40 || t.len() == 64)) {
                push(
                    IssueCode::InvalidIdentity,
                    "rdpCertThumbprint must be 40 or 64 hex digits".into(),
                );
            }
        }
        if let Some(id) = &host.identity.usb4_node_id {
            if !(is_hex(id) && id.len() <= 16) {
                push(
                    IssueCode::InvalidIdentity,
                    format!("usb4NodeId '{id}' is not 1 to 16 hex digits"),
                );
            }
        }
        for mac in &host.wake_on_lan {
            if normalize_mac(mac).is_none() {
                push(
                    IssueCode::InvalidMac,
                    format!("Wake-on-LAN MAC '{mac}' is not six hex octets"),
                );
            }
        }
        for (name, svc) in host.services.entries() {
            if svc.ports.is_empty() || svc.ports.contains(&0) {
                push(
                    IssueCode::InvalidPort,
                    format!("service '{name}' needs at least one port, none of them 0"),
                );
            }
            let unique: BTreeSet<_> = svc.ports.iter().collect();
            if unique.len() != svc.ports.len() {
                push(IssueCode::InvalidPort, format!("service '{name}' lists a port twice"));
            }
        }

        if host.routes.is_empty() {
            push(IssueCode::NoRoutes, "the host has no routes".into());
        }
        for (i, route) in host.routes.iter().enumerate() {
            let label = format!("route #{} ({})", i + 1, route.kind.as_str());
            match route.address.as_deref() {
                None if route.kind != RouteKind::Usb4 => {
                    push(IssueCode::RouteAddressRequired, format!("{label} needs an address"));
                }
                Some(a) if !is_valid_address(a.trim()) => {
                    push(
                        IssueCode::InvalidName,
                        format!("{label} address '{a}' is not an IP address or DNS name"),
                    );
                }
                _ => {}
            }
            for named in route.address.iter().chain(route.probe.iter()) {
                if is_retired_name(named) {
                    push(
                        IssueCode::RetiredHost,
                        format!("{label} names '{named}', a retired host"),
                    );
                }
            }
            if let Some(p) = &route.probe {
                if !is_valid_address(p.trim()) {
                    push(
                        IssueCode::InvalidName,
                        format!("{label} probe '{p}' is not an IP address or DNS name"),
                    );
                }
            }
            if route.locations.is_empty() || (route.locations.contains(&Location::Any) && route.locations.len() > 1) {
                push(
                    IssueCode::InvalidLocations,
                    format!("{label} locations must be non-empty and may not mix 'any' with 'home' or 'away'"),
                );
            }
            if route
                .locations
                .iter()
                .any(|l| matches!(l, Location::Home | Location::Away))
                && self.policy.location.gateways.is_empty()
            {
                push(
                    IssueCode::LocationUndetectable,
                    format!("{label} is limited to home or away but policy.location.gateways is empty"),
                );
            }
            if route.tailnet_first_reason.is_some() && route.kind != RouteKind::Tailnet {
                push(
                    IssueCode::TailnetOverrideMisplaced,
                    format!("{label} has tailnetFirstReason but is not a tailnet route"),
                );
            }
            if route.kind == RouteKind::Jump {
                if let Some(target) = route.address.as_deref() {
                    match self.find_host(target) {
                        None => push(
                            IssueCode::JumpTargetUnknown,
                            format!("{label} names unknown host '{target}'"),
                        ),
                        Some(t) if t.name == host.name => {
                            push(IssueCode::JumpSelf, format!("{label} jumps through its own host"));
                        }
                        Some(_) => {}
                    }
                }
            }
        }
        for (i, a) in host.routes.iter().enumerate() {
            for b in host.routes.iter().skip(i + 1) {
                if a.priority == b.priority && locations_overlap(&a.locations, &b.locations) {
                    push(
                        IssueCode::DuplicatePriority,
                        format!(
                            "{} and {} routes share priority {} in overlapping locations",
                            a.kind.as_str(),
                            b.kind.as_str(),
                            a.priority
                        ),
                    );
                }
            }
        }
        for tailnet in host.routes.iter().filter(|r| r.kind == RouteKind::Tailnet) {
            // At home the tailnet is a fallback: it may not outrank a LAN-family route, or a jump route that
            // also applies at home, unless it says why.
            if blank(tailnet.tailnet_first_reason.as_deref()) {
                for other in &host.routes {
                    let at_home =
                        applies_at(&tailnet.locations, Location::Home) && applies_at(&other.locations, Location::Home);
                    let rivals = (other.kind.is_lan_family()
                        && locations_overlap(&tailnet.locations, &other.locations))
                        || (other.kind == RouteKind::Jump && at_home);
                    if rivals && tailnet.priority < other.priority {
                        push(
                            IssueCode::TailnetBeforeLan,
                            format!(
                                "tailnet (priority {}) outranks {} (priority {}) without tailnetFirstReason; at home the tailnet is a fallback only",
                                tailnet.priority,
                                other.kind.as_str(),
                                other.priority
                            ),
                        );
                    }
                }
            }
            // Away the direct tailnet comes before a jump host or a tunnel.
            for relay in host
                .routes
                .iter()
                .filter(|r| matches!(r.kind, RouteKind::Jump | RouteKind::CloudflareTunnel))
            {
                if relay.priority < tailnet.priority
                    && applies_at(&relay.locations, Location::Away)
                    && applies_at(&tailnet.locations, Location::Away)
                {
                    push(
                        IssueCode::RelayBeforeTailnet,
                        format!(
                            "{} (priority {}) outranks the tailnet (priority {}) away from home; limit it to home or give it a later priority",
                            relay.kind.as_str(),
                            relay.priority,
                            tailnet.priority
                        ),
                    );
                }
            }
        }
    }

    fn validate_jump_cycles(&self, issues: &mut Vec<Issue>) {
        let edges: BTreeMap<&str, Vec<&str>> = self
            .hosts
            .iter()
            .map(|h| {
                let targets = h
                    .routes
                    .iter()
                    .filter(|r| r.kind == RouteKind::Jump)
                    .filter_map(|r| r.address.as_deref())
                    .filter_map(|a| self.find_host(a))
                    .filter(|t| t.name != h.name)
                    .map(|t| t.name.as_str())
                    .collect();
                (h.name.as_str(), targets)
            })
            .collect();
        for host in &self.hosts {
            let mut stack: Vec<&str> = edges.get(host.name.as_str()).cloned().unwrap_or_default();
            let mut seen = BTreeSet::new();
            while let Some(next) = stack.pop() {
                if next == host.name {
                    issues.push(Issue::new(
                        IssueCode::JumpCycle,
                        Some(&host.name),
                        "jump routes lead back to this host".to_string(),
                    ));
                    break;
                }
                if seen.insert(next) {
                    stack.extend(edges.get(next).cloned().unwrap_or_default());
                }
            }
        }
    }
}

/// Parses inventory JSON. A UTF-8 byte-order mark, which Windows PowerShell likes to write, is skipped.
///
/// # Errors
/// Returns a [`IssueCode::Parse`] issue for malformed JSON, an unknown field, an unknown route kind or a wrong type.
pub fn parse_inventory(bytes: &[u8]) -> Result<Inventory, Issue> {
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    serde_json::from_slice(bytes).map_err(|e| Issue::new(IssueCode::Parse, None, e.to_string()))
}

/// Reads and parses an inventory file (a regular file of at most [`MAX_INVENTORY_BYTES`]).
///
/// # Errors
/// Returns a [`IssueCode::ReadFailed`] issue when the file is missing, not a regular file or too
/// large, and a [`IssueCode::Parse`] issue when it does not parse.
pub fn load_inventory(path: &Path) -> Result<Inventory, Issue> {
    use std::io::Read;
    let read_failed = |why: String| Issue::new(IssueCode::ReadFailed, None, format!("{}: {why}", path.display()));
    let file = std::fs::File::open(path).map_err(|e| read_failed(e.to_string()))?;
    let meta = file.metadata().map_err(|e| read_failed(e.to_string()))?;
    if !meta.is_file() {
        return Err(read_failed("not a regular file".into()));
    }
    let mut bytes = Vec::new();
    file.take(MAX_INVENTORY_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| read_failed(e.to_string()))?;
    if bytes.len() as u64 > MAX_INVENTORY_BYTES {
        return Err(read_failed(format!("larger than {MAX_INVENTORY_BYTES} bytes")));
    }
    parse_inventory(&bytes)
}

/// The JSON Schema of [`Inventory`], generated from the types.
///
/// # Errors
/// Fails only if the schema cannot be turned into a JSON value.
pub fn json_schema() -> Result<serde_json::Value, serde_json::Error> {
    serde_json::to_value(schemars::schema_for!(Inventory))
}

#[cfg(test)]
mod tests;
