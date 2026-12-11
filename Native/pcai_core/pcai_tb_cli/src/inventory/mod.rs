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
pub mod headscale;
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

/// Environment variable that names the inventory file.
pub const INVENTORY_ENV: &str = "PCAI_FLEET_INVENTORY";

/// Reads an environment variable; injected so tests need not touch the process environment.
pub type EnvLookup<'a> = &'a dyn Fn(&str) -> Option<std::ffi::OsString>;

/// The per-OS default locations of the private inventory, most specific first. Real values are never
/// compiled in: when none of these exists the caller gets an error, not built-in host data.
///
/// Windows: `%LOCALAPPDATA%\PC-AI\fleet-inventory.json`, then `~/.machine/fleet-inventory.json`.
/// Elsewhere: `$XDG_CONFIG_HOME/pcai/fleet-inventory.json` (or `~/.config/pcai/...`), then `~/.machine/...`.
///
/// ```
/// use pcai_tb::inventory::default_inventory_candidates;
/// let env = |k: &str| (k == "HOME").then(|| std::ffi::OsString::from("/home/example"));
/// let paths = default_inventory_candidates(false, &env);
/// assert!(paths[0].to_string_lossy().replace('\\', "/").ends_with(".config/pcai/fleet-inventory.json"));
/// ```
#[must_use]
pub fn default_inventory_candidates(windows: bool, env: EnvLookup<'_>) -> Vec<PathBuf> {
    let get = |key: &str| env(key).filter(|v| !v.is_empty()).map(PathBuf::from);
    let home = get("USERPROFILE").or_else(|| get("HOME"));
    let mut out = Vec::new();
    if windows {
        if let Some(local) = get("LOCALAPPDATA") {
            out.push(local.join("PC-AI").join("fleet-inventory.json"));
        }
    } else if let Some(xdg) = get("XDG_CONFIG_HOME") {
        out.push(xdg.join("pcai").join("fleet-inventory.json"));
    } else if let Some(h) = &home {
        out.push(h.join(".config").join("pcai").join("fleet-inventory.json"));
    }
    if let Some(h) = home {
        out.push(h.join(".machine").join("fleet-inventory.json"));
    }
    out
}

/// Chooses the inventory file: the `--inventory`/`--file` flag, then `PCAI_FLEET_INVENTORY`, then the
/// first existing per-OS default.
///
/// # Errors
/// Returns a message listing every place searched when nothing names or holds an inventory.
pub fn resolve_inventory_path(
    flag: Option<&Path>,
    windows: bool,
    env: EnvLookup<'_>,
    exists: &dyn Fn(&Path) -> bool,
) -> Result<PathBuf, String> {
    if let Some(path) = flag {
        return Ok(path.to_path_buf());
    }
    if let Some(path) = env(INVENTORY_ENV).filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(path));
    }
    let candidates = default_inventory_candidates(windows, env);
    if let Some(found) = candidates.iter().find(|c| exists(c)) {
        return Ok(found.clone());
    }
    let searched: Vec<String> = candidates.iter().map(|c| c.display().to_string()).collect();
    Err(format!(
        "no inventory given: pass --inventory <file>, set {INVENTORY_ENV}, or create one of: {}",
        if searched.is_empty() {
            "(no home directory)".to_string()
        } else {
            searched.join(", ")
        }
    ))
}

/// [`resolve_inventory_path`] against the real process environment and file system.
///
/// # Errors
/// As [`resolve_inventory_path`].
pub fn resolve_inventory_path_from_process(flag: Option<&Path>) -> Result<PathBuf, String> {
    resolve_inventory_path(flag, cfg!(windows), &|k| std::env::var_os(k), &|p| p.is_file())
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

/// What a host is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum HostKind {
    /// A physical machine.
    Baremetal,
    /// A virtual machine; give `parentHost`.
    Vm,
    /// A WSL distribution; requires `parentHost`, may give `wslDistro`.
    Wsl,
    /// A storage appliance.
    Nas,
}

/// Login shell of a host, for launchers that build command lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Shell {
    Pwsh,
    Bash,
    Sh,
}

/// Operational state of a host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum HostStatus {
    /// In normal use (the default when `status` is omitted).
    Active,
    /// Usable but unreliable, for example a failing disk.
    Degraded,
    /// Being taken out of the fleet.
    Retiring,
}

/// A service a jump route may carry. `wake` is listed only so the validator can reject it: a
/// Wake-on-LAN packet is layer 2 and cannot cross a jump host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum AllowedService {
    Ssh,
    Smb,
    Rdp,
    Winrm,
    Agentbus,
    Iperf,
    Https,
    Wake,
}

/// Kind of a point-to-point link between two hosts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum PeerLinkKind {
    /// A cabled USB4/Thunderbolt link. Windows and Linux hosts may be on either end.
    #[serde(rename = "usb4")]
    Usb4,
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
    /// DNS name or IP literal. For `jump`, the target as seen from the jump host. May be omitted for `usb4` only.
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
    /// Jump routes only: the inventory host to go through. It is the identity of the hop; `address` is
    /// where the target sits from that host. The chain must be acyclic and at most 3 hops deep.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub via_host: Option<String>,
    /// Jump routes only: the target port as seen from the jump host, when it is not the service's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_port: Option<u16>,
    /// Jump routes only: services that may use this route. Empty means `ssh` only. `wake` is rejected.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_services: Vec<AllowedService>,
    /// VLAN or network segment label, so a resolver can prefer the same segment over a routed path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vlan: Option<String>,
    /// Layer-2 domain (switch or bridge) label; two routes with the same label share a switch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l2_domain: Option<String>,
    /// Expected bandwidth of the path in Mbit/s, for tools that choose by throughput rather than latency.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bandwidth_mbps: Option<u32>,
    /// Per-route service ports that replace the host's own when this route is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub services: Option<Services>,
    /// Free-form notes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

/// Ports of one service.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Service {
    /// TCP ports, primary first. Never empty, never 0.
    pub ports: Vec<u16>,
    /// When set, the service is reachable only over these route kinds (the agent-bus hub is tailnet-only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub via: Vec<RouteKind>,
    /// `rdp` only: login user for the launcher.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub username: Option<String>,
    /// `agentbus` only: `http` or `https`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheme: Option<String>,
    /// `agentbus` only: the hub identity `/health` must report before the route is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_hub_identity: Option<String>,
    /// `agentbus` only: health path, starting with `/`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub health_path: Option<String>,
    /// `https` only: TLS server name to verify.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_name: Option<String>,
    /// `https` only: pinned certificate or key digest (`sha256:` plus 64 hex digits).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin: Option<String>,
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

/// Wake-on-LAN settings. The packet is layer 2, so it is sent on the segment the target is on and can
/// never be relayed through a jump host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Wake {
    /// MACs to wake, six hex octets separated by `:` or `-`.
    pub macs: Vec<String>,
    /// Broadcast networks (CIDR) to send the magic packet on.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub broadcast_cidrs: Vec<String>,
}

/// A cabled point-to-point link between two hosts. USB4 is a mesh, not a bus: a host may probe a
/// `usb4` route only when it is an end of a declared link. Ends are canonical host names, and each
/// host must carry `identity.usb4NodeId`, so a link never depends on an adapter index or interface name.
/// Multi-hop paths through the mesh are not inferred; declare each link.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct PeerLink {
    /// Label of the link, unique in the file.
    pub id: String,
    /// Link kind.
    pub kind: PeerLinkKind,
    /// One end: a host name or alias.
    pub a: String,
    /// The other end: a host name or alias.
    pub b: String,
    /// Free-form notes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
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
    /// What the host is. `wsl` needs `parentHost`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_kind: Option<HostKind>,
    /// The inventory host that runs this VM or WSL distribution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_host: Option<String>,
    /// WSL distribution name, for `hostKind: wsl` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wsl_distro: Option<String>,
    /// Default login user.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    /// Login shell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shell: Option<Shell>,
    /// Operational state; `active` when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<HostStatus>,
    /// Host-key and certificate identity.
    pub identity: Identity,
    /// Routes, resolved in ascending `priority` for the current location.
    pub routes: Vec<Route>,
    /// Service ports.
    #[serde(default)]
    pub services: Services,
    /// Wake-on-LAN: the MACs to wake and the broadcast networks to send from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wake: Option<Wake>,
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
    /// Cabled point-to-point links (USB4). A host with a `usb4` route must be an end of one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub peer_links: Vec<PeerLink>,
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
    /// A jump route has no `viaHost`, or it names an unknown host.
    JumpTargetUnknown,
    /// A jump chain is deeper than the limit.
    JumpTooDeep,
    /// A jump route allows `wake`, which cannot cross a jump host.
    JumpWake,
    /// `viaHost`, `targetPort` or `allowedServices` on a route that is not a jump route.
    JumpFieldMisplaced,
    /// A LAN-family route applies away from home; bare LAN names are tried at home only.
    LanRouteAway,
    /// `parentHost`, `wslDistro` or `hostKind` is inconsistent.
    InvalidHostKind,
    /// A `usb4` route on a host that is not an end of any peer link.
    Usb4WithoutPeerLink,
    /// A peer link names an unknown host, itself, a repeated pair or a host without a USB4 node id.
    InvalidPeerLink,
    /// A service-specific field on the wrong service, or a malformed value.
    ServiceFieldMisplaced,
    /// A bad Wake-on-LAN broadcast network.
    InvalidWake,
    /// A bandwidth of 0.
    InvalidBandwidth,
    /// A tailnet name the inventory uses is not a `tailnet_name` in headscale `nodes.yml`.
    TailnetNameUnknown,
    /// A headscale node matches no inventory host or tailnet route.
    TailnetNodeUnmatched,
    /// A host has a headscale node but no tailnet route.
    TailnetRouteMissing,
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

    pub(crate) fn new(code: IssueCode, host: Option<&str>, message: impl Into<String>) -> Self {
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

/// The form in which addresses are compared: an IP literal prints one way whatever its spelling
/// (`2001:db8::1`, `2001:0DB8:0:0:0:0:0:1` and `2001:db8:0::1` are one address, and `::ffff:192.0.2.1` is
/// `192.0.2.1`); a name compares ignoring case.
///
/// ```
/// use pcai_tb::inventory::canonical_address;
/// assert_eq!(canonical_address("2001:0DB8:0:0:0:0:0:1"), canonical_address("2001:db8::1"));
/// assert_eq!(canonical_address(" Host.Example.Invalid "), "host.example.invalid");
/// ```
#[must_use]
pub fn canonical_address(raw: &str) -> String {
    let trimmed = raw.trim();
    trimmed
        .parse::<IpAddr>()
        .map_or_else(|_| trimmed.to_ascii_lowercase(), |ip| ip.to_canonical().to_string())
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
        self.validate_peer_links(&mut issues);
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
                let lower = canonical_address(address);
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
            for mac in host.wake.iter().flat_map(|w| w.macs.iter()) {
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
        if let Some(wake) = &host.wake {
            if wake.macs.is_empty() {
                push(IssueCode::InvalidMac, "wake needs at least one MAC".into());
            }
            for mac in &wake.macs {
                if normalize_mac(mac).is_none() {
                    push(
                        IssueCode::InvalidMac,
                        format!("Wake-on-LAN MAC '{mac}' is not six hex octets"),
                    );
                }
            }
            for cidr in &wake.broadcast_cidrs {
                if !is_valid_cidr(cidr) {
                    push(
                        IssueCode::InvalidWake,
                        format!("broadcast network '{cidr}' is not an IP address and prefix length"),
                    );
                }
            }
        }
        for (code, message) in service_issues(&host.services, "") {
            push(code, message);
        }
        self.validate_host_kind(host, &mut push);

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
            if route.kind.is_lan_family() && applies_at(&route.locations, Location::Away) {
                push(
                    IssueCode::LanRouteAway,
                    format!("{label} applies away from home; bare LAN names are tried at home only (reach the host through a jump host instead)"),
                );
            }
            if route.kind == RouteKind::Jump {
                match route.via_host.as_deref() {
                    None => push(
                        IssueCode::JumpTargetUnknown,
                        format!("{label} needs viaHost, the host to go through"),
                    ),
                    Some(via) => {
                        if is_retired_name(via) {
                            push(
                                IssueCode::RetiredHost,
                                format!("{label} goes through '{via}', a retired host"),
                            );
                        }
                        match self.find_host(via) {
                            None => push(
                                IssueCode::JumpTargetUnknown,
                                format!("{label} goes through unknown host '{via}'"),
                            ),
                            Some(t) if t.name == host.name => {
                                push(IssueCode::JumpSelf, format!("{label} jumps through its own host"));
                            }
                            Some(_) => {}
                        }
                    }
                }
                if route.allowed_services.contains(&AllowedService::Wake) {
                    push(
                        IssueCode::JumpWake,
                        format!("{label} allows wake, but Wake-on-LAN is layer 2 and cannot cross a jump host"),
                    );
                }
            } else if route.via_host.is_some() || route.target_port.is_some() || !route.allowed_services.is_empty() {
                push(
                    IssueCode::JumpFieldMisplaced,
                    format!("{label} has viaHost, targetPort or allowedServices but is not a jump route"),
                );
            }
            if route.target_port == Some(0) {
                push(IssueCode::InvalidPort, format!("{label} targetPort is 0"));
            }
            if route.bandwidth_mbps == Some(0) {
                push(IssueCode::InvalidBandwidth, format!("{label} bandwidthMbps is 0"));
            }
            if let Some(services) = &route.services {
                for (code, message) in service_issues(services, &format!("{label} ")) {
                    push(code, message);
                }
            }
        }
        if host.routes.iter().any(|r| r.kind == RouteKind::Usb4)
            && !self.peer_links.iter().any(|link| {
                [&link.a, &link.b]
                    .iter()
                    .any(|end| self.find_host(end).is_some_and(|h| h.name == host.name))
            })
        {
            push(
                IssueCode::Usb4WithoutPeerLink,
                "the host has a usb4 route but is not an end of any peerLinks entry".into(),
            );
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
                    .filter_map(|r| r.via_host.as_deref())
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
            let depth = longest_chain(&edges, host.name.as_str(), &mut Vec::new());
            if depth > MAX_JUMP_DEPTH {
                issues.push(Issue::new(
                    IssueCode::JumpTooDeep,
                    Some(&host.name),
                    format!("a jump chain from this host is {depth} hops; the limit is {MAX_JUMP_DEPTH}"),
                ));
            }
        }
    }

    fn validate_peer_links(&self, issues: &mut Vec<Issue>) {
        let mut ids = BTreeSet::new();
        let mut pairs = BTreeSet::new();
        for link in &self.peer_links {
            let mut bad = |message: String| {
                issues.push(Issue::new(
                    IssueCode::InvalidPeerLink,
                    None,
                    format!("peer link '{}': {message}", link.id),
                ));
            };
            if link.id.trim().is_empty() || !ids.insert(link.id.to_ascii_lowercase()) {
                bad("id is blank or repeated".into());
            }
            let ends = [("a", &link.a), ("b", &link.b)].map(|(end, name)| {
                let host = self.find_host(name);
                match host {
                    None => bad(format!("end {end} names unknown host '{name}'")),
                    Some(h) if h.identity.usb4_node_id.is_none() => bad(format!(
                        "host '{}' has no identity.usb4NodeId; a link is keyed by stable identity, not an adapter",
                        h.name
                    )),
                    Some(_) => {}
                }
                host
            });
            if let [Some(a), Some(b)] = ends {
                if a.name == b.name {
                    bad("both ends are the same host".into());
                }
                let mut pair = [a.name.to_ascii_lowercase(), b.name.to_ascii_lowercase()];
                pair.sort();
                if !pairs.insert(pair) {
                    bad("the same pair of hosts is linked twice".into());
                }
            }
        }
    }

    fn validate_host_kind(&self, host: &Host, push: &mut impl FnMut(IssueCode, String)) {
        if let Some(parent) = host.parent_host.as_deref() {
            match self.find_host(parent) {
                None => push(
                    IssueCode::InvalidHostKind,
                    format!("parentHost '{parent}' is not in the inventory"),
                ),
                Some(p) if p.name == host.name => {
                    push(IssueCode::InvalidHostKind, "parentHost is the host itself".into())
                }
                Some(_) => {}
            }
        }
        match host.host_kind {
            Some(HostKind::Wsl) if host.parent_host.is_none() => {
                push(IssueCode::InvalidHostKind, "a wsl host needs parentHost".into());
            }
            Some(HostKind::Baremetal | HostKind::Nas) if host.parent_host.is_some() => {
                push(
                    IssueCode::InvalidHostKind,
                    "a baremetal or nas host has no parentHost".into(),
                );
            }
            _ => {}
        }
        if host.wsl_distro.is_some() && host.host_kind != Some(HostKind::Wsl) {
            push(IssueCode::InvalidHostKind, "wslDistro is only for hostKind wsl".into());
        }
    }
}

/// Most hops a jump chain may have.
pub const MAX_JUMP_DEPTH: usize = 3;

fn longest_chain<'a>(edges: &BTreeMap<&'a str, Vec<&'a str>>, node: &'a str, path: &mut Vec<&'a str>) -> usize {
    if path.contains(&node) {
        return 0; // a cycle is reported separately
    }
    path.push(node);
    let best = edges.get(node).map_or(0, |next| {
        next.iter()
            .map(|n| 1 + longest_chain(edges, n, path))
            .max()
            .unwrap_or(0)
    });
    path.pop();
    best
}

/// True for `<ip>/<prefix>` with a prefix valid for the address family.
fn is_valid_cidr(raw: &str) -> bool {
    let Some((ip, prefix)) = raw.split_once('/') else {
        return false;
    };
    let Ok(ip) = ip.parse::<IpAddr>() else {
        return false;
    };
    let max = if ip.is_ipv4() { 32 } else { 128 };
    prefix.parse::<u8>().is_ok_and(|p| p <= max)
}

fn is_valid_sha256_pin(raw: &str) -> bool {
    raw.strip_prefix("sha256:").is_some_and(|h| h.len() == 64 && is_hex(h))
}

/// Port, field-placement and value findings for one `services` block (a host's, or a route's override).
fn service_issues(services: &Services, scope: &str) -> Vec<(IssueCode, String)> {
    let mut out = Vec::new();
    for (name, svc) in services.entries() {
        let at = format!("{scope}service '{name}'");
        if svc.ports.is_empty() || svc.ports.contains(&0) {
            out.push((
                IssueCode::InvalidPort,
                format!("{at} needs at least one port, none of them 0"),
            ));
        }
        let unique: BTreeSet<_> = svc.ports.iter().collect();
        if unique.len() != svc.ports.len() {
            out.push((IssueCode::InvalidPort, format!("{at} lists a port twice")));
        }
        let extras = [
            ("username", svc.username.is_some(), "rdp"),
            ("scheme", svc.scheme.is_some(), "agentbus"),
            ("expectedHubIdentity", svc.expected_hub_identity.is_some(), "agentbus"),
            ("healthPath", svc.health_path.is_some(), "agentbus"),
            ("serverName", svc.server_name.is_some(), "https"),
            ("pin", svc.pin.is_some(), "https"),
        ];
        for (field, set, owner) in extras {
            if set && name != owner {
                out.push((
                    IssueCode::ServiceFieldMisplaced,
                    format!("{at} has {field}, which belongs to the {owner} service"),
                ));
            }
        }
        if svc.scheme.as_deref().is_some_and(|s| s != "http" && s != "https") {
            out.push((
                IssueCode::ServiceFieldMisplaced,
                format!("{at} scheme must be http or https"),
            ));
        }
        if svc.health_path.as_deref().is_some_and(|p| !p.starts_with('/')) {
            out.push((
                IssueCode::ServiceFieldMisplaced,
                format!("{at} healthPath must start with /"),
            ));
        }
        if svc.pin.as_deref().is_some_and(|p| !is_valid_sha256_pin(p)) {
            out.push((
                IssueCode::ServiceFieldMisplaced,
                format!("{at} pin must be sha256: and 64 hex digits"),
            ));
        }
    }
    out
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
