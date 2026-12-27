use crate::address_plane::PairwisePool;
use crate::ssh_connect::PathClass;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::env;
use std::fs;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};

// trace: PENDING-FABRIC-F09 [pending-tpm-intake]
// trace: PENDING-FABRIC-F11 [pending-tpm-intake]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Usb4LifecycleState {
    Asleep,
    Disconnected,
    Probing,
    Ready,
}

impl Usb4LifecycleState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Asleep => "asleep",
            Self::Disconnected => "disconnected",
            Self::Probing => "probing",
            Self::Ready => "ready",
        }
    }
}

fn default_route_ttl_seconds() -> u64 {
    90
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Usb4LifecyclePolicy {
    #[serde(default)]
    pub states: Vec<Usb4LifecycleState>,
    #[serde(alias = "default_evidence_ttl_seconds")]
    pub default_evidence_ttl_seconds: u64,
    #[serde(default = "default_route_ttl_seconds", alias = "route_ttl_seconds")]
    pub route_ttl_seconds: u64,
    #[serde(alias = "bounded_resume_reprobe_max_attempts")]
    pub bounded_resume_reprobe_max_attempts: u32,
    #[serde(alias = "bounded_resume_reprobe_timeout_ms")]
    pub bounded_resume_reprobe_timeout_ms: u64,
    #[serde(alias = "bounded_resume_total_budget_ms")]
    pub bounded_resume_total_budget_ms: u64,
    #[serde(alias = "withdraw_owned_stale_routes_on_expire_or_disconnect")]
    pub withdraw_owned_stale_routes_on_expire_or_disconnect: bool,
    #[serde(alias = "require_identity_bound_canary")]
    pub require_identity_bound_canary: bool,
    #[serde(alias = "allow_always_on_transit_claim_when_selective_suspend")]
    pub allow_always_on_transit_claim_when_selective_suspend: bool,
    #[serde(default, alias = "ms01_uplink_cap_mbps")]
    pub ms01_uplink_cap_mbps: Option<u32>,
    #[serde(default, alias = "preserved_active_pairs")]
    pub preserved_active_pairs: Vec<String>,
    #[serde(default, alias = "preserved_bridges")]
    pub preserved_bridges: Vec<String>,
}

impl Default for Usb4LifecyclePolicy {
    fn default() -> Self {
        Self {
            states: vec![
                Usb4LifecycleState::Asleep,
                Usb4LifecycleState::Disconnected,
                Usb4LifecycleState::Probing,
                Usb4LifecycleState::Ready,
            ],
            default_evidence_ttl_seconds: 300,
            route_ttl_seconds: 90,
            bounded_resume_reprobe_max_attempts: 3,
            bounded_resume_reprobe_timeout_ms: 250,
            bounded_resume_total_budget_ms: 1500,
            withdraw_owned_stale_routes_on_expire_or_disconnect: true,
            require_identity_bound_canary: true,
            allow_always_on_transit_claim_when_selective_suspend: false,
            ms01_uplink_cap_mbps: Some(10000),
            preserved_active_pairs: vec!["dtm-p1gen7<->dtm-p1gen9".to_string()],
            preserved_bridges: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PeerRegistryFile {
    pub schema_version: Option<serde_json::Value>,
    pub ula_prefix: Option<String>,
    /// Legacy home of the ULA prefix (`ipam.ulaPrefix`), read after the top-level `ulaPrefix` as the PowerShell side does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ipam: Option<LegacyIpam>,
    pub deterministic_ula_subnet: Option<String>,
    pub pairwise_ipv4_pool: Option<String>,
    pub default_mtu_bytes: Option<u32>,
    pub default_interface_metric: Option<u32>,
    #[serde(default)]
    pub usb4_lifecycle_policy: Option<Usb4LifecyclePolicy>,
    #[serde(default, alias = "lifecycle_policy")]
    pub lifecycle_policy: Option<Usb4LifecyclePolicy>,
    #[serde(default)]
    pub ipam_allocations: Option<IpamAllocations>,
    #[serde(default)]
    pub sfp_switch_topologies: Vec<SfpSwitchTopology>,
    #[serde(default)]
    pub topology_links: Vec<TopologyLinkSpec>,
    #[serde(default)]
    pub peers: Option<serde_json::Value>,
    #[serde(default)]
    pub fleet_peers: Vec<PeerRegistryEntry>,
}

/// The legacy `ipam` object of a registry; only its `ulaPrefix` is read.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LegacyIpam {
    /// The legacy ULA prefix, used only when the registry has no top-level `ulaPrefix`.
    #[serde(default)]
    pub ula_prefix: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IpamAllocations {
    pub p2p_thunderbolt_ula_prefix: String,
    pub p2p_deterministic_ula_subnet: Option<String>,
    pub p2p_link_local_prefix: Option<String>,
    pub bridged_lan_canary_ula_prefix: String,
    pub bridged_lan_policy_table: Option<u32>,
    pub bridged_lan_policy_priority: Option<u32>,
    #[serde(default)]
    pub bridged_lan_canary_endpoints: Vec<BridgedLanCanaryEndpoint>,
    #[serde(default)]
    pub shared_switch_subnets: Vec<SharedSwitchSubnet>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SharedSwitchSubnet {
    pub subnet: String,
    pub gateway_host: String,
    pub gateway_ipv4: String,
    pub role: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TopologyPathClass {
    HostPortControl,
    RequiredTwoHub,
    SingleHubChain,
    TransparentBridge,
    UnclassifiedPrefixOnly,
    Unknown,
}

impl TopologyPathClass {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::HostPortControl => "host_port_control",
            Self::RequiredTwoHub => "required_two_hub",
            Self::SingleHubChain => "single_hub_chain",
            Self::TransparentBridge => "transparent_bridge",
            Self::UnclassifiedPrefixOnly => "unclassified_prefix_only",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct Usb4PnpAncestryClassification {
    pub adapter_instance_id: String,
    pub pnp_ancestry: Vec<String>,
    pub root_router_id: Option<String>,
    pub pci_host_router_id: Option<String>,
    pub intermediate_dock_routers: Vec<String>,
    pub classified_by_full_ancestry: bool,
    pub topology_path_class: TopologyPathClass,
}

/// Classifies a Windows USB4 `PROT_USB4NET` adapter strictly by walking its full
/// `DEVPKEY_Device_Parent` PnP ancestry up to `USB4\ROOT_DEVICE_ROUTER` and `PCI\VEN_`.
/// Refuses to classify router topology from an `InstanceId` prefix alone (`pnp_ancestry.len() < 2`),
/// because `USB4\VEN_1D6B&DEV_00000004&PROT_USB4NET\...` and `USB4\VEN_045E&DEV_0000083F&PROT_USB4NET\...`
/// prefixes do not uniquely identify whether the adapter sits under `PID_5781` (TB5 dock root router)
/// or `PID_E333` (direct host port root router).
pub fn classify_usb4_pnp_ancestry(
    pnp_ancestry: &[String],
    dock_routers_on_host: &[String],
) -> Result<Usb4PnpAncestryClassification> {
    if pnp_ancestry.len() < 2 {
        let inst = pnp_ancestry.first().cloned().unwrap_or_default();
        anyhow::bail!(
            "Refusing to classify USB4 router topology from InstanceId prefix alone ('{inst}', pnp_ancestry len={}); full DEVPKEY_Device_Parent chain up to USB4\\ROOT_DEVICE_ROUTER and PCI\\VEN_ is required",
            pnp_ancestry.len()
        );
    }

    let adapter_instance_id = pnp_ancestry[0].clone();
    let mut root_router_id: Option<String> = None;
    let mut pci_host_router_id: Option<String> = None;
    let mut intermediate_dock_routers: Vec<String> = Vec::new();

    for ancestor in &pnp_ancestry[1..] {
        let upper = ancestor.trim().to_ascii_uppercase();
        if upper.starts_with("USB4\\ROOT_DEVICE_ROUTER") {
            if root_router_id.is_none() {
                root_router_id = Some(ancestor.trim().to_string());
            }
        } else if upper.starts_with("USB4\\VID_") {
            intermediate_dock_routers.push(ancestor.trim().to_string());
        } else if upper.starts_with("PCI\\VEN_") && pci_host_router_id.is_none() {
            pci_host_router_id = Some(ancestor.trim().to_string());
        }
    }

    let (Some(root_router), Some(pci_router)) = (root_router_id.clone(), pci_host_router_id.clone()) else {
        anyhow::bail!(
            "Incomplete USB4 PnP ancestry for '{}': missing USB4\\ROOT_DEVICE_ROUTER or PCI\\VEN_ host router ancestor in {:?}",
            adapter_instance_id,
            pnp_ancestry
        );
    };

    // On Windows USB4_MS_CM, a PROT_USB4NET PDO (e.g. USB4\...\8&36E6FB2D&0&3) and its
    // sibling dock router (e.g. USB4\VID_8087&PID_5786\8&36E6FB2D&0&1) share the same
    // parent root router and bus instance prefix (e.g. "8&36E6FB2D&0&").
    let adapter_bus_prefix = adapter_instance_id
        .rsplit_once('\\')
        .and_then(|(_, tail)| tail.rsplit_once('&').map(|(prefix, _)| prefix.to_ascii_uppercase()));

    for dock_router in dock_routers_on_host {
        let dock_trimmed = dock_router.trim();
        let dock_upper = dock_trimmed.to_ascii_uppercase();
        if !dock_upper.starts_with("USB4\\VID_") {
            continue;
        }
        let dock_bus_prefix = dock_trimmed
            .rsplit_once('\\')
            .and_then(|(_, tail)| tail.rsplit_once('&').map(|(prefix, _)| prefix.to_ascii_uppercase()));
        if adapter_bus_prefix.is_some()
            && adapter_bus_prefix == dock_bus_prefix
            && !intermediate_dock_routers
                .iter()
                .any(|d| d.eq_ignore_ascii_case(dock_trimmed))
        {
            intermediate_dock_routers.push(dock_trimmed.to_string());
        }
    }

    let topology_path_class = if intermediate_dock_routers.is_empty() {
        TopologyPathClass::HostPortControl
    } else if intermediate_dock_routers.len() >= 2 {
        TopologyPathClass::RequiredTwoHub
    } else {
        TopologyPathClass::SingleHubChain
    };

    Ok(Usb4PnpAncestryClassification {
        adapter_instance_id,
        pnp_ancestry: pnp_ancestry.to_vec(),
        root_router_id: Some(root_router),
        pci_host_router_id: Some(pci_router),
        intermediate_dock_routers,
        classified_by_full_ancestry: true,
        topology_path_class,
    })
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TopologyLinkSpec {
    pub link_id: String,
    pub source_host: String,
    pub source_interface: String,
    pub source_hub_model: Option<String>,
    pub source_hub_id: Option<String>,
    pub target_host: String,
    pub target_interface: String,
    pub target_hub_model: Option<String>,
    pub target_hub_id: Option<String>,
    pub link_intent: String,
    pub bridge_domain: Option<String>,
    #[serde(default)]
    pub l3_subnets: Vec<String>,
    #[serde(default)]
    pub lifecycle_state_hint: Option<Usb4LifecycleState>,
    #[serde(default)]
    pub always_on_transit_capable: Option<bool>,
    #[serde(default)]
    pub preserve_existing_pair: Option<bool>,
    #[serde(default)]
    pub preserve_bridge_custody: Option<bool>,
    #[serde(default)]
    pub downstream_link_status: Option<String>,
    #[serde(default, alias = "windowsXDomainPresent")]
    pub windows_xdomain_present: Option<bool>,
    #[serde(default)]
    pub required_topology_class: Option<TopologyPathClass>,
    #[serde(default)]
    pub observed_topology_class: Option<TopologyPathClass>,
    #[serde(default)]
    pub qualification_scope: Option<String>,
    #[serde(default)]
    pub required_topology_qualified: Option<bool>,
    #[serde(default)]
    pub expected_local_root_router_id: Option<String>,
    #[serde(default)]
    pub expected_local_dock_router_id: Option<String>,
    #[serde(default, alias = "local_root_router_fw")]
    pub local_root_router_fw: Option<String>,
    #[serde(default, alias = "dock_model")]
    pub dock_model: Option<String>,
    #[serde(default, alias = "dock_serial")]
    pub dock_serial: Option<String>,
    #[serde(default, alias = "dock_status")]
    pub dock_status: Option<String>,
    #[serde(default, alias = "dock_fw_package")]
    pub dock_fw_package: Option<String>,
    #[serde(default, alias = "dock_fw_target")]
    pub dock_fw_target: Option<String>,
    #[serde(default, alias = "dock_pd_fw")]
    pub dock_pd_fw: Option<String>,
    #[serde(default, alias = "dock_pd_fw_target")]
    pub dock_pd_fw_target: Option<String>,
    #[serde(default, alias = "dock_tbt5_nvm")]
    pub dock_tbt5_nvm: Option<String>,
    #[serde(default, alias = "dock_tbt5_nvm_target")]
    pub dock_tbt5_nvm_target: Option<String>,
    #[serde(default, alias = "dock_dmc_fw")]
    pub dock_dmc_fw: Option<String>,
    #[serde(default, alias = "dock_dmc_fw_target")]
    pub dock_dmc_fw_target: Option<String>,
    #[serde(default, alias = "dock_dp_fw")]
    pub dock_dp_fw: Option<String>,
    #[serde(default, alias = "dock_dp_fw_target")]
    pub dock_dp_fw_target: Option<String>,
    #[serde(default, alias = "dock_usb3_fw")]
    pub dock_usb3_fw: Option<String>,
    #[serde(default, alias = "dock_usb3_fw_target")]
    pub dock_usb3_fw_target: Option<String>,
    #[serde(default)]
    pub windows_reported_link_speed_bps: Option<u64>,
    #[serde(default)]
    pub link_speed_is_nominal_driver_display: Option<bool>,
    #[serde(default)]
    pub link_speed_is_hardware_maximum: Option<bool>,
    #[serde(default)]
    pub measured_payload_gbps_samples: Vec<f64>,
    #[serde(default)]
    pub expected_peer_macs: std::collections::BTreeMap<String, String>,
    #[serde(default)]
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BridgedLanCanaryEndpoint {
    pub host: String,
    pub interface: String,
    pub ula_address: String,
    pub role: String,
    pub policy_table: Option<u32>,
    pub policy_priority: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SfpSwitchTopology {
    pub host: String,
    pub namespace: String,
    pub bridge: String,
    pub state_dir: String,
    pub extension_state_dir: Option<String>,
    pub observe_state_dir: Option<String>,
    pub enrollment_path: Option<String>,
    pub usb4_enrollment_path: Option<String>,
    #[serde(default)]
    pub sfp_ports: Vec<SfpPortSpec>,
    #[serde(default)]
    pub usb4_extensions: Vec<Usb4BridgeExtensionSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SfpPortSpec {
    pub name: String,
    pub pci: String,
    pub mac: String,
    pub vendor: String,
    pub device: String,
    pub driver: String,
    pub role: String,
    pub connected_peer: Option<String>,
    pub connected_peer_mac: Option<String>,
    pub connected_peer_ipv4: Option<String>,
    pub speed_gbps: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Usb4BridgeExtensionSpec {
    pub interface: String,
    pub root_veth: String,
    pub bridge_veth: String,
    pub sysfs_path: String,
    pub peer_uuid: String,
    pub peer_name: String,
    pub driver: String,
    pub control_subnet: String,
    pub local_control_ipv4: String,
    pub peer_control_ipv4: String,
    pub bridged_lan_ipv4: Option<String>,
}

impl PeerRegistryFile {
    pub fn normalize_and_validate(mut self) -> Result<Self> {
        if self.fleet_peers.is_empty() {
            if let Some(serde_json::Value::Array(ref arr)) = self.peers {
                let parsed: Vec<PeerRegistryEntry> = serde_json::from_value(serde_json::Value::Array(arr.clone()))
                    .context("Failed to parse legacy 'peers' array into PeerRegistryEntry list")?;
                self.fleet_peers = parsed;
            }
        }
        if self.usb4_lifecycle_policy.is_none() && self.lifecycle_policy.is_some() {
            self.usb4_lifecycle_policy = self.lifecycle_policy.clone();
        } else if self.lifecycle_policy.is_none() && self.usb4_lifecycle_policy.is_some() {
            self.lifecycle_policy = self.usb4_lifecycle_policy.clone();
        }
        validate_peer_registry(&self)?;
        Ok(self)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PeerRegistryEntry {
    pub name: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub os_family: Option<String>,
    pub node_id_hex: Option<String>,
    pub short_link_local: Option<String>,
    pub short_ula: Option<String>,
    pub tb_host_alias: Option<String>,
    pub ssh_port: Option<u16>,
    pub ssh_user: Option<String>,
    pub win_rm_port: Option<u16>,
    #[serde(default)]
    pub lan_addresses: Vec<String>,
    #[serde(default)]
    pub default_shares: Vec<String>,
    /// The `known_hosts` name the peer's SSH host key is stored under, when it is not the peer name. `connect` uses
    /// it verbatim and `ssh-config` writes it as `HostKeyAlias`, so both look for the same key. For a peer whose
    /// port-22 and other-port servers differ: `[example-server.example.test]:31415`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_key_alias: Option<String>,
    /// The path classes `connect` may use to reach this peer, when `--path` does not say: any of `usb4`, `lan`
    /// and `tailnet`. Absent means all. `ssh-config` writes no alias or relay for a class left out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paths: Option<Vec<PathClass>>,
}

impl PeerRegistryEntry {
    /// The name the peer's host key is pinned under: `hostKeyAlias`, else the lower-cased peer name.
    #[must_use]
    pub fn key_name(&self) -> String {
        self.host_key_alias
            .clone()
            .unwrap_or_else(|| self.name.to_ascii_lowercase())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "PascalCase")]
pub struct PairwiseIpv4Contract {
    pub pair_key: String,
    pub subnet_prefix: String,
    pub prefix_length: u8,
    pub local_ipv4_address: String,
    pub peer_ipv4_address: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct ThunderboltPeerIdentity {
    pub computer_name: String,
    pub input_name: String,
    pub os_family: String,
    pub is_known_fleet_peer: bool,
    pub node_token_hextets: String,
    pub deterministic_link_local: String,
    pub deterministic_ula: String,
    pub short_link_local: Option<String>,
    pub short_ula: Option<String>,
    pub primary_link_local: String,
    pub primary_ula: String,
    pub all_link_local_addresses: Vec<String>,
    pub all_ula_addresses: Vec<String>,
    pub tb_host_alias: String,
    pub ssh_port: u16,
    pub ssh_user: String,
    pub win_rm_port: u16,
    pub lan_addresses: Vec<String>,
    pub default_shares: Vec<String>,
    pub peer_computer_name: Option<String>,
    pub pairwise_ipv4: Option<PairwiseIpv4Contract>,
    pub registry_path: Option<String>,
    /// The pairwise IPv4 pool this identity's registry assigns (`pairwiseIpv4Pool`), so every consumer derives
    /// link addresses from the same pool as the identity.
    #[serde(default = "builtin_pool_text")]
    pub pairwise_ipv4_pool: String,
}

fn builtin_pool_text() -> String {
    PairwisePool::builtin().to_string()
}

impl ThunderboltPeerIdentity {
    /// The pool this identity derives pairwise links from; the built-in pool when the text is unusable.
    #[must_use]
    pub fn pool(&self) -> PairwisePool {
        PairwisePool::parse(&self.pairwise_ipv4_pool).unwrap_or_default()
    }
}

pub fn parse_ipv6_cidr(cidr: &str) -> Result<(Ipv6Addr, u8)> {
    let (ip_str, prefix_str) = cidr
        .split_once('/')
        .ok_or_else(|| anyhow::anyhow!("Invalid IPv6 CIDR '{cidr}': missing '/prefix'"))?;
    let ip: Ipv6Addr = ip_str
        .trim()
        .parse()
        .with_context(|| format!("Invalid IPv6 address in CIDR '{cidr}'"))?;
    let prefix_len: u8 = prefix_str
        .trim()
        .parse()
        .with_context(|| format!("Invalid prefix length in IPv6 CIDR '{cidr}'"))?;
    if prefix_len == 0 || prefix_len > 128 {
        anyhow::bail!("Invalid IPv6 prefix length {prefix_len} in '{cidr}'");
    }
    Ok((ip, prefix_len))
}

fn ipv6_mask(prefix_len: u8) -> u128 {
    if prefix_len == 0 {
        0
    } else if prefix_len >= 128 {
        u128::MAX
    } else {
        u128::MAX << (128 - u32::from(prefix_len))
    }
}

pub fn ipv6_cidr_overlaps(a: (Ipv6Addr, u8), b: (Ipv6Addr, u8)) -> bool {
    let min_prefix = a.1.min(b.1);
    let mask = ipv6_mask(min_prefix);
    (u128::from(a.0) & mask) == (u128::from(b.0) & mask)
}

pub fn ipv6_in_subnet(addr: Ipv6Addr, subnet: (Ipv6Addr, u8)) -> bool {
    let mask = ipv6_mask(subnet.1);
    (u128::from(addr) & mask) == (u128::from(subnet.0) & mask)
}

pub fn parse_ipv4_cidr(cidr: &str) -> Result<(Ipv4Addr, u8)> {
    let (ip_str, prefix_str) = cidr
        .split_once('/')
        .ok_or_else(|| anyhow::anyhow!("Invalid IPv4 CIDR '{cidr}': missing '/prefix'"))?;
    let ip: Ipv4Addr = ip_str
        .trim()
        .parse()
        .with_context(|| format!("Invalid IPv4 address in CIDR '{cidr}'"))?;
    let prefix_len: u8 = prefix_str
        .trim()
        .parse()
        .with_context(|| format!("Invalid prefix length in IPv4 CIDR '{cidr}'"))?;
    if prefix_len == 0 || prefix_len > 32 {
        anyhow::bail!("Invalid IPv4 prefix length {prefix_len} in '{cidr}'");
    }
    Ok((ip, prefix_len))
}

fn ipv4_mask(prefix_len: u8) -> u32 {
    if prefix_len == 0 {
        0
    } else if prefix_len >= 32 {
        u32::MAX
    } else {
        u32::MAX << (32 - u32::from(prefix_len))
    }
}

pub fn ipv4_cidr_overlaps(a: (Ipv4Addr, u8), b: (Ipv4Addr, u8)) -> bool {
    let min_prefix = a.1.min(b.1);
    let mask = ipv4_mask(min_prefix);
    (u32::from(a.0) & mask) == (u32::from(b.0) & mask)
}

// trace: PENDING-FABRIC-F09 [pending-tpm-intake]
pub fn detect_l2_bridge_cycles(links: &[TopologyLinkSpec]) -> Result<()> {
    let mut parent: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    fn find(parent: &mut std::collections::HashMap<String, String>, node: &str) -> String {
        let p = parent
            .entry(node.to_string())
            .or_insert_with(|| node.to_string())
            .clone();
        if p == node {
            return p;
        }
        let root = find(parent, &p);
        parent.insert(node.to_string(), root.clone());
        root
    }

    for link in links {
        if link.link_intent != "transparent-bridge" {
            continue;
        }
        let src_host = link.source_host.trim().to_ascii_lowercase();
        let src_if = link.source_interface.trim();
        let dst_host = link.target_host.trim().to_ascii_lowercase();
        let dst_if = link.target_interface.trim();
        if src_host.is_empty() || src_if.is_empty() || dst_host.is_empty() || dst_if.is_empty() {
            anyhow::bail!(
                "transparent-bridge link '{}' has empty sourceHost, sourceInterface, targetHost, or targetInterface",
                link.link_id
            );
        }
        if src_host == dst_host {
            anyhow::bail!(
                "transparent-bridge link '{}' cannot connect host '{}' to itself",
                link.link_id,
                link.source_host
            );
        }
        let domain = link
            .bridge_domain
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "transparent-bridge link '{}' must specify a non-empty bridgeDomain",
                    link.link_id
                )
            })?
            .to_ascii_lowercase();
        let u = format!("{domain}::{src_host}");
        let v = format!("{domain}::{dst_host}");
        let ru = find(&mut parent, &u);
        let rv = find(&mut parent, &v);
        if ru == rv {
            anyhow::bail!(
                "L2 transparent-bridge cycle detected in topologyLinks involving link '{}' between '{}' and '{}' in bridgeDomain '{}' (parallel links must use routed-p2p)",
                link.link_id,
                link.source_host,
                link.target_host,
                domain
            );
        }
        parent.insert(ru, rv);
    }
    Ok(())
}

/// Checks a registry `ulaPrefix`: exactly three hextets of one to four hex digits, inside `fd00::/8`.
///
/// The prefix decides which `/128` routes PC-AI treats as its own and may withdraw, so a short or non-ULA value
/// (which would claim a wider part of the host's routing table) is refused rather than trusted.
///
/// # Errors
///
/// Returns an error describing the first rule the value breaks.
///
/// # Examples
///
/// ```
/// use pcai_tb::identity::validate_ula_prefix;
///
/// assert!(validate_ula_prefix("fd00:db8:1").is_ok());
/// assert!(validate_ula_prefix("fd00:db8").is_err());
/// assert!(validate_ula_prefix("2001:db8:1").is_err());
/// ```
pub fn validate_ula_prefix(prefix: &str) -> Result<()> {
    let hextets: Vec<&str> = prefix.split(':').collect();
    anyhow::ensure!(
        hextets.len() == 3
            && hextets
                .iter()
                .all(|h| (1..=4).contains(&h.len()) && h.bytes().all(|b| b.is_ascii_hexdigit())),
        "ulaPrefix '{prefix}' must be exactly three hextets such as fd00:1234:5678"
    );
    let first = u16::from_str_radix(hextets[0], 16)?;
    anyhow::ensure!(first & 0xff00 == 0xfd00, "ulaPrefix '{prefix}' must be inside fd00::/8");
    Ok(())
}

/// Whether a registry `hostKeyAlias` can be written into an ssh config unquoted and reach ssh unchanged.
fn is_plain_host_key_alias(alias: &str) -> bool {
    (1..=255).contains(&alias.len())
        && !alias.starts_with('-')
        && alias.chars().all(|c| c.is_ascii_alphanumeric() || ".-_[]:".contains(c))
}

pub fn validate_peer_registry(reg: &PeerRegistryFile) -> Result<()> {
    match &reg.schema_version {
        Some(serde_json::Value::Number(n)) if n.as_u64() == Some(1) => {}
        Some(serde_json::Value::String(s)) if s == "1" || s == "1.0.0" => {}
        Some(other) => {
            anyhow::bail!("Unsupported thunderbolt-peers.json schemaVersion: {other}");
        }
        None => {
            anyhow::bail!("Missing schemaVersion in thunderbolt-peers.json");
        }
    }

    // Validate the prefix every derivation will use (top-level, else legacy `ipam.ulaPrefix`, else the default), not
    // only the top-level key: a bad legacy value would otherwise load and produce non-ULA addresses.
    validate_ula_prefix(&registry_ula_prefix(Some(reg)))?;
    registry_pairwise_pool(Some(reg))?;

    // `ssh-config` writes this after `HostKeyAlias`, so only characters that ssh reads as they stand are allowed.
    for peer in &reg.fleet_peers {
        if let Some(alias) = &peer.host_key_alias {
            anyhow::ensure!(
                is_plain_host_key_alias(alias),
                "fleetPeers '{}': hostKeyAlias must be 1 to 255 of letters, digits and . - _ [ ] : and not start with -",
                peer.name
            );
        }
    }

    for peer in &reg.fleet_peers {
        anyhow::ensure!(
            peer.paths.as_ref().is_none_or(|p| !p.is_empty()),
            "fleetPeers '{}': paths must name at least one of usb4, lan and tailnet, or be left out",
            peer.name
        );
    }

    // Validate Linux /30 profile dictionary if present as an object
    if let Some(serde_json::Value::Object(ref map)) = reg.peers {
        let mut seen_subnets = HashSet::new();
        for (peer_key, val) in map {
            let local_str = val
                .get("localAddress")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("peers.{peer_key} missing localAddress"))?;
            let peer_str = val
                .get("peerAddress")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("peers.{peer_key} missing peerAddress"))?;
            let prefix_len = val
                .get("prefixLength")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| anyhow::anyhow!("peers.{peer_key} missing prefixLength"))?;
            if prefix_len != 30 {
                anyhow::bail!("peers.{peer_key} must use prefixLength 30, got {prefix_len}");
            }
            let local_ip: Ipv4Addr = local_str
                .parse()
                .with_context(|| format!("peers.{peer_key} invalid localAddress '{local_str}'"))?;
            let peer_ip: Ipv4Addr = peer_str
                .parse()
                .with_context(|| format!("peers.{peer_key} invalid peerAddress '{peer_str}'"))?;
            if local_ip == peer_ip {
                anyhow::bail!("peers.{peer_key} localAddress and peerAddress cannot be identical ({local_ip})");
            }
            let mask: u32 = !0u32 << (32 - prefix_len as u32);
            let net_local = u32::from(local_ip) & mask;
            let net_peer = u32::from(peer_ip) & mask;
            if net_local != net_peer {
                anyhow::bail!(
                    "peers.{peer_key} localAddress ({local_ip}) and peerAddress ({peer_ip}) are not in the same /30 subnet"
                );
            }
            if !seen_subnets.insert(net_local) {
                anyhow::bail!(
                    "peers.{peer_key} /30 subnet ({}) overlaps with another peer profile",
                    Ipv4Addr::from(net_local)
                );
            }
        }
    }

    let mut seen_names = HashSet::new();
    let mut seen_aliases = HashSet::new();
    let mut seen_short_lla = HashSet::new();
    let mut seen_short_ula = HashSet::new();
    let mut seen_tb_aliases = HashSet::new();
    let mut seen_lan_ips = HashSet::new();

    for entry in &reg.fleet_peers {
        let canon = entry.name.trim().to_ascii_lowercase();
        if canon.is_empty() {
            anyhow::bail!("fleetPeers entry has an empty name");
        }
        if !seen_names.insert(canon.clone()) {
            anyhow::bail!("Duplicate peer name '{}' in thunderbolt-peers.json", entry.name);
        }
        if !seen_aliases.insert(canon.clone()) {
            anyhow::bail!(
                "Peer name '{}' collides with an alias of another host in thunderbolt-peers.json",
                entry.name
            );
        }

        for alias in &entry.aliases {
            let clean_alias = alias.trim().to_ascii_lowercase();
            if clean_alias.is_empty() {
                anyhow::bail!("Empty alias on peer '{}'", entry.name);
            }
            if !seen_aliases.insert(clean_alias.clone()) {
                anyhow::bail!(
                    "Duplicate alias '{}' on peer '{}' in thunderbolt-peers.json",
                    alias,
                    entry.name
                );
            }
            let stripped = strip_domain_suffixes(alias);
            if stripped != canon && seen_names.contains(&stripped) {
                anyhow::bail!(
                    "Alias '{}' on peer '{}' collides with canonical peer '{}'",
                    alias,
                    entry.name,
                    stripped
                );
            }
        }

        if let Some(ref lla) = entry.short_link_local {
            let parsed: Ipv6Addr = lla
                .parse()
                .with_context(|| format!("Invalid shortLinkLocal '{lla}' on peer '{}'", entry.name))?;
            if (parsed.segments()[0] & 0xffc0) != 0xfe80 {
                anyhow::bail!("shortLinkLocal '{lla}' on peer '{}' is not in fe80::/10", entry.name);
            }
            if !seen_short_lla.insert(parsed) {
                anyhow::bail!(
                    "Duplicate shortLinkLocal '{lla}' on peer '{}' in thunderbolt-peers.json",
                    entry.name
                );
            }
        }

        if let Some(ref ula) = entry.short_ula {
            let parsed: Ipv6Addr = ula
                .parse()
                .with_context(|| format!("Invalid shortUla '{ula}' on peer '{}'", entry.name))?;
            if (parsed.segments()[0] & 0xfe00) != 0xfc00 {
                anyhow::bail!("shortUla '{ula}' on peer '{}' is not in fc00::/7", entry.name);
            }
            if !seen_short_ula.insert(parsed) {
                anyhow::bail!(
                    "Duplicate shortUla '{ula}' on peer '{}' in thunderbolt-peers.json",
                    entry.name
                );
            }
        }

        if let Some(ref tb_alias) = entry.tb_host_alias {
            let lower_tb = tb_alias.trim().to_ascii_lowercase();
            if lower_tb.is_empty() || !seen_tb_aliases.insert(lower_tb) {
                anyhow::bail!("Duplicate or empty tbHostAlias '{}' on peer '{}'", tb_alias, entry.name);
            }
        }

        for lan_ip in &entry.lan_addresses {
            let parsed: IpAddr = lan_ip
                .parse()
                .with_context(|| format!("Invalid LAN/Tailscale IP '{lan_ip}' on peer '{}'", entry.name))?;
            if !seen_lan_ips.insert(parsed) {
                anyhow::bail!(
                    "Duplicate LAN/Tailscale IP '{lan_ip}' assigned to peer '{}' (already assigned to another host)",
                    entry.name
                );
            }
        }
    }

    if let Some(ref ipam) = reg.ipam_allocations {
        let p2p_ula = parse_ipv6_cidr(&ipam.p2p_thunderbolt_ula_prefix)
            .context("ipamAllocations.p2pThunderboltUlaPrefix invalid")?;
        if (p2p_ula.0.segments()[0] & 0xfe00) != 0xfc00 {
            anyhow::bail!(
                "ipamAllocations.p2pThunderboltUlaPrefix '{}' is not in fc00::/7",
                ipam.p2p_thunderbolt_ula_prefix
            );
        }

        let canary_ula = parse_ipv6_cidr(&ipam.bridged_lan_canary_ula_prefix)
            .context("ipamAllocations.bridgedLanCanaryUlaPrefix invalid")?;
        if (canary_ula.0.segments()[0] & 0xfe00) != 0xfc00 {
            anyhow::bail!(
                "ipamAllocations.bridgedLanCanaryUlaPrefix '{}' is not in fc00::/7",
                ipam.bridged_lan_canary_ula_prefix
            );
        }

        if ipv6_cidr_overlaps(p2p_ula, canary_ula) {
            anyhow::bail!(
                "ipamAllocations ULA prefixes overlap: p2pThunderboltUlaPrefix '{}' overlaps with bridgedLanCanaryUlaPrefix '{}'",
                ipam.p2p_thunderbolt_ula_prefix,
                ipam.bridged_lan_canary_ula_prefix
            );
        }

        if let Some(table) = ipam.bridged_lan_policy_table {
            if table == 0 || table > 65535 || matches!(table, 253..=255) {
                anyhow::bail!(
                    "ipamAllocations.bridgedLanPolicyTable {table} is invalid or collides with reserved Linux routing tables (253..=255)"
                );
            }
        }

        let mut seen_canary_ips = HashSet::new();
        for ep in &ipam.bridged_lan_canary_endpoints {
            if ep.host.trim().is_empty() || ep.interface.trim().is_empty() || ep.role.trim().is_empty() {
                anyhow::bail!("ipamAllocations.bridgedLanCanaryEndpoints entry has empty host, interface, or role");
            }
            let (ep_ip, ep_prefix) = parse_ipv6_cidr(&ep.ula_address).with_context(|| {
                format!(
                    "Invalid bridgedLanCanaryEndpoints ulaAddress '{}' on {}:{}",
                    ep.ula_address, ep.host, ep.interface
                )
            })?;
            if ep_prefix != canary_ula.1 || !ipv6_in_subnet(ep_ip, canary_ula) {
                anyhow::bail!(
                    "bridgedLanCanaryEndpoints ulaAddress '{}' on {}:{} does not belong to bridgedLanCanaryUlaPrefix '{}'",
                    ep.ula_address,
                    ep.host,
                    ep.interface,
                    ipam.bridged_lan_canary_ula_prefix
                );
            }
            if !seen_canary_ips.insert(ep_ip) || seen_short_ula.contains(&ep_ip) {
                anyhow::bail!(
                    "Duplicate or colliding canary ULA address '{}' on {}:{}",
                    ep.ula_address,
                    ep.host,
                    ep.interface
                );
            }
            if let Some(table) = ep.policy_table {
                if table == 0 || table > 65535 || matches!(table, 253..=255) {
                    anyhow::bail!(
                        "bridgedLanCanaryEndpoints policyTable {table} on {}:{} is invalid or reserved",
                        ep.host,
                        ep.interface
                    );
                }
            }
        }

        let mut parsed_shared_subnets: Vec<(String, (Ipv4Addr, u8))> = Vec::new();
        for sub in &ipam.shared_switch_subnets {
            if sub.gateway_host.trim().is_empty() || sub.role.trim().is_empty() {
                anyhow::bail!("ipamAllocations.sharedSwitchSubnets entry has empty gatewayHost or role");
            }
            let parsed_cidr = parse_ipv4_cidr(&sub.subnet)
                .with_context(|| format!("Invalid sharedSwitchSubnets subnet '{}'", sub.subnet))?;
            let _: Ipv4Addr = sub
                .gateway_ipv4
                .trim()
                .parse()
                .with_context(|| format!("Invalid sharedSwitchSubnets gatewayIpv4 '{}'", sub.gateway_ipv4))?;
            for (prev_raw, prev_cidr) in &parsed_shared_subnets {
                if ipv4_cidr_overlaps(*prev_cidr, parsed_cidr) {
                    anyhow::bail!(
                        "ipamAllocations.sharedSwitchSubnets '{}' overlaps with '{}'",
                        sub.subnet,
                        prev_raw
                    );
                }
            }
            parsed_shared_subnets.push((sub.subnet.clone(), parsed_cidr));
        }
    }

    for topo in &reg.sfp_switch_topologies {
        if topo.host.trim().is_empty()
            || topo.namespace.trim().is_empty()
            || topo.bridge.trim().is_empty()
            || topo.state_dir.trim().is_empty()
        {
            anyhow::bail!("sfpSwitchTopologies entry has empty host, namespace, bridge, or stateDir");
        }
        let mut seen_port_names = HashSet::new();
        let mut seen_port_pcis = HashSet::new();
        let mut seen_port_macs = HashSet::new();
        for port in &topo.sfp_ports {
            let name = port.name.trim();
            let pci = port.pci.trim().to_ascii_lowercase();
            let mac = port.mac.trim().to_ascii_lowercase();
            if name.is_empty() || pci.is_empty() || mac.is_empty() {
                anyhow::bail!("sfpPorts entry on host '{}' has empty name, pci, or mac", topo.host);
            }
            if !seen_port_names.insert(name.to_string()) {
                anyhow::bail!("Duplicate SFP+ port name '{name}' on host '{}'", topo.host);
            }
            if !seen_port_pcis.insert(pci.clone()) {
                anyhow::bail!("Duplicate SFP+ port PCI '{pci}' on host '{}'", topo.host);
            }
            if !seen_port_macs.insert(mac.clone()) {
                anyhow::bail!("Duplicate SFP+ port MAC '{mac}' on host '{}'", topo.host);
            }
            if let Some(ref peer_ip) = port.connected_peer_ipv4 {
                let _: Ipv4Addr = peer_ip.parse().with_context(|| {
                    format!(
                        "Invalid connectedPeerIpv4 '{peer_ip}' on SFP+ port '{name}' ({})",
                        topo.host
                    )
                })?;
            }
        }

        let mut seen_ext_ifaces = HashSet::new();
        for ext in &topo.usb4_extensions {
            let iface = ext.interface.trim();
            let root_veth = ext.root_veth.trim();
            let bridge_veth = ext.bridge_veth.trim();
            if iface.is_empty()
                || root_veth.is_empty()
                || bridge_veth.is_empty()
                || ext.sysfs_path.trim().is_empty()
                || ext.peer_uuid.trim().is_empty()
            {
                anyhow::bail!(
                    "usb4Extensions entry on host '{}' has empty interface, veth, sysfsPath, or peerUuid",
                    topo.host
                );
            }
            if iface == root_veth || iface == bridge_veth || root_veth == bridge_veth {
                anyhow::bail!(
                    "usb4Extensions on host '{}' must use distinct names for interface ('{iface}'), rootVeth ('{root_veth}'), and bridgeVeth ('{bridge_veth}')",
                    topo.host
                );
            }
            for n in [iface, root_veth, bridge_veth] {
                if !seen_ext_ifaces.insert(n.to_string()) || seen_port_names.contains(n) {
                    anyhow::bail!(
                        "Duplicate or colliding interface/veth name '{n}' in sfpSwitchTopologies on host '{}'",
                        topo.host
                    );
                }
            }
            let local_ip: Ipv4Addr = ext
                .local_control_ipv4
                .parse()
                .with_context(|| format!("Invalid localControlIpv4 '{}' on {iface}", ext.local_control_ipv4))?;
            let peer_ip: Ipv4Addr = ext
                .peer_control_ipv4
                .parse()
                .with_context(|| format!("Invalid peerControlIpv4 '{}' on {iface}", ext.peer_control_ipv4))?;
            if local_ip == peer_ip {
                anyhow::bail!("usb4Extensions '{iface}' localControlIpv4 and peerControlIpv4 cannot be identical");
            }
            let mask: u32 = !0u32 << 2;
            if (u32::from(local_ip) & mask) != (u32::from(peer_ip) & mask) {
                anyhow::bail!(
                    "usb4Extensions '{iface}' localControlIpv4 ({local_ip}) and peerControlIpv4 ({peer_ip}) are not in the same /30 subnet"
                );
            }
        }
    }

    if let Some(policy) = reg.usb4_lifecycle_policy.as_ref().or(reg.lifecycle_policy.as_ref()) {
        if policy.default_evidence_ttl_seconds == 0 || policy.default_evidence_ttl_seconds > 86_400 {
            anyhow::bail!(
                "usb4LifecyclePolicy.defaultEvidenceTtlSeconds must be between 1 and 86400 (got {})",
                policy.default_evidence_ttl_seconds
            );
        }
        if policy.route_ttl_seconds == 0 || policy.route_ttl_seconds > 86_400 {
            anyhow::bail!(
                "usb4LifecyclePolicy.route_ttl_seconds must be between 1 and 86400 (got {})",
                policy.route_ttl_seconds
            );
        }
        if policy.bounded_resume_reprobe_max_attempts == 0 || policy.bounded_resume_reprobe_max_attempts > 10 {
            anyhow::bail!(
                "usb4LifecyclePolicy.boundedResumeReprobeMaxAttempts must be between 1 and 10 (got {})",
                policy.bounded_resume_reprobe_max_attempts
            );
        }
        if policy.bounded_resume_reprobe_timeout_ms == 0
            || policy.bounded_resume_total_budget_ms < policy.bounded_resume_reprobe_timeout_ms
        {
            anyhow::bail!(
                "usb4LifecyclePolicy boundedResumeReprobeTimeoutMs ({}) / boundedResumeTotalBudgetMs ({}) invalid",
                policy.bounded_resume_reprobe_timeout_ms,
                policy.bounded_resume_total_budget_ms
            );
        }
        if policy.allow_always_on_transit_claim_when_selective_suspend {
            anyhow::bail!(
                "usb4LifecyclePolicy.allowAlwaysOnTransitClaimWhenSelectiveSuspend must be false (SelectiveSuspend/Unsupported wake prohibits always-on transit claim)"
            );
        }
    }

    let mut seen_link_ids = HashSet::new();
    for link in &reg.topology_links {
        let id = link.link_id.trim();
        let src = link.source_host.trim();
        let dst = link.target_host.trim();
        let src_if = link.source_interface.trim();
        let dst_if = link.target_interface.trim();
        if id.is_empty() || src.is_empty() || dst.is_empty() || src_if.is_empty() || dst_if.is_empty() {
            anyhow::bail!("topologyLinks entry has empty linkId, sourceHost, targetHost, or interface");
        }
        if !seen_link_ids.insert(id.to_ascii_lowercase()) {
            anyhow::bail!("Duplicate topologyLinks linkId '{id}'");
        }
        if src.eq_ignore_ascii_case(dst) {
            anyhow::bail!("topologyLinks '{id}' cannot connect host '{src}' to itself");
        }
        match link.link_intent.as_str() {
            "transparent-bridge" => {
                let dom = link.bridge_domain.as_deref().unwrap_or("").trim();
                if dom.is_empty() {
                    anyhow::bail!(
                        "topologyLinks '{id}' with linkIntent 'transparent-bridge' must specify a non-empty bridgeDomain"
                    );
                }
            }
            "routed-p2p" | "isolated-fabric" => {
                if link.bridge_domain.is_some() {
                    anyhow::bail!(
                        "topologyLinks '{id}' with linkIntent '{}' must have bridgeDomain: null (cannot join L2 bridge)",
                        link.link_intent
                    );
                }
            }
            other => {
                anyhow::bail!(
                    "Unsupported topologyLinks linkIntent '{other}' on '{id}'; expected transparent-bridge, routed-p2p, or isolated-fabric"
                );
            }
        }
        let link_none = link
            .downstream_link_status
            .as_deref()
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("none") || s.trim().eq_ignore_ascii_case("down"));
        let xdomain_absent = link.windows_xdomain_present == Some(false);
        if link_none || xdomain_absent {
            if link.lifecycle_state_hint == Some(Usb4LifecycleState::Ready) {
                anyhow::bail!(
                    "topologyLinks '{id}' cannot claim lifecycleStateHint='ready' when downstreamLinkStatus={:?} or windowsXDomainPresent={:?}",
                    link.downstream_link_status,
                    link.windows_xdomain_present
                );
            }
            if link.always_on_transit_capable == Some(true) {
                anyhow::bail!(
                    "topologyLinks '{id}' cannot claim alwaysOnTransitCapable=true when downstreamLinkStatus={:?} or windowsXDomainPresent={:?}",
                    link.downstream_link_status,
                    link.windows_xdomain_present
                );
            }
            if link.required_topology_qualified == Some(true) {
                anyhow::bail!(
                    "topologyLinks '{id}' cannot claim requiredTopologyQualified=true when downstreamLinkStatus={:?} or windowsXDomainPresent={:?} (no observed XDomain = no link admission)",
                    link.downstream_link_status,
                    link.windows_xdomain_present
                );
            }
        }
        if link.required_topology_class == Some(TopologyPathClass::RequiredTwoHub)
            && link.observed_topology_class == Some(TopologyPathClass::HostPortControl)
            && link.required_topology_qualified == Some(true)
        {
            anyhow::bail!(
                "topologyLinks '{id}' cannot claim requiredTopologyQualified=true when requiredTopologyClass='required_two_hub' but observedTopologyClass='host_port_control' (host-port control only qualifies cable/port, not two-hub inter-dock path)"
            );
        }
        if link.windows_reported_link_speed_bps == Some(20_000_000_000)
            && link.link_speed_is_hardware_maximum == Some(true)
        {
            anyhow::bail!(
                "topologyLinks '{id}' cannot claim linkSpeedIsHardwareMaximum=true for Windows nominal 20 Gbps (20000000000 bps) usb4net.sys driver display"
            );
        }
    }
    detect_l2_bridge_cycles(&reg.topology_links)?;

    Ok(())
}

pub fn local_hostname() -> String {
    select_hostname([
        env::var("COMPUTERNAME").ok(),
        env::var("HOSTNAME").ok(),
        operating_system_hostname(),
    ])
}

fn select_hostname(candidates: impl IntoIterator<Item = Option<String>>) -> String {
    candidates
        .into_iter()
        .flatten()
        .map(|name| name.trim().to_string())
        .find(|name| !name.is_empty())
        .unwrap_or_else(|| "unknown-host".to_string())
}

#[cfg(test)]
mod hostname_tests {
    use super::select_hostname;

    // Protects headless host naming; detects whitespace taking precedence over
    // a real name or changing environment precedence. Needs no OS/env mutation;
    // breadcrumb: local_hostname and select_hostname.
    #[test]
    fn hostname_selection_skips_blanks_and_preserves_precedence() {
        assert_eq!(
            select_hostname([Some(" primary ".into()), Some("secondary".into()), Some("os".into())]),
            "primary"
        );
        assert_eq!(
            select_hostname([Some(" \n".into()), Some("secondary".into()), Some("os".into())]),
            "secondary"
        );
        assert_eq!(select_hostname([None, Some("\t".into()), Some(" os ".into())]), "os");
        assert_eq!(select_hostname([None, Some(" ".into()), None]), "unknown-host");
    }
}

/// Reads machine identity independently of process environment overrides.
pub fn operating_system_hostname() -> Option<String> {
    #[cfg(windows)]
    {
        // GetComputerNameW accepts at most MAX_COMPUTERNAME_LENGTH + 1 UTF-16
        // units. The mutable buffer and length remain valid throughout the call.
        let mut buffer = [0u16; 256];
        let mut length = buffer.len() as u32;
        // SAFETY: both pointers refer to writable, live storage; length bounds buffer.
        let ok = unsafe {
            windows_sys::Win32::System::WindowsProgramming::GetComputerNameW(buffer.as_mut_ptr(), &mut length)
        };
        if ok == 0 {
            return None;
        }
        String::from_utf16(buffer.get(..length as usize)?)
            .ok()
            .filter(|name| !name.trim().is_empty())
    }
    #[cfg(not(windows))]
    {
        fs::read_to_string("/etc/hostname")
            .ok()
            .map(|name| name.trim().to_string())
            .filter(|name| !name.is_empty())
    }
}

/// Three-hextet ULA prefix that deterministic addresses use when a registry sets no `ulaPrefix`.
pub const DEFAULT_ULA_PREFIX: &str = "fd00:7462:7032";

/// Returns the ULA prefix a registry assigns to PC-AI: the top-level `ulaPrefix`, else the legacy `ipam.ulaPrefix`
/// (blank values count as unset, as in the PowerShell `Get-PcaiOwnedUlaPrefix`), else [`DEFAULT_ULA_PREFIX`].
#[must_use]
pub fn registry_ula_prefix(registry: Option<&PeerRegistryFile>) -> String {
    fn set(value: Option<&str>) -> Option<&str> {
        value.map(str::trim).filter(|v| !v.is_empty())
    }
    registry
        .and_then(|r| {
            set(r.ula_prefix.as_deref()).or_else(|| set(r.ipam.as_ref().and_then(|i| i.ula_prefix.as_deref())))
        })
        .unwrap_or(DEFAULT_ULA_PREFIX)
        .to_string()
}

/// Returns the pairwise IPv4 pool a registry assigns (`pairwiseIpv4Pool`), or the built-in pool when it sets none.
///
/// # Errors
///
/// Returns an error when the registry names a pool [`PairwisePool::parse`] refuses.
///
/// # Examples
///
/// ```
/// use pcai_tb::address_plane::PairwisePool;
/// use pcai_tb::identity::registry_pairwise_pool;
///
/// assert_eq!(registry_pairwise_pool(None).unwrap(), PairwisePool::builtin());
/// ```
pub fn registry_pairwise_pool(registry: Option<&PeerRegistryFile>) -> Result<PairwisePool> {
    match registry.and_then(|r| r.pairwise_ipv4_pool.as_deref()) {
        Some(text) => PairwisePool::parse(text),
        None => Ok(PairwisePool::builtin()),
    }
}

/// Environment variable that points at the peer registry file.
///
/// It sits between the `--registry` flag and the per-OS default path in [`resolve_registry_location`].
pub const REGISTRY_ENV_VAR: &str = "PCAI_TB_REGISTRY";

/// File name of the peer registry in every default location.
pub const REGISTRY_FILE_NAME: &str = "thunderbolt-peers.json";

/// Where a registry location came from, in precedence order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegistryOrigin {
    /// The `--registry` command-line flag.
    Flag,
    /// The [`REGISTRY_ENV_VAR`] environment variable.
    Environment,
    /// The per-OS default path outside any repository.
    Default,
}

/// A registry path together with the rule that selected it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistryLocation {
    /// File the registry is read from.
    pub path: PathBuf,
    /// Rule that selected [`Self::path`].
    pub origin: RegistryOrigin,
}

/// Returns the per-OS default registry path for the given directories.
///
/// Windows uses `<home>/.machine/thunderbolt-peers.json`. Other systems use
/// `$XDG_CONFIG_HOME/pcai/thunderbolt-peers.json`, or `<home>/.config/pcai/thunderbolt-peers.json` when
/// `XDG_CONFIG_HOME` is unset, empty or relative (the XDG specification says to ignore a relative value).
/// No path inside a repository, next to the executable or in the working directory is ever a default, because a
/// registry holds real fleet addressing that must stay out of source control.
///
/// # Examples
///
/// ```
/// use pcai_tb::identity::default_registry_path_for;
/// use std::path::Path;
///
/// let win = default_registry_path_for(Some(Path::new("/home/u")), None, true).unwrap();
/// assert_eq!(win, Path::new("/home/u").join(".machine").join("thunderbolt-peers.json"));
/// let xdg_dir = std::env::temp_dir();
/// let xdg = default_registry_path_for(Some(Path::new("/home/u")), Some(&xdg_dir), false).unwrap();
/// assert_eq!(xdg, xdg_dir.join("pcai").join("thunderbolt-peers.json"));
/// ```
#[must_use]
pub fn default_registry_path_for(
    home: Option<&Path>,
    xdg_config_home: Option<&Path>,
    windows: bool,
) -> Option<PathBuf> {
    if windows {
        return home.map(|h| h.join(".machine").join(REGISTRY_FILE_NAME));
    }
    if let Some(xdg) = xdg_config_home.filter(|x| x.is_absolute()) {
        return Some(xdg.join("pcai").join(REGISTRY_FILE_NAME));
    }
    home.map(|h| h.join(".config").join("pcai").join(REGISTRY_FILE_NAME))
}

/// Returns every per-OS default registry path, in search order.
///
/// Windows has one: `<home>/.machine/thunderbolt-peers.json`. Other systems search the XDG path from
/// [`default_registry_path_for`] first, then `<home>/.machine/thunderbolt-peers.json`, because `~/.machine` is the
/// fleet's private configuration directory on every OS and a Linux host may keep its registry there.
///
/// # Examples
///
/// ```
/// use pcai_tb::identity::default_registry_candidates_for;
/// use std::path::Path;
///
/// let home = Path::new("/home/u");
/// let linux = default_registry_candidates_for(Some(home), None, false);
/// assert_eq!(linux.len(), 2);
/// assert_eq!(linux[1], home.join(".machine").join("thunderbolt-peers.json"));
/// assert_eq!(default_registry_candidates_for(Some(home), None, true).len(), 1);
/// ```
#[must_use]
pub fn default_registry_candidates_for(
    home: Option<&Path>,
    xdg_config_home: Option<&Path>,
    windows: bool,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(primary) = default_registry_path_for(home, xdg_config_home, windows) {
        out.push(primary);
    }
    if let Some(machine) = home.map(|h| h.join(".machine").join(REGISTRY_FILE_NAME)) {
        if !out.contains(&machine) {
            out.push(machine);
        }
    }
    out
}

/// Picks the registry to read from the default search order: the first candidate that is a regular file.
///
/// `None` means no default exists; writers such as `register` then use the first candidate as the place to create it.
#[must_use]
pub fn select_default_registry(candidates: &[PathBuf]) -> Option<&PathBuf> {
    candidates.iter().find(|p| p.is_file())
}

/// The per-OS default registry paths for this process, in search order.
#[must_use]
pub fn default_registry_candidates() -> Vec<PathBuf> {
    let home = crate::known_hosts::home_dir();
    let xdg = env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    default_registry_candidates_for(home.as_deref(), xdg.as_deref(), cfg!(windows))
}

/// Selects the registry location from explicit inputs: flag, then environment value, then the per-OS default.
///
/// This is a pure function of its arguments so tests never have to change the process environment. An empty
/// environment value counts as unset.
#[must_use]
pub fn resolve_registry_location_from(
    flag: Option<&Path>,
    env_value: Option<&std::ffi::OsStr>,
    home: Option<&Path>,
    xdg_config_home: Option<&Path>,
    windows: bool,
) -> Option<RegistryLocation> {
    if let Some(path) = flag {
        return Some(RegistryLocation {
            path: path.to_path_buf(),
            origin: RegistryOrigin::Flag,
        });
    }
    if let Some(value) = env_value.filter(|v| !v.is_empty()) {
        return Some(RegistryLocation {
            path: PathBuf::from(value),
            origin: RegistryOrigin::Environment,
        });
    }
    default_registry_path_for(home, xdg_config_home, windows).map(|path| RegistryLocation {
        path,
        origin: RegistryOrigin::Default,
    })
}

/// Selects the registry location for this process: `flag`, then `PCAI_TB_REGISTRY`, then the per-OS default.
#[must_use]
pub fn resolve_registry_location(flag: Option<&Path>) -> Option<RegistryLocation> {
    let home = crate::known_hosts::home_dir();
    let xdg = env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    resolve_registry_location_from(
        flag,
        env::var_os(REGISTRY_ENV_VAR).as_deref(),
        home.as_deref(),
        xdg.as_deref(),
        cfg!(windows),
    )
}

/// Message shared by every command that needs a registry and found none.
#[must_use]
pub fn registry_search_order_hint() -> String {
    format!(
        "pass --registry <path>, set {REGISTRY_ENV_VAR}, or create the per-OS default \
         (Windows: %USERPROFILE%\\.machine\\{REGISTRY_FILE_NAME}; other systems: \
         $XDG_CONFIG_HOME/pcai/{REGISTRY_FILE_NAME} (default ~/.config/pcai/{REGISTRY_FILE_NAME}), then \
         ~/.machine/{REGISTRY_FILE_NAME}); \
         Config/thunderbolt-peers.example.json shows the shape"
    )
}

fn read_registry_file(path: &Path) -> Result<PeerRegistryFile> {
    let raw = fs::read_to_string(path).with_context(|| format!("Failed to read registry file '{}'", path.display()))?;
    let parsed: PeerRegistryFile = serde_json::from_str(&raw)
        .with_context(|| format!("Invalid Thunderbolt peer registry JSON at {}", path.display()))?;
    parsed
        .normalize_and_validate()
        .with_context(|| format!("Registry validation failed for '{}'", path.display()))
}

static NO_REGISTRY_WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Prints one warning per process to stderr when no registry exists in any default location.
///
/// The command carries on with its built-in defaults, so the operator must be told the real registry was not
/// read. The warning goes to stderr only, so JSON on stdout stays machine-readable.
fn warn_no_registry_once(searched: &[PathBuf]) {
    if NO_REGISTRY_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    eprintln!("{}", no_registry_warning(searched));
}

/// The text of the missing-registry warning, naming every path searched.
#[must_use]
pub fn no_registry_warning(searched: &[PathBuf]) -> String {
    let paths = if searched.is_empty() {
        "none (no home directory)".to_string()
    } else {
        searched
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "warning: no peer registry found, using built-in defaults. Searched: {paths}. {}",
        registry_search_order_hint()
    )
}

/// Loads and validates the peer registry.
///
/// The location comes from [`resolve_registry_location`]: `explicit_path` (the `--registry` flag), then the
/// `PCAI_TB_REGISTRY` environment variable, then the per-OS default paths ([`default_registry_candidates`]). A path
/// from the flag or the environment must be a regular file; a missing one is an error rather than a silent
/// fall-through, so a typo cannot select some other registry. When no default exists the result is
/// `Ok((None, None))` and one warning per process names the paths searched.
///
/// # Errors
///
/// Returns an error when an explicit or environment path is not a regular file, or when the chosen file cannot be
/// read, parsed or validated.
pub fn load_peer_registry(explicit_path: Option<&Path>) -> Result<(Option<PeerRegistryFile>, Option<String>)> {
    let Some(location) = resolve_registry_location(explicit_path) else {
        return Ok((None, None));
    };
    match location.origin {
        RegistryOrigin::Flag => {
            if !location.path.is_file() {
                anyhow::bail!(
                    "Explicit registry does not exist or is not a regular file: {}",
                    location.path.display()
                );
            }
        }
        RegistryOrigin::Environment => {
            if !location.path.is_file() {
                anyhow::bail!(
                    "{REGISTRY_ENV_VAR} does not name a regular file: {}",
                    location.path.display()
                );
            }
        }
        RegistryOrigin::Default => {
            let candidates = default_registry_candidates();
            let Some(found) = select_default_registry(&candidates) else {
                warn_no_registry_once(&candidates);
                return Ok((None, None));
            };
            let validated = read_registry_file(found)?;
            return Ok((Some(validated), Some(found.to_string_lossy().into_owned())));
        }
    }
    let validated = read_registry_file(&location.path)?;
    Ok((Some(validated), Some(location.path.to_string_lossy().into_owned())))
}

pub fn load_peer_registry_checked(explicit_path: Option<&Path>) -> Result<(Option<PeerRegistryFile>, Option<String>)> {
    load_peer_registry(explicit_path)
}

fn strip_domain_suffixes(raw: &str) -> String {
    let mut s = raw.trim().to_ascii_lowercase();
    for suffix in &[".radius.dtmventures.com", ".dtmventures.com", ".local", ".lan"] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.to_string();
            break;
        }
    }
    if let Some(stripped) = s.strip_suffix("-tb") {
        s = stripped.to_string();
    }
    s
}

pub fn canonicalize_peer_name(raw_name: &str, known_peers: &[PeerRegistryEntry]) -> String {
    let cleaned = strip_domain_suffixes(if raw_name.trim().is_empty() {
        "unknown-host"
    } else {
        raw_name
    });
    for peer in known_peers {
        if peer.name.eq_ignore_ascii_case(&cleaned) {
            return peer.name.to_ascii_lowercase();
        }
        for alias in &peer.aliases {
            if strip_domain_suffixes(alias) == cleaned {
                return peer.name.to_ascii_lowercase();
            }
        }
    }
    match cleaned.as_str() {
        "dtm-supernuc" | "super-nuc" | "supernuc" => "dtm-super-nuc".to_string(),
        "minisforum-ms01" | "ms01" => "minisforum".to_string(),
        "carbon-two" => "dtm-carbon-two".to_string(),
        "p1gen7" => "dtm-p1gen7".to_string(),
        "p1gen9" => "dtm-p1gen9".to_string(),
        _ => cleaned,
    }
}

pub fn compute_deterministic_node_hextets(canonical_name: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(format!("pc-ai:usb4-peer:v1:{canonical_name}").as_bytes());
    let digest = hasher.finalize();

    let mut h0 = u16::from_be_bytes([digest[0], digest[1]]);
    let mut h1 = u16::from_be_bytes([digest[2], digest[3]]);
    let mut h2 = u16::from_be_bytes([digest[4], digest[5]]);
    if h0 == 0 {
        h0 = 1;
    }
    if h1 == 0 {
        h1 = 1;
    }
    if h2 == 0 {
        h2 = 1;
    }
    format!("{h0:04x}:{h1:04x}:{h2:04x}")
}

fn format_ipv4_u32(val: u32) -> String {
    format!(
        "{}.{}.{}.{}",
        (val >> 24) & 0xFF,
        (val >> 16) & 0xFF,
        (val >> 8) & 0xFF,
        val & 0xFF
    )
}

/// Derives the pairwise `/30` for two hosts from the built-in pool.
///
/// Use [`compute_commutative_pairwise_ipv4_in`] when a registry may set its own `pairwiseIpv4Pool`.
pub fn compute_commutative_pairwise_ipv4(local_canonical: &str, peer_canonical: &str) -> Result<PairwiseIpv4Contract> {
    compute_commutative_pairwise_ipv4_in(local_canonical, peer_canonical, &PairwisePool::builtin())
}

/// Derives the pairwise `/30` for two hosts from `pool`.
///
/// Both ends compute the same subnet whichever name is first; the lower name takes the first usable address.
///
/// # Errors
///
/// Returns an error when the two names are the same host.
///
/// # Examples
///
/// ```
/// use pcai_tb::address_plane::PairwisePool;
/// use pcai_tb::identity::compute_commutative_pairwise_ipv4_in;
///
/// let pool = PairwisePool::parse("198.51.100.0/24").unwrap();
/// let ab = compute_commutative_pairwise_ipv4_in("host-a", "host-b", &pool).unwrap();
/// let ba = compute_commutative_pairwise_ipv4_in("host-b", "host-a", &pool).unwrap();
/// assert_eq!(ab.subnet_prefix, ba.subnet_prefix);
/// assert!(ab.subnet_prefix.starts_with("198.51.100."));
/// ```
pub fn compute_commutative_pairwise_ipv4_in(
    local_canonical: &str,
    peer_canonical: &str,
    pool: &PairwisePool,
) -> Result<PairwiseIpv4Contract> {
    if local_canonical == peer_canonical {
        anyhow::bail!(
            "LocalComputer ('{local_canonical}') and PeerComputer ('{peer_canonical}') must be distinct hosts to derive a pairwise /30 link."
        );
    }
    let (low, high) = if local_canonical < peer_canonical {
        (local_canonical, peer_canonical)
    } else {
        (peer_canonical, local_canonical)
    };

    let mut hasher = Sha256::new();
    hasher.update(format!("pc-ai:usb4-ipv4-pair:v1:{low}|{high}").as_bytes());
    let digest = hasher.finalize();

    let subnet_int = pool.subnet_for_hash(u16::from_be_bytes([digest[0], digest[1]]));
    let low_ip_int = subnet_int + 1;
    let high_ip_int = subnet_int + 2;

    let subnet_str = format_ipv4_u32(subnet_int);
    let low_ip_str = format_ipv4_u32(low_ip_int);
    let high_ip_str = format_ipv4_u32(high_ip_int);

    let is_local_low = local_canonical == low;
    Ok(PairwiseIpv4Contract {
        pair_key: format!("{low}<->{high}"),
        subnet_prefix: format!("{subnet_str}/30"),
        prefix_length: 30,
        local_ipv4_address: if is_local_low {
            low_ip_str.clone()
        } else {
            high_ip_str.clone()
        },
        peer_ipv4_address: if is_local_low { high_ip_str } else { low_ip_str },
    })
}

pub fn resolve_peer_identity(
    computer_name: Option<&str>,
    peer_computer_name: Option<&str>,
    registry_path: Option<&Path>,
) -> Result<ThunderboltPeerIdentity> {
    let raw_input = computer_name.map(str::to_string).unwrap_or_else(local_hostname);
    let (reg_opt, loaded_path) = load_peer_registry_checked(registry_path)?;

    let known_peers = reg_opt.as_ref().map(|r| r.fleet_peers.as_slice()).unwrap_or(&[]);
    let ula_prefix = registry_ula_prefix(reg_opt.as_ref());
    let pool = registry_pairwise_pool(reg_opt.as_ref())?;

    let canonical_name = canonicalize_peer_name(&raw_input, known_peers);
    let matched_peer = known_peers
        .iter()
        .find(|p| p.name.eq_ignore_ascii_case(&canonical_name));

    let hextets = compute_deterministic_node_hextets(&canonical_name);
    let det_link_local = format!("fe80::d700:{hextets}");
    let det_ula = format!("{ula_prefix}:d700::{hextets}");

    let short_link_local = matched_peer.and_then(|p| p.short_link_local.clone());
    let short_ula = matched_peer.and_then(|p| p.short_ula.clone());

    let primary_link_local = short_link_local.clone().unwrap_or_else(|| det_link_local.clone());
    let primary_ula = short_ula.clone().unwrap_or_else(|| det_ula.clone());

    let mut all_lla = Vec::new();
    if let Some(ref s) = short_link_local {
        all_lla.push(s.clone());
    }
    if !all_lla.contains(&det_link_local) {
        all_lla.push(det_link_local.clone());
    }

    let mut all_ula = Vec::new();
    if let Some(ref s) = short_ula {
        all_ula.push(s.clone());
    }
    if !all_ula.contains(&det_ula) {
        all_ula.push(det_ula.clone());
    }

    let (canonical_peer_opt, pairwise_opt) = if let Some(peer_raw) = peer_computer_name {
        if !peer_raw.trim().is_empty() {
            let canon_peer = canonicalize_peer_name(peer_raw, known_peers);
            let pair = compute_commutative_pairwise_ipv4_in(&canonical_name, &canon_peer, &pool)?;
            (Some(canon_peer), Some(pair))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    Ok(ThunderboltPeerIdentity {
        computer_name: canonical_name.clone(),
        input_name: raw_input,
        os_family: matched_peer
            .and_then(|p| p.os_family.clone())
            .unwrap_or_else(|| "windows".to_string()),
        is_known_fleet_peer: matched_peer.is_some(),
        node_token_hextets: hextets,
        deterministic_link_local: det_link_local,
        deterministic_ula: det_ula,
        short_link_local,
        short_ula,
        primary_link_local,
        primary_ula,
        all_link_local_addresses: all_lla,
        all_ula_addresses: all_ula,
        tb_host_alias: matched_peer
            .and_then(|p| p.tb_host_alias.clone())
            .unwrap_or_else(|| format!("{canonical_name}-tb")),
        ssh_port: matched_peer.and_then(|p| p.ssh_port).unwrap_or(22),
        ssh_user: matched_peer
            .and_then(|p| p.ssh_user.clone())
            .unwrap_or_else(|| "david".to_string()),
        win_rm_port: matched_peer.and_then(|p| p.win_rm_port).unwrap_or(5985),
        lan_addresses: matched_peer.map(|p| p.lan_addresses.clone()).unwrap_or_default(),
        default_shares: matched_peer
            .map(|p| p.default_shares.clone())
            .unwrap_or_else(|| vec!["C$".to_string()]),
        peer_computer_name: canonical_peer_opt,
        pairwise_ipv4: pairwise_opt,
        registry_path: loaded_path,
        pairwise_ipv4_pool: pool.to_string(),
    })
}

pub fn known_fleet_peer_names(explicit_registry: Option<&Path>, exclude_host: &str) -> Result<Vec<String>> {
    let mut names = vec![
        "dtm-p1gen7".to_string(),
        "dtm-p1gen9".to_string(),
        "dtm-carbon-two".to_string(),
        "dtm-super-nuc".to_string(),
        "dtm-work".to_string(),
        "dtm-work-mobo".to_string(),
        "minisforum".to_string(),
    ];
    let (reg_opt, _) = load_peer_registry(explicit_registry)?;
    if let Some(reg) = reg_opt {
        for p in reg.fleet_peers {
            if !names.iter().any(|n| n.eq_ignore_ascii_case(&p.name)) {
                names.push(p.name);
            }
        }
    }
    Ok(names
        .into_iter()
        .filter(|n| !n.eq_ignore_ascii_case(exclude_host))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Protects: a mistyped path class never widens or empties what `connect` may use. Detects: a registry with an
    // unknown, alternative or empty list loading and then being ignored. Positive control: the three names and an
    // absent value load. Needs: a temp directory. Breadcrumb: PeerRegistryEntry::paths, validate_peer_registry.
    #[test]
    fn a_peer_paths_list_with_an_unknown_or_no_value_is_rejected() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("registry.json");
        let load = |paths: serde_json::Value| {
            let registry = serde_json::json!({
                "schemaVersion": 1,
                "fleetPeers": [{"name": "example-server", "paths": paths}],
            });
            std::fs::write(&path, registry.to_string()).expect("written");
            load_peer_registry(Some(&path))
        };
        for good in [
            serde_json::json!(["usb4", "lan", "tailnet"]),
            serde_json::json!(["lan", "tailnet"]),
            serde_json::Value::Null,
        ] {
            assert!(load(good.clone()).is_ok(), "{good}");
        }
        for bad in [
            serde_json::json!(["wifi"]),
            serde_json::json!(["lan", "ts"]),
            serde_json::json!(["LAN"]),
            serde_json::json!("lan"),
            serde_json::json!([]),
        ] {
            assert!(load(bad.clone()).is_err(), "{bad}");
        }
    }

    // Protects: what `ssh-config` writes after `HostKeyAlias` is one plain name, the same one `connect` checks.
    // Detects: a registry value that adds a line, a pattern or an option to an ssh config, or that ssh would read
    // differently (quotes, escapes, comments). Positive control: the bracketed and plain forms load. Needs: a
    // temp directory. Breadcrumb: validate_peer_registry.
    #[test]
    fn a_host_key_alias_that_ssh_config_cannot_carry_is_rejected() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("registry.json");
        let load = |alias: &str| {
            let registry = serde_json::json!({
                "schemaVersion": 1,
                "fleetPeers": [{"name": "example-server", "hostKeyAlias": alias}],
            });
            std::fs::write(&path, registry.to_string()).expect("written");
            load_peer_registry(Some(&path))
        };
        let long = "a".repeat(256);
        for good in [
            "[example-server.example.test]:31415",
            "example-server_wsl",
            "[2001:db8::9]:31415",
        ] {
            assert!(load(good).is_ok(), "{good}");
        }
        for bad in [
            "",
            " ",
            "a b",
            "a\tb",
            "a\nProxyCommand=x",
            "a\u{7}",
            "*",
            "a?b",
            "a,b",
            "-oProxyCommand=x",
            "!a",
            "a\"b",
            "a'b",
            "a\\b",
            "#a",
            "=a",
            "a%h",
            &long,
        ] {
            assert!(load(bad).is_err(), "{bad:?}");
        }
    }

    // Protects registry-independent discovery defaults and bridge custody.
    // Detects retired peers or bridge IDs being seeded without a configuration.
    // Needs a temporary empty registry; no adapter or network access.
    // Breadcrumb: known_fleet_peer_names and Usb4LifecyclePolicy::default.
    #[test]
    fn test_retired_hosts_are_not_discovery_or_bridge_defaults() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("peers.json");
        fs::write(&path, r#"{"schemaVersion":1,"fleetPeers":[]}"#).expect("write empty registry");

        let names = known_fleet_peer_names(Some(&path), "DTM-P1GEN9").expect("known peers");
        assert!(names.iter().any(|name| name == "dtm-p1gen7"));
        for excluded in ["dtm-p1gen9", "asuspro13", "millylaptop1", "spark-0060", "spark-3066"] {
            assert!(
                !names.iter().any(|name| name == excluded),
                "unexpected default {excluded}"
            );
        }
        assert!(Usb4LifecyclePolicy::default().preserved_bridges.is_empty());
    }

    #[test]
    fn test_deterministic_identity_arbitrary_hosts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let reg_path = dir.path().join("empty.json");
        // A non-default prefix supplied through the registry: the identity must come from the registry, not from the
        // built-in constant, or the assertion below on the prefix cannot hold.
        fs::write(
            &reg_path,
            r#"{"schemaVersion":1,"ulaPrefix":"fd00:db8:1","fleetPeers":[]}"#,
        )
        .unwrap();

        let a = resolve_peer_identity(Some("dtm-carbon-two"), None, Some(&reg_path)).expect("resolve carbon-two");
        let b = resolve_peer_identity(Some("dtm-supernuc"), None, Some(&reg_path)).expect("resolve supernuc");
        assert_eq!(a.computer_name, "dtm-carbon-two");
        assert_eq!(b.computer_name, "dtm-super-nuc");
        assert_ne!(a.deterministic_ula, b.deterministic_ula);
        assert!(a.deterministic_link_local.starts_with("fe80::d700:"));
        assert!(a.deterministic_ula.starts_with("fd00:db8:1:d700:"));
        assert!(!a.deterministic_ula.starts_with(DEFAULT_ULA_PREFIX));
        assert!(a.deterministic_link_local.parse::<std::net::Ipv6Addr>().is_ok());
        assert!(a.deterministic_ula.parse::<std::net::Ipv6Addr>().is_ok());

        assert!(resolve_peer_identity(Some("dtm-carbon-two"), None, Some(Path::new("/nonexistent"))).is_err());
    }

    // Protects the one place the built-in ULA prefix is pinned: a registry that sets no `ulaPrefix` yields exactly
    // DEFAULT_ULA_PREFIX, and the constant itself does not change under a refactor. Every other test uses a registry
    // prefix, so this is the only test that may fail when the default is deliberately cut over (owner-scheduled).
    // Detects a changed constant and a default that no longer reaches resolve_peer_identity. Needs a temp registry.
    #[test]
    fn default_ula_prefix_is_pinned_for_a_registry_without_one() {
        assert_eq!(DEFAULT_ULA_PREFIX, "fd00:7462:7032");
        assert_eq!(registry_ula_prefix(None), DEFAULT_ULA_PREFIX);
        let dir = tempfile::tempdir().expect("tempdir");
        let reg_path = dir.path().join("empty.json");
        fs::write(&reg_path, r#"{"schemaVersion":1,"fleetPeers":[]}"#).unwrap();
        let id = resolve_peer_identity(Some("dtm-carbon-two"), None, Some(&reg_path)).expect("resolve");
        assert!(id.deterministic_ula.starts_with(&format!("{DEFAULT_ULA_PREFIX}:d700:")));
        assert_eq!(id.pairwise_ipv4_pool, PairwisePool::builtin().to_string());
    }

    // Protects PowerShell/Rust parity on the ULA prefix: the top-level `ulaPrefix` wins, then the legacy
    // `ipam.ulaPrefix`, then the default, and a blank value counts as unset (Get-PcaiOwnedUlaPrefix does the same).
    // Detects Rust ignoring the legacy key, which gave a registry that sets only it a different prefix in the two
    // tools. Positive controls: the top-level key beats the legacy one and an absent key falls to the default.
    // Needs nothing; breadcrumb: registry_ula_prefix.
    #[test]
    fn registry_ula_prefix_reads_the_legacy_ipam_key_after_the_top_level_one() {
        let parse = |json: &str| serde_json::from_str::<PeerRegistryFile>(json).expect("registry parses");
        let legacy = parse(r#"{"schemaVersion":1,"ipam":{"ulaPrefix":"fd3c:9a1e:77b4"}}"#);
        assert_eq!(registry_ula_prefix(Some(&legacy)), "fd3c:9a1e:77b4");
        let both = parse(r#"{"schemaVersion":1,"ulaPrefix":"fd3c:9a1e:1111","ipam":{"ulaPrefix":"fd3c:9a1e:77b4"}}"#);
        assert_eq!(registry_ula_prefix(Some(&both)), "fd3c:9a1e:1111");
        let blank = parse(r#"{"schemaVersion":1,"ulaPrefix":"  ","ipam":{"ulaPrefix":"fd3c:9a1e:77b4"}}"#);
        assert_eq!(registry_ula_prefix(Some(&blank)), "fd3c:9a1e:77b4");
        let none = parse(r#"{"schemaVersion":1}"#);
        assert_eq!(registry_ula_prefix(Some(&none)), DEFAULT_ULA_PREFIX);
    }

    // Protects the configurable pool: a registry `pairwiseIpv4Pool` (a documentation range, so no fleet value) moves
    // the derived /30 into it, both ends agree, and the identity records the pool its consumers must reuse.
    // Detects a derivation that still uses the built-in pool, and a pool that is read but not carried on the identity.
    // Needs a temp registry; breadcrumb: registry_pairwise_pool.
    #[test]
    fn registry_pool_drives_the_pairwise_derivation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let reg_path = dir.path().join("pool.json");
        fs::write(
            &reg_path,
            r#"{"schemaVersion":1,"ulaPrefix":"fd00:db8:1","pairwiseIpv4Pool":"198.51.100.0/24","fleetPeers":[]}"#,
        )
        .unwrap();
        let a = resolve_peer_identity(Some("dtm-carbon-two"), Some("dtm-supernuc"), Some(&reg_path)).expect("a");
        let pair = a.pairwise_ipv4.as_ref().expect("pairwise contract");
        let pool = PairwisePool::parse("198.51.100.0/24").unwrap();
        for text in [&pair.local_ipv4_address, &pair.peer_ipv4_address] {
            assert!(
                pool.contains(text.parse().unwrap()),
                "{text} must be inside the registry pool"
            );
        }
        assert_eq!(a.pairwise_ipv4_pool, "198.51.100.0/24");
        let builtin = compute_commutative_pairwise_ipv4("dtm-carbon-two", "dtm-super-nuc").unwrap();
        assert_ne!(pair.local_ipv4_address, builtin.local_ipv4_address);
        // An unusable pool is a registry error, not a silent fallback to the built-in pool.
        fs::write(
            &reg_path,
            r#"{"schemaVersion":1,"pairwiseIpv4Pool":"198.51.100.0/31","fleetPeers":[]}"#,
        )
        .unwrap();
        assert!(resolve_peer_identity(Some("dtm-carbon-two"), None, Some(&reg_path)).is_err());
    }

    // Protects cross-tool agreement for a configured pool: PowerShell Get-ThunderboltPeerIdentity and pcai-tb must
    // derive the same /30 from the same pool, or two hosts running different tools would configure different
    // links. The expected octets were produced by the PowerShell derivation (Tests/Unit/PcaiAddressPlanes.Tests.ps1
    // asserts the same literals), so this is a two-implementation oracle, not a copy of this code. Needs nothing.
    // Breadcrumb: compute_commutative_pairwise_ipv4_in.
    #[test]
    fn configured_pool_derivation_matches_the_powershell_oracle() {
        let pool = PairwisePool::parse("198.51.100.0/24").unwrap();
        let pair = compute_commutative_pairwise_ipv4_in("example-hub-a", "example-hub-b", &pool).unwrap();
        // 198.51.100.72/30: the low host name takes .73 and the high takes .74 (documentation range).
        assert_eq!(pair.local_ipv4_address, "198.51.100.73");
        assert_eq!(pair.peer_ipv4_address, "198.51.100.74");
        let swapped = compute_commutative_pairwise_ipv4_in("example-hub-b", "example-hub-a", &pool).unwrap();
        assert_eq!(swapped.local_ipv4_address, "198.51.100.74");
        assert_eq!(swapped.peer_ipv4_address, "198.51.100.73");
    }

    // Protects the registry location rule (flag, then PCAI_TB_REGISTRY, then the per-OS default) as a pure
    // function, so no test touches the process environment. Detects a swapped precedence, an ignored or empty
    // env var, and a relative XDG_CONFIG_HOME being trusted. Needs nothing; breadcrumb: resolve_registry_location_from.
    #[test]
    fn registry_location_precedence_is_flag_then_environment_then_default() {
        use std::ffi::OsStr;
        let home = Path::new("home-dir");
        let flag = Path::new("flag.json");
        let env_path = OsStr::new("env.json");

        let a = resolve_registry_location_from(Some(flag), Some(env_path), Some(home), None, false).unwrap();
        assert_eq!((a.origin, a.path.as_path()), (RegistryOrigin::Flag, flag));

        let b = resolve_registry_location_from(None, Some(env_path), Some(home), None, false).unwrap();
        assert_eq!(
            (b.origin, b.path.as_path()),
            (RegistryOrigin::Environment, Path::new("env.json"))
        );

        // An empty variable is unset.
        let c = resolve_registry_location_from(None, Some(OsStr::new("")), Some(home), None, true).unwrap();
        assert_eq!(c.origin, RegistryOrigin::Default);

        // No home and no variable means no location at all, never a repository path.
        assert_eq!(resolve_registry_location_from(None, None, None, None, true), None);
        assert_eq!(resolve_registry_location_from(None, None, None, None, false), None);
    }

    // Protects the per-OS defaults named by the owner policy: ~/.machine on Windows, XDG elsewhere.
    // Detects a default drifting into the repository, next to the executable or into the working directory.
    // Needs nothing; breadcrumb: default_registry_path_for.
    #[test]
    fn default_registry_path_is_per_os_and_outside_any_repository() {
        let home = Path::new("home-dir");
        assert_eq!(
            default_registry_path_for(Some(home), None, true),
            Some(home.join(".machine").join("thunderbolt-peers.json"))
        );
        assert_eq!(
            default_registry_path_for(Some(home), None, false),
            Some(home.join(".config").join("pcai").join("thunderbolt-peers.json"))
        );
        let xdg = std::env::temp_dir().join("xdg-config");
        assert_eq!(
            default_registry_path_for(Some(home), Some(&xdg), false),
            Some(xdg.join("pcai").join("thunderbolt-peers.json"))
        );
        // XDG says to ignore a relative XDG_CONFIG_HOME.
        assert_eq!(
            default_registry_path_for(Some(home), Some(Path::new("relative")), false),
            Some(home.join(".config").join("pcai").join("thunderbolt-peers.json"))
        );
        // Windows ignores XDG.
        assert_eq!(
            default_registry_path_for(Some(home), Some(&xdg), true),
            Some(home.join(".machine").join("thunderbolt-peers.json"))
        );
        assert_eq!(default_registry_path_for(None, Some(&xdg), true), None);

        // The location for this very process never lies inside the repository checkout.
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../..")
            .canonicalize()
            .unwrap();
        if let Some(path) = default_registry_path_for(crate::known_hosts::home_dir().as_deref(), None, cfg!(windows)) {
            assert!(
                !path.starts_with(&repo_root),
                "default registry path must be outside the repository"
            );
        }
    }

    // Protects the Linux migration path: a host that keeps its registry in ~/.machine (the fleet's private config
    // directory on every OS) must still be found after the XDG default became the first choice. Detects the XDG
    // default shadowing ~/.machine, ~/.machine being dropped on Linux, and Windows gaining an XDG search.
    // Needs nothing; breadcrumb: default_registry_candidates_for.
    #[test]
    fn default_registry_candidates_search_xdg_then_dot_machine_on_linux_only() {
        let home = Path::new("home-dir");
        let machine = home.join(".machine").join("thunderbolt-peers.json");
        let xdg_dir = std::env::temp_dir().join("xdg-config");
        let xdg = xdg_dir.join("pcai").join("thunderbolt-peers.json");
        assert_eq!(
            default_registry_candidates_for(Some(home), Some(&xdg_dir), false),
            vec![xdg, machine.clone()]
        );
        assert_eq!(
            default_registry_candidates_for(Some(home), None, false),
            vec![
                home.join(".config").join("pcai").join("thunderbolt-peers.json"),
                machine.clone()
            ]
        );
        assert_eq!(
            default_registry_candidates_for(Some(home), Some(&xdg_dir), true),
            vec![machine]
        );
        assert!(!default_registry_candidates_for(None, Some(&xdg_dir), false).is_empty());
        assert!(default_registry_candidates_for(None, None, true).is_empty());
    }

    // Protects the default search order and file selection against the shared fixture that the Pester resolver
    // tests also read: Linux searches XDG then ~/.machine and takes the first file that exists (both present means
    // XDG; only ~/.machine means ~/.machine; neither means the first path, with a warning), Windows only ~/.machine.
    // Detects either language drifting from the other. Needs private temporary directories; breadcrumb:
    // default_registry_candidates_for, select_default_registry, tests/fixtures/registry-default-order.json.
    #[test]
    fn default_registry_order_matches_the_shared_fixture() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/registry-default-order.json")).unwrap();
        let cases = fixture["cases"].as_array().unwrap();
        assert!(cases.len() >= 8);
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let root = tempfile::tempdir().unwrap();
            let home = root.path().join("home");
            let xdg = root.path().join("xdg");
            let candidates = default_registry_candidates_for(
                Some(&home),
                case["xdg"].as_bool().unwrap().then_some(xdg.as_path()),
                case["windows"].as_bool().unwrap(),
            );
            let norm = |p: &Path| p.to_string_lossy().replace('\\', "/");
            let expand = |t: &str| t.replace("{HOME}", &norm(&home)).replace("{XDG}", &norm(&xdg));
            let expected: Vec<String> = case["candidates"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| expand(c.as_str().unwrap()))
                .collect();
            let got: Vec<String> = candidates.iter().map(|c| norm(c)).collect();
            assert_eq!(got, expected, "{name}");
            for index in case["present"].as_array().unwrap() {
                let file = &candidates[index.as_u64().unwrap() as usize];
                fs::create_dir_all(file.parent().unwrap()).unwrap();
                fs::write(file, "{}").unwrap();
            }
            let selected = select_default_registry(&candidates);
            let want = case["selected"].as_u64().unwrap() as usize;
            if case["warns"].as_bool().unwrap() {
                assert!(selected.is_none(), "{name}: nothing present means no default file");
            } else {
                assert_eq!(selected, Some(&candidates[want]), "{name}");
            }
            // Writers use the first candidate when nothing exists.
            if selected.is_none() {
                assert_eq!(want, 0, "{name}");
            }
        }
    }

    // Protects the missing-registry warning: it must name every searched path and the fix. Detects a warning
    // that hides where it looked. Needs nothing; breadcrumb: no_registry_warning.
    #[test]
    fn missing_registry_warning_names_every_searched_path() {
        let a = PathBuf::from("first-dir").join("thunderbolt-peers.json");
        let b = PathBuf::from("second-dir").join("thunderbolt-peers.json");
        let text = no_registry_warning(&[a.clone(), b.clone()]);
        assert!(
            text.contains(&a.display().to_string()) && text.contains(&b.display().to_string()),
            "{text}"
        );
        assert!(
            text.contains("built-in defaults") && text.contains("--registry"),
            "{text}"
        );
        assert!(no_registry_warning(&[]).contains("no home directory"));
    }

    // Protects the operator-facing error text: a command that finds no registry must name every rule and the
    // example file, so the fix is obvious. Detects a hint that drifts from the resolver. Needs nothing;
    // breadcrumb: registry_search_order_hint.
    #[test]
    fn registry_search_order_hint_names_every_rule_and_the_example() {
        let hint = registry_search_order_hint();
        for needle in [
            "--registry",
            REGISTRY_ENV_VAR,
            ".machine",
            "XDG_CONFIG_HOME",
            "thunderbolt-peers.example.json",
        ] {
            assert!(hint.contains(needle), "hint should mention {needle}: {hint}");
        }
    }

    // Protects: the route-ownership boundary. The registry ulaPrefix decides which /128 routes PC-AI may withdraw,
    // so only exactly three hextets inside fd00::/8 are accepted. Detects a short, long or non-ULA prefix (which
    // would claim a wider part of the routing table) passing validation, and a good prefix being refused.
    // Needs nothing; breadcrumb: validate_ula_prefix, validate_peer_registry.
    #[test]
    fn ula_prefix_must_be_three_hextets_inside_fd00_8() {
        for good in ["fd00:db8:1", "FD00:DB8:1", "fdab:1234:5678", "fd12:0:0"] {
            assert!(validate_ula_prefix(good).is_ok(), "{good} should be accepted");
        }
        for bad in [
            "",
            "fd00",
            "fd00:db8",
            "fd00:db8:1:2",
            "fd00::1",
            "fd00:db8:1::",
            "2001:db8:1",
            "fe80:0:0",
            "fc00:db8:1",
            "fd00:db8:zz",
            "fd00:db8:12345",
            "fd00::",
            ":fd00:1",
        ] {
            assert!(validate_ula_prefix(bad).is_err(), "{bad:?} should be refused");
        }
        // The range an operator reads in the refusal is RFC 4193's fd00::/8, written exactly so.
        let outside = validate_ula_prefix("fc00:db8:1").unwrap_err().to_string();
        assert!(
            outside.ends_with("must be inside fd00::/8"),
            "unexpected message: {outside}"
        );
        let registry: PeerRegistryFile =
            serde_json::from_str(r#"{"schemaVersion": 1, "ulaPrefix": "fd00:db8"}"#).unwrap();
        assert!(
            registry.normalize_and_validate().is_err(),
            "a registry with a short ulaPrefix must not load"
        );
        // The resolved prefix is what is validated, so the legacy key cannot smuggle a bad value past the check, and a
        // blank top-level key falls back to a valid legacy one instead of being refused. Positive control: a valid
        // legacy value loads.
        let load = |json: &str| {
            serde_json::from_str::<PeerRegistryFile>(json)
                .unwrap()
                .normalize_and_validate()
        };
        assert!(load(r#"{"schemaVersion": 1, "ipam": {"ulaPrefix": "2001:db8:1"}}"#).is_err());
        assert!(load(r#"{"schemaVersion": 1, "ipam": {"ulaPrefix": "fd00:db8"}}"#).is_err());
        assert!(load(r#"{"schemaVersion": 1, "ipam": {"ulaPrefix": "fd3c:9a1e:77b4"}}"#).is_ok());
        assert!(load(r#"{"schemaVersion": 1, "ulaPrefix": " ", "ipam": {"ulaPrefix": "fd3c:9a1e:77b4"}}"#).is_ok());
    }

    #[test]
    fn test_commutative_pairwise_ipv4_symmetry_and_disjointness() {
        let c2_to_nuc = compute_commutative_pairwise_ipv4("dtm-carbon-two", "dtm-super-nuc").expect("c2 -> nuc");
        let nuc_to_c2 = compute_commutative_pairwise_ipv4("dtm-super-nuc", "dtm-carbon-two").expect("nuc -> c2");
        assert_eq!(c2_to_nuc.subnet_prefix, nuc_to_c2.subnet_prefix);
        assert_eq!(c2_to_nuc.local_ipv4_address, nuc_to_c2.peer_ipv4_address);
        assert_eq!(c2_to_nuc.peer_ipv4_address, nuc_to_c2.local_ipv4_address);

        let p7_to_p9 = compute_commutative_pairwise_ipv4("dtm-p1gen7", "dtm-p1gen9").expect("p7 -> p9");
        let p7_to_c2 = compute_commutative_pairwise_ipv4("dtm-p1gen7", "dtm-carbon-two").expect("p7 -> c2");
        assert_ne!(p7_to_p9.subnet_prefix, p7_to_c2.subnet_prefix);
    }

    // Protects: live links keep their addresses. `register` already applied pairwise /30 addresses derived from the two
    // host names, so a change to the derivation would renumber them. Detects: any change to the hash input, the slot
    // arithmetic, the pool base or the low/high assignment. Needs: nothing. The expected values below were computed
    // independently of this code (SHA-256 over "pc-ai:usb4-ipv4-pair:v1:<low>|<high>", first two bytes modulo 1022 plus
    // 1, times 4, on the pool base) for synthetic host names, so the repository holds no fleet address; they are octet
    // arrays, not dotted text, because they are a frozen oracle and not a configured address.
    #[test]
    fn test_pairwise_ipv4_derivation_is_frozen_for_synthetic_hosts() {
        use std::net::Ipv4Addr;
        let octets = |s: &str| s.parse::<Ipv4Addr>().unwrap().octets();
        for (low, high, subnet, low_ip, high_ip) in [
            (
                "example-hub-a",
                "example-hub-b",
                [172, 31, 254, 232],
                [172, 31, 254, 233],
                [172, 31, 254, 234],
            ),
            (
                "example-hub-a",
                "example-hub-c",
                [172, 31, 246, 84],
                [172, 31, 246, 85],
                [172, 31, 246, 86],
            ),
        ] {
            let from_low = compute_commutative_pairwise_ipv4(low, high).unwrap();
            let from_high = compute_commutative_pairwise_ipv4(high, low).unwrap();
            assert_eq!(
                octets(from_low.subnet_prefix.trim_end_matches("/30")),
                subnet,
                "{low} {high}"
            );
            assert_eq!(octets(&from_low.local_ipv4_address), low_ip, "{low} {high}");
            assert_eq!(octets(&from_low.peer_ipv4_address), high_ip, "{low} {high}");
            assert_eq!(octets(&from_high.local_ipv4_address), high_ip, "{low} {high}");
            assert_eq!(octets(&from_high.peer_ipv4_address), low_ip, "{low} {high}");
        }
    }

    #[test]
    fn test_validate_peer_registry_rejects_duplicate_lan_ip_and_duplicate_ula() {
        let bad_lan_json = r#"{
            "schemaVersion": 1,
            "fleetPeers": [
                {
                    "name": "dtm-p1gen7",
                    "shortLinkLocal": "fe80::5e:53:2",
                    "shortUla": "fd00:db8:1::5",
                    "lanAddresses": ["198.51.100.1"]
                },
                {
                    "name": "example-peer-c",
                    "shortLinkLocal": "fe80::d700:13",
                    "shortUla": "fd00:db8:100::13",
                    "lanAddresses": ["198.51.100.1"]
                }
            ]
        }"#;
        let parsed: PeerRegistryFile = serde_json::from_str(bad_lan_json).unwrap();
        let err = parsed.normalize_and_validate().unwrap_err();
        assert!(
            err.to_string().contains("Duplicate LAN/Tailscale IP '198.51.100.1'"),
            "unexpected error: {err}"
        );

        let bad_ula_json = r#"{
            "schemaVersion": 1,
            "fleetPeers": [
                {
                    "name": "host-a",
                    "shortUla": "fd00:db8:1::5"
                },
                {
                    "name": "host-b",
                    "shortUla": "fd00:db8:1::5"
                }
            ]
        }"#;
        let parsed_ula: PeerRegistryFile = serde_json::from_str(bad_ula_json).unwrap();
        let err_ula = parsed_ula.normalize_and_validate().unwrap_err();
        assert!(
            err_ula.to_string().contains("Duplicate shortUla"),
            "unexpected error: {err_ula}"
        );
    }

    #[test]
    fn test_validate_peer_registry_rejects_overlapping_linux_30_subnets() {
        let bad_peers_json = r#"{
            "schemaVersion": 1,
            "peers": {
                "peerA": {
                    "localAddress": "172.31.240.73",
                    "peerAddress": "172.31.240.74",
                    "prefixLength": 30
                },
                "peerB": {
                    "localAddress": "172.31.240.74",
                    "peerAddress": "172.31.240.73",
                    "prefixLength": 30
                }
            },
            "fleetPeers": []
        }"#;
        let parsed: PeerRegistryFile = serde_json::from_str(bad_peers_json).unwrap();
        let err = parsed.normalize_and_validate().unwrap_err();
        assert!(
            err.to_string().contains("overlaps with another peer profile"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_validate_peer_registry_ipam_and_sfp_topology_invariants() {
        let overlapping_ula_json = r#"{
            "schemaVersion": 1,
            "ipamAllocations": {
                "p2pThunderboltUlaPrefix": "fd00:db8:1::/48",
                "bridgedLanCanaryUlaPrefix": "fd00:db8:1:50::/64",
                "bridgedLanPolicyTable": 6150,
                "bridgedLanCanaryEndpoints": []
            },
            "fleetPeers": []
        }"#;
        let parsed: PeerRegistryFile = serde_json::from_str(overlapping_ula_json).unwrap();
        let err = parsed.normalize_and_validate().unwrap_err();
        assert!(
            err.to_string().contains("ipamAllocations ULA prefixes overlap"),
            "unexpected error: {err}"
        );

        let reserved_table_json = r#"{
            "schemaVersion": 1,
            "ipamAllocations": {
                "p2pThunderboltUlaPrefix": "fd00:db8:1::/48",
                "bridgedLanCanaryUlaPrefix": "fd00:db8:2::/64",
                "bridgedLanPolicyTable": 254,
                "bridgedLanCanaryEndpoints": []
            },
            "fleetPeers": []
        }"#;
        let parsed_tbl: PeerRegistryFile = serde_json::from_str(reserved_table_json).unwrap();
        let err_tbl = parsed_tbl.normalize_and_validate().unwrap_err();
        assert!(
            err_tbl.to_string().contains("reserved Linux routing tables"),
            "unexpected error: {err_tbl}"
        );

        let dup_sfp_mac_json = r#"{
            "schemaVersion": 1,
            "sfpSwitchTopologies": [
                {
                    "host": "minisforum",
                    "namespace": "ms01-switch",
                    "bridge": "sw0",
                    "stateDir": "/var/lib/ms01-network-switch",
                    "sfpPorts": [
                        {
                            "name": "enp2s0f0np0",
                            "pci": "0000:02:00.0",
                            "mac": "00:00:5e:00:53:01",
                            "vendor": "0x8086",
                            "device": "0x1572",
                            "driver": "i40e",
                            "role": "uplink"
                        },
                        {
                            "name": "enp2s0f1np1",
                            "pci": "0000:02:00.1",
                            "mac": "00:00:5E:00:53:01",
                            "vendor": "0x8086",
                            "device": "0x1572",
                            "driver": "i40e",
                            "role": "downlink"
                        }
                    ]
                }
            ],
            "fleetPeers": []
        }"#;
        let parsed_sfp: PeerRegistryFile = serde_json::from_str(dup_sfp_mac_json).unwrap();
        let err_sfp = parsed_sfp.normalize_and_validate().unwrap_err();
        assert!(
            err_sfp.to_string().contains("Duplicate SFP+ port MAC"),
            "unexpected error: {err_sfp}"
        );
    }

    // trace: PENDING-FABRIC-F09 [pending-tpm-intake]
    #[test]
    fn test_validate_peer_registry_rejects_l2_bridge_cycles_and_overlapping_shared_subnets() {
        let cycle_json = r#"{
            "schemaVersion": 1,
            "topologyLinks": [
                {
                    "linkId": "ms01-gen9-sfp",
                    "sourceHost": "minisforum",
                    "sourceInterface": "enp2s0f1np1",
                    "targetHost": "dtm-p1gen9",
                    "targetInterface": "Ethernet 2",
                    "linkIntent": "transparent-bridge",
                    "bridgeDomain": "ms01-switch/sw0"
                },
                {
                    "linkId": "ms01-gen9-usb4-loop",
                    "sourceHost": "minisforum",
                    "sourceInterface": "domain1/1-1",
                    "targetHost": "dtm-p1gen9",
                    "targetInterface": "Ethernet 4",
                    "linkIntent": "transparent-bridge",
                    "bridgeDomain": "ms01-switch/sw0"
                }
            ],
            "fleetPeers": []
        }"#;
        let parsed_cycle: PeerRegistryFile = serde_json::from_str(cycle_json).unwrap();
        let err_cycle = parsed_cycle.normalize_and_validate().unwrap_err();
        assert!(
            err_cycle.to_string().contains("L2 transparent-bridge cycle detected"),
            "expected L2 bridge cycle error, got: {err_cycle}"
        );
        assert!(
            !err_cycle.to_string().contains("STP is disabled"),
            "error message should not hardcode STP state: {err_cycle}"
        );

        // Direct detect_l2_bridge_cycles negative controls: missing bridge_domain or empty interface must fail closed
        let missing_domain = vec![TopologyLinkSpec {
            link_id: "link-no-domain".to_string(),
            source_host: "minisforum".to_string(),
            source_interface: "enp2s0f1np1".to_string(),
            target_host: "dtm-p1gen9".to_string(),
            target_interface: "Ethernet 2".to_string(),
            link_intent: "transparent-bridge".to_string(),
            bridge_domain: None,
            ..Default::default()
        }];
        assert!(detect_l2_bridge_cycles(&missing_domain).is_err());

        let empty_iface = vec![TopologyLinkSpec {
            link_id: "link-empty-iface".to_string(),
            source_host: "minisforum".to_string(),
            source_interface: "   ".to_string(),
            target_host: "dtm-p1gen9".to_string(),
            target_interface: "Ethernet 2".to_string(),
            link_intent: "transparent-bridge".to_string(),
            bridge_domain: Some("ms01-switch/sw0".to_string()),
            ..Default::default()
        }];
        assert!(detect_l2_bridge_cycles(&empty_iface).is_err());

        // Changing the second link to routed-p2p resolves the L2 loop
        let routed_json = r#"{
            "schemaVersion": 1,
            "topologyLinks": [
                {
                    "linkId": "ms01-gen9-sfp",
                    "sourceHost": "minisforum",
                    "sourceInterface": "enp2s0f1np1",
                    "targetHost": "dtm-p1gen9",
                    "targetInterface": "Ethernet 2",
                    "linkIntent": "transparent-bridge",
                    "bridgeDomain": "ms01-switch/sw0"
                },
                {
                    "linkId": "ms01-gen9-usb4-routed",
                    "sourceHost": "minisforum",
                    "sourceInterface": "domain1/1-1",
                    "targetHost": "dtm-p1gen9",
                    "targetInterface": "Ethernet 4",
                    "linkIntent": "routed-p2p",
                    "bridgeDomain": null
                }
            ],
            "fleetPeers": []
        }"#;
        let parsed_routed: PeerRegistryFile = serde_json::from_str(routed_json).unwrap();
        assert!(parsed_routed.normalize_and_validate().is_ok());

        let overlap_shared_json = r#"{
            "schemaVersion": 1,
            "ipamAllocations": {
                "p2pThunderboltUlaPrefix": "fd00:db8:1::/48",
                "bridgedLanCanaryUlaPrefix": "fd00:db8:2::/64",
                "bridgedLanCanaryEndpoints": [],
                "sharedSwitchSubnets": [
                    {
                        "subnet": "10.254.253.0/30",
                        "gatewayHost": "minisforum",
                        "gatewayIpv4": "192.0.2.5",
                        "role": "usb4-ctrl-a"
                    },
                    {
                        "subnet": "10.254.253.0/29",
                        "gatewayHost": "minisforum",
                        "gatewayIpv4": "192.0.2.5",
                        "role": "usb4-ctrl-b"
                    }
                ]
            },
            "fleetPeers": []
        }"#;
        let parsed_shared: PeerRegistryFile = serde_json::from_str(overlap_shared_json).unwrap();
        let err_shared = parsed_shared.normalize_and_validate().unwrap_err();
        assert!(
            err_shared.to_string().contains("sharedSwitchSubnets") && err_shared.to_string().contains("overlaps"),
            "expected sharedSwitchSubnets overlap error, got: {err_shared}"
        );
    }

    #[test]
    fn test_validate_peer_registry_enforces_usb4_lifecycle_and_link_none_constraints() {
        let false_ready_json = r#"{
            "schemaVersion": 1,
            "topologyLinks": [
                {
                    "linkId": "ms01-plugable-dock-usb4-routed",
                    "sourceHost": "minisforum",
                    "sourceInterface": "domain1/1-1",
                    "targetHost": "dtm-p1gen9",
                    "targetInterface": "Ethernet 4",
                    "linkIntent": "routed-p2p",
                    "bridgeDomain": null,
                    "lifecycleStateHint": "ready",
                    "downstreamLinkStatus": "none",
                    "windowsXDomainPresent": false
                }
            ],
            "fleetPeers": []
        }"#;
        let parsed_false_ready: PeerRegistryFile = serde_json::from_str(false_ready_json).unwrap();
        let err_ready = parsed_false_ready.normalize_and_validate().unwrap_err();
        assert!(
            err_ready
                .to_string()
                .contains("cannot claim lifecycleStateHint='ready'"),
            "expected false ready rejection, got: {err_ready}"
        );

        let false_transit_json = r#"{
            "schemaVersion": 1,
            "usb4LifecyclePolicy": {
                "states": ["asleep", "disconnected", "probing", "ready"],
                "defaultEvidenceTtlSeconds": 300,
                "boundedResumeReprobeMaxAttempts": 3,
                "boundedResumeReprobeTimeoutMs": 250,
                "boundedResumeTotalBudgetMs": 1500,
                "withdrawOwnedStaleRoutesOnExpireOrDisconnect": true,
                "requireIdentityBoundCanary": true,
                "allowAlwaysOnTransitClaimWhenSelectiveSuspend": true
            },
            "fleetPeers": []
        }"#;
        let parsed_false_transit: PeerRegistryFile = serde_json::from_str(false_transit_json).unwrap();
        let err_transit = parsed_false_transit.normalize_and_validate().unwrap_err();
        assert!(
            err_transit
                .to_string()
                .contains("allowAlwaysOnTransitClaimWhenSelectiveSuspend must be false"),
            "expected false always-on transit policy rejection, got: {err_transit}"
        );

        let false_hostport_qual_json = r#"{
            "schemaVersion": 1,
            "topologyLinks": [
                {
                    "linkId": "ms01-plugable-gen9-hostport-control",
                    "sourceHost": "minisforum",
                    "sourceInterface": "usb4-win",
                    "targetHost": "dtm-p1gen9",
                    "targetInterface": "Ethernet 5",
                    "linkIntent": "routed-p2p",
                    "bridgeDomain": null,
                    "requiredTopologyClass": "required_two_hub",
                    "observedTopologyClass": "host_port_control",
                    "requiredTopologyQualified": true
                }
            ],
            "fleetPeers": []
        }"#;
        let parsed_hp: PeerRegistryFile = serde_json::from_str(false_hostport_qual_json).unwrap();
        let err_hp = parsed_hp.normalize_and_validate().unwrap_err();
        assert!(
            err_hp
                .to_string()
                .contains("cannot claim requiredTopologyQualified=true when requiredTopologyClass='required_two_hub' but observedTopologyClass='host_port_control'"),
            "expected host_port_control false qualification rejection, got: {err_hp}"
        );

        let false_hw_max_json = r#"{
            "schemaVersion": 1,
            "topologyLinks": [
                {
                    "linkId": "gen7-gen9-usb4-hub-chain",
                    "sourceHost": "dtm-p1gen7",
                    "sourceInterface": "Ethernet 18",
                    "targetHost": "dtm-p1gen9",
                    "targetInterface": "Ethernet 4",
                    "linkIntent": "routed-p2p",
                    "bridgeDomain": null,
                    "windowsReportedLinkSpeedBps": 20000000000,
                    "linkSpeedIsHardwareMaximum": true
                }
            ],
            "fleetPeers": []
        }"#;
        let parsed_hw: PeerRegistryFile = serde_json::from_str(false_hw_max_json).unwrap();
        let err_hw = parsed_hw.normalize_and_validate().unwrap_err();
        assert!(
            err_hw
                .to_string()
                .contains("cannot claim linkSpeedIsHardwareMaximum=true for Windows nominal 20 Gbps"),
            "expected nominal 20Gb hardware max rejection, got: {err_hw}"
        );
    }

    #[test]
    fn test_classify_usb4_pnp_ancestry_rejects_prefix_only_and_distinguishes_root_routers() {
        // 1. Prefix-only (single InstanceId without parent chain) MUST be rejected
        let prefix_only = vec![r"USB4\VEN_1D6B&DEV_00000004&PROT_USB4NET\5&19C8806A&0&1".to_string()];
        let err = classify_usb4_pnp_ancestry(&prefix_only, &[]).unwrap_err();
        assert!(
            err.to_string()
                .contains("Refusing to classify USB4 router topology from InstanceId prefix alone"),
            "expected prefix-only rejection, got: {err}"
        );

        // 2. Host port control (Ethernet 5 under PID_E333) vs Dock chain (under PID_5781 with Lenovo 40BA dock router)
        // Both adapters can share the exact same USB4\VEN_1D6B&DEV_00000004&PROT_USB4NET\ prefix!
        let dock_routers = vec![r"USB4\VID_8087&PID_5786\8&36E6FB2D&0&1".to_string()];
        let host_port_ancestry = vec![
            r"USB4\VEN_1D6B&DEV_00000004&PROT_USB4NET\5&19C8806A&0&1".to_string(),
            r"USB4\ROOT_DEVICE_ROUTER&VID_8086&PID_E333\4&e448b37&0&0".to_string(),
            r"PCI\VEN_8086&DEV_E333&SUBSYS_235C17AA&REV_00&USB4_MS_CM\3&11583659&0&6A".to_string(),
            r"ACPI\PNP0A08\0".to_string(),
        ];
        let dock_chain_ancestry = vec![
            r"USB4\VEN_1D6B&DEV_00000004&PROT_USB4NET\8&36E6FB2D&0&3".to_string(),
            r"USB4\ROOT_DEVICE_ROUTER&VID_8086&PID_5781\7&290e0051&0&0".to_string(),
            r"PCI\VEN_8086&DEV_5781&SUBSYS_00008086&REV_84&USB4_MS_CM\F109A9000000178700".to_string(),
            r"PCI\VEN_8086&DEV_5780&SUBSYS_11112222&REV_84\F109A9000000178700".to_string(),
        ];

        let hp_class = classify_usb4_pnp_ancestry(&host_port_ancestry, &dock_routers).unwrap();
        assert!(hp_class.classified_by_full_ancestry);
        assert_eq!(hp_class.topology_path_class, TopologyPathClass::HostPortControl);
        assert!(hp_class.intermediate_dock_routers.is_empty());
        assert_eq!(
            hp_class.root_router_id.as_deref(),
            Some(r"USB4\ROOT_DEVICE_ROUTER&VID_8086&PID_E333\4&e448b37&0&0")
        );

        let dock_class = classify_usb4_pnp_ancestry(&dock_chain_ancestry, &dock_routers).unwrap();
        assert!(dock_class.classified_by_full_ancestry);
        assert_eq!(dock_class.topology_path_class, TopologyPathClass::SingleHubChain);
        assert_eq!(
            dock_class.intermediate_dock_routers,
            vec![r"USB4\VID_8087&PID_5786\8&36E6FB2D&0&1".to_string()]
        );
        assert_eq!(
            dock_class.root_router_id.as_deref(),
            Some(r"USB4\ROOT_DEVICE_ROUTER&VID_8086&PID_5781\7&290e0051&0&0")
        );
    }
}
