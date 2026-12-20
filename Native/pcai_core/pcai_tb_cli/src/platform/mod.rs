use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Creates a background command without a Windows console window.
pub fn hidden_command(program: impl AsRef<std::ffi::OsStr>) -> std::process::Command {
    let mut command = std::process::Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = &mut command;
    command
}

#[cfg(target_os = "windows")]
pub mod windows;

#[cfg(any(target_os = "windows", test))]
mod windows_inventory;

#[cfg(not(target_os = "windows"))]
pub mod linux;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct Usb4DeviceInfo {
    pub instance_id: String,
    pub friendly_name: String,
    pub class_name: String,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_instance_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usb4_generation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hop_depth: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub problem_code: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link_speed_gbps: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct AdapterAddressEntry {
    pub address: String,
    pub address_family: String,
    pub prefix_length: u8,
    pub is_link_local: bool,
    pub is_ula: bool,
    pub is_apipa: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct NeighborCacheEntry {
    pub interface_index: u32,
    pub ip_address: String,
    pub address_family: String,
    pub link_layer_address: String,
    pub state: String,
    pub is_router: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct ThunderboltAdapterState {
    pub interface_index: u32,
    pub interface_alias: String,
    pub interface_description: String,
    pub adapter_guid: String,
    pub mac_address: String,
    pub operational_status: String,
    pub speed_known: bool,
    pub transmit_link_speed_bps: u64,
    pub receive_link_speed_bps: u64,
    pub link_speed_gbps: f64,
    pub ipv4_mtu_bytes: u32,
    pub ipv6_mtu_bytes: u32,
    pub metric_known: bool,
    pub ipv4_metric: u32,
    pub ipv6_metric: u32,
    #[serde(default)]
    pub xdomain_peer_device_name: Option<String>,
    #[serde(default)]
    pub xdomain_peer_unique_id: Option<String>,
    #[serde(default)]
    pub external_owner: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pnp_instance_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parent_hub_chain: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology_path_class: Option<String>,
    pub addresses: Vec<AdapterAddressEntry>,
    pub neighbors: Vec<NeighborCacheEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct PlatformThunderboltSnapshot {
    pub computer_name: String,
    pub os_family: String,
    pub architecture: String,
    pub collection_latency_us: u64,
    pub usb4_devices: Vec<Usb4DeviceInfo>,
    pub adapters: Vec<ThunderboltAdapterState>,
}

pub fn is_thunderbolt_or_usb4_adapter(alias: &str, description: &str) -> bool {
    let desc_lower = description.to_ascii_lowercase();
    let alias_lower = alias.to_ascii_lowercase();
    desc_lower.contains("usb4")
        || desc_lower.contains("thunderbolt")
        || desc_lower.contains("p2p network")
        || desc_lower.contains("ms01-usb4")
        || desc_lower.contains("pcai-usb4")
        || alias_lower.contains("thunderbolt")
        || alias_lower.contains("usb4")
        || alias_lower.starts_with("thunderbolt")
}

/// Parses Linux `/sys/bus/thunderbolt/devices/<name>` route naming into
/// `(parent_instance_id, router_role, hop_depth)`.
///
/// Linux formats multi-hop router names as `<domain>-<route_hex>` (8 bits per hop,
/// e.g. `1-301` = domain 1, port 0x01 -> port 0x03), retimers as `<router>:<port>.<idx>`
/// (e.g. `0-0:1.1`), and XDomain services as `<router>.<svc>` (e.g. `1-301.0`).
///
/// Examples:
/// - `domain0` -> `(None, "Domain", None)`
/// - `0-0` -> `(Some("thunderbolt/domain0"), "RootRouter", Some(0))`
/// - `0-1` -> `(Some("thunderbolt/0-0"), "HubRouter", Some(1))`
/// - `0-a` -> `(Some("thunderbolt/0-0"), "HubRouter", Some(1))`
/// - `1-301` -> `(Some("thunderbolt/1-1"), "HubRouter", Some(2))`
/// - `1-10301` -> `(Some("thunderbolt/1-301"), "HubRouter", Some(3))`
/// - `0-0:1.1` -> `(Some("thunderbolt/0-0"), "Retimer", None)`
/// - `1-301.0` -> `(Some("thunderbolt/1-301"), "XDomainService", Some(3))`
pub fn parse_linux_tb_route_topology(name: &str) -> (Option<String>, &'static str, Option<u8>) {
    let trimmed = name.trim();
    if let Some(rest) = trimmed.strip_prefix("domain") {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            return (None, "Domain", None);
        }
        return (None, "Unknown", None);
    }
    // Retimer entries contain ':' (e.g. `0-0:1.1`, `1-301:3.1`); handle before '.' splitting.
    if let Some((router_part, retimer_part)) = trimmed.split_once(':') {
        let (_, router_role, _) = parse_linux_tb_route_topology(router_part);
        let valid_router = matches!(router_role, "RootRouter" | "HubRouter");
        let valid_retimer = retimer_part.split_once('.').is_some_and(|(port, idx)| {
            !port.is_empty()
                && port.bytes().all(|b| b.is_ascii_digit())
                && !idx.is_empty()
                && idx.bytes().all(|b| b.is_ascii_digit())
        });
        if valid_router && valid_retimer {
            return (Some(format!("thunderbolt/{router_part}")), "Retimer", None);
        }
        return (None, "Unknown", None);
    }
    if let Some((dev_part, svc_part)) = trimmed.split_once('.') {
        if !svc_part.is_empty() && svc_part.bytes().all(|b| b.is_ascii_digit()) {
            if let (_, "HubRouter", Some(dev_depth)) = parse_linux_tb_route_topology(dev_part) {
                return (
                    Some(format!("thunderbolt/{dev_part}")),
                    "XDomainService",
                    Some(dev_depth.saturating_add(1)),
                );
            }
        }
        return (None, "Unknown", None);
    }
    if let Some((domain, route_part)) = trimmed.split_once('-') {
        if !domain.is_empty() && domain.bytes().all(|b| b.is_ascii_digit()) {
            if route_part == "0" {
                return (Some(format!("thunderbolt/domain{domain}")), "RootRouter", Some(0));
            }
            if !route_part.is_empty() && route_part.len() <= 16 && route_part.bytes().all(|b| b.is_ascii_hexdigit()) {
                if let Ok(route) = u64::from_str_radix(route_part, 16) {
                    if route > 0 && route_part.eq_ignore_ascii_case(&format!("{route:x}")) {
                        let depth = (8 - (route.leading_zeros() / 8)) as u8;
                        let all_hops_nonzero = (0..depth).all(|i| ((route >> (8 * u32::from(i))) & 0xff) != 0);
                        if all_hops_nonzero {
                            let parent_route = if depth == 1 {
                                0
                            } else {
                                route & ((1u64 << (8 * u32::from(depth - 1))) - 1)
                            };
                            return (
                                Some(format!("thunderbolt/{domain}-{parent_route:x}")),
                                "HubRouter",
                                Some(depth),
                            );
                        }
                    }
                }
            }
        }
    }
    (None, "Unknown", None)
}

/// Resolves a Linux netdev's canonical `/sys/class/net/<if>/device` basename into
/// `(pnp_instance_id, parent_hub_chain, topology_path_class)`.
///
/// Fails closed (`(None, vec![], None)`) for unknown, non-Thunderbolt, domain, retimer,
/// or root-router basenames. For an `XDomainService` (e.g. `0-1.0`), starts walking from
/// the parent of the remote XDomain peer (`0-1`), never counting the peer itself as a hub.
pub fn resolve_linux_netdev_hub_chain(device_basename: &str) -> (Option<String>, Vec<String>, Option<String>) {
    let trimmed = device_basename.trim();
    let (parent, role, _) = parse_linux_tb_route_topology(trimmed);
    let peer_raw = match role {
        "XDomainService" => {
            let Some(p) = parent else {
                return (None, Vec::new(), None);
            };
            let Some(raw) = p.strip_prefix("thunderbolt/") else {
                return (None, Vec::new(), None);
            };
            raw.to_string()
        }
        "HubRouter" => trimmed.to_string(),
        _ => return (None, Vec::new(), None),
    };

    let mut chain = Vec::new();
    let mut cur = parse_linux_tb_route_topology(&peer_raw).0;
    while let Some(ancestor) = cur {
        let a_raw = ancestor.strip_prefix("thunderbolt/").unwrap_or(&ancestor);
        let (next_parent, a_role, a_depth) = parse_linux_tb_route_topology(a_raw);
        if a_role == "HubRouter" && a_depth.unwrap_or(0) >= 1 {
            chain.push(ancestor);
            cur = next_parent;
        } else {
            break;
        }
    }
    let path_class = match chain.len() {
        0 => "direct-host-port",
        1 => "single-hub",
        _ => "multi-hub",
    };
    (
        Some(format!("thunderbolt/{trimmed}")),
        chain,
        Some(path_class.to_string()),
    )
}

/// Parses Linux sysfs Thunderbolt `rx_speed` / `tx_speed` strings like `"20.0 Gb/s"`
/// or `"40.0 Gb/s"`. Returns `None` when absent, zero, or malformed.
pub fn parse_linux_tb_speed_gbps(raw: Option<&str>) -> Option<f64> {
    let text = raw?.trim();
    let num_str = text
        .strip_suffix("Gb/s")
        .or_else(|| text.strip_suffix("Gbps"))
        .map(str::trim)?;
    let val = num_str.parse::<f64>().ok()?;
    if val.is_finite() && val > 0.0 {
        Some((val * 100.0).round() / 100.0)
    } else {
        None
    }
}

/// Zero is the schema's unknown-speed sentinel, never an invented measurement.
pub fn parse_link_speed_bps(raw: Option<&str>) -> u64 {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&mbps| mbps > 0)
        .and_then(|mbps| mbps.checked_mul(1_000_000))
        .unwrap_or(0)
}

pub fn map_linux_operstate_with_carrier(raw_operstate: &str, raw_carrier: Option<&str>) -> &'static str {
    match raw_operstate.trim().to_ascii_lowercase().as_str() {
        "up" => "Up",
        "unknown" => {
            if raw_carrier.is_some_and(|c| c.trim() == "1") {
                "Up"
            } else {
                "Unknown"
            }
        }
        "down" => "Down",
        "dormant" => "Dormant",
        "lowerlayerdown" => "LowerLayerDown",
        "notpresent" => "NotPresent",
        "testing" => "Testing",
        _ => "Unknown",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XdomainNetworkPeer {
    pub service_id: String,
    pub parent_id: String,
    pub device_name: String,
    pub unique_id: String,
}

pub fn discover_xdomain_peers_in_dir(tb_devices_dir: &std::path::Path) -> Vec<XdomainNetworkPeer> {
    let mut peers = Vec::new();
    let Ok(entries) = std::fs::read_dir(tb_devices_dir) else {
        return peers;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some((parent_id, _service_idx)) = name.split_once('.') else {
            continue;
        };
        let service_path = entry.path();
        let key = std::fs::read_to_string(service_path.join("key"))
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        let modalias = std::fs::read_to_string(service_path.join("modalias"))
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        if key != "network" && !modalias.contains("knetwork") {
            continue;
        }
        let parent_path = tb_devices_dir.join(parent_id);
        let device_name = std::fs::read_to_string(parent_path.join("device_name"))
            .ok()
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        let unique_id = std::fs::read_to_string(parent_path.join("unique_id"))
            .ok()
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        if !device_name.is_empty() && !unique_id.is_empty() {
            let parent_id_owned = parent_id.to_string();
            peers.push(XdomainNetworkPeer {
                service_id: name,
                parent_id: parent_id_owned,
                device_name,
                unique_id,
            });
        }
    }
    peers.sort_by(|a, b| a.service_id.cmp(&b.service_id));
    peers
}

pub fn collect_platform_snapshot(include_disconnected: bool) -> Result<PlatformThunderboltSnapshot> {
    #[cfg(target_os = "windows")]
    {
        windows::collect_windows_snapshot(include_disconnected)
    }
    #[cfg(not(target_os = "windows"))]
    {
        linux::collect_linux_snapshot(include_disconnected)
    }
}

pub fn verify_adapter_identity_in_snapshot(
    snapshot: &PlatformThunderboltSnapshot,
    if_index: u32,
    expected_guid: &str,
    expected_mac: &str,
) -> Result<()> {
    let found = snapshot
        .adapters
        .iter()
        .find(|a| a.interface_index == if_index)
        .ok_or_else(|| anyhow::anyhow!("Adapter ifIndex {if_index} is no longer present in live snapshot"))?;
    if !expected_guid.is_empty() && !found.adapter_guid.eq_ignore_ascii_case(expected_guid) {
        anyhow::bail!(
            "Adapter ifIndex {if_index} GUID changed from '{expected_guid}' to '{}' (hotplug race aborted)",
            found.adapter_guid
        );
    }
    if !expected_mac.is_empty() && !found.mac_address.eq_ignore_ascii_case(expected_mac) {
        anyhow::bail!(
            "Adapter ifIndex {if_index} MAC changed from '{expected_mac}' to '{}' (hotplug race aborted)",
            found.mac_address
        );
    }
    Ok(())
}

pub fn verify_live_adapter_identity(if_index: u32, expected_guid: &str, expected_mac: &str) -> Result<()> {
    let snap = collect_platform_snapshot(true)?;
    verify_adapter_identity_in_snapshot(&snap, if_index, expected_guid, expected_mac)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_thunderbolt_or_usb4_adapter_matching() {
        assert!(is_thunderbolt_or_usb4_adapter(
            "Ethernet 3",
            "USB4(TM) P2P Network Adapter"
        ));
        assert!(is_thunderbolt_or_usb4_adapter("thunderbolt0", "thunderbolt-net"));
        assert!(is_thunderbolt_or_usb4_adapter(
            "ms01-peer-b",
            "Thunderbolt / USB4 Bridged Interface (ms01-usb4)"
        ));
        assert!(!is_thunderbolt_or_usb4_adapter(
            "Wi-Fi",
            "Intel(R) Wi-Fi 6E AX211 160MHz"
        ));
    }

    /// Why: `ms01-milly` was the control veth of a USB4 bridge to a laptop peer that left the
    /// fleet (owner, 2026-12-08). Classifying that alias as USB4 by name alone would admit any
    /// interface still carrying it. An adapter now qualifies only by description or a generic
    /// USB4/Thunderbolt alias, never by a retired host's name.
    #[test]
    fn retired_peer_alias_is_not_a_usb4_adapter_by_name() {
        assert!(!is_thunderbolt_or_usb4_adapter(
            "ms01-milly",
            "Virtual Ethernet Adapter"
        ));
        assert!(!is_thunderbolt_or_usb4_adapter("ms01-milly-old", "veth"));
    }

    #[test]
    fn unknown_speed_never_becomes_twenty_gigabit() {
        for raw in [
            None,
            Some("-1"),
            Some(""),
            Some("invalid"),
            Some("0"),
            Some("18446744073709551615"),
        ] {
            assert_eq!(parse_link_speed_bps(raw), 0);
        }
        assert_eq!(parse_link_speed_bps(Some("10000\n")), 10_000_000_000);
        assert_eq!(parse_link_speed_bps(Some("20000")), 20_000_000_000);
    }

    #[test]
    fn test_discover_xdomain_peers_in_dir_parses_network_service_only() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path();
        std::fs::create_dir_all(root.join("0-0")).unwrap();
        std::fs::write(root.join("0-0/device_name"), "Gen12\n").unwrap();

        std::fs::create_dir_all(root.join("0-1")).unwrap();
        std::fs::write(root.join("0-1/device_name"), "example-peer-b\n").unwrap();
        std::fs::write(root.join("0-1/unique_id"), "bab38780-0019-a9b4-ffff-ffffffffffff\n").unwrap();

        std::fs::create_dir_all(root.join("0-1.0")).unwrap();
        std::fs::write(root.join("0-1.0/key"), "network\n").unwrap();

        std::fs::create_dir_all(root.join("1-1")).unwrap();
        std::fs::write(root.join("1-1/device_name"), "TBT4-UDX1 Dock\n").unwrap();
        std::fs::write(root.join("1-1/unique_id"), "8c5e8780-00d7-986c-ffff-ffffffffffff\n").unwrap();

        let peers = discover_xdomain_peers_in_dir(root);
        assert_eq!(peers.len(), 1);
        assert_eq!(peers[0].device_name, "example-peer-b");
        assert_eq!(peers[0].unique_id, "bab38780-0019-a9b4-ffff-ffffffffffff");
    }

    #[test]
    fn test_verify_adapter_identity_detects_guid_or_mac_drift() {
        let snap = PlatformThunderboltSnapshot {
            computer_name: "dtm-p1gen7".to_string(),
            os_family: "windows".to_string(),
            architecture: "x86_64".to_string(),
            collection_latency_us: 100,
            usb4_devices: vec![],
            adapters: vec![ThunderboltAdapterState {
                interface_index: 23,
                interface_alias: "Ethernet 3".to_string(),
                interface_description: "USB4(TM) P2P Network Adapter".to_string(),
                adapter_guid: "{11111111-2222-3333-4444-555555555555}".to_string(),
                mac_address: "AA-BB-CC-DD-EE-01".to_string(),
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
                parent_hub_chain: vec![],
                topology_path_class: None,
                addresses: vec![],
                neighbors: vec![],
            }],
        };

        assert!(verify_adapter_identity_in_snapshot(
            &snap,
            23,
            "{11111111-2222-3333-4444-555555555555}",
            "AA-BB-CC-DD-EE-01"
        )
        .is_ok());

        let guid_err = verify_adapter_identity_in_snapshot(
            &snap,
            23,
            "{99999999-2222-3333-4444-555555555555}",
            "AA-BB-CC-DD-EE-01",
        )
        .unwrap_err();
        assert!(guid_err.to_string().contains("GUID changed"));

        let mac_err = verify_adapter_identity_in_snapshot(
            &snap,
            23,
            "{11111111-2222-3333-4444-555555555555}",
            "AA-BB-CC-DD-EE-99",
        )
        .unwrap_err();
        assert!(mac_err.to_string().contains("MAC changed"));
    }

    // Protects: Linux sysfs Thunderbolt hex route topology parsing across direct ports, hubs,
    // multi-hop daisy chains, retimers, XDomain services, invalid routes, and netdev hub walks.
    // Needs: pure string fixtures.
    #[test]
    fn test_parse_linux_tb_route_topology_and_speed() {
        assert_eq!(parse_linux_tb_route_topology("domain0"), (None, "Domain", None));
        assert_eq!(
            parse_linux_tb_route_topology("0-0"),
            (Some("thunderbolt/domain0".to_string()), "RootRouter", Some(0))
        );
        assert_eq!(
            parse_linux_tb_route_topology("0-1"),
            (Some("thunderbolt/0-0".to_string()), "HubRouter", Some(1))
        );
        assert_eq!(
            parse_linux_tb_route_topology("0-a"),
            (Some("thunderbolt/0-0".to_string()), "HubRouter", Some(1))
        );
        assert_eq!(
            parse_linux_tb_route_topology("1-301"),
            (Some("thunderbolt/1-1".to_string()), "HubRouter", Some(2))
        );
        assert_eq!(
            parse_linux_tb_route_topology("1-10301"),
            (Some("thunderbolt/1-301".to_string()), "HubRouter", Some(3))
        );
        assert_eq!(
            parse_linux_tb_route_topology("0-0:1.1"),
            (Some("thunderbolt/0-0".to_string()), "Retimer", None)
        );
        assert_eq!(
            parse_linux_tb_route_topology("1-301:3.1"),
            (Some("thunderbolt/1-301".to_string()), "Retimer", None)
        );
        assert_eq!(
            parse_linux_tb_route_topology("0-1.0"),
            (Some("thunderbolt/0-1".to_string()), "XDomainService", Some(2))
        );
        assert_eq!(
            parse_linux_tb_route_topology("1-301.0"),
            (Some("thunderbolt/1-301".to_string()), "XDomainService", Some(3))
        );
        // Invalid/non-canonical routes must fail closed as Unknown.
        assert_eq!(parse_linux_tb_route_topology("1-100"), (None, "Unknown", None));
        assert_eq!(parse_linux_tb_route_topology("0-01"), (None, "Unknown", None));
        assert_eq!(parse_linux_tb_route_topology("0-1-3"), (None, "Unknown", None));
        assert_eq!(parse_linux_tb_route_topology("0000:02:00.1"), (None, "Unknown", None));
        assert_eq!(parse_linux_tb_route_topology("unexpected"), (None, "Unknown", None));

        // Netdev hub chain walk: XDomain peer is excluded from parent_hub_chain.
        assert_eq!(
            resolve_linux_netdev_hub_chain("0-1.0"),
            (
                Some("thunderbolt/0-1.0".to_string()),
                vec![],
                Some("direct-host-port".to_string()),
            )
        );
        assert_eq!(
            resolve_linux_netdev_hub_chain("0-a.0"),
            (
                Some("thunderbolt/0-a.0".to_string()),
                vec![],
                Some("direct-host-port".to_string()),
            )
        );
        assert_eq!(
            resolve_linux_netdev_hub_chain("1-301.0"),
            (
                Some("thunderbolt/1-301.0".to_string()),
                vec!["thunderbolt/1-1".to_string()],
                Some("single-hub".to_string()),
            )
        );
        assert_eq!(
            resolve_linux_netdev_hub_chain("1-10301.0"),
            (
                Some("thunderbolt/1-10301.0".to_string()),
                vec!["thunderbolt/1-301".to_string(), "thunderbolt/1-1".to_string()],
                Some("multi-hub".to_string()),
            )
        );
        // Non-Thunderbolt / unparseable netdev backing devices must fail closed.
        assert_eq!(resolve_linux_netdev_hub_chain("0000:02:00.1"), (None, vec![], None));
        assert_eq!(resolve_linux_netdev_hub_chain("veth0"), (None, vec![], None));
        assert_eq!(resolve_linux_netdev_hub_chain("0-0:1.1"), (None, vec![], None));

        assert_eq!(parse_linux_tb_speed_gbps(Some("20.0 Gb/s\n")), Some(20.0));
        assert_eq!(parse_linux_tb_speed_gbps(Some("40.0 Gb/s")), Some(40.0));
        assert_eq!(parse_linux_tb_speed_gbps(Some("80 Gbps")), Some(80.0));
        assert_eq!(parse_linux_tb_speed_gbps(Some("0.0 Gb/s")), None);
        assert_eq!(parse_linux_tb_speed_gbps(Some("")), None);
        assert_eq!(parse_linux_tb_speed_gbps(None), None);
        assert_eq!(parse_linux_tb_speed_gbps(Some("unknown")), None);
    }
}
