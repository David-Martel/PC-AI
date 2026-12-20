//! Presence and classification policy for Windows USB4 instance inventory.
use super::Usb4DeviceInfo;
use anyhow::Result;

/// Real OS metadata queried via CfgMgr32 for a single present Windows USB4 devnode.
#[derive(Debug, Clone, Default)]
pub(super) struct WindowsDevNodeMetadata {
    pub friendly_name: Option<String>,
    pub device_desc: Option<String>,
    pub class_name: Option<String>,
    pub started: Option<bool>,
    pub has_problem: bool,
    pub problem_code: u32,
    pub pnp_ancestry: Vec<String>,
}

fn classify_usb4_role(upper_id: &str) -> Option<&'static str> {
    if upper_id.starts_with("USB4\\VIRTUAL_POWER_PDO") {
        Some("VirtualPowerPdo")
    } else if upper_id.starts_with("USB4\\ROOT_DEVICE_ROUTER") {
        Some("RootRouter")
    } else if upper_id.contains("PROT_USB4NET") {
        Some("P2pAdapter")
    } else if upper_id.starts_with("USB4\\VID_") {
        Some("HubRouter")
    } else {
        None
    }
}

fn extract_usb4_generation(label: &str) -> Option<String> {
    if label.contains("(2.0)") {
        Some("2.0".to_string())
    } else if label.contains("(1.0)") {
        Some("1.0".to_string())
    } else {
        None
    }
}

fn usb4_bus_prefix(instance_id: &str) -> Option<String> {
    instance_id
        .trim()
        .rsplit_once('\\')
        .and_then(|(_, tail)| tail.rsplit_once('&').map(|(prefix, _)| prefix.to_ascii_uppercase()))
}

fn compute_usb4_hop_depth(upper_id: &str, pnp_ancestry: &[String], dock_routers_on_host: &[String]) -> Option<u8> {
    if upper_id.starts_with("USB4\\VIRTUAL_POWER_PDO") {
        return None;
    }
    if upper_id.starts_with("USB4\\ROOT_DEVICE_ROUTER") {
        return Some(0);
    }
    if pnp_ancestry.len() < 2 {
        return None;
    }
    let mut depth: u8 = 1;
    let mut seen_hubs: Vec<String> = Vec::new();
    let mut reached_root = false;
    for ancestor in &pnp_ancestry[1..] {
        let up = ancestor.trim().to_ascii_uppercase();
        if up.starts_with("USB4\\ROOT_DEVICE_ROUTER") {
            reached_root = true;
            break;
        }
        if up.starts_with("USB4\\VID_") {
            seen_hubs.push(up);
            depth = depth.saturating_add(1);
        }
    }
    if !reached_root {
        return None;
    }
    // Windows USB4_MS_CM commonly enumerates a PROT_USB4NET PDO and its dock router as siblings
    // sharing the same bus-instance prefix under the root router rather than parent/child.
    if upper_id.contains("PROT_USB4NET") {
        let adapter_prefix = usb4_bus_prefix(upper_id);
        for dock in dock_routers_on_host {
            let dock_up = dock.trim().to_ascii_uppercase();
            if !dock_up.starts_with("USB4\\VID_") {
                continue;
            }
            if adapter_prefix.is_some()
                && adapter_prefix == usb4_bus_prefix(&dock_up)
                && !seen_hubs.iter().any(|h| h == &dock_up)
            {
                seen_hubs.push(dock_up);
                depth = depth.saturating_add(1);
            }
        }
    }
    Some(depth)
}

/// Collect present instances without inferring NIC identity or device health.
#[cfg(test)]
pub(super) fn collect_present_usb4_devices(
    enumerate: impl FnMut(bool) -> Result<Vec<String>>,
) -> Result<Vec<Usb4DeviceInfo>> {
    collect_present_usb4_devices_with_metadata(enumerate, |_| None)
}

/// Collect present USB4 instances enriched strictly from real OS CfgMgr32 metadata.
/// Missing metadata remains `"Unknown"` so no device name or health state is invented.
pub(super) fn collect_present_usb4_devices_with_metadata(
    mut enumerate: impl FnMut(bool) -> Result<Vec<String>>,
    mut metadata_provider: impl FnMut(&str) -> Option<WindowsDevNodeMetadata>,
) -> Result<Vec<Usb4DeviceInfo>> {
    let ids = enumerate(true)?;
    let dock_routers_on_host: Vec<String> = ids
        .iter()
        .filter(|id| id.trim().to_ascii_uppercase().starts_with("USB4\\VID_"))
        .cloned()
        .collect();
    Ok(ids
        .into_iter()
        .filter_map(|id| {
            let upper = id.to_ascii_uppercase();
            if !upper.starts_with("USB4\\") {
                return None;
            }
            let fallback_name = if upper.starts_with("USB4\\VIRTUAL_POWER_PDO") {
                "USB4 Virtual power coordination device"
            } else {
                "USB4 device instance"
            };
            let meta = metadata_provider(&id);
            let (friendly_name, class_name, status, parent_instance_id, hop_depth, problem_code) = if let Some(m) = meta
            {
                let name = m
                    .friendly_name
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .or_else(|| m.device_desc.as_deref().map(str::trim).filter(|s| !s.is_empty()))
                    .unwrap_or(fallback_name)
                    .to_string();
                let cls = m
                    .class_name
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Unknown")
                    .to_string();
                let (st, prob) = if m.has_problem && m.problem_code > 0 {
                    (format!("Problem({})", m.problem_code), Some(m.problem_code))
                } else if m.started == Some(true) {
                    ("OK".to_string(), None)
                } else if m.started == Some(false) {
                    ("Stopped".to_string(), None)
                } else {
                    ("Unknown".to_string(), None)
                };
                let parent = m.pnp_ancestry.get(1).cloned();
                let depth = compute_usb4_hop_depth(&upper, &m.pnp_ancestry, &dock_routers_on_host);
                (name, cls, st, parent, depth, prob)
            } else {
                (
                    fallback_name.to_string(),
                    "Unknown".to_string(),
                    "Unknown".to_string(),
                    None,
                    None,
                    None,
                )
            };

            let usb4_generation = extract_usb4_generation(&friendly_name);
            let router_role = classify_usb4_role(&upper).map(str::to_string);

            Some(Usb4DeviceInfo {
                instance_id: id,
                friendly_name,
                class_name,
                status,
                parent_instance_id,
                router_role,
                usb4_generation,
                hop_depth,
                problem_code,
                link_speed_gbps: None,
            })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Protects current inventory; detects requesting registered ghost devices.
    // Needs an in-memory provider with distinct present/ghost records.
    // Breadcrumb: collect_present_usb4_devices and windows::enumerate_usb4_pnp_devices.
    #[test]
    fn present_inventory_excludes_provider_ghosts() {
        let records = [("USB4\\PRESENT", true), ("USB4\\GHOST", false)];
        let devices = collect_present_usb4_devices(|present_only| {
            Ok(records
                .iter()
                .filter(|(_, present)| !present_only || *present)
                .map(|(id, _)| (*id).to_string())
                .collect())
        })
        .unwrap();
        assert_eq!(devices.len(), 1);
        assert_eq!(devices[0].instance_id, "USB4\\PRESENT");
    }

    // Protects honest classification; detects fabricated NIC or healthy status.
    // Needs present virtual-power and protocol instance fixtures.
    // Breadcrumb: collect_present_usb4_devices classification.
    #[test]
    fn virtual_power_and_protocol_instances_do_not_claim_nic_or_health() {
        let devices = collect_present_usb4_devices(|_| {
            Ok(vec![
                "USB4\\VIRTUAL_POWER_PDO\\fixture".into(),
                "USB4\\VEN_1D6B&PROT_USB4NET\\fixture".into(),
            ])
        })
        .unwrap();
        assert_eq!(devices.len(), 2);
        assert_eq!(devices[0].friendly_name, "USB4 Virtual power coordination device");
        for device in devices {
            assert_eq!(device.class_name, "Unknown");
            assert_eq!(device.status, "Unknown");
            assert!(!device.friendly_name.contains("Network Adapter"));
        }
    }

    // Protects error visibility; detects collapsing failed inventory into empty success.
    // Needs a failing provider and an independently successful empty provider.
    // Breadcrumb: collect_present_usb4_devices and collect_windows_snapshot propagation.
    #[test]
    fn provider_failure_remains_distinct_from_empty_inventory() {
        let failure = collect_present_usb4_devices(|_| anyhow::bail!("CONFIGRET fixture failure"));
        assert!(failure.unwrap_err().to_string().contains("CONFIGRET fixture failure"));
        assert!(collect_present_usb4_devices(|_| Ok(Vec::new())).unwrap().is_empty());
    }

    // Protects hub-aware USB4 topology enrichment from real CfgMgr32 metadata: root routers,
    // single/multi-hop downstream depth, generation labels, and CM_PROB_* error surfacing.
    #[test]
    fn metadata_enrichment_classifies_hubs_hops_generation_and_problem_codes() {
        let root_1 = "USB4\\ROOT_DEVICE_ROUTER&VID_8086&PID_E333\\4&root1&0&0";
        let root_2 = "USB4\\ROOT_DEVICE_ROUTER&VID_8086&PID_5781\\7&root2&0&0";
        let hub_1 = "USB4\\VID_8087&PID_5786\\8&hub&0&1";
        let hub_2 = "USB4\\VID_8087&PID_5786\\9&hub&0&2";
        let p2p_direct = "USB4\\VEN_045E&DEV_0000083F&PROT_USB4NET\\5&direct&0&1";
        let p2p_two_hub = "USB4\\VEN_045E&DEV_0000083F&PROT_USB4NET\\6&deep&0&3";
        let broken = "USB4\\VID_8087&PID_5786\\8&broken&0&4";

        let devices = collect_present_usb4_devices_with_metadata(
            |_| {
                Ok(vec![
                    root_1.into(),
                    root_2.into(),
                    hub_1.into(),
                    p2p_direct.into(),
                    p2p_two_hub.into(),
                    broken.into(),
                ])
            },
            |id| match id {
                x if x == root_1 => Some(WindowsDevNodeMetadata {
                    friendly_name: Some("USB4 Root Router (1.0)".into()),
                    class_name: Some("USB".into()),
                    started: Some(true),
                    pnp_ancestry: vec![root_1.into(), "PCI\\VEN_8086&DEV_E333\\0".into()],
                    ..Default::default()
                }),
                x if x == root_2 => Some(WindowsDevNodeMetadata {
                    friendly_name: Some("USB4 Root Router (2.0)".into()),
                    class_name: Some("USB".into()),
                    started: Some(true),
                    pnp_ancestry: vec![root_2.into(), "PCI\\VEN_8086&DEV_5781\\0".into()],
                    ..Default::default()
                }),
                x if x == hub_1 => Some(WindowsDevNodeMetadata {
                    friendly_name: Some("USB4 Router (2.0), CalDigit. Inc. - Element 5 Hub".into()),
                    class_name: Some("USB".into()),
                    started: Some(true),
                    pnp_ancestry: vec![hub_1.into(), root_2.into(), "PCI\\VEN_8086&DEV_5781\\0".into()],
                    ..Default::default()
                }),
                x if x == p2p_direct => Some(WindowsDevNodeMetadata {
                    friendly_name: Some("USB4(TM) P2P Network Adapter".into()),
                    class_name: Some("Net".into()),
                    started: Some(true),
                    pnp_ancestry: vec![p2p_direct.into(), root_1.into(), "PCI\\VEN_8086&DEV_E333\\0".into()],
                    ..Default::default()
                }),
                x if x == p2p_two_hub => Some(WindowsDevNodeMetadata {
                    friendly_name: Some("USB4(TM) P2P Network Adapter #3".into()),
                    class_name: Some("Net".into()),
                    started: Some(true),
                    pnp_ancestry: vec![
                        p2p_two_hub.into(),
                        hub_2.into(),
                        hub_1.into(),
                        root_2.into(),
                        "PCI\\VEN_8086&DEV_5781\\0".into(),
                    ],
                    ..Default::default()
                }),
                x if x == broken => Some(WindowsDevNodeMetadata {
                    device_desc: Some("USB4 Router (2.0)".into()),
                    class_name: Some("USB".into()),
                    started: Some(false),
                    has_problem: true,
                    problem_code: 10,
                    pnp_ancestry: vec![broken.into(), root_2.into()],
                    ..Default::default()
                }),
                _ => None,
            },
        )
        .unwrap();

        let by_id = |id: &str| devices.iter().find(|d| d.instance_id == id).unwrap();
        assert_eq!(by_id(root_1).router_role.as_deref(), Some("RootRouter"));
        assert_eq!(by_id(root_1).usb4_generation.as_deref(), Some("1.0"));
        assert_eq!(by_id(root_1).hop_depth, Some(0));
        assert_eq!(by_id(root_2).usb4_generation.as_deref(), Some("2.0"));

        assert_eq!(by_id(hub_1).router_role.as_deref(), Some("HubRouter"));
        assert_eq!(by_id(hub_1).hop_depth, Some(1));
        assert_eq!(by_id(hub_1).parent_instance_id.as_deref(), Some(root_2));
        assert_eq!(by_id(hub_1).status, "OK");

        assert_eq!(by_id(p2p_direct).router_role.as_deref(), Some("P2pAdapter"));
        assert_eq!(by_id(p2p_direct).hop_depth, Some(1));

        assert_eq!(by_id(p2p_two_hub).router_role.as_deref(), Some("P2pAdapter"));
        assert_eq!(by_id(p2p_two_hub).hop_depth, Some(3));
        assert_eq!(by_id(p2p_two_hub).parent_instance_id.as_deref(), Some(hub_2));

        assert_eq!(by_id(broken).status, "Problem(10)");
        assert_eq!(by_id(broken).problem_code, Some(10));
        assert_eq!(by_id(broken).friendly_name, "USB4 Router (2.0)");
    }

    // Protects: Windows USB4_MS_CM sibling-dock topology (matching identity.rs bus-prefix rule).
    // Detects: reporting HopDepth=1 for a hub-attached adapter whose dock router is a sibling,
    // and double-counting a hub that already appears in pnp_ancestry.
    #[test]
    fn hop_depth_counts_sibling_dock_routers_without_double_counting_ancestors() {
        let root = "USB4\\ROOT_DEVICE_ROUTER&VID_8086&PID_5781\\7&290E0051&0&0";
        let sibling_dock = "USB4\\VID_8087&PID_5786\\8&36E6FB2D&0&1";
        let sibling_adapter = "USB4\\VEN_045E&DEV_0000083F&PROT_USB4NET\\8&36E6FB2D&0&3";
        let direct_adapter = "USB4\\VEN_045E&DEV_0000083F&PROT_USB4NET\\4&E448B37&0&1";
        let ancestor_adapter = "USB4\\VEN_045E&DEV_0000083F&PROT_USB4NET\\8&36E6FB2D&0&5";

        let devices = collect_present_usb4_devices_with_metadata(
            |_| {
                Ok(vec![
                    root.into(),
                    sibling_dock.into(),
                    sibling_adapter.into(),
                    direct_adapter.into(),
                    ancestor_adapter.into(),
                ])
            },
            |id| match id {
                x if x == root => Some(WindowsDevNodeMetadata {
                    friendly_name: Some("USB4 Root Router (2.0)".into()),
                    started: Some(true),
                    pnp_ancestry: vec![root.into(), "PCI\\VEN_8086&DEV_5781\\0".into()],
                    ..Default::default()
                }),
                x if x == sibling_dock => Some(WindowsDevNodeMetadata {
                    friendly_name: Some("USB4 Router (2.0), Dock".into()),
                    started: Some(true),
                    pnp_ancestry: vec![sibling_dock.into(), root.into()],
                    ..Default::default()
                }),
                x if x == sibling_adapter => Some(WindowsDevNodeMetadata {
                    friendly_name: Some("USB4(TM) P2P Network Adapter".into()),
                    started: Some(true),
                    pnp_ancestry: vec![sibling_adapter.into(), root.into()],
                    ..Default::default()
                }),
                x if x == direct_adapter => Some(WindowsDevNodeMetadata {
                    friendly_name: Some("USB4(TM) P2P Network Adapter #2".into()),
                    started: Some(true),
                    pnp_ancestry: vec![direct_adapter.into(), root.into()],
                    ..Default::default()
                }),
                x if x == ancestor_adapter => Some(WindowsDevNodeMetadata {
                    friendly_name: Some("USB4(TM) P2P Network Adapter #3".into()),
                    started: Some(true),
                    pnp_ancestry: vec![ancestor_adapter.into(), sibling_dock.into(), root.into()],
                    ..Default::default()
                }),
                _ => None,
            },
        )
        .unwrap();

        let by_id = |id: &str| devices.iter().find(|d| d.instance_id == id).unwrap();
        assert_eq!(by_id(sibling_adapter).hop_depth, Some(2));
        assert_eq!(by_id(direct_adapter).hop_depth, Some(1));
        assert_eq!(by_id(ancestor_adapter).hop_depth, Some(2));
    }
}
