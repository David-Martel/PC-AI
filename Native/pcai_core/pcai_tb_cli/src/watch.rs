//! Zero-polling kernel event-driven USB4 / Thunderbolt hotplug watcher (`pcai-tb watch`).
//!
//! Uses native OS interface/address notifications instead of timer polling:
//! - Windows: `NotifyIpInterfaceChange` + `NotifyUnicastIpAddressChange` (`iphlpapi.dll`),
//!   cancelled cleanly on drop via `CancelMibChangeNotify2` before freeing the context pointer.
//! - Linux: nonblocking `NETLINK_ROUTE` multicast socket wrapped in `tokio::io::unix::AsyncFd`.

use crate::handshake::{discover_thunderbolt_peers_with_options, DiscoveredThunderboltPeer};
use crate::platform::{collect_platform_snapshot, PlatformThunderboltSnapshot};
use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HotplugEventKind {
    InitialSnapshot,
    AdapterAdded,
    AdapterRemoved,
    AdapterStateChanged,
    AdapterIndexChanged,
    AddressChanged,
    HubAdded,
    HubRemoved,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct HotplugEvent {
    pub observed_at_utc: String,
    pub kind: HotplugEventKind,
    pub trigger_source: String,
    pub reaction_latency_us: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interface_alias: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_guid: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mac_address: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interface_index: Option<u32>,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub discovered_peers: Vec<DiscoveredThunderboltPeer>,
}

#[derive(Debug, Clone)]
pub struct WatchOptions {
    pub debounce_ms: u64,
    pub max_events: Option<usize>,
    pub duration_secs: Option<u64>,
    pub discover: bool,
    pub fast_identify: bool,
    pub timeout_ms: u64,
    pub include_disconnected: bool,
    pub emit_initial: bool,
    pub compact: bool,
}

fn adapter_key(guid: &str, mac: &str, alias: &str) -> String {
    if !guid.trim().is_empty() {
        guid.trim().to_ascii_uppercase()
    } else if !mac.trim().is_empty() {
        mac.trim().to_ascii_uppercase()
    } else {
        alias.trim().to_ascii_lowercase()
    }
}

fn is_hub_device(instance_id: &str) -> bool {
    let upper = instance_id.trim().to_ascii_uppercase();
    upper.starts_with("USB4\\VID_")
        || (upper.starts_with("THUNDERBOLT/")
            && upper.strip_prefix("THUNDERBOLT/").is_some_and(|rest| {
                rest.contains('-') && !rest.ends_with("-0") && !rest.contains('.') && !rest.contains(':')
            }))
}

/// Computes structured hotplug/reconfiguration events between two snapshots.
#[must_use]
pub fn diff_snapshots(
    prev: &PlatformThunderboltSnapshot,
    next: &PlatformThunderboltSnapshot,
    trigger_source: &str,
    reaction_latency_us: u64,
) -> Vec<HotplugEvent> {
    let now = Utc::now().to_rfc3339();
    let mut events = Vec::new();

    let prev_adapters: BTreeMap<String, &_> = prev
        .adapters
        .iter()
        .map(|a| (adapter_key(&a.adapter_guid, &a.mac_address, &a.interface_alias), a))
        .collect();
    let next_adapters: BTreeMap<String, &_> = next
        .adapters
        .iter()
        .map(|a| (adapter_key(&a.adapter_guid, &a.mac_address, &a.interface_alias), a))
        .collect();

    for (key, a) in &next_adapters {
        if let Some(old) = prev_adapters.get(key) {
            if !old.operational_status.eq_ignore_ascii_case(&a.operational_status) {
                events.push(HotplugEvent {
                    observed_at_utc: now.clone(),
                    kind: HotplugEventKind::AdapterStateChanged,
                    trigger_source: trigger_source.to_string(),
                    reaction_latency_us,
                    interface_alias: Some(a.interface_alias.clone()),
                    adapter_guid: Some(a.adapter_guid.clone()),
                    mac_address: Some(a.mac_address.clone()),
                    interface_index: Some(a.interface_index),
                    detail: format!("state {} -> {}", old.operational_status, a.operational_status),
                    discovered_peers: Vec::new(),
                });
            }
            if old.interface_index != a.interface_index {
                events.push(HotplugEvent {
                    observed_at_utc: now.clone(),
                    kind: HotplugEventKind::AdapterIndexChanged,
                    trigger_source: trigger_source.to_string(),
                    reaction_latency_us,
                    interface_alias: Some(a.interface_alias.clone()),
                    adapter_guid: Some(a.adapter_guid.clone()),
                    mac_address: Some(a.mac_address.clone()),
                    interface_index: Some(a.interface_index),
                    detail: format!("ifIndex {} -> {}", old.interface_index, a.interface_index),
                    discovered_peers: Vec::new(),
                });
            }
            let old_addrs: BTreeSet<String> = old.addresses.iter().map(|e| e.address.to_ascii_lowercase()).collect();
            let new_addrs: BTreeSet<String> = a.addresses.iter().map(|e| e.address.to_ascii_lowercase()).collect();
            if old_addrs != new_addrs {
                let added: Vec<&str> = new_addrs.difference(&old_addrs).map(String::as_str).collect();
                let removed: Vec<&str> = old_addrs.difference(&new_addrs).map(String::as_str).collect();
                events.push(HotplugEvent {
                    observed_at_utc: now.clone(),
                    kind: HotplugEventKind::AddressChanged,
                    trigger_source: trigger_source.to_string(),
                    reaction_latency_us,
                    interface_alias: Some(a.interface_alias.clone()),
                    adapter_guid: Some(a.adapter_guid.clone()),
                    mac_address: Some(a.mac_address.clone()),
                    interface_index: Some(a.interface_index),
                    detail: format!("added={added:?} removed={removed:?}"),
                    discovered_peers: Vec::new(),
                });
            }
        } else {
            events.push(HotplugEvent {
                observed_at_utc: now.clone(),
                kind: HotplugEventKind::AdapterAdded,
                trigger_source: trigger_source.to_string(),
                reaction_latency_us,
                interface_alias: Some(a.interface_alias.clone()),
                adapter_guid: Some(a.adapter_guid.clone()),
                mac_address: Some(a.mac_address.clone()),
                interface_index: Some(a.interface_index),
                detail: format!("status={} speed_gbps={}", a.operational_status, a.link_speed_gbps),
                discovered_peers: Vec::new(),
            });
        }
    }

    for (key, old) in &prev_adapters {
        if !next_adapters.contains_key(key) {
            events.push(HotplugEvent {
                observed_at_utc: now.clone(),
                kind: HotplugEventKind::AdapterRemoved,
                trigger_source: trigger_source.to_string(),
                reaction_latency_us,
                interface_alias: Some(old.interface_alias.clone()),
                adapter_guid: Some(old.adapter_guid.clone()),
                mac_address: Some(old.mac_address.clone()),
                interface_index: Some(old.interface_index),
                detail: "USB4 adapter detached".to_string(),
                discovered_peers: Vec::new(),
            });
        }
    }

    let prev_hubs: BTreeMap<String, &str> = prev
        .usb4_devices
        .iter()
        .filter(|d| is_hub_device(&d.instance_id))
        .map(|d| (d.instance_id.to_ascii_uppercase(), d.friendly_name.as_str()))
        .collect();
    let next_hubs: BTreeMap<String, &str> = next
        .usb4_devices
        .iter()
        .filter(|d| is_hub_device(&d.instance_id))
        .map(|d| (d.instance_id.to_ascii_uppercase(), d.friendly_name.as_str()))
        .collect();

    for (id, name) in &next_hubs {
        if !prev_hubs.contains_key(id) {
            events.push(HotplugEvent {
                observed_at_utc: now.clone(),
                kind: HotplugEventKind::HubAdded,
                trigger_source: trigger_source.to_string(),
                reaction_latency_us,
                interface_alias: None,
                adapter_guid: None,
                mac_address: None,
                interface_index: None,
                detail: format!("{id} ({name})"),
                discovered_peers: Vec::new(),
            });
        }
    }
    for (id, name) in &prev_hubs {
        if !next_hubs.contains_key(id) {
            events.push(HotplugEvent {
                observed_at_utc: now.clone(),
                kind: HotplugEventKind::HubRemoved,
                trigger_source: trigger_source.to_string(),
                reaction_latency_us,
                interface_alias: None,
                adapter_guid: None,
                mac_address: None,
                interface_index: None,
                detail: format!("{id} ({name})"),
                discovered_peers: Vec::new(),
            });
        }
    }

    events
}

fn emit_ndjson<W: Write>(writer: &mut W, event: &HotplugEvent, compact: bool) -> Result<()> {
    let line = if compact {
        serde_json::to_string(event)?
    } else {
        serde_json::to_string_pretty(event)?
    };
    writeln!(writer, "{line}")?;
    writer.flush()?;
    Ok(())
}

fn emit_ndjson_stdout(event: &HotplugEvent, compact: bool) -> Result<()> {
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    emit_ndjson(&mut out, event, compact)
}

#[cfg(target_os = "windows")]
mod backend {
    use super::*;
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::Arc;
    use tokio::sync::Notify;
    use windows_sys::Win32::Foundation::{HANDLE, NO_ERROR};
    use windows_sys::Win32::NetworkManagement::IpHelper::{
        CancelMibChangeNotify2, NotifyIpInterfaceChange, NotifyUnicastIpAddressChange, MIB_IPINTERFACE_ROW,
        MIB_NOTIFICATION_TYPE, MIB_UNICASTIPADDRESS_ROW,
    };
    use windows_sys::Win32::Networking::WinSock::AF_UNSPEC;

    unsafe extern "system" fn on_ip_interface_change(
        caller_context: *const c_void,
        _row: *const MIB_IPINTERFACE_ROW,
        _notification_type: MIB_NOTIFICATION_TYPE,
    ) {
        if !caller_context.is_null() {
            // SAFETY: Context pointer stays alive until `CancelMibChangeNotify2` returns in `Drop`.
            let notify = unsafe { &*(caller_context.cast::<Notify>()) };
            notify.notify_one();
        }
    }

    unsafe extern "system" fn on_unicast_addr_change(
        caller_context: *const c_void,
        _row: *const MIB_UNICASTIPADDRESS_ROW,
        _notification_type: MIB_NOTIFICATION_TYPE,
    ) {
        if !caller_context.is_null() {
            // SAFETY: Context pointer stays alive until `CancelMibChangeNotify2` returns in `Drop`.
            let notify = unsafe { &*(caller_context.cast::<Notify>()) };
            notify.notify_one();
        }
    }

    pub struct KernelHotplugWatcher {
        if_handle: HANDLE,
        addr_handle: HANDLE,
        context_ptr: *const Notify,
        pub notify: Arc<Notify>,
    }

    // SAFETY: Windows IpHelper handles are process-global opaque handles and `Arc<Notify>` is Send + Sync.
    unsafe impl Send for KernelHotplugWatcher {}

    impl KernelHotplugWatcher {
        pub fn register() -> Result<Self> {
            let notify = Arc::new(Notify::new());
            let context_ptr = Arc::into_raw(Arc::clone(&notify));
            let mut if_handle: HANDLE = ptr::null_mut();
            let mut addr_handle: HANDLE = ptr::null_mut();

            // SAFETY: `context_ptr` remains valid until `Drop` cancels both callbacks before freeing it.
            let rc_if = unsafe {
                NotifyIpInterfaceChange(
                    AF_UNSPEC,
                    Some(on_ip_interface_change),
                    context_ptr.cast(),
                    0,
                    &mut if_handle,
                )
            };
            if rc_if != NO_ERROR {
                // SAFETY: Neither callback was registered, so reclaim the raw `Arc`.
                unsafe { drop(Arc::from_raw(context_ptr)) };
                anyhow::bail!("NotifyIpInterfaceChange failed with Win32 error {rc_if}");
            }

            // SAFETY: `context_ptr` remains valid until `Drop` (or error cleanup below) cancels both callbacks.
            let rc_addr = unsafe {
                NotifyUnicastIpAddressChange(
                    AF_UNSPEC,
                    Some(on_unicast_addr_change),
                    context_ptr.cast(),
                    0,
                    &mut addr_handle,
                )
            };
            if rc_addr != NO_ERROR {
                // SAFETY: Reclaim `context_ptr` only if `CancelMibChangeNotify2` succeeds with
                // `NO_ERROR`. If cancellation fails, intentionally leak the `Arc` so a still-live
                // Win32 callback cannot dereference freed memory.
                unsafe {
                    let cancel_rc = CancelMibChangeNotify2(if_handle);
                    if cancel_rc == NO_ERROR {
                        drop(Arc::from_raw(context_ptr));
                    }
                }
                anyhow::bail!("NotifyUnicastIpAddressChange failed with Win32 error {rc_addr}");
            }

            Ok(Self {
                if_handle,
                addr_handle,
                context_ptr,
                notify,
            })
        }

        pub fn trigger_source(&self) -> &'static str {
            "win32-iphelper-notify"
        }

        pub async fn wait_for_change(&self) -> Result<()> {
            self.notify.notified().await;
            Ok(())
        }
    }

    impl Drop for KernelHotplugWatcher {
        fn drop(&mut self) {
            // SAFETY: Cancel both callbacks synchronously and reclaim `context_ptr` ONLY when
            // every cancellation returns `NO_ERROR`; otherwise intentionally leak the `Arc` so
            // no live Win32 callback can execute against freed memory.
            unsafe {
                let mut all_cancelled = true;
                if !self.if_handle.is_null() && CancelMibChangeNotify2(self.if_handle) != NO_ERROR {
                    all_cancelled = false;
                }
                if !self.addr_handle.is_null() && CancelMibChangeNotify2(self.addr_handle) != NO_ERROR {
                    all_cancelled = false;
                }
                if all_cancelled && !self.context_ptr.is_null() {
                    drop(Arc::from_raw(self.context_ptr));
                }
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod backend {
    use super::*;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use tokio::io::unix::AsyncFd;

    struct RawNetlink(OwnedFd);

    impl AsRawFd for RawNetlink {
        fn as_raw_fd(&self) -> std::os::fd::RawFd {
            self.0.as_raw_fd()
        }
    }

    pub struct KernelHotplugWatcher {
        async_fd: AsyncFd<RawNetlink>,
    }

    impl KernelHotplugWatcher {
        pub fn register() -> Result<Self> {
            // SAFETY: Standard Linux NETLINK_ROUTE nonblocking socket creation and bind.
            unsafe {
                let fd = libc::socket(
                    libc::AF_NETLINK,
                    libc::SOCK_RAW | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
                    libc::NETLINK_ROUTE,
                );
                if fd < 0 {
                    anyhow::bail!("NETLINK_ROUTE socket failed: {}", std::io::Error::last_os_error());
                }
                let owned = OwnedFd::from_raw_fd(fd);
                let mut sa: libc::sockaddr_nl = std::mem::zeroed();
                sa.nl_family = libc::AF_NETLINK as u16;
                sa.nl_groups = (libc::RTMGRP_LINK | libc::RTMGRP_IPV4_IFADDR | libc::RTMGRP_IPV6_IFADDR) as u32;
                let rc = libc::bind(
                    owned.as_raw_fd(),
                    (&sa as *const libc::sockaddr_nl).cast(),
                    std::mem::size_of::<libc::sockaddr_nl>() as libc::socklen_t,
                );
                if rc != 0 {
                    anyhow::bail!("NETLINK_ROUTE bind failed: {}", std::io::Error::last_os_error());
                }
                Ok(Self {
                    async_fd: AsyncFd::new(RawNetlink(owned))?,
                })
            }
        }

        pub fn trigger_source(&self) -> &'static str {
            "linux-netlink-route"
        }

        pub async fn wait_for_change(&self) -> Result<()> {
            loop {
                let mut guard = self
                    .async_fd
                    .readable()
                    .await
                    .map_err(|e| anyhow::anyhow!("NETLINK_ROUTE async readiness failed: {e}"))?;
                let mut buf = [0u8; 4096];
                let mut saw_packet = false;
                loop {
                    // SAFETY: Reading from our owned nonblocking netlink descriptor into stack buffer.
                    let n = unsafe { libc::recv(guard.get_inner().as_raw_fd(), buf.as_mut_ptr().cast(), buf.len(), 0) };
                    if n > 0 {
                        saw_packet = true;
                        continue;
                    }
                    if n == 0 {
                        guard.clear_ready();
                        break;
                    }
                    let err = std::io::Error::last_os_error();
                    if err.kind() == std::io::ErrorKind::WouldBlock {
                        guard.clear_ready();
                        break;
                    }
                    if err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    // Per netlink(7), ENOBUFS means kernel events were dropped; keep draining
                    // queued packets until WouldBlock so the socket clears congestion and
                    // readiness stays accurate, then trigger a resync snapshot.
                    if err.raw_os_error() == Some(libc::ENOBUFS) {
                        saw_packet = true;
                        continue;
                    }
                    guard.clear_ready();
                    return Err(anyhow::anyhow!("NETLINK_ROUTE recv failed: {err}"));
                }
                if saw_packet {
                    return Ok(());
                }
            }
        }
    }
}

/// Runs the zero-polling hotplug watcher loop, emitting NDJSON events to stdout.
pub async fn run_watch(opts: WatchOptions, registry_path: Option<&Path>) -> Result<usize> {
    let watcher = backend::KernelHotplugWatcher::register()?;
    let trigger_source = watcher.trigger_source();
    let mut prev = collect_platform_snapshot(opts.include_disconnected)?;
    let mut emitted = 0usize;

    if opts.emit_initial {
        let init_event = HotplugEvent {
            observed_at_utc: Utc::now().to_rfc3339(),
            kind: HotplugEventKind::InitialSnapshot,
            trigger_source: "initial-snapshot".to_string(),
            reaction_latency_us: prev.collection_latency_us,
            interface_alias: None,
            adapter_guid: None,
            mac_address: None,
            interface_index: None,
            detail: format!(
                "adapters={} usb4_devices={}",
                prev.adapters.len(),
                prev.usb4_devices.len()
            ),
            discovered_peers: Vec::new(),
        };
        emit_ndjson_stdout(&init_event, opts.compact)?;
        emitted += 1;
        if opts.max_events.is_some_and(|max| emitted >= max) {
            return Ok(emitted);
        }
    }

    let deadline = opts
        .duration_secs
        .map(|secs| Instant::now() + Duration::from_secs(secs));
    let debounce = Duration::from_millis(opts.debounce_ms);

    loop {
        if let Some(end) = deadline {
            let Some(remaining) = end.checked_duration_since(Instant::now()) else {
                break;
            };
            match tokio::time::timeout(remaining, watcher.wait_for_change()).await {
                Ok(res) => res?,
                Err(_) => break,
            }
        } else {
            watcher.wait_for_change().await?;
        }

        let trigger_instant = Instant::now();
        if !debounce.is_zero() {
            tokio::time::sleep(debounce).await;
        }
        let next = collect_platform_snapshot(opts.include_disconnected)?;
        let reaction_us = trigger_instant.elapsed().as_micros() as u64;
        let mut events = diff_snapshots(&prev, &next, trigger_source, reaction_us);
        prev = next;

        if events.is_empty() {
            continue;
        }

        let should_discover = opts.discover
            && events.iter().any(|e| {
                matches!(
                    e.kind,
                    HotplugEventKind::AdapterAdded
                        | HotplugEventKind::AdapterStateChanged
                        | HotplugEventKind::AddressChanged
                )
            });

        if should_discover {
            let peers = match discover_thunderbolt_peers_with_options(
                opts.include_disconnected,
                opts.timeout_ms,
                false,
                opts.fast_identify,
                registry_path,
            )
            .await
            {
                Ok(found) => found,
                Err(err) => {
                    eprintln!(
                        "{}",
                        serde_json::json!({
                            "level": "warn",
                            "component": "pcai-tb watch",
                            "event": "discover_failed",
                            "error": err.to_string(),
                        })
                    );
                    Vec::new()
                }
            };
            if !peers.is_empty() {
                if let Some(target_ev) = events.iter_mut().find(|e| {
                    matches!(
                        e.kind,
                        HotplugEventKind::AdapterAdded
                            | HotplugEventKind::AdapterStateChanged
                            | HotplugEventKind::AddressChanged
                    )
                }) {
                    target_ev.discovered_peers = peers;
                }
            }
        }

        for ev in events {
            emit_ndjson_stdout(&ev, opts.compact)?;
            emitted += 1;
            if opts.max_events.is_some_and(|max| emitted >= max) {
                return Ok(emitted);
            }
        }
    }

    Ok(emitted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::{AdapterAddressEntry, ThunderboltAdapterState, Usb4DeviceInfo};

    fn make_adapter(alias: &str, guid: &str, idx: u32, status: &str, addr: &str) -> ThunderboltAdapterState {
        ThunderboltAdapterState {
            interface_index: idx,
            interface_alias: alias.to_string(),
            interface_description: "USB4(TM) P2P Network Adapter".to_string(),
            adapter_guid: guid.to_string(),
            mac_address: "00-00-5E-00-53-01".to_string(),
            operational_status: status.to_string(),
            speed_known: true,
            transmit_link_speed_bps: 20_000_000_000,
            receive_link_speed_bps: 20_000_000_000,
            link_speed_gbps: 20.0,
            ipv4_mtu_bytes: 62000,
            ipv6_mtu_bytes: 62000,
            metric_known: true,
            ipv4_metric: 15,
            ipv6_metric: 15,
            xdomain_peer_device_name: None,
            xdomain_peer_unique_id: None,
            external_owner: None,
            addresses: vec![AdapterAddressEntry {
                address: addr.to_string(),
                address_family: "IPv4".to_string(),
                prefix_length: 30,
                is_link_local: false,
                is_ula: false,
                is_apipa: false,
            }],
            neighbors: vec![],
        }
    }

    fn make_snapshot(adapters: Vec<ThunderboltAdapterState>, hubs: Vec<(&str, &str)>) -> PlatformThunderboltSnapshot {
        PlatformThunderboltSnapshot {
            computer_name: "example-peer-a".to_string(),
            os_family: "windows".to_string(),
            architecture: "x86_64".to_string(),
            collection_latency_us: 1000,
            usb4_devices: hubs
                .into_iter()
                .map(|(id, name)| Usb4DeviceInfo {
                    instance_id: id.to_string(),
                    friendly_name: name.to_string(),
                    class_name: "USB".to_string(),
                    status: "OK".to_string(),
                })
                .collect(),
            adapters,
        }
    }

    #[test]
    fn test_diff_snapshots_detects_all_hotplug_transitions_and_noop() {
        let base = make_snapshot(
            vec![make_adapter(
                "Ethernet 7",
                "{11111111-2222-3333-4444-555555555555}",
                77,
                "Up",
                "192.0.2.5",
            )],
            vec![("USB4\\VID_8087&PID_5786\\8&1&0&1", "TB5 Hub A")],
        );
        assert!(diff_snapshots(&base, &base, "test", 100).is_empty());

        let changed = make_snapshot(
            vec![
                make_adapter(
                    "Ethernet 7",
                    "{11111111-2222-3333-4444-555555555555}",
                    88,
                    "Down",
                    "192.0.2.9",
                ),
                make_adapter(
                    "Ethernet 9",
                    "{AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE}",
                    91,
                    "Up",
                    "192.0.2.13",
                ),
            ],
            vec![("USB4\\VID_8087&PID_5786\\8&2&0&3", "TB5 Hub B")],
        );
        let kinds: Vec<HotplugEventKind> = diff_snapshots(&base, &changed, "test", 250)
            .into_iter()
            .map(|e| e.kind)
            .collect();
        assert!(kinds.contains(&HotplugEventKind::AdapterStateChanged));
        assert!(kinds.contains(&HotplugEventKind::AdapterIndexChanged));
        assert!(kinds.contains(&HotplugEventKind::AddressChanged));
        assert!(kinds.contains(&HotplugEventKind::AdapterAdded));
        assert!(kinds.contains(&HotplugEventKind::HubAdded));
        assert!(kinds.contains(&HotplugEventKind::HubRemoved));

        let removed = make_snapshot(vec![], vec![]);
        let rem_kinds: Vec<HotplugEventKind> = diff_snapshots(&base, &removed, "test", 50)
            .into_iter()
            .map(|e| e.kind)
            .collect();
        assert!(rem_kinds.contains(&HotplugEventKind::AdapterRemoved));
        assert!(rem_kinds.contains(&HotplugEventKind::HubRemoved));
    }

    #[test]
    fn test_is_hub_device_excludes_retimers_roots_and_xdomain_services() {
        assert!(is_hub_device("USB4\\VID_8087&PID_5786\\8&1&0&1"));
        assert!(is_hub_device("thunderbolt/1-1"));
        assert!(is_hub_device("thunderbolt/1-301"));
        assert!(!is_hub_device("thunderbolt/0-0"));
        assert!(!is_hub_device("thunderbolt/domain0"));
        assert!(!is_hub_device("thunderbolt/0-0:1.1"));
        assert!(!is_hub_device("thunderbolt/1-301:3.1"));
        assert!(!is_hub_device("thunderbolt/1-301.0"));
    }

    #[cfg(target_os = "windows")]
    #[tokio::test]
    async fn test_windows_kernel_watcher_registers_and_cancels_cleanly() {
        let watcher = backend::KernelHotplugWatcher::register().expect("register win32 IpHelper callbacks");
        assert_eq!(watcher.trigger_source(), "win32-iphelper-notify");
        drop(watcher);
    }

    #[cfg(not(target_os = "windows"))]
    #[tokio::test]
    async fn test_linux_netlink_watcher_registers_and_drops_cleanly() {
        let watcher = backend::KernelHotplugWatcher::register().expect("register NETLINK_ROUTE watcher");
        assert_eq!(watcher.trigger_source(), "linux-netlink-route");
        drop(watcher);
    }
}
