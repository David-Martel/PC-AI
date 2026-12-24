use crate::address_plane::{
    collect_live_routing_table, evaluate, AddressPlaneConfig, AddressPlaneReport, GuardedRunner, LiveRoutingTable,
    OwnedInterfaces, Severity,
};
use crate::handshake::{discover_repair_peers, discover_thunderbolt_peers, DiscoveredThunderboltPeer};
use crate::identity::{
    compute_commutative_pairwise_ipv4_in, load_peer_registry_checked, resolve_peer_identity, resolve_registry_location,
    RegistryOrigin, ThunderboltPeerIdentity,
};
use crate::platform::hidden_command;
use crate::platform::{collect_platform_snapshot, verify_live_adapter_identity, ThunderboltAdapterState};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

pub trait CommandRunner: Send + Sync {
    fn run(&self, program: &str, args: &[&str]) -> (bool, String);
}

pub struct StdCommandRunner;

impl CommandRunner for StdCommandRunner {
    fn run(&self, program: &str, args: &[&str]) -> (bool, String) {
        match hidden_command(program).args(args).output() {
            Ok(out) => {
                let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                let combined = if stderr.is_empty() {
                    stdout
                } else if stdout.is_empty() {
                    stderr
                } else {
                    format!("{stdout} | {stderr}")
                };
                (out.status.success(), combined)
            }
            Err(e) => (false, e.to_string()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct PlannedAction {
    pub interface_index: u32,
    pub interface_alias: String,
    pub category: String,
    pub target: String,
    pub already_in_desired_state: bool,
    pub applied: bool,
    pub command_summary: String,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct ThunderboltRegistrationReport {
    pub computer_name: String,
    pub os_family: String,
    pub architecture: String,
    pub apply_mode: bool,
    pub overall_success: bool,
    pub failed_action_count: usize,
    pub rolled_back: bool,
    pub rollback_actions: Vec<String>,
    pub local_identity: ThunderboltPeerIdentity,
    pub adapters: Vec<ThunderboltAdapterState>,
    pub discovered_peers: Vec<DiscoveredThunderboltPeer>,
    pub actions: Vec<PlannedAction>,
    /// Address-plane findings (Tailscale, Docker, live-route overlaps, metric tie). A refusal also adds an
    /// `AddressPlaneGate` action, so `--apply` exits nonzero without changing anything.
    #[serde(default)]
    pub address_plane: AddressPlaneReport,
}

pub fn check_applied_actions(actions: &[PlannedAction]) -> Result<()> {
    let failures: Vec<String> = actions
        .iter()
        .filter(|a| a.error.is_some() || (!a.already_in_desired_state && !a.applied))
        .map(|a| {
            format!(
                "{} on {} (ifIndex {}): {}",
                a.category,
                a.interface_alias,
                a.interface_index,
                a.error.as_deref().unwrap_or("action was not applied")
            )
        })
        .collect();
    if !failures.is_empty() {
        anyhow::bail!(
            "One or more adapter configuration actions failed: {}",
            failures.join("; ")
        );
    }
    Ok(())
}

fn ipv6_addrs_equal(a: &str, b: &str) -> bool {
    fn strip(s: &str) -> &str {
        s.split('%').next().unwrap_or(s).split('/').next().unwrap_or(s).trim()
    }
    let sa = strip(a);
    let sb = strip(b);
    if sa.eq_ignore_ascii_case(sb) {
        return true;
    }
    match (sa.parse::<std::net::Ipv6Addr>(), sb.parse::<std::net::Ipv6Addr>()) {
        (Ok(ia), Ok(ib)) => ia == ib,
        _ => false,
    }
}

fn apply_ipv6_address_on_interface<R: CommandRunner>(
    runner: &R,
    if_index: u32,
    if_alias: &str,
    addr: &str,
    prefix_len: u8,
) -> (bool, String) {
    #[cfg(target_os = "windows")]
    {
        let idx_str = if_index.to_string();
        let addr_with_prefix = format!("{addr}/{prefix_len}");
        let _ = if_alias;
        runner.run(
            "netsh",
            &[
                "interface",
                "ipv6",
                "add",
                "address",
                &format!("interface={idx_str}"),
                &format!("address={addr_with_prefix}"),
            ],
        )
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = if_index;
        let cidr = format!("{addr}/{prefix_len}");
        runner.run("ip", &["-6", "addr", "replace", &cidr, "dev", if_alias])
    }
}

fn remove_ipv6_address_on_interface<R: CommandRunner>(
    runner: &R,
    if_index: u32,
    if_alias: &str,
    cidr: &str,
) -> (bool, String) {
    #[cfg(target_os = "windows")]
    {
        let idx_str = if_index.to_string();
        let addr_only = cidr.split('/').next().unwrap_or(cidr);
        let _ = if_alias;
        runner.run(
            "netsh",
            &[
                "interface",
                "ipv6",
                "delete",
                "address",
                &format!("interface={idx_str}"),
                &format!("address={addr_only}"),
            ],
        )
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = if_index;
        runner.run("ip", &["-6", "addr", "del", cidr, "dev", if_alias])
    }
}

#[cfg_attr(not(windows), allow(dead_code, reason = "Windows-only network configuration helper"))]
fn prefix_len_to_netmask(prefix_len: u8) -> String {
    let clamped = prefix_len.min(32);
    let bits = if clamped == 0 {
        0u32
    } else {
        !0u32 << (32 - u32::from(clamped))
    };
    std::net::Ipv4Addr::from(bits).to_string()
}

fn apply_ipv4_address_on_interface<R: CommandRunner>(
    runner: &R,
    if_index: u32,
    if_alias: &str,
    addr: &str,
    prefix_len: u8,
) -> (bool, String) {
    #[cfg(target_os = "windows")]
    {
        let idx_str = if_index.to_string();
        let mask = prefix_len_to_netmask(prefix_len);
        let _ = if_alias;
        runner.run(
            "netsh",
            &[
                "interface",
                "ipv4",
                "add",
                "address",
                &format!("name={idx_str}"),
                &format!("addr={addr}"),
                &format!("mask={mask}"),
            ],
        )
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = if_index;
        let cidr = format!("{addr}/{prefix_len}");
        runner.run("ip", &["-4", "addr", "replace", &cidr, "dev", if_alias])
    }
}

fn remove_ipv4_address_on_interface<R: CommandRunner>(
    runner: &R,
    if_index: u32,
    if_alias: &str,
    cidr: &str,
) -> (bool, String) {
    #[cfg(target_os = "windows")]
    {
        let idx_str = if_index.to_string();
        let addr_only = cidr.split('/').next().unwrap_or(cidr);
        let _ = if_alias;
        runner.run(
            "netsh",
            &[
                "interface",
                "ipv4",
                "delete",
                "address",
                &format!("name={idx_str}"),
                &format!("addr={addr_only}"),
            ],
        )
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = if_index;
        runner.run("ip", &["-4", "addr", "del", cidr, "dev", if_alias])
    }
}

#[derive(Default)]
struct InterfaceMtuRollback {
    ipv4: Option<u32>,
    #[cfg(windows)]
    ipv6: Option<u32>,
}

#[cfg(windows)]
fn set_windows_interface_mtu<R: CommandRunner>(
    runner: &R,
    if_index: u32,
    family: &str,
    mtu: u32,
) -> (bool, bool, String) {
    let idx_str = if_index.to_string();
    let mtu_arg = format!("mtu={mtu}");
    let (ok_active, msg_active) = runner.run(
        "netsh",
        &[
            "interface",
            family,
            "set",
            "subinterface",
            &idx_str,
            &mtu_arg,
            "store=active",
        ],
    );
    let (ok_persistent, msg_persistent) = runner.run(
        "netsh",
        &[
            "interface",
            family,
            "set",
            "subinterface",
            &idx_str,
            &mtu_arg,
            "store=persistent",
        ],
    );
    (
        ok_active && ok_persistent,
        ok_active || ok_persistent,
        format!("active:{msg_active} persistent:{msg_persistent}"),
    )
}

#[cfg(not(windows))]
fn set_linux_interface_mtu<R: CommandRunner>(runner: &R, if_alias: &str, mtu: u32) -> (bool, String) {
    runner.run("ip", &["link", "set", "dev", if_alias, "mtu", &mtu.to_string()])
}

fn apply_interface_mtu<R: CommandRunner>(
    runner: &R,
    adapter: &ThunderboltAdapterState,
    mtu: u32,
) -> (InterfaceMtuRollback, Option<String>) {
    #[cfg(target_os = "windows")]
    {
        let previous4 = adapter.ipv4_mtu_bytes;
        let previous6 = adapter.ipv6_mtu_bytes;
        if previous4 == 0 || previous6 == 0 {
            return (
                InterfaceMtuRollback::default(),
                Some("Cannot change interface MTU without the current IPv4 and IPv6 values.".to_string()),
            );
        }

        let index = adapter.interface_index;
        let (ok4, mutated4, msg4) = if previous4 == mtu {
            (true, false, "unchanged".to_string())
        } else {
            set_windows_interface_mtu(runner, index, "ipv4", mtu)
        };
        let (ok6, mutated6, msg6) = if previous6 == mtu {
            (true, false, "unchanged".to_string())
        } else {
            set_windows_interface_mtu(runner, index, "ipv6", mtu)
        };
        (
            InterfaceMtuRollback {
                ipv4: (mutated4 && previous4 != mtu).then_some(previous4),
                ipv6: (mutated6 && previous6 != mtu).then_some(previous6),
            },
            (!(ok4 && ok6)).then(|| format!("v4:{msg4} v6:{msg6}")),
        )
    }
    #[cfg(not(target_os = "windows"))]
    {
        let (ok, msg) = set_linux_interface_mtu(runner, &adapter.interface_alias, mtu);
        (
            InterfaceMtuRollback {
                ipv4: (ok && adapter.ipv4_mtu_bytes > 0).then_some(adapter.ipv4_mtu_bytes),
            },
            (!ok).then_some(msg),
        )
    }
}

fn rollback_interface_mtu<R: CommandRunner>(
    runner: &R,
    adapter: &ThunderboltAdapterState,
    previous: &InterfaceMtuRollback,
    rollback_log: &mut Vec<String>,
) {
    let index = adapter.interface_index;
    let alias = &adapter.interface_alias;
    #[cfg(windows)]
    for (family, mtu) in [("ipv6", previous.ipv6), ("ipv4", previous.ipv4)] {
        if let Some(mtu) = mtu {
            let (ok, _, msg) = set_windows_interface_mtu(runner, index, family, mtu);
            rollback_log.push(format!(
                "Rollback InterfaceMtu to {mtu} ({family}) on {alias} (ifIndex {index}): ok={ok} ({msg})"
            ));
        }
    }
    #[cfg(not(windows))]
    if let Some(mtu) = previous.ipv4 {
        let (ok, msg) = set_linux_interface_mtu(runner, alias, mtu);
        rollback_log.push(format!(
            "Rollback InterfaceMtu to {mtu} on {alias} (ifIndex {index}): ok={ok} ({msg})"
        ));
    }
}

#[derive(Default)]
#[cfg_attr(not(windows), allow(dead_code, reason = "Windows-only network configuration helper"))]
struct InterfaceMetricRollback {
    ipv4: Option<u32>,
    ipv6: Option<u32>,
}

#[cfg(windows)]
fn set_windows_interface_metric<R: CommandRunner>(
    runner: &R,
    if_index: u32,
    family: &str,
    metric: u32,
) -> (bool, bool, String) {
    let idx_str = if_index.to_string();
    let metric_arg = format!("metric={metric}");
    let (ok_active, msg_active) = runner.run(
        "netsh",
        &[
            "interface",
            family,
            "set",
            "interface",
            &idx_str,
            &metric_arg,
            "store=active",
        ],
    );
    let (ok_persistent, msg_persistent) = runner.run(
        "netsh",
        &[
            "interface",
            family,
            "set",
            "interface",
            &idx_str,
            &metric_arg,
            "store=persistent",
        ],
    );
    (
        ok_active && ok_persistent,
        ok_active || ok_persistent,
        format!("active:{msg_active} persistent:{msg_persistent}"),
    )
}

fn apply_interface_metric<R: CommandRunner>(
    runner: &R,
    adapter: &ThunderboltAdapterState,
    metric: u32,
) -> (InterfaceMetricRollback, Option<String>) {
    #[cfg(target_os = "windows")]
    {
        let index = adapter.interface_index;
        let previous4 = adapter.metric_known.then_some(adapter.ipv4_metric).filter(|&m| m > 0);
        let previous6 = adapter.metric_known.then_some(adapter.ipv6_metric).filter(|&m| m > 0);

        let (ok4, mutated4, msg4) = if previous4 == Some(metric) {
            (true, false, "unchanged".to_string())
        } else {
            set_windows_interface_metric(runner, index, "ipv4", metric)
        };
        let (ok6, mutated6, msg6) = if previous6 == Some(metric) {
            (true, false, "unchanged".to_string())
        } else {
            set_windows_interface_metric(runner, index, "ipv6", metric)
        };
        (
            InterfaceMetricRollback {
                ipv4: mutated4.then_some(previous4).flatten(),
                ipv6: mutated6.then_some(previous6).flatten(),
            },
            (!(ok4 && ok6)).then(|| format!("v4:{msg4} v6:{msg6}")),
        )
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (runner, adapter, metric);
        (InterfaceMetricRollback::default(), None)
    }
}

fn rollback_interface_metric<R: CommandRunner>(
    runner: &R,
    adapter: &ThunderboltAdapterState,
    previous: &InterfaceMetricRollback,
    rollback_log: &mut Vec<String>,
) {
    #[cfg(windows)]
    {
        let index = adapter.interface_index;
        let alias = &adapter.interface_alias;
        for (family, metric) in [("ipv6", previous.ipv6), ("ipv4", previous.ipv4)] {
            if let Some(metric) = metric {
                let (ok, _, msg) = set_windows_interface_metric(runner, index, family, metric);
                rollback_log.push(format!(
                    "Rollback InterfaceMetric to {metric} ({family}) on {alias} (ifIndex {index}): ok={ok} ({msg})"
                ));
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (runner, adapter, previous, rollback_log);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Ipv6HostRouteRollback {
    /// Delete the exact /128 route entry created by this invocation:
    /// - Windows: on-link `::` nexthop (`netsh interface ipv6 delete route <prefix> <idx> ::`)
    /// - Linux: exact `(prefix, dev, metric)` entry (`ip -6 route del <prefix> dev <alias> metric <m>`)
    DeleteCreated { prefix: String, metric: u32 },
    /// Restore the prior metric of a pre-existing Windows on-link `::` route updated via `set route`.
    #[cfg_attr(not(windows), allow(dead_code, reason = "Windows-only network configuration helper"))]
    RestoreWindowsOnLinkMetric { prefix: String, previous_metric: u32 },
}

#[cfg_attr(windows, allow(dead_code, reason = "Linux-only network configuration helper"))]
fn linux_metric_slot_known_absent(
    installed_routes: Option<&std::collections::BTreeMap<std::net::Ipv6Addr, Vec<InstalledIpv6HostRoute>>>,
    ip: Option<std::net::Ipv6Addr>,
    target_metric: u32,
) -> bool {
    let Some(installed) = installed_routes else {
        return false;
    };
    let Some(addr) = ip else {
        return false;
    };
    installed
        .get(&addr)
        // An entry whose metric is unknown (omitted or unparsed) may occupy the target slot, so it never
        // counts as absent: fail closed, otherwise rollback could delete a pre-existing route.
        .is_none_or(|routes| !routes.iter().any(|r| r.metric.is_none_or(|m| m == target_metric)))
}

#[cfg_attr(windows, allow(dead_code, reason = "Linux-only network configuration helper"))]
fn ensure_linux_ipv6_host_route<R: CommandRunner>(
    runner: &R,
    if_alias: &str,
    ula_addr: &str,
    metric: u32,
    metric_slot_known_absent: bool,
) -> (bool, bool, String) {
    let prefix = format!("{ula_addr}/128");
    let metric_str = metric.to_string();
    let (ok, msg) = runner.run(
        "ip",
        &[
            "-6",
            "route",
            "replace",
            &prefix,
            "dev",
            if_alias,
            "metric",
            &metric_str,
        ],
    );
    (ok, ok && metric_slot_known_absent, msg)
}

#[cfg_attr(windows, allow(dead_code, reason = "Linux-only network configuration helper"))]
fn remove_linux_created_ipv6_host_route<R: CommandRunner>(
    runner: &R,
    if_alias: &str,
    prefix: &str,
    metric: u32,
) -> (bool, String) {
    let metric_str = metric.to_string();
    runner.run(
        "ip",
        &["-6", "route", "del", prefix, "dev", if_alias, "metric", &metric_str],
    )
}

fn ensure_ipv6_host_route<R: CommandRunner>(
    runner: &R,
    if_index: u32,
    if_alias: &str,
    ula_addr: &str,
    metric: u32,
    existing_on_link: bool,
    linux_slot_known_absent: bool,
) -> (bool, bool, String) {
    #[cfg(target_os = "windows")]
    {
        let _ = (if_alias, linux_slot_known_absent);
        let idx_str = if_index.to_string();
        let prefix = format!("{ula_addr}/128");
        let metric_arg = format!("metric={metric}");
        if existing_on_link {
            let (ok_set, msg_set) = runner.run(
                "netsh",
                &[
                    "interface",
                    "ipv6",
                    "set",
                    "route",
                    &prefix,
                    &idx_str,
                    "::",
                    &metric_arg,
                ],
            );
            if ok_set {
                return (true, false, msg_set);
            }
            let (ok_add, msg_add) = runner.run(
                "netsh",
                &[
                    "interface",
                    "ipv6",
                    "add",
                    "route",
                    &prefix,
                    &idx_str,
                    "::",
                    &metric_arg,
                ],
            );
            if ok_add {
                return (true, true, msg_add);
            }
            return (
                false,
                false,
                format!("set route failed ({msg_set}); add route failed ({msg_add})"),
            );
        }

        let (ok_add, msg_add) = runner.run(
            "netsh",
            &[
                "interface",
                "ipv6",
                "add",
                "route",
                &prefix,
                &idx_str,
                "::",
                &metric_arg,
            ],
        );
        if ok_add {
            (true, true, msg_add)
        } else {
            let (ok_set, msg_set) = runner.run(
                "netsh",
                &[
                    "interface",
                    "ipv6",
                    "set",
                    "route",
                    &prefix,
                    &idx_str,
                    "::",
                    &metric_arg,
                ],
            );
            if ok_set {
                (true, false, msg_set)
            } else {
                (
                    false,
                    false,
                    format!("add route failed ({msg_add}); set route failed ({msg_set})"),
                )
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (if_index, existing_on_link);
        ensure_linux_ipv6_host_route(runner, if_alias, ula_addr, metric, linux_slot_known_absent)
    }
}

fn remove_created_ipv6_host_route<R: CommandRunner>(
    runner: &R,
    if_index: u32,
    if_alias: &str,
    prefix: &str,
    metric: u32,
) -> (bool, String) {
    #[cfg(target_os = "windows")]
    {
        let _ = (if_alias, metric);
        let idx_str = if_index.to_string();
        runner.run(
            "netsh",
            &["interface", "ipv6", "delete", "route", prefix, &idx_str, "::"],
        )
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = if_index;
        remove_linux_created_ipv6_host_route(runner, if_alias, prefix, metric)
    }
}

#[cfg_attr(not(windows), allow(dead_code, reason = "Windows-only network configuration helper"))]
fn restore_windows_ipv6_on_link_route_metric<R: CommandRunner>(
    runner: &R,
    if_index: u32,
    prefix: &str,
    previous_metric: u32,
) -> (bool, String) {
    let idx_str = if_index.to_string();
    let metric_arg = format!("metric={previous_metric}");
    runner.run(
        "netsh",
        &["interface", "ipv6", "set", "route", prefix, &idx_str, "::", &metric_arg],
    )
}

fn remove_ipv6_host_route<R: CommandRunner>(runner: &R, if_index: u32, if_alias: &str, prefix: &str) -> (bool, String) {
    #[cfg(target_os = "windows")]
    {
        let _ = if_alias;
        let idx_str = if_index.to_string();
        runner.run(
            "netsh",
            &["interface", "ipv6", "delete", "route", prefix, &idx_str, "::"],
        )
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = if_index;
        runner.run("ip", &["-6", "route", "del", prefix, "dev", if_alias])
    }
}

fn rollback_applied_adapter_actions<R: CommandRunner>(
    runner: &R,
    adapter: &ThunderboltAdapterState,
    actions: &[PlannedAction],
    previous_mtu: &InterfaceMtuRollback,
    previous_metric: &InterfaceMetricRollback,
    ipv6_route_rollbacks: &std::collections::BTreeMap<String, Ipv6HostRouteRollback>,
) -> Vec<String> {
    let mut rollback_log = Vec::new();
    let if_idx = adapter.interface_index;
    let alias = &adapter.interface_alias;

    for act in actions.iter().rev() {
        if !act.applied || act.already_in_desired_state {
            continue;
        }
        match act.category.as_str() {
            "LocalIPv6LinkLocal" | "LocalIPv6ULA" => {
                let (ok, msg) = remove_ipv6_address_on_interface(runner, if_idx, alias, &act.target);
                rollback_log.push(format!(
                    "Rollback {} ({}) on {alias} (ifIndex {if_idx}): ok={ok} ({msg})",
                    act.category, act.target
                ));
            }
            "PeerIPv6ULARoute128" => {
                let prefix = act.target.split(" ->").next().unwrap_or(&act.target);
                match ipv6_route_rollbacks.get(prefix) {
                    Some(Ipv6HostRouteRollback::DeleteCreated { prefix, metric }) => {
                        let (ok, msg) = remove_created_ipv6_host_route(runner, if_idx, alias, prefix, *metric);
                        rollback_log.push(format!(
                            "Rollback PeerIPv6ULARoute128 delete created ({prefix}, metric={metric}) on {alias} (ifIndex {if_idx}): ok={ok} ({msg})"
                        ));
                    }
                    Some(Ipv6HostRouteRollback::RestoreWindowsOnLinkMetric {
                        prefix,
                        previous_metric,
                    }) => {
                        let (ok, msg) =
                            restore_windows_ipv6_on_link_route_metric(runner, if_idx, prefix, *previous_metric);
                        rollback_log.push(format!(
                            "Rollback PeerIPv6ULARoute128 restore metric ({prefix}, metric={previous_metric}) on {alias} (ifIndex {if_idx}): ok={ok} ({msg})"
                        ));
                    }
                    None => {}
                }
            }
            "PairwiseIPv4Subnet30" => {
                let cidr = act.target.split(" (").next().unwrap_or(&act.target);
                let (ok, msg) = remove_ipv4_address_on_interface(runner, if_idx, alias, cidr);
                rollback_log.push(format!(
                    "Rollback PairwiseIPv4Subnet30 ({cidr}) on {alias} (ifIndex {if_idx}): ok={ok} ({msg})"
                ));
            }
            _ => {}
        }
    }
    rollback_interface_metric(runner, adapter, previous_metric, &mut rollback_log);
    rollback_interface_mtu(runner, adapter, previous_mtu, &mut rollback_log);
    rollback_log
}

#[allow(
    clippy::too_many_arguments,
    reason = "CLI route/configuration helper takes explicit policy parameters"
)]
pub fn plan_and_apply_adapter_actions<R: CommandRunner>(
    runner: &R,
    adapter: &ThunderboltAdapterState,
    local_id: &ThunderboltPeerIdentity,
    peer_name_opt: Option<&str>,
    apply: bool,
    verify_live_identity: bool,
    mtu_bytes: u32,
    interface_metric: u32,
    assign_pairwise_ipv4: bool,
    registry_path: Option<&Path>,
) -> Vec<PlannedAction> {
    let (actions, _) = plan_and_apply_adapter_actions_with_rollback(
        runner,
        adapter,
        local_id,
        peer_name_opt,
        apply,
        verify_live_identity,
        mtu_bytes,
        interface_metric,
        assign_pairwise_ipv4,
        registry_path,
    );
    actions
}

#[allow(
    clippy::too_many_arguments,
    reason = "CLI route/configuration helper takes explicit policy parameters"
)]
pub fn plan_and_apply_adapter_actions_with_rollback<R: CommandRunner>(
    runner: &R,
    adapter: &ThunderboltAdapterState,
    local_id: &ThunderboltPeerIdentity,
    peer_name_opt: Option<&str>,
    apply: bool,
    verify_live_identity: bool,
    mtu_bytes: u32,
    interface_metric: u32,
    assign_pairwise_ipv4: bool,
    registry_path: Option<&Path>,
) -> (Vec<PlannedAction>, Vec<String>) {
    plan_adapter_registration(
        runner,
        adapter,
        local_id,
        peer_name_opt,
        apply,
        verify_live_identity,
        mtu_bytes,
        interface_metric,
        assign_pairwise_ipv4,
        registry_path,
        None,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Preserve the public single-adapter API and pass the batch's Windows ULA owner explicitly"
)]
fn plan_adapter_registration<R: CommandRunner>(
    runner: &R,
    adapter: &ThunderboltAdapterState,
    local_id: &ThunderboltPeerIdentity,
    peer_name_opt: Option<&str>,
    apply: bool,
    verify_live_identity: bool,
    mtu_bytes: u32,
    interface_metric: u32,
    assign_pairwise_ipv4: bool,
    registry_path: Option<&Path>,
    windows_owner: Option<u32>,
) -> (Vec<PlannedAction>, Vec<String>) {
    let mut actions = Vec::new();
    let if_idx = adapter.interface_index;
    let alias = &adapter.interface_alias;

    // Preserve external owner custody (e.g., ms01-usb4-extension or NetworkManager profile)
    if let Some(ref ext_owner) = adapter.external_owner {
        actions.push(PlannedAction {
            interface_index: if_idx,
            interface_alias: alias.clone(),
            category: "ExternalOwnerCustody".to_string(),
            target: ext_owner.clone(),
            already_in_desired_state: true,
            applied: false,
            command_summary: format!(
                "Preserve external owner custody ({ext_owner}) on {alias} (ifIndex {if_idx}) without conflicting mutations"
            ),
            error: None,
        });
        return (actions, Vec::new());
    }

    if apply && verify_live_identity {
        if let Err(e) = verify_live_adapter_identity(if_idx, &adapter.adapter_guid, &adapter.mac_address) {
            actions.push(PlannedAction {
                interface_index: if_idx,
                interface_alias: alias.clone(),
                category: "AdapterIdentityVerification".to_string(),
                target: format!("GUID={} MAC={}", adapter.adapter_guid, adapter.mac_address),
                already_in_desired_state: false,
                applied: false,
                command_summary: format!("Verify adapter identity before mutating ifIndex {if_idx}"),
                error: Some(e.to_string()),
            });
            return (actions, Vec::new());
        }
    }

    // 1a. Check MTU (idempotent)
    let mtu_ok = adapter.ipv4_mtu_bytes == mtu_bytes && adapter.ipv6_mtu_bytes == mtu_bytes;
    let mut mtu_action = PlannedAction {
        interface_index: if_idx,
        interface_alias: alias.clone(),
        category: "InterfaceMtu".to_string(),
        target: format!("MTU={mtu_bytes}"),
        already_in_desired_state: mtu_ok,
        applied: false,
        command_summary: format!("Set MTU={mtu_bytes} on {alias} (ifIndex {if_idx})"),
        error: None,
    };
    let previous_mtu = if !mtu_ok && apply {
        let (previous, error) = apply_interface_mtu(runner, adapter, mtu_bytes);
        mtu_action.applied = error.is_none();
        mtu_action.error = error;
        previous
    } else {
        InterfaceMtuRollback::default()
    };
    actions.push(mtu_action);

    // 1b. Check Interface Metric (idempotent — explicitly enforce --metric on both IPv4 & IPv6 interfaces)
    let metric_ok =
        adapter.metric_known && adapter.ipv4_metric == interface_metric && adapter.ipv6_metric == interface_metric;
    let mut metric_action = PlannedAction {
        interface_index: if_idx,
        interface_alias: alias.clone(),
        category: "InterfaceMetric".to_string(),
        target: format!("Metric={interface_metric}"),
        already_in_desired_state: metric_ok,
        applied: false,
        command_summary: format!("Set Metric={interface_metric} on {alias} (ifIndex {if_idx})"),
        error: None,
    };
    let previous_metric = if !metric_ok && apply {
        let (previous, error) = apply_interface_metric(runner, adapter, interface_metric);
        metric_action.applied = error.is_none();
        metric_action.error = error;
        previous
    } else {
        InterfaceMetricRollback::default()
    };
    actions.push(metric_action);

    // 2. Local Deterministic Link-Local Addresses (fe80::d700:...)
    for lla in &local_id.all_link_local_addresses {
        let exists = adapter.addresses.iter().any(|a| ipv6_addrs_equal(&a.address, lla));
        let mut act = PlannedAction {
            interface_index: if_idx,
            interface_alias: alias.clone(),
            category: "LocalIPv6LinkLocal".to_string(),
            target: format!("{lla}/64"),
            already_in_desired_state: exists,
            applied: false,
            command_summary: format!("Assign {lla}/64 on {alias} (ifIndex {if_idx})"),
            error: None,
        };
        if !exists && apply {
            let (ok, msg) = apply_ipv6_address_on_interface(runner, if_idx, alias, lla, 64);
            act.applied = ok;
            if !ok {
                act.error = Some(msg);
            }
        }
        actions.push(act);
    }

    // A Windows host address cannot be added again to a second interface. That link
    // still gets scoped LLAs and can use its own explicitly requested IPv4 pair.
    let owns_ula = windows_owner.is_none_or(|owner| owner == if_idx);
    if let Some(owner) = windows_owner.filter(|_| !owns_ula) {
        actions.push(PlannedAction {
            interface_index: if_idx,
            interface_alias: alias.clone(),
            category: "WindowsUlaOwner".into(),
            target: format!("ifIndex {owner}"),
            already_in_desired_state: true,
            applied: false,
            command_summary: format!("Preserve host ULAs on ifIndex {owner}; do not add peer ULA routes on {alias}"),
            error: None,
        });
    }
    for ula in local_id.all_ula_addresses.iter().filter(|_| owns_ula) {
        let exists = adapter.addresses.iter().any(|a| ipv6_addrs_equal(&a.address, ula));
        let mut act = PlannedAction {
            interface_index: if_idx,
            interface_alias: alias.clone(),
            category: "LocalIPv6ULA".to_string(),
            target: format!("{ula}/128"),
            already_in_desired_state: exists,
            applied: false,
            command_summary: format!("Assign {ula}/128 on {alias} (ifIndex {if_idx})"),
            error: None,
        };
        if !exists && apply {
            let (ok, msg) = apply_ipv6_address_on_interface(runner, if_idx, alias, ula, 128);
            act.applied = ok;
            if !ok {
                act.error = Some(msg);
            }
        }
        actions.push(act);
    }

    // 4. Per-Port On-Link /128 ULA Routes & Optional Pairwise /30 IPv4 for Authenticated Fleet Peer
    let mut ipv6_route_rollbacks: std::collections::BTreeMap<String, Ipv6HostRouteRollback> =
        std::collections::BTreeMap::new();
    if let Some(peer_name) = peer_name_opt {
        match resolve_peer_identity(Some(peer_name), Some(&local_id.computer_name), registry_path) {
            Ok(peer_id) if peer_id.is_known_fleet_peer => {
                let route_eligible =
                    owns_ula && (windows_owner.is_none() || !actions.iter().any(|action| action.error.is_some()));
                let installed_routes = if route_eligible {
                    installed_ipv6_host_route_entries(runner, if_idx, alias)
                } else {
                    None
                };
                for peer_ula in peer_id.all_ula_addresses.iter().filter(|_| route_eligible) {
                    let parsed_ip = peer_ula.parse::<std::net::Ipv6Addr>().ok();
                    let existing_routes = installed_routes
                        .as_ref()
                        .zip(parsed_ip)
                        .and_then(|(installed, ip)| installed.get(&ip).map(Vec::as_slice));
                    let route_in_desired_state = existing_routes
                        .is_some_and(|routes| ipv6_host_routes_in_desired_state(routes, interface_metric));
                    let existing_on_link_route =
                        existing_routes.and_then(|routes| routes.iter().find(|r| r.on_link).copied());
                    let linux_slot_absent =
                        linux_metric_slot_known_absent(installed_routes.as_ref(), parsed_ip, interface_metric);
                    let mut r_act = PlannedAction {
                        interface_index: if_idx,
                        interface_alias: alias.clone(),
                        category: "PeerIPv6ULARoute128".to_string(),
                        target: format!("{peer_ula}/128 -> ifIndex {if_idx} ({peer_name})"),
                        already_in_desired_state: route_in_desired_state,
                        applied: false,
                        command_summary: format!(
                            "Ensure on-link /128 route for {peer_ula}/128 via {alias} (ifIndex {if_idx}) metric={interface_metric}"
                        ),
                        error: None,
                    };
                    if !route_in_desired_state && apply {
                        let (ok, created, msg) = ensure_ipv6_host_route(
                            runner,
                            if_idx,
                            alias,
                            peer_ula,
                            interface_metric,
                            existing_on_link_route.is_some(),
                            linux_slot_absent,
                        );
                        r_act.applied = ok;
                        if ok {
                            let prefix = format!("{peer_ula}/128");
                            if created {
                                ipv6_route_rollbacks.insert(
                                    prefix.clone(),
                                    Ipv6HostRouteRollback::DeleteCreated {
                                        prefix,
                                        metric: interface_metric,
                                    },
                                );
                            } else if let Some(prev_metric) = existing_on_link_route.and_then(|r| r.metric) {
                                #[cfg(target_os = "windows")]
                                if prev_metric != interface_metric {
                                    ipv6_route_rollbacks.insert(
                                        prefix.clone(),
                                        Ipv6HostRouteRollback::RestoreWindowsOnLinkMetric {
                                            prefix,
                                            previous_metric: prev_metric,
                                        },
                                    );
                                }
                                #[cfg(not(target_os = "windows"))]
                                let _ = prev_metric;
                            }
                        } else {
                            r_act.error = Some(msg);
                        }
                    }
                    actions.push(r_act);
                }

                if assign_pairwise_ipv4 {
                    if let Ok(pair) =
                        compute_commutative_pairwise_ipv4_in(&local_id.computer_name, peer_name, &local_id.pool())
                    {
                        let v4_exists = adapter.addresses.iter().any(|a| a.address == pair.local_ipv4_address);
                        let mut v4_act = PlannedAction {
                            interface_index: if_idx,
                            interface_alias: alias.clone(),
                            category: "PairwiseIPv4Subnet30".to_string(),
                            target: format!(
                                "{}/{} (peer {}={})",
                                pair.local_ipv4_address, pair.prefix_length, peer_name, pair.peer_ipv4_address
                            ),
                            already_in_desired_state: v4_exists,
                            applied: false,
                            command_summary: format!(
                                "Assign commutative pairwise /30 IPv4 {} on {alias}",
                                pair.local_ipv4_address
                            ),
                            error: None,
                        };
                        if !v4_exists && apply {
                            let (ok, msg) = apply_ipv4_address_on_interface(
                                runner,
                                if_idx,
                                alias,
                                &pair.local_ipv4_address,
                                pair.prefix_length,
                            );
                            v4_act.applied = ok;
                            if !ok {
                                v4_act.error = Some(msg);
                            }
                        }
                        actions.push(v4_act);
                    }
                }
            }
            Ok(_) => {
                actions.push(PlannedAction {
                    interface_index: if_idx,
                    interface_alias: alias.clone(),
                    category: "PeerAuthenticationGate".to_string(),
                    target: peer_name.to_string(),
                    already_in_desired_state: false,
                    applied: false,
                    command_summary: format!("Verify fleet registration for peer '{peer_name}'"),
                    error: Some(format!(
                        "Refusing to admit unregistered/unknown peer '{peer_name}' into Thunderbolt fabric routes"
                    )),
                });
            }
            Err(e) => {
                actions.push(PlannedAction {
                    interface_index: if_idx,
                    interface_alias: alias.clone(),
                    category: "PeerIdentityResolution".to_string(),
                    target: peer_name.to_string(),
                    already_in_desired_state: false,
                    applied: false,
                    command_summary: format!("Resolve peer identity for '{peer_name}'"),
                    error: Some(e.to_string()),
                });
            }
        }
    }

    let has_failure = actions
        .iter()
        .any(|a| a.error.is_some() || (apply && !a.already_in_desired_state && !a.applied));
    let rollback_log = if apply && has_failure {
        rollback_applied_adapter_actions(
            runner,
            adapter,
            &actions,
            &previous_mtu,
            &previous_metric,
            &ipv6_route_rollbacks,
        )
    } else {
        Vec::new()
    };

    (actions, rollback_log)
}

fn registration_preflight_actions(
    local_id: &ThunderboltPeerIdentity,
    adapter_count: usize,
    apply: bool,
    os_identity: Option<&ThunderboltPeerIdentity>,
) -> Vec<PlannedAction> {
    let mut actions = Vec::new();
    if adapter_count == 0 {
        actions.push(registration_gate(
            "RegistrationPresenceGate",
            &local_id.computer_name,
            "No connected Thunderbolt/USB4 adapters; registration is unavailable".to_string(),
        ));
    }
    if apply
        && (!local_id.is_known_fleet_peer
            || !os_identity.is_some_and(|actual| {
                actual.is_known_fleet_peer && actual.computer_name.eq_ignore_ascii_case(&local_id.computer_name)
            }))
    {
        actions.push(registration_gate(
            "LocalIdentityGate",
            &local_id.computer_name,
            "Refusing Apply: local identity must match the registered OS machine identity".to_string(),
        ));
    }
    actions
}

/// Evaluates the address planes for `register` from an already-read live table.
///
/// An unreadable table is a warning (the overlap check is skipped and says so), never a silent pass.
fn assess_address_planes(
    config: &AddressPlaneConfig,
    metric: u32,
    table: Result<LiveRoutingTable>,
    managed: &[(u32, String)],
) -> AddressPlaneReport {
    match table {
        Ok(table) => {
            let mut owned = OwnedInterfaces::default();
            for (index, alias) in managed {
                owned.insert(*index, alias);
            }
            evaluate(config, metric, Some((&table, &owned)), None)
        }
        Err(error) => evaluate(config, metric, None, Some(&error.to_string())),
    }
}

/// The action that stops `register --apply` when the address planes are refused; `None` otherwise.
fn address_plane_gate(report: &AddressPlaneReport, apply: bool) -> Option<PlannedAction> {
    if !(apply && report.refused) {
        return None;
    }
    let reasons: Vec<&str> = report
        .findings
        .iter()
        .filter(|f| f.severity == Severity::Refuse)
        .map(|f| f.message.as_str())
        .collect();
    Some(registration_gate(
        "AddressPlaneGate",
        "address planes",
        format!("Refusing Apply: {}", reasons.join("; ")),
    ))
}

fn registration_gate(category: &str, target: &str, error: String) -> PlannedAction {
    PlannedAction {
        interface_index: 0,
        interface_alias: String::new(),
        category: category.to_string(),
        target: target.to_string(),
        already_in_desired_state: false,
        applied: false,
        command_summary: "Validate local registration prerequisites before discovery or mutation".to_string(),
        error: Some(error),
    }
}

/// Collects interface -> canonical peer bindings eligible to feed route/address registration.
///
/// Synthesized `NeighborEui64LLA` fallback probes are explicitly excluded because they originate
/// from MAC-derived guesses rather than a live IPv6 neighbor entry or pinned host key.
fn collect_verified_registration_peers(
    discovered: &[crate::handshake::DiscoveredThunderboltPeer],
    require_scope: bool,
) -> Result<HashMap<u32, String>> {
    let mut peer_by_if: HashMap<u32, String> = HashMap::new();
    for d in discovered {
        if require_scope && !crate::handshake::repair_probe_has_interface_scope(&d.candidate_address, d.interface_index)
        {
            continue;
        }
        if crate::handshake::is_admissible_for_route_mutation(d) && d.is_known_fleet_peer {
            if let Some(ref p) = d.peer_name {
                let bound = peer_by_if.entry(d.interface_index).or_insert_with(|| p.clone());
                anyhow::ensure!(
                    !cfg!(windows) || bound.eq_ignore_ascii_case(p),
                    "ambiguous USB4 peers on ifIndex {}",
                    d.interface_index
                );
            }
        }
    }
    if cfg!(windows) {
        let mut names = std::collections::HashSet::new();
        anyhow::ensure!(
            peer_by_if.values().all(|peer| names.insert(peer.to_ascii_lowercase())),
            "one USB4 peer resolved on multiple interfaces; refusing ambiguous registration"
        );
    }
    Ok(peer_by_if)
}

/// Keep Windows host ULAs on one port, even for scoped repairs.
fn windows_ula_owner(
    adapters: &[ThunderboltAdapterState],
    targets: &[&ThunderboltAdapterState],
    local: &ThunderboltPeerIdentity,
    scoped_repair: bool,
) -> Result<u32> {
    let has_address =
        |a: &ThunderboltAdapterState, ip: &str| a.addresses.iter().any(|entry| ipv6_addrs_equal(&entry.address, ip));
    let mut owners = adapters
        .iter()
        .filter(|a| local.all_ula_addresses.iter().any(|ip| has_address(a, ip)));
    let existing = owners.next();
    anyhow::ensure!(
        owners.next().is_none(),
        "local USB4 ULAs have multiple owners; refusing relocation"
    );
    let owner = existing
        .or_else(|| {
            adapters
                .iter()
                .filter(|a| a.operational_status == "Up" && a.external_owner.is_none())
                .min_by_key(|a| a.interface_index)
        })
        .ok_or_else(|| anyhow::anyhow!("no eligible Windows USB4 ULA owner"))?;
    let selected = targets.iter().any(|a| a.interface_index == owner.interface_index);
    // A scoped repair on a surviving link can restore its LLAs while the old
    // port retains the host ULAs. A full registration cannot claim that egress.
    anyhow::ensure!(
        (owner.operational_status == "Up" || (scoped_repair && !selected)) && owner.external_owner.is_none(),
        "USB4 ULA owner ifIndex {} is down or externally managed; refusing relocation",
        owner.interface_index
    );
    anyhow::ensure!(
        selected || local.all_ula_addresses.iter().all(|ip| has_address(owner, ip)),
        "USB4 ULA owner ifIndex {} needs repair outside the requested scope",
        owner.interface_index
    );
    Ok(owner.interface_index)
}

#[allow(
    clippy::too_many_arguments,
    reason = "CLI route/configuration helper takes explicit policy parameters"
)]
pub async fn register_local_thunderbolt_fabric(
    apply: bool,
    mtu_bytes: u32,
    interface_metric: u32,
    assign_pairwise_ipv4: bool,
    peer_hint: Option<&str>,
    adapter_selector: Option<&str>,
    registry_path: Option<&Path>,
) -> Result<ThunderboltRegistrationReport> {
    register_local_thunderbolt_fabric_scoped(
        apply,
        mtu_bytes,
        interface_metric,
        assign_pairwise_ipv4,
        peer_hint,
        adapter_selector,
        &[],
        registry_path,
    )
    .await
}

/// Registers this host, optionally limiting changes to exact connected adapter GUIDs.
///
/// # Errors
/// Fails on ambiguous or absent scoped targets, conflicting modes, or discovery errors.
pub async fn register_local_thunderbolt_fabric_scoped(
    apply: bool,
    mtu_bytes: u32,
    interface_metric: u32,
    assign_pairwise_ipv4: bool,
    peer_hint: Option<&str>,
    adapter_selector: Option<&str>,
    repair_adapters: &[String],
    registry_path: Option<&Path>,
) -> Result<ThunderboltRegistrationReport> {
    anyhow::ensure!(
        repair_adapters.is_empty() || (peer_hint.is_none() && adapter_selector.is_none()),
        "--repair-adapter uses discovery and cannot be combined with --peer or --adapter"
    );
    let local_id = resolve_peer_identity(None, peer_hint, registry_path)?;
    let mut snapshot = collect_platform_snapshot(true)?;
    let all_adapters = snapshot.adapters.clone();
    snapshot.adapters.retain(|adapter| adapter.operational_status == "Up");
    let mut targets = select_registration_adapters(&snapshot.adapters, repair_adapters)?;
    let os_identity = crate::identity::operating_system_hostname()
        .map(|hostname| resolve_peer_identity(Some(&hostname), None, registry_path))
        .transpose()?;
    // Every mutating command goes through the address-plane guard, which refuses Router Advertisement and default
    // route commands whatever code path builds them.
    let runner = GuardedRunner::new(StdCommandRunner);
    let address_config = AddressPlaneConfig::load(registry_path)?;
    // Routes on any USB4 adapter, connected or not, are the fabric's own; only other interfaces can overlap it.
    let managed: Vec<(u32, String)> = all_adapters
        .iter()
        .map(|a| (a.interface_index, a.interface_alias.clone()))
        .collect();
    let address_plane = assess_address_planes(
        &address_config,
        interface_metric,
        collect_live_routing_table(&runner),
        &managed,
    );
    let mut actions = registration_preflight_actions(&local_id, snapshot.adapters.len(), apply, os_identity.as_ref());
    actions.extend(address_plane_gate(&address_plane, apply));
    let preflight_ok = actions.is_empty();
    // An unscoped ULA can succeed through one route for every candidate
    // interface. Only scoped probes can establish a binding across ports.
    let scoped = !repair_adapters.is_empty() || (cfg!(windows) && snapshot.adapters.len() > 1);
    let discovered = if !preflight_ok {
        Vec::new()
    } else if !scoped {
        discover_thunderbolt_peers(false, 220, false, registry_path).await?
    } else {
        discover_repair_peers(&snapshot.adapters, 220, registry_path).await?
    };

    let mut peer_by_if = collect_verified_registration_peers(&discovered, scoped)?;
    if let Some(hint) = peer_hint.filter(|hint| !hint.trim().is_empty()) {
        let hid = resolve_peer_identity(Some(hint), None, registry_path)?;
        if !hid.is_known_fleet_peer {
            anyhow::bail!(
                "Explicit --peer '{}' is not a registered fleet peer in thunderbolt-peers.json",
                hint
            );
        }
        if preflight_ok {
            if let Some(gate) = bind_peer_hint(
                &snapshot.adapters,
                &mut peer_by_if,
                &hid.computer_name,
                adapter_selector,
            )? {
                actions.push(gate);
            }
        }
    } else if adapter_selector.is_some() {
        anyhow::bail!("--adapter selects the adapter for an explicit --peer; pass --peer as well");
    }
    // An ambiguous hint blocks every mutation, not just the unbound adapter.
    let preflight_ok = preflight_ok && !actions.iter().any(|a| a.category == "PeerHintGate");
    let windows_owner = if cfg!(windows) && preflight_ok && !targets.is_empty() {
        let owner = windows_ula_owner(&all_adapters, &targets, &local_id, !repair_adapters.is_empty())?;
        targets.sort_by_key(|adapter| adapter.interface_index != owner);
        Some(owner)
    } else {
        None
    };

    let mut rollback_actions = Vec::new();

    for adapter in targets.into_iter().filter(|_| preflight_ok) {
        let peer_opt = peer_by_if.get(&adapter.interface_index).map(String::as_str);
        let (adapter_actions, adapter_rollback) = plan_adapter_registration(
            &runner,
            adapter,
            &local_id,
            peer_opt,
            apply,
            true,
            mtu_bytes,
            interface_metric,
            assign_pairwise_ipv4,
            registry_path,
            windows_owner,
        );
        let failed_owner = windows_owner == Some(adapter.interface_index)
            && adapter_actions.iter().any(|action| action.error.is_some());
        actions.extend(adapter_actions);
        rollback_actions.extend(adapter_rollback);
        if failed_owner {
            break;
        }
    }

    let failed_action_count = actions
        .iter()
        .filter(|a| a.error.is_some() || (apply && !a.already_in_desired_state && !a.applied))
        .count();
    let overall_success = failed_action_count == 0;
    let rolled_back = !rollback_actions.is_empty();

    Ok(ThunderboltRegistrationReport {
        computer_name: local_id.computer_name.clone(),
        os_family: env::consts::OS.to_string(),
        architecture: env::consts::ARCH.to_string(),
        apply_mode: apply,
        overall_success,
        failed_action_count,
        rolled_back,
        rollback_actions,
        local_identity: local_id,
        adapters: snapshot.adapters,
        discovered_peers: discovered,
        actions,
        address_plane,
    })
}

// Resolve all scoped targets before discovery and any mutation. A stale GUID leaves the
// repair pending for the next poll instead of falling back to a different interface.
fn select_registration_adapters<'a>(
    adapters: &'a [ThunderboltAdapterState],
    repair_adapters: &[String],
) -> Result<Vec<&'a ThunderboltAdapterState>> {
    if repair_adapters.is_empty() {
        return Ok(adapters.iter().collect());
    }
    let mut targets: Vec<&ThunderboltAdapterState> = Vec::with_capacity(repair_adapters.len());
    for guid in repair_adapters {
        let key = guid.trim_matches(['{', '}']);
        let mut matches = adapters.iter().filter(|adapter| {
            adapter.operational_status == "Up"
                && !key.is_empty()
                && adapter.adapter_guid.trim_matches(['{', '}']).eq_ignore_ascii_case(key)
        });
        let adapter = matches
            .next()
            .ok_or_else(|| anyhow::anyhow!("--repair-adapter '{guid}' matches no connected USB4 adapter GUID"))?;
        anyhow::ensure!(
            matches.next().is_none()
                && !targets
                    .iter()
                    .any(|target| target.interface_index == adapter.interface_index),
            "--repair-adapter '{guid}' duplicates or ambiguously identifies a connected USB4 adapter"
        );
        targets.push(adapter);
    }
    Ok(targets)
}

fn normalized_adapter_key(value: &str) -> String {
    value
        .trim()
        .trim_matches(|c| c == '{' || c == '}')
        .chars()
        .filter(|c| *c != '-' && *c != ':')
        .collect::<String>()
        .to_ascii_lowercase()
}

/// True when `selector` names this adapter by interface GUID or MAC. Aliases and
/// indices change whenever a hub port or cable path changes, so they never select.
pub fn adapter_matches_selector(adapter: &ThunderboltAdapterState, selector: &str) -> bool {
    let key = normalized_adapter_key(selector);
    !key.is_empty()
        && (normalized_adapter_key(&adapter.adapter_guid) == key || normalized_adapter_key(&adapter.mac_address) == key)
}

/// Binds an explicit `--peer` to one adapter. A hub, dock or multi-port host has one
/// USB4 adapter per peer, so an unselected hint on such a host is refused with a gate
/// action instead of being dropped silently.
///
/// # Errors
/// Fails when `selector` matches no connected adapter.
pub fn bind_peer_hint(
    adapters: &[ThunderboltAdapterState],
    peer_by_if: &mut HashMap<u32, String>,
    peer_name: &str,
    selector: Option<&str>,
) -> Result<Option<PlannedAction>> {
    let target = match selector {
        Some(selector) => Some(
            adapters
                .iter()
                .find(|adapter| adapter_matches_selector(adapter, selector))
                .ok_or_else(|| {
                    anyhow::anyhow!("--adapter '{selector}' matches no connected USB4 adapter GUID or MAC")
                })?,
        ),
        None if adapters.len() == 1 => adapters.first(),
        None => None,
    };
    if let Some(adapter) = target {
        let index = adapter.interface_index;
        // An explicit binding must agree with discovery; a disagreement is refused, never
        // resolved silently in favour of either side.
        if let Some(bound) = peer_by_if
            .get(&index)
            .filter(|bound| !bound.eq_ignore_ascii_case(peer_name))
        {
            return Ok(Some(registration_gate(
                "PeerHintGate",
                peer_name,
                format!("--peer '{peer_name}' conflicts with discovery, which bound ifIndex {index} to '{bound}'"),
            )));
        }
        if let Some(other) = peer_by_if
            .iter()
            .find(|(other, bound)| **other != index && bound.eq_ignore_ascii_case(peer_name))
            .map(|(other, _)| *other)
        {
            return Ok(Some(registration_gate(
                "PeerHintGate",
                peer_name,
                format!("Discovery bound '{peer_name}' to ifIndex {other}, not the selected ifIndex {index}"),
            )));
        }
        peer_by_if.insert(index, peer_name.to_string());
        return Ok(None);
    }
    if adapters.is_empty() || peer_by_if.values().any(|bound| bound.eq_ignore_ascii_case(peer_name)) {
        return Ok(None);
    }
    Ok(Some(registration_gate(
        "PeerHintGate",
        peer_name,
        format!(
            "--peer '{peer_name}' is ambiguous across {} USB4 adapters and discovery did not bind it; pass --adapter <GUID|MAC>",
            adapters.len()
        ),
    )))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct ThunderboltUnregistrationReport {
    pub computer_name: String,
    pub os_family: String,
    pub apply_mode: bool,
    pub overall_success: bool,
    pub failed_action_count: usize,
    pub local_identity: ThunderboltPeerIdentity,
    pub adapters: Vec<ThunderboltAdapterState>,
    pub actions: Vec<PlannedAction>,
    /// State that unregister deliberately leaves alone, with the manual restore command.
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InstalledIpv6HostRoute {
    metric: Option<u32>,
    on_link: bool,
}

impl InstalledIpv6HostRoute {
    fn matches_desired(self, desired_metric: u32) -> bool {
        self.on_link && self.metric == Some(desired_metric)
    }

    fn competes_with_desired(self, desired_metric: u32) -> bool {
        if self.matches_desired(desired_metric) {
            return false;
        }
        match self.metric {
            None => true,
            Some(metric) if metric < desired_metric => true,
            Some(metric) if metric == desired_metric && !self.on_link => true,
            Some(_) => false,
        }
    }
}

fn ipv6_host_routes_in_desired_state(routes: &[InstalledIpv6HostRoute], desired_metric: u32) -> bool {
    routes.iter().any(|route| route.matches_desired(desired_metric))
        && !routes.iter().any(|route| route.competes_with_desired(desired_metric))
}

fn parse_ipv6_host_prefix(token: &str) -> Option<std::net::Ipv6Addr> {
    let (ip, len) = token.split_once('/').unwrap_or((token, "128"));
    let parsed_ip = ip.parse::<std::net::Ipv6Addr>().ok()?;
    let prefix_len = len.parse::<u8>().ok()?;
    (prefix_len == 128).then_some(parsed_ip)
}

#[cfg_attr(not(windows), allow(dead_code, reason = "Windows-only network configuration helper"))]
fn parse_windows_ipv6_host_routes(
    listing: &str,
    if_index: u32,
) -> std::collections::BTreeMap<std::net::Ipv6Addr, Vec<InstalledIpv6HostRoute>> {
    let index = if_index.to_string();
    let mut routes: std::collections::BTreeMap<std::net::Ipv6Addr, Vec<InstalledIpv6HostRoute>> =
        std::collections::BTreeMap::new();
    // netsh columns: Publish Type Met Prefix Idx Gateway/Interface; Met precedes Prefix, Idx follows Prefix.
    for line in listing.lines() {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(at) = tokens.iter().position(|t| t.contains('/') && t.contains(':')) else {
            continue;
        };
        if tokens.get(at + 1) != Some(&index.as_str()) {
            continue;
        }
        let Some(ip) = parse_ipv6_host_prefix(tokens[at]) else {
            continue;
        };
        let metric = at
            .checked_sub(1)
            .and_then(|i| tokens.get(i))
            .and_then(|t| t.parse::<u32>().ok());
        let on_link = tokens.get(at + 2).is_some_and(|gw| {
            let bare = gw.split('%').next().unwrap_or(gw);
            match bare.parse::<std::net::Ipv6Addr>() {
                Ok(addr) => addr.is_unspecified(),
                Err(_) => true,
            }
        });
        routes
            .entry(ip)
            .or_default()
            .push(InstalledIpv6HostRoute { metric, on_link });
    }
    routes
}

#[cfg_attr(windows, allow(dead_code, reason = "Linux-only network configuration helper"))]
fn parse_linux_ipv6_host_routes(
    listing: &str,
) -> std::collections::BTreeMap<std::net::Ipv6Addr, Vec<InstalledIpv6HostRoute>> {
    let mut routes: std::collections::BTreeMap<std::net::Ipv6Addr, Vec<InstalledIpv6HostRoute>> =
        std::collections::BTreeMap::new();
    // iproute2 prints host routes without "/128": "fd00:db8:1::9 [via <gw>] metric 5 pref medium".
    for line in listing.lines() {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(first) = tokens.first() else {
            continue;
        };
        let Some(ip) = parse_ipv6_host_prefix(first) else {
            continue;
        };
        let metric = tokens
            .windows(2)
            .find_map(|pair| (pair[0] == "metric").then(|| pair[1].parse::<u32>().ok()).flatten());
        let has_gateway = tokens.iter().enumerate().any(|(i, &tok)| {
            tok == "via"
                && tokens
                    .get(i + 1)
                    .and_then(|gw| gw.split('%').next().unwrap_or(gw).parse::<std::net::Ipv6Addr>().ok())
                    .is_none_or(|addr| !addr.is_unspecified())
        });
        routes.entry(ip).or_default().push(InstalledIpv6HostRoute {
            metric,
            on_link: !has_gateway,
        });
    }
    routes
}

/// Reads the /128 IPv6 host routes (with metric and on-link status) installed on one interface.
/// `None` means the table could not be read, which callers treat as unknown rather than absent.
fn installed_ipv6_host_route_entries<R: CommandRunner>(
    runner: &R,
    if_index: u32,
    if_alias: &str,
) -> Option<std::collections::BTreeMap<std::net::Ipv6Addr, Vec<InstalledIpv6HostRoute>>> {
    #[cfg(target_os = "windows")]
    {
        let _ = if_alias;
        let (ok, listing) = runner.run("netsh", &["interface", "ipv6", "show", "route"]);
        ok.then(|| parse_windows_ipv6_host_routes(&listing, if_index))
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = if_index;
        let (ok, listing) = runner.run("ip", &["-6", "route", "show", "dev", if_alias]);
        ok.then(|| parse_linux_ipv6_host_routes(&listing))
    }
}

/// Reads the /128 IPv6 routes installed on one interface. `None` means the table could
/// not be read, which callers treat as unknown rather than absent.
fn installed_ipv6_host_routes<R: CommandRunner>(
    runner: &R,
    if_index: u32,
    if_alias: &str,
) -> Option<std::collections::BTreeSet<std::net::Ipv6Addr>> {
    installed_ipv6_host_route_entries(runner, if_index, if_alias).map(|entries| entries.into_keys().collect())
}

fn unregister_action(
    adapter: &ThunderboltAdapterState,
    category: &str,
    target: String,
    present: bool,
) -> PlannedAction {
    PlannedAction {
        interface_index: adapter.interface_index,
        interface_alias: adapter.interface_alias.clone(),
        category: category.to_string(),
        command_summary: format!(
            "Remove {target} from {} (ifIndex {})",
            adapter.interface_alias, adapter.interface_index
        ),
        target,
        already_in_desired_state: !present,
        applied: false,
        error: None,
    }
}

/// Plans (and with `apply`, performs) the inverse of `register` on one adapter. Ownership
/// is recomputed from the registry: only this host's deterministic LLA/ULA addresses, the
/// derived pairwise /30 for an associated fleet peer, and that peer's /128 ULA routes are
/// touched. MTU and metric are left alone because register records no preimage.
pub fn plan_and_apply_unregister_actions<R: CommandRunner>(
    runner: &R,
    adapter: &ThunderboltAdapterState,
    local_id: &ThunderboltPeerIdentity,
    peers: &[ThunderboltPeerIdentity],
    explicit_peers: bool,
    apply: bool,
    verify_live_identity: bool,
) -> Vec<PlannedAction> {
    let if_idx = adapter.interface_index;
    let alias = adapter.interface_alias.as_str();
    if let Some(ref owner) = adapter.external_owner {
        let mut keep = unregister_action(adapter, "ExternalOwnerCustody", owner.clone(), false);
        keep.command_summary = format!("Preserve external owner custody ({owner}) on {alias} (ifIndex {if_idx})");
        return vec![keep];
    }
    if apply && verify_live_identity {
        if let Err(e) = verify_live_adapter_identity(if_idx, &adapter.adapter_guid, &adapter.mac_address) {
            let mut gate = unregister_action(
                adapter,
                "AdapterIdentityVerification",
                format!("GUID={} MAC={}", adapter.adapter_guid, adapter.mac_address),
                true,
            );
            gate.error = Some(e.to_string());
            return vec![gate];
        }
    }
    // Read-only, and before any removal: registered /128 routes are invisible to the adapter
    // snapshot. If the table cannot be read, peer routes cannot be identified, so nothing on
    // this adapter is removed (a partial unregister would strand those routes).
    let routes = installed_ipv6_host_routes(runner, if_idx, alias);
    if routes.is_none() && !peers.is_empty() {
        let mut gate = unregister_action(
            adapter,
            "RouteTableRead",
            format!("IPv6 route table for ifIndex {if_idx}"),
            true,
        );
        gate.command_summary = format!("Read installed /128 routes on {alias} (ifIndex {if_idx}) before unregistering");
        gate.error = Some("The IPv6 route table could not be read; refusing to unregister this adapter".to_string());
        return vec![gate];
    }
    let has_v6 = |address: &str| adapter.addresses.iter().any(|a| ipv6_addrs_equal(&a.address, address));
    let has_v4_30 = |address: &str| {
        adapter
            .addresses
            .iter()
            .any(|a| a.address == address && a.prefix_length == 30)
    };
    let mut actions = Vec::new();
    for lla in &local_id.all_link_local_addresses {
        let mut act = unregister_action(adapter, "RemoveLocalIPv6LinkLocal", format!("{lla}/64"), has_v6(lla));
        if apply && !act.already_in_desired_state {
            let (ok, msg) = remove_ipv6_address_on_interface(runner, if_idx, alias, &act.target);
            act.applied = ok;
            act.error = (!ok).then_some(msg);
        }
        actions.push(act);
    }
    for ula in &local_id.all_ula_addresses {
        let mut act = unregister_action(adapter, "RemoveLocalIPv6ULA", format!("{ula}/128"), has_v6(ula));
        if apply && !act.already_in_desired_state {
            let (ok, msg) = remove_ipv6_address_on_interface(runner, if_idx, alias, &act.target);
            act.applied = ok;
            act.error = (!ok).then_some(msg);
        }
        actions.push(act);
    }
    let parsed = |ula: &str| ula.parse::<std::net::Ipv6Addr>().ok();
    for peer in peers {
        let pair =
            compute_commutative_pairwise_ipv4_in(&local_id.computer_name, &peer.computer_name, &local_id.pool()).ok();
        let pair_present = pair.as_ref().is_some_and(|p| has_v4_30(&p.local_ipv4_address));
        let neighbor_seen = adapter.neighbors.iter().any(|n| {
            peer.all_link_local_addresses
                .iter()
                .chain(&peer.all_ula_addresses)
                .any(|a| ipv6_addrs_equal(&n.ip_address, a))
        });
        let route_seen = routes.as_ref().is_some_and(|installed| {
            peer.all_ula_addresses
                .iter()
                .filter_map(|ula| parsed(ula))
                .any(|ula| installed.contains(&ula))
        });
        if !explicit_peers && !pair_present && !neighbor_seen && !route_seen {
            continue;
        }
        if let Some(pair) = pair.filter(|_| pair_present) {
            let mut act = unregister_action(
                adapter,
                "RemovePairwiseIPv4Subnet30",
                format!("{}/30", pair.local_ipv4_address),
                true,
            );
            if apply {
                let (ok, msg) = remove_ipv4_address_on_interface(runner, if_idx, alias, &act.target);
                act.applied = ok;
                act.error = (!ok).then_some(msg);
            }
            actions.push(act);
        }
        for ula in &peer.all_ula_addresses {
            let prefix = format!("{ula}/128");
            // Unknown table (None) plans the delete; Apply then decides from a fresh read.
            let present = match (&routes, parsed(ula)) {
                (Some(installed), Some(ip)) => installed.contains(&ip),
                _ => true,
            };
            let mut act = unregister_action(
                adapter,
                "RemovePeerIPv6ULARoute128",
                format!("{prefix} -> ifIndex {if_idx} ({})", peer.computer_name),
                present,
            );
            if apply && present {
                let (ok, msg) = remove_ipv6_host_route(runner, if_idx, alias, &prefix);
                let gone = || {
                    installed_ipv6_host_routes(runner, if_idx, alias)
                        .zip(parsed(ula))
                        .is_some_and(|(installed, ip)| !installed.contains(&ip))
                };
                if ok {
                    act.applied = true;
                } else if gone() {
                    act.already_in_desired_state = true;
                } else {
                    act.error = Some(msg);
                }
            }
            actions.push(act);
        }
    }
    actions
}

/// Local addresses are per adapter, so a peer-scoped unregister on a hub or multi-port
/// host must name the link; otherwise it would strip addresses that another registered
/// link still uses (codex review of #336).
pub fn unregister_peer_gate(
    peer: Option<&str>,
    adapter_selector: Option<&str>,
    adapter_count: usize,
) -> Option<PlannedAction> {
    let peer = peer?;
    (adapter_selector.is_none() && adapter_count > 1).then(|| {
        registration_gate(
            "PeerHintGate",
            peer,
            format!("--peer is ambiguous across {adapter_count} USB4 adapters; pass --adapter <GUID|MAC> to choose the link to unregister"),
        )
    })
}

/// Plans (dry-run) or performs `unregister` on this machine's connected USB4 adapters.
///
/// # Errors
/// Fails on registry/identity errors, an unregistered `--peer`, or an `--adapter`
/// selector that matches no connected adapter.
pub fn unregister_local_thunderbolt_fabric(
    apply: bool,
    peer_hint: Option<&str>,
    adapter_selector: Option<&str>,
    registry_path: Option<&Path>,
) -> Result<ThunderboltUnregistrationReport> {
    let local_id = resolve_peer_identity(None, None, registry_path)?;
    let mut snapshot = collect_platform_snapshot(false)?;
    if let Some(selector) = adapter_selector {
        snapshot
            .adapters
            .retain(|adapter| adapter_matches_selector(adapter, selector));
        if snapshot.adapters.is_empty() {
            anyhow::bail!("--adapter '{selector}' matches no connected USB4 adapter GUID or MAC");
        }
    }
    let os_identity = crate::identity::operating_system_hostname()
        .map(|hostname| resolve_peer_identity(Some(&hostname), None, registry_path))
        .transpose()?;
    let mut actions = registration_preflight_actions(&local_id, snapshot.adapters.len(), apply, os_identity.as_ref());
    let explicit_peer = peer_hint.filter(|hint| !hint.trim().is_empty());
    actions.extend(unregister_peer_gate(
        explicit_peer,
        adapter_selector,
        snapshot.adapters.len(),
    ));
    let preflight_ok = actions.is_empty();
    let peer_names = match explicit_peer {
        Some(hint) => vec![hint.to_string()],
        None => crate::identity::known_fleet_peer_names(registry_path, &local_id.computer_name)?,
    };
    let mut peers = Vec::new();
    for name in peer_names {
        let peer = resolve_peer_identity(Some(&name), None, registry_path)?;
        if peer.is_known_fleet_peer && !peer.computer_name.eq_ignore_ascii_case(&local_id.computer_name) {
            peers.push(peer);
        } else if peer_hint.is_some() {
            anyhow::bail!("Explicit --peer '{name}' is not a registered fleet peer in thunderbolt-peers.json");
        }
    }
    let runner = GuardedRunner::new(StdCommandRunner);
    let mut notes = Vec::new();
    for adapter in snapshot.adapters.iter().filter(|_| preflight_ok) {
        actions.extend(plan_and_apply_unregister_actions(
            &runner,
            adapter,
            &local_id,
            &peers,
            explicit_peer.is_some(),
            apply,
            true,
        ));
        if adapter.metric_known {
            notes.push(format!(
                "Interface metric {} on {} (ifIndex {}) is unchanged: register records no preimage. If it was automatic before registration, run: Set-NetIPInterface -InterfaceIndex {} -AutomaticMetric Enabled",
                adapter.ipv4_metric, adapter.interface_alias, adapter.interface_index, adapter.interface_index
            ));
        }
    }
    notes.push("MTU is unchanged; USB4NET defaults to 62000, which is also register's default.".into());
    if actions
        .iter()
        .any(|a| a.category == "RemovePairwiseIPv4Subnet30" && !a.already_in_desired_state)
    {
        // Adding a static IPv4 address disables DHCP (Microsoft Learn, New-NetIPAddress); removal does not restore it.
        notes.push("DHCP is unchanged. If the adapter used DHCP before registration, run: Set-NetIPInterface -InterfaceIndex <n> -AddressFamily IPv4 -Dhcp Enabled".into());
    }
    let failed_action_count = actions
        .iter()
        .filter(|a| a.error.is_some() || (apply && !a.already_in_desired_state && !a.applied))
        .count();
    Ok(ThunderboltUnregistrationReport {
        computer_name: local_id.computer_name.clone(),
        os_family: env::consts::OS.to_string(),
        apply_mode: apply,
        overall_success: failed_action_count == 0,
        failed_action_count,
        local_identity: local_id,
        adapters: snapshot.adapters,
        actions,
        notes,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct InstallFrameworkReport {
    pub computer_name: String,
    pub os_family: String,
    pub architecture: String,
    pub source_binary: String,
    pub installed_binaries: Vec<String>,
    pub installed_configs: Vec<String>,
    pub apply_mode: bool,
    pub overall_success: bool,
    pub rolled_back: bool,
    pub rollback_actions: Vec<String>,
    pub errors: Vec<String>,
}

fn sha256_file(path: &Path) -> Result<[u8; 32]> {
    let bytes = fs::read(path)?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Ok(hasher.finalize().into())
}

fn ensure_not_symlink(path: &Path, role: &str) -> Result<()> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            anyhow::bail!("Refusing to use symlink {role} path '{}'", path.display());
        }
    }
    Ok(())
}

enum InstallPreimage {
    Created { dst: PathBuf },
    Existed { dst: PathBuf, backup: PathBuf },
}

fn capture_preimage_and_install(src: &Path, dst: &Path) -> Result<InstallPreimage> {
    ensure_not_symlink(src, "source")?;
    if !src.is_file() {
        anyhow::bail!("Source file '{}' does not exist", src.display());
    }
    ensure_not_symlink(dst, "destination")?;
    let parent = dst
        .parent()
        .ok_or_else(|| anyhow::anyhow!("Destination '{}' has no parent directory", dst.display()))?;
    fs::create_dir_all(parent)?;

    let preimage = if dst.exists() {
        if !dst.is_file() {
            anyhow::bail!("Destination '{}' exists and is not a regular file", dst.display());
        }
        let backup_name = format!(
            ".{}.pcai-backup-{}",
            dst.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(),
            std::process::id()
        );
        let backup_path = parent.join(backup_name);
        fs::copy(dst, &backup_path)?;
        InstallPreimage::Existed {
            dst: dst.to_path_buf(),
            backup: backup_path,
        }
    } else {
        InstallPreimage::Created { dst: dst.to_path_buf() }
    };

    if let Err(e) = staged_atomic_copy_verified(src, dst) {
        // Restore immediate preimage if staged copy failed after creating backup
        if let InstallPreimage::Existed { ref backup, .. } = preimage {
            let _ = fs::remove_file(backup);
        }
        return Err(e);
    }

    Ok(preimage)
}

fn rollback_install_preimages(preimages: &[InstallPreimage]) -> Vec<String> {
    let mut log = Vec::new();
    for item in preimages.iter().rev() {
        match item {
            InstallPreimage::Created { dst } => match fs::remove_file(dst) {
                Ok(()) => log.push(format!("Removed newly created file '{}'", dst.display())),
                Err(e) => log.push(format!("Failed removing newly created file '{}': {e}", dst.display())),
            },
            InstallPreimage::Existed { dst, backup } => match fs::copy(backup, dst) {
                Ok(_) => {
                    let _ = fs::remove_file(backup);
                    log.push(format!("Restored pre-existing file '{}'", dst.display()));
                }
                Err(e) => log.push(format!("Failed restoring pre-existing file '{}': {e}", dst.display())),
            },
        }
    }
    log
}

fn cleanup_install_backups(preimages: &[InstallPreimage]) {
    for item in preimages {
        if let InstallPreimage::Existed { backup, .. } = item {
            let _ = fs::remove_file(backup);
        }
    }
}

fn staged_atomic_copy_verified(src: &Path, dst: &Path) -> Result<()> {
    ensure_not_symlink(src, "source")?;
    if !src.is_file() {
        anyhow::bail!("Source file '{}' does not exist", src.display());
    }
    ensure_not_symlink(dst, "destination")?;
    let parent = dst
        .parent()
        .ok_or_else(|| anyhow::anyhow!("Destination '{}' has no parent directory", dst.display()))?;
    fs::create_dir_all(parent)?;

    let src_hash = sha256_file(src)?;
    let stage_name = format!(
        ".{}.pcai-stage-{}",
        dst.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(),
        std::process::id()
    );
    let stage_path = parent.join(stage_name);

    fs::copy(src, &stage_path)?;
    let stage_hash = sha256_file(&stage_path)?;
    if src_hash != stage_hash {
        let _ = fs::remove_file(&stage_path);
        anyhow::bail!(
            "SHA-256 mismatch staging '{}' -> '{}'",
            src.display(),
            stage_path.display()
        );
    }

    if let Err(rename_err) = fs::rename(&stage_path, dst) {
        // Fallback if destination is on Windows and rename fails across locks
        if let Err(copy_err) = fs::copy(&stage_path, dst) {
            let _ = fs::remove_file(&stage_path);
            anyhow::bail!(
                "Failed to install '{}' -> '{}' (rename: {rename_err}; copy: {copy_err})",
                src.display(),
                dst.display()
            );
        }
        let _ = fs::remove_file(&stage_path);
    }

    let dst_hash = sha256_file(dst)?;
    if src_hash != dst_hash {
        anyhow::bail!("Post-install SHA-256 verification failed for '{}'", dst.display());
    }
    Ok(())
}

pub fn install_framework_with_paths(
    exe_path: &Path,
    target_bins: &[PathBuf],
    registry_src: Option<&Path>,
    target_configs: &[PathBuf],
    apply: bool,
) -> Result<InstallFrameworkReport> {
    let mut installed_bins = Vec::new();
    let mut installed_configs = Vec::new();
    let mut errors = Vec::new();
    let mut preimages: Vec<InstallPreimage> = Vec::new();

    for dst in target_bins {
        if dst == exe_path {
            installed_bins.push(dst.to_string_lossy().into_owned());
            continue;
        }
        if apply {
            match capture_preimage_and_install(exe_path, dst) {
                Ok(pre) => {
                    installed_bins.push(dst.to_string_lossy().into_owned());
                    preimages.push(pre);
                }
                Err(e) => {
                    errors.push(format!("Binary install failed ({}): {e}", dst.display()));
                    break;
                }
            }
        } else {
            installed_bins.push(format!("(dry-run) {}", dst.to_string_lossy()));
        }
    }

    if errors.is_empty() {
        if let Some(src_path) = registry_src {
            for dst_cfg in target_configs {
                if dst_cfg == src_path {
                    installed_configs.push(dst_cfg.to_string_lossy().into_owned());
                    continue;
                }
                if apply {
                    match capture_preimage_and_install(src_path, dst_cfg) {
                        Ok(pre) => {
                            installed_configs.push(dst_cfg.to_string_lossy().into_owned());
                            preimages.push(pre);
                        }
                        Err(e) => {
                            errors.push(format!("Config install failed ({}): {e}", dst_cfg.display()));
                            break;
                        }
                    }
                } else {
                    installed_configs.push(format!("(dry-run) {}", dst_cfg.to_string_lossy()));
                }
            }
        }
    }

    let rollback_actions = if apply && !errors.is_empty() {
        installed_bins.clear();
        installed_configs.clear();
        rollback_install_preimages(&preimages)
    } else {
        cleanup_install_backups(&preimages);
        Vec::new()
    };

    let overall_success = errors.is_empty();
    let rolled_back = !rollback_actions.is_empty();
    Ok(InstallFrameworkReport {
        computer_name: crate::identity::local_hostname(),
        os_family: env::consts::OS.to_string(),
        architecture: env::consts::ARCH.to_string(),
        source_binary: exe_path.to_string_lossy().into_owned(),
        installed_binaries: installed_bins,
        installed_configs,
        apply_mode: apply,
        overall_success,
        rolled_back,
        rollback_actions,
        errors,
    })
}

/// Chooses the registry file that `install` copies to the per-OS default location.
///
/// The source is the `--registry` flag or `PCAI_TB_REGISTRY` and nothing else: the per-OS default is the
/// destination, and no repository file is a source because the repository ships only an example. Returns `None`
/// (install the binary only) when neither names a file.
///
/// # Errors
///
/// Returns an error when the named registry is missing or does not validate.
pub fn resolve_install_registry_source(explicit_registry: Option<&Path>) -> Result<Option<PathBuf>> {
    resolve_install_registry_source_from(resolve_registry_location(explicit_registry).as_ref())
}

fn resolve_install_registry_source_from(
    location: Option<&crate::identity::RegistryLocation>,
) -> Result<Option<PathBuf>> {
    match location {
        Some(loc) if loc.origin != RegistryOrigin::Default => {
            let (_, loaded_reg_path) = load_peer_registry_checked(Some(&loc.path))?;
            Ok(loaded_reg_path.map(PathBuf::from))
        }
        _ => Ok(None),
    }
}

pub fn install_framework(apply: bool, explicit_registry: Option<&Path>) -> Result<InstallFrameworkReport> {
    let exe_path = env::current_exe()?;
    let bin_name = if cfg!(target_os = "windows") {
        "pcai-tb.exe"
    } else {
        "pcai-tb"
    };

    let home = env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .unwrap_or_default();

    let mut target_bins = Vec::new();
    if !home.is_empty() {
        let hp = PathBuf::from(&home);
        target_bins.push(hp.join("bin").join(bin_name));
        target_bins.push(hp.join(".local").join("bin").join(bin_name));
    }
    if cfg!(target_os = "windows") {
        for repo_root in [r"C:\codedev\PC-AI", r"C:\codedev\PC_AI"] {
            if Path::new(repo_root).is_dir() {
                target_bins.push(PathBuf::from(repo_root).join("bin").join(bin_name));
            }
        }
    }

    let reg_src_buf = resolve_install_registry_source(explicit_registry)?;
    let mut target_configs = Vec::new();
    if reg_src_buf.is_some() {
        let xdg = env::var_os("XDG_CONFIG_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let home_path = if home.is_empty() {
            None
        } else {
            Some(PathBuf::from(&home))
        };
        target_configs.extend(crate::identity::default_registry_path_for(
            home_path.as_deref(),
            xdg.as_deref(),
            cfg!(windows),
        ));
    }

    install_framework_with_paths(&exe_path, &target_bins, reg_src_buf.as_deref(), &target_configs, apply)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::compute_commutative_pairwise_ipv4;
    use std::sync::Mutex;

    fn doc_planes() -> AddressPlaneConfig {
        AddressPlaneConfig {
            ula_prefix: "fd00:db8:1".into(),
            pool: crate::address_plane::PairwisePool::parse("198.51.100.0/24").unwrap(),
            allow_label_prefix: true,
        }
    }

    fn table_with(prefix: &str, interface: &str, index: u32, protocol: &str) -> LiveRoutingTable {
        let mut table = LiveRoutingTable::default();
        table.routes.push(crate::address_plane::LiveRoute {
            prefix: crate::address_plane::IpPrefix::parse(prefix).unwrap(),
            interface: interface.into(),
            interface_index: Some(index),
            metric: Some(256),
            protocol: protocol.into(),
            table: None,
        });
        table
    }

    // Protects the register Apply boundary: a live route on another interface that overlaps the fabric planes
    // (here a router-advertised prefix and a Docker network) stops --apply with an AddressPlaneGate error, and the
    // same routes owned by the USB4 adapter or a clean table do not. Detects a gate that fires on the fabric's own
    // routes (which would block every re-register), one that never fires, and one that fires in a read-only run.
    // Needs nothing live; breadcrumb: assess_address_planes, address_plane_gate.
    #[test]
    fn register_apply_is_refused_on_a_live_overlap_and_only_then() {
        let config = doc_planes();
        let managed = vec![(31, "Ethernet 18".to_string())];
        for (prefix, interface, protocol) in [
            ("fd00:db8:1:d700::/64", "Ethernet 4", "RouterDiscovery"),
            ("198.51.100.0/24", "docker0", "Local"),
        ] {
            let report = assess_address_planes(&config, 4, Ok(table_with(prefix, interface, 9, protocol)), &managed);
            assert!(report.refused, "{prefix} on {interface} must be refused");
            let gate = address_plane_gate(&report, true).expect("apply is gated");
            assert_eq!(gate.category, "AddressPlaneGate");
            assert!(gate.error.as_deref().unwrap().contains(prefix));
            assert!(
                address_plane_gate(&report, false).is_none(),
                "a read-only run reports, never gates"
            );
        }
        // Positive control: the same prefix on the managed USB4 adapter is the fabric's own route.
        let own = assess_address_planes(
            &config,
            25,
            Ok(table_with("fd00:db8:1:d700::/64", "Ethernet 18", 31, "Manual")),
            &managed,
        );
        assert!(!own.refused);
        assert!(address_plane_gate(&own, true).is_none());
        // A table that cannot be read warns instead of passing silently, and does not brick register.
        let unreadable = assess_address_planes(&config, 4, Err(anyhow::anyhow!("access denied")), &managed);
        assert!(!unreadable.refused);
        assert!(unreadable
            .findings
            .iter()
            .any(|f| f.kind == crate::address_plane::FindingKind::LiveTableUnavailable));
    }

    // Protects the metric warning on the register path: the default 5 is not below Tailscale's, a lower metric is Detects a register run that stays silent about the tie. Needs nothing; breadcrumb: assess_address_planes.
    #[test]
    fn register_warns_on_a_metric_that_ties_with_tailscale() {
        let config = doc_planes();
        let tie = assess_address_planes(&config, 5, Ok(LiveRoutingTable::default()), &[]);
        assert!(tie
            .findings
            .iter()
            .any(|f| f.kind == crate::address_plane::FindingKind::MetricNotBelowTailscale));
        assert!(!tie.refused, "a tie is a warning, scheduled by the owner");
        let distinct = assess_address_planes(&config, 4, Ok(LiveRoutingTable::default()), &[]);
        assert!(distinct.findings.is_empty(), "{:?}", distinct.findings);
    }

    fn example_registry_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../Config/thunderbolt-peers.example.json")
    }

    // Protects absent-device reporting; detects vacuous success and successful
    // Apply with no present adapter. Needs fixtures only; breadcrumb: registration_preflight_actions.
    #[test]
    fn registration_absence_is_an_explicit_failed_action() {
        let id = resolve_peer_identity(Some("dtm-p1gen9"), None, Some(&example_registry_path())).unwrap();
        for apply in [false, true] {
            let actions = registration_preflight_actions(&id, 0, apply, Some(&id));
            assert_eq!(actions.len(), 1);
            assert_eq!(actions[0].category, "RegistrationPresenceGate");
            assert!(actions[0].error.is_some());
            assert!(!actions[0].applied);
            assert!(check_applied_actions(&actions).is_err());
        }
        assert!(registration_preflight_actions(&id, 1, true, Some(&id)).is_empty());
    }

    // Protects local Apply identity; detects unregistered, absent OS identity and
    // registered-host impersonation. Needs fixture registry; breadcrumb: registration_preflight_actions.
    #[test]
    fn registration_apply_requires_matching_registered_os_identity() {
        let reg = example_registry_path();
        let local = resolve_peer_identity(Some("dtm-p1gen9"), None, Some(&reg)).unwrap();
        let other = resolve_peer_identity(Some("minisforum"), None, Some(&reg)).unwrap();
        let unknown = resolve_peer_identity(Some("unregistered-machine"), None, Some(&reg)).unwrap();
        for (requested, os) in [
            (&unknown, Some(&local)),
            (&other, Some(&local)),
            (&local, None),
            (&local, Some(&unknown)),
        ] {
            let actions = registration_preflight_actions(requested, 1, true, os);
            assert_eq!(actions.len(), 1);
            assert_eq!(actions[0].category, "LocalIdentityGate");
            assert!(check_applied_actions(&actions).is_err());
            assert!(registration_preflight_actions(requested, 1, false, os).is_empty());
        }
        let alias = resolve_peer_identity(Some("DTM-P1GEN9"), None, Some(&reg)).unwrap();
        assert!(registration_preflight_actions(&alias, 1, true, Some(&local)).is_empty());
    }

    struct MockFailingCommandRunner {
        fail_category_substring: String,
        invocations: Mutex<Vec<String>>,
    }

    impl CommandRunner for MockFailingCommandRunner {
        fn run(&self, program: &str, args: &[&str]) -> (bool, String) {
            let cmd = format!("{program} {}", args.join(" "));
            self.invocations.lock().unwrap().push(cmd.clone());
            if cmd.contains(&self.fail_category_substring) {
                (false, format!("Simulated OS command failure for: {cmd}"))
            } else {
                (true, "Ok.".to_string())
            }
        }
    }

    #[cfg(windows)]
    fn run_windows_mtu_transaction(mtu4: u32, mtu6: u32, fail_command: &str) -> (Vec<PlannedAction>, Vec<String>) {
        let registry = example_registry_path();
        let local_id = resolve_peer_identity(Some("windows-mtu-fixture"), None, Some(&registry)).unwrap();
        let adapter = ThunderboltAdapterState {
            interface_index: 23,
            interface_alias: "USB4 test adapter".to_string(),
            interface_description: "USB4(TM) P2P Network Adapter".to_string(),
            adapter_guid: "{11111111-2222-3333-4444-555555555555}".to_string(),
            mac_address: "AA-BB-CC-DD-EE-01".to_string(),
            operational_status: "Up".to_string(),
            speed_known: false,
            transmit_link_speed_bps: 0,
            receive_link_speed_bps: 0,
            link_speed_gbps: 0.0,
            ipv4_mtu_bytes: mtu4,
            ipv6_mtu_bytes: mtu6,
            metric_known: true,
            ipv4_metric: 25,
            ipv6_metric: 25,
            xdomain_peer_device_name: None,
            xdomain_peer_unique_id: None,
            external_owner: None,
            pnp_instance_id: None,
            parent_hub_chain: vec![],
            topology_path_class: None,
            addresses: vec![],
            neighbors: vec![],
        };
        let runner = MockFailingCommandRunner {
            fail_category_substring: fail_command.to_string(),
            invocations: Mutex::new(Vec::new()),
        };
        let (actions, _) = plan_and_apply_adapter_actions_with_rollback(
            &runner, &adapter, &local_id, None, true, false, 62000, 5, false, None,
        );
        let mtu_commands = runner
            .invocations
            .into_inner()
            .unwrap()
            .into_iter()
            .filter(|command| command.contains("mtu="))
            .collect();
        (actions, mtu_commands)
    }

    // Protects Windows MTU custody and detects loss of rollback after a selective IPv6 setter failure.
    // Needs a mocked Windows command runner and example registry; breadcrumb: plan_and_apply_adapter_actions_with_rollback.
    #[cfg(windows)]
    #[test]
    fn windows_mtu_partial_apply_restores_only_changed_family() {
        for (failed_family, rollback_family, rollback_mtu) in [("ipv6", "ipv4", 1500), ("ipv4", "ipv6", 9000)] {
            let failure = format!("{failed_family} set subinterface 23 mtu=62000");
            let (actions, commands) = run_windows_mtu_transaction(1500, 9000, &failure);
            let mtu = actions.iter().find(|action| action.category == "InterfaceMtu").unwrap();

            assert!(!mtu.applied && mtu.error.is_some());
            assert_eq!(
                commands,
                [
                    "netsh interface ipv4 set subinterface 23 mtu=62000 store=active",
                    "netsh interface ipv4 set subinterface 23 mtu=62000 store=persistent",
                    "netsh interface ipv6 set subinterface 23 mtu=62000 store=active",
                    "netsh interface ipv6 set subinterface 23 mtu=62000 store=persistent",
                    &format!("netsh interface {rollback_family} set subinterface 23 mtu={rollback_mtu} store=active"),
                    &format!(
                        "netsh interface {rollback_family} set subinterface 23 mtu={rollback_mtu} store=persistent"
                    ),
                ]
            );
        }
    }

    // Protects distinct Windows family preimages and detects an IPv4 value copied into IPv6 on rollback.
    // Needs a mocked Windows metric failure and example registry; breadcrumb: rollback_applied_adapter_actions.
    #[cfg(windows)]
    #[test]
    fn windows_mtu_later_failure_restores_each_family_preimage() {
        let (actions, commands) = run_windows_mtu_transaction(1500, 9000, "metric=5");
        let mtu = actions.iter().find(|action| action.category == "InterfaceMtu").unwrap();

        assert!(mtu.applied && mtu.error.is_none());
        assert!(check_applied_actions(&actions).is_err());
        assert_eq!(
            commands,
            [
                "netsh interface ipv4 set subinterface 23 mtu=62000 store=active",
                "netsh interface ipv4 set subinterface 23 mtu=62000 store=persistent",
                "netsh interface ipv6 set subinterface 23 mtu=62000 store=active",
                "netsh interface ipv6 set subinterface 23 mtu=62000 store=persistent",
                "netsh interface ipv6 set subinterface 23 mtu=9000 store=active",
                "netsh interface ipv6 set subinterface 23 mtu=9000 store=persistent",
                "netsh interface ipv4 set subinterface 23 mtu=1500 store=active",
                "netsh interface ipv4 set subinterface 23 mtu=1500 store=persistent",
            ]
        );
    }

    // Protects successful and idempotent Windows MTU updates and detects writes without a known preimage.
    // Needs the mocked Windows adapter and example registry; breadcrumb: apply_interface_mtu.
    #[cfg(windows)]
    #[test]
    fn windows_mtu_preserves_already_configured_or_unknown_family() {
        let no_command_fails = "fixture-no-command-matches-this-token";
        let (actions, commands) = run_windows_mtu_transaction(1500, 62000, no_command_fails);
        assert!(check_applied_actions(&actions).is_ok());
        assert_eq!(
            commands,
            [
                "netsh interface ipv4 set subinterface 23 mtu=62000 store=active",
                "netsh interface ipv4 set subinterface 23 mtu=62000 store=persistent",
            ]
        );

        let (actions, commands) = run_windows_mtu_transaction(1500, 0, no_command_fails);
        let mtu = actions.iter().find(|action| action.category == "InterfaceMtu").unwrap();
        assert!(!mtu.applied && mtu.error.is_some());
        assert!(commands.is_empty());
    }

    #[test]
    fn test_plan_and_apply_adapter_actions_enforces_metric_surfaces_failures_and_rolls_back() {
        let reg_path = example_registry_path();
        let adapter = ThunderboltAdapterState {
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
            ipv4_mtu_bytes: 1500,
            ipv6_mtu_bytes: 1500,
            metric_known: true,
            ipv4_metric: 25,
            ipv6_metric: 25,
            xdomain_peer_device_name: None,
            xdomain_peer_unique_id: None,
            external_owner: None,
            pnp_instance_id: None,
            parent_hub_chain: vec![],
            topology_path_class: None,
            addresses: vec![],
            neighbors: vec![],
        };

        let local_id =
            resolve_peer_identity(Some("dtm-p1gen7"), Some("dtm-p1gen9"), Some(&reg_path)).expect("resolve local_id");

        let runner = MockFailingCommandRunner {
            fail_category_substring: if cfg!(target_os = "windows") {
                "metric=5".to_string()
            } else {
                "fd00:db8:1::9/128".to_string()
            },
            invocations: Mutex::new(Vec::new()),
        };

        let (actions, rollback_log) = plan_and_apply_adapter_actions_with_rollback(
            &runner,
            &adapter,
            &local_id,
            Some("dtm-p1gen9"),
            true,
            false,
            62000,
            5,
            true,
            Some(&reg_path),
        );

        let mtu_act = actions
            .iter()
            .find(|a| a.category == "InterfaceMtu")
            .expect("InterfaceMtu action present");
        assert!(mtu_act.applied);
        assert!(mtu_act.error.is_none());

        assert!(
            check_applied_actions(&actions).is_err(),
            "check_applied_actions must fail when a mutating step fails"
        );
        assert!(
            !rollback_log.is_empty(),
            "Rollback log must record restoration of prior adapter settings when apply fails"
        );
        assert!(
            rollback_log
                .iter()
                .any(|entry| entry.contains("Rollback InterfaceMtu to 1500")),
            "Rollback must restore preimage MTU=1500: {rollback_log:?}"
        );
    }

    #[test]
    fn test_plan_and_apply_adapter_actions_preserves_external_owner_custody() {
        let reg_path = example_registry_path();
        let adapter = ThunderboltAdapterState {
            interface_index: 9,
            interface_alias: "ms01-peer-b".to_string(),
            interface_description: "USB4/Thunderbolt P2P (veth)".to_string(),
            adapter_guid: "00000009-0000-0000-0000-000000000000".to_string(),
            mac_address: "AA-BB-CC-DD-EE-09".to_string(),
            operational_status: "Up".to_string(),
            speed_known: true,
            transmit_link_speed_bps: 20_000_000_000,
            receive_link_speed_bps: 20_000_000_000,
            link_speed_gbps: 20.0,
            ipv4_mtu_bytes: 1500,
            ipv6_mtu_bytes: 1500,
            metric_known: true,
            ipv4_metric: 10,
            ipv6_metric: 10,
            xdomain_peer_device_name: Some("example-peer-b".to_string()),
            xdomain_peer_unique_id: Some("bab38780-0019-a9b4-ffff-ffffffffffff".to_string()),
            external_owner: Some("ms01-usb4-extension (ifalias=ms01-usb4:owner)".to_string()),
            pnp_instance_id: None,
            parent_hub_chain: vec![],
            topology_path_class: None,
            addresses: vec![],
            neighbors: vec![],
        };

        let local_id = resolve_peer_identity(Some("minisforum"), Some("example-peer-b"), Some(&reg_path))
            .expect("resolve local_id");
        let runner = MockFailingCommandRunner {
            fail_category_substring: "never".to_string(),
            invocations: Mutex::new(Vec::new()),
        };

        let actions = plan_and_apply_adapter_actions(
            &runner,
            &adapter,
            &local_id,
            Some("example-peer-b"),
            true,
            false,
            62000,
            5,
            true,
            Some(&reg_path),
        );

        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].category, "ExternalOwnerCustody");
        assert!(actions[0].already_in_desired_state);
        assert!(
            runner.invocations.lock().unwrap().is_empty(),
            "Externally owned interface must never be mutated by pcai-tb"
        );
    }

    #[test]
    fn test_install_framework_with_paths_stages_verifies_hash_and_rolls_back_on_partial_failure() {
        let temp_root = env::temp_dir().join(format!("pcai_tb_install_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_root);
        fs::create_dir_all(&temp_root).unwrap();

        let src_bin = temp_root.join("src_pcai_tb.exe");
        fs::write(&src_bin, b"pcai-tb-test-binary-payload-v2").unwrap();
        let dst_bin1 = temp_root.join("out_bin1").join("pcai-tb.exe");
        let dst_bin2 = temp_root.join("out_bin2").join("pcai-tb.exe");

        // Pre-populate dst_bin1 with v1 content so we can verify rollback restores v1!
        fs::create_dir_all(dst_bin1.parent().unwrap()).unwrap();
        fs::write(&dst_bin1, b"preexisting-v1-binary").unwrap();

        // Create a directory at dst_bin2 so installing a file to dst_bin2 fails after dst_bin1 succeeded!
        fs::create_dir_all(&dst_bin2).unwrap();

        let partial_fail_report =
            install_framework_with_paths(&src_bin, &[dst_bin1.clone(), dst_bin2.clone()], None, &[], true)
                .expect("install returns structured report");

        assert!(
            !partial_fail_report.overall_success,
            "Partial multi-target install failure must set overall_success=false"
        );
        assert!(
            partial_fail_report.rolled_back,
            "Partial multi-target install failure must trigger rollback"
        );
        assert_eq!(
            fs::read(&dst_bin1).unwrap(),
            b"preexisting-v1-binary",
            "Rollback must restore pre-existing v1 binary on dst_bin1 when dst_bin2 fails"
        );

        // Now remove the directory at dst_bin2 and verify clean multi-target install succeeds
        fs::remove_dir_all(&dst_bin2).unwrap();
        let ok_report = install_framework_with_paths(&src_bin, &[dst_bin1.clone(), dst_bin2.clone()], None, &[], true)
            .expect("install ok");
        assert!(ok_report.overall_success);
        assert!(!ok_report.rolled_back);
        assert!(ok_report.errors.is_empty());
        assert_eq!(fs::read(&dst_bin1).unwrap(), b"pcai-tb-test-binary-payload-v2");
        assert_eq!(fs::read(&dst_bin2).unwrap(), b"pcai-tb-test-binary-payload-v2");

        let _ = fs::remove_dir_all(&temp_root);
    }

    // Protects the install source rule: only --registry or PCAI_TB_REGISTRY name a source, the per-OS
    // default is the destination, and no repository file is ever a source. Detects a regression to
    // copying a checkout file or the default over itself, and a bad explicit file passing silently.
    // Needs private temporary files and no process environment; breadcrumb: resolve_install_registry_source_from.
    #[test]
    fn test_resolve_install_registry_source_uses_only_flag_or_environment() {
        use crate::identity::{resolve_registry_location_from, RegistryOrigin};
        let temp = tempfile::tempdir().unwrap();
        let named = temp.path().join("named.json");
        let missing = temp.path().join("missing.json");
        let home = temp.path().join("home");
        let default_path = crate::identity::default_registry_path_for(Some(&home), None, cfg!(windows)).unwrap();
        fs::create_dir_all(default_path.parent().unwrap()).unwrap();
        let fixture = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../Config/thunderbolt-peers.example.json"
        ));
        fs::write(&named, fixture).unwrap();
        fs::write(&default_path, fixture).unwrap();
        let locate = |flag: Option<&Path>, env_value: Option<&std::ffi::OsStr>| {
            resolve_registry_location_from(flag, env_value, Some(&home), None, cfg!(windows))
        };

        // A flag and an environment value are sources.
        let by_flag = locate(Some(&named), None);
        assert_eq!(by_flag.as_ref().map(|l| l.origin), Some(RegistryOrigin::Flag));
        assert_eq!(
            resolve_install_registry_source_from(by_flag.as_ref()).unwrap(),
            Some(named.clone())
        );
        let by_env = locate(None, Some(named.as_os_str()));
        assert_eq!(by_env.as_ref().map(|l| l.origin), Some(RegistryOrigin::Environment));
        assert_eq!(
            resolve_install_registry_source_from(by_env.as_ref()).unwrap(),
            Some(named.clone())
        );

        // The default path is the destination, never a source, even when a valid file already sits there.
        let by_default = locate(None, None);
        assert_eq!(by_default.as_ref().map(|l| l.origin), Some(RegistryOrigin::Default));
        assert_eq!(resolve_install_registry_source_from(by_default.as_ref()).unwrap(), None);
        assert_eq!(resolve_install_registry_source_from(None).unwrap(), None);

        // A missing or malformed named file is an error, not a fall-through to the default.
        let bad_flag = locate(Some(&missing), None);
        assert!(resolve_install_registry_source_from(bad_flag.as_ref()).is_err());
        let bad_env = locate(None, Some(missing.as_os_str()));
        assert!(resolve_install_registry_source_from(bad_env.as_ref()).is_err());
        fs::write(&named, "invalid JSON").unwrap();
        assert!(resolve_install_registry_source_from(locate(Some(&named), None).as_ref()).is_err());
    }

    #[test]
    fn test_ipv6_addrs_equal_handles_rfc5952_single_zero_hextet_and_leading_zeros() {
        // The two spellings differ as strings, so the equal-text fast path cannot answer: only parsing can.
        assert!(ipv6_addrs_equal(
            "fd00:db8:1:d700:0:c546:83ee:7cdf",
            "fd00:db8:1:d700::c546:83ee:7cdf"
        ));
        assert!(ipv6_addrs_equal(
            "fe80::d700:9058:d9e:d2a7%54",
            "fe80::d700:9058:0d9e:d2a7/64"
        ));
        assert!(!ipv6_addrs_equal("fd00:db8:1:d700::c546:83ee:7cdf", "fd00:db8:1::9"));
    }

    fn hub_adapter(
        index: u32,
        mac: &str,
        guid: &str,
        addresses: &[(&str, u8)],
        neighbors: &[&str],
    ) -> ThunderboltAdapterState {
        use crate::platform::{AdapterAddressEntry, NeighborCacheEntry};
        ThunderboltAdapterState {
            interface_index: index,
            interface_alias: format!("Ethernet {index}"),
            interface_description: "USB4(TM) P2P Network Adapter #2".to_string(),
            adapter_guid: guid.to_string(),
            mac_address: mac.to_string(),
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
            addresses: addresses
                .iter()
                .map(|(address, prefix_length)| AdapterAddressEntry {
                    address: (*address).to_string(),
                    address_family: if address.contains(':') { "IPv6" } else { "IPv4" }.to_string(),
                    prefix_length: *prefix_length,
                    is_link_local: address.starts_with("fe80") || address.starts_with("169.254"),
                    is_ula: address.starts_with("fd"),
                    is_apipa: address.starts_with("169.254"),
                })
                .collect(),
            neighbors: neighbors
                .iter()
                .map(|ip| NeighborCacheEntry {
                    interface_index: index,
                    ip_address: (*ip).to_string(),
                    address_family: "IPv6".to_string(),
                    link_layer_address: "02-00-00-09-00-28".to_string(),
                    state: "Stale".to_string(),
                    is_router: false,
                })
                .collect(),
        }
    }

    // Protects exact target selection and the manual all-adapters default.
    // Detects scope leakage or fallback on stale/ambiguous GUIDs. Needs in-memory adapters.
    // Breadcrumb: select_registration_adapters, register_local_thunderbolt_fabric_scoped.
    #[test]
    fn scoped_registration_limits_changes_to_exact_connected_guids() {
        let first = "a0000000-0000-4000-8000-000000000011";
        let second = "a0000000-0000-4000-8000-000000000022";
        let healthy = "a0000000-0000-4000-8000-000000000033";
        let down = "a0000000-0000-4000-8000-000000000044";
        let mut snapshot = [
            hub_adapter(11, "02-00-00-0A-00-11", first, &[], &[]),
            hub_adapter(22, "02-00-00-0A-00-22", second, &[], &[]),
            hub_adapter(33, "02-00-00-0A-00-33", healthy, &[], &[]),
            hub_adapter(44, "02-00-00-0A-00-44", down, &[], &[]),
        ];
        snapshot[2].ipv4_mtu_bytes = 9000;
        snapshot[2].ipv6_mtu_bytes = 9000;
        snapshot[3].operational_status = "Down".into();
        let up = &snapshot[..3];
        let select = |guids: &[String]| {
            select_registration_adapters(up, guids).map(|targets| {
                targets
                    .iter()
                    .map(|adapter| adapter.interface_index)
                    .collect::<Vec<_>>()
            })
        };
        assert_eq!(select(&[]).unwrap(), [11, 22, 33]);
        assert_eq!(
            select(&[format!("{{{first}}}").to_uppercase(), second.into()]).unwrap(),
            [11, 22]
        );
        assert!(select(&[first.into(), "stale".into()]).is_err());
        assert!(select(&[first.into(), first.into()]).is_err());
        assert!(select(&[snapshot[2].mac_address.clone()]).is_err());
        assert!(select_registration_adapters(&snapshot, &[down.into()]).is_err());
        snapshot[2].adapter_guid = first.into();
        assert!(select_registration_adapters(&snapshot, &[first.into()]).is_err());
    }

    /// The NUC-side /30 address toward Gen9. It is derived from the two host names, so it is computed here, not written down.
    fn nuc_pool_address() -> String {
        compute_commutative_pairwise_ipv4("dtm-p1gen9", "dtm-super-nuc")
            .unwrap()
            .peer_ipv4_address
    }

    /// The NUC's Gen9-facing adapter as recorded on 2026-11-21 (MAC/GUID sanitized).
    fn recorded_nuc_gen9_adapter() -> ThunderboltAdapterState {
        let nuc_pool = nuc_pool_address();
        hub_adapter(
            19,
            "02-00-00-0B-00-19",
            "{a0000000-0000-4000-8000-000000000b19}",
            &[
                ("fe80::d700:9058:d9e:d2a7", 64),
                ("fe80::b:19", 64),
                ("fe80::5e:53:50", 64),
                ("fd00:db8:1:d700:0:9058:d9e:d2a7", 128),
                ("fd00:db8:1::50", 128),
                (nuc_pool.as_str(), 30),
            ],
            &["fe80::9:28"],
        )
    }

    /// Records commands. `show` returns the next queued route listing (the last repeats);
    /// any command containing `fail_containing` fails.
    struct RecordingRunner {
        fail_show: bool,
        fail_containing: Option<String>,
        route_listings: Mutex<std::collections::VecDeque<String>>,
        invocations: Mutex<Vec<String>>,
    }

    impl RecordingRunner {
        fn new(fail_containing: Option<&str>, listings: &[String]) -> Self {
            RecordingRunner {
                fail_show: false,
                fail_containing: fail_containing.map(str::to_string),
                route_listings: Mutex::new(listings.iter().cloned().collect()),
                invocations: Mutex::new(vec![]),
            }
        }
    }

    impl CommandRunner for RecordingRunner {
        fn run(&self, program: &str, args: &[&str]) -> (bool, String) {
            let command = format!("{program} {}", args.join(" "));
            self.invocations.lock().unwrap().push(command.clone());
            if args.contains(&"show") {
                if self.fail_show {
                    return (false, "Simulated route-table read failure".to_string());
                }
                let mut queue = self.route_listings.lock().unwrap();
                let listing = if queue.len() > 1 {
                    queue.pop_front()
                } else {
                    queue.front().cloned()
                };
                return (true, listing.unwrap_or_default());
            }
            match &self.fail_containing {
                Some(needle) if command.contains(needle.as_str()) => (false, format!("Simulated failure: {command}")),
                _ => (true, "Ok.".to_string()),
            }
        }
    }

    /// A route table line both parsers read: netsh (prefix then Idx) and iproute2 (prefix first).
    fn route_table(index: u32, ulas: &[String]) -> String {
        ulas.iter()
            .map(|ula| format!("{ula}/128 {index} Ethernet {index}"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Realistic OS-specific IPv6 route table lines with explicit metric and optional gateway.
    fn route_table_with_metric(index: u32, metric: u32, gateway: Option<&str>, ulas: &[String]) -> String {
        ulas.iter()
            .map(|ula| {
                if cfg!(target_os = "windows") {
                    match gateway {
                        Some(gw) => format!("No       Manual    {metric}  {ula}/128  {index}  {gw}"),
                        None => format!("No       Manual    {metric}  {ula}/128  {index}  Ethernet {index}"),
                    }
                } else {
                    match gateway {
                        Some(gw) => format!("{ula} via {gw} metric {metric} pref medium"),
                        None => format!("{ula} metric {metric} pref medium"),
                    }
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    // Protects: hub/multi-port hosts. Detects: the old behaviour, where --peer on a host with
    // two USB4 adapters (the NUC) was silently ignored; also alias/index selection. Needs:
    // adapter fixtures only. Breadcrumb: bind_peer_hint.
    #[test]
    fn peer_hint_on_multi_adapter_host_needs_guid_or_mac_selector() {
        let gen9_side = recorded_nuc_gen9_adapter();
        let gen7_side = hub_adapter(
            12,
            "02-00-00-0B-00-12",
            "{a0000000-0000-4000-8000-000000000b12}",
            &[],
            &[],
        );
        let adapters = vec![gen9_side, gen7_side];

        let mut bound = HashMap::new();
        let gate = bind_peer_hint(&adapters, &mut bound, "dtm-p1gen9", None)
            .unwrap()
            .unwrap();
        assert_eq!(gate.category, "PeerHintGate");
        assert!(gate.error.as_deref().unwrap().contains("--adapter"));
        assert!(bound.is_empty());

        for selector in [
            "02-00-00-0b-00-19",
            "0200000B0019",
            "A0000000-0000-4000-8000-000000000B19",
        ] {
            let mut bound = HashMap::new();
            assert!(bind_peer_hint(&adapters, &mut bound, "dtm-p1gen9", Some(selector))
                .unwrap()
                .is_none());
            assert_eq!(bound.get(&19).map(String::as_str), Some("dtm-p1gen9"));
        }
        for wrong in ["Ethernet 19", "19", "02-00-00-0B-00-99"] {
            assert!(bind_peer_hint(&adapters, &mut HashMap::new(), "dtm-p1gen9", Some(wrong)).is_err());
        }

        let mut discovered = HashMap::from([(19, "dtm-p1gen9".to_string())]);
        assert!(bind_peer_hint(&adapters, &mut discovered, "dtm-p1gen9", None)
            .unwrap()
            .is_none());
        let mut single = HashMap::new();
        assert!(bind_peer_hint(&adapters[..1], &mut single, "dtm-p1gen9", None)
            .unwrap()
            .is_none());
        assert_eq!(single.get(&19).map(String::as_str), Some("dtm-p1gen9"));
    }

    // Protects: unregister removes exactly what register owns. Detects: recomputation drift
    // (the recorded NUC addresses must equal the registry derivation), touching the
    // unregistered Gen7-facing adapter, or claiming a peer that is not on this link.
    // Needs: repository registry and recorded NUC state. Breadcrumb: plan_and_apply_unregister_actions.
    #[test]
    fn unregister_plan_matches_recorded_nuc_registration_and_spares_other_adapter() {
        let reg = example_registry_path();
        let nuc = resolve_peer_identity(Some("dtm-super-nuc"), None, Some(&reg)).unwrap();
        let gen9 = resolve_peer_identity(Some("dtm-p1gen9"), None, Some(&reg)).unwrap();
        let gen7 = resolve_peer_identity(Some("dtm-p1gen7"), None, Some(&reg)).unwrap();
        for recorded in ["fe80::d700:9058:d9e:d2a7", "fe80::5e:53:50"] {
            assert!(nuc
                .all_link_local_addresses
                .iter()
                .any(|a| ipv6_addrs_equal(a, recorded)));
        }
        for recorded in ["fd00:db8:1:d700:0:9058:d9e:d2a7", "fd00:db8:1::50"] {
            assert!(nuc.all_ula_addresses.iter().any(|a| ipv6_addrs_equal(a, recorded)));
        }
        // The NUC's recorded route table held both Gen9 ULAs on ifIndex 19 at metric 5.
        let runner = RecordingRunner::new(None, &[route_table(19, &gen9.all_ula_addresses)]);
        let peers = vec![gen7, gen9];

        let planned =
            plan_and_apply_unregister_actions(&runner, &recorded_nuc_gen9_adapter(), &nuc, &peers, false, false, false);
        assert!(
            runner.invocations.lock().unwrap().iter().all(|c| c.contains(" show ")),
            "dry-run ran a mutating command"
        );
        let pending: Vec<_> = planned.iter().filter(|a| !a.already_in_desired_state).collect();
        let count = |category: &str| pending.iter().filter(|a| a.category == category).count();
        assert_eq!(count("RemoveLocalIPv6LinkLocal"), nuc.all_link_local_addresses.len());
        assert_eq!(count("RemoveLocalIPv6ULA"), nuc.all_ula_addresses.len());
        assert_eq!(count("RemovePairwiseIPv4Subnet30"), 1);
        assert!(pending.iter().any(|a| a.target == format!("{}/30", nuc_pool_address())));
        let routes: Vec<_> = pending
            .iter()
            .filter(|a| a.category == "RemovePeerIPv6ULARoute128")
            .collect();
        assert_eq!(routes.len(), 2);
        assert!(routes.iter().all(|a| a.target.ends_with("(dtm-p1gen9)")));
        assert!(pending.iter().all(|a| !a.target.contains("dtm-p1gen7")));

        let other = hub_adapter(
            12,
            "02-00-00-0B-00-12",
            "{a0000000-0000-4000-8000-000000000b12}",
            &[("fe80::b:12", 64), ("169.254.194.182", 16)],
            &["fe80::7:31"],
        );
        let empty = RecordingRunner::new(None, &[String::new()]);
        let spared = plan_and_apply_unregister_actions(&empty, &other, &nuc, &peers, false, false, false);
        assert!(spared.iter().all(|a| a.already_in_desired_state), "{spared:?}");
    }

    // Protects: routes registered without a /30 or a neighbor entry (codex review of #336).
    // Detects: skipping installed /128 routes because the neighbor cache is empty, and
    // inventing removals when neither the table nor an explicit peer names them.
    // Needs: route-table fixtures. Breadcrumb: installed_ipv6_host_routes and explicit_peers.
    #[test]
    fn unregister_finds_routes_from_the_table_or_an_explicit_peer() {
        let reg = example_registry_path();
        let nuc = resolve_peer_identity(Some("dtm-super-nuc"), None, Some(&reg)).unwrap();
        let gen9 = resolve_peer_identity(Some("dtm-p1gen9"), None, Some(&reg)).unwrap();
        let bare = hub_adapter(
            19,
            "02-00-00-0B-00-19",
            "{a0000000-0000-4000-8000-000000000b19}",
            &[],
            &[],
        );
        let peers = vec![gen9.clone()];
        let pending_routes = |actions: &[PlannedAction]| {
            actions
                .iter()
                .filter(|a| a.category == "RemovePeerIPv6ULARoute128" && !a.already_in_desired_state)
                .count()
        };

        let installed = RecordingRunner::new(None, &[route_table(19, &gen9.all_ula_addresses)]);
        let found = plan_and_apply_unregister_actions(&installed, &bare, &nuc, &peers, false, false, false);
        assert_eq!(pending_routes(&found), 2);

        let elsewhere = RecordingRunner::new(None, &[route_table(4, &gen9.all_ula_addresses)]);
        let none = plan_and_apply_unregister_actions(&elsewhere, &bare, &nuc, &peers, false, false, false);
        if cfg!(target_os = "windows") {
            assert_eq!(pending_routes(&none), 0, "a route on another ifIndex was claimed");
        }
        let explicit = plan_and_apply_unregister_actions(&elsewhere, &bare, &nuc, &peers, true, false, false);
        assert!(explicit.iter().any(|a| a.category == "RemovePeerIPv6ULARoute128"));
    }

    // Protects: Apply reports real failures and tolerates already-absent routes only after
    // re-reading the route table. Detects: treating every route-delete failure as success, or
    // a failed address removal as applied. Needs: recording runner. Breadcrumb: unregister Apply.
    #[test]
    fn unregister_apply_distinguishes_absent_routes_from_failed_removals() {
        let reg = example_registry_path();
        let nuc = resolve_peer_identity(Some("dtm-super-nuc"), None, Some(&reg)).unwrap();
        let gen9 = resolve_peer_identity(Some("dtm-p1gen9"), None, Some(&reg)).unwrap();
        let installed = route_table(19, &gen9.all_ula_addresses);
        let gen9_ula = gen9.all_ula_addresses[0].clone();
        let peers = vec![gen9];
        let adapter = recorded_nuc_gen9_adapter();

        // Present when planned, gone when re-read after the failed delete.
        let absent = RecordingRunner::new(Some("route"), &[installed.clone(), String::new()]);
        let actions = plan_and_apply_unregister_actions(&absent, &adapter, &nuc, &peers, false, true, false);
        assert!(check_applied_actions(&actions).is_ok(), "{actions:?}");
        let log = absent.invocations.lock().unwrap().join("\n");
        assert!(log.contains(&nuc_pool_address()) && log.contains(&format!("{gen9_ula}/128")));

        let still_there = RecordingRunner::new(Some("route"), std::slice::from_ref(&installed));
        let actions = plan_and_apply_unregister_actions(&still_there, &adapter, &nuc, &peers, false, true, false);
        assert!(check_applied_actions(&actions).is_err());

        let address_fails = RecordingRunner::new(Some(&nuc_pool_address()), &[installed]);
        let actions = plan_and_apply_unregister_actions(&address_fails, &adapter, &nuc, &peers, false, true, false);
        let pair = actions
            .iter()
            .find(|a| a.category == "RemovePairwiseIPv4Subnet30")
            .unwrap();
        assert!(!pair.applied && pair.error.is_some());
        assert!(check_applied_actions(&actions).is_err());
    }

    // Protects: peer-scoped unregister on hub hosts. Detects: --peer without --adapter on a
    // multi-adapter host reaching every adapter (codex review of #336). Needs: nothing live.
    // Breadcrumb: unregister_peer_gate.
    #[test]
    fn peer_scoped_unregister_on_multi_adapter_host_needs_adapter() {
        let gate = unregister_peer_gate(Some("dtm-p1gen9"), None, 2).unwrap();
        assert_eq!(gate.category, "PeerHintGate");
        assert!(check_applied_actions(&[gate]).is_err());
        assert!(unregister_peer_gate(Some("dtm-p1gen9"), Some("02-00-00-0B-00-19"), 2).is_none());
        assert!(unregister_peer_gate(Some("dtm-p1gen9"), None, 1).is_none());
        assert!(unregister_peer_gate(None, None, 2).is_none());
    }

    // Protects: an unreadable route table fails closed (codex review of #336). Detects:
    // skipping peer routes silently and still removing local addresses, which reports success
    // with residual routes. Needs: a runner whose route-table read fails.
    // Breadcrumb: plan_and_apply_unregister_actions RouteTableRead gate.
    #[test]
    fn unreadable_route_table_refuses_unregister_on_that_adapter() {
        let reg = example_registry_path();
        let nuc = resolve_peer_identity(Some("dtm-super-nuc"), None, Some(&reg)).unwrap();
        let gen9 = resolve_peer_identity(Some("dtm-p1gen9"), None, Some(&reg)).unwrap();
        let mut runner = RecordingRunner::new(None, &[String::new()]);
        runner.fail_show = true;
        for apply in [false, true] {
            let actions = plan_and_apply_unregister_actions(
                &runner,
                &recorded_nuc_gen9_adapter(),
                &nuc,
                std::slice::from_ref(&gen9),
                false,
                apply,
                false,
            );
            assert_eq!(actions.len(), 1, "{actions:?}");
            assert_eq!(actions[0].category, "RouteTableRead");
            assert!(check_applied_actions(&actions).is_err());
        }
        assert!(
            runner.invocations.lock().unwrap().iter().all(|c| c.contains(" show ")),
            "a removal ran after the route table could not be read"
        );
    }

    // Protects: an explicit --adapter binding never silently loses to discovery (gemini review
    // of #336). Detects: or_insert keeping a different discovered peer on the selected adapter,
    // or the hinted peer being discovered on another adapter. Needs: adapter fixtures only.
    // Breadcrumb: bind_peer_hint conflict gates.
    #[test]
    fn explicit_adapter_binding_conflicting_with_discovery_is_refused() {
        let adapters = vec![
            recorded_nuc_gen9_adapter(),
            hub_adapter(
                12,
                "02-00-00-0B-00-12",
                "{a0000000-0000-4000-8000-000000000b12}",
                &[],
                &[],
            ),
        ];
        let mut other_peer_on_selected = HashMap::from([(19, "dtm-p1gen7".to_string())]);
        let gate = bind_peer_hint(
            &adapters,
            &mut other_peer_on_selected,
            "dtm-p1gen9",
            Some("02-00-00-0B-00-19"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(gate.category, "PeerHintGate");
        assert_eq!(other_peer_on_selected.get(&19).map(String::as_str), Some("dtm-p1gen7"));

        let mut peer_elsewhere = HashMap::from([(12, "dtm-p1gen9".to_string())]);
        let gate = bind_peer_hint(&adapters, &mut peer_elsewhere, "dtm-p1gen9", Some("02-00-00-0B-00-19"))
            .unwrap()
            .unwrap();
        assert!(gate.error.as_deref().unwrap().contains("ifIndex 12"));
        assert!(!peer_elsewhere.contains_key(&19));

        let mut agreeing = HashMap::from([(19, "DTM-P1GEN9".to_string())]);
        assert!(
            bind_peer_hint(&adapters, &mut agreeing, "dtm-p1gen9", Some("02-00-00-0B-00-19"))
                .unwrap()
                .is_none()
        );
    }

    #[cfg(windows)]
    fn run_windows_metric_transaction(
        metric4: u32,
        metric6: u32,
        fail_command: &str,
    ) -> (Vec<PlannedAction>, Vec<String>, Vec<String>) {
        let registry = example_registry_path();
        let local_id = resolve_peer_identity(Some("windows-metric-fixture"), None, Some(&registry)).unwrap();
        let adapter = ThunderboltAdapterState {
            interface_index: 23,
            interface_alias: "USB4 test adapter".to_string(),
            interface_description: "USB4(TM) P2P Network Adapter".to_string(),
            adapter_guid: "{11111111-2222-3333-4444-555555555555}".to_string(),
            mac_address: "AA-BB-CC-DD-EE-01".to_string(),
            operational_status: "Up".to_string(),
            speed_known: false,
            transmit_link_speed_bps: 0,
            receive_link_speed_bps: 0,
            link_speed_gbps: 0.0,
            ipv4_mtu_bytes: 62000,
            ipv6_mtu_bytes: 62000,
            metric_known: true,
            ipv4_metric: metric4,
            ipv6_metric: metric6,
            xdomain_peer_device_name: None,
            xdomain_peer_unique_id: None,
            external_owner: None,
            pnp_instance_id: None,
            parent_hub_chain: vec![],
            topology_path_class: None,
            addresses: vec![],
            neighbors: vec![],
        };
        let runner = MockFailingCommandRunner {
            fail_category_substring: fail_command.to_string(),
            invocations: Mutex::new(Vec::new()),
        };
        let (actions, rollback_log) = plan_and_apply_adapter_actions_with_rollback(
            &runner, &adapter, &local_id, None, true, false, 62000, 5, false, None,
        );
        let metric_commands = runner
            .invocations
            .into_inner()
            .unwrap()
            .into_iter()
            .filter(|command| command.contains("metric="))
            .collect();
        (actions, metric_commands, rollback_log)
    }

    // Protects Windows ActiveStore and PersistentStore convergence for interface metric and MTU.
    // Detects writing only store=persistent, which leaves live ActiveStore at the stale metric/MTU.
    // Needs a mocked Windows command runner and example registry; breadcrumb: apply_interface_metric, set_windows_interface_mtu.
    #[cfg(windows)]
    #[test]
    fn windows_active_and_persistent_stores_used_for_metric_and_mtu() {
        let registry = example_registry_path();
        let local_id = resolve_peer_identity(Some("windows-store-fixture"), None, Some(&registry)).unwrap();
        let adapter = ThunderboltAdapterState {
            interface_index: 23,
            interface_alias: "USB4 test adapter".to_string(),
            interface_description: "USB4(TM) P2P Network Adapter".to_string(),
            adapter_guid: "{11111111-2222-3333-4444-555555555555}".to_string(),
            mac_address: "AA-BB-CC-DD-EE-01".to_string(),
            operational_status: "Up".to_string(),
            speed_known: false,
            transmit_link_speed_bps: 0,
            receive_link_speed_bps: 0,
            link_speed_gbps: 0.0,
            ipv4_mtu_bytes: 1500,
            ipv6_mtu_bytes: 1500,
            metric_known: true,
            ipv4_metric: 25,
            ipv6_metric: 25,
            xdomain_peer_device_name: None,
            xdomain_peer_unique_id: None,
            external_owner: None,
            pnp_instance_id: None,
            parent_hub_chain: vec![],
            topology_path_class: None,
            addresses: vec![],
            neighbors: vec![],
        };
        let runner = MockFailingCommandRunner {
            fail_category_substring: "fixture-never-matches".to_string(),
            invocations: Mutex::new(Vec::new()),
        };
        let (actions, rollback_log) = plan_and_apply_adapter_actions_with_rollback(
            &runner, &adapter, &local_id, None, true, false, 62000, 5, false, None,
        );
        assert!(check_applied_actions(&actions).is_ok(), "{actions:?}");
        assert!(rollback_log.is_empty());
        let commands = runner.invocations.into_inner().unwrap();
        for expected in [
            "netsh interface ipv4 set subinterface 23 mtu=62000 store=active",
            "netsh interface ipv4 set subinterface 23 mtu=62000 store=persistent",
            "netsh interface ipv6 set subinterface 23 mtu=62000 store=active",
            "netsh interface ipv6 set subinterface 23 mtu=62000 store=persistent",
            "netsh interface ipv4 set interface 23 metric=5 store=active",
            "netsh interface ipv4 set interface 23 metric=5 store=persistent",
            "netsh interface ipv6 set interface 23 metric=5 store=active",
            "netsh interface ipv6 set interface 23 metric=5 store=persistent",
        ] {
            assert!(
                commands.iter().any(|cmd| cmd == expected),
                "missing expected command '{expected}' in {commands:?}"
            );
        }
    }

    // Protects Windows partial interface-metric apply rollback when IPv4 succeeds and IPv6 fails
    // (and the reverse). Detects leaving one family mutated when InterfaceMetric.applied is false.
    // Needs a mocked Windows command runner; breadcrumb: apply_interface_metric, rollback_interface_metric.
    #[cfg(windows)]
    #[test]
    fn windows_metric_partial_apply_rolls_back_changed_family() {
        for (failed_family, rollback_family, rollback_metric) in [("ipv6", "ipv4", 15), ("ipv4", "ipv6", 35)] {
            let failure = format!("{failed_family} set interface 23 metric=5");
            let (actions, commands, rollback_log) = run_windows_metric_transaction(15, 35, &failure);
            let metric = actions
                .iter()
                .find(|action| action.category == "InterfaceMetric")
                .unwrap();

            assert!(!metric.applied && metric.error.is_some());
            assert!(
                rollback_log
                    .iter()
                    .any(|entry| entry.contains(&format!("Rollback InterfaceMetric to {rollback_metric}"))),
                "expected rollback log for {rollback_family} metric {rollback_metric}: {rollback_log:?}"
            );
            assert_eq!(
                commands,
                [
                    "netsh interface ipv4 set interface 23 metric=5 store=active",
                    "netsh interface ipv4 set interface 23 metric=5 store=persistent",
                    "netsh interface ipv6 set interface 23 metric=5 store=active",
                    "netsh interface ipv6 set interface 23 metric=5 store=persistent",
                    &format!(
                        "netsh interface {rollback_family} set interface 23 metric={rollback_metric} store=active"
                    ),
                    &format!(
                        "netsh interface {rollback_family} set interface 23 metric={rollback_metric} store=persistent"
                    ),
                ]
            );
        }

        // Single-store failure (active succeeds, persistent fails) must also roll back the mutated family.
        let (actions, commands, _) =
            run_windows_metric_transaction(15, 35, "ipv4 set interface 23 metric=5 store=persistent");
        let metric = actions
            .iter()
            .find(|action| action.category == "InterfaceMetric")
            .unwrap();
        assert!(!metric.applied && metric.error.is_some());
        assert_eq!(
            commands,
            [
                "netsh interface ipv4 set interface 23 metric=5 store=active",
                "netsh interface ipv4 set interface 23 metric=5 store=persistent",
                "netsh interface ipv6 set interface 23 metric=5 store=active",
                "netsh interface ipv6 set interface 23 metric=5 store=persistent",
                "netsh interface ipv6 set interface 23 metric=35 store=active",
                "netsh interface ipv6 set interface 23 metric=35 store=persistent",
                "netsh interface ipv4 set interface 23 metric=15 store=active",
                "netsh interface ipv4 set interface 23 metric=15 store=persistent",
            ]
        );
    }

    // Protects distinct Windows IPv4 and IPv6 metric preimages during rollback after a later failure.
    // Detects restoring both families to adapter.ipv4_metric or restoring only store=persistent.
    // Needs a mocked Windows address failure; breadcrumb: InterfaceMetricRollback, rollback_interface_metric.
    #[cfg(windows)]
    #[test]
    fn windows_metric_later_failure_restores_distinct_family_preimages() {
        let (actions, commands, _) = run_windows_metric_transaction(15, 35, "add address");
        let metric = actions
            .iter()
            .find(|action| action.category == "InterfaceMetric")
            .unwrap();

        assert!(metric.applied && metric.error.is_none());
        assert!(check_applied_actions(&actions).is_err());
        assert_eq!(
            commands,
            [
                "netsh interface ipv4 set interface 23 metric=5 store=active",
                "netsh interface ipv4 set interface 23 metric=5 store=persistent",
                "netsh interface ipv6 set interface 23 metric=5 store=active",
                "netsh interface ipv6 set interface 23 metric=5 store=persistent",
                "netsh interface ipv6 set interface 23 metric=35 store=active",
                "netsh interface ipv6 set interface 23 metric=35 store=persistent",
                "netsh interface ipv4 set interface 23 metric=15 store=active",
                "netsh interface ipv4 set interface 23 metric=15 store=persistent",
            ]
        );

        // Idempotent family: IPv4 already at 5, only IPv6 should be touched.
        let (actions, commands, _) = run_windows_metric_transaction(5, 35, "fixture-never-matches");
        assert!(check_applied_actions(&actions).is_ok());
        assert_eq!(
            commands,
            [
                "netsh interface ipv6 set interface 23 metric=5 store=active",
                "netsh interface ipv6 set interface 23 metric=5 store=persistent",
            ]
        );
    }

    // Protects pre-existing /128 peer routes during apply and rollback.
    // Detects unconditional PeerIPv6ULARoute128 already_in_desired_state=false and rollback deleting
    // routes that were already installed before registration ran, while still rolling back newly added routes.
    // Needs example registry and RecordingRunner; breadcrumb: plan_and_apply_adapter_actions_with_rollback.
    #[test]
    fn preexisting_peer_ipv6_host_route_is_not_deleted_on_rollback() {
        let reg = example_registry_path();
        let nuc = resolve_peer_identity(Some("dtm-super-nuc"), Some("dtm-p1gen9"), Some(&reg)).unwrap();
        let gen9 = resolve_peer_identity(Some("dtm-p1gen9"), Some("dtm-super-nuc"), Some(&reg)).unwrap();
        assert!(
            gen9.all_ula_addresses.len() >= 2,
            "fixture peer must expose at least two ULAs to test both pre-existing and newly added routes"
        );
        let preexisting_ula = &gen9.all_ula_addresses[0];
        let missing_ula = &gen9.all_ula_addresses[1];
        let pair = compute_commutative_pairwise_ipv4(&nuc.computer_name, &gen9.computer_name).unwrap();

        let local_addrs: Vec<(&str, u8)> = nuc
            .all_link_local_addresses
            .iter()
            .map(|a| (a.as_str(), 64))
            .chain(nuc.all_ula_addresses.iter().map(|a| (a.as_str(), 128)))
            .collect();
        let adapter = hub_adapter(
            19,
            "02-00-00-0B-00-19",
            "{a0000000-0000-4000-8000-000000000b19}",
            &local_addrs,
            &[],
        );

        let runner = RecordingRunner::new(
            Some(&pair.local_ipv4_address),
            &[route_table_with_metric(
                19,
                5,
                None,
                std::slice::from_ref(preexisting_ula),
            )],
        );
        let (actions, rollback_log) = plan_and_apply_adapter_actions_with_rollback(
            &runner,
            &adapter,
            &nuc,
            Some("dtm-p1gen9"),
            true,
            false,
            62000,
            5,
            true,
            Some(&reg),
        );

        assert!(check_applied_actions(&actions).is_err());
        let route_actions: Vec<&PlannedAction> =
            actions.iter().filter(|a| a.category == "PeerIPv6ULARoute128").collect();
        let pre_action = route_actions
            .iter()
            .find(|a| a.target.starts_with(&format!("{preexisting_ula}/128")))
            .expect("pre-existing route action");
        assert!(
            pre_action.already_in_desired_state && !pre_action.applied,
            "pre-existing route must be marked already_in_desired_state without re-applying: {pre_action:?}"
        );
        let new_action = route_actions
            .iter()
            .find(|a| a.target.starts_with(&format!("{missing_ula}/128")))
            .expect("missing route action");
        assert!(
            !new_action.already_in_desired_state && new_action.applied,
            "missing route must be applied: {new_action:?}"
        );

        let commands = runner.invocations.into_inner().unwrap();
        let is_delete_for = |cmd: &str, ula: &str| {
            cmd.contains(&format!("{ula}/128")) && (cmd.contains("delete route") || cmd.contains("route del"))
        };
        assert!(
            !commands.iter().any(|cmd| is_delete_for(cmd, preexisting_ula)),
            "rollback must NEVER delete a pre-existing /128 peer route: {commands:?}"
        );
        assert!(
            commands.iter().any(|cmd| is_delete_for(cmd, missing_ula)),
            "rollback must delete the newly added /128 peer route: {commands:?}"
        );
        assert!(
            !rollback_log.iter().any(|entry| entry.contains(preexisting_ula)),
            "rollback log must not record removing the pre-existing route: {rollback_log:?}"
        );
        assert!(
            rollback_log.iter().any(|entry| entry.contains(missing_ula)),
            "rollback log must record removing the newly added route: {rollback_log:?}"
        );
    }

    // Protects exact-identity creation and rollback on pre-existing /128 peer routes with wrong metric or gateway.
    // Detects (1) skipping stale-metric or non-on-link routes, (2) Windows failing to restore a modified on-link
    // route's previous metric or failing to delete a newly added on-link `::` route alongside a pre-existing gateway
    // route, and (3) Linux failing to delete a newly created metric-5 route alongside a stale metric-256 route or
    // erroneously deleting a pre-existing metric-5 gateway route.
    // Needs example registry and RecordingRunner; breadcrumb: installed_ipv6_host_route_entries, Ipv6HostRouteRollback.
    #[test]
    fn preexisting_peer_ipv6_host_route_with_wrong_metric_or_gateway_is_restored_by_exact_identity_on_rollback() {
        let reg = example_registry_path();
        let nuc = resolve_peer_identity(Some("dtm-super-nuc"), Some("dtm-p1gen9"), Some(&reg)).unwrap();
        let gen9 = resolve_peer_identity(Some("dtm-p1gen9"), Some("dtm-super-nuc"), Some(&reg)).unwrap();
        let stale_ula = &gen9.all_ula_addresses[0];
        let missing_ula = &gen9.all_ula_addresses[1];
        let pair = compute_commutative_pairwise_ipv4(&nuc.computer_name, &gen9.computer_name).unwrap();

        let local_addrs: Vec<(&str, u8)> = nuc
            .all_link_local_addresses
            .iter()
            .map(|a| (a.as_str(), 64))
            .chain(nuc.all_ula_addresses.iter().map(|a| (a.as_str(), 128)))
            .collect();
        let adapter = hub_adapter(
            19,
            "02-00-00-0B-00-19",
            "{a0000000-0000-4000-8000-000000000b19}",
            &local_addrs,
            &[],
        );

        let is_delete_for = |cmd: &str, ula: &str| {
            cmd.contains(&format!("{ula}/128")) && (cmd.contains("delete route") || cmd.contains("route del"))
        };

        // Case 1: Pre-existing on-link route at stale metric 256.
        {
            let listing = route_table_with_metric(19, 256, None, std::slice::from_ref(stale_ula));
            let runner = RecordingRunner::new(Some(&pair.local_ipv4_address), &[listing]);
            let (actions, rollback_log) = plan_and_apply_adapter_actions_with_rollback(
                &runner,
                &adapter,
                &nuc,
                Some("dtm-p1gen9"),
                true,
                false,
                62000,
                5,
                true,
                Some(&reg),
            );
            assert!(check_applied_actions(&actions).is_err(), "stale metric");
            let stale_action = actions
                .iter()
                .find(|a| a.category == "PeerIPv6ULARoute128" && a.target.starts_with(&format!("{stale_ula}/128")))
                .expect("stale route action");
            assert!(!stale_action.already_in_desired_state && stale_action.applied);

            let commands = runner.invocations.into_inner().unwrap();
            assert!(
                commands.iter().any(|cmd| is_delete_for(cmd, missing_ula)),
                "stale metric: rollback must delete genuinely new route: {commands:?}"
            );
            #[cfg(target_os = "windows")]
            {
                assert!(
                    !commands.iter().any(|cmd| is_delete_for(cmd, stale_ula)),
                    "Windows rollback must NOT delete pre-existing on-link route: {commands:?}"
                );
                assert!(
                    commands.iter().any(|cmd| {
                        cmd.contains("set route")
                            && cmd.contains(&format!("{stale_ula}/128"))
                            && cmd.contains("metric=256")
                    }),
                    "Windows rollback must restore pre-existing on-link route metric=256: {commands:?}"
                );
                assert!(
                    rollback_log
                        .iter()
                        .any(|entry| entry.contains(stale_ula) && entry.contains("metric=256")),
                    "Windows rollback log must record metric=256 restoration: {rollback_log:?}"
                );
            }
            #[cfg(not(target_os = "windows"))]
            {
                assert!(
                    commands.iter().any(|cmd| {
                        cmd.contains("route del")
                            && cmd.contains(&format!("{stale_ula}/128"))
                            && cmd.contains("metric 5")
                    }),
                    "Linux rollback must delete ONLY the newly created metric-5 route: {commands:?}"
                );
                assert!(
                    !commands.iter().any(|cmd| cmd.contains("metric 256")),
                    "Linux rollback must leave the pre-existing metric-256 route intact: {commands:?}"
                );
                assert!(
                    rollback_log
                        .iter()
                        .any(|entry| entry.contains(stale_ula) && entry.contains("metric=5")),
                    "Linux rollback log must record deleting the created metric=5 route: {rollback_log:?}"
                );
            }
        }

        // Case 2: Pre-existing non-on-link gateway route via fe80::1 at metric 5.
        {
            let listing = route_table_with_metric(19, 5, Some("fe80::1"), std::slice::from_ref(stale_ula));
            let runner = RecordingRunner::new(Some(&pair.local_ipv4_address), &[listing]);
            let (actions, rollback_log) = plan_and_apply_adapter_actions_with_rollback(
                &runner,
                &adapter,
                &nuc,
                Some("dtm-p1gen9"),
                true,
                false,
                62000,
                5,
                true,
                Some(&reg),
            );
            assert!(check_applied_actions(&actions).is_err(), "non-on-link gateway");
            let stale_action = actions
                .iter()
                .find(|a| a.category == "PeerIPv6ULARoute128" && a.target.starts_with(&format!("{stale_ula}/128")))
                .expect("gateway route action");
            assert!(!stale_action.already_in_desired_state && stale_action.applied);

            let commands = runner.invocations.into_inner().unwrap();
            assert!(
                commands.iter().any(|cmd| is_delete_for(cmd, missing_ula)),
                "gateway: rollback must delete genuinely new route: {commands:?}"
            );
            #[cfg(target_os = "windows")]
            {
                assert!(
                    commands.iter().any(|cmd| {
                        cmd.contains("delete route")
                            && cmd.contains(&format!("{stale_ula}/128"))
                            && cmd.ends_with(" ::")
                    }),
                    "Windows rollback must delete ONLY the newly added on-link :: route alongside pre-existing gateway route: {commands:?}"
                );
                assert!(
                    rollback_log
                        .iter()
                        .any(|entry| entry.contains(stale_ula) && entry.contains("delete created")),
                    "Windows rollback log must record deleting created on-link route: {rollback_log:?}"
                );
            }
            #[cfg(not(target_os = "windows"))]
            {
                assert!(
                    !commands.iter().any(|cmd| is_delete_for(cmd, stale_ula)),
                    "Linux rollback must NOT delete a pre-existing route occupying target metric 5: {commands:?}"
                );
                assert!(
                    !rollback_log.iter().any(|entry| entry.contains(stale_ula)),
                    "Linux rollback log must not record deleting pre-existing metric-5 route: {rollback_log:?}"
                );
            }
        }
    }

    // Protects rollback safety when the IPv6 route table cannot be read (unknown != absent).
    // Detects Linux `ip -6 route replace` being treated as newly created when `show` failed,
    // which would cause rollback to delete an unknown pre-existing route.
    // Needs example registry and RecordingRunner; breadcrumb: ensure_ipv6_host_route.
    #[test]
    fn unreadable_route_table_prevents_rollback_from_deleting_unknown_linux_routes() {
        let reg = example_registry_path();
        let nuc = resolve_peer_identity(Some("dtm-super-nuc"), Some("dtm-p1gen9"), Some(&reg)).unwrap();
        let gen9 = resolve_peer_identity(Some("dtm-p1gen9"), Some("dtm-super-nuc"), Some(&reg)).unwrap();
        let pair = compute_commutative_pairwise_ipv4(&nuc.computer_name, &gen9.computer_name).unwrap();

        let local_addrs: Vec<(&str, u8)> = nuc
            .all_link_local_addresses
            .iter()
            .map(|a| (a.as_str(), 64))
            .chain(nuc.all_ula_addresses.iter().map(|a| (a.as_str(), 128)))
            .collect();
        let adapter = hub_adapter(
            19,
            "02-00-00-0B-00-19",
            "{a0000000-0000-4000-8000-000000000b19}",
            &local_addrs,
            &[],
        );

        let mut runner = RecordingRunner::new(Some(&pair.local_ipv4_address), &[]);
        runner.fail_show = true;
        let (actions, rollback_log) = plan_and_apply_adapter_actions_with_rollback(
            &runner,
            &adapter,
            &nuc,
            Some("dtm-p1gen9"),
            true,
            false,
            62000,
            5,
            true,
            Some(&reg),
        );
        assert!(check_applied_actions(&actions).is_err());
        let route_actions: Vec<&PlannedAction> =
            actions.iter().filter(|a| a.category == "PeerIPv6ULARoute128").collect();
        assert!(
            route_actions.iter().all(|a| !a.already_in_desired_state && a.applied),
            "routes must still be ensured when route table is unreadable: {route_actions:?}"
        );
        #[cfg(not(target_os = "windows"))]
        {
            let commands = runner.invocations.into_inner().unwrap();
            assert!(
                !commands.iter().any(|cmd| cmd.contains("route del")),
                "Linux rollback must never delete a route when installed table was unreadable: {commands:?}"
            );
            assert!(
                !rollback_log.iter().any(|entry| entry.contains("PeerIPv6ULARoute128")),
                "Linux rollback log must not delete unknown routes: {rollback_log:?}"
            );
        }
        #[cfg(target_os = "windows")]
        let _ = rollback_log;
    }

    // Protects portable Windows/Linux IPv6 host-route table parsing and Linux replace creation semantics.
    // Detects regressions in metric/on-link parsing on either platform and Linux marking a replace as
    // newly created when the prior route table was unreadable (route_known_absent=false).
    // Needs no OS state; breadcrumb: parse_windows_ipv6_host_routes, parse_linux_ipv6_host_routes, ensure_linux_ipv6_host_route.
    #[test]
    fn ipv6_host_route_parsers_and_linux_created_flag_enforce_metric_gateway_and_unknown_table() {
        let win_listing = "\
Publish  Type      Met  Prefix                    Idx  Gateway/Interface Name
-------  --------  ---  ------------------------  ---  ------------------------
No       Manual    5    fd00:db8:1::9/128          19  Ethernet 19
No       Manual    256  fd00:db8:1::10/128         19  ::
No       Manual    5    fd00:db8:1::11/128         19  fe80::1%19
No       Manual    5    fd00:db8:1::12/128         20  Ethernet 20
No       Manual    5    fd00:db8:1::/64            19  Ethernet 19";
        let win = parse_windows_ipv6_host_routes(win_listing, 19);
        assert_eq!(
            win.get(&"fd00:db8:1::9".parse().unwrap()).map(Vec::as_slice),
            Some(
                &[InstalledIpv6HostRoute {
                    metric: Some(5),
                    on_link: true
                }][..]
            )
        );
        assert_eq!(
            win.get(&"fd00:db8:1::10".parse().unwrap()).map(Vec::as_slice),
            Some(
                &[InstalledIpv6HostRoute {
                    metric: Some(256),
                    on_link: true
                }][..]
            )
        );
        assert_eq!(
            win.get(&"fd00:db8:1::11".parse().unwrap()).map(Vec::as_slice),
            Some(
                &[InstalledIpv6HostRoute {
                    metric: Some(5),
                    on_link: false
                }][..]
            )
        );
        assert!(!win.contains_key(&"fd00:db8:1::12".parse().unwrap()));
        assert!(!win.contains_key(&"fd00:db8:1::".parse().unwrap()));

        let linux_listing = "\
fd00:db8:1::9 metric 5 pref medium
fd00:db8:1::10 proto static metric 100 pref medium
fd00:db8:1::11 via fe80::1 metric 5 pref medium
fe80::/64 proto kernel metric 256 pref medium";
        let linux = parse_linux_ipv6_host_routes(linux_listing);
        assert_eq!(
            linux.get(&"fd00:db8:1::9".parse().unwrap()).map(Vec::as_slice),
            Some(
                &[InstalledIpv6HostRoute {
                    metric: Some(5),
                    on_link: true
                }][..]
            )
        );
        assert_eq!(
            linux.get(&"fd00:db8:1::10".parse().unwrap()).map(Vec::as_slice),
            Some(
                &[InstalledIpv6HostRoute {
                    metric: Some(100),
                    on_link: true
                }][..]
            )
        );
        assert_eq!(
            linux.get(&"fd00:db8:1::11".parse().unwrap()).map(Vec::as_slice),
            Some(
                &[InstalledIpv6HostRoute {
                    metric: Some(5),
                    on_link: false
                }][..]
            )
        );
        assert!(!linux.contains_key(&"fe80::".parse().unwrap()));

        let runner = RecordingRunner::new(None, &[]);
        let (ok_unknown, created_unknown, _) = ensure_linux_ipv6_host_route(&runner, "eth0", "fd00:db8:1::9", 5, false);
        assert!(ok_unknown && !created_unknown);
        let (ok_absent, created_absent, _) = ensure_linux_ipv6_host_route(&runner, "eth0", "fd00:db8:1::10", 5, true);
        assert!(ok_absent && created_absent);

        // Linux metric-slot classification: stale metric-100 route leaves metric-5 slot absent (created=true),
        // while existing metric-5 route (on-link or via gateway) occupies metric-5 slot (created=false), and
        // unreadable table (None) is never treated as absent.
        let p9 = "fd00:db8:1::9".parse().unwrap();
        let p10 = "fd00:db8:1::10".parse().unwrap();
        let p11 = "fd00:db8:1::11".parse().unwrap();
        let p99 = "fd00:db8:1::99".parse().unwrap();
        assert!(!linux_metric_slot_known_absent(None, Some(p99), 5));
        assert!(linux_metric_slot_known_absent(Some(&linux), Some(p99), 5));
        assert!(linux_metric_slot_known_absent(Some(&linux), Some(p10), 5));
        assert!(!linux_metric_slot_known_absent(Some(&linux), Some(p9), 5));
        assert!(!linux_metric_slot_known_absent(Some(&linux), Some(p11), 5));

        let (del_ok, _) = remove_linux_created_ipv6_host_route(&runner, "eth0", "fd00:db8:1::10/128", 5);
        assert!(del_ok);
        let cmds = runner.invocations.into_inner().unwrap();
        assert!(
            cmds.iter()
                .any(|c| c == "ip -6 route del fd00:db8:1::10/128 dev eth0 metric 5"),
            "Linux rollback helper must target exact metric: {cmds:?}"
        );
    }

    // Protects Linux rollback custody when a pre-existing /128 route for the peer prefix has no parseable
    // metric (iproute2 omitted it or the token did not parse). Detects `linux_metric_slot_known_absent`
    // failing open: it would report the target metric slot as free, mark the route as created by this
    // invocation, and let rollback delete a pre-existing route. Fail closed: an unknown metric may occupy
    // the slot. Positive control: a known different metric still reports the slot absent. Needs no OS state.
    // Breadcrumb: linux_metric_slot_known_absent, parse_linux_ipv6_host_routes, ensure_linux_ipv6_host_route.
    #[test]
    fn linux_metric_slot_unknown_metric_route_is_never_known_absent() {
        let listing = "\
fd00:db8:1::24 via fe80::1 pref medium
fd00:db8:1::25 metric 100 pref medium
fd00:db8:1::26 metric 100 pref medium
fd00:db8:1::26 via fe80::1 pref medium";
        let routes = parse_linux_ipv6_host_routes(listing);
        let omitted: std::net::Ipv6Addr = "fd00:db8:1::24".parse().unwrap();
        let other_metric: std::net::Ipv6Addr = "fd00:db8:1::25".parse().unwrap();
        let mixed: std::net::Ipv6Addr = "fd00:db8:1::26".parse().unwrap();
        assert_eq!(routes[&omitted][0].metric, None, "fixture must model an omitted metric");

        assert!(
            !linux_metric_slot_known_absent(Some(&routes), Some(omitted), 5),
            "omitted-metric route may occupy the target slot; must not be treated as absent"
        );
        assert!(
            !linux_metric_slot_known_absent(Some(&routes), Some(mixed), 5),
            "one unknown-metric entry among known ones still leaves the slot unknown"
        );
        assert!(
            linux_metric_slot_known_absent(Some(&routes), Some(other_metric), 5),
            "positive control: a route with a known different metric leaves the slot absent"
        );
    }

    // Protects multi-route /128 evaluation on Windows and Linux when multiple entries share one prefix.
    // Detects last-line-wins overwrites where (1) Linux ascending-metric listings (5 then 256) falsely
    // appear stale after ip -6 route replace, or (2) a lower-metric or equal-metric competing gateway
    // route is masked by a trailing on-link entry and fails open as already_in_desired_state=true.
    // Needs no OS state; breadcrumb: parse_windows_ipv6_host_routes, parse_linux_ipv6_host_routes, ipv6_host_routes_in_desired_state.
    #[test]
    fn multi_route_ipv6_host_entries_prevent_overwrite_and_detect_competing_routes() {
        let linux_multi = "\
fd00:db8:1::20 metric 5 pref medium
fd00:db8:1::20 metric 256 pref medium
fd00:db8:1::21 via fe80::1 metric 1 pref medium
fd00:db8:1::21 metric 5 pref medium
fd00:db8:1::22 via fe80::1 metric 5 pref medium
fd00:db8:1::22 metric 5 pref medium
fd00:db8:1::23 metric 1 pref medium
fd00:db8:1::23 metric 5 pref medium
fd00:db8:1::24 via fe80::1 pref medium
fd00:db8:1::24 metric 5 pref medium";
        let linux = parse_linux_ipv6_host_routes(linux_multi);
        let p20 = "fd00:db8:1::20".parse().unwrap();
        let p21 = "fd00:db8:1::21".parse().unwrap();
        let p22 = "fd00:db8:1::22".parse().unwrap();
        let p23 = "fd00:db8:1::23".parse().unwrap();
        let p24 = "fd00:db8:1::24".parse().unwrap();

        assert_eq!(linux[&p20].len(), 2);
        assert!(
            ipv6_host_routes_in_desired_state(&linux[&p20], 5),
            "desired metric-5 on-link route ahead of stale metric-256 route must converge"
        );
        assert!(
            !ipv6_host_routes_in_desired_state(&linux[&p21], 5),
            "lower-metric competing gateway route must not be shadowed by trailing desired route"
        );
        assert!(
            !ipv6_host_routes_in_desired_state(&linux[&p22], 5),
            "equal-metric competing gateway route must not fail open"
        );
        assert!(
            !ipv6_host_routes_in_desired_state(&linux[&p23], 5),
            "lower-metric on-link route at wrong metric must not fail open"
        );
        assert!(
            !ipv6_host_routes_in_desired_state(&linux[&p24], 5),
            "competing route with unknown metric must fail safe"
        );

        let win_multi = "\
Publish  Type      Met  Prefix                    Idx  Gateway/Interface Name
-------  --------  ---  ------------------------  ---  ------------------------
No       Manual    1    fd00:db8:1::30/128         19  fe80::1%19
No       Manual    5    fd00:db8:1::30/128         19  Ethernet 19
No       Manual    5    fd00:db8:1::31/128         19  Ethernet 19
No       Manual    5    fd00:db8:1::31/128         19  fe80::1%19
No       Manual    5    fd00:db8:1::32/128         19  Ethernet 19
No       Manual    256  fd00:db8:1::32/128         19  ::";
        let win = parse_windows_ipv6_host_routes(win_multi, 19);
        let w30 = "fd00:db8:1::30".parse().unwrap();
        let w31 = "fd00:db8:1::31".parse().unwrap();
        let w32 = "fd00:db8:1::32".parse().unwrap();

        assert_eq!(win[&w30].len(), 2);
        assert!(!ipv6_host_routes_in_desired_state(&win[&w30], 5));
        assert!(!ipv6_host_routes_in_desired_state(&win[&w31], 5));
        assert!(ipv6_host_routes_in_desired_state(&win[&w32], 5));
    }

    // Protects IPv4 prefix-length to dotted-decimal netmask conversion for Windows netsh.
    // Detects hardcoded /30 vs /24 fallback that silently misconfigured /16, /28, /32 masks.
    // Needs no external state; breadcrumb: prefix_len_to_netmask, apply_ipv4_address_on_interface.
    #[test]
    fn prefix_len_to_netmask_maps_ipv4_prefix_lengths() {
        for (prefix_len, expected) in [
            (0, "0.0.0.0"),
            (8, "255.0.0.0"),
            (16, "255.255.0.0"),
            (24, "255.255.255.0"),
            (28, "255.255.255.240"),
            (30, "255.255.255.252"),
            (31, "255.255.255.254"),
            (32, "255.255.255.255"),
            (33, "255.255.255.255"),
        ] {
            assert_eq!(prefix_len_to_netmask(prefix_len), expected, "prefix_len={prefix_len}");
        }

        #[cfg(windows)]
        {
            let runner = RecordingRunner::new(None, &[]);
            let (ok, _) = apply_ipv4_address_on_interface(&runner, 23, "Ethernet 23", "192.0.2.10", 28);
            assert!(ok);
            let commands = runner.invocations.into_inner().unwrap();
            assert_eq!(
                commands,
                ["netsh interface ipv4 add address name=23 addr=192.0.2.10 mask=255.255.255.240"]
            );
        }
    }

    // Protects Windows route-apply diagnostics when add-route falls back to set-route and both fail.
    // Detects discarding the original add-route error message. Needs a mocked Windows runner;
    // breadcrumb: ensure_ipv6_host_route.
    #[cfg(windows)]
    #[test]
    fn windows_ipv6_host_route_failure_preserves_add_and_set_errors() {
        struct AddAndSetFailingRunner;
        impl CommandRunner for AddAndSetFailingRunner {
            fn run(&self, _program: &str, args: &[&str]) -> (bool, String) {
                if args.contains(&"add") {
                    (false, "add-route-denied".to_string())
                } else if args.contains(&"set") {
                    (false, "set-route-not-found".to_string())
                } else {
                    (false, "show-route-unavailable".to_string())
                }
            }
        }

        let reg = example_registry_path();
        let nuc = resolve_peer_identity(Some("dtm-super-nuc"), Some("dtm-p1gen9"), Some(&reg)).unwrap();
        let local_addrs: Vec<(&str, u8)> = nuc
            .all_link_local_addresses
            .iter()
            .map(|a| (a.as_str(), 64))
            .chain(nuc.all_ula_addresses.iter().map(|a| (a.as_str(), 128)))
            .collect();
        let adapter = hub_adapter(
            19,
            "02-00-00-0B-00-19",
            "{a0000000-0000-4000-8000-000000000b19}",
            &local_addrs,
            &[],
        );

        let (actions, _) = plan_and_apply_adapter_actions_with_rollback(
            &AddAndSetFailingRunner,
            &adapter,
            &nuc,
            Some("dtm-p1gen9"),
            true,
            false,
            62000,
            5,
            false,
            Some(&reg),
        );
        let route_act = actions
            .iter()
            .find(|a| a.category == "PeerIPv6ULARoute128")
            .expect("route action");
        assert!(!route_act.applied);
        let err = route_act.error.as_deref().expect("route error");
        assert!(
            err.contains("add-route-denied") && err.contains("set-route-not-found"),
            "expected both add and set route errors to be preserved, got: {err}"
        );
    }

    // Protects ownership across first install and recabling. Detects enumeration-dependent
    // selection, split addresses, down-port theft and partially installed out-of-scope ULAs.
    // Needs the example registry and mock ports only. Breadcrumb: windows_ula_owner.
    #[test]
    fn windows_multilink_ownership_is_stable_and_never_moves_existing_addresses() {
        let local = resolve_peer_identity(Some("dtm-super-nuc"), None, Some(&example_registry_path())).unwrap();
        let first = hub_adapter(4, "02-00-00-00-00-04", "first", &[], &[]);
        let mut second = hub_adapter(21, "02-00-00-00-00-21", "second", &[], &[]);
        let select = |links: &[ThunderboltAdapterState]| {
            windows_ula_owner(links, &links.iter().collect::<Vec<_>>(), &local, false)
        };
        assert_eq!(select(&[second.clone(), first.clone()]).unwrap(), 4);
        assert_eq!(select(&[first.clone(), second.clone()]).unwrap(), 4);
        assert!(windows_ula_owner(&[first.clone(), second.clone()], &[&second], &local, true).is_err());
        assert!(local.all_ula_addresses.len() >= 2);
        let address = |index: usize| {
            hub_adapter(
                21,
                "02-00-00-00-00-21",
                "second",
                &[(&local.all_ula_addresses[index], 128)],
                &[],
            )
            .addresses
            .remove(0)
        };
        second.addresses.push(address(0));
        assert_eq!(select(&[first.clone(), second.clone()]).unwrap(), 21);
        assert!(windows_ula_owner(&[first.clone(), second.clone()], &[&first], &local, true).is_err());
        let mut split = first.clone();
        split.addresses.push(address(1));
        assert!(select(&[split, second.clone()]).is_err());
        second.operational_status = "Down".into();
        assert!(select(&[first, second]).is_err());
    }

    // Protects scoped link-local service during an unplug. Detects refusing the new
    // link or transferring ULAs from the offline owner. Needs two mock ports and
    // the registry fixture. Breadcrumb: windows_ula_owner and plan_adapter_registration.
    #[test]
    fn windows_multilink_offline_owner_still_allows_secondary_link_local_repair() {
        let local = resolve_peer_identity(Some("dtm-super-nuc"), None, Some(&example_registry_path())).unwrap();
        let new = hub_adapter(4, "02-00-00-00-00-04", "new", &[], &[]);
        let mut old = hub_adapter(
            21,
            "02-00-00-00-00-21",
            "old",
            &local
                .all_ula_addresses
                .iter()
                .map(|ip| (ip.as_str(), 128))
                .collect::<Vec<_>>(),
            &[],
        );
        old.operational_status = "Down".into();
        let links = [new.clone(), old];
        assert!(windows_ula_owner(&links, &[&new], &local, false).is_err());
        assert_eq!(windows_ula_owner(&links, &[&new], &local, true).unwrap(), 21);
    }

    // Protects scoped Windows repairs from duplicating the active port's host addresses.
    // Detects ULA writes/routes or a rollback of a successful secondary LLA. Needs a mock
    // runner rejecting ULA writes, the sample registry and two ports. See configure.rs registration.
    #[cfg(windows)]
    #[test]
    fn windows_multilink_secondary_keeps_scoped_addresses_without_ula_mutations() {
        let registry = example_registry_path();
        let local = resolve_peer_identity(Some("dtm-super-nuc"), None, Some(&registry)).unwrap();
        let secondary = hub_adapter(4, "02-00-00-00-00-04", "secondary", &[], &[]);
        let owner = hub_adapter(
            21,
            "02-00-00-00-00-21",
            "owner",
            &local
                .all_ula_addresses
                .iter()
                .map(|ip| (ip.as_str(), 128))
                .collect::<Vec<_>>(),
            &[],
        );
        let runner = MockFailingCommandRunner {
            fail_category_substring: local.all_ula_addresses[0].clone(),
            invocations: Mutex::new(Vec::new()),
        };
        assert!(!owner.addresses.is_empty());
        let selected = windows_ula_owner(&[secondary.clone(), owner], &[&secondary], &local, true).unwrap();
        let (actions, rollback) = plan_adapter_registration(
            &runner,
            &secondary,
            &local,
            Some("dtm-p1gen7"),
            true,
            false,
            62000,
            5,
            false,
            Some(&registry),
            Some(selected),
        );
        assert!(rollback.is_empty(), "{rollback:?}");
        assert!(actions.iter().all(|a| a.error.is_none()), "{actions:?}");
        assert_eq!(
            actions
                .iter()
                .filter(|a| a.category == "LocalIPv6LinkLocal" && a.applied)
                .count(),
            local.all_link_local_addresses.len()
        );
        assert!(!actions
            .iter()
            .any(|a| matches!(a.category.as_str(), "LocalIPv6ULA" | "PeerIPv6ULARoute128")));
        assert!(runner
            .invocations
            .lock()
            .unwrap()
            .iter()
            .all(|cmd| !cmd.contains(" route ") && !cmd.contains(" delete ")));
    }

    // Protects: route-repair registration admission boundary against synthesized EUI-64 fallback.
    // Detects: admitting NeighborEui64LLA probes into peer_by_if even when verified_handshake=true,
    // ambiguous Windows bindings or off-link ULA leads. Needs synthetic discovery records.
    // Breadcrumb: collect_verified_registration_peers and discover_repair_peers.
    #[test]
    fn collect_verified_registration_peers_excludes_eui64_fallback() {
        let make_peer = |if_index: u32, peer: &str, source: &str| crate::handshake::DiscoveredThunderboltPeer {
            local_computer: "example-a".to_string(),
            peer_name: Some(peer.to_string()),
            is_known_fleet_peer: true,
            interface_index: if_index,
            interface_alias: format!("Ethernet {if_index}"),
            interface_description: "USB4(TM) P2P Network Adapter".to_string(),
            link_speed_gbps: 20.0,
            candidate_address: format!("fe80::1%{if_index}"),
            address_family: "IPv6".to_string(),
            scope_type: "IPv6LinkLocal".to_string(),
            discovery_source: source.to_string(),
            neighbor_state: "Reachable".to_string(),
            link_layer_address: None,
            ssh_open: true,
            ssh_banner: None,
            win_rm_open: true,
            ntlm_computer_name: Some(peer.to_ascii_uppercase()),
            ntlm_dns_name: Some(peer.to_string()),
            verified_handshake: true,
            handshake_method: "NTLM-TargetInfo-AVPair".to_string(),
            probe_latency_us: 1000,
            ssh_probe_latency_us: None,
            winrm_probe_latency_us: None,
            preferred_transport_address: format!("fe80::1%{if_index}"),
            expected_peer_ula: None,
            expected_peer_link_local: None,
            pairwise_ipv4: None,
        };

        let bindings = collect_verified_registration_peers(
            &[
                make_peer(11, "example-eui64", "NeighborEui64LLA"),
                make_peer(12, "example-ndp", "NeighborTable"),
                make_peer(12, "EXAMPLE-NDP", "FleetDeterministicLLA"),
                make_peer(13, "example-reg", "FleetDeterministicLLA"),
            ],
            true,
        )
        .unwrap();
        #[cfg(windows)]
        assert!(collect_verified_registration_peers(
            &[
                make_peer(12, "example-ndp", "NeighborTable"),
                make_peer(13, "EXAMPLE-NDP", "FleetDeterministicLLA"),
            ],
            true
        )
        .is_err());
        #[cfg(windows)]
        assert!(collect_verified_registration_peers(
            &[
                make_peer(12, "example-ndp", "NeighborTable"),
                make_peer(12, "example-reg", "FleetDeterministicLLA"),
            ],
            true
        )
        .is_err());

        assert!(
            !bindings.contains_key(&11),
            "synthesized NeighborEui64LLA must never feed registration/route-repair bindings"
        );
        assert_eq!(bindings.get(&12).map(String::as_str), Some("example-ndp"));
        assert_eq!(bindings.get(&13).map(String::as_str), Some("example-reg"));
        #[cfg(windows)]
        {
            let mut routed = make_peer(13, "example-ndp", "FleetDeterministicULA");
            routed.candidate_address = "2001:db8::4".into();
            let mut wrong_zone = make_peer(13, "example-ndp", "NeighborTable");
            wrong_zone.candidate_address = "fe80::1%12".into();
            let scoped = collect_verified_registration_peers(
                &[make_peer(12, "example-ndp", "NeighborTable"), routed, wrong_zone],
                true,
            )
            .unwrap();
            assert_eq!(scoped.len(), 1);
            assert_eq!(scoped[&12], "example-ndp");
        }
    }
}
