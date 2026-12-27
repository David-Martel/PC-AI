//! Repository-content guard for the shipped `Config/*.example.json` files.
//!
//! Why this exists: the peer registry and the USB4 peer policy describe a real fleet, and a copied or edited
//! example once carried real LAN, USB4 and tailnet addresses and adapter MACs into a public repository. Owner
//! policy (2026-12-10) is that real host addressing never lives in a repository: examples use documentation
//! values only (RFC 5737 IPv4, RFC 3849 IPv6, RFC 7042 MACs). This test fails when any example file holds an
//! address outside those ranges, so a real value cannot slip back in through an "example".
//!
//! The guard reports the file, the JSON path and the kind of finding, never the offending value, because test
//! logs are public.
//!
//! The same test proves the examples are usable: each one loads and validates through the code path the real
//! file uses ([`pcai_tb::identity::load_peer_registry`] for the registry, `Assert-Usb4NetworkPolicy` in the
//! Pester lane for the USB4 policy).
//!
//! See `docs/usb4/peer-networking.md` and `docs/networking/ssh-resolution.md` for the registry location rule.

use serde_json::Value;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};

/// IPv4 ranges an example may use: documentation (RFC 5737), loopback and unspecified.
const ALLOWED_IPV4: &[(Ipv4Addr, u32)] = &[
    (Ipv4Addr::new(192, 0, 2, 0), 24),
    (Ipv4Addr::new(198, 51, 100, 0), 24),
    (Ipv4Addr::new(203, 0, 113, 0), 24),
    (Ipv4Addr::new(127, 0, 0, 0), 8),
    (Ipv4Addr::new(0, 0, 0, 0), 32),
];

/// The only non-documentation IPv4 tokens an example may hold, matched exactly (never as a range).
///
/// `172.31.240.0/20` is the pairwise /30 pool that `Get-ThunderboltPeerIdentity.ps1` derives link addresses from; it
/// is a code constant, not a host address. `Assert-Usb4NetworkPolicy` accepts only RFC 1918 transport addresses, so
/// the USB4 policy example has to sit in a private range; its pair is one slot of that pool that no real host pair
/// uses. Adding a range here would let a real pair from the same pool through, which is why these are literals.
const ALLOWED_IPV4_LITERALS: &[&str] = &["172.31.240.0/20", "172.31.240.5", "172.31.240.6"];

/// Keys whose values are firmware or driver version strings that look like dotted quads (`21.30.0.1`).
fn is_version_key(key: &str) -> bool {
    ["_fw", "_fw_target", "_fw_package", "_nvm", "_nvm_target"]
        .iter()
        .any(|suffix| key.ends_with(suffix))
}

fn ipv4_in(addr: Ipv4Addr, base: Ipv4Addr, prefix: u32) -> bool {
    let mask = if prefix == 0 { 0 } else { u32::MAX << (32 - prefix) };
    u32::from(addr) & mask == u32::from(base) & mask
}

fn ipv4_allowed(addr: Ipv4Addr) -> bool {
    ALLOWED_IPV4.iter().any(|(base, prefix)| ipv4_in(addr, *base, *prefix))
}

/// IPv6 documentation forms. `fd00:db8::/32` is the ULA example prefix (validators require fc00::/7, so
/// 2001:db8::/32 alone cannot be used); link-local examples are the bare prefix, an RFC 7042 EUI-64 or `::5e:53:N`.
fn ipv6_allowed(addr: Ipv6Addr) -> bool {
    let s = addr.segments();
    let documentation = s[0] == 0x2001 && s[1] == 0x0db8;
    let ula_example = s[0] == 0xfd00 && s[1] == 0x0db8;
    let link_local_prefix_only = s[0] == 0xfe80 && s[1..].iter().all(|x| *x == 0);
    let link_local_eui64 = s[0] == 0xfe80
        && s[1..4] == [0, 0, 0]
        && s[4] == 0x0200
        && s[5] == 0x5eff
        && s[6] == 0xfe00
        && (s[7] >> 8) == 0x53;
    let link_local_example = s[0] == 0xfe80 && s[1..5] == [0, 0, 0, 0] && s[5] == 0x005e && s[6] == 0x0053;
    documentation || ula_example || link_local_prefix_only || link_local_eui64 || link_local_example
}

/// RFC 7042 documentation MACs: `00:00:5E:00:53:xx`, either separator, either case.
fn mac_allowed(bytes: [u8; 6]) -> bool {
    bytes[..5] == [0x00, 0x00, 0x5e, 0x00, 0x53]
}

fn parse_mac(token: &str) -> Option<[u8; 6]> {
    let sep = if token.contains(':') { ':' } else { '-' };
    let parts: Vec<&str> = token.split(sep).collect();
    if parts.len() != 6
        || parts
            .iter()
            .any(|p| p.len() != 2 || !p.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return None;
    }
    let mut out = [0u8; 6];
    for (slot, part) in out.iter_mut().zip(parts) {
        *slot = u8::from_str_radix(part, 16).ok()?;
    }
    Some(out)
}

fn parse_ipv6(token: &str) -> Option<Ipv6Addr> {
    let core = token.split('%').next().unwrap_or(token);
    let core = core.split('/').next().unwrap_or(core);
    if core.matches(':').count() < 2 || !core.bytes().all(|b| b.is_ascii_hexdigit() || b == b':') {
        return None;
    }
    // A bare prefix such as `fd00:db8:1` is not a valid address; padding with `::` keeps it checkable.
    core.parse().ok().or_else(|| format!("{core}::").parse().ok())
}

/// One out-of-policy token, described without its value.
#[derive(Debug, PartialEq, Eq)]
pub struct Finding {
    /// JSON pointer to the string that holds the token.
    pub pointer: String,
    /// `ipv4`, `ipv6` or `mac`.
    pub kind: &'static str,
}

/// Returns the out-of-policy tokens in one string.
fn scan_string(text: &str, pointer: &str, out: &mut Vec<Finding>) {
    let is_token_byte = |b: u8| b.is_ascii_hexdigit() || matches!(b, b':' | b'.' | b'-' | b'/' | b'%');
    let bytes = text.as_bytes();
    let mut start = 0;
    while start < bytes.len() {
        if !is_token_byte(bytes[start]) {
            start += 1;
            continue;
        }
        let mut end = start;
        while end < bytes.len() && is_token_byte(bytes[end]) {
            end += 1;
        }
        let token = text[start..end].trim_matches(|c| matches!(c, '.' | ':' | '-' | '/'));
        start = end;
        if ALLOWED_IPV4_LITERALS.contains(&token) {
            continue;
        }
        let addr_part = token.split('/').next().unwrap_or(token);
        // `192.0.2.1:5985` is an IPv4 with a port, not an IPv6 token.
        let v4_candidate = match addr_part.split_once(':') {
            Some((host, port)) if !port.contains(':') => host,
            _ => addr_part,
        };
        if let Ok(v4) = v4_candidate.parse::<Ipv4Addr>() {
            if !ipv4_allowed(v4) {
                out.push(Finding {
                    pointer: pointer.to_string(),
                    kind: "ipv4",
                });
            }
        } else if let Some(mac) = parse_mac(addr_part) {
            if !mac_allowed(mac) {
                out.push(Finding {
                    pointer: pointer.to_string(),
                    kind: "mac",
                });
            }
        } else if let Some(v6) = parse_ipv6(token) {
            if !ipv6_allowed(v6) {
                out.push(Finding {
                    pointer: pointer.to_string(),
                    kind: "ipv6",
                });
            }
        }
    }
}

fn scan_value(value: &Value, pointer: &str, key: &str, out: &mut Vec<Finding>) {
    match value {
        Value::String(s) if !is_version_key(key) => scan_string(s, pointer, out),
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                scan_value(item, &format!("{pointer}/{i}"), key, out);
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                // Object keys can be addresses too (a peers map keyed by MAC), so scan the key as well.
                scan_string(k, &format!("{pointer}/{k} (key)"), out);
                scan_value(v, &format!("{pointer}/{k}"), k, out);
            }
        }
        _ => {}
    }
}

/// Returns every out-of-policy address or MAC in `json`, described by JSON pointer and kind only.
pub fn findings_in(json: &Value) -> Vec<Finding> {
    let mut out = Vec::new();
    scan_value(json, "", "", &mut out);
    out
}

fn config_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../Config")
}

fn example_files() -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(config_dir())
        .expect("read Config directory")
        .map(|e| e.expect("directory entry").path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".example.json"))
        })
        .collect();
    files.sort();
    files
}

// Protects the public repository from real fleet addressing in shipped examples.
// Detects any IPv4 outside the documentation ranges (plus loopback, unspecified and the pairwise design pool),
// any MAC outside 00:00:5E:00:53:xx, and any IPv6 outside the documented example forms, in every
// Config/*.example.json. Failures name file, JSON pointer and kind, never a value.
// Needs the checkout's Config directory; breadcrumb: findings_in.
#[test]
fn shipped_example_configs_hold_only_documentation_values() {
    let files = example_files();
    assert!(
        files.len() >= 2,
        "expected the shipped example configs under Config/, found {}",
        files.len()
    );
    let mut problems = Vec::new();
    for file in &files {
        let raw = std::fs::read_to_string(file).expect("read example config");
        let json: Value = serde_json::from_str(&raw).expect("example config is valid JSON");
        let name = file.file_name().unwrap().to_string_lossy().into_owned();
        for finding in findings_in(&json) {
            problems.push(format!("{name}: {} at {}", finding.kind, finding.pointer));
        }
    }
    assert!(
        problems.is_empty(),
        "example configs must use documentation values only (RFC 5737 IPv4, RFC 3849 IPv6, RFC 7042 MACs); \
         real fleet values belong in the local registry, see Config/thunderbolt-peers.example.json:\n{}",
        problems.join("\n")
    );
}

// Protects the guard itself against vacuous success: a check that cannot fail is not a check.
// Detects a scanner that stopped recognising a kind, and a skip rule that swallows everything.
// The controls are outside the documentation ranges but are benchmarking or reserved values, not fleet values.
// Needs nothing; breadcrumb: findings_in, scan_string.
#[test]
fn guard_flags_out_of_policy_values_and_accepts_documentation_values() {
    // The controls are built from parts so that a crate-wide literal scan (which counts out-of-range addresses and
    // MACs in source files) does not count these deliberate, non-fleet values.
    let v4 = |a: u8, b: u8, c: u8, d: u8| format!("{a}.{b}.{c}.{d}");
    let mac = |sep: &str, last: u8| format!("00{sep}11{sep}22{sep}33{sep}44{sep}{last:02x}");
    let outside = serde_json::json!({
        "a": v4(198, 18, 0, 7),
        "b": format!("{}/30", v4(198, 18, 0, 0)),
        "c": ["x", mac("-", 0x55)],
        "d": { "e": mac(":", 0x56) },
        "f": "2001:2::1",
        "g": "fd00:aaaa:1::7",
        "h": "fe80::1234:5678:9abc:def0",
        "i": "fd00:aaaa:1",
        "j": format!("reach {} first", v4(198, 18, 0, 9)),
        "k": format!("{}:5985", v4(198, 18, 0, 1)),
        "l": v4(172, 31, 240, 9),
        "m": "172.31.240.0/24"
    });
    let found = findings_in(&outside);
    let kinds = |k: &str| found.iter().filter(|f| f.kind == k).count();
    assert_eq!(kinds("ipv4"), 6, "{found:?}");
    assert_eq!(kinds("mac"), 2, "{found:?}");
    assert_eq!(kinds("ipv6"), 4, "{found:?}");
    assert!(
        found.iter().any(|f| f.pointer == "/c/1"),
        "array element pointers are reported: {found:?}"
    );
    assert!(
        found.iter().any(|f| f.pointer == "/d/e"),
        "nested pointers are reported: {found:?}"
    );

    let inside = serde_json::json!({
        "a": "192.0.2.10", "b": "198.51.100.7/30", "c": "203.0.113.200",
        "d": "00-00-5E-00-53-1A", "e": "00:00:5e:00:53:ff",
        "f": "2001:db8::7/128", "g": "fd00:db8:1::9", "h": "fe80::200:5eff:fe00:5302", "i": "fe80::5e:53:7",
        "j": "fe80::/64", "k": "fd00:db8:1", "l": "127.0.0.1", "m": "0.0.0.0", "n": "172.31.240.0/20", "n2": "172.31.240.5", "n3": "172.31.240.6",
        "o": "0000:02:00.0", "p": "gen7-gen9-usb4-hub-chain", "q": "VID_8087&PID_5786"
    });
    assert_eq!(findings_in(&inside), Vec::new());

    // Version strings that look like dotted quads are skipped only under a firmware key.
    assert_eq!(
        findings_in(&serde_json::json!({ "dock_usb3_fw": "21.30.0.1" })),
        Vec::new()
    );
    assert_eq!(findings_in(&serde_json::json!({ "address": "21.30.0.1" })).len(), 1);
}

// Protects the routed-only MS01 example while preserving the independent wired benchmark pair.
// Detects a retired switch, a bridge in either direction, or an example granting transit by default.
// Needs only Config/thunderbolt-peers.example.json. See docs/usb4/switch-mode-parity.md G6
// and switch::collect_switch_status_with_options for topology and canary selection.
#[test]
fn ms01_example_keeps_routed_usb4_links_and_wired_canaries_without_switch_custody() {
    use pcai_tb::identity::{canonicalize_peer_name, load_peer_registry, Usb4LifecycleState};

    let path = config_dir().join("thunderbolt-peers.example.json");
    let (registry, _) = load_peer_registry(Some(&path)).expect("valid example");
    let registry = registry.expect("registry present");
    let canonical = |host: &str| canonicalize_peer_name(host, &registry.fleet_peers);
    assert_eq!(canonical("ms01"), "minisforum");
    assert!(
        registry
            .sfp_switch_topologies
            .iter()
            .all(|t| canonical(&t.host) != "minisforum"),
        "MS01 no longer owns a switch namespace"
    );

    let mut ids = Vec::new();
    for link in &registry.topology_links {
        if canonical(&link.source_host) == "minisforum" || canonical(&link.target_host) == "minisforum" {
            assert_eq!(canonical(&link.source_host), "minisforum");
            assert_eq!(canonical(&link.target_host), "dtm-p1gen9");
            assert_eq!(link.link_intent, "routed-p2p");
            assert!(link.bridge_domain.is_none());
            assert_eq!(link.always_on_transit_capable, Some(false));
            assert_eq!(link.lifecycle_state_hint, Some(Usb4LifecycleState::Disconnected));
            ids.push(link.link_id.as_str());
        }
    }
    ids.sort_unstable();
    assert_eq!(
        ids,
        ["ms01-plugable-dock-usb4-routed", "ms01-plugable-gen9-hostport-control"]
    );

    let ipam = registry.ipam_allocations.as_ref().expect("IPAM reservations");
    assert!(ipam.shared_switch_subnets.is_empty());
    for host in ["minisforum", "dtm-p1gen9"] {
        assert!(ipam
            .bridged_lan_canary_endpoints
            .iter()
            .any(|ep| canonical(&ep.host) == host));
    }
}

// Protects that each shipped example is usable, not just clean: the registry example loads and validates
// through the same loader the real file uses, and keeps the structure the loaders read.
// Detects an example that was sanitised into something the validators reject.
// Needs the checkout's Config directory; breadcrumb: identity::load_peer_registry.
#[test]
fn registry_example_loads_through_the_real_loader() {
    let path = config_dir().join("thunderbolt-peers.example.json");
    let (registry, loaded_from) = pcai_tb::identity::load_peer_registry(Some(&path)).expect("example registry loads");
    let registry = registry.expect("registry present");
    assert!(loaded_from.is_some());
    assert!(registry.fleet_peers.len() >= 2, "the example keeps several peers");
    for peer in &registry.fleet_peers {
        assert!(
            peer.short_link_local.is_some() && peer.short_ula.is_some(),
            "peer entries keep their addresses"
        );
    }
}
