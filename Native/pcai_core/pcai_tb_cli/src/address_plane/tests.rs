//! Tests for the address-plane guards. Prefixes that are not documentation ranges are built from numbers so that no
//! real-looking dotted address appears in the crate (`tests/address-allowlist.txt`).

use super::*;
use std::sync::Mutex;

fn v4(a: u8, b: u8, c: u8, d: u8, len: u8) -> String {
    format!("{a}.{b}.{c}.{d}/{len}")
}

fn p(text: &str) -> IpPrefix {
    IpPrefix::parse(text).unwrap()
}

/// A non-default registry: documentation ULA example prefix and a documentation-range pool.
fn doc_config() -> AddressPlaneConfig {
    AddressPlaneConfig {
        ula_prefix: "fd00:db8:1".into(),
        pool: PairwisePool::parse("198.51.100.0/24").unwrap(),
        // fd00:db8:1 is in the scrub-label space, which the guard refuses on a live adapter; these tests do not apply.
        allow_label_prefix: true,
    }
}

fn route(prefix: &str, interface: &str, index: u32, protocol: &str) -> LiveRoute {
    LiveRoute {
        prefix: p(prefix),
        interface: interface.into(),
        interface_index: Some(index),
        metric: Some(5),
        protocol: protocol.into(),
        table: None,
    }
}

fn owned_usb4() -> OwnedInterfaces {
    let mut owned = OwnedInterfaces::default();
    owned.insert(31, "Ethernet 18");
    owned
}

fn kinds(findings: &[AddressFinding]) -> Vec<FindingKind> {
    findings.iter().map(|f| f.kind).collect()
}

// Protects: prefix arithmetic every guard rests on. Detects: a mask that is off by one bit, a family mix-up or a
// scope suffix that breaks parsing. Needs nothing. Breadcrumb: IpPrefix.
#[test]
fn prefixes_overlap_by_containment_and_never_across_families() {
    let site = p(TAILSCALE_ULA);
    assert!(site.overlaps(&p("fd7a:115c:a1e0:ab12::/64")));
    assert!(p("fd7a:115c:a1e0:ab12::/64").overlaps(&site));
    assert!(!site.overlaps(&p("fd7a:115c:a1e1::/48")));
    assert!(p(&v4(100, 64, 0, 0, 10)).overlaps(&p(&v4(100, 127, 254, 5, 32))));
    assert!(!p(&v4(100, 64, 0, 0, 10)).overlaps(&p(&v4(100, 128, 0, 0, 16))));
    assert!(!p("fd00:db8:1::/48").overlaps(&p("198.51.100.0/24")));
    assert_eq!(p("fe80::1%12").to_string(), "fe80::1/128");
    assert!(p("default").is_default());
    assert!(p("::/0").is_default());
    assert!(IpPrefix::parse("198.51.100.0/33").is_err());
    assert!(IpPrefix::parse("not-an-address").is_err());
    // Host bits are cleared, so two spellings of one network compare equal.
    assert_eq!(p("198.51.100.77/24"), p("198.51.100.0/24"));
}

// Protects: the pool is configurable but only to a shape the slot arithmetic can serve. Detects: a pool with host
// bits, a pool too small for the modulus, a loopback pool, and a built-in pool that drifts from its frozen shape.
// Needs nothing. Breadcrumb: PairwisePool::parse.
#[test]
fn pool_validation_and_slot_arithmetic() {
    let builtin = PairwisePool::builtin();
    assert_eq!(builtin.prefix().prefix_len(), 20);
    assert_eq!(builtin.slot_modulus(), 1022, "the frozen /20 modulus must not change");
    assert_eq!(PairwisePool::default(), builtin);
    let doc = PairwisePool::parse("198.51.100.0/24").unwrap();
    assert_eq!(doc.slot_modulus(), 62);
    // The first and last /30 are never handed out.
    for hash in [0u16, 1, 61, 62, 63, u16::MAX] {
        let subnet = Ipv4Addr::from(doc.subnet_for_hash(hash));
        assert!(doc.contains(subnet));
        assert_ne!(subnet, Ipv4Addr::new(198, 51, 100, 0));
        assert_ne!(subnet, Ipv4Addr::new(198, 51, 100, 252));
    }
    for bad in [
        "198.51.100.0",
        "198.51.100.1/24",
        "198.51.100.0/29",
        &v4(198, 51, 0, 0, 15),
        "127.0.0.0/16",
        &v4(224, 0, 0, 0, 16),
        "169.254.0.0/16",
        "0.0.0.0/16",
        "fd00:db8::/32",
    ] {
        assert!(PairwisePool::parse(bad).is_err(), "{bad} must be refused");
    }
}

// Protects: the default pool is flagged against Docker, but a documentation pool and a pool outside 172.17 to 172.31
// are not. Detects: a Docker-range test that fires everywhere or nowhere. Needs nothing. Breadcrumb:
// PairwisePool::inside_docker_default_range, static_findings.
#[test]
fn builtin_pool_warns_about_docker_and_other_pools_do_not() {
    let findings = static_findings(&AddressPlaneConfig::default());
    assert_eq!(kinds(&findings), [FindingKind::DockerDefaultPool]);
    assert_eq!(
        findings[0].severity,
        Severity::Warning,
        "the default must not be refused"
    );
    assert!(findings[0].message.contains("owner-scheduled"));
    // Positive controls: a pool at both ends of the Docker range warns, one just outside does not.
    for (octets, warns) in [
        ([172u8, 17, 0, 0], true),
        ([172, 31, 128, 0], true),
        ([172, 16, 0, 0], false),
        ([172, 32, 0, 0], false),
        ([10, 20, 0, 0], false),
    ] {
        let pool = PairwisePool::parse(&v4(octets[0], octets[1], octets[2], octets[3], 20)).unwrap();
        assert_eq!(pool.inside_docker_default_range(), warns, "{pool}");
    }
    assert!(static_findings(&doc_config()).is_empty());
}

// Protects: a fabric prefix that overlaps Tailscale is refused. Detects: a ULA prefix of fd7a:115c:a1e0 (valid under
// validate_ula_prefix) or a pool inside the CGNAT block that would capture tailnet traffic. Needs nothing.
// Breadcrumb: static_findings.
#[test]
fn tailscale_overlap_is_refused() {
    let ula = AddressPlaneConfig {
        ula_prefix: "fd7a:115c:a1e0".into(),
        ..doc_config()
    };
    assert!(
        crate::identity::validate_ula_prefix(&ula.ula_prefix).is_ok(),
        "a registry may name it"
    );
    let report = evaluate(&ula, 4, None, None);
    assert!(report.refused);
    assert_eq!(kinds(&report.findings), [FindingKind::TailscaleUlaOverlap]);

    let cgnat = AddressPlaneConfig {
        pool: PairwisePool::parse(&v4(100, 100, 0, 0, 24)).unwrap(),
        ..doc_config()
    };
    let report = evaluate(&cgnat, 4, None, None);
    assert!(report.refused);
    assert_eq!(kinds(&report.findings), [FindingKind::TailscaleCgnatOverlap]);

    // Positive control: the documentation configuration passes clean.
    let clean = evaluate(&doc_config(), 4, None, None);
    assert!(!clean.refused && clean.findings.is_empty());
}

// Protects: the fabric's metric must be strictly lower (preferred) than Tailscale's (G4). Detects: the default metric 5
// (equal to Tailscale's) without a finding, a HIGHER metric passing (the fabric would lose ties), a lower one being
// flagged, and a live Tailscale interface being ignored in favour of the default. Needs nothing. Breadcrumb:
// check_interface_metric.
#[test]
fn metric_not_below_tailscale_is_a_warning_not_a_refusal() {
    let tie = check_interface_metric(5, None);
    assert_eq!(kinds(&tie), [FindingKind::MetricNotBelowTailscale]);
    assert_eq!(tie[0].severity, Severity::Warning);
    assert_eq!(
        kinds(&check_interface_metric(25, None)),
        [FindingKind::MetricNotBelowTailscale]
    );
    assert!(check_interface_metric(4, None).is_empty(), "strictly lower is the goal");

    let table = LiveRoutingTable {
        routes: vec![],
        interfaces: vec![
            LiveInterface {
                alias: "Tailscale".into(),
                index: Some(9),
                ipv4_metric: Some(7),
                ipv6_metric: Some(7),
            },
            LiveInterface {
                alias: "Ethernet".into(),
                index: Some(3),
                ipv4_metric: Some(20),
                ipv6_metric: Some(20),
            },
        ],
    };
    // A live Tailscale interface at 7 makes 7 and above a finding, and 5 stops being one (the live value is
    // authoritative, not the default).
    let live_tie = check_interface_metric(7, Some(&table));
    assert_eq!(kinds(&live_tie), [FindingKind::MetricNotBelowTailscale]);
    assert!(live_tie[0].source.as_deref().unwrap().contains("Tailscale"));
    assert_eq!(
        kinds(&check_interface_metric(8, Some(&table))),
        [FindingKind::MetricNotBelowTailscale]
    );
    assert!(check_interface_metric(5, Some(&table)).is_empty());
    // A non-Tailscale interface at the planned metric is none of this guard's business.
    assert!(check_interface_metric(6, Some(&table)).is_empty());
    let report = evaluate(&doc_config(), 5, None, None);
    assert!(!report.refused, "a metric finding must never refuse apply");
}

// Protects: the live-overlap check works at the fabric's own /64 plane, not the whole site /48 (G5). Detects: a LAN
// /64 under the same /48 (a canary plane at another subnet id) refusing a host that is fine, and the fabric plane
// itself being missed. Needs nothing. Breadcrumb: live_findings, AddressPlaneConfig::ula_plane_prefix.
#[test]
fn a_lan_plane_under_the_same_site_prefix_is_not_an_overlap() {
    let config = doc_config();
    let lan = LiveRoutingTable {
        routes: vec![route("fd00:db8:1:50::/64", "Ethernet", 3, "Manual")],
        interfaces: vec![],
    };
    assert!(live_findings(&config, &lan, &owned_usb4()).is_empty());
    let fabric_plane = LiveRoutingTable {
        routes: vec![route("fd00:db8:1:d700::/64", "Ethernet", 3, "Manual")],
        interfaces: vec![],
    };
    assert_eq!(
        kinds(&live_findings(&config, &fabric_plane, &owned_usb4())),
        [FindingKind::LiveRouteOverlap],
        "positive control: the fabric's own plane on a foreign interface is refused"
    );
}

// Protects: default routes never count as overlaps although every prefix overlaps them, with an IPv4 and an IPv6
// default present at once, and the two halves of a split default are not overlaps either (G5). Detects: a default-route refusal that
// would block every host with a gateway. Positive control: a /8 around the pool is refused. Needs nothing.
// Breadcrumb: live_findings.
#[test]
fn default_and_split_default_routes_are_not_overlaps() {
    let config = doc_config();
    let split = LiveRoutingTable {
        routes: vec![
            route("0.0.0.0/0", "Ethernet", 3, "NetMgmt"),
            route("::/0", "Ethernet", 3, "NetMgmt"),
            route(&v4(0, 0, 0, 0, 1), "Wi-Fi", 12, "NetMgmt"),
            route(&v4(128, 0, 0, 0, 1), "Wi-Fi", 12, "NetMgmt"),
        ],
        interfaces: vec![],
    };
    // A VPN client installs the two /1 halves instead of a default; they cover the pool but say nothing about who
    // owns it, so they are skipped like a default.
    assert!(live_findings(&config, &split, &owned_usb4()).is_empty());
    let around = LiveRoutingTable {
        routes: vec![route(&v4(198, 0, 0, 0, 8), "Ethernet", 3, "NetMgmt")],
        interfaces: vec![],
    };
    assert_eq!(
        kinds(&live_findings(&config, &around, &owned_usb4())),
        [FindingKind::LiveRouteOverlap]
    );
}

// Protects: a Linux table keeps every routing table and reads `default` in the IPv6 table as ::/0 (G5). Detects: a
// v6 default parsed as 0.0.0.0/0 (a family confusion), a Tailscale or reply-path table being dropped, and the table
// being absent from the finding. Needs nothing. Breadcrumb: parse_linux_routes_json.
#[test]
fn linux_routes_keep_policy_tables_and_the_default_family() {
    let v6 = r#"[{"dst":"default","dev":"eth0","protocol":"ra","table":"main"},
                 {"dst":"fd00:db8:1:d700::/64","dev":"ts-reply","table":1014}]"#;
    let routes = parse_linux_routes_json(v6, true).unwrap();
    assert_eq!(routes[0].prefix.to_string(), "::/0");
    assert!(routes[0].prefix.is_default());
    assert_eq!(routes[1].table.as_deref(), Some("1014"));
    let v4_text = r#"[{"dst":"default","dev":"eth0","table":"main"}]"#;
    assert_eq!(
        parse_linux_routes_json(v4_text, false).unwrap()[0].prefix.to_string(),
        "0.0.0.0/0"
    );
    let table = LiveRoutingTable {
        routes,
        interfaces: vec![],
    };
    let findings = live_findings(&doc_config(), &table, &OwnedInterfaces::default());
    assert_eq!(kinds(&findings), [FindingKind::LiveRouteOverlap]);
    assert!(
        findings[0].message.contains("routing table 1014"),
        "{}",
        findings[0].message
    );
}

// Protects: Docker's other default pool (G5). Detects: a pool inside the 192.168 /16 not being warned about, and a
// pool next to it being warned about. Needs nothing. Breadcrumb: PairwisePool::inside_docker_default_range.
#[test]
fn docker_192_168_pool_is_flagged() {
    assert!(PairwisePool::parse(&v4(192, 168, 240, 0, 20))
        .unwrap()
        .inside_docker_default_range());
    assert!(!PairwisePool::parse(&v4(192, 167, 0, 0, 20))
        .unwrap()
        .inside_docker_default_range());
    assert!(!PairwisePool::parse("198.51.100.0/24")
        .unwrap()
        .inside_docker_default_range());
}

// Protects: the scrub-label space is refused on a live adapter (G8) unless a test or the explicit environment flag
// allows it. Detects: an example registry copied verbatim configuring a live host, and a guard that fires for every
// prefix. Needs nothing. Breadcrumb: label_prefix_findings, AddressPlaneConfig::allow_label_prefix.
#[test]
fn the_label_prefix_is_refused_unless_explicitly_allowed() {
    let label = AddressPlaneConfig {
        allow_label_prefix: false,
        ..doc_config()
    };
    let refused = evaluate(&label, 4, None, None);
    assert!(refused.refused);
    assert_eq!(kinds(&refused.findings), [FindingKind::LabelPrefixOnLiveAdapter]);
    assert!(
        evaluate(&doc_config(), 4, None, None).findings.is_empty(),
        "the override clears it"
    );
    let random = AddressPlaneConfig {
        ula_prefix: "fd3c:9a1e:77b4".into(),
        allow_label_prefix: false,
        ..doc_config()
    };
    assert!(
        evaluate(&random, 4, None, None).findings.is_empty(),
        "an ordinary ULA prefix passes"
    );
}
// Protects: overlap with live routes is refused and classified. Detects: a Docker network, a router-advertised prefix
// or a plain route inside the fabric ranges passing silently. Needs nothing. Breadcrumb: live_findings.
#[test]
fn live_overlaps_are_refused_and_classified() {
    let config = doc_config();
    let table = LiveRoutingTable {
        routes: vec![
            route(&v4(198, 51, 100, 0, 25), "docker0", 4, "kernel"),
            route("fd00:db8:1:d700::/64", "Wi-Fi", 12, "RouterAdvertisement"),
            route(&v4(198, 51, 100, 128, 26), "Ethernet", 3, "NetMgmt"),
            // Unrelated routes and defaults never count.
            route(&v4(192, 0, 2, 0, 24), "Ethernet", 3, "NetMgmt"),
            route("::/0", "Ethernet", 3, "NetMgmt"),
            route("default", "Ethernet", 3, "NetMgmt"),
            route("fd7a:115c:a1e0::/48", "Tailscale", 9, "NetMgmt"),
        ],
        interfaces: vec![],
    };
    let report = evaluate(&config, 4, Some((&table, &owned_usb4())), None);
    assert!(report.refused);
    let mut got = kinds(&report.findings);
    got.sort_by_key(|k| *k as u8);
    assert_eq!(
        got,
        [
            FindingKind::DockerNetworkOverlap,
            FindingKind::RouterPrefixOverlap,
            FindingKind::LiveRouteOverlap
        ]
    );
    assert!(report.findings.iter().all(|f| f.severity == Severity::Refuse));
    assert!(report
        .summary_lines()
        .iter()
        .all(|l| l.starts_with("address plane refused:")));
}

// Protects: a configured host does not refuse itself. Detects: the fabric's own /30, its /128 ULA routes and the
// on-link site route on a USB4 interface being reported as overlaps. Needs nothing. Breadcrumb: OwnedInterfaces.
// Positive control: the identical routes on an interface the fabric does not manage are refused.
#[test]
fn the_fabrics_own_routes_are_not_overlaps_but_foreign_copies_are() {
    let config = doc_config();
    let own = vec![
        route(&v4(198, 51, 100, 4, 30), "Ethernet 18", 31, "Local"),
        route(&v4(198, 51, 100, 5, 32), "Ethernet 18", 31, "Local"),
        route("fd00:db8:1:d700::5e:53:1/128", "Ethernet 18", 31, "NetMgmt"),
        route("fd00:db8:1::/48", "Ethernet 18", 31, "NetMgmt"),
    ];
    let own_table = LiveRoutingTable {
        routes: own.clone(),
        interfaces: vec![],
    };
    let owned = owned_usb4();
    assert!(live_findings(&config, &own_table, &owned).is_empty());

    // Same routes, matched by alias only (a platform that reports no index).
    let by_alias = LiveRoutingTable {
        routes: own
            .iter()
            .cloned()
            .map(|mut r| {
                r.interface_index = None;
                r
            })
            .collect(),
        interfaces: vec![],
    };
    assert!(live_findings(&config, &by_alias, &owned).is_empty());

    let foreign = LiveRoutingTable {
        routes: own
            .into_iter()
            .map(|mut r| {
                r.interface = "Ethernet 2".into();
                r.interface_index = Some(2);
                r
            })
            .collect(),
        interfaces: vec![],
    };
    assert_eq!(
        live_findings(&config, &foreign, &owned).len(),
        4,
        "foreign copies must be refused"
    );
}

// Protects: an unreadable table is reported, not treated as safe, and does not brick register. Detects: a missing
// finding or a refusal. Needs nothing. Breadcrumb: evaluate.
#[test]
fn an_unreadable_live_table_is_a_warning() {
    let report = evaluate(&doc_config(), 4, None, Some("access denied"));
    assert!(!report.refused);
    assert_eq!(kinds(&report.findings), [FindingKind::LiveTableUnavailable]);
    assert!(report.findings[0].message.contains("access denied"));
}

// Protects: the interface classifier that separates Docker and Tailscale from LAN adapters. Needs nothing.
// Breadcrumb: InterfaceClass::of.
#[test]
fn interface_classes() {
    for docker in [
        "docker0",
        "br-1a2b3c4d",
        "veth12ab",
        "vEthernet (WSL (Hyper-V firewall))",
        "vEthernet (nat)",
    ] {
        assert_eq!(InterfaceClass::of(docker), InterfaceClass::Docker, "{docker}");
    }
    assert_eq!(InterfaceClass::of("Tailscale"), InterfaceClass::Tailscale);
    for other in ["Ethernet 18", "eth0", "Wi-Fi", "vEthernet (External)"] {
        assert_eq!(InterfaceClass::of(other), InterfaceClass::Other, "{other}");
    }
}

const WINDOWS_TABLE: &str = r#"{
  "routes": [
    {"DestinationPrefix": "fd00:db8:1::/64", "InterfaceIndex": 12, "InterfaceAlias": "Wi-Fi", "RouteMetric": 256, "Protocol": "RouterAdvertisement"},
    {"DestinationPrefix": "::/0", "InterfaceIndex": 12, "InterfaceAlias": "Wi-Fi", "RouteMetric": 256, "Protocol": "NetMgmt"},
    {"DestinationPrefix": "bogus", "InterfaceIndex": 1, "InterfaceAlias": "x", "RouteMetric": 1, "Protocol": "Local"}
  ],
  "interfaces": [
    {"InterfaceIndex": 9, "InterfaceAlias": "Tailscale", "AddressFamily": "IPv4", "InterfaceMetric": 5},
    {"InterfaceIndex": 9, "InterfaceAlias": "Tailscale", "AddressFamily": "IPv6", "InterfaceMetric": 5}
  ]
}"#;

const LINUX_V4: &str = r#"[
  {"dst": "default", "gateway": "192.0.2.1", "dev": "eth0", "protocol": "dhcp", "metric": 100},
  {"dst": "198.51.100.0/25", "dev": "br-1a2b3c", "protocol": "kernel", "scope": "link"},
  {"dst": "192.0.2.5", "dev": "eth0", "type": "local"}
]"#;
const LINUX_V6: &str = r#"[
  {"dst": "fd00:db8:1:77::/64", "dev": "eth0", "protocol": "ra", "metric": 100},
  {"dst": "ff00::/8", "dev": "eth0", "type": "multicast"}
]"#;

// Protects: the two table parsers and the collector's per-OS branch. Detects: a parser that drops a route, keeps a
// bookkeeping entry, or mislabels the protocol. Needs nothing. Breadcrumb: parse_windows_routing_json,
// parse_linux_routes_json, collect_live_routing_table.
#[test]
fn routing_tables_parse_on_both_platforms() {
    let windows = parse_windows_routing_json(WINDOWS_TABLE).unwrap();
    assert_eq!(windows.routes.len(), 2, "the unparseable prefix is skipped");
    assert!(windows.routes[0].router_advertised());
    assert_eq!(windows.interfaces.len(), 1);
    assert_eq!(windows.interfaces[0].ipv4_metric, Some(5));
    assert_eq!(windows.interfaces[0].ipv6_metric, Some(5));
    // A single route serialised by ConvertTo-Json is an object, not an array.
    let single = r#"{"routes": {"DestinationPrefix": "198.51.100.0/24", "InterfaceAlias": "a", "InterfaceIndex": 1}, "interfaces": []}"#;
    assert_eq!(parse_windows_routing_json(single).unwrap().routes.len(), 1);
    assert!(parse_windows_routing_json("{}").is_err());
    assert!(parse_windows_routing_json("not json").is_err());

    let v4_routes = parse_linux_routes_json(LINUX_V4, false).unwrap();
    assert_eq!(v4_routes.len(), 2, "the local-table entry is bookkeeping");
    assert!(v4_routes[0].prefix.is_default());
    assert_eq!(v4_routes[1].interface, "br-1a2b3c");
    let v6_routes = parse_linux_routes_json(LINUX_V6, true).unwrap();
    assert_eq!(v6_routes.len(), 1, "multicast bookkeeping is skipped");
    assert!(v6_routes[0].router_advertised());
    assert!(parse_linux_routes_json("{}", false).is_err());
}

struct TableRunner {
    calls: Mutex<Vec<String>>,
    fail: bool,
}

impl CommandRunner for TableRunner {
    fn run(&self, program: &str, args: &[&str]) -> (bool, String) {
        self.calls.lock().unwrap().push(format!("{program} {}", args.join(" ")));
        if self.fail {
            return (false, "denied".into());
        }
        if program.eq_ignore_ascii_case("powershell.exe") {
            (true, WINDOWS_TABLE.into())
        } else if args.contains(&"-6") {
            (true, LINUX_V6.into())
        } else {
            (true, LINUX_V4.into())
        }
    }
}

// Protects: the collector reads through the injected runner with a read-only command and fails loudly. Detects: a
// collector that runs a mutating command or swallows a failure. Needs nothing. Breadcrumb:
// collect_live_routing_table.
#[test]
fn collector_uses_read_only_commands_and_reports_failure() {
    let runner = TableRunner {
        calls: Mutex::new(Vec::new()),
        fail: false,
    };
    let table = collect_live_routing_table(&runner).unwrap();
    if cfg!(windows) {
        assert_eq!(table.routes.len(), 2);
        assert_eq!(table.interfaces.len(), 1);
    } else {
        assert_eq!(table.routes.len(), 3);
    }
    for call in runner.calls.lock().unwrap().iter() {
        assert!(
            forbidden_fabric_command(call).is_none() && !call.contains("New-NetRoute") && !call.contains("Set-"),
            "collector must be read-only: {call}"
        );
    }
    let failing = TableRunner {
        calls: Mutex::new(Vec::new()),
        fail: true,
    };
    assert!(collect_live_routing_table(&failing).is_err());
}

// Protects: the planes never advertise routers. Detects: each Windows, netsh, Linux, NetworkManager, networkd and
// dnsmasq spelling of "send Router Advertisements" slipping through the validator. Needs nothing. Breadcrumb:
// forbidden_fabric_command.
#[test]
fn router_advertisement_commands_are_forbidden_on_every_platform() {
    for command in [
        "Set-NetIPInterface -InterfaceIndex 7 -AddressFamily IPv6 -Advertising Enabled",
        "set-netipinterface -interfaceindex 7 -advertising:enabled",
        "netsh interface ipv6 set interface interface=7 advertise=enabled",
        "netsh interface ipv6 set interface 7 advertise=enabled forwarding=enabled",
        "radvd -C /etc/radvd.conf",
        "/usr/sbin/radvd",
        "nmcli connection modify usb4 ipv6.method shared",
        "nmcli connection modify usb4 ipv4.method shared",
        "nmcli connection add type ethernet ipv6.method=shared",
        "dnsmasq --enable-ra --interface=usb4",
        "[Network]\nAddress=fd00:db8:1::5/64\nIPv6SendRA=yes",
        "[Network]\nIPv6SendRA=true",
        "Get-NetIPInterface | Out-Null; Set-NetIPInterface -InterfaceIndex 7 -Advertising Enabled",
    ] {
        assert_eq!(
            forbidden_fabric_command(command),
            Some(Forbidden::RouterAdvertisement),
            "must be refused: {command}"
        );
    }
    // Controls: the commands the fabric does run, and the opposite settings, are fine.
    for command in [
        "Set-NetIPInterface -InterfaceIndex 7 -AddressFamily IPv4 -Forwarding Enabled",
        "Set-NetIPInterface -InterfaceIndex 7 -Advertising Disabled",
        "netsh interface ipv6 set interface interface=7 advertise=disabled",
        "nmcli connection modify usb4 ipv6.method manual",
        "[Network]\nIPv6AcceptRA=no\nIPv6SendRA=no\nDHCP=no",
        "netsh interface ipv6 add address interface=7 address=fd00:db8:1::5/128",
    ] {
        assert_eq!(forbidden_fabric_command(command), None, "must be allowed: {command}");
    }
}

// Protects: the planes never install a default route or gateway. Detects: each spelling on Windows (New-NetRoute,
// netsh, route.exe, -DefaultGateway, gateway=) and Linux (ip, nmcli) passing. A read-only query for the default
// prefix and the fabric's own host routes (with the `::` on-link next hop) stay allowed. Needs nothing.
// Breadcrumb: forbidden_fabric_command.
#[test]
fn default_routes_and_gateways_are_forbidden_on_every_platform() {
    for command in [
        "New-NetRoute -InterfaceIndex 7 -DestinationPrefix 0.0.0.0/0 -NextHop 192.0.2.1",
        "New-NetRoute -InterfaceIndex 7 -DestinationPrefix ::/0",
        "New-NetRoute -DestinationPrefix:0.0.0.0/0 -InterfaceIndex 7",
        "netsh interface ipv6 add route ::/0 7 fe80::1",
        "netsh interface ipv4 add route 0.0.0.0/0 7 192.0.2.1",
        "route add 0.0.0.0 mask 0.0.0.0 192.0.2.1",
        "New-NetIPAddress -InterfaceIndex 7 -IPAddress 192.0.2.5 -PrefixLength 30 -DefaultGateway 192.0.2.6",
        "netsh interface ipv4 add address name=7 addr=192.0.2.5 mask=255.255.255.252 gateway=192.0.2.6",
        "ip route add default via 192.0.2.1",
        "ip -6 route add default dev usb4",
        "ip -6 route replace ::/0 dev usb4",
        "/usr/sbin/ip -4 route append 0.0.0.0/0 dev usb4",
        "nmcli connection modify usb4 ipv4.gateway 192.0.2.1",
        "nmcli connection modify usb4 ipv6.gateway=fe80::1",
    ] {
        assert_eq!(
            forbidden_fabric_command(command),
            Some(Forbidden::DefaultRoute),
            "must be refused: {command}"
        );
    }
    for command in [
        "Get-NetRoute -InterfaceIndex 7 -DestinationPrefix 0.0.0.0/0",
        "ip -6 route show default",
        "ip route del default",
        "netsh interface ipv6 add route fd00:db8:1::5/128 7 :: metric=5",
        "netsh interface ipv6 set route fd00:db8:1::5/128 7 :: metric=5",
        "ip -6 route replace fd00:db8:1::5/128 dev usb4 metric 5",
        "New-NetRoute -InterfaceIndex 7 -AddressFamily IPv4 -DestinationPrefix 198.51.100.5/32 -NextHop 198.51.100.6 -RouteMetric 5",
        // Clearing or reading a gateway is the defensive direction and stays allowed; setting one does not.
        "nmcli connection modify usb4 ipv4.gateway '' ipv6.gateway \"\"",
        "nmcli connection modify usb4 ipv4.gateway= ipv4.dns ''",
        "nmcli -g ipv4.gateway connection show uuid 00000000-0000-0000-0000-000000000001",
    ] {
        assert_eq!(forbidden_fabric_command(command), None, "must be allowed: {command}");
    }
}

// Protects G1/G2 against spellings that slip past a literal match: split defaults (a /1 pair, how VPN clients install
// a default), PowerShell's numeric enum (`-Advertising 1`), abbreviated and colon-joined parameters. Detects a guard
// that only knows the canonical text. The allowed rows are the controls: disabling is never refused. Needs nothing.
// Breadcrumb: statement_violation, is_default_token, is_parameter.
#[test]
fn split_defaults_numeric_enums_and_abbreviated_parameters_are_refused() {
    for dest in [
        v4(0, 0, 0, 0, 1),
        v4(128, 0, 0, 0, 1),
        "::/1".to_string(),
        "8000::/1".to_string(),
    ] {
        let command = format!("New-NetRoute -InterfaceIndex 7 -DestinationPrefix {dest}");
        assert_eq!(
            forbidden_fabric_command(&command),
            Some(Forbidden::DefaultRoute),
            "{command}"
        );
        let ip = format!("ip route add {dest} dev usb4");
        assert_eq!(forbidden_fabric_command(&ip), Some(Forbidden::DefaultRoute), "{ip}");
    }
    for command in [
        "Set-NetIPInterface -InterfaceIndex 7 -Advertising 1",
        "Set-NetIPInterface -InterfaceIndex 7 -Adv Enabled",
        "Set-NetIPInterface -InterfaceIndex 7 -Advertising:Enabled",
        "Set-NetIPInterface -InterfaceIndex 7 -Advertis:1",
    ] {
        assert_eq!(
            forbidden_fabric_command(command),
            Some(Forbidden::RouterAdvertisement),
            "{command}"
        );
    }
    assert_eq!(
        forbidden_fabric_command("New-NetIPAddress -InterfaceIndex 7 -IPAddress 192.0.2.5 -DefaultG 192.0.2.6"),
        Some(Forbidden::DefaultRoute)
    );
    for allowed in [
        "Set-NetIPInterface -InterfaceIndex 7 -Advertising 0",
        "Set-NetIPInterface -InterfaceIndex 7 -Advertising Disabled",
        "Set-NetIPInterface -InterfaceIndex 7 -Adv:Disabled",
        "New-NetRoute -InterfaceIndex 7 -DestinationPrefix fd00:db8:1:d700::5/128 -NextHop ::",
    ] {
        assert_eq!(forbidden_fabric_command(allowed), None, "{allowed}");
    }
}

// Protects G1/G2 against a program that is not the first token, quoted and joined parameter values, the other default
// spellings (PowerShell IPv6 shorthand, nmcli append and `=` forms, a keyfile, a `route.exe` mask) and an argv whose
// empty argument carries meaning. Detects a guard that binds the program to token 0 (`sudo ip ...`, `sh -c "ip ..."`,
// `& netsh ...`, `{ ip ... }`), keeps quotes on a value, or drops `""` from a join. The allowed rows are the controls:
// the same programs read, show, or clear without being refused. Needs nothing. Breadcrumb: statement_violation,
// forbidden_fabric_argv.
#[test]
fn wrapped_quoted_and_joined_spellings_are_refused_and_empty_arguments_survive() {
    let default_v4 = v4(0, 0, 0, 0, 0);
    let half_mask = format!("{}.0.0.0", 128);
    for command in [
        "sudo ip -6 route add default dev usb4".to_string(),
        "sh -c \"ip -6 route add default dev usb4\"".to_string(),
        format!("& netsh interface ipv4 add route {default_v4} 7"),
        format!("$out = netsh interface ipv4 add route {default_v4} 7"),
        "if ($x) { ip route add default dev usb4 }".to_string(),
        format!("New-NetRoute -Dest:{default_v4} -InterfaceIndex 7"),
        "New-NetRoute -DestinationPrefix 0::/0 -InterfaceIndex 7".to_string(),
        "New-NetRoute -DestinationPrefix 8000:0::/1 -InterfaceIndex 7".to_string(),
        format!("nmcli connection modify usb4 +ipv4.routes \"{default_v4} 192.0.2.1\""),
        format!("nmcli connection modify usb4 ipv4.routes=\"{default_v4} 192.0.2.1\""),
        format!("route add 0.0.0.0 mask {half_mask} 192.0.2.1"),
        format!("route add {half_mask} mask {half_mask} 192.0.2.1"),
        // Verbs the `route` branch does not cover, so the program must be recognised on its own: `ip ... replace` and
        // `netsh ... set route` (the word `route` is also a program name, which alone would not catch these).
        "sudo ip route replace default dev usb4".to_string(),
        "& netsh interface ipv6 set route ::/0 7".to_string(),
        // A value glued to a brace.
        format!("if ($x) {{New-NetRoute -DestinationPrefix {default_v4}}}"),
        "if ($x) {ip route add default dev usb4}".to_string(),
        format!("if ($x) {{netsh interface ipv4 add route {default_v4} 7}}"),
        format!("if ($x) {{ ip route add {default_v4}}}"),
    ] {
        assert_eq!(
            forbidden_fabric_command(&command),
            Some(Forbidden::DefaultRoute),
            "{command}"
        );
    }
    for command in [
        "Set-NetIPInterface -InterfaceIndex 7 -Advertising:\"1\"",
        "Set-NetIPInterface -InterfaceIndex 7 -Advertising:\"Enabled\"",
        "sudo radvd -C /etc/radvd.conf",
        "if ($x) {radvd -C /etc/radvd.conf}",
        "[ipv6]\nmethod=shared",
    ] {
        assert_eq!(
            forbidden_fabric_command(command),
            Some(Forbidden::RouterAdvertisement),
            "{command}"
        );
    }
    // The wrapped form through the runner's argv path.
    assert_eq!(
        forbidden_fabric_argv(
            "powershell.exe",
            &[
                "-NoProfile",
                "-Command",
                "netsh interface ipv6 add route ::/0 7 fe80::1"
            ]
        ),
        Some(Forbidden::DefaultRoute)
    );
    // An empty argument clears the gateway; joining must not drop it and turn the next token into its value.
    assert_eq!(
        forbidden_fabric_argv(
            "nmcli",
            &[
                "connection",
                "modify",
                "usb4",
                "ipv4.gateway",
                "",
                "ipv6.method",
                "manual"
            ]
        ),
        None
    );
    assert_eq!(
        forbidden_fabric_argv("nmcli", &["connection", "modify", "usb4", "ipv4.gateway", "192.0.2.1"]),
        Some(Forbidden::DefaultRoute)
    );
    for allowed in [
        "sudo ip -6 route show table all",
        // Read-only on the default prefix beside a plain host route in the same script.
        "{ Get-NetRoute -DestinationPrefix 0.0.0.0/0 } else { New-NetRoute -DestinationPrefix 192.0.2.5/32 }",
        "sh -c \"ip route show\"",
        "route add 192.0.2.0 mask 255.255.255.0 192.0.2.1",
        "New-NetRoute -Dest:fd00:db8:1:d700::5/128 -InterfaceIndex 7",
        "nmcli connection modify usb4 +ipv4.routes \"192.0.2.0/24 192.0.2.1\"",
        "Set-NetIPInterface -InterfaceIndex 7 -Advertising:\"0\"",
    ] {
        assert_eq!(forbidden_fabric_command(allowed), None, "{allowed}");
    }
}

// Protects the fail-closed ULA rule: a prefix that is not three hextets inside fd00::/8 skipped every ULA check
// before. Detects `from_registry` accepting it and `static_findings` staying silent about a hand-built config.
// Positive control: a valid prefix passes both. Needs nothing. Breadcrumb: from_registry, static_findings.
#[test]
fn an_invalid_ula_prefix_is_refused_not_skipped() {
    let registry: crate::identity::PeerRegistryFile =
        serde_json::from_str(r#"{"ulaPrefix":"2001:db8:1"}"#).expect("registry parses");
    assert!(AddressPlaneConfig::from_registry(Some(&registry)).is_err());
    let ok: crate::identity::PeerRegistryFile =
        serde_json::from_str(r#"{"ulaPrefix":"fd3c:9a1e:77b4"}"#).expect("registry parses");
    assert!(AddressPlaneConfig::from_registry(Some(&ok)).is_ok());

    let mut config = doc_config();
    assert!(!kinds(&static_findings(&config)).contains(&FindingKind::InvalidUlaPrefix));
    config.ula_prefix = "2001:db8:1".into();
    let findings = static_findings(&config);
    assert!(kinds(&findings).contains(&FindingKind::InvalidUlaPrefix));
    assert!(evaluate(&config, 4, None, None).refused);
}

// Protects the classification of a Windows router-learned route (`Icmp` in NetRoute.Protocol) as a router-assigned
// prefix, and the metric rule when a Tailscale interface is seen without any metric. Detects `Icmp` falling through
// to a generic live-route finding, and a metric-less interface suppressing the default-5 warning. Positive
// controls: a `NetMgmt` route stays generic, and a Tailscale interface with a metric of 25 stands in for the default.
// Needs nothing. Breadcrumb: LiveRoute::router_advertised, check_interface_metric.
#[test]
fn windows_icmp_routes_are_router_assigned_and_metricless_interfaces_do_not_hide_the_default() {
    let config = doc_config();
    let learned = LiveRoutingTable {
        routes: vec![route(&v4(198, 51, 100, 0, 25), "Wi-Fi", 12, "Icmp")],
        interfaces: vec![],
    };
    let report = evaluate(&config, 4, Some((&learned, &owned_usb4())), None);
    assert!(kinds(&report.findings).contains(&FindingKind::RouterPrefixOverlap));
    let generic = LiveRoutingTable {
        routes: vec![route(&v4(198, 51, 100, 0, 25), "Wi-Fi", 12, "NetMgmt")],
        interfaces: vec![],
    };
    let report = evaluate(&config, 4, Some((&generic, &owned_usb4())), None);
    assert!(kinds(&report.findings).contains(&FindingKind::LiveRouteOverlap));

    let metricless = LiveRoutingTable {
        routes: vec![],
        interfaces: vec![LiveInterface {
            alias: "Tailscale".into(),
            index: Some(9),
            ipv4_metric: None,
            ipv6_metric: None,
        }],
    };
    assert!(
        kinds(&check_interface_metric(5, Some(&metricless))).contains(&FindingKind::MetricNotBelowTailscale),
        "no live metric: the default 5 stands in and 5 is not below 5"
    );
    let measured = LiveRoutingTable {
        routes: vec![],
        interfaces: vec![LiveInterface {
            alias: "Tailscale".into(),
            index: Some(9),
            ipv4_metric: Some(25),
            ipv6_metric: None,
        }],
    };
    assert!(
        check_interface_metric(5, Some(&measured)).is_empty(),
        "a live 25 is authoritative"
    );
}

struct Recording {
    calls: Mutex<Vec<String>>,
}

impl CommandRunner for Recording {
    fn run(&self, program: &str, args: &[&str]) -> (bool, String) {
        self.calls.lock().unwrap().push(format!("{program} {}", args.join(" ")));
        (true, "ran".into())
    }
}

// Protects: the guard is enforced where commands run, not only in tests. Detects: a GuardedRunner that forwards a
// forbidden command, or one that blocks an ordinary one. Needs nothing. Breadcrumb: GuardedRunner::run.
#[test]
fn guarded_runner_refuses_forbidden_commands_and_forwards_the_rest() {
    let runner = GuardedRunner::new(Recording {
        calls: Mutex::new(Vec::new()),
    });
    let (ok, message) = runner.run(
        "netsh",
        &["interface", "ipv6", "set", "interface", "7", "advertise=enabled"],
    );
    assert!(!ok);
    assert!(message.contains("address-plane guard") && message.contains("Router Advertisement"));
    let (ok, message) = runner.run("ip", &["-6", "route", "add", "default", "dev", "usb4"]);
    assert!(!ok);
    assert!(message.contains("default route"));
    assert!(
        runner.inner.calls.lock().unwrap().is_empty(),
        "a refused command must never reach the inner runner"
    );
    let (ok, message) = runner.run("ip", &["-6", "addr", "replace", "fd00:db8:1::5/128", "dev", "usb4"]);
    assert!(ok && message == "ran");
    assert_eq!(runner.inner.calls.lock().unwrap().len(), 1);
}
