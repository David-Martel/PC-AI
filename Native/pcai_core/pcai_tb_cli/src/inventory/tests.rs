//! Unit tests for the fleet inventory schema, validator and importer.
//! Review register: tests/fleet-inventory-review.json; guide: docs/networking/fleet-inventory.md.
//! Everything here is synthetic: documentation address ranges, example MACs, `example.invalid` names.

use super::import::{import_files, ConflictKind, ImportOutcome, Source};
use super::{
    default_inventory_candidates, is_retired_name, is_valid_dns_name, json_schema, load_inventory, normalize_mac,
    parse_inventory, resolve_inventory_path, AllowedService, Inventory, IssueCode, Location, RouteKind, INVENTORY_ENV,
};
use std::path::{Path, PathBuf};

fn repo_file(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..").join(rel)
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/fleet-inventory")
        .join(name)
}

fn example() -> Inventory {
    load_inventory(&repo_file("Config/fleet-inventory.example.json")).expect("the example loads")
}

fn codes(inv: &Inventory) -> Vec<IssueCode> {
    inv.validate().into_iter().map(|i| i.code).collect()
}

// Protects: the committed synthetic example is a valid inventory and survives a serialise/parse
// round trip unchanged. Detects: a type change that silently drops or renames a field, or an
// example that drifts out of the rules (it is the positive control for every rejection test below).
// Needs: Config/fleet-inventory.example.json. Breadcrumb: src/inventory/mod.rs Inventory::validate.
#[test]
fn example_is_valid_and_round_trips() {
    let inv = example();
    assert_eq!(inv.validate(), Vec::new());
    let text = serde_json::to_string_pretty(&inv).unwrap();
    let again = parse_inventory(text.as_bytes()).unwrap();
    assert_eq!(inv, again);
    assert!(inv.hosts.len() >= 5, "the example should show every route kind");
    let kinds: std::collections::BTreeSet<_> = inv.hosts.iter().flat_map(|h| h.routes.iter().map(|r| r.kind)).collect();
    assert_eq!(
        kinds.len(),
        7,
        "the example must exercise all seven route kinds: {kinds:?}"
    );
}

// Protects: Config/fleet-inventory.schema.json is exactly what the Rust types generate, so editors
// and the code never disagree about the file format. Detects: a type edit without regenerating the
// schema (`pcai-tb inventory schema > Config/fleet-inventory.schema.json`). Compared as JSON values,
// so key order cannot cause a false failure. Needs: the committed schema file.
#[test]
fn committed_schema_matches_the_types() {
    let text = std::fs::read_to_string(repo_file("Config/fleet-inventory.schema.json")).expect("schema file");
    let committed: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(committed, json_schema().unwrap());
    assert!(committed.to_string().contains("pcai.fleet-inventory/1"));
}

type Mutator = fn(&mut Inventory);

/// Gives `host` a jump route through `via` (a clone of example-lab's own jump route).
fn add_jump(inv: &mut Inventory, host: &str, via: &str) {
    let mut route = inv
        .find_host("example-lab")
        .unwrap()
        .routes
        .iter()
        .find(|r| r.kind == RouteKind::Jump)
        .unwrap()
        .clone();
    route.via_host = Some(via.into());
    route.address = Some(format!("{host}.lan.example.invalid"));
    route.priority = 55;
    inv.hosts
        .iter_mut()
        .find(|h| h.name == host)
        .unwrap()
        .routes
        .push(route);
}

/// Gives example-lab (jump away at 50, tunnel away at 70) a tailnet route of its own.
fn add_lab_tailnet(inv: &mut Inventory, priority: u32, locations: Vec<Location>) {
    let mut route = inv
        .find_host("example-server")
        .unwrap()
        .routes
        .iter()
        .find(|r| r.kind == RouteKind::Tailnet)
        .unwrap()
        .clone();
    route.address = Some("example-lab.tailnet.example.invalid".into());
    route.priority = priority;
    route.locations = locations;
    inv.hosts
        .iter_mut()
        .find(|h| h.name == "example-lab")
        .unwrap()
        .routes
        .push(route);
}

// Protects: each rule rejects the input it exists for. Detects: a validator edit that stops
// catching one case. Every row starts from the valid example (asserted valid above), applies one
// mutation and demands the named code, so a row cannot pass by breaking the file some other way.
// Breadcrumb: src/inventory/mod.rs Inventory::validate, IssueCode.
#[test]
fn each_invalid_case_is_rejected_with_its_code() {
    let cases: Vec<(&str, IssueCode, Mutator)> = vec![
        ("host name used twice", IssueCode::DuplicateHost, |i| {
            i.hosts[1].name = i.hosts[0].name.to_ascii_uppercase();
        }),
        ("alias equals another host's name", IssueCode::DuplicateHost, |i| {
            i.hosts[1].aliases.push("Example-Desktop".into());
        }),
        (
            "two hosts share a host-key alias",
            IssueCode::DuplicateHostKeyAlias,
            |i| {
                i.hosts[1].identity.host_key_alias = i.hosts[0].identity.host_key_alias.clone();
            },
        ),
        (
            "tailnet outranks the LAN with no override",
            IssueCode::TailnetBeforeLan,
            |i| {
                i.hosts[0].routes[2].priority = 5;
            },
        ),
        (
            "a blank override is not an override",
            IssueCode::TailnetBeforeLan,
            |i| {
                let roamer = i.hosts.iter_mut().find(|h| h.name == "example-roamer").unwrap();
                roamer.routes[0].tailnet_first_reason = Some("   ".into());
            },
        ),
        (
            "override on a non-tailnet route",
            IssueCode::TailnetOverrideMisplaced,
            |i| {
                i.hosts[0].routes[1].tailnet_first_reason = Some("because".into());
            },
        ),
        ("retired host as a host name", IssueCode::RetiredHost, |i| {
            i.hosts[1].name = "asuspro13".into();
            i.hosts[1].identity.host_key_alias = "asuspro13".into();
        }),
        ("retired host as an alias", IssueCode::RetiredHost, |i| {
            i.hosts[0].aliases.push("spark-0001.lan.example.invalid".into());
        }),
        ("retired host as a route address", IssueCode::RetiredHost, |i| {
            i.hosts[0].routes[2].address = Some("milly-tb.example.invalid".into());
        }),
        (
            "home route without gateways to detect home",
            IssueCode::LocationUndetectable,
            |i| {
                i.policy.location.gateways.clear();
            },
        ),
        (
            "two overlapping routes share a priority",
            IssueCode::DuplicatePriority,
            |i| {
                i.hosts[0].routes[2].priority = 30;
            },
        ),
        ("empty locations", IssueCode::InvalidLocations, |i| {
            i.hosts[0].routes[1].locations.clear();
        }),
        ("any mixed with home", IssueCode::InvalidLocations, |i| {
            i.hosts[0].routes[1].locations = vec![Location::Any, Location::Home];
        }),
        ("host without routes", IssueCode::NoRoutes, |i| {
            i.hosts[0].routes.clear();
        }),
        (
            "non-usb4 route without an address",
            IssueCode::RouteAddressRequired,
            |i| {
                i.hosts[0].routes[1].address = None;
            },
        ),
        ("mistyped IPv4 literal", IssueCode::InvalidName, |i| {
            i.hosts[0].routes[1].address = Some("192.0.2.300".into());
        }),
        ("jump to an unknown host", IssueCode::JumpTargetUnknown, |i| {
            let lab = i.hosts.iter_mut().find(|h| h.name == "example-lab").unwrap();
            lab.routes[0].via_host = Some("no-such-host".into());
        }),
        ("jump through itself", IssueCode::JumpSelf, |i| {
            let lab = i.hosts.iter_mut().find(|h| h.name == "example-lab").unwrap();
            lab.routes[0].via_host = Some("example-lab".into());
        }),
        ("jump cycle", IssueCode::JumpCycle, |i| {
            add_jump(i, "example-server", "example-lab");
        }),
        ("jump route without viaHost", IssueCode::JumpTargetUnknown, |i| {
            i.hosts.iter_mut().find(|h| h.name == "example-lab").unwrap().routes[0].via_host = None;
        }),
        ("jump route allows wake", IssueCode::JumpWake, |i| {
            i.hosts.iter_mut().find(|h| h.name == "example-lab").unwrap().routes[0].allowed_services =
                vec![AllowedService::Ssh, AllowedService::Wake];
        }),
        ("jump chain deeper than three hops", IssueCode::JumpTooDeep, |i| {
            // example-lab -> example-server -> example-desktop -> example-gated -> example-nas
            add_jump(i, "example-server", "example-desktop");
            add_jump(i, "example-desktop", "example-gated");
            add_jump(i, "example-gated", "example-nas");
        }),
        (
            "viaHost on a route that is not a jump",
            IssueCode::JumpFieldMisplaced,
            |i| {
                i.hosts[0].routes[1].via_host = Some("example-server".into());
            },
        ),
        (
            "usb4 route on a host with no peer link",
            IssueCode::Usb4WithoutPeerLink,
            |i| {
                i.peer_links.clear();
            },
        ),
        ("peer link names an unknown host", IssueCode::InvalidPeerLink, |i| {
            i.peer_links[0].b = "no-such-host".into();
        }),
        (
            "peer link end without a stable USB4 node id",
            IssueCode::InvalidPeerLink,
            |i| {
                i.hosts[1].identity.usb4_node_id = None;
            },
        ),
        ("peer link joins a host to itself", IssueCode::InvalidPeerLink, |i| {
            i.peer_links[0].b = i.peer_links[0].a.clone();
        }),
        ("peer link repeated", IssueCode::InvalidPeerLink, |i| {
            let mut again = i.peer_links[0].clone();
            again.id = "second".into();
            std::mem::swap(&mut again.a, &mut again.b);
            i.peer_links.push(again);
        }),
        ("LAN route that applies away from home", IssueCode::LanRouteAway, |i| {
            i.hosts[0].routes[1].locations = vec![Location::Away];
        }),
        ("LAN route with locations any", IssueCode::LanRouteAway, |i| {
            i.hosts[0].routes[1].locations = vec![Location::Any];
        }),
        ("wsl host without a parent", IssueCode::InvalidHostKind, |i| {
            i.hosts
                .iter_mut()
                .find(|h| h.name == "example-wsl")
                .unwrap()
                .parent_host = None;
        }),
        ("parent host not in the inventory", IssueCode::InvalidHostKind, |i| {
            i.hosts
                .iter_mut()
                .find(|h| h.name == "example-wsl")
                .unwrap()
                .parent_host = Some("ghost".into());
        }),
        ("wslDistro on a baremetal host", IssueCode::InvalidHostKind, |i| {
            i.hosts[0].wsl_distro = Some("Ubuntu-example".into());
        }),
        (
            "rdp-only field on the ssh service",
            IssueCode::ServiceFieldMisplaced,
            |i| {
                i.hosts[0].services.ssh.as_mut().unwrap().username = Some("tester".into());
            },
        ),
        ("malformed https pin", IssueCode::ServiceFieldMisplaced, |i| {
            i.hosts
                .iter_mut()
                .find(|h| h.name == "example-nas")
                .unwrap()
                .services
                .https
                .as_mut()
                .unwrap()
                .pin = Some("sha256:abc".into());
        }),
        ("port 0 in a per-route service override", IssueCode::InvalidPort, |i| {
            let gated = i.hosts.iter_mut().find(|h| h.name == "example-gated").unwrap();
            gated.routes[0].services.as_mut().unwrap().ssh.as_mut().unwrap().ports = vec![0];
        }),
        ("bad Wake-on-LAN broadcast network", IssueCode::InvalidWake, |i| {
            i.hosts[0].wake.as_mut().unwrap().broadcast_cidrs = vec!["192.0.2.0/99".into()];
        }),
        ("bandwidth 0", IssueCode::InvalidBandwidth, |i| {
            i.hosts[1].routes[1].bandwidth_mbps = Some(0);
        }),
        ("port 0", IssueCode::InvalidPort, |i| {
            i.hosts[0].services.ssh.as_mut().unwrap().ports = vec![0];
        }),
        ("service without ports", IssueCode::InvalidPort, |i| {
            i.hosts[0].services.smb.as_mut().unwrap().ports.clear();
        }),
        ("malformed Wake-on-LAN MAC", IssueCode::InvalidMac, |i| {
            i.hosts[0].wake.as_mut().unwrap().macs = vec!["00:00:5E:00:53".into()];
        }),
        ("one address listed for two hosts", IssueCode::DuplicateAddress, |i| {
            i.hosts[1].routes[0].address = i.hosts[0].routes[1].address.clone();
        }),
        (
            "one IPv6 address in two spellings on two hosts",
            IssueCode::DuplicateAddress,
            |i| {
                i.hosts[0].routes[1].address = Some("2001:db8::1".into());
                i.hosts[1].routes[0].address = Some("2001:0DB8:0:0:0:0:0:1".into());
            },
        ),
        ("Wake-on-LAN MAC shared by two hosts", IssueCode::DuplicateMac, |i| {
            i.hosts[1].wake = i.hosts[0].wake.clone();
        }),
        ("malformed host-key fingerprint", IssueCode::InvalidFingerprint, |i| {
            i.hosts[0].identity.host_key_fingerprints = vec!["MD5:aa:bb".into()];
        }),
        ("malformed RDP thumbprint", IssueCode::InvalidIdentity, |i| {
            i.hosts[0].identity.rdp_cert_thumbprint = Some("not-hex".into());
        }),
        ("wrong schema id", IssueCode::SchemaMismatch, |i| {
            i.schema = "pcai.fleet-inventory/2".into();
        }),
        ("no hosts", IssueCode::NoHosts, |i| {
            i.hosts.clear();
        }),
        (
            "default order puts tailnet ahead of the LAN",
            IssueCode::InvalidPolicy,
            |i| {
                i.policy.route_order_default.home = vec![RouteKind::Tailnet, RouteKind::Lan];
            },
        ),
        ("default order repeats a kind", IssueCode::InvalidPolicy, |i| {
            i.policy.route_order_default.home.push(RouteKind::Lan);
        }),
        ("away order lists a LAN kind", IssueCode::InvalidPolicy, |i| {
            i.policy.route_order_default.away.push(RouteKind::Lan);
        }),
        (
            "away order puts a jump host ahead of the tailnet",
            IssueCode::InvalidPolicy,
            |i| {
                i.policy.route_order_default.away = vec![RouteKind::Jump, RouteKind::Tailnet];
            },
        ),
        (
            "home order puts the tailnet ahead of the jump host",
            IssueCode::InvalidPolicy,
            |i| {
                i.policy.route_order_default.home = vec![RouteKind::Tailnet, RouteKind::Jump];
            },
        ),
        (
            "a jump route outranks the tailnet away from home",
            IssueCode::RelayBeforeTailnet,
            |i| {
                add_lab_tailnet(i, 60, vec![Location::Any]);
            },
        ),
        (
            "the tailnet outranks a jump route at home",
            IssueCode::TailnetBeforeLan,
            |i| {
                i.hosts.iter_mut().find(|h| h.name == "example-lab").unwrap().routes[0].locations =
                    vec![Location::Home];
                add_lab_tailnet(i, 40, vec![Location::Any]);
            },
        ),
        ("probe budget out of range", IssueCode::InvalidPolicy, |i| {
            i.policy.probe_budget_ms = 5;
        }),
        ("malformed gateway MAC", IssueCode::InvalidMac, |i| {
            i.policy.location.gateways[0].mac = "zz:00:5E:00:53:01".into();
        }),
    ];
    assert!(
        example().validate().is_empty(),
        "positive control: the example is valid"
    );
    for (why, expected, mutate) in cases {
        let mut inv = example();
        mutate(&mut inv);
        let found = codes(&inv);
        assert!(found.contains(&expected), "{why}: expected {expected:?}, got {found:?}");
    }
}

// Protects: the tailnet rule rejects only a real conflict. Detects: an over-eager check that
// forbids every tailnet-first ordering. Positive controls: an explicit reason is accepted, and a
// tailnet route that applies only away may outrank a LAN route that applies only at home.
#[test]
fn tailnet_ahead_of_lan_is_allowed_only_with_an_override_or_disjoint_locations() {
    let mut inv = example();
    let roamer = inv.hosts.iter_mut().find(|h| h.name == "example-roamer").unwrap();
    assert!(roamer.routes[0].tailnet_first_reason.is_some());
    assert_eq!(codes(&inv), Vec::new(), "the example's explicit override is accepted");

    let mut inv = example();
    let desktop = &mut inv.hosts[0];
    desktop.routes[2].priority = 5;
    desktop.routes[2].locations = vec![Location::Away];
    assert_eq!(
        codes(&inv),
        Vec::new(),
        "away-only tailnet and home-only LAN never compete"
    );

    // Away the direct tailnet comes first, so a tailnet ahead of the jump host and the tunnel is the
    // intended order; limiting the tailnet to home removes the away conflict too.
    let mut inv = example();
    add_lab_tailnet(&mut inv, 20, vec![Location::Any]);
    assert_eq!(
        codes(&inv),
        Vec::new(),
        "tailnet ahead of jump (away 50) and tunnel (away 70)"
    );
    let mut inv = example();
    add_lab_tailnet(&mut inv, 60, vec![Location::Home]);
    assert_eq!(
        codes(&inv),
        Vec::new(),
        "a home-only tailnet never competes with away-only relays"
    );
}

// Protects: an unknown route kind, an unknown field and a wrong type fail at parse time rather
// than being dropped. Detects: `deny_unknown_fields` removed, or an enum gaining a catch-all
// variant. A byte-order mark, which Windows PowerShell writes, must still parse (positive control).
#[test]
fn parse_rejects_unknown_kinds_and_fields_and_accepts_a_bom() {
    let good = std::fs::read_to_string(repo_file("Config/fleet-inventory.example.json")).unwrap();
    assert!(parse_inventory(good.as_bytes()).is_ok());
    let mut bom = b"\xEF\xBB\xBF".to_vec();
    bom.extend_from_slice(good.as_bytes());
    assert!(parse_inventory(&bom).is_ok(), "a UTF-8 BOM must be skipped");

    let bad_kind = good.replacen("\"kind\": \"lan10g\"", "\"kind\": \"carrier-pigeon\"", 1);
    assert_ne!(bad_kind, good, "the replacement must hit");
    let err = parse_inventory(bad_kind.as_bytes()).unwrap_err();
    assert_eq!(err.code, IssueCode::Parse);
    assert!(err.message.contains("carrier-pigeon"), "{}", err.message);

    let bad_field = good.replacen("\"probeBudgetMs\": 500,", "\"probeBudgetMs\": 500, \"surprise\": 1,", 1);
    assert!(parse_inventory(bad_field.as_bytes())
        .unwrap_err()
        .message
        .contains("surprise"));

    let bad_type = good.replacen("\"priority\": 10", "\"priority\": \"first\"", 1);
    assert_eq!(parse_inventory(bad_type.as_bytes()).unwrap_err().code, IssueCode::Parse);
}

// Protects: the loader fails closed on a missing file, a directory and an oversized file.
// Detects: a panic or a silent empty inventory. Needs: a temporary directory.
#[test]
fn load_fails_closed_for_missing_directory_and_oversized_input() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(
        load_inventory(&dir.path().join("absent.json")).unwrap_err().code,
        IssueCode::ReadFailed
    );
    assert_eq!(load_inventory(dir.path()).unwrap_err().code, IssueCode::ReadFailed);
    let big = dir.path().join("big.json");
    std::fs::write(&big, vec![b' '; (super::MAX_INVENTORY_BYTES + 1) as usize]).unwrap();
    let err = load_inventory(&big).unwrap_err();
    assert_eq!(err.code, IssueCode::ReadFailed);
    assert!(err.message.contains("larger than"));
}

// Protects: the retired-host guard matches every spelling an alias or HostKeyAlias can take and
// nothing near them. Detects: a prefix test that is too loose (it would block `sentinel-spark`) or
// too tight (it would let `milly-tb` or `Vigil1.lan...` through).
#[test]
fn retired_names_match_by_first_label_and_suffix() {
    for retired in [
        "asuspro13",
        "ASUSPRO13",
        "vigil1",
        "vigil2.lan.example.invalid",
        "millylaptop1",
        "milly",
        "milly-tb",
        "asuspro13-ts",
        "spark-0060",
        "spark-0060.lan.example.invalid",
    ] {
        assert!(is_retired_name(retired), "{retired} must be retired");
    }
    for fine in [
        "sentinel-spark",
        "millyton",
        "example-desktop",
        "vigil-system",
        "spark",
        "vigil10",
        "example-milly",
    ] {
        assert!(!is_retired_name(fine), "{fine} must not be retired");
    }
}

// Protects: name and MAC syntax checks. Detects: accepting an empty label, a trailing hyphen or an
// all-numeric last label (a mistyped IPv4 address), and normalisation that mixes separators.
#[test]
fn name_and_mac_syntax() {
    for ok in [
        "example-desktop",
        "a.b.example.invalid",
        "x_y.example.invalid",
        "example.invalid.",
    ] {
        assert!(is_valid_dns_name(ok), "{ok}");
    }
    for bad in [
        "",
        ".",
        "a..b",
        "-a",
        "a-",
        "a b",
        "192.0.2.300",
        "example.123",
        &"a".repeat(64),
    ] {
        assert!(!is_valid_dns_name(bad), "{bad}");
    }
    assert_eq!(normalize_mac("00:00:5e:00:53:0a").as_deref(), Some("00:00:5E:00:53:0A"));
    assert_eq!(normalize_mac("00-00-5E-00-53-0A").as_deref(), Some("00:00:5E:00:53:0A"));
    assert_eq!(normalize_mac("00:00:5E:00:53:0"), None);
    assert_eq!(normalize_mac("00:00:5E:00:53:0A:0B"), None);
}

fn import(prefer: Option<Source>) -> ImportOutcome {
    import_files(
        &fixture("fleet-paths.synthetic.json"),
        &fixture("thunderbolt-peers.synthetic.json"),
        prefer,
    )
}

fn conflict_set(outcome: &ImportOutcome) -> Vec<(String, ConflictKind)> {
    outcome.conflicts.iter().map(|c| (c.host.clone(), c.kind)).collect()
}

// Protects: the importer reports EVERY disagreement between the two files and picks no side on its
// own. Detects: a merge that silently takes one file's address. The fixtures hold four known
// disagreements (LAN set via an alias match, tailnet address, SSH port, `lan: []` against a real
// address) and one agreeing host, which must produce none (positive control). Without --prefer
// nothing may be produced.
#[test]
fn import_reports_every_conflict_and_writes_nothing_without_a_preference() {
    let outcome = import(None);
    let mut found = conflict_set(&outcome);
    found.sort_by(|a, b| a.0.cmp(&b.0).then(format!("{:?}", a.1).cmp(&format!("{:?}", b.1))));
    assert_eq!(
        found,
        vec![
            ("example-gated".to_string(), ConflictKind::SshPort),
            ("example-gated".to_string(), ConflictKind::TailnetAddress),
            ("example-roamer".to_string(), ConflictKind::LanAddress),
            ("example-server".to_string(), ConflictKind::LanAddress),
        ]
    );
    assert!(outcome.conflicts.iter().all(|c| c.resolution.is_none()));
    assert!(
        outcome.inventory.is_none(),
        "an unresolved conflict must not yield an inventory"
    );
    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
    assert!(
        !outcome.conflicts.iter().any(|c| c.host == "example-desktop"),
        "agreeing host has no conflict"
    );
    let lan = outcome.conflicts.iter().find(|c| c.host == "example-server").unwrap();
    assert_eq!(lan.fleet_paths, vec!["192.0.2.20"]);
    assert_eq!(lan.thunderbolt_peers, vec!["198.51.100.20"]);
}

fn route_address(inv: &Inventory, host: &str, kind: RouteKind) -> Vec<String> {
    inv.find_host(host)
        .unwrap()
        .routes
        .iter()
        .filter(|r| r.kind == kind)
        .filter_map(|r| r.address.clone())
        .collect()
}

// Protects: --prefer decides every conflict the same way and records it. Detects: a preference that
// is ignored for one kind of conflict, or a resolution missing from the report. Also checks the
// merged result is itself a valid inventory, that alias matching joined `example-srv` to
// `example-server`, that the fleet-paths name wins as canonical, and that one-source hosts are noted.
#[test]
fn import_prefer_resolves_each_conflict_and_yields_a_valid_inventory() {
    let fp = import(Some(Source::FleetPaths));
    let inv = fp.inventory.as_ref().expect("fleet-paths preferred");
    assert_eq!(inv.validate(), Vec::new());
    assert!(fp.conflicts.iter().all(|c| c.resolution == Some(Source::FleetPaths)));
    assert_eq!(route_address(inv, "example-server", RouteKind::Lan), vec!["192.0.2.20"]);
    assert!(
        route_address(inv, "example-roamer", RouteKind::Lan).is_empty(),
        "lan: [] is honoured"
    );
    assert_eq!(
        route_address(inv, "example-gated", RouteKind::Tailnet),
        vec!["example-gated.tailnet.example.invalid"]
    );
    assert_eq!(
        inv.find_host("example-gated")
            .unwrap()
            .services
            .ssh
            .as_ref()
            .unwrap()
            .ports,
        vec![31415, 22]
    );
    let server = inv.find_host("example-server").unwrap();
    assert_eq!(server.name, "example-server");
    assert!(server.aliases.iter().any(|a| a == "example-srv"));
    assert_eq!(server.user.as_deref(), Some("tester"));
    assert!(
        server.services.winrm.is_none(),
        "a Linux host gets no WinRM port from the registry default"
    );
    assert_eq!(
        inv.find_host("example-desktop")
            .unwrap()
            .services
            .winrm
            .as_ref()
            .unwrap()
            .ports,
        vec![5985]
    );
    assert!(fp.notes.iter().any(|n| n.host == "example-nas"), "{:?}", fp.notes);
    assert!(
        fp.notes
            .iter()
            .any(|n| n.host == "example-tb-only" && n.message.starts_with("skipped")),
        "a host with no derivable route is skipped with a note, not imported empty: {:?}",
        fp.notes
    );
    assert!(inv.find_host("example-tb-only").is_none());

    // USB4: only the routed-p2p link between two known hosts becomes a peer link and a usb4 route.
    assert_eq!(
        inv.peer_links.len(),
        1,
        "two entries for one pair make one link: {:?}",
        inv.peer_links
    );
    let link = &inv.peer_links[0];
    let mut ends = [link.a.as_str(), link.b.as_str()];
    ends.sort_unstable();
    assert_eq!(ends, ["example-desktop", "example-server"]);
    for host in &inv.hosts {
        let has_usb4 = host.routes.iter().any(|r| r.kind == RouteKind::Usb4);
        assert_eq!(has_usb4, ends.contains(&host.name.as_str()), "{}", host.name);
    }
    assert!(
        fp.notes.iter().any(|n| n.host == "example-to-nowhere"),
        "a link to an unknown host is noted"
    );

    let tb = import(Some(Source::ThunderboltPeers));
    let inv = tb.inventory.as_ref().expect("thunderbolt-peers preferred");
    assert_eq!(inv.validate(), Vec::new());
    assert_eq!(
        route_address(inv, "example-server", RouteKind::Lan),
        vec!["198.51.100.20"]
    );
    assert_eq!(route_address(inv, "example-roamer", RouteKind::Lan), vec!["192.0.2.52"]);
    assert_eq!(
        route_address(inv, "example-gated", RouteKind::Tailnet),
        vec!["100.127.254.9"]
    );
    assert_eq!(
        inv.find_host("example-gated")
            .unwrap()
            .services
            .ssh
            .as_ref()
            .unwrap()
            .ports,
        vec![2222]
    );
}

// Protects: structure the importer must carry over: gateways (MAC normalised), the tailnet kept
// as a fallback ranked after every LAN route, service restrictions and the USB4 node id.
// Detects: a priority scheme that would put the tailnet ahead of the LAN, which validation would
// also catch, and a dropped `via` list.
#[test]
fn import_preserves_gateways_priorities_services_and_node_ids() {
    let outcome = import(Some(Source::FleetPaths));
    let inv = outcome.inventory.unwrap();
    let gw = &inv.policy.location.gateways[0];
    assert_eq!(gw.mac, "00:00:5E:00:53:01", "hyphen MACs are normalised to colons");
    let gated = inv.find_host("example-gated").unwrap();
    let mut by_priority: Vec<_> = gated.routes.iter().collect();
    by_priority.sort_by_key(|r| r.priority);
    assert_eq!(by_priority.last().unwrap().kind, RouteKind::Tailnet);
    assert_eq!(gated.services.agentbus.as_ref().unwrap().via, vec![RouteKind::Tailnet]);
    assert_eq!(gated.identity.usb4_node_id.as_deref(), Some("10"));
    assert!(gated
        .routes
        .iter()
        .any(|r| r.notes.as_deref() == Some("preferredLan in fleet-paths")));
}

fn write(dir: &Path, name: &str, text: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path
}

// Protects: an ambiguous name match is a conflict that --prefer can never resolve. Detects: a
// merge that attaches one thunderbolt-peers entry to the wrong fleet-paths host. Here two peers both
// answer to `example-desktop`.
#[test]
fn import_ambiguous_match_is_never_resolved_by_preference() {
    let dir = tempfile::tempdir().unwrap();
    let tb_text = std::fs::read_to_string(fixture("thunderbolt-peers.synthetic.json"))
        .unwrap()
        .replace("\r\n", "\n");
    let doubled = tb_text.replacen(
        "\"name\": \"example-tb-only\",\n      \"aliases\": []",
        "\"name\": \"example-tb-only\",\n      \"aliases\": [\"example-desktop\"]",
        1,
    );
    assert_ne!(doubled, tb_text);
    let tb = write(dir.path(), "tb.json", &doubled);
    let outcome = import_files(&fixture("fleet-paths.synthetic.json"), &tb, Some(Source::FleetPaths));
    let ambiguous: Vec<_> = outcome
        .conflicts
        .iter()
        .filter(|c| c.kind == ConflictKind::AmbiguousHostMatch)
        .collect();
    assert!(
        !ambiguous.is_empty(),
        "the doubled name must be reported: {:?}",
        outcome.conflicts
    );
    assert!(
        ambiguous.iter().all(|c| c.resolution.is_none()),
        "--prefer cannot resolve ambiguity"
    );
    assert!(outcome.inventory.is_none(), "{:?}", outcome.conflicts);
}

// Protects: retired hosts in EITHER input stop the import with nothing produced. Detects: a retired
// name slipping through as an alias, a tbHostAlias or a fleet-paths key. Positive control: the
// untouched fixtures import.
#[test]
fn import_refuses_retired_hosts_in_either_input() {
    let dir = tempfile::tempdir().unwrap();
    let fp_text = std::fs::read_to_string(fixture("fleet-paths.synthetic.json")).unwrap();
    let tb_text = std::fs::read_to_string(fixture("thunderbolt-peers.synthetic.json"))
        .unwrap()
        .replace("\r\n", "\n");
    assert!(import(Some(Source::FleetPaths)).inventory.is_some(), "positive control");

    let fp_bad = write(dir.path(), "fp.json", &fp_text.replace("example-nas", "asuspro13"));
    let outcome = import_files(
        &fp_bad,
        &fixture("thunderbolt-peers.synthetic.json"),
        Some(Source::FleetPaths),
    );
    assert!(outcome.inventory.is_none());
    assert_eq!(outcome.refused.len(), 1);
    assert_eq!(outcome.refused[0].source, Source::FleetPaths);

    let tb_bad = write(
        dir.path(),
        "tb.json",
        &tb_text.replace("example-tb-only-tb", "milly-tb"),
    );
    let outcome = import_files(
        &fixture("fleet-paths.synthetic.json"),
        &tb_bad,
        Some(Source::FleetPaths),
    );
    assert!(outcome.inventory.is_none());
    assert_eq!(outcome.refused[0].source, Source::ThunderboltPeers);

    let spark_text = tb_text.replacen("\"desk\"", "\"spark-0060\"", 1);
    assert_ne!(spark_text, tb_text, "the replacement must hit");
    let spark = write(dir.path(), "tb2.json", &spark_text);
    let outcome = import_files(&fixture("fleet-paths.synthetic.json"), &spark, None);
    assert!(outcome.inventory.is_none());
    assert!(!outcome.refused.is_empty());
}

// Protects: an input that is not the expected schema or is unreadable is an error, not an empty
// merge. Detects: treating `{}` as a valid fleet-paths file.
#[test]
fn import_rejects_wrong_schema_and_unreadable_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let wrong = write(dir.path(), "fp.json", r#"{"schema":"pcai.fleet-paths/9","hosts":{}}"#);
    let outcome = import_files(
        &wrong,
        &fixture("thunderbolt-peers.synthetic.json"),
        Some(Source::FleetPaths),
    );
    assert!(outcome.inventory.is_none());
    assert_eq!(outcome.errors[0].code, IssueCode::SchemaMismatch);

    let outcome = import_files(
        &dir.path().join("absent.json"),
        &fixture("thunderbolt-peers.synthetic.json"),
        None,
    );
    assert_eq!(outcome.errors[0].code, IssueCode::ReadFailed);
}

// ---------------------------------------------------------------------------------------------------
// Address hygiene: no real fleet value in tracked files.

/// What a scan found in one text: out-of-range IPv4 literals, MACs, and \`SHA256:\` fingerprints.
#[derive(Debug, Default, PartialEq, Eq, Clone, Copy)]
struct Offences {
    ipv4: usize,
    mac: usize,
    fingerprint: usize,
}

/// Addresses that identify nothing on the fleet: the RFC 5737 documentation ranges, the stand-in tailnet
/// range 100.127.254.0/24 (RFC 5737 has no CGNAT block and no real node uses it), and, unless \`strict\`,
/// loopback, the unspecified address, netmasks, link-local autoconfiguration and the RFC 2544 benchmark range.
fn ipv4_allowed(o: [u8; 4], strict: bool) -> bool {
    let documentation = (o[0] == 192 && o[1] == 0 && o[2] == 2)
        || (o[0] == 198 && o[1] == 51 && o[2] == 100)
        || (o[0] == 203 && o[1] == 0 && o[2] == 113)
        || (o[0] == 100 && o[1] == 127 && o[2] == 254);
    let generic = o[0] == 127
        || o == [0, 0, 0, 0]
        || o[0] == 255
        || (o[0] == 169 && o[1] == 254)
        || (o[0] == 198 && (o[1] == 18 || o[1] == 19));
    documentation || (!strict && generic)
}

/// MAC prefixes that identify no hardware: the RFC 7042 documentation block and, unless \`strict\`,
/// locally administered \`02-00-00\`, broadcast and an obvious \`AA-BB-CC\` placeholder.
fn mac_allowed(mac: &str, strict: bool) -> bool {
    let upper = mac.to_ascii_uppercase().replace('-', ":");
    upper.starts_with("00:00:5E:00:53:")
        || (!strict
            && (upper.starts_with("02:00:00:") || upper == "FF:FF:FF:FF:FF:FF" || upper.starts_with("AA:BB:CC:")))
}

fn scan(text: &str, strict: bool) -> Offences {
    let mut found = Offences::default();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let boundary = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'.');
        if bytes[i].is_ascii_digit() && boundary {
            let end = text[i..]
                .find(|c: char| !(c.is_ascii_digit() || c == '.'))
                .map_or(text.len(), |n| i + n);
            let token = text[i..end].trim_end_matches('.');
            if let Ok(addr) = token.parse::<std::net::Ipv4Addr>() {
                if !ipv4_allowed(addr.octets(), strict) {
                    found.ipv4 += 1;
                }
            }
            i = end.max(i + 1);
        } else {
            i += 1;
        }
    }
    for window in bytes.windows(17) {
        if let Ok(w) = std::str::from_utf8(window) {
            if normalize_mac(w).is_some() && !mac_allowed(w, strict) {
                found.mac += 1;
            }
        }
    }
    for part in text.split("SHA256:").skip(1) {
        let fp: String = part.chars().take(43).collect();
        if fp.chars().any(|c| c != 'A') {
            found.fingerprint += 1;
        }
    }
    found
}

// Protects: the repository holds no real fleet values in the files this change ships. Detects: a real
// address, MAC or fingerprint pasted into the example or the importer fixtures. Allowed: RFC 5737
// documentation IPv4, 100.127.254.0/24 stand-ins, the example MAC prefix 00:00:5E:00:53 and
// \`example.invalid\` names. The scan has a positive control built from made-up values (never copied from a
// private file): it must flag an address, a MAC and a fingerprint outside those ranges.
#[test]
fn committed_synthetic_files_contain_only_documentation_values() {
    let control = "gateway 10.99.88.77 mac AC-DE-48-12-34-56 and SHA256:abcdefghijklmnopqrstuvwxyz0123456789ABCDEFG";
    assert_eq!(
        scan(control, true),
        Offences {
            ipv4: 1,
            mac: 1,
            fingerprint: 1
        },
        "the scan must catch a real-looking address, MAC and fingerprint"
    );
    for rel in [
        "Config/fleet-inventory.example.json",
        "Native/pcai_core/pcai_tb_cli/tests/fixtures/fleet-inventory/fleet-paths.synthetic.json",
        "Native/pcai_core/pcai_tb_cli/tests/fixtures/fleet-inventory/thunderbolt-peers.synthetic.json",
        "Native/pcai_core/pcai_tb_cli/tests/fixtures/fleet-inventory/headscale-nodes.synthetic.yml",
    ] {
        let text = std::fs::read_to_string(repo_file(rel)).unwrap();
        assert_eq!(scan(&text, true), Offences::default(), "{rel}");
        for retired in ["asuspro13", "vigil1", "vigil2", "milly", "spark-"] {
            assert!(
                !text.to_ascii_lowercase().contains(retired),
                "{rel} mentions retired host {retired}"
            );
        }
    }
}

fn crate_files(dir: &Path, root: &Path, out: &mut Vec<(String, PathBuf)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if path.is_dir() {
            if name != "target" && !name.starts_with('.') {
                crate_files(&path, root, out);
            }
        } else if matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("rs" | "json" | "md" | "toml" | "yml" | "yaml" | "txt")
        ) {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, path));
        }
    }
}

/// Parses \`tests/address-allowlist.txt\`: \`<path> <ipv4> <mac> <fingerprint>\` per line, \`#\` comments.
fn read_allowlist() -> std::collections::BTreeMap<String, Offences> {
    let text = std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/address-allowlist.txt"))
        .unwrap_or_default();
    let mut map = std::collections::BTreeMap::new();
    for line in text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        let parts: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(
            parts.len(),
            4,
            "allowlist line must be '<path> <ipv4> <mac> <fingerprint>': {line}"
        );
        let n = |s: &str| {
            s.parse::<usize>()
                .unwrap_or_else(|_| panic!("not a count: {s} in {line}"))
        };
        map.insert(
            parts[0].to_string(),
            Offences {
                ipv4: n(parts[1]),
                mac: n(parts[2]),
                fingerprint: n(parts[3]),
            },
        );
    }
    map
}

// Protects: nobody hardcodes a real-looking LAN address, MAC or host-key fingerprint in this crate
// (sources, tests, fixtures, docs). Real values belong in local config (--inventory, PCAI_FLEET_INVENTORY,
// the per-OS default path), never in the repository. Detects: a new out-of-range IPv4 literal, MAC or
// SHA256 fingerprint in any file. The older code and tests already contain some; they are recorded as
// per-file counts in tests/address-allowlist.txt (counts, not values, so the allowlist does not repeat
// them). A file may not exceed its count, and a count that is too high also fails, so removing a
// literal forces the allowlist down. A follow-up change removes the legacy entries one concern at a time.
// Needs: the crate directory. Breadcrumb: tests/address-allowlist.txt, ipv4_allowed, mac_allowed.
#[test]
fn crate_files_hold_no_unlisted_real_looking_addresses() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    crate_files(&root, &root, &mut files);
    assert!(
        files.len() > 40,
        "the walk must find the crate's files, found {}",
        files.len()
    );
    let allow = read_allowlist();
    let mut problems = Vec::new();
    let mut suggestion = String::new();
    for (rel, path) in &files {
        if rel == "tests/address-allowlist.txt" {
            continue;
        }
        let found = scan(&std::fs::read_to_string(path).unwrap_or_default(), false);
        if found != Offences::default() {
            suggestion.push_str(&format!("{rel} {} {} {}\n", found.ipv4, found.mac, found.fingerprint));
        }
        let allowed = allow.get(rel).copied().unwrap_or_default();
        if found != allowed {
            problems.push(format!("{rel}: found {found:?}, allowlist {allowed:?}"));
        }
    }
    for rel in allow.keys() {
        if !files.iter().any(|(f, _)| f == rel) {
            problems.push(format!("{rel}: allowlisted but not a crate file"));
        }
    }
    assert!(
        problems.is_empty(),
        "unlisted or stale address findings (real values never belong in the repository; use documentation \
         ranges, or update tests/address-allowlist.txt only for a reviewed reason):\n{}\n--- current counts:\n{suggestion}",
        problems.join("\n")
    );
}

// Protects: the scanner the crate-wide test relies on cannot pass vacuously. Positive controls: a real-looking
// private address and MAC in an otherwise clean text are counted; documentation and generic values are not.
#[test]
fn address_scanner_counts_what_it_should() {
    assert_eq!(
        scan("a 10.99.88.77 b 172.20.1.1 c 192.0.2.7", false),
        Offences {
            ipv4: 2,
            mac: 0,
            fingerprint: 0
        }
    );
    assert_eq!(
        scan(
            "127.0.0.1 0.0.0.0 255.255.255.0 169.254.1.1 198.18.0.1 198.51.100.9 100.127.254.4",
            false
        ),
        Offences::default()
    );
    assert_eq!(
        scan("100.127.254.4 127.0.0.1", true),
        Offences {
            ipv4: 1,
            mac: 0,
            fingerprint: 0
        }
    );
    assert_eq!(
        scan("v1.2.3.4.5 1.2.3 ver10.1.2.3", false).ipv4,
        0,
        "version-like and partial tokens are not addresses"
    );
    assert_eq!(
        scan("AC-DE-48-12-34-56 00:00:5E:00:53:01 02-00-00-0B-00-19", false).mac,
        1
    );
}

// Protects: an address that thunderbolt-peers gives to one host and fleet-paths to another is named
// in the report as its own conflict, in addition to the two per-host LAN differences. Detects: the
// importer showing only "the sets differ" and hiding that one host's address belongs to another.
// The fixture edit gives example-srv the address fleet-paths assigns to example-desktop.
#[test]
fn import_names_an_address_claimed_by_another_host() {
    let dir = tempfile::tempdir().unwrap();
    let tb_text = std::fs::read_to_string(fixture("thunderbolt-peers.synthetic.json")).unwrap();
    let swapped = tb_text.replacen("\"198.51.100.20\"", "\"192.0.2.10\"", 1);
    assert_ne!(swapped, tb_text);
    let tb = write(dir.path(), "tb.json", &swapped);
    let outcome = import_files(&fixture("fleet-paths.synthetic.json"), &tb, Some(Source::FleetPaths));
    let owner = outcome
        .conflicts
        .iter()
        .find(|c| c.kind == ConflictKind::AddressOwner)
        .unwrap_or_else(|| panic!("no address-owner conflict in {:?}", outcome.conflicts));
    assert_eq!(owner.host, "example-server");
    assert_eq!(owner.fleet_paths, vec!["example-desktop"]);
    assert_eq!(owner.thunderbolt_peers, vec!["192.0.2.10"]);
    let inv = outcome
        .inventory
        .expect("fleet-paths preferred, so example-server keeps its own address");
    assert_eq!(
        route_address(&inv, "example-server", RouteKind::Lan),
        vec!["192.0.2.20"]
    );
    assert!(
        import(None)
            .conflicts
            .iter()
            .all(|c| c.kind != ConflictKind::AddressOwner),
        "positive control: the unedited fixtures have no cross-host claim"
    );
}

// Protects: the inventory file is found as the owner decided and never from built-in data. Order: the
// flag, then PCAI_FLEET_INVENTORY, then the first per-OS default that exists; with none, an error that
// lists every place searched. Detects: a changed precedence, a missing Windows or XDG default, and any
// fallback to compiled-in host data. Uses injected environment and file-system lookups, so it never
// touches the process environment.
#[test]
fn inventory_path_resolution_order() {
    let env_with = |pairs: &'static [(&'static str, &'static str)]| {
        move |k: &str| {
            pairs
                .iter()
                .find(|(key, _)| *key == k)
                .map(|(_, v)| std::ffi::OsString::from(*v))
        }
    };
    let nothing_exists = |_: &Path| false;

    let env = env_with(&[("HOME", "/h"), (INVENTORY_ENV, "/from/env.json")]);
    assert_eq!(
        resolve_inventory_path(Some(Path::new("/flag.json")), false, &env, &nothing_exists).unwrap(),
        PathBuf::from("/flag.json"),
        "the flag wins over the environment"
    );
    assert_eq!(
        resolve_inventory_path(None, false, &env, &nothing_exists).unwrap(),
        PathBuf::from("/from/env.json"),
        "the environment wins over the defaults"
    );

    let windows = env_with(&[("USERPROFILE", "C:/u"), ("LOCALAPPDATA", "C:/u/AppData/Local")]);
    let candidates = default_inventory_candidates(true, &windows);
    assert_eq!(candidates.len(), 2);
    assert!(candidates[0].ends_with("PC-AI/fleet-inventory.json"), "{candidates:?}");
    assert!(
        candidates[1].ends_with(".machine/fleet-inventory.json"),
        "{candidates:?}"
    );
    let second_only = |p: &Path| p.ends_with(".machine/fleet-inventory.json");
    assert!(resolve_inventory_path(None, true, &windows, &second_only)
        .unwrap()
        .ends_with(".machine/fleet-inventory.json"));

    let xdg = env_with(&[("HOME", "/h"), ("XDG_CONFIG_HOME", "/x")]);
    assert_eq!(
        default_inventory_candidates(false, &xdg)[0],
        PathBuf::from("/x/pcai/fleet-inventory.json")
    );
    let no_xdg = env_with(&[("HOME", "/h")]);
    assert_eq!(
        default_inventory_candidates(false, &no_xdg)[0],
        PathBuf::from("/h/.config/pcai/fleet-inventory.json")
    );

    let err = resolve_inventory_path(None, false, &no_xdg, &nothing_exists).unwrap_err();
    assert!(err.contains(INVENTORY_ENV), "{err}");
    assert!(
        err.replace('\\', "/").contains(".config/pcai/fleet-inventory.json"),
        "{err}"
    );
    let err = resolve_inventory_path(None, false, &env_with(&[]), &nothing_exists).unwrap_err();
    assert!(
        err.contains("no home directory"),
        "no home and nothing set is an error, not a default: {err}"
    );
}

// Protects: tailnet names are cross-checked against headscale-ops nodes.yml instead of being retyped.
// Detects: a tailnet name the tailnet does not know, a node nobody accounts for, and a host that has a
// node but no tailnet route. Positive control: the example inventory and the synthetic nodes file agree,
// including a node whose own name differs from the inventory name (matched through its tailnet name).
#[test]
fn headscale_cross_check_reports_each_kind_of_mismatch() {
    use super::headscale::{cross_check, parse_nodes};
    let nodes_text = std::fs::read_to_string(fixture("headscale-nodes.synthetic.yml")).unwrap();
    let nodes = parse_nodes(&nodes_text).unwrap();
    assert_eq!(nodes.len(), 5);
    assert!(nodes.iter().any(|n| n.name == "nas-example-node"));
    assert_eq!(cross_check(&example(), &nodes), Vec::new(), "positive control");

    let mut renamed = example();
    renamed.hosts[0].routes[2].address = Some("example-desktop.tailnet.example.test".into());
    let codes: Vec<_> = cross_check(&renamed, &nodes).into_iter().map(|i| i.code).collect();
    assert!(codes.contains(&IssueCode::TailnetNameUnknown), "{codes:?}");
    let mut with_ghost = nodes.clone();
    with_ghost.push(super::headscale::Node {
        name: "ghost".into(),
        tailnet_name: "ghost.tailnet.example.invalid".into(),
    });
    let codes: Vec<_> = cross_check(&example(), &with_ghost)
        .into_iter()
        .map(|i| i.code)
        .collect();
    assert_eq!(
        codes,
        vec![IssueCode::TailnetNodeUnmatched],
        "a node nobody accounts for"
    );

    let mut no_route = example();
    no_route.hosts[0].routes.retain(|r| r.kind != RouteKind::Tailnet);
    let codes: Vec<_> = cross_check(&no_route, &nodes).into_iter().map(|i| i.code).collect();
    assert!(codes.contains(&IssueCode::TailnetRouteMissing), "{codes:?}");

    assert!(parse_nodes("hosts:\n  - name: a\n").is_err(), "no nodes: key");
    assert!(
        parse_nodes("nodes:\n  - name: a\n    role: operator\n").is_err(),
        "node without tailnet_name"
    );
}

// Protects: legacy fleet-paths `via` values import. Test-FleetPath.ps1 accepts `magicdns` as a service
// restriction and its tests exercise it, so a valid pcai.fleet-paths/1 file with `via: ["magicdns"]` or
// `["tailnet", "magicdns"]` must produce an inventory, with `magicdns` read as the tailnet and the
// result de-duplicated. Detects: an import that drops `magicdns` with a parse error and emits nothing.
// Positive control: an unknown value (`carrier-pigeon`) is still an error, so the mapping is not a
// blanket accept. Uses the synthetic fixtures only.
#[test]
fn import_reads_legacy_magicdns_service_restrictions_as_the_tailnet() {
    let dir = tempfile::tempdir().unwrap();
    let fp_text = std::fs::read_to_string(fixture("fleet-paths.synthetic.json"))
        .unwrap()
        .replace("\r\n", "\n");
    let original = "\"via\": [\"tailnet\"]";
    assert!(fp_text.contains(original), "the fixture must carry the restriction");
    for (via, label) in [
        ("\"via\": [\"magicdns\"]", "magicdns alone"),
        ("\"via\": [\"tailnet\", \"magicdns\"]", "tailnet and magicdns"),
        ("\"via\": [\"MagicDNS\", \"tailnet\"]", "mixed case"),
    ] {
        let fp = write(dir.path(), "fp.json", &fp_text.replace(original, via));
        let outcome = import_files(
            &fp,
            &fixture("thunderbolt-peers.synthetic.json"),
            Some(Source::FleetPaths),
        );
        assert!(outcome.errors.is_empty(), "{label}: {:?}", outcome.errors);
        let inv = outcome.inventory.unwrap_or_else(|| panic!("{label}: no inventory"));
        assert_eq!(
            inv.find_host("example-gated")
                .unwrap()
                .services
                .agentbus
                .as_ref()
                .unwrap()
                .via,
            vec![RouteKind::Tailnet],
            "{label}"
        );
    }
    let fp = write(
        dir.path(),
        "fp.json",
        &fp_text.replace(original, "\"via\": [\"carrier-pigeon\"]"),
    );
    let outcome = import_files(
        &fp,
        &fixture("thunderbolt-peers.synthetic.json"),
        Some(Source::FleetPaths),
    );
    assert!(outcome.inventory.is_none(), "an unknown restriction must still fail");
    assert!(
        outcome.errors.iter().any(|e| e.message.contains("via")),
        "{:?}",
        outcome.errors
    );
}

// Protects: address ownership compares addresses, not spellings. The same IPv6 address written as
// `2001:db8::1` and `2001:0DB8:0:0:0:0:0:1` is one address, so the second host is a duplicate. Detects: a
// string comparison that lets one machine be listed under two hosts. Positive control: two different
// addresses do not collide.
#[test]
fn duplicate_address_check_canonicalizes_ip_literals() {
    let mut inv = example();
    inv.hosts[0].routes[1].address = Some("2001:db8::1".into());
    inv.hosts[1].routes[0].address = Some("2001:db8::2".into());
    assert!(
        !codes(&inv).contains(&IssueCode::DuplicateAddress),
        "different addresses"
    );
    inv.hosts[1].routes[0].address = Some("2001:0DB8:0:0:0:0:0:1".into());
    assert!(
        codes(&inv).contains(&IssueCode::DuplicateAddress),
        "same address, other spelling"
    );
    inv.hosts[1].routes[0].address = Some("2001:db8:0::1".into());
    assert!(
        codes(&inv).contains(&IssueCode::DuplicateAddress),
        "same address, zero compression"
    );
    // Host names still compare case-insensitively.
    inv.hosts[0].routes[1].address = Some("Shared.Example.Invalid".into());
    inv.hosts[1].routes[0].address = Some("shared.example.invalid".into());
    assert!(
        codes(&inv).contains(&IssueCode::DuplicateAddress),
        "names compare ignoring case"
    );
}
