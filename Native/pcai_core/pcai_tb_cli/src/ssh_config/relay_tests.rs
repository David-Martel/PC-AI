//! Controls for the `--via` relays and the fleet identity in `pcai-tb ssh-config`. Review register:
//! tests/ssh-resolver-review.json.
//!
//! Synthetic only: `example-*` names and documentation-range addresses.

use super::*;
use crate::fabric_routes::{Hop, HopSource, RankedRoute, TargetRoutes};
use crate::inventory::Location;

fn peer(name: &str) -> PeerRegistryEntry {
    PeerRegistryEntry {
        name: name.to_string(),
        aliases: Vec::new(),
        os_family: Some("windows".into()),
        node_id_hex: None,
        short_link_local: None,
        short_ula: None,
        tb_host_alias: None,
        ssh_port: Some(22),
        ssh_user: Some("example".into()),
        win_rm_port: None,
        lan_addresses: vec!["192.0.2.10".into()],
        default_shares: Vec::new(),
        host_key_alias: None,
        paths: None,
    }
}

fn hop(from: &str, to: &str, kind: RouteKind) -> Hop {
    Hop {
        from: from.to_string(),
        to: to.to_string(),
        kind,
        address: None,
        port: None,
        source: HopSource::InventoryRoute,
    }
}

fn relay(rank: usize, via: &str, second: RouteKind, status: RouteStatus, verified: bool) -> RankedRoute {
    RankedRoute {
        rank,
        class: "relay".to_string(),
        via: Some(via.to_string()),
        hops: vec![
            hop("example-origin", via, RouteKind::Lan),
            hop(via, "example-target", second),
        ],
        status,
        verified,
        reason: None,
    }
}

/// A verified relay route whose first hop is of `kind`.
fn first_hop(rank: usize, via: &str, kind: RouteKind) -> RankedRoute {
    let mut route = relay(rank, via, RouteKind::Usb4, RouteStatus::Viable, true);
    if let Some(first) = route.hops.first_mut() {
        first.kind = kind;
    }
    route
}

fn direct(rank: usize, kind: RouteKind) -> RankedRoute {
    RankedRoute {
        rank,
        class: "lan".to_string(),
        via: None,
        hops: vec![hop("example-origin", "example-target", kind)],
        status: RouteStatus::Viable,
        verified: true,
        reason: None,
    }
}

fn report(routes: Vec<RankedRoute>) -> RoutesReport {
    RoutesReport {
        schema: "pcai.fabric-routes/1",
        origin: "example-origin".to_string(),
        location: Location::Home,
        targets: vec![TargetRoutes {
            host: "example-target".to_string(),
            host_key_alias: "example-target".to_string(),
            selected: Some(1),
            routes,
        }],
        link_drift: Vec::new(),
    }
}

fn fleet() -> Vec<PeerRegistryEntry> {
    [
        "example-target",
        "example-relay-a",
        "example-relay-b",
        "example-relay-c",
    ]
    .into_iter()
    .map(peer)
    .collect()
}

fn options(relays: RelayMap, identity: Option<&str>) -> RenderOptions {
    RenderOptions {
        pcai_tb: PathBuf::from("C:/example/bin/pcai-tb.exe"),
        known_hosts: PathBuf::from("C:/example/.ssh/known_hosts"),
        connect_timeout_s: 60,
        lan_domain: "lan.example.test".into(),
        registry_path: if cfg!(windows) {
            "C:/example/thunderbolt-peers.json"
        } else {
            "/example/thunderbolt-peers.json"
        }
        .into(),
        skip_host: Some("example-origin".into()),
        relays,
        relay_source: Some("Relays (--via): example note".into()),
        identity_file: identity.map(PathBuf::from),
    }
}

// Protects: a host's relays are the relay routes `fabric routes` ranks viable AND verified, in
// rank order, one per relay host, capped, with the second hop's class (`:usb4` or `:lan`). A
// route that is unverified, link-down, through a host the registry does not know, or with either hop
// other than USB4 or `lan` (tailnet, `lan10g`: verified at an address the ProxyCommand does not dial) is
// left out. Detects: a fragment that dials relays nobody has seen
// work (each costs its 15 s relay budget before the tailnet), or that names a relay ssh has no
// alias for. Positive control: the verified USB4 and LAN relays are both present, in rank order.
// Needs: nothing. Breadcrumb: relays_from_routes.
#[test]
fn relays_are_the_verified_viable_relay_routes_in_rank_order() {
    let routes = vec![
        direct(1, RouteKind::Usb4),
        relay(2, "example-relay-a", RouteKind::Usb4, RouteStatus::Viable, true),
        relay(3, "example-relay-b", RouteKind::Lan, RouteStatus::Viable, false),
        relay(4, "example-relay-c", RouteKind::Usb4, RouteStatus::LinkDown, true),
        relay(5, "example-unknown", RouteKind::Usb4, RouteStatus::Viable, true),
        relay(6, "example-relay-a", RouteKind::Lan, RouteStatus::Viable, true),
        relay(7, "example-relay-b", RouteKind::Tailnet, RouteStatus::Viable, true),
        relay(8, "example-relay-c", RouteKind::Lan, RouteStatus::Viable, true),
        first_hop(9, "example-relay-b", RouteKind::Tailnet),
        first_hop(10, "example-relay-b", RouteKind::Lan10g),
        relay(11, "example-relay-b", RouteKind::Lan10g, RouteStatus::Viable, true),
    ];
    let got = relays_from_routes(&report(routes.clone()), &fleet(), 3);
    assert_eq!(
        got.get("example-target"),
        Some(&vec![
            "example-relay-a:usb4".to_string(),
            "example-relay-c:lan".to_string()
        ]),
        "{got:?}"
    );
    let capped = relays_from_routes(&report(routes), &fleet(), 1);
    assert_eq!(
        capped.get("example-target"),
        Some(&vec!["example-relay-a:usb4".to_string()])
    );
    let none = relays_from_routes(&report(vec![direct(1, RouteKind::Lan)]), &fleet(), 3);
    assert!(none.is_empty(), "{none:?}");
}

// Protects: relays are added to the bare `<host>` alias only, as `--via` options on its
// `connect` ProxyCommand, so `ssh -G` runs nothing and every hop still checks the pinned key;
// `-tb`, `-lan` and `-ts` stay one path class each. The header names where the relays came from.
// Detects: relays rendered as ProxyJump (the first hop would skip `connect`'s direct-only path and
// key check) or leaking into a single-class alias. Positive control: the bare alias carries both
// specs in order. Needs: nothing. Breadcrumb: render_fragment.
#[test]
fn relays_go_on_the_bare_alias_as_via_options() {
    let mut relays = RelayMap::new();
    relays.insert(
        "example-target".into(),
        vec!["example-relay-a:usb4".into(), "example-relay-c:lan".into()],
    );
    let text = render_fragment(&fleet()[..1], &options(relays, None)).expect("renders");
    let bare = text
        .lines()
        .skip_while(|l| *l != "Host example-target")
        .nth(1)
        .expect("bare alias block");
    assert!(
        bare.contains(" --via example-relay-a:usb4 --via example-relay-c:lan "),
        "{bare}"
    );
    for alias in ["example-target-tb", "example-target-lan", "example-target-ts"] {
        let line = text
            .lines()
            .skip_while(|l| *l != format!("Host {alias}"))
            .nth(1)
            .expect("alias block");
        assert!(!line.contains("--via"), "{alias}: {line}");
    }
    assert!(!text.contains("ProxyJump"));
    assert!(text.contains("\n# Relays (--via): example note\n"));
    for line in text.lines().filter(|l| !l.trim_start().starts_with('#')) {
        for word in line.split(|c: char| c.is_whitespace() || c == '"' || c == ':') {
            assert!(word.parse::<std::net::IpAddr>().is_err(), "IP literal in: {line}");
        }
    }
}

// Protects: with a fleet identity, the shared Host block sets IdentityFile, IdentitiesOnly yes
// and IdentityAgent none, so ssh started from an sshd network-logon session (a host driven over
// ssh, where Windows ssh-agent refuses to sign) authenticates with the key on disk, relay hops
// included; without one, none of the three is written. Detects: "agent refused operation" on
// every hop from a Windows host driven over ssh, seen on a lab host on 2026-12-12. Positive control: the no-identity render has none of
// the lines. Needs: nothing. Breadcrumb: render_fragment.
#[test]
fn a_fleet_identity_turns_the_agent_off_in_the_shared_block() {
    let with = render_fragment(
        &fleet()[..1],
        &options(RelayMap::new(), Some("C:/example/.ssh/id_example")),
    )
    .expect("renders");
    let shared = with
        .split("\nHost example-target example-target-tb")
        .nth(1)
        .expect("shared block");
    assert!(
        shared.contains(
            "    IdentityFile \"C:/example/.ssh/id_example\"\n    IdentitiesOnly yes\n    IdentityAgent none\n"
        ),
        "{shared}"
    );
    let without = render_fragment(&fleet()[..1], &options(RelayMap::new(), None)).expect("renders");
    for key in ["IdentityFile", "IdentitiesOnly", "IdentityAgent"] {
        assert!(!without.contains(key), "{key} without an identity");
    }
    let bad = render_fragment(&fleet()[..1], &options(RelayMap::new(), Some("C:/example/.ssh/id_%u")));
    assert!(bad.is_err(), "a % token in the identity path is refused");
}
