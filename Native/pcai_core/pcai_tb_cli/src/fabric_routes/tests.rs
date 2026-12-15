//! Route-graph controls. Review register: tests/fabric-routes-review.json.
//!
//! Fixtures use `example-*` names, documentation addresses and made-up fingerprints only.

use super::*;
use crate::inventory::parse_inventory;

// The crate's address guard accepts only the all-`A` placeholder digest; a label after it keeps the three
// fakes distinct without looking like a real key.
const FP_TARGET: &str = "SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
const FP_RELAY: &str = "SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA-relay";
const FP_OTHER: &str = "SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA-impostor";

/// Origin and relay share a LAN segment; the target sits on a routed LAN and is cabled to the
/// relay over USB4 (the 2026-12-11 shape: origin -LAN-> relay -USB4-> target). A fourth host has
/// only LAN and tailnet routes.
fn inventory(extra_peer_links: &str) -> Inventory {
    let text = format!(
        r#"{{
  "schema": "pcai.fleet-inventory/1",
  "policy": {{
    "routeOrderDefault": {{
      "home": ["usb4", "lan10g", "lan", "iot", "jump", "tailnet", "cloudflare-tunnel"],
      "away": ["usb4", "tailnet", "jump", "cloudflare-tunnel"]
    }},
    "probeBudgetMs": 500,
    "location": {{ "method": "gateway-mac", "gateways": [
      {{ "name": "example-gw", "address": "192.0.2.1", "mac": "00-00-5E-00-53-01" }}
    ] }}
  }},
  "hosts": [
    {{ "name": "example-origin", "identity": {{ "hostKeyAlias": "example-origin", "usb4NodeId": "1" }},
       "routes": [
         {{ "kind": "lan", "address": "example-origin.lan.example.invalid", "priority": 30, "locations": ["home"] }},
         {{ "kind": "tailnet", "address": "example-origin.ts.example.invalid", "priority": 60 }} ] }},
    {{ "name": "example-relay", "identity": {{ "hostKeyAlias": "example-relay", "usb4NodeId": "2",
         "hostKeyFingerprints": ["{FP_RELAY}"] }},
       "routes": [
         {{ "kind": "lan", "address": "example-relay.lan.example.invalid", "priority": 30, "locations": ["home"] }},
         {{ "kind": "tailnet", "address": "example-relay.ts.example.invalid", "priority": 60 }} ] }},
    {{ "name": "example-target", "aliases": ["target"], "identity": {{ "hostKeyAlias": "example-target", "usb4NodeId": "3",
         "hostKeyFingerprints": ["{FP_TARGET}"] }},
       "routes": [
         {{ "kind": "usb4", "priority": 10 }},
         {{ "kind": "lan", "address": "example-target.lan.example.invalid", "priority": 30, "locations": ["home"] }},
         {{ "kind": "tailnet", "address": "example-target.ts.example.invalid", "priority": 60 }} ] }},
    {{ "name": "example-lanonly", "identity": {{ "hostKeyAlias": "example-lanonly" }},
       "routes": [
         {{ "kind": "lan", "address": "example-lanonly.lan.example.invalid", "priority": 30, "locations": ["home"] }},
         {{ "kind": "tailnet", "address": "example-lanonly.ts.example.invalid", "priority": 60 }} ] }}
  ],
  "peerLinks": [
    {{ "id": "relay-target", "kind": "usb4", "a": "example-relay", "b": "example-target" }}{extra_peer_links}
  ]
}}"#
    );
    parse_inventory(text.as_bytes()).expect("fixture parses")
}

fn obs(from: &str, to: &str, kind: RouteKind, state: LinkState, fp: Option<&str>) -> LinkObservation {
    LinkObservation {
        from: from.into(),
        to: to.into(),
        kind,
        address: None,
        port: None,
        state,
        fingerprint: fp.map(str::to_string),
        key_check: None,
        observed_at_utc: None,
        notes: None,
    }
}

fn target<'r>(report: &'r RoutesReport, host: &str) -> &'r TargetRoutes {
    report.targets.iter().find(|t| t.host == host).expect("target listed")
}

fn selected(t: &TargetRoutes) -> &RankedRoute {
    let rank = t.selected.expect("a route is selected");
    &t.routes[rank - 1]
}

// Protects: when the origin's direct path to a host is down, the route through a fleet host that
// is cabled to it over USB4 is selected ahead of the tailnet (owner order at home: LAN, jump,
// tailnet last). Detects: a planner that only lists the target's declared routes, so a down LAN
// falls straight to the tailnet and a LAN-then-USB4 path through a cabled neighbour is never
// offered. Before the relay inference existed this test selected the tailnet route and failed.
// Needs: nothing. Breadcrumb: Graph::relay_routes.
#[test]
fn direct_link_down_selects_the_usb4_relay_before_the_tailnet() {
    let inv = inventory("");
    let down = [obs(
        "example-origin",
        "example-target",
        RouteKind::Lan,
        LinkState::Down,
        None,
    )];
    let report = plan_routes(&inv, "example-origin", Location::Home, &down, None).unwrap();
    let t = target(&report, "example-target");
    let classes: Vec<&str> = t.routes.iter().map(|r| r.class.as_str()).collect();
    assert_eq!(classes, ["lan", "relay", "tailnet"], "{t:#?}");
    assert_eq!(t.routes[0].status, RouteStatus::LinkDown);
    let pick = selected(t);
    assert_eq!(pick.class, "relay");
    assert_eq!(pick.via.as_deref(), Some("example-relay"));
    assert_eq!(pick.hops[0].kind, RouteKind::Lan);
    assert_eq!(pick.hops[1].kind, RouteKind::Usb4);
    // The USB4 hop carries no address: connect derives it on the live link.
    assert_eq!(pick.hops[1].address, None);

    // Positive control: with nothing down the direct LAN route stays first.
    let report = plan_routes(&inv, "example-origin", Location::Home, &[], None).unwrap();
    assert_eq!(selected(target(&report, "example-target")).class, "lan");
}

// Protects: a relay whose far hop presents a host key other than the target's pin is never
// selected, and the next route (the tailnet) is. Its positive twin, the same fixture with the
// pinned key observed, selects the relay and marks it verified. Detects: a route chosen on
// reachability alone, so a relay that lands on the wrong machine (for example an address that DHCP
// handed to another host) would be used. Needs: nothing.
// Breadcrumb: Graph::hop_status.
#[test]
fn relay_with_a_mismatched_key_is_rejected_and_the_pinned_key_twin_is_selected() {
    let inv = inventory("");
    let mut seen = vec![
        obs(
            "example-origin",
            "example-target",
            RouteKind::Lan,
            LinkState::Down,
            None,
        ),
        obs(
            "example-origin",
            "example-relay",
            RouteKind::Lan,
            LinkState::Up,
            Some(FP_RELAY),
        ),
        obs(
            "example-relay",
            "example-target",
            RouteKind::Usb4,
            LinkState::Up,
            Some(FP_OTHER),
        ),
    ];
    let report = plan_routes(&inv, "example-origin", Location::Home, &seen, None).unwrap();
    let t = target(&report, "example-target");
    let relay = t.routes.iter().find(|r| r.class == "relay").unwrap();
    assert_eq!(relay.status, RouteStatus::KeyMismatch, "{relay:#?}");
    assert!(!relay.verified);
    assert!(relay.reason.as_deref().unwrap().contains(FP_OTHER));
    assert_eq!(selected(t).class, "tailnet");

    // A prober's own mismatch verdict (no fingerprint pinned in the inventory) also rejects.
    seen[2].fingerprint = None;
    seen[2].key_check = Some(KeyCheck::Mismatch);
    let report = plan_routes(&inv, "example-origin", Location::Home, &seen, None).unwrap();
    assert_eq!(selected(target(&report, "example-target")).class, "tailnet");

    // Positive twin: the pinned key on both hops selects the relay, verified.
    seen[2].fingerprint = Some(FP_TARGET.to_string());
    seen[2].key_check = None;
    let report = plan_routes(&inv, "example-origin", Location::Home, &seen, None).unwrap();
    let pick = selected(target(&report, "example-target"));
    assert_eq!(pick.class, "relay");
    assert!(pick.verified, "{pick:#?}");
}

// Protects: a USB4 link reported up by an observation, but missing from the inventory, gives a
// direct USB4 route ranked first and is reported as drift. Detects: discovery that only trusts
// hand-declared links, so a newly cabled pair stays invisible until someone edits the inventory.
// Needs: nothing. Breadcrumb: Graph::new, Graph::drift.
#[test]
fn an_observed_usb4_link_adds_a_direct_route_and_is_reported_as_drift() {
    let inv = inventory("");
    let seen = [obs(
        "example-origin",
        "example-lanonly",
        RouteKind::Usb4,
        LinkState::Up,
        None,
    )];
    let report = plan_routes(&inv, "example-origin", Location::Home, &seen, Some("example-lanonly")).unwrap();
    let t = target(&report, "example-lanonly");
    assert_eq!(t.routes[0].class, "usb4");
    assert_eq!(t.routes[0].hops[0].source, HopSource::ObservedLink);
    assert_eq!(
        report.link_drift,
        [LinkDrift {
            a: "example-lanonly".into(),
            b: "example-origin".into(),
            issue: "observed-not-declared".into()
        }]
    );
    // A declared link observed down is drift too, and its USB4 route is not selected.
    let seen = [obs(
        "example-relay",
        "example-target",
        RouteKind::Usb4,
        LinkState::Down,
        None,
    )];
    let report = plan_routes(&inv, "example-relay", Location::Home, &seen, Some("target")).unwrap();
    assert_eq!(report.link_drift[0].issue, "declared-observed-down");
    let t = target(&report, "example-target");
    assert_eq!(t.routes[0].status, RouteStatus::LinkDown);
    assert_eq!(selected(t).class, "lan");
}

// Protects: relays are inferred only through a cabled USB4 hop, never with a tailnet first hop,
// and never through the origin or the target. Detects: a combinatorial planner that lists every
// fleet host as a LAN-LAN relay for every target (noise that hides the useful relay) or that
// tunnels a relay through the tailnet. Needs: nothing. Breadcrumb: Graph::relay_routes.
#[test]
fn relays_need_a_usb4_hop_and_a_non_tailnet_first_hop() {
    let inv = inventory("");
    let report = plan_routes(&inv, "example-origin", Location::Home, &[], Some("example-lanonly")).unwrap();
    let t = target(&report, "example-lanonly");
    assert!(t.routes.iter().all(|r| r.class != "relay"), "{t:#?}");
    // Away, LAN routes do not apply, so the relay's first hop would be the tailnet: no relay.
    let report = plan_routes(&inv, "example-origin", Location::Away, &[], Some("example-target")).unwrap();
    let t = target(&report, "example-target");
    let classes: Vec<&str> = t.routes.iter().map(|r| r.class.as_str()).collect();
    assert_eq!(classes, ["tailnet"], "{t:#?}");
}

// Protects: away from home the tailnet outranks a relay (owner ruling 2026-12-10), while at home the
// relay outranks it. Detects: one fixed order used in both locations. Needs: nothing.
// Breadcrumb: Graph::new (order), plan_routes.
#[test]
fn away_ranks_the_tailnet_before_a_relay_and_home_after() {
    // Origin cabled to the relay: the relay's first hop is USB4, which applies everywhere.
    let inv = inventory(r#", { "id": "origin-relay", "kind": "usb4", "a": "example-origin", "b": "example-relay" }"#);
    let away = plan_routes(&inv, "example-origin", Location::Away, &[], Some("example-target")).unwrap();
    let classes: Vec<&str> = target(&away, "example-target")
        .routes
        .iter()
        .map(|r| r.class.as_str())
        .collect();
    assert_eq!(classes, ["tailnet", "relay"]);
    let home = plan_routes(&inv, "example-origin", Location::Home, &[], Some("example-target")).unwrap();
    let classes: Vec<&str> = target(&home, "example-target")
        .routes
        .iter()
        .map(|r| r.class.as_str())
        .collect();
    assert_eq!(classes, ["lan", "relay", "tailnet"]);
    let relay = &target(&home, "example-target").routes[1];
    assert_eq!(relay.hops[0].kind, RouteKind::Usb4);
    assert_eq!(relay.hops[1].kind, RouteKind::Usb4);
}

// Protects: an explicit `jump` route in the inventory is listed at the jump position with its
// declared address, and unknown hosts or `any` as a location are refused. Detects: explicit jump
// hosts silently dropped by the inference rules. Needs: nothing. Breadcrumb: Graph::relay_routes.
#[test]
fn explicit_jump_routes_are_listed_and_bad_inputs_are_refused() {
    let mut inv = inventory("");
    let target_host = inv.hosts.iter_mut().find(|h| h.name == "example-lanonly").unwrap();
    target_host.routes.push(crate::inventory::Route {
        kind: RouteKind::Jump,
        address: Some("example-lanonly.inside.example.invalid".into()),
        probe: None,
        priority: 50,
        locations: vec![Location::Any],
        tailnet_first_reason: None,
        via_host: Some("example-relay".into()),
        target_port: None,
        allowed_services: Vec::new(),
        vlan: None,
        l2_domain: None,
        bandwidth_mbps: None,
        services: None,
        notes: None,
    });
    let report = plan_routes(&inv, "example-origin", Location::Home, &[], Some("example-lanonly")).unwrap();
    let t = target(&report, "example-lanonly");
    let classes: Vec<&str> = t.routes.iter().map(|r| r.class.as_str()).collect();
    assert_eq!(classes, ["lan", "relay", "tailnet"]);
    assert_eq!(
        t.routes[1].hops[1].address.as_deref(),
        Some("example-lanonly.inside.example.invalid")
    );
    assert!(matches!(
        plan_routes(&inv, "example-nobody", Location::Home, &[], None),
        Err(PlanError::UnknownHost(_))
    ));
    assert_eq!(
        plan_routes(&inv, "example-origin", Location::Any, &[], None),
        Err(PlanError::BadLocation)
    );
}

// Protects: a tailnet route that declares `tailnetFirstReason` (allowed by inventory validation for a
// roaming host) ranks ahead of the LAN when its priority says so; without the reason the owner order
// keeps the tailnet last at home. Detects: a planner that silently overrides a host's validated,
// explained preference. Needs: nothing. Breadcrumb: Graph::direct_hops.
#[test]
fn a_reasoned_tailnet_first_route_outranks_the_lan_and_an_unreasoned_one_does_not() {
    let mut inv = inventory("");
    let host = inv.hosts.iter_mut().find(|h| h.name == "example-target").unwrap();
    let tailnet = host.routes.iter_mut().find(|r| r.kind == RouteKind::Tailnet).unwrap();
    tailnet.priority = 20;
    let classes = |inv: &Inventory| -> Vec<String> {
        let report = plan_routes(inv, "example-origin", Location::Home, &[], Some("example-target")).unwrap();
        target(&report, "example-target")
            .routes
            .iter()
            .map(|r| r.class.clone())
            .collect()
    };
    assert_eq!(classes(&inv), ["lan", "relay", "tailnet"]);
    let host = inv.hosts.iter_mut().find(|h| h.name == "example-target").unwrap();
    let tailnet = host.routes.iter_mut().find(|r| r.kind == RouteKind::Tailnet).unwrap();
    tailnet.tailnet_first_reason = Some("roams between sites".into());
    assert_eq!(classes(&inv), ["tailnet", "lan", "relay"]);
}

// Protects: a relay whose best-ranked first hop is observed down is still offered over its next
// first hop (here the LAN) when that one works. Detects: a planner that keeps only the best-ranked
// pair of hops per relay, so a stale USB4 link to the relay hides a working LAN-then-USB4 relay
// (seen on real data: a declared but uncabled USB4 link to the relay marked the whole relay down).
// Positive control: without the observation the USB4 first hop is used. Needs: nothing.
// Breadcrumb: Graph::relay_routes, Graph::hop_viable.
#[test]
fn a_down_usb4_first_hop_falls_back_to_the_lan_first_hop_of_the_same_relay() {
    let inv = inventory(r#", { "id": "origin-relay", "kind": "usb4", "a": "example-origin", "b": "example-relay" }"#);
    let relay_of = |report: &RoutesReport| -> RankedRoute {
        target(report, "example-target")
            .routes
            .iter()
            .find(|r| r.class == "relay")
            .cloned()
            .expect("a relay is listed")
    };
    let report = plan_routes(&inv, "example-origin", Location::Home, &[], Some("example-target")).unwrap();
    assert_eq!(relay_of(&report).hops[0].kind, RouteKind::Usb4);

    let down = [obs(
        "example-origin",
        "example-relay",
        RouteKind::Usb4,
        LinkState::Down,
        None,
    )];
    let report = plan_routes(&inv, "example-origin", Location::Home, &down, Some("example-target")).unwrap();
    let relay = relay_of(&report);
    assert_eq!(relay.status, RouteStatus::Viable, "{relay:#?}");
    assert_eq!(relay.hops[0].kind, RouteKind::Lan);
    assert_eq!(relay.hops[1].kind, RouteKind::Usb4);
}

// Protects: a declared USB4 route keeps its `locations` restriction. Planning away from a host cabled to
// a target whose USB4 route is home-only lists no USB4 hop, directly or as a relay hop. Detects: the
// fallback for undeclared cables re-creating the excluded route without its restriction (independent
// review of #556 at 0e4f7fc5). Positive control: at home the same cable is the first route; a cable to a
// host that declares no USB4 route still counts (an_observed_usb4_link_adds_a_direct_route_and_is_reported_as_drift).
// Needs: nothing. Breadcrumb: Graph::direct_hops.
#[test]
fn a_usb4_route_restricted_to_home_is_not_recreated_when_planning_away() {
    let mut inv = inventory("");
    let host = inv.hosts.iter_mut().find(|h| h.name == "example-target").unwrap();
    host.routes
        .iter_mut()
        .find(|r| r.kind == RouteKind::Usb4)
        .unwrap()
        .locations = vec![Location::Home];
    let first_hops = |location: Location| -> Vec<RouteKind> {
        let report = plan_routes(&inv, "example-relay", location, &[], Some("example-target")).unwrap();
        target(&report, "example-target")
            .routes
            .iter()
            .flat_map(|r| r.hops.iter().map(|h| h.kind))
            .collect()
    };
    assert_eq!(first_hops(Location::Home).first(), Some(&RouteKind::Usb4));
    let away = first_hops(Location::Away);
    assert!(!away.contains(&RouteKind::Usb4), "{away:?}");
}

// Protects: an observation's address is compared the way the inventory compares addresses
// (`canonical_address`), not as raw text. The target has two LAN routes at documentation IPv6 addresses; the
// observation file spells the dead one differently (leading zeros, upper case, padding) from the inventory.
// The spelling variant still makes its own route `link-down`, and only that route. Detects: a plain string
// comparison that ignores a down observation whose spelling differs, so a dead address stays selectable
// (the residual of codex review of #560, "Preserve route identity when emitting per-address observations").
// Positive controls: the second address, observed up, stays viable and is selected, and a down observation
// for a third, unrelated address blocks neither. Needs: nothing. Breadcrumb: Graph::hop_status
// (`address_matches`), inventory::canonical_address.
#[test]
fn an_observation_address_matches_whatever_its_spelling() {
    let mut inv = inventory("");
    let host = inv.hosts.iter_mut().find(|h| h.name == "example-target").unwrap();
    let lan = host.routes.iter_mut().find(|r| r.kind == RouteKind::Lan).unwrap();
    lan.address = Some("2001:db8::1".into());
    let mut second = lan.clone();
    second.address = Some("2001:db8::2".into());
    second.priority = 40;
    host.routes.push(second);
    let at = |address: &str, state: LinkState| LinkObservation {
        address: Some(address.into()),
        ..obs("example-origin", "example-target", RouteKind::Lan, state, None)
    };
    let found = [
        at(" 2001:0DB8:0:0:0:0:0:1 ", LinkState::Down),
        at("2001:db8::2", LinkState::Up),
        at("2001:db8::3", LinkState::Down),
    ];
    let report = plan_routes(&inv, "example-origin", Location::Home, &found, Some("example-target")).unwrap();
    let t = target(&report, "example-target");
    let status_at = |address: &str| {
        t.routes
            .iter()
            .find(|r| r.hops[0].kind == RouteKind::Lan && r.hops[0].address.as_deref() == Some(address))
            .unwrap_or_else(|| panic!("{address} is listed: {t:#?}"))
            .status
    };
    assert_eq!(status_at("2001:db8::1"), RouteStatus::LinkDown, "{t:#?}");
    assert_eq!(status_at("2001:db8::2"), RouteStatus::Viable, "{t:#?}");
    assert_eq!(selected(t).hops[0].address.as_deref(), Some("2001:db8::2"), "{t:#?}");
}
