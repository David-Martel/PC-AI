//! Controls for `fabric discover`. Review register: tests/fabric-routes-review.json.
//!
//! Synthetic only: `example-*` names, documentation addresses, generated ed25519 blobs.

use super::*;
use crate::fabric_routes::{plan_routes, RouteStatus};
use crate::inventory::parse_inventory;
use crate::ssh_wire::tests::ed25519_blob;
use crate::ssh_wire::{fingerprint, ProbeError};
use std::collections::{HashMap, HashSet};

const TARGET_KEY: u8 = 7;
const RELAY_KEY: u8 = 8;
const IMPOSTOR_KEY: u8 = 9;

/// Origin and relay share a LAN; the target is cabled to the relay over USB4, but no `peerLinks`
/// entry says so: only discovery can find the cable.
fn inventory() -> Inventory {
    inventory_with_links("[]")
}

/// The same fleet with `peer_links` as its `peerLinks` JSON array.
fn inventory_with_links(peer_links: &str) -> Inventory {
    let fp_target = fingerprint(&ed25519_blob(TARGET_KEY));
    let fp_relay = fingerprint(&ed25519_blob(RELAY_KEY));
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
    {{ "name": "example-origin", "identity": {{ "hostKeyAlias": "example-origin" }},
       "routes": [
         {{ "kind": "lan", "address": "example-origin.lan.example.invalid", "priority": 30, "locations": ["home"] }},
         {{ "kind": "tailnet", "address": "example-origin.ts.example.invalid", "priority": 60 }} ] }},
    {{ "name": "example-relay", "identity": {{ "hostKeyAlias": "example-relay", "usb4NodeId": "2",
         "hostKeyFingerprints": ["{fp_relay}"] }},
       "routes": [
         {{ "kind": "lan", "address": "example-relay.lan.example.invalid", "priority": 30, "locations": ["home"] }},
         {{ "kind": "tailnet", "address": "example-relay.ts.example.invalid", "priority": 60 }} ] }},
    {{ "name": "example-target", "identity": {{ "hostKeyAlias": "example-target", "usb4NodeId": "3",
         "hostKeyFingerprints": ["{fp_target}"] }},
       "routes": [
         {{ "kind": "lan", "address": "example-target.lan.example.invalid", "priority": 30, "locations": ["home"] }},
         {{ "kind": "tailnet", "address": "example-target.ts.example.invalid", "priority": 60 }} ] }}
  ],
  "peerLinks": {peer_links}
}}"#
    );
    parse_inventory(text.as_bytes()).expect("fixture parses")
}

fn pins(inv: &Inventory) -> BTreeMap<String, HostPins> {
    inv.hosts
        .iter()
        .map(|h| {
            (
                h.name.to_ascii_lowercase(),
                HostPins {
                    fingerprints: h.identity.host_key_fingerprints.clone(),
                    known: PinnedKeys::default(),
                },
            )
        })
        .collect()
}

/// Names resolve to documentation addresses; literals resolve to themselves.
struct FakeResolve(HashMap<String, &'static str>);

impl Resolve for FakeResolve {
    fn resolve(&self, host: String, port: u16) -> BoxFuture<Vec<SocketAddr>> {
        let ip = host
            .parse::<std::net::IpAddr>()
            .ok()
            .or_else(|| self.0.get(&host).and_then(|a| a.parse().ok()));
        Box::pin(async move { ip.map(|ip| vec![SocketAddr::new(ip, port)]).unwrap_or_default() })
    }
}

fn resolver() -> Arc<FakeResolve> {
    Arc::new(FakeResolve(HashMap::from([
        ("example-origin.lan.example.invalid".to_string(), "192.0.2.10"),
        ("example-relay.lan.example.invalid".to_string(), "192.0.2.20"),
        ("example-target.lan.example.invalid".to_string(), "198.51.100.30"),
        ("example-origin.ts.example.invalid".to_string(), "203.0.113.10"),
        ("example-relay.ts.example.invalid".to_string(), "203.0.113.20"),
        ("example-target.ts.example.invalid".to_string(), "203.0.113.30"),
    ])))
}

/// An address answers with the key of its seed; one in `hang` never answers; others refuse. An address in
/// `typed` holds several keys, `(algorithm, seed)` in the server's order of preference, and answers with
/// the first one the client offers (none offered: no shared algorithm).
#[derive(Default)]
struct FakeDialer {
    keys: HashMap<SocketAddr, u8>,
    hang: HashSet<SocketAddr>,
    typed: HashMap<SocketAddr, Vec<(&'static str, u8)>>,
}

impl Dialer for FakeDialer {
    type Stream = ();
    fn connect(&self, _addr: SocketAddr) -> BoxFuture<std::io::Result<()>> {
        Box::pin(async { Ok(()) })
    }
    fn probe(&self, addr: SocketAddr, algorithms: Vec<String>) -> BoxFuture<Result<HostKeyProbe, ProbeError>> {
        let seed = self.keys.get(&addr).copied();
        let hang = self.hang.contains(&addr);
        let typed = self.typed.get(&addr).map(|keys| {
            keys.iter()
                .find(|(alg, _)| algorithms.iter().any(|a| a == alg))
                .copied()
        });
        Box::pin(async move {
            if hang {
                tokio::time::sleep(Duration::from_secs(3600)).await;
            }
            if let Some(chosen) = typed {
                return chosen
                    .map(|(alg, s)| HostKeyProbe {
                        server_ident: "SSH-2.0-fake".into(),
                        algorithm: alg.into(),
                        key_blob: ed25519_blob(s),
                    })
                    .ok_or_else(|| ProbeError::NoCommonHostKeyAlgorithm { server: Vec::new() });
            }
            seed.map(|s| HostKeyProbe {
                server_ident: "SSH-2.0-fake".into(),
                algorithm: "ssh-ed25519".into(),
                key_blob: ed25519_blob(s),
            })
            .ok_or_else(|| ProbeError::Io(std::io::ErrorKind::ConnectionRefused.into()))
        })
    }
}

fn at(ip: &str) -> SocketAddr {
    SocketAddr::new(ip.parse().unwrap(), 22)
}

fn usb4_addr(a: &str, b: &str) -> SocketAddr {
    at(&compute_commutative_pairwise_ipv4(a, b).unwrap().peer_ipv4_address)
}

/// The source a connected /30 route picks for `dst`: the other usable address of its /30, as over the cable.
fn connected(dst: std::net::IpAddr) -> Option<std::net::IpAddr> {
    let std::net::IpAddr::V4(v4) = dst else {
        return None;
    };
    let o = v4.octets();
    let base = o[3] & !3;
    let other = if o[3] - base == 1 { base + 2 } else { base + 1 };
    Some(std::net::IpAddr::V4(std::net::Ipv4Addr::new(o[0], o[1], o[2], other)))
}

/// `from`'s own ends of the /30s to `cabled`, as a live USB4 interface would carry them.
fn usb4_local(from: &str, cabled: &[&str]) -> HashSet<std::net::IpAddr> {
    cabled
        .iter()
        .map(|peer| {
            compute_commutative_pairwise_ipv4(from, peer)
                .unwrap()
                .local_ipv4_address
                .parse()
                .unwrap()
        })
        .collect()
}

async fn discover(inv: &Inventory, from: &str, cabled: &[&str], dialer: FakeDialer) -> Vec<LinkObservation> {
    let probes = probe_plan(
        inv,
        from,
        Location::Home,
        Some(&usb4_local(from, cabled)),
        None,
        &connected,
    )
    .unwrap();
    observe(
        Arc::new(dialer),
        resolver(),
        from,
        probes,
        &pins(inv),
        Duration::from_secs(5),
        "2026-12-11T00:00:00Z",
    )
    .await
}

// Protects: PC-AI finds a multi-hop path by itself. Discovery on the relay finds its undeclared USB4
// cable to the target; discovery on the origin finds the target's LAN down; discovery on the target sees
// the same cable from its end, with the relay's key. With all three files the planner selects the relay
// (LAN to the relay, then the cable), verified by key on both hops, before the tailnet. Detects: a
// planner fed only the inventory, which never offers the relay (the red run stubbed `observe` to return
// nothing: no cable was observed and this test and the two below failed), and a reverse observation
// judged against the wrong end's pins. Positive control: without observations the LAN is selected and no
// relay is listed. Needs: nothing (fake dialer and resolver). Breadcrumb: discover::probe_plan,
// discover::observe, Graph::new.
#[tokio::test(start_paused = true)]
async fn discovery_on_each_host_finds_the_relay_over_an_undeclared_cable() {
    let inv = inventory();
    let on_relay = discover(
        &inv,
        "example-relay",
        &["example-target"],
        FakeDialer {
            keys: HashMap::from([(usb4_addr("example-relay", "example-target"), TARGET_KEY)]),
            ..FakeDialer::default()
        },
    )
    .await;
    let cable = on_relay
        .iter()
        .find(|o| o.to == "example-target" && o.kind == RouteKind::Usb4)
        .expect("the relay probes its cable to the target");
    assert_eq!((cable.state, cable.key_check), (LinkState::Up, Some(KeyCheck::Match)));

    let on_origin = discover(
        &inv,
        "example-origin",
        &[],
        FakeDialer {
            keys: HashMap::from([(at("192.0.2.20"), RELAY_KEY), (at("203.0.113.30"), TARGET_KEY)]),
            ..FakeDialer::default()
        },
    )
    .await;
    let on_target = discover(
        &inv,
        "example-target",
        &["example-relay"],
        FakeDialer {
            keys: HashMap::from([(usb4_addr("example-target", "example-relay"), RELAY_KEY)]),
            ..FakeDialer::default()
        },
    )
    .await;
    let back = on_target
        .iter()
        .find(|o| o.to == "example-relay" && o.kind == RouteKind::Usb4)
        .expect("the target probes its end of the cable");
    assert_eq!((back.state, back.key_check), (LinkState::Up, Some(KeyCheck::Match)));
    let lan = on_origin
        .iter()
        .find(|o| o.to == "example-target" && o.kind == RouteKind::Lan)
        .unwrap();
    assert_eq!(lan.state, LinkState::Down);

    let all: Vec<LinkObservation> = on_relay.into_iter().chain(on_origin).chain(on_target).collect();
    let report = plan_routes(&inv, "example-origin", Location::Home, &all, Some("example-target")).unwrap();
    let t = &report.targets[0];
    let selected = &t.routes[t.selected.expect("a route is selected") - 1];
    assert_eq!(selected.class, "relay", "{t:#?}");
    assert_eq!(selected.via.as_deref(), Some("example-relay"));
    assert_eq!(
        selected.hops.iter().map(|h| h.kind).collect::<Vec<_>>(),
        [RouteKind::Lan, RouteKind::Usb4]
    );
    assert!(selected.verified, "{selected:#?}");

    let blind = plan_routes(&inv, "example-origin", Location::Home, &[], Some("example-target")).unwrap();
    let classes: Vec<&str> = blind.targets[0].routes.iter().map(|r| r.class.as_str()).collect();
    assert_eq!(classes, ["lan", "tailnet"]);
}

// Protects: a cable that answers with a key other than the target's pinned one is recorded as a key
// mismatch, and the relay through it is not selected. Detects: discovery that marks a hop up on
// reachability alone, which would route a session to whatever answers on the cable. Needs: nothing.
// Breadcrumb: HostPins::check.
#[tokio::test(start_paused = true)]
async fn a_cable_presenting_another_key_is_a_mismatch_and_is_not_selected() {
    let inv = inventory();
    let on_relay = discover(
        &inv,
        "example-relay",
        &["example-target"],
        FakeDialer {
            keys: HashMap::from([(usb4_addr("example-relay", "example-target"), IMPOSTOR_KEY)]),
            ..FakeDialer::default()
        },
    )
    .await;
    let cable = on_relay
        .iter()
        .find(|o| o.to == "example-target" && o.kind == RouteKind::Usb4)
        .unwrap();
    assert_eq!(cable.key_check, Some(KeyCheck::Mismatch));
    assert_eq!(
        cable.fingerprint.as_deref(),
        Some(fingerprint(&ed25519_blob(IMPOSTOR_KEY)).as_str())
    );

    let on_origin = discover(
        &inv,
        "example-origin",
        &[],
        FakeDialer {
            keys: HashMap::from([(at("192.0.2.20"), RELAY_KEY), (at("203.0.113.30"), TARGET_KEY)]),
            ..FakeDialer::default()
        },
    )
    .await;
    let all: Vec<LinkObservation> = on_relay.into_iter().chain(on_origin).collect();
    let report = plan_routes(&inv, "example-origin", Location::Home, &all, Some("example-target")).unwrap();
    let t = &report.targets[0];
    assert_eq!(t.routes[t.selected.unwrap() - 1].class, "tailnet");
    let relay = t
        .routes
        .iter()
        .find(|r| r.class == "relay")
        .expect("the relay is listed");
    assert_eq!(relay.status, RouteStatus::KeyMismatch);
}

// Protects: what is probed. Every other host's LAN kinds and tailnet that apply at the location; USB4
// at the derived pairwise address only to a host whose /30 has this host's end on a live USB4
// interface; never this host; `--target` narrows the set; an unknown host is refused. Detects: probing
// home-only LAN names away, USB4 probes from a host with no cable, and a USB4 probe to a /30 this host
// could reach only over a routed or transit path (it would be recorded as a cable). Positive control:
// the cabled target is probed over USB4 in the same plan. Needs: nothing. Breadcrumb: probe_plan.
#[test]
fn the_probe_plan_follows_location_cables_and_target() {
    let inv = inventory();
    let none = HashSet::new();
    let kinds = |location, only| -> Vec<(String, RouteKind)> {
        probe_plan(&inv, "example-origin", location, Some(&none), only, &connected)
            .unwrap()
            .into_iter()
            .map(|p| (p.to, p.kind))
            .collect()
    };
    let home = kinds(Location::Home, None);
    assert_eq!(home.len(), 4, "{home:?}");
    assert!(!home.iter().any(|(to, _)| to == "example-origin"));
    let away = kinds(Location::Away, None);
    assert!(away.iter().all(|(_, k)| *k == RouteKind::Tailnet), "{away:?}");
    // Cabled to the target only: USB4 to the target, none to the relay.
    let local = usb4_local("example-origin", &["example-target"]);
    let plan = probe_plan(&inv, "example-origin", Location::Home, Some(&local), None, &connected).unwrap();
    let usb4: Vec<&Probe> = plan.iter().filter(|p| p.kind == RouteKind::Usb4).collect();
    assert_eq!(usb4.len(), 1, "{plan:?}");
    assert_eq!(usb4[0].to, "example-target");
    assert_eq!(
        usb4[0].address,
        compute_commutative_pairwise_ipv4("example-origin", "example-target")
            .unwrap()
            .peer_ipv4_address
    );
    let only = probe_plan(
        &inv,
        "example-origin",
        Location::Home,
        Some(&local),
        Some("example-target"),
        &connected,
    )
    .unwrap();
    assert!(only.iter().all(|p| p.to == "example-target"));
    assert!(probe_plan(&inv, "example-nobody", Location::Home, None, None, &connected).is_err());
    assert!(probe_plan(
        &inv,
        "example-origin",
        Location::Home,
        None,
        Some("example-nobody"),
        &connected
    )
    .is_err());
}

// Protects: a host that accepts TCP but never sends a key is recorded down within the timeout,
// while the other probes finish. Detects: one silent sshd stalling the whole discovery run.
// Needs: paused clock. Breadcrumb: observe (tokio::time::timeout per probe).
#[tokio::test(start_paused = true)]
async fn a_silent_host_is_down_within_the_timeout() {
    let inv = inventory();
    let start = tokio::time::Instant::now();
    let found = discover(
        &inv,
        "example-origin",
        &[],
        FakeDialer {
            keys: HashMap::from([(at("192.0.2.20"), RELAY_KEY)]),
            hang: HashSet::from([at("203.0.113.30")]),
            ..FakeDialer::default()
        },
    )
    .await;
    assert!(start.elapsed() <= Duration::from_secs(6));
    let silent = found
        .iter()
        .find(|o| o.to == "example-target" && o.kind == RouteKind::Tailnet)
        .unwrap();
    assert_eq!(silent.state, LinkState::Down);
    assert!(silent
        .notes
        .as_deref()
        .unwrap_or_default()
        .contains("no host key within"));
    let relay_lan = found
        .iter()
        .find(|o| o.to == "example-relay" && o.kind == RouteKind::Lan)
        .unwrap();
    assert_eq!(relay_lan.state, LinkState::Up);
}

// Protects: a USB4 link the inventory declares but whose cable is absent here (this host's end of the
// /30 is on no live USB4 interface) is recorded `down` with the reason, without dialling, so the
// planner marks the declared hop link-down instead of ranking it first on trust. Detects: skipping the
// probe silently, which left a stale declared link `viable` above the LAN in a live run. Positive
// control: the same plan with the cable live dials it and records it up. Needs: nothing (the hang set
// would turn a dial into a timeout note). Breadcrumb: probe_plan (`absent`), observe.
#[tokio::test(start_paused = true)]
async fn a_declared_link_without_its_cable_is_down_without_a_dial() {
    let inv = inventory_with_links(
        r#"[{ "id": "example-cable", "kind": "usb4", "a": "example-origin", "b": "example-target" }]"#,
    );
    let addr = usb4_addr("example-origin", "example-target");
    let run = |cabled: &'static [&'static str], hang: bool| {
        let inv = &inv;
        async move {
            let dialer = FakeDialer {
                keys: HashMap::from([(addr, TARGET_KEY)]),
                hang: if hang { HashSet::from([addr]) } else { HashSet::new() },
                ..FakeDialer::default()
            };
            discover(inv, "example-origin", cabled, dialer).await
        }
    };
    let found = run(&[], true).await;
    let usb4 = found
        .iter()
        .find(|o| o.to == "example-target" && o.kind == RouteKind::Usb4)
        .expect("a declared link is recorded even without its cable");
    assert_eq!(usb4.state, LinkState::Down);
    assert_eq!(usb4.notes.as_deref(), Some(NO_CABLE_NOTE), "dialled instead: {usb4:?}");
    assert!(!found
        .iter()
        .any(|o| o.to == "example-relay" && o.kind == RouteKind::Usb4));

    let report = plan_routes(&inv, "example-origin", Location::Home, &found, Some("example-target")).unwrap();
    let t = &report.targets[0];
    let direct = t
        .routes
        .iter()
        .find(|r| r.class == "usb4")
        .expect("declared usb4 listed");
    assert_eq!(direct.status, RouteStatus::LinkDown, "{t:#?}");

    let live = run(&["example-target"], false).await;
    let usb4 = live
        .iter()
        .find(|o| o.to == "example-target" && o.kind == RouteKind::Usb4)
        .unwrap();
    assert_eq!((usb4.state, usb4.key_check), (LinkState::Up, Some(KeyCheck::Match)));
}

// Protects: "not measured" never reads as "down". With USB4 not measured (`--no-usb4`, or no live USB4
// interface read, as on a host whose platform snapshot fails), a declared peer link gets no observation
// at all, so one such file cannot mark a working cable link-down for the whole merged graph. Also: a
// `usb4` route on a host names no peer, so it alone does not make a link to that host "declared" from
// every origin. Detects: treating an empty measurement as "no cable here", and declaring links from
// route kinds. Positive control: the same peer link, measured with no cable, is recorded down.
// Needs: nothing. Breadcrumb: probe_plan (`usb4_local: Option`, `declared`).
#[test]
fn unmeasured_usb4_records_nothing_and_only_peer_links_declare_a_cable() {
    let inv = inventory_with_links(
        r#"[{ "id": "example-cable", "kind": "usb4", "a": "example-origin", "b": "example-target" }]"#,
    );
    let unmeasured = probe_plan(&inv, "example-origin", Location::Home, None, None, &connected).unwrap();
    assert!(unmeasured.iter().all(|p| p.kind != RouteKind::Usb4), "{unmeasured:?}");

    let none = HashSet::new();
    let measured = probe_plan(&inv, "example-origin", Location::Home, Some(&none), None, &connected).unwrap();
    let usb4: Vec<&Probe> = measured.iter().filter(|p| p.kind == RouteKind::Usb4).collect();
    assert_eq!(usb4.len(), 1, "{measured:?}");
    assert_eq!(usb4[0].to, "example-target");
    assert_eq!(usb4[0].absent.as_deref(), Some(NO_CABLE_NOTE));

    // The relay has no peer link to the origin; a usb4 route on it must not declare one.
    let mut with_route = inventory();
    let relay = with_route.hosts.iter_mut().find(|h| h.name == "example-relay").unwrap();
    let mut usb4_route = relay.routes[0].clone();
    usb4_route.kind = RouteKind::Usb4;
    usb4_route.address = None;
    relay.routes.push(usb4_route);
    let plan = probe_plan(
        &with_route,
        "example-origin",
        Location::Home,
        Some(&none),
        None,
        &connected,
    )
    .unwrap();
    assert!(plan.iter().all(|p| p.kind != RouteKind::Usb4), "{plan:?}");
}

// Protects: each address of a host is judged on its own. The target has two LAN routes; the first address
// is dead and the second answers with the pinned key. The observation carries the probed address, so the
// dead address makes only its own route link-down and the second LAN route is selected, verified. Detects:
// observations matched by ends and kind alone, where one failed address blocked every LAN route to the
// host (codex review of #560). Positive control: the dead address's route is still listed link-down.
// Needs: nothing. Breadcrumb: observe (`address`), Graph::hop_status (`address_matches`).
#[tokio::test(start_paused = true)]
async fn each_lan_address_is_judged_on_its_own() {
    let mut inv = inventory();
    let target = inv.hosts.iter_mut().find(|h| h.name == "example-target").unwrap();
    let mut second = target.routes[0].clone();
    second.address = Some("198.51.100.31".into());
    second.priority = 40;
    target.routes.push(second);
    let found = discover(
        &inv,
        "example-origin",
        &[],
        FakeDialer {
            keys: HashMap::from([(at("192.0.2.20"), RELAY_KEY), (at("198.51.100.31"), TARGET_KEY)]),
            ..FakeDialer::default()
        },
    )
    .await;
    let lan: Vec<&LinkObservation> = found
        .iter()
        .filter(|o| o.to == "example-target" && o.kind == RouteKind::Lan)
        .collect();
    assert_eq!(lan.len(), 2, "{found:#?}");
    assert!(lan.iter().all(|o| o.address.is_some()), "{lan:#?}");

    let report = plan_routes(&inv, "example-origin", Location::Home, &found, Some("example-target")).unwrap();
    let t = &report.targets[0];
    let selected = &t.routes[t.selected.expect("a route is selected") - 1];
    assert_eq!(selected.class, "lan", "{t:#?}");
    assert_eq!(selected.hops[0].address.as_deref(), Some("198.51.100.31"));
    assert!(selected.verified, "{selected:#?}");
    let dead = t
        .routes
        .iter()
        .find(|r| r.hops[0].address.as_deref() == Some("example-target.lan.example.invalid"))
        .expect("the dead address is listed");
    assert_eq!(dead.status, RouteStatus::LinkDown, "{t:#?}");
}

// Protects: a route's own `services.ssh` replaces the host's when that route is used. The target's SSH is
// tailnet-only on port 22 at host level, but its LAN route declares SSH on 2222, so the LAN is probed on
// 2222 and recorded up. Detects: ports and allowed kinds read from the host alone, which skipped the LAN
// route (or probed it on 22 and recorded a healthy route down) (codex review of #560). Positive control:
// the tailnet route, with no override, is still probed on the host's port 22. Needs: nothing.
// Breadcrumb: discover::ssh_port.
#[tokio::test(start_paused = true)]
async fn a_route_ssh_override_sets_its_port_and_kinds() {
    use crate::inventory::{Service, Services};
    let mut inv = inventory();
    let target = inv.hosts.iter_mut().find(|h| h.name == "example-target").unwrap();
    target.services.ssh = Some(Service {
        ports: vec![22],
        via: vec![RouteKind::Tailnet],
        ..Service::default()
    });
    target.routes[0].services = Some(Services {
        ssh: Some(Service {
            ports: vec![2222],
            ..Service::default()
        }),
        ..Services::default()
    });
    let plan = probe_plan(
        &inv,
        "example-origin",
        Location::Home,
        None,
        Some("example-target"),
        &connected,
    )
    .unwrap();
    let ports: Vec<(RouteKind, u16)> = plan.iter().map(|p| (p.kind, p.port)).collect();
    assert_eq!(ports, [(RouteKind::Lan, 2222), (RouteKind::Tailnet, 22)], "{plan:#?}");

    let lan_2222 = SocketAddr::new("198.51.100.30".parse().unwrap(), 2222);
    let found = observe(
        Arc::new(FakeDialer {
            keys: HashMap::from([(lan_2222, TARGET_KEY)]),
            ..FakeDialer::default()
        }),
        resolver(),
        "example-origin",
        plan,
        &pins(&inv),
        Duration::from_secs(5),
        "2026-12-11T00:00:00Z",
    )
    .await;
    let lan = found.iter().find(|o| o.kind == RouteKind::Lan).unwrap();
    assert_eq!(
        (lan.state, lan.key_check),
        (LinkState::Up, Some(KeyCheck::Match)),
        "{lan:#?}"
    );
}

// Protects: the inventory's fingerprints, not a known_hosts entry of another type, decide which key is
// read. Case 1: known_hosts holds only an old RSA key; the inventory pins the ed25519 key; the server holds
// both. Case 2: the inventory pins the RSA key and the server prefers ed25519. Both are recorded up and
// matched. Detects: negotiation narrowed to the known_hosts key types (case 1 read the RSA key and recorded
// a mismatch), and a single probe that stops at the server's preferred key (case 2) (codex review of
// #560). Positive control: a server holding neither pinned key is still a mismatch. Needs: nothing.
// Breadcrumb: HostPins::algorithms, discover::probe_addr.
#[tokio::test(start_paused = true)]
async fn the_inventory_pinned_key_is_found_whatever_type_known_hosts_holds() {
    const ED_KEY: u8 = 21;
    const RSA_KEY: u8 = 22;
    let addr = at("198.51.100.30");
    let probe = Probe {
        to: "example-target".into(),
        kind: RouteKind::Lan,
        address: "198.51.100.30".into(),
        port: 22,
        absent: None,
    };
    let run = |pinned: u8, server: Vec<(&'static str, u8)>| {
        let probe = probe.clone();
        async move {
            let pins = BTreeMap::from([(
                "example-target".to_string(),
                HostPins {
                    fingerprints: vec![fingerprint(&ed25519_blob(pinned))],
                    known: PinnedKeys {
                        accepted: vec![("ssh-rsa".to_string(), ed25519_blob(RSA_KEY))],
                        revoked: Vec::new(),
                        alias_pinned: true,
                    },
                },
            )]);
            let dialer = FakeDialer {
                typed: HashMap::from([(addr, server)]),
                ..FakeDialer::default()
            };
            observe(
                Arc::new(dialer),
                resolver(),
                "example-origin",
                vec![probe],
                &pins,
                Duration::from_secs(5),
                "2026-12-11T00:00:00Z",
            )
            .await
            .remove(0)
        }
    };
    let both = vec![("ssh-ed25519", ED_KEY), ("rsa-sha2-512", RSA_KEY)];
    let stale_rsa = run(ED_KEY, both.clone()).await;
    assert_eq!(
        (stale_rsa.state, stale_rsa.key_check),
        (LinkState::Up, Some(KeyCheck::Match)),
        "{stale_rsa:#?}"
    );
    let rsa_pinned = run(RSA_KEY, both).await;
    assert_eq!(
        (rsa_pinned.state, rsa_pinned.key_check),
        (LinkState::Up, Some(KeyCheck::Match)),
        "{rsa_pinned:#?}"
    );
    let impostor = run(ED_KEY, vec![("ssh-ed25519", IMPOSTOR_KEY)]).await;
    assert_eq!(impostor.key_check, Some(KeyCheck::Mismatch), "{impostor:#?}");
}

/// Answers every name with the same addresses, in order (one name with several A/AAAA records).
struct MultiResolve(Vec<SocketAddr>);

impl Resolve for MultiResolve {
    fn resolve(&self, _host: String, _port: u16) -> BoxFuture<Vec<SocketAddr>> {
        let addrs = self.0.clone();
        Box::pin(async move { addrs })
    }
}

fn lan_probe() -> Probe {
    Probe {
        to: "example-target".into(),
        kind: RouteKind::Lan,
        address: "example-target.lan.example.invalid".into(),
        port: 22,
        absent: None,
    }
}

fn target_pins(pinned: u8) -> BTreeMap<String, HostPins> {
    BTreeMap::from([(
        "example-target".to_string(),
        HostPins {
            fingerprints: vec![fingerprint(&ed25519_blob(pinned))],
            known: PinnedKeys::default(),
        },
    )])
}

// Protects: when a name has several addresses, they are raced (each started 250 ms after the previous)
// inside the one probe budget, and a key that matches the pins wins over an earlier answer with another
// key. Detects: sequential probing, where a black-holed first answer used up the budget and recorded a
// working route down, and first-answer-wins, where a stale record pointing at another host hid the right
// one (codex review of #560 at 3642924d), and a black-holed answer outlasting the probe so that a mismatch
// another answer already returned was lost and the hop recorded down. Positive control: a name whose only address is black-holed is
// still down with the timeout note. Needs: nothing (paused clock). Breadcrumb: discover::probe_one.
#[tokio::test(start_paused = true)]
async fn every_address_of_a_name_is_raced_and_the_pinned_key_wins() {
    let (silent, good, other) = (at("198.51.100.31"), at("198.51.100.32"), at("198.51.100.33"));
    let run = |addrs: Vec<SocketAddr>| async move {
        let dialer = FakeDialer {
            keys: HashMap::from([(good, TARGET_KEY), (other, IMPOSTOR_KEY)]),
            hang: HashSet::from([silent]),
            ..FakeDialer::default()
        };
        observe(
            Arc::new(dialer),
            Arc::new(MultiResolve(addrs)),
            "example-origin",
            vec![lan_probe()],
            &target_pins(TARGET_KEY),
            Duration::from_secs(5),
            "2026-12-12T00:00:00Z",
        )
        .await
        .remove(0)
    };
    let behind_silent = run(vec![silent, good]).await;
    assert_eq!(
        (behind_silent.state, behind_silent.key_check),
        (LinkState::Up, Some(KeyCheck::Match)),
        "{behind_silent:#?}"
    );
    let behind_other = run(vec![other, good]).await;
    assert_eq!(behind_other.key_check, Some(KeyCheck::Match), "{behind_other:#?}");
    let only_other = run(vec![other]).await;
    assert_eq!(only_other.key_check, Some(KeyCheck::Mismatch), "{only_other:#?}");
    let silent_and_other = run(vec![silent, other]).await;
    assert_eq!(
        (silent_and_other.state, silent_and_other.key_check),
        (LinkState::Up, Some(KeyCheck::Mismatch)),
        "{silent_and_other:#?}"
    );
    let only_silent = run(vec![silent]).await;
    assert_eq!(only_silent.state, LinkState::Down);
    assert!(only_silent
        .notes
        .as_deref()
        .unwrap_or_default()
        .contains("no host key within"));
}

// Protects: when the inventory's fingerprints govern, every host key type the shared probe can name is
// offered and tried, ECDSA P-384 and P-521 included: a host with only a pinned P-384 key, and one that
// prefers ed25519 but is pinned by its P-384 key, are both recorded up and matched. Detects: a key-type
// list that stops at P-256, so a correctly pinned P-384 host was recorded down (no shared algorithm) or
// mismatched (codex review of #560 at 3642924d). Positive control: a P-384 host holding another key is a
// mismatch. Needs: nothing. Breadcrumb: ALL_KEY_TYPES, HostPins::algorithms, discover::probe_addr.
#[tokio::test(start_paused = true)]
async fn a_pinned_p384_or_p521_key_is_offered_and_found() {
    const ED_KEY: u8 = 31;
    const P384_KEY: u8 = 32;
    const P521_KEY: u8 = 33;
    let addr = at("198.51.100.30");
    let run = |pinned: u8, server: Vec<(&'static str, u8)>| async move {
        let dialer = FakeDialer {
            typed: HashMap::from([(addr, server)]),
            ..FakeDialer::default()
        };
        observe(
            Arc::new(dialer),
            Arc::new(MultiResolve(vec![addr])),
            "example-origin",
            vec![lan_probe()],
            &target_pins(pinned),
            Duration::from_secs(5),
            "2026-12-12T00:00:00Z",
        )
        .await
        .remove(0)
    };
    for (pinned, server) in [
        (P384_KEY, vec![("ecdsa-sha2-nistp384", P384_KEY)]),
        (P521_KEY, vec![("ecdsa-sha2-nistp521", P521_KEY)]),
        (
            P384_KEY,
            vec![("ssh-ed25519", ED_KEY), ("ecdsa-sha2-nistp384", P384_KEY)],
        ),
    ] {
        let seen = run(pinned, server.clone()).await;
        assert_eq!(
            (seen.state, seen.key_check),
            (LinkState::Up, Some(KeyCheck::Match)),
            "{server:?}: {seen:#?}"
        );
    }
    let other = run(P384_KEY, vec![("ecdsa-sha2-nistp384", ED_KEY)]).await;
    assert_eq!(other.key_check, Some(KeyCheck::Mismatch), "{other:#?}");
}

// Protects: a USB4 /30 is probed only when the OS sends to the peer's end from this host's end. When this
// host's end is on a live USB4 interface but the OS routes the peer's end out another interface (a more
// specific LAN or VPN route), or has no route, USB4 is recorded down without a dial. Detects: a probe that
// crossed the LAN recorded as a verified cable, which `ssh-config` would then render as a USB4 relay hop
// (the egress gap codex found on #563 applies here too). Positive control: with egress from this host's
// end, the same plan dials the /30. Needs: nothing (egress injected). Breadcrumb: probe_plan.
#[test]
fn a_usb4_end_the_os_routes_elsewhere_is_down_without_a_dial() {
    let inv = inventory();
    let local = usb4_local("example-origin", &["example-target"]);
    let usb4 = |egress: &dyn Fn(std::net::IpAddr) -> Option<std::net::IpAddr>| -> Vec<Probe> {
        probe_plan(&inv, "example-origin", Location::Home, Some(&local), None, egress)
            .unwrap()
            .into_iter()
            .filter(|p| p.kind == RouteKind::Usb4)
            .collect()
    };
    let lan_source = std::net::IpAddr::V4(std::net::Ipv4Addr::new(192, 0, 2, 50));
    let wrong_interface = usb4(&|_| Some(lan_source));
    assert_eq!(wrong_interface.len(), 1, "{wrong_interface:?}");
    assert_eq!(wrong_interface[0].absent.as_deref(), Some(NOT_OVER_CABLE_NOTE));
    let no_route = usb4(&|_| None);
    assert_eq!(no_route.len(), 1, "{no_route:?}");
    assert_eq!(no_route[0].absent.as_deref(), Some(NOT_OVER_CABLE_NOTE));
    let over_cable = usb4(&connected);
    assert_eq!(over_cable.len(), 1, "{over_cable:?}");
    assert_eq!(over_cable[0].absent, None);
}
// Protects: the stagger delay counts against each attempt's deadline. With a short budget, a late
// address whose start alone reaches the deadline still ends before the probe does, so a mismatch an
// earlier address returned is kept. Detects: a third address sleeping past nine tenths of a 400 ms
// budget, so the outer timeout fired first and the hop was recorded down (advisor review of edb92096).
// Positive control: the same addresses with a 5 s budget give the same mismatch. Needs: paused clock.
// Breadcrumb: discover::probe_one (`attempts_end`).
#[tokio::test(start_paused = true)]
async fn a_late_start_cannot_outlast_a_short_probe_budget() {
    let (other, silent_a, silent_b) = (at("198.51.100.41"), at("198.51.100.42"), at("198.51.100.43"));
    let run = |budget_ms: u64| async move {
        let dialer = FakeDialer {
            keys: HashMap::from([(other, IMPOSTOR_KEY)]),
            hang: HashSet::from([silent_a, silent_b]),
            ..FakeDialer::default()
        };
        observe(
            Arc::new(dialer),
            Arc::new(MultiResolve(vec![other, silent_a, silent_b])),
            "example-origin",
            vec![lan_probe()],
            &target_pins(TARGET_KEY),
            Duration::from_millis(budget_ms),
            "2026-12-12T00:00:00Z",
        )
        .await
        .remove(0)
    };
    for budget_ms in [400, 5_000] {
        let got = run(budget_ms).await;
        assert_eq!(
            (got.state, got.key_check),
            (LinkState::Up, Some(KeyCheck::Mismatch)),
            "budget {budget_ms} ms: {got:#?}"
        );
    }
}

// Protects: routes to one address that differ only in their SSH port are judged on their own. The target
// has two LAN routes at the same address, one with SSH on 22 (closed) and one on 2222 (answering with the
// pinned key). Each observation carries its port, so the closed port makes only its own route link-down and
// the 2222 route is selected, verified. Detects: observations matched by ends, kind and address, where the
// closed port blocked the working route at the same address (codex review of #560). Positive control: with
// the ports stripped from the observations, as in a file written before `port` existed, the same plan
// blocks both routes and selects no LAN route, so the port is what separates them.
// Needs: nothing. Breadcrumb: observe (`port`), Graph::hop_status (`port_matches`), Hop::port.
#[tokio::test(start_paused = true)]
async fn routes_to_one_address_on_different_ports_are_judged_on_their_own() {
    use crate::inventory::{Service, Services};
    let ssh_on = |port: u16| {
        Some(Services {
            ssh: Some(Service {
                ports: vec![port],
                ..Service::default()
            }),
            ..Services::default()
        })
    };
    let mut inv = inventory();
    let target = inv.hosts.iter_mut().find(|h| h.name == "example-target").unwrap();
    target.routes[0].address = Some("198.51.100.31".into());
    target.routes[0].services = ssh_on(22);
    let mut second = target.routes[0].clone();
    second.priority = 40;
    second.services = ssh_on(2222);
    target.routes.push(second);

    let found = discover(
        &inv,
        "example-origin",
        &[],
        FakeDialer {
            keys: HashMap::from([(SocketAddr::new("198.51.100.31".parse().unwrap(), 2222), TARGET_KEY)]),
            ..FakeDialer::default()
        },
    )
    .await;
    let lan: Vec<(Option<u16>, LinkState)> = found
        .iter()
        .filter(|o| o.to == "example-target" && o.kind == RouteKind::Lan)
        .map(|o| (o.port, o.state))
        .collect();
    assert_eq!(
        lan,
        [(Some(22), LinkState::Down), (Some(2222), LinkState::Up)],
        "{found:#?}"
    );

    let report = plan_routes(&inv, "example-origin", Location::Home, &found, Some("example-target")).unwrap();
    let t = &report.targets[0];
    let selected = &t.routes[t.selected.expect("a route is selected") - 1];
    assert_eq!(selected.class, "lan", "{t:#?}");
    assert!(selected.verified, "{selected:#?}");
    let statuses: Vec<RouteStatus> = t.routes.iter().filter(|r| r.class == "lan").map(|r| r.status).collect();
    assert_eq!(statuses, [RouteStatus::LinkDown, RouteStatus::Viable], "{t:#?}");

    // Positive control: without ports the down observation applies to both routes at the address.
    let legacy: Vec<LinkObservation> = found.into_iter().map(|o| LinkObservation { port: None, ..o }).collect();
    let report = plan_routes(&inv, "example-origin", Location::Home, &legacy, Some("example-target")).unwrap();
    let t = &report.targets[0];
    assert!(
        t.routes
            .iter()
            .filter(|r| r.class == "lan")
            .all(|r| r.status == RouteStatus::LinkDown),
        "{t:#?}"
    );
}

fn interface_with(address: &str) -> Usb4Interface {
    Usb4Interface {
        index: 7,
        guid: "00000000-0000-0000-0000-000000000000".into(),
        alias: "example-usb4".into(),
        addresses: vec![address.parse().unwrap()],
        neighbors: Vec::new(),
    }
}

// Protects: the three USB4 measurement outcomes stay distinct. Disabled discovery reads nothing and plans
// nothing; an unreadable interface list plans nothing ("not measured" is not "down"); a successfully read
// empty list (every cable unplugged) is a measurement, so the declared cable link is recorded down and the
// planner does not keep ranking it ahead of the LAN. Detects: collapsing the empty list into "not
// measured", which left a declared USB4 route selectable after its last cable was unplugged (codex review
// of #560). Positive control: a read list that holds this host's end of the /30 plans a dial.
// Needs: nothing. Breadcrumb: usb4_local_addresses, try_live_usb4_interfaces.
#[tokio::test(start_paused = true)]
async fn an_empty_but_read_usb4_list_records_declared_links_down() {
    let inv = inventory_with_links(
        r#"[{ "id": "example-cable", "kind": "usb4", "a": "example-origin", "b": "example-target" }]"#,
    );
    let plan_with = |local: Option<HashSet<std::net::IpAddr>>| {
        probe_plan(
            &inv,
            "example-origin",
            Location::Home,
            local.as_ref(),
            Some("example-target"),
            &connected,
        )
        .unwrap()
    };
    let usb4_probes = |plan: &[Probe]| plan.iter().filter(|p| p.kind == RouteKind::Usb4).count();

    assert_eq!(usb4_local_addresses(false, || panic!("read although disabled")), None);
    assert_eq!(usb4_local_addresses(true, || None), None);
    assert_eq!(usb4_probes(&plan_with(usb4_local_addresses(true, || None))), 0);

    let empty = usb4_local_addresses(true, || Some(Vec::new()));
    assert_eq!(empty, Some(HashSet::new()));
    let plan = plan_with(empty);
    assert_eq!(usb4_probes(&plan), 1, "{plan:#?}");

    let found = observe(
        Arc::new(FakeDialer {
            keys: HashMap::from([(at("198.51.100.30"), TARGET_KEY)]),
            ..FakeDialer::default()
        }),
        resolver(),
        "example-origin",
        plan,
        &pins(&inv),
        Duration::from_secs(5),
        "2026-12-14T00:00:00Z",
    )
    .await;
    let report = plan_routes(&inv, "example-origin", Location::Home, &found, Some("example-target")).unwrap();
    let t = &report.targets[0];
    assert!(
        t.routes
            .iter()
            .filter(|r| r.class == "usb4")
            .all(|r| r.status == RouteStatus::LinkDown),
        "{t:#?}"
    );
    assert_ne!(
        t.routes[t.selected.expect("a route is selected") - 1].class,
        "usb4",
        "{t:#?}"
    );

    // Positive control: this host's end of the /30 on a read interface plans a real dial.
    let local_end = compute_commutative_pairwise_ipv4("example-origin", "example-target")
        .unwrap()
        .local_ipv4_address;
    let cabled = usb4_local_addresses(true, || Some(vec![interface_with(&local_end)]));
    let plan = plan_with(cabled);
    assert!(
        plan.iter().any(|p| p.kind == RouteKind::Usb4 && p.absent.is_none()),
        "{plan:#?}"
    );
}

// Protects: the key check for an alias that `known_hosts` does not pin. `@revoked` lines revoke a key for every
// host, so pinned_keys_for gathers all of them into every alias; one unrelated revocation must not turn an
// unpinned host into a key mismatch and so reject every route to it (gemini review of #560 at 4eed9495).
// Detects: a check that maps "not the accepted key" to a mismatch without asking whether the alias is pinned.
// Positive controls: a pinned alias that presents another key is still a mismatch, a key revoked by an unrelated
// line is a mismatch whoever presents it, a pinned key that was itself revoked is a mismatch, and a pinned alias
// whose every key was revoked stays pinned (it must not read as unpinned). Needs: nothing.
// Breadcrumb: HostPins::check, known_hosts::pinned_keys_for.
#[test]
fn an_unrelated_revoked_line_does_not_make_an_unpinned_host_a_mismatch() {
    use crate::known_hosts::{parse_known_hosts, pinned_keys_for};
    use base64::Engine as _;
    let b64 = |seed: u8| base64::engine::general_purpose::STANDARD.encode(ed25519_blob(seed));
    let probe = |seed: u8| HostKeyProbe {
        server_ident: "SSH-2.0-fixture".to_string(),
        algorithm: "ssh-ed25519".to_string(),
        key_blob: ed25519_blob(seed),
    };
    let (other_host, revoked_elsewhere, presented) = (b64(21), b64(22), 23u8);
    let pins = |text: &str| HostPins {
        fingerprints: Vec::new(),
        known: pinned_keys_for(
            "example-target",
            &parse_known_hosts(text, std::path::Path::new("known_hosts")),
        ),
    };

    // The reviewed case: another host's pin and an unrelated revocation, nothing for example-target.
    let unpinned = pins(&format!(
        "example-other ssh-ed25519 {other_host}\n@revoked * ssh-ed25519 {revoked_elsewhere}\n"
    ));
    assert!(!unpinned.known.revoked.is_empty() && unpinned.known.accepted.is_empty() && !unpinned.known.alias_pinned);
    assert_eq!(unpinned.check(&probe(presented)), KeyCheck::Unpinned);
    // Same host with no known_hosts content at all.
    assert_eq!(pins("").check(&probe(presented)), KeyCheck::Unpinned);
    // A key that is revoked is refused even for an alias with no pin.
    assert_eq!(unpinned.check(&probe(22)), KeyCheck::Mismatch);

    // Pinned alias, matching and different keys.
    let pinned = pins(&format!(
        "example-target ssh-ed25519 {}\n@revoked * ssh-ed25519 {revoked_elsewhere}\n",
        b64(TARGET_KEY)
    ));
    assert_eq!(pinned.check(&probe(TARGET_KEY)), KeyCheck::Match);
    assert_eq!(pinned.check(&probe(presented)), KeyCheck::Mismatch);
    assert_eq!(pinned.check(&probe(22)), KeyCheck::Mismatch);

    // The pinned key itself revoked: the alias is still pinned, so another key is a mismatch, not unpinned.
    let all_revoked = pins(&format!(
        "example-target ssh-ed25519 {0}\n@revoked * ssh-ed25519 {0}\n",
        b64(TARGET_KEY)
    ));
    assert!(all_revoked.known.accepted.is_empty() && all_revoked.known.alias_pinned);
    assert_eq!(all_revoked.check(&probe(TARGET_KEY)), KeyCheck::Mismatch);
    assert_eq!(all_revoked.check(&probe(presented)), KeyCheck::Mismatch);
}

// Protects: the first example of the codex review of #560 ("Make key negotiation consistent with inventory
// fingerprint precedence"). The inventory pins the server's current ed25519 key; known_hosts holds only an
// older RSA key; the server holds ed25519 alone. The first probe must already offer ed25519, so the hop is
// `up` and `match`. Detects: `HostPins::algorithms` taking the types from known_hosts although the
// inventory's fingerprints govern `check`: it asks for RSA only, the server shares no algorithm, and a
// reachable host with the pinned key is recorded down. (The server-holds-both case is covered by
// the_inventory_pinned_key_is_found_whatever_type_known_hosts_holds, where the retry in `probe_addr`
// hides this defect.) Positive control: with no inventory fingerprints, known_hosts governs and the same
// server is rightly down, because only RSA is offered. Needs: nothing. Breadcrumb: HostPins::algorithms.
#[tokio::test(start_paused = true)]
async fn inventory_fingerprints_choose_the_offered_key_types_not_known_hosts() {
    const ED_KEY: u8 = 21;
    const RSA_KEY: u8 = 22;
    let addr = at("198.51.100.30");
    let probe = Probe {
        to: "example-target".into(),
        kind: RouteKind::Lan,
        address: "198.51.100.30".into(),
        port: 22,
        absent: None,
    };
    let run = |fingerprints: Vec<String>| {
        let probe = probe.clone();
        async move {
            let pins = BTreeMap::from([(
                "example-target".to_string(),
                HostPins {
                    fingerprints,
                    known: PinnedKeys {
                        accepted: vec![("ssh-rsa".to_string(), ed25519_blob(RSA_KEY))],
                        revoked: Vec::new(),
                        alias_pinned: true,
                    },
                },
            )]);
            let dialer = FakeDialer {
                typed: HashMap::from([(addr, vec![("ssh-ed25519", ED_KEY)])]),
                ..FakeDialer::default()
            };
            observe(
                Arc::new(dialer),
                resolver(),
                "example-origin",
                vec![probe],
                &pins,
                Duration::from_secs(5),
                "2026-12-14T00:00:00Z",
            )
            .await
            .remove(0)
        }
    };
    let governed = run(vec![fingerprint(&ed25519_blob(ED_KEY))]).await;
    assert_eq!(
        (governed.state, governed.key_check),
        (LinkState::Up, Some(KeyCheck::Match)),
        "{governed:#?}"
    );
    let known_hosts_only = run(Vec::new()).await;
    assert_eq!(known_hosts_only.state, LinkState::Down, "{known_hosts_only:#?}");
}
