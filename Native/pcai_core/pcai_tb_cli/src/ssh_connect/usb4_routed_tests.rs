//! Controls for the routed USB4 candidate in `pcai-tb connect`: a peer one hop away behind another fleet
//! host. Review register: tests/ssh-resolver-review.json.
//!
//! Synthetic only: `example-*` names; every private IPv4 address is derived by
//! `compute_commutative_pairwise_ipv4`. The chain is example-local <-> example-relay <-> example-target.

use super::*;
use crate::identity::compute_commutative_pairwise_ipv4;

const LOCAL: &str = "example-local";
const RELAY: &str = "example-relay";
const TARGET: &str = "example-target";

/// `a`'s and `b`'s ends of their /30.
fn link(a: &str, b: &str) -> (Ipv4Addr, Ipv4Addr) {
    let p = compute_commutative_pairwise_ipv4(a, b).expect("distinct names");
    (
        p.local_ipv4_address.parse().expect("local end"),
        p.peer_ipv4_address.parse().expect("peer end"),
    )
}

fn registry() -> Vec<String> {
    [LOCAL, RELAY, TARGET].map(String::from).to_vec()
}

fn target() -> PeerTarget {
    PeerTarget {
        canonical: TARGET.to_string(),
        known: true,
        port: 22,
        link_locals: vec![(
            Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0xd700, 3),
            CandidateSource::Usb4ShortLinkLocal,
        )],
        ulas: Vec::new(),
        pairwise_v4: None,
        routed_v4: Vec::new(),
    }
    .with_pairwise_v4(LOCAL)
    .with_routed_v4_in(LOCAL, &registry(), &PairwisePool::builtin())
}

fn iface(index: u32, v4: Ipv4Addr) -> Usb4Interface {
    Usb4Interface {
        index,
        guid: format!("example-guid-{index}"),
        alias: format!("Ethernet {index}"),
        addresses: vec![
            IpAddr::V6(Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0xd700, 1)),
            IpAddr::V4(v4),
        ],
        neighbors: vec![Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0xd700, 2)],
    }
}

/// The cable to the relay, carrying this host's end of its /30 with the relay.
fn cable() -> Usb4Interface {
    iface(29, link(LOCAL, RELAY).0)
}

/// An OS route table: each listed destination leaves from the paired source, everything else from the LAN.
fn routes(table: Vec<(Ipv4Addr, Ipv4Addr)>) -> impl Fn(IpAddr) -> Option<IpAddr> {
    move |dst| {
        let lan = Ipv4Addr::new(192, 0, 2, 50);
        let src = table.iter().find(|(d, _)| IpAddr::V4(*d) == dst).map(|(_, s)| *s);
        Some(IpAddr::V4(src.unwrap_or(lan)))
    }
}

/// The host route a transit plan installs: the target's end of relay<->target, via the relay's cable.
fn transit_route() -> (Ipv4Addr, Ipv4Addr) {
    (link(RELAY, TARGET).1, link(LOCAL, RELAY).0)
}

fn routed(candidates: &[Candidate]) -> Vec<&Candidate> {
    candidates
        .iter()
        .filter(|c| c.source == CandidateSource::Usb4Routed)
        .collect()
}

// Protects: plain `connect` finds a peer one hop away over USB4. With a host route to the target's end of the
// /30 it shares with the relay, leaving from this host's address on the cable, that end is a USB4 candidate
// bound to the cabled interface, ahead of the link-locals and of the relay's neighbour lead. Detects: USB4
// candidates limited to direct cables, so `connect` fell through to the LAN or tailnet although a USB4 path
// ten times as fast was routed. Positive control: the link-local and neighbour candidates are still listed.
// Needs: nothing (the route table is injected). Breadcrumb: PeerTarget::with_routed_v4_in, usb4_candidates.
#[test]
fn a_routed_peer_behind_another_fleet_host_is_a_usb4_candidate() {
    let got = usb4_candidates(&target(), &[cable()], &routes(vec![transit_route()]));
    let first = got.first().expect("candidates");
    assert_eq!(first.source, CandidateSource::Usb4Routed, "{got:?}");
    assert_eq!(first.addr, SocketAddr::new(IpAddr::V4(link(RELAY, TARGET).1), 22));
    assert_eq!(first.class, PathClass::Usb4);
    assert_eq!(first.interface.as_ref().map(|i| i.index), Some(29));
    assert_eq!(routed(&got).len(), 1, "{got:?}");
    assert!(got.iter().any(|c| c.source == CandidateSource::Usb4ShortLinkLocal));
    assert!(got.iter().any(|c| c.source == CandidateSource::Usb4Neighbor));
    assert_eq!(
        serde_json::to_value(first.source).expect("serializes"),
        serde_json::json!("usb4-routed")
    );
}

// Protects: a direct cable to the target stays ahead of a routed path to it, also when the direct cable is on
// a later interface than the relay's. Detects: a longer path through a third host winning over the cable.
// Positive control: both candidates are present. Needs: nothing. Breadcrumb: usb4_candidates.
#[test]
fn the_direct_pairwise_end_stays_ahead_of_a_routed_one() {
    let (here, there) = link(LOCAL, TARGET);
    let table = vec![transit_route(), (there, here)];
    let got = usb4_candidates(&target(), &[cable(), iface(30, here)], &routes(table));
    let order: Vec<CandidateSource> = got.iter().take(2).map(|c| c.source).collect();
    assert_eq!(
        order,
        [CandidateSource::Usb4PairwiseIpv4, CandidateSource::Usb4Routed],
        "{got:?}"
    );
}

// Protects: the routed end is a candidate only when the OS would send to it from a live USB4 interface's own
// address. A route that leaves over the LAN, and no route at all, give none. Detects: a LAN or VPN path
// labelled USB4, then cached and preferred as such. Positive control: the same peer and cable with the host
// route over the cable gets the candidate. Needs: nothing. Breadcrumb: usb4_candidates, os_egress_source.
#[test]
fn a_routed_end_needs_egress_from_a_usb4_interfaces_own_address() {
    let proven = usb4_candidates(&target(), &[cable()], &routes(vec![transit_route()]));
    assert_eq!(routed(&proven).len(), 1, "{proven:?}");
    let over_lan = usb4_candidates(&target(), &[cable()], &routes(Vec::new()));
    assert!(routed(&over_lan).is_empty(), "{over_lan:?}");
    let no_route = usb4_candidates(&target(), &[cable()], &|_| None);
    assert!(routed(&no_route).is_empty(), "{no_route:?}");
    assert!(routed(&usb4_candidates(&target(), &[], &routes(vec![transit_route()]))).is_empty());
}

// Protects: the derived ends come from the registry's other hosts only, and never name this host. The relay
// gives one address; this host and the target give none; a connect to this host itself derives nothing; and an
// address one of this host's USB4 interfaces holds is not dialled even though the OS "sends" to it from
// itself. Detects: connecting to oneself and reporting it as the peer, or deriving a pair of equal names.
// Positive control: the relay's address is derived, and the same route on an interface that does not hold it
// gives a candidate. Needs: nothing. Breadcrumb: PeerTarget::with_routed_v4_in, usb4_candidates.
#[test]
fn routed_ends_exclude_the_target_this_host_and_own_addresses() {
    assert_eq!(target().routed_v4, [link(RELAY, TARGET).1]);
    let mut itself = target();
    itself.routed_v4.clear();
    let itself = itself.with_routed_v4_in(TARGET, &registry(), &PairwisePool::builtin());
    assert!(itself.routed_v4.is_empty(), "{itself:?}");
    let (end, source) = transit_route();
    let holder = iface(30, end);
    let own = usb4_candidates(&target(), &[cable(), holder], &routes(vec![(end, end)]));
    assert!(routed(&own).is_empty(), "{own:?}");
    let other = usb4_candidates(&target(), &[cable()], &routes(vec![(end, source)]));
    assert_eq!(routed(&other).len(), 1, "{other:?}");
}

// Protects: a remembered routed path is used only while this run's egress proof still builds it. Detects: a
// hint dialling the routed address over the LAN after the transit route was removed. Positive control: with
// the route back the hint is used. Needs: nothing. Breadcrumb: hint_candidate.
#[test]
fn a_routed_hint_is_dropped_when_the_route_is_gone() {
    let hint = PathHint {
        class: PathClass::Usb4,
        source: CandidateSource::Usb4Routed,
        address: IpAddr::V4(link(RELAY, TARGET).1),
        port: 22,
        interface_guid: Some(cable().guid),
        interface_index: Some(29),
        fingerprint: String::new(),
        recorded_utc: "2026-12-26T00:00:00Z".into(),
    };
    let ports = [cable()];
    let allowed = [PathClass::Usb4];
    let gone = usb4_candidates(&target(), &ports, &routes(Vec::new()));
    let (used, status) = hint_candidate(&hint, 22, &allowed, &ports, &gone);
    assert!(used.is_none(), "{used:?}");
    assert_eq!(status, HintStatus::DroppedEgressUnproven);
    let back = usb4_candidates(&target(), &ports, &routes(vec![transit_route()]));
    let (used, status) = hint_candidate(&hint, 22, &allowed, &ports, &back);
    assert_eq!(status, HintStatus::Used);
    assert_eq!(used.map(|c| c.source), Some(CandidateSource::Usb4Routed));
}
