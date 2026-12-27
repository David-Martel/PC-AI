//! Controls for the USB4 pairwise /30 candidate in `pcai-tb connect`. Review register:
//! tests/ssh-resolver-review.json.
//!
//! Synthetic only: `example-*` names; every IPv4 address is derived by `compute_commutative_pairwise_ipv4`.

use super::*;
use crate::identity::compute_commutative_pairwise_ipv4;

const LOCAL: &str = "example-local";
const PEER: &str = "example-peer";

/// This host's and the peer's ends of their /30 (`None` only if the derivation failed).
fn pair() -> Option<(Ipv4Addr, Ipv4Addr)> {
    let p = compute_commutative_pairwise_ipv4(LOCAL, PEER).ok()?;
    Some((p.local_ipv4_address.parse().ok()?, p.peer_ipv4_address.parse().ok()?))
}

fn peer() -> PeerTarget {
    PeerTarget {
        canonical: PEER.to_string(),
        known: true,
        port: 22,
        link_locals: vec![(
            Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0xd700, 2),
            CandidateSource::Usb4ShortLinkLocal,
        )],
        ulas: Vec::new(),
        pairwise_v4: None,
        routed_v4: Vec::new(),
    }
}

/// An egress lookup that routes the peer's end of the /30 out from this host's end, as over the cable.
fn over_the_cable(local: Ipv4Addr) -> impl Fn(IpAddr) -> Option<IpAddr> {
    move |dst| matches!(dst, IpAddr::V4(_)).then_some(IpAddr::V4(local))
}

fn iface(index: u32, v4: Option<Ipv4Addr>) -> Usb4Interface {
    let mut addresses = vec![IpAddr::V6(Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0xd700, 1))];
    addresses.extend(v4.map(IpAddr::V4));
    Usb4Interface {
        index,
        guid: format!("example-guid-{index}"),
        alias: format!("Ethernet {index}"),
        addresses,
        neighbors: Vec::new(),
    }
}

// Protects: `connect --path usb4` reaches a peer over a cable that carries only the pairwise /30. With this
// host's end of the /30 on a live USB4 interface, the peer's end is the first USB4 candidate, bound to that
// interface. Detects: USB4 candidates that are IPv6 only, so every USB4 attempt timed out on such a cable
// and `<host>-tb` failed while `fabric discover` and the relay's second hop verified the same /30 (#559
// follow-up). Positive control: the IPv6 link-local candidates are still listed after it. Needs: nothing.
// Breadcrumb: PeerTarget::with_pairwise_v4, usb4_candidates.
#[test]
fn the_pairwise_ipv4_end_is_the_first_usb4_candidate_on_the_cabled_interface() {
    let (local, peer_v4) = pair().expect("the pair derives");
    let target = peer().with_pairwise_v4(LOCAL);
    assert_eq!(target.pairwise_v4, Some((local, peer_v4)));
    let got = usb4_candidates(&target, &[iface(29, Some(local))], &over_the_cable(local));
    let first = got.first().expect("candidates");
    assert_eq!(first.source, CandidateSource::Usb4PairwiseIpv4, "{got:?}");
    assert_eq!(first.addr, SocketAddr::new(IpAddr::V4(peer_v4), 22));
    assert_eq!(first.class, PathClass::Usb4);
    assert_eq!(first.interface.as_ref().map(|i| i.index), Some(29));
    assert!(got.iter().any(|c| c.source == CandidateSource::Usb4ShortLinkLocal));
}

// Protects: the /30 is tried only on the interface that holds this host's end of it. An interface without
// it (another cable, or none) gets no IPv4 candidate, nor does a peer whose pair could not be derived (the
// local name equals the peer's). Detects: dialling the /30 over a routed or transit path and calling it
// USB4. Positive control: the same peer on the cabled interface gets the candidate. Needs: nothing.
// Breadcrumb: usb4_candidates.
#[test]
fn the_pairwise_ipv4_candidate_needs_this_hosts_end_on_the_interface() {
    let (local, _) = pair().expect("the pair derives");
    let target = peer().with_pairwise_v4(LOCAL);
    let elsewhere = usb4_candidates(&target, &[iface(7, None)], &over_the_cable(local));
    assert!(
        elsewhere.iter().all(|c| c.source != CandidateSource::Usb4PairwiseIpv4),
        "{elsewhere:?}"
    );
    let same_name = peer().with_pairwise_v4(PEER);
    assert_eq!(same_name.pairwise_v4, None);
    let cabled = usb4_candidates(
        &target,
        &[iface(7, None), iface(8, Some(local))],
        &over_the_cable(local),
    );
    let v4: Vec<&Candidate> = cabled
        .iter()
        .filter(|c| c.source == CandidateSource::Usb4PairwiseIpv4)
        .collect();
    assert_eq!(v4.len(), 1, "{cabled:?}");
    assert_eq!(v4[0].interface.as_ref().map(|i| i.index), Some(8));
}

// Protects: the /30 is a USB4 candidate only when the OS would send to the peer's end from this host's end.
// Holding the address on the cabled interface is not enough: a more specific LAN or VPN route can carry the
// peer's end elsewhere, and the TCP dial passes only the destination. Detects: `--path usb4` connecting over
// another transport and caching it as USB4 when the pinned key matches anyway (codex review of #563).
// Positive control: the same interface with egress from this host's end gets the candidate. Needs: nothing
// (the egress lookup is injected). Breadcrumb: usb4_candidates, os_egress_source.
#[test]
fn the_pairwise_ipv4_candidate_needs_egress_from_this_hosts_end() {
    let (local, _) = pair().expect("the pair derives");
    let target = peer().with_pairwise_v4(LOCAL);
    let cabled = [iface(29, Some(local))];
    let lan_source = IpAddr::V4(Ipv4Addr::new(192, 0, 2, 50));
    let has_v4 = |c: &[Candidate]| c.iter().any(|c| c.source == CandidateSource::Usb4PairwiseIpv4);
    assert!(
        !has_v4(&usb4_candidates(&target, &cabled, &|_| Some(lan_source))),
        "wrong interface"
    );
    assert!(!has_v4(&usb4_candidates(&target, &cabled, &|_| None)), "no route");
    let got = usb4_candidates(&target, &cabled, &over_the_cable(local));
    assert!(has_v4(&got), "{got:?}");
    assert!(got.iter().any(|c| c.source == CandidateSource::Usb4ShortLinkLocal));
}
