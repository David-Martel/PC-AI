//! Per-run Windows source selection for scoped USB4 SSH.
use super::*;
use std::io;

type ReadPorts = fn() -> Option<Vec<Usb4Interface>>;

#[derive(Clone)]
struct Binding {
    index: u32,
    guid: String,
    ip: Ipv6Addr,
}

fn source_map(local: &PeerTarget, peer: &PeerTarget, ports: &[Usb4Interface]) -> BTreeMap<SocketAddr, Binding> {
    let mut map = BTreeMap::new();
    if !local.known || !peer.known || local.canonical.eq_ignore_ascii_case(&peer.canonical) {
        return map;
    }
    for port in ports.iter().filter(|p| p.index != 0 && !p.guid.is_empty()) {
        for (remote, kind) in &peer.link_locals {
            let Some((local_ip, _)) = local.link_locals.iter().find(|(_, source)| source == kind) else {
                continue;
            };
            if !is_unicast_link_local(local_ip)
                || !is_unicast_link_local(remote)
                || !port.addresses.contains(&IpAddr::V6(*local_ip))
                || port.addresses.contains(&IpAddr::V6(*remote))
            {
                continue;
            }
            let destination = SocketAddr::V6(SocketAddrV6::new(*remote, peer.port, 0, port.index));
            map.insert(
                destination,
                Binding {
                    index: port.index,
                    guid: port.guid.clone(),
                    ip: *local_ip,
                },
            );
        }
    }
    map
}

impl Binding {
    fn check(&self, ports: &[Usb4Interface], source: Option<Ipv6Addr>) -> io::Result<()> {
        let mut matches = ports.iter().filter(|p| p.index == self.index);
        if let Some(port) = matches.next() {
            if matches.next().is_none()
                && port.guid == self.guid
                && source.is_none_or(|ip| port.addresses.contains(&IpAddr::V6(ip)))
            {
                return Ok(());
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AddrNotAvailable,
            "USB4 interface or source changed during SSH selection",
        ))
    }

    async fn open(
        &self,
        addr: SocketAddr,
        source: Option<Ipv6Addr>,
        refresh: ReadPorts,
    ) -> io::Result<tokio::net::TcpStream> {
        // Never fall back through an interface index that has been recycled.
        let ports = tokio::task::spawn_blocking(refresh)
            .await?
            .ok_or_else(|| io::Error::other("cannot refresh USB4 interface identity"))?;
        self.check(&ports, source)?;
        let Some(ip) = source else {
            return TcpDialer.connect(addr).await;
        };
        connect_bound(addr, SocketAddrV6::new(ip, 0, 0, self.index)).await
    }
}

async fn connect_bound(addr: SocketAddr, source: SocketAddrV6) -> io::Result<tokio::net::TcpStream> {
    let socket = tokio::net::TcpSocket::new_v6()?;
    socket.bind(SocketAddr::V6(source))?;
    let stream = socket.connect(addr).await?;
    let _ = stream.set_nodelay(true);
    Ok(stream)
}

async fn prefer_source<T>(
    wait: Duration,
    preferred: impl Future<Output = io::Result<T>>,
    native: impl Future<Output = io::Result<T>>,
) -> io::Result<T> {
    match tokio::time::timeout(wait, preferred).await {
        Ok(Ok(stream)) => Ok(stream),
        _ => native.await,
    }
}

pub(super) struct ScopedDialer {
    sources: BTreeMap<SocketAddr, Binding>,
    wait: Duration,
    refresh: ReadPorts,
}

impl ScopedDialer {
    pub(super) fn new(peer: &PeerTarget, ports: &[Usb4Interface], registry: Option<&Path>, budget: Duration) -> Self {
        let local = (cfg!(windows) && peer.known && !ports.is_empty())
            .then(crate::identity::operating_system_hostname)
            .flatten()
            .and_then(|host| resolve_peer_identity(Some(&host), None, registry).ok());
        let sources = local
            .map(|id| source_map(&PeerTarget::from_identity(&id, peer.port), peer, ports))
            .unwrap_or_default();
        Self {
            sources,
            wait: (budget / 2).min(Duration::from_millis(400)),
            refresh: try_live_usb4_interfaces,
        }
    }
}

impl Dialer for ScopedDialer {
    type Stream = tokio::net::TcpStream;

    fn connect(&self, addr: SocketAddr) -> BoxFuture<io::Result<Self::Stream>> {
        let Some(binding) = self.sources.get(&addr).cloned() else {
            return TcpDialer.connect(addr);
        };
        let wait = self.wait;
        let refresh = self.refresh;
        Box::pin(async move {
            prefer_source(
                wait,
                binding.open(addr, Some(binding.ip), refresh),
                binding.open(addr, None, refresh),
            )
            .await
        })
    }

    fn probe(&self, addr: SocketAddr, algorithms: Vec<String>) -> BoxFuture<Result<HostKeyProbe, ProbeError>> {
        if self.sources.contains_key(&addr) {
            return Box::pin(async {
                Err(io::Error::other("scoped SSH verification requires the held stream").into())
            });
        }
        TcpDialer.probe(addr, algorithms)
    }

    fn probe_for(
        &self,
        addr: SocketAddr,
        stream: &Self::Stream,
        algorithms: Vec<String>,
    ) -> BoxFuture<Result<HostKeyProbe, ProbeError>> {
        let Some(binding) = self.sources.get(&addr).cloned() else {
            return self.probe(addr, algorithms);
        };
        // Both preferred and OS-selected data sockets must be checked via their
        // actual source. A different source cannot authenticate the held path.
        let local = stream.local_addr();
        let refresh = self.refresh;
        Box::pin(async move {
            let SocketAddr::V6(source) = local? else {
                return Err(io::Error::other("expected an IPv6 USB4 source").into());
            };
            if source.scope_id() != 0 && source.scope_id() != binding.index {
                return Err(io::Error::other("USB4 source scope changed").into());
            }
            let mut socket = binding.open(addr, Some(*source.ip()), refresh).await?;
            probe_host_key(&mut socket, &algorithms).await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> Ipv6Addr {
        s.parse().unwrap()
    }

    fn iface() -> Usb4Interface {
        Usb4Interface {
            index: 12,
            guid: "current".into(),
            alias: "test-port".into(),
            addresses: vec![IpAddr::V6(ip("fe80::a")), IpAddr::V6(ip("fe80::b"))],
            neighbors: Vec::new(),
        }
    }

    fn target(name: &str, short: &str, hash: &str) -> PeerTarget {
        PeerTarget {
            canonical: name.into(),
            known: true,
            port: 22,
            link_locals: vec![
                (ip(short), CandidateSource::Usb4ShortLinkLocal),
                (ip(hash), CandidateSource::Usb4HashLinkLocal),
            ],
            ulas: Vec::new(),
            pairwise_v4: None,
            routed_v4: Vec::new(),
        }
    }

    // Protects matching short/hash sources on the current USB4 port. Detects wrong
    // families, missing addresses and cross-port binds. Needs fixture interfaces.
    // Breadcrumb: ssh_connect/source.rs::source_map.
    #[test]
    fn deterministic_sources_are_scoped_and_require_an_assigned_matching_address() {
        let local = target("local", "fe80::a", "fe80::b");
        let mut peer = target("peer", "fe80::c", "fe80::d");
        let mut second = iface();
        second.index = 13;
        second.guid = "other".into();
        second.addresses.pop();
        let map = source_map(&local, &peer, &[iface(), second]);
        let endpoint = |addr, index| SocketAddr::V6(SocketAddrV6::new(ip(addr), 22, 0, index));
        assert_eq!(map.len(), 3);
        assert_eq!(map[&endpoint("fe80::c", 12)].ip, ip("fe80::a"));
        assert_eq!(map[&endpoint("fe80::d", 12)].ip, ip("fe80::b"));
        assert_eq!(map[&endpoint("fe80::c", 13)].guid, "other");
        assert!(!map.contains_key(&endpoint("fe80::d", 13)));
        assert!(!map.contains_key(&endpoint("fe80::9", 12)));
        assert!(!map.contains_key(&endpoint("fd00:db8::1", 12)));
        peer.known = false;
        assert!(source_map(&local, &peer, &[iface()]).is_empty());
    }

    // Protects stale adapter handling for the held data socket and its key probe.
    // Detects an index reused by another GUID or loss of the chosen LLA before
    // verification. Needs only fixtures. Breadcrumb: Binding::check.
    #[test]
    fn replaced_interface_cannot_fall_back_and_probe_must_retain_data_source() {
        let mut port = iface();
        let bind = Binding {
            index: 12,
            guid: port.guid.clone(),
            ip: ip("fe80::a"),
        };
        assert!(bind.check(&[port.clone()], Some(bind.ip)).is_ok());
        assert!(bind.check(&[port.clone()], Some(ip("fe80::7"))).is_err());
        port.guid = "replacement".into();
        assert!(bind.check(&[port], None).is_err());
        assert!(bind.check(&[], Some(bind.ip)).is_err());
    }

    // Protects bounded OS fallback when preferred TCP stalls or fails before the key
    // probe. Detects consuming the deadline before native dialing or dialing twice
    // on success. Needs a paused Tokio clock only. Breadcrumb: prefer_source.
    #[tokio::test(start_paused = true)]
    async fn preferred_source_stall_and_refusal_allow_native_within_budget() {
        let wait = Duration::from_millis(50);
        let start = Instant::now();
        let winner = prefer_source(wait, std::future::pending(), async { Ok("native") })
            .await
            .unwrap();
        assert_eq!(winner, "native");
        assert_eq!(start.elapsed(), wait);
        let never = std::future::pending::<io::Result<()>>;
        let stalled = prefer_source(wait, never(), never());
        assert!(tokio::time::timeout(wait * 2, stalled).await.is_err());
        assert_eq!(start.elapsed(), wait * 3);
        let refused = async { Err(io::ErrorKind::AddrNotAvailable.into()) };
        assert_eq!(prefer_source(wait, refused, async { Ok(2) }).await.unwrap(), 2);
        assert_eq!(
            prefer_source(wait, async { Ok(1) }, async { panic!("extra dial") })
                .await
                .unwrap(),
            1
        );
    }

    // Protects held socket and SSH probe pairing. Detects unbound verification
    // after a stale GUID, rejecting a real native fallback, and a stalled probe
    // ignoring cancellation. Needs IPv6 loopback and the in-memory SSH fixture.
    // Breadcrumb: ScopedDialer::connect and ScopedDialer::probe_for.
    #[tokio::test]
    async fn bound_and_native_data_sockets_use_their_actual_source_for_the_probe() {
        use crate::ssh_wire::tests::{ed25519_blob, fake_server};
        tokio::time::timeout(Duration::from_secs(8), async {
            let listener = tokio::net::TcpListener::bind("[::1]:0").await.unwrap();
            let destination = listener.local_addr().unwrap();
            let algorithms = || vec!["ssh-ed25519".to_string()];
            for source in [Ipv6Addr::LOCALHOST, ip("fe80::a")] {
                // Loopback needs no zone. The second iteration loses the preferred
                // source and must recover through the still-current interface.
                let binding = Binding {
                    index: 0,
                    guid: "loop".into(),
                    ip: source,
                };
                let mut client = ScopedDialer {
                    sources: BTreeMap::from([(destination, binding)]),
                    wait: Duration::from_secs(1),
                    refresh: || {
                        Some(vec![Usb4Interface {
                            index: 0,
                            guid: "loop".into(),
                            addresses: vec![IpAddr::V6(Ipv6Addr::LOCALHOST)],
                            ..iface()
                        }])
                    },
                };
                let held = client.connect(destination).await.unwrap();
                let (_server, origin) = listener.accept().await.unwrap();
                assert_eq!(held.local_addr().unwrap(), origin);
                assert!(client.probe(destination, algorithms()).await.is_err());
                let verify = client.probe_for(destination, &held, algorithms());
                let server = async {
                    let (socket, probe) = listener.accept().await.unwrap();
                    assert_eq!(probe.ip(), origin.ip());
                    assert_ne!(probe.port(), origin.port());
                    fake_server(socket, &["SSH-2.0-test"], "ssh-ed25519", ed25519_blob(9)).await
                };
                let (result, _) = tokio::join!(verify, server);
                assert_eq!(result.unwrap().key_blob, ed25519_blob(9));
                let stalled = client.probe_for(destination, &held, algorithms());
                let (timed, accepted) = tokio::join!(
                    tokio::time::timeout(Duration::from_millis(250), stalled),
                    listener.accept()
                );
                let _pending = accepted.unwrap();
                assert!(timed.is_err());
                client.refresh = || Some(Vec::new());
                assert!(client.probe_for(destination, &held, algorithms()).await.is_err());
                assert!(client.connect(destination).await.is_err());
            }
        })
        .await
        .expect("both socket pairs must finish before the outer deadline");
    }
}
