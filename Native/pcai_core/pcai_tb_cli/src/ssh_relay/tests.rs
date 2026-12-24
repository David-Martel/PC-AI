//! Relay path class controls. Review register: tests/ssh-relay-review.json.
//!
//! Synthetic only: `example-*` names, documentation addresses, generated ed25519 blobs.

use super::*;
use crate::identity::compute_commutative_pairwise_ipv4;
use crate::known_hosts::{parse_known_hosts, pinned_keys_for};
use crate::ssh_connect::CandidateSource;
use crate::ssh_wire::tests::ed25519_blob;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Mutex;

fn pins_for(alias: &str, seed: u8) -> PinnedKeys {
    let key = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, ed25519_blob(seed));
    pinned_keys_for(
        alias,
        &parse_known_hosts(&format!("{alias} ssh-ed25519 {key}\n"), Path::new("kh")),
    )
}

fn probe_with(seed: u8) -> HostKeyProbe {
    HostKeyProbe {
        server_ident: "SSH-2.0-fake".into(),
        algorithm: "ssh-ed25519".into(),
        key_blob: ed25519_blob(seed),
    }
}

/// Direct paths: an address answers only when it has a key seed.
struct FakeDialer {
    keys: HashMap<SocketAddr, u8>,
}

impl Dialer for FakeDialer {
    type Stream = ();
    fn connect(&self, addr: SocketAddr) -> BoxFuture<std::io::Result<()>> {
        let up = self.keys.contains_key(&addr);
        Box::pin(async move {
            if up {
                Ok(())
            } else {
                Err(std::io::Error::from(std::io::ErrorKind::ConnectionRefused))
            }
        })
    }
    fn probe(
        &self,
        addr: SocketAddr,
        _algorithms: Vec<String>,
    ) -> BoxFuture<Result<HostKeyProbe, crate::ssh_wire::ProbeError>> {
        let seed = self.keys.get(&addr).copied();
        Box::pin(async move {
            seed.map(probe_with)
                .ok_or_else(|| crate::ssh_wire::ProbeError::Io(std::io::ErrorKind::TimedOut.into()))
        })
    }
}

/// Relays: per relay name, a key seed, an error, or a hang. Records what was launched.
#[derive(Default)]
struct FakeLauncher {
    by_relay: HashMap<String, Option<u8>>,
    hang: Vec<String>,
    launched: Mutex<Vec<String>>,
}

impl RelayLauncher for FakeLauncher {
    fn probe(&self, cmd: RelayCommand, _algorithms: Vec<String>) -> BoxFuture<Result<HostKeyProbe, String>> {
        let relay = cmd.args.last().cloned().unwrap_or_default();
        self.launched.lock().unwrap().push(relay.clone());
        let hang = self.hang.contains(&relay);
        let result = match self.by_relay.get(&relay) {
            Some(Some(seed)) => Ok(probe_with(*seed)),
            _ => Err(format!("channel open failed through {relay}")),
        };
        Box::pin(async move {
            if hang {
                tokio::time::sleep(Duration::from_secs(3600)).await;
            }
            result
        })
    }
}

const LAN: &str = "192.0.2.10:22";
const TAILNET: &str = "100.127.254.10:22";

fn candidates(classes: &[PathClass]) -> (Vec<Candidate>, Vec<LateCandidates>) {
    let mut out = Vec::new();
    for class in classes {
        let (addr, source) = match class {
            PathClass::Lan => (LAN, CandidateSource::LanDns),
            PathClass::Tailnet => (TAILNET, CandidateSource::TailnetDns),
            PathClass::Usb4 => continue,
        };
        out.push(Candidate {
            addr: addr.parse().unwrap(),
            class: *class,
            source,
            interface: None,
            hinted: false,
        });
    }
    (out, Vec::new())
}

fn plans(specs: &[&str]) -> Vec<RelayPlan> {
    specs
        .iter()
        .map(|raw| {
            let spec = RelaySpec::parse(raw).unwrap();
            let address = spec.target_address("example-target", "lan.example.invalid");
            let plan = address.and_then(|a| {
                let cmd = relay_command(
                    Path::new("ssh"),
                    Path::new("pcai-tb"),
                    &spec,
                    &a,
                    22,
                    Duration::from_secs(10),
                    &RelayPassthrough::default(),
                )?;
                Ok((a, cmd))
            });
            (spec, plan)
        })
        .collect()
}

fn budgets() -> Budgets {
    Budgets {
        total: Duration::from_secs(50),
        direct: Duration::from_secs(15),
        per_relay: Duration::from_secs(15),
    }
}

fn via(specs: &[&str]) -> Vec<RelaySpec> {
    specs.iter().map(|s| RelaySpec::parse(s).unwrap()).collect()
}

const ALL: [PathClass; 3] = [PathClass::Usb4, PathClass::Lan, PathClass::Tailnet];

// Protects: a roaming client can opt into the cable before trying local Wi-Fi.
// Detects: an ignored flag, a missing relay or an accidental change to the default order.
// Needs: synthetic arguments only. Breadcrumb: ssh_connect::parse_connect_args.
#[test]
fn usb4_relay_preference_requires_an_explicit_relay() {
    use crate::ssh_connect::parse_connect_args;
    let mut args = vec!["example-target".to_string(), "--prefer-usb4-relay".to_string()];
    assert!(parse_connect_args(&args).is_err());
    args.extend(["--via".to_string(), "example-relay:lan".to_string()]);
    let parsed = parse_connect_args(&args).expect("a named LAN relay is allowed");
    assert!(parsed.prefer_usb4_relay);
    assert_eq!(parsed.paths, ALL);
    assert_eq!(parsed.via, via(&["example-relay:lan"]));
    assert_eq!(parsed.relay_plan(false, false), (usb4_relay_phases(&ALL), true));
    assert_eq!(
        parsed.relay_plan(true, false),
        (vec![Phase::Direct(ALL.to_vec())], false)
    );
    assert_eq!(
        parsed.relay_plan(false, true),
        (phase_plan(&ALL, &parsed.via, false, true), false)
    );
    args.remove(1);
    assert!(!parse_connect_args(&args).unwrap().prefer_usb4_relay);
}

// Protects: direct LAN remains usable if the cable to a relay is unplugged.
// Detects: a relay that quietly uses Wi-Fi, a lost LAN fallback, or an excluded path restored.
// Needs: no live peers. Breadcrumb: ssh_relay::usb4_relay_phases and relay_command.
#[test]
fn cable_first_keeps_lan_fallback_and_limits_the_first_hop() {
    use PathClass::{Lan, Tailnet, Usb4};
    assert_eq!(
        usb4_relay_phases(&ALL),
        [
            Phase::Direct(vec![Usb4]),
            Phase::Relays,
            Phase::Direct(vec![Lan]),
            Phase::Direct(vec![Tailnet])
        ]
    );
    assert_eq!(usb4_relay_phases(&[Lan]), [Phase::Relays, Phase::Direct(vec![Lan])]);
    let pass = RelayPassthrough {
        usb4_only: true,
        ..RelayPassthrough::default()
    };
    let cmd = relay_command(
        Path::new("ssh"),
        Path::new("pcai-tb"),
        &RelaySpec::parse("example-relay:lan").unwrap(),
        "example-target.lan.example.invalid",
        22,
        Duration::from_secs(5),
        &pass,
    )
    .unwrap();
    let proxy = cmd.args.iter().find(|arg| arg.starts_with("ProxyCommand=")).unwrap();
    assert!(proxy.ends_with("--path usb4"), "{proxy}");
}

// Protects: a working Wi-Fi route is held in reserve while the cable is available.
// Detects: early direct LAN selection or a failed relay that skips the verified LAN fallback.
// Needs: fake pinned endpoints and a paused clock. Breadcrumb: ssh_relay::select_route.
#[tokio::test(start_paused = true)]
async fn unplugged_relay_returns_to_lan_before_overlay() {
    let pins = pins_for("example-target", 7);
    let dialer = Arc::new(FakeDialer {
        keys: HashMap::from([(LAN.parse().unwrap(), 7), (TAILNET.parse().unwrap(), 7)]),
    });
    for key in [Some(7), None, Some(9)] {
        let launcher = Arc::new(FakeLauncher {
            by_relay: HashMap::from([("example-relay".to_string(), key)]),
            ..FakeLauncher::default()
        });
        let result = select_route(
            Arc::clone(&dialer),
            launcher,
            &usb4_relay_phases(&ALL),
            candidates,
            plans(&["example-relay"]),
            &pins,
            &RaceConfig::default(),
            &budgets(),
            &Diagnostics::default(),
        )
        .await;
        match result {
            Ok(Selected::Relay(_)) => assert_eq!(key, Some(7)),
            Ok(Selected::Direct(win, _)) => {
                assert_ne!(key, Some(7));
                assert_eq!(win.candidate.class, PathClass::Lan);
            }
            Err(f) => panic!("no verified path: {}", f.reason()),
        }
    }
}

// Protects: with `--via`, a host whose direct LAN path is down is reached through the relay before
// the tailnet, and the tailnet still wins when no relay verifies. Detects: a connector that ignores
// `--via` and falls straight to the tailnet (the behaviour before the relay class: this test then
// selected the tailnet and failed). Positive control: the LAN path, when up, wins with no relay
// launched. Needs: nothing (fake dialer and fake relay launcher, paused clock).
// Breadcrumb: phase_plan, select_route.
#[tokio::test(start_paused = true)]
async fn direct_lan_down_selects_the_relay_before_the_tailnet() {
    let pins = pins_for("example-target", 7);
    let dialer = Arc::new(FakeDialer {
        keys: HashMap::from([(TAILNET.parse().unwrap(), 7)]),
    });
    let launcher = Arc::new(FakeLauncher {
        by_relay: HashMap::from([("example-relay".to_string(), Some(7))]),
        ..FakeLauncher::default()
    });
    let phases = phase_plan(&ALL, &via(&["example-relay"]), false, false);
    let got = select_route(
        Arc::clone(&dialer),
        Arc::clone(&launcher),
        &phases,
        candidates,
        plans(&["example-relay"]),
        &pins,
        &RaceConfig::default(),
        &budgets(),
        &Diagnostics::default(),
    )
    .await;
    match got {
        Ok(Selected::Relay(win)) => {
            assert_eq!(win.spec.relay, "example-relay");
            assert_eq!(win.attempts.last().unwrap().outcome, "verified");
        }
        Ok(Selected::Direct(win, _)) => panic!("selected direct {:?}, not the relay", win.candidate.class),
        Err(f) => panic!("nothing selected: {}", f.reason()),
    }

    // The relay cannot reach the target: the tailnet is the fallback.
    let dead = Arc::new(FakeLauncher {
        by_relay: HashMap::from([("example-relay".to_string(), None)]),
        ..FakeLauncher::default()
    });
    let got = select_route(
        Arc::clone(&dialer),
        dead,
        &phases,
        candidates,
        plans(&["example-relay"]),
        &pins,
        &RaceConfig::default(),
        &budgets(),
        &Diagnostics::default(),
    )
    .await;
    // The failed relay is still reported next to the tailnet that won.
    assert!(matches!(got, Ok(Selected::Direct(ref w, ref tried))
        if w.candidate.class == PathClass::Tailnet && tried.len() == 1 && tried[0].via == "example-relay"));

    // Positive control: the LAN answers, so no relay is launched.
    let lan_up = Arc::new(FakeDialer {
        keys: HashMap::from([(LAN.parse().unwrap(), 7), (TAILNET.parse().unwrap(), 7)]),
    });
    let watched = Arc::new(FakeLauncher::default());
    let got = select_route(
        lan_up,
        Arc::clone(&watched),
        &phases,
        candidates,
        plans(&["example-relay"]),
        &pins,
        &RaceConfig::default(),
        &budgets(),
        &Diagnostics::default(),
    )
    .await;
    assert!(
        matches!(got, Ok(Selected::Direct(ref w, ref tried)) if w.candidate.class == PathClass::Lan && tried.is_empty())
    );
    assert!(watched.launched.lock().unwrap().is_empty());
}

// Protects: a relay that reaches a machine whose key is not pinned for the target is skipped (with
// a warning) and the next relay, which presents the pinned key, is used. Its twin, the same relay
// alone, selects nothing. Detects: a relay chosen on reachability alone, which would hand the
// session to whatever answers at the derived address. Needs: nothing. Breadcrumb: try_relays.
#[tokio::test(start_paused = true)]
async fn a_relay_reaching_the_wrong_key_is_skipped_for_the_next_relay() {
    let pins = pins_for("example-target", 7);
    let launcher = Arc::new(FakeLauncher {
        by_relay: HashMap::from([
            ("example-impostor-relay".to_string(), Some(9)),
            ("example-relay".to_string(), Some(7)),
        ]),
        ..FakeLauncher::default()
    });
    let deadline = Instant::now() + Duration::from_secs(50);
    let win = try_relays(
        Arc::clone(&launcher),
        plans(&["example-impostor-relay", "example-relay"]),
        &pins,
        Duration::from_secs(15),
        deadline,
        false,
    )
    .await
    .expect("the pinned relay verifies");
    assert_eq!(win.spec.relay, "example-relay");
    assert_eq!(win.attempts[0].outcome, "host key Mismatch");
    assert!(win.attempts[0].fingerprint.is_some());

    let alone = try_relays(
        launcher,
        plans(&["example-impostor-relay"]),
        &pins,
        Duration::from_secs(15),
        deadline,
        false,
    )
    .await;
    assert!(alone.is_err());
}

// Protects: a relay that hangs is cut off at its own budget, so the next relay (and the tailnet
// after it) still get time inside the whole deadline. Detects: one dead relay consuming the
// selection deadline, as a 21 s banner timeout through a Wi-Fi relay would. Needs: paused clock.
// Breadcrumb: try_relays (per_relay.min(deadline - now)).
#[tokio::test(start_paused = true)]
async fn a_hanging_relay_is_bounded_by_its_own_budget() {
    let pins = pins_for("example-target", 7);
    let launcher = Arc::new(FakeLauncher {
        by_relay: HashMap::from([
            ("example-slow-relay".to_string(), Some(7)),
            ("example-relay".to_string(), Some(7)),
        ]),
        hang: vec!["example-slow-relay".to_string()],
        ..FakeLauncher::default()
    });
    let start = Instant::now();
    let win = try_relays(
        launcher,
        plans(&["example-slow-relay", "example-relay"]),
        &pins,
        Duration::from_secs(15),
        start + Duration::from_secs(50),
        false,
    )
    .await
    .expect("the second relay verifies");
    assert_eq!(win.spec.relay, "example-relay");
    assert!(
        win.attempts[0].outcome.starts_with("timed out after 15000"),
        "{:?}",
        win.attempts[0]
    );
    assert!(start.elapsed() < Duration::from_secs(16));
}

// Protects: the phase order (home: direct USB4 and LAN, relays, tailnet last; away: tailnet before relays)
// and the one-hop rule: inside
// a relay's own first hop (`PCAI_TB_RELAY_DEPTH` set) `--via` is ignored. Detects: a relay child that
// relays again (unbounded recursion through the fleet). Positive control: without `--via` the plan is
// the single race of before. Needs: nothing. Breadcrumb: phase_plan.
#[test]
fn phases_put_relays_between_the_lan_and_the_tailnet_and_stop_at_one_hop() {
    let v = via(&["example-relay"]);
    assert_eq!(
        phase_plan(&ALL, &v, false, false),
        [
            Phase::Direct(vec![PathClass::Usb4, PathClass::Lan]),
            Phase::Relays,
            Phase::Direct(vec![PathClass::Tailnet]),
        ]
    );
    assert_eq!(phase_plan(&ALL, &v, true, false), [Phase::Direct(ALL.to_vec())]);
    // Away (owner order: usb4, tailnet, jump) the tailnet comes before the relays.
    assert_eq!(
        phase_plan(&ALL, &v, false, true),
        [
            Phase::Direct(vec![PathClass::Usb4, PathClass::Lan]),
            Phase::Direct(vec![PathClass::Tailnet]),
            Phase::Relays,
        ]
    );
    assert_eq!(phase_plan(&ALL, &[], false, false), [Phase::Direct(ALL.to_vec())]);
    assert_eq!(
        phase_plan(&[PathClass::Tailnet], &v, false, false),
        [Phase::Relays, Phase::Direct(vec![PathClass::Tailnet])]
    );
}

// Protects: what a relay dials and how it is reached. A USB4 second hop is the derived pairwise
// address (no stored address), a LAN second hop is the target's LAN name, and the relay's own first
// hop is restricted to `--path usb4,lan` under BatchMode. A relay named by a registry alias is the same
// relay: it derives the same address, and an alias of the target is refused like the target. Paths in
// the ProxyCommand are quoted with `%` doubled (ssh expands `%p` even inside quotes), and a path the
// quoting cannot carry is refused. Detects: a relay tunnel through the tailnet or another relay, an
// interactive prompt on the ProxyCommand's stdio, a relay hop that would accept a new host key, a stored
// address, an alias deriving another /30 (review finding on #559), or a `%p` in a path rewritten to the
// port. Needs: nothing. Breadcrumb: RelaySpec::target_address, RelaySpec::canonicalized, relay_command.
#[test]
fn relay_specs_derive_the_second_hop_and_restrict_the_first() {
    let usb4 = RelaySpec::parse("Example-Relay").unwrap();
    assert_eq!(usb4.relay, "example-relay");
    assert_eq!(usb4.second_hop, SecondHop::Usb4);
    let derived = compute_commutative_pairwise_ipv4("example-relay", "example-target")
        .unwrap()
        .peer_ipv4_address;
    assert_eq!(
        usb4.target_address("example-target", "lan.example.invalid").unwrap(),
        derived
    );
    let lan = RelaySpec::parse("example-relay:lan").unwrap();
    assert_eq!(
        lan.target_address("example-target", "lan.example.invalid.").unwrap(),
        "example-target.lan.example.invalid"
    );
    assert!(usb4.target_address("example-relay", "x").is_err());
    let peers: Vec<PeerRegistryEntry> = serde_json::from_value(serde_json::json!([
        { "name": "example-relay", "aliases": ["example-relay-alias"] },
        { "name": "example-target", "aliases": ["example-target-alias"] }
    ]))
    .unwrap();
    let alias = RelaySpec::parse("Example-Relay-Alias").unwrap().canonicalized(&peers);
    assert_eq!(alias.relay, "example-relay");
    assert_eq!(
        alias.target_address("example-target", "lan.example.invalid").unwrap(),
        derived
    );
    let target_alias = RelaySpec::parse("example-target-alias").unwrap().canonicalized(&peers);
    assert!(target_alias.target_address("example-target", "x").is_err());
    for bad in ["", "192.0.2.1", "2001:db8::1", "example-relay:wifi", "bad name", "x;y"] {
        assert!(RelaySpec::parse(bad).is_err(), "{bad} must be refused");
    }

    let pass = |registry: &str| RelayPassthrough {
        usb4_only: false,
        registry: Some(registry.into()),
        known_hosts: vec!["kh".into()],
        lan_domain: None,
    };
    let cmd = relay_command(
        Path::new("ssh"),
        Path::new("C:/Program Files/pcai/pcai-tb.exe"),
        &lan,
        "example-target.lan.example.invalid",
        2222,
        Duration::from_millis(9500),
        &pass("C:/My Config/alt %p o'brien.json"),
    )
    .unwrap();
    let args = cmd.args.join(" ");
    assert!(args.contains("-o BatchMode=yes"), "{args}");
    assert!(args.contains("-o StrictHostKeyChecking=yes"), "{args}");
    // An existing ssh master must not stand in for the relay hop (review finding on #559).
    assert!(args.contains("-o ControlMaster=no -o ControlPath=none"), "{args}");
    assert!(args.contains("-o ConnectTimeout=9"), "{args}");
    assert!(args.contains(
        "ProxyCommand=\"C:/Program Files/pcai/pcai-tb.exe\" connect example-relay --port %p --path usb4,lan --registry \"C:/My Config/alt %%p o'brien.json\" --known-hosts \"kh\""
    ), "{args}");
    for bad in ["C:/a$HOME/p.json", "C:/a`b`/p.json", "C:/a\"b/p.json", "C:/a\nb/p.json"] {
        let refused = relay_command(
            Path::new("ssh"),
            Path::new("pcai-tb"),
            &lan,
            "x",
            22,
            Duration::from_secs(10),
            &pass(bad),
        );
        assert!(refused.is_err(), "{bad:?} must be refused");
    }
    let bad_domain = RelayPassthrough {
        lan_domain: Some("lan;rm".into()),
        ..RelayPassthrough::default()
    };
    assert!(relay_command(
        Path::new("ssh"),
        Path::new("pcai-tb"),
        &lan,
        "x",
        22,
        Duration::from_secs(10),
        &bad_domain
    )
    .is_err());
    assert!(!args.contains("--via"));
    assert_eq!(
        cmd.args[cmd.args.len() - 3..],
        ["-W", "example-target.lan.example.invalid:2222", "example-relay"]
    );
}

// Protects: a relay child never inherits the caller's Win32-OpenSSH fd table (`<guid>_POSIX_FD_STATE`)
// and always carries the one-hop marker. Detects: the live failure in which `connect`, run as ssh's
// ProxyCommand, passed the outer ssh's fd table to the probe ssh, which then read and wrote the outer
// ssh's pipes instead of its own, so every relay timed out under ssh while it verified from a shell.
// Positive control: an unrelated variable (PATH) is left to normal inheritance. Needs: nothing.
// Breadcrumb: relay_process.
#[test]
fn relay_children_drop_the_callers_win32_openssh_fd_table() {
    let spec = RelaySpec::parse("example-relay").unwrap();
    let cmd = relay_command(
        Path::new("ssh"),
        Path::new("pcai-tb"),
        &spec,
        "example-target.lan.example.invalid",
        22,
        Duration::from_secs(10),
        &RelayPassthrough::default(),
    )
    .unwrap();
    let caller = vec![
        ("0123abcd_POSIX_FD_STATE".into(), "0:1;1:2".into()),
        ("PATH".into(), "C:/bin".into()),
    ];
    let process = relay_process(&cmd, caller);
    let set: Vec<(String, Option<String>)> = process
        .get_envs()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.map(|v| v.to_string_lossy().into_owned()),
            )
        })
        .collect();
    assert!(set.contains(&("0123abcd_POSIX_FD_STATE".to_string(), None)), "{set:?}");
    assert!(
        set.contains(&(RELAY_DEPTH_ENV.to_string(), Some("1".to_string()))),
        "{set:?}"
    );
    assert!(!set.iter().any(|(k, _)| k == "PATH"), "{set:?}");
    assert_eq!(process.get_args().count(), cmd.args.len());
}
