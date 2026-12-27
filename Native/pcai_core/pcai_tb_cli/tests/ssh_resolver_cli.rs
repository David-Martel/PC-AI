//! Binary-level contracts for `pcai-tb connect`, `ssh-config` and `ssh-known-hosts`.
//! Review register: ssh-resolver-review.json; guide: docs/networking/ssh-resolution.md.

use std::path::PathBuf;
use std::process::{Command, Output};

fn pcai_tb(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_pcai-tb"))
        .args(args)
        .output()
        .expect("run pcai-tb")
}

fn registry() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../Config/thunderbolt-peers.example.json")
}

// Protects: `connect` never writes anything but the SSH stream to stdout, even for --help, and
// bad input exits non-zero. Detects: help text or diagnostics corrupting the ssh transport
// ("kex_exchange_identification: banner line contains invalid characters"). Needs: the built
// binary. Breadcrumb: src/main.rs dispatch, src/ssh_connect.rs run_connect.
#[test]
fn connect_help_and_errors_stay_off_stdout() {
    let help = pcai_tb(&["connect", "--help"]);
    assert!(help.status.success());
    assert!(
        help.stdout.is_empty(),
        "stdout: {:?}",
        String::from_utf8_lossy(&help.stdout)
    );
    assert!(String::from_utf8_lossy(&help.stderr).contains("ProxyCommand"));
    let literal = pcai_tb(&["connect", "192.0.2.1"]);
    assert!(!literal.status.success());
    assert!(literal.stdout.is_empty());
    let unknown = pcai_tb(&["connect", "dtm-p1gen9", "--bogus"]);
    assert!(!unknown.status.success());
    assert!(unknown.stdout.is_empty());
}

// Protects: with no key pinned for the alias, `connect` fails closed (status 255) before it
// opens any connection, and says how to fix it. Detects: trust on first use through the
// ProxyCommand. Needs: the built binary and the repository registry; an empty known_hosts file.
// Breadcrumb: src/ssh_connect.rs run_connect, race.
#[test]
fn connect_without_pinned_key_fails_closed_with_status_255() {
    let dir = tempfile::tempdir().unwrap();
    let kh = dir.path().join("known_hosts");
    std::fs::write(&kh, "").unwrap();
    let hints = dir.path().join("hints.json");
    let out = pcai_tb(&[
        "connect",
        "dtm-p1gen9",
        "--registry",
        registry().to_str().unwrap(),
        "--known-hosts",
        kh.to_str().unwrap(),
        "--hint-file",
        hints.to_str().unwrap(),
        "--path",
        "lan",
        "--lan-domain",
        "invalid",
    ]);
    assert_eq!(out.status.code(), Some(255));
    assert!(out.stdout.is_empty());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("ssh-known-hosts --seed"), "{err}");
}

// Protects: the rendered fragment for the real registry routes every fleet host through
// `connect` and contains no address literal. Detects: a registry entry (for example a new host
// with lanAddresses) leaking an IP into the ssh config. Needs: the built binary and registry.
// Breadcrumb: src/ssh_config.rs render_fragment, run_ssh_config.
#[test]
fn ssh_config_dry_run_for_the_registry_has_no_ip_literals() {
    let out = pcai_tb(&[
        "ssh-config",
        "--registry",
        registry().to_str().unwrap(),
        "--include-self",
    ]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("HostKeyAlias dtm-work\n    Port 31415\n"), "{text}");
    assert!(text.contains("connect dtm-p1gen9 --port %p --path usb4"));
    for line in text.lines().filter(|l| !l.trim_start().starts_with('#')) {
        for word in line.split(|c: char| c.is_whitespace() || c == '"') {
            assert!(word.parse::<std::net::IpAddr>().is_err(), "IP literal in: {line}");
        }
    }
}

// Protects: the registry selected at generation time is used by every alias from any cwd.
// Detects: fallback to a stale default or expansion of a registry filename as an OpenSSH token.
// Needs: the built binary and a copied registry. Breadcrumb: src/ssh_config.rs run_ssh_config.
#[test]
fn ssh_config_binds_every_alias_to_the_selected_registry() {
    let dir = tempfile::tempdir().unwrap();
    let filename = "alternate %p registry.json";
    let path = dir.path().join(filename);
    std::fs::copy(registry(), &path).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_pcai-tb"))
        .current_dir(dir.path())
        .args(["ssh-config", "--registry", filename, "--include-self"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    let proxies: Vec<_> = text.lines().filter(|line| line.contains("ProxyCommand ")).collect();
    assert!(proxies.len() >= 4, "{text}");
    let path = path.to_str().unwrap().replace('\\', "/").replace('%', "%%");
    assert!(
        proxies
            .iter()
            .all(|line| line.contains(&format!(" --registry \"{path}\""))),
        "{text}"
    );
}

// Protects safe ProxyCommand rendering and installation. Detects newly interpreted shell
// syntax in a registry filename. Needs a built binary and copied registry; no SSH process.
// Breadcrumb: src/ssh_config.rs render_fragment.
#[test]
fn ssh_config_refuses_shell_expansion_in_the_registry_path() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("alternate $HOME registry.json");
    let output = dir.path().join("pcai-fleet.conf");
    std::fs::copy(registry(), &path).unwrap();
    let rendered = pcai_tb(&[
        "ssh-config",
        "--registry",
        path.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
        "--apply",
    ]);
    assert!(!rendered.status.success());
    assert!(rendered.stdout.is_empty());
    assert!(String::from_utf8_lossy(&rendered.stderr).contains("unsupported by the portable ProxyCommand quoting"));
    assert!(!output.exists());
}

// Protects: the seed helper copies a key trusted under an address to the canonical name and
// appends only with --apply, keeping a hash-named backup. Detects: TOFU or an unbacked-up rewrite
// of known_hosts. Needs: the built binary and registry; temp files.
// Breadcrumb: src/ssh_config.rs run_ssh_known_hosts, src/known_hosts.rs plan_seed.
#[test]
fn seed_dry_run_changes_nothing_and_apply_appends_with_backup() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("known_hosts");
    let key = "AAAAC3NzaC1lZDI1NTE5AAAAIKcqBcL2QRda5FZNlrf/HPmsqqc4IduxylOm4LQww5+A";
    let original = format!("dtm-p1gen9-usb4-pinned ssh-ed25519 {key}\n");
    std::fs::write(&target, &original).unwrap();
    let fp = dir.path().join("fleet-paths.json");
    std::fs::write(&fp, "{\"hosts\":{}}").unwrap();
    let args = |apply: bool| {
        let mut v = vec![
            "ssh-known-hosts".to_string(),
            "--seed".into(),
            "--registry".into(),
            registry().to_string_lossy().into_owned(),
            "--target".into(),
            target.to_string_lossy().into_owned(),
            "--fleet-paths".into(),
            fp.to_string_lossy().into_owned(),
            "--known-hosts".into(),
            target.to_string_lossy().into_owned(),
        ];
        if apply {
            v.push("--apply".into());
        }
        v
    };
    let dry = Command::new(env!("CARGO_BIN_EXE_pcai-tb"))
        .args(args(false))
        .output()
        .unwrap();
    assert!(dry.status.success(), "{}", String::from_utf8_lossy(&dry.stderr));
    let plan: serde_json::Value = serde_json::from_slice(&dry.stdout).unwrap();
    let additions = plan["additions"].as_array().unwrap();
    assert!(additions
        .iter()
        .any(|a| a["host"] == "dtm-p1gen9" && a["keyType"] == "ssh-ed25519"));
    assert_eq!(std::fs::read_to_string(&target).unwrap(), original);
    let applied = Command::new(env!("CARGO_BIN_EXE_pcai-tb"))
        .args(args(true))
        .output()
        .unwrap();
    assert!(applied.status.success());
    let text = std::fs::read_to_string(&target).unwrap();
    assert!(text.ends_with(&format!("dtm-p1gen9 ssh-ed25519 {key}\n")), "{text}");
    let backups: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().starts_with("known_hosts.before-pcai-"))
        .collect();
    assert_eq!(backups.len(), 1);
}

// Protects: a key trusted for a fleet LAN address is attributed to its registered owner.
// Detects: stale registry ownership transferring the Gen7 or NUC key to the wrong canonical alias.
// Needs: the built binary, the shipped registry, and a synthetic key in a temporary known_hosts.
// Breadcrumb: Config/thunderbolt-peers.example.json fleetPeers, src/ssh_config.rs run_ssh_known_hosts.
#[test]
fn seed_maps_gen7_and_nuc_addresses_to_their_owners() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("known_hosts");
    let fleet_paths = dir.path().join("fleet-paths.json");
    std::fs::write(&fleet_paths, r#"{"hosts":{}}"#).unwrap();
    let key = "AAAAC3NzaC1lZDI1NTE5AAAAIKcqBcL2QRda5FZNlrf/HPmsqqc4IduxylOm4LQww5+A";

    for (address, owner) in [("192.0.2.2", "dtm-p1gen7"), ("192.0.2.6", "dtm-super-nuc")] {
        let original = format!("{address} ssh-ed25519 {key}\n");
        std::fs::write(&target, &original).unwrap();
        let output = pcai_tb(&[
            "ssh-known-hosts",
            "--seed",
            "--registry",
            registry().to_str().unwrap(),
            "--target",
            target.to_str().unwrap(),
            "--known-hosts",
            target.to_str().unwrap(),
            "--fleet-paths",
            fleet_paths.to_str().unwrap(),
        ]);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let plan: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let additions = plan["additions"].as_array().unwrap();
        assert_eq!(additions.len(), 1, "{plan}");
        assert_eq!(additions[0]["host"], owner, "key at {address}: {plan}");
        assert_eq!(std::fs::read_to_string(&target).unwrap(), original);
    }
}

/// A registry for the example inventory's hosts: the shipped example registry with its `fleetPeers` replaced.
/// The names differ from the inventory's on purpose: `desk` and `srv` are only inventory aliases, and`n/// `roamer` reaches its inventory name only through a registry alias.
fn example_fleet_registry(dir: &std::path::Path) -> PathBuf {
    let mut reg: serde_json::Value =
        serde_json::from_slice(&std::fs::read(registry()).expect("example registry")).expect("registry JSON");
    reg["fleetPeers"] = serde_json::json!([
        { "name": "roamer", "aliases": ["example-roamer"], "sshPort": 22, "sshUser": "example" },
        { "name": "desk", "sshPort": 22, "sshUser": "example" },
        { "name": "srv", "sshPort": 22, "sshUser": "example" }
    ]);
    let path = dir.join("thunderbolt-peers.json");
    std::fs::write(&path, serde_json::to_vec(&reg).unwrap()).unwrap();
    path
}

// Protects: the whole `ssh-config --links` path (example inventory + observation file + registry ->
// fragment): the target cabled to a relay gets `--via <relay>:usb4` on its bare alias once both hops
// are observed with the pinned key, and the header names the inputs. Detects: --links, --inventory or
// --from ignored, inventory and registry names not mapped (the fixture spells all three hosts differently),
// a relay rendered from an unverified route, or --from installing another host's fragment with --apply.
// Positive control: the same call with the relay's first hop unverified renders no `--via`. Needs: the
// built binary; the shipped example inventory and registry. Breadcrumb: src/ssh_config.rs plan_relays.
#[test]
fn ssh_config_links_render_the_verified_relay_on_the_bare_alias() {
    let dir = tempfile::tempdir().unwrap();
    let reg = example_fleet_registry(dir.path());
    let inv = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../Config/fleet-inventory.example.json");
    let run = |first_hop_check: &str, extra: &[&str]| {
        let links = dir.path().join(format!("links-{first_hop_check}.json"));
        let body = serde_json::json!({
            "schema": "pcai.fabric-links/1",
            "links": [
                { "from": "example-roamer", "to": "example-desktop", "kind": "lan", "state": "up",
                  "keyCheck": first_hop_check, "observedAtUtc": "2026-12-12T00:00:00Z" },
                { "from": "example-desktop", "to": "example-server", "kind": "usb4", "state": "up",
                  "keyCheck": "match", "observedAtUtc": "2026-12-12T00:00:01Z" }
            ]
        });
        std::fs::write(&links, serde_json::to_vec(&body).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_pcai-tb"))
            .args([
                "ssh-config",
                "--registry",
                reg.to_str().unwrap(),
                "--inventory",
                inv.to_str().unwrap(),
                "--from",
                "example-roamer",
                "--links",
                links.to_str().unwrap(),
                "--known-hosts",
                dir.path().join("known_hosts").to_str().unwrap(),
            ])
            .args(extra)
            .env_remove("PCAI_FLEET_INVENTORY")
            .output()
            .expect("run pcai-tb")
    };
    let out = run("match", &[]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    let bare = text
        .lines()
        .skip_while(|l| *l != "Host srv")
        .nth(1)
        .expect("bare alias block");
    assert!(bare.contains(" --via desk:usb4 "), "{text}");
    assert!(text.contains("newest observation 2026-12-12T00:00:01Z"), "{text}");
    assert!(!text.contains("Host roamer"), "the --from host is skipped");
    let tb = text
        .lines()
        .skip_while(|l| *l != "Host srv-tb")
        .nth(1)
        .expect("tb alias block");
    assert!(!tb.contains("--via"), "{tb}");

    let unverified = run("unpinned", &[]);
    assert!(unverified.status.success());
    let text = String::from_utf8_lossy(&unverified.stdout);
    assert!(
        !text.lines().any(|l| l.contains("ProxyCommand") && l.contains("--via")),
        "{text}"
    );
    assert!(text.contains("# Relays (--via): 0 host(s)"), "{text}");

    let fragment = dir.path().join("pcai-fleet.conf");
    let applied = run("match", &["--apply", "--output", fragment.to_str().unwrap()]);
    assert!(!applied.status.success(), "--from with --apply must be refused");
    assert!(String::from_utf8_lossy(&applied.stderr).contains("--apply"));
    assert!(!fragment.exists());
}

// Protects: a real run follows the peer's registry `paths`, and `--path` wins. Detects: the field parsed but never
// applied to the run. No key is pinned, so nothing is contacted: the report names the classes and fails closed.
// Needs: the built binary and a temp directory. Breadcrumb: src/ssh_connect.rs run_connect.
#[test]
fn connect_reports_the_registrys_paths_for_a_peer() {
    let dir = tempfile::tempdir().unwrap();
    let registry = dir.path().join("registry.json");
    std::fs::write(
        &registry,
        r#"{"schemaVersion":1,"fleetPeers":[{"name":"example-nas","paths":["tailnet"]}]}"#,
    )
    .unwrap();
    let kh = dir.path().join("known_hosts");
    std::fs::write(&kh, "").unwrap();
    for (extra, expected) in [(None, "tailnet"), (Some("lan"), "lan")] {
        let mut args = vec![
            "connect",
            "example-nas",
            "--registry",
            registry.to_str().unwrap(),
            "--known-hosts",
            kh.to_str().unwrap(),
            "--no-hint",
            "--resolve-only",
        ];
        if let Some(path) = extra {
            args.extend(["--path", path]);
        }
        let out = pcai_tb(&args);
        assert_eq!(out.status.code(), Some(1));
        let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(report["paths"], serde_json::json!([expected]), "{report}");
    }
}
