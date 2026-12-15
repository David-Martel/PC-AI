//! Binary-level contracts for `pcai-tb fabric routes` and `pcai-tb fabric discover`.
//! Review register: fabric-routes-review.json; guide: docs/networking/fabric-routes.md.
//!
//! argv in; exit code and schema-checked stdout out. Exit codes: 0 ok, 1 unreadable or invalid input,
//! 2 usage. Everything is synthetic: the shipped example inventory and `example-*` host names.

use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::{Command, Output};

fn pcai_tb(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_pcai-tb"))
        .args(args)
        .env_remove("PCAI_FLEET_INVENTORY")
        .output()
        .expect("run pcai-tb")
}

fn example() -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../Config/fleet-inventory.example.json")
        .to_str()
        .unwrap()
        .to_string()
}

fn stdout_json(out: &Output) -> Value {
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "stdout is not JSON ({e}): {} / {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
    })
}

fn write_links(dir: &tempfile::TempDir, links: Value) -> String {
    let path = dir.path().join("links.json");
    std::fs::write(&path, serde_json::to_vec(&links).unwrap()).unwrap();
    path.to_str().unwrap().to_string()
}

// Protects: the end-to-end CLI path (inventory file + observation file -> ranked JSON) selects the
// relay through the host cabled to the target when the origin's own LAN kinds are observed down, and
// the report carries the documented fields. Detects: a CLI that ignores --links, mis-dispatches
// `fabric`, or emits a shape the docs do not describe. Positive control: the same call without
// --links selects the direct 10 GbE route. Needs: nothing (example inventory, temp file).
// Breadcrumb: src/fabric_routes/cli.rs::run.
#[test]
fn routes_select_the_usb4_relay_when_the_direct_lan_kinds_are_down() {
    let dir = tempfile::tempdir().unwrap();
    let links = write_links(
        &dir,
        json!({
            "schema": "pcai.fabric-links/1",
            "links": [
                { "from": "example-roamer", "to": "srv", "kind": "lan10g", "state": "down" },
                { "from": "example-roamer", "to": "srv", "kind": "iot", "state": "down" }
            ]
        }),
    );
    let inv = example();
    let base = [
        "fabric",
        "routes",
        "--inventory",
        &inv,
        "--from",
        "example-roamer",
        "--location",
        "home",
        "--target",
        "example-server",
        "--compact",
    ];
    let mut args = base.to_vec();
    args.extend(["--links", &links]);
    let out = pcai_tb(&args);
    assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stderr));
    let v = stdout_json(&out);
    assert_eq!(v["schema"], "pcai.fabric-routes/1");
    assert_eq!(v["origin"], "example-roamer");
    assert_eq!(v["location"], "home");
    assert!(v["linkDrift"].as_array().unwrap().is_empty());
    let t = &v["targets"][0];
    assert_eq!(t["host"], "example-server");
    assert!(t["hostKeyAlias"].is_string());
    let rank = t["selected"].as_u64().expect("a route is selected") as usize;
    let pick = &t["routes"][rank - 1];
    assert_eq!(pick["class"], "relay", "{t}");
    assert_eq!(pick["via"], "example-desktop");
    assert_eq!(pick["status"], "viable");
    assert_eq!(pick["hops"][1]["kind"], "usb4");
    assert!(pick["hops"][1].get("address").is_none());
    for r in t["routes"].as_array().unwrap() {
        for key in ["rank", "class", "hops", "status", "verified"] {
            assert!(r.get(key).is_some(), "route lacks {key}: {r}");
        }
    }

    let out = pcai_tb(&base);
    assert_eq!(out.status.code(), Some(0));
    let v = stdout_json(&out);
    let t = &v["targets"][0];
    let rank = t["selected"].as_u64().unwrap() as usize;
    assert_eq!(t["routes"][rank - 1]["class"], "lan10g");
}

// Protects: the documented exit codes. Detects: bad input reported as success (exit 0 with empty
// output), or a usage error indistinguishable from unreadable input. Needs: nothing.
// Breadcrumb: src/fabric_routes/cli.rs::run.
#[test]
fn routes_exit_codes_follow_the_contract() {
    let inv = example();
    // Unknown host: usage (2), nothing on stdout.
    let out = pcai_tb(&["fabric", "routes", "--inventory", &inv, "--from", "example-nobody"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty());
    // Bad location and unknown option: usage (2).
    let out = pcai_tb(&["fabric", "routes", "--inventory", &inv, "--location", "moon"]);
    assert_eq!(out.status.code(), Some(2));
    let out = pcai_tb(&["fabric", "routes", "--bogus"]);
    assert_eq!(out.status.code(), Some(2));
    // A links file with another schema: invalid input (1).
    let dir = tempfile::tempdir().unwrap();
    let links = write_links(&dir, json!({ "schema": "pcai.other/1", "links": [] }));
    let out = pcai_tb(&[
        "fabric",
        "routes",
        "--inventory",
        &inv,
        "--from",
        "example-roamer",
        "--links",
        &links,
    ]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("pcai.fabric-links/1"));
    // An inventory that fails validation: invalid input (1), nothing on stdout.
    let bad = dir.path().join("inventory.json");
    let text = std::fs::read_to_string(&inv).unwrap();
    assert!(text.contains("\"pcai.fleet-inventory/1\""));
    std::fs::write(
        &bad,
        text.replace("\"pcai.fleet-inventory/1\"", "\"pcai.fleet-inventory/0\""),
    )
    .unwrap();
    let out = pcai_tb(&[
        "fabric",
        "routes",
        "--inventory",
        bad.to_str().unwrap(),
        "--from",
        "example-roamer",
    ]);
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    // Help: 0, usage on stdout.
    let out = pcai_tb(&["fabric", "--help"]);
    assert_eq!(out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out.stdout).contains("pcai-tb fabric routes"));
}

// ---------------------------------------------------------------------------------------------
// fabric discover
// ---------------------------------------------------------------------------------------------

fn put_string(out: &mut Vec<u8>, s: &[u8]) {
    out.extend((s.len() as u32).to_be_bytes());
    out.extend(s);
}

/// An unencrypted SSH binary packet (RFC 4253 section 6) carrying `payload`.
fn packet(payload: &[u8]) -> Vec<u8> {
    let mut pad = 8 - (5 + payload.len()) % 8;
    if pad < 4 {
        pad += 8;
    }
    let mut p = ((1 + payload.len() + pad) as u32).to_be_bytes().to_vec();
    p.push(pad as u8);
    p.extend(payload);
    p.extend(vec![0u8; pad]);
    p
}

fn read_packet(s: &mut std::net::TcpStream) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut len = [0u8; 4];
    s.read_exact(&mut len)?;
    let mut body = vec![0u8; u32::from_be_bytes(len) as usize];
    s.read_exact(&mut body)?;
    let pad = usize::from(body[0]);
    Ok(body[1..body.len() - pad].to_vec())
}

/// Answers one key exchange the way sshd does up to the host key, then hangs up.
fn serve_host_key(s: &mut std::net::TcpStream, blob: &[u8]) -> std::io::Result<()> {
    use std::io::{Read, Write};
    let mut kexinit = vec![20u8];
    kexinit.extend([7u8; 16]);
    put_string(&mut kexinit, b"sntrup761x25519-sha512,curve25519-sha256");
    put_string(&mut kexinit, b"ssh-ed25519");
    for _ in 0..8 {
        put_string(&mut kexinit, b"none");
    }
    kexinit.push(0);
    kexinit.extend(0u32.to_be_bytes());
    let mut out = b"SSH-2.0-example\r\n".to_vec();
    out.extend(packet(&kexinit));
    s.write_all(&out)?;
    let mut byte = [0u8; 1];
    while s.read(&mut byte)? == 1 && byte[0] != b'\n' {}
    let _client_kexinit = read_packet(s)?;
    if read_packet(s)?.first() != Some(&30) {
        return Ok(());
    }
    let mut reply = vec![31u8];
    put_string(&mut reply, blob);
    put_string(&mut reply, &[9u8; 32]);
    put_string(&mut reply, b"signature-not-checked");
    s.write_all(&packet(&reply))
}

/// A listener on loopback address `ip` that hands every connection the host key `blob`; returns its port.
fn fake_sshd(ip: &str, blob: Vec<u8>) -> u16 {
    let listener = std::net::TcpListener::bind((ip, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for mut conn in listener.incoming().flatten() {
            let _ = serve_host_key(&mut conn, &blob);
        }
    });
    port
}

fn ed25519_blob(seed: u8) -> Vec<u8> {
    let mut blob = Vec::new();
    put_string(&mut blob, b"ssh-ed25519");
    put_string(&mut blob, &[seed; 32]);
    blob
}

/// Synthetic inventory: every route points at its own loopback address (the inventory refuses an
/// address shared by two routes); the ports come from `services.ssh`.
fn discover_inventory(dir: &tempfile::TempDir, up: u16, ts: u16, closed: u16) -> String {
    // Bare LAN names apply at home only (inventory validation).
    let route = |kind: &str, address: &str| {
        let locations = if kind == "tailnet" {
            json!(["any"])
        } else {
            json!(["home"])
        };
        let priority = if kind == "tailnet" { 60 } else { 30 };
        json!({ "kind": kind, "address": address, "priority": priority, "locations": locations })
    };
    let host = |name: &str, routes: Vec<Value>, ssh: Value| json!({ "name": name, "identity": { "hostKeyAlias": name }, "routes": routes, "services": { "ssh": ssh } });
    let inv = json!({
        "schema": "pcai.fleet-inventory/1",
        "policy": {
            "routeOrderDefault": {
                "home": ["usb4", "lan10g", "lan", "iot", "jump", "tailnet", "cloudflare-tunnel"],
                "away": ["usb4", "tailnet", "jump", "cloudflare-tunnel"]
            },
            "probeBudgetMs": 500,
            "location": { "method": "gateway-mac", "gateways": [
                { "name": "example-gw", "address": "192.0.2.1", "mac": "00-00-5E-00-53-01" } ] }
        },
        "hosts": [
            host("example-origin", vec![route("lan", "127.0.0.5")], json!({ "ports": [up] })),
            host("example-up", vec![route("lan", "127.0.0.2")], json!({ "ports": [up] })),
            host("example-down", vec![route("lan", "127.0.0.4")], json!({ "ports": [closed] })),
            host(
                "example-tsonly",
                vec![route("lan", "127.0.0.6"), route("tailnet", "127.0.0.3")],
                json!({ "ports": [ts], "via": ["tailnet"] })
            )
        ],
        "peerLinks": []
    });
    let path = dir.path().join("inventory.json");
    std::fs::write(&path, serde_json::to_vec(&inv).unwrap()).unwrap();
    path.to_str().unwrap().to_string()
}

// Protects: the shipped binary reads real host keys over TCP and writes a pcai.fabric-links/1 file
// `fabric routes` accepts: a host answering with its pinned key is `up`/`match`, a closed port is
// `down` with a reason, a host without a pin is `unpinned`, the probe goes to `services.ssh.ports[0]`,
// and a route kind `services.ssh.via` excludes is not probed. Detects: a collector that reports
// reachability without reading a key, ignores the SSH port, or writes a file the planner refuses.
// Positive control: the closed port is `down`. Needs: loopback TCP only (a fake sshd in this test).
// Breadcrumb: src/fabric_routes/cli.rs::run_discover, src/fabric_routes/discover.rs.
#[test]
fn discover_reads_host_keys_over_tcp_and_writes_a_file_routes_accepts() {
    use base64::Engine;
    let dir = tempfile::tempdir().unwrap();
    let key = ed25519_blob(0x51);
    let up = fake_sshd("127.0.0.2", key.clone());
    let ts = fake_sshd("127.0.0.3", ed25519_blob(0x52));
    let closed = {
        let l = std::net::TcpListener::bind("127.0.0.4:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let inv = discover_inventory(&dir, up, ts, closed);
    let known = dir.path().join("known_hosts");
    let b64 = base64::engine::general_purpose::STANDARD.encode(&key);
    std::fs::write(&known, format!("example-up ssh-ed25519 {b64}\n")).unwrap();
    let links = dir.path().join("links.json");
    let out = pcai_tb(&[
        "fabric",
        "discover",
        "--inventory",
        &inv,
        "--from",
        "example-origin",
        "--known-hosts",
        known.to_str().unwrap(),
        "--no-usb4",
        "--timeout-ms",
        "1500",
        "--out",
        links.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(out.stdout.is_empty(), "--out keeps stdout empty");
    let set: Value = serde_json::from_slice(&std::fs::read(&links).unwrap()).unwrap();
    assert_eq!(set["schema"], "pcai.fabric-links/1");
    let find = |to: &str, kind: &str| {
        set["links"]
            .as_array()
            .unwrap()
            .iter()
            .find(|l| l["to"] == to && l["kind"] == kind)
            .cloned()
    };
    let hit = find("example-up", "lan").expect("example-up probed");
    assert_eq!(
        (hit["state"].as_str(), hit["keyCheck"].as_str()),
        (Some("up"), Some("match")),
        "{set:#}"
    );
    // The OpenSSH fingerprint of the served key: its SHA-256, unpadded base64.
    let digest = {
        use sha2::Digest;
        base64::engine::general_purpose::STANDARD_NO_PAD.encode(sha2::Sha256::digest(&key))
    };
    assert!(hit["fingerprint"].as_str().unwrap().ends_with(&digest), "{hit:#}");
    let miss = find("example-down", "lan").expect("example-down probed");
    assert_eq!(miss["state"], "down", "{set:#}");
    assert!(miss["notes"].is_string());
    assert!(
        find("example-tsonly", "lan").is_none(),
        "services.ssh.via excludes lan: {set:#}"
    );
    let ts = find("example-tsonly", "tailnet").expect("tailnet probed");
    assert_eq!(
        (ts["state"].as_str(), ts["keyCheck"].as_str()),
        (Some("up"), Some("unpinned"))
    );
    assert!(set["links"]
        .as_array()
        .unwrap()
        .iter()
        .all(|l| l["from"] == "example-origin" && l["kind"] != "usb4"));

    let routes = pcai_tb(&[
        "fabric",
        "routes",
        "--inventory",
        &inv,
        "--from",
        "example-origin",
        "--links",
        links.to_str().unwrap(),
        "--compact",
    ]);
    assert_eq!(
        routes.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&routes.stderr)
    );
    assert_eq!(stdout_json(&routes)["schema"], "pcai.fabric-routes/1");
}

// Protects: the documented exit codes of `fabric discover`. Detects: a typo'd host or option that
// silently probes nothing and exits 0. Needs: nothing (no probe runs). Breadcrumb: cli.rs::run_discover.
#[test]
fn discover_exit_codes_follow_the_contract() {
    let dir = tempfile::tempdir().unwrap();
    let inv = discover_inventory(&dir, 9, 9, 9);
    let out = pcai_tb(&["fabric", "discover", "--inventory", &inv, "--from", "example-nobody"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty());
    let out = pcai_tb(&["fabric", "discover", "--inventory", &inv, "--timeout-ms", "5"]);
    assert_eq!(out.status.code(), Some(2));
    let out = pcai_tb(&["fabric", "discover", "--bogus"]);
    assert_eq!(out.status.code(), Some(2));
    let out = pcai_tb(&[
        "fabric",
        "discover",
        "--inventory",
        &dir.path().join("none.json").to_string_lossy(),
    ]);
    assert_eq!(out.status.code(), Some(1));
    let out = pcai_tb(&["fabric", "discover", "--help"]);
    assert_eq!(out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out.stdout).contains("pcai-tb fabric discover"));
}

// Protects: `--no-usb4` through the shipped binary. The inventory declares a USB4 peer link between the
// origin and the probed host, which is exactly what makes an empty "measured: no cable" set write a `down`
// USB4 observation. With `--no-usb4` the file must hold no USB4 entry. Detects: the flag reaching the
// planner as an empty set of live USB4 addresses instead of "not measured" (codex review of #560, "Omit USB4
// observations when discovery is explicitly disabled"). Positive control: the LAN probe of the same run is
// written, so the file is not empty for another reason. The measured side (an empty read records declared
// links down, a cabled one dials) is covered by
// discover/tests.rs::an_empty_but_read_usb4_list_records_declared_links_down; it is not repeated here
// because a CLI run without the flag reads this machine's live interfaces. Needs: nothing.
// Breadcrumb: src/fabric_routes/cli.rs::run_discover (`usb4_local_addresses`).
#[test]
fn discover_no_usb4_writes_no_usb4_entry_for_a_declared_link() {
    let dir = tempfile::tempdir().unwrap();
    let closed = {
        let l = std::net::TcpListener::bind("127.0.0.4:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let inv = discover_inventory(&dir, 9, 9, closed);
    let mut doc: Value = serde_json::from_slice(&std::fs::read(&inv).unwrap()).unwrap();
    doc["peerLinks"] = json!([{ "id": "example-cable", "kind": "usb4", "a": "example-origin", "b": "example-down" }]);
    let with_link = dir.path().join("inventory-usb4.json");
    std::fs::write(&with_link, serde_json::to_vec(&doc).unwrap()).unwrap();
    let with_link = with_link.to_str().unwrap();
    let links = dir.path().join("links.json");
    let out = pcai_tb(&[
        "fabric",
        "discover",
        "--inventory",
        with_link,
        "--from",
        "example-origin",
        "--target",
        "example-down",
        "--no-usb4",
        "--timeout-ms",
        "500",
        "--out",
        links.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stderr));
    let set: Value = serde_json::from_slice(&std::fs::read(&links).unwrap()).unwrap();
    let kinds: Vec<&str> = set["links"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|l| l["kind"].as_str())
        .collect();
    assert!(kinds.contains(&"lan"), "the LAN probe is written: {set:#}");
    assert!(
        !kinds.contains(&"usb4"),
        "--no-usb4 records nothing about USB4: {set:#}"
    );
}
