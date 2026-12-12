//! Binary-level contracts for `pcai-tb fabric routes`.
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
