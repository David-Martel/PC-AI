//! Binary-level contracts for `pcai-tb inventory validate | show | import | schema`.
//! Review register: fleet-inventory-review.json; guide: docs/networking/fleet-inventory.md.
//!
//! argv in; exit code and schema-checked stdout out. Exit codes: 0 ok, 1 invalid or failed import,
//! 2 usage. Everything is synthetic (documentation ranges, `example.invalid` names).

use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Output};

fn pcai_tb(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_pcai-tb"))
        .args(args)
        .output()
        .expect("run pcai-tb")
}

fn repo(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..").join(rel)
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/fleet-inventory")
        .join(name)
}

fn example() -> String {
    repo("Config/fleet-inventory.example.json")
        .to_str()
        .unwrap()
        .to_string()
}

fn json(out: &Output) -> Value {
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("stdout is not JSON ({e}): {}", String::from_utf8_lossy(&out.stdout)))
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).to_string()
}

/// Asserts `value[key]` exists with the given JSON type name.
fn expect_field(value: &Value, key: &str, kind: &str) {
    let field = value
        .get(key)
        .unwrap_or_else(|| panic!("missing field '{key}' in {value}"));
    let actual = match field {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    };
    assert!(
        actual == kind || (kind == "string?" && (actual == "string" || actual == "null")),
        "field '{key}' is {actual}, expected {kind}"
    );
}

// Protects: `validate` on a valid file exits 0 and prints the documented result shape. This is the
// positive control for the failing cases below. Detects: a changed field name or type in the
// validation result, which later scripts parse. Needs: the built binary and the example file.
#[test]
fn validate_accepts_the_example_with_a_stable_result_shape() {
    let out = pcai_tb(&["inventory", "validate", "--file", &example()]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    let v = json(&out);
    assert_eq!(v["schema"], "pcai.fleet-inventory-validation/1");
    expect_field(&v, "file", "string");
    assert_eq!(v["valid"], true);
    assert_eq!(v["errors"], serde_json::json!([]));
    assert_eq!(v["hosts"], 7);
    let compact = pcai_tb(&["inventory", "validate", "--file", &example(), "--compact"]);
    assert_eq!(String::from_utf8_lossy(&compact.stdout).trim().lines().count(), 1);
}

// Protects: `validate` exits 1 and names the rule when a file breaks it (a tailnet route ranked
// ahead of the LAN with no override), and for a missing file and a file that is not an
// inventory. Detects: a validator that exits 0 with errors, or a crash instead of a result. The
// mutation is applied to the valid example, so the failure can only come from the one edit.
#[test]
fn validate_rejects_broken_files_with_exit_1_and_a_code() {
    let dir = tempfile::tempdir().unwrap();
    let text = std::fs::read_to_string(repo("Config/fleet-inventory.example.json"))
        .unwrap()
        .replace("\r\n", "\n");
    let broken = text.replacen(
        "\"address\": \"example-desktop.tailnet.example.invalid\",\n          \"priority\": 60",
        "\"address\": \"example-desktop.tailnet.example.invalid\",\n          \"priority\": 5",
        1,
    );
    assert_ne!(broken, text, "the edit must hit");
    let path = dir.path().join("broken.json");
    std::fs::write(&path, broken).unwrap();
    let out = pcai_tb(&["inventory", "validate", "--file", path.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(1));
    let v = json(&out);
    assert_eq!(v["valid"], false);
    let codes: Vec<&str> = v["errors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["code"].as_str().unwrap())
        .collect();
    assert!(codes.contains(&"tailnet-before-lan"), "{codes:?}");
    assert_eq!(v["errors"][0]["host"], "example-desktop");

    let missing = pcai_tb(&[
        "inventory",
        "validate",
        "--file",
        dir.path().join("absent.json").to_str().unwrap(),
    ]);
    assert_eq!(missing.status.code(), Some(1));
    assert_eq!(json(&missing)["errors"][0]["code"], "read-failed");

    let junk = dir.path().join("junk.json");
    std::fs::write(&junk, "{\"hello\": 1}").unwrap();
    let out = pcai_tb(&["inventory", "validate", "--file", junk.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(json(&out)["errors"][0]["code"], "parse");
}

// Protects: `show` prints one host by alias as JSON or text, keeps stdout clean when it fails, and
// treats an unknown host as a usage error. Detects: alias lookup breaking, text output leaking into
// --json, and a failing `show` printing a partial payload.
#[test]
fn show_prints_a_host_by_alias_and_fails_cleanly() {
    let out = pcai_tb(&["inventory", "show", "--file", &example(), "--host", "DESK", "--json"]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    let v = json(&out);
    assert_eq!(v["schema"], "pcai.fleet-inventory/1");
    let hosts = v["hosts"].as_array().unwrap();
    assert_eq!(hosts.len(), 1);
    assert_eq!(hosts[0]["name"], "example-desktop");
    assert_eq!(hosts[0]["routes"][1]["kind"], "lan");

    let all = pcai_tb(&["inventory", "show", "--file", &example(), "--json"]);
    assert_eq!(json(&all)["hosts"].as_array().unwrap().len(), 7);

    let text = pcai_tb(&["inventory", "show", "--file", &example(), "--host", "example-gated"]);
    assert_eq!(text.status.code(), Some(0));
    let text = String::from_utf8(text.stdout).unwrap();
    assert!(text.contains("example-gated"), "{text}");
    assert!(text.contains("[probe example-gated.lan.example.invalid]"), "{text}");
    assert!(text.contains("ssh 31415/22"), "{text}");
    assert!(
        serde_json::from_str::<Value>(&text).is_err(),
        "text mode must not be JSON"
    );

    let unknown = pcai_tb(&["inventory", "show", "--file", &example(), "--host", "no-such-host"]);
    assert_eq!(unknown.status.code(), Some(2));
    assert!(unknown.stdout.is_empty());

    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("bad.json");
    std::fs::write(&bad, "[]").unwrap();
    let invalid = pcai_tb(&["inventory", "show", "--file", bad.to_str().unwrap(), "--json"]);
    assert_eq!(invalid.status.code(), Some(1));
    assert!(invalid.stdout.is_empty(), "nothing but errors on stderr");
    assert!(!stderr(&invalid).is_empty());
}

// Protects: the usage contract. Every misuse exits 2, prints nothing on stdout, and says why on
// stderr. Detects: a subcommand that treats a typo as success, or prints help to stdout on error.
#[test]
fn usage_errors_exit_2_with_empty_stdout() {
    let cases: Vec<Vec<&str>> = vec![
        vec!["inventory"],
        vec!["inventory", "frobnicate"],
        vec!["inventory", "validate", "--bogus"],
        vec!["inventory", "validate", "--file"],
        vec!["inventory", "show", "--host"],
        vec!["inventory", "import"],
        vec!["inventory", "import", "--from-fleet-paths", "a.json"],
        vec!["inventory", "import", "--from-thunderbolt-peers", "b.json"],
        vec![
            "inventory",
            "import",
            "--from-fleet-paths",
            "a",
            "--from-thunderbolt-peers",
            "b",
            "--prefer",
            "neither",
        ],
    ];
    for args in cases {
        let out = pcai_tb(&args);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {}", stderr(&out));
        assert!(out.stdout.is_empty(), "{args:?}");
        assert!(stderr(&out).contains("USAGE"), "{args:?}");
    }
    let help = pcai_tb(&["inventory", "--help"]);
    assert_eq!(help.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&help.stdout).contains("validate"));
}

// Protects: `schema` prints exactly the committed JSON Schema, so the file in Config/ can be
// regenerated from the binary. Detects: a schema that drifts from the types, seen through the
// shipped binary rather than the library.
#[test]
fn schema_subcommand_matches_the_committed_schema() {
    let out = pcai_tb(&["inventory", "schema"]);
    assert_eq!(out.status.code(), Some(0));
    let printed = json(&out);
    let committed: Value =
        serde_json::from_str(&std::fs::read_to_string(repo("Config/fleet-inventory.schema.json")).unwrap()).unwrap();
    assert_eq!(printed, committed);
}

fn import_args<'a>(extra: &[&'a str], fp: &'a str, tb: &'a str) -> Vec<&'a str> {
    let mut args = vec![
        "inventory",
        "import",
        "--from-fleet-paths",
        fp,
        "--from-thunderbolt-peers",
        tb,
    ];
    args.extend_from_slice(extra);
    args
}

// Protects: the importer's contract. Without --prefer it reports every conflict, exits 1 and writes
// nothing even when --out is given; with --prefer it exits 0, writes a file that `validate` accepts,
// lists the conflicts with their resolution, and keeps a backup when it overwrites. Detects: a
// silent pick, a partial write on failure, a report that omits conflicts, a missing backup.
#[test]
fn import_reports_conflicts_then_writes_only_when_a_side_is_chosen() {
    let fp = fixture("fleet-paths.synthetic.json");
    let tb = fixture("thunderbolt-peers.synthetic.json");
    let (fp, tb) = (fp.to_str().unwrap(), tb.to_str().unwrap());
    let dir = tempfile::tempdir().unwrap();
    let out_path = dir.path().join("fleet-inventory.json");
    let out_str = out_path.to_str().unwrap();

    let refused = pcai_tb(&import_args(&["--out", out_str], fp, tb));
    assert_eq!(refused.status.code(), Some(1));
    let report = json(&refused);
    assert_eq!(report["schema"], "pcai.fleet-inventory-import/1");
    assert_eq!(report["ok"], false);
    expect_field(&report, "conflicts", "array");
    expect_field(&report, "notes", "array");
    expect_field(&report, "refused", "array");
    expect_field(&report, "errors", "array");
    expect_field(&report, "written", "null");
    assert_eq!(report["conflicts"].as_array().unwrap().len(), 4);
    for c in report["conflicts"].as_array().unwrap() {
        expect_field(c, "host", "string");
        expect_field(c, "kind", "string");
        expect_field(c, "fleetPaths", "array");
        expect_field(c, "thunderboltPeers", "array");
        expect_field(c, "resolution", "null");
    }
    assert!(!out_path.exists(), "a conflicted import must not write");
    assert!(stderr(&refused).contains("--prefer"));

    let ok = pcai_tb(&import_args(&["--out", out_str, "--prefer", "fleet-paths"], fp, tb));
    assert_eq!(ok.status.code(), Some(0), "{}", stderr(&ok));
    let report = json(&ok);
    assert_eq!(report["ok"], true);
    assert_eq!(report["hosts"], 5);
    assert_eq!(report["written"], out_str);
    assert_eq!(
        report["conflicts"].as_array().unwrap().len(),
        4,
        "conflicts stay listed once resolved"
    );
    assert!(report["conflicts"]
        .as_array()
        .unwrap()
        .iter()
        .all(|c| c["resolution"] == "fleet-paths"));
    let validated = pcai_tb(&["inventory", "validate", "--file", out_str]);
    assert_eq!(
        validated.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&validated.stdout)
    );

    let again = pcai_tb(&import_args(
        &["--out", out_str, "--prefer", "thunderbolt-peers"],
        fp,
        tb,
    ));
    assert_eq!(again.status.code(), Some(0));
    let report = json(&again);
    let backup = report["backup"].as_str().expect("overwriting keeps a backup");
    assert!(PathBuf::from(backup).exists());
    assert!(backup.contains(".before-pcai-"));
}

// Protects: retired hosts in an input stop the import with exit 1, a `refused` entry and no file.
// Detects: a retired host reaching a real inventory. The input is the synthetic fixture with one
// key renamed, so the only difference from the passing import above is that name.
#[test]
fn import_refuses_a_retired_host_and_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let text = std::fs::read_to_string(fixture("fleet-paths.synthetic.json")).unwrap();
    let bad = dir.path().join("fp.json");
    std::fs::write(&bad, text.replace("example-nas", "vigil1")).unwrap();
    let out_path = dir.path().join("out.json");
    let tb = fixture("thunderbolt-peers.synthetic.json");
    let out = pcai_tb(&import_args(
        &["--out", out_path.to_str().unwrap(), "--prefer", "fleet-paths"],
        bad.to_str().unwrap(),
        tb.to_str().unwrap(),
    ));
    assert_eq!(out.status.code(), Some(1));
    let report = json(&out);
    assert_eq!(report["ok"], false);
    assert_eq!(report["refused"][0]["name"], "vigil1");
    assert_eq!(report["refused"][0]["source"], "fleet-paths");
    assert!(!out_path.exists());
}

fn pcai_tb_env(args: &[&str], envs: &[(&str, &str)], removed: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_pcai-tb"));
    cmd.args(args);
    for key in removed {
        cmd.env_remove(key);
    }
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.output().expect("run pcai-tb")
}

// Protects: the owner policy that real values live in local config and the code never falls back to
// built-in host data. The inventory is --inventory (alias --file), else PCAI_FLEET_INVENTORY, else a
// per-OS default that must exist; with none of them the command exits 2 and names every place it
// looked. Detects: a hidden default, a changed precedence, or a flag alias that stopped working.
// Uses an empty temporary home so the real private file on the test machine is never read.
#[test]
fn inventory_location_comes_from_flag_env_or_default_and_never_from_built_in_data() {
    let home = tempfile::tempdir().unwrap();
    let home_s = home.path().to_str().unwrap();
    let empty_env = [
        ("HOME", home_s),
        ("USERPROFILE", home_s),
        ("LOCALAPPDATA", home_s),
        ("XDG_CONFIG_HOME", home_s),
    ];
    let ex = example();

    let none = pcai_tb_env(&["inventory", "validate"], &empty_env, &["PCAI_FLEET_INVENTORY"]);
    assert_eq!(none.status.code(), Some(2), "{}", stderr(&none));
    assert!(none.stdout.is_empty());
    assert!(stderr(&none).contains("PCAI_FLEET_INVENTORY"), "{}", stderr(&none));
    assert!(
        stderr(&none).contains("fleet-inventory.json"),
        "the search list is shown: {}",
        stderr(&none)
    );

    let by_flag = pcai_tb_env(
        &["inventory", "validate", "--inventory", &ex],
        &empty_env,
        &["PCAI_FLEET_INVENTORY"],
    );
    assert_eq!(by_flag.status.code(), Some(0), "{}", stderr(&by_flag));
    let by_alias = pcai_tb_env(
        &["inventory", "validate", "--file", &ex],
        &empty_env,
        &["PCAI_FLEET_INVENTORY"],
    );
    assert_eq!(by_alias.status.code(), Some(0));

    let mut with_env: Vec<(&str, &str)> = empty_env.to_vec();
    with_env.push(("PCAI_FLEET_INVENTORY", &ex));
    let by_env = pcai_tb_env(&["inventory", "validate"], &with_env, &[]);
    assert_eq!(by_env.status.code(), Some(0), "{}", stderr(&by_env));
    assert_eq!(json(&by_env)["file"], ex.as_str());

    let flag_beats_env = pcai_tb_env(
        &["inventory", "validate", "--inventory", "no-such-file.json"],
        &with_env,
        &[],
    );
    assert_eq!(
        flag_beats_env.status.code(),
        Some(1),
        "the flag wins even when the env names a good file"
    );
    assert_eq!(json(&flag_beats_env)["errors"][0]["code"], "read-failed");

    let machine = home.path().join(".machine");
    std::fs::create_dir_all(&machine).unwrap();
    std::fs::copy(&ex, machine.join("fleet-inventory.json")).unwrap();
    let by_default = pcai_tb_env(&["inventory", "validate"], &empty_env, &["PCAI_FLEET_INVENTORY"]);
    assert_eq!(by_default.status.code(), Some(0), "{}", stderr(&by_default));
    assert!(json(&by_default)["file"]
        .as_str()
        .unwrap()
        .replace('\\', "/")
        .contains(".machine/fleet-inventory.json"));
}

// Protects: validate --headscale-nodes cross-checks tailnet names against headscale-ops nodes.yml and
// fails on a name the tailnet does not know. Positive control: the matching synthetic nodes file passes.
// Detects: a cross-check that is skipped, or that exits 0 on a mismatch.
#[test]
fn validate_cross_checks_tailnet_names_against_headscale_nodes() {
    let nodes = fixture("headscale-nodes.synthetic.yml");
    let ok = pcai_tb(&[
        "inventory",
        "validate",
        "--inventory",
        &example(),
        "--headscale-nodes",
        nodes.to_str().unwrap(),
    ]);
    assert_eq!(ok.status.code(), Some(0), "{}", String::from_utf8_lossy(&ok.stdout));

    let dir = tempfile::tempdir().unwrap();
    let text = std::fs::read_to_string(&nodes).unwrap();
    let bad = text.replace(
        "example-server.tailnet.example.invalid",
        "example-server.tailnet.example.test",
    );
    assert_ne!(bad, text);
    let bad_path = dir.path().join("nodes.yml");
    std::fs::write(&bad_path, bad).unwrap();
    let out = pcai_tb(&[
        "inventory",
        "validate",
        "--inventory",
        &example(),
        "--headscale-nodes",
        bad_path.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(1));
    let codes: Vec<String> = json(&out)["errors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["code"].as_str().unwrap().to_string())
        .collect();
    assert!(codes.contains(&"tailnet-name-unknown".to_string()), "{codes:?}");

    let missing = pcai_tb(&[
        "inventory",
        "validate",
        "--inventory",
        &example(),
        "--headscale-nodes",
        dir.path().join("none.yml").to_str().unwrap(),
    ]);
    assert_eq!(missing.status.code(), Some(1));
    assert_eq!(json(&missing)["errors"][0]["code"], "read-failed");
}
