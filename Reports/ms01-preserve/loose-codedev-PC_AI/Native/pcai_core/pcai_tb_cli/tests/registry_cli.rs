use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("pcai-tb-{name}-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn repo_registry_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../Config/thunderbolt-peers.json")
}

#[test]
fn cli_fails_when_explicit_registry_is_missing() {
    let dir = temp_dir("missing-explicit-registry");
    let missing = dir.join("missing.json");

    let output = Command::new(env!("CARGO_BIN_EXE_pcai-tb"))
        .args([
            "identity",
            "--computer",
            "minisforum",
            "--registry",
            missing.to_str().expect("utf8 path"),
            "--compact",
        ])
        .output()
        .expect("run pcai-tb");

    let _ = fs::remove_dir_all(&dir);
    assert!(
        !output.status.success(),
        "expected missing --registry to fail, stdout={}, stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Explicit registry does not exist"),
        "unexpected stderr: {stderr}"
    );
}

#[test]
fn cli_fails_when_default_registry_is_malformed() {
    let dir = temp_dir("malformed-default-registry");
    let machine_dir = dir.join(".machine");
    fs::create_dir_all(&machine_dir).expect("create .machine");
    fs::write(machine_dir.join("thunderbolt-peers.json"), "{not-json").expect("write invalid json");

    let output = Command::new(env!("CARGO_BIN_EXE_pcai-tb"))
        .args(["identity", "--computer", "minisforum", "--compact"])
        .env("HOME", &dir)
        .env("USERPROFILE", &dir)
        .output()
        .expect("run pcai-tb");

    let _ = fs::remove_dir_all(&dir);
    assert!(
        !output.status.success(),
        "expected malformed default registry to fail, stdout={}, stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Invalid Thunderbolt peer registry JSON"),
        "unexpected stderr: {stderr}"
    );
}

#[test]
fn status_fails_when_explicit_registry_is_missing() {
    let dir = temp_dir("status-missing-explicit-registry");
    let missing = dir.join("missing.json");

    let output = Command::new(env!("CARGO_BIN_EXE_pcai-tb"))
        .args([
            "status",
            "--registry",
            missing.to_str().expect("utf8 path"),
            "--compact",
        ])
        .output()
        .expect("run pcai-tb");

    let _ = fs::remove_dir_all(&dir);
    assert!(
        !output.status.success(),
        "expected status with missing --registry to fail, stdout={}, stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Explicit registry does not exist"),
        "unexpected stderr: {stderr}"
    );
}

#[test]
fn cli_rejects_unknown_flags() {
    let reg = repo_registry_path();
    let output = Command::new(env!("CARGO_BIN_EXE_pcai-tb"))
        .args([
            "identity",
            "--registry",
            reg.to_str().expect("utf8 path"),
            "--bogus-nonexistent-flag",
        ])
        .output()
        .expect("run pcai-tb");

    assert!(
        !output.status.success(),
        "expected unknown CLI flag to fail, stdout={}, stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Unknown option '--bogus-nonexistent-flag'"),
        "unexpected stderr: {stderr}"
    );
}

#[test]
fn cli_rejects_missing_or_invalid_numeric_option_values() {
    let reg = repo_registry_path();
    for bad_args in [
        vec!["register", "--mtu"],
        vec!["register", "--mtu", "not-a-number"],
        vec!["register", "--mtu", "500"],
        vec!["register", "--metric", "0"],
        vec!["discover", "--timeout-ms", "0"],
        vec!["benchmark", "--iterations", "0"],
    ] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_pcai-tb"));
        cmd.args(&bad_args)
            .args(["--registry", reg.to_str().expect("utf8 path")]);
        let output = cmd.output().expect("run pcai-tb");
        assert!(
            !output.status.success(),
            "expected invalid CLI args {bad_args:?} to fail, stdout={}, stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn cli_resolves_minisforum_and_millylaptop1_pair() {
    let reg = repo_registry_path();
    let output = Command::new(env!("CARGO_BIN_EXE_pcai-tb"))
        .args([
            "identity",
            "--computer",
            "minisforum-ms01",
            "--peer",
            "millylaptop1-usb4",
            "--registry",
            reg.to_str().expect("utf8 path"),
            "--compact",
        ])
        .output()
        .expect("run pcai-tb");

    assert!(
        output.status.success(),
        "expected identity resolution for minisforum<->millylaptop1 to succeed, stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let json: serde_json::Value = serde_json::from_str(&stdout).expect("valid json output");
    assert_eq!(json["ComputerName"], "minisforum");
    assert_eq!(json["IsKnownFleetPeer"], true);
    assert_eq!(json["PeerComputerName"], "millylaptop1");
    assert_eq!(json["PairwiseIpv4"]["PairKey"], "millylaptop1<->minisforum");
}

// trace: TR-FABRIC-F09 [verifies]
// trace: TR-FABRIC-F11 [verifies]
#[test]
fn cli_switch_subcommand_parses_ipam_and_sfp_topologies() {
    let reg = repo_registry_path();
    let output = Command::new(env!("CARGO_BIN_EXE_pcai-tb"))
        .args(["switch", "--registry", reg.to_str().expect("utf8 path"), "--compact"])
        .output()
        .expect("run pcai-tb switch");

    assert!(
        output.status.success(),
        "expected switch subcommand to succeed, stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let json: serde_json::Value = serde_json::from_str(&stdout).expect("valid json output");
    assert_eq!(
        json["IpamAllocations"]["p2pThunderboltUlaPrefix"],
        "fd00:7462:7032::/48"
    );
    assert_eq!(
        json["IpamAllocations"]["bridgedLanCanaryUlaPrefix"],
        "fd5f:743d:6f55:50::/64"
    );
    assert_eq!(json["IpamAllocations"]["bridgedLanPolicyTable"], 6150);
    assert!(
        json["TopologyLinks"].as_array().map(|a| a.len() >= 4).unwrap_or(false),
        "expected TopologyLinks array in switch output"
    );
    assert!(
        json["SharedSubnetRoutes"]
            .as_array()
            .map(|a| a.len() >= 2)
            .unwrap_or(false),
        "expected SharedSubnetRoutes array in switch output"
    );
}

// trace: TR-FABRIC-F10 [verifies]
// trace: TR-FABRIC-F12 [verifies]
// trace: TR-FABRIC-F13 [verifies]
#[test]
fn cli_vnv_subcommand_emits_vigil_hil_device_evidence() {
    let reg = repo_registry_path();
    let dir = temp_dir("vnv-evidence-output");
    let out_file = dir.join("hil-evidence.json");
    let pass_reg_file = dir.join("pass-registry.json");

    let mut reg_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&reg).expect("read repo registry")).expect("parse repo registry");
    if let Some(arr) = reg_json["sfpSwitchTopologies"].as_array_mut() {
        for item in arr {
            item["host"] = serde_json::Value::String("fixture-switch-host".to_string());
        }
    }
    fs::write(&pass_reg_file, serde_json::to_string_pretty(&reg_json).unwrap()).expect("write pass registry");

    let output = Command::new(env!("CARGO_BIN_EXE_pcai-tb"))
        .args([
            "vnv",
            "--registry",
            pass_reg_file.to_str().expect("utf8 path"),
            "--output",
            out_file.to_str().expect("utf8 path"),
            "--compact",
        ])
        .output()
        .expect("run pcai-tb vnv");

    assert!(
        output.status.success(),
        "expected vnv subcommand to succeed, stdout={}, stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(out_file.is_file(), "expected V&V evidence output file to be written");
    let raw_file = fs::read_to_string(&out_file).expect("read vnv evidence file");

    let json: serde_json::Value = serde_json::from_str(&raw_file).expect("valid vnv json");
    assert_eq!(json["schema"], "vigil.hil-device-evidence/v1");
    assert_eq!(json["overall_status"], "PASS");
    let gates = json["requirement_gates"].as_array().expect("requirement_gates array");
    assert_eq!(gates.len(), 5);
    for expected_trace in [
        "TR-FABRIC-F09",
        "TR-FABRIC-F10",
        "TR-FABRIC-F11",
        "TR-FABRIC-F12",
        "TR-FABRIC-F13",
    ] {
        assert!(
            gates
                .iter()
                .any(|g| g["traceId"] == expected_trace && g["status"] == "PASS"),
            "missing or failed gate {expected_trace} in {gates:?}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
