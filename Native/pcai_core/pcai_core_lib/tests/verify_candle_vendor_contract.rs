use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;
use tempfile::tempdir;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .canonicalize()
        .expect("canonicalize repo root")
}

fn verifier_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pcai-verify-candle")
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("create dst dir");
    for entry in fs::read_dir(src).expect("read src dir") {
        let entry = entry.expect("dir entry");
        let ty = entry.file_type().expect("file type");
        let target = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).expect("copy file");
        }
    }
}

#[test]
fn verifies_actual_vendor_tree() {
    let vendor = repo_root().join("vendor");
    let output = Command::new(verifier_bin())
        .arg("--vendor")
        .arg(&vendor)
        .output()
        .expect("run pcai-verify-candle");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    let parsed: Value = serde_json::from_str(stdout.trim()).expect("valid json stdout");
    assert_eq!(parsed["packages"], 3);
    assert_eq!(parsed["files"], 319);
    assert_eq!(parsed["modified_files"], 12);
    assert_eq!(stdout.trim(), r#"{"files": 319, "modified_files": 12, "packages": 3}"#);
}

#[test]
fn rejects_unknown_cli_arguments_with_exit_2() {
    let output = Command::new(verifier_bin())
        .arg("--bogus")
        .output()
        .expect("run pcai-verify-candle");
    assert_eq!(output.status.code(), Some(2));
    assert!(!output.stderr.is_empty());
}

#[test]
fn rejects_mutated_upstream_license_bytes() {
    let tmp = tempdir().expect("tempdir");
    let vendor = tmp.path().join("vendor");
    copy_dir_recursive(&repo_root().join("vendor"), &vendor);

    let license = vendor.join("candle-core-0.11.0").join("LICENSE");
    let mut bytes = fs::read(&license).expect("read LICENSE");
    bytes.extend_from_slice(b"\nowned custody mutation\n");
    fs::write(&license, bytes).expect("write mutated LICENSE");

    let output = Command::new(verifier_bin())
        .arg("--vendor")
        .arg(&vendor)
        .output()
        .expect("run pcai-verify-candle");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("Source bytes differ"), "stderr: {stderr}");
}

#[test]
fn rejects_extra_untracked_package_file() {
    let tmp = tempdir().expect("tempdir");
    let vendor = tmp.path().join("vendor");
    copy_dir_recursive(&repo_root().join("vendor"), &vendor);

    fs::write(vendor.join("candle-core-0.11.0").join("extra.rs"), b"// extra\n").expect("write extra file");

    let output = Command::new(verifier_bin())
        .arg("--vendor")
        .arg(&vendor)
        .output()
        .expect("run pcai-verify-candle");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("Unexpected/missing package files"), "stderr: {stderr}");
}

#[test]
fn rejects_tampered_erf_and_patch_files() {
    let tmp = tempdir().expect("tempdir");
    let vendor = tmp.path().join("vendor");
    copy_dir_recursive(&repo_root().join("vendor"), &vendor);

    // Tamper patch receipt bytes first.
    let patch = vendor.join("patches").join("candle-core-0.11.0-zip9.patch");
    let mut patch_bytes = fs::read(&patch).expect("read patch");
    patch_bytes.push(b'\n');
    fs::write(&patch, patch_bytes).expect("write mutated patch");

    let output = Command::new(verifier_bin())
        .arg("--vendor")
        .arg(&vendor)
        .output()
        .expect("run pcai-verify-candle");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("Backport patch bytes differ"), "stderr: {stderr}");

    // Restore patch and tamper src/cpu/erf.rs.
    fs::copy(
        repo_root()
            .join("vendor")
            .join("patches")
            .join("candle-core-0.11.0-zip9.patch"),
        &patch,
    )
    .expect("restore patch");

    let erf = vendor.join("candle-core-0.11.0").join("src").join("cpu").join("erf.rs");
    let mut erf_bytes = fs::read(&erf).expect("read erf.rs");
    erf_bytes.extend_from_slice(b"\nuse std::f64;\n");
    fs::write(&erf, erf_bytes).expect("write mutated erf.rs");

    let output = Command::new(verifier_bin())
        .arg("--vendor")
        .arg(&vendor)
        .output()
        .expect("run pcai-verify-candle");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("Source bytes differ"), "stderr: {stderr}");
}

#[test]
fn matches_python_verifier_stdout_and_exit_codes() {
    let root = repo_root();
    let vendor = root.join("vendor");
    let py_script = root.join("Tools").join("verify_candle_vendor.py");

    let py_output = Command::new("uv")
        .args(["run", "--no-project", "python"])
        .arg(&py_script)
        .arg("--vendor")
        .arg(&vendor)
        .output();

    let py_output = match py_output {
        Ok(out) => out,
        Err(_) => {
            // Fall back to python3/python if uv is absent on a minimal host.
            let candidate = if cfg!(windows) { "python" } else { "python3" };
            Command::new(candidate)
                .arg(&py_script)
                .arg("--vendor")
                .arg(&vendor)
                .output()
                .expect("run python verifier")
        }
    };

    let rs_output = Command::new(verifier_bin())
        .arg("--vendor")
        .arg(&vendor)
        .output()
        .expect("run rust verifier");

    assert_eq!(py_output.status.code(), rs_output.status.code());
    assert_eq!(
        String::from_utf8_lossy(&py_output.stdout).trim(),
        String::from_utf8_lossy(&rs_output.stdout).trim()
    );
}
