//! Black-box contract for the `shared-mcp-header` binary: argv and a token directory in; exit code, stdout and
//! stderr out. MCP clients (Claude Code `headersHelper`, Codex `http_headers_helper`) parse stdout as one JSON
//! object and log stderr, so the contract is: success prints exactly one JSON line; every failure prints nothing
//! on stdout and never echoes the token.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const GOOD_TOKEN: &str = "Ab3dEf6hIj9lMn2pQr5tUv8xYz1bCd4fGh7jKl0nPq3sTu6wXy9AbCdEfGhIjKlM"; // 64 bytes
static NEXT: AtomicUsize = AtomicUsize::new(0);

/// A fresh, empty token directory under the system temp dir, removed on drop.
struct TokenDir(PathBuf);

impl TokenDir {
    fn new() -> Self {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("smh-contract-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp token dir");
        Self(dir)
    }

    /// Writes `<service>.token` with owner-only permissions, as the real token files have.
    fn write(&self, service: &str, content: &[u8]) -> PathBuf {
        let path = self.0.join(format!("{service}.token"));
        std::fs::write(&path, content).expect("write token");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).expect("chmod 600");
        }
        path
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TokenDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_shared-mcp-header"))
        .args(args)
        // The tests pass --dir; keep the runner's own override and home out of every case.
        .env_remove("SHARED_MCP_TOKEN_DIR")
        .output()
        .expect("spawn shared-mcp-header")
}

fn run_in(dir: &TokenDir, service: &str) -> Output {
    run(&["--dir", dir.path().to_str().expect("utf-8 temp path"), service])
}

/// Asserts the failure contract: the expected exit code, empty stdout, one stderr line without the token.
fn assert_failure(out: &Output, code: i32, secret: &str) {
    assert_eq!(
        out.status.code(),
        Some(code),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stdout.is_empty(),
        "stdout must be empty on failure: {:?}",
        out.stdout
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.starts_with("shared-mcp-header: "), "{err}");
    if !secret.is_empty() {
        assert!(!err.contains(secret), "stderr leaked the token: {err}");
    }
}

// Why: this is the one output clients consume. It must be a single line of JSON whose only key maps to
// "Bearer <token>", with nothing on stderr to clutter client logs.
#[test]
fn prints_one_json_line_with_the_bearer_token() {
    let dir = TokenDir::new();
    dir.write("memory_mcp_rs", GOOD_TOKEN.as_bytes());
    let out = run_in(&dir, "memory_mcp_rs");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.stderr.is_empty());
    let text = String::from_utf8(out.stdout).expect("utf-8 stdout");
    assert_eq!(text.lines().count(), 1, "{text:?}");
    let json: serde_json::Value = serde_json::from_str(text.trim_end()).expect("stdout is JSON");
    let obj = json.as_object().expect("JSON object");
    assert_eq!(obj.len(), 1);
    assert_eq!(obj["Authorization"], format!("Bearer {GOOD_TOKEN}"));
}

// Why: token files are written by hand and by scripts, so a trailing newline, CRLF or a BOM-free leading space
// must not end up inside the header value.
#[test]
fn trims_surrounding_whitespace_and_crlf() {
    let dir = TokenDir::new();
    dir.write("svc", format!("  {GOOD_TOKEN}\r\n").as_bytes());
    let out = run_in(&dir, "svc");
    assert_eq!(out.status.code(), Some(0));
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("JSON");
    assert_eq!(json["Authorization"], format!("Bearer {GOOD_TOKEN}"));
}

// Why: a quote or backslash is printable ASCII and so allowed, and must be escaped or the client gets broken JSON.
#[test]
fn escapes_json_special_characters() {
    let dir = TokenDir::new();
    let token = format!("{}\"\\end", &GOOD_TOKEN[..40]);
    dir.write("svc", token.as_bytes());
    let out = run_in(&dir, "svc");
    assert_eq!(out.status.code(), Some(0));
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid JSON despite quote");
    assert_eq!(json["Authorization"], format!("Bearer {token}"));
}

// Why: a missing file is the common misconfiguration; the client must get a non-zero exit and no header.
#[test]
fn missing_token_file_exits_1() {
    let dir = TokenDir::new();
    assert_failure(&run_in(&dir, "absent"), 1, "");
}

// Why: a truncated or placeholder token would be sent and rejected later with a confusing 401; refuse it here.
// The short value doubles as a leak check: it must not appear on stderr.
#[test]
fn short_token_exits_1_without_echoing_it() {
    let dir = TokenDir::new();
    dir.write("svc", b"short-secret-value-123");
    assert_failure(&run_in(&dir, "svc"), 1, "short-secret-value-123");
}

// Why: inner whitespace or control bytes mean the file holds something other than one token.
#[test]
fn inner_whitespace_or_control_bytes_exit_1() {
    let dir = TokenDir::new();
    let spaced = format!("{} {}", &GOOD_TOKEN[..32], &GOOD_TOKEN[32..]);
    dir.write("spaced", spaced.as_bytes());
    assert_failure(&run_in(&dir, "spaced"), 1, &GOOD_TOKEN[..32]);
    let mut ctl = GOOD_TOKEN.as_bytes().to_vec();
    ctl[10] = 0x07;
    dir.write("ctl", &ctl);
    assert_failure(&run_in(&dir, "ctl"), 1, &GOOD_TOKEN[11..]);
}

// Why: the reader is bounded so a wrong path (a log, a binary) cannot make the helper read a large file.
#[test]
fn oversized_file_exits_1() {
    let dir = TokenDir::new();
    dir.write("big", "A".repeat(4097).as_bytes());
    let out = run_in(&dir, "big");
    assert_failure(&out, 1, "");
    assert!(String::from_utf8_lossy(&out.stderr).contains("larger than 4096 bytes"));
}

// Why: a directory where the file should be must be refused by the regular-file rule. The message is asserted
// because opening a directory also fails on Windows, which would hide a missing rule behind the same exit code.
#[test]
fn directory_in_place_of_file_exits_1() {
    let dir = TokenDir::new();
    std::fs::create_dir(dir.path().join("svc.token")).expect("mkdir");
    let out = run_in(&dir, "svc");
    assert_failure(&out, 1, "");
    assert!(String::from_utf8_lossy(&out.stderr).contains("not a regular file"));
}

// Why: the service name becomes a file stem; a separator or leading dot would read files outside the directory.
// Positive control: the same directory holds a valid token one level up, which a traversal would reach.
#[test]
fn unsafe_service_names_exit_2() {
    let dir = TokenDir::new();
    dir.write("outside", GOOD_TOKEN.as_bytes());
    let nested = dir.path().join("inner");
    std::fs::create_dir(&nested).expect("mkdir inner");
    let nested = nested.to_str().expect("utf-8");
    for bad in ["../outside", "a/b", ".hidden", ""] {
        let out = run(&["--dir", nested, bad]);
        assert_failure(&out, 2, GOOD_TOKEN);
    }
}

// Why: a usage mistake must fail loudly with exit 2, never print a header for a guessed service.
#[test]
fn usage_errors_exit_2() {
    for args in [
        &[][..],
        &["a", "b"][..],
        &["--dir"][..],
        &["--bogus", "svc"][..],
        &["--dir", "x", "--dir", "y", "s"][..],
    ] {
        let out = run(args);
        assert_eq!(out.status.code(), Some(2), "args {args:?}");
        assert!(out.stdout.is_empty(), "args {args:?}");
    }
}

// Why: `--help` and `--version` are how operators check which build is installed; both succeed on stdout.
#[test]
fn help_and_version_exit_0() {
    let help = run(&["--help"]);
    assert_eq!(help.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&help.stdout).contains("usage: shared-mcp-header"));
    let version = run(&["--version"]);
    assert_eq!(version.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&version.stdout).starts_with("shared-mcp-header "));
}

// Why: without --dir the helper must find the token through SHARED_MCP_TOKEN_DIR, which is how the switch
// commands keep working in sessions that redirect USERPROFILE or HOME.
#[test]
fn token_dir_environment_override_is_used() {
    let dir = TokenDir::new();
    dir.write("svc", GOOD_TOKEN.as_bytes());
    let out = Command::new(env!("CARGO_BIN_EXE_shared-mcp-header"))
        .arg("svc")
        .env("SHARED_MCP_TOKEN_DIR", dir.path())
        .output()
        .expect("spawn");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

// Why: on Unix the token must be owner-only. A file readable by others is a leak, so refuse it rather than use it.
#[cfg(unix)]
#[test]
fn group_or_world_readable_file_exits_1() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TokenDir::new();
    let path = dir.write("svc", GOOD_TOKEN.as_bytes());
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).expect("chmod 644");
    assert_failure(&run_in(&dir, "svc"), 1, GOOD_TOKEN);
}

// Why: a symbolic link in place of the token file could point anywhere; only a regular file is accepted.
#[cfg(unix)]
#[test]
fn symlink_in_place_of_file_exits_1() {
    let dir = TokenDir::new();
    let real = dir.write("real", GOOD_TOKEN.as_bytes());
    std::os::unix::fs::symlink(&real, dir.path().join("svc.token")).expect("symlink");
    assert_failure(&run_in(&dir, "svc"), 1, GOOD_TOKEN);
}
