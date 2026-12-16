//! Black-box contract for `pcai-tb transit-profile`: argv in, exit code and stdout/stderr out.
//!
//! Why this exists: the subcommand renders host configuration an owner installs by hand, so its two promises must
//! hold in the built binary and not only in the library: it prints to stdout and nothing else, and it fails with a
//! nonzero exit and an empty stdout on bad input, so a pipeline into a file never leaves a half-written profile.
//! See `docs/usb4/switch-mode-parity.md`.

use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_pcai-tb"))
        .arg("transit-profile")
        .args(args)
        // The subcommand must not need a registry; an unreadable path proves it never loads one.
        .env("PCAI_TB_REGISTRY", "Z:/does/not/exist.json")
        .output()
        .expect("run pcai-tb")
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("utf-8 stdout")
}

// Protects the happy path of each profile kind and the no-registry rule; detects a dispatch that falls through to
// the registry-loading subcommands or prints extra text. Needs the built binary only.
#[test]
fn link_and_sysctl_print_profiles_and_need_no_registry() {
    let link = run(&["link"]);
    assert!(link.status.success(), "{}", String::from_utf8_lossy(&link.stderr));
    let text = stdout(&link);
    assert!(text.contains("Driver=thunderbolt-net"), "{text}");
    assert!(text.contains("TCPSegmentationOffload=no"), "{text}");

    let sysctl = run(&["sysctl"]);
    assert!(sysctl.status.success(), "{}", String::from_utf8_lossy(&sysctl.stderr));
    assert!(stdout(&sysctl).contains("net.ipv4.ip_forward=1"));
    assert!(!stdout(&sysctl).contains("ipv6"));
}

// Protects the fail-closed rule; detects a bad pin, a half pin, an unknown kind or no kind that exits zero or
// prints partial output. Positive control: the matching good invocation above succeeds. Needs the built binary only.
#[test]
fn bad_input_exits_nonzero_with_empty_stdout() {
    for args in [
        vec!["link", "--pin-path", "pci-0000:00:0a.0"],
        vec!["link", "--pin-path", "pci-0000:00:0a.0", "--pin-name", "bad name"],
        vec!["sysctl", "--bogus"],
        vec!["bogus"],
        vec![],
    ] {
        let output = run(&args);
        assert!(!output.status.success(), "{args:?} must fail");
        assert!(
            stdout(&output).is_empty(),
            "{args:?} printed to stdout: {}",
            stdout(&output)
        );
        assert!(!output.stderr.is_empty(), "{args:?} must explain itself on stderr");
    }
}

// Protects discoverability; detects help that is missing or exits nonzero. Needs the built binary only.
#[test]
fn help_lists_the_two_kinds() {
    let output = run(&["--help"]);
    assert!(output.status.success());
    let text = stdout(&output);
    assert!(text.contains("link") && text.contains("sysctl"), "{text}");
}
