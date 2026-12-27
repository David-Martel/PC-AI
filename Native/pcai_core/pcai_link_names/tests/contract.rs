//! Protect live-name changes against stale addresses, overrides and spoofed paths.
//! Only the compiled CLI is used. Fixtures exercise the same parser and renderer as apply.
use serde_json::json;
use std::io::Write;
use std::process::{Command, Stdio};
fn check(text: &str, v: serde_json::Value, ok: bool) -> String {
    let mut p = Command::new(env!("CARGO_BIN_EXE_pcai-link-names"))
        .arg("--fixture")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = json!({"hosts":text,"name":"lab-a"});
    input["observation"] = v;
    p.stdin.take().unwrap().write_all(input.to_string().as_bytes()).unwrap();
    let out = p.wait_with_output().unwrap();
    assert_eq!(out.status.success(), ok, "{out:?}");
    if !ok {
        assert!(out.stdout.is_empty() && !out.stderr.is_empty());
        return String::new();
    }
    assert_eq!(out.stderr, [] as [u8; 0]);
    let body: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    body["hosts"].as_str().unwrap().to_owned()
}
/// A recable, a miss and a conflict exercise `render()` through the CLI without admin access.
#[test]
fn follows_peer_only_and_withdraws_on_loss() {
    let mut a = json!({"schema":"pcai.ssh-resolve/v1","host":"lab-a","fingerprint":"SHA256:EXAMPLE","selected":{"class":"usb4","addr":"172.20.20.2:22","source":"usb4-pairwise-ipv4","interface":{"guid":"port-a","index":13}}});
    let original = "# preserve\r\n127.0.0.1 localhost\r\n";
    let first = check(original, a.clone(), true);
    assert!(first.contains("172.20.20.2\tlab-a-tb"));
    assert_eq!(check(&first, a.clone(), true), first);
    let lone = "\u{feff}172.20.20.2\tlab-a-tb\t# pcai-live-usb4\r\n";
    let moved = format!("{lone}# a different writer appended this\r\n");
    assert_eq!(check(&moved, a.clone(), true), moved);
    let empty = check(lone, serde_json::Value::Null, true);
    assert!(empty.starts_with('\u{feff}') && !empty.contains("lab-a"));
    assert_eq!(check(&empty, serde_json::Value::Null, true), empty);
    a["selected"]["addr"] = json!("172.30.1.3:22");
    a["selected"]["interface"]["index"] = json!(99);
    let next = check(&first, a.clone(), true);
    assert!(!next.contains("172.20.20.2") && next.contains("172.30.1.3"));
    assert_eq!(check(&next, serde_json::Value::Null, true), original);
    check("192.168.1.2 other LAB-A-TB", a.clone(), false);
    for key in ["host", "fingerprint", "schema"] {
        let mut bad = a.clone();
        bad[key] = json!("other");
        check(original, bad, false);
    }
    for key in ["class", "addr", "source", "interface"] {
        let mut bad = a.clone();
        bad["selected"][key] = json!("other");
        check(original, bad, false);
    }
    a["selected"]["addr"] = json!("[fe80::a%3]:22");
    a["selected"]["source"] = json!("usb4-hash-link-local");
    assert_eq!(check(&next, a, true), original);
}

/// Protects against a name that outlives its peer. Detects an entry of ours that stays after the peer was removed or
/// renamed in the settings, and a foreign or edited line that is removed with it. Needs the CLI. Breadcrumb: `render`.
#[test]
fn withdraws_names_of_peers_no_longer_configured() {
    let ours = "172.20.20.2\tlab-old-tb\t# pcai-live-usb4\r\n";
    let others = concat!(
        "172.20.20.3 lab-foreign-tb\r\n",
        "172.20.20.4\tlab-note-tb\t# pcai-live-usb4 kept by hand\r\n",
        "172.20.20.5\tplain-name\t# pcai-live-usb4\r\n",
    );
    let text = format!("# preserve\r\n{ours}{others}");
    let left = check(&text, serde_json::Value::Null, true);
    assert_eq!(left, format!("# preserve\r\n{others}"));
}

/// Protects a plain `-tb` name from a path through another host, and the run from failing on one. Detects a
/// `usb4-routed` answer (`pcai-tb connect` reaching a peer one hop away) reported as a failed check, or published as
/// if the peer were on this host's cable. It reads as not connected: our old line goes and the exit is 0. Positive
/// control: the same answer from the direct pairwise address is published in `follows_peer_only_and_withdraws_on_loss`.
/// Needs the CLI. Breadcrumb: `address`.
#[test]
fn a_routed_answer_reads_as_not_connected() {
    let routed = json!({"schema":"pcai.ssh-resolve/v1","host":"lab-a","fingerprint":"SHA256:EXAMPLE","selected":{"class":"usb4","addr":"172.20.20.2:22","source":"usb4-routed","interface":{"guid":"port-a","index":13}}});
    let text = "172.20.20.2\tlab-a-tb\t# pcai-live-usb4\r\n# preserve\r\n";
    assert_eq!(check(text, routed, true), "# preserve\r\n");
}
