//! Parts of `pcai-link-names` that do not depend on Windows: which resolver answers are accepted, how the hosts file is
//! rewritten, and how long a helper program may run. The README describes the program.

use anyhow::{ensure, Context, Result};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fmt::Write as _,
    io::Read,
    net::{Ipv4Addr, SocketAddr},
    process::{Command, ExitStatus, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

#[cfg(windows)]
pub mod windows;

const MARK: &str = "# pcai-live-usb4";

/// Peer name to its verified address. `None` withdraws the name.
pub type Map = BTreeMap<String, Option<Ipv4Addr>>;

/// The `pcai-tb connect` options of every name check, after the peer's name.
pub const RESOLVE_OPTIONS: &[&str] = &[
    "--path",
    "usb4",
    "--no-routed",
    "--no-hint",
    "--resolve-only",
    "--deadline-ms",
    "6500",
];

/// Accepts only an answer about this peer, over USB4, on a pairwise private address.
///
/// # Errors
/// When the answer is about something else.
pub fn address(name: &str, o: &Value) -> Result<Option<Ipv4Addr>> {
    if o.is_null() {
        return Ok(None);
    }
    let s = &o["selected"];
    ensure!(
        o["schema"] == "pcai.ssh-resolve/v1"
            && o["host"] == name
            && o["fingerprint"]
                .as_str()
                .is_some_and(|f| f.starts_with("SHA256:") && f.len() > 7)
            && s["class"] == "usb4"
            && s["interface"]["index"].as_u64().is_some_and(|i| i > 0)
            && s["interface"]["guid"].as_str().is_some_and(|g| !g.is_empty()),
        "unexpected resolver identity"
    );
    // A zone number is local to a socket and cannot be encoded by the Windows hosts file.
    let target = s["addr"]
        .as_str()
        .context("missing destination")?
        .parse::<SocketAddr>()?;
    ensure!(target.port() == 22, "unexpected port");
    if let SocketAddr::V4(v) = target {
        ensure!(
            s["source"] == "usb4-pairwise-ipv4" && v.ip().is_private(),
            "ineligible route"
        );
        return Ok(Some(*v.ip()));
    }
    Ok(None)
}

/// Whether a peer name can be used as a host name with `-tb` appended.
#[must_use]
pub fn valid_name(name: &str) -> bool {
    let allowed = |c: u8| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-';
    !name.is_empty() && name.len() <= 60 && name.bytes().all(allowed)
}

/// The peers in `link-names.json` with their key fingerprints. The list may be empty: then every name is withdrawn.
///
/// # Errors
/// When `pins` is missing or damaged. Such a file must not look like an empty list.
pub fn enrolled(config: &Value) -> Result<Vec<(String, String)>> {
    let pins = config["pins"].as_object().context("pins")?;
    ensure!(pins.len() <= 8, "too many peers");
    pins.iter()
        .map(|(name, pin)| {
            ensure!(valid_name(name), "invalid peer");
            Ok((name.clone(), pin.as_str().context("pin")?.to_owned()))
        })
        .collect()
}

/// The peer of a line that this program wrote. A line in any other form belongs to someone else.
fn managed_peer(line: &str) -> Option<&str> {
    let (address, rest) = line.split_once('\t')?;
    let name = rest.strip_suffix(MARK)?.strip_suffix("-tb\t")?;
    (address.parse::<Ipv4Addr>().is_ok() && valid_name(name)).then_some(name)
}

/// Rewrites the text of the hosts file. Only this program's own lines, and the exact `legacy` lines, change.
///
/// # Errors
/// When another line already uses one of the names, or two peers share an address.
pub fn render(text: &str, peers: &Map, legacy: &[String]) -> Result<String> {
    ensure!(!text.contains('\0') && !text.is_empty(), "unsupported hosts encoding");
    let mut body = String::new();
    let mut retained = std::collections::HashSet::new();
    let (prefix, text) = text.split_at(if text.starts_with('\u{feff}') { 3 } else { 0 });
    let mut seen = std::collections::HashSet::new();
    for raw in text.split_inclusive('\n') {
        let line = raw.trim_end_matches(['\n', '\r']);
        let fields: Vec<_> = line.split('#').next().unwrap_or_default().split_whitespace().collect();
        if let Some(key) = fields.iter().skip(1).find_map(|x| {
            x.to_ascii_lowercase()
                .strip_suffix("-tb")
                .filter(|k| peers.contains_key(*k))
                .map(str::to_owned)
        }) {
            let managed = managed_peer(line) == Some(&key);
            ensure!(
                seen.insert(key.clone()) && (managed || legacy.iter().any(|l| l == line)),
                "foreign or duplicate alias, preserving file"
            );
            if managed && peers[&key].is_some_and(|ip| ip.to_string() == fields[0]) {
                retained.insert(key);
                body.push_str(raw);
            }
        } else if managed_peer(line).is_none() {
            body.push_str(raw);
        }
        // Otherwise it is our entry for a peer that was removed or renamed, so it is withdrawn.
    }
    let mut used = std::collections::HashSet::new();
    for (name, ip) in peers {
        ensure!(!name.is_empty() && name.len() <= 60, "invalid name length");
        ensure!(
            name.bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-'),
            "invalid name"
        );
        if let Some(ip) = ip {
            ensure!(used.insert(ip), "ambiguous address");
            if retained.contains(name) {
                continue;
            }
            if !body.is_empty() && !body.ends_with('\n') {
                body.push_str("\r\n");
            }
            write!(body, "{ip}\t{name}-tb\t{MARK}\r\n")?;
        }
    }
    if body.is_empty() {
        body.push_str("#\r\n");
    }
    Ok(format!("{prefix}{body}"))
}

/// What a helper program printed, and how it ended.
#[derive(Debug)]
pub struct Finished {
    pub pid: u32,
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

/// Runs a helper program and stops it when it takes longer than `limit`.
///
/// A grandchild can keep the output open after the program is gone, so the output is awaited with the same limit.
///
/// # Errors
/// When the program cannot start or does not finish in time.
pub fn run_within(command: &mut Command, limit: Duration) -> Result<Finished> {
    let start = Instant::now();
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let stdout = read_in_background(child.stdout.take().context("stdout")?);
    let stderr = read_in_background(child.stderr.take().context("stderr")?);
    let result = (|| {
        let left = || limit.saturating_sub(start.elapsed());
        let status = loop {
            if let Some(status) = child.try_wait()? {
                break status;
            }
            ensure!(!left().is_zero(), "no answer within {limit:?}");
            thread::sleep(Duration::from_millis(20));
        };
        let late = "output still open after the program ended";
        Ok(Finished {
            pid: child.id(),
            status,
            stdout: stdout.recv_timeout(left()).context(late)??,
            stderr: stderr.recv_timeout(left()).context(late)??,
        })
    })();
    if result.is_err() {
        let _ = child.kill();
        let _ = child.wait();
    }
    result
}

fn read_in_background(mut pipe: impl Read + Send + 'static) -> mpsc::Receiver<std::io::Result<Vec<u8>>> {
    let (send, receive) = mpsc::channel();
    thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = send.send(pipe.read_to_end(&mut bytes).map(|_| bytes));
    });
    receive
}

/// Whether the log of our own `ssh` child shows the enrolled key and then a completed key exchange.
///
/// Windows OpenSSH logs the public key before it verifies the exchange. Require both
/// client records from this child. Unknown diagnostics are a failure, never permission.
#[must_use]
pub fn confirmed(log: &str, pid: u32, pin: &str) -> bool {
    let mut lines = log.lines();
    let mut matches = |site: &str, event: &str| {
        let Some(line) = lines.next().and_then(|s| s.strip_prefix("debug1: ")) else {
            return false;
        };
        let Some((_, tail)) = line.rsplit_once(site) else {
            return false;
        };
        let Some(number) = tail.strip_suffix(&format!(" (pid={pid}): {event}")) else {
            return false;
        };
        number.parse::<u32>().is_ok()
    };
    matches(
        r"\sshconnect.c:verify_host_key():",
        &format!("Server host key: ssh-ed25519 {pin}"),
    ) && matches(r"\kex.c:kex_input_newkeys():", "SSH2_MSG_NEWKEYS received")
        && lines.next().is_none()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Protects the hosts names from a path through another host. Detects a name check without `--no-routed`: a
    /// routed answer can arrive before the cable's and hide it, so a cabled peer loses its name. Positive control:
    /// the check still asks about USB4 only. Needs nothing. Breadcrumb: `resolve`.
    #[test]
    fn name_checks_ask_about_this_hosts_cable_only() {
        assert!(RESOLVE_OPTIONS.contains(&"--no-routed"), "{RESOLVE_OPTIONS:?}");
        assert!(RESOLVE_OPTIONS.windows(2).any(|w| w == ["--path", "usb4"]));
    }

    /// Protect `resolve()` from a public key without completed exchange. Needs local OpenSSH log samples.
    #[test]
    fn reject_unconfirmed_host_keys() {
        let key = "debug1: C:\\src\\sshconnect.c:verify_host_key():1549 (pid=43): Server host key: ssh-ed25519 SHA256:example";
        let end = "debug1: C:\\src\\kex.c:kex_input_newkeys():643 (pid=43): SSH2_MSG_NEWKEYS received";
        let proof = format!("{key}\r\n{end}\r\n");
        assert!(confirmed(&proof, 43, "SHA256:example"));
        assert!(!confirmed(key, 43, "SHA256:example"));
        assert!(!confirmed(&proof, 43, "SHA256:another"));
        assert!(!confirmed(&proof, 42, "SHA256:example"));
        assert!(!confirmed(&format!("{end}\n{key}"), 43, "SHA256:example"));
        assert!(!confirmed(&format!("{proof}extra"), 43, "SHA256:example"));
        assert!(!confirmed(&proof.replace("kex.c:", "other.c:"), 43, "SHA256:example"));
        assert!(!confirmed(&proof.replace("debug1:", "banner:"), 43, "SHA256:example"));
    }

    /// Protects the removal of the last peer. Detects an empty list that is refused, so that old names stay, and a
    /// damaged file that is taken for an empty list, so that good names go. Needs nothing. Breadcrumb: `enrolled`.
    #[test]
    fn an_empty_list_withdraws_every_name() {
        let config = |text: &str| enrolled(&serde_json::from_str(text).unwrap());
        assert_eq!(config(r#"{"pins":{}}"#).unwrap(), []);
        let ours = format!("# keep\n10.2.3.4\tlab-a-tb\t{MARK}\n");
        assert_eq!(render(&ours, &Map::new(), &[]).unwrap(), "# keep\n");
        assert_eq!(config(r#"{"pins":{"lab-a":"key"}}"#).unwrap().len(), 1);
        for damaged in [
            "{}",
            r#"{"pins":[]}"#,
            r#"{"pins":{"lab-a":1}}"#,
            r#"{"pins":{"Lab A":"key"}}"#,
        ] {
            assert!(config(damaged).is_err(), "{damaged}");
        }
    }

    /// Protects the one-minute limit of the scheduled task. Detects a helper that never answers, or whose output a
    /// grandchild keeps open. Needs the system shell. Breadcrumb: `run_within`.
    #[test]
    fn a_stuck_helper_is_stopped() {
        let limit = Duration::from_millis(700);
        let shell = |line: &str| {
            let mut command = Command::new(if cfg!(windows) { "cmd" } else { "sh" });
            command.args([if cfg!(windows) { "/c" } else { "-c" }, line]);
            command
        };
        let (stuck, held) = if cfg!(windows) {
            ("ping -n 6 127.0.0.1", "start /b ping -n 6 127.0.0.1")
        } else {
            ("sleep 5", "sleep 5 & exit 0")
        };
        for line in [stuck, held] {
            let start = Instant::now();
            assert!(run_within(&mut shell(line), limit).is_err(), "{line}");
            assert!(start.elapsed() < Duration::from_secs(4), "{line}");
        }
        let done = run_within(&mut shell("echo ready"), Duration::from_secs(20)).unwrap();
        assert!(done.status.success() && done.stdout.starts_with(b"ready"));
    }
}
