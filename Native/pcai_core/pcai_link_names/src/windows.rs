//! The Windows part: ask the resolver, check the key exchange, and replace the hosts file.

use crate::{address, confirmed, render, run_within, valid_name, Map};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    fs::{self, OpenOptions},
    hash::{BuildHasher, RandomState},
    io::{self, Write},
    net::Ipv4Addr,
    os::windows::{ffi::OsStrExt, fs::OpenOptionsExt, process::CommandExt},
    path::Path,
    process::Command,
    thread,
    time::Duration,
};
use windows_sys::Win32::Storage::FileSystem::ReplaceFileW;

const FILE: &str = r"C:\Windows\System32\drivers\etc\hosts";
const ROOT: &str = r"C:\ProgramData\pcai-usb4\bin";
const NO_WINDOW: u32 = 0x0800_0000;
/// The resolver is told to give up after 6.5 seconds. It sometimes did not, and the scheduled task was then stopped.
const RESOLVER_LIMIT: Duration = Duration::from_secs(12);
const SSH_LIMIT: Duration = Duration::from_secs(5);

/// Checks every peer and updates the hosts file when `apply` is set. Returns a JSON summary.
///
/// # Errors
/// When a peer could not be checked or the file could not be replaced. Names that failed are withdrawn first.
pub fn reconcile(apply: bool) -> Result<Value> {
    let base = Path::new(ROOT);
    let config: Value = serde_json::from_slice(&fs::read(base.join("link-names.json"))?)?;
    let pins = config["pins"].as_object().context("pins")?;
    ensure!(!pins.is_empty() && pins.len() <= 8, "invalid peer count");
    let mut wanted = Vec::new();
    for (name, pin) in pins {
        ensure!(valid_name(name), "invalid peer");
        wanted.push((name, pin.as_str().context("pin")?));
    }
    // All peers at once, so an absent one does not delay the others.
    let answers = thread::scope(|scope| {
        let start = |(name, pin): &(&String, &str)| {
            let (name, pin) = ((*name).clone(), (*pin).to_owned());
            scope.spawn(move || resolve(base, &name, &pin))
        };
        let running: Vec<_> = wanted.iter().map(start).collect();
        let join = |thread: thread::ScopedJoinHandle<'_, Result<Option<Ipv4Addr>>>| {
            thread.join().unwrap_or_else(|_| Err(anyhow::anyhow!("check panicked")))
        };
        running.into_iter().map(join).collect::<Vec<_>>()
    });
    let mut failed = false;
    let mut peers = Map::new();
    for ((name, _), answer) in wanted.iter().zip(answers) {
        let observed = answer.unwrap_or_else(|err| {
            eprintln!("resolver fault for {name}: {err}");
            failed = true;
            None
        });
        peers.insert((*name).clone(), observed);
    }
    let legacy: Vec<String> = serde_json::from_value(config["legacy"].clone())?;
    let changed = update(Path::new(FILE), &peers, &legacy, apply)?;
    ensure!(!failed, "cannot verify all peers, review resolver errors");
    Ok(json!({"schema":"pcai.link-names/1","peers":peers,"changed":changed,"applied":changed && apply}))
}

fn verify_exchange(base: &Path, name: &str, pin: &str, ip: Ipv4Addr) -> Result<()> {
    let mut command = Command::new(r"C:\Windows\System32\OpenSSH\ssh.exe");
    command
        .args([
            "-q",
            "-4",
            "-n",
            "-T",
            "-N",
            "-F",
            "none",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            &format!("UserKnownHostsFile={}", base.join("link-pins").display()),
            "-o",
            "GlobalKnownHostsFile=none",
            "-o",
            "UpdateHostKeys=no",
            "-o",
            "ConnectTimeout=3",
            "-o",
            &format!("HostKeyAlias={name}"),
            "-o",
            "HostKeyAlgorithms=ssh-ed25519",
            "-o",
            "LogVerbose=*:kex_input_newkeys*:*,*:verify_host_key*:*",
            "-o",
            "PreferredAuthentications=none",
            "-o",
            "IdentityAgent=none",
            "-o",
            "IdentityFile=none",
            "-o",
            "PubkeyAuthentication=no",
            "-o",
            "PasswordAuthentication=no",
            "-o",
            "KbdInteractiveAuthentication=no",
            "-l",
            "pcai-link-check",
            &ip.to_string(),
        ])
        .current_dir(base)
        .creation_flags(NO_WINDOW);
    let out = run_within(&mut command, SSH_LIMIT)?;
    // Authentication is disabled. Exit 255 alone is also returned for an untrusted host.
    ensure!(
        out.status.code() == Some(255) && confirmed(std::str::from_utf8(&out.stderr)?, out.pid, pin),
        "unconfirmed SSH key exchange"
    );
    Ok(())
}

fn resolve(base: &Path, name: &str, pin: &str) -> Result<Option<Ipv4Addr>> {
    let mut command = Command::new(base.join("pcai-tb.exe"));
    command
        .args([
            "connect",
            name,
            "--path",
            "usb4",
            "--no-hint",
            "--resolve-only",
            "--deadline-ms",
            "6500",
            "--registry",
        ])
        .arg(base.join("link-peers.json"))
        .arg("--known-hosts")
        .arg(base.join("link-pins"))
        .current_dir(base)
        .creation_flags(NO_WINDOW);
    let out = run_within(&mut command, RESOLVER_LIMIT)?;
    let result: Value = serde_json::from_slice(&out.stdout)?;
    ensure!(
        result["port"] == 22
            && result["host"] == name
            && result["hostKeyAlias"] == name
            && result["schema"] == "pcai.ssh-resolve/v1"
            && result["paths"] == json!(["usb4"]),
        "unexpected resolver response for {name}"
    );
    if !out.status.success() {
        ensure!(
            out.status.code() == Some(1)
                && result.get("selected") == Some(&Value::Null)
                && result["error"].as_str().is_some_and(
                    |msg| msg.starts_with("no candidate verified within ") || msg == "every candidate failed"
                ),
            "resolver failed for {name}"
        );
        return Ok(None);
    }
    ensure!(result["fingerprint"] == pin, "unexpected SSH fingerprint");
    let selected = address(name, &result)?;
    if let Some(ip) = selected {
        verify_exchange(base, name, pin, ip)?;
    }
    Ok(selected)
}

fn wide(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain([0]).collect()
}

fn publish(dst: &Path, before: &str, after: &str) -> Result<Option<String>> {
    let id = RandomState::new().hash_one(std::process::id());
    let next = dst.with_file_name(format!("hosts.pcai-{id:x}.pending"));
    let backup = dst.with_file_name(format!("hosts.pcai-{id:x}.displaced"));
    ensure!(!backup.try_exists()?, "backup name conflict");
    let mut file = OpenOptions::new().write(true).create_new(true).open(&next)?;
    let wrote = file.write_all(after.as_bytes()).and_then(|()| file.sync_all());
    drop(file);
    let result = (|| -> Result<Option<String>> {
        wrote?;
        let (a, b, c) = (wide(dst), wide(&next), wide(&backup));
        ensure!(
            fs::read_to_string(dst)? == before && fs::read_to_string(&next)? == after,
            "concurrent change"
        );
        // SAFETY: both immutable, NUL-terminated UTF-16 arrays live through this call.
        // ReplaceFileW preserves the destination DACL. Never bypass an ACL merge failure.
        if unsafe {
            ReplaceFileW(
                a.as_ptr(),
                b.as_ptr(),
                c.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        } == 0
        {
            return Err(io::Error::last_os_error().into());
        }
        let prior = fs::read_to_string(&backup)?;
        ensure!(
            fs::read_to_string(dst)? == after,
            "readback changed, preserved {}",
            backup.display()
        );
        if prior != before {
            return Ok(Some(prior));
        }
        fs::remove_file(&backup)?;
        Ok(None)
    })();
    if result.is_err()
        && fs::read_to_string(&next).is_ok_and(|s| s == after)
        && fs::read_to_string(dst).is_ok_and(|s| s == before || !s.is_empty())
    {
        fs::remove_file(next)?;
    }
    result
}

fn update(dst: &Path, peers: &Map, legacy: &[String], apply: bool) -> Result<bool> {
    for n in 0..4 {
        let guard = match OpenOptions::new().read(true).share_mode(5).open(dst) {
            Err(e) if e.raw_os_error() == Some(32) && n < 3 => {
                std::thread::sleep(std::time::Duration::from_millis(200));
                continue;
            }
            other => other?,
        };
        let mut before = String::new();
        std::io::Read::read_to_string(&mut &guard, &mut before)?;
        let after = render(&before, peers, legacy)?;
        if !apply || after == before {
            return Ok(after != before);
        }
        match publish(dst, &before, &after) {
            Ok(None) => return Ok(true),
            Ok(Some(actual)) => {
                // Another atomic renamer won during the preimage check. Retain its
                // backup and put its version back before rendering the new input.
                ensure!(
                    publish(dst, &after, &actual)?.is_none(),
                    "multiple concurrent replacements"
                );
            }
            Err(e) if e.downcast_ref::<io::Error>().and_then(io::Error::raw_os_error) == Some(32) && n < 3 => {}
            Err(e) => return Err(e),
        }
        drop(guard);
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    anyhow::bail!("hosts is changing repeatedly")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exercise the actual Windows replacement API and a conflicting writer on a disposable file.
    #[test]
    fn guarded_replace() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "pcai-test-{:x}",
            RandomState::new().hash_one(std::process::id())
        ));
        fs::create_dir(&root)?;
        let dst = root.join("hosts");
        fs::write(&dst, "# keep\r\n")?;
        let mut m = Map::from([("lab-a".into(), Some("10.2.3.4".parse()?))]);
        assert!(update(&dst, &m, &[], false)?);
        assert!(publish(&dst, "wrong", "overwrite").is_err());
        assert_eq!(fs::read_dir(&root)?.count(), 1);
        assert_eq!(fs::read_to_string(&dst)?, "# keep\r\n");
        let busy = OpenOptions::new().write(true).open(&dst)?;
        assert!(update(&dst, &m, &[], true).is_err());
        drop(busy);
        assert!(update(&dst, &m, &[], true)?);
        assert!(!update(&dst, &m, &[], true)?);
        m.insert("lab-a".into(), None);
        assert!(update(&dst, &m, &[], true)?);
        assert_eq!(fs::read_to_string(&dst)?, "# keep\r\n");
        fs::remove_file(dst)?;
        fs::remove_dir(root)?;
        Ok(())
    }
}
