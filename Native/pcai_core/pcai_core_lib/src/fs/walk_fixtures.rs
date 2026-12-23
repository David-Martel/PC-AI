//! Test fixtures for the directory walks in `fs` and `performance::disk`.
//!
//! Why this exists: both walks use `walkdir` with `follow_links(false)` (`performance::disk` skips walk errors,
//! while `fs` fails on root walk errors and counts/reports subtree errors), so what they
//! count or rewrite depends on how the crate reports links and unreadable entries. These helpers build those
//! cases on Windows and Unix, so the same tests can run against any walkdir release and expose a difference.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
#[cfg(windows)]
use std::process::Command;

/// Outcome of trying to build a fixture that needs an OS privilege or a particular account.
#[derive(Debug)]
pub(crate) enum Fixture<T> {
    Ready(T),
    /// The host cannot build it (for example no symlink privilege). The reason is printed by the test.
    Unavailable(String),
}

/// Creates a directory symbolic link at `link` pointing at `target`.
pub(crate) fn dir_symlink(target: &Path, link: &Path) -> Fixture<()> {
    #[cfg(windows)]
    let made = std::os::windows::fs::symlink_dir(target, link);
    #[cfg(unix)]
    let made = std::os::unix::fs::symlink(target, link);
    classify(made, "directory symlink")
}

/// Creates a file symbolic link at `link` pointing at `target`.
pub(crate) fn file_symlink(target: &Path, link: &Path) -> Fixture<()> {
    #[cfg(windows)]
    let made = std::os::windows::fs::symlink_file(target, link);
    #[cfg(unix)]
    let made = std::os::unix::fs::symlink(target, link);
    classify(made, "file symlink")
}

/// Creates a directory junction (mount point) at `link` pointing at `target`. Windows only: junctions need no
/// privilege, and they are the link type that `std` and walkdir might classify differently from symlinks.
#[cfg(windows)]
pub(crate) fn junction(target: &Path, link: &Path) -> Fixture<()> {
    let status = Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(link)
        .arg(target)
        .output();
    match status {
        Ok(out) if out.status.success() => Fixture::Ready(()),
        Ok(out) => Fixture::Unavailable(format!(
            "mklink /J failed: {}",
            String::from_utf8_lossy(&out.stdout).trim()
        )),
        Err(e) => Fixture::Unavailable(format!("cmd.exe did not start: {e}")),
    }
}

fn classify(result: io::Result<()>, what: &str) -> Fixture<()> {
    match result {
        Ok(()) => Fixture::Ready(()),
        // Windows reports a missing SeCreateSymbolicLinkPrivilege as PermissionDenied (error 1314).
        Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
            Fixture::Unavailable(format!("cannot create a {what} on this host: {e}"))
        }
        Err(e) => panic!("creating a {what} failed for a reason other than missing privilege: {e}"),
    }
}

/// A directory whose contents cannot be listed until the guard is dropped.
#[derive(Debug)]
pub(crate) struct Unreadable {
    dir: PathBuf,
}

impl Drop for Unreadable {
    fn drop(&mut self) {
        restore(&self.dir);
    }
}

/// Makes `dir` unlistable for the current account. Returns `Unavailable` when the account can list it anyway
/// (for example root on Unix), because then the walk would see no error and the test would prove nothing.
pub(crate) fn make_unreadable(dir: &Path) -> Fixture<Unreadable> {
    deny(dir);
    let guard = Unreadable { dir: dir.to_path_buf() };
    match fs::read_dir(dir) {
        Err(_) => Fixture::Ready(guard),
        Ok(_) => Fixture::Unavailable("this account can still list the directory after the deny".to_string()),
    }
}

#[cfg(windows)]
fn deny(dir: &Path) {
    // Deny Everyone (S-1-1-0) the right to list the directory. A deny ACE beats the owner's allow ACEs.
    let _ = Command::new("icacls")
        .arg(dir)
        .args(["/deny", "*S-1-1-0:(RD)"])
        .output();
}

#[cfg(windows)]
fn restore(dir: &Path) {
    let _ = Command::new("icacls").arg(dir).args(["/remove:d", "*S-1-1-0"]).output();
}

#[cfg(unix)]
fn deny(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o000));
}

#[cfg(unix)]
fn restore(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o755));
}

/// Unwraps a ready fixture, or prints why the host cannot build it and returns `None` so the test can stop.
pub(crate) fn ready<T>(fixture: Fixture<T>, test: &str) -> Option<T> {
    match fixture {
        Fixture::Ready(v) => Some(v),
        Fixture::Unavailable(why) => {
            eprintln!("SKIPPED {test}: {why}");
            None
        }
    }
}
