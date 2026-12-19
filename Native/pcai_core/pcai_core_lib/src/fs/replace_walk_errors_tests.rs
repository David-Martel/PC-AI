//! Why these tests exist: `pcai_replace_in_files` used to drop every error from its directory walk, so a missing
//! root, or a directory it could not list, still came back as `"status":"success"` with a smaller (or zero) file
//! count. A caller could not tell "nothing matched" from "part of the tree was never looked at". These tests pin
//! that the walk's errors reach the result, and that a clean walk keeps the shape existing callers parse.

use super::*;
use crate::string::pcai_free_string_buffer;
use std::ffi::CString;
use std::path::PathBuf;
use tempfile::TempDir;

const NEEDLE: &str = "needle";
const REPLACED: &str = "replaced";

fn write(path: &Path, text: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent directory");
    }
    fs::write(path, text).expect("write fixture file");
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).expect("read fixture file")
}

/// Calls the real FFI entry point and returns its JSON result.
fn replace_in_tree(root: &Path) -> serde_json::Value {
    let root = CString::new(root.to_str().expect("UTF-8 path")).expect("no NUL");
    let file_pattern = CString::new("*.txt").expect("no NUL");
    let needle = CString::new(NEEDLE).expect("no NUL");
    let replacement = CString::new(REPLACED).expect("no NUL");
    // SAFETY: every pointer is a live, NUL-terminated CString that outlives the call.
    let mut buffer = unsafe {
        pcai_replace_in_files(
            root.as_ptr(),
            file_pattern.as_ptr(),
            needle.as_ptr(),
            replacement.as_ptr(),
            false,
            false,
        )
    };
    assert!(buffer.is_valid(), "the call must return a JSON buffer");
    // SAFETY: `is_valid` guarantees `data` is a non-null NUL-terminated string owned by `buffer`.
    let json = unsafe { CStr::from_ptr(buffer.data) }
        .to_str()
        .expect("UTF-8 JSON")
        .to_owned();
    pcai_free_string_buffer(&mut buffer);
    serde_json::from_str(&json).expect("the result is JSON")
}

/// A directory the current account cannot list until the guard is dropped.
struct Unreadable(PathBuf);

impl Drop for Unreadable {
    fn drop(&mut self) {
        #[cfg(windows)]
        let _ = std::process::Command::new("icacls")
            .arg(&self.0)
            .args(["/remove:d", "*S-1-1-0"])
            .output();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o755));
        }
    }
}

/// Makes `dir` unlistable, or returns `None` (and says why) when this account can list it anyway, for example
/// root on Unix. In that case the walk would see no error and the test would prove nothing.
fn make_unreadable(dir: &Path) -> Option<Unreadable> {
    #[cfg(windows)]
    let _ = std::process::Command::new("icacls")
        .arg(dir)
        .args(["/deny", "*S-1-1-0:(RD)"])
        .output();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o000));
    }
    let guard = Unreadable(dir.to_path_buf());
    if fs::read_dir(dir).is_err() {
        Some(guard)
    } else {
        eprintln!("SKIPPED: this account can still list {} after the deny", dir.display());
        None
    }
}

/// Before the fix a missing root returned success with `files_scanned` 0, which reads as "nothing matched".
#[test]
fn a_missing_root_is_an_error_and_rewrites_nothing() {
    let tmp = TempDir::new().expect("temp dir");
    let missing = tmp.path().join("missing");

    let result = replace_in_tree(&missing);

    assert_eq!(result["status"], "error");
    assert_eq!(result["files_scanned"], 0);
    let message = result["error"].as_str().expect("an error message");
    assert!(message.contains("missing"), "the message names the root: {message}");
}

/// Before the fix a directory the walk could not list vanished from the result: success, with a lower count.
/// The readable files are still rewritten (the walk is best effort), but the result must say it is partial.
#[test]
fn an_unreadable_subdirectory_makes_the_result_partial_and_names_it() {
    let tmp = TempDir::new().expect("temp dir");
    let root = tmp.path().join("root");
    write(&root.join("a.txt"), NEEDLE);
    write(&root.join("open/b.txt"), NEEDLE);
    write(&root.join("locked/hidden.txt"), NEEDLE);
    let Some(locked_guard) = make_unreadable(&root.join("locked")) else {
        return;
    };

    let result = replace_in_tree(&root);
    drop(locked_guard);

    assert_eq!(result["status"], "partial");
    assert_eq!(result["walk_errors"], 1);
    assert_eq!(result["files_scanned"], 2, "the two readable files");
    assert_eq!(result["files_changed"], 2);
    let message = result["error"].as_str().expect("an error message");
    assert!(message.contains("locked"), "the message names the directory: {message}");
    assert_eq!(read(&root.join("a.txt")), REPLACED);
    assert_eq!(read(&root.join("open/b.txt")), REPLACED);
    assert_eq!(
        read(&root.join("locked/hidden.txt")),
        NEEDLE,
        "unlistable files are not rewritten"
    );
}

/// Positive control: a walk with no errors keeps the exact shape callers parse today (no new keys).
#[test]
fn a_clean_walk_keeps_the_success_shape() {
    let tmp = TempDir::new().expect("temp dir");
    write(&tmp.path().join("a.txt"), NEEDLE);
    write(&tmp.path().join("sub/b.txt"), NEEDLE);

    let result = replace_in_tree(tmp.path());

    assert_eq!(result["status"], "success");
    assert_eq!(result["files_scanned"], 2);
    assert_eq!(result["files_changed"], 2);
    assert!(
        result.get("walk_errors").is_none(),
        "no walk_errors key on a clean walk: {result}"
    );
    assert!(result.get("error").is_none(), "no error key on a clean walk: {result}");
}
