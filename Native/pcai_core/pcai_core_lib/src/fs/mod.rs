//! Filesystem operations with FFI exports.
//!
//! Consolidated from the legacy pcai_fs crate into pcai_core_lib.

use crate::error::PcaiStatus;
use crate::string::PcaiStringBuffer;
use rayon::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::ffi::CStr;
use std::fs;
use std::os::raw::c_char;
use std::path::Path;
use std::time::Instant;
use walkdir::WalkDir;

pub mod ops;

/// Keep the walkdir 2 descriptor budget per traversal, including parallel disk scans.
pub(crate) fn bounded_walk(root: impl AsRef<Path>) -> WalkDir {
    WalkDir::new(root).follow_links(false).max_open(10)
}

#[cfg(test)]
mod replace_walk_errors_tests;

#[derive(Debug, Serialize, Deserialize)]
struct ReplaceResult {
    status: String,
    files_scanned: usize,
    files_changed: usize,
    matches_replaced: usize,
    elapsed_ms: u64,
    /// Entries the directory walk could not read. Absent when zero, so a clean walk keeps its original shape.
    #[serde(default, skip_serializing_if = "is_zero")]
    walk_errors: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl ReplaceResult {
    fn success(files_scanned: usize, files_changed: usize, matches_replaced: usize, elapsed_ms: u64) -> Self {
        Self {
            status: "success".to_string(),
            files_scanned,
            files_changed,
            matches_replaced,
            elapsed_ms,
            walk_errors: 0,
            error: None,
        }
    }

    /// The reachable files were processed, but the walk could not read `walk_errors` entries, so files may exist
    /// that were never looked at. `first_error` names the first one.
    fn partial(
        files_scanned: usize,
        files_changed: usize,
        matches_replaced: usize,
        elapsed_ms: u64,
        walk_errors: usize,
        first_error: String,
    ) -> Self {
        Self {
            status: "partial".to_string(),
            files_scanned,
            files_changed,
            matches_replaced,
            elapsed_ms,
            walk_errors,
            error: Some(format!(
                "{walk_errors} entries could not be read and were skipped; first: {first_error}"
            )),
        }
    }

    fn error(msg: String) -> Self {
        Self {
            status: "error".to_string(),
            files_scanned: 0,
            files_changed: 0,
            matches_replaced: 0,
            elapsed_ms: 0,
            walk_errors: 0,
            error: Some(msg),
        }
    }
}

unsafe fn c_str_to_str<'a>(ptr: *const c_char) -> Result<&'a str, PcaiStatus> {
    if ptr.is_null() {
        return Err(PcaiStatus::NullPointer);
    }
    // SAFETY: Caller guarantees `ptr` is a valid, NUL-terminated C string living at least `'a`.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .ok()
        .ok_or(PcaiStatus::InvalidUtf8)
}

fn create_backup(path: &Path) -> std::io::Result<()> {
    let backup_path = path.with_extension(format!(
        "{}.bak",
        path.extension().and_then(|s| s.to_str()).unwrap_or("")
    ));
    fs::copy(path, backup_path)?;
    Ok(())
}

fn replace_in_file_impl(
    file_path: &Path,
    pattern: &str,
    replacement: &str,
    is_regex: bool,
    backup: bool,
) -> Result<usize, String> {
    let content = fs::read_to_string(file_path).map_err(|e| format!("Failed to read file: {}", e))?;

    let (new_content, count) = if is_regex {
        let re = Regex::new(pattern).map_err(|e| format!("Invalid regex pattern: {}", e))?;
        let new = re.replace_all(&content, replacement).to_string();
        let matches = re.find_iter(&content).count();
        (new, matches)
    } else {
        let matches = content.matches(pattern).count();
        let new = content.replace(pattern, replacement);
        (new, matches)
    };

    if count > 0 {
        if backup {
            create_backup(file_path).map_err(|e| format!("Failed to create backup: {}", e))?;
        }

        fs::write(file_path, new_content).map_err(|e| format!("Failed to write file: {}", e))?;
    }

    Ok(count)
}

fn matches_pattern(file_name: &str, pattern: &str) -> bool {
    if pattern == "*" || pattern == "*.*" {
        return true;
    }

    if pattern == file_name {
        return true;
    }

    if pattern.contains('*') {
        let parts: Vec<&str> = pattern.split('*').collect();
        if parts.len() == 2 {
            let prefix = parts[0];
            let suffix = parts[1];
            return file_name.starts_with(prefix) && file_name.ends_with(suffix);
        }
    }

    false
}

#[no_mangle]
pub extern "C" fn pcai_fs_version() -> u32 {
    1
}

#[no_mangle]
/// Delete a file or directory.
///
/// # Safety
///
/// The `path` must be a valid, null-terminated C string.
pub unsafe extern "C" fn pcai_delete_fs_item(path: *const c_char, recursive: bool) -> PcaiStatus {
    // SAFETY: FFI caller guarantees `path` is null or a valid, NUL-terminated C string for this call.
    let path_str = match unsafe { c_str_to_str(path) } {
        Ok(s) => s,
        Err(e) => return e,
    };
    ops::delete_item(path_str, recursive)
}

#[no_mangle]
/// Replace text in a single file.
///
/// # Safety
///
/// `file_path`, `pattern`, and `replacement` must be valid, null-terminated C strings.
pub unsafe extern "C" fn pcai_replace_in_file(
    file_path: *const c_char,
    pattern: *const c_char,
    replacement: *const c_char,
    is_regex: bool,
    backup: bool,
) -> PcaiStatus {
    // SAFETY: FFI caller guarantees `file_path` is null or a valid, NUL-terminated C string for this call.
    let file_path_str = match unsafe { c_str_to_str(file_path) } {
        Ok(s) => s,
        Err(e) => return e,
    };
    // SAFETY: FFI caller guarantees `pattern` is null or a valid, NUL-terminated C string for this call.
    let pattern_str = match unsafe { c_str_to_str(pattern) } {
        Ok(s) => s,
        Err(e) => return e,
    };
    // SAFETY: FFI caller guarantees `replacement` is null or a valid, NUL-terminated C string for this call.
    let replacement_str = match unsafe { c_str_to_str(replacement) } {
        Ok(s) => s,
        Err(e) => return e,
    };

    let path = Path::new(file_path_str);
    if !path.exists() {
        return PcaiStatus::PathNotFound;
    }

    match replace_in_file_impl(path, pattern_str, replacement_str, is_regex, backup) {
        Ok(_) => PcaiStatus::Success,
        Err(_) => PcaiStatus::IoError,
    }
}

#[no_mangle]
/// Replace text in multiple files matching a pattern.
///
/// Returns a JSON result whose `status` is one of:
///
/// - `success`: the whole tree was walked.
/// - `partial`: files below the root were rewritten, but `walk_errors` entries (for example a directory the
///   account cannot list) could not be read, so matching files may exist that were never looked at. `error` names
///   the first one.
/// - `error`: nothing was rewritten, for example because `root_path` does not exist or cannot be listed.
///
/// # Safety
///
/// `root_path`, `file_pattern`, `content_pattern`, and `replacement` must be valid, null-terminated C strings.
pub unsafe extern "C" fn pcai_replace_in_files(
    root_path: *const c_char,
    file_pattern: *const c_char,
    content_pattern: *const c_char,
    replacement: *const c_char,
    is_regex: bool,
    backup: bool,
) -> PcaiStringBuffer {
    let start = Instant::now();

    // SAFETY: FFI caller guarantees `root_path` is null or a valid, NUL-terminated C string for this call.
    let root_str = match unsafe { c_str_to_str(root_path) } {
        Ok(s) => s,
        Err(_) => {
            let result = ReplaceResult::error("Invalid root path pointer".to_string());
            let json = serde_json::to_string(&result).unwrap_or_default();
            return PcaiStringBuffer::from_string(&json);
        }
    };
    // SAFETY: FFI caller guarantees `file_pattern` is null or a valid, NUL-terminated C string for this call.
    let file_pat = match unsafe { c_str_to_str(file_pattern) } {
        Ok(s) => s,
        Err(_) => {
            let result = ReplaceResult::error("Invalid file pattern pointer".to_string());
            let json = serde_json::to_string(&result).unwrap_or_default();
            return PcaiStringBuffer::from_string(&json);
        }
    };
    // SAFETY: FFI caller guarantees `content_pattern` is null or a valid, NUL-terminated C string for this call.
    let content_pat = match unsafe { c_str_to_str(content_pattern) } {
        Ok(s) => s,
        Err(_) => {
            let result = ReplaceResult::error("Invalid content pattern pointer".to_string());
            let json = serde_json::to_string(&result).unwrap_or_default();
            return PcaiStringBuffer::from_string(&json);
        }
    };
    // SAFETY: FFI caller guarantees `replacement` is null or a valid, NUL-terminated C string for this call.
    let repl = match unsafe { c_str_to_str(replacement) } {
        Ok(s) => s,
        Err(_) => {
            let result = ReplaceResult::error("Invalid replacement pointer".to_string());
            let json = serde_json::to_string(&result).unwrap_or_default();
            return PcaiStringBuffer::from_string(&json);
        }
    };

    // The walk finishes before any file is rewritten, so a root that cannot be walked changes nothing. Errors below
    // the root are counted and reported rather than dropped: the caller must be able to tell "nothing matched"
    // from "part of the tree was never looked at".
    let mut files = Vec::new();
    let mut walk_errors = 0usize;
    let mut first_walk_error: Option<String> = None;
    for entry in bounded_walk(root_str) {
        match entry {
            Ok(entry) => {
                if entry.file_type().is_file() {
                    if let Some(name) = entry.file_name().to_str() {
                        if matches_pattern(name, file_pat) {
                            files.push(entry.path().to_path_buf());
                        }
                    }
                }
            }
            Err(err) if err.depth() == 0 => {
                let result = ReplaceResult::error(format!("Cannot walk root path '{root_str}': {err}"));
                let json = serde_json::to_string(&result).unwrap_or_default();
                return PcaiStringBuffer::from_string(&json);
            }
            Err(err) => {
                walk_errors += 1;
                first_walk_error.get_or_insert_with(|| err.to_string());
            }
        }
    }

    let files_scanned = files.len();
    let results: Vec<(bool, usize)> = files
        .par_iter()
        .map(
            |path| match replace_in_file_impl(path, content_pat, repl, is_regex, backup) {
                Ok(count) => (count > 0, count),
                Err(_) => (false, 0),
            },
        )
        .collect();

    let files_changed = results.iter().filter(|(changed, _)| *changed).count();
    let matches_replaced = results.iter().map(|(_, count)| count).sum();
    let elapsed_ms = start.elapsed().as_millis() as u64;

    let result = match first_walk_error {
        None => ReplaceResult::success(files_scanned, files_changed, matches_replaced, elapsed_ms),
        Some(first) => ReplaceResult::partial(
            files_scanned,
            files_changed,
            matches_replaced,
            elapsed_ms,
            walk_errors,
            first,
        ),
    };

    let json = serde_json::to_string(&result)
        .unwrap_or_else(|_| r#"{"status":"error","error":"JSON serialization failed"}"#.to_string());

    PcaiStringBuffer::from_string(&json)
}

#[cfg(test)]
pub(crate) mod walk_fixtures;

#[cfg(test)]
mod tests {
    //! Why these tests exist: `pcai_replace_in_files` rewrites every file its `walkdir` walk yields. Since #621 it
    //! reports walk errors (`status: "error"` for an unreadable root, `status: "partial"` with `walk_errors` below
    //! the root), and these tests pin the link and unreadable-entry rules the rewrite relies on, so a `walkdir`
    //! upgrade that changed them fails here instead of rewriting files the caller never meant to touch. Each test
    //! names the harm a change would cause.
    use super::walk_fixtures::{dir_symlink, file_symlink, make_unreadable, ready};
    use super::*;
    use crate::string::pcai_free_string_buffer;
    use std::ffi::CString;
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
    fn replace_in_tree(root: &Path, file_pattern: &str) -> serde_json::Value {
        let root = CString::new(root.to_str().expect("UTF-8 path")).expect("no NUL");
        let file_pattern = CString::new(file_pattern).expect("no NUL");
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

    fn scanned(result: &serde_json::Value) -> u64 {
        result["files_scanned"].as_u64().expect("files_scanned is a number")
    }

    /// Harm if this changes: files are skipped, or files outside the pattern are rewritten.
    #[test]
    fn rewrites_matching_files_at_every_depth_and_nothing_else() {
        let tmp = TempDir::new().expect("temp dir");
        let root = tmp.path();
        write(&root.join("a.txt"), NEEDLE);
        write(&root.join("sub/b.txt"), NEEDLE);
        write(&root.join("sub/deep/c.txt"), NEEDLE);
        write(&root.join("sub/keep.log"), NEEDLE);

        let result = replace_in_tree(root, "*.txt");

        assert_eq!(result["status"], "success");
        assert_eq!(scanned(&result), 3);
        assert_eq!(result["files_changed"], 3);
        assert_eq!(result["matches_replaced"], 3);
        assert_eq!(read(&root.join("sub/deep/c.txt")), REPLACED);
        assert_eq!(
            read(&root.join("sub/keep.log")),
            NEEDLE,
            "a non-matching name is not rewritten"
        );
    }

    /// The rewrite totals are sums, so the order the walk yields entries in must not matter. Harm if it did:
    /// counts that change from run to run. Files are created in a deliberately scrambled order across several
    /// directories, and the totals are checked twice.
    #[test]
    fn totals_do_not_depend_on_walk_order() {
        let tmp = TempDir::new().expect("temp dir");
        let root = tmp.path();
        for dir in ["z", "m", "a", "a/nested", "z/nested"] {
            for file in ["2.txt", "1.txt", "10.txt"] {
                write(&root.join(dir).join(file), NEEDLE);
            }
        }

        let first = replace_in_tree(root, "*.txt");
        assert_eq!(scanned(&first), 15);
        assert_eq!(first["matches_replaced"], 15);

        // Put the needle back in every file and run again: the same files, so the same totals.
        for dir in ["z", "m", "a", "a/nested", "z/nested"] {
            for file in ["2.txt", "1.txt", "10.txt"] {
                write(&root.join(dir).join(file), NEEDLE);
            }
        }
        let second = replace_in_tree(root, "*.txt");
        assert_eq!(scanned(&second), 15);
        assert_eq!(second["matches_replaced"], 15);
    }

    /// Harm if this changes: a link inside the tree makes the rewrite modify a file outside the tree.
    #[test]
    fn a_file_symlink_is_neither_followed_nor_counted() {
        let tmp = TempDir::new().expect("temp dir");
        let outside = tmp.path().join("outside.txt");
        write(&outside, NEEDLE);
        let root = tmp.path().join("root");
        write(&root.join("real.txt"), NEEDLE);
        if ready(file_symlink(&outside, &root.join("link.txt")), "a_file_symlink").is_none() {
            return;
        }

        let result = replace_in_tree(&root, "*.txt");

        assert_eq!(scanned(&result), 1, "only the real file is scanned");
        assert_eq!(read(&outside), NEEDLE, "the link target outside the tree is untouched");
        assert_eq!(read(&root.join("real.txt")), REPLACED);
    }

    /// Harm if this changes: a link to another directory pulls that whole directory into the rewrite.
    #[test]
    fn a_directory_symlink_is_not_descended() {
        let tmp = TempDir::new().expect("temp dir");
        let outside = tmp.path().join("outside");
        write(&outside.join("target.txt"), NEEDLE);
        let root = tmp.path().join("root");
        write(&root.join("real.txt"), NEEDLE);
        if ready(dir_symlink(&outside, &root.join("link")), "a_directory_symlink").is_none() {
            return;
        }

        let result = replace_in_tree(&root, "*.txt");

        assert_eq!(scanned(&result), 1);
        assert_eq!(read(&outside.join("target.txt")), NEEDLE);
    }

    /// Harm if this changes: a link back to an ancestor loops, or rewrites the same files again.
    #[test]
    fn a_symlink_loop_terminates_and_counts_each_file_once() {
        let tmp = TempDir::new().expect("temp dir");
        let root = tmp.path().join("root");
        write(&root.join("sub/real.txt"), NEEDLE);
        if ready(dir_symlink(&root, &root.join("sub/back")), "a_symlink_loop").is_none() {
            return;
        }

        let result = replace_in_tree(&root, "*.txt");

        assert_eq!(scanned(&result), 1);
        assert_eq!(result["matches_replaced"], 1);
    }

    /// A junction is the Windows link that needs no privilege and that `std` reports as a symlink. Harm if the
    /// walk descended it: the same outside rewrite as a directory symlink, on the hosts that create junctions.
    #[cfg(windows)]
    #[test]
    fn a_junction_is_not_descended() {
        use super::walk_fixtures::junction;
        let tmp = TempDir::new().expect("temp dir");
        let outside = tmp.path().join("outside");
        write(&outside.join("target.txt"), NEEDLE);
        let root = tmp.path().join("root");
        write(&root.join("real.txt"), NEEDLE);
        if ready(junction(&outside, &root.join("junction")), "a_junction").is_none() {
            return;
        }

        let result = replace_in_tree(&root, "*.txt");

        assert_eq!(scanned(&result), 1);
        assert_eq!(read(&outside.join("target.txt")), NEEDLE);
    }

    /// The root itself may be a link (a checkout reached through a link is common). Pin what happens so a
    /// release that stops following a root link cannot turn every such rewrite into a silent no-op.
    #[test]
    fn a_root_that_is_a_directory_symlink_is_walked() {
        let tmp = TempDir::new().expect("temp dir");
        let real = tmp.path().join("real");
        write(&real.join("a.txt"), NEEDLE);
        write(&real.join("sub/b.txt"), NEEDLE);
        let link = tmp.path().join("link");
        if ready(dir_symlink(&real, &link), "a_root_that_is_a_directory_symlink").is_none() {
            return;
        }

        let result = replace_in_tree(&link, "*.txt");

        assert_eq!(scanned(&result), 2, "the files behind a root link are found");
        assert_eq!(read(&real.join("sub/b.txt")), REPLACED);
    }

    /// Harm if this changes: one unreadable directory aborts the walk (nothing rewritten) or makes the walk
    /// touch what it could not list. Since #621 the walk reports the error (`status: "partial"` with `walk_errors`),
    /// while the readable siblings must still be rewritten and the unreadable directory's files must be left alone.
    #[test]
    fn an_unreadable_directory_does_not_stop_its_readable_siblings() {
        let tmp = TempDir::new().expect("temp dir");
        let root = tmp.path().join("root");
        write(&root.join("open/a.txt"), NEEDLE);
        write(&root.join("a_first.txt"), NEEDLE);
        write(&root.join("z_last.txt"), NEEDLE);
        write(&root.join("locked/hidden.txt"), NEEDLE);
        let Some(locked_guard) = ready(make_unreadable(&root.join("locked")), "an_unreadable_directory") else {
            return;
        };

        let result = replace_in_tree(&root, "*.txt");

        assert_eq!(scanned(&result), 3, "the three readable files are scanned");
        assert_eq!(read(&root.join("open/a.txt")), REPLACED);
        assert_eq!(read(&root.join("a_first.txt")), REPLACED);
        assert_eq!(read(&root.join("z_last.txt")), REPLACED);
        drop(locked_guard);
        assert_eq!(
            read(&root.join("locked/hidden.txt")),
            NEEDLE,
            "a file inside the unreadable directory is not rewritten"
        );
    }

    /// Harm if this changes: files under a path longer than the classic Windows limit (260 characters) drop out
    /// of the walk, so the rewrite silently skips them. The root is canonicalised, which gives the `\\?\` form
    /// on Windows, the form the library's own path handling produces.
    #[test]
    fn files_below_a_path_longer_than_max_path_are_found() {
        let tmp = TempDir::new().expect("temp dir");
        let root = tmp.path().canonicalize().expect("canonical root");
        let mut deep = root.clone();
        for _ in 0..8 {
            deep.push("d".repeat(40));
        }
        assert!(deep.as_os_str().len() > 300, "the fixture must exceed MAX_PATH");
        write(&deep.join("far.txt"), NEEDLE);
        write(&root.join("near.txt"), NEEDLE);

        let result = replace_in_tree(&root, "*.txt");

        assert_eq!(scanned(&result), 2);
        assert_eq!(read(&deep.join("far.txt")), REPLACED);
    }
}
