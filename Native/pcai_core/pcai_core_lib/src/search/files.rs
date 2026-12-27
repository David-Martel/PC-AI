//! Fast file search with glob pattern matching.
//!
//! Uses `ignore` crate for parallel directory walking and `globset` for
//! efficient pattern matching.

use std::ffi::CStr;
use std::os::raw::c_char;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use globset::{Glob, GlobMatcher};
use ignore::{DirEntry, ParallelVisitor, ParallelVisitorBuilder, WalkState};
use serde::{Deserialize, Serialize};

use crate::search::walker::{build_walker, WalkerConfig};

use crate::path::parse_path_ffi;
use crate::string::{bytes_to_buffer, json_to_buffer, PcaiByteBuffer, PcaiStringBuffer};
use crate::PcaiStatus;

/// Statistics returned by file search operations.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FileSearchStats {
    /// Operation status
    pub status: PcaiStatus,
    /// Total files scanned
    pub files_scanned: u64,
    /// Number of files matched
    pub files_matched: u64,
    /// Total size of matched files in bytes
    pub total_size: u64,
    /// Elapsed time in milliseconds
    pub elapsed_ms: u64,
}

impl FileSearchStats {
    fn error(status: PcaiStatus) -> Self {
        Self {
            status,
            ..Default::default()
        }
    }
}

/// Statistics returned by directory manifest operations.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DirectoryManifestStats {
    pub status: PcaiStatus,
    pub entries_returned: u64,
    pub file_count: u64,
    pub directory_count: u64,
    pub total_size: u64,
    pub elapsed_ms: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FileSearchCompactHeader {
    pub status: PcaiStatus,
    pub reserved: u32,
    pub files_scanned: u64,
    pub files_matched: u64,
    pub total_size: u64,
    pub elapsed_ms: u64,
    pub entry_count: u64,
    pub string_bytes: u64,
    pub truncated: u8,
    pub _padding: [u8; 7],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FileSearchCompactEntry {
    pub path_offset: u32,
    pub path_length: u32,
    pub size: u64,
    pub modified: u64,
    pub readonly: u8,
    pub _padding: [u8; 7],
}

impl DirectoryManifestStats {
    fn error(status: PcaiStatus) -> Self {
        Self {
            status,
            ..Default::default()
        }
    }
}

/// Information about a found file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoundFile {
    /// Full path to the file
    pub path: String,
    /// File size in bytes
    pub size: u64,
    /// Last modified timestamp (Unix epoch seconds)
    pub modified: u64,
    /// Whether the file is read-only
    pub readonly: bool,
}

/// Information about a manifest entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectoryManifestEntry {
    pub path: String,
    pub relative_path: String,
    pub entry_type: String,
    pub extension: String,
    pub depth: u32,
    pub size: u64,
    pub modified: u64,
    pub readonly: bool,
}

/// Complete result of a file search operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileSearchResult {
    /// Operation status (as string for JSON)
    pub status: String,
    /// Pattern used for search
    pub pattern: String,
    /// Total files scanned
    pub files_scanned: u64,
    /// Number of files matched
    pub files_matched: u64,
    /// Total size of matched files
    pub total_size: u64,
    /// Elapsed time in milliseconds
    pub elapsed_ms: u64,
    /// Matched files (may be truncated by max_results)
    pub files: Vec<FoundFile>,
    /// Whether results were truncated
    pub truncated: bool,
}

/// Complete result of a directory manifest operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectoryManifestResult {
    pub status: String,
    pub root_path: String,
    pub max_depth: u32,
    pub entries_returned: u64,
    pub file_count: u64,
    pub directory_count: u64,
    pub total_size: u64,
    pub elapsed_ms: u64,
    pub entries: Vec<DirectoryManifestEntry>,
    pub truncated: bool,
}

fn append_compact_file_header(target: &mut Vec<u8>, header: &FileSearchCompactHeader) {
    // Explicit field encoding matches the 64-byte repr(C) wire layout without
    // casting struct references to raw byte slices.
    target.extend_from_slice(&(header.status as u32).to_ne_bytes());
    target.extend_from_slice(&header.reserved.to_ne_bytes());
    for value in [
        header.files_scanned,
        header.files_matched,
        header.total_size,
        header.elapsed_ms,
        header.entry_count,
        header.string_bytes,
    ] {
        target.extend_from_slice(&value.to_ne_bytes());
    }
    target.push(header.truncated);
    target.extend_from_slice(&header._padding);
}

fn append_compact_file_entry(target: &mut Vec<u8>, entry: &FileSearchCompactEntry) {
    // Explicit field encoding matches the 32-byte repr(C) wire layout without
    // casting struct slices to raw byte slices.
    target.extend_from_slice(&entry.path_offset.to_ne_bytes());
    target.extend_from_slice(&entry.path_length.to_ne_bytes());
    target.extend_from_slice(&entry.size.to_ne_bytes());
    target.extend_from_slice(&entry.modified.to_ne_bytes());
    target.push(entry.readonly);
    target.extend_from_slice(&entry._padding);
}

fn usize_to_u32(value: usize) -> Result<u32, PcaiStatus> {
    u32::try_from(value).ok().ok_or(PcaiStatus::OutOfMemory)
}

fn pack_file_search_result(result: &FileSearchResult) -> Result<PcaiByteBuffer, PcaiStatus> {
    let mut string_data = Vec::new();
    let mut entries = Vec::with_capacity(result.files.len());

    for file in &result.files {
        let path_bytes = file.path.as_bytes();
        let path_offset = usize_to_u32(string_data.len())?;
        string_data.extend_from_slice(path_bytes);
        let path_length = usize_to_u32(path_bytes.len())?;

        entries.push(FileSearchCompactEntry {
            path_offset,
            path_length,
            size: file.size,
            modified: file.modified,
            readonly: if file.readonly { 1 } else { 0 },
            _padding: [0; 7],
        });
    }

    let header = FileSearchCompactHeader {
        status: PcaiStatus::Success,
        reserved: 0,
        files_scanned: result.files_scanned,
        files_matched: result.files_matched,
        total_size: result.total_size,
        elapsed_ms: result.elapsed_ms,
        entry_count: entries.len() as u64,
        string_bytes: string_data.len() as u64,
        truncated: if result.truncated { 1 } else { 0 },
        _padding: [0; 7],
    };

    let mut packed = Vec::with_capacity(
        std::mem::size_of::<FileSearchCompactHeader>()
            + (entries.len() * std::mem::size_of::<FileSearchCompactEntry>())
            + string_data.len(),
    );
    append_compact_file_header(&mut packed, &header);
    for entry in &entries {
        append_compact_file_entry(&mut packed, entry);
    }
    packed.extend_from_slice(&string_data);
    Ok(bytes_to_buffer(packed))
}

/// Configuration for file search.
struct FileSearchConfig {
    root_path: PathBuf,
    pattern: String,
    matcher: GlobMatcher,
    max_results: u64,
}

struct DirectoryManifestConfig {
    root_path: PathBuf,
    max_depth: u32,
    max_results: u64,
}

impl DirectoryManifestConfig {
    fn from_ffi(root_path: *const c_char, max_depth: u32, max_results: u64) -> Result<Self, PcaiStatus> {
        let root = parse_path_ffi(root_path)?;
        if !root.exists() {
            return Err(PcaiStatus::PathNotFound);
        }

        Ok(Self {
            root_path: root,
            max_depth,
            max_results,
        })
    }
}

impl FileSearchConfig {
    fn from_ffi(root_path: *const c_char, pattern: *const c_char, max_results: u64) -> Result<Self, PcaiStatus> {
        // Parse root path with cross-platform normalization
        let root = parse_path_ffi(root_path)?;

        if !root.exists() {
            return Err(PcaiStatus::PathNotFound);
        }

        // Parse pattern (required)
        if pattern.is_null() {
            return Err(PcaiStatus::NullPointer);
        }

        // SAFETY: `pattern` was checked non-null above; FFI caller guarantees a valid NUL-terminated C string.
        let c_str = unsafe { CStr::from_ptr(pattern) };
        let pattern_str = c_str.to_str().ok().ok_or(PcaiStatus::InvalidUtf8)?;

        if pattern_str.is_empty() {
            return Err(PcaiStatus::InvalidArgument);
        }

        let glob = Glob::new(pattern_str).ok().ok_or(PcaiStatus::InvalidArgument)?;

        Ok(Self {
            root_path: root,
            pattern: pattern_str.to_string(),
            matcher: glob.compile_matcher(),
            max_results,
        })
    }
}

/// Atomically reserves a single result slot up to `max_results`.
///
/// Returns `true` when `max_results == 0` (unlimited) or when a slot was successfully
/// claimed, and `false` once `max_results` slots have already been reserved.
fn reserve_result_slot(reserved: &AtomicU64, max_results: u64) -> bool {
    if max_results == 0 {
        return true;
    }

    loop {
        let current = reserved.load(Ordering::Relaxed);
        if current >= max_results {
            return false;
        }

        if reserved
            .compare_exchange_weak(current, current + 1, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return true;
        }
    }
}

#[derive(Clone)]
struct FileSearchWorkerConfig {
    matcher: GlobMatcher,
    max_results: u64,
    collect_files: bool,
}

#[derive(Default)]
struct FileSearchShared {
    files_scanned: AtomicU64,
    files_matched: AtomicU64,
    total_size: AtomicU64,
    reserved_slots: AtomicU64,
    files: Mutex<Vec<FoundFile>>,
    truncated: AtomicBool,
}

struct FileSearchVisitorBuilder {
    shared: Arc<FileSearchShared>,
    config: FileSearchWorkerConfig,
}

impl<'s> ParallelVisitorBuilder<'s> for FileSearchVisitorBuilder {
    fn build(&mut self) -> Box<dyn ParallelVisitor + 's> {
        Box::new(FileSearchVisitor {
            shared: Arc::clone(&self.shared),
            config: self.config.clone(),
            local_files_scanned: 0,
            local_files_matched: 0,
            local_total_size: 0,
            local_files: Vec::new(),
        })
    }
}

struct FileSearchVisitor {
    shared: Arc<FileSearchShared>,
    config: FileSearchWorkerConfig,
    local_files_scanned: u64,
    local_files_matched: u64,
    local_total_size: u64,
    local_files: Vec<FoundFile>,
}

impl Drop for FileSearchVisitor {
    fn drop(&mut self) {
        self.shared
            .files_scanned
            .fetch_add(self.local_files_scanned, Ordering::Relaxed);
        self.shared
            .files_matched
            .fetch_add(self.local_files_matched, Ordering::Relaxed);
        self.shared
            .total_size
            .fetch_add(self.local_total_size, Ordering::Relaxed);
        if !self.local_files.is_empty() {
            let mut shared_files = self.shared.files.lock().unwrap_or_else(|e| e.into_inner());
            shared_files.append(&mut self.local_files);
        }
    }
}

impl ParallelVisitor for FileSearchVisitor {
    fn visit(&mut self, result: Result<DirEntry, ignore::Error>) -> WalkState {
        if self.config.collect_files && self.shared.truncated.load(Ordering::Relaxed) {
            return WalkState::Quit;
        }

        let entry = match result {
            Ok(entry) => entry,
            Err(_) => return WalkState::Continue,
        };

        self.local_files_scanned += 1;

        let path = entry.path();
        if !(self.config.matcher.is_match(path) || self.config.matcher.is_match(path.file_name().unwrap_or_default())) {
            return WalkState::Continue;
        }

        if entry.file_type().is_some_and(|ft| !ft.is_file()) {
            return WalkState::Continue;
        }

        let metadata = match entry.metadata() {
            Ok(metadata) if metadata.is_file() => metadata,
            _ => return WalkState::Continue,
        };

        if self.config.collect_files && !reserve_result_slot(&self.shared.reserved_slots, self.config.max_results) {
            self.shared.truncated.store(true, Ordering::Relaxed);
            return WalkState::Quit;
        }

        let size = metadata.len();
        self.local_files_matched += 1;
        self.local_total_size += size;

        if self.config.collect_files {
            let modified = metadata
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let readonly = metadata.permissions().readonly();

            self.local_files.push(FoundFile {
                path: path.to_string_lossy().into_owned(),
                size,
                modified,
                readonly,
            });
        }

        WalkState::Continue
    }
}

struct FileSearchExecution {
    files_scanned: u64,
    files_matched: u64,
    total_size: u64,
    files: Vec<FoundFile>,
    truncated: bool,
    elapsed_ms: u64,
}

fn execute_file_search(config: &FileSearchConfig, collect_files: bool) -> FileSearchExecution {
    let start = Instant::now();
    let shared = Arc::new(FileSearchShared::default());

    let walker_config = WalkerConfig {
        root_path: &config.root_path,
        globs: None,
        git_ignore: false,
        hidden: false,
        max_depth: None,
    };

    let mut visitor_builder = FileSearchVisitorBuilder {
        shared: Arc::clone(&shared),
        config: FileSearchWorkerConfig {
            matcher: config.matcher.clone(),
            max_results: config.max_results,
            collect_files,
        },
    };
    build_walker(&walker_config)
        .build_parallel()
        .visit(&mut visitor_builder);

    let mut files = std::mem::take(&mut *shared.files.lock().unwrap_or_else(|e| e.into_inner()));
    if collect_files {
        files.sort_by(|a, b| a.path.cmp(&b.path));
    }

    FileSearchExecution {
        files_scanned: shared.files_scanned.load(Ordering::Relaxed),
        files_matched: shared.files_matched.load(Ordering::Relaxed),
        total_size: shared.total_size.load(Ordering::Relaxed),
        files,
        truncated: shared.truncated.load(Ordering::Relaxed),
        elapsed_ms: start.elapsed().as_millis() as u64,
    }
}

/// Searches for files matching the pattern.
fn find_files_impl(config: &FileSearchConfig) -> FileSearchResult {
    let execution = execute_file_search(config, true);

    FileSearchResult {
        status: "Success".to_string(),
        pattern: config.pattern.clone(),
        files_scanned: execution.files_scanned,
        files_matched: execution.files_matched,
        total_size: execution.total_size,
        elapsed_ms: execution.elapsed_ms,
        files: execution.files,
        truncated: execution.truncated,
    }
}

/// Returns only statistics without the file list.
fn find_files_stats_impl(config: &FileSearchConfig) -> FileSearchStats {
    let execution = execute_file_search(config, false);

    FileSearchStats {
        status: PcaiStatus::Success,
        files_scanned: execution.files_scanned,
        files_matched: execution.files_matched,
        total_size: execution.total_size,
        elapsed_ms: execution.elapsed_ms,
    }
}

#[derive(Clone)]
struct DirectoryManifestWorkerConfig {
    root_path: PathBuf,
    max_depth: u32,
    max_results: u64,
    collect_entries: bool,
}

#[derive(Default)]
struct DirectoryManifestShared {
    entries_returned: AtomicU64,
    file_count: AtomicU64,
    directory_count: AtomicU64,
    total_size: AtomicU64,
    reserved_slots: AtomicU64,
    entries: Mutex<Vec<DirectoryManifestEntry>>,
    truncated: AtomicBool,
}

struct DirectoryManifestVisitorBuilder {
    shared: Arc<DirectoryManifestShared>,
    config: DirectoryManifestWorkerConfig,
}

impl<'s> ParallelVisitorBuilder<'s> for DirectoryManifestVisitorBuilder {
    fn build(&mut self) -> Box<dyn ParallelVisitor + 's> {
        Box::new(DirectoryManifestVisitor {
            shared: Arc::clone(&self.shared),
            config: self.config.clone(),
            local_entries_returned: 0,
            local_file_count: 0,
            local_directory_count: 0,
            local_total_size: 0,
            local_entries: Vec::new(),
        })
    }
}

struct DirectoryManifestVisitor {
    shared: Arc<DirectoryManifestShared>,
    config: DirectoryManifestWorkerConfig,
    local_entries_returned: u64,
    local_file_count: u64,
    local_directory_count: u64,
    local_total_size: u64,
    local_entries: Vec<DirectoryManifestEntry>,
}

impl Drop for DirectoryManifestVisitor {
    fn drop(&mut self) {
        self.shared
            .entries_returned
            .fetch_add(self.local_entries_returned, Ordering::Relaxed);
        self.shared
            .file_count
            .fetch_add(self.local_file_count, Ordering::Relaxed);
        self.shared
            .directory_count
            .fetch_add(self.local_directory_count, Ordering::Relaxed);
        self.shared
            .total_size
            .fetch_add(self.local_total_size, Ordering::Relaxed);
        if !self.local_entries.is_empty() {
            let mut shared_entries = self.shared.entries.lock().unwrap_or_else(|e| e.into_inner());
            shared_entries.append(&mut self.local_entries);
        }
    }
}

impl ParallelVisitor for DirectoryManifestVisitor {
    fn visit(&mut self, result: Result<DirEntry, ignore::Error>) -> WalkState {
        if self.shared.truncated.load(Ordering::Relaxed) {
            return WalkState::Quit;
        }

        let entry = match result {
            Ok(entry) => entry,
            Err(_) => return WalkState::Continue,
        };

        let depth = entry.depth() as u32;
        if depth == 0 {
            return WalkState::Continue;
        }
        if self.config.max_depth > 0 && depth > self.config.max_depth {
            return WalkState::Continue;
        }

        let metadata = match entry.metadata() {
            Ok(metadata) => metadata,
            Err(_) => return WalkState::Continue,
        };

        if !reserve_result_slot(&self.shared.reserved_slots, self.config.max_results) {
            self.shared.truncated.store(true, Ordering::Relaxed);
            return WalkState::Quit;
        }

        let is_dir = metadata.is_dir();
        let is_file = metadata.is_file();
        let file_size = if is_file { metadata.len() } else { 0 };

        self.local_entries_returned += 1;
        if is_dir {
            self.local_directory_count += 1;
        } else if is_file {
            self.local_file_count += 1;
            self.local_total_size += file_size;
        }

        if self.config.collect_entries {
            let path = entry.path();
            let relative_path = path
                .strip_prefix(&self.config.root_path)
                .ok()
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|| path.to_string_lossy().replace('\\', "/"));

            let extension = path
                .extension()
                .and_then(|value| value.to_str())
                .unwrap_or_default()
                .to_string();

            let modified = metadata
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);

            self.local_entries.push(DirectoryManifestEntry {
                path: path.to_string_lossy().into_owned(),
                relative_path,
                entry_type: if is_dir {
                    "directory".to_string()
                } else {
                    "file".to_string()
                },
                extension,
                depth,
                size: file_size,
                modified,
                readonly: metadata.permissions().readonly(),
            });
        }

        WalkState::Continue
    }
}

struct DirectoryManifestExecution {
    entries_returned: u64,
    file_count: u64,
    directory_count: u64,
    total_size: u64,
    entries: Vec<DirectoryManifestEntry>,
    truncated: bool,
    elapsed_ms: u64,
}

fn execute_directory_manifest(config: &DirectoryManifestConfig, collect_entries: bool) -> DirectoryManifestExecution {
    let start = Instant::now();
    let shared = Arc::new(DirectoryManifestShared::default());

    let walker_config = WalkerConfig {
        root_path: &config.root_path,
        globs: None,
        git_ignore: false,
        hidden: false,
        max_depth: (config.max_depth > 0).then_some(config.max_depth as usize),
    };

    let mut visitor_builder = DirectoryManifestVisitorBuilder {
        shared: Arc::clone(&shared),
        config: DirectoryManifestWorkerConfig {
            root_path: config.root_path.clone(),
            max_depth: config.max_depth,
            max_results: config.max_results,
            collect_entries,
        },
    };
    build_walker(&walker_config)
        .build_parallel()
        .visit(&mut visitor_builder);

    let mut entries = std::mem::take(&mut *shared.entries.lock().unwrap_or_else(|e| e.into_inner()));
    if collect_entries {
        entries.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
    }

    DirectoryManifestExecution {
        entries_returned: if collect_entries {
            entries.len() as u64
        } else {
            shared.entries_returned.load(Ordering::Relaxed)
        },
        file_count: shared.file_count.load(Ordering::Relaxed),
        directory_count: shared.directory_count.load(Ordering::Relaxed),
        total_size: shared.total_size.load(Ordering::Relaxed),
        entries,
        truncated: shared.truncated.load(Ordering::Relaxed),
        elapsed_ms: start.elapsed().as_millis() as u64,
    }
}

fn collect_directory_manifest_impl(config: &DirectoryManifestConfig) -> DirectoryManifestResult {
    let execution = execute_directory_manifest(config, true);

    DirectoryManifestResult {
        status: "Success".to_string(),
        root_path: config.root_path.to_string_lossy().into_owned(),
        max_depth: config.max_depth,
        entries_returned: execution.entries_returned,
        file_count: execution.file_count,
        directory_count: execution.directory_count,
        total_size: execution.total_size,
        elapsed_ms: execution.elapsed_ms,
        entries: execution.entries,
        truncated: execution.truncated,
    }
}

fn collect_directory_manifest_stats_impl(config: &DirectoryManifestConfig) -> DirectoryManifestStats {
    let execution = execute_directory_manifest(config, false);

    DirectoryManifestStats {
        status: PcaiStatus::Success,
        entries_returned: execution.entries_returned,
        file_count: execution.file_count,
        directory_count: execution.directory_count,
        total_size: execution.total_size,
        elapsed_ms: execution.elapsed_ms,
    }
}

// ============================================================================
// FFI Entry Points
// ============================================================================

/// FFI entry point for file search with full JSON result.
pub fn find_files_ffi(root_path: *const c_char, pattern: *const c_char, max_results: u64) -> PcaiStringBuffer {
    match FileSearchConfig::from_ffi(root_path, pattern, max_results) {
        Ok(config) => {
            let result = find_files_impl(&config);
            json_to_buffer(&result)
        }
        Err(status) => PcaiStringBuffer::error(status),
    }
}

/// FFI entry point for file search with stats only.
pub fn find_files_stats_ffi(root_path: *const c_char, pattern: *const c_char, max_results: u64) -> FileSearchStats {
    match FileSearchConfig::from_ffi(root_path, pattern, max_results) {
        Ok(config) => find_files_stats_impl(&config),
        Err(status) => FileSearchStats::error(status),
    }
}

/// FFI entry point for file search with compact binary result.
pub fn find_files_compact_ffi(root_path: *const c_char, pattern: *const c_char, max_results: u64) -> PcaiByteBuffer {
    match FileSearchConfig::from_ffi(root_path, pattern, max_results) {
        Ok(config) => {
            let result = find_files_impl(&config);
            match pack_file_search_result(&result) {
                Ok(buffer) => buffer,
                Err(status) => PcaiByteBuffer::error(status),
            }
        }
        Err(status) => PcaiByteBuffer::error(status),
    }
}

/// FFI entry point for directory manifest collection with full JSON result.
pub fn collect_directory_manifest_ffi(root_path: *const c_char, max_depth: u32, max_results: u64) -> PcaiStringBuffer {
    match DirectoryManifestConfig::from_ffi(root_path, max_depth, max_results) {
        Ok(config) => {
            let result = collect_directory_manifest_impl(&config);
            json_to_buffer(&result)
        }
        Err(status) => PcaiStringBuffer::error(status),
    }
}

/// FFI entry point for directory manifest collection with stats only.
pub fn collect_directory_manifest_stats_ffi(
    root_path: *const c_char,
    max_depth: u32,
    max_results: u64,
) -> DirectoryManifestStats {
    match DirectoryManifestConfig::from_ffi(root_path, max_depth, max_results) {
        Ok(config) => collect_directory_manifest_stats_impl(&config),
        Err(status) => DirectoryManifestStats::error(status),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::fs;
    use tempfile::TempDir;

    fn create_hierarchy_dir() -> TempDir {
        let dir = TempDir::new().expect("failed to create temp dir");
        fs::write(dir.path().join("root_file.txt"), "0123456789").expect("write root_file.txt");

        let dir_a = dir.path().join("dir_a");
        fs::create_dir(&dir_a).expect("create dir_a");
        fs::write(dir_a.join("level2.txt"), "01234567890123456789").expect("write level2.txt");

        let dir_b = dir_a.join("dir_b");
        fs::create_dir(&dir_b).expect("create dir_b");
        fs::write(dir_b.join("level3.txt"), "012345678901234567890123456789").expect("write level3.txt");

        let dir_c = dir_b.join("dir_c");
        fs::create_dir(&dir_c).expect("create dir_c");
        fs::write(dir_c.join("level4.txt"), "0123456789012345678901234567890123456789").expect("write level4.txt");

        dir
    }

    fn create_wide_parallel_dir(subdirs: usize, files_per_subdir: usize) -> TempDir {
        let dir = TempDir::new().expect("failed to create temp dir");
        for d in 0..subdirs {
            let sub = dir.path().join(format!("sub_{d:02}"));
            fs::create_dir(&sub).expect("create subdir");
            for f in 0..files_per_subdir {
                let payload = format!("dir={d:02} file={f:03} payload");
                fs::write(sub.join(format!("file_{f:03}.txt")), payload).expect("write file");
            }
        }
        dir
    }

    fn file_search_config(root: &std::path::Path, pattern: &str, max_results: u64) -> FileSearchConfig {
        let glob = Glob::new(pattern).expect("valid glob");
        FileSearchConfig {
            root_path: root.to_path_buf(),
            pattern: pattern.to_string(),
            matcher: glob.compile_matcher(),
            max_results,
        }
    }

    #[test]
    fn test_find_files_glob_matching_and_exact_stats() {
        let dir = TempDir::new().expect("temp dir");
        fs::write(dir.path().join("a.txt"), "hello").expect("write a.txt");
        fs::write(dir.path().join("b.log"), "world!").expect("write b.log");
        let sub = dir.path().join("nested");
        fs::create_dir(&sub).expect("create nested");
        fs::write(sub.join("c.txt"), "1234567").expect("write c.txt");
        fs::write(sub.join("d.rs"), "fn main() {}").expect("write d.rs");

        let cfg = file_search_config(dir.path(), "*.txt", 0);
        let result = find_files_impl(&cfg);
        assert_eq!(result.status, "Success");
        assert!(!result.truncated);
        assert_eq!(result.files.len(), 2);
        assert_eq!(result.files_matched, 2);
        assert_eq!(result.total_size, 5 + 7);
        assert!(result.files.windows(2).all(|w| w[0].path <= w[1].path));

        let stats = find_files_stats_impl(&cfg);
        assert!(stats.status.is_success());
        assert_eq!(stats.files_matched, 2);
        assert_eq!(stats.total_size, 12);
    }

    #[test]
    fn test_find_files_max_results_exact_no_overcount_under_parallel_traversal() {
        let dir = create_wide_parallel_dir(16, 25);
        let total_files = 16 * 25;

        // Repeatedly stress parallel traversal with strict truncation limit.
        for _ in 0..5 {
            let cfg = file_search_config(dir.path(), "*.txt", 25);
            let result = find_files_impl(&cfg);
            assert_eq!(result.status, "Success");
            assert!(result.truncated, "expected truncated=true when matching > max_results");
            assert_eq!(result.files.len(), 25, "files.len() must equal max_results");
            assert_eq!(
                result.files_matched, 25,
                "files_matched must not over-count past max_results when truncated"
            );
            let sum_sizes: u64 = result.files.iter().map(|f| f.size).sum();
            assert_eq!(result.total_size, sum_sizes);
        }

        // Exact boundary: max_results == total matching files must not report truncated.
        let exact_cfg = file_search_config(dir.path(), "*.txt", total_files as u64);
        let exact_result = find_files_impl(&exact_cfg);
        assert_eq!(exact_result.files.len(), total_files);
        assert_eq!(exact_result.files_matched, total_files as u64);
        assert!(!exact_result.truncated);
    }

    #[test]
    fn test_collect_directory_manifest_max_results_exact_under_parallel_traversal() {
        let dir = create_wide_parallel_dir(16, 25);
        let total_entries = (16 + 16 * 25) as u64;

        for _ in 0..5 {
            let cfg = DirectoryManifestConfig {
                root_path: dir.path().to_path_buf(),
                max_depth: 0,
                max_results: 30,
            };
            let result = collect_directory_manifest_impl(&cfg);
            assert_eq!(result.status, "Success");
            assert!(result.truncated, "expected truncated=true");
            assert_eq!(result.entries.len(), 30, "entries.len() must never exceed max_results");
            assert_eq!(result.entries_returned, 30);

            let expected_files = result.entries.iter().filter(|e| e.entry_type == "file").count() as u64;
            let expected_dirs = result.entries.iter().filter(|e| e.entry_type == "directory").count() as u64;
            let expected_size: u64 = result.entries.iter().map(|e| e.size).sum();

            assert_eq!(result.file_count, expected_files);
            assert_eq!(result.directory_count, expected_dirs);
            assert_eq!(result.file_count + result.directory_count, 30);
            assert_eq!(result.total_size, expected_size);
            assert!(result
                .entries
                .windows(2)
                .all(|w| w[0].relative_path <= w[1].relative_path));

            let stats = collect_directory_manifest_stats_impl(&cfg);
            assert!(stats.status.is_success());
            assert_eq!(
                stats.entries_returned, 30,
                "stats entries_returned must never exceed max_results"
            );
            assert_eq!(stats.file_count + stats.directory_count, 30);
        }

        // Exact boundary: max_results == total_entries must not report truncated.
        let exact_cfg = DirectoryManifestConfig {
            root_path: dir.path().to_path_buf(),
            max_depth: 0,
            max_results: total_entries,
        };
        let exact_result = collect_directory_manifest_impl(&exact_cfg);
        assert_eq!(exact_result.entries_returned, total_entries);
        assert!(!exact_result.truncated);
    }

    #[test]
    fn test_collect_directory_manifest_max_depth_and_stats_parity() {
        let dir = create_hierarchy_dir();

        // max_depth = 1: only root_file.txt (10B) and dir_a/
        let cfg1 = DirectoryManifestConfig {
            root_path: dir.path().to_path_buf(),
            max_depth: 1,
            max_results: 0,
        };
        let res1 = collect_directory_manifest_impl(&cfg1);
        assert_eq!(res1.status, "Success");
        assert!(!res1.truncated);
        assert_eq!(res1.entries_returned, 2);
        assert_eq!(res1.file_count, 1);
        assert_eq!(res1.directory_count, 1);
        assert_eq!(res1.total_size, 10);
        assert!(res1.entries.iter().all(|e| e.depth == 1));
        let rels1: Vec<&str> = res1.entries.iter().map(|e| e.relative_path.as_str()).collect();
        assert_eq!(rels1, vec!["dir_a", "root_file.txt"]);

        let stats1 = collect_directory_manifest_stats_impl(&cfg1);
        assert!(stats1.status.is_success());
        assert_eq!(stats1.entries_returned, res1.entries_returned);
        assert_eq!(stats1.file_count, res1.file_count);
        assert_eq!(stats1.directory_count, res1.directory_count);
        assert_eq!(stats1.total_size, res1.total_size);

        // max_depth = 2: dir_a, dir_a/dir_b, dir_a/level2.txt (20B), root_file.txt (10B)
        let cfg2 = DirectoryManifestConfig {
            root_path: dir.path().to_path_buf(),
            max_depth: 2,
            max_results: 0,
        };
        let res2 = collect_directory_manifest_impl(&cfg2);
        assert_eq!(res2.entries_returned, 4);
        assert_eq!(res2.file_count, 2);
        assert_eq!(res2.directory_count, 2);
        assert_eq!(res2.total_size, 30);
        assert!(res2.entries.iter().all(|e| e.depth <= 2));

        let stats2 = collect_directory_manifest_stats_impl(&cfg2);
        assert_eq!(stats2.entries_returned, res2.entries_returned);
        assert_eq!(stats2.file_count, res2.file_count);
        assert_eq!(stats2.directory_count, res2.directory_count);
        assert_eq!(stats2.total_size, res2.total_size);

        // max_depth = 0 (unlimited): all 7 entries (4 files = 100B, 3 dirs)
        let cfg0 = DirectoryManifestConfig {
            root_path: dir.path().to_path_buf(),
            max_depth: 0,
            max_results: 0,
        };
        let res0 = collect_directory_manifest_impl(&cfg0);
        assert_eq!(res0.entries_returned, 7);
        assert_eq!(res0.file_count, 4);
        assert_eq!(res0.directory_count, 3);
        assert_eq!(res0.total_size, 100);

        let stats0 = collect_directory_manifest_stats_impl(&cfg0);
        assert_eq!(stats0.entries_returned, res0.entries_returned);
        assert_eq!(stats0.file_count, res0.file_count);
        assert_eq!(stats0.directory_count, res0.directory_count);
        assert_eq!(stats0.total_size, res0.total_size);
    }

    #[test]
    fn test_empty_dir_and_ffi_error_handling() {
        let empty = TempDir::new().expect("empty temp dir");

        let file_res = find_files_impl(&file_search_config(empty.path(), "*", 0));
        assert_eq!(file_res.status, "Success");
        assert_eq!(file_res.files_matched, 0);
        assert!(file_res.files.is_empty());
        assert!(!file_res.truncated);

        let manifest_cfg = DirectoryManifestConfig {
            root_path: empty.path().to_path_buf(),
            max_depth: 0,
            max_results: 0,
        };
        let manifest_res = collect_directory_manifest_impl(&manifest_cfg);
        assert_eq!(manifest_res.status, "Success");
        assert_eq!(manifest_res.entries_returned, 0);
        assert_eq!(manifest_res.file_count, 0);
        assert_eq!(manifest_res.directory_count, 0);
        assert_eq!(manifest_res.total_size, 0);
        assert!(!manifest_res.truncated);

        let manifest_stats = collect_directory_manifest_stats_impl(&manifest_cfg);
        assert!(manifest_stats.status.is_success());
        assert_eq!(manifest_stats.entries_returned, 0);

        // Nonexistent path returns PathNotFound across FFI entrypoints.
        let missing = empty.path().join("does_not_exist_pcai");
        let missing_c = CString::new(missing.to_string_lossy().as_ref()).expect("cstring");
        let pat_c = CString::new("*.txt").expect("cstring");

        let buf = find_files_ffi(missing_c.as_ptr(), pat_c.as_ptr(), 0);
        assert_eq!(buf.status, PcaiStatus::PathNotFound);

        let fstats = find_files_stats_ffi(missing_c.as_ptr(), pat_c.as_ptr(), 0);
        assert_eq!(fstats.status, PcaiStatus::PathNotFound);

        let compact = find_files_compact_ffi(missing_c.as_ptr(), pat_c.as_ptr(), 0);
        assert_eq!(compact.status, PcaiStatus::PathNotFound);

        let mbuf = collect_directory_manifest_ffi(missing_c.as_ptr(), 0, 0);
        assert_eq!(mbuf.status, PcaiStatus::PathNotFound);

        let mstats = collect_directory_manifest_stats_ffi(missing_c.as_ptr(), 0, 0);
        assert_eq!(mstats.status, PcaiStatus::PathNotFound);

        // Null / empty / invalid pattern checks.
        let valid_c = CString::new(empty.path().to_string_lossy().as_ref()).expect("cstring");
        assert_eq!(
            find_files_ffi(valid_c.as_ptr(), std::ptr::null(), 0).status,
            PcaiStatus::NullPointer
        );
        let empty_pat = CString::new("").expect("cstring");
        assert_eq!(
            find_files_ffi(valid_c.as_ptr(), empty_pat.as_ptr(), 0).status,
            PcaiStatus::InvalidArgument
        );
        let bad_glob = CString::new("[unterminated").expect("cstring");
        assert_eq!(
            find_files_ffi(valid_c.as_ptr(), bad_glob.as_ptr(), 0).status,
            PcaiStatus::InvalidArgument
        );
    }

    #[test]
    fn test_find_files_compact_ffi_header_matches_truncated_result() {
        let dir = create_wide_parallel_dir(4, 10);
        let root_c = CString::new(dir.path().to_string_lossy().as_ref()).expect("cstring");
        let pat_c = CString::new("*.txt").expect("cstring");

        let mut buf = find_files_compact_ffi(root_c.as_ptr(), pat_c.as_ptr(), 12);
        assert!(buf.is_valid());
        assert!(buf.length >= std::mem::size_of::<FileSearchCompactHeader>());

        // SAFETY: `buf.is_valid()` guarantees non-null `data` with at least `size_of::<FileSearchCompactHeader>()` bytes.
        let header = unsafe { std::ptr::read_unaligned(buf.data as *const FileSearchCompactHeader) };
        assert_eq!(header.status, PcaiStatus::Success);
        assert_eq!(header.entry_count, 12);
        assert_eq!(header.files_matched, 12);
        assert_eq!(header.truncated, 1);

        crate::string::pcai_free_byte_buffer(&mut buf);
        assert!(buf.data.is_null());
    }

    #[test]
    fn compact_file_layout_and_encoding_match_repr_c() {
        assert_eq!(std::mem::size_of::<PcaiStatus>(), 4);
        assert_eq!(std::mem::size_of::<FileSearchCompactHeader>(), 64);
        assert_eq!(std::mem::size_of::<FileSearchCompactEntry>(), 32);
        assert_eq!(std::mem::offset_of!(FileSearchCompactHeader, truncated), 56);
        assert_eq!(std::mem::offset_of!(FileSearchCompactEntry, readonly), 24);

        let header = FileSearchCompactHeader {
            status: PcaiStatus::Success,
            reserved: 0x0506_0708,
            files_scanned: 100,
            files_matched: 20,
            total_size: 4096,
            elapsed_ms: 9,
            entry_count: 20,
            string_bytes: 512,
            truncated: 1,
            _padding: [0; 7],
        };
        let mut hbytes = Vec::new();
        append_compact_file_header(&mut hbytes, &header);
        assert_eq!(hbytes.len(), 64);
        assert_eq!(&hbytes[0..4], &(PcaiStatus::Success as u32).to_ne_bytes());
        assert_eq!(&hbytes[4..8], &0x0506_0708_u32.to_ne_bytes());
        assert_eq!(&hbytes[24..32], &4096_u64.to_ne_bytes());
        assert_eq!(hbytes[56], 1);
        assert_eq!(&hbytes[57..64], &[0_u8; 7]);

        let entry = FileSearchCompactEntry {
            path_offset: 3,
            path_length: 9,
            size: 1024,
            modified: 1_700_000_000,
            readonly: 1,
            _padding: [0; 7],
        };
        let mut ebytes = Vec::new();
        append_compact_file_entry(&mut ebytes, &entry);
        assert_eq!(ebytes.len(), 32);
        assert_eq!(&ebytes[0..4], &3_u32.to_ne_bytes());
        assert_eq!(&ebytes[8..16], &1024_u64.to_ne_bytes());
        assert_eq!(&ebytes[16..24], &1_700_000_000_u64.to_ne_bytes());
        assert_eq!(ebytes[24], 1);
        assert_eq!(&ebytes[25..32], &[0_u8; 7]);
    }
}
