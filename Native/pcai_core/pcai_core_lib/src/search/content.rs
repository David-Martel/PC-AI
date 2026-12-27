//! Parallel content search with regex support.
//!
//! Uses `ignore` crate for fast parallel file walking and `regex` for
//! pattern matching within file contents.

use std::ffi::CStr;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Instant;

use globset::{Glob, GlobMatcher};
use ignore::{DirEntry, ParallelVisitor, ParallelVisitorBuilder, WalkBuilder, WalkState};
use regex::{bytes::Regex as BytesRegex, bytes::RegexBuilder as BytesRegexBuilder, Regex};
use serde::{Deserialize, Serialize};

use crate::path::parse_path_ffi;
use crate::string::{bytes_to_buffer, json_to_buffer, PcaiByteBuffer, PcaiStringBuffer};
use crate::PcaiStatus;

/// Statistics returned by content search operations.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ContentSearchStats {
    /// Operation status
    pub status: PcaiStatus,
    /// Total files scanned
    pub files_scanned: u64,
    /// Files with matches
    pub files_matched: u64,
    /// Total number of matches
    pub total_matches: u64,
    /// Elapsed time in milliseconds
    pub elapsed_ms: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ContentSearchCompactHeader {
    pub status: PcaiStatus,
    pub reserved: u32,
    pub files_scanned: u64,
    pub files_matched: u64,
    pub total_matches: u64,
    pub elapsed_ms: u64,
    pub entry_count: u64,
    pub string_bytes: u64,
    pub truncated: u8,
    pub _padding: [u8; 7],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ContentSearchCompactEntry {
    pub path_offset: u32,
    pub path_length: u32,
    pub line_offset: u32,
    pub line_length: u32,
    pub line_number: u64,
}

impl ContentSearchStats {
    fn error(status: PcaiStatus) -> Self {
        Self {
            status,
            ..Default::default()
        }
    }
}

/// A single match within a file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContentMatch {
    /// Path to the file containing the match
    pub path: String,
    /// Line number (1-indexed)
    pub line_number: u64,
    /// The matched line content
    pub line: String,
    /// Context lines before the match (if requested)
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub before: Vec<String>,
    /// Context lines after the match (if requested)
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub after: Vec<String>,
}

/// Complete result of a content search operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContentSearchResult {
    /// Operation status (as string for JSON)
    pub status: String,
    /// Regex pattern used
    pub pattern: String,
    /// File pattern used (if any)
    pub file_pattern: Option<String>,
    /// Total files scanned
    pub files_scanned: u64,
    /// Files with matches
    pub files_matched: u64,
    /// Total number of matches
    pub total_matches: u64,
    /// Elapsed time in milliseconds
    pub elapsed_ms: u64,
    /// All matches found
    pub matches: Vec<ContentMatch>,
    /// Whether results were truncated
    pub truncated: bool,
}

fn append_compact_content_header(target: &mut Vec<u8>, header: &ContentSearchCompactHeader) {
    // Explicit field encoding matches the 64-byte repr(C) wire layout without
    // casting struct references to raw byte slices.
    target.extend_from_slice(&(header.status as u32).to_ne_bytes());
    target.extend_from_slice(&header.reserved.to_ne_bytes());
    for value in [
        header.files_scanned,
        header.files_matched,
        header.total_matches,
        header.elapsed_ms,
        header.entry_count,
        header.string_bytes,
    ] {
        target.extend_from_slice(&value.to_ne_bytes());
    }
    target.push(header.truncated);
    target.extend_from_slice(&header._padding);
}

fn append_compact_content_entry(target: &mut Vec<u8>, entry: &ContentSearchCompactEntry) {
    // Explicit field encoding matches the 24-byte repr(C) wire layout without
    // casting struct slices to raw byte slices.
    for value in [
        entry.path_offset,
        entry.path_length,
        entry.line_offset,
        entry.line_length,
    ] {
        target.extend_from_slice(&value.to_ne_bytes());
    }
    target.extend_from_slice(&entry.line_number.to_ne_bytes());
}

fn usize_to_u32(value: usize) -> Result<u32, PcaiStatus> {
    u32::try_from(value).ok().ok_or(PcaiStatus::OutOfMemory)
}

fn pack_content_search_result(result: &ContentSearchResult) -> Result<PcaiByteBuffer, PcaiStatus> {
    let mut string_data = Vec::new();
    let mut entries = Vec::with_capacity(result.matches.len());

    for entry in &result.matches {
        let path_bytes = entry.path.as_bytes();
        let path_offset = usize_to_u32(string_data.len())?;
        string_data.extend_from_slice(path_bytes);
        let path_length = usize_to_u32(path_bytes.len())?;

        let line_bytes = entry.line.as_bytes();
        let line_offset = usize_to_u32(string_data.len())?;
        string_data.extend_from_slice(line_bytes);
        let line_length = usize_to_u32(line_bytes.len())?;

        entries.push(ContentSearchCompactEntry {
            path_offset,
            path_length,
            line_offset,
            line_length,
            line_number: entry.line_number,
        });
    }

    let header = ContentSearchCompactHeader {
        status: PcaiStatus::Success,
        reserved: 0,
        files_scanned: result.files_scanned,
        files_matched: result.files_matched,
        total_matches: result.total_matches,
        elapsed_ms: result.elapsed_ms,
        entry_count: entries.len() as u64,
        string_bytes: string_data.len() as u64,
        truncated: if result.truncated { 1 } else { 0 },
        _padding: [0; 7],
    };

    let mut packed = Vec::with_capacity(
        std::mem::size_of::<ContentSearchCompactHeader>()
            + (entries.len() * std::mem::size_of::<ContentSearchCompactEntry>())
            + string_data.len(),
    );
    append_compact_content_header(&mut packed, &header);
    for entry in &entries {
        append_compact_content_entry(&mut packed, entry);
    }
    packed.extend_from_slice(&string_data);
    Ok(bytes_to_buffer(packed))
}

/// Maximum file size eligible for single-read SIMD whole-file prefiltering.
const FAST_READ_LIMIT_BYTES: u64 = 4 * 1024 * 1024;

/// Returns `true` if `haystack` contains every byte of `needle` in order
/// (not necessarily adjacent). Used to conservatively detect any inline flag
/// group that clears multiline mode (`m`) even across verbose whitespace or comments.
fn contains_ordered_bytes(haystack: &str, needle: &[u8]) -> bool {
    let mut pos = 0;
    for &b in haystack.as_bytes() {
        if b == needle[pos] {
            pos += 1;
            if pos == needle.len() {
                return true;
            }
        }
    }
    false
}

/// Builds a whole-file prefilter regex that is a safe superset of per-line matching.
/// Returns `None` for whole-input anchors (`\A`, `\z`, `\Z`), end-of-line `$` anchors
/// (which differ on CRLF when `crlf(false)` is preserved so `.` still matches `\r`),
/// or `^`-anchored patterns containing `(`, `?`, `-`, `m` in order (which covers
/// every valid inline clear of multiline mode including verbose `(?x)( ?-m)`).
/// Patterns without any line/input anchor compile with identical flags to per-line matching.
fn build_prefilter_regex(pattern_str: &str) -> Option<BytesRegex> {
    if pattern_str.contains("\\A")
        || pattern_str.contains("\\z")
        || pattern_str.contains("\\Z")
        || pattern_str.contains('$')
    {
        return None;
    }
    if pattern_str.contains('^') {
        if contains_ordered_bytes(pattern_str, b"(?-m") {
            return None;
        }
        return BytesRegexBuilder::new(pattern_str).multi_line(true).build().ok();
    }
    BytesRegexBuilder::new(pattern_str).build().ok()
}

/// Configuration for content search.
struct ContentSearchConfig {
    root_path: PathBuf,
    regex: Regex,
    bytes_regex: BytesRegex,
    prefilter_regex: Option<BytesRegex>,
    pattern_str: String,
    file_matcher: Option<GlobMatcher>,
    file_pattern_str: Option<String>,
    max_results: u64,
    context_lines: u32,
}

impl ContentSearchConfig {
    fn from_ffi(
        root_path: *const c_char,
        pattern: *const c_char,
        file_pattern: *const c_char,
        max_results: u64,
        context_lines: u32,
    ) -> Result<Self, PcaiStatus> {
        // Parse root path with cross-platform normalization
        let root = parse_path_ffi(root_path)?;

        if !root.exists() {
            return Err(PcaiStatus::PathNotFound);
        }

        // Parse regex pattern (required)
        if pattern.is_null() {
            return Err(PcaiStatus::NullPointer);
        }

        // SAFETY: `pattern` was checked non-null above; FFI caller guarantees a valid NUL-terminated C string.
        let c_str = unsafe { CStr::from_ptr(pattern) };
        let pattern_str = c_str.to_str().ok().ok_or(PcaiStatus::InvalidUtf8)?;

        if pattern_str.is_empty() {
            return Err(PcaiStatus::InvalidArgument);
        }

        let regex = Regex::new(pattern_str).ok().ok_or(PcaiStatus::InvalidArgument)?;
        let bytes_regex = BytesRegex::new(pattern_str).ok().ok_or(PcaiStatus::InvalidArgument)?;
        let prefilter_regex = build_prefilter_regex(pattern_str);

        // Parse file pattern (optional)
        let (file_matcher, file_pattern_str) = if !file_pattern.is_null() {
            // SAFETY: `file_pattern` was checked non-null; FFI caller guarantees a valid NUL-terminated C string.
            let c_str = unsafe { CStr::from_ptr(file_pattern) };
            let pattern = c_str.to_str().ok().ok_or(PcaiStatus::InvalidUtf8)?;
            if !pattern.is_empty() {
                let glob = Glob::new(pattern).ok().ok_or(PcaiStatus::InvalidArgument)?;
                (Some(glob.compile_matcher()), Some(pattern.to_string()))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        Ok(Self {
            root_path: root,
            regex,
            bytes_regex,
            prefilter_regex,
            pattern_str: pattern_str.to_string(),
            file_matcher,
            file_pattern_str,
            max_results,
            context_lines,
        })
    }
}

const DEFAULT_TEXT_EXTENSIONS: &[&str] = &[
    "txt", "log", "md", "json", "xml", "yaml", "yml", "toml", "ini", "cfg", "conf", "config", "ps1", "psm1", "psd1",
    "bat", "cmd", "sh", "bash", "py", "rs", "js", "ts", "jsx", "tsx", "cs", "cpp", "c", "h", "hpp", "java", "go", "rb",
    "php", "html", "htm", "css", "scss", "sass", "less", "sql", "graphql", "proto",
];

fn should_search_file_path(path: &Path, matcher: Option<&GlobMatcher>) -> bool {
    if let Some(matcher) = matcher {
        return matcher.is_match(path) || matcher.is_match(path.file_name().unwrap_or_default());
    }

    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| {
            DEFAULT_TEXT_EXTENSIONS
                .iter()
                .any(|candidate| ext.eq_ignore_ascii_case(candidate))
        })
        .unwrap_or(false)
}

#[derive(Clone)]
struct ContentSearchWorkerConfig {
    regex: Regex,
    bytes_regex: BytesRegex,
    prefilter_regex: Option<BytesRegex>,
    file_matcher: Option<GlobMatcher>,
    max_results: u64,
    context_lines: u32,
    collect_matches: bool,
}

impl ContentSearchWorkerConfig {
    fn from_config(config: &ContentSearchConfig, collect_matches: bool) -> Self {
        Self {
            regex: config.regex.clone(),
            bytes_regex: config.bytes_regex.clone(),
            prefilter_regex: config.prefilter_regex.clone(),
            file_matcher: config.file_matcher.clone(),
            max_results: config.max_results,
            context_lines: config.context_lines,
            collect_matches,
        }
    }
}

#[derive(Default)]
struct ContentSearchShared {
    files_scanned: AtomicU64,
    files_matched: AtomicU64,
    total_matches: AtomicU64,
    stored_matches: AtomicU64,
    matches: Mutex<Vec<ContentMatch>>,
    truncated: AtomicBool,
}

struct ContentSearchVisitorBuilder {
    shared: Arc<ContentSearchShared>,
    config: ContentSearchWorkerConfig,
}

impl<'s> ParallelVisitorBuilder<'s> for ContentSearchVisitorBuilder {
    fn build(&mut self) -> Box<dyn ParallelVisitor + 's> {
        Box::new(ContentSearchVisitor {
            shared: Arc::clone(&self.shared),
            config: self.config.clone(),
            local_files_scanned: 0,
            local_files_matched: 0,
            local_total_matches: 0,
            local_matches: Vec::new(),
            file_buf: Vec::with_capacity(64 * 1024),
        })
    }
}

struct ContentSearchVisitor {
    shared: Arc<ContentSearchShared>,
    config: ContentSearchWorkerConfig,
    local_files_scanned: u64,
    local_files_matched: u64,
    local_total_matches: u64,
    local_matches: Vec<ContentMatch>,
    file_buf: Vec<u8>,
}

impl ContentSearchVisitor {
    fn reserve_result_slots(&self, requested: usize) -> usize {
        if !self.config.collect_matches || requested == 0 {
            return 0;
        }

        if self.config.max_results == 0 {
            return requested;
        }

        loop {
            let current = self.shared.stored_matches.load(Ordering::Relaxed);
            if current >= self.config.max_results {
                return 0;
            }

            let remaining = (self.config.max_results - current) as usize;
            let granted = remaining.min(requested);
            if self
                .shared
                .stored_matches
                .compare_exchange_weak(current, current + granted as u64, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return granted;
            }
        }
    }

    fn flush_local_matches(&mut self) {
        if self.local_matches.is_empty() {
            return;
        }

        let mut shared_matches = self.shared.matches.lock().unwrap_or_else(|e| e.into_inner());
        shared_matches.append(&mut self.local_matches);
    }
}

impl Drop for ContentSearchVisitor {
    fn drop(&mut self) {
        self.shared
            .files_scanned
            .fetch_add(self.local_files_scanned, Ordering::Relaxed);
        self.shared
            .files_matched
            .fetch_add(self.local_files_matched, Ordering::Relaxed);
        self.shared
            .total_matches
            .fetch_add(self.local_total_matches, Ordering::Relaxed);
        self.flush_local_matches();
    }
}

impl ParallelVisitor for ContentSearchVisitor {
    fn visit(&mut self, result: Result<DirEntry, ignore::Error>) -> WalkState {
        if self.shared.truncated.load(Ordering::Relaxed) {
            return WalkState::Quit;
        }

        let entry = match result {
            Ok(entry) => entry,
            Err(_) => return WalkState::Continue,
        };

        let file_type = match entry.file_type() {
            Some(file_type) if file_type.is_file() => file_type,
            _ => return WalkState::Continue,
        };
        let _ = file_type;

        let path = entry.path();
        if !should_search_file_path(path, self.config.file_matcher.as_ref()) {
            return WalkState::Continue;
        }

        self.local_files_scanned += 1;

        let match_limit = if self.config.collect_matches && self.config.max_results > 0 {
            let stored = self.shared.stored_matches.load(Ordering::Relaxed);
            // When stored == max_results and truncated is still false, probe for one overflow
            // match in subsequent files so we never report a partial search as complete.
            Some(
                usize::try_from(self.config.max_results.saturating_sub(stored).saturating_add(1)).unwrap_or(usize::MAX),
            )
        } else {
            None
        };

        let outcome = match search_file_buffered(path, &self.config, &mut self.file_buf, match_limit) {
            Ok(outcome) => outcome,
            Err(_) => return WalkState::Continue,
        };
        if outcome.total_matches == 0 {
            return WalkState::Continue;
        }

        self.local_files_matched += 1;
        self.local_total_matches += outcome.total_matches;

        if self.config.collect_matches {
            let collected_count = outcome.matches.len();
            let allowed = self.reserve_result_slots(collected_count);
            if allowed > 0 {
                self.local_matches.extend(outcome.matches.into_iter().take(allowed));
            }

            if allowed < collected_count {
                self.shared.truncated.store(true, Ordering::Relaxed);
                self.flush_local_matches();
                return WalkState::Quit;
            }

            if self.local_matches.len() >= 256 {
                self.flush_local_matches();
            }
        }

        WalkState::Continue
    }
}

struct SearchFileOutcome {
    total_matches: u64,
    matches: Vec<ContentMatch>,
}

struct ContentSearchExecution {
    files_scanned: u64,
    files_matched: u64,
    total_matches: u64,
    matches: Vec<ContentMatch>,
    truncated: bool,
    elapsed_ms: u64,
}

fn execute_content_search(config: &ContentSearchConfig, collect_matches: bool) -> ContentSearchExecution {
    let start = Instant::now();
    let shared = Arc::new(ContentSearchShared::default());

    let mut builder = WalkBuilder::new(&config.root_path);
    builder
        .hidden(false)
        // Per-user `.ignore` files must not hide matches, like the git ignore sources below.
        .ignore(false)
        .git_ignore(false)
        .git_global(false)
        .git_exclude(false);

    if collect_matches && config.max_results > 0 && config.max_results <= 256 {
        // Avoid full thread-pool startup overhead for small bounded queries.
        builder.threads(2);
    }

    let mut visitor_builder = ContentSearchVisitorBuilder {
        shared: Arc::clone(&shared),
        config: ContentSearchWorkerConfig::from_config(config, collect_matches),
    };
    builder.build_parallel().visit(&mut visitor_builder);

    let mut matches = std::mem::take(&mut *shared.matches.lock().unwrap_or_else(|poisoned| poisoned.into_inner()));
    matches.sort_by(|left, right| {
        left.path
            .cmp(&right.path)
            .then(left.line_number.cmp(&right.line_number))
            .then(left.line.cmp(&right.line))
    });

    ContentSearchExecution {
        files_scanned: shared.files_scanned.load(Ordering::Relaxed),
        files_matched: shared.files_matched.load(Ordering::Relaxed),
        total_matches: shared.total_matches.load(Ordering::Relaxed),
        matches,
        truncated: shared.truncated.load(Ordering::Relaxed),
        elapsed_ms: start.elapsed().as_millis() as u64,
    }
}

/// Searches file contents for matches using parallel processing.
fn search_content_impl(config: &ContentSearchConfig) -> ContentSearchResult {
    let execution = execute_content_search(config, true);

    ContentSearchResult {
        status: "Success".to_string(),
        pattern: config.pattern_str.clone(),
        file_pattern: config.file_pattern_str.clone(),
        files_scanned: execution.files_scanned,
        files_matched: execution.files_matched,
        total_matches: execution.total_matches,
        elapsed_ms: execution.elapsed_ms,
        matches: execution.matches,
        truncated: execution.truncated,
    }
}

/// Reads files up to `FAST_READ_LIMIT_BYTES` into a reusable buffer and runs a whole-file
/// SIMD prefilter before splitting lines or allocating path/line strings.
fn search_file_buffered(
    path: &Path,
    config: &ContentSearchWorkerConfig,
    file_buf: &mut Vec<u8>,
    match_limit: Option<usize>,
) -> std::io::Result<SearchFileOutcome> {
    let mut file = File::open(path)?;
    let len = match file.metadata() {
        Ok(meta) => meta.len(),
        Err(_) => return search_file_streaming(path, config, match_limit),
    };
    if len > FAST_READ_LIMIT_BYTES {
        return search_file_streaming(path, config, match_limit);
    }

    file_buf.clear();
    file.read_to_end(file_buf)?;
    if file_buf.is_empty() {
        return Ok(SearchFileOutcome {
            total_matches: 0,
            matches: Vec::new(),
        });
    }

    if let Some(ref prefilter) = config.prefilter_regex {
        if !prefilter.is_match(file_buf) {
            return Ok(SearchFileOutcome {
                total_matches: 0,
                matches: Vec::new(),
            });
        }
    }

    let mut matches = Vec::new();
    let mut total_matches = 0u64;
    let context_size = config.context_lines as usize;
    let mut path_str: Option<String> = None;

    if context_size == 0 {
        let mut line_number = 0u64;
        let mut offset = 0usize;
        let buf = file_buf.as_slice();
        while offset < buf.len() {
            let rest = &buf[offset..];
            let raw_line = match rest.iter().position(|&b| b == b'\n') {
                Some(pos) => {
                    offset += pos + 1;
                    &rest[..pos + 1]
                }
                None => {
                    offset = buf.len();
                    rest
                }
            };
            line_number += 1;
            let mut line = raw_line;
            while let Some(&last) = line.last() {
                if last == b'\n' || last == b'\r' {
                    line = &line[..line.len() - 1];
                } else {
                    break;
                }
            }

            if config.bytes_regex.is_match(line) {
                total_matches += 1;
                if config.collect_matches {
                    let line_owned = match std::str::from_utf8(line) {
                        Ok(s) => s.to_owned(),
                        Err(_) => String::from_utf8_lossy(line).into_owned(),
                    };
                    let p = path_str.get_or_insert_with(|| path.to_string_lossy().into_owned());
                    matches.push(ContentMatch {
                        path: p.clone(),
                        line_number,
                        line: line_owned,
                        before: Vec::new(),
                        after: Vec::new(),
                    });
                    if match_limit.is_some_and(|limit| matches.len() >= limit) {
                        break;
                    }
                }
            }
        }
    } else {
        let lines: Vec<String> = BufReader::new(file_buf.as_slice()).lines().collect::<Result<_, _>>()?;
        for (idx, line) in lines.iter().enumerate() {
            if config.regex.is_match(line) {
                total_matches += 1;
                if config.collect_matches {
                    let before: Vec<String> = {
                        let start = idx.saturating_sub(context_size);
                        lines[start..idx].to_vec()
                    };
                    let after: Vec<String> = {
                        let end = (idx + 1 + context_size).min(lines.len());
                        lines[idx + 1..end].to_vec()
                    };
                    let p = path_str.get_or_insert_with(|| path.to_string_lossy().into_owned());
                    matches.push(ContentMatch {
                        path: p.clone(),
                        line_number: idx as u64 + 1,
                        line: line.clone(),
                        before,
                        after,
                    });
                    if match_limit.is_some_and(|limit| matches.len() >= limit) {
                        break;
                    }
                }
            }
        }
    }

    Ok(SearchFileOutcome { total_matches, matches })
}

/// Searches a single file for matches using streaming to avoid memory explosion.
/// Uses a rolling buffer for context lines to minimize memory usage.
fn trim_line_endings(buffer: &mut Vec<u8>) {
    while matches!(buffer.last(), Some(b'\n' | b'\r')) {
        buffer.pop();
    }
}

fn search_file_streaming(
    path: &Path,
    config: &ContentSearchWorkerConfig,
    match_limit: Option<usize>,
) -> std::io::Result<SearchFileOutcome> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(64 * 1024, file); // 64KB buffer
    let mut matches = Vec::new();
    let mut total_matches = 0u64;

    let context_size = config.context_lines as usize;
    let path_str = path.to_string_lossy().into_owned();

    if context_size == 0 {
        // Fast path: reuse a single byte buffer and only decode matched lines.
        let mut line_number = 0u64;
        let mut line_buffer = Vec::with_capacity(1024);
        loop {
            line_buffer.clear();
            let bytes_read = reader.read_until(b'\n', &mut line_buffer)?;
            if bytes_read == 0 {
                break;
            }

            line_number += 1;
            trim_line_endings(&mut line_buffer);
            if config.bytes_regex.is_match(&line_buffer) {
                total_matches += 1;
                if config.collect_matches {
                    let line = match String::from_utf8(line_buffer.clone()) {
                        Ok(line) => line,
                        Err(_) => String::from_utf8_lossy(&line_buffer).into_owned(),
                    };
                    matches.push(ContentMatch {
                        path: path_str.clone(),
                        line_number,
                        line,
                        before: Vec::new(),
                        after: Vec::new(),
                    });
                    if match_limit.is_some_and(|limit| matches.len() >= limit) {
                        break;
                    }
                }
            }
        }
    } else {
        // Context path: use rolling buffer for before context
        // Read all lines since we need forward context (after)
        let lines: Vec<String> = reader.lines().collect::<Result<_, _>>()?;

        for (idx, line) in lines.iter().enumerate() {
            if config.regex.is_match(line) {
                total_matches += 1;
                if config.collect_matches {
                    let before: Vec<String> = {
                        let start = idx.saturating_sub(context_size);
                        lines[start..idx].to_vec()
                    };

                    let after: Vec<String> = {
                        let end = (idx + 1 + context_size).min(lines.len());
                        lines[idx + 1..end].to_vec()
                    };

                    matches.push(ContentMatch {
                        path: path_str.clone(),
                        line_number: idx as u64 + 1,
                        line: line.clone(),
                        before,
                        after,
                    });
                    if match_limit.is_some_and(|limit| matches.len() >= limit) {
                        break;
                    }
                }
            }
        }
    }

    Ok(SearchFileOutcome { total_matches, matches })
}

/// Legacy function for backward compatibility in tests.
#[expect(
    dead_code,
    reason = "legacy compatibility shim retained for test callers; not part of the public API"
)]
fn search_file(path: &Path, config: &ContentSearchConfig) -> std::io::Result<Vec<ContentMatch>> {
    let worker_config = ContentSearchWorkerConfig::from_config(config, true);
    Ok(search_file_streaming(path, &worker_config, None)?.matches)
}

/// Returns only statistics without the match list.
fn search_content_stats_impl(config: &ContentSearchConfig) -> ContentSearchStats {
    let result = execute_content_search(config, false);

    ContentSearchStats {
        status: PcaiStatus::Success,
        files_scanned: result.files_scanned,
        files_matched: result.files_matched,
        total_matches: result.total_matches,
        elapsed_ms: result.elapsed_ms,
    }
}

// ============================================================================
// FFI Entry Points
// ============================================================================

/// FFI entry point for content search with full JSON result.
pub fn search_content_ffi(
    root_path: *const c_char,
    pattern: *const c_char,
    file_pattern: *const c_char,
    max_results: u64,
    context_lines: u32,
) -> PcaiStringBuffer {
    match ContentSearchConfig::from_ffi(root_path, pattern, file_pattern, max_results, context_lines) {
        Ok(config) => {
            let result = search_content_impl(&config);
            json_to_buffer(&result)
        }
        Err(status) => PcaiStringBuffer::error(status),
    }
}

/// FFI entry point for content search with stats only.
pub fn search_content_stats_ffi(
    root_path: *const c_char,
    pattern: *const c_char,
    file_pattern: *const c_char,
    max_results: u64,
) -> ContentSearchStats {
    match ContentSearchConfig::from_ffi(root_path, pattern, file_pattern, max_results, 0) {
        Ok(config) => search_content_stats_impl(&config),
        Err(status) => ContentSearchStats::error(status),
    }
}

/// FFI entry point for content search with compact binary result.
pub fn search_content_compact_ffi(
    root_path: *const c_char,
    pattern: *const c_char,
    file_pattern: *const c_char,
    max_results: u64,
) -> PcaiByteBuffer {
    match ContentSearchConfig::from_ffi(root_path, pattern, file_pattern, max_results, 0) {
        Ok(config) => {
            let result = search_content_impl(&config);
            match pack_content_search_result(&result) {
                Ok(buffer) => buffer,
                Err(status) => PcaiByteBuffer::error(status),
            }
        }
        Err(status) => PcaiByteBuffer::error(status),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn create_test_dir() -> TempDir {
        let dir = TempDir::new().expect("failed to create temp dir");

        fs::write(dir.path().join("file1.txt"), "Hello world\nThis is a test\nHello again")
            .expect("failed to write file1.txt");
        fs::write(
            dir.path().join("file2.log"),
            "Error: something failed\nWarning: check this\nError: another failure",
        )
        .expect("failed to write file2.log");
        fs::write(dir.path().join("data.json"), r#"{"key": "value"}"#).expect("failed to write data.json");

        let subdir = dir.path().join("subdir");
        fs::create_dir(&subdir).expect("failed to create subdir");
        fs::write(subdir.join("nested.txt"), "Hello from nested").expect("failed to write nested.txt");

        dir
    }

    #[test]
    fn test_search_content_basic() {
        let dir = create_test_dir();

        let regex = Regex::new("Hello").expect("valid regex");
        let config = ContentSearchConfig {
            root_path: dir.path().to_path_buf(),
            regex,
            bytes_regex: BytesRegex::new("Hello").expect("valid bytes regex"),
            prefilter_regex: build_prefilter_regex("Hello"),
            pattern_str: "Hello".to_string(),
            file_matcher: None,
            file_pattern_str: None,
            max_results: 0,
            context_lines: 0,
        };

        let result = search_content_impl(&config);

        assert_eq!(result.status, "Success");
        assert_eq!(result.total_matches, 3); // 2 in file1.txt + 1 in nested.txt
        assert_eq!(result.files_matched, 2);
    }

    #[test]
    fn test_search_content_with_file_pattern() {
        let dir = create_test_dir();

        let regex = Regex::new("Error").expect("valid regex");
        let glob = Glob::new("*.log").expect("valid glob pattern");
        let config = ContentSearchConfig {
            root_path: dir.path().to_path_buf(),
            regex,
            bytes_regex: BytesRegex::new("Error").expect("valid bytes regex"),
            prefilter_regex: build_prefilter_regex("Error"),
            pattern_str: "Error".to_string(),
            file_matcher: Some(glob.compile_matcher()),
            file_pattern_str: Some("*.log".to_string()),
            max_results: 0,
            context_lines: 0,
        };

        let result = search_content_impl(&config);

        assert_eq!(result.status, "Success");
        assert_eq!(result.total_matches, 2); // Only from .log file
        assert_eq!(result.files_matched, 1);
    }

    #[test]
    fn test_search_content_with_context() {
        let dir = create_test_dir();

        let regex = Regex::new("test").expect("valid regex");
        let config = ContentSearchConfig {
            root_path: dir.path().to_path_buf(),
            regex,
            bytes_regex: BytesRegex::new("test").expect("valid bytes regex"),
            prefilter_regex: build_prefilter_regex("test"),
            pattern_str: "test".to_string(),
            file_matcher: None,
            file_pattern_str: None,
            max_results: 0,
            context_lines: 1,
        };

        let result = search_content_impl(&config);

        assert_eq!(result.status, "Success");
        assert_eq!(result.total_matches, 1);

        let m = &result.matches[0];
        assert_eq!(m.line, "This is a test");
        assert_eq!(m.before.len(), 1); // "Hello world"
        assert_eq!(m.after.len(), 1); // "Hello again"
    }

    #[test]
    fn test_search_content_max_results() {
        let dir = create_test_dir();

        let regex = Regex::new("Hello|Error").expect("valid regex");
        let config = ContentSearchConfig {
            root_path: dir.path().to_path_buf(),
            regex,
            bytes_regex: BytesRegex::new("Hello|Error").expect("valid bytes regex"),
            prefilter_regex: build_prefilter_regex("Hello|Error"),
            pattern_str: "Hello|Error".to_string(),
            file_matcher: None,
            file_pattern_str: None,
            max_results: 2,
            context_lines: 0,
        };

        let result = search_content_impl(&config);

        assert_eq!(result.status, "Success");
        assert!(result.matches.len() <= 2);
        assert!(result.truncated);
    }

    #[test]
    fn test_search_content_stats() {
        let dir = create_test_dir();

        let regex = Regex::new("Hello").expect("valid regex");
        let config = ContentSearchConfig {
            root_path: dir.path().to_path_buf(),
            regex,
            bytes_regex: BytesRegex::new("Hello").expect("valid bytes regex"),
            prefilter_regex: build_prefilter_regex("Hello"),
            pattern_str: "Hello".to_string(),
            file_matcher: None,
            file_pattern_str: None,
            max_results: 0,
            context_lines: 0,
        };

        let stats = search_content_stats_impl(&config);

        assert!(stats.status.is_success());
        assert_eq!(stats.total_matches, 3);
        assert_eq!(stats.files_matched, 2);
    }

    // Why: a per-user `.ignore` above the searched folder hid matching files from native content search.
    #[test]
    fn test_search_content_ignores_user_dot_ignore_files() {
        let dir = TempDir::new().expect("failed to create temp dir");
        fs::write(dir.path().join(".ignore"), "*.log\n").expect("failed to write parent .ignore");
        let logs = dir.path().join("logs");
        fs::create_dir_all(&logs).expect("failed to create logs dir");
        fs::write(logs.join(".ignore"), "*.log\n").expect("failed to write local .ignore");
        fs::write(logs.join("app.log"), "needle behind an ignore file").expect("failed to write app.log");

        let config = ContentSearchConfig {
            root_path: logs.clone(),
            regex: Regex::new("needle").expect("valid regex"),
            bytes_regex: BytesRegex::new("needle").expect("valid bytes regex"),
            prefilter_regex: build_prefilter_regex("needle"),
            pattern_str: "needle".to_string(),
            file_matcher: None,
            file_pattern_str: None,
            max_results: 0,
            context_lines: 0,
        };

        let result = search_content_impl(&config);
        assert_eq!(result.status, "Success");
        assert_eq!(result.files_matched, 1);
    }

    #[test]
    fn test_search_file_buffered_matches_streaming_parity() {
        let dir = TempDir::new().expect("failed to create temp dir");
        let file_path = dir.path().join("mixed.txt");
        let mut content = b"Hello world\r\n\nSecond Hello\nTrailing world\r\n".to_vec();
        content.extend_from_slice(b"non-utf8-\xFF\xFE-Hello\n");
        fs::write(&file_path, &content).expect("failed to write mixed.txt");

        let mut buf = Vec::with_capacity(1024);
        for pat in ["^Hello", "world$", "Hello", r"\AHello", r"Hello\z"] {
            let cfg = ContentSearchConfig {
                root_path: dir.path().to_path_buf(),
                regex: Regex::new(pat).expect("valid regex"),
                bytes_regex: BytesRegex::new(pat).expect("valid bytes regex"),
                prefilter_regex: build_prefilter_regex(pat),
                pattern_str: pat.to_string(),
                file_matcher: None,
                file_pattern_str: None,
                max_results: 0,
                context_lines: 0,
            };
            let worker = ContentSearchWorkerConfig::from_config(&cfg, true);
            let streaming = search_file_streaming(&file_path, &worker, None).expect("streaming succeeds");
            let buffered = search_file_buffered(&file_path, &worker, &mut buf, None).expect("buffered succeeds");
            assert_eq!(
                buffered.total_matches, streaming.total_matches,
                "count mismatch for {pat}"
            );
            assert_eq!(
                buffered.matches.len(),
                streaming.matches.len(),
                "len mismatch for {pat}"
            );
            for (b, s) in buffered.matches.iter().zip(streaming.matches.iter()) {
                assert_eq!(b.line_number, s.line_number, "line number mismatch for {pat}");
                assert_eq!(b.line, s.line, "line text mismatch for {pat}");
            }
        }
        assert!(build_prefilter_regex(r"\AHello").is_none());
        assert!(build_prefilter_regex(r"Hello\z").is_none());
        assert!(build_prefilter_regex(r"(?-m)^Hello").is_none());
        assert!(build_prefilter_regex(r"(?i-m)^Hello").is_none());
        assert!(build_prefilter_regex(r"(?x-m)^Hello").is_none());
        assert!(build_prefilter_regex(r"(?i-m:^Hello)").is_none());
        assert!(build_prefilter_regex(r"(?m-R)world$").is_none());
        assert!(build_prefilter_regex(r"hello$").is_none());
        assert!(build_prefilter_regex(r"(?x)( ?-m)^Hello").is_none());
        assert!(build_prefilter_regex("(?x)( # comment\n ? - i m )^Hello").is_none());
        assert!(build_prefilter_regex(r"^foo-bar").is_some());
    }

    #[test]
    fn test_search_content_inline_flags_embedded_cr_and_crlf() {
        let dir = TempDir::new().expect("failed to create temp dir");

        let inline_file = dir.path().join("inline.txt");
        fs::write(&inline_file, "first\nhello world\n").expect("write inline");

        let verbose_file = dir.path().join("verbose.txt");
        fs::write(&verbose_file, "first\nHello\n").expect("write verbose");

        let cr_file = dir.path().join("cr.txt");
        fs::write(&cr_file, "before\nfoo\rbar\nafter\n").expect("write cr");

        let crlf_file = dir.path().join("crlf.txt");
        fs::write(&crlf_file, "alpha\r\nhello\r\n").expect("write crlf");

        let make_cfg = |pat: &str, ctx: u32| ContentSearchConfig {
            root_path: dir.path().to_path_buf(),
            regex: Regex::new(pat).expect("valid regex"),
            bytes_regex: BytesRegex::new(pat).expect("valid bytes regex"),
            prefilter_regex: build_prefilter_regex(pat),
            pattern_str: pat.to_string(),
            file_matcher: None,
            file_pattern_str: None,
            max_results: 0,
            context_lines: ctx,
        };

        let inline_res = search_content_impl(&make_cfg("(?i-m)^hello", 0));
        assert_eq!(inline_res.total_matches, 3);

        let verbose_res = search_content_impl(&make_cfg("(?x)( ?-m)^Hello", 0));
        assert_eq!(verbose_res.total_matches, 1);
        assert_eq!(verbose_res.matches[0].line, "Hello");

        let dot_res = search_content_impl(&make_cfg("foo.bar", 1));
        assert_eq!(dot_res.total_matches, 1);
        assert_eq!(dot_res.matches[0].before, vec!["before"]);
        assert_eq!(dot_res.matches[0].after, vec!["after"]);

        let anchored_cr = search_content_impl(&make_cfg("^foo.*bar$", 1));
        assert_eq!(anchored_cr.total_matches, 1);

        let crlf_end = search_content_impl(&make_cfg("hello$", 0));
        assert_eq!(crlf_end.total_matches, 1);
        assert_eq!(crlf_end.matches[0].line, "hello");

        let crlf_full = search_content_impl(&make_cfg("^hello$", 0));
        assert_eq!(crlf_full.total_matches, 1);
        assert_eq!(crlf_full.matches[0].line, "hello");
    }

    #[test]
    fn test_search_content_context_skips_non_matching_siblings() {
        let dir = TempDir::new().expect("failed to create temp dir");
        fs::write(dir.path().join("miss.txt"), "unrelated line\nanother line\n").expect("write miss");
        fs::write(dir.path().join("hit.txt"), "before\nNEEDLE\nafter\n").expect("write hit");
        let cfg = ContentSearchConfig {
            root_path: dir.path().to_path_buf(),
            regex: Regex::new("NEEDLE").expect("valid regex"),
            bytes_regex: BytesRegex::new("NEEDLE").expect("valid bytes regex"),
            prefilter_regex: build_prefilter_regex("NEEDLE"),
            pattern_str: "NEEDLE".to_string(),
            file_matcher: None,
            file_pattern_str: None,
            max_results: 0,
            context_lines: 1,
        };
        let result = search_content_impl(&cfg);
        assert_eq!(result.files_scanned, 2);
        assert_eq!(result.files_matched, 1);
        assert_eq!(result.total_matches, 1);
        assert_eq!(result.matches[0].before, vec!["before"]);
        assert_eq!(result.matches[0].after, vec!["after"]);
    }

    #[test]
    fn test_search_content_exact_max_results_not_truncated() {
        let dir = TempDir::new().expect("failed to create temp dir");
        fs::write(dir.path().join("a.txt"), "HIT 1\nHIT 2\nHIT 3\n").expect("write a.txt");
        let cfg = ContentSearchConfig {
            root_path: dir.path().to_path_buf(),
            regex: Regex::new("HIT").expect("valid regex"),
            bytes_regex: BytesRegex::new("HIT").expect("valid bytes regex"),
            prefilter_regex: build_prefilter_regex("HIT"),
            pattern_str: "HIT".to_string(),
            file_matcher: None,
            file_pattern_str: None,
            max_results: 3,
            context_lines: 0,
        };
        let result = search_content_impl(&cfg);
        assert_eq!(result.matches.len(), 3);
        assert_eq!(result.total_matches, 3);
        assert!(!result.truncated);
    }

    #[test]
    fn test_search_content_single_file_early_exit_on_max_results() {
        let dir = TempDir::new().expect("failed to create temp dir");
        let body = (0..500).map(|i| format!("HIT line {i}\n")).collect::<String>();
        fs::write(dir.path().join("many.txt"), body).expect("write many.txt");
        let cfg = ContentSearchConfig {
            root_path: dir.path().to_path_buf(),
            regex: Regex::new("HIT").expect("valid regex"),
            bytes_regex: BytesRegex::new("HIT").expect("valid bytes regex"),
            prefilter_regex: build_prefilter_regex("HIT"),
            pattern_str: "HIT".to_string(),
            file_matcher: None,
            file_pattern_str: None,
            max_results: 5,
            context_lines: 0,
        };
        let result = search_content_impl(&cfg);
        assert_eq!(result.matches.len(), 5);
        assert!(result.truncated);
        assert!(
            result.total_matches <= 6,
            "expected early exit at max_results + 1 sentinel, got {}",
            result.total_matches
        );
    }

    #[test]
    fn test_search_content_multi_file_max_results_truncated() {
        let dir = TempDir::new().expect("failed to create temp dir");
        for i in 0..10 {
            fs::write(dir.path().join(format!("f{i}.txt")), "HIT a\nHIT b\nHIT c\n").expect("write file");
        }
        let cfg = ContentSearchConfig {
            root_path: dir.path().to_path_buf(),
            regex: Regex::new("HIT").expect("valid regex"),
            bytes_regex: BytesRegex::new("HIT").expect("valid bytes regex"),
            prefilter_regex: build_prefilter_regex("HIT"),
            pattern_str: "HIT".to_string(),
            file_matcher: None,
            file_pattern_str: None,
            max_results: 5,
            context_lines: 0,
        };
        let result = search_content_impl(&cfg);
        assert_eq!(result.matches.len(), 5);
        assert!(result.truncated);
    }

    #[test]
    fn test_search_content_exact_first_file_then_second_file_sets_truncated() {
        let dir = TempDir::new().expect("failed to create temp dir");
        fs::write(dir.path().join("a.txt"), "HIT 1\nHIT 2\nHIT 3\n").expect("write a.txt");
        fs::write(dir.path().join("b.txt"), "HIT 4\n").expect("write b.txt");
        let cfg = ContentSearchConfig {
            root_path: dir.path().to_path_buf(),
            regex: Regex::new("HIT").expect("valid regex"),
            bytes_regex: BytesRegex::new("HIT").expect("valid bytes regex"),
            prefilter_regex: build_prefilter_regex("HIT"),
            pattern_str: "HIT".to_string(),
            file_matcher: None,
            file_pattern_str: None,
            max_results: 3,
            context_lines: 0,
        };
        for run in 0..8 {
            let result = search_content_impl(&cfg);
            assert_eq!(result.matches.len(), 3, "run {run}: expected 3 matches");
            assert!(
                result.truncated,
                "run {run}: expected truncated=true when a later file contains an overflow match"
            );
        }
    }

    #[test]
    fn compact_content_layout_and_encoding_match_repr_c() {
        assert_eq!(std::mem::size_of::<PcaiStatus>(), 4);
        assert_eq!(std::mem::size_of::<ContentSearchCompactHeader>(), 64);
        assert_eq!(std::mem::size_of::<ContentSearchCompactEntry>(), 24);
        assert_eq!(std::mem::offset_of!(ContentSearchCompactHeader, truncated), 56);
        assert_eq!(std::mem::offset_of!(ContentSearchCompactEntry, line_number), 16);

        let header = ContentSearchCompactHeader {
            status: PcaiStatus::Success,
            reserved: 0x0102_0304,
            files_scanned: 10,
            files_matched: 3,
            total_matches: 7,
            elapsed_ms: 42,
            entry_count: 2,
            string_bytes: 128,
            truncated: 1,
            _padding: [0; 7],
        };
        let mut hbytes = Vec::new();
        append_compact_content_header(&mut hbytes, &header);
        assert_eq!(hbytes.len(), 64);
        assert_eq!(&hbytes[0..4], &(PcaiStatus::Success as u32).to_ne_bytes());
        assert_eq!(&hbytes[4..8], &0x0102_0304_u32.to_ne_bytes());
        assert_eq!(&hbytes[8..16], &10_u64.to_ne_bytes());
        assert_eq!(&hbytes[48..56], &128_u64.to_ne_bytes());
        assert_eq!(hbytes[56], 1);
        assert_eq!(&hbytes[57..64], &[0_u8; 7]);

        let entry = ContentSearchCompactEntry {
            path_offset: 1,
            path_length: 2,
            line_offset: 3,
            line_length: 4,
            line_number: 0x1122_3344_5566_7788,
        };
        let mut ebytes = Vec::new();
        append_compact_content_entry(&mut ebytes, &entry);
        assert_eq!(ebytes.len(), 24);
        assert_eq!(&ebytes[0..4], &1_u32.to_ne_bytes());
        assert_eq!(&ebytes[12..16], &4_u32.to_ne_bytes());
        assert_eq!(&ebytes[16..24], &0x1122_3344_5566_7788_u64.to_ne_bytes());
    }
}
