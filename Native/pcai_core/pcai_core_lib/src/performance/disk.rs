//! Disk Usage Analysis
//!
//! Parallel directory traversal for calculating disk usage with top-N breakdown.

use crate::string::{bytes_to_buffer, PcaiByteBuffer};
use crate::PcaiStatus;
use parking_lot::Mutex;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// FFI-safe disk usage statistics
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DiskUsageStats {
    pub status: PcaiStatus,
    pub total_size_bytes: u64,
    pub total_files: u64,
    pub total_dirs: u64,
    pub elapsed_ms: u64,
}

impl DiskUsageStats {
    pub fn error(status: PcaiStatus) -> Self {
        Self {
            status,
            total_size_bytes: 0,
            total_files: 0,
            total_dirs: 0,
            elapsed_ms: 0,
        }
    }
}

impl Default for DiskUsageStats {
    fn default() -> Self {
        Self {
            status: PcaiStatus::Success,
            total_size_bytes: 0,
            total_files: 0,
            total_dirs: 0,
            elapsed_ms: 0,
        }
    }
}

/// Directory usage entry for top-N breakdown
#[derive(Debug, Clone, Serialize)]
pub struct DirUsageEntry {
    pub path: String,
    pub size_bytes: u64,
    pub file_count: u64,
    pub size_formatted: String,
}

/// JSON output structure for disk usage
#[derive(Debug, Serialize)]
pub struct DiskUsageJson {
    pub status: String,
    pub root_path: String,
    pub total_size_bytes: u64,
    pub total_files: u64,
    pub total_dirs: u64,
    pub elapsed_ms: u64,
    pub top_entries: Vec<DirUsageEntry>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DiskUsageCompactHeader {
    pub status: PcaiStatus,
    pub reserved: u32,
    pub total_size_bytes: u64,
    pub total_files: u64,
    pub total_dirs: u64,
    pub elapsed_ms: u64,
    pub root_path_offset: u32,
    pub root_path_length: u32,
    pub entry_count: u64,
    pub string_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DiskUsageCompactEntry {
    pub path_offset: u32,
    pub path_length: u32,
    pub size_bytes: u64,
    pub file_count: u64,
}

/// Format bytes as human-readable string
fn format_bytes(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = KB * 1024;
    const GB: u64 = MB * 1024;
    const TB: u64 = GB * 1024;

    if bytes >= TB {
        format!("{:.2} TB", bytes as f64 / TB as f64)
    } else if bytes >= GB {
        format!("{:.2} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.2} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.2} KB", bytes as f64 / KB as f64)
    } else {
        format!("{} B", bytes)
    }
}

fn append_compact_disk_header(target: &mut Vec<u8>, header: &DiskUsageCompactHeader) {
    // Explicit field encoding matches the 64-byte repr(C) wire layout without
    // casting struct references to raw byte slices.
    target.extend_from_slice(&(header.status as u32).to_ne_bytes());
    target.extend_from_slice(&header.reserved.to_ne_bytes());
    for value in [
        header.total_size_bytes,
        header.total_files,
        header.total_dirs,
        header.elapsed_ms,
    ] {
        target.extend_from_slice(&value.to_ne_bytes());
    }
    target.extend_from_slice(&header.root_path_offset.to_ne_bytes());
    target.extend_from_slice(&header.root_path_length.to_ne_bytes());
    target.extend_from_slice(&header.entry_count.to_ne_bytes());
    target.extend_from_slice(&header.string_bytes.to_ne_bytes());
}

fn append_compact_disk_entry(target: &mut Vec<u8>, entry: &DiskUsageCompactEntry) {
    // Explicit field encoding matches the 24-byte repr(C) wire layout without
    // casting struct slices to raw byte slices.
    target.extend_from_slice(&entry.path_offset.to_ne_bytes());
    target.extend_from_slice(&entry.path_length.to_ne_bytes());
    target.extend_from_slice(&entry.size_bytes.to_ne_bytes());
    target.extend_from_slice(&entry.file_count.to_ne_bytes());
}

fn usize_to_u32(value: usize) -> Result<u32, PcaiStatus> {
    u32::try_from(value).ok().ok_or(PcaiStatus::OutOfMemory)
}

fn append_string(string_data: &mut Vec<u8>, value: &str) -> Result<(u32, u32), PcaiStatus> {
    let bytes = value.as_bytes();
    let offset = usize_to_u32(string_data.len())?;
    string_data.extend_from_slice(bytes);
    let length = usize_to_u32(bytes.len())?;
    Ok((offset, length))
}

pub fn pack_disk_usage_compact(
    root_path: &str,
    stats: &DiskUsageStats,
    entries: &[DirUsageEntry],
) -> Result<PcaiByteBuffer, PcaiStatus> {
    let mut string_data = Vec::new();
    let (root_path_offset, root_path_length) = append_string(&mut string_data, root_path)?;
    let mut compact_entries = Vec::with_capacity(entries.len());

    for entry in entries {
        let (path_offset, path_length) = append_string(&mut string_data, &entry.path)?;
        compact_entries.push(DiskUsageCompactEntry {
            path_offset,
            path_length,
            size_bytes: entry.size_bytes,
            file_count: entry.file_count,
        });
    }

    let header = DiskUsageCompactHeader {
        status: stats.status,
        reserved: 0,
        total_size_bytes: stats.total_size_bytes,
        total_files: stats.total_files,
        total_dirs: stats.total_dirs,
        elapsed_ms: stats.elapsed_ms,
        root_path_offset,
        root_path_length,
        entry_count: compact_entries.len() as u64,
        string_bytes: string_data.len() as u64,
    };

    let mut packed = Vec::with_capacity(
        std::mem::size_of::<DiskUsageCompactHeader>()
            + (compact_entries.len() * std::mem::size_of::<DiskUsageCompactEntry>())
            + string_data.len(),
    );
    append_compact_disk_header(&mut packed, &header);
    for entry in &compact_entries {
        append_compact_disk_entry(&mut packed, entry);
    }
    packed.extend_from_slice(&string_data);
    Ok(bytes_to_buffer(packed))
}

/// Calculate directory size recursively (single directory)
fn calculate_dir_size(path: &Path) -> (u64, u64) {
    let mut size = 0u64;
    let mut count = 0u64;

    for entry in crate::fs::bounded_walk(path).into_iter().filter_map(|e| e.ok()) {
        if entry.file_type().is_file() {
            if let Ok(metadata) = entry.metadata() {
                size += metadata.len();
                count += 1;
            }
        }
    }

    (size, count)
}

/// Get disk usage statistics with top-N largest directories
pub fn get_disk_usage(root_path: &str, top_n: usize) -> io::Result<(DiskUsageStats, Vec<DirUsageEntry>)> {
    let root = Path::new(root_path);
    if !root.exists() {
        return Err(io::Error::new(io::ErrorKind::NotFound, "path not found"));
    }

    if !root.is_dir() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "path is not a directory"));
    }

    // Collect immediate subdirectories
    let subdirs: Vec<_> = fs::read_dir(root)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_dir())
        .map(|e| e.path())
        .collect();

    // Atomic counters for totals
    let total_size = AtomicU64::new(0);
    let total_files = AtomicU64::new(0);
    let total_dirs = AtomicU64::new(subdirs.len() as u64);

    // Thread-safe map for directory sizes
    let dir_sizes: Arc<Mutex<HashMap<String, (u64, u64)>>> = Arc::new(Mutex::new(HashMap::new()));

    // Process subdirectories in parallel
    subdirs.par_iter().for_each(|subdir| {
        let (size, count) = calculate_dir_size(subdir);
        total_size.fetch_add(size, Ordering::Relaxed);
        total_files.fetch_add(count, Ordering::Relaxed);

        let mut sizes = dir_sizes.lock();
        sizes.insert(subdir.to_string_lossy().to_string(), (size, count));
    });

    // Also count files directly in root
    let root_files: Vec<_> = fs::read_dir(root)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file())
        .collect();

    for entry in &root_files {
        if let Ok(metadata) = entry.metadata() {
            total_size.fetch_add(metadata.len(), Ordering::Relaxed);
            total_files.fetch_add(1, Ordering::Relaxed);
        }
    }

    // Build stats
    let stats = DiskUsageStats {
        status: PcaiStatus::Success,
        total_size_bytes: total_size.load(Ordering::Relaxed),
        total_files: total_files.load(Ordering::Relaxed),
        total_dirs: total_dirs.load(Ordering::Relaxed),
        elapsed_ms: 0,
    };

    // Get top-N entries sorted by size
    let sizes = dir_sizes.lock();
    let mut entries: Vec<_> = sizes
        .iter()
        .map(|(path, (size, count))| DirUsageEntry {
            path: path.clone(),
            size_bytes: *size,
            file_count: *count,
            size_formatted: format_bytes(*size),
        })
        .collect();

    entries.sort_by_key(|e| std::cmp::Reverse(e.size_bytes));
    entries.truncate(top_n);

    Ok((stats, entries))
}

/// Get disk space information for all drives.
///
/// # Errors
///
/// Returns the [`PcaiStatus`] mapped from the sysinfo error when the disk list
/// cannot be created (`Disks::new_with_refreshed_list` is fallible since sysinfo 0.40).
pub fn get_disk_space() -> Result<Vec<DriveInfo>, PcaiStatus> {
    use sysinfo::Disks;

    let disks = Disks::new_with_refreshed_list()?;
    Ok(disks
        .iter()
        .map(|disk| DriveInfo {
            name: disk.name().to_string_lossy().to_string(),
            mount_point: disk.mount_point().to_string_lossy().to_string(),
            file_system: disk.file_system().to_string_lossy().to_string(),
            total_bytes: disk.total_space(),
            available_bytes: disk.available_space(),
            used_bytes: disk.total_space().saturating_sub(disk.available_space()),
            is_removable: disk.is_removable(),
        })
        .collect())
}

/// Drive information structure
#[derive(Debug, Clone, Serialize)]
pub struct DriveInfo {
    pub name: String,
    pub mount_point: String,
    pub file_system: String,
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub used_bytes: u64,
    pub is_removable: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use tempfile::TempDir;

    #[test]
    fn test_format_bytes() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1024), "1.00 KB");
        assert_eq!(format_bytes(1536), "1.50 KB");
        assert_eq!(format_bytes(1048576), "1.00 MB");
        assert_eq!(format_bytes(1073741824), "1.00 GB");
    }

    #[test]
    fn test_disk_usage_basic() {
        let temp_dir = TempDir::new().expect("failed to create temp dir");
        let temp_path = temp_dir.path();

        // Create some test files
        let mut file1 = File::create(temp_path.join("file1.txt")).expect("failed to create file1.txt");
        file1.write_all(b"Hello, World!").expect("failed to write file1.txt");

        let mut file2 = File::create(temp_path.join("file2.txt")).expect("failed to create file2.txt");
        file2
            .write_all(b"Test content here")
            .expect("failed to write file2.txt");

        // Create a subdirectory with a file
        let subdir = temp_path.join("subdir");
        fs::create_dir(&subdir).expect("failed to create subdir");
        let mut file3 = File::create(subdir.join("file3.txt")).expect("failed to create file3.txt");
        file3
            .write_all(b"Subdirectory content")
            .expect("failed to write file3.txt");

        let result = get_disk_usage(temp_path.to_str().expect("temp path is valid UTF-8"), 10);
        assert!(result.is_ok());

        let (stats, entries) = result.expect("get_disk_usage succeeded");
        assert_eq!(stats.status, PcaiStatus::Success);
        assert!(stats.total_files >= 3);
        assert!(stats.total_size_bytes > 0);
        assert_eq!(entries.len(), 1); // Only one subdir
    }

    #[test]
    fn test_disk_usage_nonexistent() {
        let result = get_disk_usage("C:\\nonexistent\\path\\xyz", 10);
        assert!(result.is_err());
    }

    /// Covers the sysinfo 0.40 port: the disk list is now built by a fallible
    /// constructor, so success must still yield a consistent, non-empty drive table.
    #[test]
    fn test_get_disk_space() {
        let drives = get_disk_space().expect("disk list builds on a supported host");
        assert!(!drives.is_empty());

        for drive in &drives {
            assert!(drive.total_bytes >= drive.available_bytes);
            assert_eq!(
                drive.used_bytes,
                drive.total_bytes.saturating_sub(drive.available_bytes)
            );
        }
    }

    // Why the tests below exist: `calculate_dir_size` walks with `walkdir` (`follow_links(false)`) and drops every
    // walk error, so the totals it reports depend on how the crate reports links and unreadable entries. Each
    // test names the wrong number a change would produce.
    mod walk {
        use super::*;
        use crate::fs::walk_fixtures::{dir_symlink, file_symlink, make_unreadable, ready};

        fn put(path: &Path, len: usize) {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).expect("create parent directory");
            }
            fs::write(path, vec![b'x'; len]).expect("write fixture file");
        }

        /// Protects calculate_dir_size against silently dropping deep files on descriptor exhaustion.
        /// Linux sh limits only the child test process. A success marker proves it actually ran.
        #[cfg(target_os = "linux")]
        #[test]
        fn deep_walk_counts_all_files_with_32_descriptors() {
            const CHILD: &str = "PCAI_LOW_FD_WALK_CHILD";
            if std::env::var_os(CHILD).is_some() {
                let tmp = TempDir::new().expect("temp dir");
                let mut deep = tmp.path().to_path_buf();
                for _ in 0..96 {
                    deep.push("x");
                    put(&deep.join("leaf"), 1);
                }
                assert_eq!(calculate_dir_size(tmp.path()), (96, 96));
                println!("counted 96 deep files");
                return;
            }

            let out = std::process::Command::new("sh")
                .args([
                    "-c",
                    r#"ulimit -n 32 && exec "$1" deep_walk_counts_all_files_with_32_descriptors --nocapture"#,
                    "sh",
                ])
                .arg(std::env::current_exe().expect("unit test binary"))
                .env(CHILD, "1")
                .output()
                .expect("start a low-descriptor child");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && stdout.contains("counted 96 deep files"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }

        /// Wrong number if this changes: files or bytes missing, or directories counted as files.
        #[test]
        fn counts_every_file_at_every_depth_and_no_directories() {
            let tmp = TempDir::new().expect("temp dir");
            put(&tmp.path().join("a.bin"), 10);
            put(&tmp.path().join("sub/b.bin"), 200);
            put(&tmp.path().join("sub/deep/c.bin"), 3000);
            fs::create_dir_all(tmp.path().join("empty")).expect("empty directory");

            assert_eq!(calculate_dir_size(tmp.path()), (3210, 3));
            // Totals are sums, so the order the walk yields entries in must not matter: a second call agrees.
            assert_eq!(calculate_dir_size(tmp.path()), (3210, 3));
        }

        /// Wrong number if this changes: a link counts its target's size twice, or the link's own bytes.
        #[test]
        fn a_file_symlink_is_not_counted() {
            let tmp = TempDir::new().expect("temp dir");
            put(&tmp.path().join("outside.bin"), 5000);
            let root = tmp.path().join("root");
            put(&root.join("real.bin"), 100);
            if ready(
                file_symlink(&tmp.path().join("outside.bin"), &root.join("link.bin")),
                "a_file_symlink",
            )
            .is_none()
            {
                return;
            }

            assert_eq!(calculate_dir_size(&root), (100, 1));
        }

        /// Wrong number if this changes: the size of another directory tree is added to this one.
        #[test]
        fn a_directory_symlink_is_not_descended() {
            let tmp = TempDir::new().expect("temp dir");
            put(&tmp.path().join("outside/big.bin"), 9000);
            let root = tmp.path().join("root");
            put(&root.join("real.bin"), 100);
            if ready(
                dir_symlink(&tmp.path().join("outside"), &root.join("link")),
                "a_directory_symlink",
            )
            .is_none()
            {
                return;
            }

            assert_eq!(calculate_dir_size(&root), (100, 1));
        }

        /// Wrong number if this changes: a link to an ancestor loops, or counts the same files again.
        #[test]
        fn a_symlink_loop_terminates_and_counts_each_file_once() {
            let tmp = TempDir::new().expect("temp dir");
            let root = tmp.path().join("root");
            put(&root.join("sub/real.bin"), 100);
            if ready(dir_symlink(&root, &root.join("sub/back")), "a_symlink_loop").is_none() {
                return;
            }

            assert_eq!(calculate_dir_size(&root), (100, 1));
        }

        #[cfg(windows)]
        #[test]
        fn a_junction_is_not_descended() {
            use crate::fs::walk_fixtures::junction;
            let tmp = TempDir::new().expect("temp dir");
            put(&tmp.path().join("outside/big.bin"), 9000);
            let root = tmp.path().join("root");
            put(&root.join("real.bin"), 100);
            if ready(
                junction(&tmp.path().join("outside"), &root.join("junction")),
                "a_junction",
            )
            .is_none()
            {
                return;
            }

            assert_eq!(calculate_dir_size(&root), (100, 1));
        }

        /// The root may itself be a link. Wrong number if a release stops following it: zero files, silently.
        #[test]
        fn a_root_that_is_a_directory_symlink_is_walked() {
            let tmp = TempDir::new().expect("temp dir");
            put(&tmp.path().join("real/a.bin"), 100);
            put(&tmp.path().join("real/sub/b.bin"), 20);
            let link = tmp.path().join("link");
            if ready(
                dir_symlink(&tmp.path().join("real"), &link),
                "a_root_that_is_a_directory_symlink",
            )
            .is_none()
            {
                return;
            }

            assert_eq!(calculate_dir_size(&link), (120, 2));
        }

        /// The error is dropped today, so an unreadable directory contributes nothing and does not stop its
        /// readable siblings. Wrong number if this changes: the walk aborts early, or the total drops to zero.
        #[test]
        fn an_unreadable_directory_contributes_nothing_and_stops_nothing() {
            let tmp = TempDir::new().expect("temp dir");
            let root = tmp.path().join("root");
            put(&root.join("a_first.bin"), 10);
            put(&root.join("open/b.bin"), 200);
            put(&root.join("z_last.bin"), 3000);
            put(&root.join("locked/hidden.bin"), 40000);
            let Some(locked_guard) = ready(make_unreadable(&root.join("locked")), "an_unreadable_directory") else {
                return;
            };

            assert_eq!(calculate_dir_size(&root), (3210, 3));
            drop(locked_guard);
        }

        /// A root that does not exist yields no entries, not a panic: the total is zero.
        #[test]
        fn a_missing_root_counts_nothing() {
            let tmp = TempDir::new().expect("temp dir");
            assert_eq!(calculate_dir_size(&tmp.path().join("missing")), (0, 0));
        }

        /// Wrong number if this changes: files below a path longer than the classic Windows limit (260
        /// characters) drop out of the walk. The root is canonicalised, which gives the `\\?\` form on Windows.
        #[test]
        fn files_below_a_path_longer_than_max_path_are_counted() {
            let tmp = TempDir::new().expect("temp dir");
            let root = tmp.path().canonicalize().expect("canonical root");
            let mut deep = root.clone();
            for _ in 0..8 {
                deep.push("d".repeat(40));
            }
            assert!(deep.as_os_str().len() > 300, "the fixture must exceed MAX_PATH");
            put(&deep.join("far.bin"), 700);
            put(&root.join("near.bin"), 5);

            assert_eq!(calculate_dir_size(&root), (705, 2));
        }
    }

    #[test]
    fn compact_disk_layout_and_encoding_match_repr_c() {
        assert_eq!(std::mem::size_of::<PcaiStatus>(), 4);
        assert_eq!(std::mem::size_of::<DiskUsageCompactHeader>(), 64);
        assert_eq!(std::mem::size_of::<DiskUsageCompactEntry>(), 24);
        assert_eq!(std::mem::offset_of!(DiskUsageCompactHeader, root_path_offset), 40);
        assert_eq!(std::mem::offset_of!(DiskUsageCompactEntry, size_bytes), 8);

        let header = DiskUsageCompactHeader {
            status: PcaiStatus::Success,
            reserved: 7,
            total_size_bytes: 9999,
            total_files: 12,
            total_dirs: 4,
            elapsed_ms: 15,
            root_path_offset: 0,
            root_path_length: 8,
            entry_count: 3,
            string_bytes: 64,
        };
        let mut hbytes = Vec::new();
        append_compact_disk_header(&mut hbytes, &header);
        assert_eq!(hbytes.len(), 64);
        assert_eq!(&hbytes[0..4], &(PcaiStatus::Success as u32).to_ne_bytes());
        assert_eq!(&hbytes[4..8], &7_u32.to_ne_bytes());
        assert_eq!(&hbytes[8..16], &9999_u64.to_ne_bytes());
        assert_eq!(&hbytes[40..44], &0_u32.to_ne_bytes());
        assert_eq!(&hbytes[44..48], &8_u32.to_ne_bytes());
        assert_eq!(&hbytes[56..64], &64_u64.to_ne_bytes());

        let entry = DiskUsageCompactEntry {
            path_offset: 8,
            path_length: 5,
            size_bytes: 2048,
            file_count: 6,
        };
        let mut ebytes = Vec::new();
        append_compact_disk_entry(&mut ebytes, &entry);
        assert_eq!(ebytes.len(), 24);
        assert_eq!(&ebytes[0..4], &8_u32.to_ne_bytes());
        assert_eq!(&ebytes[4..8], &5_u32.to_ne_bytes());
        assert_eq!(&ebytes[8..16], &2048_u64.to_ne_bytes());
        assert_eq!(&ebytes[16..24], &6_u64.to_ne_bytes());
    }
}
