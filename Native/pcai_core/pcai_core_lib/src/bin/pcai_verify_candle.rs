//! Verify published Candle sources and reviewed ZIP 9 backports without network access.
//!
//! Standalone Rust equivalent of `Tools/verify_candle_vendor.py`, keeping the same
//! CLI surface (`--vendor <PATH>`), JSON stdout schema, and exit codes.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;

use serde::Deserialize;
use sha2::{Digest, Sha256};

const PUBLISHED: &[(&str, &str)] = &[
    (
        "0.9.2",
        "c15b675b80d994b2eadb20a4bbe434eabeb454eac3ee5e2b4cf6f147ee9be091",
    ),
    (
        "0.10.2",
        "6bd9895436c1ba5dc1037a19935d084b838db066ff4e15ef7dded020b7c12a4a",
    ),
    (
        "0.11.0",
        "5ecb245093b0f791b89d3420c3df9c6d49c60ab63ba54db896bf8a3baf486706",
    ),
];

const ERF_PATH: &str = "src/cpu/erf.rs";
const ERF_IMPORT: &[u8] = b"use std::f64;\n";
const ERF_ANCHOR: &[u8] = b"\n/// `erf` calculates the error function at `x`.";
const ERF_UPSTREAM: &[(&str, &str)] = &[
    (
        "0.9.2",
        "e9d7e063b6e1b3af2b785b4b26ea038e512608a380edbb0d65d0253f0f70dbdc",
    ),
    (
        "0.10.2",
        "e9d7e063b6e1b3af2b785b4b26ea038e512608a380edbb0d65d0253f0f70dbdc",
    ),
    (
        "0.11.0",
        "e034235ab4045d75ff82f2c5ff4ca446a6a4b6f4f983e4ae5055e93a38eb3ed3",
    ),
];

const CHANGED: &[&str] = &["Cargo.toml", "src/npy.rs", "src/pickle.rs", ERF_PATH];

#[derive(Debug, Deserialize)]
struct ProvenanceManifest {
    schema_version: u64,
    packages: Vec<PackageEntry>,
}

#[derive(Debug, Deserialize)]
struct PackageEntry {
    package: String,
    version: String,
    crate_sha256: String,
    files: Vec<FileEntry>,
    modified_paths: Vec<String>,
    omitted: Vec<OmittedEntry>,
    patch_path: String,
    patch_sha256: String,
}

#[derive(Debug, Deserialize)]
struct FileEntry {
    path: String,
    sha256: String,
    upstream_sha256: String,
}

#[derive(Debug, Deserialize)]
struct OmittedEntry {
    path: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn is_lower_hex_64(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_reparse_point(_meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        (_meta.file_attributes() & 0x400) != 0
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn check_no_link(path: &Path) -> Result<fs::Metadata, String> {
    let meta = fs::symlink_metadata(path).map_err(|err| format!("Failed to stat {}: {err}", path.display()))?;
    if meta.file_type().is_symlink() || is_reparse_point(&meta) {
        return Err(format!("Linked source path: {}", path.display()));
    }
    Ok(meta)
}

fn check_regular_file(path: &Path) -> Result<(), String> {
    let mut current = path;
    loop {
        let meta = check_no_link(current)?;
        if current == path && !meta.is_file() {
            return Err(format!("Expected regular file: {}", path.display()));
        }
        match current.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => current = parent,
            _ => break,
        }
    }
    Ok(())
}

fn validate_relative(value: &str) -> Result<&str, String> {
    if value.is_empty()
        || value.starts_with('/')
        || value.contains('\\')
        || value.contains(':')
        || value
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
    {
        return Err(format!("Nonlocal manifest path: {value:?}"));
    }
    Ok(value)
}

fn digest_file(path: &Path) -> Result<String, String> {
    check_regular_file(path)?;
    let bytes = fs::read(path).map_err(|err| format!("Failed to read {}: {err}", path.display()))?;
    Ok(sha256_hex(&bytes))
}

fn count_subslice(haystack: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() || haystack.len() < needle.len() {
        return 0;
    }
    let mut count = 0;
    let mut offset = 0;
    while offset + needle.len() <= haystack.len() {
        if let Some(pos) = haystack[offset..]
            .windows(needle.len())
            .position(|window| window == needle)
        {
            count += 1;
            offset += pos + needle.len();
        } else {
            break;
        }
    }
    count
}

fn verify_erf(source: &[u8], version: &str, upstream_hash: &str) -> Result<(), String> {
    let expected_upstream = ERF_UPSTREAM
        .iter()
        .find(|(ver, _)| *ver == version)
        .map(|(_, hash)| *hash)
        .ok_or_else(|| format!("Unexpected upstream erf.rs hash for Candle {version}"))?;
    if upstream_hash != expected_upstream {
        return Err(format!("Unexpected upstream erf.rs hash for Candle {version}"));
    }
    if count_subslice(source, ERF_IMPORT) > 0 || count_subslice(source, ERF_ANCHOR) != 1 {
        return Err(format!("Candle {version} erf.rs must remove only the legacy import"));
    }
    let pos = source
        .windows(ERF_ANCHOR.len())
        .position(|window| window == ERF_ANCHOR)
        .ok_or_else(|| format!("Candle {version} erf.rs must remove only the legacy import"))?;
    let mut restored = Vec::with_capacity(source.len() + ERF_IMPORT.len());
    restored.extend_from_slice(&source[..pos]);
    restored.extend_from_slice(ERF_IMPORT);
    restored.extend_from_slice(&source[pos..]);
    if sha256_hex(&restored) != upstream_hash {
        return Err(format!("Candle {version} erf.rs must remove only the legacy import"));
    }
    Ok(())
}

fn collect_actual_files(root: &Path, current: &Path, actual: &mut BTreeSet<String>) -> Result<(), String> {
    let entries =
        fs::read_dir(current).map_err(|err| format!("Failed to read directory {}: {err}", current.display()))?;
    for entry in entries {
        let entry = entry.map_err(|err| format!("Failed to read directory entry: {err}"))?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).map_err(|err| format!("Failed to stat {}: {err}", path.display()))?;
        if meta.file_type().is_symlink() || is_reparse_point(&meta) {
            return Err(format!("Linked vendor member: {}", path.display()));
        }
        if meta.is_dir() {
            collect_actual_files(root, &path, actual)?;
        } else {
            check_regular_file(&path)?;
            let rel = path
                .strip_prefix(root)
                .map_err(|err| format!("Failed to compute relative path: {err}"))?;
            let mut parts = Vec::new();
            for component in rel.components() {
                match component {
                    Component::Normal(name) => {
                        let s = name
                            .to_str()
                            .ok_or_else(|| format!("Non-UTF-8 path: {}", path.display()))?;
                        parts.push(s);
                    }
                    _ => return Err(format!("Unexpected path component in {}", path.display())),
                }
            }
            actual.insert(parts.join("/"));
        }
    }
    Ok(())
}

fn join_posix(root: &Path, rel: &str) -> PathBuf {
    let mut path = root.to_path_buf();
    for part in rel.split('/') {
        path.push(part);
    }
    path
}

fn verify(vendor: &Path) -> Result<(usize, usize, usize), String> {
    let manifest_path = vendor.join("candle-core-provenance.json");
    check_regular_file(&manifest_path)?;
    let raw = fs::read_to_string(&manifest_path)
        .map_err(|err| format!("Failed to read manifest {}: {err}", manifest_path.display()))?;
    let data: ProvenanceManifest =
        serde_json::from_str(&raw).map_err(|err| format!("Invalid provenance JSON: {err}"))?;

    if data.schema_version != 1 || data.packages.len() != PUBLISHED.len() {
        return Err("Unexpected provenance schema/package count".to_string());
    }

    let published_map: BTreeMap<&str, &str> = PUBLISHED.iter().copied().collect();
    let changed_expected: BTreeSet<&str> = CHANGED.iter().copied().collect();
    let mut seen_versions: BTreeSet<String> = BTreeSet::new();
    let mut total_files = 0usize;

    for package in &data.packages {
        let version = package.version.as_str();
        let expected_crate_sha = published_map.get(version).copied();
        if package.package != "candle-core"
            || seen_versions.contains(version)
            || expected_crate_sha != Some(package.crate_sha256.as_str())
        {
            return Err("Published crate identity mismatch".to_string());
        }
        seen_versions.insert(version.to_string());

        let pkg_root = vendor.join(format!("candle-core-{version}"));
        let mut expected_files: BTreeSet<String> = BTreeSet::new();
        let mut changed_files: BTreeSet<String> = BTreeSet::new();

        for row in &package.files {
            let name = validate_relative(&row.path)?;
            if expected_files.contains(name) || name == "Cargo.lock" {
                return Err("Duplicate file or non-authoritative library lock".to_string());
            }
            expected_files.insert(name.to_string());

            if !is_lower_hex_64(&row.sha256) || !is_lower_hex_64(&row.upstream_sha256) {
                return Err("Invalid source hash".to_string());
            }

            let file_path = join_posix(&pkg_root, name);
            if digest_file(&file_path)? != row.sha256 {
                return Err(format!("Source bytes differ: {}", file_path.display()));
            }
            if name == ERF_PATH {
                let bytes =
                    fs::read(&file_path).map_err(|err| format!("Failed to read {}: {err}", file_path.display()))?;
                verify_erf(&bytes, version, &row.upstream_sha256)?;
            }
            if row.sha256 != row.upstream_sha256 {
                changed_files.insert(name.to_string());
            }
        }

        let changed_refs: BTreeSet<&str> = changed_files.iter().map(String::as_str).collect();
        let modified_refs: BTreeSet<&str> = package.modified_paths.iter().map(String::as_str).collect();
        if changed_refs != changed_expected || modified_refs != changed_expected {
            return Err("Backport exceeds the four reviewed source files".to_string());
        }

        if package.omitted.len() != 1 || package.omitted[0].path != "Cargo.lock" {
            return Err("Unexpected published-source omission".to_string());
        }

        let mut actual_files: BTreeSet<String> = BTreeSet::new();
        collect_actual_files(&pkg_root, &pkg_root, &mut actual_files)?;
        if actual_files != expected_files {
            let diff: Vec<&String> = actual_files.symmetric_difference(&expected_files).collect();
            return Err(format!("Unexpected/missing package files: {diff:?}"));
        }

        let patch_rel = validate_relative(&package.patch_path)?;
        let expected_patch_rel = format!("patches/candle-core-{version}-zip9.patch");
        if patch_rel != expected_patch_rel {
            return Err("Unexpected patch receipt path".to_string());
        }
        let patch_path = join_posix(vendor, patch_rel);
        if digest_file(&patch_path)? != package.patch_sha256 {
            return Err("Backport patch bytes differ".to_string());
        }

        total_files += expected_files.len();
    }

    Ok((seen_versions.len(), total_files, CHANGED.len() * seen_versions.len()))
}

fn default_vendor_path() -> Result<PathBuf, String> {
    let cwd = env::current_dir().map_err(|err| format!("Failed to get current directory: {err}"))?;
    let mut current = cwd.as_path();
    loop {
        let candidate = current.join("vendor");
        if candidate.join("candle-core-provenance.json").is_file() {
            return Ok(candidate);
        }
        match current.parent() {
            Some(parent) => current = parent,
            None => return Ok(cwd.join("vendor")),
        }
    }
}

fn parse_args() -> Result<Option<PathBuf>, (ExitCode, String)> {
    let mut args = env::args_os().skip(1);
    let mut vendor: Option<PathBuf> = None;

    while let Some(arg) = args.next() {
        let text = arg.to_string_lossy();
        match text.as_ref() {
            "-h" | "--help" => {
                println!(
                    "Usage: pcai-verify-candle [--vendor <PATH>]\n\nVerify published Candle sources and reviewed vendor patches without network access."
                );
                return Ok(None);
            }
            "--vendor" => {
                let value = args.next().ok_or_else(|| {
                    (
                        ExitCode::from(2),
                        "error: --vendor requires a path argument".to_string(),
                    )
                })?;
                vendor = Some(PathBuf::from(value));
            }
            other if other.starts_with("--vendor=") => {
                let value = &other["--vendor=".len()..];
                if value.is_empty() {
                    return Err((
                        ExitCode::from(2),
                        "error: --vendor requires a non-empty path".to_string(),
                    ));
                }
                vendor = Some(PathBuf::from(value));
            }
            other => {
                return Err((
                    ExitCode::from(2),
                    format!("error: unexpected argument '{other}'\nUsage: pcai-verify-candle [--vendor <PATH>]"),
                ));
            }
        }
    }

    match vendor {
        Some(path) if path.is_absolute() => Ok(Some(path)),
        Some(path) => {
            let cwd = env::current_dir().map_err(|err| {
                (
                    ExitCode::from(1),
                    format!("error: failed to get current directory: {err}"),
                )
            })?;
            Ok(Some(cwd.join(path)))
        }
        None => default_vendor_path()
            .map(Some)
            .map_err(|err| (ExitCode::from(1), format!("error: {err}"))),
    }
}

fn main() -> ExitCode {
    let vendor = match parse_args() {
        Ok(Some(path)) => path,
        Ok(None) => return ExitCode::SUCCESS,
        Err((code, msg)) => {
            eprintln!("{msg}");
            return code;
        }
    };

    match verify(&vendor) {
        Ok((packages, files, modified_files)) => {
            println!("{{\"files\": {files}, \"modified_files\": {modified_files}, \"packages\": {packages}}}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
