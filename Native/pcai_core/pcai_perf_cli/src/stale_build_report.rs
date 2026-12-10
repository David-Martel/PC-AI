//! Observe the age and apparent size of one ignored Rust output tree.

use std::fs::{self, Metadata};
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;

const DEFAULT_MIN_AGE_DAYS: u64 = 30;
const SECONDS_PER_DAY: u64 = 86_400;
const MAX_ENTRIES: usize = 200_000;
const MAX_DEPTH: usize = 64;
const USAGE: &str =
    "usage: pcai-perf stale-build-report --repo <checkout> [--workspace <relative-path>] [--min-age-days <1..3650>]";

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
enum Outcome {
    MissingTarget,
    TrackedTarget,
    TargetNotIgnored,
    EmptyTarget,
    RecentCheckout,
    RecentOutput,
    ObservedStale,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Report {
    schema: &'static str,
    target: String,
    min_age_days: u64,
    outcome: Outcome,
    last_commit_unix_seconds: u64,
    newest_file_write_unix_seconds: Option<u64>,
    logical_bytes: Option<u64>,
    file_count: Option<u64>,
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [flag, repo, options @ ..] = args else {
        bail!("{USAGE}");
    };
    ensure!(flag == "--repo", "{USAGE}");
    let mut workspace = None;
    let mut days = None;
    let (options, remainder) = options.as_chunks::<2>();
    ensure!(remainder.is_empty(), "{USAGE}");
    for [key, value] in options {
        match key.as_str() {
            "--workspace" if workspace.is_none() => workspace = Some(Path::new(value)),
            "--min-age-days" if days.is_none() => days = Some(value.parse().context("parse --min-age-days")?),
            _ => bail!("{USAGE}"),
        }
    }
    let days = days.unwrap_or(DEFAULT_MIN_AGE_DAYS);
    ensure!((1..=3650).contains(&days), "--min-age-days must be between 1 and 3650");
    let report = inspect(Path::new(repo), workspace, days, SystemTime::now())?;
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

fn redirected(metadata: &Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // FILE_ATTRIBUTE_REPARSE_POINT also covers junctions and cloud placeholders.
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    metadata.file_type().is_symlink()
}

fn checkout_directory(path: &Path) -> Result<PathBuf> {
    let absolute = std::path::absolute(path)?;
    let ancestors: Vec<_> = absolute
        .ancestors()
        .filter(|path| !path.as_os_str().is_empty())
        .collect();
    for ancestor in ancestors.into_iter().rev() {
        let metadata = fs::symlink_metadata(ancestor).with_context(|| format!("inspect {}", ancestor.display()))?;
        ensure!(
            metadata.is_dir() && !redirected(&metadata),
            "checkout path is not a plain directory"
        );
    }
    let directory = absolute.canonicalize()?;
    let top = git_text(&directory, &["rev-parse", "--show-toplevel"])?;
    ensure!(
        Path::new(&top).canonicalize()? == directory,
        "--repo must identify the checkout root"
    );
    Ok(directory)
}

fn git_command(repo: &Path, args: &[&str]) -> Command {
    let mut command = Command::new("git");
    command.arg("--no-optional-locks");
    // ls-tree accepts literal pathspecs. check-ignore expects an explicit relative path.
    if args[0] == "ls-tree" {
        command.arg("--literal-pathspecs");
    }
    command
        .args(["-c", "core.fsmonitor=false", "-C"])
        .arg(repo)
        .args(args)
        .stdin(Stdio::null())
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_NO_LAZY_FETCH", "1");
    for name in [
        "GIT_DIR",
        "GIT_COMMON_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_NAMESPACE",
        "GIT_LITERAL_PATHSPECS",
        "GIT_GLOB_PATHSPECS",
        "GIT_NOGLOB_PATHSPECS",
        "GIT_ICASE_PATHSPECS",
    ] {
        command.env_remove(name);
    }
    command
}

fn git_text(repo: &Path, args: &[&str]) -> Result<String> {
    let output = git_command(repo, args).output().context("start Git inspection")?;
    ensure!(output.status.success(), "git {} failed", args[0]);
    Ok(String::from_utf8(output.stdout)?
        .trim_end_matches(['\r', '\n'])
        .to_owned())
}

fn git_matches(repo: &Path, args: &[&str]) -> Result<bool> {
    match git_command(repo, args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .context("start Git inspection")?
        .code()
    {
        Some(0) => Ok(true),
        Some(1) => Ok(false),
        _ => bail!("git {} failed", args[0]),
    }
}

fn workspace_directory(repo: &Path, workspace: Option<&Path>) -> Result<PathBuf> {
    let mut directory = repo.to_path_buf();
    if let Some(path) = workspace {
        ensure!(!path.as_os_str().is_empty(), "--workspace requires a relative path");
        for component in path.components() {
            let Component::Normal(name) = component else {
                bail!("--workspace requires a relative path with plain components");
            };
            // A component like C:child must stay invalid when parsed by Windows PathBuf::push.
            let mut name_components = Path::new(name).components();
            ensure!(
                matches!(name_components.next(), Some(Component::Normal(_))) && name_components.next().is_none(),
                "--workspace requires a relative path with plain components"
            );
            directory.push(name);
            let metadata = fs::symlink_metadata(&directory).context("inspect Rust workspace directory")?;
            ensure!(
                metadata.is_dir() && !redirected(&metadata),
                "workspace path is not a plain directory"
            );
        }
    }
    Ok(directory)
}

fn git_path(path: &Path) -> Result<String> {
    path.iter()
        .map(|part| part.to_str().context("workspace path is not UTF-8"))
        .collect::<Result<Vec<_>>>()
        .map(|parts| parts.join("/"))
}

fn inspect(repo: &Path, workspace: Option<&Path>, days: u64, now: SystemTime) -> Result<Report> {
    let repo = checkout_directory(repo)?;
    let workspace = workspace_directory(&repo, workspace)?;
    let marker_path = workspace.join("Cargo.toml");
    let marker = fs::symlink_metadata(&marker_path).context("find the Rust workspace marker")?;
    ensure!(
        marker.is_file() && !redirected(&marker),
        "expected a plain Cargo.toml file"
    );
    let marker_arg = git_path(marker_path.strip_prefix(&repo)?)?;
    ensure!(
        !git_text(&repo, &["ls-tree", "--name-only", "HEAD", "--", &marker_arg])?.is_empty(),
        "workspace Cargo.toml is not tracked at HEAD"
    );
    let commit = git_text(&repo, &["log", "-1", "--format=%ct"])?
        .parse::<u64>()
        .context("read commit timestamp")?;
    let cutoff = now
        .checked_sub(Duration::from_secs(days * SECONDS_PER_DAY))
        .context("compute report cutoff")?;
    let cutoff = cutoff.duration_since(UNIX_EPOCH)?.as_secs();

    let target = workspace.join("target");
    let mut report = Report {
        schema: "pcai.stale-build-report/1",
        target: git_path(target.strip_prefix(&repo)?)?,
        min_age_days: days,
        outcome: Outcome::MissingTarget,
        last_commit_unix_seconds: commit,
        newest_file_write_unix_seconds: None,
        logical_bytes: None,
        file_count: None,
    };
    match fs::symlink_metadata(&target) {
        Ok(metadata) => ensure!(
            metadata.is_dir() && !redirected(&metadata),
            "target is not a plain directory"
        ),
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(report),
        Err(error) => return Err(error).context("inspect Rust target"),
    }
    let tracked_pathspec = if cfg!(windows) {
        format!(":(literal,icase){}", report.target)
    } else {
        format!(":(literal){}", report.target)
    };
    if git_matches(&repo, &["ls-files", "--error-unmatch", "--", &tracked_pathspec])? {
        report.outcome = Outcome::TrackedTarget;
    } else if !git_matches(
        &repo,
        &["check-ignore", "--quiet", "--", &format!("./{}/", report.target)],
    )? {
        report.outcome = Outcome::TargetNotIgnored;
    } else {
        let (files, bytes, newest) = measure(&target)?;
        report.file_count = Some(files);
        report.logical_bytes = Some(bytes);
        report.newest_file_write_unix_seconds = newest;
        report.outcome = match newest {
            None => Outcome::EmptyTarget,
            Some(_) if commit >= cutoff => Outcome::RecentCheckout,
            Some(timestamp) if timestamp >= cutoff => Outcome::RecentOutput,
            Some(_) => Outcome::ObservedStale,
        };
    }
    Ok(report)
}

fn measure(root: &Path) -> Result<(u64, u64, Option<u64>)> {
    let mut pending = vec![fs::read_dir(root)?];
    let mut entries = 0;
    let mut files = 0;
    let mut bytes = 0_u64;
    let mut newest = None;
    while let Some(directory) = pending.last_mut() {
        let Some(entry) = directory.next() else {
            pending.pop();
            continue;
        };
        entries += 1;
        ensure!(entries <= MAX_ENTRIES, "target exceeds the report entry limit");
        let path = entry?.path();
        let metadata = fs::symlink_metadata(&path)?;
        ensure!(!redirected(&metadata), "target contains a redirected entry");
        if metadata.is_dir() {
            ensure!(
                pending.len() < MAX_DEPTH,
                "target exceeds the report directory depth limit"
            );
            pending.push(fs::read_dir(path)?);
        } else if metadata.is_file() {
            files += 1;
            bytes = bytes.checked_add(metadata.len()).context("measure target size")?;
            let write = metadata.modified()?.duration_since(UNIX_EPOCH)?.as_secs();
            newest = newest.max(Some(write));
        } else {
            bail!("target contains a special file");
        }
    }
    Ok((files, bytes, newest))
}
