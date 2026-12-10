use std::fs::{self, FileTimes, OpenOptions};
use std::path::Path;
use std::process::{Command, Output};
use std::time::{Duration, SystemTime};

use serde_json::Value;

const DAY: u64 = 86_400;

fn git(repo: &Path, args: &[&str]) {
    let result = Command::new("git")
        .args(["-c", "core.hooksPath=.git/fixture-hooks", "-c", "commit.gpgSign=false"])
        .arg("-C")
        .arg(repo)
        .args(args)
        .env("GIT_AUTHOR_DATE", "2000-01-01T00:00:00Z")
        .env("GIT_COMMITTER_DATE", "2000-01-01T00:00:00Z")
        .output()
        .unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
}

fn fixture() -> tempfile::TempDir {
    let repo = tempfile::tempdir().unwrap();
    git(repo.path(), &["init", "--quiet"]);
    fs::write(repo.path().join("Cargo.toml"), "[workspace]\n").unwrap();
    fs::write(repo.path().join(".gitignore"), "/target/\n").unwrap();
    git(repo.path(), &["add", "--", "Cargo.toml", ".gitignore"]);
    commit(repo.path());
    repo
}

fn commit(repo: &Path) {
    git(
        repo,
        &[
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "Fixture",
        ],
    );
}

fn run(repo: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_pcai-perf"))
        .args(["stale-build-report", "--repo"])
        .arg(repo)
        .args(extra)
        .output()
        .unwrap()
}

fn report(repo: &Path) -> Value {
    report_with(repo, &[])
}

fn report_with(repo: &Path, extra: &[&str]) -> Value {
    let output = run(repo, extra);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(output.stderr.is_empty());
    serde_json::from_slice(&output.stdout).unwrap()
}

// Protects: one explicit tracked Rust workspace can be inspected inside a larger checkout.
// Detects: choosing the root target, accepting an untracked manifest, or escaping the checkout.
// Needs: Git and two synthetic nested workspace directories.
// Breadcrumb: Native/pcai_core/pcai_perf_cli/src/stale_build_report.rs (workspace_directory and inspect).
#[test]
fn measures_the_selected_tracked_workspace_and_refuses_escape_paths() {
    let repo = fixture();
    let workspace = repo.path().join("nested/my-workspace");
    let untracked = repo.path().join("nested/untracked");
    let target = workspace.join("target");
    fs::create_dir_all(&target).unwrap();
    fs::create_dir(&untracked).unwrap();
    fs::write(workspace.join("Cargo.toml"), "[workspace]\n").unwrap();
    fs::write(workspace.join(".gitignore"), "/target/\n").unwrap();
    fs::write(untracked.join("Cargo.toml"), "[workspace]\n").unwrap();
    fs::write(target.join("artifact.bin"), b"nested").unwrap();
    git(
        repo.path(),
        &[
            "add",
            "--",
            "nested/my-workspace/Cargo.toml",
            "nested/my-workspace/.gitignore",
        ],
    );
    commit(repo.path());

    assert_eq!(report(repo.path())["outcome"], "missingTarget");
    let result = report_with(
        repo.path(),
        &["--workspace", "nested/my-workspace", "--min-age-days", "7"],
    );
    assert_eq!(result["outcome"], "recentOutput");
    assert_eq!(result["logicalBytes"], 6);
    assert_eq!(result["minAgeDays"], 7);
    assert_eq!(result["target"], "nested/my-workspace/target");

    let refused = [
        ("../elsewhere", "requires a relative path"),
        (repo.path().to_str().unwrap(), "requires a relative path"),
        ("nested/untracked", "Cargo.toml is not tracked"),
    ]
    .into_iter();
    #[cfg(windows)]
    let refused = refused.chain([("nested/C:escape", "requires a relative path")]);
    for (workspace_arg, expected) in refused {
        let result = run(repo.path(), &["--workspace", workspace_arg]);
        assert_eq!(result.status.code(), Some(1));
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8_lossy(&result.stderr).contains(expected));
    }
}

// Protects: old ignored Rust output is reported with schema and logical size, without changing it.
// Detects: skipping an admitted fixture or quietly exercising a removal path.
// Needs: Git and a disposable checkout, plus local file timestamp support.
// Breadcrumb: Native/pcai_core/pcai_perf_cli/src/stale_build_report.rs (run)
#[test]
fn reports_old_ignored_output_and_preserves_the_payload() {
    let repo = fixture();
    let target = repo.path().join("target");
    fs::create_dir(&target).unwrap();
    let artifact = target.join("fixture.bin");
    fs::write(&artifact, b"fixture").unwrap();
    let old = SystemTime::now() - Duration::from_secs(40 * DAY);
    let old_times = FileTimes::new().set_modified(old);
    OpenOptions::new()
        .write(true)
        .open(&artifact)
        .unwrap()
        .set_times(old_times)
        .unwrap();
    let result = report(repo.path());
    assert_eq!(result["schema"], "pcai.stale-build-report/1");
    assert_eq!(result["outcome"], "observedStale");
    assert_eq!(result["target"], "target");
    assert_eq!(result["logicalBytes"], 7);
    assert_eq!(result["fileCount"], 1);
    assert_eq!(fs::read(artifact).unwrap(), b"fixture");
}

// Protects: recent writes or tracked target content never receive the stale classification.
// Detects: treating a Git ignore match as permission to overlook tracked data or recency.
// Needs: Git and a disposable checkout with a synthetic build output file.
// Breadcrumb: Native/pcai_core/pcai_perf_cli/src/stale_build_report.rs (inspect)
#[test]
fn reports_recent_output_and_refuses_tracked_target_content() {
    let repo = fixture();
    let target = repo.path().join("target");
    fs::create_dir(&target).unwrap();
    let artifact = target.join("fixture.bin");
    fs::write(&artifact, b"kept").unwrap();
    assert_eq!(report(repo.path())["outcome"], "recentOutput");

    git(repo.path(), &["add", "--force", "--", "target/fixture.bin"]);
    let result = report(repo.path());
    assert_eq!(result["outcome"], "trackedTarget");
    assert!(result["logicalBytes"].is_null());
    #[cfg(windows)]
    {
        git(repo.path(), &["rm", "--cached", "--", "target/fixture.bin"]);
        git(repo.path(), &["add", "--force", "--", "Target/fixture.bin"]);
        let actual = Command::new("git")
            .arg("-C")
            .arg(repo.path())
            .args(["ls-files", "--", "Target/fixture.bin"])
            .output()
            .unwrap();
        assert!(actual.status.success());
        assert_eq!(String::from_utf8_lossy(&actual.stdout).trim(), "Target/fixture.bin");
        assert_eq!(report(repo.path())["outcome"], "trackedTarget");
    }
    assert_eq!(fs::read(artifact).unwrap(), b"kept");
}

// Protects: the command requires the checkout root and rejects mutation-shaped options.
// Detects: implicitly scanning a parent checkout or silently accepting an unsupported operation.
// Needs: Git and a disposable nested directory.
// Breadcrumb: Native/pcai_core/pcai_perf_cli/src/stale_build_report.rs (run)
#[test]
fn rejects_apply_and_nested_repository_paths_without_output() {
    let repo = fixture();
    let nested = repo.path().join("nested");
    fs::create_dir(&nested).unwrap();

    for (path, extra, error) in [
        (repo.path(), &["--apply"][..], "stale-build-report --repo"),
        (&nested, &[][..], "--repo must identify the checkout root"),
    ] {
        let result = run(path, extra);
        assert_eq!(result.status.code(), Some(1));
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8_lossy(&result.stderr).contains(error));
    }
    assert!(nested.is_dir());
}

// Protects: a target directory cannot redirect the inventory outside the checkout.
// Detects: following a junction or symlink into a second fixture directory.
// Needs: Git and local filesystem support for junctions on Windows or symlinks on Unix.
// Breadcrumb: Native/pcai_core/pcai_perf_cli/src/stale_build_report.rs (measure).
#[test]
fn refuses_redirected_descendants_and_preserves_the_external_sentinel() {
    let repo = fixture();
    let outside = tempfile::tempdir().unwrap();
    let target = repo.path().join("target");
    let sentinel = outside.path().join("fixture.bin");
    let link = target.join("linked");
    fs::create_dir(&target).unwrap();
    fs::write(&sentinel, b"outside").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(outside.path(), &link).unwrap();
    #[cfg(windows)]
    {
        let result = Command::new("cmd.exe")
            .args(["/d", "/c", "mklink", "/J"])
            .arg(&link)
            .arg(outside.path())
            .output()
            .unwrap();
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    }

    let result = run(repo.path(), &[]);
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8_lossy(&result.stderr).contains("redirected entry"));
    let result = run(repo.path(), &["--workspace", "target/linked"]);
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8_lossy(&result.stderr).contains("workspace path is not a plain directory"));
    assert_eq!(fs::read(sentinel).unwrap(), b"outside");
}
