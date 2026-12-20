use ignore::overrides::{Override, OverrideBuilder};
use ignore::{WalkBuilder, WalkState};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Configuration for the walker
pub struct WalkerConfig<'a> {
    pub root_path: &'a Path,
    /// Include and exclude globs compiled by [`compile_walk_globs`]; `None` walks every file.
    pub globs: Option<Override>,
    pub git_ignore: bool,
    pub hidden: bool,
    /// Optional maximum traversal depth passed directly to `ignore::WalkBuilder::max_depth`.
    /// `None` means unlimited depth; `Some(1)` yields the root (depth 0) and immediate children (depth 1).
    pub max_depth: Option<usize>,
}

impl Default for WalkerConfig<'_> {
    fn default() -> Self {
        Self {
            root_path: Path::new("."),
            globs: None,
            git_ignore: true,
            hidden: false,
            max_depth: None,
        }
    }
}

/// Compiles include and exclude globs for [`WalkerConfig::globs`].
///
/// Globs use gitignore syntax relative to `root`, which must be the walk's [`WalkerConfig::root_path`]. A glob without
/// a slash matches a name at any depth; separators are forward slashes on every platform, because a backslash escapes
/// the next character; matching is case-sensitive. When any include glob is given, only files matching one are
/// yielded, and directories are still descended. An exclude glob prunes a matching directory with its subtree, and
/// excludes win over includes. The globs only narrow what the walk's own filters (.gitignore, hidden files) admit.
///
/// # Errors
///
/// Returns an error for a glob that does not parse, and for one that gitignore syntax would silently drop or invert:
/// an empty or slash-only glob, or one starting with `!` or `#`.
pub fn compile_walk_globs(root: &Path, include: &[&str], exclude: &[&str]) -> Result<Override, ignore::Error> {
    let mut builder = OverrideBuilder::new(root);
    for glob in include {
        builder.add(checked_glob(glob)?)?;
    }
    for glob in exclude {
        builder.add(&format!("!{}", checked_glob(glob)?))?;
    }
    let globs = builder.build()?;
    // Defense in depth: every glob given must have become exactly one pattern of the polarity asked for.
    if globs.num_whitelists() != include.len() as u64 || globs.num_ignores() != exclude.len() as u64 {
        return Err(glob_error(None, "a glob did not compile to exactly one pattern"));
    }
    Ok(globs)
}

fn checked_glob(glob: &str) -> Result<&str, ignore::Error> {
    let trimmed = glob.trim();
    if trimmed.trim_matches('/').is_empty() {
        return Err(glob_error(Some(glob), "an empty or slash-only glob matches nothing"));
    }
    if trimmed.starts_with('!') || trimmed.starts_with('#') {
        return Err(glob_error(
            Some(glob),
            "a leading '!' or '#' would be read as a negation or a comment; pass excludes separately",
        ));
    }
    Ok(glob)
}

fn glob_error(glob: Option<&str>, reason: &str) -> ignore::Error {
    ignore::Error::Glob {
        glob: glob.map(str::to_owned),
        err: reason.to_owned(),
    }
}

/// Builds an `ignore::WalkBuilder` configured from [`WalkerConfig`].
///
/// Callers that use [`ignore::ParallelVisitor`] directly can invoke this helper
/// to share identical traversal and `max_depth` pruning behavior with [`run_walker`].
pub fn build_walker(config: &WalkerConfig<'_>) -> WalkBuilder {
    let mut builder = WalkBuilder::new(config.root_path);
    // `.ignore` files and git's global excludes file are per-user settings: a `~/.ignore` with `*.log` must not hide
    // results. A repository's .gitignore and .git/info/exclude still apply when `git_ignore` is set.
    builder
        .hidden(!config.hidden)
        .ignore(false)
        .git_ignore(config.git_ignore)
        .git_global(false)
        .git_exclude(config.git_ignore)
        .max_depth(config.max_depth);

    // Applied through filter_entry, which runs after the hidden and ignore-file checks. `WalkBuilder::overrides` would
    // run first, and its whitelist outranks them, so an include glob would let gitignored and hidden files back in.
    if let Some(globs) = config.globs.clone() {
        builder.filter_entry(move |entry| {
            let is_dir = entry.file_type().is_some_and(|kind| kind.is_dir());
            entry.depth() == 0 || !globs.matched(entry.path(), is_dir).is_ignore()
        });
    }

    builder
}

/// A generic parallel walker that executes a callback for each file.
pub fn run_walker<F>(config: WalkerConfig, callback: F) -> WalkerStats
where
    F: Fn(&ignore::DirEntry) -> WalkState + Send + Sync + Clone + 'static,
{
    let stats = Arc::new(WalkerStats::default());
    let walker = build_walker(&config).build_parallel();

    let stats_clone = Arc::clone(&stats);
    walker.run(move || {
        let callback = callback.clone();
        let stats = Arc::clone(&stats_clone);
        Box::new(move |result| {
            match result {
                Ok(entry) => {
                    stats.files_scanned.fetch_add(1, Ordering::Relaxed);
                    return callback(&entry);
                }
                Err(_) => {
                    stats.errors.fetch_add(1, Ordering::Relaxed);
                }
            }
            WalkState::Continue
        })
    });

    // Extract values from Arc
    WalkerStats {
        files_scanned: stats.files_scanned.load(Ordering::Relaxed).into(),
        errors: stats.errors.load(Ordering::Relaxed).into(),
    }
}

#[derive(Default)]
pub struct WalkerStats {
    pub files_scanned: AtomicU64,
    pub errors: AtomicU64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn test_walker_max_depth_prunes_deep_subtrees() {
        let dir = TempDir::new().expect("temp dir");
        let sub = dir.path().join("sub");
        let deep = sub.join("deep");
        fs::create_dir_all(&deep).expect("create nested dirs");
        for i in 0..100 {
            fs::write(deep.join(format!("deep_{i:03}.txt")), "x").expect("write deep file");
        }

        // max_depth = Some(1) yields only root (depth 0) and sub (depth 1); deep/ and its 100 files are pruned.
        let shallow_stats = run_walker(
            WalkerConfig {
                root_path: dir.path(),
                globs: None,
                git_ignore: false,
                hidden: false,
                max_depth: Some(1),
            },
            |_| WalkState::Continue,
        );
        assert_eq!(shallow_stats.files_scanned.load(Ordering::Relaxed), 2);

        // max_depth = Some(2) yields root, sub, and deep (3 entries); the 100 depth-3 files are pruned.
        let depth2_stats = run_walker(
            WalkerConfig {
                root_path: dir.path(),
                globs: None,
                git_ignore: false,
                hidden: false,
                max_depth: Some(2),
            },
            |_| WalkState::Continue,
        );
        assert_eq!(depth2_stats.files_scanned.load(Ordering::Relaxed), 3);

        // max_depth = None visits all 103 entries (root + sub + deep + 100 files).
        let full_stats = run_walker(
            WalkerConfig {
                root_path: dir.path(),
                globs: None,
                git_ignore: false,
                hidden: false,
                max_depth: None,
            },
            |_| WalkState::Continue,
        );
        assert_eq!(full_stats.files_scanned.load(Ordering::Relaxed), 103);
    }

    fn names_seen(root: &std::path::Path, git_ignore: bool) -> Vec<String> {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        run_walker(
            WalkerConfig {
                root_path: root,
                globs: None,
                git_ignore,
                hidden: true,
                max_depth: None,
            },
            move |entry| {
                sink.lock()
                    .expect("names lock")
                    .push(entry.file_name().to_string_lossy().into_owned());
                WalkState::Continue
            },
        );
        let mut names = seen.lock().expect("names lock").clone();
        names.sort();
        names
    }

    // Why: `.ignore` files and git's global excludes file are per-user settings. A `~/.ignore` with `*.log` must not
    // hide logs from file search, while a repository's own .gitignore still applies when git_ignore is requested,
    // also from a subdirectory below it.
    #[test]
    fn test_walker_ignores_user_dot_ignore_files_but_keeps_repository_gitignore() {
        let dir = TempDir::new().expect("temp dir");
        fs::write(dir.path().join(".ignore"), "*.log\n").expect("write parent .ignore");
        let logs = dir.path().join("logs");
        fs::create_dir_all(&logs).expect("create logs dir");
        fs::write(logs.join(".ignore"), "*.log\n").expect("write local .ignore");
        fs::write(logs.join("app.log"), "x").expect("write app.log");
        assert!(names_seen(&logs, true).contains(&"app.log".to_string()));

        let repo = dir.path().join("repo");
        let sub = repo.join("sub");
        fs::create_dir_all(repo.join(".git")).expect("create .git");
        fs::create_dir_all(&sub).expect("create sub");
        fs::write(repo.join(".gitignore"), "secret.log\n").expect("write .gitignore");
        fs::write(sub.join("secret.log"), "x").expect("write secret.log");
        assert!(!names_seen(&sub, true).contains(&"secret.log".to_string()));
        assert!(names_seen(&sub, false).contains(&"secret.log".to_string()));
    }

    fn files_seen_with(root: &std::path::Path, include: Vec<&str>, exclude: Vec<&str>) -> Vec<String> {
        files_seen_filtered(root, false, false, include, exclude)
    }

    fn files_seen_filtered(
        root: &std::path::Path,
        git_ignore: bool,
        hidden: bool,
        include: Vec<&str>,
        exclude: Vec<&str>,
    ) -> Vec<String> {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        run_walker(
            WalkerConfig {
                root_path: root,
                globs: Some(compile_walk_globs(root, &include, &exclude).expect("valid test globs")),
                git_ignore,
                hidden,
                max_depth: None,
            },
            move |entry| {
                if entry.file_type().is_some_and(|t| t.is_file()) {
                    sink.lock()
                        .expect("names lock")
                        .push(entry.file_name().to_string_lossy().into_owned());
                }
                WalkState::Continue
            },
        );
        let mut names = seen.lock().expect("names lock").clone();
        names.sort();
        names
    }

    // Why: include patterns were passed to `add_custom_ignore_filename`, which reads them as the names of ignore files,
    // so an include glob filtered nothing, and exclude patterns were never applied at all.
    #[test]
    fn test_walker_applies_include_and_exclude_globs_at_any_depth() {
        let dir = TempDir::new().expect("temp dir");
        let sub = dir.path().join("sub");
        fs::create_dir_all(&sub).expect("create sub");
        for name in ["a.log", "b.txt", "c.tmp"] {
            fs::write(dir.path().join(name), "x").expect("write root file");
        }
        fs::write(sub.join("d.log"), "x").expect("write sub log");
        fs::write(sub.join("e.tmp.log"), "x").expect("write sub tmp log");

        assert_eq!(
            files_seen_with(dir.path(), vec![], vec![]),
            ["a.log", "b.txt", "c.tmp", "d.log", "e.tmp.log"]
        );
        assert_eq!(
            files_seen_with(dir.path(), vec!["*.log"], vec![]),
            ["a.log", "d.log", "e.tmp.log"]
        );
        assert_eq!(
            files_seen_with(dir.path(), vec![], vec!["*.tmp"]),
            ["a.log", "b.txt", "d.log", "e.tmp.log"]
        );
        assert_eq!(
            files_seen_with(dir.path(), vec!["*.log"], vec!["*.tmp.log"]),
            ["a.log", "d.log"]
        );
    }

    // Why: a glob that does not parse must be reported to the caller, not dropped so the walk silently returns everything.
    #[test]
    fn test_compile_walk_globs_rejects_an_invalid_glob() {
        let dir = TempDir::new().expect("temp dir");
        assert!(compile_walk_globs(dir.path(), &["*.{log"], &[]).is_err());
        assert!(compile_walk_globs(dir.path(), &[], &["[z-a]"]).is_err());
        assert!(compile_walk_globs(dir.path(), &["*.log"], &["*.tmp"]).is_ok());
    }

    // Why: in the ignore crate an override whitelist outranks .gitignore, .git/info/exclude and hidden-file filtering,
    // so an include glob must narrow what those filters already admit, never let a gitignored or hidden file back in.
    #[test]
    fn test_include_globs_do_not_bypass_gitignore_or_hidden_filtering() {
        let dir = TempDir::new().expect("temp dir");
        let repo = dir.path().join("repo");
        fs::create_dir_all(repo.join(".git").join("info")).expect("create .git/info");
        fs::write(repo.join(".gitignore"), "secret.log\n").expect("write .gitignore");
        fs::write(repo.join(".git").join("info").join("exclude"), "excluded.log\n").expect("write exclude");
        for name in ["kept.log", "secret.log", "excluded.log", ".hidden.log"] {
            fs::write(repo.join(name), "x").expect("write repo file");
        }

        assert_eq!(
            files_seen_filtered(&repo, true, false, vec!["*.log"], vec![]),
            ["kept.log"]
        );
        assert_eq!(
            files_seen_filtered(&repo, false, true, vec!["*.log"], vec![]),
            [".hidden.log", "excluded.log", "kept.log", "secret.log"]
        );
    }

    // Why: an exclude glob that names a directory prunes the whole subtree, while the walk root itself is never pruned.
    #[test]
    fn test_exclude_glob_prunes_a_directory_but_never_the_root() {
        let dir = TempDir::new().expect("temp dir");
        let root = dir.path().join("skip");
        fs::create_dir_all(root.join("skip")).expect("create nested skip");
        fs::write(root.join("top.log"), "x").expect("write top");
        fs::write(root.join("skip").join("inner.log"), "x").expect("write inner");
        assert_eq!(files_seen_with(&root, vec![], vec!["skip"]), ["top.log"]);
    }

    // Why: gitignore line syntax silently drops blank and comment lines and reads a leading '!' as a negation, so a raw
    // include of "", "#x" or "!x" would compile to no whitelist and walk every file instead of failing.
    #[test]
    fn test_compile_walk_globs_rejects_patterns_that_would_be_dropped_or_inverted() {
        let dir = TempDir::new().expect("temp dir");
        for bad in ["", "   ", "#notes", "!*.tmp", "/"] {
            assert!(
                compile_walk_globs(dir.path(), &[bad], &[]).is_err(),
                "include {bad:?} must be rejected"
            );
            assert!(
                compile_walk_globs(dir.path(), &[], &[bad]).is_err(),
                "exclude {bad:?} must be rejected"
            );
        }
    }
}
