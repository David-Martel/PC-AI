use ignore::{WalkBuilder, WalkState};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Configuration for the walker
pub struct WalkerConfig<'a> {
    pub root_path: &'a Path,
    pub include_patterns: Vec<&'a str>,
    pub exclude_patterns: Vec<&'a str>,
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
            include_patterns: Vec::new(),
            exclude_patterns: Vec::new(),
            git_ignore: true,
            hidden: false,
            max_depth: None,
        }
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

    for pat in &config.include_patterns {
        builder.add_custom_ignore_filename(pat); // Simplified; likely need overrides builder for includes
    }

    // Note: 'ignore' crate handles includes/excludes via Overrides usually, ensuring we set this up right.
    // For now, standard gitignore behavior is the baseline.

    builder
}

/// A generic parallel walker that executes a callback for each file.
pub fn run_walker<F>(config: WalkerConfig, callback: F) -> WalkerStats
where
    F: Fn(&ignore::DirEntry) -> WalkState + Send + Sync + Clone + 'static,
{
    let stats = Arc::new(WalkerStats::default());
    let walker = build_walker(&config).build_parallel();

    let stats_clone = stats.clone();
    walker.run(move || {
        let callback = callback.clone();
        let stats = stats_clone.clone();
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
                include_patterns: vec![],
                exclude_patterns: vec![],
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
                include_patterns: vec![],
                exclude_patterns: vec![],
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
                include_patterns: vec![],
                exclude_patterns: vec![],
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
        let sink = seen.clone();
        run_walker(
            WalkerConfig {
                root_path: root,
                include_patterns: vec![],
                exclude_patterns: vec![],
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
}
