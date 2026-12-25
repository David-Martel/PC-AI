//! Black-box tests: the program runs with an empty environment and its own temporary home, so no real settings are
//! read or written.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU32, Ordering};

const NAMES: [&str; 8] = [
    "llm-config",
    "link-names",
    "fleet-inventory",
    "thunderbolt-peers",
    "fleet-paths",
    "rdp-credentials",
    "nuc-storage-peer",
    "reliability-policy",
];

struct Home(PathBuf);

impl Home {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("pcai-settings-{}-{id}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("PC-AI.ps1"), "").unwrap(); // makes it a PC-AI folder
        Self(dir)
    }

    fn run_with(&self, args: &[&str], extra: &[(&str, &Path)]) -> Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_pcai-settings"));
        command.args(args).current_dir(&self.0).env_clear().env("HOME", &self.0);
        if cfg!(windows) {
            command
                .env("USERPROFILE", &self.0)
                .env("LOCALAPPDATA", self.0.join("Local"));
            command.env("ProgramData", self.0.join("ProgramData"));
        }
        command.envs(extra.iter().copied()).output().unwrap()
    }

    fn run(&self, args: &[&str]) -> (Option<i32>, String) {
        let out = self.run_with(args, &[]);
        let text = [out.stdout, out.stderr].concat();
        (out.status.code(), String::from_utf8(text).unwrap())
    }

    fn status(&self, name: &str) -> Value {
        let out = self.run_with(&["status", "--json"], &[]);
        let reports: Vec<Value> = serde_json::from_slice(&out.stdout).unwrap();
        reports.into_iter().find(|report| report["name"] == name).unwrap()
    }

    fn write(&self, relative: &str, text: &str) -> PathBuf {
        let path = self.0.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
        path
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// Protects: the first steps of a new user. Detects: a missing file reported as an error, an example that the program
// itself does not accept, and an `init` that overwrites settings. Needs: a temporary folder. Breadcrumb: Setting::store.
#[test]
fn creates_every_setting_from_its_example_once() {
    let home = Home::new();
    let (code, text) = home.run(&["status"]);
    assert_eq!(code, Some(0), "{text}");
    for name in NAMES {
        assert!(text.contains(name), "{text}");
        if home.status(name)["state"] == "not-used-here" {
            assert_eq!(home.run(&["init", name]).0, Some(1));
            continue;
        }
        assert_eq!(home.status(name)["state"], "not-set");
        let (code, text) = home.run(&["init", name]);
        assert_eq!(code, Some(0), "{text}");
        let report = home.status(name);
        assert_eq!(
            (&report["state"], report["notes"].as_array().unwrap().len()),
            (&"ok".into(), 0),
            "{report}"
        );
        let path = home.run(&["path", name]).1;
        std::fs::write(path.trim_end(), "mine").unwrap();
        let (code, text) = home.run(&["init", name]);
        assert!(code == Some(1) && text.contains("nothing changed"), "{text}");
        assert_eq!(std::fs::read_to_string(path.trim_end()).unwrap(), "mine");
    }
}

// Protects: the search order. Detects: a copy that no tool reads shown as the one in use, or not mentioned, and a
// variable that names a missing file ignored. Needs: a temporary folder. Breadcrumb: Setting::report.
#[test]
fn shows_which_copy_is_used() {
    let home = Home::new();
    let example = include_str!("../../../../Config/fleet-inventory.example.json");
    let old = home.write(".machine/fleet-inventory.json", example);
    let used = |report: &Value| report["path"].as_str().map(PathBuf::from);
    assert_eq!(used(&home.status("fleet-inventory")), Some(old));
    let first = if cfg!(windows) {
        "Local/PC-AI/fleet-inventory.json"
    } else {
        ".config/pcai/fleet-inventory.json"
    };
    let first = home.write(first, example);
    let report = home.status("fleet-inventory");
    assert_eq!(used(&report), Some(first));
    assert!(
        report["notes"][0]
            .as_str()
            .unwrap()
            .starts_with("another copy is not used"),
        "{report}"
    );

    let missing = home.0.join("elsewhere.json");
    let out = home.run_with(&["status"], &[("PCAI_FLEET_INVENTORY", &missing)]);
    let text = String::from_utf8(out.stdout).unwrap();
    assert_eq!(out.status.code(), Some(1), "{text}");
    assert!(text.contains("chosen by PCAI_FLEET_INVENTORY"), "{text}");
}

// Protects: the policy that the reliability checks really read. Detects: the default folder used although the variable
// names another one, which would show or replace an unused file. Needs: a temporary folder; Windows, where the reader
// runs. Breadcrumb: Setting::override_path.
#[cfg(windows)]
#[test]
fn a_folder_named_by_a_variable_is_the_only_one_used() {
    let home = Home::new();
    let unused = home.write("ProgramData/fleet-reliability/policy.json", "{}");
    let folder = home.0.join("other");
    let run = |args: &[&str], folder: &Path| {
        let out = home.run_with(args, &[("FLEET_RELIABILITY_HOME", folder)]);
        (
            out.status.code(),
            String::from_utf8([out.stdout, out.stderr].concat()).unwrap(),
        )
    };
    let (code, text) = run(&["path", "reliability-policy"], &folder);
    assert!(code == Some(1) && text.contains("not set"), "{text}");
    let (code, text) = run(&["init", "reliability-policy"], &folder);
    assert_eq!(code, Some(0), "{text}");
    assert!(folder.join("policy.json").is_file());
    assert_eq!(std::fs::read_to_string(&unused).unwrap(), "{}");
    let (code, _) = run(&["path", "reliability-policy"], Path::new(" "));
    assert_eq!(code, Some(0), "the reader ignores a blank value");
}

// Protects: private values, which must never reach a terminal or a log. Detects: a value repeated in any message about
// a broken, outdated or mistyped file. Needs: a temporary folder. Breadcrumb: Setting::check.
#[test]
fn explains_a_problem_without_showing_values() {
    let home = Home::new();
    let secret = "do-not-show-me";
    for (body, state, expected) in [
        (format!("{{\"hosts\": {secret}}}"), "invalid", "line 1, column"),
        (format!("\"{secret}\""), "invalid", "not a JSON object"),
        (
            format!("{{\"schema\": \"{secret}\"}}"),
            "invalid",
            "\"schema\" must be \"pcai.fleet-paths/1\"",
        ),
        (
            format!("{{\"schema\": \"pcai.fleet-paths/1\", \"hosts\": \"{secret}\", \"hsots\": 1}}"),
            "ok",
            "not in the example: hsots",
        ),
        (
            format!("\u{feff}{{\"schema\": \"pcai.fleet-paths/1\", \"hosts\": \"{secret}\"}}"),
            "ok",
            "byte-order mark",
        ),
    ] {
        let path = home.write(".machine/fleet-paths.json", &body);
        assert_eq!(home.status("fleet-paths")["state"], state, "{body}");
        let (code, text) = home.run(&["status"]);
        assert_eq!(code, Some(i32::from(state == "invalid")), "{text}");
        assert!(text.contains(expected) && !text.contains(secret), "{text}");
        let (_, text) = home.run(&["import", "fleet-paths", path.to_str().unwrap()]);
        assert!(!text.contains(secret), "{text}");
    }
}

// Protects: settings that are replaced by mistake. Detects: an import that loses the old file, stores an unusable one,
// or leaves a partial file. Needs: a temporary folder. Breadcrumb: Setting::store.
#[test]
fn import_keeps_the_old_file() {
    let home = Home::new();
    let text = |host: &str| format!("{{\"schema\": \"pcai.fleet-paths/1\", \"hosts\": {{\"{host}\": 1}}}}");
    let new = home.write("new.json", &text("a"));
    let new = new.to_str().unwrap();
    assert_eq!(home.run(&["import", "fleet-paths", new]).0, Some(0));
    home.write("new.json", &text("b"));
    assert_eq!(
        home.run(&["import", "fleet-paths", new]).0,
        Some(1),
        "must need --replace"
    );
    assert_eq!(home.run(&["import", "fleet-paths", new, "--replace"]).0, Some(0));
    home.write("new.json", "{}");
    assert_eq!(
        home.run(&["import", "fleet-paths", new, "--replace"]).0,
        Some(1),
        "unusable file"
    );
    let read = |name: &str| std::fs::read_to_string(home.0.join(".machine").join(name)).unwrap();
    assert_eq!(read("fleet-paths.json"), text("b"));
    assert_eq!(read("fleet-paths.json.old1"), text("a"));
    assert_eq!(std::fs::read_dir(home.0.join(".machine")).unwrap().count(), 2);
}

// Protects: scripts that check the result. Detects: a bad call that exits 0. Needs: nothing. Breadcrumb: main.
#[test]
fn rejects_bad_usage() {
    let home = Home::new();
    for args in [&[][..], &["status", "x"], &["init"], &["import", "fleet-paths"]] {
        assert_eq!(home.run(args).0, Some(2), "{args:?}");
    }
    let (code, text) = home.run(&["init", "typo"]);
    assert!(
        code == Some(1) && text.contains("fleet-inventory, thunderbolt-peers"),
        "{text}"
    );
    assert_eq!(home.run(&["--help"]).0, Some(0));
}
