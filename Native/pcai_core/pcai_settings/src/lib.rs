//! The private settings files of PC-AI: what each is for, where the tools look for it, and whether it is usable.
//!
//! [`Config/settings-catalog.json`] lists them. The repository holds an example of each. The real file has the same
//! format and lives outside the repository. The first file found is used whole, and nothing is merged.
//!
//! The catalog describes where the tools look **today**. It does not decide it, so change both together. Nothing here
//! prints a value from a private file, because agents and logs capture the output.
//!
//! [`Config/settings-catalog.json`]: ../../../../Config/settings-catalog.json

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

const CATALOG: &str = include_str!("../../../../Config/settings-catalog.json");

/// The examples travel inside the program, so it also works without a checkout.
const EXAMPLES: &[(&str, &str)] = &[
    (
        "Config/llm-config.json",
        include_str!("../../../../Config/llm-config.json"),
    ),
    (
        "Config/fleet-inventory.example.json",
        include_str!("../../../../Config/fleet-inventory.example.json"),
    ),
    (
        "Config/thunderbolt-peers.example.json",
        include_str!("../../../../Config/thunderbolt-peers.example.json"),
    ),
    (
        "Tools/SystemScripts/Networking/fleet-paths.example.json",
        include_str!("../../../../Tools/SystemScripts/Networking/fleet-paths.example.json"),
    ),
    (
        "Tools/SystemScripts/Machine/rdp-credentials.example.json",
        include_str!("../../../../Tools/SystemScripts/Machine/rdp-credentials.example.json"),
    ),
    (
        "Tools/SystemScripts/Machine/nuc-storage-peer.example.json",
        include_str!("../../../../Tools/SystemScripts/Machine/nuc-storage-peer.example.json"),
    ),
    (
        "Native/pcai_core/pcai_link_names/link-names.example.json",
        include_str!("../../pcai_link_names/link-names.example.json"),
    ),
    (
        "Modules/PC-AI.Reliability/fleet-reliability.policy.example.json",
        include_str!("../../../../Modules/PC-AI.Reliability/fleet-reliability.policy.example.json"),
    ),
];

/// Reads an environment variable. Injected, so tests need not change the process environment.
pub type Env<'a> = &'a dyn Fn(&str) -> Option<OsString>;

/// One entry of the catalog.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Setting {
    pub name: String,
    pub purpose: String,
    /// Path of the tracked example, from the repository root.
    pub example: String,
    /// Where the tools look on Windows, first match first. An entry whose variable is not set is skipped.
    ///
    /// - `$NAME` or `$NAME/file`: when the variable is set, the tools use that file and look nowhere else.
    /// - `{NAME}/file`: a folder to look in. `{PCAI_ROOT}` is the PC-AI folder. `{XDG_CONFIG_HOME:absolute}` is for a tool that ignores a relative value.
    #[serde(default)]
    pub windows: Vec<String>,
    /// The same for every other system. Empty when the tools run on Windows only.
    #[serde(default)]
    pub other: Vec<String>,
    /// The top-level keys are the user's own names, so they are not compared with the example.
    #[serde(default)]
    pub free_keys: bool,
    pub read_by: String,
    pub full_check: Option<String>,
    pub guide: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    schema: String,
    settings: Vec<Setting>,
}

/// The settings in the catalog.
///
/// # Panics
/// When the built-in catalog is malformed, which the tests rule out.
#[must_use]
pub fn catalog() -> Vec<Setting> {
    let catalog: Catalog = serde_json::from_str(CATALOG).expect("built-in catalog");
    assert_eq!(catalog.schema, "pcai.settings-catalog/1");
    catalog.settings
}

/// The state of one settings file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum State {
    Ok,
    NotSet,
    Invalid,
    /// No tool reads this setting on this system.
    NotUsedHere,
}

/// A file selected by an environment variable.
#[derive(Debug, Clone)]
pub struct Override {
    pub variable: String,
    pub path: PathBuf,
    /// The variable names the folder, not the file itself.
    pub names_folder: bool,
}

/// What `status` reports about one setting. It holds key names and paths, never values.
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub name: String,
    pub purpose: String,
    pub state: State,
    /// The file the tools use, if there is one.
    pub path: Option<PathBuf>,
    pub searched: Vec<PathBuf>,
    pub notes: Vec<String>,
}

fn folder(name: &str, env: Env<'_>) -> Option<PathBuf> {
    let get = |key: &str| env(key).filter(|value| !value.is_empty()).map(PathBuf::from);
    match name {
        "HOME" => get("USERPROFILE").or_else(|| get("HOME")),
        "XDG_CONFIG_HOME" | "XDG_CONFIG_HOME:absolute" => get("XDG_CONFIG_HOME")
            .filter(|path| name == "XDG_CONFIG_HOME" || path.is_absolute())
            .or_else(|| folder("HOME", env).map(|home| home.join(".config"))),
        _ => get(name),
    }
}

impl Setting {
    /// The text of the tracked example.
    ///
    /// # Panics
    /// When the example is not built in, which the tests rule out.
    #[must_use]
    pub fn example_text(&self) -> &'static str {
        let found = EXAMPLES.iter().find(|(path, _)| *path == self.example);
        found.expect("every example is built in").1
    }

    fn patterns(&self, windows: bool) -> &[String] {
        if windows {
            &self.windows
        } else {
            &self.other
        }
    }

    /// The file that an environment variable selects. The tools then look nowhere else.
    #[must_use]
    pub fn override_path(&self, windows: bool, env: Env<'_>) -> Option<Override> {
        self.patterns(windows).iter().find_map(|pattern| {
            let pattern = pattern.strip_prefix('$')?;
            let (variable, file) = pattern.split_once('/').unwrap_or((pattern, ""));
            let value = env(variable).filter(|value| !value.is_empty())?;
            let names_folder = !file.is_empty();
            // The readers ignore a blank folder name.
            if names_folder && value.to_string_lossy().trim().is_empty() {
                return None;
            }
            let path = PathBuf::from(value);
            Some(Override {
                variable: variable.to_owned(),
                path: if names_folder { path.join(file) } else { path },
                names_folder,
            })
        })
    }

    /// The default places on this system, first match first.
    #[must_use]
    pub fn places(&self, windows: bool, env: Env<'_>) -> Vec<PathBuf> {
        let expand = |pattern: &String| {
            let (name, rest) = pattern.strip_prefix('{')?.split_once("}/")?;
            Some(rest.split('/').fold(folder(name, env)?, |path, part| path.join(part)))
        };
        self.patterns(windows).iter().filter_map(expand).collect()
    }

    /// Finds the file the way the tools do, and checks it.
    #[must_use]
    pub fn report(&self, windows: bool, env: Env<'_>) -> Report {
        let chosen = self.override_path(windows, env);
        let places = self.places(windows, env);
        let mut report = Report {
            name: self.name.clone(),
            purpose: self.purpose.clone(),
            state: State::NotSet,
            path: None,
            searched: chosen
                .as_ref()
                .map_or_else(|| places.clone(), |chosen| vec![chosen.path.clone()]),
            notes: Vec::new(),
        };
        if self.patterns(windows).is_empty() {
            report.state = State::NotUsedHere;
            return report;
        }
        let present: Vec<&PathBuf> = places.iter().filter(|path| path.is_file()).collect();
        let used = match &chosen {
            Some(chosen) => {
                report.notes.push(format!("chosen by {}", chosen.variable));
                // A folder may not hold the file yet. A variable that names a missing file is a mistake.
                Some(&chosen.path).filter(|path| !chosen.names_folder || path.is_file())
            }
            None => present.first().copied(),
        };
        let Some(used) = used else {
            return report;
        };
        report.path = Some(used.clone());
        for other in present.iter().filter(|path| **path != used) {
            report
                .notes
                .push(format!("another copy is not used: {}", other.display()));
        }
        match std::fs::read_to_string(used) {
            Err(error) => {
                report.state = State::Invalid;
                report.notes.push(format!("cannot be read: {error}"));
            }
            Ok(text) => match self.check(&text) {
                Ok(notes) => {
                    report.state = State::Ok;
                    report.notes.extend(notes);
                }
                Err(problem) => {
                    report.state = State::Invalid;
                    report.notes.push(problem);
                }
            },
        }
        report
    }

    /// Compares a private file with the example: the same format, and which top-level keys differ.
    ///
    /// # Errors
    /// When the text is not a JSON object, or carries another format version than the example.
    pub fn check(&self, text: &str) -> Result<Vec<String>, String> {
        let parse = |text: &str| serde_json::from_str::<Map<String, Value>>(text.trim_start_matches('\u{feff}'));
        // Only the position: the message could repeat a value.
        let file = parse(text)
            .map_err(|error| format!("not a JSON object (line {}, column {})", error.line(), error.column()))?;
        let example = parse(self.example_text()).expect("examples are JSON objects");
        for key in ["schema", "schemaVersion"] {
            if example.contains_key(key) && example.get(key) != file.get(key) {
                return Err(format!("\"{key}\" must be {}, as in the example", example[key]));
            }
        }
        let mut notes = Vec::new();
        if text.starts_with('\u{feff}') {
            notes.push("starts with a byte-order mark, which some tools reject".to_owned());
        }
        if !self.free_keys {
            let missing = |from: &Map<String, Value>, other: &Map<String, Value>| {
                let hint = |key: &&String| key.starts_with(['$', '_']);
                let keys = from.keys().filter(|key| !hint(key) && !other.contains_key(*key));
                keys.cloned().collect::<Vec<_>>().join(", ")
            };
            for (label, keys) in [
                ("not set, see the example", missing(&example, &file)),
                ("not in the example", missing(&file, &example)),
            ] {
                if !keys.is_empty() {
                    notes.push(format!("{label}: {keys}"));
                }
            }
        }
        Ok(notes)
    }

    /// Writes a private file to the first default place, or over the one in use when `replace` is set. The old file is
    /// kept beside it.
    ///
    /// # Errors
    /// When a file is already there, the text does not pass [`Setting::check`], or writing fails.
    pub fn store(&self, text: &str, replace: bool, windows: bool, env: Env<'_>) -> Result<PathBuf, String> {
        self.check(text)?;
        let report = self.report(windows, env);
        let target = match report.path {
            Some(path) if path.exists() && !replace => {
                return Err(format!(
                    "{} exists already; nothing changed. `import {} <file> --replace` keeps a copy of it.",
                    path.display(),
                    self.name
                ));
            }
            Some(path) => path,
            None => report
                .searched
                .first()
                .cloned()
                .ok_or("no folder for it here; for a PC-AI folder, run this inside it")?,
        };
        let failed = |error: std::io::Error| format!("{}: {error}", target.display());
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(failed)?;
        }
        if target.exists() {
            let backup = (1..)
                .map(|n| target.with_extension(format!("json.old{n}")))
                .find(|path| !path.exists());
            std::fs::copy(&target, backup.expect("an unused number")).map_err(failed)?;
        }
        // Written beside the target and renamed, so a reader never sees half a file.
        let partial = target.with_extension("json.partial");
        write_private(&partial, text).map_err(failed)?;
        std::fs::rename(&partial, &target).map_err(failed)?;
        Ok(target)
    }
}

fn write_private(path: &Path, text: &str) -> std::io::Result<()> {
    use std::io::Write;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)?.write_all(text.as_bytes())
}
