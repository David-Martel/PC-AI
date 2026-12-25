//! The catalog must describe what the tools really do, and the guide must name what the catalog holds.

use pcai_settings::{catalog, Env, Setting};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

fn setting(name: &str) -> Setting {
    catalog().into_iter().find(|setting| setting.name == name).unwrap()
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn environment(name: &str) -> Option<OsString> {
    match name {
        "HOME" | "USERPROFILE" => Some("/home/example".into()),
        "LOCALAPPDATA" => Some("/local".into()),
        _ => None,
    }
}

// Protects: people who trust `status`. Detects: a search order in the catalog that differs from the one in pcai-tb.
// Needs: the pcai-tb library, which no released program links. Breadcrumb: Config/settings-catalog.json.
#[test]
fn matches_the_search_order_of_pcai_tb() {
    let xdg = |value: PathBuf| {
        move |name: &str| {
            let set = (name == "XDG_CONFIG_HOME").then(|| value.clone().into_os_string());
            set.or_else(|| environment(name))
        }
    };
    let (absolute, relative) = (xdg(std::env::temp_dir()), xdg("relative".into()));
    let environments: [Env<'_>; 3] = [&environment, &absolute, &relative];
    for env in environments {
        for windows in [true, false] {
            assert_eq!(
                setting("fleet-inventory").places(windows, env),
                pcai_tb::inventory::default_inventory_candidates(windows, env)
            );
            let xdg = env("XDG_CONFIG_HOME").map(PathBuf::from);
            let home = PathBuf::from("/home/example");
            assert_eq!(
                setting("thunderbolt-peers").places(windows, env),
                pcai_tb::identity::default_registry_candidates_for(Some(&home), xdg.as_deref(), windows)
            );
        }
    }
    let named = |name: &str| (name == pcai_tb::inventory::INVENTORY_ENV).then(|| OsString::from("x"));
    assert!(setting("fleet-inventory").override_path(true, &named).is_some());
}

// Protects: settings that a script reads, where no function can be compared. Detects: a renamed file or variable.
// Needs: this checkout. Breadcrumb: Config/settings-catalog.json.
#[test]
fn names_the_files_the_scripts_read() {
    for (name, script, words) in [
        (
            "fleet-paths",
            "Tools/SystemScripts/Networking/Test-FleetPath.ps1",
            &["PCAI_FLEET_PATHS", r".machine\fleet-paths.json"][..],
        ),
        (
            "rdp-credentials",
            "Tools/SystemScripts/Machine/MachineCredentials.psm1",
            &["'rdp-credentials.json'"],
        ),
        (
            "nuc-storage-peer",
            "Tools/SystemScripts/Machine/Repair-NucUsb4Storage.ps1",
            &[r"$env:ProgramData 'pcai-usb4\nuc-storage-peer.json'"],
        ),
        (
            "link-names",
            "Native/pcai_core/pcai_link_names/src/windows.rs",
            &[r"C:\ProgramData\pcai-usb4\bin", "\"link-names.json\""],
        ),
        (
            "reliability-policy",
            "Modules/PC-AI.Reliability/Private/Core.ps1",
            &["FLEET_RELIABILITY_HOME", "'policy.json'", "fleet-reliability"],
        ),
    ] {
        assert!(!setting(name).windows.is_empty());
        let text = std::fs::read_to_string(root().join(script)).unwrap();
        for word in words {
            assert!(text.contains(word), "{script} no longer has {word}");
        }
    }
}

// Protects: the guide. Detects: a setting without a row, and a link to a file that is gone. Needs: this checkout.
// Breadcrumb: docs/settings.md.
#[test]
fn guide_lists_every_setting() {
    let guide = std::fs::read_to_string(root().join("docs/settings.md")).unwrap();
    for setting in catalog() {
        assert!(
            guide.contains(&format!("| `{}` |", setting.name)),
            "{} has no row",
            setting.name
        );
        assert!(guide.contains(&setting.example), "{} is not linked", setting.example);
        for path in [Some(&setting.example), setting.guide.as_ref()].into_iter().flatten() {
            assert!(root().join(path).is_file(), "{path} does not exist");
        }
    }
}
