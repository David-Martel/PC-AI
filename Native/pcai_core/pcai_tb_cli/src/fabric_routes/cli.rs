//! `pcai-tb fabric routes`.
//!
//! Exit codes: 0 success, 1 unreadable or invalid input, 2 usage error (unknown option or host).
//! stdout carries only the JSON report; diagnostics go to stderr.

use super::{plan_routes, LinkObservation, LinkSet, PlanError, LINKS_SCHEMA};
use crate::inventory::{load_inventory, resolve_inventory_path_from_process, Location};
use std::io::Write;
use std::path::PathBuf;

/// Exit code for success.
pub const EXIT_OK: i32 = 0;
/// Exit code for unreadable or invalid input.
pub const EXIT_INVALID: i32 = 1;
/// Exit code for usage errors.
pub const EXIT_USAGE: i32 = 2;

/// Largest link observation file read.
const MAX_LINKS_BYTES: u64 = 1024 * 1024;

/// Usage text.
pub const USAGE: &str = "USAGE: pcai-tb fabric routes [OPTIONS]
  Ranks every route from one host to each other inventory host: direct USB4 (only between the two ends
  of a cabled link), LAN kinds and the tailnet, plus one-hop relays through another fleet host when one
  of the relay's hops is a cabled USB4 link. Order follows the inventory's route order for the location.
  A hop observed down, or one that presented a host key other than the pinned one, is never selected.
  Prints a pcai.fabric-routes/1 JSON report. Never touches the network.
  --inventory <path>   Fleet inventory (then $PCAI_FLEET_INVENTORY, then the per-OS default)
  --from <host>        Origin host, name or alias (default: this computer)
  --location <l>       home or away (default home; detection by gateway MAC is not wired in yet)
  --links <path>       pcai.fabric-links/1 observations (repeatable; merged)
  --target <host>      Only this target
  --compact            Single-line JSON
  Docs: docs/networking/fabric-routes.md";

struct Args {
    inventory: Option<PathBuf>,
    from: Option<String>,
    location: Option<Location>,
    links: Vec<PathBuf>,
    target: Option<String>,
    compact: bool,
}

fn parse(args: &[String]) -> Result<Option<Args>, String> {
    let mut out = Args {
        inventory: None,
        from: None,
        location: None,
        links: Vec::new(),
        target: None,
        compact: false,
    };
    let mut i = 0;
    let value = |i: &mut usize, flag: &str| -> Result<String, String> {
        *i += 1;
        args.get(*i)
            .filter(|v| !v.starts_with("--"))
            .cloned()
            .ok_or_else(|| format!("missing value for {flag}"))
    };
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "-h" | "--help" => return Ok(None),
            "--inventory" | "--file" => out.inventory = Some(PathBuf::from(value(&mut i, flag)?)),
            "--from" => out.from = Some(value(&mut i, flag)?),
            "--location" => {
                let raw = value(&mut i, flag)?;
                out.location = Some(match raw.to_ascii_lowercase().as_str() {
                    "home" => Location::Home,
                    "away" => Location::Away,
                    _ => return Err(format!("--location must be home or away, not '{raw}'")),
                });
            }
            "--links" => out.links.push(PathBuf::from(value(&mut i, flag)?)),
            "--target" => out.target = Some(value(&mut i, flag)?),
            "--compact" => out.compact = true,
            other => return Err(format!("unknown fabric routes option '{other}'")),
        }
        i += 1;
    }
    Ok(Some(out))
}

/// Reads and checks one link observation file.
///
/// # Errors
/// A message when the file is missing, too large, not JSON, or carries another schema.
pub fn read_links(path: &std::path::Path) -> Result<Vec<LinkObservation>, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() || meta.len() > MAX_LINKS_BYTES {
        return Err(format!("{}: not a regular file of at most 1 MiB", path.display()));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let set: LinkSet = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    if set.schema != LINKS_SCHEMA {
        return Err(format!(
            "{}: schema '{}' is not {LINKS_SCHEMA}",
            path.display(),
            set.schema
        ));
    }
    Ok(set.links)
}

/// Runs `pcai-tb fabric <args>`; returns the exit code.
pub fn run(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let rest = match args.first().map(String::as_str) {
        Some("routes") => &args[1..],
        Some("-h" | "--help") | None => {
            let _ = writeln!(out, "{USAGE}");
            return if args.is_empty() { EXIT_USAGE } else { EXIT_OK };
        }
        Some(other) => {
            let _ = writeln!(err, "pcai-tb fabric: unknown subcommand '{other}'\n{USAGE}");
            return EXIT_USAGE;
        }
    };
    let parsed = match parse(rest) {
        Ok(Some(p)) => p,
        Ok(None) => {
            let _ = writeln!(out, "{USAGE}");
            return EXIT_OK;
        }
        Err(e) => {
            let _ = writeln!(err, "pcai-tb fabric routes: {e}\n{USAGE}");
            return EXIT_USAGE;
        }
    };
    let path = match resolve_inventory_path_from_process(parsed.inventory.as_deref()) {
        Ok(p) => p,
        Err(e) => {
            let _ = writeln!(err, "pcai-tb fabric routes: {e}");
            return EXIT_INVALID;
        }
    };
    let inv = match load_inventory(&path) {
        Ok(inv) => inv,
        Err(issue) => {
            let _ = writeln!(err, "pcai-tb fabric routes: {}: {}", path.display(), issue.message);
            return EXIT_INVALID;
        }
    };
    // The ranking relies on validated invariants (route order, jump chains, tailnet overrides).
    let issues = inv.validate();
    if !issues.is_empty() {
        for issue in &issues {
            let _ = writeln!(
                err,
                "pcai-tb fabric routes: {}: {}{}",
                path.display(),
                issue.host.as_deref().map(|h| format!("{h}: ")).unwrap_or_default(),
                issue.message
            );
        }
        let _ = writeln!(
            err,
            "pcai-tb fabric routes: fix the inventory first (pcai-tb inventory validate)"
        );
        return EXIT_INVALID;
    }
    let mut links = Vec::new();
    for p in &parsed.links {
        match read_links(p) {
            Ok(mut l) => links.append(&mut l),
            Err(e) => {
                let _ = writeln!(err, "pcai-tb fabric routes: {e}");
                return EXIT_INVALID;
            }
        }
    }
    let location = parsed.location.unwrap_or_else(|| {
        let _ = writeln!(err, "pcai-tb fabric routes: no --location given; ranking for home");
        Location::Home
    });
    let from = parsed.from.unwrap_or_else(crate::identity::local_hostname);
    match plan_routes(&inv, &from, location, &links, parsed.target.as_deref()) {
        Ok(report) => {
            let text = if parsed.compact {
                serde_json::to_string(&report)
            } else {
                serde_json::to_string_pretty(&report)
            };
            match text {
                Ok(t) => {
                    let _ = writeln!(out, "{t}");
                    EXIT_OK
                }
                Err(e) => {
                    let _ = writeln!(err, "pcai-tb fabric routes: {e}");
                    EXIT_INVALID
                }
            }
        }
        Err(e @ PlanError::UnknownHost(_)) => {
            let _ = writeln!(err, "pcai-tb fabric routes: {e}");
            EXIT_USAGE
        }
        Err(e) => {
            let _ = writeln!(err, "pcai-tb fabric routes: {e}");
            EXIT_USAGE
        }
    }
}
