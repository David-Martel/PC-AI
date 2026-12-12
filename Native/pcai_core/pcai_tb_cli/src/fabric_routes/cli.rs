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

/// Usage text of `fabric discover`.
pub const DISCOVER_USAGE: &str = "USAGE: pcai-tb fabric discover [OPTIONS]
  Probes every other inventory host from this one and prints a pcai.fabric-links/1 file for
  `fabric routes --links`. Each LAN-kind and tailnet route that applies at the location is probed at its
  address. USB4 is probed at the other end of the pairwise /30 of the two hosts when this host's end is on
  one of its live USB4 interfaces and the OS routes the other end out from it, so a cable no inventory entry
  declares is found too; a declared USB4 link whose cable is absent, or a /30 the OS routes elsewhere, is
  recorded down without a dial. A probe reads the SSH host
  key over TCP (no ssh client, no login) and is `up` only when a key arrived within --timeout-ms. The key
  is judged against the host's hostKeyFingerprints, else the known_hosts pins for its alias.
  Run it on every host and pass every file to `fabric routes`: a relay is only offered where the relay's
  own file shows its cable.
  --inventory <path>    Fleet inventory (then $PCAI_FLEET_INVENTORY, then the per-OS default)
  --from <host>         This host's inventory name (default: this computer)
  --location <l>        home or away (default home)
  --target <host>       Only this target
  --known-hosts <path>  known_hosts file for pins (repeatable; default ~/.ssh/known_hosts files)
  --timeout-ms <n>      Per-probe budget, 100..=60000 (default 3000)
  --no-usb4             Do not measure USB4: no USB4 probes or observations at all
  --out <path>          Write the file here (replaced atomically) instead of stdout
  --compact             Single-line JSON
  Exit codes: 0 written (down hops are data, not errors), 1 invalid input or unwritable output, 2 usage.
  Docs: docs/networking/fabric-routes.md";

struct DiscoverArgs {
    inventory: Option<PathBuf>,
    from: Option<String>,
    location: Location,
    target: Option<String>,
    known_hosts: Vec<PathBuf>,
    timeout_ms: u64,
    usb4: bool,
    out: Option<PathBuf>,
    compact: bool,
}

fn parse_discover(args: &[String]) -> Result<Option<DiscoverArgs>, String> {
    let mut out = DiscoverArgs {
        inventory: None,
        from: None,
        location: Location::Home,
        target: None,
        known_hosts: Vec::new(),
        timeout_ms: 3000,
        usb4: true,
        out: None,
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
                out.location = match raw.to_ascii_lowercase().as_str() {
                    "home" => Location::Home,
                    "away" => Location::Away,
                    _ => return Err(format!("--location must be home or away, not '{raw}'")),
                };
            }
            "--target" => out.target = Some(value(&mut i, flag)?),
            "--known-hosts" => out.known_hosts.push(PathBuf::from(value(&mut i, flag)?)),
            "--timeout-ms" => {
                let raw = value(&mut i, flag)?;
                out.timeout_ms = raw
                    .parse::<u64>()
                    .ok()
                    .filter(|n| (100..=60_000).contains(n))
                    .ok_or_else(|| format!("--timeout-ms must be 100..=60000, not '{raw}'"))?;
            }
            "--no-usb4" => out.usb4 = false,
            "--out" => out.out = Some(PathBuf::from(value(&mut i, flag)?)),
            "--compact" => out.compact = true,
            other => return Err(format!("unknown fabric discover option '{other}'")),
        }
        i += 1;
    }
    Ok(Some(out))
}

/// Runs `pcai-tb fabric discover <args>`; returns the exit code.
pub async fn run_discover(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    use super::discover::{observe, probe_plan, HostPins, SystemResolve};
    use crate::known_hosts::{default_known_hosts_files, load_known_hosts, pinned_keys_for};
    use crate::ssh_connect::{live_usb4_interfaces, TcpDialer};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    let parsed = match parse_discover(args) {
        Ok(Some(p)) => p,
        Ok(None) => {
            let _ = writeln!(out, "{DISCOVER_USAGE}");
            return EXIT_OK;
        }
        Err(e) => {
            let _ = writeln!(err, "pcai-tb fabric discover: {e}\n{DISCOVER_USAGE}");
            return EXIT_USAGE;
        }
    };
    let path = match resolve_inventory_path_from_process(parsed.inventory.as_deref()) {
        Ok(p) => p,
        Err(e) => {
            let _ = writeln!(err, "pcai-tb fabric discover: {e}");
            return EXIT_INVALID;
        }
    };
    let inv = match load_inventory(&path) {
        Ok(inv) => inv,
        Err(issue) => {
            let _ = writeln!(err, "pcai-tb fabric discover: {}: {}", path.display(), issue.message);
            return EXIT_INVALID;
        }
    };
    let from_raw = parsed.from.unwrap_or_else(crate::identity::local_hostname);
    let Some(origin) = inv.find_host(&from_raw).map(|h| h.name.to_ascii_lowercase()) else {
        let _ = writeln!(
            err,
            "pcai-tb fabric discover: host '{from_raw}' is not in the inventory (pass --from)"
        );
        return EXIT_USAGE;
    };
    // This host's addresses on live USB4 interfaces: a USB4 probe needs its end of the /30 here. With
    // `--no-usb4`, or no live USB4 interface read, USB4 is not measured and nothing about it is recorded.
    let live = if parsed.usb4 {
        live_usb4_interfaces()
    } else {
        Vec::new()
    };
    let usb4_local: Option<std::collections::HashSet<std::net::IpAddr>> =
        (!live.is_empty()).then(|| live.into_iter().flat_map(|i| i.addresses).collect());
    let probes = match probe_plan(
        &inv,
        &origin,
        parsed.location,
        usb4_local.as_ref(),
        parsed.target.as_deref(),
        &crate::ssh_connect::os_egress_source,
    ) {
        Ok(p) => p,
        Err(e) => {
            let _ = writeln!(err, "pcai-tb fabric discover: {e}");
            return EXIT_USAGE;
        }
    };
    let files = if parsed.known_hosts.is_empty() {
        default_known_hosts_files()
    } else {
        parsed.known_hosts.clone()
    };
    let lines = load_known_hosts(&files);
    let pins: BTreeMap<String, HostPins> = inv
        .hosts
        .iter()
        .map(|h| {
            (
                h.name.to_ascii_lowercase(),
                HostPins {
                    fingerprints: h.identity.host_key_fingerprints.clone(),
                    known: pinned_keys_for(&h.identity.host_key_alias, &lines),
                },
            )
        })
        .collect();
    let _ = writeln!(
        err,
        "pcai-tb fabric discover: {} probes from {origin} ({} over cabled USB4{})",
        probes.len(),
        probes
            .iter()
            .filter(|p| p.kind == crate::inventory::RouteKind::Usb4 && p.absent.is_none())
            .count(),
        if usb4_local.is_none() {
            "; USB4 not measured"
        } else {
            ""
        }
    );
    let now = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let links = observe(
        Arc::new(TcpDialer),
        Arc::new(SystemResolve),
        &origin,
        probes,
        &pins,
        std::time::Duration::from_millis(parsed.timeout_ms),
        &now,
    )
    .await;
    let set = LinkSet {
        schema: LINKS_SCHEMA.to_string(),
        links,
    };
    let text = if parsed.compact {
        serde_json::to_string(&set)
    } else {
        serde_json::to_string_pretty(&set)
    };
    let text = match text {
        Ok(t) => t,
        Err(e) => {
            let _ = writeln!(err, "pcai-tb fabric discover: {e}");
            return EXIT_INVALID;
        }
    };
    match parsed.out {
        None => {
            let _ = writeln!(out, "{text}");
            EXIT_OK
        }
        Some(dest) => match write_replacing(&dest, format!("{text}\n").as_bytes()) {
            Ok(()) => EXIT_OK,
            Err(e) => {
                let _ = writeln!(err, "pcai-tb fabric discover: {}: {e}", dest.display());
                EXIT_INVALID
            }
        },
    }
}

/// Writes `bytes` to a sibling temporary file, then renames it over `dest`.
fn write_replacing(dest: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut tmp = dest.as_os_str().to_owned();
    tmp.push(format!(".tmp-{}", std::process::id()));
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, dest).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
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
        Some("discover") => {
            let _ = writeln!(
                err,
                "pcai-tb fabric discover: run from the pcai-tb binary (it needs the async runtime)"
            );
            return EXIT_USAGE;
        }
        Some("-h" | "--help") | None => {
            let _ = writeln!(out, "{USAGE}\n\n{DISCOVER_USAGE}");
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
