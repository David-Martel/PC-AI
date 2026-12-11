//! `pcai-tb inventory validate | show | import | schema`.
//!
//! Exit codes: 0 success, 1 validation errors (or import conflicts, refusals, unreadable input),
//! 2 usage error. stdout carries only the JSON (or, for `show` without `--json`, the text) payload;
//! diagnostics go to stderr.

use super::import::{import_files, ImportOutcome, Source, REPORT_SCHEMA_ID};
use super::{json_schema, load_inventory, resolve_inventory_path_from_process, Inventory, Issue, Location};
use serde::Serialize;
use std::io::Write;
use std::path::PathBuf;

/// Exit code for success.
pub const EXIT_OK: i32 = 0;
/// Exit code for validation errors and failed imports.
pub const EXIT_INVALID: i32 = 1;
/// Exit code for usage errors.
pub const EXIT_USAGE: i32 = 2;

/// Schema id of the `validate` result.
pub const VALIDATION_SCHEMA_ID: &str = "pcai.fleet-inventory-validation/1";

/// Usage text, printed for `pcai-tb inventory --help` and after a usage error.
pub const USAGE: &str = "USAGE: pcai-tb inventory <validate|show|import|schema> [OPTIONS]
  validate [--inventory <path>] [--headscale-nodes <nodes.yml>] [--compact]
      Check every rule; prints a pcai.fleet-inventory-validation/1 JSON result. Exit 0 valid, 1 invalid.
      --headscale-nodes also cross-checks tailnet names against headscale-ops inventory/nodes.yml.
  show [--inventory <path>] [--host <name>] [--json] [--compact]
      Print the inventory (or one host, by name or alias). Text by default, JSON with --json.
      Exit 1 when the file is invalid, 2 for an unknown host.
  import --from-fleet-paths <file> --from-thunderbolt-peers <file> [--out <file>] [--prefer <fleet-paths|thunderbolt-peers>] [--compact]
      Merge the two host tables. Prints a pcai.fleet-inventory-import/1 report. Every disagreement is
      listed; without --prefer a conflicted import fails and writes nothing. Retired hosts are refused.
      --out writes the inventory (a backup of an existing file is kept as <file>.before-pcai-<sha8>).
  schema
      Print the JSON Schema generated from the Rust types (Config/fleet-inventory.schema.json).
  The inventory file is --inventory (alias --file), else $PCAI_FLEET_INVENTORY, else the first that exists of
  %LOCALAPPDATA%/PC-AI/fleet-inventory.json (Windows) or $XDG_CONFIG_HOME/pcai/fleet-inventory.json (elsewhere),
  then ~/.machine/fleet-inventory.json. It is private and never committed; there is no built-in host data.";

#[derive(Serialize)]
struct ValidationResult<'a> {
    schema: &'static str,
    file: String,
    valid: bool,
    hosts: usize,
    errors: &'a [Issue],
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ImportReport<'a> {
    schema: &'static str,
    ok: bool,
    hosts: usize,
    conflicts: &'a [super::import::Conflict],
    notes: &'a [super::import::Note],
    refused: &'a [super::import::Refusal],
    errors: &'a [Issue],
    written: Option<String>,
    backup: Option<String>,
}

struct Args {
    file: Option<PathBuf>,
    headscale_nodes: Option<PathBuf>,
    host: Option<String>,
    json: bool,
    compact: bool,
    from_fleet_paths: Option<PathBuf>,
    from_thunderbolt_peers: Option<PathBuf>,
    out: Option<PathBuf>,
    prefer: Option<Source>,
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut parsed = Args {
        file: None,
        headscale_nodes: None,
        host: None,
        json: false,
        compact: false,
        from_fleet_paths: None,
        from_thunderbolt_peers: None,
        out: None,
        prefer: None,
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let value = |i: &mut usize| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .filter(|v| !v.starts_with("--"))
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--file" | "--inventory" => parsed.file = Some(PathBuf::from(value(&mut i)?)),
            "--headscale-nodes" => parsed.headscale_nodes = Some(PathBuf::from(value(&mut i)?)),
            "--host" => parsed.host = Some(value(&mut i)?),
            "--json" => parsed.json = true,
            "--compact" => parsed.compact = true,
            "--from-fleet-paths" => parsed.from_fleet_paths = Some(PathBuf::from(value(&mut i)?)),
            "--from-thunderbolt-peers" => parsed.from_thunderbolt_peers = Some(PathBuf::from(value(&mut i)?)),
            "--out" => parsed.out = Some(PathBuf::from(value(&mut i)?)),
            "--prefer" => {
                let raw = value(&mut i)?;
                parsed.prefer = Some(
                    Source::parse(&raw)
                        .ok_or_else(|| format!("--prefer must be fleet-paths or thunderbolt-peers, not '{raw}'"))?,
                );
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }
    Ok(parsed)
}

fn emit<T: Serialize>(out: &mut dyn Write, value: &T, compact: bool) -> std::io::Result<()> {
    let text = if compact {
        serde_json::to_string(value)
    } else {
        serde_json::to_string_pretty(value)
    }
    .map_err(std::io::Error::other)?;
    writeln!(out, "{text}")
}

fn usage_error(err: &mut dyn Write, message: &str) -> i32 {
    // A closed stderr cannot be reported anywhere else, so the write result is intentionally dropped.
    let _ = writeln!(err, "error: {message}\n{USAGE}");
    EXIT_USAGE
}

/// Runs `pcai-tb inventory <args>`; `args` excludes the word `inventory`.
pub fn run(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let Some(sub) = args.first().map(|s| s.to_ascii_lowercase()) else {
        return usage_error(err, "missing subcommand");
    };
    if matches!(sub.as_str(), "--help" | "-h" | "help") {
        return writeln!(out, "{USAGE}").map_or(EXIT_INVALID, |()| EXIT_OK);
    }
    let parsed = match parse_args(&args[1..]) {
        Ok(p) => p,
        Err(message) => return usage_error(err, &message),
    };
    let result = match sub.as_str() {
        "validate" => run_validate(&parsed, out, err),
        "show" => run_show(&parsed, out, err),
        "import" => run_import(&parsed, out, err),
        "schema" => json_schema()
            .map_err(std::io::Error::other)
            .and_then(|schema| emit(out, &schema, false))
            .map(|()| EXIT_OK),
        other => return usage_error(err, &format!("unknown inventory subcommand '{other}'")),
    };
    match result {
        Ok(code) => code,
        Err(e) => {
            let _ = writeln!(err, "error: {e}");
            EXIT_INVALID
        }
    }
}

fn inventory_path(parsed: &Args) -> Result<PathBuf, String> {
    parsed.file.clone().as_deref().map_or_else(
        || resolve_inventory_path_from_process(None),
        |f| resolve_inventory_path_from_process(Some(f)),
    )
}

fn run_validate(parsed: &Args, out: &mut dyn Write, err: &mut dyn Write) -> std::io::Result<i32> {
    let path = match inventory_path(parsed) {
        Ok(p) => p,
        Err(m) => return Ok(usage_error(err, &m)),
    };
    let (hosts, errors) = match load_inventory(&path) {
        Ok(inv) => {
            let mut errors = inv.validate();
            if let Some(nodes_path) = &parsed.headscale_nodes {
                errors.extend(cross_check_file(&inv, nodes_path));
            }
            (inv.hosts.len(), errors)
        }
        Err(issue) => (0, vec![issue]),
    };
    let result = ValidationResult {
        schema: VALIDATION_SCHEMA_ID,
        file: path.display().to_string(),
        valid: errors.is_empty(),
        hosts,
        errors: &errors,
    };
    emit(out, &result, parsed.compact)?;
    Ok(if errors.is_empty() { EXIT_OK } else { EXIT_INVALID })
}

/// Reads headscale `nodes.yml` and cross-checks the inventory's tailnet names against it.
fn cross_check_file(inv: &Inventory, path: &std::path::Path) -> Vec<Issue> {
    let read_failed = |why: String| {
        vec![Issue {
            code: super::IssueCode::ReadFailed,
            host: None,
            message: format!("{}: {why}", path.display()),
        }]
    };
    match std::fs::read_to_string(path) {
        Err(e) => read_failed(e.to_string()),
        Ok(text) => match super::headscale::parse_nodes(&text) {
            Err(why) => vec![Issue {
                code: super::IssueCode::Parse,
                host: None,
                message: format!("{}: {why}", path.display()),
            }],
            Ok(nodes) => super::headscale::cross_check(inv, &nodes),
        },
    }
}

fn run_show(parsed: &Args, out: &mut dyn Write, err: &mut dyn Write) -> std::io::Result<i32> {
    let path = match inventory_path(parsed) {
        Ok(p) => p,
        Err(m) => return Ok(usage_error(err, &m)),
    };
    let inventory = match load_inventory(&path) {
        Ok(inv) => inv,
        Err(issue) => {
            writeln!(err, "error: {}: {}", issue.code_name(), issue.message)?;
            return Ok(EXIT_INVALID);
        }
    };
    let issues = inventory.validate();
    if !issues.is_empty() {
        for issue in &issues {
            writeln!(err, "error: {}: {}", issue.code_name(), issue.message)?;
        }
        writeln!(err, "{} validation error(s) in {}", issues.len(), path.display())?;
        return Ok(EXIT_INVALID);
    }
    let mut shown = inventory.clone();
    if let Some(wanted) = &parsed.host {
        let Some(host) = inventory.find_host(wanted) else {
            return Ok(usage_error(
                err,
                &format!("no host named '{wanted}' in {}", path.display()),
            ));
        };
        shown.hosts = vec![host.clone()];
    }
    if parsed.json {
        emit(out, &shown, parsed.compact)?;
    } else {
        write!(out, "{}", render_text(&shown))?;
    }
    Ok(EXIT_OK)
}

fn location_label(locations: &[Location]) -> String {
    locations
        .iter()
        .map(|l| match l {
            Location::Home => "home",
            Location::Away => "away",
            Location::Any => "any",
        })
        .collect::<Vec<_>>()
        .join("+")
}

/// Plain-text rendering used by `show` without `--json`.
#[must_use]
pub fn render_text(inv: &Inventory) -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    let join = |kinds: &[super::RouteKind]| kinds.iter().map(|k| k.as_str()).collect::<Vec<_>>().join(" > ");
    let order = &inv.policy.route_order_default;
    let _ = writeln!(s, "{}  ({} host(s))", inv.schema, inv.hosts.len());
    let _ = writeln!(
        s,
        "policy: home order {}; away order {}; probe budget {} ms; home when the default gateway MAC matches one of {} gateway(s)",
        join(&order.home),
        join(&order.away),
        inv.policy.probe_budget_ms,
        inv.policy.location.gateways.len()
    );
    for host in &inv.hosts {
        let _ = write!(s, "\n{}", host.name);
        if let Some(os) = host.os {
            let _ = write!(s, " ({})", format!("{os:?}").to_ascii_lowercase());
        }
        if let Some(status) = host.status.filter(|st| *st != super::HostStatus::Active) {
            let _ = write!(s, " [{}]", format!("{status:?}").to_ascii_lowercase());
        }
        let _ = writeln!(s);
        if !host.aliases.is_empty() {
            let _ = writeln!(s, "  aliases: {}", host.aliases.join(", "));
        }
        let _ = writeln!(s, "  host key alias: {}", host.identity.host_key_alias);
        let mut routes: Vec<_> = host.routes.iter().collect();
        routes.sort_by_key(|r| r.priority);
        for route in routes {
            let _ = write!(
                s,
                "  {:>4}  {:<17} {:<10} {}",
                route.priority,
                route.kind.as_str(),
                location_label(&route.locations),
                route.address.as_deref().unwrap_or("(derived)")
            );
            if let Some(via) = &route.via_host {
                let _ = write!(s, "  [via {via}]");
            }
            if let Some(probe) = &route.probe {
                let _ = write!(s, "  [probe {probe}]");
            }
            let _ = writeln!(s);
        }
        let services: Vec<String> = host
            .services
            .entries()
            .into_iter()
            .map(|(name, svc)| {
                let ports: Vec<String> = svc.ports.iter().map(u16::to_string).collect();
                format!("{name} {}", ports.join("/"))
            })
            .collect();
        if !services.is_empty() {
            let _ = writeln!(s, "  services: {}", services.join("; "));
        }
        if let Some(wake) = &host.wake {
            let _ = writeln!(s, "  wake-on-lan: {}", wake.macs.join(", "));
        }
    }
    for link in &inv.peer_links {
        let _ = writeln!(s, "\nusb4 link {}: {} <-> {}", link.id, link.a, link.b);
    }
    s
}

fn run_import(parsed: &Args, out: &mut dyn Write, err: &mut dyn Write) -> std::io::Result<i32> {
    let (Some(fp), Some(tb)) = (&parsed.from_fleet_paths, &parsed.from_thunderbolt_peers) else {
        return Ok(usage_error(
            err,
            "import needs --from-fleet-paths and --from-thunderbolt-peers",
        ));
    };
    let outcome: ImportOutcome = import_files(fp, tb, parsed.prefer);
    let mut written = None;
    let mut backup = None;
    let mut errors = outcome.errors.clone();
    if let (Some(inventory), Some(path)) = (&outcome.inventory, &parsed.out) {
        let mut text = serde_json::to_string_pretty(inventory).map_err(std::io::Error::other)?;
        text.push('\n');
        match crate::ssh_config::write_with_backup(path, &text) {
            Ok(b) => {
                written = Some(path.display().to_string());
                backup = b.map(|b| b.display().to_string());
            }
            Err(e) => errors.push(Issue {
                code: super::IssueCode::ReadFailed,
                host: None,
                message: format!("could not write {}: {e}", path.display()),
            }),
        }
    }
    let unresolved = outcome.conflicts.iter().any(|c| c.resolution.is_none());
    let ok = outcome.inventory.is_some() && errors.is_empty() && outcome.refused.is_empty() && !unresolved;
    let report = ImportReport {
        schema: REPORT_SCHEMA_ID,
        ok,
        hosts: outcome.inventory.as_ref().map_or(0, |i| i.hosts.len()),
        conflicts: &outcome.conflicts,
        notes: &outcome.notes,
        refused: &outcome.refused,
        errors: &errors,
        written,
        backup,
    };
    emit(out, &report, parsed.compact)?;
    if unresolved {
        writeln!(
            err,
            "import refused: {} conflict(s) between the two files; review the report, then rerun with --prefer fleet-paths or --prefer thunderbolt-peers",
            outcome.conflicts.iter().filter(|c| c.resolution.is_none()).count()
        )?;
    }
    Ok(if ok { EXIT_OK } else { EXIT_INVALID })
}
