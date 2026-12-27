//! `pcai-tb ssh-config` and `pcai-tb ssh-known-hosts --seed`.
//!
//! `ssh-config` renders `~/.ssh/config.d/pcai-fleet.conf` from the registry's `fleetPeers`: per
//! host, `<host>` (every path class), `<host>-tb`, `<host>-lan` and `<host>-ts` (one class each),
//! all routed through `pcai-tb connect` and verified against `HostKeyAlias <host>`, or the peer's
//! registry `hostKeyAlias`. No IP literal is ever written. `HostName` is the LAN FQDN, shown by ssh
//! but unused because the ProxyCommand makes the connection.
//!
//! ssh takes the first value it reads for each option, and an `Include` inside a `Host` or
//! `Match` block is conditional on that block. So the installer (`--install-include`) puts the
//! `Include` at the top level, before the first `Host`/`Match` line, and removes later copies.

use crate::fabric_routes::{RouteStatus, RoutesReport};
use crate::identity::{canonicalize_peer_name, load_peer_registry, local_hostname, PeerRegistryEntry};
use crate::inventory::RouteKind;
use crate::known_hosts::{default_known_hosts_files, home_dir, load_known_hosts, plan_seed, SeedPlan, SeedSource};
use crate::ssh_connect::PathClass;
use crate::ssh_connect::{DEFAULT_LAN_DOMAIN, DEFAULT_TAILNET_DOMAIN};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// File name of the generated fragment.
pub const FRAGMENT_NAME: &str = "pcai-fleet.conf";

/// Relays per target, as `connect --via` specs (`<relay>:<usb4|lan>`), best first. Keyed by the
/// target's registry name.
pub type RelayMap = BTreeMap<String, Vec<String>>;

/// Default cap on relays per host. `connect` gives the direct race and each relay 15 s by default,
/// so two relays leave the tailnet about 10 s of the fragment's 55 s deadline.
pub const DEFAULT_MAX_RELAYS: usize = 2;

/// Inputs for rendering the fragment.
#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub pcai_tb: PathBuf,
    pub known_hosts: PathBuf,
    pub connect_timeout_s: u32,
    pub lan_domain: String,
    pub registry_path: PathBuf,
    pub skip_host: Option<String>,
    /// `--via` relays added to each host's bare alias (from [`relays_from_routes`]).
    pub relays: RelayMap,
    /// One comment line saying where the relays came from, for the header.
    pub relay_source: Option<String>,
    /// Client key for every fleet host. With it the shared block sets `IdentityFile`,
    /// `IdentitiesOnly yes` and `IdentityAgent none`: Windows ssh-agent refuses to sign for an ssh
    /// started inside an sshd (network logon) session, as on a host driven over ssh by an agent or a
    /// script; the relay ssh that `connect` starts inherits that session too.
    pub identity_file: Option<PathBuf>,
}

/// A host name that is safe to place unquoted on a ProxyCommand line.
fn plain_host_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('-')
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.')
}

/// The `--via` spelling of a hop kind `connect` dials for the same address `fabric discover` verified.
fn dialable(kind: RouteKind) -> Option<&'static str> {
    match kind {
        RouteKind::Usb4 => Some("usb4"),
        RouteKind::Lan => Some("lan"),
        _ => None,
    }
}

/// Picks each target's relays from a `fabric routes` report: relay routes that are viable **and**
/// verified (an observation saw the pinned key on both hops), in rank order, at most `max` per
/// target, one per relay host. Host names are mapped to registry names, because `--via <relay>`
/// is dialled as the relay's ssh alias; a relay or target not in the registry is skipped. A
/// route with either hop other than USB4 or `lan` is skipped: `connect` dials a relay, and a relay
/// dials the target, at the /30 or the registry's LAN name, so a `lan10g`, `iot`, tailnet or jump hop
/// was verified at an address the ProxyCommand would not use.
#[must_use]
pub fn relays_from_routes(report: &RoutesReport, peers: &[PeerRegistryEntry], max: usize) -> RelayMap {
    let in_registry = |raw: &str| {
        let name = canonicalize_peer_name(raw, peers);
        peers.iter().any(|p| p.name.eq_ignore_ascii_case(&name)).then_some(name)
    };
    let mut out = RelayMap::new();
    for target in &report.targets {
        let Some(host) = in_registry(&target.host) else {
            continue;
        };
        let mut routes: Vec<_> = target.routes.iter().collect();
        routes.sort_by_key(|r| r.rank);
        let mut specs: Vec<String> = Vec::new();
        for route in routes {
            if specs.len() >= max {
                break;
            }
            if route.class != "relay" || route.status != RouteStatus::Viable || !route.verified {
                continue;
            }
            let (Some(via), [first, second]) = (route.via.as_deref(), route.hops.as_slice()) else {
                continue;
            };
            // One rule for both hops: `connect` dials a relay, and a relay dials the target, over USB4 (the
            // /30) or the registry's LAN name. A `lan10g` or `iot` hop was verified at another address.
            let (Some(_), Some(kind)) = (dialable(first.kind), dialable(second.kind)) else {
                continue;
            };
            let Some(relay) = in_registry(via).filter(|r| *r != host && plain_host_name(r)) else {
                continue;
            };
            if specs.iter().any(|s| s.split(':').next() == Some(relay.as_str())) {
                continue;
            }
            specs.push(format!("{relay}:{kind}"));
        }
        if !specs.is_empty() {
            out.insert(host, specs);
        }
    }
    out
}

/// Forward slashes and quotes, so one string works for Win32-OpenSSH and POSIX ssh.
fn ssh_path(p: &Path) -> String {
    format!("\"{}\"", p.to_string_lossy().replace('\\', "/"))
}

/// A path for an ssh_config *file* keyword (`Include`, `UserKnownHostsFile`): `~/...` under the
/// home directory, which both Win32-OpenSSH and Git for Windows' MSYS ssh expand (MSYS ssh reads a
/// `C:/...` Include as relative to ~/.ssh and silently skips it), else a quoted forward-slash path.
#[must_use]
pub fn ssh_file_path(p: &Path) -> String {
    if let Some(home) = home_dir() {
        if let Ok(rel) = p.strip_prefix(&home) {
            let rel = rel.to_string_lossy().replace('\\', "/");
            if !rel.contains(' ') && !rel.is_empty() {
                return format!("~/{rel}");
            }
        }
    }
    ssh_path(p)
}

/// The four aliases for a host, in Host-block order: (alias, `--path` value).
#[must_use]
pub fn host_aliases(peer: &PeerRegistryEntry) -> Vec<(String, Option<&'static str>)> {
    let name = peer.name.to_ascii_lowercase();
    let tb = peer
        .tb_host_alias
        .clone()
        .filter(|a| !a.trim().is_empty())
        .unwrap_or_else(|| format!("{name}-tb"));
    vec![
        (tb, Some("usb4")),
        (format!("{name}-lan"), Some("lan")),
        (format!("{name}-ts"), Some("tailnet")),
        (name, None),
    ]
}

/// Renders the fragment. Hosts appear in registry order; the local host is skipped.
///
/// # Errors
/// Fails when the registry path cannot be represented by a portable ProxyCommand argument.
pub fn render_fragment(peers: &[PeerRegistryEntry], opts: &RenderOptions) -> anyhow::Result<String> {
    let registry = opts
        .registry_path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("SSH registry path must be UTF-8"))?;
    // Double quotes work for both Win32-OpenSSH and the shell used by POSIX and Git for
    // Windows OpenSSH. Refuse shell expansions or a second config line in a path.
    anyhow::ensure!(
        !registry.chars().any(|c| c.is_control() || matches!(c, '"' | '$' | '`'))
            && (cfg!(windows) || !registry.contains('\\')),
        "SSH registry path contains a character unsupported by the portable ProxyCommand quoting"
    );
    let registry = registry.replace('\\', "/");
    // OpenSSH expands tokens before starting the subprocess, even inside quotes.
    let registry_arg = registry.replace('%', "%%");
    let mut out = String::new();
    out.push_str("# Generated by `pcai-tb ssh-config` from ");
    out.push_str(&registry);
    out.push_str(". Do not edit; regenerate instead.\n");
    out.push_str("# Include this file at the TOP LEVEL of ~/.ssh/config, before any Host or Match line:\n");
    out.push_str(
        "# an Include inside a Host block only applies to that block. See docs/networking/ssh-resolution.md.\n",
    );
    out.push_str("# No address literal appears here: `pcai-tb connect` finds the path and checks the host key.\n");
    if let Some(source) = opts.relay_source.as_deref() {
        let one_line: String = source.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
        out.push_str(&format!("# {one_line}\n"));
    }
    let identity = match opts.identity_file.as_deref() {
        Some(p) => {
            let s = p
                .to_str()
                .ok_or_else(|| anyhow::anyhow!("identity file path must be UTF-8"))?;
            anyhow::ensure!(
                !s.chars().any(|c| c.is_control() || c == '"' || c == '%'),
                "identity file path contains a character ssh_config cannot carry"
            );
            Some(ssh_file_path(p))
        }
        None => None,
    };
    let deadline_ms = u64::from(opts.connect_timeout_s.saturating_sub(5).max(5)) * 1000;
    for peer in peers {
        let name = peer.name.to_ascii_lowercase();
        if opts.skip_host.as_deref().is_some_and(|s| s.eq_ignore_ascii_case(&name)) {
            continue;
        }
        let port = peer.ssh_port.unwrap_or(22);
        // A class the registry's `paths` leaves out gets no pinned alias (its `--path` would override the
        // registry) and no relay whose second hop uses it.
        let allows = |class: &str| {
            peer.paths
                .as_ref()
                .is_none_or(|p| PathClass::parse(class).is_ok_and(|c| p.contains(&c)))
        };
        let aliases: Vec<_> = host_aliases(peer)
            .into_iter()
            .filter(|(_, path)| path.is_none_or(allows))
            .collect();
        out.push_str(&format!(
            "\n# {name}: port {port}{}\n",
            peer.node_id_hex
                .as_deref()
                .map(|n| format!(", nodeIdHex {n}"))
                .unwrap_or_default()
        ));
        // Relays go on the bare alias only; `-tb`, `-lan` and `-ts` stay one path class each.
        let via: String = opts
            .relays
            .get(&name)
            .into_iter()
            .flatten()
            .filter(|spec| match spec.split_once(':') {
                Some((relay, kind)) => plain_host_name(relay) && matches!(kind, "usb4" | "lan"),
                None => plain_host_name(spec),
            })
            .filter(|spec| allows(spec.split_once(':').map_or("usb4", |(_, kind)| kind)))
            .map(|spec| format!(" --via {spec}"))
            .collect();
        for (alias, path) in &aliases {
            out.push_str(&format!("Host {alias}\n"));
            out.push_str(&format!(
                "    ProxyCommand {} connect {name} --port %p{}{} --registry \"{registry_arg}\" --known-hosts {} --deadline-ms {deadline_ms}\n",
                ssh_path(&opts.pcai_tb),
                path.map(|p| format!(" --path {p}")).unwrap_or_default(),
                if path.is_none() { via.as_str() } else { "" },
                ssh_path(&opts.known_hosts),
            ));
        }
        // The canonical name first, then the path-restricted aliases.
        let mut all: Vec<&str> = aliases.iter().map(|(a, _)| a.as_str()).collect();
        all.rotate_right(1);
        out.push_str(&format!("Host {}\n", all.join(" ")));
        out.push_str(&format!("    HostName {name}.{}\n", opts.lan_domain.trim_matches('.')));
        out.push_str(&format!("    HostKeyAlias {}\n", peer.key_name()));
        out.push_str(&format!("    Port {port}\n"));
        if let Some(user) = peer.ssh_user.as_deref().filter(|u| !u.trim().is_empty()) {
            out.push_str(&format!("    User {user}\n"));
        }
        if let Some(identity) = identity.as_deref() {
            out.push_str(&format!("    IdentityFile {identity}\n"));
            out.push_str("    IdentitiesOnly yes\n");
            out.push_str("    IdentityAgent none\n");
        }
        out.push_str("    StrictHostKeyChecking yes\n");
        out.push_str(&format!(
            "    UserKnownHostsFile {}\n",
            ssh_file_path(&opts.known_hosts)
        ));
        out.push_str("    UpdateHostKeys no\n");
        out.push_str("    CheckHostIP no\n");
        out.push_str(&format!("    ConnectTimeout {}\n", opts.connect_timeout_s));
    }
    Ok(out)
}

/// What `place_include` did.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum IncludeChange {
    AlreadyTopLevel,
    Inserted,
    /// An Include existed only inside a Host/Match block (conditional); moved to the top level.
    MovedToTopLevel,
}

fn keyword(line: &str) -> String {
    line.trim_start()
        .split(|c: char| c.is_whitespace() || c == '=')
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase()
}

/// The operands of a directive line, verbatim (quotes kept), split on whitespace outside double
/// quotes, after the keyword and its whitespace or `=` separator.
fn operands(line: &str) -> Vec<&str> {
    let trimmed = line.trim_start();
    let kw_len = trimmed
        .find(|c: char| c.is_whitespace() || c == '=')
        .unwrap_or(trimmed.len());
    let rest = trimmed[kw_len..].trim_start_matches(|c: char| c.is_whitespace() || c == '=');
    let mut out = Vec::new();
    let mut start = None;
    let mut quoted = false;
    for (i, c) in rest.char_indices() {
        if c == '"' {
            quoted = !quoted;
        }
        if c.is_whitespace() && !quoted {
            if let Some(s) = start.take() {
                out.push(&rest[s..i]);
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        out.push(&rest[s..]);
    }
    out
}

/// Ensures `Include <fragment>` is a top-level directive placed before the first `Host` or
/// `Match` line, and that no later copy remains. Returns the new text and what changed.
///
/// An `Include` line can name several files. Only the operand naming the fragment (by file name)
/// is moved; the line keeps its other operands where it was, so `Include work.conf
/// pcai-fleet.conf` inside `Host *` becomes `Include work.conf` there.
#[must_use]
pub fn place_include(config: &str, fragment: &Path) -> (String, IncludeChange) {
    let target = ssh_file_path(fragment);
    let file_name = fragment
        .file_name()
        .map(|f| f.to_string_lossy().to_string())
        .unwrap_or_else(|| FRAGMENT_NAME.to_string());
    let lines: Vec<&str> = config.lines().collect();
    let first_block = lines
        .iter()
        .position(|l| matches!(keyword(l).as_str(), "host" | "match"))
        .unwrap_or(lines.len());
    let names_fragment = |op: &str| {
        let op = op.trim_matches('"').replace('\\', "/");
        op.rsplit('/').next() == Some(file_name.as_str())
    };
    let is_ours = |l: &str| keyword(l) == "include" && operands(l).into_iter().any(names_fragment);
    let top_level = lines[..first_block].iter().any(|l| is_ours(l));
    let later = lines[first_block..].iter().any(|l| is_ours(l));
    if top_level && !later {
        return (config.to_string(), IncludeChange::AlreadyTopLevel);
    }
    let mut out: Vec<String> = Vec::with_capacity(lines.len() + 2);
    if !top_level {
        out.push(
            "# pcai-tb fleet paths; must stay above every Host/Match block (docs/networking/ssh-resolution.md)"
                .to_string(),
        );
        out.push(format!("Include {target}"));
    }
    for (i, l) in lines.iter().enumerate() {
        if i >= first_block && is_ours(l) {
            let others: Vec<&str> = operands(l).into_iter().filter(|op| !names_fragment(op)).collect();
            if !others.is_empty() {
                let indent = &l[..l.len() - l.trim_start().len()];
                out.push(format!("{indent}Include {}", others.join(" ")));
            }
            continue;
        }
        out.push((*l).to_string());
    }
    let mut text = out.join("\n");
    text.push('\n');
    let change = if later {
        IncludeChange::MovedToTopLevel
    } else {
        IncludeChange::Inserted
    };
    (text, change)
}

/// Host patterns from a config file and the files it includes, for overlap reporting.
#[must_use]
pub fn configured_host_patterns(config_path: &Path, depth: usize) -> Vec<(PathBuf, String)> {
    let Ok(text) = std::fs::read_to_string(config_path) else {
        return Vec::new();
    };
    let ssh_dir = home_dir().map(|h| h.join(".ssh")).unwrap_or_default();
    let mut out = Vec::new();
    for line in text.lines() {
        let kw = keyword(line);
        let rest: Vec<String> = line
            .trim_start()
            .get(kw.len()..)
            .unwrap_or_default()
            .trim_start_matches(|c: char| c.is_whitespace() || c == '=')
            .split_whitespace()
            .map(|s| s.trim_matches('"').to_string())
            .collect();
        if kw == "host" {
            out.extend(rest.into_iter().map(|p| (config_path.to_path_buf(), p)));
        } else if kw == "include" && depth < 4 {
            for inc in rest {
                let expanded = if let Some(r) = inc.strip_prefix("~/") {
                    home_dir().unwrap_or_default().join(r)
                } else if Path::new(&inc).is_absolute() {
                    PathBuf::from(&inc)
                } else {
                    ssh_dir.join(&inc)
                };
                if expanded
                    .file_name()
                    .is_some_and(|f| f.to_string_lossy() == FRAGMENT_NAME)
                {
                    continue;
                }
                out.extend(configured_host_patterns(&expanded, depth + 1));
            }
        }
    }
    out
}

/// Writes `text` to `path` through a temporary file, after copying any existing non-empty file
/// to `<path>.before-pcai-<sha8>` (named by content hash, never by date).
///
/// # Errors
/// Fails when the backup or the write fails.
pub fn write_with_backup(path: &Path, text: &str) -> anyhow::Result<Option<PathBuf>> {
    use sha2::{Digest, Sha256};
    let mut backup = None;
    let old = std::fs::read(path).unwrap_or_default();
    if old == text.as_bytes() {
        return Ok(None);
    }
    if !old.is_empty() {
        let tag = hex::encode(&Sha256::digest(&old)[..4]);
        let name = format!(
            "{}.before-pcai-{tag}",
            path.file_name()
                .map(|f| f.to_string_lossy().to_string())
                .unwrap_or_default()
        );
        let b = path.with_file_name(name);
        if !b.exists() {
            std::fs::write(&b, &old)?;
        }
        backup = Some(b);
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)?;
    Ok(backup)
}

fn default_pcai_tb() -> PathBuf {
    let home = home_dir().unwrap_or_default();
    if cfg!(windows) {
        home.join("bin").join("pcai-tb.exe")
    } else {
        home.join(".local").join("bin").join("pcai-tb")
    }
}

fn arg_value(args: &[String], i: &mut usize, flag: &str) -> anyhow::Result<String> {
    *i += 1;
    args.get(*i)
        .filter(|v| !v.starts_with("--"))
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("missing value for {flag}"))
}

/// Ranks routes from `origin` with the inventory and observations, as `fabric routes` does, and
/// returns the relays plus a header note naming the inputs and the newest observation time.
///
/// # Errors
/// Fails when the inventory is missing or invalid, an observation file is unreadable, or the
/// origin is not in the inventory: a fragment silently missing its relays would look complete.
fn plan_relays(
    inventory: Option<&Path>,
    links: &[PathBuf],
    origin: &str,
    peers: &[PeerRegistryEntry],
    max: usize,
) -> anyhow::Result<(RelayMap, String)> {
    use crate::fabric_routes::{cli::read_links, plan_routes};
    use crate::inventory::{load_inventory, resolve_inventory_path_from_process, Location};
    let path = resolve_inventory_path_from_process(inventory).map_err(|e| anyhow::anyhow!("--links: {e}"))?;
    let inv = load_inventory(&path).map_err(|i| anyhow::anyhow!("{}: {}", path.display(), i.message))?;
    let issues = inv.validate();
    anyhow::ensure!(
        issues.is_empty(),
        "{}: {} validation issue(s); run `pcai-tb inventory validate` first",
        path.display(),
        issues.len()
    );
    let mut observations = Vec::new();
    for file in links {
        observations.extend(read_links(file).map_err(|e| anyhow::anyhow!(e))?);
    }
    // The registry and the inventory may spell a host differently (an alias on either side): find the
    // origin under any registry spelling, and give every host in the report its registry name.
    let spellings: Vec<&str> = std::iter::once(origin)
        .chain(
            peers
                .iter()
                .filter(|p| p.name.eq_ignore_ascii_case(origin))
                .flat_map(|p| p.aliases.iter().map(String::as_str)),
        )
        .collect();
    let inv_origin = spellings
        .iter()
        .find_map(|s| inv.find_host(s))
        .map(|h| h.name.clone())
        .ok_or_else(|| anyhow::anyhow!("fabric routes from '{origin}': no inventory host has that name or alias"))?;
    // Relay order does not depend on the location; only the tailnet's place does, and `connect` reads
    // that at run time (`--location`, else PCAI_FLEET_LOCATION).
    let mut report = plan_routes(&inv, &inv_origin, Location::Home, &observations, None)
        .map_err(|e| anyhow::anyhow!("fabric routes from '{origin}': {e}"))?;
    let registry_name = |inv_name: &str| -> String {
        let aliases = inv
            .find_host(inv_name)
            .map(|h| h.aliases.as_slice())
            .unwrap_or_default();
        std::iter::once(inv_name)
            .chain(aliases.iter().map(String::as_str))
            .find_map(|n| {
                let name = canonicalize_peer_name(n, peers);
                peers.iter().any(|p| p.name.eq_ignore_ascii_case(&name)).then_some(name)
            })
            .unwrap_or_else(|| inv_name.to_string())
    };
    for target in &mut report.targets {
        target.host = registry_name(&target.host);
        for route in &mut target.routes {
            if let Some(via) = route.via.as_mut() {
                *via = registry_name(via);
            }
        }
    }
    let newest = observations
        .iter()
        .filter_map(|o| o.observed_at_utc.as_deref())
        .max()
        .unwrap_or("none recorded");
    let map = relays_from_routes(&report, peers, max);
    let note = format!(
        "Relays (--via): {} host(s), from {} over {} observation file(s); newest observation {newest}. \
         Only relay routes seen verified on both hops are used; regenerate after a cabling change.",
        map.len(),
        path.display(),
        links.len()
    );
    Ok((map, note))
}

const SSH_CONFIG_USAGE: &str = "USAGE: pcai-tb ssh-config [OPTIONS]
  Prints ~/.ssh/config.d/pcai-fleet.conf rendered from the registry; --apply writes it.
  --output <file>          Fragment path (default ~/.ssh/config.d/pcai-fleet.conf)
  --pcai-tb <path>         Binary the ProxyCommand runs (default ~/bin/pcai-tb.exe or ~/.local/bin/pcai-tb)
  --known-hosts <file>     known_hosts used by both ssh and connect (default ~/.ssh/known_hosts)
  --connect-timeout <s>    ssh ConnectTimeout, which bounds proxy + banner (default 60)
  --lan-domain <d>         Display HostName domain (default lan.dtmventures.com)
  --registry <path>        thunderbolt-peers.json (then env PCAI_TB_REGISTRY, then the per-OS default)
  --include-self           Also emit the local host
  --from <host>            Render as this fleet host (default: this computer): the host skipped and the relays' origin.
                           Dry run only: refused with --apply unless it names this computer
  --links <file>           pcai.fabric-links/1 observations (repeatable). With at least one, each host's bare
                           alias gets `--via` relays: `fabric routes` relay routes seen verified on both hops
  --inventory <file>       Fleet inventory for the relays (then $PCAI_FLEET_INVENTORY, then the per-OS default)
  --max-relays <n>         Relays per host, 0..=3 (default 2; 0 renders none)
  --identity-file <file>   Client key for fleet hosts: adds IdentityFile, IdentitiesOnly yes, IdentityAgent none
  --apply                 Write the fragment (backup kept as <file>.before-pcai-<sha8>)
  --install-include        With --apply: put `Include <fragment>` at the top level of --ssh-config
  --ssh-config <file>      Main ssh config (default ~/.ssh/config)";

/// Runs `pcai-tb ssh-config`.
///
/// # Errors
/// Fails on bad arguments, registry errors or write failures.
pub fn run_ssh_config(args: &[String]) -> anyhow::Result<()> {
    let mut output = None;
    let mut pcai_tb = None;
    let mut known_hosts = None;
    let mut connect_timeout_s = 60u32;
    let mut lan_domain = DEFAULT_LAN_DOMAIN.to_string();
    let mut registry = None;
    let mut include_self = false;
    let mut apply = false;
    let mut install_include = false;
    let mut ssh_config = None;
    let mut links: Vec<PathBuf> = Vec::new();
    let mut inventory = None;
    let mut max_relays = DEFAULT_MAX_RELAYS;
    let mut identity_file = None;
    let mut from: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "-h" | "--help" => {
                println!("{SSH_CONFIG_USAGE}");
                return Ok(());
            }
            "--output" => output = Some(PathBuf::from(arg_value(args, &mut i, flag)?)),
            "--pcai-tb" => pcai_tb = Some(PathBuf::from(arg_value(args, &mut i, flag)?)),
            "--known-hosts" => known_hosts = Some(PathBuf::from(arg_value(args, &mut i, flag)?)),
            "--connect-timeout" => {
                let raw = arg_value(args, &mut i, flag)?;
                connect_timeout_s = raw
                    .parse()
                    .map_err(|e| anyhow::anyhow!("invalid {flag} '{raw}': {e}"))?;
                anyhow::ensure!(
                    (10..=600).contains(&connect_timeout_s),
                    "{flag} must be 10..=600 seconds"
                );
            }
            "--lan-domain" => lan_domain = arg_value(args, &mut i, flag)?,
            "--registry" => registry = Some(PathBuf::from(arg_value(args, &mut i, flag)?)),
            "--include-self" => include_self = true,
            "--apply" => apply = true,
            "--install-include" => install_include = true,
            "--ssh-config" => ssh_config = Some(PathBuf::from(arg_value(args, &mut i, flag)?)),
            "--links" => links.push(PathBuf::from(arg_value(args, &mut i, flag)?)),
            "--inventory" => inventory = Some(PathBuf::from(arg_value(args, &mut i, flag)?)),
            "--max-relays" => {
                let raw = arg_value(args, &mut i, flag)?;
                max_relays = raw
                    .parse()
                    .ok()
                    .filter(|n| *n <= 3)
                    .ok_or_else(|| anyhow::anyhow!("{flag} must be 0..=3, not '{raw}'"))?;
            }
            "--from" => from = Some(arg_value(args, &mut i, flag)?),
            "--identity-file" => identity_file = Some(PathBuf::from(arg_value(args, &mut i, flag)?)),
            other => anyhow::bail!("unknown ssh-config option '{other}'"),
        }
        i += 1;
    }
    anyhow::ensure!(!install_include || apply, "--install-include needs --apply");
    let (reg, reg_path) = load_peer_registry(registry.as_deref())?;
    let (Some(reg), Some(reg_path)) = (reg, reg_path) else {
        anyhow::bail!(
            "no thunderbolt-peers.json registry found: {}",
            crate::identity::registry_search_order_hint()
        );
    };
    let ssh_dir = home_dir().unwrap_or_default().join(".ssh");
    let output = output.unwrap_or_else(|| ssh_dir.join("config.d").join(FRAGMENT_NAME));
    let this_host = canonicalize_peer_name(&local_hostname(), &reg.fleet_peers);
    let local = from.map_or_else(|| this_host.clone(), |f| canonicalize_peer_name(&f, &reg.fleet_peers));
    // A fragment rendered as another host skips that host, not this one, and plans its relays: never install it.
    anyhow::ensure!(
        !apply || local == this_host,
        "--from {local} renders another host's fragment; it cannot be combined with --apply on {this_host}"
    );
    let (relays, relay_source) = if links.is_empty() || max_relays == 0 {
        (RelayMap::new(), None)
    } else {
        let (map, note) = plan_relays(inventory.as_deref(), &links, &local, &reg.fleet_peers, max_relays)?;
        (map, Some(note))
    };
    let opts = RenderOptions {
        pcai_tb: pcai_tb.unwrap_or_else(default_pcai_tb),
        known_hosts: known_hosts.unwrap_or_else(|| ssh_dir.join("known_hosts")),
        connect_timeout_s,
        lan_domain,
        registry_path: std::path::absolute(reg_path)?,
        skip_host: (!include_self).then_some(local),
        relays,
        relay_source,
        identity_file: identity_file.map(std::path::absolute).transpose()?,
    };
    let text = render_fragment(&reg.fleet_peers, &opts)?;
    if !apply {
        print!("{text}");
        eprintln!("pcai-tb ssh-config: dry run; --apply writes {}", output.display());
        return Ok(());
    }
    let backup = write_with_backup(&output, &text)?;
    eprintln!(
        "pcai-tb ssh-config: wrote {}{}",
        output.display(),
        backup
            .map(|b| format!(" (previous copy {})", b.display()))
            .unwrap_or_default()
    );
    let main = ssh_config.unwrap_or_else(|| ssh_dir.join("config"));
    if install_include {
        let current = std::fs::read_to_string(&main).unwrap_or_default();
        let (new_text, change) = place_include(&current, &output);
        if change != IncludeChange::AlreadyTopLevel {
            let b = write_with_backup(&main, &new_text)?;
            eprintln!(
                "pcai-tb ssh-config: {change:?} Include in {}{}",
                main.display(),
                b.map(|b| format!(" (previous copy {})", b.display()))
                    .unwrap_or_default()
            );
        } else {
            eprintln!("pcai-tb ssh-config: Include already at top level of {}", main.display());
        }
    }
    // Hand-written blocks for the same names are read after the fragment and only fill options it
    // leaves unset (IdentityFile and so on), but an old HostName/HostKeyAlias block confuses
    // readers; report them so the owner can retire them.
    let ours: Vec<String> = reg
        .fleet_peers
        .iter()
        .flat_map(|p| host_aliases(p).into_iter().map(|(a, _)| a))
        .collect();
    for (file, pattern) in configured_host_patterns(&main, 0) {
        if ours.iter().any(|a| a.eq_ignore_ascii_case(&pattern)) {
            eprintln!(
                "pcai-tb ssh-config: note: {} also defines Host {pattern}; the fragment wins for options it sets",
                file.display()
            );
        }
    }
    Ok(())
}

/// Builds the seed sources: every name, alias and address a host's key may already be trusted
/// under, from the registry and (optionally) `fleet-paths.json`.
///
/// Sources come in two classes, and only the second depends on the port:
/// - HostKeyAlias-style names (`<host>-tb`, `-ts`, `-lan`, `-usb4`, `-usb4-pinned` and the
///   registry `tbHostAlias`) are read bare, because OpenSSH records and looks up a HostKeyAlias
///   without a `[name]:port` wrapper. On a non-22 port the `[alias]:port` form is read as well.
/// - Network names and addresses (registry `aliases` and `lanAddresses`, `.local`, the LAN and
///   tailnet FQDNs, and every `fleet-paths.json` value) name one sshd per port: OpenSSH writes the
///   bare form for port 22 and `[addr]:port` for any other. So a port-22 host reads only bare
///   forms and any other host reads only `[addr]:port`; a bare address on a port-31415 host is a
///   different service (a WSL or Linux sshd, say) whose key must not become the canonical pin.
#[must_use]
pub fn seed_sources(peers: &[PeerRegistryEntry], fleet_paths: Option<&serde_json::Value>) -> Vec<SeedSource> {
    let mut out = Vec::new();
    for p in peers {
        let host = p.name.to_ascii_lowercase();
        let port = p.ssh_port.unwrap_or(22);
        let mut aliases: Vec<String> = vec![
            format!("{host}-tb"),
            format!("{host}-ts"),
            format!("{host}-lan"),
            format!("{host}-usb4"),
            format!("{host}-usb4-pinned"),
        ];
        aliases.extend(p.tb_host_alias.iter().cloned());
        let mut network: Vec<String> = vec![
            format!("{host}.local"),
            format!("{host}.{DEFAULT_LAN_DOMAIN}"),
            format!("{host}.{DEFAULT_TAILNET_DOMAIN}"),
        ];
        network.extend(p.aliases.iter().cloned());
        network.extend(p.lan_addresses.iter().cloned());
        if let Some(hosts) = fleet_paths.and_then(|f| f.get("hosts")).and_then(|h| h.as_object()) {
            for (name, entry) in hosts {
                if canonicalize_peer_name(name, peers) != host {
                    continue;
                }
                network.push(name.clone());
                for key in ["tailnet", "magicDns"] {
                    if let Some(v) = entry.get(key).and_then(|v| v.as_str()) {
                        network.push(v.to_string());
                    }
                }
                if let Some(lan) = entry.get("lan").and_then(|v| v.as_array()) {
                    network.extend(lan.iter().filter_map(|v| v.as_str().map(str::to_string)));
                }
            }
        }
        let mut names = aliases.clone();
        if port == 22 {
            names.extend(network);
        } else {
            // The bare canonical name is the seeding target, but `[host]:port` is a source.
            names.push(format!("[{host}]:{port}"));
            names.extend(network.iter().chain(&aliases).map(|n| format!("[{n}]:{port}")));
        }
        let mut seen = std::collections::BTreeSet::new();
        names.retain(|n| !n.trim().is_empty() && seen.insert(n.to_ascii_lowercase()));
        out.push(SeedSource { host, names });
    }
    out
}

const SEED_USAGE: &str = "USAGE: pcai-tb ssh-known-hosts --seed [OPTIONS]
  Copies host keys that are ALREADY trusted (under an address or alias) to the canonical host name.
  Never fetches a key from the network. Prints the plan as JSON; --apply appends the additions.
  --known-hosts <file>   File to read trusted keys from (repeatable; default ~/.ssh/known_hosts{,2}); --target is always read
  --target <file>        File to append to (default ~/.ssh/known_hosts)
  --fleet-paths <file>   fleet-paths.json for tailnet/LAN names (default ~/.machine/fleet-paths.json if present)
  --registry <path>      thunderbolt-peers.json (then env PCAI_TB_REGISTRY, then the per-OS default)
  --apply                Append (backup kept as <file>.before-pcai-<sha8>)";

/// Runs `pcai-tb ssh-known-hosts`.
///
/// # Errors
/// Fails on bad arguments, registry errors or write failures.
pub fn run_ssh_known_hosts(args: &[String]) -> anyhow::Result<()> {
    let mut seed = false;
    let mut files = Vec::new();
    let mut target = None;
    let mut fleet_paths = None;
    let mut registry = None;
    let mut apply = false;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "-h" | "--help" => {
                println!("{SEED_USAGE}");
                return Ok(());
            }
            "--seed" => seed = true,
            "--known-hosts" => files.push(PathBuf::from(arg_value(args, &mut i, flag)?)),
            "--target" => target = Some(PathBuf::from(arg_value(args, &mut i, flag)?)),
            "--fleet-paths" => fleet_paths = Some(PathBuf::from(arg_value(args, &mut i, flag)?)),
            "--registry" => registry = Some(PathBuf::from(arg_value(args, &mut i, flag)?)),
            "--apply" => apply = true,
            other => anyhow::bail!("unknown ssh-known-hosts option '{other}'"),
        }
        i += 1;
    }
    anyhow::ensure!(seed, "ssh-known-hosts needs --seed (the only mode)\n{SEED_USAGE}");
    let (reg, _) = load_peer_registry(registry.as_deref())?;
    let reg = reg.ok_or_else(|| {
        anyhow::anyhow!(
            "no thunderbolt-peers.json registry found: {}",
            crate::identity::registry_search_order_hint()
        )
    })?;
    let target = target.unwrap_or_else(|| home_dir().unwrap_or_default().join(".ssh").join("known_hosts"));
    // Explicit --known-hosts files replace the defaults, as for `connect`.
    let mut all_files = if files.is_empty() {
        default_known_hosts_files()
    } else {
        files
    };
    if !all_files.contains(&target) {
        all_files.push(target.clone());
    }
    let fp_path = fleet_paths.or_else(|| {
        home_dir()
            .map(|h| h.join(".machine").join("fleet-paths.json"))
            .filter(|p| p.is_file())
    });
    let fp_json = fp_path
        .as_ref()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok());
    let sources = seed_sources(&reg.fleet_peers, fp_json.as_ref());
    let lines = load_known_hosts(&all_files);
    let plan: SeedPlan = plan_seed(&sources, &lines);
    println!("{}", serde_json::to_string_pretty(&plan)?);
    if apply && !plan.additions.is_empty() {
        let mut text = std::fs::read_to_string(&target).unwrap_or_default();
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        for a in &plan.additions {
            text.push_str(&a.line);
            text.push('\n');
        }
        let backup = write_with_backup(&target, &text)?;
        eprintln!(
            "pcai-tb ssh-known-hosts: appended {} key(s) to {}{}",
            plan.additions.len(),
            target.display(),
            backup
                .map(|b| format!(" (previous copy {})", b.display()))
                .unwrap_or_default()
        );
    } else if !apply {
        eprintln!(
            "pcai-tb ssh-known-hosts: dry run; --apply appends the additions to {}",
            target.display()
        );
    }
    if !plan.ambiguous.is_empty() {
        eprintln!(
            "pcai-tb ssh-known-hosts: {} ambiguous item(s) left for the owner; see \"ambiguous\"",
            plan.ambiguous.len()
        );
    }
    Ok(())
}

#[cfg(test)]
mod relay_tests;

/// Review register: tests/ssh-resolver-review.json.
#[cfg(test)]
mod tests {
    use super::*;

    fn peer(name: &str, port: u16, tb: Option<&str>) -> PeerRegistryEntry {
        PeerRegistryEntry {
            name: name.to_string(),
            aliases: vec![format!("{name}.local")],
            os_family: Some("windows".into()),
            node_id_hex: Some("9".into()),
            short_link_local: None,
            short_ula: None,
            tb_host_alias: tb.map(str::to_string),
            ssh_port: Some(port),
            ssh_user: Some("david".into()),
            win_rm_port: None,
            lan_addresses: vec!["192.0.2.90".into()],
            default_shares: Vec::new(),
            host_key_alias: None,
            paths: None,
        }
    }

    fn opts() -> RenderOptions {
        RenderOptions {
            pcai_tb: PathBuf::from(r"C:\Users\fixture\bin\pcai-tb.exe"),
            known_hosts: PathBuf::from(r"C:\Users\fixture\.ssh\known_hosts"),
            connect_timeout_s: 60,
            lan_domain: "lan.dtmventures.com".into(),
            registry_path: if cfg!(windows) {
                "C:/fixture/thunderbolt-peers.json"
            } else {
                "/fixture/thunderbolt-peers.json"
            }
            .into(),
            skip_host: Some("dtm-carbon-two".into()),
            relays: RelayMap::new(),
            relay_source: None,
            identity_file: None,
        }
    }

    // Protects: the fragment follows the registry's `paths`: no alias pinned to a class the peer does not have, and
    // no relay whose second hop uses it. Detects: a `-tb` alias, whose `--path usb4` would override the registry,
    // or a USB4 relay written for a LAN-only peer. Positive control: a peer without the field keeps all four
    // names. Needs: nothing. Breadcrumb: render_fragment.
    #[test]
    fn a_peer_without_usb4_gets_no_usb4_alias_or_relay() {
        let peers: Vec<PeerRegistryEntry> = serde_json::from_value(serde_json::json!([
            {"name": "example-nas", "paths": ["lan", "tailnet"]},
            {"name": "example-plain"}
        ]))
        .expect("entries parse");
        let mut options = opts();
        options.relays.insert(
            "example-nas".into(),
            vec!["example-a:usb4".into(), "example-b:lan".into(), "example-c".into()],
        );
        let text = render_fragment(&peers, &options).expect("renders");
        assert!(!text.contains("example-nas-tb"), "{text}");
        assert!(!text.contains("connect example-nas --port %p --path usb4"), "{text}");
        assert!(
            !text.contains("example-a:usb4") && !text.contains("--via example-c"),
            "{text}"
        );
        assert!(text.contains("--via example-b:lan"), "{text}");
        assert!(
            text.contains("Host example-nas example-nas-lan example-nas-ts\n"),
            "{text}"
        );
        assert!(
            text.contains("Host example-plain example-plain-tb example-plain-lan example-plain-ts\n"),
            "{text}"
        );
    }

    // Protects: the fragment pins every alias to HostKeyAlias <host>, routes it through
    // `pcai-tb connect` with the right path class and port, keeps StrictHostKeyChecking yes, and
    // writes no address literal. Detects: a regenerated config that reintroduces raw IPs (the
    // owner's 2026-12-01 request) or weakens host-key checking. Needs: nothing.
    // Breadcrumb: src/ssh_config.rs render_fragment.
    #[test]
    fn fragment_routes_every_alias_through_connect_with_no_ip_literal() {
        let peers = [
            peer("dtm-p1gen9", 22, Some("dtm-p1gen9-tb")),
            peer("dtm-work", 31415, None),
            peer("dtm-carbon-two", 22, None),
        ];
        let opts = opts();
        let registry = ssh_path(&opts.registry_path);
        let text = render_fragment(&peers, &opts).unwrap();
        assert!(!text.contains("dtm-carbon-two"), "local host skipped");
        assert!(text.contains(&format!("Host dtm-p1gen9-tb\n    ProxyCommand \"C:/Users/fixture/bin/pcai-tb.exe\" connect dtm-p1gen9 --port %p --path usb4 --registry {registry} --known-hosts \"C:/Users/fixture/.ssh/known_hosts\" --deadline-ms 55000\n")));
        assert!(text.contains("Host dtm-p1gen9-lan\n    ProxyCommand"));
        assert!(text.contains("--path tailnet"));
        assert!(text.contains("Host dtm-p1gen9 dtm-p1gen9-tb dtm-p1gen9-lan dtm-p1gen9-ts\n"));
        assert!(text.contains("    HostKeyAlias dtm-work\n    Port 31415\n"));
        assert_eq!(text.matches("StrictHostKeyChecking yes").count(), 2);
        // No IPv4 or IPv6 literal anywhere outside comments.
        for line in text.lines().filter(|l| !l.trim_start().starts_with('#')) {
            for word in line.split(|c: char| c.is_whitespace() || c == '"') {
                assert!(word.parse::<std::net::IpAddr>().is_err(), "IP literal in: {line}");
            }
            assert!(!line.contains("192.0.2."), "{line}");
        }
        // Specific alias blocks (with ProxyCommand) precede the shared block, so first-match wins.
        let tb = text.find("Host dtm-p1gen9-tb\n").unwrap();
        let shared = text.find("Host dtm-p1gen9 dtm-p1gen9-tb").unwrap();
        assert!(tb < shared);
    }

    // Protects: the Include is placed at the top level, before the first Host/Match line, and a
    // copy inside a Host block (conditional, today's dtm-work bug) is moved out. Detects: an
    // installer that appends the Include at the end, where it binds to the last Host block.
    // Needs: nothing. Breadcrumb: place_include.
    #[test]
    fn include_is_placed_before_any_host_block_and_moved_out_of_one() {
        let frag = Path::new("C:/Users/fixture/.ssh/config.d/pcai-fleet.conf");
        let cfg = "Include ~/.ssh/config.d/other.conf\n\nHost *\n    IdentitiesOnly yes\n";
        let (out, change) = place_include(cfg, frag);
        assert_eq!(change, IncludeChange::Inserted);
        let inc = out
            .find("Include \"C:/Users/fixture/.ssh/config.d/pcai-fleet.conf\"")
            .unwrap();
        assert!(inc < out.find("Host *").unwrap());
        // Under the home directory the Include is `~/`-relative: Git for Windows' MSYS ssh skips
        // a `C:/...` Include without an error (found in the 2026-12-01 smoke test).
        if let Some(home) = home_dir() {
            let under_home = home.join(".ssh").join("config.d").join(FRAGMENT_NAME);
            let (out, _) = place_include(cfg, &under_home);
            assert!(out.contains("Include ~/.ssh/config.d/pcai-fleet.conf\n"), "{out}");
        }

        let buried = "Host *\n    IdentitiesOnly yes\n    Include config.d/pcai-fleet.conf\nHost x\n";
        let (out, change) = place_include(buried, frag);
        assert_eq!(change, IncludeChange::MovedToTopLevel);
        assert_eq!(out.matches("pcai-fleet.conf").count(), 1);
        assert!(out.find("pcai-fleet.conf").unwrap() < out.find("Host *").unwrap());

        let (same, change) = place_include(&out, frag);
        assert_eq!(change, IncludeChange::AlreadyTopLevel);
        assert_eq!(same, out);
        // `Match` also opens a block.
        let (out, _) = place_include("match host foo\n  User x\n", frag);
        assert!(out.find("pcai-fleet.conf").unwrap() < out.find("match host").unwrap());
    }

    // Protects: seed sources cover the registry name forms, addresses, fleet-paths tailnet/LAN
    // entries and [addr]:port forms for non-22 ports (and, since the codex review of #466, no bare
    // address for them). Detects: a trusted key under the tailnet address or a pinned USB4 alias
    // being missed. Needs: nothing. Breadcrumb: seed_sources.
    #[test]
    fn seed_sources_include_aliases_addresses_and_bracketed_ports() {
        let fp = serde_json::json!({"hosts": {"dtm-work": {"tailnet": "198.51.100.3", "lan": ["192.0.2.133"]}}});
        let s = seed_sources(&[peer("dtm-work", 31415, None)], Some(&fp));
        let names = &s[0].names;
        for n in [
            "dtm-work-ts",
            "dtm-work-usb4-pinned",
            "[198.51.100.3]:31415",
            "[192.0.2.133]:31415",
            "[dtm-work]:31415",
        ] {
            assert!(names.iter().any(|x| x == n), "missing {n}: {names:?}");
        }
        // A non-22 host takes no bare address: that form names the port-22 service.
        for n in ["198.51.100.3", "192.0.2.133"] {
            assert!(!names.iter().any(|x| x == n), "bare {n} for port 31415: {names:?}");
        }
    }

    fn known_hosts_text(text: &str) -> Vec<crate::known_hosts::KnownHostLine> {
        crate::known_hosts::parse_known_hosts(text, Path::new("fixture_known_hosts"))
    }

    fn key(seed: u8) -> String {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD.encode(crate::ssh_wire::tests::ed25519_blob(seed))
    }

    // Protects: network-address seed sources respect the host's configured ssh port. A bare
    // address or DNS name in known_hosts is the port-22 service; `[addr]:port` is any other. For
    // dtm-work (port 31415) only bracketed forms are read, and for a port-22 host only bare forms;
    // HostKeyAlias-style names (`-tb`, `-ts`, `-usb4-pinned`, ...) stay bare, as OpenSSH looks
    // them up without a port wrapper. Detects: a key trusted only for another sshd on the same
    // machine (port 22, for example a WSL or Linux sshd) becoming dtm-work's canonical pin (codex
    // review of #466, finding 1). Needs: nothing. Breadcrumb: seed_sources.
    #[test]
    fn seed_sources_keep_network_addresses_on_the_configured_port() {
        // Behaviour: a key trusted only under the bare (port-22) address is not copied to the
        // port-31415 host, and a key under `[addr]:31415` is (positive control).
        let fp_lan = serde_json::json!({"hosts": {"dtm-work": {"lan": ["192.0.2.133"]}}});
        let sources = seed_sources(&[peer("dtm-work", 31415, None)], Some(&fp_lan));
        let only_22 = known_hosts_text(&format!("192.0.2.133 ssh-ed25519 {}\n", key(22)));
        let plan = crate::known_hosts::plan_seed(&sources, &only_22);
        assert!(plan.additions.is_empty(), "port-22 key seeded: {:?}", plan.additions);
        assert_eq!(plan.no_trusted_key, ["dtm-work"]);

        let both = known_hosts_text(&format!(
            "192.0.2.133 ssh-ed25519 {}\n[192.0.2.133]:31415 ssh-ed25519 {}\n",
            key(22),
            key(31)
        ));
        let plan = crate::known_hosts::plan_seed(&sources, &both);
        assert!(plan.ambiguous.is_empty(), "{:?}", plan.ambiguous);
        assert_eq!(plan.additions.len(), 1, "{:?}", plan.additions);
        assert_eq!(plan.additions[0].line, format!("dtm-work ssh-ed25519 {}", key(31)));

        let fp = serde_json::json!({"hosts": {"dtm-work": {
            "tailnet": "198.51.100.3", "magicDns": "dtm-work.tail0.ts.net", "lan": ["192.0.2.133"]
        }}});
        let work = seed_sources(&[peer("dtm-work", 31415, None)], Some(&fp));
        let names = &work[0].names;
        for bare in [
            "192.0.2.90",
            "192.0.2.133",
            "198.51.100.3",
            "dtm-work.local",
            "dtm-work.tail0.ts.net",
            "dtm-work.lan.dtmventures.com",
        ] {
            assert!(
                !names.iter().any(|x| x == bare),
                "bare {bare} for port 31415: {names:?}"
            );
            let bracketed = format!("[{bare}]:31415");
            assert!(names.contains(&bracketed), "missing {bracketed}: {names:?}");
        }
        for alias in ["dtm-work-tb", "dtm-work-ts", "dtm-work-usb4-pinned"] {
            assert!(names.iter().any(|x| x == alias), "missing alias {alias}: {names:?}");
        }

        // Port 22: bare forms only, no bracketed form of any port.
        let gen9 = seed_sources(&[peer("dtm-p1gen9", 22, None)], None);
        let names = &gen9[0].names;
        assert!(names.iter().any(|x| x == "192.0.2.90"), "{names:?}");
        assert!(names.iter().all(|x| !x.starts_with('[')), "{names:?}");
    }

    // Protects: moving the fleet Include out of a Host block keeps every other operand of that
    // Include line where it was. Detects: `Include config.d/work.conf config.d/pcai-fleet.conf`
    // inside `Host *` losing `work.conf` when the fleet fragment is moved to the top level
    // (codex review of #466, finding 2), and a file such as `pcai-fleet.conf.bak` being taken for
    // the fragment. Needs: nothing. Breadcrumb: place_include.
    #[test]
    fn include_move_keeps_unrelated_operands_on_the_same_line() {
        let frag = Path::new("C:/Users/fixture/.ssh/config.d/pcai-fleet.conf");
        let cfg = "Host *\n    Include config.d/work.conf config.d/pcai-fleet.conf\nHost x\n";
        let (out, change) = place_include(cfg, frag);
        assert_eq!(change, IncludeChange::MovedToTopLevel);
        let host = out.find("Host *").unwrap();
        assert_eq!(out.matches("pcai-fleet.conf").count(), 1, "{out}");
        assert!(out.find("pcai-fleet.conf").unwrap() < host, "{out}");
        let work = out.find("    Include config.d/work.conf\n").expect(&out);
        assert!(work > host, "work.conf must stay inside Host *: {out}");
        let (again, change) = place_include(&out, frag);
        assert_eq!(change, IncludeChange::AlreadyTopLevel);
        assert_eq!(again, out);

        // Fleet operand first and quoted, a `=` separator, and a near-miss name kept.
        let cfg = "Host *\n  Include=\"config.d/pcai-fleet.conf\" a.conf config.d/pcai-fleet.conf.bak\n";
        let (out, change) = place_include(cfg, frag);
        assert_eq!(change, IncludeChange::MovedToTopLevel);
        assert!(
            out.contains("\n  Include a.conf config.d/pcai-fleet.conf.bak\n"),
            "{out}"
        );
        assert_eq!(out.matches("\"config.d/pcai-fleet.conf\"").count(), 0, "{out}");

        // A line whose only operand is the fragment is still removed whole.
        let (out, _) = place_include("Host *\n    Include config.d/pcai-fleet.conf\n", frag);
        assert!(!out.contains("    Include"), "{out}");
    }
}
