//! The relay path class of `pcai-tb connect`: `--via <relay>[:usb4|:lan]`.
//!
//! When no direct USB4 or LAN path to a host verifies, `connect` can reach it through another
//! fleet host before it falls back to the tailnet. It runs `ssh -W <target>:<port> <relay>`, whose
//! own first hop is `pcai-tb connect <relay> --path usb4,lan`: the relay is reached directly, never
//! through the tailnet or another relay. The relay dials the target over:
//!
//! - `usb4` (the default): the target's address on the relay's USB4 link, the pairwise /30 that
//!   both ends derive from the two host names (`compute_commutative_pairwise_ipv4`), so no address
//!   is stored anywhere;
//! - `lan`: the target's LAN name, `<target>.<lan domain>`, resolved on the relay.
//!
//! Before committing, a probe tunnel reads the target's host key through the relay and compares it
//! with the same `known_hosts` pins as a direct path. A relay that cannot reach the target, or reaches
//! a machine with another key, is skipped within its own time budget, and the next relay or the
//! tailnet is tried. Only then does a second tunnel carry the session. ssh still authenticates the
//! host itself with `StrictHostKeyChecking yes`; the probe only selects the path.
//!
//! Relays are one hop deep: every child runs with `PCAI_TB_RELAY_DEPTH=1`, and a `connect` that
//! sees it ignores `--via`. Design: docs/networking/ssh-relays.md.

use crate::identity::compute_commutative_pairwise_ipv4;
use crate::known_hosts::{verdict, KeyVerdict, PinnedKeys};
use crate::ssh_connect::{
    race, AttemptRecord, BoxFuture, Candidate, Diagnostics, Dialer, LateCandidates, PathClass, RaceConfig, RaceFailure,
    RaceWin,
};
use crate::ssh_wire::{host_key_algorithms_for, probe_host_key, HostKeyProbe};
use serde::Serialize;
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::Instant;

/// Set in every relay child; a `connect` that sees it does not relay again.
pub const RELAY_DEPTH_ENV: &str = "PCAI_TB_RELAY_DEPTH";

/// How the relay reaches the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SecondHop {
    Usb4,
    Lan,
}

/// One `--via` value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RelaySpec {
    pub relay: String,
    pub second_hop: SecondHop,
}

impl RelaySpec {
    /// Parses `<relay>`, `<relay>:usb4` or `<relay>:lan`.
    ///
    /// # Errors
    /// Fails on an empty or IP-literal relay, a name with whitespace or `%`, or another suffix.
    pub fn parse(raw: &str) -> anyhow::Result<Self> {
        let (name, hop) = match raw.rsplit_once(':') {
            Some((n, h)) if !n.contains(':') => (n, Some(h)),
            _ => (raw, None),
        };
        let second_hop = match hop.map(|h| h.trim().to_ascii_lowercase()) {
            None => SecondHop::Usb4,
            Some(h) if h == "usb4" || h == "tb" => SecondHop::Usb4,
            Some(h) if h == "lan" => SecondHop::Lan,
            Some(h) => anyhow::bail!("--via '{raw}': second hop must be usb4 or lan, not '{h}'"),
        };
        let relay = name.trim().to_ascii_lowercase();
        anyhow::ensure!(!relay.is_empty(), "--via needs a relay host name");
        anyhow::ensure!(
            relay.parse::<IpAddr>().is_err() && !raw.contains("::"),
            "--via takes a fleet host name, not an IP address"
        );
        anyhow::ensure!(
            relay
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.' || c == '_'),
            "--via '{raw}': a host name may hold only letters, digits, '-', '.' and '_'"
        );
        Ok(Self { relay, second_hop })
    }

    /// What the relay dials for `target`.
    ///
    /// # Errors
    /// Fails when the relay is the target (no pairwise link to oneself).
    pub fn target_address(&self, target_canonical: &str, lan_domain: &str) -> anyhow::Result<String> {
        anyhow::ensure!(
            !self.relay.eq_ignore_ascii_case(target_canonical),
            "--via {} is the target itself",
            self.relay
        );
        Ok(match self.second_hop {
            SecondHop::Usb4 => compute_commutative_pairwise_ipv4(&self.relay, target_canonical)?.peer_ipv4_address,
            SecondHop::Lan => format!("{target_canonical}.{}", lan_domain.trim_end_matches('.')),
        })
    }
}

/// Options a relay's own `connect` inherits.
#[derive(Debug, Clone, Default)]
pub struct RelayPassthrough {
    pub registry: Option<PathBuf>,
    pub known_hosts: Vec<PathBuf>,
    pub lan_domain: Option<String>,
}

/// A fully built relay tunnel command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelayCommand {
    pub program: PathBuf,
    pub args: Vec<String>,
}

fn quote_for_proxy(arg: &str) -> String {
    if arg.chars().any(|c| c.is_whitespace() || c == '"') {
        format!("\"{}\"", arg.replace('"', "\\\""))
    } else {
        arg.to_string()
    }
}

/// Builds `ssh ... -W <target>:<port> <relay>` for one relay.
#[must_use]
pub fn relay_command(
    ssh_program: &std::path::Path,
    self_exe: &std::path::Path,
    spec: &RelaySpec,
    target_address: &str,
    port: u16,
    connect_timeout: Duration,
    pass: &RelayPassthrough,
) -> RelayCommand {
    let mut proxy = format!(
        "\"{}\" connect {} --port %p --path usb4,lan",
        self_exe.display(),
        spec.relay
    );
    if let Some(r) = &pass.registry {
        proxy.push_str(&format!(" --registry {}", quote_for_proxy(&r.display().to_string())));
    }
    for k in &pass.known_hosts {
        proxy.push_str(&format!(" --known-hosts {}", quote_for_proxy(&k.display().to_string())));
    }
    if let Some(d) = &pass.lan_domain {
        proxy.push_str(&format!(" --lan-domain {}", quote_for_proxy(d)));
    }
    let secs = connect_timeout.as_secs().max(1);
    RelayCommand {
        program: ssh_program.to_path_buf(),
        args: vec![
            "-o".into(),
            "BatchMode=yes".into(),
            "-o".into(),
            format!("ConnectTimeout={secs}"),
            "-o".into(),
            format!("ProxyCommand={proxy}"),
            "-W".into(),
            format!("{target_address}:{port}"),
            spec.relay.clone(),
        ],
    }
}

/// Starts relay tunnels. Production spawns ssh; tests use fakes.
pub trait RelayLauncher: Send + Sync + 'static {
    /// Opens a tunnel with `cmd` and reads the host key at its far end.
    fn probe(&self, cmd: RelayCommand, algorithms: Vec<String>) -> BoxFuture<Result<HostKeyProbe, String>>;
}

/// Spawns the ssh client with piped stdio and probes through it; the child is killed afterwards.
pub struct SshRelayLauncher;

impl RelayLauncher for SshRelayLauncher {
    fn probe(&self, cmd: RelayCommand, algorithms: Vec<String>) -> BoxFuture<Result<HostKeyProbe, String>> {
        Box::pin(async move {
            let mut std_cmd = crate::platform::hidden_command(&cmd.program);
            std_cmd
                .args(&cmd.args)
                .env(RELAY_DEPTH_ENV, "1")
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::null());
            let mut child = tokio::process::Command::from(std_cmd)
                .kill_on_drop(true)
                .spawn()
                .map_err(|e| format!("could not start {}: {e}", cmd.program.display()))?;
            let (Some(stdout), Some(stdin)) = (child.stdout.take(), child.stdin.take()) else {
                return Err("relay child has no stdio".to_string());
            };
            let mut tunnel = tokio::io::join(stdout, stdin);
            let result = probe_host_key(&mut tunnel, &algorithms)
                .await
                .map_err(|e| format!("probe through relay failed: {e}"));
            drop(tunnel);
            let _ = child.start_kill();
            let _ = child.wait().await;
            result
        })
    }
}

/// One relay's fate, for `-v` and `--resolve-only`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RelayAttempt {
    pub via: String,
    pub second_hop: SecondHop,
    /// What the relay dialled (a derived link address or a LAN name; never stored).
    pub target_address: Option<String>,
    pub outcome: String,
    pub probe_ms: Option<u64>,
    pub fingerprint: Option<String>,
}

/// The relay that verified.
#[derive(Debug, Clone)]
pub struct RelayWin {
    pub spec: RelaySpec,
    pub command: RelayCommand,
    pub probe: HostKeyProbe,
    pub probe_ms: u64,
    pub attempts: Vec<RelayAttempt>,
}

fn ms(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

/// Tries relays in order; each gets at most `per_relay` and all of them end by `deadline`.
///
/// # Errors
/// Returns every attempt when no relay presents the pinned key in time.
pub async fn try_relays<L: RelayLauncher>(
    launcher: Arc<L>,
    plans: Vec<(RelaySpec, anyhow::Result<(String, RelayCommand)>)>,
    pinned: &PinnedKeys,
    per_relay: Duration,
    deadline: Instant,
    verbose: bool,
) -> Result<RelayWin, Vec<RelayAttempt>> {
    let algorithms = host_key_algorithms_for(&pinned.key_types());
    let mut attempts = Vec::new();
    for (spec, plan) in plans {
        let record = |target_address: Option<String>, outcome: String, probe_ms, fingerprint| RelayAttempt {
            via: spec.relay.clone(),
            second_hop: spec.second_hop,
            target_address,
            outcome,
            probe_ms,
            fingerprint,
        };
        let (address, command) = match plan {
            Ok(p) => p,
            Err(e) => {
                attempts.push(record(None, format!("not attempted: {e}"), None, None));
                continue;
            }
        };
        if algorithms.is_empty() {
            attempts.push(record(Some(address), "no usable host key is pinned".into(), None, None));
            continue;
        }
        let now = Instant::now();
        if now >= deadline {
            attempts.push(record(
                Some(address),
                "not attempted: deadline reached".into(),
                None,
                None,
            ));
            continue;
        }
        let budget = per_relay.min(deadline - now);
        let started = Instant::now();
        let outcome = tokio::time::timeout(budget, launcher.probe(command.clone(), algorithms.clone())).await;
        let took = ms(started.elapsed());
        match outcome {
            Err(_) => attempts.push(record(
                Some(address),
                format!("timed out after {took} ms"),
                Some(took),
                None,
            )),
            Ok(Err(e)) => attempts.push(record(Some(address), e, Some(took), None)),
            Ok(Ok(probe)) => {
                let fp = probe.fingerprint();
                match verdict(pinned, &probe.key_blob) {
                    KeyVerdict::Match => {
                        if verbose {
                            eprintln!(
                                "pcai-tb connect: relay {} ({:?} to {address}) verified {fp} in {took} ms",
                                spec.relay, spec.second_hop
                            );
                        }
                        attempts.push(record(Some(address), "verified".into(), Some(took), Some(fp)));
                        return Ok(RelayWin {
                            spec,
                            command,
                            probe,
                            probe_ms: took,
                            attempts,
                        });
                    }
                    other => {
                        eprintln!(
                            "pcai-tb connect: WARNING relay {} reached a host presenting {fp} ({other:?} against the pins); skipped",
                            spec.relay
                        );
                        attempts.push(record(
                            Some(address),
                            format!("host key {other:?}"),
                            Some(took),
                            Some(fp),
                        ));
                    }
                }
            }
        }
    }
    Err(attempts)
}

/// Runs the verified relay tunnel with this process's stdio and exits with its status.
pub fn hand_over(cmd: &RelayCommand) -> ! {
    let status = crate::platform::hidden_command(&cmd.program)
        .args(&cmd.args)
        .env(RELAY_DEPTH_ENV, "1")
        .stdin(std::process::Stdio::inherit())
        .stdout(std::process::Stdio::inherit())
        .stderr(std::process::Stdio::inherit())
        .status();
    match status {
        Ok(s) => std::process::exit(s.code().unwrap_or(255)),
        Err(e) => {
            eprintln!("pcai-tb connect: could not start the relay tunnel: {e}");
            std::process::exit(255)
        }
    }
}

/// RED-PHASE STUB: relay phases switched off to record the failing controls. Removed in the next commit.
const RELAY_PHASES: bool = false;

/// One step of path selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Phase {
    /// Race these direct classes.
    Direct(Vec<PathClass>),
    /// Try the `--via` relays in order.
    Relays,
}

/// Orders selection: direct USB4 and LAN, then the relays, then the tailnet (owner route order at
/// home: the tailnet is the last fallback). Without relays, or inside a relay's own first hop,
/// everything is one direct race as before.
#[must_use]
pub fn phase_plan(paths: &[PathClass], via: &[RelaySpec], depth_reached: bool) -> Vec<Phase> {
    if via.is_empty() || depth_reached || !RELAY_PHASES {
        return vec![Phase::Direct(paths.to_vec())];
    }
    let direct: Vec<PathClass> = paths.iter().copied().filter(|c| *c != PathClass::Tailnet).collect();
    let mut out = Vec::new();
    if !direct.is_empty() {
        out.push(Phase::Direct(direct));
    }
    out.push(Phase::Relays);
    if paths.contains(&PathClass::Tailnet) {
        out.push(Phase::Direct(vec![PathClass::Tailnet]));
    }
    out
}

/// Time budgets for a phased selection.
#[derive(Debug, Clone)]
pub struct Budgets {
    /// The whole selection (`--deadline-ms`).
    pub total: Duration,
    /// A direct phase that is not the last one (`--direct-budget-ms`).
    pub direct: Duration,
    /// Each relay (`--relay-timeout-ms`).
    pub per_relay: Duration,
}

/// The selected path.
pub enum Selected<S> {
    Direct(RaceWin<S>),
    Relay(RelayWin),
}

/// Nothing verified.
#[derive(Debug, Clone, Default)]
pub struct SelectFailure {
    pub direct: Vec<RaceFailure>,
    pub relays: Vec<RelayAttempt>,
}

impl SelectFailure {
    /// One line for stderr.
    #[must_use]
    pub fn reason(&self) -> String {
        let mut parts: Vec<String> = self.direct.iter().map(|f| f.reason.clone()).collect();
        if !self.relays.is_empty() {
            parts.push(format!(
                "relays: {}",
                self.relays
                    .iter()
                    .map(|a| format!("{} ({})", a.via, a.outcome))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        parts.join("; ")
    }

    /// Every direct attempt, in order.
    #[must_use]
    pub fn direct_attempts(&self) -> Vec<AttemptRecord> {
        self.direct.iter().flat_map(|f| f.attempts.iter().cloned()).collect()
    }
}

/// A relay plan: the spec, and either what it dials plus the tunnel command, or why it cannot run.
pub type RelayPlan = (RelaySpec, anyhow::Result<(String, RelayCommand)>);

/// Runs the phases in order and returns the first verified path.
///
/// `candidates_for` builds the candidates of a direct phase. A direct phase that is not the last gets
/// at most `budgets.direct`, so a dead LAN cannot use up the relays' and the tailnet's time.
///
/// # Errors
/// Every phase's failure when nothing verified before `budgets.total`.
#[allow(clippy::too_many_arguments)]
pub async fn select_route<D: Dialer, L: RelayLauncher>(
    dialer: Arc<D>,
    launcher: Arc<L>,
    phases: &[Phase],
    mut candidates_for: impl FnMut(&[PathClass]) -> (Vec<Candidate>, Vec<LateCandidates>),
    relay_plans: Vec<RelayPlan>,
    pinned: &PinnedKeys,
    race_cfg: &RaceConfig,
    budgets: &Budgets,
    diag: &Diagnostics,
) -> Result<Selected<D::Stream>, SelectFailure> {
    let start = Instant::now();
    let deadline = start + budgets.total;
    let mut failure = SelectFailure::default();
    let mut relay_plans = Some(relay_plans);
    for (i, phase) in phases.iter().enumerate() {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let remaining = deadline - now;
        let last = i + 1 == phases.len();
        match phase {
            Phase::Direct(classes) => {
                let (initial, late) = candidates_for(classes);
                let mut cfg = race_cfg.clone();
                cfg.deadline = if last { remaining } else { budgets.direct.min(remaining) };
                cfg.verify_timeout = cfg.verify_timeout.min(cfg.deadline);
                match race(Arc::clone(&dialer), initial, late, pinned, &cfg, diag).await {
                    Ok(win) => return Ok(Selected::Direct(win)),
                    Err(f) => failure.direct.push(f),
                }
            }
            Phase::Relays => {
                let plans = relay_plans.take().unwrap_or_default();
                match try_relays(
                    Arc::clone(&launcher),
                    plans,
                    pinned,
                    budgets.per_relay,
                    deadline,
                    diag.verbose,
                )
                .await
                {
                    Ok(win) => return Ok(Selected::Relay(win)),
                    Err(attempts) => failure.relays.extend(attempts),
                }
            }
        }
    }
    Err(failure)
}

/// True when this process is itself a relay's first hop and must not relay again.
#[must_use]
pub fn relay_depth_reached() -> bool {
    std::env::var_os(RELAY_DEPTH_ENV).is_some_and(|v| !v.is_empty())
}

#[cfg(test)]
mod tests;
