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

use crate::address_plane::PairwisePool;
use crate::identity::{canonicalize_peer_name, compute_commutative_pairwise_ipv4_in, PeerRegistryEntry};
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

    /// The spec with the relay under its canonical registry name, so a relay named by an alias derives
    /// the same USB4 address as its name and is recognised when it is the target itself.
    #[must_use]
    pub fn canonicalized(mut self, known_peers: &[PeerRegistryEntry]) -> Self {
        self.relay = canonicalize_peer_name(&self.relay, known_peers);
        self
    }

    /// What the relay dials for `target` (pass a [`canonicalized`](Self::canonicalized) spec).
    ///
    /// # Errors
    /// Fails when the relay is the target (no pairwise link to oneself).
    pub fn target_address(&self, target_canonical: &str, lan_domain: &str) -> anyhow::Result<String> {
        self.target_address_in(target_canonical, lan_domain, &PairwisePool::builtin())
    }

    /// Like [`Self::target_address`] for the pool the registry assigns (`pairwiseIpv4Pool`).
    ///
    /// # Errors
    /// Fails when the relay is the target (no pairwise link to oneself).
    pub fn target_address_in(
        &self,
        target_canonical: &str,
        lan_domain: &str,
        pool: &PairwisePool,
    ) -> anyhow::Result<String> {
        anyhow::ensure!(
            !self.relay.eq_ignore_ascii_case(target_canonical),
            "--via {} is the target itself",
            self.relay
        );
        Ok(match self.second_hop {
            SecondHop::Usb4 => {
                compute_commutative_pairwise_ipv4_in(&self.relay, target_canonical, pool)?.peer_ipv4_address
            }
            SecondHop::Lan => format!("{target_canonical}.{}", lan_domain.trim_end_matches('.')),
        })
    }
}

/// Put the cable before direct LAN on clients where the latter means Wi-Fi.
/// The caller supplies at least one relay. Respect explicit direct path restrictions.
pub(crate) fn usb4_relay_phases(paths: &[PathClass]) -> Vec<Phase> {
    let mut phases = Vec::new();
    if paths.contains(&PathClass::Usb4) {
        phases.push(Phase::Direct(vec![PathClass::Usb4]));
    }
    phases.push(Phase::Relays);
    for class in [PathClass::Lan, PathClass::Tailnet] {
        if paths.contains(&class) {
            phases.push(Phase::Direct(vec![class]));
        }
    }
    phases
}

/// Options a relay's own `connect` inherits.
#[derive(Debug, Clone, Default)]
pub struct RelayPassthrough {
    /// Require a verified USB4 first hop when preferring a relay over the local LAN.
    pub usb4_only: bool,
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

/// A path as one ProxyCommand argument, with the protections of `ssh-config`'s renderer
/// (`ssh_config::render_fragment`): forward slashes, double quotes, and `%` doubled, because ssh
/// expands `%p`-style tokens even inside quotes. Refused, because no quoting carries them through both
/// Win32-OpenSSH and a POSIX shell: control characters, `"`, `$` and a backquote, and a backslash
/// outside Windows.
///
/// # Errors
/// Names the path when it is not UTF-8 or holds a refused character.
pub fn proxy_path_arg(path: &std::path::Path) -> anyhow::Result<String> {
    let text = path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("{} is not UTF-8", path.display()))?;
    anyhow::ensure!(
        !text.chars().any(|c| c.is_control() || matches!(c, '"' | '$' | '`'))
            && (cfg!(windows) || !text.contains('\\')),
        "path {text:?} holds a character the ProxyCommand quoting cannot carry"
    );
    Ok(format!("\"{}\"", text.replace('\\', "/").replace('%', "%%")))
}

/// Builds `ssh ... -W <target>:<port> <relay>` for one relay.
///
/// # Errors
/// Fails when a path cannot be quoted for the ProxyCommand ([`proxy_path_arg`]) or the LAN domain is
/// not a plain DNS name.
pub fn relay_command(
    ssh_program: &std::path::Path,
    self_exe: &std::path::Path,
    spec: &RelaySpec,
    target_address: &str,
    port: u16,
    connect_timeout: Duration,
    pass: &RelayPassthrough,
) -> anyhow::Result<RelayCommand> {
    let mut proxy = format!(
        "{} connect {} --port %p --path {}",
        proxy_path_arg(self_exe)?,
        spec.relay,
        if pass.usb4_only { "usb4" } else { "usb4,lan" }
    );
    if let Some(r) = &pass.registry {
        proxy.push_str(&format!(" --registry {}", proxy_path_arg(r)?));
    }
    for k in &pass.known_hosts {
        proxy.push_str(&format!(" --known-hosts {}", proxy_path_arg(k)?));
    }
    if let Some(d) = &pass.lan_domain {
        anyhow::ensure!(
            !d.is_empty() && d.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.'),
            "--lan-domain {d:?} is not a plain DNS name"
        );
        proxy.push_str(&format!(" --lan-domain {d}"));
    }
    let secs = connect_timeout.as_secs().max(1);
    Ok(RelayCommand {
        program: ssh_program.to_path_buf(),
        args: vec![
            "-o".into(),
            "BatchMode=yes".into(),
            "-o".into(),
            "StrictHostKeyChecking=yes".into(),
            "-o".into(),
            format!("ConnectTimeout={secs}"),
            // No connection sharing: a master opened earlier over another path (the tailnet, say) would
            // be reused before the ProxyCommand runs, skipping the direct first hop and its key check.
            "-o".into(),
            "ControlMaster=no".into(),
            "-o".into(),
            "ControlPath=none".into(),
            "-o".into(),
            format!("ProxyCommand={proxy}"),
            "-W".into(),
            format!("{target_address}:{port}"),
            spec.relay.clone(),
        ],
    })
}

/// Suffix of the variable in which Win32-OpenSSH hands its emulated POSIX fd table to a child it spawns,
/// such as a ProxyCommand ("<guid>_POSIX_FD_STATE").
const WIN32_OPENSSH_FD_STATE_SUFFIX: &str = "_POSIX_FD_STATE";

/// The process for a relay tunnel: the command, the one-hop marker, and none of the caller's Win32-OpenSSH
/// fd state.
///
/// When connect is itself ssh's ProxyCommand, it inherits the outer ssh's fd table. A Win32-OpenSSH child
/// that inherits it too maps its stdio from that table, i.e. onto the outer ssh's pipes, not the pipes it was
/// given. Live, the probe then never saw a byte and the relay timed out every time it ran under ssh.
#[must_use]
pub fn relay_process(
    cmd: &RelayCommand,
    caller_env: impl IntoIterator<Item = (std::ffi::OsString, std::ffi::OsString)>,
) -> std::process::Command {
    let mut process = crate::platform::hidden_command(&cmd.program);
    process.args(&cmd.args).env(RELAY_DEPTH_ENV, "1");
    for (name, _) in caller_env {
        if name
            .to_string_lossy()
            .to_ascii_uppercase()
            .ends_with(WIN32_OPENSSH_FD_STATE_SUFFIX)
        {
            process.env_remove(name);
        }
    }
    process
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
            let mut std_cmd = relay_process(&cmd, std::env::vars_os());
            std_cmd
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
            Err(_) => {
                if verbose {
                    eprintln!("pcai-tb connect: relay {} timed out after {took} ms", spec.relay);
                }
                attempts.push(record(
                    Some(address),
                    format!("timed out after {took} ms"),
                    Some(took),
                    None,
                ));
            }
            Ok(Err(e)) => {
                if verbose {
                    eprintln!("pcai-tb connect: relay {} failed after {took} ms: {e}", spec.relay);
                }
                attempts.push(record(Some(address), e, Some(took), None));
            }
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

/// Runs the verified relay tunnel as this ProxyCommand's stream and exits with its status.
///
/// ssh ends its ProxyCommand by terminating that one process, not its children. On Unix the
/// tunnel therefore replaces this process (`exec`). On Windows, where there is no `exec`, this
/// process first joins a kill-on-close job, which every child inherits. A terminated `connect`
/// then takes the tunnel and the tunnel's own ProxyCommand with it, instead of leaving an orphan
/// ssh that holds the caller's pipes open.
///
/// The bytes are pumped through pipes, as in the probe. A live run that handed the tunnel the
/// inherited stdio directly timed out in the banner exchange.
pub fn hand_over(cmd: &RelayCommand) -> ! {
    let command = relay_process(cmd, std::env::vars_os());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let mut command = command;
        let e = command.exec();
        eprintln!("pcai-tb connect: could not start the relay tunnel: {e}");
        std::process::exit(255)
    }
    #[cfg(not(unix))]
    {
        contain_relay_children();
        pump_child(command)
    }
}

#[cfg(not(unix))]
fn pump_child(mut command: std::process::Command) -> ! {
    use std::io::{Read, Write};
    let spawned = command
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::inherit())
        .spawn();
    let mut child = match spawned {
        Ok(c) => c,
        Err(e) => {
            eprintln!("pcai-tb connect: could not start the relay tunnel: {e}");
            std::process::exit(255)
        }
    };
    let (Some(mut to_child), Some(mut from_child)) = (child.stdin.take(), child.stdout.take()) else {
        eprintln!("pcai-tb connect: the relay tunnel has no stdio");
        std::process::exit(255)
    };
    std::thread::spawn(move || {
        let mut stdin = std::io::stdin().lock();
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            match stdin.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if to_child.write_all(&buf[..n]).and_then(|()| to_child.flush()).is_err() {
                        break;
                    }
                }
            }
        }
        // Closing the pipe is the tunnel's end of input.
        drop(to_child);
    });
    let mut stdout = std::io::stdout().lock();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        match from_child.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if stdout.write_all(&buf[..n]).and_then(|()| stdout.flush()).is_err() {
                    break;
                }
            }
        }
    }
    let _ = stdout.flush();
    let code = child.wait().ok().and_then(|s| s.code()).unwrap_or(255);
    std::process::exit(code)
}

/// Before the first relay child starts: on Windows, joins a kill-on-close job (once), so that every relay
/// tunnel and its own ProxyCommand end with this process, including a probe cut off by its budget whose
/// ProxyCommand would otherwise outlive it. Returns false, with a warning, when the job cannot be made.
/// On Unix it does nothing: a probe is killed on drop and the session tunnel replaces this process.
pub fn contain_relay_children() -> bool {
    static CONTAINED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CONTAINED.get_or_init(|| {
        if cfg!(unix) {
            return true;
        }
        let ok = tie_descendants_to_this_process();
        if !ok {
            eprintln!(
                "pcai-tb connect: WARNING could not create a kill-on-close job; relay tunnels may outlive this process"
            );
        }
        ok
    })
}

/// Puts this process in a new job that kills all its processes when the last handle closes. The
/// handle is kept open on purpose: the OS closes it when this process exits.
#[cfg(windows)]
fn tie_descendants_to_this_process() -> bool {
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: null attributes and name are allowed; the returned handle is checked before use.
    let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
    if job.is_null() {
        return false;
    }
    // SAFETY: an all-zero JOBOBJECT_EXTENDED_LIMIT_INFORMATION is a valid "no limits" value.
    let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    let Ok(size) = u32::try_from(std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>()) else {
        return false;
    };
    // SAFETY: `job` is a live job handle; `info` is a live, correctly sized struct for this class.
    let set = unsafe {
        SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            std::ptr::from_ref(&info).cast(),
            size,
        )
    };
    // SAFETY: `job` is live and GetCurrentProcess returns a pseudo-handle valid in this process.
    set != 0 && unsafe { AssignProcessToJobObject(job, GetCurrentProcess()) } != 0
}

#[cfg(not(windows))]
fn tie_descendants_to_this_process() -> bool {
    false
}

/// One step of path selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Phase {
    /// Race these direct classes.
    Direct(Vec<PathClass>),
    /// Try the `--via` relays in order.
    Relays,
}

/// Orders selection by the owner's route order. At home: direct USB4 and LAN, then the relays, then the
/// tailnet as the last fallback. Away (`--location away`): direct USB4, then the tailnet, then the relays.
/// Without relays, or inside a relay's own first hop, everything is one direct race as before.
#[must_use]
pub fn phase_plan(paths: &[PathClass], via: &[RelaySpec], depth_reached: bool, away: bool) -> Vec<Phase> {
    if via.is_empty() || depth_reached {
        return vec![Phase::Direct(paths.to_vec())];
    }
    let direct: Vec<PathClass> = paths.iter().copied().filter(|c| *c != PathClass::Tailnet).collect();
    let mut out = Vec::new();
    if !direct.is_empty() {
        out.push(Phase::Direct(direct));
    }
    let tailnet = paths.contains(&PathClass::Tailnet);
    if away && tailnet {
        out.push(Phase::Direct(vec![PathClass::Tailnet]));
    }
    out.push(Phase::Relays);
    if !away && tailnet {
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
    /// A direct path won; the relays tried before it, if any, failed as listed.
    Direct(RaceWin<S>, Vec<RelayAttempt>),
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
                    Ok(win) => return Ok(Selected::Direct(win, failure.relays)),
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
