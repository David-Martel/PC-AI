use anyhow::Result;
use pcai_tb::benchmark::run_architecture_benchmarks_with_options;
use pcai_tb::configure::{
    check_applied_actions, install_framework, register_local_thunderbolt_fabric_scoped,
    unregister_local_thunderbolt_fabric,
};
use pcai_tb::fabric_plan::{build_plan, FabricObservation, FabricPlan};
use pcai_tb::handshake::discover_thunderbolt_peers_with_options;
use pcai_tb::identity::{load_peer_registry, resolve_peer_identity};
use pcai_tb::lifecycle::run_usb4_lifecycle_evaluation;
use pcai_tb::platform::collect_platform_snapshot;
use pcai_tb::route_plan::{build_route_plan_in, RoutePolicy};
use pcai_tb::stream_preflight::observe_stream_preflight;
use pcai_tb::switch::{
    collect_switch_status, collect_switch_status_with_options, run_switch_observe, run_vnv_verification,
};
use std::env;
use std::path::PathBuf;

fn print_usage() {
    println!(
        "pcai-tb (USB4 / Thunderbolt 4 / Thunderbolt 5 & SFP+ Switch Engine)
Target: {}-{}

USAGE:
  pcai-tb <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
  status          Inspect USB4/Thunderbolt controllers, P2P adapters, MTU, and neighbors via kernel FFI
  identity        Compute deterministic SHA-256 IPv6 LLA, ULA, and commutative pairwise /30 IPv4
  discover        Run async multiplexed peer discovery (NTLM Type-2 AV_PAIR + SSH banner + NDP/ARP)
  watch           Event-driven USB4 hotplug watcher (Windows IpHelper notify / Linux NETLINK_ROUTE; emits NDJSON)
  register        Configure local deterministic LLA/ULA, MTU=62000, and per-port /128 ULA host routes
  unregister      Plan (or with --apply, remove) the addresses and /128 routes that register owns; MTU/metric untouched
  lifecycle       Evaluate USB4 lifecycle states (asleep/disconnected/probing/ready), TTL, standby 506/507, and stale route withdrawal
  topology-plan   Project fresh bilateral USB4 observations into separate segments; never changes networking
  stream-preflight Observe local Linux USB4STREAM surfaces without opening a stream device
  route-plan      Plan /30 addressing, host routes and transit forwarding across USB4 hops and hubs; emits commands, never applies
  route-rekey     Re-key this host's block of a recorded route plan after an adapter moved, keyed on the verified peer; read-only (--previous plan.json [--input register-report.json])
  transit-profile Print the Linux offload .link profile and forwarding sysctl a USB4 transit host needs (prints only)
  switch          Inspect SFP+ switch custody, USB4 router trees, shared 10.* routes (--apply provisions routes)
  verify-custody  Enforce SFP+ switch, USB4 veth symmetry, and metric hierarchy invariants (exits non-zero on violation)
  observe         Capture non-payload switch/bridge/FDB/VLAN telemetry (--apply writes latest.json)
  vnv             Emit vigil_ai (DOC-036) V&V evidence (vigil.hil-device-evidence/v1 + vigil.ms01-usb4-check/v1)
  benchmark       Profile NativeKernelFfi vs AsyncMultiplexedHandshake vs LegacyPowerShellCim
  install         Install pcai-tb binary, and the registry named by --registry or PCAI_TB_REGISTRY, into user paths
  connect         ssh ProxyCommand: race USB4/LAN/tailnet paths, verify the pinned host key, relay stdio
                  (pcai-tb connect --help; docs/networking/ssh-resolution.md)
  ssh-config      Render ~/.ssh/config.d/pcai-fleet.conf from the registry (--apply writes it)
  ssh-known-hosts --seed: copy already-trusted host keys to canonical host names (--apply appends)
  inventory       validate | show | import | schema for the fleet host inventory (pcai.fleet-inventory/1;
                  pcai-tb inventory --help; docs/networking/fleet-inventory.md)
  fabric          routes: rank direct and one-hop relay routes from the inventory and link observations
                  (pcai-tb fabric --help; docs/networking/fabric-routes.md)

COMMON OPTIONS:
  --computer <name>          Target computer name (defaults to local hostname)
  --peer <name>              Peer computer name for commutative pairwise /30 IPv4 or route hint
  --adapter <GUID|MAC>       Select the USB4 adapter for --peer (register/unregister); needed on hub/multi-port hosts
  --repair-adapter <GUID>    Limit register changes to this adapter; repeat for multiple repairs (discovery stays global)
  --registry <path>          Path to thunderbolt-peers.json (then env PCAI_TB_REGISTRY, then ~/.machine on Windows or $XDG_CONFIG_HOME/pcai)
  --output <path>            Output file path for V&V evidence artifact (used by vnv)
  --input <path>             Explicit observation JSON for topology-plan (maximum 1 MiB)
  --previous <path>          Previous topology plan for withdrawn-edge data only
  --policy <path>            Route policy for route-plan (schema pcai.usb4-route-policy/v1; names transit hosts)
  --timeout-ms <ms>          Per-socket handshake timeout in milliseconds (default: 500)
  --iterations <n>           Benchmark iteration count (default: 10)
  --mtu <bytes>              Target USB4 P2P MTU in bytes (default: 62000, range: 1280..=65535)
  --metric <n>               Target interface/route metric (default: 5, range: 1..=9999)
  --apply                    Apply changes (without --apply, register, unregister, switch, observe, and install run in dry-run mode)
  --assign-pairwise-ipv4     Also assign deterministic /30 IPv4 address during register
  --include-disconnected     Include disconnected/down USB4 P2P adapters
  --include-unreachable      Include unreachable candidate slots in discover output
  --fast                     Race WinRM NTLM Type-2 against SSH banner and return on first verified identity
  --debounce-ms <ms>         Hotplug watch debounce window in milliseconds (default: 150)
  --max-events <n>           Maximum hotplug watch events to emit before exiting
  --duration-secs <n>        Maximum hotplug watch duration in seconds before exiting
  --discover                 Run peer discovery automatically when watch sees adapter/address changes
  --emit-initial             Emit an initial snapshot summary event when watch starts
  --skip-legacy              Skip the slow PowerShell CIM baseline during benchmark
  --compact                  Emit compact single-line JSON instead of pretty JSON",
        env::consts::OS,
        env::consts::ARCH
    );
}

fn emit_json<T: serde::Serialize>(val: &T, compact: bool) -> Result<()> {
    if compact {
        println!("{}", serde_json::to_string(val)?);
    } else {
        println!("{}", serde_json::to_string_pretty(val)?);
    }
    Ok(())
}

fn require_arg_value<'a>(args: &'a [String], idx: usize, flag: &str) -> Result<&'a str> {
    if idx + 1 >= args.len() {
        anyhow::bail!("Missing required value for option '{flag}'");
    }
    let val = args[idx + 1].trim();
    if val.is_empty() || val.starts_with("--") {
        anyhow::bail!("Missing or invalid value for option '{flag}': '{}'", args[idx + 1]);
    }
    Ok(val)
}

#[derive(Debug, Clone)]
pub struct ParsedCliArgs {
    pub subcommand: String,
    pub computer: Option<String>,
    pub peer: Option<String>,
    pub adapter: Option<String>,
    pub repair_adapters: Vec<String>,
    pub registry: Option<PathBuf>,
    pub output: Option<PathBuf>,
    pub input: Option<PathBuf>,
    pub previous: Option<PathBuf>,
    pub policy: Option<PathBuf>,
    pub timeout_ms: u64,
    pub iterations: usize,
    pub mtu_bytes: u32,
    pub metric: u32,
    pub apply: bool,
    pub assign_pairwise_ipv4: bool,
    pub include_disconnected: bool,
    pub include_unreachable: bool,
    pub fast: bool,
    pub debounce_ms: u64,
    pub max_events: Option<usize>,
    pub duration_secs: Option<u64>,
    pub discover_on_event: bool,
    pub emit_initial: bool,
    pub skip_legacy: bool,
    pub compact: bool,
}

pub fn parse_cli_args(args: &[String]) -> Result<ParsedCliArgs> {
    if args.is_empty() {
        anyhow::bail!("No subcommand provided. Run 'pcai-tb --help' for usage.");
    }
    let subcommand = args[0].to_ascii_lowercase();
    let mut parsed = ParsedCliArgs {
        subcommand,
        computer: None,
        peer: None,
        adapter: None,
        repair_adapters: Vec::new(),
        registry: None,
        output: None,
        input: None,
        previous: None,
        policy: None,
        timeout_ms: 500,
        iterations: 10,
        mtu_bytes: 62000,
        metric: 5,
        apply: false,
        assign_pairwise_ipv4: false,
        include_disconnected: false,
        include_unreachable: false,
        fast: false,
        debounce_ms: 150,
        max_events: None,
        duration_secs: None,
        discover_on_event: false,
        emit_initial: false,
        skip_legacy: false,
        compact: false,
    };

    let mut i = 1usize;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--computer" | "-c" => {
                let val = require_arg_value(args, i, flag)?;
                parsed.computer = Some(val.to_string());
                i += 1;
            }
            "--peer" | "-p" => {
                let val = require_arg_value(args, i, flag)?;
                parsed.peer = Some(val.to_string());
                i += 1;
            }
            "--adapter" => {
                parsed.adapter = Some(require_arg_value(args, i, flag)?.to_string());
                i += 1;
            }
            "--repair-adapter" => {
                parsed
                    .repair_adapters
                    .push(require_arg_value(args, i, flag)?.to_string());
                i += 1;
            }
            "--registry" | "-r" => {
                let val = require_arg_value(args, i, flag)?;
                parsed.registry = Some(PathBuf::from(val));
                i += 1;
            }
            "--output" | "-o" => {
                let val = require_arg_value(args, i, flag)?;
                parsed.output = Some(PathBuf::from(val));
                i += 1;
            }
            "--input" => {
                parsed.input = Some(PathBuf::from(require_arg_value(args, i, flag)?));
                i += 1;
            }
            "--previous" => {
                parsed.previous = Some(PathBuf::from(require_arg_value(args, i, flag)?));
                i += 1;
            }
            "--policy" => {
                parsed.policy = Some(PathBuf::from(require_arg_value(args, i, flag)?));
                i += 1;
            }
            "--timeout-ms" | "-t" => {
                let val = require_arg_value(args, i, flag)?;
                let n: u64 = val
                    .parse()
                    .map_err(|e| anyhow::anyhow!("Invalid integer for '{flag}': '{val}' ({e})"))?;
                if n == 0 || n > 60_000 {
                    anyhow::bail!("Option '{flag}' must be between 1 and 60000 ms (got {n})");
                }
                parsed.timeout_ms = n;
                i += 1;
            }
            "--iterations" | "-n" => {
                let val = require_arg_value(args, i, flag)?;
                let n: usize = val
                    .parse()
                    .map_err(|e| anyhow::anyhow!("Invalid integer for '{flag}': '{val}' ({e})"))?;
                if n == 0 || n > 10_000 {
                    anyhow::bail!("Option '{flag}' must be between 1 and 10000 (got {n})");
                }
                parsed.iterations = n;
                i += 1;
            }
            "--mtu" => {
                let val = require_arg_value(args, i, flag)?;
                let n: u32 = val
                    .parse()
                    .map_err(|e| anyhow::anyhow!("Invalid integer for '{flag}': '{val}' ({e})"))?;
                if !(1280..=65535).contains(&n) {
                    anyhow::bail!("Option '{flag}' must be between 1280 and 65535 bytes (got {n})");
                }
                parsed.mtu_bytes = n;
                i += 1;
            }
            "--metric" => {
                let val = require_arg_value(args, i, flag)?;
                let n: u32 = val
                    .parse()
                    .map_err(|e| anyhow::anyhow!("Invalid integer for '{flag}': '{val}' ({e})"))?;
                if !(1..=9999).contains(&n) {
                    anyhow::bail!("Option '{flag}' must be between 1 and 9999 (got {n})");
                }
                parsed.metric = n;
                i += 1;
            }
            "--apply" => parsed.apply = true,
            "--assign-pairwise-ipv4" => parsed.assign_pairwise_ipv4 = true,
            "--include-disconnected" => parsed.include_disconnected = true,
            "--include-unreachable" => parsed.include_unreachable = true,
            "--fast" => parsed.fast = true,
            "--debounce-ms" => {
                let val = require_arg_value(args, i, flag)?;
                let n: u64 = val
                    .parse()
                    .map_err(|e| anyhow::anyhow!("Invalid integer for '{flag}': '{val}' ({e})"))?;
                if n > 60_000 {
                    anyhow::bail!("Option '{flag}' must be between 0 and 60000 ms (got {n})");
                }
                parsed.debounce_ms = n;
                i += 1;
            }
            "--max-events" => {
                let val = require_arg_value(args, i, flag)?;
                let n: usize = val
                    .parse()
                    .map_err(|e| anyhow::anyhow!("Invalid integer for '{flag}': '{val}' ({e})"))?;
                if n == 0 {
                    anyhow::bail!("Option '{flag}' must be at least 1");
                }
                parsed.max_events = Some(n);
                i += 1;
            }
            "--duration-secs" => {
                let val = require_arg_value(args, i, flag)?;
                let n: u64 = val
                    .parse()
                    .map_err(|e| anyhow::anyhow!("Invalid integer for '{flag}': '{val}' ({e})"))?;
                if n == 0 {
                    anyhow::bail!("Option '{flag}' must be at least 1");
                }
                parsed.duration_secs = Some(n);
                i += 1;
            }
            "--discover" => parsed.discover_on_event = true,
            "--emit-initial" => parsed.emit_initial = true,
            "--skip-legacy" => parsed.skip_legacy = true,
            "--compact" => parsed.compact = true,
            other => {
                anyhow::bail!("Unknown option '{other}'. Run 'pcai-tb --help' for usage.");
            }
        }
        i += 1;
    }

    Ok(parsed)
}

/// Read a bounded explicit observation; never discovers or changes host state.
fn read_topology_json<T: serde::de::DeserializeOwned>(path: &std::path::Path) -> Result<T> {
    use std::io::Read;
    const LIMIT: u64 = 1024 * 1024;
    if !std::fs::metadata(path)?.is_file() {
        anyhow::bail!("Topology input must be a regular file");
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Avoid blocking if a regular path is replaced by a FIFO before open.
        options.custom_flags(libc::O_NONBLOCK);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        anyhow::bail!("Topology input must be a regular file");
    }
    let mut bytes = Vec::new();
    file.take(LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LIMIT {
        anyhow::bail!("Topology input exceeds the 1 MiB limit");
    }
    Ok(serde_json::from_slice(&bytes)?)
}

/// `route-rekey`: re-key this host's block of a recorded route plan after an adapter moved.
/// Read-only: it prints a `pcai.usb4-route-rekey/v1` report, with the re-keyed plan when every
/// local endpoint resolves. Exit code 3 when an endpoint cannot be re-keyed.
async fn run_route_rekey(parsed: &ParsedCliArgs) -> Result<()> {
    use pcai_tb::rekey::{ensure_report_host, live_adapters_from_report, rekey_plan, PeerNames};
    if parsed.apply || parsed.policy.is_some() || parsed.peer.is_some() || parsed.adapter.is_some() {
        anyhow::bail!(
            "route-rekey is read-only; only --previous, --input, --computer, --registry and --compact are accepted"
        );
    }
    let previous_path = parsed.previous.as_deref().ok_or_else(|| {
        anyhow::anyhow!("route-rekey requires --previous (the recorded pcai.usb4-route-plan/v1 file)")
    })?;
    let previous: pcai_tb::route_plan::RoutePlan = read_topology_json(previous_path)?;
    // Live state: a saved `register` report, or a fresh dry-run discovery on this host.
    let report: pcai_tb::configure::ThunderboltRegistrationReport = match parsed.input.as_deref() {
        Some(path) => read_topology_json(path)?,
        None => {
            register_local_thunderbolt_fabric_scoped(
                false,
                parsed.mtu_bytes,
                parsed.metric,
                false,
                None,
                None,
                &[],
                parsed.registry.as_deref(),
            )
            .await?
        }
    };
    let mut names = match pcai_tb::inventory::resolve_inventory_path_from_process(None)
        .ok()
        .and_then(|path| pcai_tb::inventory::load_inventory(&path).ok())
    {
        Some(inventory) => PeerNames::from_inventory(&inventory),
        None => PeerNames::new(),
    };
    for name in pcai_tb::identity::known_fleet_peer_names(parsed.registry.as_deref(), "")? {
        if !names.is_known(&name) {
            names.insert(&name, &[]);
        }
    }
    let host = parsed
        .computer
        .clone()
        .unwrap_or_else(pcai_tb::identity::local_hostname);
    // The live adapters must be this host's: a saved report from another host that faces the
    // same peer, or `--computer` naming a host other than the one discovery just ran on, would
    // re-key this host's block onto another machine's adapter.
    ensure_report_host(&report.computer_name, &host, &names)?;
    let now = chrono::Utc::now();
    let result = rekey_plan(
        &previous,
        &host,
        &live_adapters_from_report(&report),
        &names,
        now,
        now + chrono::Duration::seconds(120),
    )?;
    emit_json(&result, parsed.compact)?;
    let resolved = result.plan.is_some()
        || result
            .endpoints
            .iter()
            .all(|e| matches!(e.outcome, pcai_tb::rekey::EndpointOutcome::Unchanged));
    if !resolved || result.endpoints.is_empty() {
        std::process::exit(3);
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    // The ssh subcommands parse their own arguments. `connect` is dispatched before the global
    // help/version handling so nothing but the SSH stream can ever reach its stdout.
    match args.first().map(|a| a.to_ascii_lowercase()).as_deref() {
        Some("connect") => return pcai_tb::ssh_connect::run_connect(&args[1..]).await,
        Some("ssh-config") => return pcai_tb::ssh_config::run_ssh_config(&args[1..]),
        Some("ssh-known-hosts") => return pcai_tb::ssh_config::run_ssh_known_hosts(&args[1..]),
        Some("transit-profile") => return pcai_tb::transit_profile::run(&args[1..]),
        Some("inventory") => {
            // The inventory subcommands own their exit codes (0 ok, 1 invalid, 2 usage) and their help.
            let mut stdout = std::io::stdout().lock();
            let code = pcai_tb::inventory::cli::run(&args[1..], &mut stdout, &mut std::io::stderr().lock());
            std::io::Write::flush(&mut stdout)?;
            drop(stdout);
            std::process::exit(code);
        }
        Some("fabric") if args.get(1).is_some_and(|a| a.eq_ignore_ascii_case("discover")) => {
            // `fabric discover` probes the network, so it runs on this runtime; same exit codes as `routes`.
            let mut stdout = std::io::stdout().lock();
            let code =
                pcai_tb::fabric_routes::cli::run_discover(&args[2..], &mut stdout, &mut std::io::stderr().lock()).await;
            std::io::Write::flush(&mut stdout)?;
            drop(stdout);
            std::process::exit(code);
        }
        Some("fabric") => {
            // `fabric routes` owns its exit codes (0 ok, 1 invalid input, 2 usage) and its help.
            let mut stdout = std::io::stdout().lock();
            let code = pcai_tb::fabric_routes::cli::run(&args[1..], &mut stdout, &mut std::io::stderr().lock());
            std::io::Write::flush(&mut stdout)?;
            drop(stdout);
            std::process::exit(code);
        }
        _ => {}
    }
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help" || a == "help") {
        print_usage();
        return Ok(());
    }
    if args.iter().any(|a| a == "-V" || a == "--version" || a == "version") {
        println!(
            "pcai-tb {} ({}-{})",
            env!("CARGO_PKG_VERSION"),
            env::consts::OS,
            env::consts::ARCH
        );
        return Ok(());
    }

    let parsed = parse_cli_args(&args)?;
    anyhow::ensure!(
        parsed.repair_adapters.is_empty() || parsed.subcommand == "register",
        "--repair-adapter is only supported by register"
    );

    if parsed.subcommand == "stream-preflight" {
        if args[1..].iter().any(|arg| arg != "--compact") {
            anyhow::bail!("stream-preflight is read-only; only --compact is accepted");
        }
        return emit_json(&observe_stream_preflight(), parsed.compact);
    }

    if parsed.subcommand == "topology-plan" {
        let mut index = 1;
        while index < args.len() {
            match args[index].as_str() {
                "--input" | "--previous" => index += 2,
                "--compact" => index += 1,
                _ => anyhow::bail!(
                    "topology-plan option is unsupported; only --input, --previous and --compact are accepted"
                ),
            }
        }
        if parsed.apply
            || parsed.assign_pairwise_ipv4
            || parsed.computer.is_some()
            || parsed.peer.is_some()
            || parsed.registry.is_some()
            || parsed.output.is_some()
        {
            anyhow::bail!("topology-plan accepts explicit observations only; apply, registry, host overrides and output writes are unsupported");
        }
        let input = parsed
            .input
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("topology-plan requires --input"))?;
        let observation: FabricObservation = read_topology_json(input)?;
        let previous: Option<FabricPlan> = parsed.previous.as_deref().map(read_topology_json).transpose()?;
        let plan = build_plan(&observation, chrono::Utc::now(), previous.as_ref())?;
        emit_json(&plan, parsed.compact)?;
        return Ok(());
    }
    if parsed.subcommand == "route-plan" {
        let mut index = 1;
        while index < args.len() {
            match args[index].as_str() {
                "--input" | "--policy" | "--registry" => index += 2,
                "--compact" => index += 1,
                _ => anyhow::bail!(
                    "route-plan option is unsupported; only --input, --policy, --registry and --compact are accepted"
                ),
            }
        }
        let input = parsed
            .input
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("route-plan requires --input (a pcai.usb4-fabric-observation/v1 file)"))?;
        let policy_path = parsed
            .policy
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("route-plan requires --policy (a pcai.usb4-route-policy/v1 file)"))?;
        let observation: FabricObservation = read_topology_json(input)?;
        let policy: RoutePolicy = read_topology_json(policy_path)?;
        let known: std::collections::BTreeSet<String> =
            pcai_tb::identity::known_fleet_peer_names(parsed.registry.as_deref(), "")?
                .into_iter()
                .map(|name| name.to_ascii_lowercase())
                .collect();
        let config = pcai_tb::address_plane::AddressPlaneConfig::load(parsed.registry.as_deref())?;
        let plan = build_route_plan_in(&observation, &policy, &known, chrono::Utc::now(), &config)?;
        emit_json(&plan, parsed.compact)?;
        if plan.address_plane.refused {
            anyhow::bail!(
                "pcai-tb route-plan: the configured address planes are refused: {}",
                plan.address_plane.summary_lines().join("; ")
            );
        }
        return Ok(());
    }
    if parsed.subcommand == "route-rekey" {
        return run_route_rekey(&parsed).await;
    }
    if parsed.input.is_some() || parsed.previous.is_some() || parsed.policy.is_some() {
        anyhow::bail!(
            "--input, --previous and --policy are only supported by topology-plan, route-plan and route-rekey"
        );
    }

    match parsed.subcommand.as_str() {
        "status" | "identity" | "discover" | "watch" | "register" | "unregister" | "lifecycle" | "switch"
        | "verify-custody" | "observe" | "vnv" | "benchmark" | "install" => {
            load_peer_registry(parsed.registry.as_deref())?;
        }
        other => {
            anyhow::bail!("Unknown subcommand '{other}'. Run 'pcai-tb --help' for usage.");
        }
    }

    if parsed.adapter.is_some() && !matches!(parsed.subcommand.as_str(), "register" | "unregister") {
        anyhow::bail!("--adapter is only supported by register and unregister");
    }

    match parsed.subcommand.as_str() {
        "status" => {
            let snap = collect_platform_snapshot(parsed.include_disconnected)?;
            emit_json(&snap, parsed.compact)?;
        }
        "identity" => {
            let id = resolve_peer_identity(
                parsed.computer.as_deref(),
                parsed.peer.as_deref(),
                parsed.registry.as_deref(),
            )?;
            emit_json(&id, parsed.compact)?;
        }
        "discover" => {
            let peers = discover_thunderbolt_peers_with_options(
                parsed.include_disconnected,
                parsed.timeout_ms,
                parsed.include_unreachable,
                parsed.fast,
                parsed.registry.as_deref(),
            )
            .await?;
            emit_json(&peers, parsed.compact)?;
        }
        "watch" => {
            pcai_tb::watch::run_watch(
                pcai_tb::watch::WatchOptions {
                    debounce_ms: parsed.debounce_ms,
                    max_events: parsed.max_events,
                    duration_secs: parsed.duration_secs,
                    discover: parsed.discover_on_event,
                    fast_identify: parsed.fast,
                    timeout_ms: parsed.timeout_ms,
                    include_disconnected: parsed.include_disconnected,
                    emit_initial: parsed.emit_initial,
                    compact: parsed.compact,
                },
                parsed.registry.as_deref(),
            )
            .await?;
        }
        "register" => {
            if parsed.computer.is_some() {
                anyhow::bail!("register targets this machine; --computer is only supported for identity inspection");
            }
            let report = register_local_thunderbolt_fabric_scoped(
                parsed.apply,
                parsed.mtu_bytes,
                parsed.metric,
                parsed.assign_pairwise_ipv4,
                parsed.peer.as_deref(),
                parsed.adapter.as_deref(),
                &parsed.repair_adapters,
                parsed.registry.as_deref(),
            )
            .await?;
            emit_json(&report, parsed.compact)?;
            if parsed.apply {
                check_applied_actions(&report.actions)?;
            }
        }
        "unregister" => {
            if parsed.computer.is_some() || parsed.assign_pairwise_ipv4 {
                anyhow::bail!("unregister targets this machine and accepts only --peer, --adapter, --registry, --apply and --compact");
            }
            let report = unregister_local_thunderbolt_fabric(
                parsed.apply,
                parsed.peer.as_deref(),
                parsed.adapter.as_deref(),
                parsed.registry.as_deref(),
            )?;
            emit_json(&report, parsed.compact)?;
            if parsed.apply {
                check_applied_actions(&report.actions)?;
            }
        }
        "lifecycle" => {
            let report =
                run_usb4_lifecycle_evaluation(parsed.apply, parsed.timeout_ms, parsed.registry.as_deref()).await?;
            emit_json(&report, parsed.compact)?;
            if !report.overall_valid {
                anyhow::bail!("pcai-tb lifecycle failed validation checks");
            }
        }
        "switch" => {
            let report = collect_switch_status_with_options(parsed.registry.as_deref(), parsed.apply)?;
            emit_json(&report, parsed.compact)?;
            if parsed.apply && !report.custody_valid {
                anyhow::bail!("pcai-tb switch --apply failed: {}", report.errors.join("; "));
            }
        }
        "verify-custody" => {
            let report = collect_switch_status(parsed.registry.as_deref())?;
            emit_json(&report, parsed.compact)?;
            if !report.custody_valid {
                anyhow::bail!("pcai-tb verify-custody failed: {}", report.errors.join("; "));
            }
        }
        "observe" => {
            let snap = run_switch_observe(parsed.apply, parsed.registry.as_deref())?;
            emit_json(&snap, parsed.compact)?;
        }
        "vnv" => {
            let evidence = run_vnv_verification(parsed.registry.as_deref(), parsed.output.as_deref())?;
            emit_json(&evidence, parsed.compact)?;
            if !evidence.custody_valid {
                anyhow::bail!("pcai-tb vnv failed: overall_status={}", evidence.overall_status);
            }
        }
        "benchmark" => {
            let report = run_architecture_benchmarks_with_options(
                parsed.iterations,
                parsed.timeout_ms,
                !parsed.skip_legacy,
                parsed.fast,
                parsed.registry.as_deref(),
            )
            .await?;
            emit_json(&report, parsed.compact)?;
        }
        "install" => {
            let report = install_framework(parsed.apply, parsed.registry.as_deref())?;
            emit_json(&report, parsed.compact)?;
            if parsed.apply && !report.overall_success {
                anyhow::bail!("pcai-tb install --apply failed: {}", report.errors.join("; "));
            }
        }
        other => {
            anyhow::bail!("Unknown subcommand '{other}'. Run 'pcai-tb --help' for usage.");
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::parse_cli_args;

    // Protects: default discover/probe timeout stays above Windows' 300ms InitialRTO.
    // Detects: accidental regression to the legacy 220ms default that raced cold ARP resolution.
    // Needs: CLI argument slice only. Breadcrumb: parse_cli_args.
    #[test]
    fn default_timeout_ms_is_500_above_windows_initial_rto() {
        let parsed = parse_cli_args(&["discover".to_string()]).expect("parse default discover args");
        assert_eq!(parsed.timeout_ms, 500);

        let custom = parse_cli_args(&["discover".to_string(), "--timeout-ms".to_string(), "750".to_string()])
            .expect("parse explicit timeout-ms");
        assert_eq!(custom.timeout_ms, 750);
    }

    #[test]
    fn benchmark_cli_parses_fast_and_skip_legacy_flags() {
        let default_args = parse_cli_args(&["benchmark".to_string()]).expect("parse default benchmark args");
        assert!(!default_args.fast);
        assert!(!default_args.skip_legacy);

        let fast_args = parse_cli_args(&[
            "benchmark".to_string(),
            "--fast".to_string(),
            "--skip-legacy".to_string(),
            "--iterations".to_string(),
            "3".to_string(),
        ])
        .expect("parse fast benchmark args");
        assert!(fast_args.fast);
        assert!(fast_args.skip_legacy);
        assert_eq!(fast_args.iterations, 3);
    }
}
