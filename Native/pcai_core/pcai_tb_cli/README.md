# `pcai_tb_cli` (`pcai-tb`)

This crate imports Windows and Linux Thunderbolt/USB4 and SFP+ switch control-plane observation work for review. Its source custody, exact revisions, observed limitations and isolated Linux/Windows QA are recorded in `source-custody.json`. It is not an upstream release or a qualified automatic network provisioning service.

## Install, build, test and run

From the `Native/pcai_core` workspace:

```bash
cargo check -p pcai-tb --all-targets
cargo clippy -p pcai-tb --all-targets -- -D warnings
cargo test -p pcai-tb
cargo install --path pcai_tb_cli --locked --bin pcai-tb
pcai-tb status --compact
```

## Offline peer-client plans

The separate `pcai-usb4-client` binary renders source-bound IPv4/IPv6 SSH or
SFTP argument arrays. It reads an explicitly named bounded policy file; it does
not inspect interfaces, verify credentials, launch OpenSSH or change networking.
`OfflinePlan` leaves local inspection and peer authentication `NotCollected`.

From `Native/pcai_core`, install, build, test and run with:

```bash
cargo install --path pcai_tb_cli --locked --bin pcai-usb4-client
cargo build --locked -p pcai-tb --bin pcai-usb4-client
cargo test --locked -p pcai-tb --test client_plan_contract
pcai-usb4-client --help
pcai-usb4-client plan --policy /absolute/path/to/client-policy.json
```

Windows requires an ordinary absolute drive path for the policy, such as
`C:/Peer/client-policy.json`. The [native client guide](../../../docs/usb4/native-peer-client.md)
contains policy examples, transport grammar and the remaining execution gates.
The [client contracts](tests/client_plan_contract.rs) and their
[review register](tests/client-plan-review.json) cover this separate entrypoint;
portable tests do not qualify installed USB4 hardware or a runnable session.

## Peer registry location

The peer registry (`thunderbolt-peers.json`) holds real fleet addressing, so it is never a repository file.
`pcai-tb` looks for it in this order and stops at the first rule that applies:

1. `--registry <path>`
2. the `PCAI_TB_REGISTRY` environment variable
3. the per-OS default: `%USERPROFILE%\.machine\thunderbolt-peers.json` on Windows; otherwise
   `$XDG_CONFIG_HOME/pcai/thunderbolt-peers.json` (`~/.config/pcai/thunderbolt-peers.json` when `XDG_CONFIG_HOME`
   is unset or relative), then `~/.machine/thunderbolt-peers.json`, the fleet's private config directory on every OS

A path from the flag or the variable must name a regular file; a missing one is an error, never a fall-through to
the default. When no default file exists the command still runs on its built-in defaults, but prints one warning
to stderr (never to stdout, so `--compact` JSON stays clean) that names every path it searched. The executable's
directory, the working directory and any checkout are not searched.

A peer may set `hostKeyAlias`: the `known_hosts` name its SSH host key is stored under, when that is not the peer
name. It is for a host that runs one SSH server on port 22 and another elsewhere, with different keys, because the
bare name can hold only one of them:

```json
{ "name": "example-server", "sshPort": 31415, "hostKeyAlias": "[example-server.example.test]:31415" }
```

`connect` looks up exactly that name, `ssh-config` writes it as `HostKeyAlias`, and `--host-key-alias` still wins.
It is 1 to 255 letters, digits and `. - _ [ ] :`, not starting with `-`; another value makes the registry fail to
load. Regenerate the ssh fragment after changing it, so that `ssh` and `connect` keep checking the same name.
`ssh-known-hosts --seed` still copies keys to the peer name. Do not set it in the registry of
[`pcai-link-names`](../pcai_link_names/README.md) or the NUC storage repair: both require the peer name.

A peer may set `paths`: the path classes `connect` may use to reach it, any of `usb4`, `lan` and `tailnet`. Set it for
a host without USB4, so that `connect` does not try link-local leads that can only time out or reach another host:

```json
{ "name": "example-nas", "paths": ["lan", "tailnet"] }
```

Without the field every class is used. `--path` on the command line wins over it. `ssh-config` writes no alias pinned
to a class left out (no `-tb` above) and no `--via` relay whose second hop uses it; regenerate the fragment after
changing the field. Any other value, or an empty list, makes the registry fail to load.

The repository ships [`Config/thunderbolt-peers.example.json`](../../../Config/thunderbolt-peers.example.json) with
documentation values only (RFC 5737 IPv4, RFC 3849 IPv6, RFC 7042 MACs). Copy it to the default location and
replace the values with your fleet's to start; `Config/thunderbolt-peers.json` is gitignored so a real copy cannot
be committed by accident. `pcai-tb install --apply` copies the file named by `--registry` or `PCAI_TB_REGISTRY` to
the default location and never copies a repository file. The test
[`example_config_guard`](tests/example_config_guard.rs) fails when a shipped example holds an address outside the
documentation ranges. See also the [SSH resolver guide](../../../docs/networking/ssh-resolution.md).

The example's ULA prefix, `fd00:db8:1`, is in the scrub-label space `fd00:db8::/32`. `route-plan` and `register`
refuse a prefix there so an example copied verbatim cannot configure a live adapter; replace `ulaPrefix` with your
own random `fd00::/8` prefix. To run the example end to end in a test, set `PCAI_TB_ALLOW_LABEL_PREFIX=1`. The
address-plane guards are described in [address planes](../../../docs/usb4/address-planes.md).

## Subcommands

The examples below read the registry from the default location. Add `--registry <path>` (for example the example
file above) to read another.

```bash
pcai-tb status --compact
pcai-tb stream-preflight --compact
pcai-tb identity --computer dtm-p1gen9 --peer dtm-super-nuc --compact
pcai-tb identity --computer dtm-p1gen9 --peer dtm-super-nuc --registry ../../../Config/thunderbolt-peers.example.json --compact
pcai-tb discover --timeout-ms 500 --compact
pcai-tb register --peer dtm-super-nuc --compact
pcai-tb switch --compact
pcai-tb verify-custody --compact
pcai-tb observe --compact
pcai-tb vnv --output vnv-evidence.json --compact
pcai-tb route-plan --input observation.json --policy route-policy.json
pcai-tb route-rekey --previous recorded-plan.json [--input register-report.json] --compact
pcai-tb transit-profile link                           # Linux offload .link profile for thunderbolt-net (prints only)
pcai-tb transit-profile sysctl [--ipv4] [--ipv6]       # forwarding drop-in; IPv6 only when requested (prints only)
pcai-tb unregister --peer dtm-p1gen9 --adapter 02-00-00-0B-00-19
pcai-tb connect dtm-p1gen9 --resolve-only -v            # ssh ProxyCommand; --resolve-only prints the verified path
pcai-tb connect example-target --via example-relay -v  # after direct usb4/lan, before the tailnet: through a fleet host
pcai-tb ssh-config                                     # ~/.ssh/config.d/pcai-fleet.conf from fleetPeers (--apply writes)
pcai-tb ssh-config --links <obs.json> --identity-file <key>   # plus verified --via relays and IdentityAgent none
pcai-tb ssh-config --from <host> --links <obs.json>           # render as another fleet host (dry run for that host)
pcai-tb ssh-known-hosts --seed                         # copy already-trusted host keys to host names (--apply appends)
pcai-tb inventory validate --inventory ../../../Config/fleet-inventory.example.json   # pcai.fleet-inventory/1
pcai-tb inventory show --host example-gated --json --inventory ../../../Config/fleet-inventory.example.json
pcai-tb inventory import --from-fleet-paths fleet-paths.json --from-thunderbolt-peers thunderbolt-peers.json [--prefer fleet-paths] [--out fleet-inventory.json]
pcai-tb fabric routes --from example-roamer --location home [--links links.json] --inventory ../../../Config/fleet-inventory.example.json
pcai-tb fabric discover --location home --out links.json   # probes the network from this host
```

`connect`, `ssh-config` and `ssh-known-hosts` are the fleet SSH resolver: candidates from the live USB4 interfaces,
LAN DNS and tailnet DNS, an RFC 8305 race, and a host-key check against `known_hosts` before ssh gets the stream. They
are described in [fleet SSH resolution](../../../docs/networking/ssh-resolution.md); their test review register is
[tests/ssh-resolver-review.json](tests/ssh-resolver-review.json). `connect --via` adds a relay path class (through another
fleet host, over its USB4 link or the LAN), described in [relays](../../../docs/networking/ssh-relays.md) with the
register [tests/ssh-relay-review.json](tests/ssh-relay-review.json).

`inventory` is the single fleet host table that `connect`, `ssh-config` and the launchers will read in later changes: per-host
names, host-key identity, ordered routes (USB4, LAN, 10 GbE LAN, IoT, tailnet, jump, Cloudflare tunnel) with locations and
probe gates, service ports and Wake-on-LAN MACs. For now it validates, shows and imports; `connect` does not read it. The
schema is [Config/fleet-inventory.schema.json](../../../Config/fleet-inventory.schema.json), the synthetic example is
[Config/fleet-inventory.example.json](../../../Config/fleet-inventory.example.json) and the real values stay in
`~/.machine/fleet-inventory.json`, never committed. Exit codes are 0 ok, 1 validation errors or a failed import, 2 usage.
The inventory path is `--inventory`, then `PCAI_FLEET_INVENTORY`, then a per-OS default; the code carries no host data, and a
test fails on any new real-looking address in this crate ([tests/address-allowlist.txt](tests/address-allowlist.txt) lists the
older findings as counts). `inventory validate --headscale-nodes` cross-checks tailnet names against headscale-ops.
See [fleet host inventory](../../../docs/networking/fleet-inventory.md) and the design with its reviewer comments,
[fleet fabric routing](../../../docs/design/FLEET_FABRIC_ROUTING_DESIGN.md); the test review register is
[tests/fleet-inventory-review.json](tests/fleet-inventory-review.json).

`fabric routes` reads the inventory and optional `pcai.fabric-links/1` observations and ranks every route from one host to
each other host: direct routes, and one-hop relays through a fleet host when one hop of the relay is a cabled USB4 link. Hops
observed down or presenting an unpinned host key are reported but never selected; USB4 links observed but not declared are
reported as drift. It never touches the network; `fabric discover` makes the observations, reading each other host's
SSH host key over every route and over the derived USB4 /30 of any live cable, with a bounded timeout per probe. See [fleet route graph](../../../docs/networking/fabric-routes.md); the
test review register is [tests/fabric-routes-review.json](tests/fabric-routes-review.json).

Use `stream-preflight` to check local Linux USB4STREAM control and device visibility.
It reports the observed `CONFIG_USB4_STREAM` setting from `/proc/config.gz` or
the boot configuration for the running release. `Unspecified` means a readable
configuration omits the symbol. `Unavailable` means neither source supplied
usable evidence. The separate configfs result describes the exact mount at
`/sys/kernel/config` in the caller's namespace. Transfer qualification stays
`NotTested`.
Windows returns `UnsupportedPlatform`. See [USB4 transport qualification](../../../docs/usb4/rdma-preview.md#linux-and-mixed-fleets).

`route-plan` plans /30 addressing, host routes and transit forwarding for hosts joined through hubs or an intermediate host. It only prints commands; see [multi-hop routing](../../../docs/usb4/multi-hop-routing.md).
`route-rekey` is the read-only follow-up after Windows re-enumerates an adapter: it matches this host's endpoints of a recorded plan to the live adapters by the peer a handshake verified behind each one, and prints the re-keyed host block when every endpoint resolves (exit 3 otherwise). A register report from another host, or a plan already re-keyed for another host, is an error. See [re-keying](../../../docs/usb4/multi-hop-routing.md#re-keying-after-an-adapter-moves).
`transit-profile` prints the settings a Linux USB4 transit host needs: the offload `.link` profile and the forwarding sysctl drop-in that the reference Linux host carries. It needs no registry, writes nothing and fails with empty stdout on bad input; see [switch mode parity](../../../docs/usb4/switch-mode-parity.md).

`unregister` is the inverse of `register`. Without `--apply` it only plans. It recomputes ownership from the registry: this host's deterministic LLA and ULA addresses, the derived pairwise /30 for a fleet peer, and that peer's /128 ULA routes. A peer counts as present on the link if its /30, a neighbor entry or one of its routes is there, or if it is named with `--peer`. Routes are read from the interface's route table, so routes registered without a /30 are found too. Nothing else is touched. MTU and interface metric are left unchanged, because `register` records no preimage; the report's `Notes` give the manual restore command. A route delete that fails is accepted as already absent only after re-reading the route table.

On a hub, dock or multi-port host there is one USB4 adapter per peer. `register --peer` and `unregister --peer` then need `--adapter <GUID|MAC>`. Without it, `register` refuses a hint that discovery did not bind, and `unregister` refuses any peer-scoped run. Both report a failed `PeerHintGate` action and change no adapter. This stops a peer-scoped `unregister` from removing local addresses that another registered link on the same host still uses. Earlier versions dropped the hint silently. Aliases and indices never select an adapter, because Windows renumbers them when the cable path changes.

`status`, `switch`, `verify-custody`, `observe`, and `vnv` are strictly read-only by default. Route mutation (`--apply-routes`) additionally requires `PC_AI_ALLOW_ROUTE_MUTATION=1` and fails closed on pre-existing conflicting routes.

## Failure contracts and tests

`tests/registry_cli.rs` invokes the actual CLI executable. It protects the entrypoint against malformed JSON, unknown schemas, duplicate fleet addresses and missing explicit configuration; these must fail before producing success JSON or installing files. A valid configuration is a positive control. `src/configure.rs` tests failed file copies and failed OS action reports. `src/platform/linux.rs` tests missing, negative, overflowing and malformed speed measurements. The existing integer JSON schema uses zero for unknown speed; zero is not observed throughput.

Unknown link speed must not become an invented 20Gb/s measurement. Failed installation copies propagate an error. Applied registration emits its action report then exits nonzero if an action failed.

Headless Windows identity falls back to `GetComputerNameW` when process hostname
variables are missing or blank. Registration with no connected USB4 adapters
reports `OverallSuccess=false` and an unapplied `RegistrationPresenceGate` error.
`register --apply` additionally requires the resolved local fleet identity to
match the OS machine identity, independently of environment overrides. It rejects
`--computer`; explicit host selection remains available for `identity` inspection.
These gates run before peer discovery and adapter mutation. Ordinary dry-run
inspection remains available for unknown machines.

All Windows child commands in configuration, lifecycle, switch observation and
the legacy benchmark use [the background command helper](src/platform/mod.rs),
which sets `CREATE_NO_WINDOW`; Linux commands retain their existing behavior.
[CLI regressions](tests/registry_cli.rs) test a real sanitized child process and
a real child with no console window; [configuration regressions](src/configure.rs)
cover absence, identity mismatch, unknown identity and admitted matching identity.
The [runtime test review register](tests/runtime-review.json) records the exact
source reviewed. These controls do not qualify physical unplug, reboot or sleep.

On Windows, [adapter configuration](src/configure.rs) writes both `store=active`
and `store=persistent` when applying or rolling back interface MTU and interface
metric so the live `ActiveStore` stays consistent with `PersistentStore`. Both
MTU and interface metric track symmetric IPv4 and IPv6 preimages: a partial
apply (one address family or one store succeeding while the other fails) rolls
back the mutated family, and a later registration failure restores each family's
distinct preimage in reverse order. Windows IPv4 assignment derives the
dotted-decimal mask from the prefix length (`prefix_len_to_netmask`). Before
planning `PeerIPv6ULARoute128`, `register` reads the interface's installed `/128`
IPv6 routes with metric and on-link status (`installed_ipv6_host_route_entries`).
A pre-existing peer host route reports `AlreadyInDesiredState=true` and skips
mutation only when it is already on-link with the requested metric and no
lower-metric, equal-metric non-on-link or unknown-metric route competes with it.
Rollback acts on the exact route identity this invocation created or changed,
never on a prefix: on Windows it deletes only the on-link `::` next-hop entry
that was added (`netsh interface ipv6 delete route <prefix> <idx> ::`), or
restores the prior metric of a pre-existing on-link entry updated in place; on
Linux it deletes only the exact `(prefix, dev, metric)` entry
(`ip -6 route del <prefix> dev <alias> metric <m>`). A Linux route is recorded
as created only when the table was readable and every existing entry for the
prefix has a known metric different from the requested one; an unreadable table
or an entry with an omitted or unparsed metric is unknown, never absent, so
rollback cannot remove a pre-existing route.
If a Windows route apply fails both `add route` and fallback `set route`, both
errors are preserved in the action report.

`src/switch.rs` tests fail-closed evaluation for:
- Exact Linux custody `ifalias` equality (`ms01-switch:<owner>` and `ms01-usb4:<owner>`), rejecting prefix collisions (`ms01-switch:<owner>-extra`), wrong `phase`, missing displaced interfaces, or mismatched veth peer `ifindex`/`link_index`.
- Shared `flock(LOCK_SH | LOCK_NB)` acquisition and root-owned non-symlink directory/file mode verification before reading `/var/lib/ms01-network-switch/current.json` and `/var/lib/ms01-network-switch/<interface>/current.json`.
- Read-only invocation and validation of `/usr/local/sbin/ms01-usb4-extension check` (`schema: "vigil.ms01-usb4-check/v1"`), distinct from PC-AI's internal `PcaiLinuxUsb4Observation` (`schema: "pcai.linux-usb4-observation/v1"`).
- Exact IPv4 route destination + netmask + gateway verification (`Active Routes:` on Windows, `ip -4 -j route show` on Linux) and exact IPv6 address token matching on Windows (`::9` does not match `::99`).
- Fail-closed Windows interface metric hierarchy checks when `entries`/`connected` is empty or any connected `usb4-p2p`/`wired-lan`/`wifi` interface has `metric: None`.
- Pending TPM intake gates (`PENDING-FABRIC-F09..F13`, `tpm_admission_status: "PENDING_TPM_INTAKE"`, `acceptance_credit: false`) using the closed verdict enum (`PASS`, `FAIL`, `SKIP_NOT_APPLICABLE`, `BLOCKED_MISSING_PROVIDER`, `HOLD_PENDING_TPM_INTAKE`).

## Discovery profiling

From the `Native/pcai_core` workspace:

```bash
pcai-tb benchmark --iterations 5 --compact
```

[Discovery profiling](src/benchmark.rs) times native platform inventory, native
peer handshake, and an optional Windows PowerShell/CIM subprocess. The handshake
and PowerShell pipelines each attempt up to five samples. The PowerShell child
has a ten-second process deadline and a 4 KiB limit per output stream. Its scope
includes process startup and adapter/neighbor enumeration. Use `--skip-legacy`
to omit the PowerShell pipeline.

`LegacyBaselineStatus` distinguishes `NotRequested`, `Unsupported`, `Failed`,
`Partial`, and `Measured`. `LegacyBaselineAttempts` counts attempted subprocesses.
The legacy row's `Iterations` counts successful samples, and its statistics use
only those samples. The `ItemsDiscovered` value comes from the last successful
sample. Linux reports `Unsupported` for a requested PowerShell/CIM baseline.
The existing `SpeedupVsLegacyBaselineX` JSON field is `null` because the pipelines
profile different workloads. Use repeated timings of the same workload on the
same host to assess a performance change.

Run the [benchmark selectors](src/benchmark.rs) from `Native/pcai_core` with
`cargo test --locked -p pcai-tb --lib benchmark::tests`. The
[selector review register](tests/benchmark-review.json) binds the measured-sample
contract to the source.

## Deployment limits

The Windows lifecycle power/service provider has a ten-second process deadline
and a 256 KiB capture limit per output stream. It queries `Win32_PnPEntity`,
`MSFT_NetAdapter`, and `MSFT_NetAdapterPowerManagementSettingData` directly
through built-in `Get-CimInstance` (avoiding `NetAdapter`/`PnpDevice` CDXML
compatibility module imports that can exceed the 10 s deadline on cold hosts)
and walks PnP parent ancestry natively via `cfgmgr32` (`CM_Locate_DevNodeW` /
`CM_Get_Parent`). It falls back to Windows PowerShell
only when `pwsh` cannot be found, rather than retrying a timeout or failed query.
Service absence is recorded only for the exact missing-service error; provider
failures yield Unknown service/standby state, no invented power records, and a
report warning. TBService and ShareTBService are queried separately; neither is a
license prerequisite for the PC-AI observer. No service is started or stopped.

Required root/dock or two-hub qualification refuses missing or partial ancestry.
An observed root and PCI host router are required; a configured topology hint
cannot replace the observed two-hub class. Explicit host-port-control scope
remains admitted without qualifying a two-hub requirement, and external bridge
custody remains separate. Rejected admission blocks configuration reapply while
preserving verified Ready transport and its existing routes. Expected router
names never fill observed router fields; absent speed data is zero (unknown),
while explicit reported metadata keeps its existing precedence.

The [provider controls](src/lifecycle.rs) cover real delayed, inherited-pipe,
nonzero and oversized child processes, malformed responses, fallback policy and
Windows PowerShell fixtures for missing services versus denied service/PnP/
adapter/power queries. [Their review register](../../../Tests/Portable/usb4-provider-bounds-review.json)
records the exact selectors and source. Windows timeout cleanup terminates the
direct provider; the shared executor does not provide all-descendant Job Object
containment. The inherited-pipe control uses an owned, two-second self-expiring
descendant and qualifies bounded return only. Physical hot-plug and sleep remain
separate hardware acceptance.

Run these process controls under both `cargo test --locked -p pcai-tb` and
`cargo nextest run --locked -p pcai-tb` when changing their harness.
[Nextest runs individual tests in separate processes](https://nexte.st/docs/design/why-process-per-test/);
`--exact` is an ordinary test-selection argument, not a child-fixture marker.
Explicit per-child environment markers select the finite fixture bodies. The
control rejects missing, foreign or mismatched markers before it can skip an
assertion. The output control's 1024-byte threshold excludes ordinary harness
text while rejecting the 8192-byte fixture payload; production capture limits
are unchanged by this test-harness threshold.
On Windows the inherited-pipe control also allows its known two-second fixture
descendant three seconds to expire after the inner deadline assertion. That
bounded cleanup fence prevents fixture leakage into the nextest lifecycle; it
does not extend the production provider deadline or prove process-tree cleanup.

Linux currently reports hard-coded interface metrics; MTU configuration does not set the requested metric. Registration is temporary `ip` configuration, without NetworkManager ownership or reboot persistence. Windows metric changes likewise require review. Do not deploy automatic apply until those contracts, strict CLI argument validation, cancellation/timeouts, identity authentication, route rollback and management-path preservation are implemented and tested.

No throughput, reconnect, DHCP forwarding, bridge-loop protection, or hardware acceptance is established by the unit tests. Discovery hints and SSH/NTLM banners are not authenticated host identity. Benchmark collection is not a link throughput benchmark.

## Source custody and review follow-through

[source-custody.json](source-custody.json) preserves hashes from both Windows
development variants and the historical reconciled candidate. The selector
review registers above bind subsequent changes to their own reviewed sources.

Future addressing work should prioritize explicit IPv6 link-local interface scopes and an allocated fleet ULA prefix, with IPv4 fallback where needed. Do not infer a trusted peer from an unauthenticated hostname, hard-code new addresses, or bridge independent upstream networks without loop/domain admission checks.

## Shared Windows/Linux topology contract

The [fleet control-plane proposal](https://github.com/David-Martel/vigil-spark/pull/2804)
and [namespace observation integration](https://github.com/David-Martel/vigil-spark/pull/2805)
define the current integration direction. These are reviewed candidates, not a
claim that this CLI already implements their complete provisioning workflow.

Windows/Linux providers must distinguish approved host identity, replaceable
adapter instance, current interface/namespace/zone, L2 segment, L3 route and
service/transit authorization. Link-local discovery is per-segment; it cannot
resolve an intermediate routed hop by itself. A hub/router tree is not proof of
an Ethernet path. Parallel SFP and USB4 paths require explicit cycle/return-route
checks before creating any bridge or forwarding grant.

Extend the same observation/plan/verify contract to available Wi-Fi AP/P2P radios,
Bluetooth/BLE service hints and platform diagnostics. Read actual driver binding,
firmware, interface modes, concurrency/regulatory limits and effective permissions.
Do not claim AP readiness from USB enumeration or station bridging without
compatible four-address support. Windows and Linux need separate native providers
for Wi-Fi, firewall, capture drivers and privilege grants; portable contracts do
not imply identical implementation or automatic NAT/bridge equivalence.

Approved provisioning should generate minimal owned group/device/helper/firewall
changes, retain source epoch and accounting, preserve independent management,
verify loaded state and support explicit revocation. Capture plans bind exact
asset/bus/namespace, lease, filter and duration/size limits; usbmon, USBPcap, Npcap,
ETW and packet capture have distinct capability and permission states. Discovery
never starts unrestricted payload collection or retunes an active sensor radio.

Preserve the read-only MS01 schema's structural scope (`network_ready: null`),
fail-closed registry behavior and isolated per-variant build targets. New
traceability IDs (`PENDING-FABRIC-F09..F13`) remain pending TPM admission
(`acceptance_credit: false`); USB4 evidence cannot credit RDMA-specific gates.
