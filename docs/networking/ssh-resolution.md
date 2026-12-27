# Fleet SSH resolution: names, host keys and observed paths

`pcai-tb connect` is an ssh `ProxyCommand`. Given a fleet host name, it finds a working path by
looking at the network now (USB4 link-local, LAN DNS, tailnet DNS), checks that the path presents
the host key already pinned for that name, and relays ssh's stdio over it. `pcai-tb ssh-config`
writes the ssh configuration that uses it, and no SSH configuration line holds an IP address.

It implements the ProxyCommand relay that [dual-stack endpoints](dual-stack.md) left for later
(PC-AI#402, "PR-C"), and the client side of two sentinel-spark decisions: #2962
[fleet dynamic addressing](https://github.com/David-Martel/sentinel-spark/blob/main/docs/network/fleet-dynamic-addressing.md)
(identity is the host name plus its SSH host keys; candidates come from observation; a candidate
counts only once SSH presents the pinned key; the fastest working path wins) and #2846 (an ordered
candidate list per target). For the Windows fleet it supersedes the hand-written IP aliases in
`~/.ssh/config` and `vigil_fleet_access.py` from sentinel-utils.

The per-host routes that `connect` hard-codes today (USB4, LAN name, tailnet name) are moving into one
[fleet host inventory](fleet-inventory.md) (`pcai.fleet-inventory/1`). That change added the schema, the validator and an importer
only; `connect` still builds its candidates as described here.

## Install, build, test, run

```powershell
# Build (Windows hosts use CargoTools; plain cargo works on Linux)
Import-Module CargoTools
Invoke-CargoWrapper -ArgumentList @('--raw', 'build', '-p', 'pcai-tb', '--release', '--bin', 'pcai-tb')   # from Native/pcai_core

# Test
Invoke-CargoWrapper -ArgumentList @('--raw', 'clippy', '-p', 'pcai-tb', '--all-targets', '--', '-D', 'warnings')
Invoke-CargoWrapper -ArgumentList @('--raw', 'test', '-p', 'pcai-tb')
Invoke-Pester -Path Tests/Unit/PcaiUsb4Reregister.Tests.ps1, Tests/Unit/PcaiLinkHealth.Tests.ps1
```

Install the binary per user (nothing here needs elevation), in **one** of two ways.

From your own build:

```powershell
Copy-Item Native/pcai_core/target/release/pcai-tb.exe ~/bin/pcai-tb.exe
```

From CI, without compiling. "USB4 lifecycle contracts" publishes `pcai-tb` and `pcai-link-names` from `main` as
`pcai-usb4-bin-windows-x64` and `pcai-usb4-bin-linux-x64`, kept 90 days; dispatch it on `main` for a fresh one.
`--event push` matters, because a pull request's run is not a `main` build. On Linux, `chmod +x` the two programs.

```powershell
$run = gh run list --repo David-Martel/PC-AI --workflow usb4-lifecycle.yml --branch main --event push --status success --limit 1 --json databaseId,headSha | ConvertFrom-Json
$dir = (New-Item -ItemType Directory (Join-Path $env:TEMP "pcai-usb4-bin-$($run.databaseId)")).FullName
gh run download $run.databaseId --repo David-Martel/PC-AI --name pcai-usb4-bin-windows-x64 --dir $dir
if ((Get-Content "$dir/SOURCE_COMMIT") -ne $run.headSha) { throw 'artifact is not from the listed commit' }
Get-Content "$dir/SHA256SUMS" | ForEach-Object { $hash, $name = $_ -split '  '; if ((Get-FileHash "$dir/$name").Hash -ne $hash) { throw "hash mismatch: $name" } }
Copy-Item "$dir/pcai-tb.exe" ~/bin/pcai-tb.exe
```

Then set up and use it:

```powershell
pcai-tb ssh-known-hosts --seed                     # plan: which already-trusted keys to copy to host names
pcai-tb ssh-known-hosts --seed --apply             # append them (backup: known_hosts.before-pcai-<sha8>)
pcai-tb ssh-config                                 # print the fragment
pcai-tb ssh-config --apply --install-include       # write ~/.ssh/config.d/pcai-fleet.conf and the Include
pcai-tb ssh-config --links <observations.json> --identity-file ~/.ssh/<key>   # with verified relays and the fleet key

# Run
ssh dtm-p1gen9 hostname                            # any path
ssh dtm-p1gen9-tb hostname                         # USB4 only (-lan: LAN only, -ts: tailnet only)
pcai-tb connect dtm-p1gen9 --resolve-only -v       # which path would win, with timings, as JSON
```

On Linux the binary goes to `~/.local/bin/pcai-tb`; `ssh-config` uses that path by default.

## Why not names, IPs or mDNS directly

Measured on 2026-12-01 from dtm-carbon-two:

| Source | What it returns | Problem |
| --- | --- | --- |
| Bare name (`dtm-p1gen9`) | Tailnet `100.64.x` from a Tailscale-written hosts-file section | A cache with a week-long lifetime: exactly what goes stale |
| `<host>.lan.dtmventures.com` | UDM records, TTL 0. gen9 and super-nuc: A and AAAA; dtm-work: A only; gen7: A | No record for carbon-two, ms01 or the NAS. AAAA can be dead (below) |
| `<host>.vpn.dtmventures.com` | MagicDNS, A only, TTL 5 | Fine, slower path |
| mDNS `<host>.local` | Foreign-VLAN prefixes, zone-less `fe80::`, USB4 addresses | Polluted; not used |
| Hand-written `HostName <ip>` | Whatever was true when written | gen9's USB4 MAC changed `00-00-5e-00-53-03` → `00-00-5e-00-53-04` on a cable-path change (PC-AI#459) and every pinned alias broke |

Until 2026-12-01 14:06 local the LAN had a router-advertisement leak (dtm-work's Intel I219
trunk port stripped VLAN tags), so hosts held foreign-VLAN prefixes and AAAA answers could name
addresses that never answer. The hosts now hold only their own VLAN's prefixes, and LAN AAAA is
tried first within the LAN class. UDM records can still lag an address change, so a dead AAAA
remains possible; it only costs one 250 ms stagger step (see the race below), and a test keeps
it that way.

## Candidates, in order

`connect` builds them on every run. Nothing is remembered except the hint described later. A peer whose registry
entry sets [`paths`](../../Native/pcai_core/pcai_tb_cli/README.md#peer-registry-location) gets only those classes, unless
`--path` says otherwise.

1. **USB4**, for each USB4/Thunderbolt interface that is Up now
   ([`usb4_candidates`](../../Native/pcai_core/pcai_tb_cli/src/ssh_connect.rs)):
   - the peer's end of the pairwise IPv4 /30 that both hosts derive from their names
     ([identity](../../Native/pcai_core/pcai_tb_cli/src/identity.rs)), but only on the interface that holds
     this host's end of it, and only when the OS would send to the peer's end from this host's end (the
     same egress proof as the ULAs). Holding the address is not enough, because a more specific LAN or VPN
     route could carry the peer's end elsewhere, and the dial names only the destination. It comes first because a cable that carries only IPv4 fails every
     IPv6 attempt. This host's name is the OS host name matched against the registry, as `ssh-config` and
     the handshake derive it;
   - **routed ends**, for a peer one or more hops away: for every other host in the registry, the peer's end of the
     /30 those two derive, **only when the OS would send to it from an address of a live USB4 interface** and no USB4
     interface of this host holds it (source `usb4-routed`). Nothing about the topology is written down: a host route
     over a cable, as [`route-plan`](../usb4/multi-hop-routing.md) installs on a transit path, is what makes the
     address a candidate, and without one the derived addresses are never dialled. They follow the direct pairwise
     address and precede the link-locals, which cannot reach a host that is not on the link. The proof covers this
     host's hop only: how the transit host forwards is its own routing, and the pinned key decides who answered.
     A caller that asks about this host's own cable passes `--no-routed`, which drops the routed ends and the ULAs,
     takes no `--via`, and neither reads nor writes a hint;
   - the peer's registry short link-local `fe80::d700:<nodeIdHex>` and its SHA-256-derived
     `fe80::d700:<h0>:<h1>:<h2>` ([identity](../../Native/pcai_core/pcai_tb_cli/src/identity.rs)),
     each scoped to the interface's **current** index. ssh would reject a zone by name
     (`%Ethernet 5`), and a numeric zone written into a config goes stale on replug, which is why
     no zone is ever written down. On Windows, the
     [SSH source selector](../../Native/pcai_core/pcai_tb_cli/src/ssh_connect/source.rs)
     uses the matching short or hash source address when it is assigned to that port.
     This keeps narrow peer firewall rules usable across cable changes. It checks the
     OS host name against the fleet registry and refreshes the port GUID before
     connecting. If binding fails or stalls, Windows can choose a source on that
     same port after at most 400 ms or half the connection budget, whichever is less.
     The separate key probe binds to the data socket's actual source with a fresh
     ephemeral port. A replaced adapter or a vanished source at verification time
     disqualifies that path. Run `pcai-tb connect <peer> --path usb4 --no-hint --resolve-only -v`
     to inspect the selected source on stderr. A winning IPv4 path exercises the
     pairwise check above and provides no evidence about IPv6 source selection.
   - up to four link-local neighbours already resolved on that interface (for example the peer's
     EUI-64 address). These are leads, not identities; the key check decides who they are. They
     matter after a replug, before the peer has re-applied its deterministic addresses;
   - the peer's ULAs (`<ula-prefix>::<id>` and the hash form), **only with egress proof**: a
     connected UDP socket (which sends nothing) shows the source address the OS picks, and it must
     belong to a live USB4 interface. Windows uses the strong host model, so that source is on the
     egress interface. Without the proof a network that routes the same prefix could answer.
   - When no deterministic address is a known neighbour on an interface, `connect` fires
     `ping ff02::1%<zone>` in the background and adds any new neighbours 600 ms later. It never
     waits for this: the SYN to a deterministic address triggers neighbour discovery on its own.
2. **LAN**: `<host>.lan.dtmventures.com.` AAAA and A, IPv6 first, families alternating (RFC 8305
   section 4). Link-local and loopback answers are dropped.
3. **Tailnet**: `<host>.vpn.dtmventures.com.`.

Both are also asked under each single-label registry alias of the peer (`<alias>.lan…`, `<alias>.vpn…`) and under the
name you typed, when it differs. A host whose DNS records use an alias is then found without a registry edit. These
are leads like any other: the key pinned for the peer decides.

Names are absolute (trailing dot), so neither a search suffix nor the bare-name hosts section is
consulted. DNS runs concurrently with the USB4 attempts and its answers join the race when they
arrive. The registry's `sshPort` is the default port (dtm-work: 31415); ssh's `%p` overrides it.

## The race and the key check

[`race`](../../Native/pcai_core/pcai_tb_cli/src/ssh_connect.rs):

- TCP connects start in candidate order, one every 250 ms (RFC 8305 "connection attempt
  delay"), or at once when the previous attempt fails. Each connect has its own 3 s timeout, so a
  black-holed AAAA never holds up the next candidate.
- **The LAN gets a head start over the tailnet.** MagicDNS answers from a local cache, so a tailnet name often
  resolves first, and without this the first name to resolve won: hosts on one LAN went through the tailnet. A tailnet
  address is dialled only 300 ms after the start while a USB4 or LAN path can still appear (one of their lookups or
  connects is outstanding), and at once when none can. So a host that is away waits no time when the LAN name has
  no address, and 300 ms when its address is dead.
- The first connection that completes is **verified**: a second, separate connection to the same
  address runs a keyscan-equivalent ([`ssh_wire`](../../Native/pcai_core/pcai_tb_cli/src/ssh_wire.rs)):
  identification, a KEXINIT offering curve25519 and only the host-key algorithms pinned for the
  alias, a KEX_ECDH_INIT, and the host key from the KEX_ECDH_REPLY. The raced connection is held
  untouched meanwhile and becomes the relay, so the two sshd spawns overlap instead of running
  one after the other.
- During the first 2 s of verification, the selector pauses new connections. It then opens a
  second verification slot. While untested paths remain, a hedge rotates out after 2 s.
  A rotated hedge gets one retry with the full probe budget once those paths are exhausted,
  even while a lookup is pending. The primary probe and last hedge also get the full probe
  budget. `--verify-timeout-ms` sets its ceiling and defaults to `--deadline-ms`. The whole
  selection still ends at `--deadline-ms`, which the
  generated configuration sets to SSH `ConnectTimeout` minus 5 s. The longer primary budget
  accommodates the 39 s banner observed on Gen9 on 2026-12-01.
- **Match**: the held connection carries the session. stdout gets only SSH bytes, flushed after
  each write. **Mismatch or revoked key**: always printed on stderr (`WARNING ... presented a key
  that is not pinned for this host`), never only with `-v`, and the candidate is discarded. **No
  shared key type**: "unverified", not a mismatch. **No key pinned at all**: `connect` exits 255
  before opening any connection and points at `ssh-known-hosts --seed`. There is no trust on
  first use.
- `-v` adds one stderr line per step. `--resolve-only` prints the winner and every attempt as
  JSON (`pcai.ssh-resolve/v1`) instead of relaying.

### What the probe proves, and what it does not

The probe reads the host key blob but does not verify the exchange signature, so a party that
replays gen9's public key would pass it. That is acceptable only because ssh then runs its own full
key exchange with `StrictHostKeyChecking yes` and `HostKeyAlias <host>` against the **same**
`known_hosts` file (the generated ProxyCommand passes `--known-hosts` with the file named in
`UserKnownHostsFile`). The probe is a path selector: it keeps ssh from being handed a wrong host
on a reused address. ssh is the authenticator. sshd logs each probe as a pre-authentication
disconnect.

`known_hosts` matching follows OpenSSH: comma lists, `*`/`?`, `!` negation, `|1|` hashed names
(HMAC-SHA1; `HashKnownHosts yes` is the fleet default), `@revoked` (rejects the key for every
name) and `@cert-authority` (ignored as a host pin). An alias is looked up verbatim: OpenSSH does
not wrap a `HostKeyAlias` in `[alias]:port` even on port 31415.

## The last-good-path hint

After a verified selection, `connect` records the winner in
`%LOCALAPPDATA%\PC-AI\ssh-resolver\path-hints.json` (Linux: `$XDG_STATE_HOME/pcai/ssh-resolver/`)
under `host|path classes`, so `<host>-ts` and `<host>` keep separate entries. Next time that
candidate starts first; it is still verified like any other. It is dropped when it fails, when
the port changes, or when its interface GUID **or** index is no longer live (a new adapter
instance). A routed USB4 hint (a ULA or a routed /30 end) counts only if this run's egress proof built that
same address on the same interface instance; otherwise the OS could carry it over LAN or VPN, even under
`--path usb4`, and the hint is dropped. A LAN or tailnet hint is not put first while a USB4
interface is live, so a replugged link wins again instead of the last fallback sticking. A tailnet hint is never put
first: it would be dialled before any lookup answered, and one tailnet win would repeat.
`--no-hint` disables it.

## ssh configuration

`pcai-tb ssh-config` renders `~/.ssh/config.d/pcai-fleet.conf` from `fleetPeers` in the peer registry.
The registry holds real fleet addressing, so it is not in the repository. `pcai-tb` reads `--registry`, then the
`PCAI_TB_REGISTRY` environment variable, then the per-OS default (`%USERPROFILE%\.machine\thunderbolt-peers.json` on
Windows, `$XDG_CONFIG_HOME/pcai/thunderbolt-peers.json` and then `~/.machine/thunderbolt-peers.json` elsewhere); a flag or variable naming a missing file is an
error. [`Config/thunderbolt-peers.example.json`](../../Config/thunderbolt-peers.example.json) shows the shape with
documentation values. See the [`pcai-tb` README](../../Native/pcai_core/pcai_tb_cli/README.md#peer-registry-location).
Per host (the local host is skipped unless `--include-self`):

```text
Host dtm-p1gen9-tb
    ProxyCommand "C:/Users/<you>/bin/pcai-tb.exe" connect dtm-p1gen9 --port %p --path usb4 --registry "C:/Users/<you>/.machine/thunderbolt-peers.json" --known-hosts "C:/Users/<you>/.ssh/known_hosts" --deadline-ms 55000
Host dtm-p1gen9-lan        (… --path lan)
Host dtm-p1gen9-ts         (… --path tailnet)
Host dtm-p1gen9            (… every path)
Host dtm-p1gen9 dtm-p1gen9-tb dtm-p1gen9-lan dtm-p1gen9-ts
    HostName dtm-p1gen9.lan.dtmventures.com      # shown by ssh; the ProxyCommand makes the connection
    HostKeyAlias dtm-p1gen9
    Port 22
    User david
    StrictHostKeyChecking yes
    UserKnownHostsFile ~/.ssh/known_hosts
    UpdateHostKeys no
    CheckHostIP no
    ConnectTimeout 60
```

`HostKeyAlias` is the peer name unless the registry gives the peer a `hostKeyAlias`, which `connect` then checks
too: [peer registry](../../Native/pcai_core/pcai_tb_cli/README.md#peer-registry-location). ssh looks an alias up
exactly as written, so a key stored as `[name]:31415` needs the alias spelled that way.

### Relays and the fleet identity

`--links <file>` (repeatable; `pcai.fabric-links/1` observations, as `pcai-tb fabric discover` writes them) adds
relays to each host's bare alias. `ssh-config` ranks routes from this host with
[`fabric routes`](fabric-routes.md) (inventory from `--inventory`, then `PCAI_FLEET_INVENTORY`, then the per-OS
default). It keeps the relay routes that are viable **and** verified on both hops, in rank order, one per relay host,
at most `--max-relays` (default 2). `--from <host>` renders the fragment as another fleet host (that host is
skipped and its relays are planned), so one machine can check what another would get. Each becomes `--via <relay>:<usb4|lan>` on the `connect` ProxyCommand
([relays](ssh-relays.md)):

```text
Host example-target
    ProxyCommand "…/pcai-tb.exe" connect example-target --port %p --via example-relay:usb4 --registry "…" --known-hosts "…" --deadline-ms 55000
```

- **Not `ProxyJump`.** `connect` reaches the relay over a direct path only, checks its pinned key, and then checks the
  target's key on the second hop. `ssh -G` still runs nothing. Relays are one hop deep (a two-hop path); `connect`
  ignores `--via` inside a relay.
- **Bare alias only.** `-tb`, `-lan` and `-ts` stay one path class each.
- **Two relays by default.** The direct race and each relay get 15 s, so two relays leave the tailnet about 10 s of the
  55 s deadline.
- **Observations are a snapshot.** A relay nobody has seen verified is left out. The fragment's header names the
  inventory, the number of observation files and the newest observation time, so regenerate after a cabling change.
  Without `--links` no relays are written.
- **Only hops `connect` dials.** A relay route with either hop other than USB4 or `lan` is skipped. `connect` dials
  a relay, and a relay dials the target, at the pairwise /30 or the registry's LAN name. A `lan10g`, `iot`, tailnet or
  jump hop was verified at an address the ProxyCommand would not use.
- **Names are mapped.** The registry and the inventory may spell a host differently. A registry alias or an inventory
  alias is enough to match them, for the origin, the relays and the targets.
- **Location comes from the environment.** The fragment carries no `--location`. On an alias with relays, `connect`
  reads `PCAI_FLEET_LOCATION` (`home` or `away`; unset means home). Set it to `away` on a host that has left home, so
  the tailnet is tried before the relays. A mistyped value fails only the aliases with relays. Gateway-MAC detection is
  not wired in yet.
- **`--from` is a dry run.** It is refused with `--apply` unless it names this computer, so another host's fragment is
  never installed here.

`--identity-file <key>` adds `IdentityFile`, `IdentitiesOnly yes` and `IdentityAgent none` to every shared block.
Windows ssh-agent answers "agent refused operation" to an ssh started inside an sshd (network-logon) session, as on a
host driven over ssh by an agent or a script. The relay ssh that `connect` starts inherits that session. With the key
on disk every hop authenticates. Without the option none of the three lines is written, and the agent and any
hand-written `IdentityFile` apply as before. The key path stays in local config; `%` tokens are refused.

Every generated alias passes the absolute path of the registry that `ssh-config` loaded.
Regenerate the fragment after moving that registry. The generator supports spaces and literal
percent signs in the path and refuses filenames with shell-expansion or control characters.
Before installing a fragment, use `ssh -G -F <fragment> dtm-p1gen9-lan` to inspect its
`proxycommand` line. To exercise the command locally, generate a fixture with a copied registry and
an empty `--known-hosts` file. SSH should report the missing host key. Rename the copied registry
and repeat the command. SSH should report that exact path as missing.

**The `Include` must be at the top level, before any `Host *` or `Match` line.** ssh uses the
first value it reads for each option, and an `Include` inside a `Host` block applies only to that
block (the dtm-work failure of 2026-12-01). `--install-include` enforces this: it inserts
`Include ~/.ssh/config.d/pcai-fleet.conf` above the first `Host`/`Match` line, moves a copy found
inside a block out of it, and keeps a hash-named backup. Other files on the same `Include` line
stay where they were; only the fleet operand moves. It uses a `~/` path because Git for
Windows' ssh reads a `C:/...` Include relative to `~/.ssh` and skips it silently (found in the
smoke test below). It also reports existing `Host` blocks for the same names: they only add
options the fragment leaves unset (such as `IdentityFile`), and the owner should retire their
`HostName`/`HostKeyAlias` lines. `ConnectTimeout` bounds the proxy plus the server banner, so it
must exceed the selection deadline; the old aliases' `ConnectTimeout 8` would fail every session
to a loaded gen9 (its banner took 39 s on 2026-12-01). Win32-OpenSSH refuses a config file other
accounts can write; one under `~/.ssh` inherits the right ACL.

## Seeding host keys under host names

`pcai-tb ssh-known-hosts --seed` copies keys that are **already trusted** under an alias or an
address (`dtm-p1gen9-usb4-pinned`, `198.51.100.1`, `[198.51.100.2]:31415`, registry `lanAddresses`,
`~/.machine/fleet-paths.json` tailnet and LAN entries) to the canonical name. It never contacts a
host. Network names (addresses, LAN and tailnet names) are read only for the host's configured
port: bare for port 22, `[name]:port` otherwise, so a key trusted for port 22 never becomes the
pin of a service on 31415. `HostKeyAlias` names are read bare, as OpenSSH stores them. It refuses and reports, instead of choosing, when one host's names carry two keys of a type,
when one key is trusted for two hosts (including a key already pinned under another host's
canonical name, as when a stale address now belongs to that host), or when the host name already
pins a different key. On
dtm-carbon-two it found Gen9's ed25519, ECDSA and RSA keys and MS01's ed25519 key. It also
reported conflicting ed25519 keys under addresses belonging to Super NUC and DTM-WORK.
The fleet registry (your local `thunderbolt-peers.json`) assigns the wired reservation
`192.0.2.9` to Gen7 and the verified LAN address `192.0.2.10` to Super NUC.
These entries describe ownership and do not establish current reachability. The
[seeding contract](../../Native/pcai_core/pcai_tb_cli/tests/ssh_resolver_cli.rs)
checks the canonical owner for both addresses with synthetic pins.

## Adapter instance changes (link health)

On a Windows machine with multiple USB4 links, preview a repair using
`pcai-tb register --compact --repair-adapter <current-GUID>`. Repeat the selector
to repair several ports together. Review the actions before adding `--apply`.
The [registration planner](../../Native/pcai_core/pcai_tb_cli/src/configure.rs)
keeps each link's scoped IPv6 link-local addresses (LLAs). Windows rejects a
second copy of a host's unique local address (ULA) on another interface.
`WindowsUlaOwner` identifies the port that keeps those addresses. Only that
port may receive peer ULA routes. A second link uses scoped LLAs or its own
explicitly requested IPv4 pair. Verify the expected SSH host key separately.

With no ULAs installed, the eligible Up adapter with the lowest interface index
goes first. Include that adapter when repairing a fresh host. Existing ULAs
stay on their port even if another index is lower. Split ownership, incomplete
ownership outside the selection and conflicting discovery bindings block changes.
With several Up adapters, even full registration limits discovery to probes
whose IPv6 scope matches the current port. A routed ULA reply cannot identify
which of several cables reaches the peer. When a secondary inherits a missing
route, LinkHealth includes the active owner in the repair. The native planner
still needs a verified peer on that port to install a route. A missing LLA
alone on a secondary does not bring the owner into scope.
If an adapter disappears with the last ULAs, an existing repair also selects
the lowest-index Up port, even when its GUID is unchanged. A sole Up port
with partial ULAs takes priority. A disconnected or split holder blocks a
new election. The ledger credits routes only after observing complete ULAs.
When the sole complete owner is disconnected, scoped repairs can still restore
LLAs on another port. Full registration waits for the owner to return. An owed
ULA route remains pending until it appears on the active owner. The
[ledger tests](../../Tests/Unit/PcaiUsb4Reregister.Tests.ps1) cover these
readback requirements.

Windows creates a new adapter instance (GUID, MAC, ifIndex) on every cable-path change, and the
new instance has none of this host's deterministic addresses, MTU, metric or `/128` peer routes.
[Link health](../usb4/link-health.md) now keeps an instance ledger (`usb4-instances.json` in its
status root) and on each run
([`Invoke-PcaiReregisterCheck`](../../Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1)):

1. classifies each USB4 adapter as Same, New, IndexChanged or PendingRepair against the ledger
   and checks the port's LLAs, the owner's ULAs (`pcai-tb identity`) and the
   registry peers' `/128` routes the replaced instance carried. A new instance stays
   `pendingRepair` in the ledger, with its carried routes, until the link and active owner
   meet those requirements. An adapter that was
   down when first seen, whose repair was refused or failed, or whose `register` found no peer, is
   planned again on a later run. A run whose steps exit 0 but leave a carried route missing
   reports `ReregistrationIncomplete` (warn). A down adapter keeps its recorded peer routes in the
   ledger even after a repair elsewhere withdrew them, so when the cable returns to it while the
   other adapter is down, it is repaired like a new instance;
2. retains the replaced instance's `/128` routes as repair obligations. The registry maps them to
   peers' primary ULAs. If a peer omits `shortUla`, `pcai-tb identity --computer <peer>` resolves
   its primary ULA from the same registry. A failed lookup or a shared prefix leaves the ledger
   available for retry. One `pcai-tb register --apply` pass uses its own verified discovery
   across all links. A repair probe uses an IPv6 link-local destination whose socket scope is the
   same interface index in that registration snapshot. Without such a verified peer binding, the
   repair can restore local addresses and retries any remaining peer routes on the next poll.
   Repeat `--repair-adapter <GUID>` for each pending adapter. The native command
   permits changes on those connected adapters only and fails the batch if a GUID is stale or ambiguous.
   Deploy the script and binary from the same release so the installed command supports this option.
   Omit `--apply` to check that the report still shows all connected adapters and every planned
   action targets a selected GUID's interface index.
3. plans withdrawal of an old down-link route only after the native registration report shows a
   unique verified peer binding and route readback finds the replacement on that Up adapter.
   Immediately before removing the exact on-link route, the script verifies both interface GUIDs,
   states and route rows. If these checks fail, the journal records the reason.
4. in Observe mode prints the registration command for an elevated review. Apply mode (the
   `\PC-AI\LinkHealthSystem` SYSTEM task) runs them only under the existing gates (admin-owned
   auto-apply policy, elevation, a protected status root) plus an admin-owned `pcai-tb`
   (`%ProgramData%\pcai-usb4\bin\pcai-tb.exe` or `pcaiTbPath`) and an admin-owned registry
   (`%ProgramData%\pcai-usb4\thunderbolt-peers.json` or `registryPath`), which is passed to
   `pcai-tb` with `--registry` so it never falls back to a user checkout, and journals each step
   to `<status root>/reregister/<sha16 of the GUID>.journal`. A privileged run (Apply mode or any
   elevated process) checks the binary's custody before invoking it at all, `identity`
   included, and skips the check rather than run a `pcai-tb` that is not admin-owned.

The first run only records a baseline. This re-applies the local host's own registration; it does
not regenerate or apply a multi-host route plan, which still refuses on InstanceChanged. Peer
identity is never a MAC: register binds peers by discovery and refuses a hint that disagrees, and
ssh paths are verified by host key.

`Register-ThunderboltPeer -RegisterHotplugTask` used to register a logon-only
`PC-AI-ThunderboltPeerAgent` task (documented as NetworkProfile 10000, never wired) with errors
suppressed. It now runs `Install-PcaiLinkHealthTrigger.ps1 -System -Component LinkHealth`, whose
task fires on boot, Kernel-PnP 400/410/1010, NetworkProfile 10000/10001 and resume.
`Install-Usb4PeerNetwork.ps1` still retires an existing old task with preimages.

## Smoke test, dtm-carbon-two → dtm-p1gen9 (2026-12-01)

Temporary config and known_hosts only (`ssh -F`); nothing on either host was changed. gen9 was
under heavy load (an unbounded tooling inventory held about 30 GiB; its banner took 39 s early in
the session), so session times are mostly gen9's sshd.

| Path class | Winner | TCP connect | Key probe | Selection total |
| --- | --- | ---: | ---: | ---: |
| usb4 | `[fe80::5e:53:2%6]:22` | 9–14 ms | 147–582 ms | 176–603 ms |
| lan | `[2001:db8::5e:53:1]:22` | 3–152 ms | 197–462 ms | 248–621 ms |
| tailnet | `198.51.100.1:22` | 8–40 ms | 159–765 ms | 199–786 ms |
| all | USB4 short link-local | 2–11 ms | 138–664 ms | 178–679 ms |

`ssh -F <temp> <alias> hostname` returned `dtm-p1gen9` for `dtm-p1gen9`, `-tb`, `-lan` and `-ts`
with both Win32-OpenSSH 9.5 and Git for Windows' OpenSSH 10.6, in 1.5–17 s; the existing
hand-written aliases took 5.4–15 s in the same minutes. With a deliberately wrong pin, all five
USB4 candidates (short and hash link-local, the EUI-64 neighbour lead, both ULAs) were rejected
with a warning each and `connect` exited 255 after 2.1 s.

## Owner decisions this does not make

sentinel-spark #2962 lists these as open, and they stay open:

- **D4**: DNS, DHCP and RA replicas on a Spark.
- **D5**: vigil1 changes are operator-applied.
- **D7**: a `site` dimension in the registry.
- **D8**: a lab-router reservation.
- **D12**: QSFP rails (R1+R2 now, ULA rails later or never).
- **D13**: an SSH CA (PIV ECCP384 or ed25519-sk, a backup CA key, certificate validity). Host
  certificates would replace the per-key pins `connect` checks, but keep the name binding.

## Limits

- carbon-two, ms01 and the NAS have no `.lan` record, so their LAN class finds nothing until the
  UDM publishes one; USB4 and tailnet still work.
- Apply-mode re-registration is Windows-only, like the rest of link-health apply.
- The ledger and hint are per account: the user task and the SYSTEM task keep separate ledgers.
- Windows OpenSSH has no ControlMaster, so each ssh pays one selection (typically under 0.7 s
  here, two sshd pre-auth connections).
