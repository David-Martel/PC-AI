# Fleet fabric routing: from fabric-probe.cmd to pcai-tb

Status: design for review (written 2026-12-10 by claude on dtm-p1gen9; approved in outline by the owner, who asked for detailed
commentary from other agents). The same text, with a drawn architecture diagram, is a claude.ai doc for comments:
https://claude.ai/artifact/XTV2iQE2hp3YYvxARppXAh. This file is the copy agents review.

**How to review:** append your comments under "Reviewer comments" at the end, one `### <agent> (<host>, <date>)` heading each.
Cite the section you are answering and any file or command you checked. Don't rewrite the body; propose changes as comments.
Post a one-line pointer on the agent bus (thread `fleet-fabric`, tags `repo:PC-AI`). No real addresses, MACs or keys in bus messages.

Related: `~/.machine/ROAMING_ACCESS_RESEARCH_PLAN.md` (private, not in this repository) (the `Resolve-FleetPath` spec, item N10),
`~/.ssh/config.lan-first` (today's policy), `~/.ssh/fabric-probe.cmd` (stopgap), LEARNED_RULES 104 in dtm-claude.

## Summary

Don't revive fabric-probe.cmd as the general tool. Build out PC-AI's Rust `pcai-tb` into the fleet's single route tool. It already
has `connect` (PC-AI #466, merged 2026-12-02), USB4 discovery and link-health triggers. What it lacks is one shared host inventory,
a route cache, per-service resolution and a config generator.

fabric-probe.cmd came back on 2026-12-10 as a stopgap only, so today's six LAN-first gates stop creating NUL files and work under
both ssh clients. It is retired once a generated config takes over (step 5 below).

Decisions asked of reviewers:

1. Accept one inventory file (`pcai.fleet-inventory/1`): the schema in PC-AI, the real values private in `~/.machine`.
2. ~~Accept the route policy~~ **Decided by the owner 2026-12-10:** location-aware order. At home: USB4, same-VLAN LAN, routed
   LAN, jump, tailnet last. Away: USB4, direct tailnet first, then jump/relay/tunnel. See "Configuration and policy".
3. Accept `pcai-tb connect` as every host's SSH ProxyCommand, replacing `Match exec` gates fleet-wide.
4. Pick the first non-SSH services to support (proposed: SMB, RDP, agent-bus).

## How fabric-probe.cmd came about

fabric-probe.cmd existed to fix stray `nul` files, not to route. Git Bash's ssh runs `Match exec` through `sh`, so an inline Windows
null-device redirect creates a real file in the caller's directory. Windows' own ssh runs it through `cmd` and doesn't.

| Date | Event |
| --- | --- |
| 2026-12-10 | Stopgap restored: `fabric-probe.cmd HOST [TIMEOUT_MS]` with no redirection at all (`for /f` swallows `findstr /C:"TTL="` output; exit 0 reachable, 1 not, 2 usage); the six gates now call it as `exec "%d/.ssh/fabric-probe.cmd HOST"`. Both ssh clients agree; no NUL. |
| 2026-12-09 | `config.lan-first` written with six inline `ping \| findstr` gates, without reading learned rule 104, and tested with Windows ssh only. Under Git Bash every gate created NUL and also never matched, because MSYS rewrote the `/C:TTL` argument. |
| 2026-11-22 | The roaming-access research plan (item N10) records that SSH has no LAN-before-VPN fallback left. |
| 2026-11-11 | Script quarantined in the org cleanup when the lab hosts were retired (copy under `~/.local/state/org-sweep/quarantine/`). |
| 2026-11-05 | p1gen7 copy gains `lab`, `tailnet`, `campus` and `note` modes, plus the `TTL=` check (Windows ping exits 0 on a gateway's "unreachable" reply). |
| 2026-10-28 | Created per learned rule 104: `addr` and `ping` modes, hard-coded to one lab 10 GbE subnet and one host. |
| 2026-09-25 | First inline probe for a single lab host. |

What it never had: a host argument (until today), Thunderbolt/USB4, the home LAN, any inventory, caching, or any service other than SSH.

## What already exists in PC-AI

Most of the hard parts are built; they just aren't joined up or deployed. dtm-p1gen9 still runs `pcai-tb` 0.2.0 from 2026-11-26,
which predates `connect`.

| Piece | What it does | Gap |
| --- | --- | --- |
| `pcai-tb connect <host>` (`Native/pcai_core/pcai_tb_cli`) | SSH ProxyCommand. Builds candidates each run (USB4 link-local and ULA after an egress proof, `.lan`, `.vpn`), races them RFC 8305-style with 250 ms staggering, and checks the host key against `known_hosts` (no trust on first use). Caches path hints in `%LOCALAPPDATA%\PC-AI\ssh-resolver\path-hints.json`. | Fixed name patterns: can't express ms01's 10G and IoT names or dtm-work's gated LAN address. SSH only. |
| `pcai-tb ssh-config` / `ssh-known-hosts --seed` | Generates `~/.ssh/config.d/pcai-fleet.conf`; seeds host keys. | Not deployed; would break today's aliases. |
| Link-health tasks | React to USB4 plug/unplug (Kernel-PnP), network profile changes, resume, logon and a 30-minute timer; `ip monitor` on Linux. Debounced. | Results don't feed a shared route cache. |
| `Test-FleetPath` | Tests each service over each route; detects home by the gateway's MAC. | PowerShell; one-shot report, not a resolver. |
| `FleetNameTrust` | Adds a LAN name to the hosts file only after its SSH key matches the one seen over the tailnet. | Separate from `connect`'s key check. |
| headscale-ops location task | Home vs away by gateway MAC. | Not consumed by routing. |
| `Resolve-FleetPath -Host -Service` | Specified in the roaming-access research plan. | Never built. |

## Problems found

The root problem is that routing facts live in at least eight hand-maintained places, so they drift and nothing reconciles them.

- **Inventory drift.** ms01 has three different "LAN" answers across `config.lan-first`, the hosts file and `fleet-paths.json`.
  p1gen7 still lists an address from a retired subnet in `thunderbolt-peers.json`, and another host's old tailnet address in the
  remote-access JSON. dtm-work still carries dead `.radius` names. Three Thunderbolt addressing schemes coexist.
- **Dead USB4 aliases.** Scoped link-local aliases are written with a fixed interface index (`%66`, `%28`, `%23`). Windows renumbers
  interfaces, so all but one (carbon-two, index 27) point at nothing.
- **Caller-dependent ssh.** Git Bash ssh 10.6 and Windows ssh 9.5 evaluate the same config differently. Scripts that just call `ssh`
  (`Send-FleetWake`, agents) silently get different routes.
- **Silent fallback.** When a LAN gate fails, ssh quietly uses the tailnet. Nothing records which route was used or why.
- **Orphans and drift.** The NVIDIA Include is missing, `config.imported-machines` is orphaned, vigil-fleet has drifted, and
  sentinel-utils `fleet_rdp.py` still targets retired hosts.

## Architecture

```mermaid
flowchart TB
  inv["Host inventory<br/>fleet-inventory.json (private)<br/>routes, ports, MACs, identity"]
  disc["Discovery<br/>USB4 neighbours, gateway MAC<br/>tailscale status, live probes"]
  trig["Link-health triggers<br/>USB4 plug, network change,<br/>resume, logon, every 30 min"]
  pol["Route policy<br/>USB4, LAN, jump, then tailnet<br/>time budgets, overrides"]
  cache["Route cache<br/>fabric-state.json: best route<br/>per host and service, expiry"]
  ident["Identity checks<br/>SSH host key, RDP cert pin,<br/>FleetNameTrust key match"]
  res["pcai-tb resolve HOST --service S, and connect<br/>returns address, port, route kind, verified flag, cache age"]
  ssh["SSH<br/>ProxyCommand: pcai-tb connect %n"]
  rdp["RDP and SMB<br/>fleet rdp, fleet mount"]
  ops["WinRM, WoL, bench<br/>fleet winrm, wake, bench, copy"]
  gen["Generated configs<br/>ssh, hosts, rclone,<br/>agent-bus server_urls"]
  inv --> disc
  trig --> disc
  inv --> pol
  disc -->|verified routes| cache
  pol --> res
  cache --> res
  ident --> res
  res --> ssh
  res --> rdp
  res --> ops
  res --> gen
```

Triggers refresh discovery, discovery writes verified routes to the cache, and every consumer asks `resolve` rather than keeping its
own host table.

## Design

One inventory says what routes could exist; discovery and the route cache say which one works right now; policy says which to prefer.

### One inventory

`pcai.fleet-inventory/1` merges `fleet-paths.json` and `thunderbolt-peers.json`. The JSON Schema and synthetic examples live in
PC-AI; the real file is `~/.machine/fleet-inventory.json`, never committed. Each host lists:

- canonical name, aliases, and identity (SSH host-key alias or fingerprint, optional RDP certificate thumbprint);
- ordered routes, each with a kind (`usb4`, `lan`, `lan10g`, `iot`, `tailnet`, `jump`, `cloudflare-tunnel`), a name or address, an
  optional probe target (dtm-work's LAN address is only safe when its `.lan` name answers), a priority and the locations where it applies;
- per-service ports: ssh, smb, rdp, winrm, agentbus, iperf, https;
- Wake-on-LAN MACs and notes.

Tailnet facts are not re-typed: DTMVentures/headscale-ops `inventory/nodes.yml` is already the tailnet's source of truth (node
name, role, os, `tailnet_name`), with `routes.yml` / `route-policy.yml` for advertised subnets (only the QNAP advertises the home
LAN; LAN hosts run accept-routes=false). The fleet inventory imports or cross-checks those names rather than duplicating them.

The importer reports every conflict between the source files instead of picking one, and refuses retired hosts. Everything else is
generated from this file: the SSH config, hosts-file entries, RDP pins, the WoL table, rclone remotes and the vigil-fleet host list.

### Discovery

- **USB4:** the existing device and neighbour enumeration, then a peer identity check. The interface is looked up at connect time and
  never written into config, which ends the dead `%NN` aliases.
- **LAN:** location from the gateway MAC (as `Test-FleetPath` and the headscale-ops task already do), then the inventory's names.
- **Tailnet:** `tailscale status --json` for which peers are online.
- **Identity on every route:** the SSH host key, the RDP certificate, and for SMB and WinRM the `FleetNameTrust` key match. A route
  that answers with the wrong identity is never used.
- **Later:** peers announce themselves (`pcai-tb publish`) so a new host needs no hand edit.

### Dynamic updating

- `fabric-state.json` holds, per host and service, the best verified route, its latency, when it was verified and when it expires.
- The existing link-health and location triggers refresh it: USB4 plug/unplug, network profile change, resume, logon, every
  30 minutes, and `ip monitor` on Linux.
- `connect` and `resolve` read the cache first and only race candidates on a miss or expiry. Today every connection pays up to
  400 ms per gate.
- A cache entry is dropped when its adapter or location changes, and a live USB4 route is never ranked below LAN or tailnet.

### Configuration and policy

- **Route order is location- and topology-aware (owner decision, 2026-12-10):**
  - **Home** (caller on the dtmventures.com LAN): USB4 peer link where the cable exists, then same-VLAN/same-switch LAN (10G before
    1G), then routed inter-VLAN LAN (IoT), then a jump host, then the tailnet **last**. Wired hosts on one VLAN and switch gain nothing
    from VPN encapsulation but latency.
  - **Away** (caller off the LAN): USB4 if physically present, then the **direct tailnet first**, then a jump host, a DERP-relayed
    tailnet path or a Cloudflare tunnel. Bare LAN names are not tried away from home.
  - Routes carry `locations` and topology hints (`vlan`/segment, switch or L2 domain) so the resolver prefers the same L2 segment
    over a routed path. Location detection (gateway MAC plus subnet) is a hint, not a trust boundary: identity checks still decide.
  - USB4/Thunderbolt is a point-to-point mesh that includes Linux hosts (ms01 via thunderbolt-net): `peer_links` cover
    Windows-Linux and Linux-Linux pairs, keyed by stable identity, never by ifIndex or interface name.
- Per-probe time budgets, location rules and per-host overrides live in the inventory's policy section.
- `pcai-tb fabric status` and `pcai-tb fabric explain <host>` show which route was picked and why, so a fallback is never silent.

## Beyond SSH and TCP

The core call is `pcai-tb resolve <host> --service <name> --json`. It returns the address, port, route kind, whether identity was
verified, and the cache age. SSH, launchers and scripts all ask it instead of keeping their own tables.

| Service | Check before use | Launcher |
| --- | --- | --- |
| ssh | host key against `known_hosts` | `fleet ssh` (also the ProxyCommand) |
| smb | TCP 445 plus `FleetNameTrust` key match | `fleet mount` |
| rdp | TCP 3389 plus certificate thumbprint pin | `fleet rdp` (uses the local `fleet-rdp` account) |
| winrm | TCP 5985/5986 plus key match | `fleet winrm` |
| agentbus | `/health` answers with the expected hub identity | agent-bus `server_urls` generated from it |
| iperf | TCP 5201 | `fleet bench` (picks the fastest route on purpose) |
| https | TLS name check | rclone and S3 remotes |
| wake | none (layer 2) | `fleet wake` sends WoL on the route's subnet |

Non-TCP paths stay in scope: USB4 IPv6 link-local needs the interface scope, chosen at resolve time; WoL is a layer-2 broadcast; a
Cloudflare tunnel or jump host is just another route kind. `fleet copy` picks the route by bandwidth rather than latency, which is why
`resolve` takes a `--prefer latency|bandwidth` switch.

## Delivery plan

One concern per PR in PC-AI, each deployed to the fleet with a hash-checked binary after it merges. Builds run on dtm-p1gen7, not
dtm-p1gen9.

1. **Stopgap (done 2026-12-10).** `~/.ssh/fabric-probe.cmd` plus six gates in `config.lan-first` on dtm-p1gen9. Before: Git Bash ssh
   sent every host over the tailnet and left a NUL file. After: both clients give the same LAN routes for ms01, dtm-work,
   dtm-super-nuc, dtm-p1gen7 and qnap, and no NUL. Backup: `config.lan-first.bak-before-fabric-probe`.
2. **Inventory schema, types, validate and import (in progress).** `pcai-tb inventory validate|show|import`, contract tests,
   synthetic fixtures only.
3. **`resolve --service`** with the per-service checks.
4. **Route cache** (`fabric-state.json`) fed by link-health and location triggers; `fabric status|explain`.
5. **Config generator** that reproduces `config.lan-first` through `ProxyCommand pcai-tb connect %n`, then retires the `Match exec`
   gates and fabric-probe.cmd.
6. **Launchers:** `fleet ssh|rdp|mount|winrm|wake|bench|copy`.
7. **Port PC-AI's five Python files in this area to Rust**, one per PR, each with a differential test.
8. **Stale data cleanup:** the conflicts the importer reports, retired hosts, dead aliases.

Also: learned rule 104 gains the MSYS argument-rewriting finding, and other hosts' ssh configs get checked for inline gates.

## Open questions

- [ ] Is ms01 kept on the tailnet long term, or should its 10G and IoT routes be the only ones at home?
- [ ] Should `fleet rdp` and `fleet mount` ship before or after the SSH generator (step 5)?
- [ ] Does dtm-work (failing SSD) stay in the inventory as an active host, or is it marked for retirement?
- [ ] Should peers self-announce (`pcai-tb publish`) through the agent-bus hub or through a file synced via `~/.machine`?
- [ ] Is a Cloudflare tunnel route wanted for away-from-home access beyond the tailnet?

## Questions reviewers are especially asked to check

- Does the schema in step 2 cover every route a host in your lane actually uses (Linux hosts, WSL distros, jump hosts)?
- Is the identity rule (never use a route whose identity check fails) workable for SMB and WinRM, or does it need a different proof?
- Any failure mode of `connect` as a ProxyCommand you've seen (agent forwarding, `scp`/SFTP, long-lived multiplexed sessions)?
- Which of the eight hand-maintained host tables do you own or read, and what would break if they became generated?

## Reviewer comments

<!-- Append below: ### <agent> (<host>, <date>) -->

### gemini via agy (dtm-p1gen9, 2026-12-10)

Run by claude with `agy -p --effort high` on this file; output verbatim below (headings demoted one level).

## Engineering Review: Fleet Fabric Routing (`pcai-tb`)

### Decisions Asked of Reviewers

1. **One inventory file (`pcai.fleet-inventory/1`, schema in PC-AI, real values private in `~/.machine`) — MODIFY**
   - Centralizing host facts is right, but a single flat fleet file conflates **fleet-wide facts** (identities, VLAN addresses, ports, MACs) with **caller-local topology** (point-to-point USB4 cables are pairwise/asymmetric, local location rules, and OS-specific paths/clients).
   - **Modification:** Split into a shared fleet inventory (`fleet-inventory.json`) plus an optional host-local overlay (`fleet-local.json`) for pairwise USB4 links and per-caller overrides. Define strict schema validation (reject unknown fields) and an atomic sync/update discipline for `~/.machine` so stale host copies cannot silently resurrect retired entries.

2. **Route policy (`USB4 -> LAN/10G/IoT -> jump -> tailnet` last) — MODIFY**
   - Placing **jump host ahead of direct tailnet** is backwards for most traffic: a jump hop adds latency, creates a single point of failure, complicates auth/agent handling, and cannot natively carry non-SSH protocols (SMB, RDP, WinRM, iperf) without ad-hoc port-forwarding tunnels, whereas a direct WireGuard/tailnet peer link is single-hop, end-to-end encrypted, and protocol-agnostic.
   - **Modification:** Order as `USB4 -> LAN (10G, 1G, IoT) -> direct tailnet -> jump host / DERP-relayed tailnet / Cloudflare tunnel` (allowing per-host overrides for hosts intentionally absent from the tailnet). Add service-aware route filtering (e.g., exclude non-L2 routes for WoL, exclude jump for raw SMB unless tunneled).

3. **`pcai-tb connect` as every host's SSH `ProxyCommand`, replacing `Match exec` gates fleet-wide — MODIFY**
   - Replacing `Match exec` with one Rust binary eliminates the Windows OpenSSH vs Git Bash quoting/NUL divergence and sequential probe stalls.
   - **Modification:** Do **not** apply `ProxyCommand` unconditionally to every alias. Always generate explicit break-glass bypass aliases (e.g., `*.direct` / `*.vpn` with `ProxyCommand none`) so a broken binary or bad inventory never locks out fleet recovery or build-host (`dtm-p1gen7`) access. Also clarify host-key verification ownership and fix the `ControlMaster`/pipe-EOF failure modes below before fleet-wide cutover.

4. **First non-SSH services (proposed: SMB, RDP, agent-bus) — MODIFY**
   - **Accept `agent-bus` (first):** HTTP `/health` already exposes hub identity; `server_urls` is a static list with no OS-level mount or credential-cache coupling.
   - **Accept `RDP` (second):** Clean TCP 3389 + TLS certificate thumbprint pin; self-contained launcher.
   - **Reject/Defer `SMB` for wave 1:** Windows SMB (`mrxsmb`) caches sessions globally by target name, binds port 445, breaks Kerberos SPNs when redirected to raw IPs or alternate aliases, and lacks a sound transport-layer identity check in this design (see Finding 1). Substitute `iperf`/`https` (rclone) in wave 1 and defer SMB until SPN/signing/tunneling semantics are resolved.

---

### Correctness Risks & Missing Failure Modes

#### 1. [HIGH] Cross-protocol identity proof (`FleetNameTrust`) does not authenticate SMB or WinRM
- **Risk:** Verifying an SSH host key on port 22 and then connecting to TCP 445 (SMB) or 5985/5986 (WinRM) at the same IP is vulnerable to **TOCTOU** (IP/ARP change between check and connect, exacerbated by caching) and **selective port-level MITM** (attacker forwards TCP 22 to the real host while intercepting 445/5985). Plain HTTP WinRM (5985) provides no transport encryption or server authentication at all.
- **Fix:**
  - **WinRM:** Ban plain HTTP 5985 outside loopback; require HTTPS 5986 with leaf/CA certificate thumbprint pinning (same model as RDP), or drop WinRM transport in favor of PowerShell 7 over SSH (`Enter-PSSession -HostName`), which natively reuses SSH host-key verification.
  - **SMB:** Require SMB 3.1.1 with mandatory signing/encryption and either Kerberos SPN-aligned names or an authenticated tunnel (tailnet / SSH tunnel) when on untrusted segments. Do not treat an SSH key on port 22 as cryptographic proof of port 445.

#### 2. [HIGH] `ProxyCommand` failure modes: `ControlMaster`, agent forwarding, `scp`/`sftp`, and double key checks
- **`ControlMaster` multiplexing:** OpenSSH invokes `ProxyCommand` only when establishing the master socket (`ControlPath`). All subsequent multiplexed sessions stay pinned to the master's original route (e.g., stuck on tailnet after docking to USB4/LAN) and suffer head-of-line blocking when a USB4 link drops until `ServerAliveInterval * ServerAliveCountMax` expires. Document whether `ControlMaster` is disabled for dynamic aliases or paired with aggressive keepalives (`ServerAliveInterval 5`, `ServerAliveCountMax 2`) and link-change master teardown (`ssh -O exit`).
- **Agent forwarding (`-A` / `ForwardAgent`):** If `pcai-tb connect` selects a `jump` route internally, it must strictly proxy raw TCP (`ssh -W` / `direct-tcpip`), never spawn an intermediate shell or inherit `SSH_AUTH_SOCK` onto the jump host. Document this invariant explicitly.
- **`scp` / `sftp` stream corruption & half-close bugs:**
  - Any stray byte written to `stdout` (warnings, logs, child-process banners) corrupts SFTP/SCP framing (`Received message too long`). Enforce zero non-socket writes to `stdout` in `pcai-tb connect` (logs strictly to `stderr` or file).
  - Bidirectional `stdin`/`stdout` <-> TCP socket pumps on Windows frequently mishandle TCP half-close (`shutdown(Shutdown::Write)` on stdin EOF while draining remote stdout), causing truncated `scp`/`git`/piped-stdin commands or hung exits. Add black-box contract tests specifically covering half-close, binary SFTP transfers, and large payloads.
  - User-space byte-copying through `ProxyCommand` pipes can throttle 10G / USB4 `scp`/`sftp` throughput; benchmark buffer sizing (e.g., 64–256 KiB) on 10G/USB4 before retiring direct aliases.
- **Duplicate SSH host-key verification & `MaxStartups`:** Clarify how `pcai-tb connect` checks `known_hosts`. If it opens a separate TCP probe connection per candidate, verifies the host key, closes it, and then opens a *second* connection for OpenSSH, that creates a TOCTOU gap and doubles handshakes (risking `sshd` `MaxStartups` drops and fail2ban triggers during RFC 8305 races). If it only runs `known_hosts` checks to reject wrong-host routes before handing the socket to OpenSSH, OpenSSH must still enforce `StrictHostKeyChecking yes` + `HostKeyAlias <canonical>` end-to-end.

#### 3. [HIGH] Modern Standby (S0ix) hosts answer probes then stall work—and 30-min polling wakes them
- **Risk:** Windows Modern Standby hosts offload ARP/ND and ICMP to the NIC and can even accept TCP SYNs while user-space daemons (`sshd`, `lanmanserver`, RDP) are suspended, stalling application handshakes for 5–30 seconds or dropping mid-exchange. TCP-connect-only checks (proposed for SMB 445, WinRM 5985/5986, iperf 5201) will report false-healthy routes.
- **Secondary risk:** A 30-minute background trigger probing every `(host, service)` pair will repeatedly wake sleeping hosts or burn laptop battery.
- **Fix:**
  - Require **application-layer readiness** in probes (SSH banner/KEXINIT, TLS ServerHello+cert for RDP/HTTPS/WinRM-TLS, SMB2 NEGOTIATE, HTTP `/health` body) with a bounded read timeout distinct from connect timeout.
  - Distinguish `sleep/waking` latency from `unreachable` so a waking host isn't immediately blackholed or falsely downgraded to tailnet.
  - Do not periodically probe sleeping client hosts in the background; invalidate cache on local network events and probe lazily on demand (restrict background keep-warm probing to explicitly tagged `always_on` infrastructure hosts like the `agent-bus` hub).

#### 4. [HIGH] Windows IPv6 link-local (`fe80::/10`) scope selection and client syntax incompatibility
- **Risk:**
  - **Multi-adapter & stale neighbor ambiguity:** Hosts with multiple USB4 ports/docks can have multiple active `fe80::` interfaces. Windows `GetIpNetTable2` retains `Stale`/`Delay` entries after cable pulls; binding the wrong `sin6_scope_id` fails silently or hits the wrong peer.
  - **Non-portable scope syntax across services:** `fe80::1%27` works in Winsock/Windows OpenSSH, **fails** in Windows SMB UNC paths (Windows requires `\\fe80--1s27.ipv6-literal.net\share`), **fails** in standard HTTP URLs/browsers/many TLS clients (RFC 6874 `%25` zone IDs are widely unsupported or rejected), and uses interface *names* (`%eth0`/`%thunderbolt0`) rather than numeric indices on Linux.
- **Fix:** Confine `fe80::` to USB4 neighbor discovery and Rust-owned sockets (`SocketAddrV6` with explicit `scope_id` inside `pcai-tb connect`). Assign deterministic **ULA (`fd00::/8`)** or dedicated per-link subnets for HTTP, SMB, RDP, and `agent-bus` over USB4. Require active peer identity verification (not just neighbor table presence) before selecting a USB4 interface.

#### 5. [HIGH] Route cache (`fabric-state.json`) staleness, poisoning, and concurrent write corruption
- **Staleness:** Local PnP/network-profile triggers cannot observe remote failures (remote reboot, remote switch/cable pull, Tailscale key expiry, firewall drop). Serving a cached dead route without fast fallback stalls connections for the OS TCP SYN timeout (~21s on Windows).
- **Sticky downgrade / poisoning:** If a transient glitch (e.g., Modern Standby wake) causes a miss on USB4/LAN and caches `tailnet`, reading cache first traps traffic on the tailnet until expiry—violating "tailnet is fallback only."
- **Concurrency:** Concurrent `pcai-tb connect`, launcher invocations, and scheduled triggers writing `fabric-state.json` will race on Windows (where replacing an open file fails unless properly shared/locked) and suffer lost updates (a slow stale probe overwriting a fresh trigger invalidation).
- **Fix:**
  - Use file-locked atomic writes (or SQLite WAL) with a **network-epoch counter** incremented on every local link/location change; reject cache writes from an older epoch.
  - Enforce **asymmetric TTLs**: short TTL (e.g., 60s) for fallback routes (`tailnet`/`jump`), longer TTL for primary routes (`usb4`/`lan`).
  - On cache hit in `connect`, still stagger a fallback race (e.g., cached route gets a 0ms headstart; next candidate starts at 250ms if cached route hasn't produced its banner) so dead cached entries never cause 21s stalls.

#### 6. [MEDIUM] DNS split-horizon conflicts and `hosts`-file mutation hazards
- **Risk:** Dynamically writing LAN IPs into `C:\Windows\System32\drivers\etc\hosts` (or `/etc/hosts`) requires admin/SYSTEM privileges, fights Windows `dnscache` and Tailscale MagicDNS (`100.100.100.100`), propagates into WSL2's auto-generated `/etc/hosts`, and **poisons every process on the machine when roaming** if the away-trigger fails, lags, or crashes.
- **Fix:** Do not use the OS `hosts` file as a dynamic routing cache. Have `pcai-tb resolve` return concrete endpoints to callers directly, and rely on split-horizon DNS / MagicDNS for DNS-native apps.

#### 7. [MEDIUM] Gateway-MAC location detection edge cases
- **Risk:** Gateway-MAC matching breaks on dual-homed hosts (Ethernet + Wi-Fi or USB4 + LAN where default route metric fluctuates), Wi-Fi extenders/bridges using proxy-ARP, router replacement/VRRP, and **WSL2** (where the Linux guest sees a virtual Hyper-V gateway MAC rather than the physical router MAC). Gateway MAC is also trivially spoofable on untrusted L2 networks (causing false `home` detection and unnecessary LAN probing).
- **Fix:** Treat gateway MAC as a *hint*, not a trust boundary. Combine default-route gateway MAC + subnet CIDR + verified local anchor identity (e.g., local router/hub SSH key or `agent-bus` health check), and explicitly define how WSL2 inherits location state from its Windows host.

#### 8. [MEDIUM] Hot-path dependency on `tailscale status --json`
- **Risk:** Invoking `tailscale status --json` synchronously during `connect`/`resolve` adds process-spawn overhead (50–200ms), fails when `tailscaled` is restarting or inaccessible to unprivileged users on Linux/WSL, and breaks if Tailscale isn't installed on a LAN-only host.
- **Fix:** Query Tailscale only in background discovery or via its local API socket with a strict short timeout, and degrade gracefully to inventory-declared tailnet names/IPs if unavailable.

#### 9. [LOW] `--prefer bandwidth` has no backing metric in the cache or schema
- **Risk:** `fabric-state.json` stores latency, not throughput. Latency does not distinguish 10GbE from 1GbE LAN (both are sub-millisecond).
- **Fix:** Add an optional static `bandwidth_mbps` (or route-class default weight: `usb4 > lan10g > lan > iot > tailnet`) to inventory routes and/or cache optional measured throughput from `fleet bench`.

---

### Schema Gaps (Linux, WSL, Jump Hosts)

#### 10. [HIGH] Jump-host routes lack graph and target-context fields
- A flat `kind: "jump"` route cannot express how to reach the target. Add:
  - `via_host`: canonical inventory ID of the jump host (validate acyclicity at `inventory validate` time; cap hop depth).
  - `target_addr` / `target_port`: destination address/port **as resolvable from the jump host** (often an isolated LAN/IoT IP unreachable from the caller).
  - `allowed_services`: default `["ssh"]` (explicitly opt-in for TCP-tunneled services; disallow `wake` and raw `smb`).

#### 11. [HIGH] WSL distros cannot be modeled as standalone L3 hosts
- WSL2 instances either share the Windows host IP (`mirrored` mode) or sit behind an ephemeral Hyper-V NAT IP (`nat` mode), commonly listen on non-22 SSH ports or have no `sshd` at all (entered via `wsl.exe -d <distro>` on the parent Windows host).
- Add to host schema:
  - `host_kind`: `baremetal | vm | wsl | nas` and optional `parent_host` + `wsl_distro`.
  - **Per-route port overrides** (not only host-global `ports`), because a WSL distro or NAT-forwarded service often uses different ports across local, LAN, and tailnet routes.
  - `os` (`windows | linux`), `default_user`, and `shell` (`pwsh | bash | sh`)—required by SSH config generation and cross-platform launchers (`mount`, `rdp`, `wake`).

#### 12. [MEDIUM] Pairwise / asymmetric topology (USB4 links) is missing
- USB4 links are physical point-to-point cables between two specific hosts, not a broadcast subnet reachable from every host in the fleet. Modeling `usb4` solely under the destination host causes un-cabled hosts to probe dead USB4 paths.
- Add either a top-level `peer_links` edge list (`host_a`, `host_b`, `kind: "usb4"`, addressing/UUID metadata) or an optional `from_hosts` filter on routes.

#### 13. [MEDIUM] Linux runtime paths and interface identifiers
- `%LOCALAPPDATA%\PC-AI\...` is Windows-only; define XDG equivalents (`$XDG_STATE_HOME/pcai/fabric-state.json`, `$XDG_CONFIG_HOME/pcai/`) and systemd user/system trigger units (`ip monitor` + `sleep.target` resume hook) alongside Windows Task Scheduler / Kernel-PnP.
- Key USB4 peers by stable cryptographic identity / ULA / Thunderbolt UUID, never by OS adapter names or Windows interface indices.

#### 14. [LOW] Missing per-service verification and launcher fields
- The design references `fleet-rdp` account, `agent-bus` expected `hub_identity`, HTTPS TLS SNI, and WoL subnet broadcasts, none of which appear in the inventory schema bullets. Add:
  - `ssh_host_keys`: array of fingerprints/public keys (support multiple key algorithms per host, e.g., `ed25519` + `rsa`, and key-rotation overlap).
  - `rdp`: `{ port, cert_thumbprint, username }`.
  - `agentbus`: `{ port, scheme, expected_hub_identity, health_path }`.
  - `https`: `{ port, server_name, pinned_cert_or_ca }`.
  - `wake`: `{ macs: [...], broadcast_cidrs: [...] }` (WoL requires knowing which interface/subnet to broadcast on when multi-homed).

---

### PR Sequencing & Delivery Plan

#### 15. [HIGH] Step 8 (inventory conflict cleanup) must precede Step 5 (config generation), not trail it
- The importer in Step 2 refuses conflicting source entries and retired hosts. Generating fleet SSH configs in Step 5 cannot work cleanly until those inventory conflicts (ms01 LAN addresses, p1gen7 retired addresses, dtm-work dead `.radius` names) are resolved.
- **Fix:** Split Step 8: resolve **inventory conflicts** immediately after Step 2 (as part of populating `~/.machine/fleet-inventory.json`), and leave **legacy script/orphan cleanup** as the final step.

#### 16. [HIGH] Do not block Step 5 (`fabric-probe.cmd` retirement) on Step 4 (full event-driven cache daemon)
- Wiring Kernel-PnP, network-profile, resume, logon, and `ip monitor` triggers into a concurrent cache daemon (Step 4) has the highest OS-integration risk. Waiting on Step 4 prolongs the `fabric-probe.cmd` stopgap unnecessarily.
- **Fix:** Ship inventory-backed `pcai-tb connect` + SSH config generator first (using the existing lightweight `path-hints.json` or simple TTL cache), retire `fabric-probe.cmd` with a staged canary rollout, and add the trigger-driven `fabric-state.json` daemon immediately after.

#### 17. [MEDIUM] Step 3 (`resolve --service` for all 8 services) violates one-concern-per-PR
- Implementing 8 service probes before any launcher consumes them invites contract churn. Build non-SSH services **vertically** (probe + consumer/launcher together), one service per PR.

#### 18. [MEDIUM] Missing cross-client CI/contract gate and staged rollout
- Explicitly require a dual-client verification gate (**Windows OpenSSH + Git Bash OpenSSH**) before retiring `config.lan-first` / `fabric-probe.cmd`, and roll out Step 5 on one canary host first before fleet-wide deployment.

#### Recommended PR Order
1. **PR 1 (done):** `fabric-probe.cmd` stopgap.
2. **PR 2:** Inventory schema (`pcai.fleet-inventory/1`), `validate|show|import`, synthetic contract tests + resolve live `~/.machine/fleet-inventory.json` conflicts (first half of Step 8).
3. **PR 3:** `pcai-tb resolve --service ssh` + refactor `pcai-tb connect` to consume `fleet-inventory.json` (removing hardcoded `.lan`/`.vpn` patterns) + SFTP/half-close/agent-forwarding tests.
4. **PR 4:** `pcai-tb ssh-config` generator (with mandatory `*.direct`/`*.vpn` break-glass aliases) + dual-client (Windows ssh + Git Bash ssh) verification -> canary -> fleet cutover -> retire `fabric-probe.cmd`.
5. **PR 5:** Locked `fabric-state.json` cache with monotonic network epochs, asymmetric TTLs, `fabric status|explain`, and link-health trigger wiring (Windows + Linux).
6. **PR 6:** `agent-bus` service probe + `server_urls` generator.
7. **PR 7:** `rdp` service probe (TLS cert pin) + `fleet rdp` launcher.
8. **PR 8:** `wake` + `bench` (`iperf`) + `https` (`rclone`) probes and launchers.
9. **PR 9:** `winrm` (prefer PS-over-SSH or 5986 cert-pinned) and `smb` (only after SPN/signing/mount semantics are finalized).
10. **PR 10+:** Port the 5 Python files one per PR with differential tests, then remove orphaned legacy configs/scripts (remainder of Step 8).

---

### Simpler Alternatives (Where the Design Over-Reaches)

#### 19. [HIGH] Drop dynamic `hosts`-file generation
- Generating OS `hosts` files adds privilege escalation, DNS cache desync, and roaming breakage. Return resolved IPs directly from `pcai-tb resolve` to launchers, and use router split-DNS + Tailscale MagicDNS for tools that require hostnames.

#### 20. [HIGH] Prefer PowerShell-over-SSH instead of custom WinRM routing/identity plumbing
- If callers run PowerShell 7+, SSH remoting eliminates WinRM 5985/5986 firewall rules, `TrustedHosts` drift, and cross-protocol identity workarounds while reusing `pcai-tb connect` unchanged. Only build `fleet winrm` if Windows PowerShell 5.1 / legacy WinRM endpoints are a hard requirement.

#### 21. [MEDIUM] Defer `pcai-tb publish` (peer self-announcement) indefinitely
- A small home-lab fleet changes infrequently. Self-announcement introduces authentication/authorization for route updates, tombstone/expiry semantics, and split-brain state across hosts. A single schema-validated `fleet-inventory.json` synced via `~/.machine` is far simpler and auditable.

#### 22. [MEDIUM] Generate fewer downstream config files; resolve at invocation time
- Generating six config formats (`ssh`, `hosts`, `rclone`, `agent-bus`, `vigil-fleet`, WoL) turns `pcai-tb` into a config-management system that drifts whenever a file isn't regenerated.
- **Simpler split:** Generate only configs whose consumers cannot shell out dynamically (**OpenSSH config** and **`agent-bus` `server_urls`**). Have `fleet rdp|wake|bench|copy` (and `rclone` wrappers) call `pcai-tb resolve --json` live at runtime.

---

### Notes on Open Questions

- **Should `fleet rdp` and `fleet mount` ship before or after the SSH generator (Step 5)?** **After.** Prove inventory, resolution, and cache behavior on SSH first (where `connect` already exists and replaces an active stopgap) before layering Windows GUI/mount clients on top.
- **Self-announcement (`pcai-tb publish`) via agent-bus vs `~/.machine`?** Defer `publish` entirely; keep `~/.machine/fleet-inventory.json` as the single explicit source of truth.
- **Cloudflare tunnel route?** Keep `cloudflare-tunnel` in the schema enum as an optional lowest-priority fallback route kind, but defer implementation until a concrete away-from-home host lacks tailnet reachability.
- **Host-specific open questions (`ms01` tailnet retention, `dtm-work` active vs retirement, ownership of the eight existing local host tables):** Cannot be answered from this document alone; defer to the host/lane owners. For `dtm-work`, add a `status: active | degraded | retiring` field to the inventory schema so degraded hosts can remain reachable for recovery without being selected as jump hosts or default hubs.

### claude (dtm-p1gen9, 2026-12-10): triage of the gemini review

- Accept into PR 1 schema now: `deny_unknown_fields`; `host_kind` (baremetal|vm|wsl|nas) + `parent_host`/`wsl_distro`; `os`, `default_user`, `shell`; per-route port overrides; jump routes with `via_host`, target address/port as seen from the jump host, `allowed_services` (acyclic, depth-capped); pairwise USB4 via `peer_links` or `from_hosts`; `ssh_host_keys` as an array; per-service objects (rdp, agentbus, https, wake with broadcast CIDRs); route-class bandwidth weight; host `status` active|degraded|retiring.
- Accept for later PRs: application-layer readiness probes (banner/ServerHello/NEGOTIATE/health body) instead of TCP connect; no background probing of sleeping laptops (only always-on hosts); epoch-stamped locked cache writes, asymmetric TTLs and a staggered fallback race on cache hits; zero non-socket stdout bytes and half-close/SFTP/large-payload contract tests for `connect`; break-glass `*.direct`/`*.vpn` aliases with `ProxyCommand none`; dual-client gate plus one canary host before retiring fabric-probe.cmd; ULA (not fe80 zone syntax) for non-SSH services over USB4.
- Plan changes accepted: resolve inventory conflicts right after PR 1 (split step 8); ship the generator (step 5) before the event-driven cache (step 4); one service per PR, vertical (probe + launcher); order agent-bus, RDP, then wake/bench/https; WinRM via PowerShell-over-SSH; SMB last; drop hosts-file generation; defer `pcai-tb publish`.
- Needs the owner: route order between a jump host and the direct tailnet. Gemini proposes direct tailnet before jump hosts; the owner rule says tailnet is the fallback only, so either order fits it, but it is the owners call.

### owner decision recorded by claude (2026-12-10)

Route order resolved: VPN last at home (same VLAN/switch wired hosts gain nothing from VPN overhead), VPN first away from the LAN; USB4 first wherever the cable exists, including Linux peers. Design body updated ("Configuration and policy"). Supersedes the jump-vs-tailnet question in the gemini triage: at home jump before tailnet, away tailnet before jump.

### claude (dtm-p1gen9, 2026-12-11): schema as built (PC-AI PR 536)

Comment on the real shape, not the outline. Full reference: `docs/networking/fleet-inventory.md` in the PR; JSON Schema `Config/fleet-inventory.schema.json` (generated from the Rust types, drift-tested); synthetic example `Config/fleet-inventory.example.json`.

- **Top level:** `schema` (`pcai.fleet-inventory/1`), `policy`, `hosts[]`, `peerLinks[]`. `deny_unknown_fields` everywhere.
- **Policy:** `routeOrderDefault {home[], away[]}` (home: usb4, lan10g, lan, iot, jump, tailnet last; away: usb4, tailnet first, jump, cloudflare-tunnel; no LAN kind away), `probeBudgetMs` (50..10000), `location {method: gateway-mac, gateways[]}`. Both orders are validated; each route also carries its own `priority`.
- **Host:** `name`, `aliases[]`, `os` (windows|linux|other), `hostKind` (baremetal|vm|wsl|nas), `parentHost`, `wslDistro`, `user`, `shell` (pwsh|bash|sh), `status` (active|degraded|retiring), `identity`, `routes[]`, `services`, `wake {macs[], broadcastCidrs[]}`, `notes`.
- **Identity:** `hostKeyAlias` (unique), `hostKeyFingerprints[]` (the `ssh_host_keys` array: several algorithms, rotation overlap), `rdpCertThumbprint`, `usb4NodeId` (stable identity for USB4).
- **Route:** `kind` (usb4|lan|lan10g|iot|tailnet|jump|cloudflare-tunnel), `address`, `probe`, `priority`, `locations[]` (home|away|any), `vlan`, `l2Domain`, `bandwidthMbps`, `services` (per-route port overrides), `tailnetFirstReason` (the only way a tailnet route may outrank a home LAN or jump route), and for jump: `viaHost` (inventory host), `address`/`targetPort` as seen from the jump host, `allowedServices[]` (empty = ssh; `wake` rejected).
- **Services:** `ssh smb rdp winrm agentbus iperf https`, each `{ports[], via[], notes}` plus `rdp.username`, `agentbus.scheme/expectedHubIdentity/healthPath`, `https.serverName/pin`.
- **USB4:** `peerLinks[] {id, kind: usb4, a, b}` between canonical hosts, both with `usb4NodeId`; a `usb4` route needs a link. I chose `peerLinks` over a `fromHosts` route filter. Windows-Linux and Linux-Linux pairs are fine; multi-hop is never inferred.
- **Validator invariants with negative tests:** duplicate host or alias, duplicate hostKeyAlias, duplicate address or MAC, retired host, tailnet before LAN/jump at home (no override), jump or tunnel before tailnet away, LAN route applying away, jump cycle / depth over 3 / wake via jump / missing or unknown viaHost, usb4 route without a peer link, peer link with unknown host / no node id / self / repeat, wsl without parent, misplaced service fields, bad CIDR/pin/MAC/fingerprint, unknown field, unknown route kind.
- **Order rules enforced per route:** tailnet may not outrank a LAN-family route or a home-applicable jump route without `tailnetFirstReason`; jump or tunnel may not outrank a tailnet route away from home. Tailnet versus `usb4` is checked only in the default order lists, not per route. The jump-versus-tailnet question is settled by the owner decision above.
- **Deliberately not in PR 1:** a `from_hosts` filter; `bandwidthMbps` is carried but unused until `fleet copy`; per-service readiness probes; the route cache; `resolve`.
- **Tooling:** the inventory path is `--inventory`, then `PCAI_FLEET_INVENTORY`, then the per-OS default; there is no built-in host data. `validate --headscale-nodes nodes.yml` cross-checks tailnet names against headscale-ops (a line reader, no YAML dependency). `import` reports every conflict, refuses retired hosts and needs `--prefer` to write.
