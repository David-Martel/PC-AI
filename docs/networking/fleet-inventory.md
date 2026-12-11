# Fleet host inventory: one file for names, routes and ports

The fleet has at least eight hand-maintained host tables that disagree about addresses: `fleet-paths.json`, the repository's `Config/thunderbolt-peers.json`, a private copy of it, the ssh configuration, the LAN-first stopgap, the RDP launchers and others. `pcai-tb connect` can express three path classes (USB4, LAN name, tailnet name) and nothing else, so a host with a 10 GbE name, an IoT VLAN name or a LAN address that is only valid while another name answers has to be special-cased by hand.

This page describes the replacement: one versioned file, `pcai.fleet-inventory/1`, that holds every host, its ordered routes and its service ports. This change adds only the schema, the Rust types, the loader, the validator and an importer. `pcai-tb connect`, `ssh-config` and the launchers do not read the inventory yet; later changes feed them from it (see [What comes next](#what-comes-next)). It sits beside [fleet SSH resolution](ssh-resolution.md), which stays authoritative for `connect` until then.

## Install, build, test, run

From `Native/pcai_core` (Windows hosts use CargoTools, plain cargo works elsewhere):

```powershell
Import-Module CargoTools
$a = @('test', '-p', 'pcai-tb', '--llm-output');                    Invoke-CargoWrapper @a
$a = @('clippy', '-p', 'pcai-tb', '--all-targets', '--', '-D', 'warnings'); Invoke-CargoWrapper @a
cargo fmt -p pcai-tb

# Run, against the synthetic example in the repository
pcai-tb inventory validate --file ../../Config/fleet-inventory.example.json
pcai-tb inventory show     --file ../../Config/fleet-inventory.example.json --host example-gated
pcai-tb inventory show     --file ../../Config/fleet-inventory.example.json --json
pcai-tb inventory schema > ../../Config/fleet-inventory.schema.json   # regenerate after changing the types
```

The unit tests are in [`src/inventory/tests.rs`](../../Native/pcai_core/pcai_tb_cli/src/inventory/tests.rs) and the binary-level contract tests in [`tests/inventory_cli.rs`](../../Native/pcai_core/pcai_tb_cli/tests/inventory_cli.rs). Their review register is [`tests/fleet-inventory-review.json`](../../Native/pcai_core/pcai_tb_cli/tests/fleet-inventory-review.json). The code is in [`src/inventory/`](../../Native/pcai_core/pcai_tb_cli/src/inventory/mod.rs).

## Public schema, private values

| Where | What | Committed |
|---|---|---|
| [`Config/fleet-inventory.schema.json`](../../Config/fleet-inventory.schema.json) | JSON Schema, generated from the Rust types | yes |
| [`Config/fleet-inventory.example.json`](../../Config/fleet-inventory.example.json) | fully synthetic example that exercises every route kind | yes |
| `~/.machine/fleet-inventory.json` | the real addresses, MACs and fingerprints | never |

The example uses RFC 5737 documentation addresses (`192.0.2.0/24`, `198.51.100.0/24`), the example MAC prefix `00:00:5E:00:53`, `example.invalid` names and, for tailnet addresses in importer fixtures only, `100.127.254.0/24` (RFC 5737 has no CGNAT block and no real node uses that range). A test scans the example and both importer fixtures for anything else and has a positive control, so a pasted real address, MAC or fingerprint fails the build. `--file` defaults to the private path.

The committed schema is checked against the types by a test, so editors that read it (the example carries a `$schema` hint) and the code cannot drift apart. JSON Schema cannot express the cross-field rules below, so the validator, not the schema, is authoritative for them.

## The data model

```text
inventory
├── schema        "pcai.fleet-inventory/1"
├── policy
│   ├── routeOrderDefault   home[] and away[]: kinds, first dialled first
│   ├── probeBudgetMs       time budget for one reachability probe, 50..10000
│   └── location            method gateway-mac; gateways[] {name, address, mac, probePorts, notes}
└── hosts[]
    ├── name, aliases[], os (windows|linux|other), user
    ├── identity   hostKeyAlias, hostKeyFingerprints[] (SHA256:...), rdpCertThumbprint, usb4NodeId
    ├── routes[]   kind, address, probe, priority, locations[], tailnetFirstReason, notes
    ├── services   ssh, smb, rdp, winrm, agentbus, iperf, https: {ports[], via[], notes}
    ├── wakeOnLan[]  MACs
    └── notes
```

Unknown fields are rejected (`deny_unknown_fields`, `additionalProperties: false`), so a typo cannot silently drop a setting.

**Route kinds.** `usb4`, `lan`, `lan10g`, `iot`, `tailnet`, `jump`, `cloudflare-tunnel`.

- `usb4` may omit `address`: the deterministic link-local and ULA addresses derive from `identity.usb4NodeId` in the Thunderbolt registry, as `connect` does today.
- `lan10g` and `iot` are the cases `connect` cannot express: the 10 GbE VLAN name and the IoT VLAN name that sit ahead of the tailnet.
- `jump` names another inventory host in `address`; the validator rejects an unknown target, a jump through itself and a cycle.
- `probe` is the name whose reachability gates the route when it differs from `address`. The example is a LAN route to a literal address that is dialled only while the host's own LAN name answers, so a stranger's host on a lookalike network is never contacted.

**Locations.** `home`, `away` or `any` (the default), per route. Home is decided from the MAC of the on-link default gateway (`policy.location`), because a hotel LAN can reuse a home subnet and the subnet alone proves nothing. A route limited to `home` or `away` needs at least one gateway in the policy, or the file is rejected.

**Priority.** Lower is dialled first. Priorities must be unique among a host's routes whose locations overlap, so the order is deterministic.

**Route order is location-aware** (owner decision 2026-12-10; the private design note is `~/.machine/FLEET_FABRIC_ROUTING_DESIGN.md`, section "Configuration and policy"):

- **Home:** `usb4`, then the same-segment LAN (`lan10g` before `lan`), then the routed LAN (`iot`), then `jump`, then the tailnet **last**, a fallback only. A tailnet route may not outrank a LAN-family route, or a `jump` route that also applies at home, unless the tailnet route carries a non-blank `tailnetFirstReason`. The override is per route and carries its reason, so it shows up in review.
- **Away:** `usb4` if cabled, then the **direct tailnet first**, then `jump` and `cloudflare-tunnel`. Bare LAN names are not tried away from home. A `jump` or `cloudflare-tunnel` route that applies away may not outrank a tailnet route that applies away (no override). To use a jump host ahead of the tailnet at home and after it away, write two jump routes: one limited to `home` with a low priority, one limited to `away` with a higher one.

`policy.routeOrderDefault` holds both default orders and is validated by matching rules (no LAN kind in `away`; the tailnet after `usb4`, the LAN kinds and `jump` at home; the tailnet before `jump` and `cloudflare-tunnel` away). Each route's own `priority` is what resolution follows; the importer derives priorities from the home order.

## Validation rules

`pcai-tb inventory validate` collects every finding rather than stopping at the first. The codes are part of the JSON contract.

| Code | Rule | Why |
|---|---|---|
| `read-failed`, `parse` | file unreadable, not a regular file, over 1 MiB, or not valid JSON for the schema (unknown field, unknown route kind, wrong type) | fail closed; a BOM is skipped because Windows PowerShell writes one |
| `schema-mismatch` | `schema` is not `pcai.fleet-inventory/1` | a future `/2` must not be read as `/1` |
| `no-hosts`, `no-routes` | empty inventory; host without a route | nothing could be dialled |
| `duplicate-host` | a name or alias used twice, case-insensitively, across all hosts | resolution by name must be unambiguous |
| `duplicate-host-key-alias` | two hosts share a `hostKeyAlias` | one pinned key per alias; sharing would let one host's key vouch for another |
| `duplicate-mac` | a Wake-on-LAN MAC on two hosts | a magic packet would wake the wrong machine |
| `duplicate-address` | one route address (other than a jump host name) listed for two hosts | an address belongs to one machine; two claims mean a stale table |
| `invalid-name` | name, alias, address or probe is neither an IP literal nor a DNS name (a mistyped `192.0.2.300` is rejected) | catches typos before they reach a resolver |
| `retired-host` | name, alias, `hostKeyAlias`, address or probe names a retired host (`asuspro13`, `spark-*`, `vigil1`, `vigil2`, `millylaptop1`, `milly`, also as `<name>-tb`) | these hosts are gone; a stale entry must not come back |
| `route-address-required` | a non-`usb4` route without `address` | nothing to dial |
| `duplicate-priority` | equal priority on overlapping routes | order must be deterministic |
| `tailnet-before-lan` | tailnet outranks a LAN-family route, or a jump route that applies at home, without `tailnetFirstReason` | the home rule above |
| `relay-before-tailnet` | a jump or tunnel route that applies away outranks a tailnet route that applies away | away, the direct tailnet comes first |
| `tailnet-override-misplaced` | `tailnetFirstReason` on a non-tailnet route | the override means nothing there |
| `invalid-locations` | empty list, or `any` mixed with `home`/`away` | ambiguous scope |
| `location-undetectable` | a `home`/`away` route and no gateways in the policy | home could never be detected |
| `jump-target-unknown`, `jump-self`, `jump-cycle` | bad jump chain | would never terminate |
| `invalid-port` | port 0, a service with no ports, or a repeated port | |
| `invalid-mac`, `invalid-fingerprint`, `invalid-identity` | malformed MAC, fingerprint (`SHA256:` plus 43 base64 characters), RDP thumbprint (40 or 64 hex) or node id | |
| `invalid-policy` | empty or repeated `routeOrderDefault.home` or `.away`; tailnet ahead of `usb4`, a LAN kind or `jump` at home; a LAN kind, or `jump`/`cloudflare-tunnel` ahead of the tailnet, in `away`; probe budget outside 50..10000; bad gateway | |

## Commands

All commands print JSON on stdout (`--compact` for one line) and diagnostics on stderr. Exit codes: **0** success, **1** validation errors or a failed import, **2** usage error (including an unknown `--host`).

| Command | Result |
|---|---|
| `inventory validate [--file]` | `{"schema":"pcai.fleet-inventory-validation/1","file","valid","hosts","errors":[{code,host?,message}]}` |
| `inventory show [--file] [--host name-or-alias] [--json]` | text by default, or the inventory (one host with `--host`) as JSON; exit 1 and empty stdout if the file is invalid |
| `inventory import --from-fleet-paths F --from-thunderbolt-peers T [--out O] [--prefer fleet-paths\|thunderbolt-peers]` | `{"schema":"pcai.fleet-inventory-import/1","ok","hosts","conflicts","notes","refused","errors","written","backup"}` |
| `inventory schema` | the JSON Schema generated from the types |

## The importer

`import` merges the two existing tables into one inventory. It exists so the first real inventory is built from what the fleet already records, with every disagreement visible.

**Matching.** A `fleetPeers` entry belongs to a `fleet-paths` host when the first DNS label of its name or of any alias equals the host key (so `minisforum` with alias `minisforum-ms01` joins `minisforum-ms01`, and `dtm-carbon` never joins `dtm-carbon-two`). The `fleet-paths` key becomes the canonical name because it also names the DNS records; the other name becomes an alias. A name that matches more than one host on the other side is an `ambiguous-host-match` conflict, which `--prefer` cannot resolve.

**Conflicts.** The importer compares per host, as sets, so order never matters:

| Kind | Disagreement |
|---|---|
| `lan-address` | the two LAN address sets differ. `lan: []` in `fleet-paths` is a statement ("no LAN route", for a DHCP laptop), so an address on the other side is a conflict, not a gap |
| `tailnet-address` | `thunderbolt-peers` lists a `100.64.0.0/10` address that is not the `fleet-paths` tailnet address |
| `ssh-port` | `sshPort` is not among the `fleet-paths` SSH ports |
| `address-owner` | `thunderbolt-peers` gives a LAN address to one host that `fleet-paths` gives to another; the report names the `fleet-paths` holder |
| `ambiguous-host-match` | see above |

Every conflict is printed with both sides' values. **Without `--prefer` the import fails (exit 1) and writes nothing.** With `--prefer fleet-paths` or `--prefer thunderbolt-peers` the chosen side is used and each conflict still appears in the report with its `resolution`. There is no silent pick. Facts that are not conflicts (a host found in only one file) appear under `notes`.

**Refusals.** A retired host in either input (as a host key, name, alias, `tbHostAlias`, DNS name or LAN entry) stops the import: it is listed under `refused`, nothing is written, exit 1.

**What it generates.** `usb4` (priority 10, no address) for every Thunderbolt registry host; one `lan` route per LAN address (priority 30, 31, ..., `home` only); one `tailnet` route (priority 60, any location, the MagicDNS name when `fleet-paths` has one, else the address); services from `fleet-paths` plus `sshPort`, and `winRmPort` for Windows hosts only (the registry carries a default for every peer); the gateways from `fleet-paths` with MACs normalised to upper-case colon form; `hostKeyAlias` defaulting to the canonical name; `usb4NodeId` from `nodeIdHex`. Priorities follow the home order in the policy, so the generated file passes the tailnet rules by construction (it generates no `jump` or `cloudflare-tunnel` routes, and its LAN routes are `home`-only, so away the tailnet is already first).

**What it cannot know.** The two sources contain no 10 GbE names, IoT VLAN names, probe gates, `hostKeyAlias` exceptions, fingerprints, RDP thumbprints or Wake-on-LAN MACs. The stopgap in `~/.ssh/config.lan-first` holds the first three. After importing, add those by hand to the private file and run `inventory validate`. `preferredLan` in `fleet-paths` is kept as a note on the route, not as an order change, because the file's own rule is "listed order".

## Producing your private inventory

```powershell
pcai-tb inventory import `
  --from-fleet-paths ~/.machine/fleet-paths.json `
  --from-thunderbolt-peers ~/.machine/thunderbolt-peers.json     # read the conflict report first
pcai-tb inventory import ... --prefer fleet-paths --out ~/.machine/fleet-inventory.json
pcai-tb inventory validate
```

An existing output file is copied to `<file>.before-pcai-<sha8>` first, the same convention as `ssh-config --apply`.

## What comes next

Each is a separate change so it can be reviewed and rolled back alone:

1. `pcai-tb resolve <host> [--service]` and `connect` read the inventory: candidates come from the host's routes for the detected location, in priority order, each gated by its probe. This replaces the path classes hard-wired in `ssh_connect.rs` and implements the `Resolve-FleetPath -Host -Service` shape sketched in the private `ROAMING_ACCESS_RESEARCH_PLAN.md`.
2. `ssh-config` renders from the inventory, reproducing the LAN-first stopgap (`config.lan-first`) as generated output.
3. The RDP, SMB and Wake-on-LAN launchers read ports and MACs from the inventory.
4. The other host tables are generated from, or checked against, the inventory and then removed.

## Limits

- Nothing reads the inventory at run time yet; validation proves the file is well formed and self-consistent, not that any address is reachable.
- `hostKeyAlias` defaults to the canonical name on import. A host whose pinned alias differs (one NAS is pinned under its LAN address) needs a hand edit.
- The retired-host list is a constant in `src/inventory/mod.rs`. Adding a host to it needs a code change, by design.
- Wake-on-LAN, fingerprints and certificate thumbprints are validated for shape only.
