# USB4 routing across hubs and intermediate hosts

`pcai-tb route-plan` plans IPv4 addressing, host routes and transit forwarding for
USB4 hosts that share no cable. It reads one fresh
[fabric observation](fabric-topology.md) and an owner-written route policy, and
prints the commands for the owner to review and run. It changes nothing itself.
The [planner](../../Native/pcai_core/pcai_tb_cli/src/route_plan.rs) and its
[CLI entrypoint](../../Native/pcai_core/pcai_tb_cli/src/main.rs) refuse `--apply`.

For a directly cabled Windows pair, see the separate [USB4 NetworkDirect preview preflight](rdma-preview.md).

## Scope the plan to the current site

Collect fresh observations from the endpoints and any explicitly approved
transit hosts that will participate at the same physical site. Collect over an
independently trusted management connection and establish USB4 adjacency from
the endpoint observations.

For example, when Gen9 is off site, qualify the direct Gen7–Super NUC link
with two fresh observations and an empty `transit_hosts` list. Confirm the
reciprocal adapter identities first, then bind a service probe to the selected
USB4 source on each endpoint. A successful TCP handshake establishes transport
reachability. Service identity, authentication and share access have separate
checks. [Fabric observation and service qualification](fabric-topology.md#promotion-to-a-configured-connection)

Preserve older plans as evidence. Recollect the participating endpoints after a
site or cable change and create a fresh plan. Keep the original observation
times on retained data and exclude off-site or stale observations from the
current plan.

## Why the November 21, 2026 hub topology broke

On November 21, 2026, a USB4 chain linked Gen7 to the NUC to Gen9. Gen9's
adapter sat behind a CalDigit Element 5 hub, and the NUC had one adapter per
root router. Three things prevented traffic between Gen7 and Gen9:

- **Configuration is tied to the adapter instance.** Windows creates a new
  `USB4(TM) P2P Network Adapter #N`, with a new interface GUID, MAC, ifIndex and
  alias, for every parent router and port the cable passes through. Gen9 had
  seven such instances, with only `#12` present at that observation. Addresses that `register --apply`
  put on an earlier instance vanished with it. The NUC kept its derived /30 address
  while Gen9's side of the pair was gone, so the /30 was half-configured.
- **Nothing routes between segments.** `register` adds only on-link addresses and
  routes for a directly connected peer. A host two hops away gets neither a
  route nor a forwarding host, and the NUC had IPv4 forwarding disabled on both
  USB4 interfaces.
- **The collector could not read a real host.** Its neighbor bound counted
  multicast rows, and its 10-second deadline was shorter than the NUC's
  collection time. PR #334 fixes both.

## What the planner does

1. It builds segments with the existing `topology-plan` logic, so endpoints
   pair by reciprocal neighbor MAC and remote address, never by alias or index.
2. It gives each segment the /30 that `compute_commutative_pairwise_ipv4`
   derives from the two registered host names. That address is the same on
   every plug. It is also what `register --assign-pairwise-ipv4` uses. In the
   November 21 observation, the NUC's address matched the derivation for
   `dtm-p1gen9 <-> dtm-super-nuc`.
3. It starts with a shortest host path for each ordered pair. Only hosts listed
   in `transit_hosts` may appear between the two ends; adjacency never makes a
   host a router.
4. For a routed pair, it adds a `/32` host route on each hop that does not share
   the destination's /30, and enables IPv4 forwarding on both USB4 interfaces
   of each transit host. Replies are planned explicitly: the reversed path gets
   routes to the address the source sent from, its end of the first segment.
   A pair's routes are added together or not at all. Windows uses the strong
   host model by default, so a host's own packets, replies included, leave only
   through the interface that owns their source address. If the sending host of
   either direction already routes that destination through another interface,
   the pair is reported `Blocked` with the conflicting route named, rather than
   `Routed` one way. If two paths need different next hops at a transit host,
   the planner keeps the route already selected for that destination and warns
   about the conflict. The reported hops follow the routes the plan emits.
   The planner checks both directions, including the source adapter and ingress
   forwarding. Disconnected pairs still appear as `Blocked`. If the final
   commands fail to support a pair marked `Routed`, the command emits no plan.
   The route commands are shared across pairs, so suppressing one result row
   would leave its commands in the plan.
   The [effective-hop review](../../Native/pcai_core/pcai_tb_cli/tests/route-effective-hops-review.json)
   records the synthetic mesh that checks this behavior.
5. Each host's commands begin with a guard. The guard checks that every planned
   ifIndex still carries the observed MAC and interface GUID, and stops if the
   adapter has been replaced. The plan expires with the oldest observation's TTL.

Addresses already present on an interface are reported as `already_present` and
have no rollback, because the plan did not create them. A different
address from the registry's pairwise pool (built-in `172.31.240.0/20`) on a planned
interface produces a warning. Two segments that derive the same /30 stop the plan.

The plan carries an `address_plane` object and never contains a Router Advertisement or a default route: every planned
command is checked, and a ULA prefix or pool that overlaps Tailscale's ranges is refused (the JSON is still printed and the command exits nonzero). A registry
`ulaPrefix` that is not three hextets inside `fd00::/8` stops the command earlier with an error naming the key, and no
plan is printed. `route-plan` is an offline
planner: it evaluates the static planes and the metric only and does not read the host's routing table, so a live Docker
or router-assigned overlap is caught by `register` (which reads the live table), not by `route-plan`. A plan whose
`address_plane.refused` is true is never re-keyed: `route-rekey` refuses it. See [address planes](address-planes.md).

## Run it

```powershell
# On each participating host, over an independently trusted management channel:
./Tools/SystemScripts/Networking/Get-Usb4FabricObservation.ps1 -Source management-ssh |
    ConvertTo-Json -Depth 12 -Compress | Set-Content -LiteralPath C:/private/obs-<host>.json
# Merge the hosts arrays into one pcai.usb4-fabric-observation/v1 envelope, then:
pcai-tb route-plan --input C:/private/observation.json --policy C:/private/route-policy.json `
    --registry ~/.machine/thunderbolt-peers.json
```

Start with direct links only. The policy grants no host permission to forward traffic by default
([example](../../Config/usb4-route-policy.example.json)):

```json
{ "schema": "pcai.usb4-route-policy/v1", "transit_hosts": [], "route_metric": 5 }
```

For each host, run `guard`, then `preflight` (read-only; keep the output), then
each action's `apply`. Each apply checks the host's UTC clock against the plan's
evaluation and expiry times. It checks again just before making a network change.
Regenerate the plan if either check fails. Each apply creates its address, route
or forwarding setting only if it is absent, and records it in a per-plan journal at
`%ProgramData%\pcai-usb4\route-plan\<plan-id>.journal`. State that existed before
apply is reported as "not owned". To undo, run the `rollback` lines in reverse
order. Rollback is available after expiry and requires a matching key in the host's
journal, which preserves state that predates the plan.
[Route expiry test review](../../Native/pcai_core/pcai_tb_cli/tests/route-plan-validity-review.json).

Every apply and rollback line checks the journal's location before accessing it.
`route-plan` must be owned by Administrators or SYSTEM, must
not be a junction or symbolic link, and must grant no other account write, delete or
permission rights. Its parent `pcai-usb4` must be admin-owned and not a reparse
point; it may keep the inherited right of Users to add files. Apply creates missing
directories with a protected ACL; a line that finds anything else stops with
"Journal storage ... review and remove it" before it reads the journal or changes
the network. Apply writes the key before it makes the change, and removes the key
again if the change fails and the state is still absent. Rollback undoes the state
only while it is present and then removes the key, so a second rollback cannot
remove an address, route or forwarding setting that someone else recreated. Rollback also checks that the ifIndex still names the adapter the plan observed (MAC and GUID); after a replug Windows can give that index to another adapter, so a mismatch changes nothing and keeps the key. The journal file must be owned by Administrators, SYSTEM or the elevated caller.

`New-NetIPAddress` disables DHCP on an
interface where it is enabled, and removing the address would not restore it, so
apply refuses a DHCP-enabled interface. The USB4 interfaces observed on 2026-11-21
had `Dhcp Disabled`.

## How `connect` uses a routed path

Once the plan's host routes are applied, plain [`pcai-tb connect`](../networking/ssh-resolution.md#candidates-in-order)
finds them without `--via`: for each other registry host it derives the target's end of their /30 and tries it when the
OS would send there out of a USB4 interface (source `usb4-routed`). Check with
`pcai-tb connect <target> --path usb4 --no-hint --resolve-only`. To ask only about this host's own cable, add
`--no-routed`, as [`pcai-link-names`](../../Native/pcai_core/pcai_link_names/README.md) does.

## Re-keying after an adapter moves

A plan names each adapter by ifIndex, GUID and MAC. The /30 and the host routes do not depend on
them: they derive from the two host names. When Windows re-enumerates an adapter (the ifIndex
moved, or a hub-port change produced a new GUID, MAC and alias), `pcai-tb route-rekey` rewrites
only this host's block instead of asking for a fresh observation of every host:

```powershell
pcai-tb register --compact > live.json      # dry run: adapters plus the peer each handshake verified
pcai-tb route-rekey --previous recorded-plan.json --input live.json --compact
```

Without `--input` the command runs that dry-run discovery itself. It is keyed on the verified
peer, never on a MAC:

| Outcome | Meaning | Re-keyed |
|---|---|---|
| `unchanged` | The planned adapter still carries the planned peer | no change needed |
| `rekeyed` | Exactly one live adapter carries the planned peer, under a new index, GUID, MAC or alias | yes |
| `peer_changed` | The planned adapter is present but a different host answers behind it | no, the peer is named |
| `peer_unverified` | The planned identity is present at a new index and no handshake verified a peer | no |
| `ambiguous` | Several adapters carry the planned peer and none is the planned one | no |
| `adapter_gone` | Neither the planned identity nor the planned peer is live | no |
| `address_missing` | One live adapter carries the planned peer, but the recorded plan relied on the derived /30 being on the old adapter and the new one does not hold it as a /30 | no, the address is named |

A live adapter's GUID and MAC come from the `--input` file and are spliced into the guard and
rollback commands, so a malformed value (not a GUID, not a unicast MAC, empty or zero) is an error
that names the ifIndex and prints no plan. When adapters exchange or chain identities, every
identity and ifIndex is rewritten in one pass, and a forwarding action's target follows its ifIndex.
The journal id is found through the canonical host name, so a plan recorded under a registry alias
still gets a fresh id. The new id also hashes a re-key tag, the recorded plan's time and every move,
so an ifIndex-only move on a host that sits on every edge, re-keyed at the recorded instant, still
gets an id of its own; a re-keyed plan whose id would equal the recorded one is an error.

Three inputs are refused with an error and no report, because each would re-key from state that
was never observed for this host:

- a register report whose `ComputerName` is not this host (canonical names, so a registry alias
  of the host is accepted). Two hosts facing the same peer both verify it, so another host's report
  would move this host's block onto that host's adapter. Without `--input`, the same check catches
  `--computer` naming a host other than the one discovery ran on;
- a plan that was itself re-keyed for another host. It keeps both endpoints of its edges but only
  its own host's block, so the peer's address guard and actions are not in it;
- a plan that names this host on an edge but carries no host block for it.

The report carries a plan only when every local endpoint is `unchanged` or `rekeyed` and at least
one moved; otherwise the exit code is 3. The plan holds this host's block, the edges and paths it
takes part in, and a `rekey` record of each move. It is valid for 120 seconds from the run, so its
guard still checks the live MAC and GUID before any change, and the other hosts' blocks are not
re-issued (their adapters were not observed again). Peer names compare by canonical name through
the fleet inventory's aliases (for example `minisforum` and `minisforum-ms01`); a registry name the
inventory lacks is compared exactly and reported in `warnings`. The differential tests rebuild the
recorded hub chain with the moved adapter and require the re-keyed block to equal a fresh plan's.
[Tests](../../Native/pcai_core/pcai_tb_cli/src/rekey.rs),
[CLI controls](../../Native/pcai_core/pcai_tb_cli/tests/registry_cli.rs).
## Limits

- IPv4 only. IPv6 ULA host routes over link-local next hops are not planned, and the reference Linux transit host
  has IPv6 forwarding off as well; see gap G4 in [switch mode parity](switch-mode-parity.md#gaps).
- Windows commands only: the observation schema describes Windows USB4NET adapters. A Linux transit host gets no planned
  routes. `pcai-tb transit-profile` renders the Linux offload `.link` profile and forwarding sysctl for it, print-only
  ([switch mode parity](switch-mode-parity.md#what-this-change-adds)); the route and forwarding plan for Linux is gap G3.
- Routing does not change Windows Firewall. A destination's inbound rules must
  admit the remote /30 source, for example the SSH rule on a Public-profile link
  (see [peer SSH access](peer-ssh-access.md)).
- Transit throughput is unmeasured. A plan says nothing about link speed; measure
  one hop before relying on the routed path.
- Parallel segments between the same two hosts use the lowest edge ID; the others
  stay unaddressed and are reported.

Tests: the [planner controls](../../Native/pcai_core/pcai_tb_cli/src/route_plan.rs)
use a sanitized recording of the 2026-11-21 Gen7, NUC and Gen9 chain
([fixture](../../Native/pcai_core/pcai_tb_cli/tests/fixtures/usb4-hub-chain-observation.json)),
and the [CLI controls](../../Native/pcai_core/pcai_tb_cli/tests/registry_cli.rs) run
the built binary on it.
