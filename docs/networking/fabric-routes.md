# Fleet route graph: direct and one-hop relay routes

`pcai-tb fabric routes` answers one question for an origin host: what are all the ways to reach each other fleet host,
in what order should they be tried, and which of them do the latest observations rule out? It reads the
[fleet inventory](fleet-inventory.md) and optional link observations, and never touches the network.

The code is [`fabric_routes/mod.rs`](../../Native/pcai_core/pcai_tb_cli/src/fabric_routes/mod.rs) (planner) and
[`fabric_routes/cli.rs`](../../Native/pcai_core/pcai_tb_cli/src/fabric_routes/cli.rs) (command). The test review register is
[`tests/fabric-routes-review.json`](../../Native/pcai_core/pcai_tb_cli/tests/fabric-routes-review.json).

## Install, build, test, run

```powershell
# Build and test (CargoTools, from Native/pcai_core)
Import-Module CargoTools; Invoke-CargoWrapper test --package pcai-tb --lib fabric_routes
Invoke-CargoWrapper test --package pcai-tb --test fabric_routes_cli

# Run against the synthetic example in the repository
pcai-tb fabric routes --inventory ../../Config/fleet-inventory.example.json --from example-roamer --location home
pcai-tb fabric routes --from example-roamer --target example-server --links links.json --compact

# Observe this host's links (probes the network; see "Discovery" below)
pcai-tb fabric discover --location home --out links.json
```

Without `--inventory` the file is found as for `pcai-tb inventory` (`$PCAI_FLEET_INVENTORY`, then the per-OS private
location). Without `--from` the origin is this computer's name.

## Why a relay graph

The resolver in [fleet SSH resolution](ssh-resolution.md) tries one host's own paths: USB4 if this host is cabled to it
or already routes to it over a cable ([multi-hop routing](../usb4/multi-hop-routing.md)), then the LAN, then the
tailnet. A fleet with several point-to-point USB4 cables has better paths than that. If host A
reaches host B over the LAN and B is cabled to C over USB4, then A to C through B (an `ssh -W` hop, what ProxyJump does)
uses the cable for the second leg and keeps working when C's own LAN path is down. A plain list of C's routes never
offers that path.

This is an SSH-level hop and adds no address or route: the fabric never installs a default route or advertises routers
([address planes](../usb4/address-planes.md)). The relay host does not forward IP packets; for routed transit over USB4 see
[multi-hop routing](../usb4/multi-hop-routing.md), which is a separate, opt-in plan.

## What is listed

For each target:

- **Direct routes.** The target's inventory routes that apply at the location (`usb4`, `lan10g`, `lan`, `iot`,
  `tailnet`, `cloudflare-tunnel`). A `usb4` route is listed only when a cable joins the origin and the target, because
  USB4 networking is point to point. A cable counts when the inventory declares it in `peerLinks` or an observation
  reports it up, so a newly cabled pair shows up before anyone edits the inventory. A cable to a host that declares
  no `usb4` route is listed as one. A declared `usb4` route keeps its `locations`: where it does not apply, the cable
  is not used, directly or as a relay hop.
- **Relay routes**, class `relay`, at most one intermediate host:
  - every explicit `jump` route of the target (its `viaHost` and `address`), with a first hop that is not the tailnet
    or a tunnel;
  - an inferred relay through any other inventory host when **at least one of the two hops is a cabled USB4 link**.
    Each hop of an inferred relay is USB4 or a LAN kind. A relay built only from LAN or tailnet hops is never better
    than the origin's own LAN or tailnet path, so it is not listed.

  Each relay host gives one route: the best-ranked pair of hops that no observation rules out, or, when every pair is
  ruled out, the best-ranked pair with its reason. A stale USB4 link to the relay therefore does not hide a working
  LAN-then-USB4 path through it.

A USB4 hop carries no address. The connector finds it on the live link at connect time: link-local, ULA, or the
pairwise /30 that both ends derive from the two host names (see `compute_commutative_pairwise_ipv4` in `identity.rs`).
No real address is stored anywhere in the repository.

## Ranking

Routes are ordered by the inventory's `policy.routeOrderDefault` for the location: at home USB4, the same-segment LAN,
the routed LAN, then `jump`, then the tailnet last; away USB4, the tailnet, then `jump` and `cloudflare-tunnel`. Relays
take the `jump` position; among relays an inferred one with a USB4 second hop comes first, then by second-hop kind,
first-hop kind and relay name, and explicit `jump` routes after inferred ones. Direct routes of the same kind are
ordered by their own `priority`. A tailnet route that carries a non-blank `tailnetFirstReason` joins the LAN
block, where its lower priority puts it ahead, as [inventory validation](fleet-inventory.md) allows.

Away from home the LAN kinds do not apply, so an inferred relay needs a USB4 first hop; a relay is never reached
through the tailnet.

## Observations: `pcai.fabric-links/1`

```json
{
  "schema": "pcai.fabric-links/1",
  "links": [
    { "from": "example-roamer", "to": "example-server", "kind": "lan10g", "state": "down" },
    { "from": "example-desktop", "to": "example-server", "kind": "usb4", "address": "192.0.2.6", "state": "up",
      "fingerprint": "SHA256:...", "keyCheck": "match", "observedAtUtc": "2026-01-01T00:00:00Z" }
  ]
}
```

Hosts may be named by name or alias. `keyCheck` is the prober's own verdict against its known_hosts (`match`,
`mismatch`, `unpinned`); `fingerprint` is also compared with the target's `identity.hostKeyFingerprints` in the
inventory. A hop is matched by its two ends and kind (an observation of any non-tailnet kind applies to a `jump`
second hop). `address`, when present, is the address probed as the inventory route names it, and the observation then
applies only to a hop at that address: a host with two LAN addresses, one dead, keeps its working LAN route. The two
addresses are compared as the inventory compares route addresses (`canonical_address`): an IP literal in any spelling
(`2001:db8::1` and `2001:0DB8:0:0:0:0:0:1` are one address) and a name without regard to case or padding. `port`,
when present, is the SSH port probed, and the observation then applies only to a hop that dials that port (the route's
own `services.ssh` port, else the host's, else 22): two routes to one address on different ports are judged on their
own. A file without `address` or `port` matches as before.

- A hop observed `down` makes its route `link-down`.
- A hop whose key is a mismatch, by the prober's verdict or against the inventory pins, makes its route
  `key-mismatch`. The route stays in the report with the offending fingerprint in `reason`, so a reused address or an
  impostor is visible, but it is never selected.
- Anything else leaves the route `viable`. `verified` is true only when an observation saw the pinned key on every hop.

Files larger than 1 MiB or with another schema are refused (exit 1).

## Discovery: `pcai-tb fabric discover`

`fabric discover` writes the observation file from the host it runs on
([`fabric_routes/discover.rs`](../../Native/pcai_core/pcai_tb_cli/src/fabric_routes/discover.rs)). It probes every other
inventory host that is not `retiring`:

- each `lan`, `lan10g`, `iot` and `tailnet` route that applies at `--location`, at the route's address;
- USB4, at the target's end of the pairwise /30 the two hosts derive from their names (`pcai-tb identity`), when this
  host's end of that /30 is on one of its live USB4 interfaces and the OS sends to the target's end from it. Holding the
  address is not enough: a more specific LAN or VPN route could carry the probe, so a /30 the OS routes elsewhere, or
  not at all, is recorded `down` without a dial, and a routed or transit path is not mistaken for a cable. The probe does not need a `peerLinks` entry, so
  a cable nobody declared is found and `fabric routes` reports it under `linkDrift`. A target whose own `usb4` routes
  all name other locations is skipped. A `usb4` peer link between the two hosts whose cable is absent here is recorded
  `down` with that reason and is not dialled, so the planner marks it link-down instead of ranking it first on trust.
  With `--no-usb4`, or when the live interfaces cannot be read (the platform snapshot fails), USB4 is not measured and
  the file holds no USB4 entry at all: a host that cannot see its interfaces must not mark a working cable down for
  everyone. An interface list that was read and holds no live USB4 adapter is a measurement, not a failure: every
  cable is unplugged, so each declared `usb4` peer link is recorded `down` and the planner stops ranking it.

The SSH port and the kinds SSH may use come from the route's own `services.ssh` when it sets one, else from the host's
`services.ssh`; the port is that service's first port, else 22.

A probe opens TCP to the SSH port and reads the host key, with the same code `pcai-tb connect` uses; it never runs the
ssh client and never logs in. The hop is `up` when a key arrived within `--timeout-ms` (default 3000) and `down`
otherwise, with the reason in `notes`. All probes run at once, so a run takes about one timeout. The key is judged
against the target's `identity.hostKeyFingerprints` when the inventory lists any, else against the known_hosts pins for
its `hostKeyAlias` (`--known-hosts`, default the user's files); with neither it is `unpinned`. A known_hosts alias
is pinned only when a line names it: `@revoked` lines revoke a key for every host, so an unrelated one never turns an
unpinned host into a `mismatch`, while a revoked key is a `mismatch` for any host that presents it. When the inventory lists
fingerprints, every host key type the probe can name is offered: ed25519, ECDSA P-256, P-384 and P-521, and RSA. They
carry no type, so a known_hosts entry of another type must not narrow the choice. If the key the server picks is not
pinned, each other key type is asked for in turn before the hop is recorded as a mismatch.

A name with several addresses (up to four) has them raced inside the one timeout, each started 250 ms after the
previous one, as `connect` does. A key that matches the pins wins at once. A mismatching key is recorded only when no
address matches. Every attempt ends by nine tenths of the timeout. A black-holed answer therefore cannot use up the
budget, nor outlast the probe and drop a mismatch that another answer returned. A stale record that points at another
host cannot hide the right one.

```powershell
# On each host, then merge every file on the host that plans
pcai-tb fabric discover --location home --out links-<host>.json
pcai-tb fabric routes --links links-a.json --links links-b.json --links links-c.json
```

A relay is offered only when a file shows the relay's cable to the target, and only the relay can probe that cable, so
run discovery on every host. The files hold addresses, fingerprints and host names: keep them in local state, not in
the repository. Exit codes: 0 written (down hops are data, not errors); 1 unreadable inventory or unwritable `--out`;
2 usage error or a host not in the inventory.

## Report: `pcai.fabric-routes/1`

```text
{ schema, origin, location,
  targets: [ { host, hostKeyAlias, selected (rank of the first viable route, or null),
               routes: [ { rank, class, via?, status, verified, reason?,
                           hops: [ { from, to, kind, address?, source } ] } ] } ],
  linkDrift: [ { a, b, issue } ] }
```

`source` is `inventory-route`, `peer-link` or `observed-link`. `linkDrift` lists USB4 links observed up but not declared
(`observed-not-declared`) and declared links observed down and never up (`declared-observed-down`): the inventory is out
of date in both cases.

Exit codes: 0 report printed; 1 unreadable inventory or observation file, or an inventory that fails
`pcai-tb inventory validate` (the ranking relies on its rules); 2 usage error (unknown option, host or
location). stdout carries only the JSON; diagnostics go to stderr.

## What comes next

- `pcai-tb connect --via <relay>`: a relay path class in the SSH connector, so the ranked relays are dialled with the
  same bounded timeouts and host-key pinning as direct paths, and `pcai-tb ssh-config` renders them from this graph.
- Rendering `--via <relay>` into `pcai-tb ssh-config` only for relays a discovery file shows working.
- Location detection by gateway MAC (`policy.location`) instead of `--location`.
