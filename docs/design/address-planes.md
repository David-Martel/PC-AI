# Address planes: IPv6 and IPv4 addressing for the USB4/Thunderbolt fabric

**Status:** proposed design, for review on agent-bus thread `address-planes` and in the pull request that adds it.
Nothing here is implemented yet; each section says which slice would implement it.
**Owner request:** 2026-12-14. Make the fabric's prefix coexist with router-assigned IPv6 (RA and DHCPv6), with a
Tailscale/Headscale IPv6 plane and with UniFi, let PC-AI, headscale-ops and UniFi share a host without depending on each
other, and keep PC-AI working with no router or DHCP server at all (two isolated laptops, or a USB4 hub mesh).
**Supersedes:** the addressing parts of [the namespace design](usb4-sfp-namespace-vnv-design.md) (its Decision 1).
That file keeps the V&V traceability and the topology; this one owns addressing. Do not keep two plans.

## Contents

1. [Findings: what the code does today](#1-findings-what-the-code-does-today)
2. [Planes and owners](#2-planes-and-owners)
3. [Conflict matrix](#3-conflict-matrix)
4. [Addressing tiers](#4-addressing-tiers)
5. [IPv4 pool](#5-ipv4-pool)
6. [Windows and Linux, side by side](#6-windows-and-linux-side-by-side)
7. [Router-less operation](#7-router-less-operation)
8. [Address-claims file](#8-address-claims-file)
9. [Guards and the test that enforces each](#9-guards-and-the-test-that-enforces-each)
10. [Migration](#10-migration)
11. [Security](#11-security)
12. [Slices](#12-slices)
13. [Open questions](#13-open-questions)

## 1. Findings: what the code does today

Every claim below was read from the tree at the commit this document was written against; re-check before relying on it.

| # | Finding | Evidence |
| --- | --- | --- |
| F1 | Two derivations of fabric addresses coexist. The **legacy** path derives a `/128` ULA and a link-local from a SHA-256 of the *host name* under a fixed built-in prefix, plus a `/30` from a SHA-256 of the sorted host-name pair. The **enrolled** path derives a per-edge `/64` from the sorted *controller UUIDs* inside an operator-approved `/48`, with node UUIDs for the host part. | `identity.rs` (`compute_deterministic_node_hextets`, `compute_commutative_pairwise_ipv4`), `edge_policy.rs` (`pair_hash`, `derive_edge`) |
| F2 | The built-in prefix `fd00:7462:7032` spells ASCII `tbp2`. It is a valid ULA but not RFC 4193 random, and it is identical in every install. Two fabrics that ever meet (a tailnet route, a site-to-site link, another user of the tool) collide, and the same host name always yields the same address. | `DEFAULT_ULA_PREFIX` in `identity.rs`; the PowerShell copies in `Get-PcaiOwnedUlaPrefix.ps1` and `Endpoint-Helpers.ps1` |
| F3 | The host part is a hash of the host name, so anyone who sees an address can test guesses for the name. | `compute_deterministic_node_hextets` |
| F4 | The IPv4 pool `172.31.240.0/20` is hard-coded. `pairwiseIpv4Pool` and `deterministicUlaSubnet` are parsed into `PeerRegistryFile` and never read. Slot choice is `hash % 1022 + 1`, so a 1,022-slot space has birthday collisions that only the registry overlap check catches. | `compute_commutative_pairwise_ipv4`; grep shows the two fields only in the struct and in a test constructor |
| F5 | Route ownership for withdrawal is decided by string prefix: `starts_with("172.31.24")` and `starts_with("172.31.25")`. These also match `172.31.24.0/24` and `172.31.25.0/24`, which are outside `172.31.240.0/20`, so a route there is treated as PC-AI's own. Fixed in S1. | `is_protected_default_or_non_owned_route_in` in `lifecycle.rs` |
| F6 | Windows addresses are `/128` with on-link `/128` peer routes; Linux enrolled profiles require a `/64`. Windows therefore claims no on-link prefix; Linux does. | `configure.rs` (`{ula}/128`, `{peer_ula}/128 -> ifIndex`), `nm_edge.rs` (`validate_profile`) |
| F7 | Linux enrolled profiles already forbid what the owner worried about: IPv6 method `manual`, IPv4 disabled, `never-default`, no routes, gateways, routing rules or DNS. No router advertisement is sent and no default route is installed there, and `validate_profile` has tests. Windows has no equivalent test: nothing asserts that a Windows plan never contains a default route or enables advertising. | `nm_edge.rs` tests `strict_profile_settings_reject_drift`, `refuses_routes_controller_and_secondary_profiles` |
| F8 | Windows never reads the Thunderbolt/USB4 device UUID. `xdomain_peer_unique_id` is always `None` on Windows; the root router is recorded as a PnP instance path, not as the UUID Linux reads from sysfs. The enrolled path needs those UUIDs, so it is Linux-first today. | `platform/windows.rs`, `fabric_plan.rs` (`root_router_id`), `platform/linux.rs`, `edge_observer.rs` |
| F9 | `route-plan` multi-hop is IPv4 only; IPv6 forwarding is never enabled by PC-AI. | [multi-hop routing](../usb4/multi-hop-routing.md) |
| F10 | A transparent-bridge USB4 link (the MS01 switch namespace) is part of the LAN's layer-2 segment, so the router's RA and DHCPv6 *do* reach it. A routed point-to-point link has no router. The registry already distinguishes the two by `linkIntent`. | `identity.rs` (`transparent-bridge` checks); [namespace design](usb4-sfp-namespace-vnv-design.md) |

Placeholders. IPv6 has no documentation ULA: RFC 4193 reserves none, and `2001:db8::/32` and `3fff::/20`
([RFC 9637](https://www.rfc-editor.org/rfc/rfc9637)) are global ranges, so the ULA validators reject them. This
repository therefore uses `fd00:db8::/32` as a **scrub label** for site ULA values in parsed files. It is a syntactically
valid ULA, **not** a reserved range and **not** random; the old design file called `fd00:db8:1::/48` "an RFC 4193 random
/48", which it is not. Guard G8 makes the label unusable on a live adapter. Prose in this file uses symbolic names such as
`<fabric-ula>/48`, `203.0.113.0/30` and `192.0.2.0/24`.

## 2. Planes and owners

A **plane** is an address space with one owner. A tool configures only its own plane, reads others, and refuses to
overlap them. No plane depends on another tool being installed.

```mermaid
flowchart LR
    subgraph LAN["LAN plane - owner: UniFi router (RA, DHCPv6, delegated prefix) and the unifi toolset"]
        L1["global /64 per VLAN (SLAAC + DHCPv6)"]
        L2["site ULA /48, one /64 per VLAN (unifi ensure_ula pattern)"]
        L3["IPv4 DHCP scopes"]
    end
    subgraph TAIL["Tailnet plane - owner: Headscale / headscale-ops"]
        T1["fd7a:115c:a1e0::/48 and 100.64.0.0/10"]
        T2["subnet routes only through route-policy ceiling"]
    end
    subgraph FAB["USB4 fabric plane - owner: PC-AI (pcai-tb)"]
        F0["Tier 0: link-local, always on"]
        F1["Tier 1: per-link derived ULA /48"]
        F2["Tier 2: per-fabric random ULA /48"]
        F4["IPv4 /30 pool (registry parameter)"]
    end
    subgraph LOCAL["Host-local planes - owner: the OS or the runtime"]
        D1["Docker/WSL/Hyper-V NAT pools, Docker ULAs"]
        D2["Teredo, 6to4, mDNS"]
    end
    CL["address-planes claims files (optional, deny-only)"]
    LAN -. read only .-> CL
    TAIL -. read only .-> CL
    FAB -. read only .-> CL
    LOCAL -. live routing table is always read .-> CL
```

| Plane | Owner and source of truth | Prefixes (public values only) | May PC-AI write it? |
| --- | --- | --- | --- |
| LAN | The UniFi router and the `unifi` repository (its `IPv6/configure_ula_addresses.txt` assigns a site ULA `/48` with one `/64` per bridge; the router advertises delegated global `/64`s and a ULA by RA and answers DHCPv6) | Router- and ISP-assigned; not fixed | Never. PC-AI reads the live on-link prefixes. |
| Tailnet | Headscale and the `headscale-ops` repository | `fd7a:115c:a1e0::/48`, `100.64.0.0/10`, the one subnet route its policy allows | Never |
| USB4 fabric | PC-AI | Tiers 0 to 2 and the IPv4 pool below | Yes, only inside what its registry or journal owns |
| Host-local | Docker, WSL2, Hyper-V, Windows (Teredo) | Docker's default pools (see section 5), Docker-generated ULAs, `2001::/32` Teredo | Never |

The manual second ULA `/64` on a LAN adapter that the owner noted is a LAN-side canary plane. A search of the private
working trees for its real prefix found it in the sentinel-spark (formerly vigil-spark) network documents
(`docs/network/fleet-control-plane-proposal.md`, the `ms01-network-switch` work the namespace design cites) and in the local
MS01 network review, and **not** in `unifi`, `headscale-ops` or the PC-AI tree. So the MS01 switch tooling is its documented
owner; PC-AI only declares and inspects it (`ipamAllocations.bridgedLanCanaryUlaPrefix`, `pcai-tb vnv`). Which tool writes
it onto the adapter is still unconfirmed. See [OQ-1](#13-open-questions).

## 3. Conflict matrix

Rows are the plane that arrives second; columns are the plane already present. "Wins" means the packet takes that route.

| | LAN (RA, DHCPv6, ULA) | Tailnet | Docker, WSL, Hyper-V | Teredo and transition |
| --- | --- | --- | --- | --- |
| **Fabric IPv6 ULA** | No overlap if the fabric `/48` is random (F2 is the exception). Fabric routes are `/128`, so they win by longest prefix over any LAN `/64`. RFC 6724 ranks ULA (precedence 3) below IPv4 (35) and Teredo (5) in address sorting, so a name with both A and AAAA records tries IPv4 first; that is a preference, not a conflict. A **bridged** link brings RA/DHCPv6 onto the fabric adapter: PC-AI must not configure it (G7). | Disjoint unless the fabric prefix is `fd7a:115c:a1e0::/48`; guard G5 refuses it. Equal interface metrics (both 5 in the recorded configs) matter only for equal-length prefixes, which the design avoids; a distinct metric is kept as a tie-break (G4). | Docker generates its own ULA `/64` per daemon (observed on this host); random, so disjoint. Refuse it anyway (G5). | None. |
| **Fabric IPv4 `/30`** | The LAN uses RFC 1918 ranges; the fabric must stay out of every live on-link prefix (G5). | `100.64.0.0/10` is Tailscale's; the pool must not intersect it and the 100.100.100.100 resolver. | **Real conflict.** Docker's default pools cover `172.17.0.0/16` to `172.31.255.255` and `192.168.0.0/16`; the current pool `172.31.240.0/20` is inside them. See section 5. | None. |
| **Fabric link-local** | Never conflicts: link-local is per link. It needs the zone (interface) on every connect; see [dual-stack](../networking/dual-stack.md). | None. | None. | None. |
| **LAN RA/DHCPv6 on a routed fabric link** | Only if the link is bridged (F10) or a peer misbehaves (a Linux peer with NetworkManager `shared`, or `radvd`). Defence: routed links accept no RA and run no DHCP client (G1). | n/a | n/a | n/a |
| **Fabric default route** | A default route on the fabric adapter would out-compete the LAN's. Refused (G2). | Tailnet exit nodes are off by policy (`forbidden_advertised_prefixes` holds `0.0.0.0/0` and `::/0`). | n/a | n/a |
| **IPv6 forwarding on a transit host** | Linux ignores RAs on an interface when forwarding is enabled unless `accept_ra` is 2, so turning on IPv6 forwarding for a future IPv6 transit role breaks SLAAC on the host's LAN adapter. PC-AI enables none today (F9); the future role must set `accept_ra=2` on non-fabric interfaces (G9). | n/a | n/a | n/a |
| **Mixed MTU on a transit host** | The fabric runs a large MTU; the LAN does not. IPv6 never fragments in flight, so ICMPv6 Packet Too Big must pass the host firewall or bulk IPv6 across the transit host silently stalls (RFC 8200 section 4.5). Not an issue for directly cabled pairs. | n/a | n/a | n/a |

Two further facts the matrix depends on:

* **DHCPv6/RA is safe only while PC-AI never sends an RA and never installs a default route and the adapter accepts none.**
  Linux enrolled profiles enforce the first two (F7). Windows does not yet, and no test covers either platform's
  acceptance side. That is the S1 gap.
* **headscale-ops would reject any fabric route today.** Its validator requires every advertised route to be a subnet of
  an allowed parent, and the only allowed parent is the home LAN `/24` (`inventory/route-policy.yml`,
  `src/headscale_ops/checks/routes.py`, reached by `tools/route-policy/validate_routes.py`). Advertising a fabric prefix
  would be an explicit ceiling change in that repository, off by default, and nothing in this design asks for it.

## 4. Addressing tiers

Every fabric link gets the lowest tier that the two ends can both establish. A higher tier adds to the lower one; it never
removes it, so a failed adoption leaves the link working.

### Tier 0: link-local (no router, no DHCP, no registry, no PC-AI on the far end)

* IPv6 `fe80::/64` on every link, always on. Windows and Linux both create it. Every connect carries the interface zone.
* Optional IPv4 `169.254.0.0/16` (Windows APIPA when DHCP is enabled and no server answers; NetworkManager
  `ipv4.method link-local` on Linux). Not routable by design (RFC 3927), so it never transits and is off by default
  wherever the host has other 169.254 users.
* The extra deterministic link-local `fe80::d700:<hash>` that `configure.rs` adds on top of the automatic one is a
  host-name hash (F3). Tier 0 keeps the automatic address; the extra one moves to an RFC 7217 value in S2.

### Tier 1: a per-link ULA, derived from both ends' IDs (never-met pairs)

* Input: the two **node IDs**, sorted. Output: a ULA `/48` `fd` + the first 40 bits of
  `SHA-256("pcai.usb4.link-ula/v2" 0x00 low-id 0x00 high-id)`, with the link using subnet `0` of it and the lower ID taking
  `::1`, the higher `::2`. This is the RFC 4193 Global ID (40 bits) used as a pair-unique prefix. It is deterministic, which
  RFC 4193 permits as long as the value is pseudo-random per pair; two different pairs collide with probability 2^-40.
* Why not the proposal's "one `/64` per link inside one shared `/48`": the existing enrolled path does exactly that with a
  16-bit subnet field and fails closed on a collision (`actual_hash_subnet_collision_fails_closed` demonstrates one in
  65,537 candidates). A shared `/48` needs a prior agreement on that `/48`, which never-met pairs do not have. A pair-derived
  `/48` needs none.
* Installed as `/128` host addresses with an on-link `/128` route to the peer (what Windows does today, F6), not as an
  on-link `/64`. The `/48` and `/64` are *claimed* (for overlap checks and claims files) but never installed as routes.
  Linux profiles move from `/64` to `/128` in S2 or this stays asymmetric; see [OQ-6](#13-open-questions).
* **Stable node ID.** This is the tightest constraint, and it is not solved for Windows (F8). Preference order, first
  available wins, and the chosen source is recorded on the link:
  1. **Controller (root router) UUID observed from both ends.** Linux reads local and remote `unique_id` from sysfs and
     the two ends agree without exchanging anything, because each end's remote UUID is the other's local one. It is
     hardware-bound, so it survives an OS reinstall. Windows cannot read it today (F8); S2 starts with a spike to find the
     PnP property that carries it (candidates: properties of the `USB4Device`, `USB4HostRouter` and `USB4NET` devices). The
     spike must **cross-verify** a candidate against the UUID a live Linux peer reads from sysfs before it is promoted:
     `DEVPKEY_Device_ContainerId` is a Windows-generated GUID, not the wire-level XDomain `unique_id`. Until then a
     Linux-to-Windows pair cannot use this source on the Windows end.
  2. **Enrolled `node_id`**: the random UUID that the enrolled policy already holds per node (`EdgePolicy.node_id`), the
     same on Windows and Linux. It must reach the other end: by enrollment, or by the exchange below.
  3. **One exchange over Tier 0, authenticated.** Each end reports a salted, app-specific node ID,
     `HMAC-SHA-256(machine-id or MachineGuid, "pcai.usb4.node-id/v2")`, never the raw machine ID (systemd's `machine-id(5)`
     asks that it not be exposed). It travels over an **authenticated SSH exec** on the link-local address
     (`ssh -o BatchMode=yes fe80::...%<if> pcai-tb identity --json`): no new listener, host key verified, and it needs
     existing SSH access. It does **not** ride the SSH version banner: the banner is unauthenticated and pre-key-exchange,
     RFC 4253 limits it to 255 bytes, and Windows OpenSSH cannot cleanly customise it. A pair with no SSH access, and no
     readable controller UUID or enrolled ID, stays at Tier 0.
  4. **Host name** (today's behaviour) only for links that already exist, marked `legacy`; never chosen for a new link.
  A reinstall changes sources 2 and 3 (new machine ID) but not source 1; every source change is a re-derivation, handled
  as a migration with the dual-prefix journal (section 10).
* Parallel edges between the same two hosts report the same peer UUID (recorded in
  [multi-edge reconciliation](../usb4-multiedge-reconciliation.md)), so the *edge* is keyed by the controller-UUID pair when
  source 1 exists, and by `(node pair, local interface identity)` otherwise. The node ID alone must never name an edge.

### Tier 2: one random `/48` per fabric (registry-backed, multi-hop, multi-link)

* The fabric `/48` is generated **once**, by an explicit `pcai-tb fabric init` (never automatically), from the OS CSPRNG
  with `fd` and 40 random bits, and stored in the peer registry with a `fabricId` (random 128-bit) and a generation counter.
  It replaces the shared, non-random built-in `/48` (F2). The fixed default stays only as the legacy recognition value.
* The fabric `/48` is **separate from the LAN's site `/48`**. The earlier decision carved the routed point-to-point subnet
  and the bridged LAN canary `/64` out of one site `/48`; that makes every site-wide overlap check ambiguous (the fabric
  would be "overlapping" the LAN's own prefix) and lets a LAN-side renumbering reach the fabric. Cutover moves the fabric
  out; the canary stays with the LAN tooling.
* Per-edge addresses follow the enrolled derivation (`edge_policy::derive_edge`: sorted controller UUIDs to a 16-bit
  subnet, node ID to the host part), kept fail-closed on subnet collision. Subnet `0000` is reserved for node addresses;
  edge subnets are `0001`-`ffff`.
* Node address: a `/128` in subnet `0000` with an RFC 7217 stable-privacy host part, `H(fabric prefix, node secret, link
  class)`, where the node secret is a per-install random value that never leaves the host. It replaces the host-name hash
  (F3), is the same on every link of the node, and is the address services and `route-plan` use.
* **Tier 2 coexists with Tier 1.** The per-link Tier 1 addresses stay until both ends have confirmed the Tier 2 address;
  they are the bootstrap and fallback.
* **Adoption** of a fabric by a joining node happens only over a session **authenticated by a pinned SSH host key (or
  another credential the joiner already trusts)**. An enrolled controller or node UUID only narrows *which* peer may offer;
  it is an identifier a peer can present, never a substitute for the credential. A rogue neighbour that offers a `/48` is
  ignored. The user then confirms the *fabric* by comparing a short fingerprint of `fabricId` on both machines; that human
  check confirms what is offered, not who sent it. Without both, the node stays at Tier 1.
* **Two founders that meet** (a hub joins two pre-existing fabrics): the fabric with the lexically lower `fabricId` wins.
  Clocks are not consulted, because laptops that have never synced disagree. The loser renumbers through the dual-prefix
  journal; it is never automatic while a link is carrying work, and `pcai-tb` reports the conflict instead.

### Which tier a link role gets

| Link role (`linkIntent`) | Tier 0 | Tier 1 | Tier 2 | Notes |
| --- | --- | --- | --- | --- |
| `routed-p2p` (default) | yes | yes | if the node has a fabric | PC-AI owns the link; no RA, no DHCP, no default route (G1, G2) |
| `transparent-bridge` (MS01 switch namespace) | yes | no | no | Part of the LAN segment; LAN plane owns addressing; PC-AI observes only |

## 5. IPv4 pool

The pool is a **registry parameter** (`pairwiseIpv4Pool`, which exists and is ignored today, F4), chosen at `fabric init`
by scanning the host and then handed to adopting nodes with the fabric. A built-in default exists only for never-met
pairs and for legacy recognition.

Facts that bound the choice:

| Range | Who uses it | Verdict as a fabric pool |
| --- | --- | --- |
| `172.17.0.0/16` to `172.31.0.0/16` | Docker's default local pools: `172.17.0.0/16`, `172.18.0.0/16`, `172.19.0.0/16`, `172.20.0.0/14`, `172.24.0.0/14`, `172.28.0.0/14`, each split into `/16` networks, then `192.168.0.0/16` split into `/20`s (moby `daemon/libnetwork/ipamutils/utils.go`, [permalink](https://github.com/moby/moby/blob/master/daemon/libnetwork/ipamutils/utils.go)). Also the AWS default VPC `172.31.0.0/16`. | Avoid. The current `172.31.240.0/20` is inside it. |
| `10.0.0.0/8` | Docker's global-scope pool (swarm overlays, `/24`s) and most LANs and VLANs. | Avoid. |
| `100.64.0.0/10` | Tailscale; carrier-grade NAT. | Never. |
| `192.168.0.0/16` | Home routers, hotspots, Docker's last pool. | Avoid. |
| `169.254.0.0/16` | Link-local (Tier 0 only); routers must not forward it. | Not for routed `/30`s. |
| `198.18.0.0/15` | RFC 2544 and RFC 6890 benchmarking (not forwardable); some firewalls and bogon filters drop it, and proxy and DNS tools (Clash, Mihomo, sing-box, WARP in fake-IP mode) claim it. | Candidate only after a live probe; not assumed clean. |

Docker's own protection is partial. Its address allocator skips a candidate that overlaps an *on-link* route or interface
address **present at allocation time** (`daemon/libnetwork/netutils/utils_linux.go`), and its comment says other
overlaps are the operator's job. So a Docker network created while a USB4 link is unplugged, or created for a *transit*
`/30` that is reached through a gateway rather than on-link, can take the fabric's range, and the link then comes back into
a conflict. Docker allocates the `172.31` pool last (the order is above), so the risk grows with the number of networks. Measured
(this host by the design author; the other two by the gemini review, not re-measured): this host has two user networks
in the first Docker pools; MS01 configures its Docker address space outside `172.x` (in `10.0.0.0/8`); the NUC's WSL CI
distribution holds four sequential `/16`s from the start of the default pools, far below `172.31`. So the conflict is
**latent, not live**: nothing is at `172.31` yet, which is why a warning on the pool and a refusal on a live overlap is the
right strength ([OQ-3](#13-open-questions)). The NUC case matters beyond the pool: a Docker daemon in a WSL2 or Hyper-V NAT
distribution allocates networks that Windows `Get-NetRoute` never sees, so a Windows-side check must also read the
`vEthernet (WSL)` and `vEthernet (Default Switch)` adapters (often a `/20` in `172.17` to `172.31`), and a claims writer
inside the distribution closes the rest of the gap (section 8).

Proposal:

* **Existing installs keep `172.31.240.0/20`** and recognise it as PC-AI's; nothing renumbers silently.
* **New fabrics have no built-in pool.** `fabric init` probes the live routing table, interface addresses (including the
  WSL and Hyper-V adapters), the Docker daemon's configured and default pools, Tailscale's `100.64.0.0/10`, known
  fake-IP ranges and every claims file (G5), then picks the first free `/20` from an ordered candidate list. `198.18.0.0/15`
  is a candidate only if the probe finds it unused and bogon-safe. The result is stored; it is not recomputed on another
  host, because the answer depends on local state.
* **Never-met pairs** get Tier 0 and Tier 1 IPv6 only. A routed IPv4 `/30` needs a registry (an agreed pool); without one
  the derived `/30` is limited to legacy links.
* A changed built-in default is a migration (section 10), not a silent change.
* The slot hash `% 1022 + 1` is replaced by a hash with the collision handled by the same fail-closed rule as the IPv6
  subnet (`ipv4_cidr_overlaps` already exists in `identity.rs`).

## 6. Windows and Linux, side by side

How each tier is configured, read and probed on each platform, and how the two attach today.

| Concern | Windows (laptops) | Linux (MS01 and other hosts) |
| --- | --- | --- |
| How the host attaches today | `pcai-tb register` and `configure` apply the legacy path (F1) by `netsh`: link-local `/64`, local ULA `/128`, on-link peer `/128` routes, optional pairwise `/30`, interface metric, MTU. | The enrolled path: `pcai-usb4-agent` observes thunderbolt-net interfaces from sysfs, renders a NetworkManager profile (or a networkd profile) bound to the enrolled edge, and activates only an *adopted* profile. See [enrolled networking](../usb4/enrolled-observer.md). |
| Tier 0 | Automatic. Set `RouterDiscovery`, `ManagedAddressConfiguration` and `OtherStatefulConfiguration` to `Disabled` and DHCP off on routed links (S2; `Set-NetIPInterface`), because Windows accepts RAs by default; a forwarding transit host also needs `Advertising Disabled`. Keep fabric addresses out of LAN DNS (`Set-DnsClient -RegisterThisConnectionsAddress $false`) and evaluate `-SkipAsSource` so they are not picked as the source for LAN destinations (S2 spike). | Automatic link-local. NetworkManager `ipv6.method manual` keeps the address set to what the profile holds. Do not rely on the method: set `accept_ra=0` (networkd `IPv6AcceptRA=no`) explicitly and read it back, with a test (G1). |
| Tier 1 and Tier 2 addresses | `netsh interface ipv6 add address` as `/128`, plus `/128` on-link peer routes; same actions as today with the new derivation. | Profile `ipv6.addresses` and routes through the adopted profile, or `ip -6 addr` / `ip -6 route` with an explicit `metric` as `configure.rs` does. `/128` after S2 (OQ-6). |
| Route metric | `netsh interface ipv6 set interface ... metric=`; effective metric is route plus interface metric. | `ip -6 route ... metric N`, or NM `ipv6.route-metric`. |
| Stable ID source | Controller UUID: not readable today (F8; S2 spike). `MachineGuid` (`HKLM\SOFTWARE\Microsoft\Cryptography`) is the input to the exchanged node ID. | Controller UUID from `/sys/bus/thunderbolt/devices/*/unique_id` (local) and the XDomain parent (remote). `/etc/machine-id` is the input to the exchanged node ID. |
| Peer discovery | `pcai-tb` peer probe over the interface's link-local address (SSH banner handshake, zone-scoped) and the neighbour cache (`MSFT_NetNeighbor`). | The same probe; udev enrollment rule triggers it on re-enumeration. |
| Transit | IPv4 forwarding per interface when an owned transit role is approved. | Same; IPv6 forwarding needs G9. |
| Rollback | Journal of exactly what was installed, removed only on exact preimage match. | Same journal; NM profile adopted, not created. |

Router-less attachment on each OS: two Windows laptops with a USB4 cable get a USB4NET adapter on each side (Microsoft's
[USB4 interdomain networking](https://learn.microsoft.com/windows-hardware/design/component-guidelines/usb4-interdomain-connections));
Linux uses the `thunderbolt-net` driver, one network interface per XDomain peer. A Linux-to-Windows pair works the same way.

## 7. Router-less operation

* **Isolated pair** (two laptops, one cable, no router): both ends have only Tier 0. They reach each other by
  `fe80::...%<interface>` immediately. When PC-AI runs on both, they exchange node IDs over that address (Tier 1, source 3,
  or source 1 when both can read controller UUIDs) and install the derived pair addresses. No DHCP server, no router, no
  registry, no clock.
* **Hub mesh** (three or more hosts through a USB4 hub): a USB4 router tree is **not** one Ethernet broadcast segment
  ([fabric deployment](../usb4/fabric-deployment.md)), so each host pair is its own link with its own interface and its own
  Tier 1 prefix. Linux creates one thunderbolt-net interface per XDomain peer; **how many adapters Windows creates for hub
  peers is unverified here** and must be tested on hardware (OQ-4). Reaching a host that is not directly cabled needs a
  route through a transit host, which needs a registry, the IPv4 `/30` plan and an approved transit role; IPv6 transit does
  not exist yet (F9).
* **Adding a third host to an isolated pair**: the pair keeps its Tier 1 addresses. The new host forms Tier 1 with each
  neighbour it can see. A fabric (Tier 2) appears only when someone runs `fabric init` and the others adopt it.
* **No claims file, no registry, no peer** is a supported state; every check that cannot read an input reports "unknown"
  and falls back to the live routing table, never to "allowed".

## 8. Address-claims file

An optional, advisory declaration, so toolsets that share a host can avoid each other without a runtime dependency.

* **One file per tool**, written only by that tool: `%ProgramData%\address-planes\<tool>.claims.json` on Windows and
  `/etc/address-planes/<tool>.claims.json` on Linux. A tool reads every other file it finds and **always** reads the live
  routing table; the live table is the truth, the files only name intent and owner.
* **Deny-only.** A claim can make a reader *refuse* an overlapping allocation or warn. It can never widen what a tool does,
  install a route, or turn a refusal into an allowance. Missing, unreadable, expired or malformed files are ignored with a
  warning; they never block a tool, and never grant permission.
* **Permissions.** The directory is created by an installer, not by a reader. Windows: ACL inherited-off, `SYSTEM` and
  `Administrators` full control, `Users` read; a reader that finds a different owner or a writable-by-Users ACL ignores the
  file and warns (the default `%ProgramData%` ACL lets any user create subdirectories, so the ACL must be set explicitly).
  Linux: directory `root:root 0755`, files `root:root 0644`; a reader ignores files not owned by root.
* **Contents**: tool and version, a `generation` counter with a `writerInstanceId`, an optional `hostId`, `generatedAt` and
  `expiresAt`, and a list of planes. `generation` is only compared within one `writerInstanceId`, so a legitimate reinstall
  that restarts the counter at 1 (new writer instance) is not mistaken for a rollback. `hostId` is a salted hash of the
  machine ID (never the raw one); a file whose `hostId` does not match the reader's host, such as one copied from another
  machine, is ignored with a warning. Each plane
  has an `id`, a `role` (`owner` or `observer`), an address `family`, a `prefix`, a `scope` (`link`, `node`, `fabric`,
  `site`, `tailnet`), an optional `interface`, route `metric`, and `advertises` (prefixes the tool exports to others; PC-AI
  exports none). Draft schema: [address-plane-claims.schema.json](address-plane-claims.schema.json).
* **Virtual machines.** A claims reader on Windows cannot see networks that a Docker daemon creates inside a WSL2 or
  Hyper-V distribution. It reads the `vEthernet` adapters; a writer inside the distribution may publish its own claims file,
  which the Windows reader sees only through a shared path the owner chooses. Neither is required.
* **Where the schema lives.** One home, vendored by pin elsewhere. This proposal puts the draft here while it is reviewed
  and moves it at S3 to whichever repository the reviewers prefer ([OQ-5](#13-open-questions)); each tool vendors the pinned
  copy and tests against it, so there is no import-time dependency between repositories.
* **Optional consumers.**
  * headscale-ops may read PC-AI's claims and add them to its **forbidden** list when it validates advertised routes. That
    is the safe direction. Allowing a fabric subnet remains an explicit, reviewed ceiling change in its own policy.
  * The `unifi` toolset may read them before assigning DHCP scopes or ULA `/64`s, to avoid the fabric pool.
  * Neither is an obligation. PC-AI's `pcai-tb` JSON output stays the other read path for a toolset that prefers it.

## 9. Guards and the test that enforces each

A guard without a test that can fail is not a guard. "Exists" means a test in the tree today; "S1" or later means planned
and **not** yet present.

| ID | Guard | Why it exists | Enforcing test | Status |
| --- | --- | --- | --- | --- |
| G1 | A routed fabric link sends no router advertisement, runs no DHCP or DHCPv6 client and accepts no RA. Linux: IPv6 method `manual`, never `shared`. Windows: `Advertising Disabled`, `RouterDiscovery`, `ManagedAddressConfiguration` and `OtherStatefulConfiguration` `Disabled`, DHCP off. Linux also sets `accept_ra=0` explicitly and reads it back. | A second RA source on the LAN or a rogue RA on the fabric changes every host's default route. | Linux: `nm_edge` `strict_profile_settings_reject_drift`. Windows plan contract test that no action category enables advertising or router discovery (new). Acceptance side on both platforms (new). | Linux exists; Windows and acceptance S1/S2 |
| G2 | No default route is ever installed by PC-AI. | A default on the fabric adapter out-competes the LAN's. | Linux: `refuses_routes_controller_and_secondary_profiles`. Windows and `route-plan`: every planned route has prefix length at least `/128` (IPv6) or `/30` (IPv4), which also excludes split defaults (`0.0.0.0/1` with `128.0.0.0/1`, `::/1` with `8000::/1`) and PowerShell enum or abbreviated spellings of the same actions (new). | Linux exists; plan test S1 |
| G3 | Installed routes are more specific than any other plane's. | Longest-prefix match is the real arbiter between planes; metrics are not. | Same plan test as G2 plus a fixture that adds a LAN `/64` and a tailnet `/48` and asserts the plan's routes are longer than both (new). | S1 |
| G4 | The fabric's effective metric is **strictly lower** (preferred) than a live Tailscale interface's, where effective is interface plus route metric on Windows, unless a reviewed policy says otherwise. | A merely different metric would let a worse one lose every tie to Tailscale; equal ones make a tie depend on enumeration order. Longest-prefix match still decides first. | Fixture with a Tailscale-like adapter at metric 5: equal and higher choices are rejected, a lower one accepted (new). | S1 |
| G5 | Refuse any prefix that overlaps the tailnet `/48` and `100.64.0.0/10`, a router-assigned or on-link prefix, a live Docker network, Docker's default or configured pools (warn for pools, refuse for live networks), a live route in **any** routing table (Linux policy tables such as Tailscale's, not only `main`; the IPv6 `default` is `::/0`) **except default routes**, or another tool's claim. Defaults (`0.0.0.0/0`, `::/0` and split-default halves) cover every prefix, so they are fallback routing and not address ownership; counting them would refuse every candidate on an ordinary router-connected host. G2 governs what PC-AI itself installs. The per-interface `fe80::/64` and the multicast ranges are excluded for the same reason. The check runs at the granularity of the planned prefixes, not the site `/48`, and the owned set is every fabric adapter on the host, not only the one being configured; otherwise a second USB4 adapter or the LAN canary `/64` under the same site prefix is refused as a conflict. | Overlap is how two planes silently collide, and a check that is too coarse refuses the host's own links. | Parameterised refusal cases, each with a **positive control** that a non-overlapping prefix is accepted, including on a host that holds an ordinary IPv4 and IPv6 default route, so the check cannot pass vacuously (new). Builds on `ipv4_cidr_overlaps` / `ipv6_cidr_overlaps` (exist). | S1 |
| G6 | Ownership decisions use parsed CIDR containment, never a string prefix. | F5. | Table test with `172.31.24.0/24`, `172.31.25.0/24` (not owned) and `172.31.240.0/30` (owned) (new). | S1 |
| G7 | A `transparent-bridge` link is observed, never addressed. | The LAN plane owns it. | Registry test that a bridge link produces no address, route or RA action (new). | S1 |
| G8 | The scrub label space `fd00:db8::/32` is refused on a live adapter. | An example config copied verbatim must not configure a live host with a non-random prefix. | Apply-path test that the label prefix is rejected without the test override, accepted with it (new). | S1 |
| G9 | Any future IPv6 transit role sets `accept_ra=2` on non-fabric interfaces and records the prior value, and permits ICMPv6 Packet Too Big (type 2) on the host firewall. | Linux drops RAs on a forwarding host otherwise (section 3); IPv6 routers never fragment, so a transit hop between the fabric MTU (62,000 in the registry) and a 1,500 or 9,000 byte LAN black-holes bulk traffic if Packet Too Big is filtered. | Plan test for the transit role (new, with that role). | later |
| G10 | Fabric adoption comes only over a credential-authenticated session (pinned host key), never on an enrolled UUID alone, and with a confirmed fingerprint. | A rogue neighbour must not hand out a `/48`. | Negative controls: an unauthenticated offer, and an offer from a peer whose enrolled UUID matches but whose host key is unpinned, are both ignored and the node stays at Tier 1 (new). | S2 |
| G11 | Claims files are deny-only and ACL-checked. | A forged or world-writable file must not widen anything. | A writable-by-Users file is ignored with a warning; no file content ever turns a refusal into an allowance (new). | S3 |
| G12 | Tests run on a non-default prefix, plus exactly one test pins the default. | Tests that use the built-in default pass whatever the default is, so a change to it goes unnoticed. | The existing `DEFAULT_ULA_PREFIX` unit tests become the single pin; all others read a `TEST_` constant from the label space (new). | S1 |
| G13 | Fabric adapters do not register their addresses in DNS and are not chosen as the source for LAN destinations. | Stale fabric addresses in LAN DNS send other hosts to a link-scoped address. | Windows plan test that the DNS-registration action is present and that no other adapter's setting changes (new). | S2 |

## 10. Migration

* **Dual prefix.** During S4 a node recognises both the legacy prefix and the new fabric `/48` as PC-AI-owned. Ownership
  for withdrawal moves from prefix matching (the lifecycle code treats any `/128` in the registry's `/48` as its own) to the
  **journal**: a route is withdrawable only if the journal says PC-AI installed it. With per-pair Tier 1 prefixes there is
  no single `/48` to match, so this change is required, not optional.
* **Order.** Add the new address next to the old, verify reachability on the new one from both ends, move the registry and
  SSH aliases, then withdraw the old address on both ends. A half-migrated pair keeps working on the old address.
* **Rollback.** Every step journals its preimage; rollback restores the old addresses and removes only what the journal
  installed. The legacy pool and prefix stay recognised until every peer has moved.
* **Schedule.** The owner schedules the cutover. Nothing here renumbers a live link by itself.
* **History.** Earlier commits contain the real values this change removes from the working tree. Rewriting history is a
  separate owner decision ([OQ-2](#13-open-questions)); this design does not do it.

## 11. Security

* **Addresses locate; they do not authenticate.** SSH host-key pinning and enrolled UUIDs decide identity, as in
  [dual-stack](../networking/dual-stack.md). A derived address proves nothing about who answers.
* **Controller UUIDs are not authentication.** A device can present any UUID; an enrolled UUID narrows what is accepted and
  is never the sole reason to trust a peer.
* **Spoofed claims file.** Deny-only semantics bound the damage to a refused allocation (a nuisance, visible in the
  warning), never a route injection. The ACL and owner checks make planting one require administrator rights.
* **Rogue neighbour offering a `/48`.** Ignored unless the offer comes from an authenticated peer and the user confirmed the
  fingerprint (G10). The fabric `/48` is not a secret; it is a namespace, and holding it grants nothing.
* **Hostname leakage.** Host-name hashes in addresses (F3) are replaced by RFC 7217 values keyed with a per-install secret.
* **Exchange.** Only a salted, app-specific hash of the machine ID leaves a host; the raw machine ID and the node secret
  never do.

## 12. Slices

Each slice is one concern and one pull request; each states what it must not touch. S1 is claimed by a separate agent on
branch `claude/address-planes-s1`; this section is its definition, and a change to it is posted on the thread.

| Slice | Scope | Must not | Exit |
| --- | --- | --- | --- |
| **S0** | This design and the claims schema draft. Scrub the real addresses from the old design file. | Change code or other docs. | Reviewed on the bus thread. |
| **S1** | Scrub real fleet values from tests, fixtures and docs; non-default test prefix with one pin test (G12); guards G1 to G8 with tests and positive controls; make the `/30` pool a consumed registry parameter with a Docker-pool warning (F4); fix F5; make `Endpoint-Helpers.ps1` use the validated `Get-PcaiOwnedUlaPrefix` path; mirror the guards in Pester. | Add tiers, change a default, extend the host-name derivation (F1). | Failing-before and passing-after shown for each guard. |
| **S2** | Converge the two derivations (F1): Tier 1 and Tier 2 through one function; node-ID sources including the Windows controller-UUID spike (F8); RFC 7217 host parts; `fabric init` and authenticated adoption (G10); Linux `/128`; `RouterDiscovery`/DHCP off on Windows; journal-based ownership; a cross-OS check that a `/128` with an on-link `/128` peer route resolves neighbours in Windows to Windows and Windows to Linux pairs (bare on-link route against a `via fe80::` next hop). | Renumber a live link. | Dual-prefix run on two disposable hosts, one Windows and one Linux. |
| **S3** | Claims schema and reader/writer in Rust; ACL checks (G11); optional headscale-ops deny-list and `unifi` readers behind their own reviews. | Make any tool require another. | Reader refuses a forged file; absence is not an error. |
| **S4** | Cutover and a new built-in pool default, scheduled by the owner. | Run without a rollback journal. | Both prefixes recognised, legacy withdrawn on the owner's go. |

Tracking: slice status lives in the pull request for this document and on agent-bus thread `address-planes`. Each slice's
own pull request adds its item to [boot.TODO.md](../../boot.TODO.md) (the USB4 section), so this design does not edit that
shared ledger; the S1 agent owns its own branch.

## 13. Open questions

For the owner or a reviewer; each names what it blocks.

* **OQ-1** *Answered by review.* A systemd-networkd drop-in named for the vigil ULA canary on MS01 writes the static `/64`
  address on its LAN adapter (reported by the gemini review from the live host, not re-measured here), alongside the
  firewall rules for a retired laptop's canary. So the owner is the MS01 switch tooling, not `unifi`, `headscale-ops` or
  PC-AI. Confirm with the sentinel-spark maintainers (asked on the thread); the fabric `/48` stays separate either way.
* **OQ-2** Should git history be rewritten to drop the real values that this change removes, or is the working tree enough?
* **OQ-3** *Answered for MS01 and the NUC by review* (section 5): neither allocates from `172.31.0.0/16` today. Still open:
  the work host, and the NUC's Docker networks after more runners are added.
* **OQ-4** How many network adapters does Windows create for each peer behind a USB4 hub, and does each report a
  readable UUID? Needs hardware. Blocks the Windows column of Tier 1 source 1.
* **OQ-5** Which repository is the neutral home for the claims schema? The review prefers `sentinel-utils` (already a
  shared contract repository), or this repository as reference owner with SHA-pinned copies elsewhere, and advises against
  `agent-hub`. Owner decision.
* **OQ-6** *Direction set by review, pending the S2 neighbour-discovery test:* `/128` host address plus a `/128` peer route
  on both platforms. Linux `/64` on-link or `/128` host? Windows already uses `/128`. Changing Linux breaks `validate_profile`,
  which pins `/64`. A `/127` (RFC 6164) suits router-to-router links but not hosts that also hold a node address. Duplicate
  address detection runs on a manual address either way, so S2 measures the plug-in delay before deciding on `DadTransmits`.
* **OQ-7** *Resolved in this revision:* no built-in default for new fabrics; `fabric init` probes (section 5), and
  `198.18.0.0/15` is only a candidate.
* **OQ-8** *Resolved in this revision:* the exchange is an authenticated SSH exec, never the banner (Tier 1 source 3). Pairs
  without SSH access get Tier 0 and, where controller UUIDs are readable, Tier 1.

## Related

* Source: [identity.rs](../../Native/pcai_core/pcai_tb_cli/src/identity.rs),
  [edge_policy.rs](../../Native/pcai_core/pcai_tb_cli/src/edge_policy.rs),
  [nm_edge.rs](../../Native/pcai_core/pcai_tb_cli/src/nm_edge.rs),
  [configure.rs](../../Native/pcai_core/pcai_tb_cli/src/configure.rs),
  [lifecycle.rs](../../Native/pcai_core/pcai_tb_cli/src/lifecycle.rs),
  [route_plan.rs](../../Native/pcai_core/pcai_tb_cli/src/route_plan.rs),
  [Get-PcaiOwnedUlaPrefix.ps1](../../Modules/PC-AI.Drivers/Private/Get-PcaiOwnedUlaPrefix.ps1),
  [Endpoint-Helpers.ps1](../../Modules/PC-AI.Network/Private/Endpoint-Helpers.ps1).
* Docs: [fabric routes](../networking/fabric-routes.md), [dual-stack](../networking/dual-stack.md),
  [peer networking](../usb4/peer-networking.md), [multi-hop routing](../usb4/multi-hop-routing.md),
  [fabric deployment](../usb4/fabric-deployment.md), [enrolled networking](../usb4/enrolled-observer.md),
  [multi-edge reconciliation](../usb4-multiedge-reconciliation.md),
  [fleet fabric routing design](FLEET_FABRIC_ROUTING_DESIGN.md).
* Neighbouring toolsets (private repositories, referenced by path only): `headscale-ops` `inventory/route-policy.yml`,
  `src/headscale_ops/checks/routes.py`, `tools/route-policy/validate_routes.py`; `unifi` `IPv6/configure_ula_addresses.txt`.
* Standards: RFC 4193 (ULA), RFC 7217 (stable opaque interface identifiers), RFC 6724 (address selection), RFC 3927 (IPv4
  link-local), RFC 9637 (documentation prefix `3fff::/20`), RFC 8200 section 4.5 (no in-flight fragmentation, ICMPv6 Packet Too Big),
  RFC 8305 (Happy Eyeballs v2), RFC 6164 (`/127` point-to-point links), RFC 6890 (special-purpose registries including
  `198.18.0.0/15`), RFC 4253 section 4.2 (SSH version string), and `draft-ietf-6man-rfc6724-update` (ULA precedence).
