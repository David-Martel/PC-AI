# USB4 address planes: guards and configuration

This page describes what the code enforces today about the addresses the USB4 fabric uses. The design behind it, and the
slices that follow this one, are in [the address-planes design](../design/address-planes.md) (PR #592). Nothing here
changes an address a live link uses; the built-in prefix and pool are still the defaults, and moving them is an
owner-scheduled cutover (see [What is not done yet](#what-is-not-done-yet)).

## Install, build, test, run

```powershell
# Rust side (CargoTools, from Native/pcai_core)
Import-Module CargoTools
Invoke-CargoWrapper test '-p' 'pcai-tb' --llm-output
Invoke-CargoWrapper clippy '-p' 'pcai-tb' --all-targets '--' '-D' warnings

# PowerShell mirror
pwsh -NoProfile -Command "Invoke-Pester -Path Tests/Unit/PcaiAddressPlanes.Tests.ps1 -Output Detailed"

# See the findings for a registry and an observation (plan only; nothing is changed)
pcai-tb route-plan --input obs.json --policy policy.json --registry ~/.machine/thunderbolt-peers.json --compact
```

`pcai-tb register` evaluates the same planes before `--apply` and refuses to apply when they are refused. The PowerShell
`Register-ThunderboltPeer -Apply` does the same through `Get-PcaiAddressPlaneFinding`.

## What the registry controls

| Registry key | Default | Used for |
| --- | --- | --- |
| `ulaPrefix` (legacy `ipam.ulaPrefix`) | `fd00:7462:7032` | The three-hextet prefix of every deterministic ULA. Must be in `fd00::/8`. |
| `pairwiseIpv4Pool` | `172.31.240.0/20` | The pool the commutative pairwise `/30` is drawn from. A `/16` to `/28`, no host bits, unicast. |
| `defaultInterfaceMetric` | `5` | The USB4 interface metric when `--metric` is not given. |

Both tools read the keys the same way: the top-level `ulaPrefix` first, then the legacy `ipam.ulaPrefix`, then the
default, with a blank value counting as unset (`registry_ula_prefix` in Rust, `Get-PcaiOwnedUlaPrefix` in PowerShell).
A prefix that is not three hextets inside `fd00::/8` is an error in both (the command stops and names the key). The
address-plane check itself also refuses one handed to it directly (`invalid-ula-prefix`) rather than skipping the ULA
checks. Host-name derivation is unchanged: `slot = hash16 % (2^(30-len) - 2) + 1`, and the
subnet is the pool base plus `slot * 4`. For the built-in `/20` that is `% 1022 + 1`, so existing links keep their
addresses. A pool the code cannot use (for example a `/29`, or one with host bits) is an error, not a silent fallback to
the built-in pool: a fallback on one host would renumber that host and not its peer. A pool outside the built-in range
changes every derived address, so changing it is a cutover, not a setting.

The Network module's endpoint helper used to read `ulaPrefix` without validation or the `ipam.ulaPrefix` fallback, so a
registry that set only the legacy key produced default-prefix endpoints there. It now reads the prefix through
`Get-PcaiRegistryUlaPrefix`, which agrees with `Get-PcaiOwnedUlaPrefix` in the Drivers module and with `pcai-tb`.

Route ownership for withdrawal (`pcai-tb` lifecycle and `Invoke-ThunderboltPeerLifecycle`) is a CIDR containment test
against the registry pool, and only a pairwise `/30` or a `/32` host route inside the pool counts: the pool itself, a
wider route that sits inside it (a Docker subnet, say) and a bare address are not PC-AI's. It used to be a text prefix test (`172.31.24` and `172.31.25`), which also matched
`172.31.24.0/24` and `172.31.25.0/24`, two ranges outside the pool, so those routes could be withdrawn as if PC-AI had
installed them.

## The guards

Each guard has a test that fails without it and a control that shows the test can pass. The Rust tests are in
`Native/pcai_core/pcai_tb_cli/src/address_plane/tests.rs` and the files named below; the Pester mirror is
`Tests/Unit/PcaiAddressPlanes.Tests.ps1`.

| Guard | What is enforced | Where |
| --- | --- | --- |
| No Router Advertisement (G1) | No command or rendered profile enables RA: `Set-NetIPInterface -Advertising Enabled` (also `1`, `-Adv`, `:Enabled`), `netsh ... advertise=enabled`, `radvd`, NetworkManager `ipv4.method` or `ipv6.method` `shared`, networkd `IPv6SendRA=yes`, a keyfile `method=shared`. The program is found at any token position (`sudo ip`, `sh -c "ip ..."`, `& netsh`, inside `{ }`), quotes around a value are ignored (`-Advertising:"1"`), and an empty argument is kept when the argv is joined. | `forbidden_fabric_command` and `GuardedRunner` (Rust, around every runner `register` and the lifecycle use); `reject_forbidden_commands` over every planned command; `Get-PcaiForbiddenFabricCommand` (PowerShell). The NetworkManager and networkd profiles have their own tests. |
| No default route (G2) | No default route or gateway is planned or run, on either platform: `0.0.0.0/0`, `::/0`, `default`, the two halves of a split default (`0.0.0.0/1` with `128.0.0.0/1`, `::/1` with `8000::/1`), `0::/0` and `8000:0::/1` (any prefix of length 0 or 1, however spelled), `route add <network> mask <mask>` with a mask of at most one leading bit, `nmcli +ipv4.routes` and `ipv4.routes=...`, `-DefaultGateway` (also abbreviated), `gateway=`, a non-empty `ipv4.gateway`. Clearing a gateway and reading a route are allowed. | Same functions. |
| Metric below Tailscale's (G4) | The planned interface metric must be strictly lower than Tailscale's. The default `5` equals Tailscale's `5`, so the default produces a warning; it is not changed here (see below). | `check_interface_metric`, `Get-PcaiAddressPlaneFinding` |
| No overlap (G5) | Refuse a ULA prefix inside Tailscale's `/48`, a pool inside `100.64.0.0/10`, and any live route outside the fabric's own adapters that overlaps the pool or the fabric's `/64` plane (`<prefix>:d700::/64`). Docker networks and router-assigned prefixes are named as such. A pool inside Docker's default ranges (`172.17` to `172.31`, the `192.168` `/16`) is a warning. | `evaluate`, `live_findings`, `Get-PcaiAddressPlaneFinding` |
| Ownership by CIDR (G6) | Withdrawal owns a route only if it is a `/30` or `/32` that the registry pool contains. | `is_protected_default_or_non_owned_route_in_pool`, `Test-PcaiIpPrefixContained` |
| Label prefix (G8) | A ULA prefix in `fd00:db8::/32`, the label space used in tests and examples, is refused unless explicitly allowed. | `label_prefix_findings` |
| Test prefix (G12) | Tests use a non-default prefix; one test pins the built-in default. | `identity.rs`, `lifecycle.rs` and the Pester file |

How the overlap check treats live routes: routes on the fabric's own USB4 adapters (all of them, not only the one being
registered) are the fabric's and never count. Default routes and split-default halves are skipped, because every prefix
overlaps them. Only the fabric's `/64` plane is checked, not the whole site `/48`, so a LAN `/64` under the same `/48`
does not refuse a host. On Linux every routing table is read (`ip -j route show table all`), and the table is named in
the finding. A table that cannot be read produces a `live-table-unavailable` warning, never a silent pass.

### JSON and exit codes

`pcai-tb route-plan` and `register` carry an `address_plane` object: `refused` (bool) and `findings`, each with `kind`,
`severity` (`warning` or `refuse`), `fabric`, `other`, `source` and `message`. `route-plan` prints the JSON and then
exits nonzero when `refused` is true. `register --apply` adds a failed `AddressPlaneGate` action and changes nothing.
`Register-ThunderboltPeer -Apply` throws; without `-Apply` it returns the findings in `AddressPlane`.

Finding kinds: `tailscale-ula-overlap`, `tailscale-cgnat-overlap`, `docker-default-pool`, `docker-network-overlap`,
`router-prefix-overlap`, `live-route-overlap`, `metric-not-below-tailscale`, `label-prefix-on-live-adapter`,
`live-table-unavailable`, `invalid-ula-prefix`. A route is router-assigned when its protocol is `ra`, `dhcp`, `icmp` (how
Windows reports a learned route) or contains `RouterAdvertisement`. `route-rekey` refuses a recorded plan whose
`address_plane.refused` is true.

### The label prefix and why it is `fd00:db8:1`

Tests and examples need a prefix that passes the ULA validator (`fd00::/8`). The documentation range `2001:db8::/32` does
not, so the scrub label is `fd00:db8::/32`. It is a valid ULA, not random and not reserved. The guard stops an example
registry copied verbatim from configuring a live adapter. The override is the environment variable
`PCAI_TB_ALLOW_LABEL_PREFIX=1` (or `-AllowLabelPrefix` on the PowerShell function); the Rust tests and the `route-plan`
CLI tests set it.

## Exceptions and limits

* `Tools/SystemScripts/Networking/Invoke-Usb4PeerNetwork.ps1` plans `0.0.0.0/0` in its opt-in `Provider`/`Consumer`
  internet-sharing mode (see [peer networking](peer-networking.md)). That is a deliberate default route over a USB4 link
  for sharing, not a fabric path, and it does not call the guard above. The guard governs the fabric (`pcai-tb`,
  `Register-ThunderboltPeer`, the lifecycle). Whether sharing mode should also be refused is a question for the owner.
* The metric check compares interface metrics. On Windows a route's effective metric is the interface metric plus the
  route metric, and longest-prefix match decides before either; the fabric's `/128` and `/32` routes win that way
  already. On Linux there is no interface metric, so only the default `5` stands in for Tailscale.
* Bridged (`transparent-bridge`) links are not yet covered by an address-plane test (guard G7). What exists: the
  lifecycle keeps custody of a bridge link marked `preserveBridgeCustody` and never plans stale-route withdrawal for it
  (`lifecycle.rs`), and registry validation checks bridge links for cycles. What does not: `register` and
  `route-plan` do not consult the link kind in this slice, so nothing here proves a bridge link yields no address,
  route or Router Advertisement action. That test needs link-driven addressing, which arrives with S2 (design owner).

## What is not done yet

* The default `ulaPrefix` and `pairwiseIpv4Pool` are unchanged. The built-in prefix spells `tbp2` in ASCII, is not random
  and is identical in every install, and the built-in pool sits inside Docker's default range. Replacing either is an
  owner-scheduled cutover that renumbers live links (slice S4 in the design).
* The default metric `5` is unchanged and still ties with Tailscale. Changing it is an owner-scheduled change; until then
  the warning is the only effect.
* One derivation instead of two (host-name hash and controller-UUID), tiers, claims files: slices S2 and S3.

## Related

[Fabric routes](../networking/fabric-routes.md), [multi-hop routing](multi-hop-routing.md),
[dual-stack addressing](../networking/dual-stack.md), [peer networking](peer-networking.md).
