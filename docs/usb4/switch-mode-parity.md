# Switch and transit mode: parity with the reference Linux host

A Linux host (the reference host below) was configured so that its USB4/Thunderbolt links work as a small switch or router
between hosts, in addition to the direct peer-to-peer links described in [peer networking](peer-networking.md). This page
records what that configuration consists of, compares it with what `pcai-tb` implements, lists the gaps, and says which
one this change closes. It is a review document: the numbers and file names come from a read-only look at the host on
2026-12-14, and the places where that look could not settle a question are marked as unverified.

The change adds [`pcai-tb transit-profile`](../../Native/pcai_core/pcai_tb_cli/src/transit_profile.rs), a renderer for
the Linux offload `.link` profile and the forwarding sysctl drop-in. It prints text and installs nothing. The
[routed-only MS01 example](#routed-only-ms01) also resolves the stale bridge declaration in G6.

The gap table was re-checked against `main` on 2026-12-16, after the route re-keying (`route-rekey`) and the
address-plane guards landed. Neither adds Linux forwarding, offload or sysctl handling: `route_plan.rs` still emits
Windows `netsh` commands only, `switch.rs` has no retired-topology state, and a search of the crate, the PowerShell
modules, `Tools/SystemScripts` and `Config` finds no offload or sysctl source outside this change. The address-plane
guards ([address planes](address-planes.md)) forbid commands that enable router advertisements; `transit-profile`
renders none, and its IPv6 caution below is consistent with that guard.

## Evidence and its limits

The review read the files under `/etc/systemd/network` and two sysctl values over ssh, without `sudo` and without changing
anything. No USB4 peer was attached to the host at the time, so there was no USB4 interface to run `ethtool -k` against.
The netplan source file is root-only and was not read. Statements about what the kernel applies to a live USB4 link are
therefore inferences from the configuration files, and they are marked "unverified". Host-specific values (the
ULA prefix, the edge identifier, MAC and PCI addresses, VLAN numbers) are deliberately left out of this page; they belong
in local configuration, as [peer networking](peer-networking.md) explains for the registry.

## What the reference host does

| Concern | Reference host configuration | How it was read |
| --- | --- | --- |
| Enrolled edge addressing | A networkd `.network` file matched on `Driver=thunderbolt-net` plus the udev property `a udev edge-id property`. It carries one IPv6 ULA `/64` for the edge, `MTUBytes=62000`, `LinkLocalAddressing=ipv6`, `DHCP=no`, `IPv6AcceptRA=no`, `IPv6SendRA=no` and `RequiredForOnline=no`. Its first line records the policy epoch. | `cat` of the file |
| Offload | Two `.link` files set `TransmitChecksumOffload=no`, `TCPSegmentationOffload=no`, `TCP6SegmentationOffload=no` and `GenericSegmentationOffload=no` on `thunderbolt-net`. The generic file matches `OriginalName=thunderbolt*` plus the driver. The other matches one controller by `Path=`, clears `NamePolicy=` and pins the name `usb4-peer`, and repeats the four offload keys. | `cat` of both files |
| Forwarding | A sysctl drop-in sets `net.ipv4.ip_forward=1`. The live values are `net.ipv4.ip_forward = 1` and `net.ipv6.conf.all.forwarding = 0`. | `cat`, `sysctl` |
| L2 bridge | The earlier design bridged the two SFP+ ports (and a USB4 extension to a laptop) in a network namespace with STP. The service was disabled on 2026-12-07 by owner decision and the ports went back to the root namespace. An `Unmanaged=yes` override remains for the second SFP+ port. | the host review, and `cat` of the override |

Two observations change how the table should be read.

- The enrolled edge is IPv6 only, and IPv6 forwarding is off. The only forwarding that is on is IPv4, and the one USB4
  link that was visible is the IPv6-only enrolled edge. As configured and read, the reference host does not route IPv6 between
  USB4 edges. Whether the pinned `usb4-peer` port carries IPv4 that the `ip_forward` setting serves could not be verified,
  because the netplan file that would say so was not readable. So "the reference host acts as a switch" is, today, an IPv4 forwarding
  setting and a set of per-link settings, not an IPv6 fabric router.
- The pinned port also has a netplan-generated drop-in directory
  (`10-netplan-usb4-peer.link.d`) with the same offload keys. The base `.link` file it extends was not present in the
  runtime network directory, so that directory appears to be inert and the `80-` and `90-` files are what applies. This is
  unverified until a peer is attached and `ethtool -k` can be read.

## What `pcai-tb` implements

| Concern | Implementation |
| --- | --- |
| Enrolled edge profile | [`networkd_edge::render`](../../Native/pcai_core/pcai_tb_cli/src/networkd_edge.rs) writes the same layout as the reference host's file: the same sections and keys in the same order, with the edge ULA, the MTU from the policy and the epoch in the first line. [`nm_edge`](../../Native/pcai_core/pcai_tb_cli/src/nm_edge.rs) is the NetworkManager variant. Reconciliation refuses foreign profiles and drop-ins. |
| MTU 62000 | `--mtu` defaults to 62000 in the CLI and the enrolled-edge policy MTU is checked to lie in 1280..=65535 ([`edge_policy`](../../Native/pcai_core/pcai_tb_cli/src/edge_policy.rs)). |
| Offload and forwarding on Linux | Nothing before this change. A search of the crate, `Modules/PC-AI.Drivers`, `Tools/SystemScripts/Networking` and `Config` finds no offload or sysctl setting. |
| Transit routing | [`route_plan`](../../Native/pcai_core/pcai_tb_cli/src/route_plan.rs) plans IPv4 `/30` addressing, `/32` host routes and per-interface forwarding for Windows hosts, from fresh observations and a policy that names the transit hosts. It never applies. See [multi-hop routing](multi-hop-routing.md). |
| Shared-subnet routes | `switch` reads the registry's shared 10.* subnet gateways and reports route status. Its route mutation (`apply_ipv4_subnet_route`) is deliberately disabled and returns an error until a reviewed transaction plan exists, so this path adds no forwarding anywhere. |
| Windows provider/consumer roles | [`Invoke-Usb4PeerNetwork.ps1`](../../Tools/SystemScripts/Networking/Invoke-Usb4PeerNetwork.ps1) can own approved IPv4 forwarding and an existing NAT for an internet-sharing provider ([peer networking](peer-networking.md)). That is a different role from transit between USB4 hosts, and it is Windows only. |
| SFP+ switch custody | [`switch`](../../Native/pcai_core/pcai_tb_cli/src/switch.rs) and `verify-custody` check the namespace bridge, veth symmetry and the Windows metric hierarchy against the registry's topology and the custody journal. |

## Gaps

| # | Gap | State |
| --- | --- | --- |
| G1 | The offload `.link` profile had no source in the repository. A rebuilt or second transit host could not be configured from reviewed code. | Closed here: `transit-profile link`. |
| G2 | The forwarding sysctl had no source in the repository. | Closed here: `transit-profile sysctl`. |
| G3 | `route-plan` emits Windows commands only. A Linux transit host has no planned forwarding, address or route lines, and naming a Linux host in `transit_hosts` would yield PowerShell commands that cannot run there. | Open. Needs a Linux action set (`ip route`, sysctl, a journal equivalent) and a decision on whether Linux hosts join `route-plan` or get their own plan. |
| G4 | IPv6 transit. the reference host's edges are IPv6-only `/64` ULAs, and its IPv6 forwarding is off; `route-plan` is IPv4 only. Nothing in either place forwards across the ULA fabric. | Open, and the first question is the owner's: is IPv6 transit wanted at all? If so, the plan needs `/128` ULA host routes through the neighbor's link-local address with the outgoing interface scope, and IPv6 forwarding on the transit host's USB4 interfaces. |
| G5 | No check that a host declared as a transit host actually has forwarding on and offload off. | Open. A `verify-custody`-style check could read `/proc/sys/net/ipv4/ip_forward` and `ethtool -k` output, but nothing declares a Linux host as a forwarder. `route-plan` has `transit_hosts` in its policy file, and the registry has `alwaysOnTransitCapable`, which is a power-state claim about a link; neither says "this host forwards". |
| G6 | MS01 retired its SFP+ bridge. A stale declaration still requires namespace and journal custody. | Resolved in the [example](../../Config/thunderbolt-peers.example.json) by removing that topology and its transparent link. Verify actual isolation separately. |
| G7 | Forwarding scope. The reference sysctl is global (`ip_forward` covers every interface, including the uplink). The Windows plan enables forwarding only on the planned USB4 interfaces. Linux can scope IPv4 forwarding per interface, but USB4 interface names are not stable across re-enumeration and sysctl keys load before the link exists, which is why a global key is the practical choice. | Open, accepted for now. Pair the global setting with a firewall `FORWARD` policy that admits only the intended pairs; the reference host's routed-traffic policy was not read. |
| G8 | Offload effect is unmeasured. The reference files do not say why offload is off, and [fabric deployment](fabric-deployment.md) says to preserve offloads until measured evidence justifies a reversible change. | Open. Benchmark one hop with and without the profile before installing it on another host. |
| G9 | MTU and enrolled-edge profile layout. | No gap: both sides use 62000 and the same layout. |

## Routed-only MS01

Keep the X710 SFP+ and I226 copper networks on their separate assigned VLANs. Only explicitly enrolled USB4
peers are eligible for host routes. A link in the example grants no forwarding permission. Both MS01 USB4
examples start disconnected with no always-on transit. The wired LAN canaries remain independent benchmark
endpoints. Match their interface names to local inventory before using them.

The [registry test](../../Native/pcai_core/pcai_tb_cli/tests/example_config_guard.rs) checks the shipped example.
It does not change the [private registry](peer-networking.md). On an already retired MS01, remove only the
`minisforum` entry in `sfpSwitchTopologies` and the `ms01-gen9-sfp-dock-bridge` link from that private registry.
Keep custody declarations for any active switches.

With no matching topology, [`switch` and `verify-custody`](../../Native/pcai_core/pcai_tb_cli/src/switch.rs)
can return success with `MatchedTopology` null. The namespace check is inapplicable. The switch-only `observe`
command refuses an unenrolled host. None of these results proves the bridge is absent.

Check isolation locally before admitting traffic. These inspections do not apply routes.

1. Inspect `ip netns list`, `ip -d link show` and `bridge link show`. Confirm the retired namespace is absent
   and both physical networks are in the root namespace with no bridge master. Inspect any unexpected namespace
   separately. Check VLAN assignment against the switch port profiles, including untagged access ports.
2. Compare `ip -4 route show table all`, `ip -6 route show table all`, `ip rule show` and `ip -6 rule show`
   with local assignments and enrolled peer destinations. Check the active firewall forwarding policy for
   cross-VLAN transit and USB4 permissions. Stop on unexpected bridge membership, missing evidence, unknown
   peers or unapproved routes. Resolve the discrepancy before enabling transit.

## What this change adds

```bash
# Print the generic offload profile (matches every thunderbolt-net link):
pcai-tb transit-profile link
# One controller, pinned by its udev path and given a stable name (both options together):
pcai-tb transit-profile link --pin-path pci-0000:00:0a.0 --pin-name usb4-peer
# IPv4 forwarding only, as on the reference host:
pcai-tb transit-profile sysctl
# IPv6 forwarding must be requested; --ipv6 alone renders only IPv6, so add --ipv4 for both:
pcai-tb transit-profile sysctl --ipv4 --ipv6
```

The subcommand needs no registry and writes nothing. Its tests compare the rendered keys with the reference host's files line by line
(comments aside), reject any pinned path or name that could add a key or section to the file, and check from the built
binary that bad input exits nonzero with empty stdout, so redirecting the output into a file cannot leave a partial
profile.

An owner who accepts the profile installs it by hand, for example the generic file as
`/etc/systemd/network/90-pcai-usb4.link` and the sysctl as `/etc/sysctl.d/91-pcai-usb4-routing.conf`, then runs `sysctl --system`. A `.link` file is read when a device is added, so
it applies to a link after the next replug or `udevadm trigger --action=add` for that device. systemd applies only the first `.link` file that matches a device, so a pinned file must
sort before the generic one and carries its own copy of the offload keys, which the renderer writes. Rolling back is
deleting the two files and reloading; the kernel's sysctl value stays until the next boot or an explicit
`sysctl -w net.ipv4.ip_forward=0`.

Two cautions are written into the rendered text and repeated here.

- `net.ipv6.conf.all.forwarding=1` is rendered only on request. With IPv6 forwarding on, the kernel stops honoring
  router advertisements on any interface whose `accept_ra` is 1, which is the default, so a SLAAC uplink loses its
  router. The enrolled edge profile already sets `IPv6AcceptRA=no` on the USB4 links, but the uplink is a different
  interface. Keep `accept_ra=2` there, or on a networkd-managed uplink set `IPv6AcceptRA=yes` explicitly (per
  `systemd.network(5)`, networkd otherwise defaults it off when forwarding is on; not tested here).
- IPv4 forwarding is a router decision, not a performance option. [Fabric deployment](fabric-deployment.md) keeps
  forwarding, bridge and NAT adoption off by default and requires a separate allocation for transit roles. Treat the
  sysctl as opt-in per host.

## Decisions for the owner

1. Is IPv6 transit across the ULA fabric wanted (G4)? The answer sets whether the next change extends `route-plan` or
   leaves IPv6 forwarding off permanently.
2. Should Linux transit hosts be declared in the registry so that `verify-custody` can check them (G5)?
3. Should offload-off become a default for any host the registry marks as a transit host, or stay a per-host choice until
   a one-hop measurement exists (G8)?

## Related

- [Multi-hop routing](multi-hop-routing.md), including its Limits section.
- [Fabric deployment](fabric-deployment.md) for the default of no forwarding, and for the measure-before-tuning rule.
- [Peer networking](peer-networking.md) for registry and address rules.
- Code: [`transit_profile.rs`](../../Native/pcai_core/pcai_tb_cli/src/transit_profile.rs),
  [`transit_profile_cli.rs`](../../Native/pcai_core/pcai_tb_cli/tests/transit_profile_cli.rs).
