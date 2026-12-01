# pcai-tb (`pcai_tb_cli`)

Cross-platform USB4 / Thunderbolt 4 / Thunderbolt 5 peer-to-peer inspection, deterministic identity computation, authenticated discovery, SFP+ switch & USB4 bridge extension custody verification, and IPAM policy validation CLI for Windows (`x86_64`, `aarch64`) and Linux (`x86_64`, `aarch64`).

## Build and Test

From the `Native/pcai_core` workspace:

```bash
cargo check -p pcai-tb --all-targets
cargo clippy -p pcai-tb --all-targets -- -D warnings
cargo test -p pcai-tb
```

## Subcommands

```bash
pcai-tb status --compact
pcai-tb identity --computer minisforum --peer millylaptop1 --registry ../../../Config/thunderbolt-peers.json --compact
pcai-tb discover --timeout-ms 220 --registry ../../../Config/thunderbolt-peers.json --compact
pcai-tb register --peer millylaptop1 --registry ../../../Config/thunderbolt-peers.json --compact
pcai-tb switch --registry ../../../Config/thunderbolt-peers.json --compact
pcai-tb verify-custody --registry ../../../Config/thunderbolt-peers.json --compact
pcai-tb observe --registry ../../../Config/thunderbolt-peers.json --compact
pcai-tb vnv --registry ../../../Config/thunderbolt-peers.json --output vnv-evidence.json --compact
```

`register`, `switch`, `observe`, and `install` run in dry-run mode unless `--apply` is passed.

## Linux Topology, Multi-Hub USB4, SFP+ Switch & Custody Guarantees

- **Sysfs & Kernel XDomain Peer Attribution**: Reads `/sys/bus/thunderbolt/devices/<id>.0` (`key == "network"`) and parent `<id>/device_name` + `<id>/unique_id` to bind connected USB4/Thunderbolt peers to local `thunderbolt-net` interfaces, restricting `xdomain_hint` neighbor correlation strictly to active `/30` point-to-point peers.
- **Multi-Hop USB4 Router/Hub Tree Discovery**: Enumerates local USB4 host routers, intermediate docks/hubs (`CalDigit Element 5 Hub`, `Lenovo ThinkPad Thunderbolt 5 Smart Dock 7500 - 40BA`, `Plugable TBT4-UDX1`), and downstream ports across Windows (`USB4\*` PnP + `DEVPKEY_Device_Parent`) and Linux (`/sys/bus/thunderbolt/devices/*`).
- **L2 Transparent-Bridge Loop Prevention (`detect_l2_bridge_cycles`)**: Enforces graph cycle detection across `topologyLinks` (`linkIntent: "transparent-bridge"` vs `"routed-p2p"` vs `"isolated-fabric"`) so parallel physical paths between two hosts cannot both join `ms01-switch/sw0` where STP is disabled.
- **Shared `10.*` Switch Subnet Routing (`sharedSwitchSubnets`)**: Verifies and optionally provisions (`pcai-tb switch --apply`) host routes for shared switch/control subnets (`10.254.253.0/30` via `minisforum` `192.168.50.119` and `10.60.4.0/29` via `asuspro13` `192.168.50.79`).
- **Honest Kernel Telemetry**: Reports `SpeedKnown: false` (`0` bps) when `/sys/class/net/<if>/speed` is unreadable or negative, and preserves exact RFC2863 `operstate` + `carrier` rather than mapping `"unknown"` to `"Up"`.
- **External Owner Custody Preservation**: Detects interfaces managed by `ms01-usb4-extension` (`ifalias` prefix `ms01-usb4:`) or NetworkManager profiles (`nmcli -g GENERAL.CONNECTION device show <if>`) and records `ExternalOwnerCustody` without issuing conflicting `ip addr`/`ip route`/`ip link` mutations.
- **SFP+ Switch & USB4 Bridge Extension Custody (`switch`, `verify-custody`, `observe`)**: Validates `ms01-switch` namespace `inode`, `boot_id` (`boot`), `owner` token, `sw0` bridge MAC, `i40e` SFP+ port custody (`enp2s0f0np0`, `enp2s0f1np1`), `usb4-milly` bridge enslavement, `ms01-milly <-> milly-host` veth `ifindex`/`link_index` symmetry, dual-prefix ULA IPAM (`fd00:7462:7032::/48` P2P vs. `fd5f:743d:6f55:50::/64` Bridged LAN Canary ULA with policy routing table `6150`), and Windows multi-homed interface metric hierarchy (`USB4 P2P < Wired SFP+/Ethernet < Wi-Fi`).
- **`vigil_ai` (`DOC-036`) Traceability & V&V Evidence (`vnv`)**: Emits `vigil.hil-device-evidence/v1` and `vigil.ms01-usb4-check/v1` receipts with `TR-FABRIC-F09..F13` requirement gates (`REQ-SPARK-001..003`, `REQ-COMPUTE-001`, `REQ-MOB-001`).
- **Fail-Closed Registry & CLI Validation**: Rejects missing `--registry` files, malformed JSON registries, overlapping ULA/IPv4 subnets, L2 bridge cycles, reserved Linux routing tables, unknown CLI flags, and out-of-range numeric parameters with non-zero exit codes.
