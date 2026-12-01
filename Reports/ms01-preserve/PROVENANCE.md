# ms01 USB4 sharing archaeology: preserved artifacts

These files were copied read-only from `minisforum-ms01` (Linux) on
2026-12-01. They are a preservation record, not deployable source. Nothing
here is wired into a build, installer or test. Nothing on ms01 was changed.

Search scope: both PC-AI clones on ms01
(`/srv/workspaces/damartel/repos/PC_AI`, clean `main` at `fd9ddaa2`;
`/srv/workspaces/damartel/hil-lane/sweep/PC-AI`, detached `807edbd`, 121
behind, one unrelated dirty file), all their refs, stashes (none) and
unreachable commits, plus `/usr/local`, `/etc/systemd`, `/etc/NetworkManager`,
`/etc/systemd/network`, `/etc/ms01-*` and `/var/lib/ms01-*`.

Finding: no USB4/Thunderbolt internet-sharing implementation (masquerade,
`ipv4.method shared`, `IPMasquerade=`, a DHCP/DNS server on a USB4 port) exists
on ms01 in any git object or deployed file. The pushed but unmerged branch
`preserve/dtm-p1gen7/fix/fleet-complete-integration` (commit `069a6126`) states
"No generic Linux internet-sharing executor is qualified" and "Linux peer-only
profiles are not an internet-sharing implementation".

## host/ : deployed on ms01, never in any git repository checked

Only one Linux NAT + DHCP sharing implementation is deployed on ms01. It shares
campus Wi-Fi (`wlp91s0`) to one device on the onboard Ethernet port
(`enp87s0`), not over USB4. It is kept as the reference pattern for a Linux
USB4 Provider: a dedicated nft table that is replaced atomically, a forward
accept scoped to one source address, `ip_forward`, and a separate dnsmasq
instance limited to static leases.

| Preserved path | Host path | Mode, owner | mtime (-0400) | Original git blob |
|---|---|---|---|---|
| `host/etc/minisforum-tv.nft` | `/etc/minisforum-tv.nft` | 600 root:root | 2026-10-25 12:18:02 | `e99412666093e1dce1e450e9e49b09c3168079ea` |
| `host/etc/systemd/system/minisforum-tv-nat.service` | same | 644 root:root | 2026-10-25 12:18:02 | `1e6872a1224aa943d9956025bd220a3a80ea73f2` |
| `host/etc/systemd/system/minisforum-tv-dhcp.service` | same | 644 root:root | 2026-10-25 12:18:02 | `dbea0b18b2cdc52304872859d29ca456c9e05c29` |
| `host/etc/dnsmasq-minisforum-tv.conf` | same | 644 root:root | 2026-10-25 12:18:02 | `c031d6a55f6395309db21e7b37408a5d2ed4249d` (client MAC redacted here, so the blob differs) |
| `host/etc/sysctl.d/91-minisforum-usb4-routing.conf` | same | 644 root:root | 2026-10-14 02:22:57 | `119d7308557bbaddb638fae20a8b332343a5ced8` |

The live forward accept that pairs with the nft table
(`ip saddr 10.254.252.2 iifname "enp87s0" oifname "wlp91s0" accept`) lives in
the host firewall ruleset and is not a separate file.

## loose-codedev-PC_AI/ : local PC-AI work never committed

`/home/damartel/codedev/PC_AI` is a partial, non-git copy of PC-AI with files
from 2026-10-16. Its other files match blobs on
`preserve/p1gen7/fleet-runtime-integration-wip` (`d585a980`) and are not
repeated. The files below match no blob in any PC-AI ref or unreachable
object. They cover the SFP bridge and USB4 extension work (`switch.rs`,
`identity.rs`, an `uplink` role), not internet sharing.

| Preserved path | Original git blob |
|---|---|
| `Native/pcai_core/Cargo.toml` | `fdce0e0c1a72a32f1fc61f465be12ecbf0e5f313` |
| `Native/pcai_core/Cargo.lock` | `92fb64bfa3b3f6b3641be4b8ae8f9613f4554cad` |
| `Native/pcai_core/pcai_tb_cli/src/identity.rs` | `aec7a386ae90b520d847fd287dcbf1997efcd162` |
| `Native/pcai_core/pcai_tb_cli/src/switch.rs` | `8ed8b597191c02548bf08316668583313922bad1` |
| `Native/pcai_core/pcai_tb_cli/tests/registry_cli.rs` | `3b4ffe354161b48ce52bd0d34345b3910204af01` |
| `Native/pcai_core/pcai_tb_cli/README.md` | `813b535baf23c41466e7d13cc74bf04fe11e8698` |
| `docs/design/usb4-sfp-namespace-vnv-design.md` | `7921ab74390417fdd89fb6579c9dd3ce125f0b52` |

## Related, not copied

- `/usr/local/lib/ms01-network-switch/usb4_extension.py` and `observe.py` match
  blobs on sentinel-spark `main` (`ops/fleet/tools/ms01-switch/`).
- `/etc/systemd/system/pcai-usb4-networkd.service` matches PC-AI `main`
  (`Deploy/usb4/pcai-usb4-networkd.service`).
- `/usr/local/sbin/ms01-network-switch` matches a blob in sentinel-spark
  history (`ops/fleet/tools/ms01-switch/switch.py`, an earlier version).
- `minisforum-usb4-carrier`, `minisforum-local-access`,
  `minisforum-configure-network` and `ms01-usb4-extension.service` are host
  carrier, firewall and netplan helpers. They contain no sharing logic and
  were not found in any repository checked. They hold host MACs and a
  machine-id, so they belong with the private sentinel-spark host tooling,
  not in this public repository. They remain only on ms01.

Blob check coverage: 251 of the 326 `.git` entries on ms01 opened as
repositories. Positive control: the networkd unit blob was found in both PC-AI
clones. The 75 that failed to open are uv sdist caches, pytest fixture
directories and two orphaned worktree directories from a retired asuspro13
backup.
