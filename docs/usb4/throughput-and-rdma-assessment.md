# USB4 throughput and RDMA capability assessment

This page answers three questions for a fleet host: what USB4 network path it has,
whether Windows or Linux exposes RDMA on it, and what stands between it and the
rate the cable and controller allow. It records the procedure, how to read each
result, and the state measured on 2026-12-14. The Microsoft NetworkDirect
preview has its own qualification page, [rdma-preview.md](rdma-preview.md). The
generic IP throughput method is in [hardware-testing.md](hardware-testing.md).

Every command below is read-only. The proposals at the end change firmware,
boot and registry state, and were not run on any host.

## Three different things called "RDMA over USB4"

Keep these apart; the fleet's confusion came from treating them as one switch.

| Path | What it is | Where it exists | Evidence |
| --- | --- | --- | --- |
| USB4NET (Windows) and ThunderboltIP (`thunderbolt_net`, Linux) | An IP network over the cable, TCP and UDP, up to a 64 KiB MTU | In-box on Windows 11, mainline on Linux | The adapters in the fleet table below |
| NetworkDirect over USB4 | Microsoft's developer preview: the RDMA API (NetworkDirect) over a USB4 link, through an open-source provider | Windows Insider **Experimental (Future Platforms)** channel, build 29716.1001 or later, with test signing and Secure Boot off | [Microsoft Tech Community post](https://techcommunity.microsoft.com/blog/microsoftusbblog/introducing-rdma-over-usb4%C2%AE-on-windows-run-larger-local-ai-models-across-pcs/4574602), [build 29716.1001 notes](https://learn.microsoft.com/en-us/windows-insider/release-notes/experimental-future-platforms/preview-build-29716-1001) |
| SMB Direct | SMB file transfer over an RDMA-capable network adapter | Needs an adapter that `Get-NetAdapterRdma` lists | [SMB Direct](https://learn.microsoft.com/windows-server/storage/file-server/smb-direct) |

Points that follow from those sources:

- Microsoft's preview post and release notes describe NetworkDirect only. Neither
  mentions SMB Direct, so nothing from Microsoft says USB4 will appear in
  `Get-NetAdapterRdma`. The live result below agrees: it does not appear.
- The preview is a developer preview: RDMA over USB4 is off by default, needs the
  same build, drivers and provider on every PC, and Microsoft tells testers to use
  dedicated test PCs. The release notes say support for 26H1 builds is "coming
  soon".
- SMB Direct also has a client-side limit: Windows 10 and 11 can use it as a
  client but cannot act as an SMB Direct server.
- `Register-ThunderboltPeer -EnableSmbDirect` configures SMB Multichannel, large
  MTU and bandwidth throttling. That helps TCP multichannel. It does not make an
  adapter RDMA-capable, and its older help text said it did. The text is corrected
  in the same change as this page.

## Fleet state, measured 2026-12-14

| Host | OS and channel | USB4 net driver and reported link | NetworkDirect preview | SMB Direct view |
| --- | --- | --- | --- | --- |
| Windows host A | Windows 11 26H2, build 26320.10137, Insider **Beta** | `usb4p2pnetadapter.sys` 10.0.26100.10021, 20 Gbps, MTU 62000 | Blocked: build below 29716.1001, Secure Boot on, `EnableInterDomainRdma` absent; no USB4 RDMA device interface | `Get-NetAdapterRdma` lists only two Hyper-V adapters (disabled); USB4 adapter `RdmaCapable` False; SMB Direct feature Enabled |
| Windows host B | Windows 11 26H2, build 26300.10253, no Insider branch value | `usb4p2pnetadapter.sys` 10.0.26100.9818, two adapters, 20 Gbps each, MTU 62000 | Same blockers; flag absent; no USB4 RDMA device interface | Same pattern: no USB4 row in `Get-NetAdapterRdma`, `RdmaCapable` False |
| Linux host | Ubuntu 26.04.1, kernel 7.0.0-48-generic | `thunderbolt_net` loaded, no `thunderbolt0` interface | Not applicable (Linux) | Not applicable |

On both Windows hosts `Get-NetOffloadGlobalSetting` shows `NetworkDirect` Enabled and
`NetworkDirectAcrossIPSubnets` Blocked, and Secure Boot on. BitLocker protection is
on for the system volume of both. Neither host is on the Experimental channel, so
neither can run the preview today. Moving a Beta host to a build the Beta channel
does not offer is not a setting: it is an Insider channel change.

No throughput was measured on 2026-12-14. The link between the two Windows hosts was being
configured by another session, and all four of the Linux host's USB4 ports read `link=none`.
The 20 Gbps figure is what Windows reports for the adapter. Whether it is the
per-direction payload ceiling or a per-lane figure for a 40 Gbps link is not
established, and it is not payload throughput.

Re-run on 2026-12-16 on Windows host A with `Get-PcaiUsb4SmbDirectCapability.ps1`: state
`NotRdmaCapable`, no probe errors, `RdmaCapable` False on the one USB4 adapter, SMB Direct
feature and `NetworkDirect` Enabled. The USB4 driver then reported 10.0.26100.10270, newer than
the 2026-12-14 row, so driver versions in the table are dated, not current. The other table rows
were not re-measured.

## Windows assessment

Run on each endpoint. Use `pwsh` 7.2 or later; add `-NoProfile`.

```powershell
# NetworkDirect preview prerequisites (build floor, Secure Boot, flag, RDMA device interfaces).
pwsh -NoProfile -File Tools/SystemScripts/Networking/Get-PcaiUsb4RdmaReadiness.ps1

# SMB Direct view of the USB4 adapters (this page's addition).
pwsh -NoProfile -File Tools/SystemScripts/Networking/Get-PcaiUsb4SmbDirectCapability.ps1
```

Equivalent raw commands, for a host without the repository:

```powershell
Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion' | Select CurrentBuild, UBR, DisplayVersion
Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\WindowsSelfHost\UI\Selection' | Select UIBranch, UIContentType
Get-NetAdapter -IncludeHidden | Where InterfaceDescription -match 'USB4' |
    Select Name, InterfaceDescription, Status, LinkSpeed, MtuSize, DriverVersion
Get-NetAdapterRdma
Get-SmbClientNetworkInterface | Select FriendlyName, RdmaCapable, RssCapable, LinkSpeed
Get-NetOffloadGlobalSetting | Select NetworkDirect, NetworkDirectAcrossIPSubnets
Get-WindowsOptionalFeature -Online -FeatureName SmbDirect
pnputil.exe /enum-interfaces /enabled /class '{F2E7CE00-5BD5-4E0C-B4A0-4A2D3FCCE7A3}'
```

How to read the results:

| Result | Meaning |
| --- | --- |
| Build below 29716.1001, or channel not Experimental (Future Platforms) | The preview is not available. Nothing else on the list can change that. |
| `EnableInterDomainRdma` absent | The preview feature is off, which is the default. |
| `pnputil` reports "No interfaces were found" | The USB4 RDMA device class is not present. The preflight reports it as `rdmaDeviceInterfaces.state = Absent`. |
| USB4 adapter missing from `Get-NetAdapterRdma`, `RdmaCapable` False | SMB Direct is not available on that adapter. This is the expected state even on a preview build, because the preview is NetworkDirect only. |
| `state` `ProbeFailed`, or entries under `probeErrors` | A query (adapter list, `Get-NetAdapterRdma` or `Get-SmbClientNetworkInterface`) failed, so the answer is unknown. It is not a negative result. Fix the cause (provider, service or rights) and run again. |
| `NetworkDirect` Enabled | A Windows-wide switch. It says nothing about the USB4 link. |
| `LinkSpeed` 20 Gbps | A reported rate. Measure payload with iperf3 as in [hardware-testing.md](hardware-testing.md). |

The preflight state `OperatorReviewRequired` means the prerequisites are met, not that
RDMA works. Qualification needs the provider tools (`ndping`, `ndtput`) run in both
directions, as [rdma-preview.md](rdma-preview.md) describes.

## Linux assessment

```bash
uname -r; . /etc/os-release; echo "$PRETTY_NAME"
lsmod | grep -E 'thunderbolt|tbnet'
grep -E 'CONFIG_(USB4|THUNDERBOLT)' /boot/config-$(uname -r)
boltctl list; boltctl domains
for d in /sys/bus/thunderbolt/devices/*; do
  for f in device_name generation nvm_version authorized; do [ -r $d/$f ] && echo "$d $f=$(cat $d/$f)"; done
done
for p in /sys/bus/thunderbolt/devices/*/usb4_port*; do echo "$p link=$(cat $p/link)"; done
# With a peer attached, the negotiated rate and lanes:
cat /sys/bus/thunderbolt/devices/1-0/rx_speed /sys/bus/thunderbolt/devices/1-0/rx_lanes 2>/dev/null
ip -d link show thunderbolt0; ethtool -l thunderbolt0; ethtool -S thunderbolt0
sudo dmesg | grep -i -E 'thunderbolt|usb4|tbnet'
fwupdmgr get-devices; fwupdmgr get-updates
iperf3 -c <peer> -P 1 -t 10; iperf3 -c <peer> -P 1 -t 10 -R   # both ends need iperf3
```

How to read the results:

| Result | Meaning |
| --- | --- |
| `link=none` on every `usb4_port*` | No cable or no peer. There is no `thunderbolt0` and nothing to measure. This was the Linux host's state on 2026-12-14. |
| `generation=4` | The Linux driver's code for USB4 as a whole. It does not distinguish USB4 version 1 (40 Gbps) from version 2 (80 Gbps). Read `rx_speed` and `rx_lanes` after a peer attaches. |
| No `nvm_version` file on the host router | The controller exposes no NVM to the kernel. Its firmware travels with the system BIOS, and `fwupdmgr` has nothing to update. |
| `boltctl` shows `iommu+user` | The IOMMU provides DMA protection and the kernel advertises the `user` security level. |
| `ethtool -l thunderbolt0` | Read the channel count. `thunderbolt_net` allocates a single TX and RX ring pair in its source, so expect one queue and compare one stream against several rather than expecting RSS to help. This was not observed on the Linux host, which had no `thunderbolt0`. |

## Linux host: does it need a kernel or driver update for USB4?

Findings on 2026-12-14:

- Hardware: a 13th Gen i9-13900H with two on-package host routers, which the kernel
  names `Gen12` (sysfs `generation=4`). BIOS is 1.26, dated 2024-10-14.
  No Thunderbolt 5 (Barlow Ridge) or USB4 version 2 controller
  is enumerated, so 80 Gbps is outside what the hardware can negotiate; the ceiling is
  the 40 Gbps class. That is an inference from the enumerated controllers. Confirm it
  against the vendor specification before relying on it.
- Kernel: 7.0.0-48-generic, already the newest `linux-generic` package that Ubuntu
  26.04 offers (`apt-cache policy linux-generic` shows candidate equals installed).
  `thunderbolt_net` and `thunderbolt` are loaded, and the module exposes the
  `asym_threshold`, `dma_credits`, `clx`, `bw_alloc_mode` and `host_reset` parameters,
  so USB4 version 2 and asymmetric-link code is already present in this kernel.
  Linux gained initial USB4 version 2 support in 6.5
  ([Phoronix](https://www.phoronix.com/news/Linux-6.5-USB4-v2-Barlow-Ridge)).
- `thunderbolt_net` caps the MTU at 64 KiB (`TBNET_MAX_MTU` is `SZ_64K` in the
  kernel's `drivers/net/thunderbolt/main.c` at v6.7, v6.13 and v7.0), and its ring is
  fixed at 256 buffers. A newer kernel does not raise either. The fleet's MTU of 62000
  is inside the cap.
- Firmware: `fwupdmgr get-updates` offers nothing for any device, and the host
  routers expose no NVM. The only firmware path for the controller is a BIOS update.
  Whether the vendor has published a BIOS newer than 1.26 was not verified; the
  vendor support page could not be read automatically.
- DMA and IOMMU: `iommu_dma_protection` is 1 and the kernel is built with
  `CONFIG_INTEL_IOMMU=y` and lazy DMA. No kernel command-line change is indicated.
- Cabling: both ports read `link=none`. The only stored device is a disconnected
  dock. Any claim about this link's throughput is therefore unmeasured, and a kernel
  update cannot be shown to help or hurt it.

Verdict: there is no evidence that the Linux host lacks a kernel or driver update that would
change USB4 throughput. What it lacks is a cable and a measurement. Cable one
certified Thunderbolt 4 cable to a peer, run the Linux assessment above and an
iperf3 pair in both directions, and only then decide whether anything limits the link.

### Upgrade paths, if a measurement shows a limit

None of these was run. Each needs an owner decision.

| Step | Commands | Risk | Rollback |
| --- | --- | --- | --- |
| Pick up kernel security updates | `sudo apt update && sudo apt install --only-upgrade linux-generic` then reboot | A reboot interrupts the host's runners and containers. The new kernel can regress other drivers (Intel X710, wireless). | Select the previous kernel in GRUB; `7.0.0-44-generic` and earlier remain installed. |
| Newer mainline features (USB4STREAM, kernel 7.2 or later) | Ubuntu 26.04 publishes `linux-image-7.3.0-*-oem` packages. Install only a specific image: `sudo apt install linux-image-7.3.0-1007-oem` (apt pulls its modules), and confirm the stream option with `grep USB4_STREAM /boot/config-7.3.0-1007-oem` first | OEM kernels target OEM-certified hardware and are not validated for this board. USB4STREAM is not in 7.0 or 7.1 (the `stream.c` source is absent at those tags) and appears at v7.2. It is a raw `/dev/tbstreamN` data path, not a throughput fix for IP networking. | Boot the previous kernel from GRUB; `sudo apt remove linux-image-7.3.0-1007-oem`. |
| Controller firmware | Check the vendor's support page for a BIOS later than 1.26 and read its release notes for Thunderbolt or USB4 fixes. The BIOS write is a vendor tool step. | A failed BIOS flash can leave the board unbootable. fwupd shows the BIOS SPI region as locked. | Vendor recovery procedure only. Record the current settings and BIOS version first. |

Do not boot a non-Ubuntu or out-of-tree kernel for this purpose. The out-of-tree USB4
RDMA projects listed in [rdma-preview.md](rdma-preview.md) target other hardware.

## Enabling the Windows NetworkDirect preview, if the owner wants it

Not run on any host. Microsoft's own guidance is to use dedicated test PCs, and both
Windows hosts here are daily-use machines with BitLocker on.

| Step | Command or action | Risk | Rollback |
| --- | --- | --- | --- |
| 1. Reach the preview build | Move the host to the Experimental (Future Platforms) channel and install 29716.1001 or later. Microsoft's release note names 29704.1002 as the minimum and its setup post names 29716.1001. | Experimental builds are unstable. A channel change on an installed Windows can need a clean install; check Microsoft's Insider channel documentation first, since this was not verified. | Reinstall from a retail image. |
| 2. Protect the BitLocker key | Escrow the recovery key, then `Suspend-BitLocker -MountPoint C: -RebootCount 2` | Turning Secure Boot off changes boot measurements and can trigger a recovery prompt. | `Resume-BitLocker -MountPoint C:` |
| 3. Enable the feature and test signing | `reg add HKLM\SYSTEM\CurrentControlSet\Services\Usb4HostRouter\Parameters /v EnableInterDomainRdma /t REG_DWORD /d 1 /f` and `bcdedit /set testsigning on` | Test signing weakens driver signature enforcement. | `reg delete HKLM\SYSTEM\CurrentControlSet\Services\Usb4HostRouter\Parameters /v EnableInterDomainRdma /f` and `bcdedit /set testsigning off` |
| 4. Turn Secure Boot off in firmware | Firmware setup, then reboot. Microsoft requires it while test signing is on. | See step 2. | Turn Secure Boot on again after step 3's rollback. |
| 5. Install the provider and verify | The open-source NetworkDirect provider from Microsoft, the same build and provider on both PCs, then `ndping` and `ndtput` as in [rdma-preview.md](rdma-preview.md) | Unsigned preview binaries. | Uninstall the provider. |

Re-run the Windows assessment after step 5. The USB4 adapter will still be absent from
`Get-NetAdapterRdma`; the success evidence is the preflight reaching
`OperatorReviewRequired` and the `ndping` and `ndtput` results, not an SMB Direct row.

## Stock-OS transport and load-latency profile (2026-12-19)

Controlled loopback-free profiling between two enrolled Windows 11 hosts over a
direct 40 Gbit/s bonded USB4NET link (Secure Boot enabled on both endpoints)
separated benchmark artifacts from transport limits:

### Concurrent TCP duplex vs single-process `--bidir`

| TCP trial (source-bound IPv4, receiver-measured) | Host A -> Host B | Host B -> Host A |
| --- | ---: | ---: |
| Separate one-way `iPerf3 -P 1` | 12.16 Gbit/s | 10.15 Gbit/s |
| Single `iPerf3 --bidir -P 4` process (default writes) | 0.029 Gbit/s | 18.68 Gbit/s |
| Single `iPerf3 --bidir -P 4` process (16 KiB writes) | 3.30 Gbit/s | 14.10 Gbit/s |
| Two independent simultaneous `iPerf3 -P 4` processes (default writes, ~10 s overlap) | **18.43 Gbit/s** | **18.80 Gbit/s** |
| Native NTTTCP independent one-way (450 MB budget, 1 flow, 60 KB writes) | 2.84 Gbit/s | 13.64 Gbit/s |
| Native NTTTCP simultaneous (450 MB budget, 1 flow, 60 KB writes) | 3.15 Gbit/s | 11.40 Gbit/s |

The severe 29 Mbit/s asymmetry occurs only inside single-process
`iPerf3 --bidir`; two independent concurrent `iPerf3 -P 4` sender/receiver
pairs reached **18.43 / 18.80 Gbit/s** simultaneously. Hardware throughput
profiles should therefore run **two independent concurrent TCP flows** with
source/interface binding, byte-counter checks, and measured overlap, keeping
single-process `--bidir` labeled separately.

### Loaded latency and paced UDP

- **ICMP round-trip p95 under bulk load**: rose from **4 ms / 2 ms** (idle,
  post-load baseline) to **41 ms / 44 ms** during single-process duplex trials.
  Bulk transfers running alongside interactive or realtime workloads must be
  rate-limited and gated on p95/p99 latency and measured loss rather than peak
  goodput alone.
- **Paced UDP**:
  - `20 Mbit/s` requested: **19.94 / 19.97 Mbit/s** offered, **0% loss**,
    **0.053 / 0.064 ms** jitter.
  - `250 Mbit/s` requested: Host A -> Host B reached **249.41 Mbit/s** offered
    with **6.79% receiver loss**; Host B -> Host A offered only **156.48 Mbit/s**
    with **0% receiver loss**. Always report sender offered rate separately from
    requested bitrate so sender under-generation is never confused with receiver
    drop. Evaluate socket-level Windows UDP segmentation/coalescing (USO/URO)
    strictly on test sockets before considering system-wide changes.

### Capture layer boundary

- **Windows Packet Monitor (`Pktmon`)** + offline **TShark/Wireshark** decoding
  captures USB4NET NIC traffic cleanly **without Npcap**. Use
  [`Tools/SystemScripts/Networking/Invoke-Usb4PktmonCapture.ps1`](../../Tools/SystemScripts/Networking/Invoke-Usb4PktmonCapture.ps1)
  for bounded packet-prefix capture (default 128 bytes, which may include
  application payload; up to 1514 bytes for full frames; `-DryRun` by default,
  active-session guard, and optional `-ConvertToPcapng`).
- **USBPcap** captures peripheral USB requests and is the wrong layer for
  host-to-host USB4NET traffic.
- USB4 router ETW rundown snapshots confirmed controller paths and reported zero
  HEC/logical-layer errors at sampled ports; empty rundowns must remain
  distinguished from captured events.

### Stock-OS transport selection (keeping Secure Boot enabled)

| Traffic class | Recommended stock-OS transport | Notes |
| --- | --- | --- |
| Telemetry and paced media | Paced UDP or authenticated **QUIC (MsQuic) datagrams** | Bound to enrolled peer addresses with bounded queues and loaded-latency gates |
| Control plane and reliable transfers | Authenticated **QUIC (MsQuic) reliable streams** | Multiplexed streams avoid head-of-line blocking without disabling Secure Boot |
| File transfers | Standard **SMB** or **SSH** | SMB reports RDMA and RSS unavailable on tested USB4NET adapters; SMB Direct requires a separately qualified RDMA provider |
| Linux-to-Linux raw streams | Upstream `USB4STREAM` (`/dev/tbstreamX`) | Run `pcai-tb stream-preflight` first; requires matching signed kernel ABI and reconnect integrity evidence |

References:
[MsQuic API docs](https://microsoft.github.io/msquic/msquicdocs/docs/API.html) ·
[Windows UDP socket options](https://learn.microsoft.com/en-us/windows/win32/winsock/ipproto-udp-socket-options) ·
[Packet Monitor](https://learn.microsoft.com/en-us/windows-server/networking/technologies/pktmon/pktmon) ·
[USB4 ETW rundown events](https://learn.microsoft.com/en-us/windows-hardware/design/component-guidelines/usb4-tracelogging-rundown-events)

## Why no further automation

`Get-PcaiUsb4RdmaReadiness.ps1` already covers the NetworkDirect prerequisites, and a
second script for the same facts would drift from it. The one gap was the SMB side, which
`Get-PcaiUsb4SmbDirectCapability.ps1` fills with a pure assessment function and unit
tests with a positive control and with failed-query cases, so a provider error is never reported as "no RDMA".
Linux link state stays a short shell recipe above, because
`pcai-tb` owns the Linux stream and link probes.
