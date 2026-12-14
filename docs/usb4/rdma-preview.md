# USB4 NetworkDirect preview qualification

Run the [read-only preflight](../../Tools/SystemScripts/Networking/Get-PcaiUsb4RdmaReadiness.ps1)
on each Windows endpoint. It identifies the Microsoft preview prerequisites and
can check one direct route through Windows' selected interface. Its result is a
local observation. Repeat across both endpoints and keep application and
transport results with the exact source and binary hashes.

    pwsh -NoProfile -File Tools/SystemScripts/Networking/Get-PcaiUsb4RdmaReadiness.ps1
    pwsh -NoProfile -File Tools/SystemScripts/Networking/Get-PcaiUsb4RdmaReadiness.ps1 -PlanPath ./fresh-route-plan.json -PeerHost $peer

The Microsoft USB team's December 4 setup guide specifies Experimental (Future
Platforms) build `29716.1001` or later. PC-AI uses that deployment floor. The
Insider notes name `29704.1002`, which the Microsoft llama.cpp sample tested
with an earlier provider commit. The preflight recognizes `29716.1001` by
default and reports **PublishedBuildRequired** for later builds until supplied
an exact published `-PublishedBuild` pin. It reports the observed edition and
build and any local Insider branch hint. Confirm the actual channel and use the
same build and provider revision across the pair before testing.
[Microsoft setup guide](https://techcommunity.microsoft.com/blog/microsoftusbblog/introducing-rdma-over-usb4%C2%AE-on-windows-run-larger-local-ai-models-across-pcs/4574602) ·
[Windows Insider notes](https://learn.microsoft.com/en-us/windows-insider/release-notes/experimental-future-platforms/preview-build-29716-1001) ·
[Microsoft sample baseline](https://github.com/microsoft/llama.cpp-nd-usb4/blob/master/tools/rpc/README.md#networkdirect-transport).

A build at the floor, the feature flag, the required Secure Boot observation and
a matched route can reach **OperatorReviewRequired**. Test signing, provider
registration, and a reboot after setting the flag need separate lab evidence on
each host. The preflight writes no configuration, installs no provider and runs
no network probe.

The `rdmaDeviceInterfaces` observation counts currently present interfaces for
the USB4 RDMA class used by Microsoft's provider. The local Windows probe reads
the class through Configuration Manager using the system DLL. It returns
**Present** with a count, **Absent** for a successful empty list, or
**Unavailable** when the query or list validation fails. It bounds allocation
and retries if a device arrives while the list is being read. The report omits
device paths and uses **NotCollected** on Linux.
[Windows Configuration Manager](https://learn.microsoft.com/en-us/windows/win32/api/cfgmgr32/nf-cfgmgr32-cm_get_device_interface_listw) ·
[Microsoft provider enumeration](https://github.com/microsoft/windows-usb4-rdma/blob/v0.1.1/src/ndprov/ndprov.cpp#L4695-L4774).

The count is host-scoped. The provider matches each RDMA interface's LUID to
the selected local IP when it resolves an adapter. Inspect the Winsock provider
registration and query the exact USB4 address before testing the chosen edge.
The preflight leaves admission and transfer qualification independent of the
count. For a local cross-check, run the following Windows inventory command.
[Provider address resolution](https://github.com/microsoft/windows-usb4-rdma/blob/v0.1.1/src/ndprov/ndprov.cpp#L4832-L4884) ·
[PnPUtil syntax](https://learn.microsoft.com/en-us/windows-hardware/drivers/devtest/pnputil-command-syntax).

```powershell
pnputil.exe /enum-interfaces /enabled /class '{F2E7CE00-5BD5-4E0C-B4A0-4A2D3FCCE7A3}'
```

## Test sequence

Start with the [USB4NET TCP hardware test](hardware-testing.md) on a direct, qualified
pair. Record both endpoint identities, adapter and driver versions, link rate,
MTU and tool versions. Run one-way tests in each direction and a simultaneous
bidirectional test. Capture receiver goodput per direction, latency under load,
CPU, retransmits and interface counter deltas. Repeat after a cable replug and
record time to link observation, route recovery and application reconnect
separately. Keep cable, ports, MTU and workload fixed when comparing transports.
[iperf3 options and result formats](https://software.es.net/iperf/invoking.html).

1. Use matching builds, drivers and exact provider artifacts on dedicated test
   hosts. Microsoft requires test signing and Secure Boot changes for this
   preview. Keep these firmware and boot settings outside normal fleet
   deployment. Verify the upstream archive checksum and retain the installed
   provider hash separately from Git or Authenticode evidence. The `v0.1.1`
   x64 and ARM64 archives contain unsigned user-mode preview binaries. Windows
   supplies the USB4 drivers. Visual Studio and the Windows SDK are source-build
   prerequisites for the provider.
   [Provider source](https://github.com/microsoft/windows-usb4-rdma/tree/v0.1.1) ·
   [Provider release](https://github.com/microsoft/windows-usb4-rdma/releases/tag/v0.1.1).
2. Use a direct cable between each test pair. A three-host full mesh has three
   direct cables and one nonoverlapping /30 per cable. Recollect each endpoint
   through [fabric observation](fabric-topology.md) and produce a
   [current route plan](multi-hop-routing.md). The preflight rejects routed
   paths, expired observations, ambiguous edges, changed adapter GUID or MAC,
   a nonmanual source address and a Windows route choosing another interface.
   It evaluates the local path to the peer. Run it at the other endpoint to
   evaluate the return path.
3. Confirm each endpoint's provider and adapter with ndprov_install dump
   and ndadapterinfo. The preview provider implements two-sided send and receive.
   Use bounded ndping, one-shot ndlat and ndtput
   listeners, and test both directions. Record Windows build, provider SHA-256,
   host and adapter identity, test flags, payload sizes, latency distribution,
   receiver goodput, CPU and errors. Measure TCP over the same interfaces and
   verify counter deltas. A vendor example, IP reachability or SMB Direct check
   alone supplies a different evidence scope.
   [Microsoft benchmark reference](https://github.com/microsoft/windows-usb4-rdma/blob/v0.1.1/docs/test-suite-reference.md).
4. Repeat after cable removal and reconnection. Measure time to patched route
   observation and application reconnect separately. The preview transport
   leaves reconnection to the application. For distributed model tests keep
   identical branches and binaries, endpoint revision, model quantization,
   context and split fixed across the TCP and NetworkDirect runs. The Microsoft
   sample negotiates TCP fallback. Verify NetworkDirect in both endpoint traces
   before treating a successful run as RDMA. Compare both
   against local-only inference when the model fits. Record time to first token,
   tokens per second and transport bytes per token. Record a larger model that
   only fits across the pair as a separate capacity result.
   [Microsoft llama.cpp sample](https://github.com/microsoft/llama.cpp-nd-usb4).

## Linux and mixed fleets

Windows USB4NET and Linux ThunderboltIP provide the common IP path for mixed
peers. Use source-bound ICMP to measure reachability and RTT. For UDP, measure
receiver goodput, loss and jitter at a stated offered rate. iperf3 also uses a
TCP control connection, so scope both protocols to the tested interface, local
address, peer address, and port. ICMP and UDP results characterize the IP link.
[iperf3 invocation reference](https://software.es.net/iperf/invoking.html).

On Linux, choose experiments by what the application needs to test.

Run `pcai-tb stream-preflight --compact` on each candidate Linux endpoint. It
reports visibility of the kernel control directory, module entries, and
`/dev/tbstreamN` character devices. An unavailable or incomplete scan stays
explicit. Device entries can appear before a peer attaches. The probe leaves
stream devices unopened because the first open can allocate DMA rings.

| Candidate | Qualification scope |
| --- | --- |
| [Upstream USB4STREAM](https://docs.kernel.org/admin-guide/thunderbolt.html#streaming-data-directly-over-thunderbolt-cable) | Raw Linux-to-Linux host streams via `/dev/tbstreamX`. Check the installed kernel's `CONFIG_USB4_STREAM` and match its userspace ABI on both endpoints. Verify payload hashes in both directions and repeat after reconnect. |
| [Soft-RoCE and Soft-iWARP](https://github.com/linux-rdma/rdma-core/blob/master/MAINTAINERS) | Linux verbs application compatibility over IP on USB4NET. Qualify the software provider on both ends and compare against the same-link TCP baseline. |
| [Hellas Thunderbolt verbs](https://github.com/hellas-ai/thunderbolt-ibverbs) | Out-of-tree Linux kernel modules and userspace. Pin matching module and userspace revisions on two lab hosts, then verify the selected device and actual verbs traffic. |
| [Strix Halo USB4 driver](https://github.com/hyukudan/strix-halo-usb4-driver) | Out-of-tree kernel patches for AMD Strix Halo, including an experimental DMA-BUF path. Use the project's exact kernel baseline and matching test hardware. |

Use a maintained kernel or distribution backport for USB4STREAM. Map the
configured stream's `index` to its local device and preserve enrolled peer
identity independently of the node number. A managed data path needs bounded
nonblocking I/O, partial-transfer handling and requalification after hangup.
Run IP forwarding and internet passthrough on the qualified network transport.
[USB4STREAM driver](https://github.com/torvalds/linux/blob/v7.2/drivers/thunderbolt/stream.c) ·
[Maintained Linux releases](https://www.kernel.org/) ·
[Strix Halo peer measurements](https://github.com/jyatesdotdev/strix-rdma#status).

The Microsoft preview preflight returns **UnsupportedPlatform** on Linux.
Windows NetworkDirect to Linux USB4STREAM or verbs remains unqualified. Keep
conventional RoCE over an RDMA-capable Ethernet NIC as a separate result.

The [CLI controls](../../Native/pcai_core/pcai_tb_cli/tests/stream_preflight_cli.rs)
exercise the report and option boundaries on Windows and Linux. The
[Linux fixtures](../../Native/pcai_core/pcai_tb_cli/src/stream_preflight.rs)
exercise kernel-path and device-entry classification without a live stream.
[Native test review](../../Native/pcai_core/pcai_tb_cli/tests/stream-preflight-review.json).

The [preflight unit tests](../../Tests/Unit/PcaiUsb4RdmaReadiness.Tests.ps1) use
a sanitized route-plan fixture and simulated Windows interfaces. They require
PowerShell 7.2 or later and can run on Windows or Linux. They exercise blocked
and matched direct routes without a live driver, network or provider.
[Preflight test review](../../Tests/Unit/pcai-usb4-rdma-preflight-review.json) ·
[Device-interface test review](../../Tests/Unit/pcai-usb4-rdma-interface-review.json).
