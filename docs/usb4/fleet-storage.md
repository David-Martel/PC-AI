# Fleet storage and compute over USB4

This page records how dtm-p1gen9 (the stm32n6570 bench host) uses dtm-super-nuc and
dtm-p1gen7 over USB4 for bulk storage and compute: what was measured, what was
configured, and how to revert each change. Owner direction, 2026-11-30: use the
spare storage, compute and memory of the local machines over USB4/Thunderbolt.
The address plan comes from [multi-hop routing](multi-hop-routing.md) and the
adapter behaviour from [fabric topology](fabric-topology.md).

**Current deployment check, December 23.** The Gen 9 resolves the NUC on
a verified direct USB4 link. The earlier forwarded benchmark coincided
with a NUC bugcheck in IPv4 fragmentation. Forwarding is off. Use the
[SSH resolver](../networking/ssh-resolution.md) for per-connection path
selection and the verified SSH relay between laptops. The following
historical adapter names, interface numbers and static routes are observations.
Do not reapply them after changing a cable.

## Topology (observed 2026-11-30)

```text
dtm-p1gen9 "Ethernet 22" ==USB4== "Ethernet 3" dtm-super-nuc "Ethernet" ==USB4== "Ethernet 12" dtm-p1gen7
            (USB4 P2P, 20 Gbps)        (forwarding on)             (USB4 P2P, 20 Gbps)
```

- **No direct link between dtm-p1gen9 and dtm-p1gen7.** dtm-p1gen9 reaches
  dtm-p1gen7 through dtm-super-nuc, which already had IPv4 forwarding enabled on
  both of its USB4 interfaces.
- **Addressing.** Each segment uses the PC-AI pairwise /30 from
  `compute_commutative_pairwise_ipv4`. dtm-super-nuc and dtm-p1gen7 still held
  their halves. dtm-p1gen9 had lost its half when the adapter re-enumerated
  (Ethernet 22 had only APIPA), which is the half-configured /30 that
  [multi-hop routing](multi-hop-routing.md#why-the-november-21-2026-hub-topology-broke)
  describes.
- **Name for the USB4 end.** The dtm-p1gen9 hosts file maps `dtm-super-nuc-tb`
  to dtm-super-nuc's end of that /30. SSH uses the link-local alias
  `dtm-super-nuc-usb4` in `~/.ssh/config.local.d/73-nuc-usb4.conf`.

## Historical throughput

Keep storage and benchmarks on verified direct links. A Windows forwarding host
restarted during a routed transfer. Earlier rates do not establish that the
forwarding path is safe under load. Keep an independent management connection
and leave the [transit list](multi-hop-routing.md) empty during recovery.

All runs went from dtm-p1gen9 on 2026-11-30. The NUC's CI runner load during
the runs was not recorded. iperf3 used 4 streams for 10 s. The SMB runs copied a 4 GiB file of random
bytes: writes used write-through, and reads were discarded, so a read may have
come from the server's cache.

| Path | Raw TCP up / down | SMB write / read |
| --- | --- | --- |
| dtm-p1gen9 to dtm-super-nuc, USB4 direct | 20.8 / 17.8 Gbit/s | 2.42 / 2.51 Gbit/s |
| dtm-p1gen9 to dtm-p1gen7, USB4 through dtm-super-nuc | 19.9 / 19.1 Gbit/s | not measured (no share) |
| dtm-p1gen9 to dtm-super-nuc, tailnet (the default route) | not measured | 0.41 / 0.31 Gbit/s |

**SMB uses about an eighth of the USB4 link.** Both ends report the USB4
adapter as not RSS-capable, and both servers require SMB signing.
- After the route to dtm-p1gen7 was added, SMB multichannel opened a second
  channel to the NUC's other USB4 address over the same link and source address.
- A re-run then gave 2.06 / 2.48 Gbit/s, so the second channel adds nothing.
- SMB over USB4 is still about 6x the tailnet route.
- Disabling the signing requirement would likely raise it further, but that is
  a security trade-off for the owner to decide.

**The NIC speed Windows reports decides the SMB route.** The tailnet adapter
reports 100 Gbit/s, so without a constraint SMB multichannel picks the tailnet
over USB4. Check the path in use with
`Get-SmbMultichannelConnection -ServerName dtm-super-nuc`.

### Repeatable Gen9 read check

On December 1, the live `N:` mapping negotiated signed SMB 3.1.1. Windows
selected two TCP channels on the same 20 Gbit/s USB4 adapter. The local
endpoint was `192.0.2.1` and the peer addresses were `192.0.2.2` and
`192.0.2.3`. The existing constraint selected `Ethernet 22` at ifIndex
66. The USB4 adapters reported neither RSS nor RDMA.

An initial 384 MiB read using three distinct 128 MiB slices reached a median
241.2 MiB/s and a peak 292.0 MiB/s. The USB4 adapter received 404,220,532 bytes
while the application read 402,653,184 bytes. A separate trial with 128 MiB per
reader reached 286.9, 512.7, and 285.2 MiB/s with one, two, and four readers.
The equal-size control below held the application read at 256 MiB per run.

| Offset of existing sample | One reader | Two readers | Four readers |
| --- | ---: | ---: | ---: |
| 1,536 MiB, run order 1 → 2 → 4 | 53.7 MiB/s | 78.8 MiB/s | 225.3 MiB/s |
| 1,792 MiB, run order 4 → 2 → 1 | 77.1 MiB/s | 383.1 MiB/s | 239.8 MiB/s |
| 1,536 MiB, rerun 1 → 2 → 4 | 226.8 MiB/s | 487.8 MiB/s | 457.7 MiB/s |
| 1,792 MiB, rerun 4 → 2 → 1 | 168.5 MiB/s | 475.6 MiB/s | 484.6 MiB/s |

Two readers beat one in all four equal-size runs. Two and four each led at
two offsets or reruns. Start an independent-file bulk
workload at two workers and measure its own rate before increasing concurrency.
The NUC's concurrent load and server cache were uncontrolled. Signing and the
existing disconnected-link tailnet fallback stayed in place. Keep incremental
build working sets on local disk and use `N:` for disposable bulk staging.

Run the following in a fresh PowerShell 7 session able to see `N:`. Verify
the live selected path first. If the adapter was re-enumerated, resolve its
current name with `Get-SmbMultichannelConnection` and use that name consistently
in the counter reads. The sample must be an existing ordinary archive file
at least 2 GiB. The command performs six bounded runs against that file and
discards their contents. Windows uncached file handles and aligned 1 MiB
buffers bypass client file caching. The adapter counter includes SMB overhead
and any other concurrent link traffic. [Win32 file buffering](https://learn.microsoft.com/en-us/windows/win32/fileio/file-buffering)

```powershell
Get-SmbMultichannelConnection -ServerName dtm-super-nuc |
    Select-Object Selected, ClientInterfaceFriendlyName, ClientIpAddress, ServerIpAddress, TcpConnectionCount
$ErrorActionPreference='Stop'
$f=Get-ChildItem -LiteralPath 'N:\obs-archive' -Depth 1 -File | Where-Object Length -ge 2147483648 | Sort-Object Length -Descending | Select-Object -First 1
if(-not $f -or -not $f.FullName.StartsWith('N:\obs-archive\',[StringComparison]::OrdinalIgnoreCase)){throw 'No approved pre-existing large sample'}
Add-Type -TypeDefinition @'
using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.ComponentModel;
using System.Threading.Tasks;
using Microsoft.Win32.SafeHandles;
public static class UsbSmbParallel {
 [DllImport("kernel32", CharSet=CharSet.Unicode, SetLastError=true, EntryPoint="CreateFileW")]
 static extern SafeFileHandle Open(string path,uint access,uint sharing,IntPtr security,uint mode,uint flags,IntPtr templateFile);
 [DllImport("kernel32",SetLastError=true)] static extern IntPtr VirtualAlloc(IntPtr a, UIntPtr size,uint allocation,uint protect);
 [DllImport("kernel32",SetLastError=true)] static extern bool VirtualFree(IntPtr a, UIntPtr size,uint type);
 [DllImport("kernel32",SetLastError=true)] static extern bool ReadFile(SafeFileHandle file,IntPtr buf,int wanted,out int bytes,IntPtr over);
 [DllImport("kernel32",SetLastError=true)] static extern bool SetFilePointerEx(SafeFileHandle file,long offset,out long value,uint method);
 static void Check(bool ok) { if(!ok) throw new Win32Exception(Marshal.GetLastWin32Error()); }
 static void Read(string path,long offset,int count) {
  const int chunk=1048576;
  using(var file=Open(path,0x80000000,7,IntPtr.Zero,3,0x28000000,IntPtr.Zero)) {
   Check(!file.IsInvalid);
   long position; Check(SetFilePointerEx(file,offset,out position,0)); Check(position==offset);
   IntPtr block=VirtualAlloc(IntPtr.Zero,(UIntPtr)chunk,0x3000,4); Check(block!=IntPtr.Zero);
   try {
    for(var i=0;i<count;i++) {
     int read; Check(ReadFile(file,block,chunk,out read,IntPtr.Zero));
     if(read!=chunk) throw new InvalidOperationException("Short remote read");
    }
   } finally { VirtualFree(block,UIntPtr.Zero,0x8000); }
  }
 }
 public static double ParallelRead(string path,long offset,int readers) {
  var sw=Stopwatch.StartNew();
  int blocks=256/readers;
  Parallel.For(0,readers,i=>Read(path,offset+(i*1048576L*blocks),blocks));
  sw.Stop();
  return sw.Elapsed.TotalSeconds;
 }
}
'@
$tests=@([pscustomobject]@{Readers=1;OffsetMiB=1536},[pscustomobject]@{Readers=2;OffsetMiB=1536},[pscustomobject]@{Readers=4;OffsetMiB=1536},[pscustomobject]@{Readers=4;OffsetMiB=1792},[pscustomobject]@{Readers=2;OffsetMiB=1792},[pscustomobject]@{Readers=1;OffsetMiB=1792})
@(foreach($t in $tests){
 $before=Get-NetAdapterStatistics -Name 'Ethernet 22'
 $elapsed=[UsbSmbParallel]::ParallelRead($f.FullName,([long]$t.OffsetMiB)*1MB,$t.Readers)
 $after=Get-NetAdapterStatistics -Name 'Ethernet 22'
 [pscustomobject]@{Readers=$t.Readers;OffsetMiB=$t.OffsetMiB;ReadMiB=256;MiBs=[math]::Round(256/$elapsed,1);USB4WireMiB=[math]::Round(($after.ReceivedBytes-$before.ReceivedBytes)/1MB,2)}
})|ConvertTo-Json -Compress
```

The same inventory found 44.4 GiB free on Gen9 `C:` and 23.4 GiB on the
ReFS `T:` Rust cache. Gen9 `K:` had 934.3 GiB free on FAT32. Keep single
files of 4 GiB or larger and ACL-sensitive data on an
appropriate volume. NUC `C:`, which hosts `fleet-bulk`, had 357.6 GiB free.
Work had 639.6 GiB free on `F:`, 142.3 GiB on `C:`, 51.1 GiB on `T:`,
and 279.8 GiB of 12,889.4 GiB on `R:`. Work `F:` is capacity available
to jobs running there. The signed QNAP archive UNC reopened successfully
through the existing mapping, and the archive volume reported 89% used and
about 2.05 TiB free. Preserve the existing backup admission threshold and
use the NUC scratch share for disposable transfers.

## Storage: `N:` is `\\dtm-super-nuc\fleet-bulk`

| Item | Setting | Revert |
| --- | --- | --- |
| Share on dtm-super-nuc | `fleet-bulk` at `C:\fleet-bulk` (Samsung 990 PRO 2 TB, about 380 GB free), full access for `dtm-super-nuc\david`, caching off. A Read grant for `dtm-super-nuc\fleet-rdp` was added on 2026-12-10 to restore SMB access, since dtm-p1gen9's saved credential for this host is `fleet-rdp` | `Remove-SmbShare fleet-bulk` (the folder and its data stay); `Revoke-SmbShareAccess -Name fleet-bulk -AccountName 'DTM-SUPER-NUC\fleet-rdp' -Force` removes only the Read grant |
| Firewall on dtm-super-nuc | `PCAI-FleetBulk-SMB-USB4`: TCP 445 on Ethernet 3 from the dtm-p1gen9 /30 only; `PCAI-FleetBulk-SMB-Tailnet`: TCP 445 on Tailscale from the tailnet range | `Remove-NetFirewallRule -Name PCAI-FleetBulk-SMB-*` |
| Mapping on dtm-p1gen9 | `net use N: \\dtm-super-nuc\fleet-bulk /persistent:yes`, using the stored `dtm-super-nuc` credential. The mapping was absent on 2026-12-11 (no drive and no persistent entry); see [fleet SMB shares](../networking/fleet-smb-shares.md) | `net use N: /delete` |
| Route pinning on dtm-p1gen9 | `New-SmbMultichannelConstraint -ServerName dtm-super-nuc -InterfaceAlias <USB4 adapter>` | `Remove-SmbMultichannelConstraint -ServerName dtm-super-nuc` |
| Address on dtm-p1gen9 | dtm-p1gen9's half of the /30, on the USB4 adapter | `Get-NetIPAddress -InterfaceAlias <USB4 adapter> -PrefixOrigin Manual -PrefixLength 30 \| Remove-NetIPAddress` |
| Self-repair on dtm-p1gen9 | Scheduled task `\PC-AI\Repair-NucUsb4Storage` runs `%ProgramData%\pcai-usb4-storage\Repair-NucUsb4Storage.ps1` as SYSTEM at startup and every 10 min | `Unregister-ScheduledTask -TaskPath \PC-AI\ -TaskName Repair-NucUsb4Storage` |
| Diagnostic name on dtm-p1gen9 | LinkNames publishes `dtm-super-nuc-tb` after a verified direct IPv4 selection and withdraws it on a miss. Use the server name for SMB authentication. | Stop the owner before editing its records. Preserve unrelated names. |

**Why the share is mapped under the bare name.** The mapping uses
`dtm-super-nuc` with a multichannel constraint instead of `\\dtm-super-nuc-tb`.
The shared Microsoft-account credential is stored for the bare name, and a
credential saved for the `-tb` alias was refused; that credential was deleted
again. The constraint moves the data path onto USB4 while authentication keeps
the existing credential.

**`N:` was mapped from an elevated session.** A non-elevated process may not
see the drive letter, so use the UNC path `\\dtm-super-nuc\fleet-bulk` in tools
and scripts.

**Storage repair after re-enumeration.** An interface index can be reused.
A sole Up adapter can lead to a different machine. The task never removes a
pre-existing address to make room for a replacement. If another interface
holds the address or a route overlaps the candidate subnet, retain the
existing configuration and check its owner before retrying.

With `-PinnedPeer`, the protected resolver selects the USB4 endpoint and
derives both IPv4 addresses from the current registry. Its
[public-key probe](../networking/ssh-resolution.md#what-the-probe-proves-and-what-it-does-not)
alone cannot prove that the peer holds the private key. The task runs
Windows OpenSSH against the selected address with the enrolled alias and
strict known-host checking. It requires the exact Ed25519 fingerprint
and completion of the signed key exchange before associating the observed
neighbor with a live interface GUID. The client uses no credentials and
opens no shell. The peer may record a failed login for `pcai-usb4-probe`.
The interface, route, pair and peer must still agree after the SMB port
probe. Replacing a dock can change the MAC without changing the SSH key.
The old JSON IP and MAC values are still required for legacy compatibility
but do not select the interface in pinned mode.

Without the switch, adding a missing address requires a single matching
adapter and a Reachable neighbor at the configured peer IP with the configured
MAC. An existing direct /30 can recover with a cold neighbor cache. The
source-bound TCP probe must leave a matching Reachable neighbor, and the
route must still go directly through the same interface.

Both modes wait for duplicate address detection and release the server's
stale constraint when no path qualifies. On failure the task rolls back its
new active-store address and independently attempts to restore DHCP even
if address removal fails. Each step checks the adapter GUID again and
reports cleanup errors. A successful TCP probe
does not prove SMB authentication or access to any share.

The default log is `%ProgramData%\pcai-usb4\repair-nuc-usb4-storage.log`.
Check the scheduled task's `-LogPath` for a deployment override.

**Source and peer file.** The script is tracked at
[`Tools/SystemScripts/Machine/Repair-NucUsb4Storage.ps1`](../../Tools/SystemScripts/Machine/Repair-NucUsb4Storage.ps1)
and tested by [`Tests/Unit/RepairNucUsb4Storage.Tests.ps1`](../../Tests/Unit/RepairNucUsb4Storage.Tests.ps1)
(mocked adapters, addresses and constraints; nothing on the host is touched, and the dry-run and address-readiness cases are covered). It holds no address
literal. The peer name, the two /30 addresses and the peer's USB4 MAC come from
`%ProgramData%\pcai-usb4\nuc-storage-peer.json`, which is admin-writable; start from
[`nuc-storage-peer.example.json`](../../Tools/SystemScripts/Machine/nuc-storage-peer.example.json).
**Deploying the optional authenticated mode.** Keep the installed task script,
configuration, working directory and log under administrator control. Back up
the installed script and export the task definition first. The SYSTEM task must
never execute a script in a user-writable checkout. Check the existing path
and permissions on each machine before changing the task.

1. Provision `%ProgramData%\pcai-usb4\bin` with `pcai-tb.exe`,
   `link-peers.json` (fleet registry), `link-pins` (OpenSSH known hosts)
   and `link-names.json` (a `pins` object mapping canonical names to SSH
   SHA-256 fingerprints). Verify public keys independently. The directory
   and files require administrator or SYSTEM ownership and write access
   restricted to those principals. The Windows OpenSSH client under
   `System32\OpenSSH` must support quiet mode with `LogVerbose` for
   `verify_host_key` and `kex_input_newkeys`. The task expects those two
   local records from the same child process in order. Timeout, unexpected
   output or a changed log format prevents provisioning.
2. Run `Repair-NucUsb4Storage.ps1 -ConfigPath <peer.json> -PinnedPeer -DryRun`
   for an offline preview. It does not probe, change addresses or write a log.
   For a live read-only check, dot-source the trusted script, then run
   `Get-NucPinnedLink -Config (Read-NucStorageConfig -Path <peer.json>)`.
   Verify the adapter GUID and pair against the current connection.
3. Add `-PinnedPeer` to the installed task's arguments only after verification.
   A missing pin or untrusted resolver cannot silently select the legacy path.
   For rollback, restore the saved task definition and matching script after
   checking for intervening changes. Check the current route and SMB access
   separately. Windows can take up to the configured `-AddressReadySeconds`
   (default 15) before an added address becomes usable.

**What was tested and what was not.**
- One test pointed the constraint at an APIPA-only adapter (`Ethernet 20`) and
  dropped the session. The share stayed reachable, still over USB4. A
  constraint naming an unusable interface therefore did not block SMB in that
  test, although an existing session may have survived the drop.
- The repair run then moved the constraint back to the USB4 adapter.
- A real re-plug has not been tested.

The observed Gen 9 task runs the ProgramData copy listed above. The
[source tests and reviewed selectors](../../Tests/Unit/repair-nuc-usb4-storage-review.json)
cover owner collisions, changed identity, rollback and control cases.

### What goes on `N:`

- Put cold, large and re-creatable data here: archived build trees, large
  captures and tool caches.
- `N:\tools\iperf3` holds the iperf3 copy used for the measurements above.
- The NUC has one SSD with no redundancy. Unique evidence belongs on the QNAP
  `fleet-archive` share (`\\nas83e0d7.vpn.dtmventures.com\fleet-archive`), which
  is the canonical archive. Keep one canonical copy rather than a second archive
  here.

### stm32n6570 data moved off C: on dtm-p1gen9

These originals in `C:\codedev\stm32n6570\logs` were deleted only after every
file's SHA-256 matched the QNAP archive manifest and the archived copy existed
with the same size. That manifest is
`fleet-archive/dtm-p1gen9/stm32n6570-logs/MANIFEST-run-001.sha256`
(sentinel-utils #1674). Each emptied tree has a `MOVED.md` pointer.

| Removed from C: | Files | Size | Canonical copy |
| --- | --- | --- | --- |
| `logs/repo-cleanup/review-worktree/files/*` except `files/logs` | 29,760 verified together with the rows below | about 11.6 GiB | QNAP `fleet-archive` |
| `logs/cad-gpu-review`, `cad-integration`, `cad-project`, `cad-review` | (included above) | about 2.8 GiB | QNAP `fleet-archive` |
| `logs/arm15-h264`, `arm15-objects`, `arm15-people` | (included above) | about 0.8 GiB | QNAP `fleet-archive` |
| OBS recordings in `%USERPROFILE%\Videos` older than 1.5 days (5 files) | 5 | 2.4 GB | `N:\obs-archive\dtm-p1gen9` with `MANIFEST.md` (SHA-256 per file) |

- **Totals.** 29,760 log files (15.23 GiB) were verified and deleted, with 0
  mismatches, plus 2.4 GB of video.
- **Free space on C:.** It went from 66 GB to about 110 GB. Other lanes freed
  space in the same window, so not all of that gain is from this move.
- **`arm15-camera` stays.** `docs/AUDIO_PIPELINE_PLAN.md` in stm32n6570 cites
  its `Project.map` by path.
- **The verifier.** It is a one-off script
  (`offload_verified.py`, saved with its reports on dtm-p1gen9 in
  `C:\codedev\stm32n6570\logs\claude-session\fleet-storage`). It skips symlinks, including
  the pytest `*current` directories, and deletes a file only when the hash
  matches and the remote size matches.

These stay on C: because builds or tools read them, or because they are live:
`logs/vendor-qualification`, `logs/repo-cleanup/review-worktree/files/logs`,
`logs/claude-session`, `logs/hil`, `logs/evidence`, and the active bench clones
under `%LOCALAPPDATA%\Temp`.

The bench clones' `build/` trees are about 1-1.4 GB each and all in use.
`logs/worktree-archive` (3.1 GB) holds unique WIP bundles that
`docs/OPEN_FINDINGS.md` cites by path. Neither it nor `logs/tooling` (3.4 GB)
is archived anywhere yet: both had files newer than the QNAP copy. They are
the next candidates for the QNAP archive, not for `N:`.

**C: is still about 94% full.** stm32n6570 data is not what fills it.

### Directing new large artifacts to `N:`

- **stm32n6570 build outputs.** `STM32N6_BUILD_ROOT` moves `build/fw`
  ([build layout](https://github.com/David-Martel/stm32n6570/blob/main/tools/validation/build_layout.py)).
  Keep the bench build on local NVMe, because flash, readback and HIL bind
  evidence to those receipts. Use `N:` for throwaway variant roots only.
- **Remote host-suite results.** `just test-remote` writes them under
  `logs/remote-test`, and `--out` moves them.
- **Evidence bundles.** `tools/hil/evidence_bundle.py`, `hil_smoke.py` and
  `uac_loopback.py` take `--out-root`; the defaults are `logs/evidence` and
  `logs/hil/...`. The repository defaults stay local so evidence sits next to the
  receipts it binds to. Pass `--out-root N:\stm32n6570\evidence` for long
  captures.
- **OBS recordings.** OBS writes to each profile's `RecFilePath` (currently
  `%USERPROFILE%\Videos`, about 2.75 GB). `tools/hil/obs_av_session.py` records
  wherever OBS reports its output, so changing a profile's Recording Path to
  `N:\obs` (Settings, Output) moves the stm32n6570 OBS captures as well. This
  was left unchanged because the profiles also serve non-stm32 work.

## Compute

- **dtm-super-nuc (i7-1370P, 14 cores / 20 threads, 64 GB).** It already gives
  its compute to CI. Its WSL distro `ci-linux` (12 vCPU, 31 GB, about 520 GB
  free) runs the docker runner containers, three of them for stm32n6570 with the
  `stm32n6570-local` label. That is its intended use (one runner pool).
  - On 2026-11-30 the three NUC stm32n6570 runners also got the
    `stm32n6570-light` label. The `changes` and `lint-and-static-checks` jobs
    now have nine fast runners besides the slow QNAP runner.
  - Revert with `gh api -X DELETE repos/David-Martel/stm32n6570/actions/runners/<id>/labels/stm32n6570-light`;
    the runner ids are 21, 28 and 29.
  - **Root-owned uv cache entries break runners.** The first light job on
    `dtm-super-nuc-pool-stm32n6570-1` failed with "Failed to initialize cache
    at /home/runner/.cache/uv ... Permission denied". `sdists-v10` had been
    owned by root since 2026-11-29.
    `C:\fleet-bulk\tools\fix-uv-cache-owner.sh`, run as
    `wsl -d ci-linux -- bash /mnt/c/fleet-bulk/tools/fix-uv-cache-owner.sh`,
    chowns any such entries back to `runner`. 7 entries were fixed. Rerunning
    the job passed, on another runner.
- **`just test-remote` cannot target it as-is.** `ci-linux` has no sshd and none
  of uv, pwsh, cargo, cppcheck, gcc or make, which `tools/ci/remote_test.py`
  needs. Adding them would duplicate the runner image; push to a branch and let
  the pool run CI instead.
- **Light-runner comparison.** These are successful `changes` and
  `lint-and-static-checks` jobs from the last 40 CI runs on 2026-11-30, as
  medians:

  | Host | `changes` | `lint-and-static-checks` |
  | --- | --- | --- |
  | dtm-work | 7 s | 85 s |
  | ms01 | 8 s | 54 s |
  | NUC | 9 s | 93 s |
  | qnap | 15 s | 97 s |

  - The qnap is slower but within about 2x. The queue came from it being the
    only light runner, not from its speed.
  - Recommendation: keep it as one of ten light runners. It takes no build
    jobs, so it costs nothing, and `ci.yml` needs no change.
- **sccache: one shared cache already exists.** This host's user environment
  sets the stm32n6570 shared cache:
  - `STM32N6_SCCACHE_REDIS`, served by ms01;
  - `STM32N6_SCCACHE_S3`, the QNAP S3 store;
  - `STM32N6_SCCACHE_SHARED_DIR`, a LAN directory under `T:\RustCache`.

  The local `SCCACHE_DIR` (`T:\RustCache\sccache`, capped at 30 GB) is the
  per-host tier. Moving it onto SMB would add latency to every compile, and the
  NUC's runner containers do not set those variables. So no cache was moved to
  `N:`; T: has only about 32 GB free, and that is the next thing to watch.

### Windows CI runners

On 2026-11-30, GitHub refused to start hosted `windows-2025` jobs because of
account billing. That blocked the required check `verify-windows-flash-workflow`
on every stm32n6570 PR. Two native Windows runners now run that job on
dtm-super-nuc.

| Item | Setting | Revert |
| --- | --- | --- |
| Runners | `dtm-super-nuc-stm32n6570-win-1` and `-2` (GitHub ids 34 and 35), actions/runner 2.338.2 (zip SHA-256 checked against the release notes), in `C:\actions-runner\<name>` next to the existing rme and dtm-codex runners | in each runner directory: `.\config.cmd remove --token (gh api -X POST repos/David-Martel/stm32n6570/actions/runners/remove-token --jq .token)` |
| Services | `actions.runner.David-Martel-stm32n6570.dtm-super-nuc-stm32n6570-win-1` and `-2`, delayed auto start, running as NETWORK SERVICE | removed by `config.cmd remove` |
| Labels | `self-hosted, Windows, X64, stm32n6570-windows` | |
| Repository variable | `STM32N6_WINDOWS_RUNNER_LABELS` = `["self-hosted","Windows","X64","stm32n6570-windows"]` | `gh variable delete STM32N6_WINDOWS_RUNNER_LABELS --repo David-Martel/stm32n6570` (the job falls back to `windows-2025`) |
| NUC setting | `LongPathsEnabled=1` (the job checks out vendor trees with long paths) | set it back to 0 if needed |
| Defender | Exclusions for `C:\actions-runner\dtm-super-nuc-stm32n6570-win-{1,2}\_work` and the NETWORK SERVICE temp directory (`C:\fleet-bulk\tools\win-runner-defender.ps1`). They did not change the test step: 483 s and 508 s before, 497 s after; hosted `windows-2025` took 270-340 s. The cost was CPU, so stm32n6570 #265 parallelizes the step instead | `Remove-MpPreference -ExclusionPath <path>` |
| Installer | `C:\fleet-bulk\tools\register-stm32-win-runners.ps1`; it reads a one-time registration token from a file that it deletes | |

Three more Windows runners (two on dtm-work, one gated on dtm-p1gen7), two
light-only Linux listeners on dtm-work and the runner self-healing are recorded
in [fleet CI runners](fleet-ci-runners.md).

The workflow reads the variable once stm32n6570's `ci.yml` change (#261) is
merged.

**Follow-up, stm32n6570 #265 (stacked on #261), 2026-11-30.**
- Every job in `ci.yml`, `release.yml` and `inventory-refresh.yml` now reads
  a routing variable that defaults to a self-hosted pool:
  `STM32N6_RUNNER_LABELS`, `STM32N6_LIGHT_RUNNER_LABELS`,
  `STM32N6_WINDOWS_RUNNER_LABELS`, and for forks and Dependabot
  `STM32N6_UNTRUSTED_RUNNER_LABELS` and
  `STM32N6_UNTRUSTED_WINDOWS_RUNNER_LABELS`.
- A test fails if any job names a GitHub-hosted image.
- The Windows job runs the flash tests with `-n 4` through the pre-push
  scheduler, which took the step from 497 s to 147 s on the NUC. Its limit is
  now 20 minutes.
- `just ci-status` prints the runner pools, waiting jobs, each PR's autopilot
  route and the routing variables.
- Revert: revert #265, or set a variable to a hosted image once hosted
  runners start again.

The rest of the CI resilience work is recorded where its code lives:
- the CI failover monitor (sentinel-utils #1679, deployed on dtm-work as
  `merge-autopilot-ci-failover.timer`);
- the dtm-work and dtm-p1gen7 Windows runners, the dtm-work light listeners,
  and the runner self-repair (sentinel-utils #1680);
- the autopilot's handling of an expired claude reviewer login (sentinel-utils
  #1678).
The job installs uv and Python 3.12 into the runner tool cache, so nothing
else is installed system-wide.

### Claude reviewer login on dtm-work

**State, 2026-11-30.** The merge autopilot on dtm-work (WSL Ubuntu-22.04,
`merge-autopilot.service`) runs its claude reviewer through
`/home/david/.local/bin/claude` (2.1.311). That reviewer used an interactive
login, which ended when its refresh token expired at 2026-11-30 16:03Z.
`claude auth status` now reports `loggedIn: false`, every claude review fails,
and each HIGH-risk PR waits on route `review-failed`. Examples are
stm32n6570 #261 and sentinel-utils #1678.

**Why the login must live in a file.** The reviewer cannot read a token from
an environment variable or a setting:
- `reviewer_env()` in sentinel-utils `tools/merge-autopilot/autopilot.py`
  drops every variable that matches `SECRET_ENV` (TOKEN, AUTH, ...), so a
  `CLAUDE_CODE_OAUTH_TOKEN` in the unit never reaches it.
- `claude_command()` passes `--setting-sources ""`, so an `apiKeyHelper`
  setting is ignored.

`claude` does read a `claude setup-token` token stored as
`claudeAiOauth.accessToken` in `<config dir>/.credentials.json`. This was
checked on 2026-11-30 with claude 2.1.311 on Linux and Windows: `auth status`
reports `loggedIn: true`, and the API receives the token.

**Vault state.** Item `console.anthropic.com`
(`b3c14e21-c104-4c25-82c8-b2f50053dc48`) has a `CLAUDE_CODE_OAUTH_TOKEN`
field, but the API rejects that token: `401 OAuth access token has expired`.
The vault holds no other OAuth token; the Secrets Manager holds only an API
key, which the reviewer cannot use.

**Owner steps (one time a year).**
1. On any machine with a browser, signed in to the Max account that the
   reviewer uses, run `claude setup-token` and copy the token it prints.
2. Put the token in the `CLAUDE_CODE_OAUTH_TOKEN` field of item `b3c14e21...`.
   Add a text field `CLAUDE_CODE_OAUTH_TOKEN_ISSUED` set to today's date
   (`YYYY-MM-DD`), so the next expiry can be predicted.
3. On dtm-p1gen9, run
   `pwsh -NoProfile -File Tools\Set-ClaudeReviewerToken.ps1 -Service`.

[Set-ClaudeReviewerToken.ps1](../../Tools/Set-ClaudeReviewerToken.ps1) reads the
field from Bitwarden and pipes it on stdin to
[install-claude-reviewer-token.sh](../../Tools/SystemScripts/install-claude-reviewer-token.sh)
in the WSL distro. That script does the following, in order:
- stages the candidate merged `.credentials.json` in a temporary 700 directory
  and runs `claude auth status` and a reviewer-shaped prompt under `env -i`
  against that staging directory, stopping without modifying the live file if
  the answer is not `OK`;
- promotes the verified file atomically to
  `~/.config/merge-autopilot/claude-reviewer/.credentials.json` with mode 600,
  keeping other keys and a single `.bak`;
- installs the drop-in
  `~/.config/systemd/user/merge-autopilot.service.d/claude-reviewer.conf`, which
  sets `CLAUDE_CONFIG_DIR`. That variable passes `SECRET_ENV`. Using a separate
  directory means a later interactive `claude auth login` in that WSL user
  cannot replace the reviewer's login;
- touches `DRAIN`, so the autopilot finishes its running reviews and then
  restarts with exit 75.

The drop-in sets `CLAUDE_CONFIG_DIR` on `merge-autopilot.service` itself, so
the scheduler process sees the same directory as the reviewer it starts.
sentinel-utils #1678 (commit b4cc9c5c) makes the autopilot watch that directory
for credential changes.

**Expiry.** A setup-token lasts a year, and nothing refreshes it. The
`CLAUDE_CODE_OAUTH_TOKEN_ISSUED` field and `expiresAt` in the credentials file
are the only record of when it runs out. To see how much time is left, run this
in the WSL distro:
`~/.local/share/claude-reviewer-token/install-claude-reviewer-token.sh --check`.
It exits 6 when fewer than 30 days remain.

The 30-day window applies only to a setup-token. An interactive login
(`claude auth login`) has a refresh token, and its `refreshTokenExpiresAt` can
stay less than 30 days away for its whole life: the login made on 2026-12-01
ends on 2026-12-30. For such a login, `--check` reports "interactive" and exits
0. The 72-hour warning in sentinel-utils #1684, which reads
`refreshTokenExpiresAt`, covers that case. Without this, a daily alert would
fire for the whole month.

`-Service` also installs the user timer `claude-reviewer-token-check.timer`,
which runs `--check-notify` once a day. When the check fails, it posts a
high-priority status message to agent-bus thread `machine-hygiene`. The
message carries the day count, not the token. As a backup, set a calendar
reminder about 11 months after the ISSUED date. To revert the timer, run
`systemctl --user disable --now claude-reviewer-token-check.timer` and remove
its two unit files.

[ClaudeReviewerToken.Tests.ps1](../../Tests/Unit/ClaudeReviewerToken.Tests.ps1)
covers the refusal of non-token input, the merge and dry-run behaviour, and
that the token is never printed. The token is never written to argv, a log or
the console.

**A new token does not unblock heads that already failed.** A PR head marked
`reviewed: error` uses up its retries and is not reviewed again on its own.
Such a head needs one of three things:
- sentinel-utils #1678 deployed, which refunds those retries;
- a new head pushed to the PR;
- an owner review.

**Revert.** Run these in the WSL distro:
1. Remove the drop-in:
   `rm ~/.config/systemd/user/merge-autopilot.service.d/claude-reviewer.conf`.
2. Reload and request a restart:
   `systemctl --user daemon-reload && touch ~/.local/state/merge-autopilot/DRAIN`.
3. Delete `~/.config/merge-autopilot/claude-reviewer`.
The reviewer then goes back to `~/.claude`.

- **dtm-p1gen7 (Core Ultra 7 155H, 16 cores / 22 threads, 64 GB; C: 1.7 TB, T:
  2.9 TB free).** It is reachable at 19-20 Gbit/s through the NUC. It is a
  roaming laptop with an interactive console session and one GitHub runner
  (hyperacusis). Do not schedule bulk builds on it, and treat any share on it as
  opportunistic because it leaves the site.
- **Historical route to dtm-p1gen7.** The old forwarding setup used
  persistent routes bound to specific adapters. Use the SSH relay described
  above. Storage repair handles a direct storage peer only.

## Findings for the owner

- dtm-p1gen9 carries SMB multichannel constraints for `dtm-work.radius...` and
  for the QNAP's LAN address. They name interfaces (`Ethernet 6`, `Ethernet 2`,
  `Wi-Fi`) that do not exist, or are down, on this host.
  - The test above suggests they do not block SMB.
  - They also do nothing until the dock's adapters return, so review them with
    `Get-SmbMultichannelConstraint`.
- `\PC-AI\Usb4PeerNetwork` and `\PC-AI\Configure-ThunderboltSwitchRoutes` are
  disabled on dtm-p1gen9, so nothing re-creates the [peer network](peer-networking.md)
  state after a re-plug. The repair task above covers only the NUC storage path.
