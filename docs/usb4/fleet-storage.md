# Fleet storage and compute over USB4

This page records how dtm-p1gen9 (the stm32n6570 bench host) uses dtm-super-nuc and
dtm-p1gen7 over USB4 for bulk storage and compute: what was measured, what was
configured, and how to revert each change. Owner direction, 2026-11-30: use the
spare storage, compute and memory of the local machines over USB4/Thunderbolt.
The address plan comes from [multi-hop routing](multi-hop-routing.md) and the
adapter behaviour from [fabric topology](fabric-topology.md).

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

## Measured throughput

All runs went from dtm-p1gen9 on 2026-11-30. The NUC's CI runner load during
the runs was not recorded. iperf3 used 4 streams for 10 s. The SMB runs copied a 4 GiB file of random
bytes: writes used write-through, and reads were discarded, so a read may have
come from the server's cache.

| Path | Raw TCP up / down | SMB write / read |
| --- | --- | --- |
| dtm-p1gen9 to dtm-super-nuc, USB4 direct | 20.8 / 17.8 Gbit/s | 2.42 / 2.51 Gbit/s |
| dtm-p1gen9 to dtm-p1gen7, USB4 through dtm-super-nuc | 19.9 / 19.1 Gbit/s | not measured (no share) |
| dtm-p1gen9 to dtm-super-nuc, tailnet (the default route) | not measured | 0.41 / 0.31 Gbit/s |

**SMB uses about an eighth of the USB4 link.** Both ends report the USB4 adapter
as not RSS-capable, so SMB multichannel opens a single connection, and both
servers require SMB signing. Even so, SMB over USB4 is about 6x the tailnet
route. Disabling the signing requirement would likely raise it, but it is a
security trade-off left for the owner to decide.

**The NIC speed Windows reports decides the SMB route.** The tailnet adapter
reports 100 Gbit/s, so without a constraint SMB multichannel picks the tailnet
over USB4. Check the path in use with
`Get-SmbMultichannelConnection -ServerName dtm-super-nuc`.

## Storage: `N:` is `\\dtm-super-nuc\fleet-bulk`

| Item | Setting | Revert |
| --- | --- | --- |
| Share on dtm-super-nuc | `fleet-bulk` at `C:\fleet-bulk` (Samsung 990 PRO 2 TB, about 380 GB free), full access for `dtm-super-nuc\david` only, caching off | `Remove-SmbShare fleet-bulk` (the folder and its data stay) |
| Firewall on dtm-super-nuc | `PCAI-FleetBulk-SMB-USB4`: TCP 445 on Ethernet 3 from the dtm-p1gen9 /30 only; `PCAI-FleetBulk-SMB-Tailnet`: TCP 445 on Tailscale from the tailnet range | `Remove-NetFirewallRule -Name PCAI-FleetBulk-SMB-*` |
| Mapping on dtm-p1gen9 | `net use N: \\dtm-super-nuc\fleet-bulk /persistent:yes`, using the stored `dtm-super-nuc` credential | `net use N: /delete` |
| Route pinning on dtm-p1gen9 | `New-SmbMultichannelConstraint -ServerName dtm-super-nuc -InterfaceAlias <USB4 adapter>` | `Remove-SmbMultichannelConstraint -ServerName dtm-super-nuc` |
| Address on dtm-p1gen9 | dtm-p1gen9's half of the /30, on the USB4 adapter | `Get-NetIPAddress -InterfaceAlias <USB4 adapter> -PrefixOrigin Manual -PrefixLength 30 \| Remove-NetIPAddress` |
| Self-repair on dtm-p1gen9 | Scheduled task `\PC-AI\Repair-NucUsb4Storage` runs `~/.machine/Repair-NucUsb4Storage.ps1` as SYSTEM at startup and every 10 min | `Unregister-ScheduledTask -TaskPath \PC-AI\ -TaskName Repair-NucUsb4Storage` |
| Hosts entry on dtm-p1gen9 | `dtm-super-nuc-tb` mapped to the NUC end of the /30; backup at `hosts.bak-before-fleet-bulk` | delete the line |

**Why the share is mapped under the bare name.** The mapping uses
`dtm-super-nuc` with a multichannel constraint instead of `\\dtm-super-nuc-tb`.
The shared Microsoft-account credential is stored for the bare name, and a
credential saved for the `-tb` alias was refused. The constraint moves the data
path onto USB4 while authentication keeps the existing credential.

**Without the constraint, `N:` falls back to the tailnet.** The repair task
handles re-enumeration. On each run it:

- finds the Up USB4 adapter that has the NUC's USB4 MAC in its neighbor cache,
  or the only Up USB4 adapter;
- re-adds the address on that adapter and re-points the constraint at it;
- when no USB4 adapter qualifies, removes the constraint, because a constraint
  naming a missing interface would block SMB to dtm-super-nuc entirely.

It logs to `%ProgramData%\pcai-usb4\repair-nuc-usb4-storage.log`. It has been
exercised only on the present adapter; a real re-plug has not been tested.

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
`logs/worktree-archive` holds unique WIP bundles that
`docs/OPEN_FINDINGS.md` cites by path.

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
- **`just test-remote` cannot target it as-is.** `ci-linux` has no sshd and none
  of uv, pwsh, cargo, cppcheck, gcc or make, which `tools/ci/remote_test.py`
  needs. Adding them would duplicate the runner image; push to a branch and let
  the pool run CI instead.
- **dtm-p1gen7 (Core Ultra 7 155H, 16 cores / 22 threads, 64 GB; C: 1.7 TB, T:
  2.9 TB free).** It is reachable at 19-20 Gbit/s through the NUC. It is a
  roaming laptop with an interactive console session and one GitHub runner
  (hyperacusis). Do not schedule bulk builds on it, and treat any share on it as
  opportunistic because it leaves the site.
- **Route to dtm-p1gen7.** It is a persistent host-pair route on each end: on
  dtm-p1gen9 the dtm-p1gen7 /30 goes via the NUC on the USB4 adapter, and on
  dtm-p1gen7 the dtm-p1gen9 /30 goes via the NUC on its "Ethernet 12". Revert
  with `Remove-NetRoute -DestinationPrefix <peer /30>` on each host. The routes
  are bound to the current adapter instances, and the repair task does not
  re-create them.

## Findings for the owner

- dtm-p1gen9 carries SMB multichannel constraints for `dtm-work.radius...` and
  for the QNAP's LAN address. They name interfaces (`Ethernet 6`, `Ethernet 2`,
  `Wi-Fi`) that do not exist, or are down, on this host. A constraint that
  names only missing interfaces blocks SMB to that server; review them with
  `Get-SmbMultichannelConstraint`.
- `\PC-AI\Usb4PeerNetwork` and `\PC-AI\Configure-ThunderboltSwitchRoutes` are
  disabled on dtm-p1gen9, so nothing re-creates the [peer network](peer-networking.md)
  state after a re-plug. The repair task above covers only the NUC storage path.
