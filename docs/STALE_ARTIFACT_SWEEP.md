# Stale-artifact sweep

Report-first removal of regenerable build output, stale temp entries and unused Docker data on developer hosts.

## Install, build, test, run

```powershell
# Install: nothing to build. The scripts need PowerShell 5.1 or 7 and git on PATH.
# Test (Windows only; junctions and Win32 file APIs):
Invoke-Pester -Path Tests\Unit\StaleArtifactSweep.Tests.ps1 -Output Detailed

# Run: report first. This deletes nothing.
pwsh -File Tools\SystemScripts\Machine\Invoke-StaleArtifactSweep.ps1 -Mode Report
# Read the report, then apply exactly what it lists (the report must be under 14 days old):
pwsh -File Tools\SystemScripts\Machine\Invoke-StaleArtifactSweep.ps1 -Mode Apply -ReportPath <report.json>

# Schedule the report every four weeks (S4U, report mode only, never deletes):
pwsh -File Tools\SystemScripts\Machine\Register-StaleArtifactSweepTask.ps1
```

Code: [`StaleArtifactSweep.psm1`](../Tools/SystemScripts/Machine/StaleArtifactSweep.psm1),
[`Invoke-StaleArtifactSweep.ps1`](../Tools/SystemScripts/Machine/Invoke-StaleArtifactSweep.ps1),
[`Register-StaleArtifactSweepTask.ps1`](../Tools/SystemScripts/Machine/Register-StaleArtifactSweepTask.ps1).
Tests: [`Tests/Unit/StaleArtifactSweep.Tests.ps1`](../Tests/Unit/StaleArtifactSweep.Tests.ps1).
It sits beside the other host scripts rather than in [`PC-AI.Cleanup`](../Modules/PC-AI.Cleanup/PC-AI.Cleanup.psm1) because it must run
unattended from Task Scheduler without importing the interactive PC-AI modules, and it is fleet host tooling in the same sense as
[`MACHINE_PATH_POLICY.md`](MACHINE_PATH_POLICY.md).

## Why report first

The first fleet sweep (2026-12-08, five hosts) found that the safe categories return little, and that the numbers a naive walk gives are wrong:
developer hosts here are written to by agents all day, so almost every `target/` is "active". The
one host with real recoverable space (dtm-work, 31 GB) had it in a directory a size walk ranks last: vcpkg `buildtrees`, 24.7 GB untouched
since 2023, which looked active only because a few files carried 2031 timestamps. Deleting by size or by name would have been wrong in both
directions, so the sweeper proves each item before it is ever listed as removable, and removes only what a person has seen in a report.

## What counts as removable

An item is `regenerable` only when every rule holds. Each rule exists because of a measured failure:

| Rule | Why |
|---|---|
| A marker file proves the directory is build output: `Cargo.toml` beside `target` (plus `CACHEDIR.TAG` or `debug`/`release` inside), `package.json` beside `node_modules`, `pyvenv.cfg` inside a venv, a csproj beside `bin`/`obj`, `.vcpkg-root` beside `buildtrees` | A folder that is merely called `target` is not build output. |
| For a repository, `git check-ignore` says the path is ignored | An un-ignored directory may be tracked content. |
| No commit on any ref, no source write and no build write for `-MinAgeDays` (30); clock-skewed future timestamps are ignored | The 30-day rule, and the vcpkg case above. The git index time is deliberately not an input: every `git status` refreshes it, so other agents' read-only work would keep everything "active". |
| A venv or `node_modules` needs a lockfile or requirements beside it | Without one nothing says how to rebuild it. |
| Not under a path containing `evidence`, `preserv`, `backup`, `custody`, `offload`, `archive`, `bundle`, `quarantine`, `retired`, `snapshot`, `acquisition`, `.codex`, `.claude`, `actions-runner` or `_work` | Custody trees on ms01 and super-nuc hold venvs and targets that are part of the preserved record; runner work trees belong to the runner steward. |
| Size counts each file once by volume and file ID; a file with names outside the tree is reported as shared and not credited | Deleting one name of a hardlink frees nothing (dedup aliasing). |
| Junctions, symlinks and cloud placeholders are never descended, sized or deleted through | `T:\RustCache` redirects are junctions; a placeholder read hydrates and downloads. |
| No running process names the repository | Cheap guard against deleting under a live build. |
| At delete time the directory is renamed first; if the rename fails (an open handle) the item is skipped whole | Half-deleted trees are what broke builds in LEARNED_RULES 153 and 175. |

Temp entries (`Find-StaleTempEntry`) are whole top-level entries of `%TEMP%`, `%LOCALAPPDATA%\CrashDumps` and the WER report folders, never a per-file sweep. They additionally
must be 1 MB or more, hold no git repository (unpushed work was found in `%TEMP%` on dtm-p1gen9), and not carry a keep-like name.

Docker is opt-in (`-Category Docker`) and refused on any host with a running container whose name contains `runner`. It removes dangling images, build cache older than 30 days and anonymous volumes
by explicit name; it never calls `volume prune` (older Docker versions remove named volumes with it).

## What it does not do

* It does not touch `rustup` toolchains, .NET SDKs or uv Pythons. The first sweep checked the candidates and every one was pinned by a `rust-toolchain.toml`, a runner document or a manifest. Use each tool's own uninstall after reading its pins.
* Deleting inside a VHDX-backed volume (T: on dtm-p1gen9) does not return space to the host drive; the report cannot see that, so read the volume before acting.
* It does not decide on custody trees, evidence, models or user documents. Those stay with their owners.

## Reconciling free space

On a volume with VSS, deleting converts used space into shadow storage, so a free-space delta undercounts. Record `vssadmin list shadowstorage` before and after
(the 2026-08-12 dtm-p1gen7 measurement: 78 GB deleted, 38.85 GB free, shadow storage +45 GB). dtm-work's C: has no shadow copies, so its 31.10 GB deleted showed as +31.74 GB free.

## Output contract

Report JSON, schema `pcai.stale-sweep/1`: `host`, `generatedUtc`, `minAgeDays`, `tempMinAgeDays`, `roots`, `categories`, `totals`, `docker`, `items[]` (each with `Category`, `Kind`, `Path`, `Class`, `ReclaimGB`, `SharedGB`, `IdleDays`, `Score`).
Exit codes: 0 success, 2 invalid usage (no report, report older than 14 days, wrong schema, report from another host), 3 Apply finished with a failed or partial item.
Apply writes one JSON line per item to `apply-<host>-<id>.jsonl` next to the reports.
