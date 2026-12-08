# Scheduled-task priority

Part of the [scheduled task documentation](LAUNCHER.md) ([registry](TASK_REGISTRY.md)). Code:
[`Tools/Set-ScheduledTaskPriority.ps1`](../../Tools/Set-ScheduledTaskPriority.ps1), policy
[`Config/scheduled-tasks/priority-policy.json`](../../Config/scheduled-tasks/priority-policy.json), installer
[`Install-PcaiLinkHealthTrigger.ps1`](../../Tools/SystemScripts/Networking/Install-PcaiLinkHealthTrigger.ps1), tests
[`Tests/Unit/ScheduledTaskPriority.Tests.ps1`](../../Tests/Unit/ScheduledTaskPriority.Tests.ps1).

## Install, run, test

```powershell
pwsh -NoProfile -File Tools\Set-ScheduledTaskPriority.ps1            # preview (default; changes nothing)
pwsh -NoProfile -File Tools\Set-ScheduledTaskPriority.ps1 -Apply     # set the policy priority, backing up each task first
pwsh -NoProfile -File Tools\Set-ScheduledTaskPriority.ps1 -Revert    # restore the priority recorded in each backup
Invoke-Pester Tests\Unit\ScheduledTaskPriority.Tests.ps1
```

Backups go to `~\.local\state\task-backups\pre-priority__<task>.xml`. The first backup is kept, so a second `-Apply` cannot
overwrite the original priority. `Export-ScheduledTask` omits `<Priority>` at the default of 7; a missing element means 7.

## Why

Task Scheduler's default priority, 7, runs a task at BELOW_NORMAL. Task Scheduler maps 0 to Realtime, 1 to High, 2 and 3 to
AboveNormal, 4 to 6 to Normal, 7 and 8 to BelowNormal, 9 and 10 to Idle. On dtm-p1gen9, which other agents keep near 100% CPU,
35 of 37 enabled tasks were at 7, so a short watchdog waits behind every Normal-priority process.

Measured with a task-shaped `pwsh` script, N = 10, priority set right after start, eight Normal-priority busy processes as
background load (they burned 6.1 cores before each run was trusted), wall-clock ms:

| Priority class | ambient p50 | ambient p95 | under load p50 | under load p95 / max |
|---|---|---|---|---|
| BelowNormal (7, the default) | 787 | 11,219 | 2,071 | 36,838 |
| Normal (4 to 6) | 691 | 1,056 | 775 | 6,004 |
| AboveNormal (2 to 3) | 556 | 1,154 | 628 | 1,295 |

Method and caveats: `~/.machine/PS_TOOLING_PERF_REVIEW.md` section 4.9. Under load the BelowNormal tail is six times the
Normal tail. For a watchdog with a launcher timeout (KDriveWatchdog: 110 s timeout, p95 63 s, max 82 s) the starvation
decides whether the check finishes or is killed.

## The policy

Time-sensitive watchdog and health tasks run at **6 (Normal)**. Bulk and maintenance tasks keep **7** so they still yield to
interactive work; nothing is raised above Normal here, because AboveNormal on a saturated host would starve the interactive
session this change is meant to protect. The policy lists five tasks, each with a stated reason:

| Task | Why it must not be starved |
|---|---|
| `\KDriveWatchdog` | 5-minute cadence, 110 s launcher timeout, p95 63 s |
| `\Dtm-HomeLab-Runtime` | 2-minute cadence; its 1.5 s listener probes lose to a starved host and report a false "Partial listener set" |
| `\PC-AI\LinkHealth` | USB4 link health on logon, events and every 30 minutes |
| `\PC-AI\ToolingHealth` | profile and tooling health every 4 hours |
| `\Machine-Context7-Service` | supervisor that keeps the service up |

`LinkHealth`, `ToolingHealth` and the SYSTEM `LinkHealthSystem` task are also registered at 6 by the installer
(`New-PcaiTaskXml -Priority 6`), so a fresh install and a re-registration do not undo the policy. `New-PcaiTaskXml` still
defaults to 7 for any other caller. The other two tasks are registered by host-local scripts outside this repository
(`~/.machine`); until those set the priority themselves, run the tool after any re-registration.

Applying the policy is a live change to the host's tasks, so it is done only after this document and the tests are merged, with
the backups above, and the result is recorded in the PR.

## Rollback

`Set-ScheduledTaskPriority.ps1 -Revert` restores each task's priority from its backup; `Unregister`/`Register-ScheduledTask -Xml`
of the backup XML restores the whole definition. Reverting the PR removes the policy and the installer default change.

## Related

[LAUNCHER.md](LAUNCHER.md) (how the tasks are wrapped), [TASK_REGISTRY.md](TASK_REGISTRY.md) (what each task is).
