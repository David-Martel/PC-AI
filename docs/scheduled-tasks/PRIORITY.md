# Scheduled-task priority

Part of the [scheduled task documentation](LAUNCHER.md) ([registry](TASK_REGISTRY.md)). Code:
[`Tools/Set-ScheduledTaskPriority.ps1`](../../Tools/Set-ScheduledTaskPriority.ps1), policy
[`Config/scheduled-tasks/priority-policy.json`](../../Config/scheduled-tasks/priority-policy.json), installer
[`Install-PcaiLinkHealthTrigger.ps1`](../../Tools/SystemScripts/Networking/Install-PcaiLinkHealthTrigger.ps1), tests
[`Tests/Unit/ScheduledTaskPriority.Tests.ps1`](../../Tests/Unit/ScheduledTaskPriority.Tests.ps1) and
[`Tests/Unit/ScheduledTaskPriorityBackup.Tests.ps1`](../../Tests/Unit/ScheduledTaskPriorityBackup.Tests.ps1).

## Install, run, test

```powershell
pwsh -NoProfile -File Tools\Set-ScheduledTaskPriority.ps1            # preview (default; changes nothing)
pwsh -NoProfile -File Tools\Set-ScheduledTaskPriority.ps1 -Apply     # set the policy priority, backing up each task first
pwsh -NoProfile -File Tools\Set-ScheduledTaskPriority.ps1 -Revert    # restore the priority recorded in each backup
Invoke-Pester -Path @('Tests/Unit/ScheduledTaskPriority.Tests.ps1', 'Tests/Unit/ScheduledTaskPriorityBackup.Tests.ps1') -TagFilter Portable -ExcludeTagFilter HostLocal
```

Backups go to `~\.local\state\task-backups\pre-priority__<identity-hash>.xml`. The key is the SHA-256 of the UTF-8,
invariant-uppercase local computer name, a NUL separator, and the full scheduler path including the task name. The
tool binds the same key into the XML and publishes the first complete backup without replacing any existing file.
`Export-ScheduledTask` can omit `<Priority>` at the default of 7. A missing element means 7.

Apply compares the initial priority with the first XML export. Apply and Revert then fetch current settings and stop if
the priority has drifted. A stopped first Apply leaves no backup. The tool publishes the first backup before requesting
the write and verifies the priority on the same task before reporting success. A write or readback failure can leave a
backup available for recovery. Task Scheduler accepts a settings object without an atomic compare-and-set operation,
so schedule priority changes outside concurrent registration or settings updates.

The Linux CI job runs the portable XML and scheduler fixtures through its [Pester file list](../../Tests/linux-ci-pester.txt).
The `HostLocal` group requires an explicitly prepared Windows
test host with the `\PC-AI-Test\` folder, registration access and `PCAI_RUN_SCHEDULER_HOST_TESTS=1`. Only that group
registers a temporary task during test execution. The [portable write verification review](../../Tests/Unit/scheduled-task-priority-write-review.json)
and [earlier fixture review](../../Tests/Unit/scheduled-task-priority-backup-review.json) record the source and selector hashes.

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
(`New-PcaiTaskXml -Priority 6`, [PC-AI #529](https://github.com/David-Martel/PC-AI/pull/529)). `New-PcaiTaskXml`
defaults to 7. The other three tasks are registered by host-local scripts outside this repository
(`~/.machine`); until those set the priority themselves, run the tool after any re-registration.

Applying the policy is a live change to the host's tasks, so it is done only after this document and the tests are merged, with
the backups above, and the result is recorded in the PR.

## Rollback

`Set-ScheduledTaskPriority.ps1 -Revert` restores each task's priority from the backup bound to that host and task.
The backup remains available after rollback. An older backup with a flattened task name and no identity binding is
preserved for manual inspection. The tool stops for that task until its original state can be confirmed. The native
task definition in the backup can support whole-task recovery after the intended host and task have been independently
verified. A later installer run uses the priority defined by its task specification.

## Related

[LAUNCHER.md](LAUNCHER.md) (how the tasks are wrapped), [TASK_REGISTRY.md](TASK_REGISTRY.md) (what each task is).
