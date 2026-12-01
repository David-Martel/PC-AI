# Fleet CI runners

This page records the self-hosted runner capacity added on 2026-11-30, what was
measured before and after, and how to revert each change. It sits next to
[fleet storage](fleet-storage.md), whose
[Windows CI runners](fleet-storage.md#windows-ci-runners) section covers the
first two stm32n6570 Windows runners on dtm-super-nuc.

Owner direction, 2026-11-30: stalled or blocked CI must not hold up
development, and every available LAN machine should be used within reason.
GitHub-hosted runners no longer start for this account because billing refuses
them, so every job has to run on a fleet runner.

The scripts and units are in sentinel-utils
[PR #1680](https://github.com/David-Martel/sentinel-utils/pull/1680):
`ci-runners/stm32n6570-windows/`, `ci-runners/dtm-work/stm32n6570/listener.sh`
and `ci-runners/x64/runner-owner-repair.*`. Copies of the Windows scripts are
also in `C:\fleet-bulk\tools` on dtm-super-nuc (`\\dtm-super-nuc\fleet-bulk\tools`).

## Host inventory (2026-11-30, about 21:30Z)

| Host | OS | CPU | RAM | Free disk | Runners | Load | Console user |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dtm-super-nuc | Windows 11, WSL `ci-linux` (12 vCPU / 32 GB VM) | i7-1370P, 14 cores / 20 threads | 64 GB | C: 376 GB | 36 Linux containers (28 pool + 8 temporary), 4 Windows services | 4% | none |
| dtm-work | Windows 11, WSL VM (32 vCPU / 62 GB) shared by `Ubuntu-22.04` and `vigil-ci-t` | i9-9980XE, 18 cores / 36 threads | 128 GB | C: 144 GB, F: 640 GB, Q: 2.2 TB | 43 Linux containers, 2 Windows runners as logon tasks | 3-31% (VM load 0.35, 47 GB free) | none |
| minisforum-ms01 | Ubuntu 26.04 | i9-13900H, 14 cores / 20 threads | 91 GB | `/` 98 GB, `/scratch` 514 GB | 21 rootless podman units, 4 Docker containers | 0.4 | none |
| qnap (`nas83e0d7`) | QTS 5.2.11 | Atom C5125 | 62 GB | not read | 1 (`qnap-stm32n6570-light-1`) | 0.9 | n/a |
| dtm-p1gen7 | Windows 11 (roams off-site) | Core Ultra 7 155H, 16 cores / 22 threads | 64 GB | C: 1.7 TB, T: 2.9 TB | 1 service (hyperacusis) | 46% | yes |
| dtm-p1gen9 | Windows 11 (stm32n6570 bench host) | Core Ultra 9 386H, 16 cores | 64 GB | C: 110 GB | 3 services (intublade) | 100% | yes |
| dtm-carbon-two | Windows 11 | i7-1365U, 10 cores / 12 threads | 32 GB | C: 2 TB | 1 service (dtm-codex) | 48% | yes |
| dtm-carbon | Windows 11 | i7-10510U, 4 cores / 8 threads | 16 GB | C: 152 GB | none | 22% | another local user |

Across the account's 222 non-archived repositories, 130 runners were
registered on 44 repositories, and all were online.

## stm32n6570 before and after

| | Before (21:2xZ) | After (23:55Z) |
| --- | --- | --- |
| Runners | 15 (12 Linux, 2 Windows, 1 qnap) | 20 (14 Linux, 5 Windows, 1 qnap) |
| `stm32n6570-local` | 12 | 12 |
| `stm32n6570-light` | 10, of which 1 light-only (qnap) | 12, of which 3 light-only |
| `stm32n6570-windows` | 2, both on dtm-super-nuc | 5 on three hosts |
| Queued / in-progress runs | 0 / 0 | 0 / 0 |

- **Queue history.** The last 60 runs before the change (467 jobs, 19:21Z to
  21:24Z) show the cause of the stall that afternoon.
  - Until about 20:01Z, only the qnap served `stm32n6570-light`.
  - The run-gating `changes` and `lint-and-static-checks` jobs waited up to
    2302 s; 28 light jobs waited over 5 minutes.
  - After the light label reached nine more runners, no light or build job
    waited over 276 s.
- **After the change.** 131 jobs started from 22:00Z to 23:55Z. None waited
  more than 2 s.
  - The new light-only listeners took 6 of the light jobs (`changes`,
    `lint-and-static-checks`, `verify-host-unit-rust-and-models`), all
    successful.
  - That sample was light load. The light-only listeners matter in a burst of
    builds: the other nine light runners also take 11-minute
    `stm32n6570-local` jobs.
- **Windows.** `main`'s `ci.yml` still sends `verify-windows-flash-workflow` to
  hosted `windows-2025`. Only branches carrying the runner-label routing change
  reach `stm32n6570-windows`. Each new Windows runner was proven by re-running
  that job from the routing PR's run 46526639115 with the other Windows runners
  taken out of rotation (next section).

## Changes and how to revert them

| Change | Where | Revert |
| --- | --- | --- |
| Windows runners `dtm-work-stm32n6570-win-1` and `-2` (GitHub ids 36, 37), labels `stm32n6570-windows,dtm-work`, NETWORK SERVICE, Automatic start, Defender exclusion for each `_work` | dtm-work `C:\actions-runner\<name>` | in the folder: `.\config.cmd remove --token <remove token>`; `Remove-MpPreference -ExclusionPath <folder>\_work` |
| Windows runner `dtm-p1gen7-stm32n6570-win-1` (id 38), labels `stm32n6570-windows,dtm-p1gen7`, Manual start | dtm-p1gen7 | as above, then remove the gate task below |
| Site gate: SYSTEM task `\fleet\runner-site-gate-dtm-p1gen7-stm32n6570-win-1` every 2 minutes and at startup, script in `C:\actions-runner\_fleet` (Administrators and SYSTEM only) | dtm-p1gen7 | `Unregister-ScheduledTask -TaskPath \fleet\ -TaskName runner-site-gate-dtm-p1gen7-stm32n6570-win-1`; delete `C:\actions-runner\_fleet` |
| Git FSMonitor off for the stm32n6570 Windows runner services: `GIT_CONFIG_COUNT=2`, `core.fsmonitor=false`, `core.useBuiltinFSMonitor=false` in each runner's `.env` | dtm-work, dtm-p1gen7 | delete the `GIT_CONFIG_*` lines and restart the service |
| Light-only listeners `dtm-work-stm32n6570-light-1` and `-2` (ids 39, 40), labels `stm32n6570-light,dtm-work` (no `stm32n6570-local`), 4 CPU / 6 GB each | dtm-work `Ubuntu-22.04` distro, Docker as `david` | confirm the runner is idle; `docker rm -f` the container; `gh api -X DELETE repos/David-Martel/stm32n6570/actions/runners/<id>`; restore `~/ci/stm32n6570/listener.sh.pre-light` |
| `listener.sh` with `l1`-`l9` light instances (sha256 `d94f539f...`); previous copy kept as `listener.sh.pre-light` (`d5fa6ba6...`) | dtm-work `~/ci/stm32n6570/` | copy `listener.sh.pre-light` back |
| `sc failureflag <service> 1` on all 12 fleet runner services (restart actions were already set by `config.cmd`) | dtm-super-nuc (4), dtm-work (2), dtm-p1gen7 (2), dtm-carbon-two (1), dtm-p1gen9 (3) | `sc.exe failureflag <service> 0` |
| `runner-owner-repair.timer` every 10 minutes | dtm-super-nuc `ci-linux`, `/usr/local/libexec/vigil-ci/runner-owner-repair.sh` and `/etc/systemd/system/runner-owner-repair.{service,timer}` | `systemctl disable --now runner-owner-repair.timer`, then delete the three files |

### The dtm-p1gen7 site gate

The laptop roams and has an active console user, so its runner is in rotation
only while the gate allows it. Every 2 minutes, the gate checks four things:

- **Home.** A default-route gateway answers with the home router's MAC (the
  `gateways` entries of `~/.machine/fleet-paths.json`). A hotel LAN that
  reuses the home subnet fails this check.
- **AC power.** A battery reports `PowerOnline`.
- **Not busy.** CPU is below 85% over a 3 s sample, taken only when no job is
  running.
- **Not paused.** `C:\actions-runner\dtm-p1gen7-stm32n6570-win-1\PAUSE` does
  not exist. Creating that file is the owner's manual off switch.

When any check fails, the gate stops the service, but only if no
`Runner.Worker` is running, so a job in progress always finishes. While the
runner is in rotation, the gate holds `RunnerService`, `Runner.Listener` and
`Runner.Worker` at BelowNormal, and job steps inherit that priority.

Decisions go to `_diag\site-gate.log` in the runner folder. Checked on
2026-11-30:

- the PAUSE file stopped the runner, and removing it started the runner again;
- a foreign gateway MAC logged `off-site` and stopped the runner;
- the next real check started it again.

The gate cannot protect a job from sleep: closing the lid mid-job still fails
that job.

GitHub [removes a self-hosted runner](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/remove-runners)
that has not connected for more than 14 days. After a longer trip, register
the runner again with `Register-Stm32WindowsRunner.ps1 -HostPrefix dtm-p1gen7
-Labels stm32n6570-windows,dtm-p1gen7 -StartType Manual`.

### Canary jobs

Each canary re-ran `verify-windows-flash-workflow` from run 46526639115 with
every other `stm32n6570-windows` runner stopped while idle. All runners were
returned to rotation afterwards.

| Job | Runner | Result |
| --- | --- | --- |
| 142280420756 | dtm-work-stm32n6570-win-1 | failure: `actions/checkout` hit `EBUSY` removing a `_work\_temp` folder. dtm-work's system gitconfig sets `core.useBuiltinFSMonitor=true`. |
| 142283029566 | dtm-work-stm32n6570-win-1 | success in 2 min 23 s, after the FSMonitor lines were added to `.env` |
| 142284713757 | dtm-p1gen7-stm32n6570-win-1 | success in 4 min 21 s, at BelowNormal priority with the console user active |
| 142299338918 | dtm-work-stm32n6570-win-2 | success in 2 min 54 s |

The failing job's log carries 11 `core.useBuiltinFSMonitor=true is deprecated`
hints. The passing job on the same runner carries none, so the `.env` override
was in effect when the job passed. The routing PR's run 46526639115 ended in
success.

Before registration, a one-shot NETWORK SERVICE task on both hosts found
`git` 2.56.0 and `pwsh` 7.6.10 on the machine PATH, and HTTPS to
`api.github.com`, `github.com` and `pypi.org` working.

### Self-healing

- **Windows services.** All 12 runner services use `config.cmd`'s repeating
  service-recovery restart policy (Windows repeats the final restart action
  rather than capping retries per day), and `failureflag 1` also counts a
  non-zero service exit as a failure.
- **dtm-super-nuc containers.** All 36 use `restart: unless-stopped`. Docker
  restarts on exit, never on health, so `runner-owner-repair` restarts a
  container that stays `unhealthy` while no job runs in it. The same pass
  returns cache and `_work` entries that root owns to `runner`.
  - The first dry run found 3 such entries in `dtm-super-nuc-temp-vutool-1`,
    and the first real run fixed them.
  - The entrypoint fix in the same PR repairs those entries at container start.
    The NUC builds its image from `/root/build-ctx` in `ci-linux`, whose
    entrypoint (sha256 `f222e179...`) already differs from main's
    (`a55936ca...`). The fix reaches the NUC only after that context is
    refreshed from the repository and the image is rebuilt and accepted.
  - The process that writes root-owned entries is still unidentified. A
    `docker exec` without `-u runner` that ran uv is the likely one. The
    timer's journal (`journalctl -u runner-owner-repair`) shows which container
    they come back in.
- **dtm-work task-run Windows runners.** The stm32-usb-audio and uutils
  runners run as logon scheduled tasks, not services. Nothing restarts them on
  failure.
- **dtm-work Linux listeners.** They run with `--restart unless-stopped` in
  `Ubuntu-22.04`. The task `WSL-Ubuntu2204-Keepalive-DependabotRunner` starts
  that distro at boot without a logon (S4U, 999 retries), and Docker is
  enabled under systemd.
- **minisforum-ms01.** All 21 runner units are systemd user units with
  `Restart=always`.

## Hosts not used, and why

- **dtm-super-nuc Linux.** No listener was added. The pool runs 28 listeners
  against a measured ceiling of 27, plus 8 temporary ones (sentinel-utils
  `ci-runners/dtm-super-nuc/README.md`).
- **dtm-p1gen9.** It is the stm32n6570 bench host, and its load was 100%.
- **dtm-carbon-two.** It is a 10-core laptop in active use. It could host one
  gated runner like dtm-p1gen7's if more Windows capacity is ever needed.
- **dtm-carbon.** It has 4 cores and 16 GB, and another local user is signed
  in.
- **qnap.** It is an Atom CPU, and it already runs one light runner. That
  runner is a bare `run.sh` process under Container Station. Reading what
  restarts it needs admin on Container Station, so it is unverified.

## Other repositories

- **Sharing.** The account is a user, not an organisation, so runner groups
  that share one listener across repositories are not available. Every runner
  belongs to one repository.
- **Recent queue wait.** Queue wait was measured over the last 10 runs from
  the last three days of each merge-autopilot repository. Most start jobs within seconds. Two
  have a real backlog:
  - **david-t-martel** has a single NUC listener for 11-job runs, and 4 runs
    were queued at 21:30Z.
  - **sentinel-reed-sensors** jobs waited 198 s at the median and 483 s at
    p90.
- **Stale queued runs.** Runs that wait for labels no runner carries are weeks
  or months old: clarius (5), sam3_testbed (2), vigil-ai-tpm (1) and
  sentinel-friction (1). Cancelling them clears the queue counts that the
  failover monitor reads.

## Findings for the owner

- **Sharing model: recommend org-level runner groups.** Without a sharing
  model, each repository needs its own listeners.
  - **Recommended:** move the CI-heavy repositories into an organisation
    (DTMVentures already holds headscale-ops) and give them org-level runner
    groups.
    - It is GitHub's supported way to share one listener across repositories,
      and it needs no new code.
    - The cost is the move itself. Repository URLs (GitHub redirects the old
      ones), secrets, variables and the merge-autopilot `repos.json` entries
      move with the repositories.
  - **Alternative:** a dispatcher that registers an ephemeral just-in-time
    runner for each queued job (`generate-jitconfig`) from one pool. It keeps
    the repositories where they are, but it is new code to build and run.
  - Transferring repositories is the owner's decision, so it was not started.
- **Backlog has cleared.** david-t-martel and sentinel-reed-sensors had no
  queued runs at 00:20Z on 2026-12-01.
- **dtm-work FSMonitor daemons.** About 190 `git fsmonitor--daemon` processes
  were running on dtm-work, a consequence of its system-wide
  `core.useBuiltinFSMonitor=true`.
- **Global git config in the Windows job.** `verify-windows-flash-workflow`
  runs `git config --global core.longpaths true`, which persists in NETWORK
  SERVICE's profile on every Windows runner host. Scoping it to the job belongs
  in the workflow-routing change.
- **Windows routing.** `main` still routes the Windows job to hosted
  `windows-2025`, so the five self-hosted Windows runners serve only branches
  that carry the routing change.
