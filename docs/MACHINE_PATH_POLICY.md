# Machine PATH and binary-location policy

Install, test, run: `pwsh -NoProfile -File Tools/SystemScripts/Machine/Test-MachinePath.ps1` audits a host
(read only; exit 0 clean, 1 warnings, 2 errors). `Repair-MachinePath.ps1` shows the plan and, with `-Apply`, rewrites the PATH and
the agent-home-hostile wrappers. File archival is report-only; `-ApplyArchive` is refused (see "Deferred on purpose").
Tests: `Invoke-Pester Tests/Unit/MachinePath.Tests.ps1`. The policy data is
[machine-path.policy.json](../Tools/SystemScripts/Machine/machine-path.policy.json); the code is
[MachinePath.psm1](../Tools/SystemScripts/Machine/MachinePath.psm1),
[Test-MachinePath.ps1](../Tools/SystemScripts/Machine/Test-MachinePath.ps1),
[Repair-MachinePath.ps1](../Tools/SystemScripts/Machine/Repair-MachinePath.ps1) and the PATH section of
[Sync-MachineEnvironment.ps1](../Tools/SystemScripts/Machine/Sync-MachineEnvironment.ps1), which now reads the same policy.
See also `~/.agents/RUST_TOOLING.md` for the cargo home.

## Native build concurrency

On Gen9, [the machine profile](../Config/machine-profiles/dtm-p1gen9.json)
caps Cargo, CMake, and Make at two workers per invocation after environment
synchronization. New process sessions pick up the persisted values. Use the
repository's fleet CI runner for long builds. `Sync-MachineEnvironment.ps1
-DryRun` reports the selected cap before writing.

## What the audit found (dtm-p1gen9, 2026-11)

1. **Two PATH compositions are in use.** Windows builds a new logon's PATH as machine entries then user entries. The
   owner's shells and agent sessions put user entries first. A command that exists in both a user bin directory and a
   machine directory therefore resolves differently depending on how the process started. Fourteen names did so
   (`gpg*`, `gcloud`, `gswin64c`, `cpack`, `ctest`, `usbipd`, `ykman`).
2. **The PATH is not what makes lookups slow.** Probing all 60 directories takes about 25 ms. A missing command in
   PowerShell costs 400 to 800 ms because of module auto-discovery over `PSModulePath` (9 roots, one with 90 modules). With
   `$PSModuleAutoLoadingPreference = 'None'` the same lookup takes 25 ms. `Resolve-MachineCommand` is a PATH-only
   lookup that takes 5 to 15 ms; use it for "is this tool installed" probes.
3. **Agent homes pollute the registry.** The dotnet SDK appends `<profile>\.dotnet\tools` to the user PATH on first run
   ([docs](https://learn.microsoft.com/dotnet/core/tools/global-tools): "added to the user's path when the SDK is first
   run"). In a Claude Code session that profile is the agent home, and 147 agent homes exist on that host.
   `DOTNET_ADD_GLOBAL_TOOLS_TO_PATH=false` (documented) switches it off; the policy requires it.
4. **Wrappers that use `%USERPROFILE%` break in agent homes** when the path exists only in the real profile. Thirteen
   wrappers in `~/bin` did.
5. **Within one directory the shells disagree.** `cmd.exe` runs `name.exe` before `name.cmd`; PowerShell runs `name.ps1`
   first. Ten names have both (`claude`, `cargo`, `gcloud`, `rust-analyzer`, ...). Intentional ones are listed in the policy.

## The policy

* **Real profile only.** Every tool resolves the profile from the registry (`ProfileList`), never from `USERPROFILE` or
  `HOME`, and writes absolute entries. `%USERPROFILE%` never appears in a PATH value.
* **User PATH order.** `{UserHome}\.local\bin` (self-updating installers: claude, uv, python shims), `{UserHome}\bin`
  (wrappers and Rust utilities), `CARGO_HOME\bin`, dotnet, go, agy, OpenSSH, PowerShell, `PC-AI\bin`, WinGet links, then
  everything else in its existing order. `.local\bin` stays ahead of `WindowsApps` so `python` never reaches the Store stub.
* **Cargo.** `CARGO_HOME\bin` is the canonical cargo bin directory. `~\.cargo\bin` is forbidden on PATH. The directory itself
  is left alone while Codex's MCP commands still point into it.
* **Intentional overrides** of Windows or machine commands are named in `intentionalShadows` with a reason: `bash` (Git
  bash beats the WSL launcher), the Rust `where`, `whoami`, `hostname`, `sort`, `more`, `expand`, `tree`, `cmd`, and the
  `python`, `docker`, `npm` wrappers. They only apply in user-first shells; that is accepted.
* **No pass-through wrappers.** A `.cmd` whose only job is to call the same-named program that is already on the machine
  PATH (`gpg.cmd`) adds a `cmd.exe` start (about 70 ms) and a second resolution order. `Repair-MachinePath.ps1` reports it as an
  archive candidate; moving it is deferred.
* **Archive, never delete (report-only for now).** Superseded files would move to `<bin>\.superseded\<name>-<sha12><ext>` after a
  reference search (live MCP configs, Codex, Gemini, VS Code, git and ssh config, hooks, `.machine`, surviving managed wrappers,
  scheduled tasks, services and running processes) finds nothing that names them. The analysis always runs and the report marks
  each candidate eligible, unsafe or blocked; no file moves, `-ApplyArchive` is refused with exit 2 before anything is touched, and `Sync-MachineEnvironment.ps1` never runs
  the repair script.
* **Only a copy that would actually win is a twin.** An identical copy elsewhere on PATH justifies archiving a `~/bin` exe only
  when it is the first runnable candidate left, and never when it lives under the profile's `AppData` (WinGet Links,
  WindowsApps): the Codex sandbox users cannot read it, so the `~/bin` copy is the one they can run.
* **Per-host overrides** live in `hostOverrides` in the policy. The audit, repair and
  [environment sync](../Tools/SystemScripts/Machine/Sync-MachineEnvironment.ps1) use the Windows machine name for
  policy selection, build limits and report labels. dtm-work uses `keepOrder` and a machine-PATH addition because
  its services never see the user PATH (it keeps `~/bin` and `~/.local/bin` in the machine PATH on purpose) and
  its `python.cmd` and `npm.cmd` wrappers are deliberate. (Its sshd sessions do get its 927-character user PATH, measured
  2026-12-15.) A directory present in both scopes is informational, not a defect.
* **No machine PATH entry may expand shorter than its text.** Win32-OpenSSH up to 10.4.0.0p1 joins the machine and user
  PATH using the size of the unexpanded machine value
  ([PowerShell/Win32-OpenSSH#2474](https://github.com/PowerShell/Win32-OpenSSH/issues/2474), fixed in
  [openssh-portable#888](https://github.com/PowerShell/openssh-portable/pull/888) after that release). When `%SystemRoot%`
  (12 characters) expands to `C:\WINDOWS` (10), a NUL is left before the user PATH, and every ssh session gets only the
  machine PATH while every other user variable arrives. The audit reports `PATH-SHRINK` as an Error (exit 2), and
  `Repair-MachinePath.ps1 -IncludeMachine` writes the system variables in such entries (`SystemRoot`, `windir`,
  `SystemDrive`, the `ProgramFiles` family, `ProgramData`, `ALLUSERSPROFILE`) as literal paths that expand to the same
  directories; any other variable is left for a person to fix. Measured 2026-12-15 on OpenSSH 10.4p1:
  * dtm-p1gen9 and dtm-super-nuc had `%SystemRoot%` entries in a REG_EXPAND_SZ machine PATH, and their ssh sessions lost
    the user PATH (no `bw`, `sccache` or `cargo`). dtm-p1gen7 and dtm-work have literal machine PATHs and kept theirs;
    dtm-p1gen7's is 2466 characters.
  * On dtm-p1gen9, length made no difference: the same user PATH as REG_SZ (2063 characters) and an 8.3-shortened one
    (1657) were both still lost. With only the machine PATH's `%SystemRoot%` entries written out, all 42 entries of the
    original 2063-character user PATH arrived.

  PC-AI #611 misread this as a 2047-character user PATH limit; its `PATH-LEN-USER` error and dtm-super-nuc's cargo-bin
  machine addition are gone. Both scopes keep the `PATH-LEN` warning at `lengthWarn`. Once a Win32-OpenSSH release that
  contains #888 is installed, the literal entries remain harmless.

  Installers and Windows updates can add `%SystemRoot%`-style entries again, so a single repair is not enough: the audit has
  to run again later. [Invoke-PcaiToolingHealth.ps1](../Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1)
  repeats the audit on every full pass; `-Quick` and `-DryRun` skip it. `Get-PcaiMachinePathAudit` runs
  `Test-MachinePath.ps1 -Format Json -NoHash` from the directory of the running script. The task runs a copy that
  [Install-PcaiLinkHealthTrigger.ps1](../Tools/SystemScripts/Networking/Install-PcaiLinkHealthTrigger.ps1) placed in
  `%LOCALAPPDATA%\PC-AI\health-bin\<hash>`, and on Windows that payload also carries `Test-MachinePath.ps1`,
  `MachinePath.psm1` and `machine-path.policy.json`. So the audit is covered by the same SHA-256 manifest as the
  script, and the scheduled run executes nothing from a repository checkout. (On 2026-12-15 the PC-AI checkout on all
  four Windows hosts was dirty or stashed and 9-31 commits behind; a checkout copy would have lacked `PATH-SHRINK`.)
  The check only reports: an Error finding such as `PATH-SHRINK` raises the run to `warn` and names the code in the bus
  summary, a skipped or failed audit is named in the summary, and warnings are counted in `status.json` without
  changing the severity. The repair stays a manual `Repair-MachinePath.ps1 -IncludeMachine`.

  The `\PC-AI\ToolingHealth` task is registered on every fleet Windows host (checked
  2026-12-15). A host repeats the audit only after the installer has been run again from a source that contains this
  check; until then its summary says the audit is not installed. Before this, no scheduled task on those hosts ran the
  audit, directly or through `\Fleet\FleetHygiene` (one host only).
* **Poppler runs from its staged directory.** `Sync-MachineEnvironment.ps1` appends a staged Poppler directory to the user PATH
  if no planned user PATH or current machine PATH directory already contains `pdftotext.exe`, `pdftoppm.exe`,
  `poppler.dll`, and `lcms2.dll`. The newest qualifying versioned directory under `~/bin/pdf-tools/` takes precedence over
  staged installer copies. The sync preserves existing PATH order and command files.
  Older top-level Poppler hardlinks can still shadow the staged executables. Assess them with the existing reference and
  replacement checks before archiving. Rustup proxy maintenance stays separate.

## Running it

```powershell
pwsh -NoProfile -File Tools/SystemScripts/Machine/Test-MachinePath.ps1 -Timing          # audit
pwsh -NoProfile -File Tools/SystemScripts/Machine/Repair-MachinePath.ps1                # plan plus archive report
pwsh -NoProfile -File Tools/SystemScripts/Machine/Repair-MachinePath.ps1 -Apply -SkipArchive -SkipWrappers   # PATH only
pwsh -NoProfile -File Tools/SystemScripts/Machine/Repair-MachinePath.ps1 -Apply         # PATH and wrappers; archival stays report-only
```

The plan also says whether the kept user entries change order and which commands would then start another program. Read
that list before `-Apply`: removing duplicates alone changes no command, but the policy head block can.

`-Apply` writes `<profile>\.machine\backups\path\<host>.{user,machine}.path.bak-<hash>` (first line `kind=...`, second line the
raw value), a before/after resolution baseline and a before/after `Get-Command -All` capture from a fresh `pwsh` and from
an agent-home environment, and prints every command whose winner changed. A command that stops resolving exits 2.

Machine PATH changes need an elevated session and `-IncludeMachine`. New sessions pick the change up; the script
broadcasts `WM_SETTINGCHANGE` for running Explorer-launched shells.

## Deferred on purpose

* **Applied archival (`-ApplyArchive`) is deferred to a follow-up PR.** Seven review rounds on this change were almost all edge
  cases of automatically moving duplicate wrappers and binaries, and a destructive file move does not belong in an unattended
  sync path. Until that PR lands `-ApplyArchive` fails with "applied archival is deferred to the follow-up PR described in docs/MACHINE_PATH_POLICY.md" and exit 2 before any file is read or moved, Sync never runs the script, and the report is the contract.
  The follow-up must satisfy these winner and reference rules (each already has an analysis test in
  `Tests/Unit/MachinePath.Tests.ps1`):
  1. The surviving copy is chosen from the PATH as it will be after the apply, including planned machine entries with
     `-IncludeMachine`, never from the old PATH or a directory the run removes (`Get-MachineEffectivePathDirectories`).
  2. The replacement must be the first remaining candidate in BOTH cmd.exe order (`.com .exe .bat .cmd` within a directory) and
     PowerShell order (first directory with any candidate; a `.ps1` there wins), excluding files already queued
     (`Test-MachineReplacementWins`).
  3. A twin under the profile's `AppData` is never the survivor (Codex sandbox users cannot read it); repo build output and
     cargo bin directories are not stable survivors; `~/.local/bin` is never an archive source.
  4. Reference discovery covers live config, hooks, `.machine`, scheduled tasks (COM-handler actions included), services, running
     processes and every surviving managed wrapper, including `%~dp0`, `$PSScriptRoot`, `dirname "$0"` and any sibling file
     whose full name appears in a wrapper (`Get-MachineReferenceCorpus`). Any unreadable source disables archival (fail closed).
  5. An extensionless bash shim (`#!/bin/sh` or `#!/usr/bin/env sh` then `exec "C:/.../name.exe" "$@"`) is archived only when its
     same-named target still wins in both shells once the shim is gone. A surviving extensionless file blocks archiving the
     same-named `.cmd`, `.bat` or `.exe`, because PowerShell lists it first and cannot run it
     (`Get-MachineExtensionlessSibling`, `Get-MachineBashShimTarget`).
  6. Hardlinks (rustup proxies, pdf-tools) and intentional shadows are never archived; versioned variants that a wrapper or config
     names are skipped.
  7. Every move is preceded by the backup and the before/after resolution baseline with a failing exit when a command stops resolving.

* **Module publication and PSModulePath rewriting** are not in the tracked `Sync-MachineEnvironment.ps1`. The copy installed under
  `~/.machine` used to perform them; on dtm-p1gen9 it has been identical to the tracked script since 2026-12-01 (checked
  2026-12-14), so nothing publishes modules automatically there. Run `Tools/Install-PcaiDevModules.ps1` or
  `Tools/Sync-PowerShellModuleRelease.ps1` by hand when modules change. They are a separate concern (replacement validation including `RootModule` payloads and
  syntax, linked installs, preserving installed `Config` overrides as `Tools/Install-PcaiDevModules.ps1` does, and keeping OneDrive
  discoverable until a migration succeeds) and get their own change instead of growing this one.
* The stray `~\.cargo` and `~\.rustup` homes keep being written by a context that lacks `CARGO_HOME`/`RUSTUP_HOME`. Codex's
  `shell_environment_policy.inherit = "core"` is the leading suspect. Pruning them needs the Codex MCP commands repointed first.
* Copies that differ between `~\bin` and `~\.local\bin` (`vigilclarius-*`) need an owner decision; modification time does not
  say which build is correct.
* `.ps1` wrappers that use `$HOME` are reported, not rewritten, because a textual rewrite is unsafe inside expressions.
* `PSModulePath` roots (OneDrive modules) drive the 500 ms missing-command cost and belong to the profile lane.
