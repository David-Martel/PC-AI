# TODO

This is the active high-level backlog for `PC_AI`. Completed historical work
should be recorded in the relevant report, context snapshot, or specialized
ledger instead of left here as active work.

Last reconciled: 2026-12-24, sections 1a, 1c and 1f only, against `main` at 4de9b23a
(CI run 51516866789, Linux run 51516866862). Earlier: 2026-12-19, 2026-10-11, 2026-09-07.

## 2026-10-11 Windows fleet and VIGIL closeout

Current evidence and disposition: [Windows fleet closeout](docs/windows-fleet-closeout.md).
The [VIGIL-Eko integration plan](docs/vigil-eko-integration.md) records camera,
pose-worker, Windows/Linux and signal-provenance acceptance boundaries.

- [x] Reconcile current upstream into the Windows fleet branch without losing
  historical profile WIP; qualify native nullable measurements, read-only fleet
  discovery, media checks and staged module deployment.
- [x] Review the public profile workaround and bounded crash collector for
  publication, including isolated profile probes and missing-provider values.
- [x] Merge the Windows fleet/profile work after all 12 final-head checks pass;
  fast-forward local main and retire owned merged branches and backed-up stash.
- [x] Review PR182's canonical LLM-helper test admission repair. Its owner
  concurrently published the approved-name fix; preserve the tested alternate
  proposal and retire its owned temporary worktree.
- [ ] Audit Windows coverage selection and enforcement against the 85% target
  in [CI](.github/workflows/ci.yml). The archived integration drafts
  [#182](https://github.com/David-Martel/PC-AI/pull/182) and
  [#233](https://github.com/David-Martel/PC-AI/pull/233) are closed. Evaluate
  any still-needed source from #233 as separately reviewed changes. See the
  [fleet closeout](docs/windows-fleet-closeout.md#later-disposition).
- [ ] Integrate Candle dependency upgrades together with media/CUDA coverage,
  and validate mistral.rs upgrades with that backend enabled. CPU-only green CI
  does not establish optional backend compatibility.
- [ ] Finish shared native ABI/schema versioning, cancellation/progress/error
  contracts and benchmark-backed acceleration import/search improvements. — duplicate of TODO.md:622-628 and optimization.TODO.md:272-332 (umbrella)
- [ ] Validate the full staged PowerShell release in its intended deployment;
  rebuild compiled clients affected by nullable managed measurement signatures.
- [ ] Obtain Claude's Eko source-ownership acknowledgment; retain the active
  locked worktree and close the reviewed transport/UI reliability findings.
- [x] Merge Eko duplicate/integrity and camera lifecycle/freshness fixes with
  Windows WinRT/session and Windows/Linux pose-sidecar CI (Eko PR4 and PR5).
- [ ] Implement a Linux BlueZ backend and Linux UVC capture; qualify Dell
  UVC/pose and multi-site acquisition through recorded physical HIL.
- [ ] Complete physical power-path comparison and hang evidence collection on
  the NUC. Software changes do not establish a hardware freeze cure.

## 2026-10-03 Fleet and repository closeout

The Milly maintenance evidence is in `Reports/milly-fleet-20261002/README.md`.
Local OS, firmware, rendering/toolchain and Cog desktop checks are qualified
component results; they do not establish fleet or physical acceptance.

- [x] Recover Ubuntu 26.04.1, update firmware and the recommended NVIDIA driver,
  install rendering/development tools, and validate isolated ROS/build/GPU/SSH paths.
- [x] Preserve the private ASUS backup and unrelated worktree/untracked data.
- [x] Independently review the six signed maintenance commits against current main.
- [x] Repair native-process deadlines for blocked stdin and inherited output pipes,
  and validate owned-process cleanup and portable native documentation controls.
- [x] Merge PC-AI PR163 after the final exact reviewed head passes refreshed CI.
- [x] Finish safe PC-AI dependency/source PR integration; PR116, PR120, PR147,
  PR160, PR161, PR164, PR165, PR166 and PR167 are merged.
  Retain qualified CUDA/dependency
  blockers and owner-held worktrees. Refresh current branch/PR dispositions in the
  repository closeout receipt rather than treating cached refs as custody proof.
- [x] Merge VIGIL optional endpoint PR2462 after routed-SSH/process-lifetime repair,
  independent source review,89 real tests and exact-head CI. PR2456 is also merged.
  Remove the owned endpoint worktree while preserving verified private QA custody.
- [x] Remove obsolete duplicate cloud-init logrotate and stale Postfix rsyslog
  configuration from active scans, preserve hashed private rollback copies, and
  validate logrotate execution and rsyslog restart. Reclaim about 6.6 GiB of
  downloaded APT archives; current package audit and available-upgrade checks pass.
- [x] Validate all nine Firefox profile databases structurally, including WAL-aware
  private copies for original users, and establish preservation of Cog's empty
  address book against its backup. Original-user acceptance remains pending.
- [x] Refresh six held dependency PRs and coordinate proposed Candle consolidation
  with the source owner; preserve feature/build blockers and the foreign worktree.
- [x] Reapply existing Windows Process Lasso tuning after reviewed preview and
  hashed rollback backup; its six current-state checks now pass without restart.
- [x] Restore expected W: through its existing mount task after exact identity and
  no-use preflight; task and fresh boot mount validator return 0. Future-boot
  ordering and the stale diagnostic-report warning remain pending.
- [x] Resolve the inherited apport-autoreport vendor upload failure through an
  appropriate supported path; preserve crash reports and existing telemetry policy. — obsolete 2026-12-14: the laptop host it describes has left the fleet (retired-host scrub a309e339)
- [ ] Retire the deregistered CargoTools junction remnants and Python bytecode cache
  once automatic approval review permits the exact guarded filesystem deletions.
- [x] Reconcile the default Windows media-server CRT profile at the native build
  configuration layer; static-profile CPU passes do not close the MD/MT link failure. — done: d25de421 sets `/MD` for x64 MSVC C++ in `.cargo/config.toml:16-20`; the windows-latest `pcai-media --features upscale` linked tests pass on main (media-upscale.yml run 40898610585) (verified 2026-12-14)
- [x] Obtain the existing Sunshine provider reference and affected seat/firewall
  scope from its owner, then validate authenticated video/input/reconnect and the
  full VIGIL UI with matching production ROS message packages. — obsolete 2026-12-14: the laptop host it describes has left the fleet (retired-host scrub a309e339)
- [x] Identify direct USB4NET peers and measure simultaneous TCP throughput on
  both edges. Use the [USB4 TCP hardware test](docs/usb4/hardware-testing.md)
  for repeatable underlay measurements and release evidence.
- [ ] Qualify the CalDigit path separately and investigate the direct-link
  duplex asymmetry before raising the affected edge's performance baseline.
  The four-stream trial dropped to 1.48 / 21.31 Gbps on one edge. A later
  single-stream trial on the merged revision measured 15.42 / 2.46 Gbps on
  the other edge. Retain failed receipts alongside passing runs.
- [x] Validate eduroam/MWireless using usable supported credentials, provision
  AMT with its own management credentials/network, and qualify physical HIL paths. — obsolete 2026-12-14: the laptop host it describes has left the fleet (retired-host scrub a309e339)
- [x] Validate original-user/browser behavior and remaining Cog revision provenance
  before deleting the retained ASUS backup. — obsolete 2026-12-14: the laptop host it describes has left the fleet (retired-host scrub a309e339); deleting the retained backup stays an owner data decision
- [ ] Obtain Claude's corrected F2 tooling matrix. Codex TPM has acknowledged
  ownership of the next fixture-only derived-Needs proposal using existing CSV
  and requirements_dag/sync_docs, preserving IDs and publication boundaries.
- [ ] Implement and validate the proposed read-only synthetic rendering adapter
  after source-owner schema/auth/TLS selection. Core.js currently requires local
  Qt WebChannel; Foxglove WebSocket is not a guidance HTTP/SSE listener. Record
  stale/reconnect and no-command controls in the existing closeout receipt.

- [x] Review Claude's exact optional CI-runner profile PR and Podman/Docker choice;
  preserve rendering responsiveness with opt-in resource limits, enforce live policy
  during existing-container restart, and validate storage
  and stop/drain behavior before changing Milly's installed container engine or role. — obsolete 2026-12-14: the laptop host it describes has left the fleet (retired-host scrub a309e339)

These remaining acceptance items keep their existing HOLD/Pending boundaries.
No production compute placement, release quorum or static DDS membership changed.

## 2026-09-07 Reconciliation

Verified by running the checks, not by reading the ledger.

**Validation anchors** (the commands at the bottom of this file) — all
re-executed on 2026-09-07:

| Anchor | Result |
|---|---|
| Boot/session Pester (`Tests\Boot\*`) | 28 passed, 0 failed, 1 skipped (85s) |
| CargoTools `Test-BuildEnvironment -Detailed` | pass; one advisory — no Defender exclusions on `T:\RustCache` |
| C# bridge `dotnet build PcaiNative.csproj` | succeeds, 1 warning (unresolved XML cref `pcai_media_free_string`) |
| Rust MSRV | September baseline: 1.85. Superseded 2026-10-11 in Native/pcai_core by 1.95 for locked sysinfo, with matching workspace Clippy metadata. Deploy has a separate baseline. |
| LLM evaluation | not run — needs a local GGUF model, not available unattended |

**Evidence freshness under `Reports\`** — the items in section 1 below name
four verification tools. Their newest evidence:

| Tool | Newest evidence | Age at reconciliation |
|---|---|---|
| `Test-SyncProviderHealth.ps1` | 2026-06-06 (`workstation-audit-20260606-124859\direct-pass-20260606\`) | 3 months |
| `Test-BootMountHealth.ps1` | 2026-06-06 (`workstation-audit-20260606-124859\boot-mount-health-refresh.txt`) | 3 months |
| `Test-ProcessLassoBootSafety.ps1` | 2026-06-06 (`workstation-audit-20260606-124859\process-lasso-boot-safety.txt`) | 3 months |
| `Collect-DrivePerformanceSyncRisk.ps1` | 2026-04-30 (`drive-performance-sync-risk\20260430-153629\`) | 4 months |

Corrected 2026-09-07: the Process Lasso row first read "2026-09-07
(`processlasso-governor-watchdog.json`) | current", which was wrong twice over.
That file is written by `Register-ProcessLassoGovernorWatchdog.ps1:109`, not by
`Test-ProcessLassoBootSafety.ps1`, and its `GeneratedAt` is 2026-08-19 even
though its mtime is 2026-09-07. **Use the `GeneratedAt` field inside these
artifacts, never the file mtime** -- several `Reports\` subtrees have uniform
mtimes from a bulk copy (the four `2026-06-19 22:23` directories all contain
artifacts whose internal timestamps read 2026-06-06). Getting this wrong makes
stale evidence look current, which is the one error mode this table exists to
prevent. All four tools are in fact 3-4 months stale; none is current.

`boot.TODO.md`'s 2026-06-06 block already records that
`Test-SyncProviderHealth.ps1 -SinceMinutes 60 -PassThru` passes for
OneDrive/GoogleDrive with only a stale iCloud warning, and that
`Test-BootMountHealth.ps1` passes with `PostRebootFailureCount = 0`. The first
two items in section 1 below were therefore satisfied as of 2026-06-06; they
are kept open only because the evidence has aged past a reboot cycle and
`Collect-DrivePerformanceSyncRisk.ps1` has not been re-run since April.

**Path references checked** — every `Tools\`/`Tests\`/`Modules\`/`Config\`/
`Deploy\` path named across the six ledgers was resolved with `Test-Path`
(47 paths). One is genuinely stale:

- `Tests\Evaluation\Invoke-FunctionGemmaEval.ps1`, a validation anchor in
  `llm.TODO.md`, does not exist and never has. The script is at
  `Tools\Invoke-FunctionGemmaEval.ps1` (also exported from
  `Modules\PC-AI.LLM\Public\`). Corrected in `llm.TODO.md`.

Two others resolved on closer inspection and are NOT defects:
`Tools\Collect-BinScriptRisk.ps1` is a *proposed* script inside an open
checkbox in `boot.TODO.md`, not a reference to something missing; and
`CargoTools` is present at both `%LOCALAPPDATA%\PowerShell\Modules\` and
`~\Documents\PowerShell\Modules\`, so `optimization.TODO.md`'s path is right.

**Superseded by fleet policy**: section 5's `rag-redis` integration items
(here and in `Deploy\rust-functiongemma-train\TODO.md`) conflict with the
workstation-level instruction that `rag-redis` is retired and must not be
reintroduced. Left in place but marked, pending an explicit decision.

**CI/tooling state**: five Weekly Maintenance checks and the Jules Review
workflow had been failing since at least 2026-08-24, and `release-cuda.yml` was
not valid YAML and had never run. Repaired in the 2026-09-07 pass; see
`git log --grep "never actually run"`.

## Recently Reconciled

- Prompt/tool-schema parity, module fallbacks, routed JSON enforcement, and
  bounded deterministic tool envelopes are complete.
- FunctionGemma health/model metadata, deterministic required-tool routing,
  GPU selection, and LoRA adapter load support are complete.
- Native `pcai_fs` consolidation, the capability registry, and native DLL
  availability/graceful fallback tests are complete.
- Boot/session tooling now has maintained VHD wrappers, Task Scheduler
  registration, Process Lasso policy/validation, OneDrive repair tooling,
  `-h`/`--help`, and `-DryRun` contract tests. The operational ledger is
  [boot.TODO.md](boot.TODO.md).
- Task Scheduler and selected system-modifying scripts from `C:\Scripts`,
  `~\.machine`, `~\.local\bin`, `~\bin`, OneDrive PowerShell script folders,
  and UDM startup folders are centralized under `Tools\SystemScripts`.
- ~~Recent dependency-security work is merged to `main`; no open Dependabot PRs
  or alerts were present at the last validation.~~ ~~**No longer true as of
  2026-09-07**: 6 Dependabot PRs are open (oldest 2026-06-23), GitHub reports 1
  high-severity alert on `main`, and `cargo audit` found 3 live RUSTSEC
  advisories — which had gone unseen because the Security Scan job could never
  reach its Cargo Audit step.~~ **Cleared 2026-09-08.** The advisories are fixed
  on `main`, the backlog is drained (see the triage item below), and
  `cargo audit` on `Native/pcai_core` is exit 0 — 776 dependencies, 0
  vulnerabilities, and 5 advisory warnings across 4 crates: `core2`, `fxhash`,
  `number_prefix` and `paste` are all unmaintained, and `core2` is additionally
  yanked, so it accounts for two of the five. `cargo audit` fails on
  vulnerabilities, not warnings, which is why the exit code is 0.

## Active Priorities

- [ ] Use the [AI qualification matrix](docs/ai-build-qualification.md) to reconcile build target selection and runtime device admission. Prioritize installed CPU, CUDA with and without an attached GPU, and a maintained Intel GPU backend. Gate model promotion on model-hash-pinned functional evidence and use the benchmark admission rules for any reported acceleration.

### 1. OneDrive, Boot, And UI Responsiveness

- [x] Monitor OneDrive after installer repair and reset until at least one clean
  60 minute `Tools\Test-SyncProviderHealth.ps1 -SinceMinutes 60 -PassThru` run
  shows no new OneDrive/FileSyncHelper WER events. Refreshed 2026-10-03: exit 0,
  no WER events, failures or warnings; sync-progress trends remain separate.
- [ ] Validate registry rollback after a clean reboot using
  `Tools\Collect-DrivePerformanceSyncRisk.ps1`, `Tools\Test-BootMountHealth.ps1`,
  `Tools\Test-SyncProviderHealth.ps1`, and
  `Tools\Test-ProcessLassoBootSafety.ps1`. — duplicate of boot.TODO.md:930
- [ ] Decode and triage stale/non-primary OneDrive scheduled task results,
  especially `0x8004EE04` and `267011`, before deleting or rewriting tasks. — duplicate of boot.TODO.md:1073
- [ ] Decide whether Dropbox/Proton/other nonessential cloud providers should
  start after VHD mount health rather than during logon. — duplicate of boot.TODO.md:971
- [ ] Keep `UnifiUdmDriveStackStartup` disabled until OneDrive has a clean
  health window; then choose SMB+Rclone repair or an explicit rclone-only mode. — duplicate of boot.TODO.md:994
- [ ] Capture the next touchpad glitch immediately with OneDrive I/O, Process
  Lasso log lines, HID/I2C/Kernel-PnP events, top disk I/O, and sync-provider
  state. — duplicate of boot.TODO.md:1003
- [ ] Harden or quarantine high-risk `~\bin` startup/network/archive/RAG scripts
  before any new boot/logon use; migrated copies now live under
  `Tools\SystemScripts`; see `Reports\bin-script-risk-review-20260430.md`. — duplicate of boot.TODO.md:1016

### 1a. CI And Test-Suite Debt (opened 2026-09-07)

Surfaced by the CI repair pass; each item is a real measurement, not a
suspicion.

- [ ] Reduce the Windows PowerShell 5.1 failure count. Baseline is **374**
  failed / 888 total, recorded in `Tests\powershell-51-baseline.json` and
  measured on run 34152822239; the Weekly Maintenance job gates against
  regression only, and is `disabled_manually` (last run 2026-10-12, failed), so
  nothing checks this number today. (An earlier reading of 456 predates excluding the
  `Performance`/`Slow` tags, which were making a *compatibility* gate depend on
  runner speed — it is not comparable.) Note this number was taken before the
  PowerShell test repairs in section 1c landed, so it is now pessimistic and
  should be re-measured. The bulk of it is 42 test
  files that cannot even load, because `PC-AI.LLM.psm1` and
  `PC-AI.Virtualization.psm1` declare `#Requires -PSEdition Core`. Decide per
  module: drop the Core-only requirement where PS7 features are not actually
  used, or tag those suites so 5.1 skips them instead of counting failures.
- [x] Fix the pre-existing PowerShell 7 unit-test failures first documented in
  commit `15f999a` (broken test-to-module contracts in PC-AI.LLM logging and
  process-idle filtering). The WSL vsock bridge share of those is fixed
  (`Install-WSLVsockBridge.Tests.ps1` is now 20/20); the rest are not. — done:
  `PowerShell Tests` passed 5,028 with 0 failed and 54 skipped (run 51516866789,
  verified 2026-12-24).
- [x] ~~Triage the 6 open Dependabot PRs (#50, #51, #52, #53, #62, #64) and the
  1 high-severity GitHub alert on `main`.~~ **Done 2026-09-08 — backlog drained
  to zero.** The alert is fixed and `cargo audit` is clean. Grouping landed in
  #71, so minor+patch now arrive as one PR per ecosystem instead of one per
  crate. Of the PRs that followed: #85 took the 17-update grouped bump
  (`510cbd27`), #86 the four .NET test-package majors (`09935ad2`), #87 held
  `sha2` below 0.11 (`62ec1498`). #84 was refused on evidence — RustCrypto 0.11
  moves digest output to `hybrid-array::Array`, which lacks `LowerHex`, and two
  transitive deps still need the 0.10 line, so it breaks three call sites *and*
  duplicates sha2. #83/#78/#80/#81/#82/#91/#92 were closed as superseded.
  #88/#89/#90 were deferred, not judged: they target `Deploy`, which does not
  compile on `main` and which no CI job builds (see the `Deploy` items below).
- [ ] `Tools\Invoke-DocPipeline.ps1` still reports the FunctionGemma router
  dataset step as an error locally: the CargoTools `cargo` shim's mandatory
  auto-fix phase invokes `cargo fix` with a stray `-` argument. CI is
  unaffected (no CargoTools on the runners), so this is a workstation-only
  break in `Build.ps1 -Component functiongemma-router-data`.
  **Second instance found 2026-09-08:** the same preflight also breaks
  `cargo test --manifest-path <path> -p <crate>`, constructing an invalid
  `cargo fmt` call that dies with a rustfmt usage dump — a failure that looks
  like the crate under test but is entirely the shim. `Get-Command cargo`
  resolves to `~\bin\cargo.ps1`, not rustup's. Workaround for scoped builds is
  to call rustup's binary directly, `$env:USERPROFILE\.cargo\bin\cargo.exe`,
  and set `RUSTC_WRAPPER=sccache` yourself. Both instances are one bug in the
  shim's preflight argument construction. *(2026-12-24, dtm-p1gen9: the second
  instance no longer reproduces; `cargo test --manifest-path
  Native/pcai_core/Cargo.toml -p shared_mcp_header --no-run` exits 0 through the
  shim. The `cargo fix` instance was not retried.)*
- [x] ~~`Portable CI (Linux)` takes far longer than the "~4-6 min" its comment
  claimed, because `cargo test --workspace` builds all seven crates. The
  60-minute cap added on 2026-09-07 is an upper bound, NOT a measurement:
  every dispatched run so far was cancelled by a newer push before it
  finished, the longest reaching 21+ minutes still inside `Rust Tests`. Let
  one run to completion, then set the cap from the real number and consider
  narrowing the workspace scope.~~ **Moot — the workflow was deleted
  2026-09-08.** This repo targets Windows by design; a Linux job running the
  PowerShell suite was a misconfiguration, not coverage. Its one piece of
  genuine coverage, workspace-wide `cargo` checks, moved to
  `rust-guidelines.yml`, which runs on `windows-latest`. See the platform-scope
  note in `CLAUDE.md`.
- [x] **This is what actually holds the `CI Gate` red, and neither half is new.**
  Measured on run 34152812699 and confirmed identical on run 32283624611 from
  2026-08-19, before any of this session's work:
  - `Rust Tests >> Coverage Report` runs
    `cargo llvm-cov --no-default-features --features server,ffi --lib
    --fail-under-lines 70` against `pcai_inference`. Actual line coverage is
    **43.47%** (2741 regions, 1730 lines, 978 missed), so the step exits 1. The
    gap is concentrated in `http\mod.rs` (30.12% lines) and `ffi\mod.rs`
    (45.12%); `lib.rs`, `version.rs` and `backends\mod.rs` are all 91-100%.
    Either write tests for the HTTP and FFI surfaces or lower the threshold to
    a number that reflects reality --- but do not leave a threshold nobody
    intends to meet, because a permanently red gate gets ignored exactly like a
    permanently green one.
  - `PowerShell Tests >> Run Tests with Coverage` sets `Run.Exit = $true` and
    `CoveragePercentTarget = 85`, so it fails on the pre-existing PS7
    test-contract failures already tracked above.
  This describes the historical August/September observations. By 2026-10-11,
  main runs 37844013709, 37843335547 and 37842855172 passed. Main and PR183 both
  report 51.83% against the 85% PowerShell target; that deficit did not fail the
  main job. PR182's repaired head `fac1d1a` now has refreshed checks: 2,897
  passes, zero failures and 40 skips, but its explicit source-bound gate fails
  at 66.9936% (14,616/21,817) against 85%. This verified gate failure and nine
  conflicts with merged main block acceptance. Audit main's separate coverage
  selection/enforcement gap without treating its target-only report as the
  same contract or carrying forward the historical admission failures. — done:
  `CI Gate` is green. `pcai_inference` line coverage is 84.24% against the 70%
  threshold, and no PowerShell test fails (run 51516866789, verified 2026-12-24).
  PowerShell coverage is 57.54% against a target that only reports; that gap
  stays open as TODO.md:26.
- [ ] git-guard's commit-time Rust gate can never PASS in this repo, only
  block. `qa_check_rust` in `git-guard/hooks/common/qa_gate.sh` runs
  `cd "$REPO_ROOT" && cargo fmt --all --check` (and the same for clippy), but
  PC_AI has no root `Cargo.toml` -- the workspaces are at
  `Native\pcai_core` and `Deploy\rust-functiongemma`. Cargo exits "could not
  find `Cargo.toml`", so with `.qa-gate.conf` set to `block` every commit
  touching a `.rs` file was rejected regardless of its quality, which pushes
  people toward `GIT_GUARD=0`. Both are now `off` in `.qa-gate.conf` with the
  reasoning recorded there; CI still enforces fmt and clippy properly under
  `working-directory: Native/pcai_core`. The real fix belongs upstream: teach
  `qa_check_rust` a `rust.dir` (or manifest-path) setting defaulting to
  `$REPO_ROOT`. git-guard is shared fleet infrastructure, so that change needs
  an ownership announcement before anyone makes it.
- [x] The FunctionGemma workspace resolves from [`Deploy/Cargo.toml`](Deploy/Cargo.toml).
  `cargo metadata --locked --no-deps --format-version 1 --manifest-path Deploy/Cargo.toml`
  lists the core, runtime and trainer. [Build.ps1](Build.ps1) uses that workspace
  for FunctionGemma clean and build paths.
- [ ] Qualify the four Windows backend variants in an artifact-only run of
  [the native release workflow](.github/workflows/release-cuda.yml) on a fixed
  commit. Extract each archive, verify its manifest and checksums, and exercise
  startup with a compatible model. CUDA startup needs a compatible runner with
  an NVIDIA device. [The portable archive tests](Tests/Unit/NativeReleaseWorkflow.Tests.ps1)
  exercise the archive contract with staged fixtures.
- [ ] Use one publisher to admit the complete native and PowerShell asset set,
  preserve prerelease state, and sign and verify the release assets. Both
  [the PowerShell workflow](.github/workflows/release.yml) and the native release
  workflow currently publish on `v*` and are manually disabled. Validate a
  staged installer upgrade with configuration preservation and rollback before
  enabling tag-driven publication.

### 1c. PowerShell Test Suite (opened 2026-09-07)

The Unit+Integration suite went from 168 failures to the number recorded below
in one pass. Almost none of that was 168 separate bugs: seven root causes
accounted for the great majority, and each one failed whole files at a time.
The tell was always the same -- assertions as trivial as "the crate directory
exists" were failing, which is never a real defect and always means the setup
block threw, or a mock was silently bypassed.

Fixed (each verified by running the affected file before and after):

- `Join-Path` throws on a null first argument rather than returning null, and
  `CARGO_TARGET_DIR` is unset on the runners. `Get-TestPaths` therefore threw,
  and every FFI suite calls it from `BeforeAll`. 55 failures.
- Pester runs discovery and execution in different scopes, so a helper
  dot-sourced or defined at file top level does not exist when `BeforeAll` or a
  `Mock` body runs. Two separate instances, 26 failures.
- A guideline check swept `target-codex-media*`, which the exclusion list did
  not name, and counted a dependency's generated `built.rs`. 132 of its 133
  findings were someone else's code. 4 failures.
- `Set-LLMConfig` wrote with `[System.Text.Encoding]::UTF8`, which emits a BOM,
  and its tests pointed it at the REAL `Config\llm-config.json` -- so running
  the suite corrupted the repo's own configuration. See also 1d.
- Tests mocked `Test-PcaiInferenceConnection` while the code gated on
  `Test-OllamaConnection`. Both exist, so the mock applied cleanly to a
  function the code never calls. 6 failures.
- Test files imported the same module by `.psd1` in some places and `.psm1` in
  others. PowerShell treats those as two modules with the same name and Pester
  then refuses to mock into either. 3 failures.
- `Get-DeviceErrors`, `Get-UsbStatus` and `Get-SystemEvents` try a NATIVE probe
  before falling back to CIM. Only the fallback was mocked, so results depended
  on what other suites had loaded. 13 failures.

Still open:

- [x] `Tests\Integration\ReportGeneration.Tests.ps1` LLM tests have not been
  reconciled with the refactored provider architecture. `Invoke-PCDiagnosis` no
  longer calls `Send-OllamaRequest`; it walks the configured fallback order,
  gating each provider on `Get-CachedProviderHealth` and calling
  `Invoke-OllamaChat` / `Invoke-OpenAIChat`. Mocks for the current path and a
  real fixture file are now in place (the tests passed a
  `TestDrive:\report.txt` that nothing ever created, and `ValidateScript` on
  `-DiagnosticReportPath` rejected the call before the body ran), but the
  response contract still does not line up: the run now fails on "Cannot bind
  argument to parameter 'Content' because it is an empty string". Whoever owns
  the provider refactor should finish this -- it needs the response shape, not
  more guessing. — done: 23 passed, 0 failed, 0 skipped on dtm-p1gen9 (verified
  2026-12-24). CI does not run this file.
- [x] `Tests\Integration\FFI.Media.Tests.ps1` exercises the real media FFI and
  fails when `pcai_media.dll` is absent, which is always true on CI. It needs
  the same treatment `PC-AI.Media.Tests.ps1` received: detect and skip rather
  than fail, so an unbuilt optional component reads as "not exercised" instead
  of "broken". — done 2026-12-20: added `BeforeDiscovery` detection of
  `PcaiNative.dll` and `pcai_media.dll`, `-Skip:(-not $script:HasMediaDll)` on
  `Lifecycle`/`Model Loading`/`Error Handling` and `IsAvailable`, guarded
  `AfterEach` on `$script:MediaDllAvailable`, removed fall-through
  `Skip-IfNoDll`, and added `Tests/Unit/FfiMediaTestContract.Tests.ps1`.
- [x] `PC-AI.Drivers` (2) and `PC-AI.Gpu` (2) have assertion-level failures that
  are genuinely per-test, not systemic. The GPU ones mock `nvidia-smi.exe` as a
  command, which is worth checking against how the module actually invokes it. —
  done: `PC-AI.Drivers.Tests.ps1` 122 of 122 and `PC-AI.Gpu.Tests.ps1` 14 of 14
  pass (verified 2026-12-24).
- [x] `Step 3: Should analyze PATH for duplicates` fails with "Unable to find
  type [PcaiNative.PcaiCore]" -- another native-type dependency that should
  skip rather than fail when the assembly is absent. — done: passes with the rest
  of `ReportGeneration.Tests.ps1` in a worktree that has no built native binaries
  (verified 2026-12-24).
- [x] The unit suite changes tracked files. — done: on 2026-12-24 all 160 files in
  `Tests\Unit` ran in a fresh worktree and no tracked file changed. Two files
  touched ignored ones and now use `TestDrive`: `LLM-Logging.Tests.ps1` deleted the
  checkout's own `Reports\Logs\llm-router.log` before every test, and
  `ToolingBenchmarks.Tests.ps1` left a report under `Reports\tooling-benchmarks`.
  The ignored `bin` and `obj` output of `Native\DtmTaskRun` is still written.
- [ ] Finish the sweep. Tests that need built native binaries were skipped, and
  `Tests\Integration`, `Tests\Boot` and `Tests\Functional` were not run. Comparing
  `git status --ignored` misses a deleted ignored file and any write outside the
  repository, so also search for calls that remove or write files.

### 1d. Config Encoding (opened 2026-09-07)

- [x] `Config\llm-config.json` and `Config\pcai-tools.json` were committed WITH
  a UTF-8 BOM. PowerShell's `ConvertFrom-Json` tolerates a BOM; Rust's
  `serde_json` does not. `load_default_tools` swallows the parse failure with
  `.ok()?`, so all 31 FunctionGemma tool definitions were silently discarded at
  runtime with nothing reporting a problem. Both files rewritten without a BOM,
  the writer that reintroduced it fixed, and two Rust regression tests added --
  one naming the failure mode, one asserting the real committed schema loads.
- [x] Swept all 261 tracked `.json` / `.jsonl` files. Three more carried a BOM:
  `Deploy\rust-functiongemma-train\data\training_data.jsonl`,
  `Reports\pcai-chat.json`, and `Modules\PC-AI.LLM\llm-config.json`. The first
  two were rewritten BOM-less; the third was deleted, see below. Re-swept: zero
  remaining.
- [x] `Modules\PC-AI.LLM\llm-config.json` was an orphan. All fourteen call sites
  across five modules resolve `Config\llm-config.json`; nothing referenced the
  copy inside the module, it was in no manifest, and its content had diverged
  from the real one. Editing it would have had no effect while looking like the
  authoritative config for that module. Deleted.
- [x] Fixed the two live writers that produced BOMs where they do real damage:
  `Tools\Invoke-JulesSession.ps1` wrote `.patch` files with one, and `git apply`
  rejects those as corrupt -- so the patches were unusable for their only
  purpose; and `Tools\Invoke-AstGrepAutoFix.ps1` rewrites SOURCE FILES in place,
  adding a BOM to every file it touched regardless of whether the autofix was
  right.
- [ ] **7 tracked `.json` files are zero bytes** — 6 of the 17 in
  `Reports\workstation-audit-20260606-124859\` plus
  `Reports\system-assessment-20260606\02-system-notable-events.json`. Zero bytes
  is not valid JSON, and it is not evidence either: a non-empty sibling is a JSON
  array of captured lines, so an empty capture should have written `[]`. This
  survived because PowerShell's `ConvertFrom-Json` accepts empty input without
  error, so nothing ever complained. The fix belongs in whatever wrote them
  (write `[]`, or do not create the file), not in the artifacts — re-running the
  capture is a decision about the audit record, not a cleanup. Listed here rather
  than silently rewritten.

  > **Producers fixed 2026-09-08**, artifacts still untouched by design. Both
  > writers — `Collect-RemainingEventSources.ps1` and `Collect-RefreshEvidence.ps1`
  > in `Reports\workstation-audit-20260606-124859\` — had two compounding bugs:
  > `Get-WinEvent -ErrorAction SilentlyContinue` collapsed *"query succeeded,
  > matched nothing"* and *"query failed"* into the same empty result (Get-WinEvent
  > raises "No events were found" as an error, so both looked alike), and
  > `ConvertTo-Json` on an **empty pipeline emits nothing at all**, so `Out-File`
  > wrote zero bytes. They now distinguish the two outcomes: an empty-but-successful
  > query writes `[]`, a failed one writes a `captureStatus` record naming the error.
  >
  > Note `,$rows | ConvertTo-Json` is the only correct form here —
  > `@() | ConvertTo-Json -AsArray` yields an empty string (the cmdlet never runs)
  > and `ConvertTo-Json -InputObject @() -AsArray` yields `[[]]`.
  >
  > An attempt to rewrite the seven artifacts to `[]` was made and **reverted**:
  > for a capture whose query may have failed, `[]` asserts "nothing was logged",
  > which the run cannot support. Whether to re-run the capture or accept the gap
  > remains an audit-record decision for the owner, exactly as recorded above.
- [x] **git-guard's JSON gate is locale-dependent and will block commits here.**
  `qa_gate.sh:768` runs `json.load(open(f))` with no `encoding=`, so `open()`
  uses the Windows locale codepage (cp1252). Any *valid* UTF-8 JSON containing a
  non-Latin-1 character therefore fails to decode and is reported as "invalid
  JSON", blocking the commit. Hit on `Reports\pcai-chat.json`, whose only sin was
  curly quotes; worked around by re-emitting that file with `ensure_ascii=True`
  so it is pure ASCII with identical decoded content. This is upstream shared
  fleet infrastructure and was deliberately NOT edited from this repo — but any
  future JSON with non-ASCII text will hit it, and the real fix is
  `encoding="utf-8"` in that one call. — done: git-guard 34bf03df (#47) parses JSON from source bytes; installed v0.2.24 `qa_gate.sh:1248` reads the file in binary mode (verified 2026-12-14)
- [x] The `[System.Text.Encoding]::UTF8` writers under `Modules\` that feed
  machine-read files are fixed (2026-12-14): `Update-DriverRegistry` (registry
  JSON), `Backup-NvidiaEnvironment` (backup JSON), `New-DiagnosticReport
  -Format json` and `Optimize-WSLConfig` (`.wslconfig`) now write through
  `[System.Text.UTF8Encoding]::new($false)`. `Tests/Unit/Utf8NoBomWriters.Tests.ps1`
  reads the raw bytes (5 of 7 tests fail on the old code, 7 of 7 pass) and its
  static guard fails on any new BOM writer in `Modules\`. Left alone on purpose:
  the human-readable `.txt` report in `New-DiagnosticReport` and the raw
  env-var value backup in `Cleanup-Helpers.ps1`.
- [x] Remaining `[System.Text.Encoding]::UTF8` writers are in
  `Tools\SystemScripts\Machine\*` (log append) and the gitignored `Release\`
  packaging copy. Lower impact -- `AppendAllText` only writes the preamble when
  creating the file, and `Release\` is build output -- but the same substitution
  applies if those are touched. Note `.GetBytes()` and `StringContent` uses are
  NOT affected: only `WriteAllText`/`WriteAllLines` emit the preamble. — done 2026-12-24:
  the five writers in `Migrate-ProfileLogs.ps1` and `Sync-ProfileLogs.ps1` no longer
  emit it, and the guard in `Tests/Unit/Utf8NoBomWriters.Tests.ps1` now covers
  `Tools\` too. `Release\` is rebuilt from source, so it needs no change.

### 1e. FunctionGemma Cargo Workspace (opened 2026-09-07)

- [x] `Deploy\rust-functiongemma\Cargo.toml` declared its members as
  `../rust-functiongemma-*`, which Cargo rejects outright -- workspace members
  must be hierarchically below the workspace root. The workspace did not resolve
  at all, so everything pointing at it inherited the failure: `Build.ps1`'s
  `functiongemma-workspace` lint/build target, the Dependabot cargo entry for
  `/Deploy/rust-functiongemma` (which is why no FunctionGemma dependency update
  PR has ever appeared), and the `rust-guidelines` matrix entry, which had been
  commented out rather than fixed. Root moved up to `Deploy\Cargo.toml`, with
  `vendor/` excluded so the vendored candle crates are not pulled in as members.
- [x] The `[patch.crates-io]` blocks redirecting `candle-kernels` and
  `candle-flash-attn` to the patched vendored copies lived in two member
  manifests. Cargo honours `[patch]` only at the workspace root, so making these
  crates real members would have silently swapped the CUDA-13-patched kernels
  for stock crates.io ones. Hoisted to the root and removed from the members;
  verified both now resolve to `Deploy\vendor\...`.
- [x] `[workspace.dependencies]` in `Deploy\Cargo.toml` is **inert**: not one of
  the three members uses `dep.workspace = true`, so every version in that table
  is decorative. Either migrate the members onto it or delete it. Leaving policy
  that looks applied but is not is the same trap as the crate lint policy in 1b
  -- the table is currently annotated in place so nobody reads it as enforced.
  Done 2026-12-14: the members now declare every shared dependency as
  `dep.workspace = true`, adding only their own features and `optional`. The table
  dropped `cuda` from `candle-*`, because workspace features are additive and it
  would have switched CUDA on for the CPU-only builds. `Cargo.lock` is byte-identical
  and `cargo tree -e features` matches for every CI feature set; the 20
  "unused workspace dependency" warnings are gone.
- [ ] `rust-guidelines.yml` still skips this workspace, now for its own stated
  reason (CUDA bindgen is unavailable on hosted runners) rather than because the
  path was broken. If a CPU-only feature set is viable, the matrix entry can be
  re-enabled against `Deploy`.

### 1f. Build And CI Plumbing (opened 2026-09-07)

Everything here surfaced only because the earlier fixes made `Build (llamacpp
CPU)` reachable for the first time. It had been `skipped` on every run, and the
CI gate counts `skipped` as passing.

- [x] The llamacpp backend did not compile at all. `llm-base` pins rand 0.8.6;
  the workspace had been bumped to 0.9 without revisiting the one call site, and
  `StdRng::from_entropy` is a 0.8-only API. Pinned this crate's rand to 0.8.
- [x] `Invoke-PcaiBuild.ps1` reported the wrong error. A property slip in a
  `finally` block threw, replacing the real build exception — CI showed "The
  property 'SourceIdentifier' cannot be found" instead of the compile failure.
- [x] The compiler errors were never in the log. Under `--message-format=json`
  every diagnostic is a `compiler-message` record, and only `compiler-artifact`
  was handled, so the log ended at cargo's "due to 2 previous errors" summary
  with neither error above it.
- [x] `Copy-CompiledArtifacts` had never found its target directory in any
  configuration. It guessed `$ProjectRoot/target`, but `pcai_inference` is a
  workspace member (cargo writes to the workspace target) and the dev boxes
  redirect output to `T:\RustCache` besides. It warned and returned, so the
  build reported success having collected nothing. Now asks `cargo metadata`.
- [x] The CI chain around that: Copy Artifacts searched the same impossible
  path, copied nothing, and exited 0; the upload used
  `if-no-files-found: warn`; Integration Tests then failed downloading an
  artifact that was never produced — three steps from the cause. All three now
  fail at the point of failure.
- [x] `rust-cache` pointed `workspaces` at the crate directory in all three Rust
  jobs. `Cargo.lock` and `target/` are at `Native/pcai_core`, so the action was
  keying against a path with neither.
- [x] No job had `timeout-minutes`, so a hang ran to the 360-minute default.
  Bounded from measured durations.
- [x] `.Count` on a `Where-Object` result threw under StrictMode. **Build.ps1
  does not set StrictMode** — it dot-sources `Tools\PcaiModuleBootstrap.ps1`,
  which does, and dot-sourcing runs in the caller's scope. So the whole of
  Build.ps1 is strict with nothing in the file saying so. Any future audit of
  strict-mode hazards has to follow dot-sources, not just grep for
  `Set-StrictMode`. Nine sites fixed.
- [x] **Integration Tests has never run.** It needs `build-llamacpp` and
  `powershell-test`, both long red, so it has been skipped on every run and the
  gate treated that as a pass. Expect it to execute for the first time once
  those are green, and to carry its own backlog — the same way this whole
  section appeared the moment the build job became reachable. — done: now runs
  and passes in ~36–47 s on `ci.yml` after `Build (llamacpp CPU)` and
  `PowerShell Tests` (verified 2026-12-19 on PR #624 run `49895846904` and
  PR #626 run `49895837792`).
- [x] `powershell-test` takes **~21–25 minutes** on `windows-latest` (down from
  the historical 36-minute reading; PR #624 run `49895846904` took 24m 59s,
  PR #626 run `49895837792` took 21m 48s; main run `51516866789` took 20m 53s) and still gates `integration-tests`;
  every other `ci.yml` job finishes in under six minutes. It remains the
  pipeline's long pole and is worth profiling or splitting. — done 2026-12-24:
  split into four parallel parts; the longest took 8m 42s (run 51682911331).
- [x] **Linux self-hosted `sccache` Rust hit rate is 0.00%** (measured
  2026-12-19 on `minisforum-ms01`, PR #626 run `49895837806`: 0 hits / 699 Rust
  misses, vs 50.00% Assembler and 42.07% C/C++; 382 MiB / 5 GiB cache used,
  205 non-cacheable calls). Diagnose why Rust compiles still miss after the
  fixed `pcai-rust` root change in `.github/actions/setup-job-rust/action.yml`. —
  done: 698 Rust hits and 2 misses, 99.71% (main run 51516866862, verified
  2026-12-24).
- [ ] **`minisforum-ms01` runner CPU oversubscription and disk pressure**
  (fleet-infra lane): `ms01-pc-ai-1`, `ms01-pc-ai-surge-1`, and
  `ms01-pc-ai-surge-2` are all pinned to cores `16-19` with host load average
  20–35 (2026-12-19), driving `pester-lint` to 22m 32s (13m 13s Pester +
  8m 42s PSScriptAnalyzer; module install was 25 s) and triggering 20 s test
  timeouts in `test_benchmark_admission.py` and `pcai-ollama-rs`.
  `/srv/workspaces` is also at 84–85% capacity; `/home/damartel/codedev/PC_AI`
  is an unreferenced non-git Oct 16–30 copy eligible for removal. *(2026-12-24:
  load average 37–71 while other repositories built, but `pester-lint` took 5m 56s;
  the workspace is at 81%. The leftover copy is 396 KB, so removing it frees
  nothing.)*
- [ ] **Autopilot review snapshot race**: on PR #616 (`e26c4b95`),
  `claude-autopilot-review` posted `REQUEST CHANGES` citing missing `rust-linux`
  results before `rust-linux` finished (all 24 checks subsequently passed).
  Update the merge autopilot to wait for `ci-gate` to reach a terminal state
  before issuing a missing-CI `REQUEST CHANGES`.
- [x] **`Deploy/rust-functiongemma-train/Cargo.toml` lint-inheritance warning**:
  `cargo clippy` warns `missing [lints] to inherit [workspace.lints]` because
  `Deploy/Cargo.toml` defines no `[workspace.lints]` table. Either add a shared
  table in `Deploy/Cargo.toml` or declare intent explicitly. — done in `c5958bdd` (#671)
- [x] **Offline fleet checkout audit (`dtm-super-nuc`)**: host timed out on
  Tailscale (`100.64.0.7`), LAN, and mDNS on 2026-12-19. Audit and fast-forward
  its `PC-AI` checkout once powered on. — done: `C:\codedev\PC_AI` is on `main` at
  4de9b23a, clean, with one worktree and no stash (verified 2026-12-24).
- [x] The gate counting `skipped` as success is what let a broken job hide for
  months. Worth deciding whether a job that is skipped *because a dependency
  failed* should be distinguishable from one skipped by an explicit condition. — done: ba4e596c made the ci.yml gate accept `success` only (`.github/workflows/ci.yml:643-651`); the linux-ci.yml aggregate also fails on skipped needs (verified 2026-12-14)

### 1b. Rust Lint Policy Backlog (opened 2026-09-07)

`[workspace.lints]` in `Native\pcai_core\Cargo.toml` had never been applied.
All seven crates declared `lints.workspace = true` *inside* their `[package]`
table; Cargo requires a top-level `[lints]` table, so it silently reported
`unused manifest key: package.lints` and dropped the entire policy. The
`clippy -D warnings` gate in `portable-ci.yml` was therefore only ever
enforcing clippy's built-in defaults.

> **Update 2026-09-08:** `portable-ci.yml` has since been deleted — this repo is
> Windows-only by design and that job ran the PowerShell suite on Linux, a
> non-goal it had never passed. The workspace-wide `clippy -- -D warnings` gate
> that enforces `[workspace.lints]` now lives in `rust-guidelines.yml`, on
> `windows-latest`, against the same virtual-workspace root. The policy below is
> unaffected; only the workflow hosting the gate changed.

The key is now in the right place and the gate is green, verified with a
positive control: an unused-lifetime canary fails the gate, and was reverted.
Because the policy had never run, roughly 960 accumulated warnings surfaced at
once. Rather than redden the gate or silently drop the policy, the lints are
split into an enforced set and a deferred backlog. Every count below is from a
single real clippy run, not an estimate.

Note that the enforced clippy *groups* (correctness, suspicious, style,
complexity, perf) overlap clippy's own defaults, so the practical enforcement
gained is the non-default rust lints plus `empty_drop`. The larger win is that
the policy now means what it says and the backlog is visible instead of silent.

- [ ] `clippy::pedantic` -- ~800 sites. Dominated by missing doc backticks
  (152), `must_use` candidates (105), and cast-precision warnings (~105).
  Re-enable in tranches, not all at once.
- [x] `undocumented_unsafe_blocks` -- flipped to `"warn"` in
  `Native/pcai_core/Cargo.toml`; resolved all 67 default-workspace `--tests`
  sites (plus 64 `pcai-inference --features ffi,server --tests` sites and
  additional Unix/feature-gated sites) with concrete `// SAFETY:` comments,
  verified at 0 warnings under `cargo clippy --workspace --tests -- -D warnings`.
- [ ] `missing_debug_implementations` -- 82 public types (re-measured 2026-12-19, default workspace `--all-targets`; previously 32).
- [x] `unsafe_op_in_unsafe_fn` -- flipped to `"warn"` in
  `Native/pcai_core/Cargo.toml`; resolved all 34 default-workspace `--tests`
  sites (plus 1 `pcai-inference --features ffi,server` site) by wrapping
  minimal unsafe operations in explicit documented `unsafe { ... }` blocks,
  verified at 0 warnings under `cargo clippy --workspace --tests -- -D warnings`.
- [ ] `clippy::cargo` -- 25 sites, all missing publish metadata
  (description/readme/keywords/categories). Low value while these crates stay
  unpublished; either add the metadata or close as won't-fix.
- [x] `clone_on_ref_ptr` -- flipped to `"warn"` in
  `Native/pcai_core/Cargo.toml`; replaced all 49 `Arc::clone` sites across
  10 files (`pcai_core_lib`, `pcai_http_guard`, `pcai_inference` including
  `mistralrs-backend`, `pcai_media_server`, `pcai_media`, `pcai_tb_cli`),
  verified at 0 warnings under `cargo clippy --workspace --all-targets --no-deps --locked -- -D warnings -A clippy::type_complexity`
  (plus `pcai-inference --no-default-features --features server,ffi` and
  `pcai_core_lib --features nvml`).
- [x] `redundant_imports` -- flipped to `"warn"` in
  `Native/pcai_core/Cargo.toml`; removed 19 default-workspace and 6
  `server,ffi` redundant `use` imports (2026-12-19), verified at 0 warnings
  under `cargo clippy --workspace --all-targets --no-deps --locked -- -D warnings -A clippy::type_complexity`
  (both default and `--no-default-features --features server,ffi`).
- [x] `map_err_ignore` -- flipped to `"warn"` in `Native/pcai_core/Cargo.toml`;
  resolved all 36 unique sites across 16 files (`pcai_core_lib`,
  `pcai_http_guard`, `shared_mcp_header`, `pcai_media`, `pcai_media_server`,
  `shared_mcp_bridge`, `pcai_tb_cli`) by preserving error details in
  formatted errors or using `.ok().ok_or(...)`/`.ok().ok_or_else(...)` for
  status/enum conversions without payloads. Verified at 0 warnings under
  default, `pcai_core_lib --features nvml`, and `pcai-inference
  --no-default-features --features server,ffi` Clippy `-D warnings`.
- [x] `allow_attributes_without_reason` -- flipped to `"warn"` in
  `Native/pcai_core/Cargo.toml`; added explicit `reason = "..."` to all 40
  active `#[allow]`/`#![expect]` sites across 12 files (plus removed obsolete
  `#[allow(unused_mut)]` in `pcai_tb_cli/src/switch.rs`), verified at 0
  warnings under `cargo clippy -- -D warnings -A clippy::type_complexity`
  across default workspace, `pcai-inference --features server,ffi`,
  `pcai-inference --features mistralrs-backend`, and `pcai_core_lib --features nvml`.
- [x] `trivial_numeric_casts` (2 default `INVALID_HANDLE_VALUE` sites + 2 `server,ffi` cross-platform `c_char` sites replaced with `[u8; 3]` + `.cast::<c_char>()`) and `unused_result_ok` (1 `std::fs::remove_file` test cleanup changed to `let _ =`) -- flipped to `"warn"` in `Native/pcai_core/Cargo.toml` (2026-12-19), verified at 0 warnings under default and `server,ffi` Clippy `-D warnings`.

Two related defects were fixed in the same pass: repo `clippy.toml` declared
`msrv = "1.75.0"` while the workspace declares `rust-version = "1.95"`, and
clippy was silently using the lower one; and `clippy::string_to_string` was
still listed although upstream removed it in favour of `implicit_clone`.

### 2. Native-First Architecture

- [ ] Replace remaining PowerShell-only diagnostics with Rust/C# native backends
  where measurements justify the migration, starting with logs, inventory, and
  health checks.
- [ ] Define a versioned C ABI contract for all Rust DLL exports, including
  error codes, result structs, memory ownership, and free functions.
- [ ] Standardize native output schemas in a shared schema folder with explicit
  version pins.
- [ ] Centralize error translation across Rust, C#, and PowerShell so native
  failures become predictable PowerShell error records.
- [ ] Provide cancellation and timeout propagation across PowerShell, C#, Rust,
  HTTP servers, and long-running native operations.
- [ ] Add structured native logging and metrics, preferably ETW or append-only
  JSON lines with stable event names.

### 3. Acceleration And Startup Cost

- [x] Resolve the acceleration probe's repository from the module checkout,
  retaining a PC_AI marker check before selecting native binaries. Regression
  tests reproduce three failures before repair and pass afterward; measured
  results and remaining workstation pressure are recorded in
  `Reports/tooling-maintenance-20261003.md`.
- [ ] Update status/reporting and agent-facing tooling to use
  `Get-PcaiAccelerationProbe`, `Get-PcaiDirectCoreProbe`, or
  `Get-PcaiDirectTokenEstimate` when they only need scalar/status data. — duplicate of optimization.TODO.md:252
- [ ] Split `PC-AI.Acceleration` into a thin loader plus nested command groups
  so import cost is not paid for every command surface. — duplicate of optimization.TODO.md:272
- [ ] Benchmark import costs by file and command group, then add import-phase
  timing hooks for regression debugging. — duplicate of optimization.TODO.md:273 and 275
- [ ] Extend compact/binary native result transport to full-context and
  telemetry entrypoints. — duplicate of optimization.TODO.md:307
- [ ] Add true batched native file-search and directory-manifest APIs for
  multi-pattern/project-discovery workloads. — duplicate of optimization.TODO.md:318 and 319
- [ ] Benchmark native search against `fd`, `rg`, and PowerShell by workload
  shape before changing preferred backend heuristics. — duplicate of optimization.TODO.md:330

### 4. LLM, Evaluation, And Large Context

- [ ] Explore large-context offload for `pcai_inference` and FunctionGemma:
  KV-cache offload, chunked softmax attention, CUDA memory pool behavior, and
  GPUDirect Storage where hardware and drivers support it. — duplicate of llm.TODO.md:39 (also 41, 43 and 45)
- [x] Match FunctionGemma runtime chat-template behavior to training/evaluation
  assumptions. — done in `7b71b700` (#583); duplicate of llm.TODO.md:30
- [ ] Port Python dataset/schema unit coverage into the Rust FunctionGemma
  training/runtime surface. — duplicate of llm.TODO.md:32
- [ ] Preserve evaluation baselines when prompts, routing, model defaults, or
  inference providers change. — duplicate of llm.TODO.md:52

### 5. Memory And RAG Integrations

- [x] **DECISION NEEDED — conflicts with fleet policy.** Integrate `rag-redis`
  from `W:\dropbox-local\rag-redis` with Redis endpoints `6379`/`6380` for tool
  memory and retrieval. The workstation-level instructions state `rag-redis` is
  retired and must not be reintroduced; either drop these two items or record
  why PC_AI is an exception. — obsolete 2026-12-14: rag-redis is retired fleet-wide; dropped, as the item allows
- [x] Convert RAG Redis startup tooling to loud, delayed, recoverable automation
  before considering any logon/startup re-enablement. (Same decision as above.) — obsolete 2026-12-14: rag-redis is retired fleet-wide; same as boot.TODO.md:1121
- [ ] Evaluate SIMD distance kernels such as `simsimd` for local vector
  similarity.
- [ ] Add optional Postgres/MS SQL backed memory storage for long-term tool
  history.

### 6. UI, TUI, And Media

- [ ] Provide progress and streaming updates for long native operations.
- [ ] Expand fixtures for `AI-Media`, `pcai_media_model`, `pcai_media`,
  `PcaiNative.MediaModule`, and `Modules/PcaiMedia.psm1`. — duplicate of optimization.TODO.md:338
- [ ] Add reproducible benchmarks for media decode, tensor transforms,
  attention, preprocessing, and async request lifecycle paths. — duplicate of optimization.TODO.md:340
- [ ] Consolidate useful prototype-only `AI-Media/` behavior into the canonical
  native `pcai_media*` crates. — duplicate of optimization.TODO.md:347

## Validation Anchors

- Boot/session tooling:
  `Invoke-Pester -Path .\Tests\Boot\PersistentVHDX.Tests.ps1,.\Tests\Boot\BootValidationTools.Tests.ps1`
- Native/Rust:
  `Import-Module CargoTools -Force; Test-BuildEnvironment -Detailed`
  followed by `Invoke-CargoWrapper check --llm-output`
- C# bridge:
  `dotnet build .\Native\PcaiNative\PcaiNative.csproj --no-restore`
- Tooling benchmarks:
  `pwsh .\Tests\Benchmarks\Invoke-PcaiToolingBenchmarks.ps1 -Suite quick`
- LLM evaluation:
  `pwsh .\Tests\Evaluation\Invoke-InferenceEvaluation.ps1 -Backend llamacpp-bin -Dataset diagnostic`
