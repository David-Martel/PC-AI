# Machine Reliability TODO — DTM-P1GEN7 (ThinkPad P1 Gen 7)

## Current keyboard status — October 4, 2026: unresolved

The user reports that both native Shift keys and native Down/Left/Right fail,
while a USB keyboard and the touchpad work. During an overlapping capture,
internal Up reached Raw Input and USB Shift/Left reached it; missing native
events do not establish physical attempt counts or a hardware root cause.
Interhaptics service recovery did not resolve the reported failure. Keyboard
Manager was paused and restored without changing settings; the user replied
that the same native keys still failed during the pause. Exact physical attempt
times/counts are unrecorded, so this does not conclusively exclude utilities.

The selected 36 PnP devices report no problem codes. Current BIOS is 1.22;
Serial IO and TrackPoint versions match cached offers, and both NVIDIA GPUs
currently have healthy, matching drivers. Old driver-failure notes below do
not establish current applicability. Sensel firmware version representations
require vendor interpretation before reinstalling or downgrading firmware.

- [x] Collect bounded, healthy navigation/modifier-only input evidence and a
      sanitized failure-window snapshot. This validates observation, not repair.
- [x] Restore HapticService and Keyboard Manager after isolation/recovery work;
      preserve PowerToys settings and remove temporary rollback tasks.
- [ ] Obtain a labeled native-key/USB comparison with application outcome and
      correlate it to the exact isolation interval before excluding utilities.
- [ ] Run Lenovo UEFI keyboard tests during or near the failure; service-check
      key travel, cables/latches or substitute a known-good keyboard as indicated.

See [the current maintenance evidence](Reports/input-runner-maintenance-20261004.md).

## Earlier keyboard investigation — September 12, 2026

The user confirms that other keys or the whole internal keyboard also fail, while
an external USB keyboard worked normally during a recent failure. This broadens
the current symptom beyond the historical bare-Shift issue and prioritizes the
internal device/path investigation without establishing hardware causation. Earlier
claims that software was "proven clean", hardware was defective, or a short hold
test ruled hardware out were stronger than the evidence. The June ordering tool's
12%/13% figures inferred intent from nearby events; they are not measured failure rates.
Use [the renewed investigation](Reports/keyboard-investigation-20260912/README.md).

Latest: Shift recovered locally and in RDP, then Lenovo Right failed in both while
USB Right worked; user now reports native Left/Down/Right all fail. See the
[software follow-up](Reports/keyboard-investigation-20260912/software-interference.md)
and [exact-model hardware review](Reports/keyboard-investigation-20260912/hardware-review.md).
Down subsequently recovered after a hard press; inspect the physical assembly and
connections before repeating broad software changes. Travel is frequent; cause unknown.

- [x] Re-read historical captures/tooling and current hardware/software state.
- [x] Preserve [live failure-window evidence](Reports/keyboard-investigation-20260912/live-incident.md):
  confirmed internal non-Shift input reached Raw Input while both Lenovo Shift keys
  reportedly failed; USB Shift was observed in the overlapping session. Cause unresolved.
- [x] Replace misleading Shift-count/failure heuristics and add a sanitized snapshot
  collector with explicit unknown states. 122 targeted tests passed; this validates
  diagnostics, not a keyboard cure.
- [ ] Capture a labeled failed trial with device-attributed Raw Input and actual app
  result; start with ordinary keys across the keyboard, then left/right Shift and
  chords. Instrument the reported internal-fails/USB-works contrast; record whether
  failure is selective or whole-keyboard, sleep/dock/load state and pointer/UI response.
  Prepare collection before the episode; modifiers-only capture is insufficient.
- [x] Add raw-read error counts, device-name resolution health/retry, monotonic
  timestamps, foreground PID and navigation-only capture; reconcile final JSON
  with live JSONL and clean up both collectors on exceptions. Nine new tests pass.
- [ ] Add labeled trial markers and a focused application outcome harness.
- [ ] Run controlled A/B/A trials: Keyboard Manager off/on, then other input utilities
  separately; compare a plain app and the affected app under the same conditions.
- [ ] Correlate a failure with bounded WPR/ETW scheduling, DPC/ISR and input evidence.
- [x] Audit reachable profiles and input-capable binaries; restore individual Lenovo
  accessory, UltraslimOSD and Logitech isolation trials. No reported improvement;
  timing/control limitations prevent conclusive exclusion.
- [x] Repair deployed profile opt-out, invocation classification, retry/reload,
  bootstrap and owned exit-history cleanup. 32 isolated regressions pass, including
  actual child exit. [Patch and evidence](Reports/keyboard-investigation-20260912/profile-fixes/README.md).
  Existing user shells were not reloaded; no keyboard causation established.
- [ ] Reconcile canonical profile source/deployment coverage: current sync preserves
  the Documents/OneDrive loaders but does not deploy the `.config` profile body.
- [x] Review exact-model service diagrams: keyboard connectors4/5, two cables,
  substantial keyboard replacement access. No verified electrical matrix map.
- [ ] Inspect actual key travel/obstruction and service-check keyboard cables/latches;
  consider known-good keyboard assembly substitution if the failure persists.
- [ ] Review model-specific Lenovo and Windows Update applicability; do not downgrade
  the currently observed BIOS 1.22 to the older 1.20/1.21 cited by historical pages.
- [ ] Run Lenovo UEFI keyboard tests during/near the symptom; retain intermittent
  hardware/EC and Windows driver paths until matched evidence separates them. — duplicate of machine-reliability.TODO.md:26

The dated notes below are historical observations, not a current root-cause verdict.

Consolidated issues + resolutions from the 2026-05-30 input-stack investigation
(Shift / trackpad / fingerprint / eGPU / Terminal / Process Lasso). Companion to
[boot.TODO.md](boot.TODO.md). Toolkit: `Tools/InputDiagnostics/`.

Machine: Win 11 Pro 26200, 64 GB RAM, BIOS N48ET33W 1.20. GPUs: Intel Arc Pro (iGPU),
NVIDIA RTX 2000 Ada (internal), **NVIDIA RTX 5060 Ti = eGPU in Razer Core X V2 (USB4, direct)**.

## RESOLVED / APPLIED (2026-05-30)
- [x] **USB selective suspend OFF** (AC+DC) — validated `0x0`. Fixes fingerprint wake glitch.
- [x] **Crash dump → Automatic (0x7)** + AutoReboot — next hard freeze is now captured.
- [x] **Per-device power** `EnhancedPowerManagementEnabled=0` on Synaptics fingerprint + 4 USB Root Hubs.
- [x] **Boot-churn services disabled**: `PC_AI-HVSockProxy` (NSSM, missing path), `vtss` (VTune).
- [x] **Razer software** uninstalled by user + `RazerAppEngine` autostart removed. NOT needed for Core X V2 eGPU.
- [x] **Process Lasso optimization**: removed `windowsterminal.exe`+`pwsh.exe` from EcoQoS;
      set ALL `DefaultGPUAdapterPreferences` → auto(0) (eGPU forcing on Terminal removed). Validated on disk.
- [x] Accessibility activation hotkeys disabled (FilterKeys/StickyKeys) — was never the cause but cleaned.
  - Backups: `Tools/InputDiagnostics/backups/`. Logs: `Logs/elevated/`. Revert via each script's `-Revert`.

## Historical hypotheses and applied changes (May 30; keyboard not validated)
- **Shift "doesn't register" (bare Shift fails, Ctrl+Shift works, both keys, intermittent):**
  the prior EC/firmware attribution remains a hypothesis. Empty remap settings and
  healthy device enumeration do not prove the software path clean. The independent
  keyboard/touchpad buses do not establish either a shared or separate root cause.
- **Touchpad glitch (TrackPoint immune):** **Sensel `SNSL002D`** HID-over-I2C specific (NOT Synaptics —
  Synaptics is the fingerprint `VID_06CB`; ELAN is the TrackPoint). PL is NOT throttling it
  (touchpad services are Above-Normal/IO-3/ProBalance-excluded). I2C/EC under load.
- **eGPU+Terminal+Process Lasso competition (user-confirmed pattern):** PL pinned Terminal/pwsh to
  EcoQoS AND forced Terminal to render on the eGPU → render vs compute contention over Thunderbolt.
  FIXED in PL config.
- **Acute 5/29 hard-freeze cascade:** eGPU Thunderbolt/USB4 link — recurring `WHEA-Logger 17`
  corrected PCIe errors (5/29 + 5/30) + nvlddmkm + 6× Kernel-Power 41 (one evening only).

## PENDING — USER ACTIONS (hands-on / hardware / can't be scripted here)
- [x] **Sign out / sign back in (or reboot)** — applies HID/USB power changes AND reloads Process
      Lasso with the new config. (Single most important next step.) — done: the machine has rebooted since; the 2026-06-06 post-reboot verifier reports `PostRebootFailureCount = 0` (boot.TODO.md:282-286) and BIOS is now 1.22 (line 14) (verified 2026-12-14)
- [ ] **Shift localization**: capture the failing state before resetting it, compare
      internal/USB devices in labeled trials, then use model-specific Lenovo diagnostics.
      Any EC reset follows the exact machine manual after evidence capture. — duplicate of machine-reliability.TODO.md:56
- [ ] **Lenovo Vantage**: review current applicable BIOS/EC, Sensel touchpad and GPU
      updates. Installed BIOS is now 1.22. An available update is not a proven fix. — duplicate of machine-reliability.TODO.md:81
- [ ] **eGPU link**: keep Core X V2 on a dedicated TB4/USB4 port with a certified cable; monitor WHEA.
- [x] **Behavioral validation**: after sign-in, run a heavy eGPU+Terminal workload and confirm the
      Shift/touchpad/Terminal-lag issues no longer occur (the PL fix should remove the contention trigger). — obsolete 2026-12-14: overtaken by the 2026-10-04 status (lines 3-12): native key failures persist independent of the Process Lasso fix; live work is lines 24 and 56
- [ ] **Decision**: `StartWithPowerPlan=Balanced` in prolasso.ini reverts the 2026-05-02 High-Performance
      intent every boot. Keep Balanced (battery) or switch to High Performance for eGPU sessions? — duplicate of boot.TODO.md:532
- [x] Windows Hello **face** separately broken: Integrated IR camera in `Error` + Camera Frame Server
      crashed ×3 → reinstall/repair camera + RealSense drivers. — obsolete 2026-12-14: Face is enrolled and Windows Hello works (boot.TODO.md:1494-1500)
- [ ] Optional: `Optimize-StartupLoad.ps1 -Apply` to trim the 63-entry login storm (HKCU, reversible). — duplicate of boot.TODO.md:545
- [ ] Leftover stopped Razer *service* shells (Chroma SDK/Elevation/Game Manager) — harmless; remove
      with the Razer uninstaller cleanup if desired.

## 2026-06-06 RE-INVESTIGATION (read-only; evidence in `Reports/input-stack-investigation-20260606/`)
Re-ran the input-stack diagnosis from scratch (systematic-debugging). New/updated findings:
- **Device topology corrected:** Shift = `ACPI\LEN0071` PS/2 (i8042, parent PCI `7E02`); Touchpad =
  Sensel `SNSL002D` HID-over-I2C (`hidi2c`, parent Intel I2C `7E78`). **Different buses;
  cause linkage remains unresolved.** Full historical analysis is in `…/FINDINGS.md`.
- **NEW actionable touchpad fix (T1):** "Allow the computer to turn off this device" (`MSPower_DeviceEnable`)
  is **still ON** for BOTH the Sensel touchpad AND its parent I2C controller `7E78` (confirmed live today).
  With Modern Standby (Kernel-Power 506/507 observed), this is the classic I2C-HID resume-lockup mechanism.
  The 2026-05-30 per-device-power fix covered the fingerprint + USB hubs but **not** the touchpad/I2C stack.
  → Disable power-down on `SNSL002D` + `7E78`, then measure (reversible, Device Manager Power Mgmt tab).
- **H1 Filter/Sticky Keys re-confirmed REFUTED** (currently OFF + hotkey disarmed, Flags=2).
- **Shift still has NO OS-layer evidence** (i8042 logs clean 14d) → run `Test-KeyInput.ps1` during a failure
  to decide software (app focus / DWM instability) vs EC/firmware. dwm.exe crashed 62× on 05-26 (dwmcore.dll)
  — cross-links to the open **NVIDIA RTX 2000 Ada Code 31** failure (`Reports/workstation-audit-20260606-124859`).
- **NEW eval harness:** `Watch-InputGlitch.ps1` — Gate-C glitch-time capture + glitches/day before/after a fix
  (the measurement prior fixes lacked). Run a baseline week, apply T1, compare.

### Cross-report open items (from Reports triage, regardless of session)
- [x] **NVIDIA RTX 2000 Ada — Code 31** (CM_PROB_FAILED_ADD), persists after rescan — restore point + Vantage rollback. — done: both GPUs on one driver, status OK, problem 0; the fault was a driver version split (boot.TODO.md:1486-1492) (verified 2026-12-14)
- [ ] **OneDrive WNS push channel** never registers (290+ pending changes) — needs GUI unlink/relink (`onedrive-triage-20260509`). — duplicate of boot.TODO.md:867
- [ ] **OneDrive ~15 h cumulative CPU** (pathological background churn) — investigate/limit.
- [ ] **iCloud** sync root orphaned (`C:\Users\david\iCloudDrive`) — reinstall or archive.
- [ ] Gate C touchpad glitch-time capture before any System Restore (touchpad-glitch Step 1 stays unapproved). — duplicate of boot.TODO.md:1378

## TOOLKIT (`Tools/InputDiagnostics/`, Pester 41/41)
| Script | Purpose | Elevation |
|--------|---------|-----------|
| `Invoke-InputStackDiagnostics.ps1` | read-only full diagnostic snapshot | no |
| `Reset-AccessibilityKeysLive.ps1` | live FilterKeys/StickyKeys off + remap check | no |
| `Test-KeyInput.ps1` | merged WH_KEYBOARD_LL observations; no hardware verdict | no |
| `Watch-InputGlitch.ps1` | Gate-C glitch capture + glitches/day before/after a fix (read-only) | no |
| `Optimize-StartupLoad.ps1` | login-storm report/trim (HKCU) | no |
| `Repair-InputStackQuickWins.ps1` | accessibility + USB suspend + crash dump | partial |
| `Repair-WorkstationInputReliability.ps1` | USB suspend + crash dump + per-device power + svc disable | yes |
| `Repair-ProcessLassoTerminalGpu.ps1` | PL EcoQoS + GPU-pref optimization | yes |
| `Launch-Elevated.ps1` / `Invoke-RepairElevatedLogged.ps1` / `Launch-RepairAndRead.ps1` | UAC launchers w/ logging | n/a |
