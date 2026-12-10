# Windows Hello and passkey diagnostics

How to tell why a Windows Hello passkey (WebAuthn) sign-in fails when Hello
itself still unlocks Windows, and which PC-AI tools collect the evidence. This
was written after the dtm-carbon-two investigation (ThinkPad X1 Carbon Gen 11,
Windows Insider build 26300). Its findings are recorded below.

## Tools

| Tool | What it answers |
|---|---|
| [`Tools/Test-HardwareHealth.ps1`](../Tools/Test-HardwareHealth.ps1) | Sensors, enrolment, PIN/container keys, passkeys by relying party, Enhanced Sign-in Security (ESS) state, VSM enrolment gap, recent decoded WebAuthn NGC failures. Read-only. |
| [`Tools/Invoke-PasskeyProbe.ps1`](../Tools/Invoke-PasskeyProbe.ps1) | Raises a real Windows Hello passkey prompt for an RP id (default `google.com`) and reports every NGC attempt inside it. Signs a random local challenge and sends nothing to the relying party. `-DryRun` shows the request only. |
| [`Tools/Find-WindowsErrorText.ps1`](../Tools/Find-WindowsErrorText.ps1) | Resolves an HRESULT through DLL message tables when `certutil -error` and the event log cannot (`0x80098044` is defined only in `winbio.dll`). |
| [`Tools/Get-SecureDeviceState.ps1`](../Tools/Get-SecureDeviceState.ps1) | Firmware-level ESS evidence: the ACPI SDEV table, `CM_DEVCAP_SECUREDEVICE` on the IR camera, the fingerprint reader and their USB controllers, configured versus live lower filters, and (Lenovo only) the BIOS biometric-security settings. Read-only. |

The hardware health probe reads the current user's enrollment and both ESS masks from one WinBio registry result. A readable zero confirms no biometric enrollment. A denied read or an unavailable enrollment mask leaves enrollment unknown. Incomplete ESS masks leave VSM coverage unknown for an enrolled user.
| [`Tools/Test-TimeSync.ps1`](../Tools/Test-TimeSync.ps1) | Rules clock error in or out: w32tm sync state plus measured offset against the configured peer. Read-only. |
| [`Tools/HelloDiagnostics.psm1`](../Tools/HelloDiagnostics.psm1) | The parsers all five use, pinned by [`Tests/Unit/HelloDiagnostics.Tests.ps1`](../Tests/Unit/HelloDiagnostics.Tests.ps1). |

## Procedure

1. Run `Tools/Test-HardwareHealth.ps1`. A WARN on **Biometric ESS coverage**,
   **ESS face readiness**, or **Passkey (NGC) assertion errors** with
   `WINBIO_E_INVALID_TICKET`, is the failure mode described below. Run
   `Tools/Get-SecureDeviceState.ps1` for the per-device detail.
2. Reproduce once per factor, one factor at a time, from the interactive
   user's desktop (not over SSH):
   `Tools/Invoke-PasskeyProbe.ps1 -Label face`,
   then `-Label fingerprint` with the camera covered, then `-Label pin`.
   Ask the user what the prompt showed. The tool cannot see which factor the
   user presented. It does see that a biometric was used (WinBio
   `LastBioUseTime` moved) and how many NGC attempts failed.
3. Run `Tools/Test-TimeSync.ps1` to exclude clock error.

Do not delete the NGC container ("I forgot my PIN", or removing the `Ngc`
folder) to fix a passkey failure until the evidence points at the container.
Deleting it destroys every passkey stored in Windows Hello, the Microsoft-account
Hello key and any workplace-join key.

## Root cause: non-ESS face unit on an ESS device

Symptom: face recognition unlocks Windows. In a passkey prompt the face is
recognised, then the prompt errors, and only the PIN completes it. Fingerprint
works on the first attempt.

Evidence (all from the affected machine):

| Source | Observation |
|---|---|
| WebAuthN/Operational 1025 | `WebAuthN Ngc GetAssertion completed ... Error: 0x80098044. Unknown HResult` after each face attempt. 1024 (success) follows only the PIN or fingerprint attempt. |
| `winbio.dll` message table | `0x80098044` = "The specified ticket is either incorrect or has expired" (`WINBIO_E_INVALID_TICKET`). The biometric match succeeded; the NGC key rejected the ticket. |
| Biometrics/Operational 1116 | `VBS Windows Hello: true`, `ESS fpr sensor: true`, `ESS face sensor: false`, `Blocked non ESS camera: false`. |
| Biometrics/Operational 1108 | Face unit created in "Basic" mode in a Local System process; fingerprint unit in "Advanced" mode in a Virtual Secure Mode process. |
| WinBio `AccountInfo\<SID>` | `NonVsmFactors=10` (face+fingerprint), `VirtualSecureModeFactors=8` (fingerprint only). Face is enrolled outside VSM only. |
| HelloForBusiness 5702 | Container writes `Secure Bio Protector = true`. Container state Okay; TPM ready. The key store is healthy. |
| Probe runs | Face: 2 failures with `0x80098044` then a PIN success. Fingerprint with the camera covered: 1 attempt, success. |

Conclusion: the device runs VBS-backed (ESS) Windows Hello, and the fingerprint
reader participates in it. The IR face unit does not (`ESS face sensor: false`),
yet it is still enumerated and enrolled in non-VSM mode. Logon accepts its
result; a passkey assertion against the VBS-protected key does not. Microsoft's
[ESS documentation](https://learn.microsoft.com/windows-hardware/design/device-experiences/windows-hello-enhanced-sign-in-security)
says non-ESS sensors are not enumerated when ESS is enabled; this mixed state
contradicts that.

### Firmware layer: the BIOS biometric-security option

The camera's non-ESS status traces back to firmware. ESS needs the firmware to
declare the camera path secure through the ACPI Secure Devices (SDEV) table.
Windows then sets `CM_DEVCAP_SECUREDEVICE` (0x400) on those devices and binds
the secure-camera companion filter.

| Check | Affected laptop | Laptops where face passkeys work |
|---|---|---|
| Lenovo BIOS `EnhancedWindowsBiometricSecurity` | `Disable` | `Enable` |
| ACPI SDEV table | not published | PCIe endpoint (the xHCI) plus the camera's ACPI node (`\_SB.PC00.XHCI.RHUB.HSxx.ICAM`) |
| `CM_DEVCAP_SECUREDEVICE` on IR camera / its xHCI | false / false (camera caps `0xA4`) | true / true |
| `WdmCompanionFilter` | in `LowerFilters` only, absent from `DEVPKEY_Device_Stack` | bound in the live stack |

The most likely root cause, not yet proven by applying the fix, is the BIOS
option `EnhancedWindowsBiometricSecurity=Disable`. Test-HardwareHealth
reports it as **ESS face readiness** and names the option when it reads
`Disable`. A person enables it in F1 setup (Security); that needs the
supervisor password when one is set. Afterwards remove and re-enrol face so
the new template is created inside VSM. Caveat: this camera module has not
yet been observed running in ESS mode, so a module or driver limit remains
possible. The tools here only read the setting and never change it.

One theory was that the face failure came from the passkey dialog losing focus
to the calling application. A test ruled it out: face still failed with the
dialog focused first.

Things that look like evidence but are not:

* `WbioSrvc` Stopped. It is trigger-started and idle-stops (see the
  Test-HardwareHealth header).
* The face database file's write time. It changes on every Hello unlock,
  including a fingerprint-only one with the camera covered.
* The Biometrics/Analytic and HelloForBusiness/Debug channels. They recorded
  nothing for this path. An ETW trace (WPR, or Microsoft's auth trace scripts) is
  the next level down.
* `RPC_S_CALL_IN_PROGRESS` (`0x800706FF`) on a second site. That is a collision
  with a still-open earlier WebAuthn transaction, not a separate fault.

Remedies, least invasive first: use fingerprint or PIN for passkeys; enable the
BIOS biometric-security option above and re-enrol face; remove the
face enrolment if the failed face attempt is unwanted in every prompt; look
for an ESS-capable camera driver or firmware from the OEM; report the mixed state
through Feedback Hub on Insider builds. Turning ESS off makes face usable but
lowers protection, and Microsoft warns that it affects existing ESS
credentials, passkeys included.

## Key-name formats

`certutil -user -key -csp "Microsoft Passport Key Storage Provider"` indents every
line. Key names after the SID and container GUID:

| Form | Meaning |
|---|---|
| `.../uvkey-<hex>` | Local-account Hello key |
| `.../login.live.com//<cid>` | Microsoft-account Hello key. Proves a PIN on MSA users, who have no uvkey. |
| `.../login.windows.net/<tenant>/<upn>` | Entra or workplace-joined account key |
| `.../FIDO_AUTHENTICATOR//<rpIdHash>_<userHandle>` | Passkey. `rpIdHash` is SHA-256 of the RP id, equal to the `RpIdHash` in WebAuthN event 1104; the user handle is hex. |
