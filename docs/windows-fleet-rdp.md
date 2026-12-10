# Windows fleet Remote Desktop

Fleet Windows hosts sign the owner in with a local `david` account that is linked to a
passwordless Microsoft account (MSA). A normal Remote Desktop connection to that account
passes NLA and then fails at the remote logon screen with Winlogon result 1326. Restricted
Admin mode avoids the failure where the host still holds a cached MSA verifier. The local
`fleet-rdp` accounts that already exist on dtm-work and dtm-super-nuc are a second path. The [MachineCredentials module](../Tools/SystemScripts/Machine/MachineCredentials.psm1)
stores the credential for each path under its own `TERMSRV/<address>` target. It also
writes the `.rdp` files, launches mstsc, checks host readiness and classifies failed logons
over SSH.

```powershell
# install: copy the RDP files into ~/.machine (see "Deploy" below)
# build: none; PowerShell loads the source and compiles the CredWriteW interop on first use
# test (part of the Tests/Unit set run by the "PowerShell Tests" job in ci.yml)
Invoke-Pester -Path Tests/Unit/MachineRdpTooling.Tests.ps1
# run
Start-FleetDesktop dtm-work-msa
```

## Files

| File | Purpose |
|---|---|
| [MachineCredentials.psm1](../Tools/SystemScripts/Machine/MachineCredentials.psm1) | Bitwarden credential helpers and the RDP functions below |
| [MachineCredentials.Profile.ps1](../Tools/SystemScripts/Machine/MachineCredentials.Profile.ps1) | Profile wrappers (`Start-FleetDesktop`, `Test-FleetRdpReadiness`, `Test-FleetMsaVerifier`, ...) that import the module only when called |
| [RdpReadinessProbe.ps1](../Tools/SystemScripts/Machine/RdpReadinessProbe.ps1) | Read-only host probe with membership flags, certificate expiry and console occupancy |
| [rdp-credentials.example.json](../Tools/SystemScripts/Machine/rdp-credentials.example.json) | Manifest example with placeholder IDs and `<msa-email>` |
| [Unlock-BwVault.ps1](../Tools/SystemScripts/Machine/Unlock-BwVault.ps1) | Vault unlock that `Invoke-MachineBwCommand` dot-sources |
| [MachineRdpTooling.Tests.ps1](../Tests/Unit/MachineRdpTooling.Tests.ps1) | Unit tests; vault, Credential Manager, SSH and mstsc are mocked |

| Function | Writes | Purpose |
|---|---|---|
| `Get-MachineRdpCredential -Profile` | nothing | Manifest reference, or `-AsCredential` from Bitwarden |
| `Set-MachineRdpStoredCredential -Profile` | Credential Manager | Bitwarden password to `TERMSRV/<address>` (CRED_TYPE_DOMAIN_PASSWORD) |
| `Remove-MachineRdpStoredCredential -Profile \| -Target` | Credential Manager | Deletes a profile's or a stale `TERMSRV/...` entry |
| `New-MachineRdpProfile -Profile` | the `.rdp` file | Writes managed settings and keeps other lines |
| `Start-MachineDesktop -Profile [-SkipCredentialRefresh]` | as above | Creates the `.rdp` if missing, refreshes the credential, runs mstsc |
| `Test-MachineRdpReadiness -SshAlias` | nothing | Pass/warn/fail verdicts for one host |
| `Test-MachineMsaCachedVerifier -Profile [-ComputerName]` | nothing on the host | Detects a cached MSA verifier by an NTLM network logon with a negative control |
| `Set-MachineRdpRestrictedAdmin -SshAlias -Enable \| -Disable` | host LSA key | Sets or removes `DisableRestrictedAdmin` |
| `Get-MachineRdpLogonTrace -SshAlias -Since` | nothing | Classified logon attempts from the host's event logs |

Every function that writes supports `-WhatIf`. `Set-MachineRdpRestrictedAdmin` also has
`ConfirmImpact = 'High'`, so it prompts unless the caller passes `-Confirm:$false`.

## Deploy

`~/.machine` is the installed location. The module reads `rdp-credentials.json` from the
same folder and resolves each `rdpFile` relative to `$env:USERPROFILE`. The PowerShell
profile dot-sources `~/.machine/MachineCredentials.Profile.ps1`.

[managed-files.json](../Tools/SystemScripts/Machine/managed-files.json) lists the reviewed
sources in this folder that may be deployed. ProfileUtilities `Copy-MachineManagedFiles`
(outside this repository) copies the names listed in a source `.machine/managed-files.json`
into a target `.machine`. `Sync-MachineEnvironment.ps1` does not read the list. The
installed `~/.machine/managed-files.json` is broader than this one. Add the new names to it;
do not replace it ([custody notes](../Tools/SystemScripts/README.md#credential-backend-code-and-custody)).

Install the RDP files on one host:

```powershell
$source = 'C:\codedev\PC-AI\Tools\SystemScripts\Machine'
$target = Join-Path $env:USERPROFILE '.machine'
$backup = Join-Path $target 'backups\machine-credentials-before-repo'
New-Item -ItemType Directory -Path $backup -Force | Out-Null
foreach ($name in 'MachineCredentials.psm1', 'MachineCredentials.Profile.ps1') {
    $installed = Join-Path $target $name
    if (Test-Path -LiteralPath $installed) { Copy-Item -LiteralPath $installed -Destination $backup }
}
foreach ($name in 'MachineCredentials.psm1', 'MachineCredentials.Profile.ps1', 'RdpReadinessProbe.ps1', 'rdp-credentials.example.json') {
    Copy-Item -LiteralPath (Join-Path $source $name) -Destination $target
}
```

Compare `Unlock-BwVault.ps1` with the installed copy before replacing it. Create
`rdp-credentials.json` from the example. It stays machine-local and is never committed.

## Why normal RDP fails for the MSA account

The MSA is passwordless. On each host, `Get-LocalUser david` reports
`PrincipalSource = MicrosoftAccount`.

1. NLA (CredSSP) checks the typed password against the host's cached MSA verifier. The cache
   still holds the password from before the account went passwordless, so
   RemoteConnectionManager logs 1149 "User authentication succeeded".
2. Winlogon then performs an interactive logon, which checks the password online.
   LiveId/Operational 6115 records the SOAP request. The 6116 response carries `psf:text`
   "This is a password-less account." with `psf:code` 0x80043573, and 6114 records the error.
3. Winlogon/Operational logs `2 Authentication stopped. Result 1326`, and the session stays
   at the remote logon screen.

Restricted Admin mode avoids step 2. Windows reuses the NLA network logon and makes no
online check. The server needs
`HKLM\SYSTEM\CurrentControlSet\Control\Lsa\DisableRestrictedAdmin = 0` (DWORD). The value is
absent by default, which means Restricted Admin is disabled. The client runs
`mstsc /restrictedAdmin <file.rdp>`. On dtm-work this was verified at 15:02 on 2026-12-10:
Winlogon reported result 0, and LocalSessionManager logged 21 and 22 for `DTM-WORK\david`.

## Account policy

These are owner decisions recorded on 2026-12-10. This tooling must not change them, and
this document does not recommend changing them:

- Do not turn off passwordless sign-in for the Microsoft account. Several services on
  dtm-work currently have login issues, probably tied to Windows Insider builds, so account
  state is left alone.
- Do not create new local accounts that are not linked to the MSA. The existing
  `fleet-rdp` accounts on dtm-work and dtm-super-nuc stay; no others are added.

## Fleet status (2026-12-10)

Restricted Admin (`DisableRestrictedAdmin = 0`) is enabled on dtm-work, dtm-super-nuc,
dtm-p1gen9, dtm-p1gen7, dtm-carbon and dtm-carbon-two.

MSA Remote Desktop into the `david` profile also needs a cached MSA verifier on the host,
because NLA validates the password against it.
`Test-MachineMsaCachedVerifier` detects the verifier with an NTLM network logon. It maps
`\\<host>\IPC$` as `MicrosoftAccount\<msa-email>` with the vault password, after a
wrong-password negative control that must be rejected. Each run therefore adds one failed
logon to the host's Security log.

| Host | Cached verifier | Remote console path |
|---|---|---|
| dtm-work | present | MSA profile with `/restrictedAdmin`, or the existing fleet-rdp profile |
| dtm-super-nuc | present | MSA profile with `/restrictedAdmin`, or the existing fleet-rdp profile |
| dtm-carbon | present | MSA profile with `/restrictedAdmin` |
| dtm-p1gen9 | absent | Parsec, or AMT KVM where the hardware has AMT |
| dtm-p1gen7 | absent | Parsec (the hardware has no AMT) |

A host without a verifier fails NLA (`NlaFailed`). Use Parsec or AMT KVM to reach its
console. The account policy above rules out the alternatives.

## Naming convention

mstsc looks up `TERMSRV/<full address>` literally, so each account gets its own address:

| Profile | `full address` | Stored credential | Launch |
|---|---|---|---|
| local fleet-rdp (`dtm-work`) | `<host>` | `TERMSRV/<host>` = `<HOST>\fleet-rdp` | `mstsc <file>` |
| MSA (`dtm-work-msa`) | `<host>.vpn.dtmventures.com` | `TERMSRV/<host>.vpn.dtmventures.com` = `MicrosoftAccount\<msa-email>` | `mstsc /restrictedAdmin <file>` |

The headscale DNS resolves both names for every host. The MSA e-mail comes from the
machine-local manifest or the Bitwarden item; it is never stored in this repository. The
module refuses two profiles that share an address but use different accounts. It also
ignores the legacy `aliases` field, with a warning, because an alias recreates exactly
that collision.

## Manifest (`rdp-credentials.json`)

Entries are keyed by profile name. See the [example](../Tools/SystemScripts/Machine/rdp-credentials.example.json).

| Field | Meaning |
|---|---|
| `itemId`, `name` | The Bitwarden item. Without `itemId` the credential is not refreshed and mstsc prompts. |
| `username` | The Bitwarden login username. It must match the vault item exactly, including case. |
| `rdpUserName` | Optional. The user name written to the TERMSRV credential and the `.rdp` file, e.g. `MicrosoftAccount\<msa-email>` while the vault holds the bare e-mail. Defaults to `username`. |
| `host` | Short host name. |
| `address` | Optional override. Defaults to `host` for fleet entries and `<host>.vpn.dtmventures.com` when `restrictedAdmin` is true. |
| `rdpFile` | `.rdp` path relative to `$env:USERPROFILE`. |
| `restrictedAdmin` | `true` marks an MSA profile: tailnet address and `/restrictedAdmin`. |
| `sshAlias` | SSH alias for the host-side checks. |
| `status` | Free text. |

An entry with no `host` or `rdpFile`, such as the GNOME RDP entry for `minisforum-ms01`,
still works with `Get-MachineRdpCredential`.

## Runbook for one host

1. **Readiness.** Run `Test-MachineRdpReadiness -SshAlias <alias>` and
   `Test-MachineMsaCachedVerifier -Profile <msa-profile>`. The readiness check is read-only. The
   checks are RDP enabled, an enabled inbound RDP firewall rule, NLA, an MSA-linked `david`,
   `david` in Remote Desktop Users or Administrators, `fleet-rdp` enabled where it exists,
   `DisableRestrictedAdmin = 0` for MSA use, certificate expiry more than 30 days away, and
   no one signed in at the console. An occupied or unknown console is a warning. Confirm
   before connecting because a new session can lock or disconnect the current session.
   The report returns occupancy and membership checks. It omits the console principal,
   group member roster, and certificate subject.
2. **Restricted Admin, with owner approval.** Run
   `Set-MachineRdpRestrictedAdmin -SshAlias <alias> -Enable -WhatIf`, then run it without
   `-WhatIf`. Keep the output: it records the previous value. `-Disable` removes the value
   again.
3. **Manifest.** Add the MSA entry for the host to `~/.machine/rdp-credentials.json`. Add a
   fleet entry only where a `fleet-rdp` account already exists.
4. **Credentials.** Run `Set-MachineRdpStoredCredential -Profile <name>` for each entry.
   A credential write replaces the existing entry for that target. Use
   `Remove-MachineRdpStoredCredential -Target 'TERMSRV/<old-name>'` for names that no profile
   uses any more.
5. **Profile.** Run `New-MachineRdpProfile -Profile <name> -WhatIf`, then run it without
   `-WhatIf`. Lines the template does not manage are kept. The previous file is copied to
   `~/.machine/backups/rdp-profiles/<file>.<content-hash>.bak`.
6. **Start.** Run `Start-FleetDesktop <name>` (or `Start-MachineDesktop -Profile <name>`).
7. **Verify.** Run `Get-MachineRdpLogonTrace -SshAlias <alias> -Since (Get-Date).AddMinutes(-15)`.

A fresh host or a fresh profile has no cached MSA verifier, so the MSA path fails NLA
(`NlaFailed`). Use Parsec or AMT KVM for that host (see [fleet status](#fleet-status-2026-12-10)).
The account policy rules out turning off passwordless sign-in and adding local accounts.

## Troubleshooting

`Get-MachineRdpLogonTrace` groups events into attempts, starting a new one at each
RemoteConnectionManager 261, and reports a classification. For LiveId it keeps only
`psf:code`, `psf:text` and `reqstatus`. The SOAP body, the CID and source addresses stay on
the host, and e-mail addresses are replaced with `<msa>`.

| Evidence | Classification | Meaning and action |
|---|---|---|
| RCM 1149, LiveId 6116 `psf:code` 0x80043573 "This is a password-less account.", 6114, Winlogon 2 result 1326 | `OnlineRejectedPasswordless` | NLA passed and the online check refused the passwordless MSA. Enable Restricted Admin and use the MSA profile. |
| No RCM 1149, Security 4625 | `NlaFailed` | Wrong password, or no cached verifier on this host. Run `Test-MachineMsaCachedVerifier`. Where the verifier is absent, use Parsec or AMT KVM, or an existing fleet-rdp profile. |
| Winlogon 2 result 0, LSM 21/22 | `Success` | Signed in. |
| LSM 40 with reason 5 and no logon | `SessionDisconnected` | Another connection replaced the session. Windows client editions allow one remote session. |
| LiveId 6113 `WLIDAcquireTokensWithNGC` 0x8004882E inside a Restricted Admin session | (in-session) | Expected: no credentials are delegated, so MSA token acquisition fails. |
| Security 4625 logon type 2, sub-status 0xc000006a inside a Restricted Admin session | (in-session) | Expected: an in-session "enter your Windows password" prompt, such as a browser password manager, cannot validate. Use an existing fleet-rdp profile, Parsec or the console for that task. |
| mstsc still prompts for a password | none | The stored target must equal `TERMSRV/<full address>` exactly. Check with `Get-MachineRdpCredential <profile>` and `cmdkey /list`. |

If the Security log is unreadable over SSH, the trace warns and leaves those events out.
Security events are also missing once the log has rolled over.

## Trade-offs

- Restricted Admin allows pass-the-hash RDP for administrators on that host.
- No credentials are delegated into the session. MSA token acquisition inside it fails
  (LiveId 6113 `WLIDAcquireTokensWithNGC` 0x8004882E), and outbound network access runs as
  the machine account.
- In-session "enter your Windows password" prompts fail (Security 4625 type 2, sub-status
  0xc000006a).
- It works only where the host still holds a cached verifier for the MSA.
- Windows client editions allow one remote session, so a new connection disconnects the
  other (LSM 40 reason 5).

## Paste behaviour

Pasting into the remote logon screen cannot work, because rdpclip runs only in a signed-in
session. Saved credentials remove the need to type. Paste works in mstsc's local credential
prompt and inside the session; rdpclip was verified running in a fleet-rdp session.

## Saved-credential delegation

The client is in a workgroup with no `CredentialsDelegation` policy. Per the
[ADMX_CredSsp Policy CSP](https://learn.microsoft.com/en-us/windows/client-management/mdm/policy-csp-admx-credssp),
when that policy is not configured, a non-domain client may delegate saved credentials to
`TERMSRV/*`. No client policy change is needed.
