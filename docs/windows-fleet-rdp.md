# Windows fleet Remote Desktop diagnostics

Fleet Windows hosts sign the owner in with a local `david` account that is linked to a
passwordless Microsoft account (MSA). A normal Remote Desktop connection to that account
passes NLA and then fails at the remote logon screen with Winlogon result 1326. Restricted
Admin mode avoids the failure where the host still holds a cached MSA verifier. The
break-glass path differs by host: dtm-super-nuc keeps its local `fleet-rdp` account, and
dtm-work retired its `fleet-rdp` account on 2026-12-15 in favour of `david` plus Google
Credential Provider for Windows (GCPW) sign-in; see [Account policy](#account-policy).

The [MachineCredentials module](../Tools/SystemScripts/Machine/MachineCredentials.psm1)
diagnoses those paths over SSH: host readiness, the cached MSA verifier, NLA acceptance
without a session, Restricted Admin on the host, and classified logon traces. It does not store `TERMSRV/*` credentials, write
`.rdp` files or launch mstsc; see [Credentials and .rdp files](#credentials-and-rdp-files).

```powershell
# install: copy the files into ~/.machine (see "Deploy" below)
# build: none; PowerShell loads the source
# test (part of the Tests/Unit set run by the "PowerShell Tests" job in ci.yml)
Invoke-Pester -Path Tests/Unit/MachineRdpTooling.Tests.ps1
# run
Test-FleetRdpReadiness dtm-work-ts
Test-FleetRdpNla dtm-work-msa        # PowerShell 7; NLA only, no session
Get-MachineRdpLogonTrace -SshAlias dtm-work-ts -Since (Get-Date).AddHours(-2)
```

## Credentials and .rdp files

headscale-ops owns the fleet Remote Desktop client: `clients/windows/Set-FleetRdpClient.ps1`
writes the stored `TERMSRV/*` credentials and the `.rdp` files, and `FleetNameTrust.psm1`
maps names to hosts. Its runbook, `fleet/fleet-access/README.md` in the headscale-ops
repository, is the single reference for which name signs in as which account. PC-AI does
not write either; an earlier convention here (#531) reversed headscale-ops' name split and
was removed.

## Files

| File | Purpose |
|---|---|
| [MachineCredentials.psm1](../Tools/SystemScripts/Machine/MachineCredentials.psm1) | Bitwarden credential helpers and the RDP diagnostics below |
| [MachineCredentials.Profile.ps1](../Tools/SystemScripts/Machine/MachineCredentials.Profile.ps1) | Profile wrappers (`Test-FleetRdpReadiness`, `Test-FleetMsaVerifier`, ...) that import the module only when called |
| [RdpReadinessProbe.ps1](../Tools/SystemScripts/Machine/RdpReadinessProbe.ps1) | Read-only probe that runs on the host and prints one JSON object |
| [RdpNlaProbe.cs](../Tools/SystemScripts/Machine/RdpNlaProbe.cs) | Client-side RDP negotiation, TLS and CredSSP up to NLA acceptance; `Test-MachineRdpNla` loads it with `Add-Type` |
| [rdp-credentials.example.json](../Tools/SystemScripts/Machine/rdp-credentials.example.json) | Manifest example with placeholder IDs and `<msa-email>` |
| [Unlock-BwVault.ps1](../Tools/SystemScripts/Machine/Unlock-BwVault.ps1) | Vault unlock that `Invoke-MachineBwCommand` dot-sources |
| [MachineRdpTooling.Tests.ps1](../Tests/Unit/MachineRdpTooling.Tests.ps1) | Unit tests; vault, SSH and network logons are mocked |

| Function | Writes | Purpose |
|---|---|---|
| `Get-MachineRdpCredential -Profile` | nothing | Manifest reference, or `-AsCredential` from Bitwarden |
| `Test-MachineRdpReadiness -SshAlias` | nothing | Pass/warn/fail verdicts for one host |
| `Test-MachineMsaCachedVerifier -Profile [-ComputerName]` | nothing on the host | Detects a cached MSA verifier by an NTLM network logon with a negative control |
| `Test-MachineRdpNla -Profile [-ComputerName] [-Mode] [-CertSha256]` | nothing on the host | Proves RDP NLA accepts the vault password, plain and with Restricted Admin, with a negative control and no session ([NLA probe](#nla-probe-without-a-session)) |
| `Set-MachineRdpRestrictedAdmin -SshAlias -Enable \| -Disable` | host LSA key | Sets or removes `DisableRestrictedAdmin` |
| `Get-MachineRdpLogonTrace -SshAlias -Since` | nothing | Classified logon attempts from the host's event logs |

`Set-MachineRdpRestrictedAdmin` supports `-WhatIf` and has `ConfirmImpact = 'High'`, so it
prompts unless the caller passes `-Confirm:$false`.

## Deploy

`~/.machine` is the installed location. The module reads `rdp-credentials.json` from the
same folder. The PowerShell profile dot-sources `~/.machine/MachineCredentials.Profile.ps1`.

[managed-files.json](../Tools/SystemScripts/Machine/managed-files.json) lists the reviewed
sources in this folder that may be deployed. ProfileUtilities `Copy-MachineManagedFiles`
(outside this repository) copies the names listed in a source `.machine/managed-files.json`
into a target `.machine`. `Sync-MachineEnvironment.ps1` does not read the list. The
installed `~/.machine/managed-files.json` is broader than this one. Add the new names to it;
do not replace it ([custody notes](../Tools/SystemScripts/README.md#credential-backend-code-and-custody)).

Install the files on one host:

```powershell
$source = 'C:\codedev\PC-AI\Tools\SystemScripts\Machine'
$target = Join-Path $env:USERPROFILE '.machine'
$backup = Join-Path $target 'backups\machine-credentials-before-repo'
New-Item -ItemType Directory -Path $backup -Force | Out-Null
foreach ($name in 'MachineCredentials.psm1', 'MachineCredentials.Profile.ps1') {
    $installed = Join-Path $target $name
    if (Test-Path -LiteralPath $installed) { Copy-Item -LiteralPath $installed -Destination $backup }
}
foreach ($name in 'MachineCredentials.psm1', 'MachineCredentials.Profile.ps1', 'RdpReadinessProbe.ps1', 'RdpNlaProbe.cs', 'rdp-credentials.example.json') {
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
2. Winlogon then performs an interactive logon, which checks the password online. When the
   LiveId/Operational log keeps it, the 6116 response carries `psf:text` "This is a
   password-less account." with `psf:code` 0x80043573, and 6114 records the error. On
   dtm-work on 2026-12-10 the log held no such 6114/6116 for the failed attempts, so the
   trace does not depend on them.
3. Winlogon/Operational logs `2 Authentication stopped. Result 1326`, and the session stays
   at the remote logon screen.

Restricted Admin mode avoids step 2. Windows reuses the NLA network logon and makes no
online check. The server needs
`HKLM\SYSTEM\CurrentControlSet\Control\Lsa\DisableRestrictedAdmin = 0` (DWORD). The value is
absent by default, which means Restricted Admin is disabled. The client runs
`mstsc /restrictedAdmin <file.rdp>`. On dtm-work this was verified at 15:02 EST on 2026-12-10:
Winlogon reported result 0, and LocalSessionManager logged 21 and 22 for `DTM-WORK\david`.

## Account policy

These are owner decisions recorded on 2026-12-10. This tooling must not change them, and
this document does not recommend changing them:

- Do not turn off passwordless sign-in for the Microsoft account. Several services on
  dtm-work currently have login issues, probably tied to Windows Insider builds, so account
  state is left alone.
- Do not create new local accounts that are not linked to the MSA. The existing
  `fleet-rdp` account on dtm-super-nuc stays; no others are added.

On 2026-12-15 the owner set a further rule for dtm-work: one account, `david`, as on the
other dtm-* hosts. dtm-work's `fleet-rdp` account was therefore retired that day. A
read-only audit of its profile beforehand found nothing that existed only there:

- Its Dropbox (dtmventures team) and OneDrive (the same personal account as `david`'s
  OneDrive) sync roots held about 1.23 million files, all but 25 of them online-only.
  The 25 local files were `desktop.ini` files, shortcuts, PowerShell profiles already
  synced to OneDrive, and Dropbox Paper stubs.
- Its Edge bookmarks all appear in `david`'s Edge profile.
- It held no `.ssh` folder, repositories or scripts.

The removal unregistered the sync roots before anything was deleted, so that no delete can
reach either cloud. The OneDrive root is a Cloud Files API (cfapi) sync root, so the
Microsoft unregister call applied to it. The Dropbox root did not: dtm-work's Dropbox used
the older Dropbox Smart Sync format, served by Dropbox's own `dbx` file-system filter, so its
placeholders are not cfapi placeholders and the unregister call refused that root. Retiring
an account whose Dropbox uses that format needs the device unlinked on dropbox.com, without
deleting files, before its profile folder is deleted.

What was done on dtm-work on 2026-12-15, in order:

1. The account was disabled, and its folders were archived outside the sync roots.
2. Both sync roots' shell registrations were exported and then removed, and the OneDrive
   cfapi root was unregistered.
3. The local account was deleted. Nothing can sign in as `fleet-rdp` or start its Dropbox
   client any more.
4. The profile folder and its profile-list entry were left in place because they still hold
   the Dropbox Smart Sync tree. They are removed after the device is unlinked on
   dropbox.com.

A manifest on dtm-work records each step with its archive hash and rollback. Deleting the
account cannot be undone with the same SID; a new `fleet-rdp` account would get a new SID
and a new profile.

Without `fleet-rdp`, break-glass Remote Desktop into dtm-work is:

1. `david` with `mstsc /restrictedAdmin`, while dtm-work keeps its cached MSA verifier
   (see [Fleet status](#fleet-status-2026-12-10)). On 2026-12-15 NLA accepted the vault
   password for `david` on dtm-work, plain and with Restricted Admin, after a wrong-password
   control was rejected. The probe created no session and left the owner's signed-in session
   unchanged (#603, `Test-MachineRdpNla`).
2. `david` signing in through GCPW, which the owner keeps installed for Remote Desktop
   sign-in (owner decision, 2026-12-15). On that date no Google identity was yet
   associated with a Windows account (`HKLM\SOFTWARE\Google\GCPW\Users` was absent), so
   this path is unverified, and the tooling here does not check it.

`Test-MachineRdpReadiness` needs no change. A host with no `fleet-rdp` account gets a
`FleetRdpAccount` pass ("No local fleet-rdp account; the MSA path applies"). dtm-work
returned that pass after the deletion on 2026-12-15, with an overall `Pass` for all nine
checks; see
[MachineCredentials.psm1](../Tools/SystemScripts/Machine/MachineCredentials.psm1) and the
"accepts no fleet-rdp" case in
[MachineRdpTooling.Tests.ps1](../Tests/Unit/MachineRdpTooling.Tests.ps1).

## Fleet status (2026-12-10)

Restricted Admin (`DisableRestrictedAdmin = 0`) is enabled on dtm-work, dtm-super-nuc,
dtm-p1gen9, dtm-p1gen7, dtm-carbon and dtm-carbon-two.

MSA Remote Desktop into the `david` profile also needs a cached MSA verifier on the host,
because NLA validates the password against it.
`Test-MachineMsaCachedVerifier` detects the verifier with an NTLM network logon. It maps
`\\<host>\IPC$` as `MicrosoftAccount\<msa-email>` with the vault password, after a
wrong-password negative control that must be rejected. Each run therefore adds one failed
logon to the host's Security log. dtm-super-nuc locks the account after 10 failures in 10
minutes (recorded in headscale-ops `fleet/fleet-access/README.md`), so run the check once
per host and never in a loop.

| Host | Cached verifier | Remote console path |
|---|---|---|
| dtm-work | present | MSA with `/restrictedAdmin`, or GCPW sign-in (fleet-rdp retired, 2026-12-15) |
| dtm-super-nuc | present | MSA with `/restrictedAdmin`, or the existing fleet-rdp account |
| dtm-carbon | present | MSA with `/restrictedAdmin` |
| dtm-p1gen9 | absent | Parsec, or AMT KVM where the hardware has AMT |
| dtm-p1gen7 | absent | Parsec (the hardware has no AMT) |

A host without a verifier fails NLA (`NlaFailed`). Use Parsec or AMT KVM to reach its
console. The account policy above rules out the alternatives.

## NLA probe without a session

`Test-MachineRdpNla` checks the Remote Desktop path itself, not only the network logon. For
each mode, plain and Restricted Admin, it runs, from this machine:

1. the RDP negotiation request, with `RESTRICTED_ADMIN_MODE_REQUIRED` in Restricted Admin mode;
2. TLS;
3. CredSSP with NTLM, using the Bitwarden password;
4. a check of the server's public-key binding;
5. a disconnect.

It never sends the credentials themselves (TSCredentials). The host therefore performs only
a network logon. It logs no RCM 1149 and creates no session, so an existing session of the
same user is left alone. The code is [RdpNlaProbe.cs](../Tools/SystemScripts/Machine/RdpNlaProbe.cs),
which needs PowerShell 7 for .NET `NegotiateAuthentication`.

- **Negative control.** A wrong-password control runs first and must be rejected. If it is
  not, the result is `Inconclusive` and the vault password is not sent. The vault password is
  also withheld when the rejection is `STATUS_ACCOUNT_LOCKED_OUT` or `STATUS_ACCOUNT_DISABLED`,
  because those reject every password. Each run adds one failed logon to the host's Security
  log; see the lockout note above.
- **What counts as a rejection.** The errorCode the server sends counts as a rejection. A
  CredSSP v3 or later server always sends one (MS-CSSP 3.1.5), and Windows 11 sends
  `STATUS_LOGON_FAILURE`. A clean close counts as a rejection only from a CredSSP v2 server. A
  read timeout, a reset or a truncated answer is `Error`, so the verdict is `Inconclusive` and
  the vault password is not sent.
- **Certificate pin.** The real attempts go only to the certificate the control reached,
  unless `-CertSha256` (64 hex digits, or 32 colon-separated pairs) pins one. With no
  certificate to pin, the vault password is not sent. A mismatch stops before any credential
  is sent. The server's key-binding answer must also be encrypted, not only signed.
- **Refused.** A host that will not start NLA, or that does not advertise Restricted Admin
  when it is required, is reported `Refused` at negotiation. No credential is sent.
- **What it proves.** A plain `Accepted` proves NLA only. A passwordless MSA still fails at
  Winlogon (result 1326) without Restricted Admin. Take the Restricted Admin setting from
  `Test-MachineRdpReadiness`.

FreeRDP `+auth-only` is not a substitute. At 3.33.1, `freerdp_connect` checks auth-only only
after `rdp_client_connect` returns, and `rdp_client_connect` waits for activation. The
interactive logon therefore runs, and it can take over the signed-in user's session.

**dtm-work, 2026-12-15.** Plain and Restricted Admin both returned `Accepted` after the
wrong-password control returned `Rejected` (`STATUS_LOGON_FAILURE`). The owner's RDP session
kept its ID, state and logon time. `Get-MachineRdpLogonTrace` showed the control as
`NlaFailed` (Security 4625, logon type 3) and each accepted run as `ConnectionProbe` (RCM 261
only). The same day, the review fixes for timeouts and resets produced the same result: the
control came back as an errorCode, not a close.

## Manifest (`rdp-credentials.json`)

Entries are keyed by profile name. See the [example](../Tools/SystemScripts/Machine/rdp-credentials.example.json).

| Field | Meaning |
|---|---|
| `itemId`, `name` | The Bitwarden item. |
| `username` | The Bitwarden login username. It must match the vault item exactly, including case. |
| `rdpUserName` | Optional. The user name for the network logon, e.g. `MicrosoftAccount\<msa-email>` while the vault holds the bare e-mail. Defaults to `username`. |
| `host` | Short host name; the default target of `Test-MachineMsaCachedVerifier`. |
| `sshAlias` | SSH alias for the host-side checks. |
| `status` | Free text. |

An entry with no `host`, such as the GNOME RDP entry for `minisforum-ms01`, still works with
`Get-MachineRdpCredential`. Connection names and `.rdp` paths are not part of this manifest.

## Runbook for one host

1. **Readiness.** Run `Test-MachineRdpReadiness -SshAlias <alias>`. It is read-only. The
   checks are RDP enabled, an enabled inbound RDP firewall rule, NLA, an MSA-linked `david`,
   `david` in Remote Desktop Users or Administrators, `fleet-rdp` enabled where it exists,
   `DisableRestrictedAdmin = 0` for MSA use, certificate expiry more than 30 days away, and
   no one signed in at the console. A console user is a warning: ask before connecting,
   because the new session can lock or disconnect theirs.
2. **Verifier.** Run `Test-MachineMsaCachedVerifier -Profile <msa-profile>` once (see the
   lockout note above). With PowerShell 7, `Test-MachineRdpNla -Profile <msa-profile>` then
   proves that RDP NLA itself accepts the password, plain and with Restricted Admin, without a
   session.
3. **Restricted Admin, with owner approval.** Run
   `Set-MachineRdpRestrictedAdmin -SshAlias <alias> -Enable -WhatIf`, then run it without
   `-WhatIf`. Keep the output: it records the previous value. `-Disable` removes the value
   again.
4. **Client.** Set up credentials and `.rdp` files with headscale-ops `Set-FleetRdpClient.ps1`.
5. **Verify.** After a connection attempt, run
   `Get-MachineRdpLogonTrace -SshAlias <alias> -Since (Get-Date).AddMinutes(-15)`.

## Troubleshooting

`Get-MachineRdpLogonTrace` groups events into attempts, starting a new one at each
RemoteConnectionManager 261, and reports a classification with the events that decided it
in `Evidence`. Times are `DateTimeOffset` values in this machine's time zone; `-Since` is
compared in UTC on both ends. For LiveId it keeps only `psf:code`, `psf:text` and
`reqstatus`. The SOAP body, the CID and source addresses stay on the host. Every `@` run in
every returned string becomes `<msa>`, including the truncated `<name>@<domain>.` form that
RCM 1149 logs.

| Evidence | Classification | Meaning and action |
|---|---|---|
| RCM 1149, then Winlogon 2 result 1326 (LiveId 6116 0x80043573 "This is a password-less account." when logged) | `OnlineRejectedPasswordless` | NLA passed and the online check refused the passwordless MSA. Connect with `/restrictedAdmin`, or use the host's break-glass account (fleet-rdp on dtm-super-nuc, GCPW sign-in on dtm-work). |
| No RCM 1149, Security 4625 | `NlaFailed` | Wrong password, or no cached verifier on this host. Run `Test-MachineMsaCachedVerifier`. Where the verifier is absent, use Parsec or AMT KVM, or the host's break-glass account. |
| Winlogon 2 result 0, LSM 21/22 | `Success` | Signed in. |
| LSM 40 with reason 5 and no logon | `SessionDisconnected` | Another connection replaced the session. Windows client editions allow one remote session. |
| RCM 261 alone | `ConnectionProbe` | The client's first, credential-less connection (capability and certificate negotiation), a port check, or an accepted `Test-MachineRdpNla` attempt, which stops before RCM 1149. mstsc makes one before each real attempt. |
| LiveId 6113 `WLIDAcquireTokensWithNGC` 0x8004882E inside a Restricted Admin session | (in-session) | Expected: no credentials are delegated, so MSA token acquisition fails. |
| Security 4625 logon type 2, sub-status 0xc000006a inside a Restricted Admin session | (in-session) | Expected: an in-session "enter your Windows password" prompt, such as a browser password manager, cannot validate. Use the host's break-glass account, Parsec or the console for that task. |

Events before the first RCM 261 that carry no attempt evidence are dropped. An empty window
returns no attempts and no error. If the Security log is unreadable over SSH, the trace
warns and leaves those events out. Security events are also missing once the log has
rolled over.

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
