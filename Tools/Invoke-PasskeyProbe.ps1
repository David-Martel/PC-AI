#Requires -Version 7.0
<#
.SYNOPSIS
Triggers a real Windows Hello passkey sign-in prompt (WebAuthNAuthenticatorGetAssertion)
and reports what each authenticator attempt inside it did.

.DESCRIPTION
Why this exists: Chrome passkey sign-in on google.com failed on dtm-carbon-two
inside the Windows Hello (NGC) authenticator with 0x80098044
(WINBIO_E_INVALID_TICKET). Reproducing that in a browser needs a signed-out
session, and a cancelled browser prompt leaves the WebAuthn transaction open,
which makes the next sign-in fail with RPC_S_CALL_IN_PROGRESS. This calls the
same webauthn.dll entry point Chrome uses, for the same RP id, so the failure
can be repeated on demand with one factor at a time (face, fingerprint, PIN).

SAFETY: the request signs a random, locally generated challenge. Nothing is sent
to the relying party, no session is created anywhere, and the signature is
discarded. It needs an interactive desktop session: Windows shows its own
"Windows Security" prompt and waits for the user.

After the prompt closes, the tool reads the WebAuthN, HelloForBusiness and
Biometrics operational logs for the attempt window and prints:

  * the NGC attempts (event 1023 started, 1024 succeeded, 1025 failed), with
    every failure HRESULT decoded through Tools\HelloDiagnostics.psm1;
  * whether WinBio LastBioUseTime moved, i.e. whether a biometric was used.

The WinBio database write times are recorded as CONTEXT ONLY. On carbon-two the
face database was written on every Hello unlock, including a fingerprint-only
sign-in with the camera covered, so a write is NOT evidence that face was used.
The Biometrics/Analytic and HelloForBusiness/Debug channels are not read: they
recorded nothing for this path.

.PARAMETER Label
Free text recorded with the run, for example 'face', 'fingerprint' or 'pin'.

.PARAMETER RpId
Relying party id to request. Default google.com. A passkey for it must already
exist in Windows Hello for the platform authenticator to offer one.

.PARAMETER Attachment
Platform = Windows Hello only. CrossPlatform = security key or phone. Any = both.

.PARAMETER UserVerification
WebAuthn user-verification requirement. Default Required, as browsers request.

.PARAMETER TimeoutSec
How long Windows waits for the user. Default 120.

.PARAMETER OutDir
Folder for the run log. Default %LOCALAPPDATA%\PC-AI\passkey-probe (outside the repo).

.PARAMETER DryRun
Print the request that would be made and exit. No prompt is shown and no file is written.

.PARAMETER Help
Print this help and exit. The aliases `-h`, `-?` and `--help` also work.

.EXAMPLE
./Tools/Invoke-PasskeyProbe.ps1 -Label face
Shows the prompt. Use face only, then read the attempt summary.

.EXAMPLE
./Tools/Invoke-PasskeyProbe.ps1 -Label fingerprint-camera-covered -TimeoutSec 90

.NOTES
Exit codes: 0 the assertion succeeded, 1 it failed or was cancelled, 2 usage error.
Run from the interactive user's own session; over SSH there is no desktop to prompt on.
#>
[CmdletBinding()]
param(
    [string]$Label = 'unlabelled',
    [string]$RpId = 'google.com',
    [ValidateSet('Any', 'Platform', 'CrossPlatform')][string]$Attachment = 'Platform',
    [ValidateSet('Required', 'Preferred', 'Discouraged')][string]$UserVerification = 'Required',
    [ValidateRange(10, 600)][int]$TimeoutSec = 120,
    [string]$OutDir = (Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'PC-AI\passkey-probe'),
    [switch]$DryRun,
    [Alias('h', '?')][switch]$Help,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$CliArgs
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$CliArgs = @($CliArgs | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
if (@($CliArgs) -contains '--help') { $Help = $true; $CliArgs = @($CliArgs | Where-Object { $_ -ne '--help' }) }
if (@($CliArgs) -contains '--DryRun') { $DryRun = $true; $CliArgs = @($CliArgs | Where-Object { $_ -ne '--DryRun' }) }
if ($Help) {
    $m = [regex]::Match((Get-Content -LiteralPath $PSCommandPath -Raw), '(?s)<#\s*(.*?)\s*#>')
    if ($m.Success) { $m.Groups[1].Value.Trim() }
    return
}
if (@($CliArgs).Count -gt 0) { Write-Host "Unknown CLI argument(s): $($CliArgs -join ', ')" -ForegroundColor Red; exit 2 }
if ($Label -notmatch '^[A-Za-z0-9._-]{1,64}$') { Write-Host 'Label must be 1-64 characters of [A-Za-z0-9._-].' -ForegroundColor Red; exit 2 }

$attachmentValue = @{ Any = 0; Platform = 1; CrossPlatform = 2 }[$Attachment]
$uvValue = @{ Required = 1; Preferred = 2; Discouraged = 3 }[$UserVerification]

if ($DryRun) {
    Write-Host "DRY RUN: would call WebAuthNAuthenticatorGetAssertion(rpId=$RpId, attachment=$Attachment($attachmentValue), uv=$UserVerification($uvValue), timeout=${TimeoutSec}s) with a random 32-byte challenge, and write a log under $OutDir."
    exit 0
}
if (-not $IsWindows) { Write-Host 'Windows only.' -ForegroundColor Red; exit 2 }

Import-Module (Join-Path $PSScriptRoot 'HelloDiagnostics.psm1') -Force

if (-not ('PcaiHello.WebAuthnProbe' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
namespace PcaiHello {
public static class WebAuthnProbe {
    // webauthn.h, version-1 layouts. Sequential layout supplies the x64 padding.
    [StructLayout(LayoutKind.Sequential)] public struct CLIENT_DATA { public uint dwVersion; public uint cbClientDataJSON; public IntPtr pbClientDataJSON; [MarshalAs(UnmanagedType.LPWStr)] public string pwszHashAlgId; }
    [StructLayout(LayoutKind.Sequential)] public struct CREDENTIALS { public uint cCredentials; public IntPtr pCredentials; }
    [StructLayout(LayoutKind.Sequential)] public struct EXTENSIONS { public uint cExtensions; public IntPtr pExtensions; }
    [StructLayout(LayoutKind.Sequential)] public struct GET_ASSERTION_OPTIONS_V1 {
        public uint dwVersion; public uint dwTimeoutMilliseconds; public CREDENTIALS CredentialList; public EXTENSIONS Extensions;
        public uint dwAuthenticatorAttachment; public uint dwUserVerificationRequirement; public uint dwFlags; }
    [StructLayout(LayoutKind.Sequential)] public struct CREDENTIAL { public uint dwVersion; public uint cbId; public IntPtr pbId; public IntPtr pwszCredentialType; }
    [StructLayout(LayoutKind.Sequential)] public struct ASSERTION_V1 {
        public uint dwVersion; public uint cbAuthenticatorData; public IntPtr pbAuthenticatorData; public uint cbSignature; public IntPtr pbSignature;
        public CREDENTIAL Credential; public uint cbUserId; public IntPtr pbUserId; }

    [DllImport("webauthn.dll", CharSet = CharSet.Unicode)] public static extern int WebAuthNAuthenticatorGetAssertion(IntPtr hWnd, string rpId, ref CLIENT_DATA cd, ref GET_ASSERTION_OPTIONS_V1 opts, out IntPtr ppAssertion);
    [DllImport("webauthn.dll")] public static extern void WebAuthNFreeAssertion(IntPtr p);
    [DllImport("webauthn.dll")] public static extern uint WebAuthNGetApiVersionNumber();
    [DllImport("webauthn.dll")] public static extern IntPtr WebAuthNGetErrorName(int hr);
    [DllImport("webauthn.dll")] public static extern int WebAuthNIsUserVerifyingPlatformAuthenticatorAvailable(out bool available);
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("kernel32.dll")] public static extern IntPtr GetConsoleWindow();
}}
'@
}

function Get-BioDbStamp {
    Get-ChildItem (Join-Path $env:SystemRoot 'System32\WinBioDatabase') -Force -ErrorAction SilentlyContinue |
        ForEach-Object { [pscustomobject]@{ Name = $_.Name; Written = $_.LastWriteTime } }
}

$sid = ([Security.Principal.WindowsIdentity]::GetCurrent()).User.Value
$acct = "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\WinBio\AccountInfo\$sid"
$bioBefore = @(Get-BioDbStamp)
$lastBioBefore = Get-RegistryValueOrNull -Path $acct -Name 'LastBioUseTime'   # absent for PIN-only users

$uvpaa = $false
[void][PcaiHello.WebAuthnProbe]::WebAuthNIsUserVerifyingPlatformAuthenticatorAvailable([ref]$uvpaa)

# Random challenge; clientDataJSON shaped like a browser's so the authenticator path is the same.
$challenge = [byte[]]::new(32)
[Security.Cryptography.RandomNumberGenerator]::Fill($challenge)
$b64u = [Convert]::ToBase64String($challenge).TrimEnd('=').Replace('+', '-').Replace('/', '_')
$json = [Text.Encoding]::UTF8.GetBytes("{`"type`":`"webauthn.get`",`"challenge`":`"$b64u`",`"origin`":`"https://$RpId`",`"crossOrigin`":false}")
$pJson = [Runtime.InteropServices.Marshal]::AllocHGlobal($json.Length)
[Runtime.InteropServices.Marshal]::Copy($json, 0, $pJson, $json.Length)

$cd = [PcaiHello.WebAuthnProbe+CLIENT_DATA]::new()
$cd.dwVersion = 1; $cd.cbClientDataJSON = $json.Length; $cd.pbClientDataJSON = $pJson; $cd.pwszHashAlgId = 'SHA-256'
$opts = [PcaiHello.WebAuthnProbe+GET_ASSERTION_OPTIONS_V1]::new()
$opts.dwVersion = 1
$opts.dwTimeoutMilliseconds = [uint32]($TimeoutSec * 1000)
$opts.dwAuthenticatorAttachment = $attachmentValue
$opts.dwUserVerificationRequirement = $uvValue

$hwnd = [PcaiHello.WebAuthnProbe]::GetForegroundWindow()
if ($hwnd -eq [IntPtr]::Zero) { $hwnd = [PcaiHello.WebAuthnProbe]::GetConsoleWindow() }

Write-Host "[$Label] Requesting a passkey assertion for '$RpId' ($Attachment, UV $UserVerification). Respond to the Windows Security prompt..."
$start = Get-Date
$pA = [IntPtr]::Zero
try {
    $hr = [PcaiHello.WebAuthnProbe]::WebAuthNAuthenticatorGetAssertion($hwnd, $RpId, [ref]$cd, [ref]$opts, [ref]$pA)
} finally {
    [Runtime.InteropServices.Marshal]::FreeHGlobal($pJson)
}
$end = Get-Date

$credId = $null; $sigLen = $null
if ($hr -eq 0 -and $pA -ne [IntPtr]::Zero) {
    $a = [Runtime.InteropServices.Marshal]::PtrToStructure($pA, [type][PcaiHello.WebAuthnProbe+ASSERTION_V1])
    $idBytes = [byte[]]::new($a.Credential.cbId)
    [Runtime.InteropServices.Marshal]::Copy($a.Credential.pbId, $idBytes, 0, $idBytes.Length)
    $credId = [Convert]::ToHexString($idBytes).Substring(0, [Math]::Min(24, $idBytes.Length * 2)) + '...'
    $sigLen = $a.cbSignature
    [PcaiHello.WebAuthnProbe]::WebAuthNFreeAssertion($pA)
}
$resultHex = Format-HResult -Value $hr
$errName = [Runtime.InteropServices.Marshal]::PtrToStringUni([PcaiHello.WebAuthnProbe]::WebAuthNGetErrorName($hr))
$known = if ($hr -ne 0) { Get-KnownHResult -Value $hr } else { $null }

$bioAfter = @(Get-BioDbStamp)
$bioWrites = @(foreach ($b in $bioAfter) {
        $prev = $bioBefore | Where-Object Name -eq $b.Name
        if (-not $prev -or $prev.Written -ne $b.Written) { "$($b.Name) written $($b.Written.ToString('HH:mm:ss'))" }
    })
$lastBioAfter = Get-RegistryValueOrNull -Path $acct -Name 'LastBioUseTime'
$bioUsed = ($null -ne $lastBioAfter -and $lastBioAfter -ne $lastBioBefore)

Start-Sleep -Seconds 2   # let the services flush the completion events
$from = $start.AddSeconds(-2); $to = (Get-Date).AddSeconds(1)
$events = @(foreach ($log in 'Microsoft-Windows-WebAuthN/Operational', 'Microsoft-Windows-HelloForBusiness/Operational', 'Microsoft-Windows-Biometrics/Operational') {
        try {
            Get-WinEvent -FilterHashtable @{ LogName = $log; StartTime = $from; EndTime = $to } -ErrorAction Stop |
                Where-Object { $_.Id -ne 1070 }   # 1070 = IsUVPAA polling noise
        } catch [System.Exception] {
            # "No events were found" is thrown, not returned empty; any other failure is reported.
            if ($_.Exception.Message -notmatch 'No events were found') { Write-Warning "$log : $($_.Exception.Message)" }
        }
    }) | Sort-Object TimeCreated

$webauthn = @($events | Where-Object { $_.LogName -eq 'Microsoft-Windows-WebAuthN/Operational' })
$ngc = Get-NgcAssertionSummary -Events $webauthn

$summary = [ordered]@{
    Label             = $Label
    RpId              = $RpId
    Attachment        = $Attachment
    UserVerification  = $UserVerification
    ApiVersion        = [PcaiHello.WebAuthnProbe]::WebAuthNGetApiVersionNumber()
    PlatformUvAvail   = $uvpaa
    Start             = $start.ToString('o')
    DurationSeconds   = [int]($end - $start).TotalSeconds
    Result            = $resultHex
    ResultName        = if ($known) { $known.Name } else { $errName }
    CredentialIdStart = $credId
    SignatureLength   = $sigLen
    NgcAttempts       = $ngc
    BiometricUsed     = $bioUsed
    BioDbWritesContextOnly = $bioWrites
}

$lines = [System.Collections.Generic.List[string]]::new()
$lines.Add("label        : $Label")
$lines.Add("rpId         : $RpId  attachment=$Attachment  uv=$UserVerification")
$lines.Add("api version  : $($summary.ApiVersion)  platform UV available=$uvpaa")
$lines.Add("window       : $($start.ToString('HH:mm:ss')) -> $($end.ToString('HH:mm:ss'))  ($($summary.DurationSeconds)s)")
$lines.Add("result       : $resultHex $($summary.ResultName)")
if ($credId) { $lines.Add("credential   : $credId  sigLen=$sigLen") }
$failText = if ($ngc.Failures.Count -gt 0) { ' -> ' + (($ngc.Failures | ForEach-Object { if ($_.Name) { "$($_.HResult) $($_.Name)" } else { $_.HResult } }) -join '; ') } else { '' }
$lines.Add("NGC attempts : started=$($ngc.Started) succeeded=$($ngc.Succeeded) failed=$($ngc.Failed)$failText")
$lines.Add("biometric    : $(if ($bioUsed) { 'used (WinBio LastBioUseTime moved)' } else { 'not used' })")
$lines.Add("bio DB writes: $(if ($bioWrites.Count) { $bioWrites -join '; ' } else { 'none' })  [context only - written on any Hello unlock, not proof of face use]")
$lines.Add('---- events ----')
foreach ($e in $events) {
    if ($e.Id -eq 2106) { continue }   # per-call process metadata, noise for this view
    $msg = ($e.Message -replace '\s+', ' ')
    if (-not $msg) { $msg = '(no message text)' }
    $lines.Add(('{0:HH:mm:ss.fff} {1,-28} id={2,-5} {3}' -f $e.TimeCreated, ($e.LogName -replace 'Microsoft-Windows-', ''), $e.Id, $msg.Substring(0, [Math]::Min(300, $msg.Length))))
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$logFile = Join-Path $OutDir ("probe-{0}-{1}.log" -f $Label, $start.ToString('HHmmss'))
$lines | Set-Content -LiteralPath $logFile -Encoding utf8
([pscustomobject]$summary | ConvertTo-Json -Depth 5) | Set-Content -LiteralPath ([IO.Path]::ChangeExtension($logFile, '.json')) -Encoding utf8

$lines | Select-Object -First 9 | ForEach-Object { Write-Host $_ }
Write-Host "log: $logFile"
exit ([int]($hr -ne 0))
