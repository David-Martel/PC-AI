#Requires -Version 7.0
<#
.SYNOPSIS
Resolves a Windows HRESULT to its message text by searching DLL message tables.

.DESCRIPTION
Why this exists: Windows' own logs printed 0x80098044 as "Unknown HResult Error
code", and `certutil -error` returned no text for it. The code is defined only in
winbio.dll's message table ("The specified ticket is either incorrect or has
expired", WINBIO_E_INVALID_TICKET), and finding that located the dtm-carbon-two
passkey fault. This tool points FormatMessage at DLL message tables directly:

  1. the known Hello/WebAuthn table in Tools\HelloDiagnostics.psm1;
  2. a fast path over winbio, webauthn, ngcsvc, cryptngc, ncrypt and kernelbase;
  3. only if both miss (or -Full is given), every DLL in System32 (about 4,000 files; a few seconds).

DLLs are loaded as data files (LOAD_LIBRARY_AS_DATAFILE | AS_IMAGE_RESOURCE), so
no DLL code runs. Read-only; writes nothing.

Accepts '0x80098044', '80098044', '-2146860988' or '2148106308'. Passing the hex
literal through PowerShell as a number used to overflow [uint32]; the value is
normalised by ConvertTo-HResult instead.

.PARAMETER HResult
The code to resolve, as hex or decimal text or a number.

.PARAMETER Full
Always run the full System32 scan, even when the known table or fast path hits.

.PARAMETER PassThru
Emit the result objects instead of printing them.

.PARAMETER Help
Print this help and exit. The aliases `-h`, `-?` and `--help` also work.

.EXAMPLE
./Tools/Find-WindowsErrorText.ps1 0x80098044

.EXAMPLE
./Tools/Find-WindowsErrorText.ps1 -2146893813 -Full
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)][string]$HResult,
    [switch]$Full,
    [switch]$PassThru,
    [Alias('h', '?')][switch]$Help,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$CliArgs
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$CliArgs = @($CliArgs | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
if (@($CliArgs) -contains '--help' -or $HResult -eq '--help') { $Help = $true }
if ($Help) {
    $m = [regex]::Match((Get-Content -LiteralPath $PSCommandPath -Raw), '(?s)<#\s*(.*?)\s*#>')
    if ($m.Success) { $m.Groups[1].Value.Trim() }
    return
}
# `pwsh -File tool.ps1 -2146893813` hands a negative decimal over as an unbound
# token, not as the positional value - accept it as the HRESULT.
$CliArgs = @($CliArgs | Where-Object { $_ -ne '--help' })
if ([string]::IsNullOrWhiteSpace($HResult) -and @($CliArgs).Count -eq 1 -and $CliArgs[0] -match '^-\d+$') {
    $HResult = $CliArgs[0]; $CliArgs = @()
}
if (@($CliArgs).Count -gt 0) { throw "Unknown CLI argument(s): $($CliArgs -join ', ')" }
if ([string]::IsNullOrWhiteSpace($HResult)) { throw 'Usage: Find-WindowsErrorText.ps1 <HRESULT> [-Full]   (-h for help)' }

Import-Module (Join-Path $PSScriptRoot 'HelloDiagnostics.psm1') -Force

$results = [System.Collections.Generic.List[object]]::new()
$known = Get-KnownHResult -Value $HResult
if ($known) { $results.Add([pscustomobject]@{ HResult = $known.HResult; Dll = "(known: $($known.Name))"; Text = $known.Text }) }

$fast = @(Find-WindowsErrorText -HResult $HResult -FastOnly)
foreach ($r in $fast) { $results.Add($r) }
if ($Full -or $results.Count -eq 0) {
    Write-Host 'Scanning every System32 DLL message table...' -ForegroundColor DarkGray
    # -Full: without it the module returns at the first fast-path hit, which is
    # exactly what -Full is meant to look past.
    foreach ($r in @(Find-WindowsErrorText -HResult $HResult -Full)) {
        if (-not ($results | Where-Object { $_.Dll -eq $r.Dll })) { $results.Add($r) }
    }
}

if ($PassThru) { return $results }
$hex = Format-HResult -Value $HResult
if ($results.Count -eq 0) {
    Write-Host "$hex : no message text found in any System32 message table." -ForegroundColor Yellow
    exit 1
}
foreach ($r in $results) { Write-Host ("{0}  {1,-34} {2}" -f $hex, $r.Dll, $r.Text) }
exit 0
