#Requires -Version 7.0
<#
.SYNOPSIS
Reports whether the Windows Time service is actually synchronising, and the
measured clock offset against its configured peer.

.DESCRIPTION
Why this exists: during the dtm-carbon-two Windows Hello/passkey investigation
`w32tm /query /status` showed "Source: Local CMOS Clock" and "Last Successful
Sync Time: unspecified" - the time service had never synced - and no tool on
the fleet surfaced it. Clock error can break Kerberos, TOTP, certificate
validity and token lifetimes, so "time is fine" has to be measured before it
is ruled out as a cause, not assumed.

Checks:
  * w32tm status - WARN on a local clock source, a never-synced state, or leap
    indicator 3 (not synchronised).
  * Offset - `w32tm /stripchart /dataonly` against the first configured
    NtpServer peer. WARN above -WarnOffsetSeconds, ERROR above -ErrorOffsetSeconds.

w32tm output is localized. Only English labels are recognised; if none parse,
the state is reported as UNKNOWN (WARN), never as healthy.

Read-only: it queries w32tm and changes no configuration. The remedy text names
the commands a human can run to fix the time service.

.PARAMETER Peer
NTP peer to measure against. Default: the first NtpServer entry from
`w32tm /query /configuration`, else time.windows.com.

.PARAMETER Samples
Stripchart samples. Default 3.

.PARAMETER WarnOffsetSeconds
Absolute offset that raises a WARN. Default 2.

.PARAMETER ErrorOffsetSeconds
Absolute offset that raises an ERROR. Default 60 (Kerberos' default skew is 300).

.PARAMETER PassThru
Emit the finding objects to the pipeline.

.PARAMETER FailOnIssue
Exit 1 when any ERROR-severity finding exists.

.PARAMETER OutputJson
Write the machine-readable report to this path. Not written when DryRun is set.

.PARAMETER DryRun
Run every check but write no report file. The long form `--DryRun` also works.

.PARAMETER Help
Print this help and exit. The aliases `-h`, `-?` and `--help` also work.

.EXAMPLE
./Tools/Test-TimeSync.ps1

.EXAMPLE
./Tools/Test-TimeSync.ps1 -Peer pool.ntp.org -FailOnIssue
#>
[CmdletBinding()]
param(
    [string]$Peer,
    [ValidateRange(1, 20)][int]$Samples = 3,
    [double]$WarnOffsetSeconds = 2,
    [double]$ErrorOffsetSeconds = 60,
    [switch]$PassThru,
    [switch]$FailOnIssue,
    [string]$OutputJson,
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
if (@($CliArgs).Count -gt 0) { throw "Unknown CLI argument(s): $($CliArgs -join ', ')" }
if (-not $IsWindows) { Write-Host 'Windows only.' -ForegroundColor Red; exit 2 }

Import-Module (Join-Path $PSScriptRoot 'HelloDiagnostics.psm1') -Force

$findings = [System.Collections.Generic.List[object]]::new()
function Add-Finding {
    param([ValidateSet('ERROR', 'WARN', 'INFO')][string]$Severity, [string]$Item, [string]$Detail, [string]$Remedy = '')
    $findings.Add([pscustomobject]@{ Severity = $Severity; Area = 'Time'; Item = $Item; Detail = $Detail; Remedy = $Remedy })
}
$fixRemedy = 'Elevated: w32tm /config /manualpeerlist:"time.windows.com,0x9 pool.ntp.org,0x9" /syncfromflags:manual /update; Restart-Service W32Time; w32tm /resync /force'

# Called by full path: ~/bin shadows many system commands on this fleet.
$w32tm = Join-Path $env:SystemRoot 'System32\w32tm.exe'

$service = Get-Service -Name W32Time -ErrorAction SilentlyContinue
if ($null -eq $service) {
    Add-Finding -Severity 'ERROR' -Item 'W32Time service' -Detail 'Service not installed.'
} elseif ($service.Status -ne 'Running') {
    Add-Finding -Severity 'WARN' -Item 'W32Time service' -Detail "$($service.Status) (StartType $($service.StartType))." -Remedy $fixRemedy
} else {
    Add-Finding -Severity 'INFO' -Item 'W32Time service' -Detail "Running (StartType $($service.StartType))."
}

$statusLines = @(& $w32tm /query /status 2>&1 | ForEach-Object { "$_" })
$statusExit = $LASTEXITCODE
$status = ConvertFrom-W32tmStatus -Lines $statusLines
if ($statusExit -ne 0 -or -not $status.Parsed) {
    Add-Finding -Severity 'WARN' -Item 'Sync status' `
        -Detail ("Could not read w32tm status (exit $statusExit). State is UNKNOWN, not healthy. Output: " + (($statusLines | Select-Object -First 2) -join ' | ')) `
        -Remedy 'Re-run elevated, or on a localized system read `w32tm /query /status` by eye.'
} else {
    $problems = @()
    if ($status.LocalClockSource) { $problems += "source is '$($status.Source)'" }
    if ($status.NeverSynced) { $problems += 'last successful sync is unspecified (never synced)' }
    if ($status.Unsynchronized) { $problems += 'leap indicator 3 (not synchronised)' }
    if ($problems.Count -gt 0) {
        Add-Finding -Severity 'WARN' -Item 'Sync status' -Detail ('Not synchronising: ' + ($problems -join '; ') + '.') -Remedy $fixRemedy
    } else {
        Add-Finding -Severity 'INFO' -Item 'Sync status' -Detail "Source $($status.Source), stratum $($status.Stratum), last sync $($status.LastSuccessfulSync)."
    }
}

if ([string]::IsNullOrWhiteSpace($Peer)) {
    $cfg = @(& $w32tm /query /configuration 2>&1 | ForEach-Object { "$_" })
    $ntp = $cfg | Where-Object { $_ -match '^\s*NtpServer:\s*(\S+)' } | Select-Object -First 1
    $Peer = if ($ntp -and $ntp -match '^\s*NtpServer:\s*(\S+)') { ($Matches[1] -split ',')[0] } else { 'time.windows.com' }
}
$chartLines = @(& $w32tm /stripchart "/computer:$Peer" "/samples:$Samples" /dataonly 2>&1 | ForEach-Object { "$_" })
$chart = ConvertFrom-W32tmStripchart -Lines $chartLines
if ($chart.Samples -eq 0) {
    Add-Finding -Severity 'WARN' -Item 'Clock offset' -Detail "No offset samples from $Peer ($($chart.Errors) error line(s)). Offset is UNKNOWN." `
        -Remedy 'Check UDP 123 reachability to the peer, or pass -Peer with a reachable NTP server.'
} else {
    $abs = [Math]::Abs([double]$chart.MedianSeconds)
    $detail = ('Median offset {0:+0.000;-0.000}s against {1} ({2} sample(s), max |offset| {3:0.000}s).' -f $chart.MedianSeconds, $Peer, $chart.Samples, $chart.MaxAbsSeconds)
    if ($abs -ge $ErrorOffsetSeconds) {
        Add-Finding -Severity 'ERROR' -Item 'Clock offset' -Detail $detail -Remedy $fixRemedy
    } elseif ($abs -ge $WarnOffsetSeconds) {
        Add-Finding -Severity 'WARN' -Item 'Clock offset' -Detail $detail -Remedy $fixRemedy
    } else {
        Add-Finding -Severity 'INFO' -Item 'Clock offset' -Detail $detail
    }
}

$errors = @($findings | Where-Object Severity -eq 'ERROR')
$warns = @($findings | Where-Object Severity -eq 'WARN')
foreach ($f in $findings) {
    $colour = switch ($f.Severity) { 'ERROR' { 'Red' } 'WARN' { 'Yellow' } default { 'Gray' } }
    Write-Host ("[{0,-5}] {1,-7} {2}" -f $f.Severity, $f.Area, $f.Item) -ForegroundColor $colour
    Write-Host "         $($f.Detail)"
    if ($f.Remedy) { Write-Host "         -> $($f.Remedy)" -ForegroundColor DarkGray }
}
Write-Host ("Time sync | errors {0} | warnings {1}" -f $errors.Count, $warns.Count)

if (-not [string]::IsNullOrWhiteSpace($OutputJson) -and -not $DryRun) {
    $dir = Split-Path -Parent $OutputJson
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    [pscustomobject]@{
        GeneratedAt = (Get-Date).ToString('o'); Computer = $env:COMPUTERNAME; Peer = $Peer
        Status = $status; Offset = $chart; Findings = @($findings)
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $OutputJson -Encoding utf8
    Write-Host "Report written to $OutputJson"
}
if ($PassThru) { $findings }
if ($FailOnIssue -and $errors.Count -gt 0) { exit 1 }
exit 0
