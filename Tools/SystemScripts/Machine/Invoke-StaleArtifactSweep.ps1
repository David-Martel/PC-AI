<#
.SYNOPSIS
    Report, then remove, regenerable build output, stale temp entries and (opt-in) unused Docker data on a developer host.
.DESCRIPTION
    Two modes, so that nothing is deleted that a person has not been shown first:

      Report (default)  Scans, classifies and writes a JSON report. Deletes nothing. This is what the monthly task runs.
      Apply             Reads a report written by Report mode (-ReportPath, required, at most -MaxReportAgeDays old) and
                        removes only the items that report marks 'regenerable'. Every rule is checked again at delete
                        time, so an item that became active since the report is skipped, not deleted.

    Categories (-Category):
      BuildOutput  target/, node_modules/, venvs, bin/obj, vcpkg buildtrees and similar, in repositories with no commit,
                   source write or build write for -MinAgeDays (default 30), only when git ignores the path.
      Temp         Whole top-level entries of %TEMP%, %LOCALAPPDATA%\CrashDumps and the WER report folders that nothing has
                   written to for -TempMinAgeDays (default 7) and that hold no git repository.
      Docker       Opt-in. Dangling images, build cache older than 30 days and anonymous volumes. Refused on a runner
                   engine (a running container whose name contains 'runner'): that belongs to the runner steward.

    Exit codes: 0 success (including "nothing to do"); 2 invalid usage (no report, report too old, bad schema);
    3 Apply finished but at least one item failed or was only partly deleted.

    Design and the failure each rule prevents: docs/STALE_ARTIFACT_SWEEP.md. Code: StaleArtifactSweep.psm1.
.PARAMETER Mode
    Report or Apply.
.PARAMETER Roots
    Directories to scan for repositories. Defaults to the first of C:\codedev, ~\projects, ~\dev, T:\projects, C:\dev that exist.
    Cloud-synced roots (OneDrive, Dropbox, Google Drive) are refused.
.PARAMETER ReportPath
    Report mode: where to write the report (default: a new file in -ReportDir). Apply mode: the report to apply.
.PARAMETER SkipProcessScan
    Do not read running process command lines (they are used to refuse deleting a tree a process names). Test seam: the
    CIM query takes seconds, and the tests must not depend on what is running on the machine.
.EXAMPLE
    pwsh -File Invoke-StaleArtifactSweep.ps1 -Mode Report
    pwsh -File Invoke-StaleArtifactSweep.ps1 -Mode Apply -ReportPath $env:LOCALAPPDATA\stale-sweep\reports\report-HOST-1a2b3c4d.json
#>
[CmdletBinding()]
param(
    [ValidateSet('Report', 'Apply')][string]$Mode = 'Report',
    [string[]]$Roots,
    [int]$MinAgeDays = 30,
    [int]$TempMinAgeDays = 7,
    [ValidateSet('BuildOutput', 'Temp', 'Docker')][string[]]$Category = @('BuildOutput', 'Temp'),
    [string]$ReportPath,
    [string]$ReportDir = (Join-Path $env:LOCALAPPDATA 'stale-sweep\reports'),
    [int]$MaxReportAgeDays = 14,
    [string]$DockerPath = 'docker',
    [switch]$AllowDockerRunnerEngine,
    [switch]$SkipProcessScan
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Import-Module (Join-Path $PSScriptRoot 'StaleArtifactSweep.psm1') -Force

$schema = 'pcai.stale-sweep/1'
$procArgs = @{}
if ($SkipProcessScan) { $procArgs.ProcessCommandLine = @() }

function Get-DefaultSweepRoot {
    $home1 = if ($env:USERPROFILE) { $env:USERPROFILE } else { $HOME }
    @('C:\codedev', (Join-Path $home1 'projects'), (Join-Path $home1 'dev'), 'T:\projects', 'C:\dev') | Where-Object { Test-Path -LiteralPath $_ -PathType Container }
}

function Write-SweepSummary {
    param($Items)
    $Items | Group-Object Category, Class | Sort-Object Name | ForEach-Object {
        '{0,-28} n={1,6} GB={2,9:N2}' -f $_.Name, $_.Count, ($_.Group | Measure-Object ReclaimGB -Sum).Sum
    }
}

if ($Mode -eq 'Report') {
    if (-not $Roots) { $Roots = @(Get-DefaultSweepRoot) }
    $items = New-Object System.Collections.Generic.List[object]
    if ($Category -contains 'BuildOutput') {
        if ($Roots.Count -eq 0) { Write-Warning 'No scan roots exist on this host; BuildOutput skipped.' }
        else { foreach ($i in (Find-StaleBuildOutput -Roots $Roots -MinAgeDays $MinAgeDays @procArgs)) { $items.Add($i) } }
    }
    if ($Category -contains 'Temp') {
        $tempPaths = @($env:TEMP, (Join-Path $env:LOCALAPPDATA 'CrashDumps'),
            (Join-Path $env:LOCALAPPDATA 'Microsoft\Windows\WER\ReportArchive'), (Join-Path $env:LOCALAPPDATA 'Microsoft\Windows\WER\ReportQueue')) | Where-Object { $_ }
        foreach ($i in (Find-StaleTempEntry -Paths $tempPaths -MinAgeDays $TempMinAgeDays @procArgs)) { $items.Add($i) }
    }
    $docker = $null
    if ($Category -contains 'Docker') { $docker = Get-StaleDockerPlan -DockerPath $DockerPath -AllowRunnerEngine:$AllowDockerRunnerEngine }
    $regen = @($items | Where-Object Class -eq 'regenerable')
    $report = [ordered]@{
        schema = $schema; host = $env:COMPUTERNAME; generatedUtc = [datetime]::UtcNow.ToString('o'); mode = 'Report'
        minAgeDays = $MinAgeDays; tempMinAgeDays = $TempMinAgeDays; roots = @($Roots); categories = @($Category)
        totals = [ordered]@{ regenerableGB = [math]::Round(($regen | Measure-Object ReclaimGB -Sum).Sum, 3); regenerableItems = $regen.Count; scannedItems = $items.Count }
        docker = $docker
        items = @($items | Sort-Object ReclaimGB -Descending)
    }
    if (-not $ReportPath) {
        New-Item -ItemType Directory -Path $ReportDir -Force | Out-Null
        $ReportPath = Join-Path $ReportDir ('report-{0}-{1}.json' -f $env:COMPUTERNAME, [guid]::NewGuid().ToString('N').Substring(0, 8))
    } else {
        $parent = Split-Path -Parent $ReportPath
        if ($parent) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    }
    [IO.File]::WriteAllText($ReportPath, ($report | ConvertTo-Json -Depth 6), (New-Object Text.UTF8Encoding($false)))
    Write-SweepSummary -Items $items
    Write-Output ("report: {0}" -f $ReportPath)
    Write-Output ("regenerable: {0:N2} GB in {1} items (nothing deleted)" -f $report.totals.regenerableGB, $regen.Count)
    exit 0
}

# Apply
if (-not $ReportPath -or -not (Test-Path -LiteralPath $ReportPath -PathType Leaf)) { Write-Error 'Apply needs -ReportPath of a report written by Report mode.' -ErrorAction Continue; exit 2 }
try { $rep = Get-Content -LiteralPath $ReportPath -Raw | ConvertFrom-Json } catch { Write-Error "Report is not valid JSON: $($_.Exception.Message)" -ErrorAction Continue; exit 2 }
if ($rep.schema -ne $schema) { Write-Error "Report schema '$($rep.schema)' is not '$schema'." -ErrorAction Continue; exit 2 }
$age = ([datetime]::UtcNow - [datetime]::Parse($rep.generatedUtc, [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::RoundtripKind)).TotalDays
if ($age -gt $MaxReportAgeDays) { Write-Error ("Report is {0:N1} days old (limit {1}). Run Report again." -f $age, $MaxReportAgeDays) -ErrorAction Continue; exit 2 }
if ($rep.host -ne $env:COMPUTERNAME) { Write-Error "Report was written on $($rep.host), this is $($env:COMPUTERNAME)." -ErrorAction Continue; exit 2 }

New-Item -ItemType Directory -Path $ReportDir -Force | Out-Null
$logPath = Join-Path $ReportDir ('apply-{0}-{1}.jsonl' -f $env:COMPUTERNAME, [guid]::NewGuid().ToString('N').Substring(0, 8))
$todo = @($rep.items | Where-Object { $_.Class -eq 'regenerable' })
$results = New-Object System.Collections.Generic.List[object]
$build = @($todo | Where-Object { $_.Category -eq 'BuildOutput' })
$temp = @($todo | Where-Object { $_.Category -eq 'Temp' })
if ($build.Count -gt 0) {
    foreach ($r in (Remove-StaleArtifact -Items $build -Roots @($rep.roots) -MinAgeDays ([int]$rep.minAgeDays) -LogPath $logPath -Confirm:$false @procArgs)) { $results.Add($r) }
}
if ($temp.Count -gt 0) {
    foreach ($r in (Remove-StaleArtifact -Items $temp -Roots @($rep.roots) -MinAgeDays ([int]$rep.tempMinAgeDays) -LogPath $logPath -Confirm:$false @procArgs)) { $results.Add($r) }
}
if ($rep.docker -and $rep.docker.Available) {
    $plan = Get-StaleDockerPlan -DockerPath $DockerPath -AllowRunnerEngine:$AllowDockerRunnerEngine
    $dr = Invoke-StaleDockerPrune -Plan $plan -Confirm:$false
    ($dr | ConvertTo-Json -Compress) | Add-Content -LiteralPath $logPath -Encoding UTF8
    Write-Output ("docker: {0}" -f $dr.Result)
}
$freed = ($results | Measure-Object FreedGB -Sum).Sum
$bad = @($results | Where-Object { $_.Result -like 'partial*' })
$results | Group-Object Result | ForEach-Object { '{0,-44} n={1,5} freedGB={2,8:N2}' -f $_.Name, $_.Count, ($_.Group | Measure-Object FreedGB -Sum).Sum }
Write-Output ("freed: {0:N2} GB; log: {1}" -f $freed, $logPath)
if ($bad.Count -gt 0) { exit 3 }
exit 0
