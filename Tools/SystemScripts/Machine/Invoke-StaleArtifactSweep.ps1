<#
.SYNOPSIS
    Report, then remove, regenerable build output and stale temp entries on a developer host. Docker is report-only.
.DESCRIPTION
    Two modes, so that nothing is deleted that a person has not been shown first:

      Report (default)  Scans, classifies and writes a JSON report. Deletes nothing. This is what the monthly task runs.
                        The report is a NEW file inside -ReportDir (never an overwrite, never behind a junction or
                        symlink). With -WhatIf it scans and prints but writes no file at all.
      Apply             Reads a report written by Report mode (-ReportPath, required, at most -MaxReportAgeDays old, from this
                        host) and removes only the items that report marks 'regenerable' AND that still pass every check
                        against the policy given on THIS command line. The report is a proposal, not authority: it cannot
                        widen the allowed roots, lower the age threshold, or name another object. Each item must lie under an
                        allowed root (or be a direct child of an allowed temp folder), be found again by a fresh scan, still be
                        the same object (file ID), be owned by this user or an administrator group, and rename without an
                        open handle. Inside a tree, SYSTEM-attribute entries and hardlinks with a name outside the tree are
                        kept and reported, and junctions are removed as links, never followed. -WhatIf does all checks and
                        scans, then renames, deletes and logs nothing. Apply refuses every candidate when the Windows
                        process inventory is unavailable.

    Categories (-Category):
      BuildOutput  target/, node_modules/, venvs, bin/obj, vcpkg buildtrees and similar, in repositories with no commit,
                   source write or build write for -MinAgeDays (default 30), only when git ignores the path.
      Temp         Whole top-level entries of %TEMP%, %LOCALAPPDATA%\CrashDumps and the WER report folders that nothing has
                   written to for -TempMinAgeDays (default 7) and that hold no git repository.
      Docker       Report only. Lists what a prune could touch and refuses to plan on a runner engine. Apply never changes
                   Docker: the affected objects and the engine are not bound to a report yet.

    Exit codes: 0 success (including "nothing to do"); 2 invalid usage (no report, report too old, wrong schema, another
    host's report); 3 Apply finished but at least one item failed, was only partly deleted, or was refused.

    Design and the failure each rule prevents: docs/STALE_ARTIFACT_SWEEP.md. Code: StaleArtifactSweep.psm1.
.PARAMETER Mode
    Report or Apply.
.PARAMETER Roots
    Allowed scan roots. Defaults to those of C:\codedev, ~\projects, ~\dev, T:\projects, C:\dev that exist. In Apply this is the
    fixed allowed set. Cloud-synced roots (OneDrive, Dropbox, Google Drive) are refused.
.PARAMETER ReportPath
    Report mode: where to write the report (default: a new file in -ReportDir); it must lie inside -ReportDir and must not
    exist yet. Apply mode: the report to apply (read only).
.PARAMETER SkipProcessScan
    Report-only test switch. Omit running process command lines from classification.
.EXAMPLE
    pwsh -File Invoke-StaleArtifactSweep.ps1 -Mode Report -WhatIf
    pwsh -File Invoke-StaleArtifactSweep.ps1 -Mode Report
    pwsh -File Invoke-StaleArtifactSweep.ps1 -Mode Apply -ReportPath $env:LOCALAPPDATA\stale-sweep\reports\report-HOST-1a2b3c4d.json -WhatIf
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [ValidateSet('Report', 'Apply')][string]$Mode = 'Report',
    [string[]]$Roots,
    [int]$MinAgeDays = 30,
    [int]$TempMinAgeDays = 7,
    [string[]]$Category = @('BuildOutput', 'Temp'),
    [string]$ReportPath,
    [string]$ReportDir = (Join-Path $env:LOCALAPPDATA 'stale-sweep\reports'),
    [int]$MaxReportAgeDays = 14,
    [string]$DockerPath = 'docker',
    [switch]$AllowDockerRunnerEngine,
    [switch]$SkipProcessScan
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($Mode -eq 'Apply' -and $SkipProcessScan) {
    Write-Error '-SkipProcessScan is only supported in Report mode.' -ErrorAction Continue
    exit 2
}
Import-Module (Join-Path $PSScriptRoot 'StaleArtifactSweep.psm1') -Force

# `pwsh -File` hands a comma list to an array parameter as ONE string, so split here instead of relying on binding.
$Category = @($Category | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$badCategory = @($Category | Where-Object { $_ -notin @('BuildOutput', 'Temp', 'Docker') })
if ($badCategory.Count -gt 0) { Write-Error "Unknown -Category: $($badCategory -join ', '). Use BuildOutput, Temp, Docker." -ErrorAction Continue; exit 2 }
if ($Roots) { $Roots = @($Roots | ForEach-Object { if (Test-Path -LiteralPath $_) { $_ } else { $_ -split ',' } } | ForEach-Object { $_.Trim() } | Where-Object { $_ }) }
$schema = 'pcai.stale-sweep/1'

function Get-DefaultSweepRoot {
    $home1 = if ($env:USERPROFILE) { $env:USERPROFILE } else { $HOME }
    @('C:\codedev', (Join-Path $home1 'projects'), (Join-Path $home1 'dev'), 'T:\projects', 'C:\dev') | Where-Object { Test-Path -LiteralPath $_ -PathType Container }
}

function Get-SweepTempPath {
    @($env:TEMP, (Join-Path $env:LOCALAPPDATA 'CrashDumps'),
        (Join-Path $env:LOCALAPPDATA 'Microsoft\Windows\WER\ReportArchive'), (Join-Path $env:LOCALAPPDATA 'Microsoft\Windows\WER\ReportQueue')) | Where-Object { $_ }
}

function Test-SweepDestinationDirectory {
    # A directory the tool may write to: the nearest directory that exists, and every ancestor of it, is a plain directory
    # (no junction or symlink), so a report or log cannot be redirected to a place the operator did not name.
    param([string]$Dir)
    try { $cur = [IO.Path]::GetFullPath($Dir).TrimEnd('\') } catch { return $false }
    while ($cur -and -not (Test-Path -LiteralPath $cur)) {
        $parent = Split-Path -Parent $cur
        if (-not $parent -or $parent -eq $cur) { return $false }
        $cur = $parent
    }
    if (-not $cur) { return $false }
    Test-SweepPathChain -Path $cur
}

function Write-SweepSummary {
    param($Items)
    $Items | Group-Object Category, Class | Sort-Object Name | ForEach-Object {
        '{0,-28} n={1,6} GB={2,9:N2}' -f $_.Name, $_.Count, ($_.Group | Measure-Object ReclaimGB -Sum).Sum
    }
}

if ($Mode -eq 'Report') {
    # Decide the destination before scanning: a refused destination must cost nothing. The report is always a NEW file inside
    # -ReportDir, behind no junction or symlink; it never overwrites a file that already exists.
    if (-not $ReportPath) { $ReportPath = Join-Path $ReportDir ('report-{0}-{1}.json' -f $env:COMPUTERNAME, [guid]::NewGuid().ToString('N').Substring(0, 8)) }
    $reportFull = [IO.Path]::GetFullPath($ReportPath)
    $reportDirFull = [IO.Path]::GetFullPath($ReportDir).TrimEnd('\')
    if (-not $reportFull.StartsWith($reportDirFull + '\', [StringComparison]::OrdinalIgnoreCase)) {
        Write-Error "-ReportPath must be inside -ReportDir ($reportDirFull). Reports are only written there." -ErrorAction Continue; exit 2
    }
    if (-not (Test-SweepDestinationDirectory -Dir (Split-Path -Parent $reportFull))) {
        Write-Error "Refusing to write the report: a reparse point lies on the path of $reportDirFull." -ErrorAction Continue; exit 2
    }
    if (Test-Path -LiteralPath $reportFull) {
        Write-Error "Refusing to overwrite the existing path $reportFull. Reports are created new." -ErrorAction Continue; exit 2
    }
    $ReportPath = $reportFull
    $procArgs = @{}
    if ($SkipProcessScan) { $procArgs.ProcessCommandLine = @() }
    if (-not $Roots) { $Roots = @(Get-DefaultSweepRoot) }
    $items = New-Object System.Collections.Generic.List[object]
    if ($Category -contains 'BuildOutput') {
        if ($Roots.Count -eq 0) { Write-Warning 'No scan roots exist on this host; BuildOutput skipped.' }
        else { foreach ($i in (Find-StaleBuildOutput -Roots $Roots -MinAgeDays $MinAgeDays @procArgs)) { $items.Add($i) } }
    }
    if ($Category -contains 'Temp') {
        foreach ($i in (Find-StaleTempEntry -Paths (Get-SweepTempPath) -MinAgeDays $TempMinAgeDays @procArgs)) { $items.Add($i) }
    }
    $docker = $null
    if ($Category -contains 'Docker') { $docker = Get-StaleDockerPlan -DockerPath $DockerPath -AllowRunnerEngine:$AllowDockerRunnerEngine }
    $regen = @($items | Where-Object Class -eq 'regenerable')
    $regenGB = 0.0; foreach ($r in $regen) { $regenGB += $r.ReclaimGB }   # Measure-Object has no Sum on an empty list under StrictMode
    $report = [ordered]@{
        schema = $schema; host = $env:COMPUTERNAME; generatedUtc = [datetime]::UtcNow.ToString('o'); mode = 'Report'
        minAgeDays = $MinAgeDays; tempMinAgeDays = $TempMinAgeDays; roots = @($Roots); categories = @($Category)
        totals = [ordered]@{ regenerableGB = [math]::Round($regenGB, 3); regenerableItems = $regen.Count; scannedItems = $items.Count }
        docker = $docker
        items = @($items | Sort-Object ReclaimGB -Descending)
    }
    Write-SweepSummary -Items $items
    # The only write in Report mode. -WhatIf (or a declined -Confirm) skips it, so a preview leaves no trace at all.
    if ($PSCmdlet.ShouldProcess($ReportPath, 'Write report')) {
        $parent = Split-Path -Parent $ReportPath
        if ($parent) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
        if (-not (Test-SweepPathChain -Path $parent)) { Write-Error "Refusing to write the report: a reparse point lies on the path of $parent." -ErrorAction Continue; exit 2 }
        try {
            # CreateNew fails if anything (file, link, dangling link) already exists at the path, so nothing is overwritten.
            $stream = [IO.File]::Open($ReportPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
        } catch [IO.IOException] {
            Write-Error "Refusing to overwrite $ReportPath ($($_.Exception.Message))." -ErrorAction Continue; exit 2
        }
        try {
            $bytes = (New-Object Text.UTF8Encoding($false)).GetBytes(($report | ConvertTo-Json -Depth 6))
            $stream.Write($bytes, 0, $bytes.Length)
        } finally { $stream.Dispose() }
        Write-Output ("report: {0}" -f $ReportPath)
    }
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

# Policy comes from this command line and this host, never from the report.
if (-not $Roots) { $Roots = @(Get-DefaultSweepRoot) }
$tempPaths = @(Get-SweepTempPath)
if ($Category -contains 'Docker') { Write-Warning 'Docker is report-only: Apply does not change Docker.' }
# Nothing is created here. The module creates the log directory when it writes the first log row, after that write is
# confirmed (-WhatIf and a declined -Confirm skip it), so a run with nothing eligible leaves no trace.
$logPath = $null
if (-not $WhatIfPreference) {
    if (-not (Test-SweepDestinationDirectory -Dir $ReportDir)) { Write-Error "Refusing to write the Apply log: a reparse point lies on the path of $ReportDir." -ErrorAction Continue; exit 2 }
    $logPath = Join-Path $ReportDir ('apply-{0}-{1}.jsonl' -f $env:COMPUTERNAME, [guid]::NewGuid().ToString('N').Substring(0, 8))
}
$todo = @($rep.items | Where-Object { $_.Class -eq 'regenerable' -and $_.Category -in $Category -and $_.Category -in @('BuildOutput', 'Temp') })
$results = New-Object System.Collections.Generic.List[object]
if ($todo.Count -gt 0) {
    $removeArgs = @{ Items = $todo; Roots = $Roots; TempPaths = $tempPaths; MinAgeDays = $MinAgeDays; TempMinAgeDays = $TempMinAgeDays }
    $removeArgs.Confirm = [bool]$PSBoundParameters['Confirm']
    $removeArgs.WhatIf = [bool]$WhatIfPreference
    if ($logPath) { $removeArgs.LogPath = $logPath }
    foreach ($r in (Remove-StaleArtifact @removeArgs)) { $results.Add($r) }
}
$freed = 0.0; foreach ($r in $results) { $freed += $r.FreedGB }   # Measure-Object has no Sum on an empty list under StrictMode
$bad = @($results | Where-Object { $_.Result -like 'partial*' -or $_.Result -like 'refused*' })
$results | Group-Object Result | ForEach-Object { '{0,-60} n={1,5} freedGB={2,8:N2}' -f $_.Name, $_.Count, ($_.Group | Measure-Object FreedGB -Sum).Sum }
Write-Output ("freed: {0:N2} GB; log: {1}" -f $freed, $(if ($logPath) { $logPath } else { '(none, -WhatIf)' }))
if ($bad.Count -gt 0) { exit 3 }
exit 0
