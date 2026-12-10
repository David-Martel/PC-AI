<#
.SYNOPSIS
    Registers the scheduled task that writes the stale-artifact REPORT every four weeks. It never deletes anything.
.DESCRIPTION
    Creates 'Stale-Artifact-Sweep-Report', which runs Invoke-StaleArtifactSweep.ps1 -Mode Report for the current user
    (S4U, so it runs with nobody signed in) at 03:30 every fourth Sunday, at below-normal priority, with a two hour limit.
    Deleting is a separate, deliberate step: read the report, then run
    Invoke-StaleArtifactSweep.ps1 -Mode Apply -ReportPath <report>. Apply refuses a report older than 14 days.

    Starts through PC-AI's windowless launcher dtm-task-run when it is deployed, because starting pwsh.exe directly opens a
    visible terminal under Windows Terminal as default terminal and closing it kills the task with 0xC000013A
    (docs/scheduled-tasks/LAUNCHER.md).
.PARAMETER Unregister
    Remove the task instead of creating it.
.PARAMETER DefinitionOnly
    Print the planned definition as JSON and exit without touching Task Scheduler. Mutually exclusive with Unregister.
#>
[CmdletBinding()]
param(
    [switch]$Unregister,
    [switch]$DefinitionOnly,
    [string]$TaskName = 'Stale-Artifact-Sweep-Report',
    [string]$DeployedRoot = (Join-Path $env:USERPROFILE '.local\share\pc-ai\deployed')
)

if ($DefinitionOnly -and $Unregister) {
    throw '-DefinitionOnly and -Unregister cannot be combined.'
}

function Resolve-SweepTaskLauncher {
    param([string]$Root)
    $bin = Join-Path $Root 'bin\dtm-task-run.exe'
    if (Test-Path -LiteralPath $bin -PathType Leaf) { return $bin }
    $cohort = Get-ChildItem -Path (Join-Path $Root 'task-launcher') -Recurse -Filter 'dtm-task-run.exe' -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($cohort) { return $cohort.FullName }
    return $null
}

function Get-StaleSweepTaskSpec {
    param([string]$LauncherPath, [Parameter(Mandatory)][string]$PwshPath, [Parameter(Mandatory)][string]$ScriptPath)
    # Report mode only, by construction: nothing in this task's arguments can delete.
    $child = "-NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -File `"$ScriptPath`" -Mode Report"
    if ($LauncherPath) { return [pscustomobject]@{ Execute = $LauncherPath; Argument = "--name `"$TaskName`" --timeout 7200 -- `"$PwshPath`" $child" } }
    [pscustomobject]@{ Execute = $PwshPath; Argument = $child }
}

if ($Unregister) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Output "unregistered $TaskName"
    return
}

$pwsh = (Get-Command pwsh.exe -ErrorAction Stop).Source
$script1 = Join-Path $PSScriptRoot 'Invoke-StaleArtifactSweep.ps1'
$spec = Get-StaleSweepTaskSpec -LauncherPath (Resolve-SweepTaskLauncher -Root $DeployedRoot) -PwshPath $pwsh -ScriptPath $script1

if ($DefinitionOnly) {
    [pscustomobject]@{
        TaskName = $TaskName; Execute = $spec.Execute; Argument = $spec.Argument; WeeksInterval = 4; DayOfWeek = 'Sunday'; At = '03:30'
        LogonType = 'S4U'; Priority = 7; ExecutionTimeLimitMinutes = 120; Mode = 'Report'
    } | ConvertTo-Json -Compress
    return
}

$user = "$env:USERDOMAIN\$env:USERNAME"
$action = New-ScheduledTaskAction -Execute $spec.Execute -Argument $spec.Argument -WorkingDirectory $PSScriptRoot
$trigger = New-ScheduledTaskTrigger -Weekly -WeeksInterval 4 -DaysOfWeek Sunday -At '03:30'
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2) -MultipleInstances IgnoreNew -Priority 7
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType S4U -RunLevel Limited
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal `
    -Description 'Writes a stale-artifact report (build output, temp, optional Docker). Report only; deleting is a separate Apply run. See docs/STALE_ARTIFACT_SWEEP.md.' -Force | Out-Null
Write-Output "registered $TaskName (S4U, every 4 weeks, Report mode only)"
