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
    Remove the task instead of creating it. Fails closed: the task must exist under exactly this name and still be the sweep
    report task (its action runs Invoke-StaleArtifactSweep.ps1), its definition is saved to -BackupDir first, and the run
    fails unless the scheduler no longer lists it afterwards. An absent task is reported as "not registered".
.PARAMETER DefinitionOnly
    Print the planned definition as JSON and exit without touching Task Scheduler. Mutually exclusive with Unregister.
.PARAMETER BackupDir
    Where the existing task's definition (XML from Export-ScheduledTask) is saved, as restoration evidence, before the task is
    replaced or removed. Re-register a saved task with: Register-ScheduledTask -TaskName <name> -Xml (Get-Content <file> -Raw).
    Default: the stale-sweep\task-backups folder under the local application data folder.
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [switch]$Unregister,
    [switch]$DefinitionOnly,
    # Letters, digits, space, dot, underscore and hyphen only. The name reaches Get-/Export-/Unregister-ScheduledTask, which take
    # wildcards, and a backup file name; a wildcard or path character here could select or remove some other task.
    [ValidateScript({ if ($_ -match '^[A-Za-z0-9][A-Za-z0-9 ._-]{0,127}$') { $true } else { throw "-TaskName '$_' must start with a letter or digit and contain only letters, digits, space, '.', '_' and '-' (no wildcards or path characters)." } })]
    [string]$TaskName = 'Stale-Artifact-Sweep-Report',
    [string]$DeployedRoot = (Join-Path $env:USERPROFILE '.local\share\pc-ai\deployed'),
    [string]$BackupDir = (Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'stale-sweep\task-backups')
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

function Get-SweepTaskExact {
    # The task with this name in the root folder, or $null. -TaskName takes wildcards, which the parameter validation rules out,
    # and Task Scheduler names are case-insensitive, so the comparison is too. Listing the whole folder would throw
    # CmdletizationQuery_NotFound_TaskPath when the root folder holds no task at all (a fresh host, or after unregistering the
    # only one). A not-found answer is "absent"; any other scheduler error propagates instead of reading as "absent".
    try { $found = @(Get-ScheduledTask -TaskName $TaskName -TaskPath '\' -ErrorAction Stop) }
    catch {
        if ($_.FullyQualifiedErrorId -like 'CmdletizationQuery_NotFound*') { return $null }
        throw
    }
    @($found | Where-Object { $_.TaskName -ieq $TaskName -and $_.TaskPath -eq '\' }) | Select-Object -First 1
}

function Test-SweepTaskIsOurs {
    # Identity: some action of the task runs this tool's entry point. A same-named task that does something else is not ours.
    param($Task)
    foreach ($a in @($Task.Actions)) {
        if ("$($a.Execute) $($a.Arguments)" -match 'Invoke-StaleArtifactSweep\.ps1') { return $true }
    }
    return $false
}

function Save-SweepTaskBackup {
    # Restoration evidence: the exported definition, written as a new file and read back as XML before anything is changed.
    $xml = Export-ScheduledTask -TaskName $TaskName -TaskPath '\' -ErrorAction Stop
    if (-not $xml) { throw "Export-ScheduledTask returned nothing for $TaskName; refusing to change it without a saved definition." }
    New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null
    $file = Join-Path $BackupDir ('{0}-{1}.xml' -f $TaskName, [guid]::NewGuid().ToString('N').Substring(0, 8))
    $stream = [IO.File]::Open($file, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try { $bytes = (New-Object Text.UTF8Encoding($false)).GetBytes([string]$xml); $stream.Write($bytes, 0, $bytes.Length) } finally { $stream.Dispose() }
    try { [void][xml](Get-Content -LiteralPath $file -Raw) } catch { throw "Saved task definition $file does not read back as XML; refusing to change $TaskName." }
    $file
}

if ($Unregister) {
    $existing = Get-SweepTaskExact
    if (-not $existing) { Write-Output "not registered: $TaskName"; return }
    if (-not (Test-SweepTaskIsOurs -Task $existing)) {
        throw "Refusing to unregister '$TaskName': a task of that name exists but is not the stale-artifact sweep task."
    }
    if (-not $PSCmdlet.ShouldProcess($TaskName, 'Unregister scheduled task')) { return }
    $backup = Save-SweepTaskBackup
    Unregister-ScheduledTask -TaskName $TaskName -TaskPath '\' -Confirm:$false -ErrorAction Stop
    if (Get-SweepTaskExact) { throw "Unregister-ScheduledTask returned without error but '$TaskName' is still registered. Saved definition: $backup" }
    Write-Output "unregistered $TaskName (definition saved to $backup)"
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

# Replacement needs identity proof and a saved copy: -Force only ever applies to this tool's own task, after a backup.
$existing = Get-SweepTaskExact
$replace = $false
if ($existing) {
    if (-not (Test-SweepTaskIsOurs -Task $existing)) {
        throw "Refusing to replace '$TaskName': a task of that name exists but is not the stale-artifact sweep task."
    }
    $replace = $true
}

$user = "$env:USERDOMAIN\$env:USERNAME"
$action = New-ScheduledTaskAction -Execute $spec.Execute -Argument $spec.Argument -WorkingDirectory $PSScriptRoot
$trigger = New-ScheduledTaskTrigger -Weekly -WeeksInterval 4 -DaysOfWeek Sunday -At '03:30'
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2) -MultipleInstances IgnoreNew -Priority 7
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType S4U -RunLevel Limited
if (-not $PSCmdlet.ShouldProcess($TaskName, $(if ($replace) { 'Replace scheduled task' } else { 'Register scheduled task' }))) { return }
$backup = $null
if ($replace) { $backup = Save-SweepTaskBackup }
$registerArgs = @{
    TaskName = $TaskName; Action = $action; Trigger = $trigger; Settings = $settings; Principal = $principal; ErrorAction = 'Stop'
    Description = 'Writes a stale-artifact report (build output, temp, optional Docker). Report only; deleting is a separate Apply run. See docs/STALE_ARTIFACT_SWEEP.md.'
}
if ($replace) { $registerArgs.Force = $true }
Register-ScheduledTask @registerArgs | Out-Null
$registered = Get-SweepTaskExact
if (-not $registered -or -not (Test-SweepTaskIsOurs -Task $registered)) { throw "Registration of '$TaskName' returned without error but the scheduler does not list the sweep task." }
Write-Output "registered $TaskName (S4U, every 4 weeks, Report mode only)$(if ($backup) { "; previous definition saved to $backup" })"
