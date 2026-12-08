#Requires -Version 7.0
<#
.SYNOPSIS
Applies (or reverts) the scheduled-task priority policy in Config/scheduled-tasks/priority-policy.json.

.DESCRIPTION
Task Scheduler's default priority is 7, which Windows maps to BELOW_NORMAL. On a host kept busy by other agents, a
BelowNormal task is starved: in a task-shaped script measured under load, p50 was 2,071 ms and the slowest run 36.8 s at
BelowNormal against 775 ms and 6.0 s at Normal (docs/scheduled-tasks/PRIORITY.md). Time-sensitive watchdogs therefore run at
priority 6 (Normal); bulk tasks keep 7.

The tool changes ONLY Settings.Priority of the tasks named in the policy. Triggers, principal, actions, time limits and run
history are untouched (Set-ScheduledTask updates in place). Before any change the task XML is exported to
<BackupDir>\pre-priority__<task>.xml; -Revert sets each task back to the priority recorded in its newest backup.

Default is a preview: nothing changes without -Apply or -Revert. A task named in the policy that does not exist on this host
is reported and skipped (the policy is fleet-wide; hosts differ).

.PARAMETER PolicyPath  Policy file. Default: Config/scheduled-tasks/priority-policy.json.
.PARAMETER BackupDir   Where task XML backups go. Default: ~\.local\state\task-backups.
.PARAMETER Apply       Make the changes.
.PARAMETER Revert      Restore the priority recorded in each task's newest pre-priority backup.
.PARAMETER DryRun      Same as the default preview; accepted for the repo CLI contract. The long form --DryRun is also accepted.
.PARAMETER Help        Print this help. -h and --help are also accepted.

.EXAMPLE
.\Tools\Set-ScheduledTaskPriority.ps1               # preview
.\Tools\Set-ScheduledTaskPriority.ps1 -Apply        # apply with backups
.\Tools\Set-ScheduledTaskPriority.ps1 -Revert       # undo from the backups
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$PolicyPath = (Join-Path (Split-Path -Parent $PSScriptRoot) 'Config\scheduled-tasks\priority-policy.json'),
    [string]$BackupDir = (Join-Path $env:USERPROFILE '.local\state\task-backups'),
    [switch]$Apply,
    [switch]$Revert,
    [switch]$DryRun,
    [Alias('h', '?')]
    [switch]$Help,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$CliArgs = @($CliArgs | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
if (@($CliArgs) -contains '--help') { $Help = $true; $CliArgs = @($CliArgs | Where-Object { $_ -ne '--help' }) }
if (@($CliArgs) -contains '--DryRun') { $DryRun = $true; $CliArgs = @($CliArgs | Where-Object { $_ -ne '--DryRun' }) }
if (@($CliArgs).Count -gt 0) { throw "Unknown arguments: $($CliArgs -join ' ')" }
if ($Help) {
    $m = [regex]::Match((Get-Content -LiteralPath $PSCommandPath -Raw), '(?s)<#\s*(.*?)\s*#>')
    if ($m.Success) { $m.Groups[1].Value.Trim() } else { Get-Help -Detailed $PSCommandPath }
    return
}
if ($Apply -and $Revert) { throw '-Apply and -Revert are mutually exclusive.' }
if ($DryRun) { $Apply = $false; $Revert = $false }

if (-not (Test-Path -LiteralPath $PolicyPath -PathType Leaf)) { throw "Policy not found: $PolicyPath" }
$policy = Get-Content -LiteralPath $PolicyPath -Raw | ConvertFrom-Json
if ($policy.schemaVersion -ne 1) { throw "Unsupported policy schemaVersion: $($policy.schemaVersion)" }
foreach ($entry in $policy.tasks) {
    # ConvertFrom-Json yields Int64 for JSON integers, so test for either integer type.
    if ($entry.priority -isnot [int] -and $entry.priority -isnot [long]) { throw "Invalid priority for $($entry.name): $($entry.priority) (an integer 0 to 10)" }
    if ($entry.priority -lt 0 -or $entry.priority -gt 10) { throw "Invalid priority for $($entry.name): $($entry.priority) (0 to 10)" }
    if ([string]::IsNullOrWhiteSpace($entry.reason)) { throw "Policy entry $($entry.name) has no reason" }
}

function Get-BackupFile([string]$Name) {
    $stem = ($Name -replace '[^A-Za-z0-9._-]', '_')
    Join-Path $BackupDir "pre-priority__$stem.xml"
}

$mode = if ($Apply) { 'apply' } elseif ($Revert) { 'revert' } else { 'preview' }
$rows = foreach ($entry in $policy.tasks) {
    $task = Get-ScheduledTask -TaskPath $entry.path -TaskName $entry.name -ErrorAction SilentlyContinue
    if (-not $task) { [pscustomobject]@{ Task = "$($entry.path)$($entry.name)"; Current = $null; Target = $entry.priority; Action = 'skipped: not on this host' }; continue }
    $current = [int]$task.Settings.Priority
    $backup = Get-BackupFile "$($entry.path)$($entry.name)"
    if ($Revert) {
        if (-not (Test-Path -LiteralPath $backup -PathType Leaf)) { [pscustomobject]@{ Task = "$($entry.path)$($entry.name)"; Current = $current; Target = $null; Action = 'skipped: no backup' }; continue }
        # Export-ScheduledTask omits <Priority> when it is the default, 7, so a missing element means 7.
        $backupSettings = ([xml](Get-Content -LiteralPath $backup -Raw)).Task.Settings
        $recorded = if ($backupSettings.PSObject.Properties['Priority']) { [int]$backupSettings.Priority } else { 7 }
        if ($recorded -eq $current) { [pscustomobject]@{ Task = "$($entry.path)$($entry.name)"; Current = $current; Target = $recorded; Action = 'unchanged' }; continue }
        $settings = $task.Settings; $settings.Priority = $recorded
        Set-ScheduledTask -TaskPath $entry.path -TaskName $entry.name -Settings $settings | Out-Null
        [pscustomobject]@{ Task = "$($entry.path)$($entry.name)"; Current = $current; Target = $recorded; Action = 'reverted' }
        continue
    }
    if ($current -eq $entry.priority) { [pscustomobject]@{ Task = "$($entry.path)$($entry.name)"; Current = $current; Target = $entry.priority; Action = 'unchanged' }; continue }
    if (-not $Apply) { [pscustomobject]@{ Task = "$($entry.path)$($entry.name)"; Current = $current; Target = $entry.priority; Action = 'would change' }; continue }
    [void](New-Item -ItemType Directory -Path $BackupDir -Force)
    # Keep the FIRST backup: it records the original priority, which a second Apply must not overwrite.
    if (-not (Test-Path -LiteralPath $backup -PathType Leaf)) { Export-ScheduledTask -TaskPath $entry.path -TaskName $entry.name | Set-Content -LiteralPath $backup -Encoding utf8NoBOM }
    $settings = $task.Settings; $settings.Priority = [int]$entry.priority
    Set-ScheduledTask -TaskPath $entry.path -TaskName $entry.name -Settings $settings | Out-Null
    $after = [int](Get-ScheduledTask -TaskPath $entry.path -TaskName $entry.name).Settings.Priority
    if ($after -ne $entry.priority) { throw "Set-ScheduledTask reported success but $($entry.path)$($entry.name) is at priority $after, not $($entry.priority)." }
    [pscustomobject]@{ Task = "$($entry.path)$($entry.name)"; Current = $current; Target = $entry.priority; Action = 'changed' }
}
"mode: $mode ($PolicyPath)"
$rows
