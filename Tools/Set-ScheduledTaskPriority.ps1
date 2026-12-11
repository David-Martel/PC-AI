#Requires -Version 7.0
<#
.SYNOPSIS
Applies (or reverts) the scheduled-task priority policy in Config/scheduled-tasks/priority-policy.json.

.DESCRIPTION
Task Scheduler's default priority is 7, which Windows maps to BELOW_NORMAL. On a host kept busy by other agents, a
BelowNormal task is starved: in a task-shaped script measured under load, p50 was 2,071 ms and the slowest run 36.8 s at
BelowNormal against 775 ms and 6.0 s at Normal (docs/scheduled-tasks/PRIORITY.md). Time-sensitive watchdogs therefore run at
priority 6 (Normal); bulk tasks keep 7.

The tool changes Settings.Priority on tasks named in the policy and updates their settings in place. Apply and Revert
use the latest task settings, stop if they detect a concurrent priority change, and read the priority back after writing.
Before a task's first change its XML is exported to
<BackupDir>\pre-priority__<identity-hash>.xml. The first backup is bound to the local host and full task path.
-Revert restores the priority recorded in that backup.

Default is a preview: nothing changes without -Apply or -Revert. A task named in the policy that does not exist on this host
is reported and skipped (the policy is fleet-wide; hosts differ).

.PARAMETER PolicyPath  Policy file. Default: Config/scheduled-tasks/priority-policy.json.
.PARAMETER BackupDir   Where task XML backups go. Default: ~\.local\state\task-backups.
.PARAMETER Apply       Make the changes.
.PARAMETER Revert      Restore the priority recorded in each task's first bound pre-priority backup.
.PARAMETER DryRun      Same as the default preview; accepted for the repo CLI contract. The long form --DryRun is also accepted.
.PARAMETER Help        Print this help. -h and --help are also accepted.

.EXAMPLE
.\Tools\Set-ScheduledTaskPriority.ps1               # preview
.\Tools\Set-ScheduledTaskPriority.ps1 -Apply        # apply with backups
.\Tools\Set-ScheduledTaskPriority.ps1 -Revert       # undo from the backups
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$PolicyPath = (Join-Path (Split-Path -Parent $PSScriptRoot) 'Config/scheduled-tasks/priority-policy.json'),
    [string]$BackupDir = (Join-Path $HOME '.local/state/task-backups'),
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
    if ($entry.path -isnot [string] -or $entry.path -notmatch '^\\(?:[^\\/*?]+\\)*$' -or
        $entry.name -isnot [string] -or [string]::IsNullOrWhiteSpace($entry.name) -or $entry.name -match '[\\/*?]') {
        throw 'Each policy entry needs an exact task name and absolute task folder with trailing backslash.'
    }
    # ConvertFrom-Json yields Int64 for JSON integers, so test for either integer type.
    if ($entry.priority -isnot [int] -and $entry.priority -isnot [long]) { throw "Invalid priority for $($entry.name): $($entry.priority) (an integer 0 to 10)" }
    if ($entry.priority -lt 0 -or $entry.priority -gt 10) { throw "Invalid priority for $($entry.name): $($entry.priority) (0 to 10)" }
    if ([string]::IsNullOrWhiteSpace($entry.reason)) { throw "Policy entry $($entry.name) has no reason" }
}

function Get-TaskBackupKey([string]$TaskIdentity) {
    $identity = "$([Environment]::MachineName)`0$TaskIdentity".ToUpperInvariant()
    $bytes = [Text.Encoding]::UTF8.GetBytes($identity)
    $sha256 = [Security.Cryptography.SHA256]::Create()
    try { [BitConverter]::ToString($sha256.ComputeHash($bytes)).Replace('-', '').ToLowerInvariant() }
    finally { $sha256.Dispose() }
}

function Get-TaskXmlPriority([xml]$Document) {
    $namespace = [Xml.XmlNamespaceManager]::new($Document.NameTable)
    $namespace.AddNamespace('task', 'http://schemas.microsoft.com/windows/2004/02/mit/task')
    if (-not $Document.SelectSingleNode('/task:Task', $namespace)) { throw 'Backup XML is not a scheduled task definition.' }
    $settings = $Document.SelectNodes('/task:Task/task:Settings', $namespace)
    $values = $Document.SelectNodes('/task:Task/task:Settings/task:Priority', $namespace)
    if ($settings.Count -gt 1 -or $values.Count -gt 1) { throw 'Backup XML has duplicate task settings or priority.' }
    # Export-ScheduledTask can omit the default priority.
    if ($values.Count -eq 0) { return 7 }
    $priority = 0
    if (-not [int]::TryParse($values[0].InnerText, [ref]$priority) -or $priority -lt 0 -or $priority -gt 10) {
        throw 'Backup XML priority must be an integer from 0 through 10.'
    }
    $priority
}

function Read-TaskBackupPriority([string]$Path, [string]$Key) {
    $document = [xml]::new()
    $reader = [Xml.XmlReader]::Create($Path)
    try { $document.Load($reader) } finally { $reader.Dispose() }
    $markers = $document.SelectNodes('/processing-instruction("pcai-priority-backup")')
    if ($markers.Count -ne 1 -or $markers[0].Value -cne "v1 $Key") {
        throw "Scheduled task backup identity does not match the task and host: $Path"
    }
    Get-TaskXmlPriority $document
}

function New-TaskBackupDocument([string]$Key, [object]$Task, [int]$CurrentPriority) {
    $exports = @(Export-ScheduledTask -InputObject $Task)
    if ($exports.Count -ne 1) { throw 'Expected one XML export for the selected task.' }
    $document = [xml]$exports[0]
    $exportedPriority = Get-TaskXmlPriority $document
    if ($exportedPriority -ne $CurrentPriority) {
        throw "$($Task.TaskPath)$($Task.TaskName) priority changed before backup from $CurrentPriority to $exportedPriority. Preview the policy again."
    }
    $marker = $document.CreateProcessingInstruction('pcai-priority-backup', "v1 $Key")
    $null = $document.InsertBefore($marker, $document.DocumentElement)
    $document
}

function Save-FirstTaskBackup([string]$Path, [xml]$Document) {
    $null = [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($Path))
    $temporary = $Path + '.' + [guid]::NewGuid().ToString('N') + '.pending'
    $stream = [IO.File]::Open($temporary, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try {
        try {
            $document.Save($stream)
            $stream.Flush($true)
        } finally { $stream.Dispose() }
        [IO.File]::Move($temporary, $Path, $false)
    } finally { [IO.File]::Delete($temporary) }
}

function Get-ExactScheduledTask([string]$TaskPath, [string]$TaskName, [switch]$AllowMissing) {
    $lookupAction = if ($AllowMissing) { 'SilentlyContinue' } else { 'Stop' }
    $resolvedTasks = @(Get-ScheduledTask -TaskPath $TaskPath -TaskName $TaskName -ErrorAction $lookupAction)
    if ($AllowMissing -and $resolvedTasks.Count -eq 0) { return }
    if ($resolvedTasks.Count -ne 1 -or
        -not [string]::Equals($resolvedTasks[0].TaskPath, $TaskPath, [StringComparison]::OrdinalIgnoreCase) -or
        -not [string]::Equals($resolvedTasks[0].TaskName, $TaskName, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Scheduler did not resolve one exact task for $TaskPath$TaskName."
    }
    $resolvedTasks[0]
}

$mode = if ($Apply) { 'apply' } elseif ($Revert) { 'revert' } else { 'preview' }
if ($Apply -or $Revert) {
    $provider = $null
    $drive = $null
    $backupRoot = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($BackupDir, [ref]$provider, [ref]$drive)
    if ($provider.Name -ne 'FileSystem') { throw 'BackupDir must be on the filesystem.' }
}
$rows = foreach ($entry in $policy.tasks) {
    $requestedIdentity = "$($entry.path)$($entry.name)"
    $task = Get-ExactScheduledTask -TaskPath $entry.path -TaskName $entry.name -AllowMissing
    if ($null -eq $task) { [pscustomobject]@{ Task = $requestedIdentity; Current = $null; Target = $entry.priority; Action = 'skipped: not on this host' }; continue }
    $identity = "$($task.TaskPath)$($task.TaskName)"
    $current = [int]$task.Settings.Priority
    if (-not $Revert -and $current -eq $entry.priority) { [pscustomobject]@{ Task = $requestedIdentity; Current = $current; Target = $entry.priority; Action = 'unchanged' }; continue }
    if (-not ($Apply -or $Revert)) { [pscustomobject]@{ Task = $requestedIdentity; Current = $current; Target = $entry.priority; Action = 'would change' }; continue }

    $key = Get-TaskBackupKey $identity
    $backup = Join-Path $backupRoot "pre-priority__$key.xml"
    $hasBackup = Test-Path -LiteralPath $backup
    $legacyStem = $identity -replace '[^A-Za-z0-9._-]', '_'
    if (-not $hasBackup -and (Test-Path -LiteralPath (Join-Path $backupRoot "pre-priority__$legacyStem.xml"))) {
        throw "An unbound legacy backup for $identity needs separate review before changing the task. The file was preserved."
    }
    if ($Revert -and -not $hasBackup) { [pscustomobject]@{ Task = $requestedIdentity; Current = $current; Target = $null; Action = 'skipped: no backup' }; continue }

    $target = [int]$entry.priority
    $action = 'changed'
    $firstBackup = $null
    if ($hasBackup) {
        $recorded = Read-TaskBackupPriority $backup $key
        if ($Revert) {
            $target = $recorded
            $action = 'reverted'
        }
    } else {
        $firstBackup = New-TaskBackupDocument -Key $key -Task $task -CurrentPriority $current
    }
    if ($target -eq $current) { [pscustomobject]@{ Task = $requestedIdentity; Current = $current; Target = $target; Action = 'unchanged' }; continue }

    $latestTask = Get-ExactScheduledTask -TaskPath $task.TaskPath -TaskName $task.TaskName
    $latestPriority = [int]$latestTask.Settings.Priority
    if ($latestPriority -ne $current) {
        throw "$requestedIdentity priority changed before $mode from $current to $latestPriority. Preview the policy again."
    }
    if ($null -ne $firstBackup) { Save-FirstTaskBackup -Path $backup -Document $firstBackup }
    $settings = $latestTask.Settings
    $settings.Priority = $target
    Set-ScheduledTask -TaskPath $latestTask.TaskPath -TaskName $latestTask.TaskName -Settings $settings | Out-Null
    $after = [int](Get-ExactScheduledTask -TaskPath $latestTask.TaskPath -TaskName $latestTask.TaskName).Settings.Priority
    if ($after -ne $target) {
        throw "Set-ScheduledTask reported success but $requestedIdentity is at priority $after, expected $target."
    }
    [pscustomobject]@{ Task = $requestedIdentity; Current = $current; Target = $target; Action = $action }
}
"mode: $mode ($PolicyPath)"
$rows
