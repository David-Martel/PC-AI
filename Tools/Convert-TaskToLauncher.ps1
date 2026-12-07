#Requires -Version 7.0
<#
.SYNOPSIS
Moves scheduled tasks from `conhost.exe --headless <cmd>` to `dtm-task-run.exe -- <cmd>` (or back).

.DESCRIPTION
`conhost.exe --headless` hides a task's window but masks its exit code: LastTaskResult is always
0x0. dtm-task-run keeps the window hidden and exits with the child's real code (see
docs/scheduled-tasks/LAUNCHER.md). This script rewrites the single Exec action of each named task:

    conhost.exe --headless <child command line>
 -> dtm-task-run.exe --name <TaskId> [--timeout N] [--notify-bus] -- <child command line>

<TaskId> is the task's leaf name for a task in the root folder and `Folder\Name` otherwise, so tasks with
the same name in different folders get different status files, logs and bus suppression state. A
conversion whose id maps to the same file stem as a task already behind dtm-task-run is refused.

The child command line is copied into the new action's arguments character for character, and
dtm-task-run hands that text to the child unchanged (CreateProcessW with the raw line, as conhost did),
so quoting is preserved. Triggers, principal, settings and run history are untouched (Set-ScheduledTask
updates in place). Before any
change the task XML is exported to <BackupDir>\pre-launcher__<task>.xml, and afterwards to
after-launcher__<task>.xml.

--timeout defaults to the task's own ExecutionTimeLimit minus 10 s, so the launcher reports a hang as
exit 1460 with a status file and event-log entry instead of Task Scheduler killing it silently
(LastTaskResult 0x41306). Tasks with no limit (daemons, runners) get no --timeout. dtm-task-run refuses
a --timeout above 86400 s with exit 87 and never starts the child (LEARNED_RULES 85), so a task whose
limit is longer than that (Task Scheduler's default is PT72H) also gets no --timeout and keeps relying
on its own limit; an explicit -TimeoutSeconds above 86400 is an error.

.PARAMETER TaskName
Full task names, e.g. '\Bitwarden-Archive-Refresh', '\PowerShell\ProfileLogSync'.

.PARAMETER NotifyBus
Subset of -TaskName whose failures should also be posted to the agent bus.

.PARAMETER TimeoutSeconds
Per-task override: @{ '\Name' = 120 }. 0 disables the launcher timeout for that task.

.PARAMETER Direct
Also convert a task whose action starts a console program directly, for example
`pwsh.exe -NoProfile -WindowStyle Hidden -File x.ps1` or `postgres.exe -D <dir>`. Under Windows Terminal as the
default terminal such a task opens a visible window at every run (-WindowStyle Hidden only hides it after it
appears), and closing the window kills the child with 0xC000013A. The child command line becomes the program
(quoted if it contains a space) followed by the task's argument text unchanged. Without -Direct those tasks are
skipped, as before.

.PARAMETER LauncherPath
Path of dtm-task-run.exe. Defaults to the deployed copy. When that file does not exist, the single launcher
already used by wrapped tasks on this machine is used instead (deployed\task-launcher\<cohort>); the tool
refuses to choose when wrapped tasks use more than one.

.PARAMETER BackupDir
Where XML exports go.

.PARAMETER Revert
Restore each task's action (command, arguments and working directory) from its pre-launcher__ XML
backup instead.

.PARAMETER DryRun
Non-mutating preview: report each new action without changing any task and without creating the backup
directory or writing XML files. The long CLI form `--DryRun` is also accepted. Equivalent to -WhatIf,
exposed under the name the repo's session-script contract requires (AGENTS.md).

.PARAMETER Help
Print this help and exit. The aliases `-h` and `--help` are also accepted.

.EXAMPLE
./Convert-TaskToLauncher.ps1 -TaskName '\LspmuxServer','\Bitwarden-Archive-Refresh' -NotifyBus '\Bitwarden-Archive-Refresh' -DryRun
.EXAMPLE
./Convert-TaskToLauncher.ps1 -TaskName '\KDriveWatchdog','\Codex-Local-Memory-RAG' -Direct -DryRun
.EXAMPLE
./Convert-TaskToLauncher.ps1 -TaskName '\Bitwarden-Archive-Refresh' -Revert -DryRun
#>
[CmdletBinding(SupportsShouldProcess, PositionalBinding = $false)]
param(
    [string[]]$TaskName = @(),
    [string[]]$NotifyBus = @(),
    [hashtable]$TimeoutSeconds = @{},
    [string]$LauncherPath = (Join-Path $env:USERPROFILE '.local\share\pc-ai\deployed\bin\dtm-task-run.exe'),
    [string]$BackupDir = (Join-Path $env:USERPROFILE '.local\state\task-backups'),
    [switch]$Revert,
    [switch]$Direct,
    [switch]$DryRun,
    [Alias('h', '?')]
    [switch]$Help,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# The launcher's own upper bound (Native/DtmTaskRun/Options.cs MaxTimeoutSeconds). A larger --timeout makes
# dtm-task-run exit 87 without starting the child, so the converted task would never run (LEARNED_RULES 85).
$script:MaxLauncherTimeoutSeconds = 86400

# CLI contract (AGENTS.md): -h/--help and -DryRun/--DryRun are handled before anything touches Task
# Scheduler, so help works on a machine where the conversion could not run.
$CliArgs = @($CliArgs | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
if (@($CliArgs) -contains '--help') {
    $Help = $true
    $CliArgs = @($CliArgs | Where-Object { $_ -ne '--help' })
}
if (@($CliArgs) -contains '--DryRun') {
    $DryRun = $true
    $CliArgs = @($CliArgs | Where-Object { $_ -ne '--DryRun' })
}
if (@($CliArgs).Count -gt 0) { throw "Unknown arguments: $($CliArgs -join ' ')" }
if ($Help) {
    $helpMatch = [regex]::Match((Get-Content -LiteralPath $PSCommandPath -Raw), '(?s)<#\s*(.*?)\s*#>')
    if ($helpMatch.Success) { $helpMatch.Groups[1].Value.Trim() } else { Get-Help -Detailed $PSCommandPath }
    return
}
# Every task change and every file write in Invoke-Conversion is ShouldProcess-guarded (New-Item honours
# $WhatIfPreference itself), so forcing $WhatIfPreference makes -DryRun genuinely non-mutating.
if ($DryRun) { $WhatIfPreference = $true }

function Get-TaskBackupName {
    <# Matches the scheduler agent's convention: path separators and spaces become underscores. #>
    param([string]$Path, [string]$Name)
    (($Path.Trim('\') + '\' + $Name).Trim('\')) -replace '[\\ ]', '_'
}

function Get-LauncherTaskId {
    <# The --name for a task: its leaf name in the root folder, else the folder path plus the name. #>
    param([Parameter(Mandatory)][string]$TaskPath, [Parameter(Mandatory)][string]$TaskName)
    $folder = $TaskPath.Trim('\')
    if ($folder) { "$folder\$TaskName" } else { $TaskName }
}

function ConvertTo-LauncherStem {
    <#
    The launcher's file-name rule (Native/DtmTaskRun/Options.cs TaskNames.ToFileStem): characters invalid in a
    Windows file name, and spaces, become '_'. Two ids with the same stem share a status file and a log.
    #>
    param([Parameter(Mandatory)][string]$Name)
    $invalid = [char[]]@([char[]]'<>:"/\|?*' + [char[]](0..31))
    $chars = $Name.Trim().ToCharArray()
    for ($i = 0; $i -lt $chars.Length; $i++) {
        if ($chars[$i] -eq ' ' -or $invalid -contains $chars[$i]) { $chars[$i] = '_' }
    }
    $stem = (-join $chars).Trim('.')
    if ($stem) { $stem } else { '_' }
}

function Get-LauncherIdFromArguments {
    <# The --name value of a dtm-task-run action, read only before the first bare '--'. #>
    param([AllowEmptyString()][string]$Arguments)
    $head = ($Arguments -split '(?:^|\s)--(?:\s|$)', 2)[0]
    if ($head -match '(?i)--name\s+(?:"(?<q>[^"]+)"|(?<b>\S+))') {
        if ($Matches['q']) { $Matches['q'] } else { $Matches['b'] }
    }
}

function ConvertTo-LauncherArguments {
    <#
    Builds the dtm-task-run argument string from a conhost action's argument string.
    Returns $null when the action is not a `conhost.exe --headless ...` wrapper.
    #>
    param(
        [Parameter(Mandatory)][string]$Execute,
        [AllowEmptyString()][string]$Arguments,
        [Parameter(Mandatory)][string]$Name,
        [int]$TimeoutSeconds = 0,
        [switch]$NotifyBus,
        # Also wrap a console program the task starts directly (pwsh.exe -File x.ps1, postgres.exe -D ...).
        [switch]$Direct
    )
    if ($Execute -match '(?i)dtm-task-run(\.exe)?"?$') { return $null }
    $child = $null
    if ($Execute -match '(?i)(^|[\\/])conhost\.exe"?$') {
        if ($Arguments -notmatch '^\s*--headless\s+(?<child>\S.*)$') { return $null }
        $child = $Matches['child']
    }
    elseif ($Direct) {
        # The child line is the program, quoted only if it has a space and is not quoted yet, then the task's
        # own argument text unchanged.
        $program = $Execute.Trim()
        if ($program -match '\s' -and -not $program.StartsWith('"')) { $program = '"' + $program + '"' }
        $child = if ([string]::IsNullOrWhiteSpace($Arguments)) { $program } else { $program + ' ' + $Arguments }
    }
    if ($null -eq $child) { return $null }
    $parts = [System.Collections.Generic.List[string]]::new()
    $parts.Add('--name'); $parts.Add('"' + ($Name -replace '"', '') + '"')
    if ($TimeoutSeconds -gt 0) { $parts.Add('--timeout'); $parts.Add([string]$TimeoutSeconds) }
    if ($NotifyBus) { $parts.Add('--notify-bus') }
    $parts.Add('--')
    ($parts -join ' ') + ' ' + $child
}

function Resolve-LauncherPath {
    <#
    The requested launcher when it exists; otherwise the single launcher the already-wrapped tasks use, so a
    machine whose qualified copy lives under deployed\task-launcher\<cohort> converts onto that same copy.
    Throws when nothing is deployed or when wrapped tasks disagree (no guessing between cohorts).
    #>
    param([Parameter(Mandatory)][string]$Requested, [AllowEmptyCollection()][string[]]$InUse = @())
    if (Test-Path -LiteralPath $Requested -PathType Leaf) { return $Requested }
    $paths = @($InUse | Where-Object { $_ } | ForEach-Object { $_.Trim().Trim('"') } |
            Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Sort-Object -Unique)
    if ($paths.Count -eq 1) { return $paths[0] }
    if ($paths.Count -gt 1) { throw "Launcher not found: $Requested, and wrapped tasks use more than one launcher ($($paths -join '; ')); pass -LauncherPath" }
    throw "Launcher not found: $Requested (deploy it first)"
}

function Get-DefaultTimeoutSeconds {
    <#
    ExecutionTimeLimit minus 10 s. 0 (no launcher timeout) when the task has no finite limit, and also when
    the result would exceed the launcher's 86400 s maximum: that task keeps relying on Task Scheduler's own
    limit rather than getting a --timeout that dtm-task-run rejects.
    #>
    param([string]$ExecutionTimeLimit)
    if ([string]::IsNullOrWhiteSpace($ExecutionTimeLimit)) { return 0 }
    $span = [System.Xml.XmlConvert]::ToTimeSpan($ExecutionTimeLimit)
    if ($span -le [TimeSpan]::Zero) { return 0 }
    $seconds = [math]::Max(1, $span.TotalSeconds - 10)
    if ($seconds -gt $script:MaxLauncherTimeoutSeconds) { return 0 }
    [int]$seconds
}

function Get-BackupExecAction {
    <# Command, Arguments and WorkingDirectory of the single Exec action in an exported task XML file. #>
    param([Parameter(Mandatory)][string]$Path)
    [xml]$old = Get-Content -LiteralPath $Path -Raw
    $ns = [System.Xml.XmlNamespaceManager]::new($old.NameTable)
    $ns.AddNamespace('t', 'http://schemas.microsoft.com/windows/2004/02/mit/task')
    $exec = $old.SelectSingleNode('//t:Actions/t:Exec', $ns)
    if ($null -eq $exec) { throw "No Exec action in $Path" }
    $values = @{}
    foreach ($field in 'Command', 'Arguments', 'WorkingDirectory') {
        $node = $exec.SelectSingleNode("t:$field", $ns)
        $values[$field] = if ($node) { $node.InnerText } else { '' }
    }
    [pscustomobject]$values
}

function Invoke-Conversion {
    [CmdletBinding(SupportsShouldProcess)]
    param()
    if (@($TaskName).Count -eq 0) { throw '-TaskName is required (see -h)' }

    # Ids already in use by tasks behind dtm-task-run (read-only inventory), for the collision check, and the
    # launcher paths those tasks run, for Resolve-LauncherPath.
    $wrapped = @(
        foreach ($t in @(Get-ScheduledTask -ErrorAction SilentlyContinue)) {
            foreach ($a in @($t.Actions)) {
                # ComHandler actions have no Execute property; reading it under strict mode throws.
                if (-not $a.PSObject.Properties['Execute']) { continue }
                if ($a.Execute -match '(?i)dtm-task-run(\.exe)?"?$') {
                    $id = Get-LauncherIdFromArguments ([string]$a.Arguments)
                    if ($id) {
                        $tp = if ($t.TaskPath) { $t.TaskPath } else { '\' }
                        [pscustomobject]@{ Full = ($tp.TrimEnd('\') + '\' + $t.TaskName); Stem = (ConvertTo-LauncherStem $id); Launcher = [string]$a.Execute }
                    }
                }
            }
        }
    )
    if (-not $Revert) {
        # A plain loop: ForEach-Object -MemberName honours -WhatIf and skips the read, and member enumeration
        # on an empty array throws under strict mode.
        $inUse = @(foreach ($w in $wrapped) { $w.Launcher })
        $LauncherPath = Resolve-LauncherPath -Requested $LauncherPath -InUse $inUse
    }
    New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null

    foreach ($full in $TaskName) {
        $path = (Split-Path $full -Parent).Replace('/', '\')
        if (-not $path.EndsWith('\')) { $path += '\' }
        if (-not $path.StartsWith('\')) { $path = '\' + $path }
        $name = Split-Path $full -Leaf
        $task = Get-ScheduledTask -TaskPath $path -TaskName $name -ErrorAction Stop
        $info = Get-ScheduledTaskInfo -TaskPath $task.TaskPath -TaskName $task.TaskName
        $backup = Get-TaskBackupName $task.TaskPath $task.TaskName
        $preFile = Join-Path $BackupDir "pre-launcher__$backup.xml"
        $postFile = Join-Path $BackupDir "after-launcher__$backup.xml"

        if ($Revert) {
            if (-not (Test-Path -LiteralPath $preFile)) { throw "No backup to restore for $full ($preFile)" }
            $exec = Get-BackupExecAction -Path $preFile
            if ($PSCmdlet.ShouldProcess($full, "restore action from $preFile ($($exec.Command) $($exec.Arguments))")) {
                # The forward conversion keeps WorkingDirectory, so the rollback must restore it too; a task that
                # resolves relative paths against it would otherwise come back broken.
                $actionArgs = @{ Execute = $exec.Command }
                if ($exec.Arguments) { $actionArgs.Argument = $exec.Arguments }
                if ($exec.WorkingDirectory) { $actionArgs.WorkingDirectory = $exec.WorkingDirectory }
                $restore = New-ScheduledTaskAction @actionArgs
                Set-ScheduledTask -TaskPath $task.TaskPath -TaskName $task.TaskName -Action $restore | Out-Null
            }
            continue
        }

        $actions = @($task.Actions)
        if ($actions.Count -ne 1) { Write-Warning "$full has $($actions.Count) actions; skipped"; continue }
        $limit = if ($task.Settings.ExecutionTimeLimit) { [string]$task.Settings.ExecutionTimeLimit } else { '' }
        $timeout = if ($TimeoutSeconds.ContainsKey($full)) { [int]$TimeoutSeconds[$full] } else { Get-DefaultTimeoutSeconds $limit }
        if ($timeout -lt 0 -or $timeout -gt $script:MaxLauncherTimeoutSeconds) {
            throw "-TimeoutSeconds for $full is $timeout; dtm-task-run accepts 0..$($script:MaxLauncherTimeoutSeconds)"
        }
        $taskId = Get-LauncherTaskId -TaskPath $task.TaskPath -TaskName $task.TaskName
        $newArgs = ConvertTo-LauncherArguments -Execute $actions[0].Execute -Arguments $actions[0].Arguments -Name $taskId `
            -TimeoutSeconds $timeout -NotifyBus:($NotifyBus -contains $full) -Direct:$Direct
        if ($null -eq $newArgs) {
            $why = if ($Direct) { 'already runs dtm-task-run' } else { 'is not a conhost --headless wrapper (use -Direct for a console program started directly)' }
            Write-Warning "$full $why; skipped"; continue
        }

        # Two tasks whose ids share a file stem would overwrite each other's status and log and share
        # notification suppression, so refuse the conversion rather than create that collision.
        $stem = ConvertTo-LauncherStem $taskId
        $clash = @($wrapped | Where-Object { $_.Full -ne $full -and $_.Stem -eq $stem })
        if ($clash.Count -gt 0) {
            Write-Warning "$full would share the launcher id stem '$stem' with $($clash[0].Full); skipped"
            continue
        }

        $row = [pscustomobject]@{
            Task = $full; BeforeResult = ('0x{0:X}' -f [uint32]$info.LastTaskResult); TimeoutSeconds = $timeout
            NotifyBus = [bool]($NotifyBus -contains $full); NewArguments = $newArgs
        }
        if ($PSCmdlet.ShouldProcess($full, "wrap with dtm-task-run ($newArgs)")) {
            Export-ScheduledTask -TaskPath $task.TaskPath -TaskName $task.TaskName | Set-Content -LiteralPath $preFile -Encoding utf8
            $new = New-ScheduledTaskAction -Execute $LauncherPath -Argument $newArgs
            if ($actions[0].WorkingDirectory) { $new.WorkingDirectory = $actions[0].WorkingDirectory }
            Set-ScheduledTask -TaskPath $task.TaskPath -TaskName $task.TaskName -Action $new | Out-Null
            Export-ScheduledTask -TaskPath $task.TaskPath -TaskName $task.TaskName | Set-Content -LiteralPath $postFile -Encoding utf8
        }
        $row
    }
}

# Dot-sourcing (for the Pester tests) defines the functions without running the conversion.
if ($MyInvocation.InvocationName -ne '.') { Invoke-Conversion -WhatIf:$WhatIfPreference }
