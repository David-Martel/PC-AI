<#
.SYNOPSIS
    Registers one long-lived, shared MCP server (streamable HTTP on 127.0.0.1) as a supervised S4U scheduled task.
.DESCRIPTION
    Every agent session used to start its own stdio copy of each MCP server: on dtm-p1gen9 (2026-12-11) that was 21
    memory-mcp-rs and 8 google-workspace-mcp processes. Those copies share one SQLite store or one OAuth token, so
    they contend for the same lock or refresh the same token concurrently. They also lose their warm caches and leave
    orphans behind. This script runs ONE instance per server instead, which every session reaches over HTTP.
    docs/scheduled-tasks/SHARED_MCP.md has the design, the per-server commands and the client switch.

    The task 'SharedMcp-<Name>':
    - runs as the owner with LogonType S4U, so it needs no desktop and no signed-in session, and it shows no window.
      The server needs the owner's profile (token files, the memory store). Where S4U is refused (no "Log on as a
      batch job" right), it falls back to an Interactive task, with a warning.
    - starts through PC-AI's windowless launcher dtm-task-run (docs/scheduled-tasks/LAUNCHER.md) with no
      --timeout. The launcher holds the server in a kill-on-close job (no orphans) and writes the server's stderr
      to %LOCALAPPDATA%\dtm-tasks\logs\SharedMcp-<Name>.log, which rolls over at 256 KB.
    - is supervised by Task Scheduler itself: a 1-minute repetition trigger with MultipleInstances IgnoreNew
      starts a new instance within about a minute after the server exits, and does nothing while it runs. There are
      also triggers at startup and at logon.
    - has no execution time limit (the 72 h default would kill the service) and keeps running on battery.

    The server's own arguments carry its bind, port and token FILE path; this script never sees a token value.
    Rollback: before an existing definition is replaced or removed, it is exported to
    ~\.local\state\task-backups\pre-register__SharedMcp-<Name>-<guid>.xml and read back. A failed backup stops the
    script before the running service is touched. After the old instance stops, any listener still on the port is
    refused, even one running the same binary. The health check accepts only a listener whose parent is this task's
    own dtm-task-run.
.PARAMETER Name
    Short service id, for example memory_mcp_rs. The task is 'SharedMcp-<Name>'.
.PARAMETER Executable
    Absolute path of the server binary. Use a versioned copy, not a path that stdio sessions hold open.
.PARAMETER ServerArgs
    Arguments for the server, e.g. --stream --bind 127.0.0.1 --port 8411 --auth-token-file <file>.
.PARAMETER Port
    The loopback port the server binds; checked for a foreign listener before registering.
.PARAMETER HealthPath
    HTTP path polled after the start, e.g. /health. Empty skips the check.
.PARAMETER LauncherPath
    dtm-task-run.exe; defaults to deployed\bin, else the newest deployed\task-launcher cohort.
.PARAMETER Unregister
    Stop and remove the task instead of creating it.
.PARAMETER NoStart
    Register without starting the task.
.PARAMETER DryRun
    Print what would be registered or removed. Contacts neither Task Scheduler nor the filesystem.
.PARAMETER Help
    Print usage and exit (-h, --help). -Name is validated only after this, so help needs no arguments.
#>
[CmdletBinding()]
param(
    [string]$Name,
    [string]$Executable,
    [string[]]$ServerArgs = @(),
    [ValidateRange(0, 65535)][int]$Port = 0,
    [string]$HealthPath = '/health',
    [string]$LauncherPath,
    [switch]$Unregister,
    [switch]$NoStart,
    [Alias('-DryRun')][switch]$DryRun,
    [Alias('h', '-help', '?')][switch]$Help
)

function Resolve-SharedMcpLauncher {
    param([string]$DeployedRoot = (Join-Path $env:USERPROFILE '.local\share\pc-ai\deployed'))
    $bin = Join-Path $DeployedRoot 'bin\dtm-task-run.exe'
    if (Test-Path -LiteralPath $bin -PathType Leaf) { return $bin }
    $cohort = Get-ChildItem -Path (Join-Path $DeployedRoot 'task-launcher') -Recurse -Filter 'dtm-task-run.exe' -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($cohort) { return $cohort.FullName }
    return $null
}

function ConvertTo-SharedMcpArgumentString {
    <#
    .SYNOPSIS
        Joins server arguments into one command line; quotes those with whitespace, refuses embedded quotes.
    .DESCRIPTION
        dtm-task-run passes everything after its bare '--' to CreateProcess unchanged, so this string is exactly what
        the server's argv parser sees. A double quote inside an argument would need CRT escaping that is easy to get
        wrong, and no server flag needs one, so it is refused rather than guessed.
    #>
    param([AllowEmptyCollection()][string[]]$Arguments = @())
    $parts = foreach ($a in $Arguments) {
        if ($a.Contains('"')) { throw "Server argument contains a double quote, which is not supported: $a" }
        if ($a -eq '' -or $a -match '\s') { '"' + $a + '"' } else { $a }
    }
    return ($parts -join ' ')
}

function Get-SharedMcpTaskAction {
    param(
        [Parameter(Mandatory)][string]$TaskName,
        [Parameter(Mandatory)][string]$LauncherPath,
        [Parameter(Mandatory)][string]$Executable,
        [AllowEmptyCollection()][string[]]$ServerArgs = @()
    )
    $child = '"' + $Executable + '"'
    $rest = ConvertTo-SharedMcpArgumentString -Arguments $ServerArgs
    if ($rest) { $child += ' ' + $rest }
    # No --timeout: this is a service, and the launcher's timeout would kill it.
    [pscustomobject]@{ Execute = $LauncherPath; Argument = "--name `"$TaskName`" -- $child" }
}

function Get-SharedMcpTaskDefinition {
    <#
    .SYNOPSIS
        Builds the action, triggers, settings and principal without touching Task Scheduler.
    .DESCRIPTION
        Triggers:
        - Once at -StartBoundary, repeating every minute for ever. This is the supervisor: with IgnoreNew a tick
          does nothing while the server runs, and restarts it within a minute after it exits.
        - At logon (+30 s), and for S4U at startup (+1 min), so a reboot does not wait for the first tick.
        Settings: no execution time limit (PT0S), battery-proof, StartWhenAvailable, priority 4 (normal).
    #>
    param(
        [Parameter(Mandatory)][string]$UserId,
        [Parameter(Mandatory)]$Spec,
        [Parameter(Mandatory)][string]$WorkingDirectory,
        [ValidateSet('S4U', 'Interactive')][string]$LogonType = 'S4U',
        [datetime]$StartBoundary = (Get-Date)
    )
    $action = New-ScheduledTaskAction -Execute $Spec.Execute -Argument $Spec.Argument -WorkingDirectory $WorkingDirectory
    $tick = New-ScheduledTaskTrigger -Once -At $StartBoundary -RepetitionInterval (New-TimeSpan -Minutes 1)
    $logon = New-ScheduledTaskTrigger -AtLogOn -User $UserId
    $logon.Delay = 'PT30S'
    $triggers = @($tick, $logon)
    if ($LogonType -eq 'S4U') {
        $boot = New-ScheduledTaskTrigger -AtStartup
        $boot.Delay = 'PT1M'
        $triggers += $boot
    }
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
        -DontStopOnIdleEnd -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew `
        -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -Priority 4
    $principal = New-ScheduledTaskPrincipal -UserId $UserId -LogonType $LogonType -RunLevel Limited
    [pscustomobject]@{ Action = $action; Triggers = $triggers; Settings = $settings; Principal = $principal }
}

function Get-PortListener {
    <# Returns the PIDs listening on <Port> (any local address). #>
    param([Parameter(Mandatory)][int]$Port)
    @(Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique)
}

function Test-SharedMcpListenerOwner {
    <#
    .SYNOPSIS
        True when the process listening on the port was started by this task's dtm-task-run, running <Executable>.
    .DESCRIPTION
        Several services share one binary (one google-workspace-mcp per account), and a manual copy can run from the
        same path. The executable path alone therefore proves nothing, so the check walks to the parent process and
        requires the task's own launcher command line: --name "SharedMcp-<Name>" -- "<Executable>". The executable
        part matters during an upgrade: an instance of this task still running the previous binary is not the new
        service.
    #>
    param([Parameter(Mandatory)][int]$ProcessId, [Parameter(Mandatory)][string]$TaskName, [Parameter(Mandatory)][string]$Executable)
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$ProcessId" -ErrorAction SilentlyContinue
    if (-not $proc) { return $false }
    $parent = Get-CimInstance Win32_Process -Filter "ProcessId=$($proc.ParentProcessId)" -ErrorAction SilentlyContinue
    return [bool]($parent -and $parent.Name -eq 'dtm-task-run.exe' -and $parent.CommandLine -and
        $parent.CommandLine.Contains("--name `"$TaskName`" -- `"$Executable`""))
}

function Save-SharedMcpTaskBackup {
    <#
    .SYNOPSIS
        Exports the existing task and verifies the copy on disk before anything changes it. Throws on any failure.
    #>
    param(
        [Parameter(Mandatory)][string]$TaskName,
        [string]$Directory = (Join-Path $env:USERPROFILE '.local\state\task-backups')
    )
    $exported = Export-ScheduledTask -TaskName $TaskName -TaskPath '\' -ErrorAction Stop
    if ($exported -isnot [string] -or [string]::IsNullOrWhiteSpace($exported)) { throw "Export of '$TaskName' was empty." }
    $xml = [xml]$exported
    $ns = [Xml.XmlNamespaceManager]::new($xml.NameTable)
    $ns.AddNamespace('task', 'http://schemas.microsoft.com/windows/2004/02/mit/task')
    if (-not $xml.SelectSingleNode('/task:Task/task:Actions/*', $ns)) { throw "Export of '$TaskName' is not a task definition." }
    if (-not (Test-Path -LiteralPath $Directory -PathType Container)) {
        New-Item -ItemType Directory -Path $Directory -ErrorAction Stop | Out-Null
    }
    $path = Join-Path $Directory ("pre-register__{0}-{1}.xml" -f $TaskName, [Guid]::NewGuid().ToString('N'))
    [IO.File]::WriteAllText($path, $exported, [Text.UTF8Encoding]::new($false))
    if ([IO.File]::ReadAllText($path) -cne $exported) { throw "Backup readback of '$TaskName' did not match the export." }
    return $path
}

function Invoke-SharedMcpRegistration {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_.-]+$')][string]$Name,
        [string]$Executable,
        [string[]]$ServerArgs = @(),
        [int]$Port = 0,
        [string]$HealthPath = '/health',
        [string]$LauncherPath,
        [switch]$Unregister,
        [switch]$NoStart,
        [switch]$DryRun,
        [string]$BackupDirectory = (Join-Path $env:USERPROFILE '.local\state\task-backups'),
        [int]$HealthTimeoutSeconds = 30
    )
    $taskName = "SharedMcp-$Name"

    if ($DryRun) {
        # Reads nothing from Task Scheduler and writes nothing anywhere.
        if ($Unregister) {
            Write-Output "Would back up and remove scheduled task '$taskName'."
        } else {
            $launcher = if ($LauncherPath) { $LauncherPath } else { '<dtm-task-run.exe>' }
            $spec = Get-SharedMcpTaskAction -TaskName $taskName -LauncherPath $launcher -Executable $Executable -ServerArgs $ServerArgs
            Write-Output "Would register scheduled task '$taskName' (S4U, 1-minute IgnoreNew supervision, no time limit): $($spec.Execute) $($spec.Argument)"
            if ($Port -gt 0) {
                $ready = if ($HealthPath) { "for 200 from http://127.0.0.1:$Port$HealthPath" } else { "for this task's own listener on port $Port" }
                Write-Output "Would require port $Port to be free after stopping this task, then wait $ready"
            }
        }
        return
    }

    $existing = Get-ScheduledTask -TaskName $taskName -TaskPath '\' -ErrorAction SilentlyContinue
    if ($Unregister) {
        if (-not $existing) { Write-Host "Scheduled task '$taskName' not found." -ForegroundColor Yellow; return }
        $backup = Save-SharedMcpTaskBackup -TaskName $taskName -Directory $BackupDirectory
        Write-Host "Verified task backup: $backup"
        Stop-ScheduledTask -TaskName $taskName -TaskPath '\' -ErrorAction SilentlyContinue
        Unregister-ScheduledTask -TaskName $taskName -TaskPath '\' -Confirm:$false -ErrorAction Stop
        Write-Host "Scheduled task '$taskName' stopped and removed. Restore: Register-ScheduledTask -TaskName '$taskName' -Xml (Get-Content -Raw '$backup')" -ForegroundColor Green
        return
    }

    if (-not $Executable -or -not [IO.Path]::IsPathRooted($Executable) -or -not (Test-Path -LiteralPath $Executable -PathType Leaf)) {
        throw "Server executable must be an existing absolute path: '$Executable'"
    }
    $launcher = if ($LauncherPath) { $LauncherPath } else { Resolve-SharedMcpLauncher }
    if (-not $launcher -or -not (Test-Path -LiteralPath $launcher -PathType Leaf)) {
        throw 'dtm-task-run is not deployed; a shared service needs it for hidden start, job containment and logs (docs/scheduled-tasks/LAUNCHER.md).'
    }

    # Validate and build everything before the running service is touched: a bad -ServerArgs must fail here, not
    # after the old task has been disabled and stopped.
    $spec = Get-SharedMcpTaskAction -TaskName $taskName -LauncherPath $launcher -Executable $Executable -ServerArgs $ServerArgs
    $userId = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    $workDir = Split-Path -Parent $Executable
    $description = "Shared MCP server '$Name' (streamable HTTP, loopback) for every agent session. Supervised by a 1-minute IgnoreNew tick. Registered by PC-AI Register-SharedMcpServiceTask.ps1; see docs/scheduled-tasks/SHARED_MCP.md."
    $mode = 'S4U'

    if ($existing) {
        # Back up first; a failed backup stops here, before the running service is touched.
        $backup = Save-SharedMcpTaskBackup -TaskName $taskName -Directory $BackupDirectory
        Write-Host "Verified task backup: $backup"
    }
    $disabledOld = $false
    try {
        if ($existing) {
            # Disable first: otherwise the old definition's 1-minute repetition tick can relaunch the old binary
            # between the stop and the re-registration, and IgnoreNew then drops the new start (seen 2026-12-11).
            Disable-ScheduledTask -TaskName $taskName -TaskPath '\' -ErrorAction Stop | Out-Null
            $disabledOld = $true
            # The launcher's kill-on-close job ends the server; give the socket a moment to close.
            Stop-ScheduledTask -TaskName $taskName -TaskPath '\' -ErrorAction Stop
            $until = (Get-Date).AddSeconds(10)
            while ($Port -gt 0 -and (Get-Date) -lt $until -and (Get-PortListener -Port $Port)) { Start-Sleep -Milliseconds 250 }
        }
        if ($Port -gt 0) {
            # Our own task is stopped by now, so anything still listening belongs to someone else, even if it runs
            # the same binary (another account's instance, or a manual copy).
            $held = Get-PortListener -Port $Port
            if ($held) { throw "Port $Port is in use by PID $($held -join ', '), which is not this task's running instance; choose another port." }
        }
        $def = Get-SharedMcpTaskDefinition -UserId $userId -Spec $spec -WorkingDirectory $workDir -LogonType S4U
        try {
            Register-ScheduledTask -TaskName $taskName -TaskPath '\' -Action $def.Action -Trigger $def.Triggers -Settings $def.Settings -Principal $def.Principal `
                -Description $description -Force -ErrorAction Stop | Out-Null
        } catch {
            $reason = $_.Exception.Message.Trim()
            Write-Warning "S4U registration was refused ($reason). Registering an Interactive task, which runs only while $userId is signed in."
            $def = Get-SharedMcpTaskDefinition -UserId $userId -Spec $spec -WorkingDirectory $workDir -LogonType Interactive
            Register-ScheduledTask -TaskName $taskName -TaskPath '\' -Action $def.Action -Trigger $def.Triggers -Settings $def.Settings -Principal $def.Principal `
                -Description $description -Force -ErrorAction Stop | Out-Null
            $mode = "Interactive (S4U refused: $reason)"
        }
    } catch {
        if ($disabledOld) {
            # Nothing replaced the old definition, so put it back: its next tick restarts the previous service.
            try {
                Enable-ScheduledTask -TaskName $taskName -TaskPath '\' -ErrorAction Stop | Out-Null
                Write-Warning "Re-enabled the previous '$taskName' definition; its next tick restarts the previous service."
            } catch {
                Write-Warning "Could not re-enable '$taskName' ($($_.Exception.Message)). Restore it: Register-ScheduledTask -TaskName '$taskName' -Xml (Get-Content -Raw '$backup') -Force"
            }
        }
        throw
    }
    Write-Host "Scheduled task '$taskName' registered as ${mode}: $($spec.Execute) $($spec.Argument)" -ForegroundColor Green

    if ($NoStart) { return }
    Start-ScheduledTask -TaskName $taskName -TaskPath '\' -ErrorAction Stop
    if ($Port -le 0) { return }
    # Wait for THIS task's listener on the new binary, with or without a health path: a stale instance of the task,
    # or another program on the port, does not count.
    $url = if ($HealthPath) { "http://127.0.0.1:$Port$HealthPath" } else { $null }
    $deadline = (Get-Date).AddSeconds($HealthTimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        $owner = @(Get-PortListener -Port $Port) | Where-Object { Test-SharedMcpListenerOwner -ProcessId $_ -TaskName $taskName -Executable $Executable }
        if ($owner) {
            if (-not $url) { Write-Host "Listening: 127.0.0.1:$Port (PID $($owner -join ', '))" -ForegroundColor Green; return }
            try {
                $r = Invoke-WebRequest -Uri $url -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
                if ($r.StatusCode -eq 200) { Write-Host "Healthy: $url (PID $($owner -join ', '))" -ForegroundColor Green; return }
            } catch { Write-Verbose "Health probe: $($_.Exception.Message)" }
        }
        Start-Sleep -Milliseconds 500
    }
    $log = Join-Path $env:LOCALAPPDATA "dtm-tasks\logs\$taskName.log"
    Write-Warning "This task's own listener on port $Port (running $Executable) did not become ready within $HealthTimeoutSeconds s; read $log"
}

# Dot-sourcing (the Pester tests) defines the functions without registering anything.
if ($MyInvocation.InvocationName -ne '.') {
    if ($Help -or $Name -in @('--help', '-h', '/?')) {
        Write-Output 'Usage: Register-SharedMcpServiceTask.ps1 -Name <id> -Executable <exe> [-ServerArgs <args>] [-Port <n>] [-HealthPath </health>] [-LauncherPath <dtm-task-run.exe>] [-NoStart] [-DryRun]'
        Write-Output '       Register-SharedMcpServiceTask.ps1 -Name <id> -Unregister [-DryRun]'
        Write-Output '       Register-SharedMcpServiceTask.ps1 -Help | -h | --help'
        Write-Output 'Details: docs/scheduled-tasks/SHARED_MCP.md'
        exit 0
    }
    if (-not $Name) { throw '-Name is required (see --help).' }
    $ErrorActionPreference = 'Stop'
    $invoke = @{
        Name = $Name; Executable = $Executable; ServerArgs = $ServerArgs; Port = $Port; HealthPath = $HealthPath
        LauncherPath = $LauncherPath; Unregister = $Unregister; NoStart = $NoStart; DryRun = $DryRun
    }
    Invoke-SharedMcpRegistration @invoke
}
