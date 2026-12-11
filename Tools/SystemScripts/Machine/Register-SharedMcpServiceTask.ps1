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
    Rollback: an existing definition is exported to ~\.local\state\task-backups\pre-register__SharedMcp-<Name>.xml
    before it is replaced. -Unregister removes the task.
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
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_.-]+$')][string]$Name,
    [string]$Executable,
    [string[]]$ServerArgs = @(),
    [ValidateRange(0, 65535)][int]$Port = 0,
    [string]$HealthPath = '/health',
    [string]$LauncherPath,
    [switch]$Unregister,
    [switch]$NoStart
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

function Get-ForeignListener {
    <# Returns the PID listening on 127.0.0.1/any:<Port> unless it is a process this task started. #>
    param([Parameter(Mandatory)][int]$Port, [string]$Executable)
    $owners = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($procId in $owners) {
        $path = (Get-CimInstance Win32_Process -Filter "ProcessId=$procId" -ErrorAction SilentlyContinue).ExecutablePath
        if (-not $Executable -or $path -ne $Executable) { return $procId }
    }
    return $null
}

function Invoke-SharedMcpRegistration {
    $taskName = "SharedMcp-$Name"
    if ($Unregister) {
        if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) {
            Stop-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
            Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
            Write-Host "Scheduled task '$taskName' stopped and removed." -ForegroundColor Green
        } else {
            Write-Host "Scheduled task '$taskName' not found." -ForegroundColor Yellow
        }
        return
    }

    if (-not $Executable -or -not [IO.Path]::IsPathRooted($Executable) -or -not (Test-Path -LiteralPath $Executable -PathType Leaf)) {
        throw "Server executable must be an existing absolute path: '$Executable'"
    }
    $launcher = if ($LauncherPath) { $LauncherPath } else { Resolve-SharedMcpLauncher }
    if (-not $launcher -or -not (Test-Path -LiteralPath $launcher -PathType Leaf)) {
        throw 'dtm-task-run is not deployed; a shared service needs it for hidden start, job containment and logs (docs/scheduled-tasks/LAUNCHER.md).'
    }

    $existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($existing) {
        $backupDir = Join-Path $env:USERPROFILE '.local\state\task-backups'
        New-Item -ItemType Directory -Force -Path $backupDir | Out-Null
        Export-ScheduledTask -TaskName $taskName | Set-Content -LiteralPath (Join-Path $backupDir "pre-register__$taskName.xml") -Encoding utf8
        # Re-registering replaces the definition; stop our own running instance so the port is free for the new one.
        Stop-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
        # The launcher's kill-on-close job ends the server; give the socket a moment to close.
        $until = (Get-Date).AddSeconds(10)
        while ($Port -gt 0 -and (Get-Date) -lt $until -and (Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)) {
            Start-Sleep -Milliseconds 250
        }
    }
    if ($Port -gt 0) {
        $foreign = Get-ForeignListener -Port $Port -Executable $Executable
        if ($foreign) { throw "Port $Port is already in use by PID $foreign, which this task did not start; choose another port." }
    }

    $spec = Get-SharedMcpTaskAction -TaskName $taskName -LauncherPath $launcher -Executable $Executable -ServerArgs $ServerArgs
    $userId = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    $workDir = Split-Path -Parent $Executable
    $description = "Shared MCP server '$Name' (streamable HTTP, loopback) for every agent session. Supervised by a 1-minute IgnoreNew tick. Registered by PC-AI Register-SharedMcpServiceTask.ps1; see docs/scheduled-tasks/SHARED_MCP.md."
    $mode = 'S4U'
    $def = Get-SharedMcpTaskDefinition -UserId $userId -Spec $spec -WorkingDirectory $workDir -LogonType S4U
    try {
        Register-ScheduledTask -TaskName $taskName -Action $def.Action -Trigger $def.Triggers -Settings $def.Settings -Principal $def.Principal `
            -Description $description -Force -ErrorAction Stop | Out-Null
    } catch {
        $reason = $_.Exception.Message.Trim()
        Write-Warning "S4U registration was refused ($reason). Registering an Interactive task, which runs only while $userId is signed in."
        $def = Get-SharedMcpTaskDefinition -UserId $userId -Spec $spec -WorkingDirectory $workDir -LogonType Interactive
        Register-ScheduledTask -TaskName $taskName -Action $def.Action -Trigger $def.Triggers -Settings $def.Settings -Principal $def.Principal `
            -Description $description -Force -ErrorAction Stop | Out-Null
        $mode = "Interactive (S4U refused: $reason)"
    }
    Write-Host "Scheduled task '$taskName' registered as ${mode}: $($spec.Execute) $($spec.Argument)" -ForegroundColor Green

    if ($NoStart) { return }
    Start-ScheduledTask -TaskName $taskName
    if ($Port -gt 0 -and $HealthPath) {
        $url = "http://127.0.0.1:$Port$HealthPath"
        $deadline = (Get-Date).AddSeconds(30)
        while ((Get-Date) -lt $deadline) {
            try {
                $r = Invoke-WebRequest -Uri $url -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
                if ($r.StatusCode -eq 200) { Write-Host "Healthy: $url" -ForegroundColor Green; return }
            } catch { Start-Sleep -Milliseconds 500 }
        }
        $log = Join-Path $env:LOCALAPPDATA "dtm-tasks\logs\$taskName.log"
        Write-Warning "No healthy answer from $url within 30 s; read $log"
    }
}

# Dot-sourcing (the Pester tests) defines the functions without registering anything.
if ($MyInvocation.InvocationName -ne '.') { Invoke-SharedMcpRegistration }
