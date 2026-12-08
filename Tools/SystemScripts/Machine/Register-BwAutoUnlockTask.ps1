<#
.SYNOPSIS
    Registers a scheduled task that auto-unlocks Bitwarden at startup and at user logon, with no sign-in needed.
.DESCRIPTION
    Creates the scheduled task 'BW-Auto-Unlock', which runs Unlock-BwVault.ps1 -Quiet -PersistSession for the
    current user at system startup (+3 min) and at logon (+1 min). It is registered as S4U, so it runs with no desktop
    and no signed-in session: the owner's Microsoft account is passwordless and autologon is off, so a headless host
    that reboots has nobody to sign in, and a logon-only task would never fire (owner decision 2026-12-08: keep the
    startup auto-unlock on every host). S4U has no Credential Manager or DPAPI user secrets, so the task relies on the
    file bootstrap. Where Task Scheduler refuses S4U (no "Log on as a batch job" right) it registers an Interactive,
    logon-only task and warns. The delays leave GPG-Preset-Passphrase (startup +1 min, logon +0) running first,
    because every `bw unlock` issues a new session key and a later unlock would kill the session persisted
    earlier. Rollback: an existing definition is exported to ~\.local\state\task-backups\pre-register__BW-Auto-Unlock.xml
    before it is replaced; restore it with Register-ScheduledTask -TaskName BW-Auto-Unlock -Xml (Get-Content -Raw <file>) -Force.

    Unlock-BwVault.ps1 uses the protected machine bootstrap (Resolve-BwBootstrapState in
    SecretBackendUtilities.ps1: ~\.bwdata\bw_pass.txt and secrets.json with a private ACL, or the bitwarden/* vault
    entries), logs in with the API key pair when the CLI is unauthenticated, unlocks, and persists the session to the
    protected session file.

    The task starts through PC-AI's windowless launcher dtm-task-run when it is deployed (deployed\bin, else the
    newest deployed\task-launcher cohort), with --timeout 290. Starting pwsh.exe directly opened a visible terminal
    at every logon under Windows Terminal as the default terminal, and closing it killed the unlock with 0xC000013A
    (docs/scheduled-tasks/LAUNCHER.md). Without a launcher it falls back to pwsh.exe and warns.

    A missing bootstrap does not stop registration, but it is reported with the provisioning step, because the task
    can only succeed once the bootstrap exists.
.PARAMETER Unregister
    Removes the scheduled task instead of creating it.
.PARAMETER NoStart
    Register without starting the task once.
#>
[CmdletBinding()]
param(
    [switch]$Unregister,
    [switch]$NoStart
)

function Resolve-BwTaskLauncher {
    param([string]$DeployedRoot = (Join-Path $env:USERPROFILE '.local\share\pc-ai\deployed'))
    $bin = Join-Path $DeployedRoot 'bin\dtm-task-run.exe'
    if (Test-Path -LiteralPath $bin -PathType Leaf) { return $bin }
    $cohort = Get-ChildItem -Path (Join-Path $DeployedRoot 'task-launcher') -Recurse -Filter 'dtm-task-run.exe' -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($cohort) { return $cohort.FullName }
    return $null
}

function Get-BwAutoUnlockAction {
    param([AllowNull()][string]$LauncherPath, [Parameter(Mandatory)][string]$PwshPath, [Parameter(Mandatory)][string]$ScriptPath)
    $child = "-NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -File `"$ScriptPath`" -Quiet -PersistSession"
    if ($LauncherPath) {
        return [pscustomobject]@{ Execute = $LauncherPath; Argument = "--name `"BW-Auto-Unlock`" --timeout 290 -- `"$PwshPath`" $child" }
    }
    return [pscustomobject]@{ Execute = $PwshPath; Argument = $child }
}

function Get-BwAutoUnlockTaskDefinition {
    <#
    .SYNOPSIS
        Builds the BW-Auto-Unlock action, triggers, settings and principal without touching Task Scheduler.
    .DESCRIPTION
        The default S4U shape runs with no desktop and no signed-in session, so the unlock survives a reboot
        of a headless host (the owner's Microsoft account is passwordless and autologon is off). It has two
        triggers: at logon (+1 min) and at startup (+3 min). The delays leave room for GPG-Preset-Passphrase
        (startup +1 min, logon +0) to run first: that task's S4U fallback also unlocks the vault, every
        `bw unlock` issues a new session key, and an unlock that finishes before it would leave the
        persisted BW_SESSION dead.

        The task runs at priority 4 (normal), not Task Scheduler's default 7 (BelowNormal): on a CPU-saturated
        host (Defender plus builds) the default starved the unlock past its 290 s launcher timeout.

        S4U has no DPAPI user secrets and no Credential Manager, which is fine here: the bootstrap is the
        private file pair ~\.bwdata\bw_pass.txt and secrets.json. -LogonType Interactive is the fallback for a
        host that refuses S4U; it has only the logon trigger because a startup trigger cannot start an
        Interactive task.
    #>
    param(
        [Parameter(Mandatory)][string]$UserId,
        [Parameter(Mandatory)]$Spec,
        [Parameter(Mandatory)][string]$WorkingDirectory,
        [ValidateSet('S4U', 'Interactive')][string]$LogonType = 'S4U'
    )
    $action = New-ScheduledTaskAction -Execute $Spec.Execute -Argument $Spec.Argument -WorkingDirectory $WorkingDirectory
    $logon = New-ScheduledTaskTrigger -AtLogOn -User $UserId
    $logon.Delay = 'PT1M'
    $triggers = @($logon)
    if ($LogonType -eq 'S4U') {
        $boot = New-ScheduledTaskTrigger -AtStartup
        $boot.Delay = 'PT3M'
        $triggers += $boot
    }
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
        -RestartCount 2 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -MultipleInstances IgnoreNew -Priority 4
    $principal = New-ScheduledTaskPrincipal -UserId $UserId -LogonType $LogonType -RunLevel Limited
    [pscustomobject]@{ Action = $action; Triggers = $triggers; Settings = $settings; Principal = $principal }
}

function Register-BwAutoUnlockTaskDefinition {
    <#
    .SYNOPSIS
        Registers BW-Auto-Unlock as S4U; falls back to Interactive, with a warning, where S4U is refused.
    .DESCRIPTION
        S4U needs the "Log on as a batch job" right, the same limit Install-PcaiLinkHealthTrigger.ps1 handles.
        Returns 'S4U' or an 'Interactive (...)' description of what was registered.
    #>
    param(
        [Parameter(Mandatory)][string]$TaskName,
        [Parameter(Mandatory)][string]$UserId,
        [Parameter(Mandatory)]$Spec,
        [Parameter(Mandatory)][string]$WorkingDirectory,
        [Parameter(Mandatory)][string]$Description
    )
    $def = Get-BwAutoUnlockTaskDefinition -UserId $UserId -Spec $Spec -WorkingDirectory $WorkingDirectory -LogonType S4U
    try {
        Register-ScheduledTask -TaskName $TaskName -Action $def.Action -Trigger $def.Triggers -Settings $def.Settings -Principal $def.Principal `
            -Description $Description -Force -ErrorAction Stop | Out-Null
        return 'S4U'
    } catch {
        $reason = $_.Exception.Message.Trim()
        Write-Warning "S4U registration was refused ($reason). Registering an Interactive task, which runs only while $UserId is signed in, so a headless reboot will NOT unlock the vault. Grant the 'Log on as a batch job' right and re-run."
        $fallback = Get-BwAutoUnlockTaskDefinition -UserId $UserId -Spec $Spec -WorkingDirectory $WorkingDirectory -LogonType Interactive
        Register-ScheduledTask -TaskName $TaskName -Action $fallback.Action -Trigger $fallback.Triggers -Settings $fallback.Settings -Principal $fallback.Principal `
            -Description $Description -Force -ErrorAction Stop | Out-Null
        return "Interactive (S4U refused: $reason)"
    }
}
function Invoke-BwAutoUnlockRegistration {
    $TaskName = 'BW-Auto-Unlock'
    $ScriptRoot = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
    $ScriptPath = Join-Path $ScriptRoot 'Unlock-BwVault.ps1'

    if ($Unregister) {
        if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
            Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
            Write-Host "Scheduled task '$TaskName' removed." -ForegroundColor Green
        } else {
            Write-Host "Scheduled task '$TaskName' not found." -ForegroundColor Yellow
        }
        return
    }
    if (-not (Test-Path -LiteralPath $ScriptPath)) { Write-Error "Unlock script not found: $ScriptPath"; return }

    $pwshPath = @("$env:ProgramFiles\PowerShell\7\pwsh.exe", (Get-Command pwsh -ErrorAction SilentlyContinue).Source) |
        Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
    if (-not $pwshPath) { Write-Error 'PowerShell 7 (pwsh.exe) not found; install it first (winget install Microsoft.PowerShell).'; return }
    $launcher = Resolve-BwTaskLauncher
    if (-not $launcher) { Write-Warning 'dtm-task-run is not deployed; registering pwsh.exe directly, which shows a terminal at logon. Deploy the launcher (docs/scheduled-tasks/LAUNCHER.md) and re-run.' }

    $backend = Join-Path $ScriptRoot 'SecretBackendUtilities.ps1'
    if (Test-Path -LiteralPath $backend) {
        $bootstrap = & { . $backend; Resolve-BwBootstrapState }
        if (-not $bootstrap.Password) {
            Write-Warning 'No Bitwarden bootstrap master-password source on this host, so the task will fail until one exists. Provision ~\.bwdata\bw_pass.txt and secrets.json with a private ACL (owner, SYSTEM, Administrators), or the bitwarden/* vault entries, then re-run.'
        }
    }

    $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($existing) {
        $backupDir = Join-Path $env:USERPROFILE '.local\state\task-backups'
        New-Item -ItemType Directory -Force -Path $backupDir | Out-Null
        Export-ScheduledTask -TaskName $TaskName | Set-Content -LiteralPath (Join-Path $backupDir 'pre-register__BW-Auto-Unlock.xml') -Encoding utf8
    }

    $spec = Get-BwAutoUnlockAction -LauncherPath $launcher -PwshPath $pwshPath -ScriptPath $ScriptPath
    $userId = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    $mode = Register-BwAutoUnlockTaskDefinition -TaskName $TaskName -UserId $userId -Spec $spec -WorkingDirectory $ScriptRoot `
        -Description 'Unlock the Bitwarden CLI vault at logon and at startup from the protected machine bootstrap and persist the session file. Runs as S4U (no sign-in needed) through dtm-task-run when deployed.'
    Write-Host "Scheduled task '$TaskName' registered as ${mode}: $($spec.Execute) $($spec.Argument)" -ForegroundColor Green
    if (-not $NoStart) {
        Start-ScheduledTask -TaskName $TaskName
        Write-Host "Started once; check: Get-ScheduledTaskInfo -TaskName '$TaskName'" -ForegroundColor Cyan
    }
}

# Dot-sourcing (the Pester tests) defines the functions without registering anything. Before this guard,
# dot-sourcing the script re-registered the live task.
if ($MyInvocation.InvocationName -ne '.') { Invoke-BwAutoUnlockRegistration }
