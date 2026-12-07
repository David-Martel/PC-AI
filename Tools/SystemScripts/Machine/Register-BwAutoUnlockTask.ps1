<#
.SYNOPSIS
    Registers a scheduled task that auto-unlocks Bitwarden at user login.
.DESCRIPTION
    Creates the scheduled task 'BW-Auto-Unlock', which runs Unlock-BwVault.ps1 -Quiet -PersistSession at logon for
    the current user. Unlock-BwVault.ps1 uses the protected machine bootstrap (Resolve-BwBootstrapState in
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
    $action = New-ScheduledTaskAction -Execute $spec.Execute -Argument $spec.Argument -WorkingDirectory $ScriptRoot
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User ([Security.Principal.WindowsIdentity]::GetCurrent().Name)
    $trigger.Delay = 'PT30S'
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
        -RestartCount 2 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -MultipleInstances IgnoreNew
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal `
        -Description 'Unlock the Bitwarden CLI vault at logon from the protected machine bootstrap and persist the session file. Runs through dtm-task-run when deployed.' `
        -Force | Out-Null
    Write-Host "Scheduled task '$TaskName' registered: $($spec.Execute) $($spec.Argument)" -ForegroundColor Green
    if (-not $NoStart) {
        Start-ScheduledTask -TaskName $TaskName
        Write-Host "Started once; check: Get-ScheduledTaskInfo -TaskName '$TaskName'" -ForegroundColor Cyan
    }
}

# Dot-sourcing (the Pester tests) defines the functions without registering anything. Before this guard,
# dot-sourcing the script re-registered the live task.
if ($MyInvocation.InvocationName -ne '.') { Invoke-BwAutoUnlockRegistration }
