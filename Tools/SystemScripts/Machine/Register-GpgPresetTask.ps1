<#
.SYNOPSIS
    Registers the GPG-Preset-Passphrase scheduled task: S4U, at startup (+1 min) and at logon (+0).
.DESCRIPTION
    Runs Preset-GpgPassphrase.ps1 (next to this script) so a passphrase-protected signing key is cached in gpg-agent
    after a headless reboot, with no pinentry. It uses the same shape as Register-BwAutoUnlockTask.ps1 and is ordered
    BEFORE it: startup +1 min / logon +0 here, startup +3 min / logon +1 min for BW-Auto-Unlock. Tests/Unit pins
    that the BW delay is greater than the GPG delay on both triggers, because an S4U task cannot read Credential
    Manager and so unlocks Bitwarden itself, and a later `bw unlock` by the other task would kill the session.

    The task is registered ONLY where it does something: git signs with OpenPGP (`gpg.format` unset or openpgp,
    `commit.gpgsign` true), the secret key for `user.signingkey` is in the keyring, and its passphrase is stored
    (gpg-agent KEYINFO protection `P`). A host that signs with SSH, has no secret key (dtm-super-nuc, owner decision
    pending), or keeps the key unprotected (dtm-p1gen9 and dtm-p1gen7: protection `C`, nothing to preset) is
    refused with the reason. -Force registers anyway.

    Starts through dtm-task-run when it is deployed (same resolution as Register-BwAutoUnlockTask.ps1), at normal
    priority (the default 7 starved a similar unlock on a CPU-saturated host). Where Task Scheduler refuses S4U it
    registers an Interactive logon-only task and warns. An existing definition is exported to
    ~\.local\state\task-backups\pre-register__GPG-Preset-Passphrase.xml first; restore it with
    Register-ScheduledTask -TaskName GPG-Preset-Passphrase -Xml (Get-Content -Raw <file>) -Force.
.PARAMETER Unregister
    Removes the scheduled task instead of creating it.
.PARAMETER NoStart
    Register without starting the task once.
.PARAMETER Force
    Register even where the applicability check says the task would do nothing.
#>
[CmdletBinding()]
param(
    [switch]$Unregister,
    [switch]$NoStart,
    [switch]$Force
)

function Resolve-GpgTaskLauncher {
    param([string]$DeployedRoot = (Join-Path $env:USERPROFILE '.local\share\pc-ai\deployed'))
    $bin = Join-Path $DeployedRoot 'bin\dtm-task-run.exe'
    if (Test-Path -LiteralPath $bin -PathType Leaf) { return $bin }
    $cohort = Get-ChildItem -Path (Join-Path $DeployedRoot 'task-launcher') -Recurse -Filter 'dtm-task-run.exe' -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($cohort) { return $cohort.FullName }
    return $null
}

function Get-GpgPresetAction {
    param([AllowNull()][string]$LauncherPath, [Parameter(Mandatory)][string]$PwshPath, [Parameter(Mandatory)][string]$ScriptPath)
    $child = "-NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -File `"$ScriptPath`""
    if ($LauncherPath) {
        return [pscustomobject]@{ Execute = $LauncherPath; Argument = "--name `"GPG-Preset-Passphrase`" --timeout 290 -- `"$PwshPath`" $child" }
    }
    return [pscustomobject]@{ Execute = $PwshPath; Argument = $child }
}

function Test-GpgPresetApplicable {
    <#
    .SYNOPSIS
        Decides whether the preset task does anything on this host. Pure: callers pass the facts.
    #>
    param(
        [AllowNull()][string]$GpgFormat,
        [AllowNull()][string]$CommitGpgSign,
        [AllowNull()][string]$SigningKey,
        [bool]$SecretKeyPresent,
        [AllowNull()][string]$Protection
    )
    if ($GpgFormat -and $GpgFormat -ne 'openpgp') { return [pscustomobject]@{ Applicable = $false; Reason = "git signs with gpg.format=$GpgFormat, not OpenPGP" } }
    if ($CommitGpgSign -ne 'true') { return [pscustomobject]@{ Applicable = $false; Reason = 'commit.gpgsign is not true' } }
    if (-not $SigningKey) { return [pscustomobject]@{ Applicable = $false; Reason = 'git user.signingkey is not set' } }
    if (-not $SecretKeyPresent) { return [pscustomobject]@{ Applicable = $false; Reason = "no secret key for user.signingkey $SigningKey in the keyring" } }
    if ($Protection -ne 'P') { return [pscustomobject]@{ Applicable = $false; Reason = "the signing key is not passphrase-protected (gpg-agent protection '$Protection'), so there is nothing to preset" } }
    return [pscustomobject]@{ Applicable = $true; Reason = 'OpenPGP signing with a passphrase-protected secret key' }
}

function Get-GpgPresetTaskDefinition {
    <#
    .SYNOPSIS
        Builds the GPG-Preset-Passphrase action, triggers, settings and principal without touching Task Scheduler.
    .DESCRIPTION
        S4U: startup +1 min, logon with no delay. Interactive (the fallback) has only the logon trigger.
    #>
    param(
        [Parameter(Mandatory)][string]$UserId,
        [Parameter(Mandatory)]$Spec,
        [Parameter(Mandatory)][string]$WorkingDirectory,
        [ValidateSet('S4U', 'Interactive')][string]$LogonType = 'S4U'
    )
    $action = New-ScheduledTaskAction -Execute $Spec.Execute -Argument $Spec.Argument -WorkingDirectory $WorkingDirectory
    $triggers = @(New-ScheduledTaskTrigger -AtLogOn -User $UserId)
    if ($LogonType -eq 'S4U') {
        $boot = New-ScheduledTaskTrigger -AtStartup
        $boot.Delay = 'PT1M'
        $triggers += $boot
    }
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
        -RestartCount 2 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -MultipleInstances IgnoreNew -Priority 4
    $principal = New-ScheduledTaskPrincipal -UserId $UserId -LogonType $LogonType -RunLevel Limited
    [pscustomobject]@{ Action = $action; Triggers = $triggers; Settings = $settings; Principal = $principal }
}

function Register-GpgPresetTaskDefinition {
    <#
    .SYNOPSIS
        Registers the task as S4U; falls back to Interactive with a warning where S4U is refused. Returns the mode.
    #>
    param(
        [Parameter(Mandatory)][string]$TaskName,
        [Parameter(Mandatory)][string]$UserId,
        [Parameter(Mandatory)]$Spec,
        [Parameter(Mandatory)][string]$WorkingDirectory,
        [Parameter(Mandatory)][string]$Description
    )
    $def = Get-GpgPresetTaskDefinition -UserId $UserId -Spec $Spec -WorkingDirectory $WorkingDirectory -LogonType S4U
    try {
        Register-ScheduledTask -TaskName $TaskName -Action $def.Action -Trigger $def.Triggers -Settings $def.Settings -Principal $def.Principal `
            -Description $Description -Force -ErrorAction Stop | Out-Null
        return 'S4U'
    } catch {
        $reason = $_.Exception.Message.Trim()
        Write-Warning "S4U registration was refused ($reason). Registering an Interactive task, which runs only while $UserId is signed in, so a headless reboot will NOT preset the passphrase. Grant the 'Log on as a batch job' right and re-run."
        $fallback = Get-GpgPresetTaskDefinition -UserId $UserId -Spec $Spec -WorkingDirectory $WorkingDirectory -LogonType Interactive
        Register-ScheduledTask -TaskName $TaskName -Action $fallback.Action -Trigger $fallback.Triggers -Settings $fallback.Settings -Principal $fallback.Principal `
            -Description $Description -Force -ErrorAction Stop | Out-Null
        return "Interactive (S4U refused: $reason)"
    }
}

function Get-GpgHostFacts {
    # Reads this host's git and gpg state; kept apart from the decision so the decision is testable.
    . (Join-Path $PSScriptRoot 'Preset-GpgPassphrase.ps1')   # parsers only: dot-sourcing registers and runs nothing
    $key = (& git config --global --get user.signingkey 2>$null)
    $present = $false; $protection = $null
    if ($key -and (Test-Path -LiteralPath "$script:GpgBin\gpg.exe")) {
        $present = [bool](& "$script:GpgBin\gpg.exe" --batch --list-secret-keys --with-colons $key 2>$null | Where-Object { $_ -like 'sec:*' })
        $grip = Get-GpgSigningKeygrip -SigningKey $key
        if ($grip) { $protection = Get-GpgKeyProtection -Keygrip $grip }
    }
    [pscustomobject]@{
        GpgFormat = (& git config --global --get gpg.format 2>$null)
        CommitGpgSign = (& git config --global --get commit.gpgsign 2>$null)
        SigningKey = $key
        SecretKeyPresent = $present
        Protection = $protection
    }
}

function Invoke-GpgPresetRegistration {
    $TaskName = 'GPG-Preset-Passphrase'
    $ScriptRoot = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
    $ScriptPath = Join-Path $ScriptRoot 'Preset-GpgPassphrase.ps1'

    if ($Unregister) {
        if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
            Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
            Write-Host "Scheduled task '$TaskName' removed." -ForegroundColor Green
        } else { Write-Host "Scheduled task '$TaskName' not found." -ForegroundColor Yellow }
        return
    }
    if (-not (Test-Path -LiteralPath $ScriptPath)) { Write-Error "Preset script not found: $ScriptPath"; return }

    $f = Get-GpgHostFacts
    $verdict = Test-GpgPresetApplicable -GpgFormat $f.GpgFormat -CommitGpgSign $f.CommitGpgSign -SigningKey $f.SigningKey -SecretKeyPresent $f.SecretKeyPresent -Protection $f.Protection
    if (-not $verdict.Applicable -and -not $Force) {
        Write-Host "Not registering '$TaskName' on this host: $($verdict.Reason). Use -Force to register anyway." -ForegroundColor Yellow
        return
    }

    $pwshPath = @("$env:ProgramFiles\PowerShell\7\pwsh.exe", (Get-Command pwsh -ErrorAction SilentlyContinue).Source) |
        Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
    if (-not $pwshPath) { Write-Error 'PowerShell 7 (pwsh.exe) not found; install it first (winget install Microsoft.PowerShell).'; return }
    $launcher = Resolve-GpgTaskLauncher
    if (-not $launcher) { Write-Warning 'dtm-task-run is not deployed; registering pwsh.exe directly (a terminal may show at logon). Deploy the launcher (docs/scheduled-tasks/LAUNCHER.md) and re-run.' }

    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        $backupDir = Join-Path $env:USERPROFILE '.local\state\task-backups'
        New-Item -ItemType Directory -Force -Path $backupDir | Out-Null
        Export-ScheduledTask -TaskName $TaskName | Set-Content -LiteralPath (Join-Path $backupDir 'pre-register__GPG-Preset-Passphrase.xml') -Encoding utf8
    }
    $spec = Get-GpgPresetAction -LauncherPath $launcher -PwshPath $pwshPath -ScriptPath $ScriptPath
    $userId = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    $mode = Register-GpgPresetTaskDefinition -TaskName $TaskName -UserId $userId -Spec $spec -WorkingDirectory $ScriptRoot `
        -Description 'Preset the GPG signing-key passphrase into gpg-agent at startup and at logon, with no sign-in needed. Runs before BW-Auto-Unlock. Runs as S4U through dtm-task-run when deployed.'
    Write-Host "Scheduled task '$TaskName' registered as ${mode}: $($spec.Execute) $($spec.Argument)" -ForegroundColor Green
    if (-not $NoStart) {
        Start-ScheduledTask -TaskName $TaskName
        Write-Host "Started once; check: Get-ScheduledTaskInfo -TaskName '$TaskName'" -ForegroundColor Cyan
    }
}

# Dot-sourcing (the Pester tests) defines the functions without registering anything.
if ($MyInvocation.InvocationName -ne '.') { Invoke-GpgPresetRegistration }
