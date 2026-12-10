<#
.SYNOPSIS
    Registers the GPG-Preset-Passphrase scheduled task: S4U, at startup (+1 min) and at logon (+0).
.DESCRIPTION
    Runs Preset-GpgPassphrase.ps1 (next to this script) so a passphrase-protected signing key is cached in gpg-agent
    after a headless reboot. BW-Auto-Unlock publishes the session; this task
    waits for it when Credential Manager is unavailable.

    The task is registered ONLY where it does something: git signs with OpenPGP (`gpg.format` unset or openpgp,
    `commit.gpgsign` true), the secret key for `user.signingkey` is in the keyring, and its passphrase is stored
    (gpg-agent KEYINFO protection `P`). A host that signs with SSH, has no secret key (dtm-super-nuc, owner decision
    pending), or keeps the key unprotected (dtm-p1gen9 and dtm-p1gen7: protection `C`, nothing to preset) is
    refused with the reason. -Force registers anyway.

    Starts through dtm-task-run when it is deployed (same resolution as Register-BwAutoUnlockTask.ps1), at normal
    priority (the default 7 starved a similar unlock on a CPU-saturated host). Where Task Scheduler refuses S4U it
    registers an Interactive logon-only task and warns. An existing definition is exported to
    a unique verified XML under ~\.local\state\task-backups first; restore it with
    Register-ScheduledTask -TaskName GPG-Preset-Passphrase -Xml (Get-Content -Raw <file>) -Force.
.PARAMETER Unregister
    Removes the scheduled task instead of creating it.
.PARAMETER NoStart
    Register without starting the task once.
.PARAMETER Force
    Register even where the applicability check says the task would do nothing.
.PARAMETER DryRun
    Describe the operation without inspecting the keyring or contacting Task Scheduler.
.PARAMETER Help
    Display usage without contacting Task Scheduler.
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [switch]$Unregister,
    [switch]$NoStart,
    [switch]$Force,
    [Alias('-DryRun')][switch]$DryRun,
    [Alias('h', '-help', '?')][switch]$Help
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
        # The 450 s wait leaves 135 s for the active probe, lookup, signing and process cleanup.
        return [pscustomobject]@{ Execute = $LauncherPath; Argument = "--name `"GPG-Preset-Passphrase`" --timeout 585 -- `"$PwshPath`" $child" }
    }
    return [pscustomobject]@{ Execute = $PwshPath; Argument = $child }
}

function Resolve-GpgPresetPowerShellPath {
    param([string]$PowerShellHome = $PSHOME)
    if (-not [IO.Path]::IsPathFullyQualified($PowerShellHome)) { throw 'PowerShell home must be absolute.' }
    $path = Join-Path $PowerShellHome 'pwsh.exe'
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw 'The current PowerShell executable is missing.' }
    return $path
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
        [ValidateSet('S4U', 'Interactive')][string]$LogonType = 'S4U',
        [switch]$Disabled
    )
    $action = New-ScheduledTaskAction -Execute $Spec.Execute -Argument $Spec.Argument -WorkingDirectory $WorkingDirectory
    $triggers = @(New-ScheduledTaskTrigger -AtLogOn -User $UserId)
    if ($LogonType -eq 'S4U') {
        $boot = New-ScheduledTaskTrigger -AtStartup
        $boot.Delay = 'PT1M'
        $triggers += $boot
    }
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
        -RestartCount 2 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit (New-TimeSpan -Minutes 10) -MultipleInstances IgnoreNew -Priority 4
    if ($Disabled) { $settings.Enabled = $false }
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
        [Parameter(Mandatory)][string]$Description,
        [switch]$Disabled
    )
    $def = Get-GpgPresetTaskDefinition -UserId $UserId -Spec $Spec -WorkingDirectory $WorkingDirectory -LogonType S4U -Disabled:$Disabled
    try {
        Register-ScheduledTask -TaskName $TaskName -TaskPath '\' -Action $def.Action -Trigger $def.Triggers -Settings $def.Settings -Principal $def.Principal `
            -Description $Description -Force -ErrorAction Stop | Out-Null
        return 'S4U'
    } catch {
        $reason = $_.Exception.Message.Trim()
        Write-Warning "S4U registration was refused ($reason). Registering an Interactive task, which runs only while $UserId is signed in, so a headless reboot will NOT preset the passphrase. Grant the 'Log on as a batch job' right and re-run."
        $fallback = Get-GpgPresetTaskDefinition -UserId $UserId -Spec $Spec -WorkingDirectory $WorkingDirectory -LogonType Interactive -Disabled:$Disabled
        Register-ScheduledTask -TaskName $TaskName -TaskPath '\' -Action $fallback.Action -Trigger $fallback.Triggers -Settings $fallback.Settings -Principal $fallback.Principal `
            -Description $Description -Force -ErrorAction Stop | Out-Null
        return "Interactive (S4U refused: $reason)"
    }
}

function Get-GpgHostFacts {
    . (Join-Path $PSScriptRoot 'Preset-GpgPassphrase.ps1')
    . (Join-Path $PSScriptRoot 'SecretBackendUtilities.ps1')
    $key = Get-GpgPresetGitConfig -Name 'user.signingkey'
    $selected = $null
    $protection = $null
    if ($key -and (Test-Path -LiteralPath "$script:GpgBin\gpg.exe" -PathType Leaf)) {
        $selected = Get-GpgPresetSigningKey -SigningKey $key
        if ($selected) { $protection = Get-GpgKeyProtection -Keygrip $selected.Keygrip }
    }
    [pscustomobject]@{
        GpgFormat = Get-GpgPresetGitConfig -Name 'gpg.format'
        CommitGpgSign = Get-GpgPresetGitConfig -Name 'commit.gpgsign'
        SigningKey = $key
        SecretKeyPresent = [bool]$selected
        Protection = $protection
    }
}

function Get-GpgPresetExistingTask {
    param([string]$TaskName)
    $tasks = @(Get-ScheduledTask -TaskPath '\' -ErrorAction Stop | Where-Object TaskName -EQ $TaskName)
    if ($tasks.Count -gt 1) { throw 'The root task query returned an ambiguous result.' }
    if ($tasks.Count -eq 1) { return $tasks[0] }
}

function Save-GpgPresetTaskBackup {
    param(
        [string]$TaskName,
        [string]$Directory = (Join-Path $env:USERPROFILE '.local\state\task-backups')
    )
    $exported = Export-ScheduledTask -TaskName $TaskName -TaskPath '\' -ErrorAction Stop
    if ($exported -isnot [string] -or [string]::IsNullOrWhiteSpace($exported)) { throw 'Task export was empty.' }
    $xml = [xml]$exported
    $namespaces = [Xml.XmlNamespaceManager]::new($xml.NameTable)
    $namespaces.AddNamespace('task', 'http://schemas.microsoft.com/windows/2004/02/mit/task')
    if (-not $xml.SelectSingleNode('/task:Task/task:Actions/*', $namespaces)) {
        throw 'Task export was not a Task Scheduler definition.'
    }
    if (-not (Get-Command Write-BitwardenPrivateFile -CommandType Function -ErrorAction SilentlyContinue)) {
        . (Join-Path $PSScriptRoot 'SecretBackendUtilities.ps1')
    }
    if (-not (Test-Path -LiteralPath $Directory -PathType Container)) {
        New-Item -ItemType Directory -Path $Directory -ErrorAction Stop | Out-Null
    }
    $stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
    $suffix = [Guid]::NewGuid().ToString('N')
    $path = Join-Path $Directory "pre-register__${TaskName}-${stamp}-${suffix}.xml"
    Write-BitwardenPrivateFile -LiteralPath $path -Value $exported -Confirm:$false -ErrorAction Stop
    $snapshot = Open-CredentialPrivateRead -Path $path
    try {
        Assert-CredentialPrivateReadCurrent -Read $snapshot
        if ($snapshot.Text -cne $exported) { throw 'Task backup readback did not match the export.' }
    } finally { $snapshot.Stream.Dispose() }
    return $path
}

function Invoke-GpgPresetRegistration {
    [CmdletBinding(SupportsShouldProcess)]
    param([switch]$Unregister, [switch]$NoStart, [switch]$Force, [switch]$DryRun)

    $TaskName = 'GPG-Preset-Passphrase'
    if ($DryRun -or $WhatIfPreference) {
        $operation = if ($Unregister) { 'remove' } else { 'register' }
        Write-Host "Would $operation scheduled task '$TaskName'."
        return
    }
    $ScriptRoot = $PSScriptRoot
    $ScriptPath = Join-Path $ScriptRoot 'Preset-GpgPassphrase.ps1'
    if ($Unregister) {
        if (-not (Get-GpgPresetExistingTask -TaskName $TaskName)) { return }
        if ($PSCmdlet.ShouldProcess($TaskName, 'Back up and remove task')) {
            $backup = Save-GpgPresetTaskBackup -TaskName $TaskName
            Write-Host "Verified task backup: $backup"
            Unregister-ScheduledTask -TaskName $TaskName -TaskPath '\' -Confirm:$false -ErrorAction Stop
        }
        return
    }
    if (-not (Test-Path -LiteralPath $ScriptPath -PathType Leaf)) { throw 'Preset script not found.' }

    $facts = Get-GpgHostFacts
    $verdict = Test-GpgPresetApplicable -GpgFormat $facts.GpgFormat -CommitGpgSign $facts.CommitGpgSign -SigningKey $facts.SigningKey -SecretKeyPresent $facts.SecretKeyPresent -Protection $facts.Protection
    if (-not $verdict.Applicable -and -not $Force) {
        Write-Host "Task not registered: $($verdict.Reason)."
        return
    }

    $pwshPath = Resolve-GpgPresetPowerShellPath
    $launcher = Resolve-GpgTaskLauncher
    if (-not $launcher) { Write-Warning 'The windowless launcher is unavailable. The action uses pwsh directly.' }

    if (-not $PSCmdlet.ShouldProcess($TaskName, 'Register GPG preset task')) { return }
    $existing = Get-GpgPresetExistingTask -TaskName $TaskName
    $disabled = $existing -and ($existing.State -eq 'Disabled' -or $existing.Settings.Enabled -eq $false)
    if ($existing) {
        $backup = Save-GpgPresetTaskBackup -TaskName $TaskName
        Write-Host "Verified task backup: $backup"
    }
    $spec = Get-GpgPresetAction -LauncherPath $launcher -PwshPath $pwshPath -ScriptPath $ScriptPath
    $parameters = @{
        TaskName = $TaskName
        UserId = [Security.Principal.WindowsIdentity]::GetCurrent().Name
        Spec = $spec
        WorkingDirectory = $ScriptRoot
        Disabled = $disabled
        Description = 'Preset and verify the signing key. Waits for the session published by BW-Auto-Unlock when needed.'
    }
    $mode = Register-GpgPresetTaskDefinition @parameters
    Write-Host "Scheduled task '$TaskName' registered as $mode."
    if (-not $NoStart -and -not $disabled) {
        Start-ScheduledTask -TaskName $TaskName -TaskPath '\' -ErrorAction Stop
    }
}

if ($MyInvocation.InvocationName -ne '.') {
    if ($Help) {
        Write-Output 'Usage: Register-GpgPresetTask.ps1 [-Unregister] [-NoStart] [-Force] [-DryRun] [-Help|-h|--help]'
        exit 0
    }
    $ErrorActionPreference = 'Stop'
    Invoke-GpgPresetRegistration -Unregister:$Unregister -NoStart:$NoStart -Force:$Force -DryRun:$DryRun -WhatIf:$WhatIfPreference
}
