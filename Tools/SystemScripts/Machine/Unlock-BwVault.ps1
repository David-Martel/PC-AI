<#
.SYNOPSIS
    Establishes a validated Bitwarden session through the installed machine backend.
.DESCRIPTION
    Reuses the protected, bounded machine bootstrap rather than handling credentials
    or invoking Bitwarden directly. No vault sync, export, or machine-cache hydration
    is performed. Dot-sourcing defines the functions without initializing secrets.
.PARAMETER Quiet
    Suppresses informational output; failures still produce a sanitized warning.
.PARAMETER Force
    Requests a fresh session from the validated backend.
.PARAMETER PersistSession
    Persists only the validated process session: first to the protected session file
    (~/.bwdata/session.txt) that a fresh process recovers from, then to the User
    environment variable that newly started shells inherit. If the file cannot be
    written, nothing is persisted and the launcher fails.
.PARAMETER DryRun
    Describes the operation without loading backends or accessing credentials.
.PARAMETER Help
    Displays usage without loading backends or accessing credentials.
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [switch]$Quiet,
    [switch]$Force,
    [switch]$PersistSession,
    [switch]$DryRun,
    [Alias('h', '-help')][switch]$Help
)

function Set-BwVaultUserSession {
    [CmdletBinding(SupportsShouldProcess)]
    param([Parameter(Mandatory)][string]$Session)
    if ($PSCmdlet.ShouldProcess('User BW_SESSION', 'Persist validated session')) {
        [Environment]::SetEnvironmentVariable('BW_SESSION', $Session, 'User')
    }
}

function Set-BwVaultSessionFile {
    # Fresh-process recovery (Initialize-BitwardenSessionFromBackends) reads this file, not the
    # User variable. Persisting only the variable leaves a dead session here, and every new
    # process then fails to unlock although the vault is unlocked.
    [CmdletBinding(SupportsShouldProcess)]
    param([Parameter(Mandatory)][string]$Session)
    if (-not (Get-Command Write-BitwardenPrivateFile -CommandType Function -ErrorAction SilentlyContinue)) {
        . (Join-Path $env:USERPROFILE '.machine\SecretBackendUtilities.ps1') *> $null
    }
    $sessionFile = Get-BitwardenSessionFile
    if ($PSCmdlet.ShouldProcess('Protected Bitwarden session file', 'Persist validated session')) {
        Write-BitwardenPrivateFile -LiteralPath $sessionFile -Value $Session -Overwrite -Confirm:$false -ErrorAction Stop
    }
}

function Enter-BwVaultRealHome {
    # Claude Code sessions redirect USERPROFILE and HOME to ...\agent-homes\<id>\home, which has no
    # .bwdata (session file, master-password file) and no real .config\bws. The backend reads both
    # through $env:USERPROFILE, so in an agent home it found nothing and this launcher failed
    # (measured 2026-12-14: exit 1 in an agent home, exit 0 with the real profile). Point both at the
    # real profile for the duration of the call. Outside an agent home USERPROFILE is left alone, so
    # fixtures and deliberate overrides keep working. PCAI_MACHINE_REAL_HOME overrides the lookup.
    $saved = @{ USERPROFILE = $env:USERPROFILE; HOME = $env:HOME }
    $real = $null
    if ($env:PCAI_MACHINE_REAL_HOME) { $real = $env:PCAI_MACHINE_REAL_HOME.TrimEnd('\') }
    elseif ($env:USERPROFILE -match '[\\/]agent-homes[\\/]') {
        try {
            $sid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
            $key = "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\ProfileList\$sid"
            $real = [Environment]::ExpandEnvironmentVariables((Get-ItemProperty -LiteralPath $key -Name ProfileImagePath -ErrorAction Stop).ProfileImagePath).TrimEnd('\')
        }
        catch { $real = [Environment]::GetFolderPath('UserProfile').TrimEnd('\') }
    }
    if ($real) { $env:USERPROFILE = $real; $env:HOME = $real }
    $saved
}

function Exit-BwVaultRealHome {
    param([Parameter(Mandatory)][hashtable]$Saved)
    $env:USERPROFILE = $Saved.USERPROFILE
    $env:HOME = $Saved.HOME
}

function Invoke-BwVaultUnlock {
    [CmdletBinding(SupportsShouldProcess)]
    [OutputType([int])]
    param(
        [switch]$Quiet,
        [switch]$Force,
        [switch]$PersistSession,
        [switch]$DryRun
    )

    if ($DryRun) {
        if (-not $Quiet) { Write-Information 'Would establish a validated Bitwarden session.' -InformationAction Continue }
        return 0
    }
    if (-not $PSCmdlet.ShouldProcess('Bitwarden session', 'Initialize through the validated machine backend')) { return 0 }

    $previousSession = $env:BW_SESSION
    $homeState = Enter-BwVaultRealHome
    try {
        if (-not (Get-Command Initialize-BitwardenSessionFromBackends -CommandType Function -ErrorAction SilentlyContinue)) {
            $backendPath = Join-Path $env:USERPROFILE '.machine\SecretBackendUtilities.ps1'
            . $backendPath *> $null
        }
        # Backend diagnostics may contain credential values: expose only our fixed messages.
        $result = Initialize-BitwardenSessionFromBackends -Refresh:$Force -Quiet -ErrorAction Stop 2>$null 3>$null 4>$null 5>$null 6>$null
        if ($null -eq $result -or $result.Success -isnot [bool] -or -not $result.Success -or
            [string]::IsNullOrWhiteSpace($env:BW_SESSION)) {
            throw 'The backend did not establish a validated session.'
        }
        if ($PersistSession) {
            Set-BwVaultSessionFile -Session $env:BW_SESSION -ErrorAction Stop
            Set-BwVaultUserSession -Session $env:BW_SESSION -ErrorAction Stop
        }
        if (-not $Quiet) { Write-Information 'Bitwarden session validated.' -InformationAction Continue }
        return 0
    }
    catch {
        $env:BW_SESSION = $previousSession
        $PSCmdlet.WriteWarning('Bitwarden session initialization failed; no session was persisted by this launcher.')
        return 1
    }
    finally { Exit-BwVaultRealHome -Saved $homeState }
}

if ($MyInvocation.InvocationName -ne '.') {
    if ($Help) {
        Write-Output 'Usage: Unlock-BwVault.ps1 [-Quiet] [-Force] [-PersistSession] [-DryRun] [-WhatIf] [-Help|-h]'
        exit 0
    }
    $exitCode = Invoke-BwVaultUnlock -Quiet:$Quiet -Force:$Force -PersistSession:$PersistSession -DryRun:$DryRun -WhatIf:$WhatIfPreference
    exit $exitCode
}
