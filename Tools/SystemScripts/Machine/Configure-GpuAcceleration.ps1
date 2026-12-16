#Requires -Version 7
<#
.SYNOPSIS
    Idempotent, non-disruptive per-application GPU preference for local AI and media binaries (DirectX UserGpuPreferences).

.DESCRIPTION
    Sets HKCU:\Software\Microsoft\DirectX\UserGpuPreferences to 'GpuPreference=2;' (High performance) for the binaries that
    should run on the discrete GPU on a hybrid-graphics laptop: Ollama, FFmpeg and FFprobe (the WinGet link and the file it
    points to), and the PC-AI native CLI pcai-tb.exe. Nothing is restarted, and no running process is touched.

    OBS is left alone by default so an active capture session and its benchmark baselines never change implicitly; pass
    -ObsPreference to set it (PowerSavingIntel = GpuPreference=1, HighPerformanceNvidia = GpuPreference=2).

    Every entry this script writes is also recorded by name in a small state file (-StatePath). -Rollback removes the
    candidate entries, the entries recorded in the state file and the OBS entry, whether or not the file behind them still
    exists, and nothing else. The record matters for WinGet links: the script writes an entry for the link and another for
    the file it points to, and after an upgrade or an uninstall the link no longer resolves, so the second name could not
    be rebuilt from the file system.

    -DryRun (also --DryRun) and -WhatIf show each write without making it: no registry key or value, no state file. A
    rollback never creates the registry key. -h and --help print usage and exit before anything is read or written.

    Companion settings (CUDA_MODULE_LOADING, OLLAMA_*) are set by Sync-MachineEnvironment.ps1; the result reports their
    current values for the calling process so a stale session is visible.

.PARAMETER ObsPreference
    LeaveUnchanged (default), PowerSavingIntel or HighPerformanceNvidia.

.PARAMETER Rollback
    Remove the managed entries instead of writing them.

.PARAMETER Target
    Executables to prefer the discrete GPU for. Default: Ollama, WinGet ffmpeg/ffprobe links and their targets, and the
    pcai-tb.exe found in the repository bin folder or ~/.local/bin. Entries that do not exist are skipped when applying.

.PARAMETER RegistryPath
    Key to write. Default is the real per-user DirectX key; tests pass a throwaway key.

.PARAMETER StatePath
    JSON file that records the entry names this script wrote, so -Rollback can remove them after the file behind a name is
    gone. Default: %LOCALAPPDATA%\PC-AI\gpu-preference-managed.json.

.PARAMETER DryRun
    Show what would change and change nothing (same effect as -WhatIf).

.PARAMETER Help
    Print usage and exit. -h and --help work as well.

.PARAMETER PassThru
    Return the result object instead of printing it as JSON.

.EXAMPLE
    pwsh -NoProfile -File Configure-GpuAcceleration.ps1 -DryRun

.EXAMPLE
    pwsh -NoProfile -File Configure-GpuAcceleration.ps1 -Rollback
#>
[CmdletBinding(SupportsShouldProcess, PositionalBinding = $false)]
param(
    [ValidateSet('LeaveUnchanged', 'PowerSavingIntel', 'HighPerformanceNvidia')]
    [string]$ObsPreference = 'LeaveUnchanged',

    [switch]$Rollback,

    [string[]]$Target,

    [string]$RegistryPath = 'HKCU:\Software\Microsoft\DirectX\UserGpuPreferences',

    [string]$ObsPath = 'C:\Program Files\obs-studio\bin\64bit\obs64.exe',

    [string]$StatePath = (Join-Path $env:LOCALAPPDATA 'PC-AI\gpu-preference-managed.json'),

    [switch]$DryRun,

    [Alias('h')]
    [switch]$Help,

    [switch]$PassThru,

    # Catches the double-dash spellings (--help, --DryRun) that PowerShell would otherwise reject as unknown parameters.
    [Parameter(ValueFromRemainingArguments)]
    [string[]]$RemainingArgs = @()
)

$ErrorActionPreference = 'Stop'

function Get-GpuPreferenceCandidate {
    [CmdletBinding()]
    param()
    $repoBin = Join-Path (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))) 'bin\pcai-tb.exe'
    @(
        (Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe')
        (Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Links\ffmpeg.exe')
        (Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Links\ffprobe.exe')
        $repoBin
        (Join-Path $env:USERPROFILE '.local\bin\pcai-tb.exe')
        (Join-Path $env:USERPROFILE 'bin\pcai-tb.exe')
    )
}

# A WinGet link is a reparse point: Windows keys the preference by the path that launches, so the link and the file it
# points to both get an entry.
function Expand-GpuPreferencePath {
    [CmdletBinding()]
    param([string[]]$Path = @())
    foreach ($p in $Path) {
        $p
        $item = Get-Item -LiteralPath $p -Force -ErrorAction SilentlyContinue
        if ($item -and $item.Target) {
            $t = $item.Target | Select-Object -First 1
            if ($t -and (Test-Path -LiteralPath $t)) { $t }
        }
    }
}

function Get-GpuPreferenceManagedName {
    [CmdletBinding()]
    [OutputType([string[]])]
    param([string]$StatePath)
    if (-not $StatePath -or -not (Test-Path -LiteralPath $StatePath -PathType Leaf)) { return @() }
    try {
        $state = Get-Content -LiteralPath $StatePath -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
    }
    catch {
        # A state file that cannot be read must not stop a rollback: the candidate names still get removed.
        Write-Warning "Ignoring unreadable state file $StatePath ($($_.Exception.Message))"
        return @()
    }
    @($state.managedEntries | Where-Object { $_ })
}

function Save-GpuPreferenceManagedName {
    [CmdletBinding(SupportsShouldProcess)]
    param([string]$StatePath, [string[]]$Name = @())
    if (-not $StatePath) { return }
    if ($Name.Count -eq 0) {
        if ((Test-Path -LiteralPath $StatePath -PathType Leaf) -and $PSCmdlet.ShouldProcess($StatePath, 'Delete state file')) {
            Remove-Item -LiteralPath $StatePath -Force
        }
        return
    }
    if ($PSCmdlet.ShouldProcess($StatePath, 'Record managed entries')) {
        $dir = Split-Path -Parent $StatePath
        if ($dir) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
        [pscustomobject]@{ managedEntries = @($Name | Sort-Object -Unique) } | ConvertTo-Json | Set-Content -LiteralPath $StatePath -Encoding utf8
    }
}

function Invoke-GpuPreferenceConfiguration {
    [CmdletBinding(SupportsShouldProcess)]
    param(
        [string[]]$Candidate,
        [string]$RegistryPath,
        [string]$ObsPath,
        [string]$ObsPreference = 'LeaveUnchanged',
        [string]$StatePath,
        [switch]$Rollback
    )
    $configured = [System.Collections.Generic.List[pscustomobject]]::new()
    $existing = @($Candidate | Where-Object { Test-Path -LiteralPath $_ })
    $targets = @(Expand-GpuPreferencePath -Path $existing | Select-Object -Unique)
    $recorded = @(Get-GpuPreferenceManagedName -StatePath $StatePath)

    if ($Rollback) {
        # Remove by name, not by existence: an entry for a binary that was since uninstalled, or for the file behind a
        # link that no longer resolves, must still go. A key that does not exist has nothing to remove and is not created.
        $key = Get-Item -LiteralPath $RegistryPath -ErrorAction SilentlyContinue
        $names = @(@($Candidate) + $targets + $recorded + @($ObsPath) | Where-Object { $_ } | Select-Object -Unique)
        foreach ($name in $names) {
            if ($key -and ($key.GetValueNames() -contains $name)) {
                if ($PSCmdlet.ShouldProcess($name, 'Remove GPU preference')) {
                    Remove-ItemProperty -LiteralPath $RegistryPath -Name $name
                    $configured.Add([pscustomobject]@{ Executable = $name; Preference = $null; Role = 'Removed (rollback)' })
                }
            }
        }
        # Every recorded name was in the removal list, so the record is spent. Under -WhatIf the delete is only shown.
        Save-GpuPreferenceManagedName -StatePath $StatePath -Name @() -WhatIf:$WhatIfPreference
        return $configured
    }

    foreach ($exe in $targets) {
        $value = 'GpuPreference=2;'
        if ($PSCmdlet.ShouldProcess($exe, "Set $value")) {
            Set-ItemProperty -LiteralPath $RegistryPath -Name $exe -Value $value -Type String
            $configured.Add([pscustomobject]@{ Executable = $exe; Preference = $value; Role = 'HighPerformance' })
        }
    }
    if ($ObsPreference -ne 'LeaveUnchanged' -and (Test-Path -LiteralPath $ObsPath)) {
        $obsValue = if ($ObsPreference -eq 'PowerSavingIntel') { 'GpuPreference=1;' } else { 'GpuPreference=2;' }
        if ($PSCmdlet.ShouldProcess($ObsPath, "Set $obsValue")) {
            Set-ItemProperty -LiteralPath $RegistryPath -Name $ObsPath -Value $obsValue -Type String
            $configured.Add([pscustomobject]@{ Executable = $ObsPath; Preference = $obsValue; Role = $ObsPreference })
        }
    }
    if ($configured.Count -gt 0) {
        Save-GpuPreferenceManagedName -StatePath $StatePath -Name @($recorded + $configured.Executable) -WhatIf:$WhatIfPreference
    }
    $configured
}

function Get-GpuAccelerationUsage {
    'Usage: Configure-GpuAcceleration.ps1 [-Rollback] [-ObsPreference LeaveUnchanged|PowerSavingIntel|HighPerformanceNvidia]'
    '                                     [-Target <exe>[,<exe>...]] [-RegistryPath <key>] [-StatePath <file>]'
    '                                     [-DryRun | -WhatIf] [-PassThru] [-h | --help]'
    '  -DryRun / --DryRun   show every registry and state-file write without making it'
    '  -Rollback            remove the entries this script manages (and nothing else)'
    '  -h / --help          print this text and exit before any read or write'
}

if ($MyInvocation.InvocationName -ne '.') {
    $unknown = @($RemainingArgs | Where-Object { $_ -notin @('--help', '--h', '--DryRun', '--dry-run') })
    if ($Help -or $RemainingArgs -contains '--help' -or $RemainingArgs -contains '--h') {
        Get-GpuAccelerationUsage
        return
    }
    if ($unknown.Count) { throw "Unknown argument(s): $($unknown -join ' '). Run with -h for usage." }

    $dry = [bool]($DryRun -or $RemainingArgs -contains '--DryRun' -or $RemainingArgs -contains '--dry-run' -or $WhatIfPreference)

    # Create the key only when applying for real: a rollback against a missing key has nothing to remove, and a dry run
    # must not leave a new key behind.
    if (-not $Rollback -and -not $dry -and -not (Test-Path -LiteralPath $RegistryPath)) {
        if ($PSCmdlet.ShouldProcess($RegistryPath, 'Create registry key')) { New-Item -Path $RegistryPath -Force | Out-Null }
    }
    $candidate = if ($PSBoundParameters.ContainsKey('Target')) { $Target } else { Get-GpuPreferenceCandidate }
    $configured = Invoke-GpuPreferenceConfiguration -Candidate $candidate -RegistryPath $RegistryPath -ObsPath $ObsPath `
        -ObsPreference $ObsPreference -StatePath $StatePath -Rollback:$Rollback -WhatIf:$dry

    $all = [ordered]@{}
    if (Test-Path -LiteralPath $RegistryPath) {
        $key = Get-Item -LiteralPath $RegistryPath
        foreach ($name in ($key.GetValueNames() | Sort-Object)) { $all[$name] = $key.GetValue($name) }
    }
    $result = [pscustomobject]@{
        ComputerName        = $env:COMPUTERNAME
        TimestampUtc        = (Get-Date).ToUniversalTime().ToString('o')
        RegistryKey         = $RegistryPath
        Action              = if ($Rollback) { 'Rollback' } else { 'Apply' }
        WhatIf              = $dry
        UpdatedEntries      = $configured
        AllUserPreferences  = $all
        EnvironmentSettings = [ordered]@{
            CUDA_MODULE_LOADING      = $env:CUDA_MODULE_LOADING
            OLLAMA_FLASH_ATTENTION   = $env:OLLAMA_FLASH_ATTENTION
            OLLAMA_KV_CACHE_TYPE     = $env:OLLAMA_KV_CACHE_TYPE
            OLLAMA_KEEP_ALIVE        = $env:OLLAMA_KEEP_ALIVE
            OLLAMA_NUM_PARALLEL      = $env:OLLAMA_NUM_PARALLEL
            OLLAMA_MAX_LOADED_MODELS = $env:OLLAMA_MAX_LOADED_MODELS
        }
    }
    if ($PassThru) { return $result }
    $result | ConvertTo-Json -Depth 5
}
