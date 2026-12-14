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

    -Rollback removes the entries this script manages (the same names, whether or not the file still exists) and nothing
    else. -WhatIf shows the writes without making them. The script only writes the registry key named by -RegistryPath.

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

.PARAMETER PassThru
    Return the result object instead of printing it as JSON.

.EXAMPLE
    pwsh -NoProfile -File Configure-GpuAcceleration.ps1 -WhatIf

.EXAMPLE
    pwsh -NoProfile -File Configure-GpuAcceleration.ps1 -Rollback
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [ValidateSet('LeaveUnchanged', 'PowerSavingIntel', 'HighPerformanceNvidia')]
    [string]$ObsPreference = 'LeaveUnchanged',

    [switch]$Rollback,

    [string[]]$Target,

    [string]$RegistryPath = 'HKCU:\Software\Microsoft\DirectX\UserGpuPreferences',

    [string]$ObsPath = 'C:\Program Files\obs-studio\bin\64bit\obs64.exe',

    [switch]$PassThru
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

function Invoke-GpuPreferenceConfiguration {
    [CmdletBinding(SupportsShouldProcess)]
    param(
        [string[]]$Candidate,
        [string]$RegistryPath,
        [string]$ObsPath,
        [string]$ObsPreference = 'LeaveUnchanged',
        [switch]$Rollback
    )
    $configured = [System.Collections.Generic.List[pscustomobject]]::new()
    $existing = @($Candidate | Where-Object { Test-Path -LiteralPath $_ })
    $targets = @(Expand-GpuPreferencePath -Path $existing | Select-Object -Unique)

    if ($Rollback) {
        # Remove by name, not by existence: an entry for a binary that was since uninstalled must still go.
        $names = @(@($Candidate) + $targets + @($ObsPath) | Where-Object { $_ } | Select-Object -Unique)
        foreach ($name in $names) {
            if ($null -ne (Get-ItemProperty -LiteralPath $RegistryPath -Name $name -ErrorAction SilentlyContinue)) {
                if ($PSCmdlet.ShouldProcess($name, 'Remove GPU preference')) {
                    Remove-ItemProperty -LiteralPath $RegistryPath -Name $name
                    $configured.Add([pscustomobject]@{ Executable = $name; Preference = $null; Role = 'Removed (rollback)' })
                }
            }
        }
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
    $configured
}

if ($MyInvocation.InvocationName -ne '.') {
    if (-not (Test-Path -LiteralPath $RegistryPath)) {
        if ($PSCmdlet.ShouldProcess($RegistryPath, 'Create registry key')) { New-Item -Path $RegistryPath -Force | Out-Null }
    }
    $candidate = if ($PSBoundParameters.ContainsKey('Target')) { $Target } else { Get-GpuPreferenceCandidate }
    $configured = Invoke-GpuPreferenceConfiguration -Candidate $candidate -RegistryPath $RegistryPath -ObsPath $ObsPath `
        -ObsPreference $ObsPreference -Rollback:$Rollback -WhatIf:$WhatIfPreference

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
        WhatIf              = [bool]$WhatIfPreference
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
