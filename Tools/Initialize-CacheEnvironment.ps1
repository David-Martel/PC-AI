#Requires -Version 5.1
<#
.SYNOPSIS
    Configure build caches (sccache/ccache) for Rust and C/C++ builds.

.PARAMETER DisableCache
    Disable cache configuration for the current session.

.PARAMETER Quiet
    Suppress informational output (still returns a result object).
#>
[CmdletBinding()]
param(
    [switch]$DisableCache,
    [switch]$Quiet
)

function Resolve-PcaiAccessibleCacheDir {
    [CmdletBinding()]
    param(
        [string]$CandidatePath,

        [Parameter(Mandatory)]
        [ValidateSet('sccache', 'ccache')]
        [string]$Tool
    )

    $fallback = if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $suffix = if ($Tool -eq 'sccache') { 'RustCache\sccache' } else { 'pcai\ccache' }
        Join-Path $env:LOCALAPPDATA $suffix
    } elseif (-not [string]::IsNullOrWhiteSpace($env:XDG_CACHE_HOME)) {
        Join-Path $env:XDG_CACHE_HOME "pcai/$Tool"
    } elseif (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        Join-Path $env:USERPROFILE ".cache/$Tool"
    } elseif (-not [string]::IsNullOrWhiteSpace($HOME)) {
        Join-Path $HOME ".cache/pcai/$Tool"
    } else {
        Join-Path ([System.IO.Path]::GetTempPath()) "pcai-$Tool"
    }

    if ([string]::IsNullOrWhiteSpace($CandidatePath)) {
        return [PSCustomObject]@{
            Path         = $fallback
            Redirected   = $false
            OriginalPath = $null
        }
    }

    $isWindowsHost = [System.Environment]::OSVersion.Platform -eq [System.PlatformID]::Win32NT
    $accessible = $true
    if ($CandidatePath -match '^[A-Za-z]:[\\/]') {
        if ($isWindowsHost) {
            $accessible = [System.IO.Directory]::Exists($CandidatePath.Substring(0, 3))
        } else {
            $accessible = $false
        }
    } else {
        $root = [System.IO.Path]::GetPathRoot($CandidatePath)
        if (-not [string]::IsNullOrWhiteSpace($root)) {
            $accessible = [System.IO.Directory]::Exists($root)
        }
    }

    if (-not $accessible) {
        return [PSCustomObject]@{
            Path         = $fallback
            Redirected   = $true
            OriginalPath = $CandidatePath
        }
    }

    return [PSCustomObject]@{
        Path         = $CandidatePath
        Redirected   = $false
        OriginalPath = $null
    }
}

function Initialize-CacheEnvironment {
    [CmdletBinding()]
    param(
        [switch]$DisableCache,
        [switch]$Quiet
    )

    $result = [PSCustomObject]@{
        SccacheEnabled           = $false
        CcacheEnabled            = $false
        SccacheDir               = $null
        CcacheDir                = $null
        CargoIncrementalDisabled = ($env:CARGO_INCREMENTAL -eq '0')
        CmakeLauncher            = $null
        Notes                    = @()
    }

    if ($DisableCache) {
        $env:SCCACHE_DISABLE = '1'
        $env:CCACHE_DISABLE = '1'
        $env:RUSTC_WRAPPER = ''
        $env:CMAKE_C_COMPILER_LAUNCHER = ''
        $env:CMAKE_CXX_COMPILER_LAUNCHER = ''
        $env:CMAKE_CUDA_COMPILER_LAUNCHER = ''
        $result.Notes += 'Cache disabled via parameter.'
        return $result
    }

    $sccacheCmd = Get-Command sccache -ErrorAction SilentlyContinue
    $disableSccache = $env:SCCACHE_DISABLE -eq '1'
    if (-not $disableSccache -and $sccacheCmd) {
        if (-not [string]::IsNullOrWhiteSpace($env:SCCACHE_DIR)) {
            $resolvedSccache = Resolve-PcaiAccessibleCacheDir -CandidatePath $env:SCCACHE_DIR -Tool 'sccache'
            if ($resolvedSccache.Redirected) {
                $env:SCCACHE_DIR = $resolvedSccache.Path
                $result.Notes += "Redirected inaccessible SCCACHE_DIR '$($resolvedSccache.OriginalPath)' to '$($resolvedSccache.Path)'."
            }
            $result.SccacheDir = $env:SCCACHE_DIR
        }
        if (-not $env:RUSTC_WRAPPER) { $env:RUSTC_WRAPPER = 'sccache' }
        if (-not $env:SCCACHE_SERVER_PORT) { $env:SCCACHE_SERVER_PORT = '4226' }
        if (-not $env:SCCACHE_CACHE_COMPRESSION) { $env:SCCACHE_CACHE_COMPRESSION = 'zstd' }
        if (-not $env:SCCACHE_DIRECT) { $env:SCCACHE_DIRECT = 'true' }
        if ($env:PCAI_ALLOW_INCREMENTAL_WITH_SCCACHE -ne '1') {
            $env:CARGO_INCREMENTAL = '0'
        }
        $result.CargoIncrementalDisabled = ($env:CARGO_INCREMENTAL -eq '0')
        $result.SccacheEnabled = $true
    } elseif ($disableSccache) {
        $result.Notes += 'sccache disabled via SCCACHE_DISABLE.'
    } else {
        $result.Notes += 'sccache not found in PATH.'
    }

    $ccacheCmd = Get-Command ccache -ErrorAction SilentlyContinue
    if ($ccacheCmd) {
        $result.CcacheEnabled = $true
        $resolvedCcache = Resolve-PcaiAccessibleCacheDir -CandidatePath $env:CCACHE_DIR -Tool 'ccache'
        $env:CCACHE_DIR = $resolvedCcache.Path
        $result.CcacheDir = $resolvedCcache.Path
        if ($resolvedCcache.Redirected) {
            $result.Notes += "Redirected inaccessible CCACHE_DIR '$($resolvedCcache.OriginalPath)' to '$($resolvedCcache.Path)'."
        }
        if (-not $env:CCACHE_BASEDIR) {
            $repoRoot = Split-Path -Parent $PSScriptRoot
            $env:CCACHE_BASEDIR = $repoRoot
        }
        if (-not $env:CCACHE_COMPILERCHECK) { $env:CCACHE_COMPILERCHECK = 'content' }
        if (-not $env:CCACHE_SLOPPINESS) { $env:CCACHE_SLOPPINESS = 'time_macros' }
    } else {
        $result.Notes += 'ccache not found in PATH.'
    }

    $disableCudaLauncher = $env:PCAI_DISABLE_CUDA_LAUNCHER -eq '1'
    if ($disableCudaLauncher) {
        $env:CMAKE_CUDA_COMPILER_LAUNCHER = ''
    }
    if (-not $env:CMAKE_C_COMPILER_LAUNCHER -or -not $env:CMAKE_CXX_COMPILER_LAUNCHER -or (-not $env:CMAKE_CUDA_COMPILER_LAUNCHER -and -not $disableCudaLauncher)) {
        $preferCcache = $env:PCAI_PREFER_CCACHE -eq '1'
        if ($preferCcache -and $result.CcacheEnabled) {
            $launcher = 'ccache'
        } elseif ($result.SccacheEnabled) {
            $launcher = 'sccache'
        } elseif ($result.CcacheEnabled) {
            $launcher = 'ccache'
        } else {
            $launcher = $null
        }

        if ($launcher) {
            if (-not $env:CMAKE_C_COMPILER_LAUNCHER) { $env:CMAKE_C_COMPILER_LAUNCHER = $launcher }
            if (-not $env:CMAKE_CXX_COMPILER_LAUNCHER) { $env:CMAKE_CXX_COMPILER_LAUNCHER = $launcher }
            if (-not $disableCudaLauncher -and -not $env:CMAKE_CUDA_COMPILER_LAUNCHER) { $env:CMAKE_CUDA_COMPILER_LAUNCHER = $launcher }
            $result.CmakeLauncher = $launcher
        }
    } else {
        $result.CmakeLauncher = $env:CMAKE_C_COMPILER_LAUNCHER
    }

    if (-not $Quiet) {
        if ($result.SccacheEnabled) {
            Write-Host 'Cache: sccache enabled' -ForegroundColor Green
        } else {
            Write-Host 'Cache: sccache not configured' -ForegroundColor DarkGray
        }
        if ($result.CcacheEnabled) {
            Write-Host 'Cache: ccache enabled' -ForegroundColor Green
        } else {
            Write-Host 'Cache: ccache not configured' -ForegroundColor DarkGray
        }
        if ($result.CmakeLauncher) {
            Write-Host "CMake compiler launcher: $($result.CmakeLauncher)" -ForegroundColor DarkGray
        }
    }

    return $result
}

if ($MyInvocation.InvocationName -ne '.') {
    Initialize-CacheEnvironment -DisableCache:$DisableCache -Quiet:$Quiet
}
