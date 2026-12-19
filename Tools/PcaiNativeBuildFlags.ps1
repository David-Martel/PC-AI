#Requires -Version 7.0

function Disable-PcaiBuildCompilerCaches {
    <#
    .SYNOPSIS
    Prevents build initialization from re-enabling compiler caches in this process.
    #>
    [CmdletBinding()]
    param()
    $env:SCCACHE_DISABLE = '1'
    $env:CCACHE_DISABLE = '1'
    $env:RUSTC_WRAPPER = $null
    $env:CMAKE_C_COMPILER_LAUNCHER = $null
    $env:CMAKE_CXX_COMPILER_LAUNCHER = $null
    $env:CMAKE_CUDA_COMPILER_LAUNCHER = $null
}

function Resolve-PcaiMachineBuildJobs {
    <#
    .SYNOPSIS
    Resolves and optionally applies the host's declared maxNativeBuildJobs cap.
    .DESCRIPTION
    Reads Config/machine-profiles/<host>.json when present. Never invents a cap
    for hosts without a profile or with invalid values, and preserves an
    explicit caller CARGO_BUILD_JOBS override.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [string]$RepoRoot,
        [string]$HostName = [Environment]::MachineName,
        [switch]$Apply
    )

    $normalizedHost = if ([string]::IsNullOrWhiteSpace($HostName)) { '' } else { $HostName.Trim().ToLowerInvariant() }
    $existingJobs = [Environment]::GetEnvironmentVariable('CARGO_BUILD_JOBS', 'Process')
    $hasExisting = -not [string]::IsNullOrWhiteSpace($existingJobs)

    $profilePath = if ($normalizedHost) {
        Join-Path $RepoRoot (Join-Path 'Config\machine-profiles' "$normalizedHost.json")
    } else {
        $null
    }

    $cap = $null
    $resolvedProfile = $null
    if ($profilePath -and (Test-Path -LiteralPath $profilePath -PathType Leaf)) {
        try {
            $parsed = Get-Content -LiteralPath $profilePath -Raw -Encoding UTF8 | ConvertFrom-Json -ErrorAction Stop
            if ($parsed.buildPolicy -and $null -ne $parsed.buildPolicy.maxNativeBuildJobs) {
                $candidate = 0
                if ([int]::TryParse([string]$parsed.buildPolicy.maxNativeBuildJobs, [ref]$candidate) -and
                    $candidate -ge 1 -and $candidate -le 64 -and
                    [string]$parsed.buildPolicy.maxNativeBuildJobs -match '^\d+$') {
                    $cap = $candidate
                    $resolvedProfile = $profilePath
                }
            }
        } catch {
            $cap = $null
            $resolvedProfile = $null
        }
    }

    $applied = $false
    if ($Apply -and $null -ne $cap -and -not $hasExisting) {
        $env:CARGO_BUILD_JOBS = [string]$cap
        $applied = $true
    }

    [pscustomobject]@{
        HostName           = $normalizedHost
        ProfilePath        = $resolvedProfile
        MaxNativeBuildJobs = $cap
        Applied            = $applied
        PreservedExisting  = $hasExisting
        EffectiveBuildJobs = [Environment]::GetEnvironmentVariable('CARGO_BUILD_JOBS', 'Process')
    }
}

function Get-PcaiExplicitCpuTarget {
    param([string[]]$Arguments)
    for ($index = 0; $index -lt $Arguments.Count; $index++) {
        $argument = $Arguments[$index]
        if ($argument -match '^(?:-C|--codegen=)target-cpu=(.+)$') { return $Matches[1] }
        if ($argument -in @('-C', '--codegen') -and $index + 1 -lt $Arguments.Count -and
            $Arguments[$index + 1] -match '^target-cpu=(.+)$') { return $Matches[1] }
    }
    return $null
}

function Enable-PcaiNativeBuildOptimization {
    <#
    .SYNOPSIS
    Enables explicit host CPU tuning without replacing a selected CPU target.
    .DESCRIPTION
    Changes this build process only. Resulting native-target binaries require
    qualification on their destination machine. Encoded Cargo flags take
    precedence over RUSTFLAGS and retain their original argument boundaries.
    #>
    [CmdletBinding()]
    param()

    if ($env:CARGO_ENCODED_RUSTFLAGS) {
        $arguments = [Collections.Generic.List[string]]::new()
        foreach ($argument in $env:CARGO_ENCODED_RUSTFLAGS.Split([char]31)) {
            $arguments.Add($argument)
        }
        $cpu = Get-PcaiExplicitCpuTarget -Arguments $arguments.ToArray()
        if (-not $cpu) {
            $arguments.Add('-C')
            $arguments.Add('target-cpu=native')
        }
        $env:CARGO_ENCODED_RUSTFLAGS = $arguments -join [char]31
    } else {
        $cpu = Get-PcaiExplicitCpuTarget -Arguments ([string]$env:RUSTFLAGS -split '\s+')
        if (-not $cpu) {
            $env:RUSTFLAGS = "$($env:RUSTFLAGS) -C target-cpu=native".Trim()
        }
    }
    $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = '1'
    [pscustomobject]@{
        CpuTarget = if ($cpu) { $cpu } else { 'native' }
        Host = [Environment]::MachineName
        Architecture = [Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture.ToString()
        ReleaseCodegenUnits = 1
    }
}
