#Requires -Version 7.0
<#+
.SYNOPSIS
  Rust build helper that routes through CargoTools.

.DESCRIPTION
  Standardizes Rust builds with CargoTools env setup, sccache, and optional
  lld-link configuration. Intended for repeatable, LLM-friendly builds.
  On Windows, CargoTools discovers MSVC for profile-free builds. On other
  platforms this script uses native Cargo. See Tests/README.md for the routing
  and installed-toolchain tests.

.PARAMETER EncodedCargoArgs
  UTF-8 JSON string array encoded in Base64 for callers using pwsh -File.

.PARAMETER Path
  Working directory to run cargo from.

.PARAMETER UseLld
  Enable lld-link (CARGO_USE_LLD=1).

.PARAMETER NoLld
  Force link.exe (CARGO_USE_LLD=0).

.PARAMETER DisableCache
  Disable cache helpers (sccache/ccache) for this invocation.

.PARAMETER NativeOptimize
  Opt into host CPU tuning; qualify artifacts on their destination machine.

.PARAMETER LlmDebug
  Enable CargoTools LLM debug defaults (RUST_BACKTRACE, verbose traces).

.PARAMETER LlmOutput
  Ask CargoTools to emit LLM-friendly JSON status and cargo JSON messages.

.PARAMETER RaPreflight
  Enable rust-analyzer diagnostics during CargoTools preflight.

.PARAMETER Preflight
  Enable CargoTools preflight checks (cargo check/clippy/fmt).

.PARAMETER PreflightMode
  Preflight mode: check|clippy|fmt|all.

.PARAMETER PreflightBlocking
  Fail build if preflight fails.

.EXAMPLE
  .\Tools\Invoke-RustBuild.ps1 -Path Deploy\rust-functiongemma-train test

.EXAMPLE
  .\Tools\Invoke-RustBuild.ps1 -Path Deploy\rust-functiongemma-train --use-lld build --release
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$Path = (Get-Location).Path,
    [switch]$UseLld,
    [switch]$NoLld,
    [switch]$DisableCache,
    [switch]$NativeOptimize,
    [switch]$LlmDebug,
    [switch]$LlmOutput,
    [switch]$RaPreflight,
    [switch]$Preflight,
    [ValidateSet('check','clippy','fmt','all')]
    [string]$PreflightMode = 'check',
    [switch]$PreflightBlocking,
    [string[]]$CargoArgs,
    [string]$EncodedCargoArgs,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RemainingArgs
)

$ErrorActionPreference = 'Stop'

[string[]]$finalArgs = @()
if ($PSBoundParameters.ContainsKey('EncodedCargoArgs')) {
    if ($CargoArgs -or $RemainingArgs) {
        throw 'EncodedCargoArgs cannot be combined with direct Cargo arguments.'
    }
    $encodedJson = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($EncodedCargoArgs))
    $finalArgs = [Text.Json.JsonSerializer]::Deserialize($encodedJson, [string[]])
    if ($finalArgs -contains $null) { throw 'Cargo argument entries must be strings.' }
} else {
    if ($CargoArgs) { $finalArgs += $CargoArgs }
    if ($RemainingArgs) { $finalArgs += $RemainingArgs }
}
if (-not $finalArgs -or $finalArgs.Count -eq 0) {
    throw 'No cargo arguments provided. Use -CargoArgs @(''check'') or pass cargo arguments after the script parameters.'
}

$nativeBuildFlagsHelper = Join-Path $PSScriptRoot 'PcaiNativeBuildFlags.ps1'
if (Test-Path -LiteralPath $nativeBuildFlagsHelper -PathType Leaf) {
    . $nativeBuildFlagsHelper
}

if ($DisableCache) {
    Disable-PcaiBuildCompilerCaches
}

$pcaiModuleBootstrap = Join-Path $PSScriptRoot 'PcaiModuleBootstrap.ps1'
if (Test-Path -LiteralPath $pcaiModuleBootstrap) {
    . $pcaiModuleBootstrap
}

$script:UseCargoTools = $false
$cargoToolsManifest = if ($IsWindows -and (Get-Command Resolve-PcaiModuleManifestPath -ErrorAction SilentlyContinue)) {
    Resolve-PcaiModuleManifestPath -ModuleName 'CargoTools' -RepoRoot (Split-Path -Parent $PSScriptRoot)
}

if ($cargoToolsManifest) {
    if (-not (Get-Module CargoTools)) {
        Import-Module -Name $cargoToolsManifest -ErrorAction Stop | Out-Null
    }
    $script:UseCargoTools = $true
} elseif ($IsWindows) {
    Write-Warning 'CargoTools module not found. Falling back to direct cargo invocation.'
}

$versionScript = Join-Path $PSScriptRoot 'Get-BuildVersion.ps1'
if (Test-Path -LiteralPath $versionScript) {
    try {
        & $versionScript -SetEnv -Quiet | Out-Null
    } catch {
        Write-Verbose "Build version initialization failed: $($_.Exception.Message)"
    }
}

# The optional LLVM/MSVC discovery uses Windows drive paths.
if ($IsWindows) {
    $llvmBin = 'C:\Program Files\LLVM\bin'
    $lldPath = Join-Path $llvmBin 'lld-link.exe'
    if (Test-Path $lldPath) {
        if (-not $env:CARGO_LLD_PATH) { $env:CARGO_LLD_PATH = $lldPath }
        if ($env:PATH -notlike "*${llvmBin}*") {
            $env:PATH = "$llvmBin;$env:PATH"
        }
    }
    $libclangDll = Join-Path $llvmBin 'libclang.dll'
    if (Test-Path $libclangDll) {
        $env:LIBCLANG_PATH = $llvmBin
    }
}

# Let CargoTools choose the best linker by default. Only override when the
# caller explicitly requests lld-link or disables it for a problematic project.
if ($UseLld) { $env:CARGO_USE_LLD = '1' }
if ($NoLld) { $env:CARGO_USE_LLD = '0' }
if ($env:CARGO_USE_LLD) {
    $env:PCAI_USE_LLD = $env:CARGO_USE_LLD
}

# Configure CUDA environment for candle-core/cudarc builds
$cudaHelper = Join-Path $PSScriptRoot 'Initialize-CudaEnvironment.ps1'
if (Test-Path $cudaHelper) {
    . $cudaHelper
    $cudaInfo = Initialize-CudaEnvironment -Quiet
    if ($cudaInfo.Found) {
        Write-Verbose "CUDA environment configured: $($cudaInfo.CudaPath)"
    }
} else {
    Write-Verbose "CUDA helper not found at $cudaHelper"
}

# Normalize CMake environment for crates that use cmake/cc build scripts
$cmakeHelper = Join-Path $PSScriptRoot 'Initialize-CmakeEnvironment.ps1'
if (Test-Path $cmakeHelper) {
    . $cmakeHelper
    $cmakeInfo = Initialize-CmakeEnvironment -Quiet
    if ($cmakeInfo.Found -and $cmakeInfo.CmakeRoot) {
        Write-Verbose "CMake environment configured: $($cmakeInfo.CmakeRoot)"
    }
} else {
    Write-Verbose "CMake helper not found at $cmakeHelper"
}

# Configure cache helpers (sccache/ccache) for Rust + C/C++ builds
$cacheHelper = Join-Path $PSScriptRoot 'Initialize-CacheEnvironment.ps1'
if (Test-Path $cacheHelper) {
    . $cacheHelper
    $cacheInfo = Initialize-CacheEnvironment -DisableCache:$DisableCache -Quiet
    if ($cacheInfo.SccacheEnabled) { Write-Verbose 'sccache enabled' }
    if ($cacheInfo.CcacheEnabled) { Write-Verbose 'ccache enabled' }
} else {
    Write-Verbose "Cache helper not found at $cacheHelper"
}

# Default: do not use lld unless explicitly requested
if ($Preflight) {
    $env:CARGO_PREFLIGHT = '1'
    $env:CARGO_PREFLIGHT_MODE = $PreflightMode
} else {
    $env:CARGO_PREFLIGHT = '0'
}

# rust-analyzer preflight remains caller-driven; otherwise defer to CargoTools
# or environment defaults so CI/agent policies do not get overridden here.
if ($RaPreflight) {
    $env:CARGO_RA_PREFLIGHT = '1'
}

if ($PreflightBlocking) {
    $env:CARGO_PREFLIGHT_BLOCKING = '1'
}

if (Get-Command Resolve-PcaiMachineBuildJobs -ErrorAction SilentlyContinue) {
    $jobPolicy = Resolve-PcaiMachineBuildJobs -RepoRoot (Split-Path -Parent $PSScriptRoot) -Apply
    if ($jobPolicy.Applied) {
        Write-Verbose "Applied machine profile CARGO_BUILD_JOBS=$($jobPolicy.EffectiveBuildJobs)"
    }
}

if ($NativeOptimize) {
    $nativeOptimization = Enable-PcaiNativeBuildOptimization
    Write-Verbose "Explicit CPU target: $($nativeOptimization.CpuTarget); destination qualification required"
}

$wrapperArgs = @()
if ($LlmDebug) { $wrapperArgs += '--llm-debug' }
if ($LlmOutput) { $wrapperArgs += '--llm-output' }
if ($UseLld) { $wrapperArgs += '--use-lld' }
if ($NoLld) { $wrapperArgs += '--no-lld' }

$wrapperArgs += @($finalArgs)

$resolvedPath = Resolve-Path -LiteralPath $Path -ErrorAction Stop

Push-Location $resolvedPath.Path
try {
    if ($script:UseCargoTools) {
        $wrapperExitCode = $null
        Invoke-CargoWrapper @wrapperArgs | ForEach-Object {
            if ($_ -is [int]) {
                $wrapperExitCode = $_
            } else {
                $_
            }
        }

        $effectiveExitCode = if ($null -ne $wrapperExitCode) {
            [int]$wrapperExitCode
        } elseif ($LASTEXITCODE -is [int]) {
            [int]$LASTEXITCODE
        } elseif ($?) {
            0
        } else {
            1
        }

        if ($effectiveExitCode -ne 0) { exit $effectiveExitCode }
    } else {
        $cargoCommand = Get-Command cargo -ErrorAction SilentlyContinue
        if (-not $cargoCommand) {
            throw 'cargo not found on PATH. Install Rust and ensure cargo is available.'
        }

        $cargoPath = $cargoCommand.Path
        # In some environments cargo is wrapped by a PowerShell script that may
        # enforce extra preflight checks. Prefer the rustup cargo.exe directly.
        if ($cargoPath -and $cargoPath.EndsWith('.ps1', [System.StringComparison]::OrdinalIgnoreCase)) {
            $candidateCargoExe = Join-Path $HOME '.cargo\bin\cargo.exe'
            if (Test-Path -LiteralPath $candidateCargoExe) {
                $cargoPath = $candidateCargoExe
            }
        }

        & $cargoPath @finalArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
} finally {
    Pop-Location
}
