#Requires -Version 7.0
<#
.SYNOPSIS
    Unified build orchestrator for PC_AI native components.

.DESCRIPTION
    Consolidates all build processes into a single entry point with well-defined
    output folders, clear progress messaging, and artifact manifests.

    Output Structure:
        .pcai/
        └── build/
            ├── artifacts/           # Final distributable binaries
            │   ├── pcai-llamacpp/   # llamacpp backend binaries
            │   ├── pcai-mistralrs/  # mistralrs backend binaries
            │   └── manifest.json    # Build manifest with hashes
            ├── logs/                # Build logs (timestamped)
            └── packages/            # Release packages (ZIPs)

.PARAMETER Component
    Which component(s) to build:
    - inference: pcai-inference (llamacpp + mistralrs backends)
    - llamacpp: pcai-inference llamacpp backend only
    - mistralrs: pcai-inference mistralrs backend only
    - functiongemma: FunctionGemma runtime + train crates
    - functiongemma-router-data: Generate FunctionGemma router training dataset
    - functiongemma-token-cache: Build FunctionGemma token cache artifacts
    - functiongemma-train: Run FunctionGemma training via rust-functiongemma-train
    - functiongemma-eval: Run FunctionGemma evaluation harness via Rust CLI
    - media: pcai-media Janus-Pro media agent (FFI DLL + HTTP server)
    - tui: PcaiChatTui .NET chat terminal UI
    - pcainative: PcaiNative .NET interop wrapper
    - servicehost: PcaiServiceHost .NET host binary
    - nukenul: Hybrid Rust/C# NukeNul utility (external repo preferred)
    - lint: Run repository lint checks only
    - format: Run formatting checks only
    - fix: Apply automated formatting/fixes where supported
    - deps: Refresh and validate Rust dependency graph/cache state
    - media-convert: Run GGUF model conversion via AI-Media Python toolchain
    - test: Run Rust + PowerShell test suites (unit, functional, GPU unit tests)
    - benchmark: Run media pipeline benchmarks via Tests/Benchmarks/Benchmarks.Media.ps1
    - native: .NET native toolchain (pcainative + servicehost + tui)
    - all: All components (default)

.PARAMETER Configuration
    Build configuration: Debug or Release (default: Release)

.PARAMETER EnableCuda
    Enable CUDA GPU acceleration for supported backends.

.PARAMETER Clean
    Clean all build artifacts before building.

.PARAMETER Package
    Create distributable ZIP packages after building.

.PARAMETER RunTests
    Run component-aligned post-build tests.

.PARAMETER SkipTests
    Skip running tests after build even if -RunTests is provided.

.PARAMETER Deploy
    Create a deployable aggregate bundle in addition to per-component packages.

.PARAMETER CargoTools
    CargoTools integration mode:
    - auto: use CargoTools when available (default)
    - enabled: require CargoTools and fail if unavailable
    - disabled: do not import/use CargoTools defaults

.PARAMETER CargoPreflight
    Enable CargoTools preflight checks for Rust builds.

.PARAMETER CargoPreflightMode
    CargoTools preflight mode: check, clippy, fmt, all.

.PARAMETER SyncCargoDefaults
    Persist CargoTools default Cargo/rustfmt/clippy settings to user config files.
    Disabled by default to avoid mutating developer workstation state implicitly.

.PARAMETER NativeOptimize
    Opt into host CPU tuning. Native-target artifacts need destination-machine qualification.

.PARAMETER DisableCache
    Disable compiler cache helpers for this build process.

.PARAMETER NuGetConfigPath
    Explicit private NuGet restore configuration; never auto-select a repo-local credential file.

.PARAMETER FunctionGemmaArgs
    Optional passthrough arguments for FunctionGemma operation components:
    functiongemma-router-data, functiongemma-token-cache, functiongemma-train, functiongemma-eval.

.PARAMETER LintProfile
    Lint/format profile selector used by lint/format/fix components:
    all, rust-check, rust-clippy, rust-fmt, rust-inference-check,
    rust-inference-clippy, rust-inference-fmt, dotnet-format, powershell, docs, astgrep, toml,
    rag-quality, ratchet. `ratchet` runs Tools/Quality/Invoke-QualityRatchet.ps1 (counts of risky
    patterns versus Config/quality-baseline.json; fails when any count rises).

.PARAMETER DependencyStrategy
    Rust dependency lock behavior for Cargo commands that resolve dependencies:
    - locked: pass --locked (default, cache-friendly)
    - frozen: pass --frozen
    - update: allow dependency updates (no lock flag)
    Cargo fmt does not accept these flags.

.PARAMETER AutoFix
    Apply auto-fixes where supported (ast-grep update, formatters, dotnet format write mode).

.PARAMETER SkipQualityGate
    Skip pre-build ast-grep quality gate for non-lint components.

.PARAMETER AllowMissingTools
    Local-development escape hatch for lint. By default lint FAILS when ast-grep or PSScriptAnalyzer is
    not installed, because a check that silently skips cannot fail. With this switch the missing tool's
    check is skipped with a loud warning and the run can still pass. Never use it in CI.

.PARAMETER Verbose
    Show detailed build output.

.EXAMPLE
    .\Build.ps1 -Component inference -EnableCuda
    Build pcai-inference with CUDA support.

.EXAMPLE
    .\Build.ps1 -Clean -Package
    Clean build all components and create release packages.

.EXAMPLE
    .\Build.ps1 -Component llamacpp -Configuration Debug
    Debug build of llamacpp backend only.

.EXAMPLE
    .\Build.ps1 -Component functiongemma-router-data
    Generate FunctionGemma router dataset using unified orchestration defaults.

.EXAMPLE
    .\Build.ps1 -Component functiongemma-train
    Run FunctionGemma training using default config and dataset paths.

.EXAMPLE
    .\Build.ps1 -Component nukenul
    Build the NukeNul hybrid Rust + C# utility from `NUKENUL_ROOT` or `C:\codedev\nukenul`.

.EXAMPLE
    .\Build.ps1 -Component lint -LintProfile all
    Run repository lint checks only.

.EXAMPLE
    .\Build.ps1 -Component format -LintProfile rust-fmt
    Run Rust formatting checks only.

.EXAMPLE
    .\Build.ps1 -Component fix -LintProfile all -AutoFix
    Apply automated code/document fixes where toolchains support write mode.

.EXAMPLE
    .\Build.ps1 -Component media -EnableCuda
    Build pcai-media DLL + pcai-media-server with full CUDA/cuDNN/flash-attn/nvml features.
    Detects GPU compute capabilities automatically and sets CUDA_COMPUTE_CAPS.
    Deploys to bin/ and creates symlinks in ~/bin/.

.EXAMPLE
    .\Build.ps1 -Component media-convert
    Run Janus-Pro GGUF model conversion via AI-Media/.venv Python toolchain.

.EXAMPLE
    .\Build.ps1 -Component test
    Run Rust unit tests (pcai-media, pcai-media-model, pcai-inference) and
    PowerShell Pester suites (PC-AI.Gpu.Tests, PC-AI.Media.Tests).

.EXAMPLE
    .\Build.ps1 -Component benchmark
    Run media pipeline performance benchmarks via Tests/Benchmarks/Benchmarks.Media.ps1.

.EXAMPLE
    .\Build.ps1 -Component all -EnableCuda -Configuration Release -Package
    Full release build with CUDA, RUSTFLAGS="-D warnings", auto-detected compute caps,
    all features enabled, and packaged ZIP artifacts.
#>

[CmdletBinding()]
param(
    [ValidateSet('inference', 'llamacpp', 'mistralrs', 'functiongemma', 'functiongemma-router-data', 'functiongemma-token-cache', 'functiongemma-train', 'functiongemma-eval', 'media', 'media-convert', 'tui', 'pcainative', 'servicehost', 'nukenul', 'lint', 'format', 'fix', 'deps', 'native', 'test', 'benchmark', 'all')]
    [string]$Component = 'all',

    [ValidateSet('Debug', 'Release')]
    [string]$Configuration = 'Release',

    [switch]$EnableCuda,
    [switch]$Clean,
    [switch]$Package,
    [switch]$RunTests,
    [switch]$SkipTests,
    [switch]$Deploy,
    [ValidateSet('auto', 'enabled', 'disabled')]
    [string]$CargoTools = 'auto',
    [switch]$CargoPreflight,
    [ValidateSet('check', 'clippy', 'fmt', 'all')]
    [string]$CargoPreflightMode = 'check',
    [switch]$SyncCargoDefaults,
    [switch]$NativeOptimize,
    [switch]$DisableCache,
    [string]$NuGetConfigPath,
    [string[]]$FunctionGemmaArgs = @(),
    [ValidateSet('all', 'rust-check', 'rust-clippy', 'rust-fmt', 'rust-inference-check', 'rust-inference-clippy', 'rust-inference-fmt', 'dotnet-format', 'powershell', 'docs', 'astgrep', 'toml', 'rag-quality', 'ratchet')]
    [string]$LintProfile = 'all',
    [ValidateSet('locked', 'frozen', 'update')]
    [string]$DependencyStrategy = 'locked',
    [switch]$AutoFix,
    [switch]$SkipQualityGate,
    [switch]$AllowMissingTools,
    [switch]$Quiet
)

$ErrorActionPreference = 'Stop'
$script:StartTime = Get-Date
$script:ProjectRoot = $PSScriptRoot
$script:ArtifactsRoot = if ($env:PCAI_ARTIFACTS_ROOT) {
    $env:PCAI_ARTIFACTS_ROOT
} else {
    Join-Path $script:ProjectRoot '.pcai'
}
$script:BuildRoot = Join-Path $script:ArtifactsRoot 'build'
$script:BuildArtifactsDir = Join-Path $script:BuildRoot 'artifacts'
$script:BuildLogsDir = Join-Path $script:BuildRoot 'logs'
$script:BuildPackagesDir = Join-Path $script:BuildRoot 'packages'
$script:BuildDeployDir = Join-Path $script:BuildRoot 'deploy'
$script:BuildPackageComponents = @('pcai-llamacpp', 'pcai-mistralrs', 'functiongemma', 'pcai-chattui', 'pcai-native', 'pcai-servicehost', 'nukenul')
$script:QuietMode = $Quiet.IsPresent
$script:CargoToolsEnabled = $false
$script:RustBuildWrapper = Join-Path $script:ProjectRoot 'Tools\Invoke-RustBuild.ps1'
$script:DependencyStrategy = $DependencyStrategy
$script:PcaiModuleBootstrap = Join-Path $script:ProjectRoot 'Tools\PcaiModuleBootstrap.ps1'
$script:NukeNulRootCandidates = @(
    $env:NUKENUL_ROOT,
    'C:\codedev\nukenul',
    (Join-Path $script:ProjectRoot 'Native\NukeNul')
) | Where-Object { $_ }

if (Test-Path -LiteralPath $script:PcaiModuleBootstrap) {
    . $script:PcaiModuleBootstrap
}
$script:NativeBuildFlagsPath = Join-Path $script:ProjectRoot 'Tools/PcaiNativeBuildFlags.ps1'
if (Test-Path -LiteralPath $script:NativeBuildFlagsPath -PathType Leaf) {
    . $script:NativeBuildFlagsPath
}
$script:CallerCargoBuildJobs = [Environment]::GetEnvironmentVariable('CARGO_BUILD_JOBS', 'Process')

function Resolve-NukeNulProjectRoot {
    foreach ($candidate in $script:NukeNulRootCandidates) {
        if (-not $candidate) { continue }

        $resolved = try {
            if (Test-Path -LiteralPath $candidate) {
                (Resolve-Path -LiteralPath $candidate -ErrorAction Stop).Path
            } else {
                [System.IO.Path]::GetFullPath($candidate)
            }
        } catch {
            continue
        }

        if (Test-Path -LiteralPath (Join-Path $resolved 'NukeNul.csproj')) {
            return $resolved
        }
    }

    return $null
}

function Initialize-NvidiaBuildEnvironment {
    [CmdletBinding()]
    param()

    $result = [ordered]@{
        UsedGpuModule    = $false
        CudaInitialized  = $false
        PreferredGpu     = $null
        Inventory        = @()
        Source           = $null
    }

    $gpuModule = $null
    if (Get-Command -Name Import-PcaiResolvedModule -ErrorAction SilentlyContinue) {
        try {
            $gpuModule = Import-PcaiResolvedModule -ModuleName 'PC-AI.Gpu' -RepoRoot $script:ProjectRoot -Force
        }
        catch {
            Write-BuildStep "PC-AI.Gpu import failed: $($_.Exception.Message)" 'warning'
        }
    }

    if ($gpuModule) {
        $result.UsedGpuModule = $true
        try {
            $envResult = Initialize-NvidiaEnvironment -Scope Process -Quiet
            if ($envResult.CudaPath) {
                $result.CudaInitialized = $true
                $result.Source = 'PC-AI.Gpu'
                Write-BuildStep "NVIDIA environment initialized via PC-AI.Gpu: $($envResult.CudaVersion) ($($envResult.CudaPath))" 'success'
            }
        }
        catch {
            Write-BuildStep "PC-AI.Gpu environment init failed: $($_.Exception.Message)" 'warning'
        }

        try {
            $inventory = @(Get-NvidiaGpuInventory)
            if ($inventory.Count -gt 0) {
                $preferredGpu = $inventory |
                    Sort-Object @{ Expression = { $_.MemoryTotalMB }; Descending = $true }, @{ Expression = { $_.Index } } |
                    Select-Object -First 1
                $result.Inventory = $inventory
                $result.PreferredGpu = $preferredGpu
                Write-BuildStep "Preferred NVIDIA GPU: [$($preferredGpu.Index)] $($preferredGpu.Name) ($($preferredGpu.MemoryTotalMB) MiB, CC $($preferredGpu.ComputeCapability))" 'success'
            }
        }
        catch {
            Write-BuildStep "GPU inventory query failed: $($_.Exception.Message)" 'warning'
        }
    }

    if (-not $result.CudaInitialized) {
        $cudaInitScript = Join-Path $script:ProjectRoot 'Tools\\Initialize-CudaEnvironment.ps1'
        if (Test-Path $cudaInitScript) {
            $cudaResult = & $cudaInitScript
            if ($cudaResult.Found) {
                $result.CudaInitialized = $true
                $result.Source = 'Initialize-CudaEnvironment.ps1'
                Write-BuildStep "CUDA environment initialized: $($cudaResult.SelectedVersion) (NVCC_CCBIN=$($cudaResult.NvccCcbin))" 'success'
            } else {
                Write-BuildStep 'CUDA not found - GPU build may fail' 'warning'
            }
        }
    }

    return [PSCustomObject]$result
}

function Get-CudaComputeCaps {
    [CmdletBinding()]
    param(
        [object[]]$GpuInventory
    )

    # Build a comma-separated CUDA_COMPUTE_CAPS string from GPU inventory.
    # Prefers CC reported by the GPU module; falls back to nvidia-smi -q.
    $caps = [System.Collections.Generic.List[string]]::new()

    if ($GpuInventory -and $GpuInventory.Count -gt 0) {
        foreach ($gpu in $GpuInventory) {
            $cc = $gpu.ComputeCapability
            if ($cc -and $cc -match '^\d+\.\d+$') {
                $normalized = $cc -replace '\.', ''
                if (-not $caps.Contains($normalized)) {
                    $caps.Add($normalized)
                }
            }
        }
    }

    # Fallback: parse nvidia-smi directly
    if ($caps.Count -eq 0 -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        $smiOut = & nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null
        foreach ($line in $smiOut) {
            $trimmed = $line.Trim()
            if ($trimmed -match '^\d+\.\d+$') {
                $normalized = $trimmed -replace '\.', ''
                if (-not $caps.Contains($normalized)) {
                    $caps.Add($normalized)
                }
            }
        }
    }

    if ($caps.Count -eq 0) { return $null }
    return ($caps | Sort-Object) -join ','
}

function Set-ReleaseBuildFlags {
    [CmdletBinding()]
    param(
        [string]$Configuration,
        [string]$CudaComputeCaps
    )

    if ($Configuration -eq 'Release') {
        # Treat warnings as errors for release builds.
        # Preserve any existing RUSTFLAGS the caller may have set.
        $existingFlags = $env:RUSTFLAGS
        if ($existingFlags -and $existingFlags -notmatch '-D\s+warnings') {
            $env:RUSTFLAGS = "$existingFlags -D warnings"
        } elseif (-not $existingFlags) {
            $env:RUSTFLAGS = '-D warnings'
        }
        if ($NativeOptimize) {
            . (Join-Path $script:ProjectRoot 'Tools/PcaiNativeBuildFlags.ps1')
            $script:NativeOptimization = Enable-PcaiNativeBuildOptimization
            Write-BuildStep "Explicit CPU target: $($script:NativeOptimization.CpuTarget); destination qualification required" 'success'
        }
        Write-BuildStep "RUSTFLAGS (release): $($env:RUSTFLAGS)" 'success'
    }

    if ($CudaComputeCaps) {
        $env:CUDA_COMPUTE_CAPS = $CudaComputeCaps
        Write-BuildStep "CUDA_COMPUTE_CAPS: $CudaComputeCaps" 'success'
    }
}

function Set-BuildAccelerationEnvironment {
    [CmdletBinding()]
    param()

    # Ninja: use as CMake generator if available (faster than MSBuild for C/C++)
    if (-not $env:CMAKE_GENERATOR) {
        if (Get-Command ninja -ErrorAction SilentlyContinue) {
            $env:CMAKE_GENERATOR = 'Ninja'
            Write-BuildStep 'Build acceleration: Ninja generator detected, CMAKE_GENERATOR=Ninja' 'success'
        } elseif (Get-Command 'ninja.exe' -ErrorAction SilentlyContinue) {
            $env:CMAKE_GENERATOR = 'Ninja'
            Write-BuildStep 'Build acceleration: Ninja generator detected, CMAKE_GENERATOR=Ninja' 'success'
        } else {
            Write-BuildStep 'Ninja not found; using default CMake generator (install via winget install Ninja-build.Ninja)' 'warning'
        }
    } else {
        Write-BuildStep "CMAKE_GENERATOR already set: $($env:CMAKE_GENERATOR)" 'skip'
    }

    if ($DisableCache -or $env:PCAI_DISABLE_CACHE -eq '1') {
        . (Join-Path $script:ProjectRoot 'Tools/PcaiNativeBuildFlags.ps1')
        Disable-PcaiBuildCompilerCaches
        Write-BuildStep 'Compiler caches disabled for this build process' 'success'
        return
    }

    # ccache: C/C++ compiler launcher for clang/gcc builds (e.g. candle native code)
    if (-not $env:CMAKE_C_COMPILER_LAUNCHER) {
        if (Get-Command ccache -ErrorAction SilentlyContinue) {
            $env:CMAKE_C_COMPILER_LAUNCHER = 'ccache'
            $env:CMAKE_CXX_COMPILER_LAUNCHER = 'ccache'
            Write-BuildStep 'Build acceleration: ccache found, CMAKE_C/CXX_COMPILER_LAUNCHER=ccache' 'success'
        } else {
            Write-BuildStep 'ccache not found; C/C++ incremental compilation not accelerated' 'warning'
        }
    } else {
        Write-BuildStep "CMAKE_C_COMPILER_LAUNCHER already set: $($env:CMAKE_C_COMPILER_LAUNCHER)" 'skip'
    }

    # Guard SCCACHE_DIR and CARGO_TARGET_DIR against missing drive roots (e.g. hosts without T:).
    $isWindowsHost = [System.Environment]::OSVersion.Platform -eq [System.PlatformID]::Win32NT
    $testPathRootAccessible = {
        param([string]$Candidate)
        if ([string]::IsNullOrWhiteSpace($Candidate)) { return $true }
        if ($Candidate -match '^[A-Za-z]:[\\/]') {
            if ($isWindowsHost) {
                return [System.IO.Directory]::Exists($Candidate.Substring(0, 3))
            }
            return $false
        }
        $root = [System.IO.Path]::GetPathRoot($Candidate)
        if (-not [string]::IsNullOrWhiteSpace($root)) {
            return [System.IO.Directory]::Exists($root)
        }
        return $true
    }
    if (-not [string]::IsNullOrWhiteSpace($env:SCCACHE_DIR) -and -not (& $testPathRootAccessible $env:SCCACHE_DIR)) {
        $sccacheFallback = if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
            Join-Path $env:LOCALAPPDATA 'RustCache\sccache'
        } elseif (-not [string]::IsNullOrWhiteSpace($env:XDG_CACHE_HOME)) {
            Join-Path $env:XDG_CACHE_HOME 'pcai/sccache'
        } elseif (-not [string]::IsNullOrWhiteSpace($HOME)) {
            Join-Path $HOME '.cache/pcai/sccache'
        } else {
            Join-Path ([System.IO.Path]::GetTempPath()) 'pcai-sccache'
        }
        $originalSccacheDir = $env:SCCACHE_DIR
        $env:SCCACHE_DIR = $sccacheFallback
        Write-BuildStep "SCCACHE_DIR root missing ('$originalSccacheDir'); redirected to $($env:SCCACHE_DIR)" 'warning'
    }
    if (-not [string]::IsNullOrWhiteSpace($env:CARGO_TARGET_DIR) -and -not (& $testPathRootAccessible $env:CARGO_TARGET_DIR)) {
        $targetFallback = if (-not [string]::IsNullOrWhiteSpace($script:ArtifactsRoot)) {
            Join-Path $script:ArtifactsRoot 'cargo-target'
        } else {
            Join-Path ([System.IO.Path]::GetTempPath()) 'pcai-cargo-target'
        }
        $originalTargetDir = $env:CARGO_TARGET_DIR
        $env:CARGO_TARGET_DIR = $targetFallback
        Write-BuildStep "CARGO_TARGET_DIR root missing ('$originalTargetDir'); redirected to $($env:CARGO_TARGET_DIR)" 'warning'
    }

    # sccache verification (for Rust)
    if ($env:RUSTC_WRAPPER) {
        $sccacheRunning = $false
        if ($env:RUSTC_WRAPPER -match '(^|[\\/])sccache(?:\.exe)?$|^sccache$') {
            $sccacheRunning = (Get-Command sccache -ErrorAction SilentlyContinue) -ne $null
        }
        if ($sccacheRunning) {
            if ($env:PCAI_ALLOW_INCREMENTAL_WITH_SCCACHE -ne '1') {
                $env:CARGO_INCREMENTAL = '0'
                Write-BuildStep 'Build acceleration: CARGO_INCREMENTAL=0 (required for sccache caching)' 'success'
            }
            Write-BuildStep "sccache: active (RUSTC_WRAPPER=$($env:RUSTC_WRAPPER))" 'success'
        } else {
            Write-BuildStep "RUSTC_WRAPPER set but sccache not found on PATH: $($env:RUSTC_WRAPPER)" 'warning'
        }
    } else {
        # Try to locate sccache even if not configured
        if (Get-Command sccache -ErrorAction SilentlyContinue) {
            $env:RUSTC_WRAPPER = 'sccache'
            if ($env:PCAI_ALLOW_INCREMENTAL_WITH_SCCACHE -ne '1') {
                $env:CARGO_INCREMENTAL = '0'
                Write-BuildStep 'Build acceleration: CARGO_INCREMENTAL=0 (required for sccache caching)' 'success'
            }
            Write-BuildStep 'Build acceleration: sccache found on PATH, RUSTC_WRAPPER=sccache' 'success'
        } else {
            Write-BuildStep 'sccache not configured; Rust incremental builds rely on cargo cache only' 'warning'
        }
    }

    # lld-link: verify the fast linker is available (configured via .cargo/config.toml)
    if (Get-Command lld-link -ErrorAction SilentlyContinue) {
        Write-BuildStep 'Build acceleration: lld-link available (fast linker)' 'success'
    } elseif (Get-Command 'lld-link.exe' -ErrorAction SilentlyContinue) {
        Write-BuildStep 'Build acceleration: lld-link.exe available (fast linker)' 'success'
    } else {
        Write-BuildStep 'lld-link not found; using default MSVC linker (install LLVM for faster linking)' 'warning'
    }
}

function New-HomeBinSymlink {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [string]$TargetPath,
        [Parameter(Mandatory)]
        [string]$LinkName
    )

    $homeBinDir = Join-Path $HOME 'bin'
    if (-not (Test-Path -LiteralPath $homeBinDir)) {
        New-Item -ItemType Directory -Path $homeBinDir -Force | Out-Null
        Write-BuildStep "Created ~/bin directory: $homeBinDir" 'success'
    }

    $linkPath = Join-Path $homeBinDir $LinkName
    if (-not (Test-Path -LiteralPath $TargetPath -PathType Leaf)) {
        Write-BuildStep "Symlink target not found, skipping ~/bin/$LinkName -> $TargetPath" 'warning'
        return
    }

    try {
        if (Test-Path -LiteralPath $linkPath) {
            Remove-Item -LiteralPath $linkPath -Force -ErrorAction SilentlyContinue
        }
        New-Item -ItemType SymbolicLink -Path $linkPath -Target $TargetPath -Force | Out-Null
        Write-BuildStep "Symlink: ~/bin/$LinkName -> $TargetPath" 'success'
    } catch {
        # Symlink creation can fail if not running as admin; fall back to file copy
        Write-BuildStep "Symlink creation failed (need admin?), copying instead: $($_.Exception.Message)" 'warning'
        try {
            Copy-Item -LiteralPath $TargetPath -Destination $linkPath -Force
            Write-BuildStep "Fallback copy: ~/bin/$LinkName <- $TargetPath" 'success'
        } catch {
            Write-BuildStep "Fallback copy also failed: $($_.Exception.Message)" 'error'
        }
    }
}

#region Output Formatting

function Write-BuildHeader {
    param([string]$Message)
    if ($script:QuietMode) { return }
    $line = '=' * 70
    Write-Host "`n$line" -ForegroundColor Cyan
    Write-Host " $Message" -ForegroundColor Cyan
    Write-Host "$line" -ForegroundColor Cyan
}

function Write-BuildPhase {
    param([string]$Phase, [string]$Description)
    if ($script:QuietMode) { return }
    $elapsed = (Get-Date) - $script:StartTime
    Write-Host "`n[$($elapsed.ToString('mm\:ss'))] " -ForegroundColor DarkGray -NoNewline
    Write-Host "PHASE: $Phase" -ForegroundColor Yellow
    if ($Description) {
        Write-Host "        $Description" -ForegroundColor DarkGray
    }
}

function Write-BuildStep {
    param([string]$Step, [string]$Status = 'running')
    if ($script:QuietMode -and $Status -notin @('warning', 'error')) { return }
    $symbol = switch ($Status) {
        'running' { '[..]' }
        'success' { '[OK]' }
        'warning' { '[!!]' }
        'error' { '[XX]' }
        'skip' { '[--]' }
        default { '[..]' }
    }
    $color = switch ($Status) {
        'running' { 'White' }
        'success' { 'Green' }
        'warning' { 'Yellow' }
        'error' { 'Red' }
        'skip' { 'DarkGray' }
        default { 'White' }
    }
    Write-Host "  $symbol " -ForegroundColor $color -NoNewline
    Write-Host $Step
}

function Format-InvariantString {
    param(
        [Parameter(Mandatory)]
        [string]$Template,
        [Parameter(Mandatory)]
        [object[]]$Args
    )

    return [string]::Format([System.Globalization.CultureInfo]::InvariantCulture, $Template, $Args)
}

function Get-DotnetPublishDefaults {
    param(
        [Parameter(Mandatory)]
        [string]$Configuration
    )

    $args = @(
        '--nologo',
        '-maxcpucount',
        '-p:BuildInParallel=true',
        '-p:UseSharedCompilation=true'
    )

    if ($NuGetConfigPath) {
        if (-not (Test-Path -LiteralPath $NuGetConfigPath -PathType Leaf)) {
            throw "Explicit NuGet configuration is not a file: $NuGetConfigPath"
        }
        $resolvedConfig = Resolve-Path -LiteralPath $NuGetConfigPath -ErrorAction Stop
        if ($resolvedConfig.Provider.Name -ne 'FileSystem') { throw 'NuGet configuration must be a filesystem file.' }
        $args += "-p:RestoreConfigFile=$($resolvedConfig.ProviderPath)"
    }

    if ($Configuration -eq 'Release') {
        $args += @(
            '-p:TieredCompilation=true',
            '-p:TieredPGO=true',
            '-p:PublishReadyToRun=true',
            '-p:ReadyToRunUseCrossgen2=true'
        )
    }

    return $args
}

function Write-BuildResult {
    param(
        [string]$Component,
        [bool]$Success,
        [TimeSpan]$Duration,
        [string[]]$Artifacts
    )
    $status = if ($Success) { 'SUCCESS' } else { 'FAILED' }
    $color = if ($Success) { 'Green' } else { 'Red' }

    if ($script:QuietMode) { return }

    Write-Host "`n  $Component build: " -NoNewline
    Write-Host $status -ForegroundColor $color -NoNewline
    Write-Host " ($($Duration.ToString('mm\:ss')))"

    if ($Artifacts -and @($Artifacts).Count -gt 0) {
        Write-Host '  Artifacts:' -ForegroundColor DarkGray
        foreach ($artifact in $Artifacts) {
            Write-Host "    - $artifact" -ForegroundColor DarkGray
        }
    }
}

function Write-BuildSummary {
    param(
        [hashtable]$Results,
        [string]$ManifestPath
    )
    $elapsed = (Get-Date) - $script:StartTime
    $successCount = @($Results.Values | Where-Object { $_.Success }).Count
    $totalCount = $Results.Count

    Write-BuildHeader 'BUILD SUMMARY'

    Write-Host "`n  Total Time: $($elapsed.ToString('hh\:mm\:ss'))" -ForegroundColor Cyan
    Write-Host "  Components: $successCount / $totalCount succeeded" -ForegroundColor $(if ($successCount -eq $totalCount) { 'Green' } else { 'Yellow' })

    Write-Host "`n  Results:" -ForegroundColor White
    foreach ($name in $Results.Keys | Sort-Object) {
        $result = $Results[$name]
        $status = if ($result.Success) { 'OK' } else { 'FAILED' }
        $color = if ($result.Success) { 'Green' } else { 'Red' }
        Write-Host "    [$status] " -ForegroundColor $color -NoNewline
        Write-Host "$name ($($result.Duration.ToString('mm\:ss')))"
    }

    if ($ManifestPath -and (Test-Path $ManifestPath)) {
        Write-Host "`n  Manifest: $ManifestPath" -ForegroundColor DarkGray
    }

    if (Test-Path $script:BuildArtifactsDir) {
        Write-Host "  Artifacts: $script:BuildArtifactsDir" -ForegroundColor DarkGray
    }
    if (Test-Path $script:BuildLogsDir) {
        Write-Host "  Logs: $script:BuildLogsDir" -ForegroundColor DarkGray
    }
    if (Test-Path $script:BuildPackagesDir) {
        Write-Host "  Packages: $script:BuildPackagesDir" -ForegroundColor DarkGray
    }
    if (Test-Path $script:BuildDeployDir) {
        Write-Host "  Deploy: $script:BuildDeployDir" -ForegroundColor DarkGray
    }

    Write-BuildAccelerationSummary

    Write-Host ''
}

function Write-BuildAccelerationSummary {
    if ($script:QuietMode) { return }

    Write-Host "`n  Acceleration:" -ForegroundColor White

    if ($script:CargoToolsEnabled) {
        Write-Host '    CargoTools: enabled' -ForegroundColor DarkGray
    } else {
        Write-Host '    CargoTools: disabled/unavailable' -ForegroundColor DarkGray
    }

    if ($env:RUSTC_WRAPPER) {
        Write-Host "    RUSTC_WRAPPER: $($env:RUSTC_WRAPPER)" -ForegroundColor DarkGray
    }
    if ($env:CMAKE_GENERATOR) {
        Write-Host "    CMAKE_GENERATOR: $($env:CMAKE_GENERATOR)" -ForegroundColor DarkGray
    }
    if ($env:CMAKE_C_COMPILER_LAUNCHER) {
        Write-Host "    C launcher: $($env:CMAKE_C_COMPILER_LAUNCHER)" -ForegroundColor DarkGray
    }
    if ($env:CMAKE_CXX_COMPILER_LAUNCHER) {
        Write-Host "    CXX launcher: $($env:CMAKE_CXX_COMPILER_LAUNCHER)" -ForegroundColor DarkGray
    }
    if ($env:CMAKE_CUDA_COMPILER_LAUNCHER) {
        Write-Host "    CUDA launcher: $($env:CMAKE_CUDA_COMPILER_LAUNCHER)" -ForegroundColor DarkGray
    }

    $usingSccache = $env:RUSTC_WRAPPER -and ($env:RUSTC_WRAPPER -match '(^|[\\/])sccache(?:\.exe)?$|^sccache$')
    if ($usingSccache -and (Get-Command sccache -ErrorAction SilentlyContinue)) {
        $stats = & sccache --show-stats 2>$null
        if ($LASTEXITCODE -eq 0 -and $stats) {
            foreach ($line in ($stats | Where-Object {
                        $_ -match '^(Compile requests|Compile requests executed|Cache hits|Cache misses|Cache hits rate|Compilations|Cache location|Use direct/preprocessor mode\?)'
                    })) {
                Write-Host "    $line" -ForegroundColor DarkGray
            }
        }
    }
}

#endregion

#region Version Information

function Initialize-BuildVersion {
    Write-BuildPhase 'Version' 'Extracting git metadata'

    $versionScript = Join-Path $script:ProjectRoot 'Tools\Get-BuildVersion.ps1'
    if (Test-Path $versionScript) {
        $script:VersionInfo = & $versionScript -SetEnv -Quiet
        Write-BuildStep "Version: $($script:VersionInfo.Version)" 'success'
        Write-BuildStep "Git: $($script:VersionInfo.GitHashShort) ($($script:VersionInfo.GitBranch))" 'success'
        Write-BuildStep "Type: $($script:VersionInfo.BuildType)" 'success'
        return $script:VersionInfo
    } else {
        Write-BuildStep 'Version script not found, using defaults' 'warning'
        $env:PCAI_VERSION = '0.1.0+unknown'
        $env:PCAI_BUILD_VERSION = '0.1.0+unknown'
        return $null
    }
}

#endregion

#region Toolchain Setup

function Resolve-PowerShellExecutable {
    $pwshCmd = Get-Command pwsh -ErrorAction SilentlyContinue
    if ($pwshCmd) { return $pwshCmd.Source }

    $powershellCmd = Get-Command powershell -ErrorAction SilentlyContinue
    if ($powershellCmd) { return $powershellCmd.Source }

    throw 'Neither pwsh nor powershell is available on PATH.'
}

function Initialize-PcaiMachineBuildPolicy {
    [CmdletBinding()]
    param(
        [string]$RepoRoot = $script:ProjectRoot,
        [string]$HostName = [Environment]::MachineName,
        [string]$CallerBuildJobs = $script:CallerCargoBuildJobs
    )

    $nativeFlagsPath = Join-Path $RepoRoot 'Tools/PcaiNativeBuildFlags.ps1'
    if (-not (Get-Command Resolve-PcaiMachineBuildJobs -ErrorAction SilentlyContinue) -and (Test-Path -LiteralPath $nativeFlagsPath -PathType Leaf)) {
        . $nativeFlagsPath
    }
    if (-not (Get-Command Resolve-PcaiMachineBuildJobs -ErrorAction SilentlyContinue)) {
        return $null
    }

    if (-not [string]::IsNullOrWhiteSpace($CallerBuildJobs)) {
        $env:CARGO_BUILD_JOBS = $CallerBuildJobs
        Write-BuildStep "Preserved caller CARGO_BUILD_JOBS=$CallerBuildJobs" 'skip'
        return [pscustomobject]@{
            HostName           = if ($HostName) { $HostName.Trim().ToLowerInvariant() } else { '' }
            ProfilePath        = $null
            MaxNativeBuildJobs = $null
            Applied            = $false
            PreservedExisting  = $true
            EffectiveBuildJobs = $CallerBuildJobs
        }
    }

    $preview = Resolve-PcaiMachineBuildJobs -RepoRoot $RepoRoot -HostName $HostName
    if ($null -ne $preview.MaxNativeBuildJobs) {
        $env:CARGO_BUILD_JOBS = $null
        $jobPolicy = Resolve-PcaiMachineBuildJobs -RepoRoot $RepoRoot -HostName $HostName -Apply
        if ($jobPolicy.Applied) {
            Write-BuildStep "Machine build policy: CARGO_BUILD_JOBS=$($jobPolicy.EffectiveBuildJobs) (from $($jobPolicy.HostName) profile)" 'success'
        }
        return $jobPolicy
    }

    return $preview
}

function Initialize-CargoToolsDefaults {
    Write-BuildPhase 'Toolchain' 'Initializing CargoTools defaults and build environment'

    if ($CargoTools -eq 'disabled') {
        Write-BuildStep 'CargoTools integration disabled by request' 'skip'
        return $false
    }

    $cargoToolsManifest = if (Get-Command Resolve-PcaiModuleManifestPath -ErrorAction SilentlyContinue) {
        Resolve-PcaiModuleManifestPath -ModuleName 'CargoTools' -RepoRoot $script:ProjectRoot
    } else {
        $null
    }

    if (-not $cargoToolsManifest) {
        if ($CargoTools -eq 'enabled') {
            Write-BuildStep 'CargoTools module required but not installed' 'error'
            throw 'CargoTools integration was explicitly enabled but the module was not found.'
        }
        Write-BuildStep 'CargoTools module not found; using direct tooling defaults' 'warning'
        return $false
    }

    if (-not (Get-Module CargoTools)) {
        Import-Module -Name $cargoToolsManifest -ErrorAction Stop | Out-Null
    }

    $cacheRoot = if ($env:PCAI_CACHE_ROOT) {
        $env:PCAI_CACHE_ROOT
    } elseif (Get-Command Resolve-CacheRoot -Module CargoTools -ErrorAction SilentlyContinue) {
        Resolve-CacheRoot
    } elseif (Test-Path 'T:\RustCache') {
        'T:\RustCache'
    } else {
        Join-Path $script:ArtifactsRoot 'cache'
    }

    try {
        $callerTargetDir = $env:CARGO_TARGET_DIR

        if ($SyncCargoDefaults) {
            Initialize-RustDefaults -Scope Cargo | Out-Null
            Write-BuildStep 'CargoTools defaults synchronized to user Cargo config' 'success'
        } else {
            Write-BuildStep 'CargoTools defaults not persisted (use -SyncCargoDefaults to write config files)' 'skip'
        }
        Initialize-CargoEnv -CacheRoot $cacheRoot
        if ($callerTargetDir) {
            $env:CARGO_TARGET_DIR = $callerTargetDir
            Write-BuildStep "Preserved caller CARGO_TARGET_DIR: $callerTargetDir" 'success'
        }
        Initialize-PcaiMachineBuildPolicy | Out-Null

        if ($CargoPreflight) {
            $env:CARGO_PREFLIGHT = '1'
            $env:CARGO_PREFLIGHT_MODE = $CargoPreflightMode
            Write-BuildStep "Cargo preflight enabled ($CargoPreflightMode)" 'success'
        }

        $script:CargoToolsEnabled = $true
        Write-BuildStep "CargoTools manifest: $cargoToolsManifest" 'success'
        Write-BuildStep "CargoTools initialized (cache root: $cacheRoot)" 'success'
        if ($env:RUSTC_WRAPPER) {
            Write-BuildStep "Rust compiler wrapper: $($env:RUSTC_WRAPPER)" 'success'
        }

        if (Get-Command Start-SccacheServer -Module CargoTools -ErrorAction SilentlyContinue) {
            Start-SccacheServer | Out-Null
            Write-BuildStep 'sccache server initialized via CargoTools' 'success'
        }

        if (Get-Command Get-SccacheRemoteStatus -Module CargoTools -ErrorAction SilentlyContinue) {
            try {
                $remoteStatus = Get-SccacheRemoteStatus
                $levelsText = "$($remoteStatus.RunningServerLevels)/$($remoteStatus.ExpectedLevels)"
                $statusMsg = "sccache remote: levels=$levelsText, reachable=$($remoteStatus.StoreReachable), port=$($remoteStatus.ServerPort)"
                if ($remoteStatus.Configured -and (-not $remoteStatus.StoreReachable -or ($null -eq $remoteStatus.RunningServerLevels) -or ($remoteStatus.RunningServerLevels -lt $remoteStatus.ExpectedLevels))) {
                    Write-BuildStep $statusMsg 'warning'
                } else {
                    Write-BuildStep $statusMsg 'success'
                }
            } catch {
                Write-BuildStep "sccache remote status probe failed: $($_.Exception.Message)" 'warning'
            }
        }
    } catch {
        if ($CargoTools -eq 'enabled') {
            Write-BuildStep "CargoTools initialization failed: $($_.Exception.Message)" 'error'
            throw
        }
        Write-BuildStep "CargoTools initialization failed; continuing without module defaults: $($_.Exception.Message)" 'warning'
        $script:CargoToolsEnabled = $false
    }

    return $script:CargoToolsEnabled
}

function Add-CargoDependencyFlags {
    param(
        [Parameter(Mandatory)]
        [string[]]$CargoArgs
    )

    if (-not $CargoArgs -or $CargoArgs.Count -eq 0) {
        return $CargoArgs
    }

    # cargo fmt invokes rustfmt and does not accept Cargo's dependency lock flags.
    if ($CargoArgs[0] -eq 'fmt') {
        return $CargoArgs
    }

    if ($CargoArgs -contains '--locked' -or $CargoArgs -contains '--frozen') {
        return $CargoArgs
    }

    $flag = switch ($script:DependencyStrategy) {
        'locked' { '--locked' }
        'frozen' { '--frozen' }
        default { $null }
    }
    if (-not $flag) {
        return $CargoArgs
    }

    # Cargo-level flags MUST precede the '--' separator. Anything after '--' is
    # forwarded verbatim to the underlying tool (rustc / clippy-driver), which
    # rejects '--locked'/'--frozen' and fails the command in <1s. Commands like
    # `clippy ... -- -D warnings` therefore need the flag inserted before '--',
    # not appended. (Root cause of the green-CI-blocking Clippy failure.)
    $sepIndex = [array]::IndexOf($CargoArgs, '--')
    if ($sepIndex -gt 0) {
        $before = @($CargoArgs[0..($sepIndex - 1)])
        $after = @($CargoArgs[$sepIndex..($CargoArgs.Count - 1)])
        return $before + @($flag) + $after
    }

    return $CargoArgs + @($flag)
}

function Write-RustBuildFailureLog {
    param([Parameter(Mandatory)][string]$LogFile)

    # cargo output is Tee'd to a log file and suppressed from the console during
    # the run. On failure, surface the tail so CI consoles (and local runs) show
    # the real compiler/clippy error instead of only "command N failed".
    if (Test-Path $LogFile) {
        $tail = Get-Content -LiteralPath $LogFile -Tail 60 -ErrorAction SilentlyContinue
        if ($tail) {
            Write-Host '  ---- cargo output (tail) ----' -ForegroundColor DarkYellow
            $tail | ForEach-Object { Write-Host "  $_" }
            Write-Host "  ---- (full log: $LogFile) ----" -ForegroundColor DarkYellow
        }
    }
}

function Invoke-RustBuildCommand {
    param(
        [Parameter(Mandatory)]
        [string]$Path,
        [Parameter(Mandatory)]
        [string[]]$CargoArgs,
        [Parameter(Mandatory)]
        [string]$LogFile
    )

    if (-not (Test-Path $Path)) {
        throw "Rust project path not found: $Path"
    }

    $effectiveCargoArgs = Add-CargoDependencyFlags -CargoArgs $CargoArgs

    # Preserve the direct Cargo route for commands with underlying tool arguments.
    $hasToolSeparator = $effectiveCargoArgs -contains '--'

    if ((Test-Path $script:RustBuildWrapper) -and -not $hasToolSeparator) {
        $shellExe = Resolve-PowerShellExecutable
        # Pass the array as one opaque argument so pwsh -File cannot bind or reorder Cargo flags.
        $cargoJson = ConvertTo-Json -InputObject @($effectiveCargoArgs) -Compress
        $cargoPayload = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($cargoJson))
        $wrapperArgs = @('-NoProfile', '-File', $script:RustBuildWrapper, '-Path', $Path, '-EncodedCargoArgs', $cargoPayload)

        if ($env:CARGO_USE_LLD -eq '1') {
            $wrapperArgs += '-UseLld'
        }
        if ($DisableCache -or $env:PCAI_DISABLE_CACHE -eq '1') {
            $wrapperArgs += '-DisableCache'
        }
        if ($NativeOptimize) { $wrapperArgs += '-NativeOptimize' }
        if ($CargoPreflight) {
            $wrapperArgs += @('-Preflight', '-PreflightMode', $CargoPreflightMode, '-PreflightBlocking')
        }

        & $shellExe @wrapperArgs 2>&1 | Tee-Object -FilePath $LogFile | Out-Null
        $succeeded = ($LASTEXITCODE -eq 0)
        if (-not $succeeded) { Write-RustBuildFailureLog -LogFile $LogFile }
        return $succeeded
    }

    Push-Location $Path
    try {
        if ($CargoPreflight) {
            $preflightSets = switch ($CargoPreflightMode) {
                'check' { @(@('check')) }
                'clippy' { @(@('clippy', '--all-targets', '--', '-D', 'warnings')) }
                'fmt' { @(@('fmt', '--', '--check')) }
                'all' {
                    @(
                        @('check'),
                        @('clippy', '--all-targets', '--', '-D', 'warnings'),
                        @('fmt', '--', '--check')
                    )
                }
            }

            foreach ($preflightArgs in $preflightSets) {
                $effectivePreflightArgs = Add-CargoDependencyFlags -CargoArgs $preflightArgs
                & cargo @effectivePreflightArgs 2>&1 | Tee-Object -FilePath $LogFile | Out-Null
                if ($LASTEXITCODE -ne 0) {
                    Write-RustBuildFailureLog -LogFile $LogFile
                    return $false
                }
            }
        }

        & cargo @effectiveCargoArgs 2>&1 | Tee-Object -FilePath $LogFile | Out-Null
        $succeeded = ($LASTEXITCODE -eq 0)
        if (-not $succeeded) { Write-RustBuildFailureLog -LogFile $LogFile }
        return $succeeded
    } finally {
        Pop-Location
    }
}

function Resolve-CargoOutputDirectory {
    param(
        [Parameter(Mandatory)]
        [string]$ProjectDir,
        [Parameter(Mandatory)]
        [string]$Configuration
    )

    if (Get-Command Resolve-CargoTargetDirectory -ErrorAction SilentlyContinue) {
        $manifestPath = Join-Path $ProjectDir 'Cargo.toml'
        return Resolve-CargoTargetDirectory -ProjectDir $ProjectDir -ManifestPath $manifestPath -Configuration $Configuration
    }

    $configDir = $Configuration.ToLower()
    if ($env:CARGO_TARGET_DIR) {
        $sharedTargetDir = Join-Path $env:CARGO_TARGET_DIR $configDir
        if (Test-Path $sharedTargetDir) {
            return $sharedTargetDir
        }
    }

    return Join-Path $ProjectDir "target\$configDir"
}

function Publish-StagedArtifact {
    param(
        [Parameter(Mandatory)]
        [string]$SourcePath,
        [Parameter(Mandatory)]
        [string]$DestinationDirectory,
        [string]$DestinationFileName,
        [string]$ArtifactKind = 'binary'
    )

    if (-not (Test-Path -LiteralPath $SourcePath -PathType Leaf)) {
        return $null
    }

    if (Get-Command Publish-BuildArtifact -ErrorAction SilentlyContinue) {
        return Publish-BuildArtifact -SourcePath $SourcePath -DestinationDirectory $DestinationDirectory -DestinationFileName $DestinationFileName -VersionInfo $script:VersionInfo -ArtifactKind $ArtifactKind
    }

    if (-not (Test-Path -LiteralPath $DestinationDirectory)) {
        New-Item -ItemType Directory -Path $DestinationDirectory -Force | Out-Null
    }

    if (-not $DestinationFileName) {
        $DestinationFileName = [System.IO.Path]::GetFileName($SourcePath)
    }

    $destinationPath = Join-Path $DestinationDirectory $DestinationFileName
    Copy-Item -LiteralPath $SourcePath -Destination $destinationPath -Force
    return [pscustomobject]@{
        DestinationPath = $destinationPath
        ManifestPath = $null
        FileName = [System.IO.Path]::GetFileName($destinationPath)
    }
}

function ConvertTo-SafePathLabel {
    param(
        [Parameter(Mandatory)]
        [string]$Value
    )

    $safe = $Value -replace '[^A-Za-z0-9._-]', '_'
    $safe = $safe.Trim('_')
    if ([string]::IsNullOrWhiteSpace($safe)) {
        return 'unknown'
    }

    return $safe
}

function Publish-PcaiNativeBundle {
    param(
        [Parameter(Mandatory)]
        [string]$PublishRoot,
        [Parameter(Mandatory)]
        [string]$Configuration
    )

    $repoBinRoot = Join-Path $script:ProjectRoot 'bin'
    $bundleParent = Join-Path $repoBinRoot 'native-bundles'
    if (-not (Test-Path -LiteralPath $bundleParent)) {
        New-Item -ItemType Directory -Path $bundleParent -Force | Out-Null
    }

    $versionLabel = if ($script:VersionInfo) {
        if ($script:VersionInfo.ReleaseTag) {
            $script:VersionInfo.ReleaseTag
        } elseif ($script:VersionInfo.InformationalVersion) {
            $script:VersionInfo.InformationalVersion
        } elseif ($script:VersionInfo.SemVer) {
            $script:VersionInfo.SemVer
        } else {
            $script:VersionInfo.FileVersion
        }
    } else {
        'unknown'
    }

    $bundleName = '{0}-{1}' -f (ConvertTo-SafePathLabel -Value $versionLabel), (Get-Date -Format 'yyyyMMdd-HHmmss')
    $bundleRoot = Join-Path $bundleParent $bundleName
    if (-not (Test-Path -LiteralPath $bundleRoot)) {
        New-Item -ItemType Directory -Path $bundleRoot -Force | Out-Null
    }

    $coreProjectDir = Join-Path $script:ProjectRoot 'Native\\pcai_core'
    $coreTargetDir = Resolve-CargoOutputDirectory -ProjectDir $coreProjectDir -Configuration $Configuration

    $publishedEntries = [System.Collections.Generic.List[object]]::new()
    $bundleSpecs = @(
        @{ Name = 'PcaiNative.dll'; Source = (Join-Path $PublishRoot 'PcaiNative.dll'); Kind = 'managed-dotnet'; Required = $true },
        @{ Name = 'PcaiNative.deps.json'; Source = (Join-Path $PublishRoot 'PcaiNative.deps.json'); Kind = 'managed-dotnet'; Required = $true },
        @{ Name = 'PcaiNative.pdb'; Source = (Join-Path $PublishRoot 'PcaiNative.pdb'); Kind = 'managed-dotnet'; Required = $false },
        @{ Name = 'PcaiNative.xml'; Source = (Join-Path $PublishRoot 'PcaiNative.xml'); Kind = 'managed-dotnet'; Required = $false },
        @{ Name = 'pcai_core_lib.dll'; Source = (Join-Path $coreTargetDir 'pcai_core_lib.dll'); Fallback = (Join-Path $PublishRoot 'pcai_core_lib.dll'); Kind = 'native-rust'; Required = $true },
        @{ Name = 'pcai_core_lib.pdb'; Source = (Join-Path $coreTargetDir 'pcai_core_lib.pdb'); Fallback = (Join-Path $PublishRoot 'pcai_core_lib.pdb'); Kind = 'native-rust'; Required = $false },
        @{ Name = 'pcai_inference.dll'; Source = (Join-Path $coreTargetDir 'pcai_inference.dll'); Fallback = (Join-Path $PublishRoot 'pcai_inference.dll'); Kind = 'native-rust'; Required = $false }
    )

    foreach ($spec in $bundleSpecs) {
        $sourcePath = $spec.Source
        if ((-not $sourcePath -or -not (Test-Path -LiteralPath $sourcePath -PathType Leaf)) -and $spec.ContainsKey('Fallback')) {
            $fallback = $spec.Fallback
            if ($fallback -and (Test-Path -LiteralPath $fallback -PathType Leaf)) {
                $sourcePath = $fallback
            }
        }

        if (-not $sourcePath -or -not (Test-Path -LiteralPath $sourcePath -PathType Leaf)) {
            if ($spec.Required) {
                throw "Required native bundle asset not found: $($spec.Name)"
            }

            continue
        }

        $published = Publish-StagedArtifact -SourcePath $sourcePath -DestinationDirectory $bundleRoot -DestinationFileName $spec.Name -ArtifactKind $spec.Kind
        if ($published) {
            $publishedEntries.Add([pscustomobject]@{
                Name = $spec.Name
                SourcePath = $sourcePath
                DestinationPath = $published.DestinationPath
                Sha256 = (Get-FileHash -LiteralPath $published.DestinationPath -Algorithm SHA256).Hash
            })
        }
    }

    $bundleManifest = [ordered]@{
        bundleName = $bundleName
        bundleRoot = $bundleRoot
        createdAt = (Get-Date).ToUniversalTime().ToString('o')
        configuration = $Configuration
        releaseTag = if ($script:VersionInfo) { $script:VersionInfo.ReleaseTag } else { $null }
        semVer = if ($script:VersionInfo) { $script:VersionInfo.SemVer } else { $null }
        informationalVersion = if ($script:VersionInfo) { $script:VersionInfo.InformationalVersion } else { $null }
        cpuOptimization = if (Get-Variable -Name NativeOptimization -Scope Script -ErrorAction SilentlyContinue) { $script:NativeOptimization } else { $null }
        cargoTargetDir = $coreTargetDir
        files = @($publishedEntries)
    }

    $manifestPath = Join-Path $bundleRoot 'bundle.buildinfo.json'
    $bundleManifest | ConvertTo-Json -Depth 6 | Out-File -FilePath $manifestPath -Encoding utf8

    return [pscustomobject]@{
        BundleRoot = $bundleRoot
        BundleName = $bundleName
        ManifestPath = $manifestPath
        Files = @($publishedEntries)
    }
}

#endregion

#region Directory Setup

function Initialize-BuildDirectories {
    Write-BuildPhase 'Initialize' 'Setting up build directory structure'

    $dirs = @(
        $script:BuildRoot,
        $script:BuildArtifactsDir,
        (Join-Path $script:BuildArtifactsDir 'pcai-llamacpp'),
        (Join-Path $script:BuildArtifactsDir 'pcai-mistralrs'),
        (Join-Path $script:BuildArtifactsDir 'functiongemma'),
        (Join-Path $script:BuildArtifactsDir 'pcai-chattui'),
        (Join-Path $script:BuildArtifactsDir 'pcai-native'),
        (Join-Path $script:BuildArtifactsDir 'pcai-servicehost'),
        (Join-Path $script:BuildArtifactsDir 'pcai-media'),
        (Join-Path $script:BuildArtifactsDir 'nukenul'),
        $script:BuildLogsDir,
        $script:BuildPackagesDir,
        $script:BuildDeployDir
    )

    foreach ($path in $dirs) {
        if (-not (Test-Path $path)) {
            New-Item -ItemType Directory -Path $path -Force | Out-Null
            Write-BuildStep "Created $(Resolve-Path -LiteralPath $path)" 'success'
        }
    }

    return $true
}

function Clear-BuildArtifacts {
    Write-BuildPhase 'Clean' 'Removing previous build artifacts'

    $dirsToClean = @(
        $script:BuildArtifactsDir,
        $script:BuildLogsDir,
        $script:BuildPackagesDir,
        $script:BuildDeployDir
    )

    foreach ($path in $dirsToClean) {
        if (Test-Path $path) {
            Remove-Item $path -Recurse -Force -ErrorAction SilentlyContinue
            Write-BuildStep "Cleaned $path" 'success'
        }
    }

    # Clean Rust target directories if requested
    $rustTargets = @(
        'Native\pcai_core\pcai_inference\target',
        # Workspace output now lands in Deploy\target. The two per-crate paths
        # below are pre-workspace leftovers, kept so an older tree still cleans.
        'Deploy\target',
        'Deploy\rust-functiongemma-runtime\target',
        'Deploy\rust-functiongemma-train\target'
    )

    foreach ($target in $rustTargets) {
        $path = Join-Path $script:ProjectRoot $target
        if (Test-Path $path) {
            Write-BuildStep "Cleaning $target..." 'running'
            Remove-Item $path -Recurse -Force -ErrorAction SilentlyContinue
            Write-BuildStep "Cleaned $target" 'success'
        }
    }
}

#endregion

#region Quality Checks

function Get-QualityTargets {
    param(
        [ValidateSet('all', 'inference')]
        [string]$Scope = 'all'
    )

    if ($Scope -eq 'inference') {
        return @(
            @{
                Name = 'pcai-inference'
                Path = Join-Path $script:ProjectRoot 'Native\pcai_core\pcai_inference'
            }
        ) | Where-Object { Test-Path $_.Path }
    }

    return @(
        @{
            Name = 'pcai-core'
            Path = Join-Path $script:ProjectRoot 'Native\pcai_core'
        },
        @{
            Name = 'functiongemma-workspace'
            # Deploy/, not Deploy/rust-functiongemma/ -- the workspace root moved
            # up one level so its members sit below it, which Cargo requires.
            Path = Join-Path $script:ProjectRoot 'Deploy'
        },
        @{
            Name = 'nukenul-core'
            Path = if (Resolve-NukeNulProjectRoot) { Join-Path (Resolve-NukeNulProjectRoot) 'nuker_core' } else { $null }
        }
    ) | Where-Object { Test-Path $_.Path }
}

function Invoke-PrettierQuality {
    param(
        [switch]$WriteMode
    )

    if (-not (Get-Command npx -ErrorAction SilentlyContinue)) {
        Write-BuildStep 'npx not found; skipping JSON/YAML/Markdown/TOML formatting checks' 'warning'
        return $true
    }

    $configPath = Join-Path $script:ProjectRoot '.prettierrc.toml'
    $ignorePath = Join-Path $script:ProjectRoot '.prettierignore'
    $glob = '**/*.{json,yml,yaml,md,toml}'

    $args = @('prettier')
    if (Test-Path $configPath) { $args += @('--config', $configPath) }
    if (Test-Path $ignorePath) { $args += @('--ignore-path', $ignorePath) }
    if ($WriteMode) {
        $args += @('--write', $glob)
        Write-BuildStep 'Running Prettier write pass (JSON/YAML/Markdown/TOML)...' 'running'
    } else {
        $args += @('--check', $glob)
        Write-BuildStep 'Running Prettier check (JSON/YAML/Markdown/TOML)...' 'running'
    }

    Push-Location $script:ProjectRoot
    try {
        & npx @args 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-BuildStep 'Prettier quality pass failed' 'error'
            return $false
        }
    } finally {
        Pop-Location
    }

    Write-BuildStep 'Prettier quality pass complete' 'success'
    return $true
}

function Invoke-NativeCommandCapture {
    param(
        [Parameter(Mandatory)]
        [string]$FilePath,
        [string[]]$ArgumentList = @(),
        [string]$WorkingDirectory = $script:ProjectRoot
    )

    $commandInfo = Get-Command $FilePath -ErrorAction Stop
    $resolvedPath = if ($commandInfo.Path) { $commandInfo.Path } else { $FilePath }
    $launchFile = $resolvedPath
    $launchArgs = $ArgumentList
    if ([System.IO.Path]::GetExtension($resolvedPath).ToLowerInvariant() -eq '.ps1') {
        $launchFile = Resolve-PowerShellExecutable
        $launchArgs = @('-NoProfile', '-File', $resolvedPath) + $ArgumentList
    }

    $stdoutFile = New-TemporaryFile
    $stderrFile = New-TemporaryFile
    try {
        $process = Start-Process `
            -FilePath $launchFile `
            -ArgumentList $launchArgs `
            -WorkingDirectory $WorkingDirectory `
            -NoNewWindow `
            -Wait `
            -PassThru `
            -RedirectStandardOutput $stdoutFile.FullName `
            -RedirectStandardError $stderrFile.FullName

        $stdoutLines = @()
        $stderrLines = @()
        if (Test-Path $stdoutFile.FullName) {
            $stdoutLines = Get-Content -Path $stdoutFile.FullName -ErrorAction SilentlyContinue
        }
        if (Test-Path $stderrFile.FullName) {
            $stderrLines = Get-Content -Path $stderrFile.FullName -ErrorAction SilentlyContinue
        }

        return @{
            ExitCode = $process.ExitCode
            StdOut   = $stdoutLines
            StdErr   = $stderrLines
        }
    } finally {
        Remove-Item $stdoutFile.FullName -Force -ErrorAction SilentlyContinue
        Remove-Item $stderrFile.FullName -Force -ErrorAction SilentlyContinue
    }
}

function Get-AstGrepRuleDirectories {
    $defaultRulesDir = Join-Path $script:ProjectRoot 'rules'
    $configPath = Join-Path $script:ProjectRoot 'sgconfig.yml'
    if (-not (Test-Path $configPath)) {
        if (Test-Path $defaultRulesDir) { return @($defaultRulesDir) }
        return @()
    }

    $ruleDirs = @()
    $inRuleDirsSection = $false
    $lines = Get-Content -Path $configPath -ErrorAction SilentlyContinue
    foreach ($line in $lines) {
        $trimmed = $line.Trim()
        if ($trimmed -match '^ruleDirs\s*:') {
            $inRuleDirsSection = $true
            continue
        }

        if (-not $inRuleDirsSection) {
            continue
        }

        if ($trimmed -match '^-\s*(.+)$') {
            $raw = $matches[1].Trim().Trim("'`"")
            $candidate = if ([System.IO.Path]::IsPathRooted($raw)) {
                $raw
            } else {
                Join-Path $script:ProjectRoot $raw
            }
            if (Test-Path $candidate) {
                $ruleDirs += (Resolve-Path -Path $candidate).Path
            }
            continue
        }

        if ($trimmed -match '^[A-Za-z0-9_]+\s*:') {
            break
        }
    }

    if ($ruleDirs.Count -eq 0 -and (Test-Path $defaultRulesDir)) {
        return @($defaultRulesDir)
    }

    return @($ruleDirs | Select-Object -Unique)
}

function Invoke-AstGrepCheck {
    param(
        [switch]$EnableAutoFix,
        [switch]$AllowMissing
    )

    if (-not (Get-Command sg -ErrorAction SilentlyContinue)) {
        if ($AllowMissing) {
            Write-BuildStep 'ast-grep (sg) not found; ast-grep checks SKIPPED (-AllowMissingTools or pre-build gate). This run proves nothing about ast-grep rules.' 'warning'
            return $true
        }
        Write-BuildStep 'ast-grep (sg) not found: the ast-grep gate cannot run, so it fails. Install it (cargo install ast-grep --locked) or pass -AllowMissingTools for local development only.' 'error'
        return $false
    }

    $scanArgs = @('scan')
    $configPath = Join-Path $script:ProjectRoot 'sgconfig.yml'
    if (Test-Path $configPath) {
        $scanArgs += @('--config', $configPath)
    }

    $isDiffMode = $false
    $diffFiles = @()
    if (-not $EnableAutoFix) {
        if (Get-Command git -ErrorAction SilentlyContinue) {
            $gitOutput = Invoke-NativeCommandCapture -FilePath 'git' -ArgumentList @('diff', '--name-only', 'HEAD') -WorkingDirectory $script:ProjectRoot
            if ($gitOutput.ExitCode -eq 0) {
                $isDiffMode = $true
                foreach ($file in $gitOutput.StdOut) {
                    if (-not [string]::IsNullOrWhiteSpace($file) -and (Test-Path (Join-Path $script:ProjectRoot $file) -PathType Leaf)) {
                        $diffFiles += $file
                    }
                }
            }
        }

        if ($isDiffMode) {
            if ($diffFiles.Count -eq 0) {
                Write-BuildStep 'AST-grep fast-path: no modified files to scan' 'success'
                return $true
            }
            $scanArgs += $diffFiles
        }
    }

    $astGrepParsePattern = 'Cannot parse rule|not a valid ast-grep rule|Fail to parse yaml as Rule|Rule contains invalid pattern matcher|`rule` is not configured correctly|Invalid config|No such file'

    $rules = @()
    $ruleDirs = Get-AstGrepRuleDirectories
    foreach ($ruleDir in $ruleDirs) {
        $rules += Get-ChildItem -Path $ruleDir -Filter '*.yml' -File -Recurse -ErrorAction SilentlyContinue
    }
    if ($rules.Count -gt 0) {
        $rules = @($rules | Sort-Object -Property FullName -Unique)
        if ($rules.Count -gt 0) {
            Write-BuildStep "Validating $($rules.Count) AST-grep rule file(s)..." 'running'
            $dummyFile = New-TemporaryFile
            try {
                'validation_probe' | Set-Content -Path $dummyFile.FullName -Encoding UTF8
                foreach ($rule in $rules) {
                    $validationResult = Invoke-NativeCommandCapture -FilePath 'sg' -ArgumentList @('scan', '--rule', $rule.FullName, $dummyFile.FullName) -WorkingDirectory $script:ProjectRoot
                    $validationText = (($validationResult.StdOut + $validationResult.StdErr) -join "`n")
                    if ($validationResult.ExitCode -gt 1 -or ($validationText -match $astGrepParsePattern)) {
                        Write-BuildStep "AST-grep rule validation failed: $($rule.Name)" 'error'
                        return $false
                    }
                }
            } finally {
                Remove-Item $dummyFile.FullName -Force -ErrorAction SilentlyContinue
            }
        }
    }

    if ($EnableAutoFix) {
        Write-BuildStep 'Applying AST-grep auto-fixes (--update-all)...' 'running'
        $fixResult = Invoke-NativeCommandCapture -FilePath 'sg' -ArgumentList ($scanArgs + @('--update-all')) -WorkingDirectory $script:ProjectRoot
        if ($fixResult.ExitCode -ne 0) {
            Write-BuildStep 'AST-grep auto-fix pass failed' 'error'
            return $false
        }
        Write-BuildStep 'AST-grep auto-fix pass complete' 'success'
    }

    Write-BuildStep 'Running AST-grep scan...' 'running'
    $scanResult = Invoke-NativeCommandCapture -FilePath 'sg' -ArgumentList ($scanArgs + @('--json=stream')) -WorkingDirectory $script:ProjectRoot
    $scanOutput = $scanResult.StdOut
    $scanErrors = ($scanResult.StdErr -join "`n")
    if ($scanResult.ExitCode -gt 1 -or ($scanErrors -match $astGrepParsePattern)) {
        Write-BuildStep "AST-grep reported a parser/config error: $($scanResult.StdErr[0])" 'error'
        return $false
    }

    $findingsByRule = @{}
    $severityTotals = @{
        error   = 0
        warning = 0
        info    = 0
        hint    = 0
        other   = 0
    }

    foreach ($line in $scanOutput) {
        if ([string]::IsNullOrWhiteSpace($line)) {
            continue
        }

        $lineText = [string]$line
        if ($lineText -match '^Error:' -or $lineText -match '^Help:' -or $lineText -match 'Caused by') {
            Write-BuildStep "AST-grep reported a parser/config error: $lineText" 'error'
            return $false
        }

        try {
            $parsed = $lineText | ConvertFrom-Json -ErrorAction Stop
        } catch {
            continue
        }

        if (-not $parsed.ruleId) {
            continue
        }

        $ruleId = [string]$parsed.ruleId
        $severity = [string]$parsed.severity
        $message = [string]$parsed.message
        if ([string]::IsNullOrWhiteSpace($severity)) {
            $severity = 'other'
        }

        if (-not $findingsByRule.ContainsKey($ruleId)) {
            $findingsByRule[$ruleId] = [ordered]@{
                Count    = 0
                Severity = $severity
                Message  = $message
            }
        }

        $findingsByRule[$ruleId].Count += 1
        $sevKey = $severity.ToLowerInvariant()
        if ($severityTotals.ContainsKey($sevKey)) {
            $severityTotals[$sevKey] += 1
        } else {
            $severityTotals.other += 1
        }
    }

    if ($findingsByRule.Count -eq 0) {
        if ($scanResult.ExitCode -eq 0) {
            Write-BuildStep 'AST-grep checks passed (no findings)' 'success'
            return $true
        }

        $fallbackMessage = if ($scanResult.StdErr.Count -gt 0) { $scanResult.StdErr[0] } else { 'AST-grep scan failed without structured findings.' }
        Write-BuildStep "AST-grep scan failed: $fallbackMessage" 'error'
        return $false
    }

    $sortedRules = $findingsByRule.GetEnumerator() | Sort-Object { $_.Value.Count } -Descending
    $topRules = $sortedRules | Select-Object -First 10
    foreach ($rule in $topRules) {
        $summary = Format-InvariantString -Template '{0} ({1}) x{2}: {3}' -Args @($rule.Key, $rule.Value.Severity, $rule.Value.Count, $rule.Value.Message)
        Write-BuildStep $summary 'warning'
    }
    if ($findingsByRule.Count -gt 10) {
        Write-BuildStep "$($findingsByRule.Count - 10) additional AST-grep rule(s) omitted from summary" 'warning'
    }

    $errorCount = $severityTotals.error
    $warningCount = $severityTotals.warning
    $infoCount = $severityTotals.info + $severityTotals.hint + $severityTotals.other
    Write-BuildStep (Format-InvariantString -Template 'AST-grep totals: errors={0} warnings={1} info={2}' -Args @($errorCount, $warningCount, $infoCount)) 'running'

    if ($errorCount -gt 0) {
        Write-BuildStep 'AST-grep scan blocked the pipeline due to error-level findings' 'error'
        return $false
    }

    Write-BuildStep 'AST-grep scan completed with non-blocking findings only' 'warning'
    return $true
}

function Invoke-RustQuality {
    param(
        [ValidateSet('check', 'clippy', 'fmt')]
        [string]$Mode,
        [switch]$WriteMode,
        [ValidateSet('all', 'inference')]
        [string]$TargetScope = 'all'
    )

    $targets = Get-QualityTargets -Scope $TargetScope
    if (-not $targets -or $targets.Count -eq 0) {
        Write-BuildStep 'No Rust quality targets found' 'warning'
        return $true
    }

    $success = $true
    foreach ($target in $targets) {
        $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
        $logFile = Join-Path $script:BuildLogsDir "quality_rust_${Mode}_$($target.Name)_$timestamp.log"
        $cargoArgs = switch ($Mode) {
            'check' { @('check', '--workspace', '--all-targets') }
            'clippy' { @('clippy', '--workspace', '--all-targets', '--', '-D', 'warnings') }
            'fmt' {
                if ($WriteMode) { @('fmt', '--all') } else { @('fmt', '--all', '--check') }
            }
        }

        Write-BuildStep "Rust $Mode ($($target.Name))..." 'running'
        $ok = Invoke-RustBuildCommand -Path $target.Path -CargoArgs $cargoArgs -LogFile $logFile
        if (-not $ok) {
            $success = $false
            Write-BuildStep "Rust $Mode failed for $($target.Name)" 'error'
        } else {
            Write-BuildStep "Rust $Mode passed for $($target.Name)" 'success'
        }
    }

    return $success
}

function Invoke-RustInferenceQuality {
    param(
        [ValidateSet('check', 'clippy', 'fmt')]
        [string]$Mode,
        [switch]$WriteMode
    )

    $inferencePath = Join-Path $script:ProjectRoot 'Native\pcai_core\pcai_inference'
    if (-not (Test-Path $inferencePath)) {
        Write-BuildStep 'pcai_inference crate not found for targeted quality checks' 'warning'
        return $true
    }

    $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $commands = @()
    switch ($Mode) {
        'check' {
            $commands += , @('check', '--lib', '--no-default-features')
            $commands += , @('check', '--lib', '--features', 'server')
        }
        'clippy' {
            $commands += , @('clippy', '--no-default-features', '--features', 'server,ffi', '--', '-D', 'warnings')
        }
        'fmt' {
            if ($WriteMode) {
                $commands += , @('fmt', '--all')
            } else {
                $commands += , @('fmt', '--all', '--check')
            }
        }
    }

    $allOk = $true
    $index = 0
    foreach ($cargoArgs in $commands) {
        $index += 1
        $logFile = Join-Path $script:BuildLogsDir "quality_inference_${Mode}_${index}_$timestamp.log"
        Write-BuildStep "pcai_inference $Mode command $index..." 'running'
        $ok = Invoke-RustBuildCommand -Path $inferencePath -CargoArgs $cargoArgs -LogFile $logFile
        if (-not $ok) {
            $allOk = $false
            Write-BuildStep "pcai_inference $Mode command $index failed" 'error'
        } else {
            Write-BuildStep "pcai_inference $Mode command $index passed" 'success'
        }
    }

    return $allOk
}

function Invoke-DotnetFormatQuality {
    param(
        [switch]$WriteMode
    )

    if (-not (Get-Command dotnet -ErrorAction SilentlyContinue)) {
        Write-BuildStep 'dotnet not found; skipping C# format checks' 'warning'
        return $true
    }

    $projects = @(
        'Native\PcaiChatTui\PcaiChatTui.csproj',
        'Native\PcaiNative\PcaiNative.csproj',
        'Native\PcaiServiceHost\PcaiServiceHost.csproj'
    ) | ForEach-Object { Join-Path $script:ProjectRoot $_ } | Where-Object { Test-Path $_ }

    $nukeRoot = Resolve-NukeNulProjectRoot
    if ($nukeRoot) {
        $projects += (Join-Path $nukeRoot 'NukeNul.csproj')
    }

    if (-not $projects -or $projects.Count -eq 0) {
        Write-BuildStep 'No C# project files found for dotnet format' 'warning'
        return $true
    }

    $allOk = $true
    foreach ($project in $projects) {
        $name = Split-Path $project -Leaf
        $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
        $logFile = Join-Path $script:BuildLogsDir "quality_dotnet_${name}_$timestamp.log"
        $args = @('format', $project, '--no-restore', '--verbosity', 'minimal', '--nologo')
        if (-not $WriteMode) { $args += '--verify-no-changes' }

        Write-BuildStep "dotnet format ($name)..." 'running'
        & dotnet @args 2>&1 | Tee-Object -FilePath $logFile | Out-Null
        if ($LASTEXITCODE -ne 0) {
            $allOk = $false
            Write-BuildStep "dotnet format failed for $name" 'error'
        } else {
            Write-BuildStep "dotnet format passed for $name" 'success'
        }
    }

    return $allOk
}

function Invoke-PowerShellLiteralPathCheck {
    if (-not (Get-Command rg -ErrorAction SilentlyContinue)) {
        Write-BuildStep 'rg not found; skipping PowerShell literal path guard' 'warning'
        return $true
    }

    $pattern = '(?i)[A-Z]:\\Users\\[^\\]+\\PC_AI'
    $rgArgs = @(
        '--line-number',
        '--with-filename',
        '--pcre2',
        '--glob', '*.ps1',
        '--glob', '*.psm1',
        '--glob', '*.psd1',
        '--glob', '!**/target/**',
        '--glob', '!**/bin/**',
        '--glob', '!**/obj/**',
        '--glob', '!**/node_modules/**',
        '--glob', '!**/.git/**',
        '--glob', '!**/.pcai/**',
        '--glob', '!**/packages/**',
        '--glob', '!**/artifacts/**',
        '--glob', '!**/output/**',
        $pattern,
        $script:ProjectRoot
    )

    $scanResult = Invoke-NativeCommandCapture -FilePath 'rg' -ArgumentList $rgArgs -WorkingDirectory $script:ProjectRoot
    if ($scanResult.ExitCode -gt 1) {
        $reason = if ($scanResult.StdErr.Count -gt 0) { $scanResult.StdErr[0] } else { 'unknown rg error' }
        Write-BuildStep "PowerShell literal path guard failed: $reason" 'error'
        return $false
    }

    $matches = @($scanResult.StdOut | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    if ($matches.Count -gt 0) {
        Write-BuildStep "PowerShell literal path guard found $($matches.Count) hardcoded repo path hit(s)" 'error'
        $matches | Select-Object -First 20 | ForEach-Object {
            Write-BuildStep $_ 'error'
        }
        if ($matches.Count -gt 20) {
            Write-BuildStep "$($matches.Count - 20) additional hardcoded path hit(s) omitted from summary" 'warning'
        }
        return $false
    }

    Write-BuildStep 'PowerShell literal path guard passed' 'success'
    return $true
}

function Invoke-PowerShellQuality {
    param(
        [switch]$WriteMode
    )

    if (-not (Get-Module -ListAvailable PSScriptAnalyzer)) {
        if ($AllowMissingTools) {
            Write-BuildStep 'PSScriptAnalyzer module not found; PowerShell lint SKIPPED (-AllowMissingTools). This run proves nothing about PowerShell quality.' 'warning'
            return $true
        }
        Write-BuildStep 'PSScriptAnalyzer module not found: PowerShell lint cannot run, so it fails. Run: Install-Module PSScriptAnalyzer -Scope CurrentUser (or pass -AllowMissingTools for local development only).' 'error'
        return $false
    }

    Import-Module PSScriptAnalyzer -ErrorAction Stop
    $settingsPath = Join-Path $script:ProjectRoot 'PSScriptAnalyzerSettings.psd1'
    $excludeRegex = '\\(target|bin|obj|node_modules|\.git|\.pcai|packages|artifacts|output)\\'
    $psFiles = Get-ChildItem -Path $script:ProjectRoot -Recurse -File -ErrorAction SilentlyContinue | Where-Object {
        $_.Extension -in @('.ps1', '.psm1', '.psd1') -and $_.FullName -notmatch $excludeRegex
    }

    if (-not $psFiles -or $psFiles.Count -eq 0) {
        Write-BuildStep 'No PowerShell files found for quality checks' 'warning'
        return $true
    }

    if ($WriteMode) {
        Write-BuildStep 'Running PowerShell formatter pass...' 'running'
        foreach ($file in $psFiles) {
            try {
                $formatted = Invoke-Formatter -Path $file.FullName -Settings $settingsPath
                Set-Content -Path $file.FullName -Value $formatted -Encoding UTF8
            } catch {
                Write-BuildStep "Formatter failed for $($file.FullName): $($_.Exception.Message)" 'error'
                return $false
            }
        }
    }

    $syntaxErrors = @()
    foreach ($file in $psFiles) {
        if (-not (Test-Path $file.FullName)) {
            Write-BuildStep "PowerShell file disappeared during syntax scan; skipping $($file.FullName)" 'warning'
            continue
        }

        try {
            $tokens = $null
            $parseErrors = $null
            [System.Management.Automation.Language.Parser]::ParseFile($file.FullName, [ref]$tokens, [ref]$parseErrors) | Out-Null
            if ($parseErrors) {
                foreach ($parseError in $parseErrors) {
                    $extent = $parseError.Extent
                    $syntaxErrors += Format-InvariantString -Template '{0}:{1}:{2} {3}' -Args @($file.FullName, $extent.StartLineNumber, $extent.StartColumnNumber, $parseError.Message)
                }
            }
        } catch {
            Write-BuildStep "PowerShell syntax scan failed for $($file.FullName): $($_.Exception.Message)" 'error'
            return $false
        }
    }

    if ($syntaxErrors.Count -gt 0) {
        Write-BuildStep "PowerShell syntax check reported $($syntaxErrors.Count) parse issue(s)" 'error'
        $syntaxErrors | Select-Object -First 10 | ForEach-Object { Write-BuildStep $_ 'error' }
        if ($syntaxErrors.Count -gt 10) {
            Write-BuildStep "$($syntaxErrors.Count - 10) additional parse issue(s) omitted from summary" 'warning'
        }
        return $false
    }

    $issues = @()
    foreach ($file in $psFiles) {
        if (-not (Test-Path $file.FullName)) {
            Write-BuildStep "PowerShell file disappeared during analyzer scan; skipping $($file.FullName)" 'warning'
            continue
        }

        try {
            $issues += Invoke-ScriptAnalyzer -Path $file.FullName -Settings $settingsPath -Severity Warning, Error
        } catch {
            Write-BuildStep "PowerShell analyzer failed for $($file.FullName): $($_.Exception.Message)" 'error'
            return $false
        }
    }

    if ($issues.Count -gt 0) {
        Write-BuildStep "PowerShell analyzer reported $($issues.Count) issue(s)" 'error'
        $issues | Select-Object -First 10 | ForEach-Object {
            $issuePath = if ($_ -and $_.ScriptPath) { $_.ScriptPath } else { '(unknown)' }
            $issueLine = if ($_ -and $null -ne $_.Line) { [int]$_.Line } else { 0 }
            $issueColumn = if ($_ -and $null -ne $_.Column) { [int]$_.Column } else { 0 }
            $issueRule = if ($_ -and $_.RuleName) { $_.RuleName } else { 'UnknownRule' }
            $issueMessage = if ($_ -and $_.Message) { $_.Message } else { 'No analyzer message provided.' }
            Write-BuildStep "${issuePath}:${issueLine}:${issueColumn} [$issueRule] $issueMessage" 'error'
        }
        if ($issues.Count -gt 10) {
            Write-BuildStep "$($issues.Count - 10) additional analyzer issue(s) omitted from summary" 'warning'
        }
        return $false
    }

    if (-not (Invoke-PowerShellLiteralPathCheck)) {
        return $false
    }

    Write-BuildStep 'PowerShell analyzer checks passed' 'success'
    return $true
}

function Invoke-QualityRatchetCheck {
    # Fail-closed static-quality ratchet (Tools/Quality/Invoke-QualityRatchet.ps1). The script itself
    # fails when ast-grep or PSScriptAnalyzer is missing; -AllowMissingTools turns that into a loud skip.
    $ratchetScript = Join-Path $script:ProjectRoot 'Tools\Quality\Invoke-QualityRatchet.ps1'
    if (-not (Test-Path -LiteralPath $ratchetScript)) {
        Write-BuildStep "Quality ratchet script missing: $ratchetScript" 'error'
        return $false
    }

    $missing = @()
    if (-not ((Get-Command ast-grep -CommandType Application -ErrorAction SilentlyContinue) -or (Get-Command sg -CommandType Application -ErrorAction SilentlyContinue))) { $missing += 'ast-grep' }
    if (-not (Get-Module -ListAvailable PSScriptAnalyzer)) { $missing += 'PSScriptAnalyzer' }
    if ($missing.Count -gt 0 -and $AllowMissingTools) {
        Write-BuildStep "Quality ratchet SKIPPED (-AllowMissingTools): missing $($missing -join ', '). This run proves nothing about the ratchet." 'warning'
        return $true
    }

    $pwshExe = (Get-Process -Id $PID).Path
    if (-not $pwshExe) { $pwshExe = 'pwsh' }
    Write-BuildStep 'Running quality ratchet (counts vs Config/quality-baseline.json)...' 'running'
    # Out-Host: the subprocess output is for the console only. Left on the success stream it would join this
    # function's return value, and a non-empty array is truthy even when it ends in $false.
    & $pwshExe -NoProfile -File $ratchetScript | Out-Host
    $ratchetExit = $LASTEXITCODE
    if ($ratchetExit -ne 0) {
        Write-BuildStep "Quality ratchet failed (exit $ratchetExit); see .pcai/assessment/quality.json" 'error'
        return $false
    }
    Write-BuildStep 'Quality ratchet passed' 'success'
    return $true
}

function Invoke-TomlQuality {
    param(
        [switch]$WriteMode
    )

    if (Get-Command taplo -ErrorAction SilentlyContinue) {
        $taploConfig = Join-Path $script:ProjectRoot 'taplo.toml'
        $args = @('fmt')
        if (Test-Path $taploConfig) { $args += @('--config', $taploConfig) }
        if (-not $WriteMode) { $args += '--check' }
        $args += '.'

        Push-Location $script:ProjectRoot
        try {
            & taplo @args 2>&1 | Out-Null
            if ($LASTEXITCODE -ne 0) {
                Write-BuildStep 'taplo TOML quality pass failed' 'error'
                return $false
            }
            Write-BuildStep 'taplo TOML quality pass complete' 'success'
            return $true
        } finally {
            Pop-Location
        }
    }

    Write-BuildStep 'taplo not found; skipping TOML format checks' 'warning'
    return $true
}

function Invoke-RustDependencyRefresh {
    Write-BuildPhase 'Dependencies' 'Refreshing Rust dependency graph and warming local cache'

    $targets = Get-QualityTargets
    if (-not $targets -or $targets.Count -eq 0) {
        Write-BuildStep 'No Rust targets found for dependency refresh' 'warning'
        return $true
    }

    $ok = $true
    foreach ($target in $targets) {
        $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
        $logFile = Join-Path $script:BuildLogsDir "deps_$($target.Name)_$timestamp.log"

        if ($script:DependencyStrategy -eq 'update') {
            Write-BuildStep "Updating lockfile in $($target.Name)..." 'running'
            Push-Location $target.Path
            try {
                & cargo update -w 2>&1 | Tee-Object -FilePath $logFile | Out-Null
                if ($LASTEXITCODE -ne 0) {
                    $ok = $false
                    Write-BuildStep "cargo update failed for $($target.Name)" 'error'
                    continue
                }
            } finally {
                Pop-Location
            }
        }

        Write-BuildStep "Fetching crates in $($target.Name)..." 'running'
        $fetchArgs = Add-CargoDependencyFlags -CargoArgs @('fetch')
        Push-Location $target.Path
        try {
            & cargo @fetchArgs 2>&1 | Tee-Object -FilePath $logFile | Out-Null
            if ($LASTEXITCODE -ne 0) {
                $ok = $false
                Write-BuildStep "cargo fetch failed for $($target.Name)" 'error'
            } else {
                Write-BuildStep "Dependency refresh passed for $($target.Name)" 'success'
            }
        } finally {
            Pop-Location
        }
    }

    return $ok
}

function Invoke-RagQuality {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Write-BuildStep 'uv not found; skipping RAG semantic overlap checks' 'warning'
        return $true
    }

    $clusterScript = Join-Path $script:ProjectRoot 'Deploy\rag-database\cluster_rag.py'
    if (-not (Test-Path $clusterScript)) {
        return $true
    }

    Write-BuildStep 'Running RAG cluster deduplication crawler...' 'running'
    $dbUrl = if ($env:PCAI_DB_URL) { $env:PCAI_DB_URL } else { 'postgresql://pcai_user:changeme@localhost/semantic_rag' }

    $ragArgs = @('run', $clusterScript, '--db', $dbUrl, '--ci-mode')
    $ragResult = Invoke-NativeCommandCapture -FilePath 'uv' -ArgumentList $ragArgs -WorkingDirectory $script:ProjectRoot

    if ($ragResult.ExitCode -eq 2) {
        $msg = if ($ragResult.StdOut.Count -gt 0) { $ragResult.StdOut[-1] } else { 'Semantic overlap detected.' }
        Write-BuildStep "RAG cluster deduplication failed: $msg" 'error'
        return $false
    } elseif ($ragResult.ExitCode -ne 0) {
        $msg = if ($ragResult.StdErr.Count -gt 0) { $ragResult.StdErr[0] } else { 'Execution failed.' }
        Write-BuildStep "RAG cluster deduplication error: $msg" 'warning'
        return $true
    }

    Write-BuildStep 'RAG cluster deduplication passed (no semantic overlap violations)' 'success'
    return $true
}

function ConvertTo-GateVerdict {
    # Collapses whatever a lint gate function emitted into one Boolean. A gate passes only if it emitted at least
    # one Boolean and none of them is $false; stray strings or objects can no longer turn a failure into a pass.
    param($Result)
    $flags = @($Result | Where-Object { $_ -is [bool] })
    return ($flags.Count -gt 0 -and $flags -notcontains $false)
}

function Invoke-QualityPipeline {
    param(
        [ValidateSet('lint', 'format', 'fix')]
        [string]$Mode,
        [ValidateSet('all', 'rust-check', 'rust-clippy', 'rust-fmt', 'rust-inference-check', 'rust-inference-clippy', 'rust-inference-fmt', 'dotnet-format', 'powershell', 'docs', 'astgrep', 'toml', 'rag-quality', 'ratchet')]
        [string]$Profile
    )

    Write-BuildPhase 'Quality' "Running quality pipeline ($Mode / $Profile)"
    $fixMode = $AutoFix -or ($Mode -eq 'fix')
    $ok = $true

    switch ($Profile) {
        'rust-check' { return (Invoke-RustQuality -Mode 'check') }
        'rust-clippy' { return (Invoke-RustQuality -Mode 'clippy') }
        'rust-fmt' { return (Invoke-RustQuality -Mode 'fmt' -WriteMode:$fixMode) }
        'rust-inference-check' { return (Invoke-RustInferenceQuality -Mode 'check') }
        'rust-inference-clippy' { return (Invoke-RustInferenceQuality -Mode 'clippy') }
        'rust-inference-fmt' { return (Invoke-RustInferenceQuality -Mode 'fmt' -WriteMode:$fixMode) }
        'dotnet-format' { return (Invoke-DotnetFormatQuality -WriteMode:$fixMode) }
        'powershell' { return (Invoke-PowerShellQuality -WriteMode:$fixMode) }
        'docs' { return (Invoke-PrettierQuality -WriteMode:$fixMode) }
        'astgrep' { return (Invoke-AstGrepCheck -EnableAutoFix:$fixMode -AllowMissing:$AllowMissingTools) }
        'ratchet' {
            if ($Mode -ne 'lint') {
                Write-BuildStep 'Quality ratchet applies to lint only; nothing to do' 'skip'
                return $true
            }
            return (Invoke-QualityRatchetCheck)
        }
        'toml' { return (Invoke-TomlQuality -WriteMode:$fixMode) }
        'rag-quality' { return (Invoke-RagQuality) }
        default {
            $profiles = @()
            if ($Mode -eq 'lint') {
                $profiles = @('astgrep', 'ratchet', 'rag-quality', 'rust-check', 'rust-clippy', 'rust-fmt', 'dotnet-format', 'powershell', 'docs', 'toml')
            } elseif ($Mode -eq 'format') {
                $profiles = @('rust-fmt', 'dotnet-format', 'powershell', 'docs', 'toml')
            } else {
                $profiles = @('astgrep', 'rag-quality', 'rust-fmt', 'dotnet-format', 'powershell', 'docs', 'toml')
            }

            Write-BuildStep "Launching $($profiles.Count) parallel quality gates concurrently..." 'running'

            $jobs = @()
            $pwshExe = (Get-Process -Id $PID).Path
            if (-not $pwshExe) { $pwshExe = 'pwsh' }

            $buildScriptPath = Join-Path $script:ProjectRoot 'Build.ps1'

            # Consolidate concurrent outputs into NDJSON
            $qaLogFile = Join-Path $script:BuildLogsDir 'BUILD_QA_LOGS.jsonl'
            if (Test-Path $qaLogFile) { Remove-Item $qaLogFile -Force -ErrorAction SilentlyContinue }

            foreach ($p in $profiles) {
                $jobArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $buildScriptPath, '-Component', 'lint', '-LintProfile', $p)
                if ($AutoFix -or $Mode -eq 'fix') { $jobArgs += '-AutoFix' }
                if ($SkipQualityGate) { $jobArgs += '-SkipQualityGate' }
                if ($AllowMissingTools) { $jobArgs += '-AllowMissingTools' }

                $outLog = Join-Path $script:BuildLogsDir "qa_job_$($p)_out.log"
                $errLog = Join-Path $script:BuildLogsDir "qa_job_$($p)_err.log"

                $proc = Start-Process -FilePath $pwshExe -ArgumentList $jobArgs -NoNewWindow -PassThru -RedirectStandardOutput $outLog -RedirectStandardError $errLog
                $jobs += [PSCustomObject]@{ Profile = $p; Process = $proc; OutLog = $outLog; ErrLog = $errLog }
            }

            foreach ($job in $jobs) {
                $job.Process.WaitForExit()
                $exitCode = $job.Process.ExitCode
                $status = if ($exitCode -eq 0) { 'success' } else { 'error' }
                Write-BuildStep "Quality Gate Pipeline: $($job.Profile) exited with code $exitCode" $status

                # Append raw outputs to the centralized QA tracking JSONL container securely
                [PSCustomObject]@{
                    Profile  = $job.Profile
                    ExitCode = $exitCode
                    Output   = if (Test-Path $job.OutLog) { Get-Content $job.OutLog -Raw } else { '' }
                    Error    = if (Test-Path $job.ErrLog) { Get-Content $job.ErrLog -Raw } else { '' }
                } | ConvertTo-Json -Compress | Out-File -FilePath $qaLogFile -Append -Encoding UTF8

                if ($exitCode -ne 0) { $ok = $false }
            }
        }
    }

    return $ok
}

function Test-QualityProfileRequiresRust {
    param(
        [ValidateSet('lint', 'format', 'fix')]
        [string]$Mode,
        [ValidateSet('all', 'rust-check', 'rust-clippy', 'rust-fmt', 'rust-inference-check', 'rust-inference-clippy', 'rust-inference-fmt', 'dotnet-format', 'powershell', 'docs', 'astgrep', 'toml', 'rag-quality', 'ratchet')]
        [string]$Profile
    )

    if ($Profile -in @('rust-check', 'rust-clippy', 'rust-fmt', 'rust-inference-check', 'rust-inference-clippy', 'rust-inference-fmt')) {
        return $true
    }

    if ($Profile -eq 'all') {
        return ($Mode -in @('lint', 'format', 'fix'))
    }

    return $false
}

#endregion

#region Component Builders

function Invoke-InferenceBuild {
    param(
        [string]$Backend,
        [string]$Configuration,
        [bool]$EnableCuda
    )

    $componentStart = Get-Date
    $buildScript = Join-Path $script:ProjectRoot 'Native\pcai_core\pcai_inference\Invoke-PcaiBuild.ps1'

    if (-not (Test-Path $buildScript)) {
        Write-BuildStep "Build script not found: $buildScript" 'error'
        return @{ Success = $false; Duration = (Get-Date) - $componentStart; Artifacts = @() }
    }

    Write-BuildStep "Building pcai-inference ($Backend)..." 'running'

    # Prepare log file
    $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $logDir = $script:BuildLogsDir
    if (-not (Test-Path $logDir)) {
        New-Item -ItemType Directory -Path $logDir -Force | Out-Null
    }
    $logFile = Join-Path $logDir "build_${Backend}_$timestamp.log"

    # Build arguments
    $buildArgs = @{
        Backend       = $Backend
        Configuration = $Configuration
    }
    if ($EnableCuda) { $buildArgs['EnableCuda'] = $true }
    if ($DisableCache -or $env:PCAI_DISABLE_CACHE -eq '1') { $buildArgs['DisableCache'] = $true }
    # This in-process inference helper inherits the flags already selected above;
    # it does not expose the generic wrapper's NativeOptimize parameter.
    if ($env:CARGO_USE_LLD -eq '1') { $buildArgs['UseLld'] = $true }
    if ($CargoPreflight) {
        $buildArgs['Preflight'] = $true
        $buildArgs['PreflightMode'] = $CargoPreflightMode
        $buildArgs['PreflightBlocking'] = $true
    }

    try {
        # Capture output to log file while showing progress
        $output = & $buildScript @buildArgs 2>&1 | Tee-Object -FilePath $logFile
        $buildExitCode = $LASTEXITCODE
        if ($buildExitCode -ne 0) {
            Write-BuildStep "pcai-inference ($Backend) failed (exit $buildExitCode). See: $logFile" 'error'
            return @{
                Success   = $false
                Duration  = (Get-Date) - $componentStart
                Artifacts = @()
                LogFile   = $logFile
            }
        }

        # Collect artifacts only after the child has succeeded.
        $artifacts = @()
        $inferenceProjectDir = Join-Path $script:ProjectRoot 'Native\pcai_core\pcai_inference'
        $targetDir = Resolve-CargoOutputDirectory -ProjectDir $inferenceProjectDir -Configuration $Configuration

        $binName = if ($Backend -eq 'llamacpp') { 'pcai-llamacpp' } else { 'pcai-mistralrs' }
        $exePath = Join-Path $targetDir "$binName.exe"
        $dllPath = Join-Path $targetDir 'pcai_inference.dll'
        $libDllPath = Join-Path $targetDir 'pcai_inference_lib.dll'

        # Copy to artifacts directory
        $artifactDir = Join-Path $script:BuildArtifactsDir $binName
        if (-not (Test-Path $artifactDir)) {
            New-Item -ItemType Directory -Path $artifactDir -Force | Out-Null
        }

        if (Test-Path $exePath) {
            Copy-Item $exePath -Destination $artifactDir -Force
            $artifacts += "$binName.exe"
        }
        if (Test-Path $dllPath) {
            Copy-Item $dllPath -Destination $artifactDir -Force
            $artifacts += 'pcai_inference.dll'
        }
        if (Test-Path $libDllPath) {
            Copy-Item $libDllPath -Destination $artifactDir -Force
            $artifacts += 'pcai_inference_lib.dll'
            # Compatibility alias: some build paths emit only pcai_inference_lib.dll.
            # Stage a pcai_inference.dll copy for PcaiNative P/Invoke resolution.
            if (-not (Test-Path $dllPath)) {
                Copy-Item $libDllPath -Destination (Join-Path $artifactDir 'pcai_inference.dll') -Force
                $artifacts += 'pcai_inference.dll'
            }
        }

        Write-BuildStep "pcai-inference ($Backend) build complete" 'success'

        return @{
            Success   = $true
            Duration  = (Get-Date) - $componentStart
            Artifacts = $artifacts
            LogFile   = $logFile
        }
    } catch {
        Write-BuildStep "pcai-inference ($Backend) build failed: $($_.Exception.Message)" 'error'
        return @{
            Success   = $false
            Duration  = (Get-Date) - $componentStart
            Artifacts = @()
            LogFile   = $logFile
            Error     = $_.Exception.Message
        }
    }
}

function Get-FunctionGemmaCargoArguments {
    param(
        [ValidateSet('build', 'test')] [string]$Command,
        [ValidateSet('runtime', 'trainer')] [string]$Project,
        [string]$Configuration,
        [switch]$EnableCuda
    )

    $arguments = @($Command, '--no-default-features')
    if ($Configuration -eq 'Release') { $arguments += '--release' }
    if ($Project -eq 'runtime') {
        $arguments += @('--features', $(if ($EnableCuda) { 'cuda' } else { 'model' }))
    } elseif ($EnableCuda) {
        $arguments += @('--features', 'cuda,flash-attn')
    }
    return $arguments
}

function Invoke-FunctionGemmaBuild {
    param([string]$Configuration, [switch]$EnableCuda)

    $componentStart = Get-Date
    $runtimeDir = Join-Path $script:ProjectRoot 'Deploy\rust-functiongemma-runtime'
    $trainDir = Join-Path $script:ProjectRoot 'Deploy\rust-functiongemma-train'
    $projectDirs = @($runtimeDir, $trainDir)

    if ($projectDirs | Where-Object { -not (Test-Path $_) }) {
        Write-BuildStep 'FunctionGemma project directories not found' 'warning'
        return @{ Success = $false; Duration = (Get-Date) - $componentStart; Artifacts = @() }
    }

    Write-BuildStep 'Building FunctionGemma runtime + train crates...' 'running'

    $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $logDir = $script:BuildLogsDir
    if (-not (Test-Path $logDir)) {
        New-Item -ItemType Directory -Path $logDir -Force | Out-Null
    }
    $logFile = Join-Path $logDir "build_functiongemma_$timestamp.log"

    try {
        foreach ($projectDir in $projectDirs) {
            $project = if ($projectDir -eq $runtimeDir) { 'runtime' } else { 'trainer' }
            $cargoArgs = Get-FunctionGemmaCargoArguments -Command build -Project $project -Configuration $Configuration -EnableCuda:$EnableCuda
            $projectSuccess = Invoke-RustBuildCommand -Path $projectDir -CargoArgs $cargoArgs -LogFile $logFile
            if ($projectSuccess -ne $true) {
                Write-BuildStep "FunctionGemma build failed in $projectDir. See: $logFile" 'error'
                return @{
                    Success   = $false
                    Duration  = (Get-Date) - $componentStart
                    Artifacts = @()
                    LogFile   = $logFile
                }
            }
        }

        # Collect artifacts only after both crates have built successfully.
        $artifacts = @()

        $artifactDir = Join-Path $script:BuildArtifactsDir 'functiongemma'
        if (-not (Test-Path $artifactDir)) {
            New-Item -ItemType Directory -Path $artifactDir -Force | Out-Null
        }

        # Copy binaries from both crates
        foreach ($projectDir in $projectDirs) {
            $targetDir = Resolve-CargoOutputDirectory -ProjectDir $projectDir -Configuration $Configuration
            if (-not (Test-Path $targetDir)) { continue }

            Get-ChildItem $targetDir -Filter '*.exe' -ErrorAction SilentlyContinue | ForEach-Object {
                Copy-Item $_.FullName -Destination $artifactDir -Force
                $artifacts += $_.Name
            }
            Get-ChildItem $targetDir -Filter '*.dll' -ErrorAction SilentlyContinue | ForEach-Object {
                Copy-Item $_.FullName -Destination $artifactDir -Force
                $artifacts += $_.Name
            }
        }

        Write-BuildStep 'FunctionGemma build complete' 'success'

        return @{
            Success   = $true
            Duration  = (Get-Date) - $componentStart
            Artifacts = $artifacts
            LogFile   = $logFile
        }
    } catch {
        Write-BuildStep "FunctionGemma build failed: $($_.Exception.Message)" 'error'
        return @{
            Success   = $false
            Duration  = (Get-Date) - $componentStart
            Artifacts = @()
            LogFile   = $logFile
            Error     = $_.Exception.Message
        }
    }
}

function Invoke-FunctionGemmaOperation {
    param(
        [Parameter(Mandatory)]
        [ValidateSet('router-data', 'token-cache', 'train', 'eval')]
        [string]$Operation,
        [string[]]$OperationArgs = @()
    )

    $componentStart = Get-Date
    $trainDir = Join-Path $script:ProjectRoot 'Deploy\rust-functiongemma-train'
    if (-not (Test-Path $trainDir)) {
        Write-BuildStep 'FunctionGemma train crate not found' 'warning'
        return @{ Success = $false; Duration = (Get-Date) - $componentStart; Artifacts = @() }
    }

    $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $logFile = Join-Path $script:BuildLogsDir "build_functiongemma_${Operation}_$timestamp.log"
    $opLabel = switch ($Operation) {
        'router-data' { 'FunctionGemma router dataset generation' }
        'token-cache' { 'FunctionGemma token cache generation' }
        'train' { 'FunctionGemma training run' }
        'eval' { 'FunctionGemma evaluation run' }
    }
    Write-BuildStep "$opLabel..." 'running'

    $repoRoot = $script:ProjectRoot
    $defaultRouterArgs = @(
        '--tools', (Join-Path $repoRoot 'Config\pcai-tools.json'),
        '--output', (Join-Path $repoRoot 'Deploy\rust-functiongemma-train\data\rust_router_train.jsonl'),
        '--diagnose-prompt', (Join-Path $repoRoot 'Deploy\rust-functiongemma-train\examples\router_diagnose_prompt.md'),
        '--chat-prompt', (Join-Path $repoRoot 'Deploy\rust-functiongemma-train\examples\router_chat_prompt.md'),
        '--scenarios', (Join-Path $repoRoot 'Deploy\rust-functiongemma-train\examples\scenarios.json'),
        '--test-vectors', (Join-Path $repoRoot 'Deploy\rust-functiongemma-train\data\test_vectors.json'),
        '--max-cases', '24'
    )
    $defaultCacheArgs = @(
        '--input', (Join-Path $repoRoot 'Deploy\rust-functiongemma-train\data\rust_router_train.jsonl'),
        '--tokenizer', (Join-Path $repoRoot 'Models\functiongemma-270m-it\tokenizer.json'),
        '--output-dir', (Join-Path $repoRoot 'output\functiongemma-token-cache')
    )
    $defaultEvalArgs = @(
        '--config', (Join-Path $repoRoot 'Config\pcai-functiongemma.json'),
        'eval',
        '--model-path', (Join-Path $repoRoot 'Models\functiongemma-270m-it'),
        '--test-data', (Join-Path $repoRoot 'Deploy\rust-functiongemma-train\data\rust_router_train.jsonl'),
        '--lora-r', '16',
        '--max-new-tokens', '64',
        '--metrics-output', (Join-Path $repoRoot 'Reports\functiongemma_eval_metrics.json'),
        '--quiet'
    )
    $defaultTrainArgs = @(
        '--config', (Join-Path $repoRoot 'Config\pcai-functiongemma.json'),
        'train',
        '--model-path', (Join-Path $repoRoot 'Models\functiongemma-270m-it'),
        '--train-data', (Join-Path $repoRoot 'Deploy\rust-functiongemma-train\data\rust_router_train.jsonl'),
        '--output', (Join-Path $repoRoot 'output\functiongemma-lora'),
        '--epochs', '1',
        '--lr', '1e-5',
        '--lora-r', '16',
        '--lora-alpha', '32',
        '--batch-size', '1',
        '--grad-accum', '4'
    )

    $prepareCargoArgs = @('run', '--locked', '--no-default-features', '--')
    $cargoArgs = switch ($Operation) {
        'router-data' {
            if ($OperationArgs.Count -gt 0) {
                $prepareCargoArgs + @('prepare-router') + $OperationArgs
            } else {
                $prepareCargoArgs + @('prepare-router') + $defaultRouterArgs
            }
        }
        'token-cache' {
            if ($OperationArgs.Count -gt 0) {
                $prepareCargoArgs + @('prepare-cache') + $OperationArgs
            } else {
                $chatTemplate = Join-Path $repoRoot 'Models\functiongemma-270m-it\chat_template.jinja'
                if (Test-Path $chatTemplate) {
                    $prepareCargoArgs + @('prepare-cache') + $defaultCacheArgs + @('--chat-template', $chatTemplate)
                } else {
                    $prepareCargoArgs + @('prepare-cache') + $defaultCacheArgs
                }
            }
        }
        'eval' {
            if ($OperationArgs.Count -gt 0) {
                @('run', '--') + $OperationArgs
            } else {
                @('run', '--') + $defaultEvalArgs
            }
        }
        'train' {
            if ($OperationArgs.Count -gt 0) {
                @('run', '--') + $OperationArgs
            } else {
                @('run', '--') + $defaultTrainArgs
            }
        }
    }

    try {
        $success = Invoke-RustBuildCommand -Path $trainDir -CargoArgs $cargoArgs -LogFile $logFile
        if ($success) {
            Write-BuildStep "$opLabel complete" 'success'
        } else {
            Write-BuildStep "$opLabel failed" 'error'
        }

        return @{
            Success   = $success
            Duration  = (Get-Date) - $componentStart
            Artifacts = @()
            LogFile   = $logFile
        }
    } catch {
        Write-BuildStep "$opLabel failed: $($_.Exception.Message)" 'error'
        return @{
            Success   = $false
            Duration  = (Get-Date) - $componentStart
            Artifacts = @()
            Error     = $_.Exception.Message
        }
    }
}

function Invoke-TuiBuild {
    param([string]$Configuration)

    $componentStart = Get-Date
    $projectPath = Join-Path $script:ProjectRoot 'Native\PcaiChatTui\PcaiChatTui.csproj'

    if (-not (Test-Path $projectPath)) {
        Write-BuildStep "PcaiChatTui project not found: $projectPath" 'warning'
        return @{ Success = $false; Duration = (Get-Date) - $componentStart; Artifacts = @() }
    }

    Write-BuildStep 'Building PcaiChatTui...' 'running'

    $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $logDir = $script:BuildLogsDir
    if (-not (Test-Path $logDir)) {
        New-Item -ItemType Directory -Path $logDir -Force | Out-Null
    }
    $logFile = Join-Path $logDir "build_pcai_chattui_$timestamp.log"

    $publishRoot = Join-Path $script:ProjectRoot ".pcai\build\tmp\pcai-chattui-$($Configuration.ToLower())"

    try {
        $dotnetArgs = @(
            'publish',
            $projectPath
        ) + (Get-DotnetPublishDefaults -Configuration $Configuration) + @(
            '-c', $Configuration,
            '-r', 'win-x64',
            '--self-contained', 'false',
            '-p:PublishSingleFile=false',
            '-o', $publishRoot
        )

        $output = & dotnet @dotnetArgs 2>&1 | Tee-Object -FilePath $logFile
        $success = $LASTEXITCODE -eq 0

        $artifacts = @()
        $artifactDir = Join-Path $script:BuildArtifactsDir 'pcai-chattui'
        if (-not (Test-Path $artifactDir)) {
            New-Item -ItemType Directory -Path $artifactDir -Force | Out-Null
        }

        if ($success -and (Test-Path $publishRoot)) {
            $filesToStage = Get-ChildItem $publishRoot -File -ErrorAction SilentlyContinue | Where-Object {
                $_.Extension -in @('.exe', '.dll', '.json', '.deps.json', '.runtimeconfig.json')
            }

            foreach ($file in $filesToStage) {
                Copy-Item $file.FullName -Destination $artifactDir -Force
                $artifacts += $file.Name
            }
        }

        $status = if ($success) { 'success' } else { 'error' }
        Write-BuildStep 'PcaiChatTui build complete' $status

        return @{
            Success   = $success
            Duration  = (Get-Date) - $componentStart
            Artifacts = $artifacts
            LogFile   = $logFile
        }
    } catch {
        Write-BuildStep "PcaiChatTui build failed: $($_.Exception.Message)" 'error'
        return @{
            Success   = $false
            Duration  = (Get-Date) - $componentStart
            Artifacts = @()
            Error     = $_.Exception.Message
        }
    }
}

function Invoke-DotnetComponentBuild {
    param(
        [Parameter(Mandatory)]
        [string]$ComponentName,
        [string]$ProjectPath,
        [string]$ProjectRelativePath,
        [Parameter(Mandatory)]
        [string]$Configuration
    )

    $componentStart = Get-Date
    if (-not $ProjectPath) {
        if (-not $ProjectRelativePath) {
            throw 'ProjectPath or ProjectRelativePath is required.'
        }
        $projectPath = Join-Path $script:ProjectRoot $ProjectRelativePath
    }

    if (-not (Test-Path $projectPath)) {
        Write-BuildStep "$ComponentName project not found: $projectPath" 'warning'
        return @{ Success = $false; Duration = (Get-Date) - $componentStart; Artifacts = @() }
    }

    if (-not (Get-Command dotnet -ErrorAction SilentlyContinue)) {
        Write-BuildStep "dotnet not found; cannot build $ComponentName" 'error'
        return @{ Success = $false; Duration = (Get-Date) - $componentStart; Artifacts = @() }
    }

    Write-BuildStep "Building $ComponentName..." 'running'

    $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $logFile = Join-Path $script:BuildLogsDir "build_${ComponentName}_$timestamp.log"
    $publishRoot = Join-Path $script:BuildRoot "tmp\$ComponentName-$($Configuration.ToLower())"

    try {
        $dotnetArgs = @(
            'publish',
            $projectPath
        ) + (Get-DotnetPublishDefaults -Configuration $Configuration) + @(
            '-c', $Configuration,
            '-r', 'win-x64',
            '--self-contained', 'false',
            '-p:PublishSingleFile=false',
            '-o', $publishRoot
        )
        if ($script:VersionInfo) {
            $dotnetArgs += @(
                "-p:Version=$($script:VersionInfo.SemVer)",
                "-p:AssemblyVersion=$($script:VersionInfo.AssemblyVersion)",
                "-p:FileVersion=$($script:VersionInfo.FileVersion)",
                "-p:InformationalVersion=$($script:VersionInfo.InformationalVersion)"
            )
        }

        & dotnet @dotnetArgs 2>&1 | Tee-Object -FilePath $logFile | Out-Null
        $success = $LASTEXITCODE -eq 0

        $artifacts = @()
        $artifactDir = Join-Path $script:BuildArtifactsDir $ComponentName
        if (-not (Test-Path $artifactDir)) {
            New-Item -ItemType Directory -Path $artifactDir -Force | Out-Null
        }

        if ($success -and (Test-Path $publishRoot)) {
            $filesToStage = Get-ChildItem $publishRoot -File -ErrorAction SilentlyContinue | Where-Object {
                $_.Extension -in @('.exe', '.dll', '.json', '.deps.json', '.runtimeconfig.json')
            }

            foreach ($file in $filesToStage) {
                $published = Publish-StagedArtifact -SourcePath $file.FullName -DestinationDirectory $artifactDir -DestinationFileName $file.Name -ArtifactKind 'managed-dotnet'
                if ($published) {
                    $artifacts += $file.Name
                }
            }

            if ($ComponentName -eq 'pcai-native') {
                $nativeBundle = Publish-PcaiNativeBundle -PublishRoot $publishRoot -Configuration $Configuration
                if ($nativeBundle) {
                    $artifacts += ("native-bundles/{0}" -f $nativeBundle.BundleName)
                }
            }
        }

        $status = if ($success) { 'success' } else { 'error' }
        Write-BuildStep "$ComponentName build complete" $status

        return @{
            Success   = $success
            Duration  = (Get-Date) - $componentStart
            Artifacts = $artifacts
            LogFile   = $logFile
        }
    } catch {
        Write-BuildStep "$ComponentName build failed: $($_.Exception.Message)" 'error'
        return @{
            Success   = $false
            Duration  = (Get-Date) - $componentStart
            Artifacts = @()
            Error     = $_.Exception.Message
        }
    }
}

function Invoke-MediaBuild {
    param(
        [string]$Configuration,
        [bool]$EnableCuda,
        # Optional: comma-separated CUDA compute capabilities (e.g. "89,120").
        # When provided, sets CUDA_COMPUTE_CAPS before compiling CUDA kernels.
        [string]$CudaComputeCaps
    )

    $componentStart = Get-Date
    $mediaWorkspace = Join-Path $script:ProjectRoot 'Native\pcai_core'
    $mediaLibRoot = Join-Path $mediaWorkspace 'pcai_media'
    $mediaServerRoot = Join-Path $mediaWorkspace 'pcai_media_server'
    $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $logFile = Join-Path $script:BuildLogsDir "build_media_$timestamp.log"
    $artifactDir = Join-Path $script:BuildArtifactsDir 'pcai-media'

    if (-not (Test-Path $artifactDir)) {
        New-Item -ItemType Directory -Path $artifactDir -Force | Out-Null
    }

    # Propagate CUDA compute capability overrides for NVCC kernel compilation
    if ($EnableCuda -and $CudaComputeCaps -and (-not $env:CUDA_COMPUTE_CAPS)) {
        $env:CUDA_COMPUTE_CAPS = $CudaComputeCaps
        Write-BuildStep "CUDA_COMPUTE_CAPS: $CudaComputeCaps" 'success'
    }

    Write-BuildStep 'Building pcai-media (Janus-Pro media agent)...' 'running'
    try {
        $mediaLibArgs = @('build', '--package', 'pcai-media')
        $mediaServerArgs = @('build', '--bin', 'pcai-media')
        if ($Configuration -eq 'Release') {
            $mediaLibArgs += '--release'
            $mediaServerArgs += '--release'
        }

        # Always include ffi so the cdylib exports the C FFI surface for P/Invoke.
        # upscale ships the ONNX Runtime-based RealESRGAN upscaler.
        $mediaLibFeatures = @('ffi', 'upscale')
        $mediaServerFeatures = @()
        if ($EnableCuda) {
            # Full GPU feature set for release CUDA builds:
            # cuda      - candle CUDA backend + NVML device selection
            # cudnn     - cuDNN conv acceleration (forward compat for future fused-attn)
            # flash-attn - FlashAttention-2 for transformer backbone
            # nvml      - NVML GPU selection without full CUDA requirement
            $mediaLibFeatures += 'cuda'
            $mediaLibFeatures += 'cudnn'
            $mediaLibFeatures += 'flash-attn'
            $mediaLibFeatures += 'nvml'
            # cuda-optimized = cuda + cudnn + nvml (composite feature in pcai-media-server)
            $mediaServerFeatures += 'cuda-optimized'
            $mediaServerFeatures += 'flash-attn'
        }
        $mediaLibArgs += @('--features', ($mediaLibFeatures -join ','))
        if ($mediaServerFeatures.Count -gt 0) {
            $mediaServerArgs += @('--features', ($mediaServerFeatures -join ','))
        }

        $mediaLibOk = Invoke-RustBuildCommand -Path $mediaWorkspace -CargoArgs $mediaLibArgs -LogFile $logFile
        if (-not $mediaLibOk) {
            return @{
                Success   = $false
                Duration  = (Get-Date) - $componentStart
                Artifacts = @()
                LogFile   = $logFile
            }
        }

        $mediaServerOk = Invoke-RustBuildCommand -Path $mediaServerRoot -CargoArgs $mediaServerArgs -LogFile $logFile
        if (-not $mediaServerOk) {
            return @{
                Success   = $false
                Duration  = (Get-Date) - $componentStart
                Artifacts = @()
                LogFile   = $logFile
            }
        }

        # Artifact discovery: pcai-media crate outputs come from the workspace target dir.
        # The server binary is named "pcai-media.exe" by the [[bin]] section in Cargo.toml.
        # We rename it to "pcai-media-server.exe" in bin/ for clarity.
        $targetDir = Resolve-CargoOutputDirectory -ProjectDir $mediaWorkspace -Configuration $Configuration
        $serverTargetDir = Resolve-CargoOutputDirectory -ProjectDir $mediaServerRoot -Configuration $Configuration

        $artifacts = @()

        # Stage DLL + import lib + PDB from workspace target
        foreach ($file in @('pcai_media.dll', 'pcai_media.dll.lib', 'pcai_media.pdb')) {
            $src = Join-Path $targetDir $file
            if (Test-Path $src) {
                Publish-StagedArtifact -SourcePath $src -DestinationDirectory $artifactDir -DestinationFileName $file -ArtifactKind 'native-rust' | Out-Null
                $artifacts += $file
            }
        }

        # Stage server binary (rename to pcai-media-server.exe)
        foreach ($pair in @(@('pcai-media.exe', 'pcai-media-server.exe'), @('pcai-media.pdb', 'pcai-media-server.pdb'))) {
            $srcName = $pair[0]; $dstName = $pair[1]
            $src = Join-Path $serverTargetDir $srcName
            if (-not (Test-Path $src)) { $src = Join-Path $targetDir $srcName }
            if (Test-Path $src) {
                Publish-StagedArtifact -SourcePath $src -DestinationDirectory $artifactDir -DestinationFileName $dstName -ArtifactKind 'native-rust' | Out-Null
                $artifacts += $dstName
            }
        }

        # Deploy to bin/ (runtime location used by PowerShell modules and tests)
        $runtimeBinDir = Join-Path $script:ProjectRoot 'bin'
        if (-not (Test-Path $runtimeBinDir)) {
            New-Item -ItemType Directory -Path $runtimeBinDir -Force | Out-Null
        }

        foreach ($file in @('pcai_media.dll', 'pcai_media.dll.lib', 'pcai_media.pdb')) {
            $src = Join-Path $targetDir $file
            if (Test-Path $src) {
                Copy-Item -Path $src -Destination (Join-Path $runtimeBinDir $file) -Force
                Write-BuildStep "Deployed: bin/$file" 'success'
            }
        }

        # Deploy server exe as pcai-media-server.exe to bin/
        $serverSrc = Join-Path $serverTargetDir 'pcai-media.exe'
        if (-not (Test-Path $serverSrc)) { $serverSrc = Join-Path $targetDir 'pcai-media.exe' }
        if (Test-Path $serverSrc) {
            $serverDst = Join-Path $runtimeBinDir 'pcai-media-server.exe'
            Copy-Item -Path $serverSrc -Destination $serverDst -Force
            Write-BuildStep 'Deployed: bin/pcai-media-server.exe' 'success'

            # Create symlink in ~/bin/ pointing to bin/pcai-media-server.exe
            New-HomeBinSymlink -TargetPath $serverDst -LinkName 'pcai-media-server.exe'
        }

        # Also deploy DLL to ~/bin/ so it's on PATH for tools that load it dynamically
        $dllBinPath = Join-Path $runtimeBinDir 'pcai_media.dll'
        if (Test-Path $dllBinPath) {
            New-HomeBinSymlink -TargetPath $dllBinPath -LinkName 'pcai_media.dll'
        }

        return @{
            Success   = $true
            Duration  = (Get-Date) - $componentStart
            Artifacts = $artifacts
            LogFile   = $logFile
        }
    } catch {
        Write-BuildStep "pcai-media build failed: $($_.Exception.Message)" 'error'
        return @{
            Success   = $false
            Duration  = (Get-Date) - $componentStart
            Artifacts = @()
            Error     = $_.Exception.Message
        }
    }
}

function Invoke-MediaConvertBuild {
    [CmdletBinding()]
    param()

    $componentStart = Get-Date
    $convertScript = Join-Path $script:ProjectRoot 'Tools\Convert-JanusToGGUF.py'
    $venvPython = Join-Path $script:ProjectRoot 'AI-Media\.venv\Scripts\python.exe'
    $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $logFile = Join-Path $script:BuildLogsDir "media_convert_$timestamp.log"

    Write-BuildPhase 'MediaConvert' 'Running GGUF model conversion for Janus-Pro'

    if (-not (Test-Path $convertScript)) {
        Write-BuildStep "Convert script not found: $convertScript" 'error'
        return @{ Success = $false; Duration = (Get-Date) - $componentStart; Artifacts = @() }
    }

    # Resolve Python interpreter: prefer AI-Media venv, then uv-managed python
    $pythonExe = $null
    if (Test-Path $venvPython) {
        $pythonExe = $venvPython
        Write-BuildStep "Using AI-Media venv Python: $pythonExe" 'success'
    } elseif (Get-Command uv -ErrorAction SilentlyContinue) {
        # uv run python is the canonical way per project conventions
        Write-BuildStep 'AI-Media venv not found; falling back to uv run python' 'warning'
    } else {
        Write-BuildStep 'Neither AI-Media/.venv nor uv found; cannot run model conversion' 'error'
        return @{ Success = $false; Duration = (Get-Date) - $componentStart; Artifacts = @() }
    }

    Write-BuildStep "Running model conversion: $convertScript" 'running'
    Push-Location $script:ProjectRoot
    try {
        if ($pythonExe) {
            & $pythonExe $convertScript 2>&1 | Tee-Object -FilePath $logFile | Out-Null
        } else {
            # uv run path
            & uv run python $convertScript 2>&1 | Tee-Object -FilePath $logFile | Out-Null
        }

        $success = ($LASTEXITCODE -eq 0)
        if ($success) {
            Write-BuildStep 'Model conversion completed successfully' 'success'
        } else {
            Write-BuildStep "Model conversion failed (exit $LASTEXITCODE). See: $logFile" 'error'
        }

        return @{
            Success   = $success
            Duration  = (Get-Date) - $componentStart
            Artifacts = @()
            LogFile   = $logFile
        }
    } catch {
        Write-BuildStep "Model conversion threw: $($_.Exception.Message)" 'error'
        return @{
            Success   = $false
            Duration  = (Get-Date) - $componentStart
            Artifacts = @()
            Error     = $_.Exception.Message
        }
    } finally {
        Pop-Location
    }
}

function Invoke-NukeNulBuild {
    param([string]$Configuration)

    $componentStart = Get-Date
    $nukeRoot = Resolve-NukeNulProjectRoot
    if (-not $nukeRoot) {
        Write-BuildStep 'NukeNul project root not found. Set NUKENUL_ROOT or install the external repo at C:\codedev\nukenul' 'warning'
        return @{ Success = $false; Duration = (Get-Date) - $componentStart; Artifacts = @() }
    }
    $rustDir = Join-Path $nukeRoot 'nuker_core'
    $projectPath = Join-Path $nukeRoot 'NukeNul.csproj'
    $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $logFile = Join-Path $script:BuildLogsDir "build_nukenul_$timestamp.log"
    $artifactDir = Join-Path $script:BuildArtifactsDir 'nukenul'

    if (-not (Test-Path $rustDir) -or -not (Test-Path $projectPath)) {
        Write-BuildStep 'NukeNul project structure not found' 'warning'
        return @{ Success = $false; Duration = (Get-Date) - $componentStart; Artifacts = @() }
    }

    if (-not (Test-Path $artifactDir)) {
        New-Item -ItemType Directory -Path $artifactDir -Force | Out-Null
    }

    Write-BuildStep 'Building NukeNul (Rust DLL + .NET host)...' 'running'
    try {
        $cargoArgs = @('build')
        if ($Configuration -eq 'Release') { $cargoArgs += '--release' }

        $rustOk = Invoke-RustBuildCommand -Path $rustDir -CargoArgs $cargoArgs -LogFile $logFile
        if (-not $rustOk) {
            return @{
                Success   = $false
                Duration  = (Get-Date) - $componentStart
                Artifacts = @()
                LogFile   = $logFile
            }
        }

        $rustTarget = Resolve-CargoOutputDirectory -ProjectDir $rustDir -Configuration $Configuration
        $rustDll = Join-Path $rustTarget 'nuker_core.dll'
        if (Test-Path $rustDll) {
            Publish-StagedArtifact -SourcePath $rustDll -DestinationDirectory $nukeRoot -DestinationFileName 'nuker_core.dll' -ArtifactKind 'native-rust' | Out-Null
            Publish-StagedArtifact -SourcePath $rustDll -DestinationDirectory $artifactDir -DestinationFileName 'nuker_core.dll' -ArtifactKind 'native-rust' | Out-Null
        }

        $dotnetResult = Invoke-DotnetComponentBuild -ComponentName 'nukenul' -ProjectPath $projectPath -Configuration $Configuration
        $artifacts = @($dotnetResult.Artifacts)
        if (Test-Path $rustDll) {
            $artifacts += 'nuker_core.dll'
        }

        return @{
            Success   = $dotnetResult.Success
            Duration  = (Get-Date) - $componentStart
            Artifacts = $artifacts
            LogFile   = $logFile
        }
    } catch {
        Write-BuildStep "NukeNul build failed: $($_.Exception.Message)" 'error'
        return @{
            Success   = $false
            Duration  = (Get-Date) - $componentStart
            Artifacts = @()
            Error     = $_.Exception.Message
        }
    }
}

#endregion

#region Manifest Generation

function New-BuildManifest {
    param(
        [hashtable]$Results,
        [string]$Configuration,
        [bool]$EnableCuda
    )

    Write-BuildPhase 'Manifest' 'Generating build manifest'

    $artifactsDir = $script:BuildArtifactsDir
    $manifestPath = Join-Path $artifactsDir 'manifest.json'

    $artifacts = @()

    # Collect all artifacts with hashes
    Get-ChildItem $artifactsDir -Recurse -File | Where-Object { $_.Name -ne 'manifest.json' } | ForEach-Object {
        $relativePath = $_.FullName.Substring($artifactsDir.Length + 1)
        $hash = (Get-FileHash $_.FullName -Algorithm SHA256).Hash
        $artifacts += @{
            path     = $relativePath
            size     = $_.Length
            sha256   = $hash
            modified = $_.LastWriteTimeUtc.ToString('o')
        }
    }

    # Get version info from environment or git
    $version = if ($env:PCAI_VERSION) { $env:PCAI_VERSION } else { '0.1.0+unknown' }
    $semver = if ($env:PCAI_SEMVER) { $env:PCAI_SEMVER } else { '0.1.0' }

    $fallbackGitCommit = ((git rev-parse HEAD 2>$null) -replace '\s', '')
    if (-not $fallbackGitCommit) { $fallbackGitCommit = 'unknown' }
    $fallbackGitCommitShort = if ($fallbackGitCommit.Length -ge 7) {
        $fallbackGitCommit.Substring(0, 7)
    } else {
        $fallbackGitCommit
    }

    $manifest = @{
        manifestVersion    = '2.0'
        pcaiVersion        = $version
        semver             = $semver
        releaseTag         = if ($env:PCAI_RELEASE_TAG) { $env:PCAI_RELEASE_TAG } elseif ($script:VersionInfo) { $script:VersionInfo.ReleaseTag } else { '' }
        buildTime          = (Get-Date).ToUniversalTime().ToString('o')
        buildTimestampUnix = [int][double]::Parse((Get-Date -UFormat %s))
        configuration      = $Configuration
        cuda               = $EnableCuda
        platform           = 'win-x64'
        gitCommit          = if ($env:PCAI_GIT_HASH) { $env:PCAI_GIT_HASH } else { $fallbackGitCommit }
        gitCommitShort     = if ($env:PCAI_GIT_HASH_SHORT) { $env:PCAI_GIT_HASH_SHORT } else { $fallbackGitCommitShort }
        gitBranch          = if ($env:PCAI_GIT_BRANCH) { $env:PCAI_GIT_BRANCH } else { (git rev-parse --abbrev-ref HEAD 2>$null) -replace '\s', '' }
        gitTag             = $env:PCAI_GIT_TAG
        buildType          = if ($env:PCAI_BUILD_TYPE) { $env:PCAI_BUILD_TYPE } else { 'dev' }
        components         = @{}
        artifacts          = $artifacts
    }

    foreach ($name in $Results.Keys) {
        $result = $Results[$name]
        $manifest.components[$name] = @{
            success   = $result.Success
            duration  = $result.Duration.TotalSeconds
            artifacts = $result.Artifacts
        }
    }

    $manifest | ConvertTo-Json -Depth 10 | Out-File $manifestPath -Encoding UTF8
    Write-BuildStep 'Created manifest.json' 'success'

    return $manifestPath
}

#endregion

#region Package Creation

function Get-BuildDeployBundleName {
    param([bool]$EnableCuda)

    $variant = if ($EnableCuda) { 'cuda' } else { 'cpu' }
    $version = if ($env:PCAI_VERSION) { $env:PCAI_VERSION } else { '0.1.0+unknown' }
    $safeVersion = ($version -replace '[^A-Za-z0-9\.\-\+_]', '_') -replace '\+', '_'
    return "pc-ai-bundle-$safeVersion-$variant-win64"
}

function Save-BuildPublicationOutputs {
    param([bool]$EnableCuda, [bool]$Package, [bool]$Deploy)

    # Archive only the standard destinations produced by this invocation.
    $variant = if ($EnableCuda) { 'cuda' } else { 'cpu' }
    $relativePaths = @('artifacts/manifest.json')
    if ($Package) {
        $relativePaths += foreach ($component in $script:BuildPackageComponents) {
            "packages/$component-$variant-win64.zip"
        }
    }
    if ($Deploy) {
        $bundleName = Get-BuildDeployBundleName -EnableCuda $EnableCuda
        $relativePaths += "deploy/$bundleName", "packages/$bundleName.zip"
    }

    # Refuse junctions and symlinks at the managed roots or output entries.
    $buildRoot = [IO.Path]::GetFullPath($script:BuildRoot)
    $previousRoot = Join-Path $buildRoot 'previous-outputs'
    $ancestors = [Collections.Generic.Stack[string]]::new()
    for ($parent = [IO.DirectoryInfo]::new($buildRoot); $parent; $parent = $parent.Parent) {
        $ancestors.Push($parent.FullName)
    }
    $managedDirectories = @($ancestors) + @($previousRoot)
    $managedDirectories += $relativePaths | ForEach-Object {
        Split-Path -Parent (Join-Path $buildRoot $_)
    } | Select-Object -Unique
    foreach ($directory in $managedDirectories) {
        try {
            $item = Get-Item -LiteralPath $directory -Force -ErrorAction Stop
        } catch [Management.Automation.ItemNotFoundException] {
            continue
        }
        if (-not $item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Cannot archive build outputs through $directory. A regular directory is required."
        }
    }

    $outputs = foreach ($relativePath in $relativePaths) {
        $path = Join-Path $buildRoot $relativePath
        try {
            $item = Get-Item -LiteralPath $path -Force -ErrorAction Stop
        } catch [Management.Automation.ItemNotFoundException] {
            continue
        }
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw "Cannot archive a build output reparse point at $path."
        }
        $relativePath
    }
    if (-not $outputs) { return }

    $archiveRoot = Join-Path $previousRoot ([guid]::NewGuid().ToString('N'))
    Write-BuildStep "Moving existing publication outputs to $archiveRoot" 'running'
    foreach ($relativePath in $outputs) {
        $source = [IO.Path]::GetFullPath((Join-Path $buildRoot $relativePath))
        $destination = [IO.Path]::GetFullPath((Join-Path $archiveRoot $relativePath))
        $buildPrefix = [IO.Path]::TrimEndingDirectorySeparator($buildRoot) + [IO.Path]::DirectorySeparatorChar
        $archivePrefix = $archiveRoot + [IO.Path]::DirectorySeparatorChar
        if (-not $source.StartsWith($buildPrefix, [StringComparison]::Ordinal) -or
            -not $destination.StartsWith($archivePrefix, [StringComparison]::Ordinal)) {
            throw "Refusing to archive a path outside the build output roots: $relativePath."
        }
        try {
            New-Item -ItemType Directory -Path (Split-Path -Parent $destination) -Force -ErrorAction Stop | Out-Null
            Move-Item -LiteralPath $source -Destination $destination -Force -ErrorAction Stop
        } catch {
            throw "Build output retirement failed at $source. Remaining standard paths can contain prior output. Check $archiveRoot for files already moved. $($_.Exception.Message)"
        }
    }
}

function New-ReleasePackages {
    param([string]$Configuration, [bool]$EnableCuda)

    Write-BuildPhase 'Package' 'Creating release packages'

    $artifactsDir = $script:BuildArtifactsDir
    $packagesDir = $script:BuildPackagesDir
    $variant = if ($EnableCuda) { 'cuda' } else { 'cpu' }

    $packages = @()

    foreach ($component in $script:BuildPackageComponents) {
        $componentDir = Join-Path $artifactsDir $component
        if (-not (Test-Path $componentDir) -or (Get-ChildItem $componentDir).Count -eq 0) {
            continue
        }

        $packageName = "$component-$variant-win64.zip"
        $packagePath = Join-Path $packagesDir $packageName

        Write-BuildStep "Creating $packageName..." 'running'

        Compress-Archive -Path "$componentDir\*" -DestinationPath $packagePath -Force
        $packages += $packagePath

        Write-BuildStep "Created $packageName" 'success'
    }

    return $packages
}

#endregion

#region Test and Deploy

function Invoke-PostBuildTests {
    param(
        [string[]]$BuildTargets,
        [string]$Configuration,
        [switch]$EnableCuda
    )

    Write-BuildPhase 'Test' 'Running post-build test suites'

    $testFailures = @()
    $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'

    $runInferenceTests = @($BuildTargets | Where-Object { $_ -in @('llamacpp', 'mistralrs') }).Count -gt 0
    if ($runInferenceTests) {
        $inferenceProject = Join-Path $script:ProjectRoot 'Native\pcai_core\pcai_inference'
        $baseArgs = @('test', '--no-default-features', '--features')

        $featuresToTest = @()
        if ($BuildTargets -contains 'llamacpp') { $featuresToTest += 'server,ffi,llamacpp' }
        if ($BuildTargets -contains 'mistralrs') { $featuresToTest += 'server,ffi,mistralrs-backend' }
        if ($featuresToTest.Count -eq 0) { $featuresToTest += 'server,ffi' }

        foreach ($featureSet in $featuresToTest | Select-Object -Unique) {
            $logFile = Join-Path $script:BuildLogsDir "test_inference_$timestamp.log"
            Write-BuildStep "Testing pcai-inference ($featureSet)..." 'running'
            $ok = Invoke-RustBuildCommand -Path $inferenceProject -CargoArgs ($baseArgs + @($featureSet, '--lib')) -LogFile $logFile
            if (-not $ok) {
                $testFailures += "pcai-inference:$featureSet"
                Write-BuildStep "pcai-inference tests failed ($featureSet)" 'error'
            } else {
                Write-BuildStep "pcai-inference tests passed ($featureSet)" 'success'
            }
        }
    }

    if ($BuildTargets -contains 'functiongemma') {
        $runtimeDir = Join-Path $script:ProjectRoot 'Deploy\rust-functiongemma-runtime'
        $trainDir = Join-Path $script:ProjectRoot 'Deploy\rust-functiongemma-train'

        foreach ($path in @($runtimeDir, $trainDir)) {
            $name = Split-Path $path -Leaf
            $logFile = Join-Path $script:BuildLogsDir "test_${name}_$timestamp.log"
            Write-BuildStep "Testing $name..." 'running'
            $project = if ($path -eq $runtimeDir) { 'runtime' } else { 'trainer' }
            $cargoArgs = Get-FunctionGemmaCargoArguments -Command test -Project $project -Configuration $Configuration -EnableCuda:$EnableCuda
            $ok = Invoke-RustBuildCommand -Path $path -CargoArgs $cargoArgs -LogFile $logFile
            if (-not $ok) {
                $testFailures += $name
                Write-BuildStep "$name tests failed" 'error'
            } else {
                Write-BuildStep "$name tests passed" 'success'
            }
        }
    }

    if ($BuildTargets -contains 'media') {
        $mediaWorkspace = Join-Path $script:ProjectRoot 'Native\\pcai_core'
        $mediaLibProject = Join-Path $mediaWorkspace 'pcai_media'
        $mediaServerProject = Join-Path $mediaWorkspace 'pcai_media_server'
        $mediaLogFile = Join-Path $script:BuildLogsDir "test_media_rust_$timestamp.log"
        $mediaLibRustArgs = if (Get-Command cargo-nextest -ErrorAction SilentlyContinue) {
            @('nextest', 'run')
        } else {
            @('test')
        }
        $mediaServerRustArgs = if (Get-Command cargo-nextest -ErrorAction SilentlyContinue) {
            @('nextest', 'run')
        } else {
            @('test')
        }

        Write-BuildStep 'Testing media Rust crates...' 'running'
        $mediaLibRustOk = Invoke-RustBuildCommand -Path $mediaLibProject -CargoArgs $mediaLibRustArgs -LogFile $mediaLogFile
        $mediaServerRustOk = Invoke-RustBuildCommand -Path $mediaServerProject -CargoArgs $mediaServerRustArgs -LogFile $mediaLogFile
        $mediaRustOk = $mediaLibRustOk -and $mediaServerRustOk
        if (-not $mediaRustOk) {
            $testFailures += 'media-rust'
            Write-BuildStep 'Media Rust tests failed' 'error'
        } else {
            Write-BuildStep 'Media Rust tests passed' 'success'
        }

        $mediaPesterLogFile = Join-Path $script:BuildLogsDir "test_media_pester_$timestamp.log"
        $shellExe = Resolve-PowerShellExecutable
        $pesterArgs = @(
            '-NoProfile',
            '-Command',
            "Invoke-Pester -Path '.\Tests\Unit\PC-AI.Media.Tests.ps1','.\Tests\Functional\Media.Functional.Tests.ps1' -CI"
        )

        Write-BuildStep 'Testing media PowerShell module...' 'running'
        Push-Location $script:ProjectRoot
        try {
            & $shellExe @pesterArgs 2>&1 | Tee-Object -FilePath $mediaPesterLogFile | Out-Null
            $mediaPesterOk = ($LASTEXITCODE -eq 0)
        } finally {
            Pop-Location
        }

        if (-not $mediaPesterOk) {
            $testFailures += 'media-pester'
            Write-BuildStep 'Media PowerShell tests failed' 'error'
        } else {
            Write-BuildStep 'Media PowerShell tests passed' 'success'
        }
    }

    return @{
        Success = (@($testFailures).Count -eq 0)
        Failed  = $testFailures
    }
}

function New-DeployBundle {
    param(
        [string]$Configuration,
        [bool]$EnableCuda
    )

    Write-BuildPhase 'Deploy' 'Creating deploy-ready aggregate bundle'

    $bundleName = Get-BuildDeployBundleName -EnableCuda $EnableCuda
    $bundleRoot = Join-Path $script:BuildDeployDir $bundleName
    $bundleZip = Join-Path $script:BuildPackagesDir "$bundleName.zip"

    if (Test-Path $bundleRoot) {
        Remove-Item $bundleRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
    New-Item -ItemType Directory -Path $bundleRoot -Force | Out-Null

    Copy-Item -Path (Join-Path $script:BuildArtifactsDir '*') -Destination $bundleRoot -Recurse -Force
    if (Test-Path (Join-Path $script:BuildArtifactsDir 'manifest.json')) {
        Copy-Item -Path (Join-Path $script:BuildArtifactsDir 'manifest.json') -Destination $bundleRoot -Force
    }

    if (Test-Path $bundleZip) {
        Remove-Item $bundleZip -Force -ErrorAction SilentlyContinue
    }
    Compress-Archive -Path (Join-Path $bundleRoot '*') -DestinationPath $bundleZip -Force
    Write-BuildStep "Created deploy bundle: $bundleZip" 'success'

    return $bundleZip
}

function Invoke-StandaloneTests {
    [CmdletBinding()]
    param(
        [string]$Configuration = 'Release'
    )

    Write-BuildPhase 'Test' 'Running standalone test suites'

    $failures = [System.Collections.Generic.List[string]]::new()
    $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $shellExe = Resolve-PowerShellExecutable
    $coreWorkspace = Join-Path $script:ProjectRoot 'Native\pcai_core'

    # --- Rust unit tests ---

    # pcai-media lib tests (no GPU required)
    $mediaLibProject = Join-Path $coreWorkspace 'pcai_media'
    if (Test-Path $mediaLibProject) {
        $logFile = Join-Path $script:BuildLogsDir "test_media_lib_$timestamp.log"
        $cargoArgs = @('test', '--package', 'pcai-media', '--no-default-features', '--features', 'ffi', '--lib')
        Write-BuildStep 'Testing pcai-media (ffi, no GPU)...' 'running'
        $ok = Invoke-RustBuildCommand -Path $coreWorkspace -CargoArgs $cargoArgs -LogFile $logFile
        if (-not $ok) { $failures.Add('pcai-media:lib') ; Write-BuildStep 'pcai-media lib tests failed' 'error' }
        else { Write-BuildStep 'pcai-media lib tests passed' 'success' }
    }

    # pcai-media-model lib tests
    $mediaModelProject = Join-Path $coreWorkspace 'pcai_media_model'
    if (Test-Path $mediaModelProject) {
        $logFile = Join-Path $script:BuildLogsDir "test_media_model_$timestamp.log"
        $cargoArgs = @('test', '--package', 'pcai-media-model', '--no-default-features', '--lib')
        Write-BuildStep 'Testing pcai-media-model...' 'running'
        $ok = Invoke-RustBuildCommand -Path $coreWorkspace -CargoArgs $cargoArgs -LogFile $logFile
        if (-not $ok) { $failures.Add('pcai-media-model:lib') ; Write-BuildStep 'pcai-media-model tests failed' 'error' }
        else { Write-BuildStep 'pcai-media-model tests passed' 'success' }
    }

    # pcai-inference lib tests
    $inferenceProject = Join-Path $coreWorkspace 'pcai_inference'
    if (Test-Path $inferenceProject) {
        $logFile = Join-Path $script:BuildLogsDir "test_inference_$timestamp.log"
        $cargoArgs = @('test', '--no-default-features', '--features', 'server,ffi', '--lib')
        Write-BuildStep 'Testing pcai-inference (server,ffi)...' 'running'
        $ok = Invoke-RustBuildCommand -Path $inferenceProject -CargoArgs $cargoArgs -LogFile $logFile
        if (-not $ok) { $failures.Add('pcai-inference:lib') ; Write-BuildStep 'pcai-inference tests failed' 'error' }
        else { Write-BuildStep 'pcai-inference tests passed' 'success' }
    }

    # --- PowerShell Pester tests ---

    $pesterSuites = @(
        @{ Name = 'PC-AI.Gpu';   Path = 'Tests\Unit\PC-AI.Gpu.Tests.ps1' },
        @{ Name = 'PC-AI.Media'; Path = 'Tests\Unit\PC-AI.Media.Tests.ps1' }
    )

    foreach ($suite in $pesterSuites) {
        $testPath = Join-Path $script:ProjectRoot $suite.Path
        if (-not (Test-Path $testPath)) {
            Write-BuildStep "Test file not found, skipping: $($suite.Path)" 'warning'
            continue
        }

        $logFile = Join-Path $script:BuildLogsDir "test_pester_$($suite.Name)_$timestamp.log"
        $pesterArgs = @(
            '-NoProfile',
            '-Command',
            "Invoke-Pester -Path '$testPath' -CI"
        )

        Write-BuildStep "Testing $($suite.Name) (Pester)..." 'running'
        Push-Location $script:ProjectRoot
        try {
            & $shellExe @pesterArgs 2>&1 | Tee-Object -FilePath $logFile | Out-Null
            if ($LASTEXITCODE -eq 0) {
                Write-BuildStep "$($suite.Name) Pester tests passed" 'success'
            } else {
                $failures.Add("pester:$($suite.Name)")
                Write-BuildStep "$($suite.Name) Pester tests failed. See: $logFile" 'error'
            }
        } finally {
            Pop-Location
        }
    }

    $success = ($failures.Count -eq 0)
    if ($success) {
        Write-BuildStep 'All test suites passed' 'success'
    } else {
        Write-BuildStep "Failed suites: $($failures -join ', ')" 'error'
    }

    return @{
        Success  = $success
        Failed   = @($failures)
        Duration = (Get-Date) - $script:StartTime
    }
}

function Invoke-StandaloneBenchmarks {
    [CmdletBinding()]
    param()

    Write-BuildPhase 'Benchmark' 'Running media pipeline benchmarks'

    $benchmarkScript = Join-Path $script:ProjectRoot 'Tests\Benchmarks\Benchmarks.Media.ps1'
    if (-not (Test-Path $benchmarkScript)) {
        Write-BuildStep "Benchmark script not found: $benchmarkScript" 'error'
        return @{ Success = $false; Duration = [TimeSpan]::Zero }
    }

    $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $logFile = Join-Path $script:BuildLogsDir "benchmark_media_$timestamp.log"
    $shellExe = Resolve-PowerShellExecutable

    $pesterArgs = @(
        '-NoProfile',
        '-Command',
        "Invoke-Pester -Path '$benchmarkScript' -Tag 'Benchmark','Media' -CI"
    )

    Write-BuildStep 'Running media benchmarks (Benchmark, Media tags)...' 'running'
    Push-Location $script:ProjectRoot
    try {
        & $shellExe @pesterArgs 2>&1 | Tee-Object -FilePath $logFile | Out-Null
        $success = ($LASTEXITCODE -eq 0)
    } finally {
        Pop-Location
    }

    if ($success) {
        Write-BuildStep 'Media benchmarks completed' 'success'
    } else {
        Write-BuildStep "Media benchmarks failed or reported errors. See: $logFile" 'error'
    }

    return @{
        Success  = $success
        LogFile  = $logFile
        Duration = (Get-Date) - $script:StartTime
    }
}

#endregion

#region Main Execution

Write-BuildHeader 'PC_AI Build System'
Write-Host "  Component:     $Component" -ForegroundColor White
Write-Host "  Configuration: $Configuration" -ForegroundColor White
Write-Host "  CUDA:          $(if ($EnableCuda) { 'Enabled' } else { 'Disabled' })" -ForegroundColor White
Write-Host "  Clean:         $(if ($Clean) { 'Yes' } else { 'No' })" -ForegroundColor White
Write-Host "  Package:       $(if ($Package) { 'Yes' } else { 'No' })" -ForegroundColor White
Write-Host "  RunTests:      $(if ($RunTests) { 'Yes' } else { 'No' })" -ForegroundColor White
Write-Host "  Deploy:        $(if ($Deploy) { 'Yes' } else { 'No' })" -ForegroundColor White
Write-Host "  CargoTools:    $CargoTools" -ForegroundColor White
Write-Host "  Preflight:     $(if ($CargoPreflight) { $CargoPreflightMode } else { 'Disabled' })" -ForegroundColor White
Write-Host "  SyncDefaults:  $(if ($SyncCargoDefaults) { 'Yes' } else { 'No' })" -ForegroundColor White
Write-Host "  NativeOpt:     $(if ($NativeOptimize) { 'Explicit host tuning' } else { 'No' })" -ForegroundColor White
Write-Host "  DisableCache:  $(if ($DisableCache) { 'Yes' } else { 'No' })" -ForegroundColor White
Write-Host "  LintProfile:   $LintProfile" -ForegroundColor White
Write-Host "  DepStrategy:   $DependencyStrategy" -ForegroundColor White
Write-Host "  AutoFix:       $(if ($AutoFix) { 'Yes' } else { 'No' })" -ForegroundColor White
Write-Host "  SkipQGate:     $(if ($SkipQualityGate) { 'Yes' } else { 'No' })" -ForegroundColor White
Write-Host "  FG Args:       $(if ($FunctionGemmaArgs.Count -gt 0) { ($FunctionGemmaArgs -join ' ') } else { '(none)' })" -ForegroundColor White
Write-Host "  Artifacts Root: $script:ArtifactsRoot" -ForegroundColor White

# Clean if requested
if ($Clean) {
    Clear-BuildArtifacts
}

# Initialize directories
Initialize-BuildDirectories

# Quality-only components
if ($Component -in @('lint', 'format', 'fix')) {
    $mode = if ($Component -eq 'lint') { 'lint' } elseif ($Component -eq 'format') { 'format' } else { 'fix' }
    $requiresRustToolchain = Test-QualityProfileRequiresRust -Mode $mode -Profile $LintProfile
    if ($requiresRustToolchain) {
        $versionInfo = Initialize-BuildVersion
        Initialize-PcaiMachineBuildPolicy | Out-Null
        Initialize-CargoToolsDefaults | Out-Null
    } else {
        Write-BuildStep 'Skipping Rust toolchain initialization for non-Rust quality profile' 'skip'
    }
    $qualitySuccess = ConvertTo-GateVerdict (Invoke-QualityPipeline -Mode $mode -Profile $LintProfile)
    exit $(if ($qualitySuccess) { 0 } else { 1 })
}

# Dependency refresh-only component
if ($Component -eq 'deps') {
    $versionInfo = Initialize-BuildVersion
    Initialize-PcaiMachineBuildPolicy | Out-Null
    Initialize-CargoToolsDefaults | Out-Null
    $depsSuccess = Invoke-RustDependencyRefresh
    exit $(if ($depsSuccess) { 0 } else { 1 })
}

# Standalone test runner (no compilation)
if ($Component -eq 'test') {
    $versionInfo = Initialize-BuildVersion
    Initialize-PcaiMachineBuildPolicy | Out-Null
    Initialize-CargoToolsDefaults | Out-Null
    $testResult = Invoke-StandaloneTests -Configuration $Configuration
    exit $(if ($testResult.Success) { 0 } else { 1 })
}

# Standalone benchmark runner (no compilation)
if ($Component -eq 'benchmark') {
    $benchResult = Invoke-StandaloneBenchmarks
    exit $(if ($benchResult.Success) { 0 } else { 1 })
}

# Model conversion (Python-only, no Rust compilation)
if ($Component -eq 'media-convert') {
    $versionInfo = Initialize-BuildVersion
    $convertResult = Invoke-MediaConvertBuild
    exit $(if ($convertResult.Success) { 0 } else { 1 })
}

# Initialize version information (sets PCAI_* environment variables)
$versionInfo = Initialize-BuildVersion

# Retire the last publication before preflight and component work.
if ($Deploy) {
    $Package = $true
}
Save-BuildPublicationOutputs -EnableCuda $EnableCuda -Package $Package -Deploy $Deploy

# Initialize machine build job cap unconditionally before CargoTools defaults
Initialize-PcaiMachineBuildPolicy | Out-Null

# Initialize CargoTools defaults / wrappers
Initialize-CargoToolsDefaults | Out-Null

# Initialize CUDA / NVIDIA environment when GPU builds are requested.
# Prefer the curated PC-AI.Gpu module when available so we reuse the repo's
# NVIDIA registry and environment-selection logic, then fall back to the
# lower-level CUDA bootstrap script if needed.
$script:CudaComputeCaps = $null
if ($EnableCuda) {
    $gpuInitResult = Initialize-NvidiaBuildEnvironment
    # Extract compute capabilities from GPU inventory for CUDA kernel targeting
    if ($gpuInitResult -and $gpuInitResult.Inventory -and $gpuInitResult.Inventory.Count -gt 0) {
        $script:CudaComputeCaps = Get-CudaComputeCaps -GpuInventory $gpuInitResult.Inventory
        if ($script:CudaComputeCaps) {
            Write-BuildStep "Detected CUDA compute capabilities: $($script:CudaComputeCaps)" 'success'
        }
    } else {
        # Fallback: query nvidia-smi directly
        $script:CudaComputeCaps = Get-CudaComputeCaps -GpuInventory @()
    }
}

# Initialize build acceleration (Ninja, ccache, sccache, lld-link)
Set-BuildAccelerationEnvironment

# Set release-mode flags: RUSTFLAGS="-D warnings" + CUDA_COMPUTE_CAPS
Set-ReleaseBuildFlags -Configuration $Configuration -CudaComputeCaps $script:CudaComputeCaps

# Pre-build quality gate
if (-not $SkipQualityGate) {
    # The pre-build gate stays lenient about a missing sg: a developer building without ast-grep should not
    # be blocked here. Lint (-Component lint) is the fail-closed path.
    $qualityGatePassed = ConvertTo-GateVerdict (Invoke-AstGrepCheck -AllowMissing)
    if (-not $qualityGatePassed) {
        exit 1
    }
}

# Determine what to build
$buildTargets = switch ($Component) {
    'inference' { @('llamacpp', 'mistralrs') }
    'llamacpp' { @('llamacpp') }
    'mistralrs' { @('mistralrs') }
    'functiongemma' { @('functiongemma') }
    'functiongemma-router-data' { @('functiongemma-router-data') }
    'functiongemma-token-cache' { @('functiongemma-token-cache') }
    'functiongemma-train' { @('functiongemma-train') }
    'functiongemma-eval' { @('functiongemma-eval') }
    'tui' { @('tui') }
    'pcainative' { @('pcainative') }
    'servicehost' { @('servicehost') }
    'media' { @('media') }
    'media-convert' { @() }
    'nukenul' { @('nukenul') }
    'lint' { @() }
    'format' { @() }
    'fix' { @() }
    'deps' { @() }
    'test' { @() }
    'benchmark' { @() }
    'native' { @('pcainative', 'servicehost', 'tui', 'nukenul') }
    'all' { @('llamacpp', 'mistralrs', 'functiongemma', 'media', 'pcainative', 'servicehost', 'tui', 'nukenul') }
}

$results = @{}

# Build inference backends
Write-BuildPhase 'Build' 'Compiling native components'

foreach ($target in $buildTargets) {
    if ($target -eq 'functiongemma') {
        $result = Invoke-FunctionGemmaBuild -Configuration $Configuration -EnableCuda:$EnableCuda
        $results['functiongemma'] = $result
        Write-BuildResult 'FunctionGemma' $result.Success $result.Duration $result.Artifacts
    } elseif ($target -eq 'functiongemma-router-data') {
        $result = Invoke-FunctionGemmaOperation -Operation 'router-data' -OperationArgs $FunctionGemmaArgs
        $results['functiongemma-router-data'] = $result
        Write-BuildResult 'functiongemma-router-data' $result.Success $result.Duration $result.Artifacts
    } elseif ($target -eq 'functiongemma-token-cache') {
        $result = Invoke-FunctionGemmaOperation -Operation 'token-cache' -OperationArgs $FunctionGemmaArgs
        $results['functiongemma-token-cache'] = $result
        Write-BuildResult 'functiongemma-token-cache' $result.Success $result.Duration $result.Artifacts
    } elseif ($target -eq 'functiongemma-train') {
        $result = Invoke-FunctionGemmaOperation -Operation 'train' -OperationArgs $FunctionGemmaArgs
        $results['functiongemma-train'] = $result
        Write-BuildResult 'functiongemma-train' $result.Success $result.Duration $result.Artifacts
    } elseif ($target -eq 'functiongemma-eval') {
        $result = Invoke-FunctionGemmaOperation -Operation 'eval' -OperationArgs $FunctionGemmaArgs
        $results['functiongemma-eval'] = $result
        Write-BuildResult 'functiongemma-eval' $result.Success $result.Duration $result.Artifacts
    } elseif ($target -eq 'tui') {
        $result = Invoke-TuiBuild -Configuration $Configuration
        $results['pcai-chattui'] = $result
        Write-BuildResult 'pcai-chattui' $result.Success $result.Duration $result.Artifacts
    } elseif ($target -eq 'pcainative') {
        $result = Invoke-DotnetComponentBuild -ComponentName 'pcai-native' -ProjectRelativePath 'Native\PcaiNative\PcaiNative.csproj' -Configuration $Configuration
        $results['pcai-native'] = $result
        Write-BuildResult 'pcai-native' $result.Success $result.Duration $result.Artifacts
    } elseif ($target -eq 'servicehost') {
        $result = Invoke-DotnetComponentBuild -ComponentName 'pcai-servicehost' -ProjectRelativePath 'Native\PcaiServiceHost\PcaiServiceHost.csproj' -Configuration $Configuration
        $results['pcai-servicehost'] = $result
        Write-BuildResult 'pcai-servicehost' $result.Success $result.Duration $result.Artifacts
    } elseif ($target -eq 'media') {
        $result = Invoke-MediaBuild -Configuration $Configuration -EnableCuda $EnableCuda -CudaComputeCaps $script:CudaComputeCaps
        $results['pcai-media'] = $result
        Write-BuildResult 'pcai-media' $result.Success $result.Duration $result.Artifacts
    } elseif ($target -eq 'nukenul') {
        $result = Invoke-NukeNulBuild -Configuration $Configuration
        $results['nukenul'] = $result
        Write-BuildResult 'nukenul' $result.Success $result.Duration $result.Artifacts
    } else {
        $result = Invoke-InferenceBuild -Backend $target -Configuration $Configuration -EnableCuda $EnableCuda
        $results["pcai-$target"] = $result
        Write-BuildResult "pcai-$target" $result.Success $result.Duration $result.Artifacts
    }
}

$failedCount = @($results.Values | Where-Object { $_.Success -ne $true }).Count

if ($SkipTests) {
    Write-BuildStep 'Post-build tests skipped by request' 'skip'
} elseif ($RunTests) {
    $testResult = Invoke-PostBuildTests -BuildTargets $buildTargets -Configuration $Configuration -EnableCuda:$EnableCuda
    if ($testResult.Success -ne $true) {
        $failedSuites = @($testResult.Failed | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
        $failedCount += [math]::Max(1, $failedSuites.Count)
        if ($failedSuites.Count -eq 0) {
            Write-BuildStep 'Post-build tests did not report success' 'error'
        }
        foreach ($failedSuite in $failedSuites) {
            Write-BuildStep "Test suite failed: $failedSuite" 'error'
        }
    }
} else {
    Write-BuildStep 'Post-build tests not requested. Use -RunTests to execute component-aligned tests, or -Component test for standalone test run.' 'warning'
}

if ($failedCount -gt 0) {
    Write-BuildStep 'Publication outputs skipped because a build or a requested test failed' 'error'
    Write-BuildSummary -Results $results
    exit $failedCount
}

try {
    $manifestPath = New-BuildManifest -Results $results -Configuration $Configuration -EnableCuda $EnableCuda
    if ($Package) {
        $packages = New-ReleasePackages -Configuration $Configuration -EnableCuda $EnableCuda
    }
    if ($Deploy) {
        $deployBundle = New-DeployBundle -Configuration $Configuration -EnableCuda $EnableCuda
    }
} catch {
    Write-BuildStep "Build publication failed: $($_.Exception.Message)" 'error'
    Save-BuildPublicationOutputs -EnableCuda $EnableCuda -Package $Package -Deploy $Deploy
    Write-BuildSummary -Results $results
    throw
}

# Summary
Write-BuildSummary -Results $results -ManifestPath $manifestPath

exit $failedCount

#endregion
