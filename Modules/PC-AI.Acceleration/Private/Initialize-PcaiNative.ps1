#Requires -Version 7.0
<#
.SYNOPSIS
    Initializes PCAI Native DLLs for high-performance operations

.DESCRIPTION
    Loads the native Rust DLLs and C# P/Invoke wrapper for:
    - pcai_core_lib.dll - Unified Core engine (Search, Duplicates, System)
    - PcaiNative.dll    - Managed C# bridge

    Performance depends on the operation and must be measured on the target host.

    IMPORTANT: Requires PowerShell 7+ (.NET 8) for the C# wrapper to load.
#>

# Module-level state for native tools
$script:PcaiNativeLoaded = $false
$script:PcaiNativeVersion = $null
$script:PcaiNativeDllPath = $null
$script:PcaiNativeCoreLibraryPath = $null
$script:PcaiNativeWrapperPath = $null
$script:PcaiNativeArtifactHash = $null
$script:PcaiNativeRid = $null

function Get-PcaiNativeRuntimeIdentifier {
    [CmdletBinding()]
    [OutputType([string])]
    param()

    $osPart = if ([System.Runtime.InteropServices.RuntimeInformation]::IsOSPlatform([System.Runtime.InteropServices.OSPlatform]::Windows)) {
        'win'
    } elseif ([System.Runtime.InteropServices.RuntimeInformation]::IsOSPlatform([System.Runtime.InteropServices.OSPlatform]::OSX)) {
        'osx'
    } else {
        'linux'
    }

    $archPart = switch ([System.Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture) {
        'X64'   { 'x64' }
        'Arm64' { 'arm64' }
        'X86'   { 'x86' }
        'Arm'   { 'arm' }
        default { $_.ToString().ToLowerInvariant() }
    }

    return "$osPart-$archPart"
}

function Get-PcaiNativeLibraryFileName {
    [CmdletBinding()]
    [OutputType([string])]
    param(
        [Parameter()]
        [string]$LibraryName = 'pcai_core_lib'
    )

    $stem = [System.IO.Path]::GetFileNameWithoutExtension($LibraryName.Trim())
    if ($stem.StartsWith('libpcai_', [System.StringComparison]::OrdinalIgnoreCase)) {
        $stem = $stem.Substring(3)
    }

    if ([System.Runtime.InteropServices.RuntimeInformation]::IsOSPlatform([System.Runtime.InteropServices.OSPlatform]::Windows)) {
        return "$stem.dll"
    }
    if ([System.Runtime.InteropServices.RuntimeInformation]::IsOSPlatform([System.Runtime.InteropServices.OSPlatform]::OSX)) {
        return "lib$stem.dylib"
    }
    return "lib$stem.so"
}

function Get-PcaiNativeCandidatePaths {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [string[]]$BasePaths
    )

    $coreFileName = Get-PcaiNativeLibraryFileName -LibraryName 'pcai_core_lib'
    $rid = Get-PcaiNativeRuntimeIdentifier
    $candidates = [System.Collections.Generic.List[string]]::new()

    foreach ($basePath in $BasePaths | Where-Object { $_ } | Select-Object -Unique) {
        $resolved = Resolve-Path -Path $basePath -ErrorAction SilentlyContinue
        if (-not $resolved) {
            continue
        }

        $resolvedPath = $resolved.Path
        if ((Test-Path (Join-Path $resolvedPath $coreFileName)) -or
            (Test-Path (Join-Path $resolvedPath 'PcaiNative.dll')) -or
            (Test-Path (Join-Path $resolvedPath "runtimes/$rid/native/$coreFileName"))) {
            $candidates.Add($resolvedPath)
        }

        $bundleRoots = @(
            (Join-Path $resolvedPath 'native-bundles')
            (Join-Path $resolvedPath 'bundles')
            (Join-Path $resolvedPath 'versions')
        )

        foreach ($bundleRoot in $bundleRoots) {
            if (-not (Test-Path $bundleRoot -PathType Container)) {
                continue
            }

            Get-ChildItem -Path $bundleRoot -Directory -ErrorAction SilentlyContinue |
                Sort-Object -Property LastWriteTime -Descending |
                ForEach-Object {
                    $bundlePath = $_.FullName
                    if ((Test-Path (Join-Path $bundlePath $coreFileName)) -or
                        (Test-Path (Join-Path $bundlePath 'PcaiNative.dll'))) {
                        $candidates.Add($bundlePath)
                    }
                }
        }
    }

    return @($candidates | Select-Object -Unique)
}

function Select-PcaiNativeArtifactPair {
    <#
    .SYNOPSIS
        Picks the PcaiNative.dll wrapper and pcai_core_lib core to load together.
    .DESCRIPTION
        An explicit core prefers a wrapper beside it or at its runtimes/<rid>/native package root.
        Otherwise, discovery prefers the first directory with both artifacts, then the first available halves.
        A core-only override keeps the selected core and uses the discovered wrapper. Split pairs emit a verbose
        diagnostic.
    #>
    [CmdletBinding()]
    [OutputType([pscustomobject])]
    param(
        [Parameter()]
        [string[]]$SearchPaths = @(),

        [Parameter(Mandatory)]
        [string]$CoreFileName,

        [Parameter(Mandatory)]
        [string]$RuntimeIdentifier,

        [Parameter()]
        [string]$ExplicitCorePath
    )

    if ($ExplicitCorePath) {
        $coreDirectory = [System.IO.Path]::GetDirectoryName([System.IO.Path]::GetFullPath($ExplicitCorePath))
        $wrapperDirectories = @($coreDirectory)
        $runtimeLayout = [System.IO.Path]::Combine('runtimes', $RuntimeIdentifier, 'native')
        $runtimeSuffix = [System.IO.Path]::DirectorySeparatorChar + $runtimeLayout
        $pathComparison = if ($IsWindows) { [System.StringComparison]::OrdinalIgnoreCase } else { [System.StringComparison]::Ordinal }
        if ($coreDirectory.EndsWith($runtimeSuffix, $pathComparison)) {
            $wrapperDirectories += $coreDirectory.Substring(0, $coreDirectory.Length - $runtimeLayout.Length)
        }

        foreach ($directory in $wrapperDirectories) {
            $explicitWrapper = Join-Path $directory 'PcaiNative.dll'
            if (Test-Path -LiteralPath $explicitWrapper -PathType Leaf) {
                return [pscustomobject]@{
                    WrapperPath = $explicitWrapper
                    CoreLibPath = $ExplicitCorePath
                    CoLocated   = $true
                }
            }
        }
    }

    $wrapperPath = $null
    $coreLibPath = $ExplicitCorePath
    $coLocated = $false
    $firstWrapper = $null
    $firstCore = $null

    foreach ($searchPath in $SearchPaths) {
        $candidateWrapper = Join-Path $searchPath 'PcaiNative.dll'
        $candidateCore = Join-Path $searchPath $CoreFileName
        $candidateRuntimeCore = Join-Path $searchPath "runtimes/$RuntimeIdentifier/native/$CoreFileName"

        $hasWrapper = Test-Path -LiteralPath $candidateWrapper -PathType Leaf
        $foundCore = if (Test-Path -LiteralPath $candidateCore -PathType Leaf) {
            $candidateCore
        } elseif (Test-Path -LiteralPath $candidateRuntimeCore -PathType Leaf) {
            $candidateRuntimeCore
        }

        if ($hasWrapper -and $foundCore) {
            $wrapperPath = $candidateWrapper
            if (-not $coreLibPath) {
                $coreLibPath = $foundCore
                $coLocated = $true
            }
            break
        }
        if ($hasWrapper -and -not $firstWrapper) { $firstWrapper = $candidateWrapper }
        if ($foundCore -and -not $firstCore) { $firstCore = $foundCore }
    }

    if (-not $wrapperPath) { $wrapperPath = $firstWrapper }
    if (-not $coreLibPath) { $coreLibPath = $firstCore }
    if ($wrapperPath -and $coreLibPath -and -not $coLocated) {
        Write-Verbose "Using a cross-directory pair (Wrapper='$wrapperPath', CoreLib='$coreLibPath')"
    }

    [pscustomobject]@{
        WrapperPath = $wrapperPath
        CoreLibPath = $coreLibPath
        CoLocated   = $coLocated
    }
}

function Set-PcaiProcessEnvironmentVariable {
    <#
    .SYNOPSIS
        Sets a process environment variable, or removes it when the value is null or empty.
    .DESCRIPTION
        PowerShell passes $null to a .NET string parameter as an empty string, and on .NET 9 and later
        SetEnvironmentVariable keeps an empty variable instead of removing it. [NullString]::Value removes it.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [string]$Name,

        [Parameter()]
        [AllowNull()]
        [AllowEmptyString()]
        [string]$Value
    )

    if ([string]::IsNullOrEmpty($Value)) {
        [System.Environment]::SetEnvironmentVariable($Name, [NullString]::Value, 'Process')
    } else {
        [System.Environment]::SetEnvironmentVariable($Name, $Value, 'Process')
    }
}

function Get-PcaiNativeLoadedWrapperAssembly {
    <#
    .SYNOPSIS
        Returns the PcaiNative wrapper assembly already loaded in this process, or nothing.
    .DESCRIPTION
        Assemblies cannot be unloaded, so the first PcaiNative wrapper a process loads is the one every later call uses.
    #>
    [CmdletBinding()]
    [OutputType([System.Reflection.Assembly])]
    param()

    [System.AppDomain]::CurrentDomain.GetAssemblies() |
        Where-Object { $_.GetName().Name -eq 'PcaiNative' } |
        Select-Object -First 1
}

function Initialize-PcaiNative {
    [CmdletBinding()]
    [OutputType([bool])]
    param(
        [Parameter()]
        [switch]$Force
    )

    # Explicit overrides are authoritative, including when they are invalid. Validate
    # before discovery or the loaded-state shortcut so fallback cannot replace intent.
    $coreFileName = Get-PcaiNativeLibraryFileName -LibraryName 'pcai_core_lib'
    $explicitCorePath = $null
    $overrideName = $null
    foreach ($name in @('PCAI_CORE_LIB_PATH', 'PCAI_TEST_CORE_DLL', 'PCAI_NATIVE_DIR')) {
        $value = [System.Environment]::GetEnvironmentVariable($name)
        if ([string]::IsNullOrWhiteSpace($value)) { continue }
        $overrideName = $name
        $explicitCorePath = if ($name -eq 'PCAI_NATIVE_DIR' -or
            (Test-Path -LiteralPath $value -PathType Container)) {
            Join-Path $value $coreFileName
        } else { $value }
        break
    }
    if ($overrideName -and -not (Test-Path -LiteralPath $explicitCorePath -PathType Leaf)) {
        Write-Warning "PCAI Native override $overrideName does not identify an existing core library"
        $script:PcaiNativeLoaded = $false
        $script:PcaiNativeVersion = $null
        $script:PcaiNativeDllPath = $null
        $script:PcaiNativeCoreLibraryPath = $null
        $script:PcaiNativeWrapperPath = $null
        $script:PcaiNativeArtifactHash = $null
        return $false
    }

    # The cached shortcut holds only while the selection is the admitted core. Test-PcaiNativeAvailable and
    # Get-PcaiNativeStatus never pass -Force, so a newly selected core must fall through to the bound-core check.
    $pathComparison = if ($IsWindows) { [System.StringComparison]::OrdinalIgnoreCase } else { [System.StringComparison]::Ordinal }
    $selectionChanged = $explicitCorePath -and $script:PcaiNativeCoreLibraryPath -and
        -not [string]::Equals([System.IO.Path]::GetFullPath($explicitCorePath), [System.IO.Path]::GetFullPath($script:PcaiNativeCoreLibraryPath), $pathComparison)
    if ($script:PcaiNativeLoaded -and -not $Force -and -not $selectionChanged) {
        Write-Verbose 'PCAI Native already loaded, skipping initialization'
        return $true
    }

    # Verify PowerShell 7+
    if ($PSVersionTable.PSVersion.Major -lt 7) {
        Write-Warning "PCAI Native requires PowerShell 7+ (you have $($PSVersionTable.PSVersion))"
        $script:PcaiNativeLoaded = $false
        return $false
    }

    Write-Verbose 'Initializing PCAI Native tools...'
    $rid = Get-PcaiNativeRuntimeIdentifier
    $coreFileName = Get-PcaiNativeLibraryFileName -LibraryName 'pcai_core_lib'
    $script:PcaiNativeRid = $rid

    # Resolve the repo root first so moved checkouts do not depend on ~/PC_AI.
    $startRoot = if ($script:ModuleRoot) { $script:ModuleRoot } else { Split-Path -Parent $PSScriptRoot }
    $repoRoot = $null
    if (Get-Command Resolve-PcaiRepoRoot -ErrorAction SilentlyContinue) {
        try {
            $repoRoot = Resolve-PcaiRepoRoot -StartPath $startRoot
        } catch {}
    }
    if (-not $repoRoot -and $env:PCAI_ROOT -and (Test-Path $env:PCAI_ROOT)) {
        $repoRoot = $env:PCAI_ROOT
    }
    if (-not $repoRoot) {
        try {
            $repoRoot = (Join-Path $startRoot '..\..' | Resolve-Path -ErrorAction Stop).Path
        } catch {}
    }
    if (-not $repoRoot) {
        foreach ($candidate in @((Join-Path $env:USERPROFILE 'PC_AI'), (Join-Path $HOME 'PC_AI')) | Select-Object -Unique) {
            if (-not $candidate -or -not (Test-Path $candidate)) {
                continue
            }

            try {
                $repoRoot = (Resolve-Path -Path $candidate -ErrorAction Stop).Path
                break
            } catch {}
        }
    }

    $bridgeModule = Get-Module -ListAvailable -Name 'PcaiNativeBridge' -ErrorAction SilentlyContinue |
        Sort-Object -Property Version -Descending |
        Select-Object -First 1
    $bridgeBin = $null
    if ($bridgeModule -and $bridgeModule.Path) {
        $bridgeModuleRoot = Split-Path -Parent $bridgeModule.Path
        $bridgeBin = Join-Path $bridgeModuleRoot 'bin'
    }

    # The installed bridge bin is also probed directly: Get-Module only finds it when its parent is on PSModulePath.
    $installedBridgeBin = if ($env:LOCALAPPDATA) {
        Join-Path $env:LOCALAPPDATA 'PowerShell/Modules/PcaiNativeBridge/bin'
    }

    $userHome = if ($HOME) { $HOME } else { $env:USERPROFILE }
    $baseSearchPaths = @(
        $(if ($repoRoot) { Join-Path $repoRoot 'bin' })                                  # Repo bin
        $(if ($repoRoot) { Join-Path $repoRoot "Native/PcaiNative/bin/Release/net8.0/$rid" })
        $(if ($repoRoot) { Join-Path $repoRoot 'Native/PcaiNative/bin/Release/net8.0' })
        $(if ($repoRoot) { Join-Path $repoRoot "Native/PcaiNative/bin/Debug/net8.0/$rid" })
        $(if ($repoRoot) { Join-Path $repoRoot 'Native/PcaiNative/bin/Debug/net8.0' })
        $(if ($repoRoot) { Join-Path $repoRoot '.pcai/build/artifacts/pcai-native' })
        $(if ($repoRoot) { Join-Path $repoRoot 'Native/pcai_core/target/release' })      # Native workspace release
        $(if ($repoRoot) { Join-Path $repoRoot 'target/release' })
        $(if ($repoRoot) { Join-Path $repoRoot 'Native/pcai_core/target/debug' })        # Native workspace debug
        $(if ($repoRoot) { Join-Path $repoRoot 'target/debug' })
        $bridgeBin                                                                         # Installed bridge bin
        $installedBridgeBin                                                                # Installed bridge bin (not on PSModulePath)
        $(if ($userHome) { Join-Path $userHome '.local/bin' })
        $(if ($userHome) { Join-Path $userHome 'PC_AI/bin' })                              # Legacy compatibility path
    ) | Select-Object -Unique | Where-Object { $_ }

    $searchPaths = Get-PcaiNativeCandidatePaths -BasePaths $baseSearchPaths

    $resolvedExplicitCore = $null
    if ($explicitCorePath) {
        $resolvedExplicitCore = (Resolve-Path -LiteralPath $explicitCorePath -ErrorAction Stop).Path
    }

    $pair = Select-PcaiNativeArtifactPair -SearchPaths $searchPaths -CoreFileName $coreFileName -RuntimeIdentifier $rid -ExplicitCorePath $resolvedExplicitCore
    $wrapperPath = $pair.WrapperPath
    $coreLibPath = $pair.CoreLibPath

    if (-not $wrapperPath -or -not $coreLibPath) {
        Write-Verbose "PCAI Native artifacts not found in search paths (Wrapper=$wrapperPath, CoreLib=$coreLibPath, Expected=$coreFileName)"
        $script:PcaiNativeLoaded = $false
        return $false
    }

    $dllPath = Split-Path -Parent $coreLibPath
    Write-Verbose "Found PCAI Native wrapper at '$wrapperPath' and core library at '$coreLibPath'"
    $script:PcaiNativeDllPath = $dllPath
    $script:PcaiNativeCoreLibraryPath = $coreLibPath
    $script:PcaiNativeWrapperPath = $wrapperPath
    # Version and digest describe an admitted core only, so neither survives from an earlier attempt.
    $script:PcaiNativeVersion = $null
    $script:PcaiNativeArtifactHash = $null

    # Restored if this attempt fails. A PCAI_CORE_LIB_PATH left behind would act as an authoritative override on the
    # next call and pin it to the core that was just refused.
    $priorCoreOverride = [System.Environment]::GetEnvironmentVariable('PCAI_CORE_LIB_PATH', 'Process')
    $priorPath = [System.Environment]::GetEnvironmentVariable('PATH', 'Process')
    $failure = $null

    try {
        # Ensure C# NativeResolver sees the exact resolved core library path
        [System.Environment]::SetEnvironmentVariable('PCAI_CORE_LIB_PATH', $coreLibPath, 'Process')

        # Prepend the native library directory to PATH using the OS path separator
        $pathSep = [System.IO.Path]::PathSeparator
        $pathEntries = @($priorPath -split [regex]::Escape([string]$pathSep) | Where-Object { $_ })
        if ($pathEntries -notcontains $dllPath) {
            [System.Environment]::SetEnvironmentVariable('PATH', "$dllPath$pathSep$priorPath", 'Process')
            Write-Verbose "Added $dllPath to process PATH"
        }

        # Check if already loaded
        $loadedAssembly = Get-PcaiNativeLoadedWrapperAssembly

        if (-not $loadedAssembly) {
            Add-Type -Path $wrapperPath -ErrorAction Stop
            Write-Verbose 'Loaded PcaiNative.dll assembly'
        } else {
            # Add-Type is skipped, so the loaded wrapper's types answer every call. Admitting the selected pair while a
            # different wrapper runs would publish a wrapper path for a file that is not loaded.
            $loadedLocation = [string]$loadedAssembly.Location
            if (-not $loadedLocation -or -not [System.IO.Path]::IsPathFullyQualified($loadedLocation) -or
                -not [string]::Equals([System.IO.Path]::GetFullPath($loadedLocation), [System.IO.Path]::GetFullPath($wrapperPath), $pathComparison)) {
                $loadedFrom = if ($loadedLocation) { "'$loadedLocation'" } else { 'from memory, with no file location,' }
                $failure = "PCAI Native wrapper $loadedFrom is already loaded in this process, so '$wrapperPath' cannot be used. Start a new PowerShell session to load a different wrapper."
            } else {
                Write-Verbose "PcaiNative assembly already loaded from '$loadedLocation'"
            }
        }

        # A process binds one core for its lifetime. If it already bound a different one (an earlier selection, or the
        # default loader's bare name), the path and digest published here would describe a file that is not running.
        # Before any binding, the resolver reports the core PCAI_CORE_LIB_PATH names, which is the selected one.
        $resolverType = 'PcaiNative.NativeResolver' -as [type]
        if (-not $failure -and $resolverType -and $resolverType.GetMethod('GetResolvedLibraryPath', [type[]]@([string]))) {
            $boundCore = [PcaiNative.NativeResolver]::GetResolvedLibraryPath('pcai_core_lib')
            if ($boundCore -and (-not [System.IO.Path]::IsPathFullyQualified($boundCore) -or
                    -not [string]::Equals([System.IO.Path]::GetFullPath($boundCore), [System.IO.Path]::GetFullPath($coreLibPath), $pathComparison))) {
                $failure = "PCAI Native core '$boundCore' is already bound in this process, so '$coreLibPath' cannot be used. Start a new PowerShell session to load a different core."
            }
        }

        # Test core availability: PcaiCore admits a core only if it exports the required C ABI and passes its probe.
        if (-not $failure) {
            if ([PcaiNative.PcaiCore]::IsAvailable) {
                $script:PcaiNativeVersion = [PcaiNative.PcaiCore]::Version
                $script:PcaiNativeArtifactHash = (Get-FileHash -LiteralPath $coreLibPath -Algorithm SHA256).Hash
                Write-Verbose "PCAI System version: $($script:PcaiNativeVersion)"
                Write-Verbose 'PCAI Core loaded and functional'
                $script:PcaiNativeLoaded = $true
                return $true
            }
            $failure = "PCAI Native core '$coreLibPath' (wrapper '$wrapperPath') failed admission: it lacks required exports or failed its probe. Rebuild or reinstall the wrapper and core together."
        }
    } catch {
        $failure = "Failed to load PCAI Native wrapper '$wrapperPath' with core '$coreLibPath': $_"
    }

    # Roll back before warning: with -WarningAction Stop the warning throws, and the refused core must not stay pinned.
    Set-PcaiProcessEnvironmentVariable -Name 'PCAI_CORE_LIB_PATH' -Value $priorCoreOverride
    Set-PcaiProcessEnvironmentVariable -Name 'PATH' -Value $priorPath
    $script:PcaiNativeLoaded = $false
    Write-Warning $failure
    return $false
}

function Test-PcaiNativeAvailable {
    <#
    .SYNOPSIS
        Tests if PCAI Native tools are available and functional
    #>
    [CmdletBinding()]
    [OutputType([bool])]
    param()

    # Initialization validates explicit overrides before its cached-state shortcut.
    # Always enter it so status callers cannot bypass that validation.
    $null = Initialize-PcaiNative
    return $script:PcaiNativeLoaded
}

function Get-PcaiNativeStatus {
    <#
    .SYNOPSIS
        Gets detailed status of PCAI Native tools
    #>
    [CmdletBinding()]
    [OutputType([PSCustomObject])]
    param()

    # Ensure initialized
    $available = Test-PcaiNativeAvailable
    $dllPath = $script:PcaiNativeDllPath
    $coreFileName = Get-PcaiNativeLibraryFileName -LibraryName 'pcai_core_lib'
    $inferenceFileName = Get-PcaiNativeLibraryFileName -LibraryName 'pcai_inference'

    $coreAvailable = $false
    $searchAvailable = $false
    $systemAvailable = $false
    $fsAvailable = $false
    $performanceAvailable = $false

    if ($available) {
        $coreAvailable = [PcaiNative.PcaiCore]::IsAvailable
        if (([System.Management.Automation.PSTypeName]'PcaiNative.PcaiSearch').Type) {
            $searchAvailable = [PcaiNative.PcaiSearch]::IsAvailable
        }
        if (([System.Management.Automation.PSTypeName]'PcaiNative.SystemModule').Type) {
            $systemAvailable = [PcaiNative.SystemModule]::IsAvailable
        }
        if (([System.Management.Automation.PSTypeName]'PcaiNative.FsModule').Type) {
            $fsAvailable = [PcaiNative.FsModule]::IsAvailable
        }
        $performanceAvailable = $coreAvailable
    }

    $dlls = $null
    if ($dllPath) {
        $dlls = [PSCustomObject]@{
            PcaiNative = [bool]($script:PcaiNativeWrapperPath -and (Test-Path $script:PcaiNativeWrapperPath))
            CoreLib    = [bool]($script:PcaiNativeCoreLibraryPath -and (Test-Path $script:PcaiNativeCoreLibraryPath))
            Inference  = (Test-Path (Join-Path $dllPath $inferenceFileName))
        }
    }

    [PSCustomObject]@{
        Available         = $available
        Version           = $script:PcaiNativeVersion
        RuntimeIdentifier = if ($script:PcaiNativeRid) { $script:PcaiNativeRid } else { Get-PcaiNativeRuntimeIdentifier }
        DllPath           = $dllPath
        CoreLibraryPath   = $script:PcaiNativeCoreLibraryPath
        WrapperPath       = $script:PcaiNativeWrapperPath
        ArtifactHash      = $script:PcaiNativeArtifactHash
        CoreLibraryName   = $coreFileName
        CoreAvailable     = $coreAvailable
        CpuCount          = if ($coreAvailable) { [PcaiNative.PcaiCore]::CpuCount } else { [uint32][Environment]::ProcessorCount }
        Modules           = if ($available) {
            [PSCustomObject]@{
                Core        = $coreAvailable
                Search      = $searchAvailable
                System      = $systemAvailable
                Performance = $performanceAvailable
                Fs          = $fsAvailable
            }
        } else { $null }
        Dlls              = $dlls
    }
}

function Invoke-PcaiNativeDuplicates {
    <#
    .SYNOPSIS
        Finds duplicate files using native parallel SHA-256 hashing
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory, Position = 0)]
        [ValidateScript({ Test-Path $_ -PathType Container })]
        [string]$Path,

        [Parameter()]
        [int64]$MinimumSize = 0,

        [Parameter()]
        [string]$IncludePattern,

        [Parameter()]
        [string]$ExcludePattern,

        [Parameter()]
        [switch]$StatsOnly
    )

    if (-not (Test-PcaiNativeAvailable)) {
        throw 'PCAI Native tools not available.'
    }

    $resolvedPath = Resolve-Path $Path | Select-Object -ExpandProperty Path

    if ($StatsOnly) {
        return [PcaiNative.PcaiSearch]::FindDuplicatesStats($resolvedPath, [uint64]$MinimumSize, $IncludePattern, $ExcludePattern)
    }

    $result = [PcaiNative.PcaiSearch]::FindDuplicates($resolvedPath, [uint64]$MinimumSize, $IncludePattern, $ExcludePattern)
    return $result
    return $null
}

function Invoke-PcaiNativeFileSearch {
    <#
    .SYNOPSIS
        Fast file search using native parallel directory walking
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory, Position = 0)]
        [string]$Pattern,

        [Parameter()]
        [string]$Path,

        [Parameter()]
        [int64]$MaxResults = 0,

        [Parameter()]
        [switch]$StatsOnly
    )

    if (-not (Test-PcaiNativeAvailable)) {
        throw 'PCAI Native tools not available.'
    }

    $resolvedPath = if ($Path) {
        Resolve-Path $Path | Select-Object -ExpandProperty Path
    } else {
        $null
    }

    if ($StatsOnly) {
        return [PcaiNative.PcaiSearch]::FindFilesStats($Pattern, $resolvedPath, [uint64]$MaxResults)
    }

    $result = [PcaiNative.PcaiSearch]::FindFiles($Pattern, $resolvedPath, [uint32]$MaxResults)
    return $result
    return $null
}

function Invoke-PcaiNativeDirectoryManifest {
    <#
    .SYNOPSIS
        Collects a shallow or deep directory manifest using native traversal
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory, Position = 0)]
        [ValidateScript({ Test-Path -LiteralPath $_ -PathType Container })]
        [string]$Path,

        [Parameter()]
        [uint32]$MaxDepth = 0,

        [Parameter()]
        [uint64]$MaxResults = 0,

        [Parameter()]
        [switch]$StatsOnly
    )

    if (-not (Test-PcaiNativeAvailable)) {
        throw 'PCAI Native tools not available.'
    }

    $resolvedPath = Resolve-Path -LiteralPath $Path | Select-Object -ExpandProperty Path

    if ($StatsOnly) {
        return [PcaiNative.PcaiSearch]::CollectDirectoryManifestStats($resolvedPath, $MaxDepth, $MaxResults)
    }

    return [PcaiNative.PcaiSearch]::CollectDirectoryManifest($resolvedPath, $MaxDepth, $MaxResults)
}

function Invoke-PcaiNativeContentSearch {
    <#
    .SYNOPSIS
        Fast content search using native parallel regex matching
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory, Position = 0)]
        [string]$Pattern,

        [Parameter()]
        [string]$Path,

        [Parameter()]
        [string]$FilePattern,

        [Parameter()]
        [int64]$MaxResults = 0,

        [Parameter()]
        [int]$ContextLines = 0,

        [Parameter()]
        [switch]$StatsOnly
    )

    if (-not (Test-PcaiNativeAvailable)) {
        throw 'PCAI Native tools not available.'
    }

    $resolvedPath = if ($Path) {
        if ([System.IO.Path]::IsPathFullyQualified($Path) -and
            $Path.IndexOfAny([char[]]@('*', '?')) -lt 0 -and
            ([System.IO.Directory]::Exists($Path) -or [System.IO.File]::Exists($Path))) {
            [System.IO.Path]::GetFullPath($Path)
        } else {
            (Resolve-Path -Path $Path)[0].Path
        }
    } else {
        $null
    }

    if ($StatsOnly) {
        return [PcaiNative.PcaiSearch]::SearchContentStats($Pattern, $resolvedPath, $FilePattern, [uint64]$MaxResults)
    }

    $result = [PcaiNative.PcaiSearch]::SearchContent($Pattern, $resolvedPath, $FilePattern, [uint32]$MaxResults, [uint32]$ContextLines)
    return $result
}

function Invoke-PcaiNativeSystemInfo {
    <#
    .SYNOPSIS
        Native system interrogation for hardware and OS telemetry
    #>
    [CmdletBinding()]
    param(
        [Parameter()]
        [switch]$MetricsOnly,

        [Parameter()]
        [switch]$HighFidelity
    )

    if (-not (Test-PcaiNativeAvailable)) { return $null }

    $result = if ($MetricsOnly) {
        [PcaiNative.PerformanceModule]::QueryHardwareMetrics()
    } else {
        [PcaiNative.SystemModule]::QuerySystemInfo()
    }
    return $result
    return $null
}

function Test-PcaiResourceSafety {
    <#
    .SYNOPSIS
        Checks if system resources are within safety limits (e.g. 80% load)
    #>
    [CmdletBinding()]
    [OutputType([bool])]
    param(
        [Parameter()]
        [float]$GpuLimit = 0.8
    )

    if (-not (Test-PcaiNativeAvailable)) { return $true }
    return [PcaiNative.PcaiCore]::CheckResourceSafety($GpuLimit)
}

function Invoke-PcaiNativeUnifiedHardwareReport {
    <#
    .SYNOPSIS
        Invokes unified hardware report generation through the native bridge.
    #>
    [CmdletBinding()]
    [OutputType([string])]
    param(
        [Parameter()]
        [ValidateSet("Basic", "Normal", "Full")]
        [string]$Verbosity = "Normal"
    )

    if (-not (Test-PcaiNativeAvailable)) {
        throw 'PCAI Native tools not available.'
    }

    $verbosityEnum = [PcaiNative.DiagnosticVerbosity]::$Verbosity
    return [PcaiNative.PcaiDiagnostics]::GetUnifiedHardwareReportJson($verbosityEnum)
}

function Invoke-PcaiNativeEstimateTokens {
    <#
    .SYNOPSIS
        Estimates tokens using the native core implementation.
    #>
    [CmdletBinding()]
    [OutputType([uint64])]
    param(
        [Parameter(Mandatory, Position = 0)]
        [AllowEmptyString()]
        [string]$Text
    )

    if (-not (Test-PcaiNativeAvailable)) {
        if ([string]::IsNullOrEmpty($Text)) {
            return [uint64]0
        }

        # Preserve the existing BMP heuristic and avoid a per-scalar loop when
        # there are no surrogate code units to decode.
        if (-not [regex]::IsMatch($Text, '[\uD800-\uDFFF]')) {
            $count = [uint64]0
            foreach ($match in [regex]::Matches($Text, '[\p{L}\p{N}]+|\s+|[^\p{L}\p{N}\s]')) {
                $byteLen = [System.Text.Encoding]::UTF8.GetByteCount($match.Value)
                if ($byteLen -gt 8) {
                    $count += [uint64][Math]::Ceiling($byteLen / 4.0)
                } else {
                    $count += [uint64]1
                }
            }
            return [uint64]($count + 1)
        }

        # Rust regex operates on Unicode scalars, not UTF-16 code units. Keep
        # L/N runs, whitespace runs and individual other scalars before sizing.
        $count = [uint64]1 # BOS for nonempty input
        $pieceBytes = 0
        $previousKind = -1
        foreach ($rune in $Text.EnumerateRunes()) {
            $kind = if ([System.Text.Rune]::IsLetter($rune) -or [System.Text.Rune]::IsNumber($rune)) {
                0
            } elseif ([System.Text.Rune]::IsWhiteSpace($rune)) { 1 } else { 2 }
            if ($pieceBytes -gt 0 -and ($kind -ne $previousKind -or $kind -eq 2)) {
                $count += if ($pieceBytes -gt 8) { [uint64][Math]::Ceiling($pieceBytes / 4.0) } else { [uint64]1 }
                $pieceBytes = 0
            }
            $pieceBytes += $rune.Utf8SequenceLength
            $previousKind = $kind
        }
        if ($pieceBytes -gt 0) {
            $count += if ($pieceBytes -gt 8) { [uint64][Math]::Ceiling($pieceBytes / 4.0) } else { [uint64]1 }
        }
        return $count
    }

    return [PcaiNative.PcaiCore]::EstimateTokens($Text)
}

function Get-PcaiTokenEstimate {
    <#
    .SYNOPSIS
        Estimates the number of tokens in a string for Gemma-like models natively
    #>
    [CmdletBinding()]
    [OutputType([uint64])]
    param(
        [Parameter(Mandatory, Position = 0)]
        [AllowEmptyString()]
        [string]$Text
    )

    return Invoke-PcaiNativeEstimateTokens -Text $Text
}

function Invoke-PcaiNativeProcessLassoSnapshot {
    <#
    .SYNOPSIS
        Gets a native snapshot of Process Lasso config and recent log activity.
    #>
    [CmdletBinding()]
    [OutputType([string])]
    param(
        [Parameter()]
        [string]$ConfigPath = 'C:\ProgramData\ProcessLasso\config\prolasso.ini',

        [Parameter()]
        [string]$LogPath = 'C:\ProgramData\ProcessLasso\logs\processlasso.log',

        [Parameter()]
        [int]$LookbackMinutes = 60
    )

    if (-not (Test-PcaiNativeAvailable)) {
        throw 'PCAI Native tools not available.'
    }

    if (-not ([System.Management.Automation.PSTypeName]'PcaiNative.ProcessLassoModule').Type) {
        throw 'PcaiNative.ProcessLassoModule is not loaded.'
    }

    return [PcaiNative.ProcessLassoModule]::GetSnapshotJson($ConfigPath, $LogPath, [uint32]$LookbackMinutes)
}
