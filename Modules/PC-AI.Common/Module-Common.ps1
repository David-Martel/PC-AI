function Write-Success {
    param([string]$Message)
    Write-Host $Message -ForegroundColor Green
}

# Console helpers below must never reuse the name of a built-in cmdlet.
# A function named Write-Warning or Write-Error outranks the cmdlet in command
# resolution, so any scope importing this module would lose the warning and
# error streams, -ErrorAction/-WarningAction and try/catch signalling. Use the
# built-in cmdlets for diagnostics and Write-Info/Write-Success for plain
# console text. Tests/Unit/PcaiCommonCmdletShadowing.Tests.ps1 enforces this.

function Write-Info {
    param([string]$Message)
    Write-Host $Message -ForegroundColor Cyan
}

function Write-Header {
    param([string]$Message)
    Write-Host ""
    Write-Host "=== $Message ===" -ForegroundColor Magenta
    Write-Host ""
}

function Write-SubHeader {
    param([string]$Message)
    Write-Host "--- $Message ---" -ForegroundColor DarkCyan
}

function Write-Bullet {
    param([string]$Message, [string]$Color = 'White')
    Write-Host "  * $Message" -ForegroundColor $Color
}

# Singleton initialization state
$script:PcaiNativeInitialized = $false
$script:PcaiAccelerationManifestPath = $null
$script:PcaiDirectCoreInteropTypeName = 'PcaiDirectCoreInterop'
$script:PcaiDirectCoreInteropLoaded = $false
$script:PcaiDirectCoreInteropDllPath = $null

function Resolve-PcaiAccelerationManifestPath {
    if ($script:PcaiAccelerationManifestPath -and (Test-Path -LiteralPath $script:PcaiAccelerationManifestPath)) {
        return $script:PcaiAccelerationManifestPath
    }

    $moduleRoot = Split-Path -Parent $PSScriptRoot
    $candidates = [System.Collections.Generic.List[string]]::new()
    $candidates.Add([System.IO.Path]::Combine($moduleRoot, 'PC-AI.Acceleration', 'PC-AI.Acceleration.psd1'))
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $candidates.Add([System.IO.Path]::Combine($env:LOCALAPPDATA, 'PowerShell', 'Modules', 'PC-AI.Acceleration', 'PC-AI.Acceleration.psd1'))
    }
    elseif (-not [string]::IsNullOrWhiteSpace($HOME)) {
        $candidates.Add([System.IO.Path]::Combine($HOME, '.local', 'share', 'powershell', 'Modules', 'PC-AI.Acceleration', 'PC-AI.Acceleration.psd1'))
    }

    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) {
            $script:PcaiAccelerationManifestPath = $candidate
            return $candidate
        }
    }

    $availableModule = Get-Module -ListAvailable -Name 'PC-AI.Acceleration' | Sort-Object Version -Descending | Select-Object -First 1
    if ($availableModule -and $availableModule.Path) {
        $script:PcaiAccelerationManifestPath = $availableModule.Path
        return $availableModule.Path
    }

    return $null
}

function Find-PcaiProbeExistingPath {
    param(
        [Parameter(Mandatory)]
        [string[]]$Candidates,
        [switch]$Directory
    )

    foreach ($candidate in $Candidates) {
        if ([string]::IsNullOrWhiteSpace($candidate)) {
            continue
        }

        $pathType = if ($Directory) { 'Container' } else { 'Any' }
        if (-not (Test-Path -LiteralPath $candidate -PathType $pathType)) {
            continue
        }

        try {
            return (Resolve-Path -LiteralPath $candidate -ErrorAction Stop).Path
        }
        catch {
            return $candidate
        }
    }

    return $null
}

function Get-PcaiNonEmptyCandidates {
    [CmdletBinding()]
    [OutputType([string[]])]
    param(
        [AllowNull()]
        [AllowEmptyCollection()]
        [string[]]$Candidates
    )

    return @(
        foreach ($candidate in @($Candidates)) {
            if (-not [string]::IsNullOrWhiteSpace($candidate)) {
                $candidate
            }
        }
    )
}

function Find-PcaiModuleCheckoutRoot {
    param([AllowNull()][string]$StartPath)

    if ([string]::IsNullOrWhiteSpace($StartPath)) {
        return $null
    }

    $cursor = try {
        [System.IO.Path]::GetFullPath($StartPath)
    } catch {
        return $null
    }

    if ([System.IO.File]::Exists($cursor)) {
        $cursor = [System.IO.Path]::GetDirectoryName($cursor)
    }

    while (-not [string]::IsNullOrWhiteSpace($cursor)) {
        if ([System.IO.File]::Exists([System.IO.Path]::Combine($cursor, 'PC-AI.ps1')) -or
            ([System.IO.File]::Exists([System.IO.Path]::Combine($cursor, 'PC-AI.psd1')) -and [System.IO.Directory]::Exists([System.IO.Path]::Combine($cursor, 'Config'))) -or
            [System.IO.File]::Exists([System.IO.Path]::Combine($cursor, 'AGENTS.md')) -or
            [System.IO.Directory]::Exists([System.IO.Path]::Combine($cursor, '.git'))) {
            return $cursor
        }

        $parent = [System.IO.Directory]::GetParent($cursor)
        if ($null -eq $parent -or [string]::Equals($parent.FullName, $cursor, [System.StringComparison]::OrdinalIgnoreCase)) {
            break
        }
        $cursor = $parent.FullName
    }

    return $null
}

function Get-PcaiNativeProbeLocation {
    $manifestPath = Resolve-PcaiAccelerationManifestPath
    $moduleRoot = if ($manifestPath) { Split-Path -Parent $manifestPath } else { $null }
    $repoRoot = $null

    if ($moduleRoot) {
        # Native files belong to the selected manifest's checkout. Runtime
        # configuration overrides can deliberately select a different machine root.
        $candidateRepoRoot = Find-PcaiModuleCheckoutRoot -StartPath $moduleRoot
        # The ancestry helper also recognizes unrelated AGENTS/.git roots.
        # Require a PC_AI checkout before using its bin directory.
        if ($candidateRepoRoot -and [System.IO.File]::Exists([System.IO.Path]::Combine($candidateRepoRoot, 'PC-AI.ps1'))) {
            $repoRoot = $candidateRepoRoot
        }
    }

    if (-not $repoRoot) {
        $repoRootCandidates = Get-PcaiNonEmptyCandidates -Candidates @(
            $env:PCAI_ROOT,
            $(if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) { [System.IO.Path]::Combine($env:USERPROFILE, 'PC_AI') }),
            $(if (-not [string]::IsNullOrWhiteSpace($HOME)) { [System.IO.Path]::Combine($HOME, 'PC_AI') })
        )
        if ($repoRootCandidates.Count -gt 0) {
            $repoRoot = Find-PcaiProbeExistingPath -Candidates $repoRootCandidates -Directory
        }
    }

    $dllRoots = @(
        $(if ($repoRoot) { [System.IO.Path]::Combine($repoRoot, 'bin') }),
        $(if ($repoRoot) { [System.IO.Path]::Combine($repoRoot, 'Native', 'PcaiNative', 'bin', 'Release', 'net8.0', 'win-x64') }),
        $(if ($repoRoot) { [System.IO.Path]::Combine($repoRoot, '.pcai', 'build', 'artifacts', 'pcai-native') }),
        $(if ($repoRoot) { [System.IO.Path]::Combine($repoRoot, 'Native', 'pcai_core', 'target', 'release') }),
        $(if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) { [System.IO.Path]::Combine($env:USERPROFILE, 'PC_AI', 'bin') })
    ) | Where-Object { $_ } | Select-Object -Unique

    $nativeRoot = $null
    foreach ($candidateRoot in $dllRoots) {
        if (-not $candidateRoot -or -not (Test-Path -LiteralPath $candidateRoot -PathType Container)) {
            continue
        }

        if ((Test-Path -LiteralPath (Join-Path $candidateRoot 'PcaiNative.dll')) -and
            (Test-Path -LiteralPath (Join-Path $candidateRoot 'pcai_core_lib.dll'))) {
            $nativeRoot = Find-PcaiProbeExistingPath -Candidates @($candidateRoot) -Directory
            break
        }
    }

    [PSCustomObject]@{
        ManifestPath = $manifestPath
        RepoRoot     = $repoRoot
        NativeRoot   = $nativeRoot
    }
}

function Get-PcaiAccelerationProbe {
    [CmdletBinding()]
    [OutputType([PSCustomObject])]
    param(
        [switch]$IncludeToolPaths
    )

    $location = Get-PcaiNativeProbeLocation
    $nativeRoot = $location.NativeRoot
    $userHome = if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) { $env:USERPROFILE } elseif (-not [string]::IsNullOrWhiteSpace($HOME)) { $HOME } else { $null }
    $toolSearchRoots = @(
        $(if ($userHome) { [System.IO.Path]::Combine($userHome, '.cargo', 'bin') }),
        $(if ($userHome) { [System.IO.Path]::Combine($userHome, 'bin') }),
        $(if ($userHome) { [System.IO.Path]::Combine($userHome, '.local', 'bin') }),
        $(if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) { [System.IO.Path]::Combine($env:LOCALAPPDATA, 'Microsoft', 'WinGet', 'Links') }),
        $(if ($PSVersionTable.Platform -ne 'Unix') { 'C:\Program Files\ripgrep' }),
        $(if ($PSVersionTable.Platform -ne 'Unix') { 'C:\Program Files\fd' })
    ) | Where-Object { $_ } | Select-Object -Unique

    $tools = foreach ($toolName in @('rg', 'fd', 'hyperfine')) {
        $toolPath = $null
        foreach ($searchRoot in $toolSearchRoots) {
            if (-not $searchRoot) {
                continue
            }

            $candidateToolPath = Join-Path $searchRoot "$toolName.exe"
            if (Test-Path -LiteralPath $candidateToolPath) {
                $toolPath = Find-PcaiProbeExistingPath -Candidates @($candidateToolPath)
                break
            }
        }

        if (-not $toolPath) {
            try {
                $whereResult = & where.exe $toolName 2>$null | Select-Object -First 1
                if ($whereResult -and (Test-Path -LiteralPath $whereResult)) {
                    $toolPath = Find-PcaiProbeExistingPath -Candidates @($whereResult)
                }
            }
            catch {
            }
        }

        [PSCustomObject]@{
            Name      = $toolName
            Available = [bool]$toolPath
            Path      = if ($IncludeToolPaths) { $toolPath } else { $null }
        }
    }

    [PSCustomObject]@{
        Timestamp          = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss')
        RepoRoot           = $location.RepoRoot
        PowerShell7OrNewer = [bool]($PSVersionTable.PSVersion.Major -ge 7)
        AccelerationModule = [PSCustomObject]@{
            ManifestPath = $location.ManifestPath
            Available    = [bool]$location.ManifestPath
        }
        Native             = [PSCustomObject]@{
            Root          = $nativeRoot
            PcaiNativeDll = [bool]($nativeRoot -and (Test-Path -LiteralPath (Join-Path $nativeRoot 'PcaiNative.dll')))
            CoreLibDll    = [bool]($nativeRoot -and (Test-Path -LiteralPath (Join-Path $nativeRoot 'pcai_core_lib.dll')))
            InferenceDll  = [bool]($nativeRoot -and (Test-Path -LiteralPath (Join-Path $nativeRoot 'pcai_inference.dll')))
        }
        Tools              = @($tools)
    }
}

function Initialize-PcaiDirectCoreInterop {
    [CmdletBinding()]
    [OutputType([type])]
    param(
        [Parameter(Mandatory)]
        [string]$DllPath
    )

    if ($script:PcaiDirectCoreInteropLoaded -and
        $script:PcaiDirectCoreInteropDllPath -eq $DllPath -and
        ($script:PcaiDirectCoreInteropTypeName -as [type])) {
        return ($script:PcaiDirectCoreInteropTypeName -as [type])
    }

    $dllDir = Split-Path -Parent $DllPath
    $currentPath = [System.Environment]::GetEnvironmentVariable('PATH', 'Process')
    if ($currentPath -notlike "*$dllDir*") {
        [System.Environment]::SetEnvironmentVariable('PATH', "$dllDir;$currentPath", 'Process')
    }

    $escapedDllPath = $DllPath.Replace('\', '\\')
    $typeDefinition = @"
using System;
using System.Runtime.InteropServices;

public static class $($script:PcaiDirectCoreInteropTypeName) {
    [DllImport(@"$escapedDllPath", CallingConvention = CallingConvention.Cdecl)]
    public static extern uint pcai_core_test();

    [DllImport(@"$escapedDllPath", CallingConvention = CallingConvention.Cdecl)]
    public static extern uint pcai_cpu_count();

    [DllImport(@"$escapedDllPath", CallingConvention = CallingConvention.Cdecl)]
    public static extern UIntPtr pcai_estimate_tokens([MarshalAs(UnmanagedType.LPUTF8Str)] string text);
}
"@

    if (-not ($script:PcaiDirectCoreInteropTypeName -as [type])) {
        Add-Type -TypeDefinition $typeDefinition -Language CSharp -ErrorAction Stop | Out-Null
    }

    $script:PcaiDirectCoreInteropLoaded = $true
    $script:PcaiDirectCoreInteropDllPath = $DllPath
    return ($script:PcaiDirectCoreInteropTypeName -as [type])
}

function Get-PcaiDirectCoreProbe {
    [CmdletBinding()]
    [OutputType([PSCustomObject])]
    param(
        [string]$SampleText = 'The quick brown fox jumps over the lazy dog.'
    )

    $nativeRoot = (Get-PcaiNativeProbeLocation).NativeRoot
    $coreDllPath = if ($nativeRoot) { Join-Path $nativeRoot 'pcai_core_lib.dll' } else { $null }

    if (-not $coreDllPath -or -not (Test-Path -LiteralPath $coreDllPath)) {
        return [PSCustomObject]@{
            Timestamp     = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss')
            Available     = $false
            DllPath       = $coreDllPath
            CoreAvailable = $false
            CpuCount      = $null
            TokenEstimate = $null
            Error         = 'pcai_core_lib.dll not found'
            DirectToRust  = $false
        }
    }

    try {
        $interopType = Initialize-PcaiDirectCoreInterop -DllPath $coreDllPath
        $magic = $interopType::pcai_core_test()
        $cpuCount = $interopType::pcai_cpu_count()
        $tokenEstimate = [uint64]($interopType::pcai_estimate_tokens($SampleText).ToUInt64())

        [PSCustomObject]@{
            Timestamp     = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss')
            Available     = $true
            DllPath       = $coreDllPath
            CoreAvailable = ($magic -eq 0x50434149)
            CpuCount      = $cpuCount
            TokenEstimate = $tokenEstimate
            Error         = $null
            DirectToRust  = $true
        }
    }
    catch {
        [PSCustomObject]@{
            Timestamp     = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss')
            Available     = $false
            DllPath       = $coreDllPath
            CoreAvailable = $false
            CpuCount      = $null
            TokenEstimate = $null
            Error         = $_.Exception.Message
            DirectToRust  = $true
        }
    }
}

function Get-PcaiDirectTokenEstimate {
    [CmdletBinding()]
    [OutputType([uint64])]
    param(
        [Parameter(Mandatory, Position = 0)]
        [AllowEmptyString()]
        [string]$Text
    )

    $nativeRoot = (Get-PcaiNativeProbeLocation).NativeRoot
    $coreDllPath = if ($nativeRoot) { Join-Path $nativeRoot 'pcai_core_lib.dll' } else { $null }

    if (-not $coreDllPath -or -not (Test-Path -LiteralPath $coreDllPath)) {
        throw 'pcai_core_lib.dll not found for direct token estimate.'
    }

    $interopType = Initialize-PcaiDirectCoreInterop -DllPath $coreDllPath
    return [uint64]($interopType::pcai_estimate_tokens($Text).ToUInt64())
}

function Initialize-PcaiNative {
    [CmdletBinding()]
    param([switch]$Force)

    if ($script:PcaiNativeInitialized -and -not $Force) {
        return $true
    }

    $accelModule = Get-Module PC-AI.Acceleration
    if (-not $accelModule) {
        $accelManifest = Resolve-PcaiAccelerationManifestPath
        if ($accelManifest) {
            $accelModule = Import-Module -Name $accelManifest -PassThru -ErrorAction SilentlyContinue
        }
    }

    if ($accelModule) {
        $result = & $accelModule { Initialize-PcaiNative -Force:$Force }
        $script:PcaiNativeInitialized = $result
        return $result
    }

    Write-Error "PC-AI.Acceleration module not found. Native initialization failed."
    return $false
}

Export-ModuleMember -Function Write-Success, Write-Warning, Write-Error, Write-Info, Write-Header, Write-SubHeader, Write-Bullet, Initialize-PcaiNative, Get-PcaiAccelerationProbe, Get-PcaiDirectCoreProbe, Get-PcaiDirectTokenEstimate
