#Requires -Version 7.0
<#
.SYNOPSIS
Benchmarks USB4 / Thunderbolt networking discovery via direct pwsh StandardCimv2
and native pcai-tb side-by-side, with optional USB4 RDMA/NetworkDirect preflight.

.DESCRIPTION
Replaces the legacy per-iteration powershell.exe 5.1 subprocess pattern with direct
in-process pwsh CIM queries against root/StandardCimv2 (MSFT_NetAdapter,
MSFT_NetIPAddress, MSFT_NetNeighbor). When a pcai-tb binary is available and
-SkipNative is not supplied, runs `pcai-tb status --compact` and
`pcai-tb benchmark --iterations <N> --skip-legacy --compact` to produce comparable
latency statistics and speedup ratios.

Emits schema `pcai.thunderbolt-network-assessment/v1` JSON while preserving
backward-compatible top-level keys (`timestampUtc`, `interfaceAlias`, `iterations`,
`measurements`).

.EXAMPLE
pwsh -NoProfile -File Tests/Benchmarks/Measure-PcaiThunderboltNetworking.ps1 -Iterations 3 -IncludeRdmaPreflight
#>
[CmdletBinding()]
param(
    [Parameter()]
    [ValidateRange(1, 100)]
    [int]$Iterations = 3,

    [Parameter()]
    [string]$InterfaceAlias,

    [Parameter()]
    [switch]$SkipNative,

    [Parameter()]
    [switch]$SkipLegacy,

    [Parameter()]
    [switch]$IncludeRdmaPreflight,

    [Parameter()]
    [string]$PcaiTbPath,

    [Parameter()]
    [string]$OutputPath,

    [Parameter()]
    [switch]$AllowEmpty
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Get-PcaiLatencyStats {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [AllowEmptyCollection()]
        [double[]]$SamplesMs
    )

    if (@($SamplesMs).Count -eq 0) {
        return $null
    }

    $sorted = @($SamplesMs | Sort-Object)
    $count = $sorted.Count
    $sum = ($sorted | Measure-Object -Sum).Sum
    $mid = [int][Math]::Floor($count / 2)
    $median = if ($count % 2 -eq 1) {
        [double]$sorted[$mid]
    } else {
        ([double]$sorted[$mid - 1] + [double]$sorted[$mid]) / 2.0
    }
    $p95Idx = [Math]::Min($count - 1, [int][Math]::Ceiling($count * 0.95) - 1)

    return [pscustomobject]@{
        count    = $count
        minMs    = [Math]::Round([double]$sorted[0], 2)
        medianMs = [Math]::Round($median, 2)
        meanMs   = [Math]::Round($sum / $count, 2)
        p95Ms    = [Math]::Round([double]$sorted[$p95Idx], 2)
        maxMs    = [Math]::Round([double]$sorted[$count - 1], 2)
    }
}

function Measure-PcaiStep {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [scriptblock]$Action
    )

    $stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
    $value = & $Action
    $stopwatch.Stop()

    return [pscustomobject]@{
        DurationMs = [Math]::Round($stopwatch.Elapsed.TotalMilliseconds, 2)
        Value      = $value
    }
}

function Resolve-PcaiTbBinary {
    [CmdletBinding()]
    param(
        [Parameter()]
        [string]$ExplicitPath,

        [Parameter()]
        [string]$RepoRoot
    )

    if (-not [string]::IsNullOrWhiteSpace($ExplicitPath)) {
        if (Test-Path -LiteralPath $ExplicitPath -PathType Leaf) {
            return (Resolve-Path -LiteralPath $ExplicitPath).Path
        }
        throw "Specified -PcaiTbPath does not exist: $ExplicitPath"
    }

    $exeName = if ($IsWindows) { 'pcai-tb.exe' } else { 'pcai-tb' }
    $candidates = New-Object System.Collections.Generic.List[string]

    $onPath = Get-Command -Name $exeName -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($onPath -and $onPath.Source) {
        $candidates.Add($onPath.Source)
    }

    if ($env:CARGO_TARGET_DIR) {
        $candidates.Add((Join-Path $env:CARGO_TARGET_DIR "release/$exeName"))
    }
    if (-not [string]::IsNullOrWhiteSpace($RepoRoot)) {
        $candidates.Add((Join-Path $RepoRoot "bin/$exeName"))
        $candidates.Add((Join-Path $RepoRoot "Native/pcai_core/target/release/$exeName"))
    }
    if ($HOME) {
        $candidates.Add((Join-Path $HOME ".cargo/bin/$exeName"))
        $candidates.Add((Join-Path $HOME "bin/$exeName"))
        $candidates.Add((Join-Path $HOME ".local/bin/$exeName"))
    }

    foreach ($candidate in $candidates) {
        if (-not [string]::IsNullOrWhiteSpace($candidate) -and (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            return $candidate
        }
    }

    return $null
}

function Format-PcaiWqlStringLiteral {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [AllowEmptyString()]
        [string]$Value
    )

    return $Value.Replace('\', '\\').Replace("'", "\'")
}

function Get-PcaiThunderboltAdapterName {
    [CmdletBinding()]
    param()

    if (-not $IsWindows) {
        return $null
    }

    $adapter = Get-CimInstance -Namespace 'root/StandardCimv2' -ClassName 'MSFT_NetAdapter' -ErrorAction SilentlyContinue |
        Where-Object {
            $_.InterfaceOperationalStatus -eq 1 -and (
                $_.InterfaceDescription -match 'USB4' -or
                $_.InterfaceDescription -match 'Thunderbolt' -or
                $_.InterfaceDescription -match 'P2P'
            )
        } |
        Sort-Object -Property InterfaceIndex |
        Select-Object -First 1

    if ($adapter) {
        return [string]$adapter.Name
    }
    return $null
}

function Get-PcaiThunderboltCimMeasurement {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [string]$Alias,

        [Parameter(Mandatory)]
        [int]$Iteration
    )

    $escapedAlias = Format-PcaiWqlStringLiteral -Value $Alias
    $adapterStep = Measure-PcaiStep {
        $raw = Get-CimInstance -Namespace 'root/StandardCimv2' -ClassName 'MSFT_NetAdapter' `
            -Filter "Name = '$escapedAlias'" -ErrorAction Stop |
            Select-Object -First 1
        if (-not $raw) {
            throw "Adapter '$Alias' not found in root/StandardCimv2."
        }
        [pscustomobject]@{
            Name                 = [string]$raw.Name
            InterfaceDescription = [string]$raw.InterfaceDescription
            Status               = if ($raw.InterfaceOperationalStatus -eq 1) { 'Up' } else { [string]$raw.InterfaceOperationalStatus }
            MacAddress           = [string]$raw.PermanentAddress
            LinkSpeedBps         = [uint64]$raw.TransmitLinkSpeed
            ifIndex              = [int]$raw.InterfaceIndex
        }
    }

    $ifIndex = [int]$adapterStep.Value.ifIndex

    $ipStep = Measure-PcaiStep {
        @(Get-CimInstance -Namespace 'root/StandardCimv2' -ClassName 'MSFT_NetIPAddress' `
            -Filter "InterfaceIndex = $ifIndex" -ErrorAction SilentlyContinue |
            Select-Object IPAddress, AddressFamily, PrefixLength)
    }

    $neighborStep = Measure-PcaiStep {
        @(Get-CimInstance -Namespace 'root/StandardCimv2' -ClassName 'MSFT_NetNeighbor' `
            -Filter "InterfaceIndex = $ifIndex" -ErrorAction SilentlyContinue |
            Where-Object {
                $_.IPAddress -and
                $_.State -notin @(0, '0', 'Unreachable', 'Invalid') -and
                $_.IPAddress -notin @('255.255.255.255', '169.254.255.255') -and
                $_.IPAddress -notmatch '^(22[4-9]|23\d)\.' -and
                $_.IPAddress -notlike 'ff*' -and
                $_.LinkLayerAddress -and
                $_.LinkLayerAddress -notin @(
                    '00-00-00-00-00-00', '00:00:00:00:00:00',
                    'FF-FF-FF-FF-FF-FF', 'ff-ff-ff-ff-ff-ff', 'ff:ff:ff:ff:ff:ff'
                )
            } |
            Select-Object IPAddress, LinkLayerAddress, State)
    }

    $arpStep = Measure-PcaiStep {
        if (Get-Command -Name 'arp' -CommandType Application -ErrorAction SilentlyContinue) {
            @(& arp -a 2>$null)
        } else {
            @()
        }
    }

    $totalDuration = [Math]::Round(($adapterStep.DurationMs + $ipStep.DurationMs + $neighborStep.DurationMs + $arpStep.DurationMs), 2)

    return [pscustomobject]@{
        iteration     = $Iteration
        durationMs    = $totalDuration
        phases        = [pscustomobject]@{
            adapterMs  = $adapterStep.DurationMs
            ipConfigMs = $ipStep.DurationMs
            neighborMs = $neighborStep.DurationMs
            arpMs      = $arpStep.DurationMs
        }
        localLink     = $adapterStep.Value
        addressCount  = @($ipStep.Value).Count
        neighborCount = @($neighborStep.Value).Count
    }
}

function New-PcaiThunderboltAssessmentReport {
    [CmdletBinding()]
    param(
        [Parameter()]
        [string]$Alias,

        [Parameter(Mandatory)]
        [int]$Iterations,

        [Parameter(Mandatory)]
        [string]$CimStatus,

        [Parameter()]
        [AllowEmptyCollection()]
        [object[]]$Measurements = @(),

        [Parameter(Mandatory)]
        [string]$NativeStatus,

        [Parameter()]
        [string]$NativeBinaryPath,

        [Parameter()]
        [double]$NativeStatusWallMs = -1,

        [Parameter()]
        $NativeBenchmark = $null,

        [Parameter()]
        $RdmaPreflight = $null
    )

    $cimDurations = @($Measurements | ForEach-Object { [double]$_.durationMs })
    $cimStats = Get-PcaiLatencyStats -SamplesMs $cimDurations

    $nativePipeline1 = $null
    $nativePipeline2 = $null
    if ($NativeBenchmark -and $NativeBenchmark.PSObject.Properties['Pipelines']) {
        $p1 = $NativeBenchmark.Pipelines | Where-Object { $_.PipelineName -eq 'Pipeline1_NativeKernelFfi' } | Select-Object -First 1
        $p2 = $NativeBenchmark.Pipelines | Where-Object { $_.PipelineName -eq 'Pipeline2_AsyncMultiplexedHandshake' } | Select-Object -First 1
        if ($p1) {
            $nativePipeline1 = [pscustomobject]@{
                iterations      = [int]$p1.Iterations
                minMs           = [Math]::Round([double]$p1.MinLatencyUs / 1000.0, 2)
                medianMs        = [Math]::Round([double]$p1.MedianLatencyUs / 1000.0, 2)
                meanMs          = [Math]::Round([double]$p1.MeanLatencyUs / 1000.0, 2)
                p95Ms           = [Math]::Round([double]$p1.P95LatencyUs / 1000.0, 2)
                maxMs           = [Math]::Round([double]$p1.MaxLatencyUs / 1000.0, 2)
                itemsDiscovered = [int]$p1.ItemsDiscovered
            }
        }
        if ($p2) {
            $nativePipeline2 = [pscustomobject]@{
                iterations      = [int]$p2.Iterations
                minMs           = [Math]::Round([double]$p2.MinLatencyUs / 1000.0, 2)
                medianMs        = [Math]::Round([double]$p2.MedianLatencyUs / 1000.0, 2)
                meanMs          = [Math]::Round([double]$p2.MeanLatencyUs / 1000.0, 2)
                p95Ms           = [Math]::Round([double]$p2.P95LatencyUs / 1000.0, 2)
                maxMs           = [Math]::Round([double]$p2.MaxLatencyUs / 1000.0, 2)
                itemsDiscovered = [int]$p2.ItemsDiscovered
            }
        }
    }

    # Pipeline1_NativeKernelFfi and the CIM per-adapter probe do not measure identical work,
    # so leave cross-workload speedup null until parity is explicitly verified (docs/benchmark-admission.md).
    $nativeSummary = [pscustomobject]@{
        status                        = $NativeStatus
        binaryPath                    = $NativeBinaryPath
        statusWallMs                  = if ($NativeStatusWallMs -ge 0) { [Math]::Round($NativeStatusWallMs, 2) } else { $null }
        pipeline1KernelFfi            = $nativePipeline1
        pipeline2AsyncHandshake       = $nativePipeline2
        workloadParityVerified        = $false
        kernelFfiSpeedupVsCimMedianX  = $null
    }

    $cimSummary = [pscustomobject]@{
        status = $CimStatus
        stats  = $cimStats
    }

    return [pscustomobject]@{
        schemaVersion  = 'pcai.thunderbolt-network-assessment/v1'
        timestampUtc   = [DateTime]::UtcNow.ToString('o')
        interfaceAlias = $Alias
        iterations     = $Iterations
        measurements   = @($Measurements)
        cimSummary     = $cimSummary
        nativeSummary  = $nativeSummary
        rdmaPreflight  = $RdmaPreflight
    }
}

function Invoke-PcaiThunderboltAssessment {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [int]$Iterations,

        [Parameter()]
        [string]$InterfaceAlias,

        [Parameter()]
        [switch]$SkipNative,

        [Parameter()]
        [switch]$SkipLegacy,

        [Parameter()]
        [switch]$IncludeRdmaPreflight,

        [Parameter()]
        [string]$PcaiTbPath,

        [Parameter()]
        [string]$OutputPath,

        [Parameter()]
        [switch]$AllowEmpty,

        [Parameter(Mandatory)]
        [string]$RepoRoot
    )

    $cimStatus = 'NotRequested'
    $measurements = @()
    $resolvedAlias = $InterfaceAlias

    if (-not $SkipLegacy) {
        if (-not $IsWindows) {
            $cimStatus = 'UnsupportedPlatform'
        } else {
            if ([string]::IsNullOrWhiteSpace($resolvedAlias)) {
                $resolvedAlias = Get-PcaiThunderboltAdapterName
            }
            if ([string]::IsNullOrWhiteSpace($resolvedAlias)) {
                $cimStatus = 'NoUsb4AdapterFound'
            } else {
                $measurements = @(
                    for ($i = 1; $i -le $Iterations; $i++) {
                        Get-PcaiThunderboltCimMeasurement -Alias $resolvedAlias -Iteration $i
                    }
                )
                $cimStatus = 'Ok'
            }
        }
    }

    $nativeStatus = 'Skipped'
    $nativeBin = $null
    $nativeStatusWallMs = -1.0
    $nativeBenchObj = $null
    if (-not $SkipNative) {
        $nativeBin = Resolve-PcaiTbBinary -ExplicitPath $PcaiTbPath -RepoRoot $RepoRoot
        if (-not $nativeBin) {
            $nativeStatus = 'BinaryNotFound'
        } else {
            try {
                $statusStep = Measure-PcaiStep {
                    $raw = & $nativeBin status --compact 2>$null
                    if ($LASTEXITCODE -ne 0) {
                        throw "pcai-tb status exited with code $LASTEXITCODE"
                    }
                    $raw
                }
                $nativeStatusWallMs = $statusStep.DurationMs

                $benchRaw = & $nativeBin benchmark --iterations $Iterations --skip-legacy --compact 2>$null
                if ($LASTEXITCODE -ne 0) {
                    throw "pcai-tb benchmark exited with code $LASTEXITCODE"
                }
                $benchText = ($benchRaw -join [Environment]::NewLine).Trim()
                if ([string]::IsNullOrWhiteSpace($benchText)) {
                    throw 'pcai-tb benchmark produced empty stdout.'
                }
                $parsedBench = $benchText | ConvertFrom-Json -Depth 12
                if (-not $parsedBench -or -not $parsedBench.PSObject.Properties['Pipelines']) {
                    throw 'pcai-tb benchmark output is missing required Pipelines property.'
                }
                $nativeBenchObj = $parsedBench
                $nativeStatus = 'Ok'
            } catch {
                $nativeStatus = "Error: $($_.Exception.Message)"
            }
        }
    }

    $rdmaPreflight = $null
    if ($IncludeRdmaPreflight) {
        $rdmaScript = Join-Path $RepoRoot 'Tools/SystemScripts/Networking/Get-PcaiUsb4RdmaReadiness.ps1'
        if (-not $IsWindows) {
            $rdmaPreflight = [pscustomobject]@{ state = 'UnsupportedPlatform' }
        } elseif (-not (Test-Path -LiteralPath $rdmaScript -PathType Leaf)) {
            $rdmaPreflight = [pscustomobject]@{ state = 'ScriptNotFound'; scriptPath = $rdmaScript }
        } else {
            try {
                $rdmaObj = & $rdmaScript
                if ($null -ne $rdmaObj) {
                    $rdmaPreflight = $rdmaObj
                } else {
                    $rdmaPreflight = [pscustomobject]@{ state = 'EmptyOutput' }
                }
            } catch {
                $rdmaPreflight = [pscustomobject]@{ state = 'Error'; detail = $_.Exception.Message }
            }
        }
    }

    $report = New-PcaiThunderboltAssessmentReport `
        -Alias $resolvedAlias `
        -Iterations $Iterations `
        -CimStatus $cimStatus `
        -Measurements $measurements `
        -NativeStatus $nativeStatus `
        -NativeBinaryPath $nativeBin `
        -NativeStatusWallMs $nativeStatusWallMs `
        -NativeBenchmark $nativeBenchObj `
        -RdmaPreflight $rdmaPreflight

    if (-not $AllowEmpty) {
        if (-not $SkipLegacy -and ($cimStatus -ne 'Ok' -or @($measurements).Count -eq 0)) {
            throw "Thunderbolt CIM benchmark did not produce valid measurements (status=$cimStatus, count=$(@($measurements).Count)). Pass -AllowEmpty to permit empty reports."
        }
        if (-not $SkipNative -and $nativeStatus -ne 'Ok') {
            throw "Thunderbolt native pcai-tb benchmark failed (status=$nativeStatus). Pass -AllowEmpty to permit empty reports."
        }
    }

    $json = $report | ConvertTo-Json -Depth 12
    if (-not [string]::IsNullOrWhiteSpace($OutputPath)) {
        $resolvedOutputPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputPath)
        $parentDir = Split-Path -Parent $resolvedOutputPath
        if (-not [string]::IsNullOrWhiteSpace($parentDir) -and -not (Test-Path -LiteralPath $parentDir)) {
            New-Item -ItemType Directory -Path $parentDir -Force | Out-Null
        }
        [System.IO.File]::WriteAllText($resolvedOutputPath, $json + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
    }

    return $json
}

if ($MyInvocation.InvocationName -ne '.') {
    $repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    Invoke-PcaiThunderboltAssessment `
        -Iterations $Iterations `
        -InterfaceAlias $InterfaceAlias `
        -SkipNative:$SkipNative `
        -SkipLegacy:$SkipLegacy `
        -IncludeRdmaPreflight:$IncludeRdmaPreflight `
        -PcaiTbPath $PcaiTbPath `
        -OutputPath $OutputPath `
        -AllowEmpty:$AllowEmpty `
        -RepoRoot $repoRoot
}
