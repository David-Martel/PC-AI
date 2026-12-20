#Requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter()]
    [string]$ConfigPath,

    [Parameter()]
    [string]$Suite,

    [Parameter()]
    [string[]]$CaseId,

    [Parameter()]
    [string]$OutputRoot,

    [ValidatePattern('^[a-f0-9]{32}$')]
    [string]$RunId = ([guid]::NewGuid().ToString('N')),

    [Parameter()]
    [switch]$SkipCapabilities,

    [Parameter()]
    [switch]$SkipPerformance,

    [Parameter()]
    [switch]$RefreshCoverage,

    [Parameter()]
    [switch]$PreferRepoNative,

    [Parameter()]
    [switch]$PassThru
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

. (Join-Path $PSScriptRoot '..\Helpers\Resolve-TestRepoRoot.ps1')

function Get-ReferenceTokenEstimate {
    param([AllowEmptyString()][string]$Text)
    if ([string]::IsNullOrEmpty($Text)) { return [uint64]0 }
    # Rust regex operates on Unicode scalars, not UTF-16 code units. Match its
    # L/N runs, whitespace runs and individual other scalars before byte sizing.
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

function Assert-TokenEstimateParity {
    param([AllowEmptyString()][string]$Text, [AllowNull()][object]$NativeTokens)
    $parsed = [uint64]0
    if ($null -eq $NativeTokens -or -not [uint64]::TryParse([string]$NativeTokens, [ref]$parsed)) {
        throw 'Token benchmark returned no scalar unsigned token count'
    }
    $reference = Get-ReferenceTokenEstimate -Text $Text
    if ($parsed -ne $reference) { throw "Token output mismatch: native=$parsed reference=$reference" }
}

function Assert-DirectoryManifestParity {
    param(
        [AllowNull()][object]$NativeResult,
        [AllowNull()][object]$BaselineResult,
        [int]$MaxResults = 0
    )
    if ($null -eq $NativeResult -or -not $NativeResult.IsSuccess) {
        throw 'Directory manifest native benchmark returned null or unsuccessful result'
    }
    if ($null -eq $BaselineResult) {
        throw 'Directory manifest baseline benchmark returned null result'
    }
    $natEntries = [int]$NativeResult.EntriesReturned
    $natFiles = [int]$NativeResult.FileCount
    $natDirs = [int]$NativeResult.DirectoryCount
    $natSize = [int64]$NativeResult.TotalSize
    $baseEntries = [int]$BaselineResult.EntriesReturned
    $baseFiles = [int]$BaselineResult.FileCount
    $baseDirs = [int]$BaselineResult.DirectoryCount
    $baseSize = [int64]$BaselineResult.TotalSize
    if ($natEntries -le 0 -or $natSize -le 0) {
        throw "Directory manifest native output empty or zero-byte: entries=$natEntries size=$natSize"
    }
    if (($natFiles + $natDirs) -gt $natEntries) {
        throw "Directory manifest native count invariant failed: files($natFiles) + dirs($natDirs) > entries($natEntries)"
    }
    if ($baseEntries -le 0 -or $baseSize -le 0) {
        throw "Directory manifest baseline output empty or zero-byte: entries=$baseEntries size=$baseSize"
    }
    if (($baseFiles + $baseDirs) -gt $baseEntries) {
        throw "Directory manifest baseline count invariant failed: files($baseFiles) + dirs($baseDirs) > entries($baseEntries)"
    }
    if ($MaxResults -gt 0 -and ($natEntries -gt $MaxResults -or $baseEntries -gt $MaxResults)) {
        throw "Directory manifest exceeded MaxResults cap: native=$natEntries baseline=$baseEntries cap=$MaxResults"
    }
    $truncated = ($MaxResults -gt 0) -and ($natEntries -ge $MaxResults -or $baseEntries -ge $MaxResults)
    if ($truncated) {
        if ($natEntries -ne $MaxResults -or $baseEntries -ne $MaxResults) {
            throw "Directory manifest truncated count mismatch: native=$natEntries baseline=$baseEntries expected=$MaxResults"
        }
        return $false
    }
    if ($natEntries -ne $baseEntries -or $natFiles -ne $baseFiles -or $natDirs -ne $baseDirs -or $natSize -ne $baseSize) {
        throw "Directory manifest parity mismatch: native=($natEntries/$natFiles/$natDirs/$natSize) baseline=($baseEntries/$baseFiles/$baseDirs/$baseSize)"
    }
    return $true
}

function Assert-FileSearchParity {
    param(
        [AllowNull()][object]$NativeResult,
        [AllowEmptyCollection()][object[]]$AcceleratedItems,
        [AllowEmptyCollection()][object[]]$BaselineItems,
        [string]$Pattern,
        [int]$MaxResults = 0,
        [bool]$CaseInsensitivePath = $IsWindows
    )
    if ($null -eq $NativeResult -or -not $NativeResult.IsSuccess) {
        throw 'File search native benchmark returned null or unsuccessful result'
    }
    $natPaths = @($NativeResult.Files | ForEach-Object { [string]$_.Path } | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    $accPaths = @($AcceleratedItems | ForEach-Object {
        if ($null -eq $_) { '' }
        elseif ($_ -is [string]) { $_ }
        elseif ($_.PSObject.Properties['FullName'] -and $_.FullName) { [string]$_.FullName }
        elseif ($_.PSObject.Properties['Path'] -and $_.Path) { [string]$_.Path }
        else { '' }
    } | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    $basePaths = @($BaselineItems | ForEach-Object {
        if ($null -eq $_) { '' }
        elseif ($_ -is [string]) { $_ }
        elseif ($_.PSObject.Properties['FullName'] -and $_.FullName) { [string]$_.FullName }
        else { '' }
    } | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    if ($natPaths.Count -eq 0 -or $accPaths.Count -eq 0 -or $basePaths.Count -eq 0) {
        throw "File search returned empty results: native=$($natPaths.Count) accelerated=$($accPaths.Count) baseline=$($basePaths.Count)"
    }
    if ($MaxResults -gt 0 -and ($natPaths.Count -gt $MaxResults -or $accPaths.Count -gt $MaxResults -or $basePaths.Count -gt $MaxResults)) {
        throw "File search exceeded MaxResults cap: native=$($natPaths.Count) accelerated=$($accPaths.Count) baseline=$($basePaths.Count) cap=$MaxResults"
    }
    if ($Pattern) {
        $wildcard = [System.Management.Automation.WildcardPattern]::new($Pattern, [System.Management.Automation.WildcardOptions]::IgnoreCase)
        foreach ($pair in @(@('native', $natPaths), @('accelerated', $accPaths), @('baseline', $basePaths))) {
            $label = $pair[0]
            foreach ($p in @($pair[1] | Select-Object -First 25)) {
                $leaf = [System.IO.Path]::GetFileName($p)
                if (-not $wildcard.IsMatch($leaf)) {
                    throw "File search $label returned non-matching path '$p' for pattern '$Pattern'"
                }
            }
        }
    }
    $truncated = ($MaxResults -gt 0) -and ($natPaths.Count -ge $MaxResults -or $accPaths.Count -ge $MaxResults -or $basePaths.Count -ge $MaxResults)
    if ($truncated) {
        if ($natPaths.Count -ne $MaxResults -or $accPaths.Count -ne $MaxResults -or $basePaths.Count -ne $MaxResults) {
            throw "File search truncated count mismatch: native=$($natPaths.Count) accelerated=$($accPaths.Count) baseline=$($basePaths.Count) expected=$MaxResults"
        }
        return $false
    }
    $norm = {
        param($items)
        $set = [System.Collections.Generic.SortedSet[string]]::new([System.StringComparer]::Ordinal)
        foreach ($item in @($items)) {
            $full = [System.IO.Path]::GetFullPath([string]$item)
            $key = if ($CaseInsensitivePath) { $full.ToLowerInvariant() } else { $full }
            $null = $set.Add($key)
        }
        ($set -join '|')
    }
    $natSet = & $norm $natPaths
    $accSet = & $norm $accPaths
    $baseSet = & $norm $basePaths
    if ($natSet -cne $accSet -or $natSet -cne $baseSet) {
        throw "File search set mismatch: native=$($natPaths.Count) accelerated=$($accPaths.Count) baseline=$($basePaths.Count)"
    }
    return $true
}

function Assert-ContentSearchParity {
    param(
        [AllowNull()][object]$NativeResult,
        [AllowEmptyCollection()][object[]]$AcceleratedItems,
        [AllowEmptyCollection()][object[]]$BaselineItems,
        [string]$Pattern,
        [switch]$CaseSensitive,
        [int]$MaxResults = 0,
        [bool]$CaseInsensitivePath = $IsWindows
    )
    if ($null -eq $NativeResult -or -not $NativeResult.IsSuccess) {
        throw 'Content search native benchmark returned null or unsuccessful result'
    }
    $natMatches = @($NativeResult.Matches | Where-Object { $null -ne $_ })
    $accMatches = @($AcceleratedItems | Where-Object { $null -ne $_ })
    $baseMatches = @($BaselineItems | Where-Object { $null -ne $_ })
    if ($natMatches.Count -eq 0 -or $accMatches.Count -eq 0 -or $baseMatches.Count -eq 0) {
        throw "Content search returned empty results: native=$($natMatches.Count) accelerated=$($accMatches.Count) baseline=$($baseMatches.Count)"
    }
    if ($MaxResults -gt 0 -and ($natMatches.Count -gt $MaxResults -or $accMatches.Count -gt $MaxResults -or $baseMatches.Count -gt $MaxResults)) {
        throw "Content search exceeded MaxResults cap: native=$($natMatches.Count) accelerated=$($accMatches.Count) baseline=$($baseMatches.Count) cap=$MaxResults"
    }
    $regexOpts = if ($CaseSensitive) { [System.Text.RegularExpressions.RegexOptions]::None } else { [System.Text.RegularExpressions.RegexOptions]::IgnoreCase }
    foreach ($pair in @(@('native', $natMatches), @('accelerated', $accMatches), @('baseline', $baseMatches))) {
        $label = $pair[0]
        foreach ($m in @($pair[1] | Select-Object -First 25)) {
            $pathProp = $m.PSObject.Properties['Path']
            $lineNoProp = $m.PSObject.Properties['LineNumber']
            $lineProp = $m.PSObject.Properties['Line']
            $mPath = if ($pathProp) { [string]$pathProp.Value } else { '' }
            $mLineNo = if ($lineNoProp -and $null -ne $lineNoProp.Value) { [int]$lineNoProp.Value } else { 0 }
            if ([string]::IsNullOrWhiteSpace($mPath) -or $mLineNo -le 0) {
                throw "Content search $label benchmark returned malformed match entry"
            }
            if ($Pattern -and $lineProp -and $null -ne $lineProp.Value) {
                if (-not [regex]::IsMatch([string]$lineProp.Value, $Pattern, $regexOpts)) {
                    throw "Content search $label returned non-matching line at '${mPath}:${mLineNo}' for pattern '$Pattern'"
                }
            }
        }
    }
    $truncated = ($MaxResults -gt 0) -and ($natMatches.Count -ge $MaxResults -or $accMatches.Count -ge $MaxResults -or $baseMatches.Count -ge $MaxResults)
    if ($truncated) {
        if ($natMatches.Count -ne $MaxResults -or $accMatches.Count -ne $MaxResults -or $baseMatches.Count -ne $MaxResults) {
            throw "Content search truncated count mismatch: native=$($natMatches.Count) accelerated=$($accMatches.Count) baseline=$($baseMatches.Count) expected=$MaxResults"
        }
        return $false
    }
    $norm = {
        param($items)
        $set = [System.Collections.Generic.SortedSet[string]]::new([System.StringComparer]::Ordinal)
        foreach ($item in @($items)) {
            $full = [System.IO.Path]::GetFullPath([string]$item.Path)
            $key = if ($CaseInsensitivePath) { $full.ToLowerInvariant() } else { $full }
            $null = $set.Add($key + ':' + [int]$item.LineNumber)
        }
        ($set -join '|')
    }
    $natSet = & $norm $natMatches
    $accSet = & $norm $accMatches
    $baseSet = & $norm $baseMatches
    if ($natSet -cne $accSet -or $natSet -cne $baseSet) {
        throw "Content search set mismatch: native=$($natMatches.Count) accelerated=$($accMatches.Count) baseline=$($baseMatches.Count)"
    }
    return $true
}

function Test-BenchmarkCaseEquivalence {
    param([psobject]$CaseResult)
    $property = $CaseResult.PSObject.Properties['EquivalenceVerified']
    return ($null -ne $property -and $property.Value -is [bool] -and $property.Value)
}

function Get-PowerShellDirectoryManifest {
    param(
        [Parameter(Mandatory)]
        [string]$Path,
        [uint32]$MaxDepth = 0,
        [uint64]$MaxResults = 0
    )

    $resolvedPath = (Resolve-Path -Path $Path -ErrorAction Stop).Path
    $items = if ($MaxDepth -gt 0) {
        Get-ChildItem -LiteralPath $resolvedPath -Force -ErrorAction SilentlyContinue -Recurse -Depth $MaxDepth
    } else {
        Get-ChildItem -LiteralPath $resolvedPath -Force -ErrorAction SilentlyContinue -Recurse
    }
    if ($MaxResults -gt 0) {
        $items = $items | Select-Object -First $MaxResults
    }

    $entries = @($items)
    $files = @($entries | Where-Object { -not $_.PSIsContainer })
    $directories = @($entries | Where-Object { $_.PSIsContainer })

    [PSCustomObject]@{
        EntriesReturned = $entries.Count
        FileCount       = $files.Count
        DirectoryCount  = $directories.Count
        TotalSize       = ($files | Measure-Object -Property Length -Sum).Sum
    }
}

function Invoke-LegacyFullInterrogation {
    $sys = Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, CSName
    $cpu = Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, LoadPercentage
    $net = Get-NetIPConfiguration
    $wsl = wsl --list --verbose | Out-String

    @{
        System  = $sys
        CPU     = $cpu
        Network = $net
        Vmm     = $wsl
    } | ConvertTo-Json -Depth 3
}

function Get-ConfigValue {
    param(
        [Parameter(Mandatory)]
        [psobject]$Case,
        [Parameter(Mandatory)]
        [psobject]$Defaults,
        [Parameter(Mandatory)]
        [string]$Name
    )

    $caseProperty = $Case.PSObject.Properties[$Name]
    if ($caseProperty) {
        return $caseProperty.Value
    }

    $defaultProperty = $Defaults.PSObject.Properties[$Name]
    if ($defaultProperty) {
        return $defaultProperty.Value
    }

    return $null
}

function Invoke-BackendBenchmark {
    param(
        [Parameter(Mandatory)]
        [string]$CaseId,
        [Parameter(Mandatory)]
        [string]$Backend,
        [Parameter(Mandatory)]
        [object]$Command,
        [Parameter(Mandatory)]
        [int]$Iterations,
        [Parameter(Mandatory)]
        [int]$Warmup,
        [Parameter()]
        [ValidateSet('pwsh', 'powershell', 'cmd', 'bash')]
        [string]$Shell = 'pwsh'
    )

    $measureCommand = Get-ModuleFunctionCommand -Module $script:AccelerationModule -CommandName 'Measure-CommandPerformance'
    $measurement = & $measureCommand -Command $Command -Iterations $Iterations -Warmup $Warmup -Name "$CaseId/$Backend" -Shell $Shell
    if (-not $measurement -or $measurement.Iterations -ne $Iterations) {
        throw "Incomplete measurement for $CaseId/$Backend; required $Iterations successful iterations"
    }

    [PSCustomObject]@{
        CaseId      = $CaseId
        Backend     = $Backend
        MeanMs      = $measurement.Mean
        MedianMs    = $measurement.Median
        MinMs       = $measurement.Min
        MaxMs       = $measurement.Max
        StdDevMs    = $measurement.StdDev
        Iterations  = $measurement.Iterations
        Tool        = $measurement.Tool
        WorkingSetDeltaMeanBytes = $measurement.WorkingSetDeltaMeanBytes
        WorkingSetDeltaMaxBytes  = $measurement.WorkingSetDeltaMaxBytes
        PrivateMemoryDeltaMeanBytes = $measurement.PrivateMemoryDeltaMeanBytes
        PrivateMemoryDeltaMaxBytes  = $measurement.PrivateMemoryDeltaMaxBytes
        ManagedMemoryDeltaMeanBytes = $measurement.ManagedMemoryDeltaMeanBytes
        ManagedMemoryDeltaMaxBytes  = $measurement.ManagedMemoryDeltaMaxBytes
        ManagedAllocatedMeanBytes = $measurement.ManagedAllocatedMeanBytes
        ManagedAllocatedMaxBytes  = $measurement.ManagedAllocatedMaxBytes
    }
}

function Add-BenchmarkMeasurement {
    param(
        [Parameter(Mandatory)]
        [object]$Collection,
        [AllowNull()]
        [object]$Measurement
    )

    if ($null -ne $Measurement) {
        $Collection.Add($Measurement)
    }
}

function Invoke-ImportedModuleCommand {
    param(
        [Parameter(Mandatory)]
        [System.Management.Automation.PSModuleInfo]$Module,
        [Parameter(Mandatory)]
        [scriptblock]$ScriptBlock,
        [object[]]$ArgumentList = @()
    )

    if (-not $Module) {
        throw 'Imported module handle is not available.'
    }

    & $Module $ScriptBlock @ArgumentList
}

function Invoke-AccelerationModuleCommand {
    param(
        [Parameter(Mandatory)]
        [scriptblock]$ScriptBlock,
        [object[]]$ArgumentList = @()
    )

    Invoke-ImportedModuleCommand -Module $script:AccelerationModule -ScriptBlock $ScriptBlock -ArgumentList $ArgumentList
}

function Invoke-CommonModuleCommand {
    param(
        [Parameter(Mandatory)]
        [scriptblock]$ScriptBlock,
        [object[]]$ArgumentList = @()
    )

    Invoke-ImportedModuleCommand -Module $script:CommonModule -ScriptBlock $ScriptBlock -ArgumentList $ArgumentList
}

function Invoke-CliModuleCommand {
    param(
        [Parameter(Mandatory)]
        [scriptblock]$ScriptBlock,
        [object[]]$ArgumentList = @()
    )

    Invoke-ImportedModuleCommand -Module $script:CliModule -ScriptBlock $ScriptBlock -ArgumentList $ArgumentList
}

function Get-ModuleFunctionCommand {
    param(
        [Parameter(Mandatory)]
        [System.Management.Automation.PSModuleInfo]$Module,
        [Parameter(Mandatory)]
        [string]$CommandName
    )

    $resolved = $null
    if ($Module.ExportedFunctions -and $Module.ExportedFunctions.ContainsKey($CommandName)) {
        $resolved = $Module.ExportedFunctions[$CommandName]
    }

    if (-not $resolved -and $Module.ExportedCommands -and $Module.ExportedCommands.ContainsKey($CommandName)) {
        $resolved = $Module.ExportedCommands[$CommandName]
    }

    if (-not $resolved) {
        throw "Failed to resolve function '$CommandName' from module '$($Module.Name)'."
    }

    return $resolved
}

function New-BenchmarkHashDataset {
    param(
        [Parameter(Mandatory)]
        [string]$RepoRoot,
        [int]$FileCount = 12,
        [int]$LineCount = 64
    )

    $datasetRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("pcai-hash-bench-" + [guid]::NewGuid().ToString('N'))
    $null = New-Item -ItemType Directory -Path $datasetRoot -Force

    $paths = [System.Collections.Generic.List[string]]::new()
    for ($index = 0; $index -lt $FileCount; $index++) {
        $folder = Join-Path $datasetRoot ("set{0:D2}" -f ($index % 3))
        $null = New-Item -ItemType Directory -Path $folder -Force

        $content = @(
            "# pcai benchmark dataset $index"
            "repo=$RepoRoot"
            "marker=$([guid]::NewGuid().ToString('N'))"
        )

        for ($lineIndex = 0; $lineIndex -lt $LineCount; $lineIndex++) {
            $content += "line-$index-$lineIndex-" + ('x' * 64)
        }

        $path = Join-Path $folder ("sample{0:D2}.txt" -f $index)
        [System.IO.File]::WriteAllLines($path, $content, [System.Text.Encoding]::UTF8)
        $paths.Add($path)
    }

    [PSCustomObject]@{
        Root  = $datasetRoot
        Paths = @($paths)
    }
}

function Resolve-BenchmarkCommandSpec {
    param(
        [Parameter(Mandatory)]
        [string]$Name,
        [Parameter(Mandatory)]
        [string[]]$ExecutableCandidates,
        [string[]]$DllCandidates = @()
    )

    foreach ($candidate in @($ExecutableCandidates | Where-Object { $_ })) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return [PSCustomObject]@{
                Name       = $Name
                Command    = $candidate
                BaseArgs   = @()
                Invocation = 'executable'
            }
        }
    }

    foreach ($candidate in @($DllCandidates | Where-Object { $_ })) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return [PSCustomObject]@{
                Name       = $Name
                Command    = 'dotnet'
                BaseArgs   = @($candidate)
                Invocation = 'dotnet'
            }
        }
    }

    return $null
}

function Resolve-BenchmarkPcaiPerfPath {
    param(
        [Parameter(Mandatory)]
        [string]$RepoRoot
    )

    $candidates = [System.Collections.Generic.List[string]]::new()
    $candidates.Add((Join-Path $RepoRoot 'Native\pcai_core\target\release\pcai-perf.exe'))

    $tmpRoot = Join-Path $RepoRoot '.pcai\tmp'
    if (Test-Path -LiteralPath $tmpRoot) {
        foreach ($match in Get-ChildItem -LiteralPath $tmpRoot -Filter 'pcai-perf.exe' -Recurse -ErrorAction SilentlyContinue) {
            $candidates.Add($match.FullName)
        }
    }

    foreach ($candidate in $candidates | Select-Object -Unique) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return $candidate
        }
    }

    return $null
}

function Get-ToolingCaseBenchmarks {
    param(
        [Parameter(Mandatory)]
        [psobject]$Case,
        [Parameter(Mandatory)]
        [psobject]$Defaults,
        [Parameter(Mandatory)]
        [string]$RepoRoot,
        [Parameter(Mandatory)]
        [psobject]$Capabilities,
        [Parameter(Mandatory)]
        [string]$TokenSample
    )

    $casePath = Get-ConfigValue -Case $Case -Defaults $Defaults -Name 'path'
    $resolvedPath = if ($casePath) {
        if ([System.IO.Path]::IsPathRooted([string]$casePath)) {
            (Resolve-Path -Path $casePath -ErrorAction Stop).Path
        } else {
            (Resolve-Path -Path (Join-Path $RepoRoot $casePath) -ErrorAction Stop).Path
        }
    } else {
        $RepoRoot
    }

    $iterations = [int](Get-ConfigValue -Case $Case -Defaults $Defaults -Name 'iterations')
    if ($iterations -le 0) { $iterations = 5 }
    $warmup = [int](Get-ConfigValue -Case $Case -Defaults $Defaults -Name 'warmup')
    if ($warmup -lt 0) { $warmup = 1 }
    $maxDepth = [uint32](Get-ConfigValue -Case $Case -Defaults $Defaults -Name 'maxDepth')
    $maxResults = [uint64](Get-ConfigValue -Case $Case -Defaults $Defaults -Name 'maxResults')
    $filePattern = [string](Get-ConfigValue -Case $Case -Defaults $Defaults -Name 'filePattern')
    $contentPattern = [string](Get-ConfigValue -Case $Case -Defaults $Defaults -Name 'contentPattern')
    $contentFilePattern = [string](Get-ConfigValue -Case $Case -Defaults $Defaults -Name 'contentFilePattern')

    $coverageLookup = @{}
    $backendCoverage = @()
    if ($Capabilities -and $Capabilities.PSObject.Properties['BackendCoverage']) {
        $backendCoverage = @($Capabilities.BackendCoverage)
    }

    foreach ($entry in $backendCoverage) {
        $coverageLookup[$entry.Operation] = $entry
    }

    $accelerationModule = $script:AccelerationModule
    $commonModule = $script:CommonModule
    $cliModule = $script:CliModule
    $benchmarks = [System.Collections.Generic.List[object]]::new()

    switch ($Case.Id) {
        'token-estimate' {
            $nativeTokens = & $accelerationModule {
                param($InnerTokenSample)
                Get-PcaiTokenEstimate -Text $InnerTokenSample
            } $TokenSample
            Assert-TokenEstimateParity -Text $TokenSample -NativeTokens $nativeTokens
            $nativeBlock = {
                & $accelerationModule {
                    param($InnerTokenSample)
                    Get-PcaiTokenEstimate -Text $InnerTokenSample
                } $TokenSample | Out-Null
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'native' -Command $nativeBlock -Iterations $iterations -Warmup $warmup)
            # Capture the actual function body: GetNewClosure creates a module whose
            # function lookup cannot depend on the caller's script scope.
            $referenceTokenEstimator = ${function:Get-ReferenceTokenEstimate}
            $baselineBlock = { $ErrorActionPreference = 'Stop'; & $referenceTokenEstimator -Text $TokenSample | Out-Null }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $baselineBlock -Iterations $iterations -Warmup $warmup)
            return [PSCustomObject]@{
                Case        = $Case
                Path        = $resolvedPath
                CoverageKey = 'TokenEstimate'
                EquivalenceVerified = $true
                Coverage    = $coverageLookup['TokenEstimate']
                Results     = @($benchmarks)
            }
        }
        { $_ -in @('directory-manifest', 'directory-manifest-parity') } {
            $nativeManifestCheck = & $accelerationModule {
                param($InnerPath, $InnerMaxDepth, $InnerMaxResults)
                Invoke-PcaiNativeDirectoryManifest -Path $InnerPath -MaxDepth $InnerMaxDepth -MaxResults $InnerMaxResults -StatsOnly
            } $resolvedPath $maxDepth $maxResults
            $rootPrefix = $resolvedPath.TrimEnd('\', '/')
            $baselineManifestCheck = & {
                $entries = @(
                    if ($maxDepth -gt 0) {
                        if ($maxResults -gt 0) {
                            Get-ChildItem -LiteralPath $resolvedPath -ErrorAction SilentlyContinue -Recurse -Depth ($maxDepth - 1) |
                                Where-Object {
                                    $rel = $_.FullName.Substring($rootPrefix.Length).TrimStart('\', '/')
                                    -not ($rel -split '[\\/]' | Where-Object { $_.StartsWith('.') })
                                } |
                                Select-Object -First $maxResults
                        } else {
                            Get-ChildItem -LiteralPath $resolvedPath -ErrorAction SilentlyContinue -Recurse -Depth ($maxDepth - 1) |
                                Where-Object {
                                    $rel = $_.FullName.Substring($rootPrefix.Length).TrimStart('\', '/')
                                    -not ($rel -split '[\\/]' | Where-Object { $_.StartsWith('.') })
                                }
                        }
                    } else {
                        if ($maxResults -gt 0) {
                            Get-ChildItem -LiteralPath $resolvedPath -ErrorAction SilentlyContinue -Recurse |
                                Where-Object {
                                    $rel = $_.FullName.Substring($rootPrefix.Length).TrimStart('\', '/')
                                    -not ($rel -split '[\\/]' | Where-Object { $_.StartsWith('.') })
                                } |
                                Select-Object -First $maxResults
                        } else {
                            Get-ChildItem -LiteralPath $resolvedPath -ErrorAction SilentlyContinue -Recurse |
                                Where-Object {
                                    $rel = $_.FullName.Substring($rootPrefix.Length).TrimStart('\', '/')
                                    -not ($rel -split '[\\/]' | Where-Object { $_.StartsWith('.') })
                                }
                        }
                    }
                )
                $files = @($entries | Where-Object { -not $_.PSIsContainer -and $_.LinkType -notin @('SymbolicLink', 'Junction') })
                $directories = @($entries | Where-Object { $_.PSIsContainer -and $_.LinkType -notin @('SymbolicLink', 'Junction') })
                [PSCustomObject]@{
                    EntriesReturned = $entries.Count
                    FileCount       = $files.Count
                    DirectoryCount  = $directories.Count
                    TotalSize       = ($files | Measure-Object -Property Length -Sum).Sum
                }
            }
            $manifestEquiv = Assert-DirectoryManifestParity -NativeResult $nativeManifestCheck -BaselineResult $baselineManifestCheck -MaxResults $maxResults
            $nativeBlock = {
                & $accelerationModule {
                    param($InnerPath, $InnerMaxDepth, $InnerMaxResults)
                    Invoke-PcaiNativeDirectoryManifest -Path $InnerPath -MaxDepth $InnerMaxDepth -MaxResults $InnerMaxResults -StatsOnly
                } $resolvedPath $maxDepth $maxResults | Out-Null
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'native' -Command $nativeBlock -Iterations $iterations -Warmup $warmup)
            $baselineBlock = {
                $entries = @(
                    if ($maxDepth -gt 0) {
                        if ($maxResults -gt 0) {
                            Get-ChildItem -LiteralPath $resolvedPath -ErrorAction SilentlyContinue -Recurse -Depth ($maxDepth - 1) |
                                Where-Object {
                                    $rel = $_.FullName.Substring($rootPrefix.Length).TrimStart('\', '/')
                                    -not ($rel -split '[\\/]' | Where-Object { $_.StartsWith('.') })
                                } |
                                Select-Object -First $maxResults
                        } else {
                            Get-ChildItem -LiteralPath $resolvedPath -ErrorAction SilentlyContinue -Recurse -Depth ($maxDepth - 1) |
                                Where-Object {
                                    $rel = $_.FullName.Substring($rootPrefix.Length).TrimStart('\', '/')
                                    -not ($rel -split '[\\/]' | Where-Object { $_.StartsWith('.') })
                                }
                        }
                    } else {
                        if ($maxResults -gt 0) {
                            Get-ChildItem -LiteralPath $resolvedPath -ErrorAction SilentlyContinue -Recurse |
                                Where-Object {
                                    $rel = $_.FullName.Substring($rootPrefix.Length).TrimStart('\', '/')
                                    -not ($rel -split '[\\/]' | Where-Object { $_.StartsWith('.') })
                                } |
                                Select-Object -First $maxResults
                        } else {
                            Get-ChildItem -LiteralPath $resolvedPath -ErrorAction SilentlyContinue -Recurse |
                                Where-Object {
                                    $rel = $_.FullName.Substring($rootPrefix.Length).TrimStart('\', '/')
                                    -not ($rel -split '[\\/]' | Where-Object { $_.StartsWith('.') })
                                }
                        }
                    }
                )
                $files = @($entries | Where-Object { -not $_.PSIsContainer -and $_.LinkType -notin @('SymbolicLink', 'Junction') })
                $directories = @($entries | Where-Object { $_.PSIsContainer -and $_.LinkType -notin @('SymbolicLink', 'Junction') })
                [PSCustomObject]@{
                    EntriesReturned = $entries.Count
                    FileCount       = $files.Count
                    DirectoryCount  = $directories.Count
                    TotalSize       = ($files | Measure-Object -Property Length -Sum).Sum
                } | Out-Null
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $baselineBlock -Iterations $iterations -Warmup $warmup)
            return [PSCustomObject]@{
                Case                = $Case
                Path                = $resolvedPath
                CoverageKey         = 'DirectoryManifest'
                EquivalenceVerified = $manifestEquiv
                Coverage            = $coverageLookup['DirectoryManifest']
                Results             = @($benchmarks)
            }
        }
        { $_ -in @('file-search', 'file-search-parity') } {
            $nativeSearchCheck = & $accelerationModule {
                param($InnerPattern, $InnerPath, $InnerMaxResults)
                Invoke-PcaiNativeFileSearch -Pattern $InnerPattern -Path $InnerPath -MaxResults $InnerMaxResults
            } $filePattern $resolvedPath $maxResults
            $accelSearchCheck = @(& $accelerationModule {
                param($InnerPath, $InnerPattern, $InnerMaxResults)
                if ($script:PcaiQueryCache -and $script:PcaiQueryCache.Entries) {
                    $script:PcaiQueryCache.Entries.Clear()
                }
                Find-FilesFast -Path $InnerPath -Pattern $InnerPattern -MaxResults $InnerMaxResults
            } $resolvedPath $filePattern $maxResults)
            $baseSearchCheck = @(Get-ChildItem -LiteralPath $resolvedPath -Recurse -File -Filter $filePattern -ErrorAction SilentlyContinue | Select-Object -First $(if ($maxResults -gt 0) { $maxResults } else { [int]::MaxValue }))
            $fileEquiv = Assert-FileSearchParity -NativeResult $nativeSearchCheck -AcceleratedItems $accelSearchCheck -BaselineItems $baseSearchCheck -Pattern $filePattern -MaxResults $maxResults
            $nativeBlock = {
                & $accelerationModule {
                    param($InnerPattern, $InnerPath, $InnerMaxResults)
                    Invoke-PcaiNativeFileSearch -Pattern $InnerPattern -Path $InnerPath -MaxResults $InnerMaxResults | Out-Null
                } $filePattern $resolvedPath $maxResults
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'native' -Command $nativeBlock -Iterations $iterations -Warmup $warmup)
            $acceleratedBlock = {
                & $accelerationModule {
                    param($InnerPath, $InnerPattern, $InnerMaxResults)
                    if ($script:PcaiQueryCache -and $script:PcaiQueryCache.Entries) {
                        $script:PcaiQueryCache.Entries.Clear()
                    }
                    Find-FilesFast -Path $InnerPath -Pattern $InnerPattern -MaxResults $InnerMaxResults | Out-Null
                } $resolvedPath $filePattern $maxResults
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'accelerated' -Command $acceleratedBlock -Iterations $iterations -Warmup $warmup)
            $baselineBlock = {
                if ($maxResults -gt 0) {
                    Get-ChildItem -LiteralPath $resolvedPath -Recurse -File -Filter $filePattern -ErrorAction SilentlyContinue |
                        Select-Object -First $maxResults |
                        Out-Null
                } else {
                    Get-ChildItem -LiteralPath $resolvedPath -Recurse -File -Filter $filePattern -ErrorAction SilentlyContinue |
                        Out-Null
                }
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $baselineBlock -Iterations $iterations -Warmup $warmup)
            return [PSCustomObject]@{
                Case                = $Case
                Path                = $resolvedPath
                CoverageKey         = 'FileSearch'
                EquivalenceVerified = $fileEquiv
                Coverage            = $coverageLookup['FileSearch']
                Results             = @($benchmarks)
            }
        }
        { $_ -in @('content-search', 'content-search-parity') } {
            $nativeContentCheck = & $accelerationModule {
                param($InnerPattern, $InnerPath, $InnerFilePattern, $InnerMaxResults)
                Invoke-PcaiNativeContentSearch -Pattern $InnerPattern -Path $InnerPath -FilePattern $InnerFilePattern -MaxResults $InnerMaxResults
            } $contentPattern $resolvedPath $contentFilePattern $maxResults
            $accelContentCheck = @(& $accelerationModule {
                param($InnerPath, $InnerPattern, $InnerFilePattern, $InnerMaxResults)
                if ($script:PcaiQueryCache -and $script:PcaiQueryCache.Entries) {
                    $script:PcaiQueryCache.Entries.Clear()
                }
                Search-ContentFast -Path $InnerPath -Pattern $InnerPattern -FilePattern $InnerFilePattern -MaxResults $InnerMaxResults -CaseSensitive
            } $resolvedPath $contentPattern $contentFilePattern $maxResults)
            $baseContentCheck = @(Get-ChildItem -LiteralPath $resolvedPath -Recurse -File -Filter $contentFilePattern -ErrorAction SilentlyContinue |
                Select-String -Pattern $contentPattern -CaseSensitive |
                Select-Object -First $(if ($maxResults -gt 0) { $maxResults } else { [int]::MaxValue }))
            $contentEquiv = Assert-ContentSearchParity -NativeResult $nativeContentCheck -AcceleratedItems $accelContentCheck -BaselineItems $baseContentCheck -Pattern $contentPattern -CaseSensitive -MaxResults $maxResults
            $nativeBlock = {
                & $accelerationModule {
                    param($InnerPattern, $InnerPath, $InnerFilePattern, $InnerMaxResults)
                    Invoke-PcaiNativeContentSearch -Pattern $InnerPattern -Path $InnerPath -FilePattern $InnerFilePattern -MaxResults $InnerMaxResults | Out-Null
                } $contentPattern $resolvedPath $contentFilePattern $maxResults
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'native' -Command $nativeBlock -Iterations $iterations -Warmup $warmup)
            $acceleratedBlock = {
                & $accelerationModule {
                    param($InnerPath, $InnerPattern, $InnerFilePattern, $InnerMaxResults)
                    if ($script:PcaiQueryCache -and $script:PcaiQueryCache.Entries) {
                        $script:PcaiQueryCache.Entries.Clear()
                    }
                    Search-ContentFast -Path $InnerPath -Pattern $InnerPattern -FilePattern $InnerFilePattern -MaxResults $InnerMaxResults -CaseSensitive | Out-Null
                } $resolvedPath $contentPattern $contentFilePattern $maxResults
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'accelerated' -Command $acceleratedBlock -Iterations $iterations -Warmup $warmup)
            $baselineBlock = {
                if ($maxResults -gt 0) {
                    Get-ChildItem -LiteralPath $resolvedPath -Recurse -File -Filter $contentFilePattern -ErrorAction SilentlyContinue |
                        Select-String -Pattern $contentPattern -CaseSensitive |
                        Select-Object -First $maxResults |
                        Out-Null
                } else {
                    Get-ChildItem -LiteralPath $resolvedPath -Recurse -File -Filter $contentFilePattern -ErrorAction SilentlyContinue |
                        Select-String -Pattern $contentPattern -CaseSensitive |
                        Out-Null
                }
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $baselineBlock -Iterations $iterations -Warmup $warmup)
            return [PSCustomObject]@{
                Case                = $Case
                Path                = $resolvedPath
                CoverageKey         = 'ContentSearch'
                EquivalenceVerified = $contentEquiv
                Coverage            = $coverageLookup['ContentSearch']
                Results             = @($benchmarks)
            }
        }
        'full-context' {
            if (Invoke-AccelerationModuleCommand -ScriptBlock { [PcaiNative.PcaiCore]::IsAvailable }) {
                $nativeBlock = {
                    & $accelerationModule { [PcaiNative.PcaiCore]::QueryFullContextJson() | Out-Null }
                }.GetNewClosure()
                Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'native' -Command $nativeBlock -Iterations $iterations -Warmup $warmup)
            }
            $baselineBlock = {
                $sys = Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, CSName
                $cpu = Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, LoadPercentage
                $net = Get-NetIPConfiguration
                $wsl = wsl --list --verbose | Out-String
                @{
                    System  = $sys
                    CPU     = $cpu
                    Network = $net
                    Vmm     = $wsl
                } | ConvertTo-Json -Depth 3 | Out-Null
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $baselineBlock -Iterations $iterations -Warmup $warmup)
            return [PSCustomObject]@{
                Case        = $Case
                Path        = $resolvedPath
                CoverageKey = 'FullContext'
                Coverage    = $coverageLookup['FullContext']
                Results     = @($benchmarks)
            }
        }
        'runtime-config' {
            $scriptBlock = {
                & $commonModule { Get-PcaiRuntimeConfig | Out-Null }
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $scriptBlock -Iterations $iterations -Warmup $warmup)
            return [PSCustomObject]@{
                Case        = $Case
                Path        = $resolvedPath
                CoverageKey = $null
                Coverage    = $null
                Results     = @($benchmarks)
            }
        }
        'shared-cache-hit' {
            $sharedCacheValue = [pscustomobject]@{
                Name = 'pcai-benchmark'
                Root = $RepoRoot
                Stamp = (Get-Date).ToString('yyyyMMdd')
            }
            Invoke-CommonModuleCommand -ScriptBlock {
                param($InnerValue)
                Clear-PcaiSharedCache -Namespace 'pcai-benchmark'
                Set-PcaiSharedCacheEntry -Namespace 'pcai-benchmark' -Key 'hit' -Value $InnerValue -TtlSeconds 120 | Out-Null
            } -ArgumentList @($sharedCacheValue)

            $scriptBlock = {
                & $commonModule { Get-PcaiSharedCacheEntry -Namespace 'pcai-benchmark' -Key 'hit' -TtlSeconds 120 | Out-Null }
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $scriptBlock -Iterations $iterations -Warmup $warmup)
            return [PSCustomObject]@{
                Case        = $Case
                Path        = $resolvedPath
                CoverageKey = $null
                Coverage    = $null
                Results     = @($benchmarks)
            }
        }
        'external-cache-status' {
            $scriptBlock = {
                & $commonModule { Get-PcaiExternalCacheStatus | Out-Null }
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $scriptBlock -Iterations $iterations -Warmup $warmup)
            return [PSCustomObject]@{
                Case        = $Case
                Path        = $resolvedPath
                CoverageKey = $null
                Coverage    = $null
                Results     = @($benchmarks)
            }
        }
        'acceleration-probe' {
            $scriptBlock = {
                & $commonModule { Get-PcaiAccelerationProbe | Out-Null }
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $scriptBlock -Iterations $iterations -Warmup $warmup)
            return [PSCustomObject]@{
                Case        = $Case
                Path        = $resolvedPath
                CoverageKey = $null
                Coverage    = $null
                Results     = @($benchmarks)
            }
        }
        'acceleration-stack' {
            $scriptBlock = {
                & $commonModule { Import-PcaiAccelerationStack -Modules @('ProfileAccelerator', 'PC-AI.Acceleration') -RepoRoot $RepoRoot | Out-Null }
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $scriptBlock -Iterations $iterations -Warmup $warmup)
            return [PSCustomObject]@{
                Case        = $Case
                Path        = $resolvedPath
                CoverageKey = $null
                Coverage    = $null
                Results     = @($benchmarks)
            }
        }
        'direct-core-probe' {
            $scriptBlock = {
                & $commonModule { Get-PcaiDirectCoreProbe | Out-Null }
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $scriptBlock -Iterations $iterations -Warmup $warmup)
            return [PSCustomObject]@{
                Case        = $Case
                Path        = $resolvedPath
                CoverageKey = $null
                Coverage    = $null
                Results     = @($benchmarks)
            }
        }
        'command-map' {
            $scriptBlock = {
                & $cliModule { Get-PCCommandMap | Out-Null }
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $scriptBlock -Iterations $iterations -Warmup $warmup)
            return [PSCustomObject]@{
                Case        = $Case
                Path        = $resolvedPath
                CoverageKey = $null
                Coverage    = $null
                Results     = @($benchmarks)
            }
        }
        'process-snapshot' {
            $snapshotAvailability = Invoke-AccelerationModuleCommand -ScriptBlock {
                if (Get-Command Initialize-PcaiNative -ErrorAction SilentlyContinue) {
                    $null = Initialize-PcaiNative
                }
                $nativeType = ([System.Management.Automation.PSTypeName]'PcaiNative.PerformanceModule').Type
                $coreType = ([System.Management.Automation.PSTypeName]'PcaiNative.PcaiCore').Type
                $perfPath = if (Get-Command Get-PcaiPerfToolPath -ErrorAction SilentlyContinue) {
                    Get-PcaiPerfToolPath
                } else {
                    $null
                }
                [PSCustomObject]@{
                    HasNative   = [bool]($nativeType -and $coreType -and [PcaiNative.PcaiCore]::IsAvailable)
                    HasPcaiPerf = [bool]($perfPath -and (Test-Path -LiteralPath $perfPath -PathType Leaf))
                }
            }

            if ($snapshotAvailability.HasNative) {
                $nativeBlock = {
                    & $accelerationModule {
                        $previous = [System.Environment]::GetEnvironmentVariable('PCAI_PREFER_RUST_CLI', 'Process')
                        try {
                            [System.Environment]::SetEnvironmentVariable('PCAI_PREFER_RUST_CLI', '0', 'Process')
                            $rows = @(Get-ProcessesFast -Top 15 -SortBy cpu)
                            $invalid = @($rows | Where-Object {
                                $null -eq $_ -or -not $_.PSObject.Properties['Tool'] -or $_.Tool -ne 'pcai_native'
                            })
                            if ($rows.Count -eq 0 -or $invalid.Count -gt 0) {
                                throw 'process-snapshot native backend fell back or returned non-native rows.'
                            }
                        }
                        finally {
                            [System.Environment]::SetEnvironmentVariable('PCAI_PREFER_RUST_CLI', $previous, 'Process')
                        }
                    }
                }.GetNewClosure()
                Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (
                    Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'native' -Command $nativeBlock -Iterations $iterations -Warmup $warmup
                )
            }

            if ($snapshotAvailability.HasPcaiPerf) {
                $acceleratedBlock = {
                    & $accelerationModule {
                        $previous = [System.Environment]::GetEnvironmentVariable('PCAI_PREFER_RUST_CLI', 'Process')
                        try {
                            [System.Environment]::SetEnvironmentVariable('PCAI_PREFER_RUST_CLI', '1', 'Process')
                            $rows = @(Get-ProcessesFast -Top 15 -SortBy cpu)
                            $invalid = @($rows | Where-Object {
                                $null -eq $_ -or -not $_.PSObject.Properties['Tool'] -or $_.Tool -ne 'pcai_rust'
                            })
                            if ($rows.Count -eq 0 -or $invalid.Count -gt 0) {
                                throw 'process-snapshot accelerated backend fell back or returned non-rust rows.'
                            }
                        }
                        finally {
                            [System.Environment]::SetEnvironmentVariable('PCAI_PREFER_RUST_CLI', $previous, 'Process')
                        }
                    }
                }.GetNewClosure()
                Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (
                    Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'accelerated' -Command $acceleratedBlock -Iterations $iterations -Warmup $warmup
                )
            }

            $baselineBlock = {
                & $accelerationModule { Get-ProcessesParallel -Top 15 -SortBy cpu | Out-Null }
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (
                Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $baselineBlock -Iterations $iterations -Warmup $warmup
            )

            return [PSCustomObject]@{
                Case        = $Case
                Path        = $resolvedPath
                CoverageKey = $null
                Coverage    = $null
                Results     = @($benchmarks)
            }
        }
        'perf-worker-hash-list' {
            $perfToolPath = Invoke-AccelerationModuleCommand -ScriptBlock { Get-PcaiPerfToolPath }
            if (-not $perfToolPath) {
                $perfToolPath = Resolve-BenchmarkPcaiPerfPath -RepoRoot $RepoRoot
            }
            if (-not $perfToolPath) {
                throw "Benchmark case '$($Case.Id)' requires a built pcai-perf binary (none found)."
            }

            $hashDataset = New-BenchmarkHashDataset -RepoRoot $RepoRoot
            try {
                $workerSupported = $true
                try {
                    Invoke-AccelerationModuleCommand -ScriptBlock {
                        param($InnerToolPath, $InnerPaths)
                        Stop-PcaiPerfWorker
                        $workerResult = Invoke-PcaiPerfWorkerRequest -ToolPath $InnerToolPath -Command 'hash-list' -Payload @{
                            algorithm = 'sha256'
                            paths     = $InnerPaths
                        }
                        if ($null -eq $workerResult) {
                            throw 'pcai-perf worker returned no result.'
                        }
                    } -ArgumentList @($perfToolPath, $hashDataset.Paths)
                }
                catch {
                    $workerSupported = $false
                    Write-Warning "pcai-perf worker transport unavailable for benchmark case '$($Case.Id)': $($_.Exception.Message)"
                }

                if ($workerSupported) {
                    $workerWarmBlock = {
                        & $accelerationModule {
                            param($InnerToolPath, $InnerPaths)
                            $workerResult = Invoke-PcaiPerfWorkerRequest -ToolPath $InnerToolPath -Command 'hash-list' -Payload @{
                                algorithm = 'sha256'
                                paths     = $InnerPaths
                            }
                            if ($null -eq $workerResult) {
                                throw 'pcai-perf worker returned no result.'
                            }
                        } $perfToolPath $hashDataset.Paths
                    }.GetNewClosure()
                    Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (
                        Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'worker-warm' -Command $workerWarmBlock -Iterations $iterations -Warmup $warmup
                    )

                    $workerColdBlock = {
                        & $accelerationModule {
                            param($InnerToolPath, $InnerPaths)
                            Stop-PcaiPerfWorker
                            $workerResult = Invoke-PcaiPerfWorkerRequest -ToolPath $InnerToolPath -Command 'hash-list' -Payload @{
                                algorithm = 'sha256'
                                paths     = $InnerPaths
                            }
                            if ($null -eq $workerResult) {
                                throw 'pcai-perf worker returned no result.'
                            }
                        } $perfToolPath $hashDataset.Paths
                    }.GetNewClosure()
                    Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (
                        Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'worker-cold' -Command $workerColdBlock -Iterations $iterations -Warmup 0
                    )
                }

                $directCliBlock = {
                    $global:LASTEXITCODE = 0
                    & $perfToolPath 'hash-list' '--algorithm' 'sha256' @($hashDataset.Paths) | Out-Null
                    if ($LASTEXITCODE -ne 0) { throw "pcai-perf direct-cli child failed: $LASTEXITCODE" }
                }.GetNewClosure()
                Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (
                    Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'direct-cli' -Command $directCliBlock -Iterations $iterations -Warmup $warmup
                )

                $baselineBlock = {
                    foreach ($path in $hashDataset.Paths) {
                        Get-FileHash -LiteralPath $path -Algorithm SHA256 | Out-Null
                    }
                }.GetNewClosure()
                Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (
                    Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $baselineBlock -Iterations $iterations -Warmup $warmup
                )
            }
            finally {
                Invoke-AccelerationModuleCommand -ScriptBlock { Stop-PcaiPerfWorker }
                if ($hashDataset -and $hashDataset.Root -and (Test-Path -LiteralPath $hashDataset.Root)) {
                    Remove-Item -LiteralPath $hashDataset.Root -Recurse -Force -ErrorAction SilentlyContinue
                }
            }

            return [PSCustomObject]@{
                Case        = $Case
                Path        = $resolvedPath
                CoverageKey = $null
                Coverage    = $null
                Results     = @($benchmarks)
            }
        }
        'acceleration-import' {
            $modulePath = Join-Path $RepoRoot 'Modules\PC-AI.Acceleration\PC-AI.Acceleration.psd1'
            $importBlock = {
                $quotedPath = [Management.Automation.Language.CodeGeneration]::EscapeSingleQuotedStringContent($modulePath)
                pwsh -NoLogo -NoProfile -Command "`$ErrorActionPreference = 'Stop'; Import-Module '$quotedPath' -Force" | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "Module import child failed: $LASTEXITCODE" }
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (
                Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $importBlock -Iterations $iterations -Warmup $warmup
            )
            return [PSCustomObject]@{
                Case        = $Case
                Path        = $resolvedPath
                CoverageKey = $null
                Coverage    = $null
                Results     = @($benchmarks)
            }
        }
        'chat-tui-startup' {
            $commandSpec = Resolve-BenchmarkCommandSpec -Name 'PcaiChatTui' -ExecutableCandidates @(
                (Join-Path $RepoRoot 'Native\PcaiChatTui\bin\Release\net8.0\win-x64\publish\PcaiChatTui.exe'),
                (Join-Path $RepoRoot 'Native\PcaiChatTui\bin\Release\net8.0\win-x64\PcaiChatTui.exe'),
                (Join-Path $RepoRoot '.pcai\build\artifacts\pcai-chattui\PcaiChatTui.exe')
            ) -DllCandidates @(
                (Join-Path $RepoRoot 'Native\PcaiChatTui\bin\Release\net8.0\win-x64\PcaiChatTui.dll'),
                (Join-Path $RepoRoot 'Native\PcaiChatTui\bin\Release\net8.0\PcaiChatTui.dll'),
                (Join-Path $RepoRoot '.pcai\build\artifacts\pcai-chattui\PcaiChatTui.dll')
            )
            if (-not $commandSpec) {
                throw "Benchmark case '$($Case.Id)' requires a built PcaiChatTui binary (none found)."
            }

            $scriptBlock = {
                $global:LASTEXITCODE = 0
                & $commandSpec.Command @($commandSpec.BaseArgs + @('--help')) | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "PcaiChatTui benchmark child failed: $LASTEXITCODE" }
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (
                Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'dotnet' -Command $scriptBlock -Iterations $iterations -Warmup $warmup
            )

            return [PSCustomObject]@{
                Case        = $Case
                Path        = $resolvedPath
                CoverageKey = $null
                Coverage    = $null
                Results     = @($benchmarks)
            }
        }
        'service-host-provider-show' {
            $commandSpec = Resolve-BenchmarkCommandSpec -Name 'PcaiServiceHost' -ExecutableCandidates @(
                (Join-Path $RepoRoot 'Native\PcaiServiceHost\bin\Release\net8.0\win-x64\publish\PcaiServiceHost.exe'),
                (Join-Path $RepoRoot 'Native\PcaiServiceHost\bin\Release\net8.0\win-x64\PcaiServiceHost.exe'),
                (Join-Path $RepoRoot '.pcai\build\artifacts\pcai-servicehost\PcaiServiceHost.exe')
            ) -DllCandidates @(
                (Join-Path $RepoRoot 'Native\PcaiServiceHost\bin\Release\net8.0\win-x64\PcaiServiceHost.dll'),
                (Join-Path $RepoRoot 'Native\PcaiServiceHost\bin\Release\net8.0\PcaiServiceHost.dll'),
                (Join-Path $RepoRoot '.pcai\build\artifacts\pcai-servicehost\PcaiServiceHost.dll')
            )
            if (-not $commandSpec) {
                throw "Benchmark case '$($Case.Id)' requires a built PcaiServiceHost binary (none found)."
            }

            $scriptBlock = {
                $global:LASTEXITCODE = 0
                & $commandSpec.Command @($commandSpec.BaseArgs + @('provider', 'show')) | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "PcaiServiceHost benchmark child failed: $LASTEXITCODE" }
            }.GetNewClosure()
            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (
                Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'dotnet' -Command $scriptBlock -Iterations $iterations -Warmup $warmup
            )

            return [PSCustomObject]@{
                Case        = $Case
                Path        = $resolvedPath
                CoverageKey = $null
                Coverage    = $null
                Results     = @($benchmarks)
            }
        }
        'thunderbolt-status' {
            $benchmarkScript = Join-Path $RepoRoot 'Tests\Benchmarks\Measure-PcaiThunderboltNetworking.ps1'
            $interfaceAlias = [string](Get-ConfigValue -Case $Case -Defaults $Defaults -Name 'interfaceAlias')

            $scriptBlock = {
                & pwsh -NoLogo -NoProfile -File $benchmarkScript -InterfaceAlias $interfaceAlias -SkipNative | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "Thunderbolt benchmark child failed: $LASTEXITCODE" }
            }.GetNewClosure()

            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (
                Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $scriptBlock -Iterations $iterations -Warmup $warmup
            )

            return [PSCustomObject]@{
                Case        = $Case
                Path        = $resolvedPath
                CoverageKey = $null
                Coverage    = $null
                Results     = @($benchmarks)
            }
        }
        'network-discovery' {
            $benchmarkScript = Join-Path $RepoRoot 'Tests\Benchmarks\Measure-PcaiNetworkDiscovery.ps1'
            $scriptBlock = {
                & pwsh -NoLogo -NoProfile -File $benchmarkScript | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "Network benchmark child failed: $LASTEXITCODE" }
            }.GetNewClosure()

            Add-BenchmarkMeasurement -Collection $benchmarks -Measurement (
                Invoke-BackendBenchmark -CaseId $Case.Id -Backend 'powershell' -Command $scriptBlock -Iterations $iterations -Warmup $warmup
            )

            return [PSCustomObject]@{
                Case        = $Case
                Path        = $resolvedPath
                CoverageKey = $null
                Coverage    = $null
                Results     = @($benchmarks)
            }
        }
        default {
            throw "Unsupported benchmark case: $($Case.Id)"
        }
    }
}

function Resolve-BenchmarkNativeOverride {
    param(
        [Parameter(Mandatory)]
        [string]$RepoRoot,

        [switch]$PreferRepoNative,

        [string]$EnvNativeDir,

        [string]$EnvCoreLibPath,

        [string]$CoreFileName
    )

    if ([string]::IsNullOrWhiteSpace($CoreFileName)) {
        $CoreFileName = if ($IsWindows) {
            'pcai_core_lib.dll'
        } elseif ($IsMacOS) {
            'libpcai_core_lib.dylib'
        } else {
            'libpcai_core_lib.so'
        }
    }

    $repoCore = Join-Path (Join-Path $RepoRoot 'bin') $CoreFileName
    $hasRepoCore = Test-Path -LiteralPath $repoCore -PathType Leaf

    $repoFull = [System.IO.Path]::GetFullPath($RepoRoot).TrimEnd([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar)
    $cmp = if ($IsWindows) { [System.StringComparison]::OrdinalIgnoreCase } else { [System.StringComparison]::Ordinal }
    $sep = [System.IO.Path]::DirectorySeparatorChar

    $testOutsideRepo = {
        param([string]$CandidatePath)
        if ([string]::IsNullOrWhiteSpace($CandidatePath)) { return $false }
        try {
            $candFull = [System.IO.Path]::GetFullPath($CandidatePath).TrimEnd([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar)
            $inside = $candFull.Equals($repoFull, $cmp) -or $candFull.StartsWith("$repoFull$sep", $cmp)
            return (-not $inside)
        } catch {
            return $true
        }
    }

    $nativeDirOutside = & $testOutsideRepo $EnvNativeDir
    $coreLibOutside = & $testOutsideRepo $EnvCoreLibPath
    $shouldOverride = [bool]($PreferRepoNative -and $hasRepoCore)
    $anyOutside = $nativeDirOutside -or $coreLibOutside

    [PSCustomObject]@{
        ShouldOverride        = $shouldOverride
        TargetCorePath        = $(if ($shouldOverride) { $repoCore } else { $null })
        CoreFileName          = $CoreFileName
        RepoCoreExists        = $hasRepoCore
        RedirectedOutsideRepo = [bool]($anyOutside -and (-not $shouldOverride))
        NativeDirOutsideRepo  = $nativeDirOutside
        CoreLibOutsideRepo    = $coreLibOutside
        EnvNativeDir          = $EnvNativeDir
        EnvCoreLibPath        = $EnvCoreLibPath
    }
}

$PcaiRoot = Resolve-TestRepoRoot -StartPath $PSScriptRoot
if (-not $ConfigPath) {
    $ConfigPath = Join-Path $PcaiRoot 'Config\pcai-tooling-benchmarks.json'
}
$ConfigPath = (Resolve-Path -Path $ConfigPath -ErrorAction Stop).Path

$nativeOverride = Resolve-BenchmarkNativeOverride `
    -RepoRoot $PcaiRoot `
    -PreferRepoNative:$PreferRepoNative `
    -EnvNativeDir ([System.Environment]::GetEnvironmentVariable('PCAI_NATIVE_DIR', 'Process')) `
    -EnvCoreLibPath ([System.Environment]::GetEnvironmentVariable('PCAI_CORE_LIB_PATH', 'Process'))

if ($nativeOverride.RedirectedOutsideRepo) {
    if ($PreferRepoNative -and -not $nativeOverride.RepoCoreExists) {
        Write-Warning "-PreferRepoNative was specified, but '$($nativeOverride.CoreFileName)' was not found under '$PcaiRoot\bin'. External env override remains active (PCAI_NATIVE_DIR='$($nativeOverride.EnvNativeDir)', PCAI_CORE_LIB_PATH='$($nativeOverride.EnvCoreLibPath)')."
    } else {
        Write-Warning "External native library override redirects resolution outside RepoRoot '$PcaiRoot' (PCAI_NATIVE_DIR='$($nativeOverride.EnvNativeDir)', PCAI_CORE_LIB_PATH='$($nativeOverride.EnvCoreLibPath)'). Pass -PreferRepoNative to benchmark the checkout's bin/ artifact."
    }
}

$savedCoreLibOverride = [System.Environment]::GetEnvironmentVariable('PCAI_CORE_LIB_PATH', 'Process')
$savedNativeDirOverride = [System.Environment]::GetEnvironmentVariable('PCAI_NATIVE_DIR', 'Process')

try {
    if ($nativeOverride.ShouldOverride) {
        [System.Environment]::SetEnvironmentVariable('PCAI_CORE_LIB_PATH', $nativeOverride.TargetCorePath, 'Process')
        [System.Environment]::SetEnvironmentVariable('PCAI_NATIVE_DIR', [NullString]::Value, 'Process')
    }

$moduleImports = @(
    Join-Path $PcaiRoot 'Modules\PC-AI.Common\PC-AI.Common.psm1'
    Join-Path $PcaiRoot 'Modules\PC-AI.Acceleration\PC-AI.Acceleration.psd1'
    Join-Path $PcaiRoot 'Modules\PC-AI.CLI\PC-AI.CLI.psd1'
)
$script:ImportedModules = @{}
foreach ($modulePath in $moduleImports) {
    $importedModule = Import-Module $modulePath -Force -PassThru
    $script:ImportedModules[$importedModule.Name] = $importedModule
}
$script:CommonModule = $script:ImportedModules['PC-AI.Common']
$script:AccelerationModule = $script:ImportedModules['PC-AI.Acceleration']
$script:CliModule = $script:ImportedModules['PC-AI.CLI']

$config = Get-Content -Path $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
$defaults = $config.defaults
$suiteName = if ($Suite) { $Suite } elseif ($config.defaultSuite) { [string]$config.defaultSuite } else { 'default' }
$selectedIds = if ($CaseId) {
    @($CaseId)
} else {
    $suiteValue = $config.suites.PSObject.Properties[$suiteName]
    if (-not $suiteValue) {
        throw "Unknown benchmark suite: $suiteName"
    }
    @($suiteValue.Value)
}

$caseLookup = @{}
foreach ($case in @($config.cases)) {
    $caseLookup[$case.id] = $case
}

$selectedCases = foreach ($id in $selectedIds) {
    if (-not $caseLookup.ContainsKey($id)) {
        throw "Unknown benchmark case: $id"
    }
    $caseLookup[$id]
}

$reportRootBase = if ($OutputRoot) {
    $OutputRoot
} else {
    Join-Path $PcaiRoot ([string]$config.reportDirectory)
}
if (-not [System.IO.Path]::IsPathRooted($reportRootBase)) {
    $reportRootBase = Join-Path $PcaiRoot $reportRootBase
}
$reportRoot = Join-Path $reportRootBase $RunId
if (Test-Path -LiteralPath $reportRoot) { throw 'Benchmark run directory already exists' }
New-Item -ItemType Directory -Path $reportRoot -Force | Out-Null

$capabilities = $null
if (-not $SkipCapabilities) {
    $capabilitiesCommand = Get-ModuleFunctionCommand -Module $script:AccelerationModule -CommandName 'Get-PcaiCapabilities'
    $capabilities = & $capabilitiesCommand
    $capabilityJsonPath = Join-Path $reportRoot 'capabilities.json'
    $capabilities | ConvertTo-Json -Depth 8 | Set-Content -Path $capabilityJsonPath -Encoding UTF8
}
if (-not $capabilities) {
    $capabilities = [PSCustomObject]@{
        BackendCoverage = @()
    }
}

$toolCoverageJson = $null
$toolCoverageScript = Join-Path $PcaiRoot 'Tools\update-tool-coverage.ps1'
if (Test-Path $toolCoverageScript) {
    $toolCoverageJsonPath = Join-Path $PcaiRoot 'Reports\TOOL_SCHEMA_REPORT.json'
    if ($RefreshCoverage -or -not (Test-Path $toolCoverageJsonPath)) {
    & $toolCoverageScript -RepoRoot $PcaiRoot | Out-Null
    }
    if (Test-Path $toolCoverageJsonPath) {
        $toolCoverageJson = Get-Content -Path $toolCoverageJsonPath -Raw -Encoding UTF8 | ConvertFrom-Json
    }
}

$tokenSeed = 'The quick brown fox jumps over the lazy dog. '
$tokenRepeat = [int](Get-ConfigValue -Case ([pscustomobject]@{}) -Defaults $defaults -Name 'tokenSampleRepeat')
if ($tokenRepeat -le 0) { $tokenRepeat = 4000 }
$tokenSample = $tokenSeed * $tokenRepeat

$caseResults = [System.Collections.Generic.List[object]]::new()
if (-not $SkipPerformance) {
    foreach ($case in $selectedCases) {
        $caseResults.Add((Get-ToolingCaseBenchmarks -Case $case -Defaults $defaults -RepoRoot $PcaiRoot -Capabilities $capabilities -TokenSample $tokenSample))
    }
}

$benchmarkRows = foreach ($caseResult in $caseResults) {
    $baseline = @($caseResult.Results | Where-Object Backend -eq 'powershell' | Select-Object -First 1)
    $baselineMean = if ($baseline.Count -gt 0) { [double]$baseline[0].MeanMs } else { $null }
    foreach ($row in @($caseResult.Results)) {
        [PSCustomObject]@{
            CaseId             = $caseResult.Case.id
            Name               = $caseResult.Case.name
            Category           = $caseResult.Case.category
            Path               = $caseResult.Path
            Backend            = $row.Backend
            MeanMs             = $row.MeanMs
            MedianMs           = $row.MedianMs
            StdDevMs           = $row.StdDevMs
            MinMs              = $row.MinMs
            MaxMs              = $row.MaxMs
            Iterations         = $row.Iterations
            Tool               = $row.Tool
            # Timing alone does not establish equivalent output across backends.
            SpeedupVsBaseline  = $null
            EquivalenceVerified = (Test-BenchmarkCaseEquivalence -CaseResult $caseResult)
            CoverageState      = if ($caseResult.Coverage) { $caseResult.Coverage.CoverageState } else { 'PowerShellOnly' }
            WorkingSetDeltaMeanBytes = $row.WorkingSetDeltaMeanBytes
            WorkingSetDeltaMaxBytes  = $row.WorkingSetDeltaMaxBytes
            PrivateMemoryDeltaMeanBytes = $row.PrivateMemoryDeltaMeanBytes
            PrivateMemoryDeltaMaxBytes  = $row.PrivateMemoryDeltaMaxBytes
            ManagedMemoryDeltaMeanBytes = $row.ManagedMemoryDeltaMeanBytes
            ManagedMemoryDeltaMaxBytes  = $row.ManagedMemoryDeltaMaxBytes
            ManagedAllocatedMeanBytes = $row.ManagedAllocatedMeanBytes
            ManagedAllocatedMaxBytes  = $row.ManagedAllocatedMaxBytes
        }
    }
}

foreach ($id in $(if (-not $SkipPerformance) { $selectedIds })) {
    if (@($benchmarkRows | Where-Object CaseId -eq $id).Count -eq 0) { throw "No successful measurement for selected case: $id" }
}
$nativeStatus = $null
try {
    if (Get-Command -Name 'Get-ModuleFunctionCommand' -ErrorAction SilentlyContinue) {
        $nativeStatusCommand = Get-ModuleFunctionCommand -Module $script:AccelerationModule -CommandName 'Get-PcaiNativeStatus'
        if ($nativeStatusCommand) {
            $nativeStatus = & $nativeStatusCommand
        }
    }
} catch {
    $nativeStatus = $null
}
$nativeAdmitted = [bool](
    $nativeStatus -and
    $nativeStatus.PSObject.Properties['Available'] -and $nativeStatus.Available -and
    $nativeStatus.PSObject.Properties['CoreAvailable'] -and $nativeStatus.CoreAvailable
)
$nativeProvenance = [PSCustomObject]@{
    PreferRepoNative        = [bool]$PreferRepoNative
    Admitted                = $nativeAdmitted
    CoreLibraryPath         = if ($nativeAdmitted -and $nativeStatus.PSObject.Properties['CoreLibraryPath']) { $nativeStatus.CoreLibraryPath } else { $null }
    WrapperPath             = if ($nativeAdmitted -and $nativeStatus.PSObject.Properties['WrapperPath']) { $nativeStatus.WrapperPath } else { $null }
    ArtifactHash            = if ($nativeAdmitted -and $nativeStatus.PSObject.Properties['ArtifactHash']) { $nativeStatus.ArtifactHash } else { $null }
    RedirectedOutsideRepo   = $nativeOverride.RedirectedOutsideRepo
    EffectiveEnvNativeDir   = [System.Environment]::GetEnvironmentVariable('PCAI_NATIVE_DIR', 'Process')
    EffectiveEnvCoreLibPath = [System.Environment]::GetEnvironmentVariable('PCAI_CORE_LIB_PATH', 'Process')
}

$sourceHead = (& git -C $PcaiRoot rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Cannot bind benchmark to source commit' }
$summary = [PSCustomObject]@{
    SchemaVersion    = 2
    RunId            = $RunId
    GitHead          = $sourceHead
    ConfigSha256     = (Get-FileHash -LiteralPath $ConfigPath -Algorithm SHA256).Hash
    RunnerSha256     = (Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash
    SourceQualification = 'Commit-labelled; dirty sources and loaded native artifacts not qualified'
    NativeProvenance = $nativeProvenance
    Machine          = [Environment]::MachineName
    HostOS           = [Runtime.InteropServices.RuntimeInformation]::OSDescription
    Architecture     = [Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture.ToString()
    MeasurementsComplete = (-not $SkipPerformance)
    OutputEquivalenceValidated = (@($benchmarkRows).Count -gt 0 -and @($benchmarkRows | Where-Object { -not $_.EquivalenceVerified }).Count -eq 0)
    Generated        = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss')
    RepoRoot         = $PcaiRoot
    ConfigPath       = $ConfigPath
    Suite            = $suiteName
    SelectedCases    = @($selectedCases | ForEach-Object { $_.id })
    BenchmarkCount   = @($benchmarkRows).Count
    Reports          = [PSCustomObject]@{
        Root       = $reportRoot
        Json       = (Join-Path $reportRoot 'tooling-benchmark-report.json')
        Markdown   = (Join-Path $reportRoot 'tooling-benchmark-report.md')
    }
    Capabilities     = $capabilities
    ToolSchemaReport = $toolCoverageJson
    Results          = @($benchmarkRows)
}

$summary.Reports.Json = $summary.Reports.Json
$summary | ConvertTo-Json -Depth 10 | Set-Content -Path $summary.Reports.Json -Encoding UTF8

$md = [System.Text.StringBuilder]::new()
$null = $md.AppendLine('# PC_AI Tooling Benchmark Report')
$null = $md.AppendLine()
$null = $md.AppendLine(('Generated: {0}' -f $summary.Generated))
$null = $md.AppendLine(('Suite: {0}' -f $summary.Suite))
$null = $md.AppendLine(('RepoRoot: `{0}`' -f $summary.RepoRoot))
if ($nativeProvenance.CoreLibraryPath) {
    $null = $md.AppendLine(('NativeCoreLib: `{0}`' -f $nativeProvenance.CoreLibraryPath))
}
$null = $md.AppendLine()

if ($capabilities) {
    $null = $md.AppendLine('## Backend Coverage')
    $null = $md.AppendLine()
    $null = $md.AppendLine('| Operation | Coverage | Preferred | Gap |')
    $null = $md.AppendLine('| --- | --- | --- | --- |')
    foreach ($coverageRow in @($capabilities.BackendCoverage)) {
        $gap = if ([string]::IsNullOrWhiteSpace([string]$coverageRow.Gap)) { '' } else { [string]$coverageRow.Gap }
        $null = $md.AppendLine(('| {0} | {1} | {2} | {3} |' -f $coverageRow.Operation, $coverageRow.CoverageState, $coverageRow.PreferredBackend, $gap))
    }
    $null = $md.AppendLine()
}

if ($toolCoverageJson) {
    $null = $md.AppendLine('## Tool Schema Coverage')
    $null = $md.AppendLine()
    $null = $md.AppendLine("- Tool schema count: $($toolCoverageJson.ToolSchemaCount)")
    $null = $md.AppendLine("- Tool mapping count: $($toolCoverageJson.ToolMappingCount)")
    $null = $md.AppendLine("- Backend coverage rows: $($toolCoverageJson.BackendCoverageCount)")
    $null = $md.AppendLine()
}

$null = $md.AppendLine('## Performance Results')
$null = $md.AppendLine()
$null = $md.AppendLine('| Case | Backend | Mean ms | Median ms | StdDev ms | WS delta KB | Private delta KB | Managed delta KB | Managed alloc KB | Speedup vs PS | Coverage |')
$null = $md.AppendLine('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |')
foreach ($row in @($benchmarkRows | Sort-Object CaseId, MeanMs)) {
    $speedup = if ($null -ne $row.SpeedupVsBaseline) { $row.SpeedupVsBaseline } else { '' }
    $workingSetKb = if ($null -ne $row.WorkingSetDeltaMeanBytes) { [Math]::Round(([double]$row.WorkingSetDeltaMeanBytes / 1KB), 2) } else { '' }
    $privateKb = if ($null -ne $row.PrivateMemoryDeltaMeanBytes) { [Math]::Round(([double]$row.PrivateMemoryDeltaMeanBytes / 1KB), 2) } else { '' }
    $managedKb = if ($null -ne $row.ManagedMemoryDeltaMeanBytes) { [Math]::Round(([double]$row.ManagedMemoryDeltaMeanBytes / 1KB), 2) } else { '' }
    $managedAllocatedKb = if ($null -ne $row.ManagedAllocatedMeanBytes) { [Math]::Round(([double]$row.ManagedAllocatedMeanBytes / 1KB), 2) } else { '' }
    $null = $md.AppendLine(('| {0} | {1} | {2} | {3} | {4} | {5} | {6} | {7} | {8} | {9} | {10} |' -f $row.CaseId, $row.Backend, $row.MeanMs, $row.MedianMs, $row.StdDevMs, $workingSetKb, $privateKb, $managedKb, $managedAllocatedKb, $speedup, $row.CoverageState))
}
$md.ToString() | Set-Content -Path $summary.Reports.Markdown -Encoding UTF8

$resultObject = [PSCustomObject]@{
    ReportRoot     = $reportRoot
    JsonReportPath = $summary.Reports.Json
    MarkdownPath   = $summary.Reports.Markdown
    Summary        = $summary
}

if ($PassThru) {
    $resultObject
} else {
    $resultObject | Select-Object ReportRoot, JsonReportPath, MarkdownPath
}
} finally {
    if ($nativeOverride.ShouldOverride) {
        if ([string]::IsNullOrEmpty($savedCoreLibOverride)) {
            [System.Environment]::SetEnvironmentVariable('PCAI_CORE_LIB_PATH', [NullString]::Value, 'Process')
        } else {
            [System.Environment]::SetEnvironmentVariable('PCAI_CORE_LIB_PATH', $savedCoreLibOverride, 'Process')
        }
        if ([string]::IsNullOrEmpty($savedNativeDirOverride)) {
            [System.Environment]::SetEnvironmentVariable('PCAI_NATIVE_DIR', [NullString]::Value, 'Process')
        } else {
            [System.Environment]::SetEnvironmentVariable('PCAI_NATIVE_DIR', $savedNativeDirOverride, 'Process')
        }
    }
}
