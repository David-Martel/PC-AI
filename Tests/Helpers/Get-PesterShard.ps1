<#
.SYNOPSIS
    Splits a list of Pester test files into parts of similar length, so CI can run the parts at the same time.
.DESCRIPTION
    Why this exists: the hosted Windows Pester job ran 177 files one after another and took about 21 minutes, three
    times longer than any other job in .github/workflows/ci.yml. The job now runs as a matrix, and each matrix job asks
    this function for its part.

    Every file lands in exactly one part, whatever the timings say: a file with no recorded time gets a default. Stale
    timings only make the parts uneven. Tests/Unit/PesterShard.Tests.ps1 checks both.
#>

# Seconds per file on windows-latest, from run 51516866789 (2026-12-24). Only files of 10 s or more are listed. Update
# them when one part takes much longer than the others.
$script:PesterShardSeconds = @{
    'TestAssessment.Tests.ps1'               = 171
    'PcaiToolingHealth.Tests.ps1'            = 88
    'Build-DtmTaskRun.Tests.ps1'             = 60
    'GetMachineSecret.Tests.ps1'             = 58
    'CloudMountGate.Tests.ps1'               = 52
    'CrashTelemetry.Tests.ps1'               = 50
    'GitOpsMonitors.Tests.ps1'               = 43
    'StaleArtifactSweep.Tests.ps1'           = 38
    'SecretBackendCustody.Tests.ps1'         = 31
    'DocAccuracy.Tests.ps1'                  = 29
    'PC-AI.Reliability.Tests.ps1'            = 27
    'DocumentationPipeline.Tests.ps1'        = 23
    'PcaiLinkHealth.Tests.ps1'               = 21
    'PC-AI.Drivers.Tests.ps1'                = 18
    'EvaluationSuiteType.Tests.ps1'          = 18
    'CloudCacheRepairIdentity.Tests.ps1'     = 18
    'ThunderboltLinuxPeer.Tests.ps1'         = 17
    'LLM-ErrorHandling.Tests.ps1'            = 15
    'PerformanceConsumerContracts.Tests.ps1' = 14
    'LinuxPesterExecution.Tests.ps1'         = 14
    'CloudClientGate.Tests.ps1'              = 14
    'Register-SharedMcpServiceTask.Tests.ps1' = 13
    'PC-AI.Virtualization.Tests.ps1'         = 13
    'RepairNucUsb4Storage.Tests.ps1'         = 11
    'PcaiAddressPlanes.Tests.ps1'            = 11
    'PC-AI.Network.Tests.ps1'                = 11
    'MachinePath.Tests.ps1'                  = 11
    'LlamaDeviceBenchmark.Tests.ps1'         = 11
    'Invoke-RustProfile.Tests.ps1'           = 11
    'PC-AI.LLM.Tests.ps1'                    = 10
    'ArchiveSourceCustody.Tests.ps1'         = 10
}
$script:PesterShardDefaultSeconds = 2

function Get-PesterShard {
    <#
    .SYNOPSIS
        Returns the test files of one part.
    .PARAMETER Path
        Test files, or folders to search for *.Tests.ps1. The same values Pester's Run.Path takes.
    .PARAMETER Shard
        Which part to return, from 1 to Count.
    .PARAMETER Count
        How many parts there are.
    .OUTPUTS
        System.String. Full paths, in the order Pester would run them from Path.
    #>
    [CmdletBinding()]
    [OutputType([string])]
    param(
        [Parameter(Mandatory)][string[]]$Path,
        [Parameter(Mandatory)][ValidateRange(1, 64)][int]$Shard,
        [Parameter(Mandatory)][ValidateRange(1, 64)][int]$Count
    )

    if ($Shard -gt $Count) { throw "Part $Shard does not exist: there are only $Count." }

    $files = foreach ($entry in $Path) {
        $item = Get-Item -LiteralPath $entry -ErrorAction Stop
        if ($item.PSIsContainer) { (Get-ChildItem -LiteralPath $item.FullName -Recurse -File -Filter '*.Tests.ps1').FullName }
        else { $item.FullName }
    }

    # Pester runs files in the order given, and some tests depend on what ran before them, so each part keeps the order
    # of the whole run. Windows paths ignore case, so two spellings of one file count once.
    $seen = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    $order = @($files | Where-Object { $seen.Add($_) })

    # Longest first, each to the part with the least work so far. Ties go by name, so every matrix job, computing this on
    # its own machine, reaches the same answer.
    $weighted = $order | ForEach-Object {
        $known = $script:PesterShardSeconds[(Split-Path $_ -Leaf)]
        [pscustomobject]@{ File = $_; Seconds = if ($known) { $known } else { $script:PesterShardDefaultSeconds } }
    } | Sort-Object @{ Expression = 'Seconds'; Descending = $true }, File

    $load = [int[]]::new($Count)
    $mine = foreach ($test in $weighted) {
        $target = [Array]::IndexOf($load, ($load | Measure-Object -Minimum).Minimum -as [int])
        $load[$target] += $test.Seconds
        if ($target -eq $Shard - 1) { $test.File }
    }
    if (-not $mine) { throw "Part $Shard of $Count has no test files, so it would pass without testing anything." }
    $order | Where-Object { $_ -in $mine }
}
