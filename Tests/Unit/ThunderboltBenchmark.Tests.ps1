#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $script:BenchmarkScript = Join-Path $script:RepoRoot 'Tests/Benchmarks/Measure-PcaiThunderboltNetworking.ps1'
    . $script:BenchmarkScript
}

Describe 'Measure-PcaiThunderboltNetworking' -Tag 'Unit', 'Benchmarks', 'Portable' {
    It 'does not invoke legacy powershell.exe subprocesses in its AST' {
        $tokens = $null
        $errors = $null
        $ast = [System.Management.Automation.Language.Parser]::ParseFile(
            $script:BenchmarkScript,
            [ref]$tokens,
            [ref]$errors
        )
        $errors | Should -BeNullOrEmpty

        $legacyCalls = $ast.FindAll({
            param($node)
            $node -is [System.Management.Automation.Language.CommandAst] -and
            $node.GetCommandName() -match '^(powershell|powershell\.exe)$'
        }, $true)
        @($legacyCalls).Count | Should -Be 0
    }

    It 'computes latency summary stats for odd, even, and empty sample sets' {
        Get-PcaiLatencyStats -SamplesMs @() | Should -BeNullOrEmpty

        $odd = Get-PcaiLatencyStats -SamplesMs @(30.0, 10.0, 20.0)
        $odd.count | Should -Be 3
        $odd.minMs | Should -Be 10.0
        $odd.medianMs | Should -Be 20.0
        $odd.meanMs | Should -Be 20.0
        $odd.maxMs | Should -Be 30.0

        $even = Get-PcaiLatencyStats -SamplesMs @(40.0, 10.0, 30.0, 20.0)
        $even.count | Should -Be 4
        $even.medianMs | Should -Be 25.0
        $even.meanMs | Should -Be 25.0
    }

    It 'emits standardized schema with speedup math and preserves legacy top-level keys' {
        $measurements = @(
            [pscustomobject]@{ iteration = 1; durationMs = 150.0 },
            [pscustomobject]@{ iteration = 2; durationMs = 160.0 },
            [pscustomobject]@{ iteration = 3; durationMs = 140.0 }
        )
        $nativeBench = [pscustomobject]@{
            Pipelines = @(
                [pscustomobject]@{
                    PipelineName    = 'Pipeline1_NativeKernelFfi'
                    Iterations      = 3
                    MinLatencyUs    = 13000
                    MedianLatencyUs = 15000
                    MeanLatencyUs   = 15000
                    P95LatencyUs    = 17000
                    MaxLatencyUs    = 17000
                    ItemsDiscovered = 4
                },
                [pscustomobject]@{
                    PipelineName    = 'Pipeline2_AsyncMultiplexedHandshake'
                    Iterations      = 3
                    MinLatencyUs    = 50000
                    MedianLatencyUs = 60000
                    MeanLatencyUs   = 58000
                    P95LatencyUs    = 65000
                    MaxLatencyUs    = 65000
                    ItemsDiscovered = 2
                }
            )
        }
        $rdma = [pscustomobject]@{ state = 'BlockedPrerequisite'; build = '26320.10270' }

        $report = New-PcaiThunderboltAssessmentReport `
            -Alias 'Ethernet 7' `
            -Iterations 3 `
            -CimStatus 'Ok' `
            -Measurements $measurements `
            -NativeStatus 'Ok' `
            -NativeBinaryPath 'C:/example/pcai-tb.exe' `
            -NativeStatusWallMs 15.2 `
            -NativeBenchmark $nativeBench `
            -RdmaPreflight $rdma

        $report.schemaVersion | Should -Be 'pcai.thunderbolt-network-assessment/v1'
        $report.interfaceAlias | Should -Be 'Ethernet 7'
        $report.iterations | Should -Be 3
        @($report.measurements).Count | Should -Be 3
        $report.timestampUtc | Should -Not -BeNullOrEmpty
        $report.cimSummary.status | Should -Be 'Ok'
        $report.cimSummary.stats.medianMs | Should -Be 150.0
        $report.nativeSummary.status | Should -Be 'Ok'
        $report.nativeSummary.pipeline1KernelFfi.medianMs | Should -Be 15.0
        $report.nativeSummary.pipeline2AsyncHandshake.medianMs | Should -Be 60.0
        $report.nativeSummary.kernelFfiSpeedupVsCimMedianX | Should -Be 10.0
        $report.rdmaPreflight.state | Should -Be 'BlockedPrerequisite'
    }

    It 'handles missing USB4 adapters safely without throwing' {
        $report = New-PcaiThunderboltAssessmentReport `
            -Alias $null `
            -Iterations 3 `
            -CimStatus 'NoUsb4AdapterFound' `
            -Measurements @() `
            -NativeStatus 'BinaryNotFound'

        $report.schemaVersion | Should -Be 'pcai.thunderbolt-network-assessment/v1'
        @($report.measurements).Count | Should -Be 0
        $report.cimSummary.status | Should -Be 'NoUsb4AdapterFound'
        $report.cimSummary.stats | Should -BeNullOrEmpty
        $report.nativeSummary.status | Should -Be 'BinaryNotFound'
        $report.nativeSummary.kernelFfiSpeedupVsCimMedianX | Should -BeNullOrEmpty
    }

    It 'throws on invalid explicit -PcaiTbPath' {
        { Resolve-PcaiTbBinary -ExplicitPath (Join-Path $TestDrive 'missing-pcai-tb.exe') -RepoRoot $TestDrive } |
            Should -Throw '*does not exist*'
    }
}
