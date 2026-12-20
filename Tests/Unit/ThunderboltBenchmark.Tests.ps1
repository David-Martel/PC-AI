#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $script:BenchmarkScript = Join-Path $script:RepoRoot 'Tests/Benchmarks/Measure-PcaiThunderboltNetworking.ps1'
    . $script:BenchmarkScript

    if (-not (Get-Command -Name 'Get-CimInstance' -ErrorAction SilentlyContinue)) {
        function global:Get-CimInstance {
            param(
                [string]$Namespace,
                [string]$ClassName,
                [string]$Filter
            )
            throw "Stub Get-CimInstance invoked without mock ($Namespace/$ClassName/$Filter)"
        }
        $script:DefinedCimStub = $true
    } else {
        $script:DefinedCimStub = $false
    }
}

AfterAll {
    if ($script:DefinedCimStub) {
        Remove-Item -Path 'Function:\global:Get-CimInstance' -ErrorAction SilentlyContinue
    }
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

    It 'escapes backslashes and single quotes for WQL string literals' {
        Format-PcaiWqlStringLiteral -Value 'Ethernet 7' | Should -BeExactly 'Ethernet 7'
        Format-PcaiWqlStringLiteral -Value "Bob's TB" | Should -BeExactly "Bob\'s TB"
        Format-PcaiWqlStringLiteral -Value 'A\B' | Should -BeExactly 'A\\B'
        Format-PcaiWqlStringLiteral -Value "inj\' OR 1=1" | Should -BeExactly "inj\\\' OR 1=1"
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

    It 'emits standardized schema without cross-workload speedup and preserves legacy top-level keys' {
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
        $report.nativeSummary.workloadParityVerified | Should -BeFalse
        $report.nativeSummary.kernelFfiSpeedupVsCimMedianX | Should -BeNullOrEmpty
        $report.rdmaPreflight.state | Should -Be 'BlockedPrerequisite'
    }

    It 'handles missing USB4 adapters safely in report builder without throwing' {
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
        $report.nativeSummary.workloadParityVerified | Should -BeFalse
        $report.nativeSummary.kernelFfiSpeedupVsCimMedianX | Should -BeNullOrEmpty
    }

    It 'selects an active USB4 adapter and filters neighbors with escaped WQL literals' {
        Mock Get-CimInstance -ParameterFilter { $ClassName -eq 'MSFT_NetAdapter' -and -not $Filter } {
            @(
                [pscustomobject]@{ Name = 'Ethernet 1'; InterfaceDescription = 'Realtek PCIe GbE'; InterfaceOperationalStatus = 1; InterfaceIndex = 5 },
                [pscustomobject]@{ Name = "Bob's\TB"; InterfaceDescription = 'USB4(TM) P2P Network Adapter'; InterfaceOperationalStatus = 1; InterfaceIndex = 77 }
            )
        }
        Mock Get-CimInstance -ParameterFilter { $ClassName -eq 'MSFT_NetAdapter' -and $Filter -eq "Name = 'Bob\'s\\TB'" } {
            [pscustomobject]@{
                Name                       = "Bob's\TB"
                InterfaceDescription       = 'USB4(TM) P2P Network Adapter'
                InterfaceOperationalStatus = 1
                PermanentAddress           = '00005E005301'
                TransmitLinkSpeed          = [uint64]20000000000
                InterfaceIndex             = 77
            }
        }
        Mock Get-CimInstance -ParameterFilter { $ClassName -eq 'MSFT_NetIPAddress' } {
            @([pscustomobject]@{ IPAddress = 'fe80::200:5eff:fe00:5301'; AddressFamily = 23; PrefixLength = 64 })
        }
        Mock Get-CimInstance -ParameterFilter { $ClassName -eq 'MSFT_NetNeighbor' } {
            @(
                [pscustomobject]@{ IPAddress = 'fe80::200:5eff:fe00:5302'; LinkLayerAddress = '00-00-5E-00-53-02'; State = 5 },
                [pscustomobject]@{ IPAddress = 'ff02::1'; LinkLayerAddress = '33-33-00-00-00-01'; State = 5 },
                [pscustomobject]@{ IPAddress = '192.0.2.1'; LinkLayerAddress = '00-00-00-00-00-00'; State = 5 }
            )
        }

        if ($IsWindows) {
            Get-PcaiThunderboltAdapterName | Should -BeExactly "Bob's\TB"
        } else {
            Get-PcaiThunderboltAdapterName | Should -BeNullOrEmpty
        }

        $sample = Get-PcaiThunderboltCimMeasurement -Alias "Bob's\TB" -Iteration 1
        $sample.localLink.ifIndex | Should -Be 77
        $sample.addressCount | Should -Be 1
        $sample.neighborCount | Should -Be 1
        Should -Invoke Get-CimInstance -Times 1 -ParameterFilter { $ClassName -eq 'MSFT_NetAdapter' -and $Filter -eq "Name = 'Bob\'s\\TB'" }
    }

    It 'fails closed when native benchmark is missing or no USB4 adapter is found, and allows empty only with -AllowEmpty' {
        $missingBin = Join-Path $TestDrive 'missing-pcai-tb.exe'
        {
            Invoke-PcaiThunderboltAssessment -Iterations 1 -SkipLegacy -PcaiTbPath $missingBin -RepoRoot $TestDrive
        } | Should -Throw '*does not exist*'

        Mock Resolve-PcaiTbBinary { $null }
        {
            Invoke-PcaiThunderboltAssessment -Iterations 1 -SkipLegacy -RepoRoot $TestDrive
        } | Should -Throw '*BinaryNotFound*'

        $allowedJson = Invoke-PcaiThunderboltAssessment -Iterations 1 -SkipLegacy -AllowEmpty -RepoRoot $TestDrive
        $allowedObj = $allowedJson | ConvertFrom-Json
        $allowedObj.schemaVersion | Should -Be 'pcai.thunderbolt-network-assessment/v1'
        $allowedObj.nativeSummary.status | Should -Be 'BinaryNotFound'

        if ($IsWindows) {
            Mock Get-PcaiThunderboltAdapterName { $null }
            {
                Invoke-PcaiThunderboltAssessment -Iterations 1 -SkipNative -RepoRoot $TestDrive
            } | Should -Throw '*NoUsb4AdapterFound*'
        }
    }

    It 'resolves relative -OutputPath against PowerShell PWD instead of Environment.CurrentDirectory' {
        $pwdDir = Join-Path $TestDrive 'ps-pwd'
        $envDir = Join-Path $TestDrive 'env-cwd'
        New-Item -ItemType Directory -Path $pwdDir, $envDir -Force | Out-Null

        $origPwd = (Get-Location).ProviderPath
        $origEnvCwd = [System.Environment]::CurrentDirectory
        try {
            Set-Location -LiteralPath $pwdDir
            [System.Environment]::CurrentDirectory = $envDir
            $null = Invoke-PcaiThunderboltAssessment -Iterations 1 -SkipLegacy -SkipNative -AllowEmpty -OutputPath 'nested/report.json' -RepoRoot $TestDrive

            Test-Path -LiteralPath (Join-Path $pwdDir 'nested/report.json') | Should -BeTrue
            Test-Path -LiteralPath (Join-Path $envDir 'nested/report.json') | Should -BeFalse
        } finally {
            [System.Environment]::CurrentDirectory = $origEnvCwd
            Set-Location -LiteralPath $origPwd
        }
    }

    It 'supports direct CLI invocation with -AllowEmpty and exits nonzero on missing explicit -PcaiTbPath' {
        $okOut = & pwsh -NoProfile -File $script:BenchmarkScript -Iterations 1 -SkipLegacy -SkipNative -AllowEmpty
        $LASTEXITCODE | Should -Be 0
        $parsed = ($okOut -join [Environment]::NewLine) | ConvertFrom-Json
        $parsed.schemaVersion | Should -Be 'pcai.thunderbolt-network-assessment/v1'

        $missingBin = Join-Path $TestDrive 'missing-pcai-tb.exe'
        $null = & pwsh -NoProfile -File $script:BenchmarkScript -Iterations 1 -SkipLegacy -PcaiTbPath $missingBin 2>$null
        $LASTEXITCODE | Should -Not -Be 0
    }

    It 'invokes Measure-PcaiThunderboltNetworking with -InterfaceAlias and -SkipNative in Invoke-PcaiToolingBenchmarks' {
        $runnerPath = Join-Path $script:RepoRoot 'Tests/Benchmarks/Invoke-PcaiToolingBenchmarks.ps1'
        $runnerText = Get-Content -LiteralPath $runnerPath -Raw -Encoding UTF8
        $runnerText | Should -Match "(?s)'thunderbolt-status'\s*\{[^}]*Measure-PcaiThunderboltNetworking\.ps1.*?-InterfaceAlias\s+\`$interfaceAlias\s+-SkipNative"
    }

    It 'throws on invalid explicit -PcaiTbPath' {
        { Resolve-PcaiTbBinary -ExplicitPath (Join-Path $TestDrive 'missing-pcai-tb.exe') -RepoRoot $TestDrive } |
            Should -Throw '*does not exist*'
    }
}
