<#
.SYNOPSIS
    Unit tests for Get-UnifiedHardwareReportJson.
#>

BeforeAll {
    $ModulePath = Join-Path $PSScriptRoot '..\..\Modules\PC-AI.Acceleration\PC-AI.Acceleration.psd1'
    # Evict any copy already loaded by an earlier suite before importing.
    # `Import-Module -Force` re-imports, but it does NOT remove a copy that
    # was loaded from a different path, so two modules of the same name can
    # coexist. Pester then refuses to mock into either -- "Multiple script or
    # manifest modules named 'X' are currently loaded" -- and every mocked
    # call falls through to the real cmdlet. That is why these files pass in
    # isolation and fail in a full run.
    Get-Module 'PC-AI.Acceleration' -All | Remove-Module -Force -ErrorAction SilentlyContinue
    Import-Module $ModulePath -Force -ErrorAction Stop
}

Describe "Get-UnifiedHardwareReportJson" -Tag 'Unit', 'Acceleration', 'Fast', 'Portable' {
    Context "When native diagnostics are unavailable" {
        BeforeEach {
            Mock Test-PcaiNativeAvailable { $false } -ModuleName PC-AI.Acceleration
        }

        It "returns fallback object with error metadata" {
            $result = Get-UnifiedHardwareReportJson -Verbosity Normal
            $result.Error | Should -Be "Native diagnostics unavailable"
            $result.Timestamp | Should -Not -BeNullOrEmpty
        }
    }

    Context "When native diagnostics are available" {
        BeforeEach {
            Mock Test-PcaiNativeAvailable { $true } -ModuleName PC-AI.Acceleration
            Mock Invoke-PcaiNativeUnifiedHardwareReport {
                '{"system":{"hostname":"pc-ai-dev"}}'
            } -ModuleName PC-AI.Acceleration
            Mock Invoke-PcaiNativeEstimateTokens { [uint64]42 } -ModuleName PC-AI.Acceleration
        }

        It "returns parsed report and token estimate" {
            $result = Get-UnifiedHardwareReportJson -Verbosity Full

            $result.system.hostname | Should -Be 'pc-ai-dev'
            $result.TokenEstimate | Should -Be 42

            Should -Invoke Invoke-PcaiNativeUnifiedHardwareReport -ModuleName PC-AI.Acceleration -ParameterFilter {
                $Verbosity -eq 'Full'
            }
            Should -Invoke Invoke-PcaiNativeEstimateTokens -ModuleName PC-AI.Acceleration -Times 1
        }
    }

    Context "When native report generation throws" {
        BeforeEach {
            Mock Test-PcaiNativeAvailable { $true } -ModuleName PC-AI.Acceleration
            Mock Invoke-PcaiNativeUnifiedHardwareReport { throw "native failure" } -ModuleName PC-AI.Acceleration
            Mock Write-Error {} -ModuleName PC-AI.Acceleration
        }

        It "returns null and reports an error" {
            $result = Get-UnifiedHardwareReportJson -Verbosity Normal -ErrorAction SilentlyContinue
            $result | Should -BeNullOrEmpty
            Should -Invoke Write-Error -ModuleName PC-AI.Acceleration -Times 1
        }
    }
}

Describe "PC-AI.Acceleration single-parse import contract" -Tag 'Unit', 'Acceleration', 'Fast', 'Portable' {
    It "exports all public functions and caches ModuleRoot" {
        $mod = Get-Module 'PC-AI.Acceleration'
        $mod | Should -Not -BeNullOrEmpty
        $expectedRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\Modules\PC-AI.Acceleration')).Path
        (& $mod { $script:ModuleRoot }) | Should -BeExactly $expectedRoot
        $exported = @($mod.ExportedFunctions.Keys)
        $exported.Count | Should -Be 27
        foreach ($fn in @('Find-FilesFast', 'Search-ContentFast', 'Get-PcaiCapabilities', 'New-ProcessLassoOverlay', 'Measure-CommandPerformance')) {
            $exported | Should -Contain $fn
        }
    }

    It "resolves Get-PcaiPerfToolPath both inside the module and when dot-sourced standalone" {
        $mod = Get-Module 'PC-AI.Acceleration'
        { & $mod { Get-PcaiPerfToolPath } } | Should -Not -Throw

        $helperPath = Join-Path $PSScriptRoot '..\..\Modules\PC-AI.Acceleration\Private\Get-PcaiPerfToolPath.ps1'
        {
            function Get-RustToolPath { param([string]$ToolName) return $null }
            . $helperPath
            $null = Get-PcaiPerfToolPath
        } | Should -Not -Throw
    }
}

Describe 'Get-ProcessesFast acceleration routing' -Tag 'Unit', 'Acceleration', 'Fast', 'Portable' {
    It 'defaults to pcai-perf CLI when PCAI_PREFER_RUST_CLI is unset or empty' {
        $saved = $env:PCAI_PREFER_RUST_CLI
        try {
            Remove-Item Env:PCAI_PREFER_RUST_CLI -ErrorAction SilentlyContinue
            Mock Get-PcaiPerfToolPath { 'C:\fake\pcai-perf.exe' } -ModuleName PC-AI.Acceleration
            Mock Get-ProcessesWithPcaiPerf {
                @([pscustomobject]@{ Pid = 42; Name = 'pwsh.exe'; Cpu = 1.5; MemoryMb = 128 })
            } -ModuleName PC-AI.Acceleration
            Mock Get-ProcessesParallel { throw 'Unexpected fallback to Get-ProcessesParallel' } -ModuleName PC-AI.Acceleration

            $rows = @(Get-ProcessesFast -Top 5 -SortBy cpu)
            $rows.Count | Should -Be 1
            $rows[0].Name | Should -BeExactly 'pwsh.exe'
            Should -Invoke Get-ProcessesWithPcaiPerf -ModuleName PC-AI.Acceleration -Times 1 -ParameterFilter {
                $Top -eq 5 -and $SortBy -eq 'cpu' -and $ToolPath -eq 'C:\fake\pcai-perf.exe'
            }
        } finally {
            if ($null -eq $saved) {
                Remove-Item Env:PCAI_PREFER_RUST_CLI -ErrorAction SilentlyContinue
            } else {
                $env:PCAI_PREFER_RUST_CLI = $saved
            }
        }
    }

    It 'bypasses pcai-perf CLI when PCAI_PREFER_RUST_CLI is set to 0' {
        $saved = $env:PCAI_PREFER_RUST_CLI
        try {
            $env:PCAI_PREFER_RUST_CLI = '0'
            Mock Get-PcaiPerfToolPath { 'C:\fake\pcai-perf.exe' } -ModuleName PC-AI.Acceleration
            Mock Get-ProcessesWithPcaiPerf { throw 'Should not invoke pcai-perf when PCAI_PREFER_RUST_CLI=0' } -ModuleName PC-AI.Acceleration
            Mock Initialize-PcaiNative { $false } -ModuleName PC-AI.Acceleration
            Mock Get-ProcessesWithNative {
                @([pscustomobject]@{ Pid = 77; Name = 'native.exe'; Cpu = 2.0; MemoryMb = 64 })
            } -ModuleName PC-AI.Acceleration
            Mock Get-ProcessesParallel {
                @([pscustomobject]@{ Pid = 99; Name = 'parallel.exe'; Cpu = 0.5; MemoryMb = 32 })
            } -ModuleName PC-AI.Acceleration

            $rows = @(Get-ProcessesFast -Top 5 -SortBy cpu)
            $rows.Count | Should -Be 1
            Should -Invoke Get-ProcessesWithPcaiPerf -ModuleName PC-AI.Acceleration -Times 0
        } finally {
            if ($null -eq $saved) {
                Remove-Item Env:PCAI_PREFER_RUST_CLI -ErrorAction SilentlyContinue
            } else {
                $env:PCAI_PREFER_RUST_CLI = $saved
            }
        }
    }
}
