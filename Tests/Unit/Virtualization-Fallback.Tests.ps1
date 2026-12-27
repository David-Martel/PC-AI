#Requires -Version 5.1

BeforeAll {
    # The helper removes every module an earlier file left loaded first; see its header.
    . (Join-Path $PSScriptRoot '..\Helpers\Import-PcaiTestModule.ps1')
    $null = Import-PcaiTestModule -Name 'PC-AI.Virtualization'
}

AfterAll {
    # This file used to leave PC-AI.Virtualization loaded for every later file.
    Remove-PcaiTestModule
}

Describe 'Virtualization external script fallback' -Tag 'Unit', 'Virtualization', 'Portable' {
    Context 'Invoke-WSLDockerHealthCheck fallback' {
        It 'falls back to Get-WSLEnvironmentHealth when script missing' {
            Mock -CommandName Get-WSLEnvironmentHealth -ModuleName PC-AI.Virtualization -MockWith { @{ Status = 'OK' } }
            $result = Invoke-WSLDockerHealthCheck -ScriptPath (Join-Path $env:TEMP 'missing-wsl-docker.ps1')

            $result.Fallback | Should -BeTrue
            $result.FallbackMode | Should -Be 'Get-WSLEnvironmentHealth'
            $result.ExitCode | Should -Be 0
        }
    }

    Context 'Invoke-WSLNetworkToolkit fallback' {
        # Protects: callers that request a configuration change or networking-mode test.
        # Detects: a health check reported as success or a partial repair when the script is missing.
        # Needs: an empty TestDrive and module-scoped mocks. No WSL instance or administrator rights.
        # Breadcrumb: Modules/PC-AI.Virtualization/Public/Invoke-WSLNetworkToolkit.ps1, unsupported flags.
        It 'refuses <Reason> before dispatching any fallback' -ForEach @(
            @{ Reason = 'ApplyConfig'; Options = @{ ApplyConfig = $true }; Missing = @('ApplyConfig') }
            @{ Reason = 'TestNetworkingMode'; Options = @{ TestNetworkingMode = $true }; Missing = @('TestNetworkingMode') }
            @{
                Reason = 'a mixed repair and configuration request'
                Options = @{ Mode = 'repair'; ApplyConfig = $true; NetworkingMode = 'nat' }
                Missing = @('ApplyConfig', 'NetworkingMode=nat')
            }
            @{ Reason = 'a reset with a full repair'; Options = @{ Full = $true; ResetWinsock = $true }; Missing = @('ResetWinsock') }
        ) {
            Mock -CommandName Get-WSLEnvironmentHealth -ModuleName PC-AI.Virtualization -MockWith { @{ Status = 'OK' } }
            Mock -CommandName Repair-WSLNetworking -ModuleName PC-AI.Virtualization -MockWith { @{ Status = 'Repaired' } }
            $path = Join-Path $TestDrive 'absent-toolkit.ps1'
            $result = Invoke-WSLNetworkToolkit -ScriptPath $path @Options

            $result.Success | Should -BeFalse
            $result.ExitCode | Should -Be 1
            $result.Fallback | Should -BeTrue
            $result.FallbackMode | Should -Be 'Unsupported'
            $result.Output | Should -Match ([regex]::Escape($path))
            @($result.Unsupported).Count | Should -Be $Missing.Count
            foreach ($flag in $Missing) {
                $result.Unsupported | Should -Contain $flag
                $result.Output | Should -Match ([regex]::Escape($flag))
            }
            Should -Invoke Get-WSLEnvironmentHealth -ModuleName PC-AI.Virtualization -Exactly -Times 0
            Should -Invoke Repair-WSLNetworking -ModuleName PC-AI.Virtualization -Exactly -Times 0
        }

        # Protects: ordinary diagnostics when the external recovery script is absent.
        # Detects: blanket rejection or a fabricated success that bypasses the health function.
        # Needs: TestDrive and a synthetic health result.
        # Breadcrumb: Modules/PC-AI.Virtualization/Public/Invoke-WSLNetworkToolkit.ps1, check fallback.
        It 'uses health fallback for check mode' {
            Mock -CommandName Get-WSLEnvironmentHealth -ModuleName PC-AI.Virtualization -MockWith { @{ Status = 'OK' } }
            $result = Invoke-WSLNetworkToolkit -ScriptPath (Join-Path $TestDrive 'missing-wsl-net.ps1') -Mode check

            $result.Success | Should -BeTrue
            $result.ExitCode | Should -Be 0
            Should -Invoke Get-WSLEnvironmentHealth -ModuleName PC-AI.Virtualization -Exactly -Times 1
            $result.Fallback | Should -BeTrue
            $result.FallbackMode | Should -Be 'Get-WSLEnvironmentHealth'
            $result.RequestedFlags | Should -Contain 'Check'
        }

        # Protects: ordinary repair dispatch when the external recovery script is absent.
        # Detects: rejecting supported options or substituting a health check.
        # Needs: TestDrive and a synthetic repair result.
        # Breadcrumb: Modules/PC-AI.Virtualization/Public/Invoke-WSLNetworkToolkit.ps1, repair fallback.
        It 'uses repair fallback for repair mode' {
            Mock -CommandName Repair-WSLNetworking -ModuleName PC-AI.Virtualization -MockWith { @{ Status = 'Repaired' } }
            $result = Invoke-WSLNetworkToolkit -ScriptPath (Join-Path $TestDrive 'missing-wsl-net.ps1') -Mode repair

            $result.Success | Should -BeTrue
            $result.ExitCode | Should -Be 0
            Should -Invoke Repair-WSLNetworking -ModuleName PC-AI.Virtualization -Exactly -Times 1
            $result.Fallback | Should -BeTrue
            $result.FallbackMode | Should -Be 'Repair-WSLNetworking'
            $result.RequestedFlags | Should -Contain 'Repair'
        }
    }
}
