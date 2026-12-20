# Unit tests for Private/Get-NvidiaDriverVersion.ps1 (NVML FFI -> nvidia-smi -> CIM).

class PcaiDriverVersionBackend {
    static [object]$Version = '572.83'
    static [int]$MarshalCalls = 0
    static [int]$NullPtrCalls = 0
    static [bool]$ThrowOnQuery = $false
    static [IntPtr] pcai_driver_version() {
        if ([PcaiDriverVersionBackend]::ThrowOnQuery) {
            throw 'Synthetic NVML driver version failure'
        }
        if ($null -eq [PcaiDriverVersionBackend]::Version) {
            return [IntPtr]::Zero
        }
        return [IntPtr]44
    }
    static [object] MarshalAndFree([IntPtr]$ptr) {
        if ($ptr -eq [IntPtr]::Zero) {
            [PcaiDriverVersionBackend]::NullPtrCalls++
            return $null
        }
        if ($ptr -ne [IntPtr]44) { throw "Unexpected pointer: $ptr" }
        [PcaiDriverVersionBackend]::MarshalCalls++
        return [PcaiDriverVersionBackend]::Version
    }
}

BeforeAll {
    $script:CreatedNvidiaSmiStub = $false
    $script:CreatedCimStub = $false
    if (-not (Get-Command 'nvidia-smi.exe' -ErrorAction SilentlyContinue)) {
        function global:nvidia-smi.exe { throw 'nvidia-smi.exe stub invoked without a mock' }
        $script:CreatedNvidiaSmiStub = $true
    }
    if (-not (Get-Command 'Get-CimInstance' -ErrorAction SilentlyContinue)) {
        function global:Get-CimInstance { throw 'Get-CimInstance stub invoked without a mock' }
        $script:CreatedCimStub = $true
    }
    . (Join-Path (Join-Path $PSScriptRoot '..') (Join-Path 'Helpers' 'Import-PcaiTestModule.ps1'))
    $null = Import-PcaiTestModule -Name 'PC-AI.Gpu'
}

AfterAll {
    Remove-PcaiTestModule
    if ($script:CreatedNvidiaSmiStub) {
        Remove-Item 'Function:\global:nvidia-smi.exe' -ErrorAction SilentlyContinue
    }
    if ($script:CreatedCimStub) {
        Remove-Item 'Function:\global:Get-CimInstance' -ErrorAction SilentlyContinue
    }
}

Describe 'Get-NvidiaDriverVersion NVML FFI priority' -Tag 'Unit', 'Gpu', 'Portable' {
    It 'returns trimmed driver version from NVML FFI without invoking nvidia-smi or CIM' {
        InModuleScope 'PC-AI.Gpu' {
            [PcaiDriverVersionBackend]::Version = '  572.83  '
            [PcaiDriverVersionBackend]::MarshalCalls = 0
            [PcaiDriverVersionBackend]::ThrowOnQuery = $false

            Mock Resolve-PcaiCoreLibDll { 'fixture-core.dll' }
            Mock Initialize-NvmlInteropType { [PcaiDriverVersionBackend] }
            Mock Get-Command { throw 'nvidia-smi lookup should not occur when NVML succeeds' } -ParameterFilter { $Name -like '*nvidia-smi*' }
            Mock Get-CimInstance { throw 'CIM fallback should not occur when NVML succeeds' }

            $ver = Get-NvidiaDriverVersion
            $ver | Should -Be '572.83'
            [PcaiDriverVersionBackend]::MarshalCalls | Should -Be 1
            Should -Invoke Get-Command -Exactly -Times 0 -ParameterFilter { $Name -like '*nvidia-smi*' }
            Should -Invoke Get-CimInstance -Exactly -Times 0
        }
    }

    It 'falls back to nvidia-smi when NVML returns null' {
        InModuleScope 'PC-AI.Gpu' {
            [PcaiDriverVersionBackend]::Version = $null
            [PcaiDriverVersionBackend]::MarshalCalls = 0
            [PcaiDriverVersionBackend]::NullPtrCalls = 0
            [PcaiDriverVersionBackend]::ThrowOnQuery = $false

            Mock Resolve-PcaiCoreLibDll { 'fixture-core.dll' }
            Mock Initialize-NvmlInteropType { [PcaiDriverVersionBackend] }
            Mock Get-Command { [pscustomobject]@{ Name = 'nvidia-smi.exe' } } -ParameterFilter { $Name -eq 'nvidia-smi.exe' }
            Mock nvidia-smi.exe { $global:LASTEXITCODE = 0; '565.90.07' }
            Mock Get-CimInstance { throw 'CIM fallback should not occur when nvidia-smi succeeds' }

            $ver = Get-NvidiaDriverVersion
            $ver | Should -Be '565.90.07'
            [PcaiDriverVersionBackend]::NullPtrCalls | Should -Be 1
            [PcaiDriverVersionBackend]::MarshalCalls | Should -Be 0
            Should -Invoke nvidia-smi.exe -Exactly -Times 1
            Should -Invoke Get-CimInstance -Exactly -Times 0
        }
    }

    It 'falls back to nvidia-smi when NVML throws an exception' {
        InModuleScope 'PC-AI.Gpu' {
            [PcaiDriverVersionBackend]::Version = '572.83'
            [PcaiDriverVersionBackend]::MarshalCalls = 0
            [PcaiDriverVersionBackend]::ThrowOnQuery = $true

            Mock Resolve-PcaiCoreLibDll { 'fixture-core.dll' }
            Mock Initialize-NvmlInteropType { [PcaiDriverVersionBackend] }
            Mock Get-Command { [pscustomobject]@{ Name = 'nvidia-smi.exe' } } -ParameterFilter { $Name -eq 'nvidia-smi.exe' }
            Mock nvidia-smi.exe { $global:LASTEXITCODE = 0; '565.90.07' }
            Mock Get-CimInstance { throw 'CIM fallback should not occur when nvidia-smi succeeds' }

            try {
                $ver = Get-NvidiaDriverVersion
                $ver | Should -Be '565.90.07'
                Should -Invoke nvidia-smi.exe -Exactly -Times 1
                Should -Invoke Get-CimInstance -Exactly -Times 0
            }
            finally {
                [PcaiDriverVersionBackend]::ThrowOnQuery = $false
            }
        }
    }

    It 'falls back to CIM Win32_VideoController when NVML and nvidia-smi are unavailable' {
        InModuleScope 'PC-AI.Gpu' {
            Mock Resolve-PcaiCoreLibDll { $null }
            Mock Get-Command { $null } -ParameterFilter { $Name -like '*nvidia-smi*' }
            Mock Test-Path { $false }
            Mock Get-CimInstance {
                @([pscustomobject]@{
                        Name                 = 'NVIDIA RTX 2000 Ada'
                        AdapterCompatibility = 'NVIDIA'
                        DriverVersion        = '32.0.15.7283'
                    })
            }

            $ver = Get-NvidiaDriverVersion
            $ver | Should -Be '32.0.15.7283'
            Should -Invoke Get-CimInstance -Exactly -Times 1
        }
    }
}
