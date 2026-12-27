#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0' }
# Why: the script cuts the connection it runs over. It must undo itself when the VLAN gives no address, never touch a
# switch it did not make, and leave a running CI job alone. All network commands are stand-ins; nothing real changes.
BeforeAll {
    $source = Get-Content -Raw (Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Networking\Set-PcaiVlanSwitch.ps1')
    # The tests need no rights, because every network command is replaced.
    $script:Sut = Join-Path $TestDrive 'sut.ps1'
    Set-Content -LiteralPath $script:Sut -Value ($source -replace '(?m)^#Requires -RunAsAdministrator\r?$', '')
    function New-VMSwitch { param($Name, $NetAdapterName, $AllowManagementOS) }
    function Get-VMSwitch { [CmdletBinding()]param($Name) }
    function Remove-VMSwitch { param($Name, [switch]$Force) }
    function Set-VMNetworkAdapterVlan { param([switch]$ManagementOS, $VMNetworkAdapterName, [switch]$Access, $VlanId) }
    function Get-VMNetworkAdapterVlan { param([switch]$ManagementOS, $VMNetworkAdapterName) }
    function Get-NetAdapter { [CmdletBinding()]param($Name) }
    function Restart-NetAdapter { param($Name) }
    function Get-NetIPAddress { [CmdletBinding()]param($InterfaceAlias, $AddressFamily) }
    function Get-NetAdapterAdvancedProperty { param($Name, [switch]$AllProperties) }
    function Set-NetAdapterAdvancedProperty { param($Name, $RegistryKeyword, $RegistryValue, [switch]$NoRestart) }
}
Describe 'Set-PcaiVlanSwitch' {
    AfterAll { Remove-Variable -Name PcaiVlanFake -Scope Global -ErrorAction SilentlyContinue }
    BeforeEach {
        $script:State = Join-Path $TestDrive "$([guid]::NewGuid()).json"
        $script:Options = @{ AdapterName = 'nic'; VlanId = 15; ExpectedAddress = '10.0.15.*'; TimeoutSeconds = 1; StatePath = $script:State }
        # Global, because the stand-ins run in the scope of the script under test.
        $global:PcaiVlanFake = @{ Switch = $null }
        $global:PcaiVlanFake.Writes = [Collections.Generic.List[string]]::new()
        Mock Get-Process { }
        Mock Get-NetAdapter { [pscustomobject]@{ InterfaceDescription = 'Test NIC' } }
        Mock Restart-NetAdapter { }
        Mock Set-VMNetworkAdapterVlan { }
        Mock Get-VMNetworkAdapterVlan { [pscustomobject]@{ AccessVlanId = 15 } }
        Mock Get-VMSwitch { $global:PcaiVlanFake.Switch }
        Mock New-VMSwitch { $global:PcaiVlanFake.Switch = [pscustomobject]@{ NetAdapterInterfaceDescription = 'Test NIC' } }
        Mock Remove-VMSwitch { $global:PcaiVlanFake.Switch = $null }
        Mock Get-NetAdapterAdvancedProperty { [pscustomobject]@{ RegistryKeyword = 'RegVlanID'; RegistryValue = @('7') } }
        Mock Set-NetAdapterAdvancedProperty { $global:PcaiVlanFake.Writes.Add("$Name $RegistryKeyword=$RegistryValue") }
        Mock Get-NetIPAddress { [pscustomobject]@{ IPAddress = '10.0.15.9'; AddressState = 'Preferred' } }
    }
    It 'clears the tag of the driver before the switch adds its own' {
        $result = & $script:Sut @script:Options
        $result.Changed | Should -BeTrue
        $result.Address | Should -Be '10.0.15.9'
        $global:PcaiVlanFake.Writes[0] | Should -Be 'nic RegVlanID=0'
        Should -Invoke Set-VMNetworkAdapterVlan -Times 1 -Exactly -ParameterFilter { $VlanId -eq 15 }
    }
    It 'puts the switch and the old tag back when the VLAN gives no matching address' {
        Mock Get-NetIPAddress { [pscustomobject]@{ IPAddress = '169.254.1.1'; AddressState = 'Preferred' } }
        { & $script:Sut @script:Options } | Should -Throw '*Put everything back*'
        Should -Invoke Remove-VMSwitch -Times 1 -Exactly
        $global:PcaiVlanFake.Writes[-1] | Should -Be 'nic RegVlanID=7'
        Test-Path $script:State | Should -BeFalse
    }
    It 'puts the old tag back when the switch cannot be created' {
        Mock New-VMSwitch { throw 'no Hyper-V' }
        { & $script:Sut @script:Options } | Should -Throw '*no Hyper-V*'
        $global:PcaiVlanFake.Writes[-1] | Should -Be 'nic RegVlanID=7'
    }
    It 'changes nothing on a second run' {
        & $script:Sut @script:Options | Out-Null
        $before = $global:PcaiVlanFake.Writes.Count
        (& $script:Sut @script:Options).Changed | Should -BeFalse
        $global:PcaiVlanFake.Writes.Count | Should -Be $before
        Should -Invoke Restart-NetAdapter -Times 1 -Exactly
    }
    It 'refuses a switch of the same name with another <Case>' -ForEach @(
        @{ Case = 'VLAN'; Tag = 20; Nic = 'Test NIC' }, @{ Case = 'adapter'; Tag = 15; Nic = 'Other NIC' }) {
        $global:PcaiVlanFake.Switch = [pscustomobject]@{ NetAdapterInterfaceDescription = $Nic }
        Mock Get-VMNetworkAdapterVlan { [pscustomobject]@{ AccessVlanId = $Tag } }
        { & $script:Sut @script:Options } | Should -Throw '*other settings*'
        Should -Invoke Remove-VMSwitch -Times 0 -Exactly
        $global:PcaiVlanFake.Writes.Count | Should -Be 0
    }
    It 'waits for a running CI job' {
        Mock Get-Process { [pscustomobject]@{ Name = 'Runner.Worker' } }
        { & $script:Sut @script:Options } | Should -Throw '*CI job*'
        Should -Invoke New-VMSwitch -Times 0 -Exactly
    }
    It 'changes nothing with -WhatIf' {
        & $script:Sut @script:Options -WhatIf
        Should -Invoke New-VMSwitch -Times 0 -Exactly
        Test-Path $script:State | Should -BeFalse
    }
    It 'removes its own switch and restores the tag' {
        & $script:Sut @script:Options | Out-Null
        & $script:Sut -AdapterName nic -StatePath $script:State -Remove
        $global:PcaiVlanFake.Switch | Should -BeNullOrEmpty
        $global:PcaiVlanFake.Writes[-1] | Should -Be 'nic RegVlanID=7'
    }
    It 'does not remove a switch it has no saved state for' {
        $global:PcaiVlanFake.Switch = [pscustomobject]@{ NetAdapterInterfaceDescription = 'Test NIC' }
        { & $script:Sut -AdapterName nic -StatePath $script:State -Remove } | Should -Throw '*No saved state*'
        Should -Invoke Remove-VMSwitch -Times 0 -Exactly
    }
}
