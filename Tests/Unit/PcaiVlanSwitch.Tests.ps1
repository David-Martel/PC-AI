#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0' }
# Why: the script cuts the connection it runs over. It must undo itself when the result is not right, remove only a
# switch that it can prove it made, and leave a running CI job alone. All network commands are stand-ins with a small
# shared state; nothing real changes.
BeforeAll {
    $source = Get-Content -Raw (Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Networking\Set-PcaiVlanSwitch.ps1')
    # The tests need no rights, because every network command is replaced.
    $script:Sut = Join-Path $TestDrive 'sut.ps1'
    Set-Content -LiteralPath $script:Sut -Value ($source -replace '(?m)^#Requires -RunAsAdministrator\r?$', '')
    function New-VMSwitch { param($Name, $NetAdapterName, $AllowManagementOS) }
    function Get-VMSwitch { [CmdletBinding()]param($Name) }
    function Remove-VMSwitch { param($VMSwitch, [switch]$Force) }
    function Set-VMNetworkAdapterVlan { param([switch]$ManagementOS, $VMNetworkAdapterName, [switch]$Access, $VlanId) }
    function Get-VMNetworkAdapterVlan { param([switch]$ManagementOS, $VMNetworkAdapterName) }
    function Get-NetAdapter { [CmdletBinding()]param($Name) }
    function Restart-NetAdapter { param($Name) }
    function Get-NetIPAddress { [CmdletBinding()]param($InterfaceAlias, $AddressFamily) }
    function Get-NetAdapterAdvancedProperty { param($Name, [switch]$AllProperties) }
    function Set-NetAdapterAdvancedProperty { param($Name, $RegistryKeyword, $RegistryValue, [switch]$NoRestart) }
    $script:Nic = '{11111111-1111-1111-1111-111111111111}'
    function New-FakeSwitch($Id = 'aaaaaaaa-0000-0000-0000-000000000001', $Nic = $script:Nic) { [pscustomobject]@{ Name = 'pcai-vlan'; Id = $Id; NetAdapterInterfaceGuid = @([guid]$Nic) } }
}
Describe 'Set-PcaiVlanSwitch' {
    AfterAll { Remove-Variable -Name PcaiVlanFake -Scope Global -ErrorAction SilentlyContinue }
    BeforeEach {
        $script:State = Join-Path $TestDrive "$([guid]::NewGuid()).json"
        $script:Options = @{ AdapterName = 'nic'; VlanId = 15; ExpectedAddress = '10.0.15.*'; TimeoutSeconds = 1; StatePath = $script:State }
        # Global, because the stand-ins run in the scope of the script under test.
        $global:PcaiVlanFake = @{ Switch = $null; New = (New-FakeSwitch); Nic = $script:Nic; DriverTag = '7'; Vlan = 0; Jumbo = '1514'; Address = '10.0.15.9'; Ignore = ''; Restarts = 0 }
        Mock Get-Process { }
        Mock Get-NetAdapter { [pscustomobject]@{ InterfaceGuid = $global:PcaiVlanFake.Nic } }
        Mock Restart-NetAdapter { $global:PcaiVlanFake.Restarts++ }
        Mock Get-VMSwitch { $global:PcaiVlanFake.Switch }
        Mock New-VMSwitch { $global:PcaiVlanFake.Switch = $global:PcaiVlanFake.New; $global:PcaiVlanFake.New }
        Mock Remove-VMSwitch { $global:PcaiVlanFake.Switch = $null }
        Mock Set-VMNetworkAdapterVlan { if ($global:PcaiVlanFake.Ignore -ne 'VLAN') { $global:PcaiVlanFake.Vlan = $VlanId } }
        Mock Get-VMNetworkAdapterVlan { [pscustomobject]@{ AccessVlanId = $global:PcaiVlanFake.Vlan } }
        Mock Get-NetAdapterAdvancedProperty {
            if ($Name -eq 'nic') { [pscustomobject]@{ RegistryKeyword = 'RegVlanID'; RegistryValue = @($global:PcaiVlanFake.DriverTag) } }
            else { [pscustomobject]@{ RegistryKeyword = '*JumboPacket'; RegistryValue = @($global:PcaiVlanFake.Jumbo) } }
        }
        Mock Set-NetAdapterAdvancedProperty {
            if ($RegistryKeyword -eq 'RegVlanID') { if ($global:PcaiVlanFake.Ignore -ne 'driver tag') { $global:PcaiVlanFake.DriverTag = $RegistryValue } }
            elseif ($global:PcaiVlanFake.Ignore -ne 'packet size') { $global:PcaiVlanFake.Jumbo = [string]$RegistryValue }
        }
        Mock Get-NetIPAddress { [pscustomobject]@{ IPAddress = $global:PcaiVlanFake.Address; AddressState = 'Preferred' } }
    }
    It 'clears the tag of the driver and lets the switch add its own' {
        $result = & $script:Sut @script:Options
        $result.Changed | Should -BeTrue
        $result.Address | Should -Be '10.0.15.9'
        $global:PcaiVlanFake.DriverTag | Should -Be '0'
        $global:PcaiVlanFake.Vlan | Should -Be 15
        $global:PcaiVlanFake.Jumbo | Should -Be '9014'
        (Get-Content $script:State -Raw | ConvertFrom-Json).SwitchId | Should -Be $global:PcaiVlanFake.New.Id
    }
    It 'puts everything back when the <Ignore> is not applied' -ForEach @(@{ Ignore = 'VLAN' }, @{ Ignore = 'packet size' }) {
        $global:PcaiVlanFake.Ignore = $Ignore
        { & $script:Sut @script:Options } | Should -Throw "*Put everything back*$Ignore*"
        $global:PcaiVlanFake.Switch | Should -BeNullOrEmpty
        $global:PcaiVlanFake.DriverTag | Should -Be '7'
        Test-Path $script:State | Should -BeFalse
    }
    It 'puts everything back when the driver keeps its tag' {
        $global:PcaiVlanFake.Ignore = 'driver tag'
        { & $script:Sut @script:Options } | Should -Throw '*Put everything back*driver tag 7*'
        $global:PcaiVlanFake.Switch | Should -BeNullOrEmpty
    }
    It 'does not accept <Address> as the address for <Expected>' -ForEach @(
        @{ Address = '192.0.2.4'; Expected = '10.0.15.*' }, @{ Address = '169.254.1.1'; Expected = '*' }) {
        $global:PcaiVlanFake.Address = $Address
        $script:Options.ExpectedAddress = $Expected
        { & $script:Sut @script:Options } | Should -Throw '*Put everything back*no address*'
        $global:PcaiVlanFake.DriverTag | Should -Be '7'
    }
    It 'puts the old tag back when the switch cannot be created' {
        Mock New-VMSwitch { throw 'no Hyper-V' }
        { & $script:Sut @script:Options } | Should -Throw '*Put everything back*no Hyper-V*'
        $global:PcaiVlanFake.DriverTag | Should -Be '7'
    }
    It 'removes nothing when creating fails and a switch of that name is there afterwards' {
        # Another program may have made it in between, so nothing proves that it is ours.
        $global:PcaiVlanFake.New = New-FakeSwitch -Id 'bbbbbbbb-0000-0000-0000-000000000002'
        Mock New-VMSwitch { $global:PcaiVlanFake.Switch = $global:PcaiVlanFake.New; throw 'name in use' }
        { & $script:Sut @script:Options } | Should -Throw '*name in use*could not be put back*not proven*'
        Should -Invoke Remove-VMSwitch -Times 0 -Exactly
        (Get-Content $script:State -Raw | ConvertFrom-Json).Properties[0].Value | Should -Be '7'
    }
    It 'changes nothing on a second run' {
        & $script:Sut @script:Options | Out-Null
        $restarts = $global:PcaiVlanFake.Restarts
        (& $script:Sut @script:Options).Changed | Should -BeFalse
        $global:PcaiVlanFake.Restarts | Should -Be $restarts
        Should -Invoke New-VMSwitch -Times 1 -Exactly
    }
    It 'refuses an existing switch with another <Case>' -ForEach @(@{ Case = 'VLAN' }, @{ Case = 'adapter' }, @{ Case = 'packet size' }) {
        $global:PcaiVlanFake.Switch = New-FakeSwitch
        $global:PcaiVlanFake.DriverTag = '0'; $global:PcaiVlanFake.Vlan = 15; $global:PcaiVlanFake.Jumbo = '9014'
        switch ($Case) {
            'VLAN' { $global:PcaiVlanFake.Vlan = 20 }
            'adapter' { $global:PcaiVlanFake.Switch = New-FakeSwitch -Nic '{22222222-2222-2222-2222-222222222222}' }
            'packet size' { $global:PcaiVlanFake.Jumbo = '1514' }
        }
        { & $script:Sut @script:Options } | Should -Throw "*other settings*$Case*"
        Should -Invoke Remove-VMSwitch -Times 0 -Exactly
        Should -Invoke Set-NetAdapterAdvancedProperty -Times 0 -Exactly
    }
    It 'keeps the original settings of an earlier run' {
        Set-Content -LiteralPath $script:State -Value 'original'
        { & $script:Sut @script:Options } | Should -Throw '*left from an earlier run*'
        Get-Content -LiteralPath $script:State | Should -Be 'original'
        Should -Invoke New-VMSwitch -Times 0 -Exactly
    }
    It 'does not run twice at the same time' {
        # Looks at the lock from outside while the first run is at work.
        $global:PcaiVlanFake.Lock = "$($script:State).lock"
        Mock New-VMSwitch {
            $global:PcaiVlanFake.Second = try { [IO.File]::Open($global:PcaiVlanFake.Lock, 'Open', 'ReadWrite', 'ReadWrite, Delete').Dispose(); 'got in' } catch { 'kept out' }
            $global:PcaiVlanFake.Switch = $global:PcaiVlanFake.New; $global:PcaiVlanFake.New
        }
        & $script:Sut @script:Options | Out-Null
        $global:PcaiVlanFake.Second | Should -Be 'kept out'
        Test-Path $global:PcaiVlanFake.Lock | Should -BeFalse
    }
    It 'refuses the wildcard name <Name>' -ForEach @(@{ Name = 'Ethernet*' }, @{ Name = 'Ethernet [12]' }) {
        $script:Options.AdapterName = $Name
        { & $script:Sut @script:Options } | Should -Throw '*without wildcards*'
    }
    It 'changes nothing with <Flag> when it <Action>' -ForEach @(
        @{ Flag = 'DryRun'; Action = 'sets' }, @{ Flag = 'WhatIf'; Action = 'sets' },
        @{ Flag = 'DryRun'; Action = 'removes' }, @{ Flag = 'WhatIf'; Action = 'removes' }) {
        # A folder of its own, so that a created folder, lock or state file shows.
        $script:Options.StatePath = Join-Path $TestDrive "$([guid]::NewGuid())\state.json"
        $call = $script:Options
        if ($Action -eq 'removes') {
            & $script:Sut @script:Options | Out-Null
            $call = @{ AdapterName = 'nic'; StatePath = $script:Options.StatePath; Remove = $true }
        }
        $before = $global:PcaiVlanFake.Clone()
        $files = @(Get-ChildItem -LiteralPath $TestDrive -Recurse | ForEach-Object { "$($_.FullName) $(if (-not $_.PSIsContainer) { $_.LastWriteTimeUtc.Ticks })" })
        $call[$Flag] = $true
        & $script:Sut @call | Out-Null
        foreach ($key in $before.Keys) { $global:PcaiVlanFake[$key] | Should -Be $before[$key] -Because $key }
        @(Get-ChildItem -LiteralPath $TestDrive -Recurse | ForEach-Object { "$($_.FullName) $(if (-not $_.PSIsContainer) { $_.LastWriteTimeUtc.Ticks })" }) | Should -Be $files
    }
    It 'prints the usage for <Flag> and looks at nothing' -ForEach @(@{ Flag = '-h' }, @{ Flag = '-Help' }, @{ Flag = '--help' }) {
        $text = switch ($Flag) { '-h' { & $script:Sut -h } '-Help' { & $script:Sut -Help } '--help' { & $script:Sut --help } }
        $text | Select-Object -First 1 | Should -BeLike 'Set-PcaiVlanSwitch.ps1 -AdapterName*'
        Should -Invoke Get-NetAdapter -Times 0 -Exactly
    }
    # .NET and PowerShell resolve a relative path against different folders, so the lock
    # and the saved settings could land in two places.
    It 'keeps a relative state path in the current folder, for setting and removing' {
        $folder = New-Item -ItemType Directory -Path (Join-Path $TestDrive "$([guid]::NewGuid())")
        $script:Options.StatePath = 'relative.json'
        Push-Location $folder
        try {
            & $script:Sut @script:Options | Out-Null
            Test-Path (Join-Path $folder 'relative.json') | Should -BeTrue
            & $script:Sut -AdapterName nic -StatePath relative.json -Remove | Out-Null
        }
        finally { Pop-Location }
        @(Get-ChildItem $folder).Count | Should -Be 0
        $global:PcaiVlanFake.Switch | Should -BeNullOrEmpty
    }
    It 'refuses <Case>' -ForEach @(
        @{ Case = 'a missing VLAN'; Call = @{ AdapterName = 'nic'; ExpectedAddress = '*' } }, @{ Case = 'a missing address'; Call = @{ AdapterName = 'nic'; VlanId = 15 } },
        @{ Case = 'a missing adapter'; Call = @{ VlanId = 15; ExpectedAddress = '*' } }) {
        { & $script:Sut @Call } | Should -Throw '*See -Help*'
        Should -Invoke New-VMSwitch -Times 0 -Exactly
    }
    It 'refuses an existing switch without an adapter' {
        $global:PcaiVlanFake.Switch = New-FakeSwitch
        $global:PcaiVlanFake.Switch.NetAdapterInterfaceGuid = $null
        { & $script:Sut @script:Options } | Should -Throw '*other settings: another adapter*'
    }
    It 'waits for a running CI job before it <Action>' -ForEach @(@{ Action = 'sets' }, @{ Action = 'removes' }) {
        $call = @{ AdapterName = 'nic'; StatePath = $script:State; Remove = $true }
        if ($Action -eq 'sets') { $call = $script:Options } else { & $script:Sut @script:Options | Out-Null }
        $before = $global:PcaiVlanFake.Restarts
        Mock Get-Process { [pscustomobject]@{ Name = 'Runner.Worker' } }
        { & $script:Sut @call } | Should -Throw '*CI job*'
        $global:PcaiVlanFake.Restarts | Should -Be $before
    }
    Context '-Remove' {
        BeforeEach {
            & $script:Sut @script:Options | Out-Null
            $script:Undo = @{ AdapterName = 'nic'; StatePath = $script:State; Remove = $true }
        }
        It 'removes its own switch and restores the tag' {
            & $script:Sut @script:Undo
            $global:PcaiVlanFake.Switch | Should -BeNullOrEmpty
            $global:PcaiVlanFake.DriverTag | Should -Be '7'
            Test-Path $script:State | Should -BeFalse
        }
        It 'removes nothing when <Case>' -ForEach @(
            @{ Case = 'another switch has taken the name' }, @{ Case = 'the switch moved to another adapter' }, @{ Case = 'the adapter was replaced' }) {
            switch ($Case) {
                'another switch has taken the name' { $global:PcaiVlanFake.Switch = New-FakeSwitch -Id 'bbbbbbbb-0000-0000-0000-000000000002' }
                'the switch moved to another adapter' { $global:PcaiVlanFake.Switch = New-FakeSwitch -Nic '{22222222-2222-2222-2222-222222222222}' }
                'the adapter was replaced' { $global:PcaiVlanFake.Nic = '{33333333-3333-3333-3333-333333333333}' }
            }
            { & $script:Sut @script:Undo } | Should -Throw '*Nothing was removed*'
            Should -Invoke Remove-VMSwitch -Times 0 -Exactly
            Test-Path $script:State | Should -BeTrue
        }
        It 'does not write the old tag to another adapter that has the name now' {
            $global:PcaiVlanFake.Switch = $null
            $global:PcaiVlanFake.Nic = '{33333333-3333-3333-3333-333333333333}'
            { & $script:Sut @script:Undo } | Should -Throw '*belongs to another adapter*'
            $global:PcaiVlanFake.DriverTag | Should -Be '0'
        }
        It 'does not remove a switch it has no saved state for' {
            Remove-Item -LiteralPath $script:State
            { & $script:Sut @script:Undo } | Should -Throw '*No saved state*'
            Should -Invoke Remove-VMSwitch -Times 0 -Exactly
        }
    }
}
