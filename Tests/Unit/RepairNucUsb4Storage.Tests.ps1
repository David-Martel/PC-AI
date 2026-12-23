#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

# Why this file exists: Repair-NucUsb4Storage.ps1 ran as a SYSTEM scheduled task (\PC-AI\Repair-NucUsb4Storage, every 10
# minutes) from an untracked, untested copy under ~/.machine, and its source held a real MAC address and lab IPs. A wrong
# decision here either blocks SMB to the storage peer (a constraint naming a missing interface) or hands the peer's
# address to the wrong cable. These tests pin each decision with mocked NetTCPIP and SmbShare cmdlets, so no adapter,
# address, constraint or log file on the host is touched, and pin that the public source carries no address literal.
# Design: docs/usb4/fleet-storage.md.

BeforeAll {
    $script:Tool = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'Tools\SystemScripts\Machine\Repair-NucUsb4Storage.ps1'
    $script:Example = Join-Path (Split-Path -Parent $script:Tool) 'nuc-storage-peer.example.json'
    . $script:Tool

    # Documentation values only (RFC 5737 address block, RFC 7042 documentation MAC).
    $script:Config = [pscustomobject]@{
        Server = 'storage-peer.example'; LocalIp = '192.0.2.1'; PeerIp = '192.0.2.2'
        PeerMac = '00-00-5E-00-53-01'; PrefixLength = 30; SmbPort = 445
    }

    function New-FakeAdapter {
        param([int]$Index, [string]$Name, [string]$Status = 'Up', [string]$Description = 'USB4(TM) P2P Network Adapter #2')
        [pscustomobject]@{ ifIndex = $Index; Name = $Name; Status = $Status; InterfaceDescription = $Description; InterfaceAlias = $Name }
    }

    # Installs mocks for one scenario. $script:Calls records every state-changing call so tests assert on effects.
    function Initialize-World {
        param(
            [object[]]$Adapters = @(),
            [hashtable]$Neighbors = @{},
            [object[]]$Constraints = @(),
            [object[]]$Addresses = @(),
            [bool]$Reachable = $true,
            [int]$TentativePolls = 0,
            [switch]$RealLogger
        )
        $script:World = @{ Adapters = $Adapters; Neighbors = $Neighbors; Constraints = $Constraints; Addresses = $Addresses; Reachable = $Reachable; TentativePolls = $TentativePolls; Polls = 0 }
        $script:World.Route = @(
            [pscustomobject]@{ InterfaceIndex = 21; IPAddress = '192.0.2.1' }
            [pscustomobject]@{ InterfaceIndex = 21; DestinationPrefix = '192.0.2.0/30'; NextHop = '0.0.0.0' }
        )
        foreach ($entry in $Addresses) {
            if (!$entry.PSObject.Properties['AddressState']) { $entry | Add-Member NoteProperty AddressState Preferred }
            if (!$entry.PSObject.Properties['PrefixLength']) { $entry | Add-Member NoteProperty PrefixLength 30 }
        }
        $script:Calls = [System.Collections.Generic.List[string]]::new()
        $script:Sleeps = 0
        Mock Get-NetAdapter { $script:World.Adapters }
        Mock Get-NetNeighbor {
            if ($IPAddress -and ($IPAddress[0] -ne $script:Config.PeerIp -or $script:World.OtherIp)) { return }
            foreach ($mac in @($script:World.Neighbors[[int]($InterfaceIndex | Select-Object -First 1)])) {
                if ($mac) { [pscustomobject]@{ LinkLayerAddress = $mac; State = 'Reachable'; IPAddress = $script:Config.PeerIp } }
            }
        }
        Mock Find-NetRoute { $script:World.Route }
        Mock Get-SmbMultichannelConstraint { $script:World.Constraints }
        Mock Get-NetIPAddress {
            $index = $InterfaceIndex | Select-Object -First 1
            $address = $IPAddress | Select-Object -First 1
            if ($address) { $script:World.Polls++ }
            foreach ($entry in @($script:World.Addresses | Where-Object { $_.InterfaceIndex -eq $index -and ((-not $address) -or $_.IPAddress -eq $address) })) {
                # An address with TentativePolls = n reports Tentative for its first n lookups by value, then Preferred.
                $tentative = ($null -ne $entry.PSObject.Properties['TentativePolls'] -and $script:World.Polls -le $entry.TentativePolls)
                [pscustomobject]@{ InterfaceIndex = $entry.InterfaceIndex; IPAddress = $entry.IPAddress; InterfaceAlias = $entry.InterfaceAlias; AddressState = $(if ($tentative) { 'Tentative' } else { 'Preferred' }) }
            }
        } -ParameterFilter { $null -ne $InterfaceIndex }
        Mock Get-NetIPAddress {
            $address = $IPAddress | Select-Object -First 1
            $script:World.Addresses | Where-Object { $_.IPAddress -eq $address }
        } -ParameterFilter { $null -eq $InterfaceIndex }
        Mock Remove-NetIPAddress {
            $script:Calls.Add('Remove-NetIPAddress')
            $script:World.Addresses = @($script:World.Addresses | Where-Object IPAddress -ne $script:Config.LocalIp)
        }
        Mock New-NetIPAddress {
            $script:Calls.Add("New-NetIPAddress $InterfaceIndex $IPAddress/$PrefixLength")
            $script:World.Addresses = @($script:World.Addresses) + [pscustomobject]@{ InterfaceIndex = [int]$InterfaceIndex; IPAddress = $IPAddress; InterfaceAlias = 'new'; AddressState = 'Preferred'; PrefixLength = [int]$PrefixLength; TentativePolls = $script:World.TentativePolls }
        }
        Mock Remove-SmbMultichannelConstraint { $script:Calls.Add("Remove-SmbMultichannelConstraint $ServerName") }
        Mock New-SmbMultichannelConstraint { $script:Calls.Add("New-SmbMultichannelConstraint $ServerName $InterfaceIndex") }
        Mock Test-NucSmbReachable { $script:World.Reachable }
        Mock Start-Sleep { $script:Sleeps++ }
        if (-not $RealLogger) { Mock Write-NucRepairLog { } }
    }
}

Describe 'Read-NucStorageConfig' {
    BeforeEach {
        $script:Path = Join-Path $TestDrive 'peer.json'
        function Save-Config([hashtable]$Override = @{}, [string[]]$Drop = @()) {
            $o = [ordered]@{ server = 'storage-peer.example'; localIp = '192.0.2.1'; peerIp = '192.0.2.2'; peerMac = '00-00-5e-00-53-01' }
            foreach ($k in $Override.Keys) { $o[$k] = $Override[$k] }
            foreach ($k in $Drop) { $o.Remove($k) }
            $o | ConvertTo-Json | Set-Content -LiteralPath $script:Path -Encoding utf8
        }
    }

    It 'reads the shipped example and applies the /30 and SMB port defaults' {
        $c = Read-NucStorageConfig -Path $script:Example
        $c.PrefixLength | Should -Be 30
        $c.SmbPort | Should -Be 445
        $c.PeerMac | Should -Be '00-00-5E-00-53-01'
    }

    It 'normalises the MAC to upper case with dashes' {
        Save-Config @{ peerMac = '00:00:5e:00:53:01' }
        (Read-NucStorageConfig -Path $script:Path).PeerMac | Should -Be '00-00-5E-00-53-01'
    }

    It 'rejects <Case>' -ForEach @(
        @{ Case = 'a malformed MAC'; Override = @{ peerMac = '00-00-5E-00-53' }; Drop = @(); Match = 'peerMac' }
        @{ Case = 'a missing MAC'; Override = @{}; Drop = @('peerMac'); Match = 'peerMac' }
        @{ Case = 'a non-IPv4 local address'; Override = @{ localIp = 'not-an-ip' }; Drop = @(); Match = 'localIp' }
        @{ Case = 'an IPv6 peer address'; Override = @{ peerIp = '2001:db8::2' }; Drop = @(); Match = 'peerIp' }
        @{ Case = 'identical local and peer addresses'; Override = @{ peerIp = '192.0.2.1' }; Drop = @(); Match = 'differ' }
        @{ Case = 'a peer outside the local /30'; Override = @{ peerIp = '192.0.2.9' }; Drop = @(); Match = 'share the /30' }
        @{ Case = 'a bad server name'; Override = @{ server = '\\bad name' }; Drop = @(); Match = 'server' }
        @{ Case = 'an out-of-range prefix'; Override = @{ prefixLength = 8 }; Drop = @(); Match = 'prefixLength' }
    ) {
        Save-Config $Override $Drop
        { Read-NucStorageConfig -Path $script:Path } | Should -Throw -ExpectedMessage "*$Match*"
    }

    It 'names the example file when the peer description is missing' {
        { Read-NucStorageConfig -Path (Join-Path $TestDrive 'absent.json') } | Should -Throw '*nuc-storage-peer.example.json*'
    }
}

Describe 'Select-NucUsb4Adapter' {
    It 'prefers the Up adapter that has the peer MAC in its neighbor cache' {
        Initialize-World -Adapters @((New-FakeAdapter 11 'Ethernet 7'), (New-FakeAdapter 12 'Ethernet 8')) -Neighbors @{ 12 = @('00-00-5E-00-53-01') }
        $r = Select-NucUsb4Adapter -PeerMac '00-00-5E-00-53-01'
        $r.Adapter.Name | Should -Be 'Ethernet 8'
        $r.UpCount | Should -Be 2
    }

    It 'takes the only Up adapter when no neighbor matches' {
        Initialize-World -Adapters @((New-FakeAdapter 11 'Ethernet 7'))
        (Select-NucUsb4Adapter -PeerMac '00-00-5E-00-53-01').Adapter.Name | Should -Be 'Ethernet 7'
    }

    It 'picks nothing when two adapters are Up and none has the peer MAC' {
        Initialize-World -Adapters @((New-FakeAdapter 11 'Ethernet 7'), (New-FakeAdapter 12 'Ethernet 8'))
        (Select-NucUsb4Adapter -PeerMac '00-00-5E-00-53-01').Adapter | Should -BeNullOrEmpty
    }

    It 'ignores adapters that are Down and adapters that are not USB4 P2P' {
        Initialize-World -Adapters @((New-FakeAdapter 11 'Ethernet 7' 'Disconnected'), (New-FakeAdapter 13 'Ethernet 9' 'Up' 'Intel(R) Ethernet'))
        $r = Select-NucUsb4Adapter -PeerMac '00-00-5E-00-53-01'
        $r.Adapter | Should -BeNullOrEmpty
        $r.UpCount | Should -Be 0
    }
}

Describe 'Invoke-NucUsb4StorageRepair' {
    Context 'two active USB4 links after reboot' {
        BeforeEach {
            $adapters = @((New-FakeAdapter 11 'Ethernet 7'), (New-FakeAdapter 21 'Ethernet 8'))
            $local = [pscustomobject]@{ InterfaceIndex = 21; IPAddress = '192.0.2.1'; PrefixLength = 30; AddressState = 'Preferred' }
            Initialize-World -Adapters $adapters -Addresses @($local)
            $script:World.Route = @(
                [pscustomobject]@{ InterfaceIndex = 21; IPAddress = '192.0.2.1' }
                [pscustomobject]@{ InterfaceIndex = 21; DestinationPrefix = '192.0.2.0/30'; NextHop = '0.0.0.0' }
            )
            $script:World.LearnedMac = $script:Config.PeerMac
            Mock Test-NucSmbReachable {
                $script:World.Neighbors[21] = @($script:World.LearnedMac)
                switch ($script:World.AfterProbe) {
                    'route change' { $script:World.Route[1].InterfaceIndex = 11 }
                    'lost links' { $script:World.Adapters = @() }
                    'MAC on another address' { $script:World.OtherIp = $true }
                    'duplicate MAC' { $script:World.Neighbors[11] = @($script:World.LearnedMac) }
                }
                $script:World.Reachable
            }
        }

        # Protects cold startup on two cables. Detects the old no-MAC early return.
        # Needs mocked NetTCPIP and SMB in Tools/SystemScripts/Machine/Repair-NucUsb4Storage.ps1.
        It 'learns the configured peer with one source-bound probe and changes only its SMB constraint' {
            Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
            Should -Invoke Test-NucSmbReachable -Times 1 -Exactly -ParameterFilter {
                $LocalIp -eq '192.0.2.1' -and $PeerIp -eq '192.0.2.2' -and $Port -eq 445
            }
            Should -Invoke Test-NucSmbReachable -Times 1 -Exactly
            $script:Calls | Should -Be @('New-SmbMultichannelConstraint storage-peer.example 21')
        }

        # Protects other adapters. Detects guesses from link state or a gateway route.
        # Needs the same mocked peer and route as the successful recovery case above.
        # Exercises Tools/SystemScripts/Machine/Repair-NucUsb4Storage.ps1.
        It 'never probes or assigns an address for <Case>' -ForEach @(
            @{ Case = 'dry run' }
            @{ Case = 'no address' }
            @{ Case = 'duplicate address' }
            @{ Case = 'tentative address' }
            @{ Case = 'wrong source' }
            @{ Case = 'different adapter' }
            @{ Case = 'gateway route' }
            @{ Case = 'different prefix' }
            @{ Case = 'no route' }
            @{ Case = 'ambiguous MAC' }
        ) {
            switch ($Case) {
                'no address' { $script:World.Addresses = @() }
                'duplicate address' { $script:World.Addresses += $script:World.Addresses[0] }
                'tentative address' { $script:World.Addresses[0].AddressState = 'Tentative' }
                'wrong source' { $script:World.Route[0].IPAddress = '192.0.2.9' }
                'different adapter' { $script:World.Route[1].InterfaceIndex = 11 }
                'gateway route' { $script:World.Route[1].NextHop = '192.0.2.9' }
                'different prefix' { $script:World.Route[1].DestinationPrefix = '192.0.2.0/24' }
                'no route' { $script:World.Route = @() }
                'ambiguous MAC' { $script:World.Neighbors = @{ 11 = @($script:Config.PeerMac); 21 = @($script:Config.PeerMac) } }
            }
            Invoke-NucUsb4StorageRepair -Config $script:Config -DryRun:($Case -eq 'dry run') | Out-Null
            Should -Invoke Test-NucSmbReachable -Times 0 -Exactly
            $script:Calls.Count | Should -Be 0
        }

        # Protects fallback when a different peer answers. Detects trusting TCP alone.
        # Needs mocked neighbor learning after the probe in Tools/SystemScripts/Machine/Repair-NucUsb4Storage.ps1.
        It 'keeps the configured address and restores fallback after <Case>' -ForEach @(
            @{ Case = 'peer mismatch'; Mac = '00-00-5E-00-53-02'; Answers = $true }
            @{ Case = 'no neighbor'; Mac = ''; Answers = $true }
            @{ Case = 'SMB failure'; Mac = '00-00-5E-00-53-01'; Answers = $false }
            @{ Case = 'route change'; Mac = '00-00-5E-00-53-01'; Answers = $true }
            @{ Case = 'lost links'; Mac = '00-00-5E-00-53-01'; Answers = $true }
            @{ Case = 'MAC on another address'; Mac = '00-00-5E-00-53-01'; Answers = $true }
            @{ Case = 'duplicate MAC'; Mac = '00-00-5E-00-53-01'; Answers = $true }
        ) {
            $script:World.AfterProbe = $Case
            $script:World.LearnedMac = $Mac
            $script:World.Reachable = $Answers
            $script:World.Constraints = @([pscustomobject]@{ ServerName = 'storage-peer.example'; InterfaceIndex = 11 })
            Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
            Should -Invoke Test-NucSmbReachable -Times 1 -Exactly
            $script:Calls | Should -Be @('Remove-SmbMultichannelConstraint storage-peer.example')
        }
    }

    Context 'no adapter qualifies' {
        It 'removes an existing constraint so the mapped drive falls back to the tailnet' {
            Initialize-World -Constraints @([pscustomobject]@{ ServerName = 'storage-peer.example'; InterfaceIndex = 11; InterfaceAlias = 'Ethernet 7' })
            Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
            $script:Calls | Should -Contain 'Remove-SmbMultichannelConstraint storage-peer.example'
        }

        It 'does nothing when there is no constraint to remove' {
            Initialize-World
            Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
            $script:Calls.Count | Should -Be 0
        }

        It 'leaves a constraint for a different server alone' {
            Initialize-World -Constraints @([pscustomobject]@{ ServerName = 'other.example'; InterfaceIndex = 11; InterfaceAlias = 'Ethernet 7' })
            Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
            $script:Calls.Count | Should -Be 0
        }

        It 'only logs under -WhatIfOnly' {
            Initialize-World -Constraints @([pscustomobject]@{ ServerName = 'storage-peer.example'; InterfaceIndex = 11; InterfaceAlias = 'Ethernet 7' })
            Invoke-NucUsb4StorageRepair -Config $script:Config -WhatIfOnly | Out-Null
            $script:Calls.Count | Should -Be 0
            Should -Invoke Write-NucRepairLog -Times 1 -Exactly
        }
    }

    Context 'an adapter qualifies' {
        BeforeEach { $script:Adapter = New-FakeAdapter 21 'Ethernet 8' }

        It 'adds the local /30 address, then points the constraint at the adapter' {
            Initialize-World -Adapters @($script:Adapter) -Neighbors @{ 21 = @('00-00-5E-00-53-01') }
            Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
            $script:Calls | Should -Be @('New-NetIPAddress 21 192.0.2.1/30', 'New-SmbMultichannelConstraint storage-peer.example 21')
        }

        It 'moves the address off a stale adapter instance before adding it' {
            $stale = [pscustomobject]@{ InterfaceIndex = 7; IPAddress = '192.0.2.1'; InterfaceAlias = 'Ethernet 3' }
            Initialize-World -Adapters @($script:Adapter) -Neighbors @{ 21 = @('00-00-5E-00-53-01') } -Addresses @($stale)
            Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
            $script:Calls[0] | Should -Be 'Remove-NetIPAddress'
            $script:Calls[1] | Should -Be 'New-NetIPAddress 21 192.0.2.1/30'
        }

        It 'changes nothing when the address and constraint are already right (idempotent)' {
            $has = [pscustomobject]@{ InterfaceIndex = 21; IPAddress = '192.0.2.1'; InterfaceAlias = 'Ethernet 8' }
            $con = [pscustomobject]@{ ServerName = 'storage-peer.example'; InterfaceIndex = 21; InterfaceAlias = 'Ethernet 8' }
            Initialize-World -Adapters @($script:Adapter) -Neighbors @{ 21 = @('00-00-5E-00-53-01') } -Addresses @($has) -Constraints @($con)
            Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
            $script:Calls.Count | Should -Be 0
        }

        It 're-points a constraint that names a missing adapter instance' {
            $has = [pscustomobject]@{ InterfaceIndex = 21; IPAddress = '192.0.2.1'; InterfaceAlias = 'Ethernet 8' }
            $con = [pscustomobject]@{ ServerName = 'storage-peer.example'; InterfaceIndex = 9; InterfaceAlias = 'Ethernet 3' }
            Initialize-World -Adapters @($script:Adapter) -Neighbors @{ 21 = @('00-00-5E-00-53-01') } -Addresses @($has) -Constraints @($con)
            Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
            $script:Calls | Should -Be @('Remove-SmbMultichannelConstraint storage-peer.example', 'New-SmbMultichannelConstraint storage-peer.example 21')
        }

        It 'gates on SMB reachability from the local address and passes the configured peer and port' {
            Initialize-World -Adapters @($script:Adapter) -Neighbors @{ 21 = @('00-00-5E-00-53-01') }
            Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
            Should -Invoke Test-NucSmbReachable -Times 1 -Exactly -ParameterFilter { $LocalIp -eq '192.0.2.1' -and $PeerIp -eq '192.0.2.2' -and $Port -eq 445 }
        }

        # Protects the SMB pin from an indirect route even when the cached MAC selects the cable.
        # Needs mocked Find-NetRoute and TCP in Tools/SystemScripts/Machine/Repair-NucUsb4Storage.ps1.
        It 'rejects <Case> on a preselected link and releases only the stale constraint' -ForEach @(
            @{ Case = 'routed host override'; Probes = 0 }
            @{ Case = 'gateway on sole uncached link'; Probes = 0 }
            @{ Case = 'route changed during probe'; Probes = 1 }
            @{ Case = 'cached MAC on another IP'; Probes = 1 }
            @{ Case = 'unidentified peer'; Probes = 1 }
        ) {
            $local = [pscustomobject]@{ InterfaceIndex = 21; IPAddress = $script:Config.LocalIp }
            $pin = [pscustomobject]@{ ServerName = $script:Config.Server; InterfaceIndex = 21 }
            Initialize-World -Adapters @($script:Adapter) -Addresses @($local) -Constraints @($pin) -Neighbors @{ 21 = @($script:Config.PeerMac) }
            switch ($Case) {
                'routed host override' {
                    $script:World.Route[1].DestinationPrefix = '192.0.2.2/32'
                    $script:World.Route[1].NextHop = '192.0.2.9'
                }
                'gateway on sole uncached link' {
                    $script:World.Neighbors = @{}
                    $script:World.Route[1].NextHop = '192.0.2.9'
                }
                'route changed during probe' {
                    Mock Test-NucSmbReachable { $script:World.Route[1].InterfaceIndex = 11; $true }
                }
                'cached MAC on another IP' { $script:World.OtherIp = $true }
                'unidentified peer' { $script:World.Neighbors = @{} }
            }
            Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
            Should -Invoke Test-NucSmbReachable -Times $Probes -Exactly
            $script:Calls | Should -Be @('Remove-SmbMultichannelConstraint storage-peer.example')
        }

        # Protects the direct-only starting policy. Detects implicit transit permission.
        # Needs the shipped Config/usb4-route-policy.example.json and its v1 schema.
        It 'ships a valid empty transit list for direct storage' {
            $policy = Get-Content (Join-Path $PSScriptRoot '../../Config/usb4-route-policy.example.json') -Raw | ConvertFrom-Json
            $policy.schema | Should -BeExactly 'pcai.usb4-route-policy/v1'
            ($policy.transit_hosts -is [array]) | Should -BeTrue
            $policy.transit_hosts.Count | Should -Be 0
        }

        It 'withdraws the address it added and the constraint when the peer is unreachable' {
            $con = [pscustomobject]@{ ServerName = 'storage-peer.example'; InterfaceIndex = 21; InterfaceAlias = 'Ethernet 8' }
            Initialize-World -Adapters @($script:Adapter) -Neighbors @{ 21 = @('00-00-5E-00-53-01') } -Constraints @($con) -Reachable $false
            Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
            $script:Calls | Should -Contain 'New-NetIPAddress 21 192.0.2.1/30'
            $script:Calls | Should -Contain 'Remove-SmbMultichannelConstraint storage-peer.example'
            $script:Calls | Should -Not -Contain 'New-SmbMultichannelConstraint storage-peer.example 21'
            # The address did not exist before this run (mock state is static), so the withdraw path must remove it.
            $script:Calls | Should -Contain 'Remove-NetIPAddress'
        }

        It 'keeps an address it did not add when the peer is unreachable' {
            $has = [pscustomobject]@{ InterfaceIndex = 21; IPAddress = '192.0.2.1'; InterfaceAlias = 'Ethernet 8' }
            Initialize-World -Adapters @($script:Adapter) -Neighbors @{ 21 = @('00-00-5E-00-53-01') } -Addresses @($has) -Reachable $false
            Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
            $script:Calls | Should -Not -Contain 'Remove-NetIPAddress'
            $script:Calls | Should -Not -Contain 'New-SmbMultichannelConstraint storage-peer.example 21'
        }

        It 'changes nothing under -WhatIfOnly, even when it would add and re-point' {
            Initialize-World -Adapters @($script:Adapter) -Neighbors @{ 21 = @('00-00-5E-00-53-01') } -Reachable $false
            Invoke-NucUsb4StorageRepair -Config $script:Config -WhatIfOnly | Out-Null
            $script:Calls.Count | Should -Be 0
            Should -Invoke Test-NucSmbReachable -Times 0 -Exactly
        }
    }
}

Describe 'Wait-NucAddressPreferred' {
    It 'returns true as soon as the address is Preferred, after sleeping once per Tentative lookup' {
        $addr = [pscustomobject]@{ InterfaceIndex = 21; IPAddress = '192.0.2.1'; InterfaceAlias = 'Ethernet 8'; TentativePolls = 2 }
        Initialize-World -Addresses @($addr)
        Wait-NucAddressPreferred -InterfaceIndex 21 -IPAddress '192.0.2.1' -TimeoutSeconds 5 | Should -BeTrue
        $script:World.Polls | Should -Be 3
        $script:Sleeps | Should -Be 2
    }

    It 'gives up after the bounded number of lookups when the address stays Tentative' {
        $addr = [pscustomobject]@{ InterfaceIndex = 21; IPAddress = '192.0.2.1'; InterfaceAlias = 'Ethernet 8'; TentativePolls = 1000 }
        Initialize-World -Addresses @($addr)
        Wait-NucAddressPreferred -InterfaceIndex 21 -IPAddress '192.0.2.1' -TimeoutSeconds 2 -PollMilliseconds 500 | Should -BeFalse
        $script:World.Polls | Should -Be 4 -Because '2 s at 500 ms is four lookups, so the wait cannot run forever'
    }

    It 'returns false when the address does not exist at all' {
        Initialize-World
        Wait-NucAddressPreferred -InterfaceIndex 21 -IPAddress '192.0.2.1' -TimeoutSeconds 1 | Should -BeFalse
    }
}

Describe 'duplicate address detection before the SMB probe (review finding on #575)' {
    BeforeEach { $script:Adapter = New-FakeAdapter 21 'Ethernet 8' }

    It 'waits for Tentative to become Preferred, then probes and sets the constraint, without withdrawing the address' {
        Initialize-World -Adapters @($script:Adapter) -Neighbors @{ 21 = @('00-00-5E-00-53-01') } -TentativePolls 2
        Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
        $script:Sleeps | Should -BeGreaterThan 0 -Because 'a Tentative address must be waited for'
        Should -Invoke Test-NucSmbReachable -Times 1 -Exactly
        $script:Calls | Should -Be @('New-NetIPAddress 21 192.0.2.1/30', 'New-SmbMultichannelConstraint storage-peer.example 21')
    }

    It 'never probes while the address is Tentative: the probe runs only after the wait reports Preferred' {
        Initialize-World -Adapters @($script:Adapter) -Neighbors @{ 21 = @('00-00-5E-00-53-01') } -TentativePolls 1000
        Invoke-NucUsb4StorageRepair -Config $script:Config -AddressReadySeconds 1 | Out-Null
        Should -Invoke Test-NucSmbReachable -Times 0 -Exactly
    }

    It 'withdraws the address this run added, and the constraint, when it never leaves Tentative' {
        $con = [pscustomobject]@{ ServerName = 'storage-peer.example'; InterfaceIndex = 21; InterfaceAlias = 'Ethernet 8' }
        Initialize-World -Adapters @($script:Adapter) -Neighbors @{ 21 = @('00-00-5E-00-53-01') } -Constraints @($con) -TentativePolls 1000
        Invoke-NucUsb4StorageRepair -Config $script:Config -AddressReadySeconds 1 | Out-Null
        $script:Calls | Should -Contain 'Remove-NetIPAddress'
        $script:Calls | Should -Contain 'Remove-SmbMultichannelConstraint storage-peer.example'
        $script:Calls | Should -Not -Contain 'New-SmbMultichannelConstraint storage-peer.example 21'
        Should -Invoke Write-NucRepairLog -ParameterFilter { $Message -match 'not Preferred' } -Times 1 -Exactly
    }

    It 'keeps an address it did not add when that address is stuck Tentative' {
        $has = [pscustomobject]@{ InterfaceIndex = 21; IPAddress = '192.0.2.1'; InterfaceAlias = 'Ethernet 8'; TentativePolls = 1000 }
        Initialize-World -Adapters @($script:Adapter) -Neighbors @{ 21 = @('00-00-5E-00-53-01') } -Addresses @($has)
        Invoke-NucUsb4StorageRepair -Config $script:Config -AddressReadySeconds 1 | Out-Null
        $script:Calls | Should -Not -Contain 'Remove-NetIPAddress'
    }

    It 'a Preferred address passes at once without sleeping (positive control for the wait)' {
        $has = [pscustomobject]@{ InterfaceIndex = 21; IPAddress = '192.0.2.1'; InterfaceAlias = 'Ethernet 8' }
        Initialize-World -Adapters @($script:Adapter) -Neighbors @{ 21 = @('00-00-5E-00-53-01') } -Addresses @($has)
        Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
        $script:Sleeps | Should -Be 0
        Should -Invoke Test-NucSmbReachable -Times 1 -Exactly
    }

    It 'does not wait at all under -DryRun' {
        Initialize-World -Adapters @($script:Adapter) -Neighbors @{ 21 = @('00-00-5E-00-53-01') } -TentativePolls 1000
        Invoke-NucUsb4StorageRepair -Config $script:Config -WhatIfOnly | Out-Null
        $script:Sleeps | Should -Be 0
        $script:World.Polls | Should -Be 0
    }
}

Describe 'dry run keeps the log off the disk (review finding on #575; the real logger runs here, not a mock)' {
    BeforeEach {
        $script:Log = Join-Path $TestDrive ('logs-' + [guid]::NewGuid().ToString('N') + '\repair.log')
        Initialize-World -Adapters @((New-FakeAdapter 21 'Ethernet 8')) -Neighbors @{ 21 = @('00-00-5E-00-53-01') } -RealLogger
    }

    It 'creates neither the log folder nor the log file under -DryRun, yet still reports what it would do' {
        $out = Invoke-NucRepairMain -ConfigPath $script:Example -LogPath $script:Log -DryRun | Out-String
        $out | Should -Match 'adding 192\.0\.2\.1/30'
        Test-Path -LiteralPath (Split-Path -Parent $script:Log) | Should -BeFalse
        Test-Path -LiteralPath $script:Log | Should -BeFalse
        $script:Calls.Count | Should -Be 0
    }

    It 'positive control: the same run without -DryRun writes the log line' {
        Invoke-NucRepairMain -ConfigPath $script:Example -LogPath $script:Log | Out-Null
        Test-Path -LiteralPath $script:Log | Should -BeTrue
        Get-Content -LiteralPath $script:Log -Raw | Should -Match 'adding 192\.0\.2\.1/30'
    }
}

Describe 'entry points -h, --help and --DryRun (AGENTS.md write-capable script contract)' {
    BeforeEach {
        $script:RunDir = Join-Path $TestDrive ('run-' + [guid]::NewGuid().ToString('N'))
        $script:Log = Join-Path $script:RunDir 'repair.log'
    }

    It 'prints usage and exits 0 for <Flag>, reading no peer file and writing no log' -ForEach @(
        @{ Flag = '-h' }, @{ Flag = '--help' }, @{ Flag = '-Help' }
    ) {
        $out = & pwsh -NoProfile -File $script:Tool $Flag -ConfigPath (Join-Path $TestDrive 'absent.json') -LogPath $script:Log 2>&1 | Out-String
        $LASTEXITCODE | Should -Be 0
        $out | Should -Match 'Usage: Repair-NucUsb4Storage\.ps1'
        Test-Path -LiteralPath $script:RunDir | Should -BeFalse
    }

    It 'accepts <Flag> as a dry-run switch (it reaches the peer-file check, which fails for a missing file) and writes no log' -ForEach @(
        @{ Flag = '-DryRun' }, @{ Flag = '--DryRun' }, @{ Flag = '-WhatIfOnly' }
    ) {
        $out = & pwsh -NoProfile -File $script:Tool $Flag -ConfigPath (Join-Path $TestDrive 'absent.json') -LogPath $script:Log 2>&1 | Out-String
        $LASTEXITCODE | Should -Not -Be 0
        $out | Should -Match 'nuc-storage-peer\.example\.json' -Because 'the flag must bind, not fail as an unknown parameter'
        Test-Path -LiteralPath $script:RunDir | Should -BeFalse
    }

    It 'rejects an unknown double-dash argument' {
        $out = & pwsh -NoProfile -File $script:Tool --frobnicate -ConfigPath $script:Example -LogPath $script:Log 2>&1 | Out-String
        $LASTEXITCODE | Should -Not -Be 0
        $out | Should -Match 'Unknown argument'
        Test-Path -LiteralPath $script:RunDir | Should -BeFalse
    }
}

Describe 'script entry point and privacy' {
    It 'does not run when dot-sourced (a missing peer file would throw if the entry point ran)' {
        $out = & pwsh -NoProfile -Command ". '$script:Tool' -ConfigPath '$(Join-Path $TestDrive 'nope.json')'; 'loaded'" 2>&1 | Out-String
        $out.Trim() | Should -Be 'loaded'
    }

    It 'fails with the example hint when run as a script without a peer description' {
        $missing = Join-Path $TestDrive 'none.json'
        $log = Join-Path $TestDrive 'run.log'
        $out = & pwsh -NoProfile -File $script:Tool -ConfigPath $missing -LogPath $log -WhatIfOnly 2>&1 | Out-String
        $LASTEXITCODE | Should -Not -Be 0
        $out | Should -Match 'nuc-storage-peer\.example\.json'
        Test-Path -LiteralPath $log | Should -BeFalse
    }

    It 'carries no IPv4 literal or MAC address in the script or the example other than documentation values' {
        $docIp = '^192\.0\.2\.\d+$|^198\.51\.100\.\d+$|^203\.0\.113\.\d+$'
        foreach ($file in $script:Tool, $script:Example) {
            $text = Get-Content -LiteralPath $file -Raw
            foreach ($m in [regex]::Matches($text, '\b\d{1,3}(?:\.\d{1,3}){3}\b')) { $m.Value | Should -Match $docIp -Because "$file holds a non-documentation address" }
            foreach ($m in [regex]::Matches($text, '\b[0-9A-Fa-f]{2}(?:[-:][0-9A-Fa-f]{2}){5}\b')) { $m.Value.ToUpperInvariant().Replace(':', '-') | Should -Match '^00-00-5E-00-53-' -Because "$file holds a non-documentation MAC" }
        }
    }

    It 'privacy check can fail: it flags a private address and a real-looking MAC' {
        $docIp = '^192\.0\.2\.\d+$|^198\.51\.100\.\d+$|^203\.0\.113\.\d+$'
        '10.99.99.1' | Should -Not -Match $docIp
        'AA-BB-CC-DD-EE-FF' | Should -Not -Match '^00-00-5E-00-53-'
    }
}
