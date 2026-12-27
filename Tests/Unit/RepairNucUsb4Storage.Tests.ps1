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
        [pscustomobject]@{ ifIndex = $Index; InterfaceGuid = [guid]::NewGuid(); Name = $Name; Status = $Status; InterfaceDescription = $Description; InterfaceAlias = $Name }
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
        Mock Get-NetRoute {
            [pscustomobject]@{ InterfaceIndex=11; DestinationPrefix='0.0.0.0/0' }
            [pscustomobject]@{ InterfaceIndex=12; DestinationPrefix='192.0.2.4/30' }
            if ($script:World.Conflicts) { $script:World.Conflicts }
        }
        Mock Get-NetIPInterface { [pscustomobject]@{ Dhcp = 'Disabled' } }
        Mock Set-NetIPInterface { $script:Calls.Add("Set-NetIPInterface $InterfaceIndex $Dhcp") }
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
            $script:World.Addresses | Where-Object { !$address -or $_.IPAddress -eq $address }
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

Describe 'Read-NucPeerProof' {
    BeforeEach {
        $script:Root = Join-Path ([Environment]::GetFolderPath('CommonApplicationData')) 'pcai-usb4'
        $script:Access = 'O:BAG:BAD:P(A;;FA;;;BA)(A;;FA;;;SY)(A;;FR;;;BU)'
        $script:Pin = 'SHA256:' + ('a' * 43)
        $script:Attr = [IO.FileAttributes]::Normal
        Mock Get-Item { [pscustomobject]@{ Attributes=$script:Attr } } -ParameterFilter { $LiteralPath[0] -like "$script:Root*" }
        Mock Get-Acl {
            $acl = [Security.AccessControl.FileSecurity]::new()
            $acl.SetSecurityDescriptorSddlForm($script:Access)
            $acl
        } -ParameterFilter { $LiteralPath[0] -like "$script:Root*" }
        Mock Get-Content {
            @{pins=@{'storage-peer.example'=$script:Pin}} | ConvertTo-Json
        } -ParameterFilter { $LiteralPath[0] -eq "$script:Root\bin\link-names.json" }
        Mock Invoke-NucResolver { [pscustomobject]@{ Code=0; Data=$Arguments[0] } }
    }

    # Protects SYSTEM execution. Detects using an unrelated executable, mutable hints, or a default pin file.
    # Needs the admin-owned ACL fixture and both mocked resolver invocations in Read-NucPeerProof.
    It 'reads only the protected registry and selected USB4 key file' {
        $proof = Read-NucPeerProof -Server $script:Config.Server
        $proof.Pin | Should -BeExactly $script:Pin
        $proof.Identity | Should -Be 'identity'
        $proof.Resolution | Should -Be 'connect'
        Should -Invoke Invoke-NucResolver -Times 1 -Exactly -ParameterFilter {
            $Exe -eq "$script:Root\bin\pcai-tb.exe" -and
            ($Arguments -join ' ') -eq "connect storage-peer.example --path usb4 --no-routed --no-hint --resolve-only --deadline-ms 6500 --registry $script:Root\bin\link-peers.json --known-hosts $script:Root\bin\link-pins"
        }
    }

    # Protects Read-NucPeerProof from local file substitution. Detects reaching the resolver after any trust failure.
    # Needs a protected ACL as the control and a mock for the native process boundary.
    It 'never executes a resolver after <Case>' -ForEach @(
        @{ Case='non-admin grants'; Reason='*Untrusted resolver permissions*' }
        @{ Case='reparse point'; Reason='*Untrusted resolver path*' }
        @{ Case='missing key'; Reason='*no protected SSH pin*' }
    ) {
        switch ($Case) {
            'non-admin grants' { $script:Access = 'O:BAG:BAD:P(A;;FA;;;BA)(A;;FA;;;BU)' }
            'reparse point' { $script:Attr = [IO.FileAttributes]::ReparsePoint }
            'missing key' { $script:Pin = '' }
        }
        { Read-NucPeerProof -Server $script:Config.Server } | Should -Throw $Reason
        Should -Invoke Invoke-NucResolver -Times 0 -Exactly
    }
}

Describe 'Invoke-NucUsb4StorageRepair' {
    Context 'pinned peer after cable replacement' {
        BeforeEach {
            $usb = New-FakeAdapter 21 'Ethernet 8'
            $changed = '00-00-5E-00-53-02'
            Initialize-World -Adapters @((New-FakeAdapter 11 'Ethernet 7'), $usb) -Neighbors @{ 21 = @($changed) }
            $script:Proof = [pscustomobject]@{
                Pin = 'SHA256:' + ('a' * 43)
                KnownHosts = 'C:/Test Space/link-pins'
                Identity = [pscustomobject]@{
                    ComputerName = [Environment]::MachineName; IsKnownFleetPeer = $true; PeerComputerName = $script:Config.Server
                    PairwiseIpv4 = [pscustomobject]@{ PrefixLength = 30; LocalIpv4Address = '192.0.2.1'; PeerIpv4Address = '192.0.2.2' }
                }
                Resolution = [pscustomobject]@{
                    schema = 'pcai.ssh-resolve/v1'; host = $script:Config.Server; port = 22
                    hostKeyAlias = $script:Config.Server; fingerprint = 'SHA256:' + ('a' * 43)
                    selected = [pscustomobject]@{
                        class = 'usb4'; source = 'usb4-short-link-local'; addr = '[fe80::1%21]:22'
                        interface = [pscustomobject]@{ index = 21; guid = $usb.InterfaceGuid }
                    }
                }
            }
            Mock Read-NucPeerProof { $script:Proof }
            $script:Exchange = [pscustomobject]@{
                ProcessId = 314
                Transcript = "debug1: C:\src\sshconnect.c:verify_host_key():1549 (pid=314): Server host key: ssh-ed25519 $($script:Proof.Pin)`r`n" +
                    "debug1: C:\src\kex.c:kex_input_newkeys():643 (pid=314): SSH2_MSG_NEWKEYS received`r`n"
            }
            Mock Invoke-NucSshProbe { $script:Exchange }
            Mock Get-NetNeighbor {
                if ($InterfaceIndex[0] -eq 21) {
                    [pscustomobject]@{ LinkLayerAddress = '00-00-5E-00-53-02'; State = 'Reachable'; IPAddress = $IPAddress[0] }
                }
            } -ParameterFilter { $IPAddress -and $IPAddress[0] -eq 'fe80::1' }
        }

        # Protects the provisioning boundary in Get-NucPinnedLink. Detects reliance on a public key alone,
        # a banner, another client or a failed exchange. Needs the same valid resolver fixture in every case.
        It 'rejects unauthenticated SSH evidence from <Case> before adding any address' -ForEach @(
            @{ Case='unsigned blob' }, @{ Case='another process' }, @{ Case='untrusted banner' }
            @{ Case='wrong signing key' }, @{ Case='timeout' }
        ) {
            switch ($Case) {
                'unsigned blob' { $script:Exchange.Transcript = $script:Exchange.Transcript.Split("`n")[0] }
                'another process' { $script:Exchange.ProcessId++ }
                'untrusted banner' { $script:Exchange.Transcript = "banner`n" + $script:Exchange.Transcript }
                'wrong signing key' { $script:Exchange.Transcript = $script:Exchange.Transcript.Replace('SHA256:a','SHA256:A') }
                'timeout' { $script:Exchange = $null }
            }
            Invoke-NucUsb4StorageRepair -Config $script:Config -PinnedPeer | Out-Null
            $script:Calls.Count | Should -Be 0
            Should -Invoke Test-NucSmbReachable -Times 0 -Exactly
        }

        # Protects hardware replacement. Detects use of obsolete configured addresses or MAC.
        # Needs a matching scoped SSH proof and two live interfaces in Invoke-NucUsb4StorageRepair.
        It 'uses the current pinned endpoint and derived pair despite a changed MAC' {
            $old = $script:Config.PSObject.Copy()
            $old.LocalIp = '192.0.2.5'
            $old.PeerIp = '192.0.2.6'
            Invoke-NucUsb4StorageRepair -Config $old -PinnedPeer | Out-Null
            $script:Calls | Should -Be @('New-NetIPAddress 21 192.0.2.1/30', 'New-SmbMultichannelConstraint storage-peer.example 21')
            Should -Invoke Read-NucPeerProof -Times 2 -Exactly
            Should -Invoke Invoke-NucSshProbe -Times 2 -Exactly -ParameterFilter {
                $Arguments[-1] -eq 'fe80::1%21' -and $Arguments -contains 'StrictHostKeyChecking=yes' -and
                $Arguments -contains 'HostKeyAlias=storage-peer.example' -and $Arguments -contains 'PreferredAuthentications=none' -and
                $Arguments -contains 'UserKnownHostsFile="C:/Test Space/link-pins"' -and $Arguments -contains 'GlobalKnownHostsFile=none' -and
                $Arguments -contains '-q' -and $Arguments -contains '-N' -and $Arguments -contains 'IdentityAgent=none'
            }
            $old.LocalIp | Should -Be '192.0.2.5'
        }

        # Protects unrelated interfaces. Detects accepting a stale, spoofed, indirect or unscoped peer.
        # Needs the valid Read-NucPeerProof control above with one field corrupted.
        It 'refuses pinned provisioning on <Case>' -ForEach @(
            @{ Case = 'wrong key' }, @{ Case = 'wrong host' }, @{ Case = 'wrong GUID' }, @{ Case = 'wrong zone' }
            @{ Case = 'wrong pair' }, @{ Case = 'LAN path' }, @{ Case = 'foreign route' }, @{ Case = 'foreign owner' }
            @{ Case = 'no peer' }, @{ Case = 'dry run' }
        ) {
            $r = $script:Proof.Resolution
            switch ($Case) {
                'wrong key' { $r.fingerprint = $r.fingerprint.ToUpperInvariant() }
                'wrong host' { $r.host = 'elsewhere.example' }
                'wrong GUID' { $r.selected.interface.guid = [guid]::NewGuid() }
                'wrong zone' { $r.selected.addr = '[fe80::1%11]:22' }
                'wrong pair' { $r.selected.source = 'usb4-pairwise-ipv4'; $r.selected.addr = '192.0.2.6:22' }
                'LAN path' { $r.selected.class = 'lan' }
                'foreign route' { $script:World.Conflicts = @([pscustomobject]@{ InterfaceIndex=11; DestinationPrefix='192.0.2.0/24' }) }
                'foreign owner' { $script:World.Addresses = @([pscustomobject]@{ InterfaceIndex=11; IPAddress='192.0.2.1' }) }
                'no peer' { $script:Proof = $null }
            }
            Invoke-NucUsb4StorageRepair -Config $script:Config -PinnedPeer -DryRun:($Case -eq 'dry run') | Out-Null
            $script:Calls.Count | Should -Be 0
            Should -Invoke Test-NucSmbReachable -Times 0 -Exactly
            if ($Case -eq 'dry run') { Should -Invoke Read-NucPeerProof -Times 0 -Exactly }
        }

        # Protects the second authentication check and rollback in Invoke-NucUsb4StorageRepair.
        # Needs a mock TCP success that changes the selected key before the SMB pin.
        It 'rolls back its own addition after peer identity changes mid-probe' {
            Mock Test-NucSmbReachable { $script:Proof.Resolution.fingerprint = 'SHA256:other'; $true }
            Invoke-NucUsb4StorageRepair -Config $script:Config -PinnedPeer | Out-Null
            $script:Calls | Should -Be @('New-NetIPAddress 21 192.0.2.1/30', 'Remove-NetIPAddress')
            $script:World.Addresses.Count | Should -Be 0
        }

        # Protects the steady-state IPv4 path. Detects a resolver that recognizes only scoped IPv6.
        # Needs a previously provisioned direct pair and fresh key in Get-NucPinnedLink.
        It 'accepts a pinned IPv4 winner without reassigning the existing address' {
            $script:Proof.Resolution.selected.source = 'usb4-pairwise-ipv4'
            $script:Proof.Resolution.selected.addr = '192.0.2.2:22'
            $script:World.Addresses = @([pscustomobject]@{ InterfaceIndex=21; IPAddress='192.0.2.1'; PrefixLength=30; AddressState='Preferred' })
            Invoke-NucUsb4StorageRepair -Config $script:Config -PinnedPeer | Out-Null
            $script:Calls | Should -Be @('New-SmbMultichannelConstraint storage-peer.example 21')
            Should -Invoke Read-NucPeerProof -Times 2 -Exactly
        }

        # Protects a recycled ifIndex in the rollback path of Invoke-NucUsb4StorageRepair.
        # Needs an SMB failure that replaces the selected adapter with a new GUID at the same index.
        It 'never rolls back an address on a replacement adapter' {
            Mock Test-NucSmbReachable {
                $script:World.Adapters = @((New-FakeAdapter 21 'Ethernet 9'))
                $false
            }
            { Invoke-NucUsb4StorageRepair -Config $script:Config -PinnedPeer } | Should -Throw '*changed during rollback*'
            $script:Calls | Should -Be @('New-NetIPAddress 21 192.0.2.1/30')
        }

        # Protects the preexisting DHCP setting. Detects an exception escaping cleanup.
        # Needs a successful probe followed by a mocked SMB constraint error in Invoke-NucUsb4StorageRepair.
        It 'restores DHCP and removes the new address if the SMB pin fails' {
            Mock Get-NetIPInterface { [pscustomobject]@{ Dhcp = 'Enabled' } }
            Mock New-SmbMultichannelConstraint { throw 'SMB provider unavailable' }
            { Invoke-NucUsb4StorageRepair -Config $script:Config -PinnedPeer } | Should -Throw '*provider unavailable*'
            $script:Calls | Should -Be @('New-NetIPAddress 21 192.0.2.1/30', 'Remove-NetIPAddress', 'Set-NetIPInterface 21 Enabled')
        }

        # Protects independent rollback in Invoke-NucUsb4StorageRepair. Detects lost cleanup errors and a disabled DHCP client.
        # Needs an unusable peer on an originally DHCP-enabled link and a failing provider during cleanup.
        It 'still attempts DHCP restoration and reports <Case> during rollback' -ForEach @(
            @{ Case='address lookup failed' }, @{ Case='address removal failed' }, @{ Case='both failed' }
        ) {
            $script:World.Reachable = $false
            Mock Get-NetIPInterface { [pscustomobject]@{ Dhcp = 'Enabled' } }
            if ($Case -eq 'address lookup failed') {
                Mock Get-NetIPAddress { throw 'address lookup failed' } -ParameterFilter { $PolicyStore -eq 'ActiveStore' }
            }
            else {
                Mock Remove-NetIPAddress { throw 'address removal failed' }
                if ($Case -eq 'both failed') { Mock Set-NetIPInterface { throw 'DHCP restore failed' } }
            }
            $expected = if ($Case -eq 'both failed') { '*address removal failed*DHCP restore failed*' } else { "*$Case*" }
            { Invoke-NucUsb4StorageRepair -Config $script:Config -PinnedPeer } | Should -Throw $expected
            Should -Invoke Set-NetIPInterface -Times 1 -Exactly -ParameterFilter {
                $InterfaceIndex -eq 21 -and $Dhcp -eq 'Enabled' -and $PolicyStore -eq 'ActiveStore'
            }
        }

        # Protects the second GUID check in Invoke-NucUsb4StorageRepair. Detects DHCP changes to a replacement.
        # Needs an interface swap after address removal but before DHCP restoration.
        It 'leaves DHCP untouched if the interface changes during address cleanup' {
            $script:World.Reachable = $false
            Mock Get-NetIPInterface { [pscustomobject]@{ Dhcp = 'Enabled' } }
            Mock Remove-NetIPAddress { $script:World.Adapters = @((New-FakeAdapter 21 'Ethernet 9')) }
            { Invoke-NucUsb4StorageRepair -Config $script:Config -PinnedPeer } | Should -Throw '*changed during rollback*'
            Should -Invoke Remove-NetIPAddress -Times 1 -Exactly
            Should -Invoke Set-NetIPInterface -Times 0 -Exactly
        }
    }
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

        # Protects unknown and foreign address owners, even with a matching neighbor.
        # Detects removing an unproven stale address. Needs the mocked IP inventory for Invoke-NucUsb4StorageRepair.
        It 'preserves a local address outside the selected USB4 adapter' {
            $stale = [pscustomobject]@{ InterfaceIndex = 7; IPAddress = '192.0.2.1'; InterfaceAlias = 'Ethernet 3' }
            Initialize-World -Adapters @($script:Adapter) -Neighbors @{ 21 = @('00-00-5E-00-53-01') } -Addresses @($stale)
            Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
            $script:Calls.Count | Should -Be 0
            $script:World.Addresses[0].InterfaceIndex | Should -Be 7
            Should -Invoke Test-NucSmbReachable -Times 0 -Exactly
        }

        # Protects a sole adapter cabled to the wrong machine. Detects transient address assignment.
        # Needs no matching neighbor and no owner in the Invoke-NucUsb4StorageRepair fixture.
        It 'never provisions a sole USB4 link without peer evidence' {
            Initialize-World -Adapters @($script:Adapter)
            Invoke-NucUsb4StorageRepair -Config $script:Config | Out-Null
            $script:Calls.Count | Should -Be 0
            Should -Invoke Test-NucSmbReachable -Times 0 -Exactly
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
