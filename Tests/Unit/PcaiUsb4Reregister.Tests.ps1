# Controls for re-applying this host's USB4 registration after an adapter instance change
# (docs/networking/ssh-resolution.md, Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1) and for
# the Register-ThunderboltPeer hotplug trigger. In-memory adapters, mocked providers and temporary
# directories only: no address, route or task on the host changes.
# Review register: Tests/Unit/ssh-resolver-review.json.

BeforeAll {
    . (Join-Path $PSScriptRoot '..\Helpers\Import-PcaiTestModule.ps1')
    Remove-PcaiTestModule
    $repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
    . (Join-Path $repoRoot 'Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1')
    . (Join-Path $repoRoot 'Modules/PC-AI.Drivers/Public/Register-ThunderboltPeer.ps1')

    $script:OldGuid = '11111111-0000-0000-0000-000000000001'
    $script:NewGuid = '22222222-0000-0000-0000-000000000002'
    $script:Identity = [pscustomobject]@{ ComputerName = 'dtm-carbon-two'; LinkLocal = @('fe80::5e:53:6', 'fe80::d700:41ed:328b:b511'); Ula = @('fd00:db8:1::9') }
    $script:RegisteredAddresses = $script:Identity.LinkLocal + $script:Identity.Ula
    $script:UlaToPeer = @{ 'fd00:db8:1::4/128' = 'dtm-p1gen9'; 'fd00:db8:1::5/128' = 'dtm-p1gen7' }
    function New-Adapter {
        param([string]$Guid, [int]$Index, [string]$Status = 'Up', [string]$Mac = '02-00-00-00-00-09')
        [pscustomobject]@{ Guid = $Guid; Mac = $Mac; InterfaceIndex = $Index; Status = $Status; Name = "Ethernet $Index"; Description = 'USB4(TM) P2P Network Adapter'; Ipv4 = @(); Forwarding = 'Disabled'; LinkSpeed = '20 Gbps' }
    }
    function New-V6 {
        param([string[]]$Addresses = @(), [string[]]$HostRoutes = @())
        [pscustomobject]@{ Addresses = $Addresses; HostRoutes = $HostRoutes }
    }
    $script:Ledger = @([pscustomobject]@{ guid = $script:OldGuid; mac = '02-00-00-00-00-01'; ifIndex = 6; routes = @('fd00:db8:1::4/128') })
}

AfterAll { Remove-PcaiTestModule }

Describe 'Compare-PcaiUsb4Instance' -Tag 'Unit', 'Portable' {
    # Protects owner replacement when a lower-index secondary survives. Detects
    # retrying the higher GUID alone, premature route credit, or trying to move
    # ULAs from a disconnected owner. Needs two in-memory ports and the ledger.
    # Breadcrumb: Compare-PcaiUsb4Instance and Get-PcaiReregisterPlan.
    It 'includes the native owner candidate on replug without granting it ownership before readback' {
        $survivor = '44444444-0000-0000-0000-000000000004'
        $ledger = @($script:Ledger[0], [pscustomobject]@{ guid=$survivor; mac='x'; ifIndex=4; routes=@() })
        $adapters = @((New-Adapter $script:NewGuid 21), (New-Adapter $survivor 4))
        $v6 = @{ 4 = (New-V6 -Addresses $script:Identity.LinkLocal)
                 21 = (New-V6) }
        $compare = { Compare-PcaiUsb4Instance -Ledger $ledger -Adapter $adapters -Ipv6State $v6 -LocalIdentity $script:Identity -UlaToPeer $script:UlaToPeer }
        $plan = { Get-PcaiReregisterPlan -Comparison (& $compare) -UlaToPeer $script:UlaToPeer }
        $both = @('register', '--apply', '--compact', '--repair-adapter', $script:NewGuid, '--repair-adapter', $survivor)
        (& $plan)[0].Arguments | Should -Be $both
        $candidate = (& $compare).Adapters[1]
        $candidate.UlaOwner | Should -BeFalse
        $candidate.Registered | Should -BeFalse
        $ledger = Update-PcaiInstanceLedger -Comparison (& $compare) -UlaToPeer $script:UlaToPeer
        (& $plan)[0].Arguments | Should -Be $both
        $v6[21] = New-V6 -Addresses $script:Identity.LinkLocal
        $v6[4] = New-V6 -Addresses $script:RegisteredAddresses -HostRoutes $script:Ledger[0].routes
        (& $plan).Count | Should -Be 0
        # No repair exists on a fresh baseline. With a disconnected holder, the
        # replacement still gets its LLAs without electing a second owner.
        $ledger = @()
        $v6[4] = New-V6 -Addresses $script:Identity.LinkLocal
        (& $plan).Count | Should -Be 0
        $ledger = @($script:Ledger[0], [pscustomobject]@{ guid=$survivor; mac='x'; ifIndex=4; routes=@() })
        $adapters += New-Adapter $script:OldGuid 6 -Status 'Disconnected'
        $v6[6] = New-V6 -Addresses $script:RegisteredAddresses
        (& $plan)[0].Arguments | Should -Be @('register', '--apply', '--compact', '--repair-adapter', $script:NewGuid)
        # A partial, higher-index holder retains priority over an empty lower
        # port even without any route debt. Never elect across split ULAs.
        $identity = [pscustomobject]@{ LinkLocal=$script:Identity.LinkLocal; Ula=@('fd00:db8:1::9','fd00:db8:1::19') }
        $old = [pscustomobject]@{ guid=$survivor; mac='x'; ifIndex=21; routes=@() }
        $adapters = @((New-Adapter $script:NewGuid 4), (New-Adapter $survivor 21))
        $v6[4] = New-V6
        $v6[21] = New-V6 -Addresses ($identity.LinkLocal + $identity.Ula[0])
        $partial = { Compare-PcaiUsb4Instance -Ledger @($old) -Adapter $adapters -Ipv6State $v6 -LocalIdentity $identity }
        (Get-PcaiReregisterPlan -Comparison (& $partial))[0].Arguments | Should -Be $both
        $v6[4] = New-V6 -Addresses ($identity.LinkLocal + $identity.Ula[1])
        @((& $partial).Adapters | Where-Object UlaOwnerRepair).Count | Should -Be 0
    }

    # Protects carried route recovery when the replacement has scoped LLAs only.
    # Detects selecting just that secondary or touching the owner for an LLA-only
    # repair. Needs an absent GUID and two live ports. Breadcrumb: Get-PcaiReregisterPlan.
    It 'includes the sole active owner for inherited route debt but not missing LLAs alone' {
        $owner = '33333333-0000-0000-0000-000000000003'
        $ledger = @($script:Ledger[0], [pscustomobject]@{ guid=$owner; mac='x'; ifIndex=21; routes=@() })
        $adapters = @((New-Adapter $script:NewGuid 4), (New-Adapter $owner 21))
        $v6 = @{ 4 = (New-V6 -Addresses $script:Identity.LinkLocal)
                 21 = (New-V6 -Addresses $script:RegisteredAddresses) }
        $compare = { Compare-PcaiUsb4Instance -Ledger $ledger -Adapter $adapters -Ipv6State $v6 -LocalIdentity $script:Identity -UlaToPeer $script:UlaToPeer }
        $pending = & $compare
        $pending.Adapters[0].NeedsRepair | Should -BeTrue
        $pending.Adapters[1].NeedsRepair | Should -BeFalse
        $register = (Get-PcaiReregisterPlan -Comparison $pending -UlaToPeer $script:UlaToPeer)[0]
        $register.Arguments | Should -Be @('register', '--apply', '--compact', '--repair-adapter', $script:NewGuid, '--repair-adapter', $owner)
        $v6[21] = New-V6 -Addresses $script:RegisteredAddresses -HostRoutes $script:Ledger[0].routes
        (Get-PcaiReregisterPlan -Comparison (& $compare) -UlaToPeer $script:UlaToPeer).Count | Should -Be 0
        $v6[4] = New-V6
        (Get-PcaiReregisterPlan -Comparison (& $compare) -UlaToPeer $script:UlaToPeer)[0].Arguments | Should -Be @('register', '--apply', '--compact', '--repair-adapter', $script:NewGuid)
    }

    # Protects Windows per-port LLAs and a single active owner of both host ULAs.
    # Detects repeated ULA repairs on a secondary and false success with a missing LLA,
    # incomplete owner or route solely on the secondary. Needs in-memory adapter and
    # ledger fixtures. Breadcrumb: Invoke-PcaiLinkHealth.ps1::Compare-PcaiUsb4Instance.
    It 'accepts a secondary with all link-local addresses only while its owner is complete' {
        $adapters = @((New-Adapter $script:NewGuid 4), (New-Adapter $script:OldGuid 6))
        $route = $script:Ledger[0].routes
        $identity = [pscustomobject]@{ LinkLocal = $script:Identity.LinkLocal; Ula = @('fd00:db8:1::9', 'fd00:db8:1::19') }
        $v6 = @{ 6 = (New-V6 -Addresses ($identity.LinkLocal + $identity.Ula) -HostRoutes $route)
                 4 = (New-V6 -Addresses $identity.LinkLocal) }
        $compare = { Compare-PcaiUsb4Instance -Ledger $script:Ledger -Adapter $adapters -Ipv6State $v6 -LocalIdentity $identity -UlaToPeer $script:UlaToPeer }
        $healthy = & $compare
        $healthy.Adapters[0].RepairComplete | Should -BeTrue
        (Get-PcaiReregisterPlan -Comparison $healthy).Count | Should -Be 0
        (Update-PcaiInstanceLedger -Comparison $healthy -UlaToPeer $script:UlaToPeer)[0].pendingRepair | Should -BeFalse
        $v6[4] = New-V6 -Addresses @($identity.LinkLocal[0])
        (& $compare).Adapters[0].Missing | Should -Be $identity.LinkLocal[1]
        $v6[4] = New-V6 -Addresses $identity.LinkLocal -HostRoutes $route
        $v6[6] = New-V6 -Addresses ($identity.LinkLocal + $identity.Ula)
        (& $compare).Adapters[1].RoutesMissing | Should -Be $route
        $v6[6] = New-V6 -Addresses ($identity.LinkLocal + $identity.Ula[0])
        (& $compare).Adapters[0].RepairComplete | Should -BeFalse
        $v6[4] = New-V6 -Addresses ($identity.LinkLocal + $identity.Ula[1])
        (& $compare).Adapters[0].Registered | Should -BeFalse
        $v6[4] = New-V6 -Addresses $identity.LinkLocal
        $v6[6] = New-V6 -Addresses ($identity.LinkLocal + $identity.Ula)
        $adapters[1].Status = 'Disconnected'
        (& $compare).Adapters[0].Registered | Should -BeFalse
    }

    # Protects: a replug (old GUID gone, new GUID at a new ifIndex, no local addresses) is
    # classified as a new, unregistered instance with the replaced instance kept for carry-forward.
    # Detects: the #459 failure going unnoticed because no route plan exists on the host.
    # Needs: nothing (in-memory). Breadcrumb: Invoke-PcaiLinkHealth.ps1::Compare-PcaiUsb4Instance.
    It 'classifies a replugged adapter as a new unregistered instance and lists the replaced one' {
        $c = Compare-PcaiUsb4Instance -Ledger $script:Ledger -Adapter @(New-Adapter $script:NewGuid 23) -Ipv6State @{ 23 = (New-V6 -Addresses @('fe80::f21c:71ff:fe93:eb7b')) } -LocalIdentity $script:Identity
        $c.Adapters[0].Instance | Should -Be 'New'
        $c.Adapters[0].Registered | Should -BeFalse
        $c.Adapters[0].Missing | Should -Be $script:RegisteredAddresses
        $c.Replaced.guid | Should -Be $script:OldGuid
    }

    # Protects: an unchanged, registered adapter is Same/Registered and a first run is Unknown.
    # Detects: re-registering on every run, or acting before any baseline exists. Needs: nothing.
    # Breadcrumb: Compare-PcaiUsb4Instance.
    It 'reports Same for a registered adapter and Unknown without a ledger' {
        $v6 = @{ 6 = (New-V6 -Addresses $script:RegisteredAddresses) }
        $same = Compare-PcaiUsb4Instance -Ledger $script:Ledger -Adapter @(New-Adapter $script:OldGuid 6) -Ipv6State $v6 -LocalIdentity $script:Identity
        $same.Adapters[0].Instance | Should -Be 'Same'
        $same.Adapters[0].Registered | Should -BeTrue
        (Compare-PcaiUsb4Instance -Ledger @() -Adapter @(New-Adapter $script:NewGuid 23) -Ipv6State @{} -LocalIdentity $script:Identity).Adapters[0].Instance | Should -Be 'Unknown'
    }
}

Describe 'Get-PcaiReregisterPlan' -Tag 'Unit', 'Portable' {
    # Protects: a replugged adapter stays pending until its own ULA and the carried route exist.
    # Detects: completed recovery with only the link-local addresses. Needs: in-memory USB4 data.
    # Breadcrumb: Compare-PcaiUsb4Instance, Update-PcaiInstanceLedger, Get-PcaiReregisterPlan.
    It 'keeps a repair pending until its local ULA is restored' {
        $adapters = @(New-Adapter $script:NewGuid 23)
        $routes = $script:Ledger[0].routes
        $v6 = @{ 23 = (New-V6 -Addresses $script:Identity.LinkLocal -HostRoutes $routes) }
        $before = Compare-PcaiUsb4Instance -Ledger $script:Ledger -Adapter $adapters -Ipv6State $v6 -LocalIdentity $script:Identity -UlaToPeer $script:UlaToPeer
        $before.Adapters[0].Registered | Should -BeFalse
        $before.Adapters[0].RepairComplete | Should -BeFalse
        $before.Adapters[0].Missing | Should -Be $script:Identity.Ula
        $before.Adapters[0].RoutesMissing.Count | Should -Be 0

        $pending = Update-PcaiInstanceLedger -Comparison $before -UlaToPeer $script:UlaToPeer
        $pending[0].pendingRepair | Should -BeTrue
        $retry = Compare-PcaiUsb4Instance -Ledger $pending -Adapter $adapters -Ipv6State $v6 -LocalIdentity $script:Identity -UlaToPeer $script:UlaToPeer
        $retry.Adapters[0].Instance | Should -Be 'PendingRepair'
        $steps = Get-PcaiReregisterPlan -Comparison $retry -UlaToPeer $script:UlaToPeer
        $steps.Count | Should -Be 1
        $steps[0].Guid | Should -Be $script:NewGuid

        $v6[23] = New-V6 -Addresses ($script:Identity.LinkLocal + $script:Identity.Ula) -HostRoutes $routes
        $done = Compare-PcaiUsb4Instance -Ledger $pending -Adapter $adapters -Ipv6State $v6 -LocalIdentity $script:Identity -UlaToPeer $script:UlaToPeer
        $done.Adapters[0].RepairComplete | Should -BeTrue
        (Update-PcaiInstanceLedger -Comparison $done -UlaToPeer $script:UlaToPeer)[0].pendingRepair | Should -BeFalse
        (Get-PcaiReregisterPlan -Comparison $done -UlaToPeer $script:UlaToPeer).Count | Should -Be 0
    }

    # Protects: one native discovery round can repair two links without rewriting a healthy third.
    # Detects: an unrestricted apply or a historical peer hint. Needs: in-memory USB4 adapters.
    # Breadcrumb: Get-PcaiReregisterPlan.
    It 'passes only pending adapter GUIDs to one native repair' {
        $other = '33333333-0000-0000-0000-000000000003'
        $adapters = @((New-Adapter $script:OldGuid 6), (New-Adapter $script:NewGuid 23), (New-Adapter $other 24))
        $v6 = @{ 6 = (New-V6 -Addresses $script:RegisteredAddresses -HostRoutes @('fd00:db8:1::4/128')) }
        $comparison = Compare-PcaiUsb4Instance -Ledger $script:Ledger -Adapter $adapters -Ipv6State $v6 -LocalIdentity $script:Identity -UlaToPeer $script:UlaToPeer
        $steps = Get-PcaiReregisterPlan -Comparison $comparison -UlaToPeer $script:UlaToPeer
        $steps.Count | Should -Be 1
        $steps[0].Arguments | Should -Be @('register', '--apply', '--compact', '--repair-adapter', $script:NewGuid, '--repair-adapter', $other)
        $steps[0].Arguments | Should -Not -Contain $script:OldGuid
        $steps[0].Arguments | Should -Not -Contain '--peer'
    }

    # Protects: discovery-driven repair prunes the old route after verified readback.
    # Detects: heuristic peer assignment or withdrawal before the working route is present.
    # Needs: mocked native report and route observations. Breadcrumb: Get-PcaiReregisterWithdrawalPlan.
    It 'withdraws the old route only after a unique live binding and replacement readback' {
        $adapters = @((New-Adapter $script:NewGuid 23), (New-Adapter $script:OldGuid 6 -Status 'Disconnected'))
        $v6 = @{ 23 = (New-V6); 6 = (New-V6 -Addresses $script:RegisteredAddresses -HostRoutes @('fd00:db8:1::4/128', 'fd00:db8:100::99/128')) }
        $ledger = @($script:Ledger[0], [pscustomobject]@{ guid = 'gone'; mac = 'x'; ifIndex = 9; routes = @() })
        $c = Compare-PcaiUsb4Instance -Ledger $ledger -Adapter $adapters -Ipv6State $v6 -LocalIdentity $script:Identity
        $steps = Get-PcaiReregisterPlan -Comparison $c -UlaToPeer $script:UlaToPeer
        $register = @($steps | Where-Object Kind -eq 'Register')
        $register.Count | Should -Be 1
        $register[0].Arguments | Should -Be @('register', '--apply', '--compact', '--repair-adapter', $script:NewGuid)
        @($steps | Where-Object Kind -eq 'Withdraw').Count | Should -Be 0

        $report = [pscustomobject]@{
            Adapters = @([pscustomobject]@{ InterfaceIndex = 23; AdapterGuid = $script:NewGuid }, [pscustomobject]@{ InterfaceIndex = 6; AdapterGuid = $script:OldGuid })
            DiscoveredPeers = @(
                [pscustomobject]@{ InterfaceIndex = 23; PeerName = 'dtm-p1gen9'; VerifiedHandshake = $true; IsKnownFleetPeer = $true }
                [pscustomobject]@{ InterfaceIndex = 6; PeerName = 'dtm-p1gen9'; VerifiedHandshake = $false; IsKnownFleetPeer = $true }
            )
        }
        $bindings = @(Get-PcaiVerifiedUsb4Bindings -Report $report)
        @(Get-PcaiReregisterWithdrawalPlan -Before $c -After $c -Bindings $bindings -UlaToPeer $script:UlaToPeer).Count | Should -Be 0
        $v6[23] = New-V6 -Addresses $script:RegisteredAddresses -HostRoutes @('fd00:db8:1::4/128')
        $after = Compare-PcaiUsb4Instance -Ledger $ledger -Adapter $adapters -Ipv6State $v6 -LocalIdentity $script:Identity
        @(Get-PcaiReregisterWithdrawalPlan -Before $c -After $after -UlaToPeer $script:UlaToPeer).Count | Should -Be 0
        $ambiguous = $bindings + [pscustomobject]@{ InterfaceIndex = 6; Guid = $script:OldGuid; Peer = 'dtm-p1gen9' }
        @(Get-PcaiReregisterWithdrawalPlan -Before $c -After $after -Bindings $ambiguous -UlaToPeer $script:UlaToPeer).Count | Should -Be 0
        $withdraw = @(Get-PcaiReregisterWithdrawalPlan -Before $c -After $after -Bindings $bindings -UlaToPeer $script:UlaToPeer)
        $withdraw.Count | Should -Be 1
        $withdraw[0].Prefix | Should -Be 'fd00:db8:1::4/128'
        $withdraw[0].InterfaceIndex | Should -Be 6
        $withdraw[0].BoundGuid | Should -Be $script:NewGuid
    }

    # Protects: an ambiguous carry (two peers) never guesses: discovery binds peers instead.
    # Detects: a /128 route for one peer installed on the link to another. Needs: nothing.
    # Breadcrumb: Get-PcaiReregisterPlan.
    # Protects: the vetted registry is passed to pcai-tb, so it cannot fall back to a cwd-ancestor
    # or user-checkout registry. Detects: a SYSTEM apply deriving addresses from a user-writable
    # file. Needs: nothing. Breadcrumb: Get-PcaiReregisterPlan.
    It 'passes the vetted registry to every register step' {
        $c = Compare-PcaiUsb4Instance -Ledger $script:Ledger -Adapter @(New-Adapter $script:NewGuid 23) -Ipv6State @{ 23 = (New-V6) } -LocalIdentity $script:Identity
        $steps = Get-PcaiReregisterPlan -Comparison $c -UlaToPeer $script:UlaToPeer -RegistryPath 'C:\ProgramData\pcai-usb4\thunderbolt-peers.json'
        $steps[0].Arguments[-2..-1] | Should -Be @('--registry', 'C:\ProgramData\pcai-usb4\thunderbolt-peers.json')
    }

    # Protects: historical routes do not authorize a peer binding on either of two new links.
    # Detects: one historical peer being explicitly assigned to both links with empty discovery.
    # Needs: only in-memory adapters. Breadcrumb: Get-PcaiReregisterPlan.
    It 'lets native discovery decide instead of binding one historical peer to two new adapters' {
        $other = '33333333-0000-0000-0000-000000000003'
        $adapters = @((New-Adapter $script:NewGuid 23), (New-Adapter $other 24))
        $comparison = Compare-PcaiUsb4Instance -Ledger $script:Ledger -Adapter $adapters -LocalIdentity $script:Identity -UlaToPeer $script:UlaToPeer
        $steps = Get-PcaiReregisterPlan -Comparison $comparison -UlaToPeer $script:UlaToPeer
        @($steps | Where-Object Kind -eq 'Withdraw').Count | Should -Be 0
        @($steps | Where-Object Kind -eq 'Register').Count | Should -Be 1
        $steps[0].Arguments | Should -Be @('register', '--apply', '--compact', '--repair-adapter', $script:NewGuid, '--repair-adapter', $other)
        $steps[0].CarriedPeers | Should -Be @('dtm-p1gen9')
        @((Update-PcaiInstanceLedger -Comparison $comparison -UlaToPeer $script:UlaToPeer) | Where-Object pendingRepair).Count | Should -Be 2
    }

    It 'falls back to discovery when the replaced instances carried more than one peer' {
        $ledger = @([pscustomobject]@{ guid = $script:OldGuid; mac = 'x'; ifIndex = 6; routes = @('fd00:db8:1::4/128', 'fd00:db8:1::5/128') })
        $c = Compare-PcaiUsb4Instance -Ledger $ledger -Adapter @(New-Adapter $script:NewGuid 23) -Ipv6State @{ 23 = (New-V6) } -LocalIdentity $script:Identity
        $steps = Get-PcaiReregisterPlan -Comparison $c -UlaToPeer $script:UlaToPeer
        $steps.Count | Should -Be 1
        $steps[0].Arguments | Should -Be @('register', '--apply', '--compact', '--repair-adapter', $script:NewGuid)
        $steps[0].CarriedPeers | Should -Be @('dtm-p1gen7', 'dtm-p1gen9')
    }

    # Protects: no step for a registered adapter (addresses and carried peer route present), a
    # down adapter, or a first observation.
    # Detects: churn on healthy links and acting without a baseline. Needs: nothing.
    # Breadcrumb: Get-PcaiReregisterPlan.
    It 'plans nothing for registered, down or first-seen adapters' {
        $registered = Compare-PcaiUsb4Instance -Ledger $script:Ledger -Adapter @(New-Adapter $script:NewGuid 23) -Ipv6State @{ 23 = (New-V6 -Addresses $script:RegisteredAddresses -HostRoutes @('fd00:db8:1::4/128')) } -LocalIdentity $script:Identity
        (Get-PcaiReregisterPlan -Comparison $registered -UlaToPeer $script:UlaToPeer).Count | Should -Be 0
        $down = Compare-PcaiUsb4Instance -Ledger $script:Ledger -Adapter @(New-Adapter $script:NewGuid 23 -Status 'Disconnected') -Ipv6State @{ 23 = (New-V6) } -LocalIdentity $script:Identity
        (Get-PcaiReregisterPlan -Comparison $down -UlaToPeer $script:UlaToPeer).Count | Should -Be 0
        $first = Compare-PcaiUsb4Instance -Ledger @() -Adapter @(New-Adapter $script:NewGuid 23) -Ipv6State @{ 23 = (New-V6) } -LocalIdentity $script:Identity
        (Get-PcaiReregisterPlan -Comparison $first -UlaToPeer $script:UlaToPeer).Count | Should -Be 0
    }
}

Describe 'Get-PcaiReregisterDecision' -Tag 'Unit', 'Portable' {
    # Protects: re-registration applies only under every Apply gate the route-plan apply uses,
    # plus an admin-owned pcai-tb. Detects: a user-writable binary or root reaching a SYSTEM
    # apply, or Observe mode changing addresses. Needs: nothing. Breadcrumb: Get-PcaiReregisterDecision.
    It 'refuses unless every gate passes' -TestCases @(
        @{ Case = 'observe'; Mode = 'Observe'; Elevated = $true; Enabled = $true; Root = $true; Binary = $true; Win = $true; Registry = $true; Expect = $false }
        @{ Case = 'policy off'; Mode = 'Apply'; Elevated = $true; Enabled = $false; Root = $true; Binary = $true; Win = $true; Registry = $true; Expect = $false }
        @{ Case = 'not elevated'; Mode = 'Apply'; Elevated = $false; Enabled = $true; Root = $true; Binary = $true; Win = $true; Registry = $true; Expect = $false }
        @{ Case = 'untrusted root'; Mode = 'Apply'; Elevated = $true; Enabled = $true; Root = $false; Binary = $true; Win = $true; Registry = $true; Expect = $false }
        @{ Case = 'user binary'; Mode = 'Apply'; Elevated = $true; Enabled = $true; Root = $true; Binary = $false; Win = $true; Registry = $true; Expect = $false }
        @{ Case = 'linux'; Mode = 'Apply'; Elevated = $true; Enabled = $true; Root = $true; Binary = $true; Win = $false; Registry = $true; Expect = $false }
        @{ Case = 'user registry'; Mode = 'Apply'; Elevated = $true; Enabled = $true; Root = $true; Binary = $true; Win = $true; Registry = $false; Expect = $false }
        @{ Case = 'all gates'; Mode = 'Apply'; Elevated = $true; Enabled = $true; Root = $true; Binary = $true; Win = $true; Registry = $true; Expect = $true }
    ) {
        $policy = [pscustomobject]@{ Enabled = $Enabled; Reason = 'policy fixture' }
        $step = [pscustomobject]@{ Kind = 'Register' }
        (Get-PcaiReregisterDecision -RunMode $Mode -Elevated $Elevated -Policy $policy -RootTrusted $Root -BinaryTrusted $Binary -RegistryTrusted $Registry -Steps @($step) -IsWindowsHost $Win).Apply | Should -Be $Expect
    }
}

Describe 'Re-registration ledger and journal' -Tag 'Unit', 'Portable' {
    # Protects: a new instance with no routes yet inherits the replaced instance's routes, so a
    # run that cannot apply (Observe, gates closed) does not lose the peer for the next run.
    # Detects: the carry-forward evaporating after one observation. Needs: nothing.
    # Breadcrumb: Update-PcaiInstanceLedger.
    It 'keeps the replaced routes on the unregistered new instance' {
        $c = Compare-PcaiUsb4Instance -Ledger $script:Ledger -Adapter @(New-Adapter $script:NewGuid 23) -Ipv6State @{ 23 = (New-V6) } -LocalIdentity $script:Identity
        $ledger = Update-PcaiInstanceLedger -Comparison $c
        $ledger.Count | Should -Be 1
        $ledger[0].guid | Should -Be $script:NewGuid
        $ledger[0].routes | Should -Be @('fd00:db8:1::4/128')
    }

    # Protects: a new instance stays pending repair in the ledger until it carries this host's
    # registration, so a run that saw it disconnected, or whose repair was refused or failed, does
    # not turn it into a 'Same' instance that is never planned again (codex review of #466).
    # Detects: a replugged link that stays unregistered forever after one unlucky run.
    # Needs: nothing. Breadcrumb: Update-PcaiInstanceLedger, Compare-PcaiUsb4Instance, Get-PcaiReregisterPlan.
    It 'still plans a repair on a later run after the new instance was down or its repair failed' -TestCases @(
        @{ Case = 'disconnected when first seen'; FirstStatus = 'Disconnected' }
        @{ Case = 'repair refused or failed'; FirstStatus = 'Up' }
    ) {
        $first = Compare-PcaiUsb4Instance -Ledger $script:Ledger -Adapter @(New-Adapter $script:NewGuid 23 -Status $FirstStatus) -Ipv6State @{ 23 = (New-V6) } -LocalIdentity $script:Identity
        $ledger = Update-PcaiInstanceLedger -Comparison $first
        $ledger[0].pendingRepair | Should -BeTrue
        $second = Compare-PcaiUsb4Instance -Ledger $ledger -Adapter @(New-Adapter $script:NewGuid 23) -Ipv6State @{ 23 = (New-V6) } -LocalIdentity $script:Identity
        $second.Adapters[0].Instance | Should -Be 'PendingRepair'
        $steps = Get-PcaiReregisterPlan -Comparison $second -UlaToPeer $script:UlaToPeer
        $steps.Count | Should -Be 1
        $steps[0].Arguments | Should -Be @('register', '--apply', '--compact', '--repair-adapter', $script:NewGuid)
        $steps[0].CarriedPeers | Should -Be @('dtm-p1gen9')
        # Once registration restored the addresses and the carried peer route, the pending flag
        # clears and nothing more is planned (addresses alone are not enough: codex review of #466).
        $done = Compare-PcaiUsb4Instance -Ledger $ledger -Adapter @(New-Adapter $script:NewGuid 23) -Ipv6State @{ 23 = (New-V6 -Addresses $script:RegisteredAddresses -HostRoutes @('fd00:db8:1::4/128')) } -LocalIdentity $script:Identity
        (Update-PcaiInstanceLedger -Comparison $done)[0].pendingRepair | Should -BeFalse
        (Get-PcaiReregisterPlan -Comparison $done -UlaToPeer $script:UlaToPeer).Count | Should -Be 0
    }

    # Protects: a pcai-tb that is not admin-owned is never executed by a privileged run (Apply
    # mode, or any elevated run), not even for the read-only `identity` call that precedes the
    # custody check of the apply decision (codex review of #466). Detects: a user-writable
    # ~/bin or configured binary running as SYSTEM. Needs: Windows; every provider mocked.
    # Breadcrumb: Invoke-PcaiReregisterCheck.
    It 'never executes a non-admin-owned pcai-tb in a privileged run (<Case>)' -Skip:(-not $IsWindows) -TestCases @(
        @{ Case = 'Apply mode'; Mode = 'Apply'; Elevated = $false }
        @{ Case = 'elevated Observe'; Mode = 'Observe'; Elevated = $true }
    ) {
        $root = Join-Path $TestDrive "custody-$Mode"
        $null = New-Item -ItemType Directory -Path $root -Force
        Mock Resolve-PcaiTbPath { 'C:\Users\fixture\bin\pcai-tb.exe' }
        Mock Resolve-PcaiRegistryPath { $null }
        Mock Test-PcaiAdminOwnedPath { $false }
        Mock Test-PcaiElevated { $Elevated }
        Mock Invoke-PcaiBoundedCommand { throw 'a non-admin-owned binary was executed' }
        Mock Get-PcaiUsb4Ipv6State { @{} }
        $policy = [pscustomobject]@{ Enabled = $true; Reason = 'fixture' }
        $r = Invoke-PcaiReregisterCheck -Root $root -Config ([pscustomobject]@{ pcaiTbPath = $null; registryPath = $null }) -Adapter @(New-Adapter $script:NewGuid 23) -RunMode $Mode -RootTrusted $true -Policy $policy
        Should -Invoke Invoke-PcaiBoundedCommand -Times 0 -Exactly
        $r.State | Should -Be 'Unavailable'
        $r.Guidance[0] | Should -Match 'not admin-owned'
    }

    # Protects: privileged identity queries require custody of the executable and its directory.
    # Detects: a trusted executable running from a writable directory. Needs: Windows and mocks.
    # Breadcrumb: Invoke-PcaiReregisterCheck and Test-PcaiAdminOwnedPath.
    It 'checks the binary directory before privileged identity (<Case>)' -Skip:(-not $IsWindows) -TestCases @(
        @{ Case = 'unsafe directory in Apply'; Mode = 'Apply'; Elevated = $false; DirectoryTrusted = $false; ExpectedCalls = 0 }
        @{ Case = 'unsafe directory in elevated Observe'; Mode = 'Observe'; Elevated = $true; DirectoryTrusted = $false; ExpectedCalls = 0 }
        @{ Case = 'trusted directory in Apply'; Mode = 'Apply'; Elevated = $true; DirectoryTrusted = $true; ExpectedCalls = 1 }
        @{ Case = 'trusted directory in elevated Observe'; Mode = 'Observe'; Elevated = $true; DirectoryTrusted = $true; ExpectedCalls = 1 }
    ) {
        Mock Resolve-PcaiTbPath { 'C:\fixture\bin\pcai-tb.exe' }
        Mock Resolve-PcaiRegistryPath { $null }
        Mock Test-PcaiAdminOwnedPath { $false }
        Mock Test-PcaiAdminOwnedPath { $true } -ParameterFilter { $Path -eq 'C:\fixture\bin\pcai-tb.exe' }
        Mock Test-PcaiAdminOwnedPath { $DirectoryTrusted } -ParameterFilter { $Path -eq 'C:\fixture\bin' }
        Mock Test-PcaiElevated { $Elevated }
        Mock Invoke-PcaiBoundedCommand { [pscustomobject]@{ ExitCode = 1; Stdout = ''; Stderr = 'fixture'; TimedOut = $false } }
        $config = [pscustomobject]@{ pcaiTbPath = $null; registryPath = $null }
        $policy = [pscustomobject]@{ Enabled = $true; Reason = 'fixture' }
        $result = Invoke-PcaiReregisterCheck -Root $TestDrive -Config $config -Adapter @(New-Adapter $script:NewGuid 23) -RunMode $Mode -RootTrusted $true -Policy $policy
        Should -Invoke Invoke-PcaiBoundedCommand -Times $ExpectedCalls -Exactly -ParameterFilter { $ArgumentList[0] -eq 'identity' }
        $result.State | Should -Be 'Unavailable'
    }

    # Protects: an unprivileged Observe run may still read identity from a user's pcai-tb.
    # Detects: the custody gate breaking the ordinary per-user check. Needs: Windows; mocks.
    # Breadcrumb: Invoke-PcaiReregisterCheck.
    It 'runs a user pcai-tb for identity in an unprivileged Observe run' -Skip:(-not $IsWindows) {
        $root = Join-Path $TestDrive 'user-observe'
        $null = New-Item -ItemType Directory -Path $root -Force
        Mock Resolve-PcaiTbPath { 'C:\Users\fixture\bin\pcai-tb.exe' }
        Mock Resolve-PcaiRegistryPath { $null }
        Mock Test-PcaiAdminOwnedPath { $false }
        Mock Test-PcaiElevated { $false }
        Mock Invoke-PcaiBoundedCommand { [pscustomobject]@{ ExitCode = 1; Stdout = ''; Stderr = 'fixture'; TimedOut = $false } }
        $r = Invoke-PcaiReregisterCheck -Root $root -Config ([pscustomobject]@{ pcaiTbPath = $null; registryPath = $null }) -Adapter @(New-Adapter $script:NewGuid 23) -RunMode 'Observe' -Policy ([pscustomobject]@{ Enabled = $false; Reason = 'x' })
        Should -Invoke Invoke-PcaiBoundedCommand -Times 1 -Exactly -ParameterFilter { $ArgumentList[0] -eq 'identity' }
        $r.State | Should -Be 'Unavailable'
    }

    # Protects: each executed step is journaled under a hash-named file with what register
    # reported applied. Detects: an unrecorded change that an operator cannot undo, or a
    # date-named file. Needs: a temp directory; Invoke-PcaiBoundedCommand mocked.
    # Breadcrumb: Invoke-PcaiReregisterStep, Write-PcaiReregisterJournal.
    It 'journals register output and failures by instance hash' {
        $root = Join-Path $TestDrive 'root'
        $null = New-Item -ItemType Directory -Path $root
        Mock Invoke-PcaiBoundedCommand {
            [pscustomobject]@{ ExitCode = 0; Stderr = ''; TimedOut = $false; Stdout = (@{ Actions = @(@{ Category = 'LocalIPv6LinkLocal'; Target = 'fe80::5e:53:6/64'; InterfaceIndex = 23; Applied = $true }, @{ Category = 'InterfaceMtu'; Target = 'MTU=62000'; InterfaceIndex = 23; Applied = $false }) } | ConvertTo-Json -Depth 4) }
        }
        $step = [pscustomobject]@{ Kind = 'Register'; Guid = $script:NewGuid; InterfaceIndex = 23; Peer = 'dtm-p1gen9'; Arguments = @('register', '--apply', '--adapter', $script:NewGuid, '--peer', 'dtm-p1gen9', '--compact') }
        $out = Invoke-PcaiReregisterStep -Root $root -PcaiTb 'pcai-tb' -Steps @($step)
        $out[0].ok | Should -BeTrue
        $journal = @(Get-ChildItem -LiteralPath (Join-Path $root 'reregister'))
        $journal.Count | Should -Be 1
        $journal[0].Name | Should -Match '^[0-9a-f]{16}\.journal$'
        $line = Get-Content -LiteralPath $journal[0].FullName | ConvertFrom-Json
        $line.applied | Should -Be @('LocalIPv6LinkLocal fe80::5e:53:6/64 if23')
        $line.peer | Should -Be 'dtm-p1gen9'
    }

    # Protects: Observe mode reports the reviewed command and writes the ledger without changing
    # anything. Detects: an Observe run executing pcai-tb register --apply. Needs: Windows
    # (the check is Windows-only); every provider mocked. Breadcrumb: Invoke-PcaiReregisterCheck.
    It 'reports the elevated command in Observe mode and applies nothing' -Skip:(-not $IsWindows) {
        $root = Join-Path $TestDrive 'observe'
        $null = New-Item -ItemType Directory -Path $root
        $ledgerJson = @{ schema = 'pcai.usb4-instance-ledger/v1'; instances = $script:Ledger } | ConvertTo-Json -Depth 4
        Set-Content -LiteralPath (Join-Path $root 'usb4-instances.json') -Value $ledgerJson
        Mock Resolve-PcaiTbPath { 'C:\fixture\pcai-tb.exe' }
        # An unprivileged per-user run; hosted CI runners are elevated, which would engage the
        # custody gate covered by its own control above.
        Mock Test-PcaiElevated { $false }
        Mock Get-PcaiLocalUsb4Identity { $script:Identity }
        Mock Get-PcaiUsb4Ipv6State { @{ 23 = [pscustomobject]@{ Addresses = @(); HostRoutes = @() } } }
        Mock Resolve-PcaiRegistryPath { 'registry' }
        Mock Get-PcaiPeerUlaMap { $script:UlaToPeer }
        Mock Invoke-PcaiReregisterStep { throw 'must not run in Observe mode' }
        $policy = [pscustomobject]@{ Enabled = $true; Reason = 'fixture' }
        $r = Invoke-PcaiReregisterCheck -Root $root -Config ([pscustomobject]@{ pcaiTbPath = $null; registryPath = $null }) -Adapter @(New-Adapter $script:NewGuid 23) -RunMode 'Observe' -Policy $policy
        $r.State | Should -Be 'NeedsReregistration'
        $r.Guidance[0] | Should -Match 'register --apply --compact --repair-adapter'
        $r.Guidance[0] | Should -Not -Match '--peer|--adapter'
        Should -Invoke Invoke-PcaiReregisterStep -Times 0
        $stored = Get-Content -LiteralPath (Join-Path $root 'usb4-instances.json') -Raw | ConvertFrom-Json
        $stored.instances[0].guid | Should -Be $script:NewGuid
        $stored.instances[0].routes | Should -Be @('fd00:db8:1::4/128')
    }

    # Protects: a valid omitted shortUla keeps the native derived route owed during recovery.
    # Detects: strict-mode optional-property failure, lost ledger evidence, or planning with an
    # unresolved peer prefix. Needs: Windows, temporary registry and mocked native/IPv6 providers.
    # Breadcrumb: Invoke-PcaiReregisterCheck, Get-PcaiPeerUlaMap, pcai-tb identity PrimaryUla.
    It 'handles an omitted shortUla in recovery (<Case>)' -Skip:(-not $IsWindows) -TestCases @(
        @{ Case = 'native identity returns the derived address'; RegistryKey = 'fleetPeers'; Mode = 'Observe'; ExitCode = 0; Collision = $false; Expected = 'NeedsReregistration' }
        @{ Case = 'legacy peers array uses the same native identity'; RegistryKey = 'peers'; Mode = 'Observe'; ExitCode = 0; Collision = $false; Expected = 'NeedsReregistration' }
        @{ Case = 'native identity is unavailable'; RegistryKey = 'fleetPeers'; Mode = 'Apply'; ExitCode = 17; Collision = $false; Expected = 'Unavailable' }
        @{ Case = 'two peer identities share a prefix'; RegistryKey = 'fleetPeers'; Mode = 'Apply'; ExitCode = 0; Collision = $true; Expected = 'Unavailable' }
    ) {
        param($RegistryKey, $Mode, $ExitCode, $Collision, $Expected)
        $root = Join-Path $TestDrive 'optional-ula'
        $null = New-Item -ItemType Directory -Path $root -Force
        $script:OptionalRegistry = Join-Path $root 'thunderbolt-peers.json'
        $script:OptionalUla = 'fd12:3456:789a:d700::1a2b'
        $script:OptionalExit = $ExitCode
        $script:OptionalMode = $Mode
        $route = "$script:OptionalUla/128"
        $shortUla = if ($Collision) { $script:OptionalUla } else { 'fd12:3456:789a::7' }
        $registry = @{ schemaVersion = 1; ulaPrefix = 'fd12:3456:789a' }
        $registry[$RegistryKey] = @(@{ name = 'dtm-p1gen9' }, @{ name = 'dtm-p1gen7'; shortUla = $shortUla })
        Set-Content -LiteralPath $script:OptionalRegistry -Value ($registry | ConvertTo-Json -Depth 4)
        $ledgerPath = Join-Path $root 'usb4-instances.json'
        $ledger = @{ schema = 'pcai.usb4-instance-ledger/v1'; instances = @(@{ guid = $script:OldGuid; mac = '02-00-00-00-00-01'; ifIndex = 6; routes = @($route) }) } | ConvertTo-Json -Depth 4
        Set-Content -LiteralPath $ledgerPath -Value $ledger
        $originalLedger = Get-Content -LiteralPath $ledgerPath -Raw
        Mock Resolve-PcaiTbPath { 'C:\fixture\pcai-tb.exe' }
        Mock Resolve-PcaiRegistryPath { $script:OptionalRegistry }
        Mock Test-PcaiElevated { $script:OptionalMode -eq 'Apply' }
        Mock Test-PcaiAdminOwnedPath { $true }
        Mock Get-PcaiLocalUsb4Identity { $script:Identity }
        Mock Get-PcaiUsb4Ipv6State { @{ 23 = (New-V6 -Addresses $script:RegisteredAddresses) } }
        Mock Invoke-PcaiBoundedCommand {
            $identity = @{ ComputerName = 'dtm-p1gen9'; IsKnownFleetPeer = $true; PrimaryUla = $script:OptionalUla }
            [pscustomobject]@{ ExitCode = $script:OptionalExit; Stdout = ($identity | ConvertTo-Json -Compress); Stderr = ''; TimedOut = $false }
        }
        Mock Invoke-PcaiReregisterStep { throw 'This fixture must not execute a repair' }

        $policy = [pscustomobject]@{ Enabled = $true; Reason = 'fixture' }
        $r = Invoke-PcaiReregisterCheck -Root $root -Config ([pscustomobject]@{ pcaiTbPath = $null; registryPath = $null }) -Adapter @(New-Adapter $script:NewGuid 23) -RunMode $Mode -RootTrusted $true -Policy $policy
        $r.State | Should -Be $Expected
        if ($Expected -eq 'NeedsReregistration') {
            $r.Commands[0] | Should -Match '--repair-adapter'
            $stored = Get-Content -LiteralPath $ledgerPath -Raw | ConvertFrom-Json
            $stored.instances[0].pendingRepair | Should -BeTrue
            $stored.instances[0].routes | Should -Be @($route)
        } else {
            $r.Guidance[0] | Should -Match 'dtm-p1gen9'
            @($r.Commands).Count | Should -Be 0
            (Get-Content -LiteralPath $ledgerPath -Raw) | Should -BeExactly $originalLedger
        }
        Should -Invoke Invoke-PcaiBoundedCommand -Times 1 -Exactly
        Should -Invoke Invoke-PcaiBoundedCommand -Times 1 -Exactly -ParameterFilter {
            $FilePath -eq 'C:\fixture\pcai-tb.exe' -and ($ArgumentList -join '|') -eq "identity|--compact|--computer|dtm-p1gen9|--registry|$script:OptionalRegistry"
        }
        Should -Invoke Invoke-PcaiReregisterStep -Times 0 -Exactly
    }
}

Describe 'Register-ThunderboltPeer hotplug trigger' -Tag 'Unit', 'Portable' {
    # Protects: -RegisterHotplugTask installs the link-health SYSTEM triggers and surfaces their
    # failure, instead of registering a logon-only task with errors suppressed. Detects: a
    # reintroduced AtLogOn-only PC-AI-ThunderboltPeerAgent registration (it never fired on
    # replug) or a silently missing installer. Needs: a temp script standing in for the
    # installer. Breadcrumb: Modules/PC-AI.Drivers/Public/Register-ThunderboltPeer.ps1.
    It 'delegates to Install-PcaiLinkHealthTrigger -System -Component LinkHealth' {
        $fake = Join-Path $TestDrive 'Install-PcaiLinkHealthTrigger.ps1'
        Set-Content -LiteralPath $fake -Value 'param([switch]$System, [string[]]$Component) "system=$System component=$($Component -join ",")"'
        Install-ThunderboltPeerHotplugTrigger -InstallerPath $fake | Should -Be 'system=True component=LinkHealth'
        { Install-ThunderboltPeerHotplugTrigger -InstallerPath (Join-Path $TestDrive 'missing.ps1') } | Should -Throw '*not found*'
    }

    It 'no longer registers a logon-only task' {
        $source = Get-Content -LiteralPath (Join-Path $repoRoot 'Modules/PC-AI.Drivers/Public/Register-ThunderboltPeer.ps1') -Raw
        $source | Should -Not -Match 'New-ScheduledTaskTrigger\s+-AtLogOn'
        $source | Should -Not -Match "Register-ScheduledTask\s+-TaskName\s+'PC-AI-ThunderboltPeerAgent'"
    }
}
