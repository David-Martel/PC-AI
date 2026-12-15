# Controls for the USB4 address planes on the PowerShell side: the registry ULA prefix and pairwise IPv4 pool,
# the overlap and metric checks, and the rule that the fabric never advertises routers or installs a default route.
# Each Describe states what it protects and what a failure looks like; every refusal has a positive control, so a
# check that cannot fail cannot pass here.
#
# Pure functions and temporary registries only: no adapter, route or firewall state is read or changed. Documentation
# ranges (RFC 5737 198.51.100.0/24, RFC 3849-style fd00:db8:1) stand in for real fleet values; the one built-in pool
# literal is the shipped default the tests pin. Native counterpart with the same expectations:
# Native/pcai_core/pcai_tb_cli/src/address_plane.rs and its tests, and identity.rs
# (configured_pool_derivation_matches_the_powershell_oracle uses the literals asserted below).
# Docs: docs/usb4/address-planes.md, docs/networking/fabric-routes.md.

BeforeAll {
    $script:RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
    $private = Join-Path $script:RepoRoot 'Modules/PC-AI.Drivers/Private'
    foreach ($name in 'Get-PcaiOwnedUlaPrefix', 'Get-PcaiPairwiseIPv4Pool', 'ConvertTo-PcaiIpPrefix', 'Test-PcaiIpPrefixOverlap',
        'Test-PcaiIpPrefixContained', 'Get-PcaiForbiddenFabricCommand', 'Get-PcaiAddressPlaneFinding', 'Resolve-PcaiPeerRegistryPath') {
        . (Join-Path $private "$name.ps1")
    }
    . (Join-Path $script:RepoRoot 'Modules/PC-AI.Drivers/Public/Get-ThunderboltPeerIdentity.ps1')

    function New-TestRegistry {
        param([hashtable]$Extra = @{})
        $path = Join-Path $TestDrive ("registry-{0}.json" -f [guid]::NewGuid().ToString('N'))
        ([ordered]@{ schemaVersion = 1; fleetPeers = @() } + $Extra) | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $path -Encoding utf8
        $path
    }
}

Describe 'Get-PcaiPairwiseIPv4Pool' -Tag 'Unit', 'Portable' {
    # Protects: the pool is read from the registry and validated like pcai-tb PairwisePool::parse. Detects: a registry
    # pool that is ignored, a silent fallback on bad text (which would renumber one host and not its peer), and a
    # built-in default that moved (live addressing must not change until an owner schedules the cutover).
    It 'defaults to the built-in pool and reads a configured one' {
        $default = Get-PcaiPairwiseIPv4Pool -Registry $null
        $default.Cidr | Should -Be '172.31.240.0/20'
        $default.SlotModulus | Should -Be 1022
        $default.IsBuiltin | Should -BeTrue
        $configured = Get-PcaiPairwiseIPv4Pool -Registry ([pscustomobject]@{ pairwiseIpv4Pool = '198.51.100.0/24' })
        $configured.Cidr | Should -Be '198.51.100.0/24'
        $configured.SlotModulus | Should -Be 62
        $configured.IsBuiltin | Should -BeFalse
    }

    It 'refuses <Text>' -ForEach @(
        @{ Text = '198.51.100.0' }, @{ Text = '198.51.100.1/24' }, @{ Text = '198.51.100.0/29' }, @{ Text = '198.0.0.0/15' },
        @{ Text = '127.0.0.0/16' }, @{ Text = '169.254.0.0/16' }, @{ Text = '224.0.0.0/16' }, @{ Text = '0.0.0.0/16' },
        @{ Text = '300.1.1.0/24' }, @{ Text = 'fd00:db8::/32' }
    ) {
        { Get-PcaiPairwiseIPv4Pool -Registry ([pscustomobject]@{ pairwiseIpv4Pool = $Text }) } | Should -Throw
    }
}

Describe 'Get-ThunderboltPeerIdentity address planes' -Tag 'Unit', 'Portable' {
    # Protects: identity derivation uses the registry's prefix and pool. Detects: a derivation that falls back to the
    # built-in constants (tests on a non-default prefix would then fail), PowerShell and pcai-tb disagreeing for the
    # same pool, and a changed built-in derivation. The two example-hub names are the same frozen oracle pcai-tb pins
    # (identity.rs test_pairwise_ipv4_derivation_is_frozen_for_synthetic_hosts).
    It 'derives from a non-default registry prefix and pool, identically to pcai-tb' {
        $registry = New-TestRegistry @{ ulaPrefix = 'fd00:db8:1'; pairwiseIpv4Pool = '198.51.100.0/24' }
        $id = Get-ThunderboltPeerIdentity -ComputerName example-hub-a -PeerComputerName example-hub-b -RegistryPath $registry
        $id.DeterministicUla | Should -BeLike 'fd00:db8:1:d700:*'
        $id.DeterministicUla | Should -Not -BeLike 'fd00:7462:7032*'
        $id.PairwiseIPv4Pool | Should -Be '198.51.100.0/24'
        $id.PairwiseIPv4.SubnetPrefix | Should -Be '198.51.100.72/30'
        $id.PairwiseIPv4.LocalIPv4Address | Should -Be '198.51.100.73'
        $id.PairwiseIPv4.PeerIPv4Address | Should -Be '198.51.100.74'
        $swapped = Get-ThunderboltPeerIdentity -ComputerName example-hub-b -PeerComputerName example-hub-a -RegistryPath $registry
        $swapped.PairwiseIPv4.LocalIPv4Address | Should -Be '198.51.100.74'
    }

    # Pins the shipped defaults. This is the only place the built-in prefix and pool may be asserted as expected
    # output; cutting the default over is owner-scheduled and changes exactly this test.
    It 'pins the built-in prefix and pool for a registry that sets neither' {
        $registry = New-TestRegistry
        $id = Get-ThunderboltPeerIdentity -ComputerName example-hub-a -PeerComputerName example-hub-b -RegistryPath $registry
        $id.DeterministicUla | Should -BeLike 'fd00:7462:7032:d700:*'
        $id.PairwiseIPv4Pool | Should -Be '172.31.240.0/20'
        $id.PairwiseIPv4.SubnetPrefix | Should -Be '172.31.254.232/30'
        $id.PairwiseIPv4.LocalIPv4Address | Should -Be '172.31.254.233'
        $id.PairwiseIPv4.PeerIPv4Address | Should -Be '172.31.254.234'
    }

    It 'fails closed on a pool it cannot use' {
        $registry = New-TestRegistry @{ pairwiseIpv4Pool = '198.51.100.0/31' }
        { Get-ThunderboltPeerIdentity -ComputerName example-hub-a -PeerComputerName example-hub-b -RegistryPath $registry } | Should -Throw
    }
}

Describe 'Route ownership follows the registry pool' -Tag 'Unit', 'Portable' {
    # Protects: lifecycle withdrawal owns only routes inside the registry pool. Detects the old text-prefix test
    # (a configured pool owned nothing, the built-in pool's text was owned forever) and a /8 around the pool or a
    # default route becoming ownable.
    It 'owns the configured pool and nothing outside it' {
        $configured = Get-PcaiPairwiseIPv4Pool -Registry ([pscustomobject]@{ pairwiseIpv4Pool = '198.51.100.0/24' })
        $builtin = Get-PcaiPairwiseIPv4Pool -Registry $null
        Test-PcaiIpPrefixContained -Pool $configured -Prefix '198.51.100.4/30' | Should -BeTrue
        Test-PcaiIpPrefixContained -Pool $configured -Prefix '198.51.100.5/32' | Should -BeTrue
        Test-PcaiIpPrefixContained -Pool $configured -Prefix '203.0.113.5/32' | Should -BeFalse
        Test-PcaiIpPrefixContained -Pool $configured -Prefix '198.51.100.0/23' | Should -BeFalse
        Test-PcaiIpPrefixContained -Pool $configured -Prefix '0.0.0.0/0' | Should -BeFalse
        Test-PcaiIpPrefixContained -Pool $configured -Prefix '172.31.241.249/32' | Should -BeFalse
        Test-PcaiIpPrefixContained -Pool $builtin -Prefix '172.31.241.249/32' | Should -BeTrue
        Test-PcaiIpPrefixContained -Pool $builtin -Prefix '198.51.100.5/32' | Should -BeFalse
    }
}

Describe 'Get-PcaiForbiddenFabricCommand' -Tag 'Unit', 'Portable' {
    # Protects: no Router Advertisement is ever configured and no default route or gateway is ever installed. Detects
    # each spelling on Windows and Linux passing, and (the allowed table) a guard so broad that it blocks the fabric's
    # own /128 and /32 host routes, forwarding, gateway clearing or read-only queries.
    It 'refuses a Router Advertisement: <Command>' -ForEach @(
        @{ Command = 'Set-NetIPInterface -InterfaceIndex 7 -Advertising Enabled' }
        @{ Command = 'netsh interface ipv6 set interface interface=7 advertise=enabled' }
        @{ Command = 'netsh interface ipv6 set interface 7 advertise=yes' }
        @{ Command = 'radvd -C /etc/radvd.conf' }
        @{ Command = 'nmcli connection modify usb4 ipv6.method shared' }
        @{ Command = 'nmcli connection modify usb4 ipv4.method=shared' }
        @{ Command = "[Network]`nIPv6SendRA=yes" }
        @{ Command = 'Get-NetRoute; Set-NetIPInterface -InterfaceIndex 7 -Advertising Enabled' }
        @{ Command = 'Set-NetIPInterface -InterfaceIndex 7 -Advertising 1' }
        @{ Command = 'Set-NetIPInterface -InterfaceIndex 7 -Adv Enabled' }
        @{ Command = 'Set-NetIPInterface -InterfaceIndex 7 -Advertising:Enabled' }
        @{ Command = 'Set-NetIPInterface -InterfaceIndex 7 -Advertising:"1"' }
        @{ Command = 'sudo radvd -C /etc/radvd.conf' }
        @{ Command = 'if ($x) {radvd -C /etc/radvd.conf}' }
        @{ Command = "[ipv6]`nmethod=shared" }
    ) {
        Get-PcaiForbiddenFabricCommand -Text $Command | Should -Be 'RouterAdvertisement'
    }

    It 'refuses a default route or gateway: <Command>' -ForEach @(
        @{ Command = 'New-NetRoute -InterfaceIndex 7 -DestinationPrefix 0.0.0.0/0 -NextHop 192.0.2.1' }
        @{ Command = 'New-NetRoute -InterfaceIndex 7 -DestinationPrefix ::/0' }
        @{ Command = 'netsh interface ipv6 add route ::/0 7 fe80::1' }
        @{ Command = 'route add 0.0.0.0 mask 0.0.0.0 192.0.2.1' }
        @{ Command = 'New-NetIPAddress -InterfaceIndex 7 -IPAddress 192.0.2.5 -PrefixLength 30 -DefaultGateway 192.0.2.6' }
        @{ Command = 'ip -6 route add default dev usb4' }
        @{ Command = 'ip route replace 0.0.0.0/0 dev usb4' }
        @{ Command = 'nmcli connection modify usb4 ipv4.gateway 192.0.2.1' }
        @{ Command = 'nmcli connection modify usb4 ipv6.gateway=fe80::1' }
        @{ Command = 'New-NetRoute -InterfaceIndex 7 -DestinationPrefix 0.0.0.0/1' }
        @{ Command = 'New-NetRoute -InterfaceIndex 7 -DestinationPrefix 128.0.0.0/1' }
        @{ Command = 'ip -6 route add 8000::/1 dev usb4' }
        @{ Command = 'New-NetIPAddress -InterfaceIndex 7 -IPAddress 192.0.2.5 -DefaultG 192.0.2.6' }
        # Wrapped, quoted and re-spelled defaults (review findings): the program is not the first token, a value is
        # quoted or joined to its parameter, an IPv6 default is written 0::/0, or route.exe uses a half-default mask.
        @{ Command = 'sudo ip -6 route add default dev usb4' }
        @{ Command = 'sh -c "ip -6 route add default dev usb4"' }
        @{ Command = '& netsh interface ipv4 add route 0.0.0.0/0 7' }
        @{ Command = '$out = netsh interface ipv4 add route 0.0.0.0/0 7' }
        @{ Command = 'if ($x) { ip route add default dev usb4 }' }
        @{ Command = 'New-NetRoute -Dest:0.0.0.0/0 -InterfaceIndex 7' }
        @{ Command = 'New-NetRoute -DestinationPrefix 0::/0 -InterfaceIndex 7' }
        @{ Command = 'New-NetRoute -DestinationPrefix 8000:0::/1 -InterfaceIndex 7' }
        @{ Command = 'nmcli connection modify usb4 +ipv4.routes "0.0.0.0/0 192.0.2.1"' }
        @{ Command = 'nmcli connection modify usb4 ipv4.routes="0.0.0.0/0 192.0.2.1"' }
        @{ Command = 'route add 0.0.0.0 mask 128.0.0.0 192.0.2.1' }
        @{ Command = 'route add 128.0.0.0 mask 128.0.0.0 192.0.2.1' }
        # Verbs the route branch does not cover, so the program itself must be recognised; a value glued to a brace.
        @{ Command = 'sudo ip route replace default dev usb4' }
        @{ Command = '& netsh interface ipv6 set route ::/0 7' }
        @{ Command = 'if ($x) {New-NetRoute -DestinationPrefix 0.0.0.0/0}' }
        @{ Command = 'if ($x) {ip route add default dev usb4}' }
        @{ Command = 'if ($x) {netsh interface ipv4 add route 0.0.0.0/0 7}' }
        @{ Command = 'if ($x) { ip route add 0.0.0.0/0}' }
    ) {
        Get-PcaiForbiddenFabricCommand -Text $Command | Should -Be 'DefaultRoute'
    }

    It 'allows the fabric''s own commands: <Command>' -ForEach @(
        @{ Command = 'Set-NetIPInterface -InterfaceIndex 7 -AddressFamily IPv4 -Forwarding Enabled' }
        @{ Command = 'Set-NetIPInterface -InterfaceIndex 7 -Advertising Disabled' }
        @{ Command = 'Set-NetIPInterface -InterfaceIndex 7 -Advertising 0' }
        @{ Command = 'netsh interface ipv6 set interface interface=7 advertise=disabled' }
        @{ Command = 'New-NetRoute -DestinationPrefix 198.51.100.5/32 -InterfaceIndex 7 -NextHop 198.51.100.6 -RouteMetric 5' }
        @{ Command = "New-NetRoute -DestinationPrefix fd00:db8:1:d700::5/128 -InterfaceIndex 7 -NextHop '::' -RouteMetric 5" }
        @{ Command = 'Get-NetRoute -InterfaceIndex 7 -DestinationPrefix 0.0.0.0/0' }
        @{ Command = "nmcli connection modify usb4 ipv4.gateway '' ipv6.method manual" }
        @{ Command = 'nmcli -g ipv4.gateway connection show uuid 00000000-0000-0000-0000-000000000001' }
        @{ Command = "[Network]`nIPv6AcceptRA=no`nIPv6SendRA=no`nDHCP=no" }
        # Controls for the wrapped and re-spelled forms above: the same programs reading, or adding a non-default route.
        @{ Command = 'sudo ip -6 route show table all' }
        @{ Command = '{ Get-NetRoute -DestinationPrefix 0.0.0.0/0 } else { New-NetRoute -DestinationPrefix 192.0.2.5/32 }' }
        @{ Command = 'sh -c "ip route show"' }
        @{ Command = 'route add 192.0.2.0 mask 255.255.255.0 192.0.2.1' }
        @{ Command = 'New-NetRoute -Dest:fd00:db8:1:d700::5/128 -InterfaceIndex 7' }
        @{ Command = 'nmcli connection modify usb4 +ipv4.routes "192.0.2.0/24 192.0.2.1"' }
        @{ Command = 'Set-NetIPInterface -InterfaceIndex 7 -Advertising:"0"' }
        @{ Command = 'nmcli connection modify usb4 ipv4.gateway "" ipv6.method manual' }
    ) {
        Get-PcaiForbiddenFabricCommand -Text $Command | Should -BeNullOrEmpty
    }

    # Protects: the fabric's PowerShell sources never contain a forbidden command. The positive control proves the
    # scan reads text it would reject, so an unreadable or empty file cannot pass for clean.
    It 'finds no forbidden command in the fabric scripts' {
        $files = @(
            'Modules/PC-AI.Drivers/Public/Register-ThunderboltPeer.ps1'
            'Modules/PC-AI.Drivers/Public/Invoke-ThunderboltPeerLifecycle.ps1'
            'Modules/PC-AI.Drivers/Public/Connect-ThunderboltPeer.ps1'
            'Modules/PC-AI.Drivers/Public/Get-ThunderboltPeerIdentity.ps1'
            'Tools/SystemScripts/Networking/Invoke-ThunderboltLinuxPeer.ps1'
            'Tools/SystemScripts/Networking/Invoke-ThunderboltEnrolledPeer.ps1'
        )
        foreach ($relative in $files) {
            $text = Get-Content -LiteralPath (Join-Path $script:RepoRoot $relative) -Raw
            $text.Length | Should -BeGreaterThan 500 -Because "$relative must be readable"
            Get-PcaiForbiddenFabricCommand -Text $text | Should -BeNullOrEmpty -Because "$relative must never advertise routers or install a default route"
            Get-PcaiForbiddenFabricCommand -Text ($text + "`nSet-NetIPInterface -InterfaceIndex 7 -Advertising Enabled") |
                Should -Be 'RouterAdvertisement' -Because 'positive control'
        }
    }
}

Describe 'Get-PcaiAddressPlaneFinding' -Tag 'Unit', 'Portable' {
    BeforeAll {
        # fd00:db8:1 is the scrub label; these cases are not applies, so allow it except where a test says otherwise.
        $PSDefaultParameterValues['Get-PcaiAddressPlaneFinding:AllowLabelPrefix'] = $true
        $script:Pool = Get-PcaiPairwiseIPv4Pool -Registry ([pscustomobject]@{ pairwiseIpv4Pool = '198.51.100.0/24' })
        function New-Route {
            param([string]$Prefix, [string]$Alias, [int]$Index = 9, [string]$Protocol = 'NetMgmt')
            [pscustomobject]@{ DestinationPrefix = $Prefix; InterfaceAlias = $Alias; InterfaceIndex = $Index; Protocol = $Protocol; RouteMetric = 256 }
        }
        function Get-Kinds($Result) { @($Result.Findings | ForEach-Object { $_.Kind }) }
    }

    # Protects: reserved ranges are refused whether or not a route is live. Detects an overlap that is not refused and
    # a clean configuration that is (the last assertion is the positive control).
    It 'refuses a ULA prefix inside Tailscale''s range and a pool inside the CGNAT block' {
        $ula = Get-PcaiAddressPlaneFinding -UlaPrefix 'fd7a:115c:a1e0' -Pool $script:Pool -InterfaceMetric 4
        $ula.Refused | Should -BeTrue
        Get-Kinds $ula | Should -Contain 'tailscale-ula-overlap'
        $cgnat = Get-PcaiPairwiseIPv4Pool -Registry ([pscustomobject]@{ pairwiseIpv4Pool = '100.96.0.0/16' })
        $r = Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $cgnat -InterfaceMetric 4
        $r.Refused | Should -BeTrue
        Get-Kinds $r | Should -Contain 'tailscale-cgnat-overlap'
        (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4).Refused | Should -BeFalse
    }

    It 'warns when the pool sits inside Docker''s default range, and not otherwise' {
        $builtin = Get-PcaiPairwiseIPv4Pool -Registry $null
        $r = Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $builtin -InterfaceMetric 4
        Get-Kinds $r | Should -Contain 'docker-default-pool'
        $r.Refused | Should -BeFalse
        Get-Kinds (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4) | Should -Not -Contain 'docker-default-pool'
    }

    # Protects: the fabric's metric must be strictly lower than Tailscale's (G4). Detects a tie that is silent, a HIGHER
    # metric passing, a lower one flagged, a warning that refuses, and a live Tailscale interface ignored in favor of
    # the default metric 5.
    It 'warns unless the metric is strictly lower than Tailscale''s, and reads the live interface when there is one' {
        $tie = Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 5
        Get-Kinds $tie | Should -Contain 'metric-not-below-tailscale'
        $tie.Refused | Should -BeFalse
        Get-Kinds (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 25) | Should -Contain 'metric-not-below-tailscale'
        Get-Kinds (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4) | Should -Not -Contain 'metric-not-below-tailscale'
        $live = @([pscustomobject]@{ InterfaceAlias = 'Tailscale'; InterfaceIndex = 9; InterfaceMetric = 25; AddressFamily = 'IPv4' })
        Get-Kinds (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 5 -LiveInterface $live) |
            Should -Not -Contain 'metric-not-below-tailscale'
        # Higher than the live Tailscale metric (not merely equal): only a >= comparison catches this.
        Get-Kinds (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 30 -LiveInterface $live) |
            Should -Contain 'metric-not-below-tailscale'
        Get-Kinds (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 25 -LiveInterface $live) |
            Should -Contain 'metric-not-below-tailscale'
    }

    # Protects G8: the scrub-label space is refused unless explicitly allowed. Detects an example registry copied
    # verbatim configuring a live host, and a guard that fires for every prefix (the random prefix is the control).
    It 'refuses the label prefix unless it is explicitly allowed' {
        $refused = Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -AllowLabelPrefix:$false
        $refused.Refused | Should -BeTrue
        Get-Kinds $refused | Should -Contain 'label-prefix-on-live-adapter'
        (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -AllowLabelPrefix).Refused | Should -BeFalse
        (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd3c:9a1e:77b4' -Pool $script:Pool -InterfaceMetric 4 -AllowLabelPrefix:$false).Refused | Should -BeFalse
    }

    # Protects G5 granularity: only the fabric's own /64 plane is checked, so a LAN /64 under the same site /48 is no
    # overlap, and a split default (a /1 pair) and a default route are skipped. The /8 around the pool is the control.
    It 'checks the fabric plane, not the whole site prefix, and skips defaults and split defaults' {
        $lan = New-Route 'fd00:db8:1:50::/64' 'Ethernet'
        (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -LiveRoute @($lan)).Refused | Should -BeFalse
        $plane = New-Route 'fd00:db8:1:d700::/64' 'Ethernet'
        (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -LiveRoute @($plane)).Refused | Should -BeTrue
        $defaults = @('0.0.0.0/0', '::/0', '0.0.0.0/1', '128.0.0.0/1', '::/1', '8000::/1') | ForEach-Object { New-Route $_ 'Wi-Fi' }
        (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -LiveRoute $defaults).Refused | Should -BeFalse
        (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -LiveRoute @((New-Route '198.0.0.0/8' 'Wi-Fi'))).Refused | Should -BeTrue
    }

    It 'warns about the 192.168 Docker pool as well' {
        $pool = Get-PcaiPairwiseIPv4Pool -Registry ([pscustomobject]@{ pairwiseIpv4Pool = '192.168.240.0/20' })
        Get-Kinds (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $pool -InterfaceMetric 4) | Should -Contain 'docker-default-pool'
    }
    # Protects: a live route that overlaps the planes blocks apply, classified as Docker, router-assigned or other.
    # Detects a missed overlap, the fabric's own routes counting as overlaps (which would block every re-register),
    # a default route counting, and an unreadable table passing silently.
    It 'refuses live overlaps and exempts the fabric''s own interfaces, default routes and clean tables' {
        $cases = @(
            @{ Route = (New-Route 'fd00:db8:1:d700::/64' 'Ethernet 4' -Protocol 'RouterAdvertisement'); Kind = 'router-prefix-overlap' }
            @{ Route = (New-Route '198.51.100.0/25' 'docker0' -Protocol 'Local'); Kind = 'docker-network-overlap' }
            @{ Route = (New-Route '198.51.100.64/26' 'Wi-Fi'); Kind = 'live-route-overlap' }
        )
        foreach ($case in $cases) {
            $r = Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -LiveRoute @($case.Route)
            $r.Refused | Should -BeTrue -Because $case.Kind
            Get-Kinds $r | Should -Contain $case.Kind
        }
        $own = New-Route 'fd00:db8:1:d700::/64' 'Ethernet 18' -Index 31
        $r = Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -LiveRoute @($own) -OwnedInterfaceIndex 31
        $r.Refused | Should -BeFalse
        $foreignCopy = New-Route 'fd00:db8:1:d700::/64' 'Ethernet 4' -Index 9
        (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -LiveRoute @($foreignCopy) -OwnedInterfaceIndex 31).Refused |
            Should -BeTrue -Because 'positive control: the same prefix on a foreign interface is refused'
        (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -LiveRoute @((New-Route '0.0.0.0/0' 'Wi-Fi'), (New-Route '::/0' 'Wi-Fi'))).Refused |
            Should -BeFalse
        $unreadable = Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -LiveTableUnavailable 'access denied'
        Get-Kinds $unreadable | Should -Contain 'live-table-unavailable'
        $unreadable.Refused | Should -BeFalse
    }

    # Protects the review fixes for sparse and malformed live data. Detects a StrictMode crash on a row without
    # optional properties, one unparsable destination aborting the whole check, a ULA prefix outside fd00::/8 being
    # skipped instead of refused, duplicate metric warnings from the per-family interface rows, a metric-less
    # Tailscale row hiding the default-5 warning, and Windows' Icmp protocol not counting as router-assigned.
    # Positive controls: each clean variant passes.
    It 'tolerates sparse rows, skips unreadable destinations and fails closed on a bad ULA prefix' {
        Set-StrictMode -Version Latest
        try {
            $sparse = [pscustomobject]@{ DestinationPrefix = '198.51.100.64/26' }
            $r = Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -LiveRoute @($sparse)
            Get-Kinds $r | Should -Contain 'live-route-overlap'
            $garbage = [pscustomobject]@{ DestinationPrefix = 'not-a-prefix'; InterfaceAlias = 'Wi-Fi'; InterfaceIndex = 3 }
            $r = Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -LiveRoute @($garbage, $sparse)
            Get-Kinds $r | Should -Contain 'live-route-overlap' -Because 'the unreadable row is skipped, the next row still counts'
            $bad = Get-PcaiAddressPlaneFinding -UlaPrefix '2001:db8:1' -Pool $script:Pool -InterfaceMetric 4
            $bad.Refused | Should -BeTrue
            Get-Kinds $bad | Should -Contain 'invalid-ula-prefix'
            (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd3c:9a1e:77b4' -Pool $script:Pool -InterfaceMetric 4).Refused | Should -BeFalse
        } finally {
            Set-StrictMode -Off
        }
    }

    It 'warns once per Tailscale interface, ignores a metric-less row and treats Icmp as router-assigned' {
        $rows = @(
            [pscustomobject]@{ InterfaceAlias = 'Tailscale'; InterfaceIndex = 9; InterfaceMetric = 5; AddressFamily = 'IPv4' }
            [pscustomobject]@{ InterfaceAlias = 'Tailscale'; InterfaceIndex = 9; InterfaceMetric = 5; AddressFamily = 'IPv6' }
        )
        $r = Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 5 -LiveInterface $rows
        @($r.Findings | Where-Object Kind -eq 'metric-not-below-tailscale').Count | Should -Be 1
        $metricless = @([pscustomobject]@{ InterfaceAlias = 'Tailscale'; InterfaceIndex = 9 })
        Get-Kinds (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 5 -LiveInterface $metricless) |
            Should -Contain 'metric-not-below-tailscale'
        Get-Kinds (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -LiveInterface $metricless) |
            Should -Not -Contain 'metric-not-below-tailscale'
        $learned = New-Route '198.51.100.0/25' 'Wi-Fi' -Protocol 'Icmp'
        Get-Kinds (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -LiveRoute @($learned)) |
            Should -Contain 'router-prefix-overlap'
        $static = New-Route '198.51.100.0/25' 'Wi-Fi' -Protocol 'NetMgmt'
        Get-Kinds (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -LiveRoute @($static)) |
            Should -Contain 'live-route-overlap'
    }

    # Protects: an explicit -AllowLabelPrefix:$false is not overridden by PCAI_TB_ALLOW_LABEL_PREFIX. Detects the
    # environment variable winning over the caller's switch. The unset-switch case is the positive control.
    It 'lets an explicit -AllowLabelPrefix:$false beat the environment variable' {
        $saved = $env:PCAI_TB_ALLOW_LABEL_PREFIX
        try {
            $env:PCAI_TB_ALLOW_LABEL_PREFIX = '1'
            (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -AllowLabelPrefix:$false).Refused | Should -BeTrue
            $env:PCAI_TB_ALLOW_LABEL_PREFIX = $null
            (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $script:Pool -InterfaceMetric 4 -AllowLabelPrefix:$false).Refused | Should -BeTrue
        } finally {
            $env:PCAI_TB_ALLOW_LABEL_PREFIX = $saved
        }
    }
}

Describe 'Endpoint registry ULA prefix' -Tag 'Unit', 'Portable' {
    BeforeAll {
        . (Join-Path $script:RepoRoot 'Modules/PC-AI.Network/Private/Endpoint-Helpers.ps1')
    }

    # Protects: the Network module derives endpoint ULAs from the same prefix as the Drivers module and pcai-tb.
    # Detects the old behavior: only the top-level key read, no ipam fallback, and no validation, so a registry with
    # ipam.ulaPrefix produced default-prefix endpoints and a typo was accepted. Each assertion also holds for
    # Get-PcaiOwnedUlaPrefix, so the two copies cannot drift apart unnoticed.
    It 'resolves the prefix like the Drivers helper' {
        foreach ($registry in @(
                [pscustomobject]@{ ulaPrefix = 'fd00:db8:1' },
                [pscustomobject]@{ ipam = [pscustomobject]@{ ulaPrefix = 'FD00:DB8:2' } },
                [pscustomobject]@{ ulaPrefix = 'fd00:db8:3'; ipam = [pscustomobject]@{ ulaPrefix = 'fd00:db8:4' } },
                [pscustomobject]@{}
            )) {
            Get-PcaiRegistryUlaPrefix -Registry $registry | Should -BeExactly (Get-PcaiOwnedUlaPrefix -Registry $registry)
        }
        Get-PcaiRegistryUlaPrefix -Registry ([pscustomobject]@{ ipam = [pscustomobject]@{ ulaPrefix = 'fd00:db8:2' } }) | Should -Be 'fd00:db8:2'
        { Get-PcaiRegistryUlaPrefix -Registry ([pscustomobject]@{ ulaPrefix = 'fd00:db8' }) } | Should -Throw
        { Get-PcaiRegistryUlaPrefix -Registry ([pscustomobject]@{ ulaPrefix = '2001:db8:1' }) } | Should -Throw
    }

    It 'derives endpoint addresses under the registry prefix' {
        $registry = [pscustomobject]@{ ulaPrefix = 'fd00:db8:1'; fleetPeers = @([pscustomobject]@{ name = 'example-peer' }) }
        $peer = Resolve-PcaiPeer -Registry $registry -HostName 'example-peer'
        $peer | Should -Not -BeNullOrEmpty
        @($peer.UlaAddresses)[-1] | Should -BeLike 'fd00:db8:1:d700::*'
    }
}
