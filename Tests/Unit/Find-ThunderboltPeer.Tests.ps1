#Requires -Version 7.0
<#
.SYNOPSIS
    Focused unit tests for Find-ThunderboltPeer optimizations.
.DESCRIPTION
    Covers MSFT_NetAdapter fast-path mapping (MAC normalization, link speed, status)
    with Win32_NetworkAdapter fallback, scoped WQL filters for APIPA route checks,
    and single-runspace concurrent async TCP probing.
#>

BeforeAll {
    $modulePath = Join-Path $PSScriptRoot '..\..\Modules\PC-AI.Drivers\PC-AI.Drivers.psd1'
    Get-Module 'PC-AI.Drivers' -All | Remove-Module -Force -ErrorAction SilentlyContinue
    Import-Module $modulePath -Force -ErrorAction Stop
}

Describe 'Find-ThunderboltPeer optimization contracts' -Tag 'Unit', 'Drivers', 'Thunderbolt', 'Portable' {
    It 'maps MSFT_NetAdapter USB4 rows with normalized MAC and skips Win32_NetworkAdapter fallback' {
        $script:Win32AdapterCalled = $false
        Mock Get-CimInstance {
            param($Namespace, $ClassName, $Filter)
            switch ($ClassName) {
                'MSFT_NetAdapter' {
                    @([pscustomobject]@{
                        Name                       = 'Ethernet 7'
                        InterfaceDescription       = 'USB4(TM) P2P Network Adapter #4'
                        InterfaceIndex             = 77
                        InterfaceOperationalStatus = 1
                        MediaConnectState          = 1
                        NetworkAddresses           = @('44aaf5ee83f8')
                        PermanentAddress           = '001122334455'
                        TransmitLinkSpeed          = [uint64]20000000000
                        ReceiveLinkSpeed           = [uint64]10000000000
                        PnPDeviceID                = 'USB4\VEN_045E&DEV_0000083F&PROT_USB4NET\9&2990a603&0&7'
                    })
                }
                'Win32_NetworkAdapter' {
                    $script:Win32AdapterCalled = $true
                    @()
                }
                default { @() }
            }
        } -ModuleName PC-AI.Drivers

        $res = Find-ThunderboltPeer -ComputerNameCandidates @() -TcpTimeoutMs 250
        $script:Win32AdapterCalled | Should -BeFalse
        $res.AdapterCount | Should -Be 1
        $res.Adapters[0].InterfaceAlias | Should -Be 'Ethernet 7'
        $res.Adapters[0].InterfaceDescription | Should -Be 'USB4(TM) P2P Network Adapter #4'
        $res.Adapters[0].ifIndex | Should -Be 77
        $res.Adapters[0].WmiIndex | Should -Be 77
        $res.Adapters[0].Status | Should -Be 'Up'
        $res.Adapters[0].MacAddress | Should -Be '44:AA:F5:EE:83:F8'
        $res.Adapters[0].LinkSpeed | Should -Be ([uint64]20000000000)
        $res.Adapters[0].PnpDeviceId | Should -Be 'USB4\VEN_045E&DEV_0000083F&PROT_USB4NET\9&2990a603&0&7'
    }

    It 'falls back to PermanentAddress and ReceiveLinkSpeed and marks non-Up status Disconnected on MSFT_NetAdapter' {
        Mock Get-CimInstance {
            param($Namespace, $ClassName, $Filter)
            switch ($ClassName) {
                'MSFT_NetAdapter' {
                    @([pscustomobject]@{
                        Name                       = 'Ethernet 11'
                        InterfaceDescription       = 'USB4(TM) P2P Network Adapter #6'
                        InterfaceIndex             = 36
                        InterfaceOperationalStatus = 2
                        NetworkAddresses           = @()
                        PermanentAddress           = 'f0-1c-71-93-eb-7b'
                        TransmitLinkSpeed          = [uint64]::MaxValue
                        ReceiveLinkSpeed           = [uint64]40000000000
                        PnPDeviceID                = 'USB4\PROT_USB4NET\36'
                    })
                }
                default { @() }
            }
        } -ModuleName PC-AI.Drivers

        $res = Find-ThunderboltPeer -ComputerNameCandidates @() -TcpTimeoutMs 250
        $res.AdapterCount | Should -Be 1
        $res.Adapters[0].Status | Should -Be 'Disconnected'
        $res.Adapters[0].MacAddress | Should -Be 'F0:1C:71:93:EB:7B'
        $res.Adapters[0].LinkSpeed | Should -Be ([uint64]40000000000)
    }

    It 'scopes MSFT_NetRoute and MSFT_NetIPInterface CIM filters for APIPA detection and retries unfiltered on filter error' {
        $script:RouteFilters = [System.Collections.Generic.List[string]]::new()
        $script:IpIfFilters = [System.Collections.Generic.List[string]]::new()
        $script:ThrowFirstRoute = $true
        $script:ThrowFirstIpIf = $true

        Mock Get-CimInstance {
            param($Namespace, $ClassName, $Filter, $ErrorAction)
            switch ($ClassName) {
                'MSFT_NetAdapter' {
                    @([pscustomobject]@{
                        Name                       = 'Ethernet 95'
                        InterfaceDescription       = 'USB4(TM) P2P Network Adapter'
                        InterfaceIndex             = 95
                        InterfaceOperationalStatus = 1
                        PermanentAddress           = '00005E005395'
                        TransmitLinkSpeed          = [uint64]20000000000
                        PnPDeviceID                = 'USB4\PROT_USB4NET\95'
                    })
                }
                'MSFT_NetRoute' {
                    $script:RouteFilters.Add([string]$Filter)
                    if ($Filter -and $script:ThrowFirstRoute) {
                        $script:ThrowFirstRoute = $false
                        throw 'Synthetic WQL filter failure'
                    }
                    @(
                        [pscustomobject]@{ InterfaceIndex = 12; DestinationPrefix = '169.254.0.0/16'; RouteMetric = 256 },
                        [pscustomobject]@{ InterfaceIndex = 95; DestinationPrefix = '169.254.0.0/16'; RouteMetric = 256 },
                        [pscustomobject]@{ InterfaceIndex = 1; DestinationPrefix = '10.0.0.0/8'; RouteMetric = 1 }
                    )
                }
                'MSFT_NetIPInterface' {
                    $script:IpIfFilters.Add([string]$Filter)
                    if ($Filter -and $script:ThrowFirstIpIf) {
                        $script:ThrowFirstIpIf = $false
                        throw 'Synthetic WQL filter failure'
                    }
                    @(
                        [pscustomobject]@{ InterfaceIndex = 12; InterfaceAlias = 'vEthernet (Test)'; AddressFamily = 2; InterfaceMetric = 10 },
                        [pscustomobject]@{ InterfaceIndex = 95; InterfaceAlias = 'Ethernet 95'; AddressFamily = 2; InterfaceMetric = 15 },
                        [pscustomobject]@{ InterfaceIndex = 12; InterfaceAlias = 'vEthernet (Test)'; AddressFamily = 23; InterfaceMetric = 5 }
                    )
                }
                default { @() }
            }
        } -ModuleName PC-AI.Drivers

        $res = Find-ThunderboltPeer -ComputerNameCandidates @() -TcpTimeoutMs 250
        $script:RouteFilters | Should -Contain "DestinationPrefix = '169.254.0.0/16'"
        $script:RouteFilters | Should -Contain ''
        $script:IpIfFilters | Should -Contain 'AddressFamily = 2'
        $script:IpIfFilters | Should -Contain ''
        $res.ApipaRouteConflicts.Count | Should -Be 1
        $res.ApipaRouteConflicts[0].ConflictingInterfaceAlias | Should -Be 'vEthernet (Test)'
    }

    It 'probes reachable and unreachable loopback ports concurrently without parallel runspaces' {
        Mock Get-CimInstance { @() } -ModuleName PC-AI.Drivers

        $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
        $listener.Start()
        $openPort = ([System.Net.IPEndPoint]$listener.LocalEndpoint).Port

        $closedListener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
        $closedListener.Start()
        $closedPort = ([System.Net.IPEndPoint]$closedListener.LocalEndpoint).Port
        $closedListener.Stop()

        try {
            $res = Find-ThunderboltPeer -ComputerNameCandidates @('127.0.0.1', 'nonexistent.invalid') -WinRmPort $openPort -SshPort $closedPort -TcpTimeoutMs 400
            $loopback = $res.WinRmCandidates | Where-Object { $_.Target -eq '127.0.0.1' }
            $missing = $res.WinRmCandidates | Where-Object { $_.Target -eq 'nonexistent.invalid' }
            $loopback.TcpReachable | Should -BeTrue
            $loopback.SshReachable | Should -BeFalse
            $missing.TcpReachable | Should -BeFalse
            $missing.SshReachable | Should -BeFalse
        } finally {
            $listener.Stop()
        }
    }
}
