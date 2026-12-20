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

    It 'bounds stalled HTTP NTLM identity probes concurrently instead of waiting serially per peer' {
        Mock Get-CimInstance { @() } -ModuleName PC-AI.Drivers

        $baseListener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Parse('127.0.0.1'), 0)
        $baseListener.Start()
        $stallPort = ([System.Net.IPEndPoint]$baseListener.LocalEndpoint).Port
        $listeners = @($baseListener)
        $ips = @('127.0.0.1', '127.0.0.2', '127.0.0.3')
        $acceptTasks = @()

        try {
            for ($i = 1; $i -lt $ips.Count; $i++) {
                $l = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Parse($ips[$i]), $stallPort)
                $l.Start()
                $listeners += $l
            }
            # Accept connections on all 3 sockets and intentionally withhold HTTP responses.
            foreach ($l in $listeners) {
                $acceptTasks += $l.AcceptTcpClientAsync()
            }

            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            $res = Find-ThunderboltPeer -ComputerNameCandidates $ips -WinRmPort $stallPort -SshPort ($stallPort + 1) -TcpTimeoutMs 250
            $sw.Stop()

            foreach ($ip in $ips) {
                $cand = $res.WinRmCandidates | Where-Object { $_.Target -eq $ip }
                $cand.TcpReachable | Should -BeTrue
                $cand.PeerHostname | Should -BeNullOrEmpty
                $cand.PeerNetBiosName | Should -BeNullOrEmpty
            }
            # Serial 3 x 1500 ms minimum identity timeouts would exceed 4500 ms; concurrent stays near ~1500 ms.
            $sw.ElapsedMilliseconds | Should -BeLessThan 3500
        } finally {
            foreach ($t in $acceptTasks) {
                if ($t.IsCompletedSuccessfully -and $t.Result) {
                    try { $t.Result.Close() } catch { }
                }
            }
            foreach ($l in $listeners) {
                try { $l.Stop() } catch { }
            }
        }
    }

    It 'decodes NTLM Type 2 identities concurrently across multiple WinRM responders' {
        Mock Get-CimInstance { @() } -ModuleName PC-AI.Drivers

        function New-TestNtlmType2Header {
            param([string]$NetBiosName, [string]$DnsName)
            $ms = [System.IO.MemoryStream]::new()
            $bw = [System.IO.BinaryWriter]::new($ms)
            # AvId=1 (MsvAvNbComputerName)
            $nbBytes = [System.Text.Encoding]::Unicode.GetBytes($NetBiosName)
            $bw.Write([uint16]1); $bw.Write([uint16]$nbBytes.Length); $bw.Write($nbBytes)
            # AvId=3 (MsvAvDnsComputerName)
            $dnsBytes = [System.Text.Encoding]::Unicode.GetBytes($DnsName)
            $bw.Write([uint16]3); $bw.Write([uint16]$dnsBytes.Length); $bw.Write($dnsBytes)
            # AvId=0 (MsvAvEOL)
            $bw.Write([uint16]0); $bw.Write([uint16]0)
            $tInfo = $ms.ToArray()
            $bw.Dispose(); $ms.Dispose()

            $buf = [byte[]]::new(48 + $tInfo.Length)
            [System.Text.Encoding]::ASCII.GetBytes("NTLMSSP`0").CopyTo($buf, 0)
            [BitConverter]::GetBytes([uint32]2).CopyTo($buf, 8)
            [BitConverter]::GetBytes([uint16]$tInfo.Length).CopyTo($buf, 40)
            [BitConverter]::GetBytes([uint16]$tInfo.Length).CopyTo($buf, 42)
            [BitConverter]::GetBytes([uint32]48).CopyTo($buf, 44)
            $tInfo.CopyTo($buf, 48)
            return "Negotiate $([Convert]::ToBase64String($buf))"
        }

        $baseListener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Parse('127.0.0.1'), 0)
        $baseListener.Start()
        $authPort = ([System.Net.IPEndPoint]$baseListener.LocalEndpoint).Port
        $secondListener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Parse('127.0.0.2'), $authPort)
        $secondListener.Start()

        $responderSpecs = @(
            @{ Ip = '127.0.0.1'; Listener = $baseListener; NetBios = 'PEER-ONE'; Dns = 'peer-one.local' },
            @{ Ip = '127.0.0.2'; Listener = $secondListener; NetBios = 'PEER-TWO'; Dns = 'peer-two.local' }
        )
        $workers = @()
        try {
            foreach ($spec in $responderSpecs) {
                $hdr = New-TestNtlmType2Header -NetBiosName $spec.NetBios -DnsName $spec.Dns
                $respBytes = [System.Text.Encoding]::ASCII.GetBytes(
                    "HTTP/1.1 401 Unauthorized`r`nWWW-Authenticate: $hdr`r`nContent-Length: 0`r`nConnection: close`r`n`r`n"
                )
                $ps = [PowerShell]::Create()
                [void]$ps.AddScript({
                    param($Listener, $ResponseBytes)
                    try {
                        # First accept is the TCP reachability probe; second is the HTTP POST identity probe.
                        for ($n = 0; $n -lt 2; $n++) {
                            $cli = $Listener.AcceptTcpClient()
                            try {
                                $stream = $cli.GetStream()
                                if ($n -eq 1) {
                                    $buf = [byte[]]::new(2048)
                                    $null = $stream.Read($buf, 0, $buf.Length)
                                    $stream.Write($ResponseBytes, 0, $ResponseBytes.Length)
                                    $stream.Flush()
                                }
                            } finally {
                                $cli.Close()
                            }
                        }
                    } catch { }
                }).AddArgument($spec.Listener).AddArgument($respBytes)
                $handle = $ps.BeginInvoke()
                $workers += @{ PowerShell = $ps; Handle = $handle }
            }

            $res = Find-ThunderboltPeer -ComputerNameCandidates @('127.0.0.1', '127.0.0.2') -WinRmPort $authPort -SshPort ($authPort + 1) -TcpTimeoutMs 500
            $p1 = $res.WinRmCandidates | Where-Object { $_.Target -eq '127.0.0.1' }
            $p2 = $res.WinRmCandidates | Where-Object { $_.Target -eq '127.0.0.2' }
            $p1.PeerHostname | Should -Be 'peer-one.local'
            $p1.PeerNetBiosName | Should -Be 'PEER-ONE'
            $p2.PeerHostname | Should -Be 'peer-two.local'
            $p2.PeerNetBiosName | Should -Be 'PEER-TWO'
        } finally {
            $baseListener.Stop()
            $secondListener.Stop()
            foreach ($w in $workers) {
                try {
                    if ($w.Handle.AsyncWaitHandle.WaitOne(2000)) {
                        $null = $w.PowerShell.EndInvoke($w.Handle)
                    }
                } catch { }
                finally {
                    $w.PowerShell.Dispose()
                }
            }
        }
    }
}
