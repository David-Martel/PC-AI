#Requires -Version 7.0
function Find-ThunderboltPeer {
    [CmdletBinding()]
    [OutputType([PSCustomObject])]
    param(
        [Parameter()]
        [string[]]$ComputerNameCandidates = @(
            'dtm-p1gen9',
            'dtm-p1gen7',
            'dtm-carbon-two',
            'dtm-super-nuc',
            'dtm-supernuc',
            'dtm-work',
            'dtm-work-mobo',
            'minisforum'
        ),

        [Parameter()]
        [int]$WinRmPort = 5985,

        [Parameter()]
        [int]$SshPort = 22,

        [Parameter()]
        [ValidateRange(250, 10000)]
        [int]$TcpTimeoutMs = 1500,

        [Parameter()]
        [switch]$IncludeRaw
    )

    Set-StrictMode -Version Latest
    $ErrorActionPreference = 'Stop'

    function Format-PcaiMacAddress {
        param([object]$RawValue)
        if ($null -eq $RawValue) { return $null }
        $mac = [string]$RawValue
        if ([string]::IsNullOrWhiteSpace($mac)) { return $null }
        $trimmed = $mac.Trim()
        $hex = $trimmed -replace '[:\-\s]', ''
        if ($hex -match '^[0-9A-Fa-f]{12}$') {
            $upper = $hex.ToUpperInvariant()
            return '{0}:{1}:{2}:{3}:{4}:{5}' -f `
                $upper.Substring(0, 2), $upper.Substring(2, 2), $upper.Substring(4, 2), `
                $upper.Substring(6, 2), $upper.Substring(8, 2), $upper.Substring(10, 2)
        }
        return $trimmed
    }

    function Get-PcaiCimInstancesScoped {
        param(
            [Parameter(Mandatory)][string]$Namespace,
            [Parameter(Mandatory)][string]$ClassName,
            [Parameter(Mandatory)][string]$Filter
        )
        try {
            return @(Get-CimInstance -Namespace $Namespace -ClassName $ClassName -Filter $Filter -ErrorAction Stop)
        } catch {
            Write-Verbose "Scoped CIM query failed for ${Namespace}:${ClassName} ($Filter): $($_.Exception.Message). Retrying unfiltered."
            return @(Get-CimInstance -Namespace $Namespace -ClassName $ClassName -ErrorAction SilentlyContinue)
        }
    }

    # ── Phase 1: Discover Thunderbolt/USB4 adapters via MSFT_NetAdapter (fast) or Win32_NetworkAdapter fallback ──
    # Note: Win32_NetworkAdapter.Index is the WMI DeviceID, whereas InterfaceIndex
    # is the TCP/IP stack interface index used by MSFT_NetIPAddress/MSFT_NetNeighbor.
    $adapters = @(
        Get-CimInstance -Namespace root/StandardCimv2 -ClassName MSFT_NetAdapter -ErrorAction SilentlyContinue |
        Where-Object {
            $_.Name -and (
                $_.InterfaceDescription -match 'USB4|Thunderbolt|P2P' -or
                $_.Name -match 'USB4|Thunderbolt|P2P' -or
                $_.PnPDeviceID -match 'PROT_USB4NET|THUNDERBOLT|USB4'
            )
        } |
        Sort-Object InterfaceIndex |
        ForEach-Object {
            $rawMac = $null
            $netAddrsProp = $_.PSObject.Properties['NetworkAddresses']
            if ($netAddrsProp -and $null -ne $netAddrsProp.Value) {
                $firstNetAddr = @($netAddrsProp.Value) | Where-Object { -not [string]::IsNullOrWhiteSpace([string]$_) } | Select-Object -First 1
                if ($firstNetAddr) { $rawMac = $firstNetAddr }
            }
            if (-not $rawMac) {
                $permProp = $_.PSObject.Properties['PermanentAddress']
                if ($permProp -and -not [string]::IsNullOrWhiteSpace([string]$permProp.Value)) {
                    $rawMac = $permProp.Value
                }
            }
            $txProp = $_.PSObject.Properties['TransmitLinkSpeed']
            $rxProp = $_.PSObject.Properties['ReceiveLinkSpeed']
            $resolvedSpeed = if ($txProp -and $null -ne $txProp.Value -and [uint64]$txProp.Value -gt 0 -and [uint64]$txProp.Value -lt [uint64]::MaxValue) {
                [uint64]$txProp.Value
            } elseif ($rxProp -and $null -ne $rxProp.Value -and [uint64]$rxProp.Value -gt 0 -and [uint64]$rxProp.Value -lt [uint64]::MaxValue) {
                [uint64]$rxProp.Value
            } else {
                $null
            }
            $opProp = $_.PSObject.Properties['InterfaceOperationalStatus']
            $statusText = if ($opProp -and $null -ne $opProp.Value -and [int]$opProp.Value -eq 1) { 'Up' } else { 'Disconnected' }
            $ifIdx = [int]$_.InterfaceIndex
            [PSCustomObject]@{
                Name                 = $_.InterfaceDescription
                InterfaceDescription = $_.InterfaceDescription
                InterfaceAlias       = $_.Name
                Status               = $statusText
                MacAddress           = (Format-PcaiMacAddress -RawValue $rawMac)
                LinkSpeed            = $resolvedSpeed
                ifIndex              = $ifIdx
                WmiIndex             = $ifIdx
                PnpDeviceId          = $_.PnPDeviceID
            }
        })

    if ($adapters.Count -eq 0) {
        $adapters = @(Get-CimInstance -ClassName Win32_NetworkAdapter -ErrorAction SilentlyContinue |
            Where-Object {
                $_.NetConnectionID -and (
                    $_.Description -match 'USB4|Thunderbolt|P2P' -or
                    $_.Name -match 'USB4|Thunderbolt|P2P' -or
                    $_.PNPDeviceID -match 'PROT_USB4NET|THUNDERBOLT|USB4'
                )
            } |
            Sort-Object Index |
            ForEach-Object {
                $propIfIndex = $_.PSObject.Properties['InterfaceIndex']
                $resolvedIfIndex = if ($propIfIndex -and $null -ne $propIfIndex.Value -and [int]$propIfIndex.Value -gt 0) {
                    [int]$propIfIndex.Value
                } else {
                    [int]$_.Index
                }
                [PSCustomObject]@{
                    Name                 = $_.Name
                    InterfaceDescription = $_.Description
                    InterfaceAlias       = $_.NetConnectionID
                    Status               = if ($_.NetEnabled) { 'Up' } else { 'Disconnected' }
                    MacAddress           = $_.MACAddress
                    LinkSpeed            = $_.Speed
                    ifIndex              = $resolvedIfIndex
                    WmiIndex             = [int]$_.Index
                    PnpDeviceId          = $_.PNPDeviceID
                }
            })
    }

    # ── Phase 1b: Discover USB4/Thunderbolt Host Routers & Dock/Hub Topology ──
    $topologyRouters = @(Get-CimInstance -ClassName Win32_PnPEntity -Filter "PNPDeviceID LIKE 'USB4\\%' OR Name LIKE '%USB4%' OR Name LIKE '%Thunderbolt%'" -ErrorAction SilentlyContinue |
        Where-Object {
            $_.PNPDeviceID -match '^USB4\\VID_' -or
            $_.Name -match 'USB4\(TM\) Host Router|USB4.*Device Router|Thunderbolt.*Router'
        } |
        ForEach-Object {
            [PSCustomObject]@{
                Name        = $_.Name
                PnpDeviceId = $_.PNPDeviceID
                Status      = $_.Status
                Role        = if ($_.Name -match 'Host Router') { 'HostRouter' } elseif ($_.Name -match 'Device Router|Hub|Dock') { 'DeviceRouter' } else { 'USB4Peripheral' }
            }
        })

    # ── Phase 2: Gather IP addresses, neighbors, and APIPA route conflicts ──
    $interfaceIndexes = @($adapters | ForEach-Object { [int]$_.ifIndex })
    $localAddresses = @()
    $neighbors = @()
    $apipaRouteConflicts = @()

    if ($interfaceIndexes.Count -gt 0) {
        $indexSet = [System.Collections.Generic.HashSet[int]]::new()
        foreach ($idx in $interfaceIndexes) { [void]$indexSet.Add($idx) }
        $ifIndexFilter = Get-PcaiInterfaceIndexFilter -InterfaceIndexes $interfaceIndexes

        # IP addresses via StandardCimv2 (scoped by WQL InterfaceIndex filter)
        $localAddresses = @(
            Get-CimInstance -Namespace root/StandardCimv2 -ClassName MSFT_NetIPAddress -Filter $ifIndexFilter -ErrorAction SilentlyContinue |
            Where-Object { $indexSet.Contains([int]$_.InterfaceIndex) } |
            ForEach-Object {
                $family = switch ([int]$_.AddressFamily) { 2 { 'IPv4' }; 23 { 'IPv6' }; default { 'Other' } }
                [PSCustomObject]@{
                    InterfaceIndex  = [int]$_.InterfaceIndex
                    InterfaceAlias  = $_.InterfaceAlias
                    AddressFamily   = $family
                    IPAddress       = $_.IPAddress
                    PrefixLength    = $_.PrefixLength
                }
            })

        # Neighbors via StandardCimv2 (scoped by WQL InterfaceIndex filter)
        $neighbors = @(
            Get-CimInstance -Namespace root/StandardCimv2 -ClassName MSFT_NetNeighbor -Filter $ifIndexFilter -ErrorAction SilentlyContinue |
            Where-Object {
                $indexSet.Contains([int]$_.InterfaceIndex) -and
                $_.IPAddress -and
                $_.State -notin @(0, '0', 'Unreachable', 'Invalid', 1, '1', 'Incomplete') -and
                $_.IPAddress -notin @('255.255.255.255', '169.254.255.255') -and
                $_.IPAddress -notmatch '^(22[4-9]|23\d)\.' -and
                $_.IPAddress -notlike 'ff*' -and
                $_.LinkLayerAddress -and
                $_.LinkLayerAddress -notin @('00-00-00-00-00-00', '00:00:00:00:00:00', 'FF-FF-FF-FF-FF-FF', 'ff-ff-ff-ff-ff-ff', 'ff:ff:ff:ff:ff:ff') -and
                $_.IPAddress -ne 'ff02::1'
            } |
            ForEach-Object {
                [PSCustomObject]@{
                    InterfaceIndex   = [int]$_.InterfaceIndex
                    InterfaceAlias   = $_.InterfaceAlias
                    IPAddress        = $_.IPAddress
                    LinkLayerAddress = $_.LinkLayerAddress
                    State            = [string]$_.State
                }
            })

        # Detect competing 169.254.0.0/16 routes on non-USB4 interfaces (e.g. vEthernet (WSL))
        $allApipaRoutes = @(
            Get-PcaiCimInstancesScoped -Namespace 'root/StandardCimv2' -ClassName 'MSFT_NetRoute' -Filter "DestinationPrefix = '169.254.0.0/16'" |
            Where-Object { $_.DestinationPrefix -eq '169.254.0.0/16' }
        )
        $allIpInterfaces = @{}
        foreach ($ipIf in @(Get-PcaiCimInstancesScoped -Namespace 'root/StandardCimv2' -ClassName 'MSFT_NetIPInterface' -Filter 'AddressFamily = 2' | Where-Object { $_.AddressFamily -eq 2 })) {
            $allIpInterfaces[[int]$ipIf.InterfaceIndex] = $ipIf
        }
        $usb4ApipaMetrics = @(foreach ($idx in $interfaceIndexes) {
            if ($allIpInterfaces.ContainsKey($idx)) {
                [int]$allIpInterfaces[$idx].InterfaceMetric
            }
        })
        $minUsb4Metric = if ($usb4ApipaMetrics.Count -gt 0) { ($usb4ApipaMetrics | Measure-Object -Minimum).Minimum } else { 15 }
        foreach ($r in $allApipaRoutes) {
            $rIdx = [int]$r.InterfaceIndex
            if (-not $indexSet.Contains($rIdx) -and $allIpInterfaces.ContainsKey($rIdx)) {
                $otherIf = $allIpInterfaces[$rIdx]
                $otherEff = [int]$r.RouteMetric + [int]$otherIf.InterfaceMetric
                $usb4Eff  = 256 + $minUsb4Metric
                if ($otherEff -lt $usb4Eff -or ($otherEff -eq $usb4Eff -and $rIdx -lt ($interfaceIndexes | Measure-Object -Minimum).Minimum)) {
                    $apipaRouteConflicts += [PSCustomObject]@{
                        ConflictingInterfaceAlias = $otherIf.InterfaceAlias
                        ConflictingInterfaceIndex = $rIdx
                        ConflictingInterfaceMetric = [int]$otherIf.InterfaceMetric
                        Usb4InterfaceMetric       = $minUsb4Metric
                        Recommendation            = "Lower USB4 InterfaceMetric to 5 or raise '$($otherIf.InterfaceAlias)' InterfaceMetric so 169.254.0.0/16 traffic routes over USB4 P2P."
                    }
                }
            }
        }
    }

    # ── Phase 3: Build candidate target set & per-interface source IP map ──
    $candidateTargets = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    $sourceIpByTarget = @{}
    $localIpv4ByIfIndex = @{}
    foreach ($addr in $localAddresses) {
        if ($addr.AddressFamily -eq 'IPv4' -and $addr.IPAddress -match '^\d+\.\d+\.\d+\.\d+$') {
            if (-not $localIpv4ByIfIndex.ContainsKey([int]$addr.InterfaceIndex)) {
                $localIpv4ByIfIndex[[int]$addr.InterfaceIndex] = [string]$addr.IPAddress
            }
        }
    }
    $effectiveCandidates = if ($PSBoundParameters.ContainsKey('ComputerNameCandidates')) {
        @($ComputerNameCandidates)
    } else {
        @(Get-PcaiThunderboltPeerCandidates -FallbackCandidates $ComputerNameCandidates)
    }
    foreach ($name in $effectiveCandidates) {
        if (-not [string]::IsNullOrWhiteSpace($name)) {
            [void]$candidateTargets.Add($name.Trim())
        }
    }
    foreach ($neighbor in $neighbors) {
        if (-not [string]::IsNullOrWhiteSpace($neighbor.IPAddress) -and $neighbor.IPAddress -match '^\d+\.\d+\.\d+\.\d+$') {
            $nIp = [string]$neighbor.IPAddress
            [void]$candidateTargets.Add($nIp)
            $nIfIdx = [int]$neighbor.InterfaceIndex
            if ($localIpv4ByIfIndex.ContainsKey($nIfIdx)) {
                $sourceIpByTarget[$nIp] = $localIpv4ByIfIndex[$nIfIdx]
            }
        }
    }

    # ── Phase 4: DNS resolution (async with shared deadline) ─────────────
    $dnsTimeoutMs = [Math]::Min($TcpTimeoutMs, 2000)
    $dnsTasks = [System.Collections.Generic.Dictionary[string, System.Threading.Tasks.Task]]::new()
    foreach ($target in $candidateTargets) {
        $dnsTasks[$target] = [System.Net.Dns]::GetHostAddressesAsync($target)
    }

    $dnsWatch = [System.Diagnostics.Stopwatch]::StartNew()
    $resolvedAddressesByTarget = @{}
    $nameResolution = @(foreach ($target in @($candidateTargets)) {
        $task = $dnsTasks[$target]
        $resolved = @()
        try {
            $remainingMs = [Math]::Max(0, $dnsTimeoutMs - [int]$dnsWatch.ElapsedMilliseconds)
            if ($task.Wait($remainingMs)) {
                $resolved = @($task.Result | ForEach-Object { $_.IPAddressToString })
            }
        } catch { }
        if ($resolved.Count -gt 0) {
            $resolvedAddressesByTarget[$target] = @($resolved)
        }
        [PSCustomObject]@{
            Target          = $target
            Resolved        = $resolved.Count -gt 0
            ResolvedAddress = $resolved
        }
    })
    $dnsWatch.Stop()

    # ── Phase 5: Single-runspace concurrent async TCP probe & NTLM identity ──
    $usb4LocalIpv4 = @(
        $localAddresses |
        Where-Object { $_.AddressFamily -eq 'IPv4' -and $_.IPAddress -match '^\d+\.\d+\.\d+\.\d+$' } |
        Select-Object -ExpandProperty IPAddress
    )
    $primarySourceIp = if ($usb4LocalIpv4.Count -gt 0) { [string]$usb4LocalIpv4[0] } else { $null }

    function Start-PcaiTcpProbeItem {
        param(
            [Parameter(Mandatory)][hashtable]$State,
            [Parameter(Mandatory)][int]$Port,
            [Parameter(Mandatory)][int]$TimeoutMs,
            [Parameter(Mandatory)][string]$Phase,
            [Parameter(Mandatory)][System.Diagnostics.Stopwatch]$Watch,
            [Parameter(Mandatory)][AllowEmptyCollection()][System.Collections.Generic.List[object]]$PendingList
        )
        $deadlineMs = $Watch.ElapsedMilliseconds + $TimeoutMs
        foreach ($addrStr in $State.ConnectAddresses) {
            $ip = $null
            if (-not [System.Net.IPAddress]::TryParse($addrStr, [ref]$ip)) { continue }
            $client = $null
            try {
                if ($State.SourceIp -and $ip.AddressFamily -eq [System.Net.Sockets.AddressFamily]::InterNetwork -and $addrStr -match '^169\.254\.') {
                    $localEp = [System.Net.IPEndPoint]::new([System.Net.IPAddress]::Parse($State.SourceIp), 0)
                    $client = [System.Net.Sockets.TcpClient]::new($localEp)
                } else {
                    $client = [System.Net.Sockets.TcpClient]::new($ip.AddressFamily)
                }
                $async = $client.BeginConnect($ip, $Port, $null, $null)
                $PendingList.Add([PSCustomObject]@{
                    State      = $State
                    Port       = $Port
                    Phase      = $Phase
                    Address    = $addrStr
                    DeadlineMs = $deadlineMs
                    Client     = $client
                    Async      = $async
                    Done       = $false
                })
            } catch {
                if ($null -ne $client) { $client.Close() }
            }
        }
    }

    function ConvertFrom-WsManNtlmChallenge {
        param([string]$AuthenticateHeader)
        if ([string]::IsNullOrWhiteSpace($AuthenticateHeader)) { return $null }
        if ($AuthenticateHeader -notmatch '(?i)Negotiate\s+([A-Za-z0-9+/=]+)') { return $null }
        try {
            $bytes = [Convert]::FromBase64String($Matches[1])
            if ($bytes.Length -lt 48) { return $null }
            $tInfoLen = [int][BitConverter]::ToUInt16($bytes, 40)
            $tInfoOff = [int][BitConverter]::ToUInt32($bytes, 44)
            if ($tInfoOff -lt 0 -or $tInfoLen -le 0 -or $tInfoOff -ge $bytes.Length) { return $null }
            $tInfoEnd = [Math]::Min($tInfoOff + $tInfoLen, $bytes.Length)
            $pos = $tInfoOff
            $nbName = $null
            $dnsName = $null
            while ($pos + 4 -le $tInfoEnd) {
                $avId = [BitConverter]::ToUInt16($bytes, $pos)
                $avLen = [int][BitConverter]::ToUInt16($bytes, $pos + 2)
                $pos += 4
                if ($avId -eq 0) { break }
                if (($pos + $avLen) -le $tInfoEnd) {
                    if ($avId -eq 1) { $nbName = [System.Text.Encoding]::Unicode.GetString($bytes, $pos, $avLen) }
                    elseif ($avId -eq 3) { $dnsName = [System.Text.Encoding]::Unicode.GetString($bytes, $pos, $avLen) }
                }
                $pos += $avLen
            }
            if ($dnsName -or $nbName) {
                return [PSCustomObject]@{
                    NetBiosComputerName = $nbName
                    DnsComputerName     = $dnsName
                }
            }
        } catch { }
        return $null
    }

    function Get-WsManNtlmPeerIdentitiesConcurrent {
        param(
            [Parameter(Mandatory)][AllowEmptyCollection()][object[]]$Targets,
            [Parameter(Mandatory)][int]$Port,
            [Parameter(Mandatory)][int]$TimeoutMs,
            [int]$MaxConcurrency = 8
        )
        $results = @{}
        if ($Targets.Count -eq 0) { return $results }

        $type1B64 = 'TlRMTVNTUAABAAAAB4IIogAAAAAAAAAAAAAAAAAAAAAGAbEdAAAADw=='
        $identityTimeoutMs = [Math]::Max($TimeoutMs, 1500)
        $handler = [System.Net.Http.HttpClientHandler]::new()
        $handler.UseProxy = $false
        $handler.AllowAutoRedirect = $false
        $client = [System.Net.Http.HttpClient]::new($handler)
        try {
            $client.Timeout = [System.Threading.Timeout]::InfiniteTimeSpan
            for ($offset = 0; $offset -lt $Targets.Count; $offset += $MaxConcurrency) {
                $batchEnd = [Math]::Min($offset + $MaxConcurrency, $Targets.Count)
                $cts = [System.Threading.CancellationTokenSource]::new($identityTimeoutMs)
                $batchItems = [System.Collections.Generic.List[hashtable]]::new()
                $tasks = [System.Collections.Generic.List[System.Threading.Tasks.Task]]::new()
                try {
                    for ($i = $offset; $i -lt $batchEnd; $i++) {
                        $entry = $Targets[$i]
                        $req = $null
                        try {
                            $parsedUriIp = $null
                            $uriHost = if ([System.Net.IPAddress]::TryParse($entry.HostTarget, [ref]$parsedUriIp) -and $parsedUriIp.AddressFamily -eq [System.Net.Sockets.AddressFamily]::InterNetworkV6) {
                                "[$($entry.HostTarget)]"
                            } else {
                                $entry.HostTarget
                            }
                            $req = [System.Net.Http.HttpRequestMessage]::new(
                                [System.Net.Http.HttpMethod]::Post,
                                "http://${uriHost}:${Port}/wsman"
                            )
                            $req.Content = [System.Net.Http.ByteArrayContent]::new([byte[]]::new(0))
                            [void]$req.Headers.TryAddWithoutValidation('Authorization', "Negotiate $type1B64")
                            $task = $client.SendAsync($req, [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead, $cts.Token)
                            $batchItems.Add(@{
                                Key      = $entry.Key
                                Request  = $req
                                Task     = $task
                                Response = $null
                            })
                            $tasks.Add($task)
                        } catch {
                            if ($null -ne $req) { $req.Dispose() }
                            $results[$entry.Key] = $null
                        }
                    }

                    if ($tasks.Count -gt 0) {
                        try {
                            [void][System.Threading.Tasks.Task]::WhenAll($tasks.ToArray()).Wait()
                        } catch { }
                    }

                    foreach ($item in $batchItems) {
                        $identity = $null
                        if ($item.Task.Status -eq [System.Threading.Tasks.TaskStatus]::RanToCompletion) {
                            $item.Response = $item.Task.Result
                            $authValues = $null
                            if ($item.Response -and $item.Response.Headers.TryGetValues('WWW-Authenticate', [ref]$authValues)) {
                                foreach ($headerVal in $authValues) {
                                    $identity = ConvertFrom-WsManNtlmChallenge -AuthenticateHeader $headerVal
                                    if ($identity) { break }
                                }
                            }
                        }
                        $results[$item.Key] = $identity
                    }
                } finally {
                    foreach ($item in $batchItems) {
                        if ($null -ne $item.Response) {
                            try { $item.Response.Dispose() } catch { }
                        }
                        if ($null -ne $item.Request) {
                            try { $item.Request.Dispose() } catch { }
                        }
                    }
                    $cts.Dispose()
                }
            }
        } finally {
            $client.Dispose()
            $handler.Dispose()
        }
        return $results
    }

    $targetStates = [System.Collections.Generic.List[hashtable]]::new()
    $pendingProbes = [System.Collections.Generic.List[object]]::new()
    $tbShareTimeoutMs = [Math]::Min($TcpTimeoutMs, 750)

    foreach ($target in $candidateTargets) {
        $parsedLiteral = $null
        $isIpLiteral = [System.Net.IPAddress]::TryParse($target, [ref]$parsedLiteral)
        $connectAddresses = @(if ($isIpLiteral) {
            $target
        } elseif ($resolvedAddressesByTarget.ContainsKey($target)) {
            $resolvedAddressesByTarget[$target]
        })
        $sourceIpLocal = if ($sourceIpByTarget.ContainsKey($target)) {
            [string]$sourceIpByTarget[$target]
        } else {
            $firstMapHit = $connectAddresses | Where-Object { $sourceIpByTarget.ContainsKey($_) } | Select-Object -First 1
            if ($firstMapHit) { [string]$sourceIpByTarget[$firstMapHit] } else { $primarySourceIp }
        }
        $reachable = @{}
        $reachable[$WinRmPort] = $false
        $reachable[$SshPort] = $false
        $reachable[445] = $false
        $reachable[6547] = $false
        $connectedHost = @{}
        $connectedHost[$WinRmPort] = $null
        $connectedHost[$SshPort] = $null
        $connectedHost[445] = $null
        $connectedHost[6547] = $null

        $targetStates.Add(@{
            Target           = $target
            IsIpLiteral      = $isIpLiteral
            ConnectAddresses = $connectAddresses
            SourceIp         = $sourceIpLocal
            ShouldProbe      = ($isIpLiteral -or $connectAddresses.Count -gt 0)
            SecondaryStarted = $false
            Reachable        = $reachable
            ConnectedHost    = $connectedHost
        })
    }

    $probeWatch = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        foreach ($state in $targetStates) {
            if (-not $state.ShouldProbe) { continue }
            Start-PcaiTcpProbeItem -State $state -Port $WinRmPort -TimeoutMs $TcpTimeoutMs -Phase 'primary' -Watch $probeWatch -PendingList $pendingProbes
            Start-PcaiTcpProbeItem -State $state -Port $SshPort -TimeoutMs $TcpTimeoutMs -Phase 'primary' -Watch $probeWatch -PendingList $pendingProbes
            if ($state.IsIpLiteral) {
                $state.SecondaryStarted = $true
                Start-PcaiTcpProbeItem -State $state -Port 445 -TimeoutMs $TcpTimeoutMs -Phase 'secondary' -Watch $probeWatch -PendingList $pendingProbes
                Start-PcaiTcpProbeItem -State $state -Port 6547 -TimeoutMs $tbShareTimeoutMs -Phase 'secondary' -Watch $probeWatch -PendingList $pendingProbes
            }
        }

        while ($pendingProbes.Count -gt 0) {
            $anyOpen = $false
            for ($i = 0; $i -lt $pendingProbes.Count; $i++) {
                $item = $pendingProbes[$i]
                if ($item.Done) { continue }
                if ($item.State.Reachable[$item.Port]) {
                    $item.Done = $true
                    continue
                }
                if ($item.Async.IsCompleted) {
                    $item.Done = $true
                    try {
                        $item.Client.EndConnect($item.Async)
                        if ($item.Client.Connected) {
                            $item.State.Reachable[$item.Port] = $true
                            $item.State.ConnectedHost[$item.Port] = $item.Address
                            if ($item.Phase -eq 'primary' -and -not $item.State.SecondaryStarted) {
                                $item.State.SecondaryStarted = $true
                                Start-PcaiTcpProbeItem -State $item.State -Port 445 -TimeoutMs $TcpTimeoutMs -Phase 'secondary' -Watch $probeWatch -PendingList $pendingProbes
                                Start-PcaiTcpProbeItem -State $item.State -Port 6547 -TimeoutMs $tbShareTimeoutMs -Phase 'secondary' -Watch $probeWatch -PendingList $pendingProbes
                            }
                        }
                    } catch { }
                } elseif ($probeWatch.ElapsedMilliseconds -ge $item.DeadlineMs) {
                    $item.Done = $true
                } else {
                    $anyOpen = $true
                }
            }
            if (-not $anyOpen) { break }
            Start-Sleep -Milliseconds 10
        }
    } finally {
        foreach ($item in $pendingProbes) {
            if ($null -ne $item.Client) {
                try { $item.Client.Close() } catch { }
            }
        }
        $probeWatch.Stop()
    }

    $identityTargets = [System.Collections.Generic.List[object]]::new()
    foreach ($state in $targetStates) {
        if ($state.Reachable[$WinRmPort]) {
            $winRmConnectedHost = if ($state.ConnectedHost[$WinRmPort]) {
                [string]$state.ConnectedHost[$WinRmPort]
            } else {
                [string]$state.ConnectAddresses[0]
            }
            $identityTargets.Add([PSCustomObject]@{
                Key        = $state.Target
                HostTarget = $winRmConnectedHost
            })
        }
    }
    $identitiesByTarget = Get-WsManNtlmPeerIdentitiesConcurrent -Targets $identityTargets.ToArray() -Port $WinRmPort -TimeoutMs $TcpTimeoutMs -MaxConcurrency 8

    $winRmCandidates = @(foreach ($state in $targetStates) {
        $tcpReachable = [bool]$state.Reachable[$WinRmPort]
        $sshReachable = [bool]$state.Reachable[$SshPort]
        $smbReachable = [bool]$state.Reachable[445]
        $tbShareReachable = [bool]$state.Reachable[6547]
        $peerIdentity = if ($identitiesByTarget.ContainsKey($state.Target)) { $identitiesByTarget[$state.Target] } else { $null }

        [PSCustomObject]@{
            Target                  = $state.Target
            PeerHostname            = if ($peerIdentity) { $peerIdentity.DnsComputerName } else { $null }
            PeerNetBiosName         = if ($peerIdentity) { $peerIdentity.NetBiosComputerName } else { $null }
            WinRmPort               = $WinRmPort
            SshPort                 = $SshPort
            TcpTimeoutMs            = $TcpTimeoutMs
            TcpReachable            = $tcpReachable
            SshReachable            = $sshReachable
            SmbReachable            = $smbReachable
            ThunderboltShareChannel = $tbShareReachable
        }
    })

    # ── Phase 6: Optional raw diagnostics ────────────────────────────────
    $raw = $null
    if ($IncludeRaw) {
        $raw = [PSCustomObject]@{
            IpConfig = (ipconfig /all | Out-String).Trim()
            Arp      = (arp -a | Out-String).Trim()
            Route    = (route print | Out-String).Trim()
        }
    }

    # ── Result ───────────────────────────────────────────────────────────
    return [PSCustomObject]@{
        Timestamp           = Get-Date
        LocalComputer       = $env:COMPUTERNAME
        AdapterCount        = $adapters.Count
        Adapters            = @($adapters)
        Usb4Topology        = @($topologyRouters)
        LocalAddresses      = @($localAddresses)
        Neighbors           = @($neighbors)
        ApipaRouteConflicts = @($apipaRouteConflicts)
        NameResolution      = @($nameResolution)
        WinRmCandidates     = @($winRmCandidates)
        Raw                 = $raw
    }
}
