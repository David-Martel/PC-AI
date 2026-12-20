#Requires -Version 7.0
<#
.SYNOPSIS
    Discovers Thunderbolt / USB4 networking adapters and reports link state, IP data,
    peer candidates, and tuning hints.

.DESCRIPTION
    Uses CIM and StandardCimv2 classes instead of NetTCPIP cmdlets so it remains
    usable on constrained Windows shells where the networking module is unavailable.
    The function focuses on USB4 / Thunderbolt networking surfaces such as:

      - USB4(TM) P2P Network Adapter
      - USB4(TM) Host Router
      - Thunderbolt routers and controllers

    Peer discovery is based on MSFT_NetNeighbor entries for the selected interface.
    When -ProbeWinRM is specified, IPv4 peer candidates are tested with Test-WSMan.

.PARAMETER InterfaceAlias
    Optional interface alias filter such as 'Ethernet 11'. When omitted, all
    Thunderbolt / USB4 networking adapters are returned.

.PARAMETER ProbeWinRM
    Attempt Test-WSMan against discovered IPv4 peer candidates.

.OUTPUTS
    PSCustomObject[] with adapter, IP, neighbor, and recommendation details.
#>
function New-ThunderboltPnpCimReader {
    [CmdletBinding()]
    param()

    if (-not $IsWindows) { return $null }

    $session = $null
    $queryOptions = $null
    try {
        $session = CimCmdlets\New-CimSession -ErrorAction Stop
        $queryOptions = [Microsoft.Management.Infrastructure.Options.CimOperationOptions]::new()
        $queryOptions.Timeout = [TimeSpan]::FromSeconds(5)
    }
    catch {
        Write-Verbose "Direct CIM session for PnP ancestry unavailable: $($_.Exception.Message)"
        if ($null -ne $queryOptions) { $queryOptions.Dispose() }
        if ($null -ne $session) { $session.Dispose() }
        return $null
    }

    return @{
        GetParent        = {
            param([string]$DeviceId)
            $entity = $null
            $methodParams = $null
            $methodResult = $null
            try {
                $entity = [Microsoft.Management.Infrastructure.CimInstance]::new('Win32_PnPEntity', 'root/cimv2')
                $entity.CimInstanceProperties.Add(
                    [Microsoft.Management.Infrastructure.CimProperty]::Create(
                        'DeviceID',
                        $DeviceId,
                        [Microsoft.Management.Infrastructure.CimType]::String,
                        [Microsoft.Management.Infrastructure.CimFlags]::Key
                    )
                )
                $methodParams = [Microsoft.Management.Infrastructure.CimMethodParametersCollection]::new()
                $methodParams.Add(
                    [Microsoft.Management.Infrastructure.CimMethodParameter]::Create(
                        'devicePropertyKeys',
                        [string[]]@('DEVPKEY_Device_Parent'),
                        [Microsoft.Management.Infrastructure.CimType]::StringArray,
                        [Microsoft.Management.Infrastructure.CimFlags]::In
                    )
                )
                $methodResult = $session.InvokeMethod(
                    'root/cimv2',
                    $entity,
                    'GetDeviceProperties',
                    $methodParams,
                    $queryOptions
                )
                if ($null -ne $methodResult -and $null -ne $methodResult.ReturnValue -and
                    [uint32]$methodResult.ReturnValue.Value -eq 0) {
                    $deviceProps = @($methodResult.OutParameters['deviceProperties'].Value)
                    if ($deviceProps.Count -gt 0 -and $null -ne $deviceProps[0]) {
                        $dataProp = $deviceProps[0].CimInstanceProperties['Data']
                        if ($null -ne $dataProp -and $null -ne $dataProp.Value) {
                            return [string]$dataProp.Value
                        }
                    }
                }
                return $null
            }
            catch {
                return $null
            }
            finally {
                if ($null -ne $methodResult) { $methodResult.Dispose() }
                if ($null -ne $methodParams) { $methodParams.Dispose() }
                if ($null -ne $entity) { $entity.Dispose() }
            }
        }.GetNewClosure()
        GetDockDeviceIds = {
            $dockIds = [System.Collections.Generic.List[string]]::new()
            try {
                foreach ($dockDev in $session.QueryInstances(
                        'root/cimv2',
                        'WQL',
                        "SELECT DeviceID FROM Win32_PnPEntity WHERE Present = TRUE AND DeviceID LIKE 'USB4\\%'",
                        $queryOptions)) {
                    $dId = [string]$dockDev.CimInstanceProperties['DeviceID'].Value
                    if ($dId -and $dId.StartsWith('USB4\VID_', [System.StringComparison]::OrdinalIgnoreCase)) {
                        $dockIds.Add($dId)
                    }
                }
            }
            catch { }
            return $dockIds.ToArray()
        }.GetNewClosure()
        Dispose          = {
            if ($null -ne $queryOptions) { $queryOptions.Dispose() }
            if ($null -ne $session) { $session.Dispose() }
        }.GetNewClosure()
    }
}

function Get-ThunderboltNetworkStatus {
    [CmdletBinding()]
    [OutputType([PSCustomObject[]])]
    param(
        [Parameter()]
        [string[]]$InterfaceAlias,

        [Parameter()]
        [switch]$ProbeWinRM,

        [Parameter()]
        [ValidateRange(15, 86400)]
        [int]$EvidenceTtlSeconds = 300
    )

    Set-StrictMode -Version Latest
    $ErrorActionPreference = 'Stop'

    function Resolve-PowerCapabilityState {
        param([object]$Value, [string]$DefaultValue = 'Unsupported')

        if ($null -eq $Value) { return $DefaultValue }
        $text = [string]$Value
        if ([string]::IsNullOrWhiteSpace($text)) { return $DefaultValue }
        switch ($text.Trim()) {
            '0' { return 'Unsupported' }
            '1' { return 'Disabled' }
            '2' { return 'Enabled' }
            default { return $text.Trim() }
        }
    }

    function Format-WqlStringLiteral {
        param([Parameter(Mandatory)][string]$Value)
        # WMI WQL escapes backslashes and single quotes with backslash, NOT SQL doubled quotes.
        return $Value.Replace('\', '\\').Replace("'", "\'")
    }

    function Build-WqlOrFilter {
        param(
            [Parameter(Mandatory)][string]$Property,
            [Parameter()][object[]]$Values,
            [Parameter()][switch]$IsNumeric
        )

        $seen = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
        $clauses = [System.Collections.Generic.List[string]]::new()
        foreach ($val in @($Values)) {
            if ($null -eq $val) { continue }
            $text = [string]$val
            if ([string]::IsNullOrWhiteSpace($text)) { continue }
            $key = $text.Trim()
            if (-not $seen.Add($key)) { continue }
            if ($IsNumeric) {
                $clauses.Add("$Property = $key")
            }
            else {
                $escaped = Format-WqlStringLiteral -Value $key
                $clauses.Add("$Property = '$escaped'")
            }
        }
        if ($clauses.Count -eq 0) { return $null }
        return ($clauses -join ' OR ')
    }

    function Get-SafeCimInstance {
        param(
            [Parameter(Mandatory)]
            [string]$ClassName,

            [Parameter()]
            [string]$Namespace = 'root/cimv2',

            [Parameter()]
            [string]$Filter
        )

        try {
            $cimParams = @{
                Namespace   = $Namespace
                ClassName   = $ClassName
                ErrorAction = 'Stop'
            }
            if (-not [string]::IsNullOrWhiteSpace($Filter)) {
                $cimParams['Filter'] = $Filter
            }
            return @(Get-CimInstance @cimParams)
        }
        catch {
            if (-not [string]::IsNullOrWhiteSpace($Filter)) {
                Write-Verbose "Filtered CIM query failed for ${Namespace}:${ClassName} ($Filter): $($_.Exception.Message); retrying unfiltered."
                try {
                    return @(Get-CimInstance -Namespace $Namespace -ClassName $ClassName -ErrorAction Stop)
                }
                catch {
                    Write-Verbose "Unfiltered CIM fallback failed for ${Namespace}:${ClassName}: $($_.Exception.Message)"
                    return @()
                }
            }
            Write-Verbose "CIM query failed for ${Namespace}:${ClassName}: $($_.Exception.Message)"
            return @()
        }
    }

    function Convert-LinkSpeedToGbps {
        param([object]$Speed)

        if ($null -eq $Speed) { return $null }
        $numeric = 0.0
        if (-not [double]::TryParse([string]$Speed, [ref]$numeric)) {
            return $null
        }
        if ($numeric -le 0) { return $null }
        return [math]::Round(($numeric / 1000000000.0), 2)
    }

    function Resolve-NeighborState {
        param([object]$State)

        $text = [string]$State
        if ([string]::IsNullOrWhiteSpace($text)) { return 'Unknown' }
        switch ($text) {
            '0' { return 'Unreachable' }
            '1' { return 'Incomplete' }
            '2' { return 'Probe' }
            '3' { return 'Delay' }
            '4' { return 'Stale' }
            '5' { return 'Reachable' }
            '6' { return 'Permanent' }
        }
        return $text
    }

    $aliasFilter = @{}
    foreach ($alias in @($InterfaceAlias)) {
        if (-not [string]::IsNullOrWhiteSpace($alias)) {
            $aliasFilter[$alias] = $true
        }
    }

    $adapters = @(Get-SafeCimInstance -ClassName 'Win32_NetworkAdapter' |
            Where-Object {
                $_.NetConnectionID -and (
                    $_.Name -match 'Thunderbolt|USB4|P2P Network Adapter' -or
                    $_.Description -match 'Thunderbolt|USB4|P2P Network Adapter' -or
                    $_.PNPDeviceID -match 'PROT_USB4NET|THUNDERBOLT|USB4'
                )
            })

    if ($aliasFilter.Count -gt 0) {
        $adapters = @($adapters | Where-Object { $aliasFilter.ContainsKey($_.NetConnectionID) })
    }

    if ($adapters.Count -eq 0) {
        return @()
    }

    $adapterIndexes = @($adapters | ForEach-Object { $_.Index })
    $adapterAliases = @($adapters | ForEach-Object { $_.NetConnectionID })
    $adapterDeviceIds = @($adapters | ForEach-Object { $_.PNPDeviceID })

    $configFilter = Build-WqlOrFilter -Property 'Index' -Values $adapterIndexes -IsNumeric
    $configsByIndex = @{}
    foreach ($cfg in Get-SafeCimInstance -ClassName 'Win32_NetworkAdapterConfiguration' -Filter $configFilter) {
        $configsByIndex[$cfg.Index] = $cfg
    }

    $aliasIfaceFilter = Build-WqlOrFilter -Property 'InterfaceAlias' -Values $adapterAliases
    $interfacesByAlias = @{}
    foreach ($iface in Get-SafeCimInstance -Namespace 'root/StandardCimv2' -ClassName 'MSFT_NetIPInterface' -Filter $aliasIfaceFilter) {
        if (-not $iface.InterfaceAlias) { continue }
        if (-not $interfacesByAlias.ContainsKey($iface.InterfaceAlias)) {
            $interfacesByAlias[$iface.InterfaceAlias] = [System.Collections.Generic.List[object]]::new()
        }
        $interfacesByAlias[$iface.InterfaceAlias].Add($iface)
    }

    $neighborsByAlias = @{}
    foreach ($neighbor in Get-SafeCimInstance -Namespace 'root/StandardCimv2' -ClassName 'MSFT_NetNeighbor' -Filter $aliasIfaceFilter) {
        if (-not $neighbor.InterfaceAlias) { continue }
        if (-not $neighborsByAlias.ContainsKey($neighbor.InterfaceAlias)) {
            $neighborsByAlias[$neighbor.InterfaceAlias] = [System.Collections.Generic.List[object]]::new()
        }
        $neighborsByAlias[$neighbor.InterfaceAlias].Add($neighbor)
    }

    $nameFilter = Build-WqlOrFilter -Property 'Name' -Values $adapterAliases
    $powerMgmtByAlias = @{}
    foreach ($pm in Get-SafeCimInstance -Namespace 'root/StandardCimv2' -ClassName 'MSFT_NetAdapterPowerManagementSettingData' -Filter $nameFilter) {
        if (-not $pm.Name) { continue }
        $powerMgmtByAlias[$pm.Name] = $pm
    }

    $advFilter = if ($nameFilter) {
        "($nameFilter) AND RegistryKeyword = '*SelectiveSuspend'"
    }
    else {
        "RegistryKeyword = '*SelectiveSuspend'"
    }
    $selectiveSuspendAdvByAlias = @{}
    foreach ($adv in Get-SafeCimInstance -Namespace 'root/StandardCimv2' -ClassName 'MSFT_NetAdapterAdvancedPropertySettingData' -Filter $advFilter) {
        if (-not $adv.Name) { continue }
        $kwProp = $adv.PSObject.Properties['RegistryKeyword']
        if ($kwProp -and [string]$kwProp.Value -eq '*SelectiveSuspend') {
            $dispProp = $adv.PSObject.Properties['DisplayValue']
            if ($dispProp -and -not [string]::IsNullOrWhiteSpace([string]$dispProp.Value)) {
                $selectiveSuspendAdvByAlias[$adv.Name] = [string]$dispProp.Value
            }
        }
    }

    # Batch Win32_PnPSignedDriver into a single filtered query instead of N full table scans.
    $driverFilter = Build-WqlOrFilter -Property 'DeviceID' -Values $adapterDeviceIds
    $driversByDeviceId = [System.Collections.Generic.Dictionary[string, object]]::new([System.StringComparer]::OrdinalIgnoreCase)
    if ($driverFilter) {
        foreach ($drv in Get-SafeCimInstance -ClassName 'Win32_PnPSignedDriver' -Filter $driverFilter) {
            if ($drv -and -not [string]::IsNullOrWhiteSpace([string]$drv.DeviceID)) {
                $driversByDeviceId[[string]$drv.DeviceID] = $drv
            }
        }
    }

    $observedAtUtc = [datetime]::UtcNow
    $expiresAtUtc = $observedAtUtc.AddSeconds($EvidenceTtlSeconds)

    $needsLivePnpAncestry = (@($adapters | Where-Object {
                $propAnc = $_.PSObject.Properties['PnpAncestry']
                (-not $propAnc -or -not $propAnc.Value) -and -not [string]::IsNullOrWhiteSpace([string]$_.PNPDeviceID)
            })).Count -gt 0

    $pnpReader = $null
    $cachedDockDeviceIds = $null
    if ($needsLivePnpAncestry) {
        $pnpReader = New-ThunderboltPnpCimReader
    }

    $results = try {
        foreach ($adapter in $adapters) {
            $cfg = $configsByIndex[$adapter.Index]
            $ifaces = if ($interfacesByAlias.ContainsKey($adapter.NetConnectionID)) {
                $interfacesByAlias[$adapter.NetConnectionID]
            }
            else {
                @()
            }

            $ipv4 = [System.Collections.Generic.List[string]]::new()
            $ipv6 = [System.Collections.Generic.List[string]]::new()
            if ($cfg -and $cfg.IPAddress) {
                foreach ($ip in @($cfg.IPAddress)) {
                    if ($ip -match '^\d+\.\d+\.\d+\.\d+$') {
                        $ipv4.Add([string]$ip)
                    }
                    elseif ($ip -match ':') {
                        $ipv6.Add([string]$ip)
                    }
                }
            }

            $ipv4Interface = $ifaces | Where-Object { $_.AddressFamily -eq 2 } | Select-Object -First 1
            $ipv6Interface = $ifaces | Where-Object { $_.AddressFamily -eq 23 } | Select-Object -First 1

            $driver = $null
            if (-not [string]::IsNullOrWhiteSpace([string]$adapter.PNPDeviceID) -and $driversByDeviceId.ContainsKey([string]$adapter.PNPDeviceID)) {
                $driver = $driversByDeviceId[[string]$adapter.PNPDeviceID]
            }

            $peerCandidates = [System.Collections.Generic.List[object]]::new()
            $adapterNeighbors = if ($neighborsByAlias.ContainsKey($adapter.NetConnectionID)) {
                $neighborsByAlias[$adapter.NetConnectionID]
            }
            else {
                @()
            }
            foreach ($neighbor in $adapterNeighbors) {
            $ip = [string]$neighbor.IPAddress
            if ([string]::IsNullOrWhiteSpace($ip)) { continue }
            if ($ip -eq '255.255.255.255' -or $ip -eq '169.254.255.255') { continue }
            if ($ip -match '^(22[4-9]|23\d)\.' -or $ip -like 'ff*') { continue }

            $state = Resolve-NeighborState -State $neighbor.State
            $mac = [string]$neighbor.LinkLayerAddress
            if ($state -match 'Unreachable|Invalid|Unknown|Incomplete') { continue }
            if ($mac -in @('00-00-00-00-00-00', '00:00:00:00:00:00', 'FF-FF-FF-FF-FF-FF', 'ff-ff-ff-ff-ff-ff', 'ff:ff:ff:ff:ff:ff')) { continue }

            $peer = [PSCustomObject]@{
                IPAddress        = $ip
                LinkLayerAddress = if ([string]::IsNullOrWhiteSpace($mac)) { $null } else { $mac }
                State            = $state
                WsManReachable   = $null
                SshReachable     = $null
                PeerHostname     = $null
            }

            if ($ProbeWinRM -and $ip -match '^\d+\.\d+\.\d+\.\d+$') {
                try {
                    Test-WSMan -ComputerName $ip -ErrorAction Stop | Out-Null
                    $peer.WsManReachable = $true
                }
                catch {
                    $peer.WsManReachable = $false
                }

                # Probe SSH (22/tcp) bound to the USB4 adapter's local IPv4 address when possible
                $sshClient = $null
                try {
                    $localSourceIp = @($ipv4 | Where-Object { $_ -like '169.254.*' } | Select-Object -First 1)
                    if ($localSourceIp.Count -gt 0 -and $ip -like '169.254.*') {
                        $ep = [System.Net.IPEndPoint]::new([System.Net.IPAddress]::Parse($localSourceIp[0]), 0)
                        $sshClient = [System.Net.Sockets.TcpClient]::new($ep)
                    }
                    else {
                        $sshClient = [System.Net.Sockets.TcpClient]::new()
                    }
                    $async = $sshClient.BeginConnect($ip, 22, $null, $null)
                    if ($async.AsyncWaitHandle.WaitOne(1000, $false)) {
                        $sshClient.EndConnect($async)
                        $peer.SshReachable = [bool]$sshClient.Connected
                    }
                    else {
                        $peer.SshReachable = $false
                    }
                }
                catch {
                    $peer.SshReachable = $false
                }
                finally {
                    if ($null -ne $sshClient) { $sshClient.Close() }
                }

                # Decode unauthenticated NTLM Type 2 TargetInfo on 5985/wsman to identify peer hostname
                if ($peer.WsManReachable -eq $true) {
                    try {
                        $type1B64 = 'TlRMTVNTUAABAAAAB4IIogAAAAAAAAAAAAAAAAAAAAAGAbEdAAAADw=='
                        $req = [System.Net.HttpWebRequest]::Create("http://${ip}:5985/wsman")
                        $req.Method = 'POST'
                        $req.ContentLength = 0
                        $req.Timeout = 1500
                        $req.Headers.Add('Authorization', "Negotiate $type1B64")
                        $resp = $null
                        try {
                            $resp = $req.GetResponse()
                        }
                        catch [System.Net.WebException] {
                            $resp = $_.Exception.Response
                        }
                        if ($resp -and $resp.Headers['WWW-Authenticate'] -match 'Negotiate\s+([A-Za-z0-9+/=]+)') {
                            $bytes = [Convert]::FromBase64String($Matches[1])
                            if ($bytes.Length -ge 48) {
                                $tInfoLen = [BitConverter]::ToInt16($bytes, 40)
                                $tInfoOff = [BitConverter]::ToInt32($bytes, 44)
                                $pos = $tInfoOff
                                while ($pos + 4 -le ($tInfoOff + $tInfoLen) -and $pos + 4 -le $bytes.Length) {
                                    $avId = [BitConverter]::ToUInt16($bytes, $pos)
                                    $avLen = [BitConverter]::ToUInt16($bytes, $pos + 2)
                                    $pos += 4
                                    if ($avId -eq 0) { break }
                                    if ($avId -in @(1, 3) -and ($pos + $avLen) -le $bytes.Length) {
                                        $decodedName = [System.Text.Encoding]::Unicode.GetString($bytes, $pos, $avLen)
                                        if (-not [string]::IsNullOrWhiteSpace($decodedName)) {
                                            $peer.PeerHostname = $decodedName
                                        }
                                    }
                                    $pos += $avLen
                                }
                            }
                        }
                    }
                    catch { }
                }
            }

            $peerCandidates.Add($peer)
        }

        $role = if ($adapter.PNPDeviceID -match 'PROT_USB4NET') {
            'P2PNetwork'
        }
        elseif ($adapter.Name -match 'Host Router') {
            'HostRouter'
        }
        elseif ($adapter.Name -match 'Router|Thunderbolt') {
            'Router'
        }
        else {
            'Peripheral'
        }

        $pmRow = $powerMgmtByAlias[$adapter.NetConnectionID]
        $advSelectiveSuspend = $selectiveSuspendAdvByAlias[$adapter.NetConnectionID]
        $defaultSelectiveSuspend = if ($role -eq 'P2PNetwork') { 'Enabled' } else { 'Unsupported' }

        $selectiveSuspend = if ($pmRow -and $null -ne $pmRow.PSObject.Properties['SelectiveSuspend']) {
            Resolve-PowerCapabilityState -Value $pmRow.SelectiveSuspend -DefaultValue ($advSelectiveSuspend ?? $defaultSelectiveSuspend)
        }
        elseif (-not [string]::IsNullOrWhiteSpace($advSelectiveSuspend)) {
            Resolve-PowerCapabilityState -Value $advSelectiveSuspend -DefaultValue $defaultSelectiveSuspend
        }
        else {
            $defaultSelectiveSuspend
        }

        $wakeOnMagicPacket = if ($pmRow -and $null -ne $pmRow.PSObject.Properties['WakeOnMagicPacket']) {
            Resolve-PowerCapabilityState -Value $pmRow.WakeOnMagicPacket -DefaultValue 'Unsupported'
        }
        else {
            'Unsupported'
        }

        $wakeOnPattern = if ($pmRow -and $null -ne $pmRow.PSObject.Properties['WakeOnPattern']) {
            Resolve-PowerCapabilityState -Value $pmRow.WakeOnPattern -DefaultValue 'Unsupported'
        }
        else {
            'Unsupported'
        }

        $arpOffload = if ($pmRow -and $null -ne $pmRow.PSObject.Properties['ArpOffload']) {
            Resolve-PowerCapabilityState -Value $pmRow.ArpOffload -DefaultValue 'Unsupported'
        }
        else {
            'Unsupported'
        }

        $nsOffload = if ($pmRow -and $null -ne $pmRow.PSObject.Properties['NSOffload']) {
            Resolve-PowerCapabilityState -Value $pmRow.NSOffload -DefaultValue 'Unsupported'
        }
        else {
            'Unsupported'
        }

        $transitProhibitions = [System.Collections.Generic.List[string]]::new()
        if ($selectiveSuspend -eq 'Enabled') {
            $transitProhibitions.Add("USB4 adapter '$($adapter.NetConnectionID)' has SelectiveSuspend=Enabled")
        }
        if ($wakeOnMagicPacket -in @('Unsupported', 'Disabled') -or $wakeOnPattern -in @('Unsupported', 'Disabled')) {
            $transitProhibitions.Add("WakeOnMagicPacket=$wakeOnMagicPacket / WakeOnPattern=$wakeOnPattern cannot wake host from S0 low-power idle")
        }
        if ($arpOffload -in @('Unsupported', 'Disabled') -or $nsOffload -in @('Unsupported', 'Disabled')) {
            $transitProhibitions.Add("ArpOffload=$arpOffload / NSOffload=$nsOffload cannot maintain L2/L3 neighbor responder state during Modern Standby")
        }

        $isConnected = [bool]$adapter.NetEnabled -and ($null -eq $adapter.NetConnectionStatus -or [int]$adapter.NetConnectionStatus -eq 2)
        $alwaysOnTransitCapable = ($role -eq 'P2PNetwork') -and $isConnected -and ($transitProhibitions.Count -eq 0)

        $lifecycleState = if (-not $isConnected) {
            'disconnected'
        }
        elseif ($peerCandidates.Count -gt 0 -and (-not $ProbeWinRM -or (@($peerCandidates | Where-Object { $_.WsManReachable -eq $true -or $_.SshReachable -eq $true })).Count -gt 0)) {
            'ready'
        }
        elseif ($peerCandidates.Count -gt 0) {
            'probing'
        }
        elseif ($selectiveSuspend -eq 'Enabled') {
            'asleep'
        }
        else {
            'probing'
        }

        $recommendations = [System.Collections.Generic.List[string]]::new()
        if ($role -eq 'P2PNetwork' -and $ipv4.Count -gt 0 -and (@($ipv4 | Where-Object { $_ -like '169.254.*' })).Count -gt 0) {
            if ($peerCandidates.Count -eq 0) {
                $recommendations.Add('The USB4 peer link is using APIPA but no peer was discovered. Confirm the remote Windows host exposes a live USB4 P2P adapter and that cable authorization succeeded.')
            }
            else {
                $recommendations.Add('The USB4 peer link is in APIPA mode. For predictable SMB and WinRM targeting, consider assigning a dedicated /30 instead of relying on 169.254/16.')
            }
            if ($ipv4Interface -and [int]$ipv4Interface.InterfaceMetric -ge 15) {
                $recommendations.Add('When virtual adapters (such as vEthernet (WSL)) are present with InterfaceMetric <= 15, lower the USB4 P2P InterfaceMetric to 5 so 169.254.0.0/16 APIPA traffic always routes over the USB4 link.')
            }
        }
        if ($role -eq 'P2PNetwork' -and $ipv4Interface -and $ipv4Interface.NlMtu -lt 62000) {
            $recommendations.Add('The IPv4 MTU is below the observed USB4 baseline of 62000 bytes. Review interface tuning if large-transfer throughput is below expectation.')
        }
        if ($role -eq 'P2PNetwork' -and $peerCandidates.Count -gt 0 -and (@($peerCandidates | Where-Object { $_.WsManReachable -eq $true })).Count -eq 0 -and $ProbeWinRM) {
            $recommendations.Add('A peer address was discovered on the USB4 link, but WinRM did not answer. Enable WinRM and set the connection profile to Private on the remote machine.')
        }
        if ($role -eq 'P2PNetwork' -and -not $alwaysOnTransitCapable -and $transitProhibitions.Count -gt 0) {
            $recommendations.Add("USB4 P2P adapter does not support always-on S0 transit ($($transitProhibitions -join '; ')). Use Invoke-ThunderboltPeerLifecycle for bounded resume reprobe/reapply and never claim always-on transit.")
        }
        if ($role -eq 'HostRouter') {
            $recommendations.Add('Host router devices are inbox-managed. Use OEM firmware tooling or Windows Update rather than forcing a third-party driver package.')
        }

        $propIfIndex = $adapter.PSObject.Properties['InterfaceIndex']
        $resolvedIfIndex = if ($propIfIndex -and $null -ne $propIfIndex.Value -and [int]$propIfIndex.Value -gt 0) {
            [int]$propIfIndex.Value
        }
        else {
            [int]$adapter.Index
        }

        $pnpAncestry = [System.Collections.Generic.List[string]]::new()
        $propAncestry = $adapter.PSObject.Properties['PnpAncestry']
        if ($propAncestry -and $propAncestry.Value) {
            foreach ($entry in @($propAncestry.Value)) {
                $pnpAncestry.Add([string]$entry)
            }
        }
        elseif (-not [string]::IsNullOrWhiteSpace([string]$adapter.PNPDeviceID)) {
            $curId = [string]$adapter.PNPDeviceID
            $depth = 0
            while ($curId -and $depth -lt 10) {
                $pnpAncestry.Add($curId)
                $parentVal = $null
                if ($null -ne $pnpReader) {
                    $parentVal = & $pnpReader.GetParent $curId
                }
                $curId = $parentVal
                $depth++
            }
        }

        $rootRouterId = $null
        $pciHostRouterId = $null
        $intermediateDockRouters = [System.Collections.Generic.List[string]]::new()
        foreach ($node in @($pnpAncestry | Select-Object -Skip 1)) {
            $uNode = $node.ToUpperInvariant()
            if ($uNode -like 'USB4\ROOT_DEVICE_ROUTER*') {
                if (-not $rootRouterId) { $rootRouterId = $node }
            }
            elseif ($uNode -like 'USB4\VID_*') {
                if (-not $intermediateDockRouters.Contains($node)) {
                    $intermediateDockRouters.Add($node)
                }
            }
            elseif ($uNode -like 'PCI\VEN_*USB4*') {
                if (-not $pciHostRouterId) { $pciHostRouterId = $node }
            }
        }

        if ($intermediateDockRouters.Count -eq 0 -and $rootRouterId -and $rootRouterId.ToUpperInvariant().Contains('PID_5781')) {
            if ($null -eq $cachedDockDeviceIds) {
                $cachedDockDeviceIds = if ($null -ne $pnpReader) {
                    @(& $pnpReader.GetDockDeviceIds)
                }
                else {
                    @()
                }
            }
            foreach ($dId in $cachedDockDeviceIds) {
                if ($dId -and -not $intermediateDockRouters.Contains($dId)) {
                    $intermediateDockRouters.Add($dId)
                }
            }
        }

        $topologyPathClass = if ($pnpAncestry.Count -lt 2 -or [string]::IsNullOrWhiteSpace($rootRouterId)) {
            'unknown'
        }
        elseif ($rootRouterId.ToUpperInvariant().Contains('PID_E333') -and $intermediateDockRouters.Count -eq 0) {
            'host_port_control'
        }
        elseif ($intermediateDockRouters.Count -ge 2) {
            'required_two_hub'
        }
        elseif ($intermediateDockRouters.Count -eq 1 -or $rootRouterId.ToUpperInvariant().Contains('PID_5781')) {
            'single_hub_chain'
        }
        else {
            'host_port_control'
        }

        $rawSpeedBps = if ($null -ne $adapter.Speed -and [uint64]$adapter.Speed -gt 0) {
            [uint64]$adapter.Speed
        }
        else {
            [uint64]20000000000
        }

        [PSCustomObject]@{
            InterfaceAlias                  = $adapter.NetConnectionID
            InterfaceIndex                  = $resolvedIfIndex
            Name                            = $adapter.Name
            Description                     = $adapter.Description
            Role                            = $role
            NetEnabled                      = [bool]$adapter.NetEnabled
            NetConnectionStatus             = $adapter.NetConnectionStatus
            LinkSpeedGbps                   = Convert-LinkSpeedToGbps -Speed $adapter.Speed
            WindowsReportedLinkSpeedBps     = $rawSpeedBps
            LinkSpeedIsNominalDriverDisplay = $true
            LinkSpeedIsHardwareMaximum      = $false
            MacAddress                      = $adapter.MACAddress
            PnpDeviceId                     = $adapter.PNPDeviceID
            PnpAncestry                     = @($pnpAncestry)
            RootRouterId                    = $rootRouterId
            PciHostRouterId                 = $pciHostRouterId
            IntermediateDockRouters         = @($intermediateDockRouters)
            TopologyPathClass               = $topologyPathClass
            DriverVersion                   = if ($driver) { $driver.DriverVersion } else { $null }
            DriverProvider                  = if ($driver) { $driver.DriverProviderName } else { $null }
            IPv4Addresses                   = @($ipv4)
            IPv6Addresses                   = @($ipv6)
            IPv4Metric                      = if ($ipv4Interface) { $ipv4Interface.InterfaceMetric } else { $null }
            IPv6Metric                      = if ($ipv6Interface) { $ipv6Interface.InterfaceMetric } else { $null }
            IPv4Mtu                         = if ($ipv4Interface) { $ipv4Interface.NlMtu } else { $null }
            IPv6Mtu                         = if ($ipv6Interface) { $ipv6Interface.NlMtu } else { $null }
            AutomaticMetric                 = if ($ipv4Interface) { [bool]$ipv4Interface.AutomaticMetric } else { $null }
            SelectiveSuspend                = $selectiveSuspend
            WakeOnMagicPacket               = $wakeOnMagicPacket
            WakeOnPattern                   = $wakeOnPattern
            ArpOffload                      = $arpOffload
            NSOffload                       = $nsOffload
            AlwaysOnTransitCapable          = [bool]$alwaysOnTransitCapable
            TransitClaimProhibitionReasons  = @($transitProhibitions)
            LifecycleState                  = $lifecycleState
            EvidenceObservedAtUtc           = $observedAtUtc.ToString('o')
            EvidenceTtlSeconds              = $EvidenceTtlSeconds
            EvidenceExpiresAtUtc            = $expiresAtUtc.ToString('o')
            EvidenceExpired                 = $false
            NeighborCandidates              = @($peerCandidates)
            RecommendedActions              = @($recommendations)
        }
        }
    }
    finally {
        if ($null -ne $pnpReader -and $pnpReader.ContainsKey('Dispose') -and $null -ne $pnpReader.Dispose) {
            & $pnpReader.Dispose
        }
    }

    return @($results | Sort-Object InterfaceAlias, Role)
}
