<#
.SYNOPSIS
Run one bound endpoint of the Windows USB4 TCP hardware test.
.DESCRIPTION
Use the hardware test coordinator to supply the endpoint request and trusted
bounded process runner. The ready role only polls for the selected listener.
Every deadline comes from the request's budget_seconds, counted from this
script's start, so a cold start (first CIM queries, Add-Type) cannot push
iperf3 past the coordinator's outer deadline. See usb4_tcp_hil.py::role_budget.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][hashtable]$Request,
    [Parameter(Mandatory)][string]$ProcessRunnerSource
)

$ErrorActionPreference = 'Stop'
$endpointClock = [Diagnostics.Stopwatch]::StartNew()
$firewallGroup = 'PC-AI USB4 TCP HIL'
# Kept back from the budget for firewall rule removal and result output.
# Must stay below CLEANUP_SECONDS in usb4_tcp_hil.py (checked by its tests).
$cleanupReserveSeconds = 15
# iperf3 client runtime beyond the timed test; equals CLIENT_GRACE_SECONDS in usb4_tcp_hil.py.
$clientGraceSeconds = 25

function Get-LinkLocalAddress([string]$Address) {
    $parsed = $null
    if (-not [Net.IPAddress]::TryParse($Address, [ref]$parsed) -or -not $parsed.IsIPv6LinkLocal) {
        throw "Expected an IPv6 link-local address, got '$Address'."
    }
    $parsed
}

function ConvertTo-MacKey([string]$Address) {
    $Address.Replace('-', '').Replace(':', '').ToUpperInvariant()
}

function Assert-DirectRoute {
    $rows = @(Find-NetRoute -LocalIPAddress $source -RemoteIPAddress $target -InterfaceIndex $index)
    $routes = @($rows | Where-Object { $_.DestinationPrefix })
    $addresses = @($rows | Where-Object { $_.IPAddress })
    if ($routes.Count -ne 1 -or $addresses.Count -ne 1 -or
        @($rows | Where-Object InterfaceIndex -NE $index).Count -or
        $routes[0].NextHop -ne '::' -or $routes[0].DestinationPrefix -notin @('fe80::/64', "$peerAddress/128") -or
        ($addresses[0].IPAddress -split '%', 2)[0] -ne "$localAddress") {
        throw 'Source routing must select the USB4 interface and an on-link peer.'
    }
}

function Get-Usb4Counters {
    $current = @(Get-NetAdapter -IncludeHidden | Where-Object InterfaceIndex -EQ $index)
    if ($current.Count -ne 1 -or $current[0].Status -ne 'Up' -or
        [guid]$current[0].InterfaceGuid -ne $adapterGuid -or
        (ConvertTo-MacKey $current[0].MacAddress) -ne $localMac) {
        throw 'The USB4 adapter identity or link state changed during the measurement.'
    }
    $statistics = @(Get-NetAdapterStatistics -Name $current[0].Name)
    if ($statistics.Count -ne 1 -or $statistics[0].Name -ne $current[0].Name -or
        $null -eq $statistics[0].ReceivedBytes -or $null -eq $statistics[0].SentBytes) {
        throw 'Expected byte counters for the selected USB4 adapter.'
    }
    $statistics[0]
}

function Get-Usb4PeerNeighbors {
    Get-NetNeighbor -InterfaceIndex $index -AddressFamily IPv6 | Where-Object {
        ($_.IPAddress -split '%', 2)[0] -eq "$peerAddress"
    }
}

function Get-TemporaryFirewallRule([string]$Name) {
    try {
        Get-NetFirewallRule -PolicyStore PersistentStore -Name $Name
    } catch {
        if ($_.FullyQualifiedErrorId -ne 'CmdletizationQuery_NotFound_InstanceID,Get-NetFirewallRule') { throw }
    }
}

function Assert-NoAbandonedFirewallRules {
    $owned = @(
        try {
            Get-NetFirewallRule -PolicyStore PersistentStore -Group $firewallGroup
        } catch {
            if ($_.FullyQualifiedErrorId -ne 'CmdletizationQuery_NotFound_RuleGroup,Get-NetFirewallRule') { throw }
        }
        # Early versions created these exact generated names without a firewall group.
        Get-NetFirewallRule -PolicyStore PersistentStore -Name "$firewallGroup *" |
            Where-Object Name -Match ('^' + [regex]::Escape($firewallGroup) + ' [0-9a-f]{32}$')
    )
    if ($owned.Count) {
        $names = ($owned | Select-Object -ExpandProperty Name -Unique) -join ', '
        throw "Abandoned USB4 HIL firewall rule(s) in PersistentStore require operator cleanup: $names"
    }
}

if (-not $IsWindows -or $Request.role -notin @('listen', 'client', 'ready')) { throw 'Expected a Windows USB4 endpoint role.' }
if ($Request.local.host -ne [Environment]::MachineName -or -not $Request.peer.host -or
    $Request.peer.host -eq $Request.local.host) { throw 'Endpoint host identity does not match this machine and a distinct peer.' }
$port = [int]$Request.tcp_port
$seconds = [int]$Request.seconds
$streams = [int]$Request.streams
$direction = if ($Request.ContainsKey('direction')) { $Request.direction } else { 'bidir' }
if ($direction -isnot [string] -or $direction -cnotin @('bidir', 'forward', 'reverse')) {
    throw 'Expected a TCP direction of bidir, forward or reverse.'
}
if ($Request.ContainsKey('write_bytes') -and
    (($Request.write_bytes -isnot [int] -and $Request.write_bytes -isnot [long]) -or
        $Request.write_bytes -lt 512 -or $Request.write_bytes -gt 131072)) {
    throw 'Expected a TCP write size of 512–131072 bytes.'
}
if ($port -lt 1024 -or $port -gt 65535 -or $seconds -lt 2 -or $seconds -gt 15 -or
    $streams -lt 1 -or $streams -gt 8 -or $Request.allow_temporary_firewall -isnot [bool]) {
    throw 'Expected a non-privileged TCP port, 2–15 seconds, 1–8 streams, and an explicit firewall choice.'
}
if ($Request.budget_seconds -isnot [int] -and $Request.budget_seconds -isnot [long]) {
    throw 'Expected an integer endpoint budget_seconds from the coordinator.'
}
$budget = [int]$Request.budget_seconds
if ($budget -lt 1 -or $budget -gt 900) { throw 'Expected an endpoint budget of 1–900 seconds.' }
$adapterGuid = [guid]$Request.local.adapter_guid
$localMac = ConvertTo-MacKey $Request.local.mac
$peerMac = ConvertTo-MacKey $Request.peer.mac
if ($localMac -notmatch '^[A-F0-9]{12}$' -or $peerMac -notmatch '^[A-F0-9]{12}$' -or
    $localMac -eq '000000000000' -or $peerMac -eq '000000000000' -or $localMac -eq $peerMac) {
    throw 'Expected distinct USB4 adapter MAC addresses.'
}
$localAddress = Get-LinkLocalAddress $Request.local.ip
$peerAddress = Get-LinkLocalAddress $Request.peer.ip
if ($Request.local.ip.Contains('%') -or $Request.peer.ip.Contains('%') -or $localAddress.Equals($peerAddress)) {
    throw 'Expected distinct unscoped USB4 addresses.'
}
$adapters = @(Get-NetAdapter -IncludeHidden | Where-Object { [guid]$_.InterfaceGuid -eq $adapterGuid })
if ($adapters.Count -ne 1 -or $adapters[0].Status -ne 'Up' -or
    $adapters[0].PnPDeviceID -notmatch '^USB4\\[^\\]+&PROT_USB4NET\\' -or
    (ConvertTo-MacKey $adapters[0].MacAddress) -ne $localMac) {
    throw 'Expected one Up USB4NET adapter matching the configured GUID and MAC.'
}
$adapter = $adapters[0]
$index = [int]$adapter.InterfaceIndex
if ($index -le 0) { throw 'The USB4 adapter has no valid interface index.' }
$source = "$localAddress%$index"
$target = "$peerAddress%$index"
$addresses = @(Get-NetIPAddress -InterfaceIndex $index -AddressFamily IPv6 | Where-Object {
    $_.AddressState -eq 'Preferred' -and ($_.IPAddress -split '%', 2)[0] -eq "$localAddress"
})
if ($addresses.Count -ne 1) { throw 'The configured local address is not preferred on the selected USB4 adapter.' }

$path = [string]$Request.local.iperf_path
if ($path -notmatch '^[A-Za-z]:[\\/]' -or [IO.Path]::GetExtension($path) -ne '.exe' -or
    $path.IndexOfAny([char[]]'*?[]') -ge 0) {
    throw 'Expected the absolute local path of an iperf3 executable.'
}
$file = Get-Item -LiteralPath $path
if ($file -isnot [IO.FileInfo] -or $file.PSDrive.DisplayRoot -or
    [IO.DriveInfo]::new($file.Directory.Root.FullName).DriveType -eq [IO.DriveType]::Network) {
    throw 'Expected an executable on a local filesystem drive.'
}
$executable = $file.FullName

if ($Request.role -eq 'ready') {
    # Poll until the budget ends, not for a fixed window: a cold listener binds
    # only after its own CIM and firewall queries, which this process pays for too.
    $ready = $false
    $scopedAddress = [Net.IPAddress]::Parse($source)
    do {
        $listeners = @([Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() |
            Where-Object { $_.Port -eq $port -and ($_.Address.Equals($scopedAddress) -or $_.Address.Equals($localAddress)) })
        if ($listeners.Count -eq 1) {
            $connections = @(Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue |
                Where-Object { $_.LocalAddress -in @($source, "$localAddress") })
            if ($connections.Count -eq 1) {
                $process = Get-Process -Id $connections[0].OwningProcess -ErrorAction SilentlyContinue
                $ready = $process.Path -eq $executable
            }
        }
        if (-not $ready) { Start-Sleep -Milliseconds 150 }
    } until ($ready -or $endpointClock.Elapsed.TotalSeconds -ge $budget)
    @{ ready = $ready } | ConvertTo-Json -Compress
    return
}

Assert-DirectRoute
. ([scriptblock]::Create($ProcessRunnerSource))
$neighbors = @(Get-Usb4PeerNeighbors)
if ($neighbors.Count -eq 0 -or ($neighbors.Count -eq 1 -and
        $neighbors[0].State -in @('Incomplete', 'Unreachable') -and
        (ConvertTo-MacKey $neighbors[0].LinkLayerAddress) -in @('', '000000000000', $peerMac))) {
    # A reconnect can empty the neighbor cache. Use the scope and source already
    # selected by Windows, then require the ordinary IP/MAC evidence again.
    $ping = [IO.Path]::Combine([Environment]::SystemDirectory, 'ping.exe')
    $null = Invoke-VigilBoundedProcess -FilePath $ping -Arguments @('-6', '-S', $source, '-n', '1', '-w', '500', $target) -TimeoutSeconds 3
    $neighbors = @(Get-Usb4PeerNeighbors)
}
if ($neighbors.Count -ne 1 -or (ConvertTo-MacKey $neighbors[0].LinkLayerAddress) -ne $peerMac -or
        $neighbors[0].State -notin @('Reachable', 'Stale', 'Delay', 'Probe', 'Permanent')) {
    throw 'The selected interface does not have the expected USB4 peer IP/MAC neighbor.'
}
$interfaces = @(Get-NetIPInterface -InterfaceIndex $index -AddressFamily IPv6)
if ($interfaces.Count -ne 1 -or $interfaces[0].NlMtu -lt 1280) { throw 'Expected one usable IPv6 link MTU.' }
$mtu = [int]$interfaces[0].NlMtu

$binaryHash = (Get-FileHash -LiteralPath $executable -Algorithm SHA256).Hash.ToLowerInvariant()
$versionProcess = Invoke-VigilBoundedProcess -FilePath $executable -Arguments @('--version') -TimeoutSeconds 4
if ($versionProcess.ExitCode -ne 0 -or $versionProcess.Stdout -notmatch '(?m)^iperf (\d+\.\d+(?:\.\d+)?)\b' -or
    [version]$Matches[1] -lt [version]'3.11') { throw 'The USB4 TCP hardware test requires iperf3 3.11 or newer.' }
$version = $Matches[1]

$arguments = @('-6', '-B', $source, '-p', "$port", '--json')
if ($Request.role -eq 'listen') {
    $arguments += @('-s', '-1')
} else {
    $arguments += @('-c', $target, '--connect-timeout', '4000')
    if ($direction -eq 'bidir') { $arguments += '--bidir' }
    if ($direction -eq 'reverse') { $arguments += '-R' }
    $arguments += @('-P', "$streams", '-t', "$seconds")
    if ($Request.ContainsKey('write_bytes')) { $arguments += @('-l', [string]$Request.write_bytes) }
}
function Get-ProcessTimeout {
    # The listener waits for the rest of its budget, which the coordinator sizes to
    # cover a client's cold start. The client needs only the test plus its grace.
    $startup = $endpointClock.Elapsed.TotalSeconds
    $remaining = $budget - [int][Math]::Ceiling($startup) - $cleanupReserveSeconds
    $needed = if ($Request.role -eq 'listen') { $seconds + 5 } else { $seconds + $clientGraceSeconds }
    if ($remaining -lt $needed) {
        throw ("Endpoint start-up took {0:N1} s of its {1} s budget, leaving {2} s for iperf3 (needs {3} s)." -f
            $startup, $budget, $remaining, $needed)
    }
    if ($Request.role -eq 'listen') { $remaining } else { $needed }
}
$ruleName = $null
$listenerMutex = $null
$listenerLocked = $false
try {
    if ($Request.role -eq 'listen') {
        $listenerMutex = [Threading.Mutex]::new($false, 'Global\PC-AI USB4 TCP HIL Firewall')
        try {
            $listenerLocked = $listenerMutex.WaitOne(0)
        } catch [Threading.AbandonedMutexException] {
            # WaitOne granted custody. Check PersistentStore before accepting this run.
            $listenerLocked = $true
        }
        if (-not $listenerLocked) { throw 'Another USB4 HIL listener owns the host firewall lock.' }
        Assert-NoAbandonedFirewallRules
        if ($Request.allow_temporary_firewall) {
            if ($adapter.Name.IndexOfAny([char[]]'*?[]') -ge 0) { throw 'An exact firewall interface alias is required.' }
            $ruleName = "$firewallGroup " + [guid]::NewGuid().ToString('N')
            New-NetFirewallRule -PolicyStore PersistentStore -Group $firewallGroup -Name $ruleName -DisplayName $ruleName `
                -Direction Inbound -Action Allow -Protocol TCP -LocalPort $port -LocalAddress "$localAddress" `
                -RemoteAddress "$peerAddress" -InterfaceAlias $adapter.Name -Program $executable -Profile Any | Out-Null
        }
    }
    $before = Get-Usb4Counters
    $processTimeout = Get-ProcessTimeout
    $startupSeconds = $endpointClock.Elapsed.TotalSeconds
    $processResult = Invoke-VigilBoundedProcess -FilePath $executable -Arguments $arguments -TimeoutSeconds $processTimeout
    if ($processResult.ExitCode -ne 0 -and -not $processResult.Stdout.Trim()) {
        throw "iperf3 $($Request.role) failed (exit $($processResult.ExitCode)): $($processResult.Stderr.Trim())"
    }
    $result = ConvertFrom-Json -InputObject $processResult.Stdout -AsHashtable
    if ($processResult.ExitCode -ne 0 -or $result -isnot [Collections.IDictionary] -or $result.error) {
        throw "iperf3 $($Request.role) failed (exit $($processResult.ExitCode)): $($result.error) $($processResult.Stderr.Trim())"
    }
    $after = Get-Usb4Counters
    Assert-DirectRoute
    if ($after.ReceivedBytes -le $before.ReceivedBytes -or $after.SentBytes -le $before.SentBytes) {
        throw 'The selected adapter did not report bidirectional counter growth.'
    }
} finally {
    try {
        if ($ruleName -and (Get-TemporaryFirewallRule $ruleName)) {
            Remove-NetFirewallRule -PolicyStore PersistentStore -Name $ruleName
            if (Get-TemporaryFirewallRule $ruleName) { throw 'The rule still exists after removal.' }
        }
    } catch {
        throw "Cleanup failed for USB4 HIL firewall rule '$ruleName' in PersistentStore: $($_.Exception.Message)"
    } finally {
        if ($listenerLocked) { $listenerMutex.ReleaseMutex() }
        if ($listenerMutex) { $listenerMutex.Dispose() }
    }
}

$identifierMode = try {
    $mode = [string](Get-NetIPv6Protocol -ErrorAction Stop).RandomizeIdentifiers
    if ($mode -in @('Enabled', 'Disabled')) { $mode } else { 'Unknown' }
} catch { 'Unknown' }

@{
    role = $Request.role
    host = [Environment]::MachineName
    index = $index
    source = $source
    peer = $target
    version = $version
    binary_sha256 = $binaryHash
    mtu = $mtu
    startup_seconds = [Math]::Round($startupSeconds, 1)
    link = @{
        tx_bps = if ($adapter.TransmitLinkSpeed -gt 0) { [uint64]$adapter.TransmitLinkSpeed }
        rx_bps = if ($adapter.ReceiveLinkSpeed -gt 0) { [uint64]$adapter.ReceiveLinkSpeed }
        driver_version = if ($adapter.DriverVersion) { [string]$adapter.DriverVersion }
        randomize_identifiers = $identifierMode
    }
    rx_delta = $after.ReceivedBytes - $before.ReceivedBytes
    tx_delta = $after.SentBytes - $before.SentBytes
    result = $result
} | ConvertTo-Json -Compress -Depth 25
