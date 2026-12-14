#Requires -Version 7.0
$ErrorActionPreference = 'Stop'
$source = Get-Content -LiteralPath (Join-Path $PSScriptRoot '../Hardware/Invoke-PcaiUsb4TcpEndpoint.ps1') -Raw
# On Linux, replace only the platform predicate to exercise the Windows provider fixtures.
if (-not $IsWindows) { $source = $source.Replace('$IsWindows', '$fixtureWindowsProvider') }
$fixtureWindowsProvider = $true
# Use a unique fixture mutex so tests cannot take the production listener lock.
$ownedMutexLiteral = "'Global\PC-AI USB4 TCP HIL Firewall'"
if (-not $source.Contains($ownedMutexLiteral)) { throw 'The endpoint listener mutex binding changed.' }
$fixtureMutexName = 'PC-AI USB4 TCP HIL Fixture ' + [guid]::NewGuid().ToString('N')
$source = $source.Replace($ownedMutexLiteral, '$fixtureMutexName')
$endpoint = [scriptblock]::Create($source)
$fixturePath = 'C:/fixture/iperf3.exe'
$fixtureGuid = [guid]'0413a23a-e1a7-4cbe-947c-860a65a936bd'
$fixtureBinary = New-TemporaryFile
$fixtureRunner = @'
function Invoke-VigilBoundedProcess {
    param($FilePath, $Arguments, $TimeoutSeconds)
    if ($FilePath -eq [IO.Path]::Combine([Environment]::SystemDirectory, 'ping.exe')) {
        if ($TimeoutSeconds -ne 3 -or ($Arguments -join ' ') -ne '-6 -S fe80::1%25 -n 1 -w 500 fe80::2%25') {
            throw 'Neighbor wake must be bounded and scoped.'
        }
        $fixtureState.Wakes++
        if ($fixtureState.RestoreOnWake) { $fixtureState.NeighborIp = 'fe80::2%25' }
        return @{ ExitCode = 1; Stdout = ''; Stderr = '' }
    }
    if ($FilePath -ne $fixtureBinary.FullName) { throw 'Unexpected executable.' }
    if ($Arguments -contains '--version') {
        return @{ ExitCode = 0; Stdout = 'iperf 3.22'; Stderr = '' }
    }
    # A listener waits for the rest of its budget less the 15 s cleanup reserve and its
    # whole-second start-up; a client waits for the test plus its 25 s grace.
    $timeoutValid = if ($Request.role -eq 'listen') {
        $TimeoutSeconds -le $Request.budget_seconds - 16 -and $TimeoutSeconds -ge $Request.budget_seconds - 20
    } else { $TimeoutSeconds -eq 28 }
    if (-not $timeoutValid -or
        ($Arguments[0..5] -join ' ') -ne '-6 -B fe80::1%25 -p 42000 --json') {
        throw 'The process was not bounded and bound to the selected USB4 source.'
    }
    $expectedArguments = if ($Request.role -eq 'listen') {
        '-s -1'
    } else {
        '-c fe80::2%25 --connect-timeout 4000 ' + $fixtureState.TransferSuffix
    }
    if (($Arguments[6..($Arguments.Count - 1)] -join ' ') -ne $expectedArguments) {
        throw 'The process did not request the expected one-shot server or explicit duplex client.'
    }
    $fixtureState.Transfers++
    if ($fixtureState.Timeout) { throw 'Fixture owned-job timeout.' }
    @{ ExitCode = 0; Stdout = '{"end":{}}'; Stderr = '' }
}
'@

function Get-Item {
    param([string]$LiteralPath)
    if ($LiteralPath -ne $fixturePath) { throw 'Unexpected executable lookup.' }
    $fixtureBinary
}
function Get-NetAdapter {
    param([switch]$IncludeHidden)
    [pscustomobject]@{
        InterfaceGuid = $fixtureGuid; InterfaceIndex = 25; Status = 'Up'
        PnPDeviceID = 'USB4\D&PROT_USB4NET\P'; MacAddress = '02-00-00-00-00-01'; Name = 'USB4 Fixture'
        TransmitLinkSpeed = [uint64]20000000000; ReceiveLinkSpeed = [uint64]10000000000; DriverVersion = '10.0.1.2'
    }
}
function Get-NetIPv6Protocol {
    param($ErrorAction)
    if ($fixtureState.IdentifierQueryFails) { throw 'Fixture provider error' }
    [pscustomobject]@{ RandomizeIdentifiers = 'Enabled' }
}
function Get-NetIPAddress {
    param($InterfaceIndex, $AddressFamily)
    if ($InterfaceIndex -ne 25 -or $AddressFamily -ne 'IPv6') { throw 'Wrong source inventory scope.' }
    [pscustomobject]@{ AddressState = 'Preferred'; IPAddress = 'fe80::1%25' }
}
function Get-NetNeighbor {
    param($InterfaceIndex, $AddressFamily)
    if ($InterfaceIndex -ne 25 -or $AddressFamily -ne 'IPv6') { throw 'Wrong neighbor inventory scope.' }
    [pscustomobject]@{ State = 'Reachable'; IPAddress = $fixtureState.NeighborIp; LinkLayerAddress = $fixtureState.NeighborMac }
}
function Find-NetRoute {
    param($LocalIPAddress, $RemoteIPAddress, $InterfaceIndex)
    if ($LocalIPAddress -ne 'fe80::1%25' -or $RemoteIPAddress -ne 'fe80::2%25' -or $InterfaceIndex -ne 25) {
        throw 'Wrong route lookup scope.'
    }
    [pscustomobject]@{ InterfaceIndex = 25; IPAddress = $LocalIPAddress }
    [pscustomobject]@{ InterfaceIndex = 25; DestinationPrefix = $fixtureState.DestinationPrefix; NextHop = $fixtureState.NextHop }
}
function Get-NetIPInterface {
    param($InterfaceIndex, $AddressFamily)
    [pscustomobject]@{ NlMtu = 62000 }
}
function Get-NetAdapterStatistics {
    param($Name)
    if ($Name -ne 'USB4 Fixture') { throw 'Wrong counter interface.' }
    $fixtureState.Counter += 100
    [pscustomobject]@{
        Name = $Name
        ReceivedBytes = if ($fixtureState.FlatRx) { [uint64]100 } else { [uint64]($fixtureState.Counter * 2) }
        SentBytes = if ($fixtureState.FlatTx) { [uint64]100 } else { [uint64]$fixtureState.Counter }
    }
}
function New-NetFirewallRule {
    param($PolicyStore, $Group, $Name, $DisplayName, $Direction, $Action, $Protocol, $LocalPort, $LocalAddress,
        $RemoteAddress, $InterfaceAlias, $Program, $Profile)
    if ($PolicyStore -ne 'PersistentStore' -or $Group -ne 'PC-AI USB4 TCP HIL' -or
        $Name -notmatch '^PC-AI USB4 TCP HIL [a-f0-9]{32}$' -or
        $Direction -ne 'Inbound' -or $Action -ne 'Allow' -or $Protocol -ne 'TCP' -or $LocalPort -ne 42000 -or
        $LocalAddress -ne 'fe80::1' -or $RemoteAddress -ne 'fe80::2' -or $InterfaceAlias -ne 'USB4 Fixture' -or
        $Program -ne $fixtureBinary.FullName) { throw 'Unscoped fixture firewall rule.' }
    $fixtureState.Rules[$Name] = $Group
    $fixtureState.Added++
    $fixtureState.LastRule = $Name
}
function Get-NetFirewallRule {
    param($PolicyStore, $Group, $Name)
    if ($PolicyStore -ne 'PersistentStore') { throw 'Wrong firewall policy store.' }
    foreach ($entry in $fixtureState.Rules.GetEnumerator()) {
        if (($Group -and $entry.Value -eq $Group) -or ($Name -and $entry.Key -like $Name)) {
            [pscustomobject]@{ Name = $entry.Key }
        }
    }
}
function Remove-NetFirewallRule {
    param($PolicyStore, $Name)
    if ($PolicyStore -ne 'PersistentStore' -or $Name -eq 'unrelated' -or -not $fixtureState.Rules.ContainsKey($Name)) {
        throw 'Removal attempted outside the exact fixture rule.'
    }
    if ($fixtureState.CleanupFails) { throw 'Fixture firewall provider denied removal.' }
    $fixtureState.Rules.Remove($Name)
    $fixtureState.Removed++
}

function Invoke-FixtureEndpoint([string]$Role, [bool]$Firewall = $false, $Budget = $null, [hashtable]$Options = @{}) {
    if ($null -eq $Budget) { $Budget = if ($Role -eq 'listen') { 120 } else { 60 } }
    $request = @{
        role = $Role; tcp_port = 42000; seconds = 3; streams = 2; allow_temporary_firewall = $Firewall
        budget_seconds = $Budget
        local = @{ host = [Environment]::MachineName; adapter_guid = $fixtureGuid; mac = '02-00-00-00-00-01'; ip = 'fe80::1'; iperf_path = $fixturePath }
        peer = @{ host = 'fixture-peer'; mac = '02-00-00-00-00-02'; ip = 'fe80::2' }
    }
    foreach ($key in $Options.Keys) { $request[$key] = $Options[$key] }
    & $endpoint -Request $request -ProcessRunnerSource $fixtureRunner | ConvertFrom-Json
}

# Protects: isolated one-way TCP workloads and bounded application write sizes.
# Detects: implicit duplex, reversed traffic, or an unvalidated iperf option.
# Needs: inert endpoint runner and synthetic adapter data.
# Breadcrumb: Invoke-PcaiUsb4TcpEndpoint.ps1::request validation and client argv.
function Test-ClientUsesExplicitDiagnosticDirectionAndWriteSize {
    $fixtureState.TransferSuffix = '-P 2 -t 3 -l 16384'
    $null = Invoke-FixtureEndpoint -Role client -Options @{ direction = 'forward'; write_bytes = 16384 }
    $fixtureState.TransferSuffix = '-R -P 2 -t 3 -l 4096'
    $null = Invoke-FixtureEndpoint -Role client -Options @{ direction = 'reverse'; write_bytes = 4096 }
    foreach ($options in @(@{ direction = 'Reverse' }, @{ direction = 'forward -u' },
            @{ write_bytes = 511 }, @{ write_bytes = '16384' }, @{ write_bytes = 131073 })) {
        try {
            $null = Invoke-FixtureEndpoint -Role client -Options $options
            throw 'Invalid diagnostic option reached the benchmark.'
        } catch {
            if ($_.Exception.Message -notlike 'Expected a TCP *') { throw }
        }
    }
    if ($fixtureState.Transfers -ne 2 -or $fixtureState.Added -ne 0) {
        throw 'Diagnostic option admission changed the transfer count or firewall.'
    }
}

# Protects: USB4 source binding and underlay proof for the benchmark client.
# Detects: wrong routes, missing duplex options, incorrect client deadline, or unattributed counters.
# Needs: PowerShell 7, synthetic provider data and a temporary file for binary hashing.
# Breadcrumb: Tests/Hardware/Invoke-PcaiUsb4TcpEndpoint.ps1::Assert-DirectRoute, client branch, Get-Usb4Counters.
function Test-ClientUsesScopedOnLinkRouteAndCounters {
    $result = Invoke-FixtureEndpoint -Role client -Firewall $true
    if ($result.index -ne 25 -or $result.source -ne 'fe80::1%25' -or $result.peer -ne 'fe80::2%25' -or
        $result.rx_delta -ne 200 -or $result.tx_delta -ne 100 -or $result.binary_sha256 -notmatch '^[0-9a-f]{64}$' -or
        $fixtureState.Added -ne 0) { throw 'Client did not provide scoped evidence or attempted a firewall change.' }
    $fixtureState.DestinationPrefix = 'fe80::2/128'
    Invoke-FixtureEndpoint -Role client | Out-Null
    foreach ($route in @(@('fe80::/64', 'fe80::3'), @('fe80::/10', '::'), @('fe80::3/128', '::'))) {
        $fixtureState.DestinationPrefix, $fixtureState.NextHop = $route
        try {
            Invoke-FixtureEndpoint -Role client | Out-Null
            throw 'The endpoint accepted an invalid direct route.'
        } catch {
            if ($_.Exception.Message -notlike '*on-link peer*' -or $fixtureState.Transfers -ne 2) { throw }
        }
    }
}

# Protects: peer identity on the enrolled USB4 interface.
# Detects: mixing a valid IP with a wrong MAC, or a valid MAC with a wrong IP.
# Needs: PowerShell 7 and synthetic neighbor rows.
# Breadcrumb: Tests/Hardware/Invoke-PcaiUsb4TcpEndpoint.ps1::peer IP/MAC neighbor admission.
function Test-ClientRejectsWrongNeighborIpOrMac {
    foreach ($neighbor in @(@('fe80::2%25', '02-00-00-00-00-03'), @('fe80::3%25', '02-00-00-00-00-02'))) {
        $fixtureState.NeighborIp, $fixtureState.NeighborMac = $neighbor
        try {
            Invoke-FixtureEndpoint -Role client | Out-Null
            throw 'The endpoint accepted an unexpected neighbor.'
        } catch {
            if ($_.Exception.Message -notlike '*expected USB4 peer IP/MAC neighbor*' -or $fixtureState.Transfers -ne 0) { throw }
        }
    }
}

# Protects: cold-cache reconnect and peer identity.
# Detects: unscoped wake, skipping a retry, or trusting the ping over identity.
# Needs: PowerShell 7, fixture neighbor inventory and an inert process runner.
# Breadcrumb: Tests/Hardware/Invoke-PcaiUsb4TcpEndpoint.ps1::Get-Usb4PeerNeighbors.
function Test-ClientRediscoversOnlyTheEnrolledNeighbor {
    $fixtureState.NeighborIp = 'fe80::3%25'
    $fixtureState.RestoreOnWake = $true
    Invoke-FixtureEndpoint -Role client | Out-Null
    if ($fixtureState.Wakes -ne 1 -or $fixtureState.Transfers -ne 1) { throw 'The cold-cache link did not recover.' }
    $fixtureState.NeighborMac = '02-00-00-00-00-03'
    try {
        Invoke-FixtureEndpoint -Role client | Out-Null
        throw 'A conflicting neighbor was accepted.'
    } catch {
        if ($_.Exception.Message -notlike '*expected USB4 peer IP/MAC neighbor*' -or
            $fixtureState.Wakes -ne 1 -or $fixtureState.Transfers -ne 1) { throw }
    }
}

# Protects: adapter link rate and host identifier-mode observations.
# Detects: swapped speed fields, missing driver metadata, and invented identifier mode.
# Needs: PowerShell 7 and fixture adapter and IPv6 protocol providers.
# Breadcrumb: Tests/Hardware/Invoke-PcaiUsb4TcpEndpoint.ps1::link receipt.
function Test-ClientReportsLinkAndIdentifierMode {
    $link = (Invoke-FixtureEndpoint -Role client).link
    if ($link.tx_bps -ne 20000000000 -or $link.rx_bps -ne 10000000000 -or
        $link.driver_version -ne '10.0.1.2' -or $link.randomize_identifiers -ne 'Enabled') {
        throw 'Incorrect USB4 link observation.'
    }
    $fixtureState.IdentifierQueryFails = $true
    if ((Invoke-FixtureEndpoint -Role client).link.randomize_identifiers -ne 'Unknown') {
        throw 'An unavailable identifier mode was not reported as Unknown.'
    }
}

# Protects: proof of transfer in both directions on the chosen USB4 adapter.
# Detects: receipt emission while either interface byte counter remains flat.
# Needs: PowerShell 7, synthetic byte counters and a stub runner.
# Breadcrumb: Tests/Hardware/Invoke-PcaiUsb4TcpEndpoint.ps1::post-transfer counter comparison.
function Test-ClientRejectsFlatReceiveOrTransmitCounter {
    foreach ($flatCounter in @('FlatRx', 'FlatTx')) {
        $fixtureState[$flatCounter] = $true
        try {
            Invoke-FixtureEndpoint -Role client | Out-Null
            throw 'The endpoint accepted a flat USB4 counter.'
        } catch {
            if ($_.Exception.Message -notlike '*bidirectional counter growth*') { throw }
        }
        $fixtureState[$flatCounter] = $false
    }
    if ($fixtureState.Transfers -ne 2) { throw 'Both transfer attempts must reach the counter proof.' }
}

# Protects: the successful one-shot listener and the lifetime of its exact temporary allow rule.
# Detects: an incorrect listener deadline, a broadened rule, or cleanup outside the owned rule.
# Needs: PowerShell 7, synthetic Windows route/firewall providers and a stub runner.
# Breadcrumb: Tests/Hardware/Invoke-PcaiUsb4TcpEndpoint.ps1::listen branch and firewall finally block.
function Test-ListenerRemovesScopedFirewallRuleAfterSuccess {
    $result = Invoke-FixtureEndpoint -Role listen -Firewall $true
    if ($result.role -ne 'listen' -or $fixtureState.Transfers -ne 1 -or $fixtureState.Added -ne 1 -or
        $fixtureState.Removed -ne 1 -or $fixtureState.Rules.Count -ne 1 -or -not $fixtureState.Rules.ContainsKey('unrelated')) {
        throw 'Successful listener did not remove only its own rule.'
    }
}

# Protects: firewall custody when the bounded job fails to finish.
# Detects: a leaked rule, hidden timeout, or deletion of unrelated rules on failure.
# Needs: PowerShell 7, synthetic firewall provider and a simulated owned-job timeout.
# Breadcrumb: Tests/Hardware/Invoke-PcaiUsb4TcpEndpoint.ps1::Invoke-VigilBoundedProcess call and firewall finally block.
function Test-ListenerPreservesTimeoutAndRemovesScopedFirewallRule {
    $fixtureState.Timeout = $true
    try {
        Invoke-FixtureEndpoint -Role listen -Firewall $true | Out-Null
        throw 'The listener hid the owned-job timeout.'
    } catch {
        if ($_.Exception.Message -ne 'Fixture owned-job timeout.' -or $fixtureState.Added -ne 1 -or
            $fixtureState.Removed -ne 1 -or $fixtureState.Rules.Count -ne 1 -or -not $fixtureState.Rules.ContainsKey('unrelated')) { throw }
    }
}

# Protects: custody of interrupted firewall sessions before any new listener starts.
# Detects: a stale grouped or legacy rule overlooked or silently removed.
# Needs: PowerShell 7, a fixture mutex and synthetic PersistentStore rules.
# Breadcrumb: Tests/Hardware/Invoke-PcaiUsb4TcpEndpoint.ps1::Assert-NoAbandonedFirewallRules.
function Test-ListenerNamesAndPreservesAbandonedFirewallRules {
    $priorRules = @{ 'fixture-old-group-member' = 'PC-AI USB4 TCP HIL'; ('PC-AI USB4 TCP HIL ' + ('1' * 32)) = '' }
    foreach ($prior in $priorRules.GetEnumerator()) {
        $fixtureState.Rules[$prior.Key] = $prior.Value
        try {
            Invoke-FixtureEndpoint -Role listen -Firewall ([bool]$prior.Value) | Out-Null
            throw 'The endpoint started with an abandoned firewall rule.'
        } catch {
            if ($_.Exception.Message -notlike "*operator cleanup: $($prior.Key)*" -or
                $fixtureState.Transfers -ne 0 -or $fixtureState.Added -ne 0 -or $fixtureState.Removed -ne 0 -or
                -not $fixtureState.Rules.ContainsKey($prior.Key)) { throw }
        }
        $fixtureState.Rules.Remove($prior.Key)
    }
}

# Protects: exclusive host custody while a USB4 listener can change firewall state.
# Detects: a second listener opening a rule or starting a transfer while the kernel mutex is held.
# Needs: PowerShell 7, a separate runspace, a unique named mutex and synthetic firewall/runner providers.
# Breadcrumb: Tests/Hardware/Invoke-PcaiUsb4TcpEndpoint.ps1::listener mutex admission and release.
function Test-ListenerRefusesCompetingMutexOwner {
    $acquired = [Threading.ManualResetEventSlim]::new()
    $release = [Threading.ManualResetEventSlim]::new()
    $holder = [PowerShell]::Create()
    try {
        $null = $holder.AddScript({
            param($MutexName, $Acquired, $Release)
            $mutex = [Threading.Mutex]::new($false, $MutexName)
            try {
                if (-not $mutex.WaitOne(0)) { throw 'The fixture mutex already has an owner.' }
                try {
                    $Acquired.Set()
                    if (-not $Release.Wait(10000)) { throw 'The competing fixture owner timed out.' }
                } finally {
                    $mutex.ReleaseMutex()
                }
            } finally {
                $mutex.Dispose()
            }
        }).AddArgument($fixtureMutexName).AddArgument($acquired).AddArgument($release)
        $pending = $holder.BeginInvoke()
        try {
            if (-not $acquired.Wait(5000)) { throw 'The competing fixture owner never acquired the mutex.' }
            try {
                Invoke-FixtureEndpoint -Role listen -Firewall $true | Out-Null
                throw 'The endpoint ignored the competing listener mutex owner.'
            } catch {
                if ($_.Exception.Message -notlike '*Another USB4 HIL listener owns*' -or
                    $fixtureState.Transfers -ne 0 -or $fixtureState.Added -ne 0 -or $fixtureState.Removed -ne 0) { throw }
            }
        } finally {
            $release.Set()
            $null = $holder.EndInvoke($pending)
        }
    } finally {
        $holder.Dispose()
        $release.Dispose()
        $acquired.Dispose()
    }
    $result = Invoke-FixtureEndpoint -Role listen -Firewall $true
    if ($result.role -ne 'listen' -or $fixtureState.Transfers -ne 1 -or $fixtureState.Added -ne 1 -or $fixtureState.Removed -ne 1) {
        throw 'The endpoint did not accept the listener after the competing owner released the mutex.'
    }
}

# Protects: a failed removal surfaces the owned rule identifier for recovery.
# Detects: cleanup errors discarded or a rule reported without its exact name.
# Needs: PowerShell 7 and a stub firewall provider refusing removal.
# Breadcrumb: Tests/Hardware/Invoke-PcaiUsb4TcpEndpoint.ps1::firewall cleanup catch.
function Test-ListenerReportsExactRuleWhenFirewallCleanupFails {
    $fixtureState.CleanupFails = $true
    try {
        Invoke-FixtureEndpoint -Role listen -Firewall $true | Out-Null
        throw 'The endpoint reported success after a firewall cleanup failure.'
    } catch {
        if (-not $fixtureState.LastRule -or $_.Exception.Message -notlike "*'$($fixtureState.LastRule)'*" -or
            -not $fixtureState.Rules.ContainsKey($fixtureState.LastRule)) { throw }
    }
}

# Protects: a cold endpoint fails with its own start-up cause instead of an outer deadline.
# Detects: a listener or client starting iperf3 with less time than the test needs, or an
# exhausted budget leaking the temporary firewall rule. Measured 2026-12-01: cold CIM and
# firewall queries took 10-18 s each, so start-up can consume most of a fixed deadline.
# Needs: PowerShell 7 and the synthetic providers above.
# Breadcrumb: Tests/Hardware/Invoke-PcaiUsb4TcpEndpoint.ps1::Get-ProcessTimeout.
function Test-EndpointRefusesExhaustedBudgetAndKeepsCustody {
    foreach ($case in @(@('listen', 20), @('client', 40))) {
        try {
            Invoke-FixtureEndpoint -Role $case[0] -Firewall ($case[0] -eq 'listen') -Budget $case[1] | Out-Null
            throw "The $($case[0]) started iperf3 without time for the test."
        } catch {
            if ($_.Exception.Message -notlike '*start-up took*budget*' -or $fixtureState.Transfers -ne 0 -or
                $fixtureState.Added -ne $fixtureState.Removed) { throw }
        }
    }
    foreach ($budget in @($null, '120', 0)) {
        $request = @{
            role = 'client'; tcp_port = 42000; seconds = 3; streams = 2; allow_temporary_firewall = $false
            local = @{ host = [Environment]::MachineName; adapter_guid = $fixtureGuid; mac = '02-00-00-00-00-01'; ip = 'fe80::1'; iperf_path = $fixturePath }
            peer = @{ host = 'fixture-peer'; mac = '02-00-00-00-00-02'; ip = 'fe80::2' }
        }
        if ($null -ne $budget) { $request.budget_seconds = $budget }
        try {
            & $endpoint -Request $request -ProcessRunnerSource $fixtureRunner | Out-Null
            throw "The endpoint accepted budget '$budget'."
        } catch {
            if ($_.Exception.Message -notlike '*budget*' -or $_.Exception.Message -like 'The endpoint accepted*') { throw }
        }
    }
}

# Protects: readiness polling that lasts as long as the coordinator allows.
# Detects: a fixed readiness window (formerly 20 s) that ends before a cold listener binds.
# Needs: PowerShell 7; no listener exists on the fixture port, so polling runs to the budget.
# Breadcrumb: Tests/Hardware/Invoke-PcaiUsb4TcpEndpoint.ps1::ready role.
function Test-ReadyPollsForItsWholeBudget {
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $result = Invoke-FixtureEndpoint -Role ready -Budget 2
    if ($result.ready -ne $false -or $clock.Elapsed.TotalSeconds -lt 2 -or $clock.Elapsed.TotalSeconds -gt 10) {
        throw "Ready polling did not follow its 2 s budget (took $($clock.Elapsed.TotalSeconds) s)."
    }
}

try {
    foreach ($selector in @('Test-ClientUsesExplicitDiagnosticDirectionAndWriteSize',
            'Test-ClientUsesScopedOnLinkRouteAndCounters', 'Test-ClientRejectsWrongNeighborIpOrMac',
            'Test-ClientRediscoversOnlyTheEnrolledNeighbor', 'Test-ClientReportsLinkAndIdentifierMode',
            'Test-ClientRejectsFlatReceiveOrTransmitCounter', 'Test-ListenerRemovesScopedFirewallRuleAfterSuccess',
            'Test-ListenerPreservesTimeoutAndRemovesScopedFirewallRule', 'Test-ListenerNamesAndPreservesAbandonedFirewallRules',
            'Test-ListenerRefusesCompetingMutexOwner', 'Test-ListenerReportsExactRuleWhenFirewallCleanupFails',
            'Test-EndpointRefusesExhaustedBudgetAndKeepsCustody', 'Test-ReadyPollsForItsWholeBudget')) {
        $fixtureState = @{
            NextHop = '::'; DestinationPrefix = 'fe80::/64'; NeighborIp = 'fe80::2%25'; NeighborMac = '02-00-00-00-00-02'
            Counter = 0; FlatRx = $false; FlatTx = $false; Timeout = $false; Transfers = 0
            TransferSuffix = '--bidir -P 2 -t 3'
            Wakes = 0; RestoreOnWake = $false; IdentifierQueryFails = $false
            Added = 0; Removed = 0; Rules = @{ unrelated = '' }; CleanupFails = $false; LastRule = ''
        }
        & $selector
        Write-Output "PASS: $selector"
    }
} finally {
    Remove-Item -LiteralPath $fixtureBinary.FullName
}
