#Requires -Version 7.0
<#
.SYNOPSIS
Retire interrupted USB4 custody only after its owned addresses are proven absent.
.DESCRIPTION
An explicit file-only recovery for a disabled controller with a damaged journal.
Requires independently declared hashes, host, adapter and interrupted attempt.
It archives the exact damaged bytes, trusted pending generation and disabled task
before replacing custody with an empty object. It never changes networking or
enables a task.
Two interrupted shapes are admitted. An ExistingWinNat consumer must have stopped
while observing its rollback and own only addresses. An ExistingWinNat provider
must have stopped inside a rollback RemoveAddress of one of its own addresses;
its route, forwarding and NAT-child custody is retired only when live state shows
none of it in effect. Any other ownership requires a separate ownership review.
Run without Apply to inspect the plan; DryRun takes precedence over Apply.
The global installer and controller mutexes coordinate cooperating administrators;
they do not provide compare-and-swap against arbitrary privileged file writers.
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [string]$BackupPath, [string]$StatePath, [string]$ArchivePath, [string]$InstalledPath,
    [string]$ExpectedBackupSha256, [string]$ExpectedStateSha256,
    [string]$ExpectedHostName, [string]$ExpectedAdapterGuid, [string]$ExpectedMac,
    [string]$ExpectedAttemptId, [string]$ExpectedPolicySha256, [string]$ExpectedControllerSha256,
    [string[]]$AcceptForwardingAdapterChange = @(),
    [switch]$Apply, [switch]$DryRun,
    [Alias('h', 'help')][switch]$ShowHelp
)
if ($ShowHelp) {
    Write-Output @'
Retire interrupted USB4 custody only after its owned addresses are proven absent.
Usage: Resolve-Usb4PeerJournal.ps1 -BackupPath FILE -StatePath FILE
  -ArchivePath NEW_DIRECTORY -InstalledPath FILE -ExpectedBackupSha256 SHA256
  -ExpectedStateSha256 SHA256 -ExpectedHostName HOST -ExpectedAdapterGuid GUID
  -ExpectedMac MAC -ExpectedAttemptId ID -ExpectedPolicySha256 SHA256
  -ExpectedControllerSha256 SHA256 [-AcceptForwardingAdapterChange GUID[]]
  [-Apply] [-DryRun] [-WhatIf]
  -h | --help
Default and DryRun inspect files and Windows state without writes. Apply requires
an administrator, exact disabled-task identity and absent owned custody: a consumer
may own only addresses; a provider interrupted in a rollback RemoveAddress may also
own routes, forwarding and a NAT child, each proven not in effect. A provider
forwarding interface whose hardware address changed is refused unless its GUID is
declared with -AcceptForwardingAdapterChange after review.
It archives original bytes and task XML before emptying retired custody; it never
changes networking or enables a task. An existing archive or uncertain custody
requires explicit review. DryRun suppresses Apply. Help performs no observations.
'@
    return
}
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Invoke-Usb4PeerNetwork.ps1')
. (Join-Path $PSScriptRoot 'Install-Usb4PeerNetwork.ps1')

function Assert-Usb4RetirementObservation {
    <# .SYNOPSIS Require the disabled installed task, its hashes, a complete address inventory and the exact USB4 adapter. #>
    param([hashtable]$Snapshot, [string]$Guid, [string]$Mac, [string]$ExpectedPolicySha256, [string]$ExpectedControllerSha256)
    if (-not $Snapshot.ContainsKey('addresses') -or $null -eq $Snapshot.addresses -or
        -not $Snapshot.ContainsKey('taskDisabled') -or $Snapshot.taskDisabled -isnot [bool] -or -not $Snapshot.taskDisabled -or
        $Snapshot.policySha256 -ine $ExpectedPolicySha256 -or $Snapshot.controllerSha256 -ine $ExpectedControllerSha256) { throw 'Disabled task, installed hashes and complete address inventory are required.' }
    $adapters = @($Snapshot.adapters | Where-Object { [guid]$_.guid -eq [guid]$Guid })
    if ($adapters.Count -ne 1 -or $adapters[0].usb4 -isnot [bool] -or -not $adapters[0].usb4 -or
        (ConvertTo-Usb4Mac $adapters[0].mac) -cne $Mac) { throw 'The exact physical USB4 adapter is not positively identified.' }
}

function Assert-Usb4RetiredAddressAbsence {
    <# .SYNOPSIS Refuse retirement while any owned or possibly owned address exists on any interface. #>
    param([object[]]$Owned, [object[]]$Candidates, [hashtable]$Preimage, [int]$OriginalIndex, [hashtable]$Snapshot)
    $mustBeAbsent = @($Owned)
    foreach ($candidate in $Candidates) {
        $candidateIp = [Net.IPAddress]::Parse($candidate.address)
        $foreignBefore = @($Preimage.addresses | Where-Object { $_.index -eq $OriginalIndex -and
            [Net.IPAddress]::Parse(([string]$_.address -split '%')[0]).Equals($candidateIp) })
        if (-not $foreignBefore.Count) { $mustBeAbsent += $candidate }
    }
    foreach ($address in $mustBeAbsent) {
        if ($address -isnot [Collections.IDictionary] -or -not $address.Contains('address') -or -not $address.Contains('prefix')) { throw 'Owned address identity is incomplete.' }
        $ip = [Net.IPAddress]::Parse([string]$address.address)
        if ([int]$address.prefix -lt 0 -or [int]$address.prefix -gt $(if ($ip.AddressFamily -eq 'InterNetwork') { 32 } else { 128 })) { throw 'Owned prefix is invalid.' }
        foreach ($observed in @($Snapshot.addresses)) {
            if ([Net.IPAddress]::Parse(([string]$observed.address -split '%')[0]).Equals($ip)) { throw 'Owned address still exists; no retirement is allowed on any interface.' }
        }
    }
}

function ConvertTo-Usb4RouteKey {
    <# .SYNOPSIS Normalize a destination prefix and next hop so textual address forms compare equal. #>
    param([string]$Destination, [string]$NextHop)
    $parts = $Destination.Split('/')
    if ($parts.Count -ne 2 -or $parts[1] -notmatch '^\d{1,3}$') { throw 'Owned route destination is not a prefix.' }
    '{0}/{1}|{2}' -f [Net.IPAddress]::Parse($parts[0]).ToString(), [int]$parts[1], [Net.IPAddress]::Parse($NextHop).ToString()
}

function Get-Usb4ProviderRetirementPlan {
    <# .SYNOPSIS
    Admit an ExistingWinNat provider interrupted inside a rollback RemoveAddress only when
    live state shows none of its addresses, routes, forwarding transitions or NAT child.
    #>
    param([hashtable]$State, [hashtable]$Snapshot, [string]$Guid, [string]$Mac,
        [string]$ExpectedHostName, [string]$ExpectedAttemptId, [string]$ExpectedPolicySha256, [string]$ExpectedControllerSha256,
        [string[]]$AcceptForwardingAdapterChange)
    $pending = $State.pendingTransaction
    $knownPending = @('attemptId', 'phase', 'observedAt', 'firstFailure', 'lastOperation', 'policy', 'preimage')
    if (@($pending.Keys | Where-Object { $_ -notin $knownPending }).Count) { throw 'Unknown pending custody requires an explicit ownership review.' }
    # The controller journals each mutation before running it. RemoveAddress is the only
    # in-flight mutation whose outcome a later observation can settle: the address is
    # either still present (refused below) or gone. Any other mutation stays a review.
    $operation = $pending.lastOperation
    $knownOperation = @('name', 'phase', 'completed', 'arguments', 'error', 'startedAt', 'startedAfterMilliseconds',
        'ioMilliseconds', 'elapsedMilliseconds', 'checkpointMilliseconds')
    if ($operation -isnot [Collections.IDictionary] -or @($operation.Keys | Where-Object { $_ -notin $knownOperation }).Count -or
        $operation.name -cne 'RemoveAddress' -or $operation.phase -cne 'Rollback' -or $operation.completed -isnot [bool] -or $operation.completed -or
        ($operation.Contains('error') -and $null -ne $operation.error) -or $operation.arguments -isnot [Collections.IDictionary] -or
        @($operation.arguments.Keys | Where-Object { $_ -notin @('index', 'address', 'prefix') }).Count -or $operation.arguments.Count -ne 3) {
        throw 'A provider can retire only an unfinished rollback RemoveAddress; any other in-flight mutation requires review.'
    }
    if ($State.backend -cne 'ExistingWinNat' -or $pending.policy -isnot [hashtable] -or $pending.preimage -isnot [hashtable] -or
        $pending.policy.mode -cne 'Provider' -or $pending.policy.sharing -isnot [Collections.IDictionary] -or
        $pending.policy.sharing.backend -cne 'ExistingWinNat') { throw 'This bounded recovery supports only the reviewed ExistingWinNat provider shape.' }
    $policy = $pending.policy; $sharing = $policy.sharing
    $null = Assert-Usb4NetworkPolicy -Policy $policy -CurrentHost $ExpectedHostName
    if ((ConvertTo-Usb4Mac $policy.adapterMac) -cne $Mac) { throw 'Interrupted policy does not match custody identity.' }
    foreach ($name in @('dns', 'ics')) {
        if (-not $State.ContainsKey($name) -or $null -ne $State[$name]) { throw "Non-address or unknown custody requires review: $name" }
    }
    foreach ($name in @('ownedAddresses', 'ownedRoutes', 'ownedForwarding', 'natReservation')) {
        if (-not $State.ContainsKey($name) -or ($name -ne 'natReservation' -and $null -eq $State[$name])) { throw "Custody inventory is incomplete: $name" }
    }
    $preimage = $pending.preimage
    foreach ($name in @('adapters', 'addresses', 'nat')) {
        if (-not $preimage.ContainsKey($name) -or $null -eq $preimage[$name]) { throw 'Complete transaction preimage is required.' }
    }
    $originalAdapters = @($preimage.adapters | Where-Object { [guid]$_.guid -eq [guid]$Guid -and (ConvertTo-Usb4Mac $_.mac) -ceq $Mac })
    if ($originalAdapters.Count -ne 1) { throw 'Transaction preimage adapter identity is ambiguous.' }
    $target = @($State.ownedAddresses | Where-Object { $_ -is [Collections.IDictionary] -and
            [string]$_.address -ceq [string]$operation.arguments.address -and [int]$_.prefix -eq [int]$operation.arguments.prefix })
    if ($target.Count -ne 1 -or [int]$operation.arguments.index -ne [int]$originalAdapters[0].index) {
        throw 'The interrupted RemoveAddress does not name exactly one owned address on the enrolled adapter.'
    }

    Assert-Usb4RetirementObservation -Snapshot $Snapshot -Guid $Guid -Mac $Mac -ExpectedPolicySha256 $ExpectedPolicySha256 -ExpectedControllerSha256 $ExpectedControllerSha256
    foreach ($name in @('routes', 'nat')) {
        if (-not $Snapshot.ContainsKey($name) -or $null -eq $Snapshot[$name]) { throw 'Complete route and NAT inventory is required for provider retirement.' }
    }
    $candidates = @(@{ address = $policy.localIPv4; prefix = 30 }, @{ address = $sharing.providerAddress; prefix = $sharing.prefixLength })
    if ($policy.ContainsKey('localUla')) { $candidates += @{ address = $policy.localUla; prefix = 128 } }
    Assert-Usb4RetiredAddressAbsence -Owned @($State.ownedAddresses) -Candidates $candidates -Preimage $preimage -OriginalIndex $originalAdapters[0].index -Snapshot $Snapshot

    # Routes: an owned destination and next hop must be absent from every interface,
    # because a replugged adapter moves to a new index.
    $liveRoutes = @($Snapshot.routes | Where-Object { $null -ne $_ } | ForEach-Object { ConvertTo-Usb4RouteKey ([string]$_.destination) ([string]$_.nextHop) })
    foreach ($route in @($State.ownedRoutes)) {
        if ($route -isnot [Collections.IDictionary] -or -not $route.Contains('destination') -or -not $route.Contains('nextHop')) { throw 'Owned route identity is incomplete.' }
        if ((ConvertTo-Usb4RouteKey ([string]$route.destination) ([string]$route.nextHop)) -in $liveRoutes) { throw 'Owned route still exists; no retirement is allowed on any interface.' }
    }

    # Forwarding: the owned transition is retired only when the same interface reads its
    # pre-transition value. A changed hardware address on that interface is a different
    # device, so it needs an explicit, reviewed declaration of the GUID.
    $accepted = @($AcceptForwardingAdapterChange | Where-Object { $_ } | ForEach-Object { [guid]::Parse($_).ToString('D') })
    $ownedGuids = @(); $changes = @()
    foreach ($owned in @($State.ownedForwarding)) {
        if ($owned -isnot [Collections.IDictionary] -or -not ($owned.Contains('guid') -and $owned.Contains('mac') -and $owned.Contains('before') -and $owned.Contains('applied')) -or
            $owned.before -notin @('Enabled', 'Disabled') -or $owned.applied -notin @('Enabled', 'Disabled')) { throw 'Owned forwarding identity is incomplete.' }
        $ownedGuid = ([guid]$owned.guid).ToString('D'); $ownedGuids += $ownedGuid
        $live = @($Snapshot.adapters | Where-Object { [guid]$_.guid -eq [guid]$ownedGuid })
        if ($live.Count -ne 1 -or -not $live[0].ContainsKey('forwarding') -or [string]$live[0].forwarding -notin @('Enabled', 'Disabled')) {
            throw 'An owned forwarding interface is absent or unreadable; custody retained.'
        }
        if ([string]$live[0].forwarding -cne [string]$owned.before) { throw 'Owned forwarding is still in effect; the controller rollback must restore it.' }
        $recordedMac = ConvertTo-Usb4Mac $owned.mac; $observedMac = ConvertTo-Usb4Mac $live[0].mac
        if ($recordedMac -cne $observedMac) {
            if ($ownedGuid -notin $accepted) { throw 'An owned forwarding interface changed hardware address; declare its GUID only after review.' }
            $changes += @{ guid = $ownedGuid; recordedMac = $recordedMac; observedMac = $observedMac }
        }
        elseif ($ownedGuid -in $accepted) { throw 'A declared forwarding adapter change was not observed.' }
    }
    if (@($accepted | Where-Object { $_ -notin $ownedGuids }).Count) { throw 'A declared forwarding adapter change names no owned forwarding custody.' }

    # NAT: ExistingWinNat reserves a child of a NAT that existed before the transaction.
    # The NAT must be unchanged and no address inside the child may remain on this host.
    $approved = @($preimage.nat | Where-Object { [string]$_.name -ieq [string]$sharing.natName })
    $liveNat = @($Snapshot.nat | Where-Object { [string]$_.name -ieq [string]$sharing.natName })
    if ($approved.Count -ne 1 -or [string]$approved[0].prefix -cne [string]$sharing.natPrefix -or
        $liveNat.Count -ne 1 -or [string]$liveNat[0].prefix -cne [string]$approved[0].prefix) { throw 'The approved NAT did not exist unchanged before and after the transaction; NAT custody requires review.' }
    $reservation = $State.natReservation
    if ($null -ne $reservation -and ($reservation -isnot [Collections.IDictionary] -or [string]$reservation.natName -ine [string]$sharing.natName -or
            [string]$reservation.providerAddress -cne [string]$sharing.providerAddress -or [string]$reservation.consumerAddress -cne [string]$sharing.consumerAddress -or
            [guid]$reservation.adapterGuid -ne [guid]$Guid)) { throw 'The NAT reservation does not match the interrupted policy.' }
    $child = Get-Usb4IPv4Network $sharing.providerAddress $sharing.prefixLength
    foreach ($observed in @($Snapshot.addresses)) {
        $text = ([string]$observed.address -split '%')[0]
        if (-not $text.Contains('.')) { continue }
        $number = ConvertTo-Usb4IPv4Number $text
        if ($number -ge $child.first -and $number -le $child.last) { throw 'An address inside the reserved NAT child remains on this host.' }
    }
    @{ status = 'Admissible'; mode = 'Provider'; hostName = $ExpectedHostName; interfaceGuid = $Guid; adapterMac = $Mac;
        interruptedOperation = 'RemoveAddress'; ownedAddressCount = @($State.ownedAddresses).Count; ownedRouteCount = @($State.ownedRoutes).Count;
        ownedForwardingCount = @($State.ownedForwarding).Count; natReservationRetired = ($null -ne $reservation);
        forwardingAdapterChanges = $changes; changesNetworking = $false;
        originalAttemptId = $ExpectedAttemptId; originalFailure = [string]$pending.firstFailure.message }
}

function Get-Usb4JournalRetirementPlan {
    <# .SYNOPSIS Require exact disabled identity and absence of all declared custody. #>
    param([hashtable]$State, [hashtable]$Snapshot,
        [string]$ExpectedHostName, [string]$ExpectedAdapterGuid, [string]$ExpectedMac,
        [string]$ExpectedAttemptId, [string]$ExpectedPolicySha256, [string]$ExpectedControllerSha256,
        [string[]]$AcceptForwardingAdapterChange = @())
    $guid = [guid]::Parse($ExpectedAdapterGuid).ToString('D')
    $mac = ConvertTo-Usb4Mac $ExpectedMac
    $known = @('schemaVersion', 'hostName', 'interfaceGuid', 'adapterMac', 'mode', 'backend', 'ownedAddresses', 'ownedRoutes', 'ownedForwarding', 'dns', 'ics', 'natReservation', 'pendingTransaction')
    if (@($State.Keys | Where-Object { $_ -notin $known }).Count) { throw 'Unknown custody fields require an explicit ownership review.' }
    if (-not $ExpectedHostName -or -not $ExpectedAttemptId -or
        $ExpectedPolicySha256 -notmatch '^[A-Fa-f0-9]{64}$' -or $ExpectedControllerSha256 -notmatch '^[A-Fa-f0-9]{64}$') { throw 'Explicit retirement declarations are incomplete.' }
    if ($State.schemaVersion -ne 1 -or $State.hostName -ine $ExpectedHostName -or $Snapshot.hostName -ine $ExpectedHostName -or
        [guid]$State.interfaceGuid -ne [guid]$guid -or (ConvertTo-Usb4Mac $State.adapterMac) -cne $mac) { throw 'Trusted custody does not match the declared host and adapter.' }
    if ($State.pendingTransaction -isnot [Collections.IDictionary] -or $State.pendingTransaction.attemptId -cne $ExpectedAttemptId -or
        $State.pendingTransaction.phase -cne 'Rollback') { throw 'The exact interrupted rollback must be declared.' }
    if ($State.mode -ceq 'Provider') {
        return Get-Usb4ProviderRetirementPlan -State $State -Snapshot $Snapshot -Guid $guid -Mac $mac -ExpectedHostName $ExpectedHostName `
            -ExpectedAttemptId $ExpectedAttemptId -ExpectedPolicySha256 $ExpectedPolicySha256 -ExpectedControllerSha256 $ExpectedControllerSha256 `
            -AcceptForwardingAdapterChange $AcceptForwardingAdapterChange
    }
    if (@($AcceptForwardingAdapterChange | Where-Object { $_ }).Count) { throw 'A forwarding adapter change can be declared only for provider retirement.' }
    $pending = $State.pendingTransaction
    $knownPending = @('attemptId', 'phase', 'observedAt', 'firstFailure', 'lastOperation', 'policy', 'preimage')
    if (@($pending.Keys | Where-Object { $_ -notin $knownPending }).Count -or
        $pending.lastOperation -isnot [Collections.IDictionary] -or $pending.lastOperation.name -cne 'Snapshot' -or
        $pending.lastOperation.phase -cne 'Rollback' -or $pending.lastOperation.completed -isnot [bool] -or
        $pending.lastOperation.arguments -isnot [Collections.IDictionary] -or $pending.lastOperation.arguments.Count -ne 0) { throw 'Only a checkpointed rollback observation can retire address-only custody; an in-flight mutation requires review.' }
    if ($State.mode -cne 'Consumer' -or $State.backend -cne 'ExistingWinNat' -or
        $pending.policy -isnot [hashtable] -or $pending.preimage -isnot [hashtable]) { throw 'This bounded recovery supports only the reviewed ExistingWinNat consumer shape.' }
    $null = Assert-Usb4NetworkPolicy -Policy $pending.policy -CurrentHost $ExpectedHostName
    if ($pending.policy.mode -cne $State.mode -or $pending.policy.sharing.backend -cne $State.backend -or
        (ConvertTo-Usb4Mac $pending.policy.adapterMac) -cne $mac) { throw 'Interrupted policy does not match custody identity.' }
    $preimage = $pending.preimage
    if (-not $preimage.ContainsKey('adapters') -or -not $preimage.ContainsKey('addresses') -or $null -eq $preimage.addresses) { throw 'Complete transaction preimage is required.' }
    $originalAdapters = @($preimage.adapters | Where-Object { [guid]$_.guid -eq [guid]$guid -and (ConvertTo-Usb4Mac $_.mac) -ceq $mac })
    if ($originalAdapters.Count -ne 1) { throw 'Transaction preimage adapter identity is ambiguous.' }
    foreach ($name in @('ownedRoutes', 'ownedForwarding')) {
        if (-not $State.ContainsKey($name) -or $null -eq $State[$name] -or @($State[$name]).Count -ne 0) { throw "Non-address or unknown custody requires review: $name" }
    }
    foreach ($name in @('dns', 'ics', 'natReservation')) {
        if (-not $State.ContainsKey($name) -or $null -ne $State[$name]) { throw "Non-address or unknown custody requires review: $name" }
    }
    if (-not $State.ContainsKey('ownedAddresses') -or $null -eq $State.ownedAddresses) { throw 'Disabled task, installed hashes and complete address inventory are required.' }
    Assert-Usb4RetirementObservation -Snapshot $Snapshot -Guid $guid -Mac $mac -ExpectedPolicySha256 $ExpectedPolicySha256 -ExpectedControllerSha256 $ExpectedControllerSha256
    $candidates = @(@{ address = $pending.policy.localIPv4; prefix = 30 }, @{ address = $pending.policy.sharing.consumerAddress; prefix = 30 })
    if ($pending.policy.ContainsKey('localUla')) { $candidates += @{ address = $pending.policy.localUla; prefix = 128 } }
    Assert-Usb4RetiredAddressAbsence -Owned @($State.ownedAddresses) -Candidates $candidates -Preimage $preimage -OriginalIndex $originalAdapters[0].index -Snapshot $Snapshot
    @{ status = 'Admissible'; hostName = $ExpectedHostName; interfaceGuid = $guid; adapterMac = $mac;
        ownedAddressCount = @($State.ownedAddresses).Count; changesNetworking = $false;
        originalAttemptId = $ExpectedAttemptId; originalFailure = [string]$State.pendingTransaction.firstFailure.message }
}

function Get-Usb4JournalRetirementSnapshot {
    <# .SYNOPSIS Read disabled installed task and active addresses without network mutation. #>
    param([string]$InstalledPath, [string]$StatePath)
    $installed = ConvertFrom-Usb4StateBytes (Read-Usb4NetworkBytes $InstalledPath)
    if ($installed.owner -cne $script:Usb4InstallOwner -or $installed.hostName -ine [Environment]::MachineName -or
        [IO.Path]::GetFullPath($installed.statePath) -ine [IO.Path]::GetFullPath($StatePath) -or
        $installed.taskName -cne 'Usb4PeerNetwork' -or $installed.taskPath -cne '\PC-AI\') { throw 'Installed task ownership or state binding differs.' }
    $task = Get-Usb4ScheduledTaskSnapshot -Name $installed.taskName -Path $installed.taskPath
    Assert-Usb4InstalledTask -Snapshot $task -Executable $installed.executable -Controller $installed.controllerPath -Policy $installed.policyPath -State $StatePath -Report $installed.reportPath -Enabled $false
    if ($task.Running) { throw 'The disabled controller is still executing.' }
    $forwarding = @{}
    foreach ($interface in @(Get-NetIPInterface -AddressFamily IPv4 -PolicyStore ActiveStore -ErrorAction Stop)) { $forwarding[[int]$interface.InterfaceIndex] = [string]$interface.Forwarding }
    $adapters = @(Get-NetAdapter -IncludeHidden -ErrorAction Stop | ForEach-Object {
        @{ guid = ([guid]$_.InterfaceGuid).ToString('D'); mac = [string]$_.MacAddress; index = [int]$_.ifIndex;
            usb4 = ([string]$_.InterfaceDescription -match '^USB4\(TM\) P2P Network Adapter(?: #\d+)?$');
            forwarding = $(if ($forwarding.ContainsKey([int]$_.ifIndex)) { $forwarding[[int]$_.ifIndex] } else { $null }) }
    })
    $addresses = @(Get-NetIPAddress -PolicyStore ActiveStore -ErrorAction Stop | ForEach-Object { @{ address = [string]$_.IPAddress; index = [int]$_.InterfaceIndex; prefix = [int]$_.PrefixLength } })
    $routes = @(Get-NetRoute -PolicyStore ActiveStore -ErrorAction Stop | ForEach-Object {
        @{ destination = [string]$_.DestinationPrefix; nextHop = [string]$_.NextHop; index = [int]$_.InterfaceIndex; metric = [int]$_.RouteMetric } })
    # A missing NAT inventory stays $null so provider retirement refuses rather than
    # reading "no NAT" as "NAT unchanged"; consumer retirement does not read it.
    $nat = try { , @(Get-NetNat -ErrorAction Stop | ForEach-Object { @{ name = [string]$_.Name; prefix = [string]$_.InternalIPInterfaceAddressPrefix; active = [bool]$_.Active } }) } catch { $null }
    @{ hostName = [Environment]::MachineName; taskDisabled = (-not $task.Enabled); taskXml = $task.Xml;
        controllerSha256 = (Get-FileHash -LiteralPath $installed.controllerPath -Algorithm SHA256).Hash;
        policySha256 = (Get-FileHash -LiteralPath $installed.policyPath -Algorithm SHA256).Hash;
        adapters = $adapters; addresses = $addresses; routes = $routes; nat = $nat }
}

function New-Usb4JournalRetirementOperations {
    <# .SYNOPSIS Provide privileged Windows observation, ACL and shared mutex boundaries. #>
    @{
        Snapshot = { param($InstalledPath, $StatePath) Get-Usb4JournalRetirementSnapshot -InstalledPath $InstalledPath -StatePath $StatePath }
        Runtime = {
            $principal = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
            @{ hostName = [Environment]::MachineName; administrator = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator); platform = $(if ($IsWindows) { 'Windows' } else { 'Unsupported' }) }
        }
        Acquire = {
            $leases = [Collections.Generic.List[object]]::new()
            try {
                foreach ($name in @('Global\PcaiUsb4PeerNetworkInstall', 'Global\PcaiUsb4PeerNetwork')) {
                    $mutex = [Threading.Mutex]::new($false, $name)
                    $held = $false
                    try { $held = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $held = $true }
                    if (-not $held) { $mutex.Dispose(); throw 'A USB4 installer or controller still holds its mutex.' }
                    $leases.Add($mutex)
                }
                return ,$leases
            }
            catch { foreach ($mutex in $leases) { $mutex.ReleaseMutex(); $mutex.Dispose() }; throw }
        }
        Release = { param($Lease) foreach ($mutex in $Lease) { $mutex.ReleaseMutex(); $mutex.Dispose() } }
        Protect = { param($Path) Set-Usb4RuntimeProtection -Path $Path }
    }
}

function Write-Usb4RecoveryArchive {
    <# .SYNOPSIS Preserve exact binary evidence using create-only flushed storage. #>
    param([string]$Path, [byte[]]$Bytes, [hashtable]$Operations)
    $full = Assert-Usb4PublicationPath $Path
    $stream = [IO.FileStream]::new($full, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None, 8192, [IO.FileOptions]::WriteThrough)
    try { $stream.Write($Bytes, 0, $Bytes.Length); $stream.Flush($true) } finally { $stream.Dispose() }
    & $Operations.Protect $full | Out-Null
    if ((Get-Usb4BytesHash (Read-Usb4NetworkBytes $full)) -cne (Get-Usb4BytesHash $Bytes)) { throw 'Recovery archive readback differs; retaining artifacts for review.' }
}

function Invoke-Usb4JournalRetirement {
    <# .SYNOPSIS Archive exact custody before explicitly retiring already-absent addresses. #>
    [CmdletBinding(SupportsShouldProcess)]
    param([string]$BackupPath, [string]$StatePath, [string]$ArchivePath, [string]$InstalledPath,
        [string]$ExpectedBackupSha256, [string]$ExpectedStateSha256,
        [string]$ExpectedHostName, [string]$ExpectedAdapterGuid, [string]$ExpectedMac,
        [string]$ExpectedAttemptId, [string]$ExpectedPolicySha256, [string]$ExpectedControllerSha256,
        [string[]]$AcceptForwardingAdapterChange = @(),
        [switch]$Apply, [switch]$DryRun, [hashtable]$Operations = (New-Usb4JournalRetirementOperations))
    $declarations = @{ ExpectedHostName = $ExpectedHostName; ExpectedAdapterGuid = $ExpectedAdapterGuid; ExpectedMac = $ExpectedMac;
        ExpectedAttemptId = $ExpectedAttemptId; ExpectedPolicySha256 = $ExpectedPolicySha256; ExpectedControllerSha256 = $ExpectedControllerSha256;
        AcceptForwardingAdapterChange = $AcceptForwardingAdapterChange }
    foreach ($hash in @($ExpectedBackupSha256, $ExpectedStateSha256)) { if ($hash -notmatch '^[A-Fa-f0-9]{64}$') { throw 'Exact source and damaged-state SHA256 declarations are required.' } }
    $stateFile = Assert-Usb4PublicationPath $StatePath; $archive = Assert-Usb4PublicationPath $ArchivePath
    $backup = Read-Usb4NetworkBytes $BackupPath; $damaged = Read-Usb4NetworkBytes $stateFile
    if ((Get-Usb4BytesHash $backup) -ine $ExpectedBackupSha256 -or (Get-Usb4BytesHash $damaged) -ine $ExpectedStateSha256) { throw 'Backup or current-state identity differs.' }
    $state = ConvertFrom-Usb4StateBytes $backup
    $runtime = & $Operations.Runtime
    if ($runtime.hostName -ine $ExpectedHostName -or -not $runtime.administrator -or $runtime.platform -notin @('Windows', 'Fixture')) { throw 'Local administrator and exact host are required.' }
    $snapshot = & $Operations.Snapshot $InstalledPath $stateFile
    $plan = Get-Usb4JournalRetirementPlan -State $state -Snapshot $snapshot @declarations
    if (-not $Apply -or $DryRun -or -not $PSCmdlet.ShouldProcess($stateFile, 'Archive interrupted custody and retire custody proven not in effect')) { $plan.status = 'Plan'; return $plan }
    $lease = & $Operations.Acquire
    try {
        $snapshot = & $Operations.Snapshot $InstalledPath $stateFile
        $plan = Get-Usb4JournalRetirementPlan -State $state -Snapshot $snapshot @declarations
        if ((Get-Usb4BytesHash (Read-Usb4NetworkBytes $stateFile)) -ine $ExpectedStateSha256 -or
            (Get-Usb4BytesHash (Read-Usb4NetworkBytes $BackupPath)) -ine $ExpectedBackupSha256) { throw 'Custody changed while acquiring recovery authority.' }
        if ([IO.Directory]::Exists($archive) -or [IO.File]::Exists($archive)) { throw 'Recovery archive already exists; retain it for explicit interrupted-recovery review.' }
        [void][IO.Directory]::CreateDirectory($archive)
        & $Operations.Protect $archive | Out-Null
        Write-Usb4RecoveryArchive -Path (Join-Path $archive 'original-state.bin') -Bytes $damaged -Operations $Operations
        Write-Usb4RecoveryArchive -Path (Join-Path $archive 'trusted-pending-state.json') -Bytes $backup -Operations $Operations
        Write-Usb4RecoveryArchive -Path (Join-Path $archive 'disabled-task.xml') -Bytes ([Text.UTF8Encoding]::new($false).GetBytes($snapshot.taskXml)) -Operations $Operations
        $receipt = Copy-Usb4NetworkValue $plan
        $receipt.status = 'Prepared'; $receipt.observedAtUtc = [DateTimeOffset]::UtcNow.ToString('o')
        $receipt.damagedStateSha256 = $ExpectedStateSha256; $receipt.trustedBackupSha256 = $ExpectedBackupSha256
        $receipt.runtime = $runtime.platform; $receipt.taskRemainsDisabled = $true
        $receipt.foreignNetworkState = 'Preserved; no global rollback attempted'
        Write-Usb4NetworkJson -Path (Join-Path $archive 'retirement.json') -Value $receipt
        $fresh = & $Operations.Snapshot $InstalledPath $stateFile
        $null = Get-Usb4JournalRetirementPlan -State $state -Snapshot $fresh @declarations
        Write-Usb4NetworkBytes -Path $stateFile -Bytes ([Text.UTF8Encoding]::new($false).GetBytes('{}')) -ExpectedPreviousHash $ExpectedStateSha256.ToUpperInvariant()
        $receipt.status = 'RetiredAbsentCustody'; $receipt.retiredStateSha256 = Get-Usb4BytesHash (Read-Usb4NetworkBytes $stateFile)
        Write-Usb4NetworkJson -Path (Join-Path $archive 'retirement.json') -Value $receipt
        return $receipt
    }
    finally { & $Operations.Release $lease | Out-Null }
}

if ($MyInvocation.InvocationName -eq '.') { return }
$arguments = @{}
foreach ($name in @('BackupPath', 'StatePath', 'ArchivePath', 'InstalledPath', 'ExpectedBackupSha256', 'ExpectedStateSha256',
    'ExpectedHostName', 'ExpectedAdapterGuid', 'ExpectedMac', 'ExpectedAttemptId', 'ExpectedPolicySha256', 'ExpectedControllerSha256',
    'AcceptForwardingAdapterChange', 'Apply', 'DryRun', 'WhatIf', 'Confirm')) {
    if ($PSBoundParameters.ContainsKey($name)) { $arguments[$name] = $PSBoundParameters[$name] }
}
Invoke-Usb4JournalRetirement @arguments | ConvertTo-Json -Depth 20
