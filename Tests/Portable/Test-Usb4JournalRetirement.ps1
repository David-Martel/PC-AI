#Requires -Version 7.0
<# .SYNOPSIS Verify explicit absent-resource retirement never becomes network repair. #>
[CmdletBinding()]
param([string]$SourcePath = (Join-Path $PSScriptRoot '../../Tools/SystemScripts/Networking/Resolve-Usb4PeerJournal.ps1'))
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $SourcePath)) { throw 'No explicit, bounded absent-custody retirement operation is available.' }
. $SourcePath
$script:checks = 0
function Assert-Retirement([bool]$Condition, [string]$Message) {
    if (-not $Condition) { throw $Message }
    $script:checks++
}
# Protects offline recovery usage before state reads or privilege providers;
# detects either mandated alias falling into admission or write paths. Needs
# pwsh only, without state/backup paths or admin rights. Breadcrumb:
# Resolve-Usb4PeerJournal.ps1 early ShowHelp entrypoint guard.
foreach ($helpForm in @('-h', '--help')) {
    $usage = & (Join-Path $PSHOME $(if ($IsWindows) { 'pwsh.exe' } else { 'pwsh' })) -NoLogo -NoProfile -File $SourcePath $helpForm -Apply 2>&1
    Assert-Retirement ($LASTEXITCODE -eq 0 -and ($usage -join "`n") -match 'Retire interrupted USB4 custody') "Offline recovery help failed: $helpForm"
}
Write-Output 'PASS: both recovery help forms return offline before Apply'
function New-RetirementFixture {
    $script:state = @{ schemaVersion = 1; hostName = 'fixture'; adapterMac = '020000000001'; interfaceGuid = '11111111-1111-1111-1111-111111111111';
        mode = 'Consumer'; backend = 'ExistingWinNat'; ownedAddresses = @(@{ address = '172.16.252.2'; prefix = 30 });
        ownedRoutes = @(); ownedForwarding = @(); dns = $null; ics = $null; natReservation = $null;
        pendingTransaction = @{ attemptId = 'original-attempt'; phase = 'Rollback'; firstFailure = @{ message = 'Original cause preserved' } }
    }
    $script:snapshot = @{ hostName = 'fixture'; taskDisabled = $true; policySha256 = ('A' * 64); controllerSha256 = ('C' * 64);
        adapters = @(@{ guid = $state.interfaceGuid; mac = $state.adapterMac; index = 23; usb4 = $true }); addresses = @(); taskXml = '<Task />'
    }
    $script:declarations = @{ ExpectedHostName = 'fixture'; ExpectedAdapterGuid = $state.interfaceGuid; ExpectedMac = $state.adapterMac;
        ExpectedAttemptId = 'original-attempt'; ExpectedPolicySha256 = ('A' * 64); ExpectedControllerSha256 = ('C' * 64) }
    $state.pendingTransaction.lastOperation = @{ name = 'Snapshot'; phase = 'Rollback'; completed = $false; arguments = @{} }
    $state.pendingTransaction.policy = @{ schemaVersion = 1; hostName = 'fixture'; mode = 'Consumer'; adapterMac = $state.adapterMac;
        peerMac = '020000000002'; peerLinkLocal = 'fe80::2'; localIPv4 = '172.31.240.82'; peerIPv4 = '172.31.240.81'; prefixLength = 30;
        sharing = @{ backend = 'ExistingWinNat'; natName = 'WSL'; natPrefix = '172.16.0.0/16'; providerAddress = '172.16.252.1'; consumerAddress = '172.16.252.2'; prefixLength = 30;
            dnsServers = @('1.1.1.1'); preferSharedInternet = $false; probeAddress = '1.1.1.1'; probePort = 443; routeMetric = 10; allowWirelessFallback = $false } }
    $state.pendingTransaction.preimage = @{ adapters = @(@{ guid = $state.interfaceGuid; mac = $state.adapterMac; index = 20 }); addresses = @() }
}
New-RetirementFixture
# Protects explicit ownership closure; detects refusal despite exact identity and
# no owned resource remaining. Needs inert observed data only. Breadcrumb:
# Resolve-Usb4PeerJournal.ps1::Get-Usb4JournalRetirementPlan.
$plan = Get-Usb4JournalRetirementPlan -State $state -Snapshot $snapshot @declarations
Assert-Retirement ($plan.status -eq 'Admissible' -and $plan.ownedAddressCount -eq 1 -and -not $plan.changesNetworking) 'Exact absent custody was not admitted as file-only retirement.'
Assert-Retirement ($plan.originalAttemptId -eq 'original-attempt' -and $plan.originalFailure -eq 'Original cause preserved') 'Original interrupted transaction identity was lost.'
Write-Output 'PASS: exact absent custody retains original transaction identity'

# Protects foreign/live ownership and failure evidence. Detects treating unknown,
# missing, changed or active resources as absent. Needs fixtures only; same source.
foreach ($case in @('PresentAddress', 'ForeignAddress', 'WrongMac', 'WrongGuid', 'WrongHost', 'TaskEnabled', 'UnknownTask',
    'WrongPolicy', 'WrongController', 'OwnedRoute', 'OwnedDns', 'OwnedIcs', 'OwnedNat', 'OwnedForwarding', 'NoPending', 'WrongAttempt', 'NotUsb4',
    'InFlightAddress', 'InFlightRoute', 'UnknownCustody', 'UnknownPending', 'UntrackedAddress', 'MissingPreimage', 'UntrackedUla')) {
    New-RetirementFixture
    switch ($case) {
        'PresentAddress' { $snapshot.addresses = @(@{ address = '172.16.252.2'; index = 23 }) }
        'ForeignAddress' { $snapshot.addresses = @(@{ address = '172.16.252.2'; index = 99 }) }
        'WrongMac' { $snapshot.adapters[0].mac = '020000000003' }
        'WrongGuid' { $snapshot.adapters[0].guid = '22222222-2222-2222-2222-222222222222' }
        'WrongHost' { $snapshot.hostName = 'other-host' }
        'TaskEnabled' { $snapshot.taskDisabled = $false }
        'UnknownTask' { $snapshot.Remove('taskDisabled') }
        'WrongPolicy' { $snapshot.policySha256 = ('B' * 64) }
        'WrongController' { $snapshot.controllerSha256 = ('D' * 64) }
        'OwnedRoute' { $state.ownedRoutes = @(@{ destination = '0.0.0.0/0' }) }
        'OwnedDns' { $state.dns = @{ mode = 'Static' } }
        'OwnedIcs' { $state.ics = @{ publicGuid = 'foreign' } }
        'OwnedNat' { $state.natReservation = @{ committed = $true } }
        'OwnedForwarding' { $state.ownedForwarding = @(@{ guid = $state.interfaceGuid }) }
        'NoPending' { $state.Remove('pendingTransaction') }
        'WrongAttempt' { $state.pendingTransaction.attemptId = 'other-attempt' }
        'NotUsb4' { $snapshot.adapters[0].usb4 = $false }
        'InFlightAddress' { $state.pendingTransaction.lastOperation.name = 'AddAddress' }
        'InFlightRoute' { $state.pendingTransaction.lastOperation.name = 'AddRoute' }
        'UnknownCustody' { $state.newOwnedResources = @() }
        'UnknownPending' { $state.pendingTransaction.newOwnedResources = @() }
        'UntrackedAddress' { $snapshot.addresses = @(@{ address = '172.31.240.82'; index = 23 }) }
        'MissingPreimage' { $state.pendingTransaction.Remove('preimage') }
        'UntrackedUla' { $state.pendingTransaction.policy.localUla = 'fd00:db8:1::4'; $state.pendingTransaction.policy.peerUla = 'fd00:db8:1::5';
            $snapshot.addresses = @(@{ address = 'fd00:db8:1:0:0:0:0:4'; index = 23 }) }
    }
    $refused = $false
    try { $null = Get-Usb4JournalRetirementPlan -State $state -Snapshot $snapshot @declarations } catch { $refused = $true }
    Assert-Retirement $refused "Unsafe retirement was admitted: $case"
}
Write-Output 'PASS: active foreign unknown and changed custody is refused'

# The provider shape mirrors a real interrupted journal: an ExistingWinNat provider
# whose rollback stopped inside RemoveAddress, still holding address, route,
# forwarding and NAT-child custody. Only fixture literals from this file are used.
function New-ProviderRetirementFixture {
    New-RetirementFixture
    $uplink = '33333333-3333-3333-3333-333333333333'
    $state.mode = 'Provider'
    $state.ownedAddresses = @(@{ address = '172.31.240.82'; prefix = 30 }, @{ address = 'fd00:db8:1::4'; prefix = 128 }, @{ address = '172.16.252.1'; prefix = 30 })
    $state.ownedRoutes = @(@{ destination = 'fd00:db8:1::5/128'; nextHop = '::'; metric = 10 })
    $state.ownedForwarding = @(@{ guid = $state.interfaceGuid; mac = $state.adapterMac; before = 'Disabled'; applied = 'Enabled' },
        @{ guid = $uplink; mac = '020000000003'; before = 'Disabled'; applied = 'Enabled' })
    $state.natReservation = @{ natName = 'WSL'; adapterGuid = $state.interfaceGuid; peerMac = '020000000002'; providerAddress = '172.16.252.1';
        consumerAddress = '172.16.252.2'; childCidr = '172.16.252.0/30'; committed = $true; externalPrefix = $null; configurationFingerprint = 'fixture' }
    $policy = $state.pendingTransaction.policy
    $policy.mode = 'Provider'; $policy.localUla = 'fd00:db8:1::4'; $policy.peerUla = 'fd00:db8:1::5'
    $state.pendingTransaction.observedAt = '2026-01-01T00:00:00Z'
    $state.pendingTransaction.lastOperation = @{ name = 'RemoveAddress'; phase = 'Rollback'; completed = $false; error = $null;
        arguments = @{ index = 20; address = '172.31.240.82'; prefix = 30 }; startedAt = '2026-01-01T00:00:00Z';
        startedAfterMilliseconds = 1; ioMilliseconds = $null; elapsedMilliseconds = $null; checkpointMilliseconds = 1 }
    $state.pendingTransaction.preimage = @{ adapters = @(@{ guid = $state.interfaceGuid; mac = $state.adapterMac; index = 20; forwarding = 'Disabled' },
            @{ guid = $uplink; mac = '020000000003'; index = 21; forwarding = 'Disabled' }); addresses = @(); routes = @();
        nat = @(@{ name = 'WSL'; prefix = '172.16.0.0/16' }); natObserved = $true }
    $snapshot.adapters = @(@{ guid = $state.interfaceGuid; mac = $state.adapterMac; index = 23; usb4 = $true; forwarding = 'Disabled' },
        @{ guid = $uplink; mac = '020000000003'; index = 24; usb4 = $false; forwarding = 'Disabled' })
    $snapshot.routes = @(@{ destination = '0.0.0.0/0'; nextHop = '172.31.240.81'; index = 24; metric = 25 })
    $snapshot.nat = @(@{ name = 'WSL'; prefix = '172.16.0.0/16'; active = $true })
}

# Protects the provider retirement path; detects refusal of a provider whose
# rollback stopped inside RemoveAddress after every owned address, route,
# forwarding transition and NAT-child address is already gone, on a replugged
# adapter with a new index. Needs inert fixtures only. Breadcrumb:
# Resolve-Usb4PeerJournal.ps1::Get-Usb4ProviderRetirementPlan.
New-ProviderRetirementFixture
$plan = Get-Usb4JournalRetirementPlan -State $state -Snapshot $snapshot @declarations
Assert-Retirement ($plan.status -eq 'Admissible' -and $plan.mode -eq 'Provider' -and $plan.interruptedOperation -eq 'RemoveAddress') 'Provider custody proven absent was not admitted.'
Assert-Retirement ($plan.ownedAddressCount -eq 3 -and $plan.ownedRouteCount -eq 1 -and $plan.ownedForwardingCount -eq 2 -and $plan.natReservationRetired) 'Provider plan lost a custody count.'
Assert-Retirement (-not $plan.changesNetworking -and @($plan.forwardingAdapterChanges).Count -eq 0 -and $plan.originalAttemptId -eq 'original-attempt') 'Provider plan claimed a network change or lost the attempt.'
Write-Output 'PASS: provider custody proven absent after an interrupted RemoveAddress is admitted'

# Protects each gate the provider path relaxes. Detects admitting a provider when
# the resource behind a relaxed gate is present, changed or unknown:
#   mode        - Provider only on ExistingWinNat with no DNS or ICS custody;
#   operation   - only an unfinished, error-free rollback RemoveAddress of one owned
#                 address on the enrolled adapter's original index;
#   custody     - owned address, route, forwarding or NAT child still in effect, or
#                 its inventory missing;
#   task        - the controller task must still be disabled.
# Each case names the refusal it expects, so a fixture slip or a StrictMode error
# elsewhere cannot pass for the guard under test. Needs fixtures only; same source.
$providerRefusals = [ordered]@{
    ProviderIcsBackend = 'reviewed ExistingWinNat provider shape'; ProviderConsumerPolicy = 'reviewed ExistingWinNat provider shape'
    ProviderOwnedDns = 'custody requires review: dns'; ProviderOwnedIcs = 'custody requires review: ics'
    ProviderInFlightRoute = 'only an unfinished rollback RemoveAddress'; ProviderInFlightForwarding = 'only an unfinished rollback RemoveAddress'
    ProviderRemoveCompleted = 'only an unfinished rollback RemoveAddress'; ProviderRemoveFailed = 'only an unfinished rollback RemoveAddress'
    ProviderRemoveForeignAddress = 'does not name exactly one owned address'; ProviderRemoveOtherIndex = 'does not name exactly one owned address'
    ProviderUnknownOperationKey = 'only an unfinished rollback RemoveAddress'; ProviderUnknownArgument = 'only an unfinished rollback RemoveAddress'
    ProviderAddressPresent = 'Owned address still exists'; ProviderLocalAddressPresent = 'Owned address still exists'
    ProviderRoutePresent = 'Owned route still exists'; ProviderRoutePresentElsewhere = 'Owned route still exists'
    ProviderRoutesUnknown = 'Complete route and NAT inventory'; ProviderNatUnknown = 'Complete route and NAT inventory'
    ProviderForwardingApplied = 'Owned forwarding is still in effect'; ProviderForwardingUnknown = 'absent or unreadable'
    ProviderForwardingAbsent = 'absent or unreadable'; ProviderForwardingMacChanged = 'changed hardware address'
    ProviderNatChanged = 'approved NAT did not exist unchanged'; ProviderNatMissing = 'approved NAT did not exist unchanged'
    ProviderNatCreated = 'approved NAT did not exist unchanged'; ProviderChildAddress = 'inside the reserved NAT child'
    ProviderReservationMismatch = 'NAT reservation does not match'; ProviderTaskEnabled = 'Disabled task, installed hashes'
    ProviderTaskUnknown = 'Disabled task, installed hashes'; ProviderUnknownCustody = 'Unknown pending custody'
}
foreach ($case in $providerRefusals.Keys) {
    New-ProviderRetirementFixture
    switch ($case) {
        'ProviderIcsBackend' { $state.backend = 'Ics' }
        'ProviderConsumerPolicy' { $state.pendingTransaction.policy.mode = 'Consumer' }
        'ProviderOwnedDns' { $state.dns = @{ mode = 'Static' } }
        'ProviderOwnedIcs' { $state.ics = @{ publicGuid = 'foreign' } }
        'ProviderInFlightRoute' { $state.pendingTransaction.lastOperation.name = 'AddRoute' }
        'ProviderInFlightForwarding' { $state.pendingTransaction.lastOperation.name = 'SetForwarding' }
        'ProviderRemoveCompleted' { $state.pendingTransaction.lastOperation.completed = $true }
        'ProviderRemoveFailed' { $state.pendingTransaction.lastOperation.error = 'Address changed before rollback.' }
        'ProviderRemoveForeignAddress' { $state.pendingTransaction.lastOperation.arguments.address = '172.31.240.81' }
        'ProviderRemoveOtherIndex' { $state.pendingTransaction.lastOperation.arguments.index = 99 }
        'ProviderUnknownOperationKey' { $state.pendingTransaction.lastOperation.newOwnedResources = @() }
        'ProviderUnknownArgument' { $state.pendingTransaction.lastOperation.arguments.skipAsSource = $true }
        'ProviderAddressPresent' { $snapshot.addresses = @(@{ address = '172.16.252.1'; index = 99 }) }
        'ProviderLocalAddressPresent' { $state.ownedAddresses = @($state.ownedAddresses[1], $state.ownedAddresses[2]); $state.pendingTransaction.lastOperation.arguments.address = '172.16.252.1'
            $snapshot.addresses = @(@{ address = '172.31.240.82'; index = 23 }) }
        'ProviderRoutePresent' { $snapshot.routes += @{ destination = 'fd00:db8:1::5/128'; nextHop = '::'; index = 23; metric = 10 } }
        'ProviderRoutePresentElsewhere' { $snapshot.routes += @{ destination = 'fd00:db8:1:0:0:0:0:5/128'; nextHop = '0:0:0:0:0:0:0:0'; index = 77; metric = 256 } }
        'ProviderRoutesUnknown' { $snapshot.Remove('routes') }
        'ProviderForwardingApplied' { $snapshot.adapters[0].forwarding = 'Enabled' }
        'ProviderForwardingUnknown' { $snapshot.adapters[1].forwarding = $null }
        'ProviderForwardingAbsent' { $snapshot.adapters = @($snapshot.adapters[0]) }
        'ProviderForwardingMacChanged' { $snapshot.adapters[1].mac = '020000000004' }
        'ProviderNatChanged' { $snapshot.nat[0].prefix = '172.16.0.0/12' }
        'ProviderNatMissing' { $snapshot.nat = @() }
        'ProviderNatUnknown' { $snapshot.nat = $null }
        'ProviderNatCreated' { $state.pendingTransaction.preimage.nat = @() }
        'ProviderChildAddress' { $snapshot.addresses = @(@{ address = '172.16.252.2'; index = 99 }) }
        'ProviderReservationMismatch' { $state.natReservation.providerAddress = '172.16.252.5' }
        'ProviderTaskEnabled' { $snapshot.taskDisabled = $false }
        'ProviderTaskUnknown' { $snapshot.Remove('taskDisabled') }
        'ProviderUnknownCustody' { $state.pendingTransaction.newOwnedResources = @() }
    }
    $reason = $null
    try { $null = Get-Usb4JournalRetirementPlan -State $state -Snapshot $snapshot @declarations } catch { $reason = $_.Exception.Message }
    Assert-Retirement ($null -ne $reason) "Unsafe provider retirement was admitted: $case"
    Assert-Retirement ($reason.Contains($providerRefusals[$case])) "Provider case $case was refused for another reason: $reason"
}
Write-Output 'PASS: provider custody still in effect, changed or unknown is refused'

# Protects the reviewed hardware-change declaration. Detects admitting a changed
# forwarding interface without its GUID, accepting a declaration that matches no
# observed change or no owned forwarding, or any declaration on the consumer path.
# Needs fixtures only; same source.
New-ProviderRetirementFixture
$snapshot.adapters[1].mac = '020000000004'
$plan = Get-Usb4JournalRetirementPlan -State $state -Snapshot $snapshot @declarations -AcceptForwardingAdapterChange '33333333-3333-3333-3333-333333333333'
Assert-Retirement ($plan.status -eq 'Admissible' -and @($plan.forwardingAdapterChanges).Count -eq 1 -and
    $plan.forwardingAdapterChanges[0].recordedMac -ceq '020000000003' -and $plan.forwardingAdapterChanges[0].observedMac -ceq '020000000004') 'A declared forwarding hardware change was not admitted and recorded.'
$declarationRefusals = [ordered]@{ DeclaredNotObserved = 'was not observed'; DeclaredNotOwned = 'names no owned forwarding custody'
    DeclaredOnConsumer = 'only for provider retirement' }
foreach ($case in $declarationRefusals.Keys) {
    if ($case -eq 'DeclaredOnConsumer') { New-RetirementFixture } else { New-ProviderRetirementFixture }
    $declared = if ($case -eq 'DeclaredNotOwned') { '44444444-4444-4444-4444-444444444444' } else { '33333333-3333-3333-3333-333333333333' }
    if ($case -eq 'DeclaredNotOwned') { $snapshot.adapters[1].mac = '020000000004'; $declared = @('33333333-3333-3333-3333-333333333333', $declared) }
    $reason = $null
    try { $null = Get-Usb4JournalRetirementPlan -State $state -Snapshot $snapshot @declarations -AcceptForwardingAdapterChange $declared } catch { $reason = $_.Exception.Message }
    Assert-Retirement ($null -ne $reason -and $reason.Contains($declarationRefusals[$case])) "Forwarding change declaration $case was not refused for its own reason: $reason"
}
Write-Output 'PASS: forwarding hardware changes need an exact reviewed declaration'

$workspace = Join-Path ([IO.Path]::GetTempPath()) ('pcai-journal-retirement-' + [guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($workspace)
try {
    New-RetirementFixture
    $backup = Join-Path $workspace 'backup.json'; $current = Join-Path $workspace 'state.json'; $archive = Join-Path $workspace 'retired'
    [IO.File]::WriteAllText($backup, ($state | ConvertTo-Json -Depth 12), [Text.UTF8Encoding]::new($false))
    [IO.File]::WriteAllBytes($current, [byte[]]::new(64))
    $backupHash = (Get-FileHash $backup -Algorithm SHA256).Hash; $currentHash = (Get-FileHash $current -Algorithm SHA256).Hash
    $script:providerReads = 0; $script:leaseCalls = 0
    $ops = @{ Snapshot = { param($InstalledPath) $script:providerReads++; Copy-Usb4NetworkValue $script:snapshot };
        Runtime = { @{ hostName = 'fixture'; administrator = $true; platform = 'Fixture' } };
        Acquire = { $script:leaseCalls++; return 'fixture-lease' }; Release = { param($Lease) };
        Protect = { param($Path) }
    }
    $argsForRun = @{ BackupPath = $backup; StatePath = $current; ArchivePath = $archive; InstalledPath = (Join-Path $workspace 'installed.json');
        ExpectedBackupSha256 = $backupHash; ExpectedStateSha256 = $currentHash; Operations = $ops }
    # Protects read-only planning and Apply/DryRun precedence. Detects artifact,
    # lease or state writes before explicit Apply. Needs owned real files and
    # inert snapshot providers; breadcrumb: Invoke-Usb4JournalRetirement.
    $result = Invoke-Usb4JournalRetirement @argsForRun @declarations -Apply -DryRun
    Assert-Retirement ($result.status -eq 'Plan' -and -not (Test-Path $archive) -and $leaseCalls -eq 0) 'DryRun acquired a mutation lease or wrote evidence.'
    Assert-Retirement ((Get-FileHash $current -Algorithm SHA256).Hash -ceq $currentHash) 'Plan changed damaged journal bytes.'
    Write-Output 'PASS: explicit DryRun suppresses all writes and leases'

    # Protects complete evidence before clearing already-absent custody. Detects
    # lossy backup/zero-file omission, re-enabling tasks, or missing commit receipt.
    # Needs temp filesystem + injected OS data; no real task/network operations.
    $result = Invoke-Usb4JournalRetirement @argsForRun @declarations -Apply
    Assert-Retirement ($result.status -eq 'RetiredAbsentCustody' -and $result.changesNetworking -eq $false) 'File-only retirement did not complete.'
    Assert-Retirement ((Get-FileHash (Join-Path $archive 'original-state.bin') -Algorithm SHA256).Hash -ceq $currentHash) 'Damaged evidence was not retained exactly.'
    Assert-Retirement ((Get-FileHash (Join-Path $archive 'trusted-pending-state.json') -Algorithm SHA256).Hash -ceq $backupHash) 'Pending backup was not retained exactly.'
    Assert-Retirement ((Get-Content $current -Raw | ConvertFrom-Json -AsHashtable).Count -eq 0) 'Retirement created a new enrollment instead of an explicit empty state.'
    $receipt = Get-Content (Join-Path $archive 'retirement.json') -Raw | ConvertFrom-Json
    Assert-Retirement ($receipt.status -eq 'RetiredAbsentCustody' -and $receipt.originalAttemptId -eq 'original-attempt') 'Final receipt lost original custody disposition.'
    Assert-Retirement ($snapshot.taskDisabled -and $leaseCalls -eq 1 -and $providerReads -ge 3) 'Retirement skipped fresh readback or changed scheduler authority.'
    Write-Output 'PASS: exact damaged and pending records precede explicit retirement'

    # Protects the same evidence-first sequence for a provider whose journal is
    # valid rather than damaged, so both declared hashes name the same bytes.
    # Detects a provider retirement that skips the archive, keeps custody or
    # reports a network change. Needs temp files and injected OS data only.
    New-ProviderRetirementFixture
    $providerBackup = Join-Path $workspace 'provider-backup.json'; $providerCurrent = Join-Path $workspace 'provider-state.json'
    $providerArchive = Join-Path $workspace 'provider-retired'
    [IO.File]::WriteAllText($providerBackup, ($state | ConvertTo-Json -Depth 12), [Text.UTF8Encoding]::new($false))
    [IO.File]::Copy($providerBackup, $providerCurrent)
    $providerHash = (Get-FileHash $providerCurrent -Algorithm SHA256).Hash
    $script:leaseCalls = 0
    $providerArgs = @{ BackupPath = $providerBackup; StatePath = $providerCurrent; ArchivePath = $providerArchive; InstalledPath = (Join-Path $workspace 'installed.json');
        ExpectedBackupSha256 = $providerHash; ExpectedStateSha256 = $providerHash; Operations = $ops }
    $result = Invoke-Usb4JournalRetirement @providerArgs @declarations -DryRun
    Assert-Retirement ($result.status -eq 'Plan' -and $result.mode -eq 'Provider' -and -not (Test-Path $providerArchive) -and $leaseCalls -eq 0) 'Provider plan wrote evidence or took a lease.'
    $result = Invoke-Usb4JournalRetirement @providerArgs @declarations -Apply
    Assert-Retirement ($result.status -eq 'RetiredAbsentCustody' -and $result.mode -eq 'Provider' -and $result.changesNetworking -eq $false) 'Provider file-only retirement did not complete.'
    Assert-Retirement ((Get-FileHash (Join-Path $providerArchive 'original-state.bin') -Algorithm SHA256).Hash -ceq $providerHash) 'Provider journal was not archived exactly.'
    Assert-Retirement ((Get-Content $providerCurrent -Raw | ConvertFrom-Json -AsHashtable).Count -eq 0 -and $leaseCalls -eq 1) 'Provider custody was not retired to an explicit empty state under one lease.'
    Write-Output 'PASS: provider journal is archived before its absent custody is retired'
    Write-Output "PASS: $script:checks journal-retirement assertions"
}
finally {
    $absolute = [IO.Path]::GetFullPath($workspace)
    $temporary = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
    if (-not $absolute.StartsWith($temporary, [StringComparison]::OrdinalIgnoreCase) -or
        [IO.Path]::GetFileName($absolute) -notmatch '^pcai-journal-retirement-[a-f0-9]{32}$') { throw 'Refusing cleanup outside the owned retirement fixture.' }
    [IO.Directory]::Delete($absolute, $true)
}
