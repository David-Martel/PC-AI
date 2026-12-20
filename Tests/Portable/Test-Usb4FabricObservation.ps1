#Requires -Version 7.0
[CmdletBinding()]
param(
    [string]$SourcePath = (Join-Path $PSScriptRoot '../../Tools/SystemScripts/Networking/Get-Usb4FabricObservation.ps1'),
    [string[]]$Selector = @()
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Import the exact provider function AST without running its platform wrapper.
# Host APIs below are injectable CIM-shaped fixtures on every OS. No readonly
# automatic variable, live networking setting, HOME or environment value is
# overwritten by these controls.
$tokens = $null; $parseErrors = $null
$sourceAst = [Management.Automation.Language.Parser]::ParseFile(
    (Resolve-Path -LiteralPath $SourcePath).Path, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count) { throw 'Collector source does not parse.' }
$provider = @($sourceAst.FindAll({ param($node)
    $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -ceq 'Get-Usb4FabricHost'
}, $true))
if ($provider.Count -ne 1) { throw 'Expected exactly one real USB4 provider function.' }
. ([scriptblock]::Create($provider[0].Extent.Text))

function Reset-Fixture {
    $script:fixture = @{
        calls = 0; writes = 0; starts = 0; disposals = 0
        pnpError = ''; adapterError = ''; parentError = ''; addressError = ''; neighborError = ''
        addressOutcomes = @{}
        adapters = @([pscustomobject]@{
            PnPDeviceID = 'USB4\VEN_045E&PROT_USB4NET\edge-a'
            Name = 'Ethernet 14'
            InterfaceIndex = 77
            InterfaceGuid = '{19A70777-E51C-4B8F-97E7-1DBF1D9F3BD4}'
            NetworkAddresses = @('00005e005340')
            PermanentAddress = '00005e005340'
            InterfaceOperationalStatus = 1
            InterfaceAdminStatus = 1
        })
        present = @('USB4\VEN_045E&PROT_USB4NET\edge-a', 'USB4\ROOT_DEVICE_ROUTER\root-a')
        parent = @{ 'USB4\VEN_045E&PROT_USB4NET\edge-a' = 'USB4\ROOT_DEVICE_ROUTER\root-a' }
        addresses = @([pscustomobject]@{ IPAddress = 'fe80::1'; AddressState = 4 })
        neighbors = @([pscustomobject]@{ IPAddress = 'fe80::2'; State = 5; LinkLayerAddress = '00-00-5E-00-53-41'; AddressFamily = 23 })
    }
}

function New-FixtureProvider {
    @{
        GetAdapters = {
            $script:fixture.calls++
            if ($script:fixture.adapterError) { throw $script:fixture.adapterError }
            $script:fixture.adapters
        }
        GetPresentPnpDevices = {
            $script:fixture.calls++
            if ($script:fixture.pnpError) { throw $script:fixture.pnpError }
            $script:fixture.present | ForEach-Object { [pscustomobject]@{ DeviceID = $_ } }
        }
        GetPnpDeviceParent = {
            param([string]$DeviceId)
            $script:fixture.calls++
            if ($script:fixture.parentError) { throw $script:fixture.parentError }
            if ($script:fixture.parent.ContainsKey($DeviceId)) { $script:fixture.parent[$DeviceId] } else { $null }
        }
        GetIpAddresses = {
            param([int]$InterfaceIndex)
            $script:fixture.calls++
            if ($script:fixture.addressError) { throw $script:fixture.addressError }
            if ($InterfaceIndex -notin @($script:fixture.adapters.InterfaceIndex)) {
                throw 'Address query lost actual interface scope.'
            }
            if ($script:fixture.addressOutcomes.ContainsKey($InterfaceIndex)) {
                $outcome = $script:fixture.addressOutcomes[$InterfaceIndex]
                if ($outcome -ceq 'Empty') { return @() }
                throw "Fixture address outcome ($outcome)"
            }
            $script:fixture.addresses
        }
        GetNeighbors = {
            param([int]$InterfaceIndex)
            $script:fixture.calls++
            if ($InterfaceIndex -notin @($script:fixture.adapters.InterfaceIndex)) {
                throw 'Neighbor query lost actual interface scope.'
            }
            if ($script:fixture.neighborError) {
                if ($script:fixture.neighborError -ceq 'Empty') { return @() }
                throw "Fixture neighbor outcome ($($script:fixture.neighborError))"
            }
            $script:fixture.neighbors
        }
        Dispose = {
            $script:fixture.disposals++
        }
    }
}

function Invoke-FixtureHost {
    param([string]$ObservationSource = 'local')
    Get-Usb4FabricHost -ObservationSource $ObservationSource -Provider (New-FixtureProvider)
}

function Assert-Refused([scriptblock]$Operation, [string]$MessagePattern) {
    try { & $Operation | Out-Null } catch {
        if ($_.Exception.Message -notlike $MessagePattern) { throw }
        return
    }
    throw "Expected specific refusal matching: $MessagePattern"
}

function Find-ForbiddenCdxmlCommand {
    param([Parameter(Mandatory)][Management.Automation.Language.Ast]$Ast)
    $forbidden = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($name in @('Get-NetAdapter', 'Get-PnpDevice', 'Get-PnpDeviceProperty', 'Get-NetIPAddress', 'Get-NetNeighbor')) {
        [void]$forbidden.Add($name)
    }
    $found = [Collections.Generic.List[string]]::new()
    $commands = $Ast.FindAll({ param($node) $node -is [Management.Automation.Language.CommandAst] }, $true)
    foreach ($cmd in $commands) {
        $rawName = $cmd.GetCommandName()
        if ([string]::IsNullOrWhiteSpace($rawName)) { continue }
        $leafName = ($rawName -split '\\')[-1]
        if ($forbidden.Contains($leafName)) {
            $found.Add($rawName)
        }
    }
    $found.ToArray()
}

# Protects: provider/native/write-free plan and help entrypoints on all platforms.
# Detects: preflight falling through into collection or ignoring the help aliases.
# Needs: actual script with Collect asserted to keep any regression in preflight
# scope; no native child is launched. Breadcrumb: collector's preflight branches.
function Test-DryRunAndHelpAvoidProviders {
    Reset-Fixture
    $script:fixture.adapterError = 'Preflight must not call host providers.'
    function Get-Help { param($Name, [switch]$Detailed) 'fixture-help-result' }
    function Set-Content { $script:fixture.writes++; throw 'Unexpected file write.' }
    function Out-File { $script:fixture.writes++; throw 'Unexpected file write.' }
    function Start-Process { $script:fixture.starts++; throw 'Unexpected native launch.' }
    function Invoke-VigilBoundedProcess { $script:fixture.starts++; throw 'Unexpected bounded child.' }
    $plan = & $SourcePath -DryRun -Collect -Source management-ssh -TtlSeconds 120 -TimeoutSeconds 7
    if ($plan.Schema -cne 'pcai.usb4-fabric-collection-plan/v1' -or -not $plan.ReadOnly -or
        $plan.ChangesNetworking -or $plan.RequiresThunderboltShare -or $plan.TtlSeconds -ne 120 -or
        $plan.Source -cne 'management-ssh' -or $plan.TimeoutSeconds -ne 7) { throw 'DryRun plan is invalid.' }
    foreach ($helpArgument in @('ShowHelp', 'h', 'help')) {
        $helpOptions = @{ $helpArgument = $true; Collect = $true }
        if ((& $SourcePath @helpOptions) -cne 'fixture-help-result') { throw 'Help did not return before host access.' }
    }
    if ($script:fixture.calls -or $script:fixture.writes -or $script:fixture.starts) {
        throw 'Plan/help performed provider, file or native side effects.'
    }
}

# Protects: direct CIM collection without slow CDXML module imports.
# Detects: accidental reintroduction of NetAdapter/PnpDevice/NetTCPIP CDXML cmdlets
# or removal of shared CimSession/CimOperationOptions disposal.
# Needs: parsed collector AST plus a positive control proving the detector catches CDXML calls.
# Breadcrumb: Get-Usb4FabricObservation.ps1::Get-Usb4FabricHost.
function Test-CollectorAvoidsCdxmlCmdlets {
    $controlTokens = $null; $controlErrors = $null
    $positiveControlAst = [Management.Automation.Language.Parser]::ParseInput(
        'Get-NetAdapter -IncludeHidden; PnpDevice\Get-PnpDevice -PresentOnly',
        [ref]$controlTokens,
        [ref]$controlErrors
    )
    if ($controlErrors.Count) { throw 'Positive-control AST failed to parse.' }
    $controlHits = @(Find-ForbiddenCdxmlCommand -Ast $positiveControlAst)
    if ($controlHits.Count -ne 2) {
        throw 'CDXML detector positive control failed to catch forbidden cmdlets.'
    }

    $actualHits = @(Find-ForbiddenCdxmlCommand -Ast $sourceAst)
    if ($actualHits.Count -ne 0) {
        throw ("Collector invokes forbidden CDXML cmdlets: {0}" -f ($actualHits -join ', '))
    }

    $providerText = $provider[0].Extent.Text
    if ($providerText -notmatch 'CimCmdlets\\New-CimSession' -or
        $providerText -notmatch 'CimOperationOptions' -or
        $providerText -notmatch 'finally\s*\{[\s\S]*\$session\.Dispose\(\)') {
        throw 'Collector is missing shared CimSession, CimOperationOptions or finally disposal.'
    }
}

# Protects: actual GUID/PnP identity rather than aliases, and present-only inventory.
# Detects: phantom resurrection, alias-only selection and preferred-address leakage.
# Needs: exact provider AST with injectable CIM fixtures. Breadcrumb: Get-Usb4FabricHost.
function Test-PresentIdentityExcludesPhantomsAndAliasDecoys {
    Reset-Fixture
    $phantom = $script:fixture.adapters[0].PSObject.Copy(); $phantom.PnPDeviceID = 'USB4\VEN_045E&PROT_USB4NET\phantom'
    $decoy = $script:fixture.adapters[0].PSObject.Copy(); $decoy.PnPDeviceID = 'PCI\ETHERNET\alias-decoy'
    $script:fixture.adapters += @($phantom, $decoy)
    $script:fixture.addresses += @([pscustomobject]@{ IPAddress = 'fe80::deprecated'; AddressState = 3 })
    $hostObservation = Invoke-FixtureHost -ObservationSource management-ssh
    if ($hostObservation.interfaces.Count -ne 1 -or $hostObservation.source -cne 'management-ssh') {
        throw 'Non-present or alias-only candidate admitted.'
    }
    $edge = $hostObservation.interfaces[0]
    if ($edge.interface_guid -cne '19a70777-e51c-4b8f-97e7-1dbf1d9f3bd4' -or $edge.interface_index -ne 77 -or
        $edge.mac -cne '00-00-5E-00-53-40' -or $edge.root_router_id -cne 'USB4\ROOT_DEVICE_ROUTER\root-a' -or
        $edge.addresses.Count -ne 1 -or $edge.addresses[0] -cne 'fe80::1' -or -not $edge.up) {
        throw 'Present identity or address scope changed.'
    }
}

# Protects: unknown root evidence remains unknown instead of fabricated readiness.
# Detects: trusting a stale parent root string absent from actual PnP presence.
# Needs: root-not-present and no-root fixtures. Breadcrumb: ancestry/presentIds gate.
function Test-UnknownRootRetainsUnqualifiedInterface {
    foreach ($missingKind in @('AbsentRoot', 'NoRoot')) {
        Reset-Fixture
        $script:fixture.present = @($script:fixture.present[0])
        if ($missingKind -eq 'NoRoot') { $script:fixture.parent = @{} }
        $actual = Invoke-FixtureHost
        if ($actual.interfaces.Count -ne 1 -or $null -ne $actual.interfaces[0].root_router_id) {
            throw 'Missing root was fabricated or its interface silently discarded.'
        }
    }
}

# Protects: provider failure is distinguished from a genuinely undocked machine.
# Detects: swallowing adapter, PnP, parent or address-provider failures as empty success.
# Needs: specific failing injectable CIM provider mocks. Breadcrumb: Get-Usb4FabricHost.
function Test-ProviderErrorsRefuseEmptySuccess {
    foreach ($field in @('adapterError', 'pnpError', 'parentError', 'addressError')) {
        Reset-Fixture; $script:fixture[$field] = "fixture-$field-failure"
        Assert-Refused { Invoke-FixtureHost } "*fixture-$field-failure*"
    }
    Reset-Fixture; $script:fixture.adapters = @()
    $actual = Invoke-FixtureHost
    if ($actual.interfaces.Count -ne 0 -or $script:fixture.calls -ne 1) {
        throw 'True empty adapter result was not preserved.'
    }
}

# Protects: one addressless present adapter cannot abort healthy host observations,
# while real CIM query failures still abort collection.
# Detects: dropping healthy interfaces on empty IP query or swallowing CIM errors.
# Needs: distinct present GUID/MAC/PnP/root/index fixtures and error controls.
# Breadcrumb: Get-Usb4FabricHost GetIpAddresses query.
function Test-AddressNotFoundBoundaryPreservesHealthyAdapter {
    Reset-Fixture
    $script:fixture.adapters[0].InterfaceAdminStatus = 2
    $healthy = $script:fixture.adapters[0].PSObject.Copy()
    $healthy.PnPDeviceID = 'USB4\VEN_045E&PROT_USB4NET\edge-b'
    $healthy.Name = 'Healthy USB4'; $healthy.InterfaceIndex = 78; $healthy.InterfaceAdminStatus = 1
    $healthy.InterfaceGuid = '{19A70778-E51C-4B8F-97E7-1DBF1D9F3BD4}'
    $healthy.NetworkAddresses = @('00005e005342')
    $healthy.PermanentAddress = '00005e005342'
    $script:fixture.adapters += @($healthy)
    $script:fixture.present += @($healthy.PnPDeviceID, 'USB4\ROOT_DEVICE_ROUTER\root-b')
    $script:fixture.parent[$healthy.PnPDeviceID] = 'USB4\ROOT_DEVICE_ROUTER\root-b'
    $script:fixture.addressOutcomes[77] = 'Empty'
    $actual = Invoke-FixtureHost
    if ($actual.interfaces.Count -ne 2) { throw 'Addressless adapter aborted or discarded present inventory.' }
    $empty = $actual.interfaces[0]; $retained = $actual.interfaces[1]
    if ($empty.interface_index -ne 77 -or $empty.up -or $empty.addresses.Count -ne 0 -or
        $empty.interface_guid -cne '19a70777-e51c-4b8f-97e7-1dbf1d9f3bd4' -or
        $empty.mac -cne '00-00-5E-00-53-40' -or
        $empty.root_router_id -cne 'USB4\ROOT_DEVICE_ROUTER\root-a') {
        throw 'Addressless adapter identity/down evidence was changed.'
    }
    if ($retained.interface_index -ne 78 -or -not $retained.up -or $retained.addresses.Count -ne 1 -or
        $retained.addresses[0] -cne 'fe80::1' -or
        $retained.interface_guid -cne '19a70778-e51c-4b8f-97e7-1dbf1d9f3bd4' -or
        $retained.mac -cne '00-00-5E-00-53-42' -or
        $retained.root_router_id -cne 'USB4\ROOT_DEVICE_ROUTER\root-b') {
        throw 'Healthy adapter identity/address was lost after an empty address result.'
    }
    Reset-Fixture; $script:fixture.addresses = @()
    $emptyResult = (Invoke-FixtureHost).interfaces
    if ($emptyResult.Count -ne 1 -or $emptyResult[0].addresses.Count -ne 0) {
        throw 'Genuine empty address result was not retained.'
    }
    foreach ($outcome in @('WrongCategory', 'Denied', 'ObjectNotFound', 'Timeout', 'Other')) {
        Reset-Fixture; $script:fixture.addressOutcomes[77] = $outcome
        Assert-Refused { Invoke-FixtureHost } '*Fixture address outcome*'
    }
}

# Protects: empty neighbor tables remain valid while real CIM errors abort collection.
# Detects: access-denied, timeout or provider errors being silently converted to empty.
# Needs: empty and failing GetNeighbors fixture outcomes. Breadcrumb: Get-Usb4FabricHost.
function Test-NeighborNotFoundBoundary {
    Reset-Fixture; $script:fixture.neighborError = 'Empty'
    if ((Invoke-FixtureHost).interfaces[0].neighbors.Count -ne 0) { throw 'Exact empty table was not retained.' }
    foreach ($outcome in @('Denied', 'ObjectNotFound', 'Timeout', 'Other')) {
        Reset-Fixture; $script:fixture.neighborError = $outcome
        Assert-Refused { Invoke-FixtureHost } '*Fixture neighbor outcome*'
    }
}

# Protects: usable unicast evidence without zero, multicast or malformed cache rows.
# Detects: accepting failed neighbor states or generating invalid native-plan input.
# Needs: one accepted row and explicit zero/multicast/empty/failed CIM state controls.
# Breadcrumb: Get-Usb4FabricHost neighbor filtering expression.
function Test-NeighborsFilterUnusableEntries {
    Reset-Fixture
    $script:fixture.neighbors += @(
        [pscustomobject]@{ IPAddress = 'fe80::3'; State = 5; LinkLayerAddress = '00-00-00-00-00-00'; AddressFamily = 23 },
        [pscustomobject]@{ IPAddress = 'ff02::1'; State = 6; LinkLayerAddress = '33-33-00-00-00-01'; AddressFamily = 23 },
        [pscustomobject]@{ IPAddress = 'fe80::4'; State = 5; LinkLayerAddress = ''; AddressFamily = 23 },
        [pscustomobject]@{ IPAddress = 'fe80::5'; State = 0; LinkLayerAddress = '00-00-5E-00-53-43'; AddressFamily = 23 },
        [pscustomobject]@{ IPAddress = 'fe80::7'; State = 1; LinkLayerAddress = '00-00-5E-00-53-46'; AddressFamily = 23 },
        [pscustomobject]@{ IPAddress = 'fe80::6'; State = 4; LinkLayerAddress = '00:00:5e:00:53:44'; AddressFamily = 23 }
    )
    $actual = (Invoke-FixtureHost).interfaces[0].neighbors
    if ($actual.Count -ne 2 -or $actual[0].address -cne 'fe80::2' -or $actual[1].address -cne 'fe80::6') {
        throw 'Unusable neighbor was admitted or valid unicast evidence discarded.'
    }
}

# Protects: cardinality and ancestry termination bounds under pathological providers.
# Detects: unbounded candidate/address/neighbor results, present-device overload,
# cycles or false root claims after ancestry depth exhaustion. Needs fixture arrays.
# Breadcrumb: Get-Usb4FabricHost bounds and ancestry set/depth loop.
function Test-ProviderCardinalityAndAncestryBounds {
    Reset-Fixture; $script:fixture.adapters = @(1..65 | ForEach-Object { $script:fixture.adapters[0] })
    Assert-Refused { Invoke-FixtureHost } '*64-interface bound*'
    Reset-Fixture; $script:fixture.present = @(1..16385 | ForEach-Object { 'USB4\fixture\' + $_ })
    Assert-Refused { Invoke-FixtureHost } '*Present-device inventory exceeds its bound*'
    Reset-Fixture; $script:fixture.addresses = @(1..65 | ForEach-Object { [pscustomobject]@{ IPAddress = 'fe80::1'; AddressState = 4 } })
    Assert-Refused { Invoke-FixtureHost } '*address/neighbor inventory exceeds its bound*'
    Reset-Fixture; $script:fixture.neighbors = @(1..65 | ForEach-Object { [pscustomobject]@{ IPAddress = 'fe80::2'; State = 5; LinkLayerAddress = '00-00-5E-00-53-41'; AddressFamily = 23 } })
    Assert-Refused { Invoke-FixtureHost } '*address/neighbor inventory exceeds its bound*'
    Reset-Fixture; $script:fixture.neighbors = @(1..4097 | ForEach-Object { [pscustomobject]@{ IPAddress = 'ff02::1'; State = 6; LinkLayerAddress = '33-33-00-00-00-01'; AddressFamily = 23 } })
    Assert-Refused { Invoke-FixtureHost } '*raw neighbor-cache inventory exceeds its bound*'
    Reset-Fixture; $leaf = $script:fixture.adapters[0].PnPDeviceID; $script:fixture.parent[$leaf] = $leaf
    Assert-Refused { Invoke-FixtureHost } '*PnP ancestry contains a cycle*'
    Reset-Fixture; $previous = $script:fixture.adapters[0].PnPDeviceID
    foreach ($n in 1..17) { $next = 'USB4\NODE\' + $n; $script:fixture.parent[$previous] = $next; $previous = $next }
    $actual = Invoke-FixtureHost
    if ($actual.interfaces.Count -ne 1 -or $null -ne $actual.interfaces[0].root_router_id -or $script:fixture.calls -gt 21) {
        throw 'Depth exhaustion fabricated a root or exceeded its work budget.'
    }
}

# Protects: collection from a real hub-attached USB4 link, whose neighbor cache is mostly
# multicast and failed-probe rows. Detects: applying the 64-row bound before filtering, which
# refused every live host (dtm-p1gen9 held 51 Permanent multicast, 12 Unreachable and 2 Stale
# unicast rows on 2026-11-21; dtm-p1gen7 failed the same way). Needs: that recorded row mix.
# Breadcrumb: Get-Usb4FabricHost raw neighbor bound, filter, then 64-row contract.
function Test-RecordedHubNeighborCacheIsCollected {
    Reset-Fixture
    $multicast = @(1..51 | ForEach-Object {
        [pscustomobject]@{ IPAddress = ('ff02::1:ff00:{0:x}' -f $_); State = 6; LinkLayerAddress = '33-33-FF-00-00-01'; AddressFamily = 23 } })
    $failed = @(1..12 | ForEach-Object {
        [pscustomobject]@{ IPAddress = ('169.254.1.{0}' -f $_); State = 0; LinkLayerAddress = '00-00-00-00-00-00'; AddressFamily = 2 } })
    $script:fixture.neighbors = @($multicast + $failed + @(
        [pscustomobject]@{ IPAddress = 'fe80::5e:53:2'; State = 4; LinkLayerAddress = '00-00-5E-00-53-45'; AddressFamily = 23 },
        [pscustomobject]@{ IPAddress = '172.31.240.70'; State = 4; LinkLayerAddress = '00-00-5E-00-53-45'; AddressFamily = 2 }))
    if ($script:fixture.neighbors.Count -ne 65) { throw 'Recorded neighbor-cache fixture lost its shape.' }
    $actual = (Invoke-FixtureHost).interfaces[0].neighbors
    if ($actual.Count -ne 2 -or $actual[0].address -cne 'fe80::5e:53:2' -or $actual[1].address -cne '172.31.240.70') {
        throw 'A live-shaped neighbor cache was refused or its unicast evidence was lost.'
    }
}

# Protects: CIM MAC normalization from NetworkAddresses[0] / PermanentAddress fallback
# and guaranteed provider resource disposal on both normal and failing paths.
# Detects: unformatted compact hex MACs, missing PermanentAddress fallback, or leaked sessions.
# Breadcrumb: Get-Usb4FabricHost::Format-Usb4MacAddress and finally block.
function Test-MacFormattingAndProviderDisposal {
    Reset-Fixture
    $script:fixture.adapters[0].NetworkAddresses = @()
    $script:fixture.adapters[0].PermanentAddress = '00005e005349'
    $actual = Invoke-FixtureHost
    if ($actual.interfaces[0].mac -cne '00-00-5E-00-53-49') {
        throw 'PermanentAddress fallback did not format to XX-XX-XX-XX-XX-XX.'
    }
    if ($script:fixture.disposals -ne 1) {
        throw 'Provider disposal did not run on normal completion.'
    }

    Reset-Fixture
    $script:fixture.pnpError = 'simulated-mid-collection-failure'
    Assert-Refused { Invoke-FixtureHost } '*simulated-mid-collection-failure*'
    if ($script:fixture.disposals -ne 1) {
        throw 'Provider disposal did not run after mid-collection failure.'
    }
}

# Protects: consistent adapter identity across address/neighbor reads under hotplug churn.
# Detects: returning torn observations when InterfaceIndex, PnPDeviceID, operational status,
# or adapter presence changes between initial enumeration and post-collection confirmation.
# Needs: injectable provider returning a mutated snapshot on the second GetAdapters call.
# Breadcrumb: Get-Usb4FabricHost post-collection confirmation double-read.
function Test-MidCollectionAdapterDriftRefusesObservation {
    function New-DriftProvider {
        param([AllowEmptyCollection()][object[]]$SecondAdapters)
        $readState = @{ count = 0 }
        $fixtureState = $script:fixture
        $secondSnapshot = $SecondAdapters
        $base = New-FixtureProvider
        $base.GetAdapters = {
            $fixtureState.calls++
            $readState.count++
            if ($readState.count -eq 1) { return $fixtureState.adapters }
            return $secondSnapshot
        }.GetNewClosure()
        return $base
    }

    Reset-Fixture
    $stableProvider = New-DriftProvider -SecondAdapters $script:fixture.adapters
    $ok = Get-Usb4FabricHost -ObservationSource 'local' -Provider $stableProvider
    if ($ok.interfaces.Count -ne 1 -or $ok.interfaces[0].interface_index -ne 77) {
        throw 'Stable double-read did not succeed.'
    }

    Reset-Fixture
    $indexDrift = $script:fixture.adapters[0].PSObject.Copy()
    $indexDrift.InterfaceIndex = 78
    $indexProvider = New-DriftProvider -SecondAdapters @($indexDrift)
    Assert-Refused { Get-Usb4FabricHost -ObservationSource 'local' -Provider $indexProvider } '*changed mid-collection*interface_index*'

    Reset-Fixture
    $vanishProvider = New-DriftProvider -SecondAdapters @()
    Assert-Refused { Get-Usb4FabricHost -ObservationSource 'local' -Provider $vanishProvider } '*disappeared mid-collection*'

    Reset-Fixture
    $pnpDrift = $script:fixture.adapters[0].PSObject.Copy()
    $pnpDrift.PnPDeviceID = 'USB4\VEN_045E&PROT_USB4NET\edge-replaced'
    $pnpProvider = New-DriftProvider -SecondAdapters @($pnpDrift)
    Assert-Refused { Get-Usb4FabricHost -ObservationSource 'local' -Provider $pnpProvider } '*changed mid-collection*pnp_instance_id*'

    Reset-Fixture
    $upDrift = $script:fixture.adapters[0].PSObject.Copy()
    $upDrift.InterfaceOperationalStatus = 2
    $upProvider = New-DriftProvider -SecondAdapters @($upDrift)
    Assert-Refused { Get-Usb4FabricHost -ObservationSource 'local' -Provider $upProvider } '*changed mid-collection*up*'
}

$selectors = @(
    'Test-DryRunAndHelpAvoidProviders',
    'Test-CollectorAvoidsCdxmlCmdlets',
    'Test-PresentIdentityExcludesPhantomsAndAliasDecoys',
    'Test-UnknownRootRetainsUnqualifiedInterface',
    'Test-ProviderErrorsRefuseEmptySuccess',
    'Test-AddressNotFoundBoundaryPreservesHealthyAdapter',
    'Test-NeighborNotFoundBoundary',
    'Test-NeighborsFilterUnusableEntries',
    'Test-ProviderCardinalityAndAncestryBounds',
    'Test-RecordedHubNeighborCacheIsCollected',
    'Test-MacFormattingAndProviderDisposal',
    'Test-MidCollectionAdapterDriftRefusesObservation'
)
if (@($Selector | Where-Object { $_ -cnotin $selectors }).Count) { throw 'Unknown USB4 observation test selector.' }
$passed = 0
foreach ($name in $selectors) {
    if ($Selector.Count -and $name -cnotin $Selector) { continue }
    & $name
    $passed++; Write-Output "PASS $name"
}
Write-Output "USB4 observation controls: $passed passed. Provider APIs were fixtures; no live collection or network changes."
