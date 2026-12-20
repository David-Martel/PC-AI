#Requires -Version 7.0
<#
.SYNOPSIS
Collect present Windows USB4 endpoints for the native read-only topology planner.
.DESCRIPTION
Captures interface GUID, MAC, present PnP ancestry, addresses and neighbor-cache
observations. No packet probes, addresses, routes, firewall, shares or files change.
A hidden child runs under the existing bounded process runner. Missing providers
fail explicitly. Merge host observations only over an independently trusted
management channel; source labels and neighbor caches are not authentication.
.PARAMETER DryRun
Return the collection plan without starting providers or writing files.
.EXAMPLE
./Get-Usb4FabricObservation.ps1 -DryRun
.EXAMPLE
$observation = ./Get-Usb4FabricObservation.ps1
# Pipe the observation as JSON to an explicitly chosen private evidence file.
# See docs/usb4/fabric-topology.md for the native topology-plan contract.
#>
[CmdletBinding()]
param(
    [ValidateRange(30, 300)][int]$TtlSeconds = 90,
    [ValidateSet('local', 'management-ssh')][string]$Source = 'local',
    [ValidateRange(1, 120)][int]$TimeoutSeconds = 30,
    [switch]$DryRun,
    [Alias('h', 'help')][switch]$ShowHelp,
    [Parameter(DontShow)][switch]$Collect
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ($ShowHelp) { Get-Help $PSCommandPath -Detailed; return }
if ($DryRun) {
    [pscustomobject]@{ Schema = 'pcai.usb4-fabric-collection-plan/v1'; ReadOnly = $true;
        TimeoutSeconds = $TimeoutSeconds; TtlSeconds = $TtlSeconds; Source = $Source;
        ChangesNetworking = $false; RequiresThunderboltShare = $false }
    return
}
if (-not $IsWindows) { throw 'The USB4 Windows observation provider is unsupported on this platform.' }

if (-not $Collect) {
    . (Join-Path $PSScriptRoot 'Invoke-VigilBoundedProcess.ps1')
    $result = Invoke-VigilBoundedProcess -FilePath (Join-Path $PSHOME 'pwsh.exe') `
        -Arguments @('-NoLogo', '-NoProfile', '-NonInteractive', '-File', $PSCommandPath,
            '-Collect', '-TtlSeconds', [string]$TtlSeconds, '-Source', $Source) `
        -TimeoutSeconds $TimeoutSeconds
    if ($result.ExitCode -ne 0) { throw "USB4 collection failed ($($result.ExitCode)): $($result.Stderr)" }
    if ([Text.Encoding]::UTF8.GetByteCount($result.Stdout) -gt 262144) { throw 'USB4 collection exceeds its output contract.' }
    $value = $result.Stdout | ConvertFrom-Json
    if ($value.schema -cne 'pcai.usb4-fabric-observation/v1' -or @($value.hosts).Count -ne 1) {
        throw 'USB4 provider returned an invalid observation envelope.'
    }
    $value
    return
}

function Get-Usb4FabricHost {
    <#
    .SYNOPSIS
    Read one host's present USB4 identities without probing or changing networking.
    #>
    [CmdletBinding()]
    [OutputType([Collections.Specialized.OrderedDictionary])]
    param(
        [ValidateSet('local', 'management-ssh')][string]$ObservationSource = 'local',
        [hashtable]$Provider
    )

    function Format-Usb4MacAddress {
        param([Parameter(Mandatory)]$Adapter)
        $raw = $null
        if ($null -ne $Adapter.PSObject.Properties['NetworkAddresses']) {
            foreach ($entry in @($Adapter.NetworkAddresses)) {
                $candidateText = [string]$entry
                if (-not [string]::IsNullOrWhiteSpace($candidateText)) {
                    $raw = $candidateText.Trim()
                    break
                }
            }
        }
        if ([string]::IsNullOrWhiteSpace($raw) -and $null -ne $Adapter.PSObject.Properties['PermanentAddress']) {
            $permanent = [string]$Adapter.PermanentAddress
            if (-not [string]::IsNullOrWhiteSpace($permanent)) {
                $raw = $permanent.Trim()
            }
        }
        if ([string]::IsNullOrWhiteSpace($raw)) { return '' }
        $compact = $raw.Replace('-', '').Replace(':', '').ToUpperInvariant()
        if ($compact -match '^[0-9A-F]{12}$') {
            return ($compact -replace '(.{2})(?!$)', '$1-')
        }
        return $raw.ToUpperInvariant()
    }

    $ownsProvider = $null -eq $Provider
    $session = $null
    $queryOptions = $null
    $adapterOptions = $null
    try {
        if ($ownsProvider) {
            # Use one shared CIM session and 5-second operation options instead of slow
            # CDXML module imports (NetAdapter, PnpDevice, NetTCPIP).
            $session = CimCmdlets\New-CimSession -ErrorAction Stop
            $operationTimeout = [TimeSpan]::FromSeconds(5)
            $queryOptions = [Microsoft.Management.Infrastructure.Options.CimOperationOptions]::new()
            $queryOptions.Timeout = $operationTimeout
            $adapterOptions = [Microsoft.Management.Infrastructure.Options.CimOperationOptions]::new()
            $adapterOptions.Timeout = $operationTimeout
            $adapterOptions.SetCustomOption('IncludeHidden', $true, $false)

            $Provider = @{
                GetAdapters = {
                    $session.EnumerateInstances('root/StandardCimv2', 'MSFT_NetAdapter', $adapterOptions)
                }
                GetPresentPnpDevices = {
                    $session.QueryInstances(
                        'root/cimv2',
                        'WQL',
                        'SELECT DeviceID FROM Win32_PnPEntity WHERE Present=TRUE',
                        $queryOptions
                    )
                }
                GetPnpDeviceParent = {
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
                        if ($null -eq $methodResult -or $null -eq $methodResult.ReturnValue -or
                            [uint32]$methodResult.ReturnValue.Value -ne 0) {
                            throw "Win32_PnPEntity.GetDeviceProperties failed for '$DeviceId'."
                        }
                        $deviceProps = @($methodResult.OutParameters['deviceProperties'].Value)
                        if ($deviceProps.Count -eq 0 -or $null -eq $deviceProps[0]) { return $null }
                        $dataProp = $deviceProps[0].CimInstanceProperties['Data']
                        if ($null -eq $dataProp -or $null -eq $dataProp.Value) { return $null }
                        [string]$dataProp.Value
                    }
                    finally {
                        if ($null -ne $methodResult) { $methodResult.Dispose() }
                        if ($null -ne $methodParams) { $methodParams.Dispose() }
                        if ($null -ne $entity) { $entity.Dispose() }
                    }
                }
                GetIpAddresses = {
                    param([int]$InterfaceIndex)
                    $session.QueryInstances(
                        'root/StandardCimv2',
                        'WQL',
                        "SELECT IPAddress, AddressState FROM MSFT_NetIPAddress WHERE InterfaceIndex=$InterfaceIndex AND Store=1",
                        $queryOptions
                    )
                }
                GetNeighbors = {
                    param([int]$InterfaceIndex)
                    $session.QueryInstances(
                        'root/StandardCimv2',
                        'WQL',
                        "SELECT IPAddress, LinkLayerAddress, State, AddressFamily FROM MSFT_NetNeighbor WHERE InterfaceIndex=$InterfaceIndex",
                        $queryOptions
                    )
                }
            }
        }

        $interfaces = [Collections.Generic.List[object]]::new()
        $candidates = @(& $Provider.GetAdapters | Where-Object {
            $pnpId = [string]$_.PnPDeviceID
            $pnpId.StartsWith('USB4\', [StringComparison]::OrdinalIgnoreCase) -and
            $pnpId.IndexOf('PROT_USB4NET', [StringComparison]::OrdinalIgnoreCase) -ge 0
        })
        if ($candidates.Count -gt 64) { throw 'USB4 inventory exceeds the 64-interface bound.' }

        $presentIds = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
        if ($candidates.Count -gt 0) {
            # Provider failure must not masquerade as a successful empty/undocked report.
            $presentDevices = @(& $Provider.GetPresentPnpDevices)
            if ($presentDevices.Count -gt 16384) { throw 'Present-device inventory exceeds its bound.' }
            foreach ($device in $presentDevices) {
                $deviceId = [string]$device.DeviceID
                if (-not [string]::IsNullOrEmpty($deviceId)) {
                    [void]$presentIds.Add($deviceId)
                }
            }
        }

        foreach ($adapter in $candidates) {
            $pnp = [string]$adapter.PnPDeviceID
            if (-not $presentIds.Contains($pnp)) { continue }

            $ancestry = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
            $cursor = $pnp
            $root = $null
            for ($depth = 0; $cursor -and $depth -lt 16; $depth++) {
                if (-not $ancestry.Add($cursor)) { throw 'USB4 PnP ancestry contains a cycle.' }
                if ($cursor.StartsWith('USB4\ROOT_DEVICE_ROUTER', [StringComparison]::OrdinalIgnoreCase)) {
                    if ($presentIds.Contains($cursor)) { $root = $cursor }
                    break
                }
                $cursor = [string](& $Provider.GetPnpDeviceParent $cursor)
            }

            $index = [int]$adapter.InterfaceIndex
            # CIM QueryInstances returns an empty sequence for addressless or neighborless
            # adapters, while real provider/session failures propagate directly.
            $addresses = @(& $Provider.GetIpAddresses $index |
                Where-Object { [int]$_.AddressState -eq 4 } |
                ForEach-Object { [string]$_.IPAddress })
            $rawNeighbors = @(& $Provider.GetNeighbors $index)

            # Windows keeps a Permanent entry for every joined multicast group and an Unreachable
            # entry for every failed probe on the interface: a real USB4 link held 65 raw rows and
            # 2 usable ones (dtm-p1gen9, 2026-11-21). Bound the raw provider result generously,
            # then apply the 64-row contract to the unicast evidence the planner actually receives.
            if ($rawNeighbors.Count -gt 4096) { throw 'USB4 raw neighbor-cache inventory exceeds its bound.' }
            $neighbors = @($rawNeighbors | Where-Object {
                $macText = ([string]$_.LinkLayerAddress).Replace('-', '').Replace(':', '')
                [int]$_.State -in @(2, 3, 4, 5, 6) -and
                $macText -match '^[0-9a-fA-F]{12}$' -and $macText -ne '000000000000' -and
                (([Convert]::ToInt32($macText.Substring(0, 2), 16) -band 1) -eq 0)
            })
            if ($neighbors.Count -gt 64 -or $addresses.Count -gt 64) { throw 'USB4 address/neighbor inventory exceeds its bound.' }

            $interfaces.Add([ordered]@{
                interface_guid = ([guid]$adapter.InterfaceGuid).ToString()
                mac = (Format-Usb4MacAddress -Adapter $adapter)
                pnp_instance_id = $pnp
                root_router_id = $root
                interface_index = $index
                interface_alias = [string]$adapter.Name
                up = ([int]$adapter.InterfaceOperationalStatus -eq 1 -and [int]$adapter.InterfaceAdminStatus -eq 1)
                addresses = $addresses
                neighbors = @($neighbors | ForEach-Object { [ordered]@{ address = [string]$_.IPAddress; mac = [string]$_.LinkLayerAddress } })
            })
        }

        if ($interfaces.Count -gt 0) {
            # Re-read adapter identity after collecting addresses/neighbors to fail closed on
            # mid-collection hotplug or Windows interface-index churn (IndexChanged races).
            $confirmAdapters = @(& $Provider.GetAdapters | Where-Object {
                $pnpId = [string]$_.PnPDeviceID
                $pnpId.StartsWith('USB4\', [StringComparison]::OrdinalIgnoreCase) -and
                $pnpId.IndexOf('PROT_USB4NET', [StringComparison]::OrdinalIgnoreCase) -ge 0
            })
            $confirmByGuid = @{}
            foreach ($post in $confirmAdapters) {
                $postGuid = ([guid]$post.InterfaceGuid).ToString()
                if (-not $confirmByGuid.ContainsKey($postGuid)) {
                    $confirmByGuid[$postGuid] = [Collections.Generic.List[object]]::new()
                }
                $confirmByGuid[$postGuid].Add($post)
            }
            foreach ($iface in $interfaces) {
                $guid = [string]$iface.interface_guid
                if (-not $confirmByGuid.ContainsKey($guid)) {
                    throw "USB4 adapter '$guid' disappeared mid-collection (hotplug drift)."
                }
                $guidMatches = @($confirmByGuid[$guid])
                if ($guidMatches.Count -gt 1) {
                    # Ignore non-present phantom registry entries sharing a GUID with a present adapter.
                    $presentMatches = @($guidMatches | Where-Object { $presentIds.Contains([string]$_.PnPDeviceID) })
                    if ($presentMatches.Count -eq 1) {
                        $post = $presentMatches[0]
                    }
                    elseif ($presentMatches.Count -gt 1) {
                        throw "Duplicate USB4 adapter GUID '$guid' detected during confirmation read."
                    }
                    else {
                        throw "USB4 adapter '$guid' disappeared mid-collection (hotplug drift)."
                    }
                }
                else {
                    $post = $guidMatches[0]
                }
                $drifted = [Collections.Generic.List[string]]::new()
                if ([int]$post.InterfaceIndex -ne [int]$iface.interface_index) { $drifted.Add('interface_index') }
                if (-not [string]::Equals([string]$post.PnPDeviceID, [string]$iface.pnp_instance_id, [StringComparison]::OrdinalIgnoreCase)) { $drifted.Add('pnp_instance_id') }
                $postMac = Format-Usb4MacAddress -Adapter $post
                if (-not [string]::Equals($postMac, [string]$iface.mac, [StringComparison]::OrdinalIgnoreCase)) { $drifted.Add('mac') }
                $postUp = ([int]$post.InterfaceOperationalStatus -eq 1 -and [int]$post.InterfaceAdminStatus -eq 1)
                if ($postUp -ne [bool]$iface.up) { $drifted.Add('up') }
                if ($drifted.Count -gt 0) {
                    throw "USB4 adapter '$guid' changed mid-collection ($($drifted -join ', ')); retry observation."
                }
            }
        }

        [ordered]@{
            observed_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
            host = [Environment]::MachineName.ToLowerInvariant()
            source = $ObservationSource
            interfaces = $interfaces.ToArray()
            reference_applications = @()
        }
    }
    finally {
        if ($ownsProvider) {
            if ($null -ne $adapterOptions) { $adapterOptions.Dispose() }
            if ($null -ne $queryOptions) { $queryOptions.Dispose() }
            if ($null -ne $session) { $session.Dispose() }
        }
        elseif ($null -ne $Provider -and $Provider.ContainsKey('Dispose') -and $null -ne $Provider.Dispose) {
            & $Provider.Dispose
        }
    }
}
[ordered]@{ schema = 'pcai.usb4-fabric-observation/v1'; ttl_seconds = $TtlSeconds;
    hosts = @((Get-Usb4FabricHost -ObservationSource $Source)) } | ConvertTo-Json -Depth 12 -Compress
