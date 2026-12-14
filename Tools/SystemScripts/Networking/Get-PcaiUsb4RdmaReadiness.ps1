#Requires -Version 7.2

<#
.SYNOPSIS
Inspect a Windows USB4 NetworkDirect preview host and an optional direct link.
.DESCRIPTION
Reports Windows build and enrollment hints, Secure Boot, the preview feature
flag, host-level USB4 RDMA device interfaces and the selected path to one peer.
It recognizes Microsoft's documented launch build. Supply PublishedBuild to
pin a later published build for a lab pair.
This command does not change firmware, registry, BCD, provider or network state,
run nd tools, or establish that the peer has the same build or working RDMA.
See docs/usb4/rdma-preview.md.
.EXAMPLE
./Get-PcaiUsb4RdmaReadiness.ps1
.EXAMPLE
./Get-PcaiUsb4RdmaReadiness.ps1 -PlanPath ./fresh-route-plan.json -PeerHost dtm-super-nuc
#>
[CmdletBinding(DefaultParameterSetName = 'Inventory')]
param(
    [Parameter(Mandatory, ParameterSetName = 'DirectLink')][string]$PlanPath,
    [Parameter(Mandatory, ParameterSetName = 'DirectLink')][string]$PeerHost,
    [ValidatePattern('^[0-9]{5}\.[0-9]{1,6}$')][string]$PublishedBuild,
    [Alias('h')][switch]$Help,
    [Parameter(ValueFromRemainingArguments, DontShow)][string[]]$RemainingArguments = @()
)

function ConvertFrom-PcaiRdmaPlanTime {
    param($Value)
    if ($Value -is [DateTimeOffset]) { return $Value }
    if ($Value -is [DateTime] -and $Value.Kind -ne [DateTimeKind]::Unspecified) { return [DateTimeOffset]$Value }
    $parsed = [DateTimeOffset]::MinValue
    if ($Value -is [string] -and $Value -match '(?:Z|[+-][0-9]{2}:[0-9]{2})$' -and
        [DateTimeOffset]::TryParse($Value, [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::None, [ref]$parsed)) {
        return $parsed
    }
}

function Get-PcaiUsb4RdmaDirectPair {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][System.Collections.IDictionary]$Plan,
        [Parameter(Mandatory)][string]$LocalHost,
        [Parameter(Mandatory)][string]$PeerHost,
        [DateTimeOffset]$Now = [DateTimeOffset]::UtcNow
    )

    $evaluated = ConvertFrom-PcaiRdmaPlanTime $Plan['evaluated_at_utc']
    $expires = ConvertFrom-PcaiRdmaPlanTime $Plan['expires_at_utc']
    if ($Plan['schema'] -cne 'pcai.usb4-route-plan/v1' -or -not $evaluated -or -not $expires -or
        $evaluated -gt $Now -or $expires -le $Now -or ($expires - $evaluated).TotalSeconds -gt 300) {
        throw 'A current pcai.usb4-route-plan/v1 with valid observation times is required.'
    }
    if ($LocalHost -eq $PeerHost) { throw 'A different directly connected peer is required.' }
    $paths = @($Plan['paths'] | Where-Object { $_.from -eq $LocalHost -and $_.to -eq $PeerHost })
    if ($paths.Count -ne 1 -or $paths[0].status -cne 'Direct' -or @($paths[0].hops).Count -ne 2 -or
        $paths[0].hops[0] -ne $LocalHost -or $paths[0].hops[1] -ne $PeerHost) {
        throw 'The route plan must name a single direct path to the requested peer.'
    }
    $edges = @($Plan['edges'] | Where-Object { $LocalHost -in $_.endpoints.host -and $PeerHost -in $_.endpoints.host })
    if ($edges.Count -ne 1 -or @($edges[0].endpoints).Count -ne 2) {
        throw 'The direct path must have one unambiguous physical edge with exactly two endpoints.'
    }
    $local = $edges[0].endpoints | Where-Object host -eq $LocalHost
    $peer = $edges[0].endpoints | Where-Object host -eq $PeerHost
    $addresses = @($local.ipv4_address, $peer.ipv4_address)
    $ips = foreach ($address in $addresses) {
        $ip = $null
        if (-not [Net.IPAddress]::TryParse([string]$address, [ref]$ip) -or
            $ip.AddressFamily -ne [Net.Sockets.AddressFamily]::InterNetwork -or
            $ip.ToString() -cne $address -or $address.StartsWith('169.254.') -or [Net.IPAddress]::IsLoopback($ip)) {
            throw 'The direct edge requires canonical, non-link-local IPv4 addresses.'
        }
        $ip.GetAddressBytes() -join '.'
    }
    $netPrefix = $ips[0] -replace '\.[0-9]+$', ''
    $first = [int]($ips[0].Split('.')[-1])
    $second = [int]($ips[1].Split('.')[-1])
    $subnet = "$netPrefix.$($first -band 252)/30"
    if ($ips[1] -notlike "$netPrefix.*" -or ($first -band 252) -ne ($second -band 252) -or
        ($first -band 3) -notin 1,2 -or ($second -band 3) -notin 1,2 -or $first -eq $second -or
        $subnet -cne $edges[0].subnet -or $peer.ipv4_address -cne $paths[0].destination_ipv4) {
        throw 'The plan must give the direct link two distinct usable addresses in its /30.'
    }
    $interfaceGuid = [guid]::Empty
    $interfaceIndex = 0
    $mac = ([string]$local.mac) -replace '[:-]', ''
    if (-not [guid]::TryParse([string]$local.interface_guid, [ref]$interfaceGuid) -or $interfaceGuid -eq [guid]::Empty -or
        -not [int]::TryParse([string]$local.interface_index, [ref]$interfaceIndex) -or $interfaceIndex -le 0 -or
        $mac -notmatch '^[0-9A-Fa-f]{12}$') {
        throw 'The local edge endpoint lacks a usable USB4 interface identity.'
    }
    [pscustomobject]@{
        PeerHost = $PeerHost; SourceAddress = $ips[0]; PeerAddress = $ips[1]; Subnet = $subnet
        InterfaceGuid = $interfaceGuid; InterfaceIndex = $interfaceIndex; Mac = $mac
        ExpiresAtUtc = $expires.UtcDateTime.ToString('o')
    }
}

function Test-PcaiUsb4RdmaDirectRoute {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]$Pair,
        [AllowEmptyCollection()][object[]]$Adapter = @(),
        [AllowEmptyCollection()][object[]]$RouteSelection = @()
    )
    $live = @($Adapter | Where-Object InterfaceIndex -eq $Pair.InterfaceIndex)
    $address = @($RouteSelection | Where-Object { $_.PSObject.Properties['IPAddress'] })
    $route = @($RouteSelection | Where-Object { $_.PSObject.Properties['NextHop'] })
    if ($live.Count -ne 1 -or $address.Count -ne 1 -or $route.Count -ne 1) { return $false }
    $nic = $live[0]
    $source = $address[0]
    $egress = $route[0]
    $nicGuid = [guid]::Empty
    return ([guid]::TryParse([string]$nic.InterfaceGuid, [ref]$nicGuid) -and $nicGuid -eq $Pair.InterfaceGuid -and
        ($nic.MacAddress -replace '[:-]', '') -eq $Pair.Mac -and $nic.Status -eq 'Up' -and
        $nic.PnPDeviceID -match '^USB4\\[^\\]+&PROT_USB4NET\\' -and
        $source.IPAddress -eq $Pair.SourceAddress -and $source.InterfaceIndex -eq $Pair.InterfaceIndex -and
        $source.PrefixLength -eq 30 -and $source.PrefixOrigin -eq 'Manual' -and $source.AddressState -eq 'Preferred' -and
        $egress.InterfaceIndex -eq $Pair.InterfaceIndex -and $egress.NextHop -eq '0.0.0.0' -and
        $egress.DestinationPrefix -eq $Pair.Subnet)
}

function Get-PcaiUsb4RdmaPublishedFloor {
    # Microsoft USB team's December 4, 2026 setup guide for Experimental (Future Platforms).
    [version]'29716.1001'
}

function Get-PcaiUsb4RdmaBlocker {
    [CmdletBinding()]
    param([string]$Build, [string]$PublishedBuild, [string]$SecureBoot, [bool]$FeatureEnabled, [string]$RouteStatus)
    $version = $null
    if ($Build -notmatch '^[0-9]{5}\.[0-9]{1,6}$' -or -not [version]::TryParse($Build, [ref]$version)) {
        'BuildUnknown'
    } elseif ($version -lt (Get-PcaiUsb4RdmaPublishedFloor)) {
        'BelowPublishedBuild'
    } elseif (-not $PublishedBuild -and $version -ne (Get-PcaiUsb4RdmaPublishedFloor)) {
        'PublishedBuildRequired'
    } elseif ($PublishedBuild -and $PublishedBuild -ne $Build) {
        'BuildMismatch'
    }
    if ($SecureBoot -eq 'Enabled') { 'SecureBootEnabled' }
    elseif ($SecureBoot -ne 'Disabled') { 'SecureBootUnknown' }
    if (-not $FeatureEnabled) { 'InterDomainRdmaDisabledOrUnknown' }
    if ($RouteStatus -ne 'Matched') { 'DirectRouteNotMatched' }
}

function New-PcaiUsb4RdmaConfigManagerOperations {
    if (-not ('Pcai.Usb4RdmaPreflightNative' -as [type])) {
        Add-Type -ErrorAction Stop -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

namespace Pcai
{
    public static class Usb4RdmaPreflightNative
    {
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        [DllImport("cfgmgr32.dll", EntryPoint = "CM_Get_Device_Interface_List_SizeW", ExactSpelling = true)]
        public static extern uint GetListSize(out uint length, ref Guid classGuid, IntPtr deviceId, uint flags);

        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        [DllImport("cfgmgr32.dll", EntryPoint = "CM_Get_Device_Interface_ListW", ExactSpelling = true)]
        public static extern uint GetList(ref Guid classGuid, IntPtr deviceId,
            [Out, MarshalAs(UnmanagedType.LPArray, SizeParamIndex = 3, ArraySubType = UnmanagedType.U2)] ushort[] buffer,
            uint length, uint flags);
    }
}
'@
    }
    @{
        Size = {
            param([guid]$ClassGuid)
            [uint32]$length = 0
            # CM_GET_DEVICE_INTERFACE_LIST_PRESENT is zero.
            $code = [Pcai.Usb4RdmaPreflightNative]::GetListSize([ref]$length, [ref]$ClassGuid, [IntPtr]::Zero, 0)
            @{ Result = $code; Length = $length }
        }
        Read = {
            param([guid]$ClassGuid, [uint32]$Length)
            $buffer = [uint16[]]::new($Length)
            $code = [Pcai.Usb4RdmaPreflightNative]::GetList([ref]$ClassGuid, [IntPtr]::Zero, $buffer, $Length, 0)
            @{ Result = $code; Buffer = [char[]]$buffer }
        }
    }
}

function Get-PcaiUsb4RdmaDeviceInterfaces {
    param([hashtable]$Operations)
    # Microsoft's USB4 NetworkDirect provider enumerates this interface class.
    $classGuid = [guid]'f2e7ce00-5bd5-4e0c-b4a0-4a2d3fcce7a3'
    $report = [ordered]@{ state = 'Unavailable'; scope = 'Host'; classGuid = $classGuid.ToString('D')
        count = $null; probe = 'Initialize'; nativeResult = $null }
    if (-not $Operations -and -not $IsWindows) {
        $report.state = 'NotCollected'
        return [pscustomobject]$report
    }
    try {
        if (-not $Operations) { $Operations = New-PcaiUsb4RdmaConfigManagerOperations }
        for ($attempt = 0; $attempt -lt 3; $attempt++) {
            $report.probe = 'Size'; $report.nativeResult = $null
            $size = & $Operations.Size $classGuid
            if ($size.Result -isnot [uint32]) { break }
            $report.nativeResult = $size.Result
            if ($size.Result -ne 0 -or $size.Length -isnot [uint32] -or
                $size.Length -lt 1 -or $size.Length -gt 65536) { break }
            $report.probe = 'Read'; $report.nativeResult = $null
            $read = & $Operations.Read $classGuid $size.Length
            if ($read.Result -isnot [uint32]) { break }
            $report.nativeResult = $read.Result
            if ($read.Result -eq 0x1a) { continue } # CR_BUFFER_SMALL when the device list grows.
            if ($read.Result -ne 0) { break }

            $report.probe = 'Decode'
            if ($read.Buffer -isnot [char[]] -or $read.Buffer.Length -ne $size.Length) { break }
            $buffer = [string]::new($read.Buffer)
            if ($buffer -ceq "`0") { $count = 0 }
            else {
                $terminator = $buffer.IndexOf("`0`0", [StringComparison]::Ordinal)
                if ($terminator -lt 0 -or $buffer.Substring($terminator + 2).Trim([char]0).Length -ne 0) { break }
                $paths = if ($terminator -eq 0) { @() } else { $buffer.Substring(0, $terminator).Split([char]0) }
                $unique = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
                foreach ($path in $paths) {
                    if (-not $path -or $path -match '[\x00-\x1f\x7f]' -or -not $unique.Add($path)) {
                        return [pscustomobject]$report
                    }
                }
                $count = $unique.Count
            }
            $report.count = $count
            $report.state = if ($count) { 'Present' } else { 'Absent' }
            $report.probe = 'Complete'
            break
        }
    } catch { return [pscustomobject]$report }
    [pscustomobject]$report
}

if ($MyInvocation.InvocationName -eq '.') { return }
if ($Help -or '--help' -in $RemainingArguments) { Get-Help $PSCommandPath -Detailed; return }
if ($RemainingArguments.Count -gt 0) { throw "Unexpected arguments: $($RemainingArguments -join ' ')" }
$hostName = ([Net.Dns]::GetHostName() -split '\.')[0].ToLowerInvariant()
$report = [ordered]@{
    schema = 'pcai.usb4-networkdirect-preflight/v1'
    host = $hostName
    observedAtUtc = [DateTimeOffset]::UtcNow.ToString('o')
    state = 'UnsupportedPlatform'
    qualification = 'PreflightOnly'
    authenticated = $false
    rdmaVerified = $false
    rdmaDeviceInterfaces = Get-PcaiUsb4RdmaDeviceInterfaces
}
if (-not $IsWindows) { [pscustomobject]$report; return }

$os = Get-ItemProperty -LiteralPath 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion' -ErrorAction Stop
$report.edition = $os.EditionID
$report.displayVersion = $os.DisplayVersion
$report.build = "$($os.CurrentBuild).$($os.UBR)"
$report.insiderBranchHint = try {
    Get-ItemPropertyValue -LiteralPath 'HKLM:\SOFTWARE\Microsoft\WindowsSelfHost\Applicability' -Name BranchName -ErrorAction Stop
} catch { $null }
$report.minimumPublishedBuild = (Get-PcaiUsb4RdmaPublishedFloor).ToString()
$report.publishedBuild = $PublishedBuild
$report.secureBoot = try { if (Confirm-SecureBootUEFI -ErrorAction Stop) { 'Enabled' } else { 'Disabled' } } catch { 'Unknown' }
$report.interDomainRdmaEnabled = try {
    $flag = Get-ItemPropertyValue -LiteralPath 'HKLM:\SYSTEM\CurrentControlSet\Services\Usb4HostRouter\Parameters' -Name EnableInterDomainRdma -ErrorAction Stop
    $flag -is [int] -and $flag -eq 1
} catch { $false }
$report.routeStatus = 'NotRequested'
if ($PSCmdlet.ParameterSetName -eq 'DirectLink') {
    try {
        $fullPath = [IO.Path]::GetFullPath($PlanPath, (Get-Location).ProviderPath)
        if ($fullPath -notmatch '^[A-Za-z]:\\' -or [IO.DriveInfo]::new($fullPath.Substring(0, 3)).DriveType -ne 'Fixed') {
            throw 'The route plan must be on a fixed local drive.'
        }
        $drive = [IO.Path]::GetPathRoot($fullPath)
        $cursor = $drive
        foreach ($component in $fullPath.Substring($drive.Length).Split('\')) {
            $cursor = Join-Path $cursor $component
            if ([IO.File]::GetAttributes($cursor).HasFlag([IO.FileAttributes]::ReparsePoint)) {
                throw 'The route plan path cannot traverse a reparse point.'
            }
        }
        $stream = [IO.File]::Open($fullPath, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
        try {
            if ($stream.Length -gt 1MB) { throw 'The route plan must be a local file of at most 1 MiB.' }
            $reader = [IO.StreamReader]::new($stream)
            $plan = $reader.ReadToEnd() | ConvertFrom-Json -AsHashtable -ErrorAction Stop
        } finally { $stream.Dispose() }
        $report.directPair = Get-PcaiUsb4RdmaDirectPair -Plan $plan -LocalHost $hostName -PeerHost $PeerHost
        $adapters = @(Get-NetAdapter -InterfaceIndex $report.directPair.InterfaceIndex -ErrorAction Stop)
        $selection = @(Find-NetRoute -RemoteIPAddress $report.directPair.PeerAddress -ErrorAction Stop)
        $report.routeStatus = if (Test-PcaiUsb4RdmaDirectRoute -Pair $report.directPair -Adapter $adapters -RouteSelection $selection) { 'Matched' } else { 'Mismatch' }
    } catch {
        $report.routeStatus = 'Rejected'
        $report.routeError = $_.Exception.Message
    }
}
$report.blockers = @(Get-PcaiUsb4RdmaBlocker -Build $report.build -PublishedBuild $PublishedBuild -SecureBoot $report.secureBoot -FeatureEnabled $report.interDomainRdmaEnabled -RouteStatus $report.routeStatus)
$report.state = if ($report.blockers.Count) { 'BlockedPrerequisite' } else { 'OperatorReviewRequired' }
[pscustomobject]$report
