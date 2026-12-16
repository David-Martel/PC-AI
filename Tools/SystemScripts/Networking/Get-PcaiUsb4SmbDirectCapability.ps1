#Requires -Version 7.2

<#
.SYNOPSIS
Report whether Windows exposes SMB Direct (RDMA) on this host's USB4 P2P network adapters.
.DESCRIPTION
Read-only. Lists each USB4 or Thunderbolt network adapter with its link rate, MTU and driver, and
joins it to Get-NetAdapterRdma and Get-SmbClientNetworkInterface. State per adapter and overall:
NoUsb4Adapter, NotRdmaCapable, RdmaPresentNotUsable, SmbDirectCandidate or ProbeFailed.

A query that fails (a CIM or provider error, a stopped service, missing rights) is never read as a
negative result. The failure is listed under probeErrors, and an adapter whose answer depends on the
failed query is reported as ProbeFailed. A measured negative from the surviving query still stands,
because SMB Direct needs both RDMA and SMB to agree. If the adapter query itself fails, the overall
state is ProbeFailed and no adapter is listed.

This is the SMB Direct view only. Microsoft's RDMA over USB4 developer preview uses NetworkDirect
through a separate provider and a different channel and build, so it is not assessed here; run
Get-PcaiUsb4RdmaReadiness.ps1 for that. A host can fail this check and pass that one. The report
carries no MAC or IP address. It changes no feature, adapter, registry or SMB setting.
See docs/usb4/throughput-and-rdma-assessment.md.
.EXAMPLE
./Get-PcaiUsb4SmbDirectCapability.ps1
#>
[CmdletBinding()]
param(
    [Alias('h')][switch]$Help,
    [Parameter(ValueFromRemainingArguments, DontShow)][string[]]$RemainingArguments = @()
)

function Get-PcaiUsb4SmbDirectAssessment {
    <#
    .SYNOPSIS
    Classify USB4 adapters from already-collected inventories. Pure; it runs no query.
    .PARAMETER ProbeError
    Query failures recorded by the caller, as objects with Query ('Adapter', 'Rdma' or 'SmbInterface') and
    Message. An inventory named here is unknown, not empty.
    #>
    [CmdletBinding()]
    param(
        [object[]]$Adapter = @(),
        [object[]]$Rdma = @(),
        [object[]]$SmbInterface = @(),
        [string]$NetworkDirect = 'Unknown',
        [string]$SmbDirectFeature = 'Unknown',
        [object[]]$ProbeError = @()
    )
    $failed = @($ProbeError | ForEach-Object { [string]$_.Query })
    $adapterFailed = 'Adapter' -in $failed
    $rdmaFailed = 'Rdma' -in $failed
    $smbFailed = 'SmbInterface' -in $failed

    $rows = if ($adapterFailed) { @() } else {
        foreach ($a in @($Adapter | Where-Object { $_.InterfaceDescription -match 'USB4|Thunderbolt' })) {
            $rdmaRow = @($Rdma | Where-Object { $_.Name -eq $a.Name -or $_.InterfaceDescription -eq $a.InterfaceDescription }) | Select-Object -First 1
            $smbRow = @($SmbInterface | Where-Object { $_.InterfaceIndex -eq $a.InterfaceIndex }) | Select-Object -First 1
            $rdmaEnabled = if ($rdmaRow) { [bool]$rdmaRow.Enabled } else { $null }
            $smbCapable = if ($smbRow) { [bool]$smbRow.RdmaCapable } else { $null }
            $state = if ($rdmaFailed -and $smbFailed) { 'ProbeFailed' }
            elseif ($rdmaFailed) {
                # A measured SMB row can still rule SMB Direct out; a missing row is unknown, and nothing here rules it in.
                if ($smbRow -and -not $smbCapable) { 'NotRdmaCapable' } else { 'ProbeFailed' }
            }
            elseif ($smbFailed) {
                # An RDMA inventory with no row, or a disabled row, rules SMB Direct out on its own.
                if (-not $rdmaRow) { 'NotRdmaCapable' }
                elseif (-not $rdmaEnabled) { 'RdmaPresentNotUsable' }
                else { 'ProbeFailed' }
            }
            elseif (-not $rdmaRow -and -not $smbCapable) { 'NotRdmaCapable' }
            elseif ($rdmaEnabled -and $smbCapable) { 'SmbDirectCandidate' }
            else { 'RdmaPresentNotUsable' }
            [pscustomobject][ordered]@{
                name = $a.Name
                interfaceIndex = $a.InterfaceIndex
                description = $a.InterfaceDescription
                status = [string]$a.Status
                linkSpeed = [string]$a.LinkSpeed
                mtu = $a.MtuSize
                driverVersion = [string]$a.DriverVersion
                rdmaEnabled = $rdmaEnabled
                smbRdmaCapable = $smbCapable
                state = $state
            }
        }
    }
    $rows = @($rows)
    # An unknown adapter state outranks a measured negative elsewhere: the unknown one could be the candidate.
    $overall = if ($adapterFailed) { 'ProbeFailed' }
    elseif ($rows.Count -eq 0) { 'NoUsb4Adapter' }
    elseif ($rows.state -contains 'SmbDirectCandidate') { 'SmbDirectCandidate' }
    elseif ($rows.state -contains 'ProbeFailed') { 'ProbeFailed' }
    elseif ($rows.state -contains 'RdmaPresentNotUsable') { 'RdmaPresentNotUsable' }
    else { 'NotRdmaCapable' }
    [pscustomobject][ordered]@{
        schema = 'pcai.usb4-smbdirect-capability/v1'
        scope = 'SmbDirectOnly'
        networkDirectPreview = 'NotAssessed'
        state = $overall
        networkDirectGlobal = $NetworkDirect
        smbDirectFeature = $SmbDirectFeature
        probeErrors = @($ProbeError | ForEach-Object { [pscustomobject][ordered]@{ query = [string]$_.Query; message = [string]$_.Message } })
        adapters = $rows
    }
}

function Invoke-PcaiUsb4Probe {
    # Run one inventory query so a failure is kept as evidence instead of becoming an empty list.
    [CmdletBinding()]
    param([string]$Query, [scriptblock]$Script)
    try {
        [pscustomobject]@{ Query = $Query; Items = @(& $Script); Error = $null }
    } catch {
        $text = [string]$_.Exception.Message
        if ($text.Length -gt 200) { $text = $text.Substring(0, 200) }
        [pscustomobject]@{ Query = $Query; Items = @(); Error = [pscustomobject]@{ Query = $Query; Message = "$($_.Exception.GetType().Name): $text" } }
    }
}

if ($MyInvocation.InvocationName -eq '.') { return }
if ($Help -or '--help' -in $RemainingArguments) { Get-Help $PSCommandPath -Detailed; return }
if ($RemainingArguments.Count -gt 0) { throw "Unexpected arguments: $($RemainingArguments -join ' ')" }
if (-not $IsWindows) {
    [pscustomobject][ordered]@{ schema = 'pcai.usb4-smbdirect-capability/v1'; state = 'UnsupportedPlatform' }
    return
}
$probes = @(
    Invoke-PcaiUsb4Probe -Query 'Adapter' -Script { Get-NetAdapter -IncludeHidden -ErrorAction Stop }
    Invoke-PcaiUsb4Probe -Query 'Rdma' -Script { Get-NetAdapterRdma -ErrorAction Stop }
    Invoke-PcaiUsb4Probe -Query 'SmbInterface' -Script { Get-SmbClientNetworkInterface -ErrorAction Stop }
)
$nd = try { [string](Get-NetOffloadGlobalSetting -ErrorAction Stop).NetworkDirect } catch { 'Unknown' }
$feature = try { [string](Get-WindowsOptionalFeature -Online -FeatureName SmbDirect -ErrorAction Stop).State } catch { 'Unknown' }
Get-PcaiUsb4SmbDirectAssessment `
    -Adapter @($probes[0].Items) -Rdma @($probes[1].Items) -SmbInterface @($probes[2].Items) `
    -NetworkDirect $nd -SmbDirectFeature $feature `
    -ProbeError @($probes | Where-Object Error | ForEach-Object Error)
