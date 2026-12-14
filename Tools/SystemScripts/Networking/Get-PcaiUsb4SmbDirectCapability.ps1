#Requires -Version 7.2

<#
.SYNOPSIS
Report whether Windows exposes SMB Direct (RDMA) on this host's USB4 P2P network adapters.
.DESCRIPTION
Read-only. Lists each USB4 or Thunderbolt network adapter with its link rate, MTU and driver, and
joins it to Get-NetAdapterRdma and Get-SmbClientNetworkInterface. State per adapter and overall:
NoUsb4Adapter, NotRdmaCapable, RdmaPresentNotUsable or SmbDirectCandidate.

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
    [CmdletBinding()]
    param(
        [object[]]$Adapter = @(),
        [object[]]$Rdma = @(),
        [object[]]$SmbInterface = @(),
        [string]$NetworkDirect = 'Unknown',
        [string]$SmbDirectFeature = 'Unknown'
    )
    $rows = foreach ($a in @($Adapter | Where-Object { $_.InterfaceDescription -match 'USB4|Thunderbolt' })) {
        $rdmaRow = @($Rdma | Where-Object { $_.Name -eq $a.Name -or $_.InterfaceDescription -eq $a.InterfaceDescription }) | Select-Object -First 1
        $smbRow = @($SmbInterface | Where-Object { $_.InterfaceIndex -eq $a.InterfaceIndex }) | Select-Object -First 1
        $rdmaEnabled = if ($rdmaRow) { [bool]$rdmaRow.Enabled } else { $null }
        $smbCapable = if ($smbRow) { [bool]$smbRow.RdmaCapable } else { $null }
        $state = if (-not $rdmaRow -and -not $smbCapable) { 'NotRdmaCapable' }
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
    $rows = @($rows)
    $overall = if ($rows.Count -eq 0) { 'NoUsb4Adapter' }
    elseif ($rows.state -contains 'SmbDirectCandidate') { 'SmbDirectCandidate' }
    elseif ($rows.state -contains 'RdmaPresentNotUsable') { 'RdmaPresentNotUsable' }
    else { 'NotRdmaCapable' }
    [pscustomobject][ordered]@{
        schema = 'pcai.usb4-smbdirect-capability/v1'
        scope = 'SmbDirectOnly'
        networkDirectPreview = 'NotAssessed'
        state = $overall
        networkDirectGlobal = $NetworkDirect
        smbDirectFeature = $SmbDirectFeature
        adapters = $rows
    }
}

if ($MyInvocation.InvocationName -eq '.') { return }
if ($Help -or '--help' -in $RemainingArguments) { Get-Help $PSCommandPath -Detailed; return }
if ($RemainingArguments.Count -gt 0) { throw "Unexpected arguments: $($RemainingArguments -join ' ')" }
if (-not $IsWindows) {
    [pscustomobject][ordered]@{ schema = 'pcai.usb4-smbdirect-capability/v1'; state = 'UnsupportedPlatform' }
    return
}
$adapters = @(Get-NetAdapter -IncludeHidden -ErrorAction SilentlyContinue)
$rdma = @(Get-NetAdapterRdma -ErrorAction SilentlyContinue)
$smb = @(Get-SmbClientNetworkInterface -ErrorAction SilentlyContinue)
$nd = try { [string](Get-NetOffloadGlobalSetting -ErrorAction Stop).NetworkDirect } catch { 'Unknown' }
$feature = try { [string](Get-WindowsOptionalFeature -Online -FeatureName SmbDirect -ErrorAction Stop).State } catch { 'Unknown' }
Get-PcaiUsb4SmbDirectAssessment -Adapter $adapters -Rdma $rdma -SmbInterface $smb -NetworkDirect $nd -SmbDirectFeature $feature
