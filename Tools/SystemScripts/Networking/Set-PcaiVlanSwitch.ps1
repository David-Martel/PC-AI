#Requires -Version 7.0
#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Puts a network adapter on a tagged VLAN through a Hyper-V switch. Safe to run again.
.DESCRIPTION
    Some drivers handle a VLAN tag badly. With the tag set in a Realtek USB 10GbE driver, pings stalled for up to a
    second and WSL in NAT mode lost every network behind the adapter. A Hyper-V switch adds the tag instead.
    The script clears the driver's own tag, creates the switch, tags the host's connection and turns on jumbo packets.
    If no address with the expected prefix arrives, it puts everything back. Open connections on the adapter drop once.
    See docs/networking/usb-10g-and-wsl.md.
.PARAMETER ExpectedAddress
    Wildcard that the new IPv4 address must match, for example 10.0.15.*
.PARAMETER Remove
    Removes the switch and restores the adapter settings saved before the change.
.EXAMPLE
    ./Set-PcaiVlanSwitch.ps1 -AdapterName 'Ethernet 12' -VlanId 15 -ExpectedAddress '10.0.15.*' -WhatIf
#>
[CmdletBinding(SupportsShouldProcess, DefaultParameterSetName = 'Set')]
param(
    [Parameter(Mandatory)][string]$AdapterName,
    [Parameter(Mandatory, ParameterSetName = 'Set')][ValidateRange(1, 4094)][int]$VlanId,
    [Parameter(Mandatory, ParameterSetName = 'Set')][string]$ExpectedAddress,
    [Parameter(ParameterSetName = 'Set')][ValidateSet(1514, 4088, 9014)][int]$JumboPacket = 9014,
    [string]$SwitchName = 'pcai-vlan',
    [ValidateRange(1, 300)][int]$TimeoutSeconds = 40,
    [string]$StatePath = (Join-Path $env:ProgramData "pcai-network\$SwitchName.json"),
    [Parameter(Mandatory, ParameterSetName = 'Remove')][switch]$Remove
)
$ErrorActionPreference = 'Stop'
$hostNic = "vEthernet ($SwitchName)"
# The keywords that different drivers use for a VLAN number of their own.
$tagKeywords = 'RegVlanID', 'VlanID'

function Get-HostAddress {
    Get-NetIPAddress -InterfaceAlias $hostNic -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.AddressState -eq 'Preferred' -and $_.IPAddress -like $ExpectedAddress } |
        Select-Object -First 1 -ExpandProperty IPAddress
}

function Restore-Adapter {
    if (Get-VMSwitch -Name $SwitchName -ErrorAction SilentlyContinue) { Remove-VMSwitch -Name $SwitchName -Force }
    foreach ($item in (Get-Content -LiteralPath $StatePath -Raw | ConvertFrom-Json).Properties) {
        Set-NetAdapterAdvancedProperty -Name $AdapterName -RegistryKeyword $item.Keyword -RegistryValue $item.Value -NoRestart
    }
    Restart-NetAdapter -Name $AdapterName
    Remove-Item -LiteralPath $StatePath
}

if ($Remove) {
    if (-not (Test-Path -LiteralPath $StatePath)) { throw "No saved state at $StatePath. This script did not create $SwitchName." }
    if ((Get-Content -LiteralPath $StatePath -Raw | ConvertFrom-Json).AdapterName -ne $AdapterName) { throw "$StatePath belongs to another adapter." }
    if ($PSCmdlet.ShouldProcess($AdapterName, "remove $SwitchName and restore the adapter")) { Restore-Adapter }
    return
}

$existing = Get-VMSwitch -Name $SwitchName -ErrorAction SilentlyContinue
if ($existing) {
    $tag = (Get-VMNetworkAdapterVlan -ManagementOS -VMNetworkAdapterName $SwitchName).AccessVlanId
    $address = Get-HostAddress
    if ($existing.NetAdapterInterfaceDescription -eq (Get-NetAdapter -Name $AdapterName).InterfaceDescription -and $tag -eq $VlanId -and $address) {
        return [pscustomobject]@{ Changed = $false; Interface = $hostNic; Address = $address; VlanId = $tag }
    }
    throw "The switch $SwitchName exists with other settings. Remove it first, or choose another -SwitchName."
}
if (Get-Process -Name Runner.Worker -ErrorAction SilentlyContinue) { throw 'A CI job is running on this computer. Try again when it has ended.' }
if (-not $PSCmdlet.ShouldProcess($AdapterName, "create $SwitchName with VLAN $VlanId; open connections drop once")) { return }

$properties = @(Get-NetAdapterAdvancedProperty -Name $AdapterName -AllProperties |
        Where-Object RegistryKeyword -In $tagKeywords |
        ForEach-Object { @{ Keyword = $_.RegistryKeyword; Value = [string]($_.RegistryValue | Select-Object -First 1) } })
foreach ($item in $properties) { if (-not $item.Value) { $item.Value = '0' } }
New-Item -ItemType Directory -Force -Path (Split-Path $StatePath) | Out-Null
@{ AdapterName = $AdapterName; Properties = $properties } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $StatePath -Encoding utf8NoBOM

try {
    foreach ($item in $properties) { Set-NetAdapterAdvancedProperty -Name $AdapterName -RegistryKeyword $item.Keyword -RegistryValue '0' -NoRestart }
    if ($properties) { Restart-NetAdapter -Name $AdapterName }
    New-VMSwitch -Name $SwitchName -NetAdapterName $AdapterName -AllowManagementOS $true | Out-Null
    Set-VMNetworkAdapterVlan -ManagementOS -VMNetworkAdapterName $SwitchName -Access -VlanId $VlanId
    Set-NetAdapterAdvancedProperty -Name $hostNic -RegistryKeyword '*JumboPacket' -RegistryValue $JumboPacket
    $clock = [Diagnostics.Stopwatch]::StartNew()
    while (-not ($address = Get-HostAddress)) {
        if ($clock.Elapsed.TotalSeconds -ge $TimeoutSeconds) { throw "No address like $ExpectedAddress on $hostNic after $TimeoutSeconds seconds." }
        Start-Sleep -Milliseconds 500
    }
} catch {
    $reason = $_
    Restore-Adapter
    throw "Put everything back: $reason"
}
[pscustomobject]@{ Changed = $true; Interface = $hostNic; Address = $address; VlanId = $VlanId }
