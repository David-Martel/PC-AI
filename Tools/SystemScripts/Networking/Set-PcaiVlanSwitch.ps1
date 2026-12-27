#Requires -Version 7.0
#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Puts a network adapter on a tagged VLAN through a Hyper-V switch. Safe to run again.
.DESCRIPTION
    Some drivers handle a VLAN tag badly. With the tag set in a Realtek USB 10GbE driver, pings stalled for up to a
    second and WSL in NAT mode lost every network behind the adapter. A Hyper-V switch adds the tag instead.
    The script clears the driver's own tag, creates the switch, tags the host's connection and turns on jumbo packets.
    If the result is not right, it puts everything back. Open connections on the adapter drop once. It removes a switch
    only when its GUID and its adapter are the ones it saved. When it cannot tell, it stops and leaves everything alone.
    See docs/networking/usb-10g-and-wsl.md.
.PARAMETER ExpectedAddress
    Wildcard that the new IPv4 address must match, for example 10.0.15.*
.PARAMETER DryRun
    Prints the plan and changes nothing: no switch, no adapter setting, no file. -WhatIf does the same.
.PARAMETER Help
    Prints the usage. -h and --help work too.
.PARAMETER Remove
    Removes the switch and restores the adapter settings saved before the change.
.EXAMPLE
    ./Set-PcaiVlanSwitch.ps1 -AdapterName 'Ethernet 12' -VlanId 15 -ExpectedAddress '10.0.15.*' -WhatIf
#>
[CmdletBinding(SupportsShouldProcess, DefaultParameterSetName = 'Set')]
param(
    [string]$AdapterName,
    [Parameter(ParameterSetName = 'Set')][ValidateRange(1, 4094)][int]$VlanId,
    [Parameter(ParameterSetName = 'Set')][string]$ExpectedAddress,
    [Parameter(ParameterSetName = 'Set')][ValidateSet(1514, 4088, 9014)][int]$JumboPacket = 9014,
    [string]$SwitchName = 'pcai-vlan',
    [ValidateRange(1, 300)][int]$TimeoutSeconds = 40,
    [string]$StatePath,
    [Parameter(Mandatory, ParameterSetName = 'Remove')][switch]$Remove,
    [switch]$DryRun,
    [Alias('h', '?')][switch]$Help,
    [Parameter(ValueFromRemainingArguments)][string[]]$CliArgs
)
$ErrorActionPreference = 'Stop'
if ($Help -or $CliArgs -contains '--help') {
    'Set-PcaiVlanSwitch.ps1 -AdapterName <name> -VlanId <1-4094> -ExpectedAddress <wildcard> [-JumboPacket 9014] [-SwitchName pcai-vlan] [-DryRun]'
    'Set-PcaiVlanSwitch.ps1 -AdapterName <name> [-SwitchName pcai-vlan] -Remove [-DryRun]'
    return
}
if ($CliArgs) { throw "Unknown arguments: $($CliArgs -join ' ')" }
if (-not $AdapterName -or (-not $Remove -and (-not $VlanId -or -not $ExpectedAddress))) { throw 'Give -AdapterName with -VlanId and -ExpectedAddress, or with -Remove. See -Help.' }
if (-not $StatePath) { $StatePath = Join-Path $env:ProgramData "pcai-network\$SwitchName.json" }
# A full path, because .NET and PowerShell resolve a relative one differently.
$StatePath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($StatePath)
$hostNic = "vEthernet ($SwitchName)"
# The keywords that different drivers use for a VLAN number of their own.
$tagKeywords = 'RegVlanID', 'VlanID'
if ("$AdapterName$SwitchName" -match '[*?\[\]]') { throw 'Give exact names, without wildcards.' }

function Get-HostAddress {
    Get-NetIPAddress -InterfaceAlias $hostNic -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.AddressState -eq 'Preferred' -and $_.IPAddress -like $ExpectedAddress -and $_.IPAddress -notlike '169.254.*' } |
        Select-Object -First 1 -ExpandProperty IPAddress
}

function Get-DriverTag {
    foreach ($item in Get-NetAdapterAdvancedProperty -Name $AdapterName -AllProperties | Where-Object RegistryKeyword -In $tagKeywords) {
        $value = [string]($item.RegistryValue | Select-Object -First 1)
        @{ Keyword = $item.RegistryKeyword; Value = $(if ($value) { $value } else { '0' }) }
    }
}

function Get-Difference {
    # What is not as asked for. Nothing means that the setup is right.
    $tag = (Get-VMNetworkAdapterVlan -ManagementOS -VMNetworkAdapterName $SwitchName).AccessVlanId
    if ($tag -ne $VlanId) { "VLAN $tag" }
    $jumbo = [string]((Get-NetAdapterAdvancedProperty -Name $hostNic -AllProperties | Where-Object RegistryKeyword -EQ '*JumboPacket').RegistryValue | Select-Object -First 1)
    if ($jumbo -ne $JumboPacket) { "packet size $jumbo" }
    foreach ($item in @(Get-DriverTag)) { if ($item.Value -ne '0') { "driver tag $($item.Value)" } }
    if (-not (Get-HostAddress)) { "no address like $ExpectedAddress" }
}

function Save-State($State, [switch]$Update) {
    $draft = "$StatePath.$PID.tmp"
    $State | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $draft -Encoding utf8NoBOM
    # Without -Update a file that is already there makes this fail, so an older original is never lost.
    [IO.File]::Move($draft, $StatePath, [bool]$Update)
}

function Test-OnAdapter($Switch, $Card) {
    # An internal or private switch has no adapter.
    $guids = @($Switch.NetAdapterInterfaceGuid | Where-Object { $_ } | ForEach-Object { ([guid]$_).ToString() })
    @($Switch).Count -eq 1 -and $guids -contains ([guid]$Card.InterfaceGuid).ToString()
}

function Restore-Adapter {
    $state = Get-Content -LiteralPath $StatePath -Raw | ConvertFrom-Json
    $card = Get-NetAdapter -Name $AdapterName
    if ($state.AdapterGuid -ne $card.InterfaceGuid -or $state.SwitchName -ne $SwitchName) { throw "$StatePath belongs to another adapter or switch. Nothing was removed." }
    $switch = Get-VMSwitch -Name $SwitchName -ErrorAction SilentlyContinue
    if ($switch) {
        if (-not $state.SwitchId -or [string]$switch.Id -ne $state.SwitchId -or -not (Test-OnAdapter $switch $card)) {
            throw "The switch $SwitchName is not proven to be the one from $StatePath. Nothing was removed."
        }
        Remove-VMSwitch -VMSwitch $switch -Force
    }
    foreach ($item in $state.Properties) {
        Set-NetAdapterAdvancedProperty -Name $AdapterName -RegistryKeyword $item.Keyword -RegistryValue $item.Value -NoRestart
    }
    Restart-NetAdapter -Name $AdapterName
    Remove-Item -LiteralPath $StatePath
}

function Assert-NoJob {
    if (Get-Process -Name Runner.Worker -ErrorAction SilentlyContinue) { throw 'A CI job is running on this computer. Try again when it has ended.' }
}

$nic = @(Get-NetAdapter -Name $AdapterName)
if ($nic.Count -ne 1) { throw "$AdapterName names $($nic.Count) adapters." }
$plan = if ($Remove) { "remove $SwitchName and restore the adapter" } else { "create $SwitchName with VLAN $VlanId; open connections drop once" }
if ($DryRun) { return "Dry run: $AdapterName, $plan." }
if ($WhatIfPreference) { $null = $PSCmdlet.ShouldProcess($AdapterName, $plan); return }

New-Item -ItemType Directory -Force -Path (Split-Path $StatePath) | Out-Null
# One run at a time. (As plain text the option would be taken for a Boolean.) The file goes away with the process, also after a crash.
$lock = [IO.FileStream]::new("$StatePath.lock", 'OpenOrCreate', 'ReadWrite', 'None', 1, [IO.FileOptions]::DeleteOnClose)
try {
    if ($Remove) {
        if (-not (Test-Path -LiteralPath $StatePath)) { throw "No saved state at $StatePath. This script did not create $SwitchName." }
        Assert-NoJob
        if ($PSCmdlet.ShouldProcess($AdapterName, $plan)) { Restore-Adapter }
        return
    }
    $existing = Get-VMSwitch -Name $SwitchName -ErrorAction SilentlyContinue
    if ($existing) {
        $difference = @(if (Test-OnAdapter $existing $nic[0]) { Get-Difference } else { 'another adapter' })
        if ($difference) { throw "The switch $SwitchName exists with other settings: $($difference -join ', '). Nothing was changed." }
        return [pscustomobject]@{ Changed = $false; Interface = $hostNic; Address = Get-HostAddress; VlanId = $VlanId }
    }
    if (Test-Path -LiteralPath $StatePath) { throw "$StatePath is left from an earlier run. Run -Remove first, so that the original settings are not lost." }
    Assert-NoJob
    if (-not $PSCmdlet.ShouldProcess($AdapterName, $plan)) { return }

    $state = @{ AdapterName = $AdapterName; AdapterGuid = $nic[0].InterfaceGuid; SwitchName = $SwitchName; SwitchId = ''; Properties = @(Get-DriverTag) }
    Save-State $state
    try {
        foreach ($item in $state.Properties) { Set-NetAdapterAdvancedProperty -Name $AdapterName -RegistryKeyword $item.Keyword -RegistryValue '0' -NoRestart }
        if ($state.Properties) { Restart-NetAdapter -Name $AdapterName }
        $state.SwitchId = [string](New-VMSwitch -Name $SwitchName -NetAdapterName $AdapterName -AllowManagementOS $true).Id
        Save-State $state -Update
        Set-VMNetworkAdapterVlan -ManagementOS -VMNetworkAdapterName $SwitchName -Access -VlanId $VlanId
        Set-NetAdapterAdvancedProperty -Name $hostNic -RegistryKeyword '*JumboPacket' -RegistryValue $JumboPacket
        $clock = [Diagnostics.Stopwatch]::StartNew()
        while ($difference = @(Get-Difference)) {
            if ($clock.Elapsed.TotalSeconds -ge $TimeoutSeconds) { throw "Not right after $TimeoutSeconds seconds: $($difference -join ', ')." }
            Start-Sleep -Milliseconds 500
        }
    } catch {
        $reason = $_
        try { Restore-Adapter } catch { throw "$reason And it could not be put back: $_ The original settings are in $StatePath." }
        throw "Put everything back: $reason"
    }
    [pscustomobject]@{ Changed = $true; Interface = $hostNic; Address = Get-HostAddress; VlanId = $VlanId }
} finally {
    $lock.Dispose()
}
