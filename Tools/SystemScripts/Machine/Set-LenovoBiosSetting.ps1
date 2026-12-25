#Requires -Version 5.1

<#
.SYNOPSIS
    Shows or changes one BIOS setting on a Lenovo ThinkPad from 2020 or newer.
.DESCRIPTION
    Without -Value it only shows the setting and its allowed values. With -Value it changes the setting. The change takes
    effect at the next restart, which this script never starts.

    When the BIOS has a supervisor password, the script asks for it. It has no parameter for the password, never prints
    it and never stores it. A change that cannot be saved is discarded.

    Suspend BitLocker for one restart before you change a setting on an encrypted computer. Some changes make it ask for
    the recovery key.

    Method: https://docs.lenovocdrt.com/ref/bios/wmi/wmi_guide/ (newer models)
.PARAMETER DryRun
    Shows what would change, and changes nothing. The same as -WhatIf.
.PARAMETER Help
    Shows this help. -h and --help do the same.
.EXAMPLE
    pwsh -NoProfile -File Set-LenovoBiosSetting.ps1 -Name WirelessWANAccess
.EXAMPLE
    ssh -t some-laptop pwsh -NoProfile -File Set-LenovoBiosSetting.ps1 -Name WirelessWANAccess -Value Enable

    Changes a remote computer. The -t gives the password prompt a terminal.
#>
[CmdletBinding(SupportsShouldProcess, ConfirmImpact = 'High', PositionalBinding = $false)]
param(
    [ValidatePattern('^\w+$')][string]$Name,
    [ValidatePattern('^[\w:. -]+$')][string]$Value,
    [switch]$DryRun,
    [Alias('h')][switch]$Help,
    # PowerShell cannot alias --help, so it arrives here.
    [Parameter(ValueFromRemainingArguments)][string[]]$RemainingArguments
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Get-LenovoInstance([string]$Class) {
    Get-CimInstance -Namespace 'root\wmi' -ClassName $Class
}

function Invoke-LenovoMethod([string]$Class, [string]$Method, [hashtable]$Arguments, [string]$Result = 'return') {
    $instance = Get-LenovoInstance $Class | Select-Object -First 1
    # -WhatIf must not skip the reads. The caller asks before the first call that changes something.
    (Invoke-CimMethod -InputObject $instance -MethodName $Method -Arguments $Arguments -WhatIf:$false -Confirm:$false).$Result
}

function Read-SupervisorPassword {
    Read-Host -Prompt 'BIOS supervisor password' -AsSecureString
}

function Get-LenovoBiosSetting([string]$Name) {
    $line = Get-LenovoInstance 'Lenovo_BiosSetting' | ForEach-Object { $_.CurrentSetting } |
        Where-Object { $_ -like "$Name,*" } | Select-Object -First 1
    if (-not $line) { throw "This computer has no BIOS setting called '$Name'." }
    # The BIOS compares names and values with upper and lower case, so use its own spelling.
    $actualName, $value = $line.Split(',', 2)
    $choices = Invoke-LenovoMethod 'Lenovo_GetBiosSelections' 'GetBiosSelections' @{ Item = $actualName } 'Selections'
    [pscustomobject]@{ Name = $actualName; Value = $value; Allowed = @("$choices".Split(',') | Where-Object { $_ }) }
}

function Set-LenovoBiosSetting([string]$Name, [string]$Value) {
    # PasswordState is a bit field: 2 is the supervisor password, 64 the system management password.
    $state = [int](Get-LenovoInstance 'Lenovo_BiosPasswordSettings' | Select-Object -First 1).PasswordState
    $secure = if ($state -band 66) { Read-SupervisorPassword }

    $saved = $false
    $pointer = [IntPtr]::Zero
    try {
        $answer = Invoke-LenovoMethod 'Lenovo_SetBiosSetting' 'SetBiosSetting' @{ parameter = "$Name,$Value" }
        if ($answer -ne 'Success') { throw "The BIOS refused the value: $answer" }
        if ($secure) {
            $pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
            $argument = 'WmiOpcodePasswordAdmin:' + [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer) + ';'
            $answer = Invoke-LenovoMethod 'Lenovo_WmiOpcodeInterface' 'WmiOpcodeInterface' @{ Parameter = $argument } 'Return'
            $argument = $null
            if ($answer -ne 'Success') { throw "The BIOS did not take the password: $answer" }
        }
        $answer = Invoke-LenovoMethod 'Lenovo_SaveBiosSettings' 'SaveBiosSettings' @{ parameter = '' }
        if ($answer -ne 'Success') { throw "The BIOS did not save the change: $answer. Check the password." }
        $saved = $true
    } finally {
        if ($pointer -ne [IntPtr]::Zero) { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer) }
        if (-not $saved) { $null = Invoke-LenovoMethod 'Lenovo_DiscardBiosSettings' 'DiscardBiosSettings' @{ parameter = '' } }
    }
}

# Dot-sourcing loads the functions only, for the tests.
if ($MyInvocation.InvocationName -eq '.') { return }

$unknown = @($RemainingArguments | Where-Object { $_ -and $_ -ne '--help' })
if ($unknown) { throw "Unknown arguments: $($unknown -join ' '). Use -h or --help." }
if ($Help -or $RemainingArguments -contains '--help') { return Get-Help -Full $PSCommandPath }
if (-not $Name) { throw 'Give the setting with -Name, or use -Help.' }
if ($DryRun) { $WhatIfPreference = $true }

$setting = Get-LenovoBiosSetting $Name
if (-not $PSBoundParameters.ContainsKey('Value')) { return $setting }
if ($setting.Value -eq $Value) { return "$Name is already $Value. Nothing changed." }
if ($setting.Allowed -and $setting.Allowed -notcontains $Value) {
    throw "'$Value' is not allowed for $Name. Choose one of: $($setting.Allowed -join ', ')"
}
$Name = $setting.Name
$known = $setting.Allowed | Where-Object { $_ -eq $Value } | Select-Object -First 1
if ($known) { $Value = $known }
if ($PSCmdlet.ShouldProcess($env:COMPUTERNAME, "Change BIOS setting $Name from $($setting.Value) to $Value")) {
    Set-LenovoBiosSetting $Name $Value
    "$Name is saved as $Value. It takes effect at the next restart."
}
