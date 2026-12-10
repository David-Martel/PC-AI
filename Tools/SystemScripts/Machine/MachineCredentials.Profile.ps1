# Global wrappers dot-sourced by the PowerShell profile. Each imports ~/.machine/MachineCredentials.psm1 only when
# invoked, so profile startup performs no vault access. Fleet RDP runbook: docs/windows-fleet-rdp.md.

function global:Get-MachineFirmwareCredential {
    <#
    .SYNOPSIS
    Profile wrapper for MachineCredentials\Get-MachineFirmwareCredential.
    #>
    [CmdletBinding()]
    param([Parameter(Position = 0)][string]$Machine = 'minisforum-ms01', [switch]$AsSecureString)
    Import-Module (Join-Path $env:USERPROFILE '.machine\MachineCredentials.psm1') -Global -ErrorAction Stop
    MachineCredentials\Get-MachineFirmwareCredential @PSBoundParameters
}

function global:Sync-MachineBwVault {
    <#
    .SYNOPSIS
    Profile wrapper for MachineCredentials\Sync-MachineBwVault.
    #>
    [CmdletBinding()]
    param()
    Import-Module (Join-Path $env:USERPROFILE '.machine\MachineCredentials.psm1') -Global -ErrorAction Stop
    MachineCredentials\Sync-MachineBwVault
}

function global:Connect-Minisforum {
    <#
    .SYNOPSIS
    Opens SSH to minisforum-ms01 through ~/minisforum-access/Connect-Minisforum.ps1 (pinned host key, no vault access).
    #>
    param([switch]$Live, [switch]$Usb4, [Parameter(ValueFromRemainingArguments = $true)][string[]]$RemoteCommand)
    $connectionScript = Join-Path $env:USERPROFILE 'minisforum-access\Connect-Minisforum.ps1'
    $connectionArgs = @('-NoProfile', '-File', $connectionScript)
    if ($Live) { $connectionArgs += '-Live' }
    if ($Usb4) { $connectionArgs += '-Usb4' }
    $connectionArgs += $RemoteCommand
    rtk proxy pwsh @connectionArgs
    $global:LASTEXITCODE = $LASTEXITCODE
}

function global:Get-MachineOsCredential {
    <#
    .SYNOPSIS
    Profile wrapper for MachineCredentials\Get-MachineOsCredential.
    #>
    [CmdletBinding()]
    param([Parameter(Position = 0)][string]$Machine = 'minisforum-ms01', [switch]$AsCredential)
    Import-Module (Join-Path $env:USERPROFILE '.machine\MachineCredentials.psm1') -Global -ErrorAction Stop
    MachineCredentials\Get-MachineOsCredential @PSBoundParameters
}

function global:Get-MachineRdpCredential {
    <#
    .SYNOPSIS
    Profile wrapper for MachineCredentials\Get-MachineRdpCredential.
    #>
    [CmdletBinding()]
    param([Parameter(Position = 0)][Alias('Machine')][string]$Profile = 'minisforum-ms01', [switch]$AsCredential)
    Import-Module (Join-Path $env:USERPROFILE '.machine\MachineCredentials.psm1') -Global -ErrorAction Stop
    MachineCredentials\Get-MachineRdpCredential @PSBoundParameters
}

function global:Start-FleetDesktop {
    <#
    .SYNOPSIS
    Opens a fleet RDP profile: creates the .rdp if missing, refreshes TERMSRV/<address> from Bitwarden, starts mstsc.
    .EXAMPLE
    Start-FleetDesktop dtm-work
    .EXAMPLE
    Start-FleetDesktop dtm-work-msa
    #>
    [Diagnostics.CodeAnalysis.SuppressMessageAttribute('PSShouldProcess', '', Justification = '-WhatIf and -Confirm are forwarded in PSBoundParameters to Start-MachineDesktop, which calls ShouldProcess.')]
    [CmdletBinding(SupportsShouldProcess)]
    param([Parameter(Position = 0)][Alias('Machine')][string]$Profile = 'dtm-work', [switch]$SkipCredentialRefresh)
    Import-Module (Join-Path $env:USERPROFILE '.machine\MachineCredentials.psm1') -Global -ErrorAction Stop
    MachineCredentials\Start-MachineDesktop @PSBoundParameters
}

function global:Test-FleetRdpReadiness {
    <#
    .SYNOPSIS
    Profile wrapper for MachineCredentials\Test-MachineRdpReadiness (read-only, over SSH).
    .EXAMPLE
    Test-FleetRdpReadiness dtm-work-ts
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory, Position = 0)][string]$SshAlias)
    Import-Module (Join-Path $env:USERPROFILE '.machine\MachineCredentials.psm1') -Global -ErrorAction Stop
    MachineCredentials\Test-MachineRdpReadiness @PSBoundParameters
}

function global:Test-FleetMsaVerifier {
    <#
    .SYNOPSIS
    Profile wrapper for MachineCredentials\Test-MachineMsaCachedVerifier (NTLM network logon with a negative control).
    .EXAMPLE
    Test-FleetMsaVerifier dtm-work-msa
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory, Position = 0)][Alias('Machine')][string]$Profile, [string[]]$ComputerName)
    Import-Module (Join-Path $env:USERPROFILE '.machine\MachineCredentials.psm1') -Global -ErrorAction Stop
    MachineCredentials\Test-MachineMsaCachedVerifier @PSBoundParameters
}

function global:Start-MinisforumDesktop {
    <#
    .SYNOPSIS
    Opens the minisforum-ms01 GNOME Remote Desktop profile over USB4 (default) or the LAN.
    #>
    [CmdletBinding()]
    param([switch]$Lan)
    $name = if ($Lan) { 'minisforum-lan.rdp' } else { 'minisforum-usb4.rdp' }
    Start-Process -FilePath mstsc.exe -ArgumentList (Join-Path $env:USERPROFILE "minisforum-access\$name")
}
