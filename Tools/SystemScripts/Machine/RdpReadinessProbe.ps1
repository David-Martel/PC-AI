# Read-only Remote Desktop readiness probe for one Windows host; prints one JSON object.
# Test-MachineRdpReadiness (MachineCredentials.psm1) sends this file over SSH as an encoded command and turns the
# fields into pass/warn/fail verdicts; see docs/windows-fleet-rdp.md. It runs under Windows PowerShell 5.1, so it uses
# no PowerShell 7 syntax. Group checks return membership flags. Console status returns occupancy only.
$ProgressPreference = 'SilentlyContinue'
function ConvertTo-ProbeName([string]$Name) {
    # 'HOST\david' -> 'david'; 'MicrosoftAccount\someone@example.com' -> '<msa>' (the whole token, never the local part).
    $leaf = ($Name -split '\\')[-1]
    if ($leaf -match '@') { return '<msa>' }
    return $leaf
}
$ts = 'HKLM:\SYSTEM\CurrentControlSet\Control\Terminal Server'
$rdp = Get-ItemProperty "$ts\WinStations\RDP-Tcp"
$pol = Get-ItemProperty 'HKLM:\SOFTWARE\Policies\Microsoft\Windows NT\Terminal Services' -ErrorAction SilentlyContinue
$lsa = Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Lsa'
$pl = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\PasswordLess\Device' -ErrorAction SilentlyContinue
$os = Get-CimInstance Win32_OperatingSystem
$fw = @(Get-NetFirewallRule -DisplayGroup 'Remote Desktop' -ErrorAction SilentlyContinue | Where-Object { $_.Direction -eq 'Inbound' })
$david = Get-LocalUser -Name david -ErrorAction SilentlyContinue
$fleet = Get-LocalUser -Name fleet-rdp -ErrorAction SilentlyContinue
$rdu = @(Get-LocalGroupMember -Group 'Remote Desktop Users' -ErrorAction SilentlyContinue | ForEach-Object { ConvertTo-ProbeName $_.Name })
$adm = @(Get-LocalGroupMember -Group Administrators -ErrorAction SilentlyContinue | ForEach-Object { ConvertTo-ProbeName $_.Name })
$cert = Get-ChildItem 'Cert:\LocalMachine\Remote Desktop' -ErrorAction SilentlyContinue | Sort-Object NotAfter -Descending | Select-Object -First 1
$consoleOccupied = $null
try {
    $computer = Get-CimInstance Win32_ComputerSystem -Property UserName -ErrorAction Stop
    if ($null -ne $computer -and $null -ne $computer.PSObject.Properties['UserName']) {
        $consoleOccupied = -not [string]::IsNullOrWhiteSpace($computer.UserName)
    }
} catch {
    $consoleOccupied = $null
}
$nlaPolicy = $null; $layerPolicy = $null
if ($pol) {
    if ($pol.PSObject.Properties['UserAuthentication']) { $nlaPolicy = $pol.UserAuthentication }
    if ($pol.PSObject.Properties['SecurityLayer']) { $layerPolicy = $pol.SecurityLayer }
}
$nla = $rdp.UserAuthentication; $nlaSource = 'local'
if ($null -ne $nlaPolicy) { $nla = $nlaPolicy; $nlaSource = 'policy' }
$layer = $rdp.SecurityLayer
if ($null -ne $layerPolicy) { $layer = $layerPolicy }
$clipboardDisabled = $null
if ($pol -and $pol.PSObject.Properties['fDisableClip']) { $clipboardDisabled = [bool]$pol.fDisableClip }
$fleetEnabled = $null; $fleetPasswordSet = $null
if ($fleet) {
    $fleetEnabled = [bool]$fleet.Enabled
    if ($fleet.PasswordLastSet) { $fleetPasswordSet = $fleet.PasswordLastSet.ToString('yyyy-MM-dd') }
}
$restricted = 'absent'
if ($lsa.PSObject.Properties['DisableRestrictedAdmin']) { $restricted = [int]$lsa.DisableRestrictedAdmin }
$passwordLess = 'absent'
if ($pl -and $pl.PSObject.Properties['DevicePasswordLessBuildVersion']) { $passwordLess = [int]$pl.DevicePasswordLessBuildVersion }
$davidSource = 'absent'
if ($david) { $davidSource = [string]$david.PrincipalSource }
$certExpires = $null
if ($cert) { $certExpires = $cert.NotAfter.ToString('yyyy-MM-dd') }
[pscustomobject]@{
    Host                         = $env:COMPUTERNAME
    Edition                      = $os.Caption
    Build                        = $os.BuildNumber
    RdpEnabled                   = ((Get-ItemProperty $ts).fDenyTSConnections -eq 0)
    Port                         = $rdp.PortNumber
    NlaEnabled                   = ($nla -eq 1)
    NlaSource                    = $nlaSource
    SecurityLayer                = $layer
    FirewallInboundEnabled       = @($fw | Where-Object { [string]$_.Enabled -eq 'True' }).Count
    DavidSource                  = $davidSource
    DavidInRemoteDesktopUsers    = ($rdu -contains 'david')
    DavidInAdministrators        = ($adm -contains 'david')
    FleetRdpPresent              = [bool]$fleet
    FleetRdpEnabled              = $fleetEnabled
    FleetRdpPasswordSet          = $fleetPasswordSet
    FleetRdpInRemoteDesktopUsers = ($rdu -contains 'fleet-rdp')
    FleetRdpInAdministrators     = ($adm -contains 'fleet-rdp')
    DisableRestrictedAdmin       = $restricted
    PasswordLessBuildVersion     = $passwordLess
    ClipboardDisabled            = $clipboardDisabled
    CertExpires                  = $certExpires
    ConsoleOccupied              = $consoleOccupied
} | ConvertTo-Json -Compress
