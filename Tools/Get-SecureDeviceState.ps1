#Requires -Version 7.0
<#
.SYNOPSIS
Shows whether the firmware marks the IR camera, fingerprint reader and their USB
controllers as Enhanced Sign-in Security (ESS) secure devices.

.DESCRIPTION
Why this exists: on dtm-carbon-two face recognition unlocked Windows but every
face passkey assertion failed with WINBIO_E_INVALID_TICKET. The trail ended in
firmware. The Lenovo BIOS option EnhancedWindowsBiometricSecurity (EWBS) was
Disable, so the firmware published no ACPI SDEV table. Without it neither the
IR camera nor its xHCI controller carried CM_DEVCAP_SECUREDEVICE (0x400), and
WdmCompanionFilter sat in the camera's LowerFilters without ever binding into
its live stack. On hosts where face passkeys work (EWBS=Enable) the SDEV table
lists the xHCI PCIe endpoint and the camera's ACPI node, both capabilities are
set and the filter is bound.

This prints, read-only:
  * each device's ancestor chain with its capability bits and SECUREDEVICE flag;
  * configured LowerFilters versus the live DEVPKEY_Device_Stack;
  * the parsed ACPI SDEV table (GetSystemFirmwareTable 'ACPI'/'SDEV');
  * Lenovo BIOS settings related to biometrics, cameras and virtualization
    (skipped on other manufacturers).

Test-HardwareHealth.ps1 reports the same evidence as a verdict ("ESS face
readiness"); this tool is the detailed view. Changing the BIOS option is a
human decision made in F1 setup and is not done here.

.PARAMETER PassThru
Emit a structured object instead of printing text.

.PARAMETER Help
Print this help and exit. The aliases `-h`, `-?` and `--help` also work.

.EXAMPLE
./Tools/Get-SecureDeviceState.ps1
#>
[CmdletBinding()]
param(
    [switch]$PassThru,
    [Alias('h', '?')][switch]$Help,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$CliArgs
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$CliArgs = @($CliArgs | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
if (@($CliArgs) -contains '--help') { $Help = $true; $CliArgs = @($CliArgs | Where-Object { $_ -ne '--help' }) }
if ($Help) {
    $m = [regex]::Match((Get-Content -LiteralPath $PSCommandPath -Raw), '(?s)<#\s*(.*?)\s*#>')
    if ($m.Success) { $m.Groups[1].Value.Trim() }
    return
}
if (@($CliArgs).Count -gt 0) { throw "Unknown CLI argument(s): $($CliArgs -join ', ')" }
if (-not $IsWindows) { Write-Host 'Windows only.' -ForegroundColor Red; exit 2 }

Import-Module (Join-Path $PSScriptRoot 'HelloDiagnostics.psm1') -Force

function Get-DeviceChain {
    param([string]$InstanceId)
    $chain = [System.Collections.Generic.List[object]]::new()
    $cur = $InstanceId
    for ($depth = 0; $depth -lt 8 -and $cur -and $cur -notmatch '^(HTREE|ACPI_HAL)'; $depth++) {
        $p = @(Get-PnpDeviceProperty -InstanceId $cur -ErrorAction SilentlyContinue -KeyName 'DEVPKEY_Device_Capabilities',
            'DEVPKEY_Device_Parent', 'DEVPKEY_Device_FriendlyName', 'DEVPKEY_Device_LocationPaths',
            'DEVPKEY_Device_LowerFilters', 'DEVPKEY_Device_Stack')
        $get = { param($k) Select-PnpPropertyData -Properties $p -Key $k }
        $caps = & $get 'DEVPKEY_Device_Capabilities'
        $chain.Add([pscustomobject]@{
                Depth        = $depth
                InstanceId   = $cur
                Name         = & $get 'DEVPKEY_Device_FriendlyName'
                Capabilities = if ($null -ne $caps -and "$caps" -ne '') { [long]$caps } else { $null }
                SecureDevice = Test-DevCapSecureDevice -Capabilities $caps
                Location     = @(& $get 'DEVPKEY_Device_LocationPaths') | Select-Object -First 1
                Filters      = @(Compare-DeviceFilterBinding -LowerFilters @(& $get 'DEVPKEY_Device_LowerFilters') -Stack @(& $get 'DEVPKEY_Device_Stack'))
                Stack        = @(& $get 'DEVPKEY_Device_Stack')
            })
        $cur = & $get 'DEVPKEY_Device_Parent'
    }
    $chain
}

$present = @(Get-PnpDevice -PresentOnly -ErrorAction Stop)
$ir = @($present | Where-Object { $_.FriendlyName -match '(?i)(\bIR\b|infrared).*camera' } | Select-Object -First 1)
$fp = @($present | Where-Object { $_.Class -eq 'Biometric' -and $_.InstanceId -like 'USB\*' } | Select-Object -First 1)

$sdev = ConvertFrom-SdevTable -Bytes (Get-SystemFirmwareTableBytes -TableId 'SDEV')

$bios = $null
$maker = (Get-CimInstance -ClassName Win32_ComputerSystem).Manufacturer
if ($maker -match '(?i)lenovo') {
    try {
        $all = @(Get-CimInstance -Namespace 'root\wmi' -ClassName 'Lenovo_BiosSetting' -ErrorAction Stop | ForEach-Object { $_.CurrentSetting } | Where-Object { $_ })
        $bios = [pscustomobject]@{
            Ewbs     = Get-LenovoBiosSettingValue -CurrentSetting $all -Name 'EnhancedWindowsBiometricSecurity'
            Related  = @($all | Where-Object { $_ -match '(?i)biometric|camera|finger|virtual|vt|secure|kernel|dma|iommu|face' } | ForEach-Object { ($_ -split ';', 2)[0] })
            Firmware = (Get-CimInstance Win32_BIOS | ForEach-Object { "$($_.SMBIOSBIOSVersion) $($_.ReleaseDate)" })
        }
    } catch { $bios = [pscustomobject]@{ Ewbs = $null; Related = @(); Firmware = "Lenovo_BiosSetting unavailable: $($_.Exception.Message)" } }
}

$state = [pscustomobject]@{
    Computer    = $env:COMPUTERNAME
    IrCamera    = if ($ir.Count) { @(Get-DeviceChain -InstanceId $ir[0].InstanceId) } else { @() }
    Fingerprint = if ($fp.Count) { @(Get-DeviceChain -InstanceId $fp[0].InstanceId) } else { @() }
    Sdev        = $sdev
    LenovoBios  = $bios
}
if ($PassThru) { return $state }

foreach ($pair in @(@('IR camera', $state.IrCamera), @('Fingerprint', $state.Fingerprint))) {
    Write-Host "== $($pair[0])"
    if (@($pair[1]).Count -eq 0) { Write-Host '  not present'; continue }
    foreach ($d in $pair[1]) {
        $label = if ($d.Name) { $d.Name } else { $d.InstanceId }
        $capText = if ($null -ne $d.Capabilities) { '0x{0:X}' -f $d.Capabilities } else { '?' }
        Write-Host ('  {0}{1}  caps={2} SECUREDEVICE={3}' -f ('  ' * $d.Depth), $label, $capText, $d.SecureDevice)
        if ($d.Depth -eq 0) {
            Write-Host "      location: $($d.Location)"
            foreach ($f in $d.Filters) { Write-Host ("      filter {0}: {1}" -f $f.Filter, $(if ($f.Bound) { 'bound in live stack' } else { 'configured only, NOT in live stack' })) }
            Write-Host "      live stack: $($d.Stack -join ' | ')"
        }
    }
}
Write-Host '== ACPI SDEV table'
if (-not $sdev.Present) { Write-Host '  NOT PRESENT (the firmware exposes no secure devices)' }
else {
    Write-Host ("  length={0} rev={1} oem={2}/{3}{4}" -f $sdev.Length, $sdev.Revision, $sdev.OemId, $sdev.OemTableId, $(if ($sdev.Malformed) { '  [MALFORMED]' } else { '' }))
    foreach ($e in $sdev.Entries) {
        switch ($e.Type) {
            'AcpiNamespace' { Write-Host ('  ACPI-namespace device  flags=0x{0:X2}  {1}' -f $e.Flags, $e.Name) }
            'PcieEndpoint' { Write-Host ('  PCIe endpoint          flags=0x{0:X2}  seg={1} bus={2} path={3}' -f $e.Flags, $e.Segment, $e.StartBus, $e.Path) }
            default { Write-Host ('  type={0} flags=0x{1:X2} len={2}' -f $e.TypeCode, $e.Flags, $e.Length) }
        }
    }
}
Write-Host '== Lenovo BIOS'
if ($null -eq $bios) { Write-Host "  skipped (manufacturer: $maker)" }
else {
    Write-Host "  EnhancedWindowsBiometricSecurity: $(if ($bios.Ewbs) { $bios.Ewbs } else { '(option not present)' })"
    foreach ($r in $bios.Related) { Write-Host "  $r" }
    Write-Host "  firmware: $($bios.Firmware)"
}
exit 0
