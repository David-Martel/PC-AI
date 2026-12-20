#Requires -Version 5.1
<#
.SYNOPSIS
    Gets devices with errors from Device Manager

.DESCRIPTION
    Queries Win32_PnPEntity for devices with ConfigManagerErrorCode != 0,
    indicating device or driver issues.

.PARAMETER IncludeOK
    Include devices with no errors (ConfigManagerErrorCode = 0)

.PARAMETER Class
    Filter by PNP device class (e.g., 'USB', 'Net', 'DiskDrive')

.EXAMPLE
    Get-DeviceErrors
    Returns all devices with errors

.EXAMPLE
    Get-DeviceErrors -Class 'USB'
    Returns only USB devices with errors

.OUTPUTS
    PSCustomObject[] with properties: Name, PNPClass, Manufacturer, ErrorCode, ErrorDescription, Severity, Status
#>
function Get-DeviceErrors {
    [CmdletBinding()]
    [OutputType([PSCustomObject[]])]
    param(
        [Parameter()]
        [switch]$IncludeOK,

        [Parameter()]
        [string]$Class
    )

    try {
        $results = @()
        $nativeAvailable = $false

        # Attempt to use Native Core if available
        $json = Get-HardwarePnpDevicesNative -Class $Class
        if ($json) {
            $nativeDevices = $json | ConvertFrom-Json
            foreach ($dev in $nativeDevices) {
                $errorCode = if ($null -ne $dev.PSObject.Properties['config_error_code'] -and $null -ne $dev.config_error_code) {
                    $dev.config_error_code
                } elseif ($null -ne $dev.PSObject.Properties['problem_code'] -and $null -ne $dev.problem_code) {
                    $dev.problem_code
                } else {
                    0
                }
                if ($IncludeOK -or [int]$errorCode -ne 0) {
                    $pnpClass = if ($null -ne $dev.PSObject.Properties['pnp_class'] -and -not [string]::IsNullOrEmpty($dev.pnp_class)) {
                        $dev.pnp_class
                    } else {
                        $dev.class_name
                    }
                    $errorDescription = if ($null -ne $dev.PSObject.Properties['error_summary'] -and -not [string]::IsNullOrEmpty($dev.error_summary)) {
                        $dev.error_summary
                    } elseif ($null -ne $dev.PSObject.Properties['problem_description'] -and -not [string]::IsNullOrEmpty($dev.problem_description)) {
                        $dev.problem_description
                    } else {
                        Format-DeviceErrorCode -ErrorCode $errorCode
                    }
                    $severity = if ($null -ne $dev.PSObject.Properties['severity'] -and -not [string]::IsNullOrEmpty($dev.severity)) {
                        $dev.severity
                    } else {
                        Get-SeverityFromErrorCode -ErrorCode $errorCode
                    }
                    $results += [PSCustomObject]@{
                        Name             = $dev.name
                        PNPClass         = $pnpClass
                        Manufacturer     = $dev.manufacturer
                        ErrorCode        = $errorCode
                        ErrorDescription = $errorDescription
                        Severity         = $severity
                        Status           = $dev.status
                        DeviceID         = $dev.device_id
                    }
                }
            }
            $nativeAvailable = $true
        }

        if (-not $nativeAvailable) {
            Write-Verbose 'Native PnP interrogation unavailable, using CIM fallback.'
            $query = Get-CimInstance -ClassName Win32_PnPEntity -ErrorAction Stop

            if (-not $IncludeOK) {
                $query = $query | Where-Object { $_.ConfigManagerErrorCode -ne 0 }
            }

            if ($Class) {
                $query = $query | Where-Object { $_.PNPClass -eq $Class -or $_.Name -like "*$Class*" }
            }

            $results = $query | ForEach-Object {
                [PSCustomObject]@{
                    Name             = $_.Name
                    PNPClass         = $_.PNPClass
                    Manufacturer     = $_.Manufacturer
                    ErrorCode        = $_.ConfigManagerErrorCode
                    ErrorDescription = Format-DeviceErrorCode -ErrorCode $_.ConfigManagerErrorCode
                    Severity         = Get-SeverityFromErrorCode -ErrorCode $_.ConfigManagerErrorCode
                    Status           = $_.Status
                    DeviceID         = $_.DeviceID
                }
            }
        }

        return $results | Sort-Object -Property @{Expression = 'Severity'; Descending = $true }, Name

    } catch {
        Write-Error "Failed to query PnP devices: $($_.Exception.Message)"
        return @()
    }
}

function Resolve-HardwareNativeModuleType {
    return ('PcaiNative.HardwareModule' -as [type])
}

function Get-HardwarePnpDevicesNative {
    param($Class)
    if ($null -eq (Get-Module -Name 'PC-AI.Common' -ErrorAction SilentlyContinue)) {
        return $null
    }
    $hwType = Resolve-HardwareNativeModuleType
    if ($null -eq $hwType) {
        return $null
    }
    try {
        if ($hwType::IsAvailable) {
            return $hwType::GetPnpDevicesJson($Class)
        }
    }
    catch {
        Write-Verbose "Native PnP query failed: $($_.Exception.Message)"
    }
    return $null
}
