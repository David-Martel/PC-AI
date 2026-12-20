#Requires -Version 5.1
<#
.SYNOPSIS
    Gets USB device and controller status

.DESCRIPTION
    Queries all USB devices and controllers, identifying any with errors.
    Useful for diagnosing USB connectivity and driver issues.

.PARAMETER OnlyErrors
    Only return devices with errors

.PARAMETER Filter
    Filter by device name pattern

.EXAMPLE
    Get-UsbStatus
    Returns all USB devices and their status

.EXAMPLE
    Get-UsbStatus -OnlyErrors
    Returns only USB devices with errors

.OUTPUTS
    PSCustomObject[] with properties: Name, PNPClass, Status, ErrorCode, ErrorDescription, Severity
#>
function Get-UsbStatus {
    [CmdletBinding()]
    [OutputType([PSCustomObject[]])]
    param(
        [Parameter()]
        [switch]$OnlyErrors,

        [Parameter()]
        [string]$Filter
    )

    try {
        $results = @()
        $nativeAvailable = $false

        $json = $null
        try {
            $json = Get-HardwarePnpDevicesNative -Class 'USB'
            if ($json) {
                $nativeDevices = $json | ConvertFrom-Json -ErrorAction Stop
                foreach ($dev in @($nativeDevices)) {
                    if ($Filter -and $dev.name -notlike "*$Filter*") {
                        continue
                    }
                    $errorCode = if ($null -ne $dev.PSObject.Properties['config_error_code'] -and $null -ne $dev.config_error_code) {
                        [int]$dev.config_error_code
                    } elseif ($null -ne $dev.PSObject.Properties['problem_code'] -and $null -ne $dev.problem_code) {
                        [int]$dev.problem_code
                    } else {
                        0
                    }
                    if ($OnlyErrors -and $errorCode -eq 0) {
                        continue
                    }
                    $pnpClass = if ($null -ne $dev.PSObject.Properties['pnp_class'] -and -not [string]::IsNullOrEmpty($dev.pnp_class)) {
                        $dev.pnp_class
                    } elseif ($null -ne $dev.PSObject.Properties['class_name'] -and -not [string]::IsNullOrEmpty($dev.class_name)) {
                        $dev.class_name
                    } else {
                        'USB'
                    }
                    $errorDesc = if ($null -ne $dev.PSObject.Properties['error_summary'] -and -not [string]::IsNullOrEmpty($dev.error_summary)) {
                        $dev.error_summary
                    } else {
                        Format-DeviceErrorCode -ErrorCode $errorCode
                    }
                    $results += [PSCustomObject]@{
                        Name             = $dev.name
                        PNPClass         = $pnpClass
                        Status           = $dev.status
                        ErrorCode        = $errorCode
                        ErrorDescription = $errorDesc
                        Severity         = Get-SeverityFromErrorCode -ErrorCode $errorCode
                        DeviceID         = $dev.device_id
                        Manufacturer     = $dev.manufacturer
                    }
                }
                $nativeAvailable = $true
            }
        }
        catch {
            Write-Verbose "Native USB PnP query failed ($($_.Exception.Message)), falling back to CIM."
            $results = @()
            $nativeAvailable = $false
        }

        if (-not $nativeAvailable) {
            Write-Verbose 'Native USB PnP query unavailable, using CIM fallback.'
            $query = Get-CimInstance -ClassName Win32_PnPEntity -ErrorAction Stop |
                Where-Object { $_.PNPClass -eq 'USB' -or $_.Name -like '*USB*' }

            if ($Filter) {
                $query = $query | Where-Object { $_.Name -like "*$Filter*" }
            }

            if ($OnlyErrors) {
                $query = $query | Where-Object { $_.ConfigManagerErrorCode -ne 0 }
            }

            $results = $query | ForEach-Object {
                $severity = Get-SeverityFromErrorCode -ErrorCode $_.ConfigManagerErrorCode

                [PSCustomObject]@{
                    Name             = $_.Name
                    PNPClass         = $_.PNPClass
                    Status           = $_.Status
                    ErrorCode        = $_.ConfigManagerErrorCode
                    ErrorDescription = Format-DeviceErrorCode -ErrorCode $_.ConfigManagerErrorCode
                    Severity         = $severity
                    DeviceID         = $_.DeviceID
                    Manufacturer     = $_.Manufacturer
                }
            }
        }

        return $results | Sort-Object -Property @{Expression = 'ErrorCode'; Descending = $true}, Name

    }
    catch {
        Write-Error "Failed to query USB devices: $($_.Exception.Message)"
        return @()
    }
}
