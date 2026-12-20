#Requires -Version 5.1
<#
.SYNOPSIS
    Gets disk health status including SMART information

.DESCRIPTION
    Queries disk drives for model, status, and health information.
    Uses both WMI/CIM and wmic for comprehensive status.

.PARAMETER IncludePartitions
    Include partition information for each disk

.EXAMPLE
    Get-DiskHealth
    Returns disk health status for all drives

.EXAMPLE
    Get-DiskHealth -IncludePartitions
    Returns disk health with partition details

.OUTPUTS
    PSCustomObject[] with properties: Model, Status, MediaType, Size, Partitions, Severity
#>
function Get-DiskHealth {
    [CmdletBinding()]
    [OutputType([PSCustomObject[]])]
    param(
        [Parameter()]
        [switch]$IncludePartitions
    )

    try {
        # Use a List to avoid O(N^2) array reallocation from += in loops
        $resultList = [System.Collections.Generic.List[PSCustomObject]]::new()
        $nativeAvailable = $false

        # Attempt to use Native Core if available
        $json = Get-HardwareDiskHealthNative
        if ($json) {
            $nativeDisks = $json | ConvertFrom-Json
            foreach ($disk in $nativeDisks) {
                # Older native bundles only queried SMART capability and emitted
                # a passing status. Require explicit measured-health provenance.
                $hasMeasuredHealth = $null -ne $disk.PSObject.Properties['health_data_available'] -and
                    $disk.health_data_available -eq $true -and
                    $null -ne $disk.PSObject.Properties['smart_status_ok'] -and
                    $null -ne $disk.smart_status_ok
                $resultList.Add([PSCustomObject]@{
                    Model          = $disk.model
                    Status         = if ($hasMeasuredHealth) { $disk.status } else { 'Unknown' }
                    MediaType      = 'Fixed hard disk media' # Native focuses on physical drives
                    InterfaceType  = 'Native'
                    SizeGB         = 0 # To be supplemented by CIM if needed
                    Partitions     = 0
                    Severity       = if ($hasMeasuredHealth) { $disk.severity } else { 'Warning' }
                    DeviceID       = $disk.device_id
                    SerialNumber   = $disk.serial_number
                    IsSmartOK      = if ($hasMeasuredHealth) { $disk.smart_status_ok } else { $null }
                    IsSmartCapable = $disk.smart_capable
                    HealthDataAvailable = $hasMeasuredHealth
                    HealthSource = if ($null -ne $disk.PSObject.Properties['health_source']) {
                        $disk.health_source
                    } else { 'Legacy native capability probe; measured health unavailable' }
                })
            }
            $nativeAvailable = $true
        }

        # Supplement or fallback with CIM information.
        # -ErrorAction Stop, not SilentlyContinue: failing to enumerate
        # Win32_DiskDrive means we could not look at the disks at all, which is
        # not the same as "the disks are fine". Swallowing it here returned a
        # partial or empty report that read as a clean bill of health, and also
        # meant the caller's own -ErrorAction Stop was ignored because nothing
        # ever reached the catch below. Unlike Get-WinEvent there is no benign
        # "nothing found" error for this query, so anything raised here is real.
        $cimDisks = Get-CimInstance -ClassName Win32_DiskDrive -ErrorAction Stop

        if ($nativeAvailable) {
            # Supplement native results with CIM metadata (Size, Partitions, etc.)
            foreach ($res in $resultList) {
                $cimDisk = @($cimDisks | Where-Object { $_.DeviceID -eq $res.DeviceID }) | Select-Object -First 1
                if (-not $cimDisk -and -not [string]::IsNullOrWhiteSpace($res.Model)) {
                    $modelMatches = @($cimDisks | Where-Object { $_.Model -eq $res.Model })
                    if ($modelMatches.Count -eq 1) {
                        $cimDisk = $modelMatches[0]
                    }
                }
                if ($cimDisk) {
                    $res.Model = $cimDisk.Model
                    $res.SizeGB = if ($cimDisk.Size) { [math]::Round($cimDisk.Size / 1GB, 2) } else { 0 }
                    $res.Partitions = $cimDisk.Partitions
                    $res.MediaType = $cimDisk.MediaType
                    $res.InterfaceType = $cimDisk.InterfaceType
                }
            }
        } else {
            # Fallback to pure PowerShell implementation
            Write-Verbose 'Native DiskHealth unavailable, using CIM fallback.'

            # Get SMART status via wmic (legacy fallback)
            $smartStatus = @{}
            try {
                $wmicOutput = wmic diskdrive get model, status 2>&1
                if ($wmicOutput) {
                    $lines = $wmicOutput -split "`n" | Where-Object { $_.Trim() -and $_ -notmatch '^Model\s+Status' }
                    foreach ($line in $lines) {
                        if ($line -match '(.+?)\s+(OK|Pred Fail|FAILING|Unknown|CAUTION)\s*$') {
                            $smartStatus[$matches[1].Trim()] = $matches[2].Trim()
                        }
                    }
                }
            } catch { Write-Verbose "Legacy WMIC disk status unavailable: $($_.Exception.Message)" }

            foreach ($disk in $cimDisks) {
                $status = if ($smartStatus.ContainsKey($disk.Model)) { $smartStatus[$disk.Model] } elseif ($disk.Status) { $disk.Status } else { 'Unknown' }
                $severity = switch ($status) {
                    { $_ -in @('Pred Fail', 'FAILING', 'PREDICTED FAIL') } { 'Critical' }
                    { $_ -in @('CAUTION', 'Unknown') } { 'Warning' }
                    default { 'OK' }
                }

                $resultList.Add([PSCustomObject]@{
                    Model         = $disk.Model
                    Status        = $status
                    MediaType     = $disk.MediaType
                    InterfaceType = $disk.InterfaceType
                    SizeGB        = if ($disk.Size) { [math]::Round($disk.Size / 1GB, 2) } else { 0 }
                    Partitions    = $disk.Partitions
                    Severity      = $severity
                    HealthDataAvailable = $false
                    HealthSource  = 'Legacy WMIC/CIM operational status; SMART health not measured'
                    IsSmartOK     = $null
                    DeviceID      = $disk.DeviceID
                    SerialNumber  = $disk.SerialNumber
                })
            }
        }

        if ($IncludePartitions) {
            # Hoist the partition query outside the loop; filter by DiskIndex in memory
            $allPartitions = Get-CimInstance -ClassName Win32_DiskPartition -ErrorAction SilentlyContinue
            foreach ($res in $resultList) {
                if ($res.DeviceID -match 'PhysicalDrive(\d+)') {
                    $index = [int]$matches[1]
                    $partitions = $allPartitions | Where-Object { $_.DiskIndex -eq $index }
                    $res | Add-Member -NotePropertyName 'PartitionDetails' -NotePropertyValue $partitions
                }
            }
        }

        $results = $resultList

        return $results | Sort-Object -Property @{Expression = 'Severity'; Descending = $true }, Model

    } catch {
        Write-Error "Failed to query disk health: $($_.Exception.Message)"
        return @()
    }
}

function Get-HardwareDiskHealthNative {
    if ($null -ne (Get-Module -Name 'PC-AI.Common' -ErrorAction SilentlyContinue) -and [PcaiNative.HardwareModule]::IsAvailable) {
        return [PcaiNative.HardwareModule]::GetDiskHealthJson()
    }
    return $null
}
