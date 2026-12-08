#Requires -Version 5.1
function Invoke-UsbWslListProcess {
    [CmdletBinding()]
    param(
        [string]$ExecutablePath = (Get-Command wsl.exe -CommandType Application -ErrorAction Stop | Select-Object -First 1).Path,
        [string]$Arguments = '-l -v'
    )

    # Redirected WSL administrative output defaults to UTF-16LE. Keep the
    # capture independent of the user's console codepage and WSL_UTF8 setting.
    $startInfo = [Diagnostics.ProcessStartInfo]::new($ExecutablePath, $Arguments)
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.StandardOutputEncoding = [Text.Encoding]::Unicode
    $startInfo.StandardErrorEncoding = [Text.Encoding]::Unicode
    $startInfo.EnvironmentVariables.Remove('WSL_UTF8')

    $process = [Diagnostics.Process]::Start($startInfo)
    try {
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        $process.WaitForExit()
        [PSCustomObject]@{
            ExitCode = $process.ExitCode
            Stdout = $stdout.GetAwaiter().GetResult()
            Stderr = $stderr.GetAwaiter().GetResult()
        }
    }
    finally {
        $process.Dispose()
    }
}

<#
.SYNOPSIS
    Gets complete USB/WSL status

.DESCRIPTION
    Returns comprehensive status including WSL distributions, USB devices,
    usbipd service status, and WSL usbip client status.
    A failed WSL listing sets Severity to Warning. USB enumeration and the
    service check still run, and the WSL client probe needs a reported default.

.EXAMPLE
    Get-UsbWSLStatus
    Returns full status information

.OUTPUTS
    PSCustomObject with status information
#>
function Get-UsbWSLStatus {
    [CmdletBinding()]
    [OutputType([PSCustomObject])]
    param()

    $result = [PSCustomObject]@{
        WSLDistributions = @()
        UsbDevices       = @()
        UsbIpdService    = $null
        UsbIpClient      = $null
        Severity         = 'OK'
    }

    Write-Host "=== USB/WSL Status ===" -ForegroundColor Cyan
    Write-Host ""

    # Get WSL distributions
    Write-Host "WSL Distributions:" -ForegroundColor Yellow
    try {
        $listing = Invoke-UsbWslListProcess
        if ($listing.ExitCode -ne 0) {
            $details = if ($listing.Stderr) { $listing.Stderr.Trim() } else { $listing.Stdout.Trim() }
            throw "wsl --list --verbose exited with code $($listing.ExitCode). $details"
        }
        Write-Host $listing.Stdout.TrimEnd()

        $lines = $listing.Stdout -split '\r?\n' | Where-Object { $_.Trim() -and $_ -notmatch '^\s*NAME\s+STATE\s+VERSION' }
        foreach ($line in $lines) {
            if ($line -match '^\s*(\*?)\s*(\S+)\s+(\S+)\s+(\d+)') {
                $result.WSLDistributions += [PSCustomObject]@{
                    Name      = $matches[2]
                    State     = $matches[3]
                    Version   = [int]$matches[4]
                    IsDefault = $matches[1] -eq '*'
                }
            }
        }
    }
    catch {
        Write-Warning "Could not get WSL distributions: $_"
        $result.Severity = 'Warning'
    }

    Write-Host ""

    # Get USB devices
    Write-Host "USB Devices:" -ForegroundColor Yellow
    $result.UsbDevices = Get-UsbDeviceList
    if ($result.UsbDevices) {
        $result.UsbDevices | Format-Table -AutoSize | Out-String | Write-Host
    }
    else {
        Write-Host "  No USB devices found or enumeration failed"
    }

    Write-Host ""

    # Check usbipd service
    Write-Host "usbipd Service:" -ForegroundColor Yellow
    $service = Get-Service usbipd -ErrorAction SilentlyContinue
    if ($service) {
        $result.UsbIpdService = [PSCustomObject]@{
            Status    = $service.Status
            StartType = $service.StartType
        }
        Write-Host "  Status: $($service.Status)"
        Write-Host "  StartType: $($service.StartType)"

        if ($service.Status -ne 'Running') {
            $result.Severity = 'Warning'
        }
    }
    else {
        Write-Warning "  usbipd service not found - reinstall usbipd-win"
        $result.Severity = 'Warning'
    }

    Write-Host ""

    # Check WSL usbip client
    Write-Host "WSL usbip client:" -ForegroundColor Yellow
    $defaultDistro = $result.WSLDistributions | Where-Object { $_.IsDefault } | Select-Object -First 1
    if ($defaultDistro) {
        try {
            $usbipVersion = wsl -d $defaultDistro.Name -- bash -c "usbip version 2>&1" 2>&1
            if ($LASTEXITCODE -eq 0) {
                $result.UsbIpClient = $usbipVersion
                Write-Host "  $usbipVersion" -ForegroundColor Green
            }
            else {
                Write-Warning "  usbip not found - run: wsl -- sudo apt install linux-tools-generic"
                $result.Severity = 'Warning'
            }
        }
        catch {
            Write-Warning "  Could not check usbip client: $_"
        }
    }

    Write-Host ""
    return $result
}
