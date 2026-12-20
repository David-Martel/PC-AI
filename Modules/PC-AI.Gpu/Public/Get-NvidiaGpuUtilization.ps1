#Requires -Version 5.1
<#
.SYNOPSIS
    Returns a real-time utilization snapshot for each installed NVIDIA GPU.

.DESCRIPTION
    Queries nvidia-smi.exe with CSV output to capture the current utilization,
    memory usage, temperature, power draw, and fan speed for all GPUs (or a
    specific GPU when -Index is supplied).

    This function is optimized for polling scenarios: it performs a single
    nvidia-smi invocation and returns all GPU data in one call. Use -Continuous
    with -IntervalSeconds to run a polling loop until the user presses Ctrl+C.

    When nvidia-smi is unavailable the function writes a warning and returns an
    empty array; there is no CIM fallback for real-time utilization metrics.

.PARAMETER Index
    When specified, return utilization for only the GPU at this nvidia-smi index
    (0-based). When omitted all GPUs are returned.

.PARAMETER Continuous
    When specified, poll nvidia-smi repeatedly at -IntervalSeconds intervals and
    write each snapshot to the pipeline. Press Ctrl+C to stop.

.PARAMETER IntervalSeconds
    Polling interval in seconds when -Continuous is active. Minimum 1, default 2.

.OUTPUTS
    PSCustomObject[] with properties:
      Index          - nvidia-smi GPU index (integer)
      Name           - GPU display name
      GpuUtilization - Compute utilization percentage (integer, 0-100)
      MemoryUsedMB   - Currently used VRAM in MiB (integer)
      MemoryTotalMB  - Total VRAM in MiB (integer)
      Temperature    - GPU core temperature in degrees Celsius (integer)
      PowerDraw      - Current power draw in watts (decimal), or $null
      FanSpeed       - Fan speed percentage (integer), or $null
      Timestamp      - DateTime of this snapshot

.EXAMPLE
    Get-NvidiaGpuUtilization
    Returns a single snapshot of all GPU utilization metrics.

.EXAMPLE
    Get-NvidiaGpuUtilization -Index 1
    Returns current utilization for GPU at index 1.

.EXAMPLE
    Get-NvidiaGpuUtilization -Continuous -IntervalSeconds 5
    Polls and outputs GPU utilization every 5 seconds until Ctrl+C.
#>
function Get-NvidiaGpuUtilization {
    [CmdletBinding()]
    [OutputType([PSCustomObject[]])]
    param(
        [Parameter()]
        [ValidateRange(0, 15)]
        [int]$Index = -1,

        [Parameter()]
        [switch]$Continuous,

        [Parameter()]
        [ValidateRange(1, 3600)]
        [int]$IntervalSeconds = 2
    )

    $ErrorActionPreference = 'Stop'

    # Helper scriptblock — queries live utilization directly via NVML FFI.
    # Returns @{ Ok = $true; Items = @(...) } on authoritative answer (including 0 GPUs),
    # or @{ Ok = $false } when unavailable/errored so the caller falls back to nvidia-smi.
    $queryNvmlBlock = {
        param($filterIndex)

        $coreDll = Resolve-PcaiCoreLibDll
        if (-not $coreDll) {
            return @{ Ok = $false; Items = @() }
        }

        try {
            $t = Initialize-NvmlInteropType -DllPath $coreDll
            $count = $t::pcai_gpu_count()
            if ($count -le 0) {
                Write-Verbose "NVML FFI utilization: pcai_gpu_count returned $count — falling back to nvidia-smi."
                return @{ Ok = $false; Items = @() }
            }

            if ($filterIndex -ge $count) {
                return @{ Ok = $true; Items = @() }
            }

            $infoByIndex = @{}
            $infoPtr = $t::pcai_gpu_info_json()
            $infoJson = $t::MarshalAndFree($infoPtr)
            if ($infoJson -and $infoJson -ne '[]') {
                foreach ($g in @($infoJson | ConvertFrom-Json)) {
                    $infoByIndex[[int]$g.index] = $g
                }
            }

            $indices = if ($filterIndex -ge 0) { @($filterIndex) } else { 0..($count - 1) }
            $timestamp = [datetime]::Now
            $snapshots = [System.Collections.Generic.List[PSCustomObject]]::new()

            foreach ($idx in $indices) {
                $utilPtr = $t::pcai_gpu_utilization_json([uint32]$idx)
                $utilJson = $t::MarshalAndFree($utilPtr)
                if (-not $utilJson) {
                    Write-Verbose "NVML FFI utilization: null JSON for GPU $idx — falling back to nvidia-smi."
                    return @{ Ok = $false; Items = @() }
                }

                $u = $utilJson | ConvertFrom-Json
                # Older pre-nullable DLLs omitted fan_speed_pct and defaulted sensor errors to 0.
                # Fall back to nvidia-smi rather than publishing false 0 C / 0 W measurements.
                $hasNullableSensors = $null -ne $u.PSObject.Properties['fan_speed_pct']
                if (-not $hasNullableSensors -and ($u.temperature_c -eq 0 -or $u.power_draw_watts -eq 0)) {
                    Write-Verbose "NVML FFI utilization: legacy DLL returned zeroed sensor field for GPU $idx — falling back to nvidia-smi."
                    return @{ Ok = $false; Items = @() }
                }
                $info = $infoByIndex[$idx]
                $memUsed = [int]$u.memory_used_mb
                $memTotal = if ($null -ne $info -and $info.memory_total_mb -gt 0) {
                    [int]$info.memory_total_mb
                } else {
                    [int]($u.memory_used_mb + $u.memory_free_mb)
                }
                $temperature = if ($null -ne $u.temperature_c) { [int]$u.temperature_c } else { $null }
                $powerDraw = if ($null -ne $u.power_draw_watts) { [decimal]$u.power_draw_watts } else { $null }
                $fan = if ($hasNullableSensors) {
                    if ($null -ne $u.fan_speed_pct) { [int]$u.fan_speed_pct } else { $null }
                } elseif ($null -ne $info -and $null -ne $info.fan_speed_pct -and [int]$info.fan_speed_pct -gt 0) {
                    [int]$info.fan_speed_pct
                } else {
                    $null
                }
                $gpuName = if ($null -ne $info -and -not [string]::IsNullOrEmpty($info.name)) {
                    [string]$info.name
                } else {
                    "GPU $idx"
                }

                $snapshots.Add([PSCustomObject]@{
                    Index          = $idx
                    Name           = $gpuName
                    GpuUtilization = [int]$u.gpu_util_pct
                    MemoryUsedMB   = $memUsed
                    MemoryTotalMB  = $memTotal
                    Temperature    = $temperature
                    PowerDraw      = $powerDraw
                    FanSpeed       = $fan
                    Timestamp      = $timestamp
                    Source         = 'nvml-ffi'
                })
            }

            return @{ Ok = $true; Items = @($snapshots) }
        }
        catch {
            Write-Verbose "NVML FFI utilization query failed: $($_.Exception.Message) — falling back to nvidia-smi."
            return @{ Ok = $false; Items = @() }
        }
    }

    # --- Locate nvidia-smi (fallback when NVML FFI is unavailable) ---
    $findNvidiaSmi = {
        $smiCandidates = @(
            'nvidia-smi.exe',
            'C:\Windows\System32\nvidia-smi.exe',
            'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe'
        )
        foreach ($candidate in $smiCandidates) {
            if (Get-Command -Name $candidate -ErrorAction SilentlyContinue) {
                return $candidate
            }
            if (Test-Path $candidate -ErrorAction SilentlyContinue) {
                return $candidate
            }
        }
        return $null
    }

    # Helper scriptblock — performs one query and returns result objects
    $queryBlock = {
        param($smi, $filterIndex)

        $queryFields = 'index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,fan.speed'
        $smiArgs     = @(
            ('--query-gpu={0}' -f $queryFields),
            '--format=csv,noheader,nounits'
        )

        # Reset before the call. $LASTEXITCODE is process-wide and sticky: it
        # holds the exit code of the last NATIVE command run anywhere in this
        # session, and nothing clears it. Without this, any earlier native
        # command that happened to fail makes the check below fire and this
        # function report "no GPUs" while blaming an exit code that never came
        # from nvidia-smi -- a silent false negative in a diagnostics tool,
        # which is worse than an error. Its sibling Get-NvidiaGpuInventory
        # survives the same staleness only because it falls back to CIM instead
        # of returning empty.
        $global:LASTEXITCODE = 0
        $rawLines = & $smi @smiArgs 2>&1
        $smiExitCode = $LASTEXITCODE
        if ($null -ne $smiExitCode -and $smiExitCode -ne 0) {
            Write-Warning "nvidia-smi utilization query exited with code $smiExitCode."
            return @()
        }

        $snapshots = [System.Collections.Generic.List[PSCustomObject]]::new()
        $timestamp = [datetime]::Now

        $headerFields = @('Index', 'Name', 'Utilization', 'MemoryUsed', 'MemoryTotal', 'Temperature', 'Power', 'Fan')

        # Filter out empty lines and noise before parsing CSV
        $sanitizedLines = @($rawLines | Where-Object { $_.Trim() -ne '' })
        if ($sanitizedLines.Count -eq 0) {
            Write-Verbose 'nvidia-smi returned no data lines.'
            return @()
        }

        # Use ConvertFrom-Csv to handle commas within fields (e.g. in GPU names)
        $csvData = $sanitizedLines | ConvertFrom-Csv -Header $headerFields

        foreach ($row in $csvData) {
            $gpuIndex = [int]$row.Index

            if ($filterIndex -ge 0 -and $gpuIndex -ne $filterIndex) {
                continue
            }

            # Parse numeric fields; treat "[Not Supported]" and other non-digits as $null
            $gpuUtil  = if ($row.Utilization -match '^\d+$')   { [int]$row.Utilization }   else { $null }
            $memUsed  = if ($row.MemoryUsed  -match '^\d+$')   { [int]$row.MemoryUsed }    else { $null }
            $memTotal = if ($row.MemoryTotal -match '^\d+$')   { [int]$row.MemoryTotal }   else { $null }
            $temp     = if ($row.Temperature -match '^\d+$')   { [int]$row.Temperature }   else { $null }
            $power    = if ($row.Power       -match '^\d+(\.\d+)?$') { [decimal]$row.Power } else { $null }
            $fan      = if ($row.Fan         -match '^\d+$')   { [int]$row.Fan }           else { $null }

            $snapshots.Add([PSCustomObject]@{
                Index          = $gpuIndex
                Name           = $row.Name.Trim()
                GpuUtilization = $gpuUtil
                MemoryUsedMB   = $memUsed
                MemoryTotalMB  = $memTotal
                Temperature    = $temp
                PowerDraw      = $power
                FanSpeed       = $fan
                Timestamp      = $timestamp
                Source         = 'nvidia-smi'
            })
        }

        return @($snapshots)
    }

    $runOnce = {
        $nvmlResult = & $queryNvmlBlock $Index
        if ($nvmlResult.Ok) {
            return @($nvmlResult.Items)
        }

        $nvidiaSmi = & $findNvidiaSmi
        if (-not $nvidiaSmi) {
            Write-Warning 'nvidia-smi.exe not found. Real-time GPU utilization is unavailable without the NVIDIA driver.'
            return @()
        }

        return @(& $queryBlock $nvidiaSmi $Index)
    }

    try {
        if ($Continuous) {
            Write-Verbose "Starting continuous GPU utilization polling every $IntervalSeconds second(s). Press Ctrl+C to stop."
            $firstSnapshot = & $runOnce
            foreach ($item in $firstSnapshot) {
                Write-Output $item
            }
            if (@($firstSnapshot).Count -eq 0 -and -not (& $findNvidiaSmi)) {
                return
            }
            while ($true) {
                Start-Sleep -Seconds $IntervalSeconds
                $snapshot = & $runOnce
                foreach ($item in $snapshot) {
                    Write-Output $item
                }
            }
        }
        else {
            return & $runOnce
        }
    }
    catch [System.Management.Automation.PipelineStoppedException] {
        # Ctrl+C in -Continuous mode — clean exit
        Write-Verbose 'GPU utilization polling stopped by user.'
    }
    catch {
        Write-Error "Get-NvidiaGpuUtilization failed: $($_.Exception.Message)"
        return @()
    }
}
