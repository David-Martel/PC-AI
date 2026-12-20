<#
.SYNOPSIS
Capture bounded Windows Packet Monitor (Pktmon) packets for USB4NET debugging.
.DESCRIPTION
Plans by default. Apply in elevated Windows PowerShell to capture bounded packet prefixes via
the built-in pktmon.exe utility (no Npcap required). The default 128-byte
prefix may include application payload, and larger values up to 1514 bytes
can capture full Ethernet frames. Output stays in the supplied report directory. Each invocation owns a unique
session filename; existing files are never overwritten. Refuses to start or
stop a capture when pktmon reports an already-running session. DryRun and
WhatIf create no files, native processes, captures, or sleeps.
.EXAMPLE
./Invoke-Usb4PktmonCapture.ps1 -ReportDirectory C:/Reports/usb4 -DryRun
.EXAMPLE
./Invoke-Usb4PktmonCapture.ps1 -ReportDirectory C:/Reports/usb4 -DurationSeconds 5 -ConvertToPcapng -Apply
.LINK
https://learn.microsoft.com/en-us/windows-server/networking/technologies/pktmon/pktmon
#>
#Requires -Version 7.0
[CmdletBinding(SupportsShouldProcess, PositionalBinding = $false)]
param(
    [string]$ReportDirectory,
    [ValidateRange(1, 60)][int]$DurationSeconds = 5,
    [ValidateRange(16, 256)][int]$MaxMegabytes = 64,
    [ValidateRange(64, 1514)][int]$PacketSize = 128,
    [ValidateRange(1, 65535)][Nullable[int]]$ComponentId = $null,
    [ValidateSet('all', 'flow', 'drop')][string]$CaptureType = 'all',
    [switch]$ConvertToPcapng,
    [switch]$Apply,
    [switch]$DryRun,
    [Alias('h', 'help')][switch]$ShowHelp,
    [Parameter(ValueFromRemainingArguments)][string[]]$RemainingArguments
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Test-Usb4PktmonAdministrator {
    [CmdletBinding()]
    [OutputType([bool])]
    param()
    if (-not $IsWindows) { return $false }
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    try {
        $principal = [Security.Principal.WindowsPrincipal]::new($identity)
        return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    }
    finally { $identity.Dispose() }
}

function Invoke-Usb4PktmonNative {
    [CmdletBinding()]
    param([string]$FilePath, [string[]]$Arguments, [string]$WorkingDirectory, [int]$TimeoutSeconds = 30)
    . (Join-Path $PSScriptRoot 'Invoke-VigilBoundedProcess.ps1')
    try {
        $result = Invoke-VigilBoundedProcess -FilePath $FilePath -Arguments $Arguments -WorkingDirectory $WorkingDirectory -TimeoutSeconds $TimeoutSeconds
        return [pscustomobject]@{ ExitCode = $result.ExitCode; StandardOutput = $result.Stdout; StandardError = $result.Stderr }
    }
    catch {
        return [pscustomobject]@{ ExitCode = -1; StandardOutput = ''; StandardError = $_.Exception.GetBaseException().Message }
    }
}

function Invoke-Usb4PktmonCommand {
    [CmdletBinding()]
    param([object]$Command, [string]$Directory, [string]$LogPath)
    $result = Invoke-Usb4PktmonNative -FilePath $Command.FilePath -Arguments $Command.Arguments -WorkingDirectory $Directory
    [ordered]@{
        TimestampUtc   = [DateTime]::UtcNow.ToString('o')
        FilePath       = $Command.FilePath
        Arguments      = $Command.Arguments
        ExitCode       = $result.ExitCode
        StandardOutput = $result.StandardOutput
        StandardError  = $result.StandardError
    } | ConvertTo-Json -Compress -Depth 4 | Add-Content -LiteralPath $LogPath -Encoding utf8
    if ($result.ExitCode -ne 0) {
        throw "$($Command.FilePath) exited $($result.ExitCode): $($result.StandardError) $($result.StandardOutput)"
    }
    return $result
}

function New-Usb4PktmonSessionId {
    [CmdletBinding()]
    [OutputType([string])]
    param()
    return [Guid]::NewGuid().ToString('N')
}

function Invoke-Usb4PktmonCaptureMain {
    [CmdletBinding(SupportsShouldProcess)]
    param(
        [string]$Directory,
        [ValidateRange(1, 60)][int]$Seconds = 5,
        [ValidateRange(16, 256)][int]$Megabytes = 64,
        [ValidateRange(64, 1514)][int]$SizeBytes = 128,
        [ValidateRange(1, 65535)][Nullable[int]]$TargetComponentId = $null,
        [ValidateSet('all', 'flow', 'drop')][string]$CaptureMode = 'all',
        [switch]$EnableConvertToPcapng,
        [switch]$EnableApply,
        [switch]$IsDryRun
    )

    $id = New-Usb4PktmonSessionId
    $name = "pcai-usb4-pktmon-$id"
    $directoryPath = $(if ($Directory) { [IO.Path]::GetFullPath($Directory) } else { $null })
    $paths = [ordered]@{}
    foreach ($entry in @(
            @('Etl', '.etl'),
            @('Pcapng', '.pcapng'),
            @('NativeLog', '.native.jsonl'))) {
        $paths[$entry[0]] = $(if ($directoryPath) { Join-Path $directoryPath ($name + $entry[1]) } else { $name + $entry[1] })
    }

    $compSelector = $(if ($null -ne $TargetComponentId) { "$TargetComponentId" } else { 'nics' })
    $convertArgs = [Collections.Generic.List[string]]::new()
    $convertArgs.Add('etl2pcap')
    $convertArgs.Add($paths.Etl)
    $convertArgs.Add('--out')
    $convertArgs.Add($paths.Pcapng)
    if ($CaptureMode -ieq 'drop') { $convertArgs.Add('--drop-only') }
    if ($null -ne $TargetComponentId) {
        $convertArgs.Add('--component-id')
        $convertArgs.Add("$TargetComponentId")
    }

    $commands = [ordered]@{
        Status = [pscustomobject]@{
            FilePath  = 'pktmon.exe'
            Arguments = @('status')
        }
        Start  = [pscustomobject]@{
            FilePath  = 'pktmon.exe'
            Arguments = @(
                'start', '--capture',
                '--comp', $compSelector,
                '--type', $CaptureMode,
                '--pkt-size', "$SizeBytes",
                '--file-name', $paths.Etl,
                '--file-size', "$Megabytes",
                '--log-mode', 'circular'
            )
        }
        Stop   = [pscustomobject]@{
            FilePath  = 'pktmon.exe'
            Arguments = @('stop')
        }
    }
    if ($EnableConvertToPcapng) {
        $commands['Convert'] = [pscustomobject]@{
            FilePath  = 'pktmon.exe'
            Arguments = $convertArgs.ToArray()
        }
    }

    $metadata = [ordered]@{
        Applied         = $false
        State           = 'Planned'
        SessionName     = $name
        DurationSeconds = $Seconds
        MaxMegabytes    = $Megabytes
        PacketSize      = $SizeBytes
        ComponentId     = $TargetComponentId
        CaptureType     = $CaptureMode
        ConvertToPcapng = [bool]$EnableConvertToPcapng
        ReportDirectory = $directoryPath
        Paths           = [pscustomobject]$paths
        Commands        = [pscustomobject]$commands
    }

    if (-not $EnableApply -or $IsDryRun) { return [pscustomobject]$metadata }
    if (-not $PSCmdlet.ShouldProcess($directoryPath, "Capture $Seconds seconds of bounded Pktmon packets")) {
        return [pscustomobject]$metadata
    }
    if (-not $directoryPath) { throw 'Apply requires an explicit ReportDirectory.' }
    if (-not (Test-Usb4PktmonAdministrator)) { throw 'Apply requires elevated Windows PowerShell.' }
    if (Test-Path -LiteralPath $directoryPath -PathType Leaf) { throw 'ReportDirectory is a file.' }

    $checkedPaths = [Collections.Generic.List[string]]::new()
    $checkedPaths.Add($paths.Etl)
    $checkedPaths.Add($paths.NativeLog)
    if ($EnableConvertToPcapng) { $checkedPaths.Add($paths.Pcapng) }
    foreach ($path in $checkedPaths) {
        if (Test-Path -LiteralPath $path) { throw "Refusing to overwrite existing artifact $path." }
    }

    $null = New-Item -ItemType Directory -Path $directoryPath -Force
    $log = [IO.File]::Open($paths.NativeLog, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
    $log.Dispose()

    $statusResult = Invoke-Usb4PktmonCommand -Command $commands.Status -Directory $directoryPath -LogPath $paths.NativeLog
    if ($statusResult.StandardOutput -notmatch '(?i)not running') {
        throw 'Pktmon is already running; refusing to overwrite or stop an active packet capture session.'
    }

    $startSucceeded = $false
    $startAttempted = $false
    $failure = $null
    $cleanupErrors = [Collections.Generic.List[string]]::new()
    try {
        $startAttempted = $true
        $null = Invoke-Usb4PktmonCommand -Command $commands.Start -Directory $directoryPath -LogPath $paths.NativeLog
        $startSucceeded = $true
        Start-Sleep -Seconds $Seconds
    }
    catch { $failure = $_.Exception.Message }
    finally {
        $shouldStop = $startSucceeded
        if (-not $shouldStop -and $startAttempted) {
            # Verify ownership before calling global `pktmon stop` after a failed start,
            # so a racing foreign session is never stopped.
            try {
                $postStatus = Invoke-Usb4PktmonCommand -Command $commands.Status -Directory $directoryPath -LogPath $paths.NativeLog
                $etlLeaf = [IO.Path]::GetFileName($paths.Etl)
                if ($postStatus.StandardOutput -notmatch '(?i)not running' -and
                    ($postStatus.StandardOutput.IndexOf($paths.Etl, [StringComparison]::OrdinalIgnoreCase) -ge 0 -or
                        $postStatus.StandardOutput.IndexOf($etlLeaf, [StringComparison]::OrdinalIgnoreCase) -ge 0)) {
                    $shouldStop = $true
                }
            }
            catch { $cleanupErrors.Add($_.Exception.Message) }
        }
        if ($shouldStop) {
            try { $null = Invoke-Usb4PktmonCommand -Command $commands.Stop -Directory $directoryPath -LogPath $paths.NativeLog }
            catch { $cleanupErrors.Add($_.Exception.Message) }
        }
    }

    if ($failure -or $cleanupErrors.Count) {
        throw "Pktmon capture failed. $failure $($cleanupErrors -join ' ') Native log: $($paths.NativeLog)"
    }
    if (-not (Test-Path -LiteralPath $paths.Etl -PathType Leaf) -or (Get-Item -LiteralPath $paths.Etl).Length -eq 0) {
        throw 'pktmon produced no nonempty ETL.'
    }
    if ($EnableConvertToPcapng) {
        $null = Invoke-Usb4PktmonCommand -Command $commands.Convert -Directory $directoryPath -LogPath $paths.NativeLog
        if (-not (Test-Path -LiteralPath $paths.Pcapng -PathType Leaf) -or (Get-Item -LiteralPath $paths.Pcapng).Length -eq 0) {
            throw 'pktmon etl2pcap produced no nonempty pcapng.'
        }
    }

    $metadata.Applied = $true
    $metadata.State = 'Captured'
    return [pscustomobject]$metadata
}

if ($MyInvocation.InvocationName -ne '.') {
    if ($ShowHelp -or '--help' -in $RemainingArguments) { Get-Help $PSCommandPath -Detailed; return }
    if ($RemainingArguments -and $RemainingArguments.Count) { throw "Unknown arguments: $($RemainingArguments -join ' ')." }
    $mainParams = @{
        Directory             = $ReportDirectory
        Seconds               = $DurationSeconds
        Megabytes             = $MaxMegabytes
        SizeBytes             = $PacketSize
        CaptureMode           = $CaptureType
        EnableConvertToPcapng = $ConvertToPcapng
        EnableApply           = $Apply
        IsDryRun              = $DryRun
        WhatIf                = $WhatIfPreference
    }
    if ($null -ne $ComponentId) { $mainParams['TargetComponentId'] = $ComponentId }
    Invoke-Usb4PktmonCaptureMain @mainParams
}
