#Requires -Version 7
<#
.SYNOPSIS
  Keeps a host's USB4 path to its storage peer usable for SMB, and falls back to the tailnet when the USB4 link is down.

.DESCRIPTION
  Why: Windows creates a new "USB4(TM) P2P Network Adapter #N" instance (new alias, ifIndex and GUID) after a re-plug or
  dock change. The manually added /30 address and the SMB multichannel constraint stay on the old instance, and a
  constraint that names a missing interface would block SMB to the peer entirely. Design and measurements:
  docs/usb4/fleet-storage.md.

  Each run is idempotent:
  1. Picks the only Up USB4 P2P adapter with the peer's cached MAC, or the sole Up USB4 P2P adapter.
     With multiple links and an empty cache, only an existing Preferred /30 with a matching on-link route can
     trigger a probe. That path also requires the peer's MAC after the probe and never moves an address.
  2. Ensures the local /30 address on it.
  3. Verify the selected on-link route before and after probing SMB, then verify the exact peer IP and MAC.
     A single Up adapter cabled to some other peer
     must not take the address or the constraint. On failure the address this run added and the constraint are removed.
  4. Points the SMB multichannel constraint for the server at that adapter, so SMB uses USB4 instead of the tailnet
     (which advertises 100 Gbps and otherwise wins).
  5. When no adapter qualifies, removes the constraint, so the mapped drive keeps working over the tailnet.

  The peer and its addresses come from a JSON file, not from this script, so the public source carries no host data. The
  default is %ProgramData%\pcai-usb4\nuc-storage-peer.json (admin-writable; the task runs as SYSTEM). Copy
  Tools/SystemScripts/Machine/nuc-storage-peer.example.json there and fill in the real values. Fields:
    server       SMB server name used in the mapping and in the constraint
    localIp      this host's address in the /30
    peerIp       the peer's address in the /30 (must differ and share the /30)
    peerMac      the peer's USB4 MAC as shown by Get-NetNeighbor, for example 00-00-5E-00-53-01
    prefixLength optional, default 30
    smbPort      optional, default 445

  Revert: Unregister-ScheduledTask -TaskPath \PC-AI\ -TaskName Repair-NucUsb4Storage;
  Remove-SmbMultichannelConstraint -ServerName <server>; Remove-NetIPAddress -IPAddress <localIp>.

.PARAMETER ConfigPath
  Peer description file (see above).

.PARAMETER LogPath
  Log file. Created with its folder on the first write.

.PARAMETER DryRun
  Write no log file and change nothing. For a known adapter assume reachability and address readiness.
  With multiple links and no cached peer, report fallback without probing. -WhatIfOnly and --DryRun are aliases.

.PARAMETER AddressReadySeconds
  How long to wait for the local address to leave the Tentative state (IPv4 Duplicate Address Detection) before the
  reachability probe. Default 15. An address that is still not Preferred after this is withdrawn like an unreachable one.

.PARAMETER Help
  Print usage and exit before anything is read or written. -h and --help work as well.

.EXAMPLE
  pwsh -NoProfile -File Repair-NucUsb4Storage.ps1 -DryRun
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$ConfigPath = (Join-Path $env:ProgramData 'pcai-usb4\nuc-storage-peer.json'),
    [string]$LogPath = (Join-Path $env:ProgramData 'pcai-usb4\repair-nuc-usb4-storage.log'),
    [Alias('WhatIfOnly')]
    [switch]$DryRun,
    [ValidateRange(1, 300)][int]$AddressReadySeconds = 15,
    [Alias('h')]
    [switch]$Help,
    # Catches the double-dash spellings (--help, --DryRun) that PowerShell would otherwise reject or bind to a path.
    [Parameter(ValueFromRemainingArguments)]
    [string[]]$RemainingArgs = @()
)

function Write-NucRepairLog {
    param([Parameter(Mandatory)][string]$Message, [string]$Path = $script:NucRepairLogPath)
    $line = '{0} {1}' -f (Get-Date -Format o), $Message
    if ($Path) {
        $dir = Split-Path -Parent $Path
        if ($dir) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
        Add-Content -LiteralPath $Path -Value $line
    }
    Write-Output $line
}

function Read-NucStorageConfig {
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Path)

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Peer description not found: $Path. Copy nuc-storage-peer.example.json there and fill it in."
    }
    $raw = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json -ErrorAction Stop
    $prefix = if ($null -ne $raw.prefixLength) { [int]$raw.prefixLength } else { 30 }
    $port = if ($null -ne $raw.smbPort) { [int]$raw.smbPort } else { 445 }
    if ($prefix -lt 24 -or $prefix -gt 31) { throw "prefixLength must be 24..31 (got $prefix)." }
    if ($port -lt 1 -or $port -gt 65535) { throw "smbPort must be 1..65535 (got $port)." }
    if ([string]$raw.server -notmatch '^[A-Za-z0-9][A-Za-z0-9.-]{0,252}$') { throw 'server must be a host name.' }
    $mac = ([string]$raw.peerMac).ToUpperInvariant().Replace(':', '-')
    if ($mac -notmatch '^([0-9A-F]{2}-){5}[0-9A-F]{2}$') { throw 'peerMac must look like 00-00-5E-00-53-01.' }

    $local = $null; $peer = $null
    if (-not [System.Net.IPAddress]::TryParse([string]$raw.localIp, [ref]$local) -or $local.AddressFamily -ne 'InterNetwork') { throw 'localIp must be an IPv4 address.' }
    if (-not [System.Net.IPAddress]::TryParse([string]$raw.peerIp, [ref]$peer) -or $peer.AddressFamily -ne 'InterNetwork') { throw 'peerIp must be an IPv4 address.' }
    if ($local.Equals($peer)) { throw 'localIp and peerIp must differ.' }
    $mask = [uint32]([math]::Pow(2, 32) - [math]::Pow(2, 32 - $prefix))
    $toInt = { param([System.Net.IPAddress]$a) $b = $a.GetAddressBytes(); [uint32](([uint32]$b[0] -shl 24) -bor ([uint32]$b[1] -shl 16) -bor ([uint32]$b[2] -shl 8) -bor [uint32]$b[3]) }
    if (((& $toInt $local) -band $mask) -ne ((& $toInt $peer) -band $mask)) { throw "localIp and peerIp must share the /$prefix." }

    [pscustomobject]@{
        Server       = [string]$raw.server
        LocalIp      = $local.ToString()
        PeerIp       = $peer.ToString()
        PeerMac      = $mac
        PrefixLength = $prefix
        SmbPort      = $port
    }
}

function Select-NucUsb4Adapter {
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$PeerMac)

    $up = @(Get-NetAdapter | Where-Object { $_.InterfaceDescription -like 'USB4(TM) P2P Network Adapter*' -and $_.Status -eq 'Up' })
    $known = @($up | Where-Object {
        Get-NetNeighbor -InterfaceIndex $_.ifIndex -ErrorAction SilentlyContinue | Where-Object {
            $_.LinkLayerAddress -eq $PeerMac -and $_.State -notin 'Incomplete', 'Unreachable'
        }
    })
    $pick = if ($known.Count -eq 1) { $known[0] } elseif ($up.Count -eq 1) { $up[0] }
    [pscustomobject]@{ Adapter = $pick; UpCount = $up.Count; Up = $up; MatchCount = $known.Count }
}

# A reboot can leave the pairwise address in place with no neighbor entry.
# Never try the other cables or let a LAN default route stand in for USB4.
function Get-NucOnLinkAdapter {
    [CmdletBinding()]
    param([Parameter(Mandatory)]$Config, [Parameter(Mandatory)][AllowEmptyCollection()][object[]]$Adapters)

    if ($Adapters.Count -eq 0) { return }
    try {
        $owners = @(Get-NetIPAddress -IPAddress $Config.LocalIp -AddressFamily IPv4 -ErrorAction Stop)
        if ($owners.Count -ne 1 -or $owners[0].AddressState -ne 'Preferred' -or $owners[0].PrefixLength -ne $Config.PrefixLength) { return }
        $index = $owners[0].InterfaceIndex
        $candidate = @($Adapters | Where-Object ifIndex -eq $index)
        if ($candidate.Count -ne 1) { return }

        $path = @(Find-NetRoute -RemoteIPAddress $Config.PeerIp -ErrorAction Stop)
        if ($path.Count -ne 2 -or $path[0].InterfaceIndex -ne $index -or $path[1].InterfaceIndex -ne $index) { return }
        $source = @($path | Where-Object IPAddress -eq $Config.LocalIp)
        $route = @($path | Where-Object DestinationPrefix -like "*/$($Config.PrefixLength)")
        if ($source.Count -eq 1 -and $route.Count -eq 1 -and $route[0].NextHop -eq [Net.IPAddress]::Any.ToString()) {
            $candidate[0]
        }
    }
    catch { Write-Verbose "Cannot verify USB4 address and route: $_" }
}

function Test-NucSmbReachable {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$LocalIp,
        [Parameter(Mandatory)][string]$PeerIp,
        [int]$Port = 445,
        [int]$TimeoutMs = 3000
    )
    $client = [Net.Sockets.TcpClient]::new()
    try {
        $client.Client.Bind([Net.IPEndPoint]::new([Net.IPAddress]::Parse($LocalIp), 0))
        return ($client.ConnectAsync($PeerIp, $Port).Wait($TimeoutMs) -and $client.Connected)
    }
    catch { return $false }
    finally { $client.Dispose() }
}

# A new address is Tentative until IPv4 Duplicate Address Detection finishes, and Windows does not let a socket bind to it
# meanwhile (New-NetIPAddress: "not usable until DAD successfully finishes"). Probing at once would fail on the bind, and
# the failure branch would delete the address just added, so every scheduled run after a re-plug would repeat the cycle.
# The wait is bounded by attempt count (not a clock) so a stuck address ends the wait deterministically.
function Wait-NucAddressPreferred {
    [CmdletBinding()]
    [OutputType([bool])]
    param(
        [Parameter(Mandatory)][int]$InterfaceIndex,
        [Parameter(Mandatory)][string]$IPAddress,
        [int]$TimeoutSeconds = 15,
        [int]$PollMilliseconds = 250
    )
    $attempts = [math]::Max(1, [int][math]::Ceiling(($TimeoutSeconds * 1000) / $PollMilliseconds))
    for ($i = 0; $i -lt $attempts; $i++) {
        $address = Get-NetIPAddress -InterfaceIndex $InterfaceIndex -IPAddress $IPAddress -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($address -and [string]$address.AddressState -eq 'Preferred') { return $true }
        Start-Sleep -Milliseconds $PollMilliseconds
    }
    return $false
}

function Invoke-NucUsb4StorageRepair {
    [CmdletBinding()]
    param([Parameter(Mandatory)]$Config, [Alias('DryRun')][switch]$WhatIfOnly, [int]$AddressReadySeconds = 15)

    $server = $Config.Server
    $localIp = $Config.LocalIp
    $selection = Select-NucUsb4Adapter -PeerMac $Config.PeerMac
    $pick = $selection.Adapter
    # A cold cache permits discovery only on an existing pairwise /30.
    # Never provision or move an address based on this inference.
    $cold = -not $WhatIfOnly -and $selection.UpCount -gt 1 -and $selection.MatchCount -eq 0
    if ($cold -and $Config.PrefixLength -eq 30) {
        $pick = Get-NucOnLinkAdapter -Config $Config -Adapters $selection.Up
    }

    # Filter client-side: Get-SmbMultichannelConstraint -ServerName returned nothing here for an existing constraint.
    $constraints = @(Get-SmbMultichannelConstraint -ErrorAction SilentlyContinue | Where-Object ServerName -eq $server)
    if (-not $pick) {
        if ($constraints.Count) {
            Write-NucRepairLog "no qualifying USB4 adapter (up=$($selection.UpCount)); removing SMB constraint for $server (tailnet fallback)"
            if (-not $WhatIfOnly) { Remove-SmbMultichannelConstraint -ServerName $server -Confirm:$false }
        }
        return
    }

    $has = $cold -or (Get-NetIPAddress -InterfaceIndex $pick.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object IPAddress -eq $localIp)
    if (-not $has) {
        $elsewhere = Get-NetIPAddress -IPAddress $localIp -ErrorAction SilentlyContinue
        Write-NucRepairLog "adding $localIp/$($Config.PrefixLength) to $($pick.Name) (ifIndex $($pick.ifIndex)); stale elsewhere: $($elsewhere.InterfaceAlias)"
        if (-not $WhatIfOnly) {
            if ($elsewhere) { $elsewhere | Remove-NetIPAddress -Confirm:$false }
            New-NetIPAddress -InterfaceIndex $pick.ifIndex -IPAddress $localIp -PrefixLength $Config.PrefixLength | Out-Null
        }
    }

    # Cached MACs and a sole Up adapter are selection hints. Binding TCP to
    # the local address alone cannot rule out a more specific gateway route.
    $why = $null
    if (-not $WhatIfOnly) {
        if (-not $cold -and -not (Wait-NucAddressPreferred -InterfaceIndex $pick.ifIndex -IPAddress $localIp -TimeoutSeconds $AddressReadySeconds)) {
            $why = "$localIp is still not Preferred after $AddressReadySeconds s (duplicate address detection)"
        }
        elseif (-not (Get-NucOnLinkAdapter -Config $Config -Adapters @($pick))) {
            $why = "cannot verify a direct route to $($Config.PeerIp)"
        }
        elseif (-not (Test-NucSmbReachable -LocalIp $localIp -PeerIp $Config.PeerIp -Port $Config.SmbPort)) {
            $why = "cannot reach $($Config.PeerIp):$($Config.SmbPort)"
        }
        else {
            $again = Select-NucUsb4Adapter -PeerMac $Config.PeerMac
            $current = Get-NucOnLinkAdapter -Config $Config -Adapters $again.Up
            $peer = @(Get-NetNeighbor -InterfaceIndex $pick.ifIndex -IPAddress $Config.PeerIp -ErrorAction SilentlyContinue)
            if (-not $current -or $again.MatchCount -ne 1 -or $again.Adapter.ifIndex -ne $pick.ifIndex -or
                $current.ifIndex -ne $pick.ifIndex -or $peer.Count -ne 1 -or
                $peer[0].State -ne 'Reachable' -or $peer[0].LinkLayerAddress -ne $Config.PeerMac) {
                $why = "cannot confirm direct peer identity and route after probing $($Config.PeerIp)"
            }
        }
    }
    if ($why) {
        Write-NucRepairLog "$($pick.Name) $why; withdrawing (address added by this run: $(-not $has))"
        if (-not $has) { Get-NetIPAddress -InterfaceIndex $pick.ifIndex -IPAddress $localIp -ErrorAction SilentlyContinue | Remove-NetIPAddress -Confirm:$false }
        if ($constraints.Count) { Remove-SmbMultichannelConstraint -ServerName $server -Confirm:$false }
        return
    }

    $ok = $constraints.Count -eq 1 -and $constraints[0].InterfaceIndex -eq $pick.ifIndex
    if (-not $ok) {
        Write-NucRepairLog "setting SMB constraint $server -> $($pick.Name) (was: $(($constraints | ForEach-Object InterfaceAlias) -join ','))"
        if (-not $WhatIfOnly) {
            if ($constraints.Count) { Remove-SmbMultichannelConstraint -ServerName $server -Confirm:$false }
            New-SmbMultichannelConstraint -ServerName $server -InterfaceIndex $pick.ifIndex -Confirm:$false | Out-Null
        }
    }
}

function Get-NucRepairUsage {
    'Usage: Repair-NucUsb4Storage.ps1 [-ConfigPath <peer.json>] [-LogPath <file>] [-DryRun | -WhatIfOnly | --DryRun]'
    '                                 [-AddressReadySeconds <1..300>] [-h | --help]'
    '  -DryRun        report what would change; change nothing and write no log file'
    '  -h / --help    print this text and exit before any read or write'
}

# The entry point as a function so a test can drive the real logger in-process. Under -DryRun the log path is cleared,
# which is what keeps a preview off the disk: Write-NucRepairLog then only writes to the output stream.
function Invoke-NucRepairMain {
    [CmdletBinding()]
    param([string]$ConfigPath, [string]$LogPath, [switch]$DryRun, [int]$AddressReadySeconds = 15)
    $script:NucRepairLogPath = if ($DryRun) { $null } else { $LogPath }
    Invoke-NucUsb4StorageRepair -Config (Read-NucStorageConfig -Path $ConfigPath) -WhatIfOnly:$DryRun -AddressReadySeconds $AddressReadySeconds
}

if ($MyInvocation.InvocationName -ne '.') {
    $ErrorActionPreference = 'Stop'
    if ($Help -or $RemainingArgs -contains '--help' -or $RemainingArgs -contains '--h') {
        Get-NucRepairUsage
        return
    }
    $unknown = @($RemainingArgs | Where-Object { $_ -notin @('--DryRun', '--dry-run') })
    if ($unknown.Count) { throw "Unknown argument(s): $($unknown -join ' '). Run with -h for usage." }
    $dry = [bool]($DryRun -or $RemainingArgs -contains '--DryRun' -or $RemainingArgs -contains '--dry-run')
    Invoke-NucRepairMain -ConfigPath $ConfigPath -LogPath $LogPath -DryRun:$dry -AddressReadySeconds $AddressReadySeconds
}
