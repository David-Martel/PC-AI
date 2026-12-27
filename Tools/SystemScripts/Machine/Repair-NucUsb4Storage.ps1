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
  1. With -PinnedPeer, verify the SSH host key and current port. Otherwise require the enrolled peer MAC
     at the peer address before adding a new address. Existing on-link addresses allow cold-cache probes.
  2. Never move an existing IP or overlap another link's route.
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

  Revert: stop the repair task. Check provenance before removing a constraint or address.

.PARAMETER PinnedPeer
  Use the admin-owned pcai-usb4 resolver, pinned host key and live pairwise /30 instead of legacy IP and MAC
  values. A dry run never probes the network. No legacy fallback occurs if the pin is missing.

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
    [switch]$PinnedPeer,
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
    [OutputType([bool])]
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

function Invoke-NucResolver {
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Exe, [Parameter(Mandatory)][string[]]$Arguments)
    $result = & $Exe @Arguments | ConvertFrom-Json -ErrorAction Stop
    [pscustomobject]@{ Code=$LASTEXITCODE; Data=$result }
}

# The SYSTEM task must never find the resolver in PATH, a checkout or a user profile.
function Read-NucPeerProof {
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Server)

    $root = Join-Path ([Environment]::GetFolderPath('CommonApplicationData')) 'pcai-usb4'
    $bin = Join-Path $root 'bin'
    $exe = Join-Path $bin 'pcai-tb.exe'
    $registry = Join-Path $bin 'link-peers.json'
    $keys = Join-Path $bin 'link-pins'
    $pins = Join-Path $bin 'link-names.json'
    $admins = @('S-1-5-32-544', 'S-1-5-18')
    foreach ($path in $root,$bin,$exe,$registry,$keys,$pins) {
        $item = Get-Item -LiteralPath $path -ErrorAction Stop
        $acl = Get-Acl -LiteralPath $path -ErrorAction Stop
        if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
            $acl.GetOwner([Security.Principal.SecurityIdentifier]).Value -notin $admins) {
            throw "Untrusted resolver path: $path"
        }
        # The ProgramData parent may allow creating siblings, but never replacing bin.
        $mask = if ($path -eq $root) { 0x500D0040 } else { 0x500D0156 }
        foreach ($ace in $acl.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier])) {
            if ($ace.AccessControlType -eq 'Allow' -and $ace.IdentityReference.Value -notin $admins -and
                -not ($ace.PropagationFlags -band 'InheritOnly') -and ([int64]$ace.FileSystemRights -band $mask)) {
                throw "Untrusted resolver permissions: $path"
            }
        }
    }
    $pin = (Get-Content -LiteralPath $pins -Raw -ErrorAction Stop | ConvertFrom-Json -AsHashtable).pins[$Server]
    if ($pin -cnotmatch '^SHA256:[a-zA-Z0-9+/]{43}$') { throw 'Storage host has no protected SSH pin.' }
    $identity = Invoke-NucResolver $exe @('identity','--computer',[Environment]::MachineName,'--peer',$Server,'--registry',$registry,'--compact')
    if ($identity.Code -ne 0 -or !$identity.Data) { throw 'Cannot derive USB4 endpoint pair.' }
    $resolution = Invoke-NucResolver $exe @('connect',$Server,'--path','usb4','--no-routed','--no-hint','--resolve-only',
        '--deadline-ms','6500','--registry',$registry,'--known-hosts',$keys)
    if ($resolution.Code -eq 1 -and $resolution.Data.schema -eq 'pcai.ssh-resolve/v1' -and !$resolution.Data.selected -and
        $resolution.Data.error -match '^(every candidate failed|no candidate verified within \d+ ms)$') { return }
    if ($resolution.Code -ne 0 -or !$resolution.Data) { throw 'Storage peer resolver failed.' }
    [pscustomobject]@{ Pin=$pin; Identity=$identity.Data; Resolution=$resolution.Data; KnownHosts=$keys }
}

function Invoke-NucSshProbe {
    [CmdletBinding()]
    param([Parameter(Mandatory)][string[]]$Arguments)

    $client = [Diagnostics.Process]::new()
    try {
        $client.StartInfo.FileName = Join-Path ([Environment]::SystemDirectory) 'OpenSSH/ssh.exe'
        $client.StartInfo.UseShellExecute = $false
        $client.StartInfo.CreateNoWindow = $true
        $client.StartInfo.RedirectStandardError = $true
        foreach ($argument in $Arguments) { $client.StartInfo.ArgumentList.Add($argument) }
        if (!$client.Start()) { return }
        $output = $client.StandardError.ReadToEndAsync()
        if (!$client.WaitForExit(7500)) {
            $client.Kill()
            return
        }
        [pscustomobject]@{ ProcessId=$client.Id; Transcript=$output.GetAwaiter().GetResult() }
    }
    finally { $client.Dispose() }
}

# pcai-tb selects a candidate from the public blob alone. Require a signed exchange with
# that endpoint using the protected known_hosts file. No credentials, sessions or commands.
function Test-NucHostSignature {
    [CmdletBinding()]
    [OutputType([bool])]
    param([Parameter(Mandatory)][Net.IPAddress]$Address, [Parameter(Mandatory)]$Proof)

    $keys = $Proof.KnownHosts.Replace('\','/')
    $probe = Invoke-NucSshProbe @(
        '-F','none','-N','-T','-n','-q','-o','LogVerbose=*:kex_input_newkeys*:*,*:verify_host_key*:*',
        '-o','BatchMode=yes','-o','PreferredAuthentications=none','-o','IdentityAgent=none','-o','IdentityFile=none',
        '-o','PubkeyAuthentication=no','-o','KbdInteractiveAuthentication=no','-o','PasswordAuthentication=no',
        '-o','HostbasedAuthentication=no','-o',('UserKnownHostsFile="' + $keys + '"'),'-o','GlobalKnownHostsFile=none',
        '-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no','-o',"HostKeyAlias=$($Proof.Resolution.hostKeyAlias)",
        '-o','HostKeyAlgorithms=ssh-ed25519','-o','ConnectTimeout=5','-l','pcai-usb4-probe',$Address.ToString()
    )
    # Authentication of a user is intentionally unavailable, so an exit code cannot prove the host.
    # Quiet mode plus LogVerbose selects only these two local OpenSSH functions. Reject extra text,
    # changed logging formats, other processes and incomplete exchanges, including a copied public key.
    if (!$probe -or $probe.ProcessId -le 0) { return $false }
    $pidPattern = '\(pid=' + $probe.ProcessId + '\): '
    $first = '\Adebug1: [^\r\n]*sshconnect\.c:verify_host_key\(\):\d+ ' + $pidPattern +
        'Server host key: ssh-ed25519 ' + [regex]::Escape($Proof.Pin) + '\r?\n'
    $second = 'debug1: [^\r\n]*kex\.c:kex_input_newkeys\(\):\d+ ' + $pidPattern + 'SSH2_MSG_NEWKEYS received\r?\n\z'
    return $probe.Transcript -cmatch ($first + $second)
}

function Get-NucPinnedLink {
    [CmdletBinding()]
    param([Parameter(Mandatory)]$Config)

    $proof = Read-NucPeerProof -Server $Config.Server
    if (!$proof) { return }
    $id = $proof.Identity
    $pair = $id.PairwiseIpv4
    $result = $proof.Resolution
    $path = $result.selected
    if ($id.ComputerName -ne [Environment]::MachineName -or $id.IsKnownFleetPeer -ne $true -or
        $id.PeerComputerName -ne $Config.Server -or $pair.PrefixLength -ne 30 -or
        $result.schema -cne 'pcai.ssh-resolve/v1' -or $result.host -ne $Config.Server -or
        $result.hostKeyAlias -ne $Config.Server -or $result.port -ne 22 -or
        $result.fingerprint -cne $proof.Pin -or $path.class -cne 'usb4') { return }
    $endpoint = [Net.IPEndPoint]::Parse($path.addr)
    $index = [int]$path.interface.index
    if ($index -le 0 -or $endpoint.Port -ne 22 -or !$path.interface.guid) { return }
    if ($endpoint.Address.IsIPv6LinkLocal -and $endpoint.Address.ScopeId -eq $index) {
        $destination = $endpoint.Address.ToString().Split('%')[0]
    }
    elseif ($path.source -ceq 'usb4-pairwise-ipv4' -and $endpoint.Address.ToString() -eq $pair.PeerIpv4Address) {
        $destination = $pair.PeerIpv4Address
    }
    else { return }
    if (!(Test-NucHostSignature -Address $endpoint.Address -Proof $proof)) { return }
    $peer = @(Get-NetNeighbor -InterfaceIndex $index -IPAddress $destination -ErrorAction SilentlyContinue)
    $up = @(Get-NetAdapter -ErrorAction Stop | Where-Object {
        $_.ifIndex -eq $index -and $_.Status -eq 'Up' -and $_.InterfaceDescription -like 'USB4(TM) P2P Network Adapter*' -and
        [guid]$_.InterfaceGuid -eq [guid]$path.interface.guid
    })
    if ($up.Count -ne 1 -or $peer.Count -ne 1 -or $peer[0].State -ne 'Reachable' -or
        $peer[0].LinkLayerAddress -notmatch '^([0-9A-F]{2}-){5}[0-9A-F]{2}$') { return }
    $current = $Config.PSObject.Copy()
    $current.LocalIp = $pair.LocalIpv4Address
    $current.PeerIp = $pair.PeerIpv4Address
    $current.PrefixLength = 30
    $current.PeerMac = $peer[0].LinkLayerAddress
    [pscustomobject]@{ Adapter=$up[0]; Config=$current }
}

# Do not shadow an existing LAN, VPN or other adapter prefix with a new direct route.
function Test-NucFreePrefix {
    [CmdletBinding()]
    [OutputType([bool])]
    param([Parameter(Mandatory)]$Config)

    $local = [Net.IPAddress]::Parse($Config.LocalIp).GetAddressBytes()
    foreach ($route in Get-NetRoute -AddressFamily IPv4 -ErrorAction Stop) {
        $network,$bits = $route.DestinationPrefix.Split('/')
        if ([int]$bits -eq 0) { continue }
        $other = [Net.IPAddress]::Parse($network).GetAddressBytes()
        $common = [math]::Min([int]$bits,[int]$Config.PrefixLength)
        for ($i = 0; $i -lt $common; $i++) {
            $octet = $i -shr 3
            if (($local[$octet] -bxor $other[$octet]) -band (128 -shr ($i % 8))) { break }
        }
        if ($i -eq $common) { return $false }
    }
    return $true
}

function Invoke-NucUsb4StorageRepair {
    [CmdletBinding()]
    param([Parameter(Mandatory)]$Config, [Alias('DryRun')][switch]$WhatIfOnly, [int]$AddressReadySeconds = 15, [switch]$PinnedPeer)

    $server = $Config.Server
    if ($PinnedPeer) {
        if ($WhatIfOnly) {
            Write-NucRepairLog "would verify the protected SSH pin and derive the pair for $server before any address change"
            return
        }
        $link = Get-NucPinnedLink -Config $Config
        $pick = $link.Adapter
        if ($pick) { $Config = $link.Config }
    }
    else {
        $selection = Select-NucUsb4Adapter -PeerMac $Config.PeerMac
        $pick = $selection.Adapter
        if (!$WhatIfOnly -and $selection.UpCount -gt 1 -and $selection.MatchCount -eq 0 -and $Config.PrefixLength -eq 30) {
            $pick = Get-NucOnLinkAdapter -Config $Config -Adapters $selection.Up
        }
    }

    # Filter client-side: filtering by ServerName can miss existing constraints.
    $constraints = @(Get-SmbMultichannelConstraint -ErrorAction Stop | Where-Object ServerName -eq $server)
    $localIp = $Config.LocalIp
    $owners = @(Get-NetIPAddress -AddressFamily IPv4 -ErrorAction Stop | Where-Object IPAddress -eq $localIp)
    if ($pick -and $owners.Count -and ($owners.Count -ne 1 -or $owners[0].InterfaceIndex -ne $pick.ifIndex)) {
        Write-NucRepairLog "preserving existing address owners for $localIp"
        $pick = $null
    }
    if ($pick -and !$owners.Count) {
        if (!$PinnedPeer) {
            # A single Up adapter or MAC seen at some unrelated IP is only a hint.
            $matched = @(Get-NetNeighbor -InterfaceIndex $pick.ifIndex -IPAddress $Config.PeerIp -ErrorAction SilentlyContinue)
            if ($selection.MatchCount -ne 1 -or $matched.Count -ne 1 -or $matched[0].State -ne 'Reachable' -or
                $matched[0].LinkLayerAddress -ne $Config.PeerMac) { $pick = $null }
        }
        if ($pick -and !(Test-NucFreePrefix -Config $Config)) { $pick = $null }
    }
    if (!$pick) {
        if ($constraints.Count) {
            Write-NucRepairLog "no qualifying USB4 adapter; removing SMB constraint for $server (tailnet fallback)"
            if (!$WhatIfOnly) { Remove-SmbMultichannelConstraint -ServerName $server -Confirm:$false -ErrorAction Stop }
        }
        return
    }
    $added = $false
    $committed = $false
    $restoreDhcp = $false
    try {
        if (!$owners.Count) {
            Write-NucRepairLog "adding $localIp/$($Config.PrefixLength) to $($pick.Name) (ifIndex $($pick.ifIndex))"
            if (!$WhatIfOnly) {
                $ipInterface = Get-NetIPInterface -InterfaceIndex $pick.ifIndex -AddressFamily IPv4 -ErrorAction Stop
                if (!$pick.InterfaceGuid -or !(Get-NetAdapter -ErrorAction Stop | Where-Object {
                    $_.ifIndex -eq $pick.ifIndex -and $_.InterfaceGuid -eq $pick.InterfaceGuid -and $_.Status -eq 'Up'
                })) { throw 'USB4 adapter changed before provisioning.' }
                $restoreDhcp = $ipInterface.Dhcp -eq 'Enabled'
                New-NetIPAddress -InterfaceIndex $pick.ifIndex -IPAddress $localIp -PrefixLength $Config.PrefixLength -PolicyStore ActiveStore -ErrorAction Stop | Out-Null
                $added = $true
            }
        }
        if (!$WhatIfOnly) {
            $why = $null
            if (!(Wait-NucAddressPreferred -InterfaceIndex $pick.ifIndex -IPAddress $localIp -TimeoutSeconds $AddressReadySeconds)) {
                $why = "$localIp is still not Preferred after $AddressReadySeconds s (duplicate address detection)"
            }
            elseif (!(Get-NucOnLinkAdapter -Config $Config -Adapters @($pick))) {
                $why = "cannot verify a direct route to $($Config.PeerIp)"
            }
            elseif (!(Test-NucSmbReachable -LocalIp $localIp -PeerIp $Config.PeerIp -Port $Config.SmbPort)) {
                $why = "cannot reach $($Config.PeerIp):$($Config.SmbPort)"
            }
            else {
                if ($PinnedPeer) {
                    $fresh = Get-NucPinnedLink -Config $Config
                    $verified = $fresh -and $fresh.Adapter.InterfaceGuid -eq $pick.InterfaceGuid -and
                        $fresh.Adapter.ifIndex -eq $pick.ifIndex -and $fresh.Config.PeerMac -eq $Config.PeerMac -and
                        $fresh.Config.LocalIp -eq $localIp -and $fresh.Config.PeerIp -eq $Config.PeerIp
                }
                else {
                    $again = Select-NucUsb4Adapter -PeerMac $Config.PeerMac
                    $verified = $again.MatchCount -eq 1 -and $again.Adapter.ifIndex -eq $pick.ifIndex -and
                        $again.Adapter.InterfaceGuid -eq $pick.InterfaceGuid
                }
                $peer = @(Get-NetNeighbor -InterfaceIndex $pick.ifIndex -IPAddress $Config.PeerIp -ErrorAction SilentlyContinue)
                if (!$verified -or !(Get-NucOnLinkAdapter -Config $Config -Adapters @($pick)) -or $peer.Count -ne 1 -or
                    $peer[0].State -ne 'Reachable' -or $peer[0].LinkLayerAddress -ne $Config.PeerMac) {
                    $why = "cannot confirm direct peer identity and route after probing $($Config.PeerIp)"
                }
            }
            if ($why) {
                Write-NucRepairLog "$($pick.Name) $why; withdrawing (address added by this run: $added)"
                if ($constraints.Count) { Remove-SmbMultichannelConstraint -ServerName $server -Confirm:$false -ErrorAction Stop }
                return
            }
        }
        if ($constraints.Count -ne 1 -or $constraints[0].InterfaceIndex -ne $pick.ifIndex) {
            Write-NucRepairLog "setting SMB constraint $server -> $($pick.Name)"
            if (!$WhatIfOnly) {
                if ($constraints.Count) { Remove-SmbMultichannelConstraint -ServerName $server -Confirm:$false -ErrorAction Stop }
                New-SmbMultichannelConstraint -ServerName $server -InterfaceIndex $pick.ifIndex -Confirm:$false -ErrorAction Stop | Out-Null
            }
        }
        $committed = $true
    }
    finally {
        if (!$committed -and ($added -or $restoreDhcp)) {
            $assertIdentity = {
                $same = Get-NetAdapter -ErrorAction Stop | Where-Object {
                    $_.ifIndex -eq $pick.ifIndex -and $_.InterfaceGuid -eq $pick.InterfaceGuid
                }
                if (!$same) { throw 'USB4 adapter changed during rollback. Refusing to touch the replacement.' }
            }
            $cleanup = [Collections.Generic.List[string]]::new()
            if ($added) {
                try {
                    & $assertIdentity
                    Get-NetIPAddress -InterfaceIndex $pick.ifIndex -IPAddress $localIp -PolicyStore ActiveStore -ErrorAction Stop |
                        Remove-NetIPAddress -Confirm:$false -ErrorAction Stop
                }
                catch { $cleanup.Add("Address cleanup: $_") }
            }
            if ($restoreDhcp) {
                try {
                    & $assertIdentity
                    Set-NetIPInterface -InterfaceIndex $pick.ifIndex -AddressFamily IPv4 -Dhcp Enabled -PolicyStore ActiveStore -ErrorAction Stop
                }
                catch { $cleanup.Add("DHCP restoration: $_") }
            }
            if ($cleanup.Count) { throw ($cleanup -join ' / ') }
        }
    }
}

function Get-NucRepairUsage {
    'Usage: Repair-NucUsb4Storage.ps1 [-ConfigPath <peer.json>] [-LogPath <file>] [-DryRun | -WhatIfOnly | --DryRun]'
    '                                 [-PinnedPeer] [-AddressReadySeconds <1..300>] [-h | --help]'
    '  -DryRun        report what would change; change nothing and write no log file'
    '  -h / --help    print this text and exit before any read or write'
}

# The entry point as a function so a test can drive the real logger in-process. Under -DryRun the log path is cleared,
# which is what keeps a preview off the disk: Write-NucRepairLog then only writes to the output stream.
function Invoke-NucRepairMain {
    [CmdletBinding()]
    param([string]$ConfigPath, [string]$LogPath, [switch]$DryRun, [int]$AddressReadySeconds = 15, [switch]$PinnedPeer)
    $script:NucRepairLogPath = if ($DryRun) { $null } else { $LogPath }
    Invoke-NucUsb4StorageRepair -Config (Read-NucStorageConfig -Path $ConfigPath) -WhatIfOnly:$DryRun -AddressReadySeconds $AddressReadySeconds -PinnedPeer:$PinnedPeer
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
    Invoke-NucRepairMain -ConfigPath $ConfigPath -LogPath $LogPath -DryRun:$dry -AddressReadySeconds $AddressReadySeconds -PinnedPeer:$PinnedPeer
}
