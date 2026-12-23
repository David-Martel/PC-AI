#Requires -Version 7.0
<#
.SYNOPSIS
Inspect, prepare, configure or benchmark an isolated Linux Thunderbolt peer.
.DESCRIPTION
Uses existing key-authenticated LAN SSH with strict host-key checking. Specify a
reviewed -Peer profile. Status is read-only. Mutations require -Apply and ShouldProcess approval. No gateway, DNS,
WinRM, global firewall or Thunderbolt security changes are made.
Each receiver must report positive whole bytes over at least 80% of the requested
duration and a rate consistent with those bytes and seconds to within 1%.
A failed trial stops the benchmark and suppresses partial results.
.PARAMETER ConfigPath
Peer registry holding the reviewed `peers` profiles. When omitted: PCAI_TB_REGISTRY, then the per-OS default
(Windows ~/.machine/thunderbolt-peers.json; elsewhere $XDG_CONFIG_HOME/pcai/thunderbolt-peers.json, then ~/.machine/thunderbolt-peers.json). The repository
ships only Config/thunderbolt-peers.example.json.
.PARAMETER FullDuplex
Runs one simultaneous TCP test. Both endpoints need iperf3 3.11 or newer.
.EXAMPLE
./Invoke-ThunderboltLinuxPeer.ps1 -Peer $ReviewedPeer -Action Configure -DryRun
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [ValidateSet('Status', 'Prepare', 'Configure', 'Benchmark')][string]$Action = 'Status',
    [string]$Peer,
    [string]$ConfigPath,
    [string]$InterfaceAlias,
    [string]$LinuxInterface,
    [switch]$Apply,
    [switch]$DryRun,
    [ValidateRange(1, 60)][int]$DurationSeconds = 10,
    [ValidateRange(1024, 65535)][int]$Port = 5201,
    [string]$IperfPath = 'iperf3',
    [switch]$FullDuplex,
    [Alias('h', 'help')][switch]$ShowHelp
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Invoke-VigilBoundedProcess.ps1')

function Invoke-TbNative {
    [CmdletBinding()]
    param([string]$FilePath, [string[]]$Arguments = @(), [string]$InputText = '',
        [ValidateRange(1, 3600)][int]$TimeoutSeconds = 30)
    $result = Invoke-VigilBoundedProcess -FilePath $FilePath -Arguments $Arguments `
        -InputText $InputText.Replace("`r`n", "`n") -TimeoutSeconds $TimeoutSeconds
    if ($result.ExitCode -ne 0) {
        throw "$FilePath exited $($result.ExitCode): $($result.Stderr) $($result.Stdout)"
    }
    return $result.Stdout
}

function Invoke-TbSsh {
    [CmdletBinding()]
    param([string]$SshAlias, [string]$Script, [int]$TimeoutSeconds = 30,
        [string]$Address, [string]$KnownHostIdentity, [string]$SourceAddress)
    $arguments = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=10')
    $remoteShell = 'bash'
    if ($Address) {
        $arguments += @('-o', "HostName=$Address", '-o', "HostKeyAlias=$KnownHostIdentity",
            '-o', 'ProxyJump=none', '-o', 'ProxyCommand=none', '-o', 'ControlMaster=no', '-o', 'ControlPath=none',
            '-b', $SourceAddress)
        $remoteShell = 'sh'
    }
    $arguments += @($SshAlias, $remoteShell, '-s')
    Invoke-TbNative -FilePath 'ssh' -Arguments $arguments -InputText $Script -TimeoutSeconds $TimeoutSeconds
}

function Get-TbProfile {
    [CmdletBinding()]
    param([string]$Path, [string]$Name)
    $config = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json -AsHashtable
    if ($config.schemaVersion -ne 1 -or -not $config.peers.ContainsKey($Name)) { throw "Unknown peer profile: $Name." }
    $profile = $config.peers[$Name]
    foreach ($field in @('sshAlias', 'expectedHostname')) {
        if ($profile[$field] -notmatch '^[A-Za-z0-9][A-Za-z0-9_.-]*$') { throw "Unsafe or missing $field." }
    }
    if ($Name -notmatch '^[A-Za-z0-9][A-Za-z0-9_.-]*$') { throw 'Unsafe peer name.' }
    foreach ($field in @('prefixLength', 'mtuBytes')) {
        if ($profile[$field] -isnot [int] -and $profile[$field] -isnot [long]) {
            throw "Profile $field must be an integer JSON value."
        }
    }
    if ($profile.prefixLength -ne 30 -or $profile.mtuBytes -lt 1280 -or $profile.mtuBytes -gt 9000) {
        throw 'Profile requires a /30 and an MTU from 1280 through 9000.'
    }
    $profile.prefixLength = [int]$profile.prefixLength
    $profile.mtuBytes = [int]$profile.mtuBytes
    $addresses = foreach ($field in @('localAddress', 'peerAddress')) {
        $ip = [Net.IPAddress]::Parse($profile[$field])
        if ($ip.AddressFamily -ne [Net.Sockets.AddressFamily]::InterNetwork) { throw 'IPv4 required.' }
        $bytes = $ip.GetAddressBytes()
        if ($bytes[0] -ne 172 -or $bytes[1] -ne 31 -or $bytes[2] -ne 240 -or ($bytes[3] % 4) -notin @(1, 2)) {
            throw 'Profiles must use host addresses from the reserved 172.31.240.0/24 pool.'
        }
        $bytes[3]
    }
    if ($addresses[0] -eq $addresses[1] -or [math]::Floor($addresses[0] / 4) -ne [math]::Floor($addresses[1] / 4)) {
        throw 'Peer addresses must be distinct hosts in the same /30.'
    }
    foreach ($otherName in $config.peers.Keys) {
        if ($otherName -ne $Name) {
            $other = [Net.IPAddress]::Parse($config.peers[$otherName].localAddress).GetAddressBytes()
            if ([math]::Floor($other[3] / 4) -eq [math]::Floor($addresses[0] / 4)) { throw 'Peer profiles overlap.' }
        }
    }
    return $profile
}

function Select-TbWindowsAdapter {
    [CmdletBinding()]
    param([object[]]$Adapters, [string]$Alias)
    $candidates = @($Adapters | Where-Object {
            $_.InterfaceDescription -match '(?i)Thunderbolt.*(Network|Ethernet)|USB4.*(P2P|Peer).*Network'
        })
    if ($Alias) { $candidates = @($candidates | Where-Object Name -EQ $Alias) }
    if ($candidates.Count -ne 1) { throw "Blocked: expected exactly one genuine Thunderbolt peer adapter; found $($candidates.Count)." }
    if ($candidates[0].Status -ne 'Up') { throw 'Blocked: Thunderbolt adapter is not Up.' }
    return $candidates[0]
}

function Get-TbLinuxInventory {
    [CmdletBinding()]
    param([string]$SshAlias)
    $script = @'
set -euo pipefail
python3 - <<'PY'
import glob,json,os,socket,subprocess
interfaces=[]
for path in glob.glob('/sys/class/net/*'):
    driver=os.path.basename(os.path.realpath(path+'/device/driver')) if os.path.exists(path+'/device/driver') else ''
    if driver=='thunderbolt-net':
        def read(name):
            try:
                with open(path+'/'+name) as f: return f.read().strip()
            except OSError: return ''
        interfaces.append({'name':os.path.basename(path),'driver':driver,'carrier':read('carrier'),'mtu':read('mtu')})
devices=[]
for path in glob.glob('/sys/bus/thunderbolt/devices/*'):
    devices.append({'name':os.path.basename(path),'path':os.path.realpath(path)})
def command(args):
    result=subprocess.run(args,check=True,text=True,capture_output=True)
    return json.loads(result.stdout)
print(json.dumps({'hostname':socket.gethostname(),'interfaces':interfaces,'thunderboltDevices':devices,
 'addresses':command(['ip','-j','-4','addr','show']),'routes':command(['ip','-j','-4','route','show','table','all']),
 'moduleLoaded':os.path.isdir('/sys/module/thunderbolt_net'),
 'iperf3Available':subprocess.run(['sh','-c','command -v iperf3 >/dev/null'],check=False).returncode==0,
 'networkManagerAvailable':subprocess.run(['sh','-c','command -v nmcli >/dev/null'],check=False).returncode==0}))
PY
'@
    Invoke-TbSsh -SshAlias $SshAlias -Script $script | ConvertFrom-Json
}

function Select-TbLinuxInterface {
    [CmdletBinding()]
    param([object]$Inventory, [string]$ExpectedHostname, [string]$Name)
    if ($Inventory.hostname -cne $ExpectedHostname) { throw "Peer identity mismatch: expected $ExpectedHostname; received $($Inventory.hostname)." }
    $interfaces = @($Inventory.interfaces | Where-Object driver -EQ 'thunderbolt-net')
    if ($Name) { $interfaces = @($interfaces | Where-Object name -EQ $Name) }
    if ($interfaces.Count -ne 1 -or $interfaces[0].carrier -ne '1') { throw 'Blocked: Linux needs one thunderbolt-net interface with carrier.' }
    if ($interfaces[0].name -notmatch '^[A-Za-z0-9_.-]+$') { throw 'Unsafe Linux interface name.' }
    return $interfaces[0]
}

function Assert-TbAddressSafety {
    [CmdletBinding()]
    param([hashtable]$Profile, [object]$Adapter, [object]$Inventory, [string]$RemoteInterface)
    $localIps = @(Get-NetIPAddress -AddressFamily IPv4 -ErrorAction Stop)
    foreach ($ip in $localIps) {
        if ($ip.IPAddress -eq $Profile.localAddress -and $ip.InterfaceIndex -ne $Adapter.ifIndex) { throw 'Local address belongs to another interface.' }
        if ($ip.InterfaceIndex -eq $Adapter.ifIndex -and $ip.IPAddress -notmatch '^169\.254\.' -and
            ($ip.IPAddress -ne $Profile.localAddress -or $ip.PrefixLength -ne 30)) { throw 'Unrelated IPv4 address on peer adapter; preserve it and resolve explicitly.' }
    }
    foreach ($route in @(Get-NetRoute -AddressFamily IPv4 -ErrorAction Stop)) {
        if ($route.InterfaceIndex -eq $Adapter.ifIndex -and $route.DestinationPrefix -eq '0.0.0.0/0') {
            throw 'Peer adapter already has a default route; resolve it before isolated configuration.'
        }
        if ($route.InterfaceIndex -ne $Adapter.ifIndex -and
            ((Test-TbRouteContainsAddress -Prefix $route.DestinationPrefix -Address $Profile.localAddress) -or
            (Test-TbRouteContainsAddress -Prefix $route.DestinationPrefix -Address $Profile.peerAddress))) {
            throw 'Peer subnet route belongs to another interface.'
        }
    }
    foreach ($link in $Inventory.addresses) {
        foreach ($ip in $link.addr_info) {
            if ($ip.local -eq $Profile.peerAddress -and $link.ifname -ne $RemoteInterface) { throw 'Peer address belongs to another Linux interface.' }
            if ($link.ifname -eq $RemoteInterface -and $ip.scope -eq 'global' -and
                ($ip.local -ne $Profile.peerAddress -or $ip.prefixlen -ne 30)) { throw 'Unrelated Linux global IPv4 address; preserve it and resolve explicitly.' }
        }
    }
    foreach ($route in $Inventory.routes) {
        if ($route.PSObject.Properties.Name -contains 'dev' -and $route.dev -eq $RemoteInterface -and
            ($route.dst -eq 'default' -or $route.PSObject.Properties.Name -contains 'gateway')) {
            throw 'Linux peer interface already has a gateway route; resolve it before isolated configuration.'
        }
        if ($route.PSObject.Properties.Name -contains 'dst' -and $route.dst -ne 'default' -and
            ((Test-TbRouteContainsAddress -Prefix $route.dst -Address $Profile.localAddress) -or
            (Test-TbRouteContainsAddress -Prefix $route.dst -Address $Profile.peerAddress))) {
            if ($route.PSObject.Properties.Name -notcontains 'dev' -or $route.dev -ne $RemoteInterface) {
                throw 'Peer subnet route belongs to another Linux interface.'
            }
        }
    }
}

function Test-TbRouteContainsAddress {
    [CmdletBinding()]
    param([string]$Prefix, [string]$Address)
    if ($Prefix -eq 'default' -or $Prefix -eq '0.0.0.0/0') { return $false }
    if ($Prefix -notmatch '^([0-9.]+)(?:/(\d+))?$') { throw "Cannot validate IPv4 route prefix $Prefix." }
    $networkAddress = $Matches[1]
    $bits = $(if ($Matches[2]) { [int]$Matches[2] } else { 32 })
    if ($bits -lt 0 -or $bits -gt 32) { throw 'Invalid IPv4 route prefix length.' }
    $size = [Math]::Pow(2, 32 - $bits)
    $values = foreach ($textAddress in @($networkAddress, $Address)) {
        $bytes = [Net.IPAddress]::Parse($textAddress).GetAddressBytes()
        if ($bytes.Count -ne 4) { throw 'IPv4 route expected.' }
        [uint64]$bytes[0] * 16777216 + [uint64]$bytes[1] * 65536 + [uint64]$bytes[2] * 256 + [uint64]$bytes[3]
    }
    return [Math]::Floor($values[0] / $size) -eq [Math]::Floor($values[1] / $size)
}

function New-TbLinuxConfigureScript {
    [CmdletBinding()]
    param([hashtable]$Profile, [string]$Name, [string]$Interface)
    # Every interpolated value was validated before this function is called.
    @"
set -euo pipefail
test "`$(hostname)" = '$($Profile.expectedHostname)'
test "`$(basename "`$(readlink -f /sys/class/net/$Interface/device/driver)")" = thunderbolt-net
test "`$(cat /sys/class/net/$Interface/carrier)" = 1
connection='pcai-tb-$Name'
rows=`$(nmcli -t --escape no -f UUID,NAME connection show)
matches=`$(printf '%s\n' "`$rows" | awk -F: -v name="`$connection" '`$2 == name {print `$1}')
if [ -n "`$matches" ]; then
    test "`$(printf '%s\n' "`$matches" | wc -l)" -eq 1 || { echo 'Ambiguous existing Thunderbolt profile.' >&2; exit 1; }
    connection_uuid="`$matches"
    require_setting() {
        actual=`$(nmcli -g "`$1" connection show uuid "`$connection_uuid")
        if [ "`$actual" != "`$2" ]; then
            printf 'Existing Thunderbolt profile has unexpected %s; refusing activation.\n' "`$1" >&2
            exit 1
        fi
    }
    require_setting connection.type 802-3-ethernet
    require_setting connection.interface-name '$Interface'
    require_setting connection.autoconnect yes
    require_setting ipv4.method manual
    require_setting ipv4.addresses '$($Profile.peerAddress)/30'
    require_setting ipv4.gateway ''
    require_setting ipv4.dns ''
    require_setting ipv4.routes ''
    require_setting ipv4.never-default yes
    require_setting ipv4.ignore-auto-routes yes
    require_setting ipv4.ignore-auto-dns yes
    ipv6_method=`$(nmcli -g ipv6.method connection show uuid "`$connection_uuid")
    case "`$ipv6_method" in
        disabled|link-local) ;;
        *) echo 'Existing Thunderbolt profile has unexpected ipv6.method; refusing activation.' >&2; exit 1 ;;
    esac
    require_setting ipv6.addresses ''
    require_setting ipv6.gateway ''
    require_setting ipv6.dns ''
    require_setting ipv6.routes ''
    require_setting ipv6.token ''
    require_setting ipv6.never-default yes
    selector=(uuid "`$connection_uuid")
    # Confirm both the saved settings and the applied connection before skipping activation.
    profile_mtu=`$(nmcli -g 802-3-ethernet.mtu connection show "`${selector[@]}")
    ipv6_iid=`$(nmcli -g ipv6.addr-gen-mode connection show "`${selector[@]}")
    if [ "`$ipv6_method" = link-local ] && [ "`$ipv6_iid" = eui64 ] && [ "`$profile_mtu" = '$($Profile.mtuBytes)' ]; then
        device_setting() { nmcli --escape no -g "`$1" device show '$Interface'; }
        active_uuid=`$(device_setting GENERAL.CON-UUID)
        if [ "`$active_uuid" = "`$connection_uuid" ]; then
            live_mtu=`$(cat /sys/class/net/$Interface/mtu)
            live_ipv4=`$(device_setting IP4.ADDRESS)
            live_ipv6=`$(device_setting IP6.ADDRESS)
            ipv4_gateway=`$(device_setting IP4.GATEWAY)
            ipv6_gateway=`$(device_setting IP6.GATEWAY)
            ipv4_dns=`$(device_setting IP4.DNS)
            ipv6_dns=`$(device_setting IP6.DNS)
            if [[ "`$live_mtu" = '$($Profile.mtuBytes)' && "`$live_ipv4" = '$($Profile.peerAddress)/30' &&
                "`$live_ipv6" =~ ^[Ff][Ee][89AaBb][0-9A-Fa-f]:[0-9A-Fa-f:]+/64`$ &&
                ( -z "`$ipv4_gateway" || "`$ipv4_gateway" = -- ) &&
                ( -z "`$ipv6_gateway" || "`$ipv6_gateway" = -- ) &&
                ( -z "`$ipv4_dns" || "`$ipv4_dns" = -- ) &&
                ( -z "`$ipv6_dns" || "`$ipv6_dns" = -- ) ]]; then
                exit 0
            fi
        fi
    fi
else
    sudo -n nmcli connection add type ethernet ifname '$Interface' con-name "`$connection" ipv4.method manual ipv4.addresses '$($Profile.peerAddress)/30' ipv4.never-default yes ipv4.ignore-auto-routes yes ipv4.ignore-auto-dns yes ipv6.method link-local ipv6.addr-gen-mode eui64 ipv6.never-default yes connection.autoconnect yes
    selector=(id "`$connection")
fi
sudo -n nmcli connection modify "`${selector[@]}" 802-3-ethernet.mtu '$($Profile.mtuBytes)' ipv4.gateway '' ipv4.dns '' ipv4.never-default yes ipv4.ignore-auto-routes yes ipv4.ignore-auto-dns yes ipv6.method link-local ipv6.addr-gen-mode eui64
sudo -n nmcli connection up "`${selector[@]}" ifname '$Interface'
"@
}

function Assert-TbBenchmarkRoute {
    [CmdletBinding()]
    param([hashtable]$Profile, [object]$Adapter)
    $selected = @(Find-NetRoute -RemoteIPAddress $Profile.peerAddress -LocalIPAddress $Profile.localAddress)
    if (-not $selected.Count -or @($selected | Where-Object InterfaceIndex -NE $Adapter.ifIndex).Count) {
        throw 'Benchmark refused: source-bound route does not use the selected Thunderbolt interface.'
    }
    $sources = @($selected | Where-Object { $_.PSObject.Properties['IPAddress'] -and -not $_.PSObject.Properties['NextHop'] })
    $routes = @($selected | Where-Object { $_.PSObject.Properties['NextHop'] -and -not $_.PSObject.Properties['IPAddress'] })
    if ($selected.Count -ne 2 -or $sources.Count -ne 1 -or $routes.Count -ne 1 -or $sources[0].IPAddress -ne $Profile.localAddress) {
        throw 'Benchmark refused: Windows did not select one route and the exact USB4 source address.'
    }
    $subnetBytes = ([Net.IPAddress]::Parse($Profile.peerAddress)).GetAddressBytes()
    $subnetBytes[3] = $subnetBytes[3] -band 252
    $subnet = [Net.IPAddress]::new($subnetBytes)
    if ($routes[0].NextHop -ne '0.0.0.0' -or $routes[0].DestinationPrefix -notin @("$subnet/30", "$($Profile.peerAddress)/32")) {
        throw 'Benchmark refused: the selected route is not directly on-link to the USB4 peer.'
    }
    $source = @(Get-NetIPAddress -InterfaceIndex $Adapter.ifIndex -AddressFamily IPv4 | Where-Object IPAddress -EQ $Profile.localAddress)
    if ($source.Count -ne 1 -or $source[0].PrefixLength -ne 30 -or $source[0].AddressState -ne 'Preferred') {
        throw 'Benchmark refused: a preferred local /30 address is missing.'
    }
}

function Test-TbSshEndpoint {
    [CmdletBinding()]
    param([hashtable]$Profile, [string]$RemoteInterface)
    $effective = Invoke-TbNative -FilePath 'ssh' -Arguments @('-G', $Profile.sshAlias)
    $hostname = ($effective -split "`n" | Where-Object { $_ -match '^hostname ' }) -replace '^hostname ', ''
    $hostKey = ($effective -split "`n" | Where-Object { $_ -match '^hostkeyalias ' }) -replace '^hostkeyalias ', ''
    if ($hostKey) { $hostKey = $hostKey.Trim() }
    if (-not $hostKey -or $hostKey -eq 'none') { $hostKey = $hostname.Trim() }
    if ($hostKey -notmatch '^[A-Za-z0-9_.:-]+$') { throw 'Unsafe effective SSH host-key identity.' }
    $script = @"
set -efu
test "`$(hostname)" = '$($Profile.expectedHostname)'
IFS=' '
set -- `${SSH_CONNECTION-}
if [ "`$#" -ne 4 ] || [ "`$1" != '$($Profile.localAddress)' ] || [ "`$3" != '$($Profile.peerAddress)' ]; then
    printf '%s\n' 'SSH socket endpoints do not match the enrolled USB4 address pair.' >&2
    exit 1
fi
ip -j -4 route get '$($Profile.localAddress)' from '$($Profile.peerAddress)'
"@
    $routes = Invoke-TbSsh -SshAlias $Profile.sshAlias -Address $Profile.peerAddress -KnownHostIdentity $hostKey `
        -SourceAddress $Profile.localAddress -Script $script | ConvertFrom-Json -AsHashtable -NoEnumerate
    if ($routes -isnot [array] -or $routes.Count -ne 1 -or $routes[0] -isnot [Collections.IDictionary]) {
        throw 'Expected exactly one direct USB4 return route.'
    }
    $route = $routes[0]
    if ($route['dev'] -isnot [string] -or $route['dev'] -cne $RemoteInterface -or
        $route.Contains('gateway') -or $route.Contains('via')) {
        throw 'Expected a direct USB4 return route on the selected Linux interface.'
    }
    [pscustomobject]@{ Verified = $true; PeerAddress = $Profile.peerAddress; SourceAddress = $Profile.localAddress;
        KnownHostIdentity = $hostKey; LinuxReturnRoute = [pscustomobject]$route;
        Command = "ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ProxyJump=none -o ProxyCommand=none -o ControlMaster=no -o ControlPath=none -b $($Profile.localAddress) -o HostName=$($Profile.peerAddress) -o HostKeyAlias=$hostKey $($Profile.sshAlias)"
    }
}

function New-TbIperfServerScript {
    [CmdletBinding()]
    param([hashtable]$Profile, [string]$RemoteInterface, [int]$Seconds, [int]$ServerPort)
    # Pure text builder, extracted from Invoke-TbBenchmarkTrial so the remote guards can be tested without ssh.
    # Callers normalize line endings before piping it to 'bash -s'.
    @"
set -euo pipefail
test "`$(hostname)" = '$($Profile.expectedHostname)'
ip -4 addr show dev '$RemoteInterface' | grep -Fq 'inet $($Profile.peerAddress)/30 '
ip -j -4 route get '$($Profile.localAddress)' from '$($Profile.peerAddress)' | python3 -c '
import json
import sys

routes = json.load(sys.stdin)
if len(routes) != 1:
    sys.exit("Expected exactly one source-bound USB4 return route")
route = routes[0]
if route.get("dev") != sys.argv[1] or route.get("gateway") or route.get("via"):
    sys.exit("USB4 return route is not direct on the selected interface")
' '$RemoteInterface'
timeout --kill-after=3s $($Seconds + 15)s iperf3 -s -1 -B '$($Profile.peerAddress)' -p $ServerPort &
child=`$!
trap 'kill "`$child" 2>/dev/null || true' EXIT HUP INT TERM
sleep 0.5
kill -0 "`$child"
echo PCAI_IPERF_READY
wait "`$child"
"@
}

function Invoke-TbBenchmarkTrial {
    [CmdletBinding()]
    param([hashtable]$Profile, [object]$Adapter, [string]$RemoteInterface, [string]$Executable,
        [int]$Seconds, [int]$ServerPort, [string[]]$ClientOptions = @())
    $start = [Diagnostics.ProcessStartInfo]::new('ssh')
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardInput = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    foreach ($arg in @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=10', $Profile.sshAlias, 'bash', '-s')) { $start.ArgumentList.Add($arg) }
    $server = [Diagnostics.Process]::new()
    $server.StartInfo = $start
    $serverStarted = $false
    try {
        if (-not $server.Start()) { throw 'Could not start benchmark SSH server.' }
        $serverStarted = $true
        $serverErr = $server.StandardError.ReadToEndAsync()
        $serverScript = New-TbIperfServerScript -Profile $Profile -RemoteInterface $RemoteInterface -Seconds $Seconds -ServerPort $ServerPort
        $server.StandardInput.Write($serverScript.Replace("`r`n", "`n"))
        $server.StandardInput.Close()
        $ready = $false
        $timer = [Diagnostics.Stopwatch]::StartNew()
        while (-not $ready -and $timer.ElapsedMilliseconds -lt 10000) {
            $lineTask = $server.StandardOutput.ReadLineAsync()
            if (-not $lineTask.Wait([int][Math]::Max(1, 10000 - $timer.ElapsedMilliseconds))) {
                throw 'Remote benchmark server readiness timed out.'
            }
            $line = $lineTask.GetAwaiter().GetResult()
            if ($null -eq $line) {
                $details = if ($serverErr.Wait(1000)) { $serverErr.GetAwaiter().GetResult() } else { 'stderr drain timed out' }
                throw "Remote benchmark server failed: $details"
            }
            $ready = $line -eq 'PCAI_IPERF_READY'
        }
        if (-not $ready) { throw 'Remote benchmark server did not become ready.' }
        $serverOut = $server.StandardOutput.ReadToEndAsync()
        Assert-TbBenchmarkRoute -Profile $Profile -Adapter $Adapter
        $arguments = @('-c', $Profile.peerAddress, '-B', $Profile.localAddress, '-p', "$ServerPort", '-t', "$Seconds", '-J') + $ClientOptions
        $raw = Invoke-TbNative -FilePath $Executable -Arguments $arguments -TimeoutSeconds ($Seconds + 15)
        if (-not $server.WaitForExit(10000)) { throw 'Remote one-shot benchmark server did not finish.' }
        if (-not $serverOut.Wait(1000) -or -not $serverErr.Wait(1000)) { throw 'Remote benchmark server output drain timed out.' }
        if ($server.ExitCode -ne 0) { throw "Remote benchmark server exited $($server.ExitCode): $($serverErr.GetAwaiter().GetResult())" }
        return $raw
    }
    finally {
        try {
            if ($serverStarted -and -not $server.HasExited) {
                try { $server.Kill($true) } catch [InvalidOperationException] { if (-not $server.HasExited) { throw } }
                if (-not $server.WaitForExit(5000)) { throw 'Benchmark SSH process did not stop within the cleanup deadline.' }
            }
        }
        finally { $server.Dispose() }
    }
}

function Get-TbDuplexIperfVersion {
    [CmdletBinding()]
    param([string]$Output, [string]$Endpoint)
    # iperf3 3.7 introduced --bidir, but 3.11 first names the reverse JSON summaries separately.
    [version]$version = $null
    if ($Output -notmatch '(?m)^iperf (?<version>\d+\.\d+(?:\.\d+)?)(?:\s|$)' -or
        -not [version]::TryParse($Matches.version, [ref]$version) -or $version -lt [version]'3.11') {
        throw "$Endpoint requires iperf3 3.11 or newer for full-duplex JSON summaries."
    }
    return $version.ToString()
}

function Invoke-TbBenchmark {
    [CmdletBinding()]
    param([hashtable]$Profile, [object]$Adapter, [string]$RemoteInterface, [string]$Executable,
        [int]$Seconds, [int]$ServerPort, [switch]$FullDuplex)
    Assert-TbBenchmarkRoute -Profile $Profile -Adapter $Adapter
    $trial = @{ Profile = $Profile; Adapter = $Adapter; RemoteInterface = $RemoteInterface;
        Executable = $Executable; Seconds = $Seconds; ServerPort = $ServerPort }
    if ($FullDuplex) {
        $clientVersion = Get-TbDuplexIperfVersion -Endpoint 'Windows' -Output (Invoke-TbNative -FilePath $Executable -Arguments @('--version') -TimeoutSeconds 5)
        $remoteVersionScript = "set -e`ntest `"`$(hostname)`" = '$($Profile.expectedHostname)'`niperf3 --version`n"
        $serverVersion = Get-TbDuplexIperfVersion -Endpoint 'Linux' -Output (Invoke-TbSsh -SshAlias $Profile.sshAlias -Script $remoteVersionScript -TimeoutSeconds 15)
        $modes = @(@{ Direction = 'FullDuplex'; ClientOptions = @('--bidir') })
    } else {
        $modes = @(@{ Direction = 'WindowsToLinux'; ClientOptions = @() }, @{ Direction = 'LinuxToWindows'; ClientOptions = @('-R') })
    }
    $results = foreach ($mode in $modes) {
        $json = Invoke-TbBenchmarkTrial @trial -ClientOptions $mode.ClientOptions | ConvertFrom-Json -NoEnumerate
        if ($json -isnot [pscustomobject]) { throw 'iperf3 did not return a JSON result object.' }
        if ($json.PSObject.Properties['error']) { throw "iperf3 reported: $($json.error)" }
        $result = [ordered]@{ Direction = $mode.Direction; Measurement = $json }
        $rates = [ordered]@{}
        $summaryNames = [ordered]@{}
        $label = if ($FullDuplex) { 'full-duplex' } else { $mode.Direction }
        if ($FullDuplex) {
            $summaryNames.WindowsToLinux = 'sum_received'
            $summaryNames.LinuxToWindows = 'sum_received_bidir_reverse'
        } else {
            # A separate reverse trial also uses the ordinary receiver key.
            $summaryNames[$mode.Direction] = 'sum_received'
        }
        $end = $json.PSObject.Properties['end']
        foreach ($direction in $summaryNames.Keys) {
            $name = $summaryNames[$direction]
            $property = if ($end -and $end.Value -is [pscustomobject]) { $end.Value.PSObject.Properties[$name] }
            if (-not $property -or $property.Value -isnot [pscustomobject]) { throw "iperf3 $label JSON is missing end.$name." }
            $row = $property.Value
            foreach ($field in 'bits_per_second', 'bytes', 'seconds') {
                $member = $row.PSObject.Properties[$field]
                if (-not $member) { throw "iperf3 $label JSON is missing end.$name.$field." }
                $value = $member.Value
                if (($value -isnot [int] -and $value -isnot [long] -and ($field -eq 'bytes' -or $value -isnot [double])) -or
                    -not [double]::IsFinite([double]$value) -or $value -le 0) {
                    throw "iperf3 $label JSON has invalid end.$name.$field."
                }
            }
            # Match the receiver checks in Tests/Hardware/usb4_tcp_hil.py.
            if ($row.seconds -lt (4 * $Seconds / 5.0)) { throw "iperf3 $label end.$name stopped early." }
            $ratio = (8.0 * $row.bytes / $row.seconds) / $row.bits_per_second
            if ($ratio -lt 0.99 -or $ratio -gt 1.01) { throw "iperf3 $label end.$name rate disagrees with byte total." }
            $rates[$direction] = $row.bits_per_second
        }
        if ($FullDuplex) {
            $result.ReceiverBitsPerSecond = [pscustomobject]$rates
            $result.Iperf3Version = [pscustomobject]@{ Windows = $clientVersion; Linux = $serverVersion }
        }
        [pscustomobject]$result
    }
    return $results
}

function Invoke-ThunderboltLinuxPeerMain {
    [CmdletBinding(SupportsShouldProcess)]
    param([string]$SelectedAction, [string]$SelectedPeer, [string]$ProfilePath, [string]$WindowsAlias,
        [string]$RemoteInterface, [switch]$EnableApply, [switch]$IsDryRun,
        [int]$Seconds = 10, [int]$ServerPort = 5201, [string]$Executable = 'iperf3', [switch]$FullDuplex)
    if ($FullDuplex -and $SelectedAction -ne 'Benchmark') { throw '-FullDuplex requires -Action Benchmark.' }
    $profile = Get-TbProfile -Path $ProfilePath -Name $SelectedPeer
    $linux = Get-TbLinuxInventory -SshAlias $profile.sshAlias
    if ($linux.hostname -cne $profile.expectedHostname) { throw 'SSH peer hostname does not match profile.' }
    $adapters = @(Get-NetAdapter -IncludeHidden)
    $result = [ordered]@{ Action = $SelectedAction; Peer = $SelectedPeer; State = 'Observed'; Applied = $false;
        Profile = $profile; WindowsAdapters = @($adapters | Select-Object Name, InterfaceDescription, Status, ifIndex, LinkSpeed, MacAddress);
        Linux = $linux; Blockers = @(); Plan = @(); Measurements = @();
        SshRecoveryAlias = $profile.sshAlias; ThunderboltSsh = $null
    }
    $adapter = $null
    $remote = $null
    try { $adapter = Select-TbWindowsAdapter -Adapters $adapters -Alias $WindowsAlias } catch { $result.Blockers += $_.Exception.Message }
    try { $remote = Select-TbLinuxInterface -Inventory $linux -ExpectedHostname $profile.expectedHostname -Name $RemoteInterface } catch { $result.Blockers += $_.Exception.Message }
    if ($result.Blockers.Count) { $result.State = 'Blocked' }
    if ($SelectedAction -eq 'Status') { return [pscustomobject]$result }
    if ($SelectedAction -eq 'Prepare') {
        $result.Plan = @('Load and persist thunderbolt_net; install iperf3 without enabling its daemon; retain LAN SSH.')
        if ($EnableApply -and -not $IsDryRun -and $PSCmdlet.ShouldProcess($profile.sshAlias, 'Prepare Linux Thunderbolt networking tools')) {
            $script = @"
set -euo pipefail
test "`$(hostname)" = '$($profile.expectedHostname)'
sudo -n modprobe thunderbolt_net
printf '%s\n' thunderbolt_net | sudo -n tee /etc/modules-load.d/pcai-thunderbolt-net.conf >/dev/null
if ! command -v iperf3 >/dev/null; then
    printf '%s\n' 'iperf3 iperf3/start_daemon boolean false' | sudo -n debconf-set-selections
    sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends iperf3
fi
"@
            $null = Invoke-TbSsh -SshAlias $profile.sshAlias -Script $script -TimeoutSeconds 180
            $result.Applied = $true
            $result.State = 'Prepared'
        }
        return [pscustomobject]$result
    }
    if ($result.Blockers.Count) { throw "Cannot $SelectedAction. $($result.Blockers -join ' ')" }
    if ($SelectedAction -eq 'Configure') {
        if (-not $linux.networkManagerAvailable) { throw 'NetworkManager is required for persistent Linux configuration.' }
        Assert-TbAddressSafety -Profile $profile -Adapter $adapter -Inventory $linux -RemoteInterface $remote.name
        $result.Plan = @("Add $($profile.localAddress)/30 on $($adapter.Name) and $($profile.peerAddress)/30 on $($remote.name). Enable IPv6 link-local on the Linux profile. Set the Windows IPv4 and Linux link MTU to $($profile.mtuBytes) without a gateway or DNS.")
        if ($EnableApply -and -not $IsDryRun -and $PSCmdlet.ShouldProcess($SelectedPeer, 'Configure the isolated Thunderbolt IPv4 pair and Linux IPv6 link-local profile')) {
            $script = New-TbLinuxConfigureScript -Profile $profile -Name $SelectedPeer -Interface $remote.name
            $null = Invoke-TbSsh -SshAlias $profile.sshAlias -Script $script -TimeoutSeconds 60
            Set-NetIPInterface -InterfaceIndex $adapter.ifIndex -AddressFamily IPv4 -NlMtuBytes $profile.mtuBytes
            $existing = @(Get-NetIPAddress -InterfaceIndex $adapter.ifIndex -AddressFamily IPv4 | Where-Object IPAddress -EQ $profile.localAddress)
            if (-not $existing.Count) { $null = New-NetIPAddress -InterfaceIndex $adapter.ifIndex -IPAddress $profile.localAddress -PrefixLength 30 }
            Assert-TbBenchmarkRoute -Profile $profile -Adapter $adapter
            $result.ThunderboltSsh = Test-TbSshEndpoint -Profile $profile -RemoteInterface $remote.name
            $result.Applied = $true
            $result.State = 'Configured'
        }
    }
    else {
        Assert-TbAddressSafety -Profile $profile -Adapter $adapter -Inventory $linux -RemoteInterface $remote.name
        Assert-TbBenchmarkRoute -Profile $profile -Adapter $adapter
        if (-not $linux.iperf3Available) { throw 'Linux iperf3 is unavailable; run Prepare first.' }
        $result.Plan = @(if ($FullDuplex) {
                'Measure simultaneous TCP in both directions with one bounded iperf3 session (3.11+ on both hosts).'
            } else {
                'Measure source-bound iperf3 forward and reverse throughput with bounded one-shot servers.'
            })
        if ($EnableApply -and -not $IsDryRun -and $PSCmdlet.ShouldProcess($SelectedPeer, $result.Plan[0])) {
            $result.Measurements = @(Invoke-TbBenchmark -Profile $profile -Adapter $adapter -RemoteInterface $remote.name -Executable $Executable -Seconds $Seconds -ServerPort $ServerPort -FullDuplex:$FullDuplex)
            $result.Applied = $true
            $result.State = 'Measured'
        }
    }
    return [pscustomobject]$result
}

if ($MyInvocation.InvocationName -ne '.') {
    if ($ShowHelp) { Get-Help $PSCommandPath -Detailed; return }
    if ([string]::IsNullOrWhiteSpace($Peer)) { throw 'Specify -Peer with a reviewed Linux peer profile from -ConfigPath.' }
    . (Join-Path $PSScriptRoot 'Resolve-PcaiPeerRegistryPath.ps1')
    $profilePath = (Resolve-PcaiPeerRegistryPath -ExplicitPath $ConfigPath).Path
    if (-not $profilePath -or -not (Test-Path -LiteralPath $profilePath -PathType Leaf)) {
        throw 'No peer registry found: pass -ConfigPath, set PCAI_TB_REGISTRY, or create the per-OS default (Windows ~/.machine/thunderbolt-peers.json; elsewhere $XDG_CONFIG_HOME/pcai/thunderbolt-peers.json, then ~/.machine/thunderbolt-peers.json). Config/thunderbolt-peers.example.json shows the shape.'
    }
    Invoke-ThunderboltLinuxPeerMain -SelectedAction $Action -SelectedPeer $Peer -ProfilePath $profilePath `
        -WindowsAlias $InterfaceAlias -RemoteInterface $LinuxInterface -EnableApply:$Apply -IsDryRun:$DryRun `
        -Seconds $DurationSeconds -ServerPort $Port -Executable $IperfPath -FullDuplex:$FullDuplex -WhatIf:$WhatIfPreference
}
