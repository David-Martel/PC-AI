#Requires -Version 7.2

<#
.SYNOPSIS
Re-validates this host's USB4/Thunderbolt links after boot, logon, replug or a network change.
.DESCRIPTION
Rediscovers the USB4 network adapters by interface GUID and MAC, compares them with the recorded
`pcai-tb route-plan` output, checks link state, planned addresses, host routes, forwarding and
peer reachability, reports PC-AI's own USB4 tasks or units, and writes a status file. When the
state fingerprint changes it posts one compact status to agent-bus.

Observe mode (the default) changes no address, route, forwarding or adapter setting. When it
finds drift it writes this host's guarded apply block to a review file and prints the command
that runs it elevated.

Apply mode is the owner opt-in. It runs only when the process is elevated, an admin-owned
auto-apply policy says enabled, the plan file is admin-owned, and every guard (ifIndex, MAC,
interface GUID) still matches. It then runs this host's guard and apply lines from the plan.
A replaced adapter instance (new GUID) is never applied: the plan must be regenerated from a
fresh observation of every host, which `route-plan` itself requires. This host's OWN
registration (deterministic link-local/ULA addresses, MTU, metric and /128 peer routes) is a
separate, local-only step: under the same Apply gates it is re-applied to the new instance with
`pcai-tb register --apply --repair-adapter <GUID>`, routes to the moved peer are withdrawn from a
still-present old instance, and each step is journaled under <StatusRoot>/reregister/. See
docs/networking/ssh-resolution.md.

See docs/usb4/link-health.md.
.PARAMETER Mode
Observe (default) or Apply. Apply still refuses unless the admin-owned policy enables it.
.PARAMETER Trigger
What started this run (Manual, Logon, Boot, Event, Timer, Systemd). Event, Logon, Boot and
Timer runs are debounced by MinIntervalSeconds.
.PARAMETER StatusRoot
Directory for status.json, history.jsonl and review files. Defaults per user and platform.
.PARAMETER ConfigPath
Optional JSON configuration; see docs/usb4/link-health.md.
.PARAMETER PlanPath
Route plan to compare against. Overrides the configuration.
.PARAMETER NoBus
Do not post to agent-bus.
.PARAMETER ForceNotify
Post to agent-bus even when the fingerprint did not change.
.PARAMETER DryRun
Collect and print the status only. Writes no file, posts nothing, restarts nothing.
.PARAMETER ExitZeroOnWarning
Exit 0 when the severity is warn. The default exit code 2 ("the check ran and found something to
report") suits a command line, but Task Scheduler and fleet sweeps show 0x2 as a failed run on
every run while the link is not in sync, and the real signal is already in status.json and on
agent-bus. The scheduled-task registrations pass this switch. An error still exits 1. The switch never
hides a warn that means nothing could be persisted: an elevated Apply run that rejects its status root
writes no status.json and posts nothing, so its exit 2 is the only alert and is kept.
.EXAMPLE
pwsh -NoProfile -File Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1 -DryRun
.EXAMPLE
pwsh -NoProfile -File Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1 -Trigger Event
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet('Observe', 'Apply')][string]$Mode = 'Observe',
    [ValidateSet('Manual', 'Logon', 'Boot', 'Event', 'Timer', 'Systemd')][string]$Trigger = 'Manual',
    [string]$StatusRoot,
    [string]$ConfigPath,
    [string]$PlanPath,
    [ValidateRange(0, 3600)][int]$MinIntervalSeconds = 20,
    [switch]$NoBus,
    [switch]$ForceNotify,
    [switch]$DryRun,
    [switch]$ExitZeroOnWarning,
    [switch]$PassThru,
    [Alias('h')][switch]$Help,
    # PowerShell cannot alias `--help`; it arrives here and is honored below (AGENTS.md: -h, --help).
    [Parameter(ValueFromRemainingArguments, DontShow)][string[]]$RemainingArguments = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$script:PcaiLinkHealthSchema = 'pcai.link-health-status/v1'
$script:PcaiAutoApplySchema = 'pcai.link-health-auto-apply/v1'
$script:PcaiAdminSids = @('S-1-5-32-544', 'S-1-5-18')
# Rights that let an account change a file or directory: write/append data, write attributes and
# extended attributes, delete, delete child, change permissions, take ownership, generic write/all.
$script:PcaiWriteRightsMask = [int64]0x500D0156

function Get-PcaiHostName {
    [CmdletBinding()]
    param()
    $name = if ($env:COMPUTERNAME) { $env:COMPUTERNAME } else { [System.Net.Dns]::GetHostName() }
    return ($name -split '\.')[0].ToLowerInvariant()
}

function Test-PcaiElevated {
    [CmdletBinding()]
    param()
    if ($IsWindows) {
        $id = [Security.Principal.WindowsIdentity]::GetCurrent()
        return ([Security.Principal.WindowsPrincipal]$id).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    }
    return ((& id -u) -eq '0')
}

function Get-PcaiLinkHealthDefaultRoot {
    [CmdletBinding()]
    param([ValidateSet('Observe', 'Apply')][string]$RunMode = 'Observe')
    if ($IsWindows) {
        if ($RunMode -eq 'Apply' -or [Security.Principal.WindowsIdentity]::GetCurrent().User.Value -eq 'S-1-5-18') {
            return (Join-Path $env:ProgramData 'pcai-usb4\link-health')
        }
        return (Join-Path $env:LOCALAPPDATA 'PC-AI\link-health')
    }
    $state = if ($env:XDG_STATE_HOME) { $env:XDG_STATE_HOME } else { Join-Path $HOME '.local/state' }
    return (Join-Path $state 'pcai/link-health')
}

function Read-PcaiLinkHealthConfig {
    [CmdletBinding()]
    param([string]$Path, [Parameter(Mandatory)][string]$Root)
    $config = [ordered]@{
        planPath             = $null
        busEnabled           = $true
        busThread            = 'machine-hygiene'
        # Configure-ThunderboltSwitchRoutes is not listed: its deployment can run Invoke-ThunderboltStartup.ps1,
        # which applies the enrolled controller (codex review of #344 at c463db6d).
        restartAllowList     = @('pcai-usb4-observer.service')
        tcpProbePort         = 22
        regenerateHint       = 'Recollect every host and rerun pcai-tb route-plan (docs/usb4/multi-hop-routing.md), then replace the recorded plan.'
        # Re-registration after a USB4 adapter instance change (docs/networking/ssh-resolution.md).
        # Apply mode only runs an admin-owned pcai-tb; $null searches the default locations.
        pcaiTbPath           = $null
        registryPath         = $null
    }
    if ($Path -and (Test-Path -LiteralPath $Path)) {
        $raw = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json -AsHashtable
        foreach ($key in @($raw.Keys)) {
            if (-not $config.Contains($key)) { throw "Unknown link-health configuration key '$key' in $Path" }
            $config[$key] = $raw[$key]
        }
    }
    if (-not $config.planPath) { $config.planPath = Join-Path $Root 'route-plan.json' }
    return [pscustomobject]$config
}

function Invoke-PcaiBoundedCommand {
    <# Runs a native command with a deadline; never throws for a non-zero exit. #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$FilePath,
        [string[]]$ArgumentList = @(),
        [ValidateRange(1, 600)][int]$TimeoutSeconds = 20
    )
    $psi = [Diagnostics.ProcessStartInfo]::new($FilePath)
    foreach ($a in $ArgumentList) { $psi.ArgumentList.Add($a) }
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    try { $p = [Diagnostics.Process]::Start($psi) } catch {
        return [pscustomobject]@{ ExitCode = -1; Stdout = ''; Stderr = $_.Exception.Message; TimedOut = $false }
    }
    $out = $p.StandardOutput.ReadToEndAsync()
    $err = $p.StandardError.ReadToEndAsync()
    $timedOut = -not $p.WaitForExit($TimeoutSeconds * 1000)
    if ($timedOut) { try { $p.Kill($true) } catch { Write-Verbose "kill failed: $_" } ; $null = $p.WaitForExit(5000) }
    $code = if ($timedOut) { -2 } else { $p.ExitCode }
    return [pscustomobject]@{ ExitCode = $code; Stdout = $out.GetAwaiter().GetResult(); Stderr = $err.GetAwaiter().GetResult(); TimedOut = $timedOut }
}

function Get-PcaiUsb4Adapter {
    <#
    .SYNOPSIS
    Lists present USB4/Thunderbolt network adapters with identity, link state, IPv4 and forwarding.
    #>
    [CmdletBinding()]
    param()
    $result = [Collections.Generic.List[object]]::new()
    if ($IsWindows) {
        $adapters = @(Get-NetAdapter -ErrorAction Stop | Where-Object { $_.InterfaceDescription -match 'USB4|Thunderbolt' })
        foreach ($a in $adapters) {
            $ipv4 = @(Get-NetIPAddress -InterfaceIndex $a.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue |
                    ForEach-Object { '{0}/{1}' -f $_.IPAddress, $_.PrefixLength })
            $ipif = Get-NetIPInterface -InterfaceIndex $a.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue
            $result.Add([pscustomobject]@{
                    InterfaceIndex = [int]$a.ifIndex
                    Name           = [string]$a.Name
                    Description    = [string]$a.InterfaceDescription
                    Guid           = ([string]$a.InterfaceGuid).Trim('{}').ToLowerInvariant()
                    Mac            = ([string]$a.MacAddress).ToUpperInvariant()
                    Status         = [string]$a.Status
                    LinkSpeed      = [string]$a.LinkSpeed
                    Ipv4           = @($ipv4 | Sort-Object)
                    Forwarding     = if ($ipif) { [string]$ipif.Forwarding } else { 'Unknown' }
                })
        }
    } elseif ($IsLinux) {
        foreach ($dir in @(Get-ChildItem -LiteralPath '/sys/class/net' -ErrorAction SilentlyContinue)) {
            $driverLink = Join-Path $dir.FullName 'device/driver'
            if (-not (Test-Path -LiteralPath $driverLink)) { continue }
            $driver = Split-Path -Leaf ((Get-Item -LiteralPath $driverLink).ResolvedTarget)
            if ($driver -notin @('thunderbolt-net', 'thunderbolt_net')) { continue }
            $ifname = $dir.Name
            $read = { param($f) $p = Join-Path $dir.FullName $f; if (Test-Path -LiteralPath $p) { (Get-Content -LiteralPath $p -Raw).Trim() } else { '' } }
            $ipv4 = @()
            $ipJson = Invoke-PcaiBoundedCommand -FilePath 'ip' -ArgumentList @('-j', '-4', 'addr', 'show', 'dev', $ifname) -TimeoutSeconds 5
            if ($ipJson.ExitCode -eq 0 -and $ipJson.Stdout.Trim()) {
                $ipv4 = @(($ipJson.Stdout | ConvertFrom-Json) | ForEach-Object { $_.addr_info } | ForEach-Object { '{0}/{1}' -f $_.local, $_.prefixlen })
            }
            $fwdPath = "/proc/sys/net/ipv4/conf/$ifname/forwarding"
            $fwd = if (Test-Path -LiteralPath $fwdPath) { if ((Get-Content -LiteralPath $fwdPath -Raw).Trim() -eq '1') { 'Enabled' } else { 'Disabled' } } else { 'Unknown' }
            $result.Add([pscustomobject]@{
                    InterfaceIndex = [int](& $read 'ifindex')
                    Name           = $ifname
                    Description    = $driver
                    Guid           = ''
                    Mac            = ((& $read 'address') -replace ':', '-').ToUpperInvariant()
                    Status         = if ((& $read 'operstate') -eq 'up') { 'Up' } else { 'Down' }
                    LinkSpeed      = ''
                    Ipv4           = @($ipv4 | Sort-Object)
                    Forwarding     = $fwd
                })
        }
    }
    return , $result.ToArray()
}

function Get-PcaiIpv4HostRoute {
    [CmdletBinding()]
    param([int[]]$InterfaceIndex)
    if (-not $IsWindows -or -not $InterfaceIndex) { return , @() }
    # A provider-side interface filter reports a missing row as an error. Read
    # successfully first so the comparison can distinguish empty from unavailable.
    $routes = Get-NetRoute -AddressFamily IPv4 -ErrorAction Stop |
        Where-Object { [int]$_.ifIndex -in $InterfaceIndex } |
        ForEach-Object { [pscustomobject]@{ InterfaceIndex = [int]$_.ifIndex; DestinationPrefix = [string]$_.DestinationPrefix; NextHop = [string]$_.NextHop } }
    return , @($routes)
}

function Read-PcaiRoutePlan {
    [CmdletBinding()]
    param([string]$Path)
    if (-not $Path -or -not (Test-Path -LiteralPath $Path)) { return $null }
    $plan = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
    if ($plan.schema -ne 'pcai.usb4-route-plan/v1') { throw "Route plan $Path has schema '$($plan.schema)', expected pcai.usb4-route-plan/v1" }
    return $plan
}

function ConvertTo-PcaiPlanTimestamp {
    [CmdletBinding()]
    param($Value)
    # ConvertFrom-Json can yield a DateTime or preserve a string for chrono's
    # nanosecond timestamps. Never guess a timezone for an unspecified value.
    if ($Value -is [DateTimeOffset]) { return $Value.ToUniversalTime() }
    if ($Value -is [DateTime] -and $Value.Kind -ne [DateTimeKind]::Unspecified) {
        return ([DateTimeOffset]$Value).ToUniversalTime()
    }
    if ($Value -isnot [string] -or $Value -cnotmatch '\A\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:Z|[+-]\d{2}:\d{2})\z') { return $null }
    $timestamp = [DateTimeOffset]::MinValue
    if ([DateTimeOffset]::TryParse($Value, [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::None, [ref]$timestamp)) {
        return $timestamp.ToUniversalTime()
    }
    return $null
}

function Get-PcaiRoutePlanWindow {
    [CmdletBinding()]
    param($Plan, [DateTimeOffset]$NowUtc = [DateTimeOffset]::UtcNow)
    if (-not $Plan) { return [pscustomobject]@{ State = 'Missing'; Reason = 'No route plan' } }
    $startField = $Plan.PSObject.Properties['evaluated_at_utc']
    $expiryField = $Plan.PSObject.Properties['expires_at_utc']
    $evaluated = if ($startField) { ConvertTo-PcaiPlanTimestamp -Value $startField.Value }
    $expires = if ($expiryField) { ConvertTo-PcaiPlanTimestamp -Value $expiryField.Value }
    # The native planner bounds the source observation TTL to at most 300 seconds.
    $state, $reason = if ($null -eq $evaluated -or $null -eq $expires -or $expires -le $evaluated -or ($expires - $evaluated).TotalSeconds -gt 300) {
        'Malformed', 'Route plan has an invalid validity window'
    } elseif ($NowUtc -lt $evaluated) {
        'Future', 'Route plan was evaluated in the future'
    } elseif ($NowUtc -ge $expires) {
        'Expired', 'Route plan observation has expired'
    } else {
        'Fresh', 'Route plan observation is current'
    }
    return [pscustomobject]@{ State = $state; Reason = $reason; EvaluatedAtUtc = $evaluated; ExpiresAtUtc = $expires }
}

function Get-PcaiRoutePlanId {
    <# The planner embeds its plan ID in every journal path; there is no separate field. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)]$Plan)
    foreach ($h in @($Plan.hosts)) {
        foreach ($a in @($h.actions)) {
            # Builds of the planner quote the journal path differently; match the file name only.
            if ($a.apply -and ([string]$a.apply -match '([0-9a-f]{16})\.journal')) { return $Matches[1] }
        }
    }
    return $null
}

function Compare-PcaiLinkPlan {
    <#
    .SYNOPSIS
    Classifies this host's live USB4 state against its block of a route plan. Pure function.
    .OUTPUTS
    State: NoPlan, NotInPlan, Absent, Healthy, InSync, Drift, NeedsRegeneration, LinkDown or
    InstanceChanged.
    #>
    [CmdletBinding()]
    param(
        $Plan,
        [Parameter(Mandatory)][string]$HostName,
        [AllowEmptyCollection()][object[]]$Adapter = @(),
        [AllowEmptyCollection()][object[]]$Route = @()
    )
    $findings = [Collections.Generic.List[object]]::new()
    $up = @($Adapter | Where-Object Status -eq 'Up')
    if (-not $Plan) {
        # A USB4 P2P adapter exists only while a peer is attached, so present-but-down is a fault.
        $state = if ($Adapter.Count -eq 0) { 'Absent' } elseif (-not $up) { 'LinkDown' } else { 'NoPlan' }
        return [pscustomobject]@{ State = $state; GuardsMatch = $false; Findings = $findings.ToArray(); PlanHost = $null }
    }
    $planHost = @($Plan.hosts | Where-Object host -eq $HostName) | Select-Object -First 1
    $endpoints = @(foreach ($e in @($Plan.edges)) { foreach ($ep in @($e.endpoints)) { if ($ep.host -eq $HostName) { $ep } } })
    if (-not $planHost -and $endpoints.Count -eq 0) {
        $state = if ($Adapter.Count -eq 0) { 'Absent' } elseif (-not $up) { 'LinkDown' } else { 'NotInPlan' }
        return [pscustomobject]@{ State = $state; GuardsMatch = $false; Findings = $findings.ToArray(); PlanHost = $null }
    }

    $guardsMatch = $true
    $linkDown = $false
    foreach ($ep in $endpoints) {
        $guid = ([string]$ep.interface_guid).Trim('{}').ToLowerInvariant()
        $mac = ([string]$ep.mac).ToUpperInvariant()
        $atIndex = @($Adapter | Where-Object InterfaceIndex -eq ([int]$ep.interface_index)) | Select-Object -First 1
        $byGuid = @($Adapter | Where-Object Guid -eq $guid) | Select-Object -First 1
        if ($atIndex -and $atIndex.Guid -eq $guid -and $atIndex.Mac -eq $mac) {
            $status = if ($atIndex.Status -eq 'Up') { 'Match' } else { $linkDown = $true; 'LinkDown' }
        } elseif ($byGuid) {
            $guardsMatch = $false; $status = 'IndexChanged'
        } elseif ($atIndex) {
            $guardsMatch = $false; $status = 'InstanceReplaced'
        } else {
            $guardsMatch = $false; $status = 'AdapterAbsent'
        }
        $findings.Add([pscustomobject]@{ Kind = 'Guard'; InterfaceIndex = [int]$ep.interface_index; Target = "$mac $guid"; Status = $status })
    }
    $plannedGuids = @($endpoints | ForEach-Object { ([string]$_.interface_guid).Trim('{}').ToLowerInvariant() })
    foreach ($a in $up) {
        if ($a.Guid -and $a.Guid -notin $plannedGuids) {
            $findings.Add([pscustomobject]@{ Kind = 'UnplannedAdapter'; InterfaceIndex = $a.InterfaceIndex; Target = "$($a.Mac) $($a.Guid)"; Status = 'Unplanned' })
        }
    }

    $missing = 0
    $unowned = 0
    foreach ($action in @(if ($planHost) { $planHost.actions })) {
        $idx = [int]$action.interface_index
        $live = @($Adapter | Where-Object InterfaceIndex -eq $idx) | Select-Object -First 1
        $present = $false
        switch ([string]$action.kind) {
            'EdgeAddress' { $present = [bool]($live -and ([string]$action.target -in @($live.Ipv4))) }
            'HostRoute' {
                if ([string]$action.target -match '^(?<dst>\S+)\s+via\s+(?<hop>\S+)$') {
                    $dst = $Matches.dst; $hop = $Matches.hop
                    $present = [bool](@($Route | Where-Object { $_.InterfaceIndex -eq $idx -and $_.DestinationPrefix -eq $dst -and $_.NextHop -eq $hop }).Count)
                }
            }
            'Forwarding' { $present = [bool]($live -and $live.Forwarding -eq 'Enabled') }
            default { $present = $false }
        }
        # State the plan relied on but does not own (already_present, apply null) has no repair line,
        # and the plan's prefix guard stops the generated script while it is gone, so it is not Drift.
        $status = if ($present) { 'Present' } elseif ($action.apply) { $missing++; 'Missing' } else { $unowned++; 'MissingNotOwned' }
        $findings.Add([pscustomobject]@{ Kind = [string]$action.kind; InterfaceIndex = $idx; Target = [string]$action.target; Status = $status })
    }

    $state = if (-not $guardsMatch) { 'InstanceChanged' } elseif ($linkDown) { 'LinkDown' } elseif ($unowned -gt 0) { 'NeedsRegeneration' } elseif ($missing -gt 0) { 'Drift' } else { 'InSync' }
    return [pscustomobject]@{ State = $state; GuardsMatch = $guardsMatch; Findings = $findings.ToArray(); PlanHost = $planHost }
}

function Get-PcaiReachabilityTarget {
    [CmdletBinding()]
    param($Plan, [Parameter(Mandatory)][string]$HostName)
    if (-not $Plan) { return , @() }
    return , @(foreach ($path in @($Plan.paths | Where-Object { $_.from -eq $HostName -and $_.status -in @('Direct', 'Routed') -and $_.destination_ipv4 })) {
            $hops = @(if ($path.PSObject.Properties['hops']) { $path.hops })
            $firstHop = if ($path.status -eq 'Direct') { $path.to } elseif ($hops.Count -ge 3 -and $hops[0] -eq $HostName) { $hops[1] }
            $source = $null
            $nextHop = $null
            if ($firstHop) {
                $edges = @($Plan.edges | Where-Object { $HostName -in $_.endpoints.host -and $firstHop -in $_.endpoints.host })
                if ($edges.Count -eq 1) {
                    $localEndpoint = @($edges[0].endpoints | Where-Object host -eq $HostName)
                    $peerEndpoint = @($edges[0].endpoints | Where-Object host -eq $firstHop)
                    if ($localEndpoint.Count -eq 1 -and $peerEndpoint.Count -eq 1) {
                        $source = $localEndpoint[0]
                        $nextHop = if ($path.status -eq 'Direct') { '0.0.0.0' } else { $peerEndpoint[0].ipv4_address }
                    }
                }
            }
            [pscustomobject]@{
                Peer = [string]$path.to; Address = [string]$path.destination_ipv4; Status = [string]$path.status
                SourceAddress = if ($source) { [string]$source.ipv4_address }
                InterfaceIndex = if ($source) { [int]$source.interface_index }
                Guid = if ($source) { ([string]$source.interface_guid).Trim('{}').ToLowerInvariant() }
                Mac = if ($source) { ([string]$source.mac).ToUpperInvariant() }
                NextHop = $nextHop
            }
        })
}

function Test-PcaiSelectedRoute {
    [CmdletBinding()]
    param([Parameter(Mandatory)]$Target)
    # Ask Windows for the unconstrained best route and source. A constrained
    # lookup could find a USB4 route even while a normal connection uses LAN.
    try { $selected = @(Find-NetRoute -RemoteIPAddress $Target.Address -ErrorAction Stop) } catch { return $false }
    $source = @($selected | Where-Object { $_.PSObject.Properties['IPAddress'] })
    $route = @($selected | Where-Object { $_.PSObject.Properties['NextHop'] })
    return ($source.Count -eq 1 -and $route.Count -eq 1 -and
        $source[0].IPAddress -eq $Target.SourceAddress -and $source[0].InterfaceIndex -eq $Target.InterfaceIndex -and
        $route[0].InterfaceIndex -eq $Target.InterfaceIndex -and $route[0].NextHop -eq $Target.NextHop)
}

function Test-PcaiTcpPort {
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Address, [Parameter(Mandatory)][string]$SourceAddress, [int]$Port = 22, [int]$TimeoutMilliseconds = 1500)
    $client = [Net.Sockets.TcpClient]::new()
    try {
        $client.Client.Bind([Net.IPEndPoint]::new([Net.IPAddress]::Parse($SourceAddress), 0))
        $task = $client.ConnectAsync([Net.IPAddress]::Parse($Address), $Port)
        return ($task.Wait($TimeoutMilliseconds) -and $client.Connected)
    } catch { return $false } finally { $client.Dispose() }
}

function Test-PcaiPeerReachability {
    [CmdletBinding()]
    param([AllowEmptyCollection()][object[]]$Target = @(), [AllowEmptyCollection()][object[]]$Adapter = @(), [int]$TcpPort = 22)
    return , @(foreach ($t in $Target) {
            $ping = $false
            $tcp = $null
            $live = @($Adapter | Where-Object InterfaceIndex -eq $t.InterfaceIndex)
            $routeStatus = if (-not $IsWindows) { 'UnsupportedPlatform' }
            elseif (-not ($t.SourceAddress -and $t.InterfaceIndex -and $t.Guid -and $t.Mac -and $t.NextHop)) { 'MissingPlanEdge' }
            elseif ($live.Count -ne 1 -or $live[0].Status -ne 'Up' -or $live[0].Guid -ne $t.Guid -or $live[0].Mac -ne $t.Mac) { 'AdapterMismatch' }
            elseif (-not (Test-PcaiSelectedRoute -Target $t)) { 'RouteMismatch' }
            else { 'Match' }
            if ($routeStatus -eq 'Match') {
                try { $ping = [bool](Test-Connection -TargetName $t.Address -Count 1 -TimeoutSeconds 1 -Quiet -ErrorAction Stop) } catch { $ping = $false }
                if ($TcpPort -gt 0) { $tcp = Test-PcaiTcpPort -Address $t.Address -SourceAddress $t.SourceAddress -Port $TcpPort }
                if (($ping -or $tcp) -and -not (Test-PcaiSelectedRoute -Target $t)) {
                    $routeStatus = 'RouteChanged'
                    $ping = $false
                    $tcp = $null
                }
            }
            [pscustomobject]@{
                Peer = $t.Peer; Address = $t.Address; Path = $t.Status; Ping = $ping; Tcp = $tcp; TcpPort = $TcpPort
                SourceAddress = $t.SourceAddress; InterfaceIndex = $t.InterfaceIndex; NextHop = $t.NextHop; RouteStatus = $routeStatus
            }
        })
}

function Get-PcaiUsb4Service {
    <# Reports PC-AI's own USB4 scheduled tasks (Windows) or systemd units (Linux). Read-only. #>
    [CmdletBinding()]
    param()
    $items = [Collections.Generic.List[object]]::new()
    if ($IsWindows) {
        $tasks = @(Get-ScheduledTask -ErrorAction SilentlyContinue | Where-Object {
                ($_.TaskPath -eq '\PC-AI\' -and $_.TaskName -match 'Thunderbolt|Usb4') -or $_.TaskName -match '^Rclone-.*Thunderbolt' })
        foreach ($t in $tasks) {
            $info = $t | Get-ScheduledTaskInfo -ErrorAction SilentlyContinue
            $items.Add([pscustomobject]@{
                    Name       = "$($t.TaskPath)$($t.TaskName)"
                    Kind       = 'ScheduledTask'
                    # What the task actually runs, so recovery can refuse one that could mutate the network.
                    Action     = (@($t.Actions | ForEach-Object { "$($_.Execute) $($_.Arguments)".Trim() }) -join ' && ')
                    State      = [string]$t.State
                    Principal  = [string]$t.Principal.UserId
                    LastResult = if ($info) { [int64]$info.LastTaskResult } else { $null }
                    LastRun    = if ($info -and $info.LastRunTime) { $info.LastRunTime.ToUniversalTime().ToString('o') } else { $null }
                })
        }
    } elseif ($IsLinux -and (Get-Command systemctl -ErrorAction SilentlyContinue)) {
        foreach ($scope in @('system', 'user')) {
            $scopeArgs = if ($scope -eq 'user') { @('--user') } else { @() }
            $r = Invoke-PcaiBoundedCommand -FilePath 'systemctl' -ArgumentList ($scopeArgs + @('list-unit-files', 'pcai-usb4*', '--no-legend', '--no-pager')) -TimeoutSeconds 10
            foreach ($line in @($r.Stdout -split "`n" | Where-Object { $_.Trim() })) {
                $parts = $line.Trim() -split '\s+'
                $active = Invoke-PcaiBoundedCommand -FilePath 'systemctl' -ArgumentList ($scopeArgs + @('is-active', $parts[0])) -TimeoutSeconds 5
                $items.Add([pscustomobject]@{ Name = $parts[0]; Kind = "systemd-$scope"; State = "$($parts[1])/$($active.Stdout.Trim())"; Principal = $scope; LastResult = $active.ExitCode; LastRun = $null })
            }
        }
    }
    return , $items.ToArray()
}

function Get-PcaiServiceRecoveryPlan {
    <#
    .SYNOPSIS
    Chooses which PC-AI USB4 tasks or units to restart. Pure function.
    .DESCRIPTION
    Only allow-listed, enabled, read-only observers that last failed are restarted. A disabled
    task stays disabled: enabling one is an owner decision (\PC-AI\Usb4PeerNetwork runs -Apply).
    A name on the allow-list is not enough: a scheduled task is restarted only when its recorded
    action is known, passes no -Apply and does not run the startup coordinator
    (Invoke-ThunderboltStartup.ps1 runs the enrolled controller with -Apply). Anything else is
    reported as MutatingAction and left alone, in Observe and Apply mode alike.
    #>
    [CmdletBinding()]
    param([AllowEmptyCollection()][object[]]$Service = @(), [string[]]$AllowList = @())
    return , @(foreach ($s in $Service) {
            $allowed = $s.Name -in $AllowList -or (Split-Path -Leaf $s.Name) -in $AllowList
            $action = if ($s.PSObject.Properties['Action']) { [string]$s.Action } else { '' }
            $mutating = $s.Kind -eq 'ScheduledTask' -and (-not $action -or $action -match '(?i)(^|\s)-Apply\b|Invoke-ThunderboltStartup')
            $decision = if (-not $allowed) { 'ReportOnly' }
            elseif ($s.State -match '^Disabled' -or $s.State -match '^disabled') { 'LeaveDisabled' }
            elseif ($mutating) { 'MutatingAction' }
            elseif ($s.State -eq 'Running' -or $s.State -match '/active$') { 'Running' }
            elseif ($null -ne $s.LastResult -and $s.LastResult -ne 0) { 'Restart' }
            else { 'Healthy' }
            [pscustomobject]@{ Name = $s.Name; Kind = $s.Kind; State = $s.State; Decision = $decision }
        })
}

function Invoke-PcaiServiceRecovery {
    [CmdletBinding()]
    param([AllowEmptyCollection()][object[]]$Decision = @())
    return , @(foreach ($d in @($Decision | Where-Object Decision -eq 'Restart')) {
            $outcome = 'Started'
            try {
                if ($d.Kind -eq 'ScheduledTask') {
                    $path = $d.Name.Substring(0, $d.Name.LastIndexOf('\') + 1)
                    Start-ScheduledTask -TaskPath $path -TaskName (Split-Path -Leaf $d.Name) -ErrorAction Stop
                } elseif ($d.Kind -eq 'systemd-user') {
                    $r = Invoke-PcaiBoundedCommand -FilePath 'systemctl' -ArgumentList @('--user', 'restart', $d.Name) -TimeoutSeconds 30
                    if ($r.ExitCode -ne 0) { $outcome = "Failed: $($r.Stderr.Trim())" }
                } else {
                    $outcome = 'NeedsRoot'
                }
            } catch { $outcome = "Failed: $($_.Exception.Message)" }
            [pscustomobject]@{ Name = $d.Name; Outcome = $outcome }
        })
}

function Get-PcaiObserverReceipt {
    <# The existing read-only startup observer's receipt (docs/usb4/windows-boot.md), if any. #>
    [CmdletBinding()]
    param([string]$Path = (Join-Path $HOME '.machine/logs/usb4-boot/current.json'))
    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    $item = Get-Item -LiteralPath $Path
    $state = $null
    # pcai.usb4-boot-observation/v1 keeps the verdict in result.State.
    try {
        $doc = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json -AsHashtable
        $state = if ($doc.ContainsKey('result') -and $doc.result -is [Collections.IDictionary]) { [string]$doc.result['State'] } else { 'Unknown' }
    } catch { $state = 'Unreadable' }
    return [pscustomobject]@{ Path = $Path; State = $state; AgeMinutes = [math]::Round(([DateTime]::UtcNow - $item.LastWriteTimeUtc).TotalMinutes, 1) }
}

function Test-PcaiAdminOwnedPath {
    <#
    .SYNOPSIS
    True when a file or directory is safe for a SYSTEM task to trust.
    .DESCRIPTION
    Auto-apply executes command text from the plan, so a user-writable policy, plan or status
    root would be a privilege escalation. The path and its parent must be owned by
    Administrators or SYSTEM and grant no other account a right to change them. Every further
    ancestor, the volume root included, must not be a reparse point and must be owned by
    Administrators, SYSTEM or TrustedInstaller; an ancestor may still let Users create entries
    (as %ProgramData% and C:\ do), because that does not let them replace an existing child.
    A root that grants Users DeleteChild (possible on a custom volume) is refused.
    TrustedInstaller's own rights on an ancestor are trusted.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Path)
    if (-not $IsWindows) { return $false }
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    $trustedOwners = $script:PcaiAdminSids + @('S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464')
    $chain = [Collections.Generic.List[string]]::new()
    $cursor = (Get-Item -LiteralPath $Path -Force).FullName
    while ($cursor) { $chain.Add($cursor); $cursor = Split-Path -Parent $cursor }
    for ($i = 0; $i -lt $chain.Count; $i++) {
        $p = $chain[$i]
        $item = Get-Item -LiteralPath $p -Force
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { return $false }
        $acl = Get-Acl -LiteralPath $p
        $owner = $acl.GetOwner([Security.Principal.SecurityIdentifier]).Value
        if ($i -le 1 -and $owner -notin $script:PcaiAdminSids) { return $false }
        if ($owner -notin $trustedOwners) { return $false }
        # The path itself: no other account may write it at all. Every ancestor: no other account
        # may delete, rename, re-permission or take it over (Delete, DeleteChild, WriteDAC,
        # WriteOwner, generic write/all); creating new entries, as %ProgramData% allows, is fine.
        $mask = if ($i -eq 0) { $script:PcaiWriteRightsMask } else { [int64]0x500D0040 }
        foreach ($rule in $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])) {
            if ($rule.AccessControlType -ne 'Allow' -or $rule.IdentityReference.Value -in $trustedOwners) { continue }
            if ($rule.PropagationFlags -band [Security.AccessControl.PropagationFlags]::InheritOnly) { continue }
            if ([int64]$rule.FileSystemRights -band $mask) { return $false }
        }
    }
    return $true
}

function New-PcaiProtectedStatusRoot {
    <#
    .SYNOPSIS
    Creates a directory owned by Administrators with full control for Administrators and SYSTEM
    and read access for Users, so a standard user cannot plant files the SYSTEM task trusts.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { $null = New-Item -ItemType Directory -Path $Path -Force }
    $acl = [Security.AccessControl.DirectorySecurity]::new()
    $acl.SetAccessRuleProtection($true, $false)
    $acl.SetOwner([Security.Principal.SecurityIdentifier]'S-1-5-32-544')
    foreach ($sid in $script:PcaiAdminSids) {
        $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new([Security.Principal.SecurityIdentifier]$sid, 'FullControl', 'ContainerInherit, ObjectInherit', 'None', 'Allow'))
    }
    $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new([Security.Principal.SecurityIdentifier]'S-1-5-32-545', 'ReadAndExecute', 'ContainerInherit, ObjectInherit', 'None', 'Allow'))
    Set-Acl -LiteralPath $Path -AclObject $acl
}

function Get-PcaiAutoApplyPolicy {
    [CmdletBinding()]
    param([string]$Path = $(if ($IsWindows) { Join-Path $env:ProgramData 'pcai-usb4\link-health\auto-apply.json' } else { '/etc/pcai-usb4/link-health-auto-apply.json' }))
    $policy = [pscustomobject]@{ Path = $Path; Enabled = $false; PlanPath = $null; Reason = 'No auto-apply policy (default off)' }
    if (-not (Test-Path -LiteralPath $Path)) { return $policy }
    if (-not (Test-PcaiAdminOwnedPath -Path $Path)) { $policy.Reason = 'Policy is not admin-owned or is writable by another account; ignored'; return $policy }
    # A hashtable, so an omitted optional field reads as $null under strict mode instead of throwing.
    $raw = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json -AsHashtable
    if ($raw['schema'] -ne $script:PcaiAutoApplySchema) { $policy.Reason = "Policy schema '$($raw['schema'])' is not $script:PcaiAutoApplySchema"; return $policy }
    $policy.PlanPath = [string]$raw['planPath']
    if ($raw['enabled'] -ne $true) { $policy.Reason = 'Policy present, enabled=false'; return $policy }
    if (-not $policy.PlanPath -or -not (Test-PcaiAdminOwnedPath -Path $policy.PlanPath)) { $policy.Reason = 'Policy planPath is missing or not admin-owned'; return $policy }
    $policy.Enabled = $true
    $policy.Reason = 'Enabled by admin-owned policy'
    return $policy
}

function Get-PcaiAutoApplyDecision {
    <# Decides whether Apply mode may run this host's plan block. Pure function. #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$RunMode,
        [Parameter(Mandatory)][bool]$Elevated,
        [Parameter(Mandatory)]$Policy,
        [Parameter(Mandatory)]$Comparison,
        $PlanWindow
    )
    $refuse = {
        param($r) [pscustomobject]@{ Apply = $false; Reason = $r }
    }
    if ($RunMode -ne 'Apply') { return (& $refuse 'Observe mode') }
    if (-not $IsWindows) { return (& $refuse 'route-plan apply lines are Windows-only') }
    if (-not $Policy.Enabled) { return (& $refuse $Policy.Reason) }
    if (-not $Elevated) { return (& $refuse 'Apply mode needs an elevated process') }
    switch ($Comparison.State) {
        'Drift' {
            if (-not $PlanWindow) { return (& $refuse 'No verified route plan validity window') }
            if ($PlanWindow.State -ne 'Fresh') { return (& $refuse $PlanWindow.Reason) }
            return [pscustomobject]@{ Apply = $true; Reason = 'Guards match and planned state is missing' }
        }
        'InstanceChanged' { return (& $refuse 'Adapter instance changed; the plan must be regenerated from a fresh observation of every host') }
        default { return (& $refuse "Nothing to apply in state $($Comparison.State)") }
    }
}

function New-PcaiHostApplyScript {
    <# Renders this host's guard, preflight and apply lines. The planner's lines are idempotent and journaled. #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]$PlanHost, [Parameter(Mandatory)][string]$PlanId, [string]$Source,
        [Parameter(Mandatory)][DateTimeOffset]$EvaluatedAtUtc, [Parameter(Mandatory)][DateTimeOffset]$ExpiresAtUtc
    )
    $lines = [Collections.Generic.List[string]]::new()
    $lines.Add('#Requires -Version 7.0')
    $lines.Add('#Requires -RunAsAdministrator')
    $lines.Add("# Host $($PlanHost.host), plan $PlanId, from $Source. Generated by Invoke-PcaiLinkHealth; review before running.")
    $lines.Add('$ErrorActionPreference = ''Stop''')
    $lines.Add("# Observation expires at $($ExpiresAtUtc.UtcDateTime.ToString('o')).")
    $lines.Add(('function Assert-PcaiPlanWindow {{ $nowTicks = [DateTime]::UtcNow.Ticks; if ($nowTicks -lt {0}L -or $nowTicks -ge {1}L) {{ throw ''USB4 route plan is outside its validity window. Regenerate it from fresh observations.'' }} }}' -f $EvaluatedAtUtc.UtcDateTime.Ticks, $ExpiresAtUtc.UtcDateTime.Ticks))
    $lines.Add('Assert-PcaiPlanWindow')
    foreach ($g in @($PlanHost.guard)) { $lines.Add([string]$g) }
    foreach ($q in @($PlanHost.preflight)) { $lines.Add("$q | Format-Table -AutoSize | Out-String -Width 200") }
    foreach ($a in @($PlanHost.actions)) {
        if ($a.apply) {
            $lines.Add("# $($a.kind) ifIndex $($a.interface_index) $($a.target)")
            $lines.Add('Assert-PcaiPlanWindow')
            $lines.Add([string]$a.apply)
        }
    }
    return ($lines -join [Environment]::NewLine) + [Environment]::NewLine
}

function Get-PcaiLinkHealthSeverity {
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$State, [AllowEmptyCollection()][object[]]$Reachability = @())
    $unreachable = @($Reachability | Where-Object { -not $_.Ping }).Count
    switch ($State) {
        { $_ -in @('InSync', 'Absent', 'NoPlan', 'NotInPlan', 'Healthy') } { if ($unreachable) { return 'warn' } return 'ok' }
        default { return 'warn' }
    }
}

function Get-PcaiLinkHealthExitCode {
    <#
    .SYNOPSIS
    Process exit code for a finished run: 0 ok, 2 warn (0 with -ExitZeroOnWarning). Errors throw and exit 1.
    -UntrustedRoot marks a run that rejected its status root and so persisted nothing (no status.json, no
    history, no bus post, and a hidden task discards stdout): the exit code is then the only alert, so it
    stays 2 even with -ExitZeroOnWarning. A failure must never become silent.
    #>
    [CmdletBinding()]
    param([string]$Severity, [switch]$ExitZeroOnWarning, [switch]$UntrustedRoot)
    if ($UntrustedRoot) { return 2 }
    if ($Severity -eq 'ok' -or $ExitZeroOnWarning) { return 0 }
    return 2
}

function Get-PcaiLinkHealthFingerprint {
    <# Hash of the facts that matter for a notification; timestamps and ages are excluded. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)]$Status)
    $facts = [ordered]@{
        state    = $Status.state
        severity = $Status.severity
        adapters = @($Status.adapters | Sort-Object Guid, Mac | ForEach-Object { "$($_.Guid)|$($_.Mac)|$($_.Status)|$($_.Ipv4 -join ',')|$($_.Forwarding)" })
        findings = @($Status.comparison.Findings | ForEach-Object { "$($_.Kind)|$($_.InterfaceIndex)|$($_.Target)|$($_.Status)" })
        reach    = @($Status.reachability | ForEach-Object { "$($_.Address)|$($_.Ping)|$($_.RouteStatus)" })
        services = @($Status.services | ForEach-Object { "$($_.Name)|$($_.State)" })
        planId   = $Status.plan.planId
        planValidity = $Status.plan.validity
        reregistration = if ($Status.PSObject.Properties['reregistration'] -and $Status.reregistration) { "$($Status.reregistration.State)|$(@($Status.reregistration.Findings) -join ';')" }
    }
    $bytes = [Text.Encoding]::UTF8.GetBytes(($facts | ConvertTo-Json -Depth 5 -Compress))
    return [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()
}

function Format-PcaiLinkHealthSummary {
    [CmdletBinding()]
    param([Parameter(Mandatory)]$Status)
    $up = @($Status.adapters | Where-Object Status -eq 'Up').Count
    $reach = @($Status.reachability)
    $ok = @($reach | Where-Object Ping).Count
    $missing = @($Status.comparison.Findings | Where-Object { $_.Status -in @('Missing', 'InstanceReplaced', 'AdapterAbsent', 'IndexChanged', 'LinkDown') } |
            ForEach-Object { "$($_.Kind) if$($_.InterfaceIndex) $($_.Target) $($_.Status)" })
    $text = "LINK-HEALTH $($Status.host) [$($Status.trigger)] state=$($Status.state) severity=$($Status.severity) usb4 up=$up/$(@($Status.adapters).Count) peers=$ok/$($reach.Count)"
    if ($Status.plan.planId) { $text += " plan=$($Status.plan.planId)" }
    if ($missing) { $text += '; ' + ($missing -join '; ') }
    if ($Status.autoApply.Outcome) { $text += "; auto-apply: $($Status.autoApply.Outcome)" }
    if ($Status.PSObject.Properties['reregistration'] -and $Status.reregistration -and $Status.reregistration.State -notin @('NotApplicable', 'InSync')) { $text += "; reregistration: $($Status.reregistration.State)" }
    foreach ($g in @($Status.guidance)) { $text += "; $g" }
    return $text
}

function Write-PcaiAtomicFile {
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Path, [Parameter(Mandatory)][string]$Content)
    $tmp = "$Path.tmp-$PID"
    [IO.File]::WriteAllText($tmp, $Content, [Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $tmp -Destination $Path -Force
}

function Send-PcaiBusStatus {
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Body, [Parameter(Mandatory)][string]$HostName, [string]$Thread = 'machine-hygiene')
    # Scheduled tasks and systemd user units can start with a shorter PATH than a login shell.
    $exe = if ($IsWindows) { 'agent-bus.exe' } else { 'agent-bus' }
    $candidates = @(
        (Get-Command agent-bus -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1 | ForEach-Object Source)
        (Join-Path $HOME "bin/$exe")
        (Join-Path $HOME ".local/bin/$exe")
    ) | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) }
    $bus = @($candidates) | Select-Object -First 1
    if (-not $bus) { return 'agent-bus not found' }
    $r = Invoke-PcaiBoundedCommand -FilePath $bus -TimeoutSeconds 30 -ArgumentList @(
        'send', '--from-agent', "pcai-link-health-$HostName", '--to-agent', 'all', '--topic', 'status',
        '--thread-id', $Thread, '--tag', 'repo:PC-AI', '--tag', "host:$HostName", '--body', $Body, '--encoding', 'compact')
    if ($r.ExitCode -eq 0) { return 'posted' }
    return "agent-bus exit $($r.ExitCode): $(($r.Stderr + $r.Stdout).Trim() -replace '\s+', ' ')"
}

function Enter-PcaiRunLock {
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Root)
    try {
        return [IO.File]::Open((Join-Path $Root 'run.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    } catch [IO.IOException] { return $null }
}

# ---------------------------------------------------------------------------------------------
# Re-registration after a USB4 adapter instance change
#
# Windows creates a new adapter instance (new GUID, MAC and ifIndex) when a USB4 cable path
# changes. The new instance has none of this host's deterministic link-local/ULA addresses, MTU,
# metric or /128 peer routes, so every alias pinned to the old instance breaks (PC-AI#459). The
# route-plan comparison above deliberately never re-applies a plan across an instance change.
# This path re-applies only this host's selected adapters (`pcai-tb register --apply --repair-adapter`),
# carries the peer forward from the replaced instance's /128 routes, withdraws those routes from
# a still-present old instance, and journals every step. Peer identity is not taken from a MAC:
# `pcai-tb register` binds peers by discovery, and ssh paths verify host keys (pcai-tb connect).
# ---------------------------------------------------------------------------------------------

$script:PcaiInstanceLedgerSchema = 'pcai.usb4-instance-ledger/v1'
$script:PcaiReregisterJournalSchema = 'pcai.usb4-reregister-journal/v1'

function ConvertTo-PcaiIpText {
    <# Canonical text for an IPv6/IPv4 address or prefix; $null when unparsable. Pure. #>
    [CmdletBinding()]
    param([string]$Value)
    if (-not $Value) { return $null }
    $addr, $len = ([string]$Value -split '%')[0] -split '/', 2
    $ip = $null
    if (-not [Net.IPAddress]::TryParse($addr, [ref]$ip)) { return $null }
    $text = $ip.ToString().ToLowerInvariant()
    if ($len) { return "$text/$len" }
    return $text
}

function Resolve-PcaiTbPath {
    <#
    .SYNOPSIS
    Finds pcai-tb. Apply mode only accepts the configured path or the admin-owned
    %ProgramData%\pcai-usb4\bin copy, never a user-writable ~/bin or PATH entry.
    #>
    [CmdletBinding()]
    param([string]$Configured, [ValidateSet('Observe', 'Apply')][string]$RunMode = 'Observe')
    $exe = if ($IsWindows) { 'pcai-tb.exe' } else { 'pcai-tb' }
    $candidates = [Collections.Generic.List[string]]::new()
    if ($Configured) { $candidates.Add($Configured) }
    if ($IsWindows -and $env:ProgramData) { $candidates.Add((Join-Path $env:ProgramData "pcai-usb4\bin\$exe")) }
    if (-not $IsWindows) { $candidates.Add("/usr/local/bin/$exe") }
    if ($RunMode -eq 'Observe') {
        $onPath = Get-Command pcai-tb -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($onPath) { $candidates.Add($onPath.Source) }
        $candidates.Add((Join-Path $HOME "bin/$exe"))
        $candidates.Add((Join-Path $HOME ".local/bin/$exe"))
    }
    foreach ($c in $candidates) {
        if ($c -and (Test-Path -LiteralPath $c -PathType Leaf)) {
            return (Get-Item -LiteralPath $c -Force).FullName
        }
    }
    return $null
}

function Get-PcaiNativeUsb4Identity {
    <# Reads the native identity for this host or a named peer. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$PcaiTb, [string]$RegistryPath, [string]$ComputerName)
    $arguments = @('identity', '--compact')
    if ($ComputerName) { $arguments += @('--computer', $ComputerName) }
    if ($RegistryPath) { $arguments += @('--registry', $RegistryPath) }
    $r = Invoke-PcaiBoundedCommand -FilePath $PcaiTb -ArgumentList $arguments -TimeoutSeconds 20
    if ($r.ExitCode -ne 0 -or -not $r.Stdout.Trim()) { return $null }
    return ($r.Stdout | ConvertFrom-Json -AsHashtable -ErrorAction Stop)
}

function Get-PcaiLocalUsb4Identity {
    <# This host's deterministic link-local and ULA addresses from `pcai-tb identity`. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$PcaiTb, [string]$RegistryPath)
    $id = Get-PcaiNativeUsb4Identity -PcaiTb $PcaiTb -RegistryPath $RegistryPath
    if (-not $id) { return $null }
    return [pscustomobject]@{
        ComputerName = [string]$id.ComputerName
        LinkLocal    = @($id.AllLinkLocalAddresses | ForEach-Object { ConvertTo-PcaiIpText $_ } | Where-Object { $_ })
        Ula          = @($id.AllUlaAddresses | ForEach-Object { ConvertTo-PcaiIpText $_ } | Where-Object { $_ })
    }
}

function Get-PcaiUsb4Ipv6State {
    <# IPv6 addresses and /128 host routes per USB4 ifIndex (Windows). Keys are ifIndex values. #>
    [CmdletBinding()]
    param([int[]]$InterfaceIndex)
    $state = @{}
    if (-not $IsWindows -or -not $InterfaceIndex) { return $state }
    foreach ($idx in $InterfaceIndex) { $state[$idx] = [pscustomobject]@{ Addresses = @(); HostRoutes = @() } }
    $addresses = @(Get-NetIPAddress -AddressFamily IPv6 -ErrorAction Stop | Where-Object { [int]$_.InterfaceIndex -in $InterfaceIndex })
    $routes = @(Get-NetRoute -AddressFamily IPv6 -ErrorAction Stop | Where-Object { [int]$_.ifIndex -in $InterfaceIndex -and ([string]$_.DestinationPrefix).EndsWith('/128') })
    foreach ($idx in $InterfaceIndex) {
        $state[$idx].Addresses = @($addresses | Where-Object { [int]$_.InterfaceIndex -eq $idx } | ForEach-Object { ConvertTo-PcaiIpText $_.IPAddress })
        # A host's own addresses also appear as Local /128 routes; only on-link peer routes count.
        $state[$idx].HostRoutes = @($routes | Where-Object { [int]$_.ifIndex -eq $idx -and [string]$_.NextHop -eq '::' } |
                ForEach-Object { ConvertTo-PcaiIpText $_.DestinationPrefix } |
                Where-Object { (($_ -split '/')[0]) -notin $state[$idx].Addresses })
    }
    return $state
}

function Get-PcaiPeerUlaMap {
    <#
    .SYNOPSIS
    Maps each peer's primary ULA to its name. `pcai-tb identity` supplies the derived primary
    ULA for peers that omit the optional `shortUla` registry field.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$PcaiTb, [string]$RegistryPath)
    $map = @{}
    if (-not $RegistryPath) { return $map }
    $reg = Get-Content -LiteralPath $RegistryPath -Raw -ErrorAction Stop | ConvertFrom-Json -AsHashtable -ErrorAction Stop
    $peers = $reg['fleetPeers']
    if (-not $peers -and $reg['peers'] -is [array]) { $peers = $reg['peers'] }
    foreach ($p in $peers) {
        $name = ([string]$p['name']).ToLowerInvariant()
        $address = [string]$p['shortUla']
        if (-not $address) {
            $id = Get-PcaiNativeUsb4Identity -PcaiTb $PcaiTb -RegistryPath $RegistryPath -ComputerName $name
            if (-not $id -or $id['IsKnownFleetPeer'] -ne $true -or $id['ComputerName'] -ne $name) {
                throw "pcai-tb identity could not resolve '$name' from the selected registry"
            }
            $address = [string]$id['PrimaryUla']
        }
        $ula = ConvertTo-PcaiIpText $address
        if (-not $ula -or -not $ula.Contains(':') -or $ula.Contains('/')) { throw "Peer '$name' has no valid primary ULA" }
        $prefix = "$ula/128"
        if ($map.ContainsKey($prefix)) { throw "Peer primary ULA $prefix is shared by '$($map[$prefix])' and '$name'" }
        $map[$prefix] = $name
    }
    return $map
}

function Resolve-PcaiPeerRegistryPath {
    <#
    .SYNOPSIS
        Chooses the thunderbolt-peers.json file: explicit path, then PCAI_TB_REGISTRY, then the per-OS default.
    .DESCRIPTION
        The peer registry holds real fleet addressing (LAN, USB4 and tailnet addresses, adapter MACs), so it never
        lives in the repository. This function is the one place the PowerShell side decides where it lives, in the
        same order as `pcai-tb` (see Native/pcai_core/pcai_tb_cli/src/identity.rs, resolve_registry_location):

          1. -ExplicitPath (the caller's -RegistryPath / -ConfigPath parameter)
          2. the PCAI_TB_REGISTRY environment variable
          3. Windows: <home>\.machine\thunderbolt-peers.json
             other systems: $XDG_CONFIG_HOME/pcai/thunderbolt-peers.json (else <home>/.config/pcai/thunderbolt-peers.json),
             then <home>/.machine/thunderbolt-peers.json, because ~/.machine is the fleet's private config directory on every OS

        There is no repository, module-root or built-in fallback. A set-but-missing PCAI_TB_REGISTRY is an error so a
        typo cannot quietly select the default. The parameters other than -ExplicitPath default to the process
        environment and exist so tests can pass values without changing it.

        Four copies of this function exist because the Drivers module, the Network module and the Tools scripts
        cannot depend on one another and this script is deployed on its own: Modules/PC-AI.Drivers/Private,
        Modules/PC-AI.Network/Private/Endpoint-Helpers.ps1, Tools/SystemScripts/Networking/Resolve-PcaiPeerRegistryPath.ps1
        and this file. Tests/Unit/PcaiPeerRegistryPath.Tests.ps1 runs identical cases against all four so they cannot drift.
    .PARAMETER ExplicitPath
        Path the caller was given on its command line. Used as is, even when the file does not exist.
    .PARAMETER EnvironmentValue
        Value of PCAI_TB_REGISTRY. Empty means unset.
    .PARAMETER HomePath
        Home directory. A null or empty home yields no default.
    .PARAMETER XdgConfigHome
        XDG_CONFIG_HOME. A relative value is ignored, as the XDG specification requires.
    .PARAMETER OnWindows
        Whether to use the Windows default (.machine) instead of the XDG default.
    .OUTPUTS
        PSCustomObject with Path (string, or $null when there is no home), Origin (Flag, Environment or Default) and
        Searched (every path considered, in order). For a default, Path is the first existing candidate, else the first.
    .EXAMPLE
        Resolve-PcaiPeerRegistryPath -HomePath 'C:\Users\example' -OnWindows $true -EnvironmentValue ''
        # Path = C:\Users\example\.machine\thunderbolt-peers.json, Origin = Default
    #>
    [CmdletBinding()]
    param(
        [string]$ExplicitPath,
        [string]$EnvironmentValue = $env:PCAI_TB_REGISTRY,
        [string]$HomePath = $HOME,
        [string]$XdgConfigHome = $env:XDG_CONFIG_HOME,
        [bool]$OnWindows = [bool]($PSVersionTable.PSVersion.Major -lt 6 -or $IsWindows)
    )

    if (-not [string]::IsNullOrWhiteSpace($ExplicitPath)) {
        return [pscustomobject]@{ Path = $ExplicitPath; Origin = 'Flag'; Searched = @($ExplicitPath) }
    }
    if (-not [string]::IsNullOrWhiteSpace($EnvironmentValue)) {
        if (-not (Test-Path -LiteralPath $EnvironmentValue -PathType Leaf)) {
            throw "PCAI_TB_REGISTRY does not name a regular file: $EnvironmentValue"
        }
        return [pscustomobject]@{ Path = $EnvironmentValue; Origin = 'Environment'; Searched = @($EnvironmentValue) }
    }
    if ([string]::IsNullOrWhiteSpace($HomePath)) {
        return [pscustomobject]@{ Path = $null; Origin = 'Default'; Searched = @() }
    }
    $machine = Join-Path (Join-Path $HomePath '.machine') 'thunderbolt-peers.json'
    $candidates = if ($OnWindows) {
        @($machine)
    } elseif (-not [string]::IsNullOrWhiteSpace($XdgConfigHome) -and [System.IO.Path]::IsPathRooted($XdgConfigHome)) {
        @((Join-Path (Join-Path $XdgConfigHome 'pcai') 'thunderbolt-peers.json'), $machine)
    } else {
        @((Join-Path (Join-Path (Join-Path $HomePath '.config') 'pcai') 'thunderbolt-peers.json'), $machine)
    }
    $candidates = @($candidates)  # a single Windows candidate would otherwise unroll to a string
    # The first existing candidate wins; when none exists the first one is reported, with every path searched.
    $found = $candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    return [pscustomobject]@{ Path = $(if ($found) { $found } else { $candidates[0] }); Origin = 'Default'; Searched = @($candidates) }
}

function Resolve-PcaiRegistryPath {
    # Order: the configured registryPath, then (Observe only) PCAI_TB_REGISTRY, then the admin-owned
    # %ProgramData% copy, then (Observe only) the per-OS default. Apply mode never reads the environment or a
    # user-writable default, so PCAI_TB_REGISTRY cannot bypass the admin-owned registry gate. There is no
    # repository fallback: the registry holds real fleet addressing and the repository ships only an example.
    [CmdletBinding()]
    param([string]$Configured, [ValidateSet('Observe', 'Apply')][string]$RunMode = 'Observe')
    # The configured file wins before the environment is consulted: a stale PCAI_TB_REGISTRY must not stop a valid
    # configured registry from being used (the shared resolver throws when the variable names a missing file).
    if ($Configured -and (Test-Path -LiteralPath $Configured -PathType Leaf)) { return (Resolve-Path -LiteralPath $Configured).Path }
    $observed = if ($RunMode -eq 'Observe') { Resolve-PcaiPeerRegistryPath } else { $null }
    $candidates = @(
        if ($observed -and $observed.Origin -eq 'Environment') { $observed.Path }
        if ($IsWindows -and $env:ProgramData) { Join-Path $env:ProgramData 'pcai-usb4\thunderbolt-peers.json' }
        if ($observed -and $observed.Origin -eq 'Default') { $observed.Path }
    )
    foreach ($c in $candidates) { if ($c -and (Test-Path -LiteralPath $c -PathType Leaf)) { return (Resolve-Path -LiteralPath $c).Path } }
    return $null
}

function Read-PcaiInstanceLedger {
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Root)
    $path = Join-Path $Root 'usb4-instances.json'
    if (-not (Test-Path -LiteralPath $path)) { return , @() }
    try { $raw = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json } catch { return , @() }
    if ($raw.schema -ne $script:PcaiInstanceLedgerSchema) { return , @() }
    return , @($raw.instances)
}

function Compare-PcaiUsb4Instance {
    <#
    .SYNOPSIS
    Classifies each present USB4 adapter against the instance ledger and this host's identity.
    Pure function.
    .DESCRIPTION
    A repair candidate (an Up adapter that is New, IndexChanged or PendingRepair) needs more than
    this host's link-local and ULA addresses: it also needs the /128 peer routes the replaced instance carried.
    `register --apply` can install the addresses while discovery binds no peer, and a recovery
    that stopped there would never restore the routes (codex review of #466 at 7c4fea99).
    RequiredRoutes are the ledger routes for this instance and the recorded or live routes from
    absent or disconnected adapters. When a peer map is given, only mapped prefixes qualify.
    Windows assigns this host's ULAs once. A secondary still requires its own scoped LLAs.
    A carried peer route on a secondary cannot prove egress through the ULA owner.
    .OUTPUTS
    Adapters: Guid, Mac, InterfaceIndex, Status, Instance (Same, New, IndexChanged, PendingRepair, Unknown),
    Registered, Missing (absent local link-local or ULA addresses), HostRoutes, PreviousRoutes,
    RequiredRoutes, RoutesMissing, RepairComplete (Registered and no required route missing;
    for a New, IndexChanged or PendingRepair instance also observed Up) and NeedsRepair (Up, and
    either a repair candidate that is not complete or a Same instance missing a recorded peer
    route).
    Replaced: ledger instances whose GUID is no longer present.
    #>
    [CmdletBinding()]
    param(
        [AllowEmptyCollection()][object[]]$Ledger = @(),
        [AllowEmptyCollection()][object[]]$Adapter = @(),
        [hashtable]$Ipv6State = @{},
        $LocalIdentity,
        [hashtable]$UlaToPeer = @{}
    )
    $present = @($Adapter | ForEach-Object Guid)
    $replaced = @($Ledger | Where-Object { $_.guid -notin $present })
    $routesOf = { param($a) $v = $Ipv6State[[int]$a.InterfaceIndex]; if ($v) { @($v.HostRoutes) } }
    $upAdapters = @($Adapter | Where-Object Status -eq 'Up')
    $upGuids = @($upAdapters | ForEach-Object Guid)
    $carried = @(
        $Ledger | Where-Object { $_.guid -notin $upGuids } | ForEach-Object routes
        $Adapter | Where-Object Status -ne 'Up' | ForEach-Object { & $routesOf $_ }
    )
    $hasLocalIdentity = $LocalIdentity -and $LocalIdentity.LinkLocal -and $LocalIdentity.Ula
    $holders = @(if ($hasLocalIdentity) {
            foreach ($link in $Adapter) {
                $state = $Ipv6State[[int]$link.InterfaceIndex]
                if ($state -and @($state.Addresses | Where-Object { $_ -in $LocalIdentity.Ula }).Count) { $link }
            }
        })
    $owners = @($holders | Where-Object Status -eq 'Up')
    $owner = $null
    if ($owners.Count -eq 1) {
        $assigned = $Ipv6State[[int]$owners[0].InterfaceIndex].Addresses
        if (-not @($LocalIdentity.Ula | Where-Object { $_ -notin $assigned }).Count) { $owner = $owners[0] }
    }
    # Match windows_ula_owner for a scoped repair. An absent owner leaves its
    # lowest-index surviving port eligible, even if that port's GUID is Same.
    # A disconnected holder blocks election. Only readback grants route credit.
    $ownerRepair = $null
    if ($hasLocalIdentity -and -not $owner) {
        if (-not $holders.Count) {
            $ownerRepair = $upAdapters | Sort-Object { [int]$_.InterfaceIndex } | Select-Object -First 1
        } elseif ($holders.Count -eq 1 -and $owners.Count -eq 1) {
            $ownerRepair = $owners[0]
        }
    }
    $upRoutes = @(foreach ($link in $upAdapters) {
            if ($owner -and $link.InterfaceIndex -eq $owner.InterfaceIndex) { & $routesOf $link }
            elseif ($upAdapters.Count -eq 1) { & $routesOf $link }
        })
    $requiredAddresses = @(
        if ($LocalIdentity) {
            $LocalIdentity.LinkLocal
            $LocalIdentity.Ula
        }
    )
    $rows = foreach ($a in $Adapter) {
        $prev = @($Ledger | Where-Object { $_.guid -eq $a.Guid }) | Select-Object -First 1
        # A recorded instance whose repair has not succeeded yet (it was down, or the repair was
        # refused or failed) stays PendingRepair instead of becoming Same.
        $pending = [bool]($prev -and $prev.PSObject.Properties['pendingRepair'] -and $prev.pendingRepair)
        $instance = if (-not $Ledger.Count) { 'Unknown' } elseif (-not $prev) { 'New' } elseif ($pending) { 'PendingRepair' } elseif ([int]$prev.ifIndex -ne $a.InterfaceIndex) { 'IndexChanged' } else { 'Same' }
        $v6 = $Ipv6State[[int]$a.InterfaceIndex]
        $have = @(if ($v6) { $v6.Addresses })
        $secondary = $owner -and $a.Status -eq 'Up' -and $a.InterfaceIndex -ne $owner.InterfaceIndex
        $missing = @($requiredAddresses | Where-Object { $_ -notin $have -and (-not $secondary -or $_ -notin $LocalIdentity.Ula) })
        $registered = [bool]($hasLocalIdentity -and $missing.Count -eq 0 -and $owners.Count -le 1)
        $previousRoutes = @(if ($prev) { $prev.routes })
        $required = @(if ($a.Status -eq 'Up' -and $instance -in @('New', 'IndexChanged', 'PendingRepair')) {
                @($previousRoutes) + @($carried) | Where-Object { $_ -and (-not $UlaToPeer.Count -or $UlaToPeer.ContainsKey([string]$_)) } | Sort-Object -Unique
            } elseif ($a.Status -eq 'Up' -and $instance -eq 'Same') {
                # A Same instance owes the peer routes it recorded. After an earlier repair withdrew
                # them while it was down, the cable can come back to it with the route left only on
                # a now-down adapter (codex review of #466 at ff71d1cb).
                @($previousRoutes) | Where-Object { $_ -and (-not $UlaToPeer.Count -or $UlaToPeer.ContainsKey([string]$_)) } | Sort-Object -Unique
            })
        $routesMissing = @($required | Where-Object { $_ -notin $upRoutes })
        $repairComplete = [bool]($registered -and $routesMissing.Count -eq 0 -and ($a.Status -eq 'Up' -or $instance -notin @('New', 'IndexChanged', 'PendingRepair')))
        [pscustomobject]@{
            Guid = $a.Guid; Mac = $a.Mac; InterfaceIndex = [int]$a.InterfaceIndex; Status = $a.Status
            Instance = $instance
            Registered = $registered
            UlaOwner = [bool]($owner -and $owner.InterfaceIndex -eq $a.InterfaceIndex)
            UlaOwnerRepair = [bool]($ownerRepair -and $ownerRepair.InterfaceIndex -eq $a.InterfaceIndex)
            Missing = $missing
            HostRoutes = @(if ($v6) { $v6.HostRoutes })
            PreviousRoutes = $previousRoutes
            RequiredRoutes = $required
            RoutesMissing = $routesMissing
            # A repair candidate is complete only when observed Up: a down adapter cannot show its
            # peer routes, so "nothing required while down" must not clear a pending recovery and
            # forget the carried routes (codex review of #466 at 8aae4aea).
            RepairComplete = $repairComplete
            # Up and owed a repair: a new, re-indexed or pending instance that is not complete, or a
            # Same instance whose recorded peer route is on no Up adapter.
            NeedsRepair = [bool]($a.Status -eq 'Up' -and (($instance -in @('New', 'IndexChanged', 'PendingRepair') -and -not $repairComplete) -or ($instance -eq 'Same' -and $routesMissing.Count -gt 0)))
        }
    }
    return [pscustomobject]@{
        Adapters = @($rows)
        Replaced = $replaced
    }
}

function Get-PcaiReregisterPlan {
    <#
    .SYNOPSIS
    Plans re-registration for Up adapters that need repair (Compare-PcaiUsb4Instance
    NeedsRepair): a new, re-indexed or pending-repair instance whose addresses or required peer
    route are missing, or a Same instance whose recorded peer route is on no Up adapter. Pure
    function.
    .DESCRIPTION
    RequiredRoutes describe repair obligations. Native registration discovers the live peer
    bindings itself across all links. Only the selected repair adapters may be changed.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)]$Comparison, [hashtable]$UlaToPeer = @{}, [string]$RegistryPath)
    $candidates = @($Comparison.Adapters | Where-Object NeedsRepair)
    if (-not $candidates.Count) { return , @() }
    # Only the owner may install peer /128s. A replacement can inherit an
    # absent adapter's route while the current owner's own ledger is clean.
    # Include that owner in discovery-driven repair, never assign a peer here.
    $owesRoutes = @($candidates | Where-Object { $_.PSObject.Properties['RoutesMissing'] -and $_.RoutesMissing.Count }).Count
    $owners = @($Comparison.Adapters | Where-Object {
            $_.Status -eq 'Up' -and (($_.PSObject.Properties['UlaOwnerRepair'] -and $_.UlaOwnerRepair) -or
                ($owesRoutes -and $_.UlaOwner))
        })
    if ($owners.Count -eq 1 -and $owners[0].Guid -notin $candidates.Guid) {
        $candidates += $owners[0]
    }
    # pcai-tb otherwise searches its own fallbacks (cwd ancestors, a user checkout); the registry
    # that was vetted here is the one it must use.
    $registryArgs = if ($RegistryPath) { @('--registry', $RegistryPath) } else { @() }
    $repairArgs = @($candidates | ForEach-Object { '--repair-adapter'; $_.Guid })
    $peers = @($candidates | ForEach-Object RequiredRoutes | ForEach-Object { $UlaToPeer[$_] } | Where-Object { $_ } | Sort-Object -Unique)
    return , @([pscustomobject]@{
            Kind = 'Register'; Guid = $candidates[0].Guid; InterfaceIndex = $candidates[0].InterfaceIndex; Peer = $null
            CarriedPeers = $peers; Missing = @($candidates | ForEach-Object Missing | Sort-Object -Unique)
            Arguments = @('register', '--apply', '--compact') + $repairArgs + $registryArgs
        })
}

function Get-PcaiVerifiedUsb4Bindings {
    <# Returns a native registration report's verified peer observations with adapter GUIDs. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)]$Report)
    if (-not $Report.PSObject.Properties['DiscoveredPeers'] -or -not $Report.PSObject.Properties['Adapters']) { return }
    foreach ($peer in @($Report.DiscoveredPeers | Where-Object { $_.VerifiedHandshake -and $_.IsKnownFleetPeer -and $_.PeerName })) {
        $interfaces = @($Report.Adapters | Where-Object { $_.InterfaceIndex -eq $peer.InterfaceIndex -and $_.AdapterGuid })
        if ($interfaces.Count -eq 1) {
            [pscustomobject]@{
                Peer = [string]$peer.PeerName
                Guid = ([string]$interfaces[0].AdapterGuid).Trim('{}')
                InterfaceIndex = [int]$peer.InterfaceIndex
            }
        }
    }
}

function Get-PcaiReregisterWithdrawalPlan {
    <# Plans cleanup after a unique live binding and route readback confirm the replacement. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)]$Before, [Parameter(Mandatory)]$After, [object[]]$Bindings = @(), [hashtable]$UlaToPeer = @{})
    $bindings = @($Bindings | Sort-Object Peer, Guid, InterfaceIndex -Unique)
    $routesOwed = @($Before.Adapters | Where-Object NeedsRepair | ForEach-Object RoutesMissing)
    foreach ($binding in $bindings) {
        if (@($bindings | Where-Object Peer -eq $binding.Peer).Count -ne 1 -or
            @($bindings | Where-Object InterfaceIndex -eq $binding.InterfaceIndex).Count -ne 1) { continue }
        $current = @($After.Adapters | Where-Object { $_.Status -eq 'Up' -and $_.Guid -eq $binding.Guid -and $_.InterfaceIndex -eq $binding.InterfaceIndex })
        if ($current.Count -ne 1 -or -not $current[0].UlaOwner) { continue }
        $restored = @($current[0].HostRoutes | Where-Object { $_ -in $routesOwed -and $UlaToPeer[$_] -eq $binding.Peer })
        foreach ($old in @($After.Adapters | Where-Object Status -ne 'Up')) {
            foreach ($route in @($old.HostRoutes | Where-Object { $_ -in $restored })) {
                [pscustomobject]@{
                    Kind = 'Withdraw'; Guid = $old.Guid; InterfaceIndex = $old.InterfaceIndex; Prefix = $route; Peer = $binding.Peer
                    BoundGuid = $binding.Guid; BoundInterfaceIndex = $binding.InterfaceIndex
                }
            }
        }
    }
}

function Get-PcaiReregisterDecision {
    <# Same gates as the route-plan apply: Apply mode, Windows, policy, elevation, trusted root and binary. Pure function. #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$RunMode,
        [Parameter(Mandatory)][bool]$Elevated,
        [Parameter(Mandatory)]$Policy,
        [Parameter(Mandatory)][bool]$RootTrusted,
        [Parameter(Mandatory)][bool]$BinaryTrusted,
        [bool]$RegistryTrusted = $true,
        [AllowEmptyCollection()][object[]]$Steps = @(),
        [bool]$IsWindowsHost = $IsWindows
    )
    $refuse = { param($r) [pscustomobject]@{ Apply = $false; Reason = $r } }
    if (-not $Steps.Count) { return (& $refuse 'No adapter instance needs re-registration') }
    if ($RunMode -ne 'Apply') { return (& $refuse 'Observe mode') }
    if (-not $IsWindowsHost) { return (& $refuse 'Re-registration apply is Windows-only') }
    if (-not $Policy.Enabled) { return (& $refuse $Policy.Reason) }
    if (-not $Elevated) { return (& $refuse 'Apply mode needs an elevated process') }
    if (-not $RootTrusted) { return (& $refuse 'Status root is not admin-owned and protected') }
    if (-not $BinaryTrusted) { return (& $refuse 'pcai-tb is not an admin-owned binary; place one at %ProgramData%\pcai-usb4\bin or set pcaiTbPath') }
    if (-not $RegistryTrusted) { return (& $refuse 'No admin-owned thunderbolt-peers.json; place one at %ProgramData%\pcai-usb4 or set registryPath') }
    return [pscustomobject]@{ Apply = $true; Reason = 'New USB4 adapter instance lacks this host''s registration' }
}

function Format-PcaiReregisterCommand {
    <# The elevated command lines an operator can review and run. Pure function. #>
    [CmdletBinding()]
    param([AllowEmptyCollection()][object[]]$Steps = @(), [string]$PcaiTb = 'pcai-tb')
    return , @(foreach ($s in $Steps) {
            if ($s.Kind -eq 'Withdraw') { "Remove-NetRoute -InterfaceIndex $($s.InterfaceIndex) -DestinationPrefix $($s.Prefix) -Confirm:`$false" }
            else { "& '$PcaiTb' $($s.Arguments -join ' ')" }
        })
}

function Write-PcaiReregisterJournal {
    <#
    .SYNOPSIS
    Appends one JSON line per step to <Root>/reregister/<sha16 of the new instance GUID>.journal.
    The name is a hash, never a date; the file lists what was withdrawn and which register
    actions reported applied, so an operator can undo them.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Root, [Parameter(Mandatory)]$Entry)
    $dir = Join-Path $Root 'reregister'
    if (-not (Test-Path -LiteralPath $dir)) { $null = New-Item -ItemType Directory -Path $dir }
    $hash = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes([string]$Entry.guid))).Substring(0, 16).ToLowerInvariant()
    $path = Join-Path $dir "$hash.journal"
    Add-Content -LiteralPath $path -Value ($Entry | ConvertTo-Json -Depth 6 -Compress)
    return $path
}

function Get-PcaiWithdrawRevalidation {
    <#
    .SYNOPSIS
    Re-reads the adapter and route a Withdraw step names, immediately before removal.
    .DESCRIPTION
    The plan observed an old, not-Up adapter by ifIndex. Hotplug can recycle that ifIndex for
    another adapter before the step runs, and SYSTEM must never delete a route there (codex
    review of #466 at 7c4fea99). Returns Skip $null and the live route row when the index still
    names the recorded interface GUID, the adapter is still not Up and the exact on-link /128
    route is on it. The destination adapter must still be Up and hold the replacement route.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)]$Step)
    $skip = { param($r) [pscustomobject]@{ Skip = $r; Route = $null } }
    try { $live = @(Get-NetAdapter -InterfaceIndex $Step.InterfaceIndex -ErrorAction Stop) } catch { return (& $skip 'AdapterAbsent') }
    if ($live.Count -ne 1) { return (& $skip 'AdapterAbsent') }
    if (([string]$live[0].InterfaceGuid).Trim('{}').ToLowerInvariant() -ne ([string]$Step.Guid).Trim('{}').ToLowerInvariant()) { return (& $skip 'AdapterChanged') }
    if ([string]$live[0].Status -eq 'Up') { return (& $skip 'AdapterUp') }
    if (-not $Step.PSObject.Properties['BoundGuid'] -or -not $Step.PSObject.Properties['BoundInterfaceIndex']) { return (& $skip 'BoundAdapterUnavailable') }
    try { $bound = @(Get-NetAdapter -InterfaceIndex $Step.BoundInterfaceIndex -ErrorAction Stop) } catch { return (& $skip 'BoundAdapterUnavailable') }
    if ($bound.Count -ne 1 -or [string]$bound[0].Status -ne 'Up' -or ([string]$bound[0].InterfaceGuid).Trim('{}') -ne $Step.BoundGuid) { return (& $skip 'BoundAdapterUnavailable') }
    # An interface-filtered Get-NetRoute reports a missing row as an error; read the table and filter.
    $prefix = ConvertTo-PcaiIpText $Step.Prefix
    $routes = @(Get-NetRoute -AddressFamily IPv6 -ErrorAction Stop | Where-Object { [string]$_.NextHop -eq '::' -and (ConvertTo-PcaiIpText ([string]$_.DestinationPrefix)) -eq $prefix })
    if (@($routes | Where-Object { [int]$_.ifIndex -eq [int]$Step.BoundInterfaceIndex }).Count -ne 1) { return (& $skip 'BoundRouteAbsent') }
    $match = @($routes | Where-Object { [int]$_.ifIndex -eq [int]$Step.InterfaceIndex })
    if ($match.Count -ne 1) { return (& $skip 'RouteAbsent') }
    return [pscustomobject]@{ Skip = $null; Route = $match[0] }
}

function Invoke-PcaiReregisterStep {
    <#
    .SYNOPSIS
    Runs the planned steps and journals each one. Returns the outcomes.
    .DESCRIPTION
    A Withdraw step removes nothing unless Get-PcaiWithdrawRevalidation confirms, at that moment,
    that the ifIndex still names the recorded adapter and holds the exact route. A skip is
    journaled with its reason. RouteAbsent is ok (the route is already gone from the old
    adapter); an adapter that vanished, changed or came back Up is reported as not ok.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Root, [Parameter(Mandatory)][string]$PcaiTb, [AllowEmptyCollection()][object[]]$Steps = @())
    $outcomes = [Collections.Generic.List[object]]::new()
    foreach ($s in $Steps) {
        $entry = [ordered]@{ schema = $script:PcaiReregisterJournalSchema; t = [DateTime]::UtcNow.ToString('o'); kind = $s.Kind; guid = $s.Guid; interfaceIndex = $s.InterfaceIndex; peer = $s.Peer }
        if ($s.Kind -eq 'Withdraw') {
            $entry.prefix = $s.Prefix
            try {
                $check = Get-PcaiWithdrawRevalidation -Step $s
                if ($check.Skip) {
                    $entry.skipped = $check.Skip
                    $entry.ok = $check.Skip -eq 'RouteAbsent'
                } else {
                    Remove-NetRoute -InterfaceIndex $s.InterfaceIndex -DestinationPrefix ([string]$check.Route.DestinationPrefix) -NextHop '::' -Confirm:$false -ErrorAction Stop
                    $entry.ok = $true
                }
            } catch { $entry.ok = $false; $entry.error = $_.Exception.Message }
        } else {
            $r = Invoke-PcaiBoundedCommand -FilePath $PcaiTb -ArgumentList $s.Arguments -TimeoutSeconds 120
            $entry.arguments = $s.Arguments; $entry.exitCode = $r.ExitCode; $entry.ok = $r.ExitCode -eq 0
            $applied = @()
            try {
                $report = $r.Stdout | ConvertFrom-Json
                $applied = @($report.Actions | Where-Object Applied | ForEach-Object { "$($_.Category) $($_.Target) if$($_.InterfaceIndex)" })
                if ($entry.ok) { $entry.boundPeers = @(Get-PcaiVerifiedUsb4Bindings -Report $report) }
            } catch { $entry.parseError = $_.Exception.Message }
            $entry.applied = $applied
            if (-not $entry.ok) { $entry.error = (($r.Stderr + ' ' + $r.Stdout).Trim() -replace '\s+', ' ') }
        }
        $null = Write-PcaiReregisterJournal -Root $Root -Entry ([pscustomobject]$entry)
        $outcomes.Add([pscustomobject]$entry)
    }
    return , $outcomes.ToArray()
}

function Update-PcaiInstanceLedger {
    <#
    .SYNOPSIS
    Returns the ledger to store: every present adapter and unresolved peer routes from absent
    adapters. A new instance is marked pendingRepair until its repair is complete, meaning it carries this
    host's addresses AND every required peer route (Compare-PcaiUsb4Instance RepairComplete). A
    run that saw it down, whose repair was refused or failed, or whose register installed the
    addresses but no peer route (codex review of #466 at 7c4fea99), must not turn it into a Same
    instance that is never planned again. While pending it keeps its own routes plus every
    carried route, so a partial restore does not discard the rest. Pure function.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)]$Comparison, [hashtable]$UlaToPeer = @{})
    $inherited = @($Comparison.Replaced | ForEach-Object { @($_.routes) } | Where-Object { $_ } | Sort-Object -Unique)
    $upRoutes = @($Comparison.Adapters | Where-Object UlaOwner | ForEach-Object HostRoutes)
    $present = @(
        foreach ($a in $Comparison.Adapters) {
            $routes = @($a.HostRoutes)
            # A down adapter's live routes are not authoritative: a repair elsewhere may have
            # withdrawn them, and its recorded routes are what it must get back on reconnect.
            if ($a.Status -ne 'Up') { $routes = @(@($a.PreviousRoutes) + @($routes) | Where-Object { $_ } | Sort-Object -Unique) }
            $pendingRepair = ($a.Instance -in @('New', 'IndexChanged', 'PendingRepair') -and -not $a.RepairComplete) -or $a.NeedsRepair
            if ($pendingRepair) { $routes = @(@($routes) + @($a.PreviousRoutes) + @($a.RequiredRoutes) + $inherited | Where-Object { $_ } | Sort-Object -Unique) }
            if ($UlaToPeer.Count) { $routes = @($routes | Where-Object { $_ -and $UlaToPeer.ContainsKey([string]$_) }) }
            [pscustomobject]@{ guid = $a.Guid; mac = $a.Mac; ifIndex = $a.InterfaceIndex; routes = @($routes); pendingRepair = [bool]$pendingRepair }
        }
    )
    $coveredRoutes = $upRoutes + @($present | Where-Object pendingRepair | ForEach-Object routes)
    return , @(
        $present
        # Windows can remove an adapter before it exposes the replacement. Keep any old peer route
        # until an Up adapter carries it or a present pending record carries its repair obligation.
        foreach ($absent in $Comparison.Replaced) {
            $routes = @($absent.routes | Where-Object { $_ -and $_ -notin $coveredRoutes -and (-not $UlaToPeer.Count -or $UlaToPeer.ContainsKey([string]$_)) })
            if ($routes.Count) {
                [pscustomobject]@{ guid = $absent.guid; mac = $absent.mac; ifIndex = $absent.ifIndex; routes = $routes; pendingRepair = $true }
            }
        }
    )
}

function Invoke-PcaiReregisterCheck {
    <#
    .SYNOPSIS
    Detects USB4 adapter instance changes and re-applies this host's registration when the
    Apply gates allow it; otherwise reports the reviewed commands.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$Root, [Parameter(Mandatory)]$Config,
        [AllowEmptyCollection()][object[]]$Adapter = @(), [string]$RunMode = 'Observe',
        [bool]$RootTrusted = $false, $Policy, [switch]$IsDryRun
    )
    $result = [ordered]@{ State = 'NotApplicable'; Findings = @(); Commands = @(); Decision = $null; Outcomes = @(); Guidance = @() }
    if (-not $IsWindows -or -not $Adapter.Count) { return [pscustomobject]$result }
    $pcaiTb = Resolve-PcaiTbPath -Configured $Config.pcaiTbPath -RunMode $RunMode
    if (-not $pcaiTb) { $result.State = 'Unavailable'; $result.Guidance = @('pcai-tb not found; re-registration check skipped'); return [pscustomobject]$result }
    # Privileged identity and Apply both require an admin-owned executable and directory.
    # Check the directory directly because an ancestor may otherwise allow users to add files.
    $privileged = $RunMode -eq 'Apply' -or (Test-PcaiElevated)
    $binaryDirectory = Split-Path -Parent $pcaiTb
    $binaryTrusted = [bool]($binaryDirectory -and (Test-PcaiAdminOwnedPath -Path $pcaiTb) -and (Test-PcaiAdminOwnedPath -Path $binaryDirectory))
    if ($privileged -and -not $binaryTrusted) {
        $result.State = 'Unavailable'
        $result.Guidance = @("pcai-tb at $pcaiTb or its directory is not admin-owned or is writable by another account. Use a protected executable and directory at %ProgramData%\pcai-usb4\bin or set pcaiTbPath")
        return [pscustomobject]$result
    }
    $registry = Resolve-PcaiRegistryPath -Configured $Config.registryPath -RunMode $RunMode
    # Apply mode never lets pcai-tb fall back to a user-writable registry.
    $registryTrusted = $RunMode -ne 'Apply' -or [bool]($registry -and (Test-PcaiAdminOwnedPath -Path $registry))
    if (-not $registryTrusted) { $registry = $null }
    $identity = Get-PcaiLocalUsb4Identity -PcaiTb $pcaiTb -RegistryPath $registry
    if (-not $identity) { $result.State = 'Unavailable'; $result.Guidance = @('pcai-tb identity failed; re-registration check skipped'); return [pscustomobject]$result }
    try {
        $ulaToPeer = Get-PcaiPeerUlaMap -PcaiTb $pcaiTb -RegistryPath $registry
    } catch {
        $result.State = 'Unavailable'
        $result.Guidance = @("USB4 peer identity unavailable. Re-registration will retry with the saved ledger. $($_.Exception.Message)")
        return [pscustomobject]$result
    }
    $ledger = Read-PcaiInstanceLedger -Root $Root
    $v6 = Get-PcaiUsb4Ipv6State -InterfaceIndex @($Adapter | ForEach-Object InterfaceIndex)
    $comparison = Compare-PcaiUsb4Instance -Ledger $ledger -Adapter $Adapter -Ipv6State $v6 -LocalIdentity $identity -UlaToPeer $ulaToPeer
    $steps = Get-PcaiReregisterPlan -Comparison $comparison -UlaToPeer $ulaToPeer -RegistryPath $registry
    $result.Findings = @($comparison.Adapters | ForEach-Object { "$($_.Guid) if$($_.InterfaceIndex) $($_.Status) instance=$($_.Instance) registered=$($_.Registered)" })
    $result.Commands = Format-PcaiReregisterCommand -Steps $steps -PcaiTb $pcaiTb
    $binaryTrusted = $RunMode -eq 'Apply' -and $binaryTrusted
    $decision = Get-PcaiReregisterDecision -RunMode $RunMode -Elevated (Test-PcaiElevated) -Policy $Policy -RootTrusted $RootTrusted -BinaryTrusted $binaryTrusted -RegistryTrusted $registryTrusted -Steps $steps
    $result.Decision = $decision.Reason
    $unregistered = @($comparison.Adapters | Where-Object { $_.Status -eq 'Up' -and -not $_.Registered })
    $result.State = if ($steps.Count) { 'NeedsReregistration' } elseif ($unregistered.Count) { 'Unregistered' } else { 'InSync' }
    if ($steps.Count -and $decision.Apply -and -not $IsDryRun) {
        $result.Outcomes = Invoke-PcaiReregisterStep -Root $Root -PcaiTb $pcaiTb -Steps $steps
        $v6 = Get-PcaiUsb4Ipv6State -InterfaceIndex @($Adapter | ForEach-Object InterfaceIndex)
        $before = $comparison
        $comparison = Compare-PcaiUsb4Instance -Ledger (Update-PcaiInstanceLedger -Comparison $before -UlaToPeer $ulaToPeer) -Adapter $Adapter -Ipv6State $v6 -LocalIdentity $identity -UlaToPeer $ulaToPeer
        $bindings = @($result.Outcomes | Where-Object { $_.ok -and $_.PSObject.Properties['boundPeers'] } | ForEach-Object boundPeers)
        $withdrawals = @(Get-PcaiReregisterWithdrawalPlan -Before $before -After $comparison -Bindings $bindings -UlaToPeer $ulaToPeer)
        if ($withdrawals.Count) { $result.Outcomes += Invoke-PcaiReregisterStep -Root $Root -PcaiTb $pcaiTb -Steps $withdrawals }
        $failed = @($result.Outcomes | Where-Object { -not $_.ok })
        # Exit 0 is not a repair: the addresses and every required peer route must be back.
        $incomplete = @($comparison.Adapters | Where-Object { $_.NeedsRepair })
        $result.State = if ($failed.Count) { 'ReregistrationFailed' } elseif ($incomplete.Count) { 'ReregistrationIncomplete' } else { 'Reregistered' }
        if ($incomplete.Count) {
            $result.Guidance = @(foreach ($a in $incomplete) {
                    "USB4 adapter if$($a.InterfaceIndex) re-registration is incomplete (missing addresses: $(@($a.Missing) -join ', '); missing peer routes: $(@($a.RoutesMissing) -join ', ')); it stays pending and is retried on the next run"
                })
        }
    } elseif ($steps.Count) {
        $result.Guidance = @("USB4 adapter instance changed and lacks this host's addresses or a carried peer route ($($decision.Reason)); review then run elevated: $($result.Commands -join '; ')")
    } elseif ($unregistered.Count) {
        $result.Guidance = @("USB4 adapter(s) $(@($unregistered | ForEach-Object { "if$($_.InterfaceIndex)" }) -join ', ') lack this host's registration and are not a recorded instance change; register manually: & '$pcaiTb' register --apply")
    }
    if (-not $IsDryRun) {
        $ledgerJson = [pscustomobject]@{ schema = $script:PcaiInstanceLedgerSchema; updatedAtUtc = [DateTime]::UtcNow.ToString('o'); instances = (Update-PcaiInstanceLedger -Comparison $comparison -UlaToPeer $ulaToPeer) } | ConvertTo-Json -Depth 5
        Write-PcaiAtomicFile -Path (Join-Path $Root 'usb4-instances.json') -Content $ledgerJson
    }
    return [pscustomobject]$result
}

function Invoke-PcaiLinkHealth {
    [CmdletBinding()]
    param(
        [string]$RunMode = 'Observe', [string]$RunTrigger = 'Manual', [string]$Root, [string]$Config,
        [string]$Plan, [int]$MinInterval = 20, [switch]$SkipBus, [switch]$Notify, [switch]$IsDryRun
    )
    if (-not $Root) { $Root = Get-PcaiLinkHealthDefaultRoot -RunMode $RunMode }
    if (-not $Config) { $Config = Join-Path $Root 'config.json' }
    $rootTrusted = $false
    $untrustedRoot = $false
    if ($RunMode -eq 'Apply' -and $IsWindows -and -not $IsDryRun) {
        # The SYSTEM task writes and runs apply scripts under this root, so it must not inherit
        # %ProgramData%'s "Users may create" right. Create it protected; never adopt a root that
        # another account created or can change, and only read a config file it cannot change.
        if (-not (Test-Path -LiteralPath $Root) -and (Test-PcaiElevated)) { New-PcaiProtectedStatusRoot -Path $Root }
        $rootTrusted = Test-PcaiAdminOwnedPath -Path $Root
        # A root hardened after the fact can still hold files planted while it let users create
        # them (last-run.txt, history.jsonl, run.lock, a link). Every existing entry must pass the
        # same check before this run reads or appends to any of them.
        if ($rootTrusted) {
            $planted = @(Get-ChildItem -LiteralPath $Root -Recurse -Force -ErrorAction SilentlyContinue | Where-Object { -not (Test-PcaiAdminOwnedPath -Path $_.FullName) })
            if ($planted) {
                Write-Output "LINK-HEALTH status root $Root holds entries that are not admin-owned and protected: $(@($planted | Select-Object -First 5 | ForEach-Object Name) -join ', ')"
                $rootTrusted = $false
            }
        }
        if ((Test-Path -LiteralPath $Config) -and -not ($rootTrusted -and (Test-PcaiAdminOwnedPath -Path $Config))) { $Config = $null }
        # An elevated process writing run.lock, status.json or a review script into a directory
        # another account can change could be redirected through a link that account planted, so
        # it reports to the console only and writes nothing there (the dry-run path).
        if (-not $rootTrusted -and (Test-PcaiElevated)) {
            Write-Output "LINK-HEALTH status root $Root is not admin-owned and protected; this elevated run writes nothing there and applies nothing"
            $IsDryRun = $true
            $untrustedRoot = $true
        }
    }
    $cfg = Read-PcaiLinkHealthConfig -Path $Config -Root $Root
    if ($Plan) { $cfg.planPath = $Plan }
    $hostName = Get-PcaiHostName
    $lock = $null
    $debounceGuidance = $null
    try {
        if (-not $IsDryRun) {
            $null = New-Item -ItemType Directory -Force -Path $Root
            $lock = Enter-PcaiRunLock -Root $Root
            if (-not $lock) { Write-Output "LINK-HEALTH $hostName skipped: another run holds $Root/run.lock"; return $null }
            $lastRunPath = Join-Path $Root 'last-run.txt'
            if ($RunTrigger -ne 'Manual' -and $MinInterval -gt 0 -and (Test-Path -LiteralPath $lastRunPath)) {
                $last = [DateTimeOffset]::MinValue
                $now = [DateTimeOffset]::UtcNow
                $value = [IO.File]::ReadAllText($lastRunPath)
                $valid = [DateTimeOffset]::TryParse($value, [Globalization.CultureInfo]::InvariantCulture,
                    [Globalization.DateTimeStyles]::AssumeUniversal, [ref]$last)
                if (-not $valid -or $last -gt $now) {
                    $debounceGuidance = 'Ignored an invalid or future watcher timestamp in last-run.txt.'
                } else {
                    $wait = $MinInterval - ($now - $last).TotalSeconds
                    if ($wait -gt 0) {
                        # Hold the lock during trailing-edge debounce so a quick reconnect is still checked.
                        Start-Sleep -Milliseconds ([int][math]::Ceiling($wait * 1000))
                    }
                }
            }
            Write-PcaiAtomicFile -Path $lastRunPath -Content ([DateTime]::UtcNow.ToString('o'))
        }
        $policy = Get-PcaiAutoApplyPolicy
        # Apply mode only ever executes the plan the admin-owned policy names. A -PlanPath or
        # config override is ignored here, so an elevated run cannot be pointed at a user file.
        if ($RunMode -eq 'Apply' -and $policy.Enabled) { $cfg.planPath = $policy.PlanPath }
        $planObj = $null; $planError = $null
        try { $planObj = Read-PcaiRoutePlan -Path $cfg.planPath } catch { $planError = $_.Exception.Message }
        $adapters = Get-PcaiUsb4Adapter
        $routes = Get-PcaiIpv4HostRoute -InterfaceIndex @($adapters | ForEach-Object InterfaceIndex)
        $comparison = Compare-PcaiLinkPlan -Plan $planObj -HostName $hostName -Adapter $adapters -Route $routes
        if ($comparison.State -eq 'NoPlan' -and @($adapters | Where-Object Status -eq 'Up').Count) { $comparison.State = 'Healthy' }
        $reach = Test-PcaiPeerReachability -Target (Get-PcaiReachabilityTarget -Plan $planObj -HostName $hostName) -Adapter $adapters -TcpPort ([int]$cfg.tcpProbePort)
        $services = Get-PcaiUsb4Service
        $decisions = Get-PcaiServiceRecoveryPlan -Service $services -AllowList @($cfg.restartAllowList)
        $recovery = if ($IsDryRun) { @() } else { Invoke-PcaiServiceRecovery -Decision $decisions }
        $planId = if ($planObj) { Get-PcaiRoutePlanId -Plan $planObj } else { $null }
        $guidance = [Collections.Generic.List[string]]::new()
        if ($debounceGuidance) { $guidance.Add($debounceGuidance) }
        # Own registration on a replaced adapter instance; never fails the rest of the check.
        try {
            $rereg = Invoke-PcaiReregisterCheck -Root $Root -Config $cfg -Adapter $adapters -RunMode $RunMode -RootTrusted $rootTrusted -Policy $policy -IsDryRun:$IsDryRun
        } catch {
            $rereg = [pscustomobject]@{ State = 'Error'; Findings = @(); Commands = @(); Decision = $null; Outcomes = @(); Guidance = @("Re-registration check failed: $($_.Exception.Message)") }
        }
        foreach ($g in @($rereg.Guidance)) { $guidance.Add($g) }
        if ($planError) { $guidance.Add("Plan unreadable: $planError") }
        $planWindow = Get-PcaiRoutePlanWindow -Plan $planObj
        if ($planWindow.State -notin @('Fresh', 'Missing')) {
            $guidance.Add("$($planWindow.Reason). Regenerate from fresh observations before applying. $($cfg.regenerateHint)")
        }

        $auto = [ordered]@{ Enabled = $policy.Enabled; Reason = $policy.Reason; Applied = $false; Outcome = $null }
        $decision = Get-PcaiAutoApplyDecision -RunMode $RunMode -Elevated (Test-PcaiElevated) -Policy $policy -Comparison $comparison -PlanWindow $planWindow
        if ($decision.Apply -and -not $rootTrusted) { $decision = [pscustomobject]@{ Apply = $false; Reason = "Status root $Root is not admin-owned and protected; not applying" } }
        if ($decision.Apply -and ($cfg.planPath -ne $policy.PlanPath -or -not (Test-PcaiAdminOwnedPath -Path $cfg.planPath))) {
            $decision = [pscustomobject]@{ Apply = $false; Reason = "Plan $($cfg.planPath) is not the admin-owned plan the policy names; not applying" }
        }
        $auto.Decision = $decision.Reason
        if ($comparison.State -eq 'Drift' -and $comparison.PlanHost -and $planId -and $planWindow.State -eq 'Fresh') {
            $body = New-PcaiHostApplyScript -PlanHost $comparison.PlanHost -PlanId $planId -Source $cfg.planPath `
                -EvaluatedAtUtc $planWindow.EvaluatedAtUtc -ExpiresAtUtc $planWindow.ExpiresAtUtc
            if ($decision.Apply -and -not $IsDryRun) {
                $applyDir = Join-Path $Root 'apply'
                if (-not (Test-Path -LiteralPath $applyDir)) { $null = New-Item -ItemType Directory -Path $applyDir }
                if (-not (Test-PcaiAdminOwnedPath -Path $applyDir)) { throw "Apply directory $applyDir is not admin-owned and protected; review and remove it" }
                $applyFile = Join-Path $applyDir ("{0}-{1}.ps1" -f $planId, [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ'))
                Write-PcaiAtomicFile -Path $applyFile -Content $body
                $pwsh = (Get-Process -Id $PID).Path
                $r = Invoke-PcaiBoundedCommand -FilePath $pwsh -ArgumentList @('-NoLogo', '-NoProfile', '-NonInteractive', '-File', $applyFile) -TimeoutSeconds 120
                Set-Content -LiteralPath "$applyFile.log" -Value ("exit=$($r.ExitCode)`n$($r.Stdout)`n$($r.Stderr)")
                $auto.Applied = $r.ExitCode -eq 0
                $auto.Outcome = if ($r.ExitCode -eq 0) { 'applied' } else { "failed exit $($r.ExitCode); see $applyFile.log" }
                $adapters = Get-PcaiUsb4Adapter
                $routes = Get-PcaiIpv4HostRoute -InterfaceIndex @($adapters | ForEach-Object InterfaceIndex)
                $comparison = Compare-PcaiLinkPlan -Plan $planObj -HostName $hostName -Adapter $adapters -Route $routes
                $reach = Test-PcaiPeerReachability -Target (Get-PcaiReachabilityTarget -Plan $planObj -HostName $hostName) -Adapter $adapters -TcpPort ([int]$cfg.tcpProbePort)
            } elseif (-not $IsDryRun) {
                $review = Join-Path $Root "pending-apply-$planId.ps1"
                Write-PcaiAtomicFile -Path $review -Content $body
                $guidance.Add("Guards match; review then run elevated: pwsh -NoProfile -File `"$review`"")
            } else {
                $guidance.Add('Guards match; a run without -DryRun writes the elevated apply script for review')
            }
        } elseif ($comparison.State -eq 'NeedsRegeneration') {
            $guidance.Add("Planned state this plan does not own is gone, and the plan has no line to restore it; not applying. $($cfg.regenerateHint)")
        } elseif ($comparison.State -eq 'InstanceChanged') {
            $guidance.Add("Adapter replaced or moved; not applying. $($cfg.regenerateHint)")
        } elseif ($comparison.State -eq 'LinkDown') {
            $guidance.Add('A planned USB4 link is down: check the cable and the peer; nothing to apply')
        }
        # Writing nothing must not look like a healthy run: the task's result and the printed summary
        # carry a warning even when the link itself is fine.
        if ($untrustedRoot) { $guidance.Add("Status root $Root is not admin-owned and protected; rerun Install-PcaiLinkHealthTrigger.ps1 -System or remove it, then rerun") }

        $status = [ordered]@{
            schema       = $script:PcaiLinkHealthSchema
            host         = $hostName
            evaluatedAtUtc = [DateTime]::UtcNow.ToString('o')
            trigger      = $RunTrigger
            mode         = $RunMode
            dryRun       = [bool]$IsDryRun
            # True when an elevated Apply run rejected its status root and wrote nothing; the exit code
            # stays nonzero then even under -ExitZeroOnWarning (Get-PcaiLinkHealthExitCode).
            untrustedRoot = [bool]$untrustedRoot
            state        = $comparison.State
            # A plan expires minutes after it is made (300 s cap), so an Expired window alone must not
            # warn on an InSync link: expiry only blocks a new apply script and auto-apply
            # (docs/usb4/link-health.md). Every other state, and a Future window, still warns.
            severity     = if ($rereg.State -in @('NeedsReregistration', 'ReregistrationFailed', 'ReregistrationIncomplete', 'Error') -or $planError -or $untrustedRoot -or ($planWindow.State -notin @('Fresh', 'Missing') -and -not ($planWindow.State -eq 'Expired' -and $comparison.State -eq 'InSync')) -or ($auto.Outcome -and -not $auto.Applied)) { 'warn' } else { Get-PcaiLinkHealthSeverity -State $comparison.State -Reachability $reach }
            adapters     = $adapters
            plan         = [ordered]@{
                path = $cfg.planPath; planId = $planId
                expiresAtUtc = if ($planObj -and $planObj.PSObject.Properties['expires_at_utc']) { $planObj.expires_at_utc } else { $null }
                validity = if ($planError) { 'Malformed' } else { $planWindow.State }
            }
            comparison   = [ordered]@{ GuardsMatch = $comparison.GuardsMatch; Findings = $comparison.Findings }
            reachability = $reach
            services     = $decisions
            recovery     = $recovery
            observer     = Get-PcaiObserverReceipt
            autoApply    = $auto
            reregistration = $rereg
            guidance     = $guidance.ToArray()
        }
        $status.fingerprint = Get-PcaiLinkHealthFingerprint -Status ([pscustomobject]$status)
        $summary = Format-PcaiLinkHealthSummary -Status ([pscustomobject]$status)
        $status.summary = $summary
        $status.bus = 'not posted'
        if (-not $IsDryRun) {
            $fpPath = Join-Path $Root 'last-fingerprint.txt'
            $previous = if (Test-Path -LiteralPath $fpPath) { (Get-Content -LiteralPath $fpPath -Raw).Trim() } else { '' }
            $changed = $previous -ne $status.fingerprint
            if (($changed -or $Notify) -and -not $SkipBus -and $cfg.busEnabled) {
                $status.bus = Send-PcaiBusStatus -Body $summary -HostName $hostName -Thread $cfg.busThread
            } elseif (-not $changed) { $status.bus = 'unchanged' }
            $json = [pscustomobject]$status | ConvertTo-Json -Depth 8
            Write-PcaiAtomicFile -Path (Join-Path $Root 'status.json') -Content $json
            if ($status.bus -eq 'posted' -or $status.bus -eq 'unchanged' -or $SkipBus -or -not $cfg.busEnabled) {
                Set-Content -LiteralPath $fpPath -Value $status.fingerprint -NoNewline
            }
            $history = Join-Path $Root 'history.jsonl'
            Add-Content -LiteralPath $history -Value ([pscustomobject]@{ t = $status.evaluatedAtUtc; trigger = $RunTrigger; state = $status.state; severity = $status.severity; fp = $status.fingerprint; bus = $status.bus } | ConvertTo-Json -Compress)
            $lines = @(Get-Content -LiteralPath $history)
            if ($lines.Count -gt 1000) { Set-Content -LiteralPath $history -Value $lines[-500..-1] }
        }
        Write-Output $summary
        return [pscustomobject]$status
    } finally {
        if ($lock) { $lock.Dispose() }
    }
}

if ($MyInvocation.InvocationName -ne '.') {
    $unknown = @($RemainingArguments | Where-Object { $_ -ne '--help' })
    if ($unknown) { throw "Unknown arguments: $($unknown -join ' '). Use -h or --help." }
    if ($Help -or $RemainingArguments -contains '--help') { Get-Help $PSCommandPath -Detailed; return }
    $result = Invoke-PcaiLinkHealth -RunMode $Mode -RunTrigger $Trigger -Root $StatusRoot -Config $ConfigPath -Plan $PlanPath `
        -MinInterval $MinIntervalSeconds -SkipBus:$NoBus -Notify:$ForceNotify -IsDryRun:$DryRun
    $statusObject = @($result | Where-Object { $_ -isnot [string] }) | Select-Object -Last 1
    @($result | Where-Object { $_ -is [string] }) | ForEach-Object { Write-Host $_ }
    if ($PassThru -and $statusObject) { $statusObject }
    if (-not $statusObject) { exit 0 }
    exit (Get-PcaiLinkHealthExitCode -Severity $statusObject.severity -ExitZeroOnWarning:$ExitZeroOnWarning -UntrustedRoot:([bool]$statusObject.untrustedRoot))
}
