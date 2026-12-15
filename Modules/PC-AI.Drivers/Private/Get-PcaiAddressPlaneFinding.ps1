#Requires -Version 7.0
function Get-PcaiAddressPlaneFinding {
    <#
    .SYNOPSIS
        Check the configured USB4 address planes against Tailscale, Docker and the live routing table.
    .DESCRIPTION
        Mirrors pcai-tb address_plane.rs evaluate. The live table is injected (-LiveRoute, -LiveInterface), so the
        check is a pure function and the caller decides how to read the host. Findings:
          tailscale-ula-overlap, tailscale-cgnat-overlap  Refuse: the ULA /48 or the pool overlaps Tailscale's ranges
          docker-default-pool                              Warning: the pool is inside 172.17 to 172.31 or the 192.168 /16
          label-prefix-on-live-adapter                     Refuse: the ULA prefix is in the scrub-label space fd00:db8::/32
                                                           (tests and examples only) unless -AllowLabelPrefix or
                                                           PCAI_TB_ALLOW_LABEL_PREFIX=1
          docker-network-overlap, router-prefix-overlap,
          live-route-overlap                               Refuse: a live route outside the fabric's own interfaces
                                                           overlaps the fabric's /64 ULA plane (<prefix>:d700::/64) or the pool
          metric-not-below-tailscale                       Warning: the planned metric is not strictly lower than the
                                                           Tailscale interface's (a live Tailscale interface is
                                                           authoritative; the default metric 5 stands in when none is seen)
          live-table-unavailable                           Warning: -LiveTableUnavailable names why overlaps are unchecked
        Default routes, split-default halves (/0 and /1) and routes on -OwnedInterfaceIndex or -OwnedInterfaceAlias interfaces are the fabric's own and are
        never overlap findings. The result has Refused = $true when any finding is a Refuse; callers must not apply then.
    .PARAMETER UlaPrefix
        Three-hextet ULA prefix, for example fd00:db8:1 (see Get-PcaiOwnedUlaPrefix).
    .PARAMETER Pool
        The pool object from Get-PcaiPairwiseIPv4Pool.
    .PARAMETER InterfaceMetric
        The metric the plan would set on the USB4 interfaces.
    .PARAMETER LiveRoute
        Objects with DestinationPrefix, InterfaceIndex, InterfaceAlias, Protocol (Get-NetRoute shape).
    .PARAMETER LiveInterface
        Objects with InterfaceAlias, InterfaceIndex, InterfaceMetric (Get-NetIPInterface shape).
    .PARAMETER OwnedInterfaceIndex
        Interface indexes of the fabric's own USB4 adapters.
    .PARAMETER OwnedInterfaceAlias
        Aliases of the fabric's own USB4 adapters.
    .PARAMETER LiveTableUnavailable
        Why the live table could not be read; adds a warning instead of passing silently.
    .PARAMETER AllowLabelPrefix
        Accept a ULA prefix in the scrub-label space fd00:db8::/32 (tests and examples). Also set by the
        environment variable PCAI_TB_ALLOW_LABEL_PREFIX=1, as in pcai-tb.
    .EXAMPLE
        $pool = Get-PcaiPairwiseIPv4Pool -Registry $null
        # A random prefix and a metric below Tailscale's: nothing to report.
        (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd3c:9a1e:77b4' -Pool $pool -InterfaceMetric 4).Refused   # False
        # The label prefix is refused on a live adapter unless -AllowLabelPrefix is given.
        (Get-PcaiAddressPlaneFinding -UlaPrefix 'fd00:db8:1' -Pool $pool -InterfaceMetric 4).Refused   # True
    #>
    [CmdletBinding()]
    [OutputType([pscustomobject])]
    param(
        [Parameter(Mandatory)][string]$UlaPrefix,
        [Parameter(Mandatory)][pscustomobject]$Pool,
        [Parameter(Mandatory)][int]$InterfaceMetric,
        [object[]]$LiveRoute = @(),
        [object[]]$LiveInterface = @(),
        [int[]]$OwnedInterfaceIndex = @(),
        [string[]]$OwnedInterfaceAlias = @(),
        [string]$LiveTableUnavailable,
        [switch]$AllowLabelPrefix
    )

    $tailscaleMetric = 5
    $findings = [System.Collections.Generic.List[pscustomobject]]::new()
    $new = {
        param($Kind, $Severity, $Fabric, $Other, $Source, $Message)
        [pscustomobject]@{ Kind = $Kind; Severity = $Severity; Fabric = $Fabric; Other = $Other; Source = $Source; Message = $Message }
    }
    $isTailscale = { param($alias) ([string]$alias).ToLowerInvariant() -match 'tailscale' -or ([string]$alias).ToLowerInvariant() -eq 'ts0' }
    $isDocker = {
        param($alias)
        $a = ([string]$alias).ToLowerInvariant()
        $a -match 'docker' -or $a.StartsWith('br-') -or ($a.StartsWith('veth') -and -not $a.StartsWith('vethernet')) -or
            ($a.StartsWith('vethernet') -and $a -match 'nat|wsl|default switch')
    }

    # Fail closed: a prefix that is not three hextets inside fd00::/8 would otherwise skip every ULA check (or throw
    # from the parser). Mirrors identity.rs validate_ula_prefix.
    if ($UlaPrefix -notmatch '^fd[0-9a-f]{2}:[0-9a-f]{1,4}:[0-9a-f]{1,4}$') {
        $bad = & $new 'invalid-ula-prefix' 'refuse' $UlaPrefix $null $null "the ULA prefix '$UlaPrefix' is not three hextets inside fd00::/8, so no ULA check could run; set a valid ulaPrefix in the registry"
        return [pscustomobject]@{ Findings = @($bad); Refused = $true }
    }
    $ulaSite = ConvertTo-PcaiIpPrefix -Text "${UlaPrefix}::/48"
    $ulaPlane = ConvertTo-PcaiIpPrefix -Text "${UlaPrefix}:d700::/64"
    $labelSpace = ConvertTo-PcaiIpPrefix -Text 'fd00:db8::/32'
    $poolPrefix = ConvertTo-PcaiIpPrefix -Text $Pool.Cidr
    $tsUla = ConvertTo-PcaiIpPrefix -Text 'fd7a:115c:a1e0::/48'
    $tsCgnat = ConvertTo-PcaiIpPrefix -Text '100.64.0.0/10'

    # An explicit -AllowLabelPrefix (true or false) wins; the environment variable only stands in when it is not given.
    $labelAllowed = if ($PSBoundParameters.ContainsKey('AllowLabelPrefix')) { [bool]$AllowLabelPrefix } else { $env:PCAI_TB_ALLOW_LABEL_PREFIX -eq '1' }
    if (-not $labelAllowed -and (Test-PcaiIpPrefixOverlap -A $ulaSite -B $labelSpace)) {
        $findings.Add((& $new 'label-prefix-on-live-adapter' 'refuse' $ulaSite.Text $labelSpace.Text $null "ULA prefix $($ulaSite.Text) is inside $($labelSpace.Text), the label space for tests and examples; set a random fd00::/8 prefix of your own in the registry (ulaPrefix) before applying to a live adapter"))
    }
    if (Test-PcaiIpPrefixOverlap -A $ulaSite -B $tsUla) {
        $findings.Add((& $new 'tailscale-ula-overlap' 'refuse' $ulaSite.Text $tsUla.Text 'tailscale' "ULA prefix $($ulaSite.Text) overlaps $($tsUla.Text), which Tailscale owns; choose another range or the fabric would capture tailnet traffic"))
    }
    if (Test-PcaiIpPrefixOverlap -A $poolPrefix -B $tsCgnat) {
        $findings.Add((& $new 'tailscale-cgnat-overlap' 'refuse' $poolPrefix.Text $tsCgnat.Text 'tailscale' "pairwise IPv4 pool $($poolPrefix.Text) overlaps $($tsCgnat.Text), which Tailscale owns; choose another range or the fabric would capture tailnet traffic"))
    }
    $baseOctets = $poolPrefix.Bytes
    $inDocker172 = $baseOctets[0] -eq 172 -and $baseOctets[1] -ge 17 -and $baseOctets[1] -le 31
    $inDocker192 = $baseOctets[0] -eq 192 -and $baseOctets[1] -eq 168
    if (($inDocker172 -or $inDocker192) -and $Pool.PrefixLength -ge 16) {
        $findings.Add((& $new 'docker-default-pool' 'warning' $poolPrefix.Text 'Docker default address pools (a /16 for each of 172.17 to 172.31, and the 192.168 /16)' 'docker' "pairwise IPv4 pool $($poolPrefix.Text) sits inside Docker's default address range; a Docker network created later can collide with it. Set pairwiseIpv4Pool in the registry to move it (an owner-scheduled cutover: it renumbers live links)"))
    }

    # Metric: the fabric must be strictly lower (preferred) than Tailscale. A Tailscale interface seen live is authoritative; the default only stands in when none was seen.
    # Optional properties are read through PSObject.Properties so a strict-mode caller and a sparse row both work.
    $prop = { param($obj, $name) $p = $obj.PSObject.Properties[$name]; if ($null -ne $p) { $p.Value } else { $null } }
    $sawTailscale = $false
    $metricWarned = [System.Collections.Generic.HashSet[string]]::new()
    foreach ($iface in $LiveInterface) {
        $ifaceAlias = [string](& $prop $iface 'InterfaceAlias')
        if (-not (& $isTailscale $ifaceAlias)) { continue }
        $ifaceMetric = & $prop $iface 'InterfaceMetric'
        # An interface seen without a metric tells nothing: the default must still stand in for it.
        if ($null -eq $ifaceMetric) { continue }
        $sawTailscale = $true
        # Get-NetIPInterface returns one row per address family, so the same interface can arrive twice: warn once.
        if ($InterfaceMetric -ge [int]$ifaceMetric -and $metricWarned.Add("$ifaceAlias|$([int]$ifaceMetric)")) {
            $findings.Add((& $new 'metric-not-below-tailscale' 'warning' "metric $InterfaceMetric" $null "live interface '$ifaceAlias'" "planned USB4 metric $InterfaceMetric is not lower than live interface '$ifaceAlias' (metric $([int]$ifaceMetric)); the fabric must be preferred over it. Pass -InterfaceMetric to choose deliberately, or schedule the change with the owner"))
        }
    }
    if (-not $sawTailscale -and $InterfaceMetric -ge $tailscaleMetric) {
        $findings.Add((& $new 'metric-not-below-tailscale' 'warning' "metric $InterfaceMetric" $null 'the default Tailscale interface metric 5' "planned USB4 metric $InterfaceMetric is not lower than the default Tailscale interface metric 5; the fabric must be preferred over it. Pass -InterfaceMetric to choose deliberately, or schedule the change with the owner"))
    }

    foreach ($route in $LiveRoute) {
        $indexValue = & $prop $route 'InterfaceIndex'
        $index = if ($null -ne $indexValue) { [int]$indexValue } else { -1 }
        $alias = [string](& $prop $route 'InterfaceAlias')
        if ($index -in $OwnedInterfaceIndex -or ($alias -and $alias -in $OwnedInterfaceAlias)) { continue }
        # A row whose destination cannot be read must not abort the whole check: it is skipped, as Rust skips it.
        try { $routePrefix = ConvertTo-PcaiIpPrefix -Text ([string](& $prop $route 'DestinationPrefix')) } catch { continue }
        # A default route and the two halves of a split default cover every prefix and say nothing about ownership.
        if ($routePrefix.Length -le 1) { continue }
        # Windows reports a router-learned route as protocol Icmp (NetRoute.Protocol never says RouterAdvertisement).
        $protocol = ([string](& $prop $route 'Protocol')).ToLowerInvariant()
        $advertised = $protocol -in @('ra', 'dhcp', 'icmp', 'routerdiscovery') -or $protocol -like '*routeradvertisement*'
        foreach ($pair in @(@('pairwise IPv4 pool', $poolPrefix), @('fabric ULA plane', $ulaPlane))) {
            $label, $fabric = $pair
            if (-not (Test-PcaiIpPrefixOverlap -A $fabric -B $routePrefix)) { continue }
            $kind, $what = if (& $isDocker $alias) { 'docker-network-overlap', 'a live Docker network' }
                           elseif ($advertised) { 'router-prefix-overlap', 'a router-assigned prefix' }
                           else { 'live-route-overlap', 'a live route' }
            $findings.Add((& $new $kind 'refuse' $fabric.Text $routePrefix.Text $alias "$label $($fabric.Text) overlaps $what $($routePrefix.Text) on '$alias'; applying would shadow or be shadowed by it. Choose another range for the fabric"))
        }
    }
    if ($LiveTableUnavailable) {
        $findings.Add((& $new 'live-table-unavailable' 'warning' 'live routing table' $null $null "the live routing table could not be read ($LiveTableUnavailable); live overlaps are unchecked"))
    }

    $ordered = @($findings | Sort-Object -Property @{ Expression = { $_.Severity -eq 'warning' } }, Kind, Fabric, Other)
    [pscustomobject]@{
        Findings = $ordered
        Refused  = [bool]($ordered | Where-Object { $_.Severity -eq 'refuse' })
    }
}
