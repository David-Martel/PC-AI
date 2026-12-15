#Requires -Version 7.0
function Test-PcaiIpPrefixContained {
    <#
    .SYNOPSIS
        True when a route prefix lies entirely inside the registry's pairwise IPv4 pool.
    .DESCRIPTION
        Route ownership for withdrawal: a route is PC-AI's only when the pool contains it, so a pool configured in the
        registry owns its own range and the built-in pool is not owned under another pool. A route wider than the pool
        (a /8 around it) or a default route is never contained. Mirrors pcai-tb lifecycle.rs
        is_protected_default_or_non_owned_route_in_pool.
    .PARAMETER Pool
        The pool object from Get-PcaiPairwiseIPv4Pool.
    .PARAMETER Prefix
        Route prefix text such as 198.51.100.4/30.
    .EXAMPLE
        $pool = Get-PcaiPairwiseIPv4Pool -Registry ([pscustomobject]@{ pairwiseIpv4Pool = '198.51.100.0/24' })
        Test-PcaiIpPrefixContained -Pool $pool -Prefix '198.51.100.4/30'   # True
    #>
    [CmdletBinding()]
    [OutputType([bool])]
    param(
        [Parameter(Mandatory)][pscustomobject]$Pool,
        [Parameter(Mandatory)][string]$Prefix
    )
    try { $route = ConvertTo-PcaiIpPrefix -Text $Prefix } catch { return $false }
    $poolPrefix = ConvertTo-PcaiIpPrefix -Text $Pool.Cidr
    return ($route.Length -ge $poolPrefix.Length) -and (Test-PcaiIpPrefixOverlap -A $poolPrefix -B $route)
}
