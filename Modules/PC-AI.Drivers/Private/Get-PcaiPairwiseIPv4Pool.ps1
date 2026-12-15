#Requires -Version 7.0
function Get-PcaiPairwiseIPv4Pool {
    <#
    .SYNOPSIS
        Resolve the IPv4 pool the pairwise /30 USB4 link subnets are carved from.
    .DESCRIPTION
        Mirrors pcai-tb (address_plane.rs PairwisePool::parse, identity.rs registry_pairwise_pool). The registry key is
        pairwiseIpv4Pool. A registry without it gets the built-in pool, so live addressing is unchanged until an owner
        schedules a cutover. A configured pool must be IPv4 CIDR text with a prefix length from 16 to 28, no host bits
        set, and a unicast network (not unspecified, loopback, link-local or multicast); anything else throws instead of
        falling back, because a silent fallback would renumber a link on one host and not on its peer.
        SlotModulus is every /30 of the pool except the first and the last, the divisor of the pair hash.
    .PARAMETER Registry
        The parsed peer registry, or $null.
    .EXAMPLE
        (Get-PcaiPairwiseIPv4Pool -Registry ([pscustomobject]@{ pairwiseIpv4Pool = '198.51.100.0/24' })).Cidr   # 198.51.100.0/24
    #>
    [CmdletBinding()]
    [OutputType([pscustomobject])]
    param([AllowNull()][object]$Registry)

    $builtin = '172.31.240.0/20'
    $text = if ($Registry -and $Registry.PSObject.Properties['pairwiseIpv4Pool'] -and
        -not [string]::IsNullOrWhiteSpace([string]$Registry.pairwiseIpv4Pool)) {
        ([string]$Registry.pairwiseIpv4Pool).Trim()
    } else {
        $builtin
    }
    $m = [regex]::Match($text, '^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})/(\d{1,2})$')
    if (-not $m.Success) {
        throw "Registry pairwiseIpv4Pool '$text' must be an IPv4 prefix such as a.b.c.d/20."
    }
    $octets = 1..4 | ForEach-Object { [int]$m.Groups[$_].Value }
    if ($octets | Where-Object { $_ -gt 255 }) {
        throw "Registry pairwiseIpv4Pool '$text' has an octet above 255."
    }
    $len = [int]$m.Groups[5].Value
    if ($len -lt 16 -or $len -gt 28) {
        throw "Registry pairwiseIpv4Pool '$text' must have a prefix length from 16 to 28."
    }
    [long]$base = ([long]$octets[0] -shl 24) -bor ([long]$octets[1] -shl 16) -bor ([long]$octets[2] -shl 8) -bor [long]$octets[3]
    [long]$mask = (0xFFFFFFFFL -shl (32 - $len)) -band 0xFFFFFFFFL
    if (($base -band (-bnot $mask) -band 0xFFFFFFFFL) -ne 0) {
        throw "Registry pairwiseIpv4Pool '$text' has host bits set."
    }
    if ($octets[0] -eq 0 -or $octets[0] -eq 127 -or $octets[0] -ge 224 -or ($octets[0] -eq 169 -and $octets[1] -eq 254)) {
        throw "Registry pairwiseIpv4Pool '$text' must be a unicast range, not loopback, link-local or multicast."
    }
    [pscustomobject]@{
        Cidr          = "$($octets -join '.')/$len"
        Base          = $base
        PrefixLength  = $len
        SlotModulus   = [long]([math]::Pow(2, 30 - $len) - 2)
        IsBuiltin     = ($text -eq $builtin)
    }
}
