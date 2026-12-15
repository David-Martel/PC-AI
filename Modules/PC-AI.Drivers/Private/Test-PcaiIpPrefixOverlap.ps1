#Requires -Version 7.0
function Test-PcaiIpPrefixOverlap {
    <#
    .SYNOPSIS
        True when two prefixes (see ConvertTo-PcaiIpPrefix) share at least one address.
    .DESCRIPTION
        Mirrors pcai-tb IpPrefix::overlaps. Two prefixes overlap when the shorter one contains the longer one's
        network. Prefixes of different families never overlap.
    .PARAMETER A
        First prefix object.
    .PARAMETER B
        Second prefix object.
    .EXAMPLE
        Test-PcaiIpPrefixOverlap -A (ConvertTo-PcaiIpPrefix '100.64.0.0/10') -B (ConvertTo-PcaiIpPrefix '100.127.254.5/32')   # True
    #>
    [CmdletBinding()]
    [OutputType([bool])]
    param(
        [Parameter(Mandatory)][pscustomobject]$A,
        [Parameter(Mandatory)][pscustomobject]$B
    )
    if ($A.Family -ne $B.Family) { return $false }
    $common = [math]::Min($A.Length, $B.Length)
    for ($i = 0; $i -lt $A.Bytes.Length; $i++) {
        $bits = [math]::Max(0, [math]::Min(8, $common - 8 * $i))
        if ($bits -eq 0) { break }
        $mask = (0xFF -shl (8 - $bits)) -band 0xFF
        if (($A.Bytes[$i] -band $mask) -ne ($B.Bytes[$i] -band $mask)) { return $false }
    }
    return $true
}
