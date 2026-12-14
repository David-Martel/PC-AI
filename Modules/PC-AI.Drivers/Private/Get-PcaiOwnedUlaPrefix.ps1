#Requires -Version 7.0
function Get-PcaiOwnedUlaPrefix {
    <#
    .SYNOPSIS
        Resolve the ULA prefix shared by peer identity and route withdrawal.
    .DESCRIPTION
        The prefix decides which /128 routes Invoke-ThunderboltPeerLifecycle may withdraw, so it is validated the same
        way as pcai-tb does (identity.rs, validate_ula_prefix): exactly three hextets of one to four hex digits inside
        fd00::/8. A short, long or non-ULA value throws instead of widening the set of routes treated as PC-AI's own.
        The top-level ulaPrefix takes precedence over the legacy ipam.ulaPrefix. A registry without either gets
        the built-in default.
    .PARAMETER Registry
        The parsed peer registry, or $null.
    .EXAMPLE
        Get-PcaiOwnedUlaPrefix -Registry ([pscustomobject]@{ ulaPrefix = 'fd00:db8:1' })   # fd00:db8:1
    #>
    [CmdletBinding()]
    [OutputType([string])]
    param([AllowNull()][object]$Registry)

    $prefix = if ($Registry -and $Registry.PSObject.Properties['ulaPrefix'] -and
        -not [string]::IsNullOrWhiteSpace([string]$Registry.ulaPrefix)) {
        [string]$Registry.ulaPrefix
    } elseif ($Registry -and $Registry.PSObject.Properties['ipam'] -and $Registry.ipam -and
        $Registry.ipam.PSObject.Properties['ulaPrefix'] -and
        -not [string]::IsNullOrWhiteSpace([string]$Registry.ipam.ulaPrefix)) {
        [string]$Registry.ipam.ulaPrefix
    } else {
        'fd00:7462:7032'
    }
    if ($prefix -notmatch '^fd[0-9a-f]{2}:[0-9a-f]{1,4}:[0-9a-f]{1,4}$') {
        throw "Registry ulaPrefix '$prefix' must be exactly three hextets inside fd00::/8, for example fd00:1234:5678."
    }
    return $prefix.ToLowerInvariant()
}
