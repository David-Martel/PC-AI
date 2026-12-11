#Requires -Version 7.0
function Get-PcaiOwnedUlaPrefix {
    <#
    .SYNOPSIS
        Returns the ULA prefix PC-AI treats as its own: the registry's ulaPrefix, or the built-in default.
    .DESCRIPTION
        The prefix decides which /128 routes Invoke-ThunderboltPeerLifecycle may withdraw, so it is validated the same
        way as pcai-tb does (identity.rs, validate_ula_prefix): exactly three hextets of one to four hex digits inside
        fd00::/8. A short, long or non-ULA value throws instead of widening the set of routes treated as PC-AI's own.
        A registry without ulaPrefix gets the built-in default that Get-ThunderboltPeerIdentity derives addresses from.
    .PARAMETER Registry
        The parsed peer registry, or $null.
    .EXAMPLE
        Get-PcaiOwnedUlaPrefix -Registry ([pscustomobject]@{ ulaPrefix = 'fd00:db8:1' })   # fd00:db8:1
    #>
    [CmdletBinding()]
    [OutputType([string])]
    param([AllowNull()][object]$Registry)

    $default = 'fd00:7462:7032'
    if ($null -eq $Registry -or -not $Registry.PSObject.Properties['ulaPrefix'] -or
        [string]::IsNullOrWhiteSpace([string]$Registry.ulaPrefix)) {
        return $default
    }
    $prefix = [string]$Registry.ulaPrefix
    if ($prefix -notmatch '^fd[0-9a-f]{2}:[0-9a-f]{1,4}:[0-9a-f]{1,4}$') {
        throw "Registry ulaPrefix '$prefix' must be exactly three hextets inside fd00::/8, for example fd00:1234:5678."
    }
    return $prefix.ToLowerInvariant()
}
