#Requires -Version 7.0
function Get-PcaiThunderboltPeerCandidates {
    <#
    .SYNOPSIS
        Resolves Thunderbolt peer hostname candidates dynamically from thunderbolt-peers.json.
    .DESCRIPTION
        Uses Resolve-PcaiPeerRegistryPath (same order as pcai-tb: explicit path, PCAI_TB_REGISTRY,
        then per-OS default). Reads fleetPeers[].name, fleetPeers[].aliases, and peers object keys,
        excluding the local hostname. Falls back to -FallbackCandidates when no registry file exists
        or yields zero candidates.
    #>
    [CmdletBinding()]
    [OutputType([string[]])]
    param(
        [Parameter()]
        [AllowEmptyCollection()]
        [string[]]$ExplicitCandidates,

        [Parameter()]
        [string]$RegistryPath,

        [Parameter()]
        [string]$LocalHostname = [Environment]::MachineName,

        [Parameter()]
        [AllowEmptyCollection()]
        [string[]]$FallbackCandidates = @()
    )

    if ($PSBoundParameters.ContainsKey('ExplicitCandidates')) {
        return @($ExplicitCandidates)
    }

    $resolved = Resolve-PcaiPeerRegistryPath -ExplicitPath $RegistryPath

    if (-not $resolved -or [string]::IsNullOrWhiteSpace($resolved.Path) -or -not (Test-Path -LiteralPath $resolved.Path -PathType Leaf)) {
        return @($FallbackCandidates)
    }

    try {
        $doc = Get-Content -LiteralPath $resolved.Path -Raw -Encoding UTF8 | ConvertFrom-Json -Depth 16 -ErrorAction Stop
    } catch {
        return @($FallbackCandidates)
    }

    $seen = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    $candidates = [System.Collections.Generic.List[string]]::new()
    $localNorm = if ($LocalHostname) { $LocalHostname.Trim() } else { '' }

    $addName = {
        param([object]$Raw)
        if ($null -eq $Raw) { return }
        $name = ([string]$Raw).Trim()
        if ([string]::IsNullOrWhiteSpace($name)) { return }
        if ($localNorm -and $name.Equals($localNorm, [System.StringComparison]::OrdinalIgnoreCase)) { return }
        if ($seen.Add($name)) {
            $candidates.Add($name)
        }
    }

    if ($doc -and $doc.PSObject.Properties['fleetPeers'] -and $null -ne $doc.fleetPeers) {
        foreach ($peer in @($doc.fleetPeers)) {
            if ($null -eq $peer) { continue }
            $isLocalEntry = $false
            if ($localNorm) {
                if ($peer.PSObject.Properties['name'] -and $null -ne $peer.name) {
                    if (([string]$peer.name).Trim().Equals($localNorm, [System.StringComparison]::OrdinalIgnoreCase)) {
                        $isLocalEntry = $true
                    }
                }
                if (-not $isLocalEntry -and $peer.PSObject.Properties['aliases'] -and $null -ne $peer.aliases) {
                    foreach ($alias in @($peer.aliases)) {
                        if ($null -ne $alias -and ([string]$alias).Trim().Equals($localNorm, [System.StringComparison]::OrdinalIgnoreCase)) {
                            $isLocalEntry = $true
                            break
                        }
                    }
                }
            }
            if ($isLocalEntry) { continue }
            if ($peer.PSObject.Properties['name']) {
                & $addName $peer.name
            }
            if ($peer.PSObject.Properties['aliases'] -and $null -ne $peer.aliases) {
                foreach ($alias in @($peer.aliases)) {
                    & $addName $alias
                }
            }
        }
    }

    if ($doc -and $doc.PSObject.Properties['peers'] -and $null -ne $doc.peers -and $doc.peers -is [pscustomobject]) {
        foreach ($prop in $doc.peers.PSObject.Properties) {
            & $addName $prop.Name
        }
    }

    if ($candidates.Count -gt 0) {
        return @($candidates)
    }

    return @($FallbackCandidates)
}

function Get-PcaiInterfaceIndexFilter {
    <#
    .SYNOPSIS
        Builds a WQL InterfaceIndex filter clause for StandardCimv2 queries.
    #>
    [CmdletBinding()]
    [OutputType([string])]
    param(
        [Parameter(Mandatory)]
        [int[]]$InterfaceIndexes
    )

    $clauses = @(
        $InterfaceIndexes |
        Sort-Object -Unique |
        ForEach-Object { "InterfaceIndex = $_" }
    )
    return ($clauses -join ' OR ')
}
