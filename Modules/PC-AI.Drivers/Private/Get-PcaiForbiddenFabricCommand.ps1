#Requires -Version 7.0
function Get-PcaiForbiddenFabricCommand {
    <#
    .SYNOPSIS
        Return why a command or script must never run on the USB4 fabric, or $null when it may.
    .DESCRIPTION
        Mirrors pcai-tb address_plane.rs forbidden_fabric_command. The fabric never advertises routers and never
        installs a default route or gateway, so this returns 'RouterAdvertisement' for Set-NetIPInterface
        -Advertising Enabled, netsh advertise=enabled, radvd, NetworkManager ipv4/ipv6.method=shared and a networkd
        IPv6SendRA=yes, and 'DefaultRoute' for a route creation whose destination is 0.0.0.0/0, ::/0 or default and for
        any gateway setting. The text is split into statements on ; | && and newlines so that a read-only
        Get-NetRoute -DestinationPrefix 0.0.0.0/0 is allowed and a New-NetRoute to the same prefix is not.
        The sharing mode of Tools/SystemScripts/Networking/Invoke-Usb4PeerNetwork.ps1 plans a default route on purpose;
        it is not a fabric path and does not call this check (see docs/usb4/address-planes.md).
    .PARAMETER Text
        A PowerShell script, a netsh, ip, nmcli or route command line, or a rendered networkd or NetworkManager profile.
    .EXAMPLE
        Get-PcaiForbiddenFabricCommand -Text 'Set-NetIPInterface -InterfaceIndex 7 -Advertising Enabled'   # RouterAdvertisement
    #>
    [CmdletBinding()]
    [OutputType([string])]
    param([Parameter(Mandatory)][AllowEmptyString()][string]$Text)

    $edgeChars = [char[]]@(',', '(', ')')
    # A default route and the two halves of a split default (a /1 pair per family, how VPN clients install one): any
    # prefix of length 0 or 1, whatever its spelling (0::/0, 8000:0::/1), judged by the same parser the overlap check uses.
    $isDefault = {
        param($t)
        if ($t -eq 'default') { return $true }
        if ($t -notmatch '^[0-9a-f:.%]+/\d+$') { return $false }
        try { (ConvertTo-PcaiIpPrefix -Text $t).Length -le 1 } catch { $false }
    }
    # route.exe spells a default as '<network> mask <mask>': a mask with at most one leading one bit and nothing else.
    $isDefaultMask = {
        param($network, $mask)
        $n = $null; $m = $null
        if (-not ([System.Net.IPAddress]::TryParse($network, [ref]$n) -and [System.Net.IPAddress]::TryParse($mask, [ref]$m))) { return $false }
        if ($n.AddressFamily -ne 'InterNetwork' -or $m.AddressFamily -ne 'InterNetwork') { return $false }
        $nb = $n.GetAddressBytes(); $mb = $m.GetAddressBytes()
        $mv = ([uint32]$mb[0] -shl 24) -bor ([uint32]$mb[1] -shl 16) -bor ([uint32]$mb[2] -shl 8) -bor [uint32]$mb[3]
        $nv = ([uint32]$nb[0] -shl 24) -bor ([uint32]$nb[1] -shl 16) -bor ([uint32]$nb[2] -shl 8) -bor [uint32]$nb[3]
        $ones = [System.Numerics.BitOperations]::PopCount($mv)
        $leading = [System.Numerics.BitOperations]::LeadingZeroCount([uint32]([uint32]::MaxValue -bxor $mv))
        $leading -le 1 -and $ones -eq $leading -and (($nv -band $mv) -eq $nv)
    }
    # The token itself plus the value after each ':' or '=' in it (-Dest:<prefix>, ipv4.routes=<prefix>).
    $tokenValues = {
        param($token)
        $token
        foreach ($sep in ':', '=') {
            $i = $token.IndexOf($sep)
            if ($i -ge 0) { ($token.Substring($i + 1) -replace '["''`]', '').Trim($edgeChars) }
        }
    }
    # PowerShell accepts any unambiguous prefix of a parameter name (-Adv for -Advertising); four characters with the dash.
    $isParameter = { param($token, $full) $token.Length -ge 4 -and $token.StartsWith('-') -and $full.StartsWith($token.Substring(1)) }
    $statements = $Text -split '[;|\r\n{}]' | ForEach-Object { $_ -split '&&' }
    foreach ($statement in $statements) {
        # Every quote is dropped (-Advertising:"1", ipv4.routes="<prefix>"); an empty '' argument stays as an empty token.
        $tokens = @($statement -split '\s+' | Where-Object { $_ } | ForEach-Object { ($_ -replace '["''`]', '').Trim($edgeChars).ToLowerInvariant() })
        if ($tokens.Count -eq 0) { continue }
        $has = { param($needle) $tokens -contains $needle }
        $following = {
            param($needle, $value)
            for ($i = 0; $i -lt $tokens.Count - 1; $i++) { if ($tokens[$i] -eq $needle -and $tokens[$i + 1] -eq $value) { return $true } }
            $false
        }
        # The program is whichever token names one, not only the first: sudo ip, sh -c "ip ...", & netsh, $x = netsh.
        $isProgram = { param($name) [bool]($tokens | Where-Object { (($_ -split '[\\/]')[-1] -replace '\.exe$', '') -eq $name }) }

        # -Advertising Enabled, -Advertising 1 (the enum's numeric form), -Adv:Enabled and every other accepted spelling.
        $advertisingEnabled = $false
        for ($i = 0; $i -lt $tokens.Count; $i++) {
            $name, $inline = $tokens[$i] -split ':', 2
            if (-not (& $isParameter $name 'advertising')) { continue }
            $value = if ($inline) { $inline } elseif ($i + 1 -lt $tokens.Count) { $tokens[$i + 1] } else { $null }
            if ($value -in @('enabled', '1')) { $advertisingEnabled = $true }
        }
        $ra = $advertisingEnabled -or
            (& $following 'ipv4.method' 'shared') -or (& $following 'ipv6.method' 'shared') -or
            [bool](@('radvd', 'radvdump', 'rtadvd') | Where-Object { & $isProgram $_ }) -or
            [bool]($tokens | Where-Object {
                $_ -match '(advertising[:=]enabled|advertise=(enabled|yes)|ipv6sendra=(yes|true|1|route)|ipv[46]\.method=shared|enable-ra(=true)?)$' -or $_ -eq 'method=shared'
            })
        if ($ra) { return 'RouterAdvertisement' }

        $createsRoute = (& $has 'new-netroute') -or (& $has 'set-netroute') -or
            ((& $isProgram 'netsh') -and (& $has 'route') -and ((& $has 'add') -or (& $has 'set'))) -or
            ((& $isProgram 'ip') -and (& $has 'route') -and (@('add', 'replace', 'append', 'change') | Where-Object { & $has $_ })) -or
            ((& $isProgram 'route') -and ((& $has 'add') -or (& $has 'change'))) -or
            ((& $isProgram 'nmcli') -and [bool]($tokens | Where-Object { $_.TrimStart('+') -match '^ipv[46]\.routes' }))
        $defaultTarget = [bool]($tokens | Where-Object { @(& $tokenValues $_) | Where-Object { & $isDefault $_ } })
        for ($i = 0; $i -lt $tokens.Count - 2; $i++) {
            if ($tokens[$i + 1] -eq 'mask' -and (& $isDefaultMask $tokens[$i] $tokens[$i + 2])) { $defaultTarget = $true }
        }
        if ($createsRoute -and $defaultTarget) { return 'DefaultRoute' }
        $gateway = [bool]($tokens | Where-Object {
            $name = ($_ -split ':', 2)[0]
            (& $isParameter $name 'defaultgateway') -or $_ -like 'gateway=*' -or $_ -like 'gwmetric=*'
        })
        # nmcli names the gateway as a property: reading it and clearing it ('' or nothing after =) are allowed.
        if ((& $isProgram 'nmcli') -and ((& $has 'modify') -or (& $has 'add') -or (& $has 'mod'))) {
            for ($i = 0; $i -lt $tokens.Count; $i++) {
                $value = if ($tokens[$i] -in @('ipv4.gateway', 'ipv6.gateway')) {
                    if ($i + 1 -lt $tokens.Count) { $tokens[$i + 1] } else { $null }
                } elseif ($tokens[$i] -match '^ipv[46]\.gateway=(.*)$') { $Matches[1] } else { $null }
                if ($value) { $gateway = $true }
            }
        }
        if ($gateway) { return 'DefaultRoute' }
    }
    return $null
}
