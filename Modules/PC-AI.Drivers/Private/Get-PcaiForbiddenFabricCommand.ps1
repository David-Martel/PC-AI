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

    $cleanChars = [char[]]@('"', "'", ',', '(', ')', '`')
    # A default route and the two halves of a split default (a /1 pair per family, how VPN clients install one).
    $isDefault = { param($t) $t -in @('default', '0.0.0.0/0', '::/0') -or $t -match '^(0\.0\.0\.0|128\.0\.0\.0|::|8000::)/1$' }
    # PowerShell accepts any unambiguous prefix of a parameter name (-Adv for -Advertising); four characters with the dash.
    $isParameter = { param($token, $full) $token.Length -ge 4 -and $token.StartsWith('-') -and $full.StartsWith($token.Substring(1)) }
    $statements = $Text -split '[;|\r\n]' | ForEach-Object { $_ -split '&&' }
    foreach ($statement in $statements) {
        $tokens = @($statement -split '\s+' | Where-Object { $_ } | ForEach-Object { $_.Trim($cleanChars).ToLowerInvariant() })
        if ($tokens.Count -eq 0) { continue }
        $has = { param($needle) $tokens -contains $needle }
        $following = {
            param($needle, $value)
            for ($i = 0; $i -lt $tokens.Count - 1; $i++) { if ($tokens[$i] -eq $needle -and $tokens[$i + 1] -eq $value) { return $true } }
            $false
        }
        $program = ($tokens[0] -split '[\\/]')[-1] -replace '\.exe$', ''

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
            ($program -in @('radvd', 'radvdump', 'rtadvd')) -or
            [bool]($tokens | Where-Object {
                $_ -match '(advertising[:=]enabled|advertise=(enabled|yes)|ipv6sendra=(yes|true|1|route)|ipv[46]\.method=shared|enable-ra(=true)?)$'
            })
        if ($ra) { return 'RouterAdvertisement' }

        $createsRoute = (& $has 'new-netroute') -or (& $has 'set-netroute') -or
            ($program -eq 'netsh' -and (& $has 'route') -and ((& $has 'add') -or (& $has 'set'))) -or
            ($program -eq 'ip' -and (& $has 'route') -and (@('add', 'replace', 'append', 'change') | Where-Object { & $has $_ })) -or
            ($program -eq 'route' -and ((& $has 'add') -or (& $has 'change'))) -or
            ($program -eq 'nmcli' -and (($tokens -contains 'ipv4.routes') -or ($tokens -contains 'ipv6.routes')))
        $defaultTarget = [bool]($tokens | Where-Object { & $isDefault $_ }) -or
            [bool]($tokens | Where-Object {
                & $isDefault (($_ -replace '^-destinationprefix:', '') -replace '^destinationprefix=', '' -replace '^prefix=', '')
            })
        for ($i = 0; $i -lt $tokens.Count - 2; $i++) {
            if ($tokens[$i] -eq '0.0.0.0' -and $tokens[$i + 1] -eq 'mask' -and $tokens[$i + 2] -eq '0.0.0.0') { $defaultTarget = $true }
        }
        if ($createsRoute -and $defaultTarget) { return 'DefaultRoute' }
        $gateway = [bool]($tokens | Where-Object {
            $name = ($_ -split ':', 2)[0]
            (& $isParameter $name 'defaultgateway') -or $_ -like 'gateway=*' -or $_ -like 'gwmetric=*'
        })
        # nmcli names the gateway as a property: reading it and clearing it ('' or nothing after =) are allowed.
        if ($program -eq 'nmcli' -and ((& $has 'modify') -or (& $has 'add') -or (& $has 'mod'))) {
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
