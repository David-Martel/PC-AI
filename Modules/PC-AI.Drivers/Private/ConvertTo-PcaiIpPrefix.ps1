#Requires -Version 7.0
function ConvertTo-PcaiIpPrefix {
    <#
    .SYNOPSIS
        Parse an IPv4 or IPv6 prefix (CIDR text, "default", or a bare address) into a comparable object.
    .DESCRIPTION
        Mirrors pcai-tb IpPrefix::parse. Host bits are cleared, so two spellings of one network compare equal; a bare
        address is a host prefix (/32 or /128); "default" is 0.0.0.0/0; a %scope suffix is ignored. Returns an object
        with Family (4 or 6), Bytes (the masked network), Length and IsDefault, or throws on text it cannot read.
    .PARAMETER Text
        Prefix text such as 198.51.100.0/24, fd00:db8:1::/48, fe80::1%12 or default.
    .EXAMPLE
        (ConvertTo-PcaiIpPrefix -Text '198.51.100.77/24').Length   # 24
    #>
    [CmdletBinding()]
    [OutputType([pscustomobject])]
    param([Parameter(Mandatory)][string]$Text)

    $t = $Text.Trim()
    if ($t -ieq 'default') { $t = '0.0.0.0/0' }
    $addrText, $lenText = if ($t.Contains('/')) { $t.Split('/', 2) } else { $t, $null }
    $addrText = ($addrText -split '%')[0]
    $ip = $null
    if (-not [System.Net.IPAddress]::TryParse($addrText, [ref]$ip)) {
        throw "'$Text' is not an IP prefix."
    }
    $bytes = $ip.GetAddressBytes()
    $family = if ($bytes.Length -eq 4) { 4 } else { 6 }
    $max = $bytes.Length * 8
    $len = if ($null -ne $lenText) {
        $parsed = 0
        if (-not [int]::TryParse($lenText, [ref]$parsed) -or $parsed -lt 0 -or $parsed -gt $max) {
            throw "'$Text' has a prefix length outside 0..$max."
        }
        $parsed
    } else { $max }
    $masked = [byte[]]::new($bytes.Length)
    for ($i = 0; $i -lt $bytes.Length; $i++) {
        $bits = [math]::Max(0, [math]::Min(8, $len - 8 * $i))
        $mask = if ($bits -eq 0) { 0 } else { (0xFF -shl (8 - $bits)) -band 0xFF }
        $masked[$i] = [byte]($bytes[$i] -band $mask)
    }
    [pscustomobject]@{
        Family    = $family
        Bytes     = $masked
        Length    = $len
        IsDefault = ($len -eq 0)
        Text      = "$([System.Net.IPAddress]::new($masked))/$len"
    }
}
