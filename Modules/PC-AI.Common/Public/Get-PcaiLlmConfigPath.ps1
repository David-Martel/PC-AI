# Windows PowerShell 5.1 scripts load this file too, so keep it free of PowerShell 7 syntax.
function Get-PcaiLlmConfigPath {
    <#
    .SYNOPSIS
        Returns the AI settings file that applies to a PC-AI folder.
    .DESCRIPTION
        Config\llm-config.local.json holds your own settings and is not tracked. When it exists it is used whole instead
        of Config\llm-config.json, which holds the public defaults. Nothing is merged.
    #>
    [CmdletBinding()]
    [OutputType([string])]
    param([Parameter(Mandatory)][string]$ProjectRoot)

    $config = [System.IO.Path]::Combine($ProjectRoot, 'Config')
    $private = [System.IO.Path]::Combine($config, 'llm-config.local.json')
    if ([System.IO.File]::Exists($private)) { return $private }
    return [System.IO.Path]::Combine($config, 'llm-config.json')
}
