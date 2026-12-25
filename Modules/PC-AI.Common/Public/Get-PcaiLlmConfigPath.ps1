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

function Get-PcaiLlmConfigWritePath {
    <#
    .SYNOPSIS
        Returns the file to save changed AI settings to.
    .DESCRIPTION
        Changes to the public defaults of a PC-AI folder go to Config\llm-config.local.json. Save the complete settings
        there, because that file is used whole. Any other file keeps its own path.
    #>
    [CmdletBinding()]
    [OutputType([string])]
    param(
        [Parameter(Mandatory)][string]$ProjectRoot,
        [Parameter(Mandatory)][string]$ConfigPath
    )

    $config = [System.IO.Path]::Combine($ProjectRoot, 'Config')
    $public = [System.IO.Path]::GetFullPath([System.IO.Path]::Combine($config, 'llm-config.json'))
    if ([System.IO.Path]::GetFullPath($ConfigPath) -ne $public) { return $ConfigPath }
    return [System.IO.Path]::Combine($config, 'llm-config.local.json')
}
