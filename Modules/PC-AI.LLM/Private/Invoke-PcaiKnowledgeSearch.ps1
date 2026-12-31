#Requires -PSEdition Core

function Resolve-PcaiKnowledgeCliPath {
    <# .SYNOPSIS Finds the native search client, or returns nothing when it is not built. #>
    [CmdletBinding()]
    [OutputType([string])]
    param()

    $name = if ($IsWindows) { 'pcai-knowledge.exe' } else { 'pcai-knowledge' }
    $candidates = @(
        [System.IO.Path]::Combine($script:ModuleConfig.ProjectRoot, 'Native', 'pcai_core', 'bin', $name)
        [System.IO.Path]::Combine($script:ModuleConfig.ProjectRoot, 'Native', 'pcai_core', 'target', 'release', $name)
        (Get-Command -Name $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source)
    )
    return $candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
}

function Invoke-PcaiKnowledgeSearch {
    <#
    .SYNOPSIS
        Runs one read-only search with the native client and returns its JSON answer, or one sentence that says why not.
    .DESCRIPTION
        A model reads the result, so a server that is off is an answer here and not an exception.
        The client fixes the method, the time limit and the size: Native/pcai_core/pcai_knowledge.
    #>
    [CmdletBinding()]
    [OutputType([string])]
    param(
        [Parameter(Mandatory)][ValidateSet('memory', 'documents')][string]$Source,
        [Parameter(Mandatory)][string]$Query
    )

    $client = Resolve-PcaiKnowledgeCliPath
    if (-not $client) {
        return "The $Source search is not available: pcai-knowledge is not built. See Native/pcai_core/pcai_knowledge/README.md."
    }
    $arguments = @($Source, '--query', $Query)
    if ($script:ModuleConfig.ConfigPath) { $arguments += '--config', $script:ModuleConfig.ConfigPath }
    return (& $client @arguments 2>&1 | ForEach-Object { "$_" }) -join "`n"
}
