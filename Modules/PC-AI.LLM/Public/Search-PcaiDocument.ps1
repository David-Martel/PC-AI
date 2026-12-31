#Requires -PSEdition Core

function Search-PcaiDocument {
    <#
    .SYNOPSIS
        Searches the local document index by keyword and returns matching passages. It cannot change the index.
    .PARAMETER Query
        Keywords to look for in the documents.
    .EXAMPLE
        Search-PcaiDocument -Query 'linker script'
    #>
    [CmdletBinding()]
    [OutputType([string])]
    param([Parameter(Mandatory, Position = 0)][string]$Query)

    Invoke-PcaiKnowledgeSearch -Source documents -Query $Query
}
