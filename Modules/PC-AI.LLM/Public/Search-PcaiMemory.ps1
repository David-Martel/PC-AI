#Requires -PSEdition Core

function Search-PcaiMemory {
    <#
    .SYNOPSIS
        Searches the shared memory (a knowledge graph) for stored facts. It cannot change the memory.
    .PARAMETER Query
        One to three distinctive words. The search matches whole words only.
    .EXAMPLE
        Search-PcaiMemory -Query 'offload'
    #>
    [CmdletBinding()]
    [OutputType([string])]
    param([Parameter(Mandatory, Position = 0)][string]$Query)

    Invoke-PcaiKnowledgeSearch -Source memory -Query $Query
}
