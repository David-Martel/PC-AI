#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }
# Why: a model reads what these commands return. A server that is off must give one clear sentence, not an exception
# that ends the chat, and the words of the model must reach the client as one value.
# Needs: a fake client script. The client's own contract is in Native/pcai_core/pcai_knowledge/tests.

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    foreach ($file in 'Private/LLM-Helpers.ps1', 'Private/Invoke-PcaiKnowledgeSearch.ps1', 'Public/Search-PcaiMemory.ps1', 'Public/Search-PcaiDocument.ps1') {
        . (Join-Path $script:RepoRoot "Modules/PC-AI.LLM/$file")
    }
    $script:Catalog = (Get-Content -LiteralPath (Join-Path $script:RepoRoot 'Config/pcai-tools.json') -Raw | ConvertFrom-Json).tools
    $script:FakeClient = Join-Path $TestDrive 'fake-client.ps1'
    Set-Content -LiteralPath $script:FakeClient -Value 'ConvertTo-Json -Compress -InputObject @($args)'
    $script:OffClient = Join-Path $TestDrive 'off-client.ps1'
    Set-Content -LiteralPath $script:OffClient -Value "Write-Error 'The memory search is not available: no answer within the time limit.' -ErrorAction Continue"
}

Describe 'Memory and document search for a local model' -Tag 'Unit', 'LLM', 'Portable' {
    BeforeEach { $script:ModuleConfig = @{ ProjectRoot = $TestDrive; ConfigPath = 'fixture-config.json' } }

    It 'runs <Tool> through the catalog and passes the query as one value' -ForEach @(
        @{ Tool = 'pcai_search_memory'; Source = 'memory' }
        @{ Tool = 'pcai_search_documents'; Source = 'documents' }
    ) {
        Mock Resolve-PcaiKnowledgeCliPath { $script:FakeClient }
        $query = 'two words --config "elsewhere"; $x'
        $sent = Invoke-ToolByName -Name $Tool -Args @{ query = $query } -Tools $script:Catalog -ModuleRoot $script:RepoRoot | ConvertFrom-Json
        $sent | Should -Be @($Source, '--query', $query, '--config', 'fixture-config.json')
    }

    It 'returns the reason as text when a server is off' {
        Mock Resolve-PcaiKnowledgeCliPath { $script:OffClient }
        Search-PcaiMemory -Query 'x' | Should -Match 'memory search is not available: no answer within the time limit'
    }

    It 'says what to do when the client is not built' {
        Mock Resolve-PcaiKnowledgeCliPath { }
        Search-PcaiDocument -Query 'x' | Should -Match 'documents search is not available: pcai-knowledge is not built'
    }
}
