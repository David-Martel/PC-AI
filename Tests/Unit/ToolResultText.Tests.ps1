#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }
# Why: a model answers from the text that a tool returns. A list of disks once reached it as blanks, so it had to guess.
# Protects: every result shape in both PowerShell paths, and a tool that finds nothing. Needs: a fake module only.
# Breadcrumbs: Invoke-ToolByName in LLM-Helpers.ps1, ConvertTo-PlainResult in Tools/Invoke-PcaiMappedTool.ps1.

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    . (Join-Path $script:RepoRoot 'Modules/PC-AI.LLM/Private/LLM-Helpers.ps1')
    $script:FakeRoot = Join-Path $TestDrive 'repo'
    $module = New-Item -ItemType Directory -Force -Path (Join-Path $script:FakeRoot 'Modules/ShapeFake')
    $script:Source = @'
function Get-ShapeFake { param([string]$Shape)
    switch ($Shape) {
        'list'   { [pscustomobject]@{ Disk = 'A'; Free = 1 }; [pscustomobject]@{ Disk = 'B'; Free = 2 } }
        'one'    { [pscustomobject]@{ Disk = 'A'; Free = 1 } }
        'table'  { @{ Disk = 'A' } }
        'number' { 42 }
        'text'   { 'plain text' }
        'lines'  { 'first'; 'second' }
        'none'   { }
    }
}
'@
    Set-Content -LiteralPath (Join-Path $module 'ShapeFake.psm1') -Value $script:Source
    . ([scriptblock]::Create($script:Source))
    $tool = @{
        type = 'function'; read_only = $true
        function = @{ name = 'fake_shape'; description = 'fake'; parameters = @{ type = 'object'; properties = @{ shape = @{ type = 'string' } } } }
        pcai_mapping = @{ module = 'ShapeFake'; cmdlet = 'Get-ShapeFake'; params = @{ Shape = '$shape' } }
    }
    $script:Tools = @($tool | ConvertTo-Json -Depth 8 | ConvertFrom-Json)
    $script:ToolsFile = Join-Path $script:FakeRoot 'tools.json'
    @{ tools = @($tool) } | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $script:ToolsFile
}

Describe 'Text of a tool result' -Tag 'Unit', 'Portable' {
    It 'gives the model a <Shape> as <Expected>' -ForEach @(
        @{ Shape = 'list'; Expected = '[{"Disk":"A","Free":1},{"Disk":"B","Free":2}]' }
        @{ Shape = 'one'; Expected = '{"Disk":"A","Free":1}' }
        @{ Shape = 'table'; Expected = '{"Disk":"A"}' }
        @{ Shape = 'number'; Expected = '42' }
        @{ Shape = 'text'; Expected = 'plain text' }
        @{ Shape = 'lines'; Expected = '["first","second"]' }
        @{ Shape = 'none'; Expected = 'The tool ran and found nothing to report.' }
    ) {
        $chat = Invoke-ToolByName -Name 'fake_shape' -Args @{ shape = $Shape } -Tools $script:Tools -ModuleRoot $script:FakeRoot
        ($chat -replace '\s*\r?\n\s*', '' -replace '":\s+', '":') | Should -BeExactly $Expected -Because 'chat and the router read this'

        $arguments = Join-Path $TestDrive 'arguments.json'
        @{ shape = $Shape } | ConvertTo-Json | Set-Content -LiteralPath $arguments
        $native = & pwsh -NoLogo -NoProfile -File (Join-Path $script:RepoRoot 'Tools/Invoke-PcaiMappedTool.ps1') -RepoRoot $script:FakeRoot `
            -ToolsPath $script:ToolsFile -ToolName 'fake_shape' -ArgumentsPath $arguments | ConvertFrom-Json
        $native.result | Should -BeExactly $Expected -Because 'the native Ollama client reads this'
    }
}
