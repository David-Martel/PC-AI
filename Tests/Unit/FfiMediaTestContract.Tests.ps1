#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $script:TestFile = Join-Path $script:RepoRoot 'Tests/Integration/FFI.Media.Tests.ps1'
}

Describe 'FFI.Media.Tests.ps1 skip-guard contract' -Tag 'Unit', 'Media', 'Portable' {
    It 'detects pcai_media.dll in BeforeDiscovery and gates native contexts with -Skip' {
        $tokens = $null
        $errors = $null
        $ast = [System.Management.Automation.Language.Parser]::ParseFile($script:TestFile, [ref]$tokens, [ref]$errors)
        $errors.Count | Should -Be 0

        $beforeDiscovery = $ast.Find({
            param($n)
            $n -is [System.Management.Automation.Language.CommandAst] -and
                $n.GetCommandName() -eq 'BeforeDiscovery'
        }, $true)
        $beforeDiscovery | Should -Not -BeNullOrEmpty -Because 'DLL presence must be evaluated in BeforeDiscovery for -Skip:'
        $beforeDiscovery.Extent.Text | Should -Match 'pcai_media\.dll'

        foreach ($ctxName in @('Lifecycle', 'Model Loading', 'Error Handling')) {
            $ctx = $ast.Find({
                param($n)
                $n -is [System.Management.Automation.Language.CommandAst] -and
                    $n.GetCommandName() -eq 'Context' -and
                    $n.Extent.Text -match "Context\s+'$([regex]::Escape($ctxName))'"
            }, $true)
            $ctx | Should -Not -BeNullOrEmpty -Because "Context '$ctxName' must exist"
            $ctx.Extent.Text | Should -Match '-Skip:\(-not \$script:HasMediaDll\)'
        }

        $afterEachBlocks = @($ast.FindAll({
            param($n)
            $n -is [System.Management.Automation.Language.CommandAst] -and
                $n.GetCommandName() -eq 'AfterEach'
        }, $true))
        $afterEachBlocks.Count | Should -Be 3
        foreach ($block in $afterEachBlocks) {
            $block.Extent.Text | Should -Match '\$script:MediaDllAvailable'
            $block.Extent.Text | Should -Not -Match '\$script:NativeDllLoaded'
        }

        $skipHelper = $ast.Find({
            param($n)
            $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
                $n.Name -eq 'Skip-IfNoDll'
        }, $true)
        $skipHelper | Should -BeNullOrEmpty -Because 'fall-through Skip-IfNoDll lets tests continue into pcai_media_init after Set-ItResult -Skipped'
    }
}
