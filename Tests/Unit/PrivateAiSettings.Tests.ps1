#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    . (Join-Path $script:RepoRoot 'Modules/PC-AI.Common/Public/Get-PcaiRuntimeConfig.ps1')

    function New-SettingsRoot([switch]$Private) {
        $root = Join-Path $TestDrive ([guid]::NewGuid().ToString('N'))
        $config = (New-Item -ItemType Directory -Path (Join-Path $root 'Config')).FullName
        '# root marker' | Set-Content -LiteralPath (Join-Path $root 'PC-AI.ps1')
        '{"ollama":{"model":"public"},"fallbackOrder":["ollama"],"providers":{"pcai-native":{"modelPath":"public.gguf"}}}' |
            Set-Content -LiteralPath (Join-Path $config 'llm-config.json')
        if ($Private) {
            '{"ollama":{"model":"private"},"providers":{"pcai-native":{"modelPath":"private.gguf"}}}' |
                Set-Content -LiteralPath (Join-Path $config 'llm-config.local.json')
        }
        return $root
    }
}

# Protects: settings that a user keeps out of the repository. Detects: a private file that is ignored, merged with the
# defaults or could be committed, and a script that reads the public file on its own. Needs: this checkout and git.
# Breadcrumb: Get-PcaiLlmConfigPath.
Describe 'Private AI settings' -Tag 'Unit', 'Portable' {
    It 'uses the public defaults until a private file exists' {
        (Get-PcaiRuntimeConfig -ProjectRoot (New-SettingsRoot)).OllamaModel | Should -Be 'public'
    }

    It 'uses the private file whole' {
        $runtime = Get-PcaiRuntimeConfig -ProjectRoot (New-SettingsRoot -Private)
        $runtime.OllamaModel | Should -Be 'private'
        $runtime.FallbackOrder | Should -Be @('ollama', 'pcai-inference') -Because 'a missing key takes the built-in value'
        Split-Path -Leaf $runtime.ConfigPath | Should -Be 'llm-config.local.json'
    }

    It 'still reads an explicit path' {
        $root = New-SettingsRoot -Private
        (Get-PcaiRuntimeConfig -ProjectRoot $root -ConfigPath 'Config/llm-config.json').OllamaModel | Should -Be 'public'
    }

    It 'reaches the inference module' {
        $root = New-SettingsRoot -Private
        foreach ($part in 'PcaiInference.psm1', 'PC-AI.Common') {
            $target = New-Item -ItemType Directory -Force -Path (Join-Path $root 'Modules')
            Copy-Item -LiteralPath (Join-Path $script:RepoRoot "Modules/$part") -Destination $target -Recurse
        }
        $module = Import-Module (Join-Path $root 'Modules/PcaiInference.psm1') -Force -PassThru -DisableNameChecking
        try { (& $module { Get-PcaiConfig }).providers.'pcai-native'.modelPath | Should -Be 'private.gguf' }
        finally { Remove-Module $module }
    }

    # The scripts below also support Windows PowerShell 5.1, which rejects Get-PcaiRuntimeConfig.ps1.
    It 'works in Windows PowerShell 5.1: <_>' -Skip:(-not $IsWindows) -ForEach @(
        'Tests/Integration/Test-vLLMHealth.ps1', 'Tools/llm-validate.ps1', 'Tools/run-functiongemma-tests.ps1', 'Tests/Helpers/TestHelpers.psm1'
    ) {
        $root = New-SettingsRoot -Private
        $text = Get-Content -LiteralPath (Join-Path $script:RepoRoot $_) -Raw
        $load = [regex]::Match($text, "(?m)^\s*(\. \(Join-Path \$\w+ '(Modules\\PC-AI\.Common\\Public\\[^']+)'\))")
        $load.Success | Should -BeTrue -Because 'the script must load the lookup'
        $probe = Join-Path $root 'probe.ps1'
        "`$ErrorActionPreference = 'Stop'; . '$(Join-Path $script:RepoRoot $load.Groups[2].Value)'; Get-PcaiLlmConfigPath -ProjectRoot '$root'" |
            Set-Content -LiteralPath $probe
        $output = & "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File $probe 2>&1
        "$output" | Should -Be (Join-Path $root 'Config\llm-config.local.json')
    }

    It 'is not tracked by git' {
        & git -C $script:RepoRoot check-ignore -q --no-index Config/llm-config.local.json
        $LASTEXITCODE | Should -Be 0
        & git -C $script:RepoRoot check-ignore -q --no-index Config/llm-config.json
        $LASTEXITCODE | Should -Be 1
    }

    It 'has no script that names the public file on its own' {
        $allowed = @(
            'Modules/PC-AI.Common/Public/Get-PcaiLlmConfigPath.ps1'                # the lookup
            'Modules/PC-AI.Common/Public/Get-PcaiRuntimeConfig.ps1'               # used only when copied on its own
            'Modules/PC-AI.LLM/PC-AI.LLM.psm1'                                     # used only without PC-AI.Common
            'Modules/PC-AI.Virtualization/Private/Get-PcaiRuntimeDefaults.ps1'     # used only without PC-AI.Common
            'Modules/PC-AI.Virtualization/Public/Invoke-PcaiServiceHost.ps1'       # used only without PC-AI.Common
            'Modules/PcaiInference.psm1'                                           # used only without PC-AI.Common
            'Tools/Optimize-InferenceConfig.ps1'                                   # writes the file; see docs/settings.md
        )
        $found = & git -C $script:RepoRoot grep -l -E "['`"][^'`" ]*llm-config\.json['`"]" -- '*.ps1' '*.psm1' ':!Tests/Unit'
        $found | Should -Contain $allowed[0] -Because 'the search must be able to find something'
        $found | Where-Object { $_ -notin $allowed } | Should -BeNullOrEmpty -Because 'use Get-PcaiLlmConfigPath'
    }
}
