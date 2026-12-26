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

    It 'saves a change to the private file and keeps every other setting: <Name>' -ForEach @(
        @{ Name = 'Set-LLMConfig'; Command = { Set-LLMConfig -DefaultTimeout 77 } }
        @{ Name = 'Set-LLMProviderOrder'; Command = { Set-LLMProviderOrder -Order 'ollama' } }
    ) {
        $root = New-SettingsRoot
        foreach ($part in 'PC-AI.LLM', 'PC-AI.Common') {
            $target = New-Item -ItemType Directory -Force -Path (Join-Path $root 'Modules')
            Copy-Item -LiteralPath (Join-Path $script:RepoRoot "Modules/$part") -Destination $target -Recurse
        }
        $public = Join-Path $root 'Config/llm-config.json'
        $before = Get-Content -LiteralPath $public -Raw
        $module = Import-Module (Join-Path $root 'Modules/PC-AI.LLM/PC-AI.LLM.psd1') -Force -PassThru
        try {
            (& $module $Command 6>$null).ConfigPath | Split-Path -Leaf | Should -Be 'llm-config.local.json'
            & $module { $script:ModuleConfig.ProjectConfigPath } | Split-Path -Leaf | Should -Be 'llm-config.local.json'
        } finally { Remove-Module $module }
        Get-Content -LiteralPath $public -Raw | Should -BeExactly $before
        $saved = Get-Content -LiteralPath (Join-Path $root 'Config/llm-config.local.json') -Raw | ConvertFrom-Json
        $saved.providers.'pcai-native'.modelPath | Should -Be 'public.gguf'
        if ($Name -eq 'Set-LLMConfig') { $saved.ollama.timeout_ms | Should -Be 77000 }
    }

    It 'lets settings.json change the public defaults but not a private file: <Expected>' -ForEach @(
        @{ Private = $false; Expected = 'override'; Tool = 'override-tool' }
        @{ Private = $true; Expected = 'private'; Tool = '' }
    ) {
        $root = New-SettingsRoot -Private:$Private
        '{"llm":{"activeModel":"override","toolModel":"override-tool"}}' | Set-Content -LiteralPath (Join-Path $root 'Config/settings.json')
        foreach ($part in 'PC-AI.LLM', 'PC-AI.Common') {
            $target = New-Item -ItemType Directory -Force -Path (Join-Path $root 'Modules')
            Copy-Item -LiteralPath (Join-Path $script:RepoRoot "Modules/$part") -Destination $target -Recurse
        }
        $module = Import-Module (Join-Path $root 'Modules/PC-AI.LLM/PC-AI.LLM.psd1') -Force -PassThru
        try {
            & $module { $script:ModuleConfig.DefaultModel } | Should -Be $Expected
            & $module { $script:ModuleConfig.OllamaToolModel } | Should -Be $Tool
        } finally { Remove-Module $module }
    }

    It 'keeps private settings that appear while the module is loaded: <Name>' -ForEach @(
        @{ Name = 'Set-LLMConfig'; Command = { Set-LLMConfig -DefaultTimeout 77 -ErrorAction Stop }; Refuses = $true }
        @{ Name = 'Set-LLMProviderOrder'; Command = { Set-LLMProviderOrder -Order 'ollama' }; Refuses = $false }
        @{ Name = 'one after the other'; Command = { $null = Set-LLMProviderOrder -Order 'ollama'; Set-LLMConfig -DefaultTimeout 77 -ErrorAction Stop }; Refuses = $true }
    ) {
        $root = New-SettingsRoot
        foreach ($part in 'PC-AI.LLM', 'PC-AI.Common') {
            $target = New-Item -ItemType Directory -Force -Path (Join-Path $root 'Modules')
            Copy-Item -LiteralPath (Join-Path $script:RepoRoot "Modules/$part") -Destination $target -Recurse
        }
        $private = Join-Path $root 'Config/llm-config.local.json'
        $module = Import-Module (Join-Path $root 'Modules/PC-AI.LLM/PC-AI.LLM.psd1') -Force -PassThru
        try {
            Set-Content -LiteralPath $private -Value '{"ollama":{"timeout_ms":5},"providers":{"pcai-native":{"modelPath":"mine.gguf"}}}'
            # Set-LLMConfig writes every value it holds in memory, and those come from the older file.
            if ($Refuses) { { & $module $Command 6>$null } | Should -Throw '*Import-Module*' } else { $null = & $module $Command 6>$null }
        } finally { Remove-Module $module }
        $saved = Get-Content -LiteralPath $private -Raw | ConvertFrom-Json
        $saved.providers.'pcai-native'.modelPath | Should -Be 'mine.gguf'
        $saved.ollama.timeout_ms | Should -Be 5
    }

    It 'saves optimized settings to the private file' {
        $root = New-SettingsRoot
        foreach ($file in 'Tools/Optimize-InferenceConfig.ps1', 'Modules/PC-AI.Common/Public/Get-PcaiLlmConfigPath.ps1', 'Config/llm-config.json') {
            $null = New-Item -ItemType Directory -Force -Path (Split-Path -Parent (Join-Path $root $file))
            Copy-Item -LiteralPath (Join-Path $script:RepoRoot $file) -Destination (Join-Path $root $file) -Force
        }
        $public = Join-Path $root 'Config/llm-config.json'
        $json = Get-Content -LiteralPath $public -Raw | ConvertFrom-Json
        $json.ollama.num_predict = 7   # so that there is something to change
        $json | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $public
        $before = Get-Content -LiteralPath $public -Raw
        $null = & (Join-Path $root 'Tools/Optimize-InferenceConfig.ps1') -Apply 3>$null 6>$null
        Get-Content -LiteralPath $public -Raw | Should -BeExactly $before
        $saved = Get-Content -LiteralPath (Join-Path $root 'Config/llm-config.local.json') -Raw | ConvertFrom-Json
        $saved.ollama.num_predict | Should -Not -Be 7
        $saved.fallbackOrder | Should -Be $json.fallbackOrder
    }

    It 'saves a change to an explicit file in place' {
        $other = Join-Path $TestDrive 'elsewhere.json'
        Get-PcaiLlmConfigWritePath -ProjectRoot (New-SettingsRoot -Private) -ConfigPath $other | Should -Be $other
    }

    # The scripts below also support Windows PowerShell 5.1, which rejects Get-PcaiRuntimeConfig.ps1.
    It 'works in Windows PowerShell 5.1: <_>' -Skip:(-not $IsWindows) -ForEach @(
        'Tests/Integration/Test-vLLMHealth.ps1', 'Tools/llm-validate.ps1', 'Tools/run-functiongemma-tests.ps1', 'Tests/Helpers/TestHelpers.psm1',
        'Tools/Optimize-InferenceConfig.ps1'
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
        )
        $found = & git -C $script:RepoRoot grep -l -E "['`"][^'`" ]*llm-config\.json['`"]" -- '*.ps1' '*.psm1' ':!Tests/Unit'
        $found | Should -Contain $allowed[0] -Because 'the search must be able to find something'
        $found | Where-Object { $_ -notin $allowed } | Should -BeNullOrEmpty -Because 'use Get-PcaiLlmConfigPath'
    }
}
