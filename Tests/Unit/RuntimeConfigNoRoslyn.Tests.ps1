#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $script:RuntimeConfigScript = Join-Path $script:RepoRoot 'Modules\PC-AI.Common\Public\Get-PcaiRuntimeConfig.ps1'
    $script:ModuleCommonScript = Join-Path $script:RepoRoot 'Modules\PC-AI.Common\Module-Common.ps1'
    $script:CommonModule = Join-Path $script:RepoRoot 'Modules\PC-AI.Common\PC-AI.Common.psm1'
}

Describe 'Get-PcaiRuntimeConfig without Roslyn Add-Type' -Tag 'Unit', 'Performance', 'Portable' {
    It 'contains zero Add-Type calls in Get-PcaiRuntimeConfig.ps1 and zero RuntimeConfigBridge references in Module-Common.ps1' {
        $tokens = $null
        $errors = $null
        $ast = [System.Management.Automation.Language.Parser]::ParseFile($script:RuntimeConfigScript, [ref]$tokens, [ref]$errors)
        $errors.Count | Should -Be 0
        $addTypeCalls = @($ast.FindAll({
            param($n)
            $n -is [System.Management.Automation.Language.CommandAst] -and
                $n.GetCommandName() -eq 'Add-Type'
        }, $true))
        $addTypeCalls.Count | Should -Be 0 -Because 'Get-PcaiRuntimeConfig.ps1 must not compile C# with Roslyn at import time'

        $commonText = [System.IO.File]::ReadAllText($script:ModuleCommonScript)
        $commonText | Should -Not -Match 'RuntimeConfigBridge'
    }

    It 'loads and resolves repo config in a fresh pwsh process without compiling RuntimeConfigBridge' {
        $childCmd = @"
`$ErrorActionPreference = 'Stop'
. '$script:RuntimeConfigScript'
`$cfg = Get-PcaiRuntimeConfig -ProjectRoot '$script:RepoRoot'
`$hasBridge = [bool]('Pcai.Common.RuntimeConfigBridge' -as [type])
[PSCustomObject]@{
    HasBridgeType    = `$hasBridge
    Exists           = `$cfg.Exists
    ProjectRoot      = `$cfg.ProjectRoot
    ConfigPath       = `$cfg.ConfigPath
    ToolsPath        = `$cfg.ToolsPath
    PcaiInferenceUrl = `$cfg.PcaiInferenceUrl
    OllamaBaseUrl    = `$cfg.OllamaBaseUrl
    RouterBaseUrl    = `$cfg.RouterBaseUrl
    FallbackCount    = @(`$cfg.FallbackOrder).Count
    DllPathCount     = @(`$cfg.NativeDllSearchPaths).Count
    OllamaCliCount   = @(`$cfg.OllamaCliSearchPaths).Count
} | ConvertTo-Json -Compress
"@
        $raw = & (Get-Process -Id $PID).Path -NoProfile -Command $childCmd
        $LASTEXITCODE | Should -Be 0
        $parsed = $raw | ConvertFrom-Json
        $parsed.HasBridgeType | Should -BeFalse
        $parsed.Exists | Should -BeTrue
        $parsed.ProjectRoot | Should -Be $script:RepoRoot
        $parsed.ConfigPath | Should -Not -BeNullOrEmpty
        $parsed.ToolsPath | Should -Not -BeNullOrEmpty
        $parsed.PcaiInferenceUrl | Should -Not -BeNullOrEmpty
        $parsed.OllamaBaseUrl | Should -Not -BeNullOrEmpty
        $parsed.RouterBaseUrl | Should -Not -BeNullOrEmpty
        $parsed.FallbackCount | Should -BeGreaterThan 0
        $parsed.DllPathCount | Should -BeGreaterThan 0
        $parsed.OllamaCliCount | Should -BeGreaterThan 0
    }

    It 'parses nested strings, ints, string-encoded ints, booleans, arrays, defaults, and malformed JSON' {
        . $script:RuntimeConfigScript
        $tempDir = Join-Path ([IO.Path]::GetTempPath()) ('pcai-rtcfg-' + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $tempDir -Force | Out-Null
        try {
            $customPath = Join-Path $tempDir 'custom.json'
            $json = @'
{
  "providers": {
    "pcai-inference": { "baseUrl": "http://127.0.0.1:28080", "defaultModel": true, "timeout": "45000" },
    "ollama": { "baseUrl": "http://127.0.0.1:21434", "defaultModel": 1234 },
    "functiongemma": { "baseUrl": "http://127.0.0.1:28000", "defaultModel": "fg-test" },
    "lmstudio": { "baseUrl": "http://127.0.0.1:21234" }
  },
  "ollama": { "timeout_ms": 12000, "cliSearchPaths": ["bin/a.exe", "", "   ", "bin/b.exe"] },
  "fallbackOrder": ["pcai-inference", " ", "ollama"],
  "nativeInference": { "dllSearchPaths": ["lib/one.dll", ""] },
  "router": { "toolsPath": "cfg/tools.json" }
}
'@
            [System.IO.File]::WriteAllText($customPath, $json)
            $cfg = Get-PcaiRuntimeConfig -ProjectRoot $script:RepoRoot -ConfigPath $customPath
            $cfg.Exists | Should -BeTrue
            $cfg.PcaiInferenceUrl | Should -Be 'http://127.0.0.1:28080'
            $cfg.PcaiInferenceModel | Should -Be 'True'
            $cfg.PcaiInferenceTimeoutMs | Should -Be 45000
            $cfg.OllamaBaseUrl | Should -Be 'http://127.0.0.1:21434'
            $cfg.OllamaModel | Should -Be '1234'
            $cfg.OllamaTimeoutMs | Should -Be 12000
            $cfg.RouterBaseUrl | Should -Be 'http://127.0.0.1:28000'
            $cfg.RouterModel | Should -Be 'fg-test'
            $cfg.LMStudioApiUrl | Should -Be 'http://127.0.0.1:21234'
            @($cfg.FallbackOrder) | Should -Be @('pcai-inference', 'ollama')
            @($cfg.OllamaCliSearchPaths).Count | Should -Be 2
            @($cfg.NativeDllSearchPaths).Count | Should -Be 1
            $cfg.ToolsPath | Should -Be (Join-Path $script:RepoRoot 'cfg/tools.json')

            $badPath = Join-Path $tempDir 'bad.json'
            [System.IO.File]::WriteAllText($badPath, '{not valid json')
            $badCfg = Get-PcaiRuntimeConfig -ProjectRoot $script:RepoRoot -ConfigPath $badPath
            $badCfg.Exists | Should -BeTrue
            $badCfg.PcaiInferenceUrl | Should -Be 'http://127.0.0.1:18080'
            $badCfg.OllamaTimeoutMs | Should -Be 90000
        } finally {
            Remove-Item -LiteralPath $tempDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    It 'resolves native probe location through Get-PcaiAccelerationProbe without RuntimeConfigBridge' {
        $imported = Import-Module -Name $script:CommonModule -Force -PassThru
        try {
            $probe = Get-PcaiAccelerationProbe
            $probe | Should -Not -BeNullOrEmpty
            $probe.RepoRoot | Should -Be $script:RepoRoot
            $probe.AccelerationModule.ManifestPath | Should -Not -BeNullOrEmpty
        } finally {
            Remove-Module -Name $imported.Name -Force -ErrorAction SilentlyContinue
        }
    }
}
