#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }
# Why: a local model picks these tools, and it can be wrong or misled by text it reads. Only a tool that the catalog
# marks "read_only": true may run without the user. Everything else must come back as a proposal.
# Needs: fakes only. No service, WSL, Docker or model is called.
# Breadcrumbs: Test-PcaiToolReadOnly and Invoke-ToolByName in LLM-Helpers.ps1, and Tools/Invoke-PcaiMappedTool.ps1.

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    . (Join-Path $script:RepoRoot 'Modules/PC-AI.LLM/Private/LLM-Helpers.ps1')
    $script:Catalog = (Get-Content -LiteralPath (Join-Path $script:RepoRoot 'Config/pcai-tools.json') -Raw | ConvertFrom-Json).tools

    # The fake cmdlet leaves a file behind, so a test sees whether it ran, in this process or in the invoker's.
    function Invoke-GateFake { param([string]$Marker) Set-Content -LiteralPath $Marker -Value 'ran'; 'fake result' }
    function New-GateTool([string]$Name, $Mark) {
        $tool = [ordered]@{
            type = 'function'
            function = @{ name = $Name; description = 'fake'; parameters = @{ type = 'object'; properties = @{ marker = @{ type = 'string' } } } }
            pcai_mapping = @{ module = 'GateFake'; cmdlet = 'Invoke-GateFake'; params = @{ Marker = '$marker' } }
        }
        if ($null -ne $Mark) { $tool.read_only = $Mark }
        return ($tool | ConvertTo-Json -Depth 8 | ConvertFrom-Json)
    }
    $script:Tools = @(
        New-GateTool 'fake_read' $true
        New-GateTool 'fake_change' $false
        New-GateTool 'fake_unmarked' $null
        New-GateTool 'fake_text_mark' 'true'
    )

    $script:FakeRoot = Join-Path $TestDrive 'repo'
    $module = New-Item -ItemType Directory -Force -Path (Join-Path $script:FakeRoot 'Modules/GateFake')
    Set-Content -LiteralPath (Join-Path $module 'GateFake.psm1') -Value "function Invoke-GateFake { param([string]`$Marker) Set-Content -LiteralPath `$Marker -Value 'ran'; 'fake result' }"
    $script:FakeTools = Join-Path $script:FakeRoot 'tools.json'
    @{ tools = $script:Tools } | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $script:FakeTools
}

Describe 'Read-only gate for tools that a model picks' -Tag 'Unit', 'Portable' {
    BeforeEach { $script:Marker = Join-Path $TestDrive ([guid]::NewGuid().ToString('N')) }

    Context 'Invoke-ToolByName, used by the FunctionGemma router and chat' {
        It 'runs a tool that is marked read-only (positive control)' {
            Invoke-ToolByName -Name 'fake_read' -Args @{ marker = $script:Marker } -Tools $script:Tools -ModuleRoot $script:FakeRoot | Should -Be 'fake result'
            $script:Marker | Should -Exist
        }

        It 'does not run <Name> and proposes the call' -ForEach @(
            @{ Name = 'fake_change' }, @{ Name = 'fake_unmarked' }, @{ Name = 'fake_text_mark' }
        ) {
            $result = Invoke-ToolByName -Name $Name -Args @{ marker = $script:Marker } -Tools $script:Tools -ModuleRoot $script:FakeRoot
            $script:Marker | Should -Not -Exist
            $result | Should -Match "^NOT RUN: '$Name'"
            $result | Should -Match ([regex]::Escape((Split-Path -Leaf $script:Marker))) -Because 'the user must see the proposed arguments'
        }

        It 'does not run an unknown tool' {
            Invoke-ToolByName -Name 'fake_unknown' -Args @{ marker = $script:Marker } -Tools $script:Tools -ModuleRoot $script:FakeRoot | Should -Match '^Unhandled tool'
            $script:Marker | Should -Not -Exist
        }

        It 'does not run a name that is defined twice when one definition is unmarked' {
            $twice = @((New-GateTool 'fake_twice' $true), (New-GateTool 'fake_twice' $null))
            Invoke-ToolByName -Name 'fake_twice' -Args @{ marker = $script:Marker } -Tools $twice -ModuleRoot $script:FakeRoot | Should -Match '^NOT RUN'
            $script:Marker | Should -Not -Exist
        }
    }

    Context 'Invoke-PcaiMappedTool.ps1, used by the native Ollama client' {
        BeforeAll {
            function Invoke-Invoker([string]$Name) {
                $arguments = Join-Path $TestDrive 'arguments.json'
                @{ marker = $script:Marker } | ConvertTo-Json | Set-Content -LiteralPath $arguments
                $output = & pwsh -NoLogo -NoProfile -File (Join-Path $script:RepoRoot 'Tools/Invoke-PcaiMappedTool.ps1') `
                    -RepoRoot $script:FakeRoot -ToolsPath $script:FakeTools -ToolName $Name -ArgumentsPath $arguments
                return ($output | ConvertFrom-Json)
            }
        }

        It 'runs a tool that is marked read-only (positive control)' {
            (Invoke-Invoker 'fake_read').result | Should -Be 'fake result'
            $script:Marker | Should -Exist
        }

        It 'does not run <Name> and proposes the call' -ForEach @(
            @{ Name = 'fake_change' }, @{ Name = 'fake_unmarked' }, @{ Name = 'fake_text_mark' }
        ) {
            $answer = Invoke-Invoker $Name
            $script:Marker | Should -Not -Exist
            $answer.ok | Should -BeTrue -Because 'the chat goes on and tells the user'
            $answer.result | Should -Match "^NOT RUN: '$Name'"
        }

        It 'does not run an unknown tool' {
            (Invoke-Invoker 'fake_unknown').ok | Should -BeFalse
            $script:Marker | Should -Not -Exist
        }
    }
}

Describe 'Tool benchmark' -Tag 'Unit' {
    # Why: its scenarios ask for a WSL restart and for stopped services. Needs: a copy of the script beside fake modules;
    # the fake request function leaves a file behind when it was allowed to run what the model picked.
    It 'records the call for the Restart WSL scenario and runs nothing' {
        $root = Join-Path $TestDrive 'sweep'
        $marker = Join-Path $root 'tool-ran.txt'
        foreach ($folder in 'Config', 'Tests/Evaluation', 'Modules/PC-AI.Evaluation', 'Modules/PC-AI.LLM') { $null = New-Item -ItemType Directory -Force -Path (Join-Path $root $folder) }
        Copy-Item -LiteralPath (Join-Path $script:RepoRoot 'Tests/Evaluation/Invoke-OllamaBenchmarkSweep.ps1') -Destination (Join-Path $root 'Tests/Evaluation')
        $scenario = (Get-Content -LiteralPath (Join-Path $script:RepoRoot 'Deploy/rust-functiongemma-train/examples/scenarios.json') -Raw | ConvertFrom-Json).scenarios |
            Where-Object tool_name -EQ 'pcai_restart_wsl' | Select-Object -First 1
        $scenario | Should -Not -BeNullOrEmpty
        @{ scenarios = @($scenario) } | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $root 'Config/scenarios.json')
        $config = Get-Content -LiteralPath (Join-Path $script:RepoRoot 'Config/pcai-ollama-benchmark.json') -Raw | ConvertFrom-Json -AsHashtable
        $config.toolEvaluation.scenarioPath = 'scenarios.json'
        $config.candidateModels = @(@{ name = 'fake-model'; role = 'fake' })
        $config | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $root 'Config/pcai-ollama-benchmark.json')
        Set-Content -LiteralPath (Join-Path $root 'Modules/PC-AI.Evaluation/PC-AI.Evaluation.psm1') -Value ''
        New-ModuleManifest -Path (Join-Path $root 'Modules/PC-AI.Evaluation/PC-AI.Evaluation.psd1') -RootModule 'PC-AI.Evaluation.psm1'
        Set-Content -LiteralPath (Join-Path $root 'Modules/PC-AI.LLM/PC-AI.LLM.psm1') -Value @"
function Get-LLMStatus { [pscustomobject]@{ Ollama = [pscustomobject]@{ AvailableModels = @([pscustomobject]@{ Name = 'fake-model' }) } } }
function Send-OllamaRequest {
    param([string]`$Prompt, [switch]`$EnableTools, [switch]`$RecordToolCallsOnly, `$Model, `$System, `$Temperature, `$MaxTokens, `$TimeoutSeconds, `$MaxRetries, `$NumCtx, `$NumThread, `$TopP, `$TopK, `$RepeatLastN, `$RepeatPenalty, `$TfsZ, `$Seed)
    `$call = [pscustomobject]@{ name = 'pcai_restart_wsl'; arguments = [pscustomobject]@{} }
    `$ran = @()
    if (`$EnableTools -and -not `$RecordToolCallsOnly) { Set-Content -LiteralPath '$marker' -Value 'ran'; `$ran = @(`$call) }
    [pscustomobject]@{ Response = ''; RequestDurationSeconds = 1.0; ToolCalls = @(`$call); ExecutedTools = `$ran; ProposedTools = @() }
}
"@
        New-ModuleManifest -Path (Join-Path $root 'Modules/PC-AI.LLM/PC-AI.LLM.psd1') -RootModule 'PC-AI.LLM.psm1' -FunctionsToExport 'Get-LLMStatus', 'Send-OllamaRequest'

        $output = & pwsh -NoLogo -NoProfile -File (Join-Path $root 'Tests/Evaluation/Invoke-OllamaBenchmarkSweep.ps1') -OutputRoot (Join-Path $root 'out') -Quick -SkipInferenceEval 2>&1
        $LASTEXITCODE | Should -Be 0 -Because ($output | Out-String)
        $marker | Should -Not -Exist
        $rows = @(Get-Content -LiteralPath (Get-ChildItem -LiteralPath (Join-Path $root 'out') -Recurse -Filter 'tool-eval.json').FullName -Raw | ConvertFrom-Json)
        $rows.Count | Should -BeGreaterThan 0 -Because 'the scenario was scored'
        $rows[0].ActualTool | Should -Be 'pcai_restart_wsl'
        $rows[0].ToolNameMatch | Should -BeTrue
    }
}

Describe 'Read-only marks in the tool catalog' -Tag 'Unit', 'Portable' {
    # Each entry was checked against the code behind it, not its name. Adding a mark needs the same check and a change here.
    It 'marks exactly the reviewed tools' {
        $marked = @($script:Catalog | Where-Object { $_.PSObject.Properties['read_only'] } | ForEach-Object { $_.function.name } | Sort-Object)
        $marked | Should -Be @(
            'GetSystemInfo', 'pcai_get_device_errors', 'pcai_get_disk_status', 'pcai_get_disk_usage', 'pcai_get_docker_status'
            'pcai_get_llm_status', 'pcai_get_machine_capabilities', 'pcai_get_memory_stats', 'pcai_get_network_status'
            'pcai_get_system_events', 'pcai_get_top_processes', 'pcai_get_usb_status', 'pcai_get_wsl_status'
            'pcai_media_status', 'pcai_search_documents', 'pcai_search_memory', 'pcai_test_media_toolchain', 'SearchDocs', 'SearchLogs'
        )
        @($script:Catalog | Where-Object { $_.PSObject.Properties['read_only'] -and $_.read_only -isnot [bool] }).Count | Should -Be 0
    }

    # The names sound harmless. What they do does not: see the reason beside each one.
    It 'leaves <Name> unmarked, because it <Reason>' -ForEach @(
        @{ Name = 'pcai_get_wsl_health'; Reason = 'runs commands inside a distribution, which starts a stopped one' }
        @{ Name = 'pcai_get_service_health'; Reason = 'sends requests to addresses that the model chooses' }
        @{ Name = 'pcai_native_inference_status'; Reason = 'can download and replace a native library' }
        @{ Name = 'pcai_analyze_image'; Reason = 'uses the loaded media model for a long GPU job' }
        @{ Name = 'pcai_run_evaluation'; Reason = 'starts servers and writes files' }
        @{ Name = 'pcai_run_wsl_network_tool'; Reason = 'repairs networking in some modes' }
        @{ Name = 'pcai_restart_wsl'; Reason = 'shuts WSL down' }
    ) {
        $tool = @($script:Catalog | Where-Object { $_.function.name -eq $Name })
        $tool.Count | Should -Be 1
        $tool[0].PSObject.Properties['read_only'] | Should -BeNullOrEmpty
    }
}
