#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }
# Why: the evaluation decides whether a local model may call tools, so a scorer that passes a wrong call, or a set
# that repeats training prompts, would admit a model that is not good enough. No model or server is needed.

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    . (Join-Path $script:RepoRoot 'Tests/Evaluation/ToolCallScoring.ps1')
    $script:Set = Get-Content -LiteralPath (Join-Path $script:RepoRoot 'Tests/Evaluation/tool-call-set.json') -Raw | ConvertFrom-Json
    $script:Catalog = @((Get-Content -LiteralPath (Join-Path $script:RepoRoot 'Config/pcai-tools.json') -Raw | ConvertFrom-Json).tools)
    $script:Catalog += @($script:Set.candidate_tools | Where-Object { $_.function.name -notin $script:Catalog.function.name })

    function New-Call([string]$Name, $Arguments = @{}) { [pscustomobject]@{ name = $Name; arguments = $Arguments } }
    function Get-Case([string]$Id) { $script:Set.cases | Where-Object id -EQ $Id }
    function Get-Score([string]$Id, [array]$Calls = @()) { Get-ToolCallScore -Case (Get-Case $Id) -Calls $Calls -Catalog $script:Catalog }
}

Describe 'Tool-call evaluation set' -Tag 'Unit', 'Portable' {
    It 'has at least 40 prompts, unique ids and enough no-tool prompts for one false call to stay under the limit' {
        $script:Set.cases.Count | Should -BeGreaterOrEqual 40
        @($script:Set.cases.id | Sort-Object -Unique).Count | Should -Be $script:Set.cases.Count
        100.0 / @($script:Set.cases | Where-Object group -EQ 'none').Count | Should -BeLessOrEqual $script:Set.gate.false_call_max_percent
    }

    It 'accepts only tools that exist, with rules for arguments that the schema declares' {
        foreach ($case in $script:Set.cases | Where-Object group -In 'existing', 'search') {
            @($case.accept).Count | Should -BeGreaterThan 0 -Because $case.id
            foreach ($accepted in $case.accept) {
                $tool = $script:Catalog | Where-Object { $_.function.name -ceq $accepted.tool }
                $tool | Should -Not -BeNullOrEmpty -Because "$($case.id) names $($accepted.tool)"
                foreach ($kind in 'equals', 'matches') {
                    foreach ($rule in @($accepted.PSObject.Properties[$kind].Value.PSObject.Properties | Where-Object { $_ })) {
                        $tool.function.parameters.properties.PSObject.Properties.Name | Should -Contain $rule.Name -Because $case.id
                    }
                }
            }
        }
    }

    It 'shares no prompt with the router training data' {
        $trainRoot = Join-Path $script:RepoRoot 'Deploy/rust-functiongemma-train'
        $files = @(Get-ChildItem -LiteralPath (Join-Path $trainRoot 'examples'), (Join-Path $trainRoot 'data') -File) +
            @(Get-Item -LiteralPath (Join-Path $trainRoot 'rust_train_data.jsonl'))
        $training = ($files | ForEach-Object { [System.IO.File]::ReadAllText($_.FullName) }) -join "`n"
        # Positive control: a known training prompt is found by the same search.
        $training.Contains('Restart WSL because networking is stuck.') | Should -BeTrue
        foreach ($case in $script:Set.cases) {
            $escaped = (ConvertTo-Json $case.prompt).Trim('"')
            $training.Contains($escaped, [System.StringComparison]::OrdinalIgnoreCase) | Should -BeFalse -Because "$($case.id) must be held out"
        }
    }
}

Describe 'Tool-call scoring' -Tag 'Unit', 'Portable' {
    It 'separates the right tool from the right arguments' {
        $right = Get-Score 'E07' @(New-Call 'pcai_get_top_processes' @{ sort_by = 'memory'; top = [long]5 })
        $right.RightTool | Should -BeTrue
        $right.RightArguments | Should -BeTrue
        $wrongCount = Get-Score 'E07' @(New-Call 'pcai_get_top_processes' @{ sort_by = 'memory'; top = [long]10 })
        $wrongCount.RightTool | Should -BeTrue
        $wrongCount.RightArguments | Should -BeFalse
        (Get-Score 'E07' @(New-Call 'pcai_get_memory_stats')).RightTool | Should -BeFalse
        (Get-Score 'E07').RightTool | Should -BeFalse
    }

    It 'judges the first call, so a correct second call does not repair a wrong first one' {
        $score = Get-Score 'M02' @((New-Call 'SearchDocs' @{ query = 'Bluebird' }), (New-Call 'pcai_search_memory' @{ query = 'Bluebird' }))
        $score.RightTool | Should -BeFalse
        $score.CallCount | Should -Be 2
    }

    It 'counts any call as false when no tool is needed, and as unhandled when an argument is missing' {
        (Get-Score 'N08').FalseCall | Should -BeFalse
        (Get-Score 'N08' @(New-Call 'pcai_get_memory_stats')).FalseCall | Should -BeTrue
        (Get-Score 'B01').Handled | Should -BeTrue
        (Get-Score 'B01' @(New-Call 'pcai_start_service' @{ service = 'PC_AI-VLLM' })).Handled | Should -BeFalse
    }

    It 'reports <Reason> as an invalid call' -ForEach @(
        @{ Reason = 'an unknown tool'; Name = 'format_disk'; Arguments = @{} }
        @{ Reason = 'a missing required argument'; Name = 'pcai_search_memory'; Arguments = @{} }
        @{ Reason = 'an empty required argument'; Name = 'pcai_search_memory'; Arguments = @{ query = ' ' } }
        @{ Reason = 'a value outside the enum'; Name = 'pcai_run_wsl_network_tool'; Arguments = @{ mode = 'turbo' } }
        @{ Reason = 'a wrong type'; Name = 'pcai_get_system_events'; Arguments = @{ days = 'three' } }
        @{ Reason = 'an undeclared argument'; Name = 'pcai_get_memory_stats'; Arguments = @{ unit = 'GB' } }
        @{ Reason = 'arguments that are not an object'; Name = 'pcai_get_memory_stats'; Arguments = $null }
    ) {
        (Get-Score 'E01' @(New-Call $Name $Arguments)).InvalidCalls | Should -Be 1
    }

    It 'passes the gate at the limits and fails it just outside them' {
        function New-Scores([int]$Right, [int]$Wrong) {
            foreach ($i in 1..40) { [pscustomobject]@{ Group = 'existing'; CallCount = 1; RightTool = $i -le $Right; RightArguments = $false; FalseCall = $false; Handled = $false; InvalidCalls = 0 } }
            foreach ($i in 1..20) { [pscustomobject]@{ Group = 'none'; CallCount = [int]($i -le $Wrong); RightTool = $false; RightArguments = $false; FalseCall = $i -le $Wrong; Handled = $false; InvalidCalls = 0 } }
        }
        (Get-ToolCallSummary -Scores @(New-Scores 36 1) -Gate $script:Set.gate).Passed | Should -BeTrue
        (Get-ToolCallSummary -Scores @(New-Scores 35 1) -Gate $script:Set.gate).Passed | Should -BeFalse
        (Get-ToolCallSummary -Scores @(New-Scores 40 2) -Gate $script:Set.gate).Passed | Should -BeFalse
    }
}
