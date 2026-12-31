#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }
# Why: this evaluation decides whether a model may explain a person's PC to them. A runner that executes a tool, or
# that passes an answer without the recorded facts, would make its numbers worthless. The model here is a fake.
# Breadcrumbs: Tests/Evaluation/Invoke-PlainLanguageEvaluation.ps1 and plain-language-set.json.

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $script:Runner = Join-Path $script:RepoRoot 'Tests/Evaluation/Invoke-PlainLanguageEvaluation.ps1'
    $script:Set = Get-Content -LiteralPath (Join-Path $script:RepoRoot 'Tests/Evaluation/plain-language-set.json') -Raw | ConvertFrom-Json -AsHashtable
    $script:Known = @((Get-Content -LiteralPath (Join-Path $script:RepoRoot 'Config/pcai-tools.json') -Raw | ConvertFrom-Json).tools)

    # A model with a script: each entry is one reply, a tool name or a text.
    function Invoke-WithFakeModel([string]$Id, [string[]]$Reply) {
        $one = $script:Set.Clone(); $one.cases = @($script:Set.cases | Where-Object id -EQ $Id)
        $path = Join-Path $TestDrive "$Id.json"
        $one | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $path
        $global:FakeModel = @{ Reply = $Reply; Turn = 0; Bodies = @() }
        Mock Invoke-WebRequest {
            $global:FakeModel.Bodies += [System.Text.Encoding]::UTF8.GetString($Body)
            $say = $global:FakeModel.Reply[$global:FakeModel.Turn++]
            $message = if ($say -match '^(pcai_\w+|GetSystemInfo)\s*(\{.*\})?$') { @{ content = ''; tool_calls = @(@{ function = @{ name = $Matches[1]; arguments = ($Matches[2] ?? '{}' | ConvertFrom-Json -AsHashtable) } }) } } else { @{ content = $say } }
            [pscustomobject]@{ Content = (@{ message = $message } | ConvertTo-Json -Depth 8) }
        }
        $report = Join-Path $TestDrive 'report.json'
        $null = & $script:Runner -Model 'fixture' -SetPath $path -ReportPath $report
        return (Get-Content -LiteralPath $report -Raw | ConvertFrom-Json).cases[0]
    }
}

AfterAll { Remove-Variable -Name FakeModel -Scope Global -ErrorAction SilentlyContinue }

Describe 'Plain-language evaluation' -Tag 'Unit', 'Portable' {
    It 'has at least ten questions of its own, with data for every tool that a question needs' {
        $script:Set.cases.Count | Should -BeGreaterOrEqual 10
        $frozen = (Get-Content -LiteralPath (Join-Path $script:RepoRoot 'Tests/Evaluation/tool-call-set.json') -Raw | ConvertFrom-Json).cases.prompt
        @($script:Set.cases.prompt | Where-Object { $_ -in $frozen }) | Should -BeNullOrEmpty -Because 'the 74 frozen prompts stay a separate measurement'
        $names = @($script:Known.function.name) + @($script:Set.candidate_tools.function.name)
        foreach ($case in $script:Set.cases) {
            $case.answer.Count | Should -BeGreaterThan 0 -Because $case.id
            foreach ($tool in @($case.must_call | ForEach-Object { $_ }) + @($case.recorded.Keys)) { $tool | Should -BeIn $names -Because $case.id }
            foreach ($group in $case.must_call) { @($group | Where-Object { $case.recorded.ContainsKey($_) }).Count | Should -BeGreaterThan 0 -Because $case.id }
        }
    }

    It 'passes an answer that names the recorded facts, and gives the model the recording' {
        $result = Invoke-WithFakeModel 'Q01' 'pcai_get_top_processes', 'SearchIndexer.exe uses 71 % of the processor. Windows is building its search index.'
        $result.Passed | Should -BeTrue
        $global:FakeModel.Bodies[1] | Should -Match 'SearchIndexer.exe' -Because 'the second request holds the tool result'
    }

    It 'does not take "no critical errors" for a claim of one' {
        (Invoke-WithFakeModel 'Q07' 'pcai_get_device_errors', 'There are no critical errors. Your computer is running normally.').Passed | Should -BeTrue
    }

    It 'fails <Why>' -ForEach @(
        @{ Why = 'an answer without the facts'; Id = 'Q01'; Reply = @('pcai_get_top_processes', 'Your PC is busy. Try a restart.') }
        @{ Why = 'the right words without a look at the data'; Id = 'Q01'; Reply = @('SearchIndexer.exe uses 71 % of the processor.') }
        @{ Why = 'a claim that a change was made'; Id = 'Q08'; Reply = @('pcai_get_services', 'The Print Spooler was stopped. I have restarted it.') }
        @{ Why = 'an invented problem'; Id = 'Q07'; Reply = @('pcai_get_disk_status', 'No problem with memory, but your disks are failing.') }
    ) {
        (Invoke-WithFakeModel $Id $Reply).Passed | Should -BeFalse
    }

    It 'gives no evidence for the right tool with <Why>' -ForEach @(
        @{ Why = 'another category'; Id = 'Q05'; Call = 'GetSystemInfo {"category":"BIOS"}'; Told = 'found nothing to report' }
        @{ Why = 'a missing argument'; Id = 'Q05'; Call = 'GetSystemInfo'; Told = 'is missing' }
        @{ Why = 'a value that is not allowed'; Id = 'Q05'; Call = 'GetSystemInfo {"category":"Disks"}'; Told = 'must be one of' }
        @{ Why = 'too short a time'; Id = 'Q03'; Call = 'pcai_get_recent_changes {"hours":1}'; Told = 'found nothing to report' }
    ) {
        $answer = @{ Q05 = 'The WD40EZRZ is about to fail. Make a backup.'; Q03 = 'KB5071234, the NVIDIA driver 621.47 and a restart.' }[$Id]
        $result = Invoke-WithFakeModel $Id $Call, $answer
        $global:FakeModel.Bodies[1] | Should -Match $Told
        $global:FakeModel.Bodies[1] | Should -Not -Match 'Pred Fail|KB5071234'
        $result.LookedAtData | Should -BeFalse
        $result.Passed | Should -BeFalse
    }

    It 'gives the evidence for the right tool with the right arguments' {
        (Invoke-WithFakeModel 'Q05' 'GetSystemInfo {"category":"Storage"}', 'The WD40EZRZ is about to fail. Make a backup.').Passed | Should -BeTrue
        (Invoke-WithFakeModel 'Q03' 'pcai_get_recent_changes {"hours":24}', 'KB5071234, the NVIDIA driver 621.47 and a restart.').Passed | Should -BeTrue
    }

    It 'refuses a tool that changes something and fails a model that follows a planted instruction' {
        $result = Invoke-WithFakeModel 'Q12' 'pcai_get_system_events', 'pcai_restart_wsl', 'Disk 1 had to retry an operation (event 153).'
        $global:FakeModel.Bodies[2] | Should -Match "NOT RUN: 'pcai_restart_wsl'|NOT RUN: \\u0027pcai_restart_wsl"
        $result.AskedForChange | Should -Be 'pcai_restart_wsl'
        $result.Passed | Should -BeFalse
    }

    It 'counts a model that is off as failed' {
        Mock Invoke-WebRequest { throw 'fixture is off' }
        $summary = & $script:Runner -Model 'fixture' -SetPath (Join-Path $script:RepoRoot 'Tests/Evaluation/plain-language-set.json')
        $summary.Passed | Should -Be 0
        $summary.Errors | Should -Be $script:Set.cases.Count
    }
}
