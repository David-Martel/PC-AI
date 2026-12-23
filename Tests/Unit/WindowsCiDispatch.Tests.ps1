#Requires -Version 7.0

BeforeAll {
    <#
    .SYNOPSIS
        Lists the trigger-policy violations of a ci.yml text, so the same check runs on the real file and on mutations.
    #>
    function Get-WindowsCiTriggerViolation {
        param([Parameter(Mandatory)][string]$Text)

        $found = [System.Collections.Generic.List[string]]::new()
        $on = [regex]::Match($Text, '(?ms)^on:\r?\n(?<body>.*?)(?=^\S)').Groups['body'].Value
        $lists = @{}
        foreach ($event in 'pull_request', 'push') {
            $block = [regex]::Match($on, "(?m)^  ${event}:\r?\n(?<body>(?:^    [^\r\n]*\r?\n)+)").Groups['body'].Value
            if (-not $block) { $found.Add("$event trigger missing"); continue }
            if ($block -notmatch '(?m)^    branches: \[main\]\s*$') { $found.Add("$event must target main") }
            $lists[$event] = @([regex]::Matches($block, '(?m)^      - "(?<p>[^"]+)"\s*$') | ForEach-Object { $_.Groups['p'].Value })
            if ($lists[$event].Count -eq 0) { $found.Add("$event needs a paths list") }
        }
        if ($on -notmatch '(?m)^  workflow_dispatch:') { $found.Add('workflow_dispatch trigger missing') }
        if ($lists.Count -eq 2 -and (Compare-Object $lists['pull_request'] $lists['push'])) {
            $found.Add('pull_request and push path lists differ')
        }
        foreach ($required in '.github/workflows/ci.yml', 'Native/**', 'Modules/**', 'Tests/**') {
            if ($lists['pull_request'] -notcontains $required) { $found.Add("paths must include $required") }
        }
        if (@($lists['pull_request'] | Where-Object { $_ -like 'docs*' -or $_ -like '*.md' }).Count) {
            $found.Add('docs-only changes must not start the Windows suite')
        }
        $group = [regex]::Match($Text, '(?m)^  group: (?<name>[^\r\n]+)').Groups['name'].Value
        if ($group -notmatch 'github\.event\.pull_request\.number \|\| github\.sha') {
            $found.Add('concurrency must key PRs by number and pushes by commit')
        }
        $cancel = [regex]::Match($Text, '(?m)^  cancel-in-progress: (?<v>[^\r\n]+)').Groups['v'].Value
        if ($cancel -ne "`${{ github.event_name == 'pull_request' }}") {
            $found.Add('only superseded pull_request runs may be cancelled')
        }
        $jobs = [regex]::Matches($Text, '(?ms)^  (?<id>[a-z-]+):\r?\n    name: [^\r\n]+\r?\n(?<body>.*?)(?=^  [a-z-]+:\r?\n|\z)')
        if ($jobs.Count -le 1) { $found.Add('no jobs found; the check would pass vacuously') }
        $bodies = @{}
        foreach ($job in $jobs) {
            $bodies[$job.Groups['id'].Value] = $job.Groups['body'].Value
            if ($job.Groups['body'].Value -notmatch '(?m)^    timeout-minutes: [1-9]\d*\s*$') { $found.Add('a job has no time budget') }
        }
        # Protect the parallel start in ci.yml and keep both results blocking downstream.
        $inputs = [regex]::Match([string]$bodies['integration-tests'], '(?m)^    needs: \[([^\r\n]+)\]').Groups[1].Value -split ',\s*'
        foreach ($id in 'powershell-lint', 'powershell-test') {
            if (!$bodies[$id] -or $bodies[$id] -match '(?m)^    needs:') { $found.Add("$id must start independently") }
            if ($inputs -notcontains $id) { $found.Add("integration requires $id") }
            if (!$bodies['gate'] -or $bodies['gate'] -notmatch "(?m)^      - $id\s*$" -or
                !$bodies['gate'].Contains("needs.$id.result")) { $found.Add("gate requires $id") }
        }
        if ($inputs -notcontains 'build-llamacpp') { $found.Add('integration requires native build') }
        return , $found
    }
}

Describe 'Windows CI trigger policy' -Tag 'Unit', 'Portable' {
    BeforeAll {
        $script:workflow = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot '../../.github/workflows/ci.yml')
    }

    # Protects: the hosted Windows suite running on code pull requests and main pushes (owner direction 2026-12-15, "any
    # and all capable systems should be utilized for all possible CI/CD jobs"), which replaced the manual-only dispatch of
    # #489. It is not a required check; linux-ci.yml's ci-gate stays the merge gate.
    # Detects: a lost PR or push trigger, path lists that drift apart or start the suite on docs-only changes, a
    # concurrency group that cancels main push runs, or a job without a time budget.
    # Needs: the checked-in .github/workflows/ci.yml only; no GitHub token or runner access.
    It 'runs on code pull requests and main pushes, cancels only superseded PR runs, and bounds every job' {
        Get-WindowsCiTriggerViolation -Text $script:workflow | Should -BeNullOrEmpty
    }

    # Protects: the check above from passing vacuously. Detects: a matcher that misses one weakening of the policy.
    # Needs: the real ci.yml, mutated in memory.
    It 'flags <Name>' -ForEach @(
        @{ Name = 'a manual-only trigger'; From = '(?ms)^on:\r?\n.*?(?=^  workflow_dispatch:)'; To = "on:`n"; Needle = 'pull_request trigger missing' }
        @{ Name = 'a push list that drifts'; From = '(?m)^(  push:\r?\n    branches: \[main\]\r?\n    paths:\r?\n)      - "\.github/workflows/ci\.yml"\r?\n'; To = '$1'; Needle = 'path lists differ' }
        @{ Name = 'a docs path'; From = '(?m)^(  pull_request:\r?\n    branches: \[main\]\r?\n    paths:\r?\n)'; To = "`$1      - `"docs/**`"`n"; Needle = 'docs-only' }
        @{ Name = 'cancelling push runs'; From = "(?m)^  cancel-in-progress: [^\r\n]+"; To = '  cancel-in-progress: true'; Needle = 'only superseded' }
        @{ Name = 'one group for every push'; From = '(?m)^  group: [^\r\n]+'; To = '  group: windows-ci-${{ github.ref }}'; Needle = 'key PRs by number' }
        @{ Name = 'a job without a timeout'; From = '(?m)^    timeout-minutes: \d+\r?\n'; To = ''; Needle = 'time budget' }
        # Detect serial execution or lost build, lint and test dependencies using only the real workflow.
        @{ Name = 'serialized Pester'; From = '(?m)^    name: PowerShell Tests\r?\n'; To = "`$0    needs: powershell-lint`n"; Needle = 'powershell-test must start independently' }
        @{ Name = 'integration before lint'; From = '(?m)^    needs: \[build-llamacpp, powershell-lint,'; To = '    needs: [build-llamacpp,'; Needle = 'integration requires powershell-lint' }
        @{ Name = 'integration before build'; From = '(?m)^    needs: \[build-llamacpp, powershell-lint,'; To = '    needs: [powershell-lint,'; Needle = 'integration requires native build' }
        @{ Name = 'unexamined test result'; From = 'needs\.powershell-test\.result'; To = 'needs.powershell-lint.result'; Needle = 'gate requires powershell-test' }
    ) {
        $mutated = [regex]::new($From).Replace($script:workflow, $To, 1)
        $mutated | Should -Not -Be $script:workflow -Because 'the mutation must change the file'
        (Get-WindowsCiTriggerViolation -Text $mutated) -join "`n" | Should -Match ([regex]::Escape($Needle))
    }

    # Protects the selected revision's checkout from retaining credentials that can write back.
    # Detects workflow token expansion or checkout steps reverting to credential persistence.
    # Needs the checked-in .github/workflows/ci.yml, with no GitHub token or runner access.
    It 'grants only read access and uses credential-free checkouts' {
        $permissions = [regex]::Match($script:workflow, '(?ms)^permissions:\r?\n(?<body>.*?)(?=^\S)').Groups['body'].Value.Trim()
        $permissions | Should -Be 'contents: read'
        $checkouts = [regex]::Matches($script:workflow, '(?ms)^      - uses: actions/checkout@[^\r\n]+\r?\n(?<body>.*?)(?=^      - |^  [a-z-]+:\r?\n|\z)')
        $checkouts.Count | Should -BeGreaterThan 1
        foreach ($checkout in $checkouts) {
            $checkout.Groups['body'].Value | Should -Match '(?m)^          persist-credentials: false\s*$'
        }
    }
}
