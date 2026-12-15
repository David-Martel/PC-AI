#Requires -Version 7.0

BeforeDiscovery {
    $workflowDir = Join-Path $PSScriptRoot '../../.github/workflows'
    $workflowFiles = @(
        Get-ChildItem -LiteralPath $workflowDir -File |
            Where-Object { $_.Extension -in '.yml', '.yaml' } |
            Sort-Object Name
    )
    $script:PullRequestWorkflows = @(
        foreach ($file in $workflowFiles) {
            $text = Get-Content -LiteralPath $file.FullName -Raw
            $on = [regex]::Match($text, '(?ms)^on:\s*\r?\n(?<body>.*?)(?=^\S|\z)').Groups['body'].Value
            $isPr = ($on -match '(?m)^  pull_request(_target)?:') -or
                ($text -match '(?m)^on:[ \t]*(?:\[[^\]]*\bpull_request(?:_target)?\b[^\]]*\]|pull_request(?:_target)?[ \t]*(?:#[^\r\n]*)?)\r?$')
            if ($isPr) {
                @{ Name = $file.Name; Text = $text }
            }
        }
    )
}

BeforeAll {
    <#
    .SYNOPSIS
        Evaluates whether a GitHub Actions workflow enforces PR-safe concurrency cancellation.
    #>
    function Test-WorkflowConcurrencyPolicy {
        param(
            [Parameter(Mandatory)]
            [string]$Name,
            [Parameter(Mandatory)]
            [string]$Text,
            [string[]]$AllowUnconditionalCancelOnMixedPush = @()
        )

        $reasons = [System.Collections.Generic.List[string]]::new()
        $on = [regex]::Match($Text, '(?ms)^on:\s*\r?\n(?<body>.*?)(?=^\S|\z)').Groups['body'].Value
        $declaredPrEvents = [System.Collections.Generic.List[string]]::new()
        foreach ($evt in @('pull_request', 'pull_request_target')) {
            $escapedEvt = [regex]::Escape($evt)
            $inBlock = $on -match "(?m)^  ${escapedEvt}:"
            $inInline = $Text -match "(?m)^on:[ \t]*(?:\[[^\]]*\b${escapedEvt}\b[^\]]*\]|${escapedEvt}[ \t]*(?:#[^\r\n]*)?)\r?$"
            if ($inBlock -or $inInline) {
                $declaredPrEvents.Add($evt)
            }
        }
        $hasPullRequest = $declaredPrEvents.Count -gt 0
        $hasPush = ($on -match '(?m)^  push:') -or
            ($Text -match '(?m)^on:[ \t]*(?:\[[^\]]*\bpush\b[^\]]*\]|push[ \t]*(?:#[^\r\n]*)?)\r?$')

        if (-not $hasPullRequest) {
            return [PSCustomObject]@{
                Compliant         = $true
                Reasons           = @()
                HasPullRequest    = $false
                HasPush           = $hasPush
                PullRequestEvents = @()
            }
        }

        $block = [regex]::Match($Text, '(?ms)^concurrency:\s*\r?\n(?<body>(?:^  .*\r?\n?)+)').Groups['body'].Value
        if ([string]::IsNullOrWhiteSpace($block)) {
            $reasons.Add("$Name runs on $($declaredPrEvents -join '/') and needs a top-level concurrency group")
        } else {
            $groupMatch = [regex]::Match($block, '(?m)^  group:[ \t]+(?<val>[^\r\n]+)\r?$')
            $groupVal = if ($groupMatch.Success) { $groupMatch.Groups['val'].Value.Trim() } else { '' }
            if ([string]::IsNullOrWhiteSpace($groupVal) -or $groupVal -in @('""', "''")) {
                $reasons.Add("$Name concurrency block needs a non-empty group")
            }

            $cancelMatch = [regex]::Match($block, '(?m)^  cancel-in-progress:[ \t]+(?<val>[^\r\n]+)\r?$')
            if (-not $cancelMatch.Success) {
                $reasons.Add("$Name concurrency block needs cancel-in-progress")
            } else {
                $val = $cancelMatch.Groups['val'].Value.Trim()
                $prConditionalMatch = [regex]::Match(
                    $val,
                    '^\$\{\{\s*(?<expr>github\.event_name\s*==\s*''pull_request(?:_target)?''(?:\s*\|\|\s*github\.event_name\s*==\s*''pull_request(?:_target)?'')*)\s*\}\}$'
                )
                if ($prConditionalMatch.Success) {
                    $coveredPrEvents = @(
                        [regex]::Matches($prConditionalMatch.Groups['expr'].Value, 'github\.event_name\s*==\s*''(?<evt>pull_request(?:_target)?)''') |
                            ForEach-Object { $_.Groups['evt'].Value } |
                            Select-Object -Unique
                    )
                    $missingPrEvents = @($declaredPrEvents | Where-Object { $_ -notin $coveredPrEvents })
                    if ($missingPrEvents.Count -gt 0) {
                        $reasons.Add("$Name concurrency cancel-in-progress ($val) does not cover declared PR trigger(s): $($missingPrEvents -join ', ')")
                    }
                } elseif ($val -eq 'true') {
                    if ($hasPush -and ($Name -notin $AllowUnconditionalCancelOnMixedPush)) {
                        $reasons.Add("$Name triggers on both $($declaredPrEvents -join '/') and push and must not unconditionally cancel push runs")
                    }
                } else {
                    $reasons.Add("$Name concurrency block must cancel superseded pull_request runs (found cancel-in-progress: $val)")
                }
            }
        }

        return [PSCustomObject]@{
            Compliant         = ($reasons.Count -eq 0)
            Reasons           = @($reasons)
            HasPullRequest    = $hasPullRequest
            HasPush           = $hasPush
            PullRequestEvents = @($declaredPrEvents)
        }
    }
}

Describe 'Pull-request workflows cancel superseded runs' -Tag 'Unit', 'Portable' {
    # Protects: A rebased or re-pushed pull request (Dependabot rebases its branches on every main change) cancels
    # the run it superseded instead of letting both occupy the self-hosted pc-ai runners, while mixed push+PR
    # workflows avoid cancelling main push runs. linux-ci.yml was exempt until 2026-12-14: each merge cancelled the
    # previous main commit's run, its `if: always()` ci-gate reported the cancelled jobs as a failure, and the merge
    # autopilot's main breaker then held every PC-AI merge for the next commit's 40+ minute run (red on eda61bf1,
    # c52a52e8 and dc00c780, none of which failed a test).
    # Detects: A pull_request/pull_request_target workflow with no top-level concurrency group, an empty group,
    # cancel-in-progress: false, a cancel-in-progress expression that omits one of the workflow's declared PR triggers,
    # unconditional cancel-in-progress: true on a new mixed PR+push workflow, or this guard falling out of
    # Tests/linux-ci-pester.txt.
    # Needs: PowerShell 7 and Pester 5+; reads the workflow files and Tests/linux-ci-pester.txt only.
    # Breadcrumb: .github/workflows/*.yml (the ci.yml and rust-guidelines.yml groups are the convention).
    It 'is registered in Tests/linux-ci-pester.txt so linux-ci.yml enforces it on every PR' {
        $listPath = Join-Path $PSScriptRoot '../linux-ci-pester.txt'
        $entries = @(
            Get-Content -LiteralPath $listPath |
                ForEach-Object { $_.Trim() } |
                Where-Object { $_ -and -not $_.StartsWith('#') }
        )
        $entries | Should -Contain 'WorkflowConcurrency.Tests.ps1' -Because 'linux-ci.yml is the merge gate, and its pester-lint only runs files listed in Tests/linux-ci-pester.txt'
    }

    It 'keys linux-ci.yml push runs by commit so a merge never cancels the previous main commit''s gate' {
        # Protects: the merge autopilot judges main by the newest commit whose required checks completed. A push run
        # grouped by ref is cancelled (or, while queued, replaced) by the next merge, so that commit's ci-gate fails
        # without any test failing and the breaker holds every merge.
        # Detects: a linux-ci.yml or gitops-contracts.yml concurrency group that falls back to github.ref.
        foreach ($name in 'linux-ci.yml', 'gitops-contracts.yml') {
            $text = Get-Content -LiteralPath (Join-Path $PSScriptRoot "../../.github/workflows/$name") -Raw
            $group = [regex]::Match($text, '(?m)^  group:[ \t]+(?<val>[^\r\n]+)').Groups['val'].Value
            $group | Should -Match 'github\.sha' -Because "$name must give each main commit its own concurrency group"
            $group | Should -Not -Match 'github\.ref\b' -Because "$name grouped by ref lets the next merge cancel this commit's run"
        }
    }

    It 'discovers pull_request workflows so the check cannot pass vacuously' -ForEach @(@{ Count = $script:PullRequestWorkflows.Count }) {
        $Count | Should -BeGreaterThan 0 -Because '.github/workflows must yield at least one pull_request workflow'
    }

    It '<Name> has a concurrency group that cancels superseded pull-request runs' -ForEach $script:PullRequestWorkflows {
        $result = Test-WorkflowConcurrencyPolicy -Name $Name -Text $Text
        $result.Compliant | Should -BeTrue -Because ($result.Reasons -join '; ')
    }

    Context 'Positive controls for concurrency policy checks' {
        It 'rejects a pull_request workflow missing a concurrency block' {
            $yaml = @"
name: Missing Concurrency
on:
  pull_request:
    branches: [main]
jobs:
  check:
    runs-on: ubuntu-latest
    steps: []
"@
            $result = Test-WorkflowConcurrencyPolicy -Name 'synthetic-missing.yml' -Text $yaml
            $result.Compliant | Should -BeFalse
            ($result.Reasons -join '; ') | Should -Match 'needs a top-level concurrency group'
        }

        It 'rejects a pull_request workflow with an empty concurrency group' {
            $yaml = @"
name: Empty Group
on:
  pull_request:
    branches: [main]
concurrency:
  group:
  cancel-in-progress: true
jobs:
  check:
    runs-on: ubuntu-latest
    steps: []
"@
            $result = Test-WorkflowConcurrencyPolicy -Name 'synthetic-empty-group.yml' -Text $yaml
            $result.Compliant | Should -BeFalse
            ($result.Reasons -join '; ') | Should -Match 'non-empty group'
        }

        It 'rejects a pull_request workflow with cancel-in-progress: false' {
            $yaml = @"
name: Never Cancels
on:
  pull_request:
    branches: [main]
concurrency:
  group: never-cancels-`${{ github.ref }}
  cancel-in-progress: false
jobs:
  check:
    runs-on: ubuntu-latest
    steps: []
"@
            $result = Test-WorkflowConcurrencyPolicy -Name 'synthetic-false.yml' -Text $yaml
            $result.Compliant | Should -BeFalse
            ($result.Reasons -join '; ') | Should -Match 'must cancel superseded pull_request runs'
        }

        It 'rejects a mixed pull_request and push workflow with unconditional cancel-in-progress: true' {
            $yaml = @"
name: Mixed Push Unconditional Cancel
on:
  pull_request:
    branches: [main]
  push:
    branches: [main]
concurrency:
  group: mixed-`${{ github.ref }}
  cancel-in-progress: true
jobs:
  check:
    runs-on: ubuntu-latest
    steps: []
"@
            $result = Test-WorkflowConcurrencyPolicy -Name 'synthetic-mixed.yml' -Text $yaml
            $result.Compliant | Should -BeFalse
            ($result.Reasons -join '; ') | Should -Match 'must not unconditionally cancel push runs'
        }

        It 'accepts a mixed pull_request and push workflow with PR-scoped cancel-in-progress' {
            $yaml = @"
name: Mixed Push PR Scoped Cancel
on:
  pull_request:
    branches: [main]
  push:
    branches: [main]
concurrency:
  group: mixed-`${{ github.ref }}
  cancel-in-progress: `${{ github.event_name == 'pull_request' }}
jobs:
  check:
    runs-on: ubuntu-latest
    steps: []
"@
            $result = Test-WorkflowConcurrencyPolicy -Name 'synthetic-mixed-ok.yml' -Text $yaml
            $result.Compliant | Should -BeTrue -Because ($result.Reasons -join '; ')
        }

        It 'accepts a pull_request-only workflow with cancel-in-progress: true' {
            $yaml = @"
name: PR Only Cancel
on:
  pull_request:
    branches: [main]
concurrency:
  group: pr-only-`${{ github.ref }}
  cancel-in-progress: true
jobs:
  check:
    runs-on: ubuntu-latest
    steps: []
"@
            $result = Test-WorkflowConcurrencyPolicy -Name 'synthetic-pr-only.yml' -Text $yaml
            $result.Compliant | Should -BeTrue -Because ($result.Reasons -join '; ')
        }

        It 'rejects a pull_request workflow when cancel-in-progress only checks pull_request_target' {
            $yaml = @"
name: Mismatched PR Target Condition
on:
  pull_request:
    branches: [main]
  push:
    branches: [main]
concurrency:
  group: mismatch-pr-`${{ github.ref }}
  cancel-in-progress: `${{ github.event_name == 'pull_request_target' }}
jobs:
  check:
    runs-on: ubuntu-latest
    steps: []
"@
            $result = Test-WorkflowConcurrencyPolicy -Name 'synthetic-mismatch-pr.yml' -Text $yaml
            $result.Compliant | Should -BeFalse
            ($result.Reasons -join '; ') | Should -Match 'does not cover declared PR trigger.*pull_request'
        }

        It 'rejects a pull_request_target workflow when cancel-in-progress only checks pull_request' {
            $yaml = @"
name: Mismatched PR Condition
on:
  pull_request_target:
    branches: [main]
concurrency:
  group: mismatch-pr-target-`${{ github.ref }}
  cancel-in-progress: `${{ github.event_name == 'pull_request' }}
jobs:
  check:
    runs-on: ubuntu-latest
    steps: []
"@
            $result = Test-WorkflowConcurrencyPolicy -Name 'synthetic-mismatch-pr-target.yml' -Text $yaml
            $result.Compliant | Should -BeFalse
            ($result.Reasons -join '; ') | Should -Match 'does not cover declared PR trigger.*pull_request_target'
        }

        It 'rejects a workflow with both pull_request and pull_request_target when cancel-in-progress only covers one' -ForEach @(
            @{ Expr = "`${{ github.event_name == 'pull_request' }}"; Missing = 'pull_request_target' }
            @{ Expr = "`${{ github.event_name == 'pull_request_target' }}"; Missing = 'pull_request' }
            @{ Expr = "`${{ github.event_name == 'pull_request' || github.event_name == 'pull_request' }}"; Missing = 'pull_request_target' }
        ) {
            $yaml = @"
name: Both PR Events Partial Cancel
on:
  pull_request:
    branches: [main]
  pull_request_target:
    branches: [main]
concurrency:
  group: both-pr-`${{ github.ref }}
  cancel-in-progress: $Expr
jobs:
  check:
    runs-on: ubuntu-latest
    steps: []
"@
            $result = Test-WorkflowConcurrencyPolicy -Name 'synthetic-both-partial.yml' -Text $yaml
            $result.Compliant | Should -BeFalse
            ($result.Reasons -join '; ') | Should -Match "does not cover declared PR trigger.*$Missing"
        }

        It 'accepts a pull_request_target-only workflow when cancel-in-progress checks pull_request_target' {
            $yaml = @"
name: PR Target Matched Cancel
on:
  pull_request_target:
    branches: [main]
  push:
    branches: [main]
concurrency:
  group: pr-target-ok-`${{ github.ref }}
  cancel-in-progress: `${{ github.event_name == 'pull_request_target' }}
jobs:
  check:
    runs-on: ubuntu-latest
    steps: []
"@
            $result = Test-WorkflowConcurrencyPolicy -Name 'synthetic-pr-target-ok.yml' -Text $yaml
            $result.Compliant | Should -BeTrue -Because ($result.Reasons -join '; ')
        }

        It 'accepts a workflow with both pull_request and pull_request_target when cancel-in-progress checks both' {
            $yaml = @"
name: Both PR Events Matched Cancel
on: [pull_request, pull_request_target, push]
concurrency:
  group: both-pr-ok-`${{ github.ref }}
  cancel-in-progress: `${{ github.event_name == 'pull_request' || github.event_name == 'pull_request_target' }}
jobs:
  check:
    runs-on: ubuntu-latest
    steps: []
"@
            $result = Test-WorkflowConcurrencyPolicy -Name 'synthetic-both-ok.yml' -Text $yaml
            $result.Compliant | Should -BeTrue -Because ($result.Reasons -join '; ')
        }
    }
}
