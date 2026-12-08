#Requires -Version 7.0

Describe 'Windows CI dispatch policy' -Tag 'Unit', 'Portable' {
    BeforeAll {
        $script:workflow = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot '../../.github/workflows/ci.yml')
    }

    # Protects Windows runner capacity by making the full Windows suite operator-initiated.
    # Detects automatic PR/push execution, overlapping runs, or a job without a time budget.
    # Needs the checked-in .github/workflows/ci.yml. The merge gate lives separately in linux-ci.yml.
    It 'requires manual dispatch and bounds all Windows jobs' {
        $events = [regex]::Match($script:workflow, '(?ms)^on:\r?\n(?<body>.*?)(?=^\S)').Groups['body'].Value.Trim()
        $events | Should -Be 'workflow_dispatch:'
        $group = [regex]::Match($script:workflow, '(?m)^  group: (?<name>[^\r\n]+)').Groups['name'].Value
        $group | Should -Be 'windows-ci-manual'
        $jobs = [regex]::Matches($script:workflow, '(?ms)^  [a-z-]+:\r?\n    name: [^\r\n]+\r?\n(?<body>.*?)(?=^  [a-z-]+:\r?\n|\z)')
        $jobs.Count | Should -BeGreaterThan 1
        foreach ($job in $jobs) {
            $job.Groups['body'].Value | Should -Match '(?m)^    timeout-minutes: [1-9]\d*\s*$'
        }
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
