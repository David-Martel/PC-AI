#Requires -Version 7.0
# Why this file exists: `ci-gate` in .github/workflows/linux-ci.yml is the single required check for the Linux CI
# workflow, and the merge autopilot waits on it. It runs on a hosted runner, which is safe only while it executes no
# repository code. These tests keep that property and keep the gate covering every other job.
# See CI-CD-GUIDE.md ("Linux self-hosted gate") and the comment above the job.

BeforeAll {
    $script:WorkflowText = Get-Content -LiteralPath (Join-Path $PSScriptRoot '../../.github/workflows/linux-ci.yml') -Raw
    $jobsText = [regex]::Match($script:WorkflowText, '(?ms)^jobs:\r?\n(?<body>.*)\z').Groups['body'].Value
    $script:JobNames = @([regex]::Matches($jobsText, '(?m)^  (?<name>[A-Za-z0-9_-]+):\s*$') | ForEach-Object { $_.Groups['name'].Value })
    $script:GateText = [regex]::Match($jobsText, '(?ms)^  ci-gate:\s*\r?\n(?<body>.*?)(?=^  [A-Za-z0-9_-]+:\s*$|\z)').Groups['body'].Value
}

Describe 'Linux CI aggregate gate' -Tag 'Unit', 'Portable' {
    # Protects: the gate's hosted runner never executes repository code or sees a secret.
    # Detects: a checkout, an action (`uses:`), a local script or a secret reference added to ci-gate. Any of these
    # would run pull-request code or credentials outside the trust boundary the self-hosted jobs keep.
    # Needs: the workflow text only. Breadcrumb: .github/workflows/linux-ci.yml job ci-gate.
    It 'runs on a hosted runner with no checkout, action, local script or secret' {
        $script:GateText | Should -Not -BeNullOrEmpty
        $script:GateText | Should -Match '(?m)^    runs-on: ubuntu-latest\s*$'
        $script:GateText | Should -Not -Match '(?m)^\s*-?\s*uses:'
        $script:GateText | Should -Not -Match 'secrets\.'
        $script:GateText | Should -Not -Match '\./|\.ps1|\.sh\b'
    }

    # Protects: one required check covers the whole workflow.
    # Detects: a job added to the workflow but not to ci-gate's needs, which would let it fail, be cancelled or be
    # skipped while the required check still passes.
    # Needs: the workflow text only. Breadcrumb: .github/workflows/linux-ci.yml job ci-gate `needs`.
    It 'needs every other job in the workflow' {
        $needsLine = [regex]::Match($script:GateText, '(?m)^    needs: \[(?<list>[^\]]*)\]').Groups['list'].Value
        $needs = @($needsLine -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
        $others = @($script:JobNames | Where-Object { $_ -ne 'ci-gate' })
        $others.Count | Should -BeGreaterThan 3 -Because 'the job list must be parsed, not empty'
        ($needs | Sort-Object) | Should -Be ($others | Sort-Object)
    }

    # Protects: failure, cancellation and skipping of a needed job fail the gate instead of passing it.
    # Detects: removal of always() (a skipped gate reports success) or of the non-success check.
    # Needs: the workflow text only. Breadcrumb: .github/workflows/linux-ci.yml job ci-gate.
    It 'runs always and rejects every non-success result' {
        $script:GateText | Should -Match '(?m)^    if: always\(\)'
        $script:GateText | Should -Match 'job\["result"\] != "success"'
    }
}

Describe 'Linux CI runner routing' -Tag 'Unit', 'Portable' {
    BeforeAll {
        $script:SelfHostedRunsOn = @([regex]::Matches($script:WorkflowText, '(?m)^    runs-on: (?<value>.*self-hosted.*?)\s*$') |
                ForEach-Object { $_.Groups['value'].Value })
        $script:ExpectedRunsOn = '${{ fromJSON(vars.PCAI_LINUX_RUNS_ON || ''["self-hosted","Linux","X64","pc-ai-local"]'') }}'
    }

    # Protects: the owner's rule (2026-12-14) that CI prefers the ms01 runners, where the sccache Redis and the runner
    # caches are warm, without pinning to them, and that one offline machine never blocks a pipeline. The sentinel-utils
    # CI failover monitor moves PCAI_LINUX_RUNS_ON between the ms01 label set and the role labels; a job with fixed
    # labels is out of its reach.
    # Detects: a self-hosted job whose runs-on does not read the variable with the role labels as its default. An unset
    # variable would then pin CI to the wrong runners or leave the monitor unable to route around an offline host.
    # Needs: the workflow text only. Breadcrumb: .github/workflows/linux-ci.yml (runs-on of portable-contracts,
    # pester-lint and rust-linux).
    It 'routes every self-hosted job through PCAI_LINUX_RUNS_ON with the role labels as the default' {
        $script:SelfHostedRunsOn.Count | Should -Be 3 -Because 'portable-contracts, pester-lint and rust-linux are the self-hosted jobs'
        foreach ($value in $script:SelfHostedRunsOn) {
            $value | Should -BeExactly $script:ExpectedRunsOn
        }
    }

    # Protects: any-runner routing as the fallback. A host label in runs-on would pin the job to one machine and block
    # it while that machine is offline.
    # Detects: a runs-on line that names a host (minisforum-ms01, dtm-super-nuc, dtm-work, dtm-p1gen7 or dtm-p1gen9).
    # Needs: the workflow text only. Breadcrumb: .github/workflows/linux-ci.yml runs-on lines.
    It 'names no host label in any runs-on' {
        $runsOn = @([regex]::Matches($script:WorkflowText, '(?m)^\s*runs-on: .*$') | ForEach-Object { $_.Value })
        $runsOn.Count | Should -BeGreaterThan 3 -Because 'the runs-on lines must be parsed, not empty'
        $runsOn | Should -Not -Match 'minisforum|dtm-super-nuc|dtm-work|dtm-p1gen'
    }
}

Describe 'Linux Rust input scope' -Tag 'Unit', 'Portable' {
    BeforeAll {
        $script:RustJob = [regex]::Match($script:WorkflowText, '(?ms)^  rust-linux:\r?\n.*?(?=^  gitops-contracts:)').Value
        $body = [regex]::Match($script:RustJob, '(?ms)^          function Test-MachineMaintenance .*?^          \}').Value
        if (-not $body) { throw 'Missing workflow predicate Test-MachineMaintenance' }
        . ([scriptblock]::Create($body))
        $script:Machine = 'Tools/SystemScripts/Machine/Repair-NucUsb4Storage.ps1'
        function New-PathRow([string]$Path) {
            ":100644 100644 $('1' * 40) $('2' * 40) M`t$Path"
        }
    }

    BeforeEach {
        $script:Proof = @{
            Base = 'b' * 40; Head = 'a' * 40; Merge = 'c' * 40; HeadTree = 'd' * 40
            Commit = (('c' * 40), ('b' * 40), ('a' * 40), ('d' * 40)) -join ' '
            Rows = @((New-PathRow $script:Machine)); Count = '1'
        }
    }

    # Protects isolated PowerShell maintenance from redundant Rust work. Detects an always-full predicate.
    # Needs the actual .github/workflows/linux-ci.yml rust-linux predicate and Git raw rows, no network.
    It 'admits matching machine <Kind> inputs' -ForEach @(
        @{ Kind = 'repair'; Stem = 'Repair-NucUsb4Storage.ps1'; Test = 'RepairNucUsb4Storage'; Doc = 'docs/usb4/fleet-storage.md' }
        @{ Kind = 'module'; Stem = 'MachinePath.psm1'; Test = 'MachinePath'; Doc = 'docs/MACHINE_PATH_POLICY.md' }
    ) {
        $Proof.Rows = @(
            New-PathRow "Tests/Unit/$Test.Tests.ps1"
            ":000000 100644 $('0' * 40) $('1' * 40) A`tTests/Unit/$Test-review.json"
            New-PathRow "Tools/SystemScripts/Machine/$Stem"
            New-PathRow $Doc
        )
        $Proof.Count = '4'
        Test-MachineMaintenance @Proof | Should -BeTrue
    }

    # Protects Rust coverage on mixed and ambiguous changes. Detects permissive path, mode and revision checks.
    # Needs .github/workflows/linux-ci.yml and one positive control per mutation.
    It 'retains Rust for <Case>' -ForEach @(
        @{ Case = 'native'; Path = 'Native/pcai_core/Cargo.lock' }
        @{ Case = 'workflow'; Path = '.github/workflows/linux-ci.yml' }
        @{ Case = 'unknown'; Path = 'Tools/SystemScripts/Machine/policy.json' }
        @{ Case = 'unrelated test'; Path = 'Tests/Unit/Rust.Tests.ps1' }
        @{ Case = 'unrelated review'; Path = 'Tests/Unit/unrelated-review.json' }
        @{ Case = 'nested'; Path = 'Tools/SystemScripts/Machine/sub/Test.ps1' }
        @{ Case = 'different case'; Path = 'tools/SystemScripts/Machine/Repair.ps1' }
        @{ Case = 'special filename'; Path = '"docs/usb4/line\nbreak.md"' }
        @{ Case = 'truncated' }
        @{ Case = 'empty' }
        @{ Case = 'wrong merge' }
        @{ Case = 'wrong base' }
        @{ Case = 'wrong head' }
        @{ Case = 'different trees' }
        @{ Case = 'extra parent' }
        @{ Case = 'invalid SHA' }
        @{ Case = 'symlink' }
        @{ Case = 'deleted or renamed' }
        @{ Case = 'docs only' }
    ) {
        Test-MachineMaintenance @Proof | Should -BeTrue
        switch ($Case) {
            'truncated' { $Proof.Count = '2' }
            'empty' { $Proof.Count = '0'; $Proof.Rows = @() }
            'wrong merge' { $Proof.Merge = 'e' * 40 }
            'wrong base' { $Proof.Base = 'e' * 40 }
            'wrong head' { $Proof.Head = 'e' * 40 }
            'different trees' { $Proof.HeadTree = 'e' * 40 }
            'extra parent' { $Proof.Commit += ' ' + ('e' * 40) }
            'invalid SHA' { $Proof.Head = 'HEAD'; $Proof.Commit = $Proof.Commit.Replace(('a' * 40), 'HEAD') }
            'symlink' { $Proof.Rows = @($Proof.Rows[0].Replace('100644 100644', '100644 120000')) }
            'deleted or renamed' { $Proof.Rows = @($Proof.Rows[0].Replace('100644 100644', '100644 000000').Replace(' M', ' D')) }
            'docs only' { $Proof.Rows = @(New-PathRow 'docs/usb4/fleet-storage.md') }
            default { $Proof.Rows += New-PathRow $Path; $Proof.Count = '2' }
        }
        Test-MachineMaintenance @Proof | Should -BeFalse
    }

    # Protects the full-check fallback in .github/workflows/linux-ci.yml. Detects incorrect SHA wiring,
    # accidental early success on a failed native command, or checking the merge instead of restoring the head.
    # Needs the real scope step, mocked Git commands and a temporary Actions output file.
    It 'routes the embedded step correctly for <Scenario>' -ForEach @(
        @{ Scenario = 'maintenance'; Expected = 'machine_only=true' }
        @{ Scenario = 'mixed inputs'; Expected = 'head_ready=true' }
        @{ Scenario = 'missing diff'; Expected = '' }
        @{ Scenario = 'head switch failure'; Expected = '' }
        @{ Scenario = 'missing revision'; Expected = '' }
    ) {
        $body = [regex]::Match($script:RustJob, '(?ms)^          function Test-MachineMaintenance .*?(?=^      - uses:)').Value
        $body | Should -Not -BeNullOrEmpty
        $output = Join-Path $TestDrive 'scope-output'
        Set-Content -LiteralPath $output -Value '' -NoNewline
        $envMap = @{ PR_BASE = $Proof.Base; PR_HEAD = $Proof.Head; PR_COUNT = '1'; GITHUB_SHA = $Proof.Merge; GITHUB_OUTPUT = $output }
        if ($Scenario -eq 'missing revision') { $envMap.PR_HEAD = '' }
        $saved = @{}
        $commands = [Collections.Generic.List[string]]::new()
        function git {
            $call = $args -join ' '
            $commands.Add($call)
            switch -Wildcard ($call) {
                '--no-replace-objects show *' { $Proof.Commit }
                '--no-replace-objects rev-parse *' { $Proof.HeadTree }
                '--no-replace-objects diff-tree *' {
                    if ($Scenario -eq 'missing diff') { throw 'Git inspection failed' }
                    if ($Scenario -eq 'maintenance') { $Proof.Rows } else { New-PathRow 'Native/Cargo.toml' }
                }
                'switch --detach *' { if ($Scenario -eq 'head switch failure') { throw 'switch failed' } }
                'rev-parse HEAD' { $Proof.Head }
                default { throw "Unexpected Git command $call" }
            }
        }
        try {
            foreach ($key in $envMap.Keys) {
                $saved[$key] = [Environment]::GetEnvironmentVariable($key)
                [Environment]::SetEnvironmentVariable($key, $envMap[$key])
            }
            & ([scriptblock]::Create($body)) 3>$null
        } finally {
            foreach ($key in $saved.Keys) { [Environment]::SetEnvironmentVariable($key, $saved[$key]) }
        }
        [IO.File]::ReadAllText($output).Trim() | Should -BeExactly $Expected
        if ($Scenario -eq 'missing revision') { $commands.Count | Should -Be 0 }
        else {
            $commands[2] | Should -Match (" " + $Proof.Base + " " + $Proof.Merge + '$')
            if ($Scenario -in 'mixed inputs', 'head switch failure') {
                $commands[3] | Should -BeExactly "switch --detach $($Proof.Head)"
            } else { $commands.Count | Should -Be 3 }
        }
    }

    # Protects the required Linux result and default full run. Detects job skips or unchecked output reuse.
    # Needs the checked-in .github/workflows/linux-ci.yml rust-linux job, scope step and build commands.
    It 'checks only trusted PRs and guards Rust steps with one explicit decision' {
        $script:RustJob | Should -Match 'github\.event\.pull_request\.head\.repo\.full_name == github\.repository'
        $script:RustJob | Should -Match "if: github.event_name == 'pull_request'"
        $script:RustJob | Should -Match 'git --no-replace-objects diff-tree .*--no-renames .*--ignore-submodules=none'
        $script:RustJob | Should -Match 'PR_COUNT: \$\{\{ github.event.pull_request.changed_files \}\}'
        $script:RustJob | Should -Match 'git switch --detach'
        $script:RustJob | Should -Match "if: steps\.scope\.outputs\.head_ready != 'true' && steps\.scope\.outputs\.machine_only != 'true'"
        $script:RustJob | Should -Match 'ref: \$\{\{ github.event.pull_request.head.sha \|\| github.sha \}\}'
        # Only a missing synthetic merge may fall through to the required head checkout.
        ([regex]::Matches($script:RustJob, 'continue-on-error')).Count | Should -Be 1
        $script:RustJob | Should -Match "(?m)^      - uses: actions/checkout@v7\r?\n        id: inspect-merge\r?\n        if: github.event_name == 'pull_request'\r?\n(?:        #.*\r?\n)*        continue-on-error: true\s*$"
        $script:RustJob | Should -Match "(?m)^        id: scope\r?\n        if: github.event_name == 'pull_request' && steps.inspect-merge.outcome == 'success'\s*$"
        $script:RustJob | Should -Match '(?m)^          fetch-depth: 2\s*$'
        foreach ($step in 'Set up job-local Rust', 'Tool versions', 'rustfmt', 'Clippy (warnings are errors)', 'Tests (nextest)', 'Doctests (nextest does not run them)') {
            $script:RustJob | Should -Match ("(?m)^      - name: " + [regex]::Escape($step) + "\r?\n        if: steps\.scope\.outputs\.machine_only != 'true'\s*$")
        }
    }
}
