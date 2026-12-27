#Requires -Version 7.0
Describe 'USB4 lifecycle workflow' -Tag 'Unit', 'Portable' {
    # Protects: mandatory native Windows and Linux coverage with an optional ARM64 cross-check.
    # Detects: an automatic or default-on ARM64 step, a missing target, or a guarded native test or Clippy step.
    # Needs: Pester 5 and the tracked workflow only.
    # Breadcrumb: .github/workflows/usb4-lifecycle.yml, jobs.lifecycle.
    It 'requires native checks and reserves ARM64 for explicit dispatch' {
        $path = Join-Path $PSScriptRoot '../../.github/workflows/usb4-lifecycle.yml'
        $workflow = [IO.File]::ReadAllText($path).Replace("`r`n", "`n")
        $workflow | Should -Match '(?m)^  workflow_dispatch:\n    inputs:\n      check_arm64:\n(?:        description: .*\n)?        type: boolean\n        default: false$'
        $job = [regex]::Match($workflow, '(?ms)^  lifecycle:\n.*?(?=^  \S|\z)').Value
        $job | Should -Match '(?m)^        os: \[ubuntu-latest, windows-latest\]$'
        $job | Should -Not -Match '(?m)^    if:|^ +continue-on-error:'
        $steps = $job -split '(?m)^      - '
        foreach ($command in 'cargo test --locked', 'cargo clippy --locked', 'cargo check --locked') {
            $step = @($steps | Where-Object { $_.Contains($command) })
            $step.Count | Should -Be 1
            if ($command -eq 'cargo check --locked') {
                $step[0] | Should -Match "(?m)^        if: github.event_name == 'workflow_dispatch' && inputs.check_arm64$"
                $step[0] | Should -Match 'aarch64-pc-windows-msvc'
                $step[0] | Should -Match 'aarch64-unknown-linux-gnu'
                $step[0] | Should -Match 'rustup target add \$target'
                $step[0] | Should -Match '--all-targets --target \$target'
            } else {
                $step[0] | Should -Not -Match '(?m)^        if:'
            }
        }
    }

    # Protects: hosts installing a CI-built binary instead of compiling it. Detects: no build on main, a build on a
    # fleet runner or from a pull request, publication without the contracts, or an artifact that cannot be checked.
    # Needs: Pester 5 and the tracked workflow only.
    # Breadcrumb: .github/workflows/usb4-lifecycle.yml, jobs.binaries.
    It 'publishes hash-checked release binaries from main only, on hosted runners' {
        $path = Join-Path $PSScriptRoot '../../.github/workflows/usb4-lifecycle.yml'
        $workflow = [IO.File]::ReadAllText($path).Replace("`r`n", "`n")
        $workflow | Should -Match '(?m)^  push:\n    branches: \[main\]\n    paths:$'
        # What is published must have been checked: the same crates, on pull requests as well as on main.
        ([regex]::Matches($workflow, "(?m)^      - 'Native/pcai_core/pcai_link_names/\*\*'$")).Count | Should -Be 2
        $checks = [regex]::Match($workflow, '(?ms)^  lifecycle:\n.*?(?=^  \S|\z)').Value
        foreach ($command in 'cargo test --locked', 'cargo clippy --locked') {
            $checks | Should -Match "(?m)^ +$command .* -p pcai-tb -p pcai_link_names\b"
        }
        $job = [regex]::Match($workflow, '(?ms)^  binaries:\n.*?(?=^  \S|\z)').Value
        $job | Should -Match "(?m)^    if: github.event_name != 'pull_request' && github.ref == 'refs/heads/main'$"
        $job | Should -Match '(?m)^    needs: \[linux-profile, lifecycle\]$'
        $job | Should -Not -Match 'self-hosted'
        foreach ($needed in 'cargo build --release --locked', '--bin pcai-tb --bin pcai-link-names', 'SHA256SUMS',
            'SOURCE_COMMIT', 'uses: actions/upload-artifact@v7', 'pcai-usb4-bin-') {
            $job.Contains($needed) | Should -BeTrue -Because $needed
        }
    }
}
