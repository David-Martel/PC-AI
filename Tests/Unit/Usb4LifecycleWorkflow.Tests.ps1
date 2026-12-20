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
}
