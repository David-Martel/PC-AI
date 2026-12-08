#Requires -Version 7.0

BeforeAll {
    $script:WorkflowText = Get-Content -LiteralPath (Join-Path $PSScriptRoot '../../.github/workflows/rust-guidelines.yml') -Raw

    function Invoke-GuidelinesScan {
        param([string]$SourceRoot)

        $step = [regex]::Match($script:WorkflowText, '(?ms)^      - name: Guidelines Compliance Scan\r?\n.*?^        run: \|\r?\n(?<run>.*?)(?=^      - |\z)').Groups['run'].Value
        if (-not $step) { throw 'Missing Rust Guidelines policy scan.' }
        $scriptPath = Join-Path $TestDrive 'guidelines-scan.ps1'
        $run = $step.Replace('${{ matrix.workspace.path }}', '.') -replace '(?m)^          ', ''
        Set-Content -LiteralPath $scriptPath -Value $run
        $pwsh = Join-Path $PSHOME $(if ($IsWindows) { 'pwsh.exe' } else { 'pwsh' })
        Push-Location -LiteralPath $SourceRoot
        try {
            $PSNativeCommandUseErrorActionPreference = $false
            $output = & $pwsh -NoLogo -NoProfile -File $scriptPath 2>&1
            [pscustomobject]@{ ExitCode = $LASTEXITCODE; Output = ($output -join "`n") }
        } finally {
            Pop-Location
        }
    }
}

Describe 'Rust Guidelines workflow' -Tag 'Unit', 'Portable' {
    # Protects: Rust Guidelines verification consumes one bounded Windows runner on explicit manual dispatch.
    # Detects: Automatic duplicate CI, a write token, lost job limits, or checks that can rewrite Cargo.lock.
    # Needs: PowerShell 7, Pester 5 and the checked-in workflow; no runner or Cargo install is needed.
    # Breadcrumb: .github/workflows/rust-guidelines.yml trigger and guidelines-check job.
    It 'runs manually with read-only access, bounded concurrency and the locked checks' {
        $script:WorkflowText | Should -Match '(?m)^on:\r?\n  workflow_dispatch:\r?\n\r?\n'
        $script:WorkflowText | Should -Match '(?m)^  contents: read\r?$'
        $script:WorkflowText | Should -Match '(?m)^  group: rust-guidelines\r?$'
        $script:WorkflowText | Should -Match '(?m)^  cancel-in-progress: false\r?$'
        $script:WorkflowText | Should -Match '(?m)^          persist-credentials: false\r?$'
        $script:WorkflowText | Should -Match '(?m)^    timeout-minutes: 45\r?$'
        $script:WorkflowText | Should -Match '(?m)^        run: cargo fmt --all --check\r?$'
        $script:WorkflowText | Should -Match '(?m)^        run: cargo clippy --locked --all-targets .* -- -D warnings\r?$'
        $script:WorkflowText | Should -Match '(?m)^        run: cargo test --locked .* --lib\r?$'
        $script:WorkflowText | Should -Match '(?ms)^      - name: Audit Dependencies\r?\n.*?^        timeout-minutes: 10\r?\n.*?& \$exe audit --file Cargo\.lock'
    }

    # Protects: The actual scan rejects forbidden declarations in production files and ignores nonproduction paths.
    # Detects: A vacuous scan, accidental loss of its exit status, or excluding a valid source name containing `target`.
    # Needs: PowerShell 7 and writable TestDrive for small Rust source fixtures; no network or Rust compiler is needed.
    # Breadcrumb: .github/workflows/rust-guidelines.yml Guidelines Compliance Scan.
    It 'returns <ExitCode> for production source with a glob set to <ProductionGlob>' -ForEach @(
        @{ ProductionGlob = $false; ExitCode = 0; Text = 'Guidelines compliance scan passed' }
        @{ ProductionGlob = $true; ExitCode = 1; Text = 'M-NO-GLOB-REEXPORTS' }
    ) {
        $root = Join-Path $TestDrive "workspace-$ExitCode"
        $src = Join-Path $root 'src'
        $tests = Join-Path $root 'tests'
        New-Item -ItemType Directory -Path $src, $tests | Out-Null
        $violation = 'pub use crate::internal::*;'
        Set-Content -LiteralPath (Join-Path $tests 'fixtures.rs') -Value $violation
        $source = if ($ProductionGlob) { $violation } else { 'pub use crate::internal::Item;' }
        Set-Content -LiteralPath (Join-Path $src 'target_info.rs') -Value $source

        $result = Invoke-GuidelinesScan -SourceRoot $root
        $result.ExitCode | Should -Be $ExitCode -Because $result.Output
        $result.Output | Should -Match $Text
    }
}
