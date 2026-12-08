#Requires -Version 7.0

Describe 'Linux CI Pester execution' -Tag 'Unit', 'Portable' {
    BeforeAll {
        $root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
        $fixture = Join-Path $TestDrive 'assigned-tests'
        $null = New-Item -ItemType Directory -Path (Join-Path $fixture 'Tests/Unit'), (Join-Path $fixture 'Tests/Helpers') -Force
        Copy-Item -LiteralPath (Join-Path $root 'Tests/Helpers/Get-PesterRunVerdict.ps1') -Destination (Join-Path $fixture 'Tests/Helpers')
        'Exercise.Tests.ps1' | Set-Content -LiteralPath (Join-Path $fixture 'Tests/linux-ci-pester.txt')
        $script:fixtureTest = Join-Path $fixture 'Tests/Unit/Exercise.Tests.ps1'
        $script:report = Join-Path $fixture 'pester-linux.xml'

        $workflow = Get-Content -Raw -LiteralPath (Join-Path $root '.github/workflows/linux-ci.yml')
        $step = [regex]::Match($workflow, '(?ms)^      - name: Pester \(Linux-passing files, Portable tag\)\r?\n.*?^        run: \|\r?\n(?<script>.*?)(?=^      - name: )').Groups['script'].Value
        if ([string]::IsNullOrWhiteSpace($step)) { throw 'Linux CI Pester step not found' }
        $script:launcher = Join-Path $fixture 'Run-PesterStep.ps1'
        $script:pwsh = (Get-Process -Id $PID).Path
        $script:pesterBase = (Get-Module -Name Pester).ModuleBase
        $body = @'
param([string]$PesterBase)
$layout = Get-Item -LiteralPath $PesterBase
if ($layout.Parent.Name -eq 'Pester') { $layout = $layout.Parent }
$env:PSModulePath = @($layout.Parent.FullName, (Join-Path $PSHOME 'Modules')) -join [IO.Path]::PathSeparator
$env:RUNNER_TEMP = $PSScriptRoot
Set-Location $PSScriptRoot
'@ + "`n" + $step + "`nif (Test-Path variable:LASTEXITCODE) { exit `$LASTEXITCODE }"
        $body | Set-Content -LiteralPath $script:launcher
    }

    # Protects the required Linux Pester job from a falsely successful empty selection.
    # Detects both tag drift and a file with only skipped Portable cases, exercising the actual workflow step.
    # Needs a child pwsh and the active Pester 5 installation. Breadcrumb: .github/workflows/linux-ci.yml pester-lint.
    It 'fails when <Scenario> leaves zero executed cases' -ForEach @(
        @{ Scenario = 'a renamed tag'; Tag = 'Windows'; Skip = '' },
        @{ Scenario = 'an all-skipped selection'; Tag = 'Portable'; Skip = '-Skip' }
    ) {
        "Describe 'Fixture' -Tag '$Tag' { It 'executes' $Skip { 3 | Should -Be (1 + 2) } }" | Set-Content -LiteralPath $script:fixtureTest
        $output = & $script:pwsh -NoProfile -NonInteractive -File $script:launcher -PesterBase $script:pesterBase 2>&1
        $LASTEXITCODE | Should -Not -Be 0
        $output -join ' ' | Should -Match 'only 0 test\(s\) executed'
    }

    # Protects the normal CI report and demonstrates that the same runner can accept real execution.
    # Needs a selected Portable test with a verified input/output assertion. See linux-ci.yml pester-lint.
    It 'accepts a real Portable assertion and writes its NUnit result' {
        "Describe 'Fixture' -Tag 'Portable' { It 'executes' { [Math]::Abs(-3) | Should -Be 3 } }" | Set-Content -LiteralPath $script:fixtureTest
        $output = & $script:pwsh -NoProfile -NonInteractive -File $script:launcher -PesterBase $script:pesterBase 2>&1
        $LASTEXITCODE | Should -Be 0 -Because ($output -join ' ')
        [xml]$nunit = Get-Content -Raw -LiteralPath $script:report
        $nunit.'test-run'.passed | Should -Be '1'
    }
}
