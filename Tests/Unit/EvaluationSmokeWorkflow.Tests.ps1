#Requires -Version 7.0

BeforeAll {
    $script:WorkflowText = Get-Content -LiteralPath (Join-Path $PSScriptRoot '../../.github/workflows/evaluation-smoke.yml') -Raw
    function Get-SmokeStep {
        param([string]$Name)
        $pattern = '(?ms)^      - name: ' + [regex]::Escape($Name) + '\r?\n(?<step>.*?)(?=^      - |\z)'
        $step = [regex]::Match($script:WorkflowText, $pattern).Groups['step'].Value
        $run = [regex]::Match($step, '(?ms)^        run: \|\r?\n(?<body>.*)$').Groups['body'].Value
        if (-not $run) { throw "Missing workflow run block: $Name" }
        [scriptblock]::Create(($run -replace '(?m)^          ', ''))
    }
}

Describe 'Evaluation smoke workflow lifecycle' -Tag 'Unit', 'Portable' {
    # Protects: The always-run cleanup stops the recorded mock without assigning PowerShell's read-only PID.
    # Detects: The previous $pid assignment throws before Stop-Process can run.
    # Needs: PowerShell 7, Pester 5 and TestDrive; Stop-Process is mocked, no process is killed.
    # Breadcrumb: .github/workflows/evaluation-smoke.yml Stop Mock Server.
    It 'stops the recorded mock process through the actual cleanup block' {
        $priorTemp = $env:RUNNER_TEMP
        try {
            $env:RUNNER_TEMP = $TestDrive
            Set-Content -LiteralPath (Join-Path $TestDrive 'pcai_eval_server.pid') -Value '2147483000'
            Mock Stop-Process {}
            & (Get-SmokeStep 'Stop Mock Server')
            Should -Invoke Stop-Process -Exactly -Times 1 -ParameterFilter { $Id -eq 2147483000 -and $Force }
        }
        finally { $env:RUNNER_TEMP = $priorTemp }
    }

    # Protects: The smoke evaluates exactly one known answer against its own loopback fixture.
    # Detects: Endpoint or case-count overrides, and a success exit that lacks a passing case in the report.
    # Needs: PowerShell 7, Pester 5 and TestDrive; a local pwsh function captures argv and supplies the report.
    # Breadcrumb: .github/workflows/evaluation-smoke.yml Run Evaluation Smoke.
    It 'requires a passing case in the loopback report when the evaluator exits successfully' -ForEach @(
        @{ PassedCases = 1; ShouldFail = $false }
        @{ PassedCases = 0; ShouldFail = $true }
    ) {
        $script:EvaluationArguments = @()
        $script:ReportedPassedCases = $PassedCases
        function pwsh {
            $script:EvaluationArguments = @($args)
            $global:LASTEXITCODE = 0
            if ($args -notcontains '-OutputPath') { return }

            $reportPath = $args[([array]::IndexOf($args, '-OutputPath') + 1)]
            New-Item -ItemType Directory -Path (Split-Path -Parent $reportPath) -Force | Out-Null
            @{
                Acceptance = @{
                    Accepted = $true
                    Reason = 'Accepted'
                    ExpectedCases = 1
                    CompletedCases = 1
                    PassedCases = $script:ReportedPassedCases
                    ErrorCases = 0
                }
            } | ConvertTo-Json | Set-Content -LiteralPath $reportPath
        }
        $priorExitCode = $LASTEXITCODE
        Push-Location $TestDrive
        try {
            $run = Get-SmokeStep 'Run Evaluation Smoke'
            if ($ShouldFail) {
                { & $run } | Should -Throw '*expected acceptance report*'
            } else {
                { & $run } | Should -Not -Throw
            }
            $script:EvaluationArguments | Should -Contain 'http://127.0.0.1:9911'
            $script:EvaluationArguments | Should -Contain 'general'
            $script:EvaluationArguments | Should -Contain 100
            $script:EvaluationArguments[([array]::IndexOf($script:EvaluationArguments, '-MaxTestCases') + 1)] | Should -Be 1
        }
        finally {
            Pop-Location
            $global:LASTEXITCODE = $priorExitCode
        }
    }

    # Protects: The Windows mock helper starts without displaying a console window.
    # Detects: A missing WindowStyle Hidden parameter on the workflow's actual Start-Process command.
    # Needs: PowerShell AST parsing and Pester 5; no Python installation or server is required.
    # Breadcrumb: .github/workflows/evaluation-smoke.yml Start Mock LLM Server.
    It 'starts the Windows mock helper with a hidden window' {
        $run = Get-SmokeStep 'Start Mock LLM Server'
        $commands = @($run.Ast.FindAll({ param($node)
                    $node -is [Management.Automation.Language.CommandAst] -and $node.GetCommandName() -eq 'Start-Process'
                }, $true))
        $commands.Count | Should -Be 1
        $commands[0].Extent.Text | Should -Match '-WindowStyle\s+Hidden\b'
    }
}
