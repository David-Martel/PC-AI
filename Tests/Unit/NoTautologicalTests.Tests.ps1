#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

    function Find-ConstantTautology {
        param(
            [Parameter(Mandatory)][string]$Content,
            [Parameter(Mandatory)][string]$Label
        )

        $tokens = $null
        $errors = $null
        $ast = [System.Management.Automation.Language.Parser]::ParseInput($Content, [ref]$tokens, [ref]$errors)
        $findings = [System.Collections.Generic.List[string]]::new()

        $pipelines = $ast.FindAll({
                param($node)
                $node -is [System.Management.Automation.Language.PipelineAst] -and $node.PipelineElements.Count -ge 2
            }, $true)

        foreach ($pipe in $pipelines) {
            $lhs = $pipe.PipelineElements[0].Extent.Text.Trim()
            if ($lhs -notin @('$true', '$false')) {
                continue
            }
            $rhsCmd = $pipe.PipelineElements[1]
            if ($rhsCmd -isnot [System.Management.Automation.Language.CommandAst] -or $rhsCmd.GetCommandName() -ne 'Should') {
                continue
            }
            $rhsText = $rhsCmd.Extent.Text.Trim()
            $isTrueTautology = ($lhs -eq '$true') -and ($rhsText -match '^Should\s+(-BeTrue\b|-Be\s+\$true\b)')
            $isFalseTautology = ($lhs -eq '$false') -and ($rhsText -match '^Should\s+(-BeFalse\b|-Be\s+\$false\b)')
            if ($isTrueTautology -or $isFalseTautology) {
                $findings.Add("${Label}:$($pipe.Extent.StartLineNumber): $($pipe.Extent.Text.Trim())")
            }
        }
        return @($findings)
    }

    function Find-ObsoleteDllLookup {
        param(
            [Parameter(Mandatory)][string]$Directory
        )

        $findings = [System.Collections.Generic.List[string]]::new()
        $files = Get-ChildItem -LiteralPath $Directory -Filter 'FFI.*.Tests.ps1' -File
        foreach ($file in $files) {
            $lines = Get-Content -LiteralPath $file.FullName
            for ($i = 0; $i -lt $lines.Count; $i++) {
                if ($lines[$i] -match 'Get-DllPath\s+["'']pcai_search\.dll["'']') {
                    $findings.Add("$($file.Name):$($i + 1): $($lines[$i].Trim())")
                }
            }
        }
        return @($findings)
    }
}

Describe 'Repository test suite anti-tautology guard' -Tag 'Unit', 'Portable' {
    It 'contains no constant boolean Should tautologies in Unit or Integration tests' {
        $targets = @()
        $targets += Get-ChildItem -LiteralPath (Join-Path $script:RepoRoot 'Tests/Unit') -Filter '*.Tests.ps1' -File |
            Where-Object { $_.Name -ne 'TestAssessment.Tests.ps1' }
        $targets += Get-ChildItem -LiteralPath (Join-Path $script:RepoRoot 'Tests/Integration') -Filter '*.Tests.ps1' -File

        $allFindings = [System.Collections.Generic.List[string]]::new()
        foreach ($file in $targets) {
            $content = Get-Content -LiteralPath $file.FullName -Raw
            foreach ($hit in (Find-ConstantTautology -Content $content -Label $file.Name)) {
                $allFindings.Add($hit)
            }
        }

        $allFindings | Should -BeNullOrEmpty
    }

    It 'contains no obsolete pcai_search.dll lookups in FFI integration tests' {
        $obsolete = Find-ObsoleteDllLookup -Directory (Join-Path $script:RepoRoot 'Tests/Integration')
        $obsolete | Should -BeNullOrEmpty
    }

    It 'detects synthetic constant tautologies in positive control input' {
        $sample = @'
Describe 'synthetic' {
    It 'bad true' { $true | Should -Be $true }
    It 'bad betrue' { $true | Should -BeTrue }
    It 'bad false' { $false | Should -BeFalse }
    It 'bad befalse' { $false | Should -Be $false }
    It 'good' { $actual | Should -Be $true }
}
'@
        $hits = Find-ConstantTautology -Content $sample -Label 'synthetic.Tests.ps1'
        $hits.Count | Should -Be 4
        ($hits -join "`n") | Should -Not -Match 'actual'
    }
}
