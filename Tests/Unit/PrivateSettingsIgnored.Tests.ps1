#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

# Protects: private settings of whoever uses this public repository. A tracked example, such as
#   Config/fleet-inventory.example.json, is meant to be copied without ".example" and filled with real values.
# Detects: an example whose real copy `git add` would accept, including one added later without an ignore rule.
# Needs: git and this checkout. It creates no files.
# Breadcrumb: .gitignore, "Private settings".

BeforeDiscovery {
    $root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $examples = @(& git -C $root ls-files -- ':(glob)**/*.example' ':(glob)**/*.example.*' ':(glob)**/*.template')
    $pairs = foreach ($example in $examples) {
        @{ Example = $example; Private = $example -replace '\.example(?=\.[^./]+$)|\.example$|\.template$', '' }
    }
    # Vault references that have no example of their own.
    $references = foreach ($name in 'os-credentials.json', 'firmware-credentials.json') {
        @{ Example = 'none'; Private = "Tools/SystemScripts/Machine/$name" }
    }
}

Describe 'Private settings stay out of the repository' -Tag 'Unit', 'Hygiene', 'Portable' {
    BeforeAll {
        $script:Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
        function Test-Ignored([string]$Path) {
            # --no-index, or git reports every tracked file as not ignored.
            & git -C $script:Root check-ignore --quiet --no-index -- $Path
            if ($LASTEXITCODE -gt 1) { throw "git check-ignore failed for $Path" }
            return $LASTEXITCODE -eq 0
        }
    }

    It 'finds the examples and can tell an ignored path from others' -TestCases @{ Count = $pairs.Count } {
        $Count | Should -BeGreaterThan 5
        Test-Ignored 'README.md' | Should -BeFalse
        Test-Ignored 'node_modules/x' | Should -BeTrue
    }

    It 'ignores <Private>' -TestCases @($pairs + $references) {
        Test-Ignored $Private | Should -BeTrue -Because 'it holds real values; add it to .gitignore under "Private settings"'
        if ($Private -like '*.json') {
            foreach ($copy in 'old1', 'old12', 'partial') { Test-Ignored "$Private.$copy" | Should -BeTrue -Because 'pcai-settings keeps earlier copies there' }
        }
    }

    It 'still tracks <Example>' -TestCases $pairs {
        Test-Ignored $Example | Should -BeFalse
    }
}
