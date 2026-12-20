#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
}

Describe 'Module cold-import loaders' -Tag 'Unit', 'Performance', 'Portable' {
    It 'avoids Get-ChildItem in <Name> module loader' -ForEach @(
        @{ Name = 'PC-AI.Acceleration'; Psm1 = 'Modules/PC-AI.Acceleration/PC-AI.Acceleration.psm1' }
        @{ Name = 'PC-AI.Hardware';     Psm1 = 'Modules/PC-AI.Hardware/PC-AI.Hardware.psm1' }
        @{ Name = 'PC-AI.Drivers';      Psm1 = 'Modules/PC-AI.Drivers/PC-AI.Drivers.psm1' }
        @{ Name = 'PC-AI.Common';       Psm1 = 'Modules/PC-AI.Common/PC-AI.Common.psm1' }
    ) {
        $fullPath = Join-Path $script:RepoRoot $Psm1
        $tokens = $null
        $errors = $null
        $ast = [System.Management.Automation.Language.Parser]::ParseFile($fullPath, [ref]$tokens, [ref]$errors)
        $errors.Count | Should -Be 0
        $gciCalls = @($ast.FindAll({
            param($n)
            $n -is [System.Management.Automation.Language.CommandAst] -and
                $n.GetCommandName() -eq 'Get-ChildItem'
        }, $true))
        $gciCalls.Count | Should -Be 0 -Because "$Psm1 should enumerate scripts via System.IO.Directory::GetFiles"
    }

    It 'strips #Requires case-insensitively in PC-AI.Acceleration.psm1' {
        $accelPath = Join-Path $script:RepoRoot 'Modules/PC-AI.Acceleration/PC-AI.Acceleration.psm1'
        $text = [System.IO.File]::ReadAllText($accelPath)
        $text | Should -Match "\(\?im\)\^\\s\*#Requires"
        $stripped = [regex]::Replace("#requires -Version 7.0`nfunction Test-Fn {}`n", '(?im)^\s*#Requires\b[^\r\n]*\r?\n?', '')
        $stripped | Should -Not -Match '#requires'
        $stripped | Should -Match 'function Test-Fn'
    }

    It 'imports <Name> cleanly and exports all expected functions' -ForEach @(
        @{ Name = 'PC-AI.Acceleration'; Entry = 'Modules/PC-AI.Acceleration/PC-AI.Acceleration.psd1'; IsManifest = $true }
        @{ Name = 'PC-AI.Hardware';     Entry = 'Modules/PC-AI.Hardware/PC-AI.Hardware.psd1';         IsManifest = $true }
        @{ Name = 'PC-AI.Drivers';      Entry = 'Modules/PC-AI.Drivers/PC-AI.Drivers.psd1';           IsManifest = $true }
        @{ Name = 'PC-AI.Common';       Entry = 'Modules/PC-AI.Common/PC-AI.Common.psm1';             IsManifest = $false }
    ) {
        $entryPath = Join-Path $script:RepoRoot $Entry
        if ($IsManifest) {
            $manifest = Import-PowerShellDataFile -Path $entryPath
            $expected = @($manifest.FunctionsToExport | Where-Object { $_ -and $_ -ne '*' })
        } else {
            $tokens = $null
            $errors = $null
            $ast = [System.Management.Automation.Language.Parser]::ParseFile($entryPath, [ref]$tokens, [ref]$errors)
            $errors.Count | Should -Be 0
            $exportCmd = $ast.Find({
                param($n)
                $n -is [System.Management.Automation.Language.CommandAst] -and
                    $n.GetCommandName() -eq 'Export-ModuleMember'
            }, $true)
            $exportCmd | Should -Not -BeNullOrEmpty
            $expected = @($exportCmd.FindAll({
                param($n)
                $n -is [System.Management.Automation.Language.StringConstantExpressionAst] -and
                    $n.Value -ne 'Export-ModuleMember'
            }, $true) | ForEach-Object { $_.Value })
        }
        $expected.Count | Should -BeGreaterThan 0

        $imported = Import-Module -Name $entryPath -Force -PassThru
        try {
            $exported = @($imported.ExportedFunctions.Keys)
            $missing = @($expected | Where-Object { $_ -notin $exported })
            $missing | Should -BeNullOrEmpty -Because "$Name must export every expected function"
        } finally {
            Remove-Module -Name $Name -Force -ErrorAction SilentlyContinue
        }
    }
}
