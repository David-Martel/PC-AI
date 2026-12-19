#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $script:SyncScript = Join-Path $script:RepoRoot 'Tools/Sync-PowerShellModuleRelease.ps1'
}

Describe 'Sync-PowerShellModuleRelease' -Tag 'Unit', 'Fast', 'Release', 'Portable' {
    It 'prints help for -h and --help without writing files' {
        $hOut = & pwsh -NoLogo -NoProfile -File $script:SyncScript -h | Out-String
        $LASTEXITCODE | Should -Be 0
        $hOut | Should -Match 'SYNOPSIS'

        $longOut = & pwsh -NoLogo -NoProfile -File $script:SyncScript --help | Out-String
        $LASTEXITCODE | Should -Be 0
        $longOut | Should -Match 'SYNOPSIS'
    }

    It 'supports -DryRun and -WhatIf when Release\PowerShell does not exist and suppresses all side effects' {
        $tmpRoot = Join-Path ([IO.Path]::GetTempPath()) ('pcai-sync-rel-' + [guid]::NewGuid().ToString('N'))
        $releaseRoot = Join-Path $tmpRoot 'Release/PowerShell'
        $destRoot = Join-Path $tmpRoot 'DestModules'
        $sentinel = Join-Path $tmpRoot 'should-not-exist.txt'
        $fakeReleaseScript = Join-Path $tmpRoot 'fake-release.ps1'
        $fakeValidateScript = Join-Path $tmpRoot 'fake-validate.ps1'
        New-Item -ItemType Directory -Path $tmpRoot -Force | Out-Null

        try {
            Set-Content -LiteralPath $fakeReleaseScript -Value "Set-Content -LiteralPath '$sentinel' -Value 'ran'`n" -Encoding UTF8
            Set-Content -LiteralPath $fakeValidateScript -Value "Set-Content -LiteralPath '$sentinel' -Value 'validated'`n" -Encoding UTF8

            $dry = & $script:SyncScript `
                -RepoRoot $script:RepoRoot `
                -ReleaseRoot $releaseRoot `
                -ReleaseScriptPath $fakeReleaseScript `
                -ValidationScriptPath $fakeValidateScript `
                -DestinationRoots @($destRoot) `
                -DryRun `
                -Quiet

            $dry.DryRun | Should -BeTrue
            $dry.WritesPerformed | Should -BeFalse
            $dry.BuiltRelease | Should -BeFalse
            $dry.WouldBuildRelease | Should -BeTrue
            $dry.SyncResults.Count | Should -Be 1
            $dry.SyncResults[0].Updated | Should -BeFalse
            $dry.SyncResults[0].WouldUpdate | Should -BeTrue
            Test-Path -LiteralPath $sentinel | Should -BeFalse
            Test-Path -LiteralPath $releaseRoot | Should -BeFalse
            Test-Path -LiteralPath $destRoot | Should -BeFalse

            $whatIf = & $script:SyncScript `
                -RepoRoot $script:RepoRoot `
                -ReleaseRoot $releaseRoot `
                -ReleaseScriptPath $fakeReleaseScript `
                -ValidationScriptPath $fakeValidateScript `
                -DestinationRoots @($destRoot) `
                -WhatIf `
                -Quiet

            $whatIf.DryRun | Should -BeTrue
            $whatIf.WritesPerformed | Should -BeFalse
            $whatIf.BuiltRelease | Should -BeFalse
            $whatIf.WouldBuildRelease | Should -BeTrue
            Test-Path -LiteralPath $sentinel | Should -BeFalse
            Test-Path -LiteralPath $releaseRoot | Should -BeFalse
            Test-Path -LiteralPath $destRoot | Should -BeFalse
        }
        finally {
            if (Test-Path -LiteralPath $tmpRoot) {
                Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
    }

    It 'fails closed on -DryRun and -WhatIf with -BuildMode Never when the release manifest is missing' {
        $tmpRoot = Join-Path ([IO.Path]::GetTempPath()) ('pcai-sync-rel-miss-' + [guid]::NewGuid().ToString('N'))
        $releaseRoot = Join-Path $tmpRoot 'Release/PowerShell'
        $destRoot = Join-Path $tmpRoot 'DestModules'
        New-Item -ItemType Directory -Path $tmpRoot -Force | Out-Null

        try {
            {
                & $script:SyncScript `
                    -RepoRoot $script:RepoRoot `
                    -ReleaseRoot $releaseRoot `
                    -DestinationRoots @($destRoot) `
                    -BuildMode Never `
                    -DryRun `
                    -Quiet
            } | Should -Throw '*Release manifest not found*'

            {
                & $script:SyncScript `
                    -RepoRoot $script:RepoRoot `
                    -ReleaseRoot $releaseRoot `
                    -DestinationRoots @($destRoot) `
                    -BuildMode Never `
                    -WhatIf `
                    -Quiet
            } | Should -Throw '*Release manifest not found*'
        }
        finally {
            if (Test-Path -LiteralPath $tmpRoot) {
                Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
    }
}

Describe 'Sync-PowerShellModuleRelease - Windows Mirror' -Tag 'Unit', 'Fast', 'Release', 'Windows' -Skip:(-not $IsWindows) {
    It 'mirrors a promoted release bundle into requested module roots' {
        $tempRoot = Join-Path $env:TEMP ('pcai-release-sync-' + [guid]::NewGuid().ToString('N'))
        $repoRoot = Join-Path $tempRoot 'repo'
        $releaseRoot = Join-Path $repoRoot 'Release\PowerShell'
        $releaseModuleRoot = Join-Path $releaseRoot 'Demo.Module'
        $destinationOne = Join-Path $tempRoot 'OneDrive\Documents\PowerShell\Modules'
        $destinationTwo = Join-Path $tempRoot 'Documents\PowerShell\Modules'

        New-Item -ItemType Directory -Path $releaseModuleRoot -Force | Out-Null
        Set-Content -LiteralPath (Join-Path $releaseModuleRoot 'Demo.Module.psd1') -Value '@{ RootModule = ''Demo.Module.psm1'' }' -Encoding utf8NoBOM
        Set-Content -LiteralPath (Join-Path $releaseModuleRoot 'Demo.Module.psm1') -Value 'function Get-DemoModule { ''ok'' }' -Encoding utf8NoBOM

        try {
            $result = & $script:SyncScript `
                -RepoRoot $repoRoot `
                -ModuleName 'Demo.Module' `
                -ReleaseRoot $releaseRoot `
                -DestinationRoots @($destinationOne, $destinationTwo) `
                -BuildMode Never `
                -SkipValidation `
                -Quiet

            Test-Path -LiteralPath (Join-Path $destinationOne 'Demo.Module\Demo.Module.psd1') | Should -BeTrue
            Test-Path -LiteralPath (Join-Path $destinationTwo 'Demo.Module\Demo.Module.psm1') | Should -BeTrue
            $result.SyncResults.Count | Should -Be 2

            # Sync-PowerShellModuleRelease.ps1 stores
            # DestinationRoot = [System.IO.Path]::GetFullPath($destinationRoot),
            # so comparing against the RAW path only matches when $env:TEMP is
            # already canonical. Normalise both sides the same way the script does.
            $expectedOne = [System.IO.Path]::GetFullPath($destinationOne)
            $oneResult = @($result.SyncResults | Where-Object { $_.DestinationRoot -eq $expectedOne })
            $oneResult.Count | Should -Be 1
            $oneResult[0].Updated | Should -BeTrue
        }
        finally {
            Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}
