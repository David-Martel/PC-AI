#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $script:HygieneScript = Join-Path $script:RepoRoot 'Tools/Test-GitRepoHygiene.ps1'
    $script:EolScript = Join-Path $script:RepoRoot 'Tests/Portable/Test-GitEolHygiene.ps1'
}

Describe 'Test-GitRepoHygiene' -Tag 'Unit', 'Hygiene', 'Portable' {
    It 'prints help for -h and --help without modifying files' {
        $hOut = & pwsh -NoLogo -NoProfile -File $script:HygieneScript -h | Out-String
        $LASTEXITCODE | Should -Be 0
        $hOut | Should -Match 'SYNOPSIS'

        $longOut = & pwsh -NoLogo -NoProfile -File $script:HygieneScript --help | Out-String
        $LASTEXITCODE | Should -Be 0
        $longOut | Should -Match 'SYNOPSIS'
    }

    It 'detects orphaned config sections, merged worktrees, and gone branches in an isolated repo' {
        $tmpRoot = Join-Path ([IO.Path]::GetTempPath()) ('pcai-hygiene-' + [guid]::NewGuid().ToString('N'))
        $bareDir = Join-Path $tmpRoot 'origin.git'
        $workDir = Join-Path $tmpRoot 'repo'
        $wtDir = Join-Path $tmpRoot 'wt-merged'
        New-Item -ItemType Directory -Path $tmpRoot -Force | Out-Null

        try {
            & git init --bare --initial-branch=main $bareDir | Out-Null
            $LASTEXITCODE | Should -Be 0
            & git init --initial-branch=main $workDir | Out-Null
            $LASTEXITCODE | Should -Be 0
            & git -C $workDir config user.name 'PC-AI Fixture' | Out-Null
            & git -C $workDir config user.email 'fixture@example.invalid' | Out-Null
            & git -C $workDir config commit.gpgsign false | Out-Null
            & git -C $workDir remote add origin $bareDir | Out-Null

            Set-Content -LiteralPath (Join-Path $workDir 'README.md') -Value "hello`n" -Encoding UTF8 -NoNewline
            & git -C $workDir add README.md | Out-Null
            & git -C $workDir commit -m 'chore: seed fixture' | Out-Null
            $LASTEXITCODE | Should -Be 0
            & git -C $workDir push -u origin main | Out-Null
            $LASTEXITCODE | Should -Be 0

            # Create a merged branch with a linked worktree and deleted remote tracking ref ([gone]).
            & git -C $workDir branch feat/merged-wt main | Out-Null
            & git -C $workDir push -u origin feat/merged-wt | Out-Null
            & git -C $workDir push origin --delete feat/merged-wt | Out-Null
            & git -C $workDir fetch --prune origin | Out-Null
            & git -C $workDir worktree add $wtDir feat/merged-wt | Out-Null
            $LASTEXITCODE | Should -Be 0

            # Plant an orphaned branch.* tracking section whose branch exists nowhere.
            & git -C $workDir config --local branch.stale/orphan.remote origin | Out-Null
            & git -C $workDir config --local branch.stale/orphan.merge refs/heads/stale/orphan | Out-Null

            $configPath = Join-Path $workDir '.git/config'
            $configBefore = Get-Content -LiteralPath $configPath -Raw

            # DryRun with -PruneOrphanedConfig must NOT mutate .git/config.
            $dryReport = & $script:HygieneScript -RepoRoot $workDir -PruneOrphanedConfig -DryRun -PassThru
            $configAfterDry = Get-Content -LiteralPath $configPath -Raw
            $configAfterDry | Should -BeExactly $configBefore
            @($dryReport.OrphanedConfigSections) | Should -Be @('stale/orphan')
            @($dryReport.PrunedConfigSections).Count | Should -Be 0

            $goneBranch = @($dryReport.LocalBranches | Where-Object Name -eq 'feat/merged-wt')
            $goneBranch.Count | Should -Be 1
            $goneBranch[0].IsMergedIntoMain | Should -BeTrue
            $goneBranch[0].UpstreamGone | Should -BeTrue

            $mergedWt = @($dryReport.Worktrees | Where-Object Branch -eq 'feat/merged-wt')
            $mergedWt.Count | Should -Be 1
            $mergedWt[0].IsMergedIntoMain | Should -BeTrue
            $mergedWt[0].UpstreamGone | Should -BeTrue

            # Opt-in prune removes ONLY the orphaned section and keeps live branches.
            $pruneReport = & $script:HygieneScript -RepoRoot $workDir -PruneOrphanedConfig -PassThru
            @($pruneReport.PrunedConfigSections) | Should -Be @('stale/orphan')

            $remainingRemoteKeys = @(& git -C $workDir config --local --name-only --get-regexp '^branch\..*\.remote$')
            $remainingRemoteKeys | Should -Contain 'branch.main.remote'
            $remainingRemoteKeys | Should -Contain 'branch.feat/merged-wt.remote'
            $remainingRemoteKeys | Should -Not -Contain 'branch.stale/orphan.remote'
        }
        finally {
            if (Test-Path -LiteralPath $wtDir) {
                & git -C $workDir worktree remove --force $wtDir 2>$null | Out-Null
            }
            if (Test-Path -LiteralPath $tmpRoot) {
                Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
    }

    It 'passes built-in EOL hygiene positive and negative controls and live repo check' {
        $out = & pwsh -NoLogo -NoProfile -File $script:EolScript | Out-String
        $LASTEXITCODE | Should -Be 0
        $out | Should -Match 'PASS: 0 tracked attr/text EOL violations'
    }
}
