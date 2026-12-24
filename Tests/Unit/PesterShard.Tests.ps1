#Requires -Version 7.0

<#
Why these tests exist: ci.yml splits the Windows Pester suite across matrix jobs. A split that loses a file, or hands an
empty part to a job, still turns green, so nothing else would show that tests stopped running.
Breadcrumbs: Tests/Helpers/Get-PesterShard.ps1, .github/workflows/ci.yml job powershell-test.
#>

BeforeAll {
    $script:RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
    . (Join-Path $script:RepoRoot 'Tests/Helpers/Get-PesterShard.ps1')
    $script:Workflow = Get-Content -Raw -LiteralPath (Join-Path $script:RepoRoot '.github/workflows/ci.yml')
    $script:Job = [regex]::Match($script:Workflow, '(?ms)^  powershell-test:\r?\n.*?(?=^  [a-z-]+:\r?\n)').Value

    function New-SuiteFolder([string]$Name, [string[]]$File) {
        $root = Join-Path $TestDrive $Name
        foreach ($f in $File) { New-Item -ItemType File -Force -Path (Join-Path $root $f) | Out-Null }
        $root
    }
}

Describe 'Get-PesterShard' -Tag 'Unit', 'Portable' {
    # Detects a file that is dropped or run twice, using the real path list and the real test tree.
    It 'puts every file of the real suite in exactly one of <Count> parts' -ForEach @(@{ Count = 1 }, @{ Count = 4 }, @{ Count = 7 }) {
        $body = [regex]::Match($script:Job, '(?s)\$config\.Run\.Path = @\((?<body>.*?)\)').Groups['body'].Value
        $paths = @([regex]::Matches($body, "'([^']+)'") | ForEach-Object { Join-Path $script:RepoRoot $_.Groups[1].Value })
        $paths.Count | Should -BeGreaterThan 10
        $expected = @(foreach ($p in $paths) {
                if (Test-Path -LiteralPath $p -PathType Container) { (Get-ChildItem -LiteralPath $p -Recurse -File -Filter '*.Tests.ps1').FullName }
                else { (Get-Item -LiteralPath $p).FullName }
            }) | Sort-Object
        $expected.Count | Should -BeGreaterThan 150

        $actual = @(1..$Count | ForEach-Object { Get-PesterShard -Path $paths -Shard $_ -Count $Count }) | Sort-Object
        $actual | Should -Be $expected
    }

    # Detects parts that reorder files: run by name, Boot tests came first and four of them failed (run 51681201522).
    It 'keeps the order of the whole run inside each part' {
        $root = New-SuiteFolder 'order' 'Unit/M.Tests.ps1', 'Unit/Z.Tests.ps1', 'Unit/Sub/A.Tests.ps1', 'Boot/B.Tests.ps1', 'Boot/C.Tests.ps1'
        $paths = @((Join-Path $root 'Unit'), (Join-Path $root 'Boot/C.Tests.ps1'), (Join-Path $root 'Boot/B.Tests.ps1'))
        $whole = @(Get-PesterShard -Path $paths -Shard 1 -Count 1)
        $whole | Split-Path -Leaf | Should -Be @('M.Tests.ps1', 'Z.Tests.ps1', 'A.Tests.ps1', 'C.Tests.ps1', 'B.Tests.ps1')
        foreach ($shard in 1, 2) {
            $part = @(Get-PesterShard -Path $paths -Shard $shard -Count 2)
            $part | Should -Be @($whole | Where-Object { $_ -in $part })
        }
    }

    It 'keeps the slowest files apart and gives a file with no recorded time a place' {
        $root = New-SuiteFolder 'weights' 'TestAssessment.Tests.ps1', 'PcaiToolingHealth.Tests.ps1', 'Brand-New.Tests.ps1', 'notes.ps1'
        $one = @(Get-PesterShard -Path $root -Shard 1 -Count 2 | Split-Path -Leaf)
        $two = @(Get-PesterShard -Path $root -Shard 2 -Count 2 | Split-Path -Leaf)
        $one | Should -Be @('TestAssessment.Tests.ps1')
        $two | Sort-Object | Should -Be @('Brand-New.Tests.ps1', 'PcaiToolingHealth.Tests.ps1')
    }

    It 'counts a file once when a folder and a file entry both name it' {
        $root = New-SuiteFolder 'overlap' 'A.Tests.ps1', 'B.Tests.ps1'
        @(Get-PesterShard -Path $root, (Join-Path $root 'A.Tests.ps1') -Shard 1 -Count 1).Count | Should -Be 2
    }

    It 'refuses <Name>' -ForEach @(
        @{ Name = 'a part that would test nothing'; Shard = 2; Count = 2; Needle = '*no test files*' }
        @{ Name = 'a part number past the end'; Shard = 3; Count = 2; Needle = '*does not exist*' }
    ) {
        $root = New-SuiteFolder 'single' 'Only.Tests.ps1'
        { Get-PesterShard -Path $root -Shard $Shard -Count $Count } | Should -Throw $Needle
    }

    It 'refuses a path that is missing, so a renamed test file cannot vanish from the run' {
        { Get-PesterShard -Path (Join-Path $TestDrive 'gone.Tests.ps1') -Shard 1 -Count 1 } | Should -Throw
    }
}

Describe 'ci.yml runs every part' -Tag 'Unit', 'Portable' {
    # Taking the part number and the total from the matrix itself means changing the matrix cannot leave a part unrun.
    It 'takes the part and the total from the matrix, and lets the other parts finish when one fails' {
        $script:Job | Should -Match '(?m)^      fail-fast: false\s*$'
        $script:Job | Should -Match '(?m)^        part: \[1, 2'
        $script:Job | Should -Match ([regex]::Escape('-Shard (${{ strategy.job-index }} + 1) -Count ${{ strategy.job-total }}'))
        $script:Job | Should -Not -Match 'exclude:|include:'
    }

    It 'gives each part its own coverage artifact, because a second upload with the same name fails' {
        $script:Job | Should -Match 'name: powershell-jacoco-[^\r\n]*\$\{\{ strategy\.job-index \}\}'
    }
}
