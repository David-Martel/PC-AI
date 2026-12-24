#Requires -Version 7.0
# Exercise the production command, replacing only optional backend discovery.
BeforeAll {
    $source = Join-Path $PSScriptRoot '../../Modules/PC-AI.Acceleration/Public/Get-DiskUsageFast.ps1'
    . $source
    function Get-PcaiPerfToolPath { $null }
    function Get-RustToolPath { param($ToolName) if ($ToolName -eq 'dust') { $script:DustStub } }
}

Describe 'Get-DiskUsageFast fallback and directory selection' -Tag 'Unit', 'Portable', 'Acceleration' {
    BeforeEach {
        $script:DustStub = $null
        $script:RootDir = Join-Path $TestDrive ([guid]::NewGuid().ToString('N')) 'data [prod]'
        $script:ChildDir = Join-Path $script:RootDir 'child'
        $script:EmptyDir = Join-Path $script:ChildDir 'empty'
        [void][IO.Directory]::CreateDirectory($script:EmptyDir)
        [IO.File]::WriteAllBytes((Join-Path $script:ChildDir 'one.bin'), [byte[]]::new(1027))
        [IO.File]::WriteAllBytes((Join-Path $script:RootDir 'two.bin'), [byte[]]::new(5))
        Mock Get-DiskUsageWithNative { $null }
    }

    # Protects literal directories and recursive totals under a shallow display limit.
    # Detects wildcard expansion and a count limited to the displayed depth.
    # Needs Pester TestDrive. Breadcrumb: Get-DiskUsageFast.ps1, Get-DiskUsageParallel.
    It 'counts nested files in a literal root even at display depth zero' {
        $rows = @(Get-DiskUsageFast -Path $script:RootDir -Depth 0 -ThrottleLimit 1)
        $rows.Count | Should -Be 1
        $rows[0].Path | Should -BeExactly $script:RootDir
        $rows[0].Tool | Should -Be 'PowerShell'
        $rows[0].SizeBytes | Should -Be 1032
        $rows[0].FileCount | Should -Be 2
    }

    # Protects accurate byte output without reparsing rounded, localized tree graphics.
    # Detects loss of empty directories, treating files as folders or silently using a second scan.
    # Needs a dust JSON fixture. Breadcrumb: Get-DiskUsageFast.ps1, Get-DiskUsageWithDust.
    It 'uses a complete dust byte tree and omits file leaves' {
        $script:DustStub = Join-Path $TestDrive 'dust.ps1'
        Set-Content -LiteralPath $script:DustStub -Value @'
# Dust normalizes trailing directory separators in its response.
$root = [IO.Path]::TrimEndingDirectorySeparator($args[-1])
if ($args -notcontains '-j' -or $args -notcontains '-s' -or $args -notcontains '-D' -or
    ($args -join ' ') -notmatch '-o b' -or ($args -join ' ') -notmatch '-d 2' -or $args[-2] -ne '--') { exit 2 }
$child = Join-Path $root 'child'
@{ size = '1032B'; name = $root; children = @(
    @{ size = '5B'; name = (Join-Path $root 'two.bin'); children = @() }
    @{ size = '1027B'; name = $child; children = @(
        @{ size = '0B'; name = (Join-Path $child 'empty'); children = @() }
    ) }
) } | ConvertTo-Json -Depth 8
exit 0
'@
        $folder = $script:RootDir + [IO.Path]::DirectorySeparatorChar
        $rows = @(Get-DiskUsageFast -Path $folder -Depth 2 -ThrottleLimit 1)
        $rows.Path | Should -Be @($script:RootDir, $script:ChildDir, $script:EmptyDir)
        $rows.SizeBytes | Should -Be @(1032, 1027, 0)
        $rows.Tool | Should -Be @('dust', 'dust', 'dust')
        $rows[-1].SizeHuman | Should -Be '0 B'
        Mock Get-DiskUsageParallel { throw 'A filtered valid report does not warrant another scan' }
        @(Get-DiskUsageFast -Path $script:RootDir -Depth 2 -MinSize 1GB -ThrottleLimit 1).Count | Should -Be 0
        Should -Invoke Get-DiskUsageParallel -Times 0 -Exactly
    }

    # Protects against a process that printed a valid-looking tree before failing.
    # Detects accepting a nonzero exit or returning no rows for a readable directory.
    # Needs a stub exiting 9. Breadcrumb: Get-DiskUsageFast.ps1, Get-DiskUsageWithDust.
    It 'discards stdout on a failing dust exit and falls back to actual files' {
        $script:DustStub = Join-Path $TestDrive 'broken.ps1'
        Set-Content -LiteralPath $script:DustStub -Value @'
@{ size = '999B'; name = $args[-1]; children = @() } | ConvertTo-Json
exit 9
'@
        $rows = @(Get-DiskUsageFast -Path $script:RootDir -Depth 1 -ThrottleLimit 1)
        $rows.Count | Should -Be 2
        $rows.Tool | Should -Be @('PowerShell', 'PowerShell')
        $rows.SizeBytes | Should -Be @(1032, 1027)
    }

    # Protects all-or-nothing decoding when a child is corrupt, even after a usable root.
    # Detects partial reports or rounded units entering a byte filter.
    # Needs a malformed size. Breadcrumb: Get-DiskUsageFast.ps1, Get-DiskUsageWithDust.
    It 'rejects a rounded child size and applies the minimum to the fallback' {
        $script:DustStub = Join-Path $TestDrive 'partial.ps1'
        Set-Content -LiteralPath $script:DustStub -Value @'
@{ size = '999B'; name = $args[-1]; children = @(
    @{ size = '1.0Ki'; name = (Join-Path $args[-1] 'child'); children = @() }
) } | ConvertTo-Json -Depth 6
exit 0
'@
        $rows = @(Get-DiskUsageFast -Path $script:RootDir -Depth 2 -MinSize 1030 -ThrottleLimit 1)
        $rows.Count | Should -Be 1
        $rows[0].Path | Should -BeExactly $script:RootDir
        $rows[0].SizeBytes | Should -Be 1032
        $rows[0].Tool | Should -Be 'PowerShell'
    }

    # Protects the parser error path. Detects a legacy text tree suppressing the directory scan.
    # Needs a successful process with non-JSON output. Breadcrumb: Get-DiskUsageFast.ps1, Get-DiskUsageWithDust.
    It 'falls back from legacy text and preserves name ordering and empty directories' {
        $script:DustStub = Join-Path $TestDrive 'legacy.ps1'
        Set-Content -LiteralPath $script:DustStub -Value "'1.0Ki tree'`nexit 0"
        $first = Join-Path $script:RootDir 'aaa'
        [void][IO.Directory]::CreateDirectory($first)
        $rows = @(Get-DiskUsageFast -Path $script:RootDir -Depth 1 -SortBy name -ThrottleLimit 1)
        $rows.Path | Should -Be @($script:RootDir, $first, $script:ChildDir)
        $rows.SizeBytes | Should -Be @(1032, 0, 1027)
        $rows.FileCount | Should -Be @(2, 0, 1)
    }

    # Protects count ranking when dust only has bytes. Detects using size as a proxy for file count.
    # Needs an extra small-file directory. Breadcrumb: Get-DiskUsageFast.ps1, finalizeResults.
    It 'ranks by file count before taking the top two directories' {
        $tiny = Join-Path $script:RootDir 'tiny'
        [void][IO.Directory]::CreateDirectory($tiny)
        foreach ($n in 1..3) { [IO.File]::WriteAllBytes((Join-Path $tiny "$n.bin"), [byte[]]::new(1)) }
        $script:DustStub = Join-Path $TestDrive 'unused.ps1'
        Set-Content -LiteralPath $script:DustStub -Value 'exit 0'
        Mock Get-DiskUsageWithDust { throw 'A size-only scan cannot rank by count' }
        $rows = @(Get-DiskUsageFast -Path $script:RootDir -Depth 2 -SortBy count -Top 2 -ThrottleLimit 1)
        $rows.Path | Should -Be @($script:RootDir, $tiny)
        $rows.FileCount | Should -Be @(5, 3)
        Should -Invoke Get-DiskUsageWithDust -Times 0 -Exactly
    }

    # Protects count ranking across hidden directories and files, including an explicit hidden root.
    # Detects skipped directories, hidden files or a failed root lookup.
    # Needs TestDrive with hidden entries. Breadcrumb: Get-DiskUsageFast.ps1, Get-DiskUsageParallel.
    It 'includes hidden files and directories in count rankings and direct scans' {
        $hidden = Join-Path $script:RootDir '.cache'
        [void][IO.Directory]::CreateDirectory($hidden)
        $secretFile = Join-Path $hidden '.state'
        [IO.File]::WriteAllBytes($secretFile, [byte[]]::new(7))
        [IO.File]::WriteAllBytes((Join-Path $hidden 'log.bin'), [byte[]]::new(4))
        try {
            if ($IsWindows) {
                foreach ($item in $hidden, $secretFile) {
                    [IO.File]::SetAttributes($item, [IO.File]::GetAttributes($item) -bor [IO.FileAttributes]::Hidden)
                }
            }
            $rows = @(Get-DiskUsageFast -Path $script:RootDir -Depth 1 -SortBy count -Top 2 -ThrottleLimit 1)
            $direct = @(Get-DiskUsageFast -Path $hidden -Depth 0 -SortBy count -ThrottleLimit 1 -ErrorAction Stop)
            $rows.Path | Should -Be @($script:RootDir, $hidden)
            $rows.FileCount | Should -Be @(4, 2)
            $rows.SizeBytes | Should -Be @(1043, 11)
            $direct.Count | Should -Be 1
            $direct[0].Path | Should -BeExactly $hidden
            $direct[0].FileCount | Should -Be 2
            $direct[0].SizeBytes | Should -Be 11
        } finally {
            if ($IsWindows) {
                foreach ($item in $hidden, $secretFile) {
                    [IO.File]::SetAttributes($item, [IO.File]::GetAttributes($item) -band (-bnot [IO.FileAttributes]::Hidden))
                }
            }
        }
    }
}
