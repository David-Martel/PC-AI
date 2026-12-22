#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

BeforeAll {
    $repo = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
    . (Join-Path $repo 'Modules/PC-AI.Acceleration/Public/Find-FilesFast.ps1')

    function Resolve-PcaiPath { param($Path) $Path }
    function Get-PcaiCacheKey { param($Category, $Parameters) [guid]::NewGuid().ToString('N') }
    function Get-PcaiCachedValue { param($Key, $TtlSeconds) $null }
    function Set-PcaiCachedValue { param($Key, $Value) $Value }
    function Get-PcaiRelativeDepth {
        param([string]$BasePath, [string]$CandidatePath)
        $base = $BasePath.TrimEnd('\', '/')
        $cand = $CandidatePath.TrimEnd('\', '/')
        if (-not $cand.StartsWith($base, [System.StringComparison]::OrdinalIgnoreCase)) { return [int]::MaxValue }
        $rel = $cand.Substring($base.Length).TrimStart('\', '/')
        if ([string]::IsNullOrWhiteSpace($rel)) { return 0 }
        return ([regex]::Matches($rel, '[\\/]').Count)
    }
    function Test-PcaiNativeAvailable { $true }
    function Get-RustToolPath { param($ToolName) $null }
    function Invoke-PcaiNativeFileSearch { param($Pattern, $Path, $MaxResults) $null }
    function Invoke-PcaiNativeDirectoryManifest { param($Path, $MaxDepth, $MaxResults) $null }
}

Describe 'Find-FilesFast native wrapper contracts' -Tag 'Unit', 'Acceleration', 'Portable' {
    BeforeEach {
        $script:FixtureDir = Join-Path $TestDrive ([guid]::NewGuid().ToString('N'))
        $sub = Join-Path $script:FixtureDir 'sub'
        $null = New-Item -ItemType Directory -Path $sub -Force
        [IO.File]::WriteAllText((Join-Path $script:FixtureDir 'alpha.ps1'), '# a')
        [IO.File]::WriteAllText((Join-Path $script:FixtureDir 'beta.log'), 'b')
        [IO.File]::WriteAllText((Join-Path $sub 'gamma.ps1'), '# g')
    }

    It 'uses single-pattern native fast path returning FileInfo[], skips fd, and enforces MaxResults' {
        $a = Join-Path $script:FixtureDir 'alpha.ps1'
        $b = Join-Path $script:FixtureDir 'beta.log'
        $g = Join-Path $script:FixtureDir 'sub/gamma.ps1'
        Mock Get-RustToolPath { throw 'fd lookup must not run on native hit' }
        Mock Invoke-PcaiNativeFileSearch {
            $list = [System.Collections.Generic.List[object]]::new()
            $list.Add([pscustomobject]@{ Path = '' })
            $list.Add([pscustomobject]@{ Path = $a })
            $list.Add([pscustomobject]@{ Path = $g })
            $list.Add([pscustomobject]@{ Path = $b })
            [pscustomobject]@{ IsSuccess = $true; Files = $list }
        }

        $items = @(Find-FilesFast -Path $script:FixtureDir -Pattern '*.ps1' -MaxResults 2)
        $items | Should -HaveCount 2
        $items[0] | Should -BeOfType [System.IO.FileInfo]
        $items[0].FullName | Should -BeExactly ([IO.Path]::GetFullPath($a))
        $items[1].FullName | Should -BeExactly ([IO.Path]::GetFullPath($g))
        Should -Invoke Get-RustToolPath -Times 0 -Exactly
    }

    It 'deduplicates multi-pattern results and enforces Exclude and MaxDepth' {
        $a = Join-Path $script:FixtureDir 'alpha.ps1'
        $b = Join-Path $script:FixtureDir 'beta.log'
        $g = Join-Path $script:FixtureDir 'sub/gamma.ps1'
        Mock Invoke-PcaiNativeFileSearch {
            param($Pattern)
            if ($Pattern -eq '*.ps1') {
                return [pscustomobject]@{
                    IsSuccess = $true
                    Files     = @(
                        [pscustomobject]@{ Path = $a },
                        [pscustomobject]@{ Path = $a },
                        [pscustomobject]@{ Path = $g }
                    )
                }
            }
            return [pscustomobject]@{
                IsSuccess = $true
                Files     = @([pscustomobject]@{ Path = $b })
            }
        }

        $items = @(Find-FilesFast -Path $script:FixtureDir -Extension @('ps1', 'log') -Exclude @('beta') -MaxDepth 0)
        @($items | ForEach-Object { $_.FullName }) | Should -Be @([IO.Path]::GetFullPath($a), [IO.Path]::GetFullPath($g))

        $shallow = @(Find-FilesFast -Path $script:FixtureDir -Extension @('ps1', 'log') -MaxDepth 1)
        @($shallow | ForEach-Object { $_.Name } | Sort-Object) | Should -Be @('alpha.ps1', 'beta.log', 'gamma.ps1')
    }

    It 'falls back when native returns null or IsSuccess=false' {
        Mock Get-RustToolPath { $null }
        Mock Invoke-PcaiNativeFileSearch { $null }

        $fallback = @(Find-FilesFast -Path $script:FixtureDir -Extension 'ps1')
        @($fallback | ForEach-Object { $_.Name } | Sort-Object) | Should -Be @('alpha.ps1', 'gamma.ps1')

        Mock Invoke-PcaiNativeFileSearch { [pscustomobject]@{ IsSuccess = $false; Files = @() } }
        $nonSuccess = @(Find-FilesFast -Path $script:FixtureDir -Extension 'ps1')
        @($nonSuccess | ForEach-Object { $_.Name } | Sort-Object) | Should -Be @('alpha.ps1', 'gamma.ps1')
    }

    # Protects regex matches from empty glob results and detects ignored combined filters.
    # Needs the portable fixture above. See Find-FilesFast.ps1, supportsNativeSemantics.
    It 'keeps regex searches on a regex backend for <pattern> with extension <extension>' -ForEach @(
        @{ pattern = 'alph'; extension = $null }
        @{ pattern = '^alpha\.ps1$'; extension = 'ps1' }
    ) {
        Mock Get-RustToolPath { $null }
        Mock Invoke-PcaiNativeFileSearch { [pscustomobject]@{ IsSuccess = $true; Files = @() } }

        $query = @{ Path = $script:FixtureDir; Pattern = $pattern }
        if ($extension) { $query.Extension = $extension }
        $found = @(Find-FilesFast @query)
        $found | Should -HaveCount 1
        $found[0].Name | Should -BeExactly 'alpha.ps1'
        Should -Invoke Invoke-PcaiNativeFileSearch -Exactly -Times 0
    }

    It 'keeps an extension glob usable when native and fd are unavailable' {
        Mock Invoke-PcaiNativeFileSearch { $null }
        Mock Get-RustToolPath { $null }
        $found = @(Find-FilesFast -Path $script:FixtureDir -Pattern '*.ps1')
        @($found.Name | Sort-Object) | Should -Be @('alpha.ps1', 'gamma.ps1')
        $mixed = @(Find-FilesFast -Path $script:FixtureDir -Pattern '*.ps1' -Extension 'log')
        $mixed | Should -HaveCount 0
    }

    It 'returns empty without calling fd for a valid zero-match native result' {
        Mock Get-RustToolPath { throw 'fd lookup must not run for valid empty native result' }
        Mock Invoke-PcaiNativeFileSearch { [pscustomobject]@{ IsSuccess = $true; Files = @() } }
        $empty = @(Find-FilesFast -Path $script:FixtureDir -Extension 'ps1')
        $empty | Should -HaveCount 0
        Should -Invoke Get-RustToolPath -Times 0 -Exactly
    }

    It 'returns DirectoryInfo and FileInfo from native manifest path and falls back on null' {
        $sub = Join-Path $script:FixtureDir 'sub'
        $alpha = Join-Path $script:FixtureDir 'alpha.ps1'
        Mock Invoke-PcaiNativeFileSearch { $null }
        Mock Invoke-PcaiNativeDirectoryManifest {
            [pscustomobject]@{
                IsSuccess = $true
                Entries   = @(
                    [pscustomobject]@{ Path = $sub; EntryType = 'directory'; Depth = 1; Extension = '' },
                    [pscustomobject]@{ Path = $alpha; EntryType = 'file'; Depth = 1; Extension = '.ps1' }
                )
            }
        }

        $dirs = @(Find-FilesFast -Path $script:FixtureDir -NoIgnore -Type directory -MaxDepth 1)
        $dirs | Should -HaveCount 1
        $dirs[0] | Should -BeOfType [System.IO.DirectoryInfo]
        $dirs[0].Name | Should -BeExactly 'sub'

        Mock Get-RustToolPath { $null }
        Mock Invoke-PcaiNativeDirectoryManifest { $null }
        $fallbackDirs = @(Find-FilesFast -Path $script:FixtureDir -NoIgnore -Type directory -MaxDepth 1)
        $fallbackDirs | Should -HaveCount 1
        $fallbackDirs[0].Name | Should -BeExactly 'sub'
    }

    It 'matches undotted, dotted, and empty Extension entries from native manifest when filtering with -Extension' {
        $mdFile = Join-Path $script:FixtureDir 'notes.md'
        $psFile = Join-Path $script:FixtureDir 'alpha.ps1'
        $fallbackFile = Join-Path $script:FixtureDir 'fallback.md'
        $txtFile = Join-Path $script:FixtureDir 'ignore.txt'
        Mock Invoke-PcaiNativeDirectoryManifest {
            [pscustomobject]@{
                IsSuccess = $true
                Entries   = @(
                    [pscustomobject]@{ Path = $mdFile; EntryType = 'file'; Depth = 1; Extension = 'md' },
                    [pscustomobject]@{ Path = $psFile; EntryType = 'file'; Depth = 1; Extension = '.ps1' },
                    [pscustomobject]@{ Path = $fallbackFile; EntryType = 'file'; Depth = 1; Extension = '' },
                    [pscustomobject]@{ Path = $txtFile; EntryType = 'file'; Depth = 1; Extension = 'txt' }
                )
            }
        }

        $mdHits = @(Find-FilesFast -Path $script:FixtureDir -NoIgnore -Extension 'md' -MaxDepth 1)
        @($mdHits | ForEach-Object { $_.Name } | Sort-Object) | Should -Be @('fallback.md', 'notes.md')

        $psHits = @(Find-FilesFast -Path $script:FixtureDir -NoIgnore -Extension 'ps1' -MaxDepth 1)
        @($psHits | ForEach-Object { $_.Name }) | Should -Be @('alpha.ps1')
    }
}
