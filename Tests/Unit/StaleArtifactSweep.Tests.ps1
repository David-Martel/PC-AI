#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }
<#
    Why these tests exist: the stale-artifact sweeper deletes directories, so every rule that keeps a directory alive needs a
    fixture that fails when the rule is removed, and the delete itself must be shown to free what it reports and to touch
    nothing else. Fixtures are real git repositories and real junctions and hardlinks in a temp folder (no filesystem mocks),
    back-dated with explicit timestamps, with -Now passed so the clock never decides a result.

    Positive controls (each guards a check that could pass vacuously):
      * the 'regenerable' fixture must really be removed, or every "kept" assertion below proves nothing;
      * a hardlink pair inside the tree must count as reclaimable, or a scanner that calls every link shared would pass;
      * a junction target must survive the delete, or a delete that follows links would pass the cheaper checks;
      * Report mode must leave the tree in place, then Apply must remove it, so "nothing deleted" is not just "nothing ran".

    These tests are Windows-only (junctions, mklink, Win32 file APIs); they skip elsewhere.
    Code: Tools/SystemScripts/Machine/StaleArtifactSweep.psm1 and Invoke-StaleArtifactSweep.ps1.
    Policy and design: docs/STALE_ARTIFACT_SWEEP.md.
#>

BeforeDiscovery {
    $script:OnWindows = ([Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT)
}

BeforeAll {
    $script:MachineDir = Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine'
    if (-not (Test-Path (Join-Path $script:MachineDir 'StaleArtifactSweep.psm1'))) { $script:MachineDir = $PSScriptRoot }
    if ([Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT) {
        Import-Module (Join-Path $script:MachineDir 'StaleArtifactSweep.psm1') -Force
        Mock Get-CimInstance -ModuleName StaleArtifactSweep {
            [pscustomobject]@{ CommandLine = 'unrelated.exe'; ExecutablePath = $null }
        }
        $script:Git = (Get-Command git -ErrorAction Stop).Source
        $script:Pwsh = (Get-Process -Id $PID).Path
        $script:Root = Join-Path ([IO.Path]::GetTempPath()) ('sweep-test-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
        New-Item -ItemType Directory -Path $script:Root | Out-Null
        $script:Old = [datetime]::UtcNow.AddDays(-100)
        $script:Now = [datetime]::UtcNow
        # Every direct call to Remove-StaleArtifact supplies a log path, as the CLI does: a removal without one is refused.
        $script:TestLog = Join-Path $script:Root 'direct-calls\apply.jsonl'
    }

    function Set-Age {
        param([string]$Path, [datetime]$When)
        foreach ($f in Get-ChildItem -LiteralPath $Path -Recurse -Force -ErrorAction SilentlyContinue | Where-Object { $_.FullName -notmatch '\\\.git(\\|$)' }) { $f.LastWriteTimeUtc = $When }
        (Get-Item -LiteralPath $Path -Force).LastWriteTimeUtc = $When
    }
    function New-FixtureRepo {
        # A Rust repo whose target/ holds a 2 MB artifact. Every file is back-dated to $When so only the tested rule varies.
        param([string]$Name, [switch]$IgnoreTarget, [datetime]$When = $script:Old, [string]$Under = $script:Root)
        $repo = Join-Path $Under $Name
        New-Item -ItemType Directory -Path "$repo\src", "$repo\target\debug" -Force | Out-Null
        Set-Content "$repo\Cargo.toml" '[package]'
        Set-Content "$repo\src\lib.rs" '// x'
        Set-Content "$repo\target\CACHEDIR.TAG" 'Signature: 8a477f597d28d172789f06886806bc55'
        [IO.File]::WriteAllBytes("$repo\target\debug\big.bin", (New-Object byte[] (2MB)))
        if ($IgnoreTarget) { Set-Content "$repo\.gitignore" 'target/' }
        $iso = $When.ToString('s') + 'Z'
        $env:GIT_AUTHOR_DATE = $iso; $env:GIT_COMMITTER_DATE = $iso
        & $script:Git -C $repo init -q 2>&1 | Out-Null
        & $script:Git -C $repo -c user.name=t -c user.email=t@example.invalid add -A 2>&1 | Out-Null
        & $script:Git -C $repo -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false commit -q -m fixture 2>&1 | Out-Null
        Remove-Item Env:GIT_AUTHOR_DATE, Env:GIT_COMMITTER_DATE
        Set-Age -Path $repo -When $When
        $repo
    }
    function Find-One { param($Repo) @(Find-StaleBuildOutput -Roots $Repo -MinAgeDays 30 -Now $script:Now -ProcessCommandLine @() | Where-Object { $_.Path -eq (Join-Path $Repo 'target') })[0] }

    function Invoke-Sweep {
        param([string[]]$Arguments)

        # Keep the child away from host temp roots and use a stable process snapshot.
        $parameters = @{}
        for ($index = 0; $index -lt $Arguments.Count; $index++) {
            $name = $Arguments[$index].Substring(1)
            if ($name -in @('SkipProcessScan', 'WhatIf')) { $parameters[$name] = $true }
            else { $parameters[$name] = $Arguments[++$index] }
        }
        # Report mode now writes only inside -ReportDir; default it to the report's own folder unless a test sets it.
        if ($parameters['Mode'] -eq 'Report' -and $parameters.ContainsKey('ReportPath') -and -not $parameters.ContainsKey('ReportDir')) {
            $parameters['ReportDir'] = Split-Path -Parent $parameters['ReportPath']
        }
        $fixture = @{
            Root = $script:Root
            EntryPoint = Join-Path $script:MachineDir 'Invoke-StaleArtifactSweep.ps1'
            Parameters = $parameters
        }
        $payload = [System.Management.Automation.PSSerializer]::Serialize($fixture)
        $encodedPayload = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($payload))
        $command = @"
`$fixture = [System.Management.Automation.PSSerializer]::Deserialize([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('$encodedPayload')))
`$env:TEMP = Join-Path `$fixture.Root 'isolated-temp'
`$env:LOCALAPPDATA = Join-Path `$fixture.Root 'isolated-appdata'
function Get-CimInstance {
    [CmdletBinding()]
    param([string]`$ClassName)
    [pscustomobject]@{ CommandLine = 'unrelated.exe'; ExecutablePath = `$null }
}
`$parameters = `$fixture.Parameters
& `$fixture.EntryPoint @parameters
exit `$LASTEXITCODE
"@
        $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($command))
        $out = & $script:Pwsh -NoProfile -NonInteractive -EncodedCommand $encoded 2>&1
        [pscustomobject]@{ Exit = $LASTEXITCODE; Out = ($out | Out-String) }
    }
}

AfterAll {
    if ([Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT) {
        # Remove junctions first so nothing is deleted through them.
        Get-ChildItem $script:Root -Recurse -Directory -Force -ErrorAction SilentlyContinue | Where-Object { $_.Attributes -band 'ReparsePoint' } | ForEach-Object { cmd /c rmdir "`"$($_.FullName)`"" | Out-Null }
        Remove-Item $script:Root -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Describe 'Find-StaleBuildOutput classification' -Skip:(-not $script:OnWindows) {
    It 'marks an old, git-ignored Rust target as regenerable and sizes it' {
        # Why: this is the one class the sweeper may delete; if it is misclassified nothing else matters.
        $r = New-FixtureRepo -Name 'old-ignored' -IgnoreTarget
        $i = Find-One $r
        $i.Class | Should -Be 'regenerable'
        $i.Kind | Should -Be 'rust-target'
        $i.ReclaimGB | Should -BeGreaterThan 0.0015   # 2 MB
        $i.IdleDays | Should -BeGreaterThan 90
    }
    It 'keeps a target that git does not ignore' {
        # Why: an un-ignored target/ may be tracked content; deleting it would show up as a mass deletion in git status.
        $r = New-FixtureRepo -Name 'old-not-ignored'
        (Find-One $r).Class | Should -Be 'not-ignored'
    }
    It 'keeps a target in a recently committed repository' {
        # Why: the 30-day rule. -Now is fixed so a fixture committed 5 days ago must read as active, not stale.
        $r = New-FixtureRepo -Name 'recent' -IgnoreTarget -When $script:Now.AddDays(-5)
        (Find-One $r).Class | Should -Be 'active'
    }
    It 'keeps a target whose source was edited recently even if the last commit is old' {
        # Why: uncommitted work is activity. Without this rule a repo with a 100-day-old commit and a dirty tree loses its build cache.
        $r = New-FixtureRepo -Name 'edited' -IgnoreTarget
        (Get-Item "$r\src\lib.rs").LastWriteTimeUtc = $script:Now.AddDays(-2)
        (Find-One $r).Class | Should -Be 'active'
    }
    It 'keeps anything under an evidence, preserve or backup path, including compound names' {
        # Why: custody trees hold venvs and targets that are part of the preserved record (ms01 gen7-offload, super-nuc full-snapshot).
        $ev = Join-Path $script:Root 'codedev-evidence'
        New-Item -ItemType Directory $ev | Out-Null
        $r = New-FixtureRepo -Name 'inside-evidence' -IgnoreTarget -Under $ev
        (Find-One $r).Class | Should -Be 'protected'
    }
    It 'does not treat a directory named target as build output without Cargo.toml beside it' {
        # Why: the marker is what separates build output from a user folder that happens to be called target.
        $p = Join-Path $script:Root 'not-rust'
        New-Item -ItemType Directory "$p\target\debug" -Force | Out-Null
        [IO.File]::WriteAllBytes("$p\target\debug\x.bin", (New-Object byte[] 1024))
        @(Find-StaleBuildOutput -Roots $p -Now $script:Now -ProcessCommandLine @() | Where-Object { $_.Path -eq "$p\target" }).Count | Should -Be 0
    }
    It 'recognises vcpkg buildtrees only beside .vcpkg-root, and ignores clock-skewed future timestamps' {
        # Why: vcpkg buildtrees on dtm-work held 24.7 GB untouched since 2023, but one file dated 2031 made every
        # age check read "active". Future dates must not count as activity; the marker must exist.
        $v = Join-Path $script:Root 'vcpkg-like'
        New-Item -ItemType Directory "$v\buildtrees\port" -Force | Out-Null
        Set-Content "$v\.vcpkg-root" ''
        Set-Content "$v\.gitignore" 'buildtrees/'
        [IO.File]::WriteAllBytes("$v\buildtrees\port\obj.bin", (New-Object byte[] (2MB)))
        $iso = $script:Old.ToString('s') + 'Z'; $env:GIT_AUTHOR_DATE = $iso; $env:GIT_COMMITTER_DATE = $iso
        & $script:Git -C $v init -q 2>&1 | Out-Null
        & $script:Git -C $v -c user.name=t -c user.email=t@example.invalid add -A 2>&1 | Out-Null
        & $script:Git -C $v -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false commit -q -m f 2>&1 | Out-Null
        Remove-Item Env:GIT_AUTHOR_DATE, Env:GIT_COMMITTER_DATE
        Set-Age -Path $v -When $script:Old
        (Get-Item "$v\buildtrees\port\obj.bin").LastWriteTimeUtc = [datetime]::UtcNow.AddYears(5)
        $i = @(Find-StaleBuildOutput -Roots $v -Now $script:Now -ProcessCommandLine @() | Where-Object Kind -eq 'vcpkg-buildtrees')
        $i.Count | Should -Be 1
        $i[0].Class | Should -Be 'regenerable'
        # no marker -> not build output
        Remove-Item "$v\.vcpkg-root"
        @(Find-StaleBuildOutput -Roots $v -Now $script:Now -ProcessCommandLine @() | Where-Object Kind -eq 'vcpkg-buildtrees').Count | Should -Be 0
    }
    It 'refuses a cloud-synced root outright' {
        { Find-StaleBuildOutput -Roots 'C:\Users\x\OneDrive\work' } | Should -Throw '*cloud-synced*'
    }
}

Describe 'alias-aware sizing' -Skip:(-not $script:OnWindows) {
    It 'reports a hardlink whose other name is outside the tree as shared, not reclaimable' {
        # Why: deleting one name of a hardlinked file frees nothing; counting it would overstate the win (dedup aliasing trap).
        $r = New-FixtureRepo -Name 'hardlinked' -IgnoreTarget
        $outside = Join-Path $r 'keep-me.bin'
        $big = Join-Path $r 'target\debug\shared.bin'
        [IO.File]::WriteAllBytes($big, (New-Object byte[] (3MB)))
        cmd /c mklink /H "`"$outside`"" "`"$big`"" | Out-Null
        Set-Age -Path $r -When $script:Old
        $i = Find-One $r
        $i.SharedGB | Should -BeGreaterThan 0.0025          # 3 MB held only by the outside name too
        $i.ReclaimGB | Should -BeLessThan 0.0030            # only the 2 MB big.bin frees space
    }
    It 'counts a hardlink pair that lives entirely inside the tree once and as reclaimable' {
        # Positive control for the check above: without it a scanner that marks every link as shared would pass.
        $r = New-FixtureRepo -Name 'inner-pair' -IgnoreTarget
        $a = Join-Path $r 'target\debug\a.bin'; $b = Join-Path $r 'target\debug\b.bin'
        [IO.File]::WriteAllBytes($a, (New-Object byte[] (3MB)))
        cmd /c mklink /H "`"$b`"" "`"$a`"" | Out-Null
        Set-Age -Path $r -When $script:Old
        $i = Find-One $r
        $i.SharedGB | Should -Be 0
        $i.ReclaimGB | Should -BeGreaterThan 0.0045         # 2 MB + 3 MB once
        $i.ReclaimGB | Should -BeLessThan 0.0055
    }
}

Describe 'Remove-StaleArtifact on build output' -Skip:(-not $script:OnWindows) {
    It 'removes the regenerable target and nothing else' {
        # Why: the positive control. It must delete, and the sibling repos'' targets must still be there afterwards.
        $dir = Join-Path $script:Root 'del-set'; New-Item -ItemType Directory $dir | Out-Null
        $keepA = New-FixtureRepo -Name 'keep-notignored' -Under $dir
        $keepB = New-FixtureRepo -Name 'keep-recent' -IgnoreTarget -When $script:Now.AddDays(-2) -Under $dir
        $gone = New-FixtureRepo -Name 'del-target' -IgnoreTarget -Under $dir
        $items = @(Find-StaleBuildOutput -Roots $dir -MinAgeDays 30 -Now $script:Now -ProcessCommandLine @() | Where-Object { $_.Class -eq 'regenerable' })
        $items.Count | Should -Be 1
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $items -Roots $dir -MinAgeDays 30 -Now $script:Now)
        $res[0].Result | Should -Be 'deleted'
        Test-Path "$gone\target" | Should -BeFalse
        Test-Path "$gone\src\lib.rs" | Should -BeTrue
        Test-Path "$keepA\target\debug\big.bin" | Should -BeTrue
        Test-Path "$keepB\target\debug\big.bin" | Should -BeTrue
        Get-ChildItem $dir -Directory -Recurse -Force | Where-Object Name -like '*.sweep-*' | Should -BeNullOrEmpty
    }
    It 'deletes a junction inside the target without touching what it points at' {
        # Why: T:\RustCache redirects are junctions; following one would wipe the real shared cache.
        $r = New-FixtureRepo -Name 'with-junction' -IgnoreTarget
        $sentinelDir = Join-Path $script:Root 'sentinel-dir'
        New-Item -ItemType Directory $sentinelDir | Out-Null
        Set-Content "$sentinelDir\keep.txt" 'must survive'
        cmd /c mklink /J "`"$r\target\debug\deps`"" "`"$sentinelDir`"" | Out-Null
        Set-Age -Path $r -When $script:Old
        $items = @(Find-StaleBuildOutput -Roots $r -MinAgeDays 30 -Now $script:Now -ProcessCommandLine @() | Where-Object { $_.Class -eq 'regenerable' })
        $items.Count | Should -Be 1
        (Remove-StaleArtifact -LogPath $script:TestLog -Items $items -Roots $r -MinAgeDays 30 -Now $script:Now)[0].Result | Should -Be 'deleted'
        Test-Path "$r\target" | Should -BeFalse
        Get-Content "$sentinelDir\keep.txt" | Should -Be 'must survive'
    }
    It 'skips a target that has an open file and leaves it intact' {
        # Why: the rename-first design. An in-use tree must be skipped whole, never half-deleted.
        $r = New-FixtureRepo -Name 'in-use' -IgnoreTarget
        $items = @(Find-StaleBuildOutput -Roots $r -MinAgeDays 30 -Now $script:Now -ProcessCommandLine @() | Where-Object { $_.Class -eq 'regenerable' })
        $fs = [IO.File]::Open("$r\target\debug\big.bin", 'Open', 'Read', 'None')
        try { $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $items -Roots $r -MinAgeDays 30 -Now $script:Now) }
        finally { $fs.Dispose() }
        $res[0].Result | Should -BeLike 'skipped*'
        Test-Path "$r\target\debug\big.bin" | Should -BeTrue
    }
    It 'rechecks at delete time and skips an item that became active after the report' {
        # Why: reports age. A stale report must not authorise a delete the rules would now refuse.
        $r = New-FixtureRepo -Name 'went-active' -IgnoreTarget
        $items = @(Find-StaleBuildOutput -Roots $r -MinAgeDays 30 -Now $script:Now -ProcessCommandLine @() | Where-Object { $_.Class -eq 'regenerable' })
        Set-Content "$r\src\lib.rs" '// edited just now'
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $items -Roots $r -MinAgeDays 30)
        $res[0].Result | Should -BeLike 'skipped: class is now active'
        Test-Path "$r\target\debug\big.bin" | Should -BeTrue
    }
}

Describe 'Stale artifact Apply process inventory' -Skip:(-not $script:OnWindows) {
    BeforeAll {
        $script:InventoryRepo = New-FixtureRepo -Name 'process-inventory' -IgnoreTarget
        $script:InventoryItem = Find-One $script:InventoryRepo
    }

    # Protects: a failed or unusable Windows process inventory cannot authorize Apply.
    # Detects: a failed query falling through to an eligible removal decision.
    # Needs: Windows native scanner, Pester, a disposable Git fixture, and a stubbed CIM response.
    # Breadcrumb: Tools/SystemScripts/Machine/StaleArtifactSweep.psm1
    It 'refuses a valid candidate without a usable process inventory (<Scenario>)' -ForEach @(
        @{ Scenario = 'query failure'; Inventory = { throw 'fixture process provider failure' } }
        @{ Scenario = 'no rows'; Inventory = { } }
        @{ Scenario = 'blank fields'; Inventory = { [pscustomobject]@{ CommandLine = $null; ExecutablePath = $null } } }
    ) {
        Mock Get-CimInstance -ModuleName StaleArtifactSweep -MockWith $Inventory
        $result = Remove-StaleArtifact -LogPath $script:TestLog -Items $script:InventoryItem -Roots $script:InventoryRepo -Now $script:Now -WhatIf
        $result.Result | Should -Be 'refused: running process inventory unavailable'
        $result.FreedGB | Should -Be 0
        Test-Path (Join-Path $script:InventoryItem.Path 'debug/big.bin') | Should -BeTrue
    }

    # Protects: the same candidate reaches the removal gate after a usable inventory succeeds.
    # Detects: a refusal that also blocks valid scans with an unrelated running process.
    # Needs: Windows native scanner, Pester, a disposable Git fixture, and a stubbed CIM response.
    # Breadcrumb: Tools/SystemScripts/Machine/StaleArtifactSweep.psm1
    It 'previews an eligible candidate with a usable process inventory' {
        Mock Get-CimInstance -ModuleName StaleArtifactSweep {
            [pscustomobject]@{ CommandLine = 'unrelated.exe'; ExecutablePath = $null }
        }
        $result = Remove-StaleArtifact -LogPath $script:TestLog -Items $script:InventoryItem -Roots $script:InventoryRepo -Now $script:Now -WhatIf
        $result.Result | Should -Be 'whatif'
        $result.FreedGB | Should -Be 0
        Test-Path (Join-Path $script:InventoryItem.Path 'debug/big.bin') | Should -BeTrue
    }

    # Protects: a process appearing during candidate discovery still protects its build output.
    # Detects: Apply snapshots before discovering candidates or drops executable-path matches.
    # Needs: Windows Pester, a disposable Git fixture, and controlled discovery and CIM timing.
    # Breadcrumb: Tools/SystemScripts/Machine/StaleArtifactSweep.psm1
    It 'protects a build tree named by an executable only after discovery' {
        $script:InventoryScanFinished = $false
        Mock Find-StaleBuildOutput -ModuleName StaleArtifactSweep {
            $script:InventoryScanFinished = $true
            $script:InventoryItem
        }
        Mock Get-CimInstance -ModuleName StaleArtifactSweep {
            $executable = if ($script:InventoryScanFinished) {
                Join-Path $script:InventoryItem.Path 'debug/fixture.exe'
            } else { 'unrelated.exe' }
            [pscustomobject]@{ CommandLine = $null; ExecutablePath = $executable }
        }
        $result = Remove-StaleArtifact -LogPath $script:TestLog -Items $script:InventoryItem -Roots $script:InventoryRepo -Now $script:Now -WhatIf
        $result.Result | Should -Be 'skipped: class is now active'
        Test-Path (Join-Path $script:InventoryItem.Path 'debug/big.bin') | Should -BeTrue
    }
}

Describe 'Find-StaleTempEntry' -Skip:(-not $script:OnWindows) {
    BeforeAll {
        $script:Tmp = Join-Path $script:Root 'tmp-area'
        New-Item -ItemType Directory $script:Tmp | Out-Null
        function New-TempEntry { param($Name, [int]$Bytes = 2MB, [datetime]$When = $script:Old)
            $p = Join-Path $script:Tmp $Name; New-Item -ItemType Directory $p | Out-Null
            [IO.File]::WriteAllBytes("$p\data.bin", (New-Object byte[] $Bytes)); Set-Age -Path $p -When $When; $p }
        $script:TOld = New-TempEntry 'stale-build-dir'
        $script:TNew = New-TempEntry 'fresh-dir' -When $script:Now.AddDays(-1)
        $script:TSmall = New-TempEntry 'tiny-dir' -Bytes 100
        $script:TKeep = New-TempEntry 'preserve-me'
        $script:TTool = New-TempEntry 'uv-cache'
        $script:TGit = New-TempEntry 'has-repo'
        & $script:Git -C $script:TGit init -q 2>&1 | Out-Null
        Set-Age -Path $script:TGit -When $script:Old
        $script:TSentinel = Join-Path $script:Root 'temp-sentinel'; New-Item -ItemType Directory $script:TSentinel | Out-Null; Set-Content "$script:TSentinel\keep.txt" 'x'
        cmd /c mklink /J "`"$script:Tmp\link-dir`"" "`"$script:TSentinel`"" | Out-Null
        $script:TFile = Join-Path $script:Tmp 'old.dmp'; [IO.File]::WriteAllBytes($script:TFile, (New-Object byte[] (2MB))); (Get-Item $script:TFile).LastWriteTimeUtc = $script:Old
        $script:TArchives = 'work.tgz', 'work.tar.gz', 'export.ZIP', 'fix.patch' | ForEach-Object {
            $p = Join-Path $script:Tmp $_; [IO.File]::WriteAllBytes($p, (New-Object byte[] (2MB))); (Get-Item $p).LastWriteTimeUtc = $script:Old; $p }
        $script:TEntries = @(Find-StaleTempEntry -Paths $script:Tmp -MinAgeDays 7 -Now $script:Now -ProcessCommandLine @())
        # Pester runs BeforeAll and It in different scopes, so a helper function would not see $script: state; use a map instead.
        $script:TClass = @{}; foreach ($e in $script:TEntries) { $script:TClass[(Split-Path -Leaf $e.Path)] = $e.Class }
    }
    It 'marks an old, large, plain directory and an old large file as regenerable' {
        $script:TClass['stale-build-dir'] | Should -Be 'regenerable'
        $script:TClass['old.dmp'] | Should -Be 'regenerable'
    }
    It 'keeps recent, tiny, preserved-name, git-holding and linked entries, each for its own reason' {
        # Why: each is a rule from the 2026-12-07 reclaim run that protected real work (unpushed repos in %TEMP%, kept artifacts).
        $script:TClass['fresh-dir'] | Should -Be 'active'
        $script:TClass['tiny-dir'] | Should -Be 'small'
        $script:TClass['preserve-me'] | Should -Be 'protected'
        # Why: uv-cache, WinGet, DockerDesktop, claude, msdtc, chocolatey, codex-uv-cache are on disk-reclaim's skip list.
        $script:TClass['uv-cache'] | Should -Be 'protected'
        $script:TClass['has-repo'] | Should -Be 'has-git'
        $script:TClass['link-dir'] | Should -Be 'link'
    }
    It 'keeps loose archives and patches, which can be the only copy of a source tree' {
        # Why: on 2026-12-24 a report on dtm-work marked su-act.tgz, an archive of a whole repository checkout, as regenerable.
        foreach ($a in $script:TArchives) { $script:TClass[(Split-Path -Leaf $a)] | Should -Be 'archive' -Because $a }
    }
    It 'deletes only the regenerable entries and never follows the junction' {
        $items = @($script:TEntries | Where-Object Class -eq 'regenerable')
        $items.Count | Should -Be 2
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $items -TempPaths $script:Tmp -TempMinAgeDays 7 -Now $script:Now)
        ($res.Result | Sort-Object -Unique) | Should -Be 'deleted'
        Test-Path $script:TOld | Should -BeFalse
        Test-Path $script:TFile | Should -BeFalse
        foreach ($keep in @($script:TNew, $script:TKeep, $script:TGit, $script:TSmall, "$script:Tmp\link-dir") + $script:TArchives) { Test-Path $keep | Should -BeTrue }
        Get-Content "$script:TSentinel\keep.txt" | Should -Be 'x'
    }
}

Describe 'Docker plan (report only)' -Skip:(-not $script:OnWindows) {
    BeforeAll {
        function New-FakeDocker {
            # A docker.cmd that records its arguments and prints canned answers, so no daemon is needed or touched.
            param([string[]]$Containers, [string[]]$Volumes)
            $d = Join-Path $script:Root ('fakedocker-' + [guid]::NewGuid().ToString('N').Substring(0, 6)); New-Item -ItemType Directory $d | Out-Null
            Set-Content "$d\ps.txt" $Containers; Set-Content "$d\vols.txt" $Volumes; Set-Content "$d\calls.log" ''
            @'
@echo off
echo %*>>"%~dp0calls.log"
if "%1"=="ps" (type "%~dp0ps.txt" & exit /b 0)
if "%1"=="system" (echo {"Type":"Images","Size":"1GB"} & exit /b 0)
if "%1"=="images" (echo abc123 & exit /b 0)
if "%1"=="volume" if "%2"=="ls" (type "%~dp0vols.txt" & exit /b 0)
exit /b 0
'@ | Set-Content "$d\docker.cmd" -Encoding ASCII
            $d
        }
        $script:Hex = ('a' * 64)
    }
    It 'refuses a runner engine and plans nothing' {
        # Why: ms01 and dtm-work run CI runners in Docker; pruning there is the runner steward's call.
        $f = New-FakeDocker -Containers 'vigil-runner-1', 'redis' -Volumes $script:Hex
        $plan = Get-StaleDockerPlan -DockerPath "$f\docker.cmd"
        $plan.Available | Should -BeFalse
        $plan.Skipped | Should -BeLike 'runner engine*'
        (Get-Content "$f\calls.log" -Raw) | Should -Not -Match 'prune'
    }
    It 'plans only anonymous volumes and runs no mutating command (Docker is report-only)' {
        # Why: named volumes hold database data, and Apply must never change Docker until the objects and engine are bound to a report.
        $f = New-FakeDocker -Containers 'redis' -Volumes $script:Hex, 'pgdata'
        $plan = Get-StaleDockerPlan -DockerPath "$f\docker.cmd"
        $plan.Available | Should -BeTrue
        $plan.AnonymousVolumes | Should -Be @($script:Hex)
        $calls = Get-Content "$f\calls.log" -Raw
        $calls | Should -Not -Match 'prune'
        $calls | Should -Not -Match 'volume rm'
        Get-Command Invoke-StaleDockerPrune -ErrorAction SilentlyContinue | Should -BeNullOrEmpty
    }
    It 'reports a missing docker as skipped, not as an error' {
        (Get-StaleDockerPlan -DockerPath 'definitely-not-docker-xyz').Skipped | Should -Be 'docker not found'
    }
}

Describe 'Invoke-StaleArtifactSweep.ps1 (black box)' -Skip:(-not $script:OnWindows) {
    BeforeAll {
        $script:BB = Join-Path $script:Root 'bb'; New-Item -ItemType Directory $script:BB | Out-Null
    }
    It 'Report writes a schema-checked report, finds the item and deletes nothing' {
        # Why: "Report never deletes" is the safety contract of the monthly task; the tree must still be there afterwards.
        $r = New-FixtureRepo -Name 'bb-report' -IgnoreTarget -Under $script:BB
        $rp = Join-Path $script:Root 'report-1.json'
        $res = Invoke-Sweep @('-Mode', 'Report', '-Roots', $script:BB, '-Category', 'BuildOutput', '-ReportPath', $rp, '-SkipProcessScan')
        $res.Exit | Should -Be 0
        $rep = Get-Content $rp -Raw | ConvertFrom-Json
        $rep.schema | Should -Be 'pcai.stale-sweep/1'
        $rep.host | Should -Be $env:COMPUTERNAME
        $rep.mode | Should -Be 'Report'
        $hit = @($rep.items | Where-Object { $_.Path -eq "$r\target" })
        $hit.Count | Should -Be 1
        $hit[0].Class | Should -Be 'regenerable'
        $rep.totals.regenerableItems | Should -BeGreaterOrEqual 1
        Test-Path "$r\target\debug\big.bin" | Should -BeTrue
    }

    # Protects: Report mode on a host (or category) with nothing regenerable. The totals were computed with Measure-Object -Sum,
    #           whose .Sum does not exist on an empty list under Set-StrictMode -Version Latest (gemini review of #507 at 06aad530).
    # Detects: the monthly report task failing on exactly the hosts that are already clean. Needs: Windows pwsh, an empty root.
    # Positive control: the report-1 test above shows the same totals are produced when there is something to report.
    It 'Report on a root with nothing regenerable succeeds and reports zero totals' {
        $empty = Join-Path $script:BB 'bb-empty-root'; New-Item -ItemType Directory $empty | Out-Null
        $rp = Join-Path $script:Root 'report-empty.json'
        $res = Invoke-Sweep @('-Mode', 'Report', '-Roots', $empty, '-Category', 'BuildOutput', '-ReportPath', $rp, '-SkipProcessScan')
        $res.Exit | Should -Be 0 -Because $res.Out
        $res.Out | Should -Match 'regenerable: 0.00 GB in 0 items'
        $rep = Get-Content $rp -Raw | ConvertFrom-Json
        $rep.totals.regenerableItems | Should -Be 0
        $rep.totals.regenerableGB | Should -Be 0
        $rep.totals.scannedItems | Should -Be 0
    }

    # Protects: the report-only process-scan override is refused by the Apply CLI.
    # Detects: the CLI accepting a switch that bypasses fresh process inventory.
    # Needs: Windows pwsh, a disposable Git fixture, and an isolated child process.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-StaleArtifactSweep.ps1
    It 'rejects the process scan override in Apply' {
        $repo = New-FixtureRepo -Name 'bb-process-override' -IgnoreTarget -Under $script:BB
        $report = Join-Path $script:Root 'process-override.json'
        (Invoke-Sweep @('-Mode', 'Report', '-Roots', $repo, '-Category', 'BuildOutput', '-ReportPath', $report, '-SkipProcessScan')).Exit | Should -Be 0
        $logs = Join-Path $script:Root 'process-override-logs'
        $result = Invoke-Sweep @('-Mode', 'Apply', '-Roots', $repo, '-Category', 'BuildOutput', '-ReportPath', $report, '-ReportDir', $logs, '-SkipProcessScan', '-WhatIf')
        $result.Exit | Should -Be 2 -Because $result.Out
        $result.Out | Should -Match '-SkipProcessScan is only supported in Report mode'
        Test-Path -LiteralPath $logs | Should -BeFalse
        Test-Path -LiteralPath (Join-Path $repo 'target/debug/big.bin') | Should -BeTrue
    }
    It 'Apply removes the regenerable item from the report and keeps the active one' {
        $old = New-FixtureRepo -Name 'bb-apply-old' -IgnoreTarget -Under $script:BB
        $new = New-FixtureRepo -Name 'bb-apply-new' -IgnoreTarget -When $script:Now.AddDays(-1) -Under $script:BB
        $rp = Join-Path $script:Root 'report-2.json'
        (Invoke-Sweep @('-Mode', 'Report', '-Roots', $script:BB, '-Category', 'BuildOutput', '-ReportPath', $rp, '-SkipProcessScan')).Exit | Should -Be 0
        $res = Invoke-Sweep @('-Mode', 'Apply', '-Roots', $script:BB, '-ReportPath', $rp, '-ReportDir', (Join-Path $script:Root 'logs'))
        $res.Exit | Should -Be 0
        $res.Out | Should -Match 'freed:'
        Test-Path "$old\target" | Should -BeFalse
        Test-Path "$new\target\debug\big.bin" | Should -BeTrue
        Get-ChildItem (Join-Path $script:Root 'logs') -Filter 'apply-*.jsonl' | Should -Not -BeNullOrEmpty
    }
    It 'Apply exits 2 and deletes nothing without a report, with a stale report, or with another host''s report' {
        $r = New-FixtureRepo -Name 'bb-refuse' -IgnoreTarget -Under $script:BB
        $rp = Join-Path $script:Root 'report-3.json'
        (Invoke-Sweep @('-Mode', 'Report', '-Roots', "$script:BB\bb-refuse", '-Category', 'BuildOutput', '-ReportPath', $rp, '-SkipProcessScan')).Exit | Should -Be 0
        (Invoke-Sweep @('-Mode', 'Apply')).Exit | Should -Be 2
        $rep = Get-Content $rp -Raw | ConvertFrom-Json
        $rep.generatedUtc = [datetime]::UtcNow.AddDays(-30).ToString('o')
        $rep | ConvertTo-Json -Depth 8 | Set-Content $rp
        (Invoke-Sweep @('-Mode', 'Apply', '-ReportPath', $rp)).Exit | Should -Be 2
        $rep.generatedUtc = [datetime]::UtcNow.ToString('o'); $rep.host = 'SOME-OTHER-HOST'
        $rep | ConvertTo-Json -Depth 8 | Set-Content $rp
        (Invoke-Sweep @('-Mode', 'Apply', '-ReportPath', $rp)).Exit | Should -Be 2
        Test-Path "$r\target\debug\big.bin" | Should -BeTrue
    }
}

Describe 'Register-StaleArtifactSweepTask.ps1' -Skip:(-not $script:OnWindows) {
    It 'plans a Report-only, S4U, four-weekly task and never mentions Apply' {
        # Why: the scheduled task is unattended. If it could pass -Mode Apply it would delete without anyone reading a report.
        $json = & $script:Pwsh -NoProfile -NonInteractive -File (Join-Path $script:MachineDir 'Register-StaleArtifactSweepTask.ps1') -DefinitionOnly -DeployedRoot (Join-Path $script:Root 'no-launcher')
        $d = $json | ConvertFrom-Json
        $d.Mode | Should -Be 'Report'
        $d.Argument | Should -Match '-Mode Report'
        $d.Argument | Should -Not -Match 'Apply'
        $d.LogonType | Should -Be 'S4U'
        $d.WeeksInterval | Should -Be 4
        $d.ExecutionTimeLimitMinutes | Should -Be 120
    }
}

Describe 'Remove-StaleArtifact refuses what the report cannot be trusted with' -Skip:(-not $script:OnWindows) {
    # Each case answers one point of the 2026-12-08 codex review of this change: the report is a proposal, never authority.
    It 'refuses an item outside the allowed roots even if the report calls it regenerable' {
        # Why: a forged or stale report must not widen the roots. The outside tree is a perfectly good candidate on its own.
        $in = Join-Path $script:Root 'allowed-area'; New-Item -ItemType Directory $in | Out-Null
        $out = New-FixtureRepo -Name 'outside-the-roots' -IgnoreTarget
        $forged = @([pscustomobject]@{ Category = 'BuildOutput'; Kind = 'rust-target'; Path = "$out\target"; ReclaimGB = 0.002; Class = 'regenerable'; DirKey = '' })
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $forged -Roots $in -MinAgeDays 30 -Now $script:Now)
        $res[0].Result | Should -BeLike 'refused: outside*'
        Test-Path "$out\target\debug\big.bin" | Should -BeTrue
    }
    It 'refuses a path that reaches the root through a junction' {
        # Why: a reparse point between the root and the item means the item may live somewhere else entirely.
        $real = Join-Path $script:Root 'real-area'; New-Item -ItemType Directory $real | Out-Null
        $repo = New-FixtureRepo -Name 'behind-link' -IgnoreTarget -Under $real
        $rootWithLink = Join-Path $script:Root 'root-with-link'; New-Item -ItemType Directory $rootWithLink | Out-Null
        cmd /c mklink /J "`"$rootWithLink\hop`"" "`"$real`"" | Out-Null
        $forged = @([pscustomobject]@{ Category = 'BuildOutput'; Kind = 'rust-target'; Path = "$rootWithLink\hop\behind-link\target"; ReclaimGB = 0.002; Class = 'regenerable'; DirKey = '' })
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $forged -Roots $rootWithLink -MinAgeDays 30 -Now $script:Now)
        $res[0].Result | Should -BeLike 'refused: a reparse point*'
        Test-Path "$repo\target\debug\big.bin" | Should -BeTrue
    }
    It 'requires a recorded object identity even when the candidate still qualifies' {
        # Why: a missing, empty or non-string key cannot bind the report to the filesystem object.
        # Use WhatIf so the negative control can detect an accepted item without deleting it.
        $dir = Join-Path $script:Root 'unbound-area'; New-Item -ItemType Directory $dir | Out-Null
        $repo = New-FixtureRepo -Name 'unbound' -IgnoreTarget -Under $dir
        $params = @{ Roots = $dir; MinAgeDays = 30; Now = $script:Now }
        $items = @(Find-StaleBuildOutput @params -ProcessCommandLine @() | Where-Object Class -eq 'regenerable')
        $items.Count | Should -Be 1
        $item = $items[0]
        $item.DirKey | Should -Not -BeNullOrEmpty
        (Remove-StaleArtifact -LogPath $script:TestLog -Items @($item) @params -WhatIf).Result | Should -Be 'whatif'

        $item.DirKey = ''
        (Remove-StaleArtifact -LogPath $script:TestLog -Items @($item) @params -WhatIf).Result | Should -Be 'skipped: report object identity is missing or invalid'
        $item.DirKey = @('123', '456')
        (Remove-StaleArtifact -LogPath $script:TestLog -Items @($item) @params -WhatIf).Result | Should -Be 'skipped: report object identity is missing or invalid'
        $item.PSObject.Properties.Remove('DirKey')
        (Remove-StaleArtifact -LogPath $script:TestLog -Items @($item) @params -WhatIf).Result | Should -Be 'skipped: report object identity is missing or invalid'
        Test-Path "$repo\target\debug\big.bin" | Should -BeTrue
    }
    It 'skips when the path now names a different object than the report saw' {
        # Why: identity binding. The report recorded the directory's file ID; a replacement with the same name must not be deleted on the old verdict.
        $dir = Join-Path $script:Root 'swap-area'; New-Item -ItemType Directory $dir | Out-Null
        $r = New-FixtureRepo -Name 'swapped' -IgnoreTarget -Under $dir
        $items = @(Find-StaleBuildOutput -Roots $dir -MinAgeDays 30 -Now $script:Now -ProcessCommandLine @() | Where-Object Class -eq 'regenerable')
        $items.Count | Should -Be 1
        $items[0].DirKey | Should -Not -BeNullOrEmpty
        Rename-Item "$r\target" 'target-moved-away'
        New-Item -ItemType Directory "$r\target\debug" -Force | Out-Null
        Set-Content "$r\target\CACHEDIR.TAG" 'Signature: 8a477f597d28d172789f06886806bc55'
        [IO.File]::WriteAllBytes("$r\target\debug\replacement.bin", (New-Object byte[] (2MB)))
        Set-Age -Path "$r\target" -When $script:Old
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $items -Roots $dir -MinAgeDays 30 -Now $script:Now)
        $res[0].Result | Should -BeLike 'skipped: not the object*'
        Test-Path "$r\target\debug\replacement.bin" | Should -BeTrue
    }
    It 'treats a directory replaced by a junction as no longer a candidate and leaves the target alone' {
        $dir = Join-Path $script:Root 'relink-area'; New-Item -ItemType Directory $dir | Out-Null
        $r = New-FixtureRepo -Name 'relinked' -IgnoreTarget -Under $dir
        $items = @(Find-StaleBuildOutput -Roots $dir -MinAgeDays 30 -Now $script:Now -ProcessCommandLine @() | Where-Object Class -eq 'regenerable')
        $sentinel = Join-Path $script:Root 'relink-sentinel'; New-Item -ItemType Directory $sentinel | Out-Null; Set-Content "$sentinel\keep.txt" 'x'
        Rename-Item "$r\target" 'target-old'
        cmd /c mklink /J "`"$r\target`"" "`"$sentinel`"" | Out-Null
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $items -Roots $dir -MinAgeDays 30 -Now $script:Now)
        $res[0].Result | Should -BeLike 'skipped*'
        Get-Content "$sentinel\keep.txt" | Should -Be 'x'
    }
    It 'keeps a hardlinked file that has a name outside the tree, and a SYSTEM-attribute file, and reports partial' {
        # Why: deleting one name of a shared file, or clearing a protected attribute, needs a custody decision the sweeper does not have.
        $r = New-FixtureRepo -Name 'shared-and-system' -IgnoreTarget
        $outside = Join-Path $r 'partner.bin'
        $linked = Join-Path $r 'target\debug\linked.bin'
        [IO.File]::WriteAllBytes($linked, (New-Object byte[] 4096)); cmd /c mklink /H "`"$outside`"" "`"$linked`"" | Out-Null
        $sys = Join-Path $r 'target\debug\sys.bin'; [IO.File]::WriteAllBytes($sys, (New-Object byte[] 4096)); (Get-Item $sys -Force).Attributes = 'System'
        Set-Age -Path $r -When $script:Old
        $items = @(Find-StaleBuildOutput -Roots $r -MinAgeDays 30 -Now $script:Now -ProcessCommandLine @() | Where-Object Class -eq 'regenerable')
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $items -Roots $r -MinAgeDays 30 -Now $script:Now)
        $res[0].Result | Should -BeLike 'partial*'
        Test-Path $linked | Should -BeTrue          # in-tree name of the shared file is kept
        Test-Path $outside | Should -BeTrue
        Test-Path $sys | Should -BeTrue
        Test-Path "$r\target\debug\big.bin" | Should -BeFalse   # positive control: the plain file in the same tree is gone
    }
    It 'previews with -WhatIf without renaming, deleting or logging' {
        $dir = Join-Path $script:Root 'whatif-area'; New-Item -ItemType Directory $dir | Out-Null
        $r = New-FixtureRepo -Name 'preview' -IgnoreTarget -Under $dir
        $items = @(Find-StaleBuildOutput -Roots $dir -MinAgeDays 30 -Now $script:Now -ProcessCommandLine @() | Where-Object Class -eq 'regenerable')
        $log = Join-Path $script:Root 'whatif.jsonl'
        $res = @(Remove-StaleArtifact -Items $items -Roots $dir -MinAgeDays 30 -Now $script:Now -LogPath $log -WhatIf)
        $res[0].Result | Should -Be 'whatif'
        Test-Path "$r\target\debug\big.bin" | Should -BeTrue
        Test-Path $log | Should -BeFalse
    }
}

Describe 'Invoke-StaleArtifactSweep.ps1 policy and preview (black box)' -Skip:(-not $script:OnWindows) {
    BeforeAll {
        $script:BB2 = Join-Path $script:Root 'bb2'; New-Item -ItemType Directory $script:BB2 | Out-Null
    }
    It 'Report -WhatIf scans and prints but writes no report and creates no directory' {
        $r = New-FixtureRepo -Name 'preview-report' -IgnoreTarget -Under $script:BB2
        $rd = Join-Path $script:Root 'never-created'
        $res = Invoke-Sweep @('-Mode', 'Report', '-Roots', "$script:BB2\preview-report", '-Category', 'BuildOutput', '-ReportDir', $rd, '-SkipProcessScan', '-WhatIf')
        $res.Exit | Should -Be 0
        $res.Out | Should -Match 'regenerable:'
        Test-Path $rd | Should -BeFalse
    }
    It 'Apply -WhatIf deletes nothing and creates no log directory' {
        $r = New-FixtureRepo -Name 'preview-apply' -IgnoreTarget -Under $script:BB2
        $rp = Join-Path $script:Root 'report-pa.json'
        (Invoke-Sweep @('-Mode', 'Report', '-Roots', "$script:BB2\preview-apply", '-Category', 'BuildOutput', '-ReportPath', $rp, '-SkipProcessScan')).Exit | Should -Be 0
        $ld = Join-Path $script:Root 'apply-whatif-logs'
        $res = Invoke-Sweep @('-Mode', 'Apply', '-Roots', "$script:BB2\preview-apply", '-ReportPath', $rp, '-ReportDir', $ld, '-WhatIf')
        $res.Exit | Should -Be 0
        Test-Path "$r\target\debug\big.bin" | Should -BeTrue
        Test-Path $ld | Should -BeFalse
    }
    It 'Apply ignores roots and age written into the report: a forged report cannot widen the policy' {
        # Why: roots, minAgeDays and tempMinAgeDays inside the report are attacker- or accident-controlled input.
        $mine = New-FixtureRepo -Name 'forge-allowed' -IgnoreTarget -Under $script:BB2
        $foreign = New-FixtureRepo -Name 'forge-foreign' -IgnoreTarget -Under $script:Root
        $recent = New-FixtureRepo -Name 'forge-recent' -IgnoreTarget -When $script:Now.AddDays(-1) -Under $script:BB2
        $rp = Join-Path $script:Root 'report-forge.json'
        (Invoke-Sweep @('-Mode', 'Report', '-Roots', $script:BB2, '-Category', 'BuildOutput', '-ReportPath', $rp, '-SkipProcessScan')).Exit | Should -Be 0
        $rep = Get-Content $rp -Raw | ConvertFrom-Json
        $rep.roots = @($script:Root); $rep.minAgeDays = 0
        $rep.items = @($rep.items) + [pscustomobject]@{ Category = 'BuildOutput'; Kind = 'rust-target'; Path = "$foreign\target"; ReclaimGB = 0.002; Class = 'regenerable'; DirKey = '' }
        foreach ($i in $rep.items) { if ($i.Path -eq "$recent\target") { $i.Class = 'regenerable' } }
        $rep | ConvertTo-Json -Depth 8 | Set-Content $rp
        $res = Invoke-Sweep @('-Mode', 'Apply', '-Roots', $script:BB2, '-ReportPath', $rp, '-ReportDir', (Join-Path $script:Root 'forge-logs'))
        $res.Exit | Should -Be 3                                  # the foreign entry was refused loudly
        Test-Path "$foreign\target\debug\big.bin" | Should -BeTrue   # outside the allowed roots
        Test-Path "$recent\target\debug\big.bin" | Should -BeTrue    # age policy is the command line's, not the report's
        Test-Path "$mine\target" | Should -BeFalse                   # positive control: the legitimate item was removed
    }
    It 'Apply does not touch Docker even when the report carries a plan and Docker is requested' {
        $r = New-FixtureRepo -Name 'docker-skip' -IgnoreTarget -Under $script:BB2
        $f = Join-Path $script:Root ('fakedocker-bb-' + [guid]::NewGuid().ToString('N').Substring(0, 6)); New-Item -ItemType Directory $f | Out-Null
        Set-Content "$f\calls.log" ''
        "@echo off`r`necho %*>>`"%~dp0calls.log`"`r`nif `"%1`"==`"ps`" (echo redis & exit /b 0)`r`nexit /b 0`r`n" | Set-Content "$f\docker.cmd" -Encoding ASCII
        $rp = Join-Path $script:Root 'report-docker.json'
        (Invoke-Sweep @('-Mode', 'Report', '-Roots', "$script:BB2\docker-skip", '-Category', 'BuildOutput,Docker', '-DockerPath', "$f\docker.cmd", '-ReportPath', $rp, '-SkipProcessScan')).Exit | Should -Be 0
        $before = (Get-Content "$f\calls.log" -Raw)
        $res = Invoke-Sweep @('-Mode', 'Apply', '-Roots', "$script:BB2\docker-skip", '-Category', 'BuildOutput,Docker', '-DockerPath', "$f\docker.cmd", '-ReportPath', $rp, '-ReportDir', (Join-Path $script:Root 'docker-logs'))
        $res.Exit | Should -Be 0
        (Get-Content "$f\calls.log" -Raw) | Should -Be $before     # no docker command ran during Apply
        Test-Path "$r\target" | Should -BeFalse
    }
}

Describe 'Remove-StaleArtifact custody hardening (2026-12-11 gemini and 2026-12-08 codex findings)' -Skip:(-not $script:OnWindows) {
    # Each case below fails on the pre-hardening code and passes on the fix. Items are previewed with -WhatIf wherever the
    # old code would otherwise delete, so a failing run never removes fixture data it should not.
    BeforeAll {
        function New-Junction {
            param([string]$Link, [string]$Target)
            cmd /c mklink /J "`"$Link`"" "`"$Target`"" | Out-Null
            if (-not (Test-Path -LiteralPath $Link)) { throw "junction fixture failed: $Link" }
        }
        function Get-OneItem {
            param([string]$Root)
            @(Find-StaleBuildOutput -Roots $Root -MinAgeDays 30 -Now $script:Now -ProcessCommandLine @() | Where-Object Class -eq 'regenerable')
        }
    }

    It 'refuses when the configured root itself is a junction (and the scanner reports nothing through it)' {
        # Why: the old ancestry walk stopped strictly below the root, so a root redirected elsewhere was trusted.
        $real = Join-Path $script:Root 'rootlink-real'; New-Item -ItemType Directory $real | Out-Null
        $repo = New-FixtureRepo -Name 'viaroot' -IgnoreTarget -Under $real
        $linkRoot = Join-Path $script:Root 'rootlink-link'; New-Junction -Link $linkRoot -Target $real
        @(Find-StaleBuildOutput -Roots $linkRoot -MinAgeDays 30 -Now $script:Now -ProcessCommandLine @()).Count | Should -Be 0
        $forged = @([pscustomobject]@{ Category = 'BuildOutput'; Kind = 'rust-target'; Path = "$linkRoot\viaroot\target"; ReclaimGB = 0.002; Class = 'regenerable'; DirKey = [StaleSweep.Fs]::DirKey("$repo\target") })
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $forged -Roots $linkRoot -MinAgeDays 30 -Now $script:Now -WhatIf)
        $res[0].Result | Should -BeLike 'refused: a reparse point*'
        Test-Path "$repo\target\debug\big.bin" | Should -BeTrue
    }
    It 'refuses when an ancestor of the configured root is a junction' {
        # Why: the root can sit behind a junction one level up; the whole chain to the drive root must be plain directories.
        $real = Join-Path $script:Root 'ancestor-real'; New-Item -ItemType Directory "$real\area" -Force | Out-Null
        $repo = New-FixtureRepo -Name 'viaancestor' -IgnoreTarget -Under "$real\area"
        $hop = Join-Path $script:Root 'ancestor-hop'; New-Junction -Link $hop -Target $real
        $forged = @([pscustomobject]@{ Category = 'BuildOutput'; Kind = 'rust-target'; Path = "$hop\area\viaancestor\target"; ReclaimGB = 0.002; Class = 'regenerable'; DirKey = [StaleSweep.Fs]::DirKey("$repo\target") })
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $forged -Roots "$hop\area" -MinAgeDays 30 -Now $script:Now -WhatIf)
        $res[0].Result | Should -BeLike 'refused: a reparse point*'
        Test-Path "$repo\target\debug\big.bin" | Should -BeTrue
    }
    It 'returns a refusal, not an exception, when an intermediate directory is missing' {
        $dir = Join-Path $script:Root 'missing-mid'; New-Item -ItemType Directory $dir | Out-Null
        $forged = @([pscustomobject]@{ Category = 'BuildOutput'; Kind = 'rust-target'; Path = "$dir\gone\target"; ReclaimGB = 0.002; Class = 'regenerable'; DirKey = 'abc' })
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $forged -Roots $dir -MinAgeDays 30 -Now $script:Now -WhatIf)
        $res[0].Result | Should -BeLike 'refused*'
    }
    It 'applies the same chain check to temp entries: a temp folder behind a junction is refused' {
        # Why: Temp entries used to skip the ancestry check entirely.
        $realTmp = Join-Path $script:Root 'tmplink-real'; New-Item -ItemType Directory $realTmp | Out-Null
        $entry = Join-Path $realTmp 'big-old-dir'; New-Item -ItemType Directory $entry | Out-Null
        [IO.File]::WriteAllBytes("$entry\data.bin", (New-Object byte[] (2MB))); Set-Age -Path $entry -When $script:Old
        $linkTmp = Join-Path $script:Root 'tmplink-link'; New-Junction -Link $linkTmp -Target $realTmp
        $forged = @([pscustomobject]@{ Category = 'Temp'; Kind = 'temp-dir'; Path = "$linkTmp\big-old-dir"; ReclaimGB = 0.002; Class = 'regenerable'; DirKey = [StaleSweep.Fs]::DirKey($entry) })
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $forged -TempPaths $linkTmp -TempMinAgeDays 7 -Now $script:Now -WhatIf)
        $res[0].Result | Should -BeLike 'refused: a reparse point*'
        @(Find-StaleTempEntry -Paths $linkTmp -MinAgeDays 7 -Now $script:Now -ProcessCommandLine @()).Count | Should -Be 0
        # positive control: the same entry through the real, unredirected folder is accepted by the gate
        $ok = @([pscustomobject]@{ Category = 'Temp'; Kind = 'temp-dir'; Path = $entry; ReclaimGB = 0.002; Class = 'regenerable'; DirKey = [StaleSweep.Fs]::DirKey($entry) })
        (Remove-StaleArtifact -LogPath $script:TestLog -Items $ok -TempPaths $realTmp -TempMinAgeDays 7 -Now $script:Now -WhatIf)[0].Result | Should -Be 'whatif'
    }

    It 'Quarantine refuses an empty expected identity and renames nothing' {
        # Why: an empty key used to skip both identity checks, so any path could be renamed.
        $d = Join-Path $script:Root 'quarantine-empty'; New-Item -ItemType Directory $d | Out-Null; Set-Content "$d\f.txt" 'x'
        [StaleSweep.Deleter]::Quarantine($d, '') | Should -BeNullOrEmpty
        [StaleSweep.Deleter]::Quarantine($d, $null) | Should -BeNullOrEmpty
        Test-Path "$d\f.txt" | Should -BeTrue
        # positive control: with the right key the same directory is renamed
        $q = [StaleSweep.Deleter]::Quarantine($d, [StaleSweep.Fs]::DirKey($d))
        $q | Should -Not -BeNullOrEmpty
        Test-Path -LiteralPath $d | Should -BeFalse
    }
    It 'DeleteTree is bound to the admitted object: a different identity deletes nothing' {
        $d = Join-Path $script:Root 'deltree-bound'; New-Item -ItemType Directory $d | Out-Null; Set-Content "$d\f.txt" 'x'
        $errs = New-Object 'System.Collections.Generic.List[string]'
        [StaleSweep.Deleter]::DeleteTree($d, 'deadbeef', $errs) | Should -Be 0
        ($errs -join ';') | Should -Match 'identity'
        Test-Path "$d\f.txt" | Should -BeTrue
        $errs.Clear()
        [StaleSweep.Deleter]::DeleteTree($d, '', $errs) | Should -Be 0
        Test-Path "$d\f.txt" | Should -BeTrue
        # positive control
        [void][StaleSweep.Deleter]::DeleteTree($d, [StaleSweep.Fs]::DirKey($d), $errs)
        Test-Path -LiteralPath $d | Should -BeFalse
    }
    It 'keeps a hardlinked top-level temp file that has another name and reports partial' {
        # Why: the top-level file branch skipped the hardlink check that nested files get.
        $t = Join-Path $script:Root 'tmp-hardlink'; New-Item -ItemType Directory $t | Out-Null
        $a = Join-Path $t 'old-a.dmp'; $b = Join-Path $t 'old-b.dmp'
        [IO.File]::WriteAllBytes($a, (New-Object byte[] (2MB))); cmd /c mklink /H "`"$b`"" "`"$a`"" | Out-Null
        foreach ($f in $a, $b) { (Get-Item $f).LastWriteTimeUtc = $script:Old }
        $solo = Join-Path $t 'old-solo.dmp'; [IO.File]::WriteAllBytes($solo, (New-Object byte[] (2MB))); (Get-Item $solo).LastWriteTimeUtc = $script:Old
        $items = @(Find-StaleTempEntry -Paths $t -MinAgeDays 7 -Now $script:Now -ProcessCommandLine @() | Where-Object { $_.Class -eq 'regenerable' -and $_.Path -like '*old-a.dmp' })
        $items.Count | Should -Be 1
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $items -TempPaths $t -TempMinAgeDays 7 -Now $script:Now)
        $res[0].Result | Should -BeLike 'partial*hardlink*'
        Test-Path $a | Should -BeTrue
        Test-Path $b | Should -BeTrue
        # positive control: an unlinked old dump in the same folder is deleted by the same code
        $soloItem = @(Find-StaleTempEntry -Paths $t -MinAgeDays 7 -Now $script:Now -ProcessCommandLine @() | Where-Object { $_.Path -like '*old-solo.dmp' })
        (Remove-StaleArtifact -LogPath $script:TestLog -Items $soloItem -TempPaths $t -TempMinAgeDays 7 -Now $script:Now)[0].Result | Should -Be 'deleted'
        Test-Path $solo | Should -BeFalse
    }
    It 'preserves a read-only file inside the tree instead of clearing the attribute' {
        # Why: clearing READONLY overrides a protection nobody asked the sweeper to override; it must keep the file and say so.
        $r = New-FixtureRepo -Name 'readonly-inside' -IgnoreTarget
        $ro = Join-Path $r 'target\debug\protected.bin'
        [IO.File]::WriteAllBytes($ro, (New-Object byte[] 4096)); (Get-Item $ro).IsReadOnly = $true
        Set-Age -Path $r -When $script:Old
        $items = Get-OneItem $r
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $items -Roots $r -MinAgeDays 30 -Now $script:Now)
        try {
            $res[0].Result | Should -BeLike 'partial*read-only*'
            Test-Path $ro | Should -BeTrue
            (Get-Item $ro).IsReadOnly | Should -BeTrue
            Test-Path "$r\target\debug\big.bin" | Should -BeFalse   # positive control: the plain file went
        } finally { (Get-Item $ro -ErrorAction SilentlyContinue).IsReadOnly = $false }
    }
    It 'keeps SYSTEM and read-only directories inside the tree whole instead of emptying them' {
        # Why: descending into a protected directory and deleting its files, then sparing only the empty shell, overrides the
        # protection while looking as if it were honoured (gemini review of #507 at 06aad530).
        $r = New-FixtureRepo -Name 'protected-dirs' -IgnoreTarget
        $sysDir = Join-Path $r 'target\debug\sysdir'; $roDir = Join-Path $r 'target\debug\rodir'; $plainDir = Join-Path $r 'target\debug\plaindir'
        foreach ($d in $sysDir, $roDir, $plainDir) { New-Item -ItemType Directory $d | Out-Null; [IO.File]::WriteAllBytes((Join-Path $d 'inside.bin'), (New-Object byte[] 4096)) }
        Set-Age -Path $r -When $script:Old
        (Get-Item $sysDir -Force).Attributes = 'Directory, System'; (Get-Item $roDir -Force).Attributes = 'Directory, ReadOnly'
        try {
            $items = Get-OneItem $r
            $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $items -Roots $r -MinAgeDays 30 -Now $script:Now)
            $res[0].Result | Should -BeLike 'partial*directory; kept*'
            Test-Path (Join-Path $sysDir 'inside.bin') | Should -BeTrue
            Test-Path (Join-Path $roDir 'inside.bin') | Should -BeTrue
            # Positive controls: a plain sibling directory and the plain file went, so "kept" is the attribute rule and not a no-op.
            Test-Path (Join-Path $plainDir 'inside.bin') | Should -BeFalse
            Test-Path "$r\target\debug\big.bin" | Should -BeFalse
            # The partial tree is back at its original path, not stranded under a .sweep- name.
            Test-Path "$r\target" | Should -BeTrue
            @(Get-ChildItem -LiteralPath $r -Force | Where-Object Name -like '*.sweep-*').Count | Should -Be 0
        } finally {
            foreach ($d in $sysDir, $roDir) { if (Test-Path -LiteralPath $d) { (Get-Item -LiteralPath $d -Force).Attributes = 'Directory' } }
        }
    }
    It 'keeps a read-only top-level temp directory whole' {
        $t = Join-Path $script:Root 'tmp-readonly-dir'; New-Item -ItemType Directory $t | Out-Null
        $d = Join-Path $t 'locked-dir'; New-Item -ItemType Directory $d | Out-Null
        $f = Join-Path $d 'old.dmp'; [IO.File]::WriteAllBytes($f, (New-Object byte[] (2MB))); (Get-Item $f).LastWriteTimeUtc = $script:Old
        (Get-Item $d).LastWriteTimeUtc = $script:Old
        $plain = Join-Path $t 'plain-dir'; New-Item -ItemType Directory $plain | Out-Null
        $pf = Join-Path $plain 'old.dmp'; [IO.File]::WriteAllBytes($pf, (New-Object byte[] (2MB))); (Get-Item $pf).LastWriteTimeUtc = $script:Old; (Get-Item $plain).LastWriteTimeUtc = $script:Old
        (Get-Item $d -Force).Attributes = 'Directory, ReadOnly'
        try {
            $items = @(Find-StaleTempEntry -Paths $t -MinAgeDays 7 -Now $script:Now -ProcessCommandLine @() | Where-Object Class -eq 'regenerable')
            $items.Count | Should -Be 2
            $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $items -TempPaths $t -TempMinAgeDays 7 -Now $script:Now)
            ($res | Where-Object Path -eq $d).Result | Should -BeLike 'partial*read-only directory*'
            Test-Path $f | Should -BeTrue
            # positive control: the plain directory beside it is deleted by the same call
            ($res | Where-Object Path -eq $plain).Result | Should -Be 'deleted'
            Test-Path $plain | Should -BeFalse
        } finally { if (Test-Path -LiteralPath $d) { (Get-Item -LiteralPath $d -Force).Attributes = 'Directory' } }
    }
    It 'Restore reports a failed rename and Exists answers without the PowerShell provider' {
        # Why: the restore result was discarded, so a tree that could not be put back stayed under its .sweep- name unannounced.
        $d = Join-Path $script:Root 'restore-fail'; New-Item -ItemType Directory $d | Out-Null; Set-Content "$d\kept.txt" 'x'
        $q = [StaleSweep.Deleter]::Quarantine($d, [StaleSweep.Fs]::DirKey($d))
        $q | Should -Not -BeNullOrEmpty
        [StaleSweep.Deleter]::Exists($q) | Should -BeTrue
        New-Item -ItemType Directory $d | Out-Null          # something now occupies the original path
        $code = [StaleSweep.Deleter]::Restore($q, $d)
        $code | Should -Not -Be 0
        [StaleSweep.Deleter]::Exists($q) | Should -BeTrue    # still where it was: nothing was lost
        Remove-Item -LiteralPath $d
        [StaleSweep.Deleter]::Restore($q, $d) | Should -Be 0    # positive control: with the path free it is restored
        Test-Path "$d\kept.txt" | Should -BeTrue
        [StaleSweep.Deleter]::Exists($q) | Should -BeFalse
        [StaleSweep.Deleter]::Exists((Join-Path $script:Root 'restore-never-existed')) | Should -BeFalse
    }
    It 'names a failed restore in the result so the run exits nonzero' {
        $mk = {
            $r = New-FixtureRepo -Name ('restore-' + [guid]::NewGuid().ToString('N').Substring(0, 6)) -IgnoreTarget
            $sys = Join-Path $r 'target\debug\sys.bin'; [IO.File]::WriteAllBytes($sys, (New-Object byte[] 4096)); (Get-Item $sys -Force).Attributes = 'System'
            Set-Age -Path $r -When $script:Old
            $r
        }
        $r = & $mk
        Mock Restore-SweepQuarantine -ModuleName StaleArtifactSweep { 'restore failed (win32 5); kept files remain under X' }
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items (Get-OneItem $r) -Roots $r -MinAgeDays 30 -Now $script:Now)
        $res[0].Result | Should -BeLike 'partial:*restore failed (win32 5)*'
    }
    It 'leaves no restore sentence when the restore worked (positive control)' {
        $r = New-FixtureRepo -Name 'restore-ok' -IgnoreTarget
        $sys = Join-Path $r 'target\debug\sys.bin'; [IO.File]::WriteAllBytes($sys, (New-Object byte[] 4096)); (Get-Item $sys -Force).Attributes = 'System'
        Set-Age -Path $r -When $script:Old
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items (Get-OneItem $r) -Roots $r -MinAgeDays 30 -Now $script:Now)
        $res[0].Result | Should -BeLike 'partial:*'
        $res[0].Result | Should -Not -Match 'restore failed'
        Test-Path $sys | Should -BeTrue
        @(Get-ChildItem -LiteralPath $r -Force | Where-Object Name -like '*.sweep-*').Count | Should -Be 0
    }
    It 'Test-SweepPathChain inspects the drive root, not the working directory of that drive' {
        # Why: "T:" with the backslash trimmed means "the current directory on T:", so a new top-level folder on a drive
        # was judged by wherever the process happened to be (gemini review of #507 at 06aad530).
        $drive = Split-Path -Qualifier $script:Root
        $real = Join-Path $script:Root 'cwd-real'; New-Item -ItemType Directory $real | Out-Null
        $link = Join-Path $script:Root 'cwd-link'; New-Junction -Link $link -Target $real
        $saved = [Environment]::CurrentDirectory
        try {
            [Environment]::CurrentDirectory = $real
            Test-SweepPathChain -Path "$drive\" | Should -BeTrue                  # positive control: a plain working directory
            [Environment]::CurrentDirectory = $link
            Test-SweepPathChain -Path "$drive\" | Should -BeTrue -Because 'the drive root is a plain directory whatever the working directory is'
            Test-SweepPathChain -Path $link | Should -BeFalse                       # the junction itself is still refused
        } finally { [Environment]::CurrentDirectory = $saved }
    }
    It 'preserves a read-only top-level temp file' {
        $t = Join-Path $script:Root 'tmp-readonly'; New-Item -ItemType Directory $t | Out-Null
        $f = Join-Path $t 'locked.dmp'; [IO.File]::WriteAllBytes($f, (New-Object byte[] (2MB))); (Get-Item $f).LastWriteTimeUtc = $script:Old; (Get-Item $f).IsReadOnly = $true
        $items = @(Find-StaleTempEntry -Paths $t -MinAgeDays 7 -Now $script:Now -ProcessCommandLine @() | Where-Object Class -eq 'regenerable')
        $items.Count | Should -Be 1
        $res = @(Remove-StaleArtifact -LogPath $script:TestLog -Items $items -TempPaths $t -TempMinAgeDays 7 -Now $script:Now)
        try {
            $res[0].Result | Should -BeLike 'partial*read-only*'
            Test-Path $f | Should -BeTrue
        } finally { (Get-Item $f -ErrorAction SilentlyContinue).IsReadOnly = $false }
    }
}

Describe 'Invoke-StaleArtifactSweep.ps1 report destination (black box)' -Skip:(-not $script:OnWindows) {
    BeforeAll {
        $script:BB3 = Join-Path $script:Root 'bb3'; New-Item -ItemType Directory $script:BB3 | Out-Null
        $script:Fx = New-FixtureRepo -Name 'dest-fixture' -IgnoreTarget -Under $script:BB3
    }
    It 'refuses a -ReportPath outside -ReportDir and writes nothing' {
        # Why: an arbitrary -ReportPath let Report mode overwrite any file the account can write.
        $dir = Join-Path $script:Root 'dest-dir'; $outside = Join-Path $script:Root 'dest-outside.json'
        $res = Invoke-Sweep @('-Mode', 'Report', '-Roots', $script:Fx, '-Category', 'BuildOutput', '-ReportDir', $dir, '-ReportPath', $outside, '-SkipProcessScan')
        $res.Exit | Should -Be 2 -Because $res.Out
        Test-Path -LiteralPath $outside | Should -BeFalse
    }
    It 'never overwrites an existing file: the report is created new or the run is refused' {
        $dir = Join-Path $script:Root 'dest-exist'; New-Item -ItemType Directory $dir | Out-Null
        $victim = Join-Path $dir 'precious.json'; Set-Content $victim 'precious'
        $res = Invoke-Sweep @('-Mode', 'Report', '-Roots', $script:Fx, '-Category', 'BuildOutput', '-ReportDir', $dir, '-ReportPath', $victim, '-SkipProcessScan')
        $res.Exit | Should -Be 2 -Because $res.Out
        (Get-Content $victim -Raw).Trim() | Should -Be 'precious'
        # positive control: a fresh name in the same directory is written
        $fresh = Join-Path $dir 'fresh.json'
        (Invoke-Sweep @('-Mode', 'Report', '-Roots', $script:Fx, '-Category', 'BuildOutput', '-ReportDir', $dir, '-ReportPath', $fresh, '-SkipProcessScan')).Exit | Should -Be 0
        Test-Path $fresh | Should -BeTrue
    }
    It 'refuses a report directory that is behind a junction' {
        $realDir = Join-Path $script:Root 'dest-real'; New-Item -ItemType Directory $realDir | Out-Null
        $hop = Join-Path $script:Root 'dest-hop'; cmd /c mklink /J "`"$hop`"" "`"$realDir`"" | Out-Null
        $res = Invoke-Sweep @('-Mode', 'Report', '-Roots', $script:Fx, '-Category', 'BuildOutput', '-ReportDir', "$hop\reports", '-ReportPath', "$hop\reports\r.json", '-SkipProcessScan')
        $res.Exit | Should -Be 2 -Because $res.Out
        @(Get-ChildItem $realDir -Recurse -Force).Count | Should -Be 0
    }
    It 'refuses an Apply log directory that is behind a junction and creates nothing through it' {
        $rp = Join-Path $script:Root 'dest-apply-report.json'
        (Invoke-Sweep @('-Mode', 'Report', '-Roots', $script:Fx, '-Category', 'BuildOutput', '-ReportPath', $rp, '-SkipProcessScan')).Exit | Should -Be 0
        $realLogs = Join-Path $script:Root 'dest-apply-real'; New-Item -ItemType Directory $realLogs | Out-Null
        $hop = Join-Path $script:Root 'dest-apply-hop'; cmd /c mklink /J "`"$hop`"" "`"$realLogs`"" | Out-Null
        $res = Invoke-Sweep @('-Mode', 'Apply', '-Roots', $script:Fx, '-ReportPath', $rp, '-ReportDir', "$hop\logs")
        $res.Exit | Should -Be 2 -Because $res.Out
        @(Get-ChildItem $realLogs -Recurse -Force).Count | Should -Be 0
        Test-Path "$script:Fx\target\debug\big.bin" | Should -BeTrue
    }
}

Describe 'Remove-StaleArtifact never deletes unlogged' -Skip:(-not $script:OnWindows) {
    # Why: the log is the audit trail for a destructive run. It must not be separately declinable or skippable: if the intent
    # record cannot be written, the removal does not happen.
    BeforeAll {
        function Get-Regenerable { param([string]$Repo) @(Find-StaleBuildOutput -Roots $Repo -MinAgeDays 30 -Now $script:Now -ProcessCommandLine @() | Where-Object Class -eq 'regenerable') }
    }
    It 'writes an intent record before the removal and an outcome record after it (positive control)' {
        $r = New-FixtureRepo -Name 'logged-delete' -IgnoreTarget
        $log = Join-Path $script:Root 'unlogged-pos\apply.jsonl'
        $res = @(Remove-StaleArtifact -Items (Get-Regenerable $r) -Roots $r -MinAgeDays 30 -Now $script:Now -LogPath $log)
        $res[0].Result | Should -Be 'deleted'
        Test-Path "$r\target" | Should -BeFalse
        $lines = @(Get-Content -LiteralPath $log | ForEach-Object { $_ | ConvertFrom-Json })
        $lines.Count | Should -Be 2
        $lines[0].Intent | Should -Be 'remove'
        $lines[0].Path | Should -Be "$r\target"
        $lines[1].Result | Should -Be 'deleted'
    }
    It 'refuses and deletes nothing when the log directory cannot be created' {
        $r = New-FixtureRepo -Name 'log-unwritable-dir' -IgnoreTarget
        $blocker = Join-Path $script:Root 'log-blocker-file'; Set-Content $blocker 'a file where the log folder should be'
        $res = @(Remove-StaleArtifact -Items (Get-Regenerable $r) -Roots $r -MinAgeDays 30 -Now $script:Now -LogPath "$blocker\apply.jsonl")
        $res[0].Result | Should -BeLike 'refused: intent record*'
        Test-Path "$r\target\debug\big.bin" | Should -BeTrue
    }
    It 'refuses and deletes nothing when the log file is locked against writing' {
        $r = New-FixtureRepo -Name 'log-locked' -IgnoreTarget
        $log = Join-Path $script:Root 'log-locked.jsonl'; Set-Content $log ''
        $lock = [IO.File]::Open($log, 'Open', 'ReadWrite', 'None')
        try { $res = @(Remove-StaleArtifact -Items (Get-Regenerable $r) -Roots $r -MinAgeDays 30 -Now $script:Now -LogPath $log) }
        finally { $lock.Dispose() }
        $res[0].Result | Should -BeLike 'refused: intent record*'
        Test-Path "$r\target\debug\big.bin" | Should -BeTrue
    }
    It 'refuses and deletes nothing without a -LogPath' {
        $r = New-FixtureRepo -Name 'no-log-path' -IgnoreTarget
        $res = @(Remove-StaleArtifact -Items (Get-Regenerable $r) -Roots $r -MinAgeDays 30 -Now $script:Now)
        $res[0].Result | Should -BeLike 'refused: no -LogPath*'
        Test-Path "$r\target\debug\big.bin" | Should -BeTrue
    }
    It 'writes no log and creates no log folder under -WhatIf' {
        $r = New-FixtureRepo -Name 'one-decision' -IgnoreTarget
        $log = Join-Path $script:Root 'one-decision-logs\apply.jsonl'
        $res = @(Remove-StaleArtifact -Items (Get-Regenerable $r) -Roots $r -MinAgeDays 30 -Now $script:Now -LogPath $log -WhatIf)
        $res[0].Result | Should -Be 'whatif'
        Test-Path $log | Should -BeFalse
        Test-Path (Split-Path -Parent $log) | Should -BeFalse
        Test-Path "$r\target\debug\big.bin" | Should -BeTrue
    }
}