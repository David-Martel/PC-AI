# Controls for the profile and tooling validator (docs/usb4/link-health.md, "Tooling health").
# The fast-forward decision is the safety boundary: it must never move a checkout that is off its
# default branch, dirty, busy, ahead or diverged. These tests change no repository.

BeforeAll {
    $repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
    . (Join-Path $repoRoot 'Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1')
    $script:RealToolingCommand = (Get-Item Function:\Invoke-PcaiToolingCommand).ScriptBlock
    function New-RepoState {
        param([string]$Branch = 'main', [int]$Tracked = 0, [int]$Ahead = 0, [int]$Behind = 0, [bool]$Busy = $false, [bool]$FetchOk = $true)
        [pscustomobject]@{
            Branch = $Branch; DefaultBranch = 'main'; TrackedChanges = $Tracked; Untracked = 0
            Ahead = $Ahead; Behind = $Behind; Busy = $Busy; FetchOk = $FetchOk
            RefFreshness = if ($FetchOk) { 'Fetched' } else { 'FetchFailed' }
        }
    }
}

Describe 'Get-PcaiRepoAction fast-forwards only clean default-branch checkouts that are strictly behind' -Tag 'Unit', 'Portable' {
    It 'fast-forwards a clean default-branch checkout that is behind' { Get-PcaiRepoAction -State (New-RepoState -Behind 3) | Should -Be 'FastForward' }
    It 'leaves an up-to-date checkout alone' { Get-PcaiRepoAction -State (New-RepoState) | Should -Be 'UpToDate' }
    It 'never moves a checkout on another branch' { Get-PcaiRepoAction -State (New-RepoState -Branch 'feat/x' -Behind 3) | Should -Be 'OffDefault' }
    It 'never moves a detached checkout' { Get-PcaiRepoAction -State (New-RepoState -Branch '' -Behind 3) | Should -Be 'Detached' }
    It 'never moves a checkout with tracked changes' { Get-PcaiRepoAction -State (New-RepoState -Tracked 1 -Behind 3) | Should -Be 'Dirty' }
    It 'never moves a checkout with a merge, rebase or index lock in progress' { Get-PcaiRepoAction -State (New-RepoState -Busy $true -Behind 3) | Should -Be 'Busy' }
    It 'reports local commits instead of merging' { Get-PcaiRepoAction -State (New-RepoState -Ahead 1) | Should -Be 'Ahead' }
    It 'reports divergence instead of merging' { Get-PcaiRepoAction -State (New-RepoState -Ahead 1 -Behind 1) | Should -Be 'Diverged' }
    It 'does not act on stale refs after a failed fetch' { Get-PcaiRepoAction -State (New-RepoState -Behind 3 -FetchOk $false) | Should -Be 'FetchFailed' }

    # Protects: cached comparisons remain actionable evidence without authorizing a write.
    # Detects: accepting an unfetched or unlabelled checkout sample as repair input.
    # Needs: synthetic behind-default state and mocked Git process boundary.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Invoke-PcaiFastForward.
    It 'keeps a cached fast-forward plan but refuses a repair without fetched evidence' {
        Mock Test-PcaiRepoUnchanged { $null }
        Mock Invoke-PcaiToolingCommand { throw 'repair entered Git for an unfetched sample' }
        $state = New-RepoState -Behind 3
        $state | Add-Member -NotePropertyName Target -NotePropertyValue 'bbb'
        $state.RefFreshness = 'Cached'
        Get-PcaiRepoAction -State $state | Should -Be 'FastForward'
        (Invoke-PcaiFastForward -State $state).Action | Should -Be 'StaleSample'
        $state.PSObject.Properties.Remove('RefFreshness')
        (Invoke-PcaiFastForward -State $state).Action | Should -Be 'StaleSample'
        Should -Invoke Invoke-PcaiToolingCommand -Times 0 -Exactly
    }
    It 'does not act when a git inspection failed (empty output must not read as clean)' {
        $state = New-RepoState -Behind 3
        $state | Add-Member -NotePropertyName InspectOk -NotePropertyValue $false
        Get-PcaiRepoAction -State $state | Should -Be 'InspectFailed'
    }
    # Protects: a matching origin cannot substitute for a successful local checkout reinspection.
    # Detects: treating a failed local Git observation as unchanged.
    # Needs: mocked matching origin and a failed local Git process boundary.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Test-PcaiRepoUnchanged.
    It 'reports a failed re-inspection instead of merging' {
        Mock Invoke-PcaiToolingCommand { [pscustomobject]@{ ExitCode = 128; Stdout = ''; Stderr = 'fatal'; TimedOut = $false; Seconds = 0 } }
        Mock Invoke-PcaiToolingCommand {
            [pscustomobject]@{ ExitCode = 0; Stdout = $ArgumentList[1]; Stderr = ''; TimedOut = $false; Seconds = 0 }
        } -ParameterFilter { $ArgumentList -contains '--show-toplevel' }
        Mock Invoke-PcaiToolingCommand {
            $lines = @('bbb{0}HEAD' -f [char]9; 'ref: refs/heads/main{0}HEAD' -f [char]9)
            [pscustomobject]@{ ExitCode = 0; Stdout = ($lines -join [Environment]::NewLine); Stderr = ''; TimedOut = $false; Seconds = 0 }
        } -ParameterFilter { $ArgumentList -contains 'ls-remote' }
        $checkout = (New-Item -ItemType Directory -Path (Join-Path $TestDrive 'reinspect')).FullName
        Test-PcaiRepoUnchanged -State ([pscustomobject]@{ Path = $checkout; Branch = 'main'; DefaultBranch = 'main'; Head = 'aaa'; Target = 'bbb' }) | Should -Be 'inspection failed'
        Should -Invoke Invoke-PcaiToolingCommand -Times 1 -Exactly -ParameterFilter { $ArgumentList -contains '--show-current' }
    }
}

Describe 'Native tooling probe deadline' -Tag 'Unit', 'Portable' {
    # Protects: scheduled tooling-health runs with shims that launch another process.
    # Detects: an exited launcher leaving its captured streams open in a descendant.
    # Needs: the current PowerShell binary and isolated files for the two-process fixture.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Invoke-PcaiToolingCommand.
    It 'times out when an exited launcher leaves a descendant holding the output stream' {
        $launcher = Join-Path $TestDrive 'launcher.ps1'
        $child = Join-Path $TestDrive 'child.ps1'
        $marker = Join-Path $TestDrive 'launched'
        $release = Join-Path $TestDrive 'release'
        $pwsh = (Get-Process -Id $PID).Path
        @'
$psi = [Diagnostics.ProcessStartInfo]::new($env:PCAI_TEST_PWSH)
foreach ($argument in '-NoLogo','-NoProfile','-NonInteractive','-File',$env:PCAI_TEST_CHILD) {
    $psi.ArgumentList.Add($argument)
}
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $true
$psi.RedirectStandardInput = $true
$process = [Diagnostics.Process]::Start($psi)
$process.StandardInput.Close()
[IO.File]::WriteAllText($env:PCAI_TEST_MARKER, 'launched')
exit 0
'@ | Set-Content -LiteralPath $launcher
        @'
$limit = [Diagnostics.Stopwatch]::StartNew()
while (-not [IO.File]::Exists($env:PCAI_TEST_RELEASE) -and $limit.Elapsed.TotalSeconds -lt 18) {
    Start-Sleep -Milliseconds 100
}
'@ | Set-Content -LiteralPath $child
        try {
            $result = Invoke-PcaiToolingCommand -FilePath $pwsh -TimeoutSeconds 8 -ArgumentList @(
                '-NoLogo', '-NoProfile', '-NonInteractive', '-File', $launcher
            ) -Environment @{
                PCAI_TEST_PWSH = $pwsh
                PCAI_TEST_CHILD = $child
                PCAI_TEST_MARKER = $marker
                PCAI_TEST_RELEASE = $release
            }
            Test-Path -LiteralPath $marker | Should -BeTrue
            $result.TimedOut | Should -BeTrue
            $result.ExitCode | Should -Be -2
            $result.Seconds | Should -BeLessThan 14
        } finally {
            [IO.File]::WriteAllText($release, '')
        }
    }
}

Describe 'Native tooling probe output' -Tag 'Unit', 'Portable' {
    BeforeAll {
        $pwsh = Join-Path $PSHOME $(if ($IsWindows) { 'pwsh.exe' } else { 'pwsh' })
        $childArguments = @('-NoLogo', '-NoProfile', '-NonInteractive', '-Command')
    }

    # Protects: scheduled probes from a native tool that continuously writes to either stream.
    # Detects: output without a newline or EOF consuming memory until the process deadline.
    # Needs: the current PowerShell binary and separate stdout/stderr fixture cases.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Invoke-PcaiToolingCommand.
    It 'fails promptly when <Stream> exceeds the per-stream output limit' -ForEach @(
        @{ Stream = 'Out' }
        @{ Stream = 'Error' }
    ) {
        $marker = Join-Path $TestDrive "output-writer-$Stream"
        # Allow for cold process startup on a busy runner. The writer holds its pipe open past the deadline.
        $probe = '[IO.File]::WriteAllText($env:PCAI_TEST_WRITER_PID, [string]$PID); [Console]::{0}.Write(''x'' * 300000); Start-Sleep -Seconds 60' -f $Stream
        $result = Invoke-PcaiToolingCommand -FilePath $pwsh -TimeoutSeconds 25 -ArgumentList ($childArguments + $probe) `
            -Environment @{ PCAI_TEST_WRITER_PID = $marker }
        $result.ExitCode | Should -Be -3
        $result.TimedOut | Should -BeFalse
        $result.Stdout | Should -BeExactly ''
        $result.Stderr | Should -Match 'output limit of 262144 characters per stream'
        $writerPid = [int](Get-Content -LiteralPath $marker -Raw)
        Get-Process -Id $writerPid -ErrorAction SilentlyContinue | Should -BeNullOrEmpty
    }

    # Protects: callers that rely on each complete stream and the native exit code.
    # Detects: deadlocks while draining two full pipes, off-by-one limits, and lost output.
    # Needs: the current PowerShell binary and synthetic output below or at the boundary.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Invoke-PcaiToolingCommand.
    It 'preserves both streams through the inclusive limit and retains the native exit code' {
        $probe = "[Console]::Out.Write('o' * 262144); [Console]::Error.Write('e' * 65536); exit 7"
        $result = Invoke-PcaiToolingCommand -FilePath $pwsh -TimeoutSeconds 30 -ArgumentList ($childArguments + $probe)
        $result.TimedOut | Should -BeFalse
        $result.ExitCode | Should -Be 7
        ($result.Stdout -ceq ('o' * 262144)) | Should -BeTrue
        ($result.Stderr -ceq ('e' * 65536)) | Should -BeTrue
    }

    # Protects: already finished ordinary probes keep their result under a shared deadline.
    # Detects: treating a zero remaining wait budget as a failure before checking completed tasks.
    # Needs: the current PowerShell binary and an already reaped native process.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Receive-PcaiToolingProcess.
    It 'receives an already finished ordinary probe with no wait remaining' {
        $start = [Diagnostics.ProcessStartInfo]::new($pwsh)
        $start.UseShellExecute = $false
        $start.RedirectStandardInput = $true
        $start.RedirectStandardOutput = $true
        $start.RedirectStandardError = $true
        foreach ($argument in ($childArguments + '[Console]::Out.Write("done"); exit 7')) {
            $start.ArgumentList.Add($argument)
        }
        $capture = Start-PcaiToolingProcessCapture -StartInfo $start
        try {
            $capture.Process.WaitForExit(15000) | Should -BeTrue
            [Threading.Tasks.Task]::WaitAll([Threading.Tasks.Task[]]@($capture.Output, $capture.ErrorOutput), 15000) | Should -BeTrue
        } catch {
            Close-PcaiToolingProcess -Process $capture.Process
            throw
        }
        $result = Receive-PcaiToolingProcess -Capture $capture -Milliseconds 0
        $result.ExitCode | Should -Be 7
        $result.Stdout | Should -BeExactly 'done'
    }

    # Protects: hidden index tags are recognized at record boundaries across capture reads.
    # Detects: matching a flag-shaped substring inside a filename or missing a split tag.
    # Needs: the current PowerShell binary and synthetic NUL-delimited output.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Receive-PcaiToolingProcess.
    It 'scans split index tags and ignores tag-like text inside a path' {
        $common = '[Console]::Out.Write("H " + ("x" * 8188) + "S " + [char]0 + "H file" + [char]10 + "h fake" + [char]0)'
        $clean = Invoke-PcaiToolingCommand -FilePath $pwsh -ArgumentList ($childArguments + $common) -ScanGitIndex
        $clean.ExitCode | Should -Be 0
        $clean.HiddenIndexEntries | Should -BeFalse
        $clean.Stdout | Should -BeExactly ''

        $split = '[Console]::Out.Write("H " + ("x" * 8188) + [char]0 + "h flagged" + [char]0)'
        $flagged = Invoke-PcaiToolingCommand -FilePath $pwsh -ArgumentList ($childArguments + $split) -ScanGitIndex
        $flagged.ExitCode | Should -Be 0
        $flagged.HiddenIndexEntries | Should -BeTrue
        $flagged.Stdout | Should -BeExactly ''
    }

    # Protects: streamed index inspection still rejects excess stderr and failed native exits.
    # Detects: treating a detected flag as a successful result before the process exits.
    # Needs: the current PowerShell binary and synthetic stdin-independent output.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Receive-PcaiToolingProcess.
    It 'keeps the stderr bound and native exit during index scanning' {
        $flagThenFail = '[Console]::Out.Write("S flagged" + [char]0); exit 7'
        $failed = Invoke-PcaiToolingCommand -FilePath $pwsh -ArgumentList ($childArguments + $flagThenFail) -ScanGitIndex
        $failed.ExitCode | Should -Be 7
        $failed.Stdout | Should -BeExactly ''
        $overflow = '[Console]::Out.Write("S flagged" + [char]0); [Console]::Error.Write("e" * 300000); exit 7'
        $bounded = Invoke-PcaiToolingCommand -FilePath $pwsh -ArgumentList ($childArguments + $overflow) -ScanGitIndex
        $bounded.ExitCode | Should -Be -3
        $bounded.Stdout | Should -BeExactly ''
    }

    # Protects: the --help health verdict and visible banner for ordinary tools.
    # Detects: lost output when the shim path captures help with the shared probe reader.
    # Needs: the current PowerShell binary with its standard --help output.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Test-PcaiToolShim.
    It 'still recognizes a working pwsh help banner' {
        $result = Test-PcaiToolShim -Name $pwsh -TimeoutSeconds 25
        $result.Ok | Should -BeTrue
        $result.ExitCode | Should -Be 0
        $result.Help | Should -Match '(?i)usage|pwsh|powershell'
    }
}

Describe 'Repository discovery helpers' -Tag 'Unit', 'Portable' {
    It 'reads the origin url from git config text without running git' {
        $text = "[core]`n`tbare = false`n[remote `"upstream`"]`n`turl = https://example.com/a.git`n[remote `"origin`"]`n`turl = https://github.com/David-Martel/PC-AI.git`n`tfetch = +refs/heads/*:refs/remotes/origin/*`n"
        Get-PcaiGitOriginUrl -ConfigText $text | Should -Be 'https://github.com/David-Martel/PC-AI.git'
    }
    It 'returns nothing when there is no origin' { Get-PcaiGitOriginUrl -ConfigText "[core]`n`tbare = false`n" | Should -BeNullOrEmpty }
    It 'parses https and ssh GitHub remotes into owner/name' {
        Get-PcaiRemoteSlug -Url 'https://github.com/David-Martel/PC-AI.git' | Should -Be 'David-Martel/PC-AI'
        Get-PcaiRemoteSlug -Url 'git@github.com:David-Martel/dtm-claude.git' | Should -Be 'David-Martel/dtm-claude'
        Get-PcaiRemoteSlug -Url 'https://example.com/x/y.git' | Should -BeNullOrEmpty
    }
}

Describe 'Summary reports every repository outcome and missing profile files' -Tag 'Unit', 'Portable' {
    BeforeAll {
        function New-Status {
            param([object[]]$Repos = @(), [object[]]$Chain = @())
            [pscustomobject]@{
                host = 'h'; trigger = 'Manual'; severity = 'warn'; quick = $false
                profile = [pscustomobject]@{ Chain = $Chain; ShimMatchesSource = $null; ShimDrift = @(); Load = $null }
                tools = @(); repos = $Repos; pullRequests = @()
            }
        }
        function New-Repo { param([string]$Name, [string]$Action) [pscustomobject]@{ Name = $Name; Branch = 'main'; Action = $Action; Behind = 2; Worktrees = @(); StaleBranches = @() } }
    }
    It 'lists a checkout that would be fast-forwarded (-NoFastForward, -DryRun)' {
        Format-PcaiToolingSummary -Status (New-Status -Repos @(New-Repo 'PC-AI' 'FastForward')) | Should -Match 'would fast-forward \[PC-AI \(behind 2\)\]'
    }
    It 'lists a failed fast-forward under needs owner' {
        Format-PcaiToolingSummary -Status (New-Status -Repos @(New-Repo 'PC-AI' 'FastForwardFailed')) | Should -Match 'needs owner \[PC-AI@main\(FastForwardFailed\)\]'
    }
    It 'names a missing required profile file' {
        $chain = @([pscustomobject]@{ Path = 'C:\x\private.ps1'; Exists = $false; ParseErrors = $null; Required = $true; Role = 'private' })
        Format-PcaiToolingSummary -Status (New-Status -Chain $chain) | Should -Match 'MISSING C:\\x\\private.ps1'
    }
    It 'marks the active profile and the private profile as required' {
        $chain = Get-PcaiProfileChain
        ($chain | Where-Object Path -eq $PROFILE.CurrentUserCurrentHost).Required | Should -BeTrue
        @($chain | Where-Object Role -eq 'private').Required | Should -Not -Contain $false
    }
}

Describe 'Invoke-PcaiToolingHealth side effects' -Tag 'Unit', 'Portable' {
    BeforeEach {
        $script:behind = [pscustomobject]@{
            Path = 'C:\fake\PC-AI'; Slug = 'David-Martel/PC-AI'; Name = 'PC-AI'; DefaultBranch = 'main'; Branch = 'main'; Head = 'aaa'; Target = 'bbb'
            TrackedChanges = 0; Untracked = 0; Ahead = 0; Behind = 2; Busy = $false; FetchOk = $true; Fetch = 'ok'; RefFreshness = 'Fetched'; Worktrees = @(); StaleBranches = @()
        }
        Mock Find-PcaiToolingRepo { , @([pscustomobject]@{ Path = 'C:\fake\PC-AI'; Slug = 'David-Martel/PC-AI'; Name = 'PC-AI' }) }
        Mock Invoke-PcaiParallel { , @($script:behind) }
        Mock Get-PcaiProfileChain { , @() }
        Mock Measure-PcaiProfileLoad { [pscustomobject]@{ Seconds = 0.5; ExitCode = 0; TimedOut = $false; FirstError = $null } }
        Mock Test-PcaiToolShim { , @([pscustomobject]@{ Name = 'git'; Path = 'git'; Length = 1; Ok = $true; Help = 'usage'; Shadowed = @() }) }
        Mock Get-PcaiOpenPullRequest { , @() }
        Mock Invoke-PcaiToolingCommand { [pscustomobject]@{ ExitCode = 0; Stdout = ''; Stderr = ''; TimedOut = $false; Seconds = 0 } }
        # Unit tests never read this host's PATH: the machine PATH audit is stubbed as clean, and launching the real
        # audit (the only caller that passes -NoHash) fails the test.
        Mock Get-PcaiMachinePathAudit { [pscustomobject]@{ Checked = $true; Reason = $null; ExitCode = 0; Error = 0; Warn = 0; Errors = @() } }
        Mock Invoke-PcaiToolingCommand { throw 'a unit test launched the live machine PATH audit' } -ParameterFilter { $ArgumentList -contains '-NoHash' }
    }
    # Protects: report-only preflight uses cached refs and keeps writes and live probes disabled.
    # Detects: DryRun starting discovery fetch, profile loading, report writes, checkout changes or publication.
    # Needs: a mocked behind sample, all external boundaries stubbed, and a missing TestDrive output root.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Invoke-PcaiToolingHealth.
    It 'writes no file, merges nothing, queries no PR and posts nothing with -IsDryRun' {
        $root = Join-Path $TestDrive 'dry'
        $script:behind.RefFreshness = 'Cached'
        $status = @(Invoke-PcaiToolingHealth -RunTrigger Event -Root $root -IsDryRun) | Where-Object { $_ -isnot [string] }
        Test-Path -LiteralPath $root | Should -BeFalse
        $status.repos[0].Action | Should -Be 'FastForward'
        Should -Invoke Get-PcaiOpenPullRequest -Times 0 -Exactly
        Should -Invoke Invoke-PcaiToolingCommand -Times 0 -Exactly -ParameterFilter { $ArgumentList -contains 'merge' -or $ArgumentList -contains 'send' }
        Should -Invoke Invoke-PcaiParallel -Times 1 -Exactly -ParameterFilter { $Argument.NoFetch -eq $true }
        # Loading the profile executes it, so a dry run must not start the probe.
        Should -Invoke Measure-PcaiProfileLoad -Times 0 -Exactly
    }

    # Protects: a supplied checkout policy is required even when the default policy is optional.
    # Detects: silently using discovery defaults when the caller misspells the policy path.
    # Needs: a missing path in TestDrive and mocked preflight boundaries.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Invoke-PcaiToolingHealth.
    It 'refuses a missing explicit config before discovery or repair' {
        $root = Join-Path $TestDrive 'missing-explicit-config'
        $config = Join-Path $TestDrive 'no-such-config.json'
        { Invoke-PcaiToolingHealth -RunTrigger Manual -Root $root -Config $config -SkipBus } | Should -Throw '*config*'
        Should -Invoke Find-PcaiToolingRepo -Times 0 -Exactly
        Should -Invoke Invoke-PcaiToolingCommand -Times 0 -Exactly
        Test-Path -LiteralPath $root | Should -BeFalse
    }
    It 'does not fast-forward a checkout whose branch changed after sampling' {
        Mock Test-PcaiRepoUnchanged { 'branch changed' }
        $root = Join-Path $TestDrive 'moved'
        $status = @(Invoke-PcaiToolingHealth -RunTrigger Event -Root $root -SkipBus) | Where-Object { $_ -isnot [string] }
        $status.repos[0].Action | Should -Be 'Changed'
        # A -NoBus run must not leave a debounce stamp that would hold back the scheduled pass.
        Test-Path -LiteralPath (Join-Path $root 'last-run.txt') | Should -BeFalse
        Should -Invoke Get-PcaiMachinePathAudit -Times 1 -Exactly
        Should -Invoke Invoke-PcaiToolingCommand -Times 0 -Exactly -ParameterFilter { $ArgumentList -contains '-NoHash' }
        Should -Invoke Invoke-PcaiToolingCommand -Times 0 -Exactly -ParameterFilter { $ArgumentList -contains 'merge' }
    }
    It 'fast-forwards to the sampled commit when nothing changed' {
        Mock Test-PcaiRepoUnchanged { $null }
        # The verification step reads which refs carry this run's reflog nonce after the merge.
        Mock Invoke-PcaiToolingCommand {
            if ($Environment -and $Environment['GIT_REFLOG_ACTION']) { $global:PcaiTestNonce = $Environment['GIT_REFLOG_ACTION'] }
            $out = if ($ArgumentList -contains '--walk-reflogs') { "refs/heads/main@{0}`tbbb`t$($global:PcaiTestNonce): Fast-forward`nHEAD@{0}`tbbb`t$($global:PcaiTestNonce): Fast-forward" } else { '' }
            [pscustomobject]@{ ExitCode = 0; Stdout = $out; Stderr = ''; TimedOut = $false; Seconds = 0 }
        }
        $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root (Join-Path $TestDrive 'ff') -SkipBus) | Where-Object { $_ -isnot [string] }
        $status.repos[0].Action | Should -Be 'FastForwarded'
        Should -Invoke Invoke-PcaiToolingCommand -Times 1 -Exactly -ParameterFilter { $ArgumentList -contains 'merge' -and $ArgumentList -contains 'bbb' }
    }

    # Protects: checkout-specific reporting roles use the same repository probe as ordinary clones.
    # Detects: the configured checkout fetching or reaching the unattended fast-forward.
    # Needs: mocked repository observation and a disposable JSON policy file.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Invoke-PcaiToolingHealth.
    It 'reports a listed checkout without applying the otherwise eligible fast-forward' {
        $root = Join-Path $TestDrive 'report-only'
        $checkout = Join-Path $TestDrive 'report-only-checkout'
        $null = New-Item -ItemType Directory -Path $root, $checkout
        $script:behind.Path = $checkout
        Mock Find-PcaiToolingRepo { , @([pscustomobject]@{ Path = $script:behind.Path; Slug = $script:behind.Slug; Name = $script:behind.Name }) }
        Mock Invoke-PcaiParallel {
            , @(foreach ($itemValue in $Item) { & $Body $itemValue $Argument })
        }
        Mock Get-PcaiRepoState { $script:behind }
        @{ repoReportOnlyPaths = @($checkout); busEnabled = $false } | ConvertTo-Json |
            Set-Content -LiteralPath (Join-Path $root 'config.json')
        Mock Invoke-PcaiFastForward { throw 'report-only config entered repair' }
        $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root $root -SkipBus) | Where-Object { $_ -isnot [string] }
        $status.repos[0].Action | Should -Be 'ReportOnly'
        Should -Invoke Get-PcaiRepoState -Times 1 -Exactly -ParameterFilter { $NoFetch }
        Should -Invoke Invoke-PcaiFastForward -Times 0 -Exactly
    }
    It 'reports a fast-forward of the wrong ref as a warning needing its owner, and resets nothing' {
        Mock Test-PcaiRepoUnchanged { $null }
        $script:revParseCalls = 0
        Mock Invoke-PcaiToolingCommand {
            # The merge carries this run's nonce in GIT_REFLOG_ACTION; the fake reflog echoes it back.
            if ($Environment -and $Environment['GIT_REFLOG_ACTION']) { $global:PcaiTestNonce = $Environment['GIT_REFLOG_ACTION'] }
            $out = if ($ArgumentList -contains '--show-current') { 'feat/x' }
            elseif ($ArgumentList -contains '--walk-reflogs') { "refs/heads/feat/x@{0}`tbbb`t$($global:PcaiTestNonce): Fast-forward`nHEAD@{0}`tbbb`t$($global:PcaiTestNonce): Fast-forward`nrefs/heads/feat/x@{1}`taaa`tbranch: Created from HEAD" }
            elseif ($ArgumentList -contains 'rev-parse') { $script:revParseCalls++; if ($script:revParseCalls -eq 1) { 'bbb' } else { 'aaa' } } else { '' }
            [pscustomobject]@{ ExitCode = 0; Stdout = $out; Stderr = ''; TimedOut = $false; Seconds = 0 }
        }
        $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root (Join-Path $TestDrive 'rolled') -SkipBus) | Where-Object { $_ -isnot [string] }
        $status.repos[0].Action | Should -Be 'FastForwardMisapplied'
        $status.severity | Should -Be 'warn'
        $status.summary | Should -Match 'needs owner \[PC-AI@main\(FastForwardMisapplied\)\]'
        $status.repos[0].Note | Should -Match 'reset --keep aaa'
        Should -Invoke Invoke-PcaiToolingCommand -Times 0 -Exactly -ParameterFilter { $ArgumentList -contains 'reset' -or $ArgumentList -contains 'update-ref' }
    }
    It 'raises the severity when a git inspection failed' {
        $script:behind | Add-Member -NotePropertyName InspectOk -NotePropertyValue $false
        $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root (Join-Path $TestDrive 'insp') -SkipBus) | Where-Object { $_ -isnot [string] }
        $status.repos[0].Action | Should -Be 'InspectFailed'
        $status.severity | Should -Be 'warn'
    }
    It 'raises the severity when the profile load reports runtime errors' {
        Mock Measure-PcaiProfileLoad { [pscustomobject]@{ Seconds = 0.5; ExitCode = 3; TimedOut = $false; FirstError = 'profile error: Import-Module failed' } }
        $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root (Join-Path $TestDrive 'err') -SkipBus -SkipFastForward) | Where-Object { $_ -isnot [string] }
        $status.severity | Should -Be 'warn'
        $status.summary | Should -Match 'exit=3 \(profile error: Import-Module failed\)'
    }
}

Describe 'Fast-forward cannot advance a branch other than the sampled one' -Tag 'Unit', 'Portable' -Skip:(-not [bool](Get-Command git -ErrorAction SilentlyContinue)) {
    # Why: revalidation and `git merge --ff-only` are separate commands, and merge advances whichever
    # branch is checked out when it runs. A switch inside that window used to fast-forward the wrong
    # branch silently (codex review of PR 345 at 93d54db7). Automatic undo was tried and dropped: any
    # reset acts on whatever is checked out when it runs, so a second switch could rewind an unrelated
    # branch (reviews at 43e4f72f, f5f39c97, 7c4e7735). Now only this run's own reflog entry (tagged
    # with its nonce) attributes a move, the ref is never reset, and the report names the ref's own
    # previous tip and the undo commands.
    # -BeforeMerge is the seam that opens the window deterministically.
    BeforeAll {
        function Invoke-TestGit {
            param([string]$Path, [string[]]$Argument)
            $out = & git -C $Path -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false -c core.hooksPath=.git/hooks @Argument 2>&1
            if ($LASTEXITCODE -ne 0) { throw "git $($Argument -join ' ') failed: $out" }
            ($out | Out-String).Trim()
        }
        # origin: c1 one, c2 two (the clone's main), c3 three (the target, fetched but not merged).
        # feat sits at c2 (same HEAD as main), featOld at c1 (an older ancestor), featNew at c3 (the target).
        function New-BehindCheckout {
            param([string]$Name, [switch]$LargeIndex)
            $root = Join-Path $TestDrive $Name
            $src = Join-Path $root 'src'
            $work = Join-Path $root 'work'
            $null = New-Item -ItemType Directory -Path $src
            Invoke-TestGit $src @('init', '-q', '-b', 'main') | Out-Null
            if ($LargeIndex) {
                foreach ($number in 1..2400) {
                    $path = Join-Path $src ('p{0:D4}-{1}.txt' -f $number, ('x' * 110))
                    [IO.File]::WriteAllText($path, 'fixture')
                }
                [IO.File]::WriteAllText((Join-Path $src 'zz-hidden.txt'), 'fixture')
                Invoke-TestGit $src @('add', '--all') | Out-Null
            }
            foreach ($word in 'one', 'two') {
                Set-Content -LiteralPath (Join-Path $src 'a.txt') -Value $word
                Invoke-TestGit $src @('add', 'a.txt') | Out-Null
                Invoke-TestGit $src @('commit', '-q', '-m', $word) | Out-Null
            }
            Invoke-TestGit $root @('clone', '-q', $src, $work) | Out-Null
            Invoke-TestGit $work @('branch', 'feat') | Out-Null
            Invoke-TestGit $work @('branch', 'featOld', 'HEAD~1') | Out-Null
            Set-Content -LiteralPath (Join-Path $src 'a.txt') -Value 'three'
            Invoke-TestGit $src @('commit', '-qam', 'three') | Out-Null
            Invoke-TestGit $work @('fetch', '-q', 'origin') | Out-Null
            Invoke-TestGit $work @('branch', 'featNew', 'origin/main') | Out-Null
            $state = Get-PcaiRepoState -Repo ([pscustomobject]@{ Path = $work; Slug = 'x/y'; Name = 'y' })
            [pscustomobject]@{ Work = $work; State = $state; Old = (Invoke-TestGit $work @('rev-parse', 'featOld')) }
        }
    }

    # Protects: scheduled parallel Git inspections and their fast-forward decisions.
    # Detects: missing dependencies in the isolated runspace that make real Git probes fail.
    # Needs: PowerShell 7, Git and the temporary checkout with a local origin created above.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Invoke-PcaiParallel.
    It 'inspects a real behind checkout in the scheduled parallel runspace' {
        $checkout = New-BehindCheckout 'parallel-probe'
        $repo = [pscustomobject]@{ Path = $checkout.Work; Slug = 'x/y'; Name = 'y' }
        $states = Invoke-PcaiParallel -Item @($repo) -Throttle 4 -Argument @{ NoFetch = $true } -Body {
            param($repo, $a)
            Get-PcaiRepoState -Repo $repo -NoFetch:($a.NoFetch)
        }
        $states.Count | Should -Be 1
        $state = $states[0]
        $state.InspectOk | Should -BeTrue -Because ($state.InspectErrors -join ', ')
        $state.Branch | Should -Be 'main'
        $state.Head | Should -Be $checkout.State.Head
        $state.Target | Should -Be $checkout.State.Target
        $state.Behind | Should -Be 1
        $state.RefFreshness | Should -Be 'Cached'
        Get-PcaiRepoAction -State $state | Should -Be 'FastForward'
        Invoke-TestGit $checkout.Work @('rev-parse', 'HEAD') | Should -Be $state.Head
    }

    # Protects: repair succeeds for the intended clean, freshly fetched checkout.
    # Detects: an overly broad safety gate or worktree/HEAD movement to an unintended ref.
    # Needs: Git and a temporary behind checkout with a known advertised origin default.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Invoke-PcaiFastForward.
    It 'fast-forwards the sampled branch when nothing changes' {
        $c = New-BehindCheckout 'happy'
        $c.State.RefFreshness | Should -Be 'Fetched'
        (Get-PcaiRepoAction -State $c.State) | Should -Be 'FastForward'
        $r = Invoke-PcaiFastForward -State $c.State
        $r.Action | Should -Be 'FastForwarded'
        Invoke-TestGit $c.Work @('rev-parse', 'main') | Should -Be $c.State.Target
        (Get-Content -LiteralPath (Join-Path $c.Work 'a.txt')) | Should -Be 'three'
    }

    # Protects: clean large indexes remain eligible for repair without hiding masked entries.
    # Detects: applying the captured-output cap to the listing or missing a late hidden index flag.
    # Needs: Git and a disposable behind checkout whose NUL-delimited index listing exceeds 256 KiB.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Get-PcaiRepoState, Test-PcaiRepoUnchanged.
    It 'samples and revalidates a large index without truncating the hidden-entry check' {
        $c = New-BehindCheckout 'large-index' -LargeIndex
        $raw = Invoke-PcaiToolingCommand -FilePath git -ArgumentList @('-C', $c.Work, 'ls-files', '-v', '-z')
        $raw.ExitCode | Should -Be -3
        $c.State.InspectOk | Should -BeTrue -Because ($c.State.InspectErrors -join ', ')
        Get-PcaiRepoAction -State $c.State | Should -Be 'FastForward'

        Invoke-TestGit $c.Work @('update-index', '--skip-worktree', 'zz-hidden.txt') | Out-Null
        Test-PcaiRepoUnchanged -State $c.State | Should -BeExactly 'hidden index changes appeared'
        $repo = [pscustomobject]@{ Path = $c.Work; Slug = 'x/y'; Name = 'y' }
        $state = Get-PcaiRepoState -Repo $repo -NoFetch
        Get-PcaiRepoAction -State $state | Should -Be 'HiddenChanges'
        Invoke-TestGit $c.Work @('rev-parse', 'HEAD') | Should -Be $c.State.Head

        Invoke-TestGit $c.Work @('update-index', '--no-skip-worktree', 'zz-hidden.txt') | Out-Null
        (Invoke-PcaiFastForward -State $c.State).Action | Should -Be 'FastForwarded'
        Invoke-TestGit $c.Work @('rev-parse', 'main') | Should -Be $c.State.Target
    }

    # Protects: identifiable failure when the current local origin cannot be fetched.
    # Detects: treating a failed fetch as fresh or falling back to stale data for repair.
    # Needs: temporary repository with an origin URL pointing to a nonexistent local path.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Get-PcaiRepoState.
    It 'keeps a failed fetch distinct from a cached comparison' {
        $c = New-BehindCheckout 'unavailable-origin'
        Invoke-TestGit $c.Work @('remote', 'set-url', 'origin', (Join-Path $TestDrive 'no-such-origin')) | Out-Null
        $state = Get-PcaiRepoState -Repo ([pscustomobject]@{ Path = $c.Work; Slug = 'x/y'; Name = 'y' })
        $state.RefFreshness | Should -Be 'FetchFailed'
        Get-PcaiRepoAction -State $state | Should -Be 'FetchFailed'
        (Invoke-PcaiFastForward -State $state).Action | Should -Be 'StaleSample'
        Invoke-TestGit $c.Work @('rev-parse', 'HEAD') | Should -Be $c.State.Head
    }

    # Protects: only samples of the actual origin default tip can be used for repair.
    # Detects: treating a restricted fetch that leaves an old cached default as verified.
    # Needs: local disposable Git repositories and a branch-specific fetch refspec.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Get-PcaiRepoState.
    It 'marks a restricted fetch unverified when it leaves the default ref stale' {
        $c = New-BehindCheckout 'restricted-fetch'
        $src = Join-Path (Split-Path -Parent $c.Work) 'src'
        Invoke-TestGit $src @('branch', 'side') | Out-Null
        Set-Content -LiteralPath (Join-Path $src 'a.txt') -Value 'four'
        Invoke-TestGit $src @('commit', '-qam', 'four') | Out-Null
        Invoke-TestGit $c.Work @('config', 'remote.origin.fetch', '+refs/heads/side:refs/remotes/origin/side') | Out-Null
        $state = Get-PcaiRepoState -Repo ([pscustomobject]@{ Path = $c.Work; Slug = 'x/y'; Name = 'y' })
        $state.Target | Should -Be $c.State.Target
        $state.Target | Should -Not -Be (Invoke-TestGit $src @('rev-parse', 'HEAD'))
        $state.RefFreshness | Should -Be 'Unverified'
        $state.InspectOk | Should -BeFalse
        Get-PcaiRepoAction -State $state | Should -Be 'InspectFailed'
        (Invoke-PcaiFastForward -State $state).Action | Should -Be 'StaleSample'
        Invoke-TestGit $c.Work @('rev-parse', 'HEAD') | Should -Be $state.Head
    }

    # Protects: live origin default identity as well as the advertised commit.
    # Detects: a remote default branch switch missed when both branches share the same tip.
    # Needs: disposable Git repositories and a synthetic symbolic-ref switch on the local origin.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Test-PcaiRepoUnchanged.
    It 'refuses a sample when the origin default changes to an alias at the same commit' {
        $c = New-BehindCheckout 'origin-default-change'
        $src = Join-Path (Split-Path -Parent $c.Work) 'src'
        Invoke-TestGit $src @('branch', 'renamed-main') | Out-Null
        Invoke-TestGit $src @('symbolic-ref', 'HEAD', 'refs/heads/renamed-main') | Out-Null
        Invoke-TestGit $src @('rev-parse', 'HEAD') | Should -Be $c.State.Target
        $result = Invoke-PcaiFastForward -State $c.State
        $result.Action | Should -Be 'Changed'
        $result.Note | Should -Match 'published default tip unavailable or changed'
        Invoke-TestGit $c.Work @('rev-parse', 'HEAD') | Should -Be $c.State.Head
    }

    # Protects: stashed work remains an owner decision at inspection and repair time.
    # Detects: a clean-looking checkout authorized despite a new or existing stash.
    # Needs: a disposable behind checkout and one synthetic stash.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Test-PcaiRepoUnchanged.
    It 'reports stashed work and refuses a stash created after sampling' {
        $c = New-BehindCheckout 'stashed'
        Set-Content -LiteralPath (Join-Path $c.Work 'a.txt') -Value 'stashed custody'
        Invoke-TestGit $c.Work @('stash', 'push', '-q', '-m', 'fixture only') | Out-Null
        $stash = Invoke-TestGit $c.Work @('rev-parse', 'refs/stash')
        $state = Get-PcaiRepoState -Repo ([pscustomobject]@{ Path = $c.Work; Slug = 'x/y'; Name = 'y' }) -NoFetch
        Get-PcaiRepoAction -State $state | Should -Be 'Stashed'
        $state.HasStash | Should -BeTrue
        $result = Invoke-PcaiFastForward -State $c.State
        $result.Action | Should -Be 'Changed'
        $result.Note | Should -Match 'stash'
        Invoke-TestGit $c.Work @('rev-parse', 'HEAD') | Should -Be $c.State.Head
        Invoke-TestGit $c.Work @('rev-parse', 'refs/stash') | Should -Be $stash
    }

    # Protects: preservation of ordinary untracked checkout data.
    # Detects: representing a checkout with untracked files as eligible for unattended fast-forward.
    # Needs: temporary checkout that is behind and has exactly one untracked file.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Get-PcaiRepoAction.
    It 'reports an untracked checkout and leaves the file in place' {
        $c = New-BehindCheckout 'untracked'
        $path = Join-Path $c.Work 'untracked.txt'
        Set-Content -LiteralPath $path -Value 'untracked custody'
        $state = Get-PcaiRepoState -Repo ([pscustomobject]@{ Path = $c.Work; Slug = 'x/y'; Name = 'y' }) -NoFetch
        $state.Untracked | Should -Be 1
        Get-PcaiRepoAction -State $state | Should -Be 'Untracked'
        (Get-Content -LiteralPath $path) | Should -Be 'untracked custody'
    }

    # Protects: gitfiles in linked worktrees do not hide active operations.
    # Detects: looking under the literal checkout .git path instead of Git's metadata directory.
    # Needs: Git, a disposable linked worktree and a synthetic index lock marker.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Get-PcaiRepoState.
    It 'reports an index lock from a linked checkout git directory' {
        $c = New-BehindCheckout 'linked-operation'
        $linked = Join-Path $TestDrive 'linked-operation-checkout'
        Invoke-TestGit $c.Work @('worktree', 'add', '-q', '-b', 'linked-probe', $linked) | Out-Null
        Test-Path -LiteralPath (Join-Path $linked '.git') -PathType Leaf | Should -BeTrue
        $gitDirectory = Invoke-TestGit $linked @('rev-parse', '--absolute-git-dir')
        $lock = Join-Path $gitDirectory 'index.lock'
        Set-Content -LiteralPath $lock -Value 'fixture lock'
        try {
            $state = Get-PcaiRepoState -Repo ([pscustomobject]@{ Path = $linked; Slug = 'x/y'; Name = 'y' }) -NoFetch
            $state.Busy | Should -BeTrue
            Get-PcaiRepoAction -State $state | Should -Be 'Busy'
        } finally { Remove-Item -LiteralPath $lock }
    }

    # Protects: uncommitted work in a linked worktree is never described as merged, stale or removable.
    # Detects: labelling worktrees from `git branch --merged` alone, which reads refs and cannot see an edited or untracked file,
    #   so a worktree holding unsaved work was reported as a cleanup candidate and its branch counted as stale.
    # Needs: Git and two disposable linked worktrees on branches already merged into the fetched default (feat at c2, featOld at c1).
    # Positive control: the clean worktree on a merged branch is still reported as merged and its branch as stale, so the
    #   suppression cannot pass by the labels simply never appearing.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Get-PcaiRepoState.
    It 'does not report a dirty linked worktree as merged or stale, and still reports a clean one' {
        $c = New-BehindCheckout 'linked-dirty'
        $dirty = Join-Path $TestDrive 'linked-dirty-wt'
        $clean = Join-Path $TestDrive 'linked-clean-wt'
        Invoke-TestGit $c.Work @('worktree', 'add', '-q', $dirty, 'feat') | Out-Null
        Invoke-TestGit $c.Work @('worktree', 'add', '-q', $clean, 'featOld') | Out-Null
        Set-Content -LiteralPath (Join-Path $dirty 'unsaved.txt') -Value 'uncommitted work'
        $state = Get-PcaiRepoState -Repo ([pscustomobject]@{ Path = $c.Work; Slug = 'x/y'; Name = 'y' }) -NoFetch
        $byBranch = @{}
        foreach ($w in $state.Worktrees) { $byBranch[$w.Branch] = $w }

        $byBranch['feat'].Dirty | Should -BeTrue
        $byBranch['feat'].Why | Should -Not -Match 'merged|upstream gone|stale'
        $byBranch['feat'].Why | Should -Match 'dirty'
        $byBranch['feat'].NeedsAction | Should -BeFalse
        $state.StaleBranches | Should -Not -Contain 'feat'

        $byBranch['featOld'].Dirty | Should -BeFalse
        $byBranch['featOld'].Why | Should -Be 'merged'
        $byBranch['featOld'].NeedsAction | Should -BeTrue
        $state.StaleBranches | Should -Contain 'featOld'
        (Get-Content -LiteralPath (Join-Path $dirty 'unsaved.txt')) | Should -Be 'uncommitted work'
    }

    # Protects: locally masked edits survive checkout hygiene regardless of Git status output.
    # Detects: accepting each unsurfaced assume-unchanged or skip-worktree path as clean.
    # Needs: Git and a disposable behind checkout with one modified tracked file.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Get-PcaiRepoAction.
    It 'reports <Flag> index entries as hidden changes' -ForEach @(
        @{ Flag = '--assume-unchanged'; Case = 'assumed' }
        @{ Flag = '--skip-worktree'; Case = 'skipped' }
    ) {
        $c = New-BehindCheckout $Case
        Invoke-TestGit $c.Work @('update-index', $Flag, 'a.txt') | Out-Null
        Set-Content -LiteralPath (Join-Path $c.Work 'a.txt') -Value 'hidden custody'
        Invoke-TestGit $c.Work @('status', '--porcelain=v1') | Should -BeExactly ''
        $state = Get-PcaiRepoState -Repo ([pscustomobject]@{ Path = $c.Work; Slug = 'x/y'; Name = 'y' }) -NoFetch
        Get-PcaiRepoAction -State $state | Should -Be 'HiddenChanges'
    }

    # Protects: failed required subprobes retain an unknown inspection result.
    # Detects: silently treating unavailable branch, index or worktree metadata as clean.
    # Needs: a disposable checkout and a failed-only native probe mock.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Get-PcaiRepoState.
    It 'reports failed native inspection of <Probe>' -ForEach @(
        @{ Probe = '--show-current'; Case = 'failed-branch' }
        @{ Probe = '--absolute-git-dir'; Case = 'failed-git-dir' }
        @{ Probe = '-v'; Case = 'failed-hidden-index' }
    ) {
        $c = New-BehindCheckout $Case
        Mock Invoke-PcaiToolingCommand { & $script:RealToolingCommand @PesterBoundParameters }
        Mock Invoke-PcaiToolingCommand {
            [pscustomobject]@{ ExitCode = 128; Stdout = ''; Stderr = 'synthetic failure'; TimedOut = $false }
        } -ParameterFilter { $ArgumentList -contains $Probe }
        $state = Get-PcaiRepoState -Repo ([pscustomobject]@{ Path = $c.Work; Slug = 'x/y'; Name = 'y' }) -NoFetch
        $state.InspectOk | Should -BeFalse
        Get-PcaiRepoAction -State $state | Should -Be 'InspectFailed'
    }

    # Protects: ahead/behind counts describe the exact pair of commits retained in the sample.
    # Detects: use of mutable refs in the later rev-list subprocess.
    # Needs: Git, a disposable behind checkout and a mocked rev-list boundary.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Get-PcaiRepoState.
    It 'counts ahead and behind against the literal sampled commit pair' {
        $c = New-BehindCheckout 'sampled-revs'
        $pair = "$($c.State.Head)...$($c.State.Target)"
        Mock Invoke-PcaiToolingCommand { & $script:RealToolingCommand @PesterBoundParameters }
        Mock Invoke-PcaiToolingCommand {
            [pscustomobject]@{ ExitCode = 0; Stdout = "0`t1"; Stderr = ''; TimedOut = $false }
        } -ParameterFilter { $ArgumentList -contains 'rev-list' }
        $state = Get-PcaiRepoState -Repo ([pscustomobject]@{ Path = $c.Work; Slug = 'x/y'; Name = 'y' }) -NoFetch
        $state.Behind | Should -Be 1
        Should -Invoke Invoke-PcaiToolingCommand -Times 1 -Exactly -ParameterFilter { $ArgumentList -contains 'rev-list' -and $ArgumentList -ccontains $pair }
    }

    # Protects: a preflight observes its declared checkout in a process launched from another Git context.
    # Detects: inherited checkout locators overriding the requested working directory.
    # Needs: two disposable local repositories, with ambient Git paths scoped to this case.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Invoke-PcaiToolingCommand.
    It 'inspects the declared checkout even when ambient Git points to another checkout' {
        $checkout = New-BehindCheckout 'declared-repo'
        $other = New-BehindCheckout 'other-repo'
        Invoke-TestGit $other.Work @('switch', '-q', 'featOld') | Out-Null
        $savedDir = $env:GIT_DIR
        $savedTree = $env:GIT_WORK_TREE
        try {
            $env:GIT_DIR = Join-Path $other.Work '.git'
            $env:GIT_WORK_TREE = $other.Work
            $repo = [pscustomobject]@{ Path = $checkout.Work; Slug = 'x/y'; Name = 'y' }
            $sample = Get-PcaiRepoState -Repo $repo -NoFetch
            $sample.InspectOk | Should -BeTrue
            $sample.Branch | Should -BeExactly 'main'
            $sample.Head | Should -Be $checkout.State.Head
        } finally {
            $env:GIT_DIR = $savedDir
            $env:GIT_WORK_TREE = $savedTree
        }
    }

    # Protects: a candidate path must match Git's actual checkout root before a repository is fetched.
    # Detects: Git's upward discovery silently using an enclosing checkout.
    # Needs: a synthetic checkout with a nested directory and a mocked fetch sentinel.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Get-PcaiRepoState.
    It 'does not fetch when an enrolled path is inside another checkout' {
        $c = New-BehindCheckout 'wrong-root'
        $nested = (New-Item -ItemType Directory -Path (Join-Path $c.Work 'nested')).FullName
        Mock Invoke-PcaiToolingCommand { & $script:RealToolingCommand @PesterBoundParameters }
        Mock Invoke-PcaiToolingCommand { throw 'fetch entered for an unverified checkout path' } -ParameterFilter { $ArgumentList -contains 'fetch' }
        $sample = Get-PcaiRepoState -Repo ([pscustomobject]@{ Path = $nested; Slug = 'x/y'; Name = 'y' })
        $sample.InspectOk | Should -BeFalse
        $sample.InspectErrors | Should -Contain 'git checkout root does not match the enrolled path'
        Should -Invoke Invoke-PcaiToolingCommand -Times 0 -Exactly -ParameterFilter { $ArgumentList -contains 'fetch' }
    }

    # Protects: late worktree edits are preserved without auto-stashing them.
    # Detects: Git merge honoring merge.autostash after revalidation has already run.
    # Needs: a private checkout with merge.autostash=true and an edit inside the test seam.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Invoke-PcaiFastForward.
    It 'does not auto-stash or advance a checkout with a late tracked edit' {
        $c = New-BehindCheckout 'late-dirty'
        Invoke-TestGit $c.Work @('config', 'merge.autostash', 'true') | Out-Null
        $file = Join-Path $c.Work 'a.txt'
        $result = Invoke-PcaiFastForward -State $c.State -BeforeMerge { Set-Content -LiteralPath $file -Value 'late edit' }
        $result.Action | Should -Be 'FastForwardFailed'
        Invoke-TestGit $c.Work @('rev-parse', 'HEAD') | Should -Be $c.State.Head
        (Get-Content -LiteralPath $file) | Should -Be 'late edit'
        Invoke-TestGit $c.Work @('stash', 'list') | Should -BeExactly ''
    }
    It 'reports, and does not reset, a feature branch at the same HEAD checked out inside the window' {
        $c = New-BehindCheckout 'window'
        $r = Invoke-PcaiFastForward -State $c.State -BeforeMerge { Invoke-TestGit $c.Work @('switch', '-q', 'feat') | Out-Null }
        $r.Action | Should -Be 'FastForwardMisapplied'
        $r.Note | Should -Match ([regex]::Escape("reset --keep $($c.State.Head)"))
        Invoke-TestGit $c.Work @('rev-parse', 'feat') | Should -Be $c.State.Target -Because 'nothing is reset automatically'
        Invoke-TestGit $c.Work @('rev-parse', 'main') | Should -Be $c.State.Head
        # The reported undo works: on the branch, reset --keep returns it to its own previous tip.
        Invoke-TestGit $c.Work @('reset', '--keep', '-q', $c.State.Head) | Out-Null
        Invoke-TestGit $c.Work @('rev-parse', 'feat') | Should -Be $c.State.Head
        (Get-Content -LiteralPath (Join-Path $c.Work 'a.txt')) | Should -Be 'two'
    }
    It 'reports the older tip of a feature branch that sat on an older commit, not the sampled HEAD' {
        $c = New-BehindCheckout 'older'
        $r = Invoke-PcaiFastForward -State $c.State -BeforeMerge { Invoke-TestGit $c.Work @('switch', '-q', 'featOld') | Out-Null }
        $r.Action | Should -Be 'FastForwardMisapplied'
        $r.Note | Should -Match ([regex]::Escape("reset --keep $($c.Old)"))
        $r.Note | Should -Match ([regex]::Escape("update-ref refs/heads/featOld $($c.Old) $($c.State.Target)"))
        Invoke-TestGit $c.Work @('rev-parse', 'featOld') | Should -Be $c.State.Target
    }
    It 'leaves a feature branch that already sits at the target untouched' {
        $c = New-BehindCheckout 'atTarget'
        $r = Invoke-PcaiFastForward -State $c.State -BeforeMerge { Invoke-TestGit $c.Work @('switch', '-q', 'featNew') | Out-Null }
        $r.Action | Should -Be 'Changed'
        Invoke-TestGit $c.Work @('rev-parse', 'featNew') | Should -Be $c.State.Target -Because 'a no-op merge moved nothing, so nothing may be reset'
        Invoke-TestGit $c.Work @('rev-parse', 'main') | Should -Be $c.State.Head
        (Get-Content -LiteralPath (Join-Path $c.Work 'a.txt')) | Should -Be 'three'
    }
    # Why: with a tag of the same name, `%(refname:short)` prints the branch as `heads/feat`, so the
    # recorded tip was never found under `feat` and the branch stayed advanced (codex review of PR 345
    # at 849375e2, reproduced offline). Branch names are recorded with `%(refname:lstrip=2)`.
    It 'reports a feature branch whose name a tag shares under its plain name' {
        $c = New-BehindCheckout 'tagged'
        Invoke-TestGit $c.Work @('-c', 'tag.gpgSign=false', 'tag', 'feat', 'HEAD~1') | Out-Null
        $r = Invoke-PcaiFastForward -State $c.State -BeforeMerge { Invoke-TestGit $c.Work @('switch', '-q', 'feat') | Out-Null }
        $r.Action | Should -Be 'FastForwardMisapplied'
        $r.Note | Should -Match ([regex]::Escape("update-ref refs/heads/feat $($c.State.Head)"))
    }
    # Why: a recorded tip does not prove this run moved a branch. If the owner switched to a branch
    # and fast-forwarded it inside the window, this run's merge was a no-op, and resetting to the
    # recorded tip undid the owner's update; a detached HEAD advanced by the merge was left advanced
    # (codex review of PR 345 at f5f39c97). Only this run's own reflog entry, tagged with its nonce,
    # attributes a move to it.
    It 'leaves alone a branch the owner fast-forwarded inside the window' {
        $c = New-BehindCheckout 'owner-ff'
        $r = Invoke-PcaiFastForward -State $c.State -BeforeMerge {
            Invoke-TestGit $c.Work @('switch', '-q', 'feat') | Out-Null
            Invoke-TestGit $c.Work @('merge', '--ff-only', '-q', $c.State.Target) | Out-Null
        }
        $r.Action | Should -Be 'Changed'
        Invoke-TestGit $c.Work @('rev-parse', 'feat') | Should -Be $c.State.Target -Because "the owner's own fast-forward must survive"
    }
    It 'reports a HEAD detached inside the window and advanced by this run' {
        $c = New-BehindCheckout 'detached'
        $r = Invoke-PcaiFastForward -State $c.State -BeforeMerge { Invoke-TestGit $c.Work @('switch', '-q', '--detach') | Out-Null }
        $r.Action | Should -Be 'FastForwardMisapplied'
        $r.Note | Should -Match ([regex]::Escape("a detached HEAD advanced from"))
        $r.Note | Should -Match ([regex]::Escape("while still detached there: git -C"))
        $r.Note | Should -Match ([regex]::Escape("reset --keep $($c.State.Head)"))
        Invoke-TestGit $c.Work @('rev-parse', 'main') | Should -Be $c.State.Head
    }
    # Why: Git branch names are case-sensitive; PowerShell's -ne is not, so a branch `Main` passed as
    # the default `main` and could be fast-forwarded (codex review of PR 345 at 7c4e7735).
    It 'treats a branch differing only in case from the default as off-default' {
        $s = [pscustomobject]@{ Branch = 'Main'; DefaultBranch = 'main'; Head = 'a'; Target = 'b'; TrackedChanges = 0; Busy = $false; FetchOk = $true; InspectOk = $true; Ahead = 0; Behind = 1 }
        Get-PcaiRepoAction -State $s | Should -Be 'OffDefault'
    }
    # Why: deciding by what is checked out after the merge missed a switch to another branch before
    # the merge and back afterwards: the feature branch advanced and the run reported FastForwarded
    # (codex review of PR 345 at 582db040). The outcome is now decided by the refs carrying this
    # run's nonce.
    It 'reports a feature branch advanced while the checkout was switched away and back' {
        $c = New-BehindCheckout 'away-and-back'
        $r = Invoke-PcaiFastForward -State $c.State -BeforeMerge { Invoke-TestGit $c.Work @('switch', '-q', 'feat') | Out-Null } -AfterMerge { Invoke-TestGit $c.Work @('switch', '-q', 'main') | Out-Null }
        $r.Action | Should -Be 'FastForwardMisapplied'
        $r.Note | Should -Match ([regex]::Escape("branch 'feat' advanced from"))
        Invoke-TestGit $c.Work @('rev-parse', 'main') | Should -Be $c.State.Head -Because 'the sampled branch never moved'
        Invoke-TestGit $c.Work @('rev-parse', 'feat') | Should -Be $c.State.Target
    }
    # Why: with core.logAllRefUpdates=false and no reflog for the branch, the merge left no evidence,
    # and the absence of evidence read as "nothing moved" (codex review of PR 345 at 582db040). The
    # merge forces reflog updates on, so its move is always recorded.
    It 'still reports the wrong branch when the repository disables reflogs' {
        $c = New-BehindCheckout 'no-reflog'
        Invoke-TestGit $c.Work @('config', 'core.logAllRefUpdates', 'false') | Out-Null
        Remove-Item -LiteralPath (Join-Path $c.Work '.git/logs/refs/heads/feat') -Force
        $r = Invoke-PcaiFastForward -State $c.State -BeforeMerge { Invoke-TestGit $c.Work @('switch', '-q', 'feat') | Out-Null }
        $r.Action | Should -Be 'FastForwardMisapplied'
        $r.Note | Should -Match ([regex]::Escape("branch 'feat' advanced from unknown"))
        $r.Note | Should -Match 'previous tip is not in the reflog'
    }
    It 'fast-forwards the sampled branch when the repository disables reflogs' {
        $c = New-BehindCheckout 'no-reflog-happy'
        Invoke-TestGit $c.Work @('config', 'core.logAllRefUpdates', 'false') | Out-Null
        Remove-Item -LiteralPath (Join-Path $c.Work '.git/logs') -Recurse -Force
        (Invoke-PcaiFastForward -State $c.State).Action | Should -Be 'FastForwarded'
        Invoke-TestGit $c.Work @('rev-parse', 'main') | Should -Be $c.State.Target
    }
    # Why: an ignored local file passes every clean-checkout check (status ignores it), and a
    # fast-forward to a commit that starts tracking the same path replaced its contents, which were
    # never committed and so could not be recovered (codex review of PR 345 at 57f35770).
    # Protects: ignored local content stays intact when the fetched target tracks that path.
    # Detects: a checkout operation replacing an ignored file or advancing after refusing it.
    # Needs: a disposable checkout, local origin and untracked ignored settings.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1::Invoke-PcaiFastForward.
    It 'refuses a fast-forward that would overwrite an ignored local file' {
        $root = Join-Path $TestDrive 'ignored'
        $src = Join-Path $root 'src'
        $work = Join-Path $root 'work'
        $null = New-Item -ItemType Directory -Path $src
        Invoke-TestGit $src @('init', '-q', '-b', 'main') | Out-Null
        Set-Content -LiteralPath (Join-Path $src 'a.txt') -Value 'one'
        Invoke-TestGit $src @('add', 'a.txt') | Out-Null
        Invoke-TestGit $src @('commit', '-q', '-m', 'one') | Out-Null
        Invoke-TestGit $root @('clone', '-q', $src, $work) | Out-Null
        Set-Content -LiteralPath (Join-Path $src 'local.cfg') -Value 'upstream'
        Invoke-TestGit $src @('add', 'local.cfg') | Out-Null
        Invoke-TestGit $src @('commit', '-q', '-m', 'track local.cfg') | Out-Null
        Invoke-TestGit $work @('fetch', '-q', 'origin') | Out-Null
        Add-Content -LiteralPath (Join-Path $work '.git/info/exclude') -Value 'local.cfg'
        Set-Content -LiteralPath (Join-Path $work 'local.cfg') -Value 'my uncommitted settings'
        $state = Get-PcaiRepoState -Repo ([pscustomobject]@{ Path = $work; Slug = 'x/y'; Name = 'y' })
        Get-PcaiRepoAction -State $state | Should -Be 'FastForward' -Because 'an ignored file does not make the checkout dirty'
        $r = Invoke-PcaiFastForward -State $state
        $r.Action | Should -Be 'FastForwardFailed'
        Get-Content -LiteralPath (Join-Path $work 'local.cfg') | Should -Be 'my uncommitted settings'
        Invoke-TestGit $work @('rev-parse', 'main') | Should -Be $state.Head
    }
    It 'reports a stale branch by its plain name when a tag shares it' {
        $c = New-BehindCheckout 'stale-tagged'
        Invoke-TestGit $c.Work @('-c', 'tag.gpgSign=false', 'tag', 'featOld', 'HEAD') | Out-Null
        $state = Get-PcaiRepoState -Repo ([pscustomobject]@{ Path = $c.Work; Slug = 'x/y'; Name = 'y' }) -NoFetch
        $state.StaleBranches | Should -Contain 'featOld'
        $state.StaleBranches | Should -Not -Contain 'heads/featOld'
    }
    It 'reports Changed and moves nothing when the branch differs before the merge starts' {
        $c = New-BehindCheckout 'early'
        Invoke-TestGit $c.Work @('switch', '-q', 'feat') | Out-Null
        $r = Invoke-PcaiFastForward -State $c.State
        $r.Action | Should -Be 'Changed'
        Invoke-TestGit $c.Work @('rev-parse', 'feat') | Should -Be $c.State.Head
    }
}
Describe 'Read-only inspection leaves repositories and state untouched' -Tag 'Unit', 'Portable' {
    It 'does not rewrite .git/index when a tracked file''s timestamp changed' -Skip:(-not (Get-Command git -ErrorAction SilentlyContinue)) {
        $repo = Join-Path $TestDrive 'repo'
        $null = New-Item -ItemType Directory -Path $repo
        & git -C $repo init -q -b main 2>$null
        Set-Content -LiteralPath (Join-Path $repo 'a.txt') -Value 'one'
        & git -C $repo add a.txt
        & git -C $repo -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false commit -q -m init 2>$null
        (Get-Item -LiteralPath (Join-Path $repo 'a.txt')).LastWriteTimeUtc = [DateTime]::UtcNow.AddMinutes(5)
        $index = Join-Path $repo '.git/index'
        $before = (Get-FileHash -LiteralPath $index).Hash
        $null = Get-PcaiRepoState -Repo ([pscustomobject]@{ Path = $repo; Slug = 'x/y'; Name = 'y' }) -NoFetch
        (Get-FileHash -LiteralPath $index).Hash | Should -Be $before
    }
    It 'clears the SSH variables for the profile-load probe so the shim loads the full chain' {
        Mock Invoke-PcaiToolingCommand { [pscustomobject]@{ ExitCode = 0; Stdout = ''; Stderr = ''; TimedOut = $false; Seconds = 0.1 } }
        $null = Measure-PcaiProfileLoad
        Should -Invoke Invoke-PcaiToolingCommand -Times 1 -Exactly -ParameterFilter { $UnsetEnvironment -contains 'SSH_CONNECTION' -and $UnsetEnvironment -contains 'SSH_TTY' }
    }
}

Describe 'Help switches (AGENTS.md: -h and --help)' -Tag 'Unit', 'Portable' {
    It 'prints the comment-based help for <_>' -ForEach @('-h', '--help') {
        $path = Join-Path $repoRoot 'Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1'
        $out = & (Join-Path $PSHOME 'pwsh') -NoProfile -NonInteractive -File $path $_ 2>&1 | Out-String
        $LASTEXITCODE | Should -Be 0
        $out | Should -Match 'SYNOPSIS'
    }
}

Describe 'Tool shim resolution' -Tag 'Unit', 'Portable' {
    # Why: a tool that resolves and prints something is not necessarily healthy. A missing shared
    # library or a shim traceback produces output too (codex review of PR 345). The exit status
    # decides, with an allowance for tools whose --help legitimately exits nonzero and prints usage.
    Context 'help output versus execution failure' {
        BeforeAll {
            $bin = Join-Path $TestDrive 'toolbin'
            $null = New-Item -ItemType Directory -Path $bin
            function New-FakeTool {
                param([string]$Name, [string]$Line, [int]$Code)
                if ($IsWindows) {
                    $echo = ($Line -split '\|' | ForEach-Object { "echo $_" }) -join "`r`n"
                    [IO.File]::WriteAllText((Join-Path $bin "$Name.cmd"), "@echo off`r`n$echo`r`nexit /b $Code`r`n")
                } else {
                    $p = Join-Path $bin $Name
                    $echo = ($Line -split '\|' | ForEach-Object { "echo '$_'" }) -join "`n"
                    [IO.File]::WriteAllText($p, "#!/bin/sh`n$echo`nexit $Code`n")
                    & chmod +x $p
                }
            }
            New-FakeTool 'pcai-fake-ok' 'pcai-fake-ok 1.2.3 usage: pcai-fake-ok [options]' 0
            New-FakeTool 'pcai-fake-usage-nonzero' 'Usage: pcai-fake-usage-nonzero [options]' 2
            New-FakeTool 'pcai-fake-broken' 'error while loading shared libraries: libgone.so: cannot open shared object file' 127
            New-FakeTool 'pcai-fake-silent-failure' 'something unexpected happened' 1
            # ssh prints "unknown option -- -" first and its usage line second, exiting 255.
            New-FakeTool 'pcai-fake-ssh-like' 'unknown option -- -|usage: pcai-fake-ssh-like [-46AaCfGgKkMNnqsTtVvXxYy] [-B bind_interface]' 255
            $script:oldPath = $env:PATH
            $env:PATH = $bin + [IO.Path]::PathSeparator + $env:PATH
            $script:fake = Test-PcaiToolShim -Name @('pcai-fake-ok', 'pcai-fake-usage-nonzero', 'pcai-fake-broken', 'pcai-fake-silent-failure', 'pcai-fake-ssh-like') -TimeoutSeconds 30
        }
        AfterAll { $env:PATH = $script:oldPath }
        It 'accepts help output with exit 0' { ($script:fake | Where-Object Name -eq 'pcai-fake-ok').Ok | Should -BeTrue }
        # Why: on Windows these fixtures are .cmd files started with UseShellExecute=$false. A review of
        # PR 345 at f4087914 said such a launch fails. CreateProcess starts cmd.exe for a .cmd or .bat
        # file, so it runs; these assertions prove the script ran by its own exit code and output, which
        # a launch failure (no exit code, no output) cannot produce.
        It 'runs the fixture and captures its exit code and output' {
            $ok = $script:fake | Where-Object Name -eq 'pcai-fake-ok'
            $ok.ExitCode | Should -Be 0
            $ok.Help | Should -BeLike 'pcai-fake-ok 1.2.3 usage*'
            $nz = $script:fake | Where-Object Name -eq 'pcai-fake-usage-nonzero'
            $nz.ExitCode | Should -Be 2
            $nz.Help | Should -BeLike 'Usage: pcai-fake-usage-nonzero*'
            ($script:fake | Where-Object Name -eq 'pcai-fake-ssh-like').ExitCode | Should -Be 255
        }
        It 'accepts a usage message from a tool whose --help exits nonzero' { ($script:fake | Where-Object Name -eq 'pcai-fake-usage-nonzero').Ok | Should -BeTrue }
        It 'accepts a usage message that follows a one-line option complaint (ssh)' { ($script:fake | Where-Object Name -eq 'pcai-fake-ssh-like').Ok | Should -BeTrue }
        It 'rejects a loader failure even though it printed a line' {
            $r = $script:fake | Where-Object Name -eq 'pcai-fake-broken'
            $r.Ok | Should -BeFalse
            $r.ExitCode | Should -Be 127
        }
        It 'rejects a nonzero exit that is not a usage message' { ($script:fake | Where-Object Name -eq 'pcai-fake-silent-failure').Ok | Should -BeFalse }
        It 'does not claim a quick resolve-only check proved the tool runs' {
            $r = Test-PcaiToolShim -Name @('pcai-fake-broken') -ResolveOnly
            $r[0].Help | Should -Match 'quick: --help not run'
        }
    }
    It 'resolves pwsh and reports a missing tool as not ok' {
        $r = Test-PcaiToolShim -Name @('pwsh', 'pcai-no-such-tool-0b9f') -ResolveOnly
        ($r | Where-Object Name -eq 'pwsh').Ok | Should -BeTrue
        ($r | Where-Object Name -eq 'pcai-no-such-tool-0b9f').Ok | Should -BeFalse
    }
}

Describe 'Profile-load probe reports what a user would see, not silenced probes' -Tag 'Unit', 'Portable' {
    # Why: a profile that tests for a variable with `Get-Variable -ErrorAction SilentlyContinue`
    # still appends an ErrorRecord to $Error, although the host prints nothing and the shell is
    # healthy. dtm-work's private profile does this 13 times per load, and the probe used to exit 3
    # on `$Error.Count` ("Cannot find a variable with the name '__CoreProfileLoaded'"). A failing
    # profile is one whose load throws or writes an error to the error stream.
    BeforeAll {
        $script:profiles = Join-Path $TestDrive 'profiles'
        $null = New-Item -ItemType Directory -Path $script:profiles
        function New-ProbeProfile {
            param([string]$Name, [string]$Body)
            $p = Join-Path $script:profiles "$Name.ps1"
            [IO.File]::WriteAllText($p, $Body)
            return $p
        }
    }
    It 'accepts a profile whose existence checks are silenced with SilentlyContinue' {
        $p = New-ProbeProfile 'silent' @'
$null = Get-Variable -Name PcaiNoSuchVariable -Scope Global -ErrorAction SilentlyContinue
$null = Get-Item -LiteralPath 'Function:\PcaiNoSuchFunction' -ErrorAction SilentlyContinue
$null = Get-Command PcaiNoSuchCommand -ErrorAction SilentlyContinue
$env:PCAI_PROBE_RAN = '1'
'@
        $r = Measure-PcaiProfileLoad -ProfilePath $p
        $r.ExitCode | Should -Be 0
        $r.FirstError | Should -BeNullOrEmpty
        $r.TimedOut | Should -BeFalse
    }
    # Protects: full profile validation from a caller that opts out of normal shell startup.
    # Detects: inheriting the short circuit can hide a broken profile. Clearing it in the caller changes later shells.
    # Needs: a synthetic profile in TestDrive and a child pwsh. No installed profile runs.
    # Breadcrumb: Measure-PcaiProfileLoad in Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1
    # and the fast return in Config/PowerShell/Profile/Microsoft.PowerShell_profile.ps1.
    It 'checks the full profile without changing the caller fast startup setting' {
        $p = New-ProbeProfile 'fast-startup' @'
if ($env:PCAI_PROFILE_FAST -eq '1') { return }
throw 'full profile failed after fast startup guard'
'@
        $saved = $env:PCAI_PROFILE_FAST
        try {
            $env:PCAI_PROFILE_FAST = '1'
            $r = Measure-PcaiProfileLoad -ProfilePath $p
            $env:PCAI_PROFILE_FAST | Should -BeExactly '1'
            $r.TimedOut | Should -BeFalse
            $r.ExitCode | Should -Be 3
            $r.FirstError | Should -Match 'full profile failed after fast startup guard'
        } finally {
            $env:PCAI_PROFILE_FAST = $saved
        }
    }
    It 'rejects a profile that throws, and names the message' {
        $p = New-ProbeProfile 'throws' "throw 'pcai probe boom'"
        $r = Measure-PcaiProfileLoad -ProfilePath $p
        $r.ExitCode | Should -Be 3
        $r.FirstError | Should -Match 'pcai probe boom'
    }
    It 'rejects a profile that writes a non-terminating error nobody silenced' {
        $p = New-ProbeProfile 'loud' '$null = Get-Variable -Name PcaiNoSuchVariable -Scope Global'
        $r = Measure-PcaiProfileLoad -ProfilePath $p
        $r.ExitCode | Should -Be 3
        $r.FirstError | Should -Match 'PcaiNoSuchVariable'
    }
    It 'rejects a profile that fails to parse' {
        $p = New-ProbeProfile 'syntax' 'if ($true) { '
        (Measure-PcaiProfileLoad -ProfilePath $p).ExitCode | Should -Be 3
    }
    It 'checks every profile in the list, so a late failure is not hidden by an earlier clean file' {
        $good = New-ProbeProfile 'first-good' '$x = 1'
        $bad = New-ProbeProfile 'second-bad' "throw 'second failed'"
        $r = Measure-PcaiProfileLoad -ProfilePath @($good, $bad)
        $r.ExitCode | Should -Be 3
        $r.FirstError | Should -Match 'second failed'
    }
    It 'treats a missing profile file as nothing to load' {
        (Measure-PcaiProfileLoad -ProfilePath (Join-Path $script:profiles 'does-not-exist.ps1')).ExitCode | Should -Be 0
    }
}

Describe 'Debounce delays a run instead of dropping it' -Tag 'Unit', 'Portable' {
    # Why: with a leading-edge drop and a 600 s window, a ToolingHealth task started by hand seven
    # minutes after the logon run exited 0, printed "debounced" into a hidden window and left
    # status.json at the old evaluation. The window now trails (as LinkHealth does): a run that
    # starts inside it waits out the rest and then evaluates, so status.json always catches up.
    BeforeEach {
        Mock Find-PcaiToolingRepo { , @() }
        Mock Invoke-PcaiParallel { , @() }
        Mock Get-PcaiProfileChain { , @() }
        Mock Measure-PcaiProfileLoad { [pscustomobject]@{ Seconds = 0.1; ExitCode = 0; TimedOut = $false; FirstError = $null } }
        Mock Test-PcaiToolShim { , @() }
        Mock Get-PcaiOpenPullRequest { , @() }
        # Unit tests never read this host's PATH: the machine PATH audit is stubbed as clean, and launching the real
        # audit (the only caller that passes -NoHash) fails the test.
        Mock Get-PcaiMachinePathAudit { [pscustomobject]@{ Checked = $true; Reason = $null; ExitCode = 0; Error = 0; Warn = 0; Errors = @() } }
        Mock Invoke-PcaiToolingCommand { throw 'a unit test launched the live machine PATH audit' } -ParameterFilter { $ArgumentList -contains '-NoHash' }
        $script:root = Join-Path $TestDrive ('debounce-' + [guid]::NewGuid().ToString('n'))
        $null = New-Item -ItemType Directory -Path $script:root
        [IO.File]::WriteAllText((Join-Path $script:root 'config.json'), '{ "busEnabled": false }')
    }
    It 'waits out the interval, then evaluates and writes a fresh status' {
        [IO.File]::WriteAllText((Join-Path $script:root 'last-run.txt'), [DateTime]::UtcNow.ToString('o'))
        $sw = [Diagnostics.Stopwatch]::StartNew()
        $status = @(Invoke-PcaiToolingHealth -RunTrigger Event -Root $script:root -MinInterval 3) | Where-Object { $_ -isnot [string] }
        $sw.Stop()
        $status | Should -Not -BeNullOrEmpty
        $status.debounceWaitSeconds | Should -BeGreaterThan 1
        $sw.Elapsed.TotalSeconds | Should -BeGreaterThan 1.5
        $written = Get-Content -LiteralPath (Join-Path $script:root 'status.json') -Raw | ConvertFrom-Json
        $written.evaluatedAtUtc | Should -Not -BeNullOrEmpty
        $written.debounceWaitSeconds | Should -BeGreaterThan 1
    }
    It 'does not wait when the last run is older than the interval' {
        [IO.File]::WriteAllText((Join-Path $script:root 'last-run.txt'), [DateTime]::UtcNow.AddMinutes(-5).ToString('o'))
        $status = @(Invoke-PcaiToolingHealth -RunTrigger Event -Root $script:root -MinInterval 60) | Where-Object { $_ -isnot [string] }
        $status.debounceWaitSeconds | Should -Be 0
    }
    It 'does not wait for a manual run' {
        [IO.File]::WriteAllText((Join-Path $script:root 'last-run.txt'), [DateTime]::UtcNow.ToString('o'))
        $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root $script:root -MinInterval 60) | Where-Object { $_ -isnot [string] }
        $status.debounceWaitSeconds | Should -Be 0
        Should -Invoke Get-PcaiMachinePathAudit -Times 1 -Exactly
        Should -Invoke Invoke-PcaiToolingCommand -Times 0 -Exactly -ParameterFilter { $ArgumentList -contains '-NoHash' }
    }
    It 'treats an unreadable stamp as no stamp rather than failing the run' {
        [IO.File]::WriteAllText((Join-Path $script:root 'last-run.txt'), 'not a date')
        $status = @(Invoke-PcaiToolingHealth -RunTrigger Event -Root $script:root -MinInterval 60) | Where-Object { $_ -isnot [string] }
        $status.debounceWaitSeconds | Should -Be 0
    }
    It 'caps the window well inside the task time limit' {
        $attr = (Get-Command (Join-Path $repoRoot 'Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1')).Parameters['MinIntervalSeconds'].Attributes |
            Where-Object { $_ -is [System.Management.Automation.ValidateRangeAttribute] }
        $attr.MaxRange | Should -BeLessOrEqual 300
    }
}

Describe 'A checkout reached through a junction or symlink is one checkout' -Tag 'Unit', 'Portable' {
    # Why: on dtm-p1gen9 `C:\codedev\PC_AI` is a junction to `C:\codedev\PC-AI` and
    # `~\.claude` is a junction to `C:\codedev\dtm-claude`. Discovery listed each twice, and the
    # parallel pass then fetched one repository from two runspaces ("cannot lock ref
    # 'refs/remotes/origin/main'": FetchFailed) and fast-forwarded it from one path while the other
    # saw "HEAD moved since sampling" (Changed). Both read as problems that did not exist.
    BeforeAll {
        $script:linkRoot = Join-Path $TestDrive 'links'
        $null = New-Item -ItemType Directory -Path $script:linkRoot
        function New-ConfigRepo {
            param([string]$Path, [string]$Url)
            $null = New-Item -ItemType Directory -Path (Join-Path $Path '.git') -Force
            [IO.File]::WriteAllText((Join-Path $Path '.git/config'), "[remote `"origin`"]`n`turl = $Url`n")
        }
        function New-DirectoryLink {
            param([string]$Link, [string]$Target)
            $null = New-Item -ItemType $(if ($IsWindows) { 'Junction' } else { 'SymbolicLink' }) -Path $Link -Target $Target
        }
        function New-FindConfig {
            param([string[]]$Paths = @(), [string[]]$Roots = @())
            [pscustomobject]@{ repoNames = @('PC-AI', 'dtm-claude'); repoRoots = $Roots; repoPaths = $Paths }
        }
    }
    It 'reports a root-level junction once, as the real directory' {
        $root = Join-Path $script:linkRoot 'root1'
        $null = New-Item -ItemType Directory -Path $root
        New-ConfigRepo -Path (Join-Path $root 'PC-AI') -Url 'https://github.com/David-Martel/PC-AI.git'
        New-DirectoryLink -Link (Join-Path $root 'PC_AI') -Target (Join-Path $root 'PC-AI')
        $found = Find-PcaiToolingRepo -Config (New-FindConfig -Roots @($root))
        $found.Count | Should -Be 1
        $found[0].Path | Should -Be (Join-Path $root 'PC-AI')
    }
    It 'keeps the real directory even when the junction is listed first (repoPaths)' {
        $root = Join-Path $script:linkRoot 'root2'
        $home2 = Join-Path $script:linkRoot 'home2'
        $null = New-Item -ItemType Directory -Path $root, $home2
        New-ConfigRepo -Path (Join-Path $root 'dtm-claude') -Url 'git@github.com:David-Martel/dtm-claude.git'
        New-DirectoryLink -Link (Join-Path $home2 '.claude') -Target (Join-Path $root 'dtm-claude')
        $found = Find-PcaiToolingRepo -Config (New-FindConfig -Paths @((Join-Path $home2 '.claude')) -Roots @($root))
        $found.Count | Should -Be 1
        $found[0].Path | Should -Be (Join-Path $root 'dtm-claude')
        $found[0].Name | Should -Be 'dtm-claude'
    }
    # Protects: one fetch and fast-forward decision per physical checkout.
    # Detects: duplicate discovery through a linked parent of a shared checkout.
    # Needs: a local filesystem that supports directory junctions or symlinks.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1
    It 'reports one checkout through both an ordinary child and a link under aliased roots' {
        $storage = Join-Path $script:linkRoot 'storage'
        $sharedAlias = Join-Path $script:linkRoot 'storage-alias'
        $checkout = Join-Path $storage 'PC-AI'
        $null = New-Item -ItemType Directory -Path $storage
        New-ConfigRepo -Path $checkout -Url 'https://github.com/David-Martel/PC-AI.git'
        New-DirectoryLink -Link $sharedAlias -Target $storage
        $nested = Join-Path $sharedAlias 'PC-AI'
        $directLink = Join-Path $script:linkRoot 'checkout-link'
        New-DirectoryLink -Link $directLink -Target $nested

        $found = Find-PcaiToolingRepo -Config (New-FindConfig -Paths @($nested, $directLink) -Roots @($storage))

        $found.Count | Should -Be 1
        $found[0].Path | Should -Be $checkout
    }
    It 'keeps two separate clones of the same repository' {
        $root = Join-Path $script:linkRoot 'root3'
        $null = New-Item -ItemType Directory -Path $root
        New-ConfigRepo -Path (Join-Path $root 'PC-AI') -Url 'https://github.com/David-Martel/PC-AI.git'
        New-ConfigRepo -Path (Join-Path $root 'PC-AI-second') -Url 'https://github.com/David-Martel/PC-AI.git'
        (Find-PcaiToolingRepo -Config (New-FindConfig -Roots @($root))).Count | Should -Be 2
    }
    It 'keeps a linked repository that has no separate real path in the list' {
        $root = Join-Path $script:linkRoot 'root4'
        $elsewhere = Join-Path $script:linkRoot 'elsewhere4'
        $null = New-Item -ItemType Directory -Path $root, $elsewhere
        New-ConfigRepo -Path (Join-Path $elsewhere 'checkout') -Url 'https://github.com/David-Martel/PC-AI.git'
        New-DirectoryLink -Link (Join-Path $root 'PC-AI') -Target (Join-Path $elsewhere 'checkout')
        $found = Find-PcaiToolingRepo -Config (New-FindConfig -Roots @($root))
        $found.Count | Should -Be 1
        $found[0].Path | Should -Be (Join-Path $elsewhere 'checkout')
    }
}

Describe 'Process exit code' -Tag 'Unit', 'Portable' {
    # Protects: the exit-code contract. The command line keeps 0 ok / 2 warn / 1 fail; a scheduled task
    #           passes -ExitZeroOnWarning so a repository, shim or profile warning does not report 0x2 as
    #           a failed task run while the real signal is already in status.json and on agent-bus.
    # Detects: a scheduled task reporting 0x2 on every run, a switch hiding ok/warn on the command line,
    #          or -ExitZeroOnWarning hiding a genuine fail or unknown severity.
    # Needs: PowerShell only. Breadcrumb: Invoke-PcaiToolingHealth.ps1::Get-PcaiToolingHealthExitCode.
    It 'returns <Code> for severity <Severity> with ExitZeroOnWarning=<Zero>' -ForEach @(
        @{ Severity = 'ok'; Zero = $false; Code = 0 }
        @{ Severity = 'warn'; Zero = $false; Code = 2 }
        @{ Severity = 'fail'; Zero = $false; Code = 1 }
        @{ Severity = 'unknown'; Zero = $false; Code = 1 }
        @{ Severity = 'ok'; Zero = $true; Code = 0 }
        @{ Severity = 'warn'; Zero = $true; Code = 0 }
        @{ Severity = 'fail'; Zero = $true; Code = 1 }
        @{ Severity = 'unknown'; Zero = $true; Code = 1 }
    ) {
        Get-PcaiToolingHealthExitCode -Severity $Severity -ExitZeroOnWarning:$Zero | Should -Be $Code
    }

    # Protects: the script's final `exit` expression, which no other test runs (the script body is skipped
    #           when the file is dot-sourced).
    # Detects: the script bypassing Get-PcaiToolingHealthExitCode or miswiring -ExitZeroOnWarning.
    # Needs: the script's AST; the exit expression is evaluated with a stand-in status object.
    It 'evaluates the final exit expression to the contract for <Severity> with ExitZeroOnWarning=<Zero>' -ForEach @(
        @{ Severity = 'ok'; Zero = $false; Code = 0 }
        @{ Severity = 'warn'; Zero = $false; Code = 2 }
        @{ Severity = 'warn'; Zero = $true; Code = 0 }
        @{ Severity = 'fail'; Zero = $true; Code = 1 }
        @{ Severity = 'other'; Zero = $true; Code = 1 }
    ) {
        $path = Join-Path $repoRoot 'Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1'
        $ast = [System.Management.Automation.Language.Parser]::ParseFile($path, [ref]$null, [ref]$null)
        $exits = @($ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.ExitStatementAst] -and $n.Pipeline -and $n.Pipeline.Extent.Text -match 'Get-PcaiToolingHealthExitCode' }, $true))
        $exits.Count | Should -Be 1
        $statusObject = [pscustomobject]@{ severity = $Severity }
        $ExitZeroOnWarning = [switch]$Zero
        & ([scriptblock]::Create($exits[0].Pipeline.Extent.Text)) | Should -Be $Code
    }
}

# Home-folder hygiene (owner direction 2026-12-14). On that day about 600 one-off scripts, logs,
# bundles and archives were found at the top level of the home folder across five hosts. These
# controls pin what the report counts, what it ignores, and that it only ever reads.

Describe 'Home top-level loose files are counted by name and never touched' -Tag 'Unit', 'Portable' {
    BeforeAll {
        function New-HomeFile {
            param([string]$Dir, [string]$Name, [double]$AgeHours = 72, [string]$Content = 'x')
            $path = Join-Path $Dir $Name
            [IO.File]::WriteAllText($path, $Content)
            [IO.File]::SetLastWriteTimeUtc($path, [DateTime]::UtcNow.AddHours(-$AgeHours))
            $path
        }
        # Directory timestamps are lazily updated by NTFS and move on their own; compare files by size and time, directories by name.
        function Get-Listing { param([string]$Dir) (@(Get-ChildItem -LiteralPath $Dir -Recurse -Force | ForEach-Object { if ($_.PSIsContainer) { '{0}|dir' -f $_.FullName.Substring($Dir.Length) } else { '{0}|{1}|{2}' -f $_.FullName.Substring($Dir.Length), $_.Length, $_.LastWriteTimeUtc.Ticks } }) | Sort-Object) -join "`n" }
        $script:fakeHome = (New-Item -ItemType Directory -Path (Join-Path $TestDrive 'home')).FullName
        $null = New-HomeFile $script:fakeHome 'old.ps1' -Content 'SECRET-CONTENT-MARKER'
        $null = New-HomeFile $script:fakeHome 'old.log'
        $null = New-HomeFile $script:fakeHome 'fresh.sh' -AgeHours 1          # inside the 24 h grace period
        $null = New-HomeFile $script:fakeHome '.hidden.sh'                    # dotfile
        $null = New-HomeFile $script:fakeHome 'AGENTS.md'                     # built-in allowlist
        $null = New-HomeFile $script:fakeHome 'profile.ps1'                   # built-in allowlist despite a script extension
        $null = New-HomeFile $script:fakeHome 'kept.ps1'                      # allowlisted by configuration in the tests below
        $null = New-HomeFile $script:fakeHome 'x'                             # one-character mis-redirected output
        $null = New-HomeFile $script:fakeHome 'long-name-no-extension'        # not a short junk name
        $null = New-HomeFile $script:fakeHome 'NTUSER.DAT.LOG'                # Windows profile file
        $null = New-HomeFile $script:fakeHome 'notes.txt'                     # extension outside the list
        $null = New-Item -ItemType Directory -Path (Join-Path $script:fakeHome 'scratch.ps1')   # a directory is not a file
        $null = New-HomeFile (Join-Path $script:fakeHome 'scratch.ps1') 'inner.ps1'             # only the top level is listed
        $script:before = Get-Listing $script:fakeHome
    }

    # Protects: the check reports what an agent left behind and nothing legitimate.
    # Detects: counting a fresh file, a dotfile, an allowlisted name, a directory, a nested file or a
    #          profile file, or missing the extension and short-name rules.
    # Needs: a fake home with one file per rule. Breadcrumb: Get-PcaiHomeLooseFile.
    It 'counts an old script, an old log and a one-character name, and nothing else' {
        $r = Get-PcaiHomeLooseFile -HomePath $script:fakeHome -Allow @('kept.ps1')
        $r.Checked | Should -BeTrue
        $r.Count | Should -Be 3
        $r.Samples | Should -Be @('old.log', 'old.ps1', 'x')
        $r.NewestAgeHours | Should -BeGreaterThan 71
    }
    It 'counts an allowlisted name again once it leaves the configured allowlist' {
        # Positive control for the allowlist: the same home must differ by exactly the configured name.
        (Get-PcaiHomeLooseFile -HomePath $script:fakeHome).Count | Should -Be 4
    }
    It 'counts a file that is inside the grace period only when the grace period is zero' {
        (Get-PcaiHomeLooseFile -HomePath $script:fakeHome -Allow @('kept.ps1') -GraceHours 0).Samples | Should -Contain 'fresh.sh'
        (Get-PcaiHomeLooseFile -HomePath $script:fakeHome -Allow @('kept.ps1') -GraceHours 24).Samples | Should -Not -Contain 'fresh.sh'
    }
    It 'lists at most 20 sample names but counts every file' {
        $big = (New-Item -ItemType Directory -Path (Join-Path $TestDrive 'bighome')).FullName
        1..25 | ForEach-Object { $null = New-HomeFile $big ('junk{0:d2}.log' -f $_) }
        $r = Get-PcaiHomeLooseFile -HomePath $big
        $r.Count | Should -Be 25
        $r.Samples.Count | Should -Be 20
    }
    It 'reports an unreadable home as unchecked instead of failing' {
        $r = Get-PcaiHomeLooseFile -HomePath (Join-Path $TestDrive 'no-such-home')
        $r.Checked | Should -BeFalse
        $r.Count | Should -Be 0
        $r.Error | Should -Not -BeNullOrEmpty
    }

    # Protects: report-only. Detects: any delete, move, rewrite or touch of the home folder.
    # Needs: the listing taken before any run above. Breadcrumb: Get-PcaiHomeLooseFile.
    It 'leaves every file and directory exactly as it was (positive control: the listing is not empty)' {
        ($script:before -split "`n").Count | Should -BeGreaterThan 10
        # The comparison itself must be able to fail: removing one file from a scratch copy changes the listing.
        $probe = (New-Item -ItemType Directory -Path (Join-Path $TestDrive 'probe')).FullName
        $null = New-HomeFile $probe 'a.log'
        $listed = Get-Listing $probe
        Remove-Item -LiteralPath (Join-Path $probe 'a.log')
        Get-Listing $probe | Should -Not -Be $listed
        Get-Listing $script:fakeHome | Should -Be $script:before
    }

    Context 'through the full report' {
        BeforeEach {
            Mock Find-PcaiToolingRepo { , @() }
            Mock Invoke-PcaiParallel { , @() }
            Mock Get-PcaiProfileChain { , @() }
            Mock Measure-PcaiProfileLoad { [pscustomobject]@{ Seconds = 0.5; ExitCode = 0; TimedOut = $false; FirstError = $null } }
            Mock Test-PcaiToolShim { , @([pscustomobject]@{ Name = 'git'; Path = 'git'; Length = 1; Ok = $true; Help = 'usage'; Shadowed = @() }) }
            Mock Get-PcaiOpenPullRequest { , @() }
            # Unit tests never read this host's PATH: the machine PATH audit is stubbed as clean, and launching the real
            # audit (the only caller that passes -NoHash) fails the test.
            Mock Get-PcaiMachinePathAudit { [pscustomobject]@{ Checked = $true; Reason = $null; ExitCode = 0; Error = 0; Warn = 0; Errors = @() } }
            Mock Invoke-PcaiToolingCommand { throw 'a unit test launched the live machine PATH audit' } -ParameterFilter { $ArgumentList -contains '-NoHash' }
            function Write-Policy {
                param([string]$Name, [int]$Threshold)
                $root = (New-Item -ItemType Directory -Force -Path (Join-Path $TestDrive $Name)).FullName
                @{ homeRoot = $script:fakeHome; homeLooseAllow = @('kept.ps1'); homeLooseThreshold = $Threshold; agentsDocsDir = (Join-Path $TestDrive 'no-agents'); busEnabled = $false } |
                    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $root 'config.json')
                $root
            }
        }
        # Protects: the severity rule and summary wording. Detects: a count above the threshold that
        # stays ok, a count within it that raises severity, and file contents reaching the output.
        # Needs: mocked repository, profile and tool boundaries. Breadcrumb: Invoke-PcaiToolingHealth.
        It 'raises severity to warn, never fail, above the threshold, and names the guidance' -ForEach @(
            @{ Mode = 'full'; Quick = $false; Dry = $false }, @{ Mode = 'quick'; Quick = $true; Dry = $false }, @{ Mode = 'dry run'; Quick = $false; Dry = $true }
        ) {
            $root = Write-Policy -Name "over-$Mode" -Threshold 2
            $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root $root -SkipBus -IsQuick:$Quick -IsDryRun:$Dry) | Where-Object { $_ -isnot [string] }
            $status.homeLoose.Count | Should -Be 3
            $status.homeLoose.Threshold | Should -Be 2
            $status.severity | Should -Be 'warn'
            $status.summary | Should -Match 'home loose files 3 \(> 2\)'
            $status.summary | Should -Match 'session scratch directory'
            ($status | ConvertTo-Json -Depth 8) + $status.summary | Should -Not -Match 'SECRET-CONTENT-MARKER'
        }
        It 'reports the count but stays ok when it is within the threshold' {
            $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root (Write-Policy -Name 'within' -Threshold 10) -SkipBus) | Where-Object { $_ -isnot [string] }
            $status.severity | Should -Be 'ok'
            $status.summary | Should -Match 'home loose files 3 \(> 10\)'
            $status.summary | Should -Not -Match 'session scratch directory'
            Should -Invoke Get-PcaiMachinePathAudit -Times 1 -Exactly
            Should -Invoke Invoke-PcaiToolingCommand -Times 0 -Exactly -ParameterFilter { $ArgumentList -contains '-NoHash' }
        }
        It 'omits the clause entirely when nothing is loose' {
            $empty = (New-Item -ItemType Directory -Path (Join-Path $TestDrive 'empty-home')).FullName
            $root = (New-Item -ItemType Directory -Path (Join-Path $TestDrive 'nothing')).FullName
            @{ homeRoot = $empty; agentsDocsDir = (Join-Path $TestDrive 'no-agents'); busEnabled = $false } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $root 'config.json')
            $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root $root -SkipBus) | Where-Object { $_ -isnot [string] }
            $status.homeLoose.Count | Should -Be 0
            $status.summary | Should -Not -Match 'home loose files'
            $status.severity | Should -Be 'ok'
        }
        It 'leaves the home folder unchanged after a full run' {
            $null = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root (Write-Policy -Name 'readonly' -Threshold 1) -SkipBus)
            Get-Listing $script:fakeHome | Should -Be $script:before
        }
    }
}

Describe '~/.agents documents are compared with the published copies and never copied' -Tag 'Unit', 'Portable' -Skip:(-not [bool](Get-Command git -ErrorAction SilentlyContinue)) {
    BeforeAll {
        # A hermetic git: no user or system configuration (a signing or hook setting must not reach the fixture).
        $script:savedGit = @{ G = $env:GIT_CONFIG_GLOBAL; S = $env:GIT_CONFIG_NOSYSTEM }
        $emptyConfig = Join-Path $TestDrive 'empty.gitconfig'
        [IO.File]::WriteAllText($emptyConfig, '')
        $env:GIT_CONFIG_GLOBAL = $emptyConfig
        $env:GIT_CONFIG_NOSYSTEM = '1'
        function Invoke-FixtureGit { param([string[]]$GitArgs) $out = & git @GitArgs 2>&1; if ($LASTEXITCODE -ne 0) { throw "git $($GitArgs -join ' ') failed: $out" }; $out }
        function Write-Utf8 { param([string]$Path, [string]$Text) [IO.File]::WriteAllBytes($Path, [Text.UTF8Encoding]::new($false).GetBytes($Text)) }
        function Get-AgentsHashes { param([string]$Dir) @(Get-ChildItem -LiteralPath $Dir -Force | Get-FileHash -Algorithm SHA256 | ForEach-Object { '{0}|{1}' -f (Split-Path $_.Path -Leaf), $_.Hash }) | Sort-Object }

        # The published side: a repository whose origin/main ref carries docs/reference/*.md.
        $script:repo = (New-Item -ItemType Directory -Path (Join-Path $TestDrive 'dtm-claude')).FullName
        $null = Invoke-FixtureGit @('-C', $script:repo, 'init', '--quiet', '-b', 'main')
        $published = [ordered]@{
            'SAMEDOC.md'   = "# Policy`n- rule with non-ASCII: caf$([char]0xE9) $([char]0x2014) done`n"
            'CHANGED.md'   = "alpha`n"
            'LINKED.md'    = "source text`n"
            'ONLYREPO.md'  = "no local copy`n"
        }
        foreach ($name in $published.Keys) {
            $dir = New-Item -ItemType Directory -Force -Path (Join-Path $script:repo 'docs/reference')
            Write-Utf8 (Join-Path $dir.FullName $name) $published[$name]
            $null = Invoke-FixtureGit @('-C', $script:repo, 'add', '--', "docs/reference/$name")
        }
        $tree = (Invoke-FixtureGit @('-C', $script:repo, 'write-tree')) | Select-Object -First 1
        $env:GIT_AUTHOR_NAME = $env:GIT_COMMITTER_NAME = 'fixture'
        $env:GIT_AUTHOR_EMAIL = $env:GIT_COMMITTER_EMAIL = 'fixture@example.invalid'
        $commit = (Invoke-FixtureGit @('-C', $script:repo, 'commit-tree', $tree, '-m', 'published docs')) | Select-Object -First 1
        $null = Invoke-FixtureGit @('-C', $script:repo, 'update-ref', 'refs/heads/main', $commit)
        $null = Invoke-FixtureGit @('-C', $script:repo, 'update-ref', 'refs/remotes/origin/main', $commit)

        # The copies under test: identical (CRLF), edited, local only, and a link whose target differs.
        $script:agents = (New-Item -ItemType Directory -Path (Join-Path $TestDrive 'agents')).FullName
        Write-Utf8 (Join-Path $script:agents 'SAMEDOC.md') ($published['SAMEDOC.md'] -replace "`n", "`r`n")
        Write-Utf8 (Join-Path $script:agents 'CHANGED.md') "alpha edited`n"
        Write-Utf8 (Join-Path $script:agents 'LOCALONLY.md') "never published`n"
        $script:linkMade = $false
        try {
            $target = Join-Path $TestDrive 'elsewhere.md'
            Write-Utf8 $target "different from the source`n"
            $null = New-Item -ItemType SymbolicLink -Path (Join-Path $script:agents 'LINKED.md') -Target $target -ErrorAction Stop
            $script:linkMade = $true
        } catch { Write-Verbose "symbolic links unavailable: $($_.Exception.GetType().Name)" }
        $script:agentsBefore = Get-AgentsHashes $script:agents
    }
    AfterAll {
        $env:GIT_CONFIG_GLOBAL = $script:savedGit.G
        $env:GIT_CONFIG_NOSYSTEM = $script:savedGit.S
        $env:GIT_AUTHOR_NAME = $env:GIT_COMMITTER_NAME = $env:GIT_AUTHOR_EMAIL = $env:GIT_COMMITTER_EMAIL = $null
    }

    # Protects: drift between ~/.agents copies and the published docs is visible per file.
    # Detects: a CRLF-only difference reported as drift, a changed copy reported as SAME, a non-ASCII
    #          document corrupted by text decoding before hashing, and files compared that have no
    #          published counterpart. Needs: a temp repository with a real origin/main ref.
    # Breadcrumb: Get-PcaiAgentsDocDrift.
    It 'reports SAME for an identical copy (CRLF and non-ASCII) and DIFF for an edited one' {
        $r = Get-PcaiAgentsDocDrift -AgentsDir $script:agents -RepoPath $script:repo
        $r.Checked | Should -BeTrue
        ($r.Files | Where-Object Name -eq 'SAMEDOC.md').State | Should -Be 'SAME'
        ($r.Files | Where-Object Name -eq 'CHANGED.md').State | Should -Be 'DIFF'
        $r.DiffCount | Should -Be 1
    }
    It 'compares only documents that have a published counterpart' {
        $names = @((Get-PcaiAgentsDocDrift -AgentsDir $script:agents -RepoPath $script:repo).Files.Name)
        $names | Should -Not -Contain 'LOCALONLY.md'
        $names | Should -Not -Contain 'ONLYREPO.md'
    }
    It 'skips a symbolic link even when its target differs from the published copy' {
        if (-not $script:linkMade) { Set-ItResult -Skipped -Because 'this account cannot create symbolic links'; return }
        @((Get-PcaiAgentsDocDrift -AgentsDir $script:agents -RepoPath $script:repo).Files.Name) | Should -Not -Contain 'LINKED.md'
    }
    It 'skips with a reason, and does not fail, when the checkout, the ref or the directory is missing' {
        $none = Get-PcaiAgentsDocDrift -AgentsDir $script:agents -RepoPath $null
        $none.Checked | Should -BeFalse
        $none.Reason | Should -Be 'skipped: dtm-claude checkout not found'
        $none.DiffCount | Should -Be 0
        (Get-PcaiAgentsDocDrift -AgentsDir $script:agents -RepoPath $script:repo -Ref 'refs/remotes/origin/nonesuch').Reason | Should -Match '^skipped: .* not found'
        (Get-PcaiAgentsDocDrift -AgentsDir (Join-Path $TestDrive 'no-agents') -RepoPath $script:repo).Reason | Should -Be 'skipped: agents directory not found'
    }
    It 'does not change a single byte of the local copies' {
        $null = Get-PcaiAgentsDocDrift -AgentsDir $script:agents -RepoPath $script:repo
        $script:agentsBefore.Count | Should -BeGreaterThan 2
        Get-AgentsHashes $script:agents | Should -Be $script:agentsBefore
    }

    Context 'through the full report' {
        BeforeEach {
            Mock Find-PcaiToolingRepo { , @([pscustomobject]@{ Path = $script:repo; Slug = 'David-Martel/dtm-claude'; Name = 'dtm-claude' }) }
            Mock Invoke-PcaiParallel { , @() }
            Mock Get-PcaiProfileChain { , @() }
            Mock Measure-PcaiProfileLoad { [pscustomobject]@{ Seconds = 0.5; ExitCode = 0; TimedOut = $false; FirstError = $null } }
            Mock Test-PcaiToolShim { , @([pscustomobject]@{ Name = 'git'; Path = 'git'; Length = 1; Ok = $true; Help = 'usage'; Shadowed = @() }) }
            Mock Get-PcaiOpenPullRequest { , @() }
            # Unit tests never read this host's PATH: the machine PATH audit is stubbed as clean, and launching the real
            # audit (the only caller that passes -NoHash) fails the test.
            Mock Get-PcaiMachinePathAudit { [pscustomobject]@{ Checked = $true; Reason = $null; ExitCode = 0; Error = 0; Warn = 0; Errors = @() } }
            Mock Invoke-PcaiToolingCommand { throw 'a unit test launched the live machine PATH audit' } -ParameterFilter { $ArgumentList -contains '-NoHash' }
            $script:cleanHome = (New-Item -ItemType Directory -Force -Path (Join-Path $TestDrive 'clean-home')).FullName
            $script:root = (New-Item -ItemType Directory -Force -Path (Join-Path $TestDrive "root-$([guid]::NewGuid().ToString('N'))")).FullName
            @{ homeRoot = $script:cleanHome; agentsDocsDir = $script:agents; busEnabled = $false } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $script:root 'config.json')
        }
        # Protects: a drifted document raises severity to warn and is named; a repaired one does not.
        # Detects: DIFF that leaves severity ok, SAME that raises it. Needs: the fixture above.
        # Breadcrumb: Invoke-PcaiToolingHealth.
        It 'raises severity to warn and names the drifted document, then returns to ok once it matches' {
            $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root $script:root -SkipBus) | Where-Object { $_ -isnot [string] }
            $status.agentsDocs.DiffCount | Should -Be 1
            $status.severity | Should -Be 'warn'
            $status.summary | Should -Match '\.agents doc drift \[CHANGED\.md\]'
            Should -Invoke Get-PcaiMachinePathAudit -Times 1 -Exactly
            Should -Invoke Invoke-PcaiToolingCommand -Times 0 -Exactly -ParameterFilter { $ArgumentList -contains '-NoHash' }

            $fixed = Join-Path $script:agents 'CHANGED.md'
            $edited = [IO.File]::ReadAllBytes($fixed)
            try {
                Write-Utf8 $fixed "alpha`n"
                $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root $script:root -SkipBus -IsQuick) | Where-Object { $_ -isnot [string] }
                $status.agentsDocs.DiffCount | Should -Be 0
                $status.severity | Should -Be 'ok'
                $status.summary | Should -Not -Match 'doc drift'
            } finally { [IO.File]::WriteAllBytes($fixed, $edited) }
        }
        It 'reports skipped and stays ok when no dtm-claude checkout is found' {
            Mock Find-PcaiToolingRepo { , @() }
            $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root $script:root -SkipBus -IsDryRun) | Where-Object { $_ -isnot [string] }
            $status.agentsDocs.Reason | Should -Be 'skipped: dtm-claude checkout not found'
            $status.severity | Should -Be 'ok'
        }
    }
}

Describe 'The machine PATH audit is repeated by the scheduled run and only reports' -Tag 'Unit', 'Portable' {
    # Why: installers and Windows updates can put back a machine PATH entry that expands shorter than its text, which
    # makes Win32-OpenSSH 10.4p1 drop the whole user PATH from ssh sessions (PATH-SHRINK, docs/MACHINE_PATH_POLICY.md).
    # Before this check nothing re-ran the audit on any host, so a regression would only show up as missing tools.
    BeforeAll {
        # The real function, captured before any Mock replaces it, so a full-run test can call it with the Windows gate
        # open and still reach its catch on every OS.
        $script:realAudit = (Get-Command Get-PcaiMachinePathAudit -CommandType Function).ScriptBlock
        $script:fakeScript = Join-Path $TestDrive 'bin/Test-MachinePath.ps1'
        $null = New-Item -ItemType File -Force -Path $script:fakeScript
        function New-AuditJson {
            param([int]$Errors = 0, [int]$Warnings = 0)
            $findings = @(@(1..$Errors | Where-Object { $Errors }) | ForEach-Object { [pscustomobject]@{ Severity = 'Error'; Code = 'PATH-SHRINK'; Scope = 'Machine'; Subject = ''; Message = 'm' } }) +
                @(@(1..$Warnings | Where-Object { $Warnings }) | ForEach-Object { [pscustomobject]@{ Severity = 'Warn'; Code = 'PATH-LEN'; Scope = 'User'; Subject = ''; Message = 'm' } })
            [pscustomobject]@{ Counts = [pscustomobject]@{ Error = $Errors; Warn = $Warnings; Info = 0 }; Findings = $findings } | ConvertTo-Json -Depth 4
        }
        function New-Audit {
            param([int]$Errors = 0, [int]$Warn = 0, [bool]$Checked = $true, [string]$Reason = $null)
            [pscustomobject]@{
                Checked = $Checked; Reason = $Reason; ExitCode = 0; Error = $Errors; Warn = $Warn
                Errors = @(@(1..$Errors | Where-Object { $Errors }) | ForEach-Object { [pscustomobject]@{ Code = 'PATH-SHRINK'; Scope = 'Machine'; Subject = '' } })
            }
        }
    }

    Context 'Get-PcaiMachinePathAudit' {
        It 'runs the given audit script and returns the error codes from its JSON' {
            Mock Invoke-PcaiToolingCommand { [pscustomobject]@{ ExitCode = 2; Stdout = (New-AuditJson -Errors 1 -Warnings 3); Stderr = ''; TimedOut = $false; Seconds = 3 } }
            $a = Get-PcaiMachinePathAudit -AuditScript $script:fakeScript -OnWindows $true
            $a.Checked | Should -BeTrue
            $a.Error | Should -Be 1
            $a.Warn | Should -Be 3
            @($a.Errors).Code | Should -Be @('PATH-SHRINK')
            Should -Invoke Invoke-PcaiToolingCommand -Times 1 -Exactly -ParameterFilter {
                $ArgumentList -contains $script:fakeScript -and $ArgumentList -contains 'Json' -and $ArgumentList -contains '-NoHash'
            }
        }
        It 'defaults to the Test-MachinePath.ps1 beside this script, never a discovered repository' {
            # In health-bin the installer puts the audit beside Invoke-PcaiToolingHealth.ps1; in the repository it is
            # the sibling in Tools/SystemScripts/Machine. Either way it is the directory of the running script.
            Mock Invoke-PcaiToolingCommand { [pscustomobject]@{ ExitCode = 0; Stdout = (New-AuditJson); Stderr = ''; TimedOut = $false; Seconds = 1 } }
            Mock Find-PcaiToolingRepo { throw 'the audit must not discover repositories' }
            $expected = Join-Path $repoRoot 'Tools/SystemScripts/Machine/Test-MachinePath.ps1'
            (Get-PcaiMachinePathAudit -OnWindows $true).Checked | Should -BeTrue
            Should -Invoke Invoke-PcaiToolingCommand -Times 1 -Exactly -ParameterFilter { $ArgumentList -contains $expected }
            Should -Invoke Invoke-PcaiToolingCommand -Times 0 -Exactly -ParameterFilter { $FilePath -eq 'git' }
        }
        It 'counts warnings without listing them as errors' {
            Mock Invoke-PcaiToolingCommand { [pscustomobject]@{ ExitCode = 1; Stdout = (New-AuditJson -Warnings 9); Stderr = ''; TimedOut = $false; Seconds = 3 } }
            $a = Get-PcaiMachinePathAudit -AuditScript $script:fakeScript -OnWindows $true
            $a.Checked | Should -BeTrue
            $a.Error | Should -Be 0
            @($a.Errors) | Should -BeNullOrEmpty
        }
        It 'skips with a reason, without running anything, off Windows or when the audit is not installed' {
            Mock Invoke-PcaiToolingCommand { throw 'the audit must not run' }
            (Get-PcaiMachinePathAudit -AuditScript $script:fakeScript -OnWindows $false).Reason | Should -Match 'Windows only'
            (Get-PcaiMachinePathAudit -AuditScript (Join-Path $TestDrive 'none/Test-MachinePath.ps1') -OnWindows $true).Reason |
                Should -Match 'not installed beside this script; re-run Install-PcaiLinkHealthTrigger.ps1'
        }
        It 'skips unreadable output and a timeout instead of failing the run' {
            Mock Invoke-PcaiToolingCommand { [pscustomobject]@{ ExitCode = 1; Stdout = 'not json'; Stderr = 'boom'; TimedOut = $false; Seconds = 1 } }
            $a = Get-PcaiMachinePathAudit -AuditScript $script:fakeScript -OnWindows $true
            $a.Checked | Should -BeFalse
            $a.Reason | Should -Match 'unreadable'
            Mock Invoke-PcaiToolingCommand { [pscustomobject]@{ ExitCode = $null; Stdout = ''; Stderr = ''; TimedOut = $true; Seconds = 60 } }
            (Get-PcaiMachinePathAudit -AuditScript $script:fakeScript -OnWindows $true).Reason | Should -Match 'timed out'
        }
        It 'returns a skip instead of throwing when running the audit fails under ErrorActionPreference Stop' {
            # Why: the script runs with ErrorActionPreference = 'Stop'; an uncaught failure here ended the whole run.
            Mock Invoke-PcaiToolingCommand { throw 'process start failed' }
            $ErrorActionPreference = 'Stop'
            $a = Get-PcaiMachinePathAudit -AuditScript $script:fakeScript -OnWindows $true
            $a.Checked | Should -BeFalse
            $a.Reason | Should -Be 'skipped: audit failed: process start failed'
        }
    }

    Context 'Invoke-PcaiToolingHealth' {
        BeforeEach {
            Mock Find-PcaiToolingRepo { , @([pscustomobject]@{ Path = (Join-Path $TestDrive 'PC-AI'); Slug = 'David-Martel/PC-AI'; Name = 'PC-AI' }) }
            Mock Invoke-PcaiParallel { , @() }
            Mock Get-PcaiProfileChain { , @() }
            Mock Measure-PcaiProfileLoad { [pscustomobject]@{ Seconds = 0.5; ExitCode = 0; TimedOut = $false; FirstError = $null } }
            Mock Test-PcaiToolShim { , @([pscustomobject]@{ Name = 'git'; Path = 'git'; Length = 1; Ok = $true; Help = 'usage'; Shadowed = @() }) }
            Mock Get-PcaiOpenPullRequest { , @() }
            Mock Get-PcaiAgentsDocDrift { [pscustomobject]@{ Checked = $false; Reason = 'skipped: test'; Files = @(); DiffCount = 0 } }
            Mock Get-PcaiHomeLooseFile { [pscustomobject]@{ Count = 0; Threshold = 5; Files = @() } }
            Mock Invoke-PcaiToolingCommand { [pscustomobject]@{ ExitCode = 0; Stdout = ''; Stderr = ''; TimedOut = $false; Seconds = 0 } }
        }
        It 'raises severity to warn and names the code when the audit reports an error' {
            Mock Get-PcaiMachinePathAudit { New-Audit -Errors 1 -Warn 4 }
            $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root (Join-Path $TestDrive 'mp-error') -SkipBus) | Where-Object { $_ -isnot [string] }
            $status.severity | Should -Be 'warn'
            $status.machinePath.Error | Should -Be 1
            $status.summary | Should -Match 'machine PATH audit errors \[PATH-SHRINK\]'
            Should -Invoke Get-PcaiMachinePathAudit -Times 1 -Exactly
        }
        It 'stays ok on audit warnings alone (positive control for the error case)' {
            Mock Get-PcaiMachinePathAudit { New-Audit -Warn 9 }
            $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root (Join-Path $TestDrive 'mp-warn') -SkipBus) | Where-Object { $_ -isnot [string] }
            $status.severity | Should -Be 'ok'
            $status.summary | Should -Not -Match 'machine PATH'
        }
        It 'keeps the fingerprint when only the warning count changes, and changes it when an error appears' {
            Mock Get-PcaiMachinePathAudit { New-Audit -Warn 3 }
            $a = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root (Join-Path $TestDrive 'fp-a') -SkipBus) | Where-Object { $_ -isnot [string] }
            Mock Get-PcaiMachinePathAudit { New-Audit -Warn 11 }
            $b = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root (Join-Path $TestDrive 'fp-b') -SkipBus) | Where-Object { $_ -isnot [string] }
            Mock Get-PcaiMachinePathAudit { New-Audit -Errors 1 -Warn 11 }
            $c = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root (Join-Path $TestDrive 'fp-c') -SkipBus) | Where-Object { $_ -isnot [string] }
            $b.fingerprint | Should -Be $a.fingerprint
            $c.fingerprint | Should -Not -Be $b.fingerprint
        }
        It 'names a skipped audit in the summary on a full pass without raising severity' {
            Mock Get-PcaiMachinePathAudit { New-Audit -Checked $false -Reason 'skipped: Test-MachinePath.ps1 is not installed beside this script; re-run Install-PcaiLinkHealthTrigger.ps1' }
            $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root (Join-Path $TestDrive 'mp-skip') -SkipBus) | Where-Object { $_ -isnot [string] }
            $status.severity | Should -Be 'ok'
            $status.summary | Should -Match 'machine PATH audit skipped: Test-MachinePath.ps1 is not installed'
        }
        It 'finishes the run when the audit fails, with ErrorActionPreference Stop' {
            # The real Get-PcaiMachinePathAudit, with the Windows gate open so this runs on Linux too, and a failing
            # process boundary for the audit call only. Without the catch the run would end here.
            Mock Get-PcaiMachinePathAudit { & $script:realAudit -AuditScript $script:fakeScript -OnWindows $true }
            Mock Invoke-PcaiToolingCommand { throw 'process start failed' } -ParameterFilter { $ArgumentList -contains '-NoHash' }
            $ErrorActionPreference = 'Stop'
            $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root (Join-Path $TestDrive 'mp-throw') -SkipBus) | Where-Object { $_ -isnot [string] }
            $status.machinePath.Checked | Should -BeFalse
            $status.machinePath.Reason | Should -Match 'audit failed: process start failed'
            $status.severity | Should -Be 'ok'
            Should -Invoke Invoke-PcaiToolingCommand -Times 1 -Exactly -ParameterFilter { $ArgumentList -contains '-NoHash' }
        }
        It 'neither runs nor writes anything for the audit under -DryRun' {
            # Why: a dry run executes and writes nothing (the side-effects test above); the audit runs a child script.
            Mock Get-PcaiMachinePathAudit { throw 'dry run must not run the audit' }
            $root = Join-Path $TestDrive 'mp-dry'
            $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root $root -IsDryRun) | Where-Object { $_ -isnot [string] }
            $status.machinePath.Reason | Should -Be 'skipped: dry run'
            $status.summary | Should -Not -Match 'machine PATH'
            Should -Invoke Get-PcaiMachinePathAudit -Times 0 -Exactly
            Test-Path -LiteralPath $root | Should -BeFalse
        }
        It 'does not run the audit under -Quick' {
            Mock Get-PcaiMachinePathAudit { throw 'quick must not run the audit' }
            $status = @(Invoke-PcaiToolingHealth -RunTrigger Manual -Root (Join-Path $TestDrive 'mp-quick') -IsQuick -SkipBus) | Where-Object { $_ -isnot [string] }
            $status.machinePath.Reason | Should -Be 'skipped: quick'
            $status.summary | Should -Not -Match 'machine PATH'
            Should -Invoke Get-PcaiMachinePathAudit -Times 0 -Exactly
        }
    }
}
