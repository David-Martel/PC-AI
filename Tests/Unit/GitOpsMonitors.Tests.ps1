BeforeAll {
    $script:source = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
    $script:base = Join-Path $TestDrive 'GitOpsFixtures'
    $null = New-Item -ItemType Directory -Path $script:base -Force
    $script:child = Join-Path $script:base 'fixture-child.ps1'
    $childScript = @'
[CmdletBinding()]
param([string]$SourceRoot, [string]$RepoRoot, [string]$OutputDirectory, [string]$ScenarioPath,
    [string]$CallsPath, [string]$Script = 'Invoke-GitOpsMonitors.ps1', [string]$BusUrl, [switch]$DiscoverRepository)
$ErrorActionPreference = 'Stop'
$global:fixtureScenario = Get-Content -LiteralPath $ScenarioPath -Raw | ConvertFrom-Json -AsHashtable
$global:fixtureCalls = $CallsPath
$global:fixtureRoot = $RepoRoot
$env:AGENT_BUS_SERVER_CANDIDATES = '[{"url":"https://fixture.example","role":"cloud","token_env":"FIXTURE_SECRET"}]'
$env:FIXTURE_SECRET = 'fixture-secret-DO-NOT-LOG'
function global:Invoke-VigilBoundedProcess {
    param([string]$FilePath, [string[]]$Arguments, [string]$WorkingDirectory, [int]$TimeoutSeconds)
    $operation = if ($FilePath -eq 'gh') {
        if ($Arguments[0] -eq 'repo') { 'repository' }
        elseif ($Arguments[0] -eq 'run') { 'runs' }
        elseif ($Arguments[1] -match 'actions/workflows') { 'workflows' }
        elseif ($Arguments[1] -match 'billing') { 'billing' }
        elseif ($Arguments[1] -match 'dependabot') { 'dependabot' }
        elseif ($Arguments[1] -match 'code-scanning') { 'code-scanning' }
        elseif ($Arguments[1] -match '/reviews') { 'reviews' }
        else { 'pulls' }
    } else { 'send' }
    if ($WorkingDirectory -ne $global:fixtureRoot -or $TimeoutSeconds -ne 2) { throw 'Unexpected request directory or timeout.' }
    [IO.File]::AppendAllText($global:fixtureCalls, (([pscustomobject]@{
        pid = $PID; operation = $operation; file = $FilePath; arguments = $Arguments
        candidate_config_preserved = ($env:AGENT_BUS_SERVER_CANDIDATES -match 'fixture.example')
    } | ConvertTo-Json -Depth 5 -Compress) + [Environment]::NewLine))
    if ($operation -eq 'runs' -and $global:fixtureScenario.hold_owner) {
        $null = New-Item -ItemType File -Path (Join-Path $OutputDirectory 'owner.ready')
        $release = Join-Path $OutputDirectory 'owner.release'
        $watch = [Diagnostics.Stopwatch]::StartNew()
        while (-not (Test-Path -LiteralPath $release)) {
            if ($watch.Elapsed.TotalSeconds -ge 30) { throw 'Fixture owner was not released.' }
            Start-Sleep -Milliseconds 50
        }
    }
    $defaults = @{ repository = '{"nameWithOwner":"fixture/repo"}'; runs = '[]'; workflows = '{"workflows":[]}'; billing = '{"total_minutes_used":0,"included_minutes":100}'; dependabot = '[[]]'; 'code-scanning' = '[]'; pulls = '[]'; reviews = '[]'; send = '{"ok":true}' }
    $selected = if ($global:fixtureScenario.ContainsKey($operation)) { $global:fixtureScenario[$operation] } elseif ($operation -ne 'send' -and $global:fixtureScenario.ContainsKey('all_gh')) { $global:fixtureScenario.all_gh } else { @{ ExitCode = 0; Stdout = $defaults[$operation]; Stderr = '' } }
    if ($selected.Throw) { throw 'fixture-secret-DO-NOT-LOG C:/private/credential-file' }
    if ($selected.ThrowKind -eq 'Deadline') { throw [TimeoutException]::new('fixture-secret-DO-NOT-LOG C:/private/credential-file') }
    [pscustomobject]@{ ExitCode = $selected.ExitCode; Stdout = $selected.Stdout; Stderr = $selected.Stderr }
}
function global:Invoke-CimMethod {
    param([string]$ClassName, [string]$MethodName, [hashtable]$Arguments, [string]$ErrorAction)
    if ($ClassName -ne 'Win32_Process' -or $MethodName -ne 'Create') { throw 'Unexpected native launch method.' }
    # Project only known fixture presence/flags; never serialize the environment block.
    $startup = $Arguments.ProcessStartupInformation
    $variables = @($startup.EnvironmentVariables)
    [IO.File]::AppendAllText($global:fixtureCalls, (([pscustomobject]@{
        operation = 'launch'; arguments = @{ CurrentDirectory = $Arguments.CurrentDirectory; CommandLine = $Arguments.CommandLine }
        create_flags = $startup.CreateFlags; show_window = $startup.ShowWindow
        fixture_secret_preserved = ($variables -contains 'FIXTURE_SECRET=fixture-secret-DO-NOT-LOG')
        candidate_config_preserved = (@($variables | Where-Object { $_ -like 'AGENT_BUS_SERVER_CANDIDATES=*fixture.example*' }).Count -eq 1)
    } | ConvertTo-Json -Compress) + [Environment]::NewLine))
    if ($global:fixtureScenario.launch_null) { return $null }
    if ($global:fixtureScenario.launch_throw) { throw 'fixture-secret-DO-NOT-LOG C:/private/credential-file' }
    [pscustomobject]@{ ReturnValue = if ($global:fixtureScenario.ContainsKey('launch_code')) { $global:fixtureScenario.launch_code } else { 0 }; ProcessId = 12345 }
}
$parameters = @{ Repo = 'fixture/repo'; RepoRoot = $RepoRoot; OutputDirectory = $OutputDirectory; RequestTimeoutSeconds = 2; Quiet = $true }
if ($DiscoverRepository) { $parameters.Remove('Repo') }
if ($Script -eq 'Invoke-GitOpsMonitors.ps1') { $parameters.Remove('Quiet'); $parameters.NoDelay = $true }
if ($BusUrl) { $parameters.BusUrl = $BusUrl }
if ($Script -eq 'Start-GitOpsMonitors.ps1') { $parameters = @{} }
& (Join-Path $SourceRoot "Tools/GitOps/$Script") @parameters
exit $LASTEXITCODE
'@
    [IO.File]::WriteAllText($script:child, $childScript, [Text.UTF8Encoding]::new($false))
    function Start-Fixture {
        param([hashtable]$Scenario = @{}, [string]$Script = 'Invoke-GitOpsMonitors.ps1', [string]$Root, [string]$Calls, [string]$BusUrl, [string]$SourceRoot = $script:source, [switch]$DiscoverRepository)
        $case = Join-Path $script:base ('case-' + [guid]::NewGuid().ToString('N'))
        $null = New-Item -ItemType Directory -Path $case -Force
        if (-not $Root) { $Root = $case }
        if (-not $Calls) { $Calls = Join-Path $case 'calls.jsonl' }
        $scenarioPath = Join-Path $case 'scenario.json'
        $Scenario | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $scenarioPath
        $info = [Diagnostics.ProcessStartInfo]::new((Join-Path $PSHOME $(if ($IsWindows) { 'pwsh.exe' } else { 'pwsh' })))
        $info.UseShellExecute = $false
        $info.CreateNoWindow = $true
        $info.RedirectStandardOutput = $true
        $info.RedirectStandardError = $true
        $info.WorkingDirectory = $script:base
        foreach ($argument in @('-NoLogo', '-NoProfile', '-File', $script:child, '-SourceRoot', $SourceRoot, '-RepoRoot', $Root, '-OutputDirectory', $case, '-ScenarioPath', $scenarioPath, '-CallsPath', $Calls, '-Script', $Script)) { $info.ArgumentList.Add($argument) }
        if ($BusUrl) { $info.ArgumentList.Add('-BusUrl'); $info.ArgumentList.Add($BusUrl) }
        if ($DiscoverRepository) { $info.ArgumentList.Add('-DiscoverRepository') }
        $process = [Diagnostics.Process]::new()
        $process.StartInfo = $info
        $null = $process.Start()
        [pscustomobject]@{ Process = $process; Stdout = $process.StandardOutput.ReadToEndAsync(); Stderr = $process.StandardError.ReadToEndAsync(); Directory = $case; Root = $Root; CallsPath = $Calls }
    }
    function Complete-Fixture {
        param($Fixture)
        try {
            $timeoutMs = 60000
            if ($env:PCAI_TEST_CHILD_TIMEOUT_MS) {
                $parsedTimeout = 0
                if (-not [int]::TryParse($env:PCAI_TEST_CHILD_TIMEOUT_MS, [ref]$parsedTimeout) -or $parsedTimeout -lt 1) {
                    throw "PCAI_TEST_CHILD_TIMEOUT_MS must be a positive integer, got '$($env:PCAI_TEST_CHILD_TIMEOUT_MS)'."
                }
                $timeoutMs = $parsedTimeout
            }
            if (-not $Fixture.Process.WaitForExit($timeoutMs)) { $Fixture.Process.Kill($true); throw "Fixture exceeded ${timeoutMs}ms." }
            $calls = if (Test-Path $Fixture.CallsPath) { @(Get-Content $Fixture.CallsPath | ForEach-Object { $_ | ConvertFrom-Json }) } else { @() }
            $report = Get-ChildItem $Fixture.Directory -Filter '*.json' | Where-Object Name -NE 'scenario.json' | Sort-Object Name | ForEach-Object { [pscustomobject]@{ Name = $_.Name; Value = Get-Content $_.FullName -Raw | ConvertFrom-Json } }
            [pscustomobject]@{ ExitCode = $Fixture.Process.ExitCode; Stdout = $Fixture.Stdout.GetAwaiter().GetResult(); Stderr = $Fixture.Stderr.GetAwaiter().GetResult(); Calls = $calls; Reports = @($report); Directory = $Fixture.Directory }
        }
        finally { $Fixture.Process.Dispose() }
    }
    function Get-Combined($Result) { ($Result.Reports | Where-Object Name -Like 'monitors-latest-*').Value }
    function Wait-Owner($Fixture) {
        $watch = [Diagnostics.Stopwatch]::StartNew()
        $ready = Join-Path $Fixture.Directory 'owner.ready'
        while (-not (Test-Path -LiteralPath $ready)) {
            if ($Fixture.Process.HasExited -or $watch.Elapsed.TotalSeconds -ge 8) {
                throw 'Owner did not reach the request while holding the worker lease.'
            }
            Start-Sleep -Milliseconds 50
        }
    }
    $script:findings = @{ runs = @{ ExitCode = 0; Stdout = '[{"databaseId":42,"status":"completed","conclusion":"failure","workflowName":"fixture-ci"}]'; Stderr = '' }; dependabot = @{ ExitCode = 0; Stdout = '[[{"security_advisory":{"severity":"high","summary":"fixture advisory"},"html_url":"https://fixture.example/advisory"}]]'; Stderr = '' } }
}
Describe 'Actual GitOps scripts with external requests stubbed' {
    It 'accepts inspected empty arrays without phantom Dependabot findings' {
        $r = Complete-Fixture (Start-Fixture); $c = Get-Combined $r
        $r.ExitCode | Should -Be 0; $c.inspection_status | Should -Be Available; $c.upstream_items | Should -Be 0; $c.workflow_problems | Should -Be 0
        $c.publication.status | Should -Be NotAttempted; $r.Calls.Count | Should -Be 6
    }

    # Protects: upstream review reports keep supported reviewers and generic GitHub bots.
    # Detects: an explicitly retired reviewer alias still admitted by name.
    # Needs: the child fixture with synthetic GitHub pull request and review replies.
    # Breadcrumb: Tools/GitOps/Get-UpstreamReviews.ps1.
    It 'collects supported upstream reviews without a retired reviewer alias' {
        $reviews = foreach ($login in @('copilot-reviewer', 'gemini-code-assist', 'fixture-bot', 'jules-reviewer', 'human-reviewer')) {
            @{ user = @{ login = $login }; state = 'APPROVED'; html_url = "https://fixture.example/review/$login" }
        }
        $scenario = @{
            pulls = @{ ExitCode = 0; Stdout = '[{"number":42}]'; Stderr = '' }
            reviews = @{ ExitCode = 0; Stdout = ($reviews | ConvertTo-Json -Depth 4 -Compress); Stderr = '' }
        }
        $result = Complete-Fixture (Start-Fixture -Script 'Get-UpstreamReviews.ps1' -Scenario $scenario)
        $report = ($result.Reports | Where-Object Name -Like 'upstream-reviews-*').Value

        $result.ExitCode | Should -Be 1
        $report.inspection_status | Should -BeExactly 'Available'
        ($report.items.source | Sort-Object) -join '|' | Should -BeExactly 'pr-review:copilot-reviewer|pr-review:fixture-bot|pr-review:gemini-code-assist'
    }

    It 'does not classify missing authentication with empty stdout as healthy' {
        $r = Complete-Fixture (Start-Fixture -Scenario @{ all_gh = @{ ExitCode = 4; Stdout = ''; Stderr = 'fixture-secret-DO-NOT-LOG C:/private/credential-file' } }); $c = Get-Combined $r
        $r.ExitCode | Should -Be 2; $c.inspection_status | Should -Be Unavailable; $c.upstream_items | Should -Be 0
        ($c | ConvertTo-Json -Depth 12) | Should -Not -Match 'fixture-secret|C:/private'; $r.Calls.Count | Should -Be 7
    }
    It 'rejects valid-looking error JSON from nonzero gh exit' {
        $r = Complete-Fixture (Start-Fixture -Scenario @{ all_gh = @{ ExitCode = 1; Stdout = '{"message":"Bad credentials"}'; Stderr = '' } })
        $r.ExitCode | Should -Be 2; (Get-Combined $r).inspection_status | Should -Be Unavailable
    }
    It 'rejects malformed JSON from a successful request' {
        $r = Complete-Fixture (Start-Fixture -Scenario @{ runs = @{ ExitCode = 0; Stdout = '{malformed'; Stderr = '' } }); $c = Get-Combined $r
        $r.ExitCode | Should -Be 2; $c.detail.workflow.inspections[0].reason | Should -Be 'GitHub inspection returned missing or invalid JSON.'
    }
    It 'recognizes only explicit disabled code scanning and preserves its unsupported status' {
        $r = Complete-Fixture (Start-Fixture -Scenario @{ 'code-scanning' = @{ ExitCode = 1; Stdout = ''; Stderr = 'HTTP 404: Code scanning is not enabled' } }); $c = Get-Combined $r
        $r.ExitCode | Should -Be 0; ($c.detail.upstream.inspections | Where-Object operation -EQ code-scanning).status | Should -Be Unsupported
        $r2 = Complete-Fixture (Start-Fixture -Scenario @{ 'code-scanning' = @{ ExitCode = 1; Stdout = ''; Stderr = 'HTTP 404: Not Found' } })
        $r2.ExitCode | Should -Be 2
    }
    It 'preserves actual child exit1 findings and publishes them' {
        $r = Complete-Fixture (Start-Fixture -Scenario $script:findings); $c = Get-Combined $r
        $r.ExitCode | Should -Be 1; $c.workflow_problems | Should -Be 1; $c.upstream_items | Should -Be 1; $c.publication.status | Should -Be Published
    }
    It 'marks incomplete run schema unavailable rather than aggregating zero healthy' {
        foreach ($response in @('[{}]', '[{"status":"completed","workflowName":"ci"}]', '[{"status":"completed","workflowName":"ci","conclusion":null}]', '[{"status":"completed","workflowName":"ci","conclusion":""}]', '[{"status":"completed","workflowName":"ci","conclusion":" "}]')) {
            $r = Complete-Fixture (Start-Fixture -Scenario @{ runs = @{ ExitCode = 0; Stdout = $response; Stderr = '' } }); $c = Get-Combined $r
            $r.ExitCode | Should -Be 2; $c.detail.workflow.inspections[0].reason | Should -Be 'Run metadata is incomplete.'
        }
        foreach ($status in @('queued', 'in_progress')) {
            $response = '[{"status":"' + $status + '","workflowName":"ci","conclusion":null}]'
            $r = Complete-Fixture (Start-Fixture -Scenario @{ runs = @{ ExitCode = 0; Stdout = $response; Stderr = '' } })
            $r.ExitCode | Should -Be 0; (Get-Combined $r).inspection_status | Should -Be Available
        }
    }
    It 'uses canonical client send with all and preserves candidate configuration' {
        $r = Complete-Fixture (Start-Fixture -Scenario $script:findings); $send = $r.Calls | Where-Object operation -EQ send
        $expectedClient = if ($IsWindows) { Join-Path $HOME 'bin/agent-bus.exe' } else { Join-Path $HOME '.local/bin/agent-bus' }
        if (-not (Test-Path -LiteralPath $expectedClient)) { $application = Get-Command agent-bus -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1; if ($application) { $expectedClient = $application.Source } }
        $send.file | Should -Be $expectedClient
        $hasher = [Security.Cryptography.SHA256]::Create()
        $keyPath = if ($IsWindows) { $r.Directory.ToLowerInvariant() } else { $r.Directory }
        try { $key = [BitConverter]::ToString($hasher.ComputeHash([Text.Encoding]::UTF8.GetBytes($keyPath))).Replace('-', '') } finally { $hasher.Dispose() }
        $sender = 'gitops-monitor-{0}-{1}' -f [Environment]::MachineName.ToLowerInvariant(), $key.Substring(0, 12)
        ($send.arguments -join '|') | Should -Be ('send|--from-agent|' + $sender + '|--to-agent|all|--topic|status|--body|GitOps monitor [fixture/repo]: inspection=Available, workflow_metadata=Available, workflow_problems=1, billing=Available, upstream_metadata=Available, upstream_items=1. See the checkout GitOps report.|--tag|repo:repo|--encoding|compact')
        $send.candidate_config_preserved | Should -BeTrue
    }
    It 'publishes available workflow findings when billing inspection fails' {
        $scenario = $script:findings.Clone()
        $scenario.billing = @{ ExitCode = 1; Stdout = ''; Stderr = 'HTTP 403 fixture-secret-DO-NOT-LOG C:/private/credential-file' }
        $r = Complete-Fixture (Start-Fixture -Scenario $scenario); $c = Get-Combined $r
        $r.ExitCode | Should -Be 2
        $c.inspection_status | Should -Be Unavailable
        $c.detail.workflow.problems[0] | Should -Be 'failure: fixture-ci (run 42)'
        $c.detail.workflow.billing.quota_status | Should -Be Unknown
        $c.publication.status | Should -Be Published
        $send = $r.Calls | Where-Object operation -EQ send
        $message = $send.arguments[([array]::IndexOf($send.arguments, '--body') + 1)]
        $message | Should -BeExactly 'GitOps monitor [fixture/repo]: inspection=Unavailable, workflow_metadata=Available, workflow_problems=1, billing=Unavailable, upstream_metadata=Available, upstream_items=1. See the checkout GitOps report.'
        ($message + ($c | ConvertTo-Json -Depth 12)) | Should -Not -Match 'fixture-secret|C:/private'
    }
    It 'distinguishes unavailable workflow metadata from billing-only failure' {
        $r = Complete-Fixture (Start-Fixture -Scenario @{ runs = @{ ExitCode = 1; Stdout = ''; Stderr = 'HTTP 503 fixture-secret-DO-NOT-LOG' } }); $c = Get-Combined $r
        $r.ExitCode | Should -Be 2
        $c.inspection_status | Should -Be Unavailable
        $c.publication.status | Should -Be Published
        $send = $r.Calls | Where-Object operation -EQ send
        $message = $send.arguments[([array]::IndexOf($send.arguments, '--body') + 1)]
        $message | Should -BeExactly 'GitOps monitor [fixture/repo]: inspection=Unavailable, workflow_metadata=Unavailable, workflow_problems=0, billing=Available, upstream_metadata=Available, upstream_items=0. See the checkout GitOps report.'
        ($message + ($c | ConvertTo-Json -Depth 12)) | Should -Not -Match 'fixture-secret'
    }
    It 'retains unknown upstream state instead of presenting zero inspected findings' {
        $r = Complete-Fixture (Start-Fixture -Scenario @{ 'code-scanning' = @{ ExitCode = 1; Stdout = ''; Stderr = 'HTTP 404 Not Found fixture-secret-DO-NOT-LOG' } }); $c = Get-Combined $r
        $r.ExitCode | Should -Be 2
        $c.inspection_status | Should -Be Unavailable
        ($c.detail.upstream.inspections | Where-Object operation -EQ code-scanning).status | Should -Be Unavailable
        $send = $r.Calls | Where-Object operation -EQ send
        $message = $send.arguments[([array]::IndexOf($send.arguments, '--body') + 1)]
        $message | Should -BeExactly 'GitOps monitor [fixture/repo]: inspection=Unavailable, workflow_metadata=Available, workflow_problems=0, billing=Available, upstream_metadata=Unavailable, upstream_items=0. See the checkout GitOps report.'
        ($message + ($c | ConvertTo-Json -Depth 12)) | Should -Not -Match 'fixture-secret'
    }
    It 'retains sanitized delivery failures for missing auth401503 and timeout' {
        foreach ($code in @(4, 401, 503, -1)) {
            $scenario = $script:findings.Clone(); $scenario.send = @{ ExitCode = $code; Stdout = 'fixture-secret-DO-NOT-LOG'; Stderr = 'C:/private/credential-file' }
            $r = Complete-Fixture (Start-Fixture -Scenario $scenario); $c = Get-Combined $r
            $r.ExitCode | Should -Be 2; $c.publication.status | Should -Be Failed; $c.publication.exit_code | Should -Be $code
            ($c | ConvertTo-Json -Depth 12) | Should -Not -Match 'fixture-secret|C:/private'
        }
    }
    It 'rejects obsolete arbitrary BusUrl before any request or credential use' {
        $r = Complete-Fixture (Start-Fixture -BusUrl 'https://unconfigured.example/messages'); $c = Get-Combined $r
        $r.ExitCode | Should -Be 2; $r.Calls.Count | Should -Be 0; $c.configuration_error | Should -Match 'BusUrl is unsupported'; $c.publication.status | Should -Be NotAttempted
    }
    It 'checks WMI result and keeps launch rejection visible without blocking the hook' -Skip:(-not $IsWindows) {
        foreach ($scenario in @(@{}, @{launch_code = 2 }, @{launch_null = $true }, @{launch_throw = $true })) {
            $r = Complete-Fixture (Start-Fixture -Scenario $scenario -Script Start-GitOpsMonitors.ps1)
            $r.ExitCode | Should -Be 0; $r.Calls.Count | Should -Be 1
            $r.Calls[0].arguments.CurrentDirectory | Should -Be $script:source
            $r.Calls[0].create_flags | Should -Be 16778240
            $r.Calls[0].show_window | Should -Be 0
            $r.Calls[0].fixture_secret_preserved | Should -BeTrue
            $r.Calls[0].candidate_config_preserved | Should -BeTrue
            $r.Calls[0].arguments.CommandLine | Should -Not -Match 'fixture-secret|AGENT_BUS_SERVER|FIXTURE_SECRET'
            if ($scenario.Count) { $r.Stdout | Should -Match 'launch.*(rejected|failed)' } else { $r.Stdout | Should -Not -Match 'launch.*(rejected|failed)' }
            $r.Stdout | Should -Not -Match 'fixture-secret|C:/private'
        }
    }
    It 'anchors a launcher under a checkout with spaces regardless of caller cwd' -Skip:(-not $IsWindows) {
        $root = Join-Path $script:base ('checkout with spaces ' + [guid]::NewGuid().ToString('N')); $null = New-Item -ItemType Directory (Join-Path $root 'Tools/GitOps') -Force
        Copy-Item -LiteralPath (Join-Path $script:source 'Tools/GitOps/Start-GitOpsMonitors.ps1') -Destination (Join-Path $root 'Tools/GitOps/Start-GitOpsMonitors.ps1')
        $r = Complete-Fixture (Start-Fixture -Script Start-GitOpsMonitors.ps1 -SourceRoot $root)
        $r.Calls[0].arguments.CurrentDirectory | Should -Be $root
        $r.Calls[0].arguments.CommandLine | Should -Be ('"{0}" -NoProfile -WindowStyle Hidden -File "{1}" -RepoRoot "{2}"' -f (Join-Path $PSHOME 'pwsh.exe'), (Join-Path $root 'Tools/GitOps/Invoke-GitOpsMonitors.ps1'), $root)
    }
    It 'coalesces overlapping actual workers for the same canonical checkout' {
        # Keep the lease held until the competing worker exits, even if it starts slowly.
        $owner = Start-Fixture -Scenario @{ hold_owner = $true }
        try {
            Wait-Owner $owner
            $duplicate = Complete-Fixture (Start-Fixture -Root $owner.Root -Calls $owner.CallsPath)
        } finally {
            $null = New-Item -ItemType File -Path (Join-Path $owner.Directory 'owner.release')
            $r = Complete-Fixture $owner
        }
        $duplicate.ExitCode | Should -Be 0; $duplicate.Stdout | Should -Match 'existing worker owns this checkout'
        $r.ExitCode | Should -Be 0; $r.Calls.Count | Should -Be 6
        @($r.Calls.pid | Select-Object -Unique).Count | Should -Be 1
    }
    It 'keeps independently scoped worktrees concurrent without suppressing their requests' {
        $scenario = $script:findings.Clone()
        $scenario.hold_owner = $true
        $owner = Start-Fixture -Scenario $scenario
        try {
            Wait-Owner $owner
            $other = Complete-Fixture (Start-Fixture -Scenario $script:findings)
        } finally {
            $null = New-Item -ItemType File -Path (Join-Path $owner.Directory 'owner.release')
            $r = Complete-Fixture $owner
        }
        $r.ExitCode | Should -Be 1; $other.ExitCode | Should -Be 1; $r.Calls.Count | Should -Be 7; $other.Calls.Count | Should -Be 7
        ($r.Calls | Where-Object operation -EQ send).arguments[2] | Should -Not -Be ($other.Calls | Where-Object operation -EQ send).arguments[2]
    }
    It 'releases the lease after failures and atomically replaces readable reports' {
        $failed = Start-Fixture -Scenario @{runs = @{Throw = $true } }; $root = $failed.Root; $r = Complete-Fixture $failed
        $r.ExitCode | Should -Be 2; (Get-Combined $r).inspection_status | Should -Be Unavailable
        $next = Complete-Fixture (Start-Fixture -Root $root); $next.ExitCode | Should -Be 0; (Get-Combined $next).inspection_status | Should -Be Available
        @(Get-ChildItem $r.Directory, $next.Directory -Filter '.gitops-*.tmp').Count | Should -Be 0
        ($r.Stdout + $r.Stderr + (Get-Combined $r | ConvertTo-Json -Depth 12)) | Should -Not -Match 'fixture-secret|C:/private'
    }
}

Describe 'Repository discovery diagnostics in the actual GitOps worker' -Tag RepositoryDiscovery {
    BeforeAll {
        function Assert-RepositoryProbeFailure {
            param($Result, [int]$ExitCode, [string]$Reason)
            $combined = Get-Combined $Result
            $Result.ExitCode | Should -Be 2
            $combined.inspection_status | Should -Be Unavailable
            $combined.configuration_error | Should -Be 'Repository identity is unavailable or invalid.'
            $combined.repo | Should -BeNullOrEmpty
            $combined.workflow_problems | Should -BeNullOrEmpty
            $combined.upstream_items | Should -BeNullOrEmpty
            $combined.publication.status | Should -Be NotAttempted
            $Result.Reports.Count | Should -Be 1
            $Result.Reports[0].Name | Should -Be 'monitors-latest-unavailable.json'
            $Result.Calls.Count | Should -Be 1
            $Result.Calls[0].operation | Should -Be repository
            ($Result.Calls[0].arguments -join '|') | Should -Be 'repo|view|--json|nameWithOwner'
            $probe = $combined.detail.repository
            $probe.operation | Should -Be repository
            $probe.status | Should -Be Unavailable
            $probe.exit_code | Should -Be $ExitCode
            $probe.reason | Should -Be $Reason
            (@($probe.PSObject.Properties.Name | Sort-Object) -join ',') | Should -Be 'exit_code,operation,reason,status'
            $serialized = $Result.Stdout + $Result.Stderr + ($combined | ConvertTo-Json -Depth 12)
            $serialized | Should -Not -Match 'fixture-secret|C:/private|untrusted-extra-field'
            $serialized | Should -Not -Match ([regex]::Escape($Result.Directory))
        }
    }

    # Protects: discovery diagnostics survive successful workflow/upstream aggregation without exposing extra GitHub JSON.
    # Detects: overwriting detail after discovery, leaking the full value object, or skipping actual identity discovery.
    # Needs: PowerShell 7, Pester 5, and the existing bounded-process child fixture; no GitHub or agent-bus requests.
    # Breadcrumb: Tools/GitOps/Invoke-GitOpsMonitors.ps1
    It 'retains a sanitized successful repository probe alongside child inspection reports' {
        $scenario = @{ repository = @{ ExitCode = 0; Stdout = '{"nameWithOwner":"fixture/repo","unexpected":"untrusted-extra-field fixture-secret-DO-NOT-LOG C:/private/credential-file"}'; Stderr = '' } }
        $r = Complete-Fixture (Start-Fixture -DiscoverRepository -Scenario $scenario)
        $c = Get-Combined $r
        $r.ExitCode | Should -Be 0
        $c.repo | Should -Be 'fixture/repo'
        $c.inspection_status | Should -Be Available
        $c.publication.status | Should -Be NotAttempted
        $r.Reports.Count | Should -Be 3
        ($r.Calls.operation -join ',') | Should -Be 'repository,runs,workflows,billing,dependabot,code-scanning,pulls'
        $c.detail.workflow.inspection_status | Should -Be Available
        $c.detail.upstream.inspection_status | Should -Be Available
        $probe = $c.detail.repository
        $probe.operation | Should -Be repository
        $probe.status | Should -Be Available
        $probe.exit_code | Should -Be 0
        $probe.reason | Should -BeNullOrEmpty
        (@($probe.PSObject.Properties.Name | Sort-Object) -join ',') | Should -Be 'exit_code,operation,reason,status'
        ($r.Stdout + $r.Stderr + ($c | ConvertTo-Json -Depth 12)) | Should -Not -Match 'fixture-secret|C:/private|untrusted-extra-field'
    }

    # Protects: explicit -Repo continues bypassing discovery and the existing child/report behavior remains available.
    # Detects: introducing an unnecessary repository probe or fabricated discovery diagnostics for an explicit repository.
    # Needs: PowerShell 7, Pester 5, and the existing child fixture; all external requests are stubbed.
    # Breadcrumb: Tools/GitOps/Invoke-GitOpsMonitors.ps1
    It 'keeps an explicit repository independent of a failing discovery response' {
        $r = Complete-Fixture (Start-Fixture -Scenario @{ repository = @{ Throw = $true } })
        $c = Get-Combined $r
        $r.ExitCode | Should -Be 0
        $c.repo | Should -Be 'fixture/repo'
        $c.inspection_status | Should -Be Available
        $r.Calls.Count | Should -Be 6
        @($r.Calls | Where-Object operation -EQ repository).Count | Should -Be 0
        $c.detail.PSObject.Properties.Name | Should -Not -Contain repository
    }

    # Protects: each unavailable discovery retains its truthful exit/status and sanitized reason, with no later inspection or publication.
    # Detects: the old empty detail report, accepting JSON from a failed process, malformed responses marked healthy, or raw errors leaking.
    # Needs: PowerShell 7, Pester 5, and the existing child fixture; launch/deadline exceptions are simulated at the external process boundary.
    # Breadcrumb: Tools/GitOps/Invoke-GitOpsMonitors.ps1
    It 'retains sanitized repository failure details for <Label>' -ForEach @(
        @{ Label = 'nonzero exit with valid-looking identity JSON'; Response = @{ ExitCode = 1; Stdout = '{"nameWithOwner":"fixture/repo","unexpected":"untrusted-extra-field fixture-secret-DO-NOT-LOG C:/private/credential-file"}'; Stderr = '' }; ExpectedExit = 1; ExpectedReason = 'GitHub inspection failed (exit 1).' }
        @{ Label = 'authentication-style exit with private stderr'; Response = @{ ExitCode = 4; Stdout = ''; Stderr = 'fixture-secret-DO-NOT-LOG C:/private/credential-file' }; ExpectedExit = 4; ExpectedReason = 'GitHub inspection failed (exit 4).' }
        @{ Label = 'invalid JSON'; Response = @{ ExitCode = 0; Stdout = '{malformed fixture-secret-DO-NOT-LOG C:/private/credential-file'; Stderr = '' }; ExpectedExit = 0; ExpectedReason = 'GitHub inspection returned missing or invalid JSON.' }
        @{ Label = 'wrong JSON shape'; Response = @{ ExitCode = 0; Stdout = '["fixture-secret-DO-NOT-LOG C:/private/credential-file"]'; Stderr = '' }; ExpectedExit = 0; ExpectedReason = 'GitHub inspection returned missing or invalid JSON.' }
        @{ Label = 'root array with one valid-looking identity object'; Response = @{ ExitCode = 0; Stdout = '[{"nameWithOwner":"fixture/repo","unexpected":"untrusted-extra-field fixture-secret-DO-NOT-LOG C:/private/credential-file"}]'; Stderr = '' }; ExpectedExit = 0; ExpectedReason = 'GitHub inspection returned missing or invalid JSON.' }
        @{ Label = 'root string'; Response = @{ ExitCode = 0; Stdout = '"fixture-secret-DO-NOT-LOG C:/private/credential-file"'; Stderr = '' }; ExpectedExit = 0; ExpectedReason = 'GitHub inspection returned missing or invalid JSON.' }
        @{ Label = 'root number'; Response = @{ ExitCode = 0; Stdout = '42'; Stderr = '' }; ExpectedExit = 0; ExpectedReason = 'GitHub inspection returned missing or invalid JSON.' }
        @{ Label = 'root Boolean'; Response = @{ ExitCode = 0; Stdout = 'true'; Stderr = '' }; ExpectedExit = 0; ExpectedReason = 'GitHub inspection returned missing or invalid JSON.' }
        @{ Label = 'empty root array'; Response = @{ ExitCode = 0; Stdout = '[]'; Stderr = '' }; ExpectedExit = 0; ExpectedReason = 'GitHub inspection returned missing or invalid JSON.' }
        @{ Label = 'thrown launch error'; Response = @{ Throw = $true }; ExpectedExit = -1; ExpectedReason = 'GitHub inspection failed (exit -1).' }
        @{ Label = 'thrown deadline error'; Response = @{ ThrowKind = 'Deadline' }; ExpectedExit = -1; ExpectedReason = 'GitHub inspection failed (exit -1).' }
    ) {
        $r = Complete-Fixture (Start-Fixture -DiscoverRepository -Scenario @{ repository = $Response })
        Assert-RepositoryProbeFailure -Result $r -ExitCode $ExpectedExit -Reason $ExpectedReason
    }

    # Protects: valid JSON still requires a string repository identity matching the existing accepted syntax before it enters output.
    # Detects: invalid identity text leaking through repo/stdout, non-string identities accepted by coercion, or invalid identity reported Available.
    # Needs: PowerShell 7, Pester 5, and the existing bounded-process child fixture; no external requests.
    # Breadcrumb: Tools/GitOps/Invoke-GitOpsMonitors.ps1
    It 'rejects an invalid discovered repository identity without echoing it: <Label>' -ForEach @(
        @{ Label = 'private text'; Json = '{"nameWithOwner":"fixture-secret-DO-NOT-LOG C:/private/credential-file","unexpected":"untrusted-extra-field"}' }
        @{ Label = 'missing identity'; Json = '{"unexpected":"untrusted-extra-field fixture-secret-DO-NOT-LOG C:/private/credential-file"}' }
        @{ Label = 'null identity'; Json = '{"nameWithOwner":null,"unexpected":"untrusted-extra-field"}' }
        @{ Label = 'trailing LF'; Json = '{"nameWithOwner":"fixture/repo\n","unexpected":"untrusted-extra-field"}' }
        @{ Label = 'array identity'; Json = '{"nameWithOwner":["fixture/repo"],"unexpected":"untrusted-extra-field"}' }
        @{ Label = 'object identity'; Json = '{"nameWithOwner":{"value":"fixture/repo","unexpected":"untrusted-extra-field"}}' }
    ) {
        $r = Complete-Fixture (Start-Fixture -DiscoverRepository -Scenario @{ repository = @{ ExitCode = 0; Stdout = $Json; Stderr = '' } })
        Assert-RepositoryProbeFailure -Result $r -ExitCode 0 -Reason 'Repository identity is unavailable or invalid.'
    }

    # Protects: an actual JSON object still yields available parsed metadata through the maintained response helper.
    # Detects: an over-restrictive runtime-type correction rejecting valid objects or discarding their parsed value.
    # Needs: PowerShell 7 and Pester 5; LibraryOnly loads the real helper and only the process boundary is mocked.
    # Breadcrumb: Tools/GitOps/Invoke-GitOpsMonitors.ps1
    It 'preserves valid object response values through the actual shared helper' {
        . (Join-Path $script:source 'Tools/GitOps/Invoke-GitOpsMonitors.ps1') -LibraryOnly
        $script:probeJson = '{"nameWithOwner":"fixture/repo","untouched":42}'
        Mock Invoke-GitOpsProcess { [pscustomobject]@{ ExitCode = 0; Stdout = $script:probeJson; Stderr = '' } }
        $response = Get-GitOpsResponse -Operation repository -Arguments @('repo', 'view', '--json', 'nameWithOwner') -WorkingDirectory $TestDrive -TimeoutSeconds 2 -Shape Object
        $response.status | Should -Be Available
        $response.exit_code | Should -Be 0
        $response.reason | Should -BeNullOrEmpty
        $response.value.nameWithOwner | Should -Be 'fixture/repo'
        $response.value.untouched | Should -Be 42
    }

    # Protects: genuine empty and nonempty JSON arrays remain valid for the existing array request contract.
    # Detects: applying the concrete object check to array operations, dropping an empty array, or losing parsed array values.
    # Needs: PowerShell 7 and Pester 5; LibraryOnly loads the real helper and only the process boundary is mocked.
    # Breadcrumb: Tools/GitOps/Invoke-GitOpsMonitors.ps1
    It 'preserves actual array response handling for <Label>' -ForEach @(
        @{ Label = 'empty array'; Json = '[]'; ExpectedCount = 0 }
        @{ Label = 'nonempty array'; Json = '[{"databaseId":42}]'; ExpectedCount = 1 }
    ) {
        . (Join-Path $script:source 'Tools/GitOps/Invoke-GitOpsMonitors.ps1') -LibraryOnly
        $script:probeJson = $Json
        Mock Invoke-GitOpsProcess { [pscustomobject]@{ ExitCode = 0; Stdout = $script:probeJson; Stderr = '' } }
        $response = Get-GitOpsResponse -Operation runs -Arguments @('run', 'list') -WorkingDirectory $TestDrive -TimeoutSeconds 2 -Shape Array
        $response.status | Should -Be Available
        $response.exit_code | Should -Be 0
        $response.reason | Should -BeNullOrEmpty
        ($response.value -is [array]) | Should -BeTrue
        $response.value.Count | Should -Be $ExpectedCount
        if ($ExpectedCount) { $response.value[0].databaseId | Should -Be 42 }
    }

    # Protects: Object requests reject every non-object JSON root without exposing returned content.
    # Detects: the pscustomobject accelerator accepting wrapped arrays/scalars or array member enumeration hiding the wrong root shape.
    # Needs: PowerShell 7 and Pester 5; LibraryOnly loads the real helper and only the process boundary is mocked.
    # Breadcrumb: Tools/GitOps/Invoke-GitOpsMonitors.ps1
    It 'rejects non-object roots in the actual shared helper for <Label>' -ForEach @(
        @{ Label = 'one-object array'; Json = '[{"nameWithOwner":"fixture/repo","unexpected":"untrusted-extra-field fixture-secret-DO-NOT-LOG C:/private/credential-file"}]' }
        @{ Label = 'empty array'; Json = '[]' }
        @{ Label = 'string array'; Json = '["fixture-secret-DO-NOT-LOG C:/private/credential-file"]' }
        @{ Label = 'string'; Json = '"fixture-secret-DO-NOT-LOG C:/private/credential-file"' }
        @{ Label = 'number'; Json = '42' }
        @{ Label = 'Boolean'; Json = 'true' }
        @{ Label = 'null'; Json = 'null' }
    ) {
        . (Join-Path $script:source 'Tools/GitOps/Invoke-GitOpsMonitors.ps1') -LibraryOnly
        $script:probeJson = $Json
        Mock Invoke-GitOpsProcess { [pscustomobject]@{ ExitCode = 0; Stdout = $script:probeJson; Stderr = 'fixture-secret-DO-NOT-LOG C:/private/credential-file' } }
        $response = Get-GitOpsResponse -Operation repository -Arguments @('repo', 'view', '--json', 'nameWithOwner') -WorkingDirectory $TestDrive -TimeoutSeconds 2 -Shape Object
        $response.operation | Should -Be repository
        $response.status | Should -Be Unavailable
        $response.exit_code | Should -Be 0
        $response.reason | Should -Be 'GitHub inspection returned missing or invalid JSON.'
        $response.value | Should -BeNullOrEmpty
        ($response | ConvertTo-Json -Depth 12) | Should -Not -Match 'fixture-secret|C:/private|untrusted-extra-field'
    }
}

Describe 'Workflow producer schema contracts through actual scripts' -Tag WorkflowSchema {
    BeforeAll {
        function Get-WorkflowFixtureReport {
            param($Result)
            $Result.Reports.Count | Should -Be 1
            $Result.Reports[0].Name | Should -Be 'workflow-health-fixture_repo.json'
            ($Result.Calls.operation -join ',') | Should -Be 'runs,workflows,billing'
            $Result.Reports[0].Value
        }
        function Assert-NoWorkflowFixtureLeak {
            param($Result, $Report)
            ($Result.Stdout + $Result.Stderr + ($Report | ConvertTo-Json -Depth 12)) | Should -Not -Match 'fixture-secret|C:/private|untrusted-extra-field'
        }
    }

    # Protects: workflow availability reflects validated run and workflow-list metadata independently of billing.
    # Detects: missing producer status fields, billing-only failure mislabeled as workflow failure, or failed workflow metadata reported available.
    # Needs: PowerShell 7, Pester 5, and the existing actual-script child fixture; all three external requests are stubbed.
    # Breadcrumb: Tools/GitOps/Watch-WorkflowHealth.ps1
    It 'reports independent workflow and billing inspection status for <Label>' -ForEach @(
        @{ Label = 'healthy empty metadata'; Scenario = @{}; Workflow = 'Available'; Billing = 'Available'; Overall = 'Available'; ExitCode = 0; FailedOperation = $null; Reason = $null }
        @{ Label = 'run request failure'; Scenario = @{ runs = @{ ExitCode = 1; Stdout = ''; Stderr = 'fixture-secret-DO-NOT-LOG C:/private/credential-file' } }; Workflow = 'Unavailable'; Billing = 'Available'; Overall = 'Unavailable'; ExitCode = 2; FailedOperation = 'runs'; Reason = 'GitHub inspection failed (exit 1).' }
        @{ Label = 'workflow-list request failure'; Scenario = @{ workflows = @{ ExitCode = 1; Stdout = ''; Stderr = 'fixture-secret-DO-NOT-LOG C:/private/credential-file' } }; Workflow = 'Unavailable'; Billing = 'Available'; Overall = 'Unavailable'; ExitCode = 2; FailedOperation = 'workflows'; Reason = 'GitHub inspection failed (exit 1).' }
        @{ Label = 'missing workflow-list metadata'; Scenario = @{ workflows = @{ ExitCode = 0; Stdout = '{"unexpected":"untrusted-extra-field fixture-secret-DO-NOT-LOG C:/private/credential-file"}'; Stderr = '' } }; Workflow = 'Unavailable'; Billing = 'Available'; Overall = 'Unavailable'; ExitCode = 2; FailedOperation = 'workflows'; Reason = 'Workflow metadata is incomplete.' }
        @{ Label = 'incomplete completed-run metadata'; Scenario = @{ runs = @{ ExitCode = 0; Stdout = '[{"status":"completed","workflowName":"ci","conclusion":null}]'; Stderr = '' } }; Workflow = 'Unavailable'; Billing = 'Available'; Overall = 'Unavailable'; ExitCode = 2; FailedOperation = 'runs'; Reason = 'Run metadata is incomplete.' }
        @{ Label = 'billing-only request failure'; Scenario = @{ billing = @{ ExitCode = 4; Stdout = ''; Stderr = 'fixture-secret-DO-NOT-LOG C:/private/credential-file' } }; Workflow = 'Available'; Billing = 'Unavailable'; Overall = 'Unavailable'; ExitCode = 2; FailedOperation = 'billing'; Reason = 'GitHub inspection failed (exit 4).' }
    ) {
        $r = Complete-Fixture (Start-Fixture -Script Watch-WorkflowHealth.ps1 -Scenario $Scenario)
        $w = Get-WorkflowFixtureReport $r
        $r.ExitCode | Should -Be $ExitCode
        $w.inspection_status | Should -Be $Overall
        $w.workflow_inspection_status | Should -Be $Workflow
        $w.billing.status | Should -Be $Billing
        $w.problem_count | Should -Be 0
        if ($Billing -eq 'Unavailable') {
            $w.billing.quota_status | Should -Be Unknown
            ($null -eq $w.billing.used) | Should -BeTrue
            ($null -eq $w.billing.included) | Should -BeTrue
        }
        else {
            $w.billing.used | Should -Be 0
            $w.billing.included | Should -Be 100
        }
        if ($FailedOperation) {
            $inspection = $w.inspections | Where-Object operation -EQ $FailedOperation
            $inspection.status | Should -Be Unavailable
            $inspection.reason | Should -Be $Reason
        }
        Assert-NoWorkflowFixtureLeak -Result $r -Report $w
    }

    # Protects: the monitor does not raise a standing alarm for GitHub endpoints that answer a permanent 404.
    # Detects: the retired /user/settings/billing/actions endpoint forcing billing=Unavailable and exit 2 on every run, or a
    #   code-scanning "no analysis found" 404 (reported on stdout) being treated as an unreadable repository.
    # Needs: PowerShell 7, Pester 5 and the actual-script child fixture; every gh request is stubbed. The 404 bodies are the
    #   shape `gh api` prints: the JSON error on stdout, `gh: <message> (HTTP 404)` on stderr.
    # Positive control: the same 404 on the runs request, and billing 403/500, still fail the inspection with exit 2.
    # Breadcrumb: Tools/GitOps/Invoke-GitOpsMonitors.ps1::Get-GitOpsResponse.
    It 'classifies the retired billing endpoint 404 as Unsupported with unknown quota and null metrics' {
        $r = Complete-Fixture (Start-Fixture -Script Watch-WorkflowHealth.ps1 -Scenario @{ billing = @{ ExitCode = 1; Stdout = '{"message":"Not Found","documentation_url":"https://docs.github.com/rest","status":"404"}'; Stderr = 'gh: Not Found (HTTP 404)' } })
        $w = Get-WorkflowFixtureReport $r
        $r.ExitCode | Should -Be 0
        $w.inspection_status | Should -Be Available
        $w.billing.status | Should -Be Unsupported
        $w.billing.quota_status | Should -Be Unknown
        ($null -eq $w.billing.used) | Should -BeTrue
        ($null -eq $w.billing.included) | Should -BeTrue
        ($w.inspections | Where-Object operation -EQ billing).reason | Should -Be 'The Actions billing endpoint is not available; quota is unknown.'
    }
    It 'still reports real workflow findings when the billing endpoint is unsupported' {
        $r = Complete-Fixture (Start-Fixture -Script Watch-WorkflowHealth.ps1 -Scenario @{ runs = $script:findings.runs; billing = @{ ExitCode = 1; Stdout = ''; Stderr = 'gh: Not Found (HTTP 404)' } })
        $w = Get-WorkflowFixtureReport $r
        $r.ExitCode | Should -Be 1
        $w.billing.status | Should -Be Unsupported
        $w.problems[0] | Should -Be 'failure: fixture-ci (run 42)'
    }
    It 'does not publish an unavailable inspection for an unsupported billing endpoint through the combined monitor' {
        $r = Complete-Fixture (Start-Fixture -Scenario @{ billing = @{ ExitCode = 1; Stdout = ''; Stderr = 'gh: Not Found (HTTP 404)' } }); $c = Get-Combined $r
        $r.ExitCode | Should -Be 0
        $c.inspection_status | Should -Be Available
        $c.detail.workflow.billing.status | Should -Be Unsupported
    }
    It 'keeps <Label> Unavailable so the 404 rule cannot hide a real failure' -ForEach @(
        @{ Label = 'a billing 403'; Scenario = @{ billing = @{ ExitCode = 1; Stdout = ''; Stderr = 'gh: Resource not accessible (HTTP 403)' } } }
        @{ Label = 'a billing 500'; Scenario = @{ billing = @{ ExitCode = 1; Stdout = ''; Stderr = 'gh: Server Error (HTTP 500)' } } }
        @{ Label = 'a runs 404'; Scenario = @{ runs = @{ ExitCode = 1; Stdout = '{"message":"Not Found","status":"404"}'; Stderr = 'gh: Not Found (HTTP 404)' } } }
    ) {
        $r = Complete-Fixture (Start-Fixture -Script Watch-WorkflowHealth.ps1 -Scenario $Scenario)
        $r.ExitCode | Should -Be 2
        (Get-WorkflowFixtureReport $r).inspection_status | Should -Be Unavailable
    }
    It 'classifies a code-scanning "no analysis found" 404 as Unsupported' {
        $r = Complete-Fixture (Start-Fixture -Scenario @{ 'code-scanning' = @{ ExitCode = 1; Stdout = '{"message":"no analysis found","documentation_url":"https://docs.github.com/rest","status":"404"}'; Stderr = 'gh: no analysis found (HTTP 404)' } }); $c = Get-Combined $r
        $r.ExitCode | Should -Be 0
        $c.inspection_status | Should -Be Available
        ($c.detail.upstream.inspections | Where-Object operation -EQ code-scanning).status | Should -Be Unsupported
    }
    It 'classifies the same message as Unsupported when only stdout carries it' {
        $r = Complete-Fixture (Start-Fixture -Scenario @{ 'code-scanning' = @{ ExitCode = 1; Stdout = '{"message":"no analysis found","status":"404"}'; Stderr = '' } })
        $r.ExitCode | Should -Be 0
    }
    It 'keeps a code-scanning "no analysis found" message Unavailable when the status is not 404' {
        $r = Complete-Fixture (Start-Fixture -Scenario @{ 'code-scanning' = @{ ExitCode = 1; Stdout = '{"message":"no analysis found","status":"500"}'; Stderr = 'gh: no analysis found (HTTP 500)' } })
        $r.ExitCode | Should -Be 2
    }

    # Protects: unavailable billing remains explicitly unknown and cannot project private or coercible nonnumeric metric values.
    # Detects: null-only validation accepting strings, Booleans, arrays or objects as minutes, leaking those values, or returning anonymous null billing.
    # Needs: PowerShell 7, Pester 5, and the existing actual-script child fixture; no live billing API, network or credentials.
    # Breadcrumb: Tools/GitOps/Watch-WorkflowHealth.ps1
    It 'rejects invalid billing metric schema without exposing values for <Label>' -ForEach @(
        @{ Label = 'missing metrics'; Json = '{"unexpected":"untrusted-extra-field fixture-secret-DO-NOT-LOG C:/private/credential-file"}' }
        @{ Label = 'null used'; Json = '{"total_minutes_used":null,"included_minutes":100}' }
        @{ Label = 'null included'; Json = '{"total_minutes_used":0,"included_minutes":null}' }
        @{ Label = 'private used string'; Json = '{"total_minutes_used":"fixture-secret-DO-NOT-LOG C:/private/credential-file","included_minutes":100}' }
        @{ Label = 'numeric-looking included string'; Json = '{"total_minutes_used":0,"included_minutes":"100"}' }
        @{ Label = 'Boolean used'; Json = '{"total_minutes_used":false,"included_minutes":100}' }
        @{ Label = 'object included'; Json = '{"total_minutes_used":0,"included_minutes":{"unexpected":"untrusted-extra-field fixture-secret-DO-NOT-LOG C:/private/credential-file"}}' }
        @{ Label = 'array used'; Json = '{"total_minutes_used":[0],"included_minutes":100}' }
    ) {
        $r = Complete-Fixture (Start-Fixture -Script Watch-WorkflowHealth.ps1 -Scenario @{ billing = @{ ExitCode = 0; Stdout = $Json; Stderr = '' } })
        $w = Get-WorkflowFixtureReport $r
        $r.ExitCode | Should -Be 2
        $w.inspection_status | Should -Be Unavailable
        $w.workflow_inspection_status | Should -Be Available
        $w.billing.status | Should -Be Unavailable
        $w.billing.quota_status | Should -Be Unknown
        ($null -eq $w.billing.used) | Should -BeTrue
        ($null -eq $w.billing.included) | Should -BeTrue
        $w.problem_count | Should -Be 0
        $billingInspection = $w.inspections | Where-Object operation -EQ billing
        $billingInspection.exit_code | Should -Be 0
        $billingInspection.status | Should -Be Unavailable
        $billingInspection.reason | Should -Be 'Billing metadata is incomplete.'
        Assert-NoWorkflowFixtureLeak -Result $r -Report $w
    }

    # Protects: finite numeric minutes and the existing quota-exhaustion finding survive stricter billing validation.
    # Detects: rejecting legitimate fractional values, losing existing numeric projections, or suppressing the established exhaustion finding/exit.
    # Needs: PowerShell 7, Pester 5, and the actual-script child fixture with a stubbed billing response.
    # Breadcrumb: Tools/GitOps/Watch-WorkflowHealth.ps1
    It 'preserves finite billing values and findings for <Label>' -ForEach @(
        @{ Label = 'fractional minutes'; Json = '{"total_minutes_used":0.5,"included_minutes":100,"unexpected":"untrusted-extra-field fixture-secret-DO-NOT-LOG C:/private/credential-file"}'; Used = 0.5; Included = 100; Problems = 0; ExitCode = 0 }
        @{ Label = 'exhausted quota'; Json = '{"total_minutes_used":100,"included_minutes":100}'; Used = 100; Included = 100; Problems = 1; ExitCode = 1 }
    ) {
        $r = Complete-Fixture (Start-Fixture -Script Watch-WorkflowHealth.ps1 -Scenario @{ billing = @{ ExitCode = 0; Stdout = $Json; Stderr = '' } })
        $w = Get-WorkflowFixtureReport $r
        $r.ExitCode | Should -Be $ExitCode
        $w.inspection_status | Should -Be Available
        $w.workflow_inspection_status | Should -Be Available
        $w.billing.status | Should -Be Available
        $w.billing.used | Should -Be $Used
        $w.billing.included | Should -Be $Included
        $w.problem_count | Should -Be $Problems
        if ($Problems) { $w.problems[0] | Should -Be 'Actions minutes exhausted: 100/100' }
        Assert-NoWorkflowFixtureLeak -Result $r -Report $w
    }

    # Protects: unrepresentable/nonfinite numeric inputs cannot become a known billing quota or persisted metric.
    # Detects: NaN or infinite minutes accepted by the parser and passed through the producer as available numeric data.
    # Needs: PowerShell 7, Pester 5, and the actual-script child fixture; parser-level refusal and producer-level refusal both preserve unknown.
    # Breadcrumb: Tools/GitOps/Watch-WorkflowHealth.ps1
    It 'keeps nonfinite billing numbers unavailable through the actual parser and producer for <Label>' -ForEach @(
        @{ Label = 'positive overflow used'; Json = '{"total_minutes_used":1e400,"included_minutes":100}' }
        @{ Label = 'negative overflow included'; Json = '{"total_minutes_used":0,"included_minutes":-1e400}' }
        @{ Label = 'NaN used'; Json = '{"total_minutes_used":NaN,"included_minutes":100}' }
    ) {
        $r = Complete-Fixture (Start-Fixture -Script Watch-WorkflowHealth.ps1 -Scenario @{ billing = @{ ExitCode = 0; Stdout = $Json; Stderr = '' } })
        $w = Get-WorkflowFixtureReport $r
        $r.ExitCode | Should -Be 2
        $w.inspection_status | Should -Be Unavailable
        $w.workflow_inspection_status | Should -Be Available
        $w.billing.status | Should -Be Unavailable
        $w.billing.quota_status | Should -Be Unknown
        ($null -eq $w.billing.used) | Should -BeTrue
        ($null -eq $w.billing.included) | Should -BeTrue
        $w.problem_count | Should -Be 0
        $billingInspection = $w.inspections | Where-Object operation -EQ billing
        $billingInspection.exit_code | Should -Be 0
        $billingInspection.status | Should -Be Unavailable
        $billingInspection.reason | Should -Match '^(Billing metadata is incomplete\.|GitHub inspection returned missing or invalid JSON\.)$'
        Assert-NoWorkflowFixtureLeak -Result $r -Report $w
    }
}
