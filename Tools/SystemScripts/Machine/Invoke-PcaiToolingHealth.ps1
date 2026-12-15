#Requires -Version 7.2

<#
.SYNOPSIS
Validates the PowerShell profile chain, the ~/bin tool shims and the repositories behind the tooling.
.DESCRIPTION
Runs from a scheduled task or systemd user timer, never from the profile, so it cannot slow an
interactive shell. It checks:

- Profile chain: every profile file in the chain exists and parses; the deployed PC-AI shim
  matches Config/PowerShell/Profile in a PC-AI checkout; a child pwsh loads the chain within the
  time budget (skipped by -Quick).
- Tool shims: each tool resolves on PATH, answers --help, and any shadowing copies further down
  PATH are reported with their hashes (LEARNED_RULES 30: identify by path and --help, never by
  --version alone).
- Repositories (dtm-claude, dtm-codex, PC-AI, google-access, agent-hub by default): fetch, then
  fast-forward a clean, behind-only default checkout to its verified published tip. Paths in
  repoReportOnlyPaths stay in the report for their deployment owner.
  Linked worktrees, stale local branches and your open pull requests are listed for action.
  Nothing is deleted.
- Home top level (report only, also under -Quick and -DryRun): files directly in the home folder
  that look like one-off agent output (scripts, logs, bundles, archives, or a 1-3 character name
  with no extension such as a mis-redirected `2` or `x`) and are older than homeLooseGraceHours.
  More than homeLooseThreshold of them raises severity to warn. Only names are reported, never
  contents, and nothing is moved or deleted. Scratch scripts belong in a session scratch
  directory, not in the home top level; reusable ones get harvested into shared tooling.
- ~/.agents documents: each ~/.agents/*.md that is not a symbolic link and has a same-named file
  in docs/reference of the dtm-claude checkout (its origin/main as of the last fetch) is compared
  by SHA-256 after normalizing CRLF to LF and reported SAME or DIFF. A DIFF raises severity to
  warn. Nothing is copied.
- Machine PATH (Windows, report only, skipped by -Quick): runs Tools/SystemScripts/Machine/Test-MachinePath.ps1
  as committed at the PC-AI default-branch ref (exported with git archive to a temporary directory, so a dirty
  or stale working tree does not matter). Any Error finding (for example PATH-SHRINK, which makes sshd drop the
  user PATH) raises severity to warn; warnings are counted only. Nothing is repaired: see docs/MACHINE_PATH_POLICY.md.

Writes status.json and posts a compact summary to agent-bus when the result changes.
.PARAMETER Quick
Skip repository inspection, pull-request listing and the timed profile load (well under 2 s).
.PARAMETER MinIntervalSeconds
A non-Manual run that starts within this many seconds of the previous one waits out the rest, then
evaluates (trailing-edge debounce, as LinkHealth does). Default 60, at most 300; the task allows 15 minutes.
.PARAMETER NoFastForward
Report what would be fast-forwarded without merging.
.PARAMETER DryRun
Collect and print cached repository state without fetching, merging, writing status, or posting.
.PARAMETER ExitZeroOnWarning
Exit 0 when the severity is warn. The default exit code 2 ("the check ran and found something to
report") suits a command line, but Task Scheduler and fleet sweeps show 0x2 as a failed run on
every run while a repository, shim or profile warning persists, even though the real signal is
already in status.json and on agent-bus. The Windows scheduled-task registration passes this
switch. Severity fail and unhandled errors still exit 1.
.EXAMPLE
pwsh -NoProfile -File Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1 -Quick -DryRun
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet('Manual', 'Logon', 'Boot', 'Event', 'Timer', 'Systemd')][string]$Trigger = 'Manual',
    [string]$StatusRoot,
    [string]$ConfigPath,
    [ValidateRange(0, 300)][int]$MinIntervalSeconds = 60,
    [switch]$Quick,
    [switch]$NoFastForward,
    [switch]$NoBus,
    [switch]$ForceNotify,
    [switch]$DryRun,
    [switch]$ExitZeroOnWarning,
    [switch]$PassThru,
    [Alias('h')][switch]$Help,
    # PowerShell cannot alias `--help`; it arrives here and is honored below (AGENTS.md: -h, --help).
    [Parameter(ValueFromRemainingArguments, DontShow)][string[]]$RemainingArguments = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$script:PcaiToolingSchema = 'pcai.tooling-health-status/v1'
$script:PcaiToolingOutputLimit = 256KB

function Get-PcaiToolingHostName {
    [CmdletBinding()]
    param()
    $name = if ($env:COMPUTERNAME) { $env:COMPUTERNAME } else { [System.Net.Dns]::GetHostName() }
    return ($name -split '\.')[0].ToLowerInvariant()
}

function Close-PcaiToolingProcess {
    [CmdletBinding()]
    param([Parameter(Mandatory)][Diagnostics.Process]$Process)
    try {
        if (-not $Process.HasExited) {
            $Process.Kill($true)
            $null = $Process.WaitForExit(1000)
        }
    } catch {
        Write-Verbose "Could not stop the probe process: $_"
    } finally {
        $Process.StandardOutput.Dispose()
        $Process.StandardError.Dispose()
        $Process.Dispose()
    }
}

function Start-PcaiToolingProcessCapture {
    [CmdletBinding()]
    param([Parameter(Mandatory)][Diagnostics.ProcessStartInfo]$StartInfo, [switch]$ScanGitIndex)
    # Read both streams concurrently until EOF or one UTF-16 code unit beyond the limit.
    # The extra unit distinguishes exactly-at-limit output from overflow, even without newlines.
    $outBuffer = [char[]]::new($(if ($ScanGitIndex) { 8KB } else { $script:PcaiToolingOutputLimit + 1 }))
    $errBuffer = [char[]]::new($script:PcaiToolingOutputLimit + 1)
    $process = [Diagnostics.Process]::Start($StartInfo)
    try {
        $process.StandardInput.Close()
        return [pscustomobject]@{
            Process = $process
            ScanGitIndex = [bool]$ScanGitIndex
            OutputBuffer = $outBuffer
            ErrorBuffer = $errBuffer
            Output = $process.StandardOutput.ReadBlockAsync($outBuffer, 0, $outBuffer.Length)
            ErrorOutput = $process.StandardError.ReadBlockAsync($errBuffer, 0, $errBuffer.Length)
        }
    } catch {
        Close-PcaiToolingProcess -Process $process
        throw
    }
}

function Receive-PcaiToolingProcess {
    <# One deadline covers both pipe EOF and exit. A descendant can retain a pipe after exit. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)]$Capture, [Parameter(Mandatory)][int]$Milliseconds)
    $process = $Capture.Process
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $pending = [Collections.Generic.List[System.Threading.Tasks.Task]]::new()
    $pending.Add($Capture.ErrorOutput)
    $pending.Add($Capture.Output)
    $indexOutputPending = $Capture.ScanGitIndex
    $hiddenIndexEntries = $false
    # Treat the start of the stream as a record boundary. Keep enough context for a NUL
    # and tag split across reads, and consider only the tag before the pathname.
    $tail = [string][char]0
    try {
        # Inspect each stream as soon as it completes so a full stream can stop a live producer.
        while ($pending.Count -gt 0) {
            $remaining = [int][math]::Max(0, $Milliseconds - $clock.ElapsedMilliseconds)
            if ($Capture.ScanGitIndex -and $remaining -eq 0) { break }
            $completed = [System.Threading.Tasks.Task]::WaitAny($pending.ToArray(), $remaining)
            if ($completed -lt 0) { break }
            $read = $pending[$completed]
            $length = $read.GetAwaiter().GetResult()
            # Stdout remains the last pending task until it reaches EOF. Task identity
            # is not sufficient here because completed small results can be cached.
            if ($indexOutputPending -and $completed -eq ($pending.Count - 1)) {
                if ($length -gt 0) {
                    if (-not $hiddenIndexEntries) {
                        $sample = $tail + [string]::new($Capture.OutputBuffer, 0, $length)
                        $hiddenIndexEntries = $sample -cmatch '\x00[a-zS] '
                        $tail = $sample.Substring([math]::Max(0, $sample.Length - 2))
                    }
                    # Drain the stream even after detecting a flag. Only a successful Git exit
                    # is usable, and stderr is still subject to its capture limit.
                    $Capture.Output = $process.StandardOutput.ReadBlockAsync($Capture.OutputBuffer, 0, $Capture.OutputBuffer.Length)
                    $pending[$completed] = $Capture.Output
                    continue
                }
                $indexOutputPending = $false
            } elseif ($length -ge $Capture.ErrorBuffer.Length) {
                $limit = $Capture.ErrorBuffer.Length - 1
                return [pscustomobject]@{ ExitCode = -3; Stdout = ''; Stderr = "Native command exceeded the output limit of ${limit} characters per stream."; TimedOut = $false }
            }
            $pending.RemoveAt($completed)
        }
        $remaining = [int][math]::Max(0, $Milliseconds - $clock.ElapsedMilliseconds)
        if ($pending.Count -eq 0 -and $process.WaitForExit($remaining)) {
            return [pscustomobject]@{
                ExitCode = $process.ExitCode
                Stdout = [string]::new($Capture.OutputBuffer, 0, $Capture.Output.Result)
                Stderr = [string]::new($Capture.ErrorBuffer, 0, $Capture.ErrorOutput.Result)
                HiddenIndexEntries = $hiddenIndexEntries
                TimedOut = $false
            }
        }
        return [pscustomobject]@{ ExitCode = -2; Stdout = ''; Stderr = 'Native command exceeded its deadline.'; TimedOut = $true }
    } catch {
        return [pscustomobject]@{ ExitCode = -1; Stdout = ''; Stderr = 'Native command output could not be read.'; TimedOut = $false }
    } finally {
        Close-PcaiToolingProcess -Process $process
    }
}

function Invoke-PcaiToolingCommand {
    <# Runs a native command with an output limit and a deadline. Reports nonzero exits. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$FilePath, [string[]]$ArgumentList = @(), [ValidateRange(1, 900)][int]$TimeoutSeconds = 30, [string]$WorkingDirectory, [string[]]$UnsetEnvironment = @(), [hashtable]$Environment = @{}, [switch]$ScanGitIndex)
    $psi = [Diagnostics.ProcessStartInfo]::new($FilePath)
    foreach ($a in $ArgumentList) { $psi.ArgumentList.Add($a) }
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.RedirectStandardInput = $true
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.Environment['GIT_TERMINAL_PROMPT'] = '0'
    # Read-only inspection must not refresh .git/index (git status otherwise rewrites stat data and
    # takes index.lock, even in -DryRun, and can collide with an interactive git command).
    $psi.Environment['GIT_OPTIONAL_LOCKS'] = '0'
    if ([IO.Path]::GetFileNameWithoutExtension($FilePath) -ieq 'git') {
        # A hook or another Git process can export values that override -C.
        $UnsetEnvironment += @('GIT_DIR', 'GIT_COMMON_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE', 'GIT_NAMESPACE',
            'GIT_OBJECT_DIRECTORY', 'GIT_ALTERNATE_OBJECT_DIRECTORIES', 'GIT_PREFIX', 'GIT_SHALLOW_FILE',
            'GIT_CONFIG', 'GIT_CONFIG_COUNT', 'GIT_CONFIG_PARAMETERS', 'GIT_REPLACE_REF_BASE')
        $psi.Environment['GIT_NO_REPLACE_OBJECTS'] = '1'
    }
    foreach ($name in $UnsetEnvironment) { [void]$psi.Environment.Remove($name) }
    foreach ($name in $Environment.Keys) { $psi.Environment[$name] = [string]$Environment[$name] }
    $psi.Environment['GCM_INTERACTIVE'] = 'never'
    if ($WorkingDirectory) { $psi.WorkingDirectory = $WorkingDirectory }
    $sw = [Diagnostics.Stopwatch]::StartNew()
    try { $capture = Start-PcaiToolingProcessCapture -StartInfo $psi -ScanGitIndex:$ScanGitIndex } catch {
        return [pscustomobject]@{ ExitCode = -1; Stdout = ''; Stderr = $_.Exception.Message; TimedOut = $false; Seconds = 0 }
    }
    $remaining = [int][math]::Max(0, $TimeoutSeconds * 1000 - $sw.ElapsedMilliseconds)
    $result = Receive-PcaiToolingProcess -Capture $capture -Milliseconds $remaining
    $result | Add-Member -NotePropertyName Seconds -NotePropertyValue ([math]::Round($sw.Elapsed.TotalSeconds, 2)) -PassThru
}

function Read-PcaiToolingConfig {
    [CmdletBinding()]
    param([string]$Path)
    $codedev = if ($IsWindows) { 'C:\codedev' } else { Join-Path $HOME 'codedev' }
    $roots = @($codedev)
    if ($IsLinux) { $roots += @("/srv/workspaces/$env:USER/repos", (Join-Path $HOME 'repos')) }
    $config = [ordered]@{
        repoNames            = @('dtm-claude', 'dtm-codex', 'PC-AI', 'google-access', 'agent-hub')
        repoRoots            = $roots
        repoPaths            = @((Join-Path $HOME '.claude'), (Join-Path $HOME '.codex'))
        repoReportOnlyPaths  = @()
        tools                = if ($IsWindows) { @('agent-bus', 'pcai-tb', 'git', 'gh', 'rg', 'uv', 'rclone', 'pwsh', 'sccache', 'ssh') } else { @('agent-bus', 'pcai-tb', 'git', 'gh', 'rg', 'uv', 'pwsh', 'ssh') }
        profileLoadBudgetSec = 5
        busEnabled           = $true
        busThread            = 'machine-hygiene'
        homeRoot             = $HOME
        homeLooseAllow       = @()
        homeLooseThreshold   = 10
        homeLooseGraceHours  = 24
        agentsDocsDir        = (Join-Path $HOME '.agents')
        agentsDocsRepo       = 'dtm-claude'
    }
    if ($Path -and (Test-Path -LiteralPath $Path)) {
        $raw = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json -AsHashtable
        foreach ($key in @($raw.Keys)) {
            if (-not $config.Contains($key)) { throw "Unknown tooling-health configuration key '$key' in $Path" }
            $config[$key] = $raw[$key]
        }
    }
    foreach ($entry in @($config.repoReportOnlyPaths)) {
        if ($entry -isnot [string] -or -not [IO.Path]::IsPathFullyQualified($entry)) {
            throw 'repoReportOnlyPaths entries must be absolute checkout paths.'
        }
    }
    return [pscustomobject]$config
}

function Get-PcaiProfileChain {
    [CmdletBinding()]
    param()
    $paths = [Collections.Generic.List[string]]::new()
    # $PROFILE.CurrentUserCurrentHost: the shim pwsh actually loads (OneDrive Documents when
    # Known Folder Move is on). The other Documents copy is reported but optional.
    $active = $PROFILE.CurrentUserCurrentHost
    if ($active) { $paths.Add($active) }
    if ($IsWindows) {
        $docs = [Environment]::GetFolderPath('MyDocuments')
        foreach ($p in @((Join-Path $docs 'PowerShell\Microsoft.PowerShell_profile.ps1'), (Join-Path $HOME 'Documents\PowerShell\Microsoft.PowerShell_profile.ps1'),
                (Join-Path $HOME 'OneDrive\Documents\PowerShell\Microsoft.PowerShell_profile.ps1'))) { if ($p -notin $paths) { $paths.Add($p) } }
    }
    $private = Join-Path $HOME '.config/powershell/Microsoft.PowerShell_profile.ps1'
    if ($private -ne $active) { $paths.Add($private) }
    return , @(foreach ($p in $paths) {
            $exists = Test-Path -LiteralPath $p -PathType Leaf
            $errors = $null
            if ($exists) { $tokens = $null; [void][Management.Automation.Language.Parser]::ParseFile($p, [ref]$tokens, [ref]$errors) }
            [pscustomobject]@{
                Path        = $p
                Exists      = $exists
                ParseErrors = if ($exists) { @($errors).Count } else { $null }
                Sha256      = if ($exists) { (Get-FileHash -LiteralPath $p).Hash.ToLowerInvariant() } else { $null }
                Role        = if ($p -like '*.config*') { 'private' } else { 'shim' }
                Required    = ($p -eq $active) -or ($p -like '*.config*')
            }
        })
}

function Measure-PcaiProfileLoad {
    <#
    .SYNOPSIS
    Starts a child pwsh that loads the profile chain and exits; returns seconds and outcome.
    .DESCRIPTION
    A profile fails when loading it throws or writes an error to the error stream, which is what a
    person sees at startup. $Error is no evidence: `Get-Variable X -ErrorAction SilentlyContinue`
    (an existence check) still appends an ErrorRecord to it, and a healthy profile can leave a
    dozen. So the child starts with -NoProfile, dot-sources each profile file in the order pwsh
    does, and counts only what that load threw or wrote to the error stream. Exit 3 means a profile
    failed; FirstError names it.
    .PARAMETER ProfilePath
    Profile files to load instead of the four $PROFILE locations. For tests.
    #>
    [CmdletBinding()]
    param([int]$TimeoutSeconds = 60, [string[]]$ProfilePath)
    $pwsh = Join-Path $PSHOME $(if ($IsWindows) { 'pwsh.exe' } else { 'pwsh' })
    $probe = @'
$ErrorActionPreference = 'Continue'
$pcaiRaw = $env:PCAI_TOOLING_PROFILE_PATHS
$pcaiPaths = if ($pcaiRaw) { $pcaiRaw -split "`n" } else { @($PROFILE.AllUsersAllHosts, $PROFILE.AllUsersCurrentHost, $PROFILE.CurrentUserAllHosts, $PROFILE.CurrentUserCurrentHost) }
$pcaiBad = 0
foreach ($pcaiFile in $pcaiPaths) {
    if (-not $pcaiFile -or -not (Test-Path -LiteralPath $pcaiFile -PathType Leaf)) { continue }
    try { $pcaiOut = . $pcaiFile 2>&1 } catch { [Console]::Error.WriteLine('profile error: ' + $_.ToString()); $pcaiBad = 3; continue }
    foreach ($pcaiItem in @($pcaiOut)) {
        if ($pcaiItem -is [Management.Automation.ErrorRecord]) { [Console]::Error.WriteLine('profile error: ' + $pcaiItem.ToString()); $pcaiBad = 3 }
    }
}
exit $pcaiBad
'@
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($probe))
    # The profile shim returns early for SSH command sessions (it keeps ssh transfers clean), so a
    # probe started from an SSH session would never load the private profile. Clear the SSH
    # variables for the child so it loads the full chain, as a local terminal does.
    $unset = @('SSH_CONNECTION', 'SSH_CLIENT', 'SSH_TTY')
    $environment = @{}
    if ($ProfilePath) { $environment['PCAI_TOOLING_PROFILE_PATHS'] = ($ProfilePath -join "`n") } else { $unset += 'PCAI_TOOLING_PROFILE_PATHS' }
    $r = Invoke-PcaiToolingCommand -FilePath $pwsh -ArgumentList @('-NoLogo', '-NoProfile', '-EncodedCommand', $encoded) -TimeoutSeconds $TimeoutSeconds `
        -UnsetEnvironment $unset -Environment $environment
    $firstErr = (@($r.Stderr -split "`n" | Where-Object { $_.Trim() }) | Select-Object -First 1)
    return [pscustomobject]@{ Seconds = $r.Seconds; ExitCode = $r.ExitCode; TimedOut = $r.TimedOut; FirstError = $firstErr }
}

function Test-PcaiHelpOutcome {
    <#
    .SYNOPSIS
    Decides whether what a tool printed for --help (its first few lines) shows a working tool. Pure function.
    .DESCRIPTION
    Printing something is not proof of health: a missing shared library or a shim traceback prints
    a line too. A failure diagnostic is never healthy. Otherwise exit 0 is healthy, and a nonzero
    exit is accepted only when the line reads as a usage or help message, because some tools
    (several Windows CLIs and wrappers) exit 1 or 2 from --help.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Line, $ExitCode)
    $diagnostic = '(?i)error while loading shared libraries|cannot open shared object|traceback \(most recent|unhandled exception|the code execution cannot proceed|is not recognized as|no such file or directory|exec format error|bad cpu type|cannot execute|permission denied'
    if ($Line -match $diagnostic) { return $false }
    if ($ExitCode -eq 0) { return $true }
    return ($Line -match '(?i)\b(usage|options|commands|synopsis|help)\b')
}

function Test-PcaiToolShim {    <#
    .SYNOPSIS
    Resolves each tool on PATH, runs every `--help` concurrently, and reports shadowing copies.
    .DESCRIPTION
    LEARNED_RULES 30: ~/bin and ~/.local/bin shadow system commands at different versions, and a
    proxied --version can name another product. A tool is identified by its resolved path, its
    --help banner and, for shadowing copies, by size and SHA-256.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string[]]$Name, [int]$TimeoutSeconds = 10, [switch]$ResolveOnly)
    $entries = foreach ($n in $Name) {
        $all = @(Get-Command $n -CommandType Application -All -ErrorAction SilentlyContinue | ForEach-Object Source | Select-Object -Unique)
        $capture = $null
        # gh, rclone and pwsh each take 1.5-2 s to print --help on dtm-p1gen9, so -Quick only resolves.
        if ($all -and -not $ResolveOnly) {
            $psi = [Diagnostics.ProcessStartInfo]::new($all[0])
            $psi.ArgumentList.Add('--help')
            $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true; $psi.RedirectStandardInput = $true
            $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
            try { $capture = Start-PcaiToolingProcessCapture -StartInfo $psi } catch { $capture = $null }
        }
        [pscustomobject]@{ Name = $n; All = $all; Capture = $capture; Result = $null }
    }
    $clock = [Diagnostics.Stopwatch]::StartNew()
    # Reap all probes before inspecting or hashing tool paths, which may change concurrently.
    try {
        foreach ($e in $entries) {
            if (-not $e.Capture) { continue }
            $left = [int][math]::Max(0, $TimeoutSeconds * 1000 - $clock.ElapsedMilliseconds)
            $capture = $e.Capture
            $e.Capture = $null
            $e.Result = Receive-PcaiToolingProcess -Capture $capture -Milliseconds $left
        }
    } finally {
        foreach ($e in $entries) {
            if ($e.Capture) { Close-PcaiToolingProcess -Process $e.Capture.Process }
        }
    }
    $hashOf = { param($p) (Get-FileHash -LiteralPath $p).Hash.Substring(0, 12).ToLowerInvariant() }
    return , @(foreach ($e in $entries) {
            if (-not $e.All) { [pscustomobject]@{ Name = $e.Name; Path = $null; Hash = $null; Ok = $false; Help = 'not found on PATH'; Shadowed = @() }; continue }
            $line = $null; $exitCode = $null; $sample = $null
            if ($e.Result -and -not $e.Result.TimedOut) {
                # Classify on the first few lines: ssh prints an option complaint before its usage line.
                $lines = @(($e.Result.Stdout + "`n" + $e.Result.Stderr) -split "`n" | Where-Object { $_.Trim() } | Select-Object -First 6)
                $line = $lines | Select-Object -First 1
                $sample = $lines -join "`n"
                $exitCode = $e.Result.ExitCode
            }
            $first = $e.All[0]
            $firstItem = Get-Item -LiteralPath $first
            # Hash only when a shadowing copy has the same size; a size difference already proves
            # a different binary, and hashing every large tool would cost seconds.
            $firstHash = $null
            $shadowed = @($e.All | Select-Object -Skip 1 | Select-Object -First 4 | ForEach-Object {
                    $i = Get-Item -LiteralPath $_
                    $same = $false
                    if ($i.Length -eq $firstItem.Length) {
                        if (-not $firstHash) { $firstHash = & $hashOf $first }
                        $same = (& $hashOf $_) -eq $firstHash
                    }
                    [pscustomobject]@{ Path = $_; Length = $i.Length; SameAsFirst = $same }
                })
            [pscustomobject]@{
                Name = $e.Name; Path = $first; Length = $firstItem.Length; ExitCode = $exitCode
                Ok = [bool]($ResolveOnly -or ($line -and (Test-PcaiHelpOutcome -Line $sample -ExitCode $exitCode)))
                Help = if ($line) { $line.Trim().Substring(0, [math]::Min(100, $line.Trim().Length)) } elseif ($ResolveOnly) { 'resolved (quick: --help not run)' } else { 'no --help output within the deadline' }
                Shadowed = $shadowed
            }
        })
}

function Get-PcaiRemoteSlug {
    [CmdletBinding()]
    param([string]$Url)
    if ($Url -match 'github\.com[:/](?<o>[^/]+)/(?<r>[^/]+?)(\.git)?/?$') { return "$($Matches.o)/$($Matches.r)" }
    return $null
}

function Get-PcaiGitOriginUrl {
    <# The url of [remote "origin"] in a git config file's text. Pure function. #>
    [CmdletBinding()]
    param([AllowEmptyString()][string]$ConfigText)
    $inOrigin = $false
    foreach ($line in ($ConfigText -split "`r?`n")) {
        $t = $line.Trim()
        if ($t -match '^\[(.+)\]$') { $inOrigin = $Matches[1] -match '^remote\s+"origin"$'; continue }
        if ($inOrigin -and $t -match '^url\s*=\s*(?<u>.+)$') { return $Matches.u.Trim() }
    }
    return $null
}

function Invoke-PcaiParallel {
    <# Runs a script block per item in parallel runspaces with this file's functions loaded. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][object[]]$Item, [Parameter(Mandatory)][scriptblock]$Body, [int]$Throttle = 8, [hashtable]$Argument = @{})
    $functionNames = @(
        'Close-PcaiToolingProcess'
        'Start-PcaiToolingProcessCapture'
        'Receive-PcaiToolingProcess'
        'Invoke-PcaiToolingCommand'
        'Resolve-PcaiCheckoutPath'
        'Test-PcaiRepoTopLevel'
        'Test-PcaiRepoOperation'
        'Test-PcaiRepoPublishedDefault'
        'Get-PcaiRepoState'
    )
    $prelude = ($functionNames | ForEach-Object { "function $_ {`n$((Get-Item "function:$_").Definition)`n}" }) -join "`n"
    $outputLimit = $script:PcaiToolingOutputLimit
    $bodyText = $Body.ToString()
    return , @($Item | ForEach-Object -ThrottleLimit $Throttle -Parallel {
            Set-StrictMode -Version Latest
            $ErrorActionPreference = 'Stop'
            $script:PcaiToolingOutputLimit = $using:outputLimit
            . ([scriptblock]::Create($using:prelude))
            $arg = $using:Argument
            & ([scriptblock]::Create($using:bodyText)) $_ $arg
        })
}

function Find-PcaiToolingRepo {
    <# Primary checkouts (a .git directory, not a linked worktree) whose origin names a watched repo. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)]$Config)
    $candidates = [Collections.Generic.List[string]]::new()
    foreach ($p in @($Config.repoPaths)) { if ($p) { $candidates.Add($p) } }
    foreach ($root in @($Config.repoRoots)) {
        if ($root -and (Test-Path -LiteralPath $root)) { foreach ($d in @(Get-ChildItem -LiteralPath $root -Directory -ErrorAction SilentlyContinue)) { $candidates.Add($d.FullName) } }
    }
    $found = [Collections.Generic.List[object]]::new()
    foreach ($c in ($candidates | Select-Object -Unique)) {
        $configPath = Join-Path $c '.git/config'
        if (-not (Test-Path -LiteralPath $configPath -PathType Leaf)) { continue }
        # Reading the config file directly keeps discovery fast over a large code root (one git
        # process per directory took 14 s on dtm-p1gen9).
        $slug = Get-PcaiRemoteSlug -Url (Get-PcaiGitOriginUrl -ConfigText (Get-Content -LiteralPath $configPath -Raw))
        if (-not $slug) { continue }
        $name = ($slug -split '/')[1]
        if ($name -in @($Config.repoNames)) { $found.Add([pscustomobject]@{ Path = (Resolve-PcaiCheckoutPath -Path $c); Slug = $slug; Name = $name }) }
    }
    # A checkout reached through a directory link, including one above the checkout root, is the
    # same repository. Reported twice it was fetched from two runspaces at once (ref lock failure,
    # FetchFailed) and fast-forwarded from one path while the other saw "HEAD moved" (Changed).
    $comparer = if ($IsWindows) { [StringComparer]::OrdinalIgnoreCase } else { [StringComparer]::Ordinal }
    $seen = [Collections.Generic.HashSet[string]]::new($comparer)
    $unique = [Collections.Generic.List[object]]::new()
    foreach ($entry in $found) { if ($seen.Add($entry.Path)) { $unique.Add($entry) } }
    return , $unique.ToArray()
}

function Resolve-PcaiCheckoutPath {
    <# Canonicalizes directory links on the checkout and its parents. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Path)
    $full = [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetFullPath($Path))
    try {
        for ($ancestor = [IO.DirectoryInfo]::new($full); $ancestor; $ancestor = $ancestor.Parent) {
            $target = $ancestor.ResolveLinkTarget($true)
            if ($target) {
                $suffix = [IO.Path]::GetRelativePath($ancestor.FullName, $full)
                $physicalParent = Resolve-PcaiCheckoutPath -Path $target.FullName
                return [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetFullPath($suffix, $physicalParent))
            }
        }
    } catch { Write-Verbose "link resolution failed for ${full}: $_" }
    return $full
}

function Get-PcaiRepoAction {
    <#
    .SYNOPSIS
    Decides whether a checkout may be fast-forwarded. Pure function.
    .DESCRIPTION
    Fast-forward only a clean checkout on its default branch that is strictly behind its
    remote. Anything else is reported for its owner; this check never resets, rebases,
    stashes or deletes.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)]$State, [switch]$ReportOnly)
    if (-not $State.FetchOk) { return 'FetchFailed' }
    if ($State.PSObject.Properties['InspectOk'] -and -not $State.InspectOk) { return 'InspectFailed' }
    if ($State.Busy) { return 'Busy' }
    if (-not $State.Branch) { return 'Detached' }
    if ($State.Branch -cne $State.DefaultBranch) { return 'OffDefault' }
    if ($State.TrackedChanges -gt 0) { return 'Dirty' }
    if ($State.PSObject.Properties['Untracked'] -and $State.Untracked -gt 0) { return 'Untracked' }
    if ($State.PSObject.Properties['HiddenChanges'] -and $State.HiddenChanges) { return 'HiddenChanges' }
    if ($State.PSObject.Properties['HasStash'] -and $State.HasStash) { return 'Stashed' }
    if ($State.Ahead -gt 0 -and $State.Behind -gt 0) { return 'Diverged' }
    if ($State.Ahead -gt 0) { return 'Ahead' }
    if ($State.Behind -gt 0) {
        if ($ReportOnly) { return 'ReportOnly' }
        return 'FastForward'
    }
    return 'UpToDate'
}

function Test-PcaiRepoOperation {
    param([Parameter(Mandatory)][string]$GitDir)
    foreach ($operation in @('MERGE_HEAD', 'rebase-merge', 'rebase-apply', 'CHERRY_PICK_HEAD', 'REVERT_HEAD', 'BISECT_START', 'sequencer', 'index.lock')) {
        if (Test-Path -LiteralPath (Join-Path $GitDir $operation) -ErrorAction Stop) { return $true }
    }
    return $false
}

function Test-PcaiRepoTopLevel {
    param([Parameter(Mandatory)][string]$Path, [AllowEmptyString()][string]$Observed)
    if (-not $Observed -or -not [IO.Path]::IsPathFullyQualified($Observed)) { return $false }
    $comparison = if ($IsWindows) { [StringComparison]::OrdinalIgnoreCase } else { [StringComparison]::Ordinal }
    return [string]::Equals((Resolve-PcaiCheckoutPath -Path $Path), (Resolve-PcaiCheckoutPath -Path $Observed), $comparison)
}

function Test-PcaiRepoPublishedDefault {
    param([Parameter(Mandatory)]$Remote, [string]$Branch, [string]$Target)
    if ($Remote.ExitCode -ne 0 -or -not $Branch -or -not $Target) { return $false }
    $advertised = @($Remote.Stdout.TrimEnd() -split '\r?\n')
    return $advertised.Count -eq 2 -and $advertised -ccontains "ref: refs/heads/$Branch`tHEAD" -and
        $advertised -ccontains "$Target`tHEAD"
}

function Get-PcaiRepoState {
    [CmdletBinding()]
    param([Parameter(Mandatory)]$Repo, [switch]$NoFetch)
    $git = { param([string[]]$a, [int]$t = 30, [switch]$ScanGitIndex) Invoke-PcaiToolingCommand -FilePath 'git' -ArgumentList (@('-C', $Repo.Path) + $a) -TimeoutSeconds $t -ScanGitIndex:$ScanGitIndex }
    # An unsuccessful or mismatched inspection never authorizes a write.
    $failed = [Collections.Generic.List[string]]::new()
    $run = { param([string[]]$a) $r = & $git $a; if ($r.ExitCode -ne 0) { $failed.Add("git $($a[0]) exit $($r.ExitCode)") }; $r }
    $top = & $run @('rev-parse', '--show-toplevel')
    $checkoutMatches = $top.ExitCode -eq 0 -and (Test-PcaiRepoTopLevel -Path $Repo.Path -Observed $top.Stdout.Trim())
    if (-not $checkoutMatches) { $failed.Add('git checkout root does not match the enrolled path') }
    $fetchOk = $true; $fetchNote = 'skipped'; $refFreshness = 'Cached'
    if (-not $NoFetch -and $checkoutMatches) {
        $f = & $git @('fetch', '--prune', '--quiet', 'origin') 120
        $fetchOk = $f.ExitCode -eq 0
        $fetchNote = if ($fetchOk) { 'ok' } else { ($f.Stderr.Trim() -split "`n")[0] }
        $refFreshness = if ($fetchOk) { 'Fetched' } else { 'FetchFailed' }
    }
    $def = (& $git @('symbolic-ref', '--quiet', '--short', 'refs/remotes/origin/HEAD')).Stdout.Trim() -replace '^origin/', ''
    if (-not $def) { $def = if ((& $git @('rev-parse', '--verify', '--quiet', 'refs/remotes/origin/main')).ExitCode -eq 0) { 'main' } else { 'master' } }
    # Every inspection that feeds the fast-forward decision must succeed: an empty stdout from a
    # failed or timed-out git call would otherwise read as "clean" or "up to date".
    $branch = (& $run @('branch', '--show-current')).Stdout.Trim()
    $head = (& $run @('rev-parse', 'HEAD')).Stdout.Trim()
    $target = (& $run @('rev-parse', "refs/remotes/origin/$def")).Stdout.Trim()
    if ($refFreshness -eq 'Fetched') {
        $upstream = & $git @('ls-remote', '--symref', '--exit-code', 'origin', 'HEAD')
        if (-not (Test-PcaiRepoPublishedDefault -Remote $upstream -Branch $def -Target $target)) {
            $refFreshness = 'Unverified'
            $failed.Add('published default branch or tip could not be verified after fetch')
        }
    }
    $entries = @((& $run @('status', '--porcelain=v1', '--untracked-files=normal')).Stdout -split "`n" | Where-Object { $_.Trim() })
    $tracked = @($entries | Where-Object { -not $_.StartsWith('?? ') }).Count
    $untracked = $entries.Count - $tracked
    $index = & $git @('ls-files', '-v', '-z') -ScanGitIndex
    if ($index.ExitCode -ne 0) { $failed.Add("git ls-files exit $($index.ExitCode)") }
    $hiddenChanges = $index.ExitCode -eq 0 -and $index.HiddenIndexEntries
    $hasStash = [bool](& $run @('stash', 'list', '--max-count=1', '--format=%H')).Stdout.Trim()
    $ahead = 0; $behind = 0
    if ($head -cmatch '\A(?:[0-9a-f]{40}|[0-9a-f]{64})\z' -and $target -cmatch '\A(?:[0-9a-f]{40}|[0-9a-f]{64})\z') {
        $counts = (& $run @('rev-list', '--left-right', '--count', "$head...$target")).Stdout.Trim() -split '\s+'
        if ($counts.Count -ne 2 -or -not [int]::TryParse($counts[0], [ref]$ahead) -or -not [int]::TryParse($counts[1], [ref]$behind) -or $ahead -lt 0 -or $behind -lt 0) {
            $failed.Add('git rev-list returned invalid ahead/behind counts')
        }
    } else { $failed.Add('git rev-parse returned invalid commit IDs') }
    $gitDir = (& $run @('rev-parse', '--absolute-git-dir')).Stdout.Trim()
    $busy = $false
    if (-not $gitDir -or -not [IO.Path]::IsPathFullyQualified($gitDir)) {
        $failed.Add('git rev-parse returned no absolute git directory')
    } else {
        try { $busy = Test-PcaiRepoOperation -GitDir $gitDir }
        catch { $failed.Add('git operation state could not be read') }
    }

    $worktrees = [Collections.Generic.List[object]]::new()
    $current = $null
    foreach ($line in ((& $run @('worktree', 'list', '--porcelain')).Stdout -split "`n")) {
        if ($line -like 'worktree *') { if ($current) { $worktrees.Add([pscustomobject]$current) }; $current = [ordered]@{ Path = $line.Substring(9).Trim(); Branch = $null; Detached = $false; Locked = $false; Prunable = $false } }
        elseif ($line -like 'branch *' -and $current) { $current.Branch = $line.Substring(7).Trim() -replace '^refs/heads/', '' }
        elseif ($line -eq 'detached' -and $current) { $current.Detached = $true }
        elseif ($line -like 'locked*' -and $current) { $current.Locked = $true }
        elseif ($line -like 'prunable*' -and $current) { $current.Prunable = $true }
    }
    if ($current) { $worktrees.Add([pscustomobject]$current) }
    $merged = @((& $run @('branch', '--format=%(refname:lstrip=2)', '--merged', $target)).Stdout -split "`n" | ForEach-Object Trim | Where-Object { $_ })
    $gone = @((& $run @('for-each-ref', '--format=%(refname:lstrip=2)|%(upstream:track)', 'refs/heads')).Stdout -split "`n" |
            Where-Object { $_ -like '*|`[gone`]*' } | ForEach-Object { ($_ -split '\|')[0] })
    # `git branch --merged` reads only refs, so it cannot see uncommitted work. Each linked
    # worktree's own porcelain status decides whether it is safe to call merged or stale; a
    # failed status read is reported as unverified and never as removable.
    $linked = @($worktrees | Select-Object -Skip 1 | ForEach-Object {
            $dirty = $null
            if (-not $_.Prunable) {
                $wtStatus = Invoke-PcaiToolingCommand -FilePath 'git' -ArgumentList @('-C', $_.Path, 'status', '--porcelain=v1', '--untracked-files=normal') -TimeoutSeconds 30
                if ($wtStatus.ExitCode -eq 0) { $dirty = [bool]$wtStatus.Stdout.Trim() }
            }
            $why = @()
            if ($_.Prunable) { $why += 'prunable' }
            elseif ($null -eq $dirty) { $why += 'status unavailable' }
            elseif ($dirty) { $why += 'dirty (uncommitted work, not removable)' }
            else {
                if ($_.Branch -and $_.Branch -cin $merged) { $why += 'merged' }
                if ($_.Branch -and $_.Branch -cin $gone) { $why += 'upstream gone' }
                if ($_.Detached) { $why += 'detached' }
            }
            [pscustomobject]@{ Path = $_.Path; Branch = $_.Branch; Locked = $_.Locked; Prunable = $_.Prunable; Dirty = $dirty; NeedsAction = ([bool]$why -and $dirty -ne $true); Why = ($why -join ', ') }
        })
    # A branch checked out in a dirty or unverified linked worktree is in use, not stale.
    $inUse = @($linked | Where-Object { $_.Branch -and -not $_.Prunable -and $_.Dirty -ne $false } | ForEach-Object Branch)
    $staleBranches = @(@($merged + $gone) | Sort-Object -Unique -CaseSensitive | Where-Object { $_ -and $_ -cne $def -and $_ -cne $branch -and $_ -cnotin $inUse })
    return [pscustomobject]@{
        Path = $Repo.Path; Slug = $Repo.Slug; Name = $Repo.Name; DefaultBranch = $def; Branch = $branch; Head = $head; Target = $target
        TrackedChanges = $tracked; Untracked = $untracked; HiddenChanges = $hiddenChanges; HasStash = $hasStash; Ahead = $ahead; Behind = $behind; Busy = $busy
        FetchOk = $fetchOk; Fetch = $fetchNote; RefFreshness = $refFreshness; InspectOk = ($failed.Count -eq 0); InspectErrors = $failed.ToArray(); Worktrees = $linked; StaleBranches = $staleBranches
    }
}

function Test-PcaiRepoUnchanged {
    <#
    .SYNOPSIS
    Re-reads a checkout immediately before a fast-forward and confirms it still matches the
    sampled state: same branch, same HEAD, clean index and checkout, no operation in progress.
    `git merge --ff-only` only refuses a non-fast-forward; it does not check the branch.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)]$State)
    $git = { param([string[]]$a, [switch]$ScanGitIndex) Invoke-PcaiToolingCommand -FilePath 'git' -ArgumentList (@('-C', $State.Path) + $a) -TimeoutSeconds 30 -ScanGitIndex:$ScanGitIndex }
    if (-not $State.PSObject.Properties['DefaultBranch'] -or -not $State.PSObject.Properties['Target']) { return 'inspection failed' }
    $top = & $git @('rev-parse', '--show-toplevel')
    if ($top.ExitCode -ne 0 -or -not (Test-PcaiRepoTopLevel -Path $State.Path -Observed $top.Stdout.Trim())) { return 'inspection failed' }
    # A restricted fetch or a stale origin/HEAD can point at the wrong branch or tip.
    $upstream = & $git @('ls-remote', '--symref', '--exit-code', 'origin', 'HEAD')
    if (-not (Test-PcaiRepoPublishedDefault -Remote $upstream -Branch $State.DefaultBranch -Target $State.Target)) {
        return 'published default tip unavailable or changed'
    }
    $b = & $git @('branch', '--show-current')
    $h = & $git @('rev-parse', 'HEAD')
    $st = & $git @('status', '--porcelain=v1', '--untracked-files=normal')
    $index = & $git @('ls-files', '-v', '-z') -ScanGitIndex
    $stash = & $git @('stash', 'list', '--max-count=1', '--format=%H')
    $dir = & $git @('rev-parse', '--absolute-git-dir')
    if ($b.ExitCode -ne 0 -or $h.ExitCode -ne 0 -or $st.ExitCode -ne 0 -or $index.ExitCode -ne 0 -or $stash.ExitCode -ne 0 -or $dir.ExitCode -ne 0 -or
        -not [IO.Path]::IsPathFullyQualified($dir.Stdout.Trim())) { return 'inspection failed' }
    if ($b.Stdout.Trim() -cne $State.Branch) { return 'branch changed' }
    if ($h.Stdout.Trim() -ne $State.Head) { return 'HEAD moved' }
    if ($st.Stdout.Trim()) { return 'tracked or untracked changes appeared' }
    if ($index.HiddenIndexEntries) { return 'hidden index changes appeared' }
    if ($stash.Stdout.Trim()) { return 'stash appeared' }
    try { if (Test-PcaiRepoOperation -GitDir $dir.Stdout.Trim()) { return 'operation in progress' } }
    catch { return 'inspection failed' }
    return $null
}

function Get-PcaiOpenPullRequest {
    [CmdletBinding()]
    param([string[]]$Slug)
    $gh = Get-Command gh -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $gh) { return , @() }
    return , @(foreach ($s in ($Slug | Select-Object -Unique)) {
            $r = Invoke-PcaiToolingCommand -FilePath $gh.Source -ArgumentList @('pr', 'list', '--repo', $s, '--author', '@me', '--state', 'open', '--json', 'number,title,headRefName,isDraft,updatedAt', '--limit', '50') -TimeoutSeconds 30
            if ($r.ExitCode -ne 0) { [pscustomobject]@{ Repo = $s; Error = ($r.Stderr.Trim() -split "`n")[0]; Items = @() }; continue }
            [pscustomobject]@{ Repo = $s; Error = $null; Items = @($r.Stdout | ConvertFrom-Json) }
        })
}

function Invoke-PcaiFastForward {
    <#
    .SYNOPSIS
    Fast-forwards one checkout to the commit that was sampled, and reports any ref this run moved
    other than the sampled branch.
    .DESCRIPTION
    Revalidation and `git merge --ff-only` are separate commands, and merge advances whichever
    branch is checked out when it runs. If a person switches branch, or detaches HEAD, inside that
    window, the checks pass and that ref moves; they may even switch back afterwards. Git offers no
    way to pin the merge to a branch, so the merge leaves its own evidence instead: it runs with
    GIT_REFLOG_ACTION set to a nonce unique to this run and with core.logAllRefUpdates forced on, so
    every ref it moves gets a reflog entry carrying the nonce even where the repository disables
    reflogs. Afterwards one `git log -g --all` lists those entries, and the outcome is decided by
    what moved, not by what is checked out now:
      - only refs/heads/<sampled branch>: FastForwarded;
      - nothing: Changed (the merge was refused, or a no-op because the ref already held the target);
      - any other branch, or a detached HEAD: FastForwardMisapplied (severity warn), naming each
        ref, its tip before this run's merge and the command that undoes the move.
    Nothing is reset automatically: any reset acts on whatever is checked out when it runs, and the
    person who switched may switch again (codex reviews of PR 345 at f5f39c97 and 7c4e7735).
    Commits are only added to the advanced ref, never lost. Branch names compare case-sensitively,
    as Git does. -BeforeMerge and -AfterMerge run on either side of the merge so tests can open the
    window deterministically.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)]$State, [scriptblock]$BeforeMerge, [scriptblock]$AfterMerge)
    if (-not $State.PSObject.Properties['RefFreshness'] -or $State.RefFreshness -ne 'Fetched') {
        return [pscustomobject]@{ Action = 'StaleSample'; Note = 'fast-forward requires a successful fetch in this preflight' }
    }
    $nonce = "pcai-tooling-health fast-forward $([guid]::NewGuid().ToString('n'))"
    $git = { param([string[]]$a, [int]$t = 120, [hashtable]$e = @{}) Invoke-PcaiToolingCommand -FilePath 'git' -ArgumentList (@('-C', $State.Path) + $a) -TimeoutSeconds $t -Environment $e }
    $changedSince = Test-PcaiRepoUnchanged -State $State
    if ($changedSince) { return [pscustomobject]@{ Action = 'Changed'; Note = "not fast-forwarded: $changedSince since sampling" } }
    if ($BeforeMerge) { & $BeforeMerge }
    # Merge the exact commit that was sampled, not whatever the ref points at now. An ignored local
    # file that the target starts tracking is never overwritten: its contents were never committed,
    # so nothing could recover them (codex review of PR 345 at 57f35770).
    $m = & $git @('-c', 'core.logAllRefUpdates=true', 'merge', '--ff-only', '--no-overwrite-ignore', '--no-autostash', '--quiet', $State.Target) 120 @{ GIT_REFLOG_ACTION = $nonce }
    if ($AfterMerge) { & $AfterMerge }
    $log = & $git @('log', '--walk-reflogs', '--all', '-n', '500', '--format=%gD%x09%H%x09%gs') 60
    if ($log.ExitCode -ne 0) {
        return [pscustomobject]@{ Action = 'FastForwardMisapplied'; Note = "the reflog could not be read after the merge (exit $($log.ExitCode)), so what this run moved is unknown; check $($State.Branch) and the checked-out ref" }
    }
    # Each line: <ref>@{<n>} TAB <new value> TAB <subject>. Group by ref, newest first.
    $byRef = [Collections.Generic.Dictionary[string, Collections.Generic.List[object]]]::new([StringComparer]::Ordinal)
    foreach ($line in ($log.Stdout -split "`n")) {
        $parts = $line.TrimEnd("`r") -split "`t", 3
        if ($parts.Count -ne 3 -or $parts[0] -notmatch '^(?<ref>.+)@\{(?<n>\d+)\}$') { continue }
        $ref = $Matches.ref
        if (-not $byRef.ContainsKey($ref)) { $byRef[$ref] = [Collections.Generic.List[object]]::new() }
        $byRef[$ref].Add([pscustomobject]@{ N = [int]$Matches.n; Hash = $parts[1]; Subject = $parts[2] })
    }
    $moved = @(foreach ($ref in $byRef.Keys) {
            $list = @($byRef[$ref] | Sort-Object N)
            for ($k = 0; $k -lt $list.Count; $k++) {
                if ($list[$k].Subject.StartsWith($nonce)) {
                    $prev = $list | Where-Object N -eq ($list[$k].N + 1) | Select-Object -First 1
                    [pscustomobject]@{ Ref = $ref; Before = if ($prev) { $prev.Hash } else { $null }; After = $list[$k].Hash }
                    break
                }
            }
        })
    # A merge on an attached HEAD logs both HEAD and the branch; HEAD alone means it was detached.
    $branches = @($moved | Where-Object { $_.Ref -cne 'HEAD' })
    if ($branches.Count) { $moved = $branches }
    $sampled = "refs/heads/$($State.Branch)"
    if ($moved.Count -eq 0) {
        $branchNow = (& $git @('branch', '--show-current') 30).Stdout.Trim()
        if ($m.ExitCode -ne 0) {
            if ($branchNow -ceq $State.Branch) { return [pscustomobject]@{ Action = 'FastForwardFailed'; Note = ($m.Stderr.Trim() -split "`n")[0] } }
            return [pscustomobject]@{ Action = 'Changed'; Note = "checkout changed during fast-forward; the merge was refused and nothing moved" }
        }
        return [pscustomobject]@{ Action = 'Changed'; Note = 'the reflog recorded no ref movement for this run' }
    }
    if ($moved.Count -eq 1 -and $moved[0].Ref -ceq $sampled) {
        if ($m.ExitCode -eq 0 -and $moved[0].After -ceq $State.Target) { return [pscustomobject]@{ Action = 'FastForwarded'; Note = "behind $($State.Behind)" } }
        return [pscustomobject]@{ Action = 'FastForwardMisapplied'; Note = 'the sampled branch moved without a successful merge to the verified target; check the checkout and reflog' }
    }
    $short = { param([string]$x) if ($x) { $x.Substring(0, [Math]::Min(8, $x.Length)) } else { 'unknown' } }
    $q = "git -C `"$($State.Path)`""
    $notes = @(foreach ($mv in $moved) {
            $name = if ($mv.Ref -ceq 'HEAD') { 'a detached HEAD' } else { "branch '$($mv.Ref -replace '^refs/heads/', '')'" }
            $undo = if (-not $mv.Before) { 'its previous tip is not in the reflog' }
            elseif ($mv.Ref -ceq 'HEAD') { "while still detached there: $q reset --keep $($mv.Before)" }
            else { "if it is not checked out: $q update-ref $($mv.Ref) $($mv.Before) $($mv.After); if it is: $q reset --keep $($mv.Before)" }
            "$name advanced from $(& $short $mv.Before) to $(& $short $mv.After); to undo: $undo"
        })
    return [pscustomobject]@{ Action = 'FastForwardMisapplied'; Note = "this run's merge moved a ref other than $($State.Branch) and did not reset it automatically: $($notes -join ' | ')" }
}
$script:PcaiHomeLooseExtensions = @('.ps1', '.psm1', '.sh', '.py', '.bat', '.cmd', '.js', '.log', '.out', '.err', '.tmp', '.jsonl', '.patch', '.bundle', '.tar', '.tgz', '.gz', '.zst', '.zip')
# Instruction and tool-config files that legitimately live in the home folder.
$script:PcaiHomeLooseBuiltInAllow = @('AGENTS.md', 'CLAUDE.md', 'GEMINI.md', 'CODEX.md', 'RTK.md', 'rustfmt.toml', 'lefthook.yml', 'package.json', 'package-lock.json', 'FlexASIO.toml', 'profile.ps1')

function Get-PcaiHomeLooseFile {
    <#
    .SYNOPSIS
    Counts one-off files left directly in the home folder. Read only; one directory listing.
    .DESCRIPTION
    Agents left scripts, logs, bundles and archives at the top level of the home folder on every
    fleet host (2026-12-14: about 600 files across five hosts). A file is "loose" when it is
    directly in the home folder, is not a dotfile or a Windows profile file (NTUSER*), is not
    allowlisted, was last written more than GraceHours ago, and has a scratch-like extension or no
    extension and a name of at most three characters (mis-redirected shell output such as `2`,
    `x`, `nul`). Only names are returned. Nothing is read, moved or deleted.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$HomePath,
        [string[]]$Allow = @(),
        [ValidateRange(0, 8760)][double]$GraceHours = 24,
        [ValidateRange(0, 1000000)][int]$Threshold = 10
    )
    $allowed = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($name in @($script:PcaiHomeLooseBuiltInAllow) + @($Allow)) { if ($name) { [void]$allowed.Add($name) } }
    $extensions = [Collections.Generic.HashSet[string]]::new([string[]]$script:PcaiHomeLooseExtensions, [StringComparer]::OrdinalIgnoreCase)
    $now = [DateTime]::UtcNow
    $names = [Collections.Generic.List[string]]::new()
    $newest = $null
    $error_ = $null
    $checked = $false
    try {
        foreach ($file in [IO.DirectoryInfo]::new($HomePath).EnumerateFiles()) {
            $name = $file.Name
            if ($name.StartsWith('.') -or $name.StartsWith('ntuser', [StringComparison]::OrdinalIgnoreCase) -or $allowed.Contains($name)) { continue }
            $extension = $file.Extension
            if (-not ($extensions.Contains($extension) -or ($extension -eq '' -and $name.Length -le 3))) { continue }
            $age = ($now - $file.LastWriteTimeUtc).TotalHours
            if ($age -le $GraceHours) { continue }
            $names.Add($name)
            if ($null -eq $newest -or $age -lt $newest) { $newest = $age }
        }
        $checked = $true
    } catch {
        $error_ = $_.Exception.GetType().Name
    }
    $sorted = @($names | Sort-Object { $_.ToLowerInvariant() })
    return [pscustomobject]@{
        Checked        = $checked
        Path           = $HomePath
        Count          = $sorted.Count
        Threshold      = $Threshold
        GraceHours     = $GraceHours
        Samples        = @($sorted | Select-Object -First 20)
        NewestAgeHours = $(if ($null -ne $newest) { [math]::Round($newest, 1) } else { $null })
        Error          = $error_
    }
}

function Read-PcaiGitBlob {
    <# Reads one blob as raw bytes. Text decoding would corrupt non-ASCII documents before hashing. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$RepoPath, [Parameter(Mandatory)][string]$Spec, [ValidateRange(1, 120)][int]$TimeoutSeconds = 15)
    $psi = [Diagnostics.ProcessStartInfo]::new('git')
    foreach ($a in @('-C', $RepoPath, '--no-pager', 'cat-file', 'blob', $Spec)) { $psi.ArgumentList.Add($a) }
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.Environment['GIT_TERMINAL_PROMPT'] = '0'
    $psi.Environment['GIT_OPTIONAL_LOCKS'] = '0'
    foreach ($name in @('GIT_DIR', 'GIT_COMMON_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE', 'GIT_OBJECT_DIRECTORY', 'GIT_ALTERNATE_OBJECT_DIRECTORIES')) { [void]$psi.Environment.Remove($name) }
    $process = $null
    try {
        $process = [Diagnostics.Process]::Start($psi)
        $buffer = [IO.MemoryStream]::new()
        $copy = $process.StandardOutput.BaseStream.CopyToAsync($buffer)
        $errors = $process.StandardError.ReadToEndAsync()
        if (-not ($copy.Wait($TimeoutSeconds * 1000) -and $errors.Wait(1000) -and $process.WaitForExit(1000))) {
            try { $process.Kill($true) } catch { Write-Verbose "could not stop git: $_" }
            return $null
        }
        if ($process.ExitCode -ne 0) { return $null }
        return , $buffer.ToArray()
    } catch {
        return $null
    } finally {
        if ($process) { $process.Dispose() }
    }
}

function Get-PcaiLfNormalizedHash {
    <# SHA-256 of the bytes with CRLF folded to LF. Latin-1 maps bytes 1:1, so no byte is altered but the line endings. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][AllowEmptyCollection()][byte[]]$Bytes)
    $latin1 = [Text.Encoding]::Latin1
    $folded = $latin1.GetBytes($latin1.GetString($Bytes).Replace("`r`n", "`n"))
    return [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($folded)).ToLowerInvariant()
}

function Get-PcaiAgentsDocDrift {
    <#
    .SYNOPSIS
    Compares ~/.agents/*.md with the copies published in a checkout's docs/reference. Read only.
    .DESCRIPTION
    A copy that has a same-named file at <Ref>:<SourcePath> is SAME or DIFF by SHA-256 after CRLF
    folding. Symbolic links (QA_TOOLING.md and GIT_COMMIT_SAFETY.md point into git-guard) and
    files with no published counterpart are not compared. The ref is read as it stands: this
    function never fetches and never copies anything. A missing directory, checkout or ref is a
    skip with a reason, not a failure.
    #>
    [CmdletBinding()]
    param(
        [string]$AgentsDir,
        [string]$RepoPath,
        [string]$Ref = 'refs/remotes/origin/main',
        [string]$SourcePath = 'docs/reference'
    )
    $skip = {
        param([string]$Reason)
        [pscustomobject]@{ Checked = $false; Reason = "skipped: $Reason"; Repo = $RepoPath; Ref = $Ref; Files = @(); DiffCount = 0 }
    }
    if (-not $RepoPath) { return & $skip 'dtm-claude checkout not found' }
    if (-not $AgentsDir -or -not (Test-Path -LiteralPath $AgentsDir -PathType Container)) { return & $skip 'agents directory not found' }
    $listing = Invoke-PcaiToolingCommand -FilePath 'git' -TimeoutSeconds 15 -ArgumentList @('-C', $RepoPath, '-c', 'core.quotepath=off', 'ls-tree', '-z', '--name-only', $Ref, "$SourcePath/")
    if ($listing.ExitCode -ne 0) { return & $skip "$Ref not found in the checkout" }
    $published = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    foreach ($entry in ($listing.Stdout -split "`0")) { if ($entry.StartsWith("$SourcePath/")) { [void]$published.Add($entry.Substring($SourcePath.Length + 1)) } }
    $files = [Collections.Generic.List[object]]::new()
    foreach ($copy in @(Get-ChildItem -LiteralPath $AgentsDir -Filter '*.md' -File -Force | Sort-Object Name)) {
        if (($copy.Attributes -band [IO.FileAttributes]::ReparsePoint) -or -not $published.Contains($copy.Name)) { continue }
        $state = 'UNREADABLE'
        $source = Read-PcaiGitBlob -RepoPath $RepoPath -Spec "${Ref}:$SourcePath/$($copy.Name)"
        if ($null -ne $source) {
            try {
                $state = if ((Get-PcaiLfNormalizedHash -Bytes $source) -eq (Get-PcaiLfNormalizedHash -Bytes ([IO.File]::ReadAllBytes($copy.FullName)))) { 'SAME' } else { 'DIFF' }
            } catch { Write-Verbose "could not read $($copy.Name): $($_.Exception.GetType().Name)" }
        }
        $files.Add([pscustomobject]@{ Name = $copy.Name; State = $state })
    }
    return [pscustomobject]@{
        Checked = $true; Reason = $null; Repo = $RepoPath; Ref = $Ref; Files = $files.ToArray()
        DiffCount = @($files | Where-Object State -eq 'DIFF').Count
    }
}

# The machine PATH audit is these three files; Test-MachinePath.ps1 loads the other two from its own directory.
$script:MachinePathAuditFiles = @(
    'Tools/SystemScripts/Machine/Test-MachinePath.ps1'
    'Tools/SystemScripts/Machine/MachinePath.psm1'
    'Tools/SystemScripts/Machine/machine-path.policy.json'
)

function Export-PcaiMachinePathAudit {
    <#
    .SYNOPSIS
    Writes the machine PATH audit files at a ref of the PC-AI checkout into a directory and returns the script path.
    .DESCRIPTION
    The audit runs from the fetched default-branch ref, not from the working tree: on 2026-12-15 the PC-AI checkout
    this run finds was dirty or stashed and 9-31 commits behind on all four Windows hosts, so the working-tree copy
    lacked the PATH-SHRINK check and would have reported a clean PATH. git archive reads the ref without touching the
    checkout. Returns $null when the ref or a file is missing.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$RepoPath, [Parameter(Mandatory)][string]$Ref, [Parameter(Mandatory)][string]$Destination)
    $zip = Join-Path $Destination 'audit.zip'
    $r = Invoke-PcaiToolingCommand -FilePath 'git' -TimeoutSeconds 20 -ArgumentList (@('-C', $RepoPath, 'archive', '--format=zip', '-o', $zip, $Ref, '--') + $script:MachinePathAuditFiles)
    if ($r.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $zip -PathType Leaf)) { return $null }
    Expand-Archive -LiteralPath $zip -DestinationPath $Destination -Force
    $script = Join-Path $Destination $script:MachinePathAuditFiles[0]
    if (-not (Test-Path -LiteralPath $script -PathType Leaf)) { return $null }
    return $script
}

function Get-PcaiMachinePathAudit {
    <#
    .SYNOPSIS
    Runs the machine PATH audit at the PC-AI default-branch ref and returns its counts and Error findings. Read only.
    .DESCRIPTION
    Test-MachinePath.ps1 (docs/MACHINE_PATH_POLICY.md) runs in a child pwsh because it exits with its status
    (0 clean, 1 warnings, 2 errors). Installers and Windows updates can put back a machine PATH that makes
    sshd drop the user PATH (PATH-SHRINK, Win32-OpenSSH#2474), so the scheduled run repeats the audit; it
    never repairs. The files come from Export-PcaiMachinePathAudit into a temporary directory that is removed
    afterwards. A missing checkout or ref, a non-Windows host, a timeout or unreadable output is a skip with a
    reason, not a failure.
    #>
    [CmdletBinding()]
    param([string]$RepoPath, [string]$Ref = 'refs/remotes/origin/main', [bool]$OnWindows = $IsWindows, [ValidateRange(5, 300)][int]$TimeoutSeconds = 60)
    $skip = {
        param([string]$Reason)
        [pscustomobject]@{ Checked = $false; Reason = "skipped: $Reason"; Ref = $Ref; ExitCode = $null; Error = 0; Warn = 0; Errors = @() }
    }
    if (-not $OnWindows) { return & $skip 'the machine PATH audit is Windows only' }
    if (-not $RepoPath) { return & $skip 'PC-AI checkout not found' }
    $work = Join-Path ([IO.Path]::GetTempPath()) ('pcai-path-audit-' + [guid]::NewGuid().ToString('N').Substring(0, 12))
    $null = New-Item -ItemType Directory -Path $work -Force
    try {
        $script = Export-PcaiMachinePathAudit -RepoPath $RepoPath -Ref $Ref -Destination $work
        if (-not $script) { return & $skip "Test-MachinePath.ps1 not found at $Ref" }
        $pwsh = (Get-Process -Id $PID).Path
        $r = Invoke-PcaiToolingCommand -FilePath $pwsh -TimeoutSeconds $TimeoutSeconds -ArgumentList @('-NoLogo', '-NoProfile', '-NonInteractive', '-File', $script, '-Format', 'Json', '-NoHash')
        if ($r.TimedOut) { return & $skip "audit timed out after $TimeoutSeconds s" }
        try { $audit = $r.Stdout | ConvertFrom-Json -ErrorAction Stop } catch { $audit = $null }
        if (-not $audit -or -not $audit.PSObject.Properties['Counts']) { return & $skip "audit output unreadable (exit $($r.ExitCode))" }
        $errors = @($audit.Findings | Where-Object Severity -eq 'Error' | ForEach-Object { [pscustomobject]@{ Code = $_.Code; Scope = $_.Scope; Subject = $_.Subject } })
        return [pscustomobject]@{
            Checked = $true; Reason = $null; Ref = $Ref; ExitCode = $r.ExitCode; Error = [int]$audit.Counts.Error; Warn = [int]$audit.Counts.Warn; Errors = $errors
        }
    } finally {
        Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Get-PcaiToolingHealthExitCode {
    <#
    .SYNOPSIS
    Process exit code for a finished run: 0 ok, 2 warn (0 with -ExitZeroOnWarning), 1 fail/other.
    #>
    [CmdletBinding()]
    param([string]$Severity, [switch]$ExitZeroOnWarning)
    switch ($Severity) {
        'ok' { return 0 }
        'warn' {
            if ($ExitZeroOnWarning) { return 0 }
            return 2
        }
        default { return 1 }
    }
}

function Format-PcaiToolingSummary {    [CmdletBinding()]
    param([Parameter(Mandatory)]$Status)
    $p = $Status.profile
    $missing = @($p.Chain | Where-Object { $_.Required -and -not $_.Exists } | ForEach-Object Path)
    $profileText = if (@($p.Chain | Where-Object { $_.Exists -and $_.ParseErrors }).Count) { 'PARSE ERRORS' } else { 'parses' }
    if ($missing) { $profileText += " MISSING $($missing -join ', ')" }
    if ($p.Load) {
        $profileText += " load=$($p.Load.Seconds)s"
        if ($p.Load.ExitCode -ne 0) { $profileText += " exit=$($p.Load.ExitCode)" + $(if ($p.Load.FirstError) { " ($($p.Load.FirstError))" } else { '' }) }
    }
    if ($null -ne $p.ShimMatchesSource) { $profileText += " shim=$(if ($p.ShimMatchesSource) { 'matches PC-AI source' } else { 'DRIFT in ' + (@($p.ShimDrift) -join ', ') })" }
    $tools = @($Status.tools)
    $bad = @($tools | Where-Object { -not $_.Ok } | ForEach-Object Name)
    $shadow = @($tools | Where-Object { @($_.Shadowed | Where-Object { -not $_.SameAsFirst }).Count } | ForEach-Object Name)
    $repos = @($Status.repos)
    $ff = @($repos | Where-Object Action -eq 'FastForwarded' | ForEach-Object { "$($_.Name)" })
    $wouldFf = @($repos | Where-Object Action -eq 'FastForward' | ForEach-Object { "$($_.Name) (behind $($_.Behind))" })
    $off = @($repos | Where-Object Action -in @('OffDefault', 'Detached', 'Dirty', 'Untracked', 'HiddenChanges', 'Stashed', 'ReportOnly', 'Diverged', 'Ahead', 'Busy', 'FetchFailed', 'FastForwardFailed', 'StaleSample', 'Changed', 'InspectFailed', 'RolledBack', 'FastForwardMisapplied') | ForEach-Object { "$($_.Name)@$($_.Branch)($($_.Action))" })
    $wt = @($repos | ForEach-Object { @($_.Worktrees | Where-Object NeedsAction) }).Count
    $stale = @($repos | ForEach-Object { @($_.StaleBranches) }).Count
    $prs = @($Status.pullRequests | ForEach-Object { @($_.Items) }).Count
    $text = "TOOLING-HEALTH $($Status.host) [$($Status.trigger)] severity=$($Status.severity) profile: $profileText; tools ok $(@($tools | Where-Object Ok).Count)/$($tools.Count)"
    if ($bad) { $text += " (failing: $($bad -join ', '))" }
    if ($shadow) { $text += " (shadowed by a different binary: $($shadow -join ', '))" }
    $text += "; repos $($repos.Count): fast-forwarded [$($ff -join ', ')]"
    if ($wouldFf) { $text += ", would fast-forward [$($wouldFf -join ', ')]" }
    $text += ", needs owner [$($off -join ', ')]; worktrees needing action $wt; stale branches $stale; my open PRs $prs"
    $loose = $Status.PSObject.Properties['homeLoose']
    if ($loose -and $loose.Value -and $loose.Value.Count -gt 0) {
        $text += "; home loose files $($loose.Value.Count) (> $($loose.Value.Threshold))"
        if ($loose.Value.Count -gt $loose.Value.Threshold) { $text += ' - keep scratch scripts in a session scratch directory, not the home top level' }
    }
    $agents = $Status.PSObject.Properties['agentsDocs']
    if ($agents -and $agents.Value -and $agents.Value.DiffCount -gt 0) {
        $text += "; .agents doc drift [$(@($agents.Value.Files | Where-Object State -eq 'DIFF' | ForEach-Object Name) -join ', ')]"
    }
    $mp = $Status.PSObject.Properties['machinePath']
    if ($mp -and $mp.Value -and $mp.Value.Error -gt 0) {
        $text += "; machine PATH audit errors [$(@($mp.Value.Errors | ForEach-Object Code | Sort-Object -Unique) -join ', ')] - see docs/MACHINE_PATH_POLICY.md"
    } elseif ($mp -and $mp.Value -and -not $mp.Value.Checked -and $mp.Value.Reason -notin @('skipped: quick', 'skipped: the machine PATH audit is Windows only')) {
        # A skip on a full Windows pass means the audit did not run; say so rather than look like a clean PATH.
        $text += "; machine PATH audit $($mp.Value.Reason)"
    }
    if ($Status.quick) { $text += ' (quick: repositories not checked)' }
    return $text
}

function Invoke-PcaiToolingHealth {
    [CmdletBinding()]
    param([string]$RunTrigger = 'Manual', [string]$Root, [string]$Config, [ValidateRange(0, 300)][int]$MinInterval = 60,
        [switch]$IsQuick, [switch]$SkipFastForward, [switch]$SkipBus, [switch]$Notify, [switch]$IsDryRun)
    if (-not $Root) {
        $Root = if ($IsWindows) { Join-Path $env:LOCALAPPDATA 'PC-AI\tooling-health' } else { Join-Path $(if ($env:XDG_STATE_HOME) { $env:XDG_STATE_HOME } else { Join-Path $HOME '.local/state' }) 'pcai/tooling-health' }
    }
    if ($Config -and -not (Test-Path -LiteralPath $Config -PathType Leaf)) { throw "Tooling-health configuration file not found: $Config" }
    if (-not $Config) { $Config = Join-Path $Root 'config.json' }
    $cfg = Read-PcaiToolingConfig -Path $Config
    $hostName = Get-PcaiToolingHostName
    $debounceWait = 0
    if (-not $IsDryRun -and -not $IsQuick -and -not $SkipBus) {
        $null = New-Item -ItemType Directory -Force -Path $Root
        $lastRun = Join-Path $Root 'last-run.txt'
        # Trailing-edge debounce, as LinkHealth does: a run that starts inside the window waits out
        # the rest and then evaluates. Dropping it left status.json at the old evaluation after a
        # hand-started task (exit 0, output into a hidden window), which read as a stuck check.
        if ($RunTrigger -ne 'Manual' -and $MinInterval -gt 0 -and (Test-Path -LiteralPath $lastRun)) {
            $last = [DateTime]::MinValue
            if ([DateTime]::TryParse((Get-Content -LiteralPath $lastRun -Raw).Trim(), [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::RoundtripKind, [ref]$last)) {
                $wait = $MinInterval - ([DateTime]::UtcNow - $last.ToUniversalTime()).TotalSeconds
                if ($wait -gt 0) {
                    $debounceWait = [math]::Round([math]::Min($wait, $MinInterval), 2)
                    Start-Sleep -Milliseconds ([int][math]::Ceiling($debounceWait * 1000))
                }
            }
        }
        Set-Content -LiteralPath $lastRun -Value ([DateTime]::UtcNow.ToString('o')) -NoNewline
    }
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $chain = Get-PcaiProfileChain
    $found = Find-PcaiToolingRepo -Config $cfg
    # Loading the profile executes it, which a dry run must not do.
    $load = if ($IsQuick -or $IsDryRun) { $null } else { Measure-PcaiProfileLoad }
    $tools = Test-PcaiToolShim -Name @($cfg.tools) -ResolveOnly:$IsQuick
    # -Quick covers the profile chain and tool shims only, which stay under about 2 s; repository
    # checks need git and the network and run in the full (scheduled) pass.
    $pathComparer = if ($IsWindows) { [StringComparer]::OrdinalIgnoreCase } else { [StringComparer]::Ordinal }
    $reportOnlyPaths = [Collections.Generic.HashSet[string]]::new($pathComparer)
    foreach ($entry in @($cfg.repoReportOnlyPaths)) { [void]$reportOnlyPaths.Add((Resolve-PcaiCheckoutPath -Path $entry)) }
    $states = if ($IsQuick -or -not $found) { @() } else {
        Invoke-PcaiParallel -Item $found -Throttle 4 -Argument @{ NoFetch = [bool]$IsDryRun; ReportOnlyPaths = $reportOnlyPaths } -Body {
            param($repo, $a)
            Get-PcaiRepoState -Repo $repo -NoFetch:($a.NoFetch -or $a.ReportOnlyPaths.Contains($repo.Path))
        }
    }
    $repos = @(foreach ($state in @($states | Sort-Object Path)) {
            $action = Get-PcaiRepoAction -State $state -ReportOnly:($reportOnlyPaths.Contains($state.Path))
            $note = $null
            if ($action -eq 'FastForward' -and -not $SkipFastForward -and -not $IsDryRun) {
                $ff = Invoke-PcaiFastForward -State $state
                $action = $ff.Action
                $note = $ff.Note
            }
            $state | Add-Member -NotePropertyName Action -NotePropertyValue $action -PassThru | Add-Member -NotePropertyName Note -NotePropertyValue $note -PassThru
        })
    $prs = if ($IsQuick -or $IsDryRun) { @() } else { Get-PcaiOpenPullRequest -Slug @($found | ForEach-Object Slug) }

    # Compare the deployed shims with the PC-AI source after the fetch above, at the same default
    # branch the repository check resolved (origin/HEAD, else main, else master).
    $shimMatches = $null
    $shimDrift = @()
    $pcai = @($found | Where-Object Name -eq 'PC-AI') | Select-Object -First 1
    if ($pcai) {
        $pcaiState = @($repos | Where-Object Path -eq $pcai.Path) | Select-Object -First 1
        $ref = if ($pcaiState) { "refs/remotes/origin/$($pcaiState.DefaultBranch)" } else { 'refs/remotes/origin/HEAD' }
        $src = Invoke-PcaiToolingCommand -FilePath 'git' -ArgumentList @('-C', $pcai.Path, 'show', "${ref}:Config/PowerShell/Profile/Microsoft.PowerShell_profile.ps1") -TimeoutSeconds 10
        if ($src.ExitCode -ne 0 -and -not $pcaiState) {
            $src = Invoke-PcaiToolingCommand -FilePath 'git' -ArgumentList @('-C', $pcai.Path, 'show', 'refs/remotes/origin/main:Config/PowerShell/Profile/Microsoft.PowerShell_profile.ps1') -TimeoutSeconds 10
        }
        if ($src.ExitCode -eq 0) {
            $norm = { param([string]$t) ($t -replace "`r`n", "`n").TrimEnd() }
            $srcText = & $norm $src.Stdout
            $shims = @($chain | Where-Object { $_.Role -eq 'shim' -and $_.Exists })
            $shimDrift = @($shims | Where-Object { (& $norm (Get-Content -LiteralPath $_.Path -Raw)) -ne $srcText } | ForEach-Object Path)
            if ($shims) { $shimMatches = -not $shimDrift.Count }
        }
    }

    # Home-folder hygiene: one directory listing and a few local blob reads, so they also run under
    # -Quick and -DryRun. Report only.
    $homeLoose = Get-PcaiHomeLooseFile -HomePath $cfg.homeRoot -Allow @($cfg.homeLooseAllow) -GraceHours $cfg.homeLooseGraceHours -Threshold $cfg.homeLooseThreshold
    $agentsRepo = @($found | Where-Object Name -eq $cfg.agentsDocsRepo) | Select-Object -First 1
    $agentsDocs = Get-PcaiAgentsDocDrift -AgentsDir $cfg.agentsDocsDir -RepoPath $(if ($agentsRepo) { $agentsRepo.Path })
    # Machine PATH audit (report only, about 3 s): runs the audit at the PC-AI default-branch ref this run fetched, so a
    # dirty or stale working tree cannot hide a check that main already has. Skipped by -Quick to keep that pass short.
    $machinePath = if ($IsQuick) { [pscustomobject]@{ Checked = $false; Reason = 'skipped: quick'; Ref = $null; ExitCode = $null; Error = 0; Warn = 0; Errors = @() } } else {
        $auditRepo = if ($pcai) { $pcai.Path }
        $auditState = if ($pcai) { @($repos | Where-Object Path -eq $pcai.Path) | Select-Object -First 1 }
        $auditRef = if ($auditState -and $auditState.DefaultBranch) { "refs/remotes/origin/$($auditState.DefaultBranch)" } else { 'refs/remotes/origin/main' }
        Get-PcaiMachinePathAudit -RepoPath $auditRepo -Ref $auditRef
    }

    $severity = 'ok'
    if (@($chain | Where-Object { $_.Exists -and $_.ParseErrors }).Count -or @($tools | Where-Object { -not $_.Ok -and $_.Name -in @('git', 'pwsh') }).Count) { $severity = 'fail' }
    elseif (($load -and ($load.ExitCode -ne 0 -or $load.Seconds -gt $cfg.profileLoadBudgetSec)) -or $shimMatches -eq $false -or
        @($chain | Where-Object { $_.Required -and -not $_.Exists }).Count -or
        $homeLoose.Count -gt $homeLoose.Threshold -or $agentsDocs.DiffCount -gt 0 -or $machinePath.Error -gt 0 -or
        @($tools | Where-Object { -not $_.Ok }).Count -or @($repos | Where-Object Action -in @('FastForwardFailed', 'FetchFailed', 'InspectFailed', 'Diverged', 'RolledBack', 'FastForwardMisapplied')).Count) { $severity = 'warn' }

    $status = [ordered]@{
        schema = $script:PcaiToolingSchema; host = $hostName; evaluatedAtUtc = [DateTime]::UtcNow.ToString('o'); trigger = $RunTrigger
        quick = [bool]$IsQuick; dryRun = [bool]$IsDryRun; severity = $severity
        profile = [ordered]@{ Chain = $chain; ShimMatchesSource = $shimMatches; ShimDrift = $shimDrift; Load = $load }
        tools = $tools; repos = $repos; pullRequests = $prs; homeLoose = $homeLoose; agentsDocs = $agentsDocs; machinePath = $machinePath; elapsedSeconds = [math]::Round($sw.Elapsed.TotalSeconds, 2); debounceWaitSeconds = $debounceWait
    }
    $summary = Format-PcaiToolingSummary -Status ([pscustomobject]$status)
    $status.summary = $summary
    $facts = [ordered]@{
        sev = $severity; chain = @($chain | ForEach-Object { "$($_.Path)|$($_.Exists)|$($_.ParseErrors)" }); shim = $shimMatches
        tools = @($tools | ForEach-Object { "$($_.Name)|$($_.Path)|$($_.Ok)" })
        repos = @($repos | ForEach-Object { "$($_.Path)|$($_.Branch)|$($_.Action)|$(@($_.Worktrees | Where-Object NeedsAction).Count)|$(@($_.StaleBranches).Count)" })
        prs = @($prs | ForEach-Object { @($_.Items) | ForEach-Object number })
        # The bucket, not the count: a count that wobbles by one file must not repost the summary.
        homeLooseOver = [bool]($homeLoose.Count -gt $homeLoose.Threshold)
        agentsDocsDiff = @($agentsDocs.Files | Where-Object State -eq 'DIFF' | ForEach-Object Name)
        # Error codes only: the warning count moves with every installed tool and must not repost the summary.
        machinePathErrors = @($machinePath.Errors | ForEach-Object Code | Sort-Object -Unique)
        machinePathChecked = [bool]$machinePath.Checked
    }
    $status.fingerprint = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes(($facts | ConvertTo-Json -Compress -Depth 4)))).ToLowerInvariant()
    $status.bus = 'not posted'
    # A quick or no-bus run reports only: it must not overwrite the scheduled pass's status,
    # debounce stamp or notification fingerprint.
    if (-not $IsDryRun -and -not $IsQuick -and -not $SkipBus) {
        $fp = Join-Path $Root 'last-fingerprint.txt'
        $prev = if (Test-Path -LiteralPath $fp) { (Get-Content -LiteralPath $fp -Raw).Trim() } else { '' }
        $changed = $prev -ne $status.fingerprint
        if (($changed -or $Notify -or @($repos | Where-Object Action -eq 'FastForwarded').Count) -and $cfg.busEnabled) {
            $exe = if ($IsWindows) { 'agent-bus.exe' } else { 'agent-bus' }
            $bus = @((Get-Command agent-bus -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1 | ForEach-Object Source), (Join-Path $HOME "bin/$exe"), (Join-Path $HOME ".local/bin/$exe")) |
                Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -First 1
            if ($bus) {
                $r = Invoke-PcaiToolingCommand -FilePath $bus -TimeoutSeconds 30 -ArgumentList @('send', '--from-agent', "pcai-tooling-health-$hostName", '--to-agent', 'all', '--topic', 'status',
                    '--thread-id', $cfg.busThread, '--tag', 'repo:PC-AI', '--tag', "host:$hostName", '--body', $summary, '--encoding', 'compact')
                $status.bus = if ($r.ExitCode -eq 0) { 'posted' } else { "agent-bus exit $($r.ExitCode)" }
            } else { $status.bus = 'agent-bus not found' }
        } elseif (-not $changed) { $status.bus = 'unchanged' }
        $tmp = Join-Path $Root "status.json.tmp-$PID"
        [IO.File]::WriteAllText($tmp, ([pscustomobject]$status | ConvertTo-Json -Depth 8), [Text.UTF8Encoding]::new($false))
        Move-Item -LiteralPath $tmp -Destination (Join-Path $Root 'status.json') -Force
        if ($status.bus -in @('posted', 'unchanged') -or -not $cfg.busEnabled) { Set-Content -LiteralPath $fp -Value $status.fingerprint -NoNewline }
    }
    Write-Output $summary
    return [pscustomobject]$status
}

if ($MyInvocation.InvocationName -ne '.') {
    $unknown = @($RemainingArguments | Where-Object { $_ -ne '--help' })
    if ($unknown) { throw "Unknown arguments: $($unknown -join ' '). Use -h or --help." }
    if ($Help -or $RemainingArguments -contains '--help') { Get-Help $PSCommandPath -Detailed; return }
    $result = Invoke-PcaiToolingHealth -RunTrigger $Trigger -Root $StatusRoot -Config $ConfigPath -MinInterval $MinIntervalSeconds `
        -IsQuick:$Quick -SkipFastForward:$NoFastForward -SkipBus:$NoBus -Notify:$ForceNotify -IsDryRun:$DryRun
    $statusObject = @($result | Where-Object { $_ -isnot [string] }) | Select-Object -Last 1
    @($result | Where-Object { $_ -is [string] }) | ForEach-Object { Write-Host $_ }
    if ($PassThru -and $statusObject) { $statusObject }
    if (-not $statusObject) { exit 0 }
    exit (Get-PcaiToolingHealthExitCode -Severity $statusObject.severity -ExitZeroOnWarning:$ExitZeroOnWarning)
}
