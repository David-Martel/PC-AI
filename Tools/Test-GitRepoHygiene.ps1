#Requires -Version 7.0
<#
.SYNOPSIS
    Audit a Git checkout for backlog signals: stale worktrees, gone branches, orphaned config, and EOL drift.
.DESCRIPTION
    Read-only by default. Reports main-branch divergence, dirty/stash state, linked worktrees
    (merged/gone/dirty flags), local branches, orphaned `branch.<name>.*` sections in local
    `.git/config`, and `attr/text` index blobs with CRLF or mixed line endings.

    Pass `-PruneOrphanedConfig` (without `-DryRun`) to remove ONLY local `branch.<name>.*`
    config sections whose branch name exists in neither `refs/heads` nor `refs/remotes/origin`.
    No branches, worktrees, or stashes are deleted by this script.
.PARAMETER RepoRoot
    Path to the repository checkout to inspect. Defaults to the repo root containing this script.
.PARAMETER PruneOrphanedConfig
    Opt in to removing orphaned `branch.<name>.*` sections from local `.git/config`.
.PARAMETER DryRun
    Suppress all writes, even when `-PruneOrphanedConfig` is supplied. `--DryRun` is also accepted.
.PARAMETER PassThru
    Return the structured audit object.
.PARAMETER Help
    Display help text. `-h` and `--help` are also accepted.
.PARAMETER CliArgs
    Compatibility spellings for `--help` and `--DryRun`.
#>
[CmdletBinding()]
param(
    [Parameter()]
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),

    [Parameter()]
    [switch]$PruneOrphanedConfig,

    [Parameter()]
    [switch]$DryRun,

    [Parameter()]
    [switch]$PassThru,

    [Alias('h', '?')]
    [switch]$Help,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$CliArgs = @($CliArgs | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
if ($CliArgs -contains '--help') { $Help = $true }
if ($CliArgs -contains '--DryRun') { $DryRun = $true }
$unknownArgs = @($CliArgs | Where-Object { $_ -notin @('--help', '--DryRun') })
if ($unknownArgs.Count -gt 0) {
    throw "Unknown argument(s): $($unknownArgs -join ', ')"
}

if ($Help) {
    [regex]::Match((Get-Content -LiteralPath $PSCommandPath -Raw), '(?s)<#\s*(.*?)\s*#>').Groups[1].Value.Trim()
    exit 0
}

function Invoke-HygieneGit {
    param(
        [Parameter(Mandatory)]
        [string]$Root,
        [Parameter(Mandatory)]
        [string[]]$GitArgs,
        [switch]$AllowNonZero
    )

    $output = @(& git -C $Root @GitArgs)
    $exitCode = $LASTEXITCODE
    if (-not $AllowNonZero -and $exitCode -ne 0) {
        throw "git $($GitArgs -join ' ') failed with exit $exitCode"
    }
    return [PSCustomObject]@{
        Output   = $output
        ExitCode = $exitCode
    }
}

$resolvedRoot = (Resolve-Path -LiteralPath $RepoRoot -ErrorAction Stop).Path
$null = Invoke-HygieneGit -Root $resolvedRoot -GitArgs @('rev-parse', '--git-dir')

# Main branch status
$headSha = ((Invoke-HygieneGit -Root $resolvedRoot -GitArgs @('rev-parse', '--short', 'HEAD')).Output -join '').Trim()
$currentBranch = ((Invoke-HygieneGit -Root $resolvedRoot -GitArgs @('branch', '--show-current')).Output -join '').Trim()
$dirtyLines = @((Invoke-HygieneGit -Root $resolvedRoot -GitArgs @('status', '--porcelain')).Output | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
$stashLines = @((Invoke-HygieneGit -Root $resolvedRoot -GitArgs @('stash', 'list')).Output | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })

$upstreamRef = $null
$ahead = 0
$behind = 0
$upstreamQuery = Invoke-HygieneGit -Root $resolvedRoot -GitArgs @('rev-parse', '--abbrev-ref', '--symbolic-full-name', '@{u}') -AllowNonZero
if ($upstreamQuery.ExitCode -eq 0) {
    $upstreamRef = ($upstreamQuery.Output -join '').Trim()
    $lr = ((Invoke-HygieneGit -Root $resolvedRoot -GitArgs @('rev-list', '--left-right', '--count', "HEAD...$upstreamRef")).Output -join '').Trim()
    if ($lr -match '^(\d+)\s+(\d+)$') {
        $ahead = [int]$Matches[1]
        $behind = [int]$Matches[2]
    }
}

$defaultRef = $null
foreach ($candidate in @('origin/main', 'main', 'origin/master', 'master')) {
    if ((Invoke-HygieneGit -Root $resolvedRoot -GitArgs @('rev-parse', '--verify', '--quiet', $candidate) -AllowNonZero).ExitCode -eq 0) {
        $defaultRef = $candidate
        break
    }
}

# Local and remote branches (enumerate full refnames so colliding tag names cannot add a heads/ prefix)
$localRefs = @(
    (Invoke-HygieneGit -Root $resolvedRoot -GitArgs @('for-each-ref', '--format=%(refname)', 'refs/heads')).Output |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) } |
        ForEach-Object { $_ -replace '^refs/heads/', '' }
)
$remoteRefs = @(
    (Invoke-HygieneGit -Root $resolvedRoot -GitArgs @('for-each-ref', '--format=%(refname)', 'refs/remotes/origin')).Output |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) -and $_ -ne 'refs/remotes/origin/HEAD' } |
        ForEach-Object { $_ -replace '^refs/remotes/origin/', '' }
)

$branchDetails = [System.Collections.Generic.List[object]]::new()
$branchListRaw = (Invoke-HygieneGit -Root $resolvedRoot -GitArgs @('for-each-ref', '--format=%(refname)|%(upstream:short)|%(upstream:track)', 'refs/heads')).Output
foreach ($line in $branchListRaw) {
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    $parts = $line -split '\|', 3
    $bName = $parts[0] -replace '^refs/heads/', ''
    $bUpstream = if ($parts.Length -gt 1) { $parts[1] } else { '' }
    $bTrack = if ($parts.Length -gt 2) { $parts[2] } else { '' }
    $isMerged = $false
    if ($defaultRef -and $bName -ne ($defaultRef -replace '^origin/', '')) {
        $isMerged = (Invoke-HygieneGit -Root $resolvedRoot -GitArgs @('merge-base', '--is-ancestor', "refs/heads/$bName", $defaultRef) -AllowNonZero).ExitCode -eq 0
    }
    $branchDetails.Add([PSCustomObject]@{
        Name             = $bName
        Upstream         = $bUpstream
        UpstreamGone     = ($bTrack -match '\[gone\]')
        IsMergedIntoMain = $isMerged
    })
}

# Linked worktrees
$wtRaw = (Invoke-HygieneGit -Root $resolvedRoot -GitArgs @('worktree', 'list', '--porcelain')).Output
$worktrees = [System.Collections.Generic.List[object]]::new()
$wtPath = $null
$wtHead = $null
$wtBranch = $null
function Add-ParsedWorktree {
    param($RepoRootPath, $Path, $Head, $Branch, $DefaultRef, $BranchLookup)
    if ([string]::IsNullOrWhiteSpace($Path)) { return }
    $isDirty = $false
    if (Test-Path -LiteralPath $Path -PathType Container) {
        $st = Invoke-HygieneGit -Root $Path -GitArgs @('status', '--porcelain') -AllowNonZero
        $isDirty = ($st.ExitCode -eq 0) -and (@($st.Output | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }).Count -gt 0)
    }
    $shortBranch = if ($Branch) { $Branch -replace '^refs/heads/', '' } else { '' }
    $isMerged = $false
    if ($DefaultRef -and $Head -and $shortBranch -ne ($DefaultRef -replace '^origin/', '')) {
        $isMerged = (Invoke-HygieneGit -Root $RepoRootPath -GitArgs @('merge-base', '--is-ancestor', $Head, $DefaultRef) -AllowNonZero).ExitCode -eq 0
    }
    $gone = $false
    if ($shortBranch -and $BranchLookup.ContainsKey($shortBranch)) {
        $gone = [bool]$BranchLookup[$shortBranch].UpstreamGone
    }
    $worktrees.Add([PSCustomObject]@{
        Path             = $Path
        Branch           = $shortBranch
        Head             = if ($Head -and $Head.Length -ge 8) { $Head.Substring(0, 8) } else { $Head }
        IsMergedIntoMain = $isMerged
        UpstreamGone     = $gone
        IsDirty          = $isDirty
    })
}

$branchLookup = @{}
foreach ($bd in $branchDetails) { $branchLookup[$bd.Name] = $bd }
foreach ($line in $wtRaw) {
    if ([string]::IsNullOrWhiteSpace($line)) {
        Add-ParsedWorktree -RepoRootPath $resolvedRoot -Path $wtPath -Head $wtHead -Branch $wtBranch -DefaultRef $defaultRef -BranchLookup $branchLookup
        $wtPath = $null; $wtHead = $null; $wtBranch = $null
    } elseif ($line -like 'worktree *') {
        $wtPath = $line.Substring(9)
    } elseif ($line -like 'HEAD *') {
        $wtHead = $line.Substring(5)
    } elseif ($line -like 'branch *') {
        $wtBranch = $line.Substring(7)
    }
}
Add-ParsedWorktree -RepoRootPath $resolvedRoot -Path $wtPath -Head $wtHead -Branch $wtBranch -DefaultRef $defaultRef -BranchLookup $branchLookup

# Orphaned branch.<name>.* sections in local .git/config
$cfgQuery = Invoke-HygieneGit -Root $resolvedRoot -GitArgs @('config', '--local', '--name-only', '--get-regexp', '^branch\..*\.(remote|merge)$') -AllowNonZero
$configuredBranches = @()
if ($cfgQuery.ExitCode -eq 0) {
    $configuredBranches = @(
        $cfgQuery.Output |
            Where-Object { -not [string]::IsNullOrWhiteSpace($_) } |
            ForEach-Object { ($_ -replace '^branch\.', '') -replace '\.(remote|merge)$', '' } |
            Sort-Object -Unique
    )
}
$orphanedSections = @(
    $configuredBranches | Where-Object {
        ($localRefs -notcontains $_) -and ($remoteRefs -notcontains $_)
    } | Sort-Object -Unique
)

$prunedSections = [System.Collections.Generic.List[string]]::new()
if ($PruneOrphanedConfig -and -not $DryRun -and $orphanedSections.Count -gt 0) {
    foreach ($branchName in $orphanedSections) {
        $null = Invoke-HygieneGit -Root $resolvedRoot -GitArgs @('config', '--local', '--remove-section', "branch.$branchName")
        $prunedSections.Add($branchName)
    }
}

# EOL check for tracked attr/text index blobs
$eolLines = @((Invoke-HygieneGit -Root $resolvedRoot -GitArgs @('ls-files', '--eol')).Output)
$eolViolations = @(
    $eolLines | Where-Object {
        -not [string]::IsNullOrWhiteSpace($_) -and ($_ -match '^i/(crlf|mixed)\s+.*?\battr/text\b')
    }
)

$report = [PSCustomObject]@{
    RepoRoot               = $resolvedRoot
    MainBranchStatus       = [PSCustomObject]@{
        Branch     = $currentBranch
        Head       = $headSha
        Upstream   = $upstreamRef
        Ahead      = $ahead
        Behind     = $behind
        DirtyCount = $dirtyLines.Count
        StashCount = $stashLines.Count
    }
    Worktrees              = @($worktrees)
    LocalBranches          = @($branchDetails)
    OrphanedConfigSections = @($orphanedSections)
    PrunedConfigSections   = @($prunedSections)
    EolViolations          = @($eolViolations)
    DryRun                 = [bool]$DryRun
}

if ($PassThru) {
    return $report
}

$report | ConvertTo-Json -Depth 6
