#Requires -Version 7.0
<#
.SYNOPSIS
    Verify that tracked text blobs in the Git index do not store CRLF or mixed line endings.
.DESCRIPTION
    When a file with `attr/text` (such as `eol=crlf`) is committed with CRLF or mixed
    endings in the index blob, Linux checkouts perpetually report a phantom modification
    that blocks `git pull --ff-only` and `git worktree remove` (observed on
    `minisforum-ms01` at `51152702` with `Tests/Unit/PcaiPeerRegistryPath.Tests.ps1`).
    Files with `attr/-text` (preserved evidence / binary) are ignored.
#>
[CmdletBinding()]
param(
    [Parameter()]
    [string]$RepoRoot = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)),

    [Parameter()]
    [switch]$SkipLiveCheck
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Find-GitEolViolations {
    <#
    .SYNOPSIS
        Return `git ls-files --eol` lines where an `attr/text` file stores `i/crlf` or `i/mixed`.
    #>
    param(
        [AllowEmptyCollection()]
        [string[]]$EolLines = @()
    )

    $violations = [System.Collections.Generic.List[string]]::new()
    foreach ($line in $EolLines) {
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        # Only inspect index blobs with `attr/text` (not `attr/-text` or unset).
        if ($line -match '^i/(crlf|mixed)\s+.*?\battr/text\b') {
            $violations.Add($line)
        }
    }
    return @($violations)
}

# Built-in positive and negative controls so this gate cannot pass vacuously.
$positiveSamples = @(
    "i/mixed w/crlf attr/text eol=crlf`tTests/Example.ps1",
    "i/crlf  w/crlf attr/text         `tDocs/Example.md"
)
$positiveFound = @(Find-GitEolViolations -EolLines $positiveSamples)
if ($positiveFound.Count -ne 2) {
    throw "EOL hygiene positive control failed: expected 2 violations, got $($positiveFound.Count)."
}

$negativeSamples = @(
    "i/lf    w/crlf attr/text eol=crlf`tTests/Clean.ps1",
    "i/mixed w/mixed attr/-text       `tReports/raw.txt",
    "i/crlf  w/crlf attr/-text        `tReports/raw.json",
    "i/none  w/none attr/             `tAssets/blob.bin"
)
$negativeFound = @(Find-GitEolViolations -EolLines $negativeSamples)
if ($negativeFound.Count -ne 0) {
    throw "EOL hygiene negative control failed: flagged $($negativeFound.Count) clean/excluded lines: $($negativeFound -join '; ')"
}

if ($SkipLiveCheck) {
    Write-Output 'PASS: EOL hygiene controls verified (live check skipped).'
    exit 0
}

$resolvedRoot = (Resolve-Path -LiteralPath $RepoRoot -ErrorAction Stop).Path
$eolOutput = @(& git -C $resolvedRoot ls-files --eol)
if ($LASTEXITCODE -ne 0) {
    throw "git ls-files --eol failed in $resolvedRoot with exit $LASTEXITCODE"
}

$violations = @(Find-GitEolViolations -EolLines $eolOutput)
if ($violations.Count -gt 0) {
    Write-Error "Found $($violations.Count) tracked attr/text file(s) with CRLF/mixed index blobs (renormalize before merging):`n$($violations -join "`n")"
    exit 1
}

Write-Output "PASS: 0 tracked attr/text EOL violations across $($eolOutput.Count) indexed files (controls passed)."
exit 0
