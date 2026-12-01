#Requires -Version 7
<#
.SYNOPSIS
    Installs the merge autopilot's claude reviewer login on dtm-work from Bitwarden.

.DESCRIPTION
    Reads the long-lived Claude Code OAuth token (`claude setup-token` output) from a Bitwarden
    vault field, copies install-claude-reviewer-token.sh into the target WSL distro, and pipes the
    token to it on stdin. The token is never placed in argv, the environment of a remote shell, a
    file on this host or the console.

    Why: the autopilot's reviewer environment drops every TOKEN/AUTH variable and ignores Claude
    settings, so the reviewer can only log in through <config dir>/.credentials.json. See
    docs/usb4/fleet-storage.md#claude-reviewer-login-on-dtm-work.

.PARAMETER ItemId
    Bitwarden item holding the token. Default: the "console.anthropic.com" item.

.PARAMETER Field
    Custom field holding the token.

.PARAMETER IssuedField
    Custom field holding the token's issue date (YYYY-MM-DD). When absent, today is used.

.PARAMETER Service
    Also install the merge-autopilot.service drop-in (CLAUDE_CONFIG_DIR) and request a DRAIN restart.

.PARAMETER DryRun
    Validate the token shape on the target and write nothing.

.EXAMPLE
    pwsh -NoProfile -File Tools\Set-ClaudeReviewerToken.ps1 -Service
#>
[CmdletBinding()]
param(
    [string]$ComputerName = 'dtm-work',
    [string]$Distro = 'Ubuntu-22.04',
    [string]$ItemId = 'b3c14e21-c104-4c25-82c8-b2f50053dc48',
    [string]$Field = 'CLAUDE_CODE_OAUTH_TOKEN',
    [string]$IssuedField = 'CLAUDE_CODE_OAUTH_TOKEN_ISSUED',
    [switch]$Service,
    [switch]$DryRun
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$helper = Join-Path $PSScriptRoot 'SystemScripts\install-claude-reviewer-token.sh'
$bytes = [IO.File]::ReadAllBytes($helper)
if ($bytes -contains 13) { throw "$helper has CR line endings; the WSL shell cannot run it." }
$remote = '~/.local/share/claude-reviewer-token/install-claude-reviewer-token.sh'
$b64 = [Convert]::ToBase64String($bytes)

$status = bw status | ConvertFrom-Json
if ($status.status -ne 'unlocked') { throw "Bitwarden is $($status.status); unlock it first (see the bitwarden-gpg-signing skill)." }
bw sync | Out-Null
$item = bw get item $ItemId | ConvertFrom-Json
$token = $item.fields | Where-Object name -eq $Field | ForEach-Object value | Select-Object -First 1
$issued = $item.fields | Where-Object name -eq $IssuedField | ForEach-Object value | Select-Object -First 1
$item = $null
if (-not $token) { throw "item $ItemId has no '$Field' field value" }
if ($issued) {
    $parsedIssued = [datetime]::MinValue
    if ($issued -notmatch '^\d{4}-\d{2}-\d{2}$' -or -not [datetime]::TryParseExact($issued, 'yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::None, [ref]$parsedIssued)) {
        throw "item $ItemId field '$IssuedField' must be YYYY-MM-DD (got '$issued')"
    }
}

if ($DryRun) {
    $flags = @('--dry-run')
    if ($issued) { $flags += @('--issued', $issued) }
    $remoteCmd = "wsl -d $Distro -- bash -lc 'bash <(printf %s $b64 | base64 -d) $($flags -join ' ')'"
} else {
    ssh $ComputerName "wsl -d $Distro -- bash -lc 'mkdir -p ~/.local/share/claude-reviewer-token && echo $b64 | base64 -d > $remote && chmod 700 $remote'"
    if ($LASTEXITCODE -ne 0) { throw "copying the helper to $ComputerName/$Distro failed ($LASTEXITCODE)" }
    $flags = @('--verify')
    if ($issued) { $flags += @('--issued', $issued) }
    if ($Service) { $flags += '--service' }
    $remoteCmd = "wsl -d $Distro -- bash -lc '$remote $($flags -join ' ')'"
}
try {
    $out = $token | ssh $ComputerName $remoteCmd 2>&1
    $code = $LASTEXITCODE
} finally {
    $token = $null
}
($out | Out-String) -replace 'sk-ant-[A-Za-z0-9_-]{8,}', '<redacted>'
if ($code -ne 0) { throw "the helper on $ComputerName exited $code" }
