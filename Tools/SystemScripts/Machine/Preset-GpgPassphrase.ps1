#Requires -Version 7.0
<#
.SYNOPSIS
    Presets a protected Git signing key after verifying the supplied passphrase.
.DESCRIPTION
    Waits for the session published by BW-Auto-Unlock when Credential Manager
    cannot supply the passphrase. Read-only Bitwarden calls get a process-scoped
    BW_SESSION. The preset never authenticates or unlocks the vault.
.PARAMETER Keygrip
    Optional 40-character keygrip to verify and preset explicitly.
.PARAMETER FromBitwarden
    Use the published Bitwarden session instead of Credential Manager.
.PARAMETER DryRun
    Describe the operation without accessing GnuPG or either credential backend.
.PARAMETER Help
    Display usage without accessing credentials.
#>
[CmdletBinding()]
param(
    [ValidatePattern('^[0-9A-Fa-f]{40}$')][string]$Keygrip,
    [switch]$FromBitwarden,
    [Alias('-DryRun')][switch]$DryRun,
    [Alias('h', '-help', '?')][switch]$Help
)

$script:GpgBin = 'C:\Program Files\GnuPG\bin'
# Startup gap (120 s), full producer task budget (300 s), and 30 s to observe publication.
$script:GpgPublishedSessionWaitSeconds = 450

function Get-GpgPresetGitConfig {
    param(
        [ValidateSet('user.signingkey', 'gpg.format', 'commit.gpgsign')][string]$Name,
        [string]$GitExecutable = 'git'
    )
    # Git returns 1 for an unset key. Keep native error handling scoped to this optional lookup.
    $PSNativeCommandUseErrorActionPreference = $false
    $arguments = @('config', '--global')
    if ($Name -eq 'commit.gpgsign') { $arguments += '--bool' }
    $value = & $GitExecutable @arguments --get $Name 2>$null
    if ($LASTEXITCODE -eq 1) { return $null }
    if ($LASTEXITCODE -ne 0) { throw 'Git signing configuration could not be read.' }
    return $value
}

function Select-GpgSigningKey {
    param([string[]]$Lines, [string]$RequestedKeygrip)
    $eligible = $false
    $fingerprint = $null
    foreach ($line in $Lines) {
        $fields = $line -split ':'
        switch ($fields[0]) {
            { $_ -in 'sec', 'ssb' } {
                # Uppercase S on a primary key describes the entire key, including subkeys.
                $eligible = $fields.Count -gt 14 -and $fields[11].Contains('s') -and
                    -not $fields[11].Contains('D') -and $fields[1] -notin 'd', 'e', 'i', 'r' -and
                    $fields[14] -eq '+'
                $fingerprint = $null
            }
            'fpr' {
                if ($eligible -and $fields.Count -gt 9 -and $fields[9] -match '^[0-9A-Fa-f]{40}$') {
                    $fingerprint = $fields[9]
                }
            }
            'grp' {
                if ($eligible -and $fingerprint -and $fields.Count -gt 9 -and
                    $fields[9] -match '^[0-9A-Fa-f]{40}$' -and
                    (-not $RequestedKeygrip -or $RequestedKeygrip -eq $fields[9])) {
                    [pscustomobject]@{ Keygrip = $fields[9]; Fingerprint = $fingerprint }
                }
            }
        }
    }
}

function Invoke-GpgPresetTool {
    param([string]$Name, [string[]]$Arguments, [string]$StandardInput)
    $invocation = @{
        FilePath = Join-Path $script:GpgBin $Name
        Arguments = $Arguments
        TimeoutSeconds = 10
    }
    if ($PSBoundParameters.ContainsKey('StandardInput')) {
        $invocation.StandardInput = $StandardInput
    }
    Invoke-SecretBackendProcess @invocation
}

function Get-GpgPresetSigningKey {
    param([string]$SigningKey, [string]$RequestedKeygrip)
    $arguments = @('--batch', '--with-colons', '--with-secret', '--with-keygrip', '--with-subkey-fingerprint', '--list-secret-keys')
    if ($SigningKey) { $arguments += @('--', $SigningKey) }
    $result = Invoke-GpgPresetTool -Name 'gpg.exe' -Arguments $arguments
    if (-not $result.Success) { return $null }
    $keys = @(Select-GpgSigningKey -Lines ($result.StdOut -split '\r?\n') -RequestedKeygrip $RequestedKeygrip)
    # An explicitly forced Git selector can identify the exact signing fingerprint or long key ID.
    if ($SigningKey -match '^(?<id>[0-9A-Fa-f]{16,40})!$') {
        $suffix = $Matches.id
        $keys = @($keys | Where-Object { $_.Fingerprint.EndsWith($suffix, [StringComparison]::OrdinalIgnoreCase) })
    }
    if ($keys.Count -eq 1) { return $keys[0] }
    return $null
}

function ConvertFrom-GpgKeyinfoLine {
    param([AllowNull()][string]$Line)
    if ($Line -match '^S KEYINFO\s+\S+\s+D\s+(?:\S+\s+){3}(?<protection>[PC])(?:\s|$)') {
        return $Matches.protection
    }
    return $null
}

function Get-GpgKeyProtection {
    param([ValidatePattern('^[0-9A-Fa-f]{40}$')][string]$Keygrip)
    $result = Invoke-GpgPresetTool -Name 'gpg-connect-agent.exe' -Arguments @("KEYINFO $Keygrip", '/bye')
    if (-not $result.Success) { return $null }
    $line = $result.StdOut -split '\r?\n' | Where-Object { $_ -like 'S KEYINFO*' } | Select-Object -First 1
    ConvertFrom-GpgKeyinfoLine -Line $line
}

function Read-GpgPublishedPassphrase {
    $sessionFile = Get-BitwardenSessionFile
    if (-not (Test-Path -LiteralPath $sessionFile)) { return $null }

    $read = Open-CredentialPrivateRead -Path $sessionFile
    $priorSession = $env:BW_SESSION
    try {
        $candidate = $read.Text.Trim()
        if ([string]::IsNullOrWhiteSpace($candidate) -or $candidate -match '\s') {
            throw 'Published Bitwarden session has invalid format.'
        }
        Assert-CredentialPrivateReadCurrent -Read $read
        $env:BW_SESSION = $candidate
        $status = Get-BwStatusSafe
        if ($status.status -in 'locked', 'unauthenticated', 'timeout') { return $null }
        if ($status.status -ne 'unlocked') { throw 'Bitwarden session could not be validated.' }

        $name = 'GPG Ed25519 Signing Key'
        $result = Invoke-BitwardenCli -Arguments @('list', 'items', '--search', $name)
        if (-not $result.Success) { throw 'Bitwarden item lookup did not succeed.' }
        $items = @($result.StdOut | ConvertFrom-SecretBackendJson -ErrorAction Stop |
            Where-Object { $_.name -ceq $name })
        if ($items.Count -ne 1 -or [string]::IsNullOrWhiteSpace($items[0].login.password)) {
            throw 'One exact Bitwarden GPG item with a passphrase is required.'
        }
        Assert-CredentialPrivateReadCurrent -Read $read
        return [string]$items[0].login.password
    } finally {
        $env:BW_SESSION = $priorSession
        $read.Stream.Dispose()
    }
}

function Wait-GpgPublishedPassphrase {
    param([ValidateRange(0, 450)][int]$WaitSeconds = $script:GpgPublishedSessionWaitSeconds)
    $timer = [Diagnostics.Stopwatch]::StartNew()
    do {
        $passphrase = Read-GpgPublishedPassphrase
        if ($passphrase) { return $passphrase }
        $remaining = $WaitSeconds - $timer.Elapsed.TotalSeconds
        if ($remaining -gt 0) {
            Start-Sleep -Milliseconds ([int][Math]::Min(5000, $remaining * 1000))
        }
    } while ($timer.Elapsed.TotalSeconds -lt $WaitSeconds)
    return $null
}

function Get-GpgCachedPassphrase {
    param([string]$Keygrip)
    if (-not ('Pcai.GpgCredentialReader' -as [type])) {
        Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
namespace Pcai {
    public static class GpgCredentialReader {
        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        private struct Credential {
            public int Flags, Type;
            public string Target, Comment;
            public System.Runtime.InteropServices.ComTypes.FILETIME LastWritten;
            public int BlobSize;
            public IntPtr Blob;
            public int Persist, AttributeCount;
            public IntPtr Attributes;
            public string Alias, UserName;
        }
        [DllImport("advapi32.dll", SetLastError=true, CharSet=CharSet.Unicode)]
        private static extern bool CredRead(string target, int type, int flags, out IntPtr value);
        [DllImport("advapi32.dll")]
        private static extern void CredFree(IntPtr value);
        public static string Read(string target) {
            IntPtr value;
            if (!CredRead(target, 1, 0, out value)) return null;
            try {
                var credential = Marshal.PtrToStructure<Credential>(value);
                return credential.BlobSize > 0 && credential.Blob != IntPtr.Zero
                    ? Marshal.PtrToStringUni(credential.Blob, credential.BlobSize / 2) : null;
            } finally { CredFree(value); }
        }
    }
}
'@
    }
    $passphrase = [Pcai.GpgCredentialReader]::Read("GPG:Passphrase:$Keygrip")
    if ($passphrase) { return $passphrase }
    return [Pcai.GpgCredentialReader]::Read('GPG:Passphrase:default')
}

function Save-GpgVerifiedPassphrase {
    param([string]$Keygrip, [Security.SecureString]$Passphrase)
    Set-CredentialManagerCredential -Target "GPG:Passphrase:$Keygrip" -UserName 'GPG signing key' -Password $Passphrase -Confirm:$false | Out-Null
}

function Test-GpgPresetSignature {
    param([string]$SigningKey, [string]$Fingerprint)
    $arguments = @('--batch', '--pinentry-mode', 'error', '--status-fd', '1',
        '--local-user', $SigningKey, '--output', '-', '--clearsign')
    $proof = Invoke-GpgPresetTool -Name 'gpg.exe' -Arguments $arguments -StandardInput 'PC-AI signing check'
    if (-not $proof.Success) { return $false }
    $match = [regex]::Match($proof.StdOut, '(?m)^\[GNUPG:\] SIG_CREATED (?:\S+ ){5}([0-9A-Fa-f]{40})\r?$')
    return $match.Success -and $match.Groups[1].Value -eq $Fingerprint
}

function Invoke-GpgPassphrasePreset {
    [CmdletBinding()]
    param(
        [string]$Keygrip,
        [switch]$FromBitwarden,
        [switch]$DryRun,
        [ValidateRange(0, 450)][int]$WaitSeconds = $script:GpgPublishedSessionWaitSeconds
    )
    if ($DryRun) {
        Write-Host 'Would verify and preset the selected GPG signing key.'
        return 0
    }

    $ErrorActionPreference = 'Stop'
    try {
        if (-not (Get-Command Invoke-SecretBackendProcess -CommandType Function -ErrorAction SilentlyContinue)) {
            . (Join-Path $PSScriptRoot 'SecretBackendUtilities.ps1')
        }
        $signingKey = if (-not $Keygrip) { Get-GpgPresetGitConfig -Name 'user.signingkey' }
        if (-not $Keygrip -and -not $signingKey) { throw 'No signing key is configured.' }
        $selector = if (-not $Keygrip) { $signingKey }
        $selection = Get-GpgPresetSigningKey -SigningKey $selector -RequestedKeygrip $Keygrip
        if (-not $selection) { throw 'One unambiguous local signing key is required.' }
        if ($Keygrip) { $signingKey = $selection.Fingerprint + '!' }

        # Protect an already-working agent cache from replacement.
        if (Test-GpgPresetSignature -SigningKey $signingKey -Fingerprint $selection.Fingerprint) { return 0 }

        $passphrase = $null
        if (-not $FromBitwarden) { $passphrase = Get-GpgCachedPassphrase -Keygrip $selection.Keygrip }
        $fromVault = -not $passphrase
        if ($fromVault) { $passphrase = Wait-GpgPublishedPassphrase -WaitSeconds $WaitSeconds }
        if (-not $passphrase -or $passphrase -match '[\x00\r\n]') { throw 'A usable passphrase was not available.' }
        $presetInput = $passphrase + [string][char]13 + [char]10
        # gpg-preset-passphrase reads at most 499 bytes and treats a NUL as end of string.
        if ([Text.UTF8Encoding]::new($false, $true).GetByteCount($presetInput) -gt 499) { throw 'The passphrase exceeds the GnuPG input limit.' }

        $preset = Invoke-GpgPresetTool -Name 'gpg-preset-passphrase.exe' -Arguments @('--preset', $selection.Keygrip) -StandardInput $presetInput
        if (-not $preset.Success) { throw 'The agent refused the preset.' }
        if (-not (Test-GpgPresetSignature -SigningKey $signingKey -Fingerprint $selection.Fingerprint)) {
            $null = Invoke-GpgPresetTool -Name 'gpg-preset-passphrase.exe' -Arguments @('--forget', $selection.Keygrip)
            throw 'Exact-key signing verification failed.'
        }
        if ($fromVault) {
            $secure = [Security.SecureString]::new()
            $characters = $passphrase.ToCharArray()
            try {
                foreach ($character in $characters) { $secure.AppendChar($character) }
                $secure.MakeReadOnly()
                Save-GpgVerifiedPassphrase -Keygrip $selection.Keygrip -Passphrase $secure
            } catch { Write-Verbose 'Credential Manager cache was unavailable; agent signing was verified.' }
            finally {
                [Array]::Clear($characters, 0, $characters.Length)
                $secure.Dispose()
            }
        }
        Write-Host 'Verified GPG signing without pinentry.'
        return 0
    } catch {
        Write-Warning 'GPG signing could not be verified. Verify the signing key, agent settings, and BW-Auto-Unlock status.'
        return 1
    } finally {
        $passphrase = $null
        $presetInput = $null
    }
}

if ($MyInvocation.InvocationName -ne '.') {
    if ($Help) {
        Write-Output 'Usage: Preset-GpgPassphrase.ps1 [-Keygrip <hex>] [-FromBitwarden] [-DryRun] [-Help|-h|--help]'
        exit 0
    }
    exit (Invoke-GpgPassphrasePreset -Keygrip $Keygrip -FromBitwarden:$FromBitwarden -DryRun:$DryRun)
}
