<#
.SYNOPSIS
    Presets the passphrase of the git signing key into gpg-agent so commit signing needs no pinentry.
.DESCRIPTION
    Imported from the copy that ran on dtm-work as %APPDATA%\gnupg\Preset-GpgPassphrase.ps1 (no secrets in it;
    sha256 fc36e99e8fe465cc90f6a1de815c3b907b28c40aa0e2bc3997ab17ab10f1ee3e when imported 2026-12-08), then changed:

    - The keygrip and the verification key come from `git config --global user.signingkey` instead of the
      hard-coded ED939034 key, so the script means the same thing on every host.
    - Reads the passphrase from Credential Manager first, then Bitwarden. An S4U task (see
      Register-GpgPresetTask.ps1) cannot read Credential Manager, so it always reaches the Bitwarden path.
    - The Bitwarden path REUSES a valid session before it unlocks. Every `bw unlock` issues a new session key and
      invalidates the one that BW-Auto-Unlock persisted, which left the vault locked again after boot (dtm-work,
      2026-12-07 23:36 to 23:38). A session counts as valid only when `bw status` reports `unlocked`; the
      candidates are $env:BW_SESSION, the User BW_SESSION and ~\.bwdata\session.txt, in that order. The task
      delays (this task at startup +1 min and logon +0; BW-Auto-Unlock at +3 min and +1 min) still make this task
      run first, so the reuse is a second line of defence and the delays stay.
    - Unlock falls back to `bw unlock --passwordfile` using ~\.bwdata\bw_pass.txt, then the older ~\.bw_master and
      ~\.bw\bw_pass.txt.

    Needed only for a PASSPHRASE-PROTECTED key (gpg-agent KEYINFO protection `P`). A key stored unprotected (`C`)
    signs with no preset, and Register-GpgPresetTask.ps1 refuses to register the task for it.

    Prerequisites: `allow-preset-passphrase` in gpg-agent.conf, and the passphrase in Credential Manager
    (target GPG:Passphrase:<keygrip> or GPG:Passphrase:default) or in the Bitwarden item "GPG Ed25519 Signing Key".
    No passphrase, session key or master password is ever written to output.
.PARAMETER Keygrip
    Keygrip to preset. Default: the signing-capable key of `git config --global user.signingkey`.
.PARAMETER FromBitwarden
    Skip Credential Manager and read the passphrase from the Bitwarden vault.
.EXAMPLE
    .\Preset-GpgPassphrase.ps1
.EXAMPLE
    .\Preset-GpgPassphrase.ps1 -FromBitwarden
#>
[CmdletBinding()]
param(
    [string]$Keygrip,
    [switch]$FromBitwarden
)

$script:GpgBin = 'C:\Program Files\GnuPG\bin'

function Select-GpgSigningKeygrip {
    <#
    .SYNOPSIS
        Picks the keygrip of the first sign-capable key from `gpg --list-secret-keys --with-keygrip --with-colons` lines.
    #>
    param([string[]]$Lines)
    $caps = $null
    foreach ($l in $Lines) {
        $f = $l -split ':'
        if ($f[0] -in 'sec', 'ssb') { $caps = $f[11] }
        elseif ($f[0] -eq 'grp' -and $caps -cmatch '[sS]') { return $f[9] }
    }
    return $null
}

function Get-GpgSigningKeygrip {
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$SigningKey, [string]$GpgBin = $script:GpgBin)
    Select-GpgSigningKeygrip -Lines @(& "$GpgBin\gpg.exe" --batch --list-secret-keys --with-keygrip --with-colons $SigningKey 2>$null)
}

function ConvertFrom-GpgKeyinfoLine {
    <#
    .SYNOPSIS
        Returns the protection letter (field 7: P passphrase, C cleartext) of an `S KEYINFO` line, or $null.
    #>
    param([AllowNull()][string]$Line)
    if (-not $Line -or $Line -notlike 'S KEYINFO*') { return $null }
    $f = $Line -split ' '
    if ($f.Count -ge 8) { return $f[7] }
    return $null
}

function Get-GpgKeyProtection {
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Keygrip, [string]$GpgBin = $script:GpgBin)
    $line = & "$GpgBin\gpg-connect-agent.exe" "KEYINFO $Keygrip" /bye 2>$null | Where-Object { $_ -like 'S KEYINFO*' } | Select-Object -First 1
    ConvertFrom-GpgKeyinfoLine -Line $line
}

function Get-BwStatusText {
    # Thin wrapper so tests can replace the native call. Never prints the session.
    param([string]$Session)
    $old = $env:BW_SESSION
    try {
        $env:BW_SESSION = $Session
        $json = & bw status 2>$null
        if (-not $json) { return 'error' }
        return [string]($json | ConvertFrom-Json).status
    } catch { return 'error' } finally { $env:BW_SESSION = $old }
}

function Resolve-ReusableBwSession {
    <#
    .SYNOPSIS
        Returns an existing Bitwarden session key that `bw status` reports as unlocked, or $null.
    .DESCRIPTION
        Reusing it avoids `bw unlock`, which would mint a new key and kill the one BW-Auto-Unlock persisted.
    #>
    [CmdletBinding()]
    param([string]$SessionFile = (Join-Path $env:USERPROFILE '.bwdata\session.txt'))
    $candidates = [Collections.Generic.List[string]]::new()
    if ($env:BW_SESSION) { $candidates.Add($env:BW_SESSION) }
    $user = [Environment]::GetEnvironmentVariable('BW_SESSION', 'User')
    if ($user) { $candidates.Add($user) }
    if (Test-Path -LiteralPath $SessionFile) {
        $fromFile = ([IO.File]::ReadAllText($SessionFile)).Trim()
        if ($fromFile) { $candidates.Add($fromFile) }
    }
    foreach ($c in ($candidates | Select-Object -Unique)) {
        if ((Get-BwStatusText -Session $c) -eq 'unlocked') { return $c }
    }
    return $null
}

function Invoke-BwUnlockRaw {
    # Last resort: this mints a new session key. Returns it, or $null.
    param([Parameter(Mandatory)][string]$PasswordFile)
    $s = & bw unlock --passwordfile $PasswordFile --raw 2>$null
    if ($s) { return [string]$s }
    return $null
}

function Save-GpgPassphraseCache {
    # Caches the passphrase in Credential Manager for the next interactive run; harmless under S4U, where it is refused.
    param([string]$Keygrip, [string]$KeyLabel, [string]$Passphrase)
    Add-WinCredType
    [WinCred]::Write('GPG:Passphrase:default', $KeyLabel, $Passphrase) | Out-Null
    [WinCred]::Write("GPG:Passphrase:$Keygrip", $KeyLabel, $Passphrase) | Out-Null
}

function Get-PassphraseFromBitwarden {
    [CmdletBinding()]
    param([string]$Keygrip, [string]$KeyLabel = 'GPG-Key')
    $session = Resolve-ReusableBwSession
    if (-not $session) {
        $pwFile = @("$env:USERPROFILE\.bwdata\bw_pass.txt", "$env:USERPROFILE\.bw_master", "$env:USERPROFILE\.bw\bw_pass.txt") |
            Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
        if (-not $pwFile) { Write-Warning 'No Bitwarden session is unlocked and no password file exists (~\.bwdata\bw_pass.txt).'; return $null }
        $session = Invoke-BwUnlockRaw -PasswordFile $pwFile
        if (-not $session) { Write-Warning 'Failed to unlock the Bitwarden vault.'; return $null }
    }
    $items = & bw list items --search 'GPG Ed25519 Signing Key' --session $session 2>$null | ConvertFrom-Json
    foreach ($item in $items) {
        if ($item.name -match 'GPG' -and $item.login.password) {
            Save-GpgPassphraseCache -Keygrip $Keygrip -KeyLabel $KeyLabel -Passphrase $item.login.password
            return $item.login.password
        }
    }
    Write-Warning 'The GPG passphrase was not found in the Bitwarden vault.'
    return $null
}

function Add-WinCredType {
    if ('WinCred' -as [type]) { return }
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Text;
public static class WinCred {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    public struct CREDENTIAL {
        public int Flags; public int Type; public string TargetName; public string Comment;
        public System.Runtime.InteropServices.ComTypes.FILETIME LastWritten;
        public int CredentialBlobSize; public IntPtr CredentialBlob; public int Persist;
        public int AttributeCount; public IntPtr Attributes; public string TargetAlias; public string UserName;
    }
    [DllImport("advapi32.dll", SetLastError=true, CharSet=CharSet.Unicode)]
    public static extern bool CredRead(string t, int ty, int f, out IntPtr c);
    [DllImport("advapi32.dll", SetLastError=true, CharSet=CharSet.Unicode)]
    public static extern bool CredWrite(ref CREDENTIAL credential, int flags);
    [DllImport("advapi32.dll", SetLastError=true)]
    public static extern void CredFree(IntPtr c);
    public static string Read(string target) {
        IntPtr p; if(!CredRead(target,1,0,out p)) return null;
        try { CREDENTIAL cr=(CREDENTIAL)Marshal.PtrToStructure(p,typeof(CREDENTIAL));
            if(cr.CredentialBlobSize>0 && cr.CredentialBlob!=IntPtr.Zero)
                return Marshal.PtrToStringUni(cr.CredentialBlob, cr.CredentialBlobSize/2);
            return null;
        } finally { CredFree(p); }
    }
    public static bool Write(string target, string username, string secret) {
        byte[] blob = Encoding.Unicode.GetBytes(secret);
        CREDENTIAL cred = new CREDENTIAL();
        cred.Type = 1; cred.TargetName = target; cred.UserName = username;
        cred.CredentialBlobSize = blob.Length; cred.Persist = 2;
        cred.CredentialBlob = Marshal.AllocHGlobal(blob.Length);
        try { Marshal.Copy(blob, 0, cred.CredentialBlob, blob.Length); return CredWrite(ref cred, 0); }
        finally { Marshal.FreeHGlobal(cred.CredentialBlob); }
    }
}
'@ -ErrorAction SilentlyContinue
}

function Invoke-GpgPassphrasePreset {
    [CmdletBinding()]
    param([string]$Keygrip, [switch]$FromBitwarden)
    $ErrorActionPreference = 'Stop'
    $signingKey = (& git config --global --get user.signingkey 2>$null)
    if (-not $Keygrip) {
        if (-not $signingKey) { Write-Warning 'No -Keygrip given and git user.signingkey is not set.'; return 1 }
        $Keygrip = Get-GpgSigningKeygrip -SigningKey $signingKey
        if (-not $Keygrip) { Write-Warning "No secret key for user.signingkey $signingKey in this keyring; nothing to preset."; return 1 }
    }
    Add-WinCredType
    & "$script:GpgBin\gpg-connect-agent.exe" /bye 2>$null | Out-Null   # make sure gpg-agent is running

    $passphrase = $null
    if (-not $FromBitwarden) {
        foreach ($t in "GPG:Passphrase:$Keygrip", 'GPG:Passphrase:default') {
            $passphrase = [WinCred]::Read($t)
            if ($passphrase) { break }
        }
        if (-not $passphrase) { Write-Host 'Not in Credential Manager (expected under S4U), trying Bitwarden...' }
    }
    $label = "GPG-Key-$($Keygrip.Substring(0, 8))"
    if (-not $passphrase) { $passphrase = Get-PassphraseFromBitwarden -Keygrip $Keygrip -KeyLabel $label }
    if (-not $passphrase) { Write-Warning 'Could not retrieve the GPG passphrase from any source.'; return 1 }

    $passphrase | & "$script:GpgBin\gpg-preset-passphrase.exe" --preset $Keygrip 2>&1 | Out-Null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "GPG passphrase preset for keygrip $Keygrip"
    } else {
        $hexPass = -join ($passphrase.ToCharArray() | ForEach-Object { '{0:X2}' -f [int][char]$_ })
        $result = "PRESET_PASSPHRASE $Keygrip -1 $hexPass" | & "$script:GpgBin\gpg-connect-agent.exe" 2>&1
        if ($result -match 'OK') { Write-Host 'GPG passphrase preset via gpg-connect-agent' }
        else { Write-Warning 'Failed to preset the passphrase.'; return 1 }
    }

    # Verify without a pinentry: a failure here is a warning, the preset itself already succeeded.
    $verifyArgs = @('--batch', '--pinentry-mode', 'error', '--clearsign')
    if ($signingKey) { $verifyArgs = @('-u', $signingKey) + $verifyArgs }
    $test = 'test' | & "$script:GpgBin\gpg.exe" @verifyArgs 2>&1
    if ($test -match 'BEGIN PGP SIGNED') { Write-Host 'Verified: GPG signing works without a pinentry.' }
    else { Write-Warning 'The test signature failed although the passphrase was preset.' }
    $passphrase = $null
    return 0
}

# Dot-sourcing (the Pester tests) defines the functions only.
if ($MyInvocation.InvocationName -ne '.') {
    $code = Invoke-GpgPassphrasePreset -Keygrip $Keygrip -FromBitwarden:$FromBitwarden
    exit $code
}
