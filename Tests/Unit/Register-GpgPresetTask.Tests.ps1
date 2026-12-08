#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

# Why this file exists: GPG-Preset-Passphrase and Preset-GpgPassphrase.ps1 existed only on dtm-work (the script in
# %APPDATA%\gnupg, the task registered by hand), so a rebuild would lose them, and the script had two defects that a
# headless reboot exposed (dtm-work, 2026-12-07 23:36 to 23:38): under S4U it cannot read Credential Manager, so it
# runs `bw unlock`, which issues a new session key and kills the one BW-Auto-Unlock persisted. These tests pin
# (1) the registered definition (S4U, startup +1 min, logon +0, no Interactive), (2) the ordering rule that
# BW-Auto-Unlock's delay is greater than this task's on BOTH triggers, (3) that the script reuses a valid Bitwarden
# session before it unlocks, and (4) the rule for where the task may be registered. Reviewed against
# Tools/SystemScripts/README.md ("GPG preset task").

BeforeAll {
    $machine = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'Tools\SystemScripts\Machine'
    . (Join-Path $machine 'Register-BwAutoUnlockTask.ps1')
    . (Join-Path $machine 'Preset-GpgPassphrase.ps1')
    . (Join-Path $machine 'Register-GpgPresetTask.ps1')
    function ConvertTo-Delay([AllowNull()]$Delay) { if ($Delay) { [Xml.XmlConvert]::ToTimeSpan([string]$Delay) } else { [TimeSpan]::Zero } }
}

Describe 'Get-GpgPresetTaskDefinition' {
    BeforeAll {
        $spec = Get-GpgPresetAction -LauncherPath 'C:\l\dtm-task-run.exe' -PwshPath 'C:\p\pwsh.exe' -ScriptPath 'C:\r\Preset-GpgPassphrase.ps1'
        $script:Spec = $spec
        $script:Def = Get-GpgPresetTaskDefinition -UserId 'TESTHOST\david' -Spec $spec -WorkingDirectory 'C:\r'
        $script:Boot = $script:Def.Triggers | Where-Object { $_.CimClass.CimClassName -eq 'MSFT_TaskBootTrigger' }
        $script:Logon = $script:Def.Triggers | Where-Object { $_.CimClass.CimClassName -eq 'MSFT_TaskLogonTrigger' }
    }

    It 'runs as S4U and never as an Interactive principal' {
        [string]$script:Def.Principal.LogonType | Should -Be 'S4U'
        [string]$script:Def.Principal.LogonType | Should -Not -Match 'Interactive'
    }

    It 'has a startup trigger at +1 min and a logon trigger with no delay' {
        @($script:Def.Triggers).Count | Should -Be 2
        $script:Boot.Delay | Should -Be 'PT1M'
        ConvertTo-Delay $script:Logon.Delay | Should -Be ([TimeSpan]::Zero)
    }

    It 'runs at normal priority and passes the launcher action through' {
        $script:Def.Settings.Priority | Should -Be 4
        $script:Def.Action.Execute | Should -Be 'C:\l\dtm-task-run.exe'
        $script:Def.Action.Arguments | Should -Be '--name "GPG-Preset-Passphrase" --timeout 290 -- "C:\p\pwsh.exe" -NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -File "C:\r\Preset-GpgPassphrase.ps1"'
    }

    It 'falls back to pwsh directly when no launcher is deployed (positive control)' {
        $a = Get-GpgPresetAction -LauncherPath $null -PwshPath 'C:\p\pwsh.exe' -ScriptPath 'C:\r\Preset-GpgPassphrase.ps1'
        $a.Execute | Should -Be 'C:\p\pwsh.exe'
    }
}

Describe 'Task ordering: BW-Auto-Unlock runs after GPG-Preset-Passphrase' {
    # Why: GPG-Preset's S4U path unlocks Bitwarden itself, and each unlock invalidates the previous session key.
    BeforeAll {
        $bwSpec = Get-BwAutoUnlockAction -LauncherPath $null -PwshPath 'C:\p\pwsh.exe' -ScriptPath 'C:\r\Unlock-BwVault.ps1'
        $gpgSpec = Get-GpgPresetAction -LauncherPath $null -PwshPath 'C:\p\pwsh.exe' -ScriptPath 'C:\r\Preset-GpgPassphrase.ps1'
        $bw = Get-BwAutoUnlockTaskDefinition -UserId 'T\d' -Spec $bwSpec -WorkingDirectory 'C:\r'
        $gpg = Get-GpgPresetTaskDefinition -UserId 'T\d' -Spec $gpgSpec -WorkingDirectory 'C:\r'
        $delay = {
            param($def, $kind)
            $t = $def.Triggers | Where-Object { $_.CimClass.CimClassName -eq $kind }
            ConvertTo-Delay $t.Delay
        }
        $script:BwBoot = & $delay $bw 'MSFT_TaskBootTrigger'; $script:GpgBoot = & $delay $gpg 'MSFT_TaskBootTrigger'
        $script:BwLogon = & $delay $bw 'MSFT_TaskLogonTrigger'; $script:GpgLogon = & $delay $gpg 'MSFT_TaskLogonTrigger'
    }

    It 'delays BW-Auto-Unlock longer than GPG-Preset-Passphrase at startup' {
        $script:BwBoot | Should -BeGreaterThan $script:GpgBoot
    }

    It 'delays BW-Auto-Unlock longer than GPG-Preset-Passphrase at logon' {
        $script:BwLogon | Should -BeGreaterThan $script:GpgLogon
    }

    It 'leaves at least the 1-minute gap the unlock needs at startup (GPG +1 min, BW +3 min)' {
        ($script:BwBoot - $script:GpgBoot) | Should -BeGreaterOrEqual ([TimeSpan]::FromMinutes(1))
    }
}

Describe 'Test-GpgPresetApplicable' {
    # Why: team-lead rule 2026-12-08. The task is registered only where git signs with OpenPGP, the secret key for
    # user.signingkey is in the keyring and it is passphrase-protected; SSH signers, hosts without the key
    # (dtm-super-nuc) and hosts with an unprotected key (dtm-p1gen9, dtm-p1gen7) get nothing.
    It 'accepts OpenPGP signing with a present, passphrase-protected key (positive control)' {
        $v = Test-GpgPresetApplicable -GpgFormat $null -CommitGpgSign 'true' -SigningKey 'ED93' -SecretKeyPresent $true -Protection 'P'
        $v.Applicable | Should -BeTrue
        (Test-GpgPresetApplicable -GpgFormat 'openpgp' -CommitGpgSign 'true' -SigningKey 'ED93' -SecretKeyPresent $true -Protection 'P').Applicable | Should -BeTrue
    }

    It 'refuses an SSH signer' {
        $v = Test-GpgPresetApplicable -GpgFormat 'ssh' -CommitGpgSign 'true' -SigningKey 'k' -SecretKeyPresent $true -Protection 'P'
        $v.Applicable | Should -BeFalse
        $v.Reason | Should -Match 'ssh'
    }

    It 'refuses a host whose keyring has no secret key for user.signingkey' {
        $v = Test-GpgPresetApplicable -GpgFormat 'openpgp' -CommitGpgSign 'true' -SigningKey '498163FF6E59F96A' -SecretKeyPresent $false -Protection $null
        $v.Applicable | Should -BeFalse
        $v.Reason | Should -Match 'no secret key'
    }

    It 'refuses an unprotected key, which signs with no preset' {
        $v = Test-GpgPresetApplicable -GpgFormat $null -CommitGpgSign 'true' -SigningKey 'k' -SecretKeyPresent $true -Protection 'C'
        $v.Applicable | Should -BeFalse
        $v.Reason | Should -Match 'nothing to preset'
    }

    It 'refuses when commit signing is off or no key is configured' {
        (Test-GpgPresetApplicable -GpgFormat $null -CommitGpgSign $null -SigningKey 'k' -SecretKeyPresent $true -Protection 'P').Applicable | Should -BeFalse
        (Test-GpgPresetApplicable -GpgFormat $null -CommitGpgSign 'true' -SigningKey $null -SecretKeyPresent $true -Protection 'P').Applicable | Should -BeFalse
    }
}

Describe 'Register-GpgPresetTaskDefinition' {
    BeforeAll { $script:Spec = Get-GpgPresetAction -LauncherPath $null -PwshPath 'C:\p\pwsh.exe' -ScriptPath 'C:\r\Preset-GpgPassphrase.ps1' }

    It 'registers the S4U definition when Task Scheduler accepts it' {
        Mock Register-ScheduledTask { }
        Register-GpgPresetTaskDefinition -TaskName 'GPG-Preset-Passphrase' -UserId 'T\d' -Spec $script:Spec -WorkingDirectory 'C:\r' -Description 'd' | Should -Be 'S4U'
        Should -Invoke Register-ScheduledTask -Times 1 -Exactly -ParameterFilter { [string]$Principal.LogonType -eq 'S4U' -and @($Trigger).Count -eq 2 }
    }

    It 'falls back to Interactive with a warning when S4U is refused' {
        Mock Register-ScheduledTask { if ([string]$Principal.LogonType -eq 'S4U') { throw 'Access is denied' } }
        $mode = Register-GpgPresetTaskDefinition -TaskName 'GPG-Preset-Passphrase' -UserId 'T\d' -Spec $script:Spec -WorkingDirectory 'C:\r' -Description 'd' -WarningVariable w -WarningAction SilentlyContinue
        $mode | Should -Match '^Interactive'
        "$w" | Should -Match 'S4U'
        Should -Invoke Register-ScheduledTask -Times 1 -Exactly -ParameterFilter { [string]$Principal.LogonType -eq 'Interactive' }
    }
}

Describe 'Preset-GpgPassphrase.ps1 parsers' {
    It 'picks the sign-capable keygrip, not the encryption subkey that comes first or last' {
        $lines = @(
            'sec:u:255:22:ABCDEF0123456789:1700000000:::u:::scESC:::+::ed25519:::0:',
            'fpr:::::::::AAAA:',
            'grp:::::::::PRIMARYGRIP:',
            'ssb:u:255:18:1111111111111111:1700000000::::::e:::+::cv25519::',
            'grp:::::::::ENCGRIP:'
        )
        Select-GpgSigningKeygrip -Lines $lines | Should -Be 'PRIMARYGRIP'
        $encFirst = @('sec:u:255:22:AB:1700000000:::u:::C:::+::ed25519:::0:', 'grp:::::::::CERTGRIP:', 'ssb:u:255:22:CD:1700000000::::::s:::+::ed25519::', 'grp:::::::::SIGNGRIP:')
        Select-GpgSigningKeygrip -Lines $encFirst | Should -Be 'SIGNGRIP'
        Select-GpgSigningKeygrip -Lines @() | Should -BeNullOrEmpty
    }

    It 'reads the protection letter from a KEYINFO line' {
        ConvertFrom-GpgKeyinfoLine -Line 'S KEYINFO 4C79DE6AA145F6DA685ACC2946D2FA96C4D78D89 D - - - P - - -' | Should -Be 'P'
        ConvertFrom-GpgKeyinfoLine -Line 'S KEYINFO 4C79DE6AA145F6DA685ACC2946D2FA96C4D78D89 D - - - C - - -' | Should -Be 'C'
        ConvertFrom-GpgKeyinfoLine -Line 'ERR 67108881 No secret key' | Should -BeNullOrEmpty
    }
}

Describe 'Preset-GpgPassphrase.ps1 Bitwarden session reuse' {
    # Why: reusing an unlocked session avoids `bw unlock`, which would invalidate BW-Auto-Unlock's persisted key.
    BeforeAll {
        # The script calls the native bw; a function of that name stands in for it. No real vault is touched.
        function bw { if ($args[0] -eq 'list') { '[{"name":"GPG Ed25519 Signing Key","login":{"password":"not-a-real-passphrase"}}]' } }
        $script:SessionFile = Join-Path $TestDrive 'session.txt'
        Set-Content -LiteralPath $script:SessionFile -Value 'file-session-key'
    }

    It 'returns the first candidate whose status is unlocked and skips the rest' {
        Mock Get-BwStatusText { if ($Session -eq 'file-session-key') { 'unlocked' } else { 'locked' } }
        Resolve-ReusableBwSession -SessionFile $script:SessionFile | Should -Be 'file-session-key'
    }

    It 'returns nothing when every candidate is locked (positive control for the unlocked case)' {
        Mock Get-BwStatusText { 'locked' }
        Resolve-ReusableBwSession -SessionFile $script:SessionFile | Should -BeNullOrEmpty
    }

    It 'does NOT call bw unlock when a valid session exists' {
        Mock Resolve-ReusableBwSession { 'reused-session' }
        Mock Invoke-BwUnlockRaw { 'new-session' }
        Mock Save-GpgPassphraseCache { }
        Get-PassphraseFromBitwarden -Keygrip 'GRIP' | Should -Be 'not-a-real-passphrase'
        Should -Invoke Invoke-BwUnlockRaw -Times 0 -Exactly
    }

    It 'falls back to bw unlock only when no session can be reused' {
        Mock Resolve-ReusableBwSession { $null }
        Mock Invoke-BwUnlockRaw { 'new-session' }
        Mock Save-GpgPassphraseCache { }
        Mock Test-Path { $true }
        Get-PassphraseFromBitwarden -Keygrip 'GRIP' | Should -Be 'not-a-real-passphrase'
        Should -Invoke Invoke-BwUnlockRaw -Times 1 -Exactly
    }
}
