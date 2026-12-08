#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

# The task-definition constructors are inert. Registration, native commands, vault and agent calls are mocked.
BeforeAll {
    $machine = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'Tools\SystemScripts\Machine'
    . (Join-Path $machine 'Register-BwAutoUnlockTask.ps1')
    . (Join-Path $machine 'Preset-GpgPassphrase.ps1')
    . (Join-Path $machine 'Register-GpgPresetTask.ps1')
    function git { 'fixture-signing-key' }
    function Invoke-SecretBackendProcess { throw 'Unmocked backend process' }
    function Get-BitwardenSessionFile { throw 'Unmocked session path' }
    function Open-CredentialPrivateRead { param($Path) throw 'Unmocked credential read' }
    function Assert-CredentialPrivateReadCurrent { param($Read) throw 'Unmocked session identity check' }
    function Get-BwStatusSafe { throw 'Unmocked status' }
    function Invoke-BitwardenCli { param($Arguments) throw 'Unmocked Bitwarden invocation' }
    function Write-BitwardenPrivateFile {
        [CmdletBinding(SupportsShouldProcess)]param($LiteralPath,$Value)
        if ($PSCmdlet.ShouldProcess($LiteralPath, 'Reject an unmocked call')) { throw 'Unmocked private save' }
    }
    function ConvertFrom-SecretBackendJson {
        [CmdletBinding()]param([Parameter(ValueFromPipeline)]$InputObject)
        process { $InputObject | ConvertFrom-Json }
    }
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
        $script:Def.Action.Arguments | Should -Be '--name "GPG-Preset-Passphrase" --timeout 585 -- "C:\p\pwsh.exe" -NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -File "C:\r\Preset-GpgPassphrase.ps1"'
    }

    # Protects an operator-disabled task during an upgrade. Detects silently reenabling it.
    # Needs the inert ScheduledTasks definition builder. Breadcrumb: Get-GpgPresetTaskDefinition.
    It 'carries a disabled state into the replacement definition' {
        $replacement = Get-GpgPresetTaskDefinition -UserId 'TESTHOST\david' -Spec $script:Spec -WorkingDirectory 'C:\r' -Disabled
        $replacement.Settings.Enabled | Should -BeFalse
    }

    It 'falls back to pwsh directly when no launcher is deployed (positive control)' {
        $a = Get-GpgPresetAction -LauncherPath $null -PwshPath 'C:\p\pwsh.exe' -ScriptPath 'C:\r\Preset-GpgPassphrase.ps1'
        $a.Execute | Should -Be 'C:\p\pwsh.exe'
    }

    # Protects the canonical scheduler executable. Detects a PATH fallback if the intended file is missing.
    # Needs an inert pwsh filename in TestDrive. Breadcrumb: Resolve-GpgPresetPowerShellPath.
    It 'uses pwsh from the running PowerShell home and rejects a missing executable' {
        $fixtureHome = Join-Path $TestDrive 'qualified pwsh'
        $null = New-Item -ItemType Directory -Path $fixtureHome
        { Resolve-GpgPresetPowerShellPath -PowerShellHome $fixtureHome } | Should -Throw '*executable is missing*'
        $fixtureExecutable = Join-Path $fixtureHome 'pwsh.exe'
        Set-Content -LiteralPath $fixtureExecutable -Value 'not an executable'
        Resolve-GpgPresetPowerShellPath -PowerShellHome $fixtureHome | Should -BeExactly $fixtureExecutable
        Resolve-GpgPresetPowerShellPath | Should -BeExactly (Join-Path $PSHOME 'pwsh.exe')
    }
}

Describe 'GPG preset timing contract' {
    # Protects a full BW producer run and reserves time for bounded native probes and signing.
    # Detects a short consumer wait or launcher/task timeout on startup or logon.
    # Needs inert task constructors and mocked GPG/BW operations. Breadcrumb: both task definitions and Invoke-GpgPassphrasePreset.
    It 'covers the producer window on <TriggerClass> without relying on scheduler retries' -ForEach @(
        @{ TriggerClass = 'MSFT_TaskBootTrigger' }, @{ TriggerClass = 'MSFT_TaskLogonTrigger' }
    ) {
        $gpgAction = Get-GpgPresetAction -LauncherPath 'C:\fixture\launcher.exe' -PwshPath 'C:\fixture\pwsh.exe' -ScriptPath 'C:\fixture\Preset.ps1'
        $bwAction = Get-BwAutoUnlockAction -LauncherPath 'C:\fixture\launcher.exe' -PwshPath 'C:\fixture\pwsh.exe' -ScriptPath 'C:\fixture\Unlock.ps1'
        $consumer = Get-GpgPresetTaskDefinition -UserId 'FIXTURE\owner' -Spec $gpgAction -WorkingDirectory 'C:\fixture'
        $producer = Get-BwAutoUnlockTaskDefinition -UserId 'FIXTURE\owner' -Spec $bwAction -WorkingDirectory 'C:\fixture'
        $consumerTrigger = $consumer.Triggers | Where-Object { $_.CimClass.CimClassName -eq $TriggerClass }
        $producerTrigger = $producer.Triggers | Where-Object { $_.CimClass.CimClassName -eq $TriggerClass }
        $producerLimit = ConvertTo-Delay $producer.Settings.ExecutionTimeLimit
        $producerLimit.TotalSeconds | Should -Be 300
        $bwAction.Argument | Should -Match '--timeout 290 --'

        Mock Get-GpgPresetSigningKey { [pscustomobject]@{ Keygrip = ('D' * 40); Fingerprint = ('C' * 40) } }
        Mock Test-GpgPresetSignature { $false }
        Mock Wait-GpgPublishedPassphrase { $script:ConfiguredWait = $WaitSeconds }
        Invoke-GpgPassphrasePreset -Keygrip ('D' * 40) -FromBitwarden -WarningAction SilentlyContinue | Should -Be 1
        Should -Invoke Wait-GpgPublishedPassphrase -Times 1 -Exactly
        $consumerDeadline = (ConvertTo-Delay $consumerTrigger.Delay).TotalSeconds + $script:ConfiguredWait
        $producerDeadline = (ConvertTo-Delay $producerTrigger.Delay).TotalSeconds + $producerLimit.TotalSeconds
        $consumerDeadline | Should -BeGreaterOrEqual $producerDeadline

        $launcher = [regex]::Match($gpgAction.Argument, '--timeout (\d+) --')
        $launcher.Success | Should -BeTrue
        $launcherSeconds = [int]$launcher.Groups[1].Value
        $launcherSeconds | Should -BeGreaterOrEqual ($script:ConfiguredWait + 120)
        (ConvertTo-Delay $consumer.Settings.ExecutionTimeLimit).TotalSeconds | Should -BeGreaterThan $launcherSeconds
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

Describe 'GnuPG applicability and signing proof' {
    # Protects hosts with unset optional Git configuration. Detects treating expected native exit 1 as a failure.
    # Needs native Git and an isolated global config in TestDrive. Breadcrumb: Get-GpgPresetGitConfig.
    It 'handles an absent key without relaxing caller preferences or swallowing malformed settings' {
        $isolated = Join-Path $TestDrive 'fixture-git-config'
        $gitExe = (Get-Command git -CommandType Application | Select-Object -First 1).Source
        $priorGlobal = $env:GIT_CONFIG_GLOBAL
        $priorOverride = $env:GIT_CONFIG
        $priorNoSystem = $env:GIT_CONFIG_NOSYSTEM
        try {
            $env:GIT_CONFIG_GLOBAL = $isolated
            $env:GIT_CONFIG = $null
            $env:GIT_CONFIG_NOSYSTEM = '1'
            $PSNativeCommandUseErrorActionPreference = $true
            $ErrorActionPreference = 'Stop'
            Set-Content -LiteralPath $isolated -Value @('[commit]', '    gpgsign = yes')
            Get-GpgPresetGitConfig -Name 'gpg.format' -GitExecutable $gitExe | Should -BeNullOrEmpty
            $PSNativeCommandUseErrorActionPreference | Should -BeTrue
            Get-GpgPresetGitConfig -Name 'commit.gpgsign' -GitExecutable $gitExe | Should -BeExactly 'true'
            Set-Content -LiteralPath $isolated -Value @('[commit]', '    gpgsign = malformed')
            { Get-GpgPresetGitConfig -Name 'commit.gpgsign' -GitExecutable $gitExe } | Should -Throw '*could not be read*'
        } finally {
            $env:GIT_CONFIG_GLOBAL = $priorGlobal
            $env:GIT_CONFIG = $priorOverride
            $env:GIT_CONFIG_NOSYSTEM = $priorNoSystem
        }
    }

    # Protects the actual local signing key. Detects aggregate uppercase S mislabeling the primary.
    # Needs synthetic colon listings. Breadcrumb: Preset-GpgPassphrase.ps1 Select-GpgSigningKey.
    It 'chooses the sign-capable local subkey over its certification-only primary' {
        $records = @(
            'sec:u:255:22:0000000000000001:1700000000:::u:::cSC:::+::ed25519:::0:'
            "fpr:::::::::$('A' * 40):"
            "grp:::::::::$('B' * 40):"
            'ssb:u:255:22:0000000000000002:1700000000::::::s:::+::ed25519:::0:'
            "fpr:::::::::$('C' * 40):"
            "grp:::::::::$('D' * 40):"
        )
        $actual = @(Select-GpgSigningKey -Lines $records)
        $actual.Count | Should -Be 1
        $actual[0].Keygrip | Should -Be ('D' * 40)
        $actual[0].Fingerprint | Should -Be ('C' * 40)
    }

    # Protects the task's applicability. Detects accepting a token-only device as a disk key.
    # Needs synthetic KEYINFO output. Breadcrumb: Preset-GpgPassphrase.ps1 ConvertFrom-GpgKeyinfoLine.
    It 'admits protected local disk keys and refuses token-only metadata' {
        ConvertFrom-GpgKeyinfoLine -Line "S KEYINFO $('D' * 40) D - - - P - - -" | Should -Be 'P'
        ConvertFrom-GpgKeyinfoLine -Line "S KEYINFO $('D' * 40) T - - - P - - -" | Should -BeNullOrEmpty
    }

    # Protects the exact fingerprint proof. Detects a different working signer or unsuccessful status command.
    # Needs a mock native runner. Breadcrumb: Preset-GpgPassphrase.ps1 Test-GpgPresetSignature.
    It 'requires a successful signature from the expected fingerprint' {
        Mock Invoke-GpgPresetTool { [pscustomobject]@{Success=$true;StdOut="[GNUPG:] SIG_CREATED C 22 10 01 1234 $('C' * 40)"} }
        Test-GpgPresetSignature -SigningKey 'fixture' -Fingerprint ('C' * 40) | Should -BeTrue
        Test-GpgPresetSignature -SigningKey 'fixture' -Fingerprint ('A' * 40) | Should -BeFalse
        Should -Invoke Invoke-GpgPresetTool -Times 2 -Exactly -ParameterFilter {
            $Arguments -contains 'error' -and $Arguments -contains '--status-fd' -and $StandardInput -eq 'PC-AI signing check'
        }
    }
}

Describe 'Published Bitwarden session consumer' {
    BeforeEach {
        $script:SessionPath = Join-Path $TestDrive 'session-fixture'
        Set-Content -LiteralPath $script:SessionPath -Value 'published-fixture-session'
        Mock Get-BitwardenSessionFile { $script:SessionPath }
        Mock Open-CredentialPrivateRead {
            [pscustomobject]@{Text='published-fixture-session';Stream=[IO.MemoryStream]::new()}
        }
        Mock Assert-CredentialPrivateReadCurrent {}
        Mock Get-BwStatusSafe { [pscustomobject]@{status='unlocked'} }
        Mock Invoke-BitwardenCli {
            $env:BW_SESSION | Should -Be 'published-fixture-session'
            [pscustomobject]@{Success=$true;StdOut='[{"name":"GPG Ed25519 Signing Key old","login":{"password":"fixture-wrong"}},{"name":"GPG Ed25519 Signing Key","login":{"password":"fixture-passphrase"}}]'}
        }
    }

    # Protects credentials from command-line telemetry and fuzzy selection. Detects argv leakage or env residue.
    # Needs synthetic session/candidate items. Breadcrumb: Preset-GpgPassphrase.ps1 Read-GpgPublishedPassphrase.
    It 'selects the exact unique title with session only in the child environment' {
        $env:BW_SESSION = 'fixture-prior-session'
        Read-GpgPublishedPassphrase | Should -Be 'fixture-passphrase'
        $env:BW_SESSION | Should -Be 'fixture-prior-session'
        Should -Invoke Invoke-BitwardenCli -Times 1 -Exactly -ParameterFilter {
            ($Arguments -join '|') -ceq 'list|items|--search|GPG Ed25519 Signing Key'
        }
        Should -Invoke Assert-CredentialPrivateReadCurrent -Times 2 -Exactly
    }

    # Protects deterministic vault identity. Detects accepting the first same-title item regardless of ambiguity.
    # Needs conflicting synthetic items. Breadcrumb: Preset-GpgPassphrase.ps1 Read-GpgPublishedPassphrase.
    It 'rejects duplicate titles even if one item lacks a password' {
        Mock Invoke-BitwardenCli {
            [pscustomobject]@{Success=$true;StdOut='[{"name":"GPG Ed25519 Signing Key","login":{"password":"fixture-passphrase"}},{"name":"GPG Ed25519 Signing Key"}]'}
        }
        $env:BW_SESSION = 'fixture-prior-session'
        { Read-GpgPublishedPassphrase } | Should -Throw '*one exact*'
        $env:BW_SESSION | Should -Be 'fixture-prior-session'
    }

    # Protects producer ownership. Detects vault data reads while the published session cannot be authenticated.
    # Needs a mocked locked status. Breadcrumb: Preset-GpgPassphrase.ps1 Read-GpgPublishedPassphrase.
    It 'does not invoke a vault operation when the published session is locked' {
        Mock Get-BwStatusSafe { [pscustomobject]@{status='locked'} }
        Read-GpgPublishedPassphrase | Should -BeNullOrEmpty
        Should -Invoke Invoke-BitwardenCli -Times 0 -Exactly
    }

    # Protects private session custody. Detects a failed ACL/ownership admission falling through to Bitwarden.
    # Needs a mocked refused private read. Breadcrumb: Preset-GpgPassphrase.ps1 Read-GpgPublishedPassphrase.
    It 'fails closed without reading vault data after private input is refused' {
        Mock Open-CredentialPrivateRead { throw 'fixture custody refusal' }
        { Read-GpgPublishedPassphrase } | Should -Throw '*custody refusal*'
        Should -Invoke Get-BwStatusSafe -Times 0 -Exactly
        Should -Invoke Invoke-BitwardenCli -Times 0 -Exactly
    }

    # Protects boot ordering from dependence on service runtime. Detects accepting a missing publication.
    # Needs mock publisher transition and a zero-budget timeout control. Breadcrumb: Wait-GpgPublishedPassphrase.
    It 'waits for publication and stops when its wait budget is exhausted' {
        $script:reads = 0
        Mock Read-GpgPublishedPassphrase { if (++$script:reads -gt 1) { 'fixture-passphrase' } }
        Mock Start-Sleep {}
        Wait-GpgPublishedPassphrase -WaitSeconds 1 | Should -Be 'fixture-passphrase'
        Should -Invoke Read-GpgPublishedPassphrase -Exactly -Times 2
        $script:reads = 0
        Wait-GpgPublishedPassphrase -WaitSeconds 0 | Should -BeNullOrEmpty
        $script:reads | Should -Be 1
    }
}

Describe 'Preset and credential cache ordering' {
    BeforeEach {
        Mock Get-GpgPresetSigningKey { [pscustomobject]@{Keygrip=('D' * 40);Fingerprint=('C' * 40)} }
        Mock Wait-GpgPublishedPassphrase { 'fixture-passphrase' }
        Mock Get-GpgCachedPassphrase { throw 'Credential Manager is outside the fixture' }
        Mock Invoke-GpgPresetTool { [pscustomobject]@{ Success = $true } }
        Mock Save-GpgVerifiedPassphrase {}
        $script:signatureCalls = 0
    }

    # Protects the persistent cache and the scheduler failure signal. Detects a cache write on failed signing.
    # Needs fake GnuPG and a fake published passphrase. Breadcrumb: Invoke-GpgPassphrasePreset.
    It 'returns nonzero and prevents cache writes when the preset cannot sign' {
        Mock Test-GpgPresetSignature { $false }
        Invoke-GpgPassphrasePreset -Keygrip ('D' * 40) -FromBitwarden -WarningAction SilentlyContinue | Should -Be 1
        Should -Invoke Save-GpgVerifiedPassphrase -Exactly -Times 0
        Should -Invoke Invoke-GpgPresetTool -Exactly -Times 1 -ParameterFilter { $Arguments -contains '--forget' }
    }

    # Protects the verified cache route. Detects omitting the cache write or moving it before signature proof.
    # Needs ordered synthetic signature results. Breadcrumb: Invoke-GpgPassphrasePreset.
    It 'writes the key-specific cache only after signature verification passes' {
        Mock Test-GpgPresetSignature { ++$script:signatureCalls -eq 2 }
        Mock Save-GpgVerifiedPassphrase {
            $script:signatureCalls | Should -Be 2
            $Keygrip | Should -Be ('D' * 40)
        }
        Invoke-GpgPassphrasePreset -Keygrip ('D' * 40) -FromBitwarden | Should -Be 0
        Should -Invoke Save-GpgVerifiedPassphrase -Exactly -Times 1
    }

    # Protects an already working agent cache. Detects unnecessarily replacing it or reading the vault.
    # Needs a mocked valid signature. Breadcrumb: Invoke-GpgPassphrasePreset.
    It 'leaves an already verified signing key alone' {
        Mock Test-GpgPresetSignature { $true }
        Invoke-GpgPassphrasePreset -Keygrip ('D' * 40) -FromBitwarden | Should -Be 0
        Should -Invoke Wait-GpgPublishedPassphrase -Exactly -Times 0
        Should -Invoke Invoke-GpgPresetTool -Exactly -Times 0
        Should -Invoke Save-GpgVerifiedPassphrase -Exactly -Times 0
    }

    # Protects the input delimiter and byte budget. Detects sending a truncated secret to GnuPG.
    # Needs synthetic passphrases and a mocked native runner. Breadcrumb: Invoke-GpgPassphrasePreset.
    It 'rejects <Case> before sending a passphrase to GnuPG' -ForEach @(
        @{ Case = 'embedded NUL'; Payload = ('first' + [char]0 + 'rest') },
        @{ Case = 'overlong UTF-8 input'; Payload = ([string][char]0x20ac * 166) }
    ) {
        Mock Test-GpgPresetSignature { $false }
        Mock Wait-GpgPublishedPassphrase { $Payload }
        Invoke-GpgPassphrasePreset -Keygrip ('D' * 40) -FromBitwarden -WarningAction SilentlyContinue | Should -Be 1
        Should -Invoke Invoke-GpgPresetTool -Exactly -Times 0
        Should -Invoke Save-GpgVerifiedPassphrase -Exactly -Times 0
    }

    # Protects the valid upper boundary. Detects rejecting or shortening 497 bytes plus CRLF.
    # Needs a mocked signer and exact native argument recorder. Breadcrumb: Invoke-GpgPassphrasePreset.
    It 'passes exactly 499 bytes to GnuPG at the accepted boundary' {
        Mock Wait-GpgPublishedPassphrase { 'a' * 497 }
        Mock Test-GpgPresetSignature { ++$script:signatureCalls -eq 2 }
        Invoke-GpgPassphrasePreset -Keygrip ('D' * 40) -FromBitwarden | Should -Be 0
        Should -Invoke Invoke-GpgPresetTool -Exactly -Times 1 -ParameterFilter {
            $Arguments -contains '--preset' -and [Text.Encoding]::UTF8.GetByteCount($StandardInput) -eq 499 -and
                $StandardInput.EndsWith([string][char]13 + [char]10)
        }
    }

    # Protects preview from credential access or native processes. Detects side effects before CLI preview.
    # Needs mocked operations. Breadcrumb: Invoke-GpgPassphrasePreset and Invoke-GpgPresetRegistration.
    It 'dry-runs both entry points without inspecting keys, credentials or Task Scheduler' {
        Mock Get-GpgHostFacts { throw 'Unmocked host inspection' }
        Mock Get-GpgPresetExistingTask { throw 'Unmocked task inspection' }
        Invoke-GpgPassphrasePreset -DryRun | Should -Be 0
        Invoke-GpgPresetRegistration -DryRun
        Invoke-GpgPresetRegistration -WhatIf -Unregister
        Should -Invoke Get-GpgPresetSigningKey -Exactly -Times 0
        Should -Invoke Get-GpgHostFacts -Exactly -Times 0
        Should -Invoke Get-GpgPresetExistingTask -Exactly -Times 0
        Should -Invoke Wait-GpgPublishedPassphrase -Exactly -Times 0
    }
}

Describe 'Task backup before replacement' {
    BeforeEach {
        $script:backupFolder = Join-Path $TestDrive 'task-backups'
        $null = New-Item -Path $script:backupFolder -ItemType Directory -Force
        Mock Export-ScheduledTask { '<Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task"><Actions><Exec><Command>fixture.exe</Command></Exec></Actions></Task>' }
        Mock Write-BitwardenPrivateFile { [IO.File]::WriteAllText($LiteralPath,$Value) }
        Mock Open-CredentialPrivateRead {
            [pscustomobject]@{Text=[IO.File]::ReadAllText($Path);Stream=[IO.MemoryStream]::new()}
        }
        Mock Assert-CredentialPrivateReadCurrent {}
    }

    # Protects existing rollback points. Detects reusing the same name or skipping readback.
    # Needs synthetic XML, mocked private writer, and TestDrive. Breadcrumb: Save-GpgPresetTaskBackup.
    It 'retains two distinct verified backups without changing the first snapshot' {
        $first = Save-GpgPresetTaskBackup -TaskName 'fixture' -Directory $script:backupFolder
        $original = [IO.File]::ReadAllText($first)
        $second = Save-GpgPresetTaskBackup -TaskName 'fixture' -Directory $script:backupFolder
        $second | Should -Not -Be $first
        [IO.File]::ReadAllText($first) | Should -BeExactly $original
        [IO.File]::ReadAllText($second) | Should -BeExactly $original
        Should -Invoke Assert-CredentialPrivateReadCurrent -Exactly -Times 2
    }

    # Protects restart/rollback data. Detects treating nonterminating task-export errors as a backup.
    # Needs a failed mocked export. Breadcrumb: Save-GpgPresetTaskBackup.
    It 'does not create a backup when export fails' {
        Mock Export-ScheduledTask { Write-Error 'synthetic export failure' }
        { Save-GpgPresetTaskBackup -TaskName 'fixture' -Directory $script:backupFolder } | Should -Throw '*synthetic export failure*'
        Should -Invoke Write-BitwardenPrivateFile -Exactly -Times 0
    }

    # Protects backup verification. Detects continuing with changed readback from a successfully written file.
    # Needs a readback mismatch fixture. Breadcrumb: Save-GpgPresetTaskBackup.
    It 'rejects a backup that does not match the exported task' {
        Mock Open-CredentialPrivateRead { [pscustomobject]@{Text='fixture-corrupt';Stream=[IO.MemoryStream]::new()} }
        { Save-GpgPresetTaskBackup -TaskName 'fixture' -Directory $script:backupFolder } | Should -Throw '*readback*'
    }

    # Protects live task rollback. Detects removing a task before its verified backup has completed.
    # Needs mocked task lookup, backup and deletion routes. Breadcrumb: Invoke-GpgPresetRegistration.
    It 'does not unregister an existing task when its backup fails' {
        Mock Get-GpgPresetExistingTask { [pscustomobject]@{ TaskName = 'fixture' } }
        Mock Save-GpgPresetTaskBackup { throw 'fixture backup failure' }
        Mock Unregister-ScheduledTask { throw 'Unmocked scheduler mutation' }
        { Invoke-GpgPresetRegistration -Unregister -Confirm:$false } | Should -Throw '*fixture backup failure*'
        Should -Invoke Unregister-ScheduledTask -Exactly -Times 0
    }

    # Protects the existing registration. Detects overwriting it after a backup gate failure.
    # Needs fake host facts and registration boundaries. Breadcrumb: Invoke-GpgPresetRegistration.
    It 'does not replace an existing task when its backup fails' {
        Mock Get-GpgHostFacts { [pscustomobject]@{GpgFormat='openpgp';CommitGpgSign='true';SigningKey='fixture';SecretKeyPresent=$true;Protection='P'} }
        Mock Resolve-GpgTaskLauncher { 'C:\fixture\launcher.exe' }
        Mock Get-GpgPresetExistingTask { [pscustomobject]@{ TaskName = 'fixture'; State = 'Ready' } }
        Mock Save-GpgPresetTaskBackup { throw 'fixture backup failure' }
        Mock Register-GpgPresetTaskDefinition { throw 'Unmocked scheduler mutation' }
        { Invoke-GpgPresetRegistration -NoStart -Confirm:$false } | Should -Throw '*fixture backup failure*'
        Should -Invoke Register-GpgPresetTaskDefinition -Exactly -Times 0
    }
}
