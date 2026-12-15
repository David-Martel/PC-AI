#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }
<#
    Why these tests exist: the fleet RDP diagnostics read Bitwarden, run probes and network logons against hosts,
    change LSA policy (Restricted Admin) and classify logon traces that contain the owner's Microsoft account. A wrong
    verdict sends the owner down the wrong fix; an unredacted trace leaks the account name; a WhatIf that still writes
    breaks the owner-approval gate. Stored TERMSRV/* credentials and .rdp files are headscale-ops' job and are not
    written here. Every vault read, SSH call and network logon is mocked; the manifests live under TestDrive. Fixture identities are synthetic
    (example.invalid, all-zero GUIDs). Runbook: docs/windows-fleet-rdp.md. Code: Tools/SystemScripts/Machine/MachineCredentials.psm1.
#>

Describe 'MachineCredentials fleet RDP tooling' {
    BeforeAll {
        $script:MachineDir = Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine'
        $script:Module = Import-Module (Join-Path $script:MachineDir 'MachineCredentials.psm1') -Force -PassThru
        $script:Root = Join-Path $TestDrive 'machine'
        $null = New-Item -ItemType Directory -Path $script:Root -Force
        & $script:Module { param($Root) $script:MachineCredentialRoot = $Root } $script:Root

        $script:Msa = 'owner@example.invalid'
        $script:BaseManifest = [ordered]@{
            'minisforum-ms01' = [ordered]@{ itemId = '00000000-0000-4000-8000-000000000001'; name = 'linux login'; username = 'fixture-user'; status = 'active' }
            'dtm-work'        = [ordered]@{ itemId = '00000000-0000-4000-8000-000000000002'; name = 'dtm-work fleet-rdp'; username = 'DTM-WORK\fleet-rdp'
                host = 'dtm-work'; sshAlias = 'dtm-work-ts'; status = 'active-fleet-rdp'
            }
            'dtm-work-msa'    = [ordered]@{ itemId = '00000000-0000-4000-8000-000000000003'; name = 'dtm-microsoft'; username = $script:Msa
                rdpUserName = "MicrosoftAccount\$($script:Msa)"; host = 'dtm-work'
                sshAlias = 'dtm-work-ts'; status = 'msa'
            }
        }
        $script:VaultItems = @{
            '00000000-0000-4000-8000-000000000002' = @{ type = 1; login = @{ username = 'DTM-WORK\fleet-rdp'; password = 'synthetic-fleet' } } # pragma: allowlist secret (nonsecret fixture)
            '00000000-0000-4000-8000-000000000003' = @{ type = 1; login = @{ username = 'owner@example.invalid'; password = 'synthetic-msa' } } # pragma: allowlist secret (nonsecret fixture)
        }
        function Set-FixtureManifest {
            param([Parameter(Mandatory)]$Manifest)
            $Manifest | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $script:Root 'rdp-credentials.json') -Encoding utf8
        }
    }

    BeforeEach {
        Set-FixtureManifest -Manifest $script:BaseManifest
        Mock -ModuleName MachineCredentials Invoke-MachineBwCommand { $script:VaultItems[[string]$Arguments[2]] | ConvertTo-Json -Depth 4 }
    }

    Describe 'RDP credential references' {
        # Protects: the reference model carries the vault item and accounts only; connection addresses, TERMSRV/*
        #   targets and .rdp files belong to headscale-ops Set-FleetRdpClient.ps1, and this module must not write them.
        # Detects: a second writer reintroduced here, fighting headscale-ops' bare/.vpn name split (the reversed
        #   convention shipped in #531 and removed in its follow-up).
        # Needs: Pester 5, TestDrive; no vault or network.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Resolve-MachineRdpProfile, Export-ModuleMember
        It 'resolves vault references without addresses and exports no TERMSRV or .rdp writer' {
            $p = InModuleScope MachineCredentials { Resolve-MachineRdpProfile -Name 'dtm-work-msa' }
            $p.RdpUserName | Should -BeExactly 'MicrosoftAccount\owner@example.invalid'
            $p.Host | Should -BeExactly 'dtm-work'
            @($p.PSObject.Properties.Name) | Should -Not -Contain 'Address'
            @($p.PSObject.Properties.Name) | Should -Not -Contain 'Target'
            @($p.PSObject.Properties.Name) | Should -Not -Contain 'RdpFile'
            $exported = @($script:Module.ExportedFunctions.Keys)
            $exported | Should -Not -Contain 'Set-MachineRdpStoredCredential'
            $exported | Should -Not -Contain 'New-MachineRdpProfile'
            $exported | Should -Not -Contain 'Start-MachineDesktop'
            $source = Get-Content -LiteralPath (Join-Path $script:MachineDir 'MachineCredentials.psm1') -Raw
            $source | Should -Not -Match 'CredWrite|CredDelete|cmdkey'
        }

        # Protects: the GNOME entry without a host still resolves for reference lookups.
        # Detects: a manifest entry without host or sshAlias failing to load.
        # Needs: Pester 5, TestDrive; no vault or network.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpCredential
        It 'keeps the host-less minisforum-ms01 entry readable' {
            $r = Get-MachineRdpCredential -Profile 'minisforum-ms01'
            $r.Username | Should -BeExactly 'fixture-user'
            $r.Host | Should -BeNullOrEmpty
        }
    }

    Describe 'Get-MachineRdpCredential' {
        # Protects: the PSCredential carries rdpUserName while the vault check uses the bare Bitwarden username.
        # Detects: storing the bare e-mail would make mstsc offer a local account name instead of MicrosoftAccount\<msa>.
        # Needs: Pester 5; Invoke-MachineBwCommand mocked with a synthetic login item.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpCredential
        It 'returns the rdpUserName and the vault password for an MSA profile' {
            $c = Get-MachineRdpCredential -Profile 'dtm-work-msa' -AsCredential
            $c.UserName | Should -BeExactly 'MicrosoftAccount\owner@example.invalid'
            $c.GetNetworkCredential().Password | Should -BeExactly 'synthetic-msa'
            Should -Invoke -ModuleName MachineCredentials Invoke-MachineBwCommand -Times 1 -Exactly -ParameterFilter { $Arguments[2] -eq '00000000-0000-4000-8000-000000000003' }
        }

        # Protects: the Bitwarden login username must match the manifest exactly (case-sensitive).
        # Detects: a renamed or swapped vault item would otherwise push the wrong password to a host.
        # Needs: Pester 5; Invoke-MachineBwCommand mocked with a mismatched login item.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineLoginFromVault
        It 'throws when the vault username differs from the manifest, even only by case' {
            Mock -ModuleName MachineCredentials Invoke-MachineBwCommand { @{ type = 1; login = @{ username = 'Owner@example.invalid'; password = 'synthetic-msa' } } | ConvertTo-Json } # pragma: allowlist secret (nonsecret fixture)
            { Get-MachineRdpCredential -Profile 'dtm-work-msa' -AsCredential } | Should -Throw '*missing or mismatched*'
        }

        # Protects: only Bitwarden login items (type 1) with a password are accepted.
        # Detects: a secure note or an empty password being stored as an RDP credential.
        # Needs: Pester 5; Invoke-MachineBwCommand mocked with a non-login item.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineLoginFromVault
        It 'throws for a non-login vault item' {
            Mock -ModuleName MachineCredentials Invoke-MachineBwCommand { @{ type = 2; notes = 'x' } | ConvertTo-Json }
            { Get-MachineRdpCredential -Profile 'dtm-work' -AsCredential } | Should -Throw '*missing or mismatched*'
        }
    }

    Describe 'Readiness verdicts' {
        BeforeAll {
            $script:Now = [datetime]'2026-12-10'
            $script:GoodProbe = '{"Host":"FIXTURE-HOST","RdpEnabled":true,"Port":3389,"NlaEnabled":true,"NlaSource":"policy","FirewallInboundEnabled":3,"DavidSource":"MicrosoftAccount","DavidInRemoteDesktopUsers":true,"DavidInAdministrators":true,"FleetRdpPresent":true,"FleetRdpEnabled":true,"FleetRdpPasswordSet":"2026-12-04","FleetRdpInRemoteDesktopUsers":true,"FleetRdpInAdministrators":true,"RemoteDesktopUsers":"david,fleet-rdp,<msa>","DisableRestrictedAdmin":0,"CertExpires":"2027-06-03","ConsoleUser":""}'
            function Get-Verdict {
                param([hashtable]$Change = @{})
                $probe = $script:GoodProbe | ConvertFrom-Json
                foreach ($k in $Change.Keys) { $probe.$k = $Change[$k] }
                InModuleScope MachineCredentials -Parameters @{ P = $probe; N = $script:Now } { param($P, $N) Get-MachineRdpReadinessVerdict -Probe $P -SshAlias 'fixture' -Now $N }
            }
            function Get-Check { param($Result, $Name) ($Result.Checks | Where-Object Check -eq $Name).Verdict }
        }

        # Protects: a host configured like dtm-work after the fix passes every check.
        # Detects: a verdict rule that warns or fails on a known-good configuration.
        # Needs: Pester 5; canned probe JSON.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpReadinessVerdict
        It 'passes every check for a ready MSA host' {
            $r = Get-Verdict
            $r.Overall | Should -Be 'Pass'
            @($r.Checks).Count | Should -Be 9
            @($r.Checks | Where-Object Verdict -ne 'Pass') | Should -BeNullOrEmpty
        }

        # Protects: an MSA-linked host without DisableRestrictedAdmin=0 warns; a local-account host does not need it.
        # Detects: missing the cause of Winlogon 1326 for MSA logons, or nagging hosts that cannot hit it.
        # Needs: Pester 5; canned probe JSON.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpReadinessVerdict
        It 'warns about Restricted Admin only when david is MSA-linked' {
            Get-Check (Get-Verdict @{ DisableRestrictedAdmin = 'absent' }) 'RestrictedAdmin' | Should -Be 'Warn'
            $local = Get-Verdict @{ DisableRestrictedAdmin = 'absent'; DavidSource = 'Local' }
            Get-Check $local 'RestrictedAdmin' | Should -Be 'Pass'
            Get-Check $local 'DavidMsaLinked' | Should -Be 'Warn'
        }

        # Protects: blocking conditions fail and make the overall verdict Fail.
        # Detects: a disabled listener, closed firewall, NLA off, disabled fleet-rdp or expired certificate reported as ready.
        # Needs: Pester 5; canned probe JSON.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpReadinessVerdict
        It 'fails RDP disabled, no firewall rule, NLA off, a disabled fleet-rdp and an expired certificate' {
            $r = Get-Verdict @{ RdpEnabled = $false; FirewallInboundEnabled = 0; NlaEnabled = $false; FleetRdpEnabled = $false; CertExpires = '2026-12-01'; DavidInRemoteDesktopUsers = $false; DavidInAdministrators = $false }
            $r.Overall | Should -Be 'Fail'
            foreach ($name in 'RdpEnabled', 'FirewallInbound', 'Nla', 'FleetRdpAccount', 'CertExpiry', 'DavidRemoteAccess') { Get-Check $r $name | Should -Be 'Fail' -Because $name }
        }

        # Protects: a certificate within 30 days and a signed-in console user warn; an absent fleet-rdp account passes.
        # Detects: an RDP session that would disconnect a signed-in user without warning, an imminent cert expiry, or a
        #   verdict that pushes the owner to create local accounts (owner decision 2026-12-10: no new local accounts).
        # Needs: Pester 5; canned probe JSON.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpReadinessVerdict
        It 'warns about a near certificate expiry and a console user, with e-mails sanitized, and accepts no fleet-rdp' {
            $r = Get-Verdict @{ CertExpires = '2026-12-31'; FleetRdpPresent = $false; ConsoleUser = 'owner@example.invalid' }
            $r.Overall | Should -Be 'Warn'
            foreach ($name in 'CertExpiry', 'ConsoleUser') { Get-Check $r $name | Should -Be 'Warn' -Because $name }
            Get-Check $r 'FleetRdpAccount' | Should -Be 'Pass'
            ($r.Checks | Where-Object Check -eq 'ConsoleUser').Detail | Should -Not -Match 'example\.invalid'
        }

        # Protects: readiness does not disclose identity fields from an older probe response.
        # Detects: returning the console principal, certificate subject or remote access group roster in the verdict.
        # Needs: Pester 5 and synthetic legacy probe JSON. No remote transport.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpReadinessVerdict
        It 'preserves legacy occupancy warnings without forwarding identity fields' {
            $probe = $script:GoodProbe | ConvertFrom-Json
            $probe.ConsoleUser = 'CONSOLE-IDENTITY-FIXTURE'
            $probe.RemoteDesktopUsers = 'GROUP-MEMBER-FIXTURE'
            $probe | Add-Member -NotePropertyName CertSubject -NotePropertyValue 'CERT-SUBJECT-FIXTURE'
            $probe | Add-Member -NotePropertyName ExtraIdentity -NotePropertyValue 'OTHER-IDENTITY-FIXTURE'
            $result = InModuleScope MachineCredentials -Parameters @{ P = $probe; N = $script:Now } {
                param($P, $N) Get-MachineRdpReadinessVerdict -Probe $P -SshAlias 'fixture' -Now $N
            }
            Get-Check $result 'ConsoleUser' | Should -Be 'Warn'
            $result.Probe.ConsoleOccupied | Should -BeTrue
            $result.Host | Should -Be 'FIXTURE-HOST'
            ($result | ConvertTo-Json -Depth 8) | Should -Not -Match 'CONSOLE-IDENTITY-FIXTURE|GROUP-MEMBER-FIXTURE|CERT-SUBJECT-FIXTURE|OTHER-IDENTITY-FIXTURE'
        }

        # Protects: occupancy information cannot be inferred from an unavailable current probe field.
        # Detects: missing evidence reported as an empty console, or a legacy field overriding the current field.
        # Needs: Pester 5 and synthetic current probe JSON. No remote transport.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpReadinessVerdict
        It 'honors explicit current occupancy evidence and warns when it is unknown' {
            $probe = $script:GoodProbe | ConvertFrom-Json
            $probe.ConsoleUser = 'STALE-CONSOLE-FIXTURE'
            $probe | Add-Member -NotePropertyName ConsoleOccupied -NotePropertyValue $false
            $result = InModuleScope MachineCredentials -Parameters @{ P = $probe; N = $script:Now } {
                param($P, $N) Get-MachineRdpReadinessVerdict -Probe $P -SshAlias 'fixture' -Now $N
            }
            Get-Check $result 'ConsoleUser' | Should -Be 'Pass'
            $result.Probe.ConsoleOccupied | Should -BeFalse

            $probe.ConsoleOccupied = $null
            $result = InModuleScope MachineCredentials -Parameters @{ P = $probe; N = $script:Now } {
                param($P, $N) Get-MachineRdpReadinessVerdict -Probe $P -SshAlias 'fixture' -Now $N
            }
            Get-Check $result 'ConsoleUser' | Should -Be 'Warn'
            ($result.Checks | Where-Object Check -eq 'ConsoleUser').Detail | Should -Match 'unknown'
            $result.Probe.ConsoleOccupied | Should -BeNullOrEmpty
        }

        # Protects: the remote probe reports occupancy and certificate expiry without returning identities.
        # Detects: direct identity fields shipped over SSH before the local verdict can filter them.
        # Needs: Pester 5 and the remote probe source text. The probe is not executed.
        # Breadcrumb: Tools/SystemScripts/Machine/RdpReadinessProbe.ps1
        It 'omits identity fields from the remote probe JSON projection' {
            $source = Get-Content -LiteralPath (Join-Path $script:MachineDir 'RdpReadinessProbe.ps1') -Raw
            $source | Should -Match '(?m)^\s*ConsoleOccupied\s*='
            $source | Should -Match '(?m)^\s*CertExpires\s*='
            $source | Should -Not -Match '(?m)^\s*(?:ConsoleUser|RemoteDesktopUsers|CertSubject)\s*='
        }

        # Protects: Test-MachineRdpReadiness sends the repo probe and rejects option-like SSH aliases.
        # Detects: a stale inline probe, or an alias such as -oProxyCommand=... reaching ssh as an option.
        # Needs: Pester 5; remote invoker mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Test-MachineRdpReadiness; RdpReadinessProbe.ps1
        It 'runs the repo probe through the remote invoker and validates the alias' {
            Mock -ModuleName MachineCredentials Invoke-MachineRdpRemoteScript { $script:GoodProbe }
            (Test-MachineRdpReadiness -SshAlias 'dtm-work-ts').Overall | Should -Be 'Pass'
            Should -Invoke -ModuleName MachineCredentials Invoke-MachineRdpRemoteScript -Times 1 -Exactly -ParameterFilter { $SshAlias -eq 'dtm-work-ts' -and $Script -match 'fDenyTSConnections' -and $Script -match 'DisableRestrictedAdmin' }
            { Test-MachineRdpReadiness -SshAlias '-oProxyCommand=calc' } | Should -Throw
        }

        # Protects: the probe never emits the local part of an MSA group member.
        # Detects: the earlier '@.*' replacement that kept "<name>@<msa>" in public reports.
        # Needs: Pester 5; probe source text only (not executed).
        # Breadcrumb: Tools/SystemScripts/Machine/RdpReadinessProbe.ps1 ConvertTo-ProbeName
        It 'replaces a whole MSA member name in the probe, not just its domain' {
            $source = Get-Content -LiteralPath (Join-Path $script:MachineDir 'RdpReadinessProbe.ps1') -Raw
            $ast = [Management.Automation.Language.Parser]::ParseInput($source, [ref]$null, [ref]$null)
            $fn = $ast.Find({ param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'ConvertTo-ProbeName' }, $true)
            . ([scriptblock]::Create($fn.Extent.Text))
            ConvertTo-ProbeName 'MicrosoftAccount\owner@example.invalid' | Should -BeExactly '<msa>'
            ConvertTo-ProbeName 'FIXTURE-HOST\david' | Should -BeExactly 'david'
        }
    }

    Describe 'Remote invocation over SSH' {
        # Protects: the ssh call uses BatchMode, the alias and an encoded powershell command; CLIXML noise is dropped.
        # Detects: an interactive password prompt hanging automation, or progress CLIXML parsed as the result.
        # Needs: Pester 5; ssh mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Invoke-MachineRdpRemoteScript
        It 'encodes a compressed script, filters CLIXML and returns the JSON line' {
            Mock -ModuleName MachineCredentials ssh { $global:LASTEXITCODE = 0; '#< CLIXML'; '<Objs Version="1.1.0.1"><Obj S="progress" /></Objs>'; '{"ok":true}' }
            $json = InModuleScope MachineCredentials { Invoke-MachineRdpRemoteScript -SshAlias 'fixture-host' -Script "# comment`n  'payload-marker' | Write-Output" }
            $json | Should -BeExactly '{"ok":true}'
            Should -Invoke -ModuleName MachineCredentials ssh -Times 1 -Exactly -ParameterFilter {
                $all = @($args)
                $all -contains 'BatchMode=yes' -and $all -contains 'fixture-host' -and $all[-1] -like 'powershell -NoProfile -NonInteractive -EncodedCommand *'
            }
        }

        # Protects: the gzip bootstrap decodes back to the comment-stripped script.
        # Detects: a payload the remote Windows PowerShell cannot reconstruct.
        # Needs: Pester 5; ssh mocked to capture the command.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Invoke-MachineRdpRemoteScript
        It 'round-trips the script through the encoded bootstrap' {
            Mock -ModuleName MachineCredentials ssh { $global:LASTEXITCODE = 0; $script:Captured = $args[-1]; '{}' }
            $null = InModuleScope MachineCredentials { Invoke-MachineRdpRemoteScript -SshAlias 'fixture-host' -Script "# comment`n  'payload-marker' | Write-Output" }
            $bootstrap = [Text.Encoding]::Unicode.GetString([Convert]::FromBase64String(($script:Captured -split ' ')[-1]))
            $bootstrap | Should -Match "^\`$ProgressPreference='SilentlyContinue'"
            $payload = [regex]::Match($bootstrap, "FromBase64String\('([^']+)'\)").Groups[1].Value
            $gz = [IO.Compression.GZipStream]::new([IO.MemoryStream]::new([Convert]::FromBase64String($payload)), [IO.Compression.CompressionMode]::Decompress)
            [IO.StreamReader]::new($gz).ReadToEnd() | Should -BeExactly "'payload-marker' | Write-Output"
        }

        # Protects: an SSH failure throws, and its message carries no e-mail address.
        # Detects: a failed probe treated as ready, or an MSA name copied into a report.
        # Needs: Pester 5; ssh mocked to fail.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Invoke-MachineRdpRemoteScript
        It 'throws a sanitized error when ssh fails' {
            Mock -ModuleName MachineCredentials ssh { $global:LASTEXITCODE = 255; 'Permission denied for owner@example.invalid' }
            { InModuleScope MachineCredentials { Invoke-MachineRdpRemoteScript -SshAlias 'fixture-host' -Script 'x' } } | Should -Throw '*exit code 255*<msa>*'
        }
    }

    Describe 'Test-MachineMsaCachedVerifier' {
        BeforeEach {
            # Wrong password (the vault password plus a suffix) is rejected; the vault password follows $script:VerifierAnswer.
            $script:VerifierAnswer = 'Accepted'
            Mock -ModuleName MachineCredentials Invoke-MachineSmbLogonProbe {
                if ($Credential.GetNetworkCredential().Password -ceq 'synthetic-msa') { [pscustomobject]@{ Outcome = $script:VerifierAnswer; Detail = 'fixture' } }
                else { [pscustomobject]@{ Outcome = 'Rejected'; Detail = 'The user name or password is incorrect.' } }
            }
        }

        # Protects: the negative control runs first with a wrong password, and an accepted vault password means Present.
        # Detects: a test that reports a verifier without proving the host rejects a wrong password (a check that cannot fail).
        # Needs: Pester 5; vault and SMB logon wrapper mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Test-MachineMsaCachedVerifier, Get-MachineMsaVerifierVerdict
        It 'reports Present after the wrong-password control is rejected and the vault password is accepted' {
            $r = Test-MachineMsaCachedVerifier -Profile 'dtm-work-msa'
            $r.ComputerName | Should -Be 'dtm-work'
            $r.NegativeControl | Should -Be 'Rejected'
            $r.Verifier | Should -Be 'Present'
            Should -Invoke -ModuleName MachineCredentials Invoke-MachineSmbLogonProbe -Times 2 -Exactly -ParameterFilter { $Credential.UserName -ceq 'MicrosoftAccount\owner@example.invalid' }
            Should -Invoke -ModuleName MachineCredentials Invoke-MachineSmbLogonProbe -Times 1 -Exactly -ParameterFilter { $Credential.GetNetworkCredential().Password -ceq 'synthetic-msax' }
        }

        # Protects: both passwords rejected means Absent, the state where MSA RDP into the david profile cannot pass NLA.
        # Detects: a host without a cached verifier (dtm-p1gen9, dtm-p1gen7 on 2026-12-10) reported as usable.
        # Needs: Pester 5; vault and SMB logon wrapper mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineMsaVerifierVerdict
        It 'reports Absent for each listed host when the vault password is also rejected' {
            $script:VerifierAnswer = 'Rejected'
            $r = @(Test-MachineMsaCachedVerifier -Profile 'dtm-work-msa' -ComputerName 'host-a', 'host-b')
            $r.ComputerName | Should -Be @('host-a', 'host-b')
            $r.Verifier | Should -Be @('Absent', 'Absent')
        }

        # Protects: an accepted wrong password makes the result Inconclusive and skips the real attempt.
        # Detects: guest or anonymous access being mistaken for a cached verifier.
        # Needs: Pester 5; SMB logon wrapper mocked to accept everything.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Test-MachineMsaCachedVerifier
        It 'is Inconclusive when the negative control is not rejected' {
            Mock -ModuleName MachineCredentials Invoke-MachineSmbLogonProbe { [pscustomobject]@{ Outcome = 'Accepted'; Detail = 'fixture' } }
            (Test-MachineMsaCachedVerifier -Profile 'dtm-work-msa').Verifier | Should -Be 'Inconclusive'
            Should -Invoke -ModuleName MachineCredentials Invoke-MachineSmbLogonProbe -Times 1 -Exactly
        }

        # Protects: an unreachable SMB port is reported as Unreachable, not Absent.
        # Detects: a firewall or offline host being misread as a missing verifier.
        # Needs: Pester 5; SMB logon wrapper mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineMsaVerifierVerdict
        It 'reports Unreachable when TCP 445 does not answer' {
            Mock -ModuleName MachineCredentials Invoke-MachineSmbLogonProbe { [pscustomobject]@{ Outcome = 'Unreachable'; Detail = 'fixture' } }
            (Test-MachineMsaCachedVerifier -Profile 'dtm-work-msa').Verifier | Should -Be 'Unreachable'
        }
    }

    Describe 'Set-MachineRdpRestrictedAdmin' {
        BeforeEach {
            # Any remote call a test did not arrange for is a failure, not a silent pass.
            Mock -ModuleName MachineCredentials Invoke-MachineRdpRemoteScript { throw 'unexpected remote call' }
        }

        # Protects: -WhatIf makes no SSH call.
        # Detects: a preview that changes LSA policy on a host without owner approval.
        # Needs: Pester 5; remote invoker mocked (throws if called).
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Set-MachineRdpRestrictedAdmin
        It 'does not contact the host under -WhatIf' {
            Set-MachineRdpRestrictedAdmin -SshAlias 'fixture-host' -Enable -WhatIf
            Should -Invoke -ModuleName MachineCredentials Invoke-MachineRdpRemoteScript -Times 0 -Exactly
        }

        # Protects: -Enable writes DWORD 0 and the result records the previous and current value; -Disable removes the value.
        # Detects: an enable that writes the wrong value, or a change with no record of what it replaced.
        # Needs: Pester 5; remote invoker mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Set-MachineRdpRestrictedAdmin
        It 'records the previous value for -Enable and removes the value for -Disable' {
            Mock -ModuleName MachineCredentials Invoke-MachineRdpRemoteScript { '{"Host":"FIXTURE-HOST","Previous":"absent","Current":"0"}' }
            $r = Set-MachineRdpRestrictedAdmin -SshAlias 'fixture-host' -Enable -Confirm:$false
            $r.Previous | Should -Be 'absent'
            $r.Current | Should -Be '0'
            Should -Invoke -ModuleName MachineCredentials Invoke-MachineRdpRemoteScript -Times 1 -Exactly -ParameterFilter { $Script -match 'if \(\$true\) \{ New-ItemProperty .*-PropertyType DWord -Value 0' }
            $null = Set-MachineRdpRestrictedAdmin -SshAlias 'fixture-host' -Disable -Confirm:$false
            Should -Invoke -ModuleName MachineCredentials Invoke-MachineRdpRemoteScript -Times 1 -Exactly -ParameterFilter { $Script -match 'if \(\$false\)' -and $Script -match 'Remove-ItemProperty' }
        }

        # Protects: a non-elevated SSH session is reported as an error, not as success.
        # Detects: a silent no-op that leaves the owner believing Restricted Admin is enabled.
        # Needs: Pester 5; remote invoker mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Set-MachineRdpRestrictedAdmin
        It 'throws when the remote session is not elevated' {
            Mock -ModuleName MachineCredentials Invoke-MachineRdpRemoteScript { '{"Host":"FIXTURE-HOST","Error":"not elevated"}' }
            { Set-MachineRdpRestrictedAdmin -SshAlias 'fixture-host' -Enable -Confirm:$false } | Should -Throw '*not elevated*'
        }
    }

    Describe 'Logon trace extraction' {
        BeforeAll {
            function ConvertTo-Record {
                param([string]$Log, [int]$Id, [hashtable]$Data)
                InModuleScope MachineCredentials -Parameters @{ L = $Log; I = $Id; D = $Data } { param($L, $I, $D) ConvertTo-MachineRdpTraceRecord -Log $L -Id $I -TimeCreated ([datetime]'2026-12-10T15:00:00Z') -Data $D }
            }
        }

        # Protects: LiveId 6116 yields only psf:code, psf:text and reqstatus; the SOAP body never leaves the host.
        # Detects: tokens, CIDs or the MSA name from the SOAP response reaching the trace output.
        # Needs: Pester 5; synthetic SOAP fixture around the real code and text from dtm-work.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 ConvertTo-MachineRdpTraceRecord
        It 'extracts the passwordless code and text from a 6116 SOAP response and nothing else' {
            $soap = '<S:Envelope><S:Header><psf:pp><psf:reqstatus>0x80048821</psf:reqstatus><psf:authstate>0x80048800</psf:authstate></psf:pp></S:Header>' +
            '<S:Body><S:Fault><S:Detail><psf:error><psf:value>0x80048821</psf:value><psf:internalerror><psf:code>0x80043573</psf:code>' +
            '<psf:text>This is a password-less account.</psf:text></psf:internalerror></psf:error></S:Detail></S:Fault>' +
            '<wsse:Username>owner@example.invalid</wsse:Username><psf:cid>0000000000000000</psf:cid></S:Body></S:Envelope>'
            $r = ConvertTo-Record -Log 'Microsoft-Windows-LiveId/Operational' -Id 6116 -Data @{ Value = $soap }
            $r.Code | Should -Be '0x80043573'
            $r.Text | Should -Be 'This is a password-less account.'
            $r.ReqStatus | Should -Be '0x80048821'
            $json = $r | ConvertTo-Json -Compress
            $json | Should -Not -Match 'example\.invalid|Envelope|cid|Username'
        }

        # Protects: 6114 keeps the error code as hex and drops the CID.
        # Detects: the user CID (a stable account identifier) leaking into output.
        # Needs: Pester 5; event data shaped like the LiveId 6114 template.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 ConvertTo-MachineRdpTraceRecord
        It 'keeps the 6114 error code as hex and drops the CID' {
            $r = ConvertTo-Record -Log 'Microsoft-Windows-LiveId/Operational' -Id 6114 -Data @{ RequestType = '1'; cid = '0000000000000000'; ErrorCode = [string][uint32]'0x80043573'; MachineEnvironment = 'Production' }
            $r.Code | Should -Be '0x80043573'
            $r.PSObject.Properties.Name | Should -Not -Contain 'cid'
        }

        # Protects: Security events keep failures and interactive/remote logons, drop network, machine and system logons, and sanitize users.
        # Detects: a trace flooded by service logons, or an MSA name in the 4625 TargetUserName.
        # Needs: Pester 5; event data shaped like the 4624/4625 templates.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 ConvertTo-MachineRdpTraceRecord
        It 'filters Security events and sanitizes the target user' {
            $failure = ConvertTo-Record -Log 'Security' -Id 4625 -Data @{ TargetUserName = 'owner@example.invalid'; TargetDomainName = 'MicrosoftAccount'; LogonType = '2'; Status = '0xC000006D'; SubStatus = '0xC000006A' }
            $failure.User | Should -Be '<msa>'
            $failure.SubStatus | Should -Be '0xc000006a'
            ConvertTo-Record -Log 'Security' -Id 4624 -Data @{ TargetUserName = 'david'; TargetDomainName = 'FIXTURE-HOST'; LogonType = '3' } | Should -BeNullOrEmpty
            ConvertTo-Record -Log 'Security' -Id 4625 -Data @{ TargetUserName = 'FIXTURE-HOST$'; LogonType = '3' } | Should -BeNullOrEmpty
            ConvertTo-Record -Log 'Security' -Id 4624 -Data @{ TargetUserName = 'DWM-1'; TargetDomainName = 'Window Manager'; LogonType = '2' } | Should -BeNullOrEmpty
            (ConvertTo-Record -Log 'Security' -Id 4624 -Data @{ TargetUserName = 'david'; TargetDomainName = 'FIXTURE-HOST'; LogonType = '10'; RestrictedAdminMode = '%%1842' }).RestrictedAdminMode | Should -Be '%%1842'
        }

        # Protects: Winlogon 2 keeps its Win32 result and LSM 40 keeps session and reason.
        # Detects: losing the 1326 result or the disconnect reason the classifier needs.
        # Needs: Pester 5; event data shaped like the Winlogon and LSM templates.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 ConvertTo-MachineRdpTraceRecord
        It 'keeps the Winlogon result and the LSM disconnect reason' {
            (ConvertTo-Record -Log 'Microsoft-Windows-Winlogon/Operational' -Id 2 -Data @{ Win32Status = '1326' }).Result | Should -Be '1326'
            $d = ConvertTo-Record -Log 'Microsoft-Windows-TerminalServices-LocalSessionManager/Operational' -Id 40 -Data @{ Session = '3'; Reason = '5' }
            $d.Reason | Should -Be '5'
            $d.Session | Should -Be '3'
        }
    }

    Describe 'Logon attempt classification' {
        BeforeAll {
            function New-Rec {
                param([int]$Second, [string]$Source, [int]$Id, [hashtable]$Extra = @{})
                $h = [ordered]@{ Time = ([datetime]'2026-12-10T15:02:00Z').AddSeconds($Second).ToString('o'); Source = $Source; Id = $Id }
                foreach ($k in $Extra.Keys) { $h[$k] = $Extra[$k] }
                [pscustomobject]$h
            }
            function Get-Attempt {
                param([object[]]$Records)
                InModuleScope MachineCredentials -Parameters @{ R = $Records } { param($R) Get-MachineRdpLogonAttempt -Record $R }
            }
        }

        # Protects: the dtm-work failure sequence (RCM 1149, LiveId 6116 "This is a password-less account." 0x80043573,
        #   Winlogon result 1326) classifies as OnlineRejectedPasswordless and recommends Restricted Admin.
        # Detects: the passwordless rejection being misread as a wrong password.
        # Needs: Pester 5; canned records with <msa> placeholders.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpLogonAttempt
        It 'classifies the passwordless online rejection' {
            $a = Get-Attempt @(
                New-Rec 0 'RCM' 261 @{ Listener = 'RDP-Tcp' }
                New-Rec 1 'RCM' 1149 @{ User = '<msa>'; Domain = 'MicrosoftAccount' }
                New-Rec 2 'Winlogon' 1
                New-Rec 3 'LiveId' 6116 @{ Code = '0x80043573'; Text = 'This is a password-less account.'; ReqStatus = '0x80048821' }
                New-Rec 3 'LiveId' 6114 @{ Code = '0x80043573' }
                New-Rec 4 'Winlogon' 2 @{ Result = '1326' }
            )
            $a.Classification | Should -Be 'OnlineRejectedPasswordless'
            $a.NlaSucceeded | Should -BeTrue
            $a.WinlogonResults | Should -Contain '1326'
            $a.Recommendation | Should -Match 'Restricted Admin'
        }

        # Protects: the Restricted Admin success (Winlogon result 0, LSM 21/22) classifies as Success.
        # Detects: a working session reported as a failure.
        # Needs: Pester 5; canned records.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpLogonAttempt
        It 'classifies a Restricted Admin logon as Success' {
            $a = Get-Attempt @(
                New-Rec 0 'RCM' 261; New-Rec 1 'RCM' 1149 @{ User = '<msa>' }; New-Rec 2 'Winlogon' 2 @{ Result = '0' }
                New-Rec 3 'LSM' 21 @{ User = 'DTM-WORK\david'; Session = '2' }; New-Rec 4 'LSM' 22 @{ User = 'DTM-WORK\david'; Session = '2' }
            )
            $a.Classification | Should -Be 'Success'
            $a.Recommendation | Should -BeNullOrEmpty
        }

        # Protects: no 1149 plus a 4625 classifies as NlaFailed.
        # Detects: a wrong password or missing cached verifier being blamed on the online check.
        # Needs: Pester 5; canned records.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpLogonAttempt
        It 'classifies an NLA rejection' {
            $a = Get-Attempt @(New-Rec 0 'RCM' 261; New-Rec 1 'Security' 4625 @{ User = '<msa>'; LogonType = '3'; Status = '0xc000006d'; SubStatus = '0xc000006a' })
            $a.Classification | Should -Be 'NlaFailed'
            $a.Recommendation | Should -Match 'cached verifier'
        }

        # Protects: an LSM 40 reason 5 without a logon classifies as SessionDisconnected with the single-session explanation.
        # Detects: a displaced session (client SKUs allow one remote session) read as an authentication failure.
        # Needs: Pester 5; canned records.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpLogonAttempt
        It 'classifies a session replaced by another connection' {
            $a = Get-Attempt @(New-Rec 0 'RCM' 261; New-Rec 1 'LSM' 24 @{ Session = '2' }; New-Rec 2 'LSM' 40 @{ Session = '2'; Reason = '5' })
            $a.Classification | Should -Be 'SessionDisconnected'
            $a.DisconnectReasons | Should -Contain '5'
            $a.Recommendation | Should -Match 'another connection'
        }

        # Protects: attempts split at each RCM 261 and accept DateTime times from PowerShell 7 ConvertFrom-Json.
        # Detects: two connections merged into one verdict, or a sort failure on deserialized dates.
        # Needs: Pester 5; canned records.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpLogonAttempt, ConvertTo-MachineUtcTime
        It 'splits attempts at each listener connection and sorts DateTime and string times' {
            $records = @(
                New-Rec 10 'RCM' 261; New-Rec 11 'Winlogon' 2 @{ Result = '0' }
                New-Rec 0 'RCM' 261; New-Rec 1 'Winlogon' 2 @{ Result = '1326' }; New-Rec 1 'LiveId' 6116 @{ Text = 'This is a password-less account.' }
            )
            $records[0].Time = [datetime]$records[0].Time
            $a = @(Get-Attempt $records)
            $a.Count | Should -Be 2
            $a[0].Classification | Should -Be 'OnlineRejectedPasswordless'
            $a[1].Classification | Should -Be 'Success'
        }

        # Protects: Get-MachineRdpLogonTrace sanitizes e-mails in returned records and warns about unreadable logs.
        # Detects: an MSA name from an older collector, or a silently missing Security log.
        # Needs: Pester 5; remote invoker mocked with canned collector JSON.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpLogonTrace
        It 'sanitizes returned records and warns about unreadable logs' {
            Mock -ModuleName MachineCredentials Invoke-MachineRdpRemoteScript {
                '{"Host":"FIXTURE-HOST","Unavailable":["Security"],"Records":[{"Time":"2026-12-10T15:02:00.0000000Z","Source":"RCM","Id":261},{"Time":"2026-12-10T15:02:01.0000000Z","Source":"RCM","Id":1149,"User":"owner@example.invalid"},{"Time":"2026-12-10T15:02:02.0000000Z","Source":"Winlogon","Id":2,"Result":"0"}]}'
            }
            $a = Get-MachineRdpLogonTrace -SshAlias 'fixture-host' -Since ([datetime]'2026-12-10T15:00:00Z') -WarningVariable warnings -WarningAction SilentlyContinue
            $a.Classification | Should -Be 'Success'
            $a.Users | Should -Be @('<msa>')
            ($warnings -join ' ') | Should -Match 'Security'
            Should -Invoke -ModuleName MachineCredentials Invoke-MachineRdpRemoteScript -Times 1 -Exactly -ParameterFilter { $Script -match "2026-12-10T15:00:00" -and $Script -match 'function ConvertTo-MachineRdpTraceRecord' }
        }

        Context 'Real dtm-work sequence (2026-12-10, EST = UTC-5)' {
            BeforeAll {
                # The collector output dtm-work produced for plain RDP to the passwordless MSA (three attempts), the
                # fleet-rdp logon and the Restricted Admin logon. Times are UTC as the collector serializes them; the
                # 1149 user is truncated by Windows exactly as observed ("<name>@<domain>." with no TLD); names synthetic.
                $script:RealSequenceJson = '{"Host":"FIXTURE-HOST","Unavailable":[],"Records":[' + (@(
                        '{"Time":"2026-12-10T19:25:30.0000000Z","Source":"RCM","Id":261,"Listener":"RDP-Tcp"}'
                        '{"Time":"2026-12-10T19:25:55.0000000Z","Source":"RCM","Id":261,"Listener":"RDP-Tcp"}'
                        '{"Time":"2026-12-10T19:25:55.1000000Z","Source":"RCM","Id":1149,"User":"fixture.user@example.","Domain":""}'
                        '{"Time":"2026-12-10T19:25:57.0000000Z","Source":"Winlogon","Id":1}'
                        '{"Time":"2026-12-10T19:25:57.1000000Z","Source":"Winlogon","Id":2,"Result":"1326"}'
                        '{"Time":"2026-12-10T19:26:36.0000000Z","Source":"LSM","Id":40,"Session":"2","Reason":"12"}'
                        '{"Time":"2026-12-10T19:26:39.0000000Z","Source":"RCM","Id":261,"Listener":"RDP-Tcp"}'
                        '{"Time":"2026-12-10T19:26:45.0000000Z","Source":"RCM","Id":261,"Listener":"RDP-Tcp"}'
                        '{"Time":"2026-12-10T19:26:45.1000000Z","Source":"RCM","Id":1149,"User":"fixture.user@example.","Domain":""}'
                        '{"Time":"2026-12-10T19:26:46.0000000Z","Source":"Winlogon","Id":2,"Result":"1326"}'
                        '{"Time":"2026-12-10T19:26:53.0000000Z","Source":"Winlogon","Id":2,"Result":"1326"}'
                        '{"Time":"2026-12-10T19:27:31.0000000Z","Source":"LSM","Id":40,"Session":"3","Reason":"12"}'
                        '{"Time":"2026-12-10T19:28:18.0000000Z","Source":"RCM","Id":261,"Listener":"RDP-Tcp"}'
                        '{"Time":"2026-12-10T19:28:24.0000000Z","Source":"RCM","Id":261,"Listener":"RDP-Tcp"}'
                        '{"Time":"2026-12-10T19:28:24.1000000Z","Source":"RCM","Id":1149,"User":"fixture.user@example.","Domain":""}'
                        '{"Time":"2026-12-10T19:28:25.0000000Z","Source":"Winlogon","Id":1}'
                        '{"Time":"2026-12-10T19:28:26.0000000Z","Source":"Winlogon","Id":2,"Result":"1326"}'
                        '{"Time":"2026-12-10T19:29:13.0000000Z","Source":"LSM","Id":40,"Session":"2","Reason":"0"}'
                        '{"Time":"2026-12-10T19:48:49.0000000Z","Source":"RCM","Id":261,"Listener":"RDP-Tcp"}'
                        '{"Time":"2026-12-10T19:48:51.0000000Z","Source":"RCM","Id":261,"Listener":"RDP-Tcp"}'
                        '{"Time":"2026-12-10T19:48:52.0000000Z","Source":"RCM","Id":1149,"User":"","Domain":""}'
                        '{"Time":"2026-12-10T19:48:53.0000000Z","Source":"Winlogon","Id":2,"Result":"0"}'
                        '{"Time":"2026-12-10T19:48:55.0000000Z","Source":"LSM","Id":21,"User":"FIXTURE-HOST\\fleet-rdp","Session":"2"}'
                        '{"Time":"2026-12-10T20:01:41.0000000Z","Source":"RCM","Id":261,"Listener":"RDP-Tcp"}'
                        '{"Time":"2026-12-10T20:02:04.0000000Z","Source":"RCM","Id":261,"Listener":"RDP-Tcp"}'
                        '{"Time":"2026-12-10T20:02:04.1000000Z","Source":"RCM","Id":1149,"User":"fixture.user@example.invalid","Domain":""}'
                        '{"Time":"2026-12-10T20:02:06.0000000Z","Source":"Winlogon","Id":2,"Result":"0"}'
                        '{"Time":"2026-12-10T20:02:21.0000000Z","Source":"LSM","Id":40,"Session":"2","Reason":"5"}'
                        '{"Time":"2026-12-10T20:02:23.0000000Z","Source":"LSM","Id":21,"User":"FIXTURE-HOST\\david","Session":"4"}'
                        '{"Time":"2026-12-10T20:31:10.0000000Z","Source":"LiveId","Id":6116,"Code":"0x80043573","Text":"This is a password-less account.","ReqStatus":null}'
                        '{"Time":"2026-12-10T20:31:12.0000000Z","Source":"Security","Id":4625,"User":"-","Domain":"-","LogonType":"2","Status":"0xc000006d","SubStatus":"0xc000006a"}'
                        '{"Time":"2026-12-10T20:55:53.0000000Z","Source":"LSM","Id":40,"Session":"4","Reason":"26"}'
                        '{"Time":"2026-12-10T20:55:53.1000000Z","Source":"LSM","Id":24,"User":"FIXTURE-HOST\\david","Session":"4"}'
                    ) -join ',') + ']}'
                $script:Est = [TimeZoneInfo]::CreateCustomTimeZone('fixture-est', [TimeSpan]::FromHours(-5), 'fixture EST', 'fixture EST')
                function Get-RealAttempt {
                    $records = @(($script:RealSequenceJson | ConvertFrom-Json).Records)
                    InModuleScope MachineCredentials -Parameters @{ R = $records; Z = $script:Est } { param($R, $Z) Get-MachineRdpLogonAttempt -Record $R -TimeZone $Z }
                }
            }

            # Protects: NLA success (RCM 1149) followed by Winlogon result 1326 is the passwordless online rejection even
            #   when the LiveId log holds no 6114/6116 for it (dtm-work had none left), and the teardown LSM 40 does not win.
            # Detects: the live 2026-12-10 misclassification of all three plain-RDP failures as SessionDisconnected.
            # Needs: Pester 5; collector records copied from dtm-work with synthetic names.
            # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpLogonAttempt
            It 'classifies NLA success plus Winlogon 1326 as the passwordless rejection without LiveId evidence' {
                $failures = @(Get-RealAttempt | Where-Object { @($_.WinlogonResults) -contains '1326' })
                $failures.Count | Should -Be 3
                foreach ($a in $failures) {
                    $a.Classification | Should -Be 'OnlineRejectedPasswordless'
                    $a.NlaSucceeded | Should -BeTrue
                    @($a.LiveIdCodes).Count | Should -Be 0
                    $a.Recommendation | Should -Match 'Restricted Admin'
                    $a.Evidence | Should -Match '1326'
                }
            }

            # Protects: a Restricted Admin logon that succeeded (Winlogon 0, LSM 21/22) stays Success when in-session
            #   events land in the same group later: LiveId 0x80043573 from MSA token requests and Security 4625 type 2
            #   with user "-" from an in-session password prompt (both expected under Restricted Admin).
            # Detects: the live dtm-work 15:02 EST logon reported as OnlineRejectedPasswordless, with "-" as a user.
            # Needs: Pester 5; collector records copied from dtm-work with synthetic names.
            # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpLogonAttempt
            It 'keeps a successful logon Success when in-session LiveId and 4625 failures follow' {
                $last = @(Get-RealAttempt)[-1]
                $last.Classification | Should -Be 'Success'
                $last.Recommendation | Should -BeNullOrEmpty
                @($last.Users) | Should -Not -Contain '-'
                @($last.LiveIdCodes) | Should -Contain '0x80043573'
            }

            # Protects: a lone RCM 261 (the client's first, probing connection) is labelled ConnectionProbe and every real
            #   attempt in the sequence gets a definite class.
            # Detects: bare Unclassified rows that hide which connections mattered.
            # Needs: Pester 5; collector records copied from dtm-work with synthetic names.
            # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpLogonAttempt
            It 'labels lone listener connections as probes and leaves nothing unclassified' {
                $a = @(Get-RealAttempt)
                @($a.Classification) | Should -Be @('ConnectionProbe', 'OnlineRejectedPasswordless', 'ConnectionProbe', 'OnlineRejectedPasswordless',
                    'ConnectionProbe', 'OnlineRejectedPasswordless', 'ConnectionProbe', 'Success', 'ConnectionProbe', 'Success')
                @($a | Where-Object Classification -eq 'Unclassified') | Should -BeNullOrEmpty
            }

            # Protects: Start, End and event times are returned in the requested zone, not as UTC.
            # Detects: the live 15:02 EST Restricted Admin logon shown as 8:02 PM.
            # Needs: Pester 5; a fixed UTC-5 custom time zone, independent of the test host's zone.
            # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpLogonAttempt, ConvertTo-MachineUtcTime
            It 'returns times in the requested zone with their offset' {
                $last = @(Get-RealAttempt)[-1]
                $last.Start | Should -BeOfType [DateTimeOffset]
                $last.Start.Offset | Should -Be ([TimeSpan]::FromHours(-5))
                $last.Start.ToString('yyyy-MM-dd HH:mm:ss', [Globalization.CultureInfo]::InvariantCulture) | Should -Be '2026-12-10 15:02:04'
                $last.Events[0].Time.ToString('HH:mm:ss', [Globalization.CultureInfo]::InvariantCulture) | Should -Be '15:02:04'
            }

            # Protects: no e-mail address, including the truncated "<name>@<domain>." form, survives anywhere in the output.
            # Detects: the live leak of the raw MSA address in Users and in event fields.
            # Needs: Pester 5; remote invoker mocked with the real-shape collector JSON.
            # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 ConvertTo-MachineRdpSanitizedText, Get-MachineRdpLogonTrace
            It 'leaves no @ in any property of any returned object' {
                Mock -ModuleName MachineCredentials Invoke-MachineRdpRemoteScript { $script:RealSequenceJson }
                $a = @(Get-MachineRdpLogonTrace -SshAlias 'fixture-host' -Since ([datetime]'2026-12-10T19:00:00Z'))
                $a.Count | Should -BeGreaterThan 0
                $strings = [Collections.Generic.List[string]]::new()
                $walk = {
                    param($Value)
                    if ($null -eq $Value) { return }
                    if ($Value -is [string]) { $strings.Add($Value); return }
                    if ($Value -is [ValueType]) { return }
                    if ($Value -is [Collections.IEnumerable]) { foreach ($item in $Value) { & $walk $item }; return }
                    foreach ($property in $Value.PSObject.Properties) { & $walk $property.Value }
                }
                & $walk $a
                $strings.Count | Should -BeGreaterThan 0
                @($strings | Where-Object { $_.Contains('@') }) | Should -BeNullOrEmpty
                @($a | ForEach-Object Users | Where-Object { $_ }) | Should -Contain '<msa>'
            }

            # Protects: -Since is applied in UTC on the client too, so records the collector returns from before the
            #   window (a host clock or zone mismatch) never open an attempt.
            # Detects: attempts from before -Since in the output, or a local/UTC mix-up shifting the window by hours.
            # Needs: Pester 5; remote invoker mocked with the real-shape collector JSON.
            # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpLogonTrace
            It 'drops records from before -Since, compared in UTC' {
                Mock -ModuleName MachineCredentials Invoke-MachineRdpRemoteScript { $script:RealSequenceJson }
                $since = [DateTimeOffset]::Parse('2026-12-10T14:28:00-05:00', [Globalization.CultureInfo]::InvariantCulture).LocalDateTime
                $a = @(Get-MachineRdpLogonTrace -SshAlias 'fixture-host' -Since $since)
                $a.Count | Should -Be 6
                $a[0].Start.UtcDateTime | Should -Be ([datetime]::SpecifyKind([datetime]'2026-12-10T19:28:18', 'Utc'))
                @($a.Classification) | Should -Be @('ConnectionProbe', 'OnlineRejectedPasswordless', 'ConnectionProbe', 'Success', 'ConnectionProbe', 'Success')
            }

            # Protects: an empty trace (no RDP events in the window) returns nothing and does not throw.
            # Detects: a quiet host reported as an error.
            # Needs: Pester 5; remote invoker mocked with an empty collector result.
            # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpLogonTrace
            It 'returns an empty result for a window with no events' {
                Mock -ModuleName MachineCredentials Invoke-MachineRdpRemoteScript { '{"Host":"FIXTURE-HOST","Unavailable":[],"Records":[]}' }
                { $script:Empty = @(Get-MachineRdpLogonTrace -SshAlias 'fixture-host' -Since (Get-Date).AddMinutes(-5)) } | Should -Not -Throw
                $script:Empty.Count | Should -Be 0
            }
        }    }

    Describe 'Test-MachineRdpNla' {
        BeforeEach {
            # The wrong password (vault password plus a suffix) is rejected; the vault password follows $script:NlaAnswer.
            $script:NlaAnswer = 'Accepted'
            $script:NlaCalls = [Collections.Generic.List[object]]::new()
            Mock -ModuleName MachineCredentials Invoke-MachineRdpNlaProbe {
                $script:NlaCalls.Add([pscustomobject]@{ Password = $Credential.GetNetworkCredential().Password; RestrictedAdmin = [bool]$RestrictedAdmin; Pin = $CertSha256; User = $Credential.UserName })
                $outcome = if ($Credential.GetNetworkCredential().Password -ceq 'synthetic-msa') { $script:NlaAnswer } else { 'Rejected' }
                [pscustomobject]@{ Outcome = $outcome; Stage = 'CredSsp'; RestrictedAdminSupported = $true; CertSha256 = ('AB' * 32); ServerStatus = $null; Detail = 'fixture' }
            }
        }

        # Protects: the wrong-password control runs first and must be rejected before the vault password is sent, once
        #   per mode, pinned to the certificate the control saw; the credential carries the MicrosoftAccount domain.
        # Detects: a probe that reports NLA acceptance without proving the host rejects a wrong password (a check that
        #   cannot fail), or that sends the real password to a different TLS key than the control reached.
        # Needs: Pester 5; vault and CredSSP call site mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Test-MachineRdpNla, Get-MachineRdpNlaVerdict
        It 'runs one rejected control, then the vault password per mode, pinned to the control certificate' {
            $r = @(Test-MachineRdpNla -Profile 'dtm-work-msa')
            $r.Mode | Should -Be @('Plain', 'RestrictedAdmin')
            $r.Verdict | Should -Be @('Accepted', 'Accepted')
            $r.NegativeControl | Should -Be @('Rejected', 'Rejected')
            $script:NlaCalls.Count | Should -Be 3
            $script:NlaCalls[0].Password | Should -BeExactly 'synthetic-msax'
            $script:NlaCalls[0].RestrictedAdmin | Should -BeFalse
            $script:NlaCalls[0].Pin | Should -BeNullOrEmpty
            @($script:NlaCalls[1..2].Password) | Should -Be @('synthetic-msa', 'synthetic-msa')
            @($script:NlaCalls[1..2].RestrictedAdmin) | Should -Be @($false, $true)
            @($script:NlaCalls[1..2].Pin) | Should -Be @(('AB' * 32), ('AB' * 32))
            @($script:NlaCalls.User | Select-Object -Unique) | Should -BeExactly 'MicrosoftAccount\owner@example.invalid'
        }

        # Protects: a host that refuses the vault password is reported Rejected, not Accepted.
        # Detects: a missing cached verifier (NlaFailed) hidden behind a passing probe.
        # Needs: Pester 5; vault and CredSSP call site mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpNlaVerdict
        It 'reports Rejected when the vault password is also refused' {
            $script:NlaAnswer = 'Rejected'
            (Test-MachineRdpNla -Profile 'dtm-work-msa' -Mode Plain).Verdict | Should -Be 'Rejected'
        }

        # Protects: an accepted wrong password makes every mode Inconclusive and the vault password is never sent.
        # Detects: a host or fixture that accepts anything being read as NLA acceptance.
        # Needs: Pester 5; CredSSP call site mocked to accept everything.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Test-MachineRdpNla
        It 'is Inconclusive and sends no vault password when the control is not rejected' {
            Mock -ModuleName MachineCredentials Invoke-MachineRdpNlaProbe { [pscustomobject]@{ Outcome = 'Accepted'; RestrictedAdminSupported = $true; CertSha256 = $null; ServerStatus = $null; Detail = 'fixture' } }
            $r = @(Test-MachineRdpNla -Profile 'dtm-work-msa')
            $r.Verdict | Should -Be @('Inconclusive', 'Inconclusive')
            $r.Attempt | Should -Be @('NotRun', 'NotRun')
            Should -Invoke -ModuleName MachineCredentials Invoke-MachineRdpNlaProbe -Times 1 -Exactly
        }

        # Protects: a rejected control releases the vault password only when it says something about the password:
        #   not when the account itself is locked or disabled (every password fails), and not when the control saw no
        #   certificate to pin the real attempt to.
        # Detects: the vault password sent unpinned, or more failed logons piled onto a locked account.
        # Needs: Pester 5; CredSSP call site mocked (PR #603 review, gemini P1/P2).
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Test-MachineRdpNla
        It 'sends no vault password when the control <Name>' -ForEach @(
            @{ Name = 'saw no certificate'; Cert = $null; Status = 'STATUS_LOGON_FAILURE' }
            @{ Name = 'hit a locked account'; Cert = ('AB' * 32); Status = 'STATUS_ACCOUNT_LOCKED_OUT' }
            @{ Name = 'hit a disabled account'; Cert = ('AB' * 32); Status = 'STATUS_ACCOUNT_DISABLED' }
        ) {
            $script:ControlFixture = [pscustomobject]@{ Outcome = 'Rejected'; RestrictedAdminSupported = $true; CertSha256 = $Cert; ServerStatus = $Status; Detail = 'fixture' }
            Mock -ModuleName MachineCredentials Invoke-MachineRdpNlaProbe { $script:ControlFixture }
            $r = @(Test-MachineRdpNla -Profile 'dtm-work-msa')
            $r.Verdict | Should -Be @('Inconclusive', 'Inconclusive')
            $r.Attempt | Should -Be @('NotRun', 'NotRun')
            Should -Invoke -ModuleName MachineCredentials Invoke-MachineRdpNlaProbe -Times 1 -Exactly
        }

        # Protects: -CertSha256 accepts a SHA-256 as 64 hex digits or 32 colon-separated pairs, and nothing else.
        # Detects: a loose pattern that lets a truncated or padded hash through as a pin no certificate can match.
        # Needs: Pester 5; vault mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Test-MachineRdpNla -CertSha256
        It 'accepts -CertSha256 <Shape>' -ForEach @(
            @{ Shape = 'as 64 hex digits'; Value = ('ab' * 32); Valid = $true }
            @{ Shape = 'as colon-separated pairs'; Value = ((, 'AB') * 32 -join ':'); Valid = $true }
            @{ Shape = 'not as 66 hex digits'; Value = ('ab' * 33); Valid = $false }
            @{ Shape = 'not as stray colons'; Value = (('ab' * 32) + ':::'); Valid = $false }
        ) {
            $call = { Test-MachineRdpNla -Profile 'dtm-work-msa' -Mode Plain -CertSha256 $Value }
            if ($Valid) { $call | Should -Not -Throw } else { $call | Should -Throw -ErrorId 'ParameterArgumentValidationError*' }
        }

        # Protects: a host that will not start NLA (or Restricted Admin) is Refused, and an unreachable one Unreachable.
        # Detects: negotiation and network failures reported as a wrong password.
        # Needs: Pester 5; CredSSP call site mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpNlaVerdict
        It 'classifies <Control>/<Attempt> as <Verdict>' -ForEach @(
            @{ Control = 'Refused'; Attempt = $null; Verdict = 'Refused' }
            @{ Control = 'Unreachable'; Attempt = $null; Verdict = 'Unreachable' }
            @{ Control = 'Error'; Attempt = $null; Verdict = 'Inconclusive' }
            @{ Control = 'Rejected'; Attempt = 'Refused'; Verdict = 'Refused' }
            @{ Control = 'Rejected'; Attempt = 'Error'; Verdict = 'Inconclusive' }
            @{ Control = 'Rejected'; Attempt = 'Accepted'; Verdict = 'Accepted' }
        ) {
            $attemptObject = if ($Attempt) { [pscustomobject]@{ Outcome = $Attempt } } else { $null }
            InModuleScope MachineCredentials -Parameters @{ C = $Control; A = $attemptObject } {
                param($C, $A)
                Get-MachineRdpNlaVerdict -Control ([pscustomobject]@{ Outcome = $C }) -Attempt $A
            } | Should -Be $Verdict
        }
    }

    Describe 'RdpNlaProbe.cs protocol' -Skip:($PSVersionTable.PSVersion.Major -lt 7) {
        BeforeAll {
            if (-not ('PcaiMachine.RdpNla' -as [type])) { Add-Type -Path (Join-Path $script:MachineDir 'RdpNlaProbe.cs') }
            # One-connection fake RDP listener: records what the client sent and answers with a fixed Connection Confirm.
            if (-not ('PcaiMachineTests.FakeRdpListener' -as [type])) {
                Add-Type -TypeDefinition @'
using System; using System.IO; using System.Net; using System.Net.Sockets; using System.Threading.Tasks;
namespace PcaiMachineTests {
    public static class FakeRdpListener {
        public static Task<byte[]> ServeOnce(TcpListener listener, byte[] reply) {
            return Task.Run(() => {
                using (var client = listener.AcceptTcpClient()) {
                    client.ReceiveTimeout = 5000;
                    var s = client.GetStream();
                    var buffer = new byte[19]; int got = 0;
                    while (got < 19) { int n = s.Read(buffer, got, 19 - got); if (n <= 0) break; got += n; }
                    s.Write(reply, 0, reply.Length); s.Flush();
                    var rest = new MemoryStream();
                    var more = new byte[256];
                    try { int n; while ((n = s.Read(more, 0, more.Length)) > 0) rest.Write(more, 0, n); } catch (IOException) { }
                    var all = new byte[got + rest.Length];
                    Array.Copy(buffer, all, got); rest.ToArray().CopyTo(all, got);
                    return all;
                }
            });
        }
    }
}
'@
            }
            function New-ConnectionConfirm([byte]$Type, [byte]$Flags, [uint32]$Value) {
                $v = [BitConverter]::GetBytes($Value)
                [byte[]](3, 0, 0, 19, 14, 0xD0, 0, 0, 0, 0, 0, $Type, $Flags, 8, 0) + $v
            }
            function Invoke-FakeProbe([byte[]]$Reply, [bool]$RestrictedAdmin) {
                $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
                $listener.Start()
                try {
                    $served = [PcaiMachineTests.FakeRdpListener]::ServeOnce($listener, $Reply)
                    $secret = [securestring]::new(); foreach ($c in 'fixture-pw'.ToCharArray()) { $secret.AppendChar($c) }
                    $result = [PcaiMachine.RdpNla]::Probe('127.0.0.1', $listener.LocalEndpoint.Port, 'owner@example.invalid', 'MicrosoftAccount', $secret, $RestrictedAdmin, 5000, $null)
                    $null = $served.Wait(5000)
                    [pscustomobject]@{ Result = $result; Received = $served.Result }
                } finally { $listener.Stop() }
            }
            # Reads an AUTHENTICATE answer over a real loopback socket after the server side does $ServerAction.
            function Read-AnswerOverLoopback([scriptblock]$ServerAction, [int]$Version) {
                $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
                $listener.Start()
                $client = [Net.Sockets.TcpClient]::new()
                try {
                    $client.Connect([Net.IPAddress]::Loopback, $listener.LocalEndpoint.Port)
                    $server = $listener.AcceptTcpClient()
                    & $ServerAction $server
                    $stream = $client.GetStream()
                    $stream.ReadTimeout = 300
                    $result = [PcaiMachine.RdpNlaResult]::new()
                    $answer = [PcaiMachine.RdpNla]::ReadAuthenticateAnswer($stream, $Version, $result)
                    [pscustomobject]@{ Answer = $answer; Result = $result }
                } finally { $client.Dispose(); if ($server) { $server.Dispose() }; $listener.Stop() }
            }
        }

        # Protects: only a clean close from a CredSSP v2 server reads as a refusal. A CredSSP v3+ server sends an
        #   errorCode, so its close is Error, and a truncated frame is Error at any version.
        # Detects: a transport failure classed as Rejected. Test-MachineRdpNla sends the vault password after a Rejected
        #   control, so that would release the real credential on a stalled or broken control (PR #603 review, P0).
        # Needs: PowerShell 7; no network.
        # Breadcrumb: Tools/SystemScripts/Machine/RdpNlaProbe.cs ReadAuthenticateAnswer, ReadExact
        It 'classifies <Name> from a CredSSP v<Version> server as <Outcome>' -ForEach @(
            @{ Name = 'a clean close'; Bytes = @(); Version = 2; Outcome = 'Rejected' }
            @{ Name = 'a clean close'; Bytes = @(); Version = 6; Outcome = 'Error' }
            @{ Name = 'a truncated frame'; Bytes = @(0x30, 0x10, 0x01); Version = 2; Outcome = 'Error' }
            @{ Name = 'a truncated header'; Bytes = @(0x30); Version = 2; Outcome = 'Error' }
        ) {
            $result = [PcaiMachine.RdpNlaResult]::new()
            $answer = [PcaiMachine.RdpNla]::ReadAuthenticateAnswer([IO.MemoryStream]::new([byte[]]$Bytes), $Version, $result)
            $answer | Should -BeNullOrEmpty
            $result.Outcome | Should -BeExactly $Outcome
        }

        # Protects: a read timeout or connection reset after AUTHENTICATE is Error, even from a CredSSP v2 server.
        # Detects: the IOException from a socket timeout (SocketError.TimedOut) or a reset read as a credential refusal.
        # Needs: PowerShell 7; loopback TCP sockets in this process.
        # Breadcrumb: Tools/SystemScripts/Machine/RdpNlaProbe.cs ReadAuthenticateAnswer
        It 'reports Error, not Rejected, when the server <Name>' -ForEach @(
            @{ Name = 'stalls past the read timeout'; Action = { param($s) } }
            @{ Name = 'resets the connection'; Action = { param($s) $s.Client.LingerState = [Net.Sockets.LingerOption]::new($true, 0); $s.Client.Close() } }
        ) {
            $run = Read-AnswerOverLoopback -ServerAction $Action -Version 2
            $run.Answer | Should -BeNullOrEmpty
            $run.Result.Outcome | Should -BeExactly 'Error'
            $run.Result.Detail | Should -BeLike '*IOException*not counted as a rejection*'
        }

        # Protects: the positive control for the cases above: a complete answer is returned as the decoded TSRequest
        #   and leaves the result alone, so the caller can read its errorCode or pubKeyAuth.
        # Detects: a reader that never returns an answer, which would make every case above pass vacuously.
        # Needs: PowerShell 7; loopback TCP sockets in this process.
        # Breadcrumb: Tools/SystemScripts/Machine/RdpNlaProbe.cs ReadAuthenticateAnswer
        It 'returns a complete answer from the server' {
            $frame = [PcaiMachine.RdpNla]::EncodeTsRequest(6, [byte[]](1..8), $null, $null)
            $run = Read-AnswerOverLoopback -ServerAction ({ param($s) $s.GetStream().Write($frame, 0, $frame.Length) }.GetNewClosure()) -Version 6
            $run.Answer.Version | Should -Be 6
            [Convert]::ToHexString($run.Answer.NegoToken) | Should -BeExactly '0102030405060708'
            $run.Result.Outcome | Should -BeExactly 'Error'
            $run.Result.Detail | Should -BeNullOrEmpty
        }

        # Protects: the X.224 Connection Request asks for TLS + CredSSP and sets RESTRICTED_ADMIN_MODE_REQUIRED only in
        #   Restricted Admin mode (MS-RDPBCGR 2.2.1.1.1).
        # Detects: a byte-order or length slip that makes every host answer with standard RDP security.
        # Needs: PowerShell 7 (Add-Type of RdpNlaProbe.cs); no network.
        # Breadcrumb: Tools/SystemScripts/Machine/RdpNlaProbe.cs BuildConnectionRequest
        It 'builds the 19-byte negotiation request' {
            $plain = [PcaiMachine.RdpNla]::BuildConnectionRequest(3, 0)
            ($plain | ForEach-Object { $_.ToString('X2') }) -join '' | Should -BeExactly '030000130EE000000000000100080003000000'
            [PcaiMachine.RdpNla]::BuildConnectionRequest(3, 1)[12] | Should -Be 1
        }

        # Protects: the TSRequest encoder and decoder agree, and a server errorCode decodes to the NTSTATUS whether it
        #   is encoded as a positive five-byte INTEGER or a negative four-byte one.
        # Detects: an explicit-tag or sign slip that turns STATUS_LOGON_FAILURE into a protocol error (Error, not Rejected).
        # Needs: PowerShell 7; no network.
        # Breadcrumb: Tools/SystemScripts/Machine/RdpNlaProbe.cs EncodeTsRequest, DecodeTsRequest
        It 'round-trips a TSRequest and decodes both errorCode encodings' {
            $token = [byte[]](1..40); $key = [byte[]](50..90); $nonce = [byte[]](0..31)
            $decoded = [PcaiMachine.RdpNla]::DecodeTsRequest([PcaiMachine.RdpNla]::EncodeTsRequest(6, $token, $key, $nonce))
            $decoded.Version | Should -Be 6
            [Convert]::ToHexString($decoded.NegoToken) | Should -BeExactly ([Convert]::ToHexString($token))
            [Convert]::ToHexString($decoded.PubKeyAuth) | Should -BeExactly ([Convert]::ToHexString($key))
            [Convert]::ToHexString($decoded.ClientNonce) | Should -BeExactly ([Convert]::ToHexString($nonce))
            # errorCode INTEGER as a positive five-byte value and as a negative four-byte value.
            foreach ($encoded in @('020500C000006D', '0204C000006D')) {
                $code = [Convert]::FromHexString($encoded)
                $writer = [System.Formats.Asn1.AsnWriter]::new([System.Formats.Asn1.AsnEncodingRules]::DER)
                $writer.PushSequence()
                $t0 = [System.Formats.Asn1.Asn1Tag]::new([System.Formats.Asn1.TagClass]::ContextSpecific, 0, $true)
                $t4 = [System.Formats.Asn1.Asn1Tag]::new([System.Formats.Asn1.TagClass]::ContextSpecific, 4, $true)
                $writer.PushSequence($t0); $writer.WriteInteger(6); $writer.PopSequence($t0)
                $writer.PushSequence($t4); $writer.WriteEncodedValue($code); $writer.PopSequence($t4)
                $writer.PopSequence()
                $r = [PcaiMachine.RdpNla]::DecodeTsRequest($writer.Encode())
                $r.ErrorCode | Should -Be 0xC000006Du
                [PcaiMachine.RdpNla]::StatusName($r.ErrorCode) | Should -BeExactly 'STATUS_LOGON_FAILURE'
                [PcaiMachine.RdpNla]::IsCredentialRefusal($r.ErrorCode) | Should -BeTrue
            }
        }

        # Protects: the CredSSP v5+ binding hashes use the MS-CSSP magic strings, the client nonce and the key.
        # Detects: a wrong magic or order, which every server rejects and which would make every host look Rejected.
        # Needs: PowerShell 7; no network.
        # Breadcrumb: Tools/SystemScripts/Machine/RdpNlaProbe.cs ClientBindingHash, ServerBindingHash
        It 'computes the client and server binding hashes' {
            $nonce = [byte[]](0..31); $key = [byte[]](100..140)
            foreach ($case in @(@{ Magic = "CredSSP Client-To-Server Binding Hash`0"; Hash = [PcaiMachine.RdpNla]::ClientBindingHash($nonce, $key) },
                    @{ Magic = "CredSSP Server-To-Client Binding Hash`0"; Hash = [PcaiMachine.RdpNla]::ServerBindingHash($nonce, $key) })) {
                $expected = [Security.Cryptography.SHA256]::HashData([byte[]]([Text.Encoding]::ASCII.GetBytes($case.Magic) + $nonce + $key))
                [Convert]::ToHexString($case.Hash) | Should -BeExactly ([Convert]::ToHexString($expected))
            }
        }

        # Protects: a server that refuses NLA, or lacks Restricted Admin when it is required, ends the probe at
        #   negotiation: the client sends the 19-byte request and nothing else, so no credential leaves the host.
        # Detects: a probe that goes on to TLS and CredSSP with a server that never agreed to them.
        # Needs: PowerShell 7; loopback TCP listener in this process.
        # Breadcrumb: Tools/SystemScripts/Machine/RdpNlaProbe.cs Probe, ParseConnectionConfirm
        It 'stops at negotiation for <Name>' -ForEach @(
            @{ Name = 'RDP_NEG_FAILURE HYBRID_REQUIRED'; Type = 3; Flags = 0; Value = 5; RA = $false; Pattern = '*HYBRID_REQUIRED_BY_SERVER*' }
            @{ Name = 'TLS without NLA'; Type = 2; Flags = 0x0F; Value = 1; RA = $false; Pattern = '*not NLA*' }
            @{ Name = 'NLA without Restricted Admin'; Type = 2; Flags = 0x07; Value = 2; RA = $true; Pattern = '*does not advertise Restricted Admin*' }
        ) {
            $run = Invoke-FakeProbe -Reply (New-ConnectionConfirm $Type $Flags $Value) -RestrictedAdmin $RA
            $run.Result.Outcome | Should -BeExactly 'Refused'
            $run.Result.Stage | Should -BeExactly 'Negotiate'
            $run.Result.Detail | Should -BeLike $Pattern
            $run.Received.Length | Should -Be 19
            $run.Received[12] | Should -Be ([byte]$(if ($RA) { 1 } else { 0 }))
        }

        # Protects: the positive control for the negotiation stop above: a server that selects CredSSP and advertises
        #   Restricted Admin moves the probe on to TLS.
        # Detects: a Refused result that would appear for every server (a check that cannot fail).
        # Needs: PowerShell 7; loopback TCP listener in this process (it does not speak TLS, so the probe ends in Error at Tls).
        # Breadcrumb: Tools/SystemScripts/Machine/RdpNlaProbe.cs Probe
        It 'continues to TLS when the server selects CredSSP and advertises Restricted Admin' {
            $run = Invoke-FakeProbe -Reply (New-ConnectionConfirm 2 0x2F 2) -RestrictedAdmin $true
            $run.Result.Stage | Should -BeExactly 'Tls'
            $run.Result.RestrictedAdminSupported | Should -BeTrue
            $run.Result.Outcome | Should -BeExactly 'Error'
        }
    }
}
