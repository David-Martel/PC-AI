#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }
<#
    Why these tests exist: the fleet RDP helpers decide which account mstsc signs in as, write credentials into
    Windows Credential Manager, rewrite .rdp files and change LSA policy on remote hosts. A wrong TERMSRV target signs
    the owner in as the wrong account; a missing /restrictedAdmin brings back the passwordless-MSA logon failure; a
    WhatIf that still writes breaks the owner-approval gate. Every vault read, CredWrite/CredDelete, SSH call and
    process start is mocked; the manifests and .rdp files live under TestDrive. Fixture identities are synthetic
    (example.invalid, all-zero GUIDs). Runbook: docs/windows-fleet-rdp.md. Code: Tools/SystemScripts/Machine/MachineCredentials.psm1.
#>

Describe 'MachineCredentials fleet RDP tooling' {
    BeforeAll {
        $script:MachineDir = Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine'
        $script:Module = Import-Module (Join-Path $script:MachineDir 'MachineCredentials.psm1') -Force -PassThru
        $script:Root = Join-Path $TestDrive 'machine'
        $script:HomeRoot = Join-Path $TestDrive 'home'
        $null = New-Item -ItemType Directory -Path $script:Root, $script:HomeRoot -Force
        & $script:Module { param($Root) $script:MachineCredentialRoot = $Root } $script:Root

        $script:Msa = 'owner@example.invalid'
        $script:BaseManifest = [ordered]@{
            'minisforum-ms01' = [ordered]@{ itemId = '00000000-0000-4000-8000-000000000001'; name = 'linux login'; username = 'fixture-user'; status = 'active' }
            'dtm-work'        = [ordered]@{ itemId = '00000000-0000-4000-8000-000000000002'; name = 'dtm-work fleet-rdp'; username = 'DTM-WORK\fleet-rdp'
                host = 'dtm-work'; rdpFile = 'Documents\dtm-work.rdp'; sshAlias = 'dtm-work-ts'; status = 'active-fleet-rdp'
            }
            'dtm-work-msa'    = [ordered]@{ itemId = '00000000-0000-4000-8000-000000000003'; name = 'dtm-microsoft'; username = $script:Msa
                rdpUserName = "MicrosoftAccount\$($script:Msa)"; host = 'dtm-work'; rdpFile = 'Documents\dtm-work-msa.rdp'; restrictedAdmin = $true
                sshAlias = 'dtm-work-ts'; status = 'restricted-admin'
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
        function Get-FixtureManifestCopy {
            # A deep copy, so one test's edits never leak into another.
            return ($script:BaseManifest | ConvertTo-Json -Depth 5 | ConvertFrom-Json -AsHashtable)
        }
    }

    BeforeEach {
        Set-FixtureManifest -Manifest $script:BaseManifest
        Get-ChildItem -LiteralPath $script:HomeRoot -Recurse -Force -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath (Join-Path $script:Root 'backups') -Recurse -Force -ErrorAction SilentlyContinue
        Mock -ModuleName MachineCredentials Get-MachineRdpProfileRoot { $script:HomeRoot }
        Mock -ModuleName MachineCredentials Invoke-MachineBwCommand { $script:VaultItems[[string]$Arguments[2]] | ConvertTo-Json -Depth 4 }
        Mock -ModuleName MachineCredentials Write-MachineRdpCredentialBlob { }
        Mock -ModuleName MachineCredentials Remove-MachineRdpCredentialBlob { $true }
        Mock -ModuleName MachineCredentials Start-Process { }
    }

    Describe 'RDP profile naming' {
        # Protects: the fleet profile's address and credential target are the short host name.
        # Detects: a fleet profile resolving to the tailnet name would overwrite the MSA profile's TERMSRV credential.
        # Needs: Pester 5, TestDrive; no vault or network.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Resolve-MachineRdpProfile
        It 'gives a fleet profile the short host name as address and TERMSRV target' {
            $p = InModuleScope MachineCredentials { Resolve-MachineRdpProfile -Name 'dtm-work' }
            $p.Address | Should -BeExactly 'dtm-work'
            $p.Target | Should -BeExactly 'TERMSRV/dtm-work'
            $p.RdpUserName | Should -BeExactly 'DTM-WORK\fleet-rdp'
            $p.RestrictedAdmin | Should -BeFalse
        }

        # Protects: an MSA (restrictedAdmin) profile defaults to <host>.vpn.dtmventures.com and uses rdpUserName.
        # Detects: mstsc looks up TERMSRV/<full address> literally; a shared address would sign one profile in as the other's account.
        # Needs: Pester 5, TestDrive; no vault or network.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Resolve-MachineRdpProfile
        It 'gives an MSA profile the tailnet name and the MicrosoftAccount user name' {
            $p = InModuleScope MachineCredentials { Resolve-MachineRdpProfile -Name 'dtm-work-msa' }
            $p.Address | Should -BeExactly 'dtm-work.vpn.dtmventures.com'
            $p.Target | Should -BeExactly 'TERMSRV/dtm-work.vpn.dtmventures.com'
            $p.Username | Should -BeExactly 'owner@example.invalid'
            $p.RdpUserName | Should -BeExactly 'MicrosoftAccount\owner@example.invalid'
            $p.RdpFile | Should -Be (Join-Path $script:HomeRoot 'Documents\dtm-work-msa.rdp')
        }

        # Protects: an explicit 'address' overrides the default rules.
        # Detects: a host that needs a different DNS name could not be configured without code changes.
        # Needs: Pester 5, TestDrive; no vault or network.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Resolve-MachineRdpProfile
        It 'uses an explicit address in preference to the derived one' {
            $m = Get-FixtureManifestCopy
            $m['dtm-work-msa']['address'] = 'dtm-work-msa.example.invalid'
            Set-FixtureManifest -Manifest $m
            (InModuleScope MachineCredentials { Resolve-MachineRdpProfile -Name 'dtm-work-msa' }).Target | Should -BeExactly 'TERMSRV/dtm-work-msa.example.invalid'
        }

        # Protects: two profiles that share an address with different accounts are refused before any write.
        # Detects: one TERMSRV target holds one credential; the second profile would silently sign in as the first account.
        # Needs: Pester 5, TestDrive; mocked vault and CredWrite.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Assert-MachineRdpAddressUnique
        It 'refuses a profile whose address collides with another account' {
            $m = Get-FixtureManifestCopy
            $m['dtm-work-msa']['address'] = 'dtm-work'
            Set-FixtureManifest -Manifest $m
            { Set-MachineRdpStoredCredential -Profile 'dtm-work-msa' -Confirm:$false } | Should -Throw '*both use TERMSRV/dtm-work*'
            Should -Invoke -ModuleName MachineCredentials Write-MachineRdpCredentialBlob -Times 0 -Exactly
        }

        # Protects: the old GNOME entry without host or rdpFile still works for reference lookups.
        # Detects: a schema change that broke existing Get-MachineRdpCredential minisforum-ms01 callers.
        # Needs: Pester 5, TestDrive; no vault or network.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpCredential
        It 'keeps the host-less minisforum-ms01 entry readable and refuses to store a credential for it' {
            $r = Get-MachineRdpCredential 'minisforum-ms01'
            $r.Username | Should -BeExactly 'fixture-user'
            $r.RdpUserName | Should -BeExactly 'fixture-user'
            $r.Address | Should -BeNullOrEmpty
            { Set-MachineRdpStoredCredential -Profile 'minisforum-ms01' -Confirm:$false } | Should -Throw '*no host or address*'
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

    Describe 'Set-MachineRdpStoredCredential and Remove-MachineRdpStoredCredential' {
        # Protects: the MSA credential goes to TERMSRV/<host>.vpn.dtmventures.com as MicrosoftAccount\<msa>, once.
        # Detects: a write to the short-name target (replacing fleet-rdp) or under the bare e-mail.
        # Needs: Pester 5; vault and CredWrite wrappers mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Set-MachineRdpStoredCredential
        It 'writes the MSA credential to its own TERMSRV target only' {
            $r = Set-MachineRdpStoredCredential -Profile 'dtm-work-msa' -Confirm:$false
            $r.Target | Should -BeExactly 'TERMSRV/dtm-work.vpn.dtmventures.com'
            Should -Invoke -ModuleName MachineCredentials Write-MachineRdpCredentialBlob -Times 1 -Exactly -ParameterFilter {
                $Target -ceq 'TERMSRV/dtm-work.vpn.dtmventures.com' -and $UserName -ceq 'MicrosoftAccount\owner@example.invalid' -and $CharCount -eq 'synthetic-msa'.Length -and $Secret -ne [IntPtr]::Zero
            }
        }

        # Protects: -WhatIf performs no vault read and no CredWrite.
        # Detects: a preview that still unlocks the vault or changes Credential Manager.
        # Needs: Pester 5; vault and CredWrite wrappers mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Set-MachineRdpStoredCredential
        It 'reads no vault item and writes nothing under -WhatIf' {
            Set-MachineRdpStoredCredential -Profile 'dtm-work' -WhatIf
            Should -Invoke -ModuleName MachineCredentials Invoke-MachineBwCommand -Times 0 -Exactly
            Should -Invoke -ModuleName MachineCredentials Write-MachineRdpCredentialBlob -Times 0 -Exactly
        }

        # Protects: a legacy 'aliases' list is reported, not written.
        # Detects: re-creating the stale TERMSRV/<host>.vpn.dtmventures.com -> fleet-rdp entry the MSA profile must own.
        # Needs: Pester 5; vault and CredWrite wrappers mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Set-MachineRdpStoredCredential
        It 'warns about a legacy alias and writes only the profile address' {
            $m = Get-FixtureManifestCopy
            $m['dtm-work']['aliases'] = @('dtm-work.vpn.dtmventures.com')
            Set-FixtureManifest -Manifest $m
            $null = Set-MachineRdpStoredCredential -Profile 'dtm-work' -Confirm:$false -WarningVariable warnings -WarningAction SilentlyContinue
            ($warnings -join ' ') | Should -Match 'TERMSRV/dtm-work\.vpn\.dtmventures\.com'
            Should -Invoke -ModuleName MachineCredentials Write-MachineRdpCredentialBlob -Times 1 -Exactly -ParameterFilter { $Target -ceq 'TERMSRV/dtm-work' }
            Should -Invoke -ModuleName MachineCredentials Write-MachineRdpCredentialBlob -Times 1 -Exactly
        }

        # Protects: a stale target can be deleted by name, -WhatIf deletes nothing, and only TERMSRV targets are accepted.
        # Detects: the cleanup helper deleting an unrelated Windows credential, or deleting during a preview.
        # Needs: Pester 5; CredDelete wrapper mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Remove-MachineRdpStoredCredential
        It 'removes a named stale TERMSRV target, previews without deleting and rejects other targets' {
            Remove-MachineRdpStoredCredential -Target 'TERMSRV/dtm-work.vpn.dtmventures.com' -WhatIf
            Should -Invoke -ModuleName MachineCredentials Remove-MachineRdpCredentialBlob -Times 0 -Exactly
            $r = Remove-MachineRdpStoredCredential -Target 'TERMSRV/dtm-work.vpn.dtmventures.com' -Confirm:$false
            $r.Removed | Should -BeTrue
            Should -Invoke -ModuleName MachineCredentials Remove-MachineRdpCredentialBlob -Times 1 -Exactly -ParameterFilter { $Target -ceq 'TERMSRV/dtm-work.vpn.dtmventures.com' }
            { Remove-MachineRdpStoredCredential -Target 'git:https://github.com' -Confirm:$false } | Should -Throw
        }

        # Protects: -Profile resolves the profile's own target and reports an absent credential as Removed = false.
        # Detects: deleting the wrong account's credential, or failing when nothing was stored (CredDeleteW 1168).
        # Needs: Pester 5; CredDelete wrapper mocked to report absence.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Remove-MachineRdpStoredCredential
        It 'removes by profile and reports an absent credential without failing' {
            Mock -ModuleName MachineCredentials Remove-MachineRdpCredentialBlob { $false }
            $r = Remove-MachineRdpStoredCredential -Profile 'dtm-work-msa' -Confirm:$false
            $r.Target | Should -BeExactly 'TERMSRV/dtm-work.vpn.dtmventures.com'
            $r.Removed | Should -BeFalse
        }
    }

    Describe 'New-MachineRdpProfile' {
        BeforeAll {
            $script:Required = @(
                'full address:s:dtm-work.vpn.dtmventures.com', 'username:s:MicrosoftAccount\owner@example.invalid',
                'prompt for credentials:i:0', 'promptcredentialonce:i:0', 'enablecredsspsupport:i:1', 'authentication level:i:2',
                'negotiate security layer:i:1', 'enablerdsaadauth:i:0', 'redirectclipboard:i:1', 'autoreconnection enabled:i:1',
                'screen mode id:i:2', 'use multimon:i:0'
            )
        }

        # Protects: a new .rdp is UTF-16LE with BOM, CRLF, and carries every managed key with its fixed value.
        # Detects: an encoding mstsc misreads, or a missing key that brings back the credential prompt or AAD auth.
        # Needs: Pester 5, TestDrive.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 New-MachineRdpProfile, ConvertTo-MachineRdpFileText
        It 'creates a UTF-16LE file with BOM and every managed setting' {
            $r = New-MachineRdpProfile -Profile 'dtm-work-msa' -Confirm:$false
            $r.Changed | Should -BeTrue
            $bytes = [IO.File]::ReadAllBytes($r.Path)
            $bytes[0] | Should -Be 0xFF
            $bytes[1] | Should -Be 0xFE
            $text = [Text.Encoding]::Unicode.GetString($bytes, 2, $bytes.Length - 2)
            $text | Should -Match "`r`n"
            $lines = $text -split "`r`n"
            foreach ($line in $script:Required) { $lines | Should -Contain $line }
        }

        # Protects: user lines survive an update, managed keys are replaced, and the old file is backed up by content hash.
        # Detects: dropped user tweaks (resolution, drives), duplicate managed keys, or a datetime-named backup.
        # Needs: Pester 5, TestDrive.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 New-MachineRdpProfile
        It 'keeps unmanaged lines, replaces managed ones and backs up the previous file' {
            $path = Join-Path $script:HomeRoot 'Documents\dtm-work-msa.rdp'
            $null = New-Item -ItemType Directory -Path (Split-Path $path) -Force
            $old = "full address:s:dtm-work`r`nscreen mode id:i:1`r`ndesktopwidth:i:1920`r`nPrompt For Credentials:i:1`r`ndrivestoredirect:s:C:\;`r`n"
            [IO.File]::WriteAllText($path, $old, [Text.UnicodeEncoding]::new($false, $true))
            $r = New-MachineRdpProfile -Profile 'dtm-work-msa' -Confirm:$false
            $lines = [IO.File]::ReadAllText($path) -split "`r`n" | Where-Object { $_ }
            $lines | Should -Contain 'desktopwidth:i:1920'
            $lines | Should -Contain 'drivestoredirect:s:C:\;'
            @($lines | Where-Object { $_ -like 'full address:*' }) | Should -Be @('full address:s:dtm-work.vpn.dtmventures.com')
            @($lines | Where-Object { $_ -like 'screen mode id:*' }) | Should -Be @('screen mode id:i:2')
            @($lines | Where-Object { $_ -like 'prompt for credentials:*' }) | Should -Be @('prompt for credentials:i:0')
            (Split-Path -Leaf $r.BackupPath) | Should -Match '^dtm-work-msa\.rdp\.[0-9a-f]{16}\.bak$'
            [IO.File]::ReadAllText($r.BackupPath) | Should -BeExactly $old
        }

        # Protects: a second run on an unchanged file neither rewrites it nor adds a backup.
        # Detects: churn that fills backups\rdp-profiles or touches OneDrive-synced files on every launch.
        # Needs: Pester 5, TestDrive.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 New-MachineRdpProfile
        It 'is idempotent' {
            $first = New-MachineRdpProfile -Profile 'dtm-work' -Confirm:$false
            $second = New-MachineRdpProfile -Profile 'dtm-work' -Confirm:$false
            $first.Changed | Should -BeTrue
            $second.Changed | Should -BeFalse
            Test-Path -LiteralPath (Join-Path $script:Root 'backups') | Should -BeFalse
        }

        # Protects: -WhatIf creates no file, directory or backup.
        # Detects: a preview that overwrites the owner's .rdp file.
        # Needs: Pester 5, TestDrive.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 New-MachineRdpProfile
        It 'writes nothing under -WhatIf' {
            New-MachineRdpProfile -Profile 'dtm-work' -WhatIf
            Test-Path -LiteralPath (Join-Path $script:HomeRoot 'Documents') | Should -BeFalse
            Test-Path -LiteralPath (Join-Path $script:Root 'backups') | Should -BeFalse
        }
    }

    Describe 'Start-MachineDesktop' {
        # Protects: MSA profiles launch mstsc /restrictedAdmin "<file>" after refreshing their own credential.
        # Detects: a normal MSA launch ends at Winlogon result 1326 (online passwordless rejection).
        # Needs: Pester 5, TestDrive; vault, CredWrite and Start-Process mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Start-MachineDesktop, Get-MachineRdpLaunchArgument
        It 'launches an MSA profile with /restrictedAdmin after refreshing its credential' {
            Start-MachineDesktop -Profile 'dtm-work-msa' -Confirm:$false
            $file = Join-Path $script:HomeRoot 'Documents\dtm-work-msa.rdp'
            Test-Path -LiteralPath $file | Should -BeTrue
            Should -Invoke -ModuleName MachineCredentials Write-MachineRdpCredentialBlob -Times 1 -Exactly -ParameterFilter { $Target -ceq 'TERMSRV/dtm-work.vpn.dtmventures.com' }
            Should -Invoke -ModuleName MachineCredentials Start-Process -Times 1 -Exactly -ParameterFilter {
                $FilePath -eq 'mstsc.exe' -and $ArgumentList.Count -eq 2 -and $ArgumentList[0] -ceq '/restrictedAdmin' -and $ArgumentList[1] -eq "`"$file`""
            }
        }

        # Protects: fleet profiles never get /restrictedAdmin.
        # Detects: Restricted Admin on the fleet-rdp path would drop credential delegation without need.
        # Needs: Pester 5, TestDrive; vault, CredWrite and Start-Process mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Get-MachineRdpLaunchArgument
        It 'launches a fleet profile without /restrictedAdmin' {
            Start-MachineDesktop -Profile 'dtm-work' -Confirm:$false
            Should -Invoke -ModuleName MachineCredentials Start-Process -Times 1 -Exactly -ParameterFilter { $ArgumentList.Count -eq 1 -and $ArgumentList -notcontains '/restrictedAdmin' }
        }

        # Protects: -WhatIf creates no .rdp, reads no vault, writes no credential and starts no process.
        # Detects: a preview that launches mstsc or changes Credential Manager.
        # Needs: Pester 5, TestDrive; all side effects mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Start-MachineDesktop
        It 'performs no writes and no launch under -WhatIf' {
            Start-MachineDesktop -Profile 'dtm-work-msa' -WhatIf
            Test-Path -LiteralPath (Join-Path $script:HomeRoot 'Documents') | Should -BeFalse
            Should -Invoke -ModuleName MachineCredentials Invoke-MachineBwCommand -Times 0 -Exactly
            Should -Invoke -ModuleName MachineCredentials Write-MachineRdpCredentialBlob -Times 0 -Exactly
            Should -Invoke -ModuleName MachineCredentials Start-Process -Times 0 -Exactly
        }

        # Protects: -SkipCredentialRefresh and a profile without itemId both launch without touching the vault.
        # Detects: a launch blocked on a vault unlock the owner skipped, or a crash for a prompt-only profile.
        # Needs: Pester 5, TestDrive; vault, CredWrite and Start-Process mocked.
        # Breadcrumb: Tools/SystemScripts/Machine/MachineCredentials.psm1 Start-MachineDesktop
        It 'skips the refresh when asked or when the profile has no itemId' {
            Start-MachineDesktop -Profile 'dtm-work' -SkipCredentialRefresh -Confirm:$false
            $m = Get-FixtureManifestCopy
            $m['dtm-work-msa'].Remove('itemId')
            Set-FixtureManifest -Manifest $m
            Start-MachineDesktop -Profile 'dtm-work-msa' -Confirm:$false -WarningVariable warnings -WarningAction SilentlyContinue
            ($warnings -join ' ') | Should -Match 'no Bitwarden itemId'
            Should -Invoke -ModuleName MachineCredentials Invoke-MachineBwCommand -Times 0 -Exactly
            Should -Invoke -ModuleName MachineCredentials Start-Process -Times 2 -Exactly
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
    }
}
