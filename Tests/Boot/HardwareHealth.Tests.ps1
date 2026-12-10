#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $script:ToolPath = Join-Path $script:RepoRoot 'Tools' 'Test-HardwareHealth.ps1'
}

Describe 'WinBio enrollment evidence' -Tag 'Unit', 'Portable' {
    BeforeAll {
        $ast = [System.Management.Automation.Language.Parser]::ParseFile(
            $script:ToolPath, [ref]$null, [ref]$null)
        $report = $ast.Find({
            param($node)
            $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
                $node.Name -eq 'Write-PcaiBiometricEnrollment'
        }, $true)
        if (-not $report) { throw 'The production biometric evidence reporter is missing.' }
        . ([scriptblock]::Create($report.Extent.Text))
        function Add-Finding {
            param($Severity, $Area, $Item, $Detail, $Remedy)
            [pscustomobject]@{ Severity = $Severity; Area = $Area; Item = $Item; Detail = $Detail; Remedy = $Remedy }
        }
        $script:FixtureAccount = 'HKLM:\fixture\WinBio\AccountInfo\fixture-user'
    }

    # Protects: biometrics remain unknown when the current user's enrollment evidence is unavailable.
    # Detects: a denied read, a missing value, or unrecognized data becoming a false zero enrollment.
    # Needs: simulated registry provider responses only.
    # Breadcrumb: Tools/Test-HardwareHealth.ps1::Write-PcaiBiometricEnrollment.
    It 'reports <Case> WinBio evidence as unknown' -ForEach @(
        @{ Case = 'denied'; Data = $null; Denied = $true }
        @{ Case = 'missing'; Data = [pscustomobject]@{}; Denied = $false }
        @{ Case = 'malformed'; Data = [pscustomobject]@{ EnrolledFactors = 'unknown' }; Denied = $false }
        @{ Case = 'unrecognized'; Data = [pscustomobject]@{ EnrolledFactors = 32 }; Denied = $false }
    ) {
        Mock Get-ItemProperty {
            if ($Denied) { throw [UnauthorizedAccessException]::new('fixture denial') }
            $Data
        }
        $finding = Write-PcaiBiometricEnrollment -AccountPath $script:FixtureAccount
        $finding.Item | Should -BeExactly 'Biometric enrolment'
        $finding.Severity | Should -BeExactly 'WARN'
        $finding.Detail | Should -Match 'UNKNOWN'
        $finding.Detail | Should -Not -Match 'No biometric|Not enrolled'
        Should -Invoke Get-ItemProperty -Times 1 -Exactly -ParameterFilter {
            $LiteralPath -eq $script:FixtureAccount -and $ErrorAction -eq 'Stop'
        }
    }

    # Protects: a readable mask remains affirmative evidence for absent or enrolled factors.
    # Detects: marking an explicit zero as unknown or dropping readable face and fingerprint bits.
    # Needs: synthetic zero and enrolled WinBio DWORD values.
    # Breadcrumb: Tools/Test-HardwareHealth.ps1::Write-PcaiBiometricEnrollment.
    It 'reports <Case> factors from a readable WinBio mask' -ForEach @(
        @{ Case = 'no'; FixtureValue = 0; DetailPattern = '^No biometric factor enrolled' }
        @{ Case = 'face and fingerprint'; FixtureValue = 10; DetailPattern = '^Enrolled: Face, Fingerprint' }
    ) {
        Mock Get-ItemProperty { [pscustomobject]@{ EnrolledFactors = $FixtureValue } }
        $finding = Write-PcaiBiometricEnrollment -AccountPath $script:FixtureAccount
        $finding.Severity | Should -BeExactly 'INFO'
        $finding.Detail | Should -Match $DetailPattern
    }

    # Protects: enrollment and ESS coverage use the same current-user provider result.
    # Detects: losing the VSM split, changing a real zero to unknown, or reading the registry twice.
    # Needs: a mock WinBio record with a face and fingerprint enrollment and an explicit zero case.
    # Breadcrumb: Tools/Test-HardwareHealth.ps1::Write-PcaiBiometricEnrollment.
    It 'captures the <Case> ESS mask from the enrollment read' -ForEach @(
        @{ Case = 'split'; Vsm = [uint32]8; NonVsm = 10 }
        @{ Case = 'explicit zero'; Vsm = [uint32]0; NonVsm = 10 }
    ) {
        Mock Get-ItemProperty {
            [pscustomobject]@{ EnrolledFactors = 10; VirtualSecureModeFactors = $Vsm; NonVsmFactors = $NonVsm }
        }
        $observed = $null
        $finding = Write-PcaiBiometricEnrollment -AccountPath $script:FixtureAccount -Evidence ([ref]$observed)
        $finding.Detail | Should -Match '^Enrolled: Face, Fingerprint'
        $observed.EnrolledFactors | Should -Be 10
        $observed.VirtualSecureModeFactors | Should -Be $Vsm
        $observed.NonVsmFactors | Should -Be $NonVsm
        Should -Invoke Get-ItemProperty -Times 1 -Exactly -ParameterFilter {
            $LiteralPath -eq $script:FixtureAccount -and $ErrorAction -eq 'Stop'
        }
    }

    # Protects: unreadable or incomplete provider data remains unknown for ESS coverage.
    # Detects: stale evidence after denial or coercion of an invalid supplemental mask to a real DWORD.
    # Needs: mocked denied, partial, and malformed registry replies.
    # Breadcrumb: Tools/Test-HardwareHealth.ps1::Write-PcaiBiometricEnrollment.
    It 'keeps unavailable <Case> ESS evidence unknown' -ForEach @(
        @{ Case = 'denied'; Data = $null; Denied = $true }
        @{ Case = 'supplemental-only'; Data = [pscustomobject]@{ VirtualSecureModeFactors = 8; NonVsmFactors = 10 }; Denied = $false }
        @{ Case = 'partial'; Data = [pscustomobject]@{ EnrolledFactors = 10 }; Denied = $false }
        @{ Case = 'malformed'; Data = [pscustomobject]@{ EnrolledFactors = 10; VirtualSecureModeFactors = '8'; NonVsmFactors = -1 }; Denied = $false }
    ) {
        Mock Get-ItemProperty {
            if ($Denied) { throw [UnauthorizedAccessException]::new('fixture denial') }
            $Data
        }
        $observed = [pscustomobject]@{ EnrolledFactors = 2; VirtualSecureModeFactors = 2; NonVsmFactors = 2 }
        $finding = Write-PcaiBiometricEnrollment -AccountPath $script:FixtureAccount -Evidence ([ref]$observed)
        if ($Case -in @('denied', 'supplemental-only')) {
            [object]::ReferenceEquals($null, $observed) | Should -BeTrue
            $finding.Detail | Should -Match 'UNKNOWN'
        } else {
            [object]::ReferenceEquals($null, $observed.VirtualSecureModeFactors) | Should -BeTrue
            [object]::ReferenceEquals($null, $observed.NonVsmFactors) | Should -BeTrue
            $finding.Detail | Should -Match '^Enrolled: Face, Fingerprint'
        }
        Should -Invoke Get-ItemProperty -Times 1 -Exactly -ParameterFilter {
            $LiteralPath -eq $script:FixtureAccount -and $ErrorAction -eq 'Stop'
        }
    }
}

Describe 'Test-HardwareHealth' {

    Context 'Static checks' {

        It 'exists' {
            Test-Path -LiteralPath $script:ToolPath | Should -BeTrue
        }

        It 'parses without error' {
            $errors = $null
            [void][System.Management.Automation.Language.Parser]::ParseFile(
                $script:ToolPath, [ref]$null, [ref]$errors)
            @($errors) | Should -BeNullOrEmpty
        }

        It 'is read-only - never INVOKES a device, service or registry mutation' {
            # This reports faults; it must not "helpfully" fix them. Starting a
            # service or reinstalling a driver is a human decision.
            #
            # Asserted against the AST, not a regex over the source. The remedy
            # strings deliberately TELL the operator to run `Start-Service
            # WbioSrvc`, so a substring match flags the advice as if it were a
            # call. Only actual command invocations count.
            $ast = [System.Management.Automation.Language.Parser]::ParseFile(
                $script:ToolPath, [ref]$null, [ref]$null)
            $commands = @($ast.FindAll(
                { param($n) $n -is [System.Management.Automation.Language.CommandAst] }, $true))
            $invoked = @($commands | ForEach-Object { $_.GetCommandName() } |
                Where-Object { $_ } | Sort-Object -Unique)

            $forbidden = 'Start-Service', 'Stop-Service', 'Set-Service', 'Restart-Service',
                         'Enable-PnpDevice', 'Disable-PnpDevice', 'Remove-PnpDevice',
                         'Set-ItemProperty', 'New-ItemProperty', 'Remove-ItemProperty',
                         'Remove-Item', 'pnputil', 'wevtutil', 'sc.exe'

            foreach ($f in $forbidden) {
                $invoked | Should -Not -Contain $f -Because "$f mutates system state"
            }

            # GetCommandName() returns $null for `& $someVariable ...`, so the
            # filter above silently DROPS every variable-invoked native command -
            # a blind spot in the one check whose entire job is to fail.
            #
            # Allowlisting the variable NAME is not enough, and reviewers were
            # right to say so: `$certutil = 'pnputil.exe'` still yields the name
            # `certutil`, and a second `& $certutil -delete ...` would inherit the
            # exemption from the first. The name constrains nothing. So both ends
            # are pinned instead - the exact invocation (verb, flags and all) and
            # the exact expression the variable is assigned.
            $allowedInvocations = @(
                # certutil -user -key LISTS keys; it has no mutating effect.
                "& `$certutil -user -key -csp 'Microsoft Passport Key Storage Provider' 2>&1"
            )
            $allowedAssignments = @{
                certutil = "Join-Path `$env:SystemRoot 'System32\certutil.exe'"
            }

            $norm = { param($t) ($t -replace '\s+', ' ').Trim() }
            $variableInvoked = @($commands | Where-Object { -not $_.GetCommandName() })

            foreach ($c in $variableInvoked) {
                $text = & $norm $c.Extent.Text
                $allowedInvocations | Should -Contain $text -Because @"
This is invoked as a native command through a variable, which GetCommandName()
cannot resolve, so the forbidden-name check above cannot see it. Confirm the WHOLE
invocation is read-only, then add its exact text to `$allowedInvocations.
"@
                # The invocation text is only trustworthy if the variable still
                # points where it did when the invocation was reviewed.
                $varName = $c.CommandElements[0].Extent.Text.TrimStart('$')
                $assignments = @($ast.FindAll({
                        param($n) $n -is [System.Management.Automation.Language.AssignmentStatementAst] -and
                                  $n.Left -is [System.Management.Automation.Language.VariableExpressionAst] -and
                                  $n.Left.VariablePath.UserPath -eq $varName
                    }, $true))
                $assignments.Count | Should -Be 1 -Because "`$$varName must be assigned exactly once, or the reviewed target is not the one invoked"
                (& $norm $assignments[0].Right.Extent.Text) | Should -Be $allowedAssignments[$varName] `
                    -Because "`$$varName was reassigned; the allowlisted invocation no longer describes what runs"
            }
        }

        It 'never enumerates devices with -ErrorAction SilentlyContinue (must fail closed)' {
            # A PnP query that fails must not read as "no faulted devices".
            $content = Get-Content -LiteralPath $script:ToolPath -Raw
            $content | Should -Not -Match 'Get-PnpDevice\s+-ErrorAction\s+SilentlyContinue'
            $content | Should -Match 'Get-PnpDevice\s+-ErrorAction\s+Stop'
        }

        It 'supports --help without touching the system' {
            $out = & pwsh -NoLogo -NoProfile -File $script:ToolPath '--help' 2>&1
            ($out | Out-String) | Should -Match 'SYNOPSIS'
        }
    }

    Context 'Live behaviour' -Skip:(-not $IsWindows -or -not (Get-Command Get-PnpDevice -ErrorAction SilentlyContinue)) {

        BeforeAll {
            $script:JsonPath = Join-Path ([IO.Path]::GetTempPath()) "hwh-$([guid]::NewGuid()).json"
            & pwsh -NoLogo -NoProfile -File $script:ToolPath -OutputJson $script:JsonPath *> $null
            $script:Summary = Get-Content -LiteralPath $script:JsonPath -Raw | ConvertFrom-Json
        }

        AfterAll {
            Remove-Item -LiteralPath $script:JsonPath -ErrorAction SilentlyContinue
        }

        It 'writes a report with a plausible device count' {
            # Windows always enumerates many devices. A tiny number means the
            # query silently returned almost nothing.
            $script:Summary.DevicesPresent | Should -BeGreaterThan 20
        }

        It 'gives every finding a known severity' {
            foreach ($f in @($script:Summary.Findings)) {
                'ERROR', 'WARN', 'INFO' | Should -Contain $f.Severity
            }
        }

        It 'reports the Hello readiness signals independently' {
            # Sensors OK does not mean Hello works, and biometrics are not the
            # only factor - PIN alone is working Hello. Each signal must be
            # surfaced separately or the report is misleading.
            $items = @($script:Summary.Findings | Where-Object { $_.Area -eq 'Hello' } |
                Select-Object -ExpandProperty Item)
            $items | Should -Contain 'WbioSrvc'
            $items | Should -Contain 'NGC credential store'
            $items | Should -Contain 'Biometric enrolment'
            $items | Should -Contain 'PIN and passkeys'
        }

        It 'POSITIVE CONTROL: the PIN/passkey finding matches certutil ground truth' {
            # The previous version of this check read the ACL-protected NGC store
            # and reported an access denial as "nothing enrolled". Assert against
            # the key store directly so a repeat of that failure fails the test.
            $lines = @(& (Join-Path $env:SystemRoot 'System32\certutil.exe') -user -key `
                -csp 'Microsoft Passport Key Storage Provider' 2>&1 | ForEach-Object { "$_".Trim() })
            $keys = @($lines | Where-Object { $_ -like 'S-1-5-*' })

            $finding = @($script:Summary.Findings |
                Where-Object { $_.Area -eq 'Hello' -and $_.Item -eq 'PIN and passkeys' })[0]
            $finding | Should -Not -BeNullOrEmpty

            if ($keys.Count -eq 0) {
                Set-ItResult -Skipped -Because 'no Passport keys on this machine to assert against'
                return
            }
            $finding.Detail | Should -Match "$($keys.Count) Passport key\(s\) total"
            # Any Hello container key proves a PIN: uvkey-* only exists for LOCAL
            # accounts. Requiring it reported "No PIN" on every Microsoft-account
            # user (login.live.com key) - the dtm-carbon-two false negative.
            $containerKeys = @($keys | Where-Object { $_ -match 'uvkey-|/login\.live\.com/|/login\.windows\.net/|/FIDO_AUTHENTICATOR//' })
            if ($containerKeys.Count -gt 0) {
                $finding.Detail | Should -Match 'PIN enrolled'
                $finding.Detail | Should -Not -Match 'no PIN is set'
            }
        }

        It 'decodes WebAuthn NGC failures instead of echoing "Unknown HResult"' {
            # The event log prints 0x80098044 as "Unknown HResult Error code"; the
            # finding must carry the WinBio name that located the carbon-two fault.
            $f = @($script:Summary.Findings | Where-Object { $_.Item -eq 'Passkey (NGC) assertion errors' })
            if ($f.Count -eq 0) {
                Set-ItResult -Skipped -Because 'no WebAuthN 1025 failures in the last 14 days on this machine'
                return
            }
            $f[0].Detail | Should -Not -Match 'Unknown HResult'
            $f[0].Detail | Should -Match '0x[0-9A-F]{8}'
        }

        It 'POSITIVE CONTROL: a device in a non-OK state is reported as an ERROR finding' {
            # If this cannot fail, the tool is decorative. Assert against ground
            # truth from PnP rather than trusting the tool's own output.
            $faulted = @(Get-PnpDevice -ErrorAction SilentlyContinue |
                Where-Object { $_.Present -and $_.Status -ne 'OK' -and $_.Status -ne 'Unknown' })

            if ($faulted.Count -eq 0) {
                Set-ItResult -Skipped -Because 'no faulted device present on this machine right now'
                return
            }

            $reported = @($script:Summary.Findings |
                Where-Object { $_.Area -eq 'Device' -and $_.Severity -eq 'ERROR' })
            $reported.Count | Should -BeGreaterOrEqual 1 -Because "PnP reports $($faulted.Count) faulted device(s)"
        }

        It 'DryRun writes no report file' {
            $tmp = Join-Path ([IO.Path]::GetTempPath()) "hwh-$([guid]::NewGuid()).json"
            & pwsh -NoLogo -NoProfile -File $script:ToolPath -OutputJson $tmp -DryRun *> $null
            Test-Path -LiteralPath $tmp | Should -BeFalse
        }
    }
}
