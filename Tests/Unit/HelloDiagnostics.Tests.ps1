#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }
<#
Why these tests exist: the dtm-carbon-two Windows Hello / passkey investigation
was misled three times by parsers that could not fail loudly - a PIN check that
only knew local accounts, an HRESULT conversion that overflowed, and a time
service that had never synced without anything saying so. Each format is pinned
here with a literal fixture so a regression fails a test instead of producing a
confident wrong verdict. All identifiers below are synthetic. The one real hash
is SHA-256("google.com"), which is public.
#>

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    Import-Module (Join-Path $script:RepoRoot 'Tools' 'HelloDiagnostics.psm1') -Force

    $script:Sid = 'S-1-5-21-1111111111-2222222222-3333333333-1001'
    $script:Container = '00000000-0000-0000-0000-00000000c0de'
    $script:GoogleRpHash = 'd4c9d9027326271a89ce51fcaf328ed673f17be33469ff979e8ab8dd501e664f'
    $script:Handle = [Convert]::ToHexString([Text.Encoding]::ASCII.GetBytes('EXAMPLE_ACCOUNT:42')).ToLowerInvariant()
}

Describe 'ConvertTo-HResult / Format-HResult' -Tag 'Unit', 'Portable' {
    # [uint32]0x80098044 throws in PowerShell (the literal is a negative Int32), and
    # a DLL scan written that way failed 3,985 times without finding anything.
    It 'normalises every spelling of 0x80098044 to the same value' {
        foreach ($v in '0x80098044', '0X80098044', '80098044', '-2146860988', '2148106308', -2146860988, [uint32]2148106308, [long]2148106308) {
            Format-HResult -Value $v | Should -Be '0x80098044' -Because "input '$v' ($($v.GetType().Name))"
        }
    }

    It 'keeps short Win32-style codes as hex when prefixed and decimal when not' {
        Format-HResult -Value '0x4C7' | Should -Be '0x000004C7'
        Format-HResult -Value '1223' | Should -Be '0x000004C7'
    }

    It 'rejects text that is not an HRESULT instead of guessing' {
        { ConvertTo-HResult -Value 'not-a-code' } | Should -Throw
        { ConvertTo-HResult -Value ([long]5000000000) } | Should -Throw
    }
}

Describe 'Get-KnownHResult' -Tag 'Unit', 'Portable' {
    # The WebAuthN event log prints 0x80098044 as "Unknown HResult"; the report must not.
    It 'names WINBIO_E_INVALID_TICKET from any spelling' {
        (Get-KnownHResult -Value -2146860988).Name | Should -Be 'WINBIO_E_INVALID_TICKET'
        (Get-KnownHResult -Value '0x8009000b').Name | Should -Be 'NTE_BAD_KEY_STATE'
    }
    It 'returns nothing for a code it has not confirmed, rather than inventing a name' {
        Get-KnownHResult -Value '0x80001234' | Should -BeNullOrEmpty
    }
}

Describe 'Get-PassportKeyClass' -Tag 'Unit', 'Portable' {
    # certutil indents every key line; a '^S-1-5' anchor on untrimmed text read zero keys.
    It 'classifies indented lines and ignores non-key lines' {
        $lines = @(
            "  $script:Sid/$script:Container/login.live.com//0123456789abcdef",
            '  RSA',
            '',
            'CertUtil: -key command completed successfully.'
        )
        $out = @($lines | ForEach-Object { Get-PassportKeyClass -Line $_ } | Where-Object { $_ })
        $out.Count | Should -Be 1
        $out[0].Class | Should -Be 'MicrosoftAccount'
        $out[0].Account | Should -Be '0123456789abcdef'
        $out[0].Sid | Should -Be $script:Sid
    }

    It 'recognises the Entra / workplace-join key with tenant and UPN' {
        $k = Get-PassportKeyClass -Line "  $script:Sid/$script:Container/login.windows.net/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee/user@example.com"
        $k.Class | Should -Be 'EntraAccount'
        $k.Authority | Should -Be 'login.windows.net/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee'
        $k.Account | Should -Be 'user@example.com'
    }

    It 'recognises the local-account uvkey' {
        (Get-PassportKeyClass -Line "  $script:Sid/$script:Container//uvkey-0123ABCD").Class | Should -Be 'LocalPin'
    }

    It 'reads a passkey name as <rpIdHash>_<userHandle>, not as a hex relying party' {
        # The earlier code comment said the RP was hex-encoded after the '_'. It is the
        # user handle; the part before is SHA-256(rpId), equal to WebAuthN 1104 RpIdHash.
        $k = Get-PassportKeyClass -Line "  $script:Sid/$script:Container/FIDO_AUTHENTICATOR//$($script:GoogleRpHash)_$($script:Handle)"
        $k.Class | Should -Be 'Passkey'
        $k.RpIdHash | Should -Be $script:GoogleRpHash
        $k.RpId | Should -Be 'google.com'
        $k.UserHandle | Should -Be 'EXAMPLE_ACCOUNT:42'
    }

    It 'leaves an unknown relying party unnamed and a binary handle as hex' {
        $hash = 'ab' * 32
        $k = Get-PassportKeyClass -Line "  $script:Sid/$script:Container/FIDO_AUTHENTICATOR//$($hash)_00ff10"
        $k.RpId | Should -BeNullOrEmpty
        $k.UserHandle | Should -Be 'hex:00ff10'
    }
}

Describe 'Get-HelloContainerSummary' -Tag 'Unit', 'Portable' {
    # POSITIVE CONTROL for the carbon-two false negative: a Microsoft-account user
    # has no uvkey, and the old rule reported "No PIN protector found".
    It 'reports a PIN-protected container for a Microsoft-account user with no uvkey' {
        $keys = @(
            Get-PassportKeyClass -Line "  $script:Sid/$script:Container/login.live.com//0123456789abcdef"
            Get-PassportKeyClass -Line "  $script:Sid/$script:Container/FIDO_AUTHENTICATOR//$($script:GoogleRpHash)_$($script:Handle)"
        )
        $s = Get-HelloContainerSummary -Keys $keys
        $s.ContainerPresent | Should -BeTrue
        $s.LocalPin | Should -Be 0
        $s.MicrosoftAccount | Should -Be 1
        $s.Passkey | Should -Be 1
        $s.Total | Should -Be 2
    }

    It 'reports no container when the store is empty' {
        (Get-HelloContainerSummary -Keys @()).ContainerPresent | Should -BeFalse
    }
}

Describe 'ConvertFrom-EssStateMessage' -Tag 'Unit', 'Portable' {
    # Literal event 1116 message as Get-WinEvent returned it on the affected host:
    # every pair run together, no separators. A line-based parser reads nothing.
    BeforeAll {
        $script:Ess = "The Windows Biometric Service's ESS state configuration:Requires TPM: falseVBS capable: trueNon VBS Windows Hello: falseVBS Windows Hello: trueRequires VBS Runnig: falseRequires VBS Encryption keys: falseRequires enablement: trueManaged by policy: falseNon VBS Bio Enrollments: trueVBS Bio enrollments: trueESS face sensor: falseESS fpr sensor: trueRequires isolated process: falseBlocked non ESS fpr: falseBlocked non ESS camera: falseIs device ESS state default: false"
    }

    It 'parses the run-together pairs, keeping "Non VBS Windows Hello" distinct from "VBS Windows Hello"' {
        $r = ConvertFrom-EssStateMessage -Message $script:Ess
        $r['VBS Windows Hello'] | Should -BeTrue
        $r['Non VBS Windows Hello'] | Should -BeFalse
        $r['ESS face sensor'] | Should -BeFalse
        $r['ESS fpr sensor'] | Should -BeTrue
        $r.Count | Should -Be 16
    }

    It 'parses the same message when it is line-separated' {
        $r = ConvertFrom-EssStateMessage -Message ($script:Ess -replace '(true|false)', "`$1`r`n")
        $r['ESS face sensor'] | Should -BeFalse
        $r.Count | Should -Be 16
    }

    It 'returns an empty result, not defaults, for unrelated text' {
        (ConvertFrom-EssStateMessage -Message 'The Windows Biometric Service started.').Count | Should -Be 0
    }
}

Describe 'Get-WinBioVsmGap' -Tag 'Unit', 'Portable' {
    # The affected host: face+fingerprint enrolled (10), only fingerprint in VSM (8),
    # VBS-backed Hello on. Face unlocked Windows but every passkey assertion failed.
    It 'flags face enrolled outside VSM on a VBS-Hello device' {
        $g = Get-WinBioVsmGap -EnrolledFactors 10 -VirtualSecureModeFactors 8 -NonVsmFactors 10 -VbsWindowsHello $true
        $g.IsFault | Should -BeTrue
        $g.NonVsmOnlyFactors | Should -Be @('Face')
    }
    It 'does not flag the same split when VBS-backed Hello is off' {
        (Get-WinBioVsmGap -EnrolledFactors 10 -VirtualSecureModeFactors 8 -NonVsmFactors 10 -VbsWindowsHello $false).IsFault | Should -BeFalse
    }
    It 'does not flag a device where every factor is in VSM' {
        (Get-WinBioVsmGap -EnrolledFactors 10 -VirtualSecureModeFactors 10 -NonVsmFactors 10 -VbsWindowsHello $true).IsFault | Should -BeFalse
    }
    It 'does not flag when the ESS state is unknown' {
        (Get-WinBioVsmGap -EnrolledFactors 10 -VirtualSecureModeFactors 8 -NonVsmFactors 10 -VbsWindowsHello $null).IsFault | Should -BeFalse
    }
}

Describe 'ConvertFrom-W32tmStatus' -Tag 'Unit', 'Portable' {
    It 'detects the never-synced local-clock state (literal output from the affected host)' {
        $lines = @(
            'Leap Indicator: 3(not synchronized)',
            'Stratum: 0 (unspecified)',
            'Precision: -23 (119.209ns per tick)',
            'Root Delay: 0.0000000s',
            'Root Dispersion: 0.0000000s',
            'ReferenceId: 0x00000000 (unspecified)',
            'Last Successful Sync Time: unspecified',
            'Source: Local CMOS Clock'
        )
        $s = ConvertFrom-W32tmStatus -Lines $lines
        $s.Parsed | Should -BeTrue
        $s.NeverSynced | Should -BeTrue
        $s.LocalClockSource | Should -BeTrue
        $s.Unsynchronized | Should -BeTrue
        $s.Stratum | Should -Be 0
    }

    It 'reports a synchronised peer as healthy' {
        $lines = @(
            'Leap Indicator: 0(no warning)',
            'Stratum: 3 (secondary reference - syncd by (S)NTP)',
            'Last Successful Sync Time: 12/10/2026 1:51:53 PM',
            'Source: pool.ntp.org,0x9'
        )
        $s = ConvertFrom-W32tmStatus -Lines $lines
        $s.NeverSynced | Should -BeFalse
        $s.LocalClockSource | Should -BeFalse
        $s.Unsynchronized | Should -BeFalse
        $s.Source | Should -Be 'pool.ntp.org,0x9'
    }

    It 'says Parsed=false for localized output instead of calling it healthy' {
        $s = ConvertFrom-W32tmStatus -Lines @('Sprungindikator: 3(nicht synchronisiert)', 'Quelle: Lokale CMOS-Uhr')
        $s.Parsed | Should -BeFalse
    }
}

Describe 'ConvertFrom-W32tmStripchart' -Tag 'Unit', 'Portable' {
    It 'extracts offsets and counts error samples' {
        $lines = @(
            'Tracking time.windows.com [192.0.2.10:123].',
            'Collecting 4 samples.',
            'The current time is 12/10/2026 1:28:54 PM.',
            '13:28:54, +00.7379147s',
            '13:28:56, +00.7381007s',
            '13:28:58, -01.2500000s',
            '13:29:00, error: 0x800705B4'
        )
        $r = ConvertFrom-W32tmStripchart -Lines $lines
        $r.Samples | Should -Be 3
        $r.Errors | Should -Be 1
        $r.MedianSeconds | Should -Be 0.7379147
        $r.MaxAbsSeconds | Should -Be 1.25
    }
    It 'returns no median when every sample failed' {
        $r = ConvertFrom-W32tmStripchart -Lines @('13:29:00, error: 0x800705B4')
        $r.Samples | Should -Be 0
        $r.MedianSeconds | Should -BeNullOrEmpty
    }
}

Describe 'Get-NgcAssertionSummary' -Tag 'Unit', 'Portable' {
    # One browser prompt held two ticket failures and a PIN success; only the
    # per-attempt view shows it.
    It 'counts attempts and decodes failure codes from WebAuthN 1023/1024/1025 text' {
        $ev = @(
            [pscustomobject]@{ Id = 1023; Message = 'WebAuthN Ngc GetAssertion started. TransactionId: {x}' }
            [pscustomobject]@{ Id = 1025; Message = 'WebAuthN Ngc GetAssertion completed. TransactionId: {x} Error: 0x80098044. Unknown HResult Error code: 0x80098044' }
            [pscustomobject]@{ Id = 1023; Message = 'started' }
            [pscustomobject]@{ Id = 1025; Message = 'completed. Error: 0x8009000B. Key not valid for use in specified state.' }
            [pscustomobject]@{ Id = 1023; Message = 'started' }
            [pscustomobject]@{ Id = 1024; Message = 'WebAuthN Ngc GetAssertion completed.' }
            [pscustomobject]@{ Id = 2106; Message = 'noise' }
        )
        $s = Get-NgcAssertionSummary -Events $ev
        $s.Started | Should -Be 3
        $s.Succeeded | Should -Be 1
        $s.Failed | Should -Be 2
        $s.Failures[0].Name | Should -Be 'WINBIO_E_INVALID_TICKET'
        $s.Failures[1].Name | Should -Be 'NTE_BAD_KEY_STATE'
    }
}

Describe 'ESS readiness: SDEV, SECUREDEVICE, BIOS and filter binding' -Tag 'Unit', 'Portable' {
    # Why: the carbon-two root cause sits in firmware. EWBS=Disable means no ACPI
    # SDEV table, no CM_DEVCAP_SECUREDEVICE on the IR camera or its xHCI, and a
    # companion filter that is configured but never bound. Each of those reads is
    # pinned here with synthetic input so the readiness verdict cannot drift.
    BeforeAll {
        function New-SdevFixture {
            # One PCIe endpoint (xHCI at 00:14.0) plus one ACPI-namespace device
            # (the camera node) - the shape seen on hosts where face passkeys work.
            $pcie = [System.Collections.Generic.List[byte]]::new()
            $pcie.AddRange([byte[]](1, 0x01))                              # type 1 PCIe endpoint, flags
            $pcie.AddRange([BitConverter]::GetBytes([uint16]18))           # length
            $pcie.AddRange([BitConverter]::GetBytes([uint16]0))            # segment
            $pcie.AddRange([BitConverter]::GetBytes([uint16]0))            # start bus
            $pcie.AddRange([BitConverter]::GetBytes([uint16]16))           # path offset
            $pcie.AddRange([BitConverter]::GetBytes([uint16]2))            # path length
            $pcie.AddRange([BitConverter]::GetBytes([uint16]0))            # vendor offset
            $pcie.AddRange([BitConverter]::GetBytes([uint16]0))            # vendor length
            $pcie.AddRange([byte[]](0x14, 0x00))                           # device 0x14, function 0

            $name = [Text.Encoding]::ASCII.GetBytes("\_SB.PC00.XHCI.RHUB.HS08.ICAM`0")
            $acpi = [System.Collections.Generic.List[byte]]::new()
            $acpi.AddRange([byte[]](0, 0x01))                              # type 0 ACPI namespace, flags
            $acpi.AddRange([BitConverter]::GetBytes([uint16](12 + $name.Length)))
            $acpi.AddRange([BitConverter]::GetBytes([uint16]12))           # id offset
            $acpi.AddRange([BitConverter]::GetBytes([uint16]$name.Length)) # id length
            $acpi.AddRange([BitConverter]::GetBytes([uint16]0))            # vendor offset
            $acpi.AddRange([BitConverter]::GetBytes([uint16]0))            # vendor length
            $acpi.AddRange($name)

            $total = 36 + $pcie.Count + $acpi.Count
            $hdr = [byte[]]::new(36)
            [Text.Encoding]::ASCII.GetBytes('SDEV').CopyTo($hdr, 0)
            [BitConverter]::GetBytes([uint32]$total).CopyTo($hdr, 4)
            $hdr[8] = 1
            [Text.Encoding]::ASCII.GetBytes('OEMXYZ').CopyTo($hdr, 10)
            [Text.Encoding]::ASCII.GetBytes('TESTTBL ').CopyTo($hdr, 16)
            [byte[]]($hdr + $pcie.ToArray() + $acpi.ToArray())
        }
        $script:SdevBytes = New-SdevFixture
    }

    It 'parses one PCIe endpoint and one ACPI-namespace device' {
        $s = ConvertFrom-SdevTable -Bytes $script:SdevBytes
        $s.Present | Should -BeTrue
        $s.Malformed | Should -BeFalse
        $s.OemId | Should -Be 'OEMXYZ'
        $s.Entries.Count | Should -Be 2
        $s.Entries[0].Type | Should -Be 'PcieEndpoint'
        $s.Entries[0].Path | Should -Be '14.0'
        $s.Entries[1].Type | Should -Be 'AcpiNamespace'
        $s.Entries[1].Name | Should -Be '\_SB.PC00.XHCI.RHUB.HS08.ICAM'
    }

    It 'reports an absent table (EWBS=Disable) as not present, not as malformed' {
        $s = ConvertFrom-SdevTable -Bytes $null
        $s.Present | Should -BeFalse
        $s.Malformed | Should -BeFalse
        @($s.Entries).Count | Should -Be 0
    }

    It 'flags a truncated table as malformed instead of throwing' {
        $cut = $script:SdevBytes[0..45]
        { ConvertFrom-SdevTable -Bytes $cut } | Should -Not -Throw
        (ConvertFrom-SdevTable -Bytes $cut).Malformed | Should -BeTrue
        (ConvertFrom-SdevTable -Bytes ([Text.Encoding]::ASCII.GetBytes('XXXX' + ('0' * 40)))).Malformed | Should -BeTrue
    }

    Context 'header Length that disagrees with the buffer' {
        # Why: the header Length is a uint32 the firmware controls. A cast to [int]
        # overflowed on 0xFFFFFFFF, and a Length shorter than the header, longer
        # than the buffer, or leaving bytes no entry accounts for was accepted
        # silently. Each must read as Malformed so the report says UNKNOWN
        # instead of a confident secure-device list (review on PR #524).
        BeforeAll {
            function Set-SdevLength([byte[]]$Bytes, [uint32]$Length) {
                $copy = [byte[]]$Bytes.Clone()
                [BitConverter]::GetBytes($Length).CopyTo($copy, 4)
                , $copy
            }
        }

        It 'the well-formed fixture is not malformed (positive control)' {
            (ConvertFrom-SdevTable -Bytes $script:SdevBytes).Malformed | Should -BeFalse
        }

        It 'flags Length 0xFFFFFFFF without throwing' {
            $b = Set-SdevLength $script:SdevBytes ([uint32]::MaxValue)
            { ConvertFrom-SdevTable -Bytes $b } | Should -Not -Throw
            (ConvertFrom-SdevTable -Bytes $b).Malformed | Should -BeTrue
        }

        It 'flags a Length shorter than the 36-byte header' {
            (ConvertFrom-SdevTable -Bytes (Set-SdevLength $script:SdevBytes 20)).Malformed | Should -BeTrue
        }

        It 'flags a Length longer than the buffer' {
            $b = Set-SdevLength $script:SdevBytes ([uint32]($script:SdevBytes.Length + 10))
            (ConvertFrom-SdevTable -Bytes $b).Malformed | Should -BeTrue
        }

        It 'flags trailing bytes inside Length that no entry accounts for' {
            $b = [byte[]]($script:SdevBytes + [byte[]](0xAA, 0xBB))
            $b = Set-SdevLength $b ([uint32]$b.Length)
            (ConvertFrom-SdevTable -Bytes $b).Malformed | Should -BeTrue
        }
    }

    It 'tests the CM_DEVCAP_SECUREDEVICE bit (0x400) and nothing else' {
        # 0xA4 is the IR camera's real capability value with EWBS=Disable.
        Test-DevCapSecureDevice -Capabilities 0xA4 | Should -BeFalse
        Test-DevCapSecureDevice -Capabilities 0x4A4 | Should -BeTrue
        Test-DevCapSecureDevice -Capabilities 0x400 | Should -BeTrue
        Test-DevCapSecureDevice -Capabilities 0x3FF | Should -BeFalse
        Test-DevCapSecureDevice -Capabilities $null | Should -BeFalse
    }

    It 'reads the EWBS value by exact name from Lenovo_BiosSetting strings' {
        $settings = @(
            '', 'FingerprintSecurityMode,Normal',
            'EnhancedWindowsBiometricSecurityExtra,Enable',
            'EnhancedWindowsBiometricSecurity,Disable;[Optional:Disable,Enable]'
        )
        Get-LenovoBiosSettingValue -CurrentSetting $settings -Name 'EnhancedWindowsBiometricSecurity' | Should -Be 'Disable'
        Get-LenovoBiosSettingValue -CurrentSetting $settings -Name 'NoSuchOption' | Should -BeNullOrEmpty
    }

    It 'separates a configured lower filter from one bound in the live stack' {
        $r = @(Compare-DeviceFilterBinding -LowerFilters @('WdmCompanionFilter') -Stack @('\Driver\ksthunk', '\Driver\usbvideo', '\Driver\ACPI', '\Driver\usbccgp'))
        $r[0].Bound | Should -BeFalse
        $r = @(Compare-DeviceFilterBinding -LowerFilters @('WdmCompanionFilter') -Stack @('\Driver\ksthunk', '\Driver\usbvideo', '\Driver\WdmCompanionFilter', '\Driver\ACPI'))
        $r[0].Bound | Should -BeTrue
        @(Compare-DeviceFilterBinding -LowerFilters $null -Stack @('\Driver\x')).Count | Should -Be 0
    }

    It 'returns $null for an absent PnP property instead of throwing under StrictMode' {
        Set-StrictMode -Version Latest
        $props = @([pscustomobject]@{ KeyName = 'DEVPKEY_Device_Capabilities'; Data = 0xA4 })
        Select-PnpPropertyData -Properties $props -Key 'DEVPKEY_Device_Capabilities' | Should -Be 0xA4
        Select-PnpPropertyData -Properties $props -Key 'DEVPKEY_Device_LowerFilters' | Should -BeNullOrEmpty
        Select-PnpPropertyData -Properties @() -Key 'X' | Should -BeNullOrEmpty
    }

    It 'calls the affected-host state a fault and names EWBS as the likely fix' {
        $r = Get-EssCameraReadiness -IrCameraPresent $true -VbsWindowsHello $true -IrSecureDevice $false `
            -ControllerSecureDevice $false -SdevPresent $false -EwbsValue 'Disable'
        $r.IsFault | Should -BeTrue
        $r.Reasons | Should -Contain 'firmware publishes no ACPI SDEV table'
        $r.LikelyFix | Should -Match 'EnhancedWindowsBiometricSecurity'
    }

    It 'does not call a secure camera, or a non-VBS device, a fault' {
        (Get-EssCameraReadiness -IrCameraPresent $true -VbsWindowsHello $true -IrSecureDevice $true -ControllerSecureDevice $true -SdevPresent $true -EwbsValue 'Enable').IsFault | Should -BeFalse
        (Get-EssCameraReadiness -IrCameraPresent $true -VbsWindowsHello $false -IrSecureDevice $false -SdevPresent $false -EwbsValue 'Disable').IsFault | Should -BeFalse
        (Get-EssCameraReadiness -IrCameraPresent $false -VbsWindowsHello $true -IrSecureDevice $null).IsFault | Should -BeFalse
    }

    It 'does not blame EWBS when it is already enabled' {
        $r = Get-EssCameraReadiness -IrCameraPresent $true -VbsWindowsHello $true -IrSecureDevice $false -SdevPresent $true -EwbsValue 'Enable'
        $r.LikelyFix | Should -Not -Match '^Likely fix: enable'
    }
}

Describe 'Find-WindowsErrorText' -Tag 'Unit' -Skip:(-not $IsWindows) {
    # POSITIVE CONTROL against a real message table: if this cannot find the WinBio
    # code in winbio.dll, the tool's "no text found" answer means nothing.
    It 'resolves 0x80098044 from winbio.dll on the fast path' {
        $r = @(Find-WindowsErrorText -HResult '0x80098044' -FastOnly)
        ($r | Where-Object Dll -eq 'winbio.dll').Text | Should -Match 'ticket'
    }

    It '-Full scans every DLL even when the fast path already matched' {
        # Why: -Full used to return as soon as a fast-path DLL matched, so the
        # promised full scan never ran (review on PR #524). Two copies of
        # winbio.dll in a private directory keep this to seconds, not a minute:
        # the fast list names one, and only a real full scan finds the other.
        $sys = Join-Path ([Environment]::SystemDirectory) 'winbio.dll'
        $dir = Join-Path $TestDrive 'sys'
        New-Item -ItemType Directory -Path $dir | Out-Null
        Copy-Item -LiteralPath $sys -Destination (Join-Path $dir 'winbio.dll')
        Copy-Item -LiteralPath $sys -Destination (Join-Path $dir 'winbio-copy.dll')
        $culture = [Globalization.CultureInfo]::CurrentUICulture.Name
        $mui = Join-Path ([Environment]::SystemDirectory) $culture 'winbio.dll.mui'
        if (Test-Path -LiteralPath $mui) {
            $muiDir = Join-Path $dir $culture
            New-Item -ItemType Directory -Path $muiDir | Out-Null
            Copy-Item -LiteralPath $mui -Destination (Join-Path $muiDir 'winbio.dll.mui')
            Copy-Item -LiteralPath $mui -Destination (Join-Path $muiDir 'winbio-copy.dll.mui')
        }

        $fast = @(Find-WindowsErrorText -HResult '0x80098044' -FastDll 'winbio.dll' -SystemDirectory $dir)
        @($fast.Dll) | Should -Be @('winbio.dll') -Because 'without -Full a fast-path hit ends the search (positive control)'
        $full = @(Find-WindowsErrorText -HResult '0x80098044' -FastDll 'winbio.dll' -SystemDirectory $dir -Full)
        @($full.Dll | Sort-Object) | Should -Be @('winbio-copy.dll', 'winbio.dll')
    }

    It 'the script passes -Full through to the module function' {
        $ast = [System.Management.Automation.Language.Parser]::ParseFile((Join-Path $script:RepoRoot 'Tools' 'Find-WindowsErrorText.ps1'), [ref]$null, [ref]$null)
        $calls = @($ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.CommandAst] -and $n.GetCommandName() -eq 'Find-WindowsErrorText' }, $true))
        $calls.Count | Should -BeGreaterThan 0 -Because 'positive control: the module calls must be visible'
        $withFull = @($calls | Where-Object { @($_.CommandElements | Where-Object { $_ -is [System.Management.Automation.Language.CommandParameterAst] -and $_.ParameterName -eq 'Full' }).Count -gt 0 })
        $withFull.Count | Should -BeGreaterThan 0
    }
}

Describe 'Get-RegistryValueOrNull empty provider response' -Tag 'Unit', 'Portable' {
    # Protects: the passkey probe continues when WinBio has a key with no values.
    # Detects: dereferencing the absent property object under StrictMode.
    # Needs: a mocked provider that returns an explicit null property object.
    # Breadcrumb: Tools/HelloDiagnostics.psm1
    It 'returns null when a registry key yields no properties under StrictMode' {
        Mock Get-ItemProperty -ModuleName HelloDiagnostics { return $null }

        $result = & (Get-Module HelloDiagnostics) {
            Set-StrictMode -Version Latest
            Get-RegistryValueOrNull -Path 'Fixture:\empty-key' -Name 'LastBioUseTime'
        }

        [object]::ReferenceEquals($null, $result) | Should -BeTrue
        Should -Invoke Get-ItemProperty -ModuleName HelloDiagnostics -Times 1 -Exactly -Scope It -ParameterFilter {
            $LiteralPath -eq 'Fixture:\empty-key'
        }
    }
}

Describe 'Get-RegistryValueOrNull' -Tag 'Unit' -Skip:(-not $IsWindows) {
    # Why: the probe read WinBio's LastBioUseTime as
    # (Get-ItemProperty $key).LastBioUseTime. Under Set-StrictMode -Version Latest
    # that throws PropertyNotFoundStrict when the AccountInfo key or the value is
    # absent: PIN-only users, or before the first biometric use (review on PR #524).
    BeforeAll {
        New-Item -Path 'TestRegistry:\acct' | Out-Null
        New-ItemProperty -Path 'TestRegistry:\acct' -Name 'Present' -Value 42 -PropertyType DWord | Out-Null
    }

    It 'returns the value when it exists (positive control)' {
        Set-StrictMode -Version Latest
        Get-RegistryValueOrNull -Path 'TestRegistry:\acct' -Name 'Present' | Should -Be 42
    }

    It 'returns $null for a missing value under StrictMode' {
        Set-StrictMode -Version Latest
        Get-RegistryValueOrNull -Path 'TestRegistry:\acct' -Name 'LastBioUseTime' | Should -BeNullOrEmpty
    }

    It 'returns $null for a missing key under StrictMode' {
        Set-StrictMode -Version Latest
        Get-RegistryValueOrNull -Path 'TestRegistry:\no-such-key' -Name 'LastBioUseTime' | Should -BeNullOrEmpty
    }

    It 'Invoke-PasskeyProbe reads LastBioUseTime only through the safe helper' {
        $text = Get-Content -LiteralPath (Join-Path $script:RepoRoot 'Tools' 'Invoke-PasskeyProbe.ps1') -Raw
        $text | Should -Match "Get-RegistryValueOrNull[^\r\n]*-Name 'LastBioUseTime'" -Because 'positive control: the safe read must be present'
        $text | Should -Not -Match '\)\.LastBioUseTime\b'
    }
}

Describe 'Hello/passkey tool scripts' -Tag 'Unit' {
    BeforeAll {
        $script:Tools = 'Invoke-PasskeyProbe.ps1', 'Find-WindowsErrorText.ps1', 'Test-TimeSync.ps1', 'Test-HardwareHealth.ps1' |
            ForEach-Object { Join-Path $script:RepoRoot 'Tools' $_ }
    }

    It 'parses without error: <_>' -ForEach @('Invoke-PasskeyProbe.ps1', 'Find-WindowsErrorText.ps1', 'Test-TimeSync.ps1', 'Test-HardwareHealth.ps1', 'Get-SecureDeviceState.ps1', 'HelloDiagnostics.psm1') {
        $errors = $null
        [void][System.Management.Automation.Language.Parser]::ParseFile((Join-Path $script:RepoRoot 'Tools' $_), [ref]$null, [ref]$errors)
        @($errors) | Should -BeNullOrEmpty
    }

    It 'prints help for --help without side effects: <_>' -ForEach @('Invoke-PasskeyProbe.ps1', 'Find-WindowsErrorText.ps1', 'Test-TimeSync.ps1', 'Get-SecureDeviceState.ps1') {
        $out = & pwsh -NoLogo -NoProfile -File (Join-Path $script:RepoRoot 'Tools' $_) '--help' 2>&1
        ($out | Out-String) | Should -Match 'SYNOPSIS'
    }

    It 'Invoke-PasskeyProbe -DryRun shows no prompt and writes nothing' {
        # The probe raises an interactive Windows Security prompt; DryRun must not.
        $dir = Join-Path $TestDrive 'probe-out'
        $out = & pwsh -NoLogo -NoProfile -File (Join-Path $script:RepoRoot 'Tools' 'Invoke-PasskeyProbe.ps1') -Label t -OutDir $dir -DryRun 2>&1
        $LASTEXITCODE | Should -Be 0
        ($out | Out-String) | Should -Match 'DRY RUN'
        Test-Path -LiteralPath $dir | Should -BeFalse
    }

    It 'Test-TimeSync only queries w32tm - never configures or resyncs it' {
        # The remedy text tells a human to run /config and /resync; the tool itself must not.
        $path = Join-Path $script:RepoRoot 'Tools' 'Test-TimeSync.ps1'
        $ast = [System.Management.Automation.Language.Parser]::ParseFile($path, [ref]$null, [ref]$null)
        $calls = @($ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.CommandAst] -and
                    $n.CommandElements[0].Extent.Text -eq '$w32tm' }, $true))
        $calls.Count | Should -BeGreaterThan 0 -Because 'the check must actually find the w32tm invocations'
        foreach ($c in $calls) {
            $c.Extent.Text | Should -Match '^\& \$w32tm /(query|stripchart)\b' -Because 'only read-only w32tm verbs are allowed'
        }
        $invoked = @($ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.CommandAst] }, $true) |
            ForEach-Object { $_.GetCommandName() } | Where-Object { $_ })
        foreach ($f in 'Start-Service', 'Restart-Service', 'Set-Service', 'Set-ItemProperty', 'Set-Date') {
            $invoked | Should -Not -Contain $f
        }
    }
    It 'never changes BIOS settings: <_>' -ForEach @('Get-SecureDeviceState.ps1', 'Test-HardwareHealth.ps1') {
        # EWBS is reported, and named as the likely fix, but flipping it is a human
        # decision in F1 setup. Lenovo exposes SetBiosSetting/SaveBiosSettings via
        # WMI methods, so any WMI/CIM method call is forbidden here.
        $ast = [System.Management.Automation.Language.Parser]::ParseFile((Join-Path $script:RepoRoot 'Tools' $_), [ref]$null, [ref]$null)
        $invoked = @($ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.CommandAst] }, $true) |
            ForEach-Object { $_.GetCommandName() } | Where-Object { $_ })
        $invoked | Should -Contain 'Get-CimInstance' -Because 'positive control: the BIOS read must be visible to this check'
        foreach ($f in 'Invoke-CimMethod', 'Invoke-WmiMethod', 'Set-CimInstance', 'Set-WmiInstance') {
            $invoked | Should -Not -Contain $f
        }
        (Get-Content -LiteralPath (Join-Path $script:RepoRoot 'Tools' $_) -Raw) | Should -Not -Match '\.(SetBiosSetting|SaveBiosSettings)\('
    }
}
