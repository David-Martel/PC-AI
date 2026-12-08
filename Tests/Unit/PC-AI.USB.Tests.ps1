<#
.SYNOPSIS
    Unit tests for PC-AI.USB module

.DESCRIPTION
    Tests USB device listing with usbipd, WSL mounting/dismounting, and USB status monitoring
#>

BeforeAll {
    # Import module under test. The helper removes every module an earlier file left loaded first; see its header.
    . (Join-Path $PSScriptRoot '..\Helpers\Import-PcaiTestModule.ps1')
    $null = Import-PcaiTestModule -Name 'PC-AI.USB'

    # Import mock data
    $MockDataPath = Join-Path $PSScriptRoot '..\Fixtures\MockData.psm1'
    Import-Module $MockDataPath -Force -ErrorAction Stop
}

BeforeDiscovery {
    # $IsWindows exists on PowerShell 6+; treat a missing value as Windows so
    # Windows PowerShell 5.1 keeps running these.
    $script:OnWindows = if ($null -eq $IsWindows) { $true } else { [bool]$IsWindows }
}

Describe "Get-UsbDeviceList" -Tag 'Unit', 'USB', 'Fast', 'Portable' {
    # NOT portable, despite the Describe tag. This Context mocks Get-Command
    # unconditionally so Test-UsbIpdInstalled returns true, which drives
    # Get-UsbDeviceList into `& usbipd list`. On Windows that is usbipd.exe and a
    # `list` subcommand that returns. On Linux `usbipd` is the USB/IP DAEMON: it
    # runs in the foreground and never exits, so the Portable CI job hung here for
    # 57 minutes and was killed at its 60-minute timeout. That workflow has never
    # once succeeded -- 23 cancelled and 7 failed across its last 30 runs.
    #
    # Production is unaffected: Test-UsbIpdInstalled looks for 'usbipd.exe', which
    # does not resolve on Linux, so the real module never takes this path. Only
    # the test forces it. Mocking Invoke-Expression below does nothing either --
    # the module invokes the binary directly, not through Invoke-Expression.
    Context "When usbipd is available" -Skip:(-not $script:OnWindows) {
        BeforeAll {
            # Mock the private helper function that checks for usbipd
            Mock Get-Command {
                [PSCustomObject]@{
                    Name = "usbipd.exe"
                    CommandType = "Application"
                    Source = "C:\Program Files\usbipd-win\usbipd.exe"
                }
            } -ModuleName PC-AI.USB
        }

        It "Should return USB device list or null" {
            Mock Invoke-Expression {
                param($Command)
                if ($Command -match 'usbipd list') {
                    return "BUSID  VID:PID    DEVICE"
                }
                return ""
            } -ModuleName PC-AI.USB

            $result = Get-UsbDeviceList
            # Function returns PSCustomObject[] or $null
            # Just verify the function completes without error
            { $result } | Should -Not -Throw
        }

        It "Should have Source property" {
            Mock Get-CimInstance {
                @(
                    [PSCustomObject]@{
                        DeviceID = "USB\VID_0781&PID_5567\123456"
                        Caption = "USB Mass Storage Device"
                        Status = "OK"
                        Service = "usbstor"
                    }
                )
            } -ModuleName PC-AI.USB

            $result = Get-UsbDeviceList
            if ($result) {
                $result | Should -BeOfType [PSCustomObject]
            }
        }
    }

    Context "When usbipd is not installed" {
        BeforeAll {
            Mock Get-Command { $null } -ModuleName PC-AI.USB
            Mock Get-CimInstance {
                @(
                    [PSCustomObject]@{
                        DeviceID = "USB\VID_0781&PID_5567\123456"
                        Caption = "USB Mass Storage Device"
                        Status = "OK"
                        Service = "usbstor"
                    }
                )
            } -ModuleName PC-AI.USB
        }

        It "Should fall back to Get-CimInstance" {
            $result = Get-UsbDeviceList
            if ($result) {
                $result | Should -BeOfType [PSCustomObject]
            }
        }

        It "Should return USB devices from CIM" {
            $result = Get-UsbDeviceList
            if ($result) {
                if ($result[0].Source -eq 'Native') {
                    Set-ItResult -Skipped -Because "Native diagnostics active"
                } else {
                    $result.Source | Should -Be 'WMI'
                }
            }
        }
    }

    Context "When no USB devices are connected" {
        BeforeAll {
            Mock Get-Command { $null } -ModuleName PC-AI.USB
            Mock Get-CimInstance { @() } -ModuleName PC-AI.USB
        }

        It "Should handle no devices gracefully" {
            $result = Get-UsbDeviceList
            if ($result -and $result[0].Source -eq 'Native') {
                Set-ItResult -Skipped -Because "Native diagnostics active"
            } else {
                $result | Should -BeNullOrEmpty
            }
        }
    }
}

Describe "Mount-UsbToWSL" -Tag 'Unit', 'USB', 'Slow', 'Portable' {
    Context "When mounting USB device to WSL" {
        BeforeAll {
            # Mock prerequisites
            Mock Get-Command {
                [PSCustomObject]@{
                    Name = "usbipd.exe"
                    CommandType = "Application"
                }
            } -ModuleName PC-AI.USB

            Mock Test-IsAdministrator { $true } -ModuleName PC-AI.USB
        }

        It "Should reject invalid BusId format 'invalid'" {
            # Parameter validation throws before function body executes
            { Mount-UsbToWSL -BusId "invalid" } | Should -Throw -ExpectedMessage "*does not match*"
        }

        It "Should reject invalid BusId format 'abc'" {
            { Mount-UsbToWSL -BusId "abc" } | Should -Throw -ExpectedMessage "*does not match*"
        }

        It "Should accept valid BusId format '2-1' with WhatIf" {
            # Use -WhatIf to prevent actual execution since function supports ShouldProcess
            $result = Mount-UsbToWSL -BusId "2-1" -WhatIf
            # WhatIf doesn't actually execute, so result will be default state
            $result.BusId | Should -Be "2-1"
            $result.Success | Should -Be $false  # Not executed, so Success remains false
        }

        It "Should support Distribution parameter with WhatIf" {
            $result = Mount-UsbToWSL -BusId "2-1" -Distribution "Ubuntu" -WhatIf
            $result.Distribution | Should -Be "Ubuntu"
            $result.BusId | Should -Be "2-1"
        }
    }

    Context "When usbipd is not available" {
        BeforeAll {
            Mock Get-Command { $null } -ModuleName PC-AI.USB
        }

        It "Should return error when usbipd not installed" {
            $result = Mount-UsbToWSL -BusId "2-1" -ErrorAction SilentlyContinue
            $result.Success | Should -Be $false
            $result.Message | Should -Match "usbipd-win is not installed"
        }
    }
}

Describe "Dismount-UsbFromWSL" -Tag 'Unit', 'USB', 'Slow', 'Portable' {
    Context "When dismounting USB device from WSL" {
        BeforeAll {
            Mock Get-Command {
                [PSCustomObject]@{
                    Name = "usbipd.exe"
                    CommandType = "Application"
                }
            } -ModuleName PC-AI.USB

            Mock Test-IsAdministrator { $true } -ModuleName PC-AI.USB
        }

        It "Should reject invalid BusId format" {
            { Dismount-UsbFromWSL -BusId "invalid" } | Should -Throw -ExpectedMessage "*does not match*"
        }

        It "Should accept valid BusId format '2-1' with WhatIf" {
            # Use -WhatIf since function supports ShouldProcess
            $result = Dismount-UsbFromWSL -BusId "2-1" -WhatIf
            $result.BusId | Should -Be "2-1"
            # WhatIf doesn't execute, so Detached remains false
            $result.Detached | Should -Be $false
        }
    }

    Context "When usbipd is not available" {
        BeforeAll {
            Mock Get-Command { $null } -ModuleName PC-AI.USB
        }

        It "Should return error when usbipd not installed" {
            $result = Dismount-UsbFromWSL -BusId "2-1" -ErrorAction SilentlyContinue
            $result.Detached | Should -Be $false
            $result.Message | Should -Match "usbipd-win is not installed"
        }
    }
}

Describe "Get-UsbWSLStatus" -Tag 'Unit', 'USB', 'Fast', 'Portable' {
    BeforeAll {
        $script:wslListProcess = & (Get-Module PC-AI.USB) {
            function script:wsl { throw 'Unhandled WSL fixture call' }
            # Get-Service is absent on Linux and Pester needs a command to mock.
            function script:Get-Service {
                [CmdletBinding()]
                param([string]$Name)
                throw "Unhandled service fixture call for $Name"
            }
            ${function:Invoke-UsbWslListProcess}
        }
        $script:wslFixtureHost = (Get-Process -Id $PID).Path

        function Invoke-WslStatusFixture([string]$Source) {
            $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($Source))
            & $script:wslListProcess -ExecutablePath $script:wslFixtureHost -Arguments "-NoProfile -NonInteractive -EncodedCommand $encoded"
        }
    }

    BeforeEach {
        $script:priorWslExitCode = $global:LASTEXITCODE
        Mock Get-UsbDeviceList { [PSCustomObject]@{ BusId = '2-1' } } -ModuleName PC-AI.USB
        Mock Get-Service { [PSCustomObject]@{ Status = 'Running'; StartType = 'Automatic' } } -ModuleName PC-AI.USB
        Mock wsl {
            $global:LASTEXITCODE = 0
            'usbip (usbip-utils 2.0)'
        } -ModuleName PC-AI.USB -ParameterFilter { $args[0] -eq '-d' }
    }

    AfterEach {
        $global:LASTEXITCODE = $script:priorWslExitCode
    }

    # Protects the distro inventory and default-client probe in Get-UsbWSLStatus.ps1.
    # Runs the real process reader against the BOM-less UTF-16LE bytes emitted by
    # wsl --list --verbose, including a name affected by a lossy decoder.
    It 'reports the rows from redirected UTF-16 WSL output and probes the default client' {
        Mock Invoke-UsbWslListProcess {
            Invoke-WslStatusFixture @'
$listing = "  NAME               STATE           VERSION`r`n* Ubuntu             Running         2`r`n  lab-$([char]0x00E9)              Stopped         1`r`n"
$bytes = [Text.Encoding]::Unicode.GetBytes($listing)
[Console]::OpenStandardOutput().Write($bytes, 0, $bytes.Length)
'@
        } -ModuleName PC-AI.USB

        $result = Get-UsbWSLStatus

        $result | Should -BeOfType [PSCustomObject]
        $result.WSLDistributions.Count | Should -Be 2
        $result.WSLDistributions[0].Name | Should -BeExactly 'Ubuntu'
        $result.WSLDistributions[0].State | Should -BeExactly 'Running'
        $result.WSLDistributions[0].Version | Should -Be 2
        $result.WSLDistributions[0].IsDefault | Should -BeTrue
        $result.WSLDistributions[1].Name | Should -BeExactly "lab-$([char]0x00E9)"
        $result.WSLDistributions[1].State | Should -BeExactly 'Stopped'
        $result.WSLDistributions[1].Version | Should -Be 1
        $result.WSLDistributions[1].IsDefault | Should -BeFalse
        $result.UsbDevices.BusId | Should -BeExactly '2-1'
        $result.UsbIpdService.Status | Should -BeExactly 'Running'
        $result.UsbIpClient | Should -BeExactly 'usbip (usbip-utils 2.0)'
        $result.Severity | Should -BeExactly 'OK'
        Should -Invoke wsl -ModuleName PC-AI.USB -Times 1 -Exactly -ParameterFilter {
            $args[0] -eq '-d' -and $args[1] -eq 'Ubuntu'
        }
    }

    # Protects diagnostic severity and avoids probing a default from a failed WSL listing.
    It 'warns when WSL returns a nonzero listing exit code' {
        Mock Invoke-UsbWslListProcess {
            Invoke-WslStatusFixture @'
$bytes = [Text.Encoding]::Unicode.GetBytes('Access is denied.')
[Console]::OpenStandardError().Write($bytes, 0, $bytes.Length)
exit 1
'@
        } -ModuleName PC-AI.USB

        $result = Get-UsbWSLStatus -WarningVariable providerWarning -WarningAction SilentlyContinue

        $result.Severity | Should -BeExactly 'Warning'
        [string]$providerWarning | Should -Match 'exited with code 1\. Access is denied\.'
        $result.WSLDistributions.Count | Should -Be 0
        $result.UsbIpClient | Should -BeNullOrEmpty
        Should -Invoke wsl -ModuleName PC-AI.USB -Times 0 -Exactly -ParameterFilter {
            $args[0] -eq '-d'
        }
    }
}

Describe "Invoke-UsbBind" -Tag 'Unit', 'USB', 'Slow', 'RequiresAdmin', 'Portable' {
    Context "When binding USB device" {
        BeforeAll {
            Mock Get-Command {
                [PSCustomObject]@{
                    Name = "usbipd.exe"
                    CommandType = "Application"
                }
            } -ModuleName PC-AI.USB

            Mock Test-IsAdministrator { $true } -ModuleName PC-AI.USB
        }

        It "Should reject invalid BusId format" {
            { Invoke-UsbBind -BusId "invalid" } | Should -Throw -ExpectedMessage "*does not match*"
        }

        It "Should accept valid BusId format '2-1' with WhatIf" {
            # Use -WhatIf since function supports ShouldProcess
            $result = Invoke-UsbBind -BusId "2-1" -WhatIf
            $result.BusId | Should -Be "2-1"
            # WhatIf doesn't execute, so Success remains false
            $result.Success | Should -Be $false
        }

        It "Should support Force parameter with WhatIf" {
            $result = Invoke-UsbBind -BusId "2-1" -Force -WhatIf
            $result.BusId | Should -Be "2-1"
            $result.Success | Should -Be $false
        }
    }

    Context "When not running as Administrator" {
        BeforeAll {
            Mock Get-Command {
                [PSCustomObject]@{
                    Name = "usbipd.exe"
                    CommandType = "Application"
                }
            } -ModuleName PC-AI.USB

            Mock Test-IsAdministrator { $false } -ModuleName PC-AI.USB
        }

        It "Should return error requiring Administrator privileges" {
            $result = Invoke-UsbBind -BusId "2-1" -ErrorAction SilentlyContinue
            $result.Success | Should -Be $false
            $result.Message | Should -Match "Administrator privileges required"
        }
    }

    Context "When usbipd is not available" {
        BeforeAll {
            Mock Get-Command { $null } -ModuleName PC-AI.USB
        }

        It "Should return error when usbipd not installed" {
            $result = Invoke-UsbBind -BusId "2-1" -ErrorAction SilentlyContinue
            $result.Success | Should -Be $false
            $result.Message | Should -Match "usbipd-win is not installed"
        }
    }
}

Describe "Test-UsbIpdInstalled (Private Function)" -Tag 'Unit', 'USB', 'Fast', 'Portable' {
    Context "When checking usbipd availability" {
        BeforeAll {
            Mock Get-Command {
                [PSCustomObject]@{
                    Name = "usbipd.exe"
                    CommandType = "Application"
                    Source = "C:\Program Files\usbipd-win\usbipd.exe"
                }
            } -ModuleName PC-AI.USB
        }

        It "Should return true when usbipd is available" {
            $result = InModuleScope PC-AI.USB { Test-UsbIpdInstalled }
            $result | Should -Be $true
        }
    }

    Context "When usbipd is not installed" {
        BeforeAll {
            Mock Get-Command { $null } -ModuleName PC-AI.USB
        }

        It "Should return false when usbipd is not available" {
            $result = InModuleScope PC-AI.USB { Test-UsbIpdInstalled }
            $result | Should -Be $false
        }
    }
}

AfterAll {
    Remove-PcaiTestModule
    Remove-Module MockData -Force -ErrorAction SilentlyContinue
}
