<#
.SYNOPSIS
    Integration tests for PC_AI diagnostic report generation

.DESCRIPTION
    Tests end-to-end report generation workflow with all modules working together
#>

BeforeAll {
    # Import all modules
    $ModulesPath = Join-Path $PSScriptRoot '..\..\Modules'

    $Modules = @(
        'PC-AI.Hardware'
        'PC-AI.Virtualization'
        'PC-AI.USB'
        'PC-AI.Network'
        'PC-AI.Performance'
        'PC-AI.Cleanup'
        'PC-AI.LLM'
    )

    foreach ($module in $Modules) {
        $modulePath = Join-Path $ModulesPath "$module\$module.psd1"
        if (Test-Path $modulePath) {
            Import-Module $modulePath -Force -ErrorAction Stop
        }
    }

    # Import mock data
    $MockDataPath = Join-Path $PSScriptRoot '..\Fixtures\MockData.psm1'
    Import-Module $MockDataPath -Force -ErrorAction Stop

    # Create test output directory
    $script:TestOutputPath = Join-Path $TestDrive "IntegrationTests"
    New-Item -ItemType Directory -Path $script:TestOutputPath -Force | Out-Null
}

Describe "Full Diagnostic Report Generation" -Tag 'Integration', 'E2E', 'Slow' {
    Context "When generating a complete diagnostic report" {
        BeforeAll {
            # Get-DeviceErrors, Get-UsbStatus and Get-SystemEvents each try a NATIVE
            # probe first and only fall back to CIM/Get-WinEvent. Mocking just the
            # fallback leaves the result dependent on whether some other suite loaded
            # the acceleration modules, which is why this file passes alone and fails
            # in a full run. Force the fallback path deterministically.
            Mock Get-HardwarePnpDevicesNative { $null } -ModuleName PC-AI.Hardware
            Mock Get-HardwareSystemEventsNative { $null } -ModuleName PC-AI.Hardware
            Mock Get-HardwareDiskHealthNative { $null } -ModuleName PC-AI.Hardware

            # Mock all external commands
            Mock Get-CimInstance {
                param($ClassName)
                switch ($ClassName) {
                    'Win32_PnPEntity' { Get-MockDevicesWithErrors }
                    'Win32_NetworkAdapter' { Get-MockNetworkAdapters }
                    default { @() }
                }
            } -ModuleName PC-AI.Hardware

            Mock Invoke-Expression {
                param($Command)
                switch -Wildcard ($Command) {
                    "*wmic diskdrive*" { Get-MockDiskSmartOutput -Health Healthy }
                    "*wsl*" { Get-MockWSLOutput -Command Status }
                    default { "" }
                }
            } -ModuleName PC-AI.Hardware

            Mock Get-WinEvent {
                Get-MockDiskUsbEvents -ErrorType Mixed
            } -ModuleName PC-AI.Hardware

            $script:ReportPath = Join-Path $script:TestOutputPath "DiagnosticReport.txt"
        }

        It "Should generate report without errors" {
            Remove-Item -LiteralPath $script:ReportPath -Force -ErrorAction SilentlyContinue
            { New-DiagnosticReport -OutputPath $script:ReportPath } | Should -Not -Throw
            Test-Path -LiteralPath $script:ReportPath | Should -Be $true
            (Get-Item -LiteralPath $script:ReportPath).Length | Should -BeGreaterThan 0
        }

        It "Should create report file" {
            New-DiagnosticReport -OutputPath $script:ReportPath
            Test-Path $script:ReportPath | Should -Be $true
        }

        It "Should include device error section" {
            New-DiagnosticReport -OutputPath $script:ReportPath
            $content = Get-Content $script:ReportPath -Raw
            $content | Should -Match "Device.*Error|Error.*Device"
        }

        It "Should include disk health section" {
            New-DiagnosticReport -OutputPath $script:ReportPath
            $content = Get-Content $script:ReportPath -Raw
            $content | Should -Match "Disk.*Health|SMART.*Status"
        }

        It "Should include system events section" {
            New-DiagnosticReport -OutputPath $script:ReportPath
            $content = Get-Content $script:ReportPath -Raw
            $content | Should -Match "System.*Event|Event.*Log|Recent.*System|System.*Error"
        }

        It "Should include USB status section" {
            New-DiagnosticReport -OutputPath $script:ReportPath
            $content = Get-Content $script:ReportPath -Raw
            $content | Should -Match "USB"
        }

        It "Should include network adapters section" {
            New-DiagnosticReport -OutputPath $script:ReportPath
            $content = Get-Content $script:ReportPath -Raw
            $content | Should -Match "Network.*Adapter|Adapter.*Status"
        }

        It "Should format report sections with headers" {
            New-DiagnosticReport -OutputPath $script:ReportPath
            $content = Get-Content $script:ReportPath -Raw
            $content | Should -Match "={3,}|#{2,}"  # Section headers
        }

        It "Should include timestamp" {
            New-DiagnosticReport -OutputPath $script:ReportPath
            $content = Get-Content $script:ReportPath -Raw
            $content | Should -Match "\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}"
        }
    }

    Context "When report generation fails partially" {
        BeforeAll {
            # Get-DeviceErrors, Get-UsbStatus and Get-SystemEvents each try a NATIVE
            # probe first and only fall back to CIM/Get-WinEvent. Mocking just the
            # fallback leaves the result dependent on whether some other suite loaded
            # the acceleration modules, which is why this file passes alone and fails
            # in a full run. Force the fallback path deterministically.
            Mock Get-HardwarePnpDevicesNative { $null } -ModuleName PC-AI.Hardware
            Mock Get-HardwareSystemEventsNative { $null } -ModuleName PC-AI.Hardware
            Mock Get-HardwareDiskHealthNative { $null } -ModuleName PC-AI.Hardware

            Mock Get-CimInstance { Get-MockDevicesHealthy } -ModuleName PC-AI.Hardware
            Mock Invoke-Expression { throw "Command failed" } -ModuleName PC-AI.Hardware
            Mock Get-WinEvent { Get-MockDiskUsbEvents -ErrorType None } -ModuleName PC-AI.Hardware

            $script:PartialReportPath = Join-Path $script:TestOutputPath "PartialReport.txt"
        }

        It "Should generate partial report on non-critical failures" {
            Remove-Item -LiteralPath $script:PartialReportPath -Force -ErrorAction SilentlyContinue
            { New-DiagnosticReport -OutputPath $script:PartialReportPath -ErrorAction SilentlyContinue } | Should -Not -Throw
            Test-Path -LiteralPath $script:PartialReportPath | Should -Be $true
            (Get-Item -LiteralPath $script:PartialReportPath).Length | Should -BeGreaterThan 0
        }

        It "Should include successful sections" {
            New-DiagnosticReport -OutputPath $script:PartialReportPath -ErrorAction SilentlyContinue
            Test-Path $script:PartialReportPath | Should -Be $true
        }

        It "Should note failed sections" {
            New-DiagnosticReport -OutputPath $script:PartialReportPath -ErrorAction SilentlyContinue
            $content = Get-Content $script:PartialReportPath -Raw
            $content | Should -Match "Error|Failed|Unavailable"
        }
    }
}

Describe "Report Analysis with LLM" -Tag 'Integration', 'E2E', 'Slow' {
    Context "When analyzing generated report with LLM" {
        BeforeAll {
            $script:MockDiagnosisJson = ([ordered]@{
                diagnosis_version = '2.0.0'
                timestamp         = (Get-Date).ToUniversalTime().ToString('o')
                model_id          = 'qwen2.5-coder:3b'
                environment       = [ordered]@{
                    os_version   = 'Windows 11'
                    pcai_tooling = 'PC-AI test fixture'
                }
                summary           = @(
                    'USB Mass Storage Device reported Error Code 43'
                    'WDC HDD reported Pred Fail status'
                )
                findings          = @(
                    [ordered]@{
                        category    = 'USB'
                        issue       = 'USB Mass Storage Device failed with Error Code 43'
                        criticality = 'High'
                        evidence    = 'USB Mass Storage Device - Error Code: 43'
                    }
                    [ordered]@{
                        category    = 'Storage'
                        issue       = 'Disk reported bad blocks and Pred Fail'
                        criticality = 'Critical'
                        evidence    = 'WDC HDD: Pred Fail'
                    }
                )
                recommendations   = @(
                    [ordered]@{
                        step    = 1
                        action  = 'Back up data from the failing disk immediately'
                        risk    = 'None'
                        warning = 'Avoid heavy disk writes before backup completes'
                    }
                )
                what_is_missing   = @()
            } | ConvertTo-Json -Depth 6)

            # Invoke-PCDiagnosis walks the configured provider fallback order,
            # gating each provider on Get-CachedProviderHealth and then calling
            # Invoke-OllamaChat / Invoke-OpenAIChat via Invoke-LLMChatWithFallback.
            Mock Get-CachedProviderHealth { $true } -ModuleName PC-AI.LLM
            Mock Invoke-OllamaChat {
                [PSCustomObject]@{
                    message = [PSCustomObject]@{
                        content = $script:MockDiagnosisJson
                    }
                }
            } -ModuleName PC-AI.LLM
            Mock Invoke-OpenAIChat {
                [PSCustomObject]@{
                    message = [PSCustomObject]@{
                        content = $script:MockDiagnosisJson
                    }
                }
            } -ModuleName PC-AI.LLM

            $script:StubReportPath = Join-Path $script:TestOutputPath 'StubReport.txt'
            # Write the real diagnostic fixture file to disk (no Get-Content mock)
            # so ValidateScript passes, Invoke-PCDiagnosis reads real report data,
            # and Get-PCDiagnosisPrompt reads the real DIAGNOSE.md / DIAGNOSE_LOGIC.md.
            $stubReport = @"
PC Diagnostic Report - $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')

=== Device Errors ===
USB Mass Storage Device - Error Code: 43
Intel USB 3.0 Controller - Error Code: 10

=== Disk Health ===
Samsung SSD 980 PRO: OK
WDC HDD: Pred Fail

=== System Events (Last 3 Days) ===
- Disk error: Bad block detected
- USB error: Device descriptor validation failed
"@
            [System.IO.File]::WriteAllText($script:StubReportPath, $stubReport, [System.Text.UTF8Encoding]::new($false))

            $script:AnalysisPath = Join-Path $script:TestOutputPath "Analysis.txt"
        }

        It "Should analyze report without errors" {
            Remove-Item -LiteralPath $script:AnalysisPath -Force -ErrorAction SilentlyContinue
            $script:AnalysisResult = $null
            { $script:AnalysisResult = Invoke-PCDiagnosis -DiagnosticReportPath $script:StubReportPath -SaveReport -OutputPath $script:AnalysisPath } | Should -Not -Throw
            $script:AnalysisResult.JsonValid | Should -Be $true
            $script:AnalysisResult.AnalysisJson | Should -Not -BeNullOrEmpty
        }

        It "Should create analysis output file" {
            Remove-Item -LiteralPath $script:AnalysisPath -Force -ErrorAction SilentlyContinue
            $result = Invoke-PCDiagnosis -DiagnosticReportPath $script:StubReportPath -SaveReport -OutputPath $script:AnalysisPath
            $result.JsonValid | Should -Be $true
            $result.ReportSavedTo | Should -Be $script:AnalysisPath
            Test-Path -LiteralPath $script:AnalysisPath | Should -Be $true
            (Get-Item -LiteralPath $script:AnalysisPath).Length | Should -BeGreaterThan 0
            Get-Content -LiteralPath $script:AnalysisPath -Raw | Should -Match '"diagnosis_version"\s*:\s*"2\.0\.0"'
            Should -Invoke Invoke-OllamaChat -ModuleName PC-AI.LLM -Times 1
        }

        It "Should include diagnostic data in prompt" {
            $result = Invoke-PCDiagnosis -DiagnosticReportPath $script:StubReportPath
            $result.JsonValid | Should -Be $true

            Should -Invoke Invoke-OllamaChat -ModuleName PC-AI.LLM -ParameterFilter {
                $null -ne $Messages -and ($Messages | Where-Object { $_.role -eq 'user' -and $_.content -match 'USB.*43|Error Code: 43' })
            }
        }

        It "Should use appropriate system prompt" {
            $result = Invoke-PCDiagnosis -DiagnosticReportPath $script:StubReportPath
            $result.JsonValid | Should -Be $true

            Should -Invoke Invoke-OllamaChat -ModuleName PC-AI.LLM -ParameterFilter {
                $null -ne $Messages -and ($Messages | Where-Object { $_.role -eq 'system' -and $_.content -match 'diagnostic|hardware|analyze' })
            }
        }
    }
}

Describe "Multi-Module Workflow" -Tag 'Integration', 'E2E', 'Slow' {
    Context "When executing complete diagnostics-to-analysis workflow" {
        BeforeAll {
            # Get-DeviceErrors, Get-UsbStatus and Get-SystemEvents each try a NATIVE
            # probe first and only fall back to CIM/Get-WinEvent. Mocking just the
            # fallback leaves the result dependent on whether some other suite loaded
            # the acceleration modules, which is why this file passes alone and fails
            # in a full run. Force the fallback path deterministically.
            Mock Get-HardwarePnpDevicesNative { $null } -ModuleName PC-AI.Hardware
            Mock Get-HardwareSystemEventsNative { $null } -ModuleName PC-AI.Hardware
            Mock Get-HardwareDiskHealthNative { $null } -ModuleName PC-AI.Hardware

            # Mock all dependent functions
            Mock Get-CimInstance { Get-MockDevicesWithErrors } -ModuleName PC-AI.Hardware
            Mock Invoke-Expression { Get-MockDiskSmartOutput -Health Warning } -ModuleName PC-AI.Hardware
            Mock Get-WinEvent { Get-MockDiskUsbEvents -ErrorType Mixed } -ModuleName PC-AI.Hardware
            Mock Get-PSDrive { Get-MockDiskSpace -Status LowSpace } -ModuleName PC-AI.Performance

            $script:WorkflowDiagnosisJson = ([ordered]@{
                diagnosis_version = '2.0.0'
                timestamp         = (Get-Date).ToUniversalTime().ToString('o')
                model_id          = 'qwen2.5-coder:3b'
                environment       = [ordered]@{
                    os_version   = 'Windows 11'
                    pcai_tooling = 'PC-AI workflow fixture'
                }
                summary           = @('Workflow diagnostic report analyzed')
                findings          = @(
                    [ordered]@{
                        category    = 'USB'
                        issue       = 'USB Mass Storage Device reported Error Code 43'
                        criticality = 'High'
                        evidence    = 'USB Mass Storage Device - Error Code: 43'
                    }
                )
                recommendations   = @(
                    [ordered]@{
                        step    = 1
                        action  = 'Inspect USB device and drivers'
                        risk    = 'Low'
                        warning = ''
                    }
                )
                what_is_missing   = @()
            } | ConvertTo-Json -Depth 6)

            # Invoke-PCDiagnosis walks the configured provider fallback order,
            # gating each provider on Get-CachedProviderHealth and then calling
            # Invoke-OllamaChat / Invoke-OpenAIChat via Invoke-LLMChatWithFallback.
            Mock Get-CachedProviderHealth { $true } -ModuleName PC-AI.LLM
            Mock Invoke-OllamaChat {
                [PSCustomObject]@{
                    message = [PSCustomObject]@{
                        content = $script:WorkflowDiagnosisJson
                    }
                }
            } -ModuleName PC-AI.LLM
            Mock Invoke-OpenAIChat {
                [PSCustomObject]@{
                    message = [PSCustomObject]@{
                        content = $script:WorkflowDiagnosisJson
                    }
                }
            } -ModuleName PC-AI.LLM

            $script:WorkflowReportPath = Join-Path $script:TestOutputPath "WorkflowReport.txt"
            $script:WorkflowAnalysisPath = Join-Path $script:TestOutputPath "WorkflowAnalysis.txt"
        }

        It "Step 1: Should generate diagnostic report" {
            Remove-Item -LiteralPath $script:WorkflowReportPath -Force -ErrorAction SilentlyContinue
            { New-DiagnosticReport -OutputPath $script:WorkflowReportPath } | Should -Not -Throw
            Test-Path -LiteralPath $script:WorkflowReportPath | Should -Be $true
            (Get-Item -LiteralPath $script:WorkflowReportPath).Length | Should -BeGreaterThan 0
        }

        It "Step 2: Should check disk space" {
            $diskSpace = Get-DiskSpace
            $diskSpace | Should -Not -BeNullOrEmpty
            $diskSpace[0].PercentFree | Should -BeLessThan 15  # Low space
        }

        # Protects report generation when an earlier FFI suite loaded PcaiCore.
        # Detects missing process duplicates. Needs the PowerShell 7 report modules.
        # Exercises Modules/PC-AI.Cleanup/Public/Get-PathDuplicates.ps1.
        It "Step 3: Should analyze PATH for duplicates" {
            $originalPath = $env:PATH
            try {
                $env:PATH = "C:\Windows\System32;C:\Program Files\Git\cmd;C:\Windows\System32"
                $pathDupes = Get-PathDuplicates -Target Both -IncludeProcess
            }
            finally {
                $env:PATH = $originalPath
            }

            $pathDupes | Should -BeOfType [PSCustomObject]
            $pathDupes.Summary | Should -Not -BeNullOrEmpty
            $pathDupes.Summary.HealthStatus | Should -BeIn @('Healthy', 'Needs Attention', 'Needs Cleanup')
            $pathDupes.UserPath | Should -Not -BeNullOrEmpty
            $pathDupes.MachinePath | Should -Not -BeNullOrEmpty
            $pathDupes.ProcessPath.Source | Should -Be 'Process'
            $pathDupes.ProcessPath.TotalEntries | Should -Be 3
            $pathDupes.ProcessPath.Duplicates.Count | Should -BeGreaterOrEqual 1
            @($pathDupes.ProcessPath.Duplicates.OriginalValue) | Should -Contain 'C:\Windows\System32'
        }

        It "Step 4: Should send report to LLM for analysis" {
            Remove-Item -LiteralPath $script:WorkflowAnalysisPath -Force -ErrorAction SilentlyContinue
            $script:WorkflowDiagnosisResult = $null
            { $script:WorkflowDiagnosisResult = Invoke-PCDiagnosis -DiagnosticReportPath $script:WorkflowReportPath -SaveReport -OutputPath $script:WorkflowAnalysisPath } | Should -Not -Throw
            $script:WorkflowDiagnosisResult.JsonValid | Should -Be $true
        }

        It "Step 5: Should have complete workflow outputs" {
            Test-Path -LiteralPath $script:WorkflowReportPath | Should -Be $true
            (Get-Item -LiteralPath $script:WorkflowReportPath).Length | Should -BeGreaterThan 0
            Test-Path -LiteralPath $script:WorkflowAnalysisPath | Should -Be $true
            (Get-Item -LiteralPath $script:WorkflowAnalysisPath).Length | Should -BeGreaterThan 0
            $script:WorkflowDiagnosisResult.JsonValid | Should -Be $true
            Should -Invoke Invoke-OllamaChat -ModuleName PC-AI.LLM -Scope Context -ParameterFilter {
                $null -ne $Messages -and ($Messages | Where-Object { $_.role -eq 'user' -and $_.content -match 'Hardware & Device Diagnostics Report' })
            }
        }
    }
}

Describe "Cross-Module Data Flow" -Tag 'Integration', 'DataFlow' {
    Context "When modules exchange data" {
        BeforeAll {
            # Get-DeviceErrors, Get-UsbStatus and Get-SystemEvents each try a NATIVE
            # probe first and only fall back to CIM/Get-WinEvent. Mocking just the
            # fallback leaves the result dependent on whether some other suite loaded
            # the acceleration modules, which is why this file passes alone and fails
            # in a full run. Force the fallback path deterministically.
            Mock Get-HardwarePnpDevicesNative { $null } -ModuleName PC-AI.Hardware
            Mock Get-HardwareSystemEventsNative { $null } -ModuleName PC-AI.Hardware
            Mock Get-HardwareDiskHealthNative { $null } -ModuleName PC-AI.Hardware

            Mock Get-CimInstance { Get-MockDevicesWithErrors } -ModuleName PC-AI.Hardware
            Mock Invoke-Expression { Get-MockWSLOutput -Command Status } -ModuleName PC-AI.Virtualization
        }

        It "Should pass device data between Hardware and USB modules" {
            $hwDevices = Get-DeviceErrors
            $hwDevices | Should -Not -BeNullOrEmpty

            # USB module should be able to filter this data
            $usbDevices = $hwDevices | Where-Object { $_.DeviceID -match '^USB\\' }
            $usbDevices | Should -Not -BeNullOrEmpty
        }

        It "Should correlate WSL status with network diagnostics" {
            Mock Invoke-Expression {
                param($Command)
                if ($Command -match "wsl") {
                    Get-MockWSLOutput -Command Status
                }
                else {
                    ""
                }
            } -ModuleName PC-AI.Virtualization

            $wslStatus = Get-WSLStatus
            $wslStatus | Should -Not -BeNullOrEmpty
            $wslStatus | Should -Match "WSL|Version"
        }
    }
}

AfterAll {
    # Pester owns the test output directory under TestDrive.
    # Remove modules
    @(
        'PC-AI.Hardware'
        'PC-AI.Virtualization'
        'PC-AI.USB'
        'PC-AI.Network'
        'PC-AI.Performance'
        'PC-AI.Cleanup'
        'PC-AI.LLM'
        'MockData'
    ) | ForEach-Object {
        Remove-Module $_ -Force -ErrorAction SilentlyContinue
    }
}
