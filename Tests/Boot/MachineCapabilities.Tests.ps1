#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $script:Tool = Join-Path $script:RepoRoot 'Tools\Get-PcaiMachineCapabilities.ps1'
    $script:ReportSchema = Join-Path $script:RepoRoot 'Config\machine-profiles\machine-capabilities.schema.json'
    $script:ProfileSchema = Join-Path $script:RepoRoot 'Config\machine-profiles\machine-profile.schema.json'
    if ($IsWindows) {
        # A real missing-class metadata query supplies the native MI error enum;
        # constructing CimException from CIM_Error does not reproduce that field.
        try {
            CimCmdlets\Get-CimInstance -Namespace root/cimv2 -ClassName PcaiAuditNonexistentClass -OperationTimeoutSec 1 -ErrorAction Stop | Out-Null
            throw 'The missing-class control unexpectedly succeeded.'
        }
        catch [Microsoft.Management.Infrastructure.CimException] {
            $script:MissingClassException = $_.Exception
        }
    }
    function New-CapabilityFixtureProfile {
        param([string]$Path, [int]$Jobs = 4)
        [ordered]@{
            schemaVersion = 1; hostName = [environment]::MachineName.ToLowerInvariant()
            baseline = @{ manufacturer = $null; model = $null; processor = $null; source = 'Fixture' }
            expectedHardware = @(@{ name = 'NVIDIA A2000'; source = 'Fixture expectation'; lastReportedPresence = 'Unknown'; connection = 'Unknown' })
            statedPowerPath = @{ source = 'Fixture user statement'; maximumWatts = 100 }
            buildPolicy = @{ maxNativeBuildJobs = $Jobs; source = 'Fixture policy' }
        } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $Path
    }
}

Describe 'Machine capability script safety' -Tag 'Boot', 'Unit' {
    It 'parses and contains no native imports, vendor process launches or mutations of Windows configuration' {
        $tokens = $null
        $parseErrors = $null
        $ast = [System.Management.Automation.Language.Parser]::ParseFile($script:Tool, [ref]$tokens, [ref]$parseErrors)
        $parseErrors.Count | Should -Be 0
        $commands = @($ast.FindAll({ param($node) $node -is [System.Management.Automation.Language.CommandAst] }, $true) |
            ForEach-Object { $_.GetCommandName() })
        foreach ($name in @('Import-Module', 'Add-Type', 'Start-Process', 'Register-ScheduledTask', 'Write-EventLog', 'Set-ItemProperty', 'Invoke-Expression', 'Remove-Item')) {
            $commands | Should -Not -Contain $name
        }
    }

    It 'performs no hardware queries, profile reads or writes during DryRun' -Skip:(-not $IsWindows) {
        Mock Get-CimInstance { throw 'DryRun query prohibited' }
        $folder = Join-Path $TestDrive 'must-not-exist'
        $path = Join-Path $folder 'capabilities.json'
        $result = & $script:Tool -DryRun -OutputPath $path -ProfilePath (Join-Path $TestDrive 'nonexistent-profile.json')
        $result.status | Should -Be 'DryRun'
        $result.hardwareQueried | Should -BeFalse
        $result.writesPerformed | Should -BeFalse
        Test-Path -LiteralPath $folder | Should -BeFalse
        Should -Invoke Get-CimInstance -Exactly -Times 0
        (& $script:Tool -DryRun -AsJson | ConvertFrom-Json).status | Should -Be 'DryRun'
    }

    It 'supports both help aliases without output writes' {
        $path = Join-Path $TestDrive 'help.json'
        foreach ($alias in @('h', '-help')) {
            $parameters = @{ OutputPath = $path; $alias = $true }
            (& $script:Tool @parameters | Out-String) | Should -Match 'observed Windows hardware capabilities'
        }
        Test-Path -LiteralPath $path | Should -BeFalse
    }

    It 'rejects relative, reserved and stream output paths before querying hardware' -Skip:(-not $IsWindows) {
        Mock Get-CimInstance { throw 'Invalid paths must not query' }
        { & $script:Tool -OutputPath '.\relative.json' } | Should -Throw '*absolute*'
        foreach ($leaf in @('AUX.json', 'NUL', 'LPT1.', 'COM2.txt', '$null')) {
            $path = Join-Path $TestDrive $leaf
            { & $script:Tool -OutputPath $path } | Should -Throw '*reserved*'
        }
        { & $script:Tool -OutputPath (Join-Path $TestDrive 'safe.json:stream') } | Should -Throw '*stream*'
        { & $script:Tool -OutputPath $TestDrive } | Should -Throw '*JSON file*'
        Should -Invoke Get-CimInstance -Exactly -Times 0
    }

    It 'preserves an existing output file unless explicitly forced' -Skip:(-not $IsWindows) {
        Mock Get-CimInstance { throw 'Existing output must be preserved without queries' }
        $path = Join-Path $TestDrive 'existing.json'
        Set-Content -LiteralPath $path -Value 'preserve this evidence'
        { & $script:Tool -OutputPath $path } | Should -Throw '*already exists*'
        (Get-Content -LiteralPath $path) | Should -Be 'preserve this evidence'
        Should -Invoke Get-CimInstance -Exactly -Times 0
    }

    It 'ships valid profiles for all five fleet hosts with observed baselines separated from power policy' {
        foreach ($name in @('dtm-p1gen9', 'dtm-super-nuc', 'dtm-work', 'dtm-p1gen7', 'dtm-carbon-two')) {
            $path = Join-Path $script:RepoRoot "Config\machine-profiles\$name.json"
            Get-Content -LiteralPath $path -Raw | Test-Json -SchemaFile $script:ProfileSchema -ErrorAction Stop | Should -BeTrue
        }
        $work = Get-Content -LiteralPath (Join-Path $script:RepoRoot 'Config\machine-profiles\dtm-work.json') -Raw | ConvertFrom-Json
        $work.baseline.processor | Should -Match 'i9-9980XE'
        $work.statedPowerPath | Should -BeNullOrEmpty
        $work.expectedHardware[0].name | Should -Be 'NVIDIA Quadro RTX 4000'
        $work.expectedHardware[0].lastReportedPresence | Should -Be 'Present'
        $work.buildPolicy.maxNativeBuildJobs | Should -Be 12

        $gen7 = Get-Content -LiteralPath (Join-Path $script:RepoRoot 'Config\machine-profiles\dtm-p1gen7.json') -Raw | ConvertFrom-Json
        $gen7.baseline.model | Should -Be '21KV0014US'
        $gen7.statedPowerPath | Should -BeNullOrEmpty
        $gen7.buildPolicy.maxNativeBuildJobs | Should -Be 2

        $carbon = Get-Content -LiteralPath (Join-Path $script:RepoRoot 'Config\machine-profiles\dtm-carbon-two.json') -Raw | ConvertFrom-Json
        $carbon.baseline.model | Should -Be '21HMCTO1WW'
        $carbon.statedPowerPath | Should -BeNullOrEmpty
        $carbon.buildPolicy.maxNativeBuildJobs | Should -Be 4

        $nuc = Get-Content -LiteralPath (Join-Path $script:RepoRoot 'Config\machine-profiles\dtm-super-nuc.json') -Raw | ConvertFrom-Json
        $nuc.statedPowerPath.activeAdapter.maximumWatts | Should -Be 100
        $nuc.statedPowerPath.oemReference.maximumWatts | Should -Be 120
        $nuc.expectedHardware[1].lastReportedPresence | Should -Be 'Disconnected'
        $nuc.statedPowerPath.inputPowerMeasured | Should -BeFalse
    }
}

Describe 'Local remote-management evidence' -Tag 'Boot', 'Unit' -Skip:(-not $IsWindows) {
    BeforeEach {
        Mock Get-ItemProperty {
            if ($LiteralPath -like '*\Policies\*') { return [pscustomobject]@{ fDenyTSConnections = 1; UserAuthentication = 1 } }
            if ($LiteralPath -like '*\RDP-Tcp') { return [pscustomobject]@{ PortNumber = 34567; UserAuthentication = 0; SecurityLayer = 2 } }
            return [pscustomobject]@{ fDenyTSConnections = 0 }
        }
        Mock Get-CimInstance {
            switch ($ClassName) {
                'Win32_Service' {
                    [pscustomobject]@{ Name = 'TermService'; State = 'Running'; ProcessId = 852; StartName = 'LOCAL_ACCOUNT_MARKER' }
                    [pscustomobject]@{ Name = 'LMS'; State = 'Running'; ProcessId = 853 }
                }
                'MSFT_NetTCPConnection' {
                    [pscustomobject]@{ State = 2; LocalPort = 34567; OwningProcess = 852; LocalAddress = '192.0.2.8' }
                }
            }
        }
    }

    # Protects: local RDP and AMT hints are distinguishable from remote access.
    # Detects: ignoring policy, probing the wrong port, or including provider identity fields.
    # Needs: synthetic local registry, service and TCP provider data.
    # Breadcrumb: Tools/Get-PcaiMachineCapabilities.ps1
    It 'collects only opted-in local configuration and matching listener evidence' {
        $json = & $script:Tool -IncludeRemoteManagement -AsJson
        $json | Test-Json -SchemaFile $script:ReportSchema -ErrorAction Stop | Should -BeTrue
        $remote = ($json | ConvertFrom-Json).remoteManagement
        $remote.rdp.configuredEnabled | Should -BeFalse
        $remote.rdp.configuredNlaRequired | Should -BeTrue
        $remote.rdp.configuredSecurityLayer | Should -Be 2
        $remote.rdp.configuredPort | Should -Be 34567
        $remote.rdp.listener | Should -Be 'ServiceProcessListening'
        $remote.rdp.remoteAuthentication | Should -Be 'NotTested'
        $remote.intelAmt.localManagementService | Should -Be 'Running'
        $remote.intelAmt.provisioning | Should -Be 'Unknown'
        $remote.intelAmt.remoteReachability | Should -Be 'NotTested'
        $json | Should -Not -Match 'LOCAL_ACCOUNT_MARKER|192\.0\.2\.8'
        Should -Invoke Get-CimInstance -Times 1 -Exactly -ParameterFilter {
            $ClassName -eq 'MSFT_NetTCPConnection' -and $Filter -eq 'LocalPort = 34567 AND State = 2'
        }
    }

    # Protects: denied policy and foreign port ownership remain observable uncertainties.
    # Detects: treating denied policy as absent or a foreign process as the RDP listener.
    # Needs: synthetic access denial and a foreign process at the configured port.
    # Breadcrumb: Tools/Get-PcaiMachineCapabilities.ps1
    It 'keeps denied policy unknown and attributes a foreign listener separately' {
        Mock Get-ItemProperty { throw [System.UnauthorizedAccessException]::new('Fixture access denied') } -ParameterFilter { $LiteralPath -like '*\Policies\*' }
        Mock Get-CimInstance {
            [pscustomobject]@{ State = 2; LocalPort = 34567; OwningProcess = 991 }
        } -ParameterFilter { $ClassName -eq 'MSFT_NetTCPConnection' }
        $remote = (& $script:Tool -IncludeRemoteManagement).remoteManagement
        $remote.rdp.configuredEnabled | Should -BeNullOrEmpty
        $remote.rdp.configuredNlaRequired | Should -BeNullOrEmpty
        $remote.rdp.configuredSecurityLayer | Should -BeNullOrEmpty
        $remote.rdp.listener | Should -Be 'DifferentProcessListening'
    }

    # Protects: inventory and dry run stay profile-free and preserve the existing default scope.
    # Detects: remote-management provider calls during default use or dry run.
    # Needs: instrumented CIM and registry commands.
    # Breadcrumb: Tools/Get-PcaiMachineCapabilities.ps1
    It 'avoids remote-management provider reads by default and during dry run' {
        (& $script:Tool).PSObject.Properties.Name | Should -Not -Contain 'remoteManagement'
        (& $script:Tool -IncludeRemoteManagement -DryRun).hardwareQueried | Should -BeFalse
        Should -Invoke Get-ItemProperty -Times 0 -Exactly
        Should -Invoke Get-CimInstance -Times 0 -Exactly -ParameterFilter { $ClassName -in @('Win32_Service', 'MSFT_NetTCPConnection') }
    }
}

Describe 'Machine capability fixture behavior' -Tag 'Boot', 'Unit' -Skip:(-not $IsWindows) {
    BeforeEach {
        $script:FixtureProfile = Join-Path $TestDrive 'fixture-profile.json'
        New-CapabilityFixtureProfile $script:FixtureProfile
        Mock Get-CimInstance {
            param($ClassName)
            switch ($ClassName) {
                'Win32_ComputerSystem' { [pscustomobject]@{ Manufacturer = 'Fixture vendor'; Model = 'Fixture model'; TotalPhysicalMemory = 64GB; NumberOfLogicalProcessors = 20 }; break }
                'Win32_Processor' { [pscustomobject]@{ Name = 'Fixture CPU'; Manufacturer = 'Fixture vendor'; NumberOfCores = 14; NumberOfLogicalProcessors = 20 }; break }
                'Win32_OperatingSystem' { [pscustomobject]@{ Caption = 'Windows fixture'; Version = '10.0'; BuildNumber = 'fixture'; FreePhysicalMemory = 16GB / 1KB }; break }
                'Win32_PnPEntity' {
                    @(
                        [pscustomobject]@{ Name = 'Intel Iris Xe'; PNPClass = 'Display'; PNPDeviceID = 'PCI\VEN_8086&DEV_A7A0\PRIVATE_INSTANCE'; Present = $true; Status = 'OK'; ConfigManagerErrorCode = 0 }
                        [pscustomobject]@{ Name = 'NVIDIA A2000'; PNPClass = 'Display'; PNPDeviceID = 'PCI\VEN_10DE&DEV_25B6\PRIVATE_GPU_SERIAL'; Present = $true; Status = 'OK'; ConfigManagerErrorCode = 0 }
                        [pscustomobject]@{ Name = 'NVIDIA RTX 5060 Ti'; PNPClass = 'Display'; PNPDeviceID = 'PCI\VEN_10DE&DEV_2D04\DISCONNECTED_SECRET'; Present = $false; Status = 'OK'; ConfigManagerErrorCode = 45 }
                        [pscustomobject]@{ Name = 'USB camera'; PNPClass = 'Camera'; PNPDeviceID = 'USB\VID_046D&PID_0825\CAMERA_SERIAL_SECRET'; Present = $true; Status = 'OK'; ConfigManagerErrorCode = 0 }
                        [pscustomobject]@{ Name = 'Intel Thunderbolt controller'; PNPClass = 'System'; PNPDeviceID = 'PCI\VEN_8086&DEV_1137\TB_SECRET'; Present = $true; Status = 'OK'; ConfigManagerErrorCode = 0 }
                        [pscustomobject]@{ Name = 'USB NIC'; PNPClass = 'Net'; PNPDeviceID = 'USB\VID_0BDA&PID_8156\NIC_SERIAL_SECRET'; Present = $true; Status = 'OK'; ConfigManagerErrorCode = 0 }
                        [pscustomobject]@{ Name = 'USB audio'; PNPClass = 'Media'; PNPDeviceID = 'USB\VID_1234&PID_5678\AUDIO_SECRET'; Present = $null; Status = 'OK'; ConfigManagerErrorCode = $null }
                    ); break
                }
                'Win32_PnPSignedDriver' {
                    @(
                        [pscustomobject]@{ DeviceID = 'PCI\VEN_8086&DEV_A7A0\PRIVATE_INSTANCE'; DriverVersion = '32.0.fixture'; DriverProviderName = 'Intel'; IsSigned = $true }
                        [pscustomobject]@{ DeviceID = 'PCI\VEN_10DE&DEV_25B6\PRIVATE_GPU_SERIAL'; DriverVersion = 'fixture.nvidia'; DriverProviderName = 'NVIDIA'; IsSigned = $true }
                        [pscustomobject]@{ DeviceID = 'PCI\VEN_10DE&DEV_2D04\DISCONNECTED_SECRET'; DriverVersion = 'fixture.nvidia'; DriverProviderName = 'NVIDIA'; IsSigned = $true }
                    ); break
                }
                'Win32_VideoController' {
                    @(
                        [pscustomobject]@{ Name = 'Intel Iris Xe'; PNPDeviceID = 'PCI\VEN_8086&DEV_A7A0\PRIVATE_INSTANCE'; DriverVersion = '32.0.fixture' }
                        [pscustomobject]@{ Name = 'NVIDIA A2000'; PNPDeviceID = 'PCI\VEN_10DE&DEV_25B6\PRIVATE_GPU_SERIAL'; DriverVersion = 'fixture.nvidia' }
                    ); break
                }
                'Win32_NetworkAdapter' { [pscustomobject]@{ PNPDeviceID = 'USB\VID_0BDA&PID_8156\NIC_SERIAL_SECRET'; PhysicalAdapter = $true; NetConnectionStatus = 2; Speed = 2500000000 }; break }
                'Win32_PerfFormattedData_PowerMeterCounter_EnergyMeter' { [pscustomobject]@{ Name = 'RAPL_Package0_DRAM'; Energy = 0; Time = 1000; Power = 0 }; break }
                'Win32_PerfFormattedData_Counters_ProcessorInformation' { [pscustomobject]@{ Name = '_Total'; ProcessorFrequency = 1700; PerformanceLimitFlags = 2 }; break }
                'Win32_PerfFormattedData_PerfOS_Memory' { [pscustomobject]@{ AvailableBytes = 16GB; CommittedBytes = 32GB; CommitLimit = 64GB }; break }
                'Win32_PerfFormattedData_Counters_ThermalZoneInformation' { return @() }
                'MSAcpi_ThermalZoneTemperature' { throw [System.UnauthorizedAccessException]::new('Fixture provider denied') }
                default { throw "Unexpected fixture query: $ClassName" }
            }
        }
    }

    It 'classifies connected and disconnected GPUs independently of expected hardware and DLL availability' {
        $report = & $script:Tool -ProfilePath $script:FixtureProfile
        $report.gpuCapabilities.nvidiaDriverCandidateCount | Should -Be 1
        $report.gpuCapabilities.intelDriverCandidateCount | Should -Be 1
        $report.gpuCapabilities.cudaWorkloadValidation | Should -Be 'Unknown'
        $report.gpuCapabilities.gpuCoreTemperature | Should -Be 'Unknown'
        $disconnected = $report.devices | Where-Object name -eq 'NVIDIA RTX 5060 Ti'
        $disconnected.presence | Should -Be 'Disconnected'
        $disconnected.driver.state | Should -Be 'HistoricalOrDisconnected'
        $audio = $report.devices | Where-Object name -eq 'USB audio'
        $audio.presence | Should -Be 'Unknown'
        $audio.driver.state | Should -Be 'UnknownOrProblem'
        ($report.devices | Where-Object name -eq 'USB camera').categories | Should -Contain 'AudioVideo'
        ($report.devices | Where-Object name -eq 'USB NIC').network.speedBitsPerSecondRaw | Should -Be 2500000000
        ($report.devices | Where-Object name -eq 'Intel Thunderbolt controller').categories | Should -Contain 'ThunderboltUsb4'
        $report.powerObservation.wholePcInputWatts | Should -BeNullOrEmpty
        $report.powerObservation.inputVoltageVolts | Should -BeNullOrEmpty
        $report.statedPowerPath.maximumWatts | Should -Be 100
        $report.buildPolicy.recommendedNativeBuildJobs | Should -Be 4
        $report.buildPolicy.applied | Should -BeFalse
        Should -Invoke Get-CimInstance -Exactly -Times 12 -ParameterFilter { $OperationTimeoutSec -eq 3 }
    }

    # Protects unsupported-provider reporting; detects comparing numeric StatusCode
    # with enum names. Needs Windows CIM metadata plus existing inventory fixtures.
    # Breadcrumb: Tools/Get-PcaiMachineCapabilities.ps1 Invoke-MachineCimQuery catch.
    It 'classifies a native invalid-class error as unsupported while retaining its numeric code' {
        $script:MissingClassException.NativeErrorCode.ToString() | Should -Be 'InvalidClass'
        $script:MissingClassException.StatusCode | Should -Be 5
        $nativeException = $script:MissingClassException
        Mock Get-CimInstance -ParameterFilter { $ClassName -eq 'MSAcpi_ThermalZoneTemperature' } {
            throw $nativeException
        }
        $report = & $script:Tool -ProfilePath $script:FixtureProfile
        $provider = $report.providers | Where-Object source -eq 'MSAcpi_ThermalZoneTemperature'
        $provider.status | Should -Be 'Unsupported'
        $provider.error.statusCode | Should -Be '5'
        $provider.workloadValidation | Should -Be 'Unknown'
    }

    It 'exports schema-valid JSON without unique hardware identifiers' {
        $path = Join-Path $TestDrive 'fixture-report.json'
        $json = & $script:Tool -ProfilePath $script:FixtureProfile -AsJson -OutputPath $path
        $json | Test-Json -SchemaFile $script:ReportSchema -ErrorAction Stop | Should -BeTrue
        (Get-Content -LiteralPath $path -Raw).Trim() | Should -Be $json.Trim()
        $json | Should -Not -Match 'PRIVATE_|SECRET|PNPDeviceID|DeviceID|MACAddress|SerialNumber|UUID'
        $json | Should -Match '"vendorId": "10DE"'
        $report = $json | ConvertFrom-Json
        ($report.providers | Where-Object source -eq 'MSAcpi_ThermalZoneTemperature').status | Should -Be 'Unknown'
        ($report.providers | Where-Object source -eq 'MSAcpi_ThermalZoneTemperature').error.exceptionType | Should -Be 'System.UnauthorizedAccessException'
        ($report.providers | Where-Object source -eq 'Win32_PerfFormattedData_Counters_ThermalZoneInformation').status | Should -Be 'SupportedNoInstances'
        ($report.providers | Where-Object source -eq 'Win32_PerfFormattedData_PowerMeterCounter_EnergyMeter').workloadValidation | Should -Be 'Unknown'
        & $script:Tool -ProfilePath $script:FixtureProfile -OutputPath $path -Force | Out-Null
        Get-Content -LiteralPath $path -Raw | Test-Json -SchemaFile $script:ReportSchema -ErrorAction Stop | Should -BeTrue
    }

    It 'never treats a video-only or mismatched-driver GPU as available compute' {
        Mock Get-CimInstance -ParameterFilter { $ClassName -eq 'Win32_VideoController' } {
            @(
                [pscustomobject]@{ Name = 'NVIDIA A2000'; PNPDeviceID = 'PCI\VEN_10DE&DEV_25B6\PRIVATE_GPU_SERIAL'; DriverVersion = 'wrong.version' }
                [pscustomobject]@{ Name = 'Ghost NVIDIA'; PNPDeviceID = 'PCI\VEN_10DE&DEV_FFFF\GHOST_SERIAL_SECRET'; DriverVersion = 'old.version'; Status = 'OK'; ConfigManagerErrorCode = 0 }
            )
        }
        $report = & $script:Tool -ProfilePath $script:FixtureProfile
        $report.gpuCapabilities.nvidiaDriverCandidateCount | Should -Be 0
        ($report.devices | Where-Object name -eq 'NVIDIA A2000').driver.state | Should -Be 'DriverVersionMismatch'
        ($report.devices | Where-Object name -eq 'Ghost NVIDIA').presence | Should -Be 'Unknown'
    }

    It 'keeps expected NVIDIA hardware separate when no GPU is observed and sensors fail' {
        Mock Get-CimInstance -ParameterFilter { $ClassName -in @('Win32_PnPEntity', 'Win32_VideoController', 'Win32_PnPSignedDriver') } { return @() }
        Mock Get-CimInstance -ParameterFilter { $ClassName -eq 'Win32_OperatingSystem' } { throw 'Unavailable OS fixture' }
        $report = & $script:Tool -ProfilePath $script:FixtureProfile
        $report.devices.Count | Should -Be 0
        $report.gpuCapabilities.nvidiaDriverCandidateCount | Should -Be 0
        $report.expectedHardware[0].name | Should -Be 'NVIDIA A2000'
        $report.buildPolicy.availablePhysicalBytesAtCapture | Should -BeNullOrEmpty
        $report.buildPolicy.recommendedNativeBuildJobs | Should -Be 1
        $report.powerObservation.wholePcInputWatts | Should -BeNullOrEmpty
    }

    It 'caps recommendations under observed memory pressure' {
        Mock Get-CimInstance -ParameterFilter { $ClassName -eq 'Win32_OperatingSystem' } {
            [pscustomobject]@{ Caption = 'Fixture'; Version = '10'; BuildNumber = 'fixture'; FreePhysicalMemory = 6GB / 1KB }
        }
        $report = & $script:Tool -ProfilePath $script:FixtureProfile
        $report.buildPolicy.recommendedNativeBuildJobs | Should -Be 1
    }

    It 'keeps build policy unknown when automatic profile discovery finds no machine profile' {
        # Run the real tool with a separate root that has no Config/machine-profiles/<host>.json.
        $isolatedTools = Join-Path $TestDrive 'unprofiled-machine\Tools'
        New-Item -ItemType Directory -Path $isolatedTools -Force | Out-Null
        $isolatedTool = Join-Path $isolatedTools 'Get-PcaiMachineCapabilities.ps1'
        Copy-Item -LiteralPath $script:Tool -Destination $isolatedTool
        $json = & $isolatedTool -AsJson
        $json | Test-Json -SchemaFile $script:ReportSchema -ErrorAction Stop | Should -BeTrue
        $report = $json | ConvertFrom-Json
        $report.profileSource | Should -BeNullOrEmpty
        $report.identity.logicalProcessors | Should -Be 20
        $report.buildPolicy.availablePhysicalBytesAtCapture | Should -Be 16GB
        $report.buildPolicy.configuredMaxNativeBuildJobs | Should -BeNullOrEmpty
        $report.buildPolicy.recommendedNativeBuildJobs | Should -BeNullOrEmpty
        $report.buildPolicy.source | Should -Be 'No explicit build policy'
        $report.buildPolicy.applied | Should -BeFalse
    }

    It 'keeps build policy unknown when the profile has no explicit cap: <Case>' -TestCases @(
        @{ Case = 'MissingPolicy' }, @{ Case = 'MissingCap' }, @{ Case = 'NullCap' }
    ) {
        param($Case)
        $profileFixture = Get-Content -LiteralPath $script:FixtureProfile -Raw | ConvertFrom-Json -AsHashtable
        switch ($Case) {
            'MissingPolicy' { $profileFixture.Remove('buildPolicy') | Out-Null }
            'MissingCap' { $profileFixture.buildPolicy = @{ source = 'Fixture without a cap' } }
            'NullCap' { $profileFixture.buildPolicy.maxNativeBuildJobs = $null }
        }
        $profileFixture | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $script:FixtureProfile
        $json = & $script:Tool -ProfilePath $script:FixtureProfile -AsJson
        $json | Test-Json -SchemaFile $script:ReportSchema -ErrorAction Stop | Should -BeTrue
        $report = $json | ConvertFrom-Json
        $report.profileSource | Should -Be 'fixture-profile.json'
        $report.buildPolicy.configuredMaxNativeBuildJobs | Should -BeNullOrEmpty
        $report.buildPolicy.recommendedNativeBuildJobs | Should -BeNullOrEmpty
        $report.buildPolicy.rule | Should -Match 'recommendation unknown'
        $report.buildPolicy.source | Should -Be 'No explicit build policy'
        $report.buildPolicy.applied | Should -BeFalse
    }

    # Protects missing-provider semantics; detects inferring sensor health from
    # an unsupported class. Needs a typed metadata fixture, not hardware access.
    # Breadcrumb: Tools/Get-PcaiMachineCapabilities.ps1 provider query handling.
    It 'distinguishes an explicitly unsupported provider from unknown sensor health' {
        Mock Get-CimInstance -ParameterFilter { $ClassName -eq 'Win32_PerfFormattedData_PowerMeterCounter_EnergyMeter' } {
            $providerError = [Microsoft.Management.Infrastructure.CimException]::new('Fixture missing provider class')
            # Preserve the typed exception and attach the provider's status for
            # an offline fixture without deleting or disabling a real provider.
            $providerError | Add-Member -NotePropertyName NativeErrorCode -NotePropertyValue ([Microsoft.Management.Infrastructure.NativeErrorCode]::InvalidClass) -Force
            $providerError | Add-Member -NotePropertyName StatusCode -NotePropertyValue 5 -Force
            throw $providerError
        }
        $report = & $script:Tool -ProfilePath $script:FixtureProfile
        $provider = $report.providers | Where-Object source -eq 'Win32_PerfFormattedData_PowerMeterCounter_EnergyMeter'
        $provider.status | Should -Be 'Unsupported'
        $provider.instanceCount | Should -BeNullOrEmpty
        $provider.error.statusCode | Should -Be '5'
        $provider.workloadValidation | Should -Be 'Unknown'
        $report.powerObservation.wholePcInputWatts | Should -BeNullOrEmpty
    }

    It 'rejects invalid schema, cross-host and unsafe build policies' {
        $path = Join-Path $TestDrive 'bad-profile.json'
        Set-Content -LiteralPath $path -Value '{"schemaVersion":99}'
        { & $script:Tool -ProfilePath $path } | Should -Throw '*schemaVersion*'
        Set-Content -LiteralPath $path -Value '{"schemaVersion":1,"hostName":"other-unrelated-host"}'
        { & $script:Tool -ProfilePath $path } | Should -Throw '*hostName*'
        New-CapabilityFixtureProfile $path -Jobs 65
        { & $script:Tool -ProfilePath $path } | Should -Throw '*maxNativeBuildJobs*'
    }
}

Describe 'Machine capability Windows smoke' -Tag 'Boot', 'Integration' -Skip:(-not $IsWindows) {
    It 'returns bounded live inventory matching the report schema without loading native modules' {
        $json = & $script:Tool -AsJson
        $json | Test-Json -SchemaFile $script:ReportSchema -ErrorAction Stop | Should -BeTrue
        $report = $json | ConvertFrom-Json
        $report.hostName | Should -Be ([environment]::MachineName.ToLowerInvariant())
        $report.queryProvenance.Count | Should -Be 12
        $report.identity.logicalProcessors | Should -BeGreaterThan 0
        if ($null -ne $report.buildPolicy.configuredMaxNativeBuildJobs) {
            $report.buildPolicy.recommendedNativeBuildJobs | Should -BeGreaterOrEqual 1
        }
        else { $report.buildPolicy.recommendedNativeBuildJobs | Should -BeNullOrEmpty }
        $report.powerObservation.inputVoltageVolts | Should -BeNullOrEmpty
        $report.gpuCapabilities.cudaWorkloadValidation | Should -Be 'Unknown'
    }
}
