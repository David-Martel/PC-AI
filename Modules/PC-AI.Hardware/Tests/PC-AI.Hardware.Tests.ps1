# PC-AI.Hardware Pester Tests

BeforeAll {
	$PC_AIRoot = Resolve-Path (Join-Path $PSScriptRoot '..\..\..')
	# Ensure PC-AI.Common and Acceleration are available
	Import-Module (Join-Path $PC_AIRoot 'Modules\PC-AI.Common') -Force
	Import-Module (Join-Path $PC_AIRoot 'Modules\PC-AI.Acceleration') -Force

	# Initialize native tools
	Initialize-PcaiNative -Force

	$ModulePath = Join-Path $PSScriptRoot '..'
	Import-Module (Join-Path $ModulePath 'PC-AI.Hardware.psd1') -Force
}

Describe 'PC-AI.Hardware Native Integration' {

	Context 'Get-DiskHealth' {
		It 'Should return disk health details from native module when available' {
			# Mock the native internal helper
			Mock Get-HardwareDiskHealthNative -MockWith { return '[{"device_id":"\\\\\\\\.\\\\\\\\PhysicalDrive0","model":"Mock SSD","serial_number":"MOCK123","status":"OK","smart_capable":true,"smart_status_ok":true,"health_data_available":true,"health_source":"Measured SMART test fixture","severity":"OK"}]' } -ModuleName 'PC-AI.Hardware'

			$result = Get-DiskHealth
			$result | Should -Not -BeNullOrEmpty
			$result[0].Model | Should -Be 'Mock SSD'
			$result[0].Status | Should -Be 'OK'
		}

		It 'Should fallback to CIM when native module is unavailable' {
			# Mock native call to fail or be absent
			Mock Get-HardwareDiskHealthNative -MockWith { return $null } -ModuleName 'PC-AI.Hardware'

			$result = Get-DiskHealth
			$result | Should -Not -BeNullOrEmpty
			# Check for standard disk property
			$result[0].Model | Should -Not -BeNullOrEmpty
			$result[0].HealthDataAvailable | Should -BeFalse
			$result[0].IsSmartOK | Should -BeNullOrEmpty
		}
	}

	Context 'Get-SystemEvents' {
		It 'Should return sampled hardware events matching native Rust event_log schema' {
			# Mock using canonical Rust EventLogEntry JSON keys
			Mock Get-HardwareSystemEventsNative -MockWith { return '[{"time_created":"2026-12-19T08:00:00Z","provider_name":"disk","event_id":11,"level":2,"level_display":"Error","severity":"Error","message":"Controller error","full_message":"Controller error on Harddisk1"}]' } -ModuleName 'PC-AI.Hardware'

			$result = Get-SystemEvents -Days 1
			$result | Should -Not -BeNullOrEmpty
			$result[0].ProviderName | Should -Be 'disk'
			$result[0].Id | Should -Be 11
			$result[0].Level | Should -Be 'Error'
			$result[0].FullMessage | Should -Be 'Controller error on Harddisk1'
		}

		It 'Should map legacy event_id-only payloads without dropping fields' {
			Mock Get-HardwareSystemEventsNative -MockWith { return '[{"time_created":"2026-12-19T09:00:00Z","provider_name":"nvme","event_id":51,"level":3,"severity":"Warning","message":"Paging error"}]' } -ModuleName 'PC-AI.Hardware'

			$result = Get-SystemEvents -Days 1
			$result | Should -Not -BeNullOrEmpty
			$result[0].Id | Should -Be 51
			$result[0].Level | Should -Be 'Warning'
			$result[0].FullMessage | Should -Be 'Paging error'
		}

		It 'Should bypass native Levels 1-3 sampler when -IncludeInfo is requested' {
			Mock Get-HardwareSystemEventsNative -MockWith { return '[{"time_created":"2026-12-19T09:00:00Z","provider_name":"disk","event_id":11,"level":2,"severity":"Error","message":"Should not be called"}]' } -ModuleName 'PC-AI.Hardware'
			Mock Get-WinEvent -MockWith {
				return @([PSCustomObject]@{
						TimeCreated      = [datetime]'2026-12-19T10:00:00Z'
						ProviderName     = 'disk'
						Id               = 153
						Level            = 4
						LevelDisplayName = 'Information'
						Message          = 'Info event'
					})
			} -ModuleName 'PC-AI.Hardware'

			$result = Get-SystemEvents -Days 1 -IncludeInfo
			Should -Invoke Get-HardwareSystemEventsNative -Times 0 -ModuleName 'PC-AI.Hardware'
			$result | Should -Not -BeNullOrEmpty
			$result[0].Id | Should -Be 153
			$result[0].Severity | Should -Be 'Info'
		}
	}

	Context 'Get-DeviceErrors' {
		It 'Should exclude healthy devices and map failing devices from canonical Rust PnpDeviceDetail schema' {
			# Canonical Rust schema has config_error_code/pnp_class/error_summary (no problem_code/class_name/severity).
			Mock Get-HardwarePnpDevicesNative -MockWith {
				return '[
					{"name":"Healthy Device","pnp_class":"USB","manufacturer":"GoodVendor","config_error_code":0,"error_summary":"","status":"OK","device_id":"USB\\OK"},
					{"name":"Broken Device","pnp_class":"DiskDrive","manufacturer":"BadVendor","config_error_code":43,"error_summary":"Windows has stopped this device because it has reported problems.","status":"Error: CM_PROB_FAILED_POST_START","device_id":"PCI\\123"}
				]'
			} -ModuleName 'PC-AI.Hardware'

			$result = @(Get-DeviceErrors)
			$result.Count | Should -Be 1
			$result[0].Name | Should -Be 'Broken Device'
			$result[0].PNPClass | Should -Be 'DiskDrive'
			$result[0].ErrorCode | Should -Be 43
			$result[0].ErrorDescription | Should -Be 'Windows has stopped this device because it has reported problems.'
			$result[0].Severity | Should -Not -BeNullOrEmpty
		}
	}

	Context 'Get-UsbStatus' {
		It 'Should map native USB PnP devices and apply -Filter and -OnlyErrors' {
			Mock Get-HardwarePnpDevicesNative -MockWith {
				return '[
					{"name":"USB4 Root Router","pnp_class":"USB","manufacturer":"Intel","config_error_code":0,"error_summary":"","status":"OK","device_id":"USB4\\ROOT"},
					{"name":"USB Composite Error Device","pnp_class":"USB","manufacturer":"Acme","config_error_code":43,"error_summary":"Reported problems","status":"Error","device_id":"USB\\ERR"}
				]'
			} -ModuleName 'PC-AI.Hardware'

			$all = @(Get-UsbStatus)
			$all.Count | Should -Be 2
			$all[0].ErrorCode | Should -Be 43

			$filtered = @(Get-UsbStatus -Filter 'Root Router')
			$filtered.Count | Should -Be 1
			$filtered[0].Name | Should -Be 'USB4 Root Router'

			$errorsOnly = @(Get-UsbStatus -OnlyErrors)
			$errorsOnly.Count | Should -Be 1
			$errorsOnly[0].Name | Should -Be 'USB Composite Error Device'
			$errorsOnly[0].ErrorDescription | Should -Be 'Reported problems'
		}

		It 'Should fallback to CIM when native USB query returns null' {
			Mock Get-HardwarePnpDevicesNative -MockWith { return $null } -ModuleName 'PC-AI.Hardware'
			Mock Get-CimInstance -MockWith {
				return @([PSCustomObject]@{
						Name                   = 'Simulated USB Hub'
						PNPClass               = 'USB'
						Status                 = 'OK'
						ConfigManagerErrorCode = 0
						DeviceID               = 'USB\\SIM'
						Manufacturer           = 'SimVendor'
					})
			} -ModuleName 'PC-AI.Hardware'

			$result = @(Get-UsbStatus)
			$result.Count | Should -Be 1
			$result[0].Name | Should -Be 'Simulated USB Hub'
		}
	}
}
