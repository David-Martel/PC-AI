<#
.SYNOPSIS
    Unit tests for PC-AI.Drivers module

.DESCRIPTION
    Tests driver registry loading, version comparison, PnP inventory,
    driver report orchestration, install action routing, and
    Thunderbolt/USB4 networking functions.
#>

BeforeAll {
    $ModulePath = Join-Path $PSScriptRoot '..\..\Modules\PC-AI.Drivers\PC-AI.Drivers.psd1'
    # Evict any copy already loaded by an earlier suite before importing.
    # `Import-Module -Force` re-imports, but it does NOT remove a copy that
    # was loaded from a different path, so two modules of the same name can
    # coexist. Pester then refuses to mock into either -- "Multiple script or
    # manifest modules named 'X' are currently loaded" -- and every mocked
    # call falls through to the real cmdlet. That is why these files pass in
    # isolation and fail in a full run.
    Get-Module 'PC-AI.Drivers' -All | Remove-Module -Force -ErrorAction SilentlyContinue
    Import-Module $ModulePath -Force -ErrorAction Stop

    # The real peer registry is not in the repository. Tests that resolve known fleet peers read the shipped
    # example (documentation values) through PCAI_TB_REGISTRY, so they behave the same on a machine that has a
    # real registry in ~/.machine and on CI, which has none. Restored in AfterAll.
    $script:SavedRegistryEnv = $env:PCAI_TB_REGISTRY
    $env:PCAI_TB_REGISTRY = (Resolve-Path (Join-Path $PSScriptRoot '..\..\Config\thunderbolt-peers.example.json')).Path

    # Build a minimal registry fixture from the real schema
    $script:MockRegistryJson = @'
{
  "version": "1.0.0-test",
  "lastUpdated": "2026-03-14T00:00:00Z",
  "trustedSources": [
    { "id": "realtek", "name": "Realtek", "baseUrl": "https://www.realtek.com", "type": "vendor" },
    { "id": "windows-update", "name": "Windows Update", "baseUrl": "https://catalog.update.microsoft.com", "type": "os" }
  ],
  "categories": {
    "network": { "displayName": "Network Adapters", "icon": "network" },
    "thunderbolt": { "displayName": "Thunderbolt / USB4", "icon": "thunderbolt" }
  },
  "devices": [
    {
      "id": "realtek-rtl8156",
      "name": "Realtek RTL8156 USB 2.5GbE",
      "category": "network",
      "matchRules": [
        { "type": "vid_pid", "vid": "0BDA", "pid": "8156" }
      ],
      "driver": {
        "sourceId": "realtek",
        "latestVersion": "1156.21.20.1110",
        "releaseDate": "2025-10-09",
        "certification": "WHQL",
        "downloadUrl": null,
        "manualDownloadUrl": "https://www.realtek.com/Download/List?cate_id=585",
        "installerType": "inf",
        "sha256": null,
        "versionComparable": true,
        "notes": "Test device"
      },
      "sharedDriverGroup": "realtek-usb-ethernet"
    },
    {
      "id": "usb4-p2p",
      "name": "USB4 P2P Network Adapter",
      "category": "thunderbolt",
      "matchRules": [
        { "type": "friendly_name", "pattern": "*USB4*P2P Network Adapter*" }
      ],
      "driver": {
        "sourceId": "windows-update",
        "latestVersion": null,
        "installerType": "windows-update",
        "notes": "Inbox driver"
      },
      "sharedDriverGroup": "windows-usb4"
    },
    {
      "id": "firmware-hub",
      "name": "Firmware Hub",
      "category": "thunderbolt",
      "matchRules": [
        { "type": "friendly_name", "pattern": "*Firmware Hub*" }
      ],
      "driver": {
        "sourceId": null,
        "latestVersion": "2.0",
        "installerType": "none",
        "versionComparable": false,
        "notes": "Version not comparable"
      },
      "sharedDriverGroup": null
    }
  ]
}
'@
}

AfterAll {
    $env:PCAI_TB_REGISTRY = $script:SavedRegistryEnv
}

# ─── Get-DriverRegistry ──────────────────────────────────────────────────────

Describe "Get-DriverRegistry" -Tag 'Unit', 'Drivers', 'Fast', 'Portable' {
    BeforeAll {
        $script:TempRegistryPath = Join-Path $TestDrive 'driver-registry.json'
        $script:MockRegistryJson | Set-Content -Path $script:TempRegistryPath -Encoding UTF8
    }

    Context "Loading from explicit path" {
        It "Should return a registry object with version and devices" {
            $reg = Get-DriverRegistry -RegistryPath $script:TempRegistryPath
            $reg | Should -Not -BeNullOrEmpty
            $reg.Version | Should -Be '1.0.0-test'
            $reg.Devices.Count | Should -Be 3
        }

        It "Should include trusted sources" {
            $reg = Get-DriverRegistry -RegistryPath $script:TempRegistryPath
            $reg.TrustedSources.Count | Should -Be 2
            $reg.TrustedSources[0].id | Should -Be 'realtek'
        }

        It "Should include categories" {
            $reg = Get-DriverRegistry -RegistryPath $script:TempRegistryPath
            $reg.Categories.network.displayName | Should -Be 'Network Adapters'
        }
    }

    Context "Filtering by DeviceId" {
        It "Should return only the matching device" {
            $reg = Get-DriverRegistry -RegistryPath $script:TempRegistryPath -DeviceId 'realtek-rtl8156'
            $reg.Devices.Count | Should -Be 1
            $reg.Devices[0].id | Should -Be 'realtek-rtl8156'
        }

        It "Should return empty devices for non-existent id" {
            $reg = Get-DriverRegistry -RegistryPath $script:TempRegistryPath -DeviceId 'does-not-exist'
            $reg.Devices.Count | Should -Be 0
        }
    }

    Context "Filtering by Category" {
        It "Should return only thunderbolt-category devices" {
            $reg = Get-DriverRegistry -RegistryPath $script:TempRegistryPath -Category 'thunderbolt'
            $reg.Devices.Count | Should -Be 2
            $reg.Devices | ForEach-Object { $_.category | Should -Be 'thunderbolt' }
        }

        It "Should return only network-category devices" {
            $reg = Get-DriverRegistry -RegistryPath $script:TempRegistryPath -Category 'network'
            $reg.Devices.Count | Should -Be 1
            $reg.Devices[0].id | Should -Be 'realtek-rtl8156'
        }
    }

    Context "Error handling" {
        It "Should return null for missing file" {
            $result = Get-DriverRegistry -RegistryPath 'C:\nonexistent\path.json' -ErrorAction SilentlyContinue
            $result | Should -BeNullOrEmpty
        }
    }
}

# ─── Compare-DriverVersion ───────────────────────────────────────────────────

Describe "Compare-DriverVersion" -Tag 'Unit', 'Drivers', 'Fast', 'Portable' {
    BeforeAll {
        $script:TempRegistryPath = Join-Path $TestDrive 'driver-registry.json'
        $script:MockRegistryJson | Set-Content -Path $script:TempRegistryPath -Encoding UTF8
        $script:Registry = Get-DriverRegistry -RegistryPath $script:TempRegistryPath
    }

    Context "Device matched by VID/PID - outdated" {
        It "Should report Outdated when installed < target" {
            $inventory = @([PSCustomObject]@{
                Name          = 'Realtek RTL8156'
                VID           = '0BDA'
                PID           = '8156'
                PnpClass      = 'Net'
                DriverVersion = '1.0.0.0'
            })
            $result = Compare-DriverVersion -Inventory $inventory -Registry $script:Registry
            $result.Count | Should -Be 1
            $result[0].Status | Should -Be 'Outdated'
            $result[0].RegistryId | Should -Be 'realtek-rtl8156'
        }
    }

    Context "Device matched by VID/PID - current" {
        # Protects: default Current filtering and exact matched-version identity under StrictMode.
        # Detects: leaked Current rows, suppressed classifier errors, or an always-empty classifier.
        # Needs: private registry and same-input positive IncludeUpToDate control; no hardware or network.
        # Breadcrumb: Modules/PC-AI.Drivers/Public/Compare-DriverVersion.ps1.
        It "Should suppress Current by default" {
            $inventory = @([PSCustomObject]@{
                Name          = 'Realtek RTL8156'
                VID           = '0BDA'
                PID           = '8156'
                PnpClass      = 'Net'
                DriverVersion = '1156.21.20.1110'
            })
            $result = @(Compare-DriverVersion -Inventory $inventory -Registry $script:Registry -ErrorAction Stop)
            $result.Count | Should -Be 0
            $included = @(Compare-DriverVersion -Inventory $inventory -Registry $script:Registry -IncludeUpToDate -ErrorAction Stop)
            $included.Count | Should -Be 1
            $included[0].Status | Should -BeExactly 'Current'
            $included[0].DeviceName | Should -BeExactly 'Realtek RTL8156'
            $included[0].RegistryId | Should -BeExactly 'realtek-rtl8156'
            $included[0].InstalledVersion | Should -BeExactly '1156.21.20.1110'
            $included[0].TargetVersion | Should -BeExactly '1156.21.20.1110'
        }

        It "Should include Current when -IncludeUpToDate" {
            $inventory = @([PSCustomObject]@{
                Name          = 'Realtek RTL8156'
                VID           = '0BDA'
                PID           = '8156'
                PnpClass      = 'Net'
                DriverVersion = '1156.21.20.1110'
            })
            $result = Compare-DriverVersion -Inventory $inventory -Registry $script:Registry -IncludeUpToDate
            $result.Count | Should -Be 1
            $result[0].Status | Should -Be 'Current'
        }

        It "Should report Current when installed > target" {
            $inventory = @([PSCustomObject]@{
                Name          = 'Realtek RTL8156'
                VID           = '0BDA'
                PID           = '8156'
                PnpClass      = 'Net'
                DriverVersion = '9999.0.0.0'
            })
            $result = Compare-DriverVersion -Inventory $inventory -Registry $script:Registry -IncludeUpToDate
            $result[0].Status | Should -Be 'Current'
        }
    }

    Context "Device matched by friendly_name - NoUpdate (null latestVersion)" {
        It "Should report NoUpdate for inbox drivers" {
            $inventory = @([PSCustomObject]@{
                Name          = 'USB4(TM) P2P Network Adapter'
                VID           = $null
                PID           = $null
                PnpClass      = 'Net'
                DriverVersion = '10.0.26100.1'
            })
            $result = Compare-DriverVersion -Inventory $inventory -Registry $script:Registry
            $result.Count | Should -Be 1
            $result[0].Status | Should -Be 'NoUpdate'
            $result[0].RegistryId | Should -Be 'usb4-p2p'
        }
    }

    Context "Device with no driver version" {
        It "Should report NoDriver" {
            $inventory = @([PSCustomObject]@{
                Name          = 'Realtek RTL8156'
                VID           = '0BDA'
                PID           = '8156'
                PnpClass      = 'Net'
                DriverVersion = $null
            })
            $result = Compare-DriverVersion -Inventory $inventory -Registry $script:Registry
            $result.Count | Should -Be 1
            $result[0].Status | Should -Be 'NoDriver'
        }
    }

    Context "Device with versionComparable = false" {
        It "Should report ManualCheck" {
            $inventory = @([PSCustomObject]@{
                Name          = 'Firmware Hub Device'
                VID           = $null
                PID           = $null
                PnpClass      = 'System'
                DriverVersion = '1.5'
            })
            $result = Compare-DriverVersion -Inventory $inventory -Registry $script:Registry
            $result.Count | Should -Be 1
            $result[0].Status | Should -Be 'ManualCheck'
        }
    }

    Context "Unmatched device" {
        # Protects: default Unknown filtering and exact unmatched-device identity under StrictMode.
        # Detects: leaked Unknown rows, suppressed classifier errors, or an always-empty classifier.
        # Needs: private registry and same-input positive IncludeUnknown control; no hardware or network.
        # Breadcrumb: Modules/PC-AI.Drivers/Public/Compare-DriverVersion.ps1.
        It "Should suppress Unknown by default" {
            $inventory = @([PSCustomObject]@{
                Name          = 'Unknown Widget'
                VID           = 'AAAA'
                PID           = 'BBBB'
                PnpClass      = 'Other'
                DriverVersion = '1.0'
            })
            $result = @(Compare-DriverVersion -Inventory $inventory -Registry $script:Registry -ErrorAction Stop)
            $result.Count | Should -Be 0
            $included = @(Compare-DriverVersion -Inventory $inventory -Registry $script:Registry -IncludeUnknown -ErrorAction Stop)
            $included.Count | Should -Be 1
            $included[0].Status | Should -BeExactly 'Unknown'
            $included[0].DeviceName | Should -BeExactly 'Unknown Widget'
            $included[0].InstalledVersion | Should -BeExactly '1.0'
            $included[0].RegistryId | Should -BeNullOrEmpty
            $included[0].TargetVersion | Should -BeNullOrEmpty
        }

        It "Should include Unknown when -IncludeUnknown" {
            $inventory = @([PSCustomObject]@{
                Name          = 'Unknown Widget'
                VID           = 'AAAA'
                PID           = 'BBBB'
                PnpClass      = 'Other'
                DriverVersion = '1.0'
            })
            $result = Compare-DriverVersion -Inventory $inventory -Registry $script:Registry -IncludeUnknown
            $result.Count | Should -Be 1
            $result[0].Status | Should -Be 'Unknown'
        }
    }
}

# ─── Get-PnpDeviceInventory ──────────────────────────────────────────────────

Describe "Get-PnpDeviceInventory" -Tag 'Unit', 'Drivers', 'Fast', 'Portable' {
    Context "Function interface" {
        It "Should be exported from the module" {
            Get-Command Get-PnpDeviceInventory -Module PC-AI.Drivers | Should -Not -BeNullOrEmpty
        }

        It "Should accept Class, VidPid, and ActiveOnly parameters" {
            $cmd = Get-Command Get-PnpDeviceInventory -Module PC-AI.Drivers
            $cmd.Parameters.Keys | Should -Contain 'Class'
            $cmd.Parameters.Keys | Should -Contain 'VidPid'
            $cmd.Parameters.Keys | Should -Contain 'ActiveOnly'
        }
    }

    Context "With mocked PnP devices" -Skip:(-not (Get-Command Get-PnpDevice -ErrorAction SilentlyContinue)) {
        BeforeAll {
            Mock Get-PnpDevice {
                @(
                    [PSCustomObject]@{
                        FriendlyName  = 'Realtek RTL8156 USB 2.5GbE'
                        Class         = 'Net'
                        InstanceId    = 'USB\VID_0BDA&PID_8156\000001'
                        Status        = 'OK'
                        Manufacturer  = 'Realtek'
                        PNPClass      = 'Net'
                    }
                )
            } -ModuleName PC-AI.Drivers

            Mock Get-PnpDeviceProperty {
                param($InstanceId, $KeyName)
                switch ($KeyName) {
                    'DEVPKEY_Device_DriverVersion' {
                        [PSCustomObject]@{ Data = '1.0.0.0' }
                    }
                    'DEVPKEY_Device_DriverDate' {
                        [PSCustomObject]@{ Data = [datetime]'2025-01-01' }
                    }
                    default { $null }
                }
            } -ModuleName PC-AI.Drivers
        }

        It "Should return device objects" {
            $result = Get-PnpDeviceInventory
            $result | Should -Not -BeNullOrEmpty
        }
    }
}

# ─── Get-DriverReport ────────────────────────────────────────────────────────

Describe "Get-DriverReport" -Tag 'Unit', 'Drivers', 'Fast', 'Portable' {
    Context "Function interface" {
        It "Should be exported from the module" {
            Get-Command Get-DriverReport -Module PC-AI.Drivers | Should -Not -BeNullOrEmpty
        }

        It "Should accept RegistryPath, Category, OnlyActionable, IncludeUnknown parameters" {
            $cmd = Get-Command Get-DriverReport -Module PC-AI.Drivers
            $cmd.Parameters.Keys | Should -Contain 'RegistryPath'
            $cmd.Parameters.Keys | Should -Contain 'Category'
            $cmd.Parameters.Keys | Should -Contain 'OnlyActionable'
            $cmd.Parameters.Keys | Should -Contain 'IncludeUnknown'
        }
    }

    Context "Orchestration with mocked sub-functions" -Skip:(-not (Get-Command Get-PnpDevice -ErrorAction SilentlyContinue)) {
        BeforeAll {
            $script:TempRegistryPath = Join-Path $TestDrive 'driver-registry.json'
            $script:MockRegistryJson | Set-Content -Path $script:TempRegistryPath -Encoding UTF8

            # Get-DriverReport calls Get-PnpDevice and Get-PnpDeviceProperty
            # DIRECTLY, despite its doc comment claiming it "Orchestrates
            # Get-PnpDeviceInventory". Mocking the inventory function had no effect
            # whatsoever -- the real PnP enumeration ran, and this assertion was
            # decided by whatever hardware the host happens to have. On this
            # workstation a real Realtek 0BDA:8156 adapter reports exactly the
            # registry's latestVersion, so Status came back 'Current' against an
            # expected 'Outdated'. Mock what the function actually calls.
            Mock Get-PnpDevice {
                @([PSCustomObject]@{
                        InstanceId   = 'USB\VID_0BDA&PID_8156\1'
                        FriendlyName = 'Realtek RTL8156'
                        Class        = 'Net'
                        Status       = 'OK'
                    })
            } -ModuleName PC-AI.Drivers

            Mock Get-PnpDeviceProperty {
                switch ($KeyName) {
                    'DEVPKEY_Device_DriverVersion' { [PSCustomObject]@{ Data = '1.0.0.0' } }
                    'DEVPKEY_Device_Manufacturer' { [PSCustomObject]@{ Data = 'Realtek' } }
                    default { $null }
                }
            } -ModuleName PC-AI.Drivers
        }

        It "Should return a report with status per device" {
            $report = Get-DriverReport -RegistryPath $script:TempRegistryPath
            $report | Should -Not -BeNullOrEmpty
            $report[0].Status | Should -Be 'Outdated'
        }
    }
}

# ─── Install-DriverUpdate ────────────────────────────────────────────────────

Describe "Install-DriverUpdate" -Tag 'Unit', 'Drivers', 'Fast', 'Portable' {
    BeforeAll {
        $script:TempRegistryPath = Join-Path $TestDrive 'driver-registry.json'
        $script:MockRegistryJson | Set-Content -Path $script:TempRegistryPath -Encoding UTF8
    }

    Context "Windows Update device (no download)" {
        It "Should report skip for windows-update installer type" {
            $result = Install-DriverUpdate -DeviceId 'usb4-p2p' -RegistryPath $script:TempRegistryPath -WhatIf
            $result | Should -Not -BeNullOrEmpty
            $result.Action | Should -Match 'WindowsUpdate|Skip|WhatIf'
        }
    }

    Context "Unknown device id" {
        It "Should write error for non-existent device" {
            { Install-DriverUpdate -DeviceId 'nonexistent-device' -RegistryPath $script:TempRegistryPath -WhatIf -ErrorAction Stop } | Should -Throw
        }
    }
}

Describe 'Driver download WhatIf and existing-byte integrity contracts' -Tag 'Unit', 'Drivers', 'Portable', 'DriverDownloadContract' {
    BeforeAll {
        # SHA256 of the independent three-byte ASCII fixture "abc".
        $script:DownloadContractHash = 'BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD'
    }

    BeforeEach {
        $script:DownloadContractRoot = Join-Path $TestDrive ([guid]::NewGuid().ToString('N'))
        $script:DriverTrustRoot = Join-Path $TestDrive ('trust-' + [guid]::NewGuid().ToString('N'))
        [void][IO.Directory]::CreateDirectory($script:DriverTrustRoot)
        $script:DownloadContractRegistry = Join-Path $script:DriverTrustRoot 'driver-registry.json'
        $registry = $script:MockRegistryJson | ConvertFrom-Json
        $registry.trustedSources[0].baseUrl = 'https://drivers.example.invalid'
        $registry.devices[0].driver.downloadUrl = 'https://drivers.example.invalid/driver.exe'
        $registry.devices[0].driver.installerType = 'exe'
        $registry.devices[0].driver.sha256 = $script:DownloadContractHash
        $registry.devices[0].driver | Add-Member -NotePropertyName publisherCertificateSha256 -NotePropertyValue ('a' * 64)
        $registry.devices[0].sharedDriverGroup = $null
        $registry | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $script:DownloadContractRegistry -Encoding utf8
        Mock Test-AdminElevation { $true } -ModuleName PC-AI.Drivers
        Mock Get-DriverInstallTrustRoot { $script:DriverTrustRoot } -ModuleName PC-AI.Drivers
        Mock Assert-DriverInstallTrustPath {} -ModuleName PC-AI.Drivers
        Mock New-DriverInstallStage {
            param($TrustRoot)
            $stage = Join-Path $TrustRoot ('install-' + [guid]::NewGuid().ToString('N'))
            [void][IO.Directory]::CreateDirectory($stage)
            $stage
        } -ModuleName PC-AI.Drivers
        Mock Assert-DriverInstallerSignature {} -ModuleName PC-AI.Drivers
        Mock Invoke-WebRequest { throw 'Unmocked driver network access is forbidden.' } -ModuleName PC-AI.Drivers
        Mock Start-Process { throw 'Actual driver installer execution is forbidden.' } -ModuleName PC-AI.Drivers
        Mock Expand-Archive { throw 'Actual driver archive extraction is forbidden.' } -ModuleName PC-AI.Drivers
    }

    # Protects: both download and install WhatIf modes suppress all mutation, with absent or existing destinations.
    # Detects: premature directory creation, DownloadOnly bypass, network access, cache reads, or installer dispatch.
    # Needs: private fixture registry and bytes; all four DownloadOnly/Existing case combinations are inert.
    # Breadcrumb: Modules/PC-AI.Drivers/Public/Install-DriverUpdate.ps1; Private/Invoke-TrustedDownload.ps1.
    It 'performs no write or download in WhatIf with DownloadOnly=<DownloadOnly> Existing=<Existing>' -ForEach @(
        @{ DownloadOnly = $false; Existing = $false },
        @{ DownloadOnly = $true; Existing = $false },
        @{ DownloadOnly = $false; Existing = $true },
        @{ DownloadOnly = $true; Existing = $true }
    ) {
        $existingPath = Join-Path $script:DownloadContractRoot 'realtek-rtl8156.exe'
        if ($Existing) {
            [void][IO.Directory]::CreateDirectory($script:DownloadContractRoot)
            [IO.File]::WriteAllBytes($existingPath, [byte[]](0x78, 0x79, 0x7A))
        }
        $registryBefore = [IO.File]::ReadAllText($script:DownloadContractRegistry)
        Mock New-Item { throw 'WhatIf reached directory mutation.' } -ModuleName PC-AI.Drivers
        Mock Get-FileHash { throw 'WhatIf reached download acceptance.' } -ModuleName PC-AI.Drivers
        $result = Install-DriverUpdate -DeviceId 'realtek-rtl8156' -RegistryPath $script:DownloadContractRegistry -DownloadDir $script:DownloadContractRoot -DownloadOnly:$DownloadOnly -WhatIf
        $result.Action | Should -BeExactly 'WhatIf'
        $result.Success | Should -BeTrue
        $result.FilePath | Should -BeNullOrEmpty
        Should -Invoke New-Item -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Invoke-WebRequest -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Get-FileHash -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Start-Process -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Expand-Archive -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
        [IO.Directory]::Exists($script:DownloadContractRoot) | Should -Be $Existing
        [IO.File]::ReadAllText($script:DownloadContractRegistry) | Should -BeExactly $registryBefore
        if ($Existing) { [Convert]::ToBase64String([IO.File]::ReadAllBytes($existingPath)) | Should -BeExactly 'eHl6' }
    }

    # Protects: normal DownloadOnly still produces a verified private file without launching or extracting it.
    # Detects: a fix that blocks useful downloads, alters forwarding, or dispatches an installer.
    # Needs: actual public/private maintained functions, private registry, inert web-response bytes "abc".
    # Breadcrumb: Modules/PC-AI.Drivers/Public/Install-DriverUpdate.ps1; Private/Invoke-TrustedDownload.ps1.
    It 'downloads verified bytes normally without executing an installer' {
        Mock Invoke-WebRequest { param($Uri, $OutFile) [IO.File]::WriteAllBytes($OutFile, [byte[]](0x61, 0x62, 0x63)) } -ModuleName PC-AI.Drivers
        $result = Install-DriverUpdate -DeviceId 'realtek-rtl8156' -RegistryPath $script:DownloadContractRegistry -DownloadDir $script:DownloadContractRoot -DownloadOnly -Confirm:$false
        $result.Action | Should -BeExactly 'DownloadOnly'
        $result.Success | Should -BeTrue
        $result.FilePath | Should -BeExactly (Join-Path $script:DownloadContractRoot 'realtek-rtl8156.exe')
        [Convert]::ToBase64String([IO.File]::ReadAllBytes($result.FilePath)) | Should -BeExactly 'YWJj'
        Should -Invoke Invoke-WebRequest -Times 1 -Exactly -ModuleName PC-AI.Drivers -Scope It -ParameterFilter { $Uri -eq 'https://drivers.example.invalid/driver.exe' }
        Should -Invoke Start-Process -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Expand-Archive -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
    }

    # Protects: valid existing download bytes remain reusable without network or installation.
    # Detects: a regression that refuses known-good cached data or overwrites it while validating.
    # Needs: private literal filename containing brackets and an independent known SHA256 digest.
    # Breadcrumb: Modules/PC-AI.Drivers/Private/Invoke-TrustedDownload.ps1.
    It 'accepts matching existing bytes using their literal path without network access' {
        [void][IO.Directory]::CreateDirectory($script:DownloadContractRoot)
        $path = Join-Path $script:DownloadContractRoot 'installer[1].exe'
        [IO.File]::WriteAllBytes($path, [byte[]](0x61, 0x62, 0x63))
        $result = & (Get-Module PC-AI.Drivers) { param($Path, $Hash) Invoke-TrustedDownload -Url 'https://drivers.example.invalid/driver.exe' -OutFile $Path -TrustedHosts 'drivers.example.invalid' -ExpectedSha256 $Hash } $path $script:DownloadContractHash.ToLowerInvariant()
        $result | Should -BeExactly $path
        [Convert]::ToBase64String([IO.File]::ReadAllBytes($path)) | Should -BeExactly 'YWJj'
        Should -Invoke Invoke-WebRequest -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
    }

    # Protects: a mismatched cached download is refused while the user's exact file is preserved.
    # Detects: accepting unverified bytes, implicit redownload, or deletion of preexisting user data.
    # Needs: private "xyz" bytes and the independent expected "abc" digest; no service or installer.
    # Breadcrumb: Modules/PC-AI.Drivers/Public/Install-DriverUpdate.ps1; Private/Invoke-TrustedDownload.ps1.
    It 'refuses a mismatched existing download and preserves it without redownloading' {
        [void][IO.Directory]::CreateDirectory($script:DownloadContractRoot)
        $path = Join-Path $script:DownloadContractRoot 'realtek-rtl8156.exe'
        [IO.File]::WriteAllBytes($path, [byte[]](0x78, 0x79, 0x7A))
        $result = Install-DriverUpdate -DeviceId 'realtek-rtl8156' -RegistryPath $script:DownloadContractRegistry -DownloadDir $script:DownloadContractRoot -DownloadOnly -Confirm:$false -ErrorAction SilentlyContinue
        $result.Action | Should -BeExactly 'Failed'
        $result.Success | Should -BeFalse
        [Convert]::ToBase64String([IO.File]::ReadAllBytes($path)) | Should -BeExactly 'eHl6'
        Should -Invoke Invoke-WebRequest -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Start-Process -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
    }

    # Protects: verification failure never accepts, deletes, or replaces an existing download.
    # Detects: swallowing a hash read error as a cache hit or falling through to a network write.
    # Needs: private existing bytes and an inert fault at the file-hash boundary.
    # Breadcrumb: Modules/PC-AI.Drivers/Private/Invoke-TrustedDownload.ps1.
    It 'refuses an existing file whose hash cannot be read while retaining its bytes' {
        [void][IO.Directory]::CreateDirectory($script:DownloadContractRoot)
        $path = Join-Path $script:DownloadContractRoot 'installer.exe'
        [IO.File]::WriteAllBytes($path, [byte[]](0x61, 0x62, 0x63))
        Mock Get-FileHash { throw 'Synthetic hash read failure.' } -ModuleName PC-AI.Drivers
        $result = & (Get-Module PC-AI.Drivers) { param($Path, $Hash) Invoke-TrustedDownload -Url 'https://drivers.example.invalid/driver.exe' -OutFile $Path -TrustedHosts 'drivers.example.invalid' -ExpectedSha256 $Hash -ErrorAction SilentlyContinue } $path $script:DownloadContractHash
        $result | Should -BeNullOrEmpty
        [Convert]::ToBase64String([IO.File]::ReadAllBytes($path)) | Should -BeExactly 'YWJj'
        Should -Invoke Get-FileHash -Times 1 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Invoke-WebRequest -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
    }

    # Protects: rejecting wrong downloaded bytes removes only the exact private download leaf.
    # Detects: wildcard cleanup deleting an unrelated sibling while leaving the actual failed download behind.
    # Needs: inert web-response "xyz" bytes at '[probe].exe', private 'p.exe' sentinel and independent "abc" digest.
    # Breadcrumb: Modules/PC-AI.Drivers/Private/Invoke-TrustedDownload.ps1.
    It 'removes a wrong-digest downloaded bracket filename while preserving its wildcard-matching sibling' {
        [void][IO.Directory]::CreateDirectory($script:DownloadContractRoot)
        $path = Join-Path $script:DownloadContractRoot '[probe].exe'
        $sibling = Join-Path $script:DownloadContractRoot 'p.exe'
        [IO.File]::WriteAllBytes($sibling, [byte[]](0x53, 0x41, 0x46, 0x45))
        Mock Invoke-WebRequest { param($Uri, $OutFile) [IO.File]::WriteAllBytes($OutFile, [byte[]](0x78, 0x79, 0x7A)) } -ModuleName PC-AI.Drivers
        $result = & (Get-Module PC-AI.Drivers) { param($Path, $Hash) Invoke-TrustedDownload -Url 'https://drivers.example.invalid/driver.exe' -OutFile $Path -TrustedHosts 'drivers.example.invalid' -ExpectedSha256 $Hash -ErrorAction SilentlyContinue } $path $script:DownloadContractHash
        $result | Should -BeNullOrEmpty
        [IO.File]::Exists($path) | Should -BeFalse
        [Convert]::ToBase64String([IO.File]::ReadAllBytes($sibling)) | Should -BeExactly 'U0FGRQ=='
        Should -Invoke Invoke-WebRequest -Times 1 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Start-Process -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
    }

    # Protects: the existing optional-digest contract still permits explicitly unpinned cached files.
    # Detects: accidental new digest requirements or redundant reads/network calls for callers without a hash.
    # Needs: private existing bytes and explicit absence of ExpectedSha256; no service.
    # Breadcrumb: Modules/PC-AI.Drivers/Private/Invoke-TrustedDownload.ps1.
    It 'reuses existing bytes when no digest was requested without claiming verification' {
        [void][IO.Directory]::CreateDirectory($script:DownloadContractRoot)
        $path = Join-Path $script:DownloadContractRoot 'installer.exe'
        [IO.File]::WriteAllBytes($path, [byte[]](0x78, 0x79, 0x7A))
        Mock Get-FileHash { throw 'No digest was requested.' } -ModuleName PC-AI.Drivers
        $result = & (Get-Module PC-AI.Drivers) { param($Path) Invoke-TrustedDownload -Url 'https://drivers.example.invalid/driver.exe' -OutFile $Path -TrustedHosts 'drivers.example.invalid' } $path
        $result | Should -BeExactly $path
        Should -Invoke Get-FileHash -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Invoke-WebRequest -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
    }

    # Protects: an unelevated caller cannot trigger any actual installation work.
    # Detects: a warning-only elevation check that lets a web request or launch proceed.
    # Needs: a fixture registry with a valid digest and mocked elevation/network/process.
    # Breadcrumb: Modules/PC-AI.Drivers/Public/Install-DriverUpdate.ps1.
    It 'rejects an unelevated install before creating a directory or downloading' {
        Mock Test-AdminElevation { $false } -ModuleName PC-AI.Drivers
        $result = Install-DriverUpdate -DeviceId 'realtek-rtl8156' -RegistryPath $script:DownloadContractRegistry -DownloadDir $script:DownloadContractRoot -Confirm:$false
        $result.Action | Should -BeExactly 'Failed'
        $result.Message | Should -Match 'administrator'
        [IO.Directory]::Exists($script:DownloadContractRoot) | Should -BeFalse
        Should -Invoke Invoke-WebRequest -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Start-Process -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
    }

    # Protects: missing, non-hex, short, and newline-suffixed digests cannot authorize installation.
    # Detects: any digest case that reaches download or installer dispatch.
    # Needs: a private registry, inert cases, and mocked elevated identity and side effects.
    # Breadcrumb: Modules/PC-AI.Drivers/Public/Install-DriverUpdate.ps1.
    It 'rejects an install with a <Kind> digest before touching the cache' -ForEach @(
        @{ Kind = 'missing'; Digest = $null },
        @{ Kind = 'non-hex'; Digest = ('g' * 64) },
        @{ Kind = 'short'; Digest = ('a' * 63) },
        @{ Kind = 'newline-suffixed'; Digest = (('a' * 64) + [char]10) }
    ) {
        $fixture = Get-Content -LiteralPath $script:DownloadContractRegistry -Raw | ConvertFrom-Json
        $fixture.devices[0].driver.sha256 = $Digest
        $fixture | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $script:DownloadContractRegistry -Encoding utf8
        $result = Install-DriverUpdate -DeviceId 'realtek-rtl8156' -RegistryPath $script:DownloadContractRegistry -DownloadDir $script:DownloadContractRoot -Force -Confirm:$false
        $result.Action | Should -BeExactly 'Failed'
        $result.Message | Should -Match '64.*SHA256'
        [IO.Directory]::Exists($script:DownloadContractRoot) | Should -BeFalse
        Should -Invoke Invoke-WebRequest -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Start-Process -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
    }

    # Protects: previews and fresh unpinned downloads remain usable when an install is unavailable.
    # Detects: requiring elevation or a digest for non-executing modes, or reusing an unpinned cached package after a URL change.
    # Needs: unsigned fixture registry and inert web bytes. Installer launch is mocked.
    # Breadcrumb: Modules/PC-AI.Drivers/Public/Install-DriverUpdate.ps1.
    It 'previews an install and permits an unpinned DownloadOnly without elevation' {
        Mock Test-AdminElevation { throw 'Non-install route queried elevation.' } -ModuleName PC-AI.Drivers
        $fixture = Get-Content -LiteralPath $script:DownloadContractRegistry -Raw | ConvertFrom-Json
        $fixture.devices[0].driver.sha256 = $null
        $fixture | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $script:DownloadContractRegistry -Encoding utf8
        $preview = Install-DriverUpdate -DeviceId 'realtek-rtl8156' -RegistryPath $script:DownloadContractRegistry -DownloadDir $script:DownloadContractRoot -WhatIf
        $preview.Action | Should -BeExactly 'WhatIf'
        [IO.Directory]::Exists($script:DownloadContractRoot) | Should -BeFalse

        [void][IO.Directory]::CreateDirectory($script:DownloadContractRoot)
        $old = Join-Path $script:DownloadContractRoot 'realtek-rtl8156.exe'
        [IO.File]::WriteAllText($old, 'old package')
        Mock Invoke-WebRequest { param($OutFile) [IO.File]::WriteAllBytes($OutFile, [byte[]](0x61, 0x62, 0x63)) } -ModuleName PC-AI.Drivers
        $download = Install-DriverUpdate -DeviceId 'realtek-rtl8156' -RegistryPath $script:DownloadContractRegistry -DownloadDir $script:DownloadContractRoot -DownloadOnly -Confirm:$false
        $download.Action | Should -BeExactly 'DownloadOnly'
        $download.FilePath | Should -Not -BeExactly $old
        [IO.File]::ReadAllText($download.FilePath) | Should -BeExactly 'abc'
        [IO.File]::ReadAllText($old) | Should -BeExactly 'old package'
        Should -Invoke Test-AdminElevation -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Invoke-WebRequest -Times 1 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Start-Process -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
    }

    # Protects: Windows Update and inbox entries remain read-only skip routes.
    # Detects: querying install prerequisites, downloading, or dispatching for either skip type.
    # Needs: fixture registry and mocked elevation/network/process for both installer types.
    # Breadcrumb: Modules/PC-AI.Drivers/Public/Install-DriverUpdate.ps1.
    It 'skips a <InstallerType> entry without elevation or a digest' -ForEach @(
        @{ InstallerType = 'windows-update'; SkipDevice = 'usb4-p2p' },
        @{ InstallerType = 'none'; SkipDevice = 'firmware-hub' }
    ) {
        Mock Test-AdminElevation { throw 'A non-install entry queried elevation.' } -ModuleName PC-AI.Drivers
        $result = Install-DriverUpdate -DeviceId $SkipDevice -RegistryPath $script:DownloadContractRegistry -DownloadDir $script:DownloadContractRoot -DownloadOnly -Confirm:$false
        $result.Action | Should -BeExactly 'Skipped'
        $result.Success | Should -BeTrue
        [IO.Directory]::Exists($script:DownloadContractRoot) | Should -BeFalse
        Should -Invoke Test-AdminElevation -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Invoke-WebRequest -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Start-Process -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
    }

    # Protects: the selected installer path is checked against the pin before dispatch.
    # Detects: launch after the selected file's contents fail the final source check.
    # Needs: inert private file, stubbed download return and mocked process launch.
    # Breadcrumb: Modules/PC-AI.Drivers/Public/Install-DriverUpdate.ps1.
    It 'fails closed when the actual returned installer path has different bytes' {
        Mock Invoke-TrustedDownload {
            param($OutFile)
            [IO.File]::WriteAllBytes($OutFile, [byte[]](0x78, 0x79, 0x7A))
            $OutFile
        } -ModuleName PC-AI.Drivers

        $result = Install-DriverUpdate -DeviceId 'realtek-rtl8156' -RegistryPath $script:DownloadContractRegistry -DownloadDir $script:DownloadContractRoot -Confirm:$false
        $result.Action | Should -BeExactly 'Failed'
        $result.Message | Should -Match 'SHA256'
        Should -Invoke Start-Process -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Expand-Archive -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
    }

    # Protects: a valid pinned executable can still reach the installer boundary.
    # Detects: a guard that returns success or failure without ever dispatching approved bytes.
    # Needs: inert fixture bytes, staged directory and mocked signer and process.
    # Breadcrumb: Modules/PC-AI.Drivers/Public/Install-DriverUpdate.ps1.
    It 'dispatches signed staged bytes and preserves the separate download cache' {
        [void][IO.Directory]::CreateDirectory($script:DownloadContractRoot)
        $path = Join-Path $script:DownloadContractRoot 'realtek-rtl8156.exe'
        [IO.File]::WriteAllText($path, 'manual artifact')
        Mock Invoke-WebRequest { param($OutFile) [IO.File]::WriteAllBytes($OutFile, [byte[]](0x61, 0x62, 0x63)) } -ModuleName PC-AI.Drivers
        Mock Start-Process { [PSCustomObject]@{ ExitCode = 3010 } } -ModuleName PC-AI.Drivers

        $result = Install-DriverUpdate -DeviceId 'realtek-rtl8156' -RegistryPath $script:DownloadContractRegistry -DownloadDir $script:DownloadContractRoot -Confirm:$false
        $result.Action | Should -BeExactly 'Install'
        $result.ExitCode | Should -Be 3010
        $result.Success | Should -BeTrue
        Should -Invoke Assert-DriverInstallerSignature -Times 1 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Start-Process -Times 1 -Exactly -ModuleName PC-AI.Drivers -Scope It -ParameterFilter {
            [IO.Path]::GetDirectoryName([IO.Path]::GetDirectoryName($FilePath)) -eq $script:DriverTrustRoot
        }
        Should -Invoke Invoke-WebRequest -Times 1 -Exactly -ModuleName PC-AI.Drivers -Scope It
        @(Get-ChildItem -LiteralPath $script:DriverTrustRoot -Directory).Count | Should -Be 0
        [IO.File]::ReadAllText($path) | Should -Be 'manual artifact'
    }

    # Protects: each archive-backed install dispatches entries from its own extraction directory.
    # Detects: reuse of the legacy extraction directory or of a prior invocation's package tree.
    # Needs: two runs per installer type, a private ZIP of inert text files and mocked process launch.
    # Breadcrumb: Modules/PC-AI.Drivers/Public/Install-DriverUpdate.ps1.
    It 'extracts each signed ZIP install into a fresh protected directory and cleans it' {
        $fixture = Get-Content -LiteralPath $script:DownloadContractRegistry -Raw | ConvertFrom-Json
        $fixture.devices[0].driver.installerType = 'zip-with-exe'
        $legacyPath = Join-Path $script:DownloadContractRoot 'realtek-rtl8156-extracted'
        [void][IO.Directory]::CreateDirectory($legacyPath)
        foreach ($name in @('old.exe', 'old.inf')) {
            [IO.File]::WriteAllText((Join-Path $legacyPath $name), 'inert old fixture')
        }
        $fixturePath = Join-Path $script:DownloadContractRoot 'archive-fixture'
        [void][IO.Directory]::CreateDirectory($fixturePath)
        foreach ($name in @('new.exe', 'new.inf')) {
            [IO.File]::WriteAllText((Join-Path $fixturePath $name), 'inert new fixture')
        }
        $zipPath = Join-Path $script:DownloadContractRoot 'realtek-rtl8156.zip'
        [IO.Compression.ZipFile]::CreateFromDirectory($fixturePath, $zipPath)
        $fixture.devices[0].driver.sha256 = (Get-FileHash -LiteralPath $zipPath).Hash
        $fixture | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $script:DownloadContractRegistry -Encoding utf8
        $calls = [System.Collections.Generic.List[string]]::new()
        Mock Invoke-WebRequest { param($OutFile) [IO.File]::Copy($zipPath, $OutFile) } -ModuleName PC-AI.Drivers
        Mock Expand-Archive {
            param($LiteralPath, $DestinationPath)
            Microsoft.PowerShell.Archive\Expand-Archive -LiteralPath $LiteralPath -DestinationPath $DestinationPath -ErrorAction Stop
        } -ModuleName PC-AI.Drivers
        Mock Start-Process {
            param($FilePath, $ArgumentList)
            $calls.Add(($FilePath + ' ' + ($ArgumentList -join ' ')))
            [PSCustomObject]@{ ExitCode = 0 }
        } -ModuleName PC-AI.Drivers

        1..2 | ForEach-Object {
            $result = Install-DriverUpdate -DeviceId 'realtek-rtl8156' -RegistryPath $script:DownloadContractRegistry -DownloadDir $script:DownloadContractRoot -Confirm:$false
            $result.Action | Should -BeExactly 'Install'
            $result.Success | Should -BeTrue
        }

        $calls.Count | Should -Be 2
        foreach ($call in $calls) {
            $call | Should -Match 'new\.(exe|inf)'
            $call | Should -Not -Match 'realtek-rtl8156-extracted'
        }
        $calls[0] | Should -Not -BeExactly $calls[1]
        Should -Invoke Expand-Archive -Times 2 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Assert-DriverInstallerSignature -Times 2 -Exactly -ModuleName PC-AI.Drivers -Scope It -ParameterFilter {
            [IO.Path]::GetFileName($Path) -eq 'new.exe'
        }
        Should -Invoke Invoke-WebRequest -Times 2 -Exactly -ModuleName PC-AI.Drivers -Scope It
        @(Get-ChildItem -LiteralPath $script:DriverTrustRoot -Directory).Count | Should -Be 0
        [IO.File]::Exists((Join-Path $legacyPath 'old.exe')) | Should -BeTrue
    }
    # Protects: an execution request reads only the administrator-controlled machine registry.
    # Detects: a caller-owned registry substituting URL, digest and signer in one edit.
    # Needs: copied inert registry and mocked admin, downloader and launcher.
    # Breadcrumb: Install-DriverUpdate trust-root admission.
    It 'refuses a caller registry outside the installation trust root' {
        $alternate = Join-Path $TestDrive 'caller-registry.json'
        Copy-Item -LiteralPath $script:DownloadContractRegistry -Destination $alternate
        $result = Install-DriverUpdate -DeviceId 'realtek-rtl8156' -RegistryPath $alternate -Confirm:$false
        $result.Message | Should -Match 'installation registry'
        $result.Success | Should -BeFalse
        Should -Invoke Invoke-WebRequest -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
    }

    # Protects: signature or access rejection leaves no executable behind and never dispatches.
    # Detects: continuing to execution after any failed custody check.
    # Needs: inert package bytes and mocked contract violation.
    # Breadcrumb: Install-DriverUpdate stage and signature admission.
    It 'cleans its protected stage when <Boundary> fails' -ForEach @(
        @{ Boundary = 'signature' }, @{ Boundary = 'staging ACL' }
    ) {
        if ($Boundary -eq 'signature') {
            Mock Assert-DriverInstallerSignature { throw 'fixture rejection' } -ModuleName PC-AI.Drivers
        } else {
            Mock Assert-DriverInstallTrustPath { throw 'fixture rejection' } -ModuleName PC-AI.Drivers -ParameterFilter {
                [IO.Path]::GetFileName($Path) -like 'install-*'
            }
        }
        Mock Invoke-WebRequest { param($OutFile) [IO.File]::WriteAllBytes($OutFile, [byte[]](0x61, 0x62, 0x63)) } -ModuleName PC-AI.Drivers
        $result = Install-DriverUpdate -DeviceId 'realtek-rtl8156' -RegistryPath $script:DownloadContractRegistry -Confirm:$false
        $result.Message | Should -Match 'fixture rejection'
        $result.Success | Should -BeFalse
        Should -Invoke Start-Process -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
        @(Get-ChildItem -LiteralPath $script:DriverTrustRoot -Directory).Count | Should -Be 0
    }

    # Protects: automatic install fails when its package format cannot be publisher-qualified.
    # Detects: invoking pnputil on an arbitrary member of a ZIP.
    # Needs: inert registry entry, no signature platform, drivers or network.
    # Breadcrumb: Install-DriverUpdate format admission.
    It 'leaves INF archives available only for manual acquisition' {
        $entry = Get-Content -LiteralPath $script:DownloadContractRegistry -Raw | ConvertFrom-Json
        $entry.devices[0].driver.installerType = 'inf'
        $entry | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $script:DownloadContractRegistry
        $result = Install-DriverUpdate -DeviceId 'realtek-rtl8156' -RegistryPath $script:DownloadContractRegistry -Confirm:$false
        $result.Message | Should -Match 'Automatic installation does not support'
        $result.Success | Should -BeFalse
        Should -Invoke Invoke-WebRequest -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
        Should -Invoke Start-Process -Times 0 -Exactly -ModuleName PC-AI.Drivers -Scope It
    }

}

Describe 'Windows driver install trust primitives' -Tag 'Unit', 'Drivers', 'Portable' {
    BeforeAll {
        $module = Get-Module PC-AI.Drivers
    }

    # Protects: a registry controlled by a non-admin cannot select an executable.
    # Detects: dropping both protected path checks before opening the registry.
    # Needs: Windows TestDrive ACLs and inert package fields. All external effects are mocked.
    # Breadcrumb: Resolve-DriverInstallRegistry calls Assert-DriverInstallTrustPath before Get-DriverRegistry reads.
    It 'rejects an actual writable registry path before any driver download' -Skip:(-not $IsWindows) {
        $fixtureTrustRoot = Join-Path $TestDrive 'writable-driver-trust'
        [void][IO.Directory]::CreateDirectory($fixtureTrustRoot)
        $fixtureRegistry = Join-Path $fixtureTrustRoot 'driver-registry.json'
        $registry = $script:MockRegistryJson | ConvertFrom-Json
        $registry.devices[0].driver.installerType = 'exe'
        $registry.devices[0].driver.downloadUrl = 'https://www.realtek.com/fixture.exe'
        $registry.devices[0].driver.sha256 = 'a' * 64
        $registry.devices[0].driver | Add-Member -NotePropertyName publisherCertificateSha256 -NotePropertyValue ('b' * 64)
        $registry | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $fixtureRegistry -Encoding utf8
        $acl = Get-Acl -LiteralPath $fixtureTrustRoot
        $everyone = [Security.Principal.SecurityIdentifier]::new('S-1-1-0')
        $rule = [Security.AccessControl.FileSystemAccessRule]::new($everyone, 'WriteAttributes', 'Allow')
        $acl.AddAccessRule($rule)
        Set-Acl -LiteralPath $fixtureTrustRoot -AclObject $acl

        Mock Test-AdminElevation { $true } -ModuleName PC-AI.Drivers
        Mock Get-DriverInstallTrustRoot { $fixtureTrustRoot } -ModuleName PC-AI.Drivers
        Mock New-DriverInstallStage { throw 'Fixture reached installation staging' } -ModuleName PC-AI.Drivers
        Mock Invoke-TrustedDownload { throw 'Fixture reached downloader' } -ModuleName PC-AI.Drivers
        $result = Install-DriverUpdate -DeviceId 'realtek-rtl8156' -RegistryPath $fixtureRegistry -Confirm:$false
        $result.Success | Should -BeFalse
        $result.Message | Should -Match 'untrusted principal can modify|protected owner and DACL'
        Should -Invoke New-DriverInstallStage -Times 0 -Exactly -ModuleName PC-AI.Drivers
        Should -Invoke Invoke-TrustedDownload -Times 0 -Exactly -ModuleName PC-AI.Drivers
    }

    # Protects: a real path cannot escape the trust boundary through a junction.
    # Detects: dropping the reparse-point check or opening the registry first.
    # Needs: Windows NTFS TestDrive, inert target directory and one temporary junction.
    # Breadcrumb: Assert-DriverInstallTrustPath rejects file and ancestor ReparsePoint attributes.
    It 'rejects an actual junction in the trusted registry path' -Skip:(-not $IsWindows) {
        $fixtureTarget = Join-Path $TestDrive 'junction-target'
        [void][IO.Directory]::CreateDirectory($fixtureTarget)
        [IO.File]::WriteAllText((Join-Path $fixtureTarget 'driver-registry.json'), '{"devices":[]}')
        $fixtureTrustRoot = Join-Path $TestDrive 'junction-trust'
        $null = New-Item -ItemType Junction -Path $fixtureTrustRoot -Target $fixtureTarget
        try {
            Mock Test-AdminElevation { $true } -ModuleName PC-AI.Drivers
            Mock Get-DriverInstallTrustRoot { $fixtureTrustRoot } -ModuleName PC-AI.Drivers
            Mock Invoke-TrustedDownload { throw 'Fixture reached downloader' } -ModuleName PC-AI.Drivers
            $result = Install-DriverUpdate -DeviceId 'realtek-rtl8156' -Confirm:$false
            $result.Success | Should -BeFalse
            $result.Message | Should -Match 'reparse point cannot establish driver installation trust'
            Should -Invoke Invoke-TrustedDownload -Times 0 -Exactly -ModuleName PC-AI.Drivers
        }
        finally {
            [IO.Directory]::Delete($fixtureTrustRoot)
        }
        [IO.File]::Exists((Join-Path $fixtureTarget 'driver-registry.json')) | Should -BeTrue
    }

    # Protects: protected leaves cannot be replaced through a writable ancestor.
    # Detects: leaf-only checks, trust for a caller-owned leaf, or granting delete-child to non-admins.
    # Needs: Windows local fixture and synthetic security descriptors. No operating system ACL changes.
    # Breadcrumb: Assert-DriverInstallTrustPath walks the path and inspects every raw allow ACE.
    It 'accepts only the protected owner and ancestry for <Case>' -Skip:(-not $IsWindows) -ForEach @(
        @{ Case = 'protected'; Ace = ''; UnsafeOnAncestor = $false; Owner = 'BA'; Accepted = $true },
        @{ Case = 'ancestor delete-child'; Ace = '(A;;0x00000040;;;BU)'; UnsafeOnAncestor = $true; Owner = 'BA'; Accepted = $false },
        @{ Case = 'leaf generic write'; Ace = '(A;;GW;;;BU)'; UnsafeOnAncestor = $false; Owner = 'BA'; Accepted = $false },
        @{ Case = 'caller owner'; Ace = ''; UnsafeOnAncestor = $false; Owner = 'BU'; Accepted = $false }
    ) {
        $ancestor = Join-Path $TestDrive ('ancestor-' + [guid]::NewGuid().ToString('N'))
        [void][IO.Directory]::CreateDirectory($ancestor)
        $leaf = Join-Path $ancestor 'driver-registry.json'
        [IO.File]::WriteAllText($leaf, '{}')
        $goodAcl = [Security.AccessControl.FileSecurity]::new()
        $goodAcl.SetSecurityDescriptorSddlForm('O:BAG:BAD:P(A;;FA;;;BA)(A;;FA;;;SY)')
        $badAcl = [Security.AccessControl.FileSecurity]::new()
        $badAcl.SetSecurityDescriptorSddlForm("O:${Owner}G:BAD:P(A;;FA;;;BA)(A;;FA;;;SY)$Ace")
        $badPath = if ($UnsafeOnAncestor) { $ancestor } else { $leaf }
        Mock Get-Acl { $goodAcl } -ModuleName PC-AI.Drivers
        Mock Get-Acl { $badAcl } -ModuleName PC-AI.Drivers -ParameterFilter { $LiteralPath -eq $badPath }

        if ($Accepted) {
            { & $module { param($Path) Assert-DriverInstallTrustPath -Path $Path } $leaf } | Should -Not -Throw
        }
        else {
            { & $module { param($Path) Assert-DriverInstallTrustPath -Path $Path } $leaf } | Should -Throw '*driver installation*'
        }
    }

    # Protects: only a valid signature from the certificate pinned in the machine registry passes.
    # Detects: subject-only matching, ignoring the status, or allowing a different valid signer.
    # Needs: Windows Authenticode command mocked with an inert three-byte DER stand-in.
    # Breadcrumb: Assert-DriverInstallerSignature status and certificate SHA256 checks.
    It 'requires both a valid signature and identical publisher fingerprint for <Case>' -Skip:(-not $IsWindows) -ForEach @(
        @{ Case = 'valid matching'; SignatureStatus = 'Valid'; Pin = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'; Accepted = $true },
        @{ Case = 'valid different'; SignatureStatus = 'Valid'; Pin = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ae'; Accepted = $false },
        @{ Case = 'invalid matching'; SignatureStatus = 'NotTrusted'; Pin = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'; Accepted = $false }
    ) {
        Mock Get-AuthenticodeSignature {
            [PSCustomObject]@{
                Status = $SignatureStatus
                SignerCertificate = [PSCustomObject]@{ RawData = [byte[]](0x61, 0x62, 0x63) }
            }
        } -ModuleName PC-AI.Drivers
        $assertion = { & $module { param($Pin) Assert-DriverInstallerSignature -Path 'fixture.exe' -PublisherCertificateSha256 $Pin } $Pin }
        if ($Accepted) { $assertion | Should -Not -Throw } else { $assertion | Should -Throw '*Authenticode*' }
    }
}

# ─── Update-DriverRegistry ───────────────────────────────────────────────────

Describe "Update-DriverRegistry" -Tag 'Unit', 'Drivers', 'Fast', 'Portable' {
    Context "Update a single device entry" {
        BeforeAll {
            $script:TempRegistryPath = Join-Path $TestDrive 'update-registry.json'
            $script:MockRegistryJson | Set-Content -Path $script:TempRegistryPath -Encoding UTF8
        }

        It "Should update latestVersion for a known device" {
            Update-DriverRegistry -RegistryPath $script:TempRegistryPath -DeviceId 'realtek-rtl8156' -LatestVersion '9999.0.0.0'
            $reg = Get-DriverRegistry -RegistryPath $script:TempRegistryPath
            $device = $reg.Devices | Where-Object { $_.id -eq 'realtek-rtl8156' }
            $device.driver.latestVersion | Should -Be '9999.0.0.0'
        }
    }

    Context 'Editor SHA256 contract' {
        BeforeEach {
            $script:EditorRegistry = Join-Path $TestDrive 'editor-registry.json'
            $registry = $script:MockRegistryJson | ConvertFrom-Json
            $registry.devices[0].driver.downloadUrl = 'https://drivers.example.invalid/original.zip'
            $registry.devices[0].driver.sha256 = 'a' * 64
            $registry | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $script:EditorRegistry -Encoding utf8
        }

        # Protects: a bad digest and a WhatIf editor request leave private registry bytes intact.
        # Detects: accepting misplaced whitespace or writing before argument validation/approval.
        # Needs: only a private fixture registry; no installed registry access.
        # Breadcrumb: Modules/PC-AI.Drivers/Public/Update-DriverRegistry.ps1.
        It 'rejects a malformed digest and preserves the registry a WhatIf edit targets' {
            $before = [IO.File]::ReadAllText($script:EditorRegistry)
            { Update-DriverRegistry -DeviceId 'realtek-rtl8156' -RegistryPath $script:EditorRegistry -Sha256 (('b' * 64) + [char]10) -ErrorAction Stop } | Should -Throw -ErrorId 'ParameterArgumentValidationError,Update-DriverRegistry'
            Update-DriverRegistry -DeviceId 'realtek-rtl8156' -RegistryPath $script:EditorRegistry -Sha256 ('b' * 64) -WhatIf
            [IO.File]::ReadAllText($script:EditorRegistry) | Should -BeExactly $before
        }

        # Protects: editing trusted package bytes normalizes the replacement pin and updates its URL together.
        # Detects: no editor support for a valid digest, retaining a stale digest, or creating a second field in legacy entries.
        # Needs: a fixture registry whose Windows Update slot predates the sha256 field.
        # Breadcrumb: Modules/PC-AI.Drivers/Public/Update-DriverRegistry.ps1.
        It 'stores the replacement URL and normalized pin even when a legacy entry lacked those fields' {
            $url = 'https://drivers.example.invalid/future-package.zip'
            Update-DriverRegistry -DeviceId 'usb4-p2p' -RegistryPath $script:EditorRegistry -DownloadUrl $url -Sha256 ('b' * 64)
            $registry = Get-Content -LiteralPath $script:EditorRegistry -Raw | ConvertFrom-Json
            $driver = ($registry.devices | Where-Object id -eq 'usb4-p2p').driver
            $driver.downloadUrl | Should -BeExactly $url
            $driver.sha256 | Should -BeExactly ('B' * 64)
            $driver.installerType | Should -BeExactly 'windows-update'
        }

        # Protects: ordinary edits preserve a pin, and changing the package URL alone invalidates the old pin.
        # Detects: installing an old cached package as a new package after a registry URL change.
        # Needs: a fixture registry with a prior digest and URI; no actual network or installed registry.
        # Breadcrumb: Modules/PC-AI.Drivers/Public/Update-DriverRegistry.ps1.
        It 'clears the old digest only when the package URL changes without a replacement' {
            $deviceId = 'realtek-rtl8156'
            Update-DriverRegistry -DeviceId $deviceId -RegistryPath $script:EditorRegistry -LatestVersion '1.2.3'
            $registry = Get-Content -LiteralPath $script:EditorRegistry -Raw | ConvertFrom-Json
            $registry.devices[0].driver.sha256 | Should -BeExactly ('a' * 64)

            Update-DriverRegistry -DeviceId $deviceId -RegistryPath $script:EditorRegistry -DownloadUrl 'https://drivers.example.invalid/replacement.zip'
            $registry = Get-Content -LiteralPath $script:EditorRegistry -Raw | ConvertFrom-Json
            $registry.devices[0].driver.sha256 | Should -BeNullOrEmpty
            $registry.devices[0].driver.downloadUrl | Should -BeExactly 'https://drivers.example.invalid/replacement.zip'
        }
    }
}

# ─── Get-ThunderboltNetworkStatus ────────────────────────────────────────────

Describe "Get-ThunderboltNetworkStatus" -Tag 'Unit', 'Drivers', 'Thunderbolt', 'Portable' {
    Context "When no Thunderbolt adapters are present" {
        BeforeAll {
            Mock Get-CimInstance {
                param($Namespace, $ClassName)
                switch ($ClassName) {
                    'Win32_NetworkAdapter' { return @() }
                    default { return @() }
                }
            } -ModuleName PC-AI.Drivers
        }

        It "Should return empty array" {
            $result = Get-ThunderboltNetworkStatus
            @($result).Count | Should -Be 0
        }
    }

    Context "When a USB4 P2P adapter is present" {
        BeforeAll {
            Mock Get-CimInstance {
                param($Namespace, $ClassName)
                switch ($ClassName) {
                    'Win32_NetworkAdapter' {
                        @([PSCustomObject]@{
                            Name                = 'USB4(TM) P2P Network Adapter'
                            Description         = 'USB4(TM) P2P Network Adapter'
                            NetConnectionID     = 'Ethernet 11'
                            NetEnabled          = $true
                            NetConnectionStatus = 2
                            Speed               = 10000000000
                            MACAddress          = 'AA-BB-CC-DD-EE-FF'
                            PNPDeviceID         = 'SWD\PROT_USB4NET\12345'
                            Index               = 42
                        })
                    }
                    'Win32_NetworkAdapterConfiguration' {
                        @([PSCustomObject]@{
                            Index     = 42
                            IPAddress = @('169.254.100.1', 'fe80::1')
                        })
                    }
                    'MSFT_NetIPInterface' {
                        @(
                            [PSCustomObject]@{
                                InterfaceAlias  = 'Ethernet 11'
                                AddressFamily   = 2
                                InterfaceMetric = 15
                                NlMtu           = 62000
                                AutomaticMetric = $false
                            },
                            [PSCustomObject]@{
                                InterfaceAlias  = 'Ethernet 11'
                                AddressFamily   = 23
                                InterfaceMetric = 15
                                NlMtu           = 62000
                                AutomaticMetric = $false
                            }
                        )
                    }
                    'MSFT_NetNeighbor' {
                        @([PSCustomObject]@{
                            InterfaceAlias   = 'Ethernet 11'
                            IPAddress        = '169.254.100.2'
                            LinkLayerAddress = '11-22-33-44-55-66'
                            State            = 2
                        })
                    }
                    'Win32_PnPSignedDriver' { return @() }
                    default { return @() }
                }
            } -ModuleName PC-AI.Drivers
        }

        It "Should return adapter with P2PNetwork role" {
            $result = @(Get-ThunderboltNetworkStatus)
            $result.Count | Should -BeGreaterOrEqual 1
            $result[0].Role | Should -Be 'P2PNetwork'
        }

        It "Should include IPv4 address" {
            $result = @(Get-ThunderboltNetworkStatus)
            $result[0].IPv4Addresses | Should -Contain '169.254.100.1'
        }

        It "Should include neighbor peer candidates" {
            $result = @(Get-ThunderboltNetworkStatus)
            $result[0].NeighborCandidates.Count | Should -BeGreaterOrEqual 1
            $result[0].NeighborCandidates[0].IPAddress | Should -Be '169.254.100.2'
        }

        It "Should include APIPA recommendation for link-local addressing" {
            $result = @(Get-ThunderboltNetworkStatus)
            $result[0].RecommendedActions.Count | Should -BeGreaterOrEqual 1
        }

        It "Should report correct link speed in Gbps" {
            $result = @(Get-ThunderboltNetworkStatus)
            $result[0].LinkSpeedGbps | Should -Be 10.0
        }
    }

    Context "When multiple USB4 P2P adapters are present" {
        It "Should scope downstream CIM filters and batch Win32_PnPSignedDriver into one query" {
            $script:capturedFilters = @{}
            $script:driverQueryCount = 0

            Mock Get-CimInstance {
                param($Namespace, $ClassName, $Filter)
                if (-not $script:capturedFilters.ContainsKey($ClassName)) {
                    $script:capturedFilters[$ClassName] = [System.Collections.Generic.List[string]]::new()
                }
                $script:capturedFilters[$ClassName].Add([string]$Filter)
                switch ($ClassName) {
                    'Win32_NetworkAdapter' {
                        @(
                            [PSCustomObject]@{
                                Name                = 'USB4(TM) P2P Network Adapter'
                                Description         = 'USB4(TM) P2P Network Adapter'
                                NetConnectionID     = 'Ethernet 11'
                                NetEnabled          = $true
                                NetConnectionStatus = 2
                                Speed               = 20000000000
                                MACAddress          = 'AA-BB-CC-DD-EE-01'
                                PNPDeviceID         = 'USB4\VEN_045E&PROT_USB4NET\EDGE_1'
                                Index               = 42
                                InterfaceIndex      = 36
                            },
                            [PSCustomObject]@{
                                Name                = 'USB4(TM) P2P Network Adapter #2'
                                Description         = 'USB4(TM) P2P Network Adapter #2'
                                NetConnectionID     = 'Ethernet 7'
                                NetEnabled          = $true
                                NetConnectionStatus = 2
                                Speed               = 20000000000
                                MACAddress          = 'AA-BB-CC-DD-EE-02'
                                PNPDeviceID         = 'USB4\VEN_045E&PROT_USB4NET\EDGE_2'
                                Index               = 43
                                InterfaceIndex      = 77
                            }
                        )
                    }
                    'Win32_PnPSignedDriver' {
                        $script:driverQueryCount++
                        @(
                            [PSCustomObject]@{ DeviceID = 'USB4\VEN_045E&PROT_USB4NET\EDGE_1'; DriverVersion = '10.0.26100.1000'; DriverProviderName = 'Microsoft' },
                            [PSCustomObject]@{ DeviceID = 'USB4\VEN_045E&PROT_USB4NET\EDGE_2'; DriverVersion = '10.0.26100.2000'; DriverProviderName = 'Microsoft' }
                        )
                    }
                    default { return @() }
                }
            } -ModuleName PC-AI.Drivers

            $result = @(Get-ThunderboltNetworkStatus)
            $result | Should -HaveCount 2
            ($result | Where-Object { $_.InterfaceAlias -eq 'Ethernet 11' }).DriverVersion | Should -Be '10.0.26100.1000'
            ($result | Where-Object { $_.InterfaceAlias -eq 'Ethernet 7' }).DriverVersion | Should -Be '10.0.26100.2000'
            ($result | Where-Object { $_.InterfaceAlias -eq 'Ethernet 11' }).DriverProvider | Should -Be 'Microsoft'
            ($result | Where-Object { $_.InterfaceAlias -eq 'Ethernet 7' }).DriverProvider | Should -Be 'Microsoft'
            $script:driverQueryCount | Should -Be 1
            $script:capturedFilters['Win32_NetworkAdapterConfiguration'][0] | Should -Match 'Index = 42'
            $script:capturedFilters['Win32_NetworkAdapterConfiguration'][0] | Should -Match 'Index = 43'
            $script:capturedFilters['MSFT_NetIPInterface'][0] | Should -Match "InterfaceAlias = 'Ethernet 11'"
            $script:capturedFilters['MSFT_NetIPInterface'][0] | Should -Match "InterfaceAlias = 'Ethernet 7'"
            $script:capturedFilters['MSFT_NetNeighbor'][0] | Should -Match "InterfaceAlias = 'Ethernet 11'"
            $script:capturedFilters['MSFT_NetNeighbor'][0] | Should -Match "InterfaceAlias = 'Ethernet 7'"
            $script:capturedFilters['MSFT_NetAdapterPowerManagementSettingData'][0] | Should -Match "Name = 'Ethernet 11'"
            $script:capturedFilters['MSFT_NetAdapterPowerManagementSettingData'][0] | Should -Match "Name = 'Ethernet 7'"
            $script:capturedFilters['MSFT_NetAdapterAdvancedPropertySettingData'][0] | Should -Match "RegistryKeyword = '\*SelectiveSuspend'"
            $script:capturedFilters['MSFT_NetAdapterAdvancedPropertySettingData'][0] | Should -Match "Name = 'Ethernet 11'"
        }

        It "Should escape apostrophes and backslashes for WMI WQL and never emit doubled quotes" {
            $script:escapeFilters = @{}

            Mock Get-CimInstance {
                param($Namespace, $ClassName, $Filter)
                $script:escapeFilters[$ClassName] = [string]$Filter
                switch ($ClassName) {
                    'Win32_NetworkAdapter' {
                        @([PSCustomObject]@{
                            Name                = 'USB4(TM) P2P Network Adapter'
                            Description         = 'USB4(TM) P2P Network Adapter'
                            NetConnectionID     = "David's USB4"
                            NetEnabled          = $true
                            NetConnectionStatus = 2
                            Speed               = 20000000000
                            MACAddress          = 'AA-BB-CC-DD-EE-09'
                            PNPDeviceID         = "USB4\VEN_045E\EDGE'1"
                            Index               = 51
                            InterfaceIndex      = 51
                        })
                    }
                    default { return @() }
                }
            } -ModuleName PC-AI.Drivers

            Mock New-ThunderboltPnpCimReader { $null } -ModuleName PC-AI.Drivers

            $result = @(Get-ThunderboltNetworkStatus)
            $result | Should -HaveCount 1
            $script:escapeFilters['MSFT_NetIPInterface'] | Should -Be "InterfaceAlias = 'David\'s USB4'"
            $script:escapeFilters['MSFT_NetNeighbor'] | Should -Be "InterfaceAlias = 'David\'s USB4'"
            $script:escapeFilters['MSFT_NetAdapterPowerManagementSettingData'] | Should -Be "Name = 'David\'s USB4'"
            $script:escapeFilters['MSFT_NetAdapterAdvancedPropertySettingData'] | Should -Be "(Name = 'David\'s USB4') AND RegistryKeyword = '*SelectiveSuspend'"
            $script:escapeFilters['Win32_PnPSignedDriver'] | Should -Be "DeviceID = 'USB4\\VEN_045E\\EDGE\'1'"
            foreach ($k in @('MSFT_NetIPInterface', 'MSFT_NetNeighbor', 'MSFT_NetAdapterPowerManagementSettingData', 'MSFT_NetAdapterAdvancedPropertySettingData', 'Win32_PnPSignedDriver')) {
                $script:escapeFilters[$k] | Should -Not -Match "''"
            }
        }

        It "Should retry unfiltered when a filtered CIM query throws" {
            Mock Get-CimInstance {
                param($Namespace, $ClassName, $Filter)
                if ($ClassName -eq 'Win32_NetworkAdapter') {
                    return @([PSCustomObject]@{
                        Name                = 'USB4(TM) P2P Network Adapter'
                        Description         = 'USB4(TM) P2P Network Adapter'
                        NetConnectionID     = 'Ethernet 21'
                        NetEnabled          = $true
                        NetConnectionStatus = 2
                        Speed               = 20000000000
                        MACAddress          = 'AA-BB-CC-DD-EE-21'
                        PNPDeviceID         = 'USB4\VEN_045E\EDGE_21'
                        Index               = 21
                        InterfaceIndex      = 21
                    })
                }
                if ($ClassName -eq 'MSFT_NetIPInterface' -and -not [string]::IsNullOrWhiteSpace($Filter)) {
                    throw 'Simulated WBEM_E_INVALID_QUERY'
                }
                if ($ClassName -eq 'MSFT_NetIPInterface') {
                    return @([PSCustomObject]@{ InterfaceAlias = 'Ethernet 21'; AddressFamily = 2; InterfaceMetric = 5; NlMtu = 62000; AutomaticMetric = $false })
                }
                if ($ClassName -eq 'MSFT_NetNeighbor' -and -not [string]::IsNullOrWhiteSpace($Filter)) {
                    throw 'Simulated WBEM_E_INVALID_QUERY'
                }
                if ($ClassName -eq 'MSFT_NetNeighbor') {
                    return @([PSCustomObject]@{ InterfaceAlias = 'Ethernet 21'; IPAddress = '172.31.251.242'; LinkLayerAddress = '10-C5-05-C4-3A-54'; State = 5 })
                }
                return @()
            } -ModuleName PC-AI.Drivers

            Mock New-ThunderboltPnpCimReader { $null } -ModuleName PC-AI.Drivers

            $result = @(Get-ThunderboltNetworkStatus)
            $result | Should -HaveCount 1
            $result[0].IPv4Metric | Should -Be 5
            $result[0].IPv4Mtu | Should -Be 62000
            $result[0].NeighborCandidates | Should -HaveCount 1
            $result[0].NeighborCandidates[0].IPAddress | Should -Be '172.31.251.242'
        }

        It "Should walk PnP ancestry, cache PID_5781 dock queries, and dispose the reader once" {
            $script:dockCalls = 0
            $script:disposeCalls = 0

            Mock Get-CimInstance {
                param($Namespace, $ClassName)
                if ($ClassName -eq 'Win32_NetworkAdapter') {
                    return @(
                        [PSCustomObject]@{
                            Name                = 'USB4(TM) P2P Network Adapter'
                            Description         = 'USB4(TM) P2P Network Adapter'
                            NetConnectionID     = 'Ethernet 7'
                            NetEnabled          = $true
                            NetConnectionStatus = 2
                            Speed               = 20000000000
                            MACAddress          = '44-AA-F5-EE-83-F8'
                            PNPDeviceID         = 'USB4\VEN_045E&PROT_USB4NET\LEAF_A'
                            Index               = 70
                            InterfaceIndex      = 77
                        },
                        [PSCustomObject]@{
                            Name                = 'USB4(TM) P2P Network Adapter #2'
                            Description         = 'USB4(TM) P2P Network Adapter #2'
                            NetConnectionID     = 'Ethernet 8'
                            NetEnabled          = $true
                            NetConnectionStatus = 2
                            Speed               = 20000000000
                            MACAddress          = '44-AA-F5-EE-83-F9'
                            PNPDeviceID         = 'USB4\VEN_045E&PROT_USB4NET\LEAF_B'
                            Index               = 71
                            InterfaceIndex      = 78
                        }
                    )
                }
                return @()
            } -ModuleName PC-AI.Drivers

            Mock New-ThunderboltPnpCimReader {
                @{
                    GetParent        = {
                        param([string]$DeviceId)
                        switch ($DeviceId) {
                            'USB4\VEN_045E&PROT_USB4NET\LEAF_A' { 'USB4\ROOT_DEVICE_ROUTER\PID_5781_ROOT' }
                            'USB4\VEN_045E&PROT_USB4NET\LEAF_B' { 'USB4\ROOT_DEVICE_ROUTER\PID_5781_ROOT' }
                            'USB4\ROOT_DEVICE_ROUTER\PID_5781_ROOT' { 'PCI\VEN_8086&USB4_HOST\0' }
                            default { $null }
                        }
                    }
                    GetDockDeviceIds = {
                        $script:dockCalls++
                        @('USB4\VID_2188&PID_0747\HUB1')
                    }
                    Dispose          = {
                        $script:disposeCalls++
                    }
                }
            } -ModuleName PC-AI.Drivers

            $result = @(Get-ThunderboltNetworkStatus)
            $result | Should -HaveCount 2
            foreach ($row in $result) {
                $row.RootRouterId | Should -Be 'USB4\ROOT_DEVICE_ROUTER\PID_5781_ROOT'
                $row.PciHostRouterId | Should -Be 'PCI\VEN_8086&USB4_HOST\0'
                $row.IntermediateDockRouters | Should -Contain 'USB4\VID_2188&PID_0747\HUB1'
                $row.TopologyPathClass | Should -Be 'single_hub_chain'
            }
            $script:dockCalls | Should -Be 1
            $script:disposeCalls | Should -Be 1
        }
    }
}

# ─── Get-NetworkDiscoverySnapshot ────────────────────────────────────────────

Describe "Get-NetworkDiscoverySnapshot" -Tag 'Unit', 'Drivers', 'Thunderbolt', 'Portable' {
    Context "Function interface" {
        It "Should be exported from the module" {
            Get-Command Get-NetworkDiscoverySnapshot -Module PC-AI.Drivers | Should -Not -BeNullOrEmpty
        }

        It "Should accept ComputerName and IncludeRawCommands parameters" {
            $cmd = Get-Command Get-NetworkDiscoverySnapshot -Module PC-AI.Drivers
            $cmd.Parameters.Keys | Should -Contain 'ComputerName'
            $cmd.Parameters.Keys | Should -Contain 'IncludeRawCommands'
        }
    }

    Context "With mocked CIM data" {
        BeforeAll {
            Mock Get-CimInstance {
                param($Namespace, $ClassName)
                switch ($ClassName) {
                    'Win32_NetworkAdapter' {
                        @([PSCustomObject]@{
                            Name              = 'Ethernet Adapter'
                            Description       = 'Intel Ethernet'
                            NetConnectionID   = 'Ethernet'
                            NetEnabled        = $true
                            NetConnectionStatus = 2
                            PhysicalAdapter   = $true
                            MACAddress        = 'AA-BB-CC-DD-EE-FF'
                            PNPDeviceID       = 'PCI\VEN_8086&DEV_15F3'
                            Index             = 1
                            Speed             = 1000000000
                        })
                    }
                    'Win32_NetworkAdapterConfiguration' {
                        @([PSCustomObject]@{
                            Index                = 1
                            IPAddress            = @('192.168.1.100')
                            DefaultIPGateway     = @('192.0.2.3')
                            DNSServerSearchOrder = @('8.8.8.8')
                            DHCPEnabled          = $true
                            DHCPServer           = '192.0.2.3'
                        })
                    }
                    'MSFT_NetIPInterface' {
                        @(
                            [PSCustomObject]@{
                                InterfaceAlias  = 'Ethernet'
                                AddressFamily   = 2
                                InterfaceMetric = 25
                                NlMtu           = 1500
                                AutomaticMetric = $true
                            }
                        )
                    }
                    'MSFT_NetNeighbor' { return @() }
                    'Win32_IP4RouteTable' { return @() }
                    default { return @() }
                }
            } -ModuleName PC-AI.Drivers
        }

        It "Should return a snapshot object with adapters" {
            $result = Get-NetworkDiscoverySnapshot
            $result | Should -Not -BeNullOrEmpty
            $result.PSObject.Properties.Name | Should -Contain 'Adapters'
        }
    }

    # A disabled adapter (seen live: Cisco AnyConnect) has no MSFT_NetIPInterface
    # or MSFT_NetNeighbor rows, and a physical adapter can lack NetConnectionID.
    # @($table[$missingKey]) is a one-element array holding $null, so under
    # StrictMode the AddressFamily filter threw and NeighborCount reported 1;
    # a $null key threw "the array index evaluated to null" outright.
    Context "With adapters that have no IP interface, neighbors, or alias" {
        BeforeAll {
            Mock Get-CimInstance {
                param($Namespace, $ClassName)
                switch ($ClassName) {
                    'Win32_NetworkAdapter' {
                        @(
                            [PSCustomObject]@{
                                Name = 'Ethernet Adapter'; Description = 'Intel Ethernet'
                                NetConnectionID = 'Ethernet'; NetEnabled = $true
                                PhysicalAdapter = $true; MACAddress = 'AA-BB-CC-DD-EE-FF'
                                PNPDeviceID = 'PCI\VEN_8086&DEV_15F3'; Index = 1; Speed = 1000000000
                            },
                            [PSCustomObject]@{
                                Name = 'VPN Miniport'; Description = 'Disabled VPN adapter'
                                NetConnectionID = 'Ethernet 13'; NetEnabled = $false
                                PhysicalAdapter = $true; MACAddress = $null
                                PNPDeviceID = 'ROOT\NET\0000'; Index = 2; Speed = $null
                            },
                            [PSCustomObject]@{
                                Name = 'Unnamed NIC'; Description = 'Physical adapter without alias'
                                NetConnectionID = $null; NetEnabled = $false
                                PhysicalAdapter = $true; MACAddress = $null
                                PNPDeviceID = 'PCI\VEN_10EC&DEV_8168'; Index = 3; Speed = $null
                            }
                        )
                    }
                    'Win32_NetworkAdapterConfiguration' {
                        # Windows keeps a configuration row for every adapter index,
                        # including disabled ones, with the address fields empty.
                        @(
                            [PSCustomObject]@{
                                Index = 1; IPAddress = @('192.168.1.100'); DefaultIPGateway = @('192.0.2.3')
                                DNSServerSearchOrder = @('8.8.8.8'); DHCPEnabled = $true; DHCPServer = '192.0.2.3'
                            },
                            [PSCustomObject]@{
                                Index = 2; IPAddress = $null; DefaultIPGateway = $null
                                DNSServerSearchOrder = $null; DHCPEnabled = $true; DHCPServer = $null
                            },
                            [PSCustomObject]@{
                                Index = 3; IPAddress = $null; DefaultIPGateway = $null
                                DNSServerSearchOrder = $null; DHCPEnabled = $true; DHCPServer = $null
                            }
                        )
                    }
                    'MSFT_NetIPInterface' {
                        @([PSCustomObject]@{
                            InterfaceAlias = 'Ethernet'; AddressFamily = 2; InterfaceMetric = 25; NlMtu = 1500
                        })
                    }
                    'MSFT_NetNeighbor' {
                        @([PSCustomObject]@{
                            InterfaceAlias = 'Ethernet'; IPAddress = '192.0.2.3'
                            LinkLayerAddress = '11-22-33-44-55-66'; State = 'Reachable'
                        })
                    }
                    default { return @() }
                }
            } -ModuleName PC-AI.Drivers
        }

        It "Should complete without errors" {
            # Called directly, not inside a Should -Not -Throw block: that block is
            # a child scope, so -ErrorVariable would never reach this $errs. A throw
            # still fails the test.
            $script:snapshot = Get-NetworkDiscoverySnapshot -ErrorVariable errs
            $errs.Count | Should -Be 0
            $script:snapshot.AdapterCount | Should -Be 3
        }

        It "Should report zero neighbors and null metrics for an adapter with no IP interface" {
            $vpn = $script:snapshot.Adapters | Where-Object Name -eq 'VPN Miniport'
            $vpn.NeighborCount | Should -Be 0
            $vpn.IPv4Metric | Should -BeNullOrEmpty
            $vpn.IPv4Mtu | Should -BeNullOrEmpty
        }

        It "Should still report the healthy adapter's interface and neighbor data" {
            $eth = $script:snapshot.Adapters | Where-Object Name -eq 'Ethernet Adapter'
            $eth.IPv4Metric | Should -Be 25
            $eth.IPv4Mtu | Should -Be 1500
            $eth.NeighborCount | Should -Be 1
        }
    }

    Context "Multicast neighbor filtering" {
        It "Filters 230.x-239.x multicast neighbor addresses such as SSDP 239.255.255.250" {
            Mock Get-CimInstance {
                param($ClassName, $Namespace)
                switch ($ClassName) {
                    'Win32_NetworkAdapter' {
                        @([PSCustomObject]@{
                            Index = 1; Name = 'Ethernet Adapter'; NetConnectionID = 'Ethernet'
                            Description = 'Ethernet'; PhysicalAdapter = $true; NetEnabled = $true
                            MACAddress = '00-11-22-33-44-55'; Speed = 1000000000; PNPDeviceID = 'PCI\VEN_1'
                        })
                    }
                    'Win32_NetworkAdapterConfiguration' {
                        @([PSCustomObject]@{
                            Index = 1; IPAddress = @('192.0.2.2'); DefaultIPGateway = $null
                            DNSServerSearchOrder = $null; DHCPEnabled = $true; DHCPServer = $null
                        })
                    }
                    'MSFT_NetIPInterface' {
                        @([PSCustomObject]@{ InterfaceAlias = 'Ethernet'; AddressFamily = 2; InterfaceMetric = 25; NlMtu = 1500 })
                    }
                    'MSFT_NetNeighbor' {
                        @(
                            [PSCustomObject]@{ InterfaceAlias = 'Ethernet'; IPAddress = '192.0.2.3'; LinkLayerAddress = '11-22-33-44-55-66'; State = 'Reachable' },
                            [PSCustomObject]@{ InterfaceAlias = 'Ethernet'; IPAddress = '239.255.255.250'; LinkLayerAddress = '01-00-5E-7F-FF-FA'; State = 'Permanent' },
                            [PSCustomObject]@{ InterfaceAlias = 'Ethernet'; IPAddress = '224.0.0.251'; LinkLayerAddress = '01-00-5E-00-00-FB'; State = 'Permanent' }
                        )
                    }
                    default { return @() }
                }
            } -ModuleName PC-AI.Drivers

            $snap = Get-NetworkDiscoverySnapshot
            $eth = $snap.Adapters | Where-Object Name -eq 'Ethernet Adapter'
            $eth.NeighborCount | Should -Be 1
        }
    }
}

# ─── Find-ThunderboltPeer ────────────────────────────────────────────────────

Describe "Find-ThunderboltPeer" -Tag 'Unit', 'Drivers', 'Thunderbolt', 'Portable' {
    # Protects: default name discovery stays on the current fleet.
    # Detects: a retired or unverified host returning to automatic DNS and TCP probes.
    # Needs: the imported Drivers module. Reads the parameter default without probing the network.
    # Breadcrumb: Modules/PC-AI.Drivers/Public/Find-ThunderboltPeer.ps1.
    It 'defaults to current fleet names and the verified Super NUC alias' {
        $parameter = (Get-Command Find-ThunderboltPeer).ScriptBlock.Ast.Find({
            param($node)
            $node -is [Management.Automation.Language.ParameterAst] -and
                $node.Name.VariablePath.UserPath -eq 'ComputerNameCandidates'
        }, $true)
        $names = @($parameter.DefaultValue.FindAll({
            param($node)
            $node -is [Management.Automation.Language.StringConstantExpressionAst]
        }, $true) | ForEach-Object Value)
        $expected = @('dtm-p1gen9', 'dtm-p1gen7', 'dtm-carbon-two', 'dtm-super-nuc',
            'dtm-supernuc', 'dtm-work', 'dtm-work-mobo', 'minisforum')
        ($names | Sort-Object) -join ',' | Should -Be (($expected | Sort-Object) -join ',')
    }

    Context 'Standalone discovery tool' {
        BeforeAll {
            function Invoke-FixtureDiscoveryTool {
                param([hashtable]$Parameters = @{})

                # The script imports the module before calling discovery. Override those two
                # commands in this scope so the real wrapper runs without opening sockets.
                function Import-Module { param([string]$Name, [switch]$Force) }
                function Find-ThunderboltPeer {
                    param(
                        [string[]]$ComputerNameCandidates = @('module-default.invalid'),
                        [int]$WinRmPort,
                        [int]$TcpTimeoutMs,
                        [switch]$IncludeRaw
                    )
                    [pscustomobject]@{ Candidates = @($ComputerNameCandidates) }
                }
                & (Join-Path $PSScriptRoot '../../Tools/Find-ThunderboltPeer.ps1') @Parameters
            }
        }

        # Protects: the standalone tool uses the same candidate policy as the module.
        # Detects: a stale wrapper default overriding the module when the caller omits candidates.
        # Needs: the standalone script and a local fake discovery command.
        # Breadcrumb: Tools/Find-ThunderboltPeer.ps1.
        It 'uses the module default when the caller omits candidates' {
            $result = Invoke-FixtureDiscoveryTool
            $result.Candidates | Should -Be 'module-default.invalid'
        }

        # Protects: explicit discovery targets, including neighbour-only discovery with an empty list.
        # Detects: the wrapper dropping or replacing a caller-supplied candidate list.
        # Needs: the standalone script and a local fake discovery command.
        # Breadcrumb: Tools/Find-ThunderboltPeer.ps1.
        It 'forwards explicit candidate lists including the empty list' {
            (Invoke-FixtureDiscoveryTool @{ ComputerNameCandidates = @('custom-peer.invalid') }).Candidates |
                Should -Be 'custom-peer.invalid'
            (Invoke-FixtureDiscoveryTool @{ ComputerNameCandidates = @() }).Candidates | Should -HaveCount 0
        }
    }

    Context "Function exists and has expected parameters" {
        It "Should be exported from the module" {
            Get-Command Find-ThunderboltPeer -Module PC-AI.Drivers | Should -Not -BeNullOrEmpty
        }

        It "Should accept ComputerNameCandidates and SshPort parameters" {
            $cmd = Get-Command Find-ThunderboltPeer -Module PC-AI.Drivers
            $cmd.Parameters.Keys | Should -Contain 'ComputerNameCandidates'
            $cmd.Parameters.Keys | Should -Contain 'SshPort'
        }

        It "Should accept TcpTimeoutMs with range validation" {
            $cmd = Get-Command Find-ThunderboltPeer -Module PC-AI.Drivers
            $cmd.Parameters.Keys | Should -Contain 'TcpTimeoutMs'
        }
    }

    Context "When Win32_NetworkAdapter.Index differs from TCP/IP InterfaceIndex" {
        BeforeAll {
            Mock Get-CimInstance {
                param($Namespace, $ClassName)
                switch ($ClassName) {
                    'Win32_NetworkAdapter' {
                        @([PSCustomObject]@{
                            Name           = 'USB4(TM) P2P Network Adapter #4'
                            Description    = 'USB4(TM) P2P Network Adapter #4'
                            NetConnectionID = 'Ethernet 18'
                            NetEnabled     = $true
                            MACAddress     = '00-00-5E-00-53-05'
                            Speed          = 20000000000
                            Index          = 28
                            InterfaceIndex = 95
                            PNPDeviceID    = 'USB4\VEN_045E&DEV_0000083F&PROT_USB4NET\4&6E3A7BC&2&0'
                        })
                    }
                    'Win32_PnPEntity' {
                        @([PSCustomObject]@{
                            Name        = 'USB4(TM) Host Router (Microsoft)'
                            PNPDeviceID = 'PCI\VEN_8086&DEV_7EC2\0000'
                            Status      = 'OK'
                        })
                    }
                    'MSFT_NetIPAddress' {
                        @([PSCustomObject]@{
                            InterfaceIndex = 95
                            InterfaceAlias = 'Ethernet 18'
                            AddressFamily  = 2
                            IPAddress      = '169.254.100.1'
                            PrefixLength   = 16
                        })
                    }
                    'MSFT_NetNeighbor' {
                        @([PSCustomObject]@{
                            InterfaceIndex   = 95
                            InterfaceAlias   = 'Ethernet 18'
                            IPAddress        = '169.254.100.2'
                            LinkLayerAddress = '00-00-5E-00-53-04'
                            State            = 'Reachable'
                        })
                    }
                    'MSFT_NetRoute' {
                        @(
                            [PSCustomObject]@{
                                InterfaceIndex    = 15
                                DestinationPrefix = '169.254.0.0/16'
                                RouteMetric       = 256
                            },
                            [PSCustomObject]@{
                                InterfaceIndex    = 95
                                DestinationPrefix = '169.254.0.0/16'
                                RouteMetric       = 256
                            }
                        )
                    }
                    'MSFT_NetIPInterface' {
                        @(
                            [PSCustomObject]@{
                                InterfaceIndex  = 15
                                InterfaceAlias  = 'vEthernet (WSL)'
                                AddressFamily   = 2
                                InterfaceMetric = 15
                            },
                            [PSCustomObject]@{
                                InterfaceIndex  = 95
                                InterfaceAlias  = 'Ethernet 18'
                                AddressFamily   = 2
                                InterfaceMetric = 15
                            }
                        )
                    }
                    default { return @() }
                }
            } -ModuleName PC-AI.Drivers
        }

        It "Should use InterfaceIndex (95) instead of WMI Index (28) to match addresses and neighbors" {
            $res = Find-ThunderboltPeer -ComputerNameCandidates @() -TcpTimeoutMs 250
            $res.AdapterCount | Should -Be 1
            $res.Adapters[0].ifIndex | Should -Be 95
            $res.Adapters[0].WmiIndex | Should -Be 28
            $res.LocalAddresses.Count | Should -Be 1
            $res.LocalAddresses[0].IPAddress | Should -Be '169.254.100.1'
            $res.Neighbors.Count | Should -Be 1
            $res.Neighbors[0].IPAddress | Should -Be '169.254.100.2'
            $res.Usb4Topology.Count | Should -Be 1
            $res.Usb4Topology[0].Role | Should -Be 'HostRouter'
        }

        It "Should detect competing 169.254.0.0/16 APIPA route conflicts on virtual adapters with lower ifIndex" {
            $res = Find-ThunderboltPeer -ComputerNameCandidates @() -TcpTimeoutMs 250
            $res.ApipaRouteConflicts.Count | Should -Be 1
            $res.ApipaRouteConflicts[0].ConflictingInterfaceAlias | Should -Be 'vEthernet (WSL)'
            $res.ApipaRouteConflicts[0].ConflictingInterfaceIndex | Should -Be 15
        }

        It "Skips redundant TCP probes for unresolved hostname candidates within one shared DNS deadline" {
            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            $res = Find-ThunderboltPeer -ComputerNameCandidates @('nonexistent-1.invalid', 'nonexistent-2.invalid') -TcpTimeoutMs 1500
            $sw.Stop()
            $hostRes = @($res.NameResolution | Where-Object { $_.Target -like '*.invalid' })
            $hostRes.Count | Should -Be 2
            foreach ($nr in $hostRes) {
                $nr.Resolved | Should -BeFalse
            }
            $hostCands = @($res.WinRmCandidates | Where-Object { $_.Target -like '*.invalid' })
            $hostCands.Count | Should -Be 2
            foreach ($cand in $hostCands) {
                $cand.TcpReachable | Should -BeFalse
                $cand.SshReachable | Should -BeFalse
                $cand.SmbReachable | Should -BeFalse
                $cand.ThunderboltShareChannel | Should -BeFalse
            }
            # Sequential DNS (2 x 1500ms) + TCP (4 x 1500ms) would exceed 6s; shared deadline + skip must stay well under.
            $sw.ElapsedMilliseconds | Should -BeLessThan 4000
        }

        It "Probes IPv6 loopback literals and dual-stack hostnames across all resolved addresses" {
            $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::IPv6Loopback, 0)
            $listener.Start()
            $ephemeralPort = ([System.Net.IPEndPoint]$listener.LocalEndpoint).Port
            try {
                $resV6 = Find-ThunderboltPeer -ComputerNameCandidates @('::1') -WinRmPort $ephemeralPort -TcpTimeoutMs 500
                ($resV6.NameResolution | Where-Object Target -eq '::1').Resolved | Should -BeTrue
                ($resV6.WinRmCandidates | Where-Object Target -eq '::1').TcpReachable | Should -BeTrue

                $resDual = Find-ThunderboltPeer -ComputerNameCandidates @('localhost') -WinRmPort $ephemeralPort -TcpTimeoutMs 500
                ($resDual.NameResolution | Where-Object Target -eq 'localhost').Resolved | Should -BeTrue
                ($resDual.WinRmCandidates | Where-Object Target -eq 'localhost').TcpReachable | Should -BeTrue
            }
            finally {
                $listener.Stop()
            }
        }
    }
}

# ─── Connect-ThunderboltPeer ─────────────────────────────────────────────────

Describe "Connect-ThunderboltPeer" -Tag 'Unit', 'Drivers', 'Thunderbolt', 'Portable' {
    Context "Function interface" {
        It "Should be exported from the module" {
            Get-Command Connect-ThunderboltPeer -Module PC-AI.Drivers | Should -Not -BeNullOrEmpty
        }

        It "Should accept ComputerName, Address, and Protocol parameters" {
            $cmd = Get-Command Connect-ThunderboltPeer -Module PC-AI.Drivers
            $cmd.Parameters.Keys | Should -Contain 'ComputerName'
            $cmd.Parameters.Keys | Should -Contain 'Address'
            $cmd.Parameters.Keys | Should -Contain 'Protocol'
            $cmd.Parameters.Keys | Should -Contain 'SshUser'
            $cmd.Parameters.Keys | Should -Contain 'SshCommand'
        }
    }
}

# ─── Set-ThunderboltNetworkOptimization ──────────────────────────────────────

Describe "Set-ThunderboltNetworkOptimization" -Tag 'Unit', 'Drivers', 'Thunderbolt', 'Portable' {
    Context "Function interface" {
        It "Should be exported from the module" {
            Get-Command Set-ThunderboltNetworkOptimization -Module PC-AI.Drivers | Should -Not -BeNullOrEmpty
        }

        It "Should accept InterfaceAlias parameter" {
            $cmd = Get-Command Set-ThunderboltNetworkOptimization -Module PC-AI.Drivers
            $cmd.Parameters.Keys | Should -Contain 'InterfaceAlias'
        }

        It "Should support WhatIf" {
            $cmd = Get-Command Set-ThunderboltNetworkOptimization -Module PC-AI.Drivers
            $cmd.Parameters.Keys | Should -Contain 'WhatIf'
        }
    }
}

# ─── Get-ThunderboltPeerIdentity ─────────────────────────────────────────────

Describe "Get-ThunderboltPeerIdentity" -Tag 'Unit', 'Drivers', 'Thunderbolt', 'Fast', 'Portable' {
    It "Should resolve canonical identity and short aliases for known fleet hosts (including dtm-supernuc alias)" {
        $carbon = Get-ThunderboltPeerIdentity -ComputerName 'dtm-carbon-two'
        $nuc    = Get-ThunderboltPeerIdentity -ComputerName 'dtm-supernuc'
        $carbon.ComputerName | Should -BeExactly 'dtm-carbon-two'
        $carbon.IsKnownFleetPeer | Should -BeTrue
        $carbon.PrimaryUla | Should -BeExactly 'fd00:db8:1::c2'
        $carbon.TbHostAlias | Should -BeExactly 'dtm-carbon-two-tb'

        $nuc.ComputerName | Should -BeExactly 'dtm-super-nuc'
        $nuc.IsKnownFleetPeer | Should -BeTrue
        $nuc.PrimaryUla | Should -BeExactly 'fd00:db8:1::50'
        $nuc.TbHostAlias | Should -BeExactly 'dtm-super-nuc-tb'
    }

    It "Should derive deterministic non-colliding IPv6 Link-Local and ULA addresses for arbitrary unknown hosts without registry entries" {
        $missingReg = Join-Path $TestDrive 'nonexistent-peers.json'
        $hostA = Get-ThunderboltPeerIdentity -ComputerName 'dtm-future-blade-01' -RegistryPath $missingReg
        $hostB = Get-ThunderboltPeerIdentity -ComputerName 'guest-thunderbolt-pc' -RegistryPath $missingReg

        $hostA.IsKnownFleetPeer | Should -BeFalse
        $hostA.DeterministicLinkLocal | Should -Match '^fe80::d700:[0-9a-f]{4}:[0-9a-f]{4}:[0-9a-f]{4}$'
        $hostA.DeterministicUla | Should -Match '^fd00:[0-9a-f]{1,4}:[0-9a-f]{1,4}:d700::[0-9a-f]{4}:[0-9a-f]{4}:[0-9a-f]{4}$'
        ([ipaddress]::Parse($hostA.DeterministicLinkLocal)).AddressFamily | Should -Be ([System.Net.Sockets.AddressFamily]::InterNetworkV6)
        ([ipaddress]::Parse($hostA.DeterministicUla)).AddressFamily | Should -Be ([System.Net.Sockets.AddressFamily]::InterNetworkV6)
        $hostA.DeterministicUla | Should -Not -Be $hostB.DeterministicUla
        $hostA.DeterministicLinkLocal | Should -Not -Be $hostB.DeterministicLinkLocal
    }

    It "Should compute commutative pairwise /30 IPv4 subnets for dtm-carbon-two and dtm-super-nuc and disjoint /30 subnets when attaching a 3rd peer" {
        $carbonToNuc = Get-ThunderboltPeerIdentity -ComputerName 'dtm-carbon-two' -PeerComputerName 'dtm-super-nuc'
        $nucToCarbon = Get-ThunderboltPeerIdentity -ComputerName 'dtm-super-nuc' -PeerComputerName 'dtm-carbon-two'

        $carbonToNuc.PairwiseIPv4.SubnetPrefix | Should -BeExactly $nucToCarbon.PairwiseIPv4.SubnetPrefix
        $carbonToNuc.PairwiseIPv4.LocalIPv4Address | Should -BeExactly $nucToCarbon.PairwiseIPv4.PeerIPv4Address
        $carbonToNuc.PairwiseIPv4.PeerIPv4Address | Should -BeExactly $nucToCarbon.PairwiseIPv4.LocalIPv4Address

        # Attaching a 3rd machine (dtm-carbon-two) to dtm-p1gen7 while dtm-p1gen9 is also connected
        $p1gen7ToP1gen9  = Get-ThunderboltPeerIdentity -ComputerName 'dtm-p1gen7' -PeerComputerName 'dtm-p1gen9'
        $p1gen7ToCarbon2 = Get-ThunderboltPeerIdentity -ComputerName 'dtm-p1gen7' -PeerComputerName 'dtm-carbon-two'
        $p1gen7ToP1gen9.PairwiseIPv4.SubnetPrefix | Should -Not -Be $p1gen7ToCarbon2.PairwiseIPv4.SubnetPrefix
    }
}

# ─── Register-ThunderboltPeer ────────────────────────────────────────────────

Describe "Register-ThunderboltPeer" -Tag 'Unit', 'Drivers', 'Thunderbolt', 'Fast', 'Portable' {
    # Protects: default deterministic link-local discovery stays on current fleet peers.
    # Detects: automatic registration probing a departed peer even after removal from the registry.
    # Needs: the imported Drivers module. Reads the fallback loop without applying changes or opening sockets.
    # Breadcrumb: Modules/PC-AI.Drivers/Public/Register-ThunderboltPeer.ps1.
    It 'uses current names as fallback peers when building link-local probes' {
        $fallback = (Get-Command Register-ThunderboltPeer).ScriptBlock.Ast.Find({
            param($node)
            $node -is [Management.Automation.Language.ForEachStatementAst] -and
                $node.Variable.VariablePath.UserPath -eq 'defaultPeer'
        }, $true)
        $names = @($fallback.Condition.FindAll({
            param($node)
            $node -is [Management.Automation.Language.StringConstantExpressionAst]
        }, $true) | ForEach-Object Value)
        $expected = @('dtm-p1gen7', 'dtm-p1gen9', 'dtm-carbon-two', 'dtm-super-nuc',
            'dtm-work', 'dtm-work-mobo', 'minisforum')
        ($names | Sort-Object) -join ',' | Should -Be (($expected | Sort-Object) -join ',')
    }

    # Protects: separation of legacy discovery from authenticated inbound policy.
    # Detects: direct automatic firewall provisioning and the retired broad rule even when moved to a helper.
    # Needs: PowerShell and the imported Drivers module. No live network provider.
    # Breadcrumb: Modules/PC-AI.Drivers/Public/Register-ThunderboltPeer.ps1.
    It 'does not provision firewall rules during legacy USB4 registration' {
        $commands = (Get-Command Register-ThunderboltPeer).ScriptBlock.Ast.FindAll({
            param($node)
            $node -is [Management.Automation.Language.CommandAst] -and
                $node.GetCommandName() -match '(^|\\)New-NetFirewallRule$'
        }, $true)
        $commands.Count | Should -Be 0
        $moduleRoot = (Get-Module PC-AI.Drivers -ErrorAction Stop).ModuleBase
        $legacyReferences = @(Get-ChildItem -LiteralPath $moduleRoot -Recurse -File -Include '*.ps1', '*.psm1', '*.psd1' |
                Select-String -Pattern 'PC-AI-USB4-P2P-Allow' -SimpleMatch)
        $legacyReferences.Count | Should -Be 0
    }

    Context "When multiple USB4 P2P adapters are active simultaneously on one host" {
        BeforeAll {
            Mock Get-ThunderboltNetworkStatus {
                @(
                    [PSCustomObject]@{
                        InterfaceAlias     = 'Ethernet 18'
                        InterfaceIndex     = 95
                        Name               = 'USB4(TM) P2P Network Adapter #4'
                        Description        = 'USB4(TM) P2P Network Adapter #4'
                        Role               = 'P2PNetwork'
                        NetEnabled         = $true
                        LinkSpeedGbps      = 20.0
                        MacAddress         = '00-00-5E-00-53-05'
                        IPv4Addresses      = @('203.0.113.1')
                        IPv6Addresses      = @('fe80::5e:53:4')
                        NeighborCandidates = @()
                        RecommendedActions = @()
                    },
                    [PSCustomObject]@{
                        InterfaceAlias     = 'Ethernet 19'
                        InterfaceIndex     = 96
                        Name               = 'USB4(TM) P2P Network Adapter #5'
                        Description        = 'USB4(TM) P2P Network Adapter #5'
                        Role               = 'P2PNetwork'
                        NetEnabled         = $true
                        LinkSpeedGbps      = 40.0
                        MacAddress         = '00-00-5E-00-53-47'
                        IPv4Addresses      = @('169.254.88.10')
                        IPv6Addresses      = @('fe80::364d:a1ff:fec4:c423')
                        NeighborCandidates = @()
                        RecommendedActions = @()
                    }
                )
            } -ModuleName PC-AI.Drivers
            # The address-plane check reads the host's routing table; a unit test must not depend on it.
            Mock Get-PcaiLiveRoutingTable { [pscustomobject]@{ Routes = @(); Interfaces = @(); Error = $null } } -ModuleName PC-AI.Drivers
        }

        It "Should plan all active USB4 P2P adapters simultaneously without throwing a single-adapter error" {
            $plan = Register-ThunderboltPeer -ComputerName 'dtm-p1gen7' -UpdateHostsFile -EnableSmbDirect
            $plan.Applied | Should -BeFalse
            $plan.AdapterCount | Should -Be 2
            $plan.AdapterPlans.Count | Should -Be 2
            $plan.AdapterPlans[0].InterfaceIndex | Should -Be 95
            $plan.AdapterPlans[1].InterfaceIndex | Should -Be 96
            ($plan.PlannedActions | Where-Object Step -eq 'BindLocalUlaIPv6').Count | Should -BeGreaterOrEqual 2
        }
    }

    Context "When -InterfaceAlias selects one of two USB4 adapters" {
        # Protects: routes on every USB4 adapter of the host are the fabric's own, not only the selected one's.
        # Detects: the address-plane check taking its owned-adapter list from the alias-filtered inventory, so the
        # configured sibling adapter's pairwise route reads as a foreign overlap and refuses registration. The same
        # route on a non-USB4 interface is the positive control: it must still refuse.
        # Needs: a temporary registry (PCAI_TB_REGISTRY) and mocks for the adapter inventory and routing table.
        # Breadcrumb: Modules/PC-AI.Drivers/Public/Register-ThunderboltPeer.ps1 ($ownedAdapters).
        BeforeAll {
            $script:AliasRegistry = Join-Path $TestDrive 'peers-alias.json'
            @{ schemaVersion = 1; ulaPrefix = 'fd3c:9a1e:77b4'; pairwiseIpv4Pool = '198.51.100.0/24' } |
                ConvertTo-Json | Set-Content -LiteralPath $script:AliasRegistry -Encoding UTF8
            $script:PreviousRegistryEnv = $env:PCAI_TB_REGISTRY
            $env:PCAI_TB_REGISTRY = $script:AliasRegistry
            Mock Get-ThunderboltNetworkStatus {
                param([string[]]$InterfaceAlias)
                $all = @(
                    [PSCustomObject]@{ InterfaceAlias = 'Ethernet 18'; InterfaceIndex = 95; Name = 'USB4(TM) P2P Network Adapter #4'
                        Description = 'USB4(TM) P2P Network Adapter #4'; Role = 'P2PNetwork'; NetEnabled = $true; LinkSpeedGbps = 20.0
                        MacAddress = '00-00-5E-00-53-05'; IPv4Addresses = @(); IPv6Addresses = @('fe80::5e:53:4'); NeighborCandidates = @(); RecommendedActions = @() },
                    [PSCustomObject]@{ InterfaceAlias = 'Ethernet 19'; InterfaceIndex = 96; Name = 'USB4(TM) P2P Network Adapter #5'
                        Description = 'USB4(TM) P2P Network Adapter #5'; Role = 'P2PNetwork'; NetEnabled = $true; LinkSpeedGbps = 40.0
                        MacAddress = '00-00-5E-00-53-47'; IPv4Addresses = @(); IPv6Addresses = @('fe80::364d:a1ff:fec4:c423'); NeighborCandidates = @(); RecommendedActions = @() }
                )
                if ($InterfaceAlias) { $all | Where-Object { $_.InterfaceAlias -in $InterfaceAlias } } else { $all }
            } -ModuleName PC-AI.Drivers
        }
        AfterAll {
            if ($null -eq $script:PreviousRegistryEnv) { Remove-Item Env:PCAI_TB_REGISTRY -ErrorAction SilentlyContinue }
            else { $env:PCAI_TB_REGISTRY = $script:PreviousRegistryEnv }
        }

        It "does not treat the sibling USB4 adapter's pairwise route as an overlap, but still refuses another interface's" {
            Mock Get-PcaiLiveRoutingTable {
                [pscustomobject]@{
                    Routes     = @([pscustomobject]@{ DestinationPrefix = '198.51.100.8/30'; InterfaceIndex = 96; InterfaceAlias = 'Ethernet 19'; Protocol = 'NetMgmt' })
                    Interfaces = @(); Error = $null
                }
            } -ModuleName PC-AI.Drivers
            $own = Register-ThunderboltPeer -ComputerName 'dtm-p1gen7' -InterfaceAlias 'Ethernet 18'
            $own.AdapterCount | Should -Be 1
            $own.AddressPlane.Refused | Should -BeFalse

            Mock Get-PcaiLiveRoutingTable {
                [pscustomobject]@{
                    Routes     = @([pscustomobject]@{ DestinationPrefix = '198.51.100.8/30'; InterfaceIndex = 7; InterfaceAlias = 'Wi-Fi'; Protocol = 'NetMgmt' })
                    Interfaces = @(); Error = $null
                }
            } -ModuleName PC-AI.Drivers
            (Register-ThunderboltPeer -ComputerName 'dtm-p1gen7' -InterfaceAlias 'Ethernet 18').AddressPlane.Refused | Should -BeTrue
        }
    }
}

# ─── Module Export Completeness ──────────────────────────────────────────────

Describe "PC-AI.Drivers Module Exports" -Tag 'Unit', 'Drivers', 'Fast', 'Portable' {
    It "Should export all 13 declared functions" {
        $mod = Get-Module PC-AI.Drivers
        $expected = @(
            'Get-PnpDeviceInventory',
            'Get-DriverRegistry',
            'Compare-DriverVersion',
            'Get-DriverReport',
            'Install-DriverUpdate',
            'Update-DriverRegistry',
            'Get-NetworkDiscoverySnapshot',
            'Find-ThunderboltPeer',
            'Get-ThunderboltNetworkStatus',
            'Connect-ThunderboltPeer',
            'Set-ThunderboltNetworkOptimization',
            'Get-ThunderboltPeerIdentity',
            'Register-ThunderboltPeer',
            'Invoke-ThunderboltPeerLifecycle'
        )
        foreach ($fn in $expected) {
            $mod.ExportedFunctions.Keys | Should -Contain $fn
        }
    }

    It "Should not export private functions" {
        $mod = Get-Module PC-AI.Drivers
        $mod.ExportedFunctions.Keys | Should -Not -Contain 'Test-AdminElevation'
        $mod.ExportedFunctions.Keys | Should -Not -Contain 'Resolve-HardwareId'
        $mod.ExportedFunctions.Keys | Should -Not -Contain 'Invoke-TrustedDownload'
    }
}


# ─── Invoke-ThunderboltPeerLifecycle ─────────────────────────────────────────

Describe "Invoke-ThunderboltPeerLifecycle" -Tag 'Unit', 'Drivers', 'Thunderbolt', 'Fast', 'Portable' {
    Context "Additive power capabilities and lifecycle state on Get-ThunderboltNetworkStatus" {
        BeforeAll {
            Mock Get-CimInstance {
                param($Namespace, $ClassName)
                switch ($ClassName) {
                    'Win32_NetworkAdapter' {
                        @([PSCustomObject]@{
                            Name                = 'USB4(TM) P2P Network Adapter #2'
                            Description         = 'USB4(TM) P2P Network Adapter #2'
                            NetConnectionID     = 'Ethernet 4'
                            NetEnabled          = $true
                            NetConnectionStatus = 2
                            Speed               = 20000000000
                            MACAddress          = '00-00-5E-00-53-04'
                            PNPDeviceID         = 'USB4\VEN_045E&DEV_0000083F&PROT_USB4NET\4&6E3A7BC&2&0'
                            Index               = 15
                            InterfaceIndex      = 22
                        })
                    }
                    'Win32_NetworkAdapterConfiguration' {
                        @([PSCustomObject]@{
                            Index     = 15
                            IPAddress = @('169.254.10.20', 'fe80::5e:53:9', 'fd00:db8:1::9')
                        })
                    }
                    'MSFT_NetIPInterface' {
                        @(
                            [PSCustomObject]@{
                                InterfaceAlias  = 'Ethernet 4'
                                AddressFamily   = 2
                                InterfaceMetric = 5
                                NlMtu           = 62000
                                AutomaticMetric = $false
                            }
                        )
                    }
                    'MSFT_NetNeighbor' {
                        @([PSCustomObject]@{
                            InterfaceAlias   = 'Ethernet 4'
                            IPAddress        = 'fe80::5e:53:5'
                            LinkLayerAddress = '00-00-5E-00-53-05'
                            State            = 'Reachable'
                        })
                    }
                    'MSFT_NetAdapterPowerManagementSettingData' {
                        @([PSCustomObject]@{
                            Name              = 'Ethernet 4'
                            SelectiveSuspend  = 2
                            WakeOnMagicPacket = 0
                            WakeOnPattern     = 0
                            ArpOffload        = 0
                            NSOffload         = 0
                        })
                    }
                    default { return @() }
                }
            } -ModuleName PC-AI.Drivers
        }

        It "Should report SelectiveSuspend=Enabled, Wake/Offload=Unsupported, AlwaysOnTransitCapable=false, and expiring evidence" {
            $status = @(Get-ThunderboltNetworkStatus -EvidenceTtlSeconds 300)
            $status.Count | Should -Be 1
            $status[0].SelectiveSuspend | Should -Be 'Enabled'
            $status[0].WakeOnMagicPacket | Should -Be 'Unsupported'
            $status[0].WakeOnPattern | Should -Be 'Unsupported'
            $status[0].ArpOffload | Should -Be 'Unsupported'
            $status[0].NSOffload | Should -Be 'Unsupported'
            $status[0].AlwaysOnTransitCapable | Should -BeFalse
            $status[0].TransitClaimProhibitionReasons.Count | Should -BeGreaterOrEqual 3
            $status[0].LifecycleState | Should -Be 'ready'
            $status[0].EvidenceTtlSeconds | Should -Be 300
            $status[0].EvidenceExpired | Should -BeFalse
        }
    }

    Context "When evaluating topology links, stale routes, and Modern Standby invalidation" {
        BeforeAll {
            Mock Get-ThunderboltNetworkStatus {
                @(
                    [PSCustomObject]@{
                        InterfaceAlias                 = 'Ethernet 4'
                        InterfaceIndex                 = 22
                        Name                           = 'USB4(TM) P2P Network Adapter #2'
                        Description                    = 'USB4(TM) P2P Network Adapter #2'
                        Role                           = 'P2PNetwork'
                        NetEnabled                     = $true
                        NetConnectionStatus            = 2
                        LinkSpeedGbps                  = 20.0
                        MacAddress                     = '00-00-5E-00-53-04'
                        IPv4Addresses                  = @('203.0.113.2')
                        IPv6Addresses                  = @('fe80::5e:53:9', 'fd00:db8:1::9')
                        SelectiveSuspend               = 'Enabled'
                        WakeOnMagicPacket              = 'Unsupported'
                        WakeOnPattern                  = 'Unsupported'
                        ArpOffload                     = 'Unsupported'
                        NSOffload                      = 'Unsupported'
                        AlwaysOnTransitCapable         = $false
                        TransitClaimProhibitionReasons = @('SelectiveSuspend=Enabled')
                        LifecycleState                 = 'ready'
                        NeighborCandidates             = @(
                            [PSCustomObject]@{
                                IPAddress        = 'fe80::5e:53:5'
                                LinkLayerAddress = '00-00-5E-00-53-05'
                                State            = 'Reachable'
                                PeerHostname     = 'dtm-p1gen7'
                            }
                        )
                        RecommendedActions             = @()
                    }
                )
            } -ModuleName PC-AI.Drivers

            Mock Get-CimInstance {
                param($Namespace, $ClassName)
                if ($ClassName -eq 'MSFT_NetRoute') {
                    return @(
                        [PSCustomObject]@{
                            InterfaceIndex    = 22
                            DestinationPrefix = 'fd00:db8:1::7/128'
                            RouteMetric       = 5
                        },
                        [PSCustomObject]@{
                            InterfaceIndex    = 22
                            DestinationPrefix = 'fd00:db8:1::1/128'
                            RouteMetric       = 5
                        },
                        [PSCustomObject]@{
                            InterfaceIndex    = 22
                            DestinationPrefix = 'fd00:db8:1::21/128'
                            RouteMetric       = 5
                        },
                        [PSCustomObject]@{
                            InterfaceIndex    = 22
                            DestinationPrefix = '172.31.251.14/32'
                            RouteMetric       = 5
                        }
                    )
                }
                return @()
            } -ModuleName PC-AI.Drivers

            Mock Get-WinEvent {
                $now = [datetime]::UtcNow
                @(
                    [PSCustomObject]@{
                        Id          = 507
                        TimeCreated = $now.AddSeconds(-30)
                        Message     = "The system is exiting connected standby `r`n`r`nReason: Input Touchpad."
                    },
                    [PSCustomObject]@{
                        Id          = 506
                        TimeCreated = $now.AddSeconds(-120)
                        Message     = "The system is entering connected standby `r`n`r`nReason: Idle Timeout."
                    }
                )
            } -ModuleName PC-AI.Drivers
        }

        It "Should mark gen7-gen9 ready, ms01-plugable disconnected, omit the retired bridge, and withdraw stale routes without claiming always-on transit" {
            $report = Invoke-ThunderboltPeerLifecycle -ComputerName 'dtm-p1gen9' -EvidenceObservedAtUtc ([datetime]::UtcNow)
            $report.AnyAlwaysOnTransitClaim | Should -BeFalse
            $report.Ms01UplinkCapMbps | Should -Be 10000
            $report.ModernStandby.LastEnterReason | Should -Be 'Idle Timeout.'
            $report.ModernStandby.LastExitReason | Should -Be 'Input Touchpad.'

            $gen7Link = $report.Links | Where-Object LinkId -eq 'gen7-gen9-usb4-hub-chain'
            $gen7Link.State | Should -Be 'ready'
            $gen7Link.AlwaysOnTransitCapable | Should -BeFalse
            $gen7Link.PreserveExistingPair | Should -BeTrue
            $gen7Link.Canary.IdentityVerified | Should -BeTrue

            $plugableLink = $report.Links | Where-Object LinkId -eq 'ms01-plugable-dock-usb4-routed'
            $plugableLink.State | Should -Be 'disconnected'
            $plugableLink.DownstreamLinkStatus | Should -Be 'none'
            $plugableLink.WindowsXDomainPresent | Should -BeFalse

            $retiredBridgeLink = $report.Links | Where-Object LinkId -eq 'ms01-milly-usb4-bridge'
            $retiredBridgeLink | Should -BeNullOrEmpty

            $gen7Route = $report.RouteActions | Where-Object DestinationPrefix -eq 'fd00:db8:1::7/128'
            $gen7Route.Action | Should -Be 'PreserveActiveOrBridgeRoute'

            $staleRoute = $report.RouteActions | Where-Object DestinationPrefix -eq 'fd00:db8:1::21/128'
            $staleRoute.Action | Should -Be 'WithdrawStaleOwnedRoute'

            $ms01Route = $report.RouteActions | Where-Object DestinationPrefix -eq 'fd00:db8:1::1/128'
            $ms01Route.Action | Should -Be 'WithdrawStaleOwnedRoute'

            $staleCanaryRoute = $report.RouteActions | Where-Object DestinationPrefix -eq '172.31.251.14/32'
            $staleCanaryRoute.Action | Should -Be 'WithdrawStaleOwnedRoute'
        }

        It "Should invalidate stale pre-standby evidence when Event 506 occurred after EvidenceObservedAtUtc and downgrade ready to asleep" {
            $preStandbyTime = [datetime]::UtcNow.AddMinutes(-10)
            $report = Invoke-ThunderboltPeerLifecycle -ComputerName 'dtm-p1gen9' -EvidenceObservedAtUtc $preStandbyTime
            $gen7Link = $report.Links | Where-Object LinkId -eq 'gen7-gen9-usb4-hub-chain'
            $gen7Link.Evidence.InvalidatedByModernStandby | Should -BeTrue
            $gen7Link.Evidence.Expired | Should -BeTrue
            $gen7Link.State | Should -Be 'asleep'
        }

        It "Should enforce bounded resume reprobe budget when ReprobeOnResume is requested" {
            $preStandbyTime = [datetime]::UtcNow.AddMinutes(-10)
            $report = Invoke-ThunderboltPeerLifecycle -ComputerName 'dtm-p1gen9' -EvidenceObservedAtUtc $preStandbyTime -ReprobeOnResume -MaxReprobeAttempts 2 -ReprobeTimeoutMs 100 -TotalReprobeBudgetMs 500
            $report.ResumeReprobe | Should -Not -BeNullOrEmpty
            $report.ResumeReprobe.MaxAttempts | Should -Be 2
            $report.ResumeReprobe.PerAttemptTimeoutMs | Should -Be 100
            $report.ResumeReprobe.TotalBudgetMs | Should -Be 500
            $report.ResumeReprobe.AttemptsExecuted | Should -BeLessOrEqual 2
        }
    }

    Context "Negative test: identity-bound canary rejects spoofing/unexpected neighbor MAC" {
        BeforeAll {
            Mock Get-ThunderboltNetworkStatus {
                @(
                    [PSCustomObject]@{
                        InterfaceAlias                 = 'Ethernet 4'
                        InterfaceIndex                 = 22
                        Name                           = 'USB4(TM) P2P Network Adapter #2'
                        Description                    = 'USB4(TM) P2P Network Adapter #2'
                        Role                           = 'P2PNetwork'
                        NetEnabled                     = $true
                        NetConnectionStatus            = 2
                        LinkSpeedGbps                  = 20.0
                        MacAddress                     = '00-00-5E-00-53-04'
                        IPv4Addresses                  = @('203.0.113.2')
                        IPv6Addresses                  = @('fe80::5e:53:3')
                        SelectiveSuspend               = 'Enabled'
                        WakeOnMagicPacket              = 'Unsupported'
                        WakeOnPattern                  = 'Unsupported'
                        ArpOffload                     = 'Unsupported'
                        NSOffload                      = 'Unsupported'
                        AlwaysOnTransitCapable         = $false
                        TransitClaimProhibitionReasons = @('SelectiveSuspend=Enabled')
                        LifecycleState                 = 'probing'
                        NeighborCandidates             = @(
                            [PSCustomObject]@{
                                IPAddress        = 'fe80::5e:53:5'
                                LinkLayerAddress = 'DE-AD-BE-EF-00-01'
                                State            = 'Reachable'
                                PeerHostname     = 'unknown-rogue-host'
                            }
                        )
                        RecommendedActions             = @()
                    }
                )
            } -ModuleName PC-AI.Drivers

            Mock Get-WinEvent { return @() } -ModuleName PC-AI.Drivers
            Mock Get-CimInstance { return @() } -ModuleName PC-AI.Drivers
        }

        It "Should keep link in 'probing' and refuse 'ready' when neighbor identity/MAC does not match expected peer" {
            $report = Invoke-ThunderboltPeerLifecycle -ComputerName 'dtm-p1gen9' -ReprobeTimeoutMs 50
            $gen7Link = $report.Links | Where-Object LinkId -eq 'gen7-gen9-usb4-hub-chain'
            $gen7Link.Canary.Reachable | Should -BeTrue
            $gen7Link.Canary.IdentityVerified | Should -BeFalse
            $gen7Link.State | Should -Be 'probing'
        }
    }

    Context "5 USB4 Acceptance Cases and Lenovo 40BA Dock Firmware Inventory" {
        BeforeAll {
            Mock Get-WinEvent { return @() } -ModuleName PC-AI.Drivers
            Mock Get-CimInstance { return @() } -ModuleName PC-AI.Drivers
        }

        It "Case 1: Rejects InstanceId prefix-only classification when DEVPKEY_Device_Parent ancestry is missing" {
            Mock Get-ThunderboltNetworkStatus {
                @(
                    [PSCustomObject]@{
                        InterfaceAlias                 = 'Ethernet 4'
                        InterfaceIndex                 = 22
                        Name                           = 'USB4(TM) P2P Network Adapter #2'
                        Description                    = 'USB4(TM) P2P Network Adapter #2'
                        Role                           = 'P2PNetwork'
                        NetEnabled                     = $true
                        NetConnectionStatus            = 2
                        LinkSpeedGbps                  = 20.0
                        MacAddress                     = '00-00-5E-00-53-04'
                        PnpDeviceId                    = 'USB4\VEN_045E&DEV_0000083F&PROT_USB4NET\4&6E3A7BC&2&0'
                        PnpAncestry                    = @('USB4\VEN_045E&DEV_0000083F&PROT_USB4NET\4&6E3A7BC&2&0')
                        RootRouterId                   = $null
                        IntermediateDockRouters        = @()
                        TopologyPathClass              = 'unknown'
                        IPv4Addresses                  = @('203.0.113.2')
                        IPv6Addresses                  = @('fe80::5e:53:3')
                        SelectiveSuspend               = 'Enabled'
                        WakeOnMagicPacket              = 'Unsupported'
                        WakeOnPattern                  = 'Unsupported'
                        ArpOffload                     = 'Unsupported'
                        NSOffload                      = 'Unsupported'
                        AlwaysOnTransitCapable         = $false
                        TransitClaimProhibitionReasons = @('SelectiveSuspend=Enabled')
                        LifecycleState                 = 'ready'
                        NeighborCandidates             = @(
                            [PSCustomObject]@{
                                IPAddress        = 'fe80::5e:53:5'
                                LinkLayerAddress = '00-00-5E-00-53-05'
                                State            = 'Reachable'
                                PeerHostname     = 'dtm-p1gen7'
                            }
                        )
                        RecommendedActions             = @()
                    }
                )
            } -ModuleName PC-AI.Drivers

            $report = Invoke-ThunderboltPeerLifecycle -ComputerName 'dtm-p1gen9' -ReprobeTimeoutMs 50
            $gen7Link = $report.Links | Where-Object LinkId -eq 'gen7-gen9-usb4-hub-chain'
            $gen7Link.LinkAdmitted | Should -BeFalse
            $gen7Link.AdmissionReason | Should -Be 'pnp_ancestry_prefix_only_rejected'
            $gen7Link.RequiredTopologyQualified | Should -BeFalse
        }

        It "Case 2 & 3 & 4 & 5: Enforces no_observed_xdomain, distinguishes host_port_control vs required_two_hub, preserves ShareTBService/default routes, and codifies 20.0 Gbps nominal display + Lenovo 40BA dock firmware" {
            Mock Get-ThunderboltNetworkStatus {
                @(
                    [PSCustomObject]@{
                        InterfaceAlias                 = 'Ethernet 4'
                        InterfaceIndex                 = 22
                        Name                           = 'USB4(TM) P2P Network Adapter #2'
                        Description                    = 'USB4(TM) P2P Network Adapter #2'
                        Role                           = 'P2PNetwork'
                        NetEnabled                     = $true
                        NetConnectionStatus            = 2
                        LinkSpeedGbps                  = 20.0
                        WindowsReportedLinkSpeedBps    = [uint64]20000000000
                        LinkSpeedIsNominalDriverDisplay = $true
                        LinkSpeedIsHardwareMaximum     = $false
                        MacAddress                     = '00-00-5E-00-53-04'
                        PnpDeviceId                    = 'USB4\VEN_045E&DEV_0000083F&PROT_USB4NET\4&6E3A7BC&2&0'
                        PnpAncestry                    = @(
                            'USB4\VEN_045E&DEV_0000083F&PROT_USB4NET\4&6E3A7BC&2&0',
                            'USB4\ROOT_DEVICE_ROUTER&VID_8086&PID_5781\0000',
                            'PCI\VEN_8086&DEV_5781&SUBSYS_234117AA&REV_01\4&36A9B02E&0&00E0'
                        )
                        RootRouterId                   = 'USB4\ROOT_DEVICE_ROUTER&VID_8086&PID_5781\0000'
                        IntermediateDockRouters        = @('USB4\VID_17EF&PID_312D\0000')
                        TopologyPathClass              = 'single_hub_chain'
                        IPv4Addresses                  = @('203.0.113.2')
                        IPv6Addresses                  = @('fe80::5e:53:3')
                        SelectiveSuspend               = 'Enabled'
                        WakeOnMagicPacket              = 'Unsupported'
                        WakeOnPattern                  = 'Unsupported'
                        ArpOffload                     = 'Unsupported'
                        NSOffload                      = 'Unsupported'
                        AlwaysOnTransitCapable         = $false
                        TransitClaimProhibitionReasons = @('SelectiveSuspend=Enabled')
                        LifecycleState                 = 'ready'
                        NeighborCandidates             = @(
                            [PSCustomObject]@{
                                IPAddress        = 'fe80::5e:53:5'
                                LinkLayerAddress = '00-00-5E-00-53-05'
                                State            = 'Reachable'
                                PeerHostname     = 'dtm-p1gen7'
                            }
                        )
                        RecommendedActions             = @()
                    },
                    [PSCustomObject]@{
                        InterfaceAlias                 = 'Ethernet 5'
                        InterfaceIndex                 = 62
                        Name                           = 'USB4(TM) P2P Network Adapter'
                        Description                    = 'USB4(TM) P2P Network Adapter'
                        Role                           = 'P2PNetwork'
                        NetEnabled                     = $true
                        NetConnectionStatus            = 2
                        LinkSpeedGbps                  = 20.0
                        WindowsReportedLinkSpeedBps    = [uint64]20000000000
                        LinkSpeedIsNominalDriverDisplay = $true
                        LinkSpeedIsHardwareMaximum     = $false
                        MacAddress                     = '00-00-5E-00-53-48'
                        PnpDeviceId                    = 'USB4\VEN_1D6B&DEV_0001&SUBVEN_0000&SUBDEV_0000&PROT_USB4NET\4&3A9F4D01&0&1'
                        PnpAncestry                    = @(
                            'USB4\VEN_1D6B&DEV_0001&SUBVEN_0000&SUBDEV_0000&PROT_USB4NET\4&3A9F4D01&0&1',
                            'USB4\ROOT_DEVICE_ROUTER&VID_8086&PID_E333\0000',
                            'PCI\VEN_8086&DEV_E333&SUBSYS_234117AA&REV_00\3&11583659&0&3B'
                        )
                        RootRouterId                   = 'USB4\ROOT_DEVICE_ROUTER&VID_8086&PID_E333\0000'
                        IntermediateDockRouters        = @()
                        TopologyPathClass              = 'host_port_control'
                        IPv4Addresses                  = @('169.254.99.212')
                        IPv6Addresses                  = @('fe80::2d23:a515:9d68:5710')
                        SelectiveSuspend               = 'Enabled'
                        WakeOnMagicPacket              = 'Unsupported'
                        WakeOnPattern                  = 'Unsupported'
                        ArpOffload                     = 'Unsupported'
                        NSOffload                      = 'Unsupported'
                        AlwaysOnTransitCapable         = $false
                        TransitClaimProhibitionReasons = @('SelectiveSuspend=Enabled')
                        LifecycleState                 = 'ready'
                        NeighborCandidates             = @(
                            [PSCustomObject]@{
                                IPAddress        = 'fe80::90d7:68ff:fe33:c6c4'
                                LinkLayerAddress = '00-00-5E-00-53-49'
                                State            = 'Reachable'
                                PeerHostname     = 'ms01'
                            }
                        )
                        RecommendedActions             = @()
                    }
                )
            } -ModuleName PC-AI.Drivers

            $report = Invoke-ThunderboltPeerLifecycle -ComputerName 'dtm-p1gen9' -ReprobeTimeoutMs 50

            # Case 4: Preserve ShareTBService and default routes
            $report.ShareTbServiceRunning | Should -BeTrue
            $report.DefaultRoutesPreserved | Should -BeTrue

            # Case 1 & 5 + Dock Inventory on gen7-gen9-usb4-hub-chain
            $gen7Link = $report.Links | Where-Object LinkId -eq 'gen7-gen9-usb4-hub-chain'
            $gen7Link.LinkAdmitted | Should -BeTrue
            $gen7Link.AdmissionReason | Should -Be 'admitted_verified_xdomain_and_canary'
            $gen7Link.RequiredTopologyQualified | Should -BeTrue
            $gen7Link.RootRouterId | Should -Be 'USB4\ROOT_DEVICE_ROUTER&VID_8086&PID_5781\0000'
            $gen7Link.LocalRootRouterFw | Should -Be '67.67'
            $gen7Link.DockModel | Should -Be '40BA'
            $gen7Link.DockSerial | Should -Be 'EXAMPLE-DOCK-SERIAL'
            $gen7Link.DockStatus | Should -Be 'Factory (0x0)'
            $gen7Link.DockFwPackage | Should -Be '1.0.07'
            $gen7Link.DockFwTarget | Should -Be '1.2.99'
            $gen7Link.DockPdFw | Should -Be '0.0.47'
            $gen7Link.DockTbt5Nvm | Should -Be '62.62'
            $gen7Link.DockDmcFw | Should -Be '0.6.5'
            $gen7Link.WindowsReportedLinkSpeedBps | Should -Be 20000000000
            $gen7Link.LinkSpeedIsNominalDriverDisplay | Should -BeTrue
            $gen7Link.LinkSpeedIsHardwareMaximum | Should -BeFalse
            $gen7Link.MeasuredPayloadGbpsSamples | Should -Be @(7.86, 12.90, 14.12)

            # Case 2: No observed XDomain on ms01-plugable-dock-usb4-routed -> no link admission
            $plugableTwoHub = $report.Links | Where-Object LinkId -eq 'ms01-plugable-dock-usb4-routed'
            $plugableTwoHub.WindowsXDomainPresent | Should -BeFalse
            $plugableTwoHub.LinkAdmitted | Should -BeFalse
            $plugableTwoHub.AdmissionReason | Should -Be 'no_observed_xdomain'
            $plugableTwoHub.RequiredTopologyQualified | Should -BeFalse

            # Case 3: host_port_control on Ethernet 5 (ifIndex=62, PID_E333 FW 11.7) cannot satisfy required_two_hub
            $hostPortControl = $report.Links | Where-Object LinkId -eq 'ms01-plugable-gen9-hostport-control'
            $hostPortControl.InterfaceIndex | Should -Be 62
            $hostPortControl.RootRouterId | Should -Be 'USB4\ROOT_DEVICE_ROUTER&VID_8086&PID_E333\0000'
            $hostPortControl.LocalRootRouterFw | Should -Be '11.7'
            $hostPortControl.RequiredTopologyClass | Should -Be 'required_two_hub'
            $hostPortControl.ObservedTopologyClass | Should -Be 'host_port_control'
            $hostPortControl.QualificationScope | Should -Be 'host_port_control_only'
            $hostPortControl.RequiredTopologyQualified | Should -BeFalse
        }
    }

    Context "Review Fix 1: Scoped route deletion preserves duplicate foreign-interface routes and verifies post-delete removal" {
        BeforeAll {
            Mock Get-WinEvent { return @() } -ModuleName PC-AI.Drivers
            Mock Get-ThunderboltNetworkStatus {
                @(
                    [PSCustomObject]@{
                        InterfaceAlias                 = 'Ethernet 4'
                        InterfaceIndex                 = 22
                        Name                           = 'USB4(TM) P2P Network Adapter #2'
                        Description                    = 'USB4(TM) P2P Network Adapter #2'
                        Role                           = 'P2PNetwork'
                        NetEnabled                     = $true
                        NetConnectionStatus            = 2
                        LinkSpeedGbps                  = 20.0
                        MacAddress                     = '00-00-5E-00-53-04'
                        PnpDeviceId                    = 'USB4\VEN_045E&DEV_0000083F&PROT_USB4NET\4&6E3A7BC&2&0'
                        PnpAncestry                    = @(
                            'USB4\VEN_045E&DEV_0000083F&PROT_USB4NET\4&6E3A7BC&2&0',
                            'USB4\ROOT_DEVICE_ROUTER&VID_8086&PID_5781\0000'
                        )
                        RootRouterId                   = 'USB4\ROOT_DEVICE_ROUTER&VID_8086&PID_5781\0000'
                        IntermediateDockRouters        = @('USB4\VID_17EF&PID_312D\0000')
                        TopologyPathClass              = 'single_hub_chain'
                        IPv4Addresses                  = @('203.0.113.2')
                        IPv6Addresses                  = @('fe80::5e:53:3')
                        SelectiveSuspend               = 'Enabled'
                        WakeOnMagicPacket              = 'Unsupported'
                        WakeOnPattern                  = 'Unsupported'
                        ArpOffload                     = 'Unsupported'
                        NSOffload                      = 'Unsupported'
                        AlwaysOnTransitCapable         = $false
                        TransitClaimProhibitionReasons = @('SelectiveSuspend=Enabled')
                        LifecycleState                 = 'ready'
                        NeighborCandidates             = @()
                        RecommendedActions             = @()
                    }
                )
            } -ModuleName PC-AI.Drivers
        }

        It "Should scope route deletion strictly to evaluated USB4 InterfaceIndex (22), preserve duplicate route on foreign InterfaceIndex (99), and verify removal" {
            $script:deletedCalls = [System.Collections.Generic.List[string]]::new()
            $script:routeQueryCount = 0

            Mock Get-CimInstance {
                param($Namespace, $ClassName)
                if ($ClassName -eq 'MSFT_NetRoute') {
                    $script:routeQueryCount++
                    if ($script:routeQueryCount -eq 1) {
                        return @(
                            [PSCustomObject]@{
                                InterfaceIndex    = 22
                                DestinationPrefix = 'fd00:db8:1::1/128'
                                RouteMetric       = 5
                            },
                            [PSCustomObject]@{
                                InterfaceIndex    = 99
                                DestinationPrefix = 'fd00:db8:1::1/128'
                                RouteMetric       = 25
                            }
                        )
                    } else {
                        # After scoped deletion on InterfaceIndex 22, only foreign InterfaceIndex 99 remains
                        return @(
                            [PSCustomObject]@{
                                InterfaceIndex    = 99
                                DestinationPrefix = 'fd00:db8:1::1/128'
                                RouteMetric       = 25
                            }
                        )
                    }
                }
                return @()
            } -ModuleName PC-AI.Drivers

            Mock Invoke-ScopedRouteDelete {
                param($DestinationPrefix, $InterfaceIndex)
                $script:deletedCalls.Add("${DestinationPrefix}@${InterfaceIndex}")
            } -ModuleName PC-AI.Drivers

            $report = Invoke-ThunderboltPeerLifecycle -ComputerName 'dtm-p1gen9' -WithdrawStaleRoutes -Apply -Confirm:$false -ReprobeTimeoutMs 50
            $script:deletedCalls.Count | Should -Be 1
            $script:deletedCalls[0] | Should -Be 'fd00:db8:1::1/128@22'

            $usb4Action = $report.RouteActions | Where-Object { $_.DestinationPrefix -eq 'fd00:db8:1::1/128' -and $_.InterfaceIndex -eq 22 }
            $usb4Action.Action | Should -Be 'WithdrawStaleOwnedRoute'
            $usb4Action.Executed | Should -BeTrue
            $usb4Action.Error | Should -BeNullOrEmpty

            $foreignAction = $report.RouteActions | Where-Object { $_.DestinationPrefix -eq 'fd00:db8:1::1/128' -and $_.InterfaceIndex -eq 99 }
            $foreignAction.Action | Should -Be 'PreserveForeignInterfaceRoute'
            $foreignAction.Executed | Should -BeFalse
        }

        It "Should set Executed=false and record Error when route deletion fails or route remains present in MSFT_NetRoute" {
            Mock Get-CimInstance {
                param($Namespace, $ClassName)
                if ($ClassName -eq 'MSFT_NetRoute') {
                    return @(
                        [PSCustomObject]@{
                            InterfaceIndex    = 22
                            DestinationPrefix = '172.31.251.14/32'
                            RouteMetric       = 5
                        }
                    )
                }
                return @()
            } -ModuleName PC-AI.Drivers

            Mock Invoke-ScopedRouteDelete {
                param($DestinationPrefix, $InterfaceIndex)
                throw "Access is denied deleting $DestinationPrefix on ifIndex $InterfaceIndex"
            } -ModuleName PC-AI.Drivers

            $report = Invoke-ThunderboltPeerLifecycle -ComputerName 'dtm-p1gen9' -WithdrawStaleRoutes -Apply -Confirm:$false -ReprobeTimeoutMs 50
            $failedAction = $report.RouteActions | Where-Object { $_.DestinationPrefix -eq '172.31.251.14/32' -and $_.InterfaceIndex -eq 22 }
            $failedAction.Action | Should -Be 'WithdrawStaleOwnedRoute'
            $failedAction.Executed | Should -BeFalse
            $failedAction.Error | Should -Match 'Access is denied'
        }
    }

    Context "Review Fix 2: Scoped IPv6 Link-Local ScopeId preservation in TCP canary across multiple interfaces" {
        BeforeAll {
            Mock Get-WinEvent { return @() } -ModuleName PC-AI.Drivers
            Mock Get-CimInstance { return @() } -ModuleName PC-AI.Drivers
        }

        It "Should preserve IPv6 ScopeId (%62 vs %22) when connecting to link-local neighbor addresses and expose ScopeId on Canary result" {
            $script:observedScopeIds = [System.Collections.Generic.List[long]]::new()

            Mock Invoke-TcpCanaryConnect {
                param([System.Net.IPAddress]$IPAddress, [int]$Port, [int]$TimeoutMs)
                if ($IPAddress.AddressFamily -eq [System.Net.Sockets.AddressFamily]::InterNetworkV6) {
                    $script:observedScopeIds.Add($IPAddress.ScopeId)
                    if ($IPAddress.ScopeId -eq 62 -and $Port -eq 22) {
                        return [PSCustomObject]@{ Reachable = $true; LatencyMs = 2 }
                    }
                }
                return [PSCustomObject]@{ Reachable = $false; LatencyMs = $null }
            } -ModuleName PC-AI.Drivers

            Mock Get-ThunderboltNetworkStatus {
                @(
                    [PSCustomObject]@{
                        InterfaceAlias                 = 'Ethernet 5'
                        InterfaceIndex                 = 62
                        Name                           = 'USB4(TM) P2P Network Adapter'
                        Description                    = 'USB4(TM) P2P Network Adapter'
                        Role                           = 'P2PNetwork'
                        NetEnabled                     = $true
                        NetConnectionStatus            = 2
                        LinkSpeedGbps                  = 20.0
                        MacAddress                     = '00-00-5E-00-53-48'
                        PnpDeviceId                    = 'USB4\VEN_1D6B&DEV_0001&SUBVEN_0000&SUBDEV_0000&PROT_USB4NET\4&3A9F4D01&0&1'
                        PnpAncestry                    = @(
                            'USB4\VEN_1D6B&DEV_0001&SUBVEN_0000&SUBDEV_0000&PROT_USB4NET\4&3A9F4D01&0&1',
                            'USB4\ROOT_DEVICE_ROUTER&VID_8086&PID_E333\0000'
                        )
                        RootRouterId                   = 'USB4\ROOT_DEVICE_ROUTER&VID_8086&PID_E333\0000'
                        IntermediateDockRouters        = @()
                        TopologyPathClass              = 'host_port_control'
                        IPv4Addresses                  = @('169.254.99.212')
                        IPv6Addresses                  = @('fe80::2d23:a515:9d68:5710')
                        SelectiveSuspend               = 'Enabled'
                        WakeOnMagicPacket              = 'Unsupported'
                        WakeOnPattern                  = 'Unsupported'
                        ArpOffload                     = 'Unsupported'
                        NSOffload                      = 'Unsupported'
                        AlwaysOnTransitCapable         = $false
                        TransitClaimProhibitionReasons = @('SelectiveSuspend=Enabled')
                        LifecycleState                 = 'ready'
                        NeighborCandidates             = @(
                            [PSCustomObject]@{
                                IPAddress        = 'fe80::90d7:68ff:fe33:c6c4%62'
                                LinkLayerAddress = '00-00-5E-00-53-49'
                                State            = 'Reachable'
                                PeerHostname     = 'ms01'
                            }
                        )
                        RecommendedActions             = @()
                    }
                )
            } -ModuleName PC-AI.Drivers

            # Create a minimal registry where ms01 has no ULA so the canary probes the link-local neighbor fe80::90d7:68ff:fe33:c6c4%62
            $scopedRegPath = Join-Path $TestDrive 'scoped-ll-peers.json'
            @{
                schemaVersion = '1.2.0'
                fleetPeers    = @(
                    @{ name = 'dtm-p1gen9'; shortUla = 'fd00:db8:1::9'; shortLinkLocal = 'fe80::5e:53:9' },
                    @{ name = 'ms01'; shortLinkLocal = 'fe80::90d7:68ff:fe33:c6c4' }
                )
                topologyLinks = @(
                    @{
                        id                    = 'ms01-plugable-gen9-hostport-control'
                        sourceHost            = 'ms01'
                        targetHost            = 'dtm-p1gen9'
                        targetInterface       = 'Ethernet 5'
                        requiredTopologyClass = 'required_two_hub'
                        observedTopologyClass = 'host_port_control'
                        qualificationScope    = 'host_port_control_only'
                        expectedPeerMacs      = @{ 'dtm-p1gen9' = '00-00-5E-00-53-48'; 'ms01' = '00-00-5E-00-53-49' }
                    }
                )
            } | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $scopedRegPath -Encoding UTF8

            $report = Invoke-ThunderboltPeerLifecycle -ComputerName 'dtm-p1gen9' -RegistryPath $scopedRegPath -ReprobeTimeoutMs 50
            $link = $report.Links | Where-Object LinkId -eq 'ms01-plugable-gen9-hostport-control'
            $link.Canary.ScopeId | Should -Be 62
            $link.Canary.Transport | Should -Be 'tcp/22'
            $link.Canary.Reachable | Should -BeTrue
            $script:observedScopeIds | Should -Contain 62
        }
    }

    Context "Review Fix 3: Observed S0 Low Power Idle capability query (Supported, Unsupported, Unknown)" {
        BeforeAll {
            Mock Get-ThunderboltNetworkStatus { return @() } -ModuleName PC-AI.Drivers
            Mock Get-CimInstance { return @() } -ModuleName PC-AI.Drivers
        }

        It "Should report S0LowPowerIdleState=Supported and S0LowPowerIdleConnectedSupported=true when powercfg reports S0 Network Connected" {
            Mock Get-WinEvent { return @() } -ModuleName PC-AI.Drivers
            Mock Get-ModernStandbyCapability {
                return @"
The following sleep states are available on this system:
    Standby (S0 Low Power Idle) Network Connected
    Hibernate

The following sleep states are not available on this system:
    Standby (S3)
"@
            } -ModuleName PC-AI.Drivers

            $report = Invoke-ThunderboltPeerLifecycle -ComputerName 'dtm-p1gen9'
            $report.ModernStandby.S0LowPowerIdleState | Should -Be 'Supported'
            $report.ModernStandby.S0LowPowerIdleConnectedSupported | Should -BeTrue
        }

        It "Should report S0LowPowerIdleState=Unsupported and S0LowPowerIdleConnectedSupported=false on S3 desktop hardware" {
            Mock Get-WinEvent { return @() } -ModuleName PC-AI.Drivers
            Mock Get-ModernStandbyCapability {
                return @"
The following sleep states are available on this system:
    Standby (S3)
    Hibernate

The following sleep states are not available on this system:
    Standby (S0 Low Power Idle)
        The system firmware does not support this standby state.
"@
            } -ModuleName PC-AI.Drivers

            $report = Invoke-ThunderboltPeerLifecycle -ComputerName 'dtm-p1gen9'
            $report.ModernStandby.S0LowPowerIdleState | Should -Be 'Unsupported'
            $report.ModernStandby.S0LowPowerIdleConnectedSupported | Should -BeFalse
        }

        It "Should report S0LowPowerIdleState=Unknown, S0LowPowerIdleConnectedSupported=null, and EventLogAvailable=false when queries are unavailable" {
            Mock Get-WinEvent { throw "Access denied reading System event log" } -ModuleName PC-AI.Drivers
            Mock Get-ModernStandbyCapability { return $null } -ModuleName PC-AI.Drivers

            $report = Invoke-ThunderboltPeerLifecycle -ComputerName 'dtm-p1gen9'
            $report.ModernStandby.S0LowPowerIdleState | Should -Be 'Unknown'
            $report.ModernStandby.S0LowPowerIdleConnectedSupported | Should -BeNullOrEmpty
            $report.ModernStandby.EventLogAvailable | Should -BeFalse
        }
    }

    Context 'Dynamic Thunderbolt peer candidates and CIM filter scoping' {
        It 'loads fleetPeers names, aliases, and peers keys from registry while excluding local host' {
            InModuleScope 'PC-AI.Drivers' {
                $regPath = Join-Path $TestDrive 'thunderbolt-peers.json'
                @{
                    schemaVersion = 1
                    ulaPrefix     = 'fd00:db8:1'
                    fleetPeers    = @(
                        @{ name = 'example-local'; aliases = @('local-alias') },
                        @{ name = 'example-peer-a'; aliases = @('peer-a-alt', 'example-peer-a') }
                    )
                    peers         = @{
                        'example-peer-b' = @{ localAddress = '192.0.2.1'; peerAddress = '192.0.2.2'; prefixLength = 30 }
                        'example-local'  = @{ localAddress = '192.0.2.5'; peerAddress = '192.0.2.6'; prefixLength = 30 }
                    }
                } | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $regPath -Encoding UTF8

                $loaded = @(Get-PcaiThunderboltPeerCandidates -RegistryPath $regPath -LocalHostname 'example-local' -FallbackCandidates @('fallback.invalid'))
                $loaded | Should -Not -Contain 'local-alias'
                $loaded | Should -Contain 'example-peer-a'
                $loaded | Should -Contain 'peer-a-alt'
                $loaded | Should -Contain 'example-peer-b'
                $loaded | Should -Not -Contain 'example-local'
                $loaded | Should -Not -Contain 'fallback.invalid'
                ($loaded | Where-Object { $_ -eq 'example-peer-a' }).Count | Should -Be 1
            }
        }

        It 'fails closed when PCAI_TB_REGISTRY points to a missing file' {
            InModuleScope 'PC-AI.Drivers' {
                $missingEnv = Join-Path $TestDrive 'env-missing-peers.json'
                $saved = $env:PCAI_TB_REGISTRY
                try {
                    $env:PCAI_TB_REGISTRY = $missingEnv
                    { Get-PcaiThunderboltPeerCandidates -FallbackCandidates @('fallback.invalid') } |
                        Should -Throw '*PCAI_TB_REGISTRY*'
                } finally {
                    $env:PCAI_TB_REGISTRY = $saved
                }
            }
        }

        It 'scopes Find-ThunderboltPeer CIM queries to InterfaceIndex 95 and loads registry peers when ComputerNameCandidates is omitted' {
            $regPath = Join-Path $TestDrive 'find-peer-registry.json'
            @{
                schemaVersion = 1
                fleetPeers    = @(
                    @{ name = [Environment]::MachineName; aliases = @('self-alias.invalid') },
                    @{ name = 'peer-from-registry.invalid'; aliases = @() }
                )
                peers         = @{}
            } | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $regPath -Encoding UTF8

            $script:ObservedIpFilter = $null
            $script:ObservedNeighborFilter = $null

            Mock Get-CimInstance {
                param($Namespace, $ClassName, $Filter)
                switch ($ClassName) {
                    'Win32_NetworkAdapter' {
                        @([pscustomobject]@{
                            Name           = 'USB4(TM) P2P Network Adapter'
                            Description    = 'USB4(TM) P2P Network Adapter'
                            NetConnectionID = 'Ethernet 95'
                            NetEnabled     = $true
                            MACAddress     = '00-00-5E-00-53-95'
                            Speed          = [uint64]20000000000
                            Index          = 12
                            InterfaceIndex = 95
                            PNPDeviceID    = 'USB4\PROT_USB4NET\95'
                        })
                    }
                    'Win32_PnPEntity' { @() }
                    'MSFT_NetIPAddress' {
                        $script:ObservedIpFilter = $Filter
                        @([pscustomobject]@{
                            InterfaceIndex = 95
                            InterfaceAlias = 'Ethernet 95'
                            AddressFamily  = 23
                            IPAddress      = 'fe80::200:5eff:fe00:5395'
                            PrefixLength   = 64
                        })
                    }
                    'MSFT_NetNeighbor' {
                        $script:ObservedNeighborFilter = $Filter
                        @()
                    }
                    default { @() }
                }
            } -ModuleName PC-AI.Drivers

            $saved = $env:PCAI_TB_REGISTRY
            try {
                $env:PCAI_TB_REGISTRY = $regPath
                $res = Find-ThunderboltPeer -TcpTimeoutMs 250
            } finally {
                $env:PCAI_TB_REGISTRY = $saved
            }

            $script:ObservedIpFilter | Should -BeExactly 'InterfaceIndex = 95'
            $script:ObservedNeighborFilter | Should -BeExactly 'InterfaceIndex = 95'
            $res.NameResolution.Target | Should -Contain 'peer-from-registry.invalid'
            $res.NameResolution.Target | Should -Not -Contain 'self-alias.invalid'
        }

        It 'respects explicit candidate overrides including empty array and falls back when registry is missing' {
            InModuleScope 'PC-AI.Drivers' {
                $explicit = @(Get-PcaiThunderboltPeerCandidates -ExplicitCandidates @('custom.invalid') -FallbackCandidates @('fallback.invalid'))
                $explicit | Should -Be @('custom.invalid')

                $empty = @(Get-PcaiThunderboltPeerCandidates -ExplicitCandidates @() -FallbackCandidates @('fallback.invalid'))
                $empty.Count | Should -Be 0

                $missing = Join-Path $TestDrive 'missing-peers.json'
                $fb = @(Get-PcaiThunderboltPeerCandidates -RegistryPath $missing -FallbackCandidates @('fallback.invalid'))
                $fb | Should -Be @('fallback.invalid')
            }
        }

        It 'builds sorted deduplicated WQL InterfaceIndex filters for 1 and multiple USB4 adapters' {
            InModuleScope 'PC-AI.Drivers' {
                Get-PcaiInterfaceIndexFilter -InterfaceIndexes @(77) | Should -BeExactly 'InterfaceIndex = 77'
                Get-PcaiInterfaceIndexFilter -InterfaceIndexes @(77, 22, 77) | Should -BeExactly 'InterfaceIndex = 22 OR InterfaceIndex = 77'
            }
        }
    }
}

