# Tests for the read-only SMB Direct capability view of USB4 P2P adapters.
# The assessment is deliberately separate from the Microsoft NetworkDirect preview preflight
# (Get-PcaiUsb4RdmaReadiness.ps1): a host can pass one and fail the other.
BeforeAll {
    . (Join-Path $PSScriptRoot '../../Tools/SystemScripts/Networking/Get-PcaiUsb4SmbDirectCapability.ps1')
    $script:usb4 = [pscustomobject]@{
        Name = 'Ethernet 11'; InterfaceDescription = 'USB4(TM) P2P Network Adapter #6'; InterfaceIndex = 34
        Status = 'Up'; LinkSpeed = '20 Gbps'; MtuSize = 62000; DriverVersion = '10.0.26100.10021'
        MacAddress = '02-00-00-00-00-01'
    }
    $script:hyperv = [pscustomobject]@{
        Name = 'vEthernet (Default Switch)'; InterfaceDescription = 'Hyper-V Virtual Ethernet Adapter'; InterfaceIndex = 40
        Status = 'Up'; LinkSpeed = '10 Gbps'; MtuSize = 1500; DriverVersion = '10.0.26100.1'
    }
    $script:smbNo = [pscustomobject]@{ InterfaceIndex = 34; RdmaCapable = $false; RssCapable = $false }
    $script:smbYes = [pscustomobject]@{ InterfaceIndex = 34; RdmaCapable = $true; RssCapable = $true }
}

Describe 'USB4 SMB Direct capability assessment' -Tag 'Unit', 'Portable' {
    # Protects: the measured 2026-12-14 fleet state (both Windows hosts expose no RDMA on the USB4 adapter).
    # Detects: a USB4 adapter being reported as SMB Direct capable because SMB Multichannel or a Hyper-V adapter is RDMA-listed.
    # Needs: Windows or Linux pwsh. Breadcrumb: Get-PcaiUsb4SmbDirectCapability.ps1::Get-PcaiUsb4SmbDirectAssessment.
    It 'reports NotRdmaCapable for a USB4 adapter with no RDMA row and RdmaCapable false' {
        $hvRdma = [pscustomobject]@{ Name = 'vEthernet (Default Switch)'; InterfaceDescription = 'Hyper-V Virtual Ethernet Adapter'; Enabled = $false }
        $r = Get-PcaiUsb4SmbDirectAssessment -Adapter @($usb4, $hyperv) -Rdma @($hvRdma) -SmbInterface @($smbNo) -NetworkDirect Enabled -SmbDirectFeature Enabled
        $r.state | Should -Be 'NotRdmaCapable'
        @($r.adapters).Count | Should -Be 1
        $r.adapters[0].state | Should -Be 'NotRdmaCapable'
        $r.adapters[0].rdmaEnabled | Should -BeNullOrEmpty
    }

    # Protects: the positive control, so the negative result above is meaningful.
    # Detects: a check that can never report a candidate.
    It 'reports SmbDirectCandidate only when the adapter has an enabled RDMA row and SMB sees it as RdmaCapable' {
        $rdma = [pscustomobject]@{ Name = 'Ethernet 11'; InterfaceDescription = $usb4.InterfaceDescription; Enabled = $true }
        $r = Get-PcaiUsb4SmbDirectAssessment -Adapter @($usb4) -Rdma @($rdma) -SmbInterface @($smbYes) -NetworkDirect Enabled -SmbDirectFeature Enabled
        $r.state | Should -Be 'SmbDirectCandidate'
        $r.adapters[0].rdmaEnabled | Should -BeTrue
    }

    # Protects: the half-configured case (RDMA row present, but disabled or not visible to SMB).
    # Detects: Enabled=false or RdmaCapable=false being treated as success.
    It 'does not promote a disabled RDMA row or an SMB-invisible adapter' {
        $off = [pscustomobject]@{ Name = 'Ethernet 11'; InterfaceDescription = $usb4.InterfaceDescription; Enabled = $false }
        (Get-PcaiUsb4SmbDirectAssessment -Adapter @($usb4) -Rdma @($off) -SmbInterface @($smbYes) -NetworkDirect Enabled -SmbDirectFeature Enabled).state | Should -Be 'RdmaPresentNotUsable'
        $on = [pscustomobject]@{ Name = 'Ethernet 11'; InterfaceDescription = $usb4.InterfaceDescription; Enabled = $true }
        (Get-PcaiUsb4SmbDirectAssessment -Adapter @($usb4) -Rdma @($on) -SmbInterface @($smbNo) -NetworkDirect Enabled -SmbDirectFeature Enabled).state | Should -Be 'RdmaPresentNotUsable'
    }

    # Protects: the no-adapter case on hosts with no USB4 networking.
    # Detects: an empty adapter list reading as success.
    It 'reports NoUsb4Adapter when no adapter is USB4 or Thunderbolt' {
        (Get-PcaiUsb4SmbDirectAssessment -Adapter @($hyperv) -Rdma @() -SmbInterface @() -NetworkDirect Enabled -SmbDirectFeature Enabled).state | Should -Be 'NoUsb4Adapter'
        (Get-PcaiUsb4SmbDirectAssessment -Adapter @() -Rdma @() -SmbInterface @() -NetworkDirect Enabled -SmbDirectFeature Enabled).state | Should -Be 'NoUsb4Adapter'
    }

    # Protects: the published-evidence rule that reports carry no MAC or address.
    # Detects: a future edit copying MacAddress or IP fields into the report.
    It 'omits MAC addresses and IP addresses from the report' {
        $json = Get-PcaiUsb4SmbDirectAssessment -Adapter @($usb4) -Rdma @() -SmbInterface @($smbNo) -NetworkDirect Enabled -SmbDirectFeature Enabled | ConvertTo-Json -Depth 5
        $json | Should -Not -Match '02-00-00-00-00-01'
        $json | Should -Not -Match '(?i)macaddress|ipaddress'
    }

    # Protects: scope honesty. A passing SMB view must not be read as a NetworkDirect pass.
    # Detects: the report claiming the Microsoft preview is satisfied.
    It 'states that it does not assess the NetworkDirect preview' {
        $r = Get-PcaiUsb4SmbDirectAssessment -Adapter @($usb4) -Rdma @() -SmbInterface @($smbNo) -NetworkDirect Enabled -SmbDirectFeature Enabled
        $r.scope | Should -Be 'SmbDirectOnly'
        $r.networkDirectPreview | Should -Be 'NotAssessed'
    }
}
