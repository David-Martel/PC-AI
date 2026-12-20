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

Describe 'USB4 SMB Direct capability: failed queries are not negative results' -Tag 'Unit', 'Portable' {
    BeforeAll {
        $script:rdmaOn = [pscustomobject]@{ Name = 'Ethernet 11'; InterfaceDescription = $usb4.InterfaceDescription; Enabled = $true }
        $script:rdmaOff = [pscustomobject]@{ Name = 'Ethernet 11'; InterfaceDescription = $usb4.InterfaceDescription; Enabled = $false }
        $script:failAdapter = [pscustomobject]@{ Query = 'Adapter'; Message = 'CimException: provider load failure' }
        $script:failRdma = [pscustomobject]@{ Query = 'Rdma'; Message = 'CimException: provider load failure' }
        $script:failSmb = [pscustomobject]@{ Query = 'SmbInterface'; Message = 'CimException: service stopped' }
    }

    # Protects: the review finding on PR 578. A failed Get-NetAdapter used to become an empty list and read as NoUsb4Adapter.
    # Detects: an adapter-inventory failure reported as a host without USB4 networking.
    It 'reports ProbeFailed, not NoUsb4Adapter, when the adapter query failed' {
        $r = Get-PcaiUsb4SmbDirectAssessment -Adapter @() -Rdma @() -SmbInterface @() -ProbeError @($failAdapter)
        $r.state | Should -Be 'ProbeFailed'
        @($r.adapters).Count | Should -Be 0
        @($r.probeErrors).Count | Should -Be 1
        $r.probeErrors[0].query | Should -Be 'Adapter'
    }

    # Protects: both capability queries failing used to read as NotRdmaCapable.
    # Detects: unknown capability being reported as a measured hardware limit.
    It 'reports ProbeFailed when both capability queries failed' {
        $r = Get-PcaiUsb4SmbDirectAssessment -Adapter @($usb4) -Rdma @() -SmbInterface @() -ProbeError @($failRdma, $failSmb)
        $r.state | Should -Be 'ProbeFailed'
        $r.adapters[0].state | Should -Be 'ProbeFailed'
    }

    # Protects: one failed query must not turn the other query's evidence into a false conclusion.
    # Detects: RdmaPresentNotUsable reported because the SMB inventory was unreachable, or the RDMA row ignored.
    It 'handles a failed RDMA query from what SMB measured' {
        # SMB says RdmaCapable False: SMB Direct is ruled out whatever the RDMA query would have said.
        (Get-PcaiUsb4SmbDirectAssessment -Adapter @($usb4) -Rdma @() -SmbInterface @($smbNo) -ProbeError @($failRdma)).state | Should -Be 'NotRdmaCapable'
        # SMB says RdmaCapable True: only the RDMA row could confirm or deny it, so the answer is unknown.
        (Get-PcaiUsb4SmbDirectAssessment -Adapter @($usb4) -Rdma @() -SmbInterface @($smbYes) -ProbeError @($failRdma)).state | Should -Be 'ProbeFailed'
        # No SMB row for the adapter is a gap in the evidence, not a negative.
        (Get-PcaiUsb4SmbDirectAssessment -Adapter @($usb4) -Rdma @() -SmbInterface @() -ProbeError @($failRdma)).state | Should -Be 'ProbeFailed'
    }

    It 'handles a failed SMB query from what the RDMA inventory measured' {
        (Get-PcaiUsb4SmbDirectAssessment -Adapter @($usb4) -Rdma @() -SmbInterface @() -ProbeError @($failSmb)).state | Should -Be 'NotRdmaCapable'
        (Get-PcaiUsb4SmbDirectAssessment -Adapter @($usb4) -Rdma @($rdmaOff) -SmbInterface @() -ProbeError @($failSmb)).state | Should -Be 'RdmaPresentNotUsable'
        # An enabled RDMA row could still be a candidate; without the SMB answer it must not be called one.
        $r = Get-PcaiUsb4SmbDirectAssessment -Adapter @($usb4) -Rdma @($rdmaOn) -SmbInterface @() -ProbeError @($failSmb)
        $r.state | Should -Be 'ProbeFailed'
        $r.adapters[0].state | Should -Not -Be 'SmbDirectCandidate'
    }

    # Protects: the positive control. With no failures the original classification is unchanged and probeErrors is empty.
    # Detects: the new parameter changing healthy-host results.
    It 'leaves the healthy-host result unchanged and reports no probe errors' {
        $r = Get-PcaiUsb4SmbDirectAssessment -Adapter @($usb4) -Rdma @($rdmaOn) -SmbInterface @($smbYes)
        $r.state | Should -Be 'SmbDirectCandidate'
        @($r.probeErrors).Count | Should -Be 0
    }

    # Protects: the capture helper. A query that throws is kept as evidence; an empty answer is not an error.
    # Detects: the helper swallowing a failure into an empty list, the old SilentlyContinue behaviour.
    It 'records a throwing query as an error and an empty answer as no error' {
        $bad = Invoke-PcaiUsb4Probe -Query 'Rdma' -Script { throw 'provider down' }
        $bad.Error.Query | Should -Be 'Rdma'
        $bad.Error.Message | Should -Match 'provider down'
        @($bad.Items).Count | Should -Be 0
        $none = Invoke-PcaiUsb4Probe -Query 'Rdma' -Script { @() }
        $none.Error | Should -BeNullOrEmpty
        $ok = Invoke-PcaiUsb4Probe -Query 'Adapter' -Script { 'a', 'b' }
        @($ok.Items).Count | Should -Be 2
    }

    # Protects: the script's live queries run under -ErrorAction Stop through the helper.
    # Detects: a later edit putting -ErrorAction SilentlyContinue back on an inventory query.
    It 'does not silence errors on the three inventory queries' {
        $text = Get-Content -LiteralPath (Join-Path $PSScriptRoot '../../Tools/SystemScripts/Networking/Get-PcaiUsb4SmbDirectCapability.ps1') -Raw
        $text | Should -Not -Match 'SilentlyContinue'
        foreach ($cmd in 'Get-NetAdapter -IncludeHidden', 'Get-NetAdapterRdma', 'Get-SmbClientNetworkInterface') {
            $text | Should -Match ([regex]::Escape($cmd) + ' -ErrorAction Stop')
        }
    }
}
