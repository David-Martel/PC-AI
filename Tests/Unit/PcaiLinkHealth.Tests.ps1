# Controls for the USB4 link-health watcher and its trigger installer
# (docs/usb4/link-health.md). They use in-memory adapters and plans, so they change no host state.
# The plan fixture mirrors the shape `pcai-tb route-plan` printed for the 2026-11-21 Gen7-NUC-Gen9
# chain, with documentation-range addresses and made-up MACs and GUIDs.

BeforeAll {
    # This file imports no module, so it must not inherit one: a release package that PowerShell's autoloader pulled
    # in during an earlier file exports Write-Error and shadows the one mocked below (see the helper header).
    . (Join-Path $PSScriptRoot '..\Helpers\Import-PcaiTestModule.ps1')
    Remove-PcaiTestModule
    $repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
    . (Join-Path $repoRoot 'Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1')
    . (Join-Path $repoRoot 'Tools/SystemScripts/Networking/Install-PcaiLinkHealthTrigger.ps1')

    $guid = '11111111-2222-3333-4444-555555555555'
    $mac = '02-00-00-00-00-01'
    $journal = "Add-Content -LiteralPath (Join-Path `$d '0123456789abcdef.journal') -Value 'x'"
    $script:Plan = [pscustomobject]@{
        schema = 'pcai.usb4-route-plan/v1'
        evaluated_at_utc = '2026-11-21T11:50:17Z'
        expires_at_utc = '2026-11-21T11:51:17Z'
        edges = @([pscustomobject]@{
                subnet = '172.31.240.68/30'
                endpoints = @(
                    [pscustomobject]@{ host = 'hosta'; interface_index = 28; interface_guid = $guid; mac = $mac; ipv4_address = '172.31.240.69' },
                    [pscustomobject]@{ host = 'hostb'; interface_index = 19; interface_guid = '99999999-2222-3333-4444-555555555555'; mac = '02-00-00-00-00-02'; ipv4_address = '172.31.240.70' })
            })
        paths = @(
            [pscustomobject]@{ from = 'hosta'; to = 'hostb'; status = 'Direct'; destination_ipv4 = '172.31.240.70' },
            [pscustomobject]@{ from = 'hosta'; to = 'hostc'; status = 'Routed'; destination_ipv4 = '172.31.240.73' },
            [pscustomobject]@{ from = 'hostb'; to = 'hosta'; status = 'Direct'; destination_ipv4 = '172.31.240.69' })
        hosts = @([pscustomobject]@{
                host = 'hosta'; transit = $false
                guard = @("`$a = Get-NetAdapter -InterfaceIndex 28 -ErrorAction Stop; if (`$a.MacAddress -ne '$mac') { throw 'guard' }")
                preflight = @('Get-NetIPAddress -InterfaceIndex 28 -AddressFamily IPv4')
                actions = @(
                    [pscustomobject]@{ kind = 'EdgeAddress'; interface_index = 28; target = '172.31.240.69/30'; already_present = $false; apply = "`$d = 'x'; $journal" },
                    [pscustomobject]@{ kind = 'HostRoute'; interface_index = 28; target = '172.31.240.73/32 via 172.31.240.70'; already_present = $false; apply = "`$d = 'x'; $journal" })
            })
    }
    function New-TestAdapter {
        param([int]$Index = 28, [string]$Guid = $guid, [string]$Mac = $mac, [string]$Status = 'Up', [string[]]$Ipv4 = @('172.31.240.69/30'), [string]$Forwarding = 'Disabled')
        [pscustomobject]@{ InterfaceIndex = $Index; Name = 'Ethernet 18'; Description = 'USB4(TM) P2P Network Adapter'; Guid = $Guid; Mac = $Mac; Status = $Status; LinkSpeed = '20 Gbps'; Ipv4 = $Ipv4; Forwarding = $Forwarding }
    }
    $script:Route = @([pscustomobject]@{ InterfaceIndex = 28; DestinationPrefix = '172.31.240.73/32'; NextHop = '172.31.240.70' })
}

AfterAll {
    # Anything PowerShell's autoloader imported while this file ran must not reach the next file.
    Remove-PcaiTestModule
}

Describe 'Link health adapter collection' -Tag 'Unit' {
    # Protects: the last observation remains available if Windows cannot enumerate adapters.
    # Detects: publishing an empty topology or planning recovery from a provider failure.
    # Needs: Windows, mocked network and service providers, and temporary status files.
    # Breadcrumb: Invoke-PcaiLinkHealth.ps1::Get-PcaiUsb4Adapter and Invoke-PcaiLinkHealth.
    It 'preserves the last observation when the Windows adapter provider fails' -Skip:(-not $IsWindows) {
        Mock Get-NetAdapter { Write-Error 'provider fixture failed' }
        Mock Get-PcaiIpv4HostRoute {}
        Mock Get-PcaiUsb4Service {}
        Mock Invoke-PcaiServiceRecovery {}
        Mock Get-PcaiAutoApplyPolicy { [pscustomobject]@{ Enabled = $false; Reason = 'fixture'; PlanPath = $null } }
        $root = Join-Path $TestDrive 'unavailable-adapter-provider'
        $null = New-Item -ItemType Directory -Path $root
        $status = Join-Path $root 'status.json'
        Set-Content -LiteralPath $status -Value '{"state":"InSync"}' -NoNewline
        { Invoke-PcaiLinkHealth -Root $root -SkipBus | Out-Null } | Should -Throw '*provider fixture failed*'
        Get-Content -LiteralPath $status -Raw | Should -BeExactly '{"state":"InSync"}'
        Test-Path -LiteralPath (Join-Path $root 'history.jsonl') | Should -BeFalse
        Should -Invoke Get-PcaiIpv4HostRoute -Times 0 -Exactly
        Should -Invoke Invoke-PcaiServiceRecovery -Times 0 -Exactly
    }
}

Describe 'Link health IPv4 route collection' -Tag 'Unit' {
    # Protects: failure to read the route table cannot authorize recovery or replace the last status.
    # Detects: treating a Windows route-provider error as an empty route inventory.
    # Needs: Windows, a mocked route provider and recovery calls, and a temporary status root.
    # Breadcrumb: Invoke-PcaiLinkHealth.ps1::Get-PcaiIpv4HostRoute and Invoke-PcaiLinkHealth.
    It 'preserves the last observation when the Windows route provider fails' -Skip:(-not $IsWindows) {
        Mock Get-PcaiHostName { 'hosta' }
        Mock Read-PcaiRoutePlan { $Plan }
        Mock Get-PcaiRoutePlanWindow { [pscustomobject]@{ State = 'Fresh'; EvaluatedAtUtc = [DateTimeOffset]'2026-11-21T11:50:17Z'; ExpiresAtUtc = [DateTimeOffset]'2026-11-21T11:51:17Z' } }
        Mock Get-PcaiUsb4Adapter { , @(New-TestAdapter) }
        Mock Get-NetRoute { Write-Error 'route provider fixture failed' }
        Mock Test-PcaiPeerReachability { , @() }
        Mock Get-PcaiUsb4Service { , @() }
        Mock Invoke-PcaiServiceRecovery { , @() }
        Mock Get-PcaiAutoApplyPolicy { [pscustomobject]@{ Enabled = $false; Reason = 'fixture'; PlanPath = $null } }
        $root = Join-Path $TestDrive 'unavailable-route-provider'
        $null = New-Item -ItemType Directory -Path $root
        $status = Join-Path $root 'status.json'
        Set-Content -LiteralPath $status -Value '{"state":"InSync"}' -NoNewline

        { Invoke-PcaiLinkHealth -Root $root -SkipBus | Out-Null } | Should -Throw '*route provider fixture failed*'
        Get-Content -LiteralPath $status -Raw | Should -BeExactly '{"state":"InSync"}'
        Test-Path -LiteralPath (Join-Path $root 'history.jsonl') | Should -BeFalse
        Test-Path -LiteralPath (Join-Path $root 'pending-apply-0123456789abcdef.ps1') | Should -BeFalse
        Should -Invoke Test-PcaiPeerReachability -Times 0 -Exactly
        Should -Invoke Invoke-PcaiServiceRecovery -Times 0 -Exactly
    }

    # Protects: a successful route inventory keeps USB4 routes and allows a genuine empty match.
    # Detects: accepting foreign routes or treating a successful read with no USB4 routes as a fault.
    # Needs: Windows and fake IPv4 route rows, with no real route query.
    # Breadcrumb: Invoke-PcaiLinkHealth.ps1::Get-PcaiIpv4HostRoute.
    It 'keeps only routes on the selected USB4 interface indices' -Skip:(-not $IsWindows) {
        Mock Get-NetRoute {
            [pscustomobject]@{ ifIndex = 28; DestinationPrefix = '192.0.2.1/32'; NextHop = '198.51.100.1' }
            [pscustomobject]@{ ifIndex = 99; DestinationPrefix = '0.0.0.0/0'; NextHop = '198.51.100.2' }
        }

        $routes = Get-PcaiIpv4HostRoute -InterfaceIndex @(28, 29)
        $routes.Count | Should -Be 1
        $routes[0].InterfaceIndex | Should -Be 28
        $routes[0].DestinationPrefix | Should -Be '192.0.2.1/32'
        $routes[0].NextHop | Should -Be '198.51.100.1'
        (Get-PcaiIpv4HostRoute -InterfaceIndex @(29)).Count | Should -Be 0
        Should -Invoke Get-NetRoute -Times 2 -Exactly -ParameterFilter { $AddressFamily -eq 'IPv4' -and -not $InterfaceIndex }
    }
}

Describe 'Compare-PcaiLinkPlan classifies the live USB4 state against the plan' -Tag 'Unit', 'Portable' {
    It 'reports InSync when guards match and every planned address and route is present' {
        $r = Compare-PcaiLinkPlan -Plan $Plan -HostName 'hosta' -Adapter @(New-TestAdapter) -Route $Route
        $r.State | Should -Be 'InSync'
        $r.GuardsMatch | Should -BeTrue
    }
    It 'reports Drift, with the missing items, when guards match but the address is gone (reboot or replug on the same port)' {
        $r = Compare-PcaiLinkPlan -Plan $Plan -HostName 'hosta' -Adapter @(New-TestAdapter -Ipv4 @()) -Route @()
        $r.State | Should -Be 'Drift'
        @($r.Findings | Where-Object Status -eq 'Missing').Target | Should -Be @('172.31.240.69/30', '172.31.240.73/32 via 172.31.240.70')
    }
    It 'reports InstanceChanged when the planned ifIndex now names another adapter (new GUID and MAC after a hub-port change)' {
        $r = Compare-PcaiLinkPlan -Plan $Plan -HostName 'hosta' -Adapter @(New-TestAdapter -Guid 'aaaaaaaa-2222-3333-4444-555555555555' -Mac '02-00-00-00-00-09') -Route $Route
        $r.State | Should -Be 'InstanceChanged'
        ($r.Findings | Where-Object Kind -eq 'Guard').Status | Should -Be 'InstanceReplaced'
        ($r.Findings | Where-Object Kind -eq 'UnplannedAdapter') | Should -Not -BeNullOrEmpty
    }
    It 'reports InstanceChanged when the planned adapter moved to another ifIndex' {
        $r = Compare-PcaiLinkPlan -Plan $Plan -HostName 'hosta' -Adapter @(New-TestAdapter -Index 40) -Route @()
        $r.State | Should -Be 'InstanceChanged'
        ($r.Findings | Where-Object Kind -eq 'Guard').Status | Should -Be 'IndexChanged'
    }
    It 'reports InstanceChanged when the planned adapter is absent' {
        (Compare-PcaiLinkPlan -Plan $Plan -HostName 'hosta' -Adapter @() -Route @()).State | Should -Be 'InstanceChanged'
    }
    It 'reports LinkDown when the planned adapter is present but down' {
        (Compare-PcaiLinkPlan -Plan $Plan -HostName 'hosta' -Adapter @(New-TestAdapter -Status 'Disconnected') -Route $Route).State | Should -Be 'LinkDown'
    }
    It 'treats a host with no USB4 adapter and no plan as Absent, which is healthy' {
        (Compare-PcaiLinkPlan -Plan $null -HostName 'ms01' -Adapter @()).State | Should -Be 'Absent'
        Get-PcaiLinkHealthSeverity -State 'Absent' | Should -Be 'ok'
    }
    It 'reports LinkDown for a present but down adapter even without a plan (Linux discovery-only mode)' {
        (Compare-PcaiLinkPlan -Plan $null -HostName 'ms01' -Adapter @(New-TestAdapter -Status 'Down')).State | Should -Be 'LinkDown'
        Get-PcaiLinkHealthSeverity -State 'LinkDown' | Should -Be 'warn'
        (Compare-PcaiLinkPlan -Plan $Plan -HostName 'other' -Adapter @(New-TestAdapter -Status 'Down')).State | Should -Be 'LinkDown'
    }
    It 'reports NotInPlan for a host the plan does not mention' {
        (Compare-PcaiLinkPlan -Plan $Plan -HostName 'other' -Adapter @(New-TestAdapter)).State | Should -Be 'NotInPlan'
    }
    It 'checks forwarding for a transit host action' {
        $p = $Plan | ConvertTo-Json -Depth 8 | ConvertFrom-Json
        $p.hosts[0].actions = @([pscustomobject]@{ kind = 'Forwarding'; interface_index = 28; target = 'IPv4 forwarding on ifIndex 28'; apply = 'x' })
        (Compare-PcaiLinkPlan -Plan $p -HostName 'hosta' -Adapter @(New-TestAdapter -Forwarding 'Disabled')).State | Should -Be 'Drift'
        (Compare-PcaiLinkPlan -Plan $p -HostName 'hosta' -Adapter @(New-TestAdapter -Forwarding 'Enabled')).State | Should -Be 'InSync'
    }
}

# Protects: the watcher reads what the real planner writes. Detects: the hand-built $Plan above
# drifting from `pcai-tb route-plan` output (codex review of #344: "the hand-built test fixture
# masks the missing integration"). Needs: Tests/Fixtures/LinkHealth/usb4-route-plan-hub-chain.json,
# printed by pcai-tb built from main 9310df20 (#335) for the sanitized hub-chain observation in
# Native/pcai_core/pcai_tb_cli/tests/fixtures with transit dtm-super-nuc. Regenerate it with
# `pcai-tb route-plan` (docs/usb4/multi-hop-routing.md) when the plan schema changes.
Describe 'The watcher reads a plan printed by pcai-tb route-plan' -Tag 'Unit', 'Portable' {
    BeforeAll {
        $script:RealPlan = Read-PcaiRoutePlan -Path (Join-Path $repoRoot 'Tests/Fixtures/LinkHealth/usb4-route-plan-hub-chain.json')
        function New-PlannedAdapter {
            param($Plan, [string]$HostName, [switch]$NoAddress)
            foreach ($e in @($Plan.edges)) {
                foreach ($ep in @($e.endpoints | Where-Object host -eq $HostName)) {
                    $ipv4 = if ($NoAddress) { @() } else { @("$($ep.ipv4_address)/30") }
                    [pscustomobject]@{ InterfaceIndex = [int]$ep.interface_index; Name = $ep.interface_alias; Description = 'USB4(TM) P2P Network Adapter'
                        Guid = ([string]$ep.interface_guid).Trim('{}').ToLowerInvariant(); Mac = ([string]$ep.mac).ToUpperInvariant(); Status = 'Up'
                        LinkSpeed = '40 Gbps'; Ipv4 = $ipv4; Forwarding = 'Enabled' }
                }
            }
        }
        function Get-PlannedRoute {
            param($Plan, [string]$HostName)
            foreach ($a in @(($Plan.hosts | Where-Object host -eq $HostName).actions | Where-Object kind -eq 'HostRoute')) {
                if ([string]$a.target -match '^(?<dst>\S+)\s+via\s+(?<hop>\S+)$') {
                    [pscustomobject]@{ InterfaceIndex = [int]$a.interface_index; DestinationPrefix = $Matches.dst; NextHop = $Matches.hop }
                }
            }
        }
    }
    It 'accepts the schema and finds the plan ID in the journal paths' {
        $RealPlan.schema | Should -Be 'pcai.usb4-route-plan/v1'
        Get-PcaiRoutePlanId -Plan $RealPlan | Should -Match '^[0-9a-f]{16}$'
    }
    # Protects: direct and routed probes use the first physical edge in the plan.
    # Detects: destination-only probes and using a remote edge's address as the local source.
    # Needs: the real planner fixture above. Breadcrumb: Invoke-PcaiLinkHealth.ps1::Get-PcaiReachabilityTarget.
    It 'resolves the first-hop source and next hop for direct and routed targets' {
        $targets = Get-PcaiReachabilityTarget -Plan $RealPlan -HostName 'dtm-p1gen9'
        $routed = $targets | Where-Object Status -eq 'Routed'
        $direct = $targets | Where-Object Status -eq 'Direct'
        $routed.SourceAddress | Should -Be '172.31.240.69'
        $routed.InterfaceIndex | Should -Be 28
        $routed.NextHop | Should -Be '172.31.240.70'
        $direct.SourceAddress | Should -Be '172.31.240.69'
        $direct.NextHop | Should -Be '0.0.0.0'
    }
    # Protects: only traffic routed through the enrolled USB4 adapter counts as healthy.
    # Detects: a successful LAN fallback hiding a disconnected or misrouted USB4 peer.
    # Needs: Windows and mocked Windows route and probe calls. Breadcrumb: Invoke-PcaiLinkHealth.ps1::Test-PcaiPeerReachability.
    It 'suppresses probes when Windows selects a LAN interface and source' -Skip:(-not $IsWindows) {
        Mock Find-NetRoute {
            [pscustomobject]@{ InterfaceIndex = 42; IPAddress = '192.0.2.5' }
            [pscustomobject]@{ InterfaceIndex = 42; NextHop = '192.0.2.1' }
        }
        Mock Test-Connection { $true }
        Mock Test-PcaiTcpPort { $true }
        $adapters = @(New-PlannedAdapter -Plan $RealPlan -HostName 'dtm-p1gen9')
        $targets = Get-PcaiReachabilityTarget -Plan $RealPlan -HostName 'dtm-p1gen9'
        $reach = Test-PcaiPeerReachability -Target $targets -Adapter $adapters
        @($reach | Where-Object { $_.RouteStatus -eq 'RouteMismatch' }).Count | Should -Be 2
        Get-PcaiLinkHealthSeverity -State 'InSync' -Reachability $reach | Should -Be 'warn'
        Should -Invoke Test-Connection -Times 0 -Exactly
        Should -Invoke Test-PcaiTcpPort -Times 0 -Exactly
    }
    # Protects: a verified planned TCP probe uses the planned local IP.
    # Detects: a guard that blocks healthy traffic or silently drops the socket's source address.
    # Needs: Windows, the fixture adapter and mocked route/probe calls. Breadcrumb: Invoke-PcaiLinkHealth.ps1::Test-PcaiPeerReachability.
    It 'probes a matching direct route from the planned source' -Skip:(-not $IsWindows) {
        Mock Find-NetRoute {
            [pscustomobject]@{ InterfaceIndex = 28; IPAddress = '172.31.240.69' }
            [pscustomobject]@{ InterfaceIndex = 28; NextHop = '0.0.0.0' }
        }
        Mock Test-Connection { $true }
        Mock Test-PcaiTcpPort { $true }
        $adapters = @(New-PlannedAdapter -Plan $RealPlan -HostName 'dtm-p1gen9')
        $target = Get-PcaiReachabilityTarget -Plan $RealPlan -HostName 'dtm-p1gen9' | ForEach-Object { $_ } | Where-Object Status -eq 'Direct'
        $reach = Test-PcaiPeerReachability -Target $target -Adapter $adapters
        $reach[0].RouteStatus | Should -Be 'Match'
        $reach[0].Ping | Should -BeTrue
        $reach[0].Tcp | Should -BeTrue
        Should -Invoke Test-PcaiTcpPort -Times 1 -Exactly -ParameterFilter { $SourceAddress -eq '172.31.240.69' }
    }
    It 'reports InSync on <HostName> when every planned address and route is live' -ForEach @(
        @{ HostName = 'dtm-p1gen7' }, @{ HostName = 'dtm-super-nuc' }, @{ HostName = 'dtm-p1gen9' }
    ) {
        $r = Compare-PcaiLinkPlan -Plan $RealPlan -HostName $HostName -Adapter @(New-PlannedAdapter -Plan $RealPlan -HostName $HostName) -Route @(Get-PlannedRoute -Plan $RealPlan -HostName $HostName)
        $r.GuardsMatch | Should -BeTrue
        $r.State | Should -Be 'InSync'
    }
    It 'reports Drift when only state the plan owns is gone' {
        $r = Compare-PcaiLinkPlan -Plan $RealPlan -HostName 'dtm-p1gen9' -Adapter @(New-PlannedAdapter -Plan $RealPlan -HostName 'dtm-p1gen9' -NoAddress) -Route @()
        $r.State | Should -Be 'Drift'
    }
    # Protects: Drift means the generated script can repair it. Detects: Drift reported for an
    # address the plan relies on but does not own (apply null; the NUC's 172.31.240.70), which the
    # script cannot restore and whose prefix guard stops it (codex review of #344 at c463db6d).
    It 'reports NeedsRegeneration, and applies nothing, when a not-owned address is gone' {
        $r = Compare-PcaiLinkPlan -Plan $RealPlan -HostName 'dtm-super-nuc' -Adapter @(New-PlannedAdapter -Plan $RealPlan -HostName 'dtm-super-nuc' -NoAddress) -Route @()
        $r.State | Should -Be 'NeedsRegeneration'
        @($r.Findings | Where-Object Status -eq 'MissingNotOwned').Target | Should -Be @('172.31.240.70/30')
        $policy = [pscustomobject]@{ Enabled = $true; Reason = 'enabled'; PlanPath = 'x' }
        (Get-PcaiAutoApplyDecision -RunMode 'Apply' -Elevated $true -Policy $policy -Comparison $r).Apply | Should -BeFalse
        Get-PcaiLinkHealthSeverity -State $r.State | Should -Be 'warn'
    }
}

Describe 'Plan helpers' -Tag 'Unit', 'Portable' {
    It 'extracts the plan ID from the journal path embedded in the apply lines' {
        Get-PcaiRoutePlanId -Plan $Plan | Should -Be '0123456789abcdef'
    }
    It 'extracts the plan ID whatever the quoting of the journal path' {
        $p = [pscustomobject]@{ hosts = @([pscustomobject]@{ actions = @([pscustomobject]@{ apply = "`$j = (Join-Path `$env:ProgramData 'pcai-usb4\route-plan\24851368c5f4eaa3.journal'); x" }) }) }
        Get-PcaiRoutePlanId -Plan $p | Should -Be '24851368c5f4eaa3'
    }
    It 'lists only this host''s reachability targets' {
        @(Get-PcaiReachabilityTarget -Plan $Plan -HostName 'hosta' | ForEach-Object { $_ } | ForEach-Object Address) | Should -Be @('172.31.240.70', '172.31.240.73')
    }
    # Protects: hardware identity and plan validity are checked before each generated mutation.
    # Detects: rendering a malformed script or moving deadline enforcement after an apply line.
    # Needs: a planner fixture and the PowerShell parser. Breadcrumb: Invoke-PcaiLinkHealth.ps1::New-PcaiHostApplyScript.
    It 'renders the guard before any apply line, and the script parses' {
        $text = New-PcaiHostApplyScript -PlanHost $Plan.hosts[0] -PlanId '0123456789abcdef' -Source 'test' `
            -EvaluatedAtUtc ([DateTimeOffset]$Plan.evaluated_at_utc) -ExpiresAtUtc ([DateTimeOffset]$Plan.expires_at_utc)
        $text.IndexOf('Get-NetAdapter -InterfaceIndex 28') | Should -BeLessThan $text.IndexOf('# EdgeAddress')
        $text | Should -Match '(?m)^# EdgeAddress[^\r\n]*\r?\nAssert-PcaiPlanWindow\r?$'
        $text | Should -Match '(?m)^# HostRoute[^\r\n]*\r?\nAssert-PcaiPlanWindow\r?$'
        $text | Should -Match '#Requires -RunAsAdministrator'
        $tokens = $null; $errors = $null
        [void][Management.Automation.Language.Parser]::ParseInput($text, [ref]$tokens, [ref]$errors)
        @($errors).Count | Should -Be 0
    }
}

Describe 'Route plan validity' -Tag 'Unit', 'Portable' {
    # Protects: only a current planner observation may authorize route mutation.
    # Detects: accepting future, boundary-expired, incomplete or invalid windows, or dropping planner nanoseconds.
    # Needs: in-memory planner timestamps and a fixed UTC clock.
    # Breadcrumb: Invoke-PcaiLinkHealth.ps1::Get-PcaiRoutePlanWindow.
    It 'classifies the route plan window as <Expected>' -ForEach @(
        @{ Start = '2026-11-21T11:50:17.123456789Z'; End = '2026-11-21T11:51:17Z'; Now = '2026-11-21T11:50:18Z'; Expected = 'Fresh' }
        @{ Start = '2026-11-21T11:50:17Z'; End = '2026-11-21T11:51:17Z'; Now = '2026-11-21T11:50:17Z'; Expected = 'Fresh' }
        @{ Start = '2026-11-21T11:50:17Z'; End = '2026-11-21T11:51:17Z'; Now = '2026-11-21T11:51:17Z'; Expected = 'Expired' }
        @{ Start = '2026-11-21T11:50:17Z'; End = '2026-11-21T11:51:17Z'; Now = '2026-11-21T11:50:16Z'; Expected = 'Future' }
        @{ Start = '2026-11-21T11:50:17'; End = '2026-11-21T11:51:17Z'; Now = '2026-11-21T11:50:18Z'; Expected = 'Malformed' }
        @{ Start = '2026-11-21T11:50:17Z'; End = $null; Now = '2026-11-21T11:50:18Z'; Expected = 'Malformed' }
        @{ Start = '2026-11-21T11:50:17Z'; End = 'invalid'; Now = '2026-11-21T11:50:18Z'; Expected = 'Malformed' }
        @{ Start = '2026-11-21T11:50:17Z'; End = '2026-11-21T11:50:17Z'; Now = '2026-11-21T11:50:18Z'; Expected = 'Malformed' }
        @{ Start = '2026-11-21T11:50:17Z'; End = '2026-11-21T11:55:18Z'; Now = '2026-11-21T11:50:18Z'; Expected = 'Malformed' }
    ) {
        $fixture = @{ evaluated_at_utc = $Start }
        if ($null -ne $End) { $fixture.expires_at_utc = $End }
        $decoded = $fixture | ConvertTo-Json | ConvertFrom-Json
        (Get-PcaiRoutePlanWindow -Plan $decoded -NowUtc ([DateTimeOffset]$Now)).State | Should -Be $Expected
    }

    # Protects: a saved script proceeds only while its observation window is current.
    # Detects: accepting an expired or future plan, blocking a current plan, or checking validity after preflight.
    # Needs: a generated script containing fixture-only guards and commands, with no network or elevation.
    # Breadcrumb: Invoke-PcaiLinkHealth.ps1::New-PcaiHostApplyScript.
    It 'checks a saved apply script in the <Case> observation window before fixture commands' -ForEach @(
        @{ Case = 'expired'; StartOffset = -120; ExpiryOffset = -60; AllowsFixture = $false }
        @{ Case = 'future'; StartOffset = 60; ExpiryOffset = 120; AllowsFixture = $false }
        @{ Case = 'current'; StartOffset = -60; ExpiryOffset = 60; AllowsFixture = $true }
    ) {
        $hostFixture = [pscustomobject]@{
            host = 'fixture'
            guard = @('$null = $fixtureCalls.Add("adapter check")')
            preflight = @()
            actions = @([pscustomobject]@{ kind = 'HostRoute'; interface_index = 1; target = 'fixture'; apply = '$null = $fixtureCalls.Add("route change")' })
        }
        $now = [DateTimeOffset]::UtcNow
        $text = New-PcaiHostApplyScript -PlanHost $hostFixture -PlanId '0123456789abcdef' `
            -EvaluatedAtUtc ($now.AddSeconds($StartOffset)) -ExpiresAtUtc ($now.AddSeconds($ExpiryOffset))
        $body = ($text -split '\r?\n' | Where-Object { $_ -notlike '#Requires*' }) -join "`n"
        $fixtureCalls = [Collections.Generic.List[string]]::new()
        if ($AllowsFixture) {
            & ([scriptblock]::Create($body))
            @($fixtureCalls) | Should -Be @('adapter check', 'route change')
        } else {
            { & ([scriptblock]::Create($body)) } | Should -Throw '*outside its validity window*'
            $fixtureCalls.Count | Should -Be 0
        }
    }
}

Describe 'Auto-apply stays off unless every condition holds' -Tag 'Unit', 'Portable' {
    BeforeAll {
        $enabled = [pscustomobject]@{ Enabled = $true; Reason = 'Enabled by admin-owned policy'; PlanPath = 'x' }
        $disabled = [pscustomobject]@{ Enabled = $false; Reason = 'No auto-apply policy (default off)'; PlanPath = $null }
        $drift = [pscustomobject]@{ State = 'Drift' }
    }
    It 'never applies in Observe mode' {
        (Get-PcaiAutoApplyDecision -RunMode 'Observe' -Elevated $true -Policy $enabled -Comparison $drift).Apply | Should -BeFalse
    }
    It 'never applies without the admin-owned policy (the default)' {
        (Get-PcaiAutoApplyDecision -RunMode 'Apply' -Elevated $true -Policy $disabled -Comparison $drift).Apply | Should -BeFalse
    }
    It 'never applies when the adapter instance changed' {
        (Get-PcaiAutoApplyDecision -RunMode 'Apply' -Elevated $true -Policy $enabled -Comparison ([pscustomobject]@{ State = 'InstanceChanged' })).Apply | Should -BeFalse
    }
    It 'never applies from a non-elevated process' -Skip:(-not $IsWindows) {
        (Get-PcaiAutoApplyDecision -RunMode 'Apply' -Elevated $false -Policy $enabled -Comparison $drift).Apply | Should -BeFalse
    }
    # Protects: valid elected Windows repairs still run, while callers without freshness evidence fail closed.
    # Detects: unconditionally refusing Drift, or authorizing it without a current observation.
    # Needs: Windows and a fixed fixture timestamp. Breadcrumb: Invoke-PcaiLinkHealth.ps1::Get-PcaiAutoApplyDecision.
    It 'applies only for Drift with a current plan, guards matching, elevated, and enabled' -Skip:(-not $IsWindows) {
        $fresh = Get-PcaiRoutePlanWindow -Plan $Plan -NowUtc ([DateTimeOffset]'2026-11-21T11:50:30Z')
        (Get-PcaiAutoApplyDecision -RunMode 'Apply' -Elevated $true -Policy $enabled -Comparison $drift -PlanWindow $fresh).Apply | Should -BeTrue
        (Get-PcaiAutoApplyDecision -RunMode 'Apply' -Elevated $true -Policy $enabled -Comparison $drift).Apply | Should -BeFalse
    }
    It 'ignores a policy file that a standard user owns' -Skip:(-not $IsWindows) {
        $dir = Join-Path $TestDrive 'policy'
        $null = New-Item -ItemType Directory -Path $dir
        $file = Join-Path $dir 'auto-apply.json'
        '{"schema":"pcai.link-health-auto-apply/v1","enabled":true,"planPath":"x"}' | Set-Content -LiteralPath $file
        $owner = (Get-Acl -LiteralPath $file).GetOwner([Security.Principal.SecurityIdentifier]).Value
        if ($owner -in @('S-1-5-32-544', 'S-1-5-18')) { Set-ItResult -Skipped -Because 'this elevated session creates admin-owned files' }
        Test-PcaiAdminOwnedPath -Path $file | Should -BeFalse
        (Get-PcaiAutoApplyPolicy -Path $file).Enabled | Should -BeFalse
    }
}

Describe 'Trust checks walk every ancestor' -Tag 'Unit' {
    It 'rejects a protected directory whose ancestor a standard user owns (user temp)' -Skip:(-not $IsWindows) {
        if (-not (Test-PcaiElevated)) { Set-ItResult -Skipped -Because 'creating an Administrators-owned directory needs elevation' }
        $dir = Join-Path $TestDrive 'protected'
        New-PcaiProtectedStatusRoot -Path $dir
        (Get-Acl -LiteralPath $dir).GetOwner([Security.Principal.SecurityIdentifier]).Value | Should -Be 'S-1-5-32-544'
        Test-PcaiAdminOwnedPath -Path $dir | Should -BeFalse
    }
    It 'returns false off Windows and for a missing path' {
        Test-PcaiAdminOwnedPath -Path (Join-Path $TestDrive 'missing.json') | Should -BeFalse
    }
    # Protects: the volume root is an ancestor like any other. Detects: the root skipped before its
    # ACL was read, so a custom volume whose root grants Users DeleteChild passed although they can
    # replace the whole protected tree (codex review of #344 at 45700340). Needs: Get-Acl mocked to
    # an admin-owned chain whose root alone varies. Positive control: C:\'s real shape (Users may
    # only add entries; TrustedInstaller owns it and holds full control) passes.
    It 'checks the volume root: <Name>' -Skip:(-not $IsWindows) -ForEach @(
        @{ Name = 'Users DeleteChild on the root is refused'; Rights = 'DeleteSubdirectoriesAndFiles'; Expected = $false }
        @{ Name = 'Users create-folder on the root (C:\ default) passes'; Rights = 'AppendData'; Expected = $true }
    ) {
        $file = Join-Path $TestDrive 'root-check.json'
        Set-Content -LiteralPath $file -Value '{}'
        $global:PcaiTestRootRights = $Rights
        try {
            Mock Get-Acl {
                $isRoot = $LiteralPath -match '^[A-Za-z]:\\?$'
                $rules = if ($isRoot) {
                    @([Security.AccessControl.FileSystemAccessRule]::new([Security.Principal.SecurityIdentifier]'S-1-5-11', $global:PcaiTestRootRights, 'None', 'None', 'Allow'),
                        [Security.AccessControl.FileSystemAccessRule]::new([Security.Principal.SecurityIdentifier]'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464', 'FullControl', 'None', 'None', 'Allow'))
                } else { @() }
                $owner = if ($isRoot) { 'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464' } else { 'S-1-5-32-544' }
                [pscustomobject]@{ Rules = $rules; Owner = $owner } |
                    Add-Member -MemberType ScriptMethod -Name GetOwner -Value { [pscustomobject]@{ Value = $this.Owner } } -PassThru |
                    Add-Member -MemberType ScriptMethod -Name GetAccessRules -Value { $this.Rules } -PassThru
            }
            Test-PcaiAdminOwnedPath -Path $file | Should -Be $Expected
            Test-PcaiSystemTrustedPath -Path $file | Should -Be $Expected
            Should -Invoke Get-Acl -ParameterFilter { $LiteralPath -match '^[A-Za-z]:\\?$' }
        } finally { Remove-Variable -Name PcaiTestRootRights -Scope Global -ErrorAction SilentlyContinue }
    }
}

Describe 'Invoke-PcaiLinkHealth side effects' -Tag 'Unit', 'Portable' {
    BeforeAll {
        $planFile = Join-Path $TestDrive 'plan.json'
        $freshPlan = $Plan | ConvertTo-Json -Depth 10 | ConvertFrom-Json
        $now = [DateTimeOffset]::UtcNow
        $freshPlan.evaluated_at_utc = $now.AddSeconds(-1).ToString('o')
        $freshPlan.expires_at_utc = $now.AddSeconds(290).ToString('o')
        $freshPlan | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $planFile
    }
    BeforeEach {
        Mock Get-PcaiUsb4Adapter { , @(New-TestAdapter -Ipv4 @()) }
        Mock Get-PcaiIpv4HostRoute { , @() }
        Mock Test-PcaiPeerReachability { , @() }
        Mock Get-PcaiUsb4Service { , @([pscustomobject]@{ Name = '\PC-AI\Configure-ThunderboltSwitchRoutes'; Kind = 'ScheduledTask'; State = 'Ready'; LastResult = 1 }) }
        Mock Invoke-PcaiServiceRecovery { , @() }
        Mock Send-PcaiBusStatus { 'posted' }
        Mock Get-PcaiHostName { 'hosta' }
        Mock Invoke-PcaiBoundedCommand { [pscustomobject]@{ ExitCode = 0; Stdout = ''; Stderr = ''; TimedOut = $false } }
        # The re-registration check has its own controls (PcaiUsb4Reregister.Tests.ps1); here it
        # must only receive the run's mode and dry-run flag.
        Mock Invoke-PcaiReregisterCheck { [pscustomobject]@{ State = 'NotApplicable'; Findings = @(); Commands = @(); Decision = $null; Outcomes = @(); Guidance = @() } }
    }
    It 'writes nothing, restarts nothing and posts nothing with -IsDryRun' {
        $root = Join-Path $TestDrive 'dry'
        $status = @(Invoke-PcaiLinkHealth -RunMode Observe -RunTrigger Event -Root $root -Plan $planFile -IsDryRun) | Where-Object { $_ -isnot [string] }
        $status.state | Should -Be 'Drift'
        Test-Path -LiteralPath $root | Should -BeFalse
        Should -Invoke Invoke-PcaiServiceRecovery -Times 0 -Exactly
        Should -Invoke Send-PcaiBusStatus -Times 0 -Exactly
        Should -Invoke Invoke-PcaiBoundedCommand -Times 0 -Exactly
        # Protects: a dry run reaches the re-registration check as a dry run in Observe mode.
        # Detects: the instance-change path applying or writing its ledger during -DryRun.
        Should -Invoke Invoke-PcaiReregisterCheck -Times 1 -Exactly -ParameterFilter { $IsDryRun -and $RunMode -eq 'Observe' }
    }
    It 'writes status and a review script but runs no apply in Observe mode' {
        $root = Join-Path $TestDrive 'observe'
        $null = Invoke-PcaiLinkHealth -RunMode Observe -RunTrigger Manual -Root $root -Plan $planFile -SkipBus
        Test-Path -LiteralPath (Join-Path $root 'status.json') | Should -BeTrue
        Test-Path -LiteralPath (Join-Path $root 'pending-apply-0123456789abcdef.ps1') | Should -BeTrue
        Test-Path -LiteralPath (Join-Path $root 'apply') | Should -BeFalse
        Should -Invoke Invoke-PcaiBoundedCommand -Times 0 -Exactly
    }
    # Protects: a noncurrent plan remains visible for diagnosis without being reissued for elevated execution.
    # Detects: handing a stale, future or malformed plan to an apply subprocess or emitting a new review script.
    # Needs: a fixture plan, temporary status root, and mocked Windows custody and network calls.
    # Breadcrumb: Invoke-PcaiLinkHealth.ps1::Invoke-PcaiLinkHealth.
    It 'reports <Expected> drift without rendering or applying the stale plan' -ForEach @(
        @{ StartOffset = -90; ExpiryOffset = -30; Expected = 'Expired' }
        @{ StartOffset = 30; ExpiryOffset = 90; Expected = 'Future' }
        @{ StartOffset = -30; ExpiryOffset = $null; Expected = 'Malformed' }
    ) {
        $plan = $Plan | ConvertTo-Json -Depth 10 | ConvertFrom-Json
        $now = [DateTimeOffset]::UtcNow
        $plan.evaluated_at_utc = $now.AddSeconds($StartOffset).ToString('o')
        $plan.expires_at_utc = if ($null -ne $ExpiryOffset) { $now.AddSeconds($ExpiryOffset).ToString('o') } else { 'not-a-time' }
        $badPlanPath = Join-Path $TestDrive "plan-$Expected.json"
        $plan | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $badPlanPath
        Mock Get-PcaiAutoApplyPolicy { [pscustomobject]@{ Enabled = $true; Reason = 'fixture'; PlanPath = $badPlanPath } }
        Mock Test-PcaiAdminOwnedPath { $true }
        Mock Test-PcaiElevated { $true }
        foreach ($mode in 'Observe', 'Apply') {
            $root = Join-Path $TestDrive "status-$Expected-$mode"
            $null = New-Item -ItemType Directory -Path $root
            $status = Invoke-PcaiLinkHealth -RunMode $mode -Root $root -Plan $badPlanPath -SkipBus | Where-Object { $_ -isnot [string] }
            Test-Path -LiteralPath (Join-Path $root 'pending-apply-0123456789abcdef.ps1') | Should -BeFalse
            Test-Path -LiteralPath (Join-Path $root 'apply') | Should -BeFalse
            $status.state | Should -Be 'Drift'
            $status.plan.validity | Should -Be $Expected
            $status.severity | Should -Be 'warn'
        }
        Should -Invoke Invoke-PcaiBoundedCommand -Times 0 -Exactly
    }
    # Why: planner windows are capped at 300 s, so every recorded plan expires minutes after it is
    # made. Forcing warn on an expired window turned every healthy host into a standing false warning
    # (dtm-carbon-two logged 225 warn/InSync runs from 2026-12-01 to 2026-12-10). link-health.md says
    # InSync is ok and that expiry only blocks a new apply script and auto-apply.
    # Protects: an InSync link with an expired plan reports ok while still showing plan.validity.
    # Detects: severity forced to warn by the plan window alone, or an expired plan that starts rendering
    # or applying, or a Future window or a Drift state losing its warning.
    # Needs: the fixture plan, mocked adapter, route and reachability providers.
    # Breadcrumb: Invoke-PcaiLinkHealth.ps1::Invoke-PcaiLinkHealth (status severity).
    It 'reports <Validity> plan with <AdapterCase> as severity <Expected>' -ForEach @(
        @{ Validity = 'Expired'; StartOffset = -90; ExpiryOffset = -30; AdapterCase = 'InSync'; Expected = 'ok' }
        @{ Validity = 'Expired'; StartOffset = -90; ExpiryOffset = -30; AdapterCase = 'Drift'; Expected = 'warn' }
        @{ Validity = 'Future'; StartOffset = 30; ExpiryOffset = 90; AdapterCase = 'InSync'; Expected = 'warn' }
    ) {
        $plan = $Plan | ConvertTo-Json -Depth 10 | ConvertFrom-Json
        $now = [DateTimeOffset]::UtcNow
        $plan.evaluated_at_utc = $now.AddSeconds($StartOffset).ToString('o')
        $plan.expires_at_utc = $now.AddSeconds($ExpiryOffset).ToString('o')
        $windowPlanPath = Join-Path $TestDrive "plan-severity-$Validity-$AdapterCase.json"
        $plan | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $windowPlanPath
        if ($AdapterCase -eq 'InSync') {
            Mock Get-PcaiUsb4Adapter { , @(New-TestAdapter) }
            Mock Get-PcaiIpv4HostRoute { , @($Route) }
        }
        $root = Join-Path $TestDrive "severity-$Validity-$AdapterCase"
        $null = New-Item -ItemType Directory -Path $root
        $status = Invoke-PcaiLinkHealth -RunMode Observe -Root $root -Plan $windowPlanPath -SkipBus | Where-Object { $_ -isnot [string] }
        $status.state | Should -Be $AdapterCase
        $status.plan.validity | Should -Be $Validity
        $status.severity | Should -Be $Expected
        Test-Path -LiteralPath (Join-Path $root 'pending-apply-0123456789abcdef.ps1') | Should -BeFalse
        Should -Invoke Invoke-PcaiBoundedCommand -Times 0 -Exactly
    }
    It 'waits out the minimum interval and still checks, so a quick reconnect is not dropped' {
        $root = Join-Path $TestDrive 'debounce'
        $null = New-Item -ItemType Directory -Path $root
        Set-Content -LiteralPath (Join-Path $root 'last-run.txt') -Value ([DateTime]::UtcNow.ToString('o')) -NoNewline
        Mock Start-Sleep { }
        $status = @(Invoke-PcaiLinkHealth -RunMode Observe -RunTrigger Event -Root $root -Plan $planFile -MinInterval 20 -SkipBus) | Where-Object { $_ -isnot [string] }
        Should -Invoke Start-Sleep -Times 1 -Exactly -ParameterFilter { $Milliseconds -gt 0 -and $Milliseconds -le 20000 }
        $status.state | Should -Be 'Drift'
        Test-Path -LiteralPath (Join-Path $root 'status.json') | Should -BeTrue
    }
    # Protects: scheduled watcher status publication after an unusable debounce timestamp.
    # Detects: terminating on a torn write or sleeping beyond the event window after a clock step.
    # Needs: an isolated status root and mocked watcher providers.
    # Breadcrumb: Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1::Invoke-PcaiLinkHealth.
    It 'replaces an unusable debounce timestamp and publishes status for <Case>' -ForEach @(
        @{ Case = 'a zero-filled file'; Future = $false }
        @{ Case = 'a future timestamp'; Future = $true }
    ) {
        $root = Join-Path $TestDrive ([guid]::NewGuid().ToString('N'))
        $null = New-Item -ItemType Directory -Path $root
        $path = Join-Path $root 'last-run.txt'
        if ($Future) {
            [IO.File]::WriteAllText($path, [DateTime]::UtcNow.AddMinutes(5).ToString('o'))
        } else {
            [IO.File]::WriteAllBytes($path, [byte[]]::new(28))
        }
        Mock Start-Sleep { }

        $status = Invoke-PcaiLinkHealth -RunTrigger Event -Root $root -Plan $planFile -SkipBus |
            Where-Object { $_ -isnot [string] }

        Should -Invoke Start-Sleep -Times 0 -Exactly
        $status.state | Should -Be 'Drift'
        $status.guidance | Should -Contain 'Ignored an invalid or future watcher timestamp in last-run.txt.'
        Test-Path -LiteralPath (Join-Path $root 'status.json') | Should -BeTrue
        [DateTimeOffset]::Parse([IO.File]::ReadAllText($path)) | Should -BeLessOrEqual ([DateTimeOffset]::UtcNow)
    }
    # Protects: an elevated run never writes into a status root another account can change.
    # Detects: run.lock, last-run.txt, status.json and the review script written through links a
    # user planted in an untrusted root (gemini review of #344 at 45700340 and 2b45b3db). Needs:
    # elevation and the trust check mocked; the root is a TestDrive directory. Breadcrumb: $rootTrusted.
    It 'writes nothing into an untrusted status root when elevated in Apply mode' -Skip:(-not $IsWindows) {
        $root = Join-Path $TestDrive 'untrusted-root'
        $null = New-Item -ItemType Directory -Path $root
        Mock Test-PcaiElevated { $true }
        Mock Test-PcaiAdminOwnedPath { $false }
        $out = @(Invoke-PcaiLinkHealth -RunMode Apply -RunTrigger Manual -Root $root -Plan $planFile -SkipBus)
        ($out | Where-Object { $_ -is [string] }) -join ' ' | Should -Match 'writes nothing there'
        @(Get-ChildItem -LiteralPath $root -Force).Count | Should -Be 0
        # Writing nothing must still surface: the run reports a warning, so the task exits 2, not 0.
        $status = @($out | Where-Object { $_ -isnot [string] }) | Select-Object -Last 1
        $status.severity | Should -Be 'warn'
        @($status.guidance) -join ' ' | Should -Match 'not admin-owned and protected'
        Should -Invoke Invoke-PcaiBoundedCommand -Times 0 -Exactly
    }
    # Protects: the run itself reports the flag the exit code depends on, end to end through the mocked trust check.
    # Detects: the status object not carrying untrustedRoot, so the final exit cannot tell the two warns apart.
    # Needs: elevation and the trust check mocked (as the untrusted-root test above). Positive control: a normal
    #        Observe run reports untrustedRoot false and writes status.json.
    It 'reports untrustedRoot in the status and exits 2 under ExitZeroOnWarning only when the root was rejected' -Skip:(-not $IsWindows) {
        $root = Join-Path $TestDrive 'exit-untrusted'
        $null = New-Item -ItemType Directory -Path $root
        Mock Test-PcaiElevated { $true }
        Mock Test-PcaiAdminOwnedPath { $false }
        $out = @(Invoke-PcaiLinkHealth -RunMode Apply -RunTrigger Manual -Root $root -Plan $planFile -SkipBus)
        $status = @($out | Where-Object { $_ -isnot [string] }) | Select-Object -Last 1
        $status.untrustedRoot | Should -BeTrue
        Get-PcaiLinkHealthExitCode -Severity $status.severity -ExitZeroOnWarning -UntrustedRoot:([bool]$status.untrustedRoot) | Should -Be 2
        @(Get-ChildItem -LiteralPath $root -Force).Count | Should -Be 0

        $trusted = Join-Path $TestDrive 'exit-trusted'
        $out = @(Invoke-PcaiLinkHealth -RunMode Observe -RunTrigger Manual -Root $trusted -Plan $planFile -SkipBus)
        $ok = @($out | Where-Object { $_ -isnot [string] }) | Select-Object -Last 1
        $ok.untrustedRoot | Should -BeFalse
        Test-Path -LiteralPath (Join-Path $trusted 'status.json') | Should -BeTrue
        Get-PcaiLinkHealthExitCode -Severity 'warn' -ExitZeroOnWarning -UntrustedRoot:([bool]$ok.untrustedRoot) | Should -Be 0
    }
    # Protects: a hardened root's existing contents are checked too. Detects: SYSTEM reading
    # last-run.txt or appending to history.jsonl that a user planted before the root was protected
    # (codex review of #344 at c463db6d). Needs: the trust check mocked per path.
    It 'treats a trusted root holding a planted file as untrusted' -Skip:(-not $IsWindows) {
        $root = Join-Path $TestDrive 'planted-root'
        $null = New-Item -ItemType Directory -Path $root
        Set-Content -LiteralPath (Join-Path $root 'history.jsonl') -Value 'planted'
        Mock Test-PcaiElevated { $true }
        Mock Test-PcaiAdminOwnedPath { $Path -notlike '*history.jsonl' }
        $out = @(Invoke-PcaiLinkHealth -RunMode Apply -RunTrigger Manual -Root $root -Plan $planFile -SkipBus)
        ($out | Where-Object { $_ -is [string] }) -join ' ' | Should -Match 'holds entries that are not admin-owned and protected: history.jsonl'
        (Get-Content -LiteralPath (Join-Path $root 'history.jsonl')) | Should -Be 'planted'
        @(Get-ChildItem -LiteralPath $root -Force).Name | Should -Be @('history.jsonl')
        (@($out | Where-Object { $_ -isnot [string] }) | Select-Object -Last 1).severity | Should -Be 'warn'
    }
    It 'reads only the policy''s plan in Apply mode, ignoring a -PlanPath override' {
        Mock Get-PcaiAutoApplyPolicy { [pscustomobject]@{ Path = 'p'; Enabled = $true; PlanPath = 'Z:\admin-only\route-plan.json'; Reason = 'Enabled by admin-owned policy' } }
        Mock Read-PcaiRoutePlan { $null }
        $null = Invoke-PcaiLinkHealth -RunMode Apply -RunTrigger Manual -Root (Join-Path $TestDrive 'apply-mode') -Plan $planFile -SkipBus -IsDryRun
        Should -Invoke Read-PcaiRoutePlan -Times 1 -Exactly -ParameterFilter { $Path -eq 'Z:\admin-only\route-plan.json' }
        Should -Invoke Invoke-PcaiBoundedCommand -Times 0 -Exactly
    }
}

Describe 'Linux reconnect monitor' -Tag 'Unit', 'Portable' {
    It 'starts the link-health unit once after a thunderbolt burst, even while veth churn continues' -Skip:(-not (Get-Command bash -ErrorAction SilentlyContinue)) {
        $bin = Join-Path $TestDrive 'fakebin'
        $null = New-Item -ItemType Directory -Path $bin
        $log = Join-Path $TestDrive 'systemctl.log'
        # Fake `ip`: two events for a thunderbolt interface, then docker veth churn every 0.3 s until
        # the timeout kills it. Churn must neither start the unit nor postpone the start.
        [IO.File]::WriteAllText((Join-Path $bin 'ip'), "#!/usr/bin/env bash`nprintf '7: thunderbolt0: <BROADCAST> state UP\n7: thunderbolt0    inet 172.31.240.69/30\n'`nwhile true; do printf '9: veth12ab@if8: <UP>\n'; sleep 0.3; done`n")
        [IO.File]::WriteAllText((Join-Path $bin 'systemctl'), "#!/usr/bin/env bash`necho `"`$*`" >> '$($log -replace '\\', '/')'`n")
        $script = Join-Path $repoRoot 'Tools/SystemScripts/Networking/pcai-link-health-monitor.sh'
        # Git Bash needs /c/... in PATH; cygpath is absent on Linux, where the path is already POSIX.
        $b = $bin -replace '\\', '/'
        $cmd = "B=`$(cygpath -u '$b' 2>/dev/null || echo '$b'); chmod +x `"`$B`"/*; PATH=`"`$B:`$PATH`" PCAI_LINK_HEALTH_QUIET_SECONDS=1 timeout 12 bash '$($script -replace '\\','/')'; true"
        & bash -c $cmd
        $calls = @(Get-Content -LiteralPath $log -ErrorAction SilentlyContinue)
        $calls | Should -Be @('--user start --no-block pcai-link-health.service')
    }
}

Describe 'SYSTEM install never trusts a pre-existing version directory' -Tag 'Unit' {
    # Protects: a live payload stays intact when a conflicting directory exists.
    # Detects: rebuilding a version that may still be referenced by a SYSTEM task.
    # Needs: Windows and mocked Task Scheduler/ACL providers.
    # Breadcrumb: Install-PcaiLinkHealthTrigger.ps1::Install-PcaiHealthWindows.
    It 'refuses a planted file without changing the version or registering a task' -Skip:(-not $IsWindows) {
        Mock Get-ScheduledTask { }
        Mock Register-ScheduledTask { }
        Mock Start-ScheduledTask { }
        Mock Get-Acl { [pscustomobject]@{} | Add-Member -MemberType ScriptMethod -Name GetOwner -Value { [pscustomobject]@{ Value = 'S-1-5-32-544' } } -PassThru }
        Mock New-PcaiProtectedDirectory { $null = New-Item -ItemType Directory -Force -Path $Path }
        Mock Test-PcaiSystemTrustedPath { $true }
        Mock Protect-PcaiSystemFile { }
        $target = Join-Path $TestDrive 'pcai-usb4/link-health/bin'
        $preview = @(Install-PcaiHealthWindows -Root $repoRoot -Target $target -Components @('LinkHealth') -SystemTask -IsDryRun)
        $bin = ($preview | Where-Object { $_ -like 'would install *' }) -replace '^would install \d+ file\(s\) to ', ''
        $null = New-Item -ItemType Directory -Force -Path $bin
        Set-Content -LiteralPath (Join-Path $bin 'planted.ps1') -Value 'evil'
        { Install-PcaiHealthWindows -Root $repoRoot -Target $target -Components @('LinkHealth') -SystemTask | Out-Null } |
            Should -Throw '*payload*'
        Get-Content -LiteralPath (Join-Path $bin 'planted.ps1') | Should -Be 'evil'
        Should -Invoke Register-ScheduledTask -Times 0 -Exactly
    }

    # Protects: SYSTEM reuse requires trusted custody of the version directory and each published file.
    # Detects: accepting hash-matching content after a directory or script loses trusted ownership or ACLs.
    # Needs: Windows, a real temporary payload, and mocked task and ACL providers.
    # Breadcrumb: Install-PcaiLinkHealthTrigger.ps1::Assert-PcaiHealthPayload.
    It 'refuses reuse when the matching SYSTEM <TargetKind> is untrusted' -Skip:(-not $IsWindows) -ForEach @(
        @{ TargetKind = 'version directory'; Leaf = '' }
        @{ TargetKind = 'payload entry'; Leaf = 'Invoke-PcaiLinkHealth.ps1' }
    ) {
        Mock Get-ScheduledTask {}
        Mock Register-ScheduledTask {}
        Mock Get-Acl { [pscustomobject]@{} | Add-Member -MemberType ScriptMethod -Name GetOwner -Value { [pscustomobject]@{ Value = 'S-1-5-32-544' } } -PassThru }
        Mock New-PcaiProtectedDirectory { $null = New-Item -ItemType Directory -Force -Path $Path }
        Mock Test-PcaiSystemTrustedPath { $true }
        Mock Protect-PcaiSystemFile {}
        $target = Join-Path $TestDrive 'reuse-custody/link-health/bin'
        $null = New-Item -ItemType Directory -Force -Path $target
        $files = @(Get-PcaiHealthFile -Root $repoRoot -Components @('LinkHealth') | Where-Object { Test-Path -LiteralPath $_.Source })
        $payload = Get-PcaiHealthPayload -File $files
        $bin = Join-Path $target $payload.Version
        Publish-PcaiHealthPayload -Root $repoRoot -Directory $bin -Payload $payload
        $paths = @(Get-ChildItem -LiteralPath $bin -File -Force | Sort-Object Name | ForEach-Object FullName)
        $before = @(Get-FileHash -LiteralPath $paths).Hash
        $denied = if ($Leaf) { Join-Path $bin $Leaf } else { $bin }
        Mock Test-PcaiSystemTrustedPath { $false } -ParameterFilter { $Path -eq $denied }
        { Install-PcaiHealthWindows -Root $repoRoot -Target $target -Components @('LinkHealth') -SystemTask | Out-Null } |
            Should -Throw '*Cannot use health payload*'
        @(Get-FileHash -LiteralPath $paths).Hash | Should -Be $before
        Should -Invoke Register-ScheduledTask -Times 0 -Exactly
    }

    # Protects: a write-restricted parent holds the SYSTEM payload while it is staged.
    # Detects: treating permission to create children as safe for a staging parent.
    # Needs: Windows and mocked task and ACL providers.
    # Breadcrumb: Install-PcaiLinkHealthTrigger.ps1::Install-PcaiHealthWindows.
    It 'refuses a SYSTEM staging parent that allows other accounts to create children' -Skip:(-not $IsWindows) {
        Mock Get-ScheduledTask {}
        Mock Register-ScheduledTask {}
        Mock Get-Acl { [pscustomobject]@{} | Add-Member -MemberType ScriptMethod -Name GetOwner -Value { [pscustomobject]@{ Value = 'S-1-5-32-544' } } -PassThru }
        Mock New-PcaiProtectedDirectory { $null = New-Item -ItemType Directory -Force -Path $Path }
        Mock Test-PcaiSystemTrustedPath { $true }
        Mock Test-PcaiSystemTrustedPath { $false } -ParameterFilter { $Path -eq $usb4Root -and -not $AncestorOnly }
        Mock Protect-PcaiSystemFile {}
        $usb4Root = Join-Path $TestDrive 'writable-usb4'
        $null = New-Item -ItemType Directory -Path $usb4Root
        $target = Join-Path $usb4Root 'link-health/bin'
        { Install-PcaiHealthWindows -Root $repoRoot -Target $target -Components @('LinkHealth') -SystemTask } |
            Should -Throw '*staging parent*'
        @(Get-ChildItem -LiteralPath $usb4Root -Force).Count | Should -Be 0
        Should -Invoke Register-ScheduledTask -Times 0 -Exactly
    }

    # Protects: a running SYSTEM observer never sees the partial payload or a premature task update.
    # Detects: staging under link-health, publishing before ACL protection, or registering before publication.
    # Needs: Windows, temporary storage and mocked task and ACL providers.
    # Breadcrumb: Install-PcaiLinkHealthTrigger.ps1::Publish-PcaiHealthPayload.
    It 'protects the complete SYSTEM stage outside link-health before registering its task' -Skip:(-not $IsWindows) {
        Mock Get-ScheduledTask {}
        Mock Register-ScheduledTask {
            @(Get-ChildItem -LiteralPath $target -Directory | Where-Object Name -ne 'backup').Count | Should -Be 1
            [IO.File]::Exists((Join-Path $target "$expectedVersion/manifest.json")) | Should -BeTrue
            Should -Invoke Protect-PcaiSystemFile -Times 1 -Exactly -ParameterFilter { $Directory -like "$usb4Root*stage-*" }
        }
        Mock Get-Acl { [pscustomobject]@{} | Add-Member -MemberType ScriptMethod -Name GetOwner -Value { [pscustomobject]@{ Value = 'S-1-5-32-544' } } -PassThru }
        Mock New-PcaiProtectedDirectory { $null = New-Item -ItemType Directory -Force -Path $Path }
        Mock Test-PcaiSystemTrustedPath { $true }
        Mock Protect-PcaiSystemFile {
            if ((Split-Path -Leaf $Directory) -like '.pcai-health-stage-*') {
                (Split-Path -Parent $Directory) | Should -BeExactly $usb4Root
                @(Get-ChildItem -LiteralPath $Directory -File).Name | Should -Contain 'manifest.json'
                Test-Path -LiteralPath (Join-Path $target $expectedVersion) | Should -BeFalse
            }
        }
        $usb4Root = Join-Path $TestDrive 'protected-usb4'
        $target = Join-Path $usb4Root 'link-health/bin'
        $files = @(Get-PcaiHealthFile -Root $repoRoot -Components @('LinkHealth') | Where-Object { Test-Path -LiteralPath $_.Source })
        $expectedVersion = (Get-PcaiHealthPayload -File $files).Version
        Install-PcaiHealthWindows -Root $repoRoot -Target $target -Components @('LinkHealth') -SystemTask | Out-Null
        Should -Invoke Register-ScheduledTask -Times 1 -Exactly
    }
}

Describe 'Health payload publication' -Tag 'Unit', 'Portable' {
    # Protects: reinstall keeps live bytes and their original provenance.
    # Detects: writing an existing content version while a task can be running.
    # Needs: Windows and mocked scheduled task operations.
    # Breadcrumb: Install-PcaiLinkHealthTrigger.ps1::Install-PcaiHealthWindows.
    It 'reuses a matching installed payload without opening its files for writing' -Skip:(-not $IsWindows) {
        Mock Get-ScheduledTask {}
        Mock Register-ScheduledTask {}
        $target = Join-Path $TestDrive 'repeat-install'
        Install-PcaiHealthWindows -Root $repoRoot -Target $target -Components @('LinkHealth') | Out-Null
        $bin = Get-ChildItem -LiteralPath $target -Directory | Where-Object Name -ne 'backup'
        $payload = Join-Path $bin.FullName 'Invoke-PcaiLinkHealth.ps1'
        $manifest = Join-Path $bin.FullName 'manifest.json'
        $before = Get-Content -LiteralPath $manifest -Raw
        $held = [IO.File]::Open($payload, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
        try {
            { Install-PcaiHealthWindows -Root $repoRoot -Target $target -Components @('LinkHealth') | Out-Null } |
                Should -Not -Throw
        } finally { $held.Dispose() }
        Get-Content -LiteralPath $manifest -Raw | Should -BeExactly $before
    }

    # Protects: the Linux directory identity describes the bytes systemd will execute.
    # Detects: separate versions for CRLF and LF copies of identical Linux payloads.
    # Needs: PowerShell, owned temporary files and the write-free Linux installer plan.
    # Breadcrumb: Install-PcaiLinkHealthTrigger.ps1::Install-PcaiHealthLinux.
    It 'plans the same Linux version for LF and CRLF source bytes' {
        $root = Join-Path $TestDrive 'newline-source'
        $source = Join-Path $root 'Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1'
        $null = New-Item -ItemType Directory -Force -Path (Split-Path -Parent $source)
        $target = Join-Path $TestDrive 'newline-target'
        $lf = [string][char]10
        $crlf = [string][char]13 + $lf
        [IO.File]::WriteAllText($source, ('one' + $lf + 'two' + $lf))
        $first = @(Install-PcaiHealthLinux -Root $root -Target $target -Components @('ToolingHealth') -IsDryRun)
        [IO.File]::WriteAllText($source, ('one' + $crlf + 'two' + $crlf))
        $second = @(Install-PcaiHealthLinux -Root $root -Target $target -Components @('ToolingHealth') -IsDryRun)
        $second[0] | Should -BeExactly $first[0]
        Test-Path -LiteralPath $target | Should -BeFalse
    }

    # Protects: executable bytes, manifest integrity and preservation of conflicting payloads.
    # Detects: stale source rereads, lost execute mode, or writing over a damaged version.
    # Needs: Linux PowerShell and a user-owned temporary filesystem with Unix file modes.
    # Breadcrumb: Install-PcaiLinkHealthTrigger.ps1::Publish-PcaiHealthPayload.
    It 'publishes the captured Linux bytes once and preserves a damaged version' -Skip:(-not $IsLinux) {
        $target = Join-Path $TestDrive 'linux-publish'
        $null = New-Item -ItemType Directory -Path $target
        $source = Join-Path $TestDrive 'source.sh'
        [IO.File]::WriteAllText($source, "#!/bin/sh`r`nexit 0`r`n")
        $payload = Get-PcaiHealthPayload -File @([pscustomobject]@{ Name = 'monitor.sh'; Source = $source }) -NormalizeText
        $bin = Join-Path $target $payload.Version
        [IO.File]::WriteAllText($source, "#!/bin/sh`nexit 1`n")
        Publish-PcaiHealthPayload -Root $repoRoot -Directory $bin -Payload $payload
        $installed = Join-Path $bin 'monitor.sh'
        $manifest = Join-Path $bin 'manifest.json'
        [IO.File]::ReadAllText($installed) | Should -BeExactly "#!/bin/sh`nexit 0`n"
        & $installed
        $LASTEXITCODE | Should -Be 0
        $before = Get-Content -LiteralPath $manifest -Raw
        Publish-PcaiHealthPayload -Root $repoRoot -Directory $bin -Payload $payload
        Get-Content -LiteralPath $manifest -Raw | Should -BeExactly $before
        [IO.File]::WriteAllText($installed, 'damaged')
        { Publish-PcaiHealthPayload -Root $repoRoot -Directory $bin -Payload $payload } | Should -Throw '*payload*'
        [IO.File]::ReadAllText($installed) | Should -BeExactly 'damaged'
        @(Get-ChildItem -LiteralPath $target -Force).Name | Should -Be $payload.Version
    }
}

Describe 'SYSTEM install and restore trust the whole ancestor chain' -Tag 'Unit' {
    It 'refuses a SYSTEM install root under a directory the user owns' -Skip:(-not $IsWindows) {
        Mock Get-ScheduledTask { }
        Mock Register-ScheduledTask { }
        Mock New-PcaiProtectedDirectory { $null = New-Item -ItemType Directory -Force -Path $Path }
        # Only the last three levels look admin-owned; TestDrive (a user profile path) does not.
        Mock Get-Acl {
            [pscustomobject]@{} | Add-Member -MemberType ScriptMethod -Name GetOwner -Value { [pscustomobject]@{ Value = 'S-1-5-32-544' } } -PassThru |
                Add-Member -MemberType ScriptMethod -Name GetAccessRules -Value { @() } -PassThru
        } -ParameterFilter { $LiteralPath -like '*pcai-usb4*' }
        Mock Resolve-PcaiSystemPwsh { Join-Path $env:ProgramFiles 'PowerShell/7/pwsh.exe' }
        $target = Join-Path $TestDrive 'staging/pcai-usb4/link-health/bin'
        { Install-PcaiHealthWindows -Root $repoRoot -Target $target -Components @('LinkHealth') -SystemTask } | Should -Throw '*not trusted for a SYSTEM task*'
        Should -Invoke Register-ScheduledTask -Times 0 -Exactly
        # The ancestor check runs before any directory is created or re-permissioned (codex review of #344 at 77bcc55c).
        Should -Invoke New-PcaiProtectedDirectory -Times 0 -Exactly
    }
    # Protects: the SYSTEM task never runs an interpreter a standard user can replace. Detects: the
    # task registered with $PSHOME\pwsh.exe from a per-user or portable install (codex review of
    # #344 at 45700340; dtm-p1gen9's $PSHOME grants Authenticated Users Modify). Needs: a pwsh.exe
    # under TestDrive, which the test user owns. Breadcrumb: Resolve-PcaiSystemPwsh.
    It 'refuses a SYSTEM install when no candidate interpreter is admin-owned and protected' -Skip:(-not $IsWindows) {
        $userPwsh = Join-Path $TestDrive 'portable/pwsh.exe'
        $null = New-Item -ItemType File -Force -Path $userPwsh
        { Resolve-PcaiSystemPwsh -Candidate @($userPwsh, (Join-Path $TestDrive 'missing/pwsh.exe')) } |
            Should -Throw '*No PowerShell 7 is trusted to run as SYSTEM*portable*absent*'
        Mock Get-ScheduledTask { }
        Mock Register-ScheduledTask { }
        Mock Resolve-PcaiSystemPwsh { throw 'No PowerShell 7 is trusted to run as SYSTEM: test' }
        { Install-PcaiHealthWindows -Root $repoRoot -Target (Join-Path $TestDrive 'dry/bin') -Components @('LinkHealth') -SystemTask -IsDryRun } |
            Should -Throw '*No PowerShell 7 is trusted*'
        Should -Invoke Register-ScheduledTask -Times 0 -Exactly
        # A real install refuses before it creates, protects or rebuilds any directory, so an
        # existing install (and a task pointing into it) is left as it was.
        Mock New-PcaiProtectedDirectory { }
        $target = Join-Path $TestDrive 'real/pcai-usb4/link-health/bin'
        { Install-PcaiHealthWindows -Root $repoRoot -Target $target -Components @('LinkHealth') -SystemTask } |
            Should -Throw '*No PowerShell 7 is trusted*'
        Should -Invoke New-PcaiProtectedDirectory -Times 0 -Exactly
        Test-Path -LiteralPath (Join-Path $TestDrive 'real') | Should -BeFalse
    }
    # Protects: SYSTEM interpreter selection requires trust in both the binary and its runtime
    # directory. Detects: accepting either partially trusted candidate or skipping the first fully
    # trusted one. Needs: temporary files and exact path responses. Breadcrumb: Resolve-PcaiSystemPwsh.
    It 'uses the first candidate whose executable and directory are trusted' -Skip:(-not $IsWindows) {
        $fileOnly = Join-Path $TestDrive 'a/pwsh.exe'
        $directoryOnly = Join-Path $TestDrive 'b/pwsh.exe'
        $firstTrusted = Join-Path $TestDrive 'd/pwsh.exe'
        $laterTrusted = Join-Path $TestDrive 'c/pwsh.exe'
        $candidates = @($fileOnly, $directoryOnly, $firstTrusted, $laterTrusted)
        $null = New-Item -ItemType File -Force -Path $candidates
        Mock Test-PcaiSystemTrustedPath {
            [IO.Path]::GetRelativePath($TestDrive, $Path) -in @('a\pwsh.exe', 'b', 'c', 'c\pwsh.exe', 'd', 'd\pwsh.exe')
        }
        Resolve-PcaiSystemPwsh -Candidate $candidates | Should -Be $firstTrusted
    }
    It 'refuses a SYSTEM install whose link-health root holds a planted state file' -Skip:(-not $IsWindows) {
        Mock Get-ScheduledTask { }
        Mock Register-ScheduledTask { }
        Mock Resolve-PcaiSystemPwsh { Join-Path $env:ProgramFiles 'PowerShell/7/pwsh.exe' }
        Mock New-PcaiProtectedDirectory { $null = New-Item -ItemType Directory -Force -Path $Path }
        Mock Get-Acl { [pscustomobject]@{} | Add-Member -MemberType ScriptMethod -Name GetOwner -Value { [pscustomobject]@{ Value = 'S-1-5-32-544' } } -PassThru }
        Mock Test-PcaiSystemTrustedPath { $Path -notlike '*last-run.txt' }
        $linkRoot = Join-Path $TestDrive 'planted/pcai-usb4/link-health'
        $null = New-Item -ItemType Directory -Force -Path $linkRoot
        Set-Content -LiteralPath (Join-Path $linkRoot 'last-run.txt') -Value 'planted'
        { Install-PcaiHealthWindows -Root $repoRoot -Target (Join-Path $linkRoot 'bin') -Components @('LinkHealth') -SystemTask } |
            Should -Throw '*holds entries that are not admin-owned and protected*last-run.txt*'
        Should -Invoke Register-ScheduledTask -Times 0 -Exactly
    }
    # Protects: -System never changes ACLs on or deletes through a planted backup junction. Detects:
    # bin\backup excluded from the planted-entry scan, then protected and cleaned (codex review of #344
    # at 4ec06bb1). Needs: a real junction under TestDrive pointing at an outside directory.
    It 'refuses a SYSTEM install whose backup directory is a planted junction' -Skip:(-not $IsWindows) {
        Mock Get-ScheduledTask { }
        Mock Register-ScheduledTask { }
        Mock Resolve-PcaiSystemPwsh { Join-Path $env:ProgramFiles 'PowerShell/7/pwsh.exe' }
        Mock New-PcaiProtectedDirectory { $null = New-Item -ItemType Directory -Force -Path $Path }
        Mock Get-Acl { [pscustomobject]@{} | Add-Member -MemberType ScriptMethod -Name GetOwner -Value { [pscustomobject]@{ Value = 'S-1-5-32-544' } } -PassThru }
        # Everything is trusted except a reparse point, as the real check decides.
        Mock Test-PcaiSystemTrustedPath { -not ((Get-Item -LiteralPath $Path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) }
        $outside = Join-Path $TestDrive 'outside'
        $null = New-Item -ItemType Directory -Force -Path $outside
        Set-Content -LiteralPath (Join-Path $outside 'victim.txt') -Value 'keep'
        $target = Join-Path $TestDrive 'junction/pcai-usb4/link-health/bin'
        $null = New-Item -ItemType Directory -Force -Path $target
        $null = New-Item -ItemType Junction -Path (Join-Path $target 'backup') -Target $outside
        { Install-PcaiHealthWindows -Root $repoRoot -Target $target -Components @('LinkHealth') -SystemTask } |
            Should -Throw '*holds entries that are not admin-owned and protected*backup*'
        Should -Invoke New-PcaiProtectedDirectory -Times 0 -Exactly -ParameterFilter { $Path -like '*backup' }
        Test-Path -LiteralPath (Join-Path $outside 'victim.txt') | Should -BeTrue
        Should -Invoke Register-ScheduledTask -Times 0 -Exactly
    }
    It 'does not restore a SYSTEM baseline that is not admin-owned and protected' -Skip:(-not $IsWindows) {
        Mock Get-ScheduledTask { [pscustomobject]@{ TaskName = 'LinkHealthSystem' } }
        Mock Unregister-ScheduledTask { }
        Mock Register-ScheduledTask { }
        $target = Join-Path $TestDrive 'restore'
        $null = New-Item -ItemType Directory -Force -Path (Join-Path $target 'backup')
        Set-Content -LiteralPath (Join-Path $target 'backup/LinkHealthSystem.baseline.xml') -Value '<Task>planted</Task>'
        $out = Install-PcaiHealthWindows -Root $repoRoot -Target $target -Components @('LinkHealth') -SystemTask -Remove -RestoreSaved
        ($out -join ' ') | Should -Match 'refusing to restore LinkHealthSystem'
        Should -Invoke Register-ScheduledTask -Times 0 -Exactly
    }
}

Describe 'Uninstall -Restore returns the pre-install definition' -Tag 'Unit' {
    It 'restores the baseline captured by the first install, not a later copy of the health task' -Skip:(-not $IsWindows) {
        # Mock bodies do not share this test's script scope, so the fake task store is global. Get-ScheduledTask
        # binds -TaskName as string[], hence the [string] casts.
        $global:PcaiTestTasks = @{ LinkHealth = '<Task>owner original</Task>' }
        try {
            Mock Get-ScheduledTask { if ($global:PcaiTestTasks.ContainsKey([string]$TaskName)) { [pscustomobject]@{ TaskName = [string]$TaskName } } }
            Mock Export-ScheduledTask { $global:PcaiTestTasks[[string]$TaskName] }
            Mock Register-ScheduledTask { $global:PcaiTestTasks[$TaskName] = $Xml }
            Mock Unregister-ScheduledTask { $global:PcaiTestTasks.Remove([string]$TaskName) }
            Mock Start-ScheduledTask { }
            $target = Join-Path $TestDrive 'health-bin'
            Install-PcaiHealthWindows -Root $repoRoot -Target $target -Components @('LinkHealth') | Out-Null
            Install-PcaiHealthWindows -Root $repoRoot -Target $target -Components @('LinkHealth') | Out-Null
            $global:PcaiTestTasks['LinkHealth'] | Should -Match 'PC-AI USB4 link health'
            Install-PcaiHealthWindows -Root $repoRoot -Target $target -Components @('LinkHealth') -Remove -RestoreSaved | Out-Null
            $global:PcaiTestTasks['LinkHealth'].Trim() | Should -Be '<Task>owner original</Task>'
        } finally { Remove-Variable -Name PcaiTestTasks -Scope Global -ErrorAction SilentlyContinue }
    }
}

Describe 'A health task registered before baselines existed is not a baseline' -Tag 'Unit' {
    It 'records .none when the existing task is this installer''s own' -Skip:(-not $IsWindows) {
        Mock Get-ScheduledTask { [pscustomobject]@{ TaskName = 'LinkHealth'; Description = 'PC-AI USB4 link health (read-only): logon' } }
        Mock Export-ScheduledTask { '<Task>ours</Task>' }
        Mock Register-ScheduledTask { }
        Mock Start-ScheduledTask { }
        $target = Join-Path $TestDrive 'own'
        Install-PcaiHealthWindows -Root $repoRoot -Target $target -Components @('LinkHealth') | Out-Null
        Test-Path -LiteralPath (Join-Path $target 'backup/LinkHealth.baseline.xml') | Should -BeFalse
        Test-Path -LiteralPath (Join-Path $target 'backup/LinkHealth.baseline.none') | Should -BeTrue
    }
}

Describe 'Help switches (AGENTS.md: -h and --help)' -Tag 'Unit', 'Portable' {
    It 'prints the comment-based help for <Flag> on <Script>' -ForEach @(
        @{ Script = 'Invoke-PcaiLinkHealth.ps1'; Flag = '-h' }, @{ Script = 'Invoke-PcaiLinkHealth.ps1'; Flag = '--help' },
        @{ Script = 'Install-PcaiLinkHealthTrigger.ps1'; Flag = '-h' }, @{ Script = 'Install-PcaiLinkHealthTrigger.ps1'; Flag = '--help' }
    ) {
        # The help block is only found when a blank line separates it from #Requires; without
        # it, Get-Help prints just the syntax line.
        $path = Join-Path $repoRoot "Tools/SystemScripts/Networking/$Script"
        $out = & (Join-Path $PSHOME 'pwsh') -NoProfile -NonInteractive -File $path $Flag 2>&1 | Out-String
        $LASTEXITCODE | Should -Be 0
        $out | Should -Match 'SYNOPSIS'
    }
    It 'rejects an unknown argument instead of ignoring it' {
        $path = Join-Path $repoRoot 'Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1'
        $out = & (Join-Path $PSHOME 'pwsh') -NoProfile -NonInteractive -File $path --bogus 2>&1 | Out-String
        $out | Should -Match 'Unknown arguments: --bogus'
    }
}

Describe 'Service recovery leaves disabled and mutating tasks alone' -Tag 'Unit', 'Portable' {
    It 'restarts only an allow-listed, enabled observer that last failed' {
        $services = @(
            [pscustomobject]@{ Name = '\PC-AI\Configure-ThunderboltSwitchRoutes'; Kind = 'ScheduledTask'; State = 'Ready'; LastResult = 1 },
            [pscustomobject]@{ Name = '\PC-AI\Usb4PeerNetwork'; Kind = 'ScheduledTask'; State = 'Ready'; LastResult = 2 },
            [pscustomobject]@{ Name = '\PC-AI\Other'; Kind = 'ScheduledTask'; State = 'Disabled'; LastResult = 1 })
        $services[0] | Add-Member -NotePropertyName Action -NotePropertyValue 'pwsh.exe -NoProfile -File C:\ProgramData\pcai-usb4\observer\Get-Usb4Observation.ps1 -Observe'
        $d = Get-PcaiServiceRecoveryPlan -Service $services -AllowList @('\PC-AI\Configure-ThunderboltSwitchRoutes', '\PC-AI\Other')
        ($d | Where-Object Name -eq '\PC-AI\Configure-ThunderboltSwitchRoutes').Decision | Should -Be 'Restart'
        ($d | Where-Object Name -eq '\PC-AI\Usb4PeerNetwork').Decision | Should -Be 'ReportOnly'
        ($d | Where-Object Name -eq '\PC-AI\Other').Decision | Should -Be 'LeaveDisabled'
    }
    # Protects: recovery never starts a task that can change the network. Detects: restarting an
    # allow-listed task by name alone when its action runs -Apply or the startup coordinator, which
    # applies the enrolled controller (codex review of #344 at c463db6d). Needs: Windows and synthetic tasks.
    # Breadcrumb: Invoke-PcaiLinkHealth.ps1::Invoke-PcaiServiceRecovery.
    It 'leaves an allow-listed task alone when its action is <Name>' -Skip:(-not $IsWindows) -ForEach @(
        @{ Name = 'an -Apply run'; Action = 'pwsh.exe -File C:\x\Configure-ThunderboltSwitchRoutes.ps1 -Apply' }
        @{ Name = 'the startup coordinator'; Action = 'pwsh.exe -File C:\x\Invoke-ThunderboltStartup.ps1' }
        @{ Name = 'unknown'; Action = '' }
    ) {
        Mock Start-ScheduledTask { }
        $svc = [pscustomobject]@{ Name = '\PC-AI\Configure-ThunderboltSwitchRoutes'; Kind = 'ScheduledTask'; State = 'Ready'; LastResult = 1; Action = $Action }
        $d = Get-PcaiServiceRecoveryPlan -Service @($svc) -AllowList @('\PC-AI\Configure-ThunderboltSwitchRoutes')
        $d[0].Decision | Should -Be 'MutatingAction'
        (Invoke-PcaiServiceRecovery -Decision $d).Count | Should -Be 0
        Should -Invoke Start-ScheduledTask -Times 0 -Exactly
    }
    It 'no longer allow-lists Configure-ThunderboltSwitchRoutes by default' {
        (Read-PcaiLinkHealthConfig -Path (Join-Path $TestDrive 'absent.json') -Root $TestDrive).restartAllowList | Should -Not -Contain '\PC-AI\Configure-ThunderboltSwitchRoutes'
    }
}

Describe 'Notification fingerprint' -Tag 'Unit', 'Portable' {
    It 'ignores timestamps and changes with the state' {
        $base = [ordered]@{ state = 'InSync'; severity = 'ok'; adapters = @(New-TestAdapter); comparison = [pscustomobject]@{ Findings = @() }
            reachability = @(); services = @(); plan = [ordered]@{ planId = 'p'; validity = 'Fresh' }; evaluatedAtUtc = '2026-11-21T00:00:00Z' }
        $a = Get-PcaiLinkHealthFingerprint -Status ([pscustomobject]$base)
        $base.evaluatedAtUtc = '2026-11-22T00:00:00Z'
        Get-PcaiLinkHealthFingerprint -Status ([pscustomobject]$base) | Should -Be $a
        $base.state = 'Drift'
        Get-PcaiLinkHealthFingerprint -Status ([pscustomobject]$base) | Should -Not -Be $a
    }
}

Describe 'Process exit code' -Tag 'Unit', 'Portable' {
    # Protects: the exit-code contract. The command line keeps 0 ok / 2 warn; a scheduled task passes
    #           -ExitZeroOnWarning so a link that is merely not in sync is not a failed task run.
    # Detects: a scheduled task that reports 0x2 on every run, or a switch that also hides an ok/warn difference
    #          on the command line.
    # Needs: PowerShell only. Breadcrumb: Invoke-PcaiLinkHealth.ps1::Get-PcaiLinkHealthExitCode.
    It 'returns <Code> for severity <Severity> with ExitZeroOnWarning=<Zero>' -ForEach @(
        @{ Severity = 'ok'; Zero = $false; Code = 0 }, @{ Severity = 'warn'; Zero = $false; Code = 2 },
        @{ Severity = 'ok'; Zero = $true; Code = 0 }, @{ Severity = 'warn'; Zero = $true; Code = 0 }
    ) {
        Get-PcaiLinkHealthExitCode -Severity $Severity -ExitZeroOnWarning:$Zero | Should -Be $Code
    }
    # Protects: the registrations actually pass the switch, so the contract above reaches Task Scheduler.
    # Detects: an installer edit that drops the switch from any of LinkHealth, LinkHealthSystem, or ToolingHealth.
    # Needs: synthetic task XML. Breadcrumb: Install-PcaiLinkHealthTrigger.ps1::Get-PcaiTaskSpec.
    It 'passes -ExitZeroOnWarning in the LinkHealth, LinkHealthSystem and ToolingHealth task arguments' {
        $user = Get-PcaiTaskSpec -BinDir $TestDrive -Pwsh 'C:\pwsh.exe' -UserId 'HOST\user' -Components @('LinkHealth', 'ToolingHealth')
        $system = Get-PcaiTaskSpec -BinDir $TestDrive -Pwsh 'C:\pwsh.exe' -UserId 'HOST\user' -Components @('LinkHealth') -SystemTask
        $fallback = Get-PcaiTaskSpec -BinDir $TestDrive -Pwsh 'C:\pwsh.exe' -UserId 'HOST\user' -Components @('ToolingHealth') -LogonType InteractiveToken
        $allSpecs = @($user) + @($system) + @($fallback)
        $allSpecs.Count | Should -Be 4
        foreach ($spec in $allSpecs) {
            ([xml]($spec.Xml -replace 'encoding="UTF-16"', '')).Task.Actions.Exec.Arguments | Should -Match '-ExitZeroOnWarning' -Because "$($spec.Name) must pass -ExitZeroOnWarning"
        }
    }
    # Protects: the script's final `exit` expression, which no other test runs (the script body is skipped when
    #           the file is dot-sourced). A syntax slip there, such as an unparenthesized cast in a switch
    #           argument, fails only in the scheduled task.
    # Detects: the final exit not mapping an untrusted-root warn to 2 under -ExitZeroOnWarning, or a warn to 0.
    # Needs: the script's AST; the exit expression is evaluated with a stand-in status object.
    #        Positive control: the same expression returns 0 for a persisted warn and for ok.
    It 'evaluates the final exit expression to the contract in every case' -ForEach @(
        @{ Severity = 'warn'; Untrusted = $true; Zero = $true; Code = 2 }
        @{ Severity = 'warn'; Untrusted = $false; Zero = $true; Code = 0 }
        @{ Severity = 'warn'; Untrusted = $false; Zero = $false; Code = 2 }
        @{ Severity = 'ok'; Untrusted = $false; Zero = $true; Code = 0 }
    ) {
        $path = Join-Path $repoRoot 'Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1'
        $ast = [System.Management.Automation.Language.Parser]::ParseFile($path, [ref]$null, [ref]$null)
        $exits = @($ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.ExitStatementAst] -and $n.Pipeline -and $n.Pipeline.Extent.Text -match 'Get-PcaiLinkHealthExitCode' }, $true))
        $exits.Count | Should -Be 1
        $statusObject = [pscustomobject]@{ severity = $Severity; untrustedRoot = $Untrusted }
        $ExitZeroOnWarning = [switch]$Zero
        & ([scriptblock]::Create($exits[0].Pipeline.Extent.Text)) | Should -Be $Code
    }
    # Protects: the owner requirement that a failure never becomes silent. An untrusted status root makes the
    #           elevated Apply run write no status.json, history or bus post, so the nonzero task result is the
    #           only alert left; -ExitZeroOnWarning must not turn it into 0x0 (gemini review of #581 at 7cb18be3).
    # Detects: the switch downgrading every warn, including the one raised because nothing could be persisted.
    # Needs: PowerShell only. Positive control: the same warn without the flag still maps to 0 under the switch.
    It 'keeps a nonzero exit for an untrusted status root even with ExitZeroOnWarning' {
        Get-PcaiLinkHealthExitCode -Severity 'warn' -ExitZeroOnWarning -UntrustedRoot | Should -Be 2
        Get-PcaiLinkHealthExitCode -Severity 'warn' -UntrustedRoot | Should -Be 2
        Get-PcaiLinkHealthExitCode -Severity 'warn' -ExitZeroOnWarning | Should -Be 0
    }
}

Describe 'Trigger definitions' -Tag 'Unit', 'Portable' {
    # Protects: event coverage, least privilege and Normal scheduling for the per-user observer.
    # Detects: missing or mutating triggers, a privileged task principal or BelowNormal priority.
    # Needs: PowerShell and synthetic task XML. Breadcrumb: Install-PcaiLinkHealthTrigger.ps1::Get-PcaiTaskSpec.
    It 'registers the user task least-privileged with logon, USB4, network, resume and periodic triggers' {
        $spec = Get-PcaiTaskSpec -BinDir $TestDrive -Pwsh 'C:\pwsh.exe' -UserId 'HOST\user' -Components @('LinkHealth')
        $xml = [xml]($spec[0].Xml -replace 'encoding="UTF-16"', '')
        $spec[0].Name | Should -Be 'LinkHealth'
        $xml.Task.Principals.Principal.RunLevel | Should -Be 'LeastPrivilege'
        $xml.Task.Principals.Principal.LogonType | Should -Be 'S4U'
        $xml.Task.Settings.MultipleInstancesPolicy | Should -Be 'IgnoreNew'
        [int]$xml.Task.Settings.Priority | Should -Be 6
        $xml.Task.Triggers.LogonTrigger.UserId | Should -Be 'HOST\user'
        $sub = $xml.Task.Triggers.EventTrigger.Subscription
        foreach ($id in 10000, 10001, 400, 410, 1010) { $sub | Should -Match "EventID=$id\b" }
        $sub | Should -Match 'Power-Troubleshooter'
        $xml.Task.Triggers.TimeTrigger.Repetition.Interval | Should -Be 'PT30M'
        $xml.Task.Triggers.InnerXml | Should -Not -Match 'BootTrigger'
        $xml.Task.Actions.Exec.Arguments | Should -Not -Match '-Mode Apply'
    }
    # Protects: Normal scheduling and desktop fallback for hosts missing S4U rights.
    # Detects: losing the caller's logon type or falling back to BelowNormal priority.
    # Needs: PowerShell and synthetic task XML.
    # Breadcrumb: Install-PcaiLinkHealthTrigger.ps1::Get-PcaiTaskSpec.
    It 'can build the interactive-token fallback for hosts without the batch logon right' {
        $spec = Get-PcaiTaskSpec -BinDir $TestDrive -Pwsh 'C:\pwsh.exe' -UserId 'HOST\user' -Components @('ToolingHealth') -LogonType InteractiveToken
        $xml = [xml]($spec[0].Xml -replace 'encoding="UTF-16"', '')
        $spec[0].Name | Should -Be 'ToolingHealth'
        $xml.Task.Principals.Principal.LogonType | Should -Be 'InteractiveToken'
        [int]$xml.Task.Settings.Priority | Should -Be 6
    }
    # Protects: boot-time Normal scheduling and recovery scoped to the opt-in SYSTEM principal.
    # Detects: losing the SYSTEM principal, delay, Apply mode or Normal priority.
    # Needs: PowerShell and synthetic task XML.
    # Breadcrumb: Install-PcaiLinkHealthTrigger.ps1::Get-PcaiTaskSpec.
    It 'gives only the owner''s SYSTEM task a boot trigger and Apply mode' {
        $spec = Get-PcaiTaskSpec -BinDir $TestDrive -Pwsh 'C:\pwsh.exe' -UserId 'HOST\user' -Components @('LinkHealth') -SystemTask
        $xml = [xml]($spec[0].Xml -replace 'encoding="UTF-16"', '')
        $spec[0].Name | Should -Be 'LinkHealthSystem'
        $xml.Task.Principals.Principal.UserId | Should -Be 'S-1-5-18'
        [int]$xml.Task.Settings.Priority | Should -Be 6
        $xml.Task.Triggers.BootTrigger.Delay | Should -Be 'PT1M'
        $xml.Task.Actions.Exec.Arguments | Should -Match '-Mode Apply'
    }
    # Protects: existing XML builder callers retain the Task Scheduler default priority.
    # Detects: unconditionally raising all tasks instead of the specific watchdog definitions.
    # Needs: PowerShell and a synthetic task action.
    # Breadcrumb: Install-PcaiLinkHealthTrigger.ps1::New-PcaiTaskXml.
    It 'keeps priority 7 for task XML without an explicit priority' {
        $xml = [xml](New-PcaiTaskXml -Description 'Fixture' -Command 'pwsh.exe' -Arguments '-File fixture.ps1' -Principal User -UserId 'HOST\user')
        [int]$xml.Task.Settings.Priority | Should -Be 7
    }
    # Protects: the XML builder accepts only Task Scheduler priorities 0 through 10.
    # Detects: emitting an invalid task priority or silently coercing a bad input.
    # Needs: PowerShell and a synthetic task action.
    # Breadcrumb: Install-PcaiLinkHealthTrigger.ps1::New-PcaiTaskXml.
    It 'rejects a scheduler priority outside the XML range' {
        { New-PcaiTaskXml -Description 'Fixture' -Command 'pwsh.exe' -Arguments '-File fixture.ps1' -Principal User -UserId 'HOST\user' -Priority 11 } |
            Should -Throw -ErrorId 'ParameterArgumentValidationError,New-PcaiTaskXml'
    }
    It 'writes systemd user units that treat exit 2 as a finding, not a failure' {
        $units = Get-PcaiSystemdUnit -BinDir '/opt/x' -Pwsh '/usr/bin/pwsh' -Components @('LinkHealth', 'ToolingHealth')
        $units.Keys | Should -Contain 'pcai-link-health-monitor.service'
        $units['pcai-link-health.service'] | Should -Match 'SuccessExitStatus=2'
        $units['pcai-tooling-health.service'] | Should -Match 'Environment=PATH=%h/.local/bin:%h/bin:'
        $units['pcai-link-health.timer'] | Should -Match 'OnUnitActiveSec=30min'
        $units['pcai-tooling-health.timer'] | Should -Match 'OnUnitActiveSec=4h'
    }
    # Protects: new source content selects a new version.
    # Detects: overwriting a version when only file bytes change.
    # Needs: PowerShell and an isolated temporary file.
    # Breadcrumb: Install-PcaiLinkHealthTrigger.ps1::Get-PcaiHealthPayload.
    It 'keys the install directory on file content' {
        $f = Join-Path $TestDrive 'a.ps1'
        'one' | Set-Content -LiteralPath $f
        $files = @([pscustomobject]@{ Name = 'a.ps1'; Source = $f })
        $v1 = (Get-PcaiHealthPayload -File $files).Version
        'two' | Set-Content -LiteralPath $f
        (Get-PcaiHealthPayload -File $files).Version | Should -Not -Be $v1
    }
    It 'keeps the Linux monitor script valid bash' -Skip:(-not (Get-Command bash -ErrorAction SilentlyContinue)) {
        $script = Join-Path $repoRoot 'Tools/SystemScripts/Networking/pcai-link-health-monitor.sh'
        & bash -n $script
        $LASTEXITCODE | Should -Be 0
    }
}

# Protects: a Linux install that could not activate its units fails. Detects: systemctl failures
# (no user manager, a unit that will not start) followed by "enabled" and a successful install
# (codex review of #344 at 77bcc55c). Needs: systemctl replaced by a function that sets the exit
# code, so it runs on any host and touches no real user manager.
Describe 'systemd activation checks every systemctl exit status' -Tag 'Unit', 'Portable' {
    BeforeAll {
        if (-not (Get-Command systemctl -CommandType Function -ErrorAction SilentlyContinue)) {
            function global:systemctl { $global:LASTEXITCODE = 0 }
        }
        $script:Units = @('pcai-link-health.service', 'pcai-link-health.timer', 'pcai-link-health-monitor.service')
    }
    AfterAll { Remove-Item -LiteralPath Function:\systemctl -ErrorAction SilentlyContinue }
    It 'enables the timer and the monitor when every call succeeds, passing every argument' {
        # Each call's full argument list is recorded, so a flag or unit name that failed to reach
        # systemctl fails here (codex review of #344 at 87305579 suspected exactly that).
        $global:PcaiTestCalls = [Collections.Generic.List[string]]::new()
        try {
            Mock systemctl { $global:PcaiTestCalls.Add($args -join ' '); $global:LASTEXITCODE = 0 }
            $out = @(Invoke-PcaiSystemdActivation -Unit $Units -StartNow)
            $out | Should -Be @('enabled pcai-link-health.timer', 'enabled pcai-link-health-monitor.service', 'started pcai-link-health.service')
            @($global:PcaiTestCalls) | Should -Be @(
                '--user daemon-reload'
                '--user enable --now pcai-link-health.timer'
                '--user enable --now pcai-link-health-monitor.service'
                '--user restart pcai-link-health-monitor.service'
                '--user start --no-block pcai-link-health.service')
        } finally { Remove-Variable -Name PcaiTestCalls -Scope Global -ErrorAction SilentlyContinue }
    }
    It 'throws, naming the failed call, when <Name>' -ForEach @(
        @{ Name = 'the user manager is unavailable'; Fail = 'daemon-reload'; Expect = '*daemon-reload exited 1*' }
        @{ Name = 'a unit does not start'; Fail = 'pcai-link-health.timer'; Expect = '*enable --now pcai-link-health.timer exited 1*' }
    ) {
        $global:PcaiTestFail = $Fail
        try {
            Mock systemctl { $global:LASTEXITCODE = if ($args -contains $global:PcaiTestFail) { 1 } else { 0 } }
            { Invoke-PcaiSystemdActivation -Unit $Units } | Should -Throw $Expect
        } finally { Remove-Variable -Name PcaiTestFail -Scope Global -ErrorAction SilentlyContinue }
    }
}

# Protects: files the SYSTEM task runs or restores are owned by Administrators. Detects: scripts,
# manifest and baselines left owned by the installing user, because client Windows makes an elevated
# administrator the owner of what it creates (codex review of #344 at 61707f9e). Needs: Get-Acl and
# Set-Acl mocked, since assigning Administrators as owner needs elevation.
Describe 'SYSTEM task files get Administrators as owner' -Tag 'Unit' {
    BeforeEach {
        $script:dir = Join-Path $TestDrive ([guid]::NewGuid().ToString('n'))
        $null = New-Item -ItemType Directory -Path $dir
        Set-Content -LiteralPath (Join-Path $dir 'Invoke-PcaiLinkHealth.ps1') -Value 'x'
        Set-Content -LiteralPath (Join-Path $dir 'manifest.json') -Value '{}'
        $global:PcaiTestOwners = [Collections.Generic.List[string]]::new()
        Mock Get-Acl { [pscustomobject]@{} | Add-Member -MemberType ScriptMethod -Name SetOwner -Value { param($sid) $global:PcaiTestOwners.Add($sid.Value) } -PassThru }
        Mock Set-Acl { }
    }
    AfterEach { Remove-Variable -Name PcaiTestOwners -Scope Global -ErrorAction SilentlyContinue }
    It 'sets the owner of every file and verifies it' -Skip:(-not $IsWindows) {
        Mock Test-PcaiSystemTrustedPath { $true }
        Protect-PcaiSystemFile -Directory $dir
        @($global:PcaiTestOwners) | Should -Be @('S-1-5-32-544', 'S-1-5-32-544')
        Should -Invoke Set-Acl -Times 2 -Exactly
        Should -Invoke Test-PcaiSystemTrustedPath -Times 2 -Exactly
    }
    It 'throws when a file still fails the trust check' -Skip:(-not $IsWindows) {
        Mock Test-PcaiSystemTrustedPath { $Path -notlike '*manifest.json' }
        { Protect-PcaiSystemFile -Directory $dir } | Should -Throw '*manifest.json is not admin-owned and protected*'
    }
}

# Re-registration recovery after a USB4 adapter instance change (codex review of #466 at 7c4fea99,
# PR comment 7325440849). Fixtures use documentation-range 2001:db8:: prefixes and interface
# indices 64001-65001 that no real adapter uses; every network cmdlet is mocked inside its It block.
Describe 'Re-registration recovery stays pending until the peer route is back' -Tag 'Unit', 'Portable' {
    BeforeAll {
        $script:RrOld = 'aaaaaaaa-0000-0000-0000-000000000001'
        $script:RrNew = 'bbbbbbbb-0000-0000-0000-000000000002'
        $script:RrRoute = '2001:db8:7462::9/128'
        $script:RrIdentity = [pscustomobject]@{ ComputerName = 'hosta'; LinkLocal = @('fe80::d700:a1'); Ula = @('2001:db8:7462::a1') }
        $script:RrLocalAddresses = $script:RrIdentity.LinkLocal + $script:RrIdentity.Ula
        $script:RrUlaToPeer = @{ '2001:db8:7462::9/128' = 'hostb' }
        function New-RrAdapter {
            param([string]$Guid, [int]$Index, [string]$Status = 'Up')
            [pscustomobject]@{ Guid = $Guid; Mac = '02-00-00-00-00-0B'; InterfaceIndex = $Index; Status = $Status; Name = "Ethernet $Index"; Description = 'USB4(TM) P2P Network Adapter'; Ipv4 = @(); Forwarding = 'Disabled'; LinkSpeed = '20 Gbps' }
        }
        function New-RrV6 {
            param([string[]]$Addresses = @(), [string[]]$HostRoutes = @())
            [pscustomobject]@{ Addresses = $Addresses; HostRoutes = $HostRoutes }
        }
    }

    # Protects: recovery of a replaced adapter instance stays pending until this host's addresses
    # AND the carried /128 peer route are back. Detects: the #466 finding where `register --apply`
    # installed the link-local addresses while discovery bound no peer, the ledger cleared
    # pendingRepair and dropped the carried route, and the next run planned zero repairs.
    # Needs: nothing (pure functions). Breadcrumb: Invoke-PcaiLinkHealth.ps1::Compare-PcaiUsb4Instance,
    # Update-PcaiInstanceLedger, Get-PcaiReregisterPlan.
    It 'keeps recovery pending until the carried peer route is back, not only the local addresses' {
        $ledger = @([pscustomobject]@{ guid = $RrOld; mac = '02-00-00-00-00-0A'; ifIndex = 64001; routes = @($RrRoute) })
        $addressesOnly = @{ 64002 = (New-RrV6 -Addresses $RrLocalAddresses) }
        $after = Compare-PcaiUsb4Instance -Ledger $ledger -Adapter @(New-RrAdapter $RrNew 64002) -Ipv6State $addressesOnly -LocalIdentity $RrIdentity
        $stored = Update-PcaiInstanceLedger -Comparison $after
        $stored[0].pendingRepair | Should -BeTrue
        $stored[0].routes | Should -Be @($RrRoute)
        # The next run is where the reviewer's direct invocation planned nothing.
        $next = Compare-PcaiUsb4Instance -Ledger $stored -Adapter @(New-RrAdapter $RrNew 64002) -Ipv6State $addressesOnly -LocalIdentity $RrIdentity
        $steps = Get-PcaiReregisterPlan -Comparison $next -UlaToPeer $RrUlaToPeer
        $steps.Count | Should -Be 1
        $steps[0].Arguments | Should -Be @('register', '--apply', '--compact', '--repair-adapter', $RrNew)
        # Positive control: once the route is back the repair is complete and nothing more is planned.
        $restored = @{ 64002 = (New-RrV6 -Addresses $RrLocalAddresses -HostRoutes @($RrRoute)) }
        $done = Compare-PcaiUsb4Instance -Ledger $stored -Adapter @(New-RrAdapter $RrNew 64002) -Ipv6State $restored -LocalIdentity $RrIdentity
        (Update-PcaiInstanceLedger -Comparison $done)[0].pendingRepair | Should -BeFalse
        (Get-PcaiReregisterPlan -Comparison $done -UlaToPeer $RrUlaToPeer).Count | Should -Be 0
    }

    # Protects: a pending recovery survives a down/up transition. A run that sees the pending
    # instance down cannot observe its peer route, so it must keep pendingRepair and the carried
    # route instead of treating "addresses present, no route required" as a finished repair.
    # Detects: the #466 finding at 8aae4aea (pending -> disconnected -> ledger keeps zero routes ->
    # Up again as Same -> zero repair steps). Needs: nothing (pure functions).
    # Breadcrumb: Invoke-PcaiLinkHealth.ps1::Compare-PcaiUsb4Instance, Update-PcaiInstanceLedger.
    It 'keeps a pending recovery and its carried route while the adapter is down, then repairs on reconnect' {
        $ledger = @([pscustomobject]@{ guid = $RrOld; mac = '02-00-00-00-00-0A'; ifIndex = 64001; routes = @($RrRoute) })
        $addressesOnly = @{ 64002 = (New-RrV6 -Addresses $RrLocalAddresses) }
        $pending = Update-PcaiInstanceLedger -Comparison (Compare-PcaiUsb4Instance -Ledger $ledger -Adapter @(New-RrAdapter $RrNew 64002) -Ipv6State $addressesOnly -LocalIdentity $RrIdentity)
        $pending[0].pendingRepair | Should -BeTrue
        # The cable is pulled: the adapter keeps its addresses but is Disconnected.
        $down = Compare-PcaiUsb4Instance -Ledger $pending -Adapter @(New-RrAdapter $RrNew 64002 -Status 'Disconnected') -Ipv6State $addressesOnly -LocalIdentity $RrIdentity
        $down.Adapters[0].RepairComplete | Should -BeFalse
        $stored = Update-PcaiInstanceLedger -Comparison $down
        $stored[0].pendingRepair | Should -BeTrue
        $stored[0].routes | Should -Be @($RrRoute)
        (Get-PcaiReregisterPlan -Comparison $down -UlaToPeer $RrUlaToPeer).Count | Should -Be 0
        # Reconnected: still PendingRepair, and the repair is planned again.
        $up = Compare-PcaiUsb4Instance -Ledger $stored -Adapter @(New-RrAdapter $RrNew 64002) -Ipv6State $addressesOnly -LocalIdentity $RrIdentity
        $up.Adapters[0].Instance | Should -Be 'PendingRepair'
        $steps = Get-PcaiReregisterPlan -Comparison $up -UlaToPeer $RrUlaToPeer
        $steps.Count | Should -Be 1
        $steps[0].Arguments | Should -Be @('register', '--apply', '--compact', '--repair-adapter', $RrNew)
    }

    # Protects: the restoration obligation of an instance whose peer route was withdrawn. After an
    # A -> B repair withdraws the peer route from the down instance A, the cable can return to A
    # while B goes down. A is then a Same instance, but its recorded peer route is on no Up adapter,
    # so it must be repaired. Detects: the #466 finding at ff71d1cb (A and B both Same, zero repair
    # steps, the route only on disconnected B). Needs: nothing (pure functions).
    # Breadcrumb: Invoke-PcaiLinkHealth.ps1::Compare-PcaiUsb4Instance, Update-PcaiInstanceLedger,
    # Get-PcaiReregisterPlan.
    It 'repairs a reconnected instance whose peer route was withdrawn during an earlier repair' {
        $a = $RrOld; $b = $RrNew
        $localAddresses = $RrLocalAddresses
        $ledger = @([pscustomobject]@{ guid = $a; mac = '02-00-00-00-00-0A'; ifIndex = 64001; routes = @($RrRoute) })
        # The cable moves to B: A is down (still holding the route), B is new with addresses only.
        $moved = Compare-PcaiUsb4Instance -Ledger $ledger -Adapter @((New-RrAdapter $a 64001 -Status 'Disconnected'), (New-RrAdapter $b 64002)) -Ipv6State @{ 64001 = (New-RrV6 -Addresses $localAddresses -HostRoutes @($RrRoute)); 64002 = (New-RrV6 -Addresses $localAddresses) } -LocalIdentity $RrIdentity -UlaToPeer $RrUlaToPeer
        $plan = Get-PcaiReregisterPlan -Comparison $moved -UlaToPeer $RrUlaToPeer
        @($plan | Where-Object Kind -eq 'Withdraw').Count | Should -Be 0
        $ledger = Update-PcaiInstanceLedger -Comparison $moved
        # Native discovery found B and installed the replacement before withdrawing the route from A.
        $onBoth = @{ 64001 = (New-RrV6 -Addresses $localAddresses -HostRoutes @($RrRoute)); 64002 = (New-RrV6 -Addresses $localAddresses -HostRoutes @($RrRoute)) }
        $registered = Compare-PcaiUsb4Instance -Ledger $ledger -Adapter @((New-RrAdapter $a 64001 -Status 'Disconnected'), (New-RrAdapter $b 64002)) -Ipv6State $onBoth -LocalIdentity $RrIdentity -UlaToPeer $RrUlaToPeer
        $bound = [pscustomobject]@{ Peer = 'hostb'; Guid = $b; InterfaceIndex = 64002 }
        @(Get-PcaiReregisterWithdrawalPlan -Before $moved -After $registered -Bindings @($bound) -UlaToPeer $RrUlaToPeer).Guid | Should -Be @($a)
        $repaired = Compare-PcaiUsb4Instance -Ledger $ledger -Adapter @((New-RrAdapter $a 64001 -Status 'Disconnected'), (New-RrAdapter $b 64002)) -Ipv6State @{ 64001 = (New-RrV6 -Addresses $localAddresses); 64002 = (New-RrV6 -Addresses $localAddresses -HostRoutes @($RrRoute)) } -LocalIdentity $RrIdentity -UlaToPeer $RrUlaToPeer
        (Get-PcaiReregisterPlan -Comparison $repaired -UlaToPeer $RrUlaToPeer).Count | Should -Be 0
        $ledger = Update-PcaiInstanceLedger -Comparison $repaired
        # The cable returns to A; B goes down still holding the route.
        $back = Compare-PcaiUsb4Instance -Ledger $ledger -Adapter @((New-RrAdapter $a 64001), (New-RrAdapter $b 64002 -Status 'Disconnected')) -Ipv6State @{ 64001 = (New-RrV6 -Addresses $localAddresses); 64002 = (New-RrV6 -Addresses $localAddresses -HostRoutes @($RrRoute)) } -LocalIdentity $RrIdentity -UlaToPeer $RrUlaToPeer
        $rowA = @($back.Adapters | Where-Object Guid -eq $a)[0]
        $rowA.RoutesMissing | Should -Be @($RrRoute)
        $steps = Get-PcaiReregisterPlan -Comparison $back -UlaToPeer $RrUlaToPeer
        $register = @($steps | Where-Object Kind -eq 'Register')
        $register.Count | Should -Be 1
        $register[0].Arguments | Should -Be @('register', '--apply', '--compact', '--repair-adapter', $a)
        @($steps | Where-Object Kind -eq 'Withdraw').Count | Should -Be 0
        # Positive control: once the route is back on A, nothing more is planned and A is not pending.
        $healed = Compare-PcaiUsb4Instance -Ledger (Update-PcaiInstanceLedger -Comparison $back) -Adapter @((New-RrAdapter $a 64001), (New-RrAdapter $b 64002 -Status 'Disconnected')) -Ipv6State @{ 64001 = (New-RrV6 -Addresses $localAddresses -HostRoutes @($RrRoute)); 64002 = (New-RrV6 -Addresses $localAddresses) } -LocalIdentity $RrIdentity -UlaToPeer $RrUlaToPeer
        (Get-PcaiReregisterPlan -Comparison $healed -UlaToPeer $RrUlaToPeer).Count | Should -Be 0
        @((Update-PcaiInstanceLedger -Comparison $healed) | Where-Object guid -eq $a)[0].pendingRepair | Should -BeFalse
    }

    # Protects: an absent adapter's peer route survives a poll before its replacement appears.
    # Detects: a still-healthy adapter masking the lost route, leaving a later replacement with
    # its local addresses and zero repair steps. Needs: only these in-memory adapter fixtures.
    # Breadcrumb: Compare-PcaiUsb4Instance, Update-PcaiInstanceLedger, Get-PcaiReregisterPlan.
    It 'retains an absent adapter peer route until the replacement restores it' {
        $healthy = 'cccccccc-0000-0000-0000-000000000003'
        $ledger = @(
            [pscustomobject]@{ guid = $RrOld; mac = '02-00-00-00-00-0A'; ifIndex = 64001; routes = @($RrRoute) }
            [pscustomobject]@{ guid = $healthy; mac = '02-00-00-00-00-0C'; ifIndex = 64003; routes = @() }
        )
        $connected = New-RrAdapter $healthy 64003
        $replacement = New-RrAdapter $RrNew 64002
        $addressesOnly = New-RrV6 -Addresses $RrLocalAddresses
        $context = @{ LocalIdentity = $RrIdentity; UlaToPeer = $RrUlaToPeer }

        $unplugged = Compare-PcaiUsb4Instance @context -Ledger $ledger -Adapter @($connected) -Ipv6State @{ 64003 = $addressesOnly }
        (Get-PcaiReregisterPlan -Comparison $unplugged -UlaToPeer $RrUlaToPeer).Count | Should -Be 0
        $stored = Update-PcaiInstanceLedger -Comparison $unplugged -UlaToPeer $RrUlaToPeer
        $newAdapterState = @{ 64002 = $addressesOnly; 64003 = $addressesOnly }
        $appeared = Compare-PcaiUsb4Instance @context -Ledger $stored -Adapter @($connected, $replacement) -Ipv6State $newAdapterState
        $steps = Get-PcaiReregisterPlan -Comparison $appeared -UlaToPeer $RrUlaToPeer
        $steps.Count | Should -Be 1
        $steps[0].Arguments | Should -Be @('register', '--apply', '--compact', '--repair-adapter', $RrNew)

        $newAdapterState[64002] = New-RrV6 -Addresses $RrLocalAddresses -HostRoutes @($RrRoute)
        # Two live owners are ambiguous even with a route. Model Windows' unique
        # host ULA on the replacement before accepting the positive control.
        $ambiguous = Compare-PcaiUsb4Instance @context -Ledger $stored -Adapter @($connected, $replacement) -Ipv6State $newAdapterState
        $ambiguous.Adapters[1].RepairComplete | Should -BeFalse
        $newAdapterState[64003] = New-RrV6 -Addresses $RrIdentity.LinkLocal
        $healed = Compare-PcaiUsb4Instance @context -Ledger $stored -Adapter @($connected, $replacement) -Ipv6State $newAdapterState
        (Get-PcaiReregisterPlan -Comparison $healed -UlaToPeer $RrUlaToPeer).Count | Should -Be 0
        (Update-PcaiInstanceLedger -Comparison $healed -UlaToPeer $RrUlaToPeer).guid | Should -Not -Contain $RrOld
    }

    # Protects: a disconnected adapter's recorded peer route still reaches a replacement after
    # the live route has been removed. Detects: address-only success when discovery has not
    # restored the peer route. Needs: only in-memory adapter fixtures.
    # Breadcrumb: Compare-PcaiUsb4Instance and Get-PcaiReregisterPlan.
    It 'recovers a disconnected adapter ledger route without a live route (<Case>)' -TestCases @(
        @{ Case = 'local addresses already present'; HasAddresses = $true }
        @{ Case = 'local addresses missing'; HasAddresses = $false }
    ) {
        $ledger = @([pscustomobject]@{
                guid = $RrOld; mac = '02-00-00-00-00-0A'; ifIndex = 64001
                routes = @($RrRoute, '2001:db8:7462::99/128')
            })
        $adapters = @((New-RrAdapter $RrOld 64001 -Status 'Disconnected'), (New-RrAdapter $RrNew 64002))
        $state = @{
            64001 = New-RrV6 -Addresses $RrLocalAddresses
            64002 = if ($HasAddresses) { New-RrV6 -Addresses $RrLocalAddresses } else { New-RrV6 }
        }
        $context = @{ Adapter = $adapters; Ipv6State = $state; LocalIdentity = $RrIdentity; UlaToPeer = $RrUlaToPeer }
        $comparison = Compare-PcaiUsb4Instance @context -Ledger $ledger
        $steps = Get-PcaiReregisterPlan -Comparison $comparison -UlaToPeer $RrUlaToPeer
        $steps.Count | Should -Be 1
        $steps[0].Kind | Should -Be 'Register'
        $steps[0].Arguments | Should -Be @('register', '--apply', '--compact', '--repair-adapter', $RrNew)
        $steps[0].CarriedPeers | Should -Be @('hostb')
        ($comparison.Adapters | Where-Object Guid -eq $RrNew).RoutesMissing | Should -Be @($RrRoute)

        $stored = Update-PcaiInstanceLedger -Comparison $comparison -UlaToPeer $RrUlaToPeer
        ($stored | Where-Object guid -eq $RrOld).routes | Should -Be @($RrRoute)
        ($stored | Where-Object guid -eq $RrNew).routes | Should -Be @($RrRoute)
        $state[64002] = New-RrV6 -Addresses $RrLocalAddresses
        $pending = Compare-PcaiUsb4Instance @context -Ledger $stored
        ($pending.Adapters | Where-Object Guid -eq $RrNew).RepairComplete | Should -BeFalse
        (Get-PcaiReregisterPlan -Comparison $pending -UlaToPeer $RrUlaToPeer).Count | Should -Be 1

        $state[64002] = New-RrV6 -Addresses $RrLocalAddresses -HostRoutes @($RrRoute)
        $healed = Compare-PcaiUsb4Instance @context -Ledger $stored
        ($healed.Adapters | Where-Object Guid -eq $RrNew).RepairComplete | Should -BeTrue
        (Get-PcaiReregisterPlan -Comparison $healed -UlaToPeer $RrUlaToPeer).Count | Should -Be 0
    }

    # Protects: only routes the registry maps to a peer are required, so a stray /128 route the
    # replaced instance carried (no peer owns it, so register never restores it) cannot hold
    # recovery open forever. Detects: a permanent NeedsReregistration warning and a register run on
    # every Apply pass. Needs: nothing (pure functions). Breadcrumb: Compare-PcaiUsb4Instance.
    It 'does not hold recovery open for a carried route that no registry peer owns' {
        $ledger = @([pscustomobject]@{ guid = $RrOld; mac = '02-00-00-00-00-0A'; ifIndex = 64001; routes = @($RrRoute, '2001:db8:7462::99/128') })
        $v6 = @{ 64002 = (New-RrV6 -Addresses $RrLocalAddresses -HostRoutes @($RrRoute)) }
        $c = Compare-PcaiUsb4Instance -Ledger $ledger -Adapter @(New-RrAdapter $RrNew 64002) -Ipv6State $v6 -LocalIdentity $RrIdentity -UlaToPeer $RrUlaToPeer
        $c.Adapters[0].RepairComplete | Should -BeTrue
        $stored = Update-PcaiInstanceLedger -Comparison $c -UlaToPeer $RrUlaToPeer
        $stored[0].pendingRepair | Should -BeFalse
        $stored.guid | Should -Not -Contain $RrOld
        (Get-PcaiReregisterPlan -Comparison $c -UlaToPeer $RrUlaToPeer).Count | Should -Be 0
    }

    # Protects: an Apply run whose steps all exit 0 but leave the peer route missing reports an
    # incomplete repair and stores the carried route, leaving the old route alone until discovery
    # and readback confirm the new one. Detects: 'Reregistered' (severity ok) and a ledger
    # that forgot the peer, so no later run repairs it. Needs: Windows (the check is Windows-only);
    # every provider and the step runner mocked, so no route or address changes.
    # Breadcrumb: Invoke-PcaiReregisterCheck, Update-PcaiInstanceLedger.
    It 'reports an incomplete repair and keeps the carried peer after an apply that restored no route' -Skip:(-not $IsWindows) {
        $root = Join-Path $TestDrive 'rereg-incomplete'
        $null = New-Item -ItemType Directory -Path $root
        $seed = @{ schema = 'pcai.usb4-instance-ledger/v1'; instances = @(@{ guid = $RrOld; mac = '02-00-00-00-00-0A'; ifIndex = 64001; routes = @($RrRoute) }) } | ConvertTo-Json -Depth 4
        Set-Content -LiteralPath (Join-Path $root 'usb4-instances.json') -Value $seed
        $script:RrApplied = $false
        Mock Resolve-PcaiTbPath { 'C:\fixture\pcai-tb.exe' }
        Mock Resolve-PcaiRegistryPath { 'C:\fixture\thunderbolt-peers.json' }
        Mock Test-PcaiAdminOwnedPath { $true }
        Mock Test-PcaiElevated { $true }
        Mock Get-PcaiLocalUsb4Identity { $RrIdentity }
        Mock Get-PcaiPeerUlaMap { $RrUlaToPeer }
        Mock Invoke-PcaiBoundedCommand { throw 'no native command may run in this test' }
        Mock Remove-NetRoute { throw 'no route may be removed in this test' }
        # Before: the old instance is down and still holds the peer route; the new one has nothing.
        Mock Get-PcaiUsb4Ipv6State {
            if ($script:RrApplied) { @{ 64001 = (New-RrV6 -HostRoutes @($RrRoute)); 64002 = (New-RrV6 -Addresses $RrLocalAddresses) } }
            else { @{ 64001 = (New-RrV6 -Addresses $RrLocalAddresses -HostRoutes @($RrRoute)); 64002 = (New-RrV6) } }
        }
        Mock Invoke-PcaiReregisterStep {
            $script:RrApplied = $true
            , @(foreach ($s in $Steps) { [pscustomobject]@{ kind = $s.Kind; guid = $s.Guid; ok = $true } })
        }
        $adapters = @((New-RrAdapter $RrNew 64002), (New-RrAdapter $RrOld 64001 -Status 'Disconnected'))
        $policy = [pscustomobject]@{ Enabled = $true; Reason = 'fixture' }
        $r = Invoke-PcaiReregisterCheck -Root $root -Config ([pscustomobject]@{ pcaiTbPath = $null; registryPath = $null }) -Adapter $adapters -RunMode 'Apply' -RootTrusted $true -Policy $policy
        Should -Invoke Invoke-PcaiReregisterStep -Times 1 -Exactly
        Should -Invoke Invoke-PcaiReregisterStep -Times 0 -Exactly -ParameterFilter { @($Steps | Where-Object Kind -eq 'Withdraw').Count -gt 0 }
        $r.State | Should -Be 'ReregistrationIncomplete'
        ($r.Guidance -join ' ') | Should -Match ([regex]::Escape($RrRoute))
        $stored = Get-Content -LiteralPath (Join-Path $root 'usb4-instances.json') -Raw | ConvertFrom-Json
        $new = @($stored.instances | Where-Object guid -eq $RrNew)[0]
        $new.pendingRepair | Should -BeTrue
        @($new.routes) | Should -Contain $RrRoute
        # The next run plans the repair again from the stored ledger.
        $next = Compare-PcaiUsb4Instance -Ledger @($stored.instances) -Adapter $adapters -Ipv6State @{ 64001 = (New-RrV6); 64002 = (New-RrV6 -Addresses $RrLocalAddresses) } -LocalIdentity $RrIdentity -UlaToPeer $RrUlaToPeer
        $register = @((Get-PcaiReregisterPlan -Comparison $next -UlaToPeer $RrUlaToPeer) | Where-Object Kind -eq 'Register')
        $register.Count | Should -Be 1
        $register[0].CarriedPeers | Should -Be @('hostb')
    }

    # Protects: Apply wires the successful native binding and readback into route cleanup.
    # Detects: withdrawing the old route before verified registration completes.
    # Needs: mocked Windows providers and journal in TestDrive. Breadcrumb: Invoke-PcaiReregisterCheck.
    It 'revalidates and withdraws the old route after successful discovery-only registration' -Skip:(-not $IsWindows) {
        $root = Join-Path $TestDrive 'rereg-success'
        $null = New-Item -ItemType Directory -Path $root
        $seed = @{ schema = 'pcai.usb4-instance-ledger/v1'; instances = @(@{ guid = $RrOld; mac = '02-00-00-00-00-0A'; ifIndex = 64001; routes = @($RrRoute) }) } | ConvertTo-Json -Depth 4
        Set-Content -LiteralPath (Join-Path $root 'usb4-instances.json') -Value $seed
        $script:RrApplied = $false
        Mock Resolve-PcaiTbPath { 'C:\fixture\pcai-tb.exe' }
        Mock Resolve-PcaiRegistryPath { 'C:\fixture\thunderbolt-peers.json' }
        Mock Test-PcaiAdminOwnedPath { $true }
        Mock Test-PcaiElevated { $true }
        Mock Get-PcaiLocalUsb4Identity { $RrIdentity }
        Mock Get-PcaiPeerUlaMap { $RrUlaToPeer }
        Mock Invoke-PcaiBoundedCommand {
            $script:RrApplied = $true
            $report = @{
                Actions = @()
                Adapters = @(@{ InterfaceIndex = 64002; AdapterGuid = $RrNew })
                DiscoveredPeers = @(@{ InterfaceIndex = 64002; PeerName = 'hostb'; VerifiedHandshake = $true; IsKnownFleetPeer = $true })
            }
            [pscustomobject]@{ ExitCode = 0; Stdout = ($report | ConvertTo-Json -Depth 5); Stderr = ''; TimedOut = $false }
        }
        Mock Get-PcaiUsb4Ipv6State {
            @{
                64001 = New-RrV6 -Addresses $RrLocalAddresses -HostRoutes @($RrRoute)
                64002 = if ($script:RrApplied) { New-RrV6 -Addresses $RrLocalAddresses -HostRoutes @($RrRoute) } else { New-RrV6 }
            }
        }
        Mock Get-NetAdapter {
            if ($InterfaceIndex -eq 64002) { [pscustomobject]@{ InterfaceGuid = $RrNew; Status = 'Up' }; return }
            [pscustomobject]@{ InterfaceGuid = $RrOld; Status = 'Disconnected' }
        }
        Mock Get-NetRoute {
            [pscustomobject]@{ ifIndex = 64001; DestinationPrefix = $RrRoute; NextHop = '::' }
            [pscustomobject]@{ ifIndex = 64002; DestinationPrefix = $RrRoute; NextHop = '::' }
        }
        Mock Remove-NetRoute {
            if (-not $script:RrApplied) { throw 'old route withdrawn before register' }
        }
        $adapters = @((New-RrAdapter $RrNew 64002), (New-RrAdapter $RrOld 64001 -Status 'Disconnected'))
        $policy = [pscustomobject]@{ Enabled = $true; Reason = 'fixture' }
        $result = Invoke-PcaiReregisterCheck -Root $root -Config ([pscustomobject]@{ pcaiTbPath = $null; registryPath = $null }) -Adapter $adapters -RunMode 'Apply' -RootTrusted $true -Policy $policy
        $result.State | Should -Be 'Reregistered'
        $result.Outcomes.kind | Should -Be @('Register', 'Withdraw')
        Should -Invoke Invoke-PcaiBoundedCommand -Times 1 -Exactly -ParameterFilter { ($ArgumentList -join ' ') -eq "register --apply --compact --repair-adapter $RrNew --registry C:\fixture\thunderbolt-peers.json" }
        Should -Invoke Remove-NetRoute -Times 1 -Exactly -ParameterFilter { $InterfaceIndex -eq 64001 }
    }
}

Describe 'Route withdrawal revalidates the recorded adapter before deleting' -Tag 'Unit' {
    BeforeAll {
        $script:WdGuid = 'aaaaaaaa-0000-0000-0000-000000000001'
        $script:WdPrefix = '2001:db8:7462::9/128'
        $script:WdBoundGuid = 'bbbbbbbb-0000-0000-0000-000000000002'
        $script:WdStep = [pscustomobject]@{ Kind = 'Withdraw'; Guid = $WdGuid; InterfaceIndex = 65000; Prefix = $WdPrefix; Peer = 'hostb'; BoundGuid = $WdBoundGuid; BoundInterfaceIndex = 65002 }
    }

    # Protects: the withdrawal deletes the planned route, by its exact index, prefix and on-link
    # next hop, only after the index still names the recorded old adapter. Detects: a guard that
    # also blocks the legitimate withdrawal (positive control for the skip cases below).
    # Needs: Windows; Get-NetAdapter, Get-NetRoute and Remove-NetRoute mocked in this It block.
    # Breadcrumb: Invoke-PcaiLinkHealth.ps1::Invoke-PcaiReregisterStep.
    It 'removes the route once when the index still names the recorded adapter and holds the exact route' -Skip:(-not $IsWindows) {
        $root = Join-Path $TestDrive 'withdraw-ok'
        $null = New-Item -ItemType Directory -Path $root
        Mock Get-NetAdapter {
            if ($InterfaceIndex -eq 65002) { [pscustomobject]@{ ifIndex = 65002; InterfaceGuid = $WdBoundGuid; Status = 'Up' }; return }
            [pscustomobject]@{ ifIndex = 65000; InterfaceGuid = '{AAAAAAAA-0000-0000-0000-000000000001}'; Status = 'Disconnected' }
        }
        Mock Get-NetRoute {
            [pscustomobject]@{ ifIndex = 65000; DestinationPrefix = '2001:db8:7462::9/128'; NextHop = '::' }
            [pscustomobject]@{ ifIndex = 65000; DestinationPrefix = '2001:db8:7462::7/128'; NextHop = '::' }
            [pscustomobject]@{ ifIndex = 65001; DestinationPrefix = '2001:db8:7462::9/128'; NextHop = '::' }
            [pscustomobject]@{ ifIndex = 65002; DestinationPrefix = '2001:db8:7462::9/128'; NextHop = '::' }
        }
        Mock Remove-NetRoute { }
        $out = Invoke-PcaiReregisterStep -Root $root -PcaiTb 'pcai-tb' -Steps @($WdStep)
        $out[0].ok | Should -BeTrue
        Should -Invoke Remove-NetRoute -Times 1 -Exactly
        Should -Invoke Remove-NetRoute -Times 1 -Exactly -ParameterFilter { @($InterfaceIndex) -eq 65000 -and @($DestinationPrefix) -eq $WdPrefix -and @($NextHop) -eq '::' }
    }

    # Protects: SYSTEM never deletes a route on another adapter. Hotplug can recycle the ifIndex
    # between planning and execution, so the step re-reads the adapter at that index and the route
    # table immediately before removal and skips (journaled, reported) on any mismatch. Detects:
    # the #466 finding where withdrawal ran on the previously observed index and prefix alone.
    # Needs: Windows; Get-NetAdapter, Get-NetRoute and Remove-NetRoute mocked in this It block.
    # Breadcrumb: Invoke-PcaiReregisterStep.
    It 'skips and reports, deleting nothing, when <Case>' -Skip:(-not $IsWindows) -TestCases @(
        @{ Case = 'hotplug recycled the index for another adapter'; AdapterGuid = '{CCCCCCCC-0000-0000-0000-000000000003}'; AdapterStatus = 'Disconnected'; AdapterGone = $false; RouteIndex = 65000; Reason = 'AdapterChanged'; Ok = $false }
        @{ Case = 'the recorded adapter is gone'; AdapterGuid = $null; AdapterStatus = $null; AdapterGone = $true; RouteIndex = 65000; Reason = 'AdapterAbsent'; Ok = $false }
        @{ Case = 'the recorded adapter is Up again'; AdapterGuid = '{AAAAAAAA-0000-0000-0000-000000000001}'; AdapterStatus = 'Up'; AdapterGone = $false; RouteIndex = 65000; Reason = 'AdapterUp'; Ok = $false }
        @{ Case = 'the exact route is no longer on that adapter'; AdapterGuid = '{AAAAAAAA-0000-0000-0000-000000000001}'; AdapterStatus = 'Disconnected'; AdapterGone = $false; RouteIndex = 65001; Reason = 'RouteAbsent'; Ok = $true }
        @{ Case = 'the verified destination adapter disconnected'; AdapterGuid = '{AAAAAAAA-0000-0000-0000-000000000001}'; AdapterStatus = 'Disconnected'; AdapterGone = $false; RouteIndex = 65000; Reason = 'BoundAdapterUnavailable'; Ok = $false }
        @{ Case = 'the replacement route disappeared'; AdapterGuid = '{AAAAAAAA-0000-0000-0000-000000000001}'; AdapterStatus = 'Disconnected'; AdapterGone = $false; RouteIndex = 65000; Reason = 'BoundRouteAbsent'; Ok = $false }
    ) {
        $root = Join-Path $TestDrive "withdraw-$Reason"
        $null = New-Item -ItemType Directory -Path $root
        Mock Get-NetAdapter {
            if ($InterfaceIndex -eq 65002) {
                $status = if ($Reason -eq 'BoundAdapterUnavailable') { 'Disconnected' } else { 'Up' }
                [pscustomobject]@{ ifIndex = 65002; InterfaceGuid = $WdBoundGuid; Status = $status }
                return
            }
            if ($AdapterGone) { throw 'No MSFT_NetAdapter objects found with property ''InterfaceIndex'' equal to ''65000''' }
            [pscustomobject]@{ ifIndex = 65000; InterfaceGuid = $AdapterGuid; Status = $AdapterStatus }
        }
        Mock Get-NetRoute {
            if ($Reason -ne 'BoundRouteAbsent') { [pscustomobject]@{ ifIndex = 65002; DestinationPrefix = '2001:db8:7462::9/128'; NextHop = '::' } }
            [pscustomobject]@{ ifIndex = $RouteIndex; DestinationPrefix = '2001:db8:7462::9/128'; NextHop = '::' }
            # A gatewayed route to the same prefix is not the on-link host route that was planned.
            [pscustomobject]@{ ifIndex = 65000; DestinationPrefix = '2001:db8:7462::9/128'; NextHop = 'fe80::1' }
        }
        Mock Remove-NetRoute { }
        $out = Invoke-PcaiReregisterStep -Root $root -PcaiTb 'pcai-tb' -Steps @($WdStep)
        Should -Invoke Remove-NetRoute -Times 0 -Exactly
        $out[0].ok | Should -Be $Ok
        $out[0].skipped | Should -Be $Reason
        $journal = @(Get-ChildItem -LiteralPath (Join-Path $root 'reregister'))
        (Get-Content -LiteralPath $journal[0].FullName | ConvertFrom-Json).skipped | Should -Be $Reason
    }
}

Describe 'The ToolingHealth payload carries the machine PATH audit it runs' -Tag 'Unit', 'Portable' {
    # Why: ToolingHealth repeats Test-MachinePath.ps1 on every full Windows pass. It must run a copy inside the
    # content-addressed health-bin payload, never a file from a repository it discovers (PC-AI #620 review: running
    # scripts extracted from a fetched ref bypassed the installer's SHA-256 custody boundary).
    BeforeAll { $script:auditNames = @('Test-MachinePath.ps1', 'MachinePath.psm1', 'machine-path.policy.json') }
    It 'includes the audit files on Windows and leaves them out elsewhere' {
        $files = @(Get-PcaiHealthFile -Root $repoRoot -Components @('ToolingHealth'))
        $names = @($files | ForEach-Object Name)
        $names | Should -Contain 'Invoke-PcaiToolingHealth.ps1'
        if ($IsWindows) {
            foreach ($n in $script:auditNames) { $names | Should -Contain $n }
            # Every source exists, so the installer's Test-Path filter cannot silently drop one.
            @($files | Where-Object { -not (Test-Path -LiteralPath $_.Source -PathType Leaf) }) | Should -BeNullOrEmpty
        } else {
            foreach ($n in $script:auditNames) { $names | Should -Not -Contain $n }
        }
        # Positive control: the LinkHealth component never carries them.
        @(Get-PcaiHealthFile -Root $repoRoot -Components @('LinkHealth') | ForEach-Object Name) | Should -Not -Contain 'Test-MachinePath.ps1'
    }
    It 'runs the audit from the published payload with no repository beside it' -Skip:(-not $IsWindows) {
        $files = @(Get-PcaiHealthFile -Root $repoRoot -Components @('ToolingHealth') | Where-Object { Test-Path -LiteralPath $_.Source })
        $payload = Get-PcaiHealthPayload -File $files
        $bin = Join-Path (Join-Path $TestDrive 'tooling-payload') $payload.Version
        Publish-PcaiHealthPayload -Root $repoRoot -Directory $bin -Payload $payload
        foreach ($n in $script:auditNames) { Test-Path -LiteralPath (Join-Path $bin $n) -PathType Leaf | Should -BeTrue }
        $json = & (Join-Path $PSHOME 'pwsh') -NoLogo -NoProfile -NonInteractive -File (Join-Path $bin 'Test-MachinePath.ps1') -Format Json -NoHash 2>$null
        $result = ($json -join "`n") | ConvertFrom-Json
        $result.PSObject.Properties.Name | Should -Contain 'Counts'
        $result.Counts.PSObject.Properties.Name | Should -Contain 'Error'
    }
}