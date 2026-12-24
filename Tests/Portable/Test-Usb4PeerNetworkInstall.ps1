#Requires -Version 7.0
[CmdletBinding()]
param([string]$SourcePath = (Join-Path $PSScriptRoot '../../Tools/SystemScripts/Networking/Install-Usb4PeerNetwork.ps1'))
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. $SourcePath

function Assert-InstallCondition {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) { throw $Message }
}
function Assert-InstallThrows {
    param([scriptblock]$Operation, [string]$Pattern)
    $caught = $null
    try { & $Operation | Out-Null } catch { $caught = $_.Exception.Message }
    if (-not $caught -or $caught -notmatch $Pattern) { throw "Expected refusal /$Pattern/; observed '$caught'." }
}
function New-TaskFixture {
    $script:TaskStore = @{}
    $script:TaskCalls = [Collections.Generic.List[string]]::new()
    $script:FailNewEnable = $false
    $script:IgnoreRemoval = $false
    @{
        GetTask         = { param($Name, $Path)
            $key = $Path + $Name
            if ($script:TaskStore.ContainsKey($key)) {
                $item = $script:TaskStore[$key]
                [pscustomobject]@{ Name = $item.Name; Path = $item.Path; Xml = $item.Xml; Enabled = $item.Enabled; Running = $(if ($item.PSObject.Properties['Running']) { $item.Running } else { $false })
                    SystemPrincipal  = $(if ($item.PSObject.Properties['SystemPrincipal']) { $item.SystemPrincipal } else { $true })
                    HighestPrincipal = $(if ($item.PSObject.Properties['HighestPrincipal']) { $item.HighestPrincipal } else { $true })
                }
            }
            else { $null }
        }
        RegisterTask    = { param($Name, $Path, $Xml)
            $script:TaskCalls.Add('register:' + $Path + $Name)
            $document = [xml]$Xml
            $script:TaskStore[$Path + $Name] = [pscustomobject]@{ Name = $Name; Path = $Path; Xml = $Xml; Enabled = ([string]$document.Task.Settings.Enabled -ne 'false') }
        }
        SetEnabled      = { param($Name, $Path, $Enabled)
            $script:TaskCalls.Add('enabled:' + $Path + $Name + ':' + $Enabled)
            $item = $script:TaskStore[$Path + $Name]
            $document = [xml]$item.Xml
            $document.Task.Settings.Enabled = ([string][bool]$Enabled).ToLowerInvariant()
            $item.Xml = $document.OuterXml; $item.Enabled = [bool]$Enabled
            if ($script:FailNewEnable -and $Name -eq 'Usb4PeerNetwork' -and $Enabled) { throw 'injected enable failure after mutation' }
        }
        RemoveTask      = { param($Name, $Path)
            $script:TaskCalls.Add('remove:' + $Path + $Name)
            if (-not $script:IgnoreRemoval) { $script:TaskStore.Remove($Path + $Name) }
        }
        ProtectRoot     = { param($Path) $script:TaskCalls.Add('protect:' + $Path) }
        ProtectRevision = { param($Path) $script:TaskCalls.Add('protect-revision:' + $Path) }
        ProtectFile     = { param($Path) $script:TaskCalls.Add('protect-file:' + $Path) }
        AssertRoot      = { param($Path) $script:TaskCalls.Add('verify-acl:' + $Path) }
    }
}
function New-LegacyTaskFixture {
    param([string]$Name = 'PC-AI-ThunderboltPeerAgent', [string]$Path = '\', [string]$Action = 'Register-ThunderboltPeer -Apply')
    $arguments = [Security.SecurityElement]::Escape($Action)
    $xml = '<Task><RegistrationInfo><Description>legacy fixture</Description></RegistrationInfo><Settings><Enabled>true</Enabled></Settings><Actions><Exec><Command>pwsh.exe</Command><Arguments>' + $arguments + '</Arguments></Exec></Actions></Task>'
    $snapshot = [pscustomobject]@{ Name = $Name; Path = $Path; Xml = $xml; Enabled = $true; Running = $false }
    $script:TaskStore[$Path + $Name] = $snapshot
    $snapshot
}

# Selector: Usb4AccessReadiness. Protects the installer from mistaking enabled
# rules on retired interfaces for active SSH access. Exercises both Windows LUID
# and alias readback without an elevated session, device or network change.
# See Get-Usb4AccessReadiness in Install-Usb4PeerNetwork.ps1 and
# docs/usb4/peer-networking.md. Review in usb4-access-readiness-review.json.
$adapter = [pscustomobject]@{ Name='Ethernet 11'; InterfaceIndex=35; NetLuid=1689399901290496L
    InterfaceGuid=[guid]::NewGuid(); Status='Up'; ReceiveLinkSpeed=20000000000L; DriverVersion='1.0' }
$rule = [pscustomobject]@{ Interface='1689399901290496'; Candidate=$true; Enforcement=@('Full') }
$inventory = @{
    Elevated = { $true }
    Adapters = { $adapter }
    Firewall = { $true }
    Rules = { $rule }
    Tasks = { [pscustomobject]@{ TaskName='LinkHealth'; State='Ready' } }
}
$observed = Get-Usb4AccessReadiness -Operations $inventory
Assert-InstallCondition ($observed.Links.Count -eq 1 -and $observed.Links[0].ActiveSshCandidates -eq 1 -and
    $observed.CanAdminister -and !$observed.RuntimeQualified -and $observed.Tasks[0].State -eq 'Ready') 'Active LUID control failed.'
$rule.Interface = $adapter.Name
$rule.Enforcement = @('ProfileInactive','Enforced','Enforced','Enforced')
Assert-InstallCondition ((Get-Usb4AccessReadiness -Operations $inventory).Links[0].ActiveSshCandidates -eq 1) 'Alias control failed.'
$rule.Enforcement = @('ProfileInactive')
Assert-InstallCondition ((Get-Usb4AccessReadiness -Operations $inventory).Links[0].ActiveSshCandidates -eq 0) 'Inactive profile accepted.'
$rule.Enforcement = @('Enforced','NoInterface')
$stale = Get-Usb4AccessReadiness -Operations $inventory
Assert-InstallCondition ($stale.NoInterfaceRules -eq 1 -and $stale.Links[0].ActiveSshCandidates -eq 0) 'Stale rule accepted.'
$rule.Enforcement = @('Enforced')
$rule.Interface = '1689399817404416'
Assert-InstallCondition ((Get-Usb4AccessReadiness -Operations $inventory).Links[0].ActiveSshCandidates -eq 0) 'Replaced interface accepted.'
$rule.Interface = $adapter.Name
$inventory.Elevated = { $false }
$inventory.Rules = { throw 'permission denied' }
$denied = Get-Usb4AccessReadiness -Operations $inventory
Assert-InstallCondition (!$denied.CanAdminister -and $null -eq $denied.Links[0].ActiveSshCandidates -and
    'Rules' -in $denied.Unavailable) 'Permission failure misreported as an empty store.'
$inventory.Rules = { $rule }
$inventory.Elevated = { $true }
$inventory.Firewall = { $false }
Assert-InstallCondition (!(Get-Usb4AccessReadiness -Operations $inventory).CanAdminister) 'Stopped firewall reported available.'
$inventory.Firewall = { $true }
$inventory.Adapters = { [pscustomobject]@{ Name='Ethernet 11'; InterfaceIndex=35; NetLuid=1689399901290496L
    InterfaceGuid=[guid]::NewGuid(); Status='Up'; ReceiveLinkSpeed=20000000000L; DriverVersion='1.0' } }
$changed = Get-Usb4AccessReadiness -Operations $inventory
Assert-InstallCondition ($changed.ReprobeRequired -and $changed.Links.Count -eq 0) 'Mid-read adapter replacement accepted.'
Assert-InstallThrows { & $SourcePath -AccessReadiness -Apply } 'read-only'
Write-Output 'PASS Usb4AccessReadiness'

$workspace = Join-Path ([IO.Path]::GetTempPath()) ('pcai-usb4-installer-' + [guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($workspace) | Out-Null
try {
    # This inert source is the installer input, not a replacement for installer
    # logic. Controller policy semantics have their own real controller controls.
    $controller = Join-Path $workspace 'reviewed-controller.ps1'
    $controllerText = @'
function Assert-Usb4NetworkPolicy {
    param([hashtable]$Policy, [string]$CurrentHost)
    if ($Policy.schemaVersion -ne 1 -or $Policy.hostName -cne $CurrentHost) { throw 'fixture policy host refused' }
    $Policy
}
'@
    [IO.File]::WriteAllText($controller, $controllerText)
    $policy = Join-Path $workspace 'approved-policy.json'
    [IO.File]::WriteAllText($policy, (@{ schemaVersion = 1; hostName = 'fixture-host'; mode = 'Peer' } | ConvertTo-Json))
    $executable = (Get-Command pwsh -ErrorAction Stop).Source
    $destination = Join-Path $workspace 'runtime & escaped'
    $plan = Get-Usb4PeerInstallPlan -PolicySource $policy -ControllerSource $controller -Destination $destination -Executable $executable -CurrentHost 'fixture-host'

    # Selector: SchedulerCimShapeRetainsDefaultEnabled. Real Task Scheduler
    # exposes Settings.Enabled and can omit Enabled entirely from exported XML.
    $cimTask = [pscustomobject]@{ TaskName = 'legacy'; TaskPath = '\'; State = 'Ready'; Settings = [pscustomobject]@{ Enabled = $true }
        Principal = [pscustomobject]@{ UserId = 'SYSTEM'; LogonType = 'ServiceAccount'; RunLevel = 'Highest' }
    }
    $defaultXml = '<Task><Settings><Hidden>true</Hidden></Settings></Task>'
    $snapshot = ConvertTo-Usb4ScheduledTaskSnapshot -Task $cimTask -Xml $defaultXml
    Assert-InstallCondition ($snapshot.Enabled -and $snapshot.Xml -ceq $defaultXml) 'Missing XML default changed the CIM enabled state.'
    Assert-InstallCondition ($snapshot.SystemPrincipal -and $snapshot.HighestPrincipal) 'Actual SYSTEM service-account principal was not retained.'
    $cimTask.Principal.LogonType = 'Interactive'
    $snapshot = ConvertTo-Usb4ScheduledTaskSnapshot -Task $cimTask -Xml $defaultXml
    Assert-InstallCondition (-not $snapshot.SystemPrincipal) 'Interactive principal was accepted as a SYSTEM service account.'
    $cimTask.Principal.LogonType = 'ServiceAccount'
    $cimTask.Settings.Enabled = $false
    $snapshot = ConvertTo-Usb4ScheduledTaskSnapshot -Task $cimTask -Xml $defaultXml
    Assert-InstallCondition (-not $snapshot.Enabled) 'Disabled task became enabled while exporting its preimage.'
    $cimTask.State = 'Running'
    $snapshot = ConvertTo-Usb4ScheduledTaskSnapshot -Task $cimTask -Xml $defaultXml
    Assert-InstallCondition $snapshot.Running 'Running task was treated as quiescent.'
    $cimTask.Settings.Enabled = $null
    Assert-InstallThrows { ConvertTo-Usb4ScheduledTaskSnapshot -Task $cimTask -Xml $defaultXml } 'invalid enabled flag'
    Write-Output 'PASS: SchedulerCimShapeRetainsDefaultEnabled'

    # Selector: PurePlanAndExplicitTaskContract. Detects unsafe startup identity,
    # quoting, missing hotplug/resume/fallback, wake behavior and planning writes.
    Assert-InstallCondition (-not (Test-Path -LiteralPath $destination)) 'Planning created a runtime directory.'
    $xml = [xml]$plan.taskXml
    Assert-InstallCondition ($xml.Task.Principals.Principal.UserId -eq 'S-1-5-18' -and $xml.Task.Principals.Principal.RunLevel -eq 'HighestAvailable') 'Task privilege contract is wrong.'
    Assert-InstallCondition ($null -eq $xml.Task.Principals.Principal.SelectSingleNode("*[local-name()='LogonType']")) 'The API ServiceAccount enum leaked into invalid task XML.'
    Assert-InstallCondition ($xml.Task.Settings.MultipleInstancesPolicy -eq 'IgnoreNew' -and $xml.Task.Settings.ExecutionTimeLimit -eq 'PT2M') 'Task runtime/overlap is unbounded.'
    Assert-InstallCondition ($xml.Task.Settings.WakeToRun -eq 'false' -and $xml.Task.Settings.Enabled -eq 'false') 'Task starts enabled or wakes the machine.'
    Assert-InstallCondition ($xml.Task.Triggers.CalendarTrigger.Repetition.Interval -eq 'PT1M' -and $null -ne $xml.Task.Triggers.BootTrigger) 'Boot or one-minute recovery trigger missing.'
    Assert-InstallCondition ($xml.Task.Triggers.EventTrigger.Subscription -match 'EventID=10000' -and $xml.Task.Triggers.EventTrigger.Subscription -match 'EventID=10001' -and $xml.Task.Triggers.EventTrigger.Subscription -match 'Power-Troubleshooter') 'Link/resume event recovery missing.'
    Assert-InstallCondition ($xml.Task.Actions.Exec.Command -ceq $executable -and $xml.Task.Actions.Exec.Arguments.Contains($plan.controllerPath)) 'Escaped absolute action did not roundtrip XML.'
    Assert-InstallCondition ($xml.Task.Actions.Exec.Arguments -match '-NoProfile -NonInteractive -WindowStyle Hidden' -and $xml.Task.Actions.Exec.Arguments.EndsWith(' -Apply')) 'Task action is profile-dependent or not applying policy.'
    Assert-InstallCondition ($plan.revision -ceq 'r1' -and $plan.taskXml -notmatch 'vigil|pcai-tb|agent-bus|Register-ThunderboltPeer') 'Standalone task depends on a lab/native discovery service.'
    $operations = New-TaskFixture
    $legacy = New-LegacyTaskFixture
    $result = Invoke-Usb4PeerInstall -Plan $plan -Operations $operations -ReplaceLegacyTasks
    Assert-InstallCondition ($result.State -eq 'Planned' -and -not $result.Applied -and $script:TaskCalls.Count -eq 0 -and -not (Test-Path -LiteralPath $destination)) 'DryRun changed tasks, ACLs or files.'
    Write-Output 'PASS: PurePlanAndExplicitTaskContract'

    # Selector: PeerReadinessUsesAuthoritativeInboxInventory. Protects inbox
    # package admission. Detects spoofed published identity, unclear provider
    # output or a path outside the Windows store. Needs a synthetic Windows
    # directory and an injected servicing provider. Breadcrumb:
    # Install-Usb4PeerNetwork.ps1::Test-Usb4InboxDriverPackage.
    $fixtureWindows = Join-Path $workspace 'windows-inventory'
    $publishedFolder = Join-Path $fixtureWindows 'INF'
    [IO.Directory]::CreateDirectory($publishedFolder) | Out-Null
    $neverInventory = { throw 'missing published INF invoked the servicing provider' }
    Assert-InstallCondition (-not (Test-Usb4InboxDriverPackage -WindowsDirectory $fixtureWindows -GetDriver $neverInventory)) 'Missing published package was promoted to staged.'
    $publishedInf = Join-Path $publishedFolder 'usb4p2pnetadapter.inf'
    [IO.File]::WriteAllText($publishedInf, 'synthetic inbox INF')
    $script:FixtureDism = [pscustomobject]@{
        Driver = 'usb4p2pnetadapter.inf'; Inbox = $true; ClassName = 'Net'; ProviderName = 'Microsoft'
        OriginalFileName = Join-Path $fixtureWindows 'System32/DriverStore/FileRepository/usb4p2pnetadapter.inf_amd64_fixture/usb4p2pnetadapter.inf'
    }
    $readDism = {
        param($Inf)
        if ($Inf -cne 'usb4p2pnetadapter.inf') { throw 'Unexpected package lookup' }
        $script:FixtureDism
    }
    Assert-InstallCondition (Test-Usb4InboxDriverPackage -WindowsDirectory $fixtureWindows -GetDriver $readDism) 'The exact Windows inbox record was refused.'
    $script:FixtureDism.Inbox = $false
    Assert-InstallCondition (-not (Test-Usb4InboxDriverPackage -WindowsDirectory $fixtureWindows -GetDriver $readDism)) 'A non-inbox Driver Store record passed.'
    $script:FixtureDism.Inbox = $true
    $script:FixtureDism.Driver = 'oem14.inf'
    Assert-InstallCondition (-not (Test-Usb4InboxDriverPackage -WindowsDirectory $fixtureWindows -GetDriver $readDism)) 'An OEM-published package passed.'
    $script:FixtureDism.Driver = 'usb4p2pnetadapter.inf'
    $script:FixtureDism.OriginalFileName = $publishedInf
    Assert-InstallThrows { Test-Usb4InboxDriverPackage -WindowsDirectory $fixtureWindows -GetDriver $readDism } 'Driver Store'
    Assert-InstallThrows { Test-Usb4InboxDriverPackage -WindowsDirectory $fixtureWindows -GetDriver { throw 'synthetic servicing access denied' } } 'servicing access denied'
    Write-Output 'PASS: PeerReadinessUsesAuthoritativeInboxInventory'

    # Selector: PeerReadinessDistinguishesDriverDeviceAndAdapter. Protects an
    # explicit installation gate. Detects missing, stale, ambiguous or invented
    # adapter identities. Needs synthetic driver, PnP and network provider rows.
    # Breadcrumb: Install-Usb4PeerNetwork.ps1::Get-Usb4PeerInstallReadiness.
    $readiness = @{
        GetDriverPackage = { $script:FixtureDriver }
        GetDevnodes = { $script:FixtureDevnodes }
        GetAdapters = { $script:FixtureAdapters }
        GetSignedDrivers = { $script:FixtureSignedDrivers }
    }
    $fixturePnp = 'USB4\VEN_1111&DEV_2222&PROT_USB4NET\fixture'
    $fixtureMac = '021122334455'
    $fixtureAdapter = [pscustomobject]@{
        PnPDeviceID = $fixturePnp; InterfaceGuid = '11111111-2222-3333-4444-555555555555'
        ifIndex = 17; MacAddress = '02-11-22-33-44-55'; Status = 'Up'
    }
    $fixtureNode = [pscustomobject]@{ InstanceId = $fixturePnp; Class = 'Net'; Status = 'OK' }
    $fixtureBoundDriver = [pscustomobject]@{
        DeviceID = $fixturePnp; IsSigned = $true; InfName = 'usb4p2pnetadapter.inf'
        DriverProviderName = 'Microsoft'; Signer = 'Microsoft Windows'
    }
    $script:FixtureSignedDrivers = @($fixtureBoundDriver)
    $script:FixtureDriver = $false
    $script:FixtureDevnodes = @()
    $script:FixtureAdapters = @()
    $state = Get-Usb4PeerInstallReadiness -AdapterMac $fixtureMac -Operations $readiness
    Assert-InstallCondition ($state.State -ceq 'DriverPackageAbsent' -and -not $state.Ready) 'An absent inbox package passed readiness.'
    $script:FixtureDriver = $true
    $script:FixtureDevnodes = @([pscustomobject]@{ InstanceId = 'USB4\VEN_1111&NOT_PROT_USB4NET\fixture'; Class = 'Net'; Status = 'OK' })
    $state = Get-Usb4PeerInstallReadiness -AdapterMac $fixtureMac -Operations $readiness
    Assert-InstallCondition ($state.State -ceq 'NoUsb4NetDevnode' -and $state.DriverPackage -ceq 'Staged' -and -not $state.Ready) 'A staged package or lookalike protocol was treated as a present USB4NET device.'
    $script:FixtureDevnodes = @($fixtureNode)
    $state = Get-Usb4PeerInstallReadiness -AdapterMac $fixtureMac -Operations $readiness
    Assert-InstallCondition ($state.State -ceq 'NoUsb4NetInterface' -and -not $state.Ready) 'A PnP node without a network adapter passed.'
    $script:FixtureAdapters = @($fixtureAdapter)
    $fixtureAdapter.Status = 'Disconnected'
    $state = Get-Usb4PeerInstallReadiness -AdapterMac $fixtureMac -Operations $readiness
    Assert-InstallCondition ($state.State -ceq 'Disconnected' -and -not $state.Ready) 'A disconnected interface passed.'
    $fixtureAdapter.Status = 'Up'
    $state = Get-Usb4PeerInstallReadiness -AdapterMac '0266778899AA' -Operations $readiness
    Assert-InstallCondition ($state.State -ceq 'StalePolicyMac' -and -not $state.Ready) 'A live USB4 interface with a different MAC passed.'
    $state = Get-Usb4PeerInstallReadiness -AdapterMac $fixtureMac -Operations $readiness
    Assert-InstallCondition ($state.State -ceq 'Ready' -and $state.Ready -and $state.InterfaceIndex -eq 17 -and
        $state.InterfaceGuid -ceq $fixtureAdapter.InterfaceGuid -and $state.PnpInstanceId -ceq $fixturePnp -and
        $state.BoundDriverVerified -and -not $state.RuntimeQualified) 'The exact positive control failed or was counted as packet proof.'
    foreach ($negative in @(
            @{ Key = 'IsSigned'; Value = $false },
            @{ Key = 'InfName'; Value = 'oem14.inf' },
            @{ Key = 'DriverProviderName'; Value = 'Fixture vendor' },
            @{ Key = 'Signer'; Value = $null },
            @{ Key = 'DeviceID'; Value = 'USB4\VEN_1111&PROT_USB4NET\unrelated' })) {
        $original = $fixtureBoundDriver.($negative.Key)
        $fixtureBoundDriver.($negative.Key) = $negative.Value
        $state = Get-Usb4PeerInstallReadiness -AdapterMac $fixtureMac -Operations $readiness
        Assert-InstallCondition ($state.State -ceq 'UnverifiedDriver' -and -not $state.Ready -and -not $state.BoundDriverVerified) "Invalid signed-driver evidence passed: $($negative.Key)."
        $fixtureBoundDriver.($negative.Key) = $original
    }
    $alias = [pscustomobject]@{
        PnPDeviceID = 'PCI\fixture\ethernet'; InterfaceGuid = '22222222-2222-3333-4444-555555555555'
        ifIndex = 18; MacAddress = '02:11:22:33:44:55'; Status = 'Up'
    }
    $script:FixtureAdapters = @($fixtureAdapter, $alias)
    $state = Get-Usb4PeerInstallReadiness -AdapterMac $fixtureMac -Operations $readiness
    Assert-InstallCondition ($state.State -ceq 'AmbiguousAdapter' -and -not $state.Ready) 'Duplicate or unrelated MAC alias was accepted.'
    $alias.MacAddress = '02-66-77-88-99-AA'
    $alias.InterfaceGuid = ([guid]$fixtureAdapter.InterfaceGuid).ToString('N')
    $state = Get-Usb4PeerInstallReadiness -AdapterMac $fixtureMac -Operations $readiness
    Assert-InstallCondition ($state.State -ceq 'AmbiguousAdapter' -and -not $state.Ready) 'An alias using alternate GUID formatting was accepted.'
    $script:FixtureAdapters = @($fixtureAdapter)
    $script:FixtureDevnodes = @($fixtureNode, $fixtureNode)
    $state = Get-Usb4PeerInstallReadiness -AdapterMac $fixtureMac -Operations $readiness
    Assert-InstallCondition ($state.State -ceq 'AmbiguousAdapter' -and -not $state.Ready) 'Duplicate PnP instance evidence was accepted.'
    $script:FixtureDevnodes = @($fixtureNode)
    $providerError = $readiness.Clone()
    $providerError.GetAdapters = { throw 'synthetic access denial' }
    $state = Get-Usb4PeerInstallReadiness -AdapterMac $fixtureMac -Operations $providerError
    Assert-InstallCondition ($state.State -ceq 'InventoryUnavailable' -and $state.FailedProbe -ceq 'NetAdapter' -and -not $state.Ready) 'A failed provider query was treated as absence or readiness.'
    $fixtureAdapter.MacAddress = 'invalid'
    $state = Get-Usb4PeerInstallReadiness -AdapterMac $fixtureMac -Operations $readiness
    Assert-InstallCondition ($state.State -ceq 'InventoryUnavailable' -and -not $state.Ready) 'A malformed live MAC was treated as stale policy evidence.'
    $fixtureAdapter.MacAddress = '02-11-22-33-44-55'
    Write-Output 'PASS: PeerReadinessDistinguishesDriverDeviceAndAdapter'

    # Selector: PeerReadinessGatePrecedesInstallationMutation. Protects opt-in
    # Apply and legacy planning. Detects source drift, premature filesystem or
    # scheduler changes, or an involuntary inventory probe. Needs synthetic
    # inventory, controller policy and task/ACL fixtures.
    # Breadcrumb: Install-Usb4PeerNetwork.ps1::Get-Usb4PeerInstallPlan/Invoke-Usb4PeerInstall.
    $realController = Join-Path $PSScriptRoot '../../Tools/SystemScripts/Networking/Invoke-Usb4PeerNetwork.ps1'
    $readinessPolicy = Join-Path $workspace 'readiness-policy.json'
    [IO.File]::WriteAllText($readinessPolicy, (@{
                schemaVersion = 1; hostName = 'fixture-host'; mode = 'Peer'; adapterMac = '02:11:22:33:44:55'
                peerMac = '02:66:77:88:99:AA'; peerLinkLocal = 'fe80::2'
                localIPv4 = '10.254.250.1'; peerIPv4 = '10.254.250.2'; prefixLength = 30
            } | ConvertTo-Json))
    $readinessDestination = Join-Path $workspace 'readiness-runtime'
    $readinessPlan = Get-Usb4PeerInstallPlan -PolicySource $readinessPolicy -ControllerSource $realController -Destination $readinessDestination -Executable $executable -CurrentHost 'fixture-host' -IncludeReadinessIdentity
    Assert-InstallCondition ($readinessPlan.adapterMac -ceq $fixtureMac) 'The install gate did not retain the controller-normalized policy MAC.'
    $operations = New-TaskFixture
    $null = New-LegacyTaskFixture
    $mustNotProbe = @{ GetDriverPackage = { throw 'offline plan tried to query driver inventory' } }
    $offline = Invoke-Usb4PeerInstall -Plan $readinessPlan -Operations $operations -ReadinessOperations $mustNotProbe -ReplaceLegacyTasks
    Assert-InstallCondition ($offline.State -ceq 'Planned' -and -not (Test-Path -LiteralPath $readinessDestination)) 'Offline plan ran readiness or wrote files.'
    $policyBeforeDrift = [IO.File]::ReadAllBytes($readinessPolicy)
    try {
        [IO.File]::AppendAllText($readinessPolicy, ' ')
        Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $readinessPlan -Operations $operations -ReadinessOperations $mustNotProbe -Apply -PeerReadiness } 'Source changed after planning'
    }
    finally { [IO.File]::WriteAllBytes($readinessPolicy, $policyBeforeDrift) }
    Assert-InstallCondition ($script:TaskCalls.Count -eq 0 -and -not (Test-Path -LiteralPath $readinessDestination)) 'Policy drift changed files, ACLs or tasks.'
    $fixtureAdapter.Status = 'Disconnected'
    Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $readinessPlan -Operations $operations -ReadinessOperations $readiness -Apply -PeerReadiness -ReplaceLegacyTasks } 'Disconnected'
    Assert-InstallCondition ($script:TaskCalls.Count -eq 0 -and $script:TaskStore['\PC-AI-ThunderboltPeerAgent'].Enabled -and -not (Test-Path -LiteralPath $readinessDestination)) 'Link refusal mutated files, ACLs or tasks.'
    $fixtureAdapter.Status = 'Up'
    $fixtureBoundDriver.IsSigned = $false
    Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $readinessPlan -Operations $operations -ReadinessOperations $readiness -Apply -PeerReadiness } 'UnverifiedDriver'
    Assert-InstallCondition ($script:TaskCalls.Count -eq 0 -and -not (Test-Path -LiteralPath $readinessDestination)) 'Unverified driver evidence changed files, ACLs or tasks.'
    $fixtureBoundDriver.IsSigned = $true
    $installed = Invoke-Usb4PeerInstall -Plan $readinessPlan -Operations $operations -ReadinessOperations $readiness -Apply -PeerReadiness
    Assert-InstallCondition ($installed.State -ceq 'Installed' -and -not $installed.RuntimeQualified -and (Test-Path -LiteralPath $readinessDestination)) 'The admitted synthetic gate did not reach unqualified installation.'
    Write-Output 'PASS: PeerReadinessGatePrecedesInstallationMutation'
    $operations = New-TaskFixture
    $legacy = New-LegacyTaskFixture

    # Selector: SourceAndOwnershipRefusalsPreserveOldTask. Detects changed bytes,
    # malformed source, hash mismatch and foreign-task overwrite before mutation.
    Assert-InstallThrows { Get-Usb4PeerInstallPlan -PolicySource $policy -ControllerSource $controller -Destination $destination -Executable $executable -CurrentHost 'fixture-host' -ExpectedHash ('0' * 64) } 'SHA-256'
    Assert-InstallThrows { Get-Usb4PeerInstallPlan -PolicySource $policy -ControllerSource $controller -Destination $destination -Executable $executable -CurrentHost 'other-host' } 'host refused'
    [IO.File]::AppendAllText($controller, "`n# source changed after plan")
    Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $plan -Operations $operations -Apply -ReplaceLegacyTasks } 'Source changed'
    Assert-InstallCondition ($script:TaskCalls.Count -eq 0 -and $script:TaskStore['\PC-AI-ThunderboltPeerAgent'].Enabled -and -not (Test-Path -LiteralPath $destination)) 'Source refusal changed legacy task or filesystem.'
    [IO.File]::WriteAllText($controller, $controllerText)
    $script:TaskStore['\PC-AI\Usb4PeerNetwork'] = [pscustomobject]@{ Name = 'Usb4PeerNetwork'; Path = '\PC-AI\'; Xml = '<Task><RegistrationInfo><Description>foreign</Description></RegistrationInfo><Settings><Enabled>true</Enabled></Settings><Actions><Exec><Arguments>foreign</Arguments></Exec></Actions><Principals><Principal><UserId>S-1-5-18</UserId></Principal></Principals></Task>'; Enabled = $true }
    Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $plan -Operations $operations -Apply } 'foreign task'
    Assert-InstallCondition ($script:TaskCalls.Count -eq 0) 'Foreign task refusal mutated scheduler state.'
    Write-Output 'PASS: SourceAndOwnershipRefusalsPreserveOldTask'

    # Selector: StagedBytesAndExactLegacyRetirement. Exercises actual copy/hash,
    # immutable revisions/preimages, task readback and no manifest clobbering.
    $operations = New-TaskFixture
    $legacy = New-LegacyTaskFixture
    $other = New-LegacyTaskFixture -Name 'UnrelatedNetworkTask' -Action 'unrelated'
    $legacyOriginalXml = $legacy.Xml
    $result = Invoke-Usb4PeerInstall -Plan $plan -Operations $operations -Apply -ReplaceLegacyTasks
    Assert-InstallCondition ($result.State -eq 'Installed' -and -not $result.RuntimeQualified) 'Installation falsely claims runtime qualification or did not finish.'
    Assert-InstallCondition ($script:TaskStore['\PC-AI\Usb4PeerNetwork'].Enabled -and -not $script:TaskStore['\PC-AI-ThunderboltPeerAgent'].Enabled -and $script:TaskStore['\UnrelatedNetworkTask'].Enabled) 'Installer disabled unrelated task or failed intended task transition.'
    Assert-InstallCondition ((Get-FileHash -LiteralPath $result.ControllerPath -Algorithm SHA256).Hash -ceq $plan.controllerSha256) 'Controller copy hash differs.'
    Assert-InstallCondition ((Get-FileHash -LiteralPath $result.PolicyPath -Algorithm SHA256).Hash -ceq $plan.policySha256) 'Policy copy hash differs.'
    Assert-InstallCondition ([IO.File]::ReadAllText((Join-Path $result.Preimages 'PC-AI-ThunderboltPeerAgent.xml')) -ceq $legacyOriginalXml) 'Legacy XML preimage missing or changed.'
    $verification = Test-Usb4PeerInstallation -Root $destination -Operations $operations
    Assert-InstallCondition ($verification.State -eq 'Verified' -and -not $verification.RuntimeQualified) 'Verification incorrectly claims runtime qualification.'
    $taskBeforeDrift = $script:TaskStore['\PC-AI\Usb4PeerNetwork'].Xml
    $script:TaskStore['\PC-AI\Usb4PeerNetwork'] | Add-Member -NotePropertyName SystemPrincipal -NotePropertyValue $false -Force
    Assert-InstallThrows { Test-Usb4PeerInstallation -Root $destination -Operations $operations } 'settings differ'
    $script:TaskStore['\PC-AI\Usb4PeerNetwork'].SystemPrincipal = $true
    $script:TaskStore['\PC-AI\Usb4PeerNetwork'] | Add-Member -NotePropertyName HighestPrincipal -NotePropertyValue $false -Force
    Assert-InstallThrows { Test-Usb4PeerInstallation -Root $destination -Operations $operations } 'settings differ'
    $script:TaskStore['\PC-AI\Usb4PeerNetwork'].HighestPrincipal = $true
    $defaultOmissions = [xml]$taskBeforeDrift
    foreach ($entry in @(@{ Parent = $defaultOmissions.Task.Settings; Name = 'MultipleInstancesPolicy' }, @{ Parent = $defaultOmissions.Task.Settings; Name = 'WakeToRun' },
            @{ Parent = $defaultOmissions.Task.Triggers.BootTrigger; Name = 'Enabled' }, @{ Parent = $defaultOmissions.Task.Triggers.EventTrigger; Name = 'Enabled' },
            @{ Parent = $defaultOmissions.Task.Triggers.CalendarTrigger; Name = 'Enabled' })) {
        $node = $entry.Parent.SelectSingleNode("*[local-name()='$($entry.Name)']")
        $entry.Parent.RemoveChild($node) | Out-Null
    }
    $script:TaskStore['\PC-AI\Usb4PeerNetwork'].Xml = $defaultOmissions.OuterXml
    $null = Test-Usb4PeerInstallation -Root $destination -Operations $operations
    $script:TaskStore['\PC-AI\Usb4PeerNetwork'].Xml = $taskBeforeDrift
    $taskDrift = [xml]$taskBeforeDrift
    $taskDrift.Task.Actions.Exec.Command = 'C:\foreign.exe'
    $script:TaskStore['\PC-AI\Usb4PeerNetwork'].Xml = $taskDrift.OuterXml
    Assert-InstallThrows { Test-Usb4PeerInstallation -Root $destination -Operations $operations } 'settings differ'
    $taskDrift = [xml]$taskBeforeDrift
    $taskDrift.Task.Actions.Exec.Arguments += ' -UnexpectedSwitch'
    $script:TaskStore['\PC-AI\Usb4PeerNetwork'].Xml = $taskDrift.OuterXml
    Assert-InstallThrows { Test-Usb4PeerInstallation -Root $destination -Operations $operations } 'settings differ'
    $taskDrift = [xml]$taskBeforeDrift
    $taskDrift.Task.Settings.MultipleInstancesPolicy = 'Parallel'
    $script:TaskStore['\PC-AI\Usb4PeerNetwork'].Xml = $taskDrift.OuterXml
    Assert-InstallThrows { Test-Usb4PeerInstallation -Root $destination -Operations $operations } 'settings differ'
    $script:TaskStore['\PC-AI\Usb4PeerNetwork'].Xml = $taskBeforeDrift
    [IO.File]::AppendAllText($result.ControllerPath, "`n# tamper")
    Assert-InstallThrows { Test-Usb4PeerInstallation -Root $destination -Operations $operations } 'hash mismatch'
    $plan2 = Get-Usb4PeerInstallPlan -PolicySource $policy -ControllerSource $controller -Destination $destination -Executable $executable -CurrentHost 'fixture-host'
    Assert-InstallCondition ($plan2.revision -ceq 'r2' -and $plan2.revisionPath -cne $plan.revisionPath) 'Revision naming overwrites a prior source.'
    Write-Output 'PASS: StagedBytesAndExactLegacyRetirement'

    # Selector: PartialInstallRollsBackAndReportsFailedRollback. A mutation that
    # succeeds and then throws must restore previous enabled states and pointer.
    $rollbackDestination = Join-Path $workspace 'rollback-runtime'
    $rollbackPlan = Get-Usb4PeerInstallPlan -PolicySource $policy -ControllerSource $controller -Destination $rollbackDestination -Executable $executable -CurrentHost 'fixture-host'
    $operations = New-TaskFixture
    $legacy = New-LegacyTaskFixture
    $script:FailNewEnable = $true
    Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $rollbackPlan -Operations $operations -Apply -ReplaceLegacyTasks } 'injected enable failure'
    Assert-InstallCondition ($script:TaskStore['\PC-AI-ThunderboltPeerAgent'].Enabled -and -not $script:TaskStore.ContainsKey('\PC-AI\Usb4PeerNetwork')) 'Partial failure left new task or failed to restore legacy enabled state.'
    Assert-InstallCondition (-not (Test-Path -LiteralPath (Join-Path $rollbackDestination 'installed.json')) -and (Test-Path -LiteralPath (Join-Path $rollbackPlan.revisionPath 'preimages/PC-AI-ThunderboltPeerAgent.xml'))) 'Pointer rollback failed or recovery preimages were discarded.'
    $rollbackPlan2 = Get-Usb4PeerInstallPlan -PolicySource $policy -ControllerSource $controller -Destination $rollbackDestination -Executable $executable -CurrentHost 'fixture-host'
    $script:IgnoreRemoval = $true
    Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $rollbackPlan2 -Operations $operations -Apply -ReplaceLegacyTasks } 'rollback removal readback failed'
    Write-Output 'PASS: PartialInstallRollsBackAndReportsFailedRollback'

    # Selector: DangerousInstallPathsAndLegacyMismatchRefused. Detects reserved
    # Windows leaves, filesystem-root targets and unrelated legacy-name actions.
    Assert-InstallThrows { Assert-Usb4InstallPath ([IO.Path]::GetPathRoot($workspace)) } 'filesystem root'
    Assert-InstallThrows { Assert-Usb4InstallPath (Join-Path $workspace 'NUL.txt') } 'Reserved'
    Assert-InstallThrows { Assert-Usb4InstallPath (Join-Path $workspace '$null') } 'Reserved'
    $operations = New-TaskFixture
    $null = New-LegacyTaskFixture -Action 'unrelated program'
    Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $plan -Operations $operations -ReplaceLegacyTasks } 'does not match'
    Assert-InstallCondition ($script:TaskCalls.Count -eq 0) 'Legacy mismatch changed host state.'
    $operations = New-TaskFixture
    $activeLegacy = New-LegacyTaskFixture
    $activeLegacy.Running = $true
    Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $plan -Operations $operations -Apply -ReplaceLegacyTasks } 'Legacy controller task is active'
    Assert-InstallCondition ($script:TaskCalls.Count -eq 0 -and $activeLegacy.Enabled) 'Active legacy controller was interrupted or overlapped.'
    $foreignRoot = Join-Path $workspace 'unowned-runtime'
    [IO.Directory]::CreateDirectory($foreignRoot) | Out-Null
    [IO.File]::WriteAllText((Join-Path $foreignRoot 'foreign.txt'), 'retain this work')
    $foreignPlan = Get-Usb4PeerInstallPlan -PolicySource $policy -ControllerSource $controller -Destination $foreignRoot -Executable $executable -CurrentHost 'fixture-host'
    $operations = New-TaskFixture
    Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $foreignPlan -Operations $operations -Apply } 'unowned paths'
    Assert-InstallCondition ($script:TaskCalls.Count -eq 0 -and [IO.File]::ReadAllText((Join-Path $foreignRoot 'foreign.txt')) -ceq 'retain this work') 'Unowned runtime was modified.'
    Write-Output 'PASS: DangerousInstallPathsAndLegacyMismatchRefused'

    # Selector: ConcurrentTaskWriterIsPreserved. Staging may complete, but a new
    # task owner appearing before publication must never be force-overwritten.
    $raceRoot = Join-Path $workspace 'race-runtime'
    $racePlan = Get-Usb4PeerInstallPlan -PolicySource $policy -ControllerSource $controller -Destination $raceRoot -Executable $executable -CurrentHost 'fixture-host'
    $operations = New-TaskFixture
    $script:RaceReads = 0
    $operations.GetTask = { param($Name, $Path)
        $script:RaceReads++
        if ($script:RaceReads -ge 2) {
            [pscustomobject]@{ Name = $Name; Path = $Path; Xml = '<Task><RegistrationInfo><Description>new foreign owner</Description></RegistrationInfo><Settings><Enabled>true</Enabled></Settings></Task>'; Enabled = $true; Running = $false }
        }
        else { $null }
    }
    Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $racePlan -Operations $operations -Apply } 'changed after planning'
    Assert-InstallCondition (@($script:TaskCalls | Where-Object { $_ -match '^(?:register|enabled|remove):' }).Count -eq 0) 'Concurrent task owner was mutated.'
    Write-Output 'PASS: ConcurrentTaskWriterIsPreserved'

    # Selector: ReleaseManifestMalformedForeignOrMismatchedRefusedBeforeMutation.
    # Protects declared source/host/payload binding before task or runtime writes.
    # Detects malformed, foreign, mismatched and coercive duplicate-policy records.
    # Needs GUID-owned temp files and fixture operations; no live scheduler/network.
    # Breadcrumb: Install-Usb4PeerNetwork.ps1::Assert-Usb4ReleaseBinding/Get-Usb4PeerInstallPlan.
    $releasePolicy = Join-Path $workspace 'release-policy.json'
    $releaseHost = [Environment]::MachineName
    [IO.File]::WriteAllText($releasePolicy, (@{ schemaVersion = 1; hostName = $releaseHost; mode = 'Peer' } | ConvertTo-Json))
    $releaseSource = Join-Path $workspace 'release.json'
    $policyRecord = @{ path = 'Config/usb4-fleet/fixture-policy.json'; sha256 = (Get-FileHash -LiteralPath $releasePolicy -Algorithm SHA256).Hash; size = (Get-Item -LiteralPath $releasePolicy).Length; gitBlob = ('a' * 40) }
    $release = @{ schemaVersion = 1; artifactType = 'pcai-usb4-fleet-release'; kind = 'deployable'; runtimeQualified = $false;
        source = @{ repository = 'https://github.com/David-Martel/PC-AI'; commit = ('b' * 40) };
        host   = @{ id = $releaseHost; platform = 'windows'; architecture = (Get-Usb4ReleaseArchitecture) };
        policy = $policyRecord;
        files  = @(@{ path = 'Tools/SystemScripts/Networking/Invoke-Usb4PeerNetwork.ps1'; sha256 = (Get-FileHash -LiteralPath $controller -Algorithm SHA256).Hash; size = (Get-Item -LiteralPath $controller).Length; gitBlob = ('c' * 40) },
            @{ path = 'Tools/SystemScripts/Networking/Install-Usb4PeerNetwork.ps1'; sha256 = (Get-FileHash -LiteralPath $SourcePath -Algorithm SHA256).Hash; size = (Get-Item -LiteralPath $SourcePath).Length; gitBlob = ('d' * 40) }, $policyRecord)
    }
    $releaseDestination = Join-Path $workspace 'release-runtime'
    $policyScalarCases = @('PolicyScalarHashArray', 'PolicyScalarHashBoolean', 'PolicyScalarHashNumber', 'PolicyScalarHashNull', 'PolicyScalarHashObject', 'PolicyScalarHashInvalidHex',
        'PolicyScalarSizeString', 'PolicyScalarSizeArray', 'PolicyScalarSizeBoolean', 'PolicyScalarSizeNull', 'PolicyScalarSizeObject', 'PolicyScalarSizeNegative', 'PolicyScalarSizeFraction')
    foreach ($case in (@('Malformed', 'ForeignHost', 'HostArray', 'SchemaString', 'SchemaBoolean', 'KindArray', 'WrongArchitecture', 'WrongPlatform', 'WrongKind', 'ControllerHash', 'InstallerHash', 'PolicyHash', 'PolicyRecord', 'DuplicatePayload', 'Commit', 'PayloadSize') + $policyScalarCases)) {
        $bad = $release | ConvertTo-Json -Depth 10 | ConvertFrom-Json -AsHashtable
        switch ($case) {
            'ForeignHost' { $bad.host.id = 'foreign-host' }
            'HostArray' { $bad.host.id = @($releaseHost) }
            'SchemaString' { $bad.schemaVersion = '1' }
            'SchemaBoolean' { $bad.schemaVersion = $true }
            'KindArray' { $bad.kind = @('deployable') }
            'WrongArchitecture' { $bad.host.architecture = $(if ((Get-Usb4ReleaseArchitecture) -eq 'x86') { 'x86_64' } else { 'x86' }) }
            'WrongPlatform' { $bad.host.platform = 'linux' }
            'WrongKind' { $bad.kind = 'source-only' }
            'ControllerHash' { $bad.files[0].sha256 = '0' * 64 }
            'InstallerHash' { $bad.files[1].sha256 = '0' * 64 }
            'PolicyHash' { $bad.files[2].sha256 = '0' * 64 }
            'PolicyRecord' { $bad.policy.sha256 = '0' * 64 }
            'DuplicatePayload' { $bad.files += $bad.files[0] }
            'Commit' { $bad.source.commit = 'main' }
            'PayloadSize' { $bad.files[0].size++ }
            'PolicyScalarHashArray' { $bad.policy.sha256 = @($policyRecord.sha256) }
            'PolicyScalarHashBoolean' { $bad.policy.sha256 = $true }
            'PolicyScalarHashNumber' { $bad.policy.sha256 = 42 }
            'PolicyScalarHashNull' { $bad.policy.sha256 = $null }
            'PolicyScalarHashObject' { $bad.policy.sha256 = @{ value = $policyRecord.sha256 } }
            'PolicyScalarHashInvalidHex' { $bad.policy.sha256 = 'z' * 64 }
            'PolicyScalarSizeString' { $bad.policy.size = [string]$policyRecord.size }
            'PolicyScalarSizeArray' { $bad.policy.size = @($policyRecord.size) }
            'PolicyScalarSizeBoolean' { $bad.policy.size = $true }
            'PolicyScalarSizeNull' { $bad.policy.size = $null }
            'PolicyScalarSizeObject' { $bad.policy.size = @{ value = $policyRecord.size } }
            'PolicyScalarSizeNegative' { $bad.policy.size = -1 }
            'PolicyScalarSizeFraction' { $bad.policy.size = 0.5 }
        }
        $text = $(if ($case -eq 'Malformed') { '{invalid' } else { $bad | ConvertTo-Json -Depth 10 })
        [IO.File]::WriteAllText($releaseSource, $text)
        $operations = New-TaskFixture
        $refusalPattern = if ($case -in $policyScalarCases) { '^Release policy record hash or size is invalid\.$' } else { '.' }
        Assert-InstallThrows { Get-Usb4PeerInstallPlan -PolicySource $releasePolicy -ControllerSource $controller -Destination $releaseDestination -Executable $executable -CurrentHost $releaseHost -ReleaseManifestSource $releaseSource } $refusalPattern
        Assert-InstallCondition ($script:TaskCalls.Count -eq 0 -and -not (Test-Path -LiteralPath $releaseDestination)) "$case release refusal touched task or runtime state."
    }
    Write-Output 'PASS: ReleaseManifestMalformedForeignOrMismatchedRefusedBeforeMutation'

    # Selector: ReleaseBindingPrecedesControllerExecution.
    # Protects Plan/DryRun from executing controller bytes rejected by the release.
    # Detects controller dot-source before optional release hash/size validation.
    # Needs an inert marker-writing source in the owned GUID temp workspace only.
    # Breadcrumb: Install-Usb4PeerNetwork.ps1::Get-Usb4PeerInstallPlan.
    $rejectedControllerMarker = Join-Path $workspace 'rejected-controller-executed.marker'
    $controllerPreimage = [IO.File]::ReadAllBytes($controller)
    $escapedControllerMarker = $rejectedControllerMarker.Replace("'", "''")
    $rejectedControllerText = "[IO.File]::WriteAllText('$escapedControllerMarker', 'unapproved controller executed')`n" + $controllerText
    Assert-InstallCondition (-not (Test-Path -LiteralPath $rejectedControllerMarker)) 'Controller execution marker fixture already exists.'
    try {
        [IO.File]::WriteAllText($releaseSource, ($release | ConvertTo-Json -Depth 10))
        [IO.File]::WriteAllText($controller, $rejectedControllerText)
        $operations = New-TaskFixture
        Assert-InstallThrows { Get-Usb4PeerInstallPlan -PolicySource $releasePolicy -ControllerSource $controller -Destination $releaseDestination -Executable $executable -CurrentHost $releaseHost -ReleaseManifestSource $releaseSource } 'Release payload hash or size'
        Assert-InstallCondition (-not (Test-Path -LiteralPath $rejectedControllerMarker)) 'A controller rejected by release binding executed before refusal.'
        Assert-InstallCondition ($script:TaskCalls.Count -eq 0 -and -not (Test-Path -LiteralPath $releaseDestination)) 'Rejected controller binding touched task or runtime state.'
    }
    finally {
        [IO.File]::WriteAllBytes($controller, $controllerPreimage)
    }
    Write-Output 'PASS: ReleaseBindingPrecedesControllerExecution'

    # Selector: ChangedReleaseManifestPreservesTasks.
    # Protects exact approved manifest bytes between planning and installation.
    # Detects post-plan source drift accepted before task/runtime publication.
    # Needs temp files and fixture operations; breadcrumb: Invoke-Usb4PeerInstall.
    [IO.File]::WriteAllText($releaseSource, ($release | ConvertTo-Json -Depth 10))
    $releasePlan = Get-Usb4PeerInstallPlan -PolicySource $releasePolicy -ControllerSource $controller -Destination $releaseDestination -Executable $executable -CurrentHost $releaseHost -ReleaseManifestSource $releaseSource
    $changed = $release | ConvertTo-Json -Depth 10 | ConvertFrom-Json -AsHashtable
    $changed.source.commit = 'e' * 40
    [IO.File]::WriteAllText($releaseSource, ($changed | ConvertTo-Json -Depth 10))
    $operations = New-TaskFixture
    Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $releasePlan -Operations $operations -Apply } 'changed after planning'
    Assert-InstallCondition ($script:TaskCalls.Count -eq 0 -and -not (Test-Path -LiteralPath $releaseDestination)) 'Release race made task or runtime changes.'
    Write-Output 'PASS: ChangedReleaseManifestPreservesTasks'

    # Selector: ImmutableReleaseReadbackAndInstalledPayloadBinding.
    # Protects retained manifest/payload/source readback without runtime qualification.
    # Detects changed copy, ACL-hook race and inconsistent installed payload hashes.
    # Needs temp files and fixture operations; breadcrumb: Test-Usb4PeerInstallation.
    [IO.File]::WriteAllText($releaseSource, ($release | ConvertTo-Json -Depth 10))
    $releaseResult = Invoke-Usb4PeerInstall -Plan $releasePlan -Operations $operations -Apply
    $installedPath = Join-Path $releaseDestination 'installed.json'
    $installedBytes = [IO.File]::ReadAllBytes($installedPath)
    $installedRelease = Get-Content -LiteralPath $installedPath -Raw | ConvertFrom-Json -AsHashtable
    Assert-InstallCondition (-not $releaseResult.RuntimeQualified -and -not $installedRelease.runtimeQualified -and $installedRelease.sourceCommit -eq ('b' * 40) -and $installedRelease.sourceRepository -eq $release.source.repository) 'Install lost declared source provenance or claimed runtime qualification.'
    $expectedAuthenticity = 'NotVerified; declared source identity with matching payload bytes'
    Assert-InstallCondition ($releasePlan.releaseAuthenticity -ceq $expectedAuthenticity -and $installedRelease.releaseAuthenticity -ceq $expectedAuthenticity) 'Plan or installed metadata claimed source authentication from matching payload bytes.'
    Assert-InstallCondition ($installedRelease.releaseManifestPath -eq $releasePlan.releaseManifestPath -and (Get-FileHash -LiteralPath $releasePlan.releaseManifestPath -Algorithm SHA256).Hash -eq $releasePlan.releaseManifestSha256) 'Immutable release manifest copy changed bytes or path.'
    $verification = Test-Usb4PeerInstallation -Root $releaseDestination -Operations $operations
    Assert-InstallCondition ($verification.Installed -and -not $verification.RuntimeQualified) 'Release-bound verification lost optional-less semantics.'
    Assert-InstallCondition ($verification.releaseAuthenticity -ceq $expectedAuthenticity) 'Verification lost the unauthenticated source disposition.'
    $releaseBytes = [IO.File]::ReadAllBytes($releasePlan.releaseManifestPath)
    [IO.File]::AppendAllText($releasePlan.releaseManifestPath, "`n")
    Assert-InstallThrows { Test-Usb4PeerInstallation -Root $releaseDestination -Operations $operations } 'release manifest path or hash mismatch'
    [IO.File]::WriteAllBytes($releasePlan.releaseManifestPath, $releaseBytes)
    $raceOperations = $operations.Clone()
    $script:ReleaseReadbackRacePath = $releasePlan.releaseManifestPath
    $raceOperations.AssertRoot = { param($Path)
        if ($Path -ceq $script:ReleaseReadbackRacePath) { [IO.File]::AppendAllText($Path, "`n") }
    }
    Assert-InstallThrows { Test-Usb4PeerInstallation -Root $releaseDestination -Operations $raceOperations } 'source binding mismatch'
    [IO.File]::WriteAllBytes($releasePlan.releaseManifestPath, $releaseBytes)
    $changed = $release | ConvertTo-Json -Depth 10 | ConvertFrom-Json -AsHashtable
    $changed.files[0].sha256 = '0' * 64
    [IO.File]::WriteAllText($releasePlan.releaseManifestPath, ($changed | ConvertTo-Json -Depth 10))
    $installedRelease.releaseManifestSha256 = (Get-FileHash -LiteralPath $releasePlan.releaseManifestPath -Algorithm SHA256).Hash
    [IO.File]::WriteAllText($installedPath, ($installedRelease | ConvertTo-Json -Depth 10))
    Assert-InstallThrows { Test-Usb4PeerInstallation -Root $releaseDestination -Operations $operations } 'Release payload hash or size'
    [IO.File]::WriteAllBytes($releasePlan.releaseManifestPath, $releaseBytes); [IO.File]::WriteAllBytes($installedPath, $installedBytes)
    Write-Output 'PASS: ImmutableReleaseReadbackAndInstalledPayloadBinding'

    # Selector: FailedReleaseInstallationPreservesPreimagesAndRollsBack.
    # Protects old task/pointer custody and immutable recovery artifacts on failure.
    # Detects failed enable leaving a new task/pointer or discarding release/preimages.
    # Needs temp files and fixture operations; breadcrumb: Invoke-Usb4PeerInstall catch.
    $releaseRollbackRoot = Join-Path $workspace 'release-rollback'
    $releaseRollbackPlan = Get-Usb4PeerInstallPlan -PolicySource $releasePolicy -ControllerSource $controller -Destination $releaseRollbackRoot -Executable $executable -CurrentHost $releaseHost -ReleaseManifestSource $releaseSource
    $operations = New-TaskFixture; $legacy = New-LegacyTaskFixture; $script:FailNewEnable = $true
    Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $releaseRollbackPlan -Operations $operations -Apply -ReplaceLegacyTasks } 'injected enable failure'
    Assert-InstallCondition ($script:TaskStore['\PC-AI-ThunderboltPeerAgent'].Enabled -and -not $script:TaskStore.ContainsKey('\PC-AI\Usb4PeerNetwork') -and -not (Test-Path -LiteralPath (Join-Path $releaseRollbackRoot 'installed.json'))) 'Release install failure did not restore original task/pointer custody.'
    Assert-InstallCondition ((Get-FileHash -LiteralPath $releaseRollbackPlan.releaseManifestPath -Algorithm SHA256).Hash -eq $releaseRollbackPlan.releaseManifestSha256 -and (Test-Path -LiteralPath (Join-Path $releaseRollbackPlan.revisionPath 'preimages/PC-AI-ThunderboltPeerAgent.xml'))) 'Failed release install discarded exact recovery evidence.'
    Write-Output 'PASS: FailedReleaseInstallationPreservesPreimagesAndRollsBack'

    # Selector: InstalledPeerSshAccessRequiresExactOptIn.
    # Protects an installed Peer policy, approved helper and explicit SSH scope.
    # Detects default, DryRun or WhatIf Apply, wrong hashes, ambiguous adapters,
    # non-Peer mode and discarded delegate receipts. Needs owned temp files and
    # inert OS boundaries. Breadcrumb: Invoke-Usb4InstalledPeerSshAccess.
    $sshPolicy = Join-Path $workspace 'approved-ssh-peer-policy.json'
    $sshPolicyFields = @{ schemaVersion = 1; hostName = 'fixture-host'; mode = 'Peer'
        adapterMac = '02-00-00-00-00-01'; peerMac = '02-00-00-00-00-02'
        localIPv4 = '172.31.240.69'; peerIPv4 = '172.31.240.70'; prefixLength = 30 }
    [IO.File]::WriteAllText($sshPolicy, ($sshPolicyFields | ConvertTo-Json))
    $sshRoot = Join-Path $workspace 'ssh-onboarding-runtime'
    $sshInstallPlan = Get-Usb4PeerInstallPlan -PolicySource $sshPolicy -ControllerSource $controller -Destination $sshRoot -Executable $executable -CurrentHost 'fixture-host'
    $sshInstallerOperations = New-TaskFixture
    $sshInstall = Invoke-Usb4PeerInstall -Plan $sshInstallPlan -Operations $sshInstallerOperations -Apply
    Assert-InstallCondition ($sshInstall.State -ceq 'Installed' -and -not $sshInstall.PSObject.Properties['sshReceipt']) 'Ordinary controller Apply implicitly onboarded SSH.'
    $script:TaskCalls.Clear()
    $sshHelper = Join-Path $workspace 'approved-ssh-helper.ps1'
    [IO.File]::WriteAllText($sshHelper, @'
function Invoke-Usb4PeerSshAccess {
    param([Collections.IDictionary]$Request, [switch]$Apply)
    if ($Apply) { $script:SshFixtureApplyCount++ }
    @{ schema = 'pcai.usb4-peer-ssh-access/v1'; status = $(if ($Apply) { 'Added' } else { 'Planned' });
        request = $Request; helperRoot = $PSScriptRoot; qualification = 'NotRuntimeQualified' }
}
'@)
    $script:SshFixtureApplyCount = 0
    $script:SshFixtureAdapters = @([pscustomobject]@{ Name = 'fixture USB4'; InterfaceGuid = '342a52c7-65cd-4001-841a-d7fbf3f091b4'
            Status = 'Up'; MacAddress = '02-00-00-00-00-01'; PnPDeviceID = 'USB4\VEN_8086&PROT_USB4NET\FIXTURE' })
    $sshArgs = @{ Root = $sshRoot; CurrentHost = 'fixture-host'; ExpectedPolicySha256 = $sshInstallPlan.policySha256
        HelperPath = $sshHelper; ExpectedHelperSha256 = (Get-FileHash -LiteralPath $sshHelper).Hash
        ProgramPath = 'C:\Windows\System32\OpenSSH\sshd.exe'; ServiceBinding = 'Executable'
        InstallerOperations = $sshInstallerOperations; GetAdapters = { $script:SshFixtureAdapters } }
    foreach ($sshReceipt in @((Invoke-Usb4InstalledPeerSshAccess @sshArgs),
            (Invoke-Usb4InstalledPeerSshAccess @sshArgs -Apply -DryRun),
            (Invoke-Usb4InstalledPeerSshAccess @sshArgs -Apply -WhatIf 6>$null))) {
        Assert-InstallCondition ($sshReceipt.status -ceq 'Planned' -and $sshReceipt.helperRoot -ceq $workspace) 'Planning applied SSH or lost the approved helper script root.'
    }
    Assert-InstallCondition ($script:SshFixtureApplyCount -eq 0) 'Planning, DryRun or WhatIf applied the helper.'
    $productionPlanArgs = $sshArgs.Clone()
    $productionPlanArgs.HelperPath = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../Tools/SystemScripts/Networking/Set-Usb4PeerSshAccess.ps1'))
    $productionPlanArgs.ExpectedHelperSha256 = (Get-FileHash -LiteralPath $productionPlanArgs.HelperPath).Hash
    $productionReceipt = Invoke-Usb4InstalledPeerSshAccess @productionPlanArgs -Apply -DryRun
    Assert-InstallCondition ($productionReceipt.status -ceq 'Planned' -and -not $productionReceipt.mutationAttempted -and
        $productionReceipt.plan.rule.localPorts -ceq '22' -and $productionReceipt.plan.rule.localAddresses -ceq $sshPolicyFields.localIPv4 -and
        $productionReceipt.plan.rule.remoteAddresses -ceq $sshPolicyFields.peerIPv4) 'The real pinned helper did not plan the exact private TCP22 scope without mutation.'
    $pinnedHash = $sshArgs.ExpectedPolicySha256
    $sshArgs.ExpectedPolicySha256 = '0' * 64
    Assert-InstallThrows { Invoke-Usb4InstalledPeerSshAccess @sshArgs -Apply } 'policy.*hash'
    $sshArgs.ExpectedPolicySha256 = $pinnedHash
    $installedPolicyBytes = [IO.File]::ReadAllBytes($sshInstallPlan.policyPath)
    [IO.File]::AppendAllText($sshInstallPlan.policyPath, "`n")
    Assert-InstallThrows { Invoke-Usb4InstalledPeerSshAccess @sshArgs -Apply } 'file hash mismatch'
    [IO.File]::WriteAllBytes($sshInstallPlan.policyPath, $installedPolicyBytes)
    $helperBytes = [IO.File]::ReadAllBytes($sshHelper)
    [IO.File]::AppendAllText($sshHelper, "`n")
    Assert-InstallThrows { Invoke-Usb4InstalledPeerSshAccess @sshArgs -Apply } 'helper.*hash'
    [IO.File]::WriteAllBytes($sshHelper, $helperBytes)
    $approvedAdapter = $script:SshFixtureAdapters[0]
    $script:SshFixtureAdapters += $approvedAdapter
    Assert-InstallThrows { Invoke-Usb4InstalledPeerSshAccess @sshArgs -Apply } 'exact.*USB4.*adapter'
    $script:SshFixtureAdapters = @($approvedAdapter)
    $sshPolicyFields.mode = 'Provider'
    [IO.File]::WriteAllText($sshPolicy, ($sshPolicyFields | ConvertTo-Json))
    $providerRoot = Join-Path $workspace 'provider-ssh-refusal'
    $providerPlan = Get-Usb4PeerInstallPlan -PolicySource $sshPolicy -ControllerSource $controller -Destination $providerRoot -Executable $executable -CurrentHost 'fixture-host'
    $savedSshTaskStore = $script:TaskStore
    $providerOperations = New-TaskFixture
    $null = Invoke-Usb4PeerInstall -Plan $providerPlan -Operations $providerOperations -Apply
    $providerArgs = $sshArgs.Clone()
    $providerArgs.Root = $providerRoot; $providerArgs.ExpectedPolicySha256 = $providerPlan.policySha256
    $providerArgs.InstallerOperations = $providerOperations
    Assert-InstallThrows { Invoke-Usb4InstalledPeerSshAccess @providerArgs -Apply } 'Peer policy'
    $script:TaskStore = $savedSshTaskStore
    $script:TaskCalls.Clear()
    $sshReceipt = Invoke-Usb4InstalledPeerSshAccess @sshArgs -Apply
    $request = $sshReceipt.request
    Assert-InstallCondition ($script:SshFixtureApplyCount -eq 1 -and $sshReceipt.status -ceq 'Added' -and $sshReceipt.qualification -ceq 'NotRuntimeQualified') 'Approved explicit Apply did not return the original helper receipt exactly once.'
    Assert-InstallCondition ($request.ExpectedHostName -ceq 'fixture-host' -and $request.InterfaceGuid -ceq $approvedAdapter.InterfaceGuid -and $request.ExpectedInterfaceAlias -ceq $approvedAdapter.Name -and $request.ExpectedMac -ceq $sshPolicyFields.adapterMac -and $request.ExpectedPeerMac -ceq $sshPolicyFields.peerMac -and $request.ServiceBinding -ceq 'Executable' -and $request.ProgramPath -ceq $sshArgs.ProgramPath -and $request.Action -ceq 'Add') 'Helper request lost an explicitly enrolled host, adapter, executable or binding.'
    Assert-InstallCondition ($request.LocalAddress.Count -eq 1 -and $request.LocalAddress[0] -ceq $sshPolicyFields.localIPv4 -and $request.RemoteAddress.Count -eq 1 -and $request.RemoteAddress[0] -ceq $sshPolicyFields.peerIPv4 -and $request.EnrolledPrivatePolicy.mode -ceq 'Peer') 'Helper request broadened or swapped the private address pair.'
    Assert-InstallCondition (@($script:TaskCalls | Where-Object { $_ -notlike 'verify-acl:*' }).Count -eq 0) 'Onboarding changed the controller task or runtime ACL.'
    Write-Output 'PASS: InstalledPeerSshAccessRequiresExactOptIn'

    if ($IsWindows) {
        # Selector: WindowsTaskSchemaAndServiceAccount. This invokes the actual
        # scheduler parser in memory, never registering or running a task.
        $scheduler = New-Object -ComObject Schedule.Service
        $scheduler.Connect()
        $definition = $scheduler.NewTask(0)
        $definition.XmlText = $plan.taskXml
        Assert-InstallCondition ($definition.Principal.UserId -in @('SYSTEM', 'S-1-5-18') -and [int]$definition.Principal.LogonType -eq 5 -and [int]$definition.Principal.RunLevel -eq 1) 'Windows parser did not retain SYSTEM/ServiceAccount/Highest.'
        Assert-InstallCondition (-not $definition.Settings.Enabled) 'Schema validation unexpectedly enabled the fixture task.'
        $invalidXml = $plan.taskXml.Replace('<UserId>S-1-5-18</UserId>', '<UserId>S-1-5-18</UserId><LogonType>ServiceAccount</LogonType>')
        Assert-InstallThrows { $definition.XmlText = $invalidXml } 'LogonType|incorrectly formatted|out of range|invalid'
        $systemTask = Get-ScheduledTask -ErrorAction Stop | Where-Object { $_.Principal.UserId -in @('SYSTEM', 'S-1-5-18', 'NT AUTHORITY\SYSTEM') -and [string]$_.Principal.RunLevel -in @('Highest', '1') } | Select-Object -First 1
        if (-not $systemTask) { throw 'No existing highest SYSTEM task is available for native CIM readback validation.' }
        $systemSnapshot = Get-Usb4ScheduledTaskSnapshot -Name $systemTask.TaskName -Path $systemTask.TaskPath
        Assert-InstallCondition ($systemSnapshot.SystemPrincipal -and $systemSnapshot.HighestPrincipal) 'Actual SYSTEM task CIM principal did not retain service-account/highest proof.'
        Write-Output 'PASS: WindowsTaskSchemaAndServiceAccount'
    }
    else { Write-Output 'NOT_RUN: WindowsTaskSchemaAndServiceAccount requires Windows Task Scheduler.' }

    # Selector: ContentAddressedHistorySurvivesUpgrade. Protects retained state
    # generations across future upgrades; detects rejecting legitimate history
    # or adopting foreign filenames, substituted bytes or scalar JSON. Needs
    # owned temp files + inert task/ACL boundaries; breadcrumb: installer history admission.
    $historyRoot = Join-Path $workspace 'history-upgrade'
    $historyDirectory = Join-Path $historyRoot 'owned-state.json.history'
    [void][IO.Directory]::CreateDirectory($historyDirectory)
    [IO.File]::WriteAllText((Join-Path $historyRoot 'installed.json'), (@{ owner = $script:Usb4InstallOwner } | ConvertTo-Json))
    $generation = [Text.UTF8Encoding]::new($false).GetBytes('{"schemaVersion":1,"generation":1}')
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $generationHash = [BitConverter]::ToString($sha.ComputeHash($generation)).Replace('-', '').ToLowerInvariant() } finally { $sha.Dispose() }
    $historyFile = Join-Path $historyDirectory ($generationHash + '.json')
    [IO.File]::WriteAllBytes($historyFile, $generation)
    $historyPlan = Get-Usb4PeerInstallPlan -PolicySource $policy -ControllerSource $controller -Destination $historyRoot -Executable $executable -CurrentHost 'fixture-host'
    $historyOps = New-TaskFixture
    $historyResult = Invoke-Usb4PeerInstall -Plan $historyPlan -Operations $historyOps
    Assert-InstallCondition ($historyResult.State -eq 'Planned' -and (Get-FileHash $historyFile).Hash -ieq $generationHash) 'Valid retained history was refused or changed during upgrade planning.'
    $foreignHistory = Join-Path $historyDirectory 'foreign.json'
    [IO.File]::WriteAllText($foreignHistory, '{}')
    Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $historyPlan -Operations $historyOps } 'history'
    [IO.File]::Delete($foreignHistory)
    [IO.File]::WriteAllText($historyFile, '{}')
    Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $historyPlan -Operations $historyOps } 'history'
    [IO.File]::Delete($historyFile)
    $scalarBytes = [Text.Encoding]::UTF8.GetBytes('null')
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $scalarHash = [BitConverter]::ToString($sha.ComputeHash($scalarBytes)).Replace('-', '').ToLowerInvariant() } finally { $sha.Dispose() }
    $scalarFile = Join-Path $historyDirectory ($scalarHash + '.json')
    [IO.File]::WriteAllBytes($scalarFile, $scalarBytes)
    Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $historyPlan -Operations $historyOps } 'history'
    $mixedRoot = Join-Path $workspace 'mixed-history-upgrade'
    $mixedDirectory = Join-Path $mixedRoot 'OWNED-STATE.JSON.HISTORY'
    [void][IO.Directory]::CreateDirectory($mixedDirectory)
    [IO.File]::WriteAllText((Join-Path $mixedRoot 'installed.json'), (@{ owner = $script:Usb4InstallOwner } | ConvertTo-Json))
    [IO.File]::WriteAllText((Join-Path $mixedDirectory 'foreign.json'), '{}')
    $mixedPlan = Get-Usb4PeerInstallPlan -PolicySource $policy -ControllerSource $controller -Destination $mixedRoot -Executable $executable -CurrentHost 'fixture-host'
    Assert-InstallThrows { Invoke-Usb4PeerInstall -Plan $mixedPlan -Operations $historyOps } 'unowned|history'
    Assert-InstallCondition (@($script:TaskCalls | Where-Object { $_ -notlike 'verify-acl:*' }).Count -eq 0) 'History refusal changed tasks or ACLs.'
    Write-Output 'PASS: ContentAddressedHistorySurvivesUpgrade'

    if ($IsWindows -and [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        # Selector: RealImmutableFileOwnership. Uses the actual Windows ACL
        # implementation; a protected parent alone leaves copied files user-owned.
        $privateFixture = Join-Path $workspace 'real-acl'
        [IO.Directory]::CreateDirectory($privateFixture) | Out-Null
        $privateScript = Join-Path $privateFixture 'controller.ps1'
        [IO.File]::WriteAllText($privateScript, '# inert ACL fixture')
        Set-Usb4RuntimeProtection -Path $privateFixture -Recurse
        Assert-Usb4RuntimeProtection -Path $privateFixture
        Assert-Usb4RuntimeProtection -Path $privateScript
        $owner = (Get-Acl -LiteralPath $privateScript).GetOwner([Security.Principal.SecurityIdentifier]).Value
        Assert-InstallCondition ($owner -eq 'S-1-5-32-544') 'Copied runtime file remains owned by an interactive user.'
        $liveTask = @(Get-ScheduledTask -ErrorAction Stop | Where-Object TaskName -CEQ 'PC-AI-ThunderboltPeerAgent')
        if ($liveTask.Count -eq 1) {
            $liveSnapshot = Get-Usb4ScheduledTaskSnapshot -Name $liveTask[0].TaskName -Path $liveTask[0].TaskPath
            Assert-InstallCondition ($liveSnapshot.Enabled -eq $liveTask[0].Settings.Enabled -and $liveSnapshot.Xml -match 'Register-ThunderboltPeer') 'Actual scheduler snapshot shape or action was lost.'
        }
        Write-Output 'PASS: RealImmutableFileOwnership'
    }
    else { Write-Output 'NOT_RUN: RealImmutableFileOwnership requires an elevated Windows token.' }
}
finally {
    $absolute = [IO.Path]::GetFullPath($workspace)
    $temporary = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
    if (-not $absolute.StartsWith($temporary, [StringComparison]::OrdinalIgnoreCase) -or [IO.Path]::GetFileName($absolute) -notmatch '^pcai-usb4-installer-[a-f0-9]{32}$') { throw 'Refusing cleanup outside the owned temporary fixture.' }
    if (Test-Path -LiteralPath $absolute) { Remove-Item -LiteralPath $absolute -Recurse -Force -ErrorAction Stop }
}
