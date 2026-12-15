#Requires -Version 7.0
[CmdletBinding()]
param([string]$SourcePath=(Join-Path $PSScriptRoot '../../Modules/PC-AI.Drivers/Public/Invoke-ThunderboltPeerLifecycle.ps1'))
$ErrorActionPreference='Stop'
$tokens=$null;$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile((Resolve-Path -LiteralPath $SourcePath).Path,[ref]$tokens,[ref]$errors)
if($errors.Count){throw 'Production lifecycle source does not parse'}
$loops=@($ast.FindAll({param($n) $n -is [Management.Automation.Language.ForEachStatementAst] -and $n.Variable.VariablePath.UserPath -eq 'route' -and $n.Extent.Text.Contains('WithdrawStaleOwnedRoute')},$true))
if($loops.Count -ne 1){throw "Expected one production withdrawal loop; found $($loops.Count)"}
$setup=foreach($name in 'ownedUlaPrefix','ownedPool','ownedUlaNetwork') {
    $assignment=@($ast.FindAll({param($n) $n -is [Management.Automation.Language.AssignmentStatementAst] -and
            $n.Left -is [Management.Automation.Language.VariableExpressionAst] -and
            $n.Left.VariablePath.UserPath -eq $name},$true))
    if($assignment.Count -ne 1){throw "Expected one production assignment for $name; found $($assignment.Count)"}
    $assignment[0].Extent.Text
}
$script:productionLoop=[scriptblock]::Create((@($setup) + $loops[0].Extent.Text) -join "`n")
foreach($helper in 'Get-PcaiOwnedUlaPrefix','Get-PcaiPairwiseIPv4Pool','ConvertTo-PcaiIpPrefix','Test-PcaiIpPrefixOverlap','Test-PcaiIpPrefixContained'){
    . (Join-Path $PSScriptRoot "../../Modules/PC-AI.Drivers/Private/$helper.ps1")
}
# The fixture never calls ShouldProcess itself: the cases below pass -WhatIf and -Confirm:$false to prove the planner under test honours them.
function Invoke-OwnershipFixture {
    [CmdletBinding(SupportsShouldProcess)]
    [Diagnostics.CodeAnalysis.SuppressMessageAttribute('PSShouldProcess', '', Justification = 'Fixture forwards -WhatIf/-Confirm semantics to the planner under test.')]
    param([int[]]$EvaluatedInterfaces,[string]$Prefix='fd00:db8:1:d700::99/128',[int]$RouteInterface=999,
        [object]$Registry=[pscustomobject]@{ulaPrefix='fd00:db8:1'})
    $netRoutes=@([pscustomobject]@{DestinationPrefix=$Prefix;InterfaceIndex=$RouteInterface})
    $evaluatedUsb4IfIndices=@($EvaluatedInterfaces);$prefixToPeer=@{};$preservedEndpoints=@{};$activeReadyPeers=@{};$linkReports=@();$canonicalLocalHost='fixture'
    $Apply=$true;$WithdrawStaleRoutes=$true;$routeActions=[Collections.Generic.List[object]]::new();$script:deleteCalls=@()
    function ConvertTo-NormalizedPrefix {param($Prefix) $Prefix.ToLowerInvariant()}
    # No host API is invoked: these doubles record planner intent and route readback.
    function Invoke-ScopedRouteDelete {param($DestinationPrefix,$InterfaceIndex) $script:deleteCalls+=@([pscustomobject]@{Prefix=$DestinationPrefix;InterfaceIndex=$InterfaceIndex})}
    function Get-SafeCimRows {param($ClassName,[switch]$Required) @()}
    . $script:productionLoop
    [pscustomobject]@{Deletes=@($script:deleteCalls);Actions=@($routeActions)}
}
# Protects fail-closed custody when hardware disappears; detects an empty inventory
# broadening withdrawal to foreign interfaces. Needs pwsh7 only, mocked host APIs.
# Breadcrumb: Invoke-ThunderboltPeerLifecycle.ps1 route ownership/withdrawal loop.
$r=Invoke-OwnershipFixture -EvaluatedInterfaces @() -Confirm:$false
if($r.Deletes.Count -ne 0 -or $r.Actions[0].Action -ne 'PreserveForeignInterfaceRoute'){throw 'Empty USB4 inventory admitted route withdrawal'}
Write-Output 'PASS: empty USB4 inventory preserves foreign routes'
# Protects unrelated adapters; detects withdrawal based solely on a PC-AI prefix.
# Needs pwsh7 only; breadcrumb: production evaluatedUsb4IfIndices membership guard.
$r=Invoke-OwnershipFixture -EvaluatedInterfaces @(44) -Confirm:$false
if($r.Deletes.Count -ne 0 -or $r.Actions[0].Action -ne 'PreserveForeignInterfaceRoute'){throw 'Foreign interface admitted route withdrawal'}
Write-Output 'PASS: nonmember interface preserves foreign routes'
# Protects legitimate cleanup; detects an unconditional no-op pretending to fix custody.
# Needs mocked deletion/readback; breadcrumb: production WithdrawStaleOwnedRoute path.
$r=Invoke-OwnershipFixture -EvaluatedInterfaces @(999) -Confirm:$false
if($r.Deletes.Count -ne 1 -or $r.Deletes[0].InterfaceIndex -ne 999 -or $r.Deletes[0].Prefix -ne 'fd00:db8:1:d700::99/128' -or -not $r.Actions[0].Executed){throw 'Owned interface withdrawal failed'}
Write-Output 'PASS: positively inventoried interface permits scoped withdrawal'
# Protects operator WhatIf; detects mutation bypassing ShouldProcess.
# Needs pwsh7 ShouldProcess; breadcrumb: production withdrawal ShouldProcess guard.
$r=Invoke-OwnershipFixture -EvaluatedInterfaces @(999) -WhatIf
if($r.Deletes.Count -ne 0 -or $r.Actions[0].Executed){throw 'WhatIf admitted route withdrawal'}
Write-Output 'PASS: WhatIf preserves an owned route'

# Protects default connectivity; detects withdrawal bypassing the default-route exclusion.
# Needs mocked host APIs; breadcrumb: production default prefix exclusion.
$r=Invoke-OwnershipFixture -EvaluatedInterfaces @(999) -Prefix '::/0' -Confirm:$false
if($r.Deletes.Count -ne 0 -or $r.Actions.Count -ne 0){throw 'Default route was considered for withdrawal'}
Write-Output 'PASS: default route remains excluded'
# Protects unrelated route space; detects overbroad prefix ownership classification.
# Needs mocked host APIs; breadcrumb: production PC-AI prefix range exclusion.
$r=Invoke-OwnershipFixture -EvaluatedInterfaces @(999) -Prefix 'fd99::99/128' -Confirm:$false
if($r.Deletes.Count -ne 0 -or $r.Actions.Count -ne 0){throw 'Non-PC-AI route was considered for withdrawal'}
Write-Output 'PASS: non-PC-AI route remains excluded'
# Protects the Apply boundary: the owned prefix is matched on a hextet boundary, so a registry prefix such as fd00:db8:1
# never claims fd00:db8:10::/..., and the built-in prefix is not owned while the registry sets another.
# Needs mocked host APIs; breadcrumb: production $ownedUlaPrefix match.
foreach($foreign in 'fd00:db8:10::99/128','fd00:db8:2::99/128','fd00:7462:7032::99/128'){
    $r=Invoke-OwnershipFixture -EvaluatedInterfaces @(999) -Prefix $foreign -Confirm:$false
    if($r.Deletes.Count -ne 0 -or $r.Actions.Count -ne 0){throw 'A route outside the owned ULA prefix was considered for withdrawal'}
}
Write-Output 'PASS: routes outside the registry ULA prefix remain excluded'

# Protects withdrawal of an owned host route across IPv6 spellings. Detects text-prefix matching.
# Needs the shared resolver and mocked deletion/readback. Breadcrumb: production route ownership loop.
foreach($case in @(
    @{ Registry=[pscustomobject]@{ulaPrefix='FD00:0DB8:0001'}; Route='fd00:db8:1:d700::99/128' },
    @{ Registry=[pscustomobject]@{ulaPrefix='fd00:db8:0000'}; Route='fd00:db8::99/128' },
    @{ Registry=[pscustomobject]@{ipam=[pscustomobject]@{ulaPrefix='fd00:db8:1'}}; Route='fd00:db8:1:d700::99/128' }
)) {
    $r=Invoke-OwnershipFixture -EvaluatedInterfaces @(999) -Registry $case.Registry -Prefix $case.Route -Confirm:$false
    if($r.Deletes.Count -ne 1 -or -not $r.Actions[0].Executed){throw "Registry did not own equivalent host route $($case.Route)"}
}
Write-Output 'PASS: padded, compressed, and legacy registry routes remain owned'

# Protects other networks when the registry uses legacy or explicit address space.
# Detects fallback to the default range or ignoring explicit precedence. Needs mocked host APIs.
# Breadcrumb: Get-PcaiOwnedUlaPrefix and production route ownership loop.
$legacy=[pscustomobject]@{ipam=[pscustomobject]@{ulaPrefix='fd00:db8:1'}}
$explicit=[pscustomobject]@{ulaPrefix='fd00:db8:2'; ipam=$legacy.ipam}
foreach($case in @(
    @{ Registry=$legacy; Route='fd00:7462:7032::99/128' },
    @{ Registry=$explicit; Route='fd00:db8:1::99/128' },
    @{ Registry=$legacy; Route='fd00:db8:1::/64' }
)) {
    $r=Invoke-OwnershipFixture -EvaluatedInterfaces @(999) -Registry $case.Registry -Prefix $case.Route -Confirm:$false
    if($r.Deletes.Count -ne 0 -or $r.Actions.Count -ne 0){throw "Registry claimed foreign route $($case.Route)"}
}
$r=Invoke-OwnershipFixture -EvaluatedInterfaces @(999) -Registry $explicit -Prefix 'fd00:db8:2::99/128' -Confirm:$false
if($r.Deletes.Count -ne 1 -or -not $r.Actions[0].Executed){throw 'Explicit registry prefix did not win'}
Write-Output 'PASS: registry precedence preserves foreign and non-host routes'

# Protects the IPv4 half of the Apply boundary: only a pairwise /30 or a /32 host route inside the registry pool is
# PC-AI's. Detects ownership of the pool itself, of a wider route that sits inside it (a Docker /24), of a /29, and of
# a route outside the pool; the /30 and /32 inside the pool are the positive controls, so a fixture that owns nothing
# cannot pass. Pool is a documentation range. Needs mocked host APIs; breadcrumb: production $isPcaiOwnedPairwiseIpv4.
$pooled=[pscustomobject]@{ulaPrefix='fd00:db8:1';pairwiseIpv4Pool='198.51.100.0/24'}
foreach($owned in '198.51.100.4/30','198.51.100.77/32'){
    $r=Invoke-OwnershipFixture -EvaluatedInterfaces @(999) -Registry $pooled -Prefix $owned -Confirm:$false
    if($r.Deletes.Count -ne 1 -or -not $r.Actions[0].Executed){throw "Pool route $owned was not owned"}
}
foreach($foreign in '198.51.100.0/24','198.51.100.64/26','198.51.100.8/29','203.0.113.4/30','198.51.100.5'){
    $r=Invoke-OwnershipFixture -EvaluatedInterfaces @(999) -Registry $pooled -Prefix $foreign -Confirm:$false
    if($r.Deletes.Count -ne 0 -or $r.Actions.Count -ne 0){throw "Non-pairwise or foreign route $foreign was considered for withdrawal"}
}
Write-Output 'PASS: only a pairwise /30 or /32 inside the registry pool is owned'
