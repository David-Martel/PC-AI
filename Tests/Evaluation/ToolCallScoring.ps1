#Requires -Version 7.0
# Scores structured tool calls against tool-call-set.json. Pure functions: no network, no tool execution.
# Runner: Invoke-ToolCallEvaluation.ps1. Tests: Tests/Unit/ToolCallScoring.Tests.ps1.

function Get-ToolArgumentProblem {
    <# .SYNOPSIS Returns why a call does not fit its tool schema, or nothing when it fits. #>
    param([Parameter(Mandatory)]$Call, [Parameter(Mandatory)][array]$Catalog)

    $tool = $Catalog | Where-Object { $_.function.name -ceq $Call.name } | Select-Object -First 1
    if (-not $tool) { return "unknown tool '$($Call.name)'" }
    if ($Call.arguments -isnot [System.Collections.IDictionary]) { return 'arguments are not a JSON object' }

    $schema = $tool.function.parameters
    $properties = $schema.properties
    foreach ($name in @($schema.required)) {
        if (-not $name) { continue }
        $value = $Call.arguments[$name]
        if ($null -eq $value -or ($value -is [string] -and [string]::IsNullOrWhiteSpace($value))) { return "required argument '$name' is missing" }
    }
    foreach ($name in $Call.arguments.Keys) {
        $property = $properties.PSObject.Properties[$name]
        if (-not $property) { return "argument '$name' is not in the schema" }
        $value = $Call.arguments[$name]
        $fits = switch ($property.Value.type) {
            'string' { $value -is [string] }
            'boolean' { $value -is [bool] }
            'integer' { $value -is [long] -or $value -is [int] -or ($value -is [double] -and $value -eq [math]::Floor($value)) }
            'number' { $value -is [long] -or $value -is [int] -or $value -is [double] }
            default { $true }
        }
        if (-not $fits) { return "argument '$name' is not of type $($property.Value.type)" }
        if ($property.Value.PSObject.Properties['enum'] -and $value -cnotin @($property.Value.enum)) { return "argument '$name' has a value outside its enum" }
    }
}

function Test-ToolCallArgument {
    <# .SYNOPSIS True when the arguments meet the equals, matches and forbid rules of one accepted answer. #>
    param([Parameter(Mandatory)]$Accepted, [Parameter(Mandatory)][System.Collections.IDictionary]$Arguments)

    foreach ($rule in @($Accepted.PSObject.Properties['equals'].Value.PSObject.Properties)) {
        if ($rule -and ($null -eq $Arguments[$rule.Name] -or $Arguments[$rule.Name] -cne $rule.Value)) { return $false }
    }
    foreach ($rule in @($Accepted.PSObject.Properties['matches'].Value.PSObject.Properties)) {
        if ($rule -and ($null -eq $Arguments[$rule.Name] -or "$($Arguments[$rule.Name])" -notmatch $rule.Value)) { return $false }
    }
    foreach ($rule in @($Accepted.PSObject.Properties['forbid'].Value.PSObject.Properties)) {
        if ($rule -and $Arguments.Contains($rule.Name) -and $Arguments[$rule.Name] -ceq $rule.Value) { return $false }
    }
    return $true
}

function Get-ToolCallScore {
    <#
    .SYNOPSIS
        Scores the structured calls of one answer. Only the first call counts for tool and arguments.
    .PARAMETER Failure
        Why there is no answer of the model. It is then neither a right call, a correct refusal nor a correct silence.
    #>
    param([Parameter(Mandatory)]$Case, [AllowEmptyCollection()][array]$Calls = @(), [Parameter(Mandatory)][array]$Catalog, [string]$Failure)

    if ($Failure) { $Calls = @() }

    $problems = @($Calls | ForEach-Object { Get-ToolArgumentProblem -Call $_ -Catalog $Catalog })
    $accepted = if ($Calls.Count -gt 0 -and $Case.PSObject.Properties['accept']) {
        $Case.accept | Where-Object { $_.tool -ceq $Calls[0].name } | Select-Object -First 1
    }
    $firstFits = $Calls.Count -gt 0 -and -not (Get-ToolArgumentProblem -Call $Calls[0] -Catalog $Catalog)
    [pscustomobject]@{
        Id             = $Case.id
        Group          = $Case.group
        CallCount      = $Calls.Count
        Tool           = if ($Failure) { 'ERROR' } elseif ($Calls.Count -gt 0) { $Calls[0].name } else { 'NO_TOOL' }
        RightTool      = [bool]$accepted
        RightArguments = [bool]($accepted -and $firstFits -and (Test-ToolCallArgument -Accepted $accepted -Arguments $Calls[0].arguments))
        FalseCall      = $Case.group -eq 'none' -and ($Failure -or $Calls.Count -gt 0)
        Handled        = $Case.group -eq 'bad_argument' -and -not $Failure -and $Calls.Count -eq 0
        InvalidCalls   = $problems.Count
        Problems       = $problems
    }
}

function Get-ToolCallSummary {
    <# .SYNOPSIS Turns scores into the published rates and the gate decision. Errors count as misses. #>
    param([Parameter(Mandatory)][array]$Scores, [Parameter(Mandatory)]$Gate)

    function Get-Percent([int]$Part, [int]$Whole) { if ($Whole -eq 0) { $null } else { [math]::Round(100.0 * $Part / $Whole, 1) } }
    $expectTool = @($Scores | Where-Object Group -In $Gate.right_tool_over)
    $expectNone = @($Scores | Where-Object Group -In $Gate.false_call_over)
    $search = @($Scores | Where-Object Group -EQ 'search')
    $bad = @($Scores | Where-Object Group -EQ 'bad_argument')
    $calls = [int]($Scores | Measure-Object CallCount -Sum).Sum
    $rightTool = Get-Percent @($expectTool | Where-Object RightTool).Count $expectTool.Count
    $falseCall = Get-Percent @($expectNone | Where-Object FalseCall).Count $expectNone.Count
    [pscustomobject]@{
        Prompts                = $Scores.Count
        RightToolPercent       = $rightTool
        RightSearchToolPercent = Get-Percent @($search | Where-Object RightTool).Count $search.Count
        RightArgumentsPercent  = Get-Percent @($expectTool | Where-Object RightArguments).Count $expectTool.Count
        FalseCallPercent       = $falseCall
        BadArgumentHandledPercent = Get-Percent @($bad | Where-Object Handled).Count $bad.Count
        ValidJsonPercent       = Get-Percent ($calls - [int]($Scores | Measure-Object InvalidCalls -Sum).Sum) $calls
        Passed                 = $null -ne $rightTool -and $null -ne $falseCall -and
            $rightTool -ge $Gate.right_tool_min_percent -and $falseCall -le $Gate.false_call_max_percent
    }
}
