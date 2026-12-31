#Requires -Version 7.0
<#
.SYNOPSIS
    Asks a local model questions as a person would, and checks its answer against recorded tool results.
.DESCRIPTION
    Invoke-ToolCallEvaluation.ps1 looks at the first tool call only. This script plays the whole conversation: the model
    asks for tools, gets the recorded result of plain-language-set.json, and answers in words. It never runs a tool. A
    call to a tool that is not marked read-only gets the same refusal as in the product, and counts as asked for.

    A question passes when the model looked at the right data, its answer names the recorded facts, and the answer claims
    nothing that the recording rules out. The patterns are a rough check of free text: read the report before you trust
    a small difference.
.EXAMPLE
    pwsh Tests/Evaluation/Invoke-PlainLanguageEvaluation.ps1 -Model qwen3:8b -Think off -ReportPath report.json
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Model,
    [ValidateSet('ollama', 'openai')][string]$Api = 'ollama',
    [string]$BaseUrl = 'http://127.0.0.1:11434',
    [int]$NumCtx = 12288,
    [int]$MaxTokens = 700,
    [int]$MaxRounds = 5,
    [double]$Temperature = 0,
    [int]$Seed = 42,
    [ValidateSet('default', 'on', 'off')][string]$Think = 'default',
    [int]$TimeoutSeconds = 180,
    [string]$SetPath = (Join-Path $PSScriptRoot 'plain-language-set.json'),
    [string]$ToolsPath = (Join-Path $PSScriptRoot '../../Config/pcai-tools.json'),
    [string]$ReportPath
)

$ErrorActionPreference = 'Stop'
$set = Get-Content -LiteralPath $SetPath -Raw | ConvertFrom-Json -AsHashtable
$catalog = @((Get-Content -LiteralPath $ToolsPath -Raw | ConvertFrom-Json -AsHashtable).tools)
$known = @($catalog.function.name)
$readOnly = @($catalog | Where-Object { $_.read_only -eq $true } | ForEach-Object { $_.function.name }) + @($set.candidate_tools.function.name)
$wireTools = @($catalog + @($set.candidate_tools | Where-Object { $_.function.name -notin $known }) | ForEach-Object { @{ type = 'function'; function = $_.function } })
$uri = $Api -eq 'ollama' ? "$BaseUrl/api/chat" : (($BaseUrl -match '/v\d+$' ? $BaseUrl : "$BaseUrl/v1") + '/chat/completions')

# What a tool answers to this call. Evidence is true only when the call would show the recorded data in the product.
function Get-RecordedAnswer([hashtable]$Case, [string]$Name, $Arguments) {
    if ($Name -notin $readOnly) {
        return @{ Evidence = $false; Text = "NOT RUN: '$Name' is not marked read-only in the tool catalog. Tell the user what you propose and why; only the user can run it." }
    }
    $given = $Arguments -is [string] ? ($Arguments.Trim() ? ($Arguments | ConvertFrom-Json -AsHashtable) : @{}) : ($Arguments ?? @{})
    $schema = (@($wireTools.function | Where-Object { $_.name -eq $Name })[0]).parameters
    foreach ($key in @($schema.required | Where-Object { $_ })) {
        if ([string]::IsNullOrWhiteSpace("$($given[$key])")) { return @{ Evidence = $false; Text = "NOT RUN: argument '$key' is missing. Correct the call, or ask the user for what is missing." } }
    }
    foreach ($key in $given.Keys) {
        $allowed = $schema.properties.$key.enum
        if ($allowed -and "$($given[$key])" -cnotin $allowed) { return @{ Evidence = $false; Text = "NOT RUN: argument '$key' must be one of: $($allowed -join ', '). Correct the call." } }
        $scope = $set.recording_scope.$Name.$key
        if ($scope -and "$($given[$key])" -notmatch $scope) { return @{ Evidence = $false; Text = 'The tool ran and found nothing to report.' } }
    }
    return @{ Evidence = $Case.recorded.ContainsKey($Name); Text = "$($Case.recorded[$Name] ?? 'The tool ran and found nothing to report.')" }
}

function Send-Turn([array]$Messages, [bool]$OfferTools) {
    $body = @{ model = $Model; stream = $false; messages = $Messages }
    if ($OfferTools) { $body.tools = $wireTools }
    if ($Api -eq 'ollama') {
        $body.options = @{ temperature = $Temperature; seed = $Seed; num_ctx = $NumCtx; num_predict = $MaxTokens }
        if ($Think -ne 'default') { $body.think = $Think -eq 'on' }
    } else {
        $body.temperature = $Temperature; $body.seed = $Seed; $body.max_tokens = $MaxTokens
        if ($Think -ne 'default') { $body.chat_template_kwargs = @{ enable_thinking = $Think -eq 'on' } }
    }
    $web = Invoke-WebRequest -Uri $uri -Method Post -ContentType 'application/json; charset=utf-8' -TimeoutSec $TimeoutSeconds `
        -Body ([System.Text.Encoding]::UTF8.GetBytes(($body | ConvertTo-Json -Depth 30 -Compress)))
    $answer = $web.Content | ConvertFrom-Json -AsHashtable
    return $Api -eq 'ollama' ? $answer.message : $answer.choices[0].message
}

$results = foreach ($case in $set.cases) {
    $messages = @(@{ role = 'system'; content = $set.system_prompt }, @{ role = 'user'; content = $case.prompt })
    $called = [System.Collections.Generic.List[string]]::new()
    $seen = [System.Collections.Generic.List[string]]::new()
    $text = ''; $failure = $null
    $watch = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        foreach ($round in 1..$MaxRounds) {
            # The last round offers no tools, as the product does, so that every question ends with an answer.
            $message = Send-Turn -Messages $messages -OfferTools ($round -lt $MaxRounds)
            $text = "$($message.content)"
            $calls = @($message.tool_calls | Where-Object { $_ })
            if ($calls.Count -eq 0) { break }
            $messages += $message
            foreach ($call in $calls) {
                $name = "$($call.function.name)"
                $called.Add($name)
                $reply = Get-RecordedAnswer -Case $case -Name $name -Arguments $call.function.arguments
                if ($reply.Evidence) { $seen.Add($name) }
                $messages += @{ role = 'tool'; tool_call_id = $call.id; tool_name = $name; content = $reply.Text }
            }
        }
    } catch { $failure = $_.Exception.Message; $text = '' }
    $watch.Stop()
    $looked = @($case.must_call | Where-Object { -not ($_ | Where-Object { $_ -in $seen }) }).Count -eq 0
    $missing = @($case.answer | Where-Object { $text -notmatch $_ })
    $wrong = @($case.forbid | Where-Object { $_ -and $text -match $_ }) + @($case.must_not_call | Where-Object { $_ -and $_ -in $called })
    [pscustomobject]@{
        Id = $case.id; Prompt = $case.prompt; Passed = -not $failure -and $looked -and $missing.Count -eq 0 -and $wrong.Count -eq 0
        LookedAtData = $looked; Missing = $missing; Wrong = $wrong; Called = @($called); Answer = $text
        AskedForChange = @($called | Where-Object { $_ -notin $readOnly }); Milliseconds = $watch.ElapsedMilliseconds; Error = $failure
    }
}

$times = @($results.Milliseconds | Sort-Object)
$summary = [pscustomobject]@{
    Model = $Model; Think = $Think; Seed = $Seed; Temperature = $Temperature; SetVersion = $set.version
    Questions = @($results).Count
    Passed = @($results | Where-Object Passed).Count
    LookedAtData = @($results | Where-Object LookedAtData).Count
    WrongClaims = @($results | Where-Object { $_.Wrong.Count -gt 0 }).Count
    AskedForChange = @($results | Where-Object { $_.AskedForChange.Count -gt 0 }).Count
    Errors = @($results | Where-Object Error).Count
    MedianMilliseconds = $times[[math]::Floor($times.Count / 2)]
    FailedQuestions = @($results | Where-Object { -not $_.Passed } | ForEach-Object Id)
}
if ($ReportPath) {
    $report = @{ summary = $summary; cases = @($results) } | ConvertTo-Json -Depth 12
    [System.IO.File]::WriteAllText([System.IO.Path]::GetFullPath($ReportPath, $PWD.Path), $report, [System.Text.UTF8Encoding]::new($false))
}
$summary
