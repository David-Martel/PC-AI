#Requires -Version 7.0
<#
.SYNOPSIS
    Measures how well a local model picks PC-AI tools. It records tool calls and never runs one.
.DESCRIPTION
    Sends every prompt of tool-call-set.json with the tools of Config/pcai-tools.json, plus the set's candidate tools
    that are not in the catalog yet, and scores the structured calls with ToolCallScoring.ps1.

    Invoke-OllamaBenchmarkSweep.ps1 executes the tools a model picks, and the catalog can stop services and WSL.
    Tools/Invoke-FunctionGemmaEval.ps1 checks the trained scenarios on the router. This script uses held-out prompts,
    accepts equivalent tools and reports false calls on their own.
.PARAMETER Api
    'ollama' uses /api/chat, which can set the context size. 'openai' uses /v1/chat/completions, or the
    version that BaseUrl ends with, for the FunctionGemma router and OpenVINO Model Server (/v3).
.PARAMETER NumCtx
    Context size for Ollama. The tool schemas count: when the prompt does not fit, the model never sees part of them.
.PARAMETER Think
    'default' leaves the model's own setting, as the PC-AI Ollama client does.
.PARAMETER SystemRole
    Role of the system prompt on 'openai'. FunctionGemma expects 'developer'.
.PARAMETER SystemPromptPath
    Replaces the set's system prompt. For the FunctionGemma router, whose contract is to answer NO_TOOL:
    Deploy/rust-functiongemma-train/examples/router_chat_prompt.md.
.PARAMETER Unload
    Unloads the model afterwards (Ollama only).
.EXAMPLE
    pwsh Tests/Evaluation/Invoke-ToolCallEvaluation.ps1 -Model qwen3:8b -Think off -ReportPath Reports/tool-calls-qwen3.json
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Model,
    [ValidateSet('ollama', 'openai')][string]$Api = 'ollama',
    [string]$BaseUrl = 'http://127.0.0.1:11434',
    [int]$NumCtx = 12288,
    [int]$MaxTokens = 512,
    [double]$Temperature = 0,
    [int]$Seed = 42,
    [ValidateSet('default', 'on', 'off')][string]$Think = 'default',
    [int]$TimeoutSeconds = 180,
    [ValidateSet('system', 'developer')][string]$SystemRole = 'system',
    [string]$SystemPromptPath,
    [string]$SetPath = (Join-Path $PSScriptRoot 'tool-call-set.json'),
    [string]$ToolsPath = (Join-Path $PSScriptRoot '../../Config/pcai-tools.json'),
    [string]$ReportPath,
    [switch]$Unload
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
. (Join-Path $PSScriptRoot 'ToolCallScoring.ps1')

$set = Get-Content -LiteralPath $SetPath -Raw | ConvertFrom-Json
$catalog = @((Get-Content -LiteralPath $ToolsPath -Raw | ConvertFrom-Json).tools)
$catalog += @($set.candidate_tools | Where-Object { $_.function.name -notin $catalog.function.name })
$wireTools = @($catalog | ForEach-Object { @{ type = 'function'; function = $_.function } })

$systemPrompt = if ($SystemPromptPath) { Get-Content -LiteralPath $SystemPromptPath -Raw } else { $set.system_prompt }

$scores = foreach ($case in $set.cases) {
    $body = @{ model = $Model; stream = $false; tools = $wireTools }
    if ($Api -eq 'ollama') {
        $uri = "$BaseUrl/api/chat"
        $body.messages = @(@{ role = 'system'; content = $systemPrompt }, @{ role = 'user'; content = $case.prompt })
        $body.options = @{ temperature = $Temperature; seed = $Seed; num_ctx = $NumCtx; num_predict = $MaxTokens }
        $body.keep_alive = '5m'
        if ($Think -ne 'default') { $body.think = $Think -eq 'on' }
    } else {
        $uri = ($BaseUrl -match '/v\d+$' ? $BaseUrl : "$BaseUrl/v1") + '/chat/completions'
        $body.messages = @(@{ role = $SystemRole; content = $systemPrompt }, @{ role = 'user'; content = $case.prompt })
        $body.max_tokens = $MaxTokens; $body.temperature = $Temperature; $body.seed = $Seed
        if ($Think -ne 'default') { $body.chat_template_kwargs = @{ enable_thinking = $Think -eq 'on' } }
    }

    $calls = @(); $content = ''; $promptTokens = $null; $engine = $null; $failure = $null
    $watch = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        $web = Invoke-WebRequest -Uri $uri -Method Post -ContentType 'application/json; charset=utf-8' -TimeoutSec $TimeoutSeconds `
            -Body ([System.Text.Encoding]::UTF8.GetBytes(($body | ConvertTo-Json -Depth 20 -Compress)))
        $watch.Stop()
        $answer = $web.Content | ConvertFrom-Json -AsHashtable
        $engine = "$($web.Headers['x-pcai-router-engine'])"
        $message = if ($Api -eq 'ollama') { $answer.message } else { $answer.choices[0].message }
        $promptTokens = if ($Api -eq 'ollama') { $answer.prompt_eval_count } else { $answer.usage.prompt_tokens }
        $content = "$($message.content)"
        $calls = @($message.tool_calls | Where-Object { $_ } | ForEach-Object {
                $arguments = $_.function.arguments
                if ($arguments -is [string]) { try { $arguments = $arguments | ConvertFrom-Json -AsHashtable } catch { $arguments = $null } }
                [pscustomobject]@{ name = $_.function.name; arguments = $arguments }
            })
    } catch {
        $watch.Stop()
        $failure = $_.Exception.Message
    }
    # The router also answers with its built-in rules, when the model is off or its output is unusable. HTTP says 200 then.
    if (-not $failure -and $engine -and $engine -ne 'model') { $failure = "answered by the router's $engine, not by the model" }
    $score = Get-ToolCallScore -Case $case -Calls $calls -Catalog $catalog -Failure $failure
    $score | Add-Member -PassThru -NotePropertyMembers @{
        Prompt = $case.prompt; Calls = $calls; Content = $content; Milliseconds = $watch.ElapsedMilliseconds
        PromptTokens = $promptTokens; Engine = $engine; Error = $failure
    }
}
if ($Unload -and $Api -eq 'ollama') {
    $null = Invoke-RestMethod -Uri "$BaseUrl/api/generate" -Method Post -ContentType 'application/json' -Body (@{ model = $Model; keep_alive = 0 } | ConvertTo-Json)
}

$summary = Get-ToolCallSummary -Scores @($scores) -Gate $set.gate
$times = @($scores.Milliseconds | Sort-Object)
$summary | Add-Member -NotePropertyMembers @{
    Model = $Model; Think = $Think; NumCtx = if ($Api -eq 'ollama') { $NumCtx } else { $null }; Temperature = $Temperature; Seed = $Seed
    MedianMilliseconds = $times[[math]::Floor($times.Count / 2)]
    P95Milliseconds = $times[[math]::Min([math]::Floor($times.Count * 0.95), $times.Count - 1)]
    MaxPromptTokens = ($scores.PromptTokens | Measure-Object -Maximum).Maximum
    Errors = @($scores | Where-Object Error).Count
    # Part of Errors: answers from the router's built-in rules.
    RouterFallbacks = @($scores | Where-Object { $_.Engine -and $_.Engine -ne 'model' }).Count
    SetVersion = $set.version; Tools = $catalog.Count
}
if ($ReportPath) {
    $report = @{ summary = $summary; cases = @($scores) } | ConvertTo-Json -Depth 12
    [System.IO.File]::WriteAllText([System.IO.Path]::GetFullPath($ReportPath, $PWD.Path), $report, [System.Text.UTF8Encoding]::new($false))
}
$summary
