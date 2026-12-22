function Invoke-PcaiEvaluation {
    <#
    .SYNOPSIS
        Runs an evaluation suite from flat string arguments.

    .DESCRIPTION
        Adapter cmdlet for tool routing (`pcai_run_evaluation` in Config/pcai-tools.json).
        Creates an EvaluationSuite via New-EvaluationSuite, loads test cases via
        Get-EvaluationDataset, adds each test case to the suite, and executes the suite
        with Invoke-EvaluationSuite.

    .PARAMETER SuiteName
        Name for the evaluation suite.

    .PARAMETER Dataset
        Built-in dataset name ('diagnostic', 'general', 'safety') or path to a custom
        evaluation dataset file. Defaults to 'diagnostic'.

    .PARAMETER Metrics
        Comma-separated metric names (for example 'latency,throughput,similarity') or
        an array of metric names accepted by New-EvaluationSuite.

    .PARAMETER Backend
        Inference backend to evaluate: 'llamacpp', 'mistralrs', 'llamacpp-bin',
        'mistralrs-bin', 'http', or 'ollama'. Defaults to 'http'.

    .PARAMETER ModelPath
        Path to model file for native or compiled backends.

    .PARAMETER BaseUrl
        API base URL for HTTP or Ollama backends.

    .PARAMETER Model
        Model identifier to send to the backend.

    .PARAMETER RunLabel
        Optional label for the evaluation run output folder.

    .PARAMETER OutputRoot
        Optional root directory for evaluation run outputs.

    .EXAMPLE
        Invoke-PcaiEvaluation -SuiteName 'diag-smoke' -Dataset 'diagnostic' -Metrics 'latency,throughput,similarity'

    .OUTPUTS
        Hashtable summary returned by Invoke-EvaluationSuite, or $null if backend initialization fails.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [string]$SuiteName,

        [string]$Dataset = 'diagnostic',

        [string[]]$Metrics,

        [ValidateSet('llamacpp', 'mistralrs', 'llamacpp-bin', 'mistralrs-bin', 'http', 'ollama')]
        [string]$Backend = 'http',

        [string]$ModelPath,

        [string]$BaseUrl,

        [string]$Model,

        [string]$RunLabel,

        [string]$OutputRoot
    )

    $resolvedDataset = if ([string]::IsNullOrWhiteSpace($Dataset)) { 'diagnostic' } else { $Dataset }

    $rawCases = Get-EvaluationDataset -Name $resolvedDataset -ErrorAction Stop
    $testCases = @($rawCases | Where-Object { $null -ne $_ })
    if ($testCases.Count -eq 0) {
        throw "Evaluation dataset '$resolvedDataset' was not found or contains no test cases."
    }

    $suiteParams = @{
        Name = $SuiteName
    }
    if ($Metrics) {
        $parsedMetrics = @(
            $Metrics |
                ForEach-Object { $_ -split ',' } |
                ForEach-Object { $_.Trim() } |
                Where-Object { -not [string]::IsNullOrWhiteSpace($_) } |
                Select-Object -Unique
        )
        if ($parsedMetrics.Count -gt 0) {
            $suiteParams.Metrics = $parsedMetrics
        }
    }

    $suite = New-EvaluationSuite @suiteParams
    foreach ($testCase in $testCases) {
        $suite.AddTestCase($testCase)
    }

    $invokeParams = @{
        Suite   = $suite
        Backend = $Backend
    }
    if (-not [string]::IsNullOrWhiteSpace($ModelPath)) { $invokeParams.ModelPath = $ModelPath }
    if (-not [string]::IsNullOrWhiteSpace($BaseUrl)) { $invokeParams.BaseUrl = $BaseUrl }
    if (-not [string]::IsNullOrWhiteSpace($Model)) { $invokeParams.Model = $Model }
    if (-not [string]::IsNullOrWhiteSpace($RunLabel)) { $invokeParams.RunLabel = $RunLabel }
    if (-not [string]::IsNullOrWhiteSpace($OutputRoot)) { $invokeParams.OutputRoot = $OutputRoot }

    return Invoke-EvaluationSuite @invokeParams
}
