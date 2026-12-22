#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $script:ToolsConfigPath = Join-Path $script:RepoRoot 'Config/pcai-tools.json'
    $script:CommonParams = @(
        'Verbose', 'Debug', 'ErrorAction', 'WarningAction', 'InformationAction',
        'ErrorVariable', 'WarningVariable', 'InformationVariable',
        'OutVariable', 'OutBuffer', 'PipelineVariable', 'ProgressAction'
    )

    function Get-ModuleFunctionParameterMap {
        param([Parameter(Mandatory)][string]$ModulesRoot)

        $map = @{}
        $files = Get-ChildItem -LiteralPath $ModulesRoot -Recurse -File | Where-Object {
            $_.Extension -in @('.ps1', '.psm1')
        }
        foreach ($file in $files) {
            $tokens = $null
            $errors = $null
            $ast = [System.Management.Automation.Language.Parser]::ParseFile($file.FullName, [ref]$tokens, [ref]$errors)
            $functions = $ast.FindAll({
                    param($node)
                    $node -is [System.Management.Automation.Language.FunctionDefinitionAst]
                }, $true)
            foreach ($fn in $functions) {
                $paramNames = [System.Collections.Generic.List[string]]::new()
                $hasCmdletBinding = $false
                $pb = $fn.Body.ParamBlock
                if ($pb) {
                    foreach ($attr in $pb.Attributes) {
                        if ($attr.TypeName.Name -eq 'CmdletBinding') {
                            $hasCmdletBinding = $true
                        }
                    }
                    foreach ($param in $pb.Parameters) {
                        $paramNames.Add($param.Name.VariablePath.UserPath)
                        foreach ($attr in $param.Attributes) {
                            if ($attr.TypeName.Name -eq 'Alias') {
                                foreach ($arg in $attr.PositionalArguments) {
                                    if ($arg -is [System.Management.Automation.Language.StringConstantExpressionAst]) {
                                        $paramNames.Add($arg.Value)
                                    }
                                }
                            }
                        }
                    }
                }
                if (-not $map.ContainsKey($fn.Name)) {
                    $map[$fn.Name] = @{
                        Params = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
                        Common = $false
                    }
                }
                foreach ($p in $paramNames) {
                    [void]$map[$fn.Name].Params.Add($p)
                }
                if ($hasCmdletBinding) {
                    $map[$fn.Name].Common = $true
                }
            }
        }
        return $map
    }

    function Find-ToolMappingIssues {
        param(
            [Parameter(Mandatory)][array]$Tools,
            [Parameter(Mandatory)][hashtable]$FunctionMap,
            [hashtable]$Allowlist = @{}
        )

        $issues = [System.Collections.Generic.List[string]]::new()
        foreach ($tool in $Tools) {
            $name = $tool.function.name
            $mapping = $tool.pcai_mapping
            if (-not $mapping) {
                $issues.Add("${name}: missing pcai_mapping")
                continue
            }
            if ($mapping.PSObject.Properties['script'] -and $mapping.script) {
                continue
            }
            $cmdlet = $mapping.cmdlet
            if ($cmdlet -eq 'wsl') {
                continue
            }
            if (-not $FunctionMap.ContainsKey($cmdlet)) {
                $issues.Add("${name}: target cmdlet '$cmdlet' not found in Modules/")
                continue
            }
            $entry = $FunctionMap[$cmdlet]
            $allowed = if ($Allowlist.ContainsKey($name)) { @($Allowlist[$name]) } else { @() }
            if ($mapping.PSObject.Properties['params'] -and $mapping.params) {
                foreach ($prop in $mapping.params.PSObject.Properties) {
                    $pName = $prop.Name
                    if ($pName -in $allowed) {
                        continue
                    }
                    $isDeclared = $entry.Params.Contains($pName)
                    $isCommon = $entry.Common -and ($pName -in $script:CommonParams)
                    if (-not ($isDeclared -or $isCommon)) {
                        $issues.Add("${name} -> ${cmdlet}: unknown parameter '$pName'")
                    }
                }
            }
        }
        return @($issues)
    }

    $script:FunctionMap = Get-ModuleFunctionParameterMap -ModulesRoot (Join-Path $script:RepoRoot 'Modules')
    $script:ToolsConfig = (Get-Content -LiteralPath $script:ToolsConfigPath -Raw | ConvertFrom-Json).tools
}

Describe 'pcai-tools.json parameter mapping contract' -Tag 'Unit', 'Portable' {
    It 'resolves every cmdlet-mapped tool to an existing function in Modules/' {
        $missing = @(
            Find-ToolMappingIssues -Tools $script:ToolsConfig -FunctionMap $script:FunctionMap |
                Where-Object { $_ -like '*not found in Modules/*' -or $_ -like '*missing pcai_mapping*' }
        )
        $missing | Should -BeNullOrEmpty
    }

    It 'maps every pcai_mapping.params key with zero allowlist exceptions' {
        $issues = Find-ToolMappingIssues -Tools $script:ToolsConfig -FunctionMap $script:FunctionMap
        $issues | Should -BeNullOrEmpty
    }

    It 'routes pcai_run_evaluation to Invoke-PcaiEvaluation with matching parameter names' {
        $evalTool = @($script:ToolsConfig | Where-Object { $_.function.name -eq 'pcai_run_evaluation' })
        $evalTool.Count | Should -Be 1
        $evalTool[0].pcai_mapping.module | Should -BeExactly 'PC-AI.Evaluation'
        $evalTool[0].pcai_mapping.cmdlet | Should -BeExactly 'Invoke-PcaiEvaluation'
        $paramNames = @($evalTool[0].pcai_mapping.params.PSObject.Properties.Name)
        $paramNames | Should -Contain 'SuiteName'
        $paramNames | Should -Contain 'Dataset'
        $paramNames | Should -Contain 'Metrics'
    }

    It 'aligns pcai_get_usb_status and service-control tool mappings with actual cmdlet parameter names' {
        $byName = @{}
        foreach ($t in $script:ToolsConfig) {
            $byName[$t.function.name] = $t.pcai_mapping
        }

        $byName['pcai_get_usb_status'].params.PSObject.Properties.Name | Should -Contain 'OnlyErrors'
        $byName['pcai_get_usb_status'].params.PSObject.Properties.Name | Should -Not -Contain 'ErrorsOnly'

        foreach ($svcTool in @('pcai_start_service', 'pcai_stop_service', 'pcai_restart_service')) {
            $paramNames = @($byName[$svcTool].params.PSObject.Properties.Name)
            $paramNames | Should -Contain 'Name'
            $paramNames | Should -Not -Contain 'Service'
        }
    }

    It 'detects mismatched parameters in synthetic negative-control definitions' {
        $synthetic = @(
            [pscustomobject]@{
                function = [pscustomobject]@{ name = 'synth_usb' }
                pcai_mapping = [pscustomobject]@{
                    module = 'PC-AI.Hardware'
                    cmdlet = 'Get-UsbStatus'
                    params = [pscustomobject]@{ ErrorsOnly = '$errors_only' }
                }
            }
            [pscustomobject]@{
                function = [pscustomobject]@{ name = 'synth_svc' }
                pcai_mapping = [pscustomobject]@{
                    module = 'PC-AI.Virtualization'
                    cmdlet = 'Set-PCaiServiceState'
                    params = [pscustomobject]@{ Service = '$service'; Action = 'Start' }
                }
            }
        )
        $detected = Find-ToolMappingIssues -Tools $synthetic -FunctionMap $script:FunctionMap
        $detected | Should -Contain "synth_usb -> Get-UsbStatus: unknown parameter 'ErrorsOnly'"
        $detected | Should -Contain "synth_svc -> Set-PCaiServiceState: unknown parameter 'Service'"
        $detected.Count | Should -Be 2
    }
}

Describe 'Invoke-PcaiEvaluation adapter behavior' -Tag 'Unit', 'Portable' {
    BeforeAll {
        $evalManifest = Join-Path $script:RepoRoot 'Modules/PC-AI.Evaluation/PC-AI.Evaluation.psd1'
        Get-Module 'PC-AI.Evaluation' -All | Remove-Module -Force -ErrorAction SilentlyContinue
        Import-Module $evalManifest -Force -WarningAction SilentlyContinue -ErrorAction Stop
    }

    It 'splits comma-separated metrics and wires dataset test cases into Invoke-EvaluationSuite' {
        $script:CapturedSuite = $null
        $script:CapturedBackend = $null
        Mock Invoke-EvaluationSuite {
            $script:CapturedSuite = $Suite
            $script:CapturedBackend = $Backend
            return @{
                TotalTests = $Suite.TestCases.Count
                PassRate   = 100
            }
        } -ModuleName PC-AI.Evaluation

        $summary = Invoke-PcaiEvaluation -SuiteName 'adapter-smoke' -Dataset 'diagnostic' -Metrics 'latency, throughput , similarity,latency'

        $summary.TotalTests | Should -BeGreaterThan 0
        $script:CapturedBackend | Should -BeExactly 'http'
        $script:CapturedSuite | Should -Not -BeNullOrEmpty
        $script:CapturedSuite.Name | Should -BeExactly 'adapter-smoke'
        $script:CapturedSuite.TestCases.Count | Should -Be $summary.TotalTests
        @($script:CapturedSuite.Metrics | ForEach-Object { $_.Name }) | Should -Be @('latency', 'throughput', 'similarity')
        Should -Invoke Invoke-EvaluationSuite -ModuleName PC-AI.Evaluation -Times 1
    }

    It 'throws when the specified dataset does not exist' {
        $missingPath = Join-Path $TestDrive 'does-not-exist-dataset.json'
        Mock Invoke-EvaluationSuite { throw 'Invoke-EvaluationSuite must not run for a missing dataset' } -ModuleName PC-AI.Evaluation

        { Invoke-PcaiEvaluation -SuiteName 'missing-ds' -Dataset $missingPath } | Should -Throw -ExpectedMessage '*does-not-exist-dataset*'
        Should -Invoke Invoke-EvaluationSuite -ModuleName PC-AI.Evaluation -Times 0
    }

    It 'throws when Get-EvaluationDataset returns no test cases' {
        Mock Get-EvaluationDataset { return @() } -ModuleName PC-AI.Evaluation
        Mock Invoke-EvaluationSuite { throw 'Invoke-EvaluationSuite must not run for an empty dataset' } -ModuleName PC-AI.Evaluation

        { Invoke-PcaiEvaluation -SuiteName 'empty-ds' -Dataset 'custom-empty' } | Should -Throw -ExpectedMessage '*custom-empty*'
        Should -Invoke Invoke-EvaluationSuite -ModuleName PC-AI.Evaluation -Times 0
    }
}
