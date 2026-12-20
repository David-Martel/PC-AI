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
    # Known legacy mismatch requiring a separate adapter redesign (Invoke-EvaluationSuite
    # expects [EvaluationSuite]$Suite and mandatory -Backend rather than flat strings).
    $script:KnownMismatchAllowlist = @{
        'pcai_run_evaluation' = @('Dataset', 'Metrics')
    }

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
            Find-ToolMappingIssues -Tools $script:ToolsConfig -FunctionMap $script:FunctionMap -Allowlist $script:KnownMismatchAllowlist |
                Where-Object { $_ -like '*not found in Modules/*' -or $_ -like '*missing pcai_mapping*' }
        )
        $missing | Should -BeNullOrEmpty
    }

    It 'maps every pcai_mapping.params key to a declared parameter, alias, or CmdletBinding common parameter' {
        $issues = Find-ToolMappingIssues -Tools $script:ToolsConfig -FunctionMap $script:FunctionMap -Allowlist $script:KnownMismatchAllowlist
        $issues | Should -BeNullOrEmpty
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
