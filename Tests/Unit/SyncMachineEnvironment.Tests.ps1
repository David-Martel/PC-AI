#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

# Why this file exists: on 2026-11-15 a host-only edit of the installed Sync-MachineEnvironment.ps1 added the GPU and
# Ollama settings (CUDA_MODULE_LOADING, OLLAMA_MAX_LOADED_MODELS) and a module copy step. The installed copy was later
# replaced by the tracked script, so only a tracked, tested value survives a redeploy. The tracked script already carries
# the settings, but nothing pinned them, and nothing pinned the decision (2f19b6b0, docs/MACHINE_PATH_POLICY.md) that this
# script leaves PSModulePath and module publication to Tools/Install-PcaiDevModules.ps1 and Tools/Sync-PowerShellModuleRelease.ps1.
# The checks read the script's syntax tree. They never run it, so no registry value, PATH entry or file is touched.

BeforeAll {
    $script:SyncScript = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'Tools\SystemScripts\Machine\Sync-MachineEnvironment.ps1'

    function Get-SyncParseResult {
        param([Parameter(Mandatory)][string]$Source)
        $errors = $null
        $ast = [System.Management.Automation.Language.Parser]::ParseInput($Source, [ref]$null, [ref]$errors)
        [pscustomobject]@{ Ast = $ast; Errors = @($errors) }
    }

    # Returns the literal string values of the $canonicalEnv table, keyed by variable name. Keys whose value is not a
    # plain string literal (computed from the user profile, for example) are absent, which is what the pins want.
    function Get-CanonicalEnvLiteral {
        param([Parameter(Mandatory)]$Ast)
        $assignment = $Ast.Find({
                param($node)
                $node -is [System.Management.Automation.Language.AssignmentStatementAst] -and
                $node.Left.Extent.Text -eq '$canonicalEnv'
            }, $true)
        $values = @{}
        if (-not $assignment) { return $values }
        $table = $assignment.Right.Find({ param($n) $n -is [System.Management.Automation.Language.HashtableAst] }, $true)
        if (-not $table) { return $values }
        foreach ($pair in $table.KeyValuePairs) {
            $name = $pair.Item1.Extent.Text.Trim("'", '"')
            $expression = $pair.Item2.Find({ param($n) $n -is [System.Management.Automation.Language.StringConstantExpressionAst] }, $true)
            if ($expression -and $pair.Item2.Extent.Text -match '^\s*(?:\(\s*)?[''"]') { $values[$name] = $expression.Value }
        }
        $values
    }

    # Commands that would publish modules or rewrite the module search path.
    function Get-ModulePublicationEvidence {
        param([Parameter(Mandatory)]$Ast)
        $hits = [System.Collections.Generic.List[string]]::new()
        foreach ($call in $Ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.CommandAst] -or $n -is [System.Management.Automation.Language.InvokeMemberExpressionAst] }, $true)) {
            if ($call.Extent.Text -match 'PSModulePath' -and $call.Extent.Text -match 'SetEnvironmentVariable') { $hits.Add($call.Extent.Text) }
            if ($call.Extent.Text -match '(?i)\b(Copy-Item|Move-Item|Remove-Item|Robocopy)\b' -and $call.Extent.Text -match '(?i)PowerShell[\\/]+Modules') { $hits.Add($call.Extent.Text) }
        }
        $hits
    }
}

Describe 'Sync-MachineEnvironment.ps1 canonical environment' {
    BeforeAll {
        $script:Parsed = Get-SyncParseResult -Source (Get-Content -LiteralPath $script:SyncScript -Raw)
        $script:Env = Get-CanonicalEnvLiteral -Ast $script:Parsed.Ast
    }

    It 'parses without errors' {
        $script:Parsed.Errors | Should -BeNullOrEmpty
    }

    It 'pins <Name> to <Expected> (GPU and Ollama tuning for the fleet inference hosts)' -ForEach @(
        @{ Name = 'CUDA_MODULE_LOADING'; Expected = 'LAZY' }
        @{ Name = 'OLLAMA_MAX_LOADED_MODELS'; Expected = '1' }
        @{ Name = 'OLLAMA_NUM_PARALLEL'; Expected = '2' }
        @{ Name = 'OLLAMA_FLASH_ATTENTION'; Expected = '1' }
        @{ Name = 'OLLAMA_KV_CACHE_TYPE'; Expected = 'q8_0' }
        @{ Name = 'OLLAMA_KEEP_ALIVE'; Expected = '30m' }
    ) {
        $script:Env.ContainsKey($Name) | Should -BeTrue -Because "$Name must stay in the tracked script so a redeploy cannot drop it"
        $script:Env[$Name] | Should -Be $Expected
    }

    It 'sets no GPU or Ollama variable twice' {
        $assignment = $script:Parsed.Ast.Find({ param($n) $n -is [System.Management.Automation.Language.AssignmentStatementAst] -and $n.Left.Extent.Text -eq '$canonicalEnv' }, $true)
        $table = $assignment.Right.Find({ param($n) $n -is [System.Management.Automation.Language.HashtableAst] }, $true)
        $names = @($table.KeyValuePairs | ForEach-Object { $_.Item1.Extent.Text.Trim("'", '"') })
        @($names | Group-Object | Where-Object Count -gt 1) | Should -BeNullOrEmpty
    }
}

Describe 'Sync-MachineEnvironment.ps1 leaves module publication to its own tools' {
    It 'does not rewrite PSModulePath or copy modules' {
        $parsed = Get-SyncParseResult -Source (Get-Content -LiteralPath $script:SyncScript -Raw)
        @(Get-ModulePublicationEvidence -Ast $parsed.Ast) | Should -BeNullOrEmpty
    }

    It 'names the tools that publish modules instead of claiming the installed copy does' {
        $text = Get-Content -LiteralPath $script:SyncScript -Raw
        $text | Should -Not -Match 'installed (script|under)'
        $text | Should -Match 'Install-PcaiDevModules\.ps1'
    }
}

Describe 'positive controls for the syntax-tree helpers' {
    It 'reports a missing key as absent, so the pins above can fail' {
        $parsed = Get-SyncParseResult -Source "`$canonicalEnv = [ordered]@{ 'OLLAMA_KEEP_ALIVE' = '30m' }"
        $values = Get-CanonicalEnvLiteral -Ast $parsed.Ast
        $values.ContainsKey('CUDA_MODULE_LOADING') | Should -BeFalse
        $values['OLLAMA_KEEP_ALIVE'] | Should -Be '30m'
    }

    It 'reports a changed value, so a wrong pin fails' {
        $parsed = Get-SyncParseResult -Source "`$canonicalEnv = [ordered]@{ 'CUDA_MODULE_LOADING' = 'EAGER' }"
        (Get-CanonicalEnvLiteral -Ast $parsed.Ast)['CUDA_MODULE_LOADING'] | Should -Not -Be 'LAZY'
    }

    It 'does not treat a computed value as a literal' {
        $parsed = Get-SyncParseResult -Source "`$canonicalEnv = [ordered]@{ 'CARGO_HOME' = (Join-Path `$h '.cargo') }"
        (Get-CanonicalEnvLiteral -Ast $parsed.Ast).ContainsKey('CARGO_HOME') | Should -BeFalse
    }

    It 'detects a PSModulePath rewrite and a module copy' {
        $rewrite = Get-SyncParseResult -Source "[Environment]::SetEnvironmentVariable('PSModulePath', `$p, 'User')"
        @(Get-ModulePublicationEvidence -Ast $rewrite.Ast).Count | Should -BeGreaterThan 0
        $copy = Get-SyncParseResult -Source "Copy-Item -LiteralPath `$src -Destination 'C:\Users\x\AppData\Local\PowerShell\Modules\Foo' -Recurse"
        @(Get-ModulePublicationEvidence -Ast $copy.Ast).Count | Should -BeGreaterThan 0
    }
}
