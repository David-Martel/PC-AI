#Requires -PSEdition Core

$sharedCacheHelper = [System.IO.Path]::Combine($PSScriptRoot, 'Get-PcaiSharedCache.ps1')
# Supplying a command name can autoload a provider despite ListImported.
# Enumerate loaded commands first, then match the optional helper locally.
if ((-not (Microsoft.PowerShell.Core\Get-Command -ListImported | Microsoft.PowerShell.Core\Where-Object Name -EQ Get-PcaiSharedCacheEntry)) -and [System.IO.File]::Exists($sharedCacheHelper)) {
    . $sharedCacheHelper
}

function Find-PcaiRepoRootByAncestry {
    param([AllowNull()][string]$StartPath)

    if ([string]::IsNullOrWhiteSpace($StartPath)) {
        return $null
    }

    $cursor = try {
        [System.IO.Path]::GetFullPath($StartPath)
    } catch {
        return $null
    }

    if ([System.IO.File]::Exists($cursor)) {
        $cursor = [System.IO.Path]::GetDirectoryName($cursor)
    }

    while (-not [string]::IsNullOrWhiteSpace($cursor)) {
        if ([System.IO.File]::Exists([System.IO.Path]::Combine($cursor, 'PC-AI.ps1')) -or
            ([System.IO.File]::Exists([System.IO.Path]::Combine($cursor, 'PC-AI.psd1')) -and [System.IO.Directory]::Exists([System.IO.Path]::Combine($cursor, 'Config'))) -or
            [System.IO.File]::Exists([System.IO.Path]::Combine($cursor, 'AGENTS.md')) -or
            [System.IO.Directory]::Exists([System.IO.Path]::Combine($cursor, '.git'))) {
            return $cursor
        }

        $parent = [System.IO.Directory]::GetParent($cursor)
        if ($null -eq $parent -or [string]::Equals($parent.FullName, $cursor, [System.StringComparison]::OrdinalIgnoreCase)) {
            break
        }
        $cursor = $parent.FullName
    }

    return $null
}

function Try-GetPcaiJsonElement {
    param(
        [System.Text.Json.JsonElement]$Root,
        [string[]]$PathSegments,
        [ref]$Value
    )

    $current = $Root
    if ($null -eq $PathSegments -or $PathSegments.Length -eq 0) {
        $Value.Value = $current
        return $true
    }

    foreach ($segment in $PathSegments) {
        if ($current.ValueKind -ne [System.Text.Json.JsonValueKind]::Object) {
            return $false
        }
        $next = [System.Text.Json.JsonElement]::new()
        if (-not $current.TryGetProperty($segment, [ref]$next)) {
            return $false
        }
        $current = $next
    }

    $Value.Value = $current
    return $true
}

function Get-PcaiJsonString {
    param(
        [System.Text.Json.JsonElement]$Root,
        [string[]]$PathSegments
    )

    $element = [System.Text.Json.JsonElement]::new()
    if (-not (Try-GetPcaiJsonElement -Root $Root -PathSegments $PathSegments -Value ([ref]$element))) {
        return $null
    }

    switch ($element.ValueKind) {
        ([System.Text.Json.JsonValueKind]::String) { return $element.GetString() }
        ([System.Text.Json.JsonValueKind]::Number) { return $element.ToString() }
        ([System.Text.Json.JsonValueKind]::True)   { return $element.ToString() }
        ([System.Text.Json.JsonValueKind]::False)  { return $element.ToString() }
        default { return $null }
    }
}

function Get-PcaiJsonInt {
    param(
        [System.Text.Json.JsonElement]$Root,
        [string[]]$PathSegments
    )

    $element = [System.Text.Json.JsonElement]::new()
    if (-not (Try-GetPcaiJsonElement -Root $Root -PathSegments $PathSegments -Value ([ref]$element))) {
        return $null
    }

    if ($element.ValueKind -eq [System.Text.Json.JsonValueKind]::Number) {
        $intValue = 0
        if ($element.TryGetInt32([ref]$intValue)) {
            return $intValue
        }
    } elseif ($element.ValueKind -eq [System.Text.Json.JsonValueKind]::String) {
        $parsed = 0
        if ([int]::TryParse($element.GetString(), [ref]$parsed)) {
            return $parsed
        }
    }

    return $null
}

function Get-PcaiJsonStringArray {
    param(
        [System.Text.Json.JsonElement]$Root,
        [string[]]$PathSegments
    )

    $element = [System.Text.Json.JsonElement]::new()
    if (-not (Try-GetPcaiJsonElement -Root $Root -PathSegments $PathSegments -Value ([ref]$element))) {
        return @()
    }
    if ($element.ValueKind -ne [System.Text.Json.JsonValueKind]::Array) {
        return @()
    }

    $output = [System.Collections.Generic.List[string]]::new()
    foreach ($item in $element.EnumerateArray()) {
        if ($item.ValueKind -eq [System.Text.Json.JsonValueKind]::String) {
            $str = $item.GetString()
            if (-not [string]::IsNullOrWhiteSpace($str)) {
                $output.Add($str)
            }
        }
    }
    return $output.ToArray()
}

function Resolve-PcaiRepoRoot {
    [CmdletBinding()]
    [OutputType([string])]
    param(
        [string]$StartPath
    )

    # Copied modules have no checkout ancestry. Validate an explicit machine
    # root before cache lookup so stale discovery cannot hide a bad override.
    if ($env:PCAI_ROOT) {
        try {
            if ([string]::IsNullOrWhiteSpace($env:PCAI_ROOT)) { throw 'Root cannot be whitespace.' }
            $rootItem = Get-Item -LiteralPath $env:PCAI_ROOT -Force -ErrorAction Stop
            if ($rootItem.PSProvider.Name -ne 'FileSystem' -or -not $rootItem.PSIsContainer) {
                throw 'Root must be an existing filesystem directory.'
            }
            $explicitRoot = [IO.Path]::GetFullPath($rootItem.FullName)
            foreach ($marker in @('PC-AI.ps1', 'Config/llm-config.json')) {
                if (-not (Test-Path -LiteralPath (Join-Path $explicitRoot $marker) -PathType Leaf)) {
                    throw 'Root must contain the PC-AI entrypoint and configuration.'
                }
            }
            return $explicitRoot
        } catch {
            throw "Explicit PCAI_ROOT does not select a valid PC-AI configuration root: $($_.Exception.Message)"
        }
    }

    $searchRoot = if ($StartPath) { $StartPath } elseif ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).ProviderPath }
    if (Test-Path $searchRoot -PathType Leaf) {
        $searchRoot = Split-Path -Parent $searchRoot
    }

    $resolvedSearchRoot = try {
        (Resolve-Path -Path $searchRoot -ErrorAction Stop).Path
    } catch {
        $searchRoot
    }

    # An older generated bridge type may already exist in this process. Resolve
    # a packaged root before consulting that type or a stale checkout-root cache.
    $packageCursor = [System.IO.Path]::GetFullPath($resolvedSearchRoot)
    while ($packageCursor) {
        if ([System.IO.File]::Exists([System.IO.Path]::Combine($packageCursor, 'PC-AI.psd1')) -and
            [System.IO.Directory]::Exists([System.IO.Path]::Combine($packageCursor, 'Config'))) {
            return $packageCursor
        }
        if ([System.IO.File]::Exists([System.IO.Path]::Combine($packageCursor, 'PC-AI.ps1')) -or
            [System.IO.File]::Exists([System.IO.Path]::Combine($packageCursor, 'AGENTS.md')) -or
            [System.IO.Directory]::Exists([System.IO.Path]::Combine($packageCursor, '.git'))) { break }
        $packageParent = [System.IO.Path]::GetDirectoryName($packageCursor)
        if ($packageParent -eq $packageCursor) { break }
        $packageCursor = $packageParent
    }

    $cacheKey = $resolvedSearchRoot
    if (Microsoft.PowerShell.Core\Get-Command -ListImported | Microsoft.PowerShell.Core\Where-Object Name -EQ Get-PcaiSharedCacheEntry) {
        $cachedRoot = Get-PcaiSharedCacheEntry -Namespace 'pcai-common' -Key "repo-root::$cacheKey" -TtlSeconds 300
        if ($cachedRoot) {
            return [string]$cachedRoot
        }
    }

    $resolvedRoot = Find-PcaiRepoRootByAncestry -StartPath $resolvedSearchRoot
    if (-not [string]::IsNullOrWhiteSpace($resolvedRoot)) {
        if (Microsoft.PowerShell.Core\Get-Command -ListImported | Microsoft.PowerShell.Core\Where-Object Name -EQ Set-PcaiSharedCacheEntry) {
            Set-PcaiSharedCacheEntry -Namespace 'pcai-common' -Key "repo-root::$cacheKey" -Value $resolvedRoot -TtlSeconds 300 | Out-Null
        }
        return $resolvedRoot
    }

    $commonCandidates = @(
        (Join-Path $env:USERPROFILE 'PC_AI'),
        (Join-Path $HOME 'PC_AI')
    ) | Select-Object -Unique

    foreach ($candidate in $commonCandidates) {
        if (-not $candidate -or -not [System.IO.Directory]::Exists($candidate)) {
            continue
        }

        $resolvedCandidate = Find-PcaiRepoRootByAncestry -StartPath $candidate
        if (-not [string]::IsNullOrWhiteSpace($resolvedCandidate)) {
            if (Microsoft.PowerShell.Core\Get-Command -ListImported | Microsoft.PowerShell.Core\Where-Object Name -EQ Set-PcaiSharedCacheEntry) {
                Set-PcaiSharedCacheEntry -Namespace 'pcai-common' -Key "repo-root::$cacheKey" -Value $resolvedCandidate -TtlSeconds 300 | Out-Null
            }
            return $resolvedCandidate
        }
    }

    try {
        $fallbackRoot = (Resolve-Path -Path $resolvedSearchRoot -ErrorAction Stop).Path
        if (Microsoft.PowerShell.Core\Get-Command -ListImported | Microsoft.PowerShell.Core\Where-Object Name -EQ Set-PcaiSharedCacheEntry) {
            Set-PcaiSharedCacheEntry -Namespace 'pcai-common' -Key "repo-root::$cacheKey" -Value $fallbackRoot -TtlSeconds 300 | Out-Null
        }
        return $fallbackRoot
    } catch {
        if (Microsoft.PowerShell.Core\Get-Command -ListImported | Microsoft.PowerShell.Core\Where-Object Name -EQ Set-PcaiSharedCacheEntry) {
            Set-PcaiSharedCacheEntry -Namespace 'pcai-common' -Key "repo-root::$cacheKey" -Value $resolvedSearchRoot -TtlSeconds 300 | Out-Null
        }
        return $resolvedSearchRoot
    }
}

function Get-PcaiLlmConfigPath {
    <#
    .SYNOPSIS
        Returns the AI settings file that applies to a PC-AI folder.
    .DESCRIPTION
        Config\llm-config.local.json holds your own settings and is not tracked. When it exists it is used whole instead
        of Config\llm-config.json, which holds the public defaults. Nothing is merged.
    #>
    [CmdletBinding()]
    [OutputType([string])]
    param([Parameter(Mandatory)][string]$ProjectRoot)

    $config = [System.IO.Path]::Combine($ProjectRoot, 'Config')
    $private = [System.IO.Path]::Combine($config, 'llm-config.local.json')
    if ([System.IO.File]::Exists($private)) { return $private }
    return [System.IO.Path]::Combine($config, 'llm-config.json')
}

function Get-PcaiRuntimeConfig {
    [CmdletBinding()]
    [OutputType([PSCustomObject])]
    param(
        [string]$ProjectRoot,
        [string]$ConfigPath,
        [string]$ToolsPath
    )

    $resolvedRoot = if ($ProjectRoot) {
        Resolve-PcaiRepoRoot -StartPath $ProjectRoot
    } else {
        Resolve-PcaiRepoRoot -StartPath $PSScriptRoot
    }

    $resolvedConfigPath = if ($ConfigPath) {
        if ([System.IO.Path]::IsPathRooted($ConfigPath)) { $ConfigPath } else { Join-Path $resolvedRoot $ConfigPath }
    } else {
        Get-PcaiLlmConfigPath -ProjectRoot $resolvedRoot
    }

    $resolvedToolsPath = if ($ToolsPath) {
        if ([System.IO.Path]::IsPathRooted($ToolsPath)) { $ToolsPath } else { Join-Path $resolvedRoot $ToolsPath }
    } else {
        Join-Path $resolvedRoot 'Config\pcai-tools.json'
    }

    $runtimeCacheKey = '{0}|{1}|{2}' -f $resolvedRoot, $resolvedConfigPath, $resolvedToolsPath
    $runtimeConfigStamp = if (Microsoft.PowerShell.Core\Get-Command -ListImported | Microsoft.PowerShell.Core\Where-Object Name -EQ Get-PcaiDependencyStamp) {
        Get-PcaiDependencyStamp -InputObject @($resolvedConfigPath)
    } else {
        $null
    }
    if (Microsoft.PowerShell.Core\Get-Command -ListImported | Microsoft.PowerShell.Core\Where-Object Name -EQ Get-PcaiSharedCacheEntry) {
        $cachedRuntime = Get-PcaiSharedCacheEntry -Namespace 'pcai-common' -Key "runtime-config::$runtimeCacheKey" -DependencyStamp $runtimeConfigStamp
        if ($cachedRuntime) {
            return [PSCustomObject]$cachedRuntime
        }
    }

    $runtime = [ordered]@{
        ProjectRoot = $resolvedRoot
        ConfigPath = $resolvedConfigPath
        ToolsPath = $resolvedToolsPath
        Exists = $false

        PcaiInferenceUrl = 'http://127.0.0.1:18080'
        PcaiInferenceModel = 'llama.cpp'
        PcaiInferenceTimeoutMs = 120000

        OllamaBaseUrl = 'http://127.0.0.1:11434'
        OllamaModel = 'qwen2.5-coder:3b'
        OllamaToolModel = ''
        OllamaSummaryModel = ''
        OllamaTimeoutMs = 90000
        OllamaCliSearchPaths = @()
        OllamaToolInvokerPath = (Join-Path $resolvedRoot 'Tools\Invoke-PcaiMappedTool.ps1')

        FunctionGemmaUrl = 'http://127.0.0.1:8000'
        FunctionGemmaModel = 'functiongemma-270m-it'

        RouterBaseUrl = 'http://127.0.0.1:8000'
        RouterModel = 'functiongemma-270m-it'
        LMStudioApiUrl = 'http://127.0.0.1:1234'

        vLLMBaseUrl = 'http://127.0.0.1:8001'
        vLLMModel = 'functiongemma-270m-it'

        FallbackOrder = @('ollama', 'pcai-inference')
        NativeDllSearchPaths = @()
    }

    if ([System.IO.File]::Exists($resolvedConfigPath)) {
        $jsonDoc = $null
        try {
            $json = [System.IO.File]::ReadAllText($resolvedConfigPath)
            $runtime.Exists = $true
            if (-not [string]::IsNullOrWhiteSpace($json)) {
                $jsonDoc = [System.Text.Json.JsonDocument]::Parse($json)
                $root = $jsonDoc.RootElement

                $pcaiUrl = Get-PcaiJsonString -Root $root -PathSegments @('providers', 'pcai-inference', 'baseUrl')
                if (-not [string]::IsNullOrWhiteSpace($pcaiUrl)) { $runtime.PcaiInferenceUrl = $pcaiUrl }

                $pcaiModel = Get-PcaiJsonString -Root $root -PathSegments @('providers', 'pcai-inference', 'defaultModel')
                if (-not [string]::IsNullOrWhiteSpace($pcaiModel)) { $runtime.PcaiInferenceModel = $pcaiModel }

                $pcaiTimeout = Get-PcaiJsonInt -Root $root -PathSegments @('providers', 'pcai-inference', 'timeout')
                if ($pcaiTimeout -and $pcaiTimeout -gt 0) { $runtime.PcaiInferenceTimeoutMs = [int]$pcaiTimeout }

                $fgUrl = Get-PcaiJsonString -Root $root -PathSegments @('providers', 'functiongemma', 'baseUrl')
                if (-not [string]::IsNullOrWhiteSpace($fgUrl)) { $runtime.FunctionGemmaUrl = $fgUrl }

                $fgModel = Get-PcaiJsonString -Root $root -PathSegments @('providers', 'functiongemma', 'defaultModel')
                if (-not [string]::IsNullOrWhiteSpace($fgModel)) { $runtime.FunctionGemmaModel = $fgModel }

                $routerUrl = Get-PcaiJsonString -Root $root -PathSegments @('router', 'baseUrl')
                if (-not [string]::IsNullOrWhiteSpace($routerUrl)) { $runtime.RouterBaseUrl = $routerUrl } else { $runtime.RouterBaseUrl = $runtime.FunctionGemmaUrl }

                $routerModel = Get-PcaiJsonString -Root $root -PathSegments @('router', 'model')
                if (-not [string]::IsNullOrWhiteSpace($routerModel)) { $runtime.RouterModel = $routerModel } else { $runtime.RouterModel = $runtime.FunctionGemmaModel }

                $ollamaUrl = Get-PcaiJsonString -Root $root -PathSegments @('ollama', 'base_url')
                if ([string]::IsNullOrWhiteSpace($ollamaUrl)) {
                    $ollamaUrl = Get-PcaiJsonString -Root $root -PathSegments @('providers', 'ollama', 'baseUrl')
                }
                if (-not [string]::IsNullOrWhiteSpace($ollamaUrl)) { $runtime.OllamaBaseUrl = $ollamaUrl }

                $ollamaModel = Get-PcaiJsonString -Root $root -PathSegments @('ollama', 'model')
                if ([string]::IsNullOrWhiteSpace($ollamaModel)) {
                    $ollamaModel = Get-PcaiJsonString -Root $root -PathSegments @('providers', 'ollama', 'defaultModel')
                }
                if (-not [string]::IsNullOrWhiteSpace($ollamaModel)) { $runtime.OllamaModel = $ollamaModel }

                $ollamaToolModel = Get-PcaiJsonString -Root $root -PathSegments @('ollama', 'tool_model')
                if (-not [string]::IsNullOrWhiteSpace($ollamaToolModel)) { $runtime.OllamaToolModel = $ollamaToolModel }

                $ollamaSummaryModel = Get-PcaiJsonString -Root $root -PathSegments @('ollama', 'summary_model')
                if (-not [string]::IsNullOrWhiteSpace($ollamaSummaryModel)) { $runtime.OllamaSummaryModel = $ollamaSummaryModel }

                $ollamaTimeout = Get-PcaiJsonInt -Root $root -PathSegments @('ollama', 'timeout_ms')
                if ($ollamaTimeout -and $ollamaTimeout -gt 0) { $runtime.OllamaTimeoutMs = [int]$ollamaTimeout }

                $lmstudioUrl = Get-PcaiJsonString -Root $root -PathSegments @('providers', 'lmstudio', 'baseUrl')
                if (-not [string]::IsNullOrWhiteSpace($lmstudioUrl)) { $runtime.LMStudioApiUrl = $lmstudioUrl }

                $vllmUrl = Get-PcaiJsonString -Root $root -PathSegments @('providers', 'vllm', 'baseUrl')
                if (-not [string]::IsNullOrWhiteSpace($vllmUrl)) { $runtime.vLLMBaseUrl = $vllmUrl } else { $runtime.vLLMBaseUrl = $runtime.RouterBaseUrl }

                $vllmModel = Get-PcaiJsonString -Root $root -PathSegments @('providers', 'vllm', 'defaultModel')
                if (-not [string]::IsNullOrWhiteSpace($vllmModel)) { $runtime.vLLMModel = $vllmModel } else { $runtime.vLLMModel = $runtime.RouterModel }

                $fallback = Get-PcaiJsonStringArray -Root $root -PathSegments @('fallbackOrder')
                if ($fallback -and $fallback.Length -gt 0) {
                    $runtime.FallbackOrder = @($fallback)
                }

                $ollamaCliSearchPaths = Get-PcaiJsonStringArray -Root $root -PathSegments @('ollama', 'cliSearchPaths')
                foreach ($cliPath in $ollamaCliSearchPaths) {
                    if ([string]::IsNullOrWhiteSpace($cliPath)) { continue }
                    $normalizedPath = if ([System.IO.Path]::IsPathRooted($cliPath)) {
                        $cliPath
                    } else {
                        Join-Path $resolvedRoot $cliPath
                    }
                    $runtime.OllamaCliSearchPaths += $normalizedPath
                }

                $toolInvokerPath = Get-PcaiJsonString -Root $root -PathSegments @('ollama', 'toolInvokerPath')
                if (-not [string]::IsNullOrWhiteSpace($toolInvokerPath)) {
                    $runtime.OllamaToolInvokerPath = if ([System.IO.Path]::IsPathRooted($toolInvokerPath)) { $toolInvokerPath } else { Join-Path $resolvedRoot $toolInvokerPath }
                }

                $dllPaths = Get-PcaiJsonStringArray -Root $root -PathSegments @('nativeInference', 'dllSearchPaths')
                foreach ($dllPath in $dllPaths) {
                    if ([string]::IsNullOrWhiteSpace($dllPath)) { continue }
                    $normalizedPath = if ([System.IO.Path]::IsPathRooted([string]$dllPath)) {
                        [string]$dllPath
                    } else {
                        Join-Path $resolvedRoot ([string]$dllPath)
                    }
                    $runtime.NativeDllSearchPaths += $normalizedPath
                }

                $toolsFromConfig = Get-PcaiJsonString -Root $root -PathSegments @('router', 'toolsPath')
                if (-not [string]::IsNullOrWhiteSpace($toolsFromConfig)) {
                    $runtime.ToolsPath = if ([System.IO.Path]::IsPathRooted($toolsFromConfig)) { $toolsFromConfig } else { Join-Path $resolvedRoot $toolsFromConfig }
                }
            }
        } catch {
            Write-Verbose "Get-PcaiRuntimeConfig failed to parse ${resolvedConfigPath}: $($_.Exception.Message)"
        } finally {
            if ($null -ne $jsonDoc) {
                $jsonDoc.Dispose()
            }
        }
    }

    if (-not $runtime.NativeDllSearchPaths -or $runtime.NativeDllSearchPaths.Count -eq 0) {
        $runtime.NativeDllSearchPaths = @(
            (Join-Path $resolvedRoot '.local\bin\pcai_inference.dll'),
            (Join-Path $resolvedRoot 'Native\pcai_core\pcai_inference\target\release\pcai_inference.dll'),
            (Join-Path $resolvedRoot '.pcai\build\artifacts\pcai-llamacpp\pcai_inference.dll'),
            (Join-Path $resolvedRoot '.pcai\build\artifacts\pcai-mistralrs\pcai_inference.dll')
        )
    }

    if (-not $runtime.OllamaCliSearchPaths -or $runtime.OllamaCliSearchPaths.Count -eq 0) {
        $runtime.OllamaCliSearchPaths = @(
            (Join-Path $resolvedRoot 'Native\pcai_core\bin\pcai-ollama-rs.exe'),
            (Join-Path $resolvedRoot 'Native\pcai_core\target\release\pcai-ollama-rs.exe'),
            (Join-Path $resolvedRoot 'Native\pcai_core\pcai_ollama_rs\target\release\pcai-ollama-rs.exe')
        )
    }

    if (Microsoft.PowerShell.Core\Get-Command -ListImported | Microsoft.PowerShell.Core\Where-Object Name -EQ Set-PcaiSharedCacheEntry) {
        Set-PcaiSharedCacheEntry -Namespace 'pcai-common' -Key "runtime-config::$runtimeCacheKey" -Value $runtime -DependencyStamp $runtimeConfigStamp -TtlSeconds 300 | Out-Null
    }

    return [PSCustomObject]$runtime
}
