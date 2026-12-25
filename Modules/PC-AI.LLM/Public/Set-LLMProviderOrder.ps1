#Requires -PSEdition Core
<#
.SYNOPSIS
    Updates the LLM provider fallback order in the canonical JSON config.
.DESCRIPTION
    Validates every provider before writing. Supported providers are ollama,
    pcai-inference, vllm and lmstudio. The legacy aliases pcai-native (ollama)
    and functiongemma (vllm) remain supported. Other configuration is preserved.
#>
function Set-LLMProviderOrder {
    [CmdletBinding(SupportsShouldProcess)]
    param(
        [Parameter(Mandatory)]
        [ValidateNotNullOrEmpty()]
        [string[]]$Order
    )

    Assert-LLMProviderOrder -Order $Order

    $configPath = if ($script:ModuleConfig.ProjectConfigPath) { $script:ModuleConfig.ProjectConfigPath } else { $script:ModuleConfig.ConfigPath }
    # The public defaults are read but never changed. Private settings may have appeared since the module was loaded.
    $writePath = Get-PcaiLlmConfigWritePath -ProjectRoot $script:ModuleConfig.ProjectRoot -ConfigPath $configPath
    $isNew = $writePath -ne $configPath -and (Test-Path -LiteralPath $writePath -PathType Leaf)
    if ($isNew) { $configPath = $writePath }
    if (-not (Test-Path -LiteralPath $configPath -PathType Leaf)) {
        throw "Config file not found: $configPath"
    }

    $config = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json -Depth 20 -ErrorAction Stop
    if ($config.PSObject.Properties['fallbackOrder']) {
        $config.fallbackOrder = @($Order)
    } else {
        $config | Add-Member -MemberType NoteProperty -Name fallbackOrder -Value @($Order) -Force
    }

    $configPath = $writePath
    if (-not $PSCmdlet.ShouldProcess($configPath, "Set LLM provider order to $($Order -join ',')")) {
        return
    }

    # Strict JSON consumers reject the BOM emitted by Encoding.UTF8.
    [System.IO.File]::WriteAllText($configPath, ($config | ConvertTo-Json -Depth 20), [System.Text.UTF8Encoding]::new($false))
    $script:ModuleConfig.ProviderOrder = @($Order)
    if (-not $isNew) {
        # The other settings of a new file are not in memory. Without this check, Set-LLMConfig would replace them.
        $script:ModuleConfig.ConfigPath = $configPath
        $script:ModuleConfig.ProjectConfigPath = $configPath
    }

    Write-Host "Provider order updated: $($Order -join ',')" -ForegroundColor Green
    return [PSCustomObject]@{
        Success = $true
        Order = @($Order)
        ConfigPath = $configPath
    }
}
