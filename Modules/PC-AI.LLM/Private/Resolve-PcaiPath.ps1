#Requires -PSEdition Core

<#
.SYNOPSIS
    Resolves PC_AI paths dynamically from the repository layout.

.PARAMETER PathType
    The type of path to resolve: Root, Config, HVSockConfig, Models, Logs

.OUTPUTS
    String path to the requested resource
#>
function Resolve-PcaiPath {
    [CmdletBinding()]
    [OutputType([string])]
    param(
        [Parameter(Mandatory)]
        [ValidateSet('Root', 'Config', 'HVSockConfig', 'Models', 'Logs', 'Tools')]
        [string]$PathType
    )

    function Find-PcaiRoot {
        [CmdletBinding()]
        [OutputType([string])]
        param([string]$StartPath)

        if (-not $StartPath -or -not (Test-Path $StartPath)) {
            return $null
        }

        try {
            $cursor = (Resolve-Path -Path $StartPath -ErrorAction Stop).Path
        } catch {
            return $null
        }

        while ($cursor) {
            $hasRepoMarkers =
                (Test-Path (Join-Path $cursor 'PC-AI.ps1')) -or
                (Test-Path (Join-Path $cursor 'AGENTS.md')) -or
                (Test-Path (Join-Path $cursor '.git'))
            if ($hasRepoMarkers) {
                return $cursor
            }

            $parent = Split-Path -Parent $cursor
            if ([string]::IsNullOrWhiteSpace($parent) -or $parent -eq $cursor) {
                break
            }
            $cursor = $parent
        }

        return $null
    }

    # Determine root path.
    # PCAI_ROOT wins outright when set. It is already an established convention
    # in this repo -- Tests\Evaluation\Invoke-InferenceEvaluation.ps1 resolves
    # binaries relative to it -- but this function ignored it entirely and
    # always walked up from the module location, so pointing PCAI_ROOT at an
    # alternate checkout silently had no effect here. An explicit override that
    # is quietly discarded is worse than one that does not exist, because the
    # caller has no way to tell.
    $root = $null
    if (-not [string]::IsNullOrWhiteSpace($env:PCAI_ROOT)) {
        $root = $env:PCAI_ROOT.TrimEnd('\', '/')
    }

    if (-not $root -and (Get-Command Resolve-PcaiRepoRoot -ErrorAction SilentlyContinue)) {
        $startPath = if ($script:ModuleRoot) { $script:ModuleRoot } else { $PSScriptRoot }
        $root = Resolve-PcaiRepoRoot -StartPath $startPath
    }

    if (-not $root -and ($script:ModuleRoot -or $PSScriptRoot)) {
        # Private -> PC-AI.LLM -> Modules -> repo root
        $moduleDerivedRoot = if ($script:ModuleRoot) {
            Split-Path -Parent (Split-Path -Parent $script:ModuleRoot)
        } else {
            Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
        }
        $root = Find-PcaiRoot -StartPath $moduleDerivedRoot
        if (-not $root) {
            $root = $moduleDerivedRoot
        }
    }

    if (-not $root) {
        $root = Find-PcaiRoot -StartPath (Get-Location).ProviderPath
    }

    if (-not $root) {
        $root = (Get-Location).ProviderPath
    }

    switch ($PathType) {
        'Root' { return $root }
        'Config' { return Join-Path $root 'Config' }
        'HVSockConfig' { return Join-Path $root 'Config\hvsock-proxy.conf' }
        'Models' { return Join-Path $root 'Models' }
        'Logs' { return Join-Path $root 'Reports\Logs' }
        'Tools' { return Join-Path $root 'Config\pcai-tools.json' }
        default { return $root }
    }
}
