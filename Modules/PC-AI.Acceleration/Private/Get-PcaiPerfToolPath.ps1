#Requires -Version 5.1

function Get-PcaiPerfToolPath {
    [CmdletBinding()]
    param()

    $moduleRoot = if ($script:ModuleRoot) { $script:ModuleRoot } else { Split-Path -Parent $PSScriptRoot }
    $candidates = @(
        (Join-Path $moduleRoot 'bin\pcai-perf.exe')
        $(if ($env:PCAI_ROOT) { Join-Path $env:PCAI_ROOT 'bin\pcai-perf.exe' })
        $(if ($env:USERPROFILE) { Join-Path $env:USERPROFILE 'PC_AI\bin\pcai-perf.exe' })
        (Get-RustToolPath -ToolName 'pcai-perf')
    ) | Where-Object { $_ } | Select-Object -Unique

    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return $candidate
        }
    }

    return $null
}
