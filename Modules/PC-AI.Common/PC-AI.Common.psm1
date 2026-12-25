# PC-AI Common Module
. "$PSScriptRoot\Module-Common.ps1"

$publicPath = [System.IO.Path]::Combine($PSScriptRoot, 'Public')
if ([System.IO.Directory]::Exists($publicPath)) {
    $sharedCacheHelper = [System.IO.Path]::Combine($publicPath, 'Get-PcaiSharedCache.ps1')
    if ([System.IO.File]::Exists($sharedCacheHelper)) {
        . $sharedCacheHelper
    }
    $foundFiles = [System.IO.Directory]::GetFiles($publicPath, '*.ps1')
    [Array]::Sort($foundFiles, [System.StringComparer]::OrdinalIgnoreCase)
    foreach ($scriptFile in $foundFiles) {
        if ([string]::Equals([System.IO.Path]::GetFileName($scriptFile), 'Get-PcaiSharedCache.ps1', [System.StringComparison]::OrdinalIgnoreCase)) {
            continue
        }
        . $scriptFile
    }
}

Export-ModuleMember -Function @(
    'Write-Success',
    'Write-Info',
    'Write-Header',
    'Write-SubHeader',
    'Write-Bullet',
    'Initialize-PcaiNative',
    'Get-PcaiAccelerationProbe',
    'Get-PcaiDirectCoreProbe',
    'Get-PcaiDirectTokenEstimate',
    'Get-PcaiDependencyStamp',
    'Get-PcaiExternalCacheStatus',
    'Get-PcaiSharedCacheEntry',
    'Set-PcaiSharedCacheEntry',
    'Clear-PcaiSharedCache',
    'Import-PcaiAccelerationStack',
    'Resolve-PcaiRepoRoot',
    'Get-PcaiLlmConfigPath',
    'Get-PcaiLlmConfigWritePath',
    'Get-PcaiRuntimeConfig',
    'Get-PcaiOriginBearerHeader',
    'Get-ScriptMetadata'
)
