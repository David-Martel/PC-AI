#Requires -Version 5.1

<#
.SYNOPSIS
    Verify Get-PathDuplicates with and without a loaded native backend.

.DESCRIPTION
    Each test uses a fresh PowerShell process with PCAI_DISABLE_NATIVE unset.
    The loaded case uses an in-memory stub to exercise the early native return in
    Modules/PC-AI.Cleanup/Public/Get-PathDuplicates.ps1 without requiring PcaiNative.dll.
#>

Describe 'Get-PathDuplicates native type guard' -Tag 'Unit', 'Cleanup', 'Fast' {
    BeforeAll {
        # Launch the same edition on Windows PowerShell 5.1 and PowerShell 7.
        $childName = if ($PSVersionTable.PSEdition -eq 'Desktop') { 'powershell.exe' }
                     elseif ($IsWindows) { 'pwsh.exe' }
                     else { 'pwsh' }
        $script:ChildPowerShell = Join-Path $PSHOME $childName
        $script:CleanupManifestPath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\Modules\PC-AI.Cleanup\PC-AI.Cleanup.psd1')).ProviderPath
        $script:FixtureRoot = Join-Path $TestDrive 'path-dupes-guard'
        $script:DupDir = Join-Path $script:FixtureRoot 'dup-bin'
        $script:OtherDir = Join-Path $script:FixtureRoot 'other-bin'
        $script:MissingDir = Join-Path $script:FixtureRoot 'does-not-exist'

        New-Item -ItemType Directory -Path $script:DupDir -Force | Out-Null
        New-Item -ItemType Directory -Path $script:OtherDir -Force | Out-Null
    }

    # Protects PATH diagnostics without PcaiNative.dll. Detects missing-type errors
    # and lost process entries. Needs a fresh Windows PowerShell 5.1 or pwsh process.
    # Exercises Modules/PC-AI.Cleanup/Public/Get-PathDuplicates.ps1.
    It 'falls back cleanly without TypeNotFound and detects duplicate PATH entries in a fresh process' {
        $childScript = @'
param(
    [string]$ManifestPath,
    [string]$DupDir,
    [string]$OtherDir,
    [string]$MissingDir
)

$ErrorActionPreference = 'Stop'
$env:LOCALAPPDATA = $PSScriptRoot
Remove-Item Env:PCAI_DISABLE_NATIVE -ErrorAction SilentlyContinue

$typeBefore = 'PcaiNative.PcaiCore' -as [type]
if ($null -ne $typeBefore) {
    throw 'Precondition failed: PcaiNative.PcaiCore is already loaded in the fresh process.'
}

Import-Module -Name $ManifestPath -Force -ErrorAction Stop

$env:PATH = "$DupDir;$OtherDir;$DupDir\;;$MissingDir"
$result = Get-PathDuplicates -Target Both -IncludeProcess

$typeAfter = 'PcaiNative.PcaiCore' -as [type]
[PSCustomObject]@{
    TypeLoadedBefore      = ($null -ne $typeBefore)
    TypeLoadedAfter       = ($null -ne $typeAfter)
    HasUserPath           = ($null -ne $result.UserPath)
    HasMachinePath        = ($null -ne $result.MachinePath)
    HealthStatus          = $result.Summary.HealthStatus
    ProcessTotalEntries   = $result.ProcessPath.TotalEntries
    ProcessUniqueEntries  = $result.ProcessPath.UniqueEntries
    ProcessDuplicateCount = @($result.ProcessPath.Duplicates).Count
    FirstDuplicateOf      = if (@($result.ProcessPath.Duplicates).Count -gt 0) { $result.ProcessPath.Duplicates[0].DuplicateOf } else { $null }
    FirstDupTrailingSlash = if (@($result.ProcessPath.Duplicates).Count -gt 0) { [bool]$result.ProcessPath.Duplicates[0].HasTrailingSlash } else { $false }
    FirstDupOriginalValue = if (@($result.ProcessPath.Duplicates).Count -gt 0) { $result.ProcessPath.Duplicates[0].OriginalValue } else { $null }
    ProcessNonExistent    = @($result.ProcessPath.NonExistent).Count
    ProcessEmptyEntries   = $result.ProcessPath.EmptyEntries
} | ConvertTo-Json -Depth 4 -Compress
'@

        $childScriptPath = Join-Path $script:FixtureRoot 'run-child.ps1'
        [System.IO.File]::WriteAllText($childScriptPath, $childScript, [System.Text.UTF8Encoding]::new($false))

        $rawOutput = & $script:ChildPowerShell -NoProfile -NonInteractive -File $childScriptPath `
            -ManifestPath $script:CleanupManifestPath `
            -DupDir $script:DupDir `
            -OtherDir $script:OtherDir `
            -MissingDir $script:MissingDir 2>&1
        $exitCode = $LASTEXITCODE

        $exitCode | Should -Be 0 -Because ($rawOutput -join "`n")
        $stdoutText = ($rawOutput | ForEach-Object { [string]$_ }) -join "`n"
        $stdoutText | Should -Not -Match 'Unable to find type|TypeNotFound'

        $payload = $stdoutText | ConvertFrom-Json
        $payload.TypeLoadedBefore | Should -Be $false
        $payload.TypeLoadedAfter | Should -Be $false
        $payload.HasUserPath | Should -Be $true
        $payload.HasMachinePath | Should -Be $true
        $payload.HealthStatus | Should -BeIn @('Healthy', 'Needs Attention', 'Needs Cleanup')
        $payload.ProcessTotalEntries | Should -Be 4
        $payload.ProcessUniqueEntries | Should -Be 3
        $payload.ProcessDuplicateCount | Should -Be 1
        $payload.FirstDuplicateOf | Should -Be 1
        $payload.FirstDupTrailingSlash | Should -Be $true
        $payload.FirstDupOriginalValue | Should -Be "$($script:DupDir)\"
        $payload.ProcessNonExistent | Should -Be 1
        $payload.ProcessEmptyEntries | Should -Be 1
    }

    # Protects user-only diagnostics. Detects an unexpected machine scan or native
    # dependency. Needs a fresh Windows PowerShell 5.1 or pwsh process.
    # Exercises Modules/PC-AI.Cleanup/Public/Get-PathDuplicates.ps1.
    It 'supports Target User without loading PcaiNative.PcaiCore' {
        $childScript = @'
param(
    [string]$ManifestPath
)

$ErrorActionPreference = 'Stop'
$env:LOCALAPPDATA = $PSScriptRoot
Remove-Item Env:PCAI_DISABLE_NATIVE -ErrorAction SilentlyContinue

if ($null -ne ('PcaiNative.PcaiCore' -as [type])) {
    throw 'Precondition failed: PcaiNative.PcaiCore is already loaded in the fresh process.'
}

Import-Module -Name $ManifestPath -Force -ErrorAction Stop
$result = Get-PathDuplicates -Target User

[PSCustomObject]@{
    HasUserPath    = ($null -ne $result.UserPath)
    HasMachinePath = ($null -ne $result.MachinePath)
    HealthStatus   = $result.Summary.HealthStatus
} | ConvertTo-Json -Compress
'@

        $childScriptPath = Join-Path $script:FixtureRoot 'run-user-child.ps1'
        [System.IO.File]::WriteAllText($childScriptPath, $childScript, [System.Text.UTF8Encoding]::new($false))

        $rawOutput = & $script:ChildPowerShell -NoProfile -NonInteractive -File $childScriptPath `
            -ManifestPath $script:CleanupManifestPath 2>&1
        $exitCode = $LASTEXITCODE

        $exitCode | Should -Be 0 -Because ($rawOutput -join "`n")
        $payload = (($rawOutput | ForEach-Object { [string]$_ }) -join "`n") | ConvertFrom-Json
        $payload.HasUserPath | Should -Be $true
        $payload.HasMachinePath | Should -Be $false
        $payload.HealthStatus | Should -BeIn @('Healthy', 'Needs Attention', 'Needs Cleanup')
    }

    # Protects -IncludeProcess after a native core loads. Detects early returns
    # that drop the process snapshot. Needs a fresh shell with Add-Type.
    # Exercises Modules/PC-AI.Cleanup/Public/Get-PathDuplicates.ps1.
    It 'retains native persistent analysis and includes duplicate process entries only on request' {
        $childScript = @'
param([string]$ManifestPath, [string]$DupDir)
$ErrorActionPreference = 'Stop'
$env:LOCALAPPDATA = $PSScriptRoot
Remove-Item Env:PCAI_DISABLE_NATIVE -ErrorAction SilentlyContinue
Add-Type -Namespace PcaiNative -Name PcaiCore -MemberDefinition '
    public static bool IsAvailable = true;
    public static string Report;
    public static string AnalyzePathJson() { return Report; }
'
[PcaiNative.PcaiCore]::Report = '{"health_status":"Healthy","user_entries":[],"machine_entries":[],"issues":[],"duplicates":[]}'
Import-Module -Name $ManifestPath -Force -ErrorAction Stop
$env:PATH = "$DupDir;$DupDir"
$persistent = Get-PathDuplicates -Target Both
$combined = Get-PathDuplicates -Target Both -IncludeProcess
# Exercise the labels from pcai_core_lib/src/system/path.rs with the same
# counts used to classify the PowerShell summary. Preserve the raw report.
$cases = @(
    @{ health_status = 'Minor Issues'; duplicate_count = 1 }
    @{ health_status = 'NeedsAttention'; cross_duplicate_count = 1 }
    @{ health_status = 'NeedsAttention'; non_existent_count = 6 }
    @{ health_status = 'Minor Issues'; duplicate_count = 6 }
)
$checks = foreach ($case in $cases) {
    $case += @{ user_entries = @(); machine_entries = @(); issues = @(); duplicates = @() }
    [PcaiNative.PcaiCore]::Report = $case | ConvertTo-Json -Compress
    $analysis = Get-PathDuplicates -Target Both -IncludeProcess
    "$($analysis.NativeReport.health_status)/$($analysis.Summary.HealthStatus)"
}
[PSCustomObject]@{
    DefaultSummary = $persistent.Summary.HealthStatus
    Classifications = @($checks)
    NativeDefault = $persistent.NativeReport.health_status
    NativeCombined = $combined.NativeReport.health_status
    ProcessByDefault = ($null -ne $persistent.ProcessPath)
    ProcessSource = $combined.ProcessPath.Source
    Duplicates = @($combined.ProcessPath.Duplicates | ForEach-Object { $_.OriginalValue })
} | ConvertTo-Json -Compress
'@
        $childScriptPath = Join-Path $script:FixtureRoot 'run-native-child.ps1'
        [System.IO.File]::WriteAllText($childScriptPath, $childScript, [System.Text.UTF8Encoding]::new($false))
        $rawOutput = & $script:ChildPowerShell -NoProfile -NonInteractive -File $childScriptPath `
            -ManifestPath $script:CleanupManifestPath -DupDir $script:DupDir 2>&1
        $LASTEXITCODE | Should -Be 0 -Because ($rawOutput -join "`n")
        $payload = ($rawOutput -join "`n") | ConvertFrom-Json
        $payload.NativeDefault | Should -Be 'Healthy'
        $payload.NativeCombined | Should -Be 'Healthy'
        $payload.DefaultSummary | Should -Be 'Healthy'
        $payload.Classifications | Should -Be @(
            'Minor Issues/Needs Attention'
            'NeedsAttention/Needs Attention'
            'NeedsAttention/Needs Cleanup'
            'Minor Issues/Needs Cleanup'
        )
        $payload.ProcessByDefault | Should -Be $false
        $payload.ProcessSource | Should -Be 'Process'
        $payload.Duplicates | Should -HaveCount 1
        $payload.Duplicates[0] | Should -Be $script:DupDir
    }
}
