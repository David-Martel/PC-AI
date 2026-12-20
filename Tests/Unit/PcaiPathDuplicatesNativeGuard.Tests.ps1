#Requires -Version 5.1

<#
.SYNOPSIS
    Regression test proving Get-PathDuplicates falls back cleanly when PcaiNative.PcaiCore is unloaded.

.DESCRIPTION
    Executes Get-PathDuplicates in a fresh PowerShell process with PCAI_DISABLE_NATIVE unset
    so the native type guard is exercised directly against an environment without PcaiNative.dll.
#>

Describe 'Get-PathDuplicates native type guard' -Tag 'Unit', 'Cleanup', 'Fast' {
    BeforeAll {
        $script:CleanupManifestPath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\Modules\PC-AI.Cleanup\PC-AI.Cleanup.psd1')).ProviderPath
        $script:FixtureRoot = Join-Path $TestDrive 'path-dupes-guard'
        $script:DupDir = Join-Path $script:FixtureRoot 'dup-bin'
        $script:OtherDir = Join-Path $script:FixtureRoot 'other-bin'
        $script:MissingDir = Join-Path $script:FixtureRoot 'does-not-exist'

        New-Item -ItemType Directory -Path $script:DupDir -Force | Out-Null
        New-Item -ItemType Directory -Path $script:OtherDir -Force | Out-Null
    }

    It 'falls back cleanly without TypeNotFound and detects duplicate PATH entries in a fresh process' {
        $childScript = @'
param(
    [string]$ManifestPath,
    [string]$DupDir,
    [string]$OtherDir,
    [string]$MissingDir
)

$ErrorActionPreference = 'Stop'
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

        $rawOutput = & ([Environment]::ProcessPath) -NoProfile -NonInteractive -File $childScriptPath `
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

    It 'supports Target User without loading PcaiNative.PcaiCore' {
        $childScript = @'
param(
    [string]$ManifestPath
)

$ErrorActionPreference = 'Stop'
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

        $rawOutput = & ([Environment]::ProcessPath) -NoProfile -NonInteractive -File $childScriptPath `
            -ManifestPath $script:CleanupManifestPath 2>&1
        $exitCode = $LASTEXITCODE

        $exitCode | Should -Be 0 -Because ($rawOutput -join "`n")
        $payload = (($rawOutput | ForEach-Object { [string]$_ }) -join "`n") | ConvertFrom-Json
        $payload.HasUserPath | Should -Be $true
        $payload.HasMachinePath | Should -Be $false
        $payload.HealthStatus | Should -BeIn @('Healthy', 'Needs Attention', 'Needs Cleanup')
    }
}
