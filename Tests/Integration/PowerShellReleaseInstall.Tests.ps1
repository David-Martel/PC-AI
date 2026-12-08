#Requires -Version 7.0

param([string]$ReleaseZip = $env:PCAI_RELEASE_ZIP)

BeforeAll {
    function Invoke-ReleaseTestChild {
        param([string[]]$Argument, [string]$ProfileRoot)

        $start = [Diagnostics.ProcessStartInfo]::new((Join-Path $PSHOME 'pwsh.exe'))
        $start.UseShellExecute = $false
        $start.RedirectStandardOutput = $true
        $start.RedirectStandardError = $true
        $start.WorkingDirectory = $ProfileRoot
        $start.Environment['USERPROFILE'] = $ProfileRoot
        $start.Environment['LOCALAPPDATA'] = Join-Path $ProfileRoot 'LocalAppData'
        $start.Environment['PSModulePath'] = Join-Path $PSHOME 'Modules'
        foreach ($value in @('-NoLogo', '-NoProfile', '-NonInteractive') + $Argument) {
            $start.ArgumentList.Add($value)
        }

        $child = [Diagnostics.Process]::Start($start)
        try {
            $stdout = $child.StandardOutput.ReadToEndAsync()
            $stderr = $child.StandardError.ReadToEndAsync()
            if (-not $child.WaitForExit(60000)) {
                $child.Kill($true)
                throw 'The packaged PowerShell release test process timed out.'
            }
            [pscustomobject]@{
                ExitCode = $child.ExitCode
                Output = $stdout.GetAwaiter().GetResult()
                Error = $stderr.GetAwaiter().GetResult()
            }
        } finally {
            $child.Dispose()
        }
    }
}

Describe 'Published PowerShell release ZIP' -Tag 'Integration', 'Windows' {
    # Protects an operator's configuration and recovery path during a normal upgrade.
    # Detects lost settings, missing defaults, stale files, and publication with invalid configuration.
    # Needs Windows, pwsh, and the ZIP produced by the release workflow. Uses a TestDrive profile.
    # Breadcrumb: .github/workflows/release.yml (Build Release Package), Tools/Install-PcaiReleaseModule.ps1.
    It 'installs and upgrades the extracted module while preserving configuration and the prior payload' {
        if (-not $IsWindows -or -not $ReleaseZip) {
            Set-ItResult -Skipped -Because 'The Windows release package produced by Build Release Package is required.'
            return
        }

        $extractRoot = Join-Path $TestDrive 'extracted archive'
        Expand-Archive -LiteralPath $ReleaseZip -DestinationPath $extractRoot
        $packages = @(Get-ChildItem -LiteralPath $extractRoot -Directory)
        $packages.Count | Should -Be 1
        $packageRoot = $packages[0].FullName
        $installer = Join-Path $packageRoot 'Install.ps1'
        $sourceManifest = Join-Path $packageRoot 'PC-AI/PC-AI.psd1'
        $sourceVersion = (Import-PowerShellDataFile -LiteralPath $sourceManifest).ModuleVersion
        $testProfileRoot = Join-Path $TestDrive 'isolated profile'
        [IO.Directory]::CreateDirectory($testProfileRoot) | Out-Null
        $moduleRoot = Join-Path $testProfileRoot 'LocalAppData/PowerShell/Modules'
        $installed = Join-Path $moduleRoot 'PC-AI'
        $manifest = Join-Path $installed 'PC-AI.psd1'
        $installArguments = @('-File', $installer, '-Target', 'LocalAppData')

        $plan = Invoke-ReleaseTestChild -Argument ($installArguments + '-DryRun') -ProfileRoot $testProfileRoot
        $plan.ExitCode | Should -Be 0 -Because $plan.Error
        $plan.Output | Should -Match '\bDryRun\b'
        Test-Path -LiteralPath $moduleRoot | Should -BeFalse

        $fresh = Invoke-ReleaseTestChild -Argument $installArguments -ProfileRoot $testProfileRoot
        $fresh.ExitCode | Should -Be 0 -Because $fresh.Error
        (Import-PowerShellDataFile -LiteralPath $manifest).ModuleVersion | Should -BeExactly $sourceVersion

        $config = Join-Path $installed 'Config'
        $localConfig = Join-Path $config 'operator-local.json'
        $defaultConfigName = 'pcai-tooling-benchmarks.json'
        $installedDefaults = Join-Path $config $defaultConfigName
        $sourceConfig = Join-Path $packageRoot "PC-AI/Config/$defaultConfigName"
        $sourceDefaultsHash = (Get-FileHash -LiteralPath $sourceConfig).Hash
        $originalDefaults = Get-Content -LiteralPath $sourceConfig -Raw | ConvertFrom-Json -AsHashtable
        $originalDefaults.suites.quick.Count | Should -BeGreaterThan 0
        [IO.File]::WriteAllText($localConfig, '{"owner":"fixture"}')
        [IO.File]::WriteAllText($installedDefaults, '{"suites":{"quick":["fixture-local-case"]}}')
        [IO.File]::WriteAllText((Join-Path $installed 'retired.txt'), 'prior payload')

        $upgrade = Invoke-ReleaseTestChild -Argument $installArguments -ProfileRoot $testProfileRoot
        $upgrade.ExitCode | Should -Be 0 -Because $upgrade.Error
        Test-Path -LiteralPath $localConfig -PathType Leaf | Should -BeTrue -Because 'the operator added this configuration before the upgrade'
        (Get-Content -LiteralPath $localConfig -Raw | ConvertFrom-Json).owner | Should -BeExactly 'fixture'
        $merged = Get-Content -LiteralPath $installedDefaults -Raw | ConvertFrom-Json -AsHashtable
        $merged.suites.quick | Should -BeExactly 'fixture-local-case'
        ($merged.suites.default -join '|') | Should -BeExactly ($originalDefaults.suites.default -join '|')
        (Get-FileHash -LiteralPath $sourceConfig).Hash | Should -BeExactly $sourceDefaultsHash
        Test-Path -LiteralPath (Join-Path $installed 'retired.txt') | Should -BeFalse
        $backups = @(Get-ChildItem -LiteralPath (Join-Path $moduleRoot '.pcai-module-backups') -Directory)
        $priorPayload = @($backups | ForEach-Object { Join-Path $_.FullName 'PC-AI/retired.txt' } | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf })
        $priorPayload.Count | Should -Be 1
        [IO.File]::ReadAllText($priorPayload[0]) | Should -BeExactly 'prior payload'

        $probe = Join-Path $testProfileRoot 'Test-InstalledRelease.ps1'
        [IO.File]::WriteAllText($probe, @'
param([string]$Manifest, [string]$Validator)
$ErrorActionPreference = 'Stop'
$validation = . $Validator -ReleaseModulePath $Manifest
if (-not $validation.Passed) { throw "Missing installed exports: $($validation.MissingCommands -join ', ')" }
$release = Get-PcaiReleaseInfo
[pscustomobject]@{ Root = $release.ModuleRoot; Config = $release.ConfigPath; Exports = $validation.RequiredCommands } | ConvertTo-Json -Compress
'@)
        $validator = Join-Path $PSScriptRoot '../../Tools/Test-PcaiReleaseModule.ps1'
        $loaded = Invoke-ReleaseTestChild -Argument @('-File', $probe, '-Manifest', $manifest, '-Validator', [IO.Path]::GetFullPath($validator)) -ProfileRoot $testProfileRoot
        $loaded.ExitCode | Should -Be 0 -Because $loaded.Error
        $observed = $loaded.Output.Trim() | ConvertFrom-Json
        $observed.Root | Should -BeExactly $installed
        $observed.Config | Should -BeExactly $config
        $observed.Exports | Should -BeGreaterThan 0

        $manifestHash = (Get-FileHash -LiteralPath $manifest).Hash
        [IO.File]::WriteAllText($localConfig, '[]')
        $rejected = Invoke-ReleaseTestChild -Argument $installArguments -ProfileRoot $testProfileRoot
        $rejected.ExitCode | Should -Not -Be 0
        $rejected.Error | Should -Match 'Config JSON must have an object root'
        (Get-FileHash -LiteralPath $manifest).Hash | Should -BeExactly $manifestHash
        [IO.File]::ReadAllText($localConfig) | Should -BeExactly '[]'
        @(Get-ChildItem -LiteralPath (Join-Path $moduleRoot '.pcai-module-backups') -Directory).Count | Should -Be $backups.Count
        [IO.File]::ReadAllText($priorPayload[0]) | Should -BeExactly 'prior payload'
    }
}
