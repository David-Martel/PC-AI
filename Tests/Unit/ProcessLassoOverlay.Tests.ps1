#Requires -Version 7.0

BeforeAll {
    $repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
    $sourceModules = Join-Path $repoRoot 'Modules'
    $script:SourceManifest = Join-Path $sourceModules 'PC-AI.Acceleration/PC-AI.Acceleration.psd1'
    $script:UnrelatedDirectory = (New-Item -ItemType Directory -Path (Join-Path $TestDrive 'unrelated directory')).FullName
    $copiedModules = (New-Item -ItemType Directory -Path (Join-Path $TestDrive 'copied modules')).FullName
    foreach ($moduleName in @('PC-AI.Acceleration', 'PC-AI.Common')) {
        Copy-Item -LiteralPath (Join-Path $sourceModules $moduleName) -Destination $copiedModules -Recurse
    }
    $script:CopiedManifest = Join-Path $copiedModules 'PC-AI.Acceleration/PC-AI.Acceleration.psd1'
    $script:CopiedCommonModule = Join-Path $copiedModules 'PC-AI.Common/PC-AI.Common.psm1'
    $script:ProfileRoot = Join-Path $TestDrive 'machine [profile]'
    $script:MissingProfileRoot = Join-Path $TestDrive 'machine without profile'
    foreach ($configurationRoot in @($script:ProfileRoot, $script:MissingProfileRoot)) {
        $configDirectory = (New-Item -ItemType Directory -Path (Join-Path $configurationRoot 'Config') -Force).FullName
        '# Fixture checkout marker' | Set-Content -LiteralPath (Join-Path $configurationRoot 'PC-AI.ps1')
        '{}' | Set-Content -LiteralPath (Join-Path $configDirectory 'llm-config.json')
    }
    $script:FixtureProfile = Join-Path $script:ProfileRoot 'Config/process-lasso.ai-dev-workstation.json'
    @'
{
    "processClasses": {
        "fixture": {
            "match": ["fixture-worker.exe"],
            "intent": {
                "excludeFromProBalance": true,
                "disableEfficiencyMode": true,
                "defaultPriority": "below normal"
            }
        }
    }
}
'@ | Set-Content -LiteralPath $script:FixtureProfile

    $script:OverlayProbe = Join-Path $TestDrive 'process-lasso-overlay-caller.ps1'
    @'
param($Manifest, $WorkingDirectory, $ProfileRoot, $CommonModule, $ProfilePath, $OutputPath, [switch]$ContinueOnError)
if (-not $ContinueOnError) { $ErrorActionPreference = 'Stop' }
$env:PSModulePath = Join-Path $PSHOME 'Modules'
$env:PCAI_CACHE_PROVIDER = 'memory'
$env:PCAI_ROOT = $ProfileRoot
Set-Location -LiteralPath $WorkingDirectory
if ($CommonModule) { Import-Module $CommonModule }
Import-Module $Manifest
$overlayParameters = @{ PassThru = $true }
if ($ProfilePath) { $overlayParameters.ProfilePath = $ProfilePath }
if ($OutputPath) { $overlayParameters.OutputPath = $OutputPath }
PC-AI.Acceleration\New-ProcessLassoOverlay @overlayParameters
'@ | Set-Content -LiteralPath $script:OverlayProbe

    function Invoke-OverlayProbe {
        param([string]$Manifest, [string[]]$Options = @())
        $probeArguments = @('-Manifest', $Manifest, '-WorkingDirectory', $script:UnrelatedDirectory) + $Options
        $output = & (Get-Process -Id $PID).Path -NoLogo -NoProfile -File $script:OverlayProbe @probeArguments 2>&1
        [pscustomobject]@{ ExitCode = $LASTEXITCODE; Text = $output -join [char]10 }
    }
}

Describe 'Process Lasso overlay profile resolution' -Tag 'Unit', 'Portable', 'Acceleration' {
    # Protects: the source module's default profile and its useful INI output.
    # Detects: searching above the checkout or using the caller's working directory.
    # Needs: PowerShell 7, Pester 5 or later and the checked-in default JSON profile.
    # Breadcrumb: Modules/PC-AI.Acceleration/Public/New-ProcessLassoOverlay.ps1
    It 'generates the source profile overlay from an unrelated working directory' {
        $result = Invoke-OverlayProbe -Manifest $script:SourceManifest
        $result.ExitCode | Should -Be 0 -Because $result.Text
        $result.Text | Should -Match '(?m)^\[OutOfControlProcessRestraint\]$'
        $result.Text | Should -Match '(?m)^OocExclusions=[^\r\n]*\baudiodg\.exe\b'
        $result.Text | Should -Match '(?m)^EfficiencyMode=[^\r\n]*\bpwsh\.exe,0\b'
    }

    # Protects: use of the selected machine profile by the copied Acceleration module.
    # Detects: path arithmetic from a relocated module and silent fallback to another policy.
    # Needs: PowerShell 7, Pester 5 or later and disposable module/profile copies.
    # Breadcrumb: Modules/PC-AI.Acceleration/Public/New-ProcessLassoOverlay.ps1
    It 'uses the selected machine profile when the copied module runs <Layout>' -ForEach @(
        @{ Layout = 'standalone'; UseCommon = $false }
        @{ Layout = 'with PC-AI.Common'; UseCommon = $true }
    ) {
        $options = @('-ProfileRoot', $script:ProfileRoot)
        if ($UseCommon) { $options += @('-CommonModule', $script:CopiedCommonModule) }
        $result = Invoke-OverlayProbe -Manifest $script:CopiedManifest -Options $options
        $result.ExitCode | Should -Be 0 -Because $result.Text
        $result.Text | Should -Match '(?m)^OocExclusions=fixture-worker\.exe$'
        $result.Text | Should -Match '(?m)^EfficiencyMode=fixture-worker\.exe,0$'
        $result.Text | Should -Match '(?m)^DefaultPriorities=fixture-worker\.exe,below normal$'
    }

    # Protects: caller-selected ProfilePath precedence and the output file contract.
    # Detects: resolving a bad default root before reading an explicit profile or losing the INI payload.
    # Needs: PowerShell 7, Pester 5 or later and disposable input/output fixtures.
    # Breadcrumb: Modules/PC-AI.Acceleration/Public/New-ProcessLassoOverlay.ps1
    It 'uses the explicit literal profile and writes the same overlay to the requested file' {
        $outputPath = Join-Path $TestDrive 'rendered overlay.ini'
        $result = Invoke-OverlayProbe -Manifest $script:CopiedManifest -Options @(
            '-ProfileRoot', (Join-Path $TestDrive 'invalid config root'),
            '-CommonModule', $script:CopiedCommonModule,
            '-ProfilePath', $script:FixtureProfile,
            '-OutputPath', $outputPath
        )
        $result.ExitCode | Should -Be 0 -Because $result.Text
        $result.Text | Should -Match '(?m)^DefaultPriorities=fixture-worker\.exe,below normal$'
        ((Get-Content -LiteralPath $outputPath) -join [char]10) | Should -BeExactly $result.Text
    }

    # Protects: failure of profile reads and parsing before any overlay is published.
    # Detects: an absent or malformed profile producing an empty policy under Continue.
    # Needs: PowerShell 7, Pester 5 or later and disposable input/output fixtures.
    # Breadcrumb: Modules/PC-AI.Acceleration/Public/New-ProcessLassoOverlay.ps1
    It 'rejects <Defect> before writing the output file under Continue' -ForEach @(
        @{ Defect = 'a missing selected default'; Name = 'missing'; Json = $null; ErrorText = 'process-lasso.ai-dev-workstation.json' }
        @{ Defect = 'malformed JSON'; Name = 'syntax'; Json = '{"processClasses":'; ErrorText = 'ConvertFrom-Json' }
        @{ Defect = 'a profile missing its rule object'; Name = 'rules'; Json = '{"version":"1.0.0"}'; ErrorText = 'processClasses' }
    ) {
        $outputPath = Join-Path $TestDrive "$Name.ini"
        $options = @('-ProfileRoot', $script:MissingProfileRoot, '-CommonModule', $script:CopiedCommonModule, '-ContinueOnError', '-OutputPath', $outputPath)
        if ($null -ne $Json) {
            $invalidFile = Join-Path $TestDrive "$Name.json"
            $Json | Set-Content -LiteralPath $invalidFile
            $options += @('-ProfilePath', $invalidFile)
        }
        $result = Invoke-OverlayProbe -Manifest $script:CopiedManifest -Options $options
        Test-Path -LiteralPath $outputPath | Should -BeFalse -Because $result.Text
        $result.ExitCode | Should -Be 1 -Because $result.Text
        $result.Text | Should -Match ([regex]::Escape($ErrorText))
    }
}
