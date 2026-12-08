BeforeDiscovery {
    $cargoToolsHostRequested = $IsWindows -and $env:PCAI_TEST_CARGOTOOLS -eq '1'
}

Describe 'PC-AI CargoTools routing' -Tag 'Unit', 'CargoTools', 'Fast', 'Portable' {
    BeforeAll {
        $tools = Join-Path $PSScriptRoot '../../Tools'
        $stage = Join-Path $TestDrive 'staged build'
        $script:fixtureProject = Join-Path $stage 'project directory'
        $moduleDir = Join-Path $stage 'module/CargoTools'
        $null = New-Item -ItemType Directory -Path $script:fixtureProject, $moduleDir -Force
        Copy-Item -LiteralPath @((Join-Path $tools 'Invoke-RustBuild.ps1'), (Join-Path $tools 'PcaiModuleBootstrap.ps1')) -Destination $stage
        New-ModuleManifest -Path (Join-Path $moduleDir 'CargoTools.psd1') -RootModule 'CargoTools.psm1' -ModuleVersion '1.0.0' -FunctionsToExport 'Invoke-CargoWrapper'
        @'
function Invoke-CargoWrapper {
    [Console]::WriteLine('WRAPPER=' + (ConvertTo-Json -InputObject @($args) -Compress))
    [Console]::WriteLine('WORKDIR=' + (Get-Location).Path)
    if ($args -contains 'fail') { return 37 }
    return 0
}
'@ | Set-Content -LiteralPath (Join-Path $moduleDir 'CargoTools.psm1')

        $script:fixtureRunner = Join-Path $stage 'Run-Fixture.ps1'
        @'
param([switch]$SelectModule, [switch]$FailWrapper)
$env:PSModulePath = Join-Path $PSHOME 'Modules'
$env:PCAI_MODULE_INSTALL_ROOT = Join-Path $PSScriptRoot 'empty install root'
$env:USERPROFILE = $PSScriptRoot
foreach ($name in 'CARGOTOOLS_MANIFEST', 'CARGOTOOLS_MODULE_MANIFEST', 'CARGOTOOLS_SOURCE_ROOT', 'CARGOTOOLS_MODULE_ROOT') {
    [Environment]::SetEnvironmentVariable($name, $null, 'Process')
}
if ($SelectModule) {
    $env:CARGOTOOLS_MANIFEST = Join-Path $PSScriptRoot 'module/CargoTools/CargoTools.psd1'
}
function Get-Command {
    param($Name, $ErrorAction)
    switch ($Name) {
        'cl.exe' { return }
        'cargo' { return [pscustomobject]@{ Path = 'Invoke-FixtureCargo' } }
        default { Microsoft.PowerShell.Core\Get-Command @PSBoundParameters }
    }
}
function Invoke-FixtureCargo {
    [Console]::WriteLine('NATIVE=' + (ConvertTo-Json -InputObject @($args) -Compress))
    $global:LASTEXITCODE = 0
}
$arguments = if ($FailWrapper) { @('check', 'fail') } else { @('check', '--locked') }
& (Join-Path $PSScriptRoot 'Invoke-RustBuild.ps1') -Path (Join-Path $PSScriptRoot 'project directory') -CargoArgs $arguments
exit $LASTEXITCODE
'@ | Set-Content -LiteralPath $script:fixtureRunner
        $script:fixturePwsh = Join-Path $PSHOME $(if ($IsWindows) { 'pwsh.exe' } else { 'pwsh' })
    }

    Context 'Windows build without preloaded MSVC' -Skip:(-not $IsWindows) {
        # Protects: the selected CargoTools module owns Windows toolchain initialization.
        # Detects: a profile-free shell bypassing CargoTools and invoking native Cargo instead.
        # Needs: PowerShell 7 on Windows and an isolated staged module, with cl.exe hidden by the fixture.
        # Breadcrumb: Tools/Invoke-RustBuild.ps1 and Tools/PcaiModuleBootstrap.ps1.
        It 'invokes the selected wrapper in the requested project when cl.exe is absent' {
            $output = @(& $script:fixturePwsh -NoProfile -NonInteractive -File $script:fixtureRunner -SelectModule)
            $LASTEXITCODE | Should -Be 0
            $output | Should -Contain 'WRAPPER=["check","--locked"]'
            $output | Should -Contain "WORKDIR=$script:fixtureProject"
            ($output -join [Environment]::NewLine) | Should -Not -Match '(?m)^NATIVE='
        }

        # Protects: wrapper integer failures reach a caller even when a native process did not set LASTEXITCODE.
        # Detects: reporting a fixture build as successful after its selected wrapper returned 37.
        # Needs: PowerShell 7 on Windows and a staged module with a known failing argument.
        # Breadcrumb: Tools/Invoke-RustBuild.ps1.
        It 'propagates a wrapper failure and runs the selected wrapper exactly once' {
            $output = @(& $script:fixturePwsh -NoProfile -NonInteractive -File $script:fixtureRunner -SelectModule -FailWrapper)
            $LASTEXITCODE | Should -Be 37
            @($output | Where-Object { $_ -eq 'WRAPPER=["check","fail"]' }).Count | Should -Be 1
        }
    }

    # Protects: machines without a CargoTools install can still invoke native Cargo.
    # Detects: broken fallback or a fixture reporting wrapper success regardless of the observed route.
    # Needs: PowerShell 7 and an isolated module path with an inert native Cargo recorder.
    # Breadcrumb: Tools/Invoke-RustBuild.ps1 and Tools/PcaiModuleBootstrap.ps1.
    It 'uses native Cargo when no usable module is present' {
        $output = @(& $script:fixturePwsh -NoProfile -NonInteractive -File $script:fixtureRunner)
        $LASTEXITCODE | Should -Be 0
        $output | Should -Contain 'NATIVE=["check","--locked"]'
        ($output -join [Environment]::NewLine) | Should -Not -Match '(?m)^WRAPPER='
    }

    # Protects: non-Windows hosts run native Cargo even with staged Windows module configuration.
    # Detects: loading a Windows toolchain wrapper when the configured manifest is visible from Linux.
    # Needs: PowerShell 7 on a non-Windows host and the staged module.
    # Breadcrumb: Tools/Invoke-RustBuild.ps1.
    It 'uses native Cargo on a non-Windows host with a configured CargoTools manifest' -Skip:$IsWindows {
        $output = @(& $script:fixturePwsh -NoProfile -NonInteractive -File $script:fixtureRunner -SelectModule)
        $LASTEXITCODE | Should -Be 0
        $output | Should -Contain 'NATIVE=["check","--locked"]'
        ($output -join [Environment]::NewLine) | Should -Not -Match '(?m)^WRAPPER='
    }
}

Describe 'Installed CargoTools smoke' -Tag 'Integration', 'CargoTools', 'HostToolchain' -Skip:(-not $cargoToolsHostRequested) {
    # Protects: an explicitly requested Windows host probe exercises its real CargoTools and Rust installations.
    # Detects: missing module, MSVC initialization failure or wrapper arguments going to native Cargo.
    # Needs: PowerShell 7 on Windows, CargoTools, Rust, installed MSVC and PCAI_TEST_CARGOTOOLS=1.
    # Breadcrumb: Tools/Invoke-RustBuild.ps1 and Tools/PcaiModuleBootstrap.ps1.
    It 'reports a real Cargo version through PC-AI from a profile-free shell' {
        $repoRoot = Join-Path $PSScriptRoot '../..'
        $file = Join-Path $repoRoot 'Tools/Invoke-RustBuild.ps1'
        $project = Join-Path $repoRoot 'Native/pcai_core'
        $pwsh = Join-Path $PSHOME 'pwsh.exe'
        $output = @(& $pwsh -NoProfile -NonInteractive -File $file -Path $project --raw --version)
        $LASTEXITCODE | Should -Be 0
        ($output -join [Environment]::NewLine) | Should -Match '(?m)^cargo \d+\.\d+\.\d+\b'
    }
}
