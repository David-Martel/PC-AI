#Requires -Version 7.0

Describe 'Maintenance NVIDIA snapshot' -Tag 'Unit', 'Portable' {
    BeforeAll {
        $fixture = Join-Path $TestDrive 'snapshot'
        $module = Join-Path $fixture 'Modules/PC-AI.Gpu'
        $null = New-Item -ItemType Directory -Path $module -Force
        $manifest = Join-Path $module 'PC-AI.Gpu.psd1'
        New-ModuleManifest -Path $manifest -RootModule 'PC-AI.Gpu.psm1' -FunctionsToExport 'Get-NvidiaSoftwareStatus'
        @'
function Get-NvidiaSoftwareStatus {
    [CmdletBinding()]
    param()
    if ($env:PCAI_SNAPSHOT_FIXTURE_ERROR -eq '1') { throw 'Invalid registry fixture' }
    if ($env:PCAI_SNAPSHOT_FIXTURE_ERROR -eq '2') { return }
    # Match GitHub's inherited native probe status on a runner without hardware.
    $global:LASTEXITCODE = 1
    [pscustomobject]@{ ComponentId = 'cuda'; Status = 'NotInstalled' }
}
'@ | Set-Content -LiteralPath (Join-Path $module 'PC-AI.Gpu.psm1')

        $workflow = Get-Content -Raw (Join-Path $PSScriptRoot '../../.github/workflows/maintenance.yml')
        $step = [regex]::Match($workflow, '(?ms)^      - name: NVIDIA Software Status Snapshot\r?\n.*?^        run: \|\r?\n(?<script>.*?)(?=^      - name: )').Groups['script'].Value
        if ([string]::IsNullOrWhiteSpace($step)) { throw 'Maintenance snapshot workflow step not found' }
        $script:runner = Join-Path $fixture 'Run-Snapshot.ps1'
        $script:report = Join-Path $fixture 'Reports/nvidia-status-snapshot.json'
        $body = @'
param([ValidateSet(0, 1, 2)][int]$ProviderResult = 0)
$ErrorActionPreference = 'Stop'
$env:PCAI_SNAPSHOT_FIXTURE_ERROR = [string]$ProviderResult
Set-Location $PSScriptRoot
'@ + "`n" + $step + "`nif (Test-Path variable:LASTEXITCODE) { exit `$LASTEXITCODE }"
        $body | Set-Content -LiteralPath $script:runner
        $script:pwsh = (Get-Process -Id $PID).Path
    }

    BeforeEach {
        Remove-Item -LiteralPath $script:report -ErrorAction SilentlyContinue
    }

    # Protects the weekly evidence on hosted runners without NVIDIA software.
    # Detects stale native exit status when the actual workflow wrote a valid report.
    # Needs profile-free pwsh and a fake PC-AI.Gpu module; see maintenance.yml's snapshot step.
    It 'publishes an absent component as data and exits successfully' {
        $output = & $script:pwsh -NoProfile -NonInteractive -File $script:runner 2>&1
        $exitCode = $LASTEXITCODE
        $status = Get-Content -Raw -LiteralPath $script:report | ConvertFrom-Json
        $status.ComponentId | Should -Be 'cuda'
        $status.Status | Should -Be 'NotInstalled'
        $exitCode | Should -Be 0 -Because ($output -join ' ')
    }

    # Protects snapshot integrity when the provider cannot read its registry.
    # Detects an actual provider failure being relabeled as missing GPU hardware.
    # Needs the same real workflow step and a deliberately failing fake provider.
    It 'fails visibly when the provider throws instead of writing a hardware placeholder' {
        $output = & $script:pwsh -NoProfile -NonInteractive -File $script:runner -ProviderResult 1 2>&1
        $LASTEXITCODE | Should -Not -Be 0
        $output -join ' ' | Should -Match 'Invalid registry fixture'
        Test-Path -LiteralPath $script:report | Should -BeFalse
    }

    # Protects against a snapshot with no registry coverage even when the provider emits no error.
    # Needs the same workflow and an empty registry response from the staged provider.
    It 'fails a snapshot with no component results before creating the artifact' {
        $output = & $script:pwsh -NoProfile -NonInteractive -File $script:runner -ProviderResult 2 2>&1
        $LASTEXITCODE | Should -Not -Be 0
        $output -join ' ' | Should -Match 'returned no components'
        Test-Path -LiteralPath $script:report | Should -BeFalse
    }
}
