#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

Describe 'Stale artifact sweep CLI preview' -Tag 'Portable' {
    BeforeAll {
        $script:entrypoint = Join-Path $TestDrive 'Invoke-StaleArtifactSweep.ps1'
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot '../../Tools/SystemScripts/Machine/Invoke-StaleArtifactSweep.ps1') -Destination $script:entrypoint
        @'
function Remove-StaleArtifact {
    [CmdletBinding(SupportsShouldProcess)]
    param($Items, $Roots, $TempPaths, $MinAgeDays, $TempMinAgeDays, $LogPath)
    # Model a module with its own preference scope and require the caller to bind WhatIf.
    $WhatIfPreference = $PSBoundParameters.ContainsKey('WhatIf') -and [bool]$PSBoundParameters['WhatIf']
    foreach ($item in $Items) {
        $outcome = if ($PSBoundParameters['Confirm']) { 'confirm-requested' }
        elseif ($PSCmdlet.ShouldProcess($item.Path, 'Apply fixture')) { 'would-mutate' }
        else { 'whatif' }
        [pscustomobject]@{ Result = $outcome; FreedGB = 0 }
    }
}
# The real module also exports its path-chain check, which the CLI uses for the log destination; the fixture accepts any path.
function Test-SweepPathChain { param([string]$Path) $true }
Export-ModuleMember -Function Remove-StaleArtifact, Test-SweepPathChain
'@ | Set-Content -LiteralPath (Join-Path $TestDrive 'StaleArtifactSweep.psm1')

        $script:plan = Join-Path $TestDrive 'report.json'
        @{
            schema = 'pcai.stale-sweep/1'
            generatedUtc = [datetime]::UtcNow.ToString('o')
            host = $env:COMPUTERNAME
            items = @(@{ Class = 'regenerable'; Category = 'BuildOutput'; Path = (Join-Path $TestDrive 'fixture-target') })
        } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $script:plan
        $script:exe = (Get-Process -Id $PID).Path

        function Invoke-FixtureSweep {
            param([string]$ReportDirectory, [switch]$Preview, [switch]$RequireConfirmation)
            $arguments = @('-NoProfile', '-NonInteractive', '-File', $script:entrypoint, '-Mode', 'Apply', '-Roots', $TestDrive, '-ReportPath', $script:plan, '-ReportDir', $ReportDirectory)
            if ($Preview) { $arguments += '-WhatIf' }
            if ($RequireConfirmation) { $arguments += '-Confirm' }
            $previousLocalAppData = $env:LOCALAPPDATA
            try {
                $env:LOCALAPPDATA = $TestDrive
                $output = & $script:exe @arguments 2>&1 | Out-String
                [pscustomobject]@{ ExitCode = $LASTEXITCODE; Output = $output }
            } finally {
                $env:LOCALAPPDATA = $previousLocalAppData
            }
        }
    }

    # Protects: the Apply preview contract across module scopes.
    # Detects: missing explicit WhatIf binding or log creation for an eligible preview item.
    # Needs: a child pwsh process, a TestDrive report, and the non-mutating module fixture.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-StaleArtifactSweep.ps1
    It 'forwards Apply WhatIf across the module boundary without creating logs' {
        # Exercise the real CLI against a fixture that reaches ShouldProcess and performs no removal.
        $previewDirectory = Join-Path $TestDrive 'preview-logs'
        $preview = Invoke-FixtureSweep -ReportDirectory $previewDirectory -Preview
        $preview.ExitCode | Should -Be 0
        $preview.Output | Should -Match '(?m)^whatif\s+n=\s*1\b'
        $preview.Output | Should -Not -Match '(?m)^would-mutate\s+n='
        Test-Path -LiteralPath $previewDirectory | Should -BeFalse

        $apply = Invoke-FixtureSweep -ReportDirectory (Join-Path $TestDrive 'ordinary-logs')
        $apply.ExitCode | Should -Be 0
        $apply.Output | Should -Match '(?m)^would-mutate\s+n=\s*1\b'
    }

    # Protects: Apply makes no filesystem write before there is something to confirm.
    # Detects: the CLI creating the log directory unconditionally (with Confirm forced off) before any item is considered.
    # Needs: a child pwsh, a TestDrive report with no eligible item and the non-mutating module fixture.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-StaleArtifactSweep.ps1
    It 'creates no log directory when the report holds nothing eligible' {
        $noneReport = Join-Path $TestDrive 'none.json'
        @{
            schema = 'pcai.stale-sweep/1'; generatedUtc = [datetime]::UtcNow.ToString('o'); host = $env:COMPUTERNAME
            items = @(@{ Class = 'protected'; Category = 'BuildOutput'; Path = (Join-Path $TestDrive 'kept') })
        } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $noneReport
        $logs = Join-Path $TestDrive 'never-made-logs'
        $previous = $env:LOCALAPPDATA
        try {
            $env:LOCALAPPDATA = $TestDrive
            $out = & $script:exe -NoProfile -NonInteractive -File $script:entrypoint -Mode Apply -Roots $TestDrive -ReportPath $noneReport -ReportDir $logs 2>&1 | Out-String
            $code = $LASTEXITCODE
        } finally { $env:LOCALAPPDATA = $previous }
        $code | Should -Be 0 -Because $out
        Test-Path -LiteralPath $logs | Should -BeFalse
    }

    # Protects: an explicit operator request to confirm each Apply action.
    # Detects: the CLI overriding Confirm with a false value before calling the remover.
    # Needs: child pwsh, a TestDrive report and a module fixture that records intent without prompting or deleting.
    # Breadcrumb: Tools/SystemScripts/Machine/Invoke-StaleArtifactSweep.ps1
    It 'forwards an explicit Apply Confirm to the removal command' {
        $apply = Invoke-FixtureSweep -ReportDirectory (Join-Path $TestDrive 'confirmation-logs') -RequireConfirmation
        $apply.ExitCode | Should -Be 0 -Because $apply.Output
        $apply.Output | Should -Match '(?m)^confirm-requested\s+n=\s*1\b'
        $apply.Output | Should -Not -Match '(?m)^would-mutate\s+n='
    }
}
