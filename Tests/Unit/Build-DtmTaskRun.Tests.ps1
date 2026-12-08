#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

# Why this file exists: `dotnet publish -p:PublishAot=true` for dtm-task-run fails on a normal shell,
# because the ILCompiler targets look for vswhere.exe on PATH and the Visual Studio Installer folder is
# not there. The failure surfaces as `link.exe ... exited with code 123`, which reads like a broken
# toolchain. Tools/Build-DtmTaskRun.ps1 supplies the folder for the publish only. The integration case
# below is the real regression test: it removes vswhere from PATH, proves the plain publish fails
# (positive control: otherwise "the script succeeds" would hold on a machine that never needed it),
# then proves the script succeeds and produces a GUI-subsystem exe. Needs Windows with the Visual
# Studio C++ toolset; it is skipped elsewhere. Related: docs/scheduled-tasks/LAUNCHER.md.

BeforeDiscovery {
    $script:HasToolset = $false
    $installer = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if ($IsWindows -and (Test-Path -LiteralPath $installer) -and (Get-Command dotnet -ErrorAction SilentlyContinue)) {
        $found = @(& $installer -latest -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
        $script:HasToolset = ($found.Count -gt 0 -and -not [string]::IsNullOrWhiteSpace($found[0]))
    }
}

BeforeAll {
    $script:Tool = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'Tools\Build-DtmTaskRun.ps1'
    $script:Installer = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer'
    function Invoke-Tool([string]$ArgText) { & ([scriptblock]::Create("& '$($script:Tool)' $ArgText")) }
    # PATH without any directory that holds vswhere.exe: how a plain agent shell or task looks.
    function Get-PathWithoutVsWhere {
        ($env:PATH -split ';' | Where-Object { $_ -and -not (Test-Path -LiteralPath (Join-Path $_ 'vswhere.exe')) }) -join ';'
    }
}

Describe 'Build-DtmTaskRun CLI contract' {
    BeforeEach {
        # Anything that would start the build. None may run in these tests.
        Mock dotnet { throw 'dotnet must not run in a preview' }
    }

    It 'prints help for <Flag> and starts nothing' -ForEach @(
        @{ Flag = '-h' }; @{ Flag = '--help' }; @{ Flag = '-Help' }
    ) {
        $out = (Invoke-Tool $Flag) -join "`n"
        $out | Should -Match 'SYNOPSIS'
        $out | Should -Match 'vswhere'
        Should -Invoke dotnet -Times 0 -Exactly
    }

    It 'rejects an explicit -VsWherePath that does not exist, with an actionable message' {
        { Invoke-Tool "-VsWherePath '$(Join-Path $TestDrive 'nope\vswhere.exe')' -DryRun" } | Should -Throw '*vswhere.exe not found*'
    }

    It 'rejects unknown arguments' {
        { Invoke-Tool '-DryRun --frobnicate' } | Should -Throw '*Unknown arguments*'
    }

    It 'previews with <Flag>: plans the publish, writes nothing, starts no build' -ForEach @(
        @{ Flag = '-DryRun' }; @{ Flag = '--DryRun' }
    ) -Skip:(-not $script:HasToolset) {
        $out = Join-Path $TestDrive 'aot-out'
        $plan = Invoke-Tool "-OutputDirectory '$out' $Flag"
        $plan.DryRun | Should -BeTrue
        $plan.PublishCommand | Should -Match 'PublishAot=true'
        $plan.PublishCommand | Should -Match '-r win-x64'
        Test-Path -LiteralPath $out | Should -BeFalse
        Should -Invoke dotnet -Times 0 -Exactly
    }

    It 'plans to add the Installer folder when vswhere is not on PATH, and nothing when it is (positive control)' -Skip:(-not $script:HasToolset) {
        $saved = $env:PATH
        try {
            $env:PATH = Get-PathWithoutVsWhere
            $without = Invoke-Tool '-DryRun'
            $env:PATH = "$script:Installer;$env:PATH"
            $with = Invoke-Tool '-DryRun'
        }
        finally { $env:PATH = $saved }
        $without.PathPrepend | Should -Be $script:Installer
        $with.PathPrepend | Should -BeNullOrEmpty
    }
}

Describe 'Build-DtmTaskRun NativeAOT build' -Tag 'Integration' -Skip:(-not $script:HasToolset) {
    It 'fails without the script and succeeds with it when vswhere is not on PATH' {
        $saved = $env:PATH
        $rawOut = Join-Path $TestDrive 'raw'
        $toolOut = Join-Path $TestDrive 'tool'
        try {
            $env:PATH = Get-PathWithoutVsWhere
            $project = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'Native\DtmTaskRun\DtmTaskRun.csproj'
            # The plain commands, built then published so that only the PATH differs from the script.
            $common = @('-c', 'Release', '-r', 'win-x64', '-p:PublishAot=true', '-p:SelfContained=true', '--nologo', '-v', 'q')
            & dotnet build $project @common *> $null
            $rawText = (& dotnet publish $project @common -o $rawOut 2>&1 | Out-String)
            $rawExit = $LASTEXITCODE
            $result = & $script:Tool -OutputDirectory $toolOut
        }
        finally { $env:PATH = $saved }
        $rawExit | Should -Not -Be 0 -Because 'the plain publish must fail on this PATH, or this test proves nothing'
        $rawText | Should -Match 'vswhere|link\.exe' -Because 'it must fail for the PATH reason this script fixes, not for an unrelated one'
        $result.Path | Should -Exist
        $result.Subsystem | Should -Be 'WindowsGui'
        $result.Sha256 | Should -Match '^[0-9A-F]{64}$'
        $result.Version | Should -Not -BeNullOrEmpty
    }
}
