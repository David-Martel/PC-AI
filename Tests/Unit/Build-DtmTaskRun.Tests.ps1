#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

# Why this file exists: `dotnet publish -p:PublishAot=true` for dtm-task-run fails on a normal shell,
# because the ILCompiler targets look for vswhere.exe on PATH and the Visual Studio Installer folder is
# not there. The failure surfaces as `link.exe ... exited with code 123`, which reads like a broken
# toolchain. A publish on a never-built tree also stops with MSB3030. Tools/Build-DtmTaskRun.ps1 fixes
# both and promises more than a plain publish, so each promise has a case here:
#   - a preview starts no process (not even vswhere) and writes nothing;
#   - an explicit -VsWherePath wins over a vswhere on PATH, and its folder is the one the build gets;
#   - a stale output directory is refused before anything runs, so an old exe is never reported as new;
#   - a relative -OutputDirectory resolves against the PowerShell location, not .NET's current directory;
#   - the real build works from a PATH without vswhere (integration case, with a positive control).
# The stub vswhere is a .cmd that writes a marker file when it runs, so "was it started" is observable.
# Needs Windows; the integration case also needs the Visual Studio C++ toolset and is skipped without it.
# Related: docs/scheduled-tasks/LAUNCHER.md.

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
    function Invoke-Tool([string]$ArgText) { & ([scriptblock]::Create("& '$($script:Tool)' $ArgText")) }
    # PATH without any directory that holds vswhere.exe: how a plain agent shell or task looks.
    function Get-PathWithoutVsWhere {
        ($env:PATH -split ';' | Where-Object { $_ -and -not (Test-Path -LiteralPath (Join-Path $_ 'vswhere.exe')) }) -join ';'
    }
    # A vswhere stand-in that records that it was started and prints nothing (no toolset).
    function New-StubVsWhere([string]$Dir) {
        [void](New-Item -ItemType Directory -Path $Dir -Force)
        $marker = Join-Path $Dir 'started.marker'
        # A .cmd named vswhere.exe is not runnable; the script takes any existing file path, and cmd runs .cmd.
        $stub = Join-Path $Dir 'vswhere.cmd'
        Set-Content -LiteralPath $stub -Value "@echo off`r`necho started> `"$marker`"`r`nexit /b 0"
        [pscustomobject]@{ Path = $stub; Marker = $marker; Dir = $Dir }
    }
}

Describe 'Build-DtmTaskRun CLI contract' {
    BeforeEach {
        # Anything that would start the build. None may run in these tests.
        Mock dotnet { throw 'dotnet must not run in these cases' }
    }

    It 'prints help for <Flag> and starts nothing' -ForEach @(
        @{ Flag = '-h' }; @{ Flag = '--help' }; @{ Flag = '-Help' }
    ) {
        $out = (Invoke-Tool $Flag) -join "`n"
        $out | Should -Match 'SYNOPSIS'
        $out | Should -Match 'Reproducibility boundary'
        Should -Invoke dotnet -Times 0 -Exactly
    }

    It 'rejects an explicit -VsWherePath that does not exist, with an actionable message' {
        { Invoke-Tool "-VsWherePath '$(Join-Path $TestDrive 'nope\vswhere.exe')' -DryRun" } | Should -Throw '*vswhere.exe not found*'
    }

    It 'rejects unknown arguments' {
        { Invoke-Tool '-DryRun --frobnicate' } | Should -Throw '*Unknown arguments*'
    }

    It 'previews with <Flag> without starting any process, even vswhere, and writes nothing' -ForEach @(
        @{ Flag = '-DryRun' }; @{ Flag = '--DryRun' }
    ) {
        $stub = New-StubVsWhere (Join-Path $TestDrive "stub-$([guid]::NewGuid().ToString('N'))")
        $out = Join-Path $TestDrive 'aot-out'
        $plan = Invoke-Tool "-VsWherePath '$($stub.Path)' -OutputDirectory '$out' $Flag"
        $plan.DryRun | Should -BeTrue
        ($plan.Commands -join ' ') | Should -Match 'PublishAot=true'
        ($plan.Commands -join ' ') | Should -Match '--no-restore'
        Test-Path -LiteralPath $stub.Marker | Should -BeFalse -Because 'a preview must not start vswhere'
        Test-Path -LiteralPath $out | Should -BeFalse
        Should -Invoke dotnet -Times 0 -Exactly
    }

    It 'starts the selected vswhere in a real run (positive control for the marker) and stops at the toolset check' {
        $stub = New-StubVsWhere (Join-Path $TestDrive "stub-$([guid]::NewGuid().ToString('N'))")
        { Invoke-Tool "-VsWherePath '$($stub.Path)' -OutputDirectory '$(Join-Path $TestDrive 'real-out')'" } | Should -Throw '*C++ x64 toolset*'
        Test-Path -LiteralPath $stub.Marker | Should -BeTrue
        Should -Invoke dotnet -Times 0 -Exactly
    }

    It 'puts the explicit vswhere first, even when a different vswhere is on PATH' {
        $onPath = New-StubVsWhere (Join-Path $TestDrive "onpath-$([guid]::NewGuid().ToString('N'))")
        $explicit = New-StubVsWhere (Join-Path $TestDrive "explicit-$([guid]::NewGuid().ToString('N'))")
        # The PATH stub must be named vswhere.exe to be found by Get-Command, so give it a copy of a real exe.
        Copy-Item -LiteralPath (Get-Command cmd.exe).Source -Destination (Join-Path $onPath.Dir 'vswhere.exe')
        $saved = $env:PATH
        try {
            $env:PATH = "$($onPath.Dir);$env:PATH"
            $withoutExplicit = Invoke-Tool '-DryRun'
            $withExplicit = Invoke-Tool "-VsWherePath '$($explicit.Path)' -DryRun"
        }
        finally { $env:PATH = $saved }
        $withoutExplicit.PathPrepend | Should -Be $onPath.Dir -Because 'without an explicit path the first vswhere on PATH is the one used'
        $withExplicit.PathPrepend | Should -Be $explicit.Dir
        $withExplicit.VsWhere | Should -Be $explicit.Path
    }

    It 'refuses a non-empty output directory before starting anything, so a stale exe is never reported as new' {
        $stub = New-StubVsWhere (Join-Path $TestDrive "stub-$([guid]::NewGuid().ToString('N'))")
        $stale = Join-Path $TestDrive 'stale-out'
        [void](New-Item -ItemType Directory -Path $stale -Force)
        Set-Content -LiteralPath (Join-Path $stale 'dtm-task-run.exe') -Value 'old'
        { Invoke-Tool "-VsWherePath '$($stub.Path)' -OutputDirectory '$stale'" } | Should -Throw '*not empty*'
        Test-Path -LiteralPath $stub.Marker | Should -BeFalse
        Should -Invoke dotnet -Times 0 -Exactly
    }

    It 'accepts an existing empty output directory' {
        $stub = New-StubVsWhere (Join-Path $TestDrive "stub-$([guid]::NewGuid().ToString('N'))")
        $empty = Join-Path $TestDrive 'empty-out'
        [void](New-Item -ItemType Directory -Path $empty -Force)
        (Invoke-Tool "-VsWherePath '$($stub.Path)' -OutputDirectory '$empty' -DryRun").OutputDirectory | Should -Be $empty
    }

    It 'resolves a relative -OutputDirectory against the PowerShell location, not .NET''s current directory' {
        $stub = New-StubVsWhere (Join-Path $TestDrive "stub-$([guid]::NewGuid().ToString('N'))")
        $work = Join-Path $TestDrive 'work'
        [void](New-Item -ItemType Directory -Path $work -Force)
        Push-Location -LiteralPath $work
        try {
            [Environment]::CurrentDirectory | Should -Not -Be $work -Because 'Set-Location does not move the .NET current directory; that is the case being tested'
            $plan = Invoke-Tool "-VsWherePath '$($stub.Path)' -OutputDirectory 'out' -DryRun"
        }
        finally { Pop-Location }
        $plan.OutputDirectory | Should -Be (Join-Path $work 'out')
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
        $result.SdkVersion | Should -Be ((& dotnet --version) -join '').Trim() -Because 'the report must name the SDK that built it'
        $result.IlCompilerVersion | Should -Match '^\d+\.\d+\.\d+' -Because 'the report must name the ILCompiler pack the restore chose'
    }
}
