#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

# Why this file exists: `dotnet publish -p:PublishAot=true` for dtm-task-run fails on a normal shell,
# because the ILCompiler targets look for vswhere.exe on PATH and the Visual Studio Installer folder is
# not there. The failure surfaces as `link.exe ... exited with code 123`, which reads like a broken
# toolchain. A publish on a never-built tree also stops with MSB3030. Tools/Build-DtmTaskRun.ps1 fixes
# both and promises more than a plain publish, so each promise has a case here:
#   - a preview starts no process (not even vswhere) and writes nothing;
#   - an explicit -VsWherePath wins over a vswhere on PATH;
#   - a stale output directory is refused before anything runs, so an old exe is never reported as new;
#   - a relative -OutputDirectory resolves against the PowerShell location, not .NET's current directory;
#   - the real -RunTests build works from a PATH without vswhere and exports the verified artifact.
# The stub vswhere.exe is deliberately invalid, so attempting to start it fails.
# Needs Windows; the integration case also needs the Visual Studio C++ toolset and is skipped without it.
# Related: docs/scheduled-tasks/LAUNCHER.md.

BeforeDiscovery {
    $script:HasToolset = $false
    if ($IsWindows) {
        $installer = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
        if ((Test-Path -LiteralPath $installer) -and (Get-Command dotnet -ErrorAction SilentlyContinue)) {
            $found = @(& $installer -latest -prerelease -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
            $script:HasToolset = ($found.Count -gt 0 -and -not [string]::IsNullOrWhiteSpace($found[0]))
        }
    }
}

BeforeAll {
    $script:Tool = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'Tools\Build-DtmTaskRun.ps1'
    function Invoke-Tool([string]$ArgText) { & ([scriptblock]::Create("& '$($script:Tool)' $ArgText")) }
    # PATH without any directory that holds vswhere.exe: how a plain agent shell or task looks.
    function Get-PathWithoutVsWhere {
        ($env:PATH -split ';' | Where-Object { $_ -and -not (Test-Path -LiteralPath (Join-Path $_ 'vswhere.exe')) }) -join ';'
    }
    # It passes file discovery but cannot start as a native process.
    function New-StubVsWhere([string]$Dir) {
        [void](New-Item -ItemType Directory -Path $Dir -Force)
        $stub = Join-Path $Dir 'vswhere.exe'
        Set-Content -LiteralPath $stub -Value 'not an executable'
        [pscustomobject]@{ Path = $stub; Dir = $Dir }
    }
}

Describe 'Build-DtmTaskRun CLI contract' -Skip:(-not $IsWindows) {
    BeforeEach {
        # Anything that would start the build. None may run in these tests.
        Mock dotnet { throw 'dotnet must not run in these cases' }
    }

    # Protects: documented help aliases. Detects: dispatch into build code during help.
    # Needs: Windows PowerShell 7 with Pester and mocked dotnet. Source: Tools/Build-DtmTaskRun.ps1.
    It 'prints help for <Flag> and starts nothing' -ForEach @(
        @{ Flag = '-h' }; @{ Flag = '--help' }; @{ Flag = '-Help' }
    ) {
        $out = (Invoke-Tool $Flag) -join "`n"
        $out | Should -Match 'SYNOPSIS'
        $out | Should -Match 'Reproducibility boundary'
        Should -Invoke dotnet -Times 0 -Exactly
    }

    # Protects: explicit tool selection. Detects: fallback after a missing tool was specified.
    # Needs: an absent fixture path. Source: Tools/Build-DtmTaskRun.ps1.
    It 'rejects an explicit -VsWherePath that does not exist, with an actionable message' {
        { Invoke-Tool "-VsWherePath '$(Join-Path $TestDrive 'nope\vswhere.exe')' -DryRun" } | Should -Throw '*vswhere.exe not found*'
    }

    # Protects: CLI argument errors. Detects: silently accepted misspellings.
    # Needs: a synthetic unknown flag. Source: Tools/Build-DtmTaskRun.ps1.
    It 'rejects unknown arguments' {
        { Invoke-Tool '-DryRun --frobnicate' } | Should -Throw '*Unknown arguments*'
    }

    # Protects: both non-mutating preview aliases. Detects: invoking unstartable vswhere or touching output.
    # Needs: invalid exe fixture and mocked dotnet. Source: Tools/Build-DtmTaskRun.ps1.
    It 'previews with <Flag> without starting any process, even vswhere, and writes nothing' -ForEach @(
        @{ Flag = '-DryRun' }; @{ Flag = '--DryRun' }
    ) {
        $stub = New-StubVsWhere (Join-Path $TestDrive "stub-$([guid]::NewGuid().ToString('N'))")
        $out = Join-Path $TestDrive 'aot-out'
        $plan = Invoke-Tool "-VsWherePath '$($stub.Path)' -OutputDirectory '$out' $Flag"
        $plan.DryRun | Should -BeTrue
        ($plan.Commands -join ' ') | Should -Match 'PublishAot=true'
        ($plan.Commands -join ' ') | Should -Match '--no-restore'
        Test-Path -LiteralPath $out | Should -BeFalse
        Should -Invoke dotnet -Times 0 -Exactly
    }

    # Protects: the dry-run test's positive control. Detects: a fixture that would not signal process dispatch.
    # Needs: an invalid Windows exe fixture. Source: Tools/Build-DtmTaskRun.ps1.
    It 'attempts to start the same selected executable outside preview and stops before dotnet' {
        $stub = New-StubVsWhere (Join-Path $TestDrive "stub-$([guid]::NewGuid().ToString('N'))")
        { Invoke-Tool "-VsWherePath '$($stub.Path)' -OutputDirectory '$(Join-Path $TestDrive 'real-out')'" } | Should -Throw -ExceptionType ([System.Management.Automation.ApplicationFailedException])
        Should -Invoke dotnet -Times 0 -Exactly
    }

    # Protects: exact tool choice. Detects: consulting PATH before an explicit vswhere.
    # Needs: two executable-name fixtures. Source: Tools/Build-DtmTaskRun.ps1.
    It 'selects the explicit vswhere even when a different vswhere is on PATH' {
        $onPath = New-StubVsWhere (Join-Path $TestDrive "onpath-$([guid]::NewGuid().ToString('N'))")
        $explicit = New-StubVsWhere (Join-Path $TestDrive "explicit-$([guid]::NewGuid().ToString('N'))")
        $saved = $env:PATH
        try {
            $env:PATH = "$($onPath.Dir);$env:PATH"
            $withoutExplicit = Invoke-Tool '-DryRun'
            $withExplicit = Invoke-Tool "-VsWherePath '$($explicit.Path)' -DryRun"
        }
        finally { $env:PATH = $saved }
        $withoutExplicit.VsWhere | Should -Be $onPath.Path -Because 'without an explicit path the first vswhere on PATH is the one used'
        $withExplicit.VsWhere | Should -Be $explicit.Path
    }

    # Protects: an unambiguous Visual Studio tool identity. Detects: accepting an unrelated executable as vswhere.
    # Needs: a real file with the wrong name and mocked dotnet. Source: Tools/Build-DtmTaskRun.ps1.
    It 'rejects an existing explicit executable with a different basename' {
        $wrong = Join-Path $TestDrive 'other.exe'
        Set-Content -LiteralPath $wrong -Value 'wrong basename'
        { Invoke-Tool "-VsWherePath '$wrong' -DryRun" } | Should -Throw '*must name vswhere.exe*'
        Should -Invoke dotnet -Times 0 -Exactly
    }

    # Protects: restore ordering when requested tests restore the launcher dependency.
    # Detects: leaving the JIT test out of the plan or restoring AOT assets too early.
    # Needs: executable-name fixture and mocked dotnet. Source: Tools/Build-DtmTaskRun.ps1.
    It 'plans the test before AOT restore and publish into a fresh stage' {
        $stub = New-StubVsWhere (Join-Path $TestDrive "stub-$([guid]::NewGuid().ToString('N'))")
        $plan = Invoke-Tool "-VsWherePath '$($stub.Path)' -RunTests -DryRun"
        $plan.Commands | Should -HaveCount 4
        $plan.Commands[0] | Should -Match '^dotnet test '
        $plan.Commands[1] | Should -Match '^dotnet restore .*PublishAot=true'
        $plan.Commands[2] | Should -Match '^dotnet build .*--no-restore'
        $plan.Commands[3] | Should -Match '^dotnet publish .*--no-restore.*-o <temporary stage>$'
        Should -Invoke dotnet -Times 0 -Exactly
    }

    # Protects: early refusal of stale output. Detects: invoking any build against an occupied destination.
    # Needs: a dummy exe in an occupied directory and mocked dotnet. Source: Tools/Build-DtmTaskRun.ps1.
    It 'refuses a non-empty output directory before starting anything, so a stale exe is never reported as new' {
        $stub = New-StubVsWhere (Join-Path $TestDrive "stub-$([guid]::NewGuid().ToString('N'))")
        $stale = Join-Path $TestDrive 'stale-out'
        [void](New-Item -ItemType Directory -Path $stale -Force)
        Set-Content -LiteralPath (Join-Path $stale 'dtm-task-run.exe') -Value 'old'
        { Invoke-Tool "-VsWherePath '$($stub.Path)' -OutputDirectory '$stale'" } | Should -Throw '*not empty*'
        Should -Invoke dotnet -Times 0 -Exactly
    }

    # Protects: supported empty destination. Detects: refusing every pre-existing output directory.
    # Needs: owned empty fixture. Source: Tools/Build-DtmTaskRun.ps1.
    It 'accepts an existing empty output directory' {
        $stub = New-StubVsWhere (Join-Path $TestDrive "stub-$([guid]::NewGuid().ToString('N'))")
        $empty = Join-Path $TestDrive 'empty-out'
        [void](New-Item -ItemType Directory -Path $empty -Force)
        (Invoke-Tool "-VsWherePath '$($stub.Path)' -OutputDirectory '$empty' -DryRun").OutputDirectory | Should -Be $empty
    }

    # Protects: PowerShell-relative destinations. Detects: interpreting them against the process CWD.
    # Needs: PowerShell and .NET working directories set differently. Source: Tools/Build-DtmTaskRun.ps1.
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
    # Protects: smoke-testing only output produced by this publish.
    # Detects: accepting a caller-directory executable injected after its initial empty check.
    # Needs: Windows, Visual C++ x64, a copied GUI PE, fake dotnet and mocked process launch.
    # Source: Tools/Build-DtmTaskRun.ps1.
    It 'refuses a successful publish that only leaves an executable in the caller directory' {
        $foreign = Join-Path $TestDrive 'foreign'
        $foreignExe = Join-Path $foreign 'dtm-task-run.exe'
        $gui = Join-Path $env:SystemRoot 'regedit.exe'
        $originalHash = (Get-FileHash -LiteralPath $gui -Algorithm SHA256).Hash
        Mock Start-Process { throw 'The caller-directory executable must not be launched' }
        function dotnet {
            $global:LASTEXITCODE = 0
            if ($args[0] -eq '--version') { '8.0.426' }
            if ($args[0] -eq 'publish') {
                [void][IO.Directory]::CreateDirectory($foreign)
                [IO.File]::Copy($gui, $foreignExe)
            }
        }
        { & $script:Tool -OutputDirectory $foreign } | Should -Throw '*Publish did not produce*'
        Should -Invoke Start-Process -Times 0 -Exactly
        (Get-FileHash -LiteralPath $foreignExe -Algorithm SHA256).Hash | Should -Be $originalHash
    }

    # Protects: the real JIT-test-plus-AOT path and its reported artifact.
    # Detects: a stale JIT restore replacing AOT assets, flaky tool lookup, or incorrect promotion metadata.
    # Needs: Windows, .NET 8 runtime, SDK, NuGet dependencies and Visual C++ x64.
    # Source: Tools/Build-DtmTaskRun.ps1 and Native/DtmTaskRun/DtmTaskRun.csproj.
    It 'runs the xUnit suite and publishes a verified AOT artifact with vswhere absent from PATH' {
        $saved = $env:PATH
        $toolOut = Join-Path $TestDrive 'tool'
        [void](New-Item -Path $toolOut -ItemType Directory)
        try {
            $env:PATH = Get-PathWithoutVsWhere
            Get-Command vswhere.exe -CommandType Application -ErrorAction SilentlyContinue | Should -BeNullOrEmpty
            $output = @(& $script:Tool -OutputDirectory $toolOut -RunTests 6>&1)
        }
        finally { $env:PATH = $saved }
        ($output -join "`n") | Should -Match 'Passed:\s+[1-9][0-9]*' -Because 'an artifact alone would not prove the tests ran'
        $result = $output[-1]
        $result.Path | Should -Be (Join-Path $toolOut 'dtm-task-run.exe')
        $result.Path | Should -Exist
        $result.Subsystem | Should -Be 'WindowsGui'
        $result.Sha256 | Should -Match '^[0-9A-F]{64}$'
        $result.Sha256 | Should -Be (Get-FileHash -LiteralPath $result.Path -Algorithm SHA256).Hash
        $result.Version | Should -Not -BeNullOrEmpty
        $result.SdkVersion | Should -Be ((& dotnet --version) -join '').Trim() -Because 'the report must name the SDK that built it'
        $result.IlCompilerVersion | Should -Match '^\d+\.\d+\.\d+' -Because 'the report must name the ILCompiler pack the restore chose'
    }
}
