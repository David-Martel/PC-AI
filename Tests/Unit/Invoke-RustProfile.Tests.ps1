#Requires -Modules Pester

<#
.SYNOPSIS
    Contract tests for Tools/Invoke-RustProfile.ps1.

.DESCRIPTION
    Why these tests exist: benchmark and memory numbers from this script are used as
    acceptance evidence (optimization.TODO.md, Stage 2). Four defects made that evidence
    unreliable: crate names did not match the Cargo manifests, a pre-existing RUSTC_WRAPPER
    was deleted instead of restored, a relative-only OutputDir broke absolute paths, and
    failed cargo or profiled-binary runs still ended with exit code 0.

    The behavioural tests copy the script into a throwaway repo layout under TestDrive
    and run it in a child pwsh process with a fake cargo.cmd first on PATH. A child process is
    used so the real process exit code is observed (an in-process mock would leave a stale
    $LASTEXITCODE that makes an exit-code assertion pass vacuously). The fake cargo records
    the RUSTC_WRAPPER value it sees, which is the positive control proving the wrapper really
    is disabled while cargo runs.

    Related: Tools/Invoke-RustProfile.ps1, optimization.TODO.md (Stage 2).
#>

Describe 'Invoke-RustProfile' -Tag 'Unit', 'Windows' {
    BeforeAll {
        $script:RepoRoot   = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
        $script:SourceFile = Join-Path $script:RepoRoot 'Tools\Invoke-RustProfile.ps1'
        $script:PwshExe    = (Get-Command pwsh -ErrorAction Stop).Source

        # Real workspace members: directory -> package name, read from the manifests.
        $script:WorkspaceToml = Join-Path $script:RepoRoot 'Native\pcai_core\Cargo.toml'
        $tomlText = Get-Content -LiteralPath $script:WorkspaceToml -Raw
        $membersBlock = [regex]::Match($tomlText, '(?s)members\s*=\s*\[(.*?)\]').Groups[1].Value
        $script:MemberDirs = @([regex]::Matches($membersBlock, '"([^"]+)"') | ForEach-Object { $_.Groups[1].Value })
        $script:ManifestNames = @{}
        foreach ($dir in $script:MemberDirs) {
            $manifest = Join-Path $script:RepoRoot "Native\pcai_core\$dir\Cargo.toml"
            $text = Get-Content -LiteralPath $manifest -Raw
            $script:ManifestNames[$dir] = [regex]::Match($text, '(?ms)^\[package\].*?^name\s*=\s*"([^"]+)"').Groups[1].Value
        }

        # Throwaway repo layout so the script resolves Tools\.. as this root.
        $script:FakeRepo = Join-Path $TestDrive 'repo'
        $script:FakeBin  = Join-Path $TestDrive 'fakebin'
        $script:CargoLog = Join-Path $TestDrive 'cargo.log'
        New-Item -ItemType Directory -Force -Path (Join-Path $script:FakeRepo 'Tools'), $script:FakeBin | Out-Null
        Copy-Item -LiteralPath $script:SourceFile -Destination (Join-Path $script:FakeRepo 'Tools\Invoke-RustProfile.ps1')
        $script:Script = Join-Path $script:FakeRepo 'Tools\Invoke-RustProfile.ps1'
        foreach ($dir in $script:MemberDirs) {
            New-Item -ItemType Directory -Force -Path (Join-Path $script:FakeRepo "Native\pcai_core\$dir") | Out-Null
        }

        # Fake test binary used by the Memory profile; exits with FAKE_BIN_EXIT.
        $script:FakeBinary = Join-Path $script:FakeBin 'fake-test-bin.cmd'
        Set-Content -LiteralPath $script:FakeBinary -Encoding ascii -Value @('@echo off', 'exit /b %FAKE_BIN_EXIT%')

        # Fake cargo: logs args plus the RUSTC_WRAPPER it sees; exits FAKE_CARGO_EXIT
        # (always 0 for '--help' probes); emits one libtest-style bench line and the
        # 'Executable' line that the Memory profile parses.
        Set-Content -LiteralPath (Join-Path $script:FakeBin 'cargo.cmd') -Encoding ascii -Value @(
            '@echo off'
            '>> "%FAKE_CARGO_LOG%" echo args=%* wrapper=[%RUSTC_WRAPPER%]'
            'echo %* | findstr /c:"--help" >nul && exit /b 0'
            'if "%1"=="bench" echo test sample_bench ... bench:       1,000 ns/iter (+/- 10)'
            'echo %* | findstr /c:"--no-run" >nul && echo   Executable unittests src\lib.rs (%FAKE_TEST_BIN%)'
            'exit /b %FAKE_CARGO_EXIT%'
        )

        # Windows PowerShell 5.1 runs this file in the weekly compatibility matrix, and .NET Framework 4.8 has no
        # ProcessStartInfo.ArgumentList, so the child's command line is built as one string.
        function ConvertTo-ChildArgumentString {
            param([string[]]$Arguments)
            ($Arguments | ForEach-Object {
                    if ($_ -notmatch '[\s"]' -and $_ -ne '') { $_ }
                    else { '"' + (($_ -replace '(\\*)"', '$1$1\"') -replace '(\\+)$', '$1$1') + '"' }
                }) -join ' '
        }

        function Invoke-ProfileChild {
            param(
                [Parameter(Mandatory)][string[]]$ScriptArgs,
                [string]$Wrapper,
                [int]$CargoExit = 0,
                [int]$BinExit = 0,
                [switch]$ReportWrapperAfter
            )
            if (Test-Path $script:CargoLog) { Remove-Item -LiteralPath $script:CargoLog -Force }
            $psi = [System.Diagnostics.ProcessStartInfo]::new($script:PwshExe)
            $psi.UseShellExecute = $false
            $psi.RedirectStandardOutput = $true
            $psi.RedirectStandardError = $true
            $childArgs = @('-NoLogo', '-NoProfile', '-NonInteractive')
            if ($ReportWrapperAfter) {
                # -Command keeps the process alive after the script so the env can be inspected.
                $quoted = ($ScriptArgs | ForEach-Object { "'$_'" }) -join ' '
                $childArgs += @('-Command', "& '$($script:Script)' $quoted; 'AFTER_WRAPPER=[' + `$env:RUSTC_WRAPPER + ']'")
            } else {
                $childArgs += @('-File', $script:Script) + $ScriptArgs
            }
            $psi.Arguments = ConvertTo-ChildArgumentString -Arguments $childArgs
            $psi.EnvironmentVariables['PATH'] = "$($script:FakeBin);$($env:PATH)"
            $psi.EnvironmentVariables['FAKE_CARGO_LOG'] = $script:CargoLog
            $psi.EnvironmentVariables['FAKE_CARGO_EXIT'] = "$CargoExit"
            $psi.EnvironmentVariables['FAKE_BIN_EXIT'] = "$BinExit"
            $psi.EnvironmentVariables['FAKE_TEST_BIN'] = $script:FakeBinary
            if ($Wrapper) { $psi.EnvironmentVariables['RUSTC_WRAPPER'] = $Wrapper } else { $psi.EnvironmentVariables.Remove('RUSTC_WRAPPER') }
            $proc = [System.Diagnostics.Process]::Start($psi)
            $errTask = $proc.StandardError.ReadToEndAsync()
            $out = $proc.StandardOutput.ReadToEnd()
            $proc.WaitForExit()
            [pscustomobject]@{
                ExitCode = $proc.ExitCode
                Stdout   = $out
                Stderr   = $errTask.Result
                CargoLog = if (Test-Path $script:CargoLog) { @(Get-Content -LiteralPath $script:CargoLog) } else { @() }
            }
        }
    }

    BeforeEach {
        # Each test starts with an empty report directory and no leftover benches.
        Get-ChildItem (Join-Path $script:FakeRepo 'Reports') -Recurse -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
        Get-ChildItem (Join-Path $script:FakeRepo 'Native\pcai_core') -Directory | ForEach-Object {
            Remove-Item -LiteralPath (Join-Path $_.FullName 'benches') -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    Context 'Crate names match the Cargo manifests' {
        BeforeAll {
            $ast = [System.Management.Automation.Language.Parser]::ParseFile($script:SourceFile, [ref]$null, [ref]$null)
            $assign = $ast.Find({
                param($n)
                $n -is [System.Management.Automation.Language.AssignmentStatementAst] -and
                $n.Left -is [System.Management.Automation.Language.VariableExpressionAst] -and
                $n.Left.VariablePath.UserPath -eq 'WorkspaceCrates'
            }, $true)
            $script:ScriptCrates = $null
            if ($assign) { $script:ScriptCrates = $assign.Right.Expression.SafeGetValue() }
        }

        It 'declares a crate-name to member-directory map the tests can read' {
            $script:ScriptCrates | Should -BeOfType [hashtable]
        }

        It 'maps every declared crate to a directory whose Cargo.toml has exactly that package name' {
            foreach ($name in $script:ScriptCrates.Keys) {
                $dir = $script:ScriptCrates[$name]
                $script:MemberDirs | Should -Contain $dir -Because "'$name' must point at a real workspace member"
                $script:ManifestNames[$dir] | Should -BeExactly $name -Because "Cargo.toml in $dir declares the package name"
            }
        }

        It 'covers every Native/pcai_core workspace member' {
            foreach ($dir in $script:MemberDirs) {
                $script:ScriptCrates.Values | Should -Contain $dir -Because "member $dir is profilable and must be listed"
            }
        }

        It 'does not list the old wrong names' {
            $script:ScriptCrates.Keys | Should -Not -Contain 'pcai-core-lib'
            $script:ScriptCrates.Keys | Should -Not -Contain 'pcai-perf-cli'
        }
    }

    Context 'Input validation' {
        It 'rejects a crate that is not a workspace package name and never invokes cargo' {
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Bench', '-Crate', 'pcai-core-lib')
            $r.ExitCode | Should -Not -Be 0
            $r.CargoLog | Should -BeNullOrEmpty
        }

        It 'finds the bench directory of a crate whose directory name differs from the package name' {
            $benches = Join-Path $script:FakeRepo 'Native\pcai_core\pcai_perf_cli\benches'
            New-Item -ItemType Directory -Force -Path $benches | Out-Null
            Set-Content -LiteralPath (Join-Path $benches 'b.rs') -Value '// bench'
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Bench', '-Crate', 'pcai-perf')
            $r.ExitCode | Should -Be 0
            ($r.CargoLog -join "`n") | Should -Match 'args=bench '
        }

        It 'reports bench counts for crates whose directory differs from the package name in Summary' {
            $benches = Join-Path $script:FakeRepo 'Native\pcai_core\pcai_tb_cli\benches'
            New-Item -ItemType Directory -Force -Path $benches | Out-Null
            Set-Content -LiteralPath (Join-Path $benches 'b.rs') -Value '// bench'
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Summary')
            $r.ExitCode | Should -Be 0
            $r.Stdout | Should -Match 'pcai-tb\s+1 bench file\(s\)'
        }
    }

    Context 'RUSTC_WRAPPER handling' {
        It 'disables the wrapper while cargo runs (positive control)' {
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Bench', '-Crate', 'pcai-media-model') -Wrapper 'sccache'
            $r.CargoLog.Count | Should -BeGreaterThan 0
            $r.CargoLog | ForEach-Object { $_ | Should -Match 'wrapper=\[\]' }
        }

        It 'restores a pre-existing wrapper after a successful Bench run' {
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Bench', '-Crate', 'pcai-media-model') -Wrapper 'sccache' -ReportWrapperAfter
            $r.Stdout | Should -Match 'AFTER_WRAPPER=\[sccache\]'
        }

        It 'restores a pre-existing wrapper after cargo fails' {
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Bench', '-Crate', 'pcai-media-model') -Wrapper 'sccache' -CargoExit 101 -ReportWrapperAfter
            $r.Stdout | Should -Match 'AFTER_WRAPPER=\[sccache\]'
        }

        It 'restores a pre-existing wrapper after a Memory run' {
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Memory', '-Crate', 'pcai-media-model') -Wrapper 'C:\tools\sccache.exe' -ReportWrapperAfter
            $r.Stdout | Should -Match 'AFTER_WRAPPER=\[C:\\tools\\sccache\.exe\]'
        }

        It 'restores a pre-existing wrapper after a Flamegraph run' {
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Flamegraph', '-Crate', 'pcai-inference') -Wrapper 'sccache' -ReportWrapperAfter
            $r.Stdout | Should -Match 'AFTER_WRAPPER=\[sccache\]'
        }

        It 'leaves the wrapper unset when it was unset' {
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Bench', '-Crate', 'pcai-media-model') -ReportWrapperAfter
            $r.Stdout | Should -Match 'AFTER_WRAPPER=\[\]'
        }
    }

    Context 'Exit code propagation' {
        It 'returns 0 when cargo bench succeeds and writes a report (positive control)' {
            $benches = Join-Path $script:FakeRepo 'Native\pcai_core\pcai_inference\benches'
            New-Item -ItemType Directory -Force -Path $benches | Out-Null
            Set-Content -LiteralPath (Join-Path $benches 'b.rs') -Value '// bench'
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Bench', '-Crate', 'pcai-inference')
            $r.ExitCode | Should -Be 0
            @(Get-ChildItem (Join-Path $script:FakeRepo 'Reports\profiles') -Filter 'bench-*.json').Count | Should -Be 1
        }

        It 'propagates the cargo exit code when cargo bench fails' {
            $benches = Join-Path $script:FakeRepo 'Native\pcai_core\pcai_inference\benches'
            New-Item -ItemType Directory -Force -Path $benches | Out-Null
            Set-Content -LiteralPath (Join-Path $benches 'b.rs') -Value '// bench'
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Bench', '-Crate', 'pcai-inference') -CargoExit 101
            $r.ExitCode | Should -Be 101
            @(Get-ChildItem (Join-Path $script:FakeRepo 'Reports\profiles') -Filter 'bench-*.json' -ErrorAction SilentlyContinue).Count | Should -Be 0
        }

        It 'fails and writes no timing report when the fallback cargo test run fails' {
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Bench', '-Crate', 'pcai-media-model') -CargoExit 101
            $r.ExitCode | Should -Be 101
            @(Get-ChildItem (Join-Path $script:FakeRepo 'Reports\profiles') -Filter 'bench-*.json' -ErrorAction SilentlyContinue).Count | Should -Be 0
        }

        It 'propagates the cargo exit code when the Memory build fails' {
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Memory', '-Crate', 'pcai-media-model') -CargoExit 101
            $r.ExitCode | Should -Be 101
        }

        It 'propagates a nonzero exit code from the profiled test binary' {
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Memory', '-Crate', 'pcai-media-model') -BinExit 7
            $r.ExitCode | Should -Be 7
            $report = Get-ChildItem (Join-Path $script:FakeRepo 'Reports\profiles') -Filter 'memory-*.json' | Select-Object -First 1
            (Get-Content -LiteralPath $report.FullName -Raw | ConvertFrom-Json).binary_exit_code | Should -Be 7
        }

        It 'returns 0 when the profiled test binary succeeds (positive control)' {
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Memory', '-Crate', 'pcai-media-model') -BinExit 0
            $r.ExitCode | Should -Be 0
        }

        It 'propagates the cargo exit code when flamegraph fails' {
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Flamegraph', '-Crate', 'pcai-inference') -CargoExit 101
            $r.ExitCode | Should -Be 101
        }

        It 'fails Flamegraph without -Crate instead of silently succeeding' {
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Flamegraph')
            $r.ExitCode | Should -Not -Be 0
        }

        # Protects: a Memory profile that cannot name its target must fail, not report success with no measurement
        #           (gemini review of #570 at 36ca995d). Flamegraph already did; Memory returned with exit code 0.
        # Detects: acceptance evidence for memory use being "collected" by a run that profiled nothing.
        # Needs: the child-process harness above. Positive control: the same Memory call with -Crate returns 0 and runs cargo.
        It 'fails Memory without -Crate with exit code 2 and runs no cargo command' {
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Memory')
            $r.ExitCode | Should -Be 2
            $r.CargoLog.Count | Should -Be 0
            $ok = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Memory', '-Crate', 'pcai-media-model')
            $ok.ExitCode | Should -Be 0
            $ok.CargoLog.Count | Should -BeGreaterThan 0
        }
    }

    Context 'Output directory' {
        It 'accepts an absolute -OutputDir instead of nesting it under the repo root' {
            $abs = Join-Path $TestDrive 'elsewhere\profiles'
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Bench', '-Crate', 'pcai-media-model', '-OutputDir', $abs)
            $r.ExitCode | Should -Be 0
            @(Get-ChildItem $abs -Filter 'bench-*.json').Count | Should -Be 1
        }

        It 'still resolves a relative -OutputDir against the repo root' {
            $r = Invoke-ProfileChild -ScriptArgs @('-Profile', 'Bench', '-Crate', 'pcai-media-model', '-OutputDir', 'Reports\custom')
            $r.ExitCode | Should -Be 0
            @(Get-ChildItem (Join-Path $script:FakeRepo 'Reports\custom') -Filter 'bench-*.json').Count | Should -Be 1
        }
    }
}
