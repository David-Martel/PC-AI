# Black-box contract tests for Tools/SystemScripts/Machine/Get-MachineSecret.ps1: argv and environment in;
# exit code, stdout and stderr out. The script runs as a real child process against stub bw, bws and gh
# programs in a private temporary directory, so no vault, token or GitHub account is ever touched.
#
# Why each group exists:
#  * exit codes: agents branch on them, so every failure kind must stay distinct and none may look like success;
#  * session order: a stale inherited BW_SESSION was measured "locked" while the protected file held a live
#    session, so the file must be tried first and a locked variable must not end the search;
#  * agent home: Claude Code redirects USERPROFILE to ...\agent-homes\<id>\home where .bwdata does not exist;
#  * no value leaks to stderr; empty values are never success; the call cannot hang;
#  * -DryRun and --help are the repo contract for write-capable entry points (AGENTS.md, Operational rules): the default
#    path can run Unlock-BwVault.ps1, which logs in and overwrites ~/.bwdata/session.txt, so a dry run must touch no store,
#    no session file and no unlock script, and the tests prove it by marker files the stubs write when they are called;
#  * an unlock that times out is a timeout (7), not a lock (4), and the caller's limit applies to it;
#  * an auto-store -Exists answer of false needs every store to have said not found; a locked or missing store is not absence;
#  * a Bitwarden item with no custom fields has no ields property, which StrictMode 3.0 turns into an exception;
#  * the script runs under Windows PowerShell 5.1 as well as 7: 5.1 emits a parsed JSON array as one object.
Set-StrictMode -Version Latest

Describe 'Get-MachineSecret.ps1 contract' -Tag 'Unit' {
    BeforeAll {
        # GETSECRET_SCRIPT_UNDER_TEST lets a mutation check aim the same tests at a deliberately broken copy (see the PR notes).
        $script:script = if ($env:GETSECRET_SCRIPT_UNDER_TEST) { $env:GETSECRET_SCRIPT_UNDER_TEST } else { (Resolve-Path (Join-Path $PSScriptRoot '../../Tools/SystemScripts/Machine/Get-MachineSecret.ps1')).Path }
        $script:pwsh = (Get-Process -Id $PID).Path
        $script:fx = Join-Path ([IO.Path]::GetTempPath()) ('pcai-getsecret-' + [guid]::NewGuid().ToString('N'))
        $script:realHome = Join-Path $script:fx 'real'
        $script:agentHome = Join-Path $script:fx 'agent-homes\a1\home'
        $script:stub = Join-Path $script:fx 'stub'
        New-Item -ItemType Directory -Force (Join-Path $script:realHome '.bwdata'), $script:agentHome, $script:stub | Out-Null
        $script:calls = Join-Path $script:stub 'calls.log'
        $script:good = 'good-session-token-0000000000'
        $script:sessionFile = Join-Path $script:realHome '.bwdata\session.txt'

        # bw stub: only $good unlocks; names select behaviour; every call logs the session it was given.
        Set-Content -LiteralPath (Join-Path $script:stub 'bw.cmd') -Encoding ascii -Value @'
@echo off
echo %BW_SESSION% >>"%~dp0calls.log"
if not "%BW_SESSION%"=="good-session-token-0000000000" (echo Vault is locked.>&2 & exit /b 1)
if "%~3"=="missing" (echo Not found.>&2 & exit /b 1)
if "%~3"=="KEY_A" (echo Not found.>&2 & exit /b 1)
if "%~3"=="dupe" (echo More than one result was found.>&2 & exit /b 1)
if "%~3"=="boom" (echo unexpected failure mentioning TOPSECRETVALUE>&2 & exit /b 9)
if "%~3"=="empty" exit /b 0
if "%~3"=="probe-home" (echo %USERPROFILE%& exit /b 0)
if "%~3"=="slow" (ping -n 12 127.0.0.1 >nul & exit /b 0)
if "%~2"=="item" (type "%~dp0item.json" & exit /b 0)
echo value-for-%~2-of-%~3
'@
        $script:itemDefault = '{"name":"x","fields":[{"name":"custom","value":"custom-value"},{"name":"blank","value":""}]}'
        Set-Content -LiteralPath (Join-Path $script:stub 'item.json') -Value $script:itemDefault
        Set-Content -LiteralPath (Join-Path $script:stub 'bws.cmd') -Encoding ascii -Value @'
@echo off
echo called>>"%~dp0bws.calls"
if not "%BWS_ACCESS_TOKEN%"=="good-bws-token" (echo Error: 401 Unauthorized>&2 & exit /b 1)
type "%~dp0bws.json"
'@
        Set-Content -LiteralPath (Join-Path $script:stub 'bws.json') -Value '[{"key":"KEY_A","value":"bws-value-a"},{"key":"DUP","value":"1"},{"key":"DUP","value":"2"},{"key":"EMPTYKEY","value":""}]'
        Set-Content -LiteralPath (Join-Path $script:stub 'gh.cmd') -Encoding ascii -Value @'
@echo off
echo called>>"%~dp0gh.calls"
echo %*| findstr /c:"unauth" >nul && (echo To get started with GitHub CLI, please run: gh auth login>&2 & exit /b 4)
echo [{"name":"OTHER"},{"name":"PRESENT"}]
'@
        # Unlock fallback stub: records the call and, unless told to fail, writes a live session where the real one would.
        Set-Content -LiteralPath (Join-Path $script:stub 'unlock.ps1') -Value @'
param([switch]$Quiet)
Add-Content -LiteralPath (Join-Path $PSScriptRoot 'unlock.marker') -Value 1
if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'unlock.fail')) { exit 1 }
# unlock.slow: finish, successfully, but only after 8 s, so only a limit shorter than that notices.
if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'unlock.slow')) { Start-Sleep -Seconds 8 }
New-Item -ItemType Directory -Force (Join-Path $env:PCAI_MACHINE_REAL_HOME '.bwdata') | Out-Null
[IO.File]::WriteAllText((Join-Path $env:PCAI_MACHINE_REAL_HOME '.bwdata\session.txt'), 'good-session-token-0000000000')
exit 0
'@

        $script:envNames = 'PCAI_MACHINE_REAL_HOME', 'MACHINE_SECRET_BW', 'MACHINE_SECRET_BWS', 'MACHINE_SECRET_GH', 'MACHINE_SECRET_UNLOCK_SCRIPT', 'BW_SESSION', 'BWS_ACCESS_TOKEN', 'USERPROFILE'
        $script:savedEnv = @{}
        foreach ($n in $script:envNames) { $script:savedEnv[$n] = [Environment]::GetEnvironmentVariable($n) }

        function script:Invoke-Secret([string[]]$Arguments, [string]$Engine = $script:pwsh) {
            $out = Join-Path $script:fx 'out.txt'; $err = Join-Path $script:fx 'err.txt'
            $quoted = foreach ($x in $Arguments) { if ($x -match '\s') { '"' + $x + '"' } else { $x } }
            $a = @('-NoLogo', '-NoProfile', '-NonInteractive', '-File', ('"' + $script:script + '"')) + @($quoted)
            $p = Start-Process -FilePath $Engine -ArgumentList $a -NoNewWindow -Wait -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
            [pscustomobject]@{ Code = $p.ExitCode; Out = ((Get-Content -LiteralPath $out -Raw) + '').TrimEnd(); Err = ((Get-Content -LiteralPath $err -Raw) + '').TrimEnd() }
        }
    }
    BeforeEach {
        Remove-Item -LiteralPath $script:calls, (Join-Path $script:stub 'unlock.marker'), (Join-Path $script:stub 'unlock.fail'), (Join-Path $script:stub 'unlock.slow'), (Join-Path $script:stub 'bws.calls'), (Join-Path $script:stub 'gh.calls') -ErrorAction SilentlyContinue
        Set-Content -LiteralPath (Join-Path $script:stub 'item.json') -Value $script:itemDefault
        [IO.File]::WriteAllText($script:sessionFile, $script:good)
        $env:USERPROFILE = $script:savedEnv['USERPROFILE']
        $env:PCAI_MACHINE_REAL_HOME = $script:realHome
        $env:MACHINE_SECRET_BW = Join-Path $script:stub 'bw.cmd'
        $env:MACHINE_SECRET_BWS = Join-Path $script:stub 'bws.cmd'
        $env:MACHINE_SECRET_GH = Join-Path $script:stub 'gh.cmd'
        $env:MACHINE_SECRET_UNLOCK_SCRIPT = Join-Path $script:stub 'unlock.ps1'
        $env:BW_SESSION = $null; $env:BWS_ACCESS_TOKEN = 'good-bws-token'
    }
    AfterAll {
        foreach ($n in $script:envNames) { [Environment]::SetEnvironmentVariable($n, $script:savedEnv[$n]) }
        Remove-Item -LiteralPath $script:fx -Recurse -Force -ErrorAction SilentlyContinue
    }

    Context 'bw store' {
        It 'returns the value on stdout with exit 0 (positive control)' {
            $r = Invoke-Secret @('-Name', 'some item')
            $r.Code | Should -Be 0
            $r.Out | Should -Be 'value-for-password-of-some item'
            $r.Err | Should -BeNullOrEmpty
        }
        It 'reads a named built-in field and a custom field' {
            (Invoke-Secret @('-Name', 'it', '-Field', 'notes')).Out | Should -Be 'value-for-notes-of-it'
            (Invoke-Secret @('-Name', 'it', '-Field', 'custom')).Out | Should -Be 'custom-value'
        }
        It 'exits 3 for a missing item and names the kind and the item, not a value' {
            $r = Invoke-Secret @('-Name', 'missing')
            $r.Code | Should -Be 3
            $r.Out | Should -BeNullOrEmpty
            $r.Err | Should -Match 'error=NotFound store=bw name=missing'
        }
        It 'exits 5 when the name is ambiguous' { (Invoke-Secret @('-Name', 'dupe')).Code | Should -Be 5 }
        It 'exits 9 for an empty value and for an empty custom field, never 0' {
            (Invoke-Secret @('-Name', 'empty')).Code | Should -Be 9
            (Invoke-Secret @('-Name', 'it', '-Field', 'blank')).Code | Should -Be 9
        }
        It 'exits 3 for a custom field the item does not have' { (Invoke-Secret @('-Name', 'it', '-Field', 'nosuch')).Code | Should -Be 3 }
        It 'does not echo the tool''s own stderr, which could carry a value' {
            $r = Invoke-Secret @('-Name', 'boom')
            $r.Code | Should -Be 1
            ($r.Out + $r.Err) | Should -Not -Match 'TOPSECRETVALUE'
        }
        It 'exits 6 when bw is not installed' {
            $env:MACHINE_SECRET_BW = Join-Path $script:stub 'no-such-bw.cmd'
            (Invoke-Secret @('-Name', 'x')).Code | Should -Be 6
        }
        It 'exits 7 instead of hanging when bw does not answer' {
            $r = Invoke-Secret @('-Name', 'slow', '-TimeoutSeconds', '5')
            $r.Code | Should -Be 7
        }
        It 'rejects an empty name and a name that bw would read as an option (exit 2)' {
            (Invoke-Secret @()).Code | Should -Be 2
            (Invoke-Secret @('-Name', '-x')).Code | Should -Be 2
        }
        It '-Exists prints true/false and uses exit 0/3' {
            $yes = Invoke-Secret @('-Name', 'present', '-Exists'); $yes.Code | Should -Be 0; $yes.Out | Should -Be 'true'
            $no = Invoke-Secret @('-Name', 'missing', '-Exists'); $no.Code | Should -Be 3; $no.Out | Should -Be 'false'
        }
    }

    Context 'session handling' {
        It 'tries the protected session file before a stale BW_SESSION, so one call suffices' {
            $env:BW_SESSION = 'stale-session-aaaaaaaaaaaaaaaaaaaa'
            $r = Invoke-Secret @('-Name', 'x')
            $r.Code | Should -Be 0
            @(Get-Content -LiteralPath $script:calls).Count | Should -Be 1
            (Get-Content -LiteralPath $script:calls | Select-Object -First 1).Trim() | Should -Be $script:good
        }
        It 'moves on to BW_SESSION when the file session is stale' {
            [IO.File]::WriteAllText($script:sessionFile, 'stale-file-session-bbbbbbbbbbbbbbbb')
            $env:BW_SESSION = $script:good
            $r = Invoke-Secret @('-Name', 'x')
            $r.Code | Should -Be 0
            @(Get-Content -LiteralPath $script:calls).Count | Should -Be 2
            (Test-Path (Join-Path $script:stub 'unlock.marker')) | Should -BeFalse
        }
        It 'runs the unlock fallback when no stored session works, then succeeds' {
            [IO.File]::WriteAllText($script:sessionFile, 'stale-file-session-bbbbbbbbbbbbbbbb')
            $r = Invoke-Secret @('-Name', 'x')
            $r.Code | Should -Be 0
            (Test-Path (Join-Path $script:stub 'unlock.marker')) | Should -BeTrue
        }
        It 'exits 4 (locked) and never unlocks with -NoUnlock' {
            [IO.File]::WriteAllText($script:sessionFile, 'stale-file-session-bbbbbbbbbbbbbbbb')
            $r = Invoke-Secret @('-Name', 'x', '-NoUnlock')
            $r.Code | Should -Be 4
            $r.Err | Should -Match 'error=Locked'
            (Test-Path (Join-Path $script:stub 'unlock.marker')) | Should -BeFalse
        }
        It 'exits 4 when the unlock fallback itself fails, without looping' {
            [IO.File]::WriteAllText($script:sessionFile, 'stale-file-session-bbbbbbbbbbbbbbbb')
            Set-Content -LiteralPath (Join-Path $script:stub 'unlock.fail') -Value 1
            $r = Invoke-Secret @('-Name', 'x')
            $r.Code | Should -Be 4
            @(Get-Content -LiteralPath (Join-Path $script:stub 'unlock.marker')).Count | Should -Be 1
        }
        It 'exits 4 with no session file and no variable when unlock is refused' {
            Remove-Item -LiteralPath $script:sessionFile
            (Invoke-Secret @('-Name', 'x', '-NoUnlock')).Code | Should -Be 4
        }
    }

    Context 'agent home (USERPROFILE redirected)' {
        # Regression: in an agent home USERPROFILE\.bwdata does not exist, so the session file was never found.
        It 'finds the session file and hands bw the real profile instead of the agent home' {
            $env:USERPROFILE = $script:agentHome
            $r = Invoke-Secret @('-Name', 'probe-home')
            $r.Code | Should -Be 0
            $r.Out | Should -Be $script:realHome
        }
        It 'leaves USERPROFILE alone when it is not an agent home (fixtures and overrides keep working)' {
            $other = Join-Path $script:fx 'plain-profile'
            New-Item -ItemType Directory -Force $other | Out-Null
            $env:PCAI_MACHINE_REAL_HOME = $null
            $env:USERPROFILE = $other
            New-Item -ItemType Directory -Force (Join-Path $other '.bwdata') | Out-Null
            [IO.File]::WriteAllText((Join-Path $other '.bwdata\session.txt'), $script:good)
            $r = Invoke-Secret @('-Name', 'probe-home')
            $r.Code | Should -Be 0
            $r.Out | Should -Be $other
        }
    }

    Context 'bws store' {
        It 'returns a value by exact key' {
            $r = Invoke-Secret @('-Name', 'KEY_A', '-Store', 'bws')
            $r.Code | Should -Be 0; $r.Out | Should -Be 'bws-value-a'
        }
        It 'exits 3, 5, 9 for a missing, duplicated and empty key' {
            (Invoke-Secret @('-Name', 'NOPE', '-Store', 'bws')).Code | Should -Be 3
            (Invoke-Secret @('-Name', 'DUP', '-Store', 'bws')).Code | Should -Be 5
            (Invoke-Secret @('-Name', 'EMPTYKEY', '-Store', 'bws')).Code | Should -Be 9
        }
        It 'is case-sensitive, like bws keys' { (Invoke-Secret @('-Name', 'key_a', '-Store', 'bws')).Code | Should -Be 3 }
        It 'exits 4 when the token is rejected or absent' {
            $env:BWS_ACCESS_TOKEN = 'wrong'
            (Invoke-Secret @('-Name', 'KEY_A', '-Store', 'bws')).Code | Should -Be 4
            $env:BWS_ACCESS_TOKEN = $null
            $env:PCAI_MACHINE_REAL_HOME = $script:realHome   # no .config\bws\.token in the fixture
            (Invoke-Secret @('-Name', 'KEY_A', '-Store', 'bws')).Code | Should -Be 4
        }
        It '-Exists answers without printing the value' {
            $r = Invoke-Secret @('-Name', 'KEY_A', '-Store', 'bws', '-Exists')
            $r.Code | Should -Be 0; $r.Out | Should -Be 'true'
        }
    }

    Context 'gh store' {
        It 'answers -Exists for a secret name' {
            (Invoke-Secret @('-Name', 'PRESENT', '-Store', 'gh', '-Repo', 'o/r', '-Exists')).Code | Should -Be 0
            (Invoke-Secret @('-Name', 'ABSENT', '-Store', 'gh', '-Repo', 'o/r', '-Exists')).Code | Should -Be 3
        }
        It 'refuses to return a value, because GitHub never reveals one (exit 8)' {
            $r = Invoke-Secret @('-Name', 'PRESENT', '-Store', 'gh', '-Repo', 'o/r')
            $r.Code | Should -Be 8
            $r.Out | Should -BeNullOrEmpty
        }
        It 'needs a scope (exit 2) and maps an unauthenticated gh to 4' {
            (Invoke-Secret @('-Name', 'P', '-Store', 'gh', '-Exists')).Code | Should -Be 2
            (Invoke-Secret @('-Name', 'P', '-Store', 'gh', '-Repo', 'unauth/r', '-Exists')).Code | Should -Be 4
        }
    }

    Context 'auto store' {
        It 'falls through to bws when bw does not have the name' {
            $r = Invoke-Secret @('-Name', 'KEY_A', '-Store', 'auto')
            $r.Code | Should -Be 0; $r.Out | Should -Be 'bws-value-a'
        }
        It 'reports not found only when both stores lack the name' {
            (Invoke-Secret @('-Name', 'missing', '-Store', 'auto')).Code | Should -Be 3
        }
    }

    Context 'help and dry run (AGENTS.md contract for write-capable entry points)' {
        # The default path may unlock the vault, so a session that does not work is the case where a dry run
        # would do the most harm if it leaked through: the stale file forces the unlock branch.
        BeforeEach { [IO.File]::WriteAllText($script:sessionFile, 'stale-file-session-bbbbbbbbbbbbbbbb') }

        It 'prints usage and exits 0 for <flag>, touching no store' -ForEach @(
            @{ flag = '-h' }, @{ flag = '-help' }, @{ flag = '--help' }, @{ flag = '-Help' }
        ) {
            $r = Invoke-Secret @($flag)
            $r.Code | Should -Be 0
            $r.Out | Should -Match '^Usage: Get-MachineSecret\.ps1'
            $r.Out | Should -Match '-DryRun'
            Test-Path (Join-Path $script:stub 'unlock.marker') | Should -BeFalse
            Test-Path $script:calls | Should -BeFalse
        }
        It 'prints usage for <flag> even when -Name is also given (the flag must not be swallowed as a value)' -ForEach @(
            @{ flag = '--help' }, @{ flag = '-h' }
        ) {
            $r = Invoke-Secret @('-Name', 'x', $flag)
            $r.Code | Should -Be 0
            $r.Out | Should -Match '^Usage:'
            Test-Path $script:calls | Should -BeFalse
        }
        It '<flag> describes the read and suppresses every side effect (store=<store>)' -ForEach @(
            @{ flag = '-DryRun'; store = 'bw'; extra = @() },
            @{ flag = '--DryRun'; store = 'bw'; extra = @() },
            @{ flag = '-DryRun'; store = 'auto'; extra = @() },
            @{ flag = '-DryRun'; store = 'bws'; extra = @() },
            @{ flag = '-DryRun'; store = 'gh'; extra = @('-Repo', 'o/r', '-Exists') }
        ) {
            $before = [IO.File]::ReadAllText($script:sessionFile)
            $stamp = (Get-Item -LiteralPath $script:sessionFile).LastWriteTimeUtc
            $r = Invoke-Secret (@('-Name', 'some item', '-Store', $store, $flag) + $extra)
            $r.Code | Should -Be 0
            $r.Out | Should -Match '^DRYRUN would '
            $r.Out | Should -Match "store=$store name=some item"
            $r.Err | Should -BeNullOrEmpty
            # No value reached output, and no tool or unlock script was started.
            ($r.Out + $r.Err) | Should -Not -Match 'value-for|bws-value'
            foreach ($marker in $script:calls, (Join-Path $script:stub 'unlock.marker'), (Join-Path $script:stub 'bws.calls'), (Join-Path $script:stub 'gh.calls')) {
                Test-Path $marker | Should -BeFalse -Because "$marker means a store or the unlock script ran during a dry run"
            }
            # The protected session file is untouched (content and timestamp).
            [IO.File]::ReadAllText($script:sessionFile) | Should -Be $before
            (Get-Item -LiteralPath $script:sessionFile).LastWriteTimeUtc | Should -Be $stamp
        }
        It 'positive control: the same stale-session call without -DryRun does run bw and the unlock script' {
            $r = Invoke-Secret @('-Name', 'some item')
            $r.Code | Should -Be 0
            Test-Path (Join-Path $script:stub 'unlock.marker') | Should -BeTrue
            Test-Path $script:calls | Should -BeTrue
            (Invoke-Secret @('-Name', 'KEY_A', '-Store', 'bws')).Code | Should -Be 0
            Test-Path (Join-Path $script:stub 'bws.calls') | Should -BeTrue
            (Invoke-Secret @('-Name', 'PRESENT', '-Store', 'gh', '-Repo', 'o/r', '-Exists')).Code | Should -Be 0
            Test-Path (Join-Path $script:stub 'gh.calls') | Should -BeTrue
        }
        It '-DryRun still rejects a bad name (exit 2) so a dry run is a faithful preview' {
            (Invoke-Secret @('-Name', '-x', '-DryRun')).Code | Should -Be 2
        }
        It 'dot-sourced Get-MachineSecret -DryRun returns the description and runs nothing' {
            $o = & $script:pwsh -NoProfile -Command ". '$script:script'; Get-MachineSecret -Name n -Store auto -DryRun"
            ($o -join "`n") | Should -Match '^DRYRUN would '
            Test-Path (Join-Path $script:stub 'unlock.marker') | Should -BeFalse
            Test-Path $script:calls | Should -BeFalse
        }
    }

    Context 'unlock fallback timeout' {
        BeforeEach { [IO.File]::WriteAllText($script:sessionFile, 'stale-file-session-bbbbbbbbbbbbbbbb') }
        It 'applies the caller''s limit to the unlock and reports a timeout (7), not a lock (4)' {
            Set-Content -LiteralPath (Join-Path $script:stub 'unlock.slow') -Value 1
            $r = Invoke-Secret @('-Name', 'x', '-TimeoutSeconds', '5')
            $r.Code | Should -Be 7
            $r.Err | Should -Match 'error=Timeout'
            $r.Out | Should -BeNullOrEmpty
            Test-Path (Join-Path $script:stub 'unlock.marker') | Should -BeTrue
        }
        It 'positive control: the same slow unlock succeeds when the limit allows it' {
            Set-Content -LiteralPath (Join-Path $script:stub 'unlock.slow') -Value 1
            $r = Invoke-Secret @('-Name', 'x', '-TimeoutSeconds', '60')
            $r.Code | Should -Be 0
            $r.Out | Should -Be 'value-for-password-of-x'
        }
        It 'still reports a lock (4) when the unlock fails quickly' {
            Set-Content -LiteralPath (Join-Path $script:stub 'unlock.fail') -Value 1
            (Invoke-Secret @('-Name', 'x', '-TimeoutSeconds', '5')).Code | Should -Be 4
        }
    }

    Context 'bw item JSON shapes (StrictMode 3.0)' {
        It 'exits 3 (not 1) for a custom field on an item that has no fields property' {
            Set-Content -LiteralPath (Join-Path $script:stub 'item.json') -Value '{"name":"x","login":{"username":"u"}}'
            $r = Invoke-Secret @('-Name', 'it', '-Field', 'custom')
            $r.Code | Should -Be 3
            $r.Err | Should -Match 'error=NotFound store=bw name=it'
            $r.Err | Should -Not -Match 'unexpected error'
        }
        It 'exits 3 for a null fields property and for an empty list' {
            foreach ($j in '{"name":"x","fields":null}', '{"name":"x","fields":[]}') {
                Set-Content -LiteralPath (Join-Path $script:stub 'item.json') -Value $j
                (Invoke-Secret @('-Name', 'it', '-Field', 'custom')).Code | Should -Be 3
            }
        }
        It 'exits 9 for a field entry that has a name but no value' {
            Set-Content -LiteralPath (Join-Path $script:stub 'item.json') -Value '{"name":"x","fields":[{"name":"custom"}]}'
            (Invoke-Secret @('-Name', 'it', '-Field', 'custom')).Code | Should -Be 9
        }
        It 'positive control: an item that has the field still returns it' {
            (Invoke-Secret @('-Name', 'it', '-Field', 'custom')).Out | Should -Be 'custom-value'
        }
    }

    Context 'auto store: absence needs every store to say so' {
        It '-Exists is true when bws has it even though bw is locked' {
            [IO.File]::WriteAllText($script:sessionFile, 'stale-file-session-bbbbbbbbbbbbbbbb')
            $r = Invoke-Secret @('-Name', 'KEY_A', '-Store', 'auto', '-Exists', '-NoUnlock')
            $r.Code | Should -Be 0; $r.Out | Should -Be 'true'
        }
        It '-Exists is false (exit 3) only when both stores answered not found (positive control)' {
            $r = Invoke-Secret @('-Name', 'missing', '-Store', 'auto', '-Exists')
            $r.Code | Should -Be 3; $r.Out | Should -Be 'false'
        }
        It '-Exists propagates Locked (4), not false, when bw is locked and bws does not have the name' {
            [IO.File]::WriteAllText($script:sessionFile, 'stale-file-session-bbbbbbbbbbbbbbbb')
            $r = Invoke-Secret @('-Name', 'missing', '-Store', 'auto', '-Exists', '-NoUnlock')
            $r.Code | Should -Be 4
            $r.Out | Should -Not -Be 'false'
            $r.Err | Should -Match 'error=Locked'
        }
        It '-Exists propagates Locked (4) when bw says not found but the bws token is rejected' {
            $env:BWS_ACCESS_TOKEN = 'wrong'
            $r = Invoke-Secret @('-Name', 'missing', '-Store', 'auto', '-Exists')
            $r.Code | Should -Be 4
            $r.Out | Should -Not -Be 'false'
        }
        It '-Exists propagates ToolMissing (6) when bws is not installed and bw says not found' {
            $env:MACHINE_SECRET_BWS = Join-Path $script:stub 'no-such-bws.cmd'
            $r = Invoke-Secret @('-Name', 'missing', '-Store', 'auto', '-Exists')
            $r.Code | Should -Be 6
            $r.Out | Should -Not -Be 'false'
        }
        It 'a value read reports Locked (4), not NotFound (3), when bw does not have it and bws cannot be asked' {
            $env:BWS_ACCESS_TOKEN = 'wrong'
            (Invoke-Secret @('-Name', 'missing', '-Store', 'auto')).Code | Should -Be 4
        }
    }
    Context 'Windows PowerShell 5.1' -Skip:(-not (Get-Command powershell.exe -ErrorAction SilentlyContinue)) {
        It 'behaves the same under powershell.exe (value and a typed failure)' {
            $ok = Invoke-Secret @('-Name', 'x') 'powershell.exe'
            $ok.Code | Should -Be 0; $ok.Out | Should -Be 'value-for-password-of-x'
            (Invoke-Secret @('-Name', 'missing') 'powershell.exe').Code | Should -Be 3
        }
    }

    Context 'dot-sourced function' {
        It 'throws an error whose id carries the kind' {
            $id = & $script:pwsh -NoProfile -Command ". '$script:script'; try { Get-MachineSecret -Name missing } catch { `$_.FullyQualifiedErrorId }"
            $id | Should -Be 'MachineSecret.NotFound'
        }
    }
}
