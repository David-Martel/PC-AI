#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

# The merge autopilot's claude reviewer can only log in through <config dir>/.credentials.json,
# because the autopilot drops TOKEN/AUTH variables from the reviewer's environment. These tests
# protect the helper that writes that file: it must refuse anything that is not a setup-token,
# merge instead of overwriting (a shared ~/.claude also holds mcpOAuth), keep the file owner-only,
# and never print the token.
# Docs: docs/usb4/fleet-storage.md#claude-reviewer-login-on-dtm-work
BeforeAll {
    $script:Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $script:Helper = Join-Path $script:Root 'Tools' 'SystemScripts' 'install-claude-reviewer-token.sh'
    $script:Bash = 'C:\Program Files\Git\bin\bash.exe'
    # A fake token with the real shape; never a real credential.
    $script:Fake = 'sk-ant-oat01-' + ('A' * 95)

    function Invoke-Helper([string]$Stdin, [string[]]$HelperArgs, [string]$PathPrefix = '') {
        $unix = ($script:Helper -replace '\\', '/') -replace '^([A-Za-z]):', { '/' + $_.Groups[1].Value.ToLower() }
        $quoted = ($HelperArgs | ForEach-Object { "'$_'" }) -join ' '
        $envPrefix = if ($PathPrefix) { "PATH='${PathPrefix}':`$PATH " } else { '' }
        $out = $Stdin | & $script:Bash -c "${envPrefix}bash '$unix' $quoted" 2>&1
        [pscustomobject]@{ Code = $LASTEXITCODE; Text = ($out | Out-String) }
    }
}

Describe 'install-claude-reviewer-token.sh' -Tag 'Unit', 'Windows' {
    BeforeEach {
        $script:Dir = Join-Path ([IO.Path]::GetTempPath()) ("crt-" + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory $script:Dir | Out-Null
        $script:UnixDir = ($script:Dir -replace '\\', '/') -replace '^([A-Za-z]):', { '/' + $_.Groups[1].Value.ToLower() }
    }
    AfterEach { Remove-Item -Recurse -Force $script:Dir -ErrorAction SilentlyContinue }

    It 'has LF line endings, because the WSL shell cannot run CRLF' {
        [IO.File]::ReadAllBytes($script:Helper) | Should -Not -Contain ([byte]13)
    }

    It 'refuses stdin that is not a setup-token and writes nothing' {
        # An API-key prefix built at run time, so no key-shaped literal sits in the source.
        $r = Invoke-Helper (('sk-ant-', 'api03-', 'x' * 95) -join '') @('--config-dir', $script:UnixDir)
        $r.Code | Should -Not -Be 0
        $r.Text | Should -Match 'refused'
        Test-Path (Join-Path $script:Dir '.credentials.json') | Should -BeFalse
    }

    It 'merges claudeAiOauth into an existing file, keeps other keys, and never prints the token' {
        $creds = Join-Path $script:Dir '.credentials.json'
        [IO.File]::WriteAllText($creds, '{"mcpOAuth":{"keep":1},"claudeAiOauth":{"accessToken":""}}')
        # A CRLF-terminated token, as a PowerShell pipe sends it.
        $r = Invoke-Helper ($script:Fake + "`r`n") @('--config-dir', $script:UnixDir, '--issued', '2025-12-01')
        $r.Code | Should -Be 0
        $r.Text | Should -Not -Match 'AAAAAAAAAA'
        $data = Get-Content -Raw $creds | ConvertFrom-Json
        $data.mcpOAuth.keep | Should -Be 1
        $data.claudeAiOauth.accessToken | Should -BeExactly $script:Fake
        $data.claudeAiOauth.expiresAt | Should -Be 1796083200000
        $data.claudeAiOauth.scopes | Should -Be @('user:inference')
        Test-Path "$creds.bak" | Should -BeTrue
    }

    It 'check reports the days left and fails under 30, because the token is never refreshed' {
        $creds = Join-Path $script:Dir '.credentials.json'
        $soon = [DateTimeOffset]::UtcNow.AddDays(10).ToUnixTimeMilliseconds()
        [IO.File]::WriteAllText($creds, "{`"claudeAiOauth`":{`"expiresAt`":$soon}}")
        $r = Invoke-Helper '' @('--check', '--config-dir', $script:UnixDir)
        $r.Code | Should -Be 6
        $r.Text | Should -Match '(9|10) days left'
        $later = [DateTimeOffset]::UtcNow.AddDays(200).ToUnixTimeMilliseconds()
        [IO.File]::WriteAllText($creds, "{`"claudeAiOauth`":{`"expiresAt`":$later}}")
        (Invoke-Helper '' @('--check', '--config-dir', $script:UnixDir)).Code | Should -Be 0
    }

    It 'check-notify posts to the bus only when the check fails' {
        # A fake agent-bus records its arguments, so the test never posts to the real bus.
        $fake = Join-Path $script:Dir 'bin'
        New-Item -ItemType Directory $fake | Out-Null
        [IO.File]::WriteAllText((Join-Path $fake 'agent-bus'), "#!/bin/sh`nprintf '%s\n' `"`$@`" > `"`$(dirname `"`$0`")/posted`"`n")
        $fakeUnix = ($fake -replace '\\', '/') -replace '^([A-Za-z]):', { '/' + $_.Groups[1].Value.ToLower() }
        & $script:Bash -c "chmod +x '$fakeUnix/agent-bus'"
        $creds = Join-Path $script:Dir '.credentials.json'
        $posted = Join-Path $fake 'posted'

        $later = [DateTimeOffset]::UtcNow.AddDays(200).ToUnixTimeMilliseconds()
        [IO.File]::WriteAllText($creds, "{`"claudeAiOauth`":{`"expiresAt`":$later}}")
        (Invoke-Helper '' @('--check-notify', '--config-dir', $script:UnixDir) $fakeUnix).Code | Should -Be 0
        Test-Path $posted | Should -BeFalse

        $soon = [DateTimeOffset]::UtcNow.AddDays(10).ToUnixTimeMilliseconds()
        [IO.File]::WriteAllText($creds, "{`"claudeAiOauth`":{`"expiresAt`":$soon}}")
        (Invoke-Helper '' @('--check-notify', '--config-dir', $script:UnixDir) $fakeUnix).Code | Should -Be 6
        $sent = Get-Content -Raw $posted
        $sent | Should -Match 'machine-hygiene'
        $sent | Should -Match 'days left'
    }

    It 'writes nothing in dry-run mode' {
        $r = Invoke-Helper $script:Fake @('--config-dir', $script:UnixDir, '--dry-run')
        $r.Code | Should -Be 0
        $r.Text | Should -Match 'dry run'
        Test-Path (Join-Path $script:Dir '.credentials.json') | Should -BeFalse
    }
}
