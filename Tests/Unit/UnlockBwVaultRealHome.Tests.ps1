#Requires -Version 7.0
# Unlock-BwVault.ps1 must reach the real profile's .machine and .bwdata when a Claude Code session has redirected
# USERPROFILE and HOME to ...\agent-homes\<id>\home, and must leave the caller's variables as it found them.
#
# Regression (measured on dtm-p1gen9, 2026-12-14): in an agent home the launcher returned exit 1 in 8 s
# ("Bitwarden session initialization failed") while the same call with the real USERPROFILE returned 0, because
# the backend looks for the protected session file and master-password file under $env:USERPROFILE\.bwdata.
# The backend here is a stub in a temporary profile; no vault or credential is read.
Set-StrictMode -Version Latest

Describe 'Unlock-BwVault real-home handling' -Tag 'Unit' {
    BeforeAll {
        $script:unlock = (Resolve-Path (Join-Path $PSScriptRoot '../../Tools/SystemScripts/Machine/Unlock-BwVault.ps1')).Path
        $script:pwsh = (Get-Process -Id $PID).Path
        $script:fx = Join-Path ([IO.Path]::GetTempPath()) ('pcai-unlockhome-' + [guid]::NewGuid().ToString('N'))
        $script:real = Join-Path $script:fx 'real'
        $script:agent = Join-Path $script:fx 'agent-homes\a1\home'
        New-Item -ItemType Directory -Force (Join-Path $script:real '.machine'), $script:agent | Out-Null
        $script:seen = Join-Path $script:fx 'seen.txt'
        # Stub backend: fails unless USERPROFILE is the fixture's real profile, and records what it saw.
        Set-Content -LiteralPath (Join-Path $script:real '.machine\SecretBackendUtilities.ps1') -Value @"
function Initialize-BitwardenSessionFromBackends {
    [CmdletBinding()] param([switch]`$Quiet, [switch]`$Refresh)
    Set-Content -LiteralPath '$($script:seen)' -Value "USERPROFILE=`$env:USERPROFILE;HOME=`$env:HOME"
    if (`$env:USERPROFILE -ne '$($script:real)') { return [pscustomobject]@{ Success = `$false } }
    `$env:BW_SESSION = 'stub-nonsecret-session-0000'
    [pscustomobject]@{ Success = `$true }
}
"@
        $script:run = {
            param([string]$ProfileDir, [string]$RealOverride)
            $cmd = "`$env:USERPROFILE='$ProfileDir'; `$env:HOME='$ProfileDir'; " +
                $(if ($RealOverride) { "`$env:PCAI_MACHINE_REAL_HOME='$RealOverride'; " } else { '' }) +
                ". '$($script:unlock)'; `$rc = Invoke-BwVaultUnlock -Quiet; " +
                "'rc=' + `$rc; 'after=' + `$env:USERPROFILE + '|' + `$env:HOME; 'session=' + [bool]`$env:BW_SESSION"
            & $script:pwsh -NoLogo -NoProfile -NonInteractive -Command $cmd 2>&1 | ForEach-Object { "$_" }
        }
    }
    AfterAll { Remove-Item -LiteralPath $script:fx -Recurse -Force -ErrorAction SilentlyContinue }

    It 'succeeds from an agent home by using the real profile, and restores the redirected variables afterwards' {
        Remove-Item -LiteralPath $script:seen -ErrorAction SilentlyContinue
        $out = & $script:run $script:agent $script:real
        $out | Should -Contain 'rc=0'
        $out | Should -Contain 'session=True'
        (Get-Content -LiteralPath $script:seen) | Should -Be "USERPROFILE=$($script:real);HOME=$($script:real)"
        $out | Should -Contain "after=$($script:agent)|$($script:agent)"
    }
    It 'fails the way the old launcher did when the backend only sees the agent home (positive control for the stub)' {
        # Not an agent-home path, so the launcher must not substitute anything: the stub then rejects the profile.
        $plain = Join-Path $script:fx 'plain'
        New-Item -ItemType Directory -Force (Join-Path $plain '.machine') | Out-Null
        Copy-Item (Join-Path $script:real '.machine\SecretBackendUtilities.ps1') (Join-Path $plain '.machine')
        $out = & $script:run $plain $null
        $out | Should -Contain 'rc=1'
        (Get-Content -LiteralPath $script:seen) | Should -Be "USERPROFILE=$plain;HOME=$plain"
        $out | Should -Contain "after=$plain|$plain"
    }
}
