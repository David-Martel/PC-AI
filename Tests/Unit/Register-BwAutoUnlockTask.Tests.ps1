#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

# Why this file exists: Register-BwAutoUnlockTask.ps1 registered `pwsh.exe -WindowStyle Hidden` directly. Under
# Windows Terminal as the default terminal that opens a visible terminal at every logon, and closing it kills the
# unlock with 0xC000013A (dtm-p1gen9, 2026-12-07). The action is now built by Get-BwAutoUnlockAction, pinned here
# without touching Task Scheduler. Reviewed: docs/scheduled-tasks/LAUNCHER.md.

BeforeAll {
    $script:Tool = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'Tools\SystemScripts\Machine\Register-BwAutoUnlockTask.ps1'
    . $script:Tool
}

Describe 'Get-BwAutoUnlockAction' {
    It 'runs the unlock through the windowless launcher with a timeout when a launcher is deployed' {
        $a = Get-BwAutoUnlockAction -LauncherPath 'C:\l\dtm-task-run.exe' -PwshPath 'C:\Program Files\PowerShell\7\pwsh.exe' -ScriptPath 'C:\r\Unlock-BwVault.ps1'
        $a.Execute | Should -Be 'C:\l\dtm-task-run.exe'
        $a.Argument | Should -Be '--name "BW-Auto-Unlock" --timeout 290 -- "C:\Program Files\PowerShell\7\pwsh.exe" -NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -File "C:\r\Unlock-BwVault.ps1" -Quiet -PersistSession'
    }

    It 'falls back to pwsh directly, with the same child arguments, when no launcher exists (positive control)' {
        $a = Get-BwAutoUnlockAction -LauncherPath $null -PwshPath 'C:\p\pwsh.exe' -ScriptPath 'C:\r\Unlock-BwVault.ps1'
        $a.Execute | Should -Be 'C:\p\pwsh.exe'
        $a.Argument | Should -Be '-NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -File "C:\r\Unlock-BwVault.ps1" -Quiet -PersistSession'
    }
}

Describe 'Resolve-BwTaskLauncher' {
    # Why: the documented deployed\bin copy is absent on some hosts, which run the qualified cohort under
    # deployed\task-launcher\<cohort>; dtm-work and dtm-super-nuc have only deployed\bin.
    It 'prefers deployed\bin, then the newest task-launcher cohort, then nothing' {
        $root = Join-Path $TestDrive 'deployed'
        Resolve-BwTaskLauncher -DeployedRoot $root | Should -BeNullOrEmpty
        $cohort = Join-Path $root 'task-launcher\abc'; New-Item -ItemType Directory -Force $cohort | Out-Null
        Set-Content (Join-Path $cohort 'dtm-task-run.exe') 'x'
        Resolve-BwTaskLauncher -DeployedRoot $root | Should -Be (Join-Path $cohort 'dtm-task-run.exe')
        $bin = Join-Path $root 'bin'; New-Item -ItemType Directory -Force $bin | Out-Null
        Set-Content (Join-Path $bin 'dtm-task-run.exe') 'x'
        Resolve-BwTaskLauncher -DeployedRoot $root | Should -Be (Join-Path $bin 'dtm-task-run.exe')
    }
}

Describe 'Get-BwAutoUnlockTaskDefinition' {
    # Why: on a headless host nobody signs in (the owner's Microsoft account is passwordless and autologon is off), so
    # an Interactive, logon-only task never fires after a reboot and every secret consumer then finds the vault locked.
    # dtm-work, dtm-super-nuc and dtm-p1gen9 run the S4U shape below (owner decision 2026-12-08: keep the startup
    # auto-unlock on every host). These tests pin the definition that Register-ScheduledTask receives, so a
    # regression to Interactive or to a logon-only trigger fails here instead of at the next unattended reboot.
    BeforeAll {
        $script:Spec = Get-BwAutoUnlockAction -LauncherPath 'C:\l\dtm-task-run.exe' -PwshPath 'C:\p\pwsh.exe' -ScriptPath 'C:\r\Unlock-BwVault.ps1'
        $script:Def = Get-BwAutoUnlockTaskDefinition -UserId 'TESTHOST\david' -Spec $script:Spec -WorkingDirectory 'C:\r'
        $script:TriggerKinds = @($script:Def.Triggers | ForEach-Object { $_.CimClass.CimClassName })
    }

    It 'runs as S4U so it needs neither a desktop nor a signed-in session' {
        [string]$script:Def.Principal.LogonType | Should -Be 'S4U'
        [string]$script:Def.Principal.UserId | Should -Be 'TESTHOST\david'
        [string]$script:Def.Principal.RunLevel | Should -Be 'Limited'
    }

    It 'never registers an Interactive or InteractiveOrPassword principal (the logon-only shape that missed every headless boot)' {
        [string]$script:Def.Principal.LogonType | Should -Not -Match 'Interactive'
    }

    It 'keeps the logon trigger and adds an at-startup trigger' {
        $script:TriggerKinds | Should -Contain 'MSFT_TaskLogonTrigger'
        $script:TriggerKinds | Should -Contain 'MSFT_TaskBootTrigger'
        $script:TriggerKinds.Count | Should -Be 2
    }

    It 'delays the triggers so GPG-Preset-Passphrase (boot +1 min, logon +0) always runs first' {
        # Why: each `bw unlock` issues a new session key. If the BW unlock ran before the GPG preset's own
        # fallback unlock, the persisted BW_SESSION would be dead and every later session would see `locked`
        # (seen on dtm-work 2026-12-07 23:36 -> 23:38).
        $boot = $script:Def.Triggers | Where-Object { $_.CimClass.CimClassName -eq 'MSFT_TaskBootTrigger' }
        $logon = $script:Def.Triggers | Where-Object { $_.CimClass.CimClassName -eq 'MSFT_TaskLogonTrigger' }
        $boot.Delay | Should -Be 'PT3M'
        $logon.Delay | Should -Be 'PT1M'
        [string]$logon.UserId | Should -Be 'TESTHOST\david'
    }

    It 'runs at normal priority so a CPU-saturated host cannot starve the unlock past its time limit' {
        # Why: Task Scheduler's default priority 7 is BelowNormal. On dtm-p1gen9 (2026-12-08) the S4U unlock sat
        # at about 1 s of CPU for over 120 s behind Defender and rustc and hit the 290 s launcher timeout (0x41306);
        # at priority 4 the same run finished in about 50 s with 0x0.
        $script:Def.Settings.Priority | Should -Be 4
    }

    It 'passes the launcher action through unchanged and keeps the 5-minute limit' {
        $script:Def.Action.Execute | Should -Be 'C:\l\dtm-task-run.exe'
        $script:Def.Action.Arguments | Should -Be $script:Spec.Argument
        $script:Def.Action.WorkingDirectory | Should -Be 'C:\r'
        $script:Def.Settings.ExecutionTimeLimit | Should -Be 'PT5M'
        $script:Def.Settings.StartWhenAvailable | Should -BeTrue
        $script:Def.Settings.DisallowStartIfOnBatteries | Should -BeFalse
    }
}

Describe 'Register-BwAutoUnlockTaskDefinition' {
    # Why: S4U needs the "Log on as a batch job" right. Where Task Scheduler refuses it the install must still leave a
    # working (logon-only) task and say so, as Install-PcaiLinkHealthTrigger.ps1 does, rather than fail outright.
    BeforeAll {
        $script:Spec = Get-BwAutoUnlockAction -LauncherPath $null -PwshPath 'C:\p\pwsh.exe' -ScriptPath 'C:\r\Unlock-BwVault.ps1'
    }

    It 'registers the S4U definition and reports S4U when Task Scheduler accepts it' {
        Mock Register-ScheduledTask { }
        $mode = Register-BwAutoUnlockTaskDefinition -TaskName 'BW-Auto-Unlock' -UserId 'TESTHOST\david' -Spec $script:Spec -WorkingDirectory 'C:\r' -Description 'd'
        $mode | Should -Be 'S4U'
        Should -Invoke Register-ScheduledTask -Times 1 -Exactly -ParameterFilter { [string]$Principal.LogonType -eq 'S4U' -and $Trigger.Count -eq 2 -and $TaskName -eq 'BW-Auto-Unlock' }
    }

    It 'falls back to an Interactive task with a warning when S4U is refused (positive control for the S4U assertions)' {
        Mock Register-ScheduledTask { if ([string]$Principal.LogonType -eq 'S4U') { throw 'Access is denied (no batch logon right)' } }
        $mode = Register-BwAutoUnlockTaskDefinition -TaskName 'BW-Auto-Unlock' -UserId 'TESTHOST\david' -Spec $script:Spec -WorkingDirectory 'C:\r' -Description 'd' -WarningVariable w -WarningAction SilentlyContinue
        $mode | Should -Match '^Interactive'
        "$w" | Should -Match 'S4U'
        Should -Invoke Register-ScheduledTask -Times 2 -Exactly
        Should -Invoke Register-ScheduledTask -Times 1 -Exactly -ParameterFilter { [string]$Principal.LogonType -eq 'Interactive' }
    }
}
