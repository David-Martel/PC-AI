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
