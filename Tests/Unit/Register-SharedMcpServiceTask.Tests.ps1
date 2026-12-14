#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

# Why this file exists: Register-SharedMcpServiceTask.ps1 turns an MCP server into a long-lived service that every
# agent session shares (dtm-p1gen9 pilot, 2026-12-11). The service fails quietly in exactly the ways a task
# definition can drift:
# - the default 72 h execution limit kills it on day three;
# - a battery flag stops it on a laptop;
# - Parallel or Queue instances start a second copy that cannot bind the port;
# - a missing repetition trigger means a crash is never restarted;
# - an Interactive principal means nothing runs after an unattended reboot.
# These tests pin the definition and the launcher command line without touching Task Scheduler.
# Reviewed: docs/scheduled-tasks/SHARED_MCP.md, docs/scheduled-tasks/LAUNCHER.md.

BeforeAll {
    $script:Tool = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'Tools\SystemScripts\Machine\Register-SharedMcpServiceTask.ps1'
    # -Name is mandatory; dot-sourcing defines the functions and the guard at the end skips registration.
    . $script:Tool -Name 'pester'
}

Describe 'ConvertTo-SharedMcpArgumentString' {
    # Why: dtm-task-run hands the text after '--' to CreateProcess unchanged, so this string is the server's argv.
    It 'quotes only arguments with whitespace or empty values' {
        ConvertTo-SharedMcpArgumentString -Arguments @('--port', '8411', '--db-path', 'C:\Users\a b\kg.db', '') |
            Should -Be '--port 8411 --db-path "C:\Users\a b\kg.db" ""'
    }

    It 'refuses an embedded double quote instead of guessing CRT escaping' {
        { ConvertTo-SharedMcpArgumentString -Arguments @('--x', 'a"b') } | Should -Throw '*double quote*'
    }

    It 'returns an empty string for no arguments' {
        ConvertTo-SharedMcpArgumentString -Arguments @() | Should -Be ''
    }
}

Describe 'Get-SharedMcpTaskAction' {
    It 'runs the server through dtm-task-run with no --timeout, because a service must not be killed on a timer' {
        $a = Get-SharedMcpTaskAction -TaskName 'SharedMcp-memory' -LauncherPath 'C:\l\dtm-task-run.exe' `
            -Executable 'C:\s\memory-mcp-rs.exe' -ServerArgs @('--stream', '--stateless', '--port', '8411')
        $a.Execute | Should -Be 'C:\l\dtm-task-run.exe'
        $a.Argument | Should -Be '--name "SharedMcp-memory" -- "C:\s\memory-mcp-rs.exe" --stream --stateless --port 8411'
        $a.Argument | Should -Not -Match '--timeout'
    }
}

Describe 'Get-SharedMcpTaskDefinition' {
    BeforeAll {
        $script:Spec = Get-SharedMcpTaskAction -TaskName 'SharedMcp-t' -LauncherPath 'C:\l\dtm-task-run.exe' -Executable 'C:\s\srv.exe'
        $script:Def = Get-SharedMcpTaskDefinition -UserId 'TESTHOST\david' -Spec $script:Spec -WorkingDirectory 'C:\s'
        $script:Kinds = @($script:Def.Triggers | ForEach-Object { $_.CimClass.CimClassName })
    }

    It 'runs as S4U with limited rights, so it starts after an unattended reboot without a desktop' {
        [string]$script:Def.Principal.LogonType | Should -Be 'S4U'
        [string]$script:Def.Principal.RunLevel | Should -Be 'Limited'
        [string]$script:Def.Principal.UserId | Should -Be 'TESTHOST\david'
    }

    It 'has no execution time limit (the 72 h default would end the service)' {
        $script:Def.Settings.ExecutionTimeLimit | Should -Be 'PT0S'
    }

    It 'never starts a second copy, which could not bind the port' {
        [string]$script:Def.Settings.MultipleInstances | Should -Be 'IgnoreNew'
    }

    It 'keeps running on battery' {
        $script:Def.Settings.DisallowStartIfOnBatteries | Should -BeFalse
        $script:Def.Settings.StopIfGoingOnBatteries | Should -BeFalse
        $script:Def.Settings.StartWhenAvailable | Should -BeTrue
    }

    It 'supervises the server with a 1-minute repetition, plus startup and logon triggers' {
        $script:Kinds | Should -Contain 'MSFT_TaskTimeTrigger'
        $script:Kinds | Should -Contain 'MSFT_TaskBootTrigger'
        $script:Kinds | Should -Contain 'MSFT_TaskLogonTrigger'
        $tick = $script:Def.Triggers | Where-Object { $_.CimClass.CimClassName -eq 'MSFT_TaskTimeTrigger' }
        $tick.Repetition.Interval | Should -Be 'PT1M'
        # Empty duration means "repeat indefinitely"; a finite one would stop supervising.
        $tick.Repetition.Duration | Should -BeNullOrEmpty
    }

    It 'drops the startup trigger for the Interactive fallback, which cannot run before logon (positive control)' {
        $def = Get-SharedMcpTaskDefinition -UserId 'TESTHOST\david' -Spec $script:Spec -WorkingDirectory 'C:\s' -LogonType Interactive
        [string]$def.Principal.LogonType | Should -Be 'Interactive'
        @($def.Triggers | ForEach-Object { $_.CimClass.CimClassName }) | Should -Not -Contain 'MSFT_TaskBootTrigger'
    }
}

Describe 'Resolve-SharedMcpLauncher' {
    It 'prefers deployed\bin, then the newest task-launcher cohort, then nothing' {
        $root = Join-Path $TestDrive 'deployed'
        Resolve-SharedMcpLauncher -DeployedRoot $root | Should -BeNullOrEmpty
        $cohort = Join-Path $root 'task-launcher\abc'; New-Item -ItemType Directory -Force $cohort | Out-Null
        Set-Content (Join-Path $cohort 'dtm-task-run.exe') 'x'
        Resolve-SharedMcpLauncher -DeployedRoot $root | Should -Be (Join-Path $cohort 'dtm-task-run.exe')
        $bin = Join-Path $root 'bin'; New-Item -ItemType Directory -Force $bin | Out-Null
        Set-Content (Join-Path $bin 'dtm-task-run.exe') 'x'
        Resolve-SharedMcpLauncher -DeployedRoot $root | Should -Be (Join-Path $bin 'dtm-task-run.exe')
    }
}

Describe 'Get-PortListener and Test-SharedMcpListenerOwner' {
    # Why: several services share one binary (one google-workspace-mcp per account), so an executable-path match
    # cannot prove a listener is this task's. Ownership is the parent dtm-task-run's --name.
    It 'reports a live loopback listener' {
        $l = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
        $l.Start()
        try { Get-PortListener -Port $l.LocalEndpoint.Port | Should -Contain $PID } finally { $l.Stop() }
    }

    It 'accepts only a listener whose parent is this task''s dtm-task-run' {
        Mock Get-CimInstance -ParameterFilter { $Filter -eq 'ProcessId=10' } { [pscustomobject]@{ ParentProcessId = 20 } }
        Mock Get-CimInstance -ParameterFilter { $Filter -eq 'ProcessId=20' } {
            [pscustomobject]@{ Name = 'dtm-task-run.exe'; CommandLine = 'dtm-task-run.exe --name "SharedMcp-a" -- "C:\s\srv.exe"' }
        }
        Test-SharedMcpListenerOwner -ProcessId 10 -TaskName 'SharedMcp-a' -Executable 'C:\s\srv.exe' | Should -BeTrue
        # Same launcher and binary, another task: not ours.
        Test-SharedMcpListenerOwner -ProcessId 10 -TaskName 'SharedMcp-b' -Executable 'C:\s\srv.exe' | Should -BeFalse
    }

    It 'rejects this task''s instance when it still runs the previous binary' {
        # Why: on 2026-12-11 the old definition's repetition tick relaunched the old binary during re-registration,
        # and a --name-only check reported that stale instance as the new service.
        Mock Get-CimInstance -ParameterFilter { $Filter -eq 'ProcessId=10' } { [pscustomobject]@{ ParentProcessId = 20 } }
        Mock Get-CimInstance -ParameterFilter { $Filter -eq 'ProcessId=20' } {
            [pscustomobject]@{ Name = 'dtm-task-run.exe'; CommandLine = 'dtm-task-run.exe --name "SharedMcp-a" -- "C:\old\srv.exe" --http 1' }
        }
        Test-SharedMcpListenerOwner -ProcessId 10 -TaskName 'SharedMcp-a' -Executable 'C:\new\srv.exe' | Should -BeFalse
        Test-SharedMcpListenerOwner -ProcessId 10 -TaskName 'SharedMcp-a' -Executable 'C:\old\srv.exe' | Should -BeTrue
    }

    It 'rejects a listener started outside a launcher (a manual copy of the same binary)' {
        Mock Get-CimInstance -ParameterFilter { $Filter -eq 'ProcessId=10' } { [pscustomobject]@{ ParentProcessId = 30 } }
        Mock Get-CimInstance -ParameterFilter { $Filter -eq 'ProcessId=30' } {
            [pscustomobject]@{ Name = 'pwsh.exe'; CommandLine = 'pwsh.exe -c "srv.exe --name ""SharedMcp-a"""' }
        }
        Test-SharedMcpListenerOwner -ProcessId 10 -TaskName 'SharedMcp-a' -Executable 'C:\s\srv.exe' | Should -BeFalse
    }
}

Describe 'Invoke-SharedMcpRegistration' {
    # Why: AGENTS.md requires write-capable scripts to offer a dry run that changes nothing, and Task Scheduler
    # evidence to be preserved before it changes. These tests mock every mutating cmdlet and count the calls.
    BeforeAll {
        $script:Self = (Get-Process -Id $PID).Path
        $script:Launcher = Join-Path $TestDrive 'dtm-task-run.exe'
        Set-Content -LiteralPath $script:Launcher -Value 'x'
        $script:TaskXml = '<?xml version="1.0" encoding="UTF-16"?><Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task"><Actions><Exec><Command>x.exe</Command></Exec></Actions></Task>'
    }
    BeforeEach {
        $script:Backups = Join-Path $TestDrive ("backups-" + [Guid]::NewGuid().ToString('N'))
        Mock Register-ScheduledTask {}
        Mock Start-ScheduledTask {}
        $script:Calls = [Collections.Generic.List[string]]::new()
        Mock Stop-ScheduledTask { $script:Calls.Add('Stop') }
        Mock Disable-ScheduledTask { $script:Calls.Add('Disable') }
        Mock Enable-ScheduledTask { $script:Calls.Add('Enable') }
        Mock Unregister-ScheduledTask {}
        Mock Export-ScheduledTask { $script:TaskXml }
        Mock Get-ScheduledTask { [pscustomobject]@{ TaskName = 'SharedMcp-t' } }
        Mock Get-PortListener { @() }
    }

    It 'changes nothing on -DryRun, for registration and for removal' {
        $out = Invoke-SharedMcpRegistration -Name t -Executable $script:Self -Port 8499 -LauncherPath $script:Launcher -DryRun -BackupDirectory $script:Backups
        $out -join "`n" | Should -Match 'Would register scheduled task ''SharedMcp-t'''
        Invoke-SharedMcpRegistration -Name t -Unregister -DryRun -BackupDirectory $script:Backups | Should -Match 'Would back up and remove'
        foreach ($cmd in 'Get-ScheduledTask', 'Export-ScheduledTask', 'Disable-ScheduledTask', 'Enable-ScheduledTask', 'Stop-ScheduledTask', 'Register-ScheduledTask', 'Start-ScheduledTask', 'Unregister-ScheduledTask', 'Get-PortListener') {
            Should -Invoke $cmd -Times 0 -Exactly
        }
        Test-Path -LiteralPath $script:Backups | Should -BeFalse
    }

    It 'registers and starts when not a dry run (positive control for the mocks above)' {
        Mock Get-ScheduledTask { $null }
        Invoke-SharedMcpRegistration -Name t -Executable $script:Self -LauncherPath $script:Launcher -BackupDirectory $script:Backups
        Should -Invoke Register-ScheduledTask -Times 1 -Exactly
        Should -Invoke Start-ScheduledTask -Times 1 -Exactly
    }

    It 'stops before touching the running service when the backup fails' {
        Mock Export-ScheduledTask { throw 'export refused' }
        { Invoke-SharedMcpRegistration -Name t -Executable $script:Self -LauncherPath $script:Launcher -BackupDirectory $script:Backups } |
            Should -Throw '*export refused*'
        Should -Invoke Stop-ScheduledTask -Times 0 -Exactly
        Should -Invoke Register-ScheduledTask -Times 0 -Exactly
    }

    It 'refuses an empty export instead of treating it as a backup' {
        Mock Export-ScheduledTask { '' }
        { Invoke-SharedMcpRegistration -Name t -Unregister -BackupDirectory $script:Backups } | Should -Throw '*empty*'
        Should -Invoke Unregister-ScheduledTask -Times 0 -Exactly
    }

    It 'stops before touching the running service when the backup directory cannot be written' {
        # Why: a failed export is one way to lose the rollback artifact; an unwritable directory is the other. The
        # "directory" here is a regular file, so creating or writing the backup under it fails on every platform.
        $blocker = Join-Path $TestDrive 'not-a-directory'
        Set-Content -LiteralPath $blocker -Value 'x'
        { Invoke-SharedMcpRegistration -Name t -Executable $script:Self -LauncherPath $script:Launcher -BackupDirectory $blocker } |
            Should -Throw
        foreach ($cmd in 'Disable-ScheduledTask', 'Stop-ScheduledTask', 'Register-ScheduledTask', 'Unregister-ScheduledTask') {
            Should -Invoke $cmd -Times 0 -Exactly
        }
        { Invoke-SharedMcpRegistration -Name t -Unregister -BackupDirectory $blocker } | Should -Throw
        Should -Invoke Unregister-ScheduledTask -Times 0 -Exactly
    }

    It 'writes a verified backup before replacing or removing the task' {
        Invoke-SharedMcpRegistration -Name t -Unregister -BackupDirectory $script:Backups
        $files = @(Get-ChildItem -LiteralPath $script:Backups -Filter 'pre-register__SharedMcp-t-*.xml')
        $files.Count | Should -Be 1
        [IO.File]::ReadAllText($files[0].FullName) | Should -BeExactly $script:TaskXml
        Should -Invoke Unregister-ScheduledTask -Times 1 -Exactly
    }

    It 'disables the old definition before stopping it, so its repetition tick cannot relaunch the old binary' {
        Invoke-SharedMcpRegistration -Name t -Executable $script:Self -LauncherPath $script:Launcher -NoStart -BackupDirectory $script:Backups
        ($script:Calls -join ',') | Should -Be 'Disable,Stop'
        Should -Invoke Register-ScheduledTask -Times 1 -Exactly
    }

    It 'refuses a port still held after our task stopped, even by the same binary, and re-enables the old task' {
        # Why: the old definition was disabled to stop its tick; leaving it disabled after a refusal would take the
        # running service down for good instead of keeping the previous version.
        Mock Get-PortListener { @(4242) }
        { Invoke-SharedMcpRegistration -Name t -Executable $script:Self -Port 8499 -LauncherPath $script:Launcher -BackupDirectory $script:Backups } |
            Should -Throw '*in use by PID 4242*'
        Should -Invoke Register-ScheduledTask -Times 0 -Exactly
        ($script:Calls -join ',') | Should -Be 'Disable,Stop,Enable'
    }

    It 're-enables the old task when registration itself fails' {
        Mock Register-ScheduledTask { throw 'registration refused' }
        { Invoke-SharedMcpRegistration -Name t -Executable $script:Self -LauncherPath $script:Launcher -BackupDirectory $script:Backups } |
            Should -Throw '*registration refused*'
        ($script:Calls -join ',') | Should -Be 'Disable,Stop,Enable'
    }

    It 'refuses invalid server arguments before touching the running service' {
        # Why: argument validation used to run after the old task was disabled and stopped, so a typo in -ServerArgs
        # took a working service down and left it disabled (gemini autopilot review of 8f357439).
        { Invoke-SharedMcpRegistration -Name t -Executable $script:Self -ServerArgs 'a"b' -LauncherPath $script:Launcher -BackupDirectory $script:Backups } |
            Should -Throw '*double quote*'
        $script:Calls.Count | Should -Be 0
        Should -Invoke Export-ScheduledTask -Times 0 -Exactly
        Should -Invoke Register-ScheduledTask -Times 0 -Exactly
    }

    It 're-enables the old task when stopping it fails' {
        Mock Stop-ScheduledTask { $script:Calls.Add('Stop'); throw 'stop refused' }
        { Invoke-SharedMcpRegistration -Name t -Executable $script:Self -LauncherPath $script:Launcher -BackupDirectory $script:Backups } |
            Should -Throw '*stop refused*'
        ($script:Calls -join ',') | Should -Be 'Disable,Stop,Enable'
        Should -Invoke Register-ScheduledTask -Times 0 -Exactly
    }

    It 'enables nothing when there was no old task to disable' {
        Mock Get-ScheduledTask { $null }
        Mock Get-PortListener { @(4242) }
        { Invoke-SharedMcpRegistration -Name t -Executable $script:Self -Port 8499 -LauncherPath $script:Launcher -BackupDirectory $script:Backups } |
            Should -Throw '*in use*'
        Should -Invoke Enable-ScheduledTask -Times 0 -Exactly
    }

    It 'waits for this task''s own listener even without a health path' {
        # Why: on 2026-12-11 a run with -HealthPath '' returned before any ownership check, so a stale instance of
        # the task on the previous binary went unnoticed.
        $script:Started = $false
        Mock Get-ScheduledTask { $null }
        Mock Start-ScheduledTask { $script:Started = $true }
        Mock Get-PortListener { if ($script:Started) { @(7) } else { @() } }
        Mock Test-SharedMcpListenerOwner { $Executable -eq $script:Self }
        Invoke-SharedMcpRegistration -Name t -Executable $script:Self -Port 8499 -HealthPath '' -LauncherPath $script:Launcher -BackupDirectory $script:Backups -HealthTimeoutSeconds 3 6>$null
        Should -Invoke Test-SharedMcpListenerOwner -ParameterFilter { $ProcessId -eq 7 -and $TaskName -eq 'SharedMcp-t' -and $Executable -eq $script:Self }
    }

    It 'warns when only a stale instance answers on the port' {
        $script:Started = $false
        Mock Get-ScheduledTask { $null }
        Mock Start-ScheduledTask { $script:Started = $true }
        Mock Get-PortListener { if ($script:Started) { @(7) } else { @() } }
        Mock Test-SharedMcpListenerOwner { $false }
        Invoke-SharedMcpRegistration -Name t -Executable $script:Self -Port 8499 -HealthPath '' -LauncherPath $script:Launcher -BackupDirectory $script:Backups -HealthTimeoutSeconds 1 -WarningVariable w -WarningAction SilentlyContinue 6>$null
        ($w -join "`n") | Should -Match 'did not become ready'
    }
}

Describe 'Command line' {
    It 'prints usage for --help and -h without -Name and without touching Task Scheduler' {
        foreach ($flag in '--help', '-h') {
            $out = & pwsh -NoLogo -NoProfile -NonInteractive -File $script:Tool $flag 2>&1
            $LASTEXITCODE | Should -Be 0
            ($out -join "`n") | Should -Match 'Usage: Register-SharedMcpServiceTask.ps1'
        }
    }
}