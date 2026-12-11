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

Describe 'Get-ForeignListener' {
    # Why: re-registering must not start a server on a port someone else owns, but must not refuse because of the
    # instance this task itself started.
    BeforeAll {
        $script:Listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
        $script:Listener.Start()
        $script:Port = $script:Listener.LocalEndpoint.Port
        $script:Self = (Get-Process -Id $PID).Path
    }
    AfterAll { $script:Listener.Stop() }

    It 'reports a listener started by another executable' {
        Get-ForeignListener -Port $script:Port -Executable 'C:\nowhere\srv.exe' | Should -Be $PID
    }

    It 'ignores a listener that is the task''s own executable (positive control)' {
        Get-ForeignListener -Port $script:Port -Executable $script:Self | Should -BeNullOrEmpty
    }
}
