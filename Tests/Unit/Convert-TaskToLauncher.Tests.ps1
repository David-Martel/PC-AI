#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

# Why this file exists: Convert-TaskToLauncher.ps1 rewrites the action of live scheduled tasks. The
# string transformation is the part that can silently break a task (a dropped quote, a lost
# argument), so it is pinned here without touching Task Scheduler.

BeforeAll {
    $script:Tool = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'Tools\Convert-TaskToLauncher.ps1'
    # Dot-sourcing defines the functions and skips the conversion (see the script's last line).
    . $script:Tool -TaskName 'unused'
    Set-StrictMode -Off
    $ErrorActionPreference = 'Continue'

    function New-TestExecAction {
        param([string]$Execute, [string]$Argument, [string]$WorkingDirectory)
        # Every field is present (as the real cmdlet's object has them), and the type name Set-ScheduledTask's
        # -Action parameter checks for is added.
        $props = @{ Execute = $Execute; Arguments = [string]$Argument; WorkingDirectory = [string]$WorkingDirectory }
        $action = New-CimInstance -ClassName MSFT_TaskExecAction -Namespace 'Root/Microsoft/Windows/TaskScheduler' -ClientOnly -Property $props
        $action.PSObject.TypeNames.Insert(0, 'Microsoft.Management.Infrastructure.CimInstance#MSFT_TaskAction')
        $action
    }
}

Describe 'ConvertTo-LauncherArguments' {

    It 'carries the child command line over character for character' {
        $child = '"C:\Program Files\PowerShell\7\pwsh.exe" -NonInteractive -File "C:\a b\x.ps1" -Quiet'
        $r = ConvertTo-LauncherArguments -Execute 'C:\WINDOWS\System32\conhost.exe' -Arguments "--headless $child" -Name 'My Task'
        $r | Should -Be "--name `"My Task`" -- $child"
    }

    It 'adds --timeout and --notify-bus only when asked' {
        $r = ConvertTo-LauncherArguments -Execute 'conhost.exe' -Arguments '--headless cmd.exe /c x.cmd' -Name 'T' -TimeoutSeconds 590 -NotifyBus
        $r | Should -Be '--name "T" --timeout 590 --notify-bus -- cmd.exe /c x.cmd'
        (ConvertTo-LauncherArguments -Execute 'conhost.exe' -Arguments '--headless cmd.exe' -Name 'T') | Should -Not -Match 'timeout|notify'
    }

    It 'accepts a quoted conhost.exe path' {
        ConvertTo-LauncherArguments -Execute '"C:\WINDOWS\System32\conhost.exe"' -Arguments '--headless a.exe' -Name 'T' | Should -Not -BeNullOrEmpty
    }

    It 'refuses anything that is not a conhost --headless wrapper' -ForEach @(
        @{ Execute = 'pwsh.exe'; Arguments = '--headless x' }
        @{ Execute = 'C:\WINDOWS\System32\conhost.exe'; Arguments = '-File x.ps1' }
        @{ Execute = 'C:\x\dtm-task-run.exe'; Arguments = '--name T -- a.exe' }
        @{ Execute = 'conhost.exe'; Arguments = '--headless' }
    ) {
        ConvertTo-LauncherArguments -Execute $Execute -Arguments $Arguments -Name 'T' | Should -BeNullOrEmpty
    }

    It 'is idempotent: an already-converted action is not wrapped twice' {
        $once = ConvertTo-LauncherArguments -Execute 'conhost.exe' -Arguments '--headless a.exe' -Name 'T'
        ConvertTo-LauncherArguments -Execute 'C:\x\dtm-task-run.exe' -Arguments $once -Name 'T' | Should -BeNullOrEmpty
    }
}

# Why: on Windows 11 the default terminal is Windows Terminal, so an interactive task that starts pwsh.exe,
# powershell.exe or another console program directly opens a visible window (-WindowStyle Hidden only hides
# it after it appears), and closing that window kills a daemon with 0xC000013A. -Direct wraps such actions
# without a conhost step. Reviewed: dtm-p1gen9 window repair, docs/scheduled-tasks/LAUNCHER.md.
Describe 'ConvertTo-LauncherArguments -Direct' {

    It 'wraps an unquoted console program and its arguments character for character' {
        $args0 = '-NoProfile -WindowStyle Hidden -File "C:\Users\me\x y\Start.ps1" -Target carbon'
        $r = ConvertTo-LauncherArguments -Execute 'C:\tools\pwsh.exe' -Arguments $args0 -Name 'T' -Direct
        $r | Should -Be "--name `"T`" -- C:\tools\pwsh.exe $args0"
    }

    It 'quotes a program path that contains spaces and keeps an already-quoted one as is' {
        ConvertTo-LauncherArguments -Execute 'C:\Program Files\x\postgres.exe' -Arguments '-D C:\d' -Name 'T' -Direct |
            Should -Be '--name "T" -- "C:\Program Files\x\postgres.exe" -D C:\d'
        ConvertTo-LauncherArguments -Execute '"C:\Program Files\x\a.exe"' -Arguments '' -Name 'T' -Direct |
            Should -Be '--name "T" -- "C:\Program Files\x\a.exe"'
    }

    It 'keeps the conhost conversion for a conhost wrapper even when -Direct is given' {
        ConvertTo-LauncherArguments -Execute 'conhost.exe' -Arguments '--headless a.exe -x' -Name 'T' -Direct |
            Should -Be '--name "T" -- a.exe -x'
    }

    It 'never wraps an action that already runs dtm-task-run' {
        ConvertTo-LauncherArguments -Execute 'C:\x\dtm-task-run.exe' -Arguments '--name T -- a.exe' -Name 'T' -Direct |
            Should -BeNullOrEmpty
        ConvertTo-LauncherArguments -Execute '"C:\x y\DTM-TASK-RUN.EXE"' -Arguments '--name T -- a.exe' -Name 'T' -Direct |
            Should -BeNullOrEmpty
    }

    It 'still refuses a non-conhost action without -Direct (positive control for the opt-in)' {
        ConvertTo-LauncherArguments -Execute 'C:\tools\pwsh.exe' -Arguments '-File x.ps1' -Name 'T' | Should -BeNullOrEmpty
    }
}

# Why: the documented default launcher path (deployed\bin) was never created on dtm-p1gen9; the qualified
# copy lives in deployed\task-launcher\<cohort>. A wrong default made the tool throw "Launcher not found"
# on the machine that already runs wrapped tasks.
Describe 'Resolve-LauncherPath' {
    BeforeAll {
        $script:dir = Join-Path $TestDrive 'launchers'
        New-Item -ItemType Directory -Path $script:dir -Force | Out-Null
        $script:existing = Join-Path $script:dir 'dtm-task-run.exe'
        Set-Content -LiteralPath $script:existing -Value 'x'
    }

    It 'returns the requested path when it exists' {
        Resolve-LauncherPath -Requested $script:existing -InUse @() | Should -Be $script:existing
    }

    It 'falls back to the single launcher that wrapped tasks already use' {
        $missing = Join-Path $TestDrive 'bin\dtm-task-run.exe'
        Resolve-LauncherPath -Requested $missing -InUse @($script:existing, "`"$script:existing`"") | Should -Be $script:existing
    }

    It 'refuses to guess when wrapped tasks use different launchers' {
        $other = Join-Path $TestDrive 'other.exe'; Set-Content -LiteralPath $other -Value 'y'
        $missing = Join-Path $TestDrive 'bin\dtm-task-run.exe'
        { Resolve-LauncherPath -Requested $missing -InUse @($script:existing, $other) } | Should -Throw '*more than one*'
    }

    It 'fails with the missing path when nothing is deployed' {
        $missing = Join-Path $TestDrive 'bin\dtm-task-run.exe'
        { Resolve-LauncherPath -Requested $missing -InUse @() } | Should -Throw '*Launcher not found*'
    }
}

Describe 'Get-DefaultTimeoutSeconds' {
    It 'is the execution time limit minus ten seconds (<Limit>)' -ForEach @(
        @{ Limit = 'PT10M'; Expected = 590 }
        @{ Limit = 'PT3M'; Expected = 170 }
        @{ Limit = 'PT2M'; Expected = 110 }
        @{ Limit = 'PT24H'; Expected = 86390 }
    ) {
        Get-DefaultTimeoutSeconds $Limit | Should -Be $Expected
    }

    It 'never goes below one second' {
        Get-DefaultTimeoutSeconds 'PT5S' | Should -Be 1
    }

    It 'is zero (no launcher timeout) for daemons and runners with no limit (<Limit>)' -ForEach @(
        @{ Limit = 'PT0S' }; @{ Limit = '' }; @{ Limit = $null }
    ) {
        Get-DefaultTimeoutSeconds $Limit | Should -Be 0
    }
}

Describe 'Get-TaskBackupName' {
    It 'follows the scheduler agent convention (<Name>)' -ForEach @(
        @{ Path = '\'; Name = 'UDP Socket Monitor'; Expected = 'UDP_Socket_Monitor' }
        @{ Path = '\PowerShell\'; Name = 'ProfileLogSync'; Expected = 'PowerShell_ProfileLogSync' }
        @{ Path = '\'; Name = 'PC-AI Process Lasso Governor Watchdog'; Expected = 'PC-AI_Process_Lasso_Governor_Watchdog' }
    ) {
        Get-TaskBackupName $Path $Name | Should -Be $Expected
    }
}

Describe 'Launcher task ids' {
    # Why: the --name decides the status file, the log and the bus suppression state. A leaf-only name made
    # \A\Backup and \B\Backup overwrite each other (codex review on #223). Detects: the folder dropped from
    # the id, a stem rule that drifts from the launcher's (Native/DtmTaskRun/Options.cs ToFileStem).
    It 'is the leaf in the root folder and Folder\Name elsewhere (<Path><Name>)' -ForEach @(
        @{ Path = '\'; Name = 'UDP Socket Monitor'; Expected = 'UDP Socket Monitor' }
        @{ Path = '\A\'; Name = 'Backup'; Expected = 'A\Backup' }
        @{ Path = '\A\B\'; Name = 'Backup'; Expected = 'A\B\Backup' }
    ) {
        Get-LauncherTaskId -TaskPath $Path -TaskName $Name | Should -Be $Expected
    }

    It 'maps an id to the launcher file stem (<Id>)' -ForEach @(
        @{ Id = 'PC-AI Process Lasso Governor Watchdog'; Expected = 'PC-AI_Process_Lasso_Governor_Watchdog' }
        @{ Id = 'A\Backup'; Expected = 'A_Backup' }
        @{ Id = 'B\Backup'; Expected = 'B_Backup' }
        @{ Id = ' .x:y. '; Expected = 'x_y' }
    ) {
        ConvertTo-LauncherStem $Id | Should -Be $Expected
    }

    It 'reads --name only before the bare separator' {
        Get-LauncherIdFromArguments '--name "X Y" --timeout 5 -- tool.exe --name Z' | Should -Be 'X Y'
        Get-LauncherIdFromArguments '--name Plain -- tool.exe' | Should -Be 'Plain'
        Get-LauncherIdFromArguments '-- tool.exe --name Z' | Should -BeNullOrEmpty
    }
}

Describe 'Get-DefaultTimeoutSeconds launcher bound' {
    # Why: dtm-task-run rejects --timeout above 86400 s with exit 87 and never starts the child
    # (LEARNED_RULES 85). Task Scheduler's default limit is PT72H, so without this bound the converter
    # would turn every default task into one that never runs. Detects: the bound being dropped or moved.
    It 'gives no launcher timeout when the limit minus ten seconds exceeds 86400 (<Limit>)' -ForEach @(
        @{ Limit = 'PT72H' }; @{ Limit = 'P1DT2H' }; @{ Limit = 'P3D' }
    ) {
        Get-DefaultTimeoutSeconds $Limit | Should -Be 0
    }

    It 'keeps a limit whose result is exactly the maximum' {
        Get-DefaultTimeoutSeconds 'PT86410S' | Should -Be 86400
    }
}

Describe 'Get-BackupExecAction' {
    # Why: -Revert rebuilds the action from the pre-launcher backup, so every field the forward path
    # keeps must be read back. Detects: WorkingDirectory (or Arguments) silently dropped on rollback.
    It 'reads Command, Arguments and WorkingDirectory from an exported task' {
        $xml = Join-Path $TestDrive 'pre.xml'
        Set-Content -LiteralPath $xml -Encoding utf8 -Value @'
<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Actions Context="Author">
    <Exec>
      <Command>C:\WINDOWS\System32\conhost.exe</Command>
      <Arguments>--headless pwsh.exe -File x.ps1</Arguments>
      <WorkingDirectory>C:\work dir</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
'@
        $a = Get-BackupExecAction -Path $xml
        $a.Command | Should -Be 'C:\WINDOWS\System32\conhost.exe'
        $a.Arguments | Should -Be '--headless pwsh.exe -File x.ps1'
        $a.WorkingDirectory | Should -Be 'C:\work dir'
    }

    It 'returns empty strings for absent optional elements' {
        $xml = Join-Path $TestDrive 'pre-min.xml'
        Set-Content -LiteralPath $xml -Encoding utf8 -Value '<Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task"><Actions><Exec><Command>a.exe</Command></Exec></Actions></Task>'
        $a = Get-BackupExecAction -Path $xml
        $a.Arguments | Should -Be ''
        $a.WorkingDirectory | Should -Be ''
    }
}

Describe 'Invoke-Conversion against a mocked Task Scheduler' {
    # Why: AGENTS.md requires that a write-capable script's dry run is proven to change nothing. These
    # tests run the real conversion and rollback code with Task Scheduler mocked, and check both the
    # scheduler calls and the file system. Needs: the ScheduledTasks module (Windows). Detects: a dry run
    # that creates the backup directory, exports XML or calls Set-ScheduledTask; a rollback that loses
    # WorkingDirectory; a --timeout above the launcher maximum.
    BeforeAll {
        $script:FakeTask = {
            param([string]$Arguments = '--headless pwsh.exe -File x.ps1', [string]$Limit = 'PT10M')
            [pscustomobject]@{
                TaskPath = '\'; TaskName = 'Fake Task'
                Actions  = @([pscustomobject]@{ Execute = 'C:\WINDOWS\System32\conhost.exe'; Arguments = $Arguments; WorkingDirectory = 'C:\wd' })
                Settings = [pscustomobject]@{ ExecutionTimeLimit = $Limit }
            }
        }
    }

    BeforeEach {
        $TaskName = @('\Fake Task')
        $NotifyBus = @()
        $TimeoutSeconds = @{}
        $Revert = $false
        $BackupDir = Join-Path $TestDrive ("backups-" + [guid]::NewGuid().ToString('N'))
        $LauncherPath = Join-Path $TestDrive 'dtm-task-run.exe'
        Set-Content -LiteralPath $LauncherPath -Value 'stub'

        Mock Get-ScheduledTask { & $script:FakeTask }
        Mock Get-ScheduledTaskInfo { [pscustomobject]@{ LastTaskResult = 0 } }
        Mock Export-ScheduledTask { '<Task />' }
        # Set-ScheduledTask is a CDXML cmdlet whose -Action must be a real CimInstance, so the mock builds a
        # client-only MSFT_TaskExecAction (no scheduler access) carrying the fields the script passed.
        Mock New-ScheduledTaskAction { New-TestExecAction -Execute $Execute -Argument $Argument -WorkingDirectory $WorkingDirectory }
        Mock Set-ScheduledTask { }
    }

    It 'tolerates COM-handler actions in the inventory under the script''s strict mode' {
        # Why: the inventory reads every task's actions; Windows ships tasks whose action is a ComHandler with
        # no Execute property, and Set-StrictMode -Version Latest turned that read into a terminating error, so
        # the tool could not run at all on dtm-p1gen9. Detects: an unguarded $action.Execute read.
        Mock Get-ScheduledTask {
            & $script:FakeTask
            [pscustomobject]@{ TaskPath = '\Microsoft\'; TaskName = 'Com'; Actions = @([pscustomobject]@{ ClassId = '{0}' }) }
        } -ParameterFilter { -not $PesterBoundParameters.ContainsKey('TaskName') }
        Set-StrictMode -Version Latest
        try { $rows = @(Invoke-Conversion -WhatIf) } finally { Set-StrictMode -Off }
        $rows.Count | Should -Be 1
        Should -Invoke Set-ScheduledTask -Times 0 -Exactly
    }

    It 'falls back to the in-use launcher under -WhatIf when the default path is missing' {
        # Why: ForEach-Object -MemberName honours ShouldProcess, so under -WhatIf a member read is skipped and the
        # fallback list came back empty; the dry run then threw "Launcher not found" on dtm-p1gen9.
        $inUse = Join-Path $TestDrive 'cohort\dtm-task-run.exe'
        New-Item -ItemType Directory -Path (Split-Path $inUse) -Force | Out-Null
        Set-Content -LiteralPath $inUse -Value 'stub'
        $LauncherPath = Join-Path $TestDrive 'missing-bin\dtm-task-run.exe'
        Mock Get-ScheduledTask {
            & $script:FakeTask
            [pscustomobject]@{ TaskPath = '\'; TaskName = 'Wrapped'; Actions = @([pscustomobject]@{ Execute = $inUse; Arguments = '--name "Wrapped" -- a.exe' }) }
        } -ParameterFilter { -not $PesterBoundParameters.ContainsKey('TaskName') }
        $rows = @(Invoke-Conversion -WhatIf)
        $rows.Count | Should -Be 1
    }

    It 'previews under -WhatIf without touching Task Scheduler or the file system' {
        $rows = @(Invoke-Conversion -WhatIf)
        $rows.Count | Should -Be 1
        $rows[0].NewArguments | Should -Be '--name "Fake Task" --timeout 590 -- pwsh.exe -File x.ps1'
        Should -Invoke Set-ScheduledTask -Times 0 -Exactly
        Should -Invoke Export-ScheduledTask -Times 0 -Exactly
        Should -Invoke New-ScheduledTaskAction -Times 0 -Exactly
        Test-Path -LiteralPath $BackupDir | Should -BeFalse
    }

    It 'converts for real when not previewing (positive control for the dry-run test)' {
        @(Invoke-Conversion).Count | Should -Be 1
        Should -Invoke Set-ScheduledTask -Times 1 -Exactly -ParameterFilter {
            $Action.Execute -eq $LauncherPath -and $Action.WorkingDirectory -eq 'C:\wd'
        }
        Test-Path -LiteralPath (Join-Path $BackupDir 'pre-launcher__Fake_Task.xml') | Should -BeTrue
    }

    It 'gives a PT72H task no --timeout instead of one the launcher rejects' {
        Mock Get-ScheduledTask { & $script:FakeTask -Limit 'PT72H' }
        $row = @(Invoke-Conversion -WhatIf)[0]
        $row.TimeoutSeconds | Should -Be 0
        $row.NewArguments | Should -Not -Match '--timeout'
    }

    It 'refuses an explicit -TimeoutSeconds above 86400' {
        $TimeoutSeconds = @{ '\Fake Task' = 90000 }
        { Invoke-Conversion -WhatIf } | Should -Throw '*86400*'
        Should -Invoke Set-ScheduledTask -Times 0 -Exactly
    }

    It 'names a task in a folder by its folder path' {
        $TaskName = @('\A\Backup')
        Mock Get-ScheduledTask { $t = & $script:FakeTask; $t.TaskPath = '\A\'; $t.TaskName = 'Backup'; $t }
        $row = @(Invoke-Conversion -WhatIf)[0]
        $row.NewArguments | Should -BeLike '--name "A\Backup" *'
    }

    It 'refuses a conversion whose id stem is already used by a launcher-wrapped task' {
        # The root task 'A_Backup' already runs as --name A_Backup; '\A\Backup' would map to the same stem.
        $TaskName = @('\A\Backup')
        Mock Get-ScheduledTask { $t = & $script:FakeTask; $t.TaskPath = '\A\'; $t.TaskName = 'Backup'; $t } -ParameterFilter { $PesterBoundParameters.ContainsKey('TaskName') }
        Mock Get-ScheduledTask {
            [pscustomobject]@{
                TaskPath = '\'; TaskName = 'A_Backup'
                Actions  = @([pscustomobject]@{ Execute = 'C:\x\dtm-task-run.exe'; Arguments = '--name A_Backup -- a.exe'; WorkingDirectory = '' })
                Settings = [pscustomobject]@{ ExecutionTimeLimit = 'PT10M' }
            }
        } -ParameterFilter { -not $PesterBoundParameters.ContainsKey('TaskName') }
        $rows = @(Invoke-Conversion 3>&1)
        @($rows | Where-Object { $_ -is [System.Management.Automation.WarningRecord] -and "$_" -match "A_Backup" }).Count | Should -Be 1
        Should -Invoke Set-ScheduledTask -Times 0 -Exactly
        Test-Path -LiteralPath (Join-Path $BackupDir 'pre-launcher__A_Backup.xml') | Should -BeFalse
    }

    It 'restores command, arguments and working directory on -Revert' {
        $Revert = $true
        New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null
        Set-Content -LiteralPath (Join-Path $BackupDir 'pre-launcher__Fake_Task.xml') -Encoding utf8 -Value '<Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task"><Actions><Exec><Command>C:\WINDOWS\System32\conhost.exe</Command><Arguments>--headless a.exe</Arguments><WorkingDirectory>C:\wd</WorkingDirectory></Exec></Actions></Task>'
        Invoke-Conversion
        Should -Invoke Set-ScheduledTask -Times 1 -Exactly -ParameterFilter {
            $Action.Execute -eq 'C:\WINDOWS\System32\conhost.exe' -and $Action.Arguments -eq '--headless a.exe' -and $Action.WorkingDirectory -eq 'C:\wd'
        }
    }

    It 'changes nothing on -Revert under -WhatIf' {
        $Revert = $true
        New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null
        Set-Content -LiteralPath (Join-Path $BackupDir 'pre-launcher__Fake_Task.xml') -Encoding utf8 -Value '<Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task"><Actions><Exec><Command>a.exe</Command></Exec></Actions></Task>'
        Invoke-Conversion -WhatIf
        Should -Invoke Set-ScheduledTask -Times 0 -Exactly
        Should -Invoke New-ScheduledTaskAction -Times 0 -Exactly
    }
}

Describe 'Convert-TaskToLauncher CLI contract' {
    # Why: AGENTS.md requires -h, --help and a non-mutating -DryRun on write-capable scripts. Running the
    # script file proves the switches are wired to the conversion, not just declared. Detects: help that
    # reaches Task Scheduler, a -DryRun/--DryRun that does not reach ShouldProcess, stray arguments
    # accepted silently.
    BeforeEach {
        $script:Backups = Join-Path $TestDrive ("cli-" + [guid]::NewGuid().ToString('N'))
        $script:Launcher = Join-Path $TestDrive 'dtm-task-run.exe'
        Set-Content -LiteralPath $script:Launcher -Value 'stub'
        Mock Get-ScheduledTask {
            [pscustomobject]@{
                TaskPath = '\'; TaskName = 'Fake Task'
                Actions  = @([pscustomobject]@{ Execute = 'conhost.exe'; Arguments = '--headless a.exe'; WorkingDirectory = '' })
                Settings = [pscustomobject]@{ ExecutionTimeLimit = 'PT10M' }
            }
        }
        Mock Get-ScheduledTaskInfo { [pscustomobject]@{ LastTaskResult = 0 } }
        Mock Export-ScheduledTask { '<Task />' }
        Mock New-ScheduledTaskAction { New-TestExecAction -Execute $Execute }
        Mock Set-ScheduledTask { }
    }

    It 'prints help for <Flag> without reading Task Scheduler' -ForEach @(
        @{ Flag = '-h' }; @{ Flag = '--help' }; @{ Flag = '-Help' }
    ) {
        $out = (& ([scriptblock]::Create("& '$($script:Tool)' $Flag"))) -join "`n"
        $out | Should -Match 'SYNOPSIS'
        $out | Should -Match 'DryRun'
        Should -Invoke Get-ScheduledTask -Times 0 -Exactly
    }

    It 'previews with <Flag> and changes nothing' -ForEach @(
        @{ Flag = '-DryRun' }; @{ Flag = '--DryRun' }
    ) {
        $rows = @(& ([scriptblock]::Create("& '$($script:Tool)' -TaskName '\Fake Task' -LauncherPath '$($script:Launcher)' -BackupDir '$($script:Backups)' $Flag")))
        $rows.Count | Should -Be 1
        Should -Invoke Get-ScheduledTask -Times 1 -Exactly -ParameterFilter { $PesterBoundParameters.ContainsKey('TaskName') }
        Should -Invoke Set-ScheduledTask -Times 0 -Exactly
        Should -Invoke Export-ScheduledTask -Times 0 -Exactly
        Test-Path -LiteralPath $script:Backups | Should -BeFalse
    }

    It 'rejects an unknown argument' {
        { & $script:Tool -TaskName '\Fake Task' --bogus } | Should -Throw '*Unknown arguments*'
    }

    It 'requires -TaskName when not asking for help' {
        { & $script:Tool -LauncherPath $script:Launcher -BackupDir $script:Backups -DryRun } | Should -Throw '*TaskName*'
    }
}
