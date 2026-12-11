# Controls for the scheduled-task priority policy (docs/scheduled-tasks/PRIORITY.md).
#
# Why these exist: Task Scheduler's default priority 7 is BELOW_NORMAL. On a host kept busy by other agents, a
# BelowNormal watchdog is starved and its check runs late or is killed by its own timeout. The change gives the watchdog
# class priority 6 (Normal) and leaves bulk tasks at 7. Each group below says what it protects and what would break it.
# Opt-in host tests register a throwaway task under \PC-AI-Test\ with no trigger, then remove it.

BeforeAll {
    . (Join-Path $PSScriptRoot '..\Helpers\Import-PcaiTestModule.ps1')
    Remove-PcaiTestModule
    $script:Repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
    $script:Tool = Join-Path $script:Repo 'Tools/Set-ScheduledTaskPriority.ps1'
    $script:PolicyFile = Join-Path $script:Repo 'Config/scheduled-tasks/priority-policy.json'
    . (Join-Path $script:Repo 'Tools/SystemScripts/Networking/Install-PcaiLinkHealthTrigger.ps1')
    $script:TestPath = '\PC-AI-Test\'
}

Describe 'Installer task definitions carry the watchdog priority' -Tag 'Unit', 'Portable' {
    # Selectors: every XML definition case in this group.
    # Protects: the priority of the tasks Install-PcaiLinkHealthTrigger.ps1 registers.
    # Detects: a regression to the hard-coded 7, which leaves these health checks BelowNormal.
    # Needs: PowerShell 7 and the installer definitions. Scheduler access is unnecessary.
    # Breadcrumb: Install-PcaiLinkHealthTrigger.ps1 New-PcaiTaskXml and Get-PcaiTaskSpec.
    BeforeAll {
        $script:Common = @{ Description = 'd'; Command = 'pwsh.exe'; Arguments = '-File x.ps1'; Principal = 'User'; UserId = 'DOMAIN\user' }
        function Get-Priority([string]$Xml) { [int]([xml]$Xml).Task.Settings.Priority }
    }
    It 'defaults to 7 so existing callers are unchanged (positive control)' {
        Get-Priority (New-PcaiTaskXml @script:Common) | Should -Be 7
    }
    It 'writes the requested priority' {
        Get-Priority (New-PcaiTaskXml @script:Common -Priority 6) | Should -Be 6
    }
    It 'rejects a priority outside 0 to 10' {
        { New-PcaiTaskXml @script:Common -Priority 11 } | Should -Throw
    }
    It 'registers <Name> at priority 6' -ForEach @(
        @{ Name = 'LinkHealth'; System = $false }, @{ Name = 'ToolingHealth'; System = $false }, @{ Name = 'LinkHealthSystem'; System = $true }
    ) {
        $params = @{ BinDir = (Join-Path $TestDrive 'bin'); Pwsh = 'pwsh.exe'; UserId = 'DOMAIN\user'; Components = @('LinkHealth', 'ToolingHealth') }
        if ($System) { $params.SystemTask = $true }
        $spec = @(Get-PcaiTaskSpec @params | Where-Object Name -eq $Name)
        $spec.Count | Should -Be 1
        Get-Priority $spec[0].Xml | Should -Be 6
    }
}

Describe 'Priority policy file' -Tag 'Unit', 'Portable' {
    # Selectors: every policy validation case in this group.
    # Protects: the scope of the watchdog priority policy.
    # Detects: an unjustified or duplicate entry, an incorrect priority, or a bulk task in the watchdog class.
    # Needs: the checked-in JSON policy.
    # Breadcrumb: Config/scheduled-tasks/priority-policy.json and Tools/Set-ScheduledTaskPriority.ps1 policy validation.
    BeforeAll { $script:Policy = Get-Content -LiteralPath $script:PolicyFile -Raw | ConvertFrom-Json }
    It 'is schema version 1 and names the five watchdog tasks' {
        $script:Policy.schemaVersion | Should -Be 1
        ($script:Policy.tasks.name | Sort-Object) | Should -Be @('Dtm-HomeLab-Runtime', 'KDriveWatchdog', 'LinkHealth', 'Machine-Context7-Service', 'ToolingHealth')
    }
    It 'gives every entry a priority of exactly 6 and a stated reason' {
        foreach ($t in $script:Policy.tasks) {
            $t.priority | Should -Be 6 -Because "$($t.name) is a watchdog-class task; bulk tasks keep 7"
            $t.reason | Should -Not -BeNullOrEmpty
            $t.path | Should -Match '^\\.*\\?$|^\\$'
        }
    }
    It 'has no duplicate task' {
        @($script:Policy.tasks | Group-Object { "$($_.path)$($_.name)" } | Where-Object Count -gt 1).Count | Should -Be 0
    }
}

Describe 'Set-ScheduledTaskPriority.ps1 input checks' -Tag 'Unit', 'Portable' {
    # Selectors: every input and help case in this group.
    # Protects: rejecting invalid invocation or policy inputs before scheduler access.
    # Detects: an unsupported schema, invalid priority, absent rationale, conflicting mode, or broken help.
    # Needs: PowerShell 7, scheduler command stubs and Pester TestDrive.
    # Breadcrumb: Tools/Set-ScheduledTaskPriority.ps1 CLI and policy validation.
    BeforeAll {
        function Get-ScheduledTask { throw 'Unexpected scheduler lookup in an input validation test' }
        function Export-ScheduledTask { throw 'Unexpected scheduler export in an input validation test' }
        function Set-ScheduledTask { throw 'Unexpected scheduler mutation in an input validation test' }
    }

    It 'rejects a priority above 10' {
        $p = Join-Path $TestDrive 'bad.json'
        '{"schemaVersion":1,"tasks":[{"path":"\\","name":"X","priority":11,"reason":"r"}]}' | Set-Content $p
        { & $script:Tool -PolicyPath $p } | Should -Throw '*Invalid priority*'
    }
    It 'rejects an entry without a reason' {
        $p = Join-Path $TestDrive 'noreason.json'
        '{"schemaVersion":1,"tasks":[{"path":"\\","name":"X","priority":6,"reason":""}]}' | Set-Content $p
        { & $script:Tool -PolicyPath $p } | Should -Throw '*no reason*'
    }
    It 'rejects an unknown schema version' {
        $p = Join-Path $TestDrive 'schema.json'
        '{"schemaVersion":2,"tasks":[]}' | Set-Content $p
        { & $script:Tool -PolicyPath $p } | Should -Throw '*schemaVersion*'
    }
    It 'refuses -Apply together with -Revert' {
        $p = Join-Path $TestDrive 'conflicting-modes.json'
        '{"schemaVersion":1,"tasks":[]}' | Set-Content -LiteralPath $p
        $backups = Join-Path $TestDrive 'conflicting-modes-backups'
        $null = New-Item -ItemType Directory -Path $backups
        $sentinel = Join-Path $backups 'fixture.txt'
        Set-Content -LiteralPath $sentinel -Value 'preserve this fixture'
        $original = (Get-FileHash -LiteralPath $sentinel).Hash

        try {
            { & $script:Tool -PolicyPath $p -BackupDir $backups -Apply -Revert } | Should -Throw '*mutually exclusive*'
        } finally {
            @(Get-ChildItem -LiteralPath $backups -Force).Count | Should -Be 1
            (Get-FileHash -LiteralPath $sentinel).Hash | Should -Be $original
        }
    }
    It 'prints help for --help without touching any task' {
        (& $script:Tool '--help' | Out-String) | Should -Match 'Applies \(or reverts\)'
    }
}

Describe 'Set-ScheduledTaskPriority.ps1 on a live throwaway task' -Tag 'HostLocal' -Skip:(-not ($IsWindows -and $env:PCAI_RUN_SCHEDULER_HOST_TESTS -ceq '1')) {
    # Selectors: every opted-in Task Scheduler case in this group.
    # Protects: safe preview, priority-only Apply, preservation of the first backup, and rollback.
    # Detects: scheduler state disagreeing with the tool output, backup overwrite, or a changed action.
    # Needs: an explicitly opted-in Windows host with permission to register a triggerless task under \PC-AI-Test\.
    # Breadcrumb: Tools/Set-ScheduledTaskPriority.ps1 preview, Apply and Revert.
    BeforeAll {
        $script:Name = 'psaccel-' + [guid]::NewGuid().ToString('N').Substring(0, 12)
        $a = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument '/c exit 0'
        $s = New-ScheduledTaskSettingsSet; $s.Priority = 7
        Register-ScheduledTask -TaskPath $script:TestPath -TaskName $script:Name -Action $a -Settings $s -ErrorAction Stop | Out-Null
        $script:Backups = Join-Path $TestDrive 'backups'
        $script:Pol = Join-Path $TestDrive 'live.json'
        (@{ schemaVersion = 1; tasks = @(
                @{ path = $script:TestPath; name = $script:Name; priority = 6; reason = 'test' },
                @{ path = $script:TestPath; name = 'psaccel-absent-task'; priority = 6; reason = 'absent on this host' }) } | ConvertTo-Json -Depth 5) | Set-Content $script:Pol
        function Get-Live { (Get-ScheduledTask -TaskPath $script:TestPath -TaskName $script:Name) }
        function Run([hashtable]$Switches = @{}) { @(& $script:Tool -PolicyPath $script:Pol -BackupDir $script:Backups @Switches | Where-Object { $null -ne $_.PSObject.Properties['Task'] }) }
    }
    AfterAll { Unregister-ScheduledTask -TaskPath $script:TestPath -TaskName $script:Name -Confirm:$false -ErrorAction SilentlyContinue }

    It 'previews without changing anything, and reports a task absent from this host as skipped' {
        $rows = Run
        ($rows | Where-Object Task -eq "$($script:TestPath)$($script:Name)").Action | Should -Be 'would change'
        ($rows | Where-Object Task -like '*psaccel-absent-task').Action | Should -Be 'skipped: not on this host'
        (Get-Live).Settings.Priority | Should -Be 7
        Test-Path $script:Backups | Should -BeFalse
    }
    It 'applies priority 6, writes a backup, and leaves the action untouched' {
        $before = (Get-Live).Actions[0].Execute
        $rows = Run @{ Apply = $true }
        ($rows | Where-Object Task -eq "$($script:TestPath)$($script:Name)").Action | Should -Be 'changed'
        (Get-Live).Settings.Priority | Should -Be 6
        (Get-Live).Actions[0].Execute | Should -Be $before
        @(Get-ChildItem $script:Backups -Filter 'pre-priority__*.xml').Count | Should -Be 1
    }
    It 'is idempotent and keeps the FIRST backup (which records priority 7)' {
        $rows = Run @{ Apply = $true }
        ($rows | Where-Object Task -eq "$($script:TestPath)$($script:Name)").Action | Should -Be 'unchanged'
        $bk = Get-ChildItem $script:Backups -Filter 'pre-priority__*.xml' | Select-Object -First 1
        # Export-ScheduledTask omits <Priority> at the default 7, so the first backup must NOT contain a 6.
        $s = ([xml](Get-Content $bk.FullName -Raw)).Task.Settings
        $recorded = if ($s.PSObject.Properties['Priority']) { [int]$s.Priority } else { 7 }
        $recorded | Should -Be 7
    }
    It 'reverts to the recorded priority' {
        $rows = Run @{ Revert = $true }
        ($rows | Where-Object Task -eq "$($script:TestPath)$($script:Name)").Action | Should -Be 'reverted'
        (Get-Live).Settings.Priority | Should -Be 7
    }
}
