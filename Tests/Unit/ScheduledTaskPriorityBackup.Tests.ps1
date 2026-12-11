# Scheduler calls are backed by fixture objects for every test in this file.
BeforeAll {
    $script:Tool = Join-Path $PSScriptRoot '../../Tools/Set-ScheduledTaskPriority.ps1'

    function Get-ScheduledTask {
        [CmdletBinding()]
        param([string]$TaskPath, [string]$TaskName)

        $key = "$TaskPath$TaskName"
        if ($fixture.Tasks.ContainsKey($key)) {
            $fixture.LookupCalls++
            if ($fixture.LookupCalls -eq $fixture.DriftOnLookup) {
                $fixture.Tasks[$key] = 9
            }
            [pscustomobject]@{
                TaskPath = $TaskPath
                TaskName = $TaskName
                Settings = [pscustomobject]@{ Priority = $fixture.Tasks[$key] }
            }
        }
    }

    function Export-ScheduledTask {
        [CmdletBinding()]
        param([string]$TaskPath, [string]$TaskName, [object]$InputObject)

        if ($InputObject) {
            $TaskPath = $InputObject.TaskPath
            $TaskName = $InputObject.TaskName
        }
        $key = "$TaskPath$TaskName"
        if ($null -ne $fixture.PriorityAtExport) {
            $fixture.Tasks[$key] = $fixture.PriorityAtExport
        }
        $priority = $fixture.Tasks[$key]
        $fixture.ExportCalls++
        $priorityXml = if ($priority -eq 7) { '' } else { "<Priority>$priority</Priority>" }
        '<?xml version="1.0" encoding="UTF-16"?><Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task"><Settings>' +
            $priorityXml + '</Settings></Task>'
    }

    function Set-ScheduledTask {
        [CmdletBinding()]
        param([string]$TaskPath, [string]$TaskName, [object]$Settings)

        $fixture.SetCalls++
        if (-not $fixture.IgnoreWrites) {
            $fixture.Tasks["$TaskPath$TaskName"] = $Settings.Priority
        }
    }

    function Write-FixturePolicy([hashtable[]]$Tasks) {
        @{ schemaVersion = 1; tasks = $Tasks } | ConvertTo-Json -Depth 4 |
            Set-Content -LiteralPath $script:Policy
    }

    function Invoke-FixturePolicy([hashtable]$Mode) {
        # The child script and its scheduler command stubs share this per-case fixture.
        $fixture = $script:Fixture
        $fixture.Rows = @(& $script:Tool -PolicyPath $script:Policy -BackupDir $script:Backups @Mode |
            Where-Object { $_ -isnot [string] })
    }
}

Describe 'Scheduled task priority backup custody' -Tag 'Unit', 'Portable' {
    BeforeEach {
        $casePath = Join-Path $TestDrive ([guid]::NewGuid().ToString('N'))
        $null = New-Item -ItemType Directory -Path $casePath
        $script:Backups = Join-Path $casePath 'backups'
        $script:Policy = Join-Path $casePath 'policy.json'
        $script:Fixture = @{
            Tasks = @{}
            SetCalls = 0
            ExportCalls = 0
            LookupCalls = 0
            DriftOnLookup = 0
            PriorityAtExport = $null
            IgnoreWrites = $false
            Rows = @()
        }
    }

    # Protects: separate original priorities and repeatable rollback after names used to alias.
    # Detects: collapsing root and folder identities, overwriting the first backup, or consuming it.
    # Needs: fixture scheduler and writable Pester TestDrive.
    # Breadcrumb: Tools/Set-ScheduledTaskPriority.ps1 (backup naming and Apply/Revert).
    It 'keeps and restores distinct first backups for ambiguous old names' {
        $script:Fixture.Tasks['\Folder\Health'] = 3
        $script:Fixture.Tasks['\Folder_Health'] = 7
        Write-FixturePolicy @(
            @{ path = '\Folder\'; name = 'Health'; priority = 6; reason = 'fixture' }
            @{ path = '\'; name = 'Folder_Health'; priority = 6; reason = 'fixture' }
        )

        Invoke-FixturePolicy @{ Apply = $true }
        $script:Fixture.Tasks['\Folder\Health'] | Should -Be 6
        $script:Fixture.Tasks['\Folder_Health'] | Should -Be 6
        $backups = @(Get-ChildItem -LiteralPath $script:Backups -File -Filter 'pre-priority__*.xml')
        $backups.Count | Should -Be 2
        $firstHashes = @($backups | Get-FileHash | Sort-Object Path).Hash

        $script:Fixture.Tasks['\Folder\Health'] = 9
        $script:Fixture.Tasks['\Folder_Health'] = 10
        Invoke-FixturePolicy @{ Apply = $true }
        Invoke-FixturePolicy @{ Revert = $true }
        $script:Fixture.Tasks['\Folder\Health'] | Should -Be 3
        $script:Fixture.Tasks['\Folder_Health'] | Should -Be 7
        @($backups | Get-FileHash | Sort-Object Path).Hash | Should -Be $firstHashes
    }

    # Selectors: the Apply and Revert cases below.
    # Protects: Apply and Revert read only backups belonging to the selected task.
    # Detects: accepting a valid XML backup at the wrong task's filename.
    # Needs: fixture scheduler and two valid backups from the script itself.
    # Breadcrumb: Tools/Set-ScheduledTaskPriority.ps1 (backup validation).
    It 'refuses another task backup before any <Mode>' -ForEach @(
        @{ Mode = 'Apply' }, @{ Mode = 'Revert' }
    ) {
        $script:Fixture.Tasks['\First'] = 3
        $script:Fixture.Tasks['\Second'] = 8
        Write-FixturePolicy @(@{ path = '\'; name = 'First'; priority = 6; reason = 'fixture' })
        Invoke-FixturePolicy @{ Apply = $true }
        $first = Get-ChildItem -LiteralPath $script:Backups -File -Filter '*.xml'
        Write-FixturePolicy @(@{ path = '\'; name = 'Second'; priority = 6; reason = 'fixture' })
        Invoke-FixturePolicy @{ Apply = $true }
        $second = Get-ChildItem -LiteralPath $script:Backups -File -Filter '*.xml' |
            Where-Object FullName -NE $first.FullName
        Copy-Item -LiteralPath $first.FullName -Destination $second.FullName -Force
        $script:Fixture.Tasks['\Second'] = 9
        $script:Fixture.SetCalls = 0

        { Invoke-FixturePolicy @{ $Mode = $true } } | Should -Throw '*backup identity*'
        $script:Fixture.SetCalls | Should -Be 0
        $script:Fixture.Tasks['\Second'] | Should -Be 9
    }

    # Selectors: the Apply and Revert cases below.
    # Protects: unbound preexisting files stay available for separately reviewed recovery.
    # Detects: applying without reliable rollback or undoing a task from an ambiguous older file.
    # Needs: fixture scheduler and an old-style native XML file.
    # Breadcrumb: Tools/Set-ScheduledTaskPriority.ps1 (legacy backup detection).
    It 'preserves a legacy backup and refuses <Mode> without a bound backup' -ForEach @(
        @{ Mode = 'Apply' }, @{ Mode = 'Revert' }
    ) {
        $script:Fixture.Tasks['\Health'] = 9
        Write-FixturePolicy @(@{ path = '\'; name = 'Health'; priority = 6; reason = 'fixture' })
        $null = New-Item -ItemType Directory -Path $script:Backups
        $legacy = Join-Path $script:Backups 'pre-priority___Health.xml'
        '<Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task"><Settings /></Task>' |
            Set-Content -LiteralPath $legacy
        $legacyHash = (Get-FileHash -LiteralPath $legacy).Hash

        { Invoke-FixturePolicy @{ $Mode = $true } } | Should -Throw '*legacy backup*'
        $script:Fixture.SetCalls | Should -Be 0
        (Get-FileHash -LiteralPath $legacy).Hash | Should -Be $legacyHash
    }

    # Selectors: the rejected and successful Apply/Revert pairs below.
    # Protects: each success row reflects the exact task priority observed after the write.
    # Detects: reporting a rejected update as changed or reverted, leaving the wrong priority active.
    # Needs: fixture scheduler and writable Pester TestDrive.
    # Breadcrumb: Tools/Set-ScheduledTaskPriority.ps1 (Apply/Revert readback).
    It 'reports <Mode> as <Expected> after the scheduler write' -ForEach @(
        @{ Mode = 'Apply'; Persist = $false; Expected = 'failed'; Before = 7; Target = 6 }
        @{ Mode = 'Revert'; Persist = $false; Expected = 'failed'; Before = 6; Target = 7 }
        @{ Mode = 'Apply'; Persist = $true; Expected = 'changed'; Before = 7; Target = 6 }
        @{ Mode = 'Revert'; Persist = $true; Expected = 'reverted'; Before = 6; Target = 7 }
    ) {
        $script:Fixture.Tasks['\Health'] = 7
        Write-FixturePolicy @(@{ path = '\'; name = 'Health'; priority = 6; reason = 'fixture' })
        if ($Mode -eq 'Revert') { Invoke-FixturePolicy @{ Apply = $true } }
        $script:Fixture.SetCalls = 0
        $script:Fixture.IgnoreWrites = -not $Persist

        if ($Persist) {
            Invoke-FixturePolicy @{ $Mode = $true }
            $script:Fixture.Rows.Count | Should -Be 1
            $script:Fixture.Rows[0].Action | Should -Be $Expected
            $script:Fixture.Tasks['\Health'] | Should -Be $Target
        } else {
            { Invoke-FixturePolicy @{ $Mode = $true } } | Should -Throw '*reported success*'
            $script:Fixture.Tasks['\Health'] | Should -Be $Before
        }
        $script:Fixture.SetCalls | Should -Be 1
        @(Get-ChildItem -LiteralPath $script:Backups -File -Filter '*.xml').Count | Should -Be 1
    }

    # Selectors: both pre-write drift cases below.
    # Protects: a concurrent priority change survives and leaves the prior backup state intact.
    # Detects: overwriting a newer priority or publishing a rollback record for an aborted first Apply.
    # Needs: fixture scheduler and writable Pester TestDrive.
    # Breadcrumb: Tools/Set-ScheduledTaskPriority.ps1 (fresh settings before Apply/Revert).
    It 'preserves a concurrent priority change before <Mode>' -ForEach @(
        @{ Mode = 'Apply' }, @{ Mode = 'Revert' }
    ) {
        $script:Fixture.Tasks['\Health'] = 7
        Write-FixturePolicy @(@{ path = '\'; name = 'Health'; priority = 6; reason = 'fixture' })
        if ($Mode -eq 'Revert') {
            Invoke-FixturePolicy @{ Apply = $true }
            $backup = Get-ChildItem -LiteralPath $script:Backups -File -Filter '*.xml' | Get-FileHash
        }
        $script:Fixture.SetCalls = 0
        $script:Fixture.LookupCalls = 0
        $script:Fixture.DriftOnLookup = 2

        { Invoke-FixturePolicy @{ $Mode = $true } } | Should -Throw '*priority changed before*'
        $script:Fixture.SetCalls | Should -Be 0
        $script:Fixture.Tasks['\Health'] | Should -Be 9
        if ($Mode -eq 'Apply') {
            Test-Path -LiteralPath $script:Backups | Should -BeFalse
        } else {
            (Get-FileHash -LiteralPath $backup.Path).Hash | Should -Be $backup.Hash
        }
    }

    # Protects: the first backup represents the priority observed when planning the write.
    # Detects: publishing an original priority from a different scheduler state after a concurrent edit.
    # Needs: fixture scheduler with export-time drift and writable Pester TestDrive.
    # Breadcrumb: Tools/Set-ScheduledTaskPriority.ps1 (first Apply backup preimage).
    It 'does not publish an inconsistent first backup after export-time priority drift' {
        $script:Fixture.Tasks['\Health'] = 7
        $script:Fixture.PriorityAtExport = 9
        Write-FixturePolicy @(@{ path = '\'; name = 'Health'; priority = 6; reason = 'fixture' })

        { Invoke-FixturePolicy @{ Apply = $true } } | Should -Throw '*priority changed before*'
        $script:Fixture.SetCalls | Should -Be 0
        $script:Fixture.Tasks['\Health'] | Should -Be 9
        Test-Path -LiteralPath $script:Backups | Should -BeFalse
    }

    # Selectors: default preview and explicitly requested dry-run cases below.
    # Protects: preview never exports, writes a backup or changes the selected task.
    # Detects: an operator preview that mutates scheduler settings or creates backup files.
    # Needs: fixture scheduler and writable Pester TestDrive.
    # Breadcrumb: Tools/Set-ScheduledTaskPriority.ps1 (preview and DryRun dispatch).
    It '<Case> shows the proposed change without writing' -ForEach @(
        @{ Case = 'default preview'; Switches = @{} }
        @{ Case = 'Apply with -DryRun'; Switches = @{ Apply = $true; DryRun = $true } }
        @{ Case = 'Revert with --DryRun'; Switches = @{ Revert = $true; CliArgs = @('--DryRun') } }
    ) {
        $script:Fixture.Tasks['\Health'] = 7
        Write-FixturePolicy @(@{ path = '\'; name = 'Health'; priority = 6; reason = 'fixture' })

        Invoke-FixturePolicy $Switches
        $script:Fixture.Rows.Count | Should -Be 1
        $script:Fixture.Rows[0].Action | Should -Be 'would change'
        $script:Fixture.SetCalls | Should -Be 0
        $script:Fixture.Tasks['\Health'] | Should -Be 7
        $script:Fixture.ExportCalls | Should -Be 0
        Test-Path -LiteralPath $script:Backups | Should -BeFalse
    }
}
