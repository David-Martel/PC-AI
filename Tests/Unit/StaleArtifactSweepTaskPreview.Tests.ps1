#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

Describe 'Stale artifact sweep task preview' {
    BeforeAll {
        $script:Registrar = Join-Path $PSScriptRoot '../../Tools/SystemScripts/Machine/Register-StaleArtifactSweepTask.ps1'
    }

    # Protects: conflicting task preview and removal cannot reach the scheduler.
    # Detects: unregister, register, or launcher discovery before argument validation.
    # Needs: the registrar source and isolated function stand-ins, with no real task.
    # Breadcrumb: Tools/SystemScripts/Machine/Register-StaleArtifactSweepTask.ps1
    It 'rejects DefinitionOnly with Unregister before discovery or scheduler calls' {
        $calls = [pscustomobject]@{ Unregister = 0; Register = 0; Discovery = 0 }

        $errorMessage = & {
            function Unregister-ScheduledTask {
                param([string]$TaskName, [switch]$Confirm, [string]$ErrorAction)
                $calls.Unregister++
            }
            function Register-ScheduledTask {
                $calls.Register++
                throw 'Unexpected fixture registration.'
            }
            function Get-Command {
                $calls.Discovery++
                throw 'Unexpected fixture launcher discovery.'
            }

            try {
                $null = & $script:Registrar -DefinitionOnly -Unregister -TaskName 'PC-AI-StaleSweep-Preview-Fixture' -DeployedRoot $TestDrive
            } catch {
                $_.Exception.Message
            }
        }

        $calls.Unregister | Should -Be 0
        $calls.Register | Should -Be 0
        $calls.Discovery | Should -Be 0
        $errorMessage | Should -BeExactly '-DefinitionOnly and -Unregister cannot be combined.'
    }
}

Describe 'Stale artifact sweep task custody' {
    BeforeAll {
        $script:Registrar = Join-Path $PSScriptRoot '../../Tools/SystemScripts/Machine/Register-StaleArtifactSweepTask.ps1'
        $script:TaskName = 'PC-AI-StaleSweep-Custody-Fixture'
        function New-FixtureTask {
            param([string]$Arguments = '-File C:\fixture\Invoke-StaleArtifactSweep.ps1 -Mode Report')
            [pscustomobject]@{ TaskName = $script:TaskName; TaskPath = '\'; Actions = @([pscustomobject]@{ Execute = 'pwsh.exe'; Arguments = $Arguments }) }
        }
        # Runs the registrar against in-memory scheduler stand-ins. $State records every scheduler call; no real task is touched.
        function Invoke-FixtureRegistrar {
            param($State, [hashtable]$Parameters = @{})
            $backupDir = $State.BackupDir
            & {
                function Get-ScheduledTask { param([string]$TaskPath, $ErrorAction) $State.Calls.Add('Get'); @($State.Tasks) }
                function Export-ScheduledTask { param([string]$TaskName, [string]$TaskPath, $ErrorAction) $State.Calls.Add('Export'); '<Task><Fixture /></Task>' }
                function Unregister-ScheduledTask {
                    param([string]$TaskName, [string]$TaskPath, $Confirm, $ErrorAction)
                    $State.Calls.Add('Unregister')
                    $State.BackupAtUnregister = @(Get-ChildItem -LiteralPath $backupDir -Filter '*.xml' -ErrorAction SilentlyContinue).Count
                    if ($State.UnregisterWorks) { $State.Tasks = @() }
                }
                function Register-ScheduledTask {
                    param([string]$TaskName, $Action, $Trigger, $Settings, $Principal, [string]$Description, [switch]$Force, $ErrorAction)
                    $State.Calls.Add('Register'); $State.Force = [bool]$Force
                    $State.BackupAtRegister = @(Get-ChildItem -LiteralPath $backupDir -Filter '*.xml' -ErrorAction SilentlyContinue).Count
                    $State.Tasks = @([pscustomobject]@{ TaskName = $TaskName; TaskPath = '\'; Actions = @([pscustomobject]@{ Execute = $Action.Execute; Arguments = $Action.Argument }) })
                }
                function New-ScheduledTaskAction { param($Execute, $Argument, $WorkingDirectory) [pscustomobject]@{ Execute = $Execute; Argument = $Argument } }
                function New-ScheduledTaskTrigger { [pscustomobject]@{} }
                function New-ScheduledTaskSettingsSet { [pscustomobject]@{} }
                function New-ScheduledTaskPrincipal { [pscustomobject]@{} }
                function Get-Command { [pscustomobject]@{ Source = 'pwsh-fixture' } }
                try { $null = & $script:Registrar @Parameters -TaskName $script:TaskName -DeployedRoot $TestDrive -BackupDir $backupDir; $State.Error = $null }
                catch { $State.Error = $_.Exception.Message }
            }
        }
        function New-RegistrarState {
            param($Tasks = @(), [bool]$UnregisterWorks = $true)
            [pscustomobject]@{
                Calls = New-Object System.Collections.Generic.List[string]; Tasks = $Tasks; UnregisterWorks = $UnregisterWorks
                BackupDir = (Join-Path $TestDrive ('backups-' + [guid]::NewGuid().ToString('N').Substring(0, 6)))
                BackupAtUnregister = -1; BackupAtRegister = -1; Force = $null; Error = $null
            }
        }
    }

    # Protects: removal only reports success for a removal that happened, and only for this tool's own task.
    # Detects: Unregister-ScheduledTask run with errors suppressed and success printed regardless.
    # Needs: the registrar source and in-memory scheduler stand-ins.
    # Breadcrumb: Tools/SystemScripts/Machine/Register-StaleArtifactSweepTask.ps1
    It 'saves the task definition, removes only its own task, and verifies it is gone' {
        $state = New-RegistrarState -Tasks @(New-FixtureTask)
        Invoke-FixtureRegistrar -State $state -Parameters @{ Unregister = $true }
        $state.Error | Should -BeNullOrEmpty
        $state.Calls | Should -Contain 'Unregister'
        $state.BackupAtUnregister | Should -Be 1 -Because 'restoration evidence must exist before the task is removed'
        $state.Tasks.Count | Should -Be 0
    }
    It 'fails instead of reporting success when the scheduler still lists the task after removal' {
        $state = New-RegistrarState -Tasks @(New-FixtureTask) -UnregisterWorks $false
        Invoke-FixtureRegistrar -State $state -Parameters @{ Unregister = $true }
        $state.Error | Should -Match 'still registered'
    }
    It 'refuses to unregister a task of that name that is not the sweep report task' {
        $state = New-RegistrarState -Tasks @(New-FixtureTask -Arguments '-File C:\other\Backup-Everything.ps1')
        Invoke-FixtureRegistrar -State $state -Parameters @{ Unregister = $true }
        $state.Error | Should -Match 'not the stale-artifact sweep task'
        $state.Calls | Should -Not -Contain 'Unregister'
        $state.Tasks.Count | Should -Be 1
    }
    It 'reports an absent task as not registered without calling the scheduler to remove it' {
        $state = New-RegistrarState -Tasks @()
        Invoke-FixtureRegistrar -State $state -Parameters @{ Unregister = $true }
        $state.Error | Should -BeNullOrEmpty
        $state.Calls | Should -Not -Contain 'Unregister'
    }
    It 'does not unregister under -WhatIf' {
        $state = New-RegistrarState -Tasks @(New-FixtureTask)
        Invoke-FixtureRegistrar -State $state -Parameters @{ Unregister = $true; WhatIf = $true }
        $state.Error | Should -BeNullOrEmpty -Because 'the run must reach the preview, not fail on arguments'
        $state.Calls | Should -Not -Contain 'Unregister'
        $state.Tasks.Count | Should -Be 1
    }

    # Protects: replacing a task by name needs identity proof and a saved copy first.
    # Detects: Register-ScheduledTask -Force over any same-named task.
    # Needs: the registrar source and in-memory scheduler stand-ins.
    # Breadcrumb: Tools/SystemScripts/Machine/Register-StaleArtifactSweepTask.ps1
    It 'registers a new task without -Force and verifies it exists' {
        $state = New-RegistrarState -Tasks @()
        Invoke-FixtureRegistrar -State $state -Parameters @{}
        $state.Error | Should -BeNullOrEmpty
        $state.Calls | Should -Contain 'Register'
        $state.Force | Should -BeFalse
        $state.Tasks.Count | Should -Be 1
    }
    It 'replaces its own existing task only after saving its definition' {
        $state = New-RegistrarState -Tasks @(New-FixtureTask)
        Invoke-FixtureRegistrar -State $state -Parameters @{}
        $state.Error | Should -BeNullOrEmpty
        $state.BackupAtRegister | Should -Be 1
        $state.Force | Should -BeTrue
    }
    It 'refuses to replace a same-named task that is not the sweep report task' {
        $state = New-RegistrarState -Tasks @(New-FixtureTask -Arguments '-File C:\other\Backup-Everything.ps1')
        Invoke-FixtureRegistrar -State $state -Parameters @{}
        $state.Error | Should -Match 'not the stale-artifact sweep task'
        $state.Calls | Should -Not -Contain 'Register'
        $state.Tasks[0].Actions[0].Arguments | Should -Match 'Backup-Everything'
    }
}
