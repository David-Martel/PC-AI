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
