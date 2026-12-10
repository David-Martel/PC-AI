#Requires -Version 5.1
#Requires -Modules Pester

$windows = [Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT
Describe 'WSL startup consumes a published Bitwarden session' -Tag 'Unit', 'Windows' -Skip:(-not $windows) {
    BeforeAll {
        $sourcePath = Join-Path (Split-Path $PSScriptRoot -Parent) 'Start-WSLDockerServices.ps1'
        $tokens = $null
        $parseErrors = $null
        $ast = [Management.Automation.Language.Parser]::ParseFile($sourcePath, [ref]$tokens, [ref]$parseErrors)
        if ($parseErrors.Count -ne 0) { throw 'Startup script does not parse.' }
        # Load function definitions only. The deployed main block can start services.
        foreach ($statement in $ast.EndBlock.Statements) {
            if ($statement -is [Management.Automation.Language.FunctionDefinitionAst]) {
                . ([scriptblock]::Create($statement.Extent.Text))
            }
        }
    }

    BeforeEach {
        $script:SavedSession = [Environment]::GetEnvironmentVariable('BW_SESSION', 'Process')
        [Environment]::SetEnvironmentVariable('BW_SESSION', $null, 'Process')
        $script:AttemptFile = Join-Path $TestDrive 'session-attempts.txt'
        $script:PublicationFile = Join-Path $TestDrive 'session-ready.txt'
        $script:SyncFile = Join-Path $TestDrive 'sync-process.txt'
        foreach ($path in @($script:AttemptFile, $script:PublicationFile, $script:SyncFile)) {
            [IO.File]::Delete($path)
        }
        $script:Config = @{
            InitBitwardenScript = Join-Path $TestDrive 'fake-initialize.ps1'
            SyncCredentialsScript = Join-Path $TestDrive 'fake-sync.ps1'
        }
        $script:BitwardenSessionWaitSeconds = 30
        $script:StartupDelay = 0
        $script:WslDistro = 'synthetic-distro'
        $script:MaxRetries = 1
        $script:RetryDelay = 1
        $script:DockerReadyRetries = 1
        $script:DockerReadyDelay = 1
        $script:SkipBitwarden = $false
        $script:SkipRAGRedis = $true
        $script:SkipPodman = $true

        [IO.File]::WriteAllText($script:Config.InitBitwardenScript, @'
param([switch]$ReuseOnly)
if (-not $ReuseOnly) { throw 'The fake initializer must be invoked read-only.' }
[IO.File]::AppendAllText((Join-Path $PSScriptRoot 'session-attempts.txt'), ('reuse' + [Environment]::NewLine))
if (-not [IO.File]::Exists((Join-Path $PSScriptRoot 'session-ready.txt'))) {
    Write-Output 'synthetic diagnostic withheld'
    exit 1
}
$env:BW_SESSION = 'synthetic-ready-session'
exit 0
'@)
        [IO.File]::WriteAllText($script:Config.SyncCredentialsScript, @'
if ($env:BW_SESSION -cne 'synthetic-ready-session') { exit 1 }
[IO.File]::WriteAllText((Join-Path $PSScriptRoot 'sync-process.txt'), [string]$PID)
exit 0
'@)

        Mock Write-Log { }
        Mock Initialize-DockerMcpMode { }
        Mock Start-LxssManager { $true }
        Mock Initialize-WSL { $true }
        Mock Initialize-DNS { $true }
        Mock Start-HyperVBridges { $true }
        Mock Start-DockerDesktop { $true }
        Mock Wait-DockerEngine { $true }
    }

    AfterEach {
        [Environment]::SetEnvironmentVariable('BW_SESSION', $script:SavedSession, 'Process')
    }

    # Protects: immediate startup when the session has already been published.
    # Detects: waiting on every startup or losing the adopted session before registry sync.
    # Needs: PowerShell on Windows and synthetic initializer and sync script files in TestDrive.
    # Breadcrumb: ../Start-WSLDockerServices.ps1, Initialize-Bitwarden and Invoke-StartupSequence.
    It 'uses an already published session without sleeping' {
        [IO.File]::WriteAllText($script:PublicationFile, 'ready')
        Mock Start-Sleep { throw 'A ready session must not delay startup.' }
        Invoke-StartupSequence | Should -Be 0
        [IO.File]::ReadAllLines($script:AttemptFile).Count | Should -Be 1
        [IO.File]::ReadAllText($script:SyncFile) | Should -BeExactly ([string]$PID)
        Should -Invoke Start-Sleep -Times 0 -Exactly
    }

    # Protects: a slow producer can publish after the first check and still unlock the sync phase.
    # Detects: single-shot startup, non-reuse invocation, or an isolated process losing the token.
    # Needs: a mocked poll interval and synthetic initializer and sync script files.
    # Breadcrumb: ../Start-WSLDockerServices.ps1, Initialize-Bitwarden and Sync-Credentials.
    It 'retries read-only after delayed publication and syncs in the caller process' {
        Mock Start-Sleep { [IO.File]::WriteAllText($script:PublicationFile, 'ready') }
        Invoke-StartupSequence | Should -Be 0
        [IO.File]::ReadAllLines($script:AttemptFile).Count | Should -Be 2
        [IO.File]::ReadAllText($script:SyncFile) | Should -BeExactly ([string]$PID)
        Should -Invoke Start-Sleep -Times 1 -Exactly -ParameterFilter {
            $Milliseconds -gt 0 -and $Milliseconds -le 5000
        }
        Should -Invoke Write-Log -Times 0 -Exactly -ParameterFilter {
            $Message -match 'synthetic diagnostic withheld|synthetic-ready-session'
        }
    }

    # Protects: a missing publication cannot block Docker startup indefinitely or run credential sync.
    # Detects: returning immediately, retrying beyond a short deadline or failing the noncredential phase.
    # Needs: a real monotonic one-second budget with a synthetic initializer that stays unready.
    # Breadcrumb: ../Start-WSLDockerServices.ps1, Initialize-Bitwarden and Invoke-StartupSequence.
    It 'ends the bounded retry window and continues without credential sync' {
        $script:BitwardenSessionWaitSeconds = 1
        $timer = [Diagnostics.Stopwatch]::StartNew()
        Invoke-StartupSequence | Should -Be 2
        $elapsed = $timer.ElapsedMilliseconds
        $elapsed | Should -BeGreaterOrEqual 900
        $elapsed | Should -BeLessThan 4000
        [IO.File]::ReadAllLines($script:AttemptFile).Count | Should -Be 1
        [IO.File]::Exists($script:SyncFile) | Should -BeFalse
        Should -Invoke Start-DockerDesktop -Times 1 -Exactly
    }

    # Protects: previewing the consumer never touches the initializer or waits for the producer.
    # Detects: a startup preview running read-only authentication code, waiting or writing a log.
    # Needs: synthetic initializer path and logging and sleep mocks.
    # Breadcrumb: ../Start-WSLDockerServices.ps1, Initialize-Bitwarden.
    It 'bypasses the readiness probe and waiting during WhatIf' {
        Mock Start-Sleep { throw 'WhatIf must not wait.' }
        Initialize-Bitwarden -WhatIf | Should -BeTrue
        [IO.File]::Exists($script:AttemptFile) | Should -BeFalse
        [IO.File]::Exists($script:SyncFile) | Should -BeFalse
        Should -Invoke Start-Sleep -Times 0 -Exactly
        Should -Invoke Write-Log -Times 0 -Exactly
        [Environment]::GetEnvironmentVariable('BW_SESSION', 'Process') | Should -BeNullOrEmpty
    }
}
