#Requires -Version 5.1
#Requires -Modules Pester

$windows = [Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT
Describe 'Bitwarden status owns one deadline' -Tag 'Unit', 'Windows' -Skip:(-not $windows) {
    BeforeAll {
        . (Join-Path (Split-Path $PSScriptRoot -Parent) 'Initialize-BitwardenSession.ps1')

        function Invoke-StatusDeadlineFixture {
            param([string]$Source, [int]$TimeoutSeconds)
            [IO.File]::WriteAllText($script:StatusFixture, $Source)
            $watch = [Diagnostics.Stopwatch]::StartNew()
            $response = Invoke-BwStatusProcess -Session 'synthetic-status-session' -TimeoutSeconds $TimeoutSeconds
            [pscustomobject]@{ Response = $response; ElapsedMilliseconds = $watch.ElapsedMilliseconds }
        }
    }

    BeforeEach {
        $script:StatusFixture = Join-Path $TestDrive 'bw-status-fixture.ps1'
        Mock Get-Command { [pscustomobject]@{ Source = $script:StatusFixture } } -ParameterFilter { $Name -eq 'bw' }
    }

    # Protects: successful JSON returned after both output streams finish.
    # Detects: deadlock when stderr fills before the child can write status on stdout.
    # Needs: the current Windows PowerShell host, TestDrive and a synthetic child only.
    # Breadcrumb: ../Initialize-BitwardenSession.ps1, Invoke-BwStatusProcess.
    It 'returns status with exit zero after draining a full stderr pipe' {
        $sample = Invoke-StatusDeadlineFixture -TimeoutSeconds 2 -Source @'
[Console]::Error.Write('e' * 131072)
[Console]::Out.WriteLine('{"status":"unlocked"}')
exit 0
'@
        $sample.Response.TimedOut | Should -BeFalse -Because "the fixture returned in $($sample.ElapsedMilliseconds) ms"
        $sample.Response.ExitCode | Should -Be 0
        $sample.Response.StdOut.Trim() | Should -BeExactly '{"status":"unlocked"}'
    }

    # Protects: stderr cannot replace stdout or erase a nonzero child exit.
    # Detects: reporting a failed status process as successful when its JSON looks valid.
    # Needs: the current Windows PowerShell host and an isolated child with a nonzero exit.
    # Breadcrumb: ../Initialize-BitwardenSession.ps1, Invoke-BwStatusProcess.
    It 'keeps the native exit code even when stdout looks unlocked' {
        $sample = Invoke-StatusDeadlineFixture -TimeoutSeconds 2 -Source @'
[Console]::Error.WriteLine('synthetic private diagnostics')
[Console]::Out.WriteLine('{"status":"unlocked"}')
exit 7
'@
        $sample.Response.TimedOut | Should -BeFalse
        $sample.Response.ExitCode | Should -Be 7
        $sample.Response.StdOut.Trim() | Should -BeExactly '{"status":"unlocked"}'
        $sample.Response.PSObject.Properties.Name | Should -Not -Contain 'StdErr'
    }

    # Protects: a child which has not exited cannot make an unlocked-looking status usable.
    # Detects: unbounded process wait or returning partial output on timeout.
    # Needs: the current Windows PowerShell host and a bounded synthetic sleeping child.
    # Breadcrumb: ../Initialize-BitwardenSession.ps1, Invoke-BwStatusProcess.
    It 'times out the owned child and discards its partial status' {
        $sample = Invoke-StatusDeadlineFixture -TimeoutSeconds 2 -Source @'
[Console]::Out.WriteLine('{"status":"unlocked"}')
Start-Sleep -Seconds 7
'@
        $sample.Response.TimedOut | Should -BeTrue
        $sample.Response.ExitCode | Should -BeNullOrEmpty
        $sample.Response.StdOut | Should -BeNullOrEmpty
        $sample.ElapsedMilliseconds | Should -BeLessThan 5000
    }

    # Protects: a launcher exit cannot extend the wait for inherited stdout or stderr handles.
    # Detects: waiting for EOF without an absolute deadline after the primary process exits.
    # Needs: the current Windows PowerShell host. A disposable descendant exits on its own.
    # Breadcrumb: ../Initialize-BitwardenSession.ps1, Invoke-BwStatusProcess.
    It 'times out when a descendant holds redirected output after launcher exit' {
        $marker = Join-Path $TestDrive 'pipe-child.pid'
        try {
            $sample = Invoke-StatusDeadlineFixture -TimeoutSeconds 2 -Source @'
$holder = [Diagnostics.ProcessStartInfo]::new()
$holder.FileName = (Get-Process -Id $PID).Path
$holder.Arguments = '-NoLogo -NoProfile -NonInteractive -Command "Start-Sleep -Seconds 7"'
$holder.UseShellExecute = $false
$holder.CreateNoWindow = $true
$child = [Diagnostics.Process]::Start($holder)
try {
    [IO.File]::WriteAllText((Join-Path $PSScriptRoot 'pipe-child.pid'), [string]$child.Id)
}
finally {
    $child.Dispose()
}
[Console]::Out.WriteLine('{"status":"unlocked"}')
exit 0
'@
            [IO.File]::Exists($marker) | Should -BeTrue
            $sample.Response.TimedOut | Should -BeTrue -Because "the inherited-pipe fixture returned in $($sample.ElapsedMilliseconds) ms"
            $sample.Response.ExitCode | Should -BeNullOrEmpty
            $sample.Response.StdOut | Should -BeNullOrEmpty
            $sample.ElapsedMilliseconds | Should -BeLessThan 5000
        }
        finally {
            if ([IO.File]::Exists($marker)) {
                # Wait for the synthetic descendant. Never terminate by a PID from a file.
                $child = Get-Process -Id ([int][IO.File]::ReadAllText($marker)) -ErrorAction SilentlyContinue
                if ($child) {
                    try { $null = $child.WaitForExit(8000) }
                    finally { $child.Dispose() }
                }
            }
        }
    }
}
