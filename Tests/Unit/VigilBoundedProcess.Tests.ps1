BeforeAll {
    $repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
    . (Join-Path $repoRoot 'Tools/SystemScripts/Networking/Invoke-VigilBoundedProcess.ps1')
    $pwshPath = (Get-Command pwsh -CommandType Application | Select-Object -First 1).Source
}
Describe 'Shared Windows owned process runner' {
    It 'preserves exact quoted arguments, UTF8, empty values and the requested working directory' {
        $argumentScript = Join-Path $TestDrive 'argument capture.ps1'
        '[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); [Console]::Write((@{arguments=@($args); cwd=[Environment]::CurrentDirectory} | ConvertTo-Json -Compress))' | Set-Content -LiteralPath $argumentScript
        $expected = @('space value', 'a"b', '', 'C:\trailing\', 'éΩ')
        $result = Invoke-VigilBoundedProcess -FilePath $pwshPath -Arguments (@('-NoProfile', '-File', $argumentScript) + $expected) -WorkingDirectory $TestDrive -TimeoutSeconds 5
        $result.ExitCode | Should -Be 0
        $result.Stderr | Should -BeNullOrEmpty
        $actual = $result.Stdout | ConvertFrom-Json
        $actual.arguments.Count | Should -Be 5
        for ($i = 0; $i -lt $expected.Count; $i++) { $actual.arguments[$i] | Should -BeExactly $expected[$i] }
        $actual.cwd | Should -BeExactly $TestDrive
    }
    It 'streams large UTF8 stdin to EOF without truncation or a BOM and captures both outputs' {
        $inputValue = ('å' * 1000000) + "`ncomplete"
        $command = '[Console]::Write([Console]::In.ReadToEnd()); [Console]::Error.Write("error-receipt"); exit 9'
        $result = Invoke-VigilBoundedProcess -FilePath $pwshPath -Arguments @('-NoProfile', '-Command', $command) -InputText $inputValue -TimeoutSeconds 8
        $result.ExitCode | Should -Be 9
        $result.Stdout | Should -BeExactly $inputValue
        $result.Stderr | Should -BeExactly 'error-receipt'
    }
    It 'gives absent stdin immediate EOF instead of inheriting an interactive console' {
        $result = Invoke-VigilBoundedProcess -FilePath $pwshPath -Arguments @('-NoProfile', '-Command', '[Console]::Write("<"+[Console]::In.ReadToEnd()+">")') -TimeoutSeconds 5
        $result.ExitCode | Should -Be 0
        $result.Stdout | Should -BeExactly '<>'
    }
    It 'bounds large stdin to a child that never reads and terminates the owned child' {
        $pidFile = Join-Path $TestDrive 'no-read.pid'
        $command = "[IO.File]::WriteAllText('$($pidFile.Replace("'", "''"))', [string]`$PID); Start-Sleep -Seconds 30"
        $clock = [Diagnostics.Stopwatch]::StartNew()
        { Invoke-VigilBoundedProcess -FilePath $pwshPath -Arguments @('-NoProfile', '-Command', $command) -InputText ('x' * 8000000) -TimeoutSeconds 2 } | Should -Throw '*timed out*process tree terminated*'
        $clock.Elapsed.TotalSeconds | Should -BeLessThan 4
        Test-Path -LiteralPath $pidFile | Should -BeTrue
        Get-Process -Id ([int](Get-Content -LiteralPath $pidFile -Raw)) -ErrorAction SilentlyContinue | Should -BeNullOrEmpty
    }
    It 'kills pipe-inheriting orphan descendants after a successful parent exit' {
        $pidFile = Join-Path $TestDrive 'orphan.pid'
        $command = @"
`$start = [Diagnostics.ProcessStartInfo]::new()
`$start.FileName = '$($pwshPath.Replace("'", "''"))'
`$start.UseShellExecute = `$false
`$start.CreateNoWindow = `$true
foreach (`$value in @('-NoProfile', '-Command', 'Start-Sleep -Seconds 30')) { `$start.ArgumentList.Add(`$value) }
`$child = [Diagnostics.Process]::Start(`$start)
[IO.File]::WriteAllText('$($pidFile.Replace("'", "''"))', [string]`$child.Id)
[Console]::Write('finished-parent')
exit 0
"@
        $clock = [Diagnostics.Stopwatch]::StartNew()
        $result = Invoke-VigilBoundedProcess -FilePath $pwshPath -Arguments @('-NoProfile', '-Command', $command) -TimeoutSeconds 3
        $clock.Elapsed.TotalSeconds | Should -BeLessThan 3
        $result.ExitCode | Should -Be 0
        $result.Stdout | Should -BeExactly 'finished-parent'
        Get-Process -Id ([int](Get-Content -LiteralPath $pidFile -Raw)) -ErrorAction SilentlyContinue | Should -BeNullOrEmpty
    }
    # Protects: independent UTF-8 output capture preserves both text streams and the exit code.
    # Detects: a shared limit or a byte count that cuts off valid decoded text.
    # Needs: a real PowerShell child that emits 64 multibyte characters separately on each pipe.
    # Breadcrumb: Tools/SystemScripts/Networking/Invoke-VigilBoundedProcess.ps1
    It 'captures both streams exactly at the independent character limit' {
        $command = '[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); $text = [string][char]0xe9 * 64; [Console]::Write($text); [Console]::Error.Write($text); exit 9'
        $result = Invoke-VigilBoundedProcess -FilePath $pwshPath -Arguments @('-NoProfile', '-Command', $command) -TimeoutSeconds 8 -MaxOutputCharacters 64
        $result.ExitCode | Should -Be 9
        $result.Stdout | Should -BeExactly ([string][char]0xe9 * 64)
        $result.Stderr | Should -BeExactly ([string][char]0xe9 * 64)
    }

    # Protects: over-limit output stops an owned Windows job early.
    # Detects: unbounded capture, a pipe-specific gap, waiting for the normal timeout, or a surviving child.
    # Needs: one real PowerShell leader, one disposable descendant, and one 65-character write.
    # Breadcrumb: Tools/SystemScripts/Networking/Invoke-VigilBoundedProcess.ps1
    It 'rejects <Stream> overflow and reaps both owned processes before the deadline' -TestCases @(
        @{ Stream = 'stdout'; WriteOutput = '[Console]::Write("o" * 65)' }
        @{ Stream = 'stderr'; WriteOutput = '[Console]::Error.Write("e" * 65)' }
    ) {
        param($Stream, $WriteOutput)
        $pidFile = Join-Path $TestDrive "$Stream-overflow.json"
        $command = @"
`$start = [Diagnostics.ProcessStartInfo]::new()
`$start.FileName = '$($pwshPath.Replace("'", "''"))'
`$start.UseShellExecute = `$false
`$start.CreateNoWindow = `$true
foreach (`$value in @('-NoProfile', '-Command', 'Start-Sleep -Seconds 30')) { `$start.ArgumentList.Add(`$value) }
`$child = [Diagnostics.Process]::Start(`$start)
[IO.File]::WriteAllText('$($pidFile.Replace("'", "''"))', (ConvertTo-Json -Compress -InputObject @(`$PID, `$child.Id)))
$WriteOutput
Start-Sleep -Seconds 30
"@
        $clock = [Diagnostics.Stopwatch]::StartNew()
        { Invoke-VigilBoundedProcess -FilePath $pwshPath -Arguments @('-NoProfile', '-Command', $command) -TimeoutSeconds 12 -MaxOutputCharacters 64 } |
            Should -Throw "*$Stream exceeded the 64 character capture limit*"
        $clock.Elapsed.TotalSeconds | Should -BeLessThan 8
        $ownedIds = Get-Content -LiteralPath $pidFile -Raw | ConvertFrom-Json
        $ownedIds.Count | Should -Be 2
        foreach ($ownedId in $ownedIds) {
            $process = Get-Process -Id $ownedId -ErrorAction SilentlyContinue
            if ($process) { Wait-Process -InputObject $process -Timeout 2 -ErrorAction SilentlyContinue }
            Get-Process -Id $ownedId -ErrorAction SilentlyContinue | Should -BeNullOrEmpty
        }
        Get-VigilPendingProcessCustody | Should -BeNullOrEmpty
    }

    # Protects: a session with the original managed type refuses new launches while its custody commands still work.
    # Detects: falling through to the previous Run overload or preventing an existing cleanup retry.
    # Needs: a fresh child session and an inert stand-in for the previous managed type.
    # Breadcrumb: Tools/SystemScripts/Networking/Invoke-VigilBoundedProcess.ps1
    It 'requires a fresh session for the previous runner while retaining its custody commands' {
        $legacyProbe = Join-Path $TestDrive 'legacy-runner-probe.ps1'
        @'
param([string]$HelperPath)
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition 'using System; namespace Vigil { public static class BoundedProcess { public const int ContractVersion = 3; public static object Run(string path, string[] arguments, int timeout, string directory, string input) { throw new InvalidOperationException("Legacy Run must not be used."); } public static Guid Retried; public static Guid[] GetPendingCleanupIds() { return new[] { new Guid(1, 2, 3, new byte[8]) }; } public static void RetryCleanup(Guid id) { Retried = id; } } }'
. $HelperPath
$refused = $false
try {
    $null = Invoke-VigilBoundedProcess -FilePath (Join-Path $PSHOME 'pwsh.exe') -Arguments @('-NoProfile', '-Command', 'exit 9') -TimeoutSeconds 3
} catch {
    if ($_.Exception.Message -notlike '*predates bounded output capture*start a fresh PowerShell session*') { throw }
    $refused = $true
}
if (-not $refused) { throw 'The old runner allowed a launch.' }
$held = Get-VigilPendingProcessCustody
Stop-VigilPendingProcessCustody -CustodyId $held -Confirm:$false
if ([Vigil.BoundedProcess]::Retried -ne $held) { throw 'The old runner did not receive its custody retry.' }
'@ | Set-Content -LiteralPath $legacyProbe -Encoding utf8
        $helperPath = Join-Path $repoRoot 'Tools/SystemScripts/Networking/Invoke-VigilBoundedProcess.ps1'
        & $pwshPath -NoLogo -NoProfile -NonInteractive -File $legacyProbe -HelperPath $helperPath
        $LASTEXITCODE | Should -Be 0
    }

    It 'retains launch failure and rejects invalid deadline before launching' {
        { Invoke-VigilBoundedProcess -FilePath (Join-Path $TestDrive 'absent.exe') -TimeoutSeconds 1 } | Should -Throw '*CreateProcess suspended*'
        { Invoke-VigilBoundedProcess -FilePath $pwshPath -TimeoutSeconds 0 } | Should -Throw
        { Invoke-VigilBoundedProcess -FilePath $pwshPath -TimeoutSeconds 3601 } | Should -Throw
        { Invoke-VigilBoundedProcess -FilePath $pwshPath -WorkingDirectory (Join-Path $TestDrive 'absent-dir') } | Should -Throw '*CreateProcess suspended*'
    }
}
