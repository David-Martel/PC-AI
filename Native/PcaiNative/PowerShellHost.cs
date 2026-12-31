using System.Diagnostics;
using System.Text;
using System.Text.Json;

namespace PcaiNative;

/// <summary>
/// One lasting pwsh process for tools, so that a module keeps its state from one call to the next: a tool can start a
/// backend and a later one can use it. A runspace inside this process cannot do that job: the SDK package brings no
/// command modules, not even Get-ChildItem or ConvertTo-Json, and it cannot start at all in a single-file build.
/// </summary>
public sealed class PowerShellHost : IDisposable
{
    private readonly SemaphoreSlim _gate = new(1, 1);
    private Process? _process;

    /// <summary>
    /// Executes a PowerShell command/script and returns the result as a JSON string.
    /// </summary>
    public Task<string> ExecuteAsync(string script) => ExecuteAsync(script, timeout: null);

    internal static string FormatErrorJson(string message) =>
        JsonSerializer.Serialize(new { error = message });

    /// <summary>
    /// Executes a PowerShell command/script with an optional timeout. A timeout ends the process and with it the state of
    /// its modules; the next call starts a new one.
    /// </summary>
    public async Task<string> ExecuteAsync(string script, TimeSpan? timeout)
    {
        await _gate.WaitAsync();
        try
        {
            var process = _process is { HasExited: false } ? _process : _process = Start();
            using var limit = timeout.HasValue ? new CancellationTokenSource(timeout.Value) : new CancellationTokenSource();
            var marker = Guid.NewGuid().ToString("N");
            await process.StandardInput.WriteLineAsync(BuildLine(script, marker).AsMemory(), limit.Token);
            await process.StandardInput.FlushAsync(limit.Token);

            // A tool can print lines of its own. Only the line with this call's marker is the answer.
            while (await process.StandardOutput.ReadLineAsync(limit.Token) is { } line)
            {
                var at = line.IndexOf(marker, StringComparison.Ordinal);
                if (at < 0)
                {
                    continue;
                }

                var answer = line[(at + marker.Length)..];
                var text = Encoding.UTF8.GetString(Convert.FromBase64String(answer[1..]));
                return answer[0] == '+' ? text : FormatErrorJson($"PowerShell execution failed: {text}");
            }

            Stop();
            return FormatErrorJson("Host execution failed: pwsh ended before it answered.");
        }
        catch (OperationCanceledException)
        {
            Stop();
            return FormatErrorJson("PowerShell execution timed out.");
        }
        catch (Exception ex)
        {
            Stop();
            return FormatErrorJson($"Host execution failed: {ex.Message}");
        }
        finally
        {
            _gate.Release();
        }
    }

    public void Dispose()
    {
        Stop();
        _gate.Dispose();
    }

    // pwsh reads this as one line. Base64 keeps every script and every result on that line.
    private static string BuildLine(string script, string marker)
    {
        var encoded = Convert.ToBase64String(Encoding.Unicode.GetBytes(script));
        return "try { $__all = @(. ([scriptblock]::Create([Text.Encoding]::Unicode.GetString([Convert]::FromBase64String('" + encoded + "')))) 2>&1); "
            + "$__bad = @($__all | Where-Object { $_ -is [Management.Automation.ErrorRecord] }); $__out = @($__all | Where-Object { $_ -isnot [Management.Automation.ErrorRecord] }); "
            + "$__sign = '+'; $__text = if ($__out.Count -and $__out[-1] -is [string] -and $__out[-1] -match '^\\s*[\\{\\[]') { $__out[-1] } "
            + "elseif ($__out.Count) { ConvertTo-Json -InputObject $__out -Depth 6 -Compress -WarningAction SilentlyContinue } "
            + "elseif ($__bad.Count) { $__sign = '-'; $__bad -join '; ' } else { '{}' } } catch { $__sign = '-'; $__text = \"$_\" }; "
            + "[Console]::Out.WriteLine('" + marker + "' + $__sign + [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($__text)))";
    }

    private static Process Start()
    {
        var startInfo = new ProcessStartInfo("pwsh")
        {
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };
        foreach (var argument in new[] { "-NoLogo", "-NoProfile", "-NonInteractive" })
        {
            startInfo.ArgumentList.Add(argument);
        }

        if (OperatingSystem.IsWindows())
        {
            startInfo.ArgumentList.Add("-ExecutionPolicy");
            startInfo.ArgumentList.Add("RemoteSigned");
        }

        startInfo.ArgumentList.Add("-Command");
        startInfo.ArgumentList.Add("-");
        var process = Process.Start(startInfo) ?? throw new InvalidOperationException("pwsh did not start.");
        process.ErrorDataReceived += static (_, _) => { }; // Read it, or a full pipe would stop pwsh.
        process.BeginErrorReadLine();
        return process;
    }

    private void Stop()
    {
        var process = _process;
        _process = null;
        if (process is null)
        {
            return;
        }

        try { process.Kill(entireProcessTree: true); }
        catch (Exception ex) when (ex is InvalidOperationException or System.ComponentModel.Win32Exception or AggregateException) { }
        process.Dispose();
    }
}
