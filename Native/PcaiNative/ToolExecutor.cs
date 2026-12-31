using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace PcaiNative;

/// <summary>
/// Executes PC-AI tools defined in pcai-tools.json.
/// Handles mapping from LLM function calls to PowerShell cmdlets or native modules.
/// Includes safety interlocks for destructive actions.
/// </summary>
public sealed class ToolExecutor
{
    private const int DefaultTimeoutMs = 30000;
    private const int DefaultMaxOutputChars = 20000;
    private const int DefaultRetryCount = 1;
    private const int DefaultRetryDelayMs = 500;

    private static readonly JsonSerializerOptions CompactJsonOptions = new() { WriteIndented = false };

    private static readonly Dictionary<string, string> AllowlistedFleetScripts = new(StringComparer.Ordinal)
    {
        ["pcai_get_machine_capabilities"] = "Tools/Get-PcaiMachineCapabilities.ps1",
        ["pcai_test_media_toolchain"] = "Tools/Test-PcaiMediaToolchain.ps1"
    };

    private readonly string _toolsPath;
    private readonly JsonNode? _toolsConfig;
    private readonly PowerShellHost? _psHost;
    private readonly SafetyInterlock? _interlock;

    public JsonNode? Tools => _toolsConfig?["tools"];

    public ToolExecutor(string toolsPath, PowerShellHost? psHost = null, SafetyInterlock? interlock = null)
    {
        _toolsPath = toolsPath;
        _psHost = psHost;
        _interlock = interlock;

        if (File.Exists(toolsPath))
        {
            try
            {
                var json = File.ReadAllText(toolsPath);
                _toolsConfig = JsonNode.Parse(json);
            }
            catch
            {
                // Soft failure - caller handles null config
            }
        }
    }

    /// <summary>
    /// True when every definition of the tool carries "read_only": true. A missing mark, false or a text value is not enough.
    /// </summary>
    private static bool IsReadOnly(JsonArray tools, string name) =>
        tools.Where(t => t?["function"]?["name"]?.ToString() == name)
            .All(t => t?["read_only"] is JsonValue mark && mark.TryGetValue<bool>(out var readOnly) && readOnly);

    /// <summary>
    /// Executes a tool call by name and arguments.
    /// </summary>
    public async Task<string> ExecuteToolAsync(string name, JsonElement arguments)
    {
        if (_toolsConfig?["tools"] is not JsonArray tools)
        {
            return BuildEnvelope(name, ToolExecutionResult.Fail("Tools configuration not loaded or invalid."));
        }

        var toolDef = tools.FirstOrDefault(t => t?["function"]?["name"]?.ToString() == name);
        if (toolDef == null)
        {
            return BuildEnvelope(name, ToolExecutionResult.Fail($"Unknown tool: {name}"));
        }

        var mapping = toolDef["pcai_mapping"];
        if (mapping == null)
        {
            return BuildEnvelope(name, ToolExecutionResult.Fail($"No mapping found for tool: {name}"));
        }

        var limits = GetToolLimits(toolDef);

        // A model picks the tool, so only "read_only": true runs without the user. Invoke-ToolByName (PC-AI.LLM) and
        // Tools/Invoke-PcaiMappedTool.ps1 apply the same rule. Without someone to ask, the call is only proposed.
        if (!IsReadOnly(tools, name))
        {
            var proposal = arguments.ValueKind == JsonValueKind.Undefined ? "{}" : arguments.GetRawText();
            if (_interlock == null)
            {
                return BuildEnvelope(name, ToolExecutionResult.Fail(
                    $"NOT RUN: '{name}' is not marked read-only in the tool catalog. Tell the user what you propose and why; only the user can run it. Proposed arguments: {proposal}"));
            }

            var description = toolDef["function"]?["description"]?.ToString() ?? "No description available.";
            if (!await _interlock.VerifyActionAsync(name, $"{description} Arguments: {proposal}", needsConfirmation: true))
            {
                return BuildEnvelope(name, ToolExecutionResult.Fail("NOT RUN: the user did not confirm this tool call."));
            }
        }

        // Fixed read-only diagnostic script tools (matches LLM-Helpers.ps1 allowlist).
        if (AllowlistedFleetScripts.ContainsKey(name) || mapping["script"] != null)
        {
            var matchingCount = tools.Count(t => t?["function"]?["name"]?.ToString() == name);
            if (matchingCount != 1)
            {
                return BuildEnvelope(name, ToolExecutionResult.Fail("Script tool mapping must be unique."));
            }

            if (!TryValidateAllowlistedScript(name, mapping, arguments, _toolsPath, out var scriptPath, out var scriptError))
            {
                return BuildEnvelope(name, ToolExecutionResult.Fail(scriptError));
            }

            var scriptCommand = BuildAllowlistedScriptCommand(scriptPath);
            var scriptResult = _psHost != null
                ? await RunRawHostCommandAsync(scriptCommand, limits)
                : await RunRawPowerShellCommandAsync(scriptCommand, limits);
            return BuildEnvelope(name, scriptResult, limits);
        }

        // Special handling for native-first tools to avoid PS overhead
        if (name == "pcai_get_usb_diagnostics" || name == "pcai_get_usb_list")
        {
            var native = PcaiCore.GetUsbDeepDiagnostics();
            return BuildEnvelope(name, native != null
                ? ToolExecutionResult.Ok(native, exitCode: 0, durationMs: 0)
                : ToolExecutionResult.Fail("Native USB diagnostics failed."));
        }
        if (name == "pcai_get_network_info")
        {
            var native = PcaiCore.GetNetworkThroughput();
            return BuildEnvelope(name, native != null
                ? ToolExecutionResult.Ok(native, exitCode: 0, durationMs: 0)
                : ToolExecutionResult.Fail("Native network diagnostics failed."));
        }

        // Standard PowerShell mapping
        var cmdlet = mapping["cmdlet"]?.ToString();
        var module = mapping["module"]?.ToString();

        if (string.IsNullOrEmpty(cmdlet))
        {
            return BuildEnvelope(name, ToolExecutionResult.Fail($"No cmdlet mapped for tool: {name}"));
        }

        var lastResult = ToolExecutionResult.Fail("Tool execution failed.");
        for (var attempt = 0; attempt <= limits.RetryCount; attempt++)
        {
            lastResult = _psHost != null
                ? await RunHostCommandAsync(cmdlet, module, mapping["params"], arguments, limits)
                : await RunPowerShellCommandAsync(cmdlet, module, mapping["params"], arguments, limits);

            if (lastResult.Success)
            {
                return BuildEnvelope(name, lastResult, limits);
            }

            if (!IsRetryable(lastResult.Error))
            {
                break;
            }

            if (attempt < limits.RetryCount)
            {
                await Task.Delay(limits.RetryDelayMs);
            }
        }

        return BuildEnvelope(name, lastResult, limits);
    }

    private async Task<ToolExecutionResult> RunHostCommandAsync(string cmdlet, string? module, JsonNode? paramMappings, JsonElement arguments, ToolExecutionLimits limits)
    {
        if (!IsSafeCommandToken(cmdlet))
        {
            return ToolExecutionResult.Fail($"Unsafe cmdlet token: {cmdlet}");
        }

        var sb = new StringBuilder();
        if (!string.IsNullOrEmpty(module))
        {
            sb.Append($"Import-Module '{EscapeSingleQuotedLiteral(module)}' -ErrorAction SilentlyContinue; ");
        }

        sb.Append(cmdlet);
        AppendParameters(sb, paramMappings, arguments);
        sb.Append(" | ConvertTo-Json -Depth 6 -Compress");

        var sw = Stopwatch.StartNew();
        var output = await _psHost!.ExecuteAsync(sb.ToString(), TimeSpan.FromMilliseconds(limits.TimeoutMs));
        sw.Stop();

        if (IsErrorPayload(output))
        {
            return ToolExecutionResult.Fail(output, exitCode: 1, durationMs: sw.ElapsedMilliseconds);
        }

        return ToolExecutionResult.Ok(output, exitCode: 0, durationMs: sw.ElapsedMilliseconds);
    }

    private void AppendParameters(StringBuilder sb, JsonNode? paramMappings, JsonElement arguments)
    {
        if (paramMappings is JsonObject pm)
        {
            foreach (var kvp in pm)
            {
                var pName = kvp.Key;
                if (!IsSafeParameterName(pName))
                {
                    continue;
                }

                var pValue = kvp.Value?.ToString();

                if (pValue != null && pValue.StartsWith("$"))
                {
                    var argName = pValue.TrimStart('$');
                    if (arguments.TryGetProperty(argName, out var argValue))
                    {
                        var valStr = argValue.ValueKind == JsonValueKind.String
                            ? argValue.GetString()
                            : argValue.GetRawText();

                        sb.Append($" -{pName} '{EscapeSingleQuotedLiteral(valStr ?? string.Empty)}'");
                    }
                }
                else if (pValue != null)
                {
                    sb.Append($" -{pName} '{EscapeSingleQuotedLiteral(pValue)}'");
                }
            }
        }
    }

    private async Task<ToolExecutionResult> RunPowerShellCommandAsync(string cmdlet, string? module, JsonNode? paramMappings, JsonElement arguments, ToolExecutionLimits limits)
    {
        if (!IsSafeCommandToken(cmdlet))
        {
            return ToolExecutionResult.Fail($"Unsafe cmdlet token: {cmdlet}");
        }

        var sb = new StringBuilder();
        if (!string.IsNullOrEmpty(module))
        {
            sb.Append($"Import-Module '{EscapeSingleQuotedLiteral(module)}' -ErrorAction SilentlyContinue; ");
        }

        sb.Append(cmdlet);
        AppendParameters(sb, paramMappings, arguments);

        // Add redirection to ensure clean JSON output
        sb.Append(" | ConvertTo-Json -Depth 6 -Compress");

        var sw = Stopwatch.StartNew();
        try
        {
            var encodedCommand = Convert.ToBase64String(Encoding.Unicode.GetBytes(sb.ToString()));
            var startInfo = new ProcessStartInfo
            {
                FileName = "pwsh",
                Arguments = $"-NoProfile -NonInteractive -EncodedCommand {encodedCommand}",
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };

            using var process = Process.Start(startInfo);
            if (process == null)
            {
                return ToolExecutionResult.Fail("Failed to start PowerShell.", exitCode: 1, durationMs: sw.ElapsedMilliseconds);
            }

            var outputTask = process.StandardOutput.ReadToEndAsync();
            var errorTask = process.StandardError.ReadToEndAsync();
            var waitTask = process.WaitForExitAsync();

            var completed = await Task.WhenAny(waitTask, Task.Delay(limits.TimeoutMs));
            if (completed != waitTask)
            {
                try { process.Kill(entireProcessTree: true); } catch { }
                return ToolExecutionResult.Fail("PowerShell execution timed out.", exitCode: 124, durationMs: sw.ElapsedMilliseconds, timedOut: true);
            }

            var output = await outputTask;
            var error = await errorTask;

            if (process.ExitCode != 0 && string.IsNullOrWhiteSpace(output))
            {
                return ToolExecutionResult.Fail($"PowerShell exited with code {process.ExitCode}: {error}", exitCode: process.ExitCode, durationMs: sw.ElapsedMilliseconds);
            }

            return ToolExecutionResult.Ok(string.IsNullOrWhiteSpace(output) ? "{}" : output, process.ExitCode, sw.ElapsedMilliseconds);
        }
        catch (Exception ex)
        {
            return ToolExecutionResult.Fail($"Execution failed: {ex.Message}", exitCode: 1, durationMs: sw.ElapsedMilliseconds);
        }
    }

    internal static bool TryValidateAllowlistedScript(
        string toolName,
        JsonNode mapping,
        JsonElement arguments,
        string toolsPath,
        out string resolvedScriptPath,
        out string error)
    {
        resolvedScriptPath = string.Empty;
        error = string.Empty;

        if (!AllowlistedFleetScripts.TryGetValue(toolName, out var expectedRelativePath))
        {
            error = "Script tool name is not allowlisted.";
            return false;
        }

        if (mapping is not JsonObject mappingObj)
        {
            error = "Script tool mapping must be an object.";
            return false;
        }

        foreach (var kvp in mappingObj)
        {
            if (kvp.Key is not ("script" or "params"))
            {
                error = "Script mappings accept only a fixed script path and empty params.";
                return false;
            }
        }

        var scriptNode = mappingObj["script"];
        if (scriptNode is not JsonValue scriptVal || !scriptVal.TryGetValue<string>(out var relativeScript)
            || !string.Equals(relativeScript, expectedRelativePath, StringComparison.Ordinal))
        {
            error = "Script path does not match the fixed read-only allowlist.";
            return false;
        }

        if (arguments.ValueKind != JsonValueKind.Undefined && arguments.ValueKind != JsonValueKind.Null)
        {
            if (arguments.ValueKind != JsonValueKind.Object || arguments.EnumerateObject().Any())
            {
                error = "Fleet script tools accept no arguments.";
                return false;
            }
        }

        if (mappingObj.TryGetPropertyValue("params", out var paramsNode) && paramsNode != null)
        {
            if (paramsNode is not JsonObject paramsObj)
            {
                error = "Script params must be an empty object.";
                return false;
            }
            if (paramsObj.Count != 0)
            {
                error = "Fleet script tools accept no configured parameters.";
                return false;
            }
        }

        if (string.IsNullOrWhiteSpace(toolsPath))
        {
            error = "Repository root is unavailable for script tool resolution.";
            return false;
        }

        var fullToolsPath = Path.GetFullPath(toolsPath);
        var configDir = Path.GetDirectoryName(fullToolsPath);
        var repoRoot = configDir != null ? Path.GetDirectoryName(configDir) : null;
        if (string.IsNullOrEmpty(repoRoot))
        {
            error = "Repository root is unavailable for script tool resolution.";
            return false;
        }

        var normalizedRoot = Path.GetFullPath(repoRoot)
            .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        var fullScriptPath = Path.GetFullPath(Path.Combine(normalizedRoot, relativeScript));
        if (!fullScriptPath.StartsWith(normalizedRoot + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
        {
            error = "Script resolution escaped the repository root.";
            return false;
        }

        if (!File.Exists(fullScriptPath))
        {
            error = "Allowlisted diagnostic script is unavailable in this repository.";
            return false;
        }

        var scriptDir = Path.GetDirectoryName(fullScriptPath);
        if (scriptDir != null && (File.GetAttributes(scriptDir) & FileAttributes.ReparsePoint) != 0)
        {
            error = "Allowlisted diagnostic paths must not be redirected through reparse points.";
            return false;
        }
        if ((File.GetAttributes(fullScriptPath) & FileAttributes.ReparsePoint) != 0)
        {
            error = "Allowlisted diagnostic paths must not be redirected through reparse points.";
            return false;
        }

        resolvedScriptPath = fullScriptPath;
        return true;
    }

    internal static string BuildAllowlistedScriptCommand(string resolvedScriptPath)
    {
        var escaped = EscapeSingleQuotedLiteral(resolvedScriptPath);
        return $"& {{ $PSDefaultParameterValues = @{{}}; & '{escaped}' }} | Microsoft.PowerShell.Utility\\ConvertTo-Json -Depth 12 -Compress";
    }

    private async Task<ToolExecutionResult> RunRawHostCommandAsync(string command, ToolExecutionLimits limits)
    {
        var sw = Stopwatch.StartNew();
        var output = await _psHost!.ExecuteAsync(command, TimeSpan.FromMilliseconds(limits.TimeoutMs));
        sw.Stop();

        if (IsErrorPayload(output))
        {
            return ToolExecutionResult.Fail(output, exitCode: 1, durationMs: sw.ElapsedMilliseconds);
        }

        return ToolExecutionResult.Ok(output, exitCode: 0, durationMs: sw.ElapsedMilliseconds);
    }

    private async Task<ToolExecutionResult> RunRawPowerShellCommandAsync(string command, ToolExecutionLimits limits)
    {
        var sw = Stopwatch.StartNew();
        try
        {
            var encodedCommand = Convert.ToBase64String(Encoding.Unicode.GetBytes(command));
            var startInfo = new ProcessStartInfo
            {
                FileName = "pwsh",
                Arguments = $"-NoProfile -NonInteractive -EncodedCommand {encodedCommand}",
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };

            using var process = Process.Start(startInfo);
            if (process == null)
            {
                return ToolExecutionResult.Fail("Failed to start PowerShell.", exitCode: 1, durationMs: sw.ElapsedMilliseconds);
            }

            var outputTask = process.StandardOutput.ReadToEndAsync();
            var errorTask = process.StandardError.ReadToEndAsync();
            var waitTask = process.WaitForExitAsync();

            var completed = await Task.WhenAny(waitTask, Task.Delay(limits.TimeoutMs));
            if (completed != waitTask)
            {
                try { process.Kill(entireProcessTree: true); } catch { }
                return ToolExecutionResult.Fail("PowerShell execution timed out.", exitCode: 124, durationMs: sw.ElapsedMilliseconds, timedOut: true);
            }

            var output = await outputTask;
            var error = await errorTask;

            if (process.ExitCode != 0 && string.IsNullOrWhiteSpace(output))
            {
                return ToolExecutionResult.Fail($"PowerShell exited with code {process.ExitCode}: {error}", exitCode: process.ExitCode, durationMs: sw.ElapsedMilliseconds);
            }

            return ToolExecutionResult.Ok(string.IsNullOrWhiteSpace(output) ? "{}" : output, process.ExitCode, sw.ElapsedMilliseconds);
        }
        catch (Exception ex)
        {
            return ToolExecutionResult.Fail($"Execution failed: {ex.Message}", exitCode: 1, durationMs: sw.ElapsedMilliseconds);
        }
    }

    internal static bool IsErrorPayload(string payload)
    {
        if (string.IsNullOrWhiteSpace(payload))
        {
            return true;
        }

        try
        {
            using var doc = JsonDocument.Parse(payload);
            if (doc.RootElement.ValueKind != JsonValueKind.Object)
            {
                return false;
            }

            if (!doc.RootElement.TryGetProperty("error", out var errorProp))
            {
                return false;
            }

            return errorProp.ValueKind switch
            {
                JsonValueKind.Null or JsonValueKind.Undefined or JsonValueKind.False => false,
                JsonValueKind.String => !string.IsNullOrWhiteSpace(errorProp.GetString()),
                JsonValueKind.Array => errorProp.GetArrayLength() > 0,
                _ => true
            };
        }
        catch (JsonException)
        {
            return payload.TrimStart().StartsWith("{\"error\"", StringComparison.OrdinalIgnoreCase);
        }
    }

    private static bool IsRetryable(string? error)
    {
        if (string.IsNullOrWhiteSpace(error))
        {
            return false;
        }

        if (error.Contains("User rejected", StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        if (error.Contains("Unknown tool", StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        return true;
    }

    private static ToolExecutionLimits GetToolLimits(JsonNode? toolDef)
    {
        var limitsNode = toolDef?["pcai_limits"] ?? toolDef?["limits"];
        var timeoutMs = limitsNode?["timeout_ms"]?.GetValue<int>() ?? DefaultTimeoutMs;
        var maxOutput = limitsNode?["max_output_chars"]?.GetValue<int>() ?? DefaultMaxOutputChars;
        var retries = limitsNode?["retries"]?.GetValue<int>() ?? DefaultRetryCount;
        var retryDelay = limitsNode?["retry_delay_ms"]?.GetValue<int>() ?? DefaultRetryDelayMs;
        return new ToolExecutionLimits(timeoutMs, maxOutput, retries, retryDelay);
    }

    private static string BuildEnvelope(string toolName, ToolExecutionResult result, ToolExecutionLimits? limits = null)
    {
        var output = result.Output ?? string.Empty;
        var warnings = new JsonArray();

        if (limits.HasValue && output.Length > limits.Value.MaxOutputChars)
        {
            output = output[..limits.Value.MaxOutputChars];
            warnings.Add("output_truncated");
        }

        JsonNode? parsed = null;
        try
        {
            parsed = JsonNode.Parse(output);
        }
        catch
        {
            parsed = output;
        }

        var envelope = new JsonObject
        {
            ["tool"] = toolName,
            ["success"] = result.Success,
            ["exit_code"] = result.ExitCode,
            ["duration_ms"] = result.DurationMs,
            ["warnings"] = warnings,
            ["error"] = result.Success ? null : result.Error,
            ["result"] = parsed
        };

        if (result.TimedOut)
        {
            envelope["timed_out"] = true;
        }

        return envelope.ToJsonString(CompactJsonOptions);
    }

    private static string EscapeSingleQuotedLiteral(string value)
    {
        return value.Replace("'", "''");
    }

    private static bool IsSafeCommandToken(string value)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            return false;
        }

        foreach (var ch in value)
        {
            if (!(char.IsLetterOrDigit(ch) || ch == '-' || ch == '_' || ch == '.'))
            {
                return false;
            }
        }

        return true;
    }

    private static bool IsSafeParameterName(string value)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            return false;
        }

        foreach (var ch in value)
        {
            if (!(char.IsLetterOrDigit(ch) || ch == '_'))
            {
                return false;
            }
        }

        return true;
    }

    private readonly record struct ToolExecutionLimits(int TimeoutMs, int MaxOutputChars, int RetryCount, int RetryDelayMs);

    private readonly record struct ToolExecutionResult(string? Output, bool Success, int ExitCode, string? Error, bool TimedOut, long DurationMs)
    {
        public static ToolExecutionResult Ok(string output, int exitCode, long durationMs) =>
            new(output, true, exitCode, null, false, durationMs);

        public static ToolExecutionResult Fail(string error, int exitCode = 1, long durationMs = 0, bool timedOut = false) =>
            new(null, false, exitCode, error, timedOut, durationMs);
    }
}
