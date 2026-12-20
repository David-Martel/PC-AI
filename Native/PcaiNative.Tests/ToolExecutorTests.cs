using System.Text.Json;
using System.Text.Json.Nodes;

namespace PcaiNative.Tests;

public sealed class ToolExecutorTests : IDisposable
{
    private readonly string _tempRepoRoot;
    private readonly string _configDir;
    private readonly string _toolsDir;
    private readonly string _toolsPath;

    public ToolExecutorTests()
    {
        _tempRepoRoot = Path.Combine(Path.GetTempPath(), "pcai-tool-executor-tests-" + Guid.NewGuid().ToString("N"));
        _configDir = Path.Combine(_tempRepoRoot, "Config");
        _toolsDir = Path.Combine(_tempRepoRoot, "Tools");
        Directory.CreateDirectory(_configDir);
        Directory.CreateDirectory(_toolsDir);
        _toolsPath = Path.Combine(_configDir, "pcai-tools.json");

        var fixtureScript = "[pscustomobject]@{ defaultOnly = $true; devices = @([pscustomobject]@{ name = 'USB'; error = $null }) }";
        File.WriteAllText(Path.Combine(_toolsDir, "Get-PcaiMachineCapabilities.ps1"), fixtureScript);
        File.WriteAllText(Path.Combine(_toolsDir, "Test-PcaiMediaToolchain.ps1"), fixtureScript);
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_tempRepoRoot))
            {
                Directory.Delete(_tempRepoRoot, recursive: true);
            }
        }
        catch
        {
            // Best-effort temp cleanup
        }
    }

    [Theory]
    [InlineData("", true)]
    [InlineData("   ", true)]
    [InlineData("{\"error\":\"boom\"}", true)]
    [InlineData("{\"error\":[\"bad\"]}", true)]
    [InlineData("{\"error\":{\"code\":5}}", true)]
    [InlineData("{\"error\":null}", false)]
    [InlineData("{\"error\":\"\"}", false)]
    [InlineData("{\"error\":false}", false)]
    [InlineData("{\"error\":[]}", false)]
    [InlineData("{\"devices\":[{\"name\":\"USB\",\"error\":null}],\"status\":\"ok\"}", false)]
    [InlineData("{\"devices\":[{\"error\":\"Code 43\"}]}", false)]
    [InlineData("{\"error\": \"C:\\bad\\path\"}", true)]
    [InlineData("plain text ok", false)]
    public void IsErrorPayload_ParsesRootErrorProperly(string payload, bool expected)
    {
        Assert.Equal(expected, ToolExecutor.IsErrorPayload(payload));
    }

    [Theory]
    [InlineData("pcai_get_machine_capabilities", "Tools/Get-PcaiMachineCapabilities.ps1")]
    [InlineData("pcai_test_media_toolchain", "Tools/Test-PcaiMediaToolchain.ps1")]
    public void TryValidateAllowlistedScript_AcceptsAllowlistedReadOnlyScripts(string toolName, string relativePath)
    {
        var mapping = JsonNode.Parse($"{{\"script\":\"{relativePath}\",\"params\":{{}}}}")!;
        using var argsDoc = JsonDocument.Parse("{}");

        var ok = ToolExecutor.TryValidateAllowlistedScript(
            toolName,
            mapping,
            argsDoc.RootElement,
            _toolsPath,
            out var resolved,
            out var error);

        Assert.True(ok, error);
        Assert.Equal(Path.GetFullPath(Path.Combine(_tempRepoRoot, relativePath)), resolved);
    }

    [Fact]
    public void TryValidateAllowlistedScript_RejectsTraversalNonAllowlistedArgsParamsAndCmdletFallback()
    {
        using var emptyArgs = JsonDocument.Parse("{}");
        using var nonEmptyArgs = JsonDocument.Parse("{\"OutputPath\":\"out.json\"}");

        // Path traversal
        var traversal = JsonNode.Parse("{\"script\":\"Tools/../Tools/Get-PcaiMachineCapabilities.ps1\",\"params\":{}}")!;
        Assert.False(ToolExecutor.TryValidateAllowlistedScript("pcai_get_machine_capabilities", traversal, emptyArgs.RootElement, _toolsPath, out _, out _));

        // Wrong script for allowlisted tool
        var wrong = JsonNode.Parse("{\"script\":\"Tools/Test-PcaiMediaToolchain.ps1\",\"params\":{}}")!;
        Assert.False(ToolExecutor.TryValidateAllowlistedScript("pcai_get_machine_capabilities", wrong, emptyArgs.RootElement, _toolsPath, out _, out _));

        // Non-allowlisted tool name
        var unknown = JsonNode.Parse("{\"script\":\"Tools/Get-PcaiMachineCapabilities.ps1\",\"params\":{}}")!;
        Assert.False(ToolExecutor.TryValidateAllowlistedScript("arbitrary_script", unknown, emptyArgs.RootElement, _toolsPath, out _, out _));

        // Caller arguments
        var valid = JsonNode.Parse("{\"script\":\"Tools/Get-PcaiMachineCapabilities.ps1\",\"params\":{}}")!;
        Assert.False(ToolExecutor.TryValidateAllowlistedScript("pcai_get_machine_capabilities", valid, nonEmptyArgs.RootElement, _toolsPath, out _, out _));

        // Non-empty configured params
        var configured = JsonNode.Parse("{\"script\":\"Tools/Get-PcaiMachineCapabilities.ps1\",\"params\":{\"OutputPath\":\"x.json\"}}")!;
        Assert.False(ToolExecutor.TryValidateAllowlistedScript("pcai_get_machine_capabilities", configured, emptyArgs.RootElement, _toolsPath, out _, out _));

        // Combined cmdlet + script fallback
        var combined = JsonNode.Parse("{\"script\":\"Tools/Get-PcaiMachineCapabilities.ps1\",\"cmdlet\":\"Get-Date\",\"params\":{}}")!;
        Assert.False(ToolExecutor.TryValidateAllowlistedScript("pcai_get_machine_capabilities", combined, emptyArgs.RootElement, _toolsPath, out _, out _));

        // Missing file
        var missingRootToolsPath = Path.Combine(_tempRepoRoot, "Missing", "Config", "pcai-tools.json");
        Assert.False(ToolExecutor.TryValidateAllowlistedScript("pcai_get_machine_capabilities", valid, emptyArgs.RootElement, missingRootToolsPath, out _, out _));
    }

    [Fact]
    public async Task ExecuteToolAsync_RunsAllowlistedFixtureScriptAndRejectsDuplicates()
    {
        var configJson = """
        {
          "tools": [
            {
              "type": "function",
              "function": { "name": "pcai_get_machine_capabilities", "description": "test", "parameters": { "type": "object", "properties": {}, "additionalProperties": false } },
              "pcai_mapping": { "script": "Tools/Get-PcaiMachineCapabilities.ps1", "params": {} }
            }
          ]
        }
        """;
        File.WriteAllText(_toolsPath, configJson);
        using var emptyArgs = JsonDocument.Parse("{}");

        var executor = new ToolExecutor(_toolsPath);
        var envelopeJson = await executor.ExecuteToolAsync("pcai_get_machine_capabilities", emptyArgs.RootElement);
        using var envelope = JsonDocument.Parse(envelopeJson);
        Assert.True(envelope.RootElement.GetProperty("success").GetBoolean(), envelopeJson);
        Assert.True(envelope.RootElement.GetProperty("result").GetProperty("defaultOnly").GetBoolean(), envelopeJson);

        // Duplicate definitions must be rejected
        var dupJson = """
        {
          "tools": [
            {
              "type": "function",
              "function": { "name": "pcai_get_machine_capabilities", "description": "a", "parameters": { "type": "object", "properties": {} } },
              "pcai_mapping": { "script": "Tools/Get-PcaiMachineCapabilities.ps1", "params": {} }
            },
            {
              "type": "function",
              "function": { "name": "pcai_get_machine_capabilities", "description": "b", "parameters": { "type": "object", "properties": {} } },
              "pcai_mapping": { "script": "Tools/Get-PcaiMachineCapabilities.ps1", "params": {} }
            }
          ]
        }
        """;
        File.WriteAllText(_toolsPath, dupJson);
        var dupExecutor = new ToolExecutor(_toolsPath);
        var dupEnvelopeJson = await dupExecutor.ExecuteToolAsync("pcai_get_machine_capabilities", emptyArgs.RootElement);
        using var dupEnvelope = JsonDocument.Parse(dupEnvelopeJson);
        Assert.False(dupEnvelope.RootElement.GetProperty("success").GetBoolean(), dupEnvelopeJson);
        Assert.Contains("unique", dupEnvelope.RootElement.GetProperty("error").GetString() ?? string.Empty, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void FormatErrorJson_EscapesWindowsPathsQuotesAndNewlines()
    {
        const string message = "Failed at C:\\Temp\\\"quoted\"\nline2";
        var json = PowerShellHost.FormatErrorJson(message);

        using var doc = JsonDocument.Parse(json);
        Assert.Equal(message, doc.RootElement.GetProperty("error").GetString());
        Assert.True(ToolExecutor.IsErrorPayload(json));
    }

    [Fact]
    public async Task PowerShellHost_WriteErrorWithWindowsPathAndQuotes_ReturnsValidErrorJson()
    {
        using var host = new PowerShellHost();
        var output = await host.ExecuteAsync("throw 'Failed at C:\\Temp\\\"quoted\"'");

        using var doc = JsonDocument.Parse(output);
        var err = doc.RootElement.GetProperty("error").GetString();
        Assert.False(string.IsNullOrWhiteSpace(err));
        Assert.Contains("C:\\Temp\\", err, StringComparison.Ordinal);
        Assert.Contains("\"quoted\"", err, StringComparison.Ordinal);
        Assert.True(ToolExecutor.IsErrorPayload(output));
    }
}
