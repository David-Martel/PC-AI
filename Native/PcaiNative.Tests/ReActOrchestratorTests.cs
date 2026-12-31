using System.Net;
using System.Text;
using System.Text.Json;

namespace PcaiNative.Tests;

/// <summary>
/// Why: the chat program could not use a single tool. It crashed when it sent a tool result back to the model, and no test
/// played more than one step. The model here is a fake on a free local port; the tools only create a marker file.
/// </summary>
public sealed class ReActOrchestratorTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "pcai-react-tests-" + Guid.NewGuid().ToString("N"));
    private readonly string _marker;
    private readonly string _toolsPath;

    public ReActOrchestratorTests()
    {
        Directory.CreateDirectory(_dir);
        _marker = Path.Combine(_dir, "marker.txt");
        _toolsPath = Path.Combine(_dir, "tools.json");
        static object Tool(string name, bool readOnly) => new
        {
            type = "function",
            read_only = readOnly,
            function = new { name, description = "fixture", parameters = new { type = "object", properties = new { path = new { type = "string" } } } },
            pcai_mapping = new { cmdlet = "Set-Content", @params = new { Path = "$path", Value = "ran" } }
        };
        File.WriteAllText(_toolsPath, JsonSerializer.Serialize(new { tools = new[] { Tool("fixture_read", true), Tool("fixture_change", false) } }));
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    [Fact]
    public async Task RunAsync_ReadOnlyTool_RunsAndItsResultReachesTheModel()
    {
        var run = await PlayAsync("fixture_read", confirm: false);

        Assert.Empty(run.Errors);
        Assert.Empty(run.Asked);
        Assert.True(File.Exists(_marker), "The read-only tool did not run: " + run.Results.SingleOrDefault());
        Assert.Equal("It is done.", run.Answer);
        Assert.Contains("\"tool_calls\"", run.SecondRequest, StringComparison.Ordinal);
        Assert.Contains("\"role\":\"tool\"", run.SecondRequest, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task RunAsync_StateChangingTool_RunsOnlyWhenThePersonConfirms(bool confirm)
    {
        var run = await PlayAsync("fixture_change", confirm);

        Assert.Empty(run.Errors);
        Assert.Equal(["fixture_change"], run.Asked);
        Assert.Equal(confirm, File.Exists(_marker));
        Assert.Equal(!confirm, run.SecondRequest.Contains("NOT RUN", StringComparison.Ordinal));
    }

    private sealed record Run(List<string> Asked, List<string> Results, List<string> Errors, string? Answer, string SecondRequest);

    private async Task<Run> PlayAsync(string tool, bool confirm)
    {
        var arguments = JsonSerializer.Serialize(new { path = _marker });
        var replies = new Queue<object>(new object[]
        {
            new { role = "assistant", content = "", tool_calls = new[] { new { id = "c1", type = "function", function = new { name = tool, arguments } } } },
            new { role = "assistant", content = "It is done." }
        });
        var requests = new List<string>();
        using var listener = StartListener(out var baseUrl);
        var server = Task.Run(async () =>
        {
            while (replies.Count > 0)
            {
                var context = await listener.GetContextAsync();
                using var reader = new StreamReader(context.Request.InputStream, Encoding.UTF8);
                requests.Add(await reader.ReadToEndAsync());
                var body = JsonSerializer.SerializeToUtf8Bytes(new { choices = new[] { new { message = replies.Dequeue() } } });
                context.Response.ContentType = "application/json";
                await context.Response.OutputStream.WriteAsync(body);
                context.Response.Close();
            }
        });

        List<string> asked = [], results = [], errors = [];
        string? answer = null;
        var interlock = new SafetyInterlock((name, _) => { asked.Add(name); return Task.FromResult(confirm); });
        using var client = new PcaiOpenAiClient(baseUrl);
        using var host = new PowerShellHost();
        var orchestrator = new ReActOrchestrator(client, new ToolExecutor(_toolsPath, host, interlock), "fixture");
        orchestrator.OnToolResult += (_, result) => results.Add(result);
        orchestrator.OnError += errors.Add;
        orchestrator.OnFinalAnswer += text => answer = text;

        await orchestrator.RunAsync("fixture question");
        await server.WaitAsync(TimeSpan.FromSeconds(10));
        return new Run(asked, results, errors, answer, requests[1]);
    }

    private static HttpListener StartListener(out string baseUrl)
    {
        for (var attempt = 0; ; attempt++)
        {
            var listener = new HttpListener();
            baseUrl = $"http://localhost:{Random.Shared.Next(20000, 60000)}";
            listener.Prefixes.Add(baseUrl + "/");
            try { listener.Start(); return listener; }
            catch (HttpListenerException) when (attempt < 20) { listener.Close(); }
        }
    }
}
