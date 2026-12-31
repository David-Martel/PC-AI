namespace PcaiChatTui.Tests;

/// <summary>
/// Why: a copy installed outside the checkout found neither its settings nor the tool catalog. The catalog decides which
/// tools run without asking, so where it comes from matters.
/// </summary>
public sealed class PathResolverTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "pcai-path-tests-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    private string Folder(string path) => Directory.CreateDirectory(Path.Combine(_root, path)).FullName;

    private void Project(string path) => File.WriteAllText(Path.Combine(Folder(path + "/Config"), "pcai-tools.json"), "{}");

    [Fact]
    public void FindProjectRoot_InsideACheckout_PrefersThatCheckout()
    {
        Project("checkout");
        Project("other");
        var bin = Folder("checkout/bin/app");

        Assert.Equal(Path.Combine(_root, "checkout"), PathResolver.FindProjectRoot(bin, Path.Combine(_root, "other")));
    }

    [Fact]
    public void FindProjectRoot_InstalledCopy_UsesTheConfiguredRoot()
    {
        Project("checkout");
        var bin = Folder("installed");

        Assert.Equal(Path.Combine(_root, "checkout"), PathResolver.FindProjectRoot(bin, Path.Combine(_root, "checkout")));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("Config/pcai-tools.json")]
    public void ResolveToolsPath_RelativeSetting_IsNeverTakenFromTheCurrentFolder(string? configured)
    {
        var resolved = PathResolver.ResolveToolsPath(configured);

        Assert.True(Path.IsPathFullyQualified(resolved), resolved);
        Assert.Equal(PathResolver.ResolvePath("Config/pcai-tools.json"), resolved);
        Assert.Equal(Path.Combine(_root, "own.json"), PathResolver.ResolveToolsPath(Path.Combine(_root, "own.json")));
    }

    [Fact]
    public void FindProjectRoot_ForeignConfigFolderAbove_IsNotTheProject()
    {
        Folder("Config");
        Project("checkout");
        var bin = Folder("installed/bin");

        Assert.Equal(Path.Combine(_root, "checkout"), PathResolver.FindProjectRoot(bin, Path.Combine(_root, "checkout")));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("missing")]
    public void FindProjectRoot_NoUsableRoot_StaysInItsOwnFolder(string? configured)
    {
        var bin = Folder("installed");

        Assert.Equal(bin, PathResolver.FindProjectRoot(bin, configured is null ? null : Path.Combine(_root, configured)));
    }
}
