namespace PcaiChatTui.Tests;

/// <summary>
/// Why: a copy installed outside the checkout found neither its settings nor the tool catalog. The catalog decides which
/// tools run without asking, so where it comes from matters.
/// </summary>
public sealed class PathResolverTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "pcai-path-tests-" + Guid.NewGuid().ToString("N"));

    public void Dispose() => Directory.Delete(_root, recursive: true);

    private string Folder(string path) => Directory.CreateDirectory(Path.Combine(_root, path)).FullName;

    [Fact]
    public void FindProjectRoot_InsideACheckout_PrefersThatCheckout()
    {
        Folder("checkout/Config");
        Folder("other/Config");
        var bin = Folder("checkout/bin/app");

        Assert.Equal(Path.Combine(_root, "checkout"), PathResolver.FindProjectRoot(bin, Path.Combine(_root, "other")));
    }

    [Fact]
    public void FindProjectRoot_InstalledCopy_UsesTheConfiguredRoot()
    {
        Folder("checkout/Config");
        var bin = Folder("installed");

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
