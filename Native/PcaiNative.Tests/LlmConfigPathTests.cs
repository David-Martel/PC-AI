using System;
using System.IO;
using Xunit;

namespace PcaiNative.Tests;

public class LlmConfigPathTests
{
    // Protects settings that a user keeps out of the repository. Detects a private file that is ignored, and a wrong
    // default without one. Needs a temporary folder. Breadcrumb: LlmConfigPath.In.
    [Fact]
    public void PrivateSettingsWinOverPublicDefaults()
    {
        var root = Directory.CreateTempSubdirectory("pcai-llm-config-").FullName;
        try
        {
            var config = Directory.CreateDirectory(Path.Combine(root, "Config")).FullName;
            var defaults = Path.Combine(config, "llm-config.json");
            var own = Path.Combine(config, "llm-config.local.json");
            Assert.Equal(defaults, LlmConfigPath.In(root));
            File.WriteAllText(defaults, "{}");
            Assert.Equal(defaults, LlmConfigPath.In(root));
            File.WriteAllText(own, "{}");
            Assert.Equal(own, LlmConfigPath.In(root));
            Assert.Equal(own, LlmConfigPath.ForWriting(root));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }
}
