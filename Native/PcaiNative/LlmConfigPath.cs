using System.IO;

namespace PcaiNative
{
    /// <summary>
    /// Finds the AI settings of a PC-AI folder. <c>Config/llm-config.local.json</c> holds the user's own settings and
    /// is not tracked. When it exists it is used whole instead of the public defaults in <c>Config/llm-config.json</c>.
    /// Get-PcaiLlmConfigPath applies the same rule in PowerShell.
    /// </summary>
    public static class LlmConfigPath
    {
        /// <summary>The file that applies to <paramref name="projectRoot"/>. It may not exist.</summary>
        public static string In(string projectRoot)
        {
            var config = Path.Combine(projectRoot, "Config");
            var own = Path.Combine(config, "llm-config.local.json");
            return File.Exists(own) ? own : Path.Combine(config, "llm-config.json");
        }

        /// <summary>
        /// The file to save changed settings to, never the public defaults. Save them complete, because the file is
        /// used whole.
        /// </summary>
        public static string ForWriting(string projectRoot) =>
            Path.Combine(projectRoot, "Config", "llm-config.local.json");
    }
}
