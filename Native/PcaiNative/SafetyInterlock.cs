namespace PcaiNative;

/// <summary>
/// Asks the user before a tool runs that the catalog does not mark read-only.
/// </summary>
public sealed class SafetyInterlock
{
    /// <summary>
    /// Delegate for requesting user confirmation.
    /// Returns true if the user approves the action.
    /// </summary>
    public delegate Task<bool> ConfirmationHandler(string toolName, string description);

    private readonly ConfirmationHandler _handler;

    public SafetyInterlock(ConfirmationHandler handler)
    {
        _handler = handler;
    }

    /// <summary>
    /// Verifies if a tool call is safe to proceed.
    /// </summary>
    public async Task<bool> VerifyActionAsync(string toolName, string description, bool needsConfirmation)
    {
        if (!needsConfirmation) return true;

        // Otherwise, request confirmation
        return await _handler(toolName, description);
    }

    /// <summary>
    /// Default TUI confirmation handler that uses Console.ReadLine.
    /// </summary>
    public static async Task<bool> ConsoleConfirmationHandler(string toolName, string description)
    {
        Console.Beep(); // Audio alert for safety prompt
        Console.ForegroundColor = ConsoleColor.Yellow;
        Console.WriteLine("\n[SAFETY INTERLOCK]");
        Console.WriteLine($"The agent wants to execute: {toolName}");
        Console.WriteLine($"Description: {description}");
        Console.Write("Are you sure you want to proceed? (y/n): ");
        Console.ResetColor();

        var input = Console.ReadLine()?.Trim().ToLowerInvariant();
        return input == "y" || input == "yes";
    }
}
