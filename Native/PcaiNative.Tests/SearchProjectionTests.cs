using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;

namespace PcaiNative.Tests;

public class SearchProjectionTests
{
    [Fact]
    public void ProjectMatchesHandlesNullAndEmptyResults()
    {
        Assert.Empty(PcaiSearch.ProjectMatches(null));
        Assert.Empty(PcaiSearch.ProjectMatches(new ContentSearchResult()));
    }

    [Fact]
    public void ProjectMatchesTruncatesSkipsNullsAndJoinsContextOnlyWhenRequested()
    {
        var result = new ContentSearchResult
        {
            Matches = new List<ContentMatch>
            {
                null!,
                new ContentMatch
                {
                    Path = "a.ps1",
                    LineNumber = 10,
                    Line = "first",
                    Before = new List<string> { "b1", "b2" },
                    After = new List<string> { "a1" }
                },
                new ContentMatch
                {
                    Path = "b.ps1",
                    LineNumber = 20,
                    Line = "second",
                    Before = new List<string> { "bp" },
                    After = new List<string> { "aa", "ab" }
                },
                new ContentMatch
                {
                    Path = "c.ps1",
                    LineNumber = 30,
                    Line = "third"
                }
            }
        };

        var noContext = PcaiSearch.ProjectMatches(result, maxResults: 2, includeContext: false);
        Assert.Equal(2, noContext.Length);
        Assert.Equal("a.ps1", noContext[0].Path);
        Assert.Equal(10ul, noContext[0].LineNumber);
        Assert.Equal("first", noContext[0].Line);
        Assert.Equal(0, noContext[0].Column);
        Assert.Equal("pcai_native", noContext[0].Tool);
        Assert.Equal(string.Empty, noContext[0].Before);
        Assert.Equal(string.Empty, noContext[0].After);
        Assert.Equal("b.ps1", noContext[1].Path);

        var withContext = PcaiSearch.ProjectMatches(result, maxResults: 0, includeContext: true, tool: "custom");
        Assert.Equal(3, withContext.Length);
        Assert.Equal("custom", withContext[0].Tool);
        Assert.Equal("b1\nb2", withContext[0].Before);
        Assert.Equal("a1", withContext[0].After);
        Assert.Equal("aa\nab", withContext[1].After);
        Assert.Equal(string.Empty, withContext[2].Before);
        Assert.Equal(string.Empty, withContext[2].After);

        var trimmed = PcaiSearch.ProjectMatches(result, maxResults: 10);
        Assert.Equal(3, trimmed.Length);
    }

    [Fact]
    public void ParseCompactContentSearchReusesConsecutivePathAndReadsEntries()
    {
        var pathBytes = Encoding.UTF8.GetBytes("Modules/demo.ps1");
        var line1Bytes = Encoding.UTF8.GetBytes("function Foo {}");
        var line2Bytes = Encoding.UTF8.GetBytes("function Bar {}");
        var stringBytes = new byte[pathBytes.Length + line1Bytes.Length + line2Bytes.Length];
        pathBytes.CopyTo(stringBytes, 0);
        line1Bytes.CopyTo(stringBytes, pathBytes.Length);
        line2Bytes.CopyTo(stringBytes, pathBytes.Length + line1Bytes.Length);

        var headerSize = Marshal.SizeOf<ContentSearchCompactHeader>();
        var entrySize = Marshal.SizeOf<ContentSearchCompactEntry>();
        var bytes = new byte[headerSize + (2 * entrySize) + stringBytes.Length];

        var header = new ContentSearchCompactHeader
        {
            Status = PcaiStatus.Success,
            FilesScanned = 1,
            FilesMatched = 1,
            TotalMatches = 2,
            ElapsedMs = 3,
            Truncated = 0,
            EntryCount = 2,
            StringBytes = (ulong)stringBytes.Length
        };
        MemoryMarshal.Write(bytes.AsSpan(0, headerSize), in header);

        var entry0 = new ContentSearchCompactEntry
        {
            LineNumber = 5,
            PathOffset = 0,
            PathLength = (uint)pathBytes.Length,
            LineOffset = (uint)pathBytes.Length,
            LineLength = (uint)line1Bytes.Length
        };
        var entry1 = new ContentSearchCompactEntry
        {
            LineNumber = 12,
            PathOffset = 0,
            PathLength = (uint)pathBytes.Length,
            LineOffset = (uint)(pathBytes.Length + line1Bytes.Length),
            LineLength = (uint)line2Bytes.Length
        };
        MemoryMarshal.Write(bytes.AsSpan(headerSize, entrySize), in entry0);
        MemoryMarshal.Write(bytes.AsSpan(headerSize + entrySize, entrySize), in entry1);
        stringBytes.CopyTo(bytes, headerSize + (2 * entrySize));

        var parsed = Assert.IsType<ContentSearchResult>(InvokeParseCompactContentSearch(bytes, "function", "*.ps1"));
        Assert.Equal(2, parsed.Matches.Count);
        Assert.Equal("Modules/demo.ps1", parsed.Matches[0].Path);
        Assert.True(ReferenceEquals(parsed.Matches[0].Path, parsed.Matches[1].Path));
        Assert.Equal(5ul, parsed.Matches[0].LineNumber);
        Assert.Equal("function Foo {}", parsed.Matches[0].Line);
        Assert.Equal(12ul, parsed.Matches[1].LineNumber);
        Assert.Equal("function Bar {}", parsed.Matches[1].Line);
    }

    [Fact]
    public void ParseCompactContentSearchRejectsTruncatedAndOverflowingBuffers()
    {
        var headerSize = Marshal.SizeOf<ContentSearchCompactHeader>();
        var truncated = new byte[headerSize];
        var header = new ContentSearchCompactHeader
        {
            Status = PcaiStatus.Success,
            EntryCount = 1,
            StringBytes = 4
        };
        MemoryMarshal.Write(truncated.AsSpan(0, headerSize), in header);
        Assert.Null(InvokeParseCompactContentSearch(truncated, "x", null));

        var overflowing = new byte[headerSize];
        header = new ContentSearchCompactHeader
        {
            Status = PcaiStatus.Success,
            EntryCount = ulong.MaxValue,
            StringBytes = 0
        };
        MemoryMarshal.Write(overflowing.AsSpan(0, headerSize), in header);
        Assert.Null(InvokeParseCompactContentSearch(overflowing, "x", null));
    }

    private static object? InvokeParseCompactContentSearch(byte[] bytes, string pattern, string? filePattern)
    {
        var allocation = Marshal.AllocHGlobal(bytes.Length);
        try
        {
            Marshal.Copy(bytes, 0, allocation, bytes.Length);
            var buffer = new PcaiByteBuffer
            {
                Status = PcaiStatus.Success,
                Data = allocation,
                Length = (UIntPtr)(uint)bytes.Length
            };
            var parser = typeof(PcaiSearch).GetMethod("ParseCompactContentSearch", BindingFlags.NonPublic | BindingFlags.Static);
            Assert.NotNull(parser);
            return parser!.Invoke(null, new object?[] { buffer, pattern, filePattern });
        }
        finally
        {
            Marshal.FreeHGlobal(allocation);
        }
    }
}
