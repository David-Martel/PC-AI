# Disk usage when optional tools fail

From the repository root in PowerShell 7, import the local module and point it at an existing directory.

```powershell
Import-Module ./Modules/PC-AI.Acceleration/PC-AI.Acceleration.psd1
Get-DiskUsageFast -Path './Modules' -Depth 1 -ThrottleLimit 1 |
    Select-Object Path, SizeBytes, Tool
Get-DiskUsageFast -Path './Modules' -SortBy count -Top 3 -ThrottleLimit 1 |
    Select-Object Path, FileCount, Tool
```

[Get-DiskUsageFast](../Modules/PC-AI.Acceleration/Public/Get-DiskUsageFast.ps1) treats directory names literally. For example, brackets in a project name must survive enumeration. A depth of zero displays only the root, whose total includes nested files. The optional native and pcai-perf size shortcuts used with `-Top` have their own depth behavior. Ranking by file count uses PowerShell because choosing the largest directories first can discard a directory with many small files.

## Interpreting sizes

PowerShell includes accessible hidden directories and files in both rankings and totals. This includes a hidden directory passed directly to `-Path`. Permissions still apply. Inaccessible files can make the totals incomplete.

Check `Tool` when comparing scans. [Dust](https://github.com/bootandy/dust/blob/v1.2.8/src/cli.rs) provides apparent sizes including directory metadata. PowerShell sums accessible file lengths. These totals can differ even for the same unchanged directory. In a Windows trial with Dust 1.2.8, all 75 subdirectories appeared alongside their parent. File lengths summed to 2,850 bytes and Dust reported 15,138 bytes for the parent. Neither total predicts reclaimable space. Parent totals include descendants, so adding displayed rows double counts data.

The adapter requests a JSON tree with byte units. Dust's `-b` controls display bars. It does not select bytes. Some versions include root-level files even in directory-only output. The command omits those file rows while retaining the totals Dust returned. A failed exit, unsupported output or invalid child discards the buffered report and starts PowerShell enumeration. A valid report with all rows below `-MinSize` needs no second scan.

## Verification

Run the [portable contract](../Tests/Unit/AccelerationDiskUsage.Tests.ps1) with Pester 5. The [selector review](../Tests/Unit/acceleration-disk-usage-review.json) records the reviewed test source. The tests use temporary directories, representative process output and the real PowerShell scan. They do not require a native DLL or Dust.

```powershell
Import-Module Pester -MinimumVersion 5.6.1 -MaximumVersion 5.99.99
Invoke-Pester ./Tests/Unit/AccelerationDiskUsage.Tests.ps1 -Output Detailed -CI
```

For a real Dust check, run the first example with Dust on PATH and confirm that the returned rows identify the tool. Compare against `dust -d 1 -j -o b -s -D -P -- <absolute-directory>` on the same tree. See the [project test guidance](../AGENTS.md#testing-expectations) for broader qualification.
