#Requires -Version 7.0
<#
.SYNOPSIS
Builds the shipped NativeAOT dtm-task-run.exe repeatably, whatever shell it is started from.

.DESCRIPTION
`dotnet publish -p:PublishAot=true` has two traps on a fresh checkout, and this script removes both.

1. The ILCompiler build targets can only run when they can run `vswhere.exe`. They find it on PATH, and a
   normal shell (an agent session, a scheduled task, CI without a Developer Command Prompt) does not have the
   Visual Studio Installer folder on PATH. The failure is a linker error, not a missing-tool message:

       error MSB3073: ... 'vswhere.exe' is not recognized ... link.exe ... exited with code 123

2. A publish on a tree that was never built stops with MSB3030, "Could not copy
   bin\Release\net8.0\win-x64\dtm-task-run.xml because it was not found", because the project writes an XML
   documentation file and only a normal build puts it under bin\. So the script builds, then publishes.

What the script does: it resolves ONE vswhere (the explicit -VsWherePath, else the first on PATH, else the
Installer folder), puts that vswhere's folder first on PATH for the whole run so the build uses the same one
the script checked, requires a C++ x64 toolset from it, restores once, builds and publishes with --no-restore
into a directory that must not exist or must be empty, and then verifies the new exe: it is a GUI-subsystem
executable (the point of dtm-task-run is that it never opens a console) and `--version` exits 0 within 20 s.
It prints the path, size and SHA256 and copies nothing; deployment stays an explicit step
(docs/scheduled-tasks/LAUNCHER.md).

Reproducibility boundary. The repository does not pin a .NET SDK (no global.json) or a NuGet source, so the
build uses the `dotnet` first on PATH and the NuGet sources of the machine. The result is therefore repeatable
for a given source, SDK and ILCompiler pack, not bit-for-bit across machines. The script reports the SDK
version and the ILCompiler pack version it actually used so a deployment record can name them.

.PARAMETER OutputDirectory
Where the published files go. Relative paths are resolved against the PowerShell location. The directory must
not exist or must be empty, so a leftover dtm-task-run.exe can never be mistaken for the new build. Default: a
new folder under Native\DtmTaskRun\bin (ignored by git).

.PARAMETER VsWherePath
Use this vswhere.exe instead of searching. An explicit path that does not exist is an error; one that exists
wins over any vswhere on PATH.

.PARAMETER RunTests
Also run the xUnit tests (`dotnet test`, about 35 s) before publishing.

.PARAMETER DryRun
Non-mutating preview that starts no process: resolve vswhere and the paths from the file system, print what
would run, and write nothing. The long form `--DryRun` is also accepted.

.PARAMETER Help
Print this help and exit. `-h` and `--help` are also accepted.

.EXAMPLE
.\Tools\Build-DtmTaskRun.ps1 -DryRun
.EXAMPLE
.\Tools\Build-DtmTaskRun.ps1 -OutputDirectory C:\tmp\dtr-aot
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$OutputDirectory,
    [string]$VsWherePath,
    [switch]$RunTests,
    [switch]$DryRun,
    [Alias('h', '?')]
    [switch]$Help,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# CLI contract (AGENTS.md): -h/--help and -DryRun/--DryRun are handled before any process starts.
$CliArgs = @($CliArgs | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
if (@($CliArgs) -contains '--help') { $Help = $true; $CliArgs = @($CliArgs | Where-Object { $_ -ne '--help' }) }
if (@($CliArgs) -contains '--DryRun') { $DryRun = $true; $CliArgs = @($CliArgs | Where-Object { $_ -ne '--DryRun' }) }
if (@($CliArgs).Count -gt 0) { throw "Unknown arguments: $($CliArgs -join ' ')" }
if ($Help) {
    $helpMatch = [regex]::Match((Get-Content -LiteralPath $PSCommandPath -Raw), '(?s)<#\s*(.*?)\s*#>')
    if ($helpMatch.Success) { $helpMatch.Groups[1].Value.Trim() } else { Get-Help -Detailed $PSCommandPath }
    return
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$project = Join-Path $repoRoot 'Native\DtmTaskRun\DtmTaskRun.csproj'
$testProject = Join-Path $repoRoot 'Native\DtmTaskRun.Tests\DtmTaskRun.Tests.csproj'
if (-not (Test-Path -LiteralPath $project -PathType Leaf)) { throw "Project not found: $project" }

# .NET's current directory is not PowerShell's location after Set-Location, so every path that reaches a .NET
# API or a child process is made absolute here, once.
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $repoRoot ('Native\DtmTaskRun\bin\publish-aot-' + [guid]::NewGuid().ToString('N').Substring(0, 8)) }
$OutputDirectory = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
if (Test-Path -LiteralPath $OutputDirectory) {
    if (-not (Test-Path -LiteralPath $OutputDirectory -PathType Container)) { throw "OutputDirectory is a file: $OutputDirectory" }
    if (Get-ChildItem -LiteralPath $OutputDirectory -Force | Select-Object -First 1) {
        throw "OutputDirectory is not empty: $OutputDirectory. Pass a new or empty directory so a leftover dtm-task-run.exe cannot be mistaken for the new build."
    }
}

function Resolve-VsWhere {
    param([string]$Explicit)
    if ($Explicit) {
        $full = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Explicit)
        if (Test-Path -LiteralPath $full -PathType Leaf) { return $full }
        throw "vswhere.exe not found at the given -VsWherePath: $Explicit"
    }
    $onPath = Get-Command vswhere.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($onPath) { return $onPath.Source }
    $installer = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $installer -PathType Leaf) { return $installer }
    return $null
}

$vswhere = Resolve-VsWhere -Explicit $VsWherePath
if (-not $vswhere) {
    throw 'vswhere.exe was not found on PATH or in "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer". Install Visual Studio Build Tools with the "Desktop development with C++" workload (winget install Microsoft.VisualStudio.2022.BuildTools), then rerun.'
}
$vswhereDir = Split-Path -Parent $vswhere

# Restore once, then build and publish from that restore: the one place the NuGet sources and SDK matter.
$commonArgs = @('-c', 'Release', '-r', 'win-x64', '-p:PublishAot=true', '-p:SelfContained=true', '--nologo', '-v', 'q')
$restoreArgs = @('restore', $project, '-r', 'win-x64', '-p:PublishAot=true', '-p:SelfContained=true', '--nologo', '-v', 'q')
# Build first, then publish (trap 2 above).
$buildArgs = @('build', $project, '--no-restore') + $commonArgs
$publishArgs = @('publish', $project, '--no-restore') + $commonArgs + @('-o', $OutputDirectory)

if ($DryRun) {
    [pscustomobject]@{
        DryRun          = $true
        VsWhere         = $vswhere
        PathPrepend     = $vswhereDir
        ToolsetCheck    = 'skipped in a dry run (it starts vswhere)'
        TestsFirst      = [bool]$RunTests
        Commands        = @($restoreArgs, $buildArgs, $publishArgs | ForEach-Object { 'dotnet ' + ($_ -join ' ') })
        OutputDirectory = $OutputDirectory
    }
    return
}

$savedPath = $env:PATH
try {
    # The same vswhere, first on PATH, for the toolset check and for the ILCompiler targets below.
    $env:PATH = "$vswhereDir;$env:PATH"

    # The linker comes from the C++ toolset, so require that component, not just any Visual Studio.
    $toolset = @(& $vswhere -latest -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
    if ($LASTEXITCODE -ne 0 -or $toolset.Count -eq 0 -or [string]::IsNullOrWhiteSpace($toolset[0])) {
        throw 'No Visual Studio with the C++ x64 toolset (Microsoft.VisualStudio.Component.VC.Tools.x86.x64) was found. NativeAOT needs link.exe; add the "Desktop development with C++" workload and rerun.'
    }

    $sdkVersion = ((& dotnet --version) -join '').Trim()
    & dotnet @restoreArgs
    if ($LASTEXITCODE -ne 0) { throw "dotnet restore failed with exit code $LASTEXITCODE" }
    if ($RunTests) {
        & dotnet test $testProject -c Release --nologo -v q
        if ($LASTEXITCODE -ne 0) { throw "dotnet test failed with exit code $LASTEXITCODE" }
    }
    & dotnet @buildArgs
    if ($LASTEXITCODE -ne 0) { throw "dotnet build failed with exit code $LASTEXITCODE" }
    & dotnet @publishArgs
    if ($LASTEXITCODE -ne 0) { throw "dotnet publish failed with exit code $LASTEXITCODE" }
}
finally { $env:PATH = $savedPath }

$exe = Join-Path $OutputDirectory 'dtm-task-run.exe'
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Publish reported success but $exe does not exist." }

# PE header: Subsystem 2 = Windows GUI (no console is ever allocated), 3 = console.
$bytes = [IO.File]::ReadAllBytes($exe)
$peOffset = [BitConverter]::ToInt32($bytes, 0x3C)
$subsystem = [BitConverter]::ToUInt16($bytes, $peOffset + 24 + 68)
if ($subsystem -ne 2) { throw "dtm-task-run.exe has PE subsystem $subsystem; the launcher must be a GUI-subsystem (2) executable or tasks will show a console." }

# A GUI-subsystem exe has no console, so `& $exe` neither waits nor captures output: start it and wait with a
# limit, then kill only that PID if it does not exit.
$smoke = Start-Process -FilePath $exe -ArgumentList '--version' -PassThru -WindowStyle Hidden
if (-not $smoke.WaitForExit(20000)) {
    try { $smoke.Kill() } catch { Write-Verbose "could not stop smoke-test PID $($smoke.Id): $($_.Exception.Message)" }
    throw 'dtm-task-run.exe --version did not exit within 20 s.'
}
if ($smoke.ExitCode -ne 0) { throw "dtm-task-run.exe --version exited $($smoke.ExitCode)" }

# The ILCompiler pack the restore chose, from the restore's own record.
$ilc = $null
$assets = Join-Path (Split-Path -Parent $project) 'obj\project.assets.json'
if (Test-Path -LiteralPath $assets -PathType Leaf) {
    $match = [regex]::Match((Get-Content -LiteralPath $assets -Raw), '"(?i:microsoft\.dotnet\.ilcompiler)/([0-9][^"]*)"')
    if ($match.Success) { $ilc = $match.Groups[1].Value }
}

[pscustomobject]@{
    Path              = $exe
    Length            = (Get-Item -LiteralPath $exe).Length
    Sha256            = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash
    Version           = "$((Get-Item -LiteralPath $exe).VersionInfo.ProductVersion)"
    Subsystem         = 'WindowsGui'
    SdkVersion        = $sdkVersion
    IlCompilerVersion = $ilc
}
