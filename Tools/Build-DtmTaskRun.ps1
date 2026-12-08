#Requires -Version 7.0
<#
.SYNOPSIS
Builds the shipped NativeAOT dtm-task-run.exe repeatably, whatever shell it is started from.

.DESCRIPTION
`dotnet publish -p:PublishAot=true` has two traps on a fresh checkout, and this script removes both.

1. The ILCompiler build targets can only run when they can run `vswhere.exe`.
They find it on PATH, and a normal shell (an agent session, a scheduled task, CI without a Developer
Command Prompt) does not have the Visual Studio Installer folder on PATH. The failure is a linker
error, not a missing-tool message:

    error MSB3073: ... 'vswhere.exe' is not recognized ... link.exe ... exited with code 123

2. A publish on a tree that was never built stops with MSB3030, "Could not copy
   bin\Release\net8.0\win-x64\dtm-task-run.xml because it was not found", because the project writes an XML
   documentation file and only a normal build puts it under bin\. So the script builds, then publishes.

This script finds vswhere (PATH first, then the fixed Installer folder), checks that a C++ toolset
exists, prepends the folder to PATH for the publish only, publishes, and verifies the result: it exists,
it is a GUI-subsystem executable (the whole point of dtm-task-run is that it never opens a console), and
`--version` exits 0. It prints the path, size and SHA256 so a deployment can record them. It never copies
the exe anywhere; deployment stays an explicit step (docs/scheduled-tasks/LAUNCHER.md).

.PARAMETER OutputDirectory
Where the published files go. Default: Native\DtmTaskRun\bin\publish-aot (ignored by git).

.PARAMETER VsWherePath
Use this vswhere.exe instead of searching. Used by the tests; an explicit missing path is an error.

.PARAMETER RunTests
Also run the 77 xUnit tests (`dotnet test`, about 35 s) before publishing.

.PARAMETER DryRun
Non-mutating preview: resolve vswhere and the toolset, print what would run, start no process and
write nothing. The long form `--DryRun` is also accepted.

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
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $repoRoot 'Native\DtmTaskRun\bin\publish-aot' }
if (-not (Test-Path -LiteralPath $project -PathType Leaf)) { throw "Project not found: $project" }

function Resolve-VsWhere {
    param([string]$Explicit)
    if ($Explicit) {
        if (Test-Path -LiteralPath $Explicit -PathType Leaf) { return (Resolve-Path -LiteralPath $Explicit).Path }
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
$onPathAlready = [bool](Get-Command vswhere.exe -CommandType Application -ErrorAction SilentlyContinue)

# The linker comes from the C++ toolset, so require that component, not just any Visual Studio.
$toolset = @(& $vswhere -latest -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
if ($LASTEXITCODE -ne 0 -or $toolset.Count -eq 0 -or [string]::IsNullOrWhiteSpace($toolset[0])) {
    throw 'No Visual Studio with the C++ x64 toolset (Microsoft.VisualStudio.Component.VC.Tools.x86.x64) was found. NativeAOT needs link.exe; add the "Desktop development with C++" workload and rerun.'
}

# Build first, then publish. A publish on a tree that has never been built fails with MSB3030 ("Could not
# copy bin\Release\net8.0\win-x64\dtm-task-run.xml because it was not found"): the project writes a
# documentation file and the AOT publish expects it under bin\, which only a normal build puts there.
$commonArgs = @('-c', 'Release', '-r', 'win-x64', '-p:PublishAot=true', '-p:SelfContained=true', '--nologo', '-v', 'q')
$buildArgs = @('build', $project) + $commonArgs
$publishArgs = @('publish', $project) + $commonArgs + @('-o', $OutputDirectory)
if ($DryRun) {
    [pscustomobject]@{
        DryRun        = $true
        VsWhere       = $vswhere
        VsInstall     = $toolset[0]
        PathPrepend   = if ($onPathAlready) { $null } else { $vswhereDir }
        TestsFirst    = [bool]$RunTests
        PublishCommand = (@($buildArgs, $publishArgs) | ForEach-Object { 'dotnet ' + ($_ -join ' ') }) -join ' && '
        OutputDirectory = $OutputDirectory
    }
    return
}

$savedPath = $env:PATH
try {
    if (-not $onPathAlready) { $env:PATH = "$vswhereDir;$env:PATH" }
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

# A GUI-subsystem exe has no console, so `& $exe` neither waits nor captures output: use Start-Process -Wait
# for the exit code and read the version from the file's version resource.
$smoke = Start-Process -FilePath $exe -ArgumentList '--version' -Wait -PassThru -WindowStyle Hidden
if ($smoke.ExitCode -ne 0) { throw "dtm-task-run.exe --version exited $($smoke.ExitCode)" }
$versionText = (Get-Item -LiteralPath $exe).VersionInfo.ProductVersion

[pscustomobject]@{
    Path      = $exe
    Length    = (Get-Item -LiteralPath $exe).Length
    Sha256    = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash
    Version   = "$versionText"
    Subsystem = 'WindowsGui'
}
