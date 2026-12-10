#Requires -Version 7.0
<#
.SYNOPSIS
Builds the shipped NativeAOT dtm-task-run.exe repeatably, whatever shell it is started from.

.DESCRIPTION
The script uses the Visual Studio instance selected by vswhere for the x64 linker and SDK libraries.
It performs any requested xUnit run before restoring NativeAOT assets, then builds before publishing
to produce the XML documentation file required by publish. Both AOT commands use --no-restore.
Publish writes to a new temporary stage. The script verifies the GUI subsystem and runs `--version`
there with a 20-second deadline. It copies the verified output files to OutputDirectory without
overwriting existing files and reports the executable's path, size and SHA256.
See docs/scheduled-tasks/LAUNCHER.md for the separate deployment step.

Reproducibility boundary. The repository does not pin a .NET SDK (no global.json) or a NuGet source, so the
build uses the `dotnet` first on PATH and the NuGet sources of the machine. The result is therefore repeatable
for a given source, SDK and ILCompiler pack, not bit-for-bit across machines. The script reports the SDK
version and the ILCompiler pack version it actually used so a deployment record can name them.

.PARAMETER OutputDirectory
Where the published files go. Relative paths are resolved against the PowerShell location. The directory must
not exist or must be empty, so a leftover dtm-task-run.exe can never be mistaken for the new build. Default: a
new folder under Native\DtmTaskRun\bin (ignored by git).

.PARAMETER VsWherePath
Use the vswhere.exe at this exact path. An explicit path must name an existing vswhere.exe.

.PARAMETER RunTests
Run the xUnit suite before restoring NativeAOT assets.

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
if (-not $IsWindows) { throw 'The dtm-task-run NativeAOT build requires Windows.' }

$repoRoot = Split-Path -Parent $PSScriptRoot
$project = Join-Path $repoRoot 'Native\DtmTaskRun\DtmTaskRun.csproj'
$testProject = Join-Path $repoRoot 'Native\DtmTaskRun.Tests\DtmTaskRun.Tests.csproj'
if (-not (Test-Path -LiteralPath $project -PathType Leaf)) { throw "Project not found: $project" }

# .NET's current directory is not PowerShell's location after Set-Location, so every path that reaches a .NET
# API or a child process is made absolute here, once.
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $repoRoot ('Native\DtmTaskRun\bin\publish-aot-' + [guid]::NewGuid().ToString('N').Substring(0, 8)) }
$OutputDirectory = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
function Assert-EmptyOutputDirectory([string]$Path) {
    if (Test-Path -LiteralPath $Path) {
        $item = Get-Item -LiteralPath $Path -Force
        if (-not $item.PSIsContainer) { throw "OutputDirectory is a file: $Path" }
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "OutputDirectory is redirected: $Path" }
        if (Get-ChildItem -LiteralPath $Path -Force | Select-Object -First 1) {
            throw "OutputDirectory is not empty: $Path. Pass a new or empty directory."
        }
    }
}
Assert-EmptyOutputDirectory -Path $OutputDirectory

function Resolve-VsWhere {
    param([string]$Explicit)
    if ($Explicit) {
        $full = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Explicit)
        if ([IO.Path]::GetFileName($full) -ine 'vswhere.exe') {
            throw 'The explicit -VsWherePath must name vswhere.exe.'
        }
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
$testArgs = @('test', $testProject, '-c', 'Release', '--nologo', '-v', 'q')
# ILCompiler reads MSBuild's OS property, which can be absent in a stripped Windows process environment.
$aotArgs = @('-r', 'win-x64', '-p:OS=Windows_NT', '-p:PublishAot=true', '-p:SelfContained=true', '--nologo', '-v', 'q')
$restoreArgs = @('restore', $project) + $aotArgs
$commonArgs = @('-c', 'Release') + $aotArgs
$buildArgs = @('build', $project, '--no-restore') + $commonArgs
$publishArgs = @('publish', $project, '--no-restore') + $commonArgs

if ($DryRun) {
    $commands = @()
    if ($RunTests) { $commands += 'dotnet ' + ($testArgs -join ' ') }
    $commands += 'dotnet ' + ($restoreArgs -join ' ')
    $commands += 'dotnet ' + (($buildArgs + '-p:IlcUseEnvironmentalTools=true') -join ' ')
    $commands += 'dotnet ' + (($publishArgs + @('-p:IlcUseEnvironmentalTools=true', '-o', '<temporary stage>')) -join ' ')
    [pscustomobject]@{
        DryRun          = $true
        VsWhere         = $vswhere
        ToolsetCheck    = 'skipped in a dry run (it starts vswhere)'
        TestsFirst      = [bool]$RunTests
        Commands        = $commands
        OutputDirectory = $OutputDirectory
    }
    return
}

function Get-VisualCppEnvironment([string]$Instance) {
    $vcvars = Join-Path $Instance 'VC\Auxiliary\Build\vcvarsall.bat'
    if (-not (Test-Path -LiteralPath $vcvars -PathType Leaf)) { throw "Missing Visual C++ environment script: $vcvars" }
    $savedVcvars = $env:PC_AI_DTM_TASK_RUN_VCVARS
    try {
        $env:PC_AI_DTM_TASK_RUN_VCVARS = $vcvars
        # Keep the batch command fixed and consume only the C++ environment entries below.
        $variables = & "$env:SystemRoot\System32\cmd.exe" /d /q /s /c '""%PC_AI_DTM_TASK_RUN_VCVARS%" x64 >NUL && set"'
        if ($LASTEXITCODE -ne 0) { throw "Could not initialize Visual C++ from $vcvars (exit $LASTEXITCODE)." }
    }
    finally { $env:PC_AI_DTM_TASK_RUN_VCVARS = $savedVcvars }

    $environment = @{}
    foreach ($line in $variables) {
        if ($line -match '^(VCToolsInstallDir|VSCMD_ARG_HOST_ARCH|LIB)=(.+)$') {
            $environment[$Matches[1]] = $Matches[2]
        }
    }
    if (-not ($environment['VCToolsInstallDir'] -and $environment['VSCMD_ARG_HOST_ARCH'] -and $environment['LIB'])) {
        throw "Visual C++ from $vcvars did not set the x64 compiler and library paths."
    }
    $toolsRoot = [IO.Path]::GetFullPath((Join-Path $Instance 'VC\Tools\MSVC'))
    $selectedTools = [IO.Path]::GetFullPath($environment['VCToolsInstallDir'])
    if (-not $selectedTools.StartsWith($toolsRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Visual C++ returned tools outside the selected instance: $selectedTools"
    }
    $bin = Join-Path $selectedTools "bin\Host$($environment['VSCMD_ARG_HOST_ARCH'])\x64"
    $linker = Join-Path $bin 'link.exe'
    $librarian = Join-Path $bin 'lib.exe'
    if (-not ((Test-Path -LiteralPath $linker -PathType Leaf) -and (Test-Path -LiteralPath $librarian -PathType Leaf))) {
        throw "Visual C++ x64 tools were not found under $bin"
    }
    [pscustomobject]@{ Linker = $linker; Librarian = $librarian; LibraryPath = $environment['LIB'] }
}

function Test-StagedLauncher([string]$Path, [IO.Stream]$Stream) {
    $header = [IO.BinaryReader]::new($Stream, [Text.Encoding]::UTF8, $true)
    try {
        if ($Stream.Length -lt 64 -or $header.ReadUInt16() -ne 0x5A4D) { throw "Invalid DOS header: $Path" }
        $Stream.Position = 0x3C
        $peOffset = $header.ReadUInt32()
        if ($peOffset -lt 64 -or $peOffset + 94 -gt $Stream.Length) { throw "Invalid PE header offset: $Path" }
        $Stream.Position = $peOffset
        if ($header.ReadUInt32() -ne 0x4550) { throw "Invalid PE signature: $Path" }
        $Stream.Position = $peOffset + 24 + 68
        if ($header.ReadUInt16() -ne 2) { throw "The launcher must be a Windows GUI-subsystem executable: $Path" }
    }
    finally { $header.Dispose() }

    $smoke = Start-Process -FilePath $Path -ArgumentList '--version' -WorkingDirectory (Split-Path -Parent $Path) -PassThru -WindowStyle Hidden
    try {
        if (-not $smoke.WaitForExit(20000)) {
            try { $smoke.Kill() }
            catch {
                if (-not $smoke.HasExited) { throw "Could not stop the timed-out launcher PID $($smoke.Id): $($_.Exception.Message)" }
            }
            if (-not $smoke.WaitForExit(5000)) { throw "Could not verify exit for the timed-out launcher PID $($smoke.Id)." }
            throw 'dtm-task-run.exe --version did not exit within 20 s.'
        }
        if ($smoke.ExitCode -ne 0) { throw "dtm-task-run.exe --version exited $($smoke.ExitCode)" }
    }
    finally { $smoke.Dispose() }
}

$toolset = @(& $vswhere -latest -prerelease -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
if ($LASTEXITCODE -ne 0 -or $toolset.Count -eq 0 -or [string]::IsNullOrWhiteSpace($toolset[0])) {
    throw 'No Visual Studio with the C++ x64 toolset was found. Install the "Desktop development with C++" workload and rerun.'
}
$vc = Get-VisualCppEnvironment -Instance $toolset[0]
$linkArgs = @('-p:IlcUseEnvironmentalTools=true', "-p:CppLinker=$($vc.Linker)", "-p:CppLibCreator=$($vc.Librarian)")
$sdkVersion = ((& dotnet --version) -join '').Trim()
if ($LASTEXITCODE -ne 0 -or -not $sdkVersion) { throw 'Could not determine the .NET SDK version.' }

if ($RunTests) {
    & dotnet @testArgs | ForEach-Object { Write-Information $_ -InformationAction Continue }
    if ($LASTEXITCODE -ne 0) { throw "dotnet test failed with exit code $LASTEXITCODE" }
}
# The JIT test project restores the launcher as a project reference. Restore AOT assets after it.
& dotnet @restoreArgs | Out-Host
if ($LASTEXITCODE -ne 0) { throw "dotnet restore failed with exit code $LASTEXITCODE" }

$stageName = 'dtm-task-run-aot-' + [guid]::NewGuid().ToString('N')
$stage = (New-Item -ItemType Directory -Path ([IO.Path]::GetTempPath()) -Name $stageName -ErrorAction Stop).FullName
$savedLib = $env:LIB
$exe = Join-Path $OutputDirectory 'dtm-task-run.exe'
try {
    $env:LIB = $vc.LibraryPath
    & dotnet @buildArgs @linkArgs | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "dotnet build failed with exit code $LASTEXITCODE" }
    & dotnet @publishArgs @linkArgs -o $stage | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "dotnet publish failed with exit code $LASTEXITCODE" }
    $stagedExe = Join-Path $stage 'dtm-task-run.exe'
    if (-not [IO.File]::Exists($stagedExe)) { throw "Publish did not produce $stagedExe." }

    # Publish for this project is flat. Keep unexpected and protected output out of promotion and cleanup.
    $files = @(Get-ChildItem -LiteralPath $stage -Force)
    $protected = [IO.FileAttributes]'Directory, ReparsePoint, Hidden, System, ReadOnly'
    if ($files | Where-Object { $_.Attributes -band $protected }) { throw "Unexpected publish layout or attributes in $stage." }
    # Keep writes and replacement blocked while checking, running and exporting this exact executable.
    $image = [IO.File]::Open($stagedExe, 'Open', 'Read', 'Read')
    try {
        Test-StagedLauncher -Path $stagedExe -Stream $image
        $image.Position = 0
        $hash = (Get-FileHash -InputStream $image -Algorithm SHA256).Hash
        $length = $image.Length
        $version = [Diagnostics.FileVersionInfo]::GetVersionInfo($stagedExe).ProductVersion
        Assert-EmptyOutputDirectory -Path $OutputDirectory
        $null = [IO.Directory]::CreateDirectory($OutputDirectory)
        foreach ($file in $files) {
            if ($file.FullName -ne $stagedExe) {
                [IO.File]::Copy($file.FullName, (Join-Path $OutputDirectory $file.Name))
            }
        }
        # Place a complete executable at its final name in one no-overwrite rename.
        $image.Position = 0
        $transfer = Join-Path $OutputDirectory ('.dtm-task-run-' + [guid]::NewGuid().ToString('N') + '.tmp')
        $destination = [IO.File]::Open($transfer, 'CreateNew', 'Write', 'None')
        try {
            try { $image.CopyTo($destination) }
            finally { $destination.Dispose() }
            [IO.File]::Move($transfer, $exe)
            $transfer = $null
        }
        finally {
            if ($transfer) {
                try { [IO.File]::Delete($transfer) }
                catch { Write-Warning "Executable transfer retained at $transfer. $($_.Exception.Message)" }
            }
        }
    }
    finally { $image.Dispose() }
}
finally {
    $env:LIB = $savedLib
    # The staging path was created for this run. It holds only flat publish files.
    try {
        $stageItem = Get-Item -LiteralPath $stage -Force
        if ($stageItem.Attributes -band [IO.FileAttributes]'ReparsePoint, Hidden, System, ReadOnly') { throw 'Unexpected stage attributes.' }
        $files = @(Get-ChildItem -LiteralPath $stage -Force)
        if ($files | Where-Object { $_.Attributes -band [IO.FileAttributes]'Directory, ReparsePoint, Hidden, System, ReadOnly' }) {
            throw 'Unexpected stage contents.'
        }
        foreach ($file in $files) { Remove-Item -LiteralPath $file.FullName -ErrorAction Stop }
        Remove-Item -LiteralPath $stage -ErrorAction Stop
    }
    catch { Write-Warning "Build staging retained at $stage. $($_.Exception.Message)" }
}

# The ILCompiler pack the restore chose, from the restore's own record.
$ilc = $null
$assets = Join-Path (Split-Path -Parent $project) 'obj\project.assets.json'
if (Test-Path -LiteralPath $assets -PathType Leaf) {
    $match = [regex]::Match((Get-Content -LiteralPath $assets -Raw), '"(?i:microsoft\.dotnet\.ilcompiler)/([0-9][^"]*)"')
    if ($match.Success) { $ilc = $match.Groups[1].Value }
}

[pscustomobject]@{
    Path              = $exe
    Length            = $length
    Sha256            = $hash
    Version           = "$version"
    Subsystem         = 'WindowsGui'
    SdkVersion        = $sdkVersion
    IlCompilerVersion = $ilc
}
