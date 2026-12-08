#Requires -Version 7.0

<#
.SYNOPSIS
Install or upgrade an extracted PC-AI PowerShell release.
.DESCRIPTION
Run Install.ps1 from the extracted release. It stages the packaged module,
preserves installed Config settings, and retains the replaced module in
.pcai-module-backups under the selected module root.
.PARAMETER Target
Select the Documents, LocalAppData, or OneDrive PowerShell module root.
.PARAMETER DryRun
Show the resolved installation plan without writing files.
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [ValidateSet('Documents', 'LocalAppData', 'OneDrive')]
    [string]$Target = 'Documents',

    [switch]$DryRun,

    [Alias('h', '-help')][switch]$Help
)

$ErrorActionPreference = 'Stop'

if ($Help) {
    Get-Help -Name $PSCommandPath -Detailed
    return
}

$installRoot = switch ($Target) {
    'Documents' { Join-Path $env:USERPROFILE 'Documents/PowerShell/Modules' }
    'LocalAppData' { Join-Path $env:LOCALAPPDATA 'PowerShell/Modules' }
    'OneDrive' { Join-Path $env:USERPROFILE 'OneDrive/Documents/PowerShell/Modules' }
}
$publisher = Join-Path $PSScriptRoot 'Install-PcaiDevModules.ps1'
$installArgs = @{
    RepoRoot = $PSScriptRoot
    ModuleSourceRoot = $PSScriptRoot
    InstallRoot = $installRoot
    ModuleNames = 'PC-AI'
    Mode = 'Copy'
    UpdatePSModulePath = $false
}

if ($DryRun) {
    & $publisher @installArgs -DryRun
    return
}

if ($PSCmdlet.ShouldProcess($installRoot, 'Stage and install the PC-AI release')) {
    $result = & $publisher @installArgs -Confirm:$false
    $manifest = Join-Path $result.InstalledPath 'PC-AI.psd1'
    Write-Host "PC-AI installed to $($result.InstalledPath)"
    if ($result.BackupPath) { Write-Host "Prior installation retained at $($result.BackupPath)" }
    Write-Host "Import with: Import-Module `"$manifest`" -Force"
}
