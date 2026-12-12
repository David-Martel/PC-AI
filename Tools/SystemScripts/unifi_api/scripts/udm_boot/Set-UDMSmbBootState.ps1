[System.Diagnostics.CodeAnalysis.SuppressMessageAttribute('PSAvoidUsingPlainTextForPassword', '', Justification = 'Entry-point wrapper: forwards the plaintext SMB password to install_udm_smb_boot.ps1, which passes it to the remote samba setup over SSH; a plaintext value is genuinely required downstream and SecureString would break the pass-through.')]
param(
    [string]$Target = $(if ($env:PCAI_UDM_HOST) { "root@$env:PCAI_UDM_HOST" }),
    [ValidateSet("enable", "disable")]
    [string]$State = "disable",
    [string]$ShareName = "udmpro_data",
    [string]$SharePath = "/data/shared",
    [string]$AllowedSubnets = "127.0.0.0/8 10.0.0.0/8 192.168.0.0/16",
    [ValidateSet("user", "guest")]
    [string]$AuthMode = "user",
    [string]$SmbUser = "root",
    [string]$SmbPassword = "",
    [switch]$InstallSamba,
    [switch]$NoImmediateRun
)
if ([string]::IsNullOrWhiteSpace($Target)) { throw "Pass -Target or set PCAI_UDM_HOST to the UDM address (kept in local configuration, not in this repository)." }


Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$installer = Join-Path $scriptRoot "install_udm_smb_boot.ps1"
if (-not (Test-Path $installer)) {
    throw "Installer not found: $installer"
}

$params = @{
    Target = $Target
    ShareName = $ShareName
    SharePath = $SharePath
    AllowedSubnets = $AllowedSubnets
    AuthMode = $AuthMode
    SmbUser = $SmbUser
}
if ($SmbPassword) { $params.SmbPassword = $SmbPassword }
if ($InstallSamba) { $params.InstallSamba = $true }
if ($NoImmediateRun) { $params.NoImmediateRun = $true }
if ($State -eq "enable") { $params.EnableSmb = $true }

Write-Host "[step] applying SMB boot state '$State' on $Target"
& $installer @params
if ($LASTEXITCODE -ne 0) {
    throw "Failed to apply SMB boot state '$State'."
}
Write-Host "[ok] SMB boot state '$State' applied."
