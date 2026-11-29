#Requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter()]
    [string[]]$ComputerNameCandidates,

    [Parameter()]
    [int]$WinRmPort = 5985,

    [Parameter()]
    [int]$TcpTimeoutMs = 1500,

    [Parameter()]
    [switch]$IncludeRaw
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$driversManifest = Join-Path $repoRoot 'Modules\PC-AI.Drivers\PC-AI.Drivers.psd1'
Import-Module $driversManifest -Force

$findParams = @{
    WinRmPort = $WinRmPort
    TcpTimeoutMs = $TcpTimeoutMs
    IncludeRaw = $IncludeRaw
}
if ($PSBoundParameters.ContainsKey('ComputerNameCandidates')) {
    $findParams.ComputerNameCandidates = $ComputerNameCandidates
}
Find-ThunderboltPeer @findParams
