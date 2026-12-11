#Requires -Version 7.0
function Resolve-PcaiPeerRegistryPath {
    <#
    .SYNOPSIS
        Chooses the thunderbolt-peers.json file: explicit path, then PCAI_TB_REGISTRY, then the per-OS default.
    .DESCRIPTION
        The peer registry holds real fleet addressing (LAN, USB4 and tailnet addresses, adapter MACs), so it never
        lives in the repository. This function is the one place the PowerShell side decides where it lives, in the
        same order as `pcai-tb` (see Native/pcai_core/pcai_tb_cli/src/identity.rs, resolve_registry_location):

          1. -ExplicitPath (the caller's -RegistryPath / -ConfigPath parameter)
          2. the PCAI_TB_REGISTRY environment variable
          3. Windows: <home>\.machine\thunderbolt-peers.json
             other systems: $XDG_CONFIG_HOME/pcai/thunderbolt-peers.json (else <home>/.config/pcai/thunderbolt-peers.json),
             then <home>/.machine/thunderbolt-peers.json, because ~/.machine is the fleet's private config directory on every OS

        There is no repository, module-root or built-in fallback. A set-but-missing PCAI_TB_REGISTRY is an error so a
        typo cannot quietly select the default. The parameters other than -ExplicitPath default to the process
        environment and exist so tests can pass values without changing it.

        Four copies of this function exist because the Drivers module, the Network module and the Tools scripts
        cannot depend on one another and Invoke-PcaiLinkHealth.ps1 is deployed on its own:
        Modules/PC-AI.Drivers/Private, Modules/PC-AI.Network/Private/Endpoint-Helpers.ps1,
        Tools/SystemScripts/Networking/Resolve-PcaiPeerRegistryPath.ps1 and Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1.
        Tests/Unit/PcaiPeerRegistryPath.Tests.ps1 runs identical cases against all four so they cannot drift.
    .PARAMETER ExplicitPath
        Path the caller was given on its command line. Used as is, even when the file does not exist.
    .PARAMETER EnvironmentValue
        Value of PCAI_TB_REGISTRY. Empty means unset.
    .PARAMETER HomePath
        Home directory. A null or empty home yields no default.
    .PARAMETER XdgConfigHome
        XDG_CONFIG_HOME. A relative value is ignored, as the XDG specification requires.
    .PARAMETER OnWindows
        Whether to use the Windows default (.machine) instead of the XDG default.
    .OUTPUTS
        PSCustomObject with Path (string, or $null when there is no home), Origin (Flag, Environment or Default) and
        Searched (every path considered, in order). For a default, Path is the first existing candidate, else the first.
    .EXAMPLE
        Resolve-PcaiPeerRegistryPath -HomePath 'C:\Users\example' -OnWindows $true -EnvironmentValue ''
        # Path = C:\Users\example\.machine\thunderbolt-peers.json, Origin = Default
    #>
    [CmdletBinding()]
    param(
        [string]$ExplicitPath,
        [string]$EnvironmentValue = $env:PCAI_TB_REGISTRY,
        [string]$HomePath = $HOME,
        [string]$XdgConfigHome = $env:XDG_CONFIG_HOME,
        [bool]$OnWindows = [bool]($PSVersionTable.PSVersion.Major -lt 6 -or $IsWindows)
    )

    if (-not [string]::IsNullOrWhiteSpace($ExplicitPath)) {
        return [pscustomobject]@{ Path = $ExplicitPath; Origin = 'Flag'; Searched = @($ExplicitPath) }
    }
    if (-not [string]::IsNullOrWhiteSpace($EnvironmentValue)) {
        if (-not (Test-Path -LiteralPath $EnvironmentValue -PathType Leaf)) {
            throw "PCAI_TB_REGISTRY does not name a regular file: $EnvironmentValue"
        }
        return [pscustomobject]@{ Path = $EnvironmentValue; Origin = 'Environment'; Searched = @($EnvironmentValue) }
    }
    if ([string]::IsNullOrWhiteSpace($HomePath)) {
        return [pscustomobject]@{ Path = $null; Origin = 'Default'; Searched = @() }
    }
    $machine = Join-Path (Join-Path $HomePath '.machine') 'thunderbolt-peers.json'
    $candidates = if ($OnWindows) {
        @($machine)
    } elseif (-not [string]::IsNullOrWhiteSpace($XdgConfigHome) -and [System.IO.Path]::IsPathRooted($XdgConfigHome)) {
        @((Join-Path (Join-Path $XdgConfigHome 'pcai') 'thunderbolt-peers.json'), $machine)
    } else {
        @((Join-Path (Join-Path (Join-Path $HomePath '.config') 'pcai') 'thunderbolt-peers.json'), $machine)
    }
    $candidates = @($candidates)  # a single Windows candidate would otherwise unroll to a string
    # The first existing candidate wins; when none exists the first one is reported, with every path searched.
    $found = $candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    return [pscustomobject]@{ Path = $(if ($found) { $found } else { $candidates[0] }); Origin = 'Default'; Searched = @($candidates) }
}
