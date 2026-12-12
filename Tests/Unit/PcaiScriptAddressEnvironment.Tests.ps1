#Requires -Modules Pester
<#
.SYNOPSIS
Contract tests for scripts that take a host address from a parameter or an environment variable.

.DESCRIPTION
Owner policy of 2026-12-10: a real host address never lives in the repository. The scripts listed below used to carry one
as a parameter default. They now read an environment variable and stop with a message that names it. These tests pin that
contract so a default address cannot creep back. See Tools/SystemScripts/README.md, "Local address configuration".
#>

BeforeDiscovery {
    $script:Contract = @(
        @{ Script = 'Tools/SystemScripts/unifi_api/scripts/udm_boot/Restore-UDMSambaConfig.ps1'; Param = 'Target'; Var = 'PCAI_UDM_HOST'; Windows = $false }
        @{ Script = 'Tools/SystemScripts/unifi_api/scripts/udm_boot/Set-UDMSmbBootState.ps1'; Param = 'Target'; Var = 'PCAI_UDM_HOST'; Windows = $false }
        @{ Script = 'Tools/SystemScripts/unifi_api/scripts/udm_boot/install_udm_smb_boot.ps1'; Param = 'Target'; Var = 'PCAI_UDM_HOST'; Windows = $false }
        @{ Script = 'Tools/SystemScripts/unifi_api/scripts/windows/Mount-UDM-SSHFS.ps1'; Param = 'TargetHost'; Var = 'PCAI_UDM_HOST'; Windows = $false }
        @{ Script = 'Tools/SystemScripts/unifi_api/scripts/windows/Register-UDMDriveStartupTask.ps1'; Param = 'TargetHost'; Var = 'PCAI_UDM_HOST'; Windows = $false }
        @{ Script = 'Tools/SystemScripts/unifi_api/scripts/windows/Start-UDMDriveStack.ps1'; Param = 'TargetHost'; Var = 'PCAI_UDM_HOST'; Windows = $false }
        @{ Script = 'Tools/SystemScripts/unifi_api/scripts/windows/Set-UDM-SSHConfig.ps1'; Param = 'UdmHost'; Var = 'PCAI_UDM_HOST'; Windows = $false }
        @{ Script = 'Tools/SystemScripts/unifi_api/scripts/windows/Test-OpenSSHCapabilities.ps1'; Param = 'HostName'; Var = 'PCAI_UDM_HOST'; Windows = $false }
        @{ Script = 'Tools/SystemScripts/unifi_api/scripts/windows/Test-UDMKeyAuth.ps1'; Param = 'Targets'; Var = 'PCAI_UDM_HOST'; Windows = $false }
        @{ Script = 'Tools/Bootstrap-ThunderboltPeerRemote.ps1'; Param = 'IPv4Address'; Var = 'PCAI_USB4_PEER_ADDRESS'; Windows = $false }
        @{ Script = 'Tools/Initialize-ThunderboltLink.ps1'; Param = 'IPv4Address'; Var = 'PCAI_USB4_LOCAL_ADDRESS'; Windows = $false }
        @{ Script = 'Tools/SystemScripts/Networking/Invoke-ThunderboltRcloneMount.ps1'; Param = 'PeerAddress'; Var = 'PCAI_USB4_PEER_ADDRESS'; Windows = $true }
        @{ Script = 'Tools/SystemScripts/Networking/Invoke-ThunderboltRcloneMount.ps1'; Param = 'SourceAddress'; Var = 'PCAI_USB4_LOCAL_ADDRESS'; Windows = $true; Extra = @('-PeerAddress', '192.0.2.1') }
        @{ Script = 'Tools/SystemScripts/HomeRootArchive/invoke-robust-remote.ps1'; Param = 'Server'; Var = 'PCAI_REMOTE_SERVER'; Windows = $false; Extra = @('-Command', 'x') }
        @{ Script = 'Tools/SystemScripts/HomeRootArchive/tcp-client-invoke.ps1'; Param = 'Server'; Var = 'PCAI_REMOTE_SERVER'; Windows = $false; Extra = @('-Command', 'x') }
        @{ Script = 'Tools/SystemScripts/HomeRootArchive/test-connection-methods.ps1'; Param = 'Server'; Var = 'PCAI_REMOTE_SERVER'; Windows = $false }
        @{ Script = 'Tools/SystemScripts/HomeRootArchive/tcp-listener-server.ps1'; Param = 'AllowedIPs'; Var = 'PCAI_ALLOWED_CLIENTS'; Windows = $false }
        @{ Script = 'Tools/SystemScripts/HomeRootArchive/setup-server-winrm.ps1'; Param = 'ClientIPs'; Var = 'PCAI_WINRM_CLIENTS'; Windows = $false }
        @{ Script = 'Tools/SystemScripts/unifi_api/scripts/windows/Fix-IPv6-PrefixPolicy.ps1'; Param = 'GuaPrefix'; Var = 'PCAI_GUA_PREFIX'; Windows = $false }
    )
    # The rclone gate refuses a non-Windows host before it looks at the addresses, so its runtime case is Windows only.
    $script:RuntimeCases = @($script:Contract | Where-Object { $_.Param -in 'Target', 'TargetHost', 'UdmHost', 'HostName', 'Targets', 'IPv4Address', 'Server', 'AllowedIPs', 'ClientIPs', 'GuaPrefix' } |
            Sort-Object { $_.Script } -Unique)
    $script:HelpCases = @(
        @{ Script = 'Tools/SystemScripts/unifi_api/scripts/windows/Register-UDMDriveStartupTask.ps1' }
        @{ Script = 'Tools/SystemScripts/unifi_api/scripts/windows/Start-UDMDriveStack.ps1' }
    )
}

BeforeAll {
    $script:RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..' '..')).Path
    # setup-server-winrm.ps1 declares #Requires -RunAsAdministrator, which stops a non-elevated Windows session before the
    # address guard runs. Only an elevated session (or a non-Windows one, where the directive is ignored) can reach it.
    $script:CanRunElevatedOnlyScripts = $true
    if ($IsWindows) {
        $id = [Security.Principal.WindowsIdentity]::GetCurrent()
        $script:CanRunElevatedOnlyScripts = ([Security.Principal.WindowsPrincipal]::new($id)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    }
    function Invoke-ScriptWithoutVariable {
        param([string]$Script, [string[]]$Arguments = @())
        $names = 'PCAI_UDM_HOST', 'PCAI_USB4_LOCAL_ADDRESS', 'PCAI_USB4_PEER_ADDRESS', 'PCAI_REMOTE_SERVER', 'PCAI_ALLOWED_CLIENTS', 'PCAI_WINRM_CLIENTS', 'PCAI_GUA_PREFIX'
        $saved = @{}
        foreach ($n in $names) { $saved[$n] = [Environment]::GetEnvironmentVariable($n); [Environment]::SetEnvironmentVariable($n, $null) }
        try {
            $out = & pwsh -NoLogo -NoProfile -File (Join-Path $script:RepoRoot $Script) @Arguments 2>&1 | Out-String
            [pscustomobject]@{ ExitCode = $LASTEXITCODE; Output = $out }
        } finally {
            foreach ($n in $names) { [Environment]::SetEnvironmentVariable($n, $saved[$n]) }
        }
    }
}

Describe 'Address parameters read the environment' -Tag 'Unit', 'Portable' {
    # Protects: the no-real-address-in-the-repository rule. Detects: a parameter default that is an address literal again, or
    # one that no longer reads the documented variable (the rclone mount defaults did exactly that in review of #547).
    # Needs: the script text only. Breadcrumb: Tools/SystemScripts/README.md "Local address configuration".
    It '<Script> parameter -<Param> defaults to $env:<Var> and holds no address literal' -ForEach $script:Contract {
        $tokens = $null; $errors = $null
        $ast = [System.Management.Automation.Language.Parser]::ParseFile((Join-Path $script:RepoRoot $Script), [ref]$tokens, [ref]$errors)
        $errors | Should -BeNullOrEmpty
        $parameter = $ast.ParamBlock.Parameters | Where-Object { $_.Name.VariablePath.UserPath -eq $Param }
        $parameter | Should -Not -BeNullOrEmpty -Because "the script must still declare -$Param"
        $default = $parameter.DefaultValue.Extent.Text
        $default | Should -Match ('\$env:' + $Var)
        $default | Should -Not -Match '\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}'
    }
}

Describe 'Scripts stop and name the variable when no address is given' -Tag 'Unit', 'Portable' {
    # Protects: failing fast with an instruction, not probing a dead address. Detects: a guard that was removed or moved
    # after code with side effects. Needs: a child pwsh with the variables unset; every script throws before touching anything.
    # Breadcrumb: the guard line right after each param block.
    It '<Script> exits non-zero and names its variable' -ForEach @($script:RuntimeCases) {
        # Fix-IPv6-PrefixPolicy.ps1 checks for an elevated Windows session before it reaches the prefix guard.
        $elevatedWindowsOnly = $Script -like '*Fix-IPv6-PrefixPolicy.ps1' -and -not ($IsWindows -and $script:CanRunElevatedOnlyScripts)
        if (($Script -like '*setup-server-winrm.ps1' -and -not $script:CanRunElevatedOnlyScripts) -or $elevatedWindowsOnly) {
            Set-ItResult -Skipped -Because 'the script requires an elevated session on Windows'
            return
        }
        # Extra holds arguments the script needs before it reaches the address guard. A case without Extra passes none:
        # splatting @($null) would hand pwsh -File one empty positional argument that overwrites the first parameter's default.
        $arguments = [string[]]@(if ($Extra) { $Extra })
        $r = Invoke-ScriptWithoutVariable -Script $Script -Arguments $arguments
        $r.ExitCode | Should -Not -Be 0
        $r.Output | Should -Match ($Var)
    }

    # Protects: the rclone mount gate. Detects: the required-address check being skipped. Needs: Windows, because the gate
    # refuses other hosts first. Breadcrumb: Invoke-ThunderboltRcloneMount.ps1 main block.
    It 'Invoke-ThunderboltRcloneMount.ps1 names <Var> for -<Param>' -ForEach @($script:Contract | Where-Object Windows) -Skip:(-not $IsWindows) {
        $arguments = [string[]]@(@(if ($Extra) { $Extra }) + '-DryRun')
        $r = Invoke-ScriptWithoutVariable -Script $Script -Arguments $arguments
        $r.ExitCode | Should -Not -Be 0
        $r.Output | Should -Match ($Var)
    }
}

Describe 'Help works without an address' -Tag 'Unit', 'Portable' {
    # Protects: the -Help contract in AGENTS.md for scripts that now need an address. Detects: the guard running before the
    # help branch (review of #547). Needs: a child pwsh with PCAI_UDM_HOST unset. Breadcrumb: the guard sits after the help block.
    It '<Script> -Help exits 0 and prints help' -ForEach $script:HelpCases {
        $r = Invoke-ScriptWithoutVariable -Script $Script -Arguments @('-Help')
        $r.ExitCode | Should -Be 0
        $r.Output | Should -Not -Match 'PCAI_UDM_HOST'
        $r.Output.Trim().Length | Should -BeGreaterThan 20
    }
}
