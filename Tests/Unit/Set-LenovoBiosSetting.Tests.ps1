#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

# Protects: a computer whose BIOS is changed from a distance. Detects: a change that is kept although it was not saved, a
# password in the output or asked for without need, and a value the BIOS does not offer. Needs: nothing; the BIOS
# interface is replaced by mocks. Breadcrumb: Set-LenovoBiosSetting.
Describe 'Set-LenovoBiosSetting' -Tag 'Unit', 'Portable' {
    BeforeAll {
        $script:Tool = Join-Path $PSScriptRoot '../../Tools/SystemScripts/Machine/Set-LenovoBiosSetting.ps1'
        . $script:Tool
        $script:Secret = 'test-password'
    }
    BeforeEach {
        $script:Calls = [Collections.Generic.List[string]]::new()
        $script:PasswordState = 66
        $script:SaveAnswer = 'Success'
        Mock Get-LenovoInstance {
            if ($Class -eq 'Lenovo_BiosPasswordSettings') { return [pscustomobject]@{ PasswordState = $script:PasswordState } }
            [pscustomobject]@{ CurrentSetting = 'WirelessWANAccess,Disable' }, [pscustomobject]@{ CurrentSetting = '' }
        }
        Mock Invoke-LenovoMethod {
            $script:Calls.Add("$Method $($Arguments.Values)".Trim())
            switch ($Method) { 'GetBiosSelections' { 'Disable,Enable' } 'SaveBiosSettings' { $script:SaveAnswer } default { 'Success' } }
        }
        Mock Read-SupervisorPassword { [Net.NetworkCredential]::new('', $script:Secret).SecurePassword }
    }

    It 'shows a setting with its allowed values' {
        $setting = Get-LenovoBiosSetting WirelessWANAccess
        $setting.Value | Should -Be 'Disable'
        $setting.Allowed | Should -Be @('Disable', 'Enable')
        { Get-LenovoBiosSetting Typo } | Should -Throw '*no BIOS setting*'
    }

    It 'sets, gives the password, then saves' {
        $output = Set-LenovoBiosSetting WirelessWANAccess Enable *>&1
        $script:Calls | Should -Be @(
            'SetBiosSetting WirelessWANAccess,Enable', "WmiOpcodeInterface WmiOpcodePasswordAdmin:$script:Secret;", 'SaveBiosSettings')
        "$output" | Should -Not -Match $script:Secret
    }

    It 'asks for no password when the BIOS has none' {
        $script:PasswordState = 0
        Set-LenovoBiosSetting WirelessWANAccess Enable
        Should -Not -Invoke Read-SupervisorPassword
        $script:Calls | Should -Be @('SetBiosSetting WirelessWANAccess,Enable', 'SaveBiosSettings')
    }

    It 'discards the change when the password is wrong, without repeating it' {
        $script:SaveAnswer = 'Access Denied'
        $problem = { Set-LenovoBiosSetting WirelessWANAccess Enable } | Should -Throw '*Access Denied*' -PassThru
        $problem.Exception.Message | Should -Not -Match $script:Secret
        $script:Calls[-1] | Should -Be 'DiscardBiosSettings'
    }

    It 'has no way to pass a password' {
        (Get-Command $script:Tool).Parameters.Keys | Should -Not -Contain 'Password'
        (Get-Content -LiteralPath $script:Tool -Raw) | Should -Not -Match 'Restart-Computer|shutdown'
    }
}

# Protects: the promise that a preview changes nothing. Detects: -WhatIf that also skips the reads, so the preview fails,
# or that lets a change through. Needs: Windows, for the CIM commands. Breadcrumb: Invoke-LenovoMethod.
Describe 'Set-LenovoBiosSetting -WhatIf' -Tag 'Unit' {
    BeforeAll { $script:Tool = Join-Path $PSScriptRoot '../../Tools/SystemScripts/Machine/Set-LenovoBiosSetting.ps1' }

    It 'previews a change with <Name>: it reads, but changes nothing' -Skip:(-not $IsWindows) -ForEach @(
        @{ Name = '-WhatIf'; Preview = @{ WhatIf = $true } }
        @{ Name = '-DryRun'; Preview = @{ DryRun = $true } }
    ) {
        Mock Get-CimInstance { New-CimInstance -ClassName $ClassName -ClientOnly -Property @{ CurrentSetting = 'WirelessWANAccess,Disable' } }
        Mock Invoke-CimMethod { [pscustomobject]@{ Selections = 'Disable,Enable'; return = 'Success' } }
        $null = & $script:Tool -Name WirelessWANAccess -Value Enable @Preview
        { & $script:Tool -Name WirelessWANAccess -Value Maybe @Preview } | Should -Throw '*not allowed*'
        Should -Invoke Invoke-CimMethod -Times 2 -Exactly -ParameterFilter { $MethodName -eq 'GetBiosSelections' -and $PesterBoundParameters.ContainsKey('WhatIf') -and -not $WhatIf }
        Should -Not -Invoke Invoke-CimMethod -ParameterFilter { $MethodName -ne 'GetBiosSelections' }
    }

    It 'sends the spelling that the BIOS uses, because it compares upper and lower case' -Skip:(-not $IsWindows) {
        Mock Get-CimInstance { New-CimInstance -ClassName $ClassName -ClientOnly -Property @{ CurrentSetting = 'WirelessWANAccess,Disable'; PasswordState = 0 } }
        Mock Invoke-CimMethod {
            # Like the BIOS, offer choices only for the exact name.
            [pscustomobject]@{ Selections = $(if ($Arguments.Item -ceq 'WirelessWANAccess') { 'Disable,Enable' }); return = 'Success' }
        }
        $null = & $script:Tool -Name wirelesswanaccess -Value enable -Confirm:$false
        Should -Invoke Invoke-CimMethod -Times 1 -Exactly -ParameterFilter { $MethodName -eq 'SetBiosSetting' -and $Arguments.parameter -ceq 'WirelessWANAccess,Enable' }
    }

    It 'shows help for <_> without a setting and without touching the BIOS' -Skip:(-not $IsWindows) -ForEach '-h', '--help', '-Help' {
        Mock Get-CimInstance { throw 'help must not read the BIOS' }
        (& ([scriptblock]::Create("& '$script:Tool' $_")) | Out-String) | Should -Match 'SYNOPSIS'
        { & $script:Tool } | Should -Throw '*-Name*'
        { & $script:Tool WirelessWANAccess } | Should -Throw '*Unknown arguments*'
    }
}

# Protects: the remote one-liner. Detects: a password prompt without a terminal, a preview that changes something, a copy
# left behind, and a hidden failure. Needs: nothing; ssh, scp and the new window are replaced. Breadcrumb: Invoke-OnComputer.
Describe 'Set-LenovoBiosSetting on another computer' -Tag 'Unit' {
    BeforeAll {
        $script:Tool = Join-Path $PSScriptRoot '../../Tools/SystemScripts/Machine/Set-LenovoBiosSetting.ps1'
        $script:Common = @{ ComputerName = 'some-laptop'; Name = 'WirelessWANAccess' }
        function Get-Decoded([string]$Text) { [Text.Encoding]::Unicode.GetString([Convert]::FromBase64String(($Text -split ' ')[-1])) }
    }
    BeforeEach {
        $global:SshCall = $null
        function global:scp { $global:LASTEXITCODE = 0; $global:ScpCall = $args }
        function global:ssh { $global:LASTEXITCODE = $global:SshExit; $global:SshCall = $args }
        $global:SshExit = 0
    }
    AfterAll { Remove-Item function:global:ssh, function:global:scp; Remove-Variable SshCall, ScpCall, SshExit, SettingWindow -Scope Global -ErrorAction Ignore }

    It 'gives the prompt a terminal, asks nothing twice and removes its copy' {
        & $script:Tool @script:Common -Value Enable -Confirm:$false
        $global:SshCall[0, 1] | Should -Be '-t', 'some-laptop'
        $command = Get-Decoded $global:SshCall[-1]
        $command | Should -Match "-Name 'WirelessWANAccess' -Value 'Enable' -Confirm:.false"
        $command | Should -Match 'finally \{ Remove-Item'
        $command | Should -Match ([regex]::Escape(($global:ScpCall[-1] -split ':')[1]))
        $command | Should -Not -Match 'DryRun|ComputerName'
        [Management.Automation.Language.Parser]::ParseInput($command, [ref]$null, [ref]($problems = $null)) | Out-Null
        $problems | Should -BeNullOrEmpty
    }

    It 'passes a preview on' -ForEach @{ Preview = @{ DryRun = $true } }, @{ Preview = @{ WhatIf = $true } } {
        & $script:Tool @script:Common -Value Enable @Preview
        Get-Decoded $global:SshCall[-1] | Should -Match '-DryRun'
    }

    It 'reports a failure on the other computer' {
        $global:SshExit = 1
        { & $script:Tool @script:Common } | Should -Throw '*reported a problem*'
    }

    It 'opens a window that runs the same command' {
        Mock Start-Process { $global:SettingWindow = $ArgumentList }
        & $script:Tool @script:Common -Value Enable -NewWindow -Confirm:$false
        Get-Decoded $global:SettingWindow[-1] | Should -Match "-Value 'Enable' -ComputerName 'some-laptop' -Confirm:.false"
        $global:SettingWindow | Should -Contain '-NoExit'
        $global:SshCall | Should -BeNullOrEmpty
    }

    It 'refuses a computer name that ssh would read as an option' {
        { & $script:Tool -ComputerName '-oProxyCommand=x' -Name Any } | Should -Throw
    }
}
