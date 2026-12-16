#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

# Why this file exists: Configure-GpuAcceleration.ps1 writes per-application GPU preferences into the user's DirectX
# registry key. It was created on 2026-11-15 as an untracked host script. A wrong write moves a capture tool or a model
# server to the wrong GPU, and an incomplete rollback leaves entries behind. Every test points the script at a throwaway
# key under HKCU:\Software\PcaiTests and at files in TestDrive, so the real DirectX key is never read or written. The one
# check that touches the default is a syntax-tree read of the parameter default.

BeforeDiscovery {
    $probe = Join-Path $env:TEMP ("pcai-symlink-probe-" + [guid]::NewGuid().ToString('N'))
    $script:CanSymlink = $false
    try {
        New-Item -ItemType File -Path "$probe.target" -Force | Out-Null
        New-Item -ItemType SymbolicLink -Path "$probe.link" -Target "$probe.target" -ErrorAction Stop | Out-Null
        $script:CanSymlink = $true
    }
    catch { $script:CanSymlink = $false }
    finally { Remove-Item "$probe.link", "$probe.target" -Force -ErrorAction SilentlyContinue }
}

BeforeAll {
    $script:Tool = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'Tools\SystemScripts\Machine\Configure-GpuAcceleration.ps1'
    . $script:Tool
    $script:Root = 'HKCU:\Software\PcaiTests'

    function New-TestKey {
        $path = Join-Path $script:Root ('gpu-' + [guid]::NewGuid().ToString('N'))
        New-Item -Path $path -Force | Out-Null
        $path
    }
    function Read-Key([string]$Path) {
        $values = @{}
        $key = Get-Item -LiteralPath $Path
        foreach ($n in $key.GetValueNames()) { $values[$n] = $key.GetValue($n) }
        $values
    }
    # -WhatIf prints "What if:" lines before the JSON document; keep the JSON from its first brace.
    function ConvertFrom-ToolOutput($Lines) {
        $text = ($Lines | Out-String)
        $text.Substring($text.IndexOf('{')) | ConvertFrom-Json
    }
    function New-Exe([string]$Name) {
        $p = Join-Path $TestDrive $Name
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $p) | Out-Null
        Set-Content -LiteralPath $p -Value 'x'
        $p
    }
}

AfterAll {
    Remove-Item -LiteralPath $script:Root -Recurse -Force -ErrorAction SilentlyContinue
}

Describe 'Invoke-GpuPreferenceConfiguration' {
    BeforeEach {
        $script:Key = New-TestKey
        $script:Ollama = New-Exe 'a\ollama.exe'
        $script:Ffmpeg = New-Exe 'b\ffmpeg.exe'
        $script:Missing = Join-Path $TestDrive 'gone\pcai-tb.exe'
    }

    It 'sets GpuPreference=2 on every existing target and skips a missing one' {
        Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama, $script:Ffmpeg, $script:Missing) -RegistryPath $script:Key | Out-Null
        $v = Read-Key $script:Key
        $v[$script:Ollama] | Should -Be 'GpuPreference=2;'
        $v[$script:Ffmpeg] | Should -Be 'GpuPreference=2;'
        $v.ContainsKey($script:Missing) | Should -BeFalse
        $v.Count | Should -Be 2
    }

    It 'is idempotent: a second run leaves the same values' {
        $args1 = @{ Candidate = @($script:Ollama, $script:Ffmpeg); RegistryPath = $script:Key }
        Invoke-GpuPreferenceConfiguration @args1 | Out-Null
        $first = Read-Key $script:Key
        Invoke-GpuPreferenceConfiguration @args1 | Out-Null
        $second = Read-Key $script:Key
        $second.Count | Should -Be $first.Count
        foreach ($k in $first.Keys) { $second[$k] | Should -Be $first[$k] }
    }

    It 'does not touch an unrelated entry' {
        Set-ItemProperty -LiteralPath $script:Key -Name 'C:\Apps\other.exe' -Value 'GpuPreference=1;' -Type String
        Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama) -RegistryPath $script:Key | Out-Null
        (Read-Key $script:Key)['C:\Apps\other.exe'] | Should -Be 'GpuPreference=1;'
    }

    It 'leaves OBS alone by default, even when OBS is installed' {
        $obs = New-Exe 'obs\obs64.exe'
        Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama) -RegistryPath $script:Key -ObsPath $obs | Out-Null
        (Read-Key $script:Key).ContainsKey($obs) | Should -BeFalse
    }

    It 'sets OBS to <Expected> for -ObsPreference <Pref>' -ForEach @(
        @{ Pref = 'PowerSavingIntel'; Expected = 'GpuPreference=1;' }
        @{ Pref = 'HighPerformanceNvidia'; Expected = 'GpuPreference=2;' }
    ) {
        $obs = New-Exe 'obs\obs64.exe'
        Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama) -RegistryPath $script:Key -ObsPath $obs -ObsPreference $Pref | Out-Null
        (Read-Key $script:Key)[$obs] | Should -Be $Expected
    }

    It 'skips OBS when its file does not exist' {
        $obs = Join-Path $TestDrive 'nope\obs64.exe'
        Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama) -RegistryPath $script:Key -ObsPath $obs -ObsPreference HighPerformanceNvidia | Out-Null
        (Read-Key $script:Key).ContainsKey($obs) | Should -BeFalse
    }

    It 'writes nothing under -WhatIf' {
        $reported = Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama, $script:Ffmpeg) -RegistryPath $script:Key -WhatIf
        (Read-Key $script:Key).Count | Should -Be 0
        @($reported).Count | Should -Be 0 -Because 'a dry run must not report entries as updated'
    }

    It 'resolves a link to the file behind it and sets both' -Skip:(-not $script:CanSymlink) {
        $real = New-Exe 'real\ffmpeg.exe'
        $link = Join-Path $TestDrive 'links\ffmpeg.exe'
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $link) | Out-Null
        New-Item -ItemType SymbolicLink -Path $link -Target $real | Out-Null
        Invoke-GpuPreferenceConfiguration -Candidate @($link) -RegistryPath $script:Key | Out-Null
        $v = Read-Key $script:Key
        $v[$link] | Should -Be 'GpuPreference=2;'
        $v[$real] | Should -Be 'GpuPreference=2;'
    }

    Context 'rollback' {
        It 'removes the managed entries and keeps unrelated ones' {
            Set-ItemProperty -LiteralPath $script:Key -Name 'C:\Apps\other.exe' -Value 'GpuPreference=1;' -Type String
            Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama, $script:Ffmpeg) -RegistryPath $script:Key | Out-Null
            $removed = Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama, $script:Ffmpeg, $script:Missing) -RegistryPath $script:Key -Rollback -ErrorAction Stop
            @($removed.Executable | Sort-Object) | Should -Be @(@($script:Ollama, $script:Ffmpeg) | Sort-Object) -Because 'only entries that existed are reported'
            $v = Read-Key $script:Key
            $v.Keys | Should -Be @('C:\Apps\other.exe')
        }

        It 'removes an entry whose file has since been deleted' {
            Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama) -RegistryPath $script:Key | Out-Null
            Remove-Item -LiteralPath $script:Ollama
            Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama) -RegistryPath $script:Key -Rollback | Out-Null
            (Read-Key $script:Key).ContainsKey($script:Ollama) | Should -BeFalse
        }

        It 'removes the OBS entry it manages' {
            $obs = New-Exe 'obs\obs64.exe'
            Invoke-GpuPreferenceConfiguration -Candidate @() -RegistryPath $script:Key -ObsPath $obs -ObsPreference HighPerformanceNvidia | Out-Null
            Invoke-GpuPreferenceConfiguration -Candidate @() -RegistryPath $script:Key -ObsPath $obs -Rollback | Out-Null
            (Read-Key $script:Key).Count | Should -Be 0
        }

        It 'changes nothing under -WhatIf' {
            Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama) -RegistryPath $script:Key | Out-Null
            Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama) -RegistryPath $script:Key -Rollback -WhatIf | Out-Null
            (Read-Key $script:Key)[$script:Ollama] | Should -Be 'GpuPreference=2;'
        }
    }

    Context 'rollback of a link whose target is gone (review finding on #576)' {
        # Applying through a WinGet link writes two names: the link and the file behind it. After an upgrade or an
        # uninstall the link no longer resolves, so rollback cannot rebuild the second name from the file system. The
        # state file is what remembers it.
        It 'removes both names after the link is deleted, because the state file recorded the resolved target' -Skip:(-not $script:CanSymlink) {
            $real = New-Exe 'real2\ffmpeg.exe'
            $link = Join-Path $TestDrive 'links2\ffmpeg.exe'
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $link) | Out-Null
            New-Item -ItemType SymbolicLink -Path $link -Target $real | Out-Null
            $state = Join-Path $TestDrive 'state-link.json'
            Invoke-GpuPreferenceConfiguration -Candidate @($link) -RegistryPath $script:Key -StatePath $state | Out-Null
            (Read-Key $script:Key).Count | Should -Be 2
            Remove-Item -LiteralPath $link -Force
            Remove-Item -LiteralPath $real -Force

            Invoke-GpuPreferenceConfiguration -Candidate @($link) -RegistryPath $script:Key -StatePath $state -Rollback | Out-Null
            (Read-Key $script:Key).Count | Should -Be 0 -Because 'the entry for the resolved executable must not be orphaned'
            Test-Path -LiteralPath $state | Should -BeFalse -Because 'a spent record is removed'
        }

        It 'removes a recorded name even when the candidate list no longer mentions it (positive control: without the state file it stays)' {
            $gone = Join-Path $TestDrive 'gone2\ffmpeg-real.exe'
            Set-ItemProperty -LiteralPath $script:Key -Name $gone -Value 'GpuPreference=2;' -Type String
            $state = Join-Path $TestDrive 'state-names.json'
            @{ managedEntries = @($gone) } | ConvertTo-Json | Set-Content -LiteralPath $state

            Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama) -RegistryPath $script:Key -Rollback | Out-Null
            (Read-Key $script:Key).ContainsKey($gone) | Should -BeTrue -Because 'without a record nothing names this entry'

            Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama) -RegistryPath $script:Key -StatePath $state -Rollback | Out-Null
            (Read-Key $script:Key).ContainsKey($gone) | Should -BeFalse
        }

        It 'does not touch an entry that is neither a candidate nor recorded' {
            Set-ItemProperty -LiteralPath $script:Key -Name 'C:\Apps\mine.exe' -Value 'GpuPreference=1;' -Type String
            $state = Join-Path $TestDrive 'state-keep.json'
            Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama) -RegistryPath $script:Key -StatePath $state | Out-Null
            Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama) -RegistryPath $script:Key -StatePath $state -Rollback | Out-Null
            (Read-Key $script:Key).Keys | Should -Be @('C:\Apps\mine.exe')
        }

        It 'keeps the state file under -WhatIf, and writes none under -WhatIf when applying' {
            $state = Join-Path $TestDrive 'state-whatif.json'
            Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama) -RegistryPath $script:Key -StatePath $state -WhatIf | Out-Null
            Test-Path -LiteralPath $state | Should -BeFalse -Because 'a dry apply must not record anything'
            Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama) -RegistryPath $script:Key -StatePath $state | Out-Null
            Test-Path -LiteralPath $state | Should -BeTrue
            Invoke-GpuPreferenceConfiguration -Candidate @($script:Ollama) -RegistryPath $script:Key -StatePath $state -Rollback -WhatIf | Out-Null
            Test-Path -LiteralPath $state | Should -BeTrue -Because 'a dry rollback must not delete the record'
        }
    }
}

Describe 'the script as a program' {
    BeforeEach { $script:Key = New-TestKey; $script:Exe = New-Exe 'p\ollama.exe' }

    It 'writes the key it is given, reports it as JSON, and honours -WhatIf' {
        $json = ConvertFrom-ToolOutput (& pwsh -NoProfile -File $script:Tool -Target $script:Exe -RegistryPath $script:Key -WhatIf)
        $json.Action | Should -Be 'Apply'
        $json.WhatIf | Should -BeTrue
        (Read-Key $script:Key).Count | Should -Be 0

        $json = ConvertFrom-ToolOutput (& pwsh -NoProfile -File $script:Tool -Target $script:Exe -RegistryPath $script:Key)
        $json.WhatIf | Should -BeFalse
        @($json.UpdatedEntries).Count | Should -Be 1
        (Read-Key $script:Key)[$script:Exe] | Should -Be 'GpuPreference=2;'
    }

    It 'does not run when dot-sourced' {
        $out = & pwsh -NoProfile -Command ". '$script:Tool' -RegistryPath '$script:Key'; 'loaded'" 2>&1 | Out-String
        $out.Trim() | Should -Be 'loaded'
        (Read-Key $script:Key).Count | Should -Be 0
    }

    It 'defaults to the per-user DirectX key and to leaving OBS unchanged (read from the syntax tree, never run)' {
        $ast = [System.Management.Automation.Language.Parser]::ParseFile($script:Tool, [ref]$null, [ref]$null)
        $params = $ast.ParamBlock.Parameters
        ($params | Where-Object { $_.Name.VariablePath.UserPath -eq 'RegistryPath' }).DefaultValue.Value | Should -Be 'HKCU:\Software\Microsoft\DirectX\UserGpuPreferences'
        ($params | Where-Object { $_.Name.VariablePath.UserPath -eq 'ObsPreference' }).DefaultValue.Value | Should -Be 'LeaveUnchanged'
    }

    It 'names no GPU model or user path in the source' {
        $text = Get-Content -LiteralPath $script:Tool -Raw
        $text | Should -Not -Match '(?i)RTX|Blackwell|C:\\Users\\[A-Za-z]'
    }
}

Describe 'write-capable session script contract (AGENTS.md: -h, --help, -DryRun suppress side effects)' {
    BeforeEach {
        $script:Missing = Join-Path $script:Root ('gpu-missing-' + [guid]::NewGuid().ToString('N'))
        $script:State = Join-Path $TestDrive ('state-' + [guid]::NewGuid().ToString('N') + '.json')
        $script:Exe = New-Exe 'c\ollama.exe'
    }

    It 'prints usage and exits 0 for <Flag>, touching neither the registry nor the state file' -ForEach @(
        @{ Flag = '-h' }, @{ Flag = '--help' }, @{ Flag = '-Help' }
    ) {
        $out = & pwsh -NoProfile -File $script:Tool $Flag -Target $script:Exe -RegistryPath $script:Missing -StatePath $script:State 2>&1 | Out-String
        $LASTEXITCODE | Should -Be 0
        $out | Should -Match 'Usage: Configure-GpuAcceleration\.ps1'
        Test-Path -LiteralPath $script:Missing | Should -BeFalse
        Test-Path -LiteralPath $script:State | Should -BeFalse
    }

    It 'writes no key, no value and no state file under <Flag> against a key that does not exist' -ForEach @(
        @{ Flag = '-DryRun' }, @{ Flag = '--DryRun' }, @{ Flag = '-WhatIf' }
    ) {
        $json = ConvertFrom-ToolOutput (& pwsh -NoProfile -File $script:Tool $Flag -Target $script:Exe -RegistryPath $script:Missing -StatePath $script:State)
        $json.WhatIf | Should -BeTrue
        @($json.UpdatedEntries | Where-Object { $_ }).Count | Should -Be 0
        Test-Path -LiteralPath $script:Missing | Should -BeFalse -Because 'a dry run must not create the registry key'
        Test-Path -LiteralPath $script:State | Should -BeFalse
    }

    It 'positive control: the same call without a dry-run flag does create the key, the value and the state file' {
        $json = ConvertFrom-ToolOutput (& pwsh -NoProfile -File $script:Tool -Target $script:Exe -RegistryPath $script:Missing -StatePath $script:State)
        $json.WhatIf | Should -BeFalse
        (Read-Key $script:Missing)[$script:Exe] | Should -Be 'GpuPreference=2;'
        Test-Path -LiteralPath $script:State | Should -BeTrue
    }

    It 'does not create the registry key on -Rollback when it is missing' {
        $json = ConvertFrom-ToolOutput (& pwsh -NoProfile -File $script:Tool -Rollback -Target $script:Exe -RegistryPath $script:Missing -StatePath $script:State)
        $json.Action | Should -Be 'Rollback'
        @($json.UpdatedEntries | Where-Object { $_ }).Count | Should -Be 0
        Test-Path -LiteralPath $script:Missing | Should -BeFalse
    }

    It 'a dry-run rollback removes nothing and keeps the state file' {
        & pwsh -NoProfile -File $script:Tool -Target $script:Exe -RegistryPath $script:Missing -StatePath $script:State | Out-Null
        $null = & pwsh -NoProfile -File $script:Tool -Rollback --DryRun -Target $script:Exe -RegistryPath $script:Missing -StatePath $script:State
        (Read-Key $script:Missing)[$script:Exe] | Should -Be 'GpuPreference=2;'
        Test-Path -LiteralPath $script:State | Should -BeTrue
    }

    It 'rejects an unknown double-dash argument instead of ignoring it' {
        & pwsh -NoProfile -File $script:Tool --frobnicate -Target $script:Exe -RegistryPath $script:Missing -StatePath $script:State 2>&1 | Out-Null
        $LASTEXITCODE | Should -Not -Be 0
        Test-Path -LiteralPath $script:Missing | Should -BeFalse
    }
}
