#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

BeforeAll {
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $script:AccelManifest = Join-Path $script:RepoRoot 'Modules/PC-AI.Acceleration/PC-AI.Acceleration.psd1'

    Get-Module 'PC-AI.Acceleration' -All | Remove-Module -Force -ErrorAction SilentlyContinue
    Import-Module $script:AccelManifest -Force -ErrorAction Stop

    function New-FakeCli {
        param(
            [Parameter(Mandatory)][string]$Directory,
            [Parameter(Mandatory)][string]$Name,
            [Parameter(Mandatory)][string]$Output,
            [int]$ExitCode = 0
        )

        if (-not (Test-Path -LiteralPath $Directory -PathType Container)) {
            $null = New-Item -ItemType Directory -Path $Directory -Force
        }

        if ($IsWindows) {
            $filePath = Join-Path $Directory "$Name.cmd"
            $lines = @(
                '@echo off'
                "echo $Output"
                "exit /b $ExitCode"
            )
            [System.IO.File]::WriteAllLines($filePath, $lines, [System.Text.UTF8Encoding]::new($false))
        } else {
            $filePath = Join-Path $Directory $Name
            $escaped = $Output.Replace("'", "'`"'`"'")
            $lines = @(
                '#!/bin/sh'
                "printf '%s\n' '$escaped'"
                "exit $ExitCode"
            )
            [System.IO.File]::WriteAllText($filePath, ($lines -join "`n") + "`n", [System.Text.UTF8Encoding]::new($false))
            & chmod +x $filePath
        }
        return $filePath
    }
}

Describe 'PC-AI.Acceleration cross-platform tool discovery and status' -Tag 'Unit', 'Acceleration', 'Portable' {
    It 'includes dust, btm, agent-bus, and rtk in ToolPaths and gates Windows search paths' {
        $mod = Get-Module 'PC-AI.Acceleration'
        $toolPaths = & $mod { $script:ToolPaths }
        foreach ($key in @('pcai-perf', 'dust', 'btm', 'agent-bus', 'rtk')) {
            $toolPaths.ContainsKey($key) | Should -BeTrue
        }

        $searchPaths = @(& $mod { $script:SearchPaths })
        if ($IsWindows) {
            $searchPaths | Should -Contain 'C:\Program Files\ripgrep'
        } else {
            $searchPaths | Should -Not -Contain 'C:\Program Files\ripgrep'
            $searchPaths | Where-Object { $_ -like '*WinGet*' } | Should -BeNullOrEmpty
            if (-not [string]::IsNullOrWhiteSpace($HOME)) {
                $searchPaths | Should -Contain (Join-Path $HOME '.cargo/bin')
                $searchPaths | Should -Contain (Join-Path $HOME 'bin')
                $searchPaths | Should -Contain (Join-Path $HOME '.local/bin')
            }
        }
    }

    It 'discovers tools under HOME/PC_AI/bin when USERPROFILE is empty' {
        $fakeHome = Join-Path $TestDrive 'fake-home'
        $fakePcaiBin = Join-Path $fakeHome 'PC_AI/bin'
        $null = New-Item -ItemType Directory -Path $fakePcaiBin -Force
        $ext = if ($IsWindows) { '.exe' } else { '' }
        $fakeBinary = Join-Path $fakePcaiBin "rtk$ext"
        [System.IO.File]::WriteAllText($fakeBinary, 'stub', [System.Text.UTF8Encoding]::new($false))

        $mod = Get-Module 'PC-AI.Acceleration'
        $savedUserProfile = $env:USERPROFILE
        $savedEnvHome = $env:HOME
        $savedPath = $env:PATH
        $savedPcaiRoot = $env:PCAI_ROOT
        $savedCache = & $mod { $script:RustToolCache.Clone() }
        $savedToolPaths = & $mod { $script:ToolPaths.Clone() }
        $savedSearchPaths = @(& $mod { $script:SearchPaths })
        try {
            Remove-Item Env:USERPROFILE -ErrorAction SilentlyContinue
            Remove-Item Env:PCAI_ROOT -ErrorAction SilentlyContinue
            $env:HOME = $fakeHome
            $env:PATH = ''
            & $mod {
                param($BinaryName)
                $script:RustToolCache = @{}
                $script:ToolPaths[$BinaryName] = $null
                $script:SearchPaths = @()
                $script:FoundFromHome = Find-RustTool -ToolName $BinaryName
            } 'rtk'
            $found = & $mod { $script:FoundFromHome }
            $found | Should -BeExactly $fakeBinary
        } finally {
            if ($null -eq $savedUserProfile) { Remove-Item Env:USERPROFILE -ErrorAction SilentlyContinue } else { $env:USERPROFILE = $savedUserProfile }
            if ($null -eq $savedEnvHome) { Remove-Item Env:HOME -ErrorAction SilentlyContinue } else { $env:HOME = $savedEnvHome }
            if ($null -eq $savedPcaiRoot) { Remove-Item Env:PCAI_ROOT -ErrorAction SilentlyContinue } else { $env:PCAI_ROOT = $savedPcaiRoot }
            $env:PATH = $savedPath
            & $mod {
                param($OldCache, $OldToolPaths, $OldSearchPaths)
                $script:RustToolCache = $OldCache
                $script:ToolPaths = $OldToolPaths
                $script:SearchPaths = $OldSearchPaths
            } $savedCache $savedToolPaths $savedSearchPaths
        }
    }

    It 'exposes pcai-perf without leaking usage text when VersionArg is null' {
        $fakeDir = Join-Path $TestDrive 'perf-cli'
        $fakePerf = New-FakeCli -Directory $fakeDir -Name 'pcai-perf' -Output 'usage: pcai-perf <processes|disk>' -ExitCode 1

        Mock Get-RustToolPath { return $fakePerf } -ModuleName PC-AI.Acceleration -ParameterFilter { $ToolName -eq 'pcai-perf' }

        $status = @(Get-RustToolStatus -Tool 'pcai-perf')
        $status.Count | Should -Be 1
        $status[0].Tool | Should -BeExactly 'pcai-perf'
        $status[0].Available | Should -BeTrue
        $status[0].Path | Should -BeExactly $fakePerf
        $status[0].Version | Should -BeNullOrEmpty
        $status[0].Version | Should -Not -Match 'usage:'
    }

    It 'parses semantic versions for agent-bus and rtk on exit code 0' {
        $fakeDir = Join-Path $TestDrive 'versioned-cli'
        $fakeAgentBus = New-FakeCli -Directory $fakeDir -Name 'agent-bus' -Output 'agent-bus 0.5.0 (v0.5.0-212-g4b82c69)' -ExitCode 0
        $fakeRtk = New-FakeCli -Directory $fakeDir -Name 'rtk' -Output 'rtk 1.3.0' -ExitCode 0

        Mock Get-RustToolPath {
            if ($ToolName -eq 'agent-bus') { return $fakeAgentBus }
            if ($ToolName -eq 'rtk') { return $fakeRtk }
            return $null
        } -ModuleName PC-AI.Acceleration

        $busStatus = @(Get-RustToolStatus -Tool 'agent-bus')
        $busStatus.Count | Should -Be 1
        $busStatus[0].Available | Should -BeTrue
        $busStatus[0].Version | Should -BeExactly '0.5.0'

        $rtkStatus = @(Get-RustToolStatus -Tool 'rtk')
        $rtkStatus.Count | Should -Be 1
        $rtkStatus[0].Available | Should -BeTrue
        $rtkStatus[0].Version | Should -BeExactly '1.3.0'
    }

    It 'reports Unknown version when a tool exits non-zero even if stdout contains a version string' {
        $fakeDir = Join-Path $TestDrive 'failing-cli'
        $fakeRg = New-FakeCli -Directory $fakeDir -Name 'rg' -Output 'error 9.9.9 failed to run' -ExitCode 2

        Mock Get-RustToolPath { return $fakeRg } -ModuleName PC-AI.Acceleration -ParameterFilter { $ToolName -eq 'rg' }

        $status = @(Get-RustToolStatus -Tool 'rg')
        $status.Count | Should -Be 1
        $status[0].Available | Should -BeTrue
        $status[0].Version | Should -BeExactly 'Unknown'
    }

    It 'ignores a same-named directory using -PathType Leaf in both Find-RustTool and Get-RustToolStatus' {
        $fakeDir = Join-Path $TestDrive 'dir-collision'
        $ext = if ($IsWindows) { '.exe' } else { '' }
        $sameNamedDir = Join-Path $fakeDir "agent-bus$ext"
        $null = New-Item -ItemType Directory -Path $sameNamedDir -Force

        $mod = Get-Module 'PC-AI.Acceleration'
        $savedPath = $env:PATH
        $savedUserProfile = $env:USERPROFILE
        $savedPcaiRoot = $env:PCAI_ROOT
        $savedCache = & $mod { $script:RustToolCache.Clone() }
        $savedToolPaths = & $mod { $script:ToolPaths.Clone() }
        $savedSearchPaths = @(& $mod { $script:SearchPaths })
        try {
            $env:PATH = $fakeDir
            Remove-Item Env:USERPROFILE -ErrorAction SilentlyContinue
            Remove-Item Env:PCAI_ROOT -ErrorAction SilentlyContinue
            & $mod {
                param($Dir)
                $script:RustToolCache = @{}
                $script:ToolPaths['agent-bus'] = $null
                $script:SearchPaths = @($Dir)
                $script:FoundDir = Find-RustTool -ToolName 'agent-bus'
            } $fakeDir
            (& $mod { $script:FoundDir }) | Should -BeNullOrEmpty
        } finally {
            $env:PATH = $savedPath
            if ($null -eq $savedUserProfile) { Remove-Item Env:USERPROFILE -ErrorAction SilentlyContinue } else { $env:USERPROFILE = $savedUserProfile }
            if ($null -eq $savedPcaiRoot) { Remove-Item Env:PCAI_ROOT -ErrorAction SilentlyContinue } else { $env:PCAI_ROOT = $savedPcaiRoot }
            & $mod {
                param($OldCache, $OldToolPaths, $OldSearchPaths)
                $script:RustToolCache = $OldCache
                $script:ToolPaths = $OldToolPaths
                $script:SearchPaths = $OldSearchPaths
            } $savedCache $savedToolPaths $savedSearchPaths
        }

        Mock Get-RustToolPath { return $sameNamedDir } -ModuleName PC-AI.Acceleration -ParameterFilter { $ToolName -eq 'agent-bus' }
        $status = @(Get-RustToolStatus -Tool 'agent-bus')
        $status.Count | Should -Be 1
        $status[0].Available | Should -BeFalse
        $status[0].Version | Should -BeNullOrEmpty
    }
}
