#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }
<#
    Why these tests exist: the PATH policy decides which binary every shell and agent runs, and a wrong
    rewrite of the registry value can break every tool at once. Each Context pins one failure that the
    audit and the repair plan must catch, using temporary directories and injected directory probes so no
    test reads or writes the real PATH. Policy: Docs/MACHINE_PATH_POLICY.md. Code: Tools/SystemScripts/Machine.
#>

BeforeAll {
    $machineDir = Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine'
    Import-Module (Join-Path $machineDir 'MachinePath.psm1') -Force
    $script:Ctx = [pscustomobject]@{ UserHome = 'C:\Users\tester'; CargoHome = 'T:\Cargo'; LocalAppData = 'C:\Users\tester\AppData\Local'; SystemRoot = 'C:\Windows' }
    $script:Policy = Read-MachinePathPolicy -Path (Join-Path $machineDir 'machine-path.policy.json') -Context $script:Ctx
    $script:AllExist = { param($p) $true }
}

Describe 'Canonical PC-AI checkout' {
    # Protects: installing and using the tools after removing the former directory junction.
    # Detects: PATH entries and executable defaults that still require the retired checkout spelling.
    # Needs: only tracked source files. Never runs boot, device or repair commands.
    # Breadcrumb: Tools/SystemScripts/Machine/machine-path.policy.json and docs/MACHINE_PATH_POLICY.md.
    It 'resolves checkout paths without a compatibility junction' {
        $script:Policy.UserPathHead | Should -Contain 'C:\codedev\PC-AI\bin'
        $root = Join-Path $PSScriptRoot '../..'
        $paths = @(
            'Config/nvidia-software-registry.json'
            'Native/pcai_core/pcai_media/examples/gen_image.rs'
            'Tests/Benchmarks/Invoke-ProfileTests.ps1'
            'Tools/Get-RustAnalyzerStatus.ps1'
            'Tools/Initialize-ThunderboltLink.ps1'
            'Tools/Install-CloudClientBootGating.ps1'
            'Tools/Invoke-JanusGpuSmoke.ps1'
            'Tools/Repair-CloudCacheMount.ps1'
            'Tools/Restore-DrivesToInternal.ps1'
            'Tools/Start-CloudClientsAfterVHDX.ps1'
            'Tools/SystemScripts/Machine/machine-path.policy.json'
        )
        $inputs = @(Get-ChildItem -LiteralPath (Join-Path $root 'Tools/InputDiagnostics') -File -Filter '*.ps1')
        $inputs.Count | Should -BeGreaterThan 0
        foreach ($source in (@($paths | ForEach-Object { Join-Path $root $_ }) + $inputs.FullName)) {
            $text = Get-Content -LiteralPath $source -Raw -ErrorAction Stop
            [regex]::IsMatch($text, '(?i)codedev[\\/]+PC_AI(?![A-Za-z0-9_-])') | Should -BeFalse -Because $source
        }
    }
}

Describe 'Resolve-MachinePathEntry' {
    It 'expands USERPROFILE to the real profile, not the redirected one' {
        # Why: in an agent home $env:USERPROFILE points into AgentHomes; the registry entry means the real profile.
        $old = $env:USERPROFILE
        try {
            $env:USERPROFILE = 'C:\Agent\home'
            Resolve-MachinePathEntry -Entry '%USERPROFILE%\bin' -Context $script:Ctx | Should -Be 'C:\Users\tester\bin'
        } finally { $env:USERPROFILE = $old }
    }
    It 'expands 8.3 short names and parent segments so two spellings of one directory are duplicates' {
        # Why: dtm-work lists C:\PROGRA~1\CMake\bin and C:\Program Files\CMake\bin side by side; they are one directory.
        (Resolve-MachinePathEntry -Entry 'C:\PROGRA~1' -Context $script:Ctx) | Should -Be 'C:\Program Files'
        (Resolve-MachinePathEntry -Entry 'C:\Windows\System32\..\System32' -Context $script:Ctx) | Should -Be 'C:\Windows\System32'
    }
    It 'does not forbid the bin directory of the CARGO_HOME in use' {
        # Why: when CARGO_HOME is unset the canonical home is ~/.cargo, so ~/.cargo/bin is required, not forbidden.
        $ctx = [pscustomobject]@{ UserHome = 'C:\Users\tester'; CargoHome = 'C:\Users\tester\.cargo'; LocalAppData = 'C:\Users\tester\AppData\Local'; SystemRoot = 'C:\Windows' }
        $pol = Read-MachinePathPolicy -Path (Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine\machine-path.policy.json') -Context $ctx
        $pol.ForbiddenEntries | Should -Not -Contain 'C:\Users\tester\.cargo\bin'
    }
    It 'reads the policy and builds the context when CARGO_HOME is on a drive that is not mounted' {
        # Why: CARGO_HOME lives on T: on the fleet, but a host can run this audit with that drive absent (an unmounted
        # VHD, a hosted CI runner). Join-Path validates the drive and threw DriveNotFound, so the whole policy failed to
        # load. The letter is picked at run time so the test means the same thing on every host.
        $mounted = @(Get-PSDrive -PSProvider FileSystem | ForEach-Object { $_.Name.ToUpperInvariant() })
        $free = [char[]]('QRSUVWXYZ'.ToCharArray()) | Where-Object { $mounted -notcontains [string]$_ } | Select-Object -First 1
        if (-not $free) { Set-ItResult -Skipped -Because 'every candidate drive letter is mounted on this host'; return }
        $cargo = "${free}:\Cargo"
        $ctx = Get-MachinePathContext -UserHome 'C:\Users\tester' -CargoHome $cargo
        $ctx.CargoHome | Should -Be $cargo
        $pol = Read-MachinePathPolicy -Path (Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine\machine-path.policy.json') -Context $ctx
        $pol.ForbiddenEntries | Should -Not -Contain "$cargo\bin"
        Resolve-MachinePathEntry -Entry "$cargo\bin" -Context $ctx | Should -Be "$cargo\bin"
    }
    It 'puts no user directory on the machine PATH of dtm-super-nuc' {
        # Why: #611 added ~/.cargo/bin to dtm-super-nuc's machine PATH because its ssh sessions lost the user PATH. The cause
        # was Win32-OpenSSH#2474 (see the PATH-SHRINK tests), not the user PATH, so the extra machine entry, which every
        # elevated process then searches, is no longer needed.
        $policyPath = Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine\machine-path.policy.json'
        $pol = Read-MachinePathPolicy -Path $policyPath -Context $script:Ctx -HostName 'dtm-super-nuc'
        $pol.MachineAdditions | Should -BeNullOrEmpty
        $pol.UserPathHead | Should -Not -BeNullOrEmpty -Because 'no keepOrder: the normal head block still applies'
        # Positive control: dtm-work's override, which serves its services and predates #611, still loads.
        (Read-MachinePathPolicy -Path $policyPath -Context $script:Ctx -HostName 'dtm-work').MachineAdditions | Should -Be @('T:\Cargo\bin')
    }
    It 'strips quotes and a trailing backslash but keeps a drive root' {
        Resolve-MachinePathEntry -Entry '"C:\Tools\"' -Context $script:Ctx | Should -Be 'C:\Tools'
        Resolve-MachinePathEntry -Entry 'C:\' -Context $script:Ctx | Should -Be 'C:\'
    }
}

Describe 'Test-MachinePathEntries' {
    It 'flags dead, duplicate, cross-scope duplicate, forbidden, relative and USERPROFILE entries' {
        $dead = { param($p) $p -ne 'C:\Gone' }
        $f = Test-MachinePathEntries -UserEntries @('C:\Gone', 'C:\Tools', 'c:\tools\', '%USERPROFILE%\bin', 'relative\dir', 'C:\Users\tester\.cargo\bin') `
            -MachineEntries @('C:\Windows', 'C:\Tools') -Policy $script:Policy -Context $script:Ctx -DirectoryExists $dead
        $codes = $f.Code
        $codes | Should -Contain 'PATH-DEAD'
        $codes | Should -Contain 'PATH-DUP'
        ($f | Where-Object Code -eq 'PATH-DUP-CROSS').Severity | Should -Be 'Info'
        $codes | Should -Contain 'PATH-ENVREL'
        $codes | Should -Contain 'PATH-RELATIVE'
        $codes | Should -Contain 'PATH-FORBIDDEN'
    }
    It 'reports an error when a REG_SZ value contains %VAR% because it is never expanded' {
        # Why: the classic silent breakage; Windows only expands REG_EXPAND_SZ.
        $f = Test-MachinePathEntries -UserEntries @('%SystemRoot%\System32') -UserKind String -Policy $script:Policy -Context $script:Ctx -DirectoryExists $script:AllExist
        ($f | Where-Object Code -eq 'PATH-KIND').Severity | Should -Be 'Error'
    }
    It 'reports required entries that are missing' {
        $f = Test-MachinePathEntries -UserEntries @('C:\Tools') -Policy $script:Policy -Context $script:Ctx -DirectoryExists $script:AllExist
        ($f | Where-Object Code -eq 'PATH-MISSING').Subject | Should -Contain 'T:\Cargo\bin'
    }
    It 'audits an empty user PATH without errors' {
        # Why: the head-order check called [array]::FindIndex on an empty object[] with a Predicate[string]; PowerShell
        # found no overload and wrote one error per head entry. Found while auditing a machine PATH on its own (#612).
        $Policy = $script:Policy
        @($Policy.UserPathHead).Count | Should -BeGreaterThan 0 -Because 'the order check only runs when the policy has a head block'
        $errs = $null
        $f = Test-MachinePathEntries -UserEntries @() -MachineEntries @('C:\Windows') -Policy $Policy -Context $script:Ctx -DirectoryExists $script:AllExist -ErrorVariable errs -ErrorAction SilentlyContinue
        @($errs) | Should -BeNullOrEmpty
        # Positive control: the audit still ran and reports every required entry as missing.
        ($f | Where-Object Code -eq 'PATH-MISSING').Subject | Should -Contain 'T:\Cargo\bin'
    }
    It 'reports a long user PATH as a warning only' {
        # Why: #611 made a user PATH over 2047 characters an Error, on the belief that sshd drops it. That was wrong: on
        # dtm-p1gen9 (2026-12-15) the same 2063-character user PATH reached ssh sessions whole once the machine PATH
        # stopped shrinking on expansion, and an 1657-character one was still lost while it shrank. Length is a warning.
        $long = @($script:Policy.RequiredUserEntries) + @(1..60 | ForEach-Object { "C:\Tools\some-longer-directory-name-$_" })
        ($long -join ';').Length | Should -BeGreaterThan $script:Policy.LengthWarn
        $f = Test-MachinePathEntries -UserEntries $long -Policy $script:Policy -Context $script:Ctx -DirectoryExists $script:AllExist
        ($f | Where-Object Code -eq 'PATH-LEN').Severity | Should -Be 'Warn'
        @($f | Where-Object Severity -eq 'Error') | Should -BeNullOrEmpty
    }
    It 'accepts a user PATH of exactly lengthWarn characters (boundary)' {
        $head = @($script:Policy.RequiredUserEntries) -join ';'
        $pad = 'C:\' + ('p' * ($script:Policy.LengthWarn - $head.Length - 1 - 3))
        $entries = @($script:Policy.RequiredUserEntries) + @($pad)
        ($entries -join ';').Length | Should -Be $script:Policy.LengthWarn
        $f = Test-MachinePathEntries -UserEntries $entries -Policy $script:Policy -Context $script:Ctx -DirectoryExists $script:AllExist
        @($f | Where-Object Code -eq 'PATH-LEN') | Should -BeNullOrEmpty
    }
    It 'reports a machine PATH that expands shorter than its text as an error (Win32-OpenSSH#2474)' {
        # Why: Win32-OpenSSH up to 10.4.0.0p1 joins the machine and user PATH using the size of the UNEXPANDED machine
        # value. When %SystemRoot% (12 characters) expands to C:\WINDOWS (10), a NUL is left before the user PATH and every
        # ssh session loses the whole user PATH. dtm-p1gen9 and dtm-super-nuc lost it; dtm-p1gen7 and dtm-work, whose
        # machine PATH is literal, did not. Fixed upstream in PowerShell/openssh-portable#888 after that release.
        [Environment]::ExpandEnvironmentVariables('%SystemRoot%').Length | Should -BeLessThan '%SystemRoot%'.Length -Because 'the fixture must shrink'
        $f = Test-MachinePathEntries -UserEntries @($script:Policy.RequiredUserEntries) -MachineEntries @('%SystemRoot%\system32', '%SystemRoot%') -MachineKind ExpandString -Policy $script:Policy -Context $script:Ctx -DirectoryExists $script:AllExist
        $hit = @($f | Where-Object Code -eq 'PATH-SHRINK')
        $hit.Count | Should -Be 1
        $hit[0].Severity | Should -Be 'Error'
        $hit[0].Scope | Should -Be 'Machine'
        $hit[0].Message | Should -Match '2474'
        # Positive control: the same directories written out are not flagged.
        $literal = @('%SystemRoot%\system32', '%SystemRoot%') | ForEach-Object { [Environment]::ExpandEnvironmentVariables($_) }
        $f = Test-MachinePathEntries -UserEntries @($script:Policy.RequiredUserEntries) -MachineEntries $literal -MachineKind ExpandString -Policy $script:Policy -Context $script:Ctx -DirectoryExists $script:AllExist
        @($f | Where-Object Code -eq 'PATH-SHRINK') | Should -BeNullOrEmpty
    }
    It 'does not report a machine PATH whose variables expand longer' {
        # Why: only a shorter expansion leaves the NUL; %ProgramFiles% (14) expands to C:\Program Files (16) and is safe.
        [Environment]::ExpandEnvironmentVariables('%ProgramFiles%').Length | Should -BeGreaterThan '%ProgramFiles%'.Length
        $f = Test-MachinePathEntries -UserEntries @($script:Policy.RequiredUserEntries) -MachineEntries @('%ProgramFiles%\Git\cmd') -MachineKind ExpandString -Policy $script:Policy -Context $script:Ctx -DirectoryExists $script:AllExist
        @($f | Where-Object Code -eq 'PATH-SHRINK') | Should -BeNullOrEmpty
    }
    It 'keeps a long machine PATH a warning' {
        $long = @(1..60 | ForEach-Object { "C:\Tools\some-longer-directory-name-$_" })
        $f = Test-MachinePathEntries -UserEntries @($script:Policy.RequiredUserEntries) -MachineEntries $long -Policy $script:Policy -Context $script:Ctx -DirectoryExists $script:AllExist
        ($f | Where-Object Code -eq 'PATH-LEN').Scope | Should -Be 'Machine'
        @($f | Where-Object Severity -eq 'Error') | Should -BeNullOrEmpty
    }
    It 'is quiet for a clean PATH (positive control for the checks above)' {
        $clean = @($script:Policy.RequiredUserEntries) + @('C:\Tools')
        $f = Test-MachinePathEntries -UserEntries $clean -MachineEntries @('C:\Windows') -Policy $script:Policy -Context $script:Ctx -DirectoryExists $script:AllExist
        @($f | Where-Object Severity -ne 'Info') | Should -BeNullOrEmpty
    }
}

Describe 'Get-MachinePathPlan' {
    It 'puts the policy head first, removes dead, duplicate and forbidden entries, and makes user entries absolute' {
        $exists = { param($p) $p -notin 'C:\Gone' }
        $plan = Get-MachinePathPlan -UserEntries @('C:\Tools', 'C:\Gone', 'C:\Users\tester\.cargo\bin', '%USERPROFILE%\bin', 'c:\tools') `
            -MachineEntries @('C:\Windows') -Policy $script:Policy -Context $script:Ctx -DirectoryExists $exists
        $plan.UserEntries[0] | Should -Be 'C:\Users\tester\.local\bin'
        $plan.UserEntries[1] | Should -Be 'C:\Users\tester\bin'
        $plan.UserEntries | Should -Contain 'T:\Cargo\bin'
        $plan.UserEntries | Should -Not -Contain 'C:\Users\tester\.cargo\bin'
        @($plan.UserEntries | Where-Object { $_ -ieq 'C:\Tools' }).Count | Should -Be 1
        ($plan.UserEntries -join ';') | Should -Not -Match '%'
        ($plan.Removed | Where-Object Reason -eq 'dead').Entry | Should -Contain 'C:\Gone'
        ($plan.Removed | Where-Object Reason -eq 'forbidden').Entry | Should -Contain 'C:\Users\tester\.cargo\bin'
    }
    It 'does not report an entry that merely moved into the head block as removed' {
        $plan = Get-MachinePathPlan -UserEntries @('C:\Tools', 'C:\Users\tester\bin') -Policy $script:Policy -Context $script:Ctx -DirectoryExists $script:AllExist
        $plan.Removed | Where-Object { $_.Entry -like '*tester\bin' } | Should -BeNullOrEmpty
    }
    It 'removes agent-home entries the dotnet SDK appends on first run' {
        # Why: observed on dtm-p1gen9; the SDK added <agent home>\.dotnet\tools to HKCU PATH, and every agent home leaves one behind.
        $agent = 'C:\Users\tester\AppData\Local\ClaudeCode\agent-homes\abc\home\.dotnet\tools'
        $plan = Get-MachinePathPlan -UserEntries @('C:\Tools', $agent) -Policy $script:Policy -Context $script:Ctx -DirectoryExists $script:AllExist
        $plan.UserEntries | Should -Not -Contain $agent
        ($plan.Removed | Where-Object Reason -eq 'agent-home').Entry | Should -Contain $agent
        $f = Test-MachinePathEntries -UserEntries @($agent) -Policy $script:Policy -Context $script:Ctx -DirectoryExists $script:AllExist
        $f.Code | Should -Contain 'PATH-AGENTHOME'
    }
    It 'keeps a directory that is in both scopes and leaves the machine text untouched' {
        # Why: dtm-work keeps ~/bin in the machine PATH on purpose (services and sshd never see the user PATH); only same-scope duplicates go.
        # The machine entry uses %ProgramFiles%, which expands longer, so it keeps its text (see the PATH-SHRINK plan test).
        $pf = [Environment]::ExpandEnvironmentVariables('%ProgramFiles%')
        $plan = Get-MachinePathPlan -UserEntries @("$pf\OpenSSH", 'C:\Tools', 'C:\Tools') -MachineEntries @('%ProgramFiles%\OpenSSH\') -Policy $script:Policy -Context $script:Ctx -DirectoryExists $script:AllExist
        $plan.MachineEntries | Should -Contain '%ProgramFiles%\OpenSSH\'
        $plan.UserEntries | Should -Contain "$pf\OpenSSH"
        ($plan.Removed | Where-Object { $_.Scope -eq 'User' }).Entry | Should -Be @('C:\Tools')
        @($plan.Literalized) | Should -BeNullOrEmpty
    }
    It 'writes machine entries whose system variables expand shorter as literal paths' {
        # Why: this is the repair for PATH-SHRINK (Win32-OpenSSH#2474). Only system-wide variables are written out, so no
        # one user's value lands in the machine PATH; each rewritten entry must name the same directory as before.
        $old = $env:PCAI_MP_SHORT
        try {
            $env:PCAI_MP_SHORT = 'C:'
            $machine = @('%SystemRoot%\system32', '%SYSTEMROOT%\System32\OpenSSH\', '%ProgramFiles%\Git\cmd', '%PCAI_MP_SHORT%\Tools', 'C:\Literal')
            $plan = Get-MachinePathPlan -UserEntries @($script:Policy.RequiredUserEntries) -MachineEntries $machine -Policy $script:Policy -Context $script:Ctx -DirectoryExists $script:AllExist
            $sr = [Environment]::ExpandEnvironmentVariables('%SystemRoot%')
            $plan.MachineEntries | Should -Be @("$sr\system32", "$sr\System32\OpenSSH\", '%ProgramFiles%\Git\cmd', '%PCAI_MP_SHORT%\Tools', 'C:\Literal')
            @($plan.Literalized).Count | Should -Be 2
            for ($i = 0; $i -lt $machine.Count; $i++) {
                [Environment]::ExpandEnvironmentVariables($plan.MachineEntries[$i]) | Should -Be ([Environment]::ExpandEnvironmentVariables($machine[$i]))
            }
            # The non-system variable is left for the owner, so the audit still reports it.
            $f = Test-MachinePathEntries -UserEntries @($script:Policy.RequiredUserEntries) -MachineEntries $plan.MachineEntries -MachineKind ExpandString -Policy $script:Policy -Context $script:Ctx -DirectoryExists $script:AllExist
            @($f | Where-Object Code -eq 'PATH-SHRINK').Count | Should -Be 1
            # Without it, the planned machine PATH no longer shrinks.
            $f = Test-MachinePathEntries -UserEntries @($script:Policy.RequiredUserEntries) -MachineEntries @($plan.MachineEntries | Where-Object { $_ -notlike '%PCAI_MP_SHORT%*' }) -MachineKind ExpandString -Policy $script:Policy -Context $script:Ctx -DirectoryExists $script:AllExist
            @($f | Where-Object Code -eq 'PATH-SHRINK') | Should -BeNullOrEmpty
        } finally { $env:PCAI_MP_SHORT = $old }
    }
}

Describe 'Shadow and wrapper checks on real directories' {
    BeforeEach {
        $script:Mine = Join-Path $TestDrive 'mine'; $script:Sys = Join-Path $TestDrive 'sys'
        Remove-Item -LiteralPath $script:Mine, $script:Sys -Recurse -Force -ErrorAction SilentlyContinue   # TestDrive persists across tests in a Describe
        New-Item -ItemType Directory -Force -Path $script:Mine, $script:Sys | Out-Null
        $pol = [pscustomobject]@{ ManagedBinDirs = @($script:Mine); IntentionalShadows = @{ sorty = 'intended' } }
        $script:ShadowPolicy = $pol
    }
    It 'flags a name that resolves differently under user-first and machine-first composition' {
        Set-Content (Join-Path $script:Mine 'tool.exe') 'a'; Set-Content (Join-Path $script:Sys 'tool.exe') 'b'
        $f = Test-MachinePathShadows -UserDirectories @($script:Mine) -MachineDirectories @($script:Sys) -Policy $script:ShadowPolicy
        $f.Code | Should -Contain 'PATH-ORDER-DEPENDENT'
    }
    It 'does not flag an intentional override' {
        Set-Content (Join-Path $script:Mine 'sorty.exe') 'a'; Set-Content (Join-Path $script:Sys 'sorty.exe') 'b'
        $f = Test-MachinePathShadows -UserDirectories @($script:Mine) -MachineDirectories @($script:Sys) -Policy $script:ShadowPolicy -Hash
        $f | Should -BeNullOrEmpty
    }
    It 'reports different content as a mismatch and identical content as a redundant copy' {
        Set-Content (Join-Path $script:Mine 'diff.exe') 'a'; Set-Content (Join-Path $script:Sys 'diff.exe') 'b'
        Set-Content (Join-Path $script:Mine 'same.exe') 'a'; Set-Content (Join-Path $script:Sys 'same.exe') 'a'
        $f = Test-MachinePathShadows -UserDirectories @($script:Mine) -MachineDirectories @($script:Sys) -Policy $script:ShadowPolicy -Hash
        ($f | Where-Object Code -eq 'PATH-SHADOW-MISMATCH').Subject | Should -Contain 'diff'
        ($f | Where-Object Code -eq 'PATH-SHADOW-DUP').Subject | Should -Contain 'same'
    }
    It 'flags an extensionless shim that PowerShell would pick over a real exe, but not one masked by a same-dir sibling' {
        # Why: archiving gpg.cmd exposed ~/bin/gpg (a bash shim) as the first `gpg` in PowerShell, which then failed to run.
        Set-Content (Join-Path $script:Mine 'gpg') '#!/bin/bash'; Set-Content (Join-Path $script:Sys 'gpg.exe') 'x'
        Set-Content (Join-Path $script:Mine 'safe') '#!/bin/bash'; Set-Content (Join-Path $script:Mine 'safe.cmd') 'x'; Set-Content (Join-Path $script:Sys 'safe.exe') 'x'
        $f = Test-MachinePathExtensionless -Directories @($script:Mine) -AllDirectories @($script:Mine, $script:Sys)
        $f.Subject | Should -Contain (Join-Path $script:Mine 'gpg')
        $f.Subject | Should -Not -Contain (Join-Path $script:Mine 'safe')
    }
    It 'finds SHA-suffixed variants but not the canonical binaries' {
        foreach ($n in 'agent-bus.exe', 'agent-bus-http.exe', 'agent-bus-mcp.exe', 'agent-bus-2fbca7ec8812a1158df61027a41c38eb8ad65fa6.exe', 'agent-bus-http.pre-2525c4d.exe', 'agent-bus-mcp-d2d57ef.exe', 'agent-bus.exe~RF9a118f1.TMP') {
            Set-Content (Join-Path $script:Mine $n) 'x'
        }
        $names = @(Get-MachineVariantFile -Directory $script:Mine | ForEach-Object { Split-Path $_ -Leaf })
        $names | Should -Contain 'agent-bus-2fbca7ec8812a1158df61027a41c38eb8ad65fa6.exe'
        $names | Should -Contain 'agent-bus-http.pre-2525c4d.exe'
        $names | Should -Contain 'agent-bus-mcp-d2d57ef.exe'
        $names | Should -Not -Contain 'agent-bus.exe'
        $names | Should -Not -Contain 'agent-bus-http.exe'
        $names | Should -Not -Contain 'agent-bus-mcp.exe'
    }
    It 'flags a wrapper whose every target is missing, ignores URLs, and flags USERPROFILE paths that exist only in the real profile' {
        $real = Join-Path $TestDrive 'realhome'; $agent = Join-Path $TestDrive 'agenthome'
        New-Item -ItemType Directory -Force -Path (Join-Path $real 'tools'), $agent | Out-Null
        Set-Content (Join-Path $real 'tools\x.exe') 'x'
        $ctx = [pscustomobject]@{ UserHome = $real }
        Set-Content (Join-Path $script:Mine 'dead.cmd') '@echo off', 'Z:\definitely\missing\thing.exe %*'
        Set-Content (Join-Path $script:Mine 'url.cmd') '@echo off', 'echo get https://example.com/cli/install.ps1'
        Set-Content (Join-Path $script:Mine 'home.cmd') '@echo off', '"%USERPROFILE%\tools\x.exe" %*'
        $f = Test-MachinePathWrappers -Directories @($script:Mine) -Context $ctx -AgentHome $agent
        ($f | Where-Object Code -eq 'PATH-WRAPPER-DEAD').Subject | Should -Contain (Join-Path $script:Mine 'dead.cmd')
        ($f | Where-Object Subject -like '*url.cmd') | Should -BeNullOrEmpty
        ($f | Where-Object Code -eq 'PATH-WRAPPER-ENVREL').Subject | Should -Contain (Join-Path $script:Mine 'home.cmd')
    }
}

Describe 'Resolution baseline' {
    It 'reports LOST, MOVED, GAINED and CONTENT and stays quiet for unchanged rows' {
        $b = @(
            [pscustomobject]@{ Command = 'a'; Winner = 'C:\x\a.exe'; Hash = '1' }, [pscustomobject]@{ Command = 'b'; Winner = 'C:\x\b.exe'; Hash = '1' },
            [pscustomobject]@{ Command = 'c'; Winner = $null; Hash = $null }, [pscustomobject]@{ Command = 'd'; Winner = 'C:\x\d.exe'; Hash = '1' },
            [pscustomobject]@{ Command = 'e'; Winner = 'C:\x\e.exe'; Hash = '1' })
        $a = @(
            [pscustomobject]@{ Command = 'a'; Winner = $null; Hash = $null }, [pscustomobject]@{ Command = 'b'; Winner = 'C:\y\b.exe'; Hash = '1' },
            [pscustomobject]@{ Command = 'c'; Winner = 'C:\y\c.exe'; Hash = '2' }, [pscustomobject]@{ Command = 'd'; Winner = 'C:\x\d.exe'; Hash = '2' },
            [pscustomobject]@{ Command = 'e'; Winner = 'C:\x\e.exe'; Hash = '1' })
        $d = Compare-MachineResolutionBaseline -Before $b -After $a
        ($d | Where-Object Command -eq 'a').Status | Should -Be 'LOST'
        ($d | Where-Object Command -eq 'b').Status | Should -Be 'MOVED'
        ($d | Where-Object Command -eq 'c').Status | Should -Be 'GAINED'
        ($d | Where-Object Command -eq 'd').Status | Should -Be 'CONTENT'
        $d | Where-Object Command -eq 'e' | Should -BeNullOrEmpty
    }
    It 'resolves the first PATHEXT match in directory order' {
        $one = Join-Path $TestDrive 'one'; $two = Join-Path $TestDrive 'two'
        New-Item -ItemType Directory -Force -Path $one, $two | Out-Null
        Set-Content (Join-Path $one 'zz.cmd') 'x'; Set-Content (Join-Path $two 'zz.exe') 'x'
        Resolve-MachineCommand -Name 'zz' -Directories @($one, $two) | Should -Be (Join-Path $one 'zz.cmd')
        Resolve-MachineCommand -Name 'nonexistent-zz' -Directories @($one, $two) | Should -BeNullOrEmpty
    }
}

Describe 'Get-MachinePathPreview' {
    # Why: on 2026-12-26 the dry run on dtm-p1gen7 listed duplicates only, and applying it moved .local\bin before bin,
    # which changed the program behind 25 of 106 commands. Detects a dry run that is silent about order or its effect.
    BeforeAll {
        $script:First = Join-Path $TestDrive 'preview-a'; $script:Second = Join-Path $TestDrive 'preview-b'; $script:SysDir = Join-Path $TestDrive 'preview-sys'
        New-Item -ItemType Directory -Force -Path $script:First, $script:Second, $script:SysDir | Out-Null
        foreach ($d in $script:First, $script:Second) { Set-Content (Join-Path $d 'tool.exe') 'x'; Set-Content (Join-Path $d 'both.exe') 'x' }
        Set-Content (Join-Path $script:SysDir 'both.exe') 'x'; Set-Content (Join-Path $script:First 'only.exe') 'x'
        $script:Ask = { param($User, $Planned, $Machine = @($script:SysDir), $PlannedMachine = $Machine) Get-MachinePathPreview -UserEntries $User -MachineEntries $Machine -PlannedUserEntries $Planned -PlannedMachineEntries $PlannedMachine -Commands 'tool', 'both', 'only' -Context $script:Ctx }
    }
    It 'reports a new order and the command it moves, but not one that the machine PATH decides' {
        $p = & $script:Ask @($script:First, $script:Second) @($script:Second, $script:First)
        $p.UserReordered | Should -BeTrue
        $p.Changes.Count | Should -Be 1
        "$($p.Changes[0].Status) $($p.Changes[0].Command) $($p.Changes[0].After)" | Should -Be "MOVED tool $(Join-Path $script:Second 'tool.exe')"
    }
    It 'is quiet when only a duplicate goes (positive control for a harmless plan)' {
        $p = & $script:Ask @($script:First, $script:Second, "$($script:First)\") @($script:First, $script:Second)
        $p.UserReordered | Should -BeFalse
        $p.Changes.Count | Should -Be 0
    }
    It 'reports commands that would be lost, also with an empty plan' {
        $p = & $script:Ask @($script:First) @() @() @()
        ($p.Changes | Where-Object Status -eq 'LOST').Command | Should -Be @('tool', 'both', 'only')
    }
    It 'reports a script that only PowerShell would start, moved and lost' {
        # cmd.exe starts tool.exe in both orders, but PowerShell takes tool.ps1 where that directory comes first.
        $wrap = Join-Path $TestDrive 'preview-ps1'; $exe = Join-Path $TestDrive 'preview-exe'; New-Item -ItemType Directory -Force -Path $wrap, $exe | Out-Null
        Set-Content (Join-Path $wrap 'tool.ps1') 'x'; Set-Content (Join-Path $wrap 'only.ps1') 'x'; Set-Content (Join-Path $exe 'tool.exe') 'x'
        $p = & $script:Ask @($wrap, $exe) @($exe, $wrap)
        "$($p.Changes.Count) $($p.Changes[0].Status) $($p.Changes[0].Command) $($p.Changes[0].Shell)" | Should -Be '1 MOVED tool PowerShell'
        $p = & $script:Ask @($wrap, $exe) @($exe)
        ($p.Changes | Where-Object Command -eq 'only').Status | Should -Be 'LOST'
        $p = & $script:Ask @($wrap) @() @() @()
        ($p.Changes | Sort-Object Command | ForEach-Object { "$($_.Status) $($_.Command) $($_.Shell)" }) | Should -Be @('LOST only PowerShell', 'LOST tool PowerShell')
    }
    It 'is printed by the dry run' {
        # The live PATH is only read. The line is there whatever the count is.
        $out = & pwsh -NoProfile -NonInteractive -File (Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine\Repair-MachinePath.ps1') -SkipArchive -SkipWrappers 2>&1 | Out-String
        $out | Should -Match 'commands that would start another program: \d+ of \d+'
        $out | Should -Match 'Dry run\.'
    }
}

Describe 'Get-MachineBuildJobCap' {
    # Why: the synchronizer persisted eight build jobs everywhere, overriding the NUC and dtm-work profiles that cap native builds at two.
    BeforeAll {
        $script:Prof = Join-Path $TestDrive 'profiles'; New-Item -ItemType Directory -Force -Path $script:Prof | Out-Null
        '{ "hostName": "capped-host", "buildPolicy": { "maxNativeBuildJobs": 2 } }' | Set-Content (Join-Path $script:Prof 'capped-host.json')
        '{ "hostName": "free-host" }' | Set-Content (Join-Path $script:Prof 'free-host.json')
        'not json' | Set-Content (Join-Path $script:Prof 'broken.json')
    }
    It 'honours the cap of the matching host profile only' {
        Get-MachineBuildJobCap -HostName 'CAPPED-HOST' -ProfileDirectories @($script:Prof) | Should -Be 2
        Get-MachineBuildJobCap -HostName 'free-host' -ProfileDirectories @($script:Prof) | Should -Be 8
        Get-MachineBuildJobCap -HostName 'unknown-host' -ProfileDirectories @($script:Prof) | Should -Be 8
    }
    It 'never raises the default and ignores unreadable profiles' {
        Get-MachineBuildJobCap -HostName 'capped-host' -ProfileDirectories @($script:Prof) -Default 1 | Should -Be 1
        Get-MachineBuildJobCap -HostName 'x' -ProfileDirectories @((Join-Path $TestDrive 'missing')) | Should -Be 8
    }

    # Protects: Gen9 native builds from consuming all interactive workstation headroom.
    # Detects: missing or ineffective Gen9 profile, or a profile applied to an unrelated host.
    # Needs: the checked-in profiles and MachinePath.psm1. The synchronizer consumes this selector.
    It 'caps Gen9 native builds with the profiles used by machine synchronization' {
        $profiles = Join-Path $PSScriptRoot '../../Config/machine-profiles'
        Get-MachineBuildJobCap -HostName 'DTM-P1GEN9' -ProfileDirectories @($profiles) | Should -Be 2
        Get-MachineBuildJobCap -HostName 'unprofiled-test-host' -ProfileDirectories @($profiles) | Should -Be 8
    }

    # Protects: host-specific build caps in service and agent processes.
    # Detects: a missing process variable silently applying the default job count.
    # Needs: a temporary machine profile and a Windows PowerShell 7 process.
    # Breadcrumb: Tools/SystemScripts/Machine/MachinePath.psm1
    It 'defaults to the actual host when COMPUTERNAME is absent' {
        $hostProfile = @{ hostName = [Environment]::MachineName; buildPolicy = @{ maxNativeBuildJobs = 2 } }
        $hostProfile | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $script:Prof 'current-host.json')
        $previous = $env:COMPUTERNAME
        try {
            $env:COMPUTERNAME = $null
            Get-MachineBuildJobCap -ProfileDirectories @($script:Prof) | Should -Be 2
        } finally { $env:COMPUTERNAME = $previous }
    }
}

Describe 'Machine PATH entry points use the local host identity' {
    # Protects: fleet audit attribution and the sync plan in restricted process environments.
    # Detects: an empty or incorrect host in the JSON audit or dry-run output.
    # Needs: PowerShell 7 on Windows and read access to PATH registry values.
    # Breadcrumb: Tools/SystemScripts/Machine/Test-MachinePath.ps1 and Sync-MachineEnvironment.ps1
    It 'reports the actual machine when COMPUTERNAME has been overridden' {
        $machineDir = Resolve-Path (Join-Path $PSScriptRoot '../../Tools/SystemScripts/Machine')
        $PSNativeCommandUseErrorActionPreference = $false
        $previous = $env:COMPUTERNAME
        try {
            $env:COMPUTERNAME = 'example.invalid'
            $audit = & (Join-Path $PSHOME 'pwsh.exe') -NoProfile -File (Join-Path $machineDir 'Test-MachinePath.ps1') -Format Json -NoHash | ConvertFrom-Json
            $LASTEXITCODE | Should -BeIn @(0, 1, 2)
            $audit.Host | Should -Be ([Environment]::MachineName)
            $plan = & (Join-Path $PSHOME 'pwsh.exe') -NoProfile -File (Join-Path $machineDir 'Sync-MachineEnvironment.ps1') -DryRun
            $LASTEXITCODE | Should -Be 0
            $plan | Should -Contain "Dry run for $([Environment]::MachineName): nothing is written."
        } finally { $env:COMPUTERNAME = $previous }
    }
}

Describe 'Get-MachineReferenceCorpus' {
    # Why: an incomplete reference search must not look like "nothing references this file" (codex review of PR 343, P1).
    BeforeEach {
        $script:Cfg = Join-Path $TestDrive 'cfg.json'; Set-Content $script:Cfg 'C:\Users\x\bin\tool.exe'
        $script:Ok = { @('') }
    }
    It 'collects text from files and providers and reports no failures when everything is readable' {
        $c = Get-MachineReferenceCorpus -Files @($script:Cfg, (Join-Path $TestDrive 'optional-missing.json')) -Directories @() -TaskProvider { @('task C:\a\b.exe') } -ServiceProvider $script:Ok -ProcessProvider $script:Ok
        $c.Failures.Count | Should -Be 0
        $c.Text | Should -Match 'c:\\users\\x\\bin\\tool\.exe'
        $c.Text | Should -Match 'task c:\\a\\b\.exe'
    }
    It 'reads task actions that have no Execute property (COM handlers) instead of failing the whole search' {
        # Why: found on dtm-p1gen9 the first time the search ran fail-closed; strict mode made a handler action throw.
        $tasks = @(
            [pscustomobject]@{ Actions = @([pscustomobject]@{ Execute = 'C:\a\b.exe'; Arguments = '-x' }) },
            [pscustomobject]@{ Actions = @([pscustomobject]@{ ClassId = '{abc}' }) }
        )
        @(Get-MachineTaskActionText -Task $tasks) | Should -Be @('C:\a\b.exe -x')
    }
    It 'reports a failure for each provider that throws' {
        $c = Get-MachineReferenceCorpus -Files @() -Directories @() -TaskProvider { throw 'access denied' } -ServiceProvider { throw 'rpc unavailable' } -ProcessProvider $script:Ok
        $c.Failures.Count | Should -Be 2
        ($c.Failures -join ' ') | Should -Match 'access denied'
    }
    It 'reports a failure for a file that exists but cannot be read' {
        $locked = [IO.File]::Open($script:Cfg, 'Open', 'ReadWrite', 'None')
        try { $c = Get-MachineReferenceCorpus -Files @($script:Cfg) -Directories @() -TaskProvider $script:Ok -ServiceProvider $script:Ok -ProcessProvider $script:Ok }
        finally { $locked.Dispose() }
        $c.Failures.Count | Should -Be 1
    }
}

Describe 'Sync-MachineEnvironment.ps1 safety contract' {
    # Why: write-capable session scripts must offer -DryRun and --help that prove no side effects (AGENTS.md), and PATH must be
    # planned from the CARGO_HOME the script selects, not the one it started with.
    BeforeAll {
        $script:Sync = (Resolve-Path (Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine\Sync-MachineEnvironment.ps1')).Path
        $script:SyncText = Get-Content $script:Sync -Raw
    }
    It '-DryRun leaves HKCU environment, PATH and the backup directory untouched' {
        $snap = { $k = Get-Item -LiteralPath 'HKCU:\Environment'; ($k.GetValueNames() | Sort-Object | ForEach-Object { "$_=$($k.GetValue($_, $null, 'DoNotExpandEnvironmentNames'))" }) -join "`n" }
        $before = & $snap
        $bk = Join-Path (Get-MachinePathContext).UserHome '.machine\backups'
        $stamp = { if (Test-Path $bk) { [string](Get-ChildItem $bk -Force -Recurse -ErrorAction SilentlyContinue | Measure-Object LastWriteTimeUtc -Maximum).Maximum + '|' + @(Get-ChildItem $bk -Force -Recurse -ErrorAction SilentlyContinue).Count } else { 'absent' } }
        $bkBefore = & $stamp
        $out = & (Get-Command pwsh).Source -NoProfile -File $script:Sync -DryRun 2>&1 | Out-String
        $LASTEXITCODE | Should -Be 0
        $out | Should -Match 'Dry run'
        & $snap | Should -Be $before
        & $stamp | Should -Be $bkBefore
    }
    It '-h and --help print usage and exit 0 without side effects' {
        foreach ($flag in '-h', '--help') {
            $out = & (Get-Command pwsh).Source -NoProfile -File $script:Sync $flag 2>&1 | Out-String
            $LASTEXITCODE | Should -Be 0
            $out | Should -Match '-DryRun'
        }
    }
    It 'rebuilds the PATH context after CARGO_HOME is selected' {
        $envLoop = $script:SyncText.IndexOf('$canonicalEnv.GetEnumerator()')
        $rebuild = $script:SyncText.IndexOf('Get-MachinePathContext -CargoHome $cargoHome')
        $envLoop | Should -BeGreaterThan 0
        $rebuild | Should -BeGreaterThan $envLoop
        $script:SyncText.LastIndexOf('Read-MachinePathPolicy') | Should -BeGreaterThan $rebuild
    }
    It 'does not hard-code the build job count' {
        $script:SyncText | Should -Not -Match "'CARGO_BUILD_JOBS'\s*=\s*'8'"
        $script:SyncText | Should -Not -Match "'MAKEFLAGS'\s*=\s*'-j8'"
    }

    # Protects: staged Poppler tools run beside their DLLs while unrelated PATH ordering survives.
    # Detects: a newer incomplete bundle winning, a second complete PATH bundle, or split executable links returning.
    # Needs: temporary staged file names and the real PATH planner. No registry writes or native tools.
    # Breadcrumb: Tools/SystemScripts/Machine/Sync-MachineEnvironment.ps1
    It 'appends a usable staged Poppler directory once and leaves legacy links alone' {
        $profile = Join-Path $TestDrive 'profile'
        $staging = Join-Path $profile 'bin\pdf-tools'
        $complete = Join-Path $staging 'poppler-25.11.0-bin'
        $incomplete = Join-Path $staging 'poppler-26.2.0-bin'
        foreach ($directory in $complete, $incomplete) {
            New-Item -Path $directory -ItemType Directory -Force | Out-Null
            foreach ($name in 'pdftotext.exe', 'pdftoppm.exe', 'poppler.dll') {
                New-Item -Path (Join-Path $directory $name) -ItemType File | Out-Null
            }
        }
        New-Item -Path (Join-Path $complete 'lcms2.dll') -ItemType File | Out-Null

        $ast = [System.Management.Automation.Language.Parser]::ParseFile($script:Sync, [ref]$null, [ref]$null)
        $functions = $ast.FindAll({
            param($node)
            $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
                $node.Name -in 'Find-StagedPopplerBin', 'Get-SyncMachinePathPlan'
        }, $false)
        $functions.Count | Should -Be 2
        foreach ($function in $functions) { . ([scriptblock]::Create($function.Extent.Text)) }

        $ctx = Get-MachinePathContext -UserHome $profile -CargoHome (Join-Path $TestDrive 'cargo')
        $policy = Read-MachinePathPolicy -Path (Join-Path (Split-Path $script:Sync) 'machine-path.policy.json') -Context $ctx
        $policy.UserPathHead = @()
        $policy.RequiredUserEntries = @()
        $original = @((Join-Path $TestDrive 'Tools'), (Join-Path $TestDrive 'OtherTools'))
        New-Item -Path $original -ItemType Directory | Out-Null
        $plan = Get-SyncMachinePathPlan -UserEntries $original -Policy $policy -Context $ctx
        $plan.StagedPopplerBin | Should -Be $complete
        ($plan.UserEntries -join ';') | Should -Be (($original + @($complete)) -join ';')
        $again = Get-SyncMachinePathPlan -UserEntries $plan.UserEntries -Policy $policy -Context $ctx
        $again.StagedPopplerBin | Should -BeNullOrEmpty
        ($again.UserEntries -join ';') | Should -Be ($plan.UserEntries -join ';')

        $installed = Join-Path $TestDrive 'WinGetPoppler'
        Copy-Item -LiteralPath $complete -Destination $installed -Recurse
        $userPlan = Get-SyncMachinePathPlan -UserEntries ($original + @($installed)) -Policy $policy -Context $ctx
        $userPlan.StagedPopplerBin | Should -BeNullOrEmpty
        ($userPlan.UserEntries -join ';') | Should -Be (($original + @($installed)) -join ';')
        $machinePlan = Get-SyncMachinePathPlan -UserEntries $original -MachineEntries @($installed) -Policy $policy -Context $ctx
        $machinePlan.StagedPopplerBin | Should -BeNullOrEmpty
        ($machinePlan.UserEntries -join ';') | Should -Be ($original -join ';')
        $policy.RequiredUserEntries | Should -BeNullOrEmpty
        $script:SyncText | Should -Not -Match '\$pdfExe|Restored pdf-tools hardlink'
    }
}


Describe 'Test-MachineShimReplacement' {
    # Why: a bash shim whose target exists is only redundant if the command still resolves to that target once the shim is gone;
    # the target need not be on PATH (codex review of PR 343, round 2, P2).
    It 'accepts a shim when the first remaining candidate is its target, whatever the slash style or case' {
        Test-MachineShimReplacement -Target 'C:/Program Files/GnuPG/bin/gpg.exe' -Candidate @('C:\program files\gnupg\bin\gpg.exe', 'C:\other\gpg.exe') | Should -BeTrue
    }
    It 'rejects a shim whose target is not on PATH or loses to another command' {
        Test-MachineShimReplacement -Target 'D:/tools/jq.exe' -Candidate @() | Should -BeFalse
        Test-MachineShimReplacement -Target 'D:/tools/jq.exe' -Candidate @('C:\elsewhere\jq.exe', 'D:\tools\jq.exe') | Should -BeFalse
    }
}


Describe 'Test-MachineTextReference' {
    # Why: a hook that names a binary as $env:USERPROFILE\bin\x.exe, $env:HOME\... or %HOME%\... was not seen as a reference, so the
    # binary could be archived while still in use (codex review of PR 343, round 4, P2).
    BeforeAll {
        $script:UH = 'C:\Users\tester'
        $script:Exe = 'C:\Users\tester\bin\agent-bus-mcp-abc1234.exe'
    }
    It 'recognises every spelling of the profile-relative path, with either slash' -ForEach @(
        @{ Text = 'C:\Users\tester\bin\agent-bus-mcp-abc1234.exe' }, @{ Text = 'C:/Users/tester/bin/agent-bus-mcp-abc1234.exe' },
        @{ Text = '~/bin/agent-bus-mcp-abc1234.exe' }, @{ Text = '%USERPROFILE%\bin\agent-bus-mcp-abc1234.exe' },
        @{ Text = '%HOME%\bin\agent-bus-mcp-abc1234.exe' }, @{ Text = '$HOME/bin/agent-bus-mcp-abc1234.exe' },
        @{ Text = '$env:USERPROFILE\bin\agent-bus-mcp-abc1234.exe' }, @{ Text = '"$env:HOME/bin/agent-bus-mcp-abc1234.exe"' }
    ) {
        $corpus = $Text.Replace('\\', '\').Replace('/', '\').ToLowerInvariant()
        Test-MachineTextReference -CorpusText $corpus -Path $script:Exe -UserHome $script:UH | Should -BeTrue
    }
    It 'does not report an unrelated or merely similar path' {
        $corpus = '$env:userprofile\bin\agent-bus-mcp-other.exe c:\users\tester\bin\agent-bus.exe'
        Test-MachineTextReference -CorpusText $corpus -Path $script:Exe -UserHome $script:UH | Should -BeFalse
    }
}

Describe 'Machine scripts contain no stray control characters' {
    # Why: a Python-side escape slip put literal backspace and tab characters into directory names in Sync-MachineEnvironment.ps1,
    # so a normal run would have stopped after writing the environment variables. The dry-run tests return before that block.
    It 'has no control characters other than tab, CR and LF in <_.Name>' -ForEach @(
        Get-ChildItem (Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine') -Include *.ps1, *.psm1, *.json -File -Recurse
    ) {
        $bad = @(Get-Content -LiteralPath $_.FullName | ForEach-Object { $i = 0 } { $i++; if ($_ -match '[\x00-\x08\x0B\x0C\x0E-\x1F]') { $i } })
        $bad | Should -BeNullOrEmpty
    }
    It 'has no tab or control character inside a quoted path argument in the synchronizer' {
        $text = Get-Content -LiteralPath (Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine\Sync-MachineEnvironment.ps1') -Raw
        [regex]::Matches($text, "Join-Path\s+\S+\s+'[^'\r\n]*[\t\x00-\x1F][^'\r\n]*'").Count | Should -Be 0
        $text | Should -Not -Match "\.dotnet\tools"
    }
}


Describe 'Get-MachineFirstRemainingCandidate' {
    # Why: the surviving copy of an archived binary must be chosen from ALL remaining candidates, managed directories included.
    # On dtm-work a preserved order ~/bin;~/.local/bin;C:\Tools with a different build in ~/.local/bin would otherwise let that
    # build win after the identical ~/bin copy is archived (codex review of PR 343, round 5, P2).
    BeforeAll {
        function script:New-Cand($path) { [pscustomobject]@{ Path = $path; Ext = [IO.Path]::GetExtension($path).ToLowerInvariant() } }
        $script:Cands = @((New-Cand 'C:\Users\t\bin\x.exe'), (New-Cand 'C:\Users\t\.local\bin\x.exe'), (New-Cand 'C:\Users\t\.local\bin\x.ps1'), (New-Cand 'C:\Tools\x.exe'))
    }
    It 'returns the next runnable candidate in PATH order, including managed directories' {
        (Get-MachineFirstRemainingCandidate -Candidate $script:Cands -ExcludePath @('C:\Users\t\bin\x.exe')).Path | Should -Be 'C:\Users\t\.local\bin\x.exe'
    }
    It 'skips files that are being archived and non-runnable extensions' {
        (Get-MachineFirstRemainingCandidate -Candidate $script:Cands -ExcludePath @('C:\Users\t\bin\x.exe', 'C:\Users\t\.local\bin\x.exe')).Path | Should -Be 'C:\Tools\x.exe'
        Get-MachineFirstRemainingCandidate -Candidate $script:Cands -ExcludePath @($script:Cands.Path) | Should -BeNullOrEmpty
    }
}

Describe 'Get-MachinePathPlan required entries' {
    # Why: with keepOrder (dtm-work) the head block is empty, so a newly selected CARGO_HOME bin was never added while the legacy one
    # was removed; Sync wrote the plan directly (codex review of PR 343, round 5, P2).
    It 'appends a required entry that exists and is not on the user PATH, without reordering the rest' {
        $pol = $script:Policy.PSObject.Copy(); $pol.UserPathHead = @()
        $plan = Get-MachinePathPlan -UserEntries @('C:\Tools', 'C:\Users\tester\.local\bin', 'C:\Users\tester\bin') -Policy $pol -Context $script:Ctx -DirectoryExists $script:AllExist
        $plan.UserEntries[0] | Should -Be 'C:\Tools'
        $plan.UserEntries | Should -Contain 'T:\Cargo\bin'
        $plan.UserEntries[-1] | Should -Be 'T:\Cargo\bin'
    }
    It 'does not add a required entry whose directory does not exist, nor a second copy of one already present' {
        $pol = $script:Policy.PSObject.Copy(); $pol.UserPathHead = @()
        $noCargo = { param($p) $p -notlike 'T:\Cargo*' }
        (Get-MachinePathPlan -UserEntries @('C:\Tools') -Policy $pol -Context $script:Ctx -DirectoryExists $noCargo).UserEntries | Should -Not -Contain 'T:\Cargo\bin'
        $plan = Get-MachinePathPlan -UserEntries @('T:\Cargo\bin', 'C:\Users\tester\.local\bin', 'C:\Users\tester\bin') -Policy $pol -Context $script:Ctx -DirectoryExists $script:AllExist
        @($plan.UserEntries | Where-Object { $_ -ieq 'T:\Cargo\bin' }).Count | Should -Be 1
    }
}

Describe 'Get-GitGuardWrapperText' {
    # Why: the generated git-guard wrappers read USERPROFILE and HOME at run time, which an agent home redirects, so they fell
    # through to a checkout that may not exist (codex review of PR 343, round 5, P2).
    It 'embeds the real profile and never reads USERPROFILE or HOME at run time' -ForEach @(@{ Kind = 'ps1' }, @{ Kind = 'sh' }) {
        $text = Get-GitGuardWrapperText -Kind $Kind -UserHome 'C:\Users\tester'
        $text | Should -Not -Match '\$env:USERPROFILE|\$HOME|%USERPROFILE%'
        $text | Should -Match ([regex]::Escape($(if ($Kind -eq 'ps1') { 'C:\Users\tester\.local\share\git-guard\current\bin\git-guard' } else { 'C:/Users/tester/.local/share/git-guard/current/bin/git-guard' })))
    }
}


Describe 'Reference corpus includes surviving managed wrappers' {
    # Why: a surviving ~/bin/tool.cmd can name a versioned executable in the same directory; if wrappers are not searched the executable
    # is archived as unreferenced and the wrapper breaks while the executable-only baseline still resolves it (codex review of PR 343, round 6, P2).
    BeforeEach {
        $script:Bin = Join-Path $TestDrive 'bin'
        Remove-Item -LiteralPath $script:Bin -Recurse -Force -ErrorAction SilentlyContinue
        New-Item -ItemType Directory -Force -Path $script:Bin | Out-Null
        $script:Ok = { @('') }
    }
    It 'finds a .cmd, a .ps1 and an extensionless shim that name an executable' {
        Set-Content (Join-Path $script:Bin 'a.cmd') '@echo off', '"%~dp0agent-bus-mcp-abc1234.exe" %*'
        Set-Content (Join-Path $script:Bin 'b.ps1') '& "C:\x\bin\tool-def5678.exe" @args'
        Set-Content (Join-Path $script:Bin 'c') '#!/bin/sh', 'exec "C:/x/bin/other-0a1b2c3.exe" "$@"'
        $c = Get-MachineReferenceCorpus -Files @() -Directories @() -ManagedWrapperDirectory @($script:Bin) -TaskProvider $script:Ok -ServiceProvider $script:Ok -ProcessProvider $script:Ok
        $c.Failures.Count | Should -Be 0
        $c.Text | Should -Match 'agent-bus-mcp-abc1234\.exe'
        $c.Text | Should -Match 'tool-def5678\.exe'
        $c.Text | Should -Match 'other-0a1b2c3\.exe'
    }
    It 'expands %~dp0 and $PSScriptRoot to the wrapper directory so the absolute-path match applies' {
        Set-Content (Join-Path $script:Bin 'd.cmd') '"%~dp0rel-1111111.exe" %*'
        Set-Content (Join-Path $script:Bin 'e.ps1') '& "$PSScriptRoot\rel-2222222.exe" @args'
        $c = Get-MachineReferenceCorpus -Files @() -Directories @() -ManagedWrapperDirectory @($script:Bin) -TaskProvider $script:Ok -ServiceProvider $script:Ok -ProcessProvider $script:Ok
        Test-MachineTextReference -CorpusText $c.Text -Path (Join-Path $script:Bin 'rel-1111111.exe') -UserHome 'C:\Users\tester' | Should -BeTrue
        Test-MachineTextReference -CorpusText $c.Text -Path (Join-Path $script:Bin 'rel-2222222.exe') -UserHome 'C:\Users\tester' | Should -BeTrue
        Test-MachineTextReference -CorpusText $c.Text -Path (Join-Path $script:Bin 'rel-3333333.exe') -UserHome 'C:\Users\tester' | Should -BeFalse
    }
    It 'reports an unreadable wrapper as a failure and ignores binaries' {
        Set-Content (Join-Path $script:Bin 'locked.cmd') 'x'
        Set-Content (Join-Path $script:Bin 'big.exe') 'MZ not a wrapper'
        $locked = [IO.File]::Open((Join-Path $script:Bin 'locked.cmd'), 'Open', 'ReadWrite', 'None')
        try { $c = Get-MachineReferenceCorpus -Files @() -Directories @() -ManagedWrapperDirectory @($script:Bin) -TaskProvider $script:Ok -ServiceProvider $script:Ok -ProcessProvider $script:Ok }
        finally { $locked.Dispose() }
        $c.Failures.Count | Should -Be 1
        $c.Text | Should -Not -Match 'mz not a wrapper'
    }
}

Describe 'Get-MachineEffectivePathDirectories' {
    # Why: with -IncludeMachine the plan removes machine entries, so replacements must be chosen from the PATH as it will be after the
    # apply, not the old one: a wrapper forwarding into a directory that is about to leave PATH was archived too early (codex review of PR 343, round 6, P2).
    BeforeAll {
        $script:Plan = [pscustomobject]@{ UserEntries = @('C:\Users\tester\bin'); MachineEntries = @('C:\Windows') }
        $script:CurrentMachine = @('C:\Windows', 'C:\Program Files\Git\usr\bin')
    }
    It 'uses the planned machine entries when the machine PATH is being rewritten' {
        $d = Get-MachineEffectivePathDirectories -Plan $script:Plan -CurrentMachineEntry $script:CurrentMachine -IncludeMachine -Context $script:Ctx -DirectoryExists $script:AllExist
        $d | Should -Contain 'C:\Windows'
        $d | Should -Not -Contain 'C:\Program Files\Git\usr\bin'
        $d[0] | Should -Be 'C:\Users\tester\bin'
    }
    It 'keeps the current machine entries when the machine PATH is not touched' {
        $d = Get-MachineEffectivePathDirectories -Plan $script:Plan -CurrentMachineEntry $script:CurrentMachine -Context $script:Ctx -DirectoryExists $script:AllExist
        $d | Should -Contain 'C:\Program Files\Git\usr\bin'
    }
    It 'drops directories that do not exist and duplicates' {
        $gone = { param($p) $p -ne 'C:\Windows' }
        $d = Get-MachineEffectivePathDirectories -Plan $script:Plan -CurrentMachineEntry @('C:\Windows', 'C:\Users\tester\bin') -Context $script:Ctx -DirectoryExists $gone
        $d | Should -Not -Contain 'C:\Windows'
        @($d | Where-Object { $_ -ieq 'C:\Users\tester\bin' }).Count | Should -Be 1
    }
}

Describe 'Archive replacement must win in both cmd.exe and PowerShell' {
    # Why: with the order ~/bin;~/.local/bin;C:\Tools a surviving ~/.local/bin/tool.ps1 wins in PowerShell once ~/bin/tool.exe is archived,
    # even though cmd.exe would reach the identical C:\Tools copy (codex review of PR 343, round 7, P2).
    BeforeAll {
        function script:New-DirCand($path) { [pscustomobject]@{ Path = $path; Dir = (Split-Path $path -Parent); Ext = [IO.Path]::GetExtension($path).ToLowerInvariant() } }
        $script:Exe1 = New-DirCand 'C:\Users\t\bin\tool.exe'
        $script:Ps1 = New-DirCand 'C:\Users\t\.local\bin\tool.ps1'
        $script:Exe3 = New-DirCand 'C:\Tools\tool.exe'
    }
    It 'PowerShell picks a surviving .ps1 from an earlier directory' {
        (Get-MachineFirstRemainingCandidate -Candidate @($script:Exe1, $script:Ps1, $script:Exe3) -ExcludePath @($script:Exe1.Path) -Shell PowerShell).Path | Should -Be $script:Ps1.Path
        (Get-MachineFirstRemainingCandidate -Candidate @($script:Exe1, $script:Ps1, $script:Exe3) -ExcludePath @($script:Exe1.Path) -Shell Cmd).Path | Should -Be $script:Exe3.Path
    }
    It 'prefers a .ps1 over an .exe inside the same directory' {
        $exe = New-DirCand 'C:\Tools\tool.exe'; $ps = New-DirCand 'C:\Tools\tool.ps1'
        (Get-MachineFirstRemainingCandidate -Candidate @($exe, $ps) -Shell PowerShell).Path | Should -Be $ps.Path
    }
    It 'refuses the replacement when a surviving script would win in PowerShell' {
        Test-MachineReplacementWins -Candidate @($script:Exe1, $script:Ps1, $script:Exe3) -ExcludePath @($script:Exe1.Path) -Target $script:Exe3.Path | Should -BeFalse
    }
    It 'accepts the replacement when both shells reach the target' {
        Test-MachineReplacementWins -Candidate @($script:Exe1, $script:Exe3) -ExcludePath @($script:Exe1.Path) -Target $script:Exe3.Path | Should -BeTrue
    }
    It 'refuses when nothing remains' {
        Test-MachineReplacementWins -Candidate @($script:Exe1) -ExcludePath @($script:Exe1.Path) -Target $script:Exe3.Path | Should -BeFalse
    }
}

Describe 'Reference corpus keeps runtime-assembled wrapper references' {
    # Why: & (Join-Path $PSScriptRoot 'tool-<sha>.exe') never contains the whole path, so the sibling must be matched by file name
    # (codex review of PR 343, round 7, P2).
    BeforeEach {
        $script:Bin = Join-Path $TestDrive 'bin2'
        Remove-Item -LiteralPath $script:Bin -Recurse -Force -ErrorAction SilentlyContinue
        New-Item -ItemType Directory -Force -Path $script:Bin | Out-Null
        $script:Ok = { @('') }
    }
    It 'treats a sibling named inside a Join-Path call as referenced' {
        Set-Content (Join-Path $script:Bin 'run.ps1') "& (Join-Path `$PSScriptRoot 'tool-abc1234.exe') @args"
        Set-Content (Join-Path $script:Bin 'tool-abc1234.exe') 'MZ'
        Set-Content (Join-Path $script:Bin 'unrelated-9999999.exe') 'MZ'
        $c = Get-MachineReferenceCorpus -Files @() -Directories @() -ManagedWrapperDirectory @($script:Bin) -TaskProvider $script:Ok -ServiceProvider $script:Ok -ProcessProvider $script:Ok
        Test-MachineTextReference -CorpusText $c.Text -Path (Join-Path $script:Bin 'tool-abc1234.exe') -UserHome 'C:\Users\tester' | Should -BeTrue
        Test-MachineTextReference -CorpusText $c.Text -Path (Join-Path $script:Bin 'unrelated-9999999.exe') -UserHome 'C:\Users\tester' | Should -BeFalse
    }
    It 'does not count a wrapper as referencing itself' {
        Set-Content (Join-Path $script:Bin 'self.cmd') '@echo off', 'rem usage: self.cmd'
        $c = Get-MachineReferenceCorpus -Files @() -Directories @() -ManagedWrapperDirectory @($script:Bin) -TaskProvider $script:Ok -ServiceProvider $script:Ok -ProcessProvider $script:Ok
        Test-MachineTextReference -CorpusText $c.Text -Path (Join-Path $script:Bin 'self.cmd') -UserHome 'C:\Users\tester' | Should -BeFalse
    }
}

Describe 'Repair-MachinePath.ps1 archival is report-only by default' {
    # Why: automatic file moves were the source of every review finding from round 3 to round 7 (cmd vs PowerShell winners,
    # sibling references, relative spellings). Moves now need an explicit -ApplyArchive, and an unattended sync must never pass it.
    # The analysis stays so the report remains accurate (coordinator direction on PR 343).
    BeforeAll {
        $script:RepairPath = (Resolve-Path (Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine\Repair-MachinePath.ps1')).Path
        $script:RepairText = Get-Content $script:RepairPath -Raw
        $script:SyncText2 = Get-Content (Resolve-Path (Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine\Sync-MachineEnvironment.ps1')).Path -Raw
        $ast = [System.Management.Automation.Language.Parser]::ParseFile($script:RepairPath, [ref]$null, [ref]$null)
        $script:Params = @{}
        foreach ($p in $ast.ParamBlock.Parameters) { $script:Params[$p.Name.VariablePath.UserPath] = $p }
    }
    It 'declares -ApplyArchive as an opt-in switch with no default' {
        $script:Params.ContainsKey('ApplyArchive') | Should -BeTrue
        $script:Params['ApplyArchive'].StaticType.Name | Should -Be 'SwitchParameter'
        $script:Params['ApplyArchive'].DefaultValue | Should -BeNullOrEmpty
    }
    It 'has no code path that moves an archive candidate' {
        # Move-ToSuperseded remains only for the agent-home wrapper rewrite; archive candidates are recorded, never moved.
        $script:RepairText | Should -Not -Match 'Move-ToSuperseded -Path \$a\.Path'
        $script:RepairText | Should -Match 'archive-report-only'
    }
    It 'prints the report for each candidate with the reason it is eligible or unsafe' {
        $script:RepairText | Should -Match 'UNSAFE \(referenced'
        $script:RepairText | Should -Match 'eligible \(replacement wins in cmd and PowerShell'
        $script:RepairText | Should -Match 'REPORT ONLY'
    }
    It 'is never run by Sync-MachineEnvironment.ps1' {
        $script:SyncText2 | Should -Not -Match 'Repair-MachinePath'
        $script:SyncText2 | Should -Not -Match 'ApplyArchive'
    }
}

Describe 'Surviving extensionless shims block archival of the same-named command' {
    # Why: PowerShell lists an extensionless file as an application and fails to run a bash shim, so archiving the .cmd that used to
    # mask it exposes a broken command. The candidate must be blocked unless the shim is archived too (codex review of PR 343, round 8, P2).
    BeforeEach {
        $script:Bin = Join-Path $TestDrive 'bin3'
        Remove-Item -LiteralPath $script:Bin -Recurse -Force -ErrorAction SilentlyContinue
        New-Item -ItemType Directory -Force -Path $script:Bin | Out-Null
    }
    It 'finds a same-named extensionless file on the effective PATH' {
        Set-Content (Join-Path $script:Bin 'probe.cmd') '@echo off'
        Set-Content (Join-Path $script:Bin 'probe') '#!/usr/bin/env sh'
        $found = @(Get-MachineExtensionlessSibling -Name 'probe' -Directory @($script:Bin, (Join-Path $TestDrive 'missing')))
        $found.Count | Should -Be 1
        $found[0] | Should -Be (Join-Path $script:Bin 'probe')
    }
    It 'ignores the shim when it is itself queued for archival' {
        Set-Content (Join-Path $script:Bin 'probe') 'x'
        @(Get-MachineExtensionlessSibling -Name 'probe' -Directory @($script:Bin) -ExcludePath @((Join-Path $script:Bin 'PROBE'))).Count | Should -Be 0
    }
    It 'finds nothing when only extension-bearing files exist' {
        Set-Content (Join-Path $script:Bin 'probe.cmd') 'x'
        Set-Content (Join-Path $script:Bin 'probe.exe') 'x'
        @(Get-MachineExtensionlessSibling -Name 'probe' -Directory @($script:Bin)).Count | Should -Be 0
    }
    It 'Repair-MachinePath.ps1 blocks and reports such candidates' {
        $text = Get-Content (Resolve-Path (Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine\Repair-MachinePath.ps1')).Path -Raw
        $text | Should -Match 'Get-MachineExtensionlessSibling'
        $text | Should -Match 'archive blocked:'
    }
}

Describe 'Get-MachineBashShimTarget' {
    # Why: the shim cleanup rejected common env-based shebangs, leaving the shim in place (codex review of PR 343, round 8, P2).
    It 'accepts <Shebang>' -ForEach @(
        @{ Shebang = '#!/bin/sh' }, @{ Shebang = '#!/usr/bin/env sh' }, @{ Shebang = '#!/usr/bin/env bash' }, @{ Shebang = '#!/bin/bash -e' }
    ) {
        $t = "$Shebang`nexec `"C:/x/bin/tool.exe`" `"`$@`"`n"
        Get-MachineBashShimTarget -Text $t | Should -Be 'C:/x/bin/tool.exe'
    }
    It 'accepts CRLF line endings' {
        Get-MachineBashShimTarget -Text "#!/usr/bin/env sh`r`nexec `"C:/x/bin/tool.exe`" `"`$@`"`r`n" | Should -Be 'C:/x/bin/tool.exe'
    }
    It 'rejects text that is not a single pass-through' {
        Get-MachineBashShimTarget -Text "#!/bin/sh`necho hi`nexec `"C:/x/tool.exe`" `"`$@`"" | Should -BeNullOrEmpty
        Get-MachineBashShimTarget -Text "exec `"C:/x/tool.exe`" `"`$@`"" | Should -BeNullOrEmpty
        Get-MachineBashShimTarget -Text $null | Should -BeNullOrEmpty
    }
}

Describe 'Repair-MachinePath.ps1 refuses -ApplyArchive' {
    # Why: applied archival is deferred to a follow-up PR (docs/MACHINE_PATH_POLICY.md). The switch must fail loudly with a nonzero
    # exit before any file is read or moved, so no caller can destroy files through this script in this version (coordinator direction on PR 343).
    # The positive control proves the temp candidate IS eligible in the report, so "untouched" is meaningful.
    BeforeAll {
        $script:RepairPath2 = (Resolve-Path (Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine\Repair-MachinePath.ps1')).Path
        $script:PolicySrc = (Resolve-Path (Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine\machine-path.policy.json')).Path
        $script:Home2 = Join-Path $TestDrive 'home'
        $script:Bin2 = Join-Path $script:Home2 'bin'
        New-Item -ItemType Directory -Force -Path $script:Bin2 | Out-Null
        $script:Candidate = Join-Path $script:Bin2 'zzprobe-abc1234.exe'
        [IO.File]::WriteAllBytes($script:Candidate, [byte[]](77, 90, 1, 2, 3))
        $pol = Get-Content $script:PolicySrc -Raw | ConvertFrom-Json -AsHashtable
        $pol['managedBinDirs'] = @($script:Bin2)
        $script:Policy2 = Join-Path $TestDrive 'policy.json'
        $pol | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $script:Policy2 -Encoding utf8NoBOM
        $script:Backups2 = Join-Path $TestDrive 'backups'
        $script:Snapshot = {
            $files = @(Get-ChildItem -LiteralPath $TestDrive -Recurse -Force -File | Sort-Object FullName | ForEach-Object { "$($_.FullName)|$($_.Length)|$((Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash)" })
            $files -join "`n"
        }
    }
    # Protects: the report-only positive control demonstrates that the temp candidate is eligible.
    # Detects: an empty candidate report or a crash when a restricted launcher omits COMPUTERNAME.
    # Needs: a temp fixture and a Windows PowerShell child with COMPUTERNAME intentionally removed.
    # Breadcrumb: Tools/SystemScripts/Machine/Repair-MachinePath.ps1
    It 'positive control: the report lists the temp candidate as eligible' {
        $originalComputerName = $env:COMPUTERNAME
        try {
            $env:COMPUTERNAME = $null
            $out = & (Get-Command pwsh).Source -NoProfile -File $script:RepairPath2 -UserHome $script:Home2 -PolicyPath $script:Policy2 -BackupDir $script:Backups2 -SkipWrappers 2>&1 | Out-String
            $reportExitCode = $LASTEXITCODE
        } finally {
            $env:COMPUTERNAME = $originalComputerName
        }
        $reportExitCode | Should -Be 0
        $out | Should -Match 'zzprobe-abc1234\.exe'
        $out | Should -Match 'eligible'
        $out | Should -Match 'REPORT ONLY'
        Test-Path -LiteralPath $script:Candidate | Should -BeTrue
    }
    It '-Apply -ApplyArchive exits nonzero with the deferral message and moves nothing' {
        $before = & $script:Snapshot
        $out = & (Get-Command pwsh).Source -NoProfile -File $script:RepairPath2 -Apply -ApplyArchive -UserHome $script:Home2 -PolicyPath $script:Policy2 -BackupDir $script:Backups2 2>&1 | Out-String
        $LASTEXITCODE | Should -Not -Be 0
        $out | Should -Match 'applied archival is deferred to the follow-up PR described in docs/MACHINE_PATH_POLICY\.md'
        Test-Path -LiteralPath $script:Candidate | Should -BeTrue
        Test-Path -LiteralPath (Join-Path $script:Bin2 '.superseded') | Should -BeFalse
        Test-Path -LiteralPath $script:Backups2 | Should -BeFalse
        & $script:Snapshot | Should -Be $before
    }
    It '-ApplyArchive alone is refused too' {
        & (Get-Command pwsh).Source -NoProfile -File $script:RepairPath2 -ApplyArchive -UserHome $script:Home2 -PolicyPath $script:Policy2 2>&1 | Out-Null
        $LASTEXITCODE | Should -Not -Be 0
        Test-Path -LiteralPath $script:Candidate | Should -BeTrue
    }
}


Describe 'Sync-MachineEnvironment.ps1 does not delete command files' {
    # Why: an unattended sync cannot prove a replacement exists and a file delete is not covered by the registry backup, so stale
    # shadow shims and dangling links are reported, not removed (codex review of PR 343, round 9, P2).
    BeforeAll {
        $script:SyncText3 = Get-Content (Resolve-Path (Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine\Sync-MachineEnvironment.ps1')).Path -Raw
    }
    It 'reports stale ~/.local/bin shims instead of deleting them' {
        $script:SyncText3 | Should -Not -Match 'Remove-Item\s+-LiteralPath\s+\$stalePath'
        $script:SyncText3 | Should -Not -Match 'Removed stale shadow shim'
        $script:SyncText3 | Should -Match 'StaleShimsNotRemoved'
    }
    It 'reports dangling links instead of deleting them' {
        $script:SyncText3 | Should -Not -Match 'Removed broken link'
        $script:SyncText3 | Should -Match 'BrokenLinksNotRemoved'
    }
    It 'only removes files it immediately replaces (rustup proxy hardlinks)' {
        # Every remaining Remove-Item on a file path must be followed by the hardlink that replaces it.
        $lines = $script:SyncText3 -split "`r?`n"
        for ($i = 0; $i -lt $lines.Count; $i++) {
            if ($lines[$i] -match 'Remove-Item\s+-LiteralPath\s+\$item\.FullName') { $lines[$i + 1] | Should -Match 'New-Item\s+-ItemType\s+HardLink' }
        }
    }
}


Describe 'Get-MachinePathRevertCommand' {
    BeforeAll {
        $script:Key = 'HKCU:\Software\PcaiMachinePathTest-' + [guid]::NewGuid().ToString('N')
        New-Item -Path $script:Key -Force | Out-Null
        Set-ItemProperty -LiteralPath $script:Key -Name Path -Value 'C:\before' -Type String
    }
    AfterAll { Remove-Item -LiteralPath $script:Key -Recurse -Force -ErrorAction SilentlyContinue }
    # Protects the rollback command from Tools/SystemScripts/Machine/MachinePath.psm1.
    # Both cases detect parent-shell expansion of $l and the second also exercises apostrophe quoting.
    # Needs PowerShell 7 on Windows and write access to a scratch HKCU:\Software key.
    It 'restores the value when the printed line is pasted into PowerShell' -ForEach @(
        @{ Dir = 'plain' }, @{ Dir = "it's here" }
    ) {
        $d = Join-Path $TestDrive $Dir
        New-Item -ItemType Directory -Force -Path $d | Out-Null
        $bak = Join-Path $d 'host.user.path.bak-abc'
        Set-Content -LiteralPath $bak -Value @('kind=ExpandString', '%USERPROFILE%\bin;C:\Tools') -Encoding utf8NoBOM
        Set-ItemProperty -LiteralPath $script:Key -Name Path -Value 'C:\changed' -Type String
        $line = Get-MachinePathRevertCommand -BackupFile $bak -RegistryPath $script:Key
        $line | Should -Match '^pwsh -NoProfile -Command '''
        $line | Should -Not -Match '-Command "'
        $pasteScript = Join-Path $d 'paste-revert-command.ps1'
        Set-Content -LiteralPath $pasteScript -Value $line -NoNewline -Encoding utf8NoBOM
        & $pasteScript
        $LASTEXITCODE | Should -Be 0
        (Get-Item -LiteralPath $script:Key).GetValue('Path', $null, 'DoNotExpandEnvironmentNames') | Should -Be '%USERPROFILE%\bin;C:\Tools'
    }
    It 'is what Repair-MachinePath.ps1 prints, in both places' {
        $text = Get-Content (Resolve-Path (Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine\Repair-MachinePath.ps1')).Path -Raw
        ([regex]::Matches($text, 'Get-MachinePathRevertCommand')).Count | Should -Be 2
        $text | Should -Not -Match 'Command "\$l='
    }
}

Describe 'Sync-MachineEnvironment.ps1 links cargo binaries from the selected CARGO_HOME only' {
    # Why: hardlinking from a legacy ~/.cargo\bin into ~/bin, which precedes the canonical cargo bin on PATH, would let an older copy
    # override the current install when another CARGO_HOME was selected (codex review of PR 343, round 10, P2).
    It 'derives the link source from $cargoHome, not a hard-coded ~/.cargo' {
        $text = Get-Content (Resolve-Path (Join-Path $PSScriptRoot '..\..\Tools\SystemScripts\Machine\Sync-MachineEnvironment.ps1')).Path -Raw
        $text | Should -Match '\$cargoBinDir\s*=\s*Join-Path\s+\$cargoHome\s+''bin'''
        $text | Should -Not -Match '\$cargoBinDir\s*=\s*Join-Path\s+\$UserHomeReal\s+''\.cargo\\bin'''
    }
}
