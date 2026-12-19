#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

BeforeAll {
    $repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
    . (Join-Path $repoRoot 'Tools/PcaiNativeBuildFlags.ps1')
    $tokens = $null
    $errors = $null
    $ast = [Management.Automation.Language.Parser]::ParseFile((Join-Path $repoRoot 'Build.ps1'), [ref]$tokens, [ref]$errors)
    if ($errors.Count) { throw 'Build script must parse before flag verification.' }
    $function = $ast.Find({param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Get-DotnetPublishDefaults'}, $true)
    . ([scriptblock]::Create($function.Extent.Text))
}

Describe 'Explicit native CPU build flag selection' {
    BeforeEach {
        $script:OriginalRustFlags = $env:RUSTFLAGS
        $script:OriginalEncodedFlags = $env:CARGO_ENCODED_RUSTFLAGS
        $script:OriginalUnits = $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS
        $NuGetConfigPath = $null
        $script:OriginalCacheEnvironment = @{}
        foreach ($name in @('SCCACHE_DISABLE','CCACHE_DISABLE','RUSTC_WRAPPER','CMAKE_C_COMPILER_LAUNCHER','CMAKE_CXX_COMPILER_LAUNCHER','CMAKE_GENERATOR')) {
            $script:OriginalCacheEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        }
        $env:RUSTFLAGS = $null
        $env:CARGO_ENCODED_RUSTFLAGS = $null
        $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = $null
    }
    AfterEach {
        $env:RUSTFLAGS = $script:OriginalRustFlags
        $env:CARGO_ENCODED_RUSTFLAGS = $script:OriginalEncodedFlags
        $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = $script:OriginalUnits
        foreach ($entry in $script:OriginalCacheEnvironment.GetEnumerator()) {
            [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, 'Process')
        }
    }

    It 'adds native tuning only when explicitly invoked and records the host' {
        $env:RUSTFLAGS | Should -BeNullOrEmpty
        $result = Enable-PcaiNativeBuildOptimization
        $env:RUSTFLAGS | Should -BeExactly '-C target-cpu=native'
        $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS | Should -BeExactly '1'
        $result.CpuTarget | Should -BeExactly 'native'
        $result.Host | Should -BeExactly ([Environment]::MachineName)
        $result.Architecture | Should -BeExactly ([Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture.ToString())
    }

    It 'retains an explicitly selected portable CPU and unrelated flags' {
        $env:RUSTFLAGS = '-D warnings -C target-cpu=x86-64-v2 -C opt-level=2'
        $result = Enable-PcaiNativeBuildOptimization
        $env:RUSTFLAGS | Should -BeExactly '-D warnings -C target-cpu=x86-64-v2 -C opt-level=2'
        $result.CpuTarget | Should -BeExactly 'x86-64-v2'
    }

    It 'is idempotent rather than appending repeated CPU switches' {
        $env:RUSTFLAGS = '-D warnings'
        $null = Enable-PcaiNativeBuildOptimization
        $first = $env:RUSTFLAGS
        $null = Enable-PcaiNativeBuildOptimization
        $env:RUSTFLAGS | Should -BeExactly $first
        $env:RUSTFLAGS | Should -BeExactly '-D warnings -C target-cpu=native'
    }

    It 'uses encoded flag precedence without corrupting argument boundaries' {
        $env:RUSTFLAGS = '-C target-cpu=ignored-by-cargo'
        $original = @('-C', 'link-arg=C:/directory with spaces/target-cpu=unrelated/object.lib')
        $env:CARGO_ENCODED_RUSTFLAGS = $original -join [char]31
        $result = Enable-PcaiNativeBuildOptimization
        $env:CARGO_ENCODED_RUSTFLAGS.Split([char]31) | Should -Be (@($original) + @('-C', 'target-cpu=native'))
        $env:RUSTFLAGS | Should -BeExactly '-C target-cpu=ignored-by-cargo'
        $result.CpuTarget | Should -BeExactly 'native'
    }

    It 'preserves an encoded explicit CPU target across repeated requests' {
        $original = @('-C', 'target-cpu=x86-64', '-D', 'warnings') -join [char]31
        $env:CARGO_ENCODED_RUSTFLAGS = $original
        $null = Enable-PcaiNativeBuildOptimization
        $result = Enable-PcaiNativeBuildOptimization
        $env:CARGO_ENCODED_RUSTFLAGS | Should -BeExactly $original
        $result.CpuTarget | Should -BeExactly 'x86-64'
    }

    It 'disables inherited compiler wrappers without changing the build generator' {
        $env:SCCACHE_DISABLE = '0'
        $env:CCACHE_DISABLE = '0'
        $env:RUSTC_WRAPPER = 'sccache'
        $env:CMAKE_C_COMPILER_LAUNCHER = 'ccache'
        $env:CMAKE_CXX_COMPILER_LAUNCHER = 'ccache'
        $env:CMAKE_CUDA_COMPILER_LAUNCHER = 'sccache'
        $env:CMAKE_GENERATOR = 'Ninja'
        Disable-PcaiBuildCompilerCaches
        $env:SCCACHE_DISABLE | Should -BeExactly '1'
        $env:CCACHE_DISABLE | Should -BeExactly '1'
        $env:RUSTC_WRAPPER | Should -BeNullOrEmpty
        $env:CMAKE_C_COMPILER_LAUNCHER | Should -BeNullOrEmpty
        $env:CMAKE_CXX_COMPILER_LAUNCHER | Should -BeNullOrEmpty
        $env:CMAKE_CUDA_COMPILER_LAUNCHER | Should -BeNullOrEmpty
        $env:CMAKE_GENERATOR | Should -BeExactly 'Ninja'
    }

    It 'sets CARGO_INCREMENTAL=0 when sccache is enabled and honors explicit opt-out and DisableCache' {
        $repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
        . (Join-Path $repoRoot 'Tools/Initialize-CacheEnvironment.ps1')
        $origInc = $env:CARGO_INCREMENTAL
        $origAllow = $env:PCAI_ALLOW_INCREMENTAL_WITH_SCCACHE
        $origCuda = $env:CMAKE_CUDA_COMPILER_LAUNCHER
        try {
            Mock Get-Command {
                param($Name)
                if ($Name -eq 'sccache') { [pscustomobject]@{ Name = 'sccache'; Source = 'sccache.exe' } }
                else { $null }
            }
            $env:CARGO_INCREMENTAL = $null
            $env:PCAI_ALLOW_INCREMENTAL_WITH_SCCACHE = $null
            $env:SCCACHE_DISABLE = '0'
            $res = Initialize-CacheEnvironment -Quiet
            $res.SccacheEnabled | Should -BeTrue
            $res.CargoIncrementalDisabled | Should -BeTrue
            $env:CARGO_INCREMENTAL | Should -BeExactly '0'

            $env:CARGO_INCREMENTAL = '1'
            $env:PCAI_ALLOW_INCREMENTAL_WITH_SCCACHE = '1'
            $resOptOut = Initialize-CacheEnvironment -Quiet
            $resOptOut.CargoIncrementalDisabled | Should -BeFalse
            $env:CARGO_INCREMENTAL | Should -BeExactly '1'

            $env:CMAKE_CUDA_COMPILER_LAUNCHER = 'sccache'
            $resDis = Initialize-CacheEnvironment -DisableCache -Quiet
            $resDis.SccacheEnabled | Should -BeFalse
            $env:SCCACHE_DISABLE | Should -BeExactly '1'
            $env:CCACHE_DISABLE | Should -BeExactly '1'
            $env:CMAKE_CUDA_COMPILER_LAUNCHER | Should -BeNullOrEmpty
        } finally {
            $env:CARGO_INCREMENTAL = $origInc
            $env:PCAI_ALLOW_INCREMENTAL_WITH_SCCACHE = $origAllow
            $env:CMAKE_CUDA_COMPILER_LAUNCHER = $origCuda
        }
    }

    It 'resolves machine build job caps from Config/machine-profiles without overriding callers or inventing unknown caps' {
        $origJobs = $env:CARGO_BUILD_JOBS
        try {
            $fixtureRoot = Join-Path $TestDrive 'machine-policy-repo'
            $profileDir = Join-Path $fixtureRoot 'Config\machine-profiles'
            New-Item -ItemType Directory -Path $profileDir -Force | Out-Null
            '{"hostName":"fixture-host","buildPolicy":{"maxNativeBuildJobs":6,"source":"test"}}' |
                Set-Content -LiteralPath (Join-Path $profileDir 'fixture-host.json') -Encoding UTF8
            '{"hostName":"bad-host","buildPolicy":{"maxNativeBuildJobs":999,"source":"invalid"}}' |
                Set-Content -LiteralPath (Join-Path $profileDir 'bad-host.json') -Encoding UTF8

            # Applies cap when unset.
            $env:CARGO_BUILD_JOBS = $null
            $applied = Resolve-PcaiMachineBuildJobs -RepoRoot $fixtureRoot -HostName 'FIXTURE-HOST' -Apply
            $applied.MaxNativeBuildJobs | Should -Be 6
            $applied.Applied | Should -BeTrue
            $applied.PreservedExisting | Should -BeFalse
            $env:CARGO_BUILD_JOBS | Should -BeExactly '6'

            # Preserves explicit caller override.
            $env:CARGO_BUILD_JOBS = '1'
            $preserved = Resolve-PcaiMachineBuildJobs -RepoRoot $fixtureRoot -HostName 'fixture-host' -Apply
            $preserved.Applied | Should -BeFalse
            $preserved.PreservedExisting | Should -BeTrue
            $env:CARGO_BUILD_JOBS | Should -BeExactly '1'

            # Unknown host stays null without mutating env.
            $env:CARGO_BUILD_JOBS = $null
            $unknown = Resolve-PcaiMachineBuildJobs -RepoRoot $fixtureRoot -HostName 'no-such-host' -Apply
            $unknown.MaxNativeBuildJobs | Should -BeNullOrEmpty
            $unknown.Applied | Should -BeFalse
            $env:CARGO_BUILD_JOBS | Should -BeNullOrEmpty

            # Invalid/out-of-range cap is ignored.
            $bad = Resolve-PcaiMachineBuildJobs -RepoRoot $fixtureRoot -HostName 'bad-host' -Apply
            $bad.MaxNativeBuildJobs | Should -BeNullOrEmpty
            $bad.Applied | Should -BeFalse
            $env:CARGO_BUILD_JOBS | Should -BeNullOrEmpty

            # Real repo profile check (dtm-p1gen9 = 2).
            $repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
            $gen9 = Resolve-PcaiMachineBuildJobs -RepoRoot $repoRoot -HostName 'dtm-p1gen9'
            $gen9.MaxNativeBuildJobs | Should -Be 2
        } finally {
            $env:CARGO_BUILD_JOBS = $origJobs
        }
    }

    It 'does not infer a private NuGet configuration when none was selected' {
        $NuGetConfigPath = $null
        @(Get-DotnetPublishDefaults -Configuration Release) | Where-Object { $_ -match 'RestoreConfigFile|configfile' } | Should -BeNullOrEmpty
    }

    It 'passes a selected private restore file as one MSBuild property argument' {
        $NuGetConfigPath = Join-Path $TestDrive 'private config.xml'
        Set-Content -LiteralPath $NuGetConfigPath -Value '<configuration />'
        $arguments = @(Get-DotnetPublishDefaults -Configuration Release)
        $arguments | Should -Contain "-p:RestoreConfigFile=$NuGetConfigPath"
        $arguments | Should -Not -Contain '--configfile'
    }

    It 'rejects a missing or directory restore configuration before invoking dotnet' {
        $NuGetConfigPath = Join-Path $TestDrive 'missing-config.xml'
        { Get-DotnetPublishDefaults -Configuration Release } | Should -Throw '*not a file*'
        $NuGetConfigPath = $TestDrive
        { Get-DotnetPublishDefaults -Configuration Release } | Should -Throw '*not a file*'
    }
}
