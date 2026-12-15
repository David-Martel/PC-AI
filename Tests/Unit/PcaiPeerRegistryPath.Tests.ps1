# Controls for where the peer registry (thunderbolt-peers.json) lives and for the shipped example files.
# The registry holds real fleet addressing, so it is never a repository file: callers pass a path, set
# PCAI_TB_REGISTRY, or use the per-OS default outside the repository (owner policy 2026-12-10). The repository ships
# only Config/thunderbolt-peers.example.json and Config/usb4-peer-network.example.json, with documentation values.
# Pure functions, temporary directories and in-process environment changes only: no host state changes.
# Native counterpart: Native/pcai_core/pcai_tb_cli/tests/example_config_guard.rs and src/identity.rs tests.
# Docs: docs/networking/ssh-resolution.md (registry location), docs/usb4/peer-networking.md.

BeforeDiscovery {
    $root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
    $script:CopyCases = @(
        @{ Name = 'Drivers module'; File = Join-Path $root 'Modules/PC-AI.Drivers/Private/Resolve-PcaiPeerRegistryPath.ps1' }
        @{ Name = 'Network module'; File = Join-Path $root 'Modules/PC-AI.Network/Private/Endpoint-Helpers.ps1' }
        @{ Name = 'Tools library'; File = Join-Path $root 'Tools/SystemScripts/Networking/Resolve-PcaiPeerRegistryPath.ps1' }
        @{ Name = 'Link-health script'; File = Join-Path $root 'Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1' }
    )
}

BeforeAll {
    $script:RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
    $script:ExampleRegistry = Join-Path $script:RepoRoot 'Config/thunderbolt-peers.example.json'
    $script:ExamplePolicy = Join-Path $script:RepoRoot 'Config/usb4-peer-network.example.json'
    # Discovery-time variables are not visible to It blocks, so the drift test rebuilds the list here.
    $script:CopyFiles = @(
        'Modules/PC-AI.Drivers/Private/Resolve-PcaiPeerRegistryPath.ps1'
        'Modules/PC-AI.Network/Private/Endpoint-Helpers.ps1'
        'Tools/SystemScripts/Networking/Resolve-PcaiPeerRegistryPath.ps1'
        'Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1'
    ) | ForEach-Object { Join-Path $script:RepoRoot $_ }

    # Runs Resolve-PcaiPeerRegistryPath exactly as one copy defines it, without leaving its functions behind.
    function Invoke-ResolverCopy {
        param([string]$File, [hashtable]$Arguments)
        & {
            param($File, $Arguments)
            . $File
            Resolve-PcaiPeerRegistryPath @Arguments
        } $File $Arguments
    }
    $script:FakeHome = Join-Path ([IO.Path]::GetTempPath()) 'pcai-registry-path-home'
    $script:Xdg = Join-Path ([IO.Path]::GetTempPath()) 'pcai-registry-path-xdg'
}

Describe 'Resolve-PcaiPeerRegistryPath' -Tag 'Unit', 'Portable' {
    # Protects: the location order flag, then PCAI_TB_REGISTRY, then the per-OS default, identical in every copy.
    # Detects: a copy that drifted (a repository fallback, a swapped order, an ignored variable, a trusted relative XDG path).
    # Needs: nothing but temporary paths. Breadcrumb: Modules/PC-AI.Drivers/Private/Resolve-PcaiPeerRegistryPath.ps1.
    Context 'copy <Name>' -ForEach $script:CopyCases {
        It 'prefers an explicit path over a valid environment value' {
            $env = Join-Path $TestDrive 'env.json'
            Set-Content -LiteralPath $env -Value '{}'
            $r = Invoke-ResolverCopy $File @{ ExplicitPath = 'flag.json'; EnvironmentValue = $env; HomePath = $script:FakeHome; OnWindows = $true }
            $r.Origin | Should -Be 'Flag'
            $r.Path | Should -Be 'flag.json'
        }

        It 'uses the environment value when there is no explicit path' {
            $env = Join-Path $TestDrive 'env.json'
            Set-Content -LiteralPath $env -Value '{}'
            $r = Invoke-ResolverCopy $File @{ EnvironmentValue = $env; HomePath = $script:FakeHome; OnWindows = $true }
            $r.Origin | Should -Be 'Environment'
            $r.Path | Should -Be $env
        }

        It 'fails closed when the environment value names a missing file' {
            $missing = Join-Path $TestDrive 'missing.json'
            { Invoke-ResolverCopy $File @{ EnvironmentValue = $missing; HomePath = $script:FakeHome; OnWindows = $true } } |
                Should -Throw '*PCAI_TB_REGISTRY*'
        }

        It 'defaults to ~/.machine on Windows and ignores XDG there' {
            $r = Invoke-ResolverCopy $File @{ EnvironmentValue = ''; HomePath = $script:FakeHome; XdgConfigHome = $script:Xdg; OnWindows = $true }
            $r.Origin | Should -Be 'Default'
            $r.Path | Should -Be (Join-Path (Join-Path $script:FakeHome '.machine') 'thunderbolt-peers.json')
        }

        It 'defaults to $XDG_CONFIG_HOME/pcai elsewhere, and to ~/.config/pcai when XDG is unset or relative' {
            $withXdg = Invoke-ResolverCopy $File @{ EnvironmentValue = ''; HomePath = $script:FakeHome; XdgConfigHome = $script:Xdg; OnWindows = $false }
            $withXdg.Path | Should -Be (Join-Path (Join-Path $script:Xdg 'pcai') 'thunderbolt-peers.json')
            $expected = Join-Path (Join-Path (Join-Path $script:FakeHome '.config') 'pcai') 'thunderbolt-peers.json'
            (Invoke-ResolverCopy $File @{ EnvironmentValue = ''; HomePath = $script:FakeHome; XdgConfigHome = ''; OnWindows = $false }).Path | Should -Be $expected
            (Invoke-ResolverCopy $File @{ EnvironmentValue = ''; HomePath = $script:FakeHome; XdgConfigHome = 'relative/dir'; OnWindows = $false }).Path | Should -Be $expected
        }

        It 'searches ~/.machine after the XDG path elsewhere and returns the first file that exists' {
            $machine = Join-Path (Join-Path $TestDrive '.machine') 'thunderbolt-peers.json'
            New-Item -ItemType Directory -Force (Split-Path $machine) | Out-Null
            Set-Content -LiteralPath $machine -Value '{}'
            $r = Invoke-ResolverCopy $File @{ EnvironmentValue = ''; HomePath = $TestDrive; XdgConfigHome = ''; OnWindows = $false }
            $r.Path | Should -Be $machine
            @($r.Searched).Count | Should -Be 2
            $r.Searched[1] | Should -Be $machine
            # Windows has one candidate.
            @((Invoke-ResolverCopy $File @{ EnvironmentValue = ''; HomePath = $TestDrive; OnWindows = $true }).Searched).Count | Should -Be 1
        }

        It 'returns no path when there is no home, never a repository path' {
            $r = Invoke-ResolverCopy $File @{ EnvironmentValue = ''; HomePath = ''; XdgConfigHome = ''; OnWindows = $true }
            $r.Path | Should -BeNullOrEmpty
        }

        It 'puts the default for this process outside the repository checkout' {
            $r = Invoke-ResolverCopy $File @{ EnvironmentValue = '' }
            if ($r.Path) { $r.Path.StartsWith($script:RepoRoot, [StringComparison]::OrdinalIgnoreCase) | Should -BeFalse }
        }
    }

    # Protects: that the four copies stay the same code. Detects: an edit applied to one copy only.
    # Needs: the repository files. Breadcrumb: the four files listed in the function's .DESCRIPTION.
    It 'keeps the function body identical across every copy' {
        $bodies = foreach ($file in $script:CopyFiles) {
            $tokens = $null; $errors = $null
            $ast = [System.Management.Automation.Language.Parser]::ParseFile($file, [ref]$tokens, [ref]$errors)
            $fn = $ast.Find({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Resolve-PcaiPeerRegistryPath' }, $true)
            $fn | Should -Not -BeNullOrEmpty -Because "$file must define Resolve-PcaiPeerRegistryPath"
            $null = [System.Management.Automation.Language.Parser]::ParseInput($fn.Body.Extent.Text, [ref]$tokens, [ref]$errors)
            ($tokens | Where-Object { $_.Kind -ne 'Comment' -and $_.Kind -ne 'NewLine' } | ForEach-Object { $_.Text }) -join ' '
        }
        $bodies.Count | Should -Be 4
        @($bodies | Select-Object -Unique).Count | Should -Be 1
    }
}

Describe 'Peer registry consumers use the resolver, not a repository file' -Tag 'Unit', 'Portable' {
    BeforeDiscovery {
        $script:Rows = @(
            'Modules/PC-AI.Drivers/Public/Get-ThunderboltPeerIdentity.ps1'
            'Modules/PC-AI.Drivers/Public/Invoke-ThunderboltPeerLifecycle.ps1'
            'Modules/PC-AI.Network/Private/Endpoint-Helpers.ps1'
            'Tools/Invoke-ThunderboltNetworking.ps1'
            'Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1'
            'Tools/SystemScripts/Networking/Invoke-ThunderboltLinuxPeer.ps1'
            'Tools/SystemScripts/Networking/Invoke-ThunderboltStartup.ps1'
            'Tools/SystemScripts/Networking/Configure-ThunderboltSwitchRoutes.ps1'
        )
    }

    # Protects: the owner rule that no code reads a registry from the checkout. Detects: Config/thunderbolt-peers.json
    # (the tracked registry this change removed) or a $repoRoot/$PSScriptRoot-relative Config path coming back.
    # Needs: the repository files. Breadcrumb: Resolve-PcaiPeerRegistryPath.
    It 'has no reference to Config/thunderbolt-peers.json in <_>' -ForEach $script:Rows {
        $text = Get-Content -LiteralPath (Join-Path $script:RepoRoot $_) -Raw
        $text | Should -Not -Match 'Config[\\/]+thunderbolt-peers\.json'
    }

    # Protects: the Apply-mode trust gate in Invoke-PcaiLinkHealth. Detects: PCAI_TB_REGISTRY (user-controlled) being
    # honoured when the run changes the host. Needs: a temporary file. Breadcrumb: Resolve-PcaiRegistryPath.
    It 'ignores PCAI_TB_REGISTRY in Apply mode and honours it in Observe mode' {
        $file = Join-Path $TestDrive 'env-registry.json'
        Set-Content -LiteralPath $file -Value '{}'
        $saved = $env:PCAI_TB_REGISTRY
        try {
            $env:PCAI_TB_REGISTRY = $file
            & {
                . (Join-Path $script:RepoRoot 'Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1')
                (Resolve-PcaiRegistryPath -Configured $null -RunMode 'Observe') | Should -Be (Resolve-Path -LiteralPath $file).Path
                (Resolve-PcaiRegistryPath -Configured $null -RunMode 'Apply') | Should -Not -Be (Resolve-Path -LiteralPath $file).Path
            }
        } finally {
            $env:PCAI_TB_REGISTRY = $saved
        }
    }

    # Protects: the documented order, configured registryPath before PCAI_TB_REGISTRY. Detects: the shared resolver
    # throwing on a stale environment variable before a valid configured file is considered, which aborted link-health
    # observation (codex and gemini review of #537). Also pins that, with nothing configured, a stale variable still
    # fails closed. Needs: a temporary file. Breadcrumb: Resolve-PcaiRegistryPath.
    It 'uses a valid configured registry even when PCAI_TB_REGISTRY names a missing file' {
        $configured = Join-Path $TestDrive 'configured-registry.json'
        Set-Content -LiteralPath $configured -Value '{}'
        $saved = $env:PCAI_TB_REGISTRY
        try {
            $env:PCAI_TB_REGISTRY = Join-Path $TestDrive 'does-not-exist.json'
            & {
                . (Join-Path $script:RepoRoot 'Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1')
                (Resolve-PcaiRegistryPath -Configured $configured -RunMode 'Observe') | Should -Be (Resolve-Path -LiteralPath $configured).Path
                (Resolve-PcaiRegistryPath -Configured $configured -RunMode 'Apply') | Should -Be (Resolve-Path -LiteralPath $configured).Path
                { Resolve-PcaiRegistryPath -Configured $null -RunMode 'Observe' } | Should -Throw '*PCAI_TB_REGISTRY does not name a regular file*'
            }
        } finally {
            $env:PCAI_TB_REGISTRY = $saved
        }
    }
}

Describe 'Shipped example files' -Tag 'Unit', 'Portable' {
    # Protects: that the registry example is usable, not only clean. Detects: an example sanitised into a shape the
    # PowerShell reader no longer accepts. Needs: the example file. Breadcrumb: Get-ThunderboltPeerIdentity -RegistryPath.
    It 'loads the registry example through Get-ThunderboltPeerIdentity' {
        . (Join-Path $script:RepoRoot 'Modules/PC-AI.Drivers/Private/Resolve-PcaiPeerRegistryPath.ps1')
        . (Join-Path $script:RepoRoot 'Modules/PC-AI.Drivers/Private/Get-PcaiOwnedUlaPrefix.ps1')
        . (Join-Path $script:RepoRoot 'Modules/PC-AI.Drivers/Private/Get-PcaiPairwiseIPv4Pool.ps1')
        . (Join-Path $script:RepoRoot 'Modules/PC-AI.Drivers/Public/Get-ThunderboltPeerIdentity.ps1')
        $id = Get-ThunderboltPeerIdentity -ComputerName 'dtm-p1gen9' -PeerComputerName 'dtm-p1gen7' -RegistryPath $script:ExampleRegistry
        $id.IsKnownFleetPeer | Should -BeTrue
        $id.RegistryPath | Should -Be $script:ExampleRegistry
        $id.ShortUla | Should -Not -BeNullOrEmpty
        $id.PairwiseIPv4.SubnetPrefix | Should -Match '^172\.31\.2[45][0-9]\.\d+/30$'
    }

    # Protects: that the USB4 policy example passes the policy validator the installer uses.
    # Detects: values swapped for ones the validator rejects (it requires RFC 1918 transport addresses and fc00::/7 ULAs).
    # Needs: the example file. Breadcrumb: Assert-Usb4NetworkPolicy in Invoke-Usb4PeerNetwork.ps1.
    It 'passes Assert-Usb4NetworkPolicy for the USB4 peer policy example' {
        . (Join-Path $script:RepoRoot 'Tools/SystemScripts/Networking/Invoke-Usb4PeerNetwork.ps1')
        $policy = Get-Content -LiteralPath $script:ExamplePolicy -Raw | ConvertFrom-Json -AsHashtable
        { Assert-Usb4NetworkPolicy -Policy $policy -CurrentHost $policy.hostName } | Should -Not -Throw
    }

    # Protects: the gitignore rule that keeps a real registry out of a commit. Detects: the rule being dropped.
    # Needs: the repository's .gitignore. Breadcrumb: .gitignore.
    It 'ignores a real Config/thunderbolt-peers.json' {
        (Get-Content -LiteralPath (Join-Path $script:RepoRoot '.gitignore')) | Should -Contain '/Config/thunderbolt-peers.json'
    }
}

Describe 'Default registry search order shared with pcai-tb' -Tag 'Unit', 'Portable' {
    BeforeDiscovery {
        $fixturePath = Join-Path (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path 'Native/pcai_core/pcai_tb_cli/tests/fixtures/registry-default-order.json'
        $script:OrderCases = foreach ($c in (Get-Content -LiteralPath $fixturePath -Raw | ConvertFrom-Json).cases) {
            foreach ($copy in @('Modules/PC-AI.Drivers/Private/Resolve-PcaiPeerRegistryPath.ps1', 'Modules/PC-AI.Network/Private/Endpoint-Helpers.ps1', 'Tools/SystemScripts/Networking/Resolve-PcaiPeerRegistryPath.ps1', 'Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1')) {
                @{ Case = $c; Name = $c.name; Copy = $copy }
            }
        }
    }

    # Protects: that the PowerShell resolvers and pcai-tb search the same default paths in the same order and pick
    # the same file. The cases live in one fixture that Rust (identity.rs default_registry_order_matches_the_shared_fixture)
    # reads too: Linux with only ~/.machine resolves to it, with both present resolves to XDG, with neither it keeps the
    # first path (where a writer creates the registry) and reports nothing found. Detects either language drifting.
    # Needs: temporary directories. Breadcrumb: Native/pcai_core/pcai_tb_cli/tests/fixtures/registry-default-order.json.
    It '<Name> (<Copy>)' -ForEach $script:OrderCases {
        $root = Join-Path $TestDrive ([guid]::NewGuid().ToString('N'))
        $fakeHome = Join-Path $root 'home'; $xdg = Join-Path $root 'xdg'
        New-Item -ItemType Directory -Force $fakeHome, $xdg | Out-Null
        $norm = { param($t) ($t -replace '\\', '/') }
        $expand = { param($t) $t.Replace('{HOME}', (& $norm $fakeHome)).Replace('{XDG}', (& $norm $xdg)) }
        $expected = @($Case.candidates | ForEach-Object { & $expand $_ })
        $args1 = @{ EnvironmentValue = ''; HomePath = $fakeHome; OnWindows = [bool]$Case.windows }
        if ($Case.xdg) { $args1.XdgConfigHome = $xdg } else { $args1.XdgConfigHome = '' }
        $probe = Invoke-ResolverCopy (Join-Path $script:RepoRoot $Copy) $args1
        @($probe.Searched | ForEach-Object { & $norm $_ }) | Should -Be $expected
        foreach ($i in @($Case.present)) {
            $file = $probe.Searched[[int]$i]
            New-Item -ItemType Directory -Force (Split-Path $file) | Out-Null
            Set-Content -LiteralPath $file -Value '{}'
        }
        $r = Invoke-ResolverCopy (Join-Path $script:RepoRoot $Copy) $args1
        & $norm $r.Path | Should -Be $expected[[int]$Case.selected]
        # "Nothing found" is the case where the chosen path does not exist.
        (-not (Test-Path -LiteralPath $r.Path -PathType Leaf)) | Should -Be ([bool]$Case.warns)
    }
}

Describe 'Get-ThunderboltPeerIdentity registry warning' -Tag 'Unit', 'Portable' {
    # Protects: that a missing default registry is announced once and names where it looked, while an explicit path
    # stays quiet. Detects a silent fall-back to built-in defaults. Needs: a temporary empty home, no environment
    # variable. Breadcrumb: Get-ThunderboltPeerIdentity.
    It 'warns once, naming the searched paths, when no default registry exists' {
        $saved = $env:PCAI_TB_REGISTRY; $savedHome = $env:HOME
        try {
            Remove-Item Env:PCAI_TB_REGISTRY -ErrorAction SilentlyContinue
            . (Join-Path $script:RepoRoot 'Modules/PC-AI.Drivers/Private/Resolve-PcaiPeerRegistryPath.ps1')
            . (Join-Path $script:RepoRoot 'Modules/PC-AI.Drivers/Private/Get-PcaiOwnedUlaPrefix.ps1')
            . (Join-Path $script:RepoRoot 'Modules/PC-AI.Drivers/Private/Get-PcaiPairwiseIPv4Pool.ps1')
            . (Join-Path $script:RepoRoot 'Modules/PC-AI.Drivers/Public/Get-ThunderboltPeerIdentity.ps1')
            # A fresh import has never set the flag. Leaving it unset (not $false) is what proves the strict-mode read is safe.
            Remove-Variable -Name PcaiNoRegistryWarned -Scope Script -ErrorAction SilentlyContinue
            $empty = Join-Path $TestDrive 'empty-home'; New-Item -ItemType Directory -Force $empty | Out-Null
            Mock Resolve-PcaiPeerRegistryPath { [pscustomobject]@{ Path = (Join-Path $empty '.machine/thunderbolt-peers.json'); Origin = 'Default'; Searched = @((Join-Path $empty '.machine/thunderbolt-peers.json')) } }
            $first = Get-ThunderboltPeerIdentity -ComputerName 'dtm-p1gen9' 3>&1
            $warnings = @($first | Where-Object { $_ -is [System.Management.Automation.WarningRecord] })
            $warnings.Count | Should -Be 1
            $warnings[0].Message | Should -BeLike '*No peer registry found*Searched:*thunderbolt-peers.json*'
            (@(Get-ThunderboltPeerIdentity -ComputerName 'dtm-p1gen9' 3>&1) | Where-Object { $_ -is [System.Management.Automation.WarningRecord] }).Count | Should -Be 0
            # An explicit path never warns, even when the file is absent.
            Remove-Variable -Name PcaiNoRegistryWarned -Scope Script -ErrorAction SilentlyContinue
            Mock Resolve-PcaiPeerRegistryPath { [pscustomobject]@{ Path = 'missing.json'; Origin = 'Flag'; Searched = @('missing.json') } }
            (@(Get-ThunderboltPeerIdentity -ComputerName 'dtm-p1gen9' -RegistryPath 'missing.json' 3>&1) | Where-Object { $_ -is [System.Management.Automation.WarningRecord] }).Count | Should -Be 0
        } finally { $env:PCAI_TB_REGISTRY = $saved }
    }
}

Describe 'Get-PcaiOwnedUlaPrefix' -Tag 'Unit', 'Portable' {
    BeforeAll { . (Join-Path $script:RepoRoot 'Modules/PC-AI.Drivers/Private/Get-PcaiOwnedUlaPrefix.ps1') }

    # Protects: the route-ownership boundary. The registry ulaPrefix decides which /128 routes
    # Invoke-ThunderboltPeerLifecycle may withdraw, so only three hextets inside fd00::/8 are accepted, as in pcai-tb.
    # Detects: a short, long or non-ULA prefix being trusted (it would claim a wider part of the routing table), and a
    # good prefix or an absent one being refused. Needs: nothing. Breadcrumb: identity.rs validate_ula_prefix.
    It 'accepts a three-hextet fd00::/8 prefix and returns it lower-cased' {
        Get-PcaiOwnedUlaPrefix -Registry ([pscustomobject]@{ ulaPrefix = 'FD00:DB8:1' }) | Should -BeExactly 'fd00:db8:1'
    }

    It 'falls back to the built-in default when the registry sets no prefix' {
        Get-PcaiOwnedUlaPrefix -Registry ([pscustomobject]@{ schemaVersion = 1 }) | Should -BeExactly 'fd00:7462:7032'
        Get-PcaiOwnedUlaPrefix -Registry $null | Should -BeExactly 'fd00:7462:7032'
    }

    It 'refuses <Prefix>' -ForEach @(
        @{ Prefix = 'fd00' }, @{ Prefix = 'fd00:db8' }, @{ Prefix = 'fd00:db8:1:2' }, @{ Prefix = 'fd00::1' },
        @{ Prefix = 'fd00:db8:1::' }, @{ Prefix = '2001:db8:1' }, @{ Prefix = 'fc00:db8:1' }, @{ Prefix = 'fe80:0:0' },
        @{ Prefix = 'fd00:db8:zz' }, @{ Prefix = 'fd00:db8:12345' }
    ) {
        { Get-PcaiOwnedUlaPrefix -Registry ([pscustomobject]@{ ulaPrefix = $Prefix }) } | Should -Throw '*ulaPrefix*'
    }
}
