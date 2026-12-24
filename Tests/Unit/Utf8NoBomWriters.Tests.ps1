#Requires -Modules Pester

<#
.SYNOPSIS
    Guards the module writers of machine-read files against emitting a UTF-8 byte-order mark.

.DESCRIPTION
    Why these tests exist: [System.Text.Encoding]::UTF8 carries a BOM preamble, so
    File.WriteAllText(path, text, [Text.Encoding]::UTF8) puts EF BB BF at the start of the file.
    PowerShell's ConvertFrom-Json tolerates that, but serde_json and other strict parsers reject
    it, and an ini-style file such as .wslconfig should start with its first section header. TODO.md section 1d
    records the same defect in Set-LLMConfig, which silently disabled the FunctionGemma tool
    schema. These writers were the same pattern left over from that sweep.

    The behavioural tests run each writer against TestDrive and read the raw first bytes. A control
    file written with the BOM encoding proves the byte check can fail. The static guard scans
    Modules\ and Tools\ so a new BOM writer cannot slip back in; its scanner has its own positive
    control.

    Tags: the behavioural tests are tagged Windows, not Portable. They run Windows-only writers
    (Optimize-WSLConfig reads $env:USERPROFILE and Win32_OperatingSystem through Get-CimInstance),
    and this repository does not make Windows code portable to satisfy a Linux run (CLAUDE.md,
    "Platform scope"). The static guard only parses source text, so it is tagged Portable and the
    file is listed in Tests/linux-ci-pester.txt, which runs only the Portable tests on Linux.

    Related: TODO.md section 1d (Config Encoding), Modules/PC-AI.LLM/Public/Set-LLMConfig.ps1
    (the reference fix).
#>

BeforeAll {
    $script:RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path

    # Collects WriteAllText/WriteAllLines/AppendAllText calls whose arguments name [Text.Encoding]::UTF8.
    function Get-BomWriterCall {
        param([string]$Source, [string]$Label)
        $errors = $null
        $ast = [System.Management.Automation.Language.Parser]::ParseInput($Source, [ref]$null, [ref]$errors)
        $calls = $ast.FindAll({
            param($n)
            $n -is [System.Management.Automation.Language.InvokeMemberExpressionAst] -and
            $n.Member.Extent.Text -in 'WriteAllText', 'WriteAllLines', 'AppendAllText'
        }, $true)
        foreach ($c in $calls) {
            $callArgs = @($c.Arguments)
            if ($callArgs.Count -ge 3 -and $callArgs[-1].Extent.Text -match '(?i)Encoding\]::UTF8$') {
                [pscustomobject]@{ File = $Label; Line = $c.Extent.StartLineNumber; Content = $callArgs[1].Extent.Text }
            }
        }
    }
}

Describe 'UTF-8 writers of machine-read files do not emit a BOM' -Tag 'Unit', 'Windows' {
    BeforeAll {
        $script:Accent   = [string][char]0x00E9   # non-ASCII payload: proves text still round-trips as UTF-8

        function Get-FirstBytes {
            param([string]$Path, [int]$Count = 3)
            $bytes = [System.IO.File]::ReadAllBytes($Path)
            , $bytes[0..([Math]::Min($Count, $bytes.Length) - 1)]
        }

        function Test-HasUtf8Bom {
            param([string]$Path)
            $b = Get-FirstBytes -Path $Path
            ($b.Length -ge 3) -and ($b[0] -eq 0xEF) -and ($b[1] -eq 0xBB) -and ($b[2] -eq 0xBF)
        }

        # Control: a file written the old way really does start with the BOM.
        $script:BomControl = Join-Path $TestDrive 'bom-control.json'
        [System.IO.File]::WriteAllText($script:BomControl, '{}', [System.Text.Encoding]::UTF8)

        # Stand-ins for the helpers Backup-NvidiaEnvironment and New-DiagnosticReport call.
        function Get-NvidiaDriverVersion { '1.0' }
        function Get-CudaVersionFromPath { param($CudaPath) '1.0' }
        function Get-CudnnVersionFromHeader { param($CudnnPath) '1.0' }
        function Get-TensorRtVersionFromHeader { param($TensorRtPath) '1.0' }
        function Resolve-NvidiaInstallPath { @{ cuDNN = $null; TensorRT = $null } }
        function Get-DeviceErrors { @() }
        function Get-DiskHealth { @() }
        function Get-SystemEvents { @() }
        function Get-UsbStatus { @() }
        function Get-NetworkAdapters { @() }
        . (Join-Path $script:RepoRoot 'Modules\PC-AI.Drivers\Public\Update-DriverRegistry.ps1')
        . (Join-Path $script:RepoRoot 'Modules\PC-AI.Gpu\Private\Backup-NvidiaEnvironment.ps1')
        . (Join-Path $script:RepoRoot 'Modules\PC-AI.Hardware\Public\New-DiagnosticReport.ps1')
        . (Join-Path $script:RepoRoot 'Modules\PC-AI.Virtualization\Public\Optimize-WSLConfig.ps1')
    }

    It 'detects a BOM when one is present (control for the byte check)' {
        Test-HasUtf8Bom $script:BomControl | Should -BeTrue
    }

    It 'Update-DriverRegistry writes the registry JSON without a BOM' {
        $path = Join-Path $TestDrive 'driver-registry.json'
        $seed = @{ lastUpdated = '2020-01-01T00:00:00Z'; devices = @(@{ id = 'dev-one'; name = 'Dev'; driver = @{ latestVersion = '1.0' } }) } | ConvertTo-Json -Depth 5
        [System.IO.File]::WriteAllText($path, $seed, [System.Text.UTF8Encoding]::new($false))

        Update-DriverRegistry -RegistryPath $path -DeviceId 'dev-one' -Name "R${script:Accent}seau" -LatestVersion '2.0'

        Test-HasUtf8Bom $path | Should -BeFalse
        $parsed = [System.Text.UTF8Encoding]::new($false).GetString([System.IO.File]::ReadAllBytes($path)) | ConvertFrom-Json
        @($parsed.devices)[0].name | Should -BeExactly "R${script:Accent}seau"
        @($parsed.devices)[0].driver.latestVersion | Should -Be '2.0'
    }

    It 'Backup-NvidiaEnvironment writes the backup JSON without a BOM' {
        $root = Join-Path $TestDrive 'nvidia-backup'
        $written = Backup-NvidiaEnvironment -BackupRoot $root
        $written | Should -Not -BeNullOrEmpty
        Test-Path -LiteralPath $written | Should -BeTrue
        Test-HasUtf8Bom $written | Should -BeFalse
        { Get-Content -LiteralPath $written -Raw | ConvertFrom-Json } | Should -Not -Throw
    }

    It 'New-DiagnosticReport -Format json writes the report without a BOM' {
        $out = Join-Path $TestDrive 'report.json'
        New-DiagnosticReport -OutputPath $out -Format json 6>$null | Out-Null
        Test-Path -LiteralPath $out | Should -BeTrue
        Test-HasUtf8Bom $out | Should -BeFalse
        { Get-Content -LiteralPath $out -Raw | ConvertFrom-Json } | Should -Not -Throw
    }

    It 'Sync-ProfileLogs writes the merged JSON lines without a BOM, so a strict parser can read the first entry' {
        # Runs the real script against two TestDrive folders; the owner's logs and OneDrive are never touched.
        $local = Join-Path $TestDrive 'profile-local'; $cloud = Join-Path $TestDrive 'profile-cloud'
        New-Item -ItemType Directory -Force -Path $local, $cloud | Out-Null
        $entry = '{"ts":"2026-01-02T03:04:05Z","msg":"R' + $script:Accent + 'seau"}'
        [System.IO.File]::WriteAllText((Join-Path $local 'profile_2026-01.jsonl'), "$entry`n", [System.Text.UTF8Encoding]::new($false))
        & (Join-Path $script:RepoRoot 'Tools\SystemScripts\Machine\Sync-ProfileLogs.ps1') -LocalPath $local -OneDrivePath $cloud -Force *> $null
        $written = Join-Path $cloud 'profile_2026-01.jsonl'
        Test-Path -LiteralPath $written | Should -BeTrue
        Test-HasUtf8Bom $written | Should -BeFalse
        Test-HasUtf8Bom (Join-Path $local 'sync.log') | Should -BeFalse
        [System.Text.UTF8Encoding]::new($false).GetString([System.IO.File]::ReadAllBytes($written)) | Should -Match "R${script:Accent}seau"
    }

    It 'Optimize-WSLConfig writes .wslconfig without a BOM so the [wsl2] section header starts the file' {
        $fakeHome = Join-Path $TestDrive 'home'
        New-Item -ItemType Directory -Force -Path $fakeHome | Out-Null
        $savedProfile = $env:USERPROFILE
        try {
            $env:USERPROFILE = $fakeHome
            Mock Get-CimInstance { [pscustomobject]@{ TotalVisibleMemorySize = 33554432 } }
            Optimize-WSLConfig -Memory '8GB' -Processors 4 6>$null | Out-Null
        } finally {
            $env:USERPROFILE = $savedProfile
        }
        $path = Join-Path $fakeHome '.wslconfig'
        Test-Path -LiteralPath $path | Should -BeTrue
        Test-HasUtf8Bom $path | Should -BeFalse
        (Get-Content -LiteralPath $path -Raw) | Should -Match '(?m)^\[wsl2\]'
    }
}

Describe 'Static guard for UTF-8 BOM writers' -Tag 'Unit', 'Portable' {
    Context 'Static guard over Modules\ and Tools\' {
        It 'scanner flags a BOM writer and ignores a BOM-less one (positive control)' {
            $bad  = '[System.IO.File]::WriteAllText($p, $json, [System.Text.Encoding]::UTF8)'
            $good = '[System.IO.File]::WriteAllText($p, $json, [System.Text.UTF8Encoding]::new($false))'
            @(Get-BomWriterCall -Source $bad -Label 'bad').Count | Should -Be 1
            @(Get-BomWriterCall -Source $good -Label 'good').Count | Should -Be 0
        }

        It 'no module or tool passes [Text.Encoding]::UTF8 to WriteAllText/WriteAllLines/AppendAllText except reviewed human-readable text' {
            # Reviewed exceptions: the written content is plain human-readable text, not a machine-read format.
            $allowed = @(
                'Modules/PC-AI.Cleanup/Private/Cleanup-Helpers.ps1|$value'               # raw env-var value backup, read back as text
                'Modules/PC-AI.Hardware/Public/New-DiagnosticReport.ps1|$reportText'     # human-readable .txt report
            )
            $files = @('Modules', 'Tools' | ForEach-Object { Get-ChildItem (Join-Path $script:RepoRoot $_) -Recurse -Include *.ps1, *.psm1 })
            foreach ($known in 'Update-DriverRegistry.ps1', 'Sync-ProfileLogs.ps1') {
                $files.Name | Should -Contain $known -Because 'a scan that misses a folder would pass without checking it'
            }
            $hits = foreach ($file in $files) {
                $rel = $file.FullName.Substring($script:RepoRoot.Length + 1).Replace('\', '/')
                Get-BomWriterCall -Source (Get-Content -LiteralPath $file.FullName -Raw) -Label $rel
            }
            $offenders = @($hits | Where-Object { "$($_.File)|$($_.Content)" -notin $allowed } | ForEach-Object { "$($_.File):$($_.Line)" })
            $offenders | Should -BeNullOrEmpty -Because 'machine-read files must be written with [System.Text.UTF8Encoding]::new($false)'
        }
    }
}
