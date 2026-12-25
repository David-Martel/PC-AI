#Requires -Version 7.0
#Requires -Modules @{ ModuleName = 'Pester'; ModuleVersion = '5.0.0' }

BeforeDiscovery {
    # The NativeDll Describe below says it "require[s] a built DLL to run" and is
    # tagged 'Windows' rather than 'Portable' -- but a tag is only a label, and
    # nothing in CI filters on it, so the block ran anyway and asserted three
    # backends where a runner without the DLL can only produce 'powershell'.
    # Compute real availability here so -Skip: can act on it at discovery time.
    $script:RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $script:NativeCoreDll = Join-Path $script:RepoRoot 'bin\pcai_core_lib.dll'
    $script:HasNativeCore = Test-Path $script:NativeCoreDll
    # Used only for -Skip: discovery gating on perf-worker-hash-list. Runtime expectations
    # inside It blocks use $script:HasPcaiPerfInAccel computed in BeforeAll.
    $script:PcaiPerfDiscoveryCandidates = @(
        (Join-Path $script:RepoRoot 'Modules\PC-AI.Acceleration\bin\pcai-perf.exe'),
        (Join-Path $script:RepoRoot 'Native\pcai_core\target\release\pcai-perf.exe'),
        $(if ($env:PCAI_ROOT) { Join-Path $env:PCAI_ROOT 'bin\pcai-perf.exe' }),
        $(if ($env:USERPROFILE) { Join-Path $env:USERPROFILE 'PC_AI\bin\pcai-perf.exe' }),
        $(if ($env:USERPROFILE) { Join-Path $env:USERPROFILE '.cargo\bin\pcai-perf.exe' }),
        $(if ($env:USERPROFILE) { Join-Path $env:USERPROFILE 'bin\pcai-perf.exe' }),
        $(if ($env:USERPROFILE) { Join-Path $env:USERPROFILE '.local\bin\pcai-perf.exe' })
    ) | Where-Object { $_ }
    $tmpPerfRoot = Join-Path $script:RepoRoot '.pcai\tmp'
    $hasTmpPerf = (Test-Path -LiteralPath $tmpPerfRoot) -and [bool](
        Get-ChildItem -LiteralPath $tmpPerfRoot -Filter 'pcai-perf.exe' -Recurse -ErrorAction SilentlyContinue |
            Select-Object -First 1
    )
    $script:HasPcaiPerfForDiscovery = [bool](
        (Get-Command pcai-perf -ErrorAction SilentlyContinue) -or
        $hasTmpPerf -or
        ($script:PcaiPerfDiscoveryCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1)
    )
}

BeforeAll {
    $script:ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $script:BenchmarkScript = Join-Path $script:ProjectRoot 'Tests\Benchmarks\Invoke-PcaiToolingBenchmarks.ps1'
    $script:BenchmarkConfig = Join-Path $script:ProjectRoot 'Config\pcai-tooling-benchmarks.json'
    # Protects: a clean checkout. Without -OutputRoot each run leaves a report under Reports/tooling-benchmarks.
    $script:ReportRoot = Join-Path $TestDrive 'tooling-benchmarks'
}

Describe "Invoke-PcaiToolingBenchmarks" -Tag 'Unit', 'Benchmarks', 'Acceleration', 'Portable' {
    It "registers the extended interop benchmark cases in the right suites" {
        $config = Get-Content -Path $script:BenchmarkConfig -Raw -Encoding UTF8 | ConvertFrom-Json
        $caseIds = @($config.cases | ForEach-Object id)

        $caseIds | Should -Contain 'process-snapshot'
        $caseIds | Should -Contain 'perf-worker-hash-list'
        $caseIds | Should -Contain 'chat-tui-startup'
        $caseIds | Should -Contain 'service-host-provider-show'
        @($config.suites.quick) | Should -Contain 'process-snapshot'
        @($config.suites.default) | Should -Contain 'process-snapshot'
        @($config.suites.default) | Should -Not -Contain 'perf-worker-hash-list'
        @($config.suites.'system-integration') | Should -Contain 'process-snapshot'
        @($config.suites.'system-integration') | Should -Contain 'perf-worker-hash-list'
        @($config.suites.'system-integration') | Should -Contain 'chat-tui-startup'
        @($config.suites.'system-integration') | Should -Contain 'service-host-provider-show'
    }

    It "registers the untruncated parity suite and pipes baseline Select-Object inline" {
        $config = Get-Content -Path $script:BenchmarkConfig -Raw -Encoding UTF8 | ConvertFrom-Json
        @($config.suites.parity) | Should -Be @(
            'token-estimate'
            'directory-manifest-parity'
            'file-search-parity'
            'content-search-parity'
        )
        foreach ($parityId in @('directory-manifest-parity', 'file-search-parity', 'content-search-parity')) {
            $entry = @($config.cases | Where-Object id -eq $parityId)
            $entry.Count | Should -Be 1 -Because "expected parity case '$parityId' in config"
            $entry[0].path | Should -Be 'Modules'
            $entry[0].maxResults | Should -Be 0
        }

        $tokens = $null
        $errors = $null
        $ast = [Management.Automation.Language.Parser]::ParseFile($script:BenchmarkScript, [ref]$tokens, [ref]$errors)
        $errors.Count | Should -Be 0

        $baselineAssignments = @($ast.FindAll({
            param($n)
            $n -is [Management.Automation.Language.AssignmentStatementAst] -and
                $n.Left.Extent.Text -eq '$baselineBlock'
        }, $true))
        $baselineAssignments.Count | Should -BeGreaterOrEqual 3

        foreach ($assign in $baselineAssignments) {
            $text = $assign.Right.Extent.Text
            $text | Should -Not -Match '\$items\s*=\s*Get-ChildItem' -Because "baseline must not materialize Get-ChildItem before Select-Object -First"
            $text | Should -Not -Match '\$items\s*=\s*\$items\s*\|\s*Select-Object\s+-First' -Because "Select-Object -First must be piped inline for short-circuiting"
        }
    }

    It "fails explicitly when required binaries for built-tool benchmark cases are missing" {
        $tokens = $null
        $errors = $null
        $ast = [Management.Automation.Language.Parser]::ParseFile($script:BenchmarkScript, [ref]$tokens, [ref]$errors)
        $errors.Count | Should -Be 0

        $tempRepo = Join-Path ([IO.Path]::GetTempPath()) ("pcai-missing-tools-" + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $tempRepo -Force | Out-Null
        try {
            $script:MissingCaseResult = $null
            $helperNames = @('Get-ConfigValue', 'Resolve-BenchmarkCommandSpec', 'Resolve-BenchmarkPcaiPerfPath', 'Get-ToolingCaseBenchmarks')
            foreach ($fnName in $helperNames) {
                $fnAst = $ast.Find({ param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $fnName }, $true)
                $fnAst | Should -Not -BeNullOrEmpty
                . ([scriptblock]::Create($fnAst.Extent.Text))
            }
            $script:AccelerationModule = $null
            $script:CommonModule = $null
            $script:CliModule = $null
            function Invoke-AccelerationModuleCommand { param($ScriptBlock, $ArgumentList = @()) return $null }

            foreach ($caseId in @('perf-worker-hash-list', 'chat-tui-startup', 'service-host-provider-show')) {
                $case = [PSCustomObject]@{ id = $caseId; name = $caseId; category = 'Test'; path = '.' }
                {
                    Get-ToolingCaseBenchmarks -Case $case -Defaults ([PSCustomObject]@{}) -RepoRoot $tempRepo -Capabilities ([PSCustomObject]@{ BackendCoverage = @() }) -TokenSample 'fixture'
                } | Should -Throw -ExpectedMessage "*requires a built*"
            }
        }
        finally {
            Remove-Item -LiteralPath $tempRepo -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    It "rejects nonzero child exits in direct-cli, chat-tui-startup, and service-host-provider-show closures" {
        $tokens = $null
        $errors = $null
        $ast = [Management.Automation.Language.Parser]::ParseFile($script:BenchmarkScript, [ref]$tokens, [ref]$errors)
        $errors.Count | Should -Be 0

        $tempDir = Join-Path ([IO.Path]::GetTempPath()) ("pcai-exit-check-" + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $tempDir -Force | Out-Null
        try {
            $pwshExe = (Get-Process -Id $PID).Path
            $okScript = Join-Path $tempDir 'exit-ok.ps1'
            $failScript = Join-Path $tempDir 'exit-fail.ps1'
            Set-Content -LiteralPath $okScript -Value 'exit 0' -Encoding UTF8
            Set-Content -LiteralPath $failScript -Value 'exit 17' -Encoding UTF8
            $okSpec = [PSCustomObject]@{ Command = $pwshExe; BaseArgs = @('-NoLogo', '-NoProfile', '-File', $okScript) }
            $failSpec = [PSCustomObject]@{ Command = $pwshExe; BaseArgs = @('-NoLogo', '-NoProfile', '-File', $failScript) }
            $hashDataset = [PSCustomObject]@{ Paths = @() }

            $closureSpecs = @(
                @{ Pattern = 'pcai-perf direct-cli child failed'; Name = 'direct-cli' },
                @{ Pattern = 'PcaiChatTui benchmark child failed'; Name = 'chat-tui-startup' },
                @{ Pattern = 'PcaiServiceHost benchmark child failed'; Name = 'service-host-provider-show' }
            )

            foreach ($spec in $closureSpecs) {
                $blocks = @($ast.FindAll({
                    param($n)
                    $n -is [Management.Automation.Language.ScriptBlockAst] -and
                        $n.Extent.Text -match [regex]::Escape($spec.Pattern)
                }, $true) | Sort-Object { $_.Extent.Text.Length })
                $blocks.Count | Should -BeGreaterThan 0 -Because "expected child exit check in $($spec.Name)"
                $raw = $blocks[0].Extent.Text
                $block = [scriptblock]::Create($raw.Substring(1, $raw.Length - 2))

                if ($spec.Name -eq 'direct-cli') {
                    $perfToolPath = $pwshExe
                    $hashDataset = [PSCustomObject]@{ Paths = @('-NoLogo', '-NoProfile', '-Command', 'exit 0') }
                    { & $block } | Should -Throw -ExpectedMessage "*$($spec.Pattern)*"
                } else {
                    $commandSpec = $okSpec
                    { & $block } | Should -Not -Throw -Because "zero-exit positive control must pass for $($spec.Name)"
                    $commandSpec = $failSpec
                    { & $block } | Should -Throw -ExpectedMessage "*$($spec.Pattern)*"
                }
            }
        }
        finally {
            Remove-Item -LiteralPath $tempDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    It "rejects null responses from Invoke-PcaiPerfWorkerRequest in worker closures" {
        $tokens = $null
        $errors = $null
        $ast = [Management.Automation.Language.Parser]::ParseFile($script:BenchmarkScript, [ref]$tokens, [ref]$errors)
        $errors.Count | Should -Be 0

        $workerCheckBlocks = @($ast.FindAll({
            param($n)
            $n -is [Management.Automation.Language.ScriptBlockAst] -and
                $n.Extent.Text -match 'Invoke-PcaiPerfWorkerRequest' -and
                $n.Extent.Text -match 'pcai-perf worker returned no result' -and
                $n.Extent.Text -notmatch 'accelerationModule' -and
                $n.Extent.Text -notmatch 'Add-BenchmarkMeasurement'
        }, $true))

        # Probe + worker-warm + worker-cold
        $workerCheckBlocks.Count | Should -Be 3

        $script:WorkerMockReturn = $null
        function Stop-PcaiPerfWorker {}
        function Invoke-PcaiPerfWorkerRequest { param($ToolPath, $Command, $Payload) return $script:WorkerMockReturn }

        foreach ($blockAst in $workerCheckBlocks) {
            $raw = $blockAst.Extent.Text
            $sb = [scriptblock]::Create($raw.Substring(1, $raw.Length - 2))
            $script:WorkerMockReturn = $null
            { & $sb 'fake-perf' @('a.txt') } | Should -Throw -ExpectedMessage '*pcai-perf worker returned no result*'
            $script:WorkerMockReturn = [PSCustomObject]@{ hashes = @() }
            { & $sb 'fake-perf' @('a.txt') } | Should -Not -Throw
        }
    }

    It "rejects fallback rows in process-snapshot native and accelerated closures" {
        $tokens = $null
        $errors = $null
        $ast = [Management.Automation.Language.Parser]::ParseFile($script:BenchmarkScript, [ref]$tokens, [ref]$errors)
        $errors.Count | Should -Be 0

        $cases = @(
            @{ Marker = 'process-snapshot native backend fell back'; ExpectedTool = 'pcai_native'; WrongTool = 'pcai_rust' },
            @{ Marker = 'process-snapshot accelerated backend fell back'; ExpectedTool = 'pcai_rust'; WrongTool = 'pcai_native' }
        )

        $script:MockProcessRows = @()
        function Get-ProcessesFast { param($Top, $SortBy) return $script:MockProcessRows }

        foreach ($case in $cases) {
            $blocks = @($ast.FindAll({
                param($n)
                $n -is [Management.Automation.Language.ScriptBlockAst] -and
                    $n.Extent.Text -match [regex]::Escape($case.Marker) -and
                    $n.Extent.Text -notmatch 'accelerationModule'
            }, $true) | Sort-Object { $_.Extent.Text.Length })
            $blocks.Count | Should -BeGreaterThan 0 -Because "expected backend guard for $($case.ExpectedTool)"
            $raw = $blocks[0].Extent.Text
            $sb = [scriptblock]::Create($raw.Substring(1, $raw.Length - 2))

            # Positive control: rows tagged with the expected backend pass.
            $script:MockProcessRows = @([PSCustomObject]@{ PID = 1; Tool = $case.ExpectedTool })
            { & $sb } | Should -Not -Throw

            # Negative controls: empty, missing Tool property, and wrong backend Tool must throw.
            $script:MockProcessRows = @()
            { & $sb } | Should -Throw -ExpectedMessage "*$($case.Marker)*"

            $script:MockProcessRows = @([PSCustomObject]@{ PID = 1 })
            { & $sb } | Should -Throw -ExpectedMessage "*$($case.Marker)*"

            $script:MockProcessRows = @([PSCustomObject]@{ PID = 1; Tool = $case.WrongTool })
            { & $sb } | Should -Throw -ExpectedMessage "*$($case.Marker)*"
        }
    }

    It "omits native and accelerated rows from process-snapshot when those backends are unavailable" {
        $tokens = $null
        $errors = $null
        $ast = [Management.Automation.Language.Parser]::ParseFile($script:BenchmarkScript, [ref]$tokens, [ref]$errors)
        $errors.Count | Should -Be 0

        $tempRepo = Join-Path ([IO.Path]::GetTempPath()) ("pcai-proc-snap-" + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $tempRepo -Force | Out-Null
        try {
            foreach ($fnName in @('Get-ConfigValue', 'Add-BenchmarkMeasurement', 'Invoke-BackendBenchmark', 'Get-ToolingCaseBenchmarks')) {
                $fnAst = $ast.Find({ param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $fnName }, $true)
                . ([scriptblock]::Create($fnAst.Extent.Text))
            }
            $mockMod = New-Module -Name 'MockPcaiAccelSnap' -ScriptBlock {
                function Get-PcaiPerfToolPath { return $null }
                function Get-ProcessesParallel { param($Top, $SortBy) return @([PSCustomObject]@{ Id = 1 }) }
                function Measure-CommandPerformance {
                    param($Command, $Iterations, $Warmup, $Name, $Shell)
                    & $Command
                    [PSCustomObject]@{
                        Iterations = $Iterations; Mean = 1; Median = 1; Min = 1; Max = 1; StdDev = 0; Tool = 'mock'
                        WorkingSetDeltaMeanBytes = 0; WorkingSetDeltaMaxBytes = 0
                        PrivateMemoryDeltaMeanBytes = 0; PrivateMemoryDeltaMaxBytes = 0
                        ManagedMemoryDeltaMeanBytes = 0; ManagedMemoryDeltaMaxBytes = 0
                        ManagedAllocatedMeanBytes = 0; ManagedAllocatedMaxBytes = 0
                    }
                }
                Export-ModuleMember -Function Get-PcaiPerfToolPath, Get-ProcessesParallel, Measure-CommandPerformance
            }
            $script:AccelerationModule = $mockMod
            $script:CommonModule = $null
            $script:CliModule = $null
            function Invoke-AccelerationModuleCommand {
                param($ScriptBlock, $ArgumentList = @())
                [PSCustomObject]@{ HasNative = $false; HasPcaiPerf = $false }
            }
            function Get-ModuleFunctionCommand {
                param($Module, $CommandName)
                return $Module.ExportedFunctions[$CommandName]
            }

            $case = [PSCustomObject]@{ id = 'process-snapshot'; name = 'Process Snapshot'; category = 'Interop'; path = '.'; iterations = 1; warmup = 0 }
            $result = Get-ToolingCaseBenchmarks -Case $case -Defaults ([PSCustomObject]@{}) -RepoRoot $tempRepo -Capabilities ([PSCustomObject]@{ BackendCoverage = @() }) -TokenSample 'fixture'
            @($result.Results | Select-Object -ExpandProperty Backend) | Should -Be @('powershell')
        }
        finally {
            Remove-Module -Name 'MockPcaiAccelSnap' -ErrorAction SilentlyContinue
            Remove-Item -LiteralPath $tempRepo -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    It "uses the repo-imported acceleration module instead of a shadowed session function" {
        function global:Measure-CommandPerformance {
            param()

            [PSCustomObject]@{
                Name                   = 'shadowed'
                Command                = 'shadowed'
                Mean                   = 1
                StdDev                 = 0
                Min                    = 1
                Max                    = 1
                Median                 = 1
                Iterations             = 1
                Warmup                 = 0
                Unit                   = 'ms'
                Tool                   = 'shadowed'
                WorkingSetDeltaMeanBytes = $null
                WorkingSetDeltaMaxBytes  = $null
                PrivateMemoryDeltaMeanBytes = $null
                PrivateMemoryDeltaMaxBytes  = $null
                ManagedMemoryDeltaMeanBytes = $null
                ManagedMemoryDeltaMaxBytes  = $null
                ManagedAllocatedMeanBytes = $null
                ManagedAllocatedMaxBytes  = $null
            }
        }

        try {
            $result = & $script:BenchmarkScript -CaseId 'runtime-config' -OutputRoot $script:ReportRoot -SkipCapabilities -PassThru
            $report = Get-Content -Path $result.JsonReportPath -Raw -Encoding UTF8 | ConvertFrom-Json
            $row = @($report.Results | Where-Object CaseId -eq 'runtime-config' | Select-Object -First 1)[0]

            $row | Should -Not -BeNullOrEmpty
            $row.Tool | Should -Be 'Measure-Command'
            $row.ManagedAllocatedMeanBytes | Should -Not -BeNullOrEmpty
            $row.ManagedMemoryDeltaMeanBytes | Should -Not -BeNullOrEmpty
        }
        finally {
            Remove-Item -Path Function:\global:Measure-CommandPerformance -ErrorAction SilentlyContinue
        }
    }
    It "validates output parity for directory-manifest, file-search, and content-search helpers" {
        $tokens = $null
        $errors = $null
        $ast = [Management.Automation.Language.Parser]::ParseFile($script:BenchmarkScript, [ref]$tokens, [ref]$errors)
        $errors.Count | Should -Be 0

        foreach ($fnName in @('Assert-DirectoryManifestParity', 'Assert-FileSearchParity', 'Assert-ContentSearchParity')) {
            $fnAst = $ast.Find({ param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $fnName }, $true)
            $fnAst | Should -Not -BeNullOrEmpty
            . ([scriptblock]::Create($fnAst.Extent.Text))
        }

        # Directory manifest: exact match returns $true; symlink tolerance passes; truncated returns $false; empty/over-count/over-cap/mismatch throws.
        $natGood = [PSCustomObject]@{ IsSuccess = $true; EntriesReturned = 5; FileCount = 4; DirectoryCount = 1; TotalSize = 123 }
        $baseGood = [PSCustomObject]@{ EntriesReturned = 5; FileCount = 4; DirectoryCount = 1; TotalSize = 123 }
        (Assert-DirectoryManifestParity -NativeResult $natGood -BaselineResult $baseGood -MaxResults 50) | Should -BeTrue
        (Assert-DirectoryManifestParity -NativeResult $natGood -BaselineResult $baseGood -MaxResults 5) | Should -BeFalse
        $natSym = [PSCustomObject]@{ IsSuccess = $true; EntriesReturned = 6; FileCount = 4; DirectoryCount = 1; TotalSize = 123 }
        $baseSym = [PSCustomObject]@{ EntriesReturned = 6; FileCount = 4; DirectoryCount = 1; TotalSize = 123 }
        (Assert-DirectoryManifestParity -NativeResult $natSym -BaselineResult $baseSym -MaxResults 50) | Should -BeTrue
        { Assert-DirectoryManifestParity -NativeResult $null -BaselineResult $baseGood } | Should -Throw
        { Assert-DirectoryManifestParity -NativeResult ([PSCustomObject]@{ IsSuccess = $false; EntriesReturned = 5; FileCount = 4; DirectoryCount = 1; TotalSize = 123 }) -BaselineResult $baseGood } | Should -Throw
        { Assert-DirectoryManifestParity -NativeResult ([PSCustomObject]@{ IsSuccess = $true; EntriesReturned = 5; FileCount = 4; DirectoryCount = 2; TotalSize = 123 }) -BaselineResult $baseGood } | Should -Throw
        { Assert-DirectoryManifestParity -NativeResult $natGood -BaselineResult ([PSCustomObject]@{ EntriesReturned = 5; FileCount = 4; DirectoryCount = 2; TotalSize = 123 }) -MaxResults 50 } | Should -Throw
        { Assert-DirectoryManifestParity -NativeResult $natGood -BaselineResult $baseGood -MaxResults 4 } | Should -Throw
        { Assert-DirectoryManifestParity -NativeResult $natGood -BaselineResult ([PSCustomObject]@{ EntriesReturned = 4; FileCount = 3; DirectoryCount = 1; TotalSize = 100 }) -MaxResults 5 } | Should -Throw
        { Assert-DirectoryManifestParity -NativeResult $natGood -BaselineResult ([PSCustomObject]@{ EntriesReturned = 4; FileCount = 3; DirectoryCount = 1; TotalSize = 100 }) -MaxResults 50 } | Should -Throw

        # File search: exact set returns $true; truncated returns $false only when all hit cap; empty/over-cap/wrong pattern/mismatch throws.
        $p1 = Join-Path ([IO.Path]::GetTempPath()) 'alpha.ps1'
        $p2 = Join-Path ([IO.Path]::GetTempPath()) 'beta.ps1'
        $natFs = [PSCustomObject]@{ IsSuccess = $true; Files = @([PSCustomObject]@{ Path = $p1 }, [PSCustomObject]@{ Path = $p2 }) }
        $accFs = @([PSCustomObject]@{ FullName = $p2 }, [PSCustomObject]@{ FullName = $p1 })
        $baseFs = @([PSCustomObject]@{ FullName = $p1 }, [PSCustomObject]@{ FullName = $p2 })
        (Assert-FileSearchParity -NativeResult $natFs -AcceleratedItems $accFs -BaselineItems $baseFs -Pattern '*.ps1' -MaxResults 10) | Should -BeTrue
        (Assert-FileSearchParity -NativeResult $natFs -AcceleratedItems $accFs -BaselineItems $baseFs -Pattern '*.ps1' -MaxResults 2) | Should -BeFalse
        { Assert-FileSearchParity -NativeResult $natFs -AcceleratedItems @() -BaselineItems $baseFs -Pattern '*.ps1' } | Should -Throw
        { Assert-FileSearchParity -NativeResult $natFs -AcceleratedItems $accFs -BaselineItems $baseFs -Pattern '*.rs' } | Should -Throw
        { Assert-FileSearchParity -NativeResult $natFs -AcceleratedItems $accFs -BaselineItems $baseFs -Pattern '*.ps1' -MaxResults 1 } | Should -Throw
        { Assert-FileSearchParity -NativeResult $natFs -AcceleratedItems @([PSCustomObject]@{ FullName = $p1 }) -BaselineItems $baseFs -Pattern '*.ps1' -MaxResults 2 } | Should -Throw
        { Assert-FileSearchParity -NativeResult $natFs -AcceleratedItems @([PSCustomObject]@{ FullName = $p1 }) -BaselineItems $baseFs -Pattern '*.ps1' -MaxResults 10 } | Should -Throw

        # Content search: all 3 backends checked with Pattern + -CaseSensitive; exact (Path, LineNumber) returns $true; truncated returns $false only when all hit cap.
        $natCs = [PSCustomObject]@{ IsSuccess = $true; Matches = @(
            [PSCustomObject]@{ Path = $p1; LineNumber = 1; Line = 'function Alpha {}' }
            [PSCustomObject]@{ Path = $p2; LineNumber = 2; Line = 'function Beta {}' }
        ) }
        $accCs = @(
            [PSCustomObject]@{ Path = $p2; LineNumber = 2; Line = 'function Beta {}' }
            [PSCustomObject]@{ Path = $p1; LineNumber = 1; Line = 'function Alpha {}' }
        )
        $baseCs = @(
            [PSCustomObject]@{ Path = $p1; LineNumber = 1; Line = 'function Alpha {}' }
            [PSCustomObject]@{ Path = $p2; LineNumber = 2; Line = 'function Beta {}' }
        )
        (Assert-ContentSearchParity -NativeResult $natCs -AcceleratedItems $accCs -BaselineItems $baseCs -Pattern 'function' -CaseSensitive -MaxResults 10) | Should -BeTrue
        (Assert-ContentSearchParity -NativeResult $natCs -AcceleratedItems $accCs -BaselineItems $baseCs -Pattern 'function' -CaseSensitive -MaxResults 2) | Should -BeFalse
        { Assert-ContentSearchParity -NativeResult $natCs -AcceleratedItems @() -BaselineItems $baseCs -Pattern 'function' -CaseSensitive } | Should -Throw
        { Assert-ContentSearchParity -NativeResult $natCs -AcceleratedItems $accCs -BaselineItems @() -Pattern 'function' -CaseSensitive } | Should -Throw
        { Assert-ContentSearchParity -NativeResult ([PSCustomObject]@{ IsSuccess = $true; Matches = @([PSCustomObject]@{ Path = ''; LineNumber = 0 }) }) -AcceleratedItems $accCs -BaselineItems $baseCs -Pattern 'function' -CaseSensitive } | Should -Throw
        # Same count but mismatched line number throws.
        $badLineAcc = @([PSCustomObject]@{ Path = $p1; LineNumber = 1; Line = 'function Alpha {}' }, [PSCustomObject]@{ Path = $p2; LineNumber = 9; Line = 'function Beta {}' })
        { Assert-ContentSearchParity -NativeResult $natCs -AcceleratedItems $badLineAcc -BaselineItems $baseCs -Pattern 'function' -CaseSensitive -MaxResults 10 } | Should -Throw
        # Case mismatch / non-matching line text throws.
        $badCaseAcc = @([PSCustomObject]@{ Path = $p1; LineNumber = 1; Line = 'FUNCTION Alpha {}' }, [PSCustomObject]@{ Path = $p2; LineNumber = 2; Line = 'function Beta {}' })
        { Assert-ContentSearchParity -NativeResult $natCs -AcceleratedItems $badCaseAcc -BaselineItems $baseCs -Pattern 'function' -CaseSensitive -MaxResults 10 } | Should -Throw
        # Over-cap and truncated mismatch throw.
        { Assert-ContentSearchParity -NativeResult $natCs -AcceleratedItems $accCs -BaselineItems $baseCs -Pattern 'function' -CaseSensitive -MaxResults 1 } | Should -Throw
        { Assert-ContentSearchParity -NativeResult $natCs -AcceleratedItems @($accCs[0]) -BaselineItems $baseCs -Pattern 'function' -CaseSensitive -MaxResults 2 } | Should -Throw
    }

    It "wires Get-ToolingCaseBenchmarks preflight checks to reject broken backends and mark matching runs verified" {
        $tokens = $null
        $errors = $null
        $ast = [Management.Automation.Language.Parser]::ParseFile($script:BenchmarkScript, [ref]$tokens, [ref]$errors)
        $errors.Count | Should -Be 0

        $helperNames = @(
            'Get-ConfigValue'
            'Get-ModuleFunctionCommand'
            'Assert-DirectoryManifestParity'
            'Assert-FileSearchParity'
            'Assert-ContentSearchParity'
            'Add-BenchmarkMeasurement'
            'Invoke-BackendBenchmark'
            'Get-ToolingCaseBenchmarks'
        )
        foreach ($fnName in $helperNames) {
            $fnAst = $ast.Find({ param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $fnName }, $true)
            $fnAst | Should -Not -BeNullOrEmpty
            . ([scriptblock]::Create($fnAst.Extent.Text))
        }

        $tmpDir = Join-Path ([IO.Path]::GetTempPath()) ('pcai-bench-wire-' + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
        try {
            $f1 = Join-Path $tmpDir 'alpha.ps1'
            $f2 = Join-Path $tmpDir 'beta.ps1'
            Set-Content -LiteralPath $f1 -Value "function Alpha {}`n" -Encoding UTF8 -NoNewline
            Set-Content -LiteralPath $f2 -Value "function Beta {}`nFUNCTION SkipMe {}`n" -Encoding UTF8 -NoNewline

            $accelerationModule = New-Module -Name 'PcaiAccelBenchStub' -ScriptBlock {
                $script:PcaiQueryCache = [PSCustomObject]@{ Entries = @{} }
                function Measure-CommandPerformance {
                    param([object]$Command, [int]$Iterations, [int]$Warmup, [string]$Name, [string]$Shell)
                    if ($Command -is [scriptblock]) { & $Command }
                    [PSCustomObject]@{
                        Tool                        = 'Measure-Command'
                        Iterations                  = $Iterations
                        Mean                        = 1.0
                        Median                      = 1.0
                        Min                         = 1.0
                        Max                         = 1.0
                        StdDev                      = 0.0
                        WorkingSetDeltaMeanBytes    = 0
                        WorkingSetDeltaMaxBytes     = 0
                        PrivateMemoryDeltaMeanBytes = 0
                        PrivateMemoryDeltaMaxBytes  = 0
                        ManagedMemoryDeltaMeanBytes = 0
                        ManagedMemoryDeltaMaxBytes  = 0
                        ManagedAllocatedMeanBytes   = 0
                        ManagedAllocatedMaxBytes    = 0
                    }
                }
                function Invoke-PcaiNativeDirectoryManifest {
                    param([string]$Path, [int]$MaxDepth, [int]$MaxResults, [switch]$StatsOnly)
                    $files = @(Get-ChildItem -LiteralPath $Path -File)
                    [PSCustomObject]@{
                        IsSuccess       = $true
                        EntriesReturned = $files.Count
                        FileCount       = $files.Count
                        DirectoryCount  = 0
                        TotalSize       = [int64](($files | Measure-Object Length -Sum).Sum)
                    }
                }
                function Invoke-PcaiNativeFileSearch {
                    param([string]$Pattern, [string]$Path, [int]$MaxResults)
                    if ($global:PcaiBenchStubMode -eq 'empty') {
                        return [PSCustomObject]@{ IsSuccess = $true; Files = @() }
                    }
                    $files = @(Get-ChildItem -LiteralPath $Path -Recurse -File -Filter $Pattern | ForEach-Object { [PSCustomObject]@{ Path = $_.FullName } })
                    [PSCustomObject]@{ IsSuccess = $true; Files = $files }
                }
                function Find-FilesFast {
                    param([string]$Path, [string]$Pattern, [int]$MaxResults)
                    @(Get-ChildItem -LiteralPath $Path -Recurse -File -Filter $Pattern)
                }
                function Invoke-PcaiNativeContentSearch {
                    param([string]$Pattern, [string]$Path, [string]$FilePattern, [int]$MaxResults)
                    $hits = @(Get-ChildItem -LiteralPath $Path -Recurse -File -Filter $FilePattern | Select-String -Pattern $Pattern -CaseSensitive)
                    [PSCustomObject]@{ IsSuccess = $true; Matches = @($hits | ForEach-Object { [PSCustomObject]@{ Path = $_.Path; LineNumber = $_.LineNumber; Line = $_.Line } }) }
                }
                function Search-ContentFast {
                    param([string]$Path, [string]$Pattern, [string]$FilePattern, [int]$MaxResults, [switch]$CaseSensitive)
                    $hits = if ($CaseSensitive) {
                        @(Get-ChildItem -LiteralPath $Path -Recurse -File -Filter $FilePattern | Select-String -Pattern $Pattern -CaseSensitive)
                    } else {
                        @(Get-ChildItem -LiteralPath $Path -Recurse -File -Filter $FilePattern | Select-String -Pattern $Pattern)
                    }
                    @($hits | ForEach-Object { [PSCustomObject]@{ Path = $_.Path; LineNumber = $_.LineNumber; Line = $_.Line } })
                }
                Export-ModuleMember -Function '*'
            }
            $script:AccelerationModule = $accelerationModule

            $coverageLookup = @{
                DirectoryManifest = [PSCustomObject]@{ Status = 'Native' }
                FileSearch        = [PSCustomObject]@{ Status = 'Native' }
                ContentSearch     = [PSCustomObject]@{ Status = 'Native' }
            }
            $defaults = [PSCustomObject]@{
                iterations         = 1
                warmup             = 0
                maxDepth           = 3
                maxResults         = 50
                filePattern        = '*.ps1'
                contentPattern     = 'function'
                contentFilePattern = '*.ps1'
            }

            $global:PcaiBenchStubMode = 'match'
            foreach ($caseId in @('directory-manifest', 'file-search', 'content-search')) {
                $res = Get-ToolingCaseBenchmarks -Case ([PSCustomObject]@{ Id = $caseId; Path = $tmpDir }) -Defaults $defaults -RepoRoot $tmpDir -Capabilities ([PSCustomObject]@{}) -TokenSample 'x'
                $res.EquivalenceVerified | Should -BeTrue
            }

            $untruncatedDefaults = [PSCustomObject]@{
                iterations         = 1
                warmup             = 0
                maxDepth           = 3
                maxResults         = 0
                filePattern        = '*.ps1'
                contentPattern     = 'function'
                contentFilePattern = '*.ps1'
            }
            foreach ($parityId in @('directory-manifest-parity', 'file-search-parity', 'content-search-parity')) {
                $parityRes = Get-ToolingCaseBenchmarks -Case ([PSCustomObject]@{ Id = $parityId; Path = $tmpDir }) -Defaults $untruncatedDefaults -RepoRoot $tmpDir -Capabilities ([PSCustomObject]@{}) -TokenSample 'x'
                $parityRes.EquivalenceVerified | Should -BeTrue -Because "untruncated '$parityId' must dispatch and verify equivalence"
            }

            # Hard-linked regular files must stay included in the manifest baseline (LinkType='HardLink').
            $hlDir = Join-Path $tmpDir 'hardlink-fixture'
            New-Item -ItemType Directory -Path $hlDir -Force | Out-Null
            $hlSrc = Join-Path $hlDir 'orig.txt'
            Set-Content -LiteralPath $hlSrc -Value 'hardlink-payload' -Encoding UTF8 -NoNewline
            New-Item -ItemType HardLink -Path (Join-Path $hlDir 'link.txt') -Target $hlSrc | Out-Null
            $hlRes = Get-ToolingCaseBenchmarks -Case ([PSCustomObject]@{ Id = 'directory-manifest'; Path = $hlDir }) -Defaults $defaults -RepoRoot $hlDir -Capabilities ([PSCustomObject]@{}) -TokenSample 'x'
            $hlRes.EquivalenceVerified | Should -BeTrue

            # Negative control: empty native file-search must throw in preflight.
            $global:PcaiBenchStubMode = 'empty'
            { Get-ToolingCaseBenchmarks -Case ([PSCustomObject]@{ Id = 'file-search'; Path = $tmpDir }) -Defaults $defaults -RepoRoot $tmpDir -Capabilities ([PSCustomObject]@{}) -TokenSample 'x' } | Should -Throw
        }
        finally {
            Remove-Variable -Name PcaiBenchStubMode -Scope Global -ErrorAction SilentlyContinue
            if (Get-Module 'PcaiAccelBenchStub') { Remove-Module 'PcaiAccelBenchStub' -Force }
            Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    It "preserves case-distinct path identity in parity checks on case-sensitive filesystems" {
        $tokens = $null
        $errors = $null
        $ast = [Management.Automation.Language.Parser]::ParseFile($script:BenchmarkScript, [ref]$tokens, [ref]$errors)
        $errors.Count | Should -Be 0

        foreach ($fnName in @('Assert-FileSearchParity', 'Assert-ContentSearchParity')) {
            $fnAst = $ast.Find({ param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $fnName }, $true)
            $fnAst | Should -Not -BeNullOrEmpty
            . ([scriptblock]::Create($fnAst.Extent.Text))
        }

        $root = [IO.Path]::GetTempPath()
        $lower = Join-Path $root 'alpha.ps1'
        $upper = Join-Path $root 'Alpha.ps1'

        # File search: dropping either alpha.ps1 or Alpha.ps1 must fail; reversed-order identical sets must pass.
        $natFiles = [PSCustomObject]@{ IsSuccess = $true; Files = @([PSCustomObject]@{ Path = $lower }, [PSCustomObject]@{ Path = $upper }) }
        { Assert-FileSearchParity -NativeResult $natFiles -AcceleratedItems @($upper) -BaselineItems @($lower, $upper) -Pattern '*.ps1' -CaseInsensitivePath:$false } |
            Should -Throw -ExpectedMessage '*set mismatch*'
        { Assert-FileSearchParity -NativeResult $natFiles -AcceleratedItems @($lower) -BaselineItems @($lower, $upper) -Pattern '*.ps1' -CaseInsensitivePath:$false } |
            Should -Throw -ExpectedMessage '*set mismatch*'
        Assert-FileSearchParity -NativeResult $natFiles -AcceleratedItems @($upper, $lower) -BaselineItems @($lower, $upper) -Pattern '*.ps1' -CaseInsensitivePath:$false |
            Should -BeTrue

        # Content search: dropping either casing must fail; reversed-order identical sets must pass.
        $natHits = [PSCustomObject]@{
            IsSuccess = $true
            Matches   = @(
                [PSCustomObject]@{ Path = $lower; LineNumber = 1; Line = 'function A {}' },
                [PSCustomObject]@{ Path = $upper; LineNumber = 1; Line = 'function A {}' }
            )
        }
        $accMissingLower = @([PSCustomObject]@{ Path = $upper; LineNumber = 1; Line = 'function A {}' })
        $accMissingUpper = @([PSCustomObject]@{ Path = $lower; LineNumber = 1; Line = 'function A {}' })
        $accReversed = @(
            [PSCustomObject]@{ Path = $upper; LineNumber = 1; Line = 'function A {}' },
            [PSCustomObject]@{ Path = $lower; LineNumber = 1; Line = 'function A {}' }
        )
        { Assert-ContentSearchParity -NativeResult $natHits -AcceleratedItems $accMissingLower -BaselineItems $natHits.Matches -Pattern 'function' -CaseInsensitivePath:$false } |
            Should -Throw -ExpectedMessage '*set mismatch*'
        { Assert-ContentSearchParity -NativeResult $natHits -AcceleratedItems $accMissingUpper -BaselineItems $natHits.Matches -Pattern 'function' -CaseInsensitivePath:$false } |
            Should -Throw -ExpectedMessage '*set mismatch*'
        Assert-ContentSearchParity -NativeResult $natHits -AcceleratedItems $accReversed -BaselineItems $natHits.Matches -Pattern 'function' -CaseInsensitivePath:$false |
            Should -BeTrue
    }

    It "honors -MaxResults in Find-FilesFast without returning extra entries" {
        $tmpDir = Join-Path ([IO.Path]::GetTempPath()) ('pcai-find-max-' + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
        try {
            1..5 | ForEach-Object { Set-Content -LiteralPath (Join-Path $tmpDir "sample-$_.ps1") -Value "function Test-$_ {}`n" -Encoding UTF8 }
            $mod = Import-Module (Join-Path $script:ProjectRoot 'Modules\PC-AI.Acceleration\PC-AI.Acceleration.psd1') -Force -PassThru
            $two = @(& $mod { param($p) Find-FilesFast -Path $p -Extension 'ps1' -MaxResults 2 } $tmpDir)
            $all = @(& $mod { param($p) Find-FilesFast -Path $p -Extension 'ps1' -MaxResults 0 } $tmpDir)
            $two.Count | Should -Be 2
            $all.Count | Should -Be 5
            foreach ($item in $two) {
                $itemPath = if ($item -is [string]) { $item } elseif ($item.FullName) { $item.FullName } else { $item.Path }
                $itemPath | Should -Match '\.ps1$'
            }
        }
        finally {
            Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    It "does not fail in Get-PcaiPerfToolPath when USERPROFILE is unset" {
        $helperPath = Join-Path $script:ProjectRoot 'Modules\PC-AI.Acceleration\Private\Get-PcaiPerfToolPath.ps1'
        $savedUserProfile = $env:USERPROFILE
        $savedPcaiRoot = $env:PCAI_ROOT
        try {
            $env:USERPROFILE = $null
            $env:PCAI_ROOT = $null
            function Get-RustToolPath { param([string]$ToolName) return $null }
            . $helperPath
            { Get-PcaiPerfToolPath } | Should -Not -Throw
        }
        finally {
            $env:USERPROFILE = $savedUserProfile
            $env:PCAI_ROOT = $savedPcaiRoot
        }
    }

    It "exposes -PreferRepoNative, detects external PCAI_NATIVE_DIR redirects, and wires NativeProvenance" {
        $tokens = $null
        $errors = $null
        $ast = [Management.Automation.Language.Parser]::ParseFile($script:BenchmarkScript, [ref]$tokens, [ref]$errors)
        $errors.Count | Should -Be 0

        $paramNames = @($ast.ParamBlock.Parameters | ForEach-Object { $_.Name.VariablePath.UserPath })
        $paramNames | Should -Contain 'PreferRepoNative'

        $fnAst = $ast.Find({ param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Resolve-BenchmarkNativeOverride' }, $true)
        $fnAst | Should -Not -BeNullOrEmpty
        . ([scriptblock]::Create($fnAst.Extent.Text))

        $repoDir = Join-Path $TestDrive 'repo-checkout'
        $repoBin = Join-Path $repoDir 'bin'
        $outsideDir = Join-Path $TestDrive 'outside-bridge'
        New-Item -ItemType Directory -Path $repoBin, $outsideDir -Force | Out-Null

        # Missing repo DLL + -PreferRepoNative -> ShouldOverride is false, RedirectedOutsideRepo stays true
        $missing = Resolve-BenchmarkNativeOverride -RepoRoot $repoDir -PreferRepoNative -EnvNativeDir $outsideDir -CoreFileName 'pcai_core_lib.dll'
        $missing.ShouldOverride | Should -BeFalse
        $missing.RepoCoreExists | Should -BeFalse
        $missing.RedirectedOutsideRepo | Should -BeTrue

        # Default cross-platform core library filename matches host OS
        $hostDefault = Resolve-BenchmarkNativeOverride -RepoRoot $repoDir
        $expectedHostFile = if ($IsWindows) { 'pcai_core_lib.dll' } elseif ($IsMacOS) { 'libpcai_core_lib.dylib' } else { 'libpcai_core_lib.so' }
        $hostDefault.CoreFileName | Should -BeExactly $expectedHostFile

        # External PCAI_CORE_LIB_PATH triggers RedirectedOutsideRepo even when PCAI_NATIVE_DIR is empty
        $outsideCore = Join-Path $outsideDir 'pcai_core_lib.dll'
        $extCore = Resolve-BenchmarkNativeOverride -RepoRoot $repoDir -EnvCoreLibPath $outsideCore -CoreFileName 'pcai_core_lib.dll'
        $extCore.RedirectedOutsideRepo | Should -BeTrue
        $extCore.CoreLibOutsideRepo | Should -BeTrue

        # Present repo DLL + -PreferRepoNative -> ShouldOverride is true targeting repo bin DLL
        $coreFile = Join-Path $repoBin 'pcai_core_lib.dll'
        Set-Content -LiteralPath $coreFile -Value 'fixture' -Encoding UTF8
        $prefer = Resolve-BenchmarkNativeOverride -RepoRoot $repoDir -PreferRepoNative -EnvNativeDir $outsideDir -EnvCoreLibPath $outsideCore -CoreFileName 'pcai_core_lib.dll'
        $prefer.ShouldOverride | Should -BeTrue
        $prefer.TargetCorePath | Should -BeExactly $coreFile
        $prefer.RedirectedOutsideRepo | Should -BeFalse

        # Without -PreferRepoNative: external redirect flagged true; internal path flagged false
        $ext = Resolve-BenchmarkNativeOverride -RepoRoot $repoDir -EnvNativeDir $outsideDir -CoreFileName 'pcai_core_lib.dll'
        $ext.RedirectedOutsideRepo | Should -BeTrue
        $int = Resolve-BenchmarkNativeOverride -RepoRoot $repoDir -EnvNativeDir $repoBin -CoreFileName 'pcai_core_lib.dll'
        $int.RedirectedOutsideRepo | Should -BeFalse

        $scriptText = Get-Content -LiteralPath $script:BenchmarkScript -Raw -Encoding UTF8
        $scriptText | Should -Match 'NativeProvenance\s*=\s*\$nativeProvenance'
        $scriptText | Should -Match 'EffectiveEnvNativeDir\s*=\s*\[System\.Environment\]::GetEnvironmentVariable\(''PCAI_NATIVE_DIR'''
        $scriptText | Should -Match 'EffectiveEnvCoreLibPath\s*=\s*\[System\.Environment\]::GetEnvironmentVariable\(''PCAI_CORE_LIB_PATH'''
        $scriptText | Should -Match '\$nativeAdmitted'
        $scriptText | Should -Match 'CoreLibraryPath\s*=\s*if\s*\(\$nativeAdmitted'
        $scriptText | Should -Match 'NativeCoreLib:'
    }
}

# These benchmark cases invoke the native pcai_core_lib.dll (direct-core-probe, content-search).
# Intentionally tagged Windows (not Portable) — require a built DLL to run.
Describe "Invoke-PcaiToolingBenchmarks - NativeDll" -Tag 'Unit', 'Benchmarks', 'Acceleration', 'Windows' -Skip:(-not $script:HasNativeCore) {
    BeforeAll {
        # Compute runtime pcai-perf availability in Run scope using the exact Get-PcaiPerfToolPath
        # probe that process-snapshot calls, keeping Pester 5 Discovery/Run scope isolated and
        # avoiding loading PC-AI.Acceleration in Portable/Linux runs.
        $accelMod = Import-Module (Join-Path $script:ProjectRoot 'Modules\PC-AI.Acceleration\PC-AI.Acceleration.psd1') -Force -PassThru
        $script:HasPcaiPerfInAccel = [bool](& $accelMod {
            $p = Get-PcaiPerfToolPath
            $p -and (Test-Path -LiteralPath $p -PathType Leaf)
        })
    }
    It "records memory metrics for the direct Rust probe case" {
        $result = & $script:BenchmarkScript -CaseId 'direct-core-probe' -OutputRoot $script:ReportRoot -SkipCapabilities -PassThru
        $report = Get-Content -Path $result.JsonReportPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $row = @($report.Results | Where-Object CaseId -eq 'direct-core-probe' | Select-Object -First 1)[0]

        $row | Should -Not -BeNullOrEmpty
        $row.MeanMs | Should -BeGreaterThan 0
        $row.WorkingSetDeltaMeanBytes | Should -Not -BeNullOrEmpty
        $row.PrivateMemoryDeltaMeanBytes | Should -Not -BeNullOrEmpty
        $row.ManagedAllocatedMeanBytes | Should -Not -BeNullOrEmpty
    }

    It "emits content-search rows for all expected backends with memory metrics" {
        $result = & $script:BenchmarkScript -CaseId 'content-search' -OutputRoot $script:ReportRoot -SkipCapabilities -PassThru
        $report = Get-Content -Path $result.JsonReportPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $rows = @($report.Results | Where-Object CaseId -eq 'content-search')

        @($rows | Select-Object -ExpandProperty Backend | Sort-Object) | Should -Be @('accelerated', 'native', 'powershell')
        foreach ($row in $rows) {
            $row.WorkingSetDeltaMeanBytes | Should -Not -BeNullOrEmpty
            $row.PrivateMemoryDeltaMeanBytes | Should -Not -BeNullOrEmpty
            $row.ManagedAllocatedMeanBytes | Should -Not -BeNullOrEmpty
        }
    }

    It "emits a shared-cache benchmark row with memory metrics" {
        $result = & $script:BenchmarkScript -CaseId 'shared-cache-hit' -OutputRoot $script:ReportRoot -SkipCapabilities -PassThru
        $report = Get-Content -Path $result.JsonReportPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $row = @($report.Results | Where-Object CaseId -eq 'shared-cache-hit' | Select-Object -First 1)[0]

        $row | Should -Not -BeNullOrEmpty
        $row.Backend | Should -Be 'powershell'
        $row.MeanMs | Should -BeGreaterThan 0
        $row.ManagedAllocatedMeanBytes | Should -Not -BeNullOrEmpty
    }

    It "emits an external-cache-status benchmark row" {
        $result = & $script:BenchmarkScript -CaseId 'external-cache-status' -OutputRoot $script:ReportRoot -SkipCapabilities -PassThru
        $report = Get-Content -Path $result.JsonReportPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $row = @($report.Results | Where-Object CaseId -eq 'external-cache-status' | Select-Object -First 1)[0]

        $row | Should -Not -BeNullOrEmpty
        $row.Backend | Should -Be 'powershell'
        $row.MeanMs | Should -BeGreaterThan 0
    }

    It "emits an acceleration-stack benchmark row" {
        $result = & $script:BenchmarkScript -CaseId 'acceleration-stack' -OutputRoot $script:ReportRoot -SkipCapabilities -PassThru
        $report = Get-Content -Path $result.JsonReportPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $row = @($report.Results | Where-Object CaseId -eq 'acceleration-stack' | Select-Object -First 1)[0]

        $row | Should -Not -BeNullOrEmpty
        $row.Backend | Should -Be 'powershell'
        $row.MeanMs | Should -BeGreaterThan 0
    }

    It "emits process-snapshot rows for available backends only" {
        $result = & $script:BenchmarkScript -CaseId 'process-snapshot' -OutputRoot $script:ReportRoot -SkipCapabilities -PassThru
        $report = Get-Content -Path $result.JsonReportPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $rows = @($report.Results | Where-Object CaseId -eq 'process-snapshot')

        $expected = @('native', 'powershell')
        if ($script:HasPcaiPerfInAccel) { $expected = @('accelerated', 'native', 'powershell') }
        @($rows | Select-Object -ExpandProperty Backend | Sort-Object) | Should -Be $expected
        foreach ($row in $rows) {
            $row.MeanMs | Should -BeGreaterThan 0
            $row.ManagedAllocatedMeanBytes | Should -Not -BeNullOrEmpty
        }
    }

    It "emits perf-worker-hash-list rows when pcai-perf is available" -Skip:(-not $script:HasPcaiPerfForDiscovery) {
        $result = & $script:BenchmarkScript -CaseId 'perf-worker-hash-list' -OutputRoot $script:ReportRoot -SkipCapabilities -PassThru
        $report = Get-Content -Path $result.JsonReportPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $rows = @($report.Results | Where-Object CaseId -eq 'perf-worker-hash-list')

        $backends = @($rows | Select-Object -ExpandProperty Backend | Sort-Object)
        $backends | Should -Contain 'direct-cli'
        $backends | Should -Contain 'powershell'
        foreach ($row in $rows) {
            $row.MeanMs | Should -BeGreaterThan 0
        }
    }
}
