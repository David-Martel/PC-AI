#Requires -Version 7.0
BeforeAll {
    $repo = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
    . (Join-Path $repo 'Modules/PC-AI.Acceleration/Private/Initialize-RustTools.ps1')
    . (Join-Path $repo 'Modules/PC-AI.Acceleration/Public/Search-ContentFast.ps1')
    . (Join-Path $repo 'Modules/PC-AI.Acceleration/Public/Search-LogsFast.ps1')
    # Cache/path collaborators are routing seams; these fixtures exercise the
    # maintained search implementations, not cache or native DLL availability.
    function Resolve-PcaiPath { param($Path) $Path }
    function Get-PcaiCacheKey { param($Category, $Parameters) 'fixture-key' }
    function Get-PcaiCachedValue { param($Key, $TtlSeconds) $null }
    function Set-PcaiCachedValue { param($Key, $Value) $Value }
    $script:QualifiedRg = @(Get-Command rg -CommandType Application -ErrorAction Stop)[0].Source
    if (-not [IO.File]::Exists($script:QualifiedRg)) { throw 'Selected ripgrep is not an existing executable.' }
}

Describe 'Acceleration content and log search contracts' -Tag 'Unit', 'Acceleration' {
    BeforeEach {
        $script:SearchFixture = Join-Path $TestDrive ([guid]::NewGuid().ToString('N'))
        $null = New-Item -ItemType Directory -Path $script:SearchFixture
        [IO.File]::WriteAllText((Join-Path $script:SearchFixture 'first.log'), "before`nalpha a.b`nALPHA a+b`naXb`na+b`na.b`nalpha tail`nafter`n")
        [IO.File]::WriteAllText((Join-Path $script:SearchFixture 'second.log'), "alpha second`nother`nalpha third`n")
        [IO.File]::WriteAllText((Join-Path $script:SearchFixture 'other.txt'), "alpha excluded`n")
        Mock Get-RustToolPath { $script:QualifiedRg }
        Mock Search-WithPcaiNativeContent { $null }
        Mock Search-WithPcaiNativeLogs { $null }
    }

    It 'returns exact real ripgrep content positions and file filtering' {
        $result = @(Search-ContentFast -Path $script:SearchFixture -Pattern '^alpha' -FilePattern '*.log' -CaseSensitive)
        $result | Should -HaveCount 4
        @($result.LineNumber | Sort-Object) | Should -Be @(1,2,3,7)
        @($result | Where-Object Tool -ne 'ripgrep') | Should -HaveCount 0
        @($result | Where-Object { $_.Path -like '*.txt' }) | Should -HaveCount 0
    }
    It 'uses case-insensitive matching unless explicitly requested' {
        @(Search-ContentFast -Path $script:SearchFixture -Pattern '^alpha' -FilePattern '*.log') | Should -HaveCount 5
    }
    It 'preserves literal punctuation under the actual fixed-string backend' -ForEach @(
        @{ Literal = 'a.b'; Lines = @(2,6) },
        @{ Literal = 'a+b'; Lines = @(3,5) }
    ) {
        $result = @(Search-ContentFast -Path (Join-Path $script:SearchFixture 'first.log') -LiteralPattern $Literal)
        @($result.LineNumber | Sort-Object) | Should -Be $Lines
    }
    It 'limits the complete content result set across several files' {
        @(Search-ContentFast -Path $script:SearchFixture -Pattern alpha -FilePattern '*.log' -MaxResults 2) | Should -HaveCount 2
    }
    It 'returns each matching file once in FilesOnly mode' {
        $result = @(Search-ContentFast -Path $script:SearchFixture -Pattern alpha -FilePattern '*.log' -FilesOnly)
        $result | Should -HaveCount 2
        @($result.Path | Sort-Object -Unique) | Should -HaveCount 2
    }
    It 'applies the public global bound to FilesOnly results too' {
        @(Search-ContentFast -Path $script:SearchFixture -Pattern alpha -FilePattern '*.log' -FilesOnly -MaxResults 1) | Should -HaveCount 1
    }
    It 'ignores a user ripgrep config that would change case, bounds or columns' {
        # Why: ripgrep reads RIPGREP_CONFIG_PATH before its arguments, and the fleet's config sets --smart-case,
        # --max-columns and similar defaults. A -CaseSensitive search then matched case-insensitively and long lines
        # came back elided. The search functions must answer for their own parameters only, so they pass --no-config.
        $config = Join-Path $script:SearchFixture 'user-ripgrep.config'
        [IO.File]::WriteAllText($config, "--ignore-case`n--max-count=1`n--max-columns=3`n")
        $saved = $env:RIPGREP_CONFIG_PATH
        try {
            $env:RIPGREP_CONFIG_PATH = $config
            $content = @(Search-ContentFast -Path $script:SearchFixture -Pattern '^alpha' -FilePattern '*.log' -CaseSensitive)
            $logs = @(Search-LogsFast -Path $script:SearchFixture -Pattern '^alpha' -Include '*.log' -CaseSensitive)
        } finally { $env:RIPGREP_CONFIG_PATH = $saved }
        $content | Should -HaveCount 4
        @($content | Where-Object Line -ceq 'ALPHA a+b') | Should -HaveCount 0
        @($content | Where-Object Line -ceq 'alpha a.b') | Should -HaveCount 1
        $logs | Should -HaveCount 4
    }
    It 'is not blinded by per-user ripgrep ignore files, but keeps the repository''s .gitignore' {
        # Why: ripgrep walks up from the search path and applies every .ignore/.rgignore/.gitignore it finds. A
        # ~/.rgignore with *.log made Search-ContentFast and Search-LogsFast return nothing for every log under the
        # user profile, on the owner's own host. Results must depend only on the searched tree and the parameters.
        # Control: a repository's .gitignore still hides a file unless -NoIgnore is given, also when the search starts
        # in a subdirectory below that .gitignore, so the flags did not simply switch all ignore handling off.
        $outer = Join-Path $script:SearchFixture 'profile'
        $logs = Join-Path $outer 'logs'
        $null = New-Item -ItemType Directory -Path $logs
        foreach ($name in '.rgignore', '.ignore') { [IO.File]::WriteAllText((Join-Path $outer $name), "*.log`n") }
        [IO.File]::WriteAllText((Join-Path $logs '.rgignore'), "*.log`n")
        [IO.File]::WriteAllText((Join-Path $logs 'app.log'), "needle-behind-ignore`n")
        @(Search-ContentFast -Path $logs -LiteralPattern 'needle-behind-ignore') | Should -HaveCount 1
        @(Search-LogsFast -Path $logs -Pattern 'needle-behind-ignore' -Include @()) | Should -HaveCount 1
        $repo = Join-Path $script:SearchFixture 'repo'
        $null = New-Item -ItemType Directory -Path (Join-Path $repo '.git')
        [IO.File]::WriteAllText((Join-Path $repo '.gitignore'), "secret.log`n")
        $sub = Join-Path $repo 'sub'
        $null = New-Item -ItemType Directory -Path $sub
        [IO.File]::WriteAllText((Join-Path $sub 'secret.log'), "needle-in-gitignored`n")
        @(Search-ContentFast -Path $repo -LiteralPattern 'needle-in-gitignored') | Should -HaveCount 0
        @(Search-ContentFast -Path $sub -LiteralPattern 'needle-in-gitignored') | Should -HaveCount 0
        @(Search-LogsFast -Path $sub -Pattern 'needle-in-gitignored' -Include @()) | Should -HaveCount 0
        @(Search-ContentFast -Path $sub -LiteralPattern 'needle-in-gitignored' -NoIgnore) | Should -HaveCount 1
    }
    It 'treats an empty successful search as no matches' {
        @(Search-ContentFast -Path $script:SearchFixture -Pattern missing) | Should -HaveCount 0
    }
    It 'reports malformed regular expressions as a failure rather than empty success' {
        { Search-ContentFast -Path $script:SearchFixture -Pattern '[' -ErrorAction Stop -WarningAction SilentlyContinue } | Should -Throw
    }
    It 'does not interpret a leading hyphen pattern as a CLI option' {
        [IO.File]::WriteAllText((Join-Path $script:SearchFixture 'hyphen.log'), "-needle`n")
        $result = @(Search-ContentFast -Path $script:SearchFixture -LiteralPattern '-needle')
        $result | Should -HaveCount 1
        $result[0].Line | Should -BeExactly '-needle'
    }
    It 'includes ignored private fixture content when NoIgnore is selected' {
        [IO.File]::WriteAllText((Join-Path $script:SearchFixture '.ignore'), "hidden.log`n")
        [IO.File]::WriteAllText((Join-Path $script:SearchFixture 'hidden.log'), "needle-hidden`n")
        @(Search-ContentFast -Path $script:SearchFixture -Pattern 'needle-hidden' -NoIgnore) | Should -HaveCount 1
    }
    It 'accepts NoIgnore when only the maintained PowerShell fallback is available' {
        Mock Get-RustToolPath { $null }
        $result = @(Search-ContentFast -Path $script:SearchFixture -LiteralPattern 'a.b' -NoIgnore -ThrottleLimit 1)
        $result | Should -HaveCount 2
        @($result.LineNumber | Sort-Object) | Should -Be @(2,6)
    }
    It 'returns a public log count across matching files with colon-bearing paths' {
        $result = Search-LogsFast -Path $script:SearchFixture -Pattern '^alpha' -Include '*.log' -CaseSensitive -CountOnly
        $result.Count | Should -Be 4
        $result.Tool | Should -BeExactly 'ripgrep'
    }
    It 'honors the documented per-file log match bound' {
        $result = @(Search-LogsFast -Path $script:SearchFixture -Pattern alpha -Include '*.log' -MaxCount 1)
        $result | Should -HaveCount 2
        @($result | Group-Object Path | Where-Object Count -ne 1) | Should -HaveCount 0
    }
    It 'returns zero for a successful count with no matching logs' {
        (Search-LogsFast -Path $script:SearchFixture -Pattern missing -Include '*.log' -CountOnly).Count | Should -Be 0
    }
    It 'reports an actual invalid log regex instead of returning empty success' {
        { Search-LogsFast -Path $script:SearchFixture -Pattern '[' -ErrorAction Stop -WarningAction SilentlyContinue } | Should -Throw
    }
    It 'refuses plausible partial match output when its actual native child exits with an error' {
        $shim = Join-Path $script:SearchFixture 'partial-search.cmd'
        [IO.File]::WriteAllText($shim, "@echo off`r`necho {`"type`":`"match`",`"data`":{`"path`":{`"text`":`"partial.log`"},`"line_number`":1,`"lines`":{`"text`":`"alpha`"},`"submatches`":[]}}`r`nexit /b 2`r`n")
        { Search-WithRipgrepAdvanced -Path $script:SearchFixture -SearchPattern alpha -RgPath $shim -WarningAction SilentlyContinue } | Should -Throw '*exit code 2*'
        { Search-WithRipgrep -Path $script:SearchFixture -Pattern alpha -RgPath $shim -WarningAction SilentlyContinue } | Should -Throw '*exit code 2*'
    }
    It 'refuses plausible count output when its actual native child exits with an error' {
        $shim = Join-Path $script:SearchFixture 'partial-count.cmd'
        [IO.File]::WriteAllText($shim, "@echo off`r`necho 99`r`nexit /b 2`r`n")
        { Search-WithRipgrep -Path $script:SearchFixture -Pattern alpha -CountOnly -RgPath $shim -WarningAction SilentlyContinue } | Should -Throw '*exit code 2*'
    }
    It 'matches and counts actual files through the PowerShell log fallback' {
        Mock Get-RustToolPath { $null }
        $result = @(Search-LogsFast -Path $script:SearchFixture -Pattern '^alpha' -Include '*.log' -CaseSensitive)
        $result | Should -HaveCount 4
        (Search-LogsFast -Path $script:SearchFixture -Pattern '^alpha' -Include '*.log' -CaseSensitive -CountOnly).Count | Should -Be 4
    }
    It 'applies the same per-file log bound through the PowerShell fallback' {
        Mock Get-RustToolPath { $null }
        $result = @(Search-LogsFast -Path $script:SearchFixture -Pattern alpha -Include '*.log' -MaxCount 1)
        $result | Should -HaveCount 2
        (Search-LogsFast -Path $script:SearchFixture -Pattern alpha -Include '*.log' -MaxCount 1 -CountOnly).Count | Should -Be 2
    }
    It 'routes explicit NoIgnore=<Value> safely with synthetic native availability in a fresh process' -ForEach @(
        @{ Value = 'false'; Tool = 'pcai_native'; NativeCalls = 1 },
        @{ Value = 'true'; Tool = 'ripgrep'; NativeCalls = 0 }
    ) {
        # The ephemeral type tests public argument routing only. It never loads
        # a native DLL and cannot persist in the parent test process.
        $childScript = Join-Path $script:SearchFixture 'availability-route.ps1'
        $body = @'
param($Source, $InputFile, $Rg, $NoIgnoreValue)
$ErrorActionPreference='Stop'
Add-Type 'namespace PcaiNative { public static class PcaiCore { public static bool IsAvailable { get { return true; } } } }'
. $Source
function Resolve-PcaiPath { param($Path) $Path }
function Get-PcaiCacheKey { param($Category,$Parameters) 'fixture' }
function Get-PcaiCachedValue { param($Key,$TtlSeconds) $null }
function Set-PcaiCachedValue { param($Key,$Value) $Value }
$script:RgLookups=0
function Get-RustToolPath { param($ToolName) $script:RgLookups++; $Rg }
$script:Calls=0
function Invoke-PcaiNativeContentSearch {
    param($Pattern,$Path,$FilePattern,$MaxResults,$ContextLines)
    $script:Calls++
    [pscustomobject]@{Matches=@([pscustomobject]@{Path=$Path;LineNumber=2;Line='alpha a.b';Before=@();After=@()})}
}
$result=@(Search-ContentFast -Path $InputFile -Pattern '^alpha a[.]b$' -CaseSensitive -NoIgnore:($NoIgnoreValue -eq 'true'))
if($result.Count -ne 1){throw "Routing result count differs: $($result.Count), calls=$script:Calls"}
[ordered]@{Tool=$result[0].Tool;NativeCalls=$script:Calls;RgLookups=$script:RgLookups;Line=$result[0].Line}|ConvertTo-Json -Compress
'@
        [IO.File]::WriteAllText($childScript, $body)
        $source = Join-Path $repo 'Modules/PC-AI.Acceleration/Public/Search-ContentFast.ps1'
        $output = & ([Environment]::ProcessPath) -NoLogo -NoProfile -File $childScript $source (Join-Path $script:SearchFixture 'first.log') $script:QualifiedRg $Value
        $LASTEXITCODE | Should -Be 0
        $result = ($output -join "`n") | ConvertFrom-Json
        $result.Tool | Should -BeExactly $Tool
        $result.NativeCalls | Should -Be $NativeCalls
        $result.RgLookups | Should -Be $(if ($Value -eq 'false') { 0 } else { 1 })
        $result.Line | Should -BeExactly 'alpha a.b'
    }

    It 'preserves native match schema, Context joining, MaxResults across patterns, JSON round-trip, and skips eager rg lookup' {
        $childScript = Join-Path $script:SearchFixture 'native-contract.ps1'
        $body = @'
param($Source, $InitSource, $FixtureDir)
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition "namespace PcaiNative { public static class PcaiCore { public static bool IsAvailable { get { return true; } } } public static class PcaiSearch { public static string LastRootPath; public static object SearchContent(string pattern, string rootPath, string filePattern, uint maxResults, uint contextLines) { LastRootPath = rootPath; return new { Matches = new System.Collections.Generic.List<object>() }; } } }"
. $Source
. $InitSource
function Resolve-PcaiPath { param($Path) $Path }
function Get-PcaiCacheKey { param($Category,$Parameters) [guid]::NewGuid().ToString('N') }
function Get-PcaiCachedValue { param($Key,$TtlSeconds) $null }
function Set-PcaiCachedValue { param($Key,$Value) $Value }
function Test-PcaiNativeAvailable { $true }
$script:RgLookups = 0
function Get-RustToolPath { param($ToolName) $script:RgLookups++; 'C:\fake\rg.exe' }

# Test 1: Invoke-PcaiNativeContentSearch with fully-qualified and relative paths
$fullFile = [System.IO.Path]::GetFullPath((Join-Path $FixtureDir 'first.log'))
$null = Invoke-PcaiNativeContentSearch -Pattern 'alpha' -Path $fullFile
$fqResult = [PcaiNative.PcaiSearch]::LastRootPath
Push-Location $FixtureDir
try {
    $null = Invoke-PcaiNativeContentSearch -Pattern 'alpha' -Path '.\first.log'
    $relResult = [PcaiNative.PcaiSearch]::LastRootPath
} finally {
    Pop-Location
}

# Test 2: Single-pattern context joining + JSON round-trip + zero eager rg lookup
function Invoke-PcaiNativeContentSearch {
    param($Pattern,$Path,$FilePattern,$MaxResults,$ContextLines)
    $list = [System.Collections.Generic.List[object]]::new()
    if ($FilePattern -eq '*.a') {
        $list.Add($null)
        $list.Add([pscustomobject]@{ Path = 'a1.log'; LineNumber = 10; Line = 'm1'; Before = @('b1','b2'); After = @('f1') })
        $list.Add([pscustomobject]@{ Path = 'a2.log'; LineNumber = 20; Line = 'm2'; Before = @(); After = @() })
    } elseif ($FilePattern -eq '*.b') {
        $list.Add([pscustomobject]@{ Path = 'b1.log'; LineNumber = 30; Line = 'm3'; Before = @('bp'); After = @('fa','fb') })
        $list.Add([pscustomobject]@{ Path = 'b2.log'; LineNumber = 40; Line = 'm4'; Before = @(); After = @() })
    } else {
        $list.Add([pscustomobject]@{ Path = $Path; LineNumber = 5; Line = 'hit'; Before = @('pre1','pre2'); After = @('post1') })
    }
    [pscustomobject]@{ Matches = $list }
}
$single = @(Search-ContentFast -Path $fullFile -Pattern 'hit' -Context 2 -CaseSensitive)
$singleJson = $single | ConvertTo-Json -Compress | ConvertFrom-Json
$multi = @(Search-ContentFast -Path $FixtureDir -Pattern 'm' -FilePattern @('*.a','*.b') -Context 1 -MaxResults 3 -CaseSensitive)

[ordered]@{
    RgLookups    = $script:RgLookups
    FqPath       = $fqResult
    RelPath      = $relResult
    SingleProps  = @($single[0].PSObject.Properties.Name | Sort-Object)
    SingleJson   = $singleJson
    MultiCount   = $multi.Count
    MultiLines   = @($multi | ForEach-Object { $_.Line })
    MultiBefore  = $multi[0].Before
    MultiAfter   = $multi[2].After
} | ConvertTo-Json -Depth 5 -Compress
'@
        [IO.File]::WriteAllText($childScript, $body)
        $source = Join-Path $repo 'Modules/PC-AI.Acceleration/Public/Search-ContentFast.ps1'
        $initSource = Join-Path $repo 'Modules/PC-AI.Acceleration/Private/Initialize-PcaiNative.ps1'
        $output = & ([Environment]::ProcessPath) -NoLogo -NoProfile -File $childScript $source $initSource $script:SearchFixture
        $LASTEXITCODE | Should -Be 0
        $res = ($output -join "`n") | ConvertFrom-Json
        $res.RgLookups | Should -Be 0
        $expectedFull = [System.IO.Path]::GetFullPath((Join-Path $script:SearchFixture 'first.log'))
        $res.FqPath | Should -BeExactly $expectedFull
        $res.RelPath | Should -BeExactly $expectedFull
        $res.SingleProps | Should -Be @('After', 'Before', 'Column', 'Line', 'LineNumber', 'Path', 'Tool')
        $res.SingleJson.Path | Should -BeExactly $expectedFull
        $res.SingleJson.LineNumber | Should -Be 5
        $res.SingleJson.Line | Should -BeExactly 'hit'
        $res.SingleJson.Column | Should -Be 0
        $res.SingleJson.Tool | Should -BeExactly 'pcai_native'
        $res.SingleJson.Before | Should -BeExactly "pre1`npre2"
        $res.SingleJson.After | Should -BeExactly 'post1'
        $res.MultiCount | Should -Be 3
        $res.MultiLines | Should -Be @('m1', 'm2', 'm3')
        $res.MultiBefore | Should -BeExactly "b1`nb2"
        $res.MultiAfter | Should -BeExactly "fa`nfb"
    }

    It 'falls back to ripgrep when native returns null, but returns empty without rg for valid zero-match native result' {
        $childScript = Join-Path $script:SearchFixture 'native-null-fallback.ps1'
        $body = @'
param($Source, $InputFile, $Rg, $Mode)
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition "namespace PcaiNative { public static class PcaiCore { public static bool IsAvailable { get { return true; } } } }"
. $Source
function Resolve-PcaiPath { param($Path) $Path }
function Get-PcaiCacheKey { param($Category,$Parameters) [guid]::NewGuid().ToString('N') }
function Get-PcaiCachedValue { param($Key,$TtlSeconds) $null }
function Set-PcaiCachedValue { param($Key,$Value) $Value }
$script:RgLookups = 0
function Get-RustToolPath { param($ToolName) $script:RgLookups++; $Rg }
function Invoke-PcaiNativeContentSearch {
    param($Pattern,$Path,$FilePattern,$MaxResults,$ContextLines)
    if ($Mode -eq 'null') { return $null }
    return [pscustomobject]@{ Matches = @() }
}
$items = @(Search-ContentFast -Path $InputFile -Pattern '^alpha a[.]b$' -CaseSensitive)
[ordered]@{
    Count     = $items.Count
    RgLookups = $script:RgLookups
    Tool      = if ($items.Count -gt 0) { $items[0].Tool } else { '' }
} | ConvertTo-Json -Compress
'@
        [IO.File]::WriteAllText($childScript, $body)
        $source = Join-Path $repo 'Modules/PC-AI.Acceleration/Public/Search-ContentFast.ps1'
        $inputFile = Join-Path $script:SearchFixture 'first.log'

        $nullOut = & ([Environment]::ProcessPath) -NoLogo -NoProfile -File $childScript $source $inputFile $script:QualifiedRg 'null'
        $LASTEXITCODE | Should -Be 0
        $nullRes = ($nullOut -join "`n") | ConvertFrom-Json
        $nullRes.Count | Should -Be 1
        $nullRes.RgLookups | Should -Be 1
        $nullRes.Tool | Should -BeExactly 'ripgrep'

        $emptyOut = & ([Environment]::ProcessPath) -NoLogo -NoProfile -File $childScript $source $inputFile $script:QualifiedRg 'empty'
        $LASTEXITCODE | Should -Be 0
        $emptyRes = ($emptyOut -join "`n") | ConvertFrom-Json
        $emptyRes.Count | Should -Be 0
        $emptyRes.RgLookups | Should -Be 0
    }
}
