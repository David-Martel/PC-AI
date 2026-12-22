#Requires -Version 7.0
<#
.SYNOPSIS
    Fast content search using ripgrep with parallel fallback

.DESCRIPTION
    Searches file contents using native PCAI search when available,
    then ripgrep (rg), with fallback to parallel Select-String using
    PS7+ ForEach-Object -Parallel.

.PARAMETER Path
    Path to search

.PARAMETER Pattern
    Regex pattern to search for

.PARAMETER LiteralPattern
    Search for literal string (no regex)

.PARAMETER FilePattern
    Glob pattern for files to search (e.g., "*.ps1")

.PARAMETER Context
    Lines of context before/after match

.PARAMETER IgnoreCase
    Case-insensitive search (default)

.PARAMETER WholeWord
    Match whole words only

.PARAMETER Invert
    Show non-matching lines

.EXAMPLE
    Search-ContentFast -Path "C:\Scripts" -Pattern "Get-Process" -FilePattern "*.ps1"
    Searches PowerShell files for Get-Process

.EXAMPLE
    Search-ContentFast -Path "." -LiteralPattern "TODO:" -Context 2
    Finds TODO comments with context

.OUTPUTS
    PSCustomObject[] with search results
#>
function Search-ContentFast {
    [CmdletBinding()]
    [OutputType([PSCustomObject[]])]
    param(
        [Parameter(Mandatory, Position = 0)]
        [string]$Path,

        [Parameter(Position = 1, ParameterSetName = 'Regex')]
        [string]$Pattern,

        [Parameter(ParameterSetName = 'Literal')]
        [string]$LiteralPattern,

        [Parameter()]
        [string[]]$FilePattern,

        [Parameter()]
        [int]$Context = 0,

        [Parameter()]
        [switch]$CaseSensitive,

        [Parameter()]
        [switch]$WholeWord,

        [Parameter()]
        [switch]$Invert,

        [Parameter()]
        [int]$MaxResults = 0,

        [Parameter()]
        [switch]$FilesOnly,

        [Parameter()]
        [int]$ThrottleLimit = [Environment]::ProcessorCount
        ,
        [Parameter()]
        [switch]$NoIgnore
    )

    $searchPattern = if ($LiteralPattern) {
        [regex]::Escape($LiteralPattern)
    }
    else {
        $Pattern
    }

    $resolvedPath = Resolve-PcaiPath -Path $Path
    $cacheKey = Get-PcaiCacheKey -Category 'search-content' -Parameters @{
        path          = $resolvedPath
        pattern       = $searchPattern
        literal       = $LiteralPattern
        filePattern   = (@($FilePattern) -join ',')
        context       = $Context
        caseSensitive = [bool]$CaseSensitive
        wholeWord     = [bool]$WholeWord
        invert        = [bool]$Invert
        maxResults    = $MaxResults
        filesOnly     = [bool]$FilesOnly
        noIgnore      = [bool]$NoIgnore
    }

    $cached = Get-PcaiCachedValue -Key $cacheKey -TtlSeconds 15
    if ($null -ne $cached) {
        return @($cached)
    }

    $nativeType = ([System.Management.Automation.PSTypeName]'PcaiNative.PcaiCore').Type
    if ($nativeType -and [PcaiNative.PcaiCore]::IsAvailable -and -not $FilesOnly -and -not $Invert -and -not $NoIgnore) {
        $nativeParameters = @{} + $PSBoundParameters
        $nativeParameters.Remove('NoIgnore')
        $nativeParameters['Path'] = $resolvedPath
        $nativeResults = Search-WithPcaiNativeContent @nativeParameters -SearchPattern $searchPattern
        if ($null -ne $nativeResults) {
            $cachedValue = if ($nativeResults -is [System.Array]) { $nativeResults } else { @($nativeResults) }
            $null = Set-PcaiCachedValue -Key $cacheKey -Value $cachedValue
            return $cachedValue
        }
    }

    $rgPath = Get-RustToolPath -ToolName 'rg'
    $useRipgrep = $null -ne $rgPath -and (Test-Path $rgPath)

    if ($useRipgrep) {
        $results = @(Search-WithRipgrepAdvanced @PSBoundParameters -SearchPattern $searchPattern -RgPath $rgPath)
        return @(Set-PcaiCachedValue -Key $cacheKey -Value $results)
    }
    else {
        Write-Verbose "ripgrep not available, using parallel Select-String"
        $results = @(Search-WithParallelSelectString @PSBoundParameters -SearchPattern $searchPattern)
        return @(Set-PcaiCachedValue -Key $cacheKey -Value $results)
    }
}

<#
.SYNOPSIS
    Search file contents using the native PCAI core engine.

.PARAMETER Path
    Path to search.

.PARAMETER Pattern
    Regex pattern to search for.

.PARAMETER LiteralPattern
    Literal pattern (not used by native path).

.PARAMETER FilePattern
    File glob patterns to include.

.PARAMETER Context
    Number of context lines to include.

.PARAMETER CaseSensitive
    Enable case-sensitive matching.

.PARAMETER WholeWord
    Match whole words only.

.PARAMETER Invert
    Invert matches (not supported in native path).

.PARAMETER MaxResults
    Maximum matches to return.

.PARAMETER FilesOnly
    Return files only (not supported in native path).

.PARAMETER ThrottleLimit
    Throttle limit (not used by native path).

.PARAMETER SearchPattern
    Prepared regex pattern to use.
#>
function Search-WithPcaiNativeContent {
    [CmdletBinding()]
    param(
        [string]$Path,
        [string]$Pattern,
        [string]$LiteralPattern,
        [string[]]$FilePattern,
        [int]$Context,
        [switch]$CaseSensitive,
        [switch]$WholeWord,
        [switch]$Invert,
        [int]$MaxResults,
        [switch]$FilesOnly,
        [int]$ThrottleLimit,
        [string]$SearchPattern
    )

    $nativePattern = $SearchPattern
    if ($WholeWord -and $nativePattern) {
        $nativePattern = "\b(?:$nativePattern)\b"
    }
    if (-not $CaseSensitive) {
        $nativePattern = "(?i)$nativePattern"
    }

    if ($FilePattern -and $FilePattern.Count -gt 0) { $patterns = @($FilePattern) }
    else { $patterns = [object[]]::new(1) }
    $hasContext = $Context -gt 0
    if ($null -eq $script:HasNativeProjectMatches) {
        $searchType = ([System.Management.Automation.PSTypeName]'PcaiNative.PcaiSearch').Type
        $script:HasNativeProjectMatches = [bool]($searchType -and $searchType.GetMethod('ProjectMatches'))
    }
    $contentResultType = if ($script:HasNativeProjectMatches) {
        ([System.Management.Automation.PSTypeName]'PcaiNative.ContentSearchResult').Type
    }
    else {
        $null
    }

    if ($patterns.Count -eq 1) {
        try {
            $remaining = if ($MaxResults -gt 0) { [uint64]$MaxResults } else { [uint64]0 }
            $nativeResult = Invoke-PcaiNativeContentSearch -Pattern $nativePattern -Path $Path -FilePattern $patterns[0] -MaxResults $remaining -ContextLines $Context
            if ($null -eq $nativeResult) {
                return $null
            }
            if ($contentResultType -and ($nativeResult -is $contentResultType) -and -not $nativeResult.IsSuccess) {
                return $null
            }
            if (-not $nativeResult.Matches) {
                return ,@()
            }

            if ($contentResultType -and ($nativeResult -is $contentResultType)) {
                return ,([PcaiNative.PcaiSearch]::ProjectMatches($nativeResult, $MaxResults, $hasContext, 'pcai_native'))
            }

            $rawMatches = if ($nativeResult.Matches -is [System.Collections.IList]) {
                $nativeResult.Matches
            }
            else {
                @($nativeResult.Matches)
            }
            $rawCount = $rawMatches.Count
            $take = if ($MaxResults -gt 0 -and $rawCount -gt $MaxResults) { $MaxResults } else { $rawCount }
            $out = [object[]]::new($take)
            $outIndex = 0

            for ($i = 0; $i -lt $rawCount -and $outIndex -lt $take; $i++) {
                $match = $rawMatches[$i]
                if ($null -eq $match) {
                    continue
                }
                $before = if ($hasContext -and $match.Before) { $match.Before -join "`n" } else { '' }
                $after = if ($hasContext -and $match.After) { $match.After -join "`n" } else { '' }
                $out[$outIndex] = [PSCustomObject]@{
                    Path       = $match.Path
                    LineNumber = $match.LineNumber
                    Line       = $match.Line
                    Column     = 0
                    Tool       = 'pcai_native'
                    Before     = $before
                    After      = $after
                }
                $outIndex++
            }

            if ($outIndex -lt $take) {
                [Array]::Resize([ref]$out, $outIndex)
            }
            return ,$out
        }
        catch {
            return $null
        }
    }

    $results = [System.Collections.Generic.List[object]]::new()

    foreach ($pattern in $patterns) {
        try {
            $remaining = if ($MaxResults -gt 0) { [uint64]($MaxResults - $results.Count) } else { [uint64]0 }
            if ($MaxResults -gt 0 -and $remaining -le 0) { break }

            $nativeResult = Invoke-PcaiNativeContentSearch -Pattern $nativePattern -Path $Path -FilePattern $pattern -MaxResults $remaining -ContextLines $Context
            if ($null -eq $nativeResult) {
                return $null
            }
            if ($contentResultType -and ($nativeResult -is $contentResultType) -and -not $nativeResult.IsSuccess) {
                return $null
            }
            if (-not $nativeResult.Matches) {
                continue
            }

            if ($contentResultType -and ($nativeResult -is $contentResultType)) {
                $projected = [PcaiNative.PcaiSearch]::ProjectMatches($nativeResult, [int]$remaining, $hasContext, 'pcai_native')
                if ($projected.Length -gt 0) {
                    $results.AddRange([object[]]$projected)
                }
                if ($MaxResults -gt 0 -and $results.Count -ge $MaxResults) {
                    break
                }
                continue
            }

            $rawMatches = if ($nativeResult.Matches -is [System.Collections.IList]) {
                $nativeResult.Matches
            }
            else {
                @($nativeResult.Matches)
            }
            $rawCount = $rawMatches.Count

            for ($i = 0; $i -lt $rawCount; $i++) {
                $match = $rawMatches[$i]
                if ($null -eq $match) {
                    continue
                }
                $before = if ($hasContext -and $match.Before) { $match.Before -join "`n" } else { '' }
                $after = if ($hasContext -and $match.After) { $match.After -join "`n" } else { '' }
                $results.Add([PSCustomObject]@{
                    Path       = $match.Path
                    LineNumber = $match.LineNumber
                    Line       = $match.Line
                    Column     = 0
                    Tool       = 'pcai_native'
                    Before     = $before
                    After      = $after
                })

                if ($MaxResults -gt 0 -and $results.Count -ge $MaxResults) {
                    break
                }
            }
        }
        catch {
            return $null
        }

        if ($MaxResults -gt 0 -and $results.Count -ge $MaxResults) {
            break
        }
    }

    return ,$results.ToArray()
}

function Search-WithRipgrepAdvanced {
    [CmdletBinding()]
    param(
        [string]$Path,
        [string]$Pattern,
        [string]$LiteralPattern,
        [string[]]$FilePattern,
        [int]$Context,
        [switch]$CaseSensitive,
        [switch]$WholeWord,
        [switch]$Invert,
        [int]$MaxResults,
        [switch]$FilesOnly,
        [int]$ThrottleLimit,
        [string]$SearchPattern,
        [string]$RgPath,
        [switch]$NoIgnore
    )

    # --no-config: ripgrep reads RIPGREP_CONFIG_PATH before these arguments, so a user's defaults (--smart-case,
    # --max-columns, --max-count) would change what this function returns. Its parameters alone decide the search.
    # Per-user ignore files must not hide results either. --no-ignore-dot drops ripgrep's .ignore/.rgignore files, wherever
    # they sit (a ~/.rgignore with *.log hid every log under the user profile), and --no-ignore-global drops git's
    # core.excludesFile. The repository's .gitignore files still apply, including one above Path when Path is inside the
    # repository, so a search matches what git tracks; -NoIgnore turns them off too.
    $args = @('--no-config', '--no-ignore-dot', '--no-ignore-global')

    # File patterns
    foreach ($fp in $FilePattern) {
        $args += '-g'
        $args += $fp
    }

    # Case sensitivity
    if (-not $CaseSensitive) {
        $args += '-i'
    }

    # Whole word
    if ($WholeWord) {
        $args += '-w'
    }

    # Invert match
    if ($Invert) {
        $args += '-v'
    }

    # Context
    if ($Context -gt 0) {
        $args += '-C'
        $args += $Context.ToString()
    }

    # Max results
    if ($MaxResults -gt 0) {
        $args += '-m'
        $args += $MaxResults.ToString()
    }

    # Files only mode
    if ($FilesOnly) {
        $args += '-l'
    }
    else {
        $args += '--json'
    }

    if ($NoIgnore) {
        $args += '--no-ignore'
        $args += '--no-ignore-vcs'
        $args += '--no-ignore-parent'
        $args += '--no-ignore-global'
    }

    # Fixed string for literal
    if ($LiteralPattern) {
        $args += '-F'
    }

    $args += '--'
    $args += $(if ($LiteralPattern) { $LiteralPattern } else { $SearchPattern })
    $args += $Path

    try {
        $PSNativeCommandUseErrorActionPreference = $false
        $output = @(& $RgPath @args 2>$null)
        $searchExitCode = $LASTEXITCODE
        if ($searchExitCode -notin 0, 1) { throw "ripgrep content search failed with exit code $searchExitCode." }

        if ($FilesOnly) {
            $fileResults = [System.Collections.Generic.List[object]]::new()
            foreach ($matchPath in @($output | Where-Object { $_ })) {
                $fileResults.Add([PSCustomObject]@{
                        Path = $matchPath
                        Tool = 'ripgrep'
                    })
            }
            if ($MaxResults -gt 0) { return @($fileResults | Select-Object -First $MaxResults) }
            return @($fileResults)
        }

        $results = [System.Collections.Generic.List[object]]::new()
        foreach ($line in $output) {
            if ($line -match '^\{') {
                try {
                    $json = ConvertFrom-Json -InputObject $line
                    if ($json.type -eq 'match') {
                        $results.Add([PSCustomObject]@{
                            Path       = $json.data.path.text
                            LineNumber = $json.data.line_number
                            Line       = $json.data.lines.text.TrimEnd()
                            Column     = if ($json.data.submatches) { $json.data.submatches[0].start } else { 0 }
                            Tool       = 'ripgrep'
                        })
                    }
                }
                catch {
                    # Skip malformed JSON
                }
            }
        }

        if ($MaxResults -gt 0) { return @($results | Select-Object -First $MaxResults) }
        return @($results)
    }
    catch {
        Write-Warning "ripgrep failed: $_"
        throw
    }
}

function Search-WithParallelSelectString {
    [CmdletBinding()]
    param(
        [string]$Path,
        [string]$Pattern,
        [string]$LiteralPattern,
        [string[]]$FilePattern,
        [int]$Context,
        [switch]$CaseSensitive,
        [switch]$WholeWord,
        [switch]$Invert,
        [int]$MaxResults,
        [switch]$FilesOnly,
        [int]$ThrottleLimit,
        [string]$SearchPattern,
        [switch]$NoIgnore
    )

    # Get files to search
    $params = @{
        Path        = $Path
        Recurse     = $true
        File        = $true
        ErrorAction = 'SilentlyContinue'
    }

    if ($FilePattern) {
        $params.Include = $FilePattern
    }

    $files = Get-ChildItem @params

    if (-not $files) {
        return @()
    }

    $searchParams = @{
        Pattern       = if ($WholeWord -and $SearchPattern) { "\b(?:$SearchPattern)\b" } else { $SearchPattern }
        CaseSensitive = $CaseSensitive.IsPresent
        NotMatch      = $Invert.IsPresent
    }

    if ($Context -gt 0) {
        $searchParams.Context = $Context
    }

    # Use PowerShell 7 parallel processing
    $results = $files | ForEach-Object -Parallel {
        $file = $_
        $params = $using:searchParams
        $maxRes = $using:MaxResults
        $filesOnlyMode = $using:FilesOnly

        try {
            $matches = Select-String @params -Path $file.FullName -ErrorAction SilentlyContinue

            if ($filesOnlyMode -and $matches) {
                return [PSCustomObject]@{
                    Path = $file.FullName
                    Tool = 'Select-String'
                }
            }

            $fileResults = [System.Collections.Generic.List[object]]::new()
            foreach ($match in $matches) {
                $fileResults.Add([PSCustomObject]@{
                    Path       = $match.Path
                    LineNumber = $match.LineNumber
                    Line       = $match.Line
                    Column     = 0
                    Tool       = 'Select-String'
                })

                if ($maxRes -gt 0 -and $fileResults.Count -ge $maxRes) {
                    break
                }
            }

            return @($fileResults)
        }
        catch {
            return $null
        }
    } -ThrottleLimit $ThrottleLimit | Where-Object { $_ }

    # Flatten and limit results
    $flatResults = @($results | ForEach-Object { $_ })

    if ($MaxResults -gt 0) {
        return $flatResults | Select-Object -First $MaxResults
    }

    return $flatResults
}
