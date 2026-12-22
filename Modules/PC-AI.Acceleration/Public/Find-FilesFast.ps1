#Requires -Version 5.1
<#
.SYNOPSIS
    Fast file finding using fd

.DESCRIPTION
    Finds files using fd (fast find alternative) when available,
    with fallback to Get-ChildItem. fd is typically 5-10x faster
    than PowerShell's Get-ChildItem for large directory trees.

.PARAMETER Path
    Root path to search from

.PARAMETER Pattern
    Filename regex, or a simple *.ext glob for native extension searches.
    Regex matching uses fd or PowerShell even when native search is preferred.

.PARAMETER Extension
    File extension(s) to filter by

.PARAMETER Type
    Filter by type: file, directory, symlink

.PARAMETER MaxDepth
    Maximum directory depth to search

.PARAMETER Hidden
    Include hidden files

.PARAMETER Exclude
    Patterns to exclude

.EXAMPLE
    Find-FilesFast -Path "C:\Projects" -Extension "ps1"
    Finds all PowerShell files

.EXAMPLE
    Find-FilesFast -Path "D:\Data" -Pattern "backup" -Type file
    Finds files matching "backup" pattern

.OUTPUTS
    FileInfo[] or PSCustomObject[] with file information
#>
function Find-FilesFast {
    [CmdletBinding()]
    [OutputType([System.IO.FileInfo[]])]
    param(
        [Parameter(Position = 0)]
        [string]$Path = '.',

        [Parameter(Position = 1)]
        [string]$Pattern,

        [Parameter()]
        [string[]]$Extension,

        [Parameter()]
        [ValidateSet('file', 'directory', 'symlink', 'f', 'd', 'l')]
        [string]$Type,

        [Parameter()]
        [int]$MaxDepth = 0,

        [Parameter()]
        [switch]$Hidden,

        [Parameter()]
        [string[]]$Exclude,

        [Parameter()]
        [switch]$FullPath,

        [Parameter()]
        [switch]$NoIgnore,

        [Parameter()]
        [ValidateRange(0, [int]::MaxValue)]
        [int]$MaxResults = 0,

        [Parameter()]
        [switch]$PreferNative
    )

    $resolvedPath = Resolve-PcaiPath -Path $Path
    $preferNativeSearch = $PreferNative -or -not ($env:PCAI_PREFER_NATIVE_SEARCH -and $env:PCAI_PREFER_NATIVE_SEARCH -eq '0')
    $cacheKey = Get-PcaiCacheKey -Category 'find-files' -Parameters @{
        path         = $resolvedPath
        pattern      = $Pattern
        extension    = (@($Extension) -join ',')
        type         = $Type
        depth        = $MaxDepth
        hidden       = [bool]$Hidden
        exclude      = (@($Exclude) -join ',')
        fullPath     = [bool]$FullPath
        noIgnore     = [bool]$NoIgnore
        maxResults   = $MaxResults
        preferNative = [bool]$preferNativeSearch
    }

    $cached = Get-PcaiCachedValue -Key $cacheKey -TtlSeconds 15
    if ($null -ne $cached) {
        return @($cached)
    }

    $nativeAvailable = $false
    # Native search treats the input as a glob and ignores it when extensions
    # are supplied. Never accept those results for a regex or a combined filter.
    $isExtensionGlob = $Pattern -match '^\*\.[a-zA-Z0-9_.-]+$'
    if ($isExtensionGlob) {
        # Manifest, fd and Get-ChildItem must keep the same suffix constraint.
        $suffixRegex = [regex]::Escape($Pattern.Substring(1)) + '$'
    }
    $supportsNativeSemantics =
        ((-not $Pattern -and $Extension) -or ($isExtensionGlob -and -not $Extension)) -and
        -not $Hidden -and
        -not $NoIgnore -and
        -not ($Type -and $Type -notin @('file', 'f'))
    $supportsNativeManifestFallback =
        $preferNativeSearch -and
        -not $Hidden -and
        $NoIgnore -and
        (($Type -and $Type -in @('directory', 'd')) -or $MaxDepth -gt 0 -or (-not $Pattern -and -not $Extension))

    if ($preferNativeSearch -and ($supportsNativeSemantics -or $supportsNativeManifestFallback)) {
        try {
            $nativeAvailable = Test-PcaiNativeAvailable
        }
        catch {
            $nativeAvailable = $false
        }
    }

    if ($nativeAvailable) {
        $nativeParams = @{} + $PSBoundParameters
        $nativeParams['Path'] = $resolvedPath
        if ($supportsNativeSemantics) {
            $nativeResults = Find-WithPcaiNative @nativeParams
            if ($null -ne $nativeResults) {
                $results = if ($nativeResults -is [System.Array]) { $nativeResults } else { @($nativeResults) }
                $null = Set-PcaiCachedValue -Key $cacheKey -Value $results
                return $results
            }
        }

        if ($supportsNativeManifestFallback) {
            if ($isExtensionGlob) { $nativeParams.Pattern = $suffixRegex }
            $manifestResults = Find-WithPcaiNativeManifest @nativeParams
            if ($null -ne $manifestResults) {
                $results = if ($manifestResults -is [System.Array]) { $manifestResults } else { @($manifestResults) }
                $null = Set-PcaiCachedValue -Key $cacheKey -Value $results
                return $results
            }
        }
    }

    $fdPath = Get-RustToolPath -ToolName 'fd'
    $useFd = $null -ne $fdPath -and (Test-Path $fdPath)

    $forwardParams = @{}
    foreach ($key in $PSBoundParameters.Keys) {
        if ($key -ne 'PreferNative') {
            $forwardParams[$key] = $PSBoundParameters[$key]
        }
    }

    if ($isExtensionGlob) { $forwardParams.Pattern = $suffixRegex }
    if ($useFd) {
        $results = @(Find-WithFd @forwardParams -FdPath $fdPath)
        return @(Set-PcaiCachedValue -Key $cacheKey -Value $results)
    }
    else {
        Write-Verbose "fd not available, using Get-ChildItem fallback"
        $results = @(Find-WithGetChildItem @forwardParams)
        return @(Set-PcaiCachedValue -Key $cacheKey -Value $results)
    }
}

function Find-WithFd {
    [CmdletBinding()]
    param(
        [string]$Path,
        [string]$Pattern,
        [string[]]$Extension,
        [string]$Type,
        [int]$MaxDepth,
        [switch]$Hidden,
        [string[]]$Exclude,
        [switch]$FullPath,
        [switch]$NoIgnore,
        [int]$MaxResults = 0,
        [string]$FdPath
    )

    $args = @()

    # Pattern (first positional argument) - use '.' for match-all if no pattern
    if ($Pattern) {
        # Convert glob patterns to regex if needed
        if ($Pattern -match '^\*\.(.+)$') {
            # *.ext pattern - use extension flag instead
            $args += '.'  # Match all
            $args += '-e'
            $args += $Matches[1]
        }
        else {
            $args += $Pattern
        }
    }
    else {
        $args += '.'  # Match all files
    }

    # Extensions (after pattern)
    foreach ($ext in $Extension) {
        $args += '-e'
        $args += $ext.TrimStart('*').TrimStart('.')
    }

    # Type
    if ($Type) {
        $args += '-t'
        switch ($Type) {
            'file'      { $args += 'f' }
            'directory' { $args += 'd' }
            'symlink'   { $args += 'l' }
            default     { $args += $Type }
        }
    }

    # Max depth
    if ($MaxDepth -gt 0) {
        $args += '-d'
        $args += $MaxDepth.ToString()
    }

    if ($MaxResults -gt 0) {
        $args += '--max-results'
        $args += $MaxResults.ToString()
    }

    # Hidden files
    if ($Hidden) {
        $args += '-H'
    }

    if ($NoIgnore) {
        $args += '--no-ignore'
        $args += '--no-ignore-vcs'
        $args += '--no-ignore-parent'
    }

    # Exclusions
    foreach ($exc in $Exclude) {
        $args += '-E'
        $args += $exc
    }

    # Absolute paths (always use for reliable path resolution)
    $args += '-a'

    # Path (last positional argument)
    $args += $Path

    try {
        $output = & $FdPath @args 2>$null

        $results = [System.Collections.Generic.List[object]]::new()
        foreach ($line in $output) {
            if ($line) {
                $item = New-PcaiPathItem -Path $line -Type $Type
                if ($item) {
                    $results.Add($item)
                }
            }
        }
        return @($results)
    }
    catch {
        Write-Warning "fd search failed: $_"
        return @()
    }
}

function Find-WithPcaiNative {
    [CmdletBinding()]
    param(
        [string]$Path,
        [string]$Pattern,
        [string[]]$Extension,
        [string]$Type,
        [int]$MaxDepth,
        [switch]$Hidden,
        [string[]]$Exclude,
        [switch]$FullPath,
        [switch]$NoIgnore,
        [int]$MaxResults = 0,
        [switch]$PreferNative
    )

    $resolvedPath = if (
        $Path -and
        [System.IO.Path]::IsPathFullyQualified($Path) -and
        $Path.IndexOfAny([char[]]@('*', '?')) -lt 0 -and
        ([System.IO.Directory]::Exists($Path) -or [System.IO.File]::Exists($Path))
    ) {
        [System.IO.Path]::GetFullPath($Path)
    }
    else {
        Resolve-PcaiPath -Path $Path
    }

    if (-not $resolvedPath) {
        return ,@()
    }

    $patterns = @()
    if ($Extension) {
        $exts = $Extension | ForEach-Object { $_.TrimStart('*').TrimStart('.') } | Where-Object { $_ }
        foreach ($ext in $exts) {
            $patterns += "*.$ext"
        }
    }
    elseif ($Pattern) {
        $patterns += $Pattern
    }

    if ($patterns.Count -eq 0) {
        return ,@()
    }

    try {
        $hasExclude = $Exclude -and $Exclude.Count -gt 0
        $isFileOnlyOrUnspecified = -not $Type -or $Type -in @('file', 'f')
        if ($patterns.Count -eq 1 -and -not $hasExclude -and $MaxDepth -le 0 -and $isFileOnlyOrUnspecified) {
            $nativeLimit = if ($MaxResults -gt 0) { $MaxResults } else { 0 }
            $nativeResult = Invoke-PcaiNativeFileSearch -Pattern $patterns[0] -Path $resolvedPath -MaxResults $nativeLimit
            if ($null -eq $nativeResult) {
                return $null
            }
            $isSuccessProp = $nativeResult.PSObject.Properties['IsSuccess']
            if ($isSuccessProp -and -not [bool]$isSuccessProp.Value) {
                return $null
            }
            if (-not $nativeResult.Files) {
                return ,[System.IO.FileInfo[]]::new(0)
            }

            $rawFiles = if ($nativeResult.Files -is [System.Collections.IList]) {
                $nativeResult.Files
            }
            else {
                @($nativeResult.Files)
            }
            $rawCount = $rawFiles.Count
            $take = if ($MaxResults -gt 0 -and $rawCount -gt $MaxResults) { $MaxResults } else { $rawCount }
            $out = [System.IO.FileInfo[]]::new($take)
            $outIndex = 0
            for ($i = 0; $i -lt $rawCount -and $outIndex -lt $take; $i++) {
                $file = $rawFiles[$i]
                if ($file -and $file.Path) {
                    $out[$outIndex] = [System.IO.FileInfo]::new([string]$file.Path)
                    $outIndex++
                }
            }
            if ($outIndex -lt $take) {
                [Array]::Resize([ref]$out, $outIndex)
            }
            return ,$out
        }

        $uniquePaths = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
        foreach ($pat in $patterns) {
            $nativeResult = Invoke-PcaiNativeFileSearch -Pattern $pat -Path $resolvedPath -MaxResults 0
            if ($null -eq $nativeResult) {
                return $null
            }
            $isSuccessProp = $nativeResult.PSObject.Properties['IsSuccess']
            if ($isSuccessProp -and -not [bool]$isSuccessProp.Value) {
                return $null
            }
            if ($nativeResult.Files) {
                $rawFiles = if ($nativeResult.Files -is [System.Collections.IList]) {
                    $nativeResult.Files
                }
                else {
                    @($nativeResult.Files)
                }
                foreach ($file in $rawFiles) {
                    if ($file -and $file.Path) {
                        $null = $uniquePaths.Add([string]$file.Path)
                    }
                }
            }
        }
        if ($uniquePaths.Count -eq 0) {
            return ,[System.IO.FileInfo[]]::new(0)
        }

        if (-not $isFileOnlyOrUnspecified) {
            return ,[System.IO.FileInfo[]]::new(0)
        }

        $results = [System.Collections.Generic.List[object]]::new()
        foreach ($path in $uniquePaths) {
            $excluded = $false
            foreach ($exc in $Exclude) {
                if ($path -match [regex]::Escape($exc)) {
                    $excluded = $true
                    break
                }
            }
            if ($excluded) {
                continue
            }

            if ($MaxDepth -gt 0 -and (Get-PcaiRelativeDepth -BasePath $resolvedPath -CandidatePath $path) -gt $MaxDepth) {
                continue
            }

            $results.Add([System.IO.FileInfo]::new($path))
            if ($MaxResults -gt 0 -and $results.Count -ge $MaxResults) {
                break
            }
        }

        return ,$results.ToArray()
    }
    catch {
        Write-Verbose "PCAI native file search failed, falling back. $_"
        return $null
    }
}

function Find-WithPcaiNativeManifest {
    [CmdletBinding()]
    param(
        [string]$Path,
        [string]$Pattern,
        [string[]]$Extension,
        [string]$Type,
        [int]$MaxDepth,
        [switch]$Hidden,
        [string[]]$Exclude,
        [switch]$FullPath,
        [switch]$NoIgnore,
        [int]$MaxResults = 0,
        [switch]$PreferNative
    )

    $resolvedPath = if (
        $Path -and
        [System.IO.Path]::IsPathFullyQualified($Path) -and
        $Path.IndexOfAny([char[]]@('*', '?')) -lt 0 -and
        ([System.IO.Directory]::Exists($Path) -or [System.IO.File]::Exists($Path))
    ) {
        [System.IO.Path]::GetFullPath($Path)
    }
    else {
        Resolve-PcaiPath -Path $Path
    }
    if (-not $resolvedPath) {
        return ,@()
    }

    try {
        $manifestLimit = if (
            $MaxResults -gt 0 -and
            -not $Pattern -and
            (-not $Extension -or $Extension.Count -eq 0) -and
            (-not $Exclude -or $Exclude.Count -eq 0) -and
            -not $Type
        ) { [uint32]$MaxResults } else { [uint32]0 }
        $manifest = Invoke-PcaiNativeDirectoryManifest -Path $resolvedPath -MaxDepth ([uint32][Math]::Max(0, $MaxDepth)) -MaxResults $manifestLimit
        if ($null -eq $manifest) {
            return $null
        }
        $isSuccessProp = $manifest.PSObject.Properties['IsSuccess']
        if ($isSuccessProp -and -not [bool]$isSuccessProp.Value) {
            return $null
        }
        if (-not $manifest.Entries) {
            return ,@()
        }

        $requestedType = switch ($Type) {
            { $_ -in @('file', 'f') } { 'file'; break }
            { $_ -in @('directory', 'd') } { 'directory'; break }
            default { $null }
        }
        $normalizedExts = @($Extension | ForEach-Object { ".$(($_.TrimStart('*').TrimStart('.')).ToLowerInvariant())" } | Where-Object { $_ -ne '.' })
        $results = [System.Collections.Generic.List[object]]::new()

        $rawEntries = if ($manifest.Entries -is [System.Collections.IList]) {
            $manifest.Entries
        }
        else {
            @($manifest.Entries)
        }
        foreach ($entry in $rawEntries) {
            if (-not $entry -or [string]::IsNullOrWhiteSpace($entry.Path)) {
                continue
            }

            if ($requestedType -and -not [string]::Equals($entry.EntryType, $requestedType, [System.StringComparison]::OrdinalIgnoreCase)) {
                continue
            }

            if ($MaxDepth -gt 0) {
                $entryDepth = if ($null -ne $entry.Depth) { [int]$entry.Depth } else { Get-PcaiRelativeDepth -BasePath $resolvedPath -CandidatePath $entry.Path }
                if ($entryDepth -gt $MaxDepth) {
                    continue
                }
            }

            $leafName = [System.IO.Path]::GetFileName($entry.Path)
            if ($Pattern -and ($leafName -notmatch $Pattern)) {
                continue
            }

            if ($normalizedExts.Count -gt 0) {
                $entryExt = if ($entry.Extension) {
                    $extVal = [string]$entry.Extension
                    if ($extVal.StartsWith('.')) { $extVal } else { ".$extVal" }
                } else {
                    [System.IO.Path]::GetExtension($entry.Path)
                }
                if ([string]::IsNullOrWhiteSpace($entryExt)) {
                    continue
                }
                if ($normalizedExts -notcontains $entryExt.ToLowerInvariant()) {
                    continue
                }
            }

            $excluded = $false
            foreach ($exc in @($Exclude)) {
                if ([string]::IsNullOrWhiteSpace($exc)) { continue }
                if ($entry.Path -match [regex]::Escape($exc)) {
                    $excluded = $true
                    break
                }
            }
            if ($excluded) {
                continue
            }

            $item = if ([string]::Equals($entry.EntryType, 'directory', [System.StringComparison]::OrdinalIgnoreCase)) {
                [System.IO.DirectoryInfo]::new($entry.Path)
            }
            else {
                [System.IO.FileInfo]::new($entry.Path)
            }
            $results.Add($item)
            if ($MaxResults -gt 0 -and $results.Count -ge $MaxResults) {
                break
            }
        }

        return ,$results.ToArray()
    }
    catch {
        Write-Verbose "PCAI native manifest search failed, falling back. $_"
        return $null
    }
}

function Find-WithGetChildItem {
    [CmdletBinding()]
    param(
        [string]$Path,
        [string]$Pattern,
        [string[]]$Extension,
        [string]$Type,
        [int]$MaxDepth,
        [switch]$Hidden,
        [string[]]$Exclude,
        [switch]$FullPath,
        [switch]$NoIgnore,
        [int]$MaxResults = 0
    )

    $params = @{
        Path    = $Path
        Recurse = $true
        ErrorAction = 'SilentlyContinue'
    }

    if ($MaxDepth -gt 0) {
        $params.Depth = $MaxDepth
    }

    if ($Hidden) {
        $params.Force = $true
    }

    # Get all items
    $items = Get-ChildItem @params

    # Filter by type
    if ($Type) {
        $items = switch ($Type) {
            { $_ -in 'file', 'f' }      { $items | Where-Object { -not $_.PSIsContainer } }
            { $_ -in 'directory', 'd' } { $items | Where-Object { $_.PSIsContainer } }
            default { $items }
        }
    }

    # Filter by pattern
    if ($Pattern) {
        $items = $items | Where-Object { $_.Name -match $Pattern }
    }

    # Filter by extension
    if ($Extension) {
        $extPatterns = $Extension | ForEach-Object { ".$($_.TrimStart('.'))" }
        $items = $items | Where-Object { $_.Extension -in $extPatterns }
    }

    # Exclude patterns
    foreach ($exc in $Exclude) {
        $items = $items | Where-Object { $_.FullName -notmatch [regex]::Escape($exc) }
    }

    if ($MaxResults -gt 0) {
        $items = $items | Select-Object -First $MaxResults
    }

    return $items
}
