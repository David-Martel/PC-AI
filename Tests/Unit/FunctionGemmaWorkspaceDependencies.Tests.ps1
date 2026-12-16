#Requires -Version 7.0
<#
.SYNOPSIS
    Guards the Deploy/ FunctionGemma workspace against drifting dependency versions.

.DESCRIPTION
    Why this exists: Deploy/Cargo.toml once carried a [workspace.dependencies] table that no member
    used, so every version in it was decorative and the three crates each repeated (and could
    skew) their own copy; cargo said so only as 20 "unused workspace dependency" warnings.
    Members now declare shared crates as `name.workspace = true` (or `{ workspace = true, ... }`).
    These tests read the manifests as text (no cargo, no network, so they run on the Linux runner)
    and fail if a table entry goes unused or a member re-declares a version for a shared crate.
    See TODO.md ("[workspace.dependencies] ... is inert") and Deploy/Cargo.toml.
#>

BeforeAll {
    $script:DeployRoot = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'Deploy'

    # Returns the dependency names in a manifest's [workspace.dependencies] table.
    function Get-WorkspaceDependencyName {
        param([string]$ManifestText)
        $inTable = $false
        foreach ($line in $ManifestText -split "`r?`n") {
            if ($line -match '^\s*\[(.+?)\]\s*$') { $inTable = ($Matches[1] -eq 'workspace.dependencies'); continue }
            if ($inTable -and $line -match '^\s*([A-Za-z0-9_-]+)\s*=') { $Matches[1] }
        }
    }

    # Classifies each dependency line of a member manifest: Inherited (workspace = true) or Pinned
    # (carries its own version/path/git). Only [dependencies]-style tables are inspected.
    function Get-MemberDependencyUse {
        param([string]$ManifestText)
        $inDeps = $false
        foreach ($line in $ManifestText -split "`r?`n") {
            if ($line -match '^\s*\[(.+?)\]\s*$') { $inDeps = ($Matches[1] -match '(^|\.)(dev-|build-)?dependencies$'); continue }
            if (-not $inDeps) { continue }
            if ($line -match '^\s*([A-Za-z0-9_-]+)\.workspace\s*=\s*true') {
                [pscustomobject]@{ Name = $Matches[1]; Kind = 'Inherited' }
            } elseif ($line -match '^\s*([A-Za-z0-9_-]+)\s*=\s*\{[^}]*\bworkspace\s*=\s*true') {
                [pscustomobject]@{ Name = $Matches[1]; Kind = 'Inherited' }
            } elseif ($line -match '^\s*([A-Za-z0-9_-]+)\s*=') {
                [pscustomobject]@{ Name = $Matches[1]; Kind = 'Pinned' }
            }
        }
    }

    $script:RootText = Get-Content -LiteralPath (Join-Path $script:DeployRoot 'Cargo.toml') -Raw
    $script:TableNames = @(Get-WorkspaceDependencyName $script:RootText)
    $script:Members = @(
        foreach ($m in 'rust-functiongemma-core', 'rust-functiongemma-runtime', 'rust-functiongemma-train') {
            [pscustomobject]@{
                Name = $m
                Uses = @(Get-MemberDependencyUse (Get-Content -LiteralPath (Join-Path $script:DeployRoot "$m/Cargo.toml") -Raw))
            }
        }
    )
}

Describe 'Deploy FunctionGemma workspace dependencies' -Tag 'Unit', 'Portable' {
    It 'finds a non-empty [workspace.dependencies] table (positive control for the parser)' {
        $script:TableNames.Count | Should -BeGreaterThan 5
        $script:TableNames | Should -Contain 'serde'
    }

    It 'has every table entry used by at least one member (cargo warns "unused workspace dependency" otherwise)' {
        $inherited = @($script:Members.Uses | Where-Object Kind -eq 'Inherited' | ForEach-Object Name | Sort-Object -Unique)
        $unused = @($script:TableNames | Where-Object { $_ -notin $inherited })
        $unused | Should -BeNullOrEmpty -Because "unused table entries: $($unused -join ', ')"
    }

    It 'has no member re-declaring a crate the table already pins' {
        $pinned = @(
            foreach ($m in $script:Members) {
                $m.Uses | Where-Object { $_.Kind -eq 'Pinned' -and $_.Name -in $script:TableNames } |
                    ForEach-Object { "$($m.Name):$($_.Name)" }
            }
        )
        $pinned | Should -BeNullOrEmpty -Because "members must write name.workspace = true: $($pinned -join ', ')"
    }

    It 'detects a re-declared version (positive control: the check can fail)' {
        $bad = "[dependencies]`nserde = { version = `"1`", features = [`"derive`"] }`nanyhow.workspace = true`n"
        $uses = @(Get-MemberDependencyUse $bad)
        ($uses | Where-Object { $_.Name -eq 'serde' }).Kind | Should -Be 'Pinned'
        ($uses | Where-Object { $_.Name -eq 'anyhow' }).Kind | Should -Be 'Inherited'
    }
}
