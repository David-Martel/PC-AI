#Requires -Version 7.0
function New-ProcessLassoOverlay {
    <#
    .SYNOPSIS
    Generate a Process Lasso INI overlay from a JSON profile.

    .PARAMETER ProfilePath
    The source JSON file. The default profile is under Config in the PC-AI
    checkout or package. For a standalone module copy, set PCAI_ROOT to its
    configuration root.

    .LINK
    ../../../Reports/process-lasso-overlay-validation.md
    #>
    [CmdletBinding()]
    [OutputType([string])]
    param(
        [Parameter()]
        [string]$ProfilePath,

        [Parameter()]
        [string]$OutputPath,

        [Parameter()]
        [switch]$PassThru
    )

    if (-not $PSBoundParameters.ContainsKey('ProfilePath')) {
        $startRoot = if ($script:ModuleRoot) { $script:ModuleRoot } else { Split-Path -Parent $PSScriptRoot }
        $profileRoot = if (Get-Command Resolve-PcaiRepoRoot -ErrorAction SilentlyContinue) {
            Resolve-PcaiRepoRoot -StartPath $startRoot
        } elseif ($env:PCAI_ROOT) {
            $env:PCAI_ROOT
        } else {
            [IO.Path]::GetFullPath((Join-Path $startRoot '../..'))
        }
        $ProfilePath = Join-Path $profileRoot 'Config/process-lasso.ai-dev-workstation.json'
    }

    $profile = Get-Content -LiteralPath $ProfilePath -Raw -ErrorAction Stop |
        ConvertFrom-Json -Depth 10 -NoEnumerate -ErrorAction Stop
    if ($profile -isnot [pscustomobject] -or -not $profile.PSObject.Properties['processClasses'] -or
        $profile.processClasses -isnot [pscustomobject]) {
        throw "Process Lasso profile '$ProfilePath' must contain a processClasses object."
    }
    $classes = $profile.processClasses

    $oocExclusions = [System.Collections.Generic.List[string]]::new()
    $efficiencyMode = [System.Collections.Generic.List[string]]::new()
    $defaultPriorities = [System.Collections.Generic.List[string]]::new()

    foreach ($property in $classes.PSObject.Properties) {
        $class = $property.Value
        $matches = @($class.match)
        $intent = $class.intent

        if ($intent.excludeFromProBalance) {
            foreach ($match in $matches) {
                if ($match -and -not $oocExclusions.Contains($match)) {
                    $oocExclusions.Add($match)
                }
            }
        }

        if ($intent.disableEfficiencyMode) {
            foreach ($match in $matches) {
                if ($match) {
                    $efficiencyMode.Add($match)
                    $efficiencyMode.Add('0')
                }
            }
        }

        if ($intent.defaultPriority) {
            foreach ($match in $matches) {
                if ($match) {
                    $defaultPriorities.Add($match)
                    $defaultPriorities.Add([string]$intent.defaultPriority)
                }
            }
        }
    }

    $lines = @(
        '[OutOfControlProcessRestraint]'
        ('OocExclusions=' + ($oocExclusions -join ','))
        ''
        '[ProcessAllowances]'
        ('EfficiencyMode=' + ($efficiencyMode -join ','))
        ''
        '[ProcessDefaults]'
        ('DefaultPriorities=' + ($defaultPriorities -join ','))
        ''
        '[PowerManagement]'
        'StartWithPowerPlan=Balanced'
    )

    $overlay = ($lines -join [Environment]::NewLine)

    if ($OutputPath) {
        $parent = Split-Path -Path $OutputPath -Parent
        if ($parent -and -not (Test-Path -LiteralPath $parent)) {
            $null = New-Item -ItemType Directory -Path $parent -Force
        }
        Set-Content -LiteralPath $OutputPath -Value $overlay -Encoding UTF8
    }

    if ($PassThru -or -not $OutputPath) {
        return $overlay
    }
}
