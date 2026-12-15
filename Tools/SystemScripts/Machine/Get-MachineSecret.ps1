<#
.SYNOPSIS
    Agent entry point: fetch one secret by name, non-interactively, or fail with a typed exit code.

.DESCRIPTION
    One documented command for an agent that needs a credential:

        pwsh -NoProfile -File ~/.machine/Get-MachineSecret.ps1 -Name <name> [-Store bw|bws|gh|auto]

    The value goes to stdout and nothing else does, so `$(...)` captures it cleanly. It is never
    written to a log, a transcript or stderr. Every failure is a distinct non-zero exit code (table
    below) with one line on stderr naming the kind, the store and the item NAME, never a value.

    What it does that the older helpers did not:

    * Works from a Claude Code agent home. Agent sessions redirect USERPROFILE and HOME to
      `...\agent-homes\<id>\home`, where `.bwdata` and `.config\bws` do not exist, so Unlock-BwVault.ps1
      reported "locked" there while the same call succeeded in a normal shell. Child processes get the
      real profile (from the registry ProfileList key) instead.
    * Never prompts and never hangs: `bw` runs with --nointeraction, stdin closed, and a hard timeout.
    * Reuses the protected session file written by BW-Auto-Unlock (~/.bwdata/session.txt) before it
      considers an unlock, and tries it before the inherited BW_SESSION, which goes stale (a persisted
      User-scope BW_SESSION was measured "locked" while the file's session was "unlocked").
      One `bw get` is the whole cost on the normal path.
    * Falls back to Unlock-BwVault.ps1 (the machine backend) only when no stored session works, and not
      at all with -NoUnlock.
    * Refuses to report success with an empty value.

    Stores:
      bw    Bitwarden vault item by exact name or id. -Field password (default), username, notes, totp,
            uri, or the name of a custom field.
      bws   Bitwarden Secrets Manager key by exact name. Token from BWS_ACCESS_TOKEN, else the DPAPI
            file ~/.config/bws/.token.
      gh    GitHub Actions secrets. GitHub never returns a value, so only -Exists works (-Repo owner/name
            or -Org). A value request is exit 8, not an empty string.
      auto  bw, then bws. A hit in either wins. Not found (exit 3, or -Exists false) is reported only when both
            stores answered not found; if one could not be asked (locked, tool missing) its error (4 or 6) is
            reported instead, because absence was not established.

    Exit codes:
      0 found (value on stdout; with -Exists, the secret is present)
      2 usage error
      3 not found (with -Exists: absent)
      4 locked, not logged in, or no credential to reach the store
      5 ambiguous: more than one item has that name (use the item id)
      6 required tool (bw, bws, gh) is not installed
      7 timeout (a bw/bws/gh call, or the unlock fallback, ran past -TimeoutSeconds)
      8 not readable: the store cannot return values (gh)
      9 empty: the item exists but the requested field is empty
      1 anything else

    Dot-source the file to get the Get-MachineSecret function, which returns the value (or a boolean
    with -Exists) and throws an error whose FullyQualifiedErrorId is MachineSecret.<Kind>.

.PARAMETER Name
    Item name or id (bw), secret key (bws) or secret name (gh).
.PARAMETER Store
    bw (default), bws, gh or auto.
.PARAMETER Field
    bw only. password (default), username, notes, totp, uri or a custom field name.
.PARAMETER Exists
    Answer only whether the secret is present. Prints true or false and sets the exit code.
.PARAMETER Repo
    gh only: owner/name.
.PARAMETER Org
    gh only: an organization.
.PARAMETER TimeoutSeconds
    Hard limit per external call, including the Unlock-BwVault.ps1 fallback. Default 90: bw takes 5 to 25 s on a busy host.
.PARAMETER NoUnlock
    Never run the unlock fallback; report exit 4 when the stored sessions do not work.
.PARAMETER DryRun
    Describe what would be read and exit 0, without touching bw, bws or gh, the session files or Unlock-BwVault.ps1.
    Nothing is written. Also accepted as --DryRun.
.PARAMETER Help
    Print usage and exit 0 without touching any store. Also accepted as -h, -help and --help.

.EXAMPLE
    $token = pwsh -NoProfile -File ~/.machine/Get-MachineSecret.ps1 -Name 'github-app/vigil-claude/private-key' -Field notes

.EXAMPLE
    pwsh -NoProfile -File ~/.machine/Get-MachineSecret.ps1 -Name api-anthropic -Store bws -Exists
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)][string]$Name,
    [ValidateSet('bw', 'bws', 'gh', 'auto')][string]$Store = 'bw',
    [string]$Field = 'password',
    [switch]$Exists,
    [string]$Repo,
    [string]$Org,
    [ValidateRange(5, 600)][int]$TimeoutSeconds = 90,
    [switch]$NoUnlock,
    [Alias('-DryRun')][switch]$DryRun,
    [Alias('h', '-help', '?')][switch]$Help
)

Set-StrictMode -Version 3.0

$script:MachineSecretExit = @{
    Usage = 2; NotFound = 3; Locked = 4; Ambiguous = 5; ToolMissing = 6; Timeout = 7; NotReadable = 8; Empty = 9; Failed = 1
}

function New-MachineSecretError {
    # Terminating error whose FullyQualifiedErrorId is MachineSecret.<Kind>. The message never carries a value.
    param([Parameter(Mandatory)][string]$Kind, [Parameter(Mandatory)][string]$Message, [string]$Store = '')
    $ex = [System.InvalidOperationException]::new($Message)
    $ex.Data['Kind'] = $Kind
    $ex.Data['Store'] = $Store
    [System.Management.Automation.ErrorRecord]::new($ex, "MachineSecret.$Kind", [System.Management.Automation.ErrorCategory]::InvalidResult, $null)
}

function Get-MachineSecretRealHome {
    # The real profile. Agent sessions point USERPROFILE at ...\agent-homes\<id>\home; every secret path
    # (.bwdata, .config\bws) lives in the real one. Outside an agent home USERPROFILE is returned unchanged,
    # so test fixtures and deliberate overrides keep working. PCAI_MACHINE_REAL_HOME overrides both.
    [CmdletBinding()]
    param()
    if ($env:PCAI_MACHINE_REAL_HOME) { return $env:PCAI_MACHINE_REAL_HOME.TrimEnd('\') }
    if ($env:USERPROFILE -and $env:USERPROFILE -notmatch '[\\/]agent-homes[\\/]') { return $env:USERPROFILE.TrimEnd('\') }
    try {
        $sid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
        $key = "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\ProfileList\$sid"
        $path = (Get-ItemProperty -LiteralPath $key -Name ProfileImagePath -ErrorAction Stop).ProfileImagePath
        if ($path) { return [Environment]::ExpandEnvironmentVariables($path).TrimEnd('\') }
    }
    catch { $null = $_ }
    [Environment]::GetFolderPath('UserProfile').TrimEnd('\')
}

function Get-MachineSecretChildEnvironment {
    # Environment overrides for child processes: the real profile when running in an agent home.
    [CmdletBinding()]
    param([hashtable]$Extra = @{})
    $realHome = Get-MachineSecretRealHome
    $envMap = @{}
    if ($realHome -ne $env:USERPROFILE.TrimEnd('\')) {
        $envMap['USERPROFILE'] = $realHome
        $envMap['HOME'] = $realHome
        if ($env:APPDATA -match '[\\/]agent-homes[\\/]') { $envMap['APPDATA'] = Join-Path $realHome 'AppData\Roaming' }
        if ($env:LOCALAPPDATA -match '[\\/]agent-homes[\\/]') { $envMap['LOCALAPPDATA'] = Join-Path $realHome 'AppData\Local' }
    }
    foreach ($k in $Extra.Keys) { $envMap[$k] = $Extra[$k] }
    $envMap
}

function ConvertTo-MachineSecretArgumentString {
    param([string[]]$Arguments)
    $parts = foreach ($a in $Arguments) {
        if ($a -eq '') { '""'; continue }
        if ($a -notmatch '[\s"]') { $a; continue }
        '"' + (($a -replace '(\\*)"', '$1$1\"') -replace '(\\+)$', '$1$1') + '"'
    }
    $parts -join ' '
}

function Invoke-MachineSecretProcess {
    # The only place an external program is started, so tests can replace it. stdin is closed (a prompt
    # reads EOF instead of hanging), both streams are read asynchronously, and the process is killed at the limit.
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$FilePath,
        [string[]]$Arguments = @(),
        [hashtable]$Environment = @{},
        [int]$TimeoutSeconds = 90
    )
    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = $FilePath
    $psi.Arguments = ConvertTo-MachineSecretArgumentString -Arguments $Arguments
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($k in $Environment.Keys) {
        if ($null -eq $Environment[$k]) { [void]$psi.EnvironmentVariables.Remove($k) } else { $psi.EnvironmentVariables[$k] = [string]$Environment[$k] }
    }
    $p = [System.Diagnostics.Process]::new()
    $p.StartInfo = $psi
    try {
        [void]$p.Start()
        $p.StandardInput.Close()
        $out = $p.StandardOutput.ReadToEndAsync()
        $err = $p.StandardError.ReadToEndAsync()
        if (-not $p.WaitForExit($TimeoutSeconds * 1000)) {
            try { $p.Kill() } catch { $null = $_ }
            return [pscustomobject]@{ ExitCode = $null; StdOut = ''; StdErr = ''; TimedOut = $true }
        }
        $p.WaitForExit()
        [pscustomobject]@{ ExitCode = $p.ExitCode; StdOut = $out.Result; StdErr = $err.Result; TimedOut = $false }
    }
    finally { $p.Dispose() }
}

function Resolve-MachineSecretTool {
    param([Parameter(Mandatory)][ValidateSet('bw', 'bws', 'gh')][string]$Tool)
    $override = [Environment]::GetEnvironmentVariable("MACHINE_SECRET_$($Tool.ToUpperInvariant())")
    if ($override) { if (Test-Path -LiteralPath $override) { return $override } else { return $null } }
    # Application only: a bw.cmd or bw.ps1 shim would put a shell between us and the credential.
    $cmd = Get-Command "$Tool.exe" -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { return $cmd.Source }
    $null
}

function Get-MachineBwSessionCandidate {
    # Stored sessions, best first: the protected file BW-Auto-Unlock keeps current, then the inherited variable.
    [CmdletBinding()]
    param()
    $seen = [System.Collections.Generic.List[string]]::new()
    $realHome = Get-MachineSecretRealHome
    foreach ($rel in '.bwdata\session.txt', '.bw\session.txt') {
        $f = Join-Path $realHome $rel
        if (Test-Path -LiteralPath $f -PathType Leaf) {
            try {
                $s = [IO.File]::ReadAllText($f).Trim()
                if ($s.Length -gt 20 -and -not $seen.Contains($s)) { $seen.Add($s) }
            }
            catch { $null = $_ }
            break
        }
    }
    if ($env:BW_SESSION -and $env:BW_SESSION.Length -gt 20 -and -not $seen.Contains($env:BW_SESSION)) { $seen.Add($env:BW_SESSION) }
    , @($seen)
}

function Invoke-MachineBwUnlockFallback {
    # Last resort. Runs the machine backend as a child (so its real-home handling is isolated) and reports
    # how it ended: Ok (a validated session), TimedOut (killed at the limit), or Failed. The caller's timeout
    # applies, and a timeout stays distinct from a failure so it can surface as exit 7, not exit 4.
    # The session is then re-read from the protected file.
    [CmdletBinding()]
    [OutputType([string])]
    param([int]$TimeoutSeconds = 120)
    $script = $env:MACHINE_SECRET_UNLOCK_SCRIPT
    if (-not $script) { $script = Join-Path $PSScriptRoot 'Unlock-BwVault.ps1' }
    if (-not (Test-Path -LiteralPath $script)) { return 'Failed' }
    $engine = (Get-Process -Id $PID).Path
    $r = Invoke-MachineSecretProcess -FilePath $engine -Arguments @('-NoLogo', '-NoProfile', '-NonInteractive', '-File', $script, '-Quiet') `
        -Environment (Get-MachineSecretChildEnvironment) -TimeoutSeconds $TimeoutSeconds
    if ($r.TimedOut) { return 'TimedOut' }
    if ($r.ExitCode -eq 0) { 'Ok' } else { 'Failed' }
}

function Get-MachineBwResult {
    # Runs one `bw get` through the stored sessions. Returns the process result of the first session the
    # vault accepts; throws a typed error otherwise.
    [CmdletBinding()]
    param([string[]]$BwArguments, [int]$TimeoutSeconds, [switch]$NoUnlock)

    $bw = Resolve-MachineSecretTool -Tool bw
    if (-not $bw) { throw (New-MachineSecretError ToolMissing 'bw is not installed or not on PATH (winget install Bitwarden.CLI).' 'bw') }

    $unlockTried = $false
    while ($true) {
        $sessions = Get-MachineBwSessionCandidate
        foreach ($session in $sessions) {
            $envMap = Get-MachineSecretChildEnvironment -Extra @{ BW_SESSION = $session; BW_NOINTERACTION = 'true' }
            $r = Invoke-MachineSecretProcess -FilePath $bw -Arguments (@($BwArguments) + '--nointeraction') -Environment $envMap -TimeoutSeconds $TimeoutSeconds
            if ($r.TimedOut) { throw (New-MachineSecretError Timeout "bw did not answer within $TimeoutSeconds s." 'bw') }
            if ($r.ExitCode -eq 0) { return $r }
            $msg = "$($r.StdErr)"
            if ($msg -match '(?i)locked|not logged in|session key is invalid|unauthenticated') { continue }
            if ($msg -match '(?i)not found') { throw (New-MachineSecretError NotFound 'No Bitwarden item has that name or id.' 'bw') }
            if ($msg -match '(?i)more than one result') { throw (New-MachineSecretError Ambiguous 'More than one Bitwarden item has that name; pass the item id instead (Get-BwItemSummary.ps1 -Name <name> lists them).' 'bw') }
            throw (New-MachineSecretError Failed "bw exited $($r.ExitCode); its message is withheld." 'bw')
        }
        if ($NoUnlock -or $unlockTried) {
            throw (New-MachineSecretError Locked 'The Bitwarden vault is locked and no stored session is valid. Run ~/.machine/Unlock-BwVault.ps1, then retry.' 'bw')
        }
        $unlockTried = $true
        $unlock = Invoke-MachineBwUnlockFallback -TimeoutSeconds $TimeoutSeconds
        if ($unlock -eq 'TimedOut') { throw (New-MachineSecretError Timeout "The unlock fallback (Unlock-BwVault.ps1) did not finish within $TimeoutSeconds s." 'bw') }
        if ($unlock -ne 'Ok') {
            throw (New-MachineSecretError Locked 'The Bitwarden vault is locked and the unlock fallback (Unlock-BwVault.ps1) did not produce a session.' 'bw')
        }
    }
}

function ConvertFrom-MachineSecretJsonArray {
    # Windows PowerShell 5.1 emits a parsed JSON array as ONE pipeline object, so `@($json | ConvertFrom-Json)`
    # is an array holding an array and `$_.key` then member-enumerates it (a lookup of DUP matched every row).
    # Assigning first, then wrapping, gives the elements on both 5.1 and 7.
    [CmdletBinding()]
    param([string]$Json)
    if ([string]::IsNullOrWhiteSpace($Json)) { return , @() }
    $parsed = $Json | ConvertFrom-Json
    , @($parsed)
}

function Get-MachineSecretMember {
    # Strict-mode-safe property read: $null when the object has no such property (StrictMode 3.0 throws on a plain read).
    [CmdletBinding()]
    param($InputObject, [Parameter(Mandatory)][string]$Name)
    if ($null -eq $InputObject) { return $null }
    $p = $InputObject.PSObject.Properties[$Name]
    if ($p) { $p.Value } else { $null }
}

function Get-MachineBwSecret {
    [CmdletBinding()]
    param([string]$Name, [string]$Field, [switch]$Exists, [int]$TimeoutSeconds, [switch]$NoUnlock)
    $builtin = @('password', 'username', 'notes', 'totp', 'uri')
    if ($Exists) {
        try { [void](Get-MachineBwResult -BwArguments @('get', 'item', $Name) -TimeoutSeconds $TimeoutSeconds -NoUnlock:$NoUnlock); return $true }
        catch { if ($_.FullyQualifiedErrorId -eq 'MachineSecret.NotFound') { return $false }; throw }
    }
    if ($Field -in $builtin) {
        $r = Get-MachineBwResult -BwArguments @('get', $Field, $Name) -TimeoutSeconds $TimeoutSeconds -NoUnlock:$NoUnlock
        $value = "$($r.StdOut)".TrimEnd("`r", "`n")
    }
    else {
        $r = Get-MachineBwResult -BwArguments @('get', 'item', $Name) -TimeoutSeconds $TimeoutSeconds -NoUnlock:$NoUnlock
        $item = "$($r.StdOut)" | ConvertFrom-Json
        if ($null -eq $item) { throw (New-MachineSecretError Failed 'bw returned no item JSON.' 'bw') }
        # An item without custom fields has no `fields` property at all (or a null one): that is "no such field", not a crash.
        $fields = @(Get-MachineSecretMember $item 'fields')
        $match = @($fields | Where-Object { $_ -and (Get-MachineSecretMember $_ 'name') -ceq $Field })
        if ($match.Count -eq 0) { throw (New-MachineSecretError NotFound "The item has no field named '$Field'." 'bw') }
        $value = [string](Get-MachineSecretMember $match[0] 'value')
    }
    if ([string]::IsNullOrEmpty($value)) { throw (New-MachineSecretError Empty "The item exists but its '$Field' field is empty." 'bw') }
    $value
}

function Resolve-MachineBwsToken {
    [CmdletBinding()]
    param()
    if ($env:BWS_ACCESS_TOKEN) { return $env:BWS_ACCESS_TOKEN }
    $file = Join-Path (Get-MachineSecretRealHome) '.config\bws\.token'
    if (Test-Path -LiteralPath $file -PathType Leaf) {
        try {
            $secure = [IO.File]::ReadAllText($file).Trim() | ConvertTo-SecureString
            $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
            try { return [Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr) }
            finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
        }
        catch { $null = $_ }
    }
    $null
}

function Get-MachineBwsSecret {
    [CmdletBinding()]
    param([string]$Name, [switch]$Exists, [int]$TimeoutSeconds)
    $bws = Resolve-MachineSecretTool -Tool bws
    if (-not $bws) { throw (New-MachineSecretError ToolMissing 'bws is not installed or not on PATH.' 'bws') }
    $token = Resolve-MachineBwsToken
    if (-not $token) { throw (New-MachineSecretError Locked 'No BWS access token: BWS_ACCESS_TOKEN is unset and ~/.config/bws/.token is missing or not decryptable by this user.' 'bws') }
    $envMap = Get-MachineSecretChildEnvironment -Extra @{ BWS_ACCESS_TOKEN = $token }
    $r = Invoke-MachineSecretProcess -FilePath $bws -Arguments @('secret', 'list', '--output', 'json') -Environment $envMap -TimeoutSeconds $TimeoutSeconds
    if ($r.TimedOut) { throw (New-MachineSecretError Timeout "bws did not answer within $TimeoutSeconds s." 'bws') }
    if ($r.ExitCode -ne 0) {
        if ("$($r.StdErr)" -match '(?i)unauthor|401|invalid access token|access token') { throw (New-MachineSecretError Locked 'bws rejected the access token.' 'bws') }
        throw (New-MachineSecretError Failed "bws exited $($r.ExitCode); its message is withheld." 'bws')
    }
    $all = ConvertFrom-MachineSecretJsonArray "$($r.StdOut)"
    $hits = @($all | Where-Object { $_ -and $_.key -ceq $Name })
    if ($hits.Count -eq 0) { if ($Exists) { return $false }; throw (New-MachineSecretError NotFound 'No BWS secret has that key.' 'bws') }
    if ($hits.Count -gt 1) { throw (New-MachineSecretError Ambiguous 'More than one BWS secret has that key.' 'bws') }
    if ($Exists) { return $true }
    $value = [string]$hits[0].value
    if ([string]::IsNullOrEmpty($value)) { throw (New-MachineSecretError Empty 'The BWS secret exists but its value is empty.' 'bws') }
    $value
}

function Get-MachineGhSecret {
    [CmdletBinding()]
    param([string]$Name, [string]$Repo, [string]$Org, [switch]$Exists, [int]$TimeoutSeconds)
    if (-not $Exists) { throw (New-MachineSecretError NotReadable 'GitHub never returns an Actions secret value. Use -Exists, or fetch the value from bw or bws.' 'gh') }
    if (-not $Repo -and -not $Org) { throw (New-MachineSecretError Usage '-Store gh needs -Repo owner/name or -Org.' 'gh') }
    $gh = Resolve-MachineSecretTool -Tool gh
    if (-not $gh) { throw (New-MachineSecretError ToolMissing 'gh is not installed or not on PATH.' 'gh') }
    $scope = if ($Repo) { @('--repo', $Repo) } else { @('--org', $Org) }
    $r = Invoke-MachineSecretProcess -FilePath $gh -Arguments (@('secret', 'list') + $scope + @('--json', 'name')) -Environment (Get-MachineSecretChildEnvironment -Extra @{ GH_PROMPT_DISABLED = '1' }) -TimeoutSeconds $TimeoutSeconds
    if ($r.TimedOut) { throw (New-MachineSecretError Timeout "gh did not answer within $TimeoutSeconds s." 'gh') }
    if ($r.ExitCode -ne 0) {
        if ("$($r.StdErr)" -match '(?i)auth|401|403|login|token') { throw (New-MachineSecretError Locked 'gh is not authenticated for that scope (gh auth status).' 'gh') }
        throw (New-MachineSecretError Failed "gh exited $($r.ExitCode); its message is withheld." 'gh')
    }
    @((ConvertFrom-MachineSecretJsonArray "$($r.StdOut)") | Where-Object { $_ -and $_.name -ceq $Name }).Count -gt 0
}

function Get-MachineSecret {
    <#
    .SYNOPSIS
        Returns a secret value (or, with -Exists, a boolean) and throws MachineSecret.<Kind> on failure.
    .DESCRIPTION
        See the script header for stores, fields and the kinds. The value is returned as a string, never logged.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory, Position = 0)][string]$Name,
        [ValidateSet('bw', 'bws', 'gh', 'auto')][string]$Store = 'bw',
        [string]$Field = 'password',
        [switch]$Exists,
        [string]$Repo,
        [string]$Org,
        [ValidateRange(5, 600)][int]$TimeoutSeconds = 90,
        [switch]$NoUnlock,
        [switch]$DryRun
    )
    if ([string]::IsNullOrWhiteSpace($Name) -or $Name.StartsWith('-') -or $Name -match '[\x00-\x1f]') {
        throw (New-MachineSecretError Usage 'Name is empty, starts with "-" or contains control characters.' $Store)
    }
    if ($DryRun) {
        # Describe only. No store, session file or unlock script is touched; the name is not a secret, a value never exists here.
        $what = if ($Exists) { 'check whether the secret exists' } else { 'read the secret value' }
        $fieldNote = if ($Store -in 'bw', 'auto') { " field=$Field" } else { '' }
        return "DRYRUN would $what store=$Store name=$Name$fieldNote timeout=${TimeoutSeconds}s unlock=$(if ($NoUnlock) { 'never' } else { 'only if no stored session works' }). Nothing was read, written or unlocked."
    }
    switch ($Store) {
        'bw' { Get-MachineBwSecret -Name $Name -Field $Field -Exists:$Exists -TimeoutSeconds $TimeoutSeconds -NoUnlock:$NoUnlock }
        'bws' { Get-MachineBwsSecret -Name $Name -Exists:$Exists -TimeoutSeconds $TimeoutSeconds }
        'gh' { Get-MachineGhSecret -Name $Name -Repo $Repo -Org $Org -Exists:$Exists -TimeoutSeconds $TimeoutSeconds }
        'auto' {
            # Absence is a finding only when every store answered "not found". A store that could not be asked
            # (locked, tool missing) leaves the question open, so its typed error is reported instead of NotFound/false.
            $unreachable = $null
            foreach ($s in 'bw', 'bws') {
                try {
                    $v = Get-MachineSecret -Name $Name -Store $s -Field $Field -Exists:$Exists -TimeoutSeconds $TimeoutSeconds -NoUnlock:$NoUnlock
                    if ($Exists -and -not $v) { continue }
                    return $v
                }
                catch {
                    $id = $_.FullyQualifiedErrorId
                    if ($id -eq 'MachineSecret.NotFound') { continue }
                    if ($id -in 'MachineSecret.Locked', 'MachineSecret.ToolMissing') { if (-not $unreachable) { $unreachable = $_ }; continue }
                    throw
                }
            }
            if ($unreachable) { throw $unreachable }
            if ($Exists) { return $false }
            throw (New-MachineSecretError NotFound 'Absent from bw and bws.' 'auto')
        }
    }
}

if ($MyInvocation.InvocationName -ne '.') {
    if ($Help) {
        'Usage: Get-MachineSecret.ps1 -Name <name> [-Store bw|bws|gh|auto] [-Field password|username|notes|totp|uri|<custom>] [-Exists] [-Repo owner/name] [-Org org] [-TimeoutSeconds 90] [-NoUnlock] [-DryRun] [-Help|-h|--help]'
        'Exit: 0 ok, 2 usage, 3 not found, 4 locked, 5 ambiguous, 6 tool missing, 7 timeout, 8 not readable, 9 empty, 1 other. Value on stdout only.'
        exit 0
    }
    if ([string]::IsNullOrWhiteSpace($Name)) {
        [Console]::Error.WriteLine('MachineSecret error=Usage: -Name is required (Get-MachineSecret.ps1 -Help).')
        exit $script:MachineSecretExit.Usage
    }
    try {
        $result = Get-MachineSecret -Name $Name -Store $Store -Field $Field -Exists:$Exists -Repo $Repo -Org $Org -TimeoutSeconds $TimeoutSeconds -NoUnlock:$NoUnlock -DryRun:$DryRun
        if ($DryRun) { Write-Output $result; exit 0 }
        if ($Exists) {
            if ($result) { Write-Output 'true'; exit 0 } else { Write-Output 'false'; exit $script:MachineSecretExit.NotFound }
        }
        Write-Output $result
        exit 0
    }
    catch {
        $kind = if ($_.FullyQualifiedErrorId -like 'MachineSecret.*') { $_.FullyQualifiedErrorId.Substring(14) } else { 'Failed' }
        $msg = if ($kind -eq 'Failed' -and $_.FullyQualifiedErrorId -notlike 'MachineSecret.*') { 'unexpected error; details withheld to keep values out of logs.' } else { $_.Exception.Message }
        [Console]::Error.WriteLine("MachineSecret error=$kind store=$Store name=$Name : $msg")
        $code = $script:MachineSecretExit[$kind]
        if (-not $code) { $code = 1 }
        if ($Exists -and $kind -eq 'NotFound') { Write-Output 'false' }
        exit $code
    }
}
