#Requires -Version 7.2

<#
.SYNOPSIS
Installs, updates or removes the startup and reconnect triggers for the PC-AI health checks.
.DESCRIPTION
Copies the checks into a content-addressed directory and points the triggers at that copy, so a
checkout that changes branch never changes what a trigger runs.

Windows, per user, least privilege. Registered as S4U so it runs at boot-time logon events
and with nobody logged on (hosts reached only over SSH have no interactive session), in
session 0 with no console window. S4U needs "Log on as a batch job"; without it the installer
falls back to an interactive-token task that runs only while the user is logged on.
  \PC-AI\LinkHealth      logon (+45 s), USB4 arrival/removal, network connect/disconnect,
                         resume, and every 30 minutes. Runs Invoke-PcaiLinkHealth.ps1 (Observe)
                         with -ExitZeroOnWarning.
  \PC-AI\ToolingHealth   logon (+2 min), network connect, and every 4 hours, when
                         Invoke-PcaiToolingHealth.ps1 is installed next to this script's checks.
                         Passes -ExitZeroOnWarning so warn findings do not read as 0x2 failures.
Windows, -System (elevated; the owner's opt-in step):
  \PC-AI\LinkHealthSystem  boot (+1 min) plus the same events, as SYSTEM, running the check in
                           Apply mode with -ExitZeroOnWarning from an admin-owned copy. It still
                           changes nothing unless the admin-owned auto-apply policy enables it.
Linux, per user (systemd --user; needs linger for boot-time runs):
  pcai-link-health.timer + .service, pcai-link-health-monitor.service (ip monitor), and
  pcai-tooling-health.timer + .service.

Every replaced task definition or unit file is saved first; -Uninstall removes what this script
installed and, with -Restore, re-registers the saved definitions.
.EXAMPLE
pwsh -NoProfile -File Tools/SystemScripts/Networking/Install-PcaiLinkHealthTrigger.ps1 -DryRun
.EXAMPLE
pwsh -NoProfile -File Tools/SystemScripts/Networking/Install-PcaiLinkHealthTrigger.ps1 -RunNow
.EXAMPLE
pwsh -NoProfile -File Tools/SystemScripts/Networking/Install-PcaiLinkHealthTrigger.ps1 -Uninstall
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet('LinkHealth', 'ToolingHealth')][string[]]$Component = @('LinkHealth', 'ToolingHealth'),
    [string]$SourceRoot,
    [string]$InstallRoot,
    [switch]$System,
    [switch]$Uninstall,
    [switch]$Restore,
    [switch]$RunNow,
    [switch]$DryRun,
    [Alias('h')][switch]$Help,
    # PowerShell cannot alias `--help`; it arrives here and is honored below (AGENTS.md: -h, --help).
    [Parameter(ValueFromRemainingArguments, DontShow)][string[]]$RemainingArguments = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$script:PcaiTaskFolder = '\PC-AI\'
$script:PcaiAdminSids = @('S-1-5-32-544', 'S-1-5-18')
# Rights that let an account change a file or directory (write data/attributes, append, delete,
# WriteDAC, WriteOwner, generic write/all), and the subset that lets it replace or take over an
# ancestor (Delete, DeleteChild, WriteDAC, WriteOwner, generic write/all). Same values as
# Invoke-PcaiLinkHealth.ps1, whose Test-PcaiAdminOwnedPath this mirrors.
$script:PcaiWriteRightsMask = [int64]0x500D0156
$script:PcaiAncestorRightsMask = [int64]0x500D0040
$script:PcaiTrustedInstallerSid = 'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464'

# Event sources verified on dtm-p1gen9 on 2026-11-21 against real USB4NET plug history:
#  - Kernel-PnP/Configuration 400 (configured) and 410 (started) record a USB4NET adapter arriving;
#  - Kernel-PnP/Device Management 1010 records "surprise removed ... missing on the bus" on unplug;
#  - NetworkProfile/Operational 10000/10001 record connect/disconnect, including the USB4 link's
#    "Unidentified network" (the existing \PC-AI tasks already use these);
#  - Power-Troubleshooter 1 records resume from sleep.
# Tcpip 4201/4202 never appeared for these adapters, so they are not used.
$script:PcaiLinkEventQuery = @'
<QueryList>
  <Query Id="0" Path="Microsoft-Windows-NetworkProfile/Operational"><Select Path="Microsoft-Windows-NetworkProfile/Operational">*[System[(EventID=10000 or EventID=10001)]]</Select></Query>
  <Query Id="1" Path="Microsoft-Windows-Kernel-PnP/Configuration"><Select Path="Microsoft-Windows-Kernel-PnP/Configuration">*[System[(EventID=400 or EventID=410)]]</Select></Query>
  <Query Id="2" Path="Microsoft-Windows-Kernel-PnP/Device Management"><Select Path="Microsoft-Windows-Kernel-PnP/Device Management">*[System[(EventID=1010)]]</Select></Query>
  <Query Id="3" Path="System"><Select Path="System">*[System[Provider[@Name='Microsoft-Windows-Power-Troubleshooter'] and (EventID=1)]]</Select></Query>
</QueryList>
'@
$script:PcaiToolingEventQuery = @'
<QueryList>
  <Query Id="0" Path="Microsoft-Windows-NetworkProfile/Operational"><Select Path="Microsoft-Windows-NetworkProfile/Operational">*[System[(EventID=10000)]]</Select></Query>
</QueryList>
'@

function ConvertTo-PcaiXmlText {
    [CmdletBinding()]
    param([AllowEmptyString()][string]$Text)
    return [Security.SecurityElement]::Escape($Text)
}

function Get-PcaiHealthFile {
    <# The files a component needs, relative to the repository root. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Root, [string[]]$Components)
    $files = [Collections.Generic.List[object]]::new()
    if ('LinkHealth' -in $Components) {
        $files.Add([pscustomobject]@{ Component = 'LinkHealth'; Source = Join-Path $Root 'Tools/SystemScripts/Networking/Invoke-PcaiLinkHealth.ps1'; Name = 'Invoke-PcaiLinkHealth.ps1' })
        if (-not $IsWindows) {
            $files.Add([pscustomobject]@{ Component = 'LinkHealth'; Source = Join-Path $Root 'Tools/SystemScripts/Networking/pcai-link-health-monitor.sh'; Name = 'pcai-link-health-monitor.sh' })
        }
    }
    if ('ToolingHealth' -in $Components) {
        $files.Add([pscustomobject]@{ Component = 'ToolingHealth'; Source = Join-Path $Root 'Tools/SystemScripts/Machine/Invoke-PcaiToolingHealth.ps1'; Name = 'Invoke-PcaiToolingHealth.ps1' })
        if ($IsWindows) {
            # The machine PATH audit ToolingHealth repeats (docs/MACHINE_PATH_POLICY.md). It runs from this hashed
            # copy, beside the script, so the scheduled run executes only what the installer deployed.
            foreach ($name in @('Test-MachinePath.ps1', 'MachinePath.psm1', 'machine-path.policy.json')) {
                $files.Add([pscustomobject]@{ Component = 'ToolingHealth'; Source = Join-Path $Root "Tools/SystemScripts/Machine/$name"; Name = $name })
            }
        }
    }
    return $files.ToArray()
}

function Get-PcaiHealthPayload {
    <# Capture the installed bytes once, including the Linux text normalization. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][object[]]$File, [switch]$NormalizeText)
    $sha = [Security.Cryptography.IncrementalHash]::CreateHash([Security.Cryptography.HashAlgorithmName]::SHA256)
    try {
        $files = @(foreach ($f in @($File | Sort-Object Name)) {
                if ($NormalizeText) {
                    $bytes = [Text.Encoding]::UTF8.GetBytes([IO.File]::ReadAllText($f.Source).Replace("`r`n", "`n"))
                } else { $bytes = [IO.File]::ReadAllBytes($f.Source) }
                $sha.AppendData([Text.Encoding]::UTF8.GetBytes($f.Name + "`n"))
                $sha.AppendData($bytes)
                [pscustomobject]@{ Name = $f.Name; Bytes = $bytes; Sha256 = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant() }
            })
        return [pscustomobject]@{ Version = [Convert]::ToHexString($sha.GetHashAndReset()).Substring(0, 12).ToLowerInvariant(); Files = $files }
    } finally { $sha.Dispose() }
}

function Assert-PcaiHealthPayload {
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Directory, [Parameter(Mandatory)]$Payload, [switch]$SystemTask)
    $conflict = "Cannot use health payload $Directory. The directory, permissions, manifest or bytes differ from the expected payload. Preserve it for inspection."
    $dir = Get-Item -LiteralPath $Directory -Force
    if (-not $dir.PSIsContainer -or ($dir.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        ($SystemTask -and -not (Test-PcaiSystemTrustedPath -Path $Directory))) { throw $conflict }
    $entries = @(Get-ChildItem -LiteralPath $Directory -Force)
    $expectedNames = @($Payload.Files.Name) + 'manifest.json'
    if ($entries.Count -ne $expectedNames.Count) { throw $conflict }
    foreach ($entry in $entries) {
        if ($entry.Name -cnotin $expectedNames -or $entry.PSIsContainer -or ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
            ($SystemTask -and -not (Test-PcaiSystemTrustedPath -Path $entry.FullName))) { throw $conflict }
    }
    try { $manifest = Get-Content -LiteralPath (Join-Path $Directory 'manifest.json') -Raw | ConvertFrom-Json -AsHashtable }
    catch { throw $conflict }
    if ($manifest -isnot [Collections.IDictionary] -or $manifest['version'] -cne $Payload.Version -or
        @($manifest['files']).Count -ne $Payload.Files.Count) { throw $conflict }
    foreach ($file in $Payload.Files) {
        $matches = @($manifest['files'] | Where-Object { $_ -is [Collections.IDictionary] -and $_['name'] -ceq $file.Name })
        $path = Join-Path $Directory $file.Name
        if ($matches.Count -ne 1 -or $matches[0]['sha256'] -ne $file.Sha256 -or (Get-FileHash -LiteralPath $path).Hash -ne $file.Sha256) {
            throw $conflict
        }
        if ($IsLinux -and $file.Name.EndsWith('.sh')) {
            & test -x $path
            if ($LASTEXITCODE -ne 0) { throw $conflict }
        }
    }
}

function Publish-PcaiHealthPayload {
    <# Publish a complete version once. No task or unit points to the private stage. #>
    [CmdletBinding()]
    param([string]$Root, [string]$Directory, [string]$StagingParent = (Split-Path -Parent $Directory), $Payload, [switch]$SystemTask)
    if (Get-Item -LiteralPath $Directory -Force -ErrorAction SilentlyContinue) {
        Assert-PcaiHealthPayload -Directory $Directory -Payload $Payload -SystemTask:$SystemTask
        return
    }
    $stage = Join-Path $StagingParent ('.pcai-health-stage-' + [guid]::NewGuid().ToString('N'))
    try {
        if ($SystemTask) { New-PcaiProtectedDirectory -Path $stage }
        else { $null = New-Item -ItemType Directory -Path $stage }
        foreach ($file in $Payload.Files) {
            $path = Join-Path $stage $file.Name
            [IO.File]::WriteAllBytes($path, $file.Bytes)
            if ($IsLinux -and $file.Name.EndsWith('.sh')) {
                & chmod 0755 $path
                if ($LASTEXITCODE -ne 0) { throw "Could not make the staged health payload executable: $path" }
            }
        }
        $commit = $null
        try { $commit = (& git -C $Root rev-parse HEAD 2>$null) } catch { $commit = $null }
        [ordered]@{ version = $Payload.Version; installedAtUtc = [DateTime]::UtcNow.ToString('o'); sourceRoot = $Root; sourceCommit = $commit
            files = @($Payload.Files | ForEach-Object { [ordered]@{ name = $_.Name; sha256 = $_.Sha256 } })
        } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $stage 'manifest.json')
        if ($SystemTask) { Protect-PcaiSystemFile -Directory $stage }
        Assert-PcaiHealthPayload -Directory $stage -Payload $Payload -SystemTask:$SystemTask
        try { [IO.Directory]::Move($stage, $Directory) }
        catch [IO.IOException] {
            # A concurrent installer can publish the same content first. Check its bytes before reuse.
            if (-not (Get-Item -LiteralPath $Directory -Force -ErrorAction SilentlyContinue)) { throw }
        }
        Assert-PcaiHealthPayload -Directory $Directory -Payload $Payload -SystemTask:$SystemTask
    } finally {
        # Delete only our known staged leaf files. Never traverse substitute directories or links.
        $leftover = Get-Item -LiteralPath $stage -Force -ErrorAction SilentlyContinue
        if ($leftover -and $leftover.PSIsContainer -and -not ($leftover.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            foreach ($name in (@($Payload.Files.Name) + 'manifest.json')) { [IO.File]::Delete((Join-Path $stage $name)) }
            [IO.Directory]::Delete($stage)
        }
    }
}

function Test-PcaiSystemTrustedPath {
    <#
    .SYNOPSIS
    True when a path is safe for the SYSTEM task to run from or restore: the path and its parent
    are owned by Administrators or SYSTEM, no other account can change the path, and no ancestor
    up to and including the volume root is a reparse point, has an untrusted owner, or lets
    another account delete, rename or re-permission it. The volume root is checked like any
    ancestor: a custom volume whose root grants Users DeleteChild would let them replace the
    whole tree. TrustedInstaller may own ancestors and hold rights on them (it owns C:\ and
    C:\Program Files). Mirrors Test-PcaiAdminOwnedPath in Invoke-PcaiLinkHealth.ps1, which
    applies the same rule to the policy and plan at run time.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Path, [switch]$AncestorOnly)
    # -AncestorOnly judges $Path itself as an ancestor too (it may let others create entries, as
    # %ProgramData% does), for checking the chain above a directory before anything is created in it.
    if (-not $IsWindows -or -not (Test-Path -LiteralPath $Path)) { return $false }
    $trustedOwners = $script:PcaiAdminSids + @($script:PcaiTrustedInstallerSid)
    $chain = [Collections.Generic.List[string]]::new()
    $cursor = (Get-Item -LiteralPath $Path -Force).FullName
    while ($cursor) { $chain.Add($cursor); $cursor = Split-Path -Parent $cursor }
    for ($i = 0; $i -lt $chain.Count; $i++) {
        $item = Get-Item -LiteralPath $chain[$i] -Force
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { return $false }
        $acl = Get-Acl -LiteralPath $chain[$i]
        $owner = $acl.GetOwner([Security.Principal.SecurityIdentifier]).Value
        if (-not $AncestorOnly -and $i -le 1 -and $owner -notin $script:PcaiAdminSids) { return $false }
        if ($owner -notin $trustedOwners) { return $false }
        $mask = if ($i -eq 0 -and -not $AncestorOnly) { $script:PcaiWriteRightsMask } else { $script:PcaiAncestorRightsMask }
        foreach ($rule in $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])) {
            if ($rule.AccessControlType -ne 'Allow' -or $rule.IdentityReference.Value -in $trustedOwners) { continue }
            if ($rule.PropagationFlags -band [Security.AccessControl.PropagationFlags]::InheritOnly) { continue }
            if ([int64]$rule.FileSystemRights -band $mask) { return $false }
        }
    }
    return $true
}

function Resolve-PcaiSystemPwsh {
    <#
    .SYNOPSIS
    The pwsh.exe the SYSTEM task may run: the first candidate whose executable and whole runtime
    directory pass Test-PcaiSystemTrustedPath, else a terminating error.
    .DESCRIPTION
    The task runs the interpreter as SYSTEM before any script check, so a pwsh.exe, or a DLL in its
    directory, that a standard user can replace is a privilege escalation. The installer's own
    $PSHOME is tried first; a per-user or portable install (dtm-p1gen9's C:\codedev\tools\PowerShell
    grants Authenticated Users Modify) fails, and a machine-wide install under Program Files is
    used instead. The directory is checked as a path, so no other account may add files to it.
    #>
    [CmdletBinding()]
    param([string[]]$Candidate = @((Join-Path $PSHOME 'pwsh.exe'), (Join-Path ([Environment]::GetFolderPath('ProgramFiles')) 'PowerShell\7\pwsh.exe')))
    $tried = [Collections.Generic.List[string]]::new()
    foreach ($exe in @($Candidate | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { $tried.Add("$exe (absent)"); continue }
        if ((Test-PcaiSystemTrustedPath -Path $exe) -and (Test-PcaiSystemTrustedPath -Path (Split-Path -Parent $exe))) { return $exe }
        $tried.Add("$exe (it, its directory or an ancestor is not admin-owned and protected)")
    }
    throw "No PowerShell 7 is trusted to run as SYSTEM: $($tried -join '; '). Install PowerShell 7 machine-wide (the MSI, under Program Files), then rerun -System."
}

function Protect-PcaiSystemFile {
    <#
    .SYNOPSIS
    Makes Administrators the owner of every file in the given directories, then verifies each one
    with Test-PcaiSystemTrustedPath; throws naming any file that still fails.
    .DESCRIPTION
    On client Windows a file an elevated administrator creates is owned by that user, not by
    Administrators, and a directory's owner does not pass to its files. The scripts, manifest and
    baselines the SYSTEM task runs or restores would stay user-owned, so the user could re-permission
    and replace them, and the watcher's own scan of its root would refuse them (codex review of #344
    at 61707f9e). Run elevated; an elevated token may assign Administrators as owner.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string[]]$Directory)
    foreach ($d in $Directory) {
        foreach ($f in @(Get-ChildItem -LiteralPath $d -File -Force -ErrorAction Stop)) {
            $acl = Get-Acl -LiteralPath $f.FullName
            $acl.SetOwner([Security.Principal.SecurityIdentifier]'S-1-5-32-544')
            Set-Acl -LiteralPath $f.FullName -AclObject $acl
            if (-not (Test-PcaiSystemTrustedPath -Path $f.FullName)) {
                throw "$($f.FullName) is not admin-owned and protected after the install set its owner; review its ACL before registering a SYSTEM task"
            }
        }
    }
}

function New-PcaiProtectedDirectory {
    <# Admin-owned directory: Administrators and SYSTEM full control, Users read and execute. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { $null = New-Item -ItemType Directory -Path $Path -Force }
    $acl = [Security.AccessControl.DirectorySecurity]::new()
    $acl.SetAccessRuleProtection($true, $false)
    $acl.SetOwner([Security.Principal.SecurityIdentifier]'S-1-5-32-544')
    foreach ($sid in $script:PcaiAdminSids) {
        $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new([Security.Principal.SecurityIdentifier]$sid, 'FullControl', 'ContainerInherit, ObjectInherit', 'None', 'Allow'))
    }
    $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new([Security.Principal.SecurityIdentifier]'S-1-5-32-545', 'ReadAndExecute', 'ContainerInherit, ObjectInherit', 'None', 'Allow'))
    Set-Acl -LiteralPath $Path -AclObject $acl
}

function New-PcaiTaskXml {
    <#
    .SYNOPSIS
    Builds a Task Scheduler 1.4 definition. Pure function, so the triggers can be tested.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$Description,
        [Parameter(Mandatory)][string]$Command,
        [Parameter(Mandatory)][string]$Arguments,
        [Parameter(Mandatory)][ValidateSet('User', 'System')][string]$Principal,
        [string]$UserId,
        [ValidateSet('S4U', 'InteractiveToken')][string]$LogonType = 'S4U',
        [string]$LogonDelay,
        [string]$BootDelay,
        [string]$EventQuery,
        [string]$EventDelay = 'PT15S',
        [string]$RepeatInterval,
        [string]$ExecutionTimeLimit = 'PT5M',
        [ValidateRange(0, 10)][int]$Priority = 7
    )
    $t = [Collections.Generic.List[string]]::new()
    if ($BootDelay) { $t.Add("<BootTrigger><Enabled>true</Enabled><Delay>$BootDelay</Delay></BootTrigger>") }
    if ($LogonDelay) { $t.Add("<LogonTrigger><Enabled>true</Enabled><UserId>$(ConvertTo-PcaiXmlText $UserId)</UserId><Delay>$LogonDelay</Delay></LogonTrigger>") }
    if ($EventQuery) { $t.Add("<EventTrigger><Enabled>true</Enabled><Delay>$EventDelay</Delay><Subscription>$(ConvertTo-PcaiXmlText $EventQuery)</Subscription></EventTrigger>") }
    if ($RepeatInterval) {
        $start = [DateTime]::Now.Date.ToString('yyyy-MM-ddTHH:mm:ss')
        $t.Add("<TimeTrigger><Enabled>true</Enabled><StartBoundary>$start</StartBoundary><Repetition><Interval>$RepeatInterval</Interval><StopAtDurationEnd>false</StopAtDurationEnd></Repetition></TimeTrigger>")
    }
    $principalXml = if ($Principal -eq 'System') {
        '<Principal id="Author"><UserId>S-1-5-18</UserId><RunLevel>HighestAvailable</RunLevel></Principal>'
    } else {
        "<Principal id=`"Author`"><UserId>$(ConvertTo-PcaiXmlText $UserId)</UserId><LogonType>$LogonType</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal>"
    }
    return @"
<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.4" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Author>PC-AI</Author><Description>$(ConvertTo-PcaiXmlText $Description)</Description></RegistrationInfo>
  <Triggers>$($t -join '')</Triggers>
  <Principals>$principalXml</Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <IdleSettings><StopOnIdleEnd>false</StopOnIdleEnd><RestartOnIdle>false</RestartOnIdle></IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>true</Hidden>
    <ExecutionTimeLimit>$ExecutionTimeLimit</ExecutionTimeLimit>
    <Priority>$Priority</Priority>
  </Settings>
  <Actions Context="Author"><Exec><Command>$(ConvertTo-PcaiXmlText $Command)</Command><Arguments>$(ConvertTo-PcaiXmlText $Arguments)</Arguments></Exec></Actions>
</Task>
"@
}

function Get-PcaiTaskSpec {
    <# The task definitions this installer owns. Pure function. #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$BinDir,
        [Parameter(Mandatory)][string]$Pwsh,
        [Parameter(Mandatory)][string]$UserId,
        [string[]]$Components,
        [ValidateSet('S4U', 'InteractiveToken')][string]$LogonType = 'S4U',
        [switch]$SystemTask
    )
    $common = "-NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File"
    $specs = [Collections.Generic.List[object]]::new()
    if ($SystemTask) {
        if ('LinkHealth' -in $Components) {
            $specs.Add([pscustomobject]@{ Name = 'LinkHealthSystem'; Xml = New-PcaiTaskXml -Principal System -Command $Pwsh `
                        -Arguments "$common `"$(Join-Path $BinDir 'Invoke-PcaiLinkHealth.ps1')`" -Mode Apply -Trigger Event -NoBus -ExitZeroOnWarning" `
                        -Description 'PC-AI USB4 link health, boot and reconnect, SYSTEM. Applies the recorded route plan only when the admin-owned auto-apply policy enables it.' `
                        -BootDelay 'PT1M' -EventQuery $script:PcaiLinkEventQuery -RepeatInterval 'PT30M' -Priority 6 })
        }
        return $specs.ToArray()
    }
    if ('LinkHealth' -in $Components) {
        $specs.Add([pscustomobject]@{ Name = 'LinkHealth'; Xml = New-PcaiTaskXml -Principal User -UserId $UserId -LogonType $LogonType -Command $Pwsh `
                    -Arguments "$common `"$(Join-Path $BinDir 'Invoke-PcaiLinkHealth.ps1')`" -Trigger Event -ExitZeroOnWarning" `
                    -Description 'PC-AI USB4 link health (read-only): logon, USB4 arrival/removal, network change, resume, every 30 minutes.' `
                    -LogonDelay 'PT45S' -EventQuery $script:PcaiLinkEventQuery -RepeatInterval 'PT30M' -Priority 6 })
    }
    if ('ToolingHealth' -in $Components) {
        $specs.Add([pscustomobject]@{ Name = 'ToolingHealth'; Xml = New-PcaiTaskXml -Principal User -UserId $UserId -LogonType $LogonType -Command $Pwsh `
                    -Arguments "$common `"$(Join-Path $BinDir 'Invoke-PcaiToolingHealth.ps1')`" -Trigger Event -ExitZeroOnWarning" `
                    -Description 'PC-AI profile and tooling health: profile chain, tool shims, fast-forward of clean default-branch checkouts, stale worktree and PR report.' `
                    -LogonDelay 'PT2M' -EventQuery $script:PcaiToolingEventQuery -EventDelay 'PT1M' -RepeatInterval 'PT4H' -ExecutionTimeLimit 'PT15M' -Priority 6 })
    }
    return $specs.ToArray()
}

function Get-PcaiSystemdUnit {
    <# The systemd --user units this installer owns. Pure function. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$BinDir, [Parameter(Mandatory)][string]$Pwsh, [string[]]$Components)
    $units = [ordered]@{}
    if ('LinkHealth' -in $Components) {
        $units['pcai-link-health.service'] = @"
[Unit]
Description=PC-AI USB4/Thunderbolt link health (read-only)
Documentation=https://github.com/David-Martel/PC-AI/blob/main/docs/usb4/link-health.md

[Service]
Type=oneshot
# The user manager's PATH lacks ~/.local/bin and ~/bin, where agent-bus and pcai-tb live.
Environment=PATH=%h/.local/bin:%h/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=$Pwsh -NoLogo -NoProfile -NonInteractive -File $BinDir/Invoke-PcaiLinkHealth.ps1 -Trigger Systemd
TimeoutStartSec=300
# Exit 2 means the check ran and found something to report; it is not a unit failure.
SuccessExitStatus=2
"@
        $units['pcai-link-health.timer'] = @'
[Unit]
Description=Run PC-AI link health at user-manager start and every 30 minutes

[Timer]
OnStartupSec=60
OnUnitActiveSec=30min
Unit=pcai-link-health.service

[Install]
WantedBy=timers.target
'@
        $units['pcai-link-health-monitor.service'] = @"
[Unit]
Description=Start PC-AI link health when a Thunderbolt network interface changes

[Service]
Type=simple
ExecStart=/usr/bin/env bash $BinDir/pcai-link-health-monitor.sh
Restart=always
RestartSec=10

[Install]
WantedBy=default.target
"@
    }
    if ('ToolingHealth' -in $Components) {
        $units['pcai-tooling-health.service'] = @"
[Unit]
Description=PC-AI profile and tooling health

[Service]
Type=oneshot
Environment=PATH=%h/.local/bin:%h/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=$Pwsh -NoLogo -NoProfile -NonInteractive -File $BinDir/Invoke-PcaiToolingHealth.ps1 -Trigger Systemd
TimeoutStartSec=900
SuccessExitStatus=2
"@
        $units['pcai-tooling-health.timer'] = @'
[Unit]
Description=Run PC-AI tooling health at user-manager start and every 4 hours

[Timer]
OnStartupSec=2min
OnUnitActiveSec=4h
Unit=pcai-tooling-health.service

[Install]
WantedBy=timers.target
'@
    }
    return $units
}

function Install-PcaiHealthWindows {
    [CmdletBinding()]
    param([string]$Root, [string]$Target, [string[]]$Components, [switch]$SystemTask, [switch]$Remove, [switch]$RestoreSaved, [switch]$StartNow, [switch]$IsDryRun)
    # Not "$env:USERDOMAIN\$env:USERNAME": an OpenSSH session on a workgroup host reports
    # USERDOMAIN=WORKGROUP, which Task Scheduler cannot map to an account (seen on dtm-p1gen7).
    $userId = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    $pwsh = Join-Path $PSHOME 'pwsh.exe'
    $backupDir = Join-Path $Target 'backup'
    if ($Remove) {
        $names = if ($SystemTask) { @('LinkHealthSystem') } else { @($Components) }
        foreach ($n in $names) {
            $existing = Get-ScheduledTask -TaskPath $script:PcaiTaskFolder -TaskName $n -ErrorAction SilentlyContinue
            if (-not $existing) { Write-Output "absent: $($script:PcaiTaskFolder)$n"; continue }
            if ($IsDryRun) { Write-Output "would remove: $($script:PcaiTaskFolder)$n"; continue }
            Unregister-ScheduledTask -TaskPath $script:PcaiTaskFolder -TaskName $n -Confirm:$false
            Write-Output "removed: $($script:PcaiTaskFolder)$n"
            if ($RestoreSaved) {
                $saved = Get-Item -LiteralPath (Join-Path $backupDir "$n.baseline.xml") -ErrorAction SilentlyContinue
                if (-not $saved) { Write-Output "no pre-install definition of $n to restore (baseline: none)" }
                if ($saved -and $SystemTask -and -not (Test-PcaiSystemTrustedPath -Path $saved.FullName)) {
                    Write-Output "refusing to restore $n from $($saved.FullName): it or a parent directory is not admin-owned and protected; review it by hand"
                    $saved = $null
                }
                if ($saved) {
                    Register-ScheduledTask -TaskPath $script:PcaiTaskFolder -TaskName $n -Xml (Get-Content -LiteralPath $saved.FullName -Raw) | Out-Null
                    Write-Output "restored: $($script:PcaiTaskFolder)$n from $($saved.Name)"
                }
            }
        }
        return
    }
    $files = @(Get-PcaiHealthFile -Root $Root -Components $Components | Where-Object { Test-Path -LiteralPath $_.Source })
    $present = @($files | ForEach-Object Component | Sort-Object -Unique)
    foreach ($c in $Components) { if ($c -notin $present) { Write-Output "skipped component $c`: its script is not in $Root" } }
    if (-not $files) { throw "No health scripts found under $Root" }
    $payload = Get-PcaiHealthPayload -File $files
    $bin = Join-Path $Target $payload.Version
    if ($IsDryRun) {
        # A dry run refuses an untrusted interpreter exactly as the real install would.
        if ($SystemTask) { $pwsh = Resolve-PcaiSystemPwsh; Write-Output "would run the SYSTEM task with $pwsh" }
        $specs = Get-PcaiTaskSpec -BinDir $bin -Pwsh $pwsh -UserId $userId -Components $present -SystemTask:$SystemTask
        Write-Output "would install $($files.Count) file(s) to $bin"
        foreach ($s in $specs) { Write-Output "would register $($script:PcaiTaskFolder)$($s.Name)" }
        return
    }
    $stageParent = $Target
    if ($SystemTask) {
        # The interpreter runs as SYSTEM before any script check, so it needs the same custody.
        # Resolved before anything below creates, protects or rebuilds a directory, so a refusal
        # leaves the existing install (and any task pointing into it) untouched.
        $pwsh = Resolve-PcaiSystemPwsh
        # The SYSTEM task trusts everything under %ProgramData%\pcai-usb4\link-health. Protect that
        # directory itself, not only bin\, and refuse a pcai-usb4 or link-health that another
        # account created first (it could otherwise swap the scripts the task runs).
        $linkRoot = Split-Path -Parent $Target
        $usb4Root = Split-Path -Parent $linkRoot
        # Keep partial stages outside the tree inspected by a running SYSTEM watcher.
        $stageParent = $usb4Root
        # Everything above pcai-usb4 is checked before any directory is created or re-permissioned: a
        # junction or replaceable ancestor there would point the ACL changes below into another tree
        # (codex review of #344 at 77bcc55c).
        $anchor = Split-Path -Parent $usb4Root
        if (-not $anchor -or -not (Test-PcaiSystemTrustedPath -Path $anchor -AncestorOnly)) {
            throw "$Target is not trusted for a SYSTEM task: an ancestor up to the volume root ($anchor) is missing, has an untrusted owner, is a reparse point or lets another account replace it. Use the default %ProgramData% root or fix the ACLs."
        }
        foreach ($dir in @($usb4Root, $linkRoot, $Target)) {
            if (-not (Test-Path -LiteralPath $dir)) { continue }
            $item = Get-Item -LiteralPath $dir -Force
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "$dir is a reparse point; review and remove it" }
            $owner = (Get-Acl -LiteralPath $dir).GetOwner([Security.Principal.SecurityIdentifier]).Value
            if ($owner -notin $script:PcaiAdminSids) { throw "$dir is owned by $owner, not Administrators or SYSTEM; review it, then: icacls `"$dir`" /setowner *S-1-5-32-544" }
        }
        if (-not (Test-Path -LiteralPath $usb4Root)) { New-PcaiProtectedDirectory -Path $usb4Root }
        if (-not (Test-PcaiSystemTrustedPath -Path $stageParent)) {
            throw "The SYSTEM health payload staging parent ($stageParent) must be protected against writes by other accounts. Review its ownership and ACL before rerunning -System."
        }
        New-PcaiProtectedDirectory -Path $linkRoot
        New-PcaiProtectedDirectory -Path $Target
        # The install root's own chain first: below an untrusted ancestor nothing inside can be trusted.
        if (-not (Test-PcaiSystemTrustedPath -Path $Target)) {
            throw "$Target is not trusted for a SYSTEM task: it or an ancestor up to the volume root has an untrusted owner, is a reparse point or lets another account replace it. Use the default %ProgramData% root or fix the ACLs."
        }
        # Protecting a directory does not change what is already in it. The SYSTEM task reads and appends
        # to its state files there (last-run.txt, history.jsonl, run.lock), so an entry planted while the
        # directory let users create files must not survive into a SYSTEM install. That covers bin\backup
        # too, which the install below protects and cleans: a junction planted there would carry those ACL
        # changes and deletions outside the tree (codex review of #344 at 4ec06bb1). Get-ChildItem does not
        # follow a junction, and the trust check refuses a reparse point. Publication checks this
        # version's directory separately, including its custody, manifest and contents.
        $planted = @(Get-ChildItem -LiteralPath $linkRoot -Recurse -Force -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -ne $bin -and -not $_.FullName.StartsWith($bin + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase) -and -not (Test-PcaiSystemTrustedPath -Path $_.FullName) })
        if ($planted) {
            throw "$linkRoot holds entries that are not admin-owned and protected: $(@($planted | Select-Object -First 5 | ForEach-Object FullName) -join '; '). Review and remove them, then rerun -System."
        }
        New-PcaiProtectedDirectory -Path $backupDir
        # A baseline a user planted while the tree was writable would later be restored elevated.
        foreach ($f in @(Get-ChildItem -LiteralPath $backupDir -File -Force -ErrorAction SilentlyContinue)) {
            if (-not (Test-PcaiSystemTrustedPath -Path $f.FullName)) {
                Remove-Item -LiteralPath $f.FullName -Force
                Write-Output "removed untrusted backup $($f.Name) (not admin-owned and protected)"
            }
        }
    }
    $specs = Get-PcaiTaskSpec -BinDir $bin -Pwsh $pwsh -UserId $userId -Components $present -SystemTask:$SystemTask
    $null = New-Item -ItemType Directory -Force -Path $Target, $backupDir
    Publish-PcaiHealthPayload -Root $Root -Directory $bin -Payload $payload -StagingParent $stageParent -SystemTask:$SystemTask
    foreach ($s in $specs) {
        $existing = Get-ScheduledTask -TaskPath $script:PcaiTaskFolder -TaskName $s.Name -ErrorAction SilentlyContinue
        # The first install records the pre-install baseline once (a definition, or a marker that
        # there was none); -Restore uses only the baseline, never a later copy of our own task.
        if (-not (Get-ChildItem -LiteralPath $backupDir -Filter "$($s.Name).baseline.*" -ErrorAction SilentlyContinue)) {
            # A task this installer registered earlier (before baselines existed) is not a baseline.
            $existingDescription = if ($existing -and $existing.PSObject.Properties['Description']) { [string]$existing.Description } else { '' }
            if ($existing -and $existingDescription -notmatch '^PC-AI (USB4 link health|profile and tooling health)') { Export-ScheduledTask -TaskPath $script:PcaiTaskFolder -TaskName $s.Name | Set-Content -LiteralPath (Join-Path $backupDir "$($s.Name).baseline.xml") }
            else { Set-Content -LiteralPath (Join-Path $backupDir "$($s.Name).baseline.none") -Value 'no task existed before the first install' }
        }
        if ($existing) {
            Export-ScheduledTask -TaskPath $script:PcaiTaskFolder -TaskName $s.Name |
                Set-Content -LiteralPath (Join-Path $backupDir ("{0}.{1}.xml" -f $s.Name, [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')))
        }
        if ($SystemTask) { Protect-PcaiSystemFile -Directory $backupDir }
        try {
            Register-ScheduledTask -TaskPath $script:PcaiTaskFolder -TaskName $s.Name -Xml $s.Xml -Force -ErrorAction Stop | Out-Null
            $mode = if ($SystemTask) { 'SYSTEM' } else { 'S4U' }
        } catch {
            if ($SystemTask) { throw }
            # S4U needs the "Log on as a batch job" right, which standard users lack by default.
            # Fall back to an interactive-token task, which runs only while the user is logged on.
            $fallback = Get-PcaiTaskSpec -BinDir $bin -Pwsh $pwsh -UserId $userId -Components @($specs | Where-Object Name -eq $s.Name | ForEach-Object { $_.Name }) -LogonType InteractiveToken
            Register-ScheduledTask -TaskPath $script:PcaiTaskFolder -TaskName $s.Name -Xml @($fallback)[0].Xml -Force -ErrorAction Stop | Out-Null
            $mode = 'InteractiveToken (S4U refused: ' + $_.Exception.Message.Trim() + '; runs only while logged on)'
        }
        Write-Output "registered $($script:PcaiTaskFolder)$($s.Name) -> $bin as $mode"
        if ($StartNow) { Start-ScheduledTask -TaskPath $script:PcaiTaskFolder -TaskName $s.Name; Write-Output "started $($s.Name)" }
    }
}

function Invoke-PcaiSystemdActivation {
    <#
    .SYNOPSIS
    Reloads the user manager, then enables and starts the timers and the monitor (and, with
    -StartNow, the health services), checking every systemctl exit status.
    .DESCRIPTION
    An unavailable user manager or a unit that fails to start used to be followed by "enabled"
    and a successful install while nothing was monitoring (codex review of #344 at 77bcc55c).
    Each step's failure is recorded, the remaining steps still run, and the function throws
    with every failure named, so the installer exits nonzero.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string[]]$Unit, [switch]$StartNow)
    $failed = [Collections.Generic.List[string]]::new()
    $run = {
        param([string[]]$Argument)
        # Out-Host keeps systemctl's own messages visible without turning them into this block's result.
        & systemctl --user @Argument 2>&1 | Out-Host
        if ($LASTEXITCODE -ne 0) { $failed.Add("systemctl --user $($Argument -join ' ') exited $LASTEXITCODE"); return $false }
        return $true
    }
    if (& $run -Argument @('daemon-reload')) {
        foreach ($u in @($Unit | Where-Object { $_ -like '*.timer' -or $_ -eq 'pcai-link-health-monitor.service' })) {
            $ok = & $run -Argument @('enable', '--now', $u)
            if ($ok -and $u -like '*.service') { $ok = & $run -Argument @('restart', $u) }
            if ($ok) { Write-Output "enabled $u" }
        }
        if ($StartNow) {
            foreach ($u in @($Unit | Where-Object { $_ -like '*health.service' })) { if (& $run -Argument @('start', '--no-block', $u)) { Write-Output "started $u" } }
        }
    }
    if ($failed.Count) { throw "systemd activation failed: $($failed -join '; ')" }
}

function Install-PcaiHealthLinux {
    [CmdletBinding()]
    param([string]$Root, [string]$Target, [string[]]$Components, [switch]$Remove, [switch]$RestoreSaved, [switch]$StartNow, [switch]$IsDryRun)
    $unitDir = Join-Path $HOME '.config/systemd/user'
    $backupDir = Join-Path $Target 'backup'
    $pwsh = Join-Path $PSHOME 'pwsh'
    $allUnits = @(Get-PcaiSystemdUnit -BinDir '/x' -Pwsh $pwsh -Components $Components).Keys
    if ($Remove) {
        foreach ($u in $allUnits) {
            if ($IsDryRun) { Write-Output "would disable and remove $u"; continue }
            & systemctl --user disable --now $u 2>$null
            Remove-Item -LiteralPath (Join-Path $unitDir $u) -Force -ErrorAction SilentlyContinue
            Write-Output "removed $u"
            if ($RestoreSaved) {
                $saved = Get-Item -LiteralPath (Join-Path $backupDir "$u.baseline") -ErrorAction SilentlyContinue
                if ($saved) { Copy-Item -LiteralPath $saved.FullName -Destination (Join-Path $unitDir $u); Write-Output "restored $u from $($saved.Name)" }
            }
        }
        if (-not $IsDryRun) {
            & systemctl --user daemon-reload
            if ($LASTEXITCODE -ne 0) { throw "systemctl --user daemon-reload failed (exit $LASTEXITCODE) after removing the units" }
        }
        return
    }
    $files = @(Get-PcaiHealthFile -Root $Root -Components $Components | Where-Object { Test-Path -LiteralPath $_.Source })
    if (-not $files) { throw "No health scripts found under $Root" }
    $present = @($files | ForEach-Object Component | Sort-Object -Unique)
    $payload = Get-PcaiHealthPayload -File $files -NormalizeText
    $bin = Join-Path $Target $payload.Version
    $units = Get-PcaiSystemdUnit -BinDir $bin -Pwsh $pwsh -Components $present
    if ($IsDryRun) {
        Write-Output "would install $($files.Count) file(s) to $bin"
        foreach ($u in $units.Keys) { Write-Output "would write and enable $u" }
        return
    }
    $null = New-Item -ItemType Directory -Force -Path $Target, $backupDir, $unitDir
    Publish-PcaiHealthPayload -Root $Root -Directory $bin -Payload $payload
    $stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
    foreach ($u in $units.Keys) {
        $path = Join-Path $unitDir $u
        $baseline = Join-Path $backupDir "$u.baseline"
        if (-not (Test-Path -LiteralPath $baseline) -and -not (Test-Path -LiteralPath "$baseline.none")) {
            if ((Test-Path -LiteralPath $path) -and -not (Select-String -LiteralPath $path -Pattern '^Description=.*PC-AI' -Quiet)) { Copy-Item -LiteralPath $path -Destination $baseline }
            else { Set-Content -LiteralPath "$baseline.none" -Value 'no unit existed before the first install' }
        }
        if (Test-Path -LiteralPath $path) { Copy-Item -LiteralPath $path -Destination (Join-Path $backupDir "$u.$stamp") }
        [IO.File]::WriteAllText($path, ($units[$u] -replace "`r`n", "`n") + "`n", [Text.UTF8Encoding]::new($false))
        Write-Output "wrote $path"
    }
    Invoke-PcaiSystemdActivation -Unit @($units.Keys) -StartNow:$StartNow
    $linger = (& loginctl show-user $env:USER -p Linger 2>$null)
    if ($linger -ne 'Linger=yes') { Write-Output "NOTE: linger is off, so units start at login, not boot. Owner: sudo loginctl enable-linger $env:USER" }
}

if ($MyInvocation.InvocationName -ne '.') {
    $unknown = @($RemainingArguments | Where-Object { $_ -ne '--help' })
    if ($unknown) { throw "Unknown arguments: $($unknown -join ' '). Use -h or --help." }
    if ($Help -or $RemainingArguments -contains '--help') { Get-Help $PSCommandPath -Detailed; return }
    if (-not $SourceRoot) { $SourceRoot = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path }
    if ($IsWindows) {
        if ($System) {
            $elevated = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
            if (-not $elevated -and -not $DryRun) { throw '-System registers a SYSTEM task and needs an elevated PowerShell.' }
            if (-not $InstallRoot) { $InstallRoot = Join-Path $env:ProgramData 'pcai-usb4\link-health\bin' }
        } elseif (-not $InstallRoot) { $InstallRoot = Join-Path $env:LOCALAPPDATA 'PC-AI\health-bin' }
        Install-PcaiHealthWindows -Root $SourceRoot -Target $InstallRoot -Components $Component -SystemTask:$System -Remove:$Uninstall -RestoreSaved:$Restore -StartNow:$RunNow -IsDryRun:$DryRun
    } elseif ($IsLinux) {
        if ($System) { throw '-System is Windows-only; on Linux the auto-apply path is not implemented (route-plan emits Windows commands).' }
        if (-not $InstallRoot) { $InstallRoot = Join-Path $HOME '.local/share/pcai/health-bin' }
        Install-PcaiHealthLinux -Root $SourceRoot -Target $InstallRoot -Components $Component -Remove:$Uninstall -RestoreSaved:$Restore -StartNow:$RunNow -IsDryRun:$DryRun
    } else {
        throw 'Unsupported platform'
    }
}
