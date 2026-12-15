#Requires -Version 5.1
<#
Bitwarden-backed machine credential helpers and read-mostly fleet Remote Desktop diagnostics, deployed to ~/.machine.

Manifests (rdp-credentials.json, os-credentials.json, firmware-credentials.json) sit next to the installed module and
hold Bitwarden item IDs and names, never secrets; they stay machine-local. Stored TERMSRV/* credentials, .rdp files
and the fleet name convention belong to headscale-ops (fleet/fleet-access/README.md); this module only diagnoses.
Runbook: docs/windows-fleet-rdp.md. Tests: Tests/Unit/MachineRdpTooling.Tests.ps1.
#>
Set-StrictMode -Version Latest

# Manifests live next to the installed module; probes ship with it. Tests point these at TestDrive.
$script:MachineCredentialRoot = $PSScriptRoot
$script:MachineToolRoot = $PSScriptRoot
# cmd.exe, the stock OpenSSH DefaultShell, refuses command lines over 8191 characters.
$script:MaxRemoteCommandLength = 8000

#region Bitwarden and manifests

function Invoke-MachineBwCommand {
    <#
    .SYNOPSIS
    Runs one bw CLI command in an unlocked session and restores the caller's BW_SESSION afterwards.
    .DESCRIPTION
    Vault output is never echoed on failure. Unlock-BwVault.ps1 must sit next to this module.
    #>
    param([Parameter(Mandatory)][string[]]$Arguments)
    $previousSession = $env:BW_SESSION
    . (Join-Path $PSScriptRoot 'Unlock-BwVault.ps1')
    try {
        if ((Invoke-BwVaultUnlock -Quiet) -ne 0 -or -not $env:BW_SESSION) {
            throw 'Bitwarden session initialization failed.'
        }
        $result = & bw @Arguments 2>$null
        $nativeExitCode = $LASTEXITCODE
        if ($nativeExitCode -ne 0) { throw 'Bitwarden operation failed; vault output suppressed.' }
        return ($result -join "`n")
    } finally { $env:BW_SESSION = $previousSession }
}

function ConvertTo-MachineSecureString {
    # Builds a read-only SecureString from vault JSON without ConvertTo-SecureString -AsPlainText.
    param([Parameter(Mandatory)][AllowEmptyString()][string]$Value)
    $secure = [securestring]::new()
    foreach ($character in $Value.ToCharArray()) { $secure.AppendChar($character) }
    $secure.MakeReadOnly()
    return $secure
}

function Get-MachineJsonProperty {
    # StrictMode-safe read of an optional property from ConvertFrom-Json output.
    param($InputObject, [Parameter(Mandatory)][string]$Name)
    if ($null -eq $InputObject) { return $null }
    $property = $InputObject.PSObject.Properties[$Name]
    if ($null -eq $property) { return $null }
    return $property.Value
}

function Get-MachineCredentialManifest {
    # Reads one machine-local manifest by file name from the manifest root.
    param([Parameter(Mandatory)][string]$FileName)
    $path = Join-Path $script:MachineCredentialRoot $FileName
    return (Get-Content -LiteralPath $path -Raw -ErrorAction Stop | ConvertFrom-Json)
}

function Get-MachineFirmwareCredential {
    <#
    .SYNOPSIS
    Gets a vault reference, or explicitly retrieves its firmware credential as SecureString.
    .EXAMPLE
    Get-MachineFirmwareCredential minisforum-ms01
    .EXAMPLE
    $credential = Get-MachineFirmwareCredential minisforum-ms01 -AsSecureString
    #>
    [CmdletBinding()]
    param([Parameter(Position = 0)][string]$Machine = 'minisforum-ms01', [switch]$AsSecureString)
    $manifest = Get-MachineCredentialManifest -FileName 'firmware-credentials.json'
    $property = $manifest.PSObject.Properties[$Machine]
    if ($null -eq $property) { throw 'No firmware credential reference exists for that machine.' }
    $reference = $property.Value
    if (-not $AsSecureString) {
        return [pscustomobject]@{ Machine = $Machine; ItemId = $reference.itemId; Name = $reference.name
            FieldName = $reference.fieldName; Status = $reference.status
        }
    }
    $item = Invoke-MachineBwCommand -Arguments @('get', 'item', [string]$reference.itemId) | ConvertFrom-Json
    $field = @(@(Get-MachineJsonProperty $item 'fields') | Where-Object { $_ -and $_.name -ceq $reference.fieldName })
    if ($field.Count -ne 1 -or $field[0].type -ne 1 -or [string]::IsNullOrEmpty($field[0].value)) {
        throw 'The expected hidden firmware credential field is missing or ambiguous.'
    }
    try { return (ConvertTo-MachineSecureString -Value $field[0].value) } finally { $item = $null; $field = $null }
}

function Sync-MachineBwVault {
    <#
    .SYNOPSIS
    Synchronizes the Bitwarden vault without exporting it or populating machine environment variables.
    .EXAMPLE
    Sync-MachineBwVault
    #>
    [CmdletBinding()]
    param()
    $null = Invoke-MachineBwCommand -Arguments @('sync')
    [pscustomobject]@{ Synced = $true; VerifiedUtc = [DateTime]::UtcNow }
}

function Get-MachineLoginFromVault {
    # Fetches a Bitwarden login item and returns its password as SecureString after checking type and username.
    param([Parameter(Mandatory)][string]$ItemId, [Parameter(Mandatory)][string]$ExpectedUserName, [Parameter(Mandatory)][string]$Kind)
    $item = Invoke-MachineBwCommand -Arguments @('get', 'item', $ItemId) | ConvertFrom-Json
    try {
        $login = Get-MachineJsonProperty $item 'login'
        $vaultUser = [string](Get-MachineJsonProperty $login 'username')
        $vaultSecret = [string](Get-MachineJsonProperty $login 'password')
        if ((Get-MachineJsonProperty $item 'type') -ne 1 -or $vaultUser -cne $ExpectedUserName -or [string]::IsNullOrEmpty($vaultSecret)) {
            throw "The expected $Kind credential is missing or mismatched."
        }
        return (ConvertTo-MachineSecureString -Value $vaultSecret)
    } finally { $item = $null; $login = $null; $vaultSecret = $null }
}

function Get-MachineOsCredential {
    <#
    .SYNOPSIS
    Gets an OS login reference from os-credentials.json, or the credential itself from Bitwarden.
    .EXAMPLE
    Get-MachineOsCredential minisforum-ms01
    .EXAMPLE
    $credential = Get-MachineOsCredential minisforum-ms01 -AsCredential
    #>
    [CmdletBinding()]
    param([Parameter(Position = 0)][string]$Machine = 'minisforum-ms01', [switch]$AsCredential)
    $manifest = Get-MachineCredentialManifest -FileName 'os-credentials.json'
    $property = $manifest.PSObject.Properties[$Machine]
    if ($null -eq $property) { throw 'No OS credential reference exists for that machine.' }
    $reference = $property.Value
    if (-not $AsCredential) {
        return [pscustomobject]@{ Machine = $Machine; ItemId = $reference.itemId; Name = $reference.name
            Username = $reference.username; Status = $reference.status
        }
    }
    $secure = Get-MachineLoginFromVault -ItemId ([string]$reference.itemId) -ExpectedUserName ([string]$reference.username) -Kind 'OS login'
    return [pscredential]::new([string]$reference.username, $secure)
}

#endregion

#region RDP credential references

function Resolve-MachineRdpProfile {
    <#
    Turns one rdp-credentials.json entry into the vault reference the diagnostics use. Stored TERMSRV/* targets,
    connection addresses and .rdp files are not modelled here: headscale-ops (fleet/fleet-access/README.md) owns them.
    #>
    param([Parameter(Mandatory)][string]$Name, $Manifest)
    if ($null -eq $Manifest) { $Manifest = Get-MachineCredentialManifest -FileName 'rdp-credentials.json' }
    $property = $Manifest.PSObject.Properties[$Name]
    if ($null -eq $property) { throw "No remote desktop credential reference exists for '$Name'." }
    $entry = $property.Value
    $username = [string](Get-MachineJsonProperty $entry 'username')
    $rdpUserName = [string](Get-MachineJsonProperty $entry 'rdpUserName')
    if (-not $rdpUserName) { $rdpUserName = $username }
    [pscustomobject]@{
        Profile     = $Name
        ItemId      = [string](Get-MachineJsonProperty $entry 'itemId')
        ItemName    = [string](Get-MachineJsonProperty $entry 'name')
        Username    = $username
        RdpUserName = $rdpUserName
        Host        = [string](Get-MachineJsonProperty $entry 'host')
        SshAlias    = [string](Get-MachineJsonProperty $entry 'sshAlias')
        Status      = [string](Get-MachineJsonProperty $entry 'status')
    }
}

function Get-MachineRdpCredential {
    <#
    .SYNOPSIS
    Gets a remote desktop credential reference, or the credential itself from Bitwarden.
    .DESCRIPTION
    The Bitwarden login username must equal the manifest 'username' exactly. The returned PSCredential uses
    'rdpUserName' when set (for example MicrosoftAccount\<msa-email> while the vault holds the bare e-mail).
    It reads only; storing TERMSRV/* credentials is headscale-ops' Set-FleetRdpClient.ps1.
    .EXAMPLE
    Get-MachineRdpCredential dtm-work
    .EXAMPLE
    $credential = Get-MachineRdpCredential dtm-work-msa -AsCredential
    #>
    [CmdletBinding()]
    param([Parameter(Position = 0)][Alias('Machine')][string]$Profile = 'minisforum-ms01', [switch]$AsCredential)
    $resolved = Resolve-MachineRdpProfile -Name $Profile
    if (-not $AsCredential) {
        return [pscustomobject]@{ Machine = $Profile; ItemId = $resolved.ItemId; Name = $resolved.ItemName
            Username = $resolved.Username; RdpUserName = $resolved.RdpUserName; Host = $resolved.Host
            SshAlias = $resolved.SshAlias; Status = $resolved.Status
        }
    }
    if (-not $resolved.ItemId) { throw "Profile '$Profile' has no Bitwarden itemId." }
    $secure = Get-MachineLoginFromVault -ItemId $resolved.ItemId -ExpectedUserName $resolved.Username -Kind 'remote desktop'
    return [pscredential]::new($resolved.RdpUserName, $secure)
}

#endregion

#region Remote checks over SSH

function ConvertTo-MachineRdpSanitizedText {
    # Replaces e-mail addresses (MSA sign-in names) with <msa>. Also shipped to the remote trace collector.
    # Any run around an @ is replaced, because RCM 1149 truncates the name ("<name>@<domain>." with no TLD).
    param([AllowNull()][AllowEmptyString()][string]$Text)
    if ([string]::IsNullOrEmpty($Text)) { return $Text }
    return ($Text -replace '[A-Za-z0-9._%+-]*@[A-Za-z0-9.-]*', '<msa>')
}

function Invoke-MachineRdpRemoteScript {
    <#
    Runs a read-only or ShouldProcess-gated script on a Windows host through
    ssh -o BatchMode=yes <alias> "powershell -NoProfile -EncodedCommand <base64 UTF-16LE>".
    The script is gzip-compressed inside a small bootstrap so it fits cmd.exe's command-line limit. CLIXML progress
    records are filtered and the last JSON line is returned.
    #>
    param([Parameter(Mandatory)][string]$SshAlias, [Parameter(Mandatory)][string]$Script)
    $body = ($Script -split "\r?\n" | ForEach-Object { $_.Trim() } | Where-Object { $_ -and -not $_.StartsWith('#') }) -join "`n"
    $raw = [Text.Encoding]::UTF8.GetBytes($body)
    $memory = [IO.MemoryStream]::new()
    $gzip = [IO.Compression.GZipStream]::new($memory, [IO.Compression.CompressionMode]::Compress)
    $gzip.Write($raw, 0, $raw.Length)
    $gzip.Dispose()
    $payload = [Convert]::ToBase64String($memory.ToArray())
    $bootstrap = "`$ProgressPreference='SilentlyContinue';`$m=New-Object IO.MemoryStream(,[Convert]::FromBase64String('$payload'));" +
    "`$z=New-Object IO.Compression.GZipStream(`$m,[IO.Compression.CompressionMode]::Decompress);" +
    "`$t=(New-Object IO.StreamReader(`$z,[Text.Encoding]::UTF8)).ReadToEnd();& ([scriptblock]::Create(`$t))"
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($bootstrap))
    $command = "powershell -NoProfile -NonInteractive -EncodedCommand $encoded"
    if ($command.Length -gt $script:MaxRemoteCommandLength) {
        throw "The remote script encodes to $($command.Length) characters, over the $script:MaxRemoteCommandLength-character command-line limit."
    }
    $output = @(& ssh -o BatchMode=yes -o ConnectTimeout=15 $SshAlias $command 2>&1)
    $exitCode = $LASTEXITCODE
    $lines = @($output | ForEach-Object { [string]$_ } | Where-Object { $_ -and $_ -notmatch '^#< CLIXML' -and $_ -notmatch '^\s*<Objs ' })
    if ($exitCode -ne 0) {
        $detail = ConvertTo-MachineRdpSanitizedText (($lines | Select-Object -First 3) -join ' | ')
        throw "ssh $SshAlias failed with exit code ${exitCode}: $detail"
    }
    $json = $lines | Where-Object { $_ -match '^\s*[\[{]' } | Select-Object -Last 1
    if (-not $json) { throw "ssh $SshAlias returned no JSON result." }
    return $json
}

function Get-MachineRdpReadinessVerdict {
    # Pure: turns the readiness probe's JSON object into one verdict per check. Now is injectable for the cert check.
    param([Parameter(Mandatory)]$Probe, [string]$SshAlias, [datetime]$Now = (Get-Date))
    $checks = [Collections.Generic.List[object]]::new()
    $add = { param($Check, $Verdict, $Detail) $checks.Add([pscustomobject]@{ Check = $Check; Verdict = $Verdict; Detail = $Detail }) }
    $value = { param($Name) Get-MachineJsonProperty $Probe $Name }

    if (& $value 'RdpEnabled') { & $add 'RdpEnabled' 'Pass' 'fDenyTSConnections is 0.' }
    else { & $add 'RdpEnabled' 'Fail' 'Remote Desktop is disabled (fDenyTSConnections is not 0).' }

    $rules = [int](& $value 'FirewallInboundEnabled')
    if ($rules -gt 0) { & $add 'FirewallInbound' 'Pass' "$rules inbound Remote Desktop rule(s) enabled." }
    else { & $add 'FirewallInbound' 'Fail' 'No inbound Remote Desktop firewall rule is enabled.' }

    if (& $value 'NlaEnabled') { & $add 'Nla' 'Pass' "NLA required ($(& $value 'NlaSource'))." }
    else { & $add 'Nla' 'Fail' 'NLA is off; saved credentials and Restricted Admin both need CredSSP.' }

    $source = [string](& $value 'DavidSource')
    $isMsa = $source -eq 'MicrosoftAccount'
    switch ($source) {
        'MicrosoftAccount' { & $add 'DavidMsaLinked' 'Pass' 'david is MSA-linked; the MSA profile needs Restricted Admin.' }
        'absent' { & $add 'DavidMsaLinked' 'Fail' 'No local david account.' }
        default { & $add 'DavidMsaLinked' 'Warn' "david is a $source account; plain RDP with its local password applies, not the MSA profile." }
    }

    if ((& $value 'DavidInRemoteDesktopUsers') -or (& $value 'DavidInAdministrators')) {
        & $add 'DavidRemoteAccess' 'Pass' 'david is in Remote Desktop Users or Administrators.'
    } else { & $add 'DavidRemoteAccess' 'Fail' 'david is in neither Remote Desktop Users nor Administrators.' }

    if (-not (& $value 'FleetRdpPresent')) {
        & $add 'FleetRdpAccount' 'Pass' 'No local fleet-rdp account; the MSA path applies (no new local accounts are created).'
    } elseif (-not (& $value 'FleetRdpEnabled')) {
        & $add 'FleetRdpAccount' 'Fail' 'fleet-rdp exists but is disabled.'
    } elseif (-not ((& $value 'FleetRdpInRemoteDesktopUsers') -or (& $value 'FleetRdpInAdministrators'))) {
        & $add 'FleetRdpAccount' 'Fail' 'fleet-rdp is in neither Remote Desktop Users nor Administrators.'
    } else { & $add 'FleetRdpAccount' 'Pass' "fleet-rdp is enabled (password set $(& $value 'FleetRdpPasswordSet'))." }

    $restricted = [string](& $value 'DisableRestrictedAdmin')
    if ($restricted -eq '0') { & $add 'RestrictedAdmin' 'Pass' 'DisableRestrictedAdmin is 0.' }
    elseif (-not $isMsa) { & $add 'RestrictedAdmin' 'Pass' "DisableRestrictedAdmin is $restricted; not needed without an MSA-linked david." }
    else { & $add 'RestrictedAdmin' 'Warn' "DisableRestrictedAdmin is $restricted; the MSA profile ends at Winlogon result 1326 until Set-MachineRdpRestrictedAdmin -Enable (owner approval)." }

    $expiresValue = & $value 'CertExpires'
    if (-not $expiresValue) { & $add 'CertExpiry' 'Warn' 'No certificate in the Remote Desktop store.' }
    else {
        $expiresDate = if ($expiresValue -is [datetime]) { $expiresValue.Date } else { [datetime]::ParseExact([string]$expiresValue, 'yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture) }
        $expires = $expiresDate.ToString('yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture)
        $days = [int][math]::Floor(($expiresDate - $Now.Date).TotalDays)
        if ($days -lt 0) { & $add 'CertExpiry' 'Fail' "Certificate expired on $expires." }
        elseif ($days -le 30) { & $add 'CertExpiry' 'Warn' "Certificate expires in $days day(s) ($expires)." }
        else { & $add 'CertExpiry' 'Pass' "Certificate expires in $days days ($expires)." }
    }

    $occupied = & $value 'ConsoleOccupied'
    if ($null -eq $Probe.PSObject.Properties['ConsoleOccupied']) {
        $legacyUser = & $value 'ConsoleUser'
        if ($legacyUser -is [string]) { $occupied = -not [string]::IsNullOrWhiteSpace($legacyUser) }
    }
    if ($occupied -isnot [bool]) {
        $occupied = $null
        & $add 'ConsoleUser' 'Warn' 'Console occupancy is unknown. Confirm before connecting.'
    } elseif ($occupied) {
        & $add 'ConsoleUser' 'Warn' 'The console is occupied. A new session may lock or disconnect it. Ask before connecting.'
    } else {
        & $add 'ConsoleUser' 'Pass' 'Nobody is signed in at the console.'
    }

    $safeProbe = [ordered]@{}
    foreach ($name in @(
            'Host', 'Edition', 'Build', 'RdpEnabled', 'Port', 'NlaEnabled', 'NlaSource', 'SecurityLayer',
            'FirewallInboundEnabled', 'DavidSource', 'DavidInRemoteDesktopUsers', 'DavidInAdministrators',
            'FleetRdpPresent', 'FleetRdpEnabled', 'FleetRdpPasswordSet', 'FleetRdpInRemoteDesktopUsers',
            'FleetRdpInAdministrators', 'DisableRestrictedAdmin', 'PasswordLessBuildVersion', 'ClipboardDisabled', 'CertExpires'
        )) {
        $property = $Probe.PSObject.Properties[$name]
        if ($null -ne $property) { $safeProbe[$name] = $property.Value }
    }
    $safeProbe.ConsoleOccupied = $occupied

    $overall = if (@($checks | Where-Object Verdict -eq 'Fail').Count) { 'Fail' } elseif (@($checks | Where-Object Verdict -eq 'Warn').Count) { 'Warn' } else { 'Pass' }
    [pscustomobject]@{
        SshAlias = $SshAlias
        Host     = [string](& $value 'Host')
        Overall  = $overall
        Checks   = $checks.ToArray()
        Probe    = [pscustomobject]$safeProbe
    }
}

function Test-MachineRdpReadiness {
    <#
    .SYNOPSIS
    Read-only Remote Desktop readiness check of one Windows host over SSH.
    .DESCRIPTION
    Runs RdpReadinessProbe.ps1 on the host and returns pass/warn/fail verdicts for RDP enabled, inbound firewall
    rules, NLA, an MSA-linked david, david's RDP rights, the fleet-rdp account, DisableRestrictedAdmin, certificate
    expiry and console occupancy. It changes nothing on the host.
    .EXAMPLE
    Test-MachineRdpReadiness -SshAlias dtm-work-ts
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory, Position = 0)][ValidatePattern('^[A-Za-z0-9][A-Za-z0-9._-]*$')][string]$SshAlias)
    $probeScript = Get-Content -LiteralPath (Join-Path $script:MachineToolRoot 'RdpReadinessProbe.ps1') -Raw -ErrorAction Stop
    $probe = Invoke-MachineRdpRemoteScript -SshAlias $SshAlias -Script $probeScript | ConvertFrom-Json
    Get-MachineRdpReadinessVerdict -Probe $probe -SshAlias $SshAlias
}

function Invoke-MachineSmbLogonProbe {
    <#
    The only network-logon call site; tests mock it. Attempts an NTLM network logon by mapping \\<host>\IPC$
    without persistence, then removes the mapping. Returns Accepted, Rejected, Unreachable or Error; never throws.
    An existing mapping to the same path is left alone and reported as Error, so a user's session is not disturbed.
    #>
    param([Parameter(Mandatory)][string]$ComputerName, [Parameter(Mandatory)][pscredential]$Credential)
    $tcp = [Net.Sockets.TcpClient]::new()
    try {
        if (-not $tcp.ConnectAsync($ComputerName, 445).Wait(3000)) { return [pscustomobject]@{ Outcome = 'Unreachable'; Detail = 'TCP 445 did not answer within 3 s.' } }
    } catch { return [pscustomobject]@{ Outcome = 'Unreachable'; Detail = 'TCP 445 connection failed.' } } finally { $tcp.Dispose() }
    $path = "\\$ComputerName\IPC`$"
    if (Get-SmbMapping -RemotePath $path -ErrorAction SilentlyContinue) {
        return [pscustomobject]@{ Outcome = 'Error'; Detail = "An existing mapping to $path was left untouched; no test was run." }
    }
    try {
        # New-SmbMapping takes the password as a string; it stays in this process and is not logged.
        $null = New-SmbMapping -RemotePath $path -UserName $Credential.UserName -Password $Credential.GetNetworkCredential().Password -Persistent $false -ErrorAction Stop
        Remove-SmbMapping -RemotePath $path -Force -UpdateProfile -ErrorAction SilentlyContinue
        return [pscustomobject]@{ Outcome = 'Accepted'; Detail = 'Network logon accepted.' }
    } catch {
        Remove-SmbMapping -RemotePath $path -Force -ErrorAction SilentlyContinue
        $message = ConvertTo-MachineRdpSanitizedText ($_.Exception.Message -replace '\s+', ' ')
        $outcome = if ($message -match 'password is incorrect|logon failure|1326') { 'Rejected' } else { 'Error' }
        return [pscustomobject]@{ Outcome = $outcome; Detail = $message }
    }
}

function Get-MachineMsaVerifierVerdict {
    # Pure: combines the negative control (wrong password) and the real attempt into one verdict.
    param([Parameter(Mandatory)]$Control, [Parameter(Mandatory)]$Attempt)
    if ($Control.Outcome -eq 'Unreachable' -or $Attempt.Outcome -eq 'Unreachable') { return 'Unreachable' }
    if ($Control.Outcome -ne 'Rejected') { return 'Inconclusive' }
    switch ($Attempt.Outcome) {
        'Accepted' { return 'Present' }
        'Rejected' { return 'Absent' }
        default { return 'Inconclusive' }
    }
}

function Test-MachineMsaCachedVerifier {
    <#
    .SYNOPSIS
    Tests whether a host still holds a cached verifier for an MSA profile's account, by an NTLM network logon.
    .DESCRIPTION
    MSA Remote Desktop into the david profile, with or without Restricted Admin, needs NLA to accept the vault
    password, and NLA checks it against the host's cached MSA verifier. This maps \\<host>\IPC$ (not persistent)
    as the profile's rdpUserName, once with a deliberately wrong password as a negative control and once with the
    Bitwarden password, then removes the mapping. Present: the control was rejected and the real password accepted.
    Absent: both rejected. Inconclusive: the control was not rejected or the attempt errored. Unreachable: TCP 445
    did not answer. It changes no host configuration; each run adds one failed logon (the control) to the host's
    Security log, which counts toward any account lockout threshold: dtm-super-nuc locks the account after 10 failures
    in 10 minutes (headscale-ops fleet/fleet-access/README.md), so never run it in a loop. See docs/windows-fleet-rdp.md.
    .EXAMPLE
    Test-MachineMsaCachedVerifier -Profile dtm-work-msa
    .EXAMPLE
    Test-MachineMsaCachedVerifier -Profile dtm-work-msa -ComputerName dtm-super-nuc, dtm-p1gen9
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory, Position = 0)][Alias('Machine')][string]$Profile,
        # Hosts to test with this profile's account; defaults to the profile's host.
        [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9.-]*$')][string[]]$ComputerName
    )
    $resolved = Resolve-MachineRdpProfile -Name $Profile
    if (-not $ComputerName) {
        if (-not $resolved.Host) { throw "Profile '$Profile' has no host; pass -ComputerName." }
        $ComputerName = @($resolved.Host)
    }
    $credential = Get-MachineRdpCredential -Profile $Profile -AsCredential
    $wrong = $credential.Password.Copy()
    $wrong.AppendChar('x')
    $wrong.MakeReadOnly()
    $control = [pscredential]::new($credential.UserName, $wrong)
    try {
        foreach ($computer in $ComputerName) {
            $controlResult = Invoke-MachineSmbLogonProbe -ComputerName $computer -Credential $control
            $attempt = if ($controlResult.Outcome -eq 'Rejected') { Invoke-MachineSmbLogonProbe -ComputerName $computer -Credential $credential } else { $controlResult }
            [pscustomobject]@{
                ComputerName    = $computer
                Profile         = $Profile
                Verifier        = Get-MachineMsaVerifierVerdict -Control $controlResult -Attempt $attempt
                NegativeControl = $controlResult.Outcome
                Attempt         = $attempt.Outcome
                Detail          = $attempt.Detail
            }
        }
    } finally { $credential = $null; $control = $null; $wrong.Dispose() }
}

function Invoke-MachineRdpNlaProbe {
    <#
    The only CredSSP call site; tests mock it. Loads RdpNlaProbe.cs once (PowerShell 7: .NET NegotiateAuthentication)
    and runs RDP negotiation, TLS and CredSSP up to the server's answer to NTLM AUTHENTICATE, then disconnects without
    sending TSCredentials, so no session is created. Returns Accepted, Rejected, Refused, Unreachable or Error; never
    throws for network or protocol failures.
    #>
    param(
        [Parameter(Mandatory)][string]$ComputerName,
        [Parameter(Mandatory)][pscredential]$Credential,
        [switch]$RestrictedAdmin,
        [int]$Port = 3389,
        [int]$TimeoutSeconds = 15,
        [string]$CertSha256
    )
    if ($PSVersionTable.PSVersion.Major -lt 7) { throw 'Test-MachineRdpNla needs PowerShell 7 (.NET NegotiateAuthentication).' }
    if (-not ('PcaiMachine.RdpNla' -as [type])) {
        Add-Type -Path (Join-Path $script:MachineToolRoot 'RdpNlaProbe.cs') -ErrorAction Stop
    }
    $domain = ''
    $user = $Credential.UserName
    if ($user -match '^(?<domain>[^\\]+)\\(?<user>.+)$') { $domain = $Matches.domain; $user = $Matches.user }
    $r = [PcaiMachine.RdpNla]::Probe($ComputerName, $Port, $user, $domain, $Credential.Password, [bool]$RestrictedAdmin,
        $TimeoutSeconds * 1000, $CertSha256)
    [pscustomobject]@{
        Outcome                  = $r.Outcome
        Stage                    = $r.Stage
        RestrictedAdminSupported = $r.RestrictedAdminSupported
        CertSha256               = $r.CertSha256
        ServerStatus             = if ($null -ne $r.ServerErrorCode) { [PcaiMachine.RdpNla]::StatusName($r.ServerErrorCode) } else { $null }
        Detail                   = ConvertTo-MachineRdpSanitizedText $r.Detail
    }
}

function Get-MachineRdpNlaVerdict {
    # Pure: combines the wrong-password control and the real attempt into one verdict.
    param([Parameter(Mandatory)]$Control, $Attempt)
    if ($Control.Outcome -eq 'Unreachable' -or ($Attempt -and $Attempt.Outcome -eq 'Unreachable')) { return 'Unreachable' }
    if ($Control.Outcome -eq 'Refused' -or ($Attempt -and $Attempt.Outcome -eq 'Refused')) { return 'Refused' }
    if ($Control.Outcome -ne 'Rejected' -or -not $Attempt) { return 'Inconclusive' }
    switch ($Attempt.Outcome) {
        'Accepted' { return 'Accepted' }
        'Rejected' { return 'Rejected' }
        default { return 'Inconclusive' }
    }
}

function Test-MachineRdpNla {
    <#
    .SYNOPSIS
    Tests that a host's Remote Desktop NLA accepts a profile's credential, plain and with Restricted Admin, without
    creating a session.
    .DESCRIPTION
    For each host it runs RDP negotiation, TLS and CredSSP (RdpNlaProbe.cs) once with a deliberately wrong password,
    which must be rejected, then once per mode with the Bitwarden password. Each run stops after the server proves the
    TLS key binding and never sends the credentials themselves, so the host logs only a network logon (no RCM 1149, no
    session) and an existing session of the same user is left alone. FreeRDP +auth-only is not used: at 3.33.1 it runs
    the connection sequence up to activation, which signs in and can take over that session.
    The real attempts are pinned to the certificate the control saw unless -CertSha256 is given. Verdicts: Accepted,
    Rejected, Refused (the host would not start NLA, or does not advertise Restricted Admin; no credential was sent),
    Inconclusive (the control was not rejected, was rejected because the account is locked or disabled, or saw no
    certificate to pin; or the attempt errored, including a timeout or reset with no answer) and Unreachable. Each run adds one failed logon
    (the control) to the host's Security log; see the lockout note in docs/windows-fleet-rdp.md. Needs PowerShell 7.
    Plain acceptance proves NLA only: a passwordless MSA still fails Winlogon without Restricted Admin (result 1326).
    .EXAMPLE
    Test-MachineRdpNla -Profile dtm-work-msa
    .EXAMPLE
    Test-MachineRdpNla -Profile dtm-work-msa -Mode RestrictedAdmin -CertSha256 BFDC...
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory, Position = 0)][Alias('Machine')][string]$Profile,
        # Hosts to test with this profile's account; defaults to the profile's host.
        [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9.-]*$')][string[]]$ComputerName,
        [ValidateSet('Plain', 'RestrictedAdmin')][string[]]$Mode = @('Plain', 'RestrictedAdmin'),
        [ValidatePattern('^([0-9A-Fa-f]{64}|([0-9A-Fa-f]{2}:){31}[0-9A-Fa-f]{2})$')][string]$CertSha256,
        [ValidateRange(1, 65535)][int]$Port = 3389,
        [ValidateRange(1, 120)][int]$TimeoutSeconds = 15
    )
    $resolved = Resolve-MachineRdpProfile -Name $Profile
    if (-not $ComputerName) {
        if (-not $resolved.Host) { throw "Profile '$Profile' has no host; pass -ComputerName." }
        $ComputerName = @($resolved.Host)
    }
    $Mode = @($Mode | Select-Object -Unique)
    $credential = Get-MachineRdpCredential -Profile $Profile -AsCredential
    $wrong = $credential.Password.Copy()
    $wrong.AppendChar('x')
    $wrong.MakeReadOnly()
    $control = [pscredential]::new($credential.UserName, $wrong)
    try {
        foreach ($computer in $ComputerName) {
            $common = @{ ComputerName = $computer; Port = $Port; TimeoutSeconds = $TimeoutSeconds }
            $controlMode = if ($Mode -contains 'Plain') { 'Plain' } else { 'RestrictedAdmin' }
            $controlResult = Invoke-MachineRdpNlaProbe @common -Credential $control -RestrictedAdmin:($controlMode -eq 'RestrictedAdmin') -CertSha256 $CertSha256
            $pin = if ($CertSha256) { $CertSha256 } else { $controlResult.CertSha256 }
            # The vault password goes out only after a wrong-password rejection that says nothing about the account
            # itself (a locked or disabled account rejects every password), and only to a pinned certificate.
            $sendReal = $controlResult.Outcome -eq 'Rejected' -and -not [string]::IsNullOrWhiteSpace($pin) -and
                $controlResult.ServerStatus -notin @('STATUS_ACCOUNT_LOCKED_OUT', 'STATUS_ACCOUNT_DISABLED')
            foreach ($m in $Mode) {
                $attempt = $null
                if ($sendReal) {
                    $attempt = Invoke-MachineRdpNlaProbe @common -Credential $credential -RestrictedAdmin:($m -eq 'RestrictedAdmin') -CertSha256 $pin
                }
                $shown = if ($attempt) { $attempt } else { $controlResult }
                [pscustomobject]@{
                    ComputerName             = $computer
                    Profile                  = $Profile
                    Mode                     = $m
                    Verdict                  = Get-MachineRdpNlaVerdict -Control $controlResult -Attempt $attempt
                    NegativeControl          = $controlResult.Outcome
                    Attempt                  = if ($attempt) { $attempt.Outcome } else { 'NotRun' }
                    RestrictedAdminSupported = $shown.RestrictedAdminSupported
                    CertSha256               = $shown.CertSha256
                    ServerStatus             = $shown.ServerStatus
                    Detail                   = $shown.Detail
                }
            }
        }
    } finally { $credential.Password.Dispose(); $credential = $null; $control = $null; $wrong.Dispose() }
}

function Set-MachineRdpRestrictedAdmin {
    <#
    .SYNOPSIS
    Enables or disables Restricted Admin mode on a Windows host over SSH.
    .DESCRIPTION
    -Enable sets HKLM\SYSTEM\CurrentControlSet\Control\Lsa\DisableRestrictedAdmin = 0 (DWORD); -Disable removes
    the value, which is the Windows default (disabled). The output records the previous and current value.
    Restricted Admin allows pass-the-hash RDP for administrators: get owner approval first (see
    docs/windows-fleet-rdp.md#trade-offs). The SSH account must be an elevated administrator on the host.
    .EXAMPLE
    Set-MachineRdpRestrictedAdmin -SshAlias dtm-super-nuc -Enable -WhatIf
    #>
    [CmdletBinding(SupportsShouldProcess, ConfirmImpact = 'High')]
    param(
        [Parameter(Mandatory, Position = 0)][ValidatePattern('^[A-Za-z0-9][A-Za-z0-9._-]*$')][string]$SshAlias,
        [Parameter(Mandatory, ParameterSetName = 'Enable')][switch]$Enable,
        [Parameter(Mandatory, ParameterSetName = 'Disable')][switch]$Disable
    )
    $action = if ($Enable) { 'Set DisableRestrictedAdmin = 0 (enable Restricted Admin)' } else { 'Remove DisableRestrictedAdmin (Windows default: disabled)' }
    if (-not $PSCmdlet.ShouldProcess($SshAlias, $action)) { return }
    $enableLiteral = if ($Enable) { '$true' } else { '$false' }
    $remote = @"
`$k = 'HKLM:\SYSTEM\CurrentControlSet\Control\Lsa'; `$n = 'DisableRestrictedAdmin'
`$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not `$admin) { [pscustomobject]@{ Host = `$env:COMPUTERNAME; Error = 'not elevated' } | ConvertTo-Json -Compress; return }
`$p = (Get-ItemProperty `$k).PSObject.Properties[`$n]; `$prev = 'absent'; if (`$p) { `$prev = [string]`$p.Value }
if ($enableLiteral) { New-ItemProperty -Path `$k -Name `$n -PropertyType DWord -Value 0 -Force | Out-Null } else { Remove-ItemProperty -Path `$k -Name `$n -ErrorAction SilentlyContinue }
`$c = (Get-ItemProperty `$k).PSObject.Properties[`$n]; `$cur = 'absent'; if (`$c) { `$cur = [string]`$c.Value }
[pscustomobject]@{ Host = `$env:COMPUTERNAME; Previous = `$prev; Current = `$cur } | ConvertTo-Json -Compress
"@
    $result = Invoke-MachineRdpRemoteScript -SshAlias $SshAlias -Script $remote | ConvertFrom-Json
    if (Get-MachineJsonProperty $result 'Error') { throw "Set-MachineRdpRestrictedAdmin on ${SshAlias}: $($result.Error)." }
    [pscustomobject]@{ SshAlias = $SshAlias; Host = $result.Host; Action = $(if ($Enable) { 'Enable' } else { 'Disable' }); Previous = $result.Previous; Current = $result.Current }
}

function ConvertTo-MachineRdpTraceRecord {
    # Keeps only the whitelisted fields of one logon-related event. Runs on the remote host (Windows PowerShell 5.1),
    # so the LiveId SOAP body, the user CID and source addresses never leave it. Returns $null for events to skip.
    param([string]$Log, [int]$Id, [datetime]$TimeCreated, [hashtable]$Data)
    $get = { param($Name) if ($Data.ContainsKey($Name)) { [string]$Data[$Name] } else { $null } }
    $hex = { param($Raw) if ($Raw -match '^\d+$') { '0x{0:x8}' -f [uint32]$Raw } elseif ($Raw) { $Raw.ToLowerInvariant() } else { $null } }
    $source = 'Other'
    if ($Log -like '*RemoteConnectionManager*') { $source = 'RCM' }
    elseif ($Log -like '*Winlogon*') { $source = 'Winlogon' }
    elseif ($Log -like '*LiveId*') { $source = 'LiveId' }
    elseif ($Log -like '*LocalSessionManager*') { $source = 'LSM' }
    elseif ($Log -eq 'Security') { $source = 'Security' }
    $r = [ordered]@{ Time = $TimeCreated.ToUniversalTime().ToString('o'); Source = $source; Id = $Id }
    switch ("$source/$Id") {
        'RCM/261' { $r.Listener = & $get 'listenerName' }
        'RCM/1149' { $r.User = & $get 'Param1'; $r.Domain = & $get 'Param2' }
        'Winlogon/1' { }
        'Winlogon/2' { $r.Result = & $get 'Win32Status' }
        'LiveId/6113' { $r.Function = & $get 'FunctionName'; $r.Code = & $hex (& $get 'ErrorCode') }
        'LiveId/6114' { $r.RequestType = & $get 'RequestType'; $r.Code = & $hex (& $get 'ErrorCode') }
        'LiveId/6116' {
            $soap = [string](& $get 'Value')
            $r.Code = $null; $r.Text = $null; $r.ReqStatus = $null
            if ($soap -match '<psf:code>\s*([^<]*?)\s*</psf:code>') { $r.Code = & $hex $Matches[1] }
            if ($soap -match '<psf:text>\s*([^<]*?)\s*</psf:text>') { $r.Text = $Matches[1] }
            if ($soap -match '<(?:psf:)?reqstatus>\s*([^<]*?)\s*</(?:psf:)?reqstatus>') { $r.ReqStatus = & $hex $Matches[1] }
            if (-not ($r.Code -or $r.Text -or $r.ReqStatus)) { return $null }
        }
        { $_ -in 'LSM/21', 'LSM/22', 'LSM/24' } { $r.User = & $get 'User'; $r.Session = & $get 'SessionID' }
        'LSM/40' { $r.Session = & $get 'Session'; $r.Reason = & $get 'Reason' }
        { $_ -in 'Security/4624', 'Security/4625' } {
            $user = & $get 'TargetUserName'
            $logonType = & $get 'LogonType'
            # Machine accounts and the per-session font-driver and window-manager logons are not user attempts.
            if (-not $user -or $user.EndsWith('$') -or (& $get 'TargetDomainName') -in 'Font Driver Host', 'Window Manager', 'NT AUTHORITY') { return $null }
            if ($Id -eq 4624 -and $logonType -notin '2', '7', '10', '11') { return $null }
            $r.User = $user; $r.Domain = & $get 'TargetDomainName'; $r.LogonType = $logonType
            if ($Id -eq 4624) { $r.RestrictedAdminMode = & $get 'RestrictedAdminMode' }
            else { $r.Status = & $hex (& $get 'Status'); $r.SubStatus = & $hex (& $get 'SubStatus') }
        }
        default { return $null }
    }
    foreach ($key in @($r.Keys)) { if ($r[$key] -is [string]) { $r[$key] = ConvertTo-MachineRdpSanitizedText $r[$key] } }
    return [pscustomobject]$r
}

function ConvertTo-MachineUtcTime {
    # ConvertFrom-Json in PowerShell 7 already turns ISO 8601 strings into DateTime; Windows PowerShell does not.
    param($Value)
    if ($Value -is [DateTimeOffset]) { return $Value.UtcDateTime }
    if ($Value -is [datetime]) { return $Value.ToUniversalTime() }
    return [datetime]::Parse([string]$Value, [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::RoundtripKind).ToUniversalTime()
}

function Get-MachineRdpLogonAttempt {
    <#
    Pure: groups trace records into connection attempts (a new attempt starts at each RCM 261 "listener received a
    connection") and classifies each one. Precedence: Success, OnlineRejectedPasswordless, NlaFailed,
    SessionDisconnected, ConnectionProbe, Unclassified. Times are returned as DateTimeOffset in -TimeZone (default:
    this machine's zone); the collector sends UTC. Groups before the first RCM 261 that carry no attempt evidence
    (background LiveId noise, the teardown of an earlier session) are dropped.
    #>
    param(
        [AllowEmptyCollection()][object[]]$Record = @(),
        [TimeZoneInfo]$TimeZone = [TimeZoneInfo]::Local
    )
    $sorted = @($Record | Where-Object { $_ } | Sort-Object { ConvertTo-MachineUtcTime $_.Time })
    $groups = [Collections.Generic.List[object]]::new()
    $current = $null
    foreach ($entry in $sorted) {
        if ($null -eq $current -or ($entry.Source -eq 'RCM' -and $entry.Id -eq 261)) {
            $current = [Collections.Generic.List[object]]::new()
            $groups.Add($current)
        }
        $copy = $entry.PSObject.Copy()
        $utc = [datetime]::SpecifyKind((ConvertTo-MachineUtcTime $entry.Time), [DateTimeKind]::Utc)
        $copy.Time = [TimeZoneInfo]::ConvertTime([DateTimeOffset]::new($utc), $TimeZone)
        $current.Add($copy)
    }
    $field = { param($Entry, $Name) Get-MachineJsonProperty $Entry $Name }
    foreach ($group in $groups) {
        $events = $group.ToArray()
        $liveId = @($events | Where-Object { $_.Source -eq 'LiveId' })
        $liveCodes = @($liveId | ForEach-Object { & $field $_ 'Code' } | Where-Object { $_ } | Select-Object -Unique)
        $liveText = @($liveId | ForEach-Object { ConvertTo-MachineRdpSanitizedText (& $field $_ 'Text') } | Where-Object { $_ } | Select-Object -Unique)
        $winlogon = @($events | Where-Object { $_.Source -eq 'Winlogon' -and $_.Id -eq 2 } | ForEach-Object { [string](& $field $_ 'Result') })
        $nlaOk = @($events | Where-Object { $_.Source -eq 'RCM' -and $_.Id -eq 1149 }).Count -gt 0
        $failures = @($events | Where-Object { $_.Source -eq 'Security' -and $_.Id -eq 4625 })
        $sessionUp = @($events | Where-Object { $_.Source -eq 'LSM' -and $_.Id -in 21, 22 }).Count -gt 0
        $reasons = @($events | Where-Object { $_.Source -eq 'LSM' -and $_.Id -eq 40 } | ForEach-Object { [string](& $field $_ 'Reason') })
        $users = @($events | ForEach-Object { ConvertTo-MachineRdpSanitizedText (& $field $_ 'User') } | Where-Object { $_ -and $_ -ne '-' } | Select-Object -Unique)
        $liveIdPasswordless = @($liveText | Where-Object { $_ -match 'password-less' }).Count -gt 0 -or $liveCodes -contains '0x80043573'
        $succeeded = $winlogon -contains '0' -or $sessionUp
        # NLA accepted the cached verifier (1149), then the interactive logon failed with 1326: for the passwordless
        # MSA this is the online re-check. Recent LiveId logs often hold no 6114/6116 for it, so this alone decides.
        $onlineRejected = $nlaOk -and $winlogon -contains '1326' -and -not $succeeded
        $hasConnection = @($events | Where-Object { $_.Source -eq 'RCM' -and $_.Id -eq 261 }).Count -gt 0
        $hasEvidence = $nlaOk -or $winlogon.Count -or $sessionUp -or $reasons.Count -or $failures.Count -or $users.Count -or $liveIdPasswordless

        $evidence = [Collections.Generic.List[string]]::new()
        if ($nlaOk) { $evidence.Add('NLA succeeded (RCM 1149)') }
        if ($winlogon.Count) { $evidence.Add('Winlogon result ' + ($winlogon -join ',')) }
        if ($liveIdPasswordless) { $evidence.Add('LiveId 0x80043573 password-less account') }
        if ($failures.Count) { $evidence.Add("Security 4625 x$($failures.Count)") }
        if ($sessionUp) { $evidence.Add('session logon (LSM 21/22)') }
        if ($reasons.Count) { $evidence.Add('LSM 40 reason ' + ($reasons -join ',')) }

        # A logon that succeeded stays Success: under Restricted Admin, in-session MSA token requests log 0x80043573
        # and in-session password prompts log 4625 type 2 later in the same group.
        if (($liveIdPasswordless -or $onlineRejected) -and -not $succeeded) {
            $class = 'OnlineRejectedPasswordless'
            $advice = 'NLA accepted the MSA, then the interactive logon was rejected online because the account is passwordless. Connect with Restricted Admin (mstsc /restrictedAdmin) or use the fleet-rdp break-glass account; headscale-ops Set-FleetRdpClient.ps1 owns the stored credentials and .rdp files (fleet/fleet-access/README.md). If the host refuses Restricted Admin, enable it there (Set-MachineRdpRestrictedAdmin -Enable, owner approval).'
        } elseif ($succeeded) {
            $class = 'Success'
            $advice = $null
        } elseif (-not $nlaOk -and $failures.Count) {
            $class = 'NlaFailed'
            $advice = 'NLA rejected the credential: a wrong password, or no cached verifier for this account on the host (fresh host or profile). Run Test-MachineMsaCachedVerifier; where the verifier is absent, use Parsec or AMT KVM at the console, or an existing fleet-rdp profile.'
        } elseif ($reasons.Count) {
            $class = 'SessionDisconnected'
            $advice = if ($reasons -contains '5') { 'Reason 5: another connection replaced this session; Windows client editions allow one remote session.' } else { 'See the LSM 40 reason code.' }
        } elseif (-not $hasEvidence -and $hasConnection) {
            # The client's first connection (capability and certificate negotiation) or a port check: no credentials.
            $class = 'ConnectionProbe'
            $advice = $null
            $evidence.Add('listener connection only (RCM 261)')
        } elseif (-not $hasEvidence) {
            continue
        } else {
            $class = 'Unclassified'
            $advice = $null
        }
        [pscustomobject]@{
            Start             = $events[0].Time
            End               = $events[-1].Time
            Classification    = $class
            Users             = $users
            NlaSucceeded      = $nlaOk
            WinlogonResults   = $winlogon
            LiveIdCodes       = $liveCodes
            LiveIdText        = $liveText
            DisconnectReasons = $reasons
            Evidence          = $evidence -join '; '
            Recommendation    = $advice
            Events            = $events
        }
    }
}

function Get-MachineRdpLogonTrace {
    <#
    .SYNOPSIS
    Read-only trace of recent Remote Desktop logon attempts on a Windows host, classified by cause.
    .DESCRIPTION
    Pulls RemoteConnectionManager 261/1149, Winlogon/Operational 1/2, LiveId/Operational 6113/6114/6116 (only
    psf:code, psf:text and reqstatus), LocalSessionManager 21/22/24/40 and, when readable and not rolled over,
    Security 4624/4625. Each attempt is classified as Success, OnlineRejectedPasswordless, NlaFailed,
    SessionDisconnected, ConnectionProbe or Unclassified, with the events that decided it in Evidence. NLA success
    followed by Winlogon 1326 is OnlineRejectedPasswordless even when the LiveId log holds no matching 6114/6116.
    Start, End and event times are DateTimeOffset values in this machine's time zone; -Since is compared in UTC on
    both ends. Every '@' run in every returned string is replaced with <msa>.
    .EXAMPLE
    Get-MachineRdpLogonTrace -SshAlias dtm-work-ts -Since (Get-Date).AddHours(-2)
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory, Position = 0)][ValidatePattern('^[A-Za-z0-9][A-Za-z0-9._-]*$')][string]$SshAlias,
        [datetime]$Since = (Get-Date).AddHours(-1)
    )
    $sinceText = $Since.ToUniversalTime().ToString('o', [Globalization.CultureInfo]::InvariantCulture)
    $collector = @"
function ConvertTo-MachineRdpSanitizedText {$((Get-Command ConvertTo-MachineRdpSanitizedText).ScriptBlock)}
function ConvertTo-MachineRdpTraceRecord {$((Get-Command ConvertTo-MachineRdpTraceRecord).ScriptBlock)}
`$since = [datetime]::Parse('$sinceText', [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::RoundtripKind).ToLocalTime()
`$specs = @(
@{ Log = 'Microsoft-Windows-TerminalServices-RemoteConnectionManager/Operational'; Ids = @(261, 1149) },
@{ Log = 'Microsoft-Windows-Winlogon/Operational'; Ids = @(1, 2) },
@{ Log = 'Microsoft-Windows-LiveId/Operational'; Ids = @(6113, 6114, 6116) },
@{ Log = 'Microsoft-Windows-TerminalServices-LocalSessionManager/Operational'; Ids = @(21, 22, 24, 40) },
@{ Log = 'Security'; Ids = @(4624, 4625) })
`$records = New-Object System.Collections.ArrayList; `$unavailable = New-Object System.Collections.ArrayList
foreach (`$s in `$specs) {
try { `$events = @(Get-WinEvent -FilterHashtable @{ LogName = `$s.Log; Id = `$s.Ids; StartTime = `$since } -MaxEvents 2000 -ErrorAction Stop) }
catch { if (`$_.FullyQualifiedErrorId -notmatch 'NoMatchingEventsFound') { [void]`$unavailable.Add(`$s.Log) }; continue }
foreach (`$e in `$events) {
`$x = [xml]`$e.ToXml(); `$data = @{}
`$nodes = @(`$x.GetElementsByTagName('Data'))
if (`$nodes.Count) { `$i = 0; foreach (`$d in `$nodes) { `$n = `$d.GetAttribute('Name'); if (-not `$n) { `$n = 'Param' + `$i }; `$data[`$n] = `$d.InnerText; `$i++ } }
else { `$ud = `$x.GetElementsByTagName('UserData'); if (`$ud.Count -and `$ud[0].FirstChild) { foreach (`$c in `$ud[0].FirstChild.ChildNodes) { `$data[`$c.LocalName] = `$c.InnerText } } }
`$rec = ConvertTo-MachineRdpTraceRecord -Log `$s.Log -Id `$e.Id -TimeCreated `$e.TimeCreated -Data `$data
if (`$rec) { [void]`$records.Add(`$rec) } } }
[pscustomobject]@{ Host = `$env:COMPUTERNAME; Unavailable = @(`$unavailable); Records = @(`$records) } | ConvertTo-Json -Depth 4 -Compress
"@
    $trace = Invoke-MachineRdpRemoteScript -SshAlias $SshAlias -Script $collector | ConvertFrom-Json
    $sinceUtc = $Since.ToUniversalTime()
    $records = @(Get-MachineJsonProperty $trace 'Records' | Where-Object { $_ -and (ConvertTo-MachineUtcTime $_.Time) -ge $sinceUtc })
    foreach ($record in $records) {
        foreach ($property in $record.PSObject.Properties) {
            if ($property.Value -is [string]) { $property.Value = ConvertTo-MachineRdpSanitizedText $property.Value }
        }
    }
    $unavailable = @(Get-MachineJsonProperty $trace 'Unavailable' | Where-Object { $_ })
    foreach ($log in $unavailable) { Write-Warning "${SshAlias}: event log '$log' was not readable." }
    Get-MachineRdpLogonAttempt -Record $records
}

#endregion

Export-ModuleMember -Function Get-MachineFirmwareCredential, Get-MachineOsCredential, Get-MachineRdpCredential,
Test-MachineRdpReadiness, Test-MachineMsaCachedVerifier, Test-MachineRdpNla, Set-MachineRdpRestrictedAdmin, Get-MachineRdpLogonTrace, Sync-MachineBwVault
