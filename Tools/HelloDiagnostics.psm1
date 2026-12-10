#Requires -Version 7.0
<#
.SYNOPSIS
Parsing and classification helpers for Windows Hello, passkey (WebAuthn) and
time-sync diagnostics.

.DESCRIPTION
Why this exists: the Hello/passkey failure on dtm-carbon-two (2026-12-10) was
only diagnosable by reading four sources whose formats are easy to misparse:

  * the Passport KSP key list from certutil (leading whitespace on every line,
    and the PIN-backed key is NOT `uvkey-*` on Microsoft-account users);
  * the WinBio ESS-state event 1116, whose message text arrives with its
    "key: value" pairs run together and no separators;
  * HRESULTs such as 0x80098044 that Windows' own event log prints as
    "Unknown HResult" and that overflow Int32/UInt32 conversions in PowerShell;
  * `w32tm /query /status`, whose "never synced" state is easy to miss.

The parsing lives here, side-effect free, so Pester can pin each format with a
literal fixture. The tools Test-HardwareHealth.ps1, Invoke-PasskeyProbe.ps1,
Find-WindowsErrorText.ps1 and Test-TimeSync.ps1 import it. See
docs/windows-hello-passkey-diagnostics.md.
#>

Set-StrictMode -Version Latest

# HRESULTs observed on the fleet's Hello/WebAuthn paths. Only codes that were
# confirmed against a Windows message table or event text are listed; anything
# else goes through Find-WindowsErrorText rather than being guessed at.
$script:KnownHResults = @{
    '0x80098044' = @{ Name = 'WINBIO_E_INVALID_TICKET'; Text = 'The specified ticket is either incorrect or has expired (winbio.dll message table).' }
    '0x8009000B' = @{ Name = 'NTE_BAD_KEY_STATE'; Text = 'Key not valid for use in specified state.' }
    '0x80090016' = @{ Name = 'NTE_BAD_KEYSET'; Text = 'Keyset does not exist.' }
    '0x80090035' = @{ Name = 'NTE_DEVICE_NOT_FOUND'; Text = 'The device that is required by this cryptographic provider is not found on this platform.' }
    '0x8009030D' = @{ Name = 'SEC_E_UNKNOWN_CREDENTIALS'; Text = 'The credentials supplied to the package were not recognized.' }
    '0x8010002E' = @{ Name = 'SCARD_E_NO_READERS_AVAILABLE'; Text = 'Cannot find a smart card reader.' }
    '0x800704C7' = @{ Name = 'HRESULT_FROM_WIN32(ERROR_CANCELLED)'; Text = 'The operation was canceled by the user.' }
    '0x800706FF' = @{ Name = 'HRESULT_FROM_WIN32(RPC_S_CALL_IN_PROGRESS)'; Text = 'A remote procedure call is already in progress for this thread (an earlier WebAuthn transaction is still open).' }
    '0x8007052E' = @{ Name = 'HRESULT_FROM_WIN32(ERROR_LOGON_FAILURE)'; Text = 'The user name or password is incorrect (for a security key: wrong PIN).' }
}

# WINBIO_TYPE_* bit values (winbio_types.h).
$script:WinBioFactorBits = [ordered]@{ Face = 2; Voice = 4; Fingerprint = 8; Iris = 16 }

# Relying parties whose SHA-256 rpIdHash is worth naming in a report. The Passport
# KSP key name carries only the hash, never the RP id itself.
$script:KnownRpIds = @(
    'google.com', 'accounts.google.com', 'microsoft.com', 'login.microsoft.com', 'live.com',
    'github.com', 'bitwarden.com', 'vault.bitwarden.com', 'apple.com', 'amazon.com',
    'webauthn.io', 'passkeys.io', 'dropbox.com', 'linkedin.com', 'x.com'
)

function ConvertTo-HResult {
    <#
    .SYNOPSIS
    Normalises an HRESULT given as hex text, decimal text or a number to a UInt32.
    .DESCRIPTION
    Why: `[uint32]0x80098044` throws in PowerShell, because the hex literal is
    parsed as a NEGATIVE Int32 first. A loop over DLLs that did exactly that
    produced 3,985 identical overflow errors instead of a lookup. This accepts
    '0x80098044', '80098044', '-2146860988', '2148106308' and numeric values of
    any integer type, and returns the same UInt32 for all of them.
    #>
    [CmdletBinding()]
    [OutputType([uint32])]
    param([Parameter(Mandatory, ValueFromPipeline)][object]$Value)
    process {
        if ($Value -is [uint32]) { return $Value }
        if ($Value -is [int] -or $Value -is [int16] -or $Value -is [sbyte]) {
            return [BitConverter]::ToUInt32([BitConverter]::GetBytes([int32]$Value), 0)
        }
        if ($Value -is [long] -or $Value -is [uint64] -or $Value -is [byte] -or $Value -is [uint16]) {
            $l = [long]$Value
            if ($l -lt [int32]::MinValue -or $l -gt [uint32]::MaxValue) { throw "HRESULT out of range: $Value" }
            if ($l -lt 0) { return [BitConverter]::ToUInt32([BitConverter]::GetBytes([int32]$l), 0) }
            return [uint32]$l
        }
        $s = "$Value".Trim()
        $hexMatch = [regex]::Match($s, '^(?i)(?<prefix>0x|&h)?(?<digits>[0-9a-f]{1,8})$')
        if ($hexMatch.Success) {
            $digits = $hexMatch.Groups['digits'].Value
            # Hex when explicitly prefixed, when it contains a-f, or when it is the
            # bare 8-digit failure form ('80098044'): a decimal of that shape is
            # below 0x80000000 and so could never be a failure HRESULT.
            $isHex = $hexMatch.Groups['prefix'].Success -or
                     ($digits -match '[a-fA-F]') -or
                     ($digits.Length -eq 8 -and ($digits[0] -eq '8' -or $digits[0] -eq '9'))
            if ($isHex) { return [uint32]::Parse($digits, [Globalization.NumberStyles]::HexNumber) }
        }
        $parsed = 0L
        if ([long]::TryParse($s, [ref]$parsed)) { return (ConvertTo-HResult -Value $parsed) }
        throw "Not an HRESULT: '$Value'"
    }
}

function Format-HResult {
    <# .SYNOPSIS Formats an HRESULT as 0xXXXXXXXX. Why: one canonical key for lookups and reports. #>
    [CmdletBinding()]
    [OutputType([string])]
    param([Parameter(Mandatory, ValueFromPipeline)][object]$Value)
    process { '0x{0:X8}' -f (ConvertTo-HResult -Value $Value) }
}

function Get-KnownHResult {
    <#
    .SYNOPSIS
    Returns the symbolic name and text for an HRESULT seen on the Hello/WebAuthn paths, or $null.
    .DESCRIPTION
    Why: the WebAuthN/Operational log prints 0x80098044 as "Unknown HResult Error
    code". A report that repeats that wording hides the one fact that located the
    carbon-two fault (a WinBio ticket rejection, not a key or TPM failure).
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][object]$Value)
    $key = Format-HResult -Value $Value
    if ($script:KnownHResults.ContainsKey($key)) {
        $k = $script:KnownHResults[$key]
        return [pscustomobject]@{ HResult = $key; Name = $k.Name; Text = $k.Text; Source = 'known-table' }
    }
    return $null
}

function Find-WindowsErrorText {
    <#
    .SYNOPSIS
    Resolves an HRESULT to message text by searching DLL message tables.
    .DESCRIPTION
    Why: `certutil -error` and the system message table only know the generic
    facilities. Component codes such as WinBio's 0x8009804x live only in the
    owning DLL's message table, so FormatMessage has to be pointed at that DLL.
    The fast path tries the DLLs that own the Hello/WebAuthn/crypto ranges; the
    full scan (every System32 DLL, about a minute) runs only when that misses.
    Each hit is returned with the DLL that defined it, because the same number
    can mean different things in different tables.
    .PARAMETER FastOnly
    Search only the known Hello/WebAuthn/crypto DLLs.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][object]$HResult,
        [switch]$FastOnly,
        [string[]]$FastDll = @('winbio.dll', 'webauthn.dll', 'ngcsvc.dll', 'cryptngc.dll', 'ncrypt.dll', 'kernelbase.dll'),
        [string]$SystemDirectory = [Environment]::SystemDirectory
    )
    if (-not $IsWindows) { throw 'Find-WindowsErrorText requires Windows.' }
    if (-not ('PcaiHello.MessageTable' -as [type])) {
        Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices; using System.Text;
namespace PcaiHello {
public static class MessageTable {
    [DllImport("kernel32", SetLastError=true, CharSet=CharSet.Unicode)] static extern IntPtr LoadLibraryEx(string f, IntPtr h, uint fl);
    [DllImport("kernel32", SetLastError=true)] static extern bool FreeLibrary(IntPtr h);
    [DllImport("kernel32", SetLastError=true, CharSet=CharSet.Unicode)] static extern int FormatMessage(uint fl, IntPtr src, uint id, uint lang, StringBuilder buf, int sz, IntPtr args);
    // LOAD_LIBRARY_AS_DATAFILE | LOAD_LIBRARY_AS_IMAGE_RESOURCE: no code runs from the DLL.
    public static string Get(string dll, uint code) {
        IntPtr h = LoadLibraryEx(dll, IntPtr.Zero, 0x2 | 0x20);
        if (h == IntPtr.Zero) return null;
        try {
            var sb = new StringBuilder(4096);
            // FORMAT_MESSAGE_FROM_HMODULE | FORMAT_MESSAGE_IGNORE_INSERTS
            int n = FormatMessage(0x800 | 0x200, h, code, 0, sb, sb.Capacity, IntPtr.Zero);
            return n > 0 ? sb.ToString().Trim() : null;
        } finally { FreeLibrary(h); }
    }
}}
'@
    }
    $code = ConvertTo-HResult -Value $HResult
    $hex = '0x{0:X8}' -f $code
    $search = {
        param([string[]]$Paths)
        foreach ($p in $Paths) {
            if (-not (Test-Path -LiteralPath $p)) { continue }
            $t = [PcaiHello.MessageTable]::Get($p, $code)
            if ($t) { [pscustomobject]@{ HResult = $hex; Dll = (Split-Path -Leaf $p); Text = $t } }
        }
    }
    $fast = @(& $search ($FastDll | ForEach-Object { Join-Path $SystemDirectory $_ }))
    if ($fast.Count -gt 0 -or $FastOnly) { return $fast }
    $all = Get-ChildItem -LiteralPath $SystemDirectory -Filter '*.dll' -File -ErrorAction SilentlyContinue |
        Where-Object { $FastDll -notcontains $_.Name } | Select-Object -ExpandProperty FullName
    @(& $search $all) | Sort-Object Dll, Text -Unique
}

function Get-RpIdHashName {
    <# .SYNOPSIS Maps a hex SHA-256 rpIdHash to a known RP id, or $null. Why: the KSP key name carries only the hash. #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$RpIdHash)
    $want = $RpIdHash.ToLowerInvariant()
    foreach ($rp in $script:KnownRpIds) {
        $h = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($rp))).ToLowerInvariant()
        if ($h -eq $want) { return $rp }
    }
    return $null
}

function Get-PassportKeyClass {
    <#
    .SYNOPSIS
    Classifies one line of `certutil -user -key -csp "Microsoft Passport Key Storage Provider"`.
    .DESCRIPTION
    Why: two earlier readings of this list were wrong. A '^S-1-5-21' anchor matched
    nothing because certutil indents every key line, and "PIN enrolled" was tied to
    a `uvkey-*` key that exists only for LOCAL accounts. On a Microsoft-account
    user the PIN-protected Hello key is `login.live.com//<cid>`; an Entra or
    workplace-joined account adds `login.windows.net/<tenant>/<upn>`. Any of them
    proves a Hello container (which always has a PIN protector) exists.

    Passkey names are `FIDO_AUTHENTICATOR//<rpIdHash>_<userHandle>`: the part
    BEFORE the underscore is SHA-256(rpId) - it matches the RpIdHash that WebAuthN
    event 1104 prints - and the part after is the hex user handle (Google's is the
    ASCII text "GOOGLE_ACCOUNT:<id>").

    Returns $null for lines that are not key names.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory, ValueFromPipeline)][AllowEmptyString()][string]$Line)
    process {
        $t = $Line.Trim()
        if ($t -notlike 'S-1-5-*') { return $null }
        $parts = $t.Split('/')
        $sid = $parts[0]
        $container = if ($parts.Count -gt 1) { $parts[1] } else { $null }
        $class = 'Other'; $authority = $null; $account = $null; $rpHash = $null; $rp = $null; $userHandle = $null
        if ($t -match 'uvkey-') {
            $class = 'LocalPin'
        } elseif ($t -match '/login\.live\.com/') {
            $class = 'MicrosoftAccount'; $authority = 'login.live.com'; $account = $parts[-1]
        } elseif ($t -match '/login\.windows\.net/([^/]*)/(.*)$') {
            $class = 'EntraAccount'; $authority = "login.windows.net/$($Matches[1])"; $account = $Matches[2]
        } elseif ($t -match '/FIDO_AUTHENTICATOR//([0-9A-Fa-f]{64})_([0-9A-Fa-f]*)') {
            $class = 'Passkey'; $rpHash = $Matches[1].ToLowerInvariant(); $hexHandle = $Matches[2]
            $rp = Get-RpIdHashName -RpIdHash $rpHash
            if ($hexHandle.Length -gt 0 -and $hexHandle.Length % 2 -eq 0) {
                $bytes = [Convert]::FromHexString($hexHandle)
                $userHandle = if (@($bytes | Where-Object { $_ -lt 0x20 -or $_ -gt 0x7E }).Count -eq 0) {
                    [Text.Encoding]::ASCII.GetString($bytes)
                } else { "hex:$hexHandle" }
            }
        }
        [pscustomobject]@{
            Class      = $class
            Sid        = $sid
            Container  = $container
            Authority  = $authority
            Account    = $account
            RpIdHash   = $rpHash
            RpId       = $rp
            UserHandle = $userHandle
            Raw        = $t
        }
    }
}

function Get-HelloContainerSummary {
    <#
    .SYNOPSIS
    Summarises classified Passport keys into PIN/container presence and counts.
    .DESCRIPTION
    Why: "is a PIN set?" must be answered from the key store for every account
    type, not just local accounts - the false "No PIN protector found" on
    carbon-two came from treating uvkey-* as the only proof.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][AllowEmptyCollection()][object[]]$Keys)
    $byClass = @{}
    foreach ($k in $Keys) { if ($k) { $byClass[$k.Class] = 1 + [int]($byClass[$k.Class]) } }
    $userKeys = @($Keys | Where-Object { $_ -and $_.Class -in 'LocalPin', 'MicrosoftAccount', 'EntraAccount', 'Passkey' })
    [pscustomobject]@{
        ContainerPresent = ($userKeys.Count -gt 0)
        LocalPin         = [int]($byClass['LocalPin'])
        MicrosoftAccount = [int]($byClass['MicrosoftAccount'])
        EntraAccount     = [int]($byClass['EntraAccount'])
        Passkey          = [int]($byClass['Passkey'])
        Other            = [int]($byClass['Other'])
        Total            = @($Keys | Where-Object { $_ }).Count
    }
}

function ConvertFrom-EssStateMessage {
    <#
    .SYNOPSIS
    Parses the WinBio "ESS state configuration" message (Biometrics/Operational event 1116).
    .DESCRIPTION
    Why: the message text arrives with its pairs run together ("...Requires TPM:
    falseVBS capable: trueNon VBS Windows Hello: false..."), so a line-based parser
    reads nothing. The keys this cares about are "VBS Windows Hello", "ESS face
    sensor" and "ESS fpr sensor": on carbon-two, face=false with VBS Windows
    Hello=true is the state in which face passkey assertions fail.
    Returns an ordered dictionary of key -> [bool]; empty when nothing parsed.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][AllowEmptyString()][string]$Message)
    $result = [ordered]@{}
    $body = $Message
    $colon = $Message.IndexOf('configuration:')
    if ($colon -ge 0) { $body = $Message.Substring($colon + 'configuration:'.Length) }
    foreach ($m in [regex]::Matches($body, '(?<key>[A-Za-z][A-Za-z ]*?)\s*:\s*(?<val>true|false)', 'IgnoreCase')) {
        $result[$m.Groups['key'].Value.Trim()] = ($m.Groups['val'].Value -ieq 'true')
    }
    $result
}

function Get-WinBioFactorName {
    <# .SYNOPSIS Expands a WINBIO_TYPE bitmask to factor names. Why: the AccountInfo values are raw masks. #>
    [CmdletBinding()]
    [OutputType([string[]])]
    param([Parameter(Mandatory)][int]$Mask)
    @($script:WinBioFactorBits.GetEnumerator() | Where-Object { $Mask -band $_.Value } | ForEach-Object { $_.Key })
}

function Get-WinBioVsmGap {
    <#
    .SYNOPSIS
    Names the biometric factors enrolled outside VSM only, when VBS-backed Hello is on.
    .DESCRIPTION
    Why: on carbon-two WinBio AccountInfo held NonVsmFactors=10 (face+fingerprint)
    but VirtualSecureModeFactors=8 (fingerprint only), with the ESS state reporting
    VBS Windows Hello=true. Face then MATCHED but every passkey assertion made with
    it failed with WINBIO_E_INVALID_TICKET, while fingerprint and PIN worked.
    A factor present in NonVsmFactors and absent from VirtualSecureModeFactors on a
    VBS-Hello device is that condition. With VBS Hello off the gap is not a fault.
    #>
    [CmdletBinding()]
    param(
        [int]$EnrolledFactors,
        [int]$VirtualSecureModeFactors,
        [int]$NonVsmFactors,
        [Nullable[bool]]$VbsWindowsHello
    )
    $nonVsmOnly = $NonVsmFactors -band (-bnot $VirtualSecureModeFactors) -band $EnrolledFactors
    [pscustomobject]@{
        NonVsmOnlyMask    = $nonVsmOnly
        NonVsmOnlyFactors = @(Get-WinBioFactorName -Mask $nonVsmOnly)
        VbsWindowsHello   = $VbsWindowsHello
        IsFault           = ($nonVsmOnly -ne 0 -and $VbsWindowsHello -eq $true)
    }
}

function ConvertFrom-W32tmStatus {
    <#
    .SYNOPSIS
    Parses `w32tm /query /status` output.
    .DESCRIPTION
    Why: carbon-two reported "Source: Local CMOS Clock" and "Last Successful Sync
    Time: unspecified" - the time service had never synced - and nothing surfaced
    it. The output is localized, so only the English labels are recognised; when
    none are found the result says Parsed=$false and the state is UNKNOWN, never
    healthy.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][AllowEmptyCollection()][AllowEmptyString()][string[]]$Lines)
    $map = @{}
    foreach ($l in $Lines) {
        $i = "$l".IndexOf(':')
        if ($i -gt 0) { $map["$l".Substring(0, $i).Trim()] = "$l".Substring($i + 1).Trim() }
    }
    $get = { param($k) if ($map.ContainsKey($k)) { $map[$k] } else { $null } }
    $source = & $get 'Source'
    $last = & $get 'Last Successful Sync Time'
    $leapRaw = & $get 'Leap Indicator'
    $stratumRaw = & $get 'Stratum'
    $leap = if ($leapRaw -match '^\s*(\d+)') { [int]$Matches[1] } else { $null }
    $stratum = if ($stratumRaw -match '^\s*(\d+)') { [int]$Matches[1] } else { $null }
    $parsed = ($null -ne $source -or $null -ne $last -or $null -ne $leap)
    $neverSynced = ($null -ne $last -and $last -match '^(?i)unspecified$')
    $localClock = ($null -ne $source -and $source -match '(?i)Local CMOS Clock|Free-running System Clock')
    [pscustomobject]@{
        Parsed             = $parsed
        Source             = $source
        LastSuccessfulSync = $last
        LeapIndicator      = $leap
        Stratum            = $stratum
        NeverSynced        = $neverSynced
        LocalClockSource   = $localClock
        Unsynchronized     = ($leap -eq 3)
    }
}

function ConvertFrom-W32tmStripchart {
    <#
    .SYNOPSIS
    Extracts offsets (seconds) from `w32tm /stripchart /dataonly` output.
    .DESCRIPTION
    Why: "never synced" is a configuration fact; the offset is what decides
    whether time can explain an auth failure. Lines look like
    "13:28:54, +00.7379147s"; "error: 0x800705B4" lines are counted, not parsed.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][AllowEmptyCollection()][AllowEmptyString()][string[]]$Lines)
    $offsets = [System.Collections.Generic.List[double]]::new()
    $errors = 0
    foreach ($l in $Lines) {
        if ("$l" -match ',\s*([+-]\d+(?:\.\d+)?)s\s*$') {
            $offsets.Add([double]::Parse($Matches[1], [Globalization.CultureInfo]::InvariantCulture))
        } elseif ("$l" -match '(?i)error:\s*0x[0-9a-f]+') { $errors++ }
    }
    $sorted = @($offsets | Sort-Object)
    $median = if ($sorted.Count -gt 0) { $sorted[[int][Math]::Floor(($sorted.Count - 1) / 2)] } else { $null }
    [pscustomobject]@{
        Samples       = $offsets.Count
        Errors        = $errors
        MedianSeconds = $median
        MaxAbsSeconds = if ($sorted.Count -gt 0) { ($sorted | ForEach-Object { [Math]::Abs($_) } | Measure-Object -Maximum).Maximum } else { $null }
    }
}

function Get-NgcAssertionSummary {
    <#
    .SYNOPSIS
    Summarises Windows Hello (NGC) passkey assertion attempts from WebAuthN events.
    .DESCRIPTION
    Why: one browser prompt can contain several NGC attempts. On carbon-two a
    "successful" sign-in was two WINBIO_E_INVALID_TICKET failures followed by a
    PIN fallback, and only the per-attempt view showed it. Event ids: 1023 NGC
    GetAssertion started, 1024 completed OK, 1025 completed with an error.
    Accepts objects with Id and Message (EventLogRecord or test doubles).
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][AllowEmptyCollection()][object[]]$Events)
    $fail = @($Events | Where-Object { $_.Id -eq 1025 })
    $codes = foreach ($e in $fail) {
        if ("$($e.Message)" -match 'Error:\s*(0x[0-9A-Fa-f]+)') {
            $hex = Format-HResult -Value $Matches[1]
            $k = Get-KnownHResult -Value $hex
            [pscustomobject]@{ HResult = $hex; Name = if ($k) { $k.Name } else { $null } }
        }
    }
    [pscustomobject]@{
        Started   = @($Events | Where-Object { $_.Id -eq 1023 }).Count
        Succeeded = @($Events | Where-Object { $_.Id -eq 1024 }).Count
        Failed    = $fail.Count
        Failures  = @($codes)
    }
}

Export-ModuleMember -Function ConvertTo-HResult, Format-HResult, Get-KnownHResult, Find-WindowsErrorText,
    Get-RpIdHashName, Get-PassportKeyClass, Get-HelloContainerSummary, ConvertFrom-EssStateMessage,
    Get-WinBioFactorName, Get-WinBioVsmGap, ConvertFrom-W32tmStatus, ConvertFrom-W32tmStripchart,
    Get-NgcAssertionSummary
