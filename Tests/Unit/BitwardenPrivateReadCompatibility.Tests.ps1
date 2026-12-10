#Requires -Version 5.1
#Requires -Modules Pester

$windows = [Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT
Describe 'Bitwarden secure private read across PowerShell editions' -Tag 'Unit', 'Windows' -Skip:(-not $windows) {
    BeforeAll {
        . (Join-Path $PSScriptRoot '../../Tools/SystemScripts/Machine/SecretBackendUtilities.ps1')
        function New-PrivateReadFixture {
            param([string]$Path)
            [IO.File]::WriteAllText($Path, 'synthetic-cache-key')
            Set-Acl -LiteralPath $Path -AclObject (New-CredentialPrivateAcl)
        }
    }

    # Protects: reading and revalidating one admitted NTFS handle in Desktop and Core.
    # Detects: backend import, file-open or identity-query APIs unavailable on either edition.
    # Needs: Windows x64 NTFS and Pester 5.7.1, with a synthetic private fixture.
    # Breadcrumb: ../../Tools/SystemScripts/Machine/SecretBackendUtilities.ps1, Open-CredentialPrivateRead.
    It 'reads a private file and revalidates its open handle' {
        $path = Join-Path $TestDrive 'private.txt'
        New-PrivateReadFixture $path
        $read = Open-CredentialPrivateRead $path
        try {
            $read.Text | Should -BeExactly 'synthetic-cache-key'
            $read.Snapshot.Identity | Should -Match '^[0-9A-F]{16}:[0-9A-F]{32}$'
            { Assert-CredentialPrivateReadCurrent $read } | Should -Not -Throw
        }
        finally {
            $read.Stream.Dispose()
        }
    }

    # Protects: same-object admission when a path is replaced after reading.
    # Detects: a hash-only recheck accepting an identical file at a new NTFS identity.
    # Needs: Windows x64 NTFS and Pester 5.7.1, with controlled rename and replacement.
    # Breadcrumb: ../../Tools/SystemScripts/Machine/SecretBackendUtilities.ps1, Assert-CredentialPrivateReadCurrent.
    It 'rejects an identical replacement at the admitted path' {
        $path = Join-Path $TestDrive 'replace.txt'
        $oldPath = Join-Path $TestDrive 'preserved.txt'
        New-PrivateReadFixture $path
        $read = Open-CredentialPrivateRead $path
        try {
            Move-Item -LiteralPath $path -Destination $oldPath
            New-PrivateReadFixture $path
            { Assert-CredentialPrivateReadCurrent $read } | Should -Throw '*changed*'
            $newRead = Open-CredentialPrivateRead $path
            try {
                $newRead.Text | Should -BeExactly $read.Text
                $newRead.Snapshot.Identity | Should -Not -BeExactly $read.Snapshot.Identity
            }
            finally {
                $newRead.Stream.Dispose()
            }
        }
        finally {
            $read.Stream.Dispose()
        }
    }

    # Protects: refusing foreign grants and multiply linked credential files.
    # Detects: a weaker compatibility path that skips either trust check.
    # Needs: Windows x64 NTFS and Pester 5.7.1, with disposable ACL and hardlink fixtures.
    # Breadcrumb: ../../Tools/SystemScripts/Machine/SecretBackendUtilities.ps1, Open-CredentialPrivateRead.
    It 'refuses a foreign ACL grant and a hardlinked file' {
        $path = Join-Path $TestDrive 'foreign.txt'
        New-PrivateReadFixture $path
        $acl = Get-Acl -LiteralPath $path
        $everyone = [Security.Principal.SecurityIdentifier]::new('S-1-1-0')
        $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new($everyone, 'Read', 'Allow'))
        Set-Acl -LiteralPath $path -AclObject $acl
        { Open-CredentialPrivateRead $path } | Should -Throw '*private content is withheld*'

        $path = Join-Path $TestDrive 'linked-original.txt'
        $link = Join-Path $TestDrive 'linked-alias.txt'
        New-PrivateReadFixture $path
        New-Item -ItemType HardLink -Path $link -Target $path | Out-Null
        { Open-CredentialPrivateRead $path } | Should -Throw '*private content is withheld*'
    }
}
