#Requires -Version 7.0

BeforeDiscovery {
    $workflowDir = Join-Path $PSScriptRoot '../../.github/workflows'
    $workflowFiles = @(
        Get-ChildItem -LiteralPath $workflowDir -File |
            Where-Object { $_.Extension -in '.yml', '.yaml' } |
            Sort-Object Name
    )
    $script:CargoAuditWorkflows = @(
        foreach ($file in $workflowFiles) {
            $text = Get-Content -LiteralPath $file.FullName -Raw
            $nonComment = ($text -split "`r?`n" | Where-Object { $_ -notmatch '^\s*#' }) -join "`n"
            if ($nonComment -match '\bcargo-audit\b|\bcargo\s+audit\b') {
                @{ Name = $file.Name; Text = $text }
            }
        }
    )
}

BeforeAll {
    <#
    .SYNOPSIS
        Splits a workflow YAML document into individual job sections under the top-level jobs: key.

    .DESCRIPTION
        Extracts each job id and its non-comment YAML body so policy checks evaluate the specific job
        that runs cargo-audit rather than being satisfied by unrelated jobs in the same workflow.

    .PARAMETER Text
        Full YAML text of the workflow file.
    #>
    function Get-WorkflowJobSection {
        [CmdletBinding()]
        [OutputType([object[]])]
        param(
            [Parameter(Mandatory)]
            [string]$Text
        )

        $lines = @($Text -split "`r?`n")
        $inJobs = $false
        $currentJob = $null
        $buffer = [System.Collections.Generic.List[string]]::new()
        $sections = [System.Collections.Generic.List[psobject]]::new()

        foreach ($line in $lines) {
            if ($line -match '^\s*#') {
                continue
            }

            if ($line -match '^jobs:\s*$') {
                $inJobs = $true
                continue
            }

            if ($inJobs -and $line -match '^[A-Za-z0-9_-]+:') {
                break
            }

            if (-not $inJobs) {
                continue
            }

            if ($line -match '^  (?<id>[A-Za-z0-9_-]+):\s*$') {
                if ($null -ne $currentJob) {
                    $sections.Add([PSCustomObject]@{
                            JobId = $currentJob
                            Text  = ($buffer -join "`n")
                        })
                    $buffer.Clear()
                }
                $currentJob = $Matches['id']
                continue
            }

            if ($null -ne $currentJob) {
                $buffer.Add($line)
            }
        }

        if ($null -ne $currentJob) {
            $sections.Add([PSCustomObject]@{
                    JobId = $currentJob
                    Text  = ($buffer -join "`n")
                })
        }

        return @($sections)
    }

    <#
    .SYNOPSIS
        Evaluates whether a GitHub Actions workflow uses a SHA-256 pinned prebuilt cargo-audit binary.

    .DESCRIPTION
        Checks every job that invokes cargo-audit against the prebuilt-binary security and performance
        contract: no source builds via `cargo install cargo-audit`, an explicit semver-pinned official
        rustsec/rustsec release URL, a 64-hex-character SHA-256 digest verified before archive extraction
        or execution, an explicit `--version` check, and job-scoped RUNNER_TEMP scratch with cleanup.

    .PARAMETER Name
        Workflow file name used in diagnostic failure messages.

    .PARAMETER Text
        Full YAML text of the workflow file.
    #>
    function Test-PrebuiltCargoAuditPolicy {
        [CmdletBinding()]
        [OutputType([psobject])]
        param(
            [Parameter(Mandatory)]
            [string]$Name,

            [Parameter(Mandatory)]
            [string]$Text
        )

        $reasons = [System.Collections.Generic.List[string]]::new()
        $jobs = @(Get-WorkflowJobSection -Text $Text)
        $auditJobs = @($jobs | Where-Object { $_.Text -match '\bcargo-audit\b|\bcargo\s+audit\b' })

        if ($auditJobs.Count -eq 0) {
            return [PSCustomObject]@{
                Compliant      = $true
                Reasons        = @()
                UsesCargoAudit = $false
            }
        }

        $urlPattern = 'https://github\.com/rustsec/rustsec/releases/download/cargo-audit/v\d+\.\d+\.\d+/cargo-audit-[A-Za-z0-9._-]+\.(?:zip|tgz)'

        foreach ($job in $auditJobs) {
            $scope = "$Name ($($job.JobId))"
            $body = $job.Text

            if ($body -match '\bcargo\s+install\b[^\r\n]*\bcargo-audit\b') {
                $reasons.Add("$scope must not build cargo-audit from source via 'cargo install cargo-audit'")
            }

            if ($body -notmatch $urlPattern) {
                $reasons.Add("$scope must download an official pinned rustsec/rustsec cargo-audit vX.Y.Z release asset")
            }

            $digestMatch = [regex]::Match($body, '(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])')
            if (-not $digestMatch.Success) {
                $reasons.Add("$scope must pin a 64-character SHA-256 digest for the cargo-audit release archive")
            }

            $verifyMatch = [regex]::Match(
                $body,
                '(?:Get-FileHash\b[^\r\n]*-Algorithm\s+SHA256|sha256sum\b[^\r\n]*--check)',
                [System.Text.RegularExpressions.RegexOptions]::IgnoreCase
            )
            if (-not $verifyMatch.Success) {
                $reasons.Add("$scope must perform fail-closed SHA-256 verification (Get-FileHash -Algorithm SHA256 or sha256sum --check)")
            } else {
                $extractMatch = [regex]::Match(
                    $body,
                    '(?:Expand-Archive\b|\btar\s+-[^\r\n]*x)',
                    [System.Text.RegularExpressions.RegexOptions]::IgnoreCase
                )
                if ($extractMatch.Success -and $verifyMatch.Index -gt $extractMatch.Index) {
                    $reasons.Add("$scope must verify the archive SHA-256 before extraction and execution")
                }

                $execMatch = [regex]::Match(
                    $body,
                    '(?:&\s*\$\w+\s+(?:audit|--version)|"\$\w+"\s+(?:audit|--version)|\bcargo\s+audit\b)'
                )
                if ($execMatch.Success -and $verifyMatch.Index -gt $execMatch.Index) {
                    $reasons.Add("$scope must verify the archive SHA-256 before extraction and execution")
                }
            }

            if ($body -notmatch '--version') {
                $reasons.Add("$scope must assert the extracted cargo-audit --version before running audit")
            }

            if ($body -notmatch 'RUNNER_TEMP') {
                $reasons.Add("$scope must stage the cargo-audit archive in job-scoped RUNNER_TEMP scratch")
            }

            if ($body -notmatch '\bfinally\s*\{|\btrap\s+') {
                $reasons.Add("$scope must clean up job-scoped cargo-audit scratch via finally or trap")
            }
        }

        return [PSCustomObject]@{
            Compliant      = ($reasons.Count -eq 0)
            Reasons        = @($reasons)
            UsesCargoAudit = $true
        }
    }
}

Describe 'Workflows use SHA-256 pinned prebuilt cargo-audit binaries' -Tag 'Unit', 'Portable' {
    # Protects: Cold Windows `cargo install cargo-audit` builds took ~37 minutes on GitHub-hosted runners and
    # bypassed binary integrity pinning. Pinning the official RustSec v0.23.0 release archive with fail-closed
    # SHA-256 verification cuts installation to seconds and avoids shared tool-path pollution.
    # Detects: Any workflow job regressing to `cargo install cargo-audit`, unpinned URLs, missing/malformed
    # SHA-256 digests, verifying after extraction/execution, missing version/cleanup guards, or this contract
    # dropping out of Tests/linux-ci-pester.txt.
    # Needs: PowerShell 7 and Pester 5+; reads .github/workflows/*.{yml,yaml} and Tests/linux-ci-pester.txt only.
    # Breadcrumb: .github/workflows/ci.yml, maintenance.yml, rust-guidelines.yml.

    It 'is registered in Tests/linux-ci-pester.txt so linux-ci.yml enforces it on every PR' {
        $listPath = Join-Path $PSScriptRoot '../linux-ci-pester.txt'
        $entries = @(
            Get-Content -LiteralPath $listPath |
                ForEach-Object { $_.Trim() } |
                Where-Object { $_ -and -not $_.StartsWith('#') }
        )
        $entries | Should -Contain 'PrebuiltCargoAudit.Tests.ps1' -Because 'linux-ci.yml pester-lint runs only files listed in Tests/linux-ci-pester.txt'
    }

    It 'discovers cargo-audit workflows so the check cannot pass vacuously' -ForEach @(@{ Count = $script:CargoAuditWorkflows.Count }) {
        $Count | Should -BeGreaterOrEqual 3 -Because 'ci.yml, maintenance.yml, and rust-guidelines.yml all run cargo-audit'
    }

    It '<Name> uses a SHA-256 verified prebuilt cargo-audit binary without cargo install' -ForEach $script:CargoAuditWorkflows {
        $result = Test-PrebuiltCargoAuditPolicy -Name $Name -Text $Text
        $result.Compliant | Should -BeTrue -Because ($result.Reasons -join '; ')
    }

    Context 'Synthetic positive and negative controls for prebuilt cargo-audit checks' {
        It 'accepts a valid Windows pwsh workflow with pinned URL, SHA-256 before extract, version check, and cleanup' {
            $yaml = @"
name: Valid Windows Audit
on: workflow_dispatch
jobs:
  audit:
    runs-on: windows-latest
    steps:
      - name: Audit
        shell: pwsh
        run: |
          `$expected = 'aafeb61206730029601a72e669a12231f8674427e6248d02f6cb382cb36d56b4'
          `$url = 'https://github.com/rustsec/rustsec/releases/download/cargo-audit/v0.23.0/cargo-audit-x86_64-pc-windows-msvc-v0.23.0.zip'
          `$scratch = Join-Path `$env:RUNNER_TEMP 'cargo-audit-test'
          try {
            `$archive = Join-Path `$scratch 'cargo-audit.zip'
            Invoke-WebRequest -Uri `$url -OutFile `$archive
            `$actual = (Get-FileHash -LiteralPath `$archive -Algorithm SHA256).Hash.ToLowerInvariant()
            if (`$actual -ne `$expected) { throw 'mismatch' }
            Expand-Archive -LiteralPath `$archive -DestinationPath `$scratch -Force
            `$exe = Join-Path `$scratch 'cargo-audit-x86_64-pc-windows-msvc-v0.23.0/cargo-audit.exe'
            & `$exe --version
            & `$exe audit
          } finally {
            Remove-Item -LiteralPath `$scratch -Recurse -Force -ErrorAction SilentlyContinue
          }
"@
            $result = Test-PrebuiltCargoAuditPolicy -Name 'synthetic-win-valid.yml' -Text $yaml
            $result.Compliant | Should -BeTrue -Because ($result.Reasons -join '; ')
        }

        It 'accepts a valid Linux bash workflow with pinned URL, sha256sum before tar, version check, and trap cleanup' {
            $yaml = @"
name: Valid Linux Audit
on: workflow_dispatch
jobs:
  audit:
    runs-on: ubuntu-latest
    steps:
      - name: Audit
        shell: bash
        run: |
          digest=4f01c74ed84b2dffd0b1d37012a62cdf2a92c96e25bdf8eec7fcc0d4d3eb7811
          scratch=`$(mktemp -d "`$RUNNER_TEMP/cargo-audit.XXXXXX")
          trap 'rm -rf -- "`$scratch"' EXIT
          curl -fsSL -o "`$scratch/a.tgz" "https://github.com/rustsec/rustsec/releases/download/cargo-audit/v0.23.0/cargo-audit-x86_64-unknown-linux-musl-v0.23.0.tgz"
          printf '%s  %s\n' "`$digest" "`$scratch/a.tgz" | sha256sum --check --strict
          tar -xOzf "`$scratch/a.tgz" "cargo-audit-x86_64-unknown-linux-musl-v0.23.0/cargo-audit" > "`$scratch/cargo-audit"
          chmod 700 "`$scratch/cargo-audit"
          "`$scratch/cargo-audit" --version
          "`$scratch/cargo-audit" audit
"@
            $result = Test-PrebuiltCargoAuditPolicy -Name 'synthetic-linux-valid.yml' -Text $yaml
            $result.Compliant | Should -BeTrue -Because ($result.Reasons -join '; ')
        }

        It 'rejects a workflow that runs cargo install cargo-audit' {
            $yaml = @"
name: Source Install
on: workflow_dispatch
jobs:
  audit:
    runs-on: windows-latest
    steps:
      - run: |
          cargo install cargo-audit --version 0.22.2 --locked
          cargo audit
"@
            $result = Test-PrebuiltCargoAuditPolicy -Name 'synthetic-cargo-install.yml' -Text $yaml
            $result.Compliant | Should -BeFalse
            ($result.Reasons -join '; ') | Should -Match 'cargo install cargo-audit'
        }

        It 'rejects a workflow that downloads a release without SHA-256 verification' {
            $yaml = @"
name: Missing Hash Check
on: workflow_dispatch
jobs:
  audit:
    runs-on: windows-latest
    steps:
      - run: |
          `$url = 'https://github.com/rustsec/rustsec/releases/download/cargo-audit/v0.23.0/cargo-audit-x86_64-pc-windows-msvc-v0.23.0.zip'
          `$scratch = Join-Path `$env:RUNNER_TEMP 'cargo-audit-test'
          try {
            Invoke-WebRequest -Uri `$url -OutFile (Join-Path `$scratch 'a.zip')
            Expand-Archive -LiteralPath (Join-Path `$scratch 'a.zip') -DestinationPath `$scratch -Force
            & `$exe --version
            & `$exe audit
          } finally {
            Remove-Item -LiteralPath `$scratch -Recurse -Force -ErrorAction SilentlyContinue
          }
"@
            $result = Test-PrebuiltCargoAuditPolicy -Name 'synthetic-no-sha256.yml' -Text $yaml
            $result.Compliant | Should -BeFalse
            ($result.Reasons -join '; ') | Should -Match 'SHA-256'
        }

        It 'rejects a workflow with a malformed or truncated SHA-256 digest' {
            $yaml = @"
name: Truncated Digest
on: workflow_dispatch
jobs:
  audit:
    runs-on: windows-latest
    steps:
      - run: |
          `$expected = 'aafeb61206730029601a72e669a12231'
          `$url = 'https://github.com/rustsec/rustsec/releases/download/cargo-audit/v0.23.0/cargo-audit-x86_64-pc-windows-msvc-v0.23.0.zip'
          `$scratch = Join-Path `$env:RUNNER_TEMP 'cargo-audit-test'
          try {
            Invoke-WebRequest -Uri `$url -OutFile (Join-Path `$scratch 'a.zip')
            `$actual = (Get-FileHash -LiteralPath (Join-Path `$scratch 'a.zip') -Algorithm SHA256).Hash.ToLowerInvariant()
            if (`$actual -ne `$expected) { throw 'mismatch' }
            Expand-Archive -LiteralPath (Join-Path `$scratch 'a.zip') -DestinationPath `$scratch -Force
            & `$exe --version
            & `$exe audit
          } finally {
            Remove-Item -LiteralPath `$scratch -Recurse -Force -ErrorAction SilentlyContinue
          }
"@
            $result = Test-PrebuiltCargoAuditPolicy -Name 'synthetic-short-digest.yml' -Text $yaml
            $result.Compliant | Should -BeFalse
            ($result.Reasons -join '; ') | Should -Match '64-character SHA-256 digest'
        }

        It 'rejects a workflow that verifies SHA-256 only after archive extraction' {
            $yaml = @"
name: Hash After Extract
on: workflow_dispatch
jobs:
  audit:
    runs-on: windows-latest
    steps:
      - run: |
          `$expected = 'aafeb61206730029601a72e669a12231f8674427e6248d02f6cb382cb36d56b4'
          `$url = 'https://github.com/rustsec/rustsec/releases/download/cargo-audit/v0.23.0/cargo-audit-x86_64-pc-windows-msvc-v0.23.0.zip'
          `$scratch = Join-Path `$env:RUNNER_TEMP 'cargo-audit-test'
          try {
            Invoke-WebRequest -Uri `$url -OutFile (Join-Path `$scratch 'a.zip')
            Expand-Archive -LiteralPath (Join-Path `$scratch 'a.zip') -DestinationPath `$scratch -Force
            `$actual = (Get-FileHash -LiteralPath (Join-Path `$scratch 'a.zip') -Algorithm SHA256).Hash.ToLowerInvariant()
            if (`$actual -ne `$expected) { throw 'mismatch' }
            & `$exe --version
            & `$exe audit
          } finally {
            Remove-Item -LiteralPath `$scratch -Recurse -Force -ErrorAction SilentlyContinue
          }
"@
            $result = Test-PrebuiltCargoAuditPolicy -Name 'synthetic-late-verify.yml' -Text $yaml
            $result.Compliant | Should -BeFalse
            ($result.Reasons -join '; ') | Should -Match 'before extraction and execution'
        }

        It 'rejects a workflow downloading from an unpinned or unofficial URL' {
            $yaml = @"
name: Unpinned URL
on: workflow_dispatch
jobs:
  audit:
    runs-on: windows-latest
    steps:
      - run: |
          `$expected = 'aafeb61206730029601a72e669a12231f8674427e6248d02f6cb382cb36d56b4'
          `$url = 'https://github.com/rustsec/rustsec/releases/latest/download/cargo-audit-x86_64-pc-windows-msvc.zip'
          `$scratch = Join-Path `$env:RUNNER_TEMP 'cargo-audit-test'
          try {
            Invoke-WebRequest -Uri `$url -OutFile (Join-Path `$scratch 'a.zip')
            `$actual = (Get-FileHash -LiteralPath (Join-Path `$scratch 'a.zip') -Algorithm SHA256).Hash.ToLowerInvariant()
            if (`$actual -ne `$expected) { throw 'mismatch' }
            Expand-Archive -LiteralPath (Join-Path `$scratch 'a.zip') -DestinationPath `$scratch -Force
            & `$exe --version
            & `$exe audit
          } finally {
            Remove-Item -LiteralPath `$scratch -Recurse -Force -ErrorAction SilentlyContinue
          }
"@
            $result = Test-PrebuiltCargoAuditPolicy -Name 'synthetic-unpinned-url.yml' -Text $yaml
            $result.Compliant | Should -BeFalse
            ($result.Reasons -join '; ') | Should -Match 'official pinned rustsec/rustsec'
        }

        It 'does not allow an unrelated job to satisfy SHA-256 verification for the cargo-audit job' {
            $yaml = @"
name: Cross Job Leak
on: workflow_dispatch
jobs:
  unrelated:
    runs-on: windows-latest
    steps:
      - run: |
          `$hash = 'aafeb61206730029601a72e669a12231f8674427e6248d02f6cb382cb36d56b4'
          `$tmp = `$env:RUNNER_TEMP
          try { Get-FileHash -Path foo -Algorithm SHA256 } finally { }
  audit:
    runs-on: windows-latest
    steps:
      - run: |
          `$url = 'https://github.com/rustsec/rustsec/releases/download/cargo-audit/v0.23.0/cargo-audit-x86_64-pc-windows-msvc-v0.23.0.zip'
          Invoke-WebRequest -Uri `$url -OutFile a.zip
          Expand-Archive -Path a.zip -DestinationPath out -Force
          & .\out\cargo-audit.exe --version
          & .\out\cargo-audit.exe audit
"@
            $result = Test-PrebuiltCargoAuditPolicy -Name 'synthetic-cross-job.yml' -Text $yaml
            $result.Compliant | Should -BeFalse
            ($result.Reasons -join '; ') | Should -Match 'synthetic-cross-job\.yml \(audit\).*64-character SHA-256'
            ($result.Reasons -join '; ') | Should -Match 'synthetic-cross-job\.yml \(audit\).*fail-closed SHA-256 verification'
        }
    }
}
