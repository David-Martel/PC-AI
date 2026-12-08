#Requires -Version 7.0

BeforeAll {
    $script:RepositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
    $script:WorkflowText = Get-Content -LiteralPath (Join-Path $script:RepositoryRoot '.github/workflows/release.yml') -Raw
    $script:ExpectedSha = '0123456789abcdef0123456789abcdef01234567'

    function Invoke-ReleaseVersionStep {
        param([hashtable]$GitHubEvent)

        $step = [regex]::Match($script:WorkflowText, '(?ms)^      - name: Extract Version\r?\n.*?^        run: \|\r?\n(?<run>.*?)(?=^      - |\z)').Groups['run'].Value
        if (-not $step) { throw 'Missing package version step.' }
        $run = [scriptblock]::Create(($step -replace '(?m)^          ', ''))
        $output = Join-Path $TestDrive 'outputs.txt'
        if (Test-Path -LiteralPath $output) { Remove-Item -LiteralPath $output }
        $variables = @{
            GITHUB_SHA = $script:ExpectedSha
            GITHUB_WORKSPACE = $script:RepositoryRoot
            GITHUB_OUTPUT = $output
            PCAI_CHECKOUT_SHA = $script:ExpectedSha
        }
        foreach ($entry in $GitHubEvent.GetEnumerator()) { $variables[$entry.Key] = $entry.Value }
        $prior = @{}
        try {
            foreach ($key in $variables.Keys) {
                $prior[$key] = [Environment]::GetEnvironmentVariable($key)
                [Environment]::SetEnvironmentVariable($key, $variables[$key])
            }
            & $run
            Get-Content -LiteralPath $output -ErrorAction Stop
        } finally {
            foreach ($key in $prior.Keys) { [Environment]::SetEnvironmentVariable($key, $prior[$key]) }
        }
    }
}

Describe 'PowerShell release verification workflow' -Tag 'Unit', 'Portable' {
    # Protects: Tag pushes publish their version; manual runs can verify the same tag's package without publishing.
    # Detects: A dispatch supplying a release tag, selecting the wrong package version, or failing before packaging.
    # Needs: PowerShell 7, Pester 5, the checked-out version tooling and an isolated output file.
    # Breadcrumb: .github/workflows/release.yml package job Extract Version.
    It 'routes the <EventName> version at <RefType> to the package with publication eligibility set to <Publishes>' -ForEach @(
        @{ EventName = 'workflow_dispatch'; RefType = 'branch'; Ref = 'refs/heads/main'; Name = 'main'; Publishes = $false }
        @{ EventName = 'workflow_dispatch'; RefType = 'tag'; Ref = 'refs/tags/v1.2.3'; Name = 'v1.2.3'; Publishes = $false }
        @{ EventName = 'push'; RefType = 'tag'; Ref = 'refs/tags/v1.2.3'; Name = 'v1.2.3'; Publishes = $true }
    ) {
        [string[]]$output = Invoke-ReleaseVersionStep @{
            GITHUB_EVENT_NAME = $EventName
            GITHUB_REF_TYPE = $RefType
            GITHUB_REF_NAME = $Name
            GITHUB_REF = $Ref
        }
        $outputs = @($output -match '^version=\d+\.\d+\.\d+(?:\.\d+)?$')
        $outputs.Count | Should -Be 1
        if ($RefType -eq 'tag') { $output | Should -Contain 'version=1.2.3' }
        if ($Publishes) {
            $output | Should -Contain 'release_tag=v1.2.3'
        } else {
            @($output -match '^release_tag=').Count | Should -Be 0
        }
    }

    # Protects: A verified artifact is tied to the event's checkout before any publication outputs are written.
    # Detects: A SHA mismatch reaching package generation and publication.
    # Needs: PowerShell 7, Pester 5, the workflow body and an isolated output file.
    # Breadcrumb: .github/workflows/release.yml package job Extract Version.
    It 'rejects a checkout whose SHA differs before writing package outputs' {
        {
            Invoke-ReleaseVersionStep @{
                GITHUB_EVENT_NAME = 'push'
                GITHUB_REF_TYPE = 'tag'
                GITHUB_REF_NAME = 'v1.2.3'
                GITHUB_REF = 'refs/tags/v1.2.3'
                PCAI_CHECKOUT_SHA = '9999999999999999999999999999999999999999'
            }
        } | Should -Throw '*event source commit*'
        Test-Path -LiteralPath (Join-Path $TestDrive 'outputs.txt') | Should -BeFalse
    }

    # Protects: Package verification has read-only access and must succeed before publishing a tag.
    # Detects: Manual dispatch entering a release-writing job or publishing without the verified ZIP.
    # Needs: PowerShell 7, Pester 5 and workflow source. No GitHub or network access.
    # Breadcrumb: .github/workflows/release.yml package and publish jobs.
    It 'uploads the verified ZIP before the tag-only job can publish it' {
        $script:WorkflowText | Should -Match '(?m)^  workflow_dispatch:\s*$'
        $script:WorkflowText | Should -Match '(?m)^permissions: \{\}\s*$'
        $package = [regex]::Match($script:WorkflowText, '(?ms)^  package:\r?\n(?<job>.*?)(?=^  publish:)').Groups['job'].Value
        $publish = [regex]::Match($script:WorkflowText, '(?ms)^  publish:\r?\n(?<job>.*)$').Groups['job'].Value
        $package | Should -Match '(?m)^      contents: read\s*$'
        $package | Should -Not -Match 'contents: write|softprops/action-gh-release'
        $package | Should -Match '(?s)Test Release Package Install and Upgrade.*actions/upload-artifact.*if-no-files-found: error'
        $publish | Should -Match "(?m)^    if: github\.event_name == 'push' && github\.ref_type == 'tag' && needs\.package\.outputs\.release_tag != '' && needs\.package\.outputs\.artifact_id != ''\s*$"
        $publish | Should -Match '(?m)^    needs: package\s*$'
        $publish | Should -Match '(?s)artifact-ids: \$\{\{ needs\.package\.outputs\.artifact_id \}\}.*Reject a Moved Tag.*softprops/action-gh-release.*fail_on_unmatched_files: true'
        $publish | Should -Match '(?m)^          path: \$\{\{ runner\.temp \}\}/pcai-release-package\s*$'
        $publish | Should -Match '(?m)^          merge-multiple: true\s*$'
        $publish | Should -Match '(?m)^          PCAI_PACKAGE_DIR: \$\{\{ steps\.download-package\.outputs\.download-path \}\}\s*$'
        $publish | Should -Match '(?m)^          files: \$\{\{ steps\.release-zip\.outputs\.path \}\}\s*$'
    }

    # Protects: The publisher receives the exact ZIP extracted into the download directory.
    # Detects: Looking in the checkout, or proceeding when the ZIP exists only under an artifact-name directory.
    # Needs: PowerShell 7, Pester 5 and one ZIP in TestDrive; no GitHub release or tag is needed.
    # Breadcrumb: .github/workflows/release.yml Resolve Verified Package.
    It 'resolves the ZIP at the download root when nested is <Nested>' -ForEach @(
        @{ Nested = $false }
        @{ Nested = $true }
    ) {
        $downloadRoot = Join-Path $TestDrive "publisher downloads $Nested"
        $artifactRoot = if ($Nested) { Join-Path $downloadRoot 'PC-AI-1.2.3-attempt-1' } else { $downloadRoot }
        New-Item -ItemType Directory -Path $artifactRoot | Out-Null
        $payload = Join-Path $TestDrive "payload-$Nested.txt"
        Set-Content -LiteralPath $payload -Value 'verified module fixture'
        $archive = Join-Path $artifactRoot 'PC-AI-1.2.3.zip'
        Compress-Archive -LiteralPath $payload -DestinationPath $archive

        $match = [regex]::Match($script:WorkflowText, '(?ms)^      - name: Resolve Verified Package\r?\n.*?^        run: \|\r?\n(?<body>.*?)(?=^      - |\z)')
        if (-not $match.Success) { throw 'Missing verified ZIP path handoff to the release action.' }
        $resolve = [scriptblock]::Create(($match.Groups['body'].Value -replace '(?m)^          ', ''))
        $priorRoot = $env:PCAI_PACKAGE_DIR
        $priorVersion = $env:PCAI_RELEASE_VERSION
        $priorOutput = $env:GITHUB_OUTPUT
        try {
            $env:PCAI_PACKAGE_DIR = $downloadRoot
            $env:PCAI_RELEASE_VERSION = '1.2.3'
            $env:GITHUB_OUTPUT = Join-Path $TestDrive "publish-output-$Nested.txt"
            if ($Nested) {
                { & $resolve } | Should -Throw '*missing from the download directory*'
                Test-Path -LiteralPath $env:GITHUB_OUTPUT | Should -BeFalse
            } else {
                & $resolve
                Get-Content -LiteralPath $env:GITHUB_OUTPUT | Should -BeExactly "path=$archive"
            }
        } finally {
            $env:PCAI_PACKAGE_DIR = $priorRoot
            $env:PCAI_RELEASE_VERSION = $priorVersion
            $env:GITHUB_OUTPUT = $priorOutput
        }
    }
}
