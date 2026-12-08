#Requires -Version 7.0

BeforeAll {
    $script:WorkflowText = Get-Content -LiteralPath (Join-Path $PSScriptRoot '../../.github/workflows/gitops-contracts.yml') -Raw
    $script:PesterSha256 = '4A27904C6814A5FBE4758F8E49861F6A1994AEE77B71165A5C43C0371BA6C580'
}

Describe 'GitOps Pester bootstrap' -Tag 'Unit', 'Portable' {
    # Protects: The exact job-local package can be staged with no registered PSGallery repository.
    # Detects: A missing or repository-dependent bootstrap, an unchecked package, or a wrong archive layout.
    # Needs: PowerShell 7, Pester 5 and an isolated test archive. The HTTP download is mocked.
    # Breadcrumb: .github/workflows/gitops-contracts.yml Stage pinned Pester.
    It 'stages <Case> and publishes a manifest only after validation' -ForEach @(
        @{ Case = 'a verified module archive'; HasManifest = $true; CorrectDigest = $true; Failure = '' }
        @{ Case = 'changed package bytes'; HasManifest = $true; CorrectDigest = $false; Failure = '*SHA-256 mismatch*' }
        @{ Case = 'a package without the module manifest'; HasManifest = $false; CorrectDigest = $true; Failure = '*Pester manifest*' }
    ) {
        $match = [regex]::Match($script:WorkflowText, '(?ms)^      - name: Stage pinned Pester\r?\n.*?^        run: \|\r?\n(?<body>.*?)(?=^      - |\z)')
        if (-not $match.Success) { throw 'Missing direct bootstrap for runners without a registered PSGallery.' }
        $run = $match.Groups['body'].Value -replace '(?m)^          ', ''
        $run | Should -Match ([regex]::Escape($script:PesterSha256))

        $caseRoot = Join-Path $TestDrive $Case
        $files = Join-Path $caseRoot 'archive-source'
        $runnerTemp = Join-Path $caseRoot 'runner-scratch'
        New-Item -ItemType Directory -Path $files, $runnerTemp | Out-Null
        $fixtureFile = if ($HasManifest) { 'Pester.psd1' } else { 'Pester.nuspec' }
        Set-Content -LiteralPath (Join-Path $files $fixtureFile) -Value '@{ ModuleVersion = "5.7.1" }'
        $script:PesterFixtureArchive = Join-Path $caseRoot 'fixture.zip'
        [IO.Compression.ZipFile]::CreateFromDirectory($files, $script:PesterFixtureArchive)
        $fixtureHash = (Get-FileHash -LiteralPath $script:PesterFixtureArchive -Algorithm SHA256).Hash
        $expectedHash = if ($CorrectDigest) { $fixtureHash } else { '0' * 64 }
        $bootstrap = [scriptblock]::Create($run.Replace($script:PesterSha256, $expectedHash))

        Mock Save-Module { throw "Unable to find repository 'PSGallery'." }
        Mock Invoke-WebRequest { Copy-Item -LiteralPath $script:PesterFixtureArchive -Destination $OutFile }
        $priorTemp = $env:RUNNER_TEMP
        $priorOutput = $env:GITHUB_OUTPUT
        try {
            $env:RUNNER_TEMP = $runnerTemp
            $env:GITHUB_OUTPUT = Join-Path $caseRoot 'outputs.txt'
            if ($Failure) {
                { & $bootstrap } | Should -Throw $Failure
                Test-Path -LiteralPath $env:GITHUB_OUTPUT | Should -BeFalse
                if (-not $CorrectDigest) {
                    @(Get-ChildItem -LiteralPath $runnerTemp -Recurse -Filter 'Pester.psd1').Count | Should -Be 0
                }
            } else {
                & $bootstrap
                $output = Get-Content -LiteralPath $env:GITHUB_OUTPUT
                $output | Should -Match '^manifest='
                $manifest = $output.Substring('manifest='.Length)
                ([IO.Path]::GetRelativePath($runnerTemp, $manifest)) | Should -Match '^gitops-pester-[0-9a-f]{32}[/\\]Pester[/\\]5\.7\.1[/\\]Pester\.psd1$'
                Test-Path -LiteralPath $manifest -PathType Leaf | Should -BeTrue
            }
            Should -Invoke Save-Module -Exactly -Times 0
            Should -Invoke Invoke-WebRequest -Exactly -Times 1 -ParameterFilter {
                [string]$Uri -ceq 'https://www.powershellgallery.com/api/v2/package/Pester/5.7.1'
            }
        } finally {
            $env:RUNNER_TEMP = $priorTemp
            $env:GITHUB_OUTPUT = $priorOutput
        }
    }
}
