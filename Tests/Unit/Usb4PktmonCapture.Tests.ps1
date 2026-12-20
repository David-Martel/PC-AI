BeforeAll {
    $repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
    . (Join-Path $repoRoot 'Tools/SystemScripts/Networking/Invoke-Usb4PktmonCapture.ps1')
}

Describe 'USB4 Pktmon capture planning is inert' {
    BeforeEach {
        Mock Test-Usb4PktmonAdministrator { throw 'Planning must not check administrator state.' }
        Mock Invoke-Usb4PktmonNative { throw 'Planning must not start native processes.' }
        Mock New-Item { throw 'Planning must not create directories.' }
        Mock Add-Content { throw 'Planning must not write native logs.' }
        Mock Start-Sleep { throw 'Planning must not sleep.' }
    }
    It 'returns a default plan without an output directory or any effects' {
        $result = Invoke-Usb4PktmonCaptureMain
        $result.State | Should -Be 'Planned'
        $result.Applied | Should -BeFalse
        $result.ReportDirectory | Should -BeNullOrEmpty
        $result.PacketSize | Should -Be 128
        $result.CaptureType | Should -Be 'all'
        $result.ConvertToPcapng | Should -BeFalse
        $result.Commands.PSObject.Properties.Name | Should -Not -Contain 'Convert'
        Should -Invoke Invoke-Usb4PktmonNative -Times 0
        Should -Invoke Start-Sleep -Times 0
        Should -Invoke New-Item -Times 0
        Should -Invoke Add-Content -Times 0
    }
    It 'DryRun suppresses Apply including all direct file writes' {
        $directory = Join-Path $TestDrive 'dryrun'
        $result = Invoke-Usb4PktmonCaptureMain -Directory $directory -EnableApply -IsDryRun
        $result.Applied | Should -BeFalse
        Test-Path -LiteralPath $directory | Should -BeFalse
        Should -Invoke Invoke-Usb4PktmonNative -Times 0
        Should -Invoke Test-Usb4PktmonAdministrator -Times 0
        Should -Invoke Start-Sleep -Times 0
        Should -Invoke New-Item -Times 0
        Should -Invoke Add-Content -Times 0
    }
    It 'WhatIf suppresses Apply including direct writes and sleep' {
        $directory = Join-Path $TestDrive 'whatif'
        $result = Invoke-Usb4PktmonCaptureMain -Directory $directory -EnableApply -WhatIf
        $result.Applied | Should -BeFalse
        Test-Path -LiteralPath $directory | Should -BeFalse
        Should -Invoke Invoke-Usb4PktmonNative -Times 0
        Should -Invoke Test-Usb4PktmonAdministrator -Times 0
        Should -Invoke Start-Sleep -Times 0
        Should -Invoke New-Item -Times 0
    }
    It 'rejects duration, size, packet size, and component ID outside bounded limits' {
        { Invoke-Usb4PktmonCaptureMain -Seconds 0 } | Should -Throw
        { Invoke-Usb4PktmonCaptureMain -Seconds 61 } | Should -Throw
        { Invoke-Usb4PktmonCaptureMain -Megabytes 15 } | Should -Throw
        { Invoke-Usb4PktmonCaptureMain -Megabytes 257 } | Should -Throw
        { Invoke-Usb4PktmonCaptureMain -SizeBytes 0 } | Should -Throw
        { Invoke-Usb4PktmonCaptureMain -SizeBytes 63 } | Should -Throw
        { Invoke-Usb4PktmonCaptureMain -SizeBytes 1515 } | Should -Throw
        { Invoke-Usb4PktmonCaptureMain -TargetComponentId 0 } | Should -Throw
        { Invoke-Usb4PktmonCaptureMain -TargetComponentId 65536 } | Should -Throw
    }
    It 'supports literal --help without producing a capture plan' {
        $help = & (Join-Path $repoRoot 'Tools/SystemScripts/Networking/Invoke-Usb4PktmonCapture.ps1') --help
        $help.Synopsis | Should -Match 'Capture bounded Windows Packet Monitor'
        $help.PSObject.Properties.Name | Should -Not -Contain 'Applied'
        Should -Invoke Invoke-Usb4PktmonNative -Times 0
    }
    It 'executes the actual default and Apply DryRun entrypoints without side effects' {
        $defaultResult = & (Join-Path $repoRoot 'Tools/SystemScripts/Networking/Invoke-Usb4PktmonCapture.ps1')
        $defaultResult.State | Should -Be 'Planned'
        $defaultResult.Applied | Should -BeFalse

        $directory = Join-Path $TestDrive 'entrypointdry'
        $dryResult = & (Join-Path $repoRoot 'Tools/SystemScripts/Networking/Invoke-Usb4PktmonCapture.ps1') -ReportDirectory $directory -Apply -DryRun
        $dryResult.State | Should -Be 'Planned'
        $dryResult.Applied | Should -BeFalse
        Test-Path -LiteralPath $directory | Should -BeFalse
        Should -Invoke Invoke-Usb4PktmonNative -Times 0
        Should -Invoke New-Item -Times 0
        Should -Invoke Start-Sleep -Times 0
    }
    It 'builds exact bounded Windows pktmon arguments for default and targeted drop capture' {
        $defaultPlan = Invoke-Usb4PktmonCaptureMain -Directory $TestDrive -Seconds 3 -Megabytes 32
        ($defaultPlan.Commands.Start.Arguments -join ' ') |
            Should -Be ("start --capture --comp nics --type all --pkt-size 128 --file-name $($defaultPlan.Paths.Etl) --file-size 32 --log-mode circular")
        foreach ($path in $defaultPlan.Paths.PSObject.Properties.Value) {
            [IO.Path]::GetDirectoryName($path) | Should -Be ([IO.Path]::GetFullPath($TestDrive))
        }

        $targeted = Invoke-Usb4PktmonCaptureMain -Directory $TestDrive -TargetComponentId 42 -CaptureMode Drop -SizeBytes 256 -EnableConvertToPcapng
        ($targeted.Commands.Start.Arguments -join ' ') |
            Should -Be ("start --capture --comp 42 --type Drop --pkt-size 256 --file-name $($targeted.Paths.Etl) --file-size 64 --log-mode circular")
        ($targeted.Commands.Convert.Arguments -join ' ') |
            Should -Be ("etl2pcap $($targeted.Paths.Etl) --out $($targeted.Paths.Pcapng) --drop-only --component-id 42")
    }
}

Describe 'USB4 Pktmon application and safety guards' {
    BeforeEach {
        $script:pktmonCalls = [Collections.Generic.List[object]]::new()
        $script:pktmonStatusOutput = 'Packet Monitor is not running.'
        $script:pktmonFailureStep = ''
        $script:pktmonEmptyEtl = $false
        $script:pktmonEmptyPcapng = $false
        $script:pktmonEtlPath = ''
        Mock Test-Usb4PktmonAdministrator { $true }
        Mock Start-Sleep {}
        Mock Invoke-Usb4PktmonNative {
            param($FilePath, $Arguments, $WorkingDirectory)
            $script:pktmonCalls.Add([pscustomobject]@{ FilePath = $FilePath; Arguments = $Arguments; WorkingDirectory = $WorkingDirectory })
            $step = $Arguments[0]
            if ($step -eq 'start') {
                $idx = [Array]::IndexOf($Arguments, '--file-name')
                $script:pktmonEtlPath = $Arguments[$idx + 1]
            }
            if ($step -eq $script:pktmonFailureStep) {
                return [pscustomobject]@{ ExitCode = 5; StandardOutput = ''; StandardError = "controlled $step failure" }
            }
            if ($step -eq 'status') {
                return [pscustomobject]@{ ExitCode = 0; StandardOutput = $script:pktmonStatusOutput; StandardError = '' }
            }
            if ($step -eq 'stop' -and -not $script:pktmonEmptyEtl) {
                [IO.File]::WriteAllBytes($script:pktmonEtlPath, [byte[]]@(1, 2, 3, 4))
            }
            if ($step -eq 'etl2pcap' -and -not $script:pktmonEmptyPcapng) {
                $outIdx = [Array]::IndexOf($Arguments, '--out')
                [IO.File]::WriteAllBytes($Arguments[$outIdx + 1], [byte[]]@(10, 20, 30, 40))
            }
            return [pscustomobject]@{ ExitCode = 0; StandardOutput = "$step succeeded"; StandardError = '' }
        }
    }
    It 'runs status,start,stop in order and keeps artifacts in the supplied directory' {
        $directory = Join-Path $TestDrive 'capture'
        $result = Invoke-Usb4PktmonCaptureMain -Directory $directory -Seconds 2 -EnableApply
        $result.Applied | Should -BeTrue
        $result.State | Should -Be 'Captured'
        @($script:pktmonCalls | ForEach-Object { $_.Arguments[0] }) -join ',' | Should -Be 'status,start,stop'
        (Get-Content -LiteralPath $result.Paths.NativeLog).Count | Should -Be 3
        Should -Invoke Start-Sleep -Times 1 -ParameterFilter { $Seconds -eq 2 }
    }
    It 'runs status,start,stop,etl2pcap when ConvertToPcapng is requested' {
        $directory = Join-Path $TestDrive 'convert'
        $result = Invoke-Usb4PktmonCaptureMain -Directory $directory -Seconds 1 -EnableConvertToPcapng -EnableApply
        $result.Applied | Should -BeTrue
        $result.State | Should -Be 'Captured'
        @($script:pktmonCalls | ForEach-Object { $_.Arguments[0] }) -join ',' | Should -Be 'status,start,stop,etl2pcap'
        Test-Path -LiteralPath $result.Paths.Pcapng -PathType Leaf | Should -BeTrue
    }
    It 'refuses to start or stop when another pktmon session is already running' {
        $script:pktmonStatusOutput = 'Packet Monitor is running. Trace file: C:\existing.etl'
        $directory = Join-Path $TestDrive 'alreadyrunning'
        { Invoke-Usb4PktmonCaptureMain -Directory $directory -EnableApply } | Should -Throw '*already running*'
        @($script:pktmonCalls | ForEach-Object { $_.Arguments[0] }) -join ',' | Should -Be 'status'
        Should -Invoke Start-Sleep -Times 0
    }
    It 'requires explicit directory and elevation before writes' {
        { Invoke-Usb4PktmonCaptureMain -EnableApply } | Should -Throw '*explicit ReportDirectory*'
        Mock Test-Usb4PktmonAdministrator { $false }
        $directory = Join-Path $TestDrive 'notadmin'
        { Invoke-Usb4PktmonCaptureMain -Directory $directory -EnableApply } | Should -Throw '*elevated*'
        Test-Path -LiteralPath $directory | Should -BeFalse
        Should -Invoke Invoke-Usb4PktmonNative -Times 0
    }
    It 'refuses to overwrite an existing artifact path or use a file as ReportDirectory' {
        $directory = Join-Path $TestDrive 'overwrite'
        $null = New-Item -ItemType Directory -Path $directory
        Mock New-Usb4PktmonSessionId { '0123456789abcdef0123456789abcdef' }
        Mock Invoke-Usb4PktmonNative { throw 'Should not reach pktmon.' }
        $existingLog = Join-Path $directory 'pcai-usb4-pktmon-0123456789abcdef0123456789abcdef.native.jsonl'
        [IO.File]::WriteAllText($existingLog, 'existing')
        { Invoke-Usb4PktmonCaptureMain -Directory $directory -EnableApply } | Should -Throw '*Refusing to overwrite existing artifact*'
        Should -Invoke Invoke-Usb4PktmonNative -Times 0

        $fileAsDir = Join-Path $TestDrive 'not-a-dir.txt'
        [IO.File]::WriteAllText($fileAsDir, 'file')
        { Invoke-Usb4PktmonCaptureMain -Directory $fileAsDir -EnableApply } | Should -Throw '*ReportDirectory is a file*'
    }
    It 'stops capture in finally when Start-Sleep fails and skips stop on unowned start failure' {
        Mock Start-Sleep { throw 'controlled wait failure' }
        { Invoke-Usb4PktmonCaptureMain -Directory (Join-Path $TestDrive 'waitfailed') -EnableConvertToPcapng -EnableApply } | Should -Throw '*controlled wait failure*'
        @($script:pktmonCalls | ForEach-Object { $_.Arguments[0] }) -join ',' | Should -Be 'status,start,stop'

        $script:pktmonCalls.Clear()
        Mock Start-Sleep {}
        $script:pktmonFailureStep = 'start'
        { Invoke-Usb4PktmonCaptureMain -Directory (Join-Path $TestDrive 'startfailed-unowned') -EnableConvertToPcapng -EnableApply } | Should -Throw '*controlled start failure*'
        @($script:pktmonCalls | ForEach-Object { $_.Arguments[0] }) -join ',' | Should -Be 'status,start,status'

        $script:pktmonCalls.Clear()
        Mock Invoke-Usb4PktmonNative {
            param($FilePath, $Arguments, $WorkingDirectory)
            $script:pktmonCalls.Add([pscustomobject]@{ FilePath = $FilePath; Arguments = $Arguments; WorkingDirectory = $WorkingDirectory })
            $step = $Arguments[0]
            if ($step -eq 'start') {
                $idx = [Array]::IndexOf($Arguments, '--file-name')
                $script:pktmonEtlPath = $Arguments[$idx + 1]
                return [pscustomobject]@{ ExitCode = 5; StandardOutput = ''; StandardError = 'controlled partial start failure' }
            }
            if ($step -eq 'status' -and $script:pktmonCalls.Count -eq 1) {
                return [pscustomobject]@{ ExitCode = 0; StandardOutput = 'Packet Monitor is not running.'; StandardError = '' }
            }
            if ($step -eq 'status') {
                return [pscustomobject]@{ ExitCode = 0; StandardOutput = "Packet Monitor is running. Trace file: $($script:pktmonEtlPath)"; StandardError = '' }
            }
            return [pscustomobject]@{ ExitCode = 0; StandardOutput = "$step succeeded"; StandardError = '' }
        }
        { Invoke-Usb4PktmonCaptureMain -Directory (Join-Path $TestDrive 'startfailed-owned') -EnableConvertToPcapng -EnableApply } | Should -Throw '*controlled partial start failure*'
        @($script:pktmonCalls | ForEach-Object { $_.Arguments[0] }) -join ',' | Should -Be 'status,start,status,stop'
    }
    It 'surfaces stop failure without running etl2pcap' {
        $script:pktmonFailureStep = 'stop'
        { Invoke-Usb4PktmonCaptureMain -Directory (Join-Path $TestDrive 'stopfailed') -EnableConvertToPcapng -EnableApply } | Should -Throw '*controlled stop failure*'
        @($script:pktmonCalls | ForEach-Object { $_.Arguments[0] }) -join ',' | Should -Be 'status,start,stop'
    }
    It 'rejects empty ETL and empty pcapng outputs' {
        $script:pktmonEmptyEtl = $true
        { Invoke-Usb4PktmonCaptureMain -Directory (Join-Path $TestDrive 'emptyetl') -EnableConvertToPcapng -EnableApply } | Should -Throw '*nonempty ETL*'
        @($script:pktmonCalls | ForEach-Object { $_.Arguments[0] }) -join ',' | Should -Be 'status,start,stop'

        $script:pktmonEmptyEtl = $false
        $script:pktmonEmptyPcapng = $true
        { Invoke-Usb4PktmonCaptureMain -Directory (Join-Path $TestDrive 'emptypcapng') -EnableConvertToPcapng -EnableApply } | Should -Throw '*nonempty pcapng*'
    }
}
