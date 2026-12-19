# Windows fleet capabilities

`Tools/Get-PcaiMachineCapabilities.ps1` inventories Windows hardware without loading
PowerShell profiles, PC-AI native libraries, vendor tools or models. It performs
12 CIM queries, each with a three-second operation timeout by default. CIM
timeouts are provider operation limits rather than a guarantee about total wall
time during a malfunctioning Windows management stack. No stress workload runs.

```powershell
pwsh -NoLogo -NoProfile -File .\Tools\Get-PcaiMachineCapabilities.ps1 -AsJson
pwsh -NoLogo -NoProfile -File .\Tools\Get-PcaiMachineCapabilities.ps1 -IncludeRemoteManagement -AsJson
pwsh -NoLogo -NoProfile -File .\Tools\Get-PcaiMachineCapabilities.ps1 -OutputPath C:\Temp\machine-capabilities.json
pwsh -NoLogo -NoProfile -File .\Tools\Get-PcaiMachineCapabilities.ps1 -DryRun
```

`-h` and `--help` display help. Dry-run reads no profile, queries no hardware and
writes nothing, even if an output path is supplied. Existing output files need
explicit `-Force` to replace them. No environment variables, tasks, power plans
or build configuration are modified. Reports omit instance suffixes, serials,
GPU UUIDs, IP addresses and MAC addresses; vendor/product IDs remain useful for
driver matching. The report includes hostname, hardware names and driver versions.

`-IncludeRemoteManagement` adds local Remote Desktop and Intel management evidence.
The [collector](../Tools/Get-PcaiMachineCapabilities.ps1) reads the Windows RDP policy,
local listener settings and the configured port. An explicit policy value takes
precedence. An unreadable policy leaves its settings unknown. The TCP probe compares
the listener's owning process with the running Remote Desktop Services process.
Remote reachability and authentication remain `NotTested`. The added fields omit
account names, certificate subjects, process IDs and listener addresses.
[Microsoft RDP troubleshooting](https://learn.microsoft.com/en-us/windows-server/remote/remote-desktop-services/troubleshoot/rdp-error-general-troubleshooting) · [RDP port settings](https://learn.microsoft.com/en-us/windows-server/remote/remote-desktop-services/clients/change-listening-port)

For Intel AMT, the collector records local Intel Local Management Service state.
Provisioning remains `Unknown` and remote reachability remains `NotTested`. Follow
the manufacturer's deployment process to qualify a platform and out-of-band access.
The switch adds at most two bounded CIM operations and three local registry reads.
Default inventory and dry runs retain their existing scope.
[Intel AMT control modes](https://software.intel.com/sites/manageability/AMT_Implementation_and_Reference_Guide/WordDocuments/clientcontrolmodeandadmincontrolmode.htm) · [Remote management tests](../Tests/Boot/MachineCapabilities.Tests.ps1)

For a separate remote reachability check, supply a single authorized destination to
[`Connect-PcaiEndpoint`](../Modules/PC-AI.Network/Public/Connect-PcaiEndpoint.ps1).
Use the configured RDP port or the AMT TLS port documented for the target platform.
This reports the TCP connection outcome. Validate the remote service identity,
TLS trust and authentication with the appropriate client. A working Windows path
does not establish out-of-band readiness, and an AMT service can answer while
Windows is unavailable. [Intel AMT TLS guidance](https://www.intel.com/content/www/us/en/support/articles/000102462/technologies.html)

The separate Windows `Test-MachineRdpReadiness` command reports console occupancy,
membership checks, and certificate expiry. Its probe and verdict omit console
principals, group rosters and certificate subjects. An occupied or unknown console
produces a warning so the operator can confirm whether connecting would disrupt a
session. [RDP readiness runbook](windows-fleet-rdp.md) · [Readiness tests](../Tests/Unit/MachineRdpTooling.Tests.ps1)

Device presence comes from `Win32_PnPEntity.Present`, with error 45 classified as
disconnected. An old registered GPU or installed DLL never establishes current
GPU availability. A present device with status OK, error 0 and a matching current
driver is a driver candidate. CUDA, Intel compute, vendor telemetry and real
workloads still require separate validation. Missing PnP information means
unknown presence; video-controller records alone cannot establish presence.

The inventory groups Intel, NVIDIA, USB, Thunderbolt/USB4, audio/video and network
devices. Thunderbolt grouping identifies controllers by their reported names;
it does not prove a particular peripheral is routed through Thunderbolt. NIC
connection status and speed are raw provider values, not link-quality tests.

Providers report `Supported`, `SupportedNoInstances`, `Unsupported` for explicit
invalid class/namespace/not-supported errors, or `Unknown` for failures such as
access denied. Successful enumeration only confirms the provider supplied
instances. It does not validate readings or diagnose sensor health. ACPI thermal
zones are not CPU core sensors. Missing temperatures and power measurements stay
unknown; the tool never translates missing readings into healthy zero values.

Profiles and schemas live in `Config/machine-profiles/`. Expectations remain
separate from live discovery and never cause a GPU to become available. Five
Windows host profiles are shipped:

- `dtm-p1gen9`: Lenovo `21UE0010US` (Core Ultra 9 386H), interactive RAM-constrained cap of **2** local native build jobs.
- `dtm-super-nuc`: Intel `NUC13L3Kv7` (i7-1370P, Iris Xe; user-reported disconnected RTX 5060 Ti), temporary **2**-job cap while its 100 W USB-PD adapter path vs 120 W OEM reference is investigated.
- `dtm-work`: `i9-9980XE` (18C/36T, 127.7 GiB RAM, observed `NVIDIA Quadro RTX 4000`), capped at **12** native build jobs to retain headroom for AgentHub and WSL CI runners; power path remains unmeasured (`null`).
- `dtm-p1gen7`: Lenovo `21KV0014US` (Core Ultra 7 155H, 63.5 GiB RAM, observed `NVIDIA RTX 2000 Ada Generation Laptop GPU` and `Intel Arc Pro Graphics`), capped at **2** native build jobs due to low free physical RAM (`0.5–3.0 GiB`) during interactive workloads.
- `dtm-carbon-two`: Lenovo `21HMCTO1WW` (i7-1365U, 31.7 GiB RAM, `Intel Iris Xe Graphics`), capped at **4** native build jobs as a thin mobile consumer of prebuilt fleet binaries.

The NUC user statement describes an Anker fixed 20 V, 5 A adapter budget up to
100 W, with no other loads, compared with a 120 W/6 A OEM reference. This is
manual configuration, not sensed input power, voltage or a validated USB-PD
negotiation. The tool reports input watts and voltage as null. Do not use CPU
package RAPL power to estimate whole-PC input power or adapter headroom.

Build policy recommends at most two jobs on the NUC while its power path is
under investigation, and honors each host's profile cap on `dtm-p1gen9` (2),
`dtm-p1gen7` (2), `dtm-carbon-two` (4), and `dtm-work` (12). It further limits
jobs to one per four logical CPUs and one per 4 GiB of currently available
memory, with a minimum of one. Unknown CPU/memory data returns one. These are
conservative interactive policies, not benchmark results or guarantees of
stability. They are recommendations only and are never applied by the inventory
script.

Validation uses `Tests/Boot/MachineCapabilities.Tests.ps1`: realistic present,
disconnected and unknown GPU fixtures; driver disagreement; unavailable
providers; privacy exclusions; dry-run and output safety; schemas; and a bounded
real Windows smoke test. No added native component is required. The
[CIM query classifier](../Tools/Get-PcaiMachineCapabilities.ps1) reads the
`NativeErrorCode` enum to distinguish unsupported classes, namespaces and
operations from unknown failures; the error record retains numeric `StatusCode`.
The [missing-class regression control](../Tests/Boot/MachineCapabilities.Tests.ps1)
obtains a real Windows CIM missing-class exception, then exercises reporting
against the inventory fixtures. An unsupported provider supplies no sensor or
workload qualification.

`Tools/New-PcaiPowerShellRelease.ps1` generates explicit function, cmdlet and
alias exports from component manifests and literal script-only export declarations,
while retaining the unified public API and `NestedModules`. Nested components
load once during import; the umbrella no longer forces a second eager import.
Packaging is separate from deployment: generate into a temporary `OutputRoot`,
then review the umbrella manifest/module before any installed-file update. When
updating only an installed umbrella, use `SourceRoot` pointing to that installed
module's existing component tree so exports reflect those components; copying a
new repository umbrella does not upgrade installed components. This helper
installs nothing; `-DryRun`, `-WhatIf`, `-h` and `--help` are available.

For a published Windows PowerShell release, extract the ZIP and run `./Install.ps1`
from the extracted directory. The [installer](../Tools/Install-PcaiReleaseModule.ps1)
supports `-Target Documents`, `-Target LocalAppData`, and `-Target OneDrive`,
with `Documents` as the default. Use `-DryRun` to see the installation plan.
The [publisher](../Tools/Install-PcaiDevModules.ps1) stages and validates the
bundle, preserves installed `Config` settings, and retains the previous module
under `.pcai-module-backups` in the selected module directory's parent.
The publisher rejects an aliased destination or malformed installed JSON settings
before replacing the active module.

Before publishing, the [PowerShell release workflow](../.github/workflows/release.yml)
runs the [installation contract](../Tests/Integration/PowerShellReleaseInstall.Tests.ps1)
on the ZIP it will publish. The test extracts the archive, installs and upgrades
it under a temporary Windows profile path, checks retained settings and backups,
imports the module in a profile-free process, and checks that invalid installed
settings prevent an upgrade. To run the same
test locally, set `PCAI_RELEASE_ZIP` to the absolute ZIP path and run
`Invoke-Pester -Path Tests/Integration/PowerShellReleaseInstall.Tests.ps1 -CI`
with PowerShell 7 and Pester 5. See the [hash-bound contract review](../Tests/Integration/powershell-release-installer-review.json).

## Native release source

The [native Windows release workflow](../.github/workflows/release-cuda.yml)
builds the exact Git commit selected for a manual dispatch and uploads the
packages as Actions run artifacts. A release publication starts with a pushed
`vMAJOR.MINOR.PATCH` tag, with an optional SemVer prerelease. The workflow
checks the tag and commit before testing, checks the commit again for each
matrix build and rechecks the tag immediately before publication. Build and
test jobs get read-only repository access. The publication job gets write
access after the tests and all matrix builds pass.

Follow the [release signing guide](../CODE_SIGN.md) for signer, tag and artifact
checks. Run the [native release source contracts](../Tests/Unit/NativeReleaseWorkflow.Tests.ps1)
with `Invoke-Pester -Path Tests/Unit/NativeReleaseWorkflow.Tests.ps1 -CI` to
verify dispatch isolation and tag admission on PowerShell 7 with Pester 5.
These contracts exercise the workflow's source verification with local
fixtures. A live release still needs runner availability and the native
build and package results for its exact tag.

## Unsupported-provider regression review

Reviewed 2026-11-02 against integration base `816038d4` and the exact hashes below.
Hashes are SHA256 of
UTF-8 source with CRLF normalized to LF; selector hashes cover each complete
Pester `It` command. Code under test is the
[capability script](../Tools/Get-PcaiMachineCapabilities.ps1), hash
`f90ad15721c074aeb0e10678aaa02493979fd5e5d5fdccc7f5569356b1d95fb1`.

| Selector in [capability tests](../Tests/Boot/MachineCapabilities.Tests.ps1) | Selector SHA256 | Reviewer / type | Disposition |
| --- | --- | --- | --- |
| classifies a native invalid-class error as unsupported while retaining its numeric code | `2fca03f53606b872a9aa6d3130c41220c70c2a51b4ca487467e3efd46ec41ae4` | pcai_review / independent agent | keep |
| distinguishes an explicitly unsupported provider from unknown sensor health | `4bf86c1ec3791da460660c03007866363a884af461a0f266e42caa054cbd98c5` | pcai_review / independent agent | keep |

Independent review confirmed that both controls exercise the shipping classifier,
retain the numeric error evidence and refuse to infer sensor health. The focused
diagnostic run passed 47 tests; three Integration tests were not run. Reverting
to numeric-code/name comparison makes the native-error assertion fail. Updating
the older fixture models the real exception fields and permits no new hardware
qualification or configuration mutation.

The new native-error control failed against the previous classifier
(`Unknown` instead of `Unsupported`). The existing offline control now models
the real enum and numeric code instead of putting an enum name in numeric
`StatusCode`; its unsupported-provider and unknown-health assertions remain.
The actual missing-class production query returned `Unsupported`, numeric
status `5` and HRESULT `0x80041010`. These controls do not alter CIM providers.

Native deployment admission: [explicit override controls](native-override-admission.md).
