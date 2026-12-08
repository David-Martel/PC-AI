# Process Lasso overlay profile validation

[New-ProcessLassoOverlay](../Modules/PC-AI.Acceleration/Public/New-ProcessLassoOverlay.ps1)
reads the [default profile](../Config/process-lasso.ai-dev-workstation.json)
from the PC-AI configuration root. The previous default walked six directories
above the command's source file. It resolved outside the checkout and ignored a
copied module's selected configuration. From a standalone module copy, set
`PCAI_ROOT` to the configuration root or pass `-ProfilePath` explicitly.

An explicit `-ProfilePath` selects its literal file, even when `PCAI_ROOT` is
invalid. The command stops before publishing an INI file if the profile cannot
be read, contains invalid JSON or lacks a `processClasses` object.

Run the [overlay tests](../Tests/Unit/ProcessLassoOverlay.Tests.ps1) from the
checkout with PowerShell 7 and Pester 5 or later.

```powershell
Invoke-Pester -Path Tests/Unit/ProcessLassoOverlay.Tests.ps1 -CI
```

The three source and copied-module default tests failed on the previous
resolver. The explicit-profile control passed and compared the returned INI
with the written file. After correcting root discovery, three invalid-input
controls still detected an empty INI written under PowerShell's default
`Continue` error preference. The controls now assert failed execution and
absence of an output file for each input.

All fixture I/O stays in Pester's temporary directory. The tests invoke the
exported command in fresh profile-free shells from an unrelated working
directory. The Windows cohort passed all 15 overlay and copied runtime tests.
All seven overlay tests also passed under WSL. The
[review register](../Tests/Unit/process-lasso-overlay-review.json) binds the
independent review to the source and test hashes. See the
[boot and responsiveness backlog](../boot.TODO.md#process-lasso-overlay-generation)
for workstation policy and deployment work.
