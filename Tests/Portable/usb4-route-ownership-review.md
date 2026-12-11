# USB4 route ownership controls

The [portable controls](Test-Usb4RouteOwnership.ps1) execute the production route-withdrawal setup and loop with bounded fixtures. Mocked deletion and CIM readback record intended calls. Withdrawal requires positive membership in the current USB4 interface inventory, including when that inventory is empty.

Current controls pass for empty inventory, a foreign interface, a positively inventoried interface with exact prefix, WhatIf, default-route exclusion and non-PC-AI-prefix exclusion. The original d5b5eda loop fails the first selector: it calls the mock deletion on foreign interface999 with an empty USB4 inventory and reports Executed=true. This is a real planner defect; no real network route was deleted. The positive owned-interface case prevents an unconditional no-op repair from receiving a pass; WhatIf checks actual ShouldProcess behavior.

Related [query controls](usb4-route-query-review.md) distinguish verification-query failure from legitimate absence after deletion. Together the source guards stop unowned deletion and false success reporting, with actual host mutation still held for separate HIL acceptance.

The follow-up fixture executes the production prefix setup and withdrawal loop.
At `6876e2c7`, the original matcher passed seven controls before rejecting an
owned route whose registry used padded hextets. The revised fixture passes all
nine groups, including compressed addresses, legacy `ipam.ulaPrefix`, explicit
precedence, and exclusion of the default range and non-host routes. Independent
review also forced the production setup to use the default prefix and confirmed
that the fixture caught that change. The [review register](usb4-route-ownership-review.json)
binds the exact source and test files.

The [native route guards](../../Native/pcai_core/pcai_tb_cli/src/lifecycle.rs)
parse each IPv6 host route and compare it with the validated registry `/48`.
The four focused Rust tests cover equivalent spellings, adjacent address space,
invalid addresses and non-host routes, and the existing IPv4 boundary. The
[native review register](../../Native/pcai_core/pcai_tb_cli/tests/example-config-review.json)
records the corresponding source hashes and review.
