# Verifying the filesystem walks

The [replacement walk](../Native/pcai_core/pcai_core_lib/src/fs/mod.rs) can
change files. The [disk usage walk](../Native/pcai_core/pcai_core_lib/src/performance/disk.rs)
counts bytes and files. Both must follow an explicitly selected root link
without descending through links inside the tree. The [fixture helpers](../Native/pcai_core/pcai_core_lib/src/fs/walk_fixtures.rs)
construct the links, junctions and denied subtrees used by the
[recorded selectors](../Tests/Unit/walkdir-review.json).

## Descriptor budget

Both operations call `fs::bounded_walk`. Walkdir 3 defaults to keeping
directories open down the entire path. A limit of ten restores the version
2 budget per walk. Concurrent walks still share the process limit.

On Linux, run `cargo test --locked -p pcai_core_lib --lib deep_walk_counts_all_files_with_32_descriptors`
from `Native/pcai_core`. Only the child test process runs under a 32-descriptor
limit. With one byte in each of 96 nested directories, the uncapped 3.1.1
walk reported 28 bytes in 28 files. The first error was at depth 29.
Both 2.5.1 and capped 3.1.1 counted all 96. With the normal descriptor
limit all three walks counted 96. The regression tests the counting helper.
It does not cover how the public disk usage wrapper selects top-level links.

## Dependency boundary

In [the workspace](../Native/pcai_core/Cargo.toml), only `pcai_core_lib`
directly uses walkdir 3.1.1. The [lockfile](../Native/pcai_core/Cargo.lock) also
retains 2.5.1. From `Native/pcai_core`, use
`cargo tree --locked --offline -i walkdir@3.1.1` with a populated registry
to check the reverse dependencies. At [a74da4db](https://github.com/David-Martel/PC-AI/commit/a74da4dbc3f06e3730456db3a270f63937d01469)
this returned only `pcai_core_lib v0.2.0` as a direct consumer.
`pcai-perf` depends on it through the library.

The cached [3.1.1 archive](https://crates.io/crates/walkdir/3.1.1) had SHA-256
`d99cfc326f8bdfc7d9b8db9c2f02873a493eb56853f75a568893b4a9eaa843c2`,
matching the lockfile. Inside the archive, Cargo.toml declares the `cc`
build dependency for DragonFly. The build script compiles
`src/os/unix/errno-dragonfly.c` there to get a pointer to `errno`.
On the Linux and Windows hosts used here, its entry point is empty.

## Reproducing the checks

Run the [Linux workflow](../.github/workflows/linux-ci.yml) from the native
workspace with the pinned dependencies and cargo-nextest installed.

```sh
cargo clippy --workspace --all-targets --no-deps --locked -- -D warnings -A clippy::type_complexity
cargo nextest run --profile linux-ci --workspace --no-default-features --features server,ffi --locked --no-fail-fast
```

At [3017e5a1](https://github.com/David-Martel/PC-AI/commit/3017e5a19e26fc3512430e2d2cef8d5dca838383)
the [Linux job](https://github.com/David-Martel/PC-AI/actions/runs/50950720221/job/157289130433)
finished at 02:13 UTC on December 22, after the [review requesting build evidence](https://github.com/David-Martel/PC-AI/pull/616#issuecomment-7933941816).
Clippy, Nextest and doctests succeeded. Nextest reported 1,191 passes and four skips,
including pass entries for all 16 Unix walk selectors. Merging main at d5234316
left all three Rust source files byte-identical and changed the lockfile.
Require a fresh check run on the updated head.

For the two Windows junctions and privilege-sensitive fixtures, run
`cargo test --locked -p pcai_core_lib --lib -- --nocapture fs::tests:: performance::disk::tests::walk::`
on Windows. Check the output for unavailable fixtures. A fixture that
returns early can produce a pass without reaching its assertions.

The [test author's controls](https://github.com/David-Martel/PC-AI/commit/844960fa982a8fe102b4e7db79ccaeb0abea3a6f)
record passing runs with both dependency versions. Enabling link traversal
and panicking on walk errors exposed failures in the link, loop, junction
and missing-root cases. Those historical controls demonstrate sensitivity
to the traversal policy. They do not verify a new Windows build.
