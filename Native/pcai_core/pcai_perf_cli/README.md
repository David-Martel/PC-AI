# Native performance CLI

From the PC-AI repository root:

```powershell
rustup toolchain install stable
cargo build --locked --manifest-path Native/pcai_core/Cargo.toml -p pcai-perf
cargo test --locked --manifest-path Native/pcai_core/Cargo.toml -p pcai-perf
cargo run --locked --manifest-path Native/pcai_core/Cargo.toml -p pcai-perf -- stale-build-report --repo C:/codedev/PC-AI --workspace Native/pcai_core
```

The [stale build report](src/stale_build_report.rs) measures one `target/` tree
in an explicit Git checkout. Use `--workspace` to select a nested workspace
by its relative path, or omit it for a root workspace. The workspace manifest
must be tracked at HEAD. The command checks Git tracking and ignore state
for that workspace's target, then compares the checkout HEAD commit and newest regular-file write to a
30-day cutoff. Use `--min-age-days` to select a different cutoff. Output is one
JSON object on standard output. Git, metadata and redirection errors terminate
with an empty standard output and an error on standard error.

`observedStale` means both timestamp observations are older than the cutoff.
The size is logical bytes per file entry, including each hardlink name.
Evaluate open processes, uncommitted work, hardlink custody and recoverability
separately before using the inventory in any cleanup decision. The command
inspects ordinary files and directories and refuses observed links and Windows
reparse points. It bounds work to 200,000 entries and 64 directory levels.

The [CLI tests](tests/stale_build_report.rs) use disposable Git repositories and
synthetic artifacts. The [review record](tests/stale-build-report-review.json)
binds the selectors to their reviewed source. For the original proposal and
fleet measurements, see [PC-AI #507](https://github.com/David-Martel/PC-AI/pull/507).
