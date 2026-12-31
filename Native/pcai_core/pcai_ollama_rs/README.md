# Native Ollama runner

From the repository root:

```powershell
rustup toolchain install stable
cargo build --locked --manifest-path Native/pcai_core/Cargo.toml -p pcai-ollama-rs
cargo test --locked --manifest-path Native/pcai_core/Cargo.toml -p pcai-ollama-rs
cargo run --locked --manifest-path Native/pcai_core/Cargo.toml -p pcai-ollama-rs -- health --config Config/llm-config.json
```

The [runner](src/main.rs) reads a request file for `chat`. Its assistant
`toolCalls` are flat objects with `name`, `arguments`, and optional `id` and
`index`. Tool messages accept optional `toolCallId` and `toolName`. The
snake-case spellings `tool_call_id` and `tool_name` also work for these two
fields.

When the Ollama response includes call IDs, the runner sends each ID with the
tool result it identifies. Returned `toolCalls` and `executedTools` preserve the
call ID and function index when present. The runner omits absent metadata, so
ID-less responses retain their existing shape. Each tool invocation owns its
arguments file for the duration of the call. On Unix the runner creates that
file inside a directory private to the current user.

The model picks the tools, so the runner starts only those that the
[tool catalog](../../../Config/pcai-tools.json) marks `"read_only": true`. Every
other call, also of an unknown tool, is returned in `proposedTools`, and the
model is told that it did not run
([how to add a mark](../../../ARCHITECTURE.md#extending-tool-coverage)).

The [Rust selectors](src/main.rs) check caller metadata, concurrent echo tool
invocations, and the local HTTP continuation after two same-name calls. The
continuation test uses a typed synthetic catalog and leaves production catalog
loading outside its scope. A separate Unix selector checks private directory
permissions and cleanup. The echo and continuation tests require PowerShell 7
and loopback access. The package test runs within the
[Linux workspace CI](../../../.github/workflows/linux-ci.yml). The
[test register](tests/tool-identity-review.json) records source and selector hashes.
