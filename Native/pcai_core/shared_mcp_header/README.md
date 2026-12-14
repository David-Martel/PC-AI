# shared-mcp-header

Prints the `Authorization` header for a shared MCP service. MCP clients run a header helper on every connect,
and this one reads the bearer token from the service's owner-only token file. That way no client config file
and no environment variable holds the token.

## Install, build, test and run

Build and test from the workspace root, `Native/pcai_core`:

```powershell
cargo build --release -p shared_mcp_header
cargo test -p shared_mcp_header
```

The binary is `target/release/shared-mcp-header(.exe)`. Copy it to a stable per-version path, as the shared MCP
services do, and point each client at that path.

Run it:

```text
shared-mcp-header [--dir <DIR>] <SERVICE>
```

It reads `<DIR>/<SERVICE>.token`. Without `--dir`, the directory is `$SHARED_MCP_TOKEN_DIR`, and otherwise
`<home>/.config/shared-mcp`. On Windows the home is `USERPROFILE`, and elsewhere it is `HOME`.

Pass `--dir` explicitly in client configs. Some agent sessions redirect `USERPROFILE` or `HOME` to a
per-session directory, and the default would then point there.

## Contract

| Outcome | Exit | stdout | stderr |
|---|---|---|---|
| Header printed | 0 | one line: `{"Authorization":"Bearer <token>"}` | empty |
| Token file missing, unreadable or invalid | 1 | empty | one line naming the file and the rule, never the token |
| Usage error, or an unsafe service name | 2 | empty | the message and the usage text |

The helper enforces these rules on the token file:

- **Service name:** 1–64 characters from `[A-Za-z0-9_.-]`, not starting with `.`.
- **Path:** a regular file. A directory or a symbolic link is refused.
- **Size:** at most 4096 bytes.
- **Content:** after the surrounding whitespace is trimmed, at least 32 bytes of printable ASCII with no inner
  whitespace.
- **Permissions:** on Unix, mode bits for group and others must be 0 (`chmod 600`). On Windows the file's
  ACL is not checked. The shared MCP installer owns that file and restricts it.

`tests/cli_contract.rs` pins each row of the contract table and each of these rules as a black-box test.

## Client use

These examples use the memory service on port 8411:

- **Claude Code**, in `claude mcp add-json`:
  `{"type":"http","url":"http://127.0.0.1:8411/mcp","headersHelper":"<path>/shared-mcp-header.exe --dir <dir> memory_mcp_rs"}`
- **Codex**, in `config.toml` under `[mcp_servers.<name>]`:
  `url = "http://127.0.0.1:8411/mcp"` and `http_headers_helper = '<path>/shared-mcp-header.exe --dir <dir> memory_mcp_rs'`

Both clients give a helper 10 s and run it on each connect. A PowerShell helper took 1.4–3.2 s at normal load on a
development workstation, and far more when the host was saturated. This native binary is meant to keep that cost near zero.

## Why Rust

The owner's rule is that new tools are Rust. The helper sits on every MCP connect path, so it must start fast, and
it must not depend on an interpreter or a profile.
