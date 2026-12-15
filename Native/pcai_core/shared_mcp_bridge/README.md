# shared-mcp-bridge

A stdio MCP server that forwards each message to a shared streamable-HTTP MCP service. It adds a bearer token
that it reads from the service's owner-only token file.

It is for MCP clients that can launch a stdio server but cannot send an `Authorization` header without the literal
token in their config. For example, a client that does not expand environment variables in remote-server `headers`
would send `Bearer ${VAR}` as written.

The token is read and checked by the same code as [`shared-mcp-header`](../shared_mcp_header/README.md). It never
appears in argv, the environment, or a log line.

## Install, build, test and run

Build and test from the workspace root, `Native/pcai_core`:

```powershell
cargo build --release -p shared_mcp_bridge
cargo test -p shared_mcp_bridge
# Startup and round-trip timing against the in-process mock service:
cargo test --release -p shared_mcp_bridge -- --ignored --nocapture timing
```

Run it:

```text
shared-mcp-bridge [--dir <DIR>] [--timeout-secs <N>] <SERVICE> <URL>
```

- **Token file:** `<DIR>/<SERVICE>.token`. Without `--dir`, the directory is `$SHARED_MCP_TOKEN_DIR`, and
  otherwise `<home>/.config/shared-mcp`. Pass `--dir` explicitly in client configs, because some agent sessions
  redirect the home directory.
- **URL:** it must be `http://` on a loopback host: `127.0.0.1`, `::1` or `localhost`. The token is sent without
  TLS, so the bridge refuses any other host, and it refuses `https://`.
- **Timeout:** `--timeout-secs` bounds each request. The default is 300 s, because a tool call can be slow.

An example stdio entry for a client's MCP config, where the client launches the bridge:

```json
{ "mcpServers": { "memory": {
    "command": "<install-dir>/shared-mcp-bridge.exe",
    "args": ["--dir", "<token-dir>", "memory_mcp_rs", "http://127.0.0.1:<port>/mcp"] } } }
```

## Contract

| Outcome | Exit | stdout | stderr |
|---|---|---|---|
| stdin closed; all requests finished; session closed | 0 | the forwarded JSON-RPC messages, one per line | only diagnostics |
| Token file missing or unusable, checked before stdin is read | 1 | empty | one line naming the file and the rule |
| Usage error, unsafe service name, or a URL that is not loopback `http://` | 2 | empty | the message and the usage text |
| The service rejected the token (HTTP 401 or 403) | 3 | a JSON-RPC error (code -32001) for that request | a line saying so, without the token |

How it handles messages:
- **Each stdin line** is one JSON-RPC message, POSTed with `Accept: application/json, text/event-stream`.
  Ordering is part of the contract. Notifications, client responses and `initialize` are forwarded one at a time on
  the reading thread, so `notifications/initialized` has been answered before the next line (for example
  `tools/list`) is read, and a stateful service never sees a request before its initialization. Every other request
  runs on its own thread, so a slow tool call does not hold up a later request. A `notifications/cancelled` also runs
  on its own thread but is sent only after the request it names has started sending (plus a 100 ms grace for the
  connect and write), so a cancel cannot overtake its call.
- **Responses:** a JSON body is written out as one line. In an event stream, each event's `data`, joined across
  lines, is written as one line, once the event's blank line has arrived; a fragment cut off at the end of the stream
  is discarded, never forwarded. A notification answered with `202 Accepted` produces no output.
- **A request is always answered.** If the event stream times out, fails while being read, or ends without a response
  carrying the request's id, or the service answers `200 OK` with an empty body, the request gets a JSON-RPC error
  (code -32000) naming the failure. A response that already arrived is never followed by a second reply.
- **Session and protocol:** the `Mcp-Session-Id` header and the `protocolVersion` from `initialize` are sent on
  every later request. On exit the session is closed with `DELETE`.
- **When the service is unreachable or answers another HTTP error,** the request gets a JSON-RPC error (code
  -32000) and the bridge keeps running. A supervised service that restarts then serves the next request.
- **A stdin line that is not JSON** gets a JSON-RPC parse error (code -32700).
- **Not handled:** a server-initiated `GET` event stream, which the stateless shared services do not use. A
  rotated token is not picked up mid-session; it takes effect when the client restarts the bridge.

`tests/bridge_contract.rs` pins every row of the contract table against an in-process mock service that enforces
the token. It includes a no-token control request, which shows that the mock really refuses requests without the
token. A second mode of the mock enforces the MCP lifecycle (it refuses requests until it has processed
`notifications/initialized`, which takes 300 ms) and records the order of the requests it received; the ordering
tests use it, with a raw early request as the control that proves it refuses. The failure tests (truncated, stalled
and broken event streams, an event stream with no response, an empty `200`) each send a complete event stream
afterwards as the positive control.

## Why Rust

The owner's rule is that new tools are Rust. The bridge also sits between every request and its response, so it
must not depend on an interpreter.
