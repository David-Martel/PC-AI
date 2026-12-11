# Shared MCP services

One long-lived MCP server per host and server, which every agent session reaches over streamable HTTP on
127.0.0.1, in place of one stdio copy per session. The installer is
[`Register-SharedMcpServiceTask.ps1`](../../Tools/SystemScripts/Machine/Register-SharedMcpServiceTask.ps1). Its
tests, [`Register-SharedMcpServiceTask.Tests.ps1`](../../Tests/Unit/Register-SharedMcpServiceTask.Tests.ps1), pin the
task definition.

## Why

On dtm-p1gen9 (2026-12-11), 21 `memory-mcp-rs` processes (about 208 MB) shared one SQLite knowledge graph, and 8
`google-workspace-mcp` processes (about 128 MB) refreshed the same OAuth grants. The memory saving is minor. What
matters is one writer for shared state:
- one SQLite connection pool instead of 21 processes upgrading read locks against each other;
- one token refresher per Google account;
- warm caches;
- one binary to upgrade;
- no orphans when a client dies.

## Design

| Property | How |
|---|---|
| Account | The owner, `LogonType S4U`, `RunLevel Limited`. It needs no desktop or signed-in session, and it can read the owner's profile (token files, the memory store). If S4U is refused, the installer falls back to Interactive with a warning. |
| No window | [`dtm-task-run`](LAUNCHER.md) launches the server with no `--timeout`. Its kill-on-close job leaves no orphans. Logs go to `%LOCALAPPDATA%\dtm-tasks\logs\SharedMcp-<Name>.log` (rolls at 256 KB). Status and exit code go to `dtm-tasks\status\`. |
| Supervision | A Once trigger repeating every minute, indefinitely, with `MultipleInstances IgnoreNew`. A tick does nothing while the server runs, and starts it again within about a minute after it exits. There are also triggers at startup (+1 min) and logon (+30 s). |
| Lifetime | `ExecutionTimeLimit PT0S` (the 72 h default would end the service), battery flags off, `StartWhenAvailable`. |
| Network | Loopback only. Each server binds 127.0.0.1 on a fixed port. After stopping its own old instance, the installer refuses a port that is still held, even by a process running the same binary (one `google-workspace-mcp` serves several accounts). The installer disables the old definition before stopping it, so its repetition tick cannot relaunch the old binary mid-upgrade. If the port is still held or registration fails, it re-enables the old definition, so the previous version keeps running. With a port, the installer always waits for this task's own listener on the new binary, and with `-HealthPath` also for a 200. The health check counts only a listener whose parent is this task's own `dtm-task-run --name "SharedMcp-<Name>" -- "<Executable>"`. |
| Auth | Each server reads a bearer token from an owner-only file under `~\.config\shared-mcp\` (32 bytes or more; the installer never sees the value). `/mcp` requires `Authorization: Bearer`. The servers also refuse a non-loopback `Host` (DNS rebinding) and refuse browser `Origin` headers. `/health` is open and returns a constant. |
| Sessions | Stateless (no `mcp-session-id`), so a restart is invisible to clients. |
| Rollback | Before it replaces or removes a task, the installer exports the old definition to `~\.local\state\task-backups\pre-register__SharedMcp-<Name>-<guid>.xml` and reads it back. A failed backup stops the installer before the running service is touched. `-Unregister` backs up, stops and removes the task. |
| Preview | `-DryRun` prints the task action and the checks it would make, and contacts neither Task Scheduler nor the filesystem. `-h`, `--help` and `-Help` print usage. |

The task registry ([TASK_REGISTRY.md](TASK_REGISTRY.md)) is generated from a live host. The `SharedMcp-*` tasks
appear there after you regenerate it on a host that runs them.

## Servers and ports

| Task | Port | Server | Transport support |
|---|---|---|---|
| `SharedMcp-memory_mcp_rs` | 8411 | `memory-mcp-rs --stream --stateless --bind 127.0.0.1 --port 8411 --db-path ~\.claude\memory\knowledge-graph.db --auth-token-file ~\.config\shared-mcp\memory_mcp_rs.token` | memory-mcp-rs PRs #2 (IMMEDIATE writes), #3 (bearer, Host/Origin), #4 (`--stateless`) |
| `SharedMcp-codex-peer-memory` (next) | 8412 | same binary, `--db-path ~\.codex\memory\knowledge_graph.db` | same |
| `SharedMcp-google-workspace` | 8421 | `google-workspace-mcp --http 8421 --auth-token-file ~\.config\shared-mcp\google-workspace.token` | google-access PR #282 |
| `SharedMcp-google-workspace-damartel` (next) | 8422 | `... --account damartel --http 8422 ...` | same |
| `SharedMcp-google-workspace-dtmventures` | 8423 | `... --account dtmventures --http 8423 ...` | same |

Install a versioned copy of the binary, for example `~\.local\share\shared-mcp\memory-mcp-rs\<commit>\`. Do not use
a path that stdio sessions hold open, such as `~\.cargo\bin\memory-mcp-rs.exe`. Example:

Preview first with `-DryRun`, then run the same command without it:

```powershell
$exe = "$HOME\.local\share\shared-mcp\memory-mcp-rs\<commit>\memory-mcp-rs.exe"
.\Tools\SystemScripts\Machine\Register-SharedMcpServiceTask.ps1 -Name memory_mcp_rs -Executable $exe -Port 8411 `
    -ServerArgs @('--stream', '--stateless', '--bind', '127.0.0.1', '--port', '8411',
                  '--db-path', "$HOME\.claude\memory\knowledge-graph.db",
                  '--auth-token-file', "$HOME\.config\shared-mcp\memory_mcp_rs.token")
```

Create a token file once, without printing the token:

```powershell
$b = [byte[]]::new(32); [Security.Cryptography.RandomNumberGenerator]::Fill($b)
[IO.File]::WriteAllText("$HOME\.config\shared-mcp\memory_mcp_rs.token", (-join ($b | % { $_.ToString('x2') })), [Text.UTF8Encoding]::new($false))
```

## Coexistence with stdio copies

Clients move over one session at a time, so stdio copies and the shared instance run side by side for a while.

- **memory-mcp-rs.** Both open the same SQLite database in WAL mode. Before PR #2, a write began as a DEFERRED
  transaction, and its read-to-write upgrade failed at once with `database is locked`, without waiting. A test with
  6 processes x 40 writes lost 189 of 240 writes to that error; nothing was corrupted. The shared instance runs the
  fixed build. Old stdio copies keep the bug until the installed binary is updated after the merge.
  - Mixed test, the shared instance plus 3 old stdio copies: the shared instance failed 0 of 120 writes and the
    old copies failed 18 of 120. 222 writes were acknowledged and 222 stored, so none was lost.
- **google-workspace-mcp.** Token refresh takes the cross-process `CredentialLock` sidecar, so concurrent
  refreshes by a stdio copy and the shared instance do not race.

## Client switch (owner-run)

Agents must not edit `~/.claude.json` or `~/.codex/config.toml` while other sessions run. The owner switches clients
by name, so tool names (`mcp__memory_mcp_rs__*`) do not change. Each new session picks up the change; running
sessions keep their stdio copies until they end. The exact commands, the token handling and the rollback are in the
pilot report (agent-bus thread `shared-mcp-pilot`).

- **Claude Code.** Use a user-scope HTTP server with a `headersHelper`: a command that prints the request headers
  as a JSON object, so the token stays in its file and never enters `~/.claude.json`. The installed Claude Code
  binary contains MCP `headersHelper` support, which the Claude Code docs describe, and `claude mcp add-json --help` documents `-` for JSON on stdin.
  **The switch itself has not been run end to end**, because agents do not edit client config while sessions run.
  So add a canary name first, confirm it in a new session, and only then replace the stdio entry. A literal
  `--header "Authorization: Bearer ..."` also works, but it stores the token in `~/.claude.json`.

  Save the helper as `~\.config\shared-mcp\shared-mcp-header.ps1`, next to the token files:

  ```powershell
  param([Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_.-]+$')][string]$Name)
  try {
      $value = [IO.File]::ReadAllText((Join-Path $PSScriptRoot "$Name.token")).Trim()
      if ($value.Length -lt 32) { throw 'too short' }
  } catch {
      [Console]::Error.WriteLine("shared-mcp-header: no usable token file for '$Name'.")   # never the value
      exit 1
  }
  [Console]::Out.Write((@{ Authorization = "Bearer $value" } | ConvertTo-Json -Compress))
  ```

  Per the [Claude Code MCP docs](https://code.claude.com/docs/en/mcp), the helper must print one JSON object of
  headers. It has a 10 s timeout, runs on every connect and re-runs once on a 401 or 403. Run the commands below
  from a plain terminal, not inside a Claude session (`add-json -` needs v2.1.327 or later), and check each result
  with `claude mcp get <name>`. Do not pre-accept folder trust in `~/.claude.json`; user scope does not need it.

  Then, calling `claude.exe` directly so stdin reaches it unchanged:

  ```powershell
  $claude = "$HOME\.local\bin\claude.exe"
  # Absolute paths: a user-scope helper runs with cwd ~/.claude, and the shell it uses on Windows is undocumented.
  # Both paths are quoted inside the command, because the default pwsh lives under "C:\Program Files". Tested on
  # 2026-12-11 with a pwsh path containing a space, through Node's shell exec (cmd /d /s /c), Git Bash and pwsh.
  $pwsh = (Get-Command pwsh).Source -replace '\\','/'
  $script = "$($HOME -replace '\\','/')/.config/shared-mcp/shared-mcp-header.ps1"
  $helper = "`"$pwsh`" -NoLogo -NoProfile -File `"$script`""
  # ConvertTo-Json escapes the embedded quotes; never assemble the JSON by string concatenation.
  $json = @{ type = 'http'; url = 'http://127.0.0.1:8411/mcp'; headersHelper = "$helper memory_mcp_rs" } |
      ConvertTo-Json -Compress
  # 1. Canary: a new session should list memory-shared as connected, and mcp__memory-shared__read_graph should answer.
  $json | & $claude mcp add-json --scope user memory-shared -
  # 2. Only after the canary works: point the real name at the service, then drop the canary.
  & $claude mcp remove --scope user memory_mcp_rs
  $json | & $claude mcp add-json --scope user memory_mcp_rs -
  & $claude mcp remove --scope user memory-shared
  ```
- **Codex.** `codex mcp add <name> --url http://127.0.0.1:<port>/mcp --bearer-token-env-var <ENV>`. The token
  comes from an environment variable, not from the config file. Codex must start with that variable set. A
  persistent user variable keeps the token in `HKCU\Environment`, a tradeoff for the owner to decide.
- **Rollback.** Re-add the stdio definitions, kept on the host at `~\.config\shared-mcp\rollback-stdio-definitions.txt`
  (owner-only, no secrets). The services can keep running or be removed with `-Unregister`.

## Which servers stay per session

Keep one process per session for servers whose state belongs to the session:
- browsers: playwright, chrome-devtools;
- sequential-thinking, which holds per-conversation thought history;
- filesystem servers, whose allowed roots are configured per client;
- desktop-commander, which owns terminal sessions and processes.

Good next candidates hold shared state or warm caches: `codex-peer-memory`, the other Google accounts,
`git-cluster-analyzer`, `litho-qmd`, and `agent-bus-mcp` (it already has an HTTP server).

## Verify

```powershell
Invoke-WebRequest http://127.0.0.1:8411/health          # OK, no token needed
Get-ScheduledTask SharedMcp-* | Get-ScheduledTaskInfo  # LastTaskResult, NextRunTime
Get-Content "$env:LOCALAPPDATA\dtm-tasks\logs\SharedMcp-memory_mcp_rs.log" -Tail 20
```

A crash test: kill only the server's own PID (the listener on the port, whose executable is the versioned binary).
The next tick restarts it within about a minute. Pilot results: memory came back in 17 s, then 42 s; dtmventures
in 35 s. A sessionless call succeeded after each restart.
