# USB4 TCP hardware testing

Use the [HIL coordinator](../../Tests/Hardware/usb4_tcp_hil.py) from a trusted PC-AI checkout to qualify Windows USB4NET cables for simultaneous bidirectional TCP and to isolate one-way throughput. CI runs the [receipt controls](../../Tests/Portable/test_usb4_tcp_hil.py) and [endpoint controls](../../Tests/Portable/Test-Usb4TcpEndpoint.ps1) on Windows and Linux. The physical run needs Python 3.10+, Git, OpenSSH for remote management, and PowerShell 7 and iperf3 3.11+ on each endpoint. The examples use uv to select Python.

The [custody controls](../../Tests/Portable/usb4-tcp-hil-custody-review.json) check listener contention and the cleanup time available within the SSH deadline.
The [observation controls](../../Tests/Portable/usb4-tcp-hil-observation-review.json) cover neighbor rediscovery and directional rate sampling.
The [start-up controls](../../Tests/Portable/usb4-tcp-hil-startup-review.json) cover the per-endpoint budgets described under [Run and review](#run-and-review).

## Describe the cables

Keep the site profile and run receipts on an access-controlled local path. Use the actual Windows computer name, interface GUID, MAC and preferred IPv6 link-local address of each USB4NET adapter. `Get-NetAdapter -IncludeHidden`, `Get-NetIPAddress -AddressFamily IPv6`, and `Get-NetNeighbor -AddressFamily IPv6` provide these values. Supply a local iperf3 path on each endpoint and a free TCP port approved for the trial. The optional `management` field names a pinned SSH endpoint. Omit it when the coordinator is running on that endpoint. Management can run over an existing LAN connection. TCP measurements bind to the USB4 link-local addresses and use the live Windows interface index to scope them.

```json
{
  "schema": "pcai.usb4-tcp-hil-profile/v1",
  "edges": [{
    "id": "link-a",
    "client": {
      "host": "peer-a", "management": "operator@peer-a",
      "ip": "fe80::1", "adapter_guid": "11111111-1111-4111-8111-111111111111",
      "mac": "02-00-00-00-00-01", "iperf_path": "C:/Tools/iperf3.exe"
    },
    "server": {
      "host": "peer-b", "management": "operator@peer-b",
      "ip": "fe80::2", "adapter_guid": "22222222-2222-4222-8222-222222222222",
      "mac": "02-00-00-00-00-02", "iperf_path": "C:/Tools/iperf3.exe"
    },
    "tcp_port": 49718, "min_gbps_each_way": 1, "seconds": 3, "streams": 4
  }]
}
```

In a hub or mesh, describe each cable as a separate edge. Use a measured baseline for each edge's floor. The sample floor detects connectivity failure and is too low to qualify a 40 Gbps-class link for a throughput release. Run from a host with a stable management route and schedule the trial to avoid contention with active transfers.

If one direction misses the floor, repeat with the same ports, MTU and tool versions, then swap the `client` and `server` definitions. Record whether the slower direction follows the physical sender or the benchmark role. Keep a separate one-way native baseline to help isolate transport and benchmark effects. A combined rate can hide a failing direction.

## Isolate TCP direction and write size

Make separate private profiles for each trial on the same enrolled edge. Set the edge's `direction` to `forward` for a client send or `reverse` for a server send over the same client-initiated connection. The default `bidir` runs both directions concurrently. One-way receipts put `null` in the unmeasured direction and apply the profile floor to the measured direction. Release verification requires `bidir` on every edge.

For a write-size comparison, keep duration, stream count, endpoints, and tool hashes fixed. Compare the normal iperf3 default with one explicit `write_bytes` value per profile, such as 4096 or 16384. The admitted range is 512 to 131072 bytes. Both endpoint receipts must confirm the requested transfer direction and write size. The receipt keeps the IP MTU and, when reported, the iPerf TCP default MSS separate from the application write size. Windows may segment or offload each write into several TCP segments. Changing `write_bytes` leaves the interface and USB4 configuration intact. [iperf3 options](https://software.es.net/iperf/invoking.html)

## Run and review

From the checkout root on an authorized coordinator, use the exact reviewed Git revision and private file paths. These commands use PowerShell syntax.

```powershell
uv run --no-project python Tests/Hardware/usb4_tcp_hil.py --profile $profile --dry-run
uv run --no-project python Tests/Hardware/usb4_tcp_hil.py --profile $profile --output $receipt
uv run --no-project python Tests/Hardware/usb4_tcp_hil.py --profile $profile --verify-receipt $receipt --expected-revision $reviewedCommit
```

The receiver login needs read access to Windows Firewall's `PersistentStore`. If it needs a firewall exception, use `--allow-temporary-firewall` with a login authorized to write that store. The [Windows endpoint](../../Tests/Hardware/Invoke-PcaiUsb4TcpEndpoint.ps1) scopes its rule to the peer, adapter, executable and port and removes the exact rule on exit. A forced process or host shutdown can interrupt cleanup. The next receiver trial refuses a leftover HIL rule and reports its name for review. With the flag omitted, the receiver uses existing host policy.

**Start-up budgets.** Every endpoint receives a lifetime budget from the coordinator (`role_budget` in the [HIL coordinator](../../Tests/Hardware/usb4_tcp_hil.py)) and derives its deadlines from it, counted from its own start:

- **Ready check.** It can start polling before the listener finishes its own SSH and shell startup. Its 216 s budget covers the listener transport, cold start-up and a 30 s polling cushion.
- **Listener.** It waits for a client for whatever remains of its budget after its own start-up, less a 15 s cleanup reserve.
  - The readiness process starts alongside the listener and can finish after the listener binds. The coordinator starts the client only after readiness succeeds.
  - The listener budget covers the readiness process's full outer deadline, the client's SSH connection and session start, the client's whole budget, and the listener's cleanup reserve.
- **Client.** It runs iperf3 for the test plus 25 s.
- **Coordinator.** Its outer SSH deadline is the endpoint budget, plus the connect timeout, plus `SESSION_SECONDS` (60 s), plus 30 s for cleanup.
  - The endpoint's clock starts inside its script, so session set-up, the remote default shell and the inner `pwsh` start all fall outside the budget.
  - Gen9's default shell loads the PowerShell profile, and its tooling health logged profile loads of 40–46 s on December 1, 2026.
  - An outer deadline that fires before the listener finishes leaves its temporary firewall rule behind.

`STARTUP_SECONDS` (120 s) is the start-up allowance for each endpoint. A cold Windows endpoint spends much of it before iperf3 runs. The figures below were measured on December 1, 2026, while Gen9 was under memory pressure (about 15:57–17:11 UTC) and carbon-two was building packages, so they are upper-range values:

- **Cold queries.** The first CIM adapter and firewall queries took 10–18 s each on carbon-two and Gen9.
- **Gen9 SSH session.** It took 13–21 s for a trivial command. Connection, authentication, the default shell and the inner shell start each took several seconds.
- **Listener bind.** Summed cold queries put a listener's bind at about 50 s after launch, and one run timed out after 1 min 58 s.
- **Client arrival.** A Gen9 client started 15 s after its listener reached it 45–54 s after the listener launched.
- **Passing run.** The receipt recorded `startup_seconds` of 31.5 on Gen9 (client) and 17.7 on carbon-two (listener), plus Gen9's SSH session before its script started.

The earlier fixed deadlines broke in three ways:

- **Ready window.** The 20 s ready window expired before a cold listener bound. The run then reported only the coordinator's outer deadline.
- **Listener wait.** The flat `seconds + 45` s listener wait could expire while the client was still starting, which surfaced as a client connect timeout.
- **Leaked rule.** When the outer deadline killed a listener, its temporary firewall rule was left behind. The next run then refused to start until the rule was removed.

A listener killed during a test makes the client fail within seconds with "Connection reset by peer". It does not hang. One earlier run instead reported a client killed at its 30 s deadline. That run used a Gen9 iperf3 copy that has since been deleted, and the failure has not been reproduced.

The receipt records `startup_seconds` for each endpoint. When the ready check or the client fails, the edge error also reports why the listener stopped.

**Known limitation.** If the listener fails before readiness sees it, the coordinator waits for the separate readiness process to report failure. Its budget is 216 s inside the endpoint and 312 s with transport and exit time. If readiness fails while the listener is still running, the coordinator waits for the listener to exit and report its result.

Each trial requires reciprocal neighbor identity, an on-link route, scoped sockets, and receiver throughput above the declared floor in each direction. Both adapter counter increases must cover the measured receiver payload. Adapter counters include other traffic on the same interface, so record a quiet link when measuring performance. Any incomplete edge fails the run. Exit codes are `0` for success, `1` for a failed edge, and `2` for an invalid input or receipt. A dry run returns `Planned`.

After a replug, the endpoint resolves the enrolled GUID to the current interface
index. An empty or incomplete neighbor entry allows one bounded IPv6 echo using
the scoped USB4 source and peer addresses. The endpoint then requires a fresh
match for the enrolled neighbor IP and MAC before running iperf3. A conflicting
neighbor blocks the run. A port or hub change that presents a different hardware
identity requires refreshed enrollment evidence.

The receipt records the adapter-reported transmit and receive rates, driver,
MTU, current interface index, and Windows IPv6 identifier mode. Identifier mode
is a host-wide observation. Receiver samples span 0.75 to 1.25 seconds to compare
startup, sustained goodput and directional dips. Missing observations appear as
null or `Unknown`. Collect latency and UDP jitter separately from these TCP rates.

For release review, retain the trusted original receipt, profile, and source revision. Offline verification checks the revision and source hashes, profile, observation age, every edge, and both measured directions. Its `Verified` output reports each edge's floor and receiver rates. Capture and distribute receipts through an authenticated channel. The receipt qualifies direct Windows USB4NET TCP for the recorded conditions. Record reconnect, multi-hop, authenticated file transfers and RDMA with separate trials. See [deployment and measurement](fabric-deployment.md) for the broader release sequence and [Microsoft's USB4 throughput method](https://learn.microsoft.com/en-us/windows-hardware/design/component-guidelines/usb4-interdomain-connections#throughput-testing) for transport testing guidance.
