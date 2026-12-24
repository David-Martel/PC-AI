# Relays in `pcai-tb connect`: `--via`

`pcai-tb connect` is the ssh `ProxyCommand` described in [fleet SSH resolution](ssh-resolution.md): it races a host's
USB4, LAN and tailnet addresses and relays the first one whose host key matches the pins. `--via` adds a fourth path
class, used when the direct USB4 and LAN paths fail: reach the host **through another fleet host**.

Code: [`ssh_relay.rs`](../../Native/pcai_core/pcai_tb_cli/src/ssh_relay.rs) (relay class) and
[`ssh_connect.rs`](../../Native/pcai_core/pcai_tb_cli/src/ssh_connect.rs) (`run_connect`). Test review register:
[`tests/ssh-relay-review.json`](../../Native/pcai_core/pcai_tb_cli/tests/ssh-relay-review.json).

## Install, build, test, run

```powershell
# Build and test (CargoTools, from Native/pcai_core)
Import-Module CargoTools; Invoke-CargoWrapper test --package pcai-tb --lib ssh_relay

# Run: which path would be used, as JSON (no session)
pcai-tb connect example-target --via example-relay --resolve-only -v
# As an ssh ProxyCommand
ssh -o ProxyCommand="pcai-tb connect example-target --port %p --via example-relay --via example-other:lan" example-target
```

## Why

A fleet with point-to-point USB4 cables has paths the direct race cannot see. If this host reaches host B over the LAN
and B is cabled to host C, then C is reachable through B over the cable even when C's own LAN path is down. Before
`--via`, `connect` went straight from a failed LAN race to the tailnet. [`pcai-tb fabric routes`](fabric-routes.md)
finds such relays from the fleet inventory and link observations; `--via` is how they are dialled.

## Order and budgets

With at least one `--via` the selection runs in phases (`phase_plan`):

1. **Direct USB4 and LAN** race, at most `--direct-budget-ms` (default 15000);
2. **relays**, in the order given, each at most `--relay-timeout-ms` (default 15000);
3. **the tailnet**, with whatever is left of `--deadline-ms` (default 50000).

This is the owner's route order at home: USB4, LAN, jump, tailnet last. Away from home the order is USB4, tailnet,
jump: `--location away` moves the tailnet before the relays. Without the flag, the `PCAI_FLEET_LOCATION` environment
variable (`home` or `away`; unset means home) decides, which is how the generated ssh config follows a roaming host.
It is read only when `--via` is given, so a mistyped value fails only relayed connections. A roaming host that cannot reach the relays' LANs
then pays for none of them. A host-to-tailnet selection took 4.1 s away against 8.3 s with the home order.
Each budget is cut to the time left. Leave enough total time for later fallbacks.
Without `--via`, `connect` uses one race
over every allowed class. `--path` still restricts the direct classes; `--path tailnet --via x` tries the relay, then
the tailnet.

## Prefer the cable on a Wi-Fi client

When a laptop has Wi-Fi and a USB4 cable to a wired workstation, first verify the route without opening a session.
Replace the example names with enrolled peers. Both hosts need provisioned SSH host keys.

```powershell
pcai-tb connect example-target --via example-relay:lan --prefer-usb4-relay --location home --direct-budget-ms 2000 --relay-timeout-ms 6000 --deadline-ms 15000 --no-hint --resolve-only -v
```

At home this flag tries direct USB4 first. Each relay must then be reachable over USB4 and authenticate the
destination through its tunnel. A disconnected cable or a wrong key leaves direct LAN available, followed by
the tailnet. The rules in [the phase planner](../../Native/pcai_core/pcai_tb_cli/src/ssh_relay.rs)
still honor the direct classes in `--path`. The preference requires `--via` and has no effect away from
home or inside a relay. Remove the flag to return to the default order.

Budget for two direct phases before the tailnet when both USB4 and LAN are enabled. The example leaves at
least 5 seconds of the nominal selection budget for the final path with one relay, excluding setup overhead.
Keep the outer SSH connection timeout longer than the selection deadline. Check the second hop separately
on a multihomed relay. A `:lan` destination uses the name resolved there, which can point to a slower adapter.
Compare transfers before enabling this on a wired client. No IP forwarding or subnet advertisement is required.
The [relay tests](../../Native/pcai_core/pcai_tb_cli/src/ssh_relay/tests.rs) exercise the unplugged and
wrong-key cases with a working LAN.

## How a relay is used

By default, `connect` builds the following command for each relay. At home
`--prefer-usb4-relay` changes the inner path argument to `--path usb4`.

```text
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=<relay timeout s>
    -o ControlMaster=no -o ControlPath=none
    -o ProxyCommand="<this pcai-tb>" connect <relay> --port %p --path usb4,lan [--registry ..] [--known-hosts ..]
    -W <second hop>:<port> <relay>
```

- **First hop.** ssh's own config for `<relay>` supplies the user, identity and known_hosts. Its `ProxyCommand` is
  replaced by a direct-only `connect`, so the relay is never reached over the tailnet or through another relay.
  Connection sharing is off: ssh looks for a `ControlPath` master before it runs the ProxyCommand, so a master opened
  earlier over the tailnet would otherwise carry the relay hop and skip the direct path and its key check.
- **Second hop.** `<relay>` (or `<relay>:usb4`) dials the target's address on the relay's USB4 link: the pairwise /30
  that both ends derive from the two host names (`compute_commutative_pairwise_ipv4` in `identity.rs`). No address is
  stored. `<relay>:lan` dials `<target>.<lan domain>`, resolved on the relay.
- **Names.** A relay given by a registry alias is first mapped to its registry name, as the target is, so it
  derives the same /30 and an alias of the target itself is refused.
- **Quoting.** Paths in the relay's ProxyCommand are double-quoted with forward slashes and `%` doubled, because ssh
  expands `%p` and the other tokens even inside quotes. A path holding `"`, `$`, a backquote or a control character
  (or a backslash outside Windows) is refused, as `pcai-tb ssh-config` refuses it, and that relay is skipped with the
  reason. `--lan-domain` must be a plain DNS name.
- **Verification.** A first tunnel reads the host key at the far end, using the same `ssh_wire` probe as direct
  paths, and checks it against the pins for the target's `HostKeyAlias`. Each of these is logged and skipped:
  - the relay cannot be reached;
  - the target cannot be reached from the relay;
  - the relay hangs past its budget;
  - the far end presents another key (a warning on stderr).
- **Session.** A second tunnel then carries the session, and `connect` exits with its status. ssh itself still
  authenticates the host with `StrictHostKeyChecking yes`.
  - On Unix the tunnel replaces `connect` (`exec`).
  - On Windows, `connect` first joins a kill-on-close job and then pumps bytes through pipes. When ssh ends its
    ProxyCommand, it terminates that one process, and the job then takes the tunnel and the tunnel's own
    ProxyCommand with it. Without the job, the orphaned tunnel held the caller's pipes open and the caller hung.
- **One hop deep.** Both tunnels run with `PCAI_TB_RELAY_DEPTH=1`; a `connect` that sees it ignores `--via`.
- **No inherited fd table.** Win32-OpenSSH hands a ProxyCommand its emulated POSIX fd table in
  `<guid>_POSIX_FD_STATE`. A Win32-OpenSSH tunnel that inherits it maps its stdio onto the outer ssh's pipes instead
  of its own, so every relay timed out under ssh while it verified from a shell. Relay children are started without
  that variable (`relay_process`).

`BatchMode=yes` matters: the ProxyCommand's stdio is the SSH stream, so a password or host-key prompt on the relay hop
would corrupt it. A relay hop that needs one fails and the next path is tried.

## `--resolve-only` output

A relay win reports `selected: null`, `via` (the verified relay attempt: relay, second hop, what it dialled, probe
time, fingerprint) and `relayAttempts` (every relay tried). A direct win after failed relays (the tailnet) lists
those in `relayAttempts` too. A failure lists the direct `attempts` and the `relayAttempts`. The schema stays `pcai.ssh-resolve/v1`; both fields are omitted when no relay was tried.

## Limits

- The relay tunnel costs two ssh handshakes with the relay (probe, then session). Measured from a Windows host
  through a relay's USB4 link, a whole `ssh <host> hostname` took about 4.6 s; the probe took 1.8 s of it. A relay
  that cannot reach the target added about 4 s before the next one. It is a fallback, not a fast path.
- The relay's user and key come from the local ssh config for the relay's name; a relay without a working config
  entry is skipped. The relay hop always runs with `StrictHostKeyChecking=yes`, whatever that config says.
- **ssh's `ConnectTimeout` covers the ProxyCommand.** ssh counts the time until the server's banner arrives, so
  every phase `connect` runs must finish inside it. On one host with `ConnectTimeout 10`, a session with the LAN
  excluded took 8.6 s: about 4 s of dead USB4 candidates, then a 1.8 s relay. Set `ConnectTimeout` above the worst
  case of `--direct-budget-ms` plus `--relay-timeout-ms` per relay (or above `--deadline-ms`), or lower those budgets.
  A Host block that `pcai-tb ssh-config` renders with `--via` is meant to do this.
- Generating `--via` lists from the route graph in `pcai-tb ssh-config` is a separate change.
