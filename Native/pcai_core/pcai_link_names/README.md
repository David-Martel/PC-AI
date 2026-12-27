# pcai-link-names

Gives each USB4 peer a host name that ends in `-tb`, such as `lab-a-tb`, in the Windows hosts file. A name exists only
while the peer answers over the cable with its enrolled SSH key. When the cable moves, the address follows. When the
peer is gone, or no longer in the settings, the name goes too. Ordinary network names are left alone.

Use the names for diagnostics. They do not replace host-key checks in the program that connects.

## Build and test

```powershell
cd Native/pcai_core
cargo build --release --locked -p pcai_link_names
cargo test --locked -p pcai_link_names
```

The program changes the hosts file on Windows only. The parsing and rewriting rules also build and run on Linux, where
CI tests them.

## Run

```powershell
pcai-link-names --check    # show what would change
pcai-link-names --apply    # change it; needs an administrator
```

Exit 0 means every peer was checked, including peers that are not connected. Exit 1 means a check failed. The names
that failed are removed first.

Over SSH, use `ssh -tt`. Without a terminal, the inner SSH check has timed out.

## Install

Put these files in `C:\ProgramData\pcai-usb4\bin`, writable by administrators and SYSTEM only:

| File | Content |
|---|---|
| `pcai-link-names.exe` | This program |
| `pcai-tb.exe` | The [resolver](../pcai_tb_cli/README.md) |
| `link-names.json` | The peers and their key fingerprints, from [`link-names.example.json`](link-names.example.json) |
| `link-peers.json` | The peers in the format of [`thunderbolt-peers.example.json`](../../../Config/thunderbolt-peers.example.json) |
| `link-pins` | The peers' public host keys, in `known_hosts` format |

The three data files are private, so keep them out of this repository. `legacy` lists complete old hosts lines that the
program may replace once. Any other line that already uses a `-tb` name stops the update.

Then create a scheduled task that runs `pcai-link-names.exe --apply` as SYSTEM at startup and every five minutes. A
privileged task must never run a program from a user's folder.

Install a new `pcai-tb.exe` and `pcai-link-names.exe` together; if one at a time, `pcai-tb.exe` first. The name check
passes `--no-routed`, which an older `pcai-tb` rejects, so every check then fails. An older `pcai-link-names` does not
pass it, so it fails on a peer whenever a routed answer arrives first. Both failures are safe: the failed name is
removed and the run exits 1. The [storage repair](../../../docs/usb4/fleet-storage.md) passes the same option, so it
needs the new `pcai-tb.exe` too, and stops with an error on an older one.

## How a peer is verified

1. [`resolve`](src/windows.rs) asks `pcai-tb` for a USB4 address whose key matches the fingerprint, with
   `--no-routed`: only this host's own cable counts, even when a path through another host answers faster.
2. [`address`](src/lib.rs) accepts only a private IPv4 address assigned to that pair. A hosts file cannot hold a
   link-local IPv6 address with its interface.
3. [`verify_exchange`](src/windows.rs) connects with the Windows SSH client, with every sign-in method off. It requires
   two log lines from that same process: the enrolled key, then a completed key exchange. Check this again after an
   OpenSSH update, because an unknown log format counts as a failure.

All peers are checked at once. The resolver gets 12 seconds and the SSH check 5, so a run ends well within a
one-minute task limit.

## If something goes wrong

- The update locks the file, compares it with what it read, and replaces it in one step with a backup. Look at any
  `hosts.pcai-*.displaced` or `.pending` file in `drivers\etc` before you delete it.
- To undo everything, disable the task, wait until it is idle, and remove the lines that end in `# pcai-live-usb4`.
