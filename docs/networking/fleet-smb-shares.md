# Fleet SMB shares and drive mappings: how to review them

This page explains how to find which fleet hosts serve SMB, which drive letters point where, and which account each session really uses. It also lists the traps that made the 2026-12-11 review misleading at first. Per-host results stay in a machine-local record. Addresses and credentials stay out of this repository, as [fleet host inventory](fleet-inventory.md) requires.

Related pages:
- [Fleet storage over USB4](../usb4/fleet-storage.md) owns the `fleet-bulk` share on dtm-super-nuc.
- [Fleet host inventory](fleet-inventory.md) is the planned single source for the addresses that mappings use.
- [Windows fleet RDP](../windows-fleet-rdp.md) owns the `fleet-rdp` break-glass account.

## How to read the current state

Every check below is read-only. Run it in an elevated PowerShell 7 on the host, or over SSH, where fleet sessions are elevated.

| Question | Command | Trap |
| --- | --- | --- |
| Shares and their ACLs | `Get-SmbShare`, `Get-SmbShareAccess -Name <share>`, `(Get-Acl <path>).Access` | Keep custom hidden shares such as `Backups$` and `Public$` in the review. Read the share ACL and the NTFS ACL together to determine effective access. |
| Server signing, SMB1, multichannel | `Get-SmbServerConfiguration` | `EnableSecuritySignature` is ignored for SMB2 and later; only `RequireSecuritySignature` matters. |
| Client policy | `Get-SmbClientConfiguration` | |
| Who is connected to this server, as whom | `Get-SmbSession` | This is the authoritative account for a session. |
| What this client is connected to | `Get-SmbConnection` | See [the account a session uses](#the-account-a-session-uses). |
| Which channels carry the data | `Get-SmbMultichannelConnection` | See [routes](#routes-and-the-location-aware-order). |
| Drive letters | `Get-SmbMapping`, `net use`; `HKEY_USERS\<sid>\Network` for saved mappings | The commands show drive-letter mappings visible in the caller's session. The registry key records persistent mappings for the loaded user hive. See [mappings across logon sessions](#a-mapping-you-cannot-see-is-not-necessarily-gone). |
| Inbound TCP 445 rules | `Get-NetFirewallPortFilter -Protocol TCP -PolicyStore ActiveStore \| Where-Object LocalPort -contains 445`, then `Get-NetFirewallRule -AssociatedNetFirewallPortFilter` on each match | Piping every rule through `Get-NetFirewallPortFilter` took 190 to 230 seconds on two hosts, while filtering on the port first takes about 2 seconds. The port filter misses allow rules that cover any port, so treat its result as a lower bound. |
| Local accounts that could sign in | `net user`, `net localgroup Administrators` | `Get-LocalUser` did not return within 5 minutes over SSH on one host. |
| NAS shares | `testparm -s` on the NAS | `smbstatus` needs root, so per-session signing on the NAS side has to be read from the clients. |

Start with the full share inventory. When the review explicitly excludes special shares, filter on the `Special` property reported by Windows. This preserves custom hidden shares and excludes shares marked special, such as `C$`, `ADMIN$`, and `IPC$`. [Microsoft Get-SmbShare reference](https://learn.microsoft.com/en-us/powershell/module/smbshare/get-smbshare)

```powershell
Get-SmbShare | Where-Object Special -NE $true
```

dtm-carbon's sshd shell is `cmd.exe`, which caps a command line at 8191 characters. Send a short `-EncodedCommand` bootstrap that reads the script from standard input.

## The account a session uses

`Get-SmbConnection` has a `Credential` column, but when a saved Credential Manager domain entry supplied the account, that column shows the caller's own logon identity instead. On 2026-12-11 a client showed the owner's Microsoft account while the server's `Get-SmbSession` showed the local `fleet-rdp` account. The cause was the client's Credential Manager entries for that server's names and addresses. Read the account from the server.

Credential Manager entries are matched by the exact name or address in the UNC path. The same server can therefore authenticate as different accounts depending on whether a mapping uses its short name, a DNS name, a LAN address or its tailnet address.

## A mapping you cannot see is not necessarily gone

A scheduled task that runs with logon type Interactive and run level Limited maps its drive letters into the non-elevated half of the console logon. An elevated or separately authenticated SSH shell can have a different drive-letter view. `EnableLinkedConnections` copies mappings between the paired UAC sessions only. [Microsoft guidance on mapped drives in elevated sessions](https://learn.microsoft.com/en-us/troubleshoot/windows-client/networking/mapped-drives-not-available-from-elevated-command)

An elevated or SSH shell with permission to read the user's loaded hive can inspect `HKEY_USERS\<sid>\Network`. Entries there describe persistent mappings that Windows can restore for that user. Use `Get-SmbMapping` or `net use` in the owning logon session to check which drives are active, including temporary mappings. Check the owning task's status and the server's `Get-SmbSession` before calling a mapping stale. [Windows registry hives](https://learn.microsoft.com/en-us/windows/desktop/SysInfo/registry-hives) and [Windows persistent networking connections](https://learn.microsoft.com/en-us/windows/win32/wnet/windows-networking-operations).

## Routes and the location-aware order

The fleet's route order at home is USB4, then same-VLAN LAN (10 GbE before 1 GbE), then routed LAN, then a jump host, with the tailnet last. Away from home, the tailnet comes first.

- **Multichannel changes what a pinned address means.** A mapping made to a tailnet address still moves its data over the LAN channels the server advertises (IPv4 or IPv6), as long as both ends have them. The tailnet then carries only session setup and reconnects, so pinning to it is a reliability risk at home, not a throughput one.
- **A 1 GbE "LAN" address is not the best LAN route** when both hosts also share a 10 GbE VLAN. Name the 10 GbE address, or let multichannel find it.
- **Check which segment the client is on before calling an address "same-VLAN".** A client whose adapters are all on another VLAN reaches the server's 10 GbE VLAN address only through the router, and `Find-NetRoute -RemoteIPAddress <address>` shows which adapter and source address Windows will use. When a client has a 1 GbE and a 10 GbE adapter on the same subnet, the lower interface metric wins: `Get-NetIPInterface -AddressFamily IPv4` shows the metrics.
- **Mappings by IP address break when the address moves.** Prefer a name with a matching Credential Manager entry once [fleet host inventory](fleet-inventory.md) feeds the launchers.
- **Jumbo frames need the same MTU across the VLAN.** A 1500-byte host on a 9000-byte VLAN still works, because TCP negotiates the segment size per connection, but that host gets no jumbo benefit.
- **Multichannel uses one connection per adapter that lacks receive-side scaling (RSS),** so a USB 10 GbE adapter without RSS is limited to one core for receive.

## Client settings changed on 2026-12-11

Each change applies to new sessions only. Each host keeps a before-and-after record in `C:\ProgramData\dtm-maint\smb-review\`.

| Host | Change | Why | Rollback |
| --- | --- | --- | --- |
| dtm-super-nuc | SMB client `EnableBandwidthThrottling` set to `$false` | The other Windows hosts already had it off. Throttling limits throughput on high-latency paths such as the tailnet. | `Set-SmbClientConfiguration -EnableBandwidthThrottling $true -Force` |
| dtm-work | SMB client `EnableInsecureGuestLogons` set to `$false`, which also cleared `AllowInsecureGuestAuth` | Guest sessions cannot be signed, so they are open to tampering in transit. The host's backups use SFTP and the NAS rejects guest sessions, so no dependency was found. An *allowed* guest logon writes no event, so past logs cannot prove that nothing used guest access. Watch `Microsoft-Windows-SmbClient/Security` for event 31017 (insecure guest logon rejected) instead. | `Set-SmbClientConfiguration -EnableInsecureGuestLogons $true -Force` |

After the dtm-work change, an authenticated listing of its NAS drive still succeeded, and an existing inbound session from another host was unaffected.

## Mappings and tasks retired on 2026-12-11

The owner approved removing items that only served the retired university lab fleet or that could no longer connect. Each removal first checked for open files and running mount processes, then exported the item. The record and exports are in `C:\ProgramData\dtm-maint\smb-review\` on the host.

| Host | Item | Why | Rollback |
| --- | --- | --- | --- |
| dtm-p1gen7 | Persistent `N:` (NFS export on a retired lab host) | The host is retired and the mapping was `Unavailable`. | `reg import` the exported `HKU\<sid>\Network\N` key, then sign out and in |
| dtm-work | Persistent `S:` (NAS share by an address the host cannot reach) | `Unavailable`; `Q:` already maps the same share by a reachable address. | `reg import` the exported `Network\S` key |
| dtm-p1gen7 | Task `\Rclone-VIGIL-Team` disabled, not deleted | Read-only cloud mount of the retired lab team's Dropbox. It had not run since 2026-12-01. | `Enable-ScheduledTask -TaskPath '\' -TaskName 'Rclone-VIGIL-Team'` |
| dtm-p1gen7 | Task `\Pcai-CloudMount-V-AfterVHDX` disabled | Its only job is to admit the task above at logon, and it pins that task's XML hash, so it would fail at every logon once the task changed. | `Enable-ScheduledTask` on both tasks. Re-run the gate with `-DryRun` afterwards: re-enabling should restore the pinned hash, but this has not been proven. |

The rclone remotes and the on-disk cache for that team share were left in place, because they may still be the route to a preserved study corpus.
