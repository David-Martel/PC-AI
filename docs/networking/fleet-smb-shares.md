# Fleet SMB shares and drive mappings: how to review them

This page explains how to find which fleet hosts serve SMB, which drive letters point where, and which account each session really uses. It also lists the traps that made the 2026-12-11 review misleading at first. The per-host results from that review stay in a machine-local record, because they describe exposures that are not yet fixed. Addresses and credentials stay out of this repository, as [fleet host inventory](fleet-inventory.md) requires.

Related pages:
- [Fleet storage over USB4](../usb4/fleet-storage.md) owns the `fleet-bulk` share on dtm-super-nuc.
- [Fleet host inventory](fleet-inventory.md) is the planned single source for the addresses that mappings use.
- [Windows fleet RDP](../windows-fleet-rdp.md) owns the `fleet-rdp` break-glass account.

## How to read the current state

Every check below is read-only. Run it in an elevated PowerShell 7 on the host, or over SSH, where fleet sessions are elevated.

| Question | Command | Trap |
| --- | --- | --- |
| Shares and their ACLs | `Get-SmbShare`, `Get-SmbShareAccess -Name <share>`, `(Get-Acl <path>).Access` | Exclude names ending in `$`; those are administrative shares. Read the share ACL and the NTFS ACL together: the effective right is the narrower of the two. |
| Server signing, SMB1, multichannel | `Get-SmbServerConfiguration` | `EnableSecuritySignature` is ignored for SMB2 and later; only `RequireSecuritySignature` matters. |
| Client policy | `Get-SmbClientConfiguration` | |
| Who is connected to this server, as whom | `Get-SmbSession` | This is the authoritative account for a session. |
| What this client is connected to | `Get-SmbConnection` | See [the account a session uses](#the-account-a-session-uses). |
| Which channels carry the data | `Get-SmbMultichannelConnection` | See [routes](#routes-and-the-location-aware-order). |
| Drive letters | `Get-SmbMapping`, `net use`, `HKEY_USERS\<sid>\Network` | All three show only the calling logon session; see [hidden mappings](#a-mapping-you-cannot-see-is-not-necessarily-gone). |
| Inbound TCP 445 rules | `Get-NetFirewallPortFilter -Protocol TCP -PolicyStore ActiveStore \| Where-Object LocalPort -contains 445`, then `Get-NetFirewallRule -AssociatedNetFirewallPortFilter` on each match | Piping every rule through `Get-NetFirewallPortFilter` took 190 to 230 seconds on two hosts, while filtering on the port first takes about 2 seconds. The port filter misses allow rules that cover any port, so treat its result as a lower bound. |
| Local accounts that could sign in | `net user`, `net localgroup Administrators` | `Get-LocalUser` did not return within 5 minutes over SSH on one host. |
| NAS shares | `testparm -s` on the NAS | `smbstatus` needs root, so per-session signing on the NAS side has to be read from the clients. |

dtm-carbon's sshd shell is `cmd.exe`, which caps a command line at 8191 characters. Send a short `-EncodedCommand` bootstrap that reads the script from standard input.

## The account a session uses

`Get-SmbConnection` has a `Credential` column, but when a saved Credential Manager domain entry supplied the account, that column shows the caller's own logon identity instead. On 2026-12-11 a client showed the owner's Microsoft account while the server's `Get-SmbSession` showed the local `fleet-rdp` account. The cause was the client's Credential Manager entries for that server's names and addresses. Read the account from the server.

Credential Manager entries are matched by the exact name or address in the UNC path. The same server can therefore authenticate as different accounts depending on whether a mapping uses its short name, a DNS name, a LAN address or its tailnet address.

## A mapping you cannot see is not necessarily gone

A scheduled task that runs with logon type Interactive and run level Limited maps its drive letters into the non-elevated half of the console logon. Unless `EnableLinkedConnections` is set, an elevated shell, including every SSH session, sees none of those letters. `Get-SmbConnection` still lists the connections, because connections belong to the machine while drive letters belong to a logon session. Before calling a mapping stale, check the server's `Get-SmbSession` and the owning task's own status output.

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

## Proposed permission model (not applied)

On 2026-12-11 the owner chose to think through permission management and centralization before restricting any access. Nothing in this section has been changed. It lists what to check on each host, the options, and the questions the owner needs to answer. Per-host results stay in the machine-local review record.

### What to check before choosing

- **Grants at a volume root.** `(Get-Acl <root>).Access` and the `AreAccessRulesProtected` flag of each top-level folder show what every folder below inherits. A grant to `Authenticated Users` also reaches service identities such as `NETWORK SERVICE`, which self-hosted GitHub Actions runner services use by default, so check which runner services a host has (`Get-CimInstance Win32_Service`, `StartName`) and where their work folders are.
- **Share ACL against NTFS ACL.** A share ACL of `Everyone: Full` is valid, but it leaves all the control to NTFS, so every NTFS grant on that path is reachable over the network.
- **Accounts per host and per address.** Each server has its own local accounts, and each client picks one through Credential Manager entries keyed on the exact host string. List which address each launcher uses and which account each address maps to.
- **Whether auditing can answer "who used this share".** File-share auditing (events 5140 and 5145) is only useful if the Security log keeps enough history. Connection auditing from the Windows Filtering Platform (events 5152 to 5158) can fill a small log quickly, so check `Get-WinEvent -ListLog Security` and the oldest event's time first.
- **Accounts that nothing uses.** A local account that no service, task or group uses still receives every `Authenticated Users` grant. Check `net user <name>` for the last logon and group memberships.

### Options

| Option | What it is | Gains | Costs and risks |
| --- | --- | --- | --- |
| A. Per-host groups | On each server, local groups per share and right (for example `smb-net-share-rw`, `smb-net-share-ro`). Share and NTFS ACLs name only those groups and the owner; broad root grants are removed; CI runners get Modify only on their own work folders. | No new infrastructure. Each step is small and reversible from an exported ACL (`icacls /save`). | Membership is maintained on every host. Local passwords for shared service accounts must be kept in step by hand or by script. |
| B. Provisioned per-purpose accounts | Option A, plus one SMB account per purpose (for example a storage-reader and a storage-writer) whose secrets live in the password vault. A provisioning script writes each client's Credential Manager entries for every name and address in the fleet inventory, and the server accounts are denied interactive and RDP logon. | The account a session uses becomes deterministic, whatever address a launcher picks. Rotation is one script run. | It is still local accounts. The script becomes a dependency that needs its own tests and a dry-run mode. |
| C. A small directory (AD DS or Samba AD) | One domain for the Windows hosts, with Kerberos instead of NTLM, group-based ACLs, and Group Policy for signing, auditing and drive maps. | One identity per person and service. Policy is applied centrally and audited centrally. | A domain controller to run, back up and keep reachable over the tailnet. Joining changes logon on every host. Microsoft-account sign-ins and roaming laptops need care. This is the largest change and the hardest to reverse. |
| D. Leave identity as is, narrow exposure | Keep today's accounts. Require SMB signing on every server, scope inbound 445 to the home LAN, USB4 and tailnet ranges, and remove broad root grants only where CI or other service identities can reach them. | Closes the largest risks fastest, with the least change. | Does not fix the account-per-address confusion. |

Options A, B and D can be combined, and A and D are prerequisites for C anyway. A staged path is: first D, then the runner and backup folder grants from A, then B for the clients. Revisit C only if the number of hosts or people grows.

### Questions for the owner

1. Should CI runner identities be limited to their own work folders as a first step, or only once option A is in place?
2. Which identity should a person's interactive session use for SMB: the owner's Microsoft account, a per-purpose local account (option B), or a domain account (option C)?
3. Is NTLM acceptable on the tailnet long term, or is Kerberos (option C) a goal?
4. Should SMB signing be required on every server now, rather than only on the hosts that already require it?
5. What Security-log retention should the servers keep (log size, and whether WFP connection auditing stays on) so that file-share auditing can be relied on?
