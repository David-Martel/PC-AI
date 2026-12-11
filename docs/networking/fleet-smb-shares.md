# Fleet SMB shares and drive mappings

This page records which hosts serve SMB, which drive letters point where and under which account, and what was changed on 2026-12-11. It covers dtm-p1gen9, dtm-p1gen7, dtm-super-nuc, dtm-work, dtm-carbon, the QNAP NAS and minisforum-ms01. dtm-carbon-two was offline on the tailnet and is not covered. Real addresses, credentials and the owner's account name stay in the machine-local `~/.machine` records; this page names routes by role, such as "dtm-work tailnet address".

Related pages:
- [Fleet storage over USB4](../usb4/fleet-storage.md) owns the `fleet-bulk` share on dtm-super-nuc.
- [Fleet host inventory](fleet-inventory.md) is the planned single source for the addresses that these mappings use.
- [Windows fleet RDP](../windows-fleet-rdp.md) owns the `fleet-rdp` account that most SMB sessions currently use.

## How to read the current state

Every check below is read-only. Run it in an elevated PowerShell 7 on the host, or over SSH, where fleet sessions are elevated.

| Question | Command | Trap |
| --- | --- | --- |
| Shares and their ACLs | `Get-SmbShare`, `Get-SmbShareAccess -Name <share>`, `(Get-Acl <path>).Access` | Exclude names ending in `$`; those are administrative shares. |
| Server signing, SMB1, multichannel | `Get-SmbServerConfiguration` | `EnableSecuritySignature` is ignored for SMB2+; only `RequireSecuritySignature` matters. |
| Client policy | `Get-SmbClientConfiguration` | |
| Who is connected to this server, as whom | `Get-SmbSession` | This is the authoritative account for a session. |
| What this client is connected to | `Get-SmbConnection` | The `Credential` column shows the caller's logon identity when the session used a saved Credential Manager entry, so it can name the Microsoft account while the server logged `fleet-rdp`. Trust the server's `Get-SmbSession`. |
| Which channels carry the data | `Get-SmbMultichannelConnection` | A mapping made to a tailnet address still moves its data over LAN channels when the server advertises them. |
| Drive letters | `Get-SmbMapping`, `net use`, `HKEY_USERS\<sid>\Network` | Both only show the calling logon session; see [elevated and limited tokens](#a-mapping-you-cannot-see-is-not-necessarily-gone). |
| Inbound TCP 445 rules | `Get-NetFirewallPortFilter -Protocol TCP -PolicyStore ActiveStore \| Where-Object LocalPort -contains 445`, then `Get-NetFirewallRule -AssociatedNetFirewallPortFilter` on each match | Piping every rule through `Get-NetFirewallPortFilter` took 190 to 230 seconds on dtm-work and dtm-p1gen7; filtering on the port first takes about 2 seconds. |
| Local accounts | `net user`, `net localgroup Administrators` | `Get-LocalUser` and `Get-LocalGroupMember` did not return within 5 minutes over SSH on dtm-super-nuc. |

dtm-carbon's sshd shell is `cmd.exe`, which caps a command line at 8191 characters. Send a short `-EncodedCommand` bootstrap that reads the script from standard input.

## Servers

### Share inventory (2026-12-11)

| Host | Share | Path | Share ACL | NTFS at the root | Notes |
| --- | --- | --- | --- | --- | --- |
| dtm-work | `net-share` | `R:\` (the whole 12.9 TB Storage Spaces volume, which includes backup and custody data) | `DTM-WORK\david` Full, `Everyone` Read | Authenticated Users Modify, inheritable | The Jones `J:` drive. Every enabled local account can read the whole volume over SMB, and locally `Authenticated Users` can modify the unprotected subtrees. |
| dtm-work | `net-drive` | `R:\net-drive` | `Administrators` Full, `Everyone` Full | Protected: SYSTEM, Administrators, `david` | NTFS limits access to david and administrators; the share ACL adds nothing. Caching mode is `Programs`; no client uses Offline Files. |
| dtm-work | `Users` | `C:\Users` | `Administrators` Full, `Everyone` Full | Everyone read and execute on the root; each profile has its own ACL | Access-based enumeration is on. |
| dtm-super-nuc | `fleet-bulk` | `C:\fleet-bulk` | `dtm-super-nuc\david` Full, `dtm-super-nuc\fleet-rdp` Read | Inherited from `C:\`, including Authenticated Users Modify | The Read grant for `fleet-rdp` was added on 2026-12-10 to restore SMB access. See [fleet storage](../usb4/fleet-storage.md). |
| dtm-p1gen9, dtm-p1gen7, dtm-work, dtm-carbon | `DevelopmentFiles` | `C:\ProgramData\DeveloperTools` | `Everyone` Full, `CREATOR OWNER` Full | Authenticated Users FullControl | Windows creates this share for [Developer Mode loose-file deployment](https://learn.microsoft.com/windows/advanced-settings/developer-mode#developer-mode-features). The folder was empty on all four hosts. |

dtm-p1gen7, dtm-p1gen9 and dtm-carbon serve only `DevelopmentFiles` and the administrative shares.

### Server configuration

| Host | SMB1 | Signing required (server / client) | Encryption | Multichannel | Insecure guest logons (client) |
| --- | --- | --- | --- | --- | --- |
| dtm-p1gen9 | off | yes / yes | off | on | off |
| dtm-super-nuc | off | yes / yes | off | on | off |
| dtm-p1gen7 | off | no / no | off | on | off |
| dtm-work | off | no / no | off | on | **off since 2026-12-11** (was on) |
| dtm-carbon | off | no / no | off | on | off |
| QNAP (Samba) | `server min protocol = SMB3_00` | `server signing = No` | off | on | not applicable |

Offline Files is disabled on every Windows host. No host allows null-session shares.

Signing is negotiated per session: a session is signed when either end requires it. dtm-work's `Q:` session to the QNAP is therefore unsigned, because neither dtm-work's client nor the NAS requires signing. Sessions from dtm-p1gen9 and dtm-super-nuc are signed.

### Inbound TCP 445

- **dtm-work.** Two rules, `SMB Server` and `DFS Management (SMB-In)`, allow 445 on every profile from any address. They override the built-in `File and Printer Sharing (SMB-In)` rule, which is scoped to the local subnet.
- **dtm-p1gen7, dtm-p1gen9 and dtm-super-nuc.** The built-in `File and Printer Sharing (Restrictive) (SMB-In)` rule allows the Private and Public profiles from any address.
- **USB4 rules.** dtm-p1gen9's `Thunderbolt-P2P-SMB-In` lists the private, link-local, tailnet and ULA ranges. dtm-p1gen7's lists only its USB4 ranges. dtm-super-nuc's two `fleet-bulk` rules are scoped to the USB4 /30 and the tailnet range.
- **dtm-carbon.** No enabled inbound rule matches 445.

### QNAP

The effective Samba configuration (`testparm -s` on the NAS) shows:
- **Shares.** `net_drive`, `Public`, `Multimedia`, `fleet-archive`, `HP4301_Scans` and `Backup2`, an external USB volume.
- **Guest access.** Every share sets `guest ok = Yes`, but `invalid users = guest` removes the guest account, and `restrict anonymous = 2` blocks anonymous enumeration. Guest access is therefore off, though by a double negative that a QTS settings change could undo.
- **Signing.** `server signing = No` leaves signing to the client.
- **Wide links.** `wide links = Yes` lets a symbolic link inside a share point outside it. Anyone with write access to a share can then reach paths outside it.
- **NFS.** `nfsd` and `rpc.mountd` run, but `/etc/exports` is empty.

All QNAP changes go through the QTS web interface.

### minisforum-ms01

No Samba or NFS server is installed, and nothing mounts CIFS or NFS. `rpcbind` listens on port 111, but `ufw` admits only SSH on the tailnet interface.

## Clients

### Drive mappings (2026-12-11)

| Host | Drive | Target | Route used | Account at the server | State |
| --- | --- | --- | --- | --- | --- |
| dtm-p1gen9 | `J:` | dtm-work `net-share` | dtm-work tailnet address; multichannel adds the 10 GbE IPv6 LAN path | `DTM-WORK\fleet-rdp`, from a saved Credential Manager entry | Connected. It is read-only in practice, because `fleet-rdp` gets only the `Everyone` Read grant. |
| dtm-p1gen9 | `L:` | QNAP `net_drive` | QNAP tailnet address; multichannel carries the data over VLAN 15 at 10 GbE | the NAS `david` account | Connected |
| dtm-work | `Q:` | QNAP `net_drive` | QNAP VLAN-15 address | the NAS `david` account | Connected, unsigned |
| dtm-work | `S:` | QNAP `net_drive` | QNAP VLAN-20 address | the NAS `david` account | Persistent but unavailable; duplicates `Q:` |
| dtm-p1gen7 | `Q:` | QNAP `net_drive` | QNAP VLAN-15 address | (none) | Persistent but unavailable |
| dtm-p1gen7 | `N:` | NFS export `/srv/vigil-share` on the retired asuspro13 | (none) | (none) | Persistent and dangling; the host is retired |

The [fleet storage page](../usb4/fleet-storage.md) describes a persistent `N:` to `fleet-bulk` on dtm-p1gen9. It was not present in the elevated session, the limited session's task records, or `HKEY_USERS\<sid>\Network` on 2026-12-11. Use the UNC path, as that page advises.

### A mapping you cannot see is not necessarily gone

The demand-only task `Jones Storage Mounts` on dtm-p1gen9 maps `J:` and `L:`. It runs as `david` with logon type Interactive and run level Limited, so its drive letters live in the non-elevated half of the console logon. `EnableLinkedConnections` is not set, so an elevated shell, including every SSH session, sees no `J:` or `L:`. `Get-SmbConnection` still lists both connections, because connections are per machine while drive letters are per logon session. Check the server's `Get-SmbSession` before calling a mapping stale. The task writes its last result to `%LOCALAPPDATA%\JonesStoragePilot\share-status.json`.

### Routes against the location-aware order

The fleet's route order at home is USB4, same-VLAN LAN (10 GbE before 1 GbE), routed LAN, jump host, and tailnet last. Away from home, the tailnet comes first. Against that order:

- **`J:` and `L:`** are mapped by tailnet address, because the Jones task passes `-Transport Tailnet`. The script's own default, `Auto`, tries the LAN first. Throughput is not affected today: multichannel already moved both sessions onto the 10 GbE LAN paths. The tailnet only carries session setup and reconnects, so a tailnet outage while at home would stop a reconnect.
- **Jones's LAN target for dtm-work** is dtm-work's 1 GbE Default-LAN address, not its 10 GbE VLAN-15 address, which shares a subnet with dtm-p1gen9's 10 GbE adapter.
- **Address versus name.** Every mapping uses an IP address, not a name, so each one breaks if its target's address moves.

### Which account SMB uses

dtm-p1gen9's Credential Manager holds domain entries for every dtm-work and dtm-super-nuc name and address under the local `fleet-rdp` account; they were restored on 2026-12-10. SMB from dtm-p1gen9 to those hosts therefore signs in as `fleet-rdp`, not as the owner's Microsoft account, even when the client reports the Microsoft account. The QNAP entries use the NAS's own `david` account.

## Changes on 2026-12-11

Each change applies to new sessions only, and each host keeps a before-and-after record in `C:\ProgramData\dtm-maint\smb-review\`.

| Host | Change | Why | Rollback |
| --- | --- | --- | --- |
| dtm-super-nuc | SMB client `EnableBandwidthThrottling` set to `$false` | The other four Windows hosts already had it off; throttling limits throughput on high-latency paths such as the tailnet | `Set-SmbClientConfiguration -EnableBandwidthThrottling $true -Force` |
| dtm-work | SMB client `EnableInsecureGuestLogons` set to `$false`, which also cleared `AllowInsecureGuestAuth` | Guest sessions cannot be signed and are open to tampering in transit. Nothing on dtm-work used guest access: its backups use SFTP, and the only guest-related events in 14 days were Windows' own notices that the setting was on. After the change, `Q:` still listed its contents with authenticated access, and the existing `J:` server session from dtm-p1gen9 was untouched. | `Set-SmbClientConfiguration -EnableInsecureGuestLogons $true -Force` |

## Open findings

The list runs from highest to lowest severity. Each item needs an owner decision; none was changed.

1. **dtm-work `net-share` exposes the whole R: volume.**
   - `Everyone` Read at the share lets every enabled local account read R: over SMB. These accounts include the CI account, service accounts and the Developer Mode account, as well as `fleet-rdp`.
   - At the R:\ root, `Authenticated Users` Modify lets the local CI account change every subtree that does not break inheritance.
   - Removing `Everyone` Read today would cut off `J:`, which authenticates as `fleet-rdp`. The account decision in item 2 comes first.
2. **SMB identity is `fleet-rdp`, not the owner's account.**
   - The owner wants the Microsoft account as the primary identity and `fleet-rdp` retired.
   - Switching the saved Credential Manager entries takes effect only when `J:` reconnects. It would make `J:` writable and let `net-share` drop `Everyone` Read.
3. **Signing is not required on dtm-work, dtm-p1gen7, dtm-carbon or the QNAP.**
   - dtm-work's `Q:` session is unsigned.
   - The fix is to require client signing on dtm-work and dtm-p1gen7, and to set the NAS to mandatory signing.
4. **dtm-work's `SMB Server` and `DFS Management (SMB-In)` rules allow 445 from anywhere on every profile.** The fix is to scope them to the home LAN subnets, the tailnet range and the NAS point-to-point link.
5. **`DevelopmentFiles` on four hosts grants `Everyone` Full and `Authenticated Users` FullControl on an empty folder.** Remove the share, or turn off Developer Mode's Device Discovery where no one deploys to that host.
6. **dtm-work `Users` and `net-drive` grant `Everyone` Full at the share.** NTFS gates access today, but the share ACL should name the intended accounts.
7. **dtm-p1gen7 `T:\cache\ci-runners` inherits `Authenticated Users` Modify from `T:\cache`.** No share exposes it, so the exposure is local only: any local account, including each runner's service account, can modify another runner's cache.
8. **Stale mappings.** dtm-p1gen7 `N:` points to a retired host, dtm-p1gen7 `Q:` is unavailable, and dtm-work `S:` duplicates `Q:`.
9. **QNAP.** `wide links = Yes`, idle NFS daemons and guest access disabled only by a double negative.
10. **Jones transport.** The task forces the tailnet at home, and its Work LAN target is the 1 GbE address.

## Limits of this review

- dtm-carbon-two was offline.
- On remote hosts, drive letters were read through `Get-SmbMapping`, `net use` and `HKEY_USERS` in the SSH session only. Mappings in other logon sessions on those hosts were inferred from `Get-SmbConnection`.
- The QNAP's `smbstatus` needs a sudo password and was not read, so per-session signing on the NAS side is inferred from the clients.
- dtm-work's Security log had no type-3 logon events for the `J:` session, so its account comes from `Get-SmbSession` only.
