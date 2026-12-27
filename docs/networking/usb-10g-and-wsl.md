# 10-gigabit USB adapters, VLAN tags and WSL

Measured on December 26, 2026, on a Windows 11 laptop (build 26340) with a Realtek USB 10GbE adapter (driver
1159.23.20.605) behind a Thunderbolt dock, against a NAS with 10 Gbit/s. The switch port carries one network untagged and a
jumbo VLAN tagged. WSL was 3.0.5.0.

## Put the adapter on the VLAN with a Hyper-V switch

[`Set-PcaiVlanSwitch.ps1`](../../Tools/SystemScripts/Networking/Set-PcaiVlanSwitch.ps1) needs Hyper-V and an elevated
PowerShell 7. Open connections on the adapter drop once. It reads the result back and undoes everything if something is not
right. It removes only a switch that it can prove it made; the original settings are in `%ProgramData%\pcai-network`.

```powershell
$s = './Tools/SystemScripts/Networking/Set-PcaiVlanSwitch.ps1'
& $s -AdapterName 'Ethernet 12' -VlanId 15 -ExpectedAddress '10.0.15.*' -DryRun   # then again without -DryRun
& $s -AdapterName 'Ethernet 12' -Remove                                           # undo
Invoke-Pester Tests/Unit/PcaiVlanSwitch.Tests.ps1                                 # changes no real network
```

Do not set the VLAN number in the driver's own settings:

| Setup | Up, Gbit/s | Down, Gbit/s | Pings over 100 ms, of about 1,500 per run | WSL in NAT mode |
| --- | --- | --- | --- | --- |
| Untagged, through the router | 1.0 to 2.6 | 1.5 to 4.9 | 0 to 2 | works |
| Tag in the driver, 1,500 bytes | 4.3 to 8.3 | 4.2 to 5.8 | 16 | no VLAN, no internet |
| Tag in the driver, jumbo | 4.3 | 7.3 to 8.0 | 16 to 24 | no VLAN, no internet |
| The same, `USB Transmit Burst Level` = Performance | 8.3 to 8.4 | 7.5 to 7.9 | 2 to 14 | no VLAN, no internet |
| **Tag in the Hyper-V switch, jumbo, Performance** | 4.8 to 8.2 | 3.8 to 4.8 | **0** | works |

Turning off flow control or receive coalescing did not remove the stalls. Another host on the same segment, which also uses a
tag, had none. The burst level is a driver setting (`BulkOutBurstMode` = 2) that the script does not change. Other work ran on
the machines during the tests, so small differences mean nothing.

A machine that moves to another VLAN also gets a new address. Check the firewall rules of its peers that name the old one.

## Jumbo packets do not reach WSL in mirrored mode

In mirrored mode WSL shows 9,000 bytes but loses every incoming packet above 1,500. A ping with 1,472 bytes of data is
answered, one with 1,473 is not. Downloads fell to 0.4 Gbit/s. See WSL issues
[11046](https://github.com/microsoft/WSL/issues/11046) and [41419](https://github.com/microsoft/WSL/issues/41419).

The limit comes from a hidden adapter, `vEthernet (FSE HostVnic)`, that has jumbo packets off. There is no fix from outside:

- The setting takes effect only after a restart of that adapter. The restart alone, with nothing changed, cuts every network of
  WSL. A new WSL start does not repair it. **Do not try this on a machine that serves something from WSL.**
- Without the restart the limit stays at 1,500.
- To recover: `wsl --shutdown`, remove the `FSE Switch*` networks of type `Mirrored` with `Remove-HnsNetwork`, then restart the
  services `hns` and `vmcompute`.

So set 1,500 inside WSL (`ip link set eth3 mtu 1500`) and keep jumbo packets on Windows. In NAT mode WSL uses 1,280 bytes when
Tailscale runs. Leave it. With 1,500 the pings to the tailnet got no answer.

## Hyper-V sockets between Windows and WSL

They skip the network, so none of the above touches them. They only connect a computer with its own WSL.

| Path | Windows to WSL, Gbit/s | WSL to Windows, Gbit/s |
| --- | --- | --- |
| Hyper-V socket, one connection, 1 MB blocks | 39.2 | 13.6 |
| Hyper-V socket, one connection, 64 KB blocks | 23.4 | 11.0 |
| NAT network, one connection | 9.6 | 11.5 |
| NAT network, four connections | 21.3 | 41 |

One round trip took 46 to 72 microseconds. They help a single large stream into WSL.
[`Install-WSLVsockBridge`](../../Modules/PC-AI.Virtualization/Public/Install-WSLVsockBridge.ps1) sets up a bridge that uses them.
