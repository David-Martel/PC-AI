# Address redaction note

On 2026-12-10 the host addresses in this report were replaced with documentation values: IPv4 from [RFC 5737](https://www.rfc-editor.org/rfc/rfc5737.html)
(192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24), IPv6 from RFC 3849 (2001:db8::/32, plus fd00:db8::/32 and
fe80::5e:53:N for ULA and link-local roles) and MAC addresses from RFC 7042 (00:00:5E:00:53:xx). One real address
maps to one placeholder across every report changed in that commit, so a flow that crosses two files still reads as
one flow. Wired LAN and Wi-Fi each use a separate documentation /24 with consistent network and broadcast values.
The routed peer profiles use their own documentation /30 networks, with two usable host addresses in each.
Findings, timings and counters are as captured. The placeholders illustrate the topology only. For the actual endpoints, see
[`docs/usb4/peer-networking.md`](../../docs/usb4/peer-networking.md) for where the peer registry is read from.
