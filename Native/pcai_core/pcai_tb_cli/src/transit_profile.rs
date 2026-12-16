//! Render the Linux host settings a USB4 transit host needs: the offload `.link` profile and the forwarding sysctl.
//!
//! Why this exists: the reference Linux transit host carries two hand-written `.link` files that turn checksum, TCP
//! segmentation and generic segmentation offload off on `thunderbolt-net` links, and a sysctl drop-in that turns
//! IPv4 forwarding on. Nothing in this repository produced them, so a rebuilt host or a second transit host could
//! not be configured from reviewed code. This module renders the same content as pure functions, so the result can
//! be diffed against a live host and reviewed before an owner installs it. See
//! `docs/usb4/switch-mode-parity.md` for the comparison with that host and the open gaps.
//!
//! Nothing here reads or writes the host. The CLI (`pcai-tb transit-profile`) prints to stdout only; installing the
//! files, reloading udev or `sysctl --system` stays an owner action. Forwarding is opt-in per address family and
//! IPv6 forwarding is never rendered unless requested, because `net.ipv6.conf.all.forwarding=1` changes how the
//! kernel treats router advertisements on every interface.
use anyhow::{bail, ensure, Result};
use std::io::Write;

/// Kernel driver the profile is scoped to. Matching the driver keeps the profile off every other NIC.
const DRIVER: &str = "thunderbolt-net";
/// Interface name the kernel gives a `thunderbolt-net` device before any rename (`OriginalName=` is a glob).
const ORIGINAL_NAME_GLOB: &str = "thunderbolt*";
/// Linux limits an interface name to 15 bytes (`IFNAMSIZ` minus the terminator).
const MAX_INTERFACE_NAME: usize = 15;
const MAX_PCI_PATH: usize = 64;

/// Which links the offload profile applies to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinkMatch {
    /// Every `thunderbolt-net` link, matched by driver and original kernel name.
    AnyThunderboltNet,
    /// One port, matched by its udev path and given a stable name.
    ///
    /// systemd applies only the first matching `.link` file, so a pinned file must repeat the offload keys; the
    /// generic file no longer reaches that port.
    Pinned {
        /// udev `ID_PATH` of the controller, for example `pci-0000:00:0a.0`.
        path: String,
        /// Interface name to assign.
        name: String,
    },
}

/// Address families whose forwarding the sysctl drop-in turns on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Forwarding {
    /// Render `net.ipv4.ip_forward=1`.
    pub ipv4: bool,
    /// Render `net.ipv6.conf.all.forwarding=1`. Opt-in: it changes router-advertisement handling host-wide.
    pub ipv6: bool,
}

fn check_token(label: &str, value: &str, max: usize, extra: &[char]) -> Result<()> {
    ensure!(!value.is_empty(), "{label} must not be empty");
    ensure!(value.len() <= max, "{label} is longer than {max} bytes");
    ensure!(
        value.chars().all(|c| c.is_ascii_alphanumeric() || extra.contains(&c)),
        "{label} may only hold ASCII letters, digits and {extra:?}"
    );
    Ok(())
}

/// Render the offload `.link` profile for `thunderbolt-net` links.
///
/// # Errors
/// Fails when a pinned path or name is empty, too long, or holds anything but the characters those fields use, so a
/// value can never smuggle a new key or section into the file.
pub fn render_offload_link(target: &LinkMatch) -> Result<String> {
    const OFFLOAD_OFF: &str = "TransmitChecksumOffload=no\nTCPSegmentationOffload=no\nTCP6SegmentationOffload=no\nGenericSegmentationOffload=no\n";
    Ok(match target {
        LinkMatch::AnyThunderboltNet => format!(
            "# PC-AI USB4 transit host: offload off on every thunderbolt-net link\n[Match]\nOriginalName={ORIGINAL_NAME_GLOB}\nDriver={DRIVER}\n\n[Link]\n{OFFLOAD_OFF}"
        ),
        LinkMatch::Pinned { path, name } => {
            check_token("pin path", path, MAX_PCI_PATH, &[':', '.', '-', '_'])?;
            check_token("pin name", name, MAX_INTERFACE_NAME, &['-', '_'])?;
            format!(
                "# PC-AI USB4 transit host: offload off and a stable name for one thunderbolt-net controller\n# systemd applies only the first matching .link file, so this file repeats the offload keys.\n[Match]\nPath={path}\nDriver={DRIVER}\n\n[Link]\nNamePolicy=\nName={name}\n{OFFLOAD_OFF}"
            )
        }
    })
}

/// Render the forwarding sysctl drop-in for a transit host.
///
/// # Errors
/// Fails when no address family is selected, because an empty drop-in would look like a configured host.
pub fn render_forwarding_sysctl(forwarding: Forwarding) -> Result<String> {
    ensure!(
        forwarding.ipv4 || forwarding.ipv6,
        "Select at least one address family to forward"
    );
    let mut text = String::from(
        "# PC-AI USB4 transit host: kernel forwarding (global; sysctl keys are applied before USB4 links exist)\n",
    );
    if forwarding.ipv4 {
        text.push_str("net.ipv4.ip_forward=1\n");
    }
    if forwarding.ipv6 {
        text.push_str(
            "# IPv6 forwarding is host-wide: with it on, the kernel stops honoring router advertisements on any\n# interface whose accept_ra is 1 (the default). Keep accept_ra=2 on a SLAAC uplink (or IPv6AcceptRA=yes under networkd), or use static addressing there.\nnet.ipv6.conf.all.forwarding=1\n",
        );
    }
    Ok(text)
}

const USAGE: &str =
    "pcai-tb transit-profile: print the Linux settings a USB4 transit host needs (prints only; installs nothing)

USAGE:
  pcai-tb transit-profile link [--pin-path <udev-path> --pin-name <name>]
  pcai-tb transit-profile sysctl [--ipv4] [--ipv6]

link    offload .link profile for thunderbolt-net (checksum, TSO, GSO off). Without --pin-* it matches every
        thunderbolt-net link; with both it matches one controller path and assigns the name.
sysctl  forwarding drop-in. With no option it renders --ipv4 only, as on the reference host. Each option selects its
        family: --ipv6 alone renders only net.ipv6.conf.all.forwarding=1 (use both for both), and it must be requested; it changes router-advertisement handling host-wide.

Install by hand, for example /etc/systemd/network/90-pcai-usb4.link and /etc/sysctl.d/91-pcai-usb4-routing.conf,
after review. See docs/usb4/switch-mode-parity.md.";

/// Run `pcai-tb transit-profile`, writing the rendered text to `out`.
///
/// # Errors
/// Fails on an unknown option, a missing value, a half-given pin, or a value `render_*` rejects.
pub fn run_to<W: Write>(args: &[String], out: &mut W) -> Result<()> {
    let Some(kind) = args.first().map(String::as_str) else {
        bail!("Missing profile kind (link or sysctl)\n{USAGE}");
    };
    if matches!(kind, "-h" | "--help" | "help") {
        writeln!(out, "{USAGE}")?;
        return Ok(());
    }
    let mut pin_path: Option<String> = None;
    let mut pin_name: Option<String> = None;
    let mut forwarding = Forwarding::default();
    let mut index = 1;
    while index < args.len() {
        let flag = args[index].as_str();
        let value = |index: usize| -> Result<String> {
            match args.get(index + 1) {
                Some(v) if !v.starts_with("--") => Ok(v.clone()),
                _ => bail!("Missing value for option '{flag}'"),
            }
        };
        match (kind, flag) {
            ("link", "--pin-path") => {
                pin_path = Some(value(index)?);
                index += 2;
            }
            ("link", "--pin-name") => {
                pin_name = Some(value(index)?);
                index += 2;
            }
            ("sysctl", "--ipv4") => {
                forwarding.ipv4 = true;
                index += 1;
            }
            ("sysctl", "--ipv6") => {
                forwarding.ipv6 = true;
                index += 1;
            }
            _ => bail!("Unknown option '{flag}' for '{kind}'\n{USAGE}"),
        }
    }
    let text = match kind {
        "link" => render_offload_link(&match (pin_path, pin_name) {
            (None, None) => LinkMatch::AnyThunderboltNet,
            (Some(path), Some(name)) => LinkMatch::Pinned { path, name },
            _ => bail!("--pin-path and --pin-name must be given together"),
        })?,
        "sysctl" => {
            if !forwarding.ipv4 && !forwarding.ipv6 {
                // The reference host forwards IPv4 only, so that is the default; IPv6 must be asked for.
                forwarding.ipv4 = true;
            }
            render_forwarding_sysctl(forwarding)?
        }
        other => bail!("Unknown profile kind '{other}' (link or sysctl)\n{USAGE}"),
    };
    out.write_all(text.as_bytes())?;
    Ok(())
}

/// Entry point used by `main`: `args` excludes the subcommand name.
///
/// # Errors
/// See [`run_to`].
pub fn run(args: &[String]) -> Result<()> {
    let stdout = std::io::stdout();
    run_to(args, &mut stdout.lock())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Keep only the lines systemd and sysctl act on, so a comment edit never breaks a parity check.
    fn effective(text: &str) -> Vec<&str> {
        text.lines()
            .map(str::trim_end)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .collect()
    }

    fn pinned() -> LinkMatch {
        LinkMatch::Pinned {
            path: "pci-0000:00:0a.0".into(),
            name: "usb4-peer".into(),
        }
    }

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    // Protects parity with the generic reference-host `.link` file; detects a renderer that drops a key, adds one, or matches
    // more than thunderbolt-net. Needs only the renderer. The expected lines are the reference host's file with its
    // comments removed (it has none).
    #[test]
    fn generic_link_matches_reference_host_file() {
        let expected = [
            "[Match]",
            "OriginalName=thunderbolt*",
            "Driver=thunderbolt-net",
            "[Link]",
            "TransmitChecksumOffload=no",
            "TCPSegmentationOffload=no",
            "TCP6SegmentationOffload=no",
            "GenericSegmentationOffload=no",
        ];
        let text = render_offload_link(&LinkMatch::AnyThunderboltNet).unwrap();
        assert_eq!(effective(&text), expected);
    }

    // Protects parity with the pinned reference-host `.link` file, including its repeat of the offload keys (systemd uses
    // only the first matching file); detects a pinned profile that leaves offload on, or that omits NamePolicy=
    // (an empty NamePolicy= clears the default policy so Name= wins). Needs only the renderer.
    #[test]
    fn pinned_link_matches_reference_host_file_and_repeats_offload_keys() {
        let expected = [
            "[Match]",
            "Path=pci-0000:00:0a.0",
            "Driver=thunderbolt-net",
            "[Link]",
            "NamePolicy=",
            "Name=usb4-peer",
            "TransmitChecksumOffload=no",
            "TCPSegmentationOffload=no",
            "TCP6SegmentationOffload=no",
            "GenericSegmentationOffload=no",
        ];
        let text = render_offload_link(&pinned()).unwrap();
        assert_eq!(effective(&text), expected);
    }

    // Protects the generated-file boundary; detects injected keys or sections through the two caller-supplied
    // fields, and out-of-range lengths. Negative control: the same fields with plain values render. Needs only the
    // renderer.
    #[test]
    fn pinned_link_rejects_values_that_could_inject_keys() {
        let bad_paths = ["", "pci-0000:00:0a.0\n[Link]", "a b", "x=y", &"p".repeat(65)];
        for path in bad_paths {
            let target = LinkMatch::Pinned {
                path: path.into(),
                name: "usb4-peer".into(),
            };
            assert!(render_offload_link(&target).is_err(), "path {path:?} must be rejected");
        }
        let bad_names = [
            "",
            "usb4\nName=eth0",
            "usb4 peer",
            "a=b",
            "sixteen-chars-xx",
            "usb4/peer",
            "a:b",
        ];
        for name in bad_names {
            let target = LinkMatch::Pinned {
                path: "pci-0000:00:0a.0".into(),
                name: name.into(),
            };
            assert!(render_offload_link(&target).is_err(), "name {name:?} must be rejected");
        }
        assert!(render_offload_link(&pinned()).is_ok());
        let longest = LinkMatch::Pinned {
            path: "pci-0000:00:0a.0".into(),
            name: "fifteen-chars-x".into(),
        };
        assert!(render_offload_link(&longest).is_ok());
    }

    // Protects parity with the reference host's sysctl drop-in (`net.ipv4.ip_forward=1` and nothing else); detects
    // a default that also turns IPv6 forwarding on. Needs only the renderer.
    #[test]
    fn ipv4_only_sysctl_matches_reference_host_and_leaves_ipv6_alone() {
        let text = render_forwarding_sysctl(Forwarding {
            ipv4: true,
            ipv6: false,
        })
        .unwrap();
        assert_eq!(effective(&text), ["net.ipv4.ip_forward=1"]);
        assert!(
            !text.contains("ipv6"),
            "IPv6 forwarding must be absent unless requested:\n{text}"
        );
    }

    // Protects the opt-in for IPv6 forwarding; detects a renderer that drops the IPv4 line or the IPv6 line when
    // both are requested, or that renders IPv6 alone as IPv4. Needs only the renderer.
    #[test]
    fn ipv6_forwarding_is_rendered_only_when_requested() {
        let both = render_forwarding_sysctl(Forwarding { ipv4: true, ipv6: true }).unwrap();
        assert_eq!(
            effective(&both),
            ["net.ipv4.ip_forward=1", "net.ipv6.conf.all.forwarding=1"]
        );
        let v6 = render_forwarding_sysctl(Forwarding {
            ipv4: false,
            ipv6: true,
        })
        .unwrap();
        assert_eq!(effective(&v6), ["net.ipv6.conf.all.forwarding=1"]);
        assert!(
            v6.contains("accept_ra"),
            "the IPv6 block must warn about router advertisements:\n{v6}"
        );
    }

    // Protects against an empty drop-in that looks configured; detects a renderer that accepts no family. Needs only
    // the renderer.
    #[test]
    fn sysctl_requires_a_family() {
        assert!(render_forwarding_sysctl(Forwarding::default()).is_err());
    }

    // Protects the CLI contract; detects wrong defaults, a lone pin option, unknown options and a missing value.
    // Positive controls: link and sysctl output reach the writer. Needs only the argument parser.
    #[test]
    fn cli_defaults_and_argument_errors() {
        let mut out = Vec::new();
        run_to(&args(&["sysctl"]), &mut out).unwrap();
        assert_eq!(effective(std::str::from_utf8(&out).unwrap()), ["net.ipv4.ip_forward=1"]);

        let mut out = Vec::new();
        run_to(&args(&["sysctl", "--ipv6"]), &mut out).unwrap();
        assert_eq!(
            effective(std::str::from_utf8(&out).unwrap()),
            ["net.ipv6.conf.all.forwarding=1"]
        );

        let mut out = Vec::new();
        run_to(&args(&["link"]), &mut out).unwrap();
        assert!(std::str::from_utf8(&out).unwrap().contains("OriginalName=thunderbolt*"));

        let mut out = Vec::new();
        run_to(
            &args(&["link", "--pin-path", "pci-0000:00:0a.0", "--pin-name", "usb4-peer"]),
            &mut out,
        )
        .unwrap();
        assert!(std::str::from_utf8(&out).unwrap().contains("Name=usb4-peer"));

        for bad in [
            args(&[]),
            args(&["bogus"]),
            args(&["link", "--pin-path", "pci-0000:00:0a.0"]),
            args(&["link", "--pin-name", "usb4-peer"]),
            args(&["link", "--pin-path"]),
            args(&["link", "--ipv4"]),
            args(&["sysctl", "--pin-name", "x"]),
        ] {
            let mut out = Vec::new();
            assert!(run_to(&bad, &mut out).is_err(), "{bad:?} must fail");
            assert!(out.is_empty(), "{bad:?} must print nothing on failure");
        }
    }
}
