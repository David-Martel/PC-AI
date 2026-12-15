//! Address-plane guards for the USB4 / Thunderbolt fabric.
//!
//! The fabric owns three kinds of address: a ULA prefix (`ulaPrefix`, default [`crate::identity::DEFAULT_ULA_PREFIX`]),
//! a pool of pairwise IPv4 `/30` links (`pairwiseIpv4Pool`), and link-local `fe80::` addresses. Other things on a
//! host use ranges that can collide with them: Tailscale owns one ULA `/48` and the CGNAT block, Docker hands out
//! `172.17` to `172.31` networks, and a LAN router may advertise an on-link prefix. This module is where those
//! collisions are named and refused. It also carries the two rules the fabric must never break:
//!
//! - it never advertises routers (no Router Advertisement is configured: no `Set-NetIPInterface -Advertising`,
//!   no netsh `advertise=enabled`, no radvd, no NetworkManager `shared` method, no `IPv6SendRA=yes`), and
//! - it never installs a default route (`0.0.0.0/0`, `::/0`, a gateway on an address, `ip route add default`).
//!
//! Why this exists: a fabric address that overlaps a live route silently steals that traffic, and an RA or default
//! route on a point-to-point link turns a private cable into the host's path to everything. Nothing checked either
//! before; see `docs/usb4/address-planes.md` and `docs/networking/fabric-routes.md`.
//!
//! Everything here is a pure function over text, parsed route tables or configuration, so the same checks run on
//! every OS and in CI. Only [`collect_live_routing_table`] touches the host, through a [`CommandRunner`] that tests
//! replace.
//!
//! # Examples
//!
//! ```
//! use pcai_tb::address_plane::{forbidden_fabric_command, IpPrefix};
//!
//! assert!(forbidden_fabric_command("Set-NetIPInterface -InterfaceIndex 7 -Advertising Enabled").is_some());
//! assert!(forbidden_fabric_command("netsh interface ipv6 add address interface=7 address=fd00:db8:1::5/128").is_none());
//! let a = IpPrefix::parse("fd7a:115c:a1e0::/48").unwrap();
//! let b = IpPrefix::parse("fd7a:115c:a1e0:ab12::/64").unwrap();
//! assert!(a.overlaps(&b));
//! ```

use crate::configure::CommandRunner;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

/// The ULA `/48` Tailscale allocates node addresses from.
pub const TAILSCALE_ULA: &str = "fd7a:115c:a1e0::/48";

/// The interface metric the Tailscale adapter carries on Windows.
///
/// A USB4 link at the same metric ties with the tailnet for route selection; the design needs the fabric to win
/// or lose deliberately. See [`check_interface_metric`].
pub const TAILSCALE_INTERFACE_METRIC: u32 = 5;

/// The lowest and highest `/16` Docker's default address pools start from, as second octets of `172.x.0.0`.
const DOCKER_SECOND_OCTET: std::ops::RangeInclusive<u8> = 17..=31;

/// An IP prefix with its host bits cleared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IpPrefix {
    network: IpAddr,
    len: u8,
}

fn v4_mask(len: u8) -> u32 {
    if len == 0 {
        0
    } else {
        u32::MAX << (32 - u32::from(len))
    }
}

fn v6_mask(len: u8) -> u128 {
    if len == 0 {
        0
    } else {
        u128::MAX << (128 - u32::from(len))
    }
}

impl IpPrefix {
    /// Builds a prefix and clears the host bits.
    ///
    /// # Errors
    ///
    /// Returns an error when `len` exceeds the address width.
    pub fn new(addr: IpAddr, len: u8) -> Result<Self> {
        let network = match addr {
            IpAddr::V4(a) => {
                ensure!(len <= 32, "IPv4 prefix length {len} exceeds 32");
                IpAddr::V4(Ipv4Addr::from(u32::from(a) & v4_mask(len)))
            }
            IpAddr::V6(a) => {
                ensure!(len <= 128, "IPv6 prefix length {len} exceeds 128");
                IpAddr::V6(Ipv6Addr::from(u128::from(a) & v6_mask(len)))
            }
        };
        Ok(Self { network, len })
    }

    /// Parses `address/length`, a bare address (a host prefix) or `default`.
    ///
    /// A `%scope` suffix on an IPv6 address is ignored.
    ///
    /// # Errors
    ///
    /// Returns an error when the text is not an address with a valid length.
    pub fn parse(text: &str) -> Result<Self> {
        let text = text.trim();
        if text.eq_ignore_ascii_case("default") {
            return Self::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0);
        }
        let (addr_text, len_text) = match text.split_once('/') {
            Some((a, l)) => (a, Some(l)),
            None => (text, None),
        };
        let addr_text = addr_text.split('%').next().unwrap_or(addr_text);
        let addr: IpAddr = addr_text
            .parse()
            .with_context(|| format!("'{text}' is not an IP prefix"))?;
        let len = match len_text {
            Some(l) => l
                .parse::<u8>()
                .with_context(|| format!("'{text}' has a bad prefix length"))?,
            None if addr.is_ipv4() => 32,
            None => 128,
        };
        Self::new(addr, len)
    }

    /// The network address.
    #[must_use]
    pub fn network(&self) -> IpAddr {
        self.network
    }

    /// The prefix length.
    #[must_use]
    pub fn prefix_len(&self) -> u8 {
        self.len
    }

    /// True for `0.0.0.0/0` and `::/0`.
    #[must_use]
    pub fn is_default(&self) -> bool {
        self.len == 0
    }

    /// True when `other` lies entirely inside this prefix.
    #[must_use]
    pub fn contains(&self, other: &Self) -> bool {
        self.len <= other.len && self.overlaps(other)
    }

    /// True when the two prefixes share at least one address. Prefixes of different families never overlap.
    #[must_use]
    pub fn overlaps(&self, other: &Self) -> bool {
        let len = self.len.min(other.len);
        match (self.network, other.network) {
            (IpAddr::V4(a), IpAddr::V4(b)) => u32::from(a) & v4_mask(len) == u32::from(b) & v4_mask(len),
            (IpAddr::V6(a), IpAddr::V6(b)) => u128::from(a) & v6_mask(len) == u128::from(b) & v6_mask(len),
            _ => false,
        }
    }
}

impl fmt::Display for IpPrefix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.network, self.len)
    }
}

/// The IPv4 pool the pairwise `/30` link subnets are carved from.
///
/// The pool decides every USB4 link address, so changing it renumbers live links; the default is therefore the
/// built-in pool and a different one is an owner-scheduled cutover (`docs/usb4/address-planes.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PairwisePool {
    base: u32,
    len: u8,
}

impl PairwisePool {
    /// Smallest prefix length accepted (a `/16` holds 16384 links).
    pub const MIN_LEN: u8 = 16;
    /// Largest prefix length accepted (a `/28` holds four `/30` links, two of which are usable slots).
    pub const MAX_LEN: u8 = 28;

    /// The built-in pool every fleet host derives link addresses from unless its registry names another.
    #[must_use]
    pub fn builtin() -> Self {
        Self {
            base: u32::from(Ipv4Addr::new(172, 31, 240, 0)),
            len: 20,
        }
    }

    /// Parses `a.b.c.d/len`.
    ///
    /// # Errors
    ///
    /// Returns an error when the text is not an IPv4 prefix of length 16 to 28 with no host bits set, or when it
    /// is loopback, link-local, multicast or the unspecified network.
    pub fn parse(text: &str) -> Result<Self> {
        let text = text.trim();
        let Some((addr_text, len_text)) = text.split_once('/') else {
            bail!("pairwiseIpv4Pool '{text}' must be an IPv4 prefix such as a.b.c.d/20");
        };
        let addr: Ipv4Addr = addr_text
            .parse()
            .with_context(|| format!("pairwiseIpv4Pool '{text}' must be an IPv4 prefix such as a.b.c.d/20"))?;
        let len: u8 = len_text
            .parse()
            .with_context(|| format!("pairwiseIpv4Pool '{text}' has a bad prefix length"))?;
        ensure!(
            (Self::MIN_LEN..=Self::MAX_LEN).contains(&len),
            "pairwiseIpv4Pool '{text}' must have a prefix length from {} to {}",
            Self::MIN_LEN,
            Self::MAX_LEN
        );
        ensure!(
            u32::from(addr) & !v4_mask(len) == 0,
            "pairwiseIpv4Pool '{text}' has host bits set"
        );
        ensure!(
            !(addr.is_loopback() || addr.is_link_local() || addr.is_multicast() || addr.is_unspecified()),
            "pairwiseIpv4Pool '{text}' must be a unicast range, not loopback, link-local or multicast"
        );
        Ok(Self {
            base: u32::from(addr),
            len,
        })
    }

    /// The first address of the pool.
    #[must_use]
    pub fn base_address(&self) -> Ipv4Addr {
        Ipv4Addr::from(self.base)
    }

    /// The pool as a prefix.
    #[must_use]
    pub fn prefix(&self) -> IpPrefix {
        IpPrefix {
            network: IpAddr::V4(Ipv4Addr::from(self.base)),
            len: self.len,
        }
    }

    /// True when `ip` lies inside the pool.
    #[must_use]
    pub fn contains(&self, ip: Ipv4Addr) -> bool {
        u32::from(ip) & v4_mask(self.len) == self.base
    }

    /// The modulus the pair hash is reduced by: every `/30` of the pool except the first and the last.
    #[must_use]
    pub fn slot_modulus(&self) -> u32 {
        (1u32 << (30 - u32::from(self.len))) - 2
    }

    /// The `/30` network address for a pair hash. Slot numbers run from 1, so the pool's first and last `/30`
    /// are never assigned.
    #[must_use]
    pub fn subnet_for_hash(&self, hash: u16) -> u32 {
        let slot = u32::from(hash) % self.slot_modulus() + 1;
        self.base + slot * 4
    }

    /// True when the pool lies inside the range Docker's default address pools allocate from: a `/16` for each of
    /// `172.17` to `172.31`, and the `192.168` `/16` in `/20` slices.
    #[must_use]
    pub fn inside_docker_default_range(&self) -> bool {
        let octets = Ipv4Addr::from(self.base).octets();
        let in_172 = octets[0] == 172 && DOCKER_SECOND_OCTET.contains(&octets[1]);
        let in_192 = octets[0] == 192 && octets[1] == 168;
        (in_172 || in_192) && self.len >= 16
    }
}

impl Default for PairwisePool {
    fn default() -> Self {
        Self::builtin()
    }
}

impl fmt::Display for PairwisePool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.prefix())
    }
}

/// The fabric's configured address planes: the ULA prefix and the pairwise IPv4 pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddressPlaneConfig {
    /// Three-hextet ULA prefix, for example `fd00:db8:1`.
    pub ula_prefix: String,
    /// Pool of pairwise IPv4 `/30` link subnets.
    pub pool: PairwisePool,
    /// Lets a prefix in the scrub-label space `fd00:db8::/32` pass. Never read from a registry: only tests and the
    /// `PCAI_TB_ALLOW_LABEL_PREFIX` environment variable set it.
    pub allow_label_prefix: bool,
}

impl Default for AddressPlaneConfig {
    fn default() -> Self {
        Self {
            ula_prefix: crate::identity::DEFAULT_ULA_PREFIX.to_string(),
            pool: PairwisePool::builtin(),
            allow_label_prefix: false,
        }
    }
}

impl AddressPlaneConfig {
    /// Reads the ULA prefix and the pool from a registry (`ulaPrefix`, `pairwiseIpv4Pool`).
    ///
    /// # Errors
    ///
    /// Returns an error when the registry names a ULA prefix that [`crate::identity::validate_ula_prefix`] refuses
    /// or a pool that [`PairwisePool::parse`] refuses.
    pub fn from_registry(registry: Option<&crate::identity::PeerRegistryFile>) -> Result<Self> {
        let ula_prefix = crate::identity::registry_ula_prefix(registry);
        // Fail closed: a prefix outside fd00::/8 or with the wrong hextet count would otherwise skip every ULA check.
        crate::identity::validate_ula_prefix(&ula_prefix)?;
        Ok(Self {
            ula_prefix,
            pool: crate::identity::registry_pairwise_pool(registry)?,
            allow_label_prefix: false,
        })
    }

    /// Loads the registry at `path` (or the default registry location) and reads the planes from it.
    ///
    /// `PCAI_TB_ALLOW_LABEL_PREFIX=1` sets [`Self::allow_label_prefix`]; it exists so tests and documentation
    /// examples can run a label-space registry end to end.
    ///
    /// # Errors
    ///
    /// Returns an error when the registry cannot be loaded or names a pool that [`PairwisePool::parse`] refuses.
    pub fn load(path: Option<&std::path::Path>) -> Result<Self> {
        let (registry, _) = crate::identity::load_peer_registry(path)?;
        let mut config = Self::from_registry(registry.as_ref())?;
        config.allow_label_prefix = std::env::var("PCAI_TB_ALLOW_LABEL_PREFIX").is_ok_and(|v| v == "1");
        Ok(config)
    }

    /// The `/48` site prefix every fabric ULA lives under.
    ///
    /// # Errors
    ///
    /// Returns an error when the configured prefix is not three hextets.
    pub fn ula_site_prefix(&self) -> Result<IpPrefix> {
        IpPrefix::parse(&format!("{}::/48", self.ula_prefix))
    }

    /// The `/64` the fabric's deterministic ULA addresses live in (`<prefix>:d700::/64`).
    ///
    /// Live overlap is checked at this granularity, not at the whole `/48`: the site `/48` also holds the LAN's
    /// own `/64`s (a canary plane, for one), and those are not the fabric's.
    ///
    /// # Errors
    ///
    /// Returns an error when the configured prefix is not three hextets.
    pub fn ula_plane_prefix(&self) -> Result<IpPrefix> {
        IpPrefix::parse(&format!("{}:d700::/64", self.ula_prefix))
    }
}

/// How serious a finding is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    /// Reported; nothing is refused.
    Warning,
    /// Apply must not proceed.
    Refuse,
}

/// What a finding is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FindingKind {
    /// A fabric prefix overlaps the Tailscale ULA `/48`.
    TailscaleUlaOverlap,
    /// A fabric prefix overlaps the CGNAT block Tailscale uses.
    TailscaleCgnatOverlap,
    /// The pairwise pool sits inside Docker's default address range.
    DockerDefaultPool,
    /// A live Docker network overlaps a fabric prefix.
    DockerNetworkOverlap,
    /// A live router-advertised prefix overlaps a fabric prefix.
    RouterPrefixOverlap,
    /// Any other live route overlaps a fabric prefix.
    LiveRouteOverlap,
    /// The planned interface metric is not strictly lower (preferred) than the Tailscale interface's.
    MetricNotBelowTailscale,
    /// The ULA prefix lies in the scrub-label space (`fd00:db8::/32`), which is for tests and examples only.
    LabelPrefixOnLiveAdapter,
    /// The live routing table could not be read, so live overlaps are unchecked.
    LiveTableUnavailable,
    /// The configured ULA prefix is not three hextets inside `fd00::/8`, so no ULA check could run.
    InvalidUlaPrefix,
}

/// One address-plane finding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AddressFinding {
    /// What the finding is about.
    pub kind: FindingKind,
    /// Whether apply must stop.
    pub severity: Severity,
    /// The fabric prefix or setting involved.
    pub fabric: String,
    /// The other prefix or interface involved, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub other: Option<String>,
    /// The interface or source the other side came from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// What to do about it.
    pub message: String,
}

/// The findings of one evaluation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AddressPlaneReport {
    /// Every finding, refusals first.
    pub findings: Vec<AddressFinding>,
    /// True when any finding is [`Severity::Refuse`]; apply must not proceed.
    pub refused: bool,
}

impl AddressPlaneReport {
    fn from_findings(mut findings: Vec<AddressFinding>) -> Self {
        findings.sort_by(|a, b| {
            (a.severity == Severity::Warning, a.kind as u8, &a.fabric, &a.other).cmp(&(
                b.severity == Severity::Warning,
                b.kind as u8,
                &b.fabric,
                &b.other,
            ))
        });
        findings.dedup();
        let refused = findings.iter().any(|f| f.severity == Severity::Refuse);
        Self { findings, refused }
    }

    /// One line per finding, for warning lists and error messages.
    #[must_use]
    pub fn summary_lines(&self) -> Vec<String> {
        self.findings
            .iter()
            .map(|f| {
                let level = if f.severity == Severity::Refuse {
                    "refused"
                } else {
                    "warning"
                };
                format!("address plane {level}: {}", f.message)
            })
            .collect()
    }
}

fn tailscale_cgnat() -> IpPrefix {
    IpPrefix {
        network: IpAddr::V4(Ipv4Addr::new(100, 64, 0, 0)),
        len: 10,
    }
}

fn tailscale_ula() -> IpPrefix {
    IpPrefix::parse(TAILSCALE_ULA).expect("TAILSCALE_ULA is a valid prefix")
}

fn static_overlap(label: &str, fabric: IpPrefix, reserved: IpPrefix, kind: FindingKind) -> Option<AddressFinding> {
    fabric.overlaps(&reserved).then(|| AddressFinding {
        kind,
        severity: Severity::Refuse,
        fabric: fabric.to_string(),
        other: Some(reserved.to_string()),
        source: Some("tailscale".into()),
        message: format!(
            "{label} {fabric} overlaps {reserved}, which Tailscale owns; choose another range or the fabric would capture tailnet traffic"
        ),
    })
}

/// Checks the configured planes against ranges that are reserved whether or not a route is live.
///
/// Refuses a ULA prefix or pool that overlaps Tailscale's ranges, and warns when the pool sits inside Docker's
/// default `172.17` to `172.31` range.
#[must_use]
pub fn static_findings(config: &AddressPlaneConfig) -> Vec<AddressFinding> {
    let mut findings = label_prefix_findings(config);
    // A config built by hand (not through `from_registry`) can still hold a bad prefix; refuse rather than skip.
    if let Err(error) = crate::identity::validate_ula_prefix(&config.ula_prefix) {
        findings.push(AddressFinding {
            kind: FindingKind::InvalidUlaPrefix,
            severity: Severity::Refuse,
            fabric: config.ula_prefix.clone(),
            other: None,
            source: None,
            message: format!("the ULA prefix cannot be checked: {error}"),
        });
    }
    let pool = config.pool.prefix();
    if let Ok(ula) = config.ula_site_prefix() {
        findings.extend(static_overlap(
            "ULA prefix",
            ula,
            tailscale_ula(),
            FindingKind::TailscaleUlaOverlap,
        ));
    }
    findings.extend(static_overlap(
        "pairwise IPv4 pool",
        pool,
        tailscale_cgnat(),
        FindingKind::TailscaleCgnatOverlap,
    ));
    if config.pool.inside_docker_default_range() {
        findings.push(AddressFinding {
            kind: FindingKind::DockerDefaultPool,
            severity: Severity::Warning,
            fabric: pool.to_string(),
            other: Some("Docker default address pools (a /16 for each of 172.17 to 172.31, and the 192.168 /16)".into()),
            source: Some("docker".into()),
            message: format!(
                "pairwise IPv4 pool {pool} sits inside Docker's default address range; a Docker network created later can collide with it. Set pairwiseIpv4Pool in the registry to move it (an owner-scheduled cutover: it renumbers live links)"
            ),
        });
    }
    findings
}

/// Checks a planned interface metric against the Tailscale interface.
///
/// The fabric's metric must be strictly lower (preferred) than Tailscale's, so a tie or a higher value is reported.
/// `live` is the live routing table when one was read; its Tailscale interfaces are compared as well as the
/// default [`TAILSCALE_INTERFACE_METRIC`]. This compares interface metrics only: a Windows route's effective metric
/// is the interface plus the route metric, and longest-prefix match decides before either (the fabric's `/128` and
/// `/32` routes win that way). On Linux there is no interface metric, so only the default stands in. The finding
/// is a warning, not a refusal: the metric is a deliberate choice (`--metric`) and changing the default is an
/// owner-scheduled change.
#[must_use]
pub fn check_interface_metric(metric: u32, live: Option<&LiveRoutingTable>) -> Vec<AddressFinding> {
    let mut sources: Vec<String> = Vec::new();
    // A Tailscale interface seen live is authoritative; the default only stands in when none was seen.
    let mut saw_live_tailscale = false;
    if let Some(table) = live {
        for iface in &table.interfaces {
            if InterfaceClass::of(&iface.alias) != InterfaceClass::Tailscale {
                continue;
            }
            let metrics: Vec<u32> = [iface.ipv4_metric, iface.ipv6_metric].into_iter().flatten().collect();
            // An interface seen without any metric tells nothing, so the default must still stand in for it.
            saw_live_tailscale |= !metrics.is_empty();
            if metrics.iter().any(|&theirs| metric >= theirs) {
                sources.push(format!("live interface '{}'", iface.alias));
            }
        }
    }
    if !saw_live_tailscale && metric >= TAILSCALE_INTERFACE_METRIC {
        sources.push(format!(
            "the default Tailscale interface metric {TAILSCALE_INTERFACE_METRIC}"
        ));
    }
    sources
        .into_iter()
        .map(|source| AddressFinding {
            kind: FindingKind::MetricNotBelowTailscale,
            severity: Severity::Warning,
            fabric: format!("metric {metric}"),
            other: None,
            source: Some(source.clone()),
            message: format!(
                "planned USB4 metric {metric} is not lower than {source}; the fabric must be preferred over it. Pass --metric (or set defaultInterfaceMetric) to choose deliberately, or schedule the change with the owner"
            ),
        })
        .collect()
}

/// The scrub-label space for site ULA values in tests, fixtures and examples.
const LABEL_ULA_SPACE: &str = "fd00:db8::/32";

/// Refuses a ULA prefix in the scrub-label space when `allow_label_prefix` is not set.
///
/// `fd00:db8::/32` is a valid ULA but not random and not reserved, so an example configuration copied verbatim must
/// never configure a live adapter. Tests pass `allow_label_prefix`; the CLI reads it from
/// `PCAI_TB_ALLOW_LABEL_PREFIX` (see [`AddressPlaneConfig::load`]).
#[must_use]
pub fn label_prefix_findings(config: &AddressPlaneConfig) -> Vec<AddressFinding> {
    if config.allow_label_prefix {
        return Vec::new();
    }
    let (Ok(ula), Ok(label)) = (config.ula_site_prefix(), IpPrefix::parse(LABEL_ULA_SPACE)) else {
        return Vec::new();
    };
    if !label.overlaps(&ula) {
        return Vec::new();
    }
    vec![AddressFinding {
        kind: FindingKind::LabelPrefixOnLiveAdapter,
        severity: Severity::Refuse,
        fabric: ula.to_string(),
        other: Some(LABEL_ULA_SPACE.into()),
        source: None,
        message: format!(
            "ULA prefix {ula} is inside {LABEL_ULA_SPACE}, the label space for tests and examples; set a random fd00::/8 prefix of your own in the registry (ulaPrefix) before applying to a live adapter"
        ),
    }]
}

/// What kind of interface a name belongs to, judged from its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterfaceClass {
    /// A Docker bridge or Hyper-V NAT switch Docker or WSL creates.
    Docker,
    /// The Tailscale adapter.
    Tailscale,
    /// Anything else.
    Other,
}

impl InterfaceClass {
    /// Classifies an interface alias such as `docker0`, `br-1a2b3c`, `vEthernet (WSL)` or `Tailscale`.
    #[must_use]
    pub fn of(alias: &str) -> Self {
        let a = alias.to_ascii_lowercase();
        if a.contains("tailscale") || a == "ts0" {
            Self::Tailscale
        } else if a.contains("docker")
            || a.starts_with("br-")
            || (a.starts_with("veth") && !a.starts_with("vethernet"))
            || (a.starts_with("vethernet") && (a.contains("nat") || a.contains("wsl") || a.contains("default switch")))
        {
            Self::Docker
        } else {
            Self::Other
        }
    }
}

/// One live route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveRoute {
    /// The destination prefix.
    pub prefix: IpPrefix,
    /// The interface alias (Windows) or device name (Linux).
    pub interface: String,
    /// The interface index, when the platform reports one.
    pub interface_index: Option<u32>,
    /// The route metric, when reported.
    pub metric: Option<u32>,
    /// The routing protocol or origin as the platform names it (`ra`, `dhcp`, `kernel`, `NetMgmt`).
    pub protocol: String,
    /// The Linux routing table the route is in (`main`, `52`, `1014`), when the platform reports one. A policy
    /// table is real routing state: it counts for overlap and is named in the finding.
    pub table: Option<String>,
}

impl LiveRoute {
    fn router_advertised(&self) -> bool {
        let p = self.protocol.to_ascii_lowercase();
        // Linux names the origin `ra`; Windows `NetRoute.Protocol` reports a learned route as `Icmp` (and DHCP as
        // `Dhcp`), while `RouterAdvertisement` is a `PrefixOrigin` that is kept for imported tables.
        matches!(p.as_str(), "ra" | "dhcp" | "icmp" | "routerdiscovery") || p.contains("routeradvertisement")
    }
}

/// One live interface with its metrics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveInterface {
    /// The alias or device name.
    pub alias: String,
    /// The interface index, when reported.
    pub index: Option<u32>,
    /// The IPv4 interface metric, when reported.
    pub ipv4_metric: Option<u32>,
    /// The IPv6 interface metric, when reported.
    pub ipv6_metric: Option<u32>,
}

/// The host's routing table and interface metrics at one moment.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LiveRoutingTable {
    /// Every route.
    pub routes: Vec<LiveRoute>,
    /// Every interface.
    pub interfaces: Vec<LiveInterface>,
}

/// The USB4 interfaces the fabric manages. Routes on them are the fabric's own, never overlap findings.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OwnedInterfaces {
    indices: BTreeSet<u32>,
    aliases: BTreeSet<String>,
}

impl OwnedInterfaces {
    /// Adds an interface by index and alias.
    pub fn insert(&mut self, index: u32, alias: &str) {
        if index != 0 {
            self.indices.insert(index);
        }
        if !alias.is_empty() {
            self.aliases.insert(alias.to_ascii_lowercase());
        }
    }

    fn owns(&self, route: &LiveRoute) -> bool {
        route.interface_index.is_some_and(|i| self.indices.contains(&i))
            || self.aliases.contains(&route.interface.to_ascii_lowercase())
    }
}

/// Finds live routes that overlap the fabric's prefixes.
///
/// Routes on `owned` interfaces, default routes and split-default halves (`/0` and `/1`) are skipped. Every other overlap is a refusal, classified as a
/// Docker network, a router-advertised prefix or a plain live route.
#[must_use]
pub fn live_findings(
    config: &AddressPlaneConfig,
    table: &LiveRoutingTable,
    owned: &OwnedInterfaces,
) -> Vec<AddressFinding> {
    let mut fabric: Vec<(&str, IpPrefix)> = vec![("pairwise IPv4 pool", config.pool.prefix())];
    if let Ok(plane) = config.ula_plane_prefix() {
        fabric.push(("fabric ULA plane", plane));
    }
    let mut findings = Vec::new();
    for route in &table.routes {
        // A default route and the two halves of a split default cover every prefix and say nothing about ownership.
        if route.prefix.prefix_len() <= 1 || owned.owns(route) {
            continue;
        }
        for (label, prefix) in &fabric {
            if !prefix.overlaps(&route.prefix) {
                continue;
            }
            let (kind, what) = if InterfaceClass::of(&route.interface) == InterfaceClass::Docker {
                (FindingKind::DockerNetworkOverlap, "a live Docker network")
            } else if route.router_advertised() {
                (FindingKind::RouterPrefixOverlap, "a router-assigned prefix")
            } else {
                (FindingKind::LiveRouteOverlap, "a live route")
            };
            findings.push(AddressFinding {
                kind,
                severity: Severity::Refuse,
                fabric: prefix.to_string(),
                other: Some(route.prefix.to_string()),
                source: Some(route.interface.clone()),
                message: format!(
                    "{label} {prefix} overlaps {what} {} on '{}'{}; applying would shadow or be shadowed by it. Choose another range for the fabric",
                    route.prefix,
                    route.interface,
                    route
                        .table
                        .as_deref()
                        .filter(|t| *t != "main")
                        .map_or_else(String::new, |t| format!(" (routing table {t})")),
                ),
            });
        }
    }
    findings
}

/// Evaluates every address-plane check.
///
/// `live` carries the live routing table and the fabric's own interfaces when one was read. A host whose table is
/// unreadable is passed as `None` plus `live_unavailable`, which adds a warning rather than a refusal.
#[must_use]
pub fn evaluate(
    config: &AddressPlaneConfig,
    metric: u32,
    live: Option<(&LiveRoutingTable, &OwnedInterfaces)>,
    live_unavailable: Option<&str>,
) -> AddressPlaneReport {
    let mut findings = static_findings(config);
    findings.extend(check_interface_metric(metric, live.map(|(table, _)| table)));
    if let Some((table, owned)) = live {
        findings.extend(live_findings(config, table, owned));
    }
    if let Some(reason) = live_unavailable {
        findings.push(AddressFinding {
            kind: FindingKind::LiveTableUnavailable,
            severity: Severity::Warning,
            fabric: "live routing table".into(),
            other: None,
            source: None,
            message: format!("the live routing table could not be read ({reason}); live overlaps are unchecked"),
        });
    }
    AddressPlaneReport::from_findings(findings)
}

// ---------------------------------------------------------------------------------------------------------------
// Live routing table collection and parsing.

fn json_u32(value: Option<&Value>) -> Option<u32> {
    value.and_then(Value::as_u64).and_then(|n| u32::try_from(n).ok())
}

fn json_rows(value: &Value) -> Vec<&Value> {
    match value {
        Value::Array(rows) => rows.iter().collect(),
        Value::Null => Vec::new(),
        other => vec![other],
    }
}

/// Parses the JSON the Windows collection script prints: `{"routes": [...], "interfaces": [...]}` with
/// `Get-NetRoute` and `Get-NetIPInterface` property names.
///
/// # Errors
///
/// Returns an error when the text is not JSON or has neither list.
pub fn parse_windows_routing_json(text: &str) -> Result<LiveRoutingTable> {
    let root: Value = serde_json::from_str(text.trim()).context("the Windows routing table is not JSON")?;
    ensure!(
        root.get("routes").is_some() || root.get("interfaces").is_some(),
        "the Windows routing table has no routes or interfaces"
    );
    let mut table = LiveRoutingTable::default();
    for row in json_rows(root.get("routes").unwrap_or(&Value::Null)) {
        let Some(prefix) = row
            .get("DestinationPrefix")
            .and_then(Value::as_str)
            .and_then(|p| IpPrefix::parse(p).ok())
        else {
            continue;
        };
        table.routes.push(LiveRoute {
            prefix,
            interface: row
                .get("InterfaceAlias")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            interface_index: json_u32(row.get("InterfaceIndex")),
            metric: json_u32(row.get("RouteMetric")),
            protocol: row
                .get("Protocol")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            table: None,
        });
    }
    for row in json_rows(root.get("interfaces").unwrap_or(&Value::Null)) {
        let alias = row
            .get("InterfaceAlias")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let index = json_u32(row.get("InterfaceIndex"));
        let metric = json_u32(row.get("InterfaceMetric"));
        let v6 = matches!(row.get("AddressFamily"), Some(Value::String(s)) if s.eq_ignore_ascii_case("ipv6"))
            || row.get("AddressFamily").and_then(Value::as_u64) == Some(23);
        match table
            .interfaces
            .iter_mut()
            .find(|i| i.alias == alias && i.index == index)
        {
            Some(existing) => {
                if v6 {
                    existing.ipv6_metric = metric;
                } else {
                    existing.ipv4_metric = metric;
                }
            }
            None => table.interfaces.push(LiveInterface {
                alias,
                index,
                ipv4_metric: (!v6).then_some(metric).flatten(),
                ipv6_metric: v6.then_some(metric).flatten(),
            }),
        }
    }
    Ok(table)
}

/// Parses `ip -j route show table all` output (`ipv6` for the `-6` form).
///
/// `default` means `::/0` in the IPv6 table and `0.0.0.0/0` in the IPv4 one, so the family is passed in. Every
/// routing table is kept, with its name in [`LiveRoute::table`]: Tailscale's table and policy-routing tables hold
/// real routes.
///
/// # Errors
///
/// Returns an error when the text is not a JSON array.
pub fn parse_linux_routes_json(text: &str, ipv6: bool) -> Result<Vec<LiveRoute>> {
    let root: Value = serde_json::from_str(text.trim()).context("`ip -j route` output is not JSON")?;
    let rows = root.as_array().context("`ip -j route` output is not a JSON array")?;
    let mut routes = Vec::new();
    for row in rows {
        // Only unicast routes steer traffic; local, broadcast and multicast entries are per-address bookkeeping.
        if row.get("type").and_then(Value::as_str).is_some_and(|t| t != "unicast") {
            continue;
        }
        let Some(dst) = row.get("dst").and_then(Value::as_str) else {
            continue;
        };
        let parsed = if ipv6 && dst.eq_ignore_ascii_case("default") {
            IpPrefix::parse("::/0")
        } else {
            IpPrefix::parse(dst)
        };
        let Ok(prefix) = parsed else {
            continue;
        };
        routes.push(LiveRoute {
            prefix,
            interface: row.get("dev").and_then(Value::as_str).unwrap_or_default().to_string(),
            interface_index: None,
            metric: json_u32(row.get("metric")),
            protocol: row
                .get("protocol")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            table: match row.get("table") {
                Some(Value::String(name)) => Some(name.clone()),
                Some(Value::Number(n)) => Some(n.to_string()),
                _ => None,
            },
        });
    }
    Ok(routes)
}

/// The read-only script that prints the Windows routing table as JSON.
const WINDOWS_COLLECT_SCRIPT: &str = "$ErrorActionPreference='Stop'; \
@{ routes = @(Get-NetRoute | ForEach-Object { [pscustomobject]@{ DestinationPrefix=$_.DestinationPrefix; InterfaceIndex=[int]$_.InterfaceIndex; InterfaceAlias=$_.InterfaceAlias; RouteMetric=[int]$_.RouteMetric; Protocol=[string]$_.Protocol } }); \
interfaces = @(Get-NetIPInterface | ForEach-Object { [pscustomobject]@{ InterfaceIndex=[int]$_.InterfaceIndex; InterfaceAlias=$_.InterfaceAlias; AddressFamily=[string]$_.AddressFamily; InterfaceMetric=[int]$_.InterfaceMetric } }) } | ConvertTo-Json -Depth 4 -Compress";

/// Reads the host's live routing table through `runner`.
///
/// Windows uses PowerShell `Get-NetRoute` and `Get-NetIPInterface`; every other OS uses `ip -j route`. Both
/// parsers compile on every OS, so tests drive either with canned output.
///
/// # Errors
///
/// Returns an error when the table cannot be read or parsed. Callers treat that as unchecked, not as safe.
pub fn collect_live_routing_table<R: CommandRunner>(runner: &R) -> Result<LiveRoutingTable> {
    if cfg!(windows) {
        let (ok, out) = runner.run(
            "powershell.exe",
            &["-NoProfile", "-NonInteractive", "-Command", WINDOWS_COLLECT_SCRIPT],
        );
        ensure!(ok, "Get-NetRoute failed: {out}");
        parse_windows_routing_json(&out)
    } else {
        let mut table = LiveRoutingTable::default();
        for (args, ipv6) in [
            (["-j", "-4", "route", "show", "table", "all"], false),
            (["-j", "-6", "route", "show", "table", "all"], true),
        ] {
            let (ok, out) = runner.run("ip", &args);
            ensure!(ok, "`ip {}` failed: {out}", args.join(" "));
            table.routes.extend(parse_linux_routes_json(&out, ipv6)?);
        }
        Ok(table)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Forbidden commands.

/// Why a command was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Forbidden {
    /// The command configures a router to send Router Advertisements.
    RouterAdvertisement,
    /// The command installs a default route or a gateway.
    DefaultRoute,
}

impl fmt::Display for Forbidden {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::RouterAdvertisement => "it would make this host advertise routers (Router Advertisement)",
            Self::DefaultRoute => "it would install a default route or gateway",
        })
    }
}

/// Lower-cases a token and drops every quote, so `-Advertising:"1"`, `ipv4.routes="<prefix>` and an empty `''` argument
/// all reduce to the bare value the command would see.
fn clean_token(token: &str) -> String {
    let unquoted: String = token.chars().filter(|c| !matches!(c, '"' | '\'' | '`')).collect();
    unquoted
        .trim_matches(|c: char| matches!(c, ',' | '(' | ')'))
        .to_ascii_lowercase()
}

/// The program a token names: its file name without directory or `.exe`.
fn program_name(token: &str) -> &str {
    let base = token.rsplit(['/', '\\']).next().unwrap_or(token);
    base.strip_suffix(".exe").unwrap_or(base)
}

/// The token itself and the value after each `=` or `:` in it (`-Dest:<prefix>`, `ipv4.routes=<prefix>`).
fn token_values(token: &str) -> Vec<String> {
    let mut values = vec![token.to_string()];
    for separator in ['=', ':'] {
        if let Some((_, value)) = token.split_once(separator) {
            values.push(clean_token(value));
        }
    }
    values
}

/// True for `<network> mask <mask>` when the mask has at most one leading one bit and the network sits inside it: the
/// `route.exe` spelling of a default route or of one half of a split default.
fn is_default_mask(network: &str, mask: &str) -> bool {
    let (Ok(network), Ok(mask)) = (network.parse::<Ipv4Addr>(), mask.parse::<Ipv4Addr>()) else {
        return false;
    };
    let (network, mask) = (u32::from(network), u32::from(mask));
    mask.leading_ones() <= 1 && mask.count_ones() == mask.leading_ones() && network & mask == network
}

/// True for a default route and for the two halves of a split default (a `/1` pair in each family), which together
/// out-compete a real default route and are how VPN clients install one.
fn is_default_token(token: &str) -> bool {
    token == "default" || (token.contains('/') && IpPrefix::parse(token).is_ok_and(|prefix| prefix.prefix_len() <= 1))
}
/// True when `token` is a PowerShell parameter name that may be abbreviated: `-Advertising`, `-Adv`, `-Advertisin`.
fn is_parameter(token: &str, full: &str) -> bool {
    token.len() >= 4 && token.starts_with('-') && full.starts_with(&token[1..])
}

fn statement_violation(statement: &str) -> Option<Forbidden> {
    let tokens: Vec<String> = statement.split_whitespace().map(clean_token).collect();
    if tokens.is_empty() {
        return None;
    }
    let has = |needle: &str| tokens.iter().any(|t| t == needle);
    // The program is whichever token names one, not only the first: `sudo ip ...`, `sh -c "ip ..."`, `& netsh ...`,
    // `$out = netsh ...` and `{ ip ... }` all run it.
    let is_program = |name: &str| tokens.iter().any(|t| program_name(t) == name);

    // Router Advertisement.
    // `-Advertising Enabled`, `-Advertising 1` (the enum's numeric form), `-Adv:Enabled` and every other spelling
    // PowerShell accepts for the parameter.
    let enables = |value: &str| matches!(value, "enabled" | "1");
    let advertising_enabled = tokens.iter().enumerate().any(|(i, t)| {
        let (name, inline) = t.split_once(':').map_or((t.as_str(), None), |(n, v)| (n, Some(v)));
        is_parameter(name, "advertising")
            && inline
                .or_else(|| tokens.get(i + 1).map(String::as_str))
                .is_some_and(enables)
    });
    let ra = advertising_enabled
        || tokens.iter().any(|t| {
            t.ends_with("advertising:enabled")
                || t.ends_with("advertising=enabled")
                || t.ends_with("advertise=enabled")
                || t.ends_with("advertise=yes")
                || t.ends_with("ipv6sendra=yes")
                || t.ends_with("ipv6sendra=true")
                || t.ends_with("ipv6sendra=1")
                || t.ends_with("ipv6sendra=route")
                || t.ends_with("ipv4.method=shared")
                || t.ends_with("ipv6.method=shared")
                || t.ends_with("enable-ra")
                || t.ends_with("enable-ra=true")
                // A NetworkManager keyfile or a profile rendered as text: `[ipv6]` then `method=shared`.
                || t == "method=shared"
        })
        || tokens
            .windows(2)
            .any(|w| matches!(w[0].as_str(), "ipv4.method" | "ipv6.method") && w[1] == "shared")
        || ["radvd", "radvdump", "rtadvd"].iter().any(|name| is_program(name));
    if ra {
        return Some(Forbidden::RouterAdvertisement);
    }

    // Default route or gateway.
    let creates_route = has("new-netroute")
        || has("set-netroute")
        || (is_program("netsh") && has("route") && (has("add") || has("set")))
        || (is_program("ip") && has("route") && ["add", "replace", "append", "change"].iter().any(|v| has(v)))
        || (is_program("route") && (has("add") || has("change")))
        || (is_program("nmcli")
            && tokens.iter().any(|t| {
                // `ipv4.routes`, `ipv4.routes=<value>` and the append form `+ipv4.routes`.
                let name = t.trim_start_matches('+');
                name.starts_with("ipv4.routes") || name.starts_with("ipv6.routes")
            }));
    let default_target = tokens
        .iter()
        .any(|t| token_values(t).iter().any(|value| is_default_token(value)))
        || tokens
            .windows(3)
            .any(|w| w[1] == "mask" && is_default_mask(&w[0], &w[2]));
    if creates_route && default_target {
        return Some(Forbidden::DefaultRoute);
    }
    // nmcli names the gateway as a property: reading it (`-g ipv4.gateway ... show`) and clearing it
    // (`ipv4.gateway ''`) are allowed, setting a non-empty value is not.
    let nm_sets_gateway = is_program("nmcli")
        && (has("modify") || has("add") || has("mod"))
        && tokens.iter().enumerate().any(|(i, t)| {
            let value = match t.as_str() {
                "ipv4.gateway" | "ipv6.gateway" => tokens.get(i + 1).map(String::as_str),
                other => other
                    .strip_prefix("ipv4.gateway=")
                    .or_else(|| other.strip_prefix("ipv6.gateway=")),
            };
            value.is_some_and(|v| !v.is_empty())
        });
    let gateway = nm_sets_gateway
        || tokens.iter().any(|t| {
            let name = t.split_once(':').map_or(t.as_str(), |(n, _)| n);
            is_parameter(name, "defaultgateway") || t.starts_with("gateway=") || t.starts_with("gwmetric=")
        });
    if gateway {
        return Some(Forbidden::DefaultRoute);
    }
    None
}

/// Returns why `text` must never run on the fabric, or `None`.
///
/// `text` is a PowerShell script, a netsh, `ip`, `nmcli` or `route` command line, or a rendered networkd/NetworkManager
/// profile. It is split into statements on `;`, `|`, `&&`, `{`, `}` and newlines, and each statement is checked on its own,
/// so a read-only `Get-NetRoute -DestinationPrefix <default>` is allowed and a `New-NetRoute` to the same prefix is
/// not.
///
/// # Examples
///
/// ```
/// use pcai_tb::address_plane::{forbidden_fabric_command, Forbidden};
///
/// assert_eq!(
///     forbidden_fabric_command("ip -6 route add default dev usb4edge"),
///     Some(Forbidden::DefaultRoute)
/// );
/// assert_eq!(
///     forbidden_fabric_command("[Network]\nIPv6SendRA=yes"),
///     Some(Forbidden::RouterAdvertisement)
/// );
/// assert_eq!(forbidden_fabric_command("Get-NetRoute -DestinationPrefix ::/0"), None);
/// ```
#[must_use]
pub fn forbidden_fabric_command(text: &str) -> Option<Forbidden> {
    // Braces end a statement too: `if ($x) {New-NetRoute -DestinationPrefix 0.0.0.0/0}` must not glue `}` to a value.
    text.split([';', '|', '\n', '\r', '{', '}'])
        .flat_map(|part| part.split("&&"))
        .find_map(statement_violation)
}

/// The same check for an argv-style command.
#[must_use]
pub fn forbidden_fabric_argv(program: &str, args: &[&str]) -> Option<Forbidden> {
    let mut line = String::from(program);
    for arg in args {
        line.push(' ');
        // An empty argument must survive the join: `ipv4.gateway ""` clears a gateway, and dropping the value would
        // make the next token its value.
        if arg.is_empty() {
            line.push_str("''");
        } else {
            line.push_str(arg);
        }
    }
    forbidden_fabric_command(&line)
}

/// A [`CommandRunner`] that refuses any command [`forbidden_fabric_argv`] names and runs the rest.
///
/// Every mutating path of the fabric runs through one, so a future edit that adds an RA or a default route fails
/// at the call rather than on a cable.
pub struct GuardedRunner<R> {
    inner: R,
}

impl<R> GuardedRunner<R> {
    /// Wraps `inner`.
    pub fn new(inner: R) -> Self {
        Self { inner }
    }
}

impl<R: CommandRunner> CommandRunner for GuardedRunner<R> {
    fn run(&self, program: &str, args: &[&str]) -> (bool, String) {
        if let Some(reason) = forbidden_fabric_argv(program, args) {
            return (false, format!("refused by the address-plane guard: {reason}"));
        }
        self.inner.run(program, args)
    }
}

#[cfg(test)]
mod tests;
