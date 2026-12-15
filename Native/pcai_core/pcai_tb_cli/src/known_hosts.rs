//! OpenSSH `known_hosts` reading, matching and the `ssh-known-hosts --seed` planner.
//!
//! Matching follows OpenSSH: comma-separated patterns with `*`/`?` wildcards and `!` negation,
//! `|1|salt|hash` hashed names (HMAC-SHA1), and the `@revoked` / `@cert-authority` markers. A
//! `HostKeyAlias` is looked up verbatim, without a `[name]:port` wrapper, which is what OpenSSH
//! does for an alias even on a non-standard port (sshconnect.c `get_hostfile_hostname_ipaddr`).

use base64::Engine;
use serde::Serialize;
use sha1::{Digest, Sha1};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The marker in front of a known_hosts line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Marker {
    None,
    CertAuthority,
    Revoked,
}

/// The host field of a known_hosts line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostField {
    /// Comma-separated patterns, lower-cased.
    Patterns(Vec<String>),
    /// `|1|salt|hash`.
    Hashed { salt: Vec<u8>, hash: Vec<u8> },
}

/// One parsed known_hosts line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KnownHostLine {
    pub file: PathBuf,
    pub line_no: usize,
    pub marker: Marker,
    pub hosts: HostField,
    pub key_type: String,
    pub key_blob: Vec<u8>,
}

impl KnownHostLine {
    /// True when this line names `host` (an alias, a name or `[addr]:port`).
    #[must_use]
    pub fn matches(&self, host: &str) -> bool {
        let host = host.trim().to_ascii_lowercase();
        match &self.hosts {
            HostField::Hashed { salt, hash } => hmac_sha1(salt, host.as_bytes()).as_slice() == hash.as_slice(),
            HostField::Patterns(patterns) => {
                let mut positive = false;
                for p in patterns {
                    if let Some(negated) = p.strip_prefix('!') {
                        if wildcard_match(negated, &host) {
                            return false;
                        }
                    } else if wildcard_match(p, &host) {
                        positive = true;
                    }
                }
                positive
            }
        }
    }

    /// The literal host patterns of an unhashed line (empty for a hashed line).
    #[must_use]
    pub fn patterns(&self) -> &[String] {
        match &self.hosts {
            HostField::Patterns(p) => p,
            HostField::Hashed { .. } => &[],
        }
    }
}

/// Parses known_hosts text. Blank, comment and malformed lines are skipped.
#[must_use]
pub fn parse_known_hosts(text: &str, file: &Path) -> Vec<KnownHostLine> {
    let b64 = base64::engine::general_purpose::STANDARD;
    let mut out = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.split_whitespace();
        let mut first = fields.next().unwrap_or_default();
        let marker = match first {
            "@revoked" => Marker::Revoked,
            "@cert-authority" => Marker::CertAuthority,
            _ => Marker::None,
        };
        if marker != Marker::None {
            first = fields.next().unwrap_or_default();
        }
        let (Some(key_type), Some(key_b64)) = (fields.next(), fields.next()) else {
            continue;
        };
        let Ok(key_blob) = b64.decode(key_b64) else {
            continue;
        };
        let hosts = if let Some(rest) = first.strip_prefix("|1|") {
            let mut parts = rest.split('|');
            match (parts.next().map(|s| b64.decode(s)), parts.next().map(|s| b64.decode(s))) {
                (Some(Ok(salt)), Some(Ok(hash))) => HostField::Hashed { salt, hash },
                _ => continue,
            }
        } else {
            HostField::Patterns(
                first
                    .split(',')
                    .filter(|p| !p.is_empty())
                    .map(str::to_ascii_lowercase)
                    .collect(),
            )
        };
        out.push(KnownHostLine {
            file: file.to_path_buf(),
            line_no: idx + 1,
            marker,
            hosts,
            key_type: key_type.to_string(),
            key_blob,
        });
    }
    out
}

/// Reads and parses every existing file. A missing file contributes nothing.
#[must_use]
pub fn load_known_hosts(files: &[PathBuf]) -> Vec<KnownHostLine> {
    files
        .iter()
        .filter_map(|f| std::fs::read_to_string(f).ok().map(|t| parse_known_hosts(&t, f)))
        .flatten()
        .collect()
}

/// The default user known_hosts files OpenSSH reads.
#[must_use]
pub fn default_known_hosts_files() -> Vec<PathBuf> {
    let Some(home) = home_dir() else { return Vec::new() };
    vec![
        home.join(".ssh").join("known_hosts"),
        home.join(".ssh").join("known_hosts2"),
    ]
}

/// The user's home directory (`USERPROFILE`, then `HOME`).
#[must_use]
pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
}

/// Host keys pinned for one alias.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PinnedKeys {
    /// `(key type, blob)` pairs accepted for the alias.
    pub accepted: Vec<(String, Vec<u8>)>,
    /// Blobs marked `@revoked` (for any host: OpenSSH applies a revocation to the key itself).
    pub revoked: Vec<Vec<u8>>,
    /// True when `known_hosts` has at least one pin line for this alias, counted before revocations remove
    /// keys from `accepted`. An alias with no pin line is unpinned however many unrelated `@revoked` lines
    /// the file holds; an alias whose every pinned key was revoked is still pinned.
    pub alias_pinned: bool,
}

impl PinnedKeys {
    /// Distinct key types pinned for the alias.
    #[must_use]
    pub fn key_types(&self) -> Vec<String> {
        let set: BTreeSet<&String> = self.accepted.iter().map(|(t, _)| t).collect();
        set.into_iter().cloned().collect()
    }
}

/// Collects the keys pinned for `alias`.
#[must_use]
pub fn pinned_keys_for(alias: &str, lines: &[KnownHostLine]) -> PinnedKeys {
    let mut pinned = PinnedKeys::default();
    for l in lines {
        match l.marker {
            Marker::Revoked => pinned.revoked.push(l.key_blob.clone()),
            Marker::None if l.matches(alias) => {
                pinned.alias_pinned = true;
                let entry = (l.key_type.clone(), l.key_blob.clone());
                if !pinned.accepted.contains(&entry) {
                    pinned.accepted.push(entry);
                }
            }
            _ => {}
        }
    }
    let revoked = pinned.revoked.clone();
    pinned.accepted.retain(|(_, blob)| !revoked.contains(blob));
    pinned
}

/// What a probed key means for a candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyVerdict {
    Match,
    Revoked,
    /// The server presented a key of a pinned type that is not the pinned key.
    Mismatch,
}

/// Compares a probed blob with the pins.
#[must_use]
pub fn verdict(pinned: &PinnedKeys, blob: &[u8]) -> KeyVerdict {
    if pinned.revoked.iter().any(|r| r == blob) {
        KeyVerdict::Revoked
    } else if pinned.accepted.iter().any(|(_, b)| b == blob) {
        KeyVerdict::Match
    } else {
        KeyVerdict::Mismatch
    }
}

/// HMAC-SHA1 (RFC 2104), as OpenSSH uses for hashed known_hosts names.
#[must_use]
pub fn hmac_sha1(key: &[u8], message: &[u8]) -> [u8; 20] {
    const BLOCK: usize = 64;
    let mut k = [0u8; BLOCK];
    if key.len() > BLOCK {
        k[..20].copy_from_slice(&Sha1::digest(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; BLOCK];
    let mut opad = [0x5cu8; BLOCK];
    for i in 0..BLOCK {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let inner = Sha1::new().chain_update(ipad).chain_update(message).finalize();
    Sha1::new().chain_update(opad).chain_update(inner).finalize().into()
}

fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star, mut mark) = (None::<usize>, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            mark = ti;
            pi += 1;
        } else if let Some(s) = star {
            pi = s + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

// ---------------------------------------------------------------------------------------------
// ssh-known-hosts --seed
// ---------------------------------------------------------------------------------------------

/// The names under which a host's key may already be trusted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SeedSource {
    /// Canonical host name the keys are copied to.
    pub host: String,
    /// Names, aliases and addresses (with `[addr]:port` forms) to look up.
    pub names: Vec<String>,
}

/// One key the planner would add under the canonical name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SeedAddition {
    pub host: String,
    pub key_type: String,
    pub fingerprint: String,
    /// `file:line name` for each trusted entry that carries this key.
    pub evidence: Vec<String>,
    /// The line to append (`<host> <type> <base64>`).
    pub line: String,
}

/// Something the planner refused to decide.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SeedIssue {
    pub host: String,
    pub key_type: Option<String>,
    pub reason: String,
    pub evidence: Vec<String>,
}

/// The plan `ssh-known-hosts --seed` prints and, with `--apply`, appends.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SeedPlan {
    pub additions: Vec<SeedAddition>,
    pub already_present: Vec<String>,
    pub ambiguous: Vec<SeedIssue>,
    pub no_trusted_key: Vec<String>,
}

/// Key type -> blob -> evidence lines.
type KeysByType = BTreeMap<String, BTreeMap<Vec<u8>, Vec<String>>>;

/// Plans which already-trusted keys to copy under each canonical host name.
///
/// Only keys from existing, unrevoked entries are considered: nothing is fetched from the network,
/// so nothing is trusted on first use. A key type is skipped and reported when its sources carry
/// different keys, when the same key is found for more than one fleet host (for example a reused
/// DHCP address), or when the canonical name already pins a different key of that type.
#[must_use]
pub fn plan_seed(sources: &[SeedSource], lines: &[KnownHostLine]) -> SeedPlan {
    let b64 = base64::engine::general_purpose::STANDARD;
    let revoked: Vec<&Vec<u8>> = lines
        .iter()
        .filter(|l| l.marker == Marker::Revoked)
        .map(|l| &l.key_blob)
        .collect();
    let mut found: BTreeMap<String, KeysByType> = BTreeMap::new();
    for src in sources {
        let entry = found.entry(src.host.clone()).or_default();
        for name in &src.names {
            if name.eq_ignore_ascii_case(&src.host) {
                continue;
            }
            for l in lines.iter().filter(|l| l.marker == Marker::None && l.matches(name)) {
                if revoked.contains(&&l.key_blob) {
                    continue;
                }
                entry
                    .entry(l.key_type.clone())
                    .or_default()
                    .entry(l.key_blob.clone())
                    .or_default()
                    .push(format!("{}:{} {name}", l.file.display(), l.line_no));
            }
        }
    }
    // A blob seen for two hosts is ambiguous for both. Keys already pinned under a canonical name
    // count too: a stale address of host B that now carries host A's pinned key must not donate
    // it to B.
    let mut owners: BTreeMap<Vec<u8>, BTreeSet<String>> = BTreeMap::new();
    for (host, types) in &found {
        for blobs in types.values() {
            for blob in blobs.keys() {
                owners.entry(blob.clone()).or_default().insert(host.clone());
            }
        }
    }
    for src in sources {
        for (_, blob) in pinned_keys_for(&src.host, lines).accepted {
            owners.entry(blob).or_default().insert(src.host.clone());
        }
    }
    let mut plan = SeedPlan::default();
    for src in sources {
        let types = found.get(&src.host).cloned().unwrap_or_default();
        let current = pinned_keys_for(&src.host, lines);
        if types.is_empty() && current.accepted.is_empty() {
            plan.no_trusted_key.push(src.host.clone());
            continue;
        }
        for (key_type, blobs) in types {
            let evidence: Vec<String> = blobs.values().flatten().cloned().collect();
            if blobs.len() > 1 {
                plan.ambiguous.push(SeedIssue {
                    host: src.host.clone(),
                    key_type: Some(key_type.clone()),
                    reason: format!("{} different {key_type} keys among the trusted names", blobs.len()),
                    evidence,
                });
                continue;
            }
            let Some((blob, _)) = blobs.iter().next() else { continue };
            let shared: Vec<String> = owners
                .get(blob)
                .map(|o| o.iter().filter(|h| **h != src.host).cloned().collect())
                .unwrap_or_default();
            if !shared.is_empty() {
                plan.ambiguous.push(SeedIssue {
                    host: src.host.clone(),
                    key_type: Some(key_type.clone()),
                    reason: format!("the same key is also trusted for {}", shared.join(", ")),
                    evidence,
                });
                continue;
            }
            if current.accepted.iter().any(|(_, b)| b == blob) {
                plan.already_present.push(format!("{} {key_type}", src.host));
                continue;
            }
            if current.accepted.iter().any(|(t, _)| *t == key_type) {
                plan.ambiguous.push(SeedIssue {
                    host: src.host.clone(),
                    key_type: Some(key_type.clone()),
                    reason: format!("{} already pins a different {key_type} key", src.host),
                    evidence,
                });
                continue;
            }
            plan.additions.push(SeedAddition {
                host: src.host.clone(),
                key_type: key_type.clone(),
                fingerprint: crate::ssh_wire::fingerprint(blob),
                evidence,
                line: format!("{} {key_type} {}", src.host, b64.encode(blob)),
            });
        }
    }
    plan
}

#[cfg(test)]
mod tests {
    //! Review register: tests/ssh-resolver-review.json.
    use super::*;

    const FIXTURE_KEY: &str = "AAAAC3NzaC1lZDI1NTE5AAAAIKcqBcL2QRda5FZNlrf/HPmsqqc4IduxylOm4LQww5+A";
    // `ssh-keygen -H` output for "dtm-p1gen9" and FIXTURE_KEY (throwaway key, 2026-12-01).
    const FIXTURE_HASHED: &str = "|1|RsWh3aqFXEM735QOmmjEXKkWzd8=|GUgSoDjExoOXDZnNsIk3uYG2vKw=";

    fn parse(text: &str) -> Vec<KnownHostLine> {
        parse_known_hosts(text, Path::new("kh"))
    }

    fn blob(b64: &str) -> Vec<u8> {
        base64::engine::general_purpose::STANDARD.decode(b64).unwrap()
    }

    // Protects: hashed known_hosts names (HashKnownHosts yes, the fleet default) match through
    // HMAC-SHA1. Detects: a resolver that finds no pinned key on any host with hashed entries and
    // refuses every connection. Needs: a fixture produced by `ssh-keygen -H`.
    // Breadcrumb: src/known_hosts.rs KnownHostLine::matches, hmac_sha1.
    #[test]
    fn hashed_entry_produced_by_ssh_keygen_matches_only_its_name() {
        let lines = parse(&format!("{FIXTURE_HASHED} ssh-ed25519 {FIXTURE_KEY}\n"));
        assert_eq!(lines.len(), 1);
        assert!(lines[0].matches("dtm-p1gen9"));
        assert!(lines[0].matches("DTM-P1GEN9"));
        assert!(!lines[0].matches("dtm-p1gen7"));
    }

    // Protects: the HMAC primitive equals RFC 2202 test case 1. Detects: a hand-rolled HMAC that
    // silently differs from OpenSSH. Needs: nothing. Breadcrumb: hmac_sha1.
    #[test]
    fn hmac_sha1_matches_rfc2202_case_1() {
        let mac = hmac_sha1(&[0x0b; 20], b"Hi There");
        assert_eq!(hex::encode(mac), "b617318655057264e28bc0b6fb378c8ef146be00");
    }

    // Protects: pattern lists, wildcards and negation follow OpenSSH. Detects: an alias that
    // matches a negated or unrelated line and borrows another host's key. Needs: nothing.
    // Breadcrumb: KnownHostLine::matches.
    #[test]
    fn patterns_support_lists_wildcards_and_negation() {
        let lines = parse(&format!("dtm-*,!dtm-work,alpha ssh-ed25519 {FIXTURE_KEY}\n"));
        assert!(lines[0].matches("dtm-p1gen9"));
        assert!(lines[0].matches("alpha"));
        assert!(!lines[0].matches("dtm-work"));
        assert!(!lines[0].matches("beta"));
    }

    // Protects: @revoked removes a key even when another line pins it, and @cert-authority lines
    // never pin a host key. Detects: connecting through a path whose key the owner revoked.
    // Needs: nothing. Breadcrumb: pinned_keys_for, verdict.
    #[test]
    fn revoked_and_cert_authority_lines_never_pin() {
        let text = format!(
            "dtm-p1gen9 ssh-ed25519 {FIXTURE_KEY}\n@revoked * ssh-ed25519 {FIXTURE_KEY}\n@cert-authority dtm-p1gen9 ssh-ed25519 {FIXTURE_KEY}\n"
        );
        let pinned = pinned_keys_for("dtm-p1gen9", &parse(&text));
        assert!(pinned.accepted.is_empty());
        assert_eq!(verdict(&pinned, &blob(FIXTURE_KEY)), KeyVerdict::Revoked);
    }

    // Protects: an alias is looked up verbatim, so a pin under the alias matches regardless of
    // port, and a `[alias]:port` line does not stand in for it. Detects: dtm-work (port 31415)
    // pins that ssh would use but the resolver would miss, or the reverse. Needs: nothing.
    // Breadcrumb: pinned_keys_for.
    #[test]
    fn alias_lookup_is_verbatim_without_port_wrapper() {
        let text = format!("[dtm-work]:31415 ssh-ed25519 {FIXTURE_KEY}\n");
        assert!(pinned_keys_for("dtm-work", &parse(&text)).accepted.is_empty());
        let text = format!("dtm-work ssh-ed25519 {FIXTURE_KEY}\n");
        assert_eq!(pinned_keys_for("dtm-work", &parse(&text)).key_types(), ["ssh-ed25519"]);
    }

    fn other_key(seed: u8) -> String {
        base64::engine::general_purpose::STANDARD.encode(crate::ssh_wire::tests::ed25519_blob(seed))
    }

    // Protects: seeding copies only keys already trusted under a known name or address, and
    // reports conflicts instead of choosing. Detects: TOFU (a key nobody trusted becoming pinned)
    // or a reused DHCP address donating another host's key. Needs: nothing.
    // Breadcrumb: plan_seed.
    #[test]
    fn seed_copies_trusted_keys_and_reports_ambiguity() {
        let gen9 = other_key(9);
        let gen7 = other_key(7);
        let text = format!(
            "{FIXTURE_HASHED} ssh-ed25519 {FIXTURE_KEY}\n\
             198.51.100.2 ssh-rsa {gen9}\n\
             dtm-p1gen9-usb4-pinned ssh-ed25519 {FIXTURE_KEY}\n\
             192.0.2.50 ssh-ed25519 {gen7}\n\
             dtm-p1gen7-ts ssh-ed25519 {gen7}\n"
        );
        let lines = parse(&text);
        let sources = vec![
            SeedSource {
                host: "dtm-p1gen9".to_string(),
                names: vec![
                    "dtm-p1gen9".into(),
                    "198.51.100.2".into(),
                    "dtm-p1gen9-usb4-pinned".into(),
                ],
            },
            SeedSource {
                host: "dtm-p1gen7".to_string(),
                names: vec!["dtm-p1gen7-ts".into(), "192.0.2.50".into()],
            },
            SeedSource {
                host: "dtm-carbon".to_string(),
                names: vec!["192.0.2.50".into()],
            },
            SeedSource {
                host: "dtm-nas".to_string(),
                names: vec!["nas".into()],
            },
        ];
        let plan = plan_seed(&sources, &lines);
        // gen9: ed25519 already pinned (hashed line), rsa copied from the tailnet address.
        assert_eq!(plan.already_present, ["dtm-p1gen9 ssh-ed25519"]);
        assert_eq!(plan.additions.len(), 1, "{plan:?}");
        assert_eq!(plan.additions[0].host, "dtm-p1gen9");
        assert_eq!(plan.additions[0].key_type, "ssh-rsa");
        assert!(plan.additions[0].line.starts_with("dtm-p1gen9 ssh-rsa "));
        // gen7's key is also trusted under an address listed for dtm-carbon: ambiguous for both.
        let ambiguous: BTreeSet<&str> = plan.ambiguous.iter().map(|i| i.host.as_str()).collect();
        assert_eq!(ambiguous, BTreeSet::from(["dtm-carbon", "dtm-p1gen7"]));
        assert_eq!(plan.no_trusted_key, ["dtm-nas"]);
    }

    // Protects: a key already pinned under host A's canonical name is never seeded under host B,
    // even when B's only evidence is a stale address that now carries A's key (a reused DHCP
    // lease). Detects: B's name pinned to A's key, which would let `connect` and ssh accept A
    // as B. Needs: nothing. Breadcrumb: plan_seed (cross-host owners include canonical pins).
    #[test]
    fn seed_reports_a_key_already_pinned_under_another_canonical_name() {
        let gen7 = other_key(7);
        let text = format!("dtm-p1gen7 ssh-ed25519 {gen7}\n192.0.2.50 ssh-ed25519 {gen7}\n");
        let sources = vec![
            SeedSource {
                host: "dtm-p1gen7".into(),
                names: vec!["dtm-p1gen7".into()],
            },
            SeedSource {
                host: "dtm-super-nuc".into(),
                names: vec!["192.0.2.50".into()],
            },
        ];
        let plan = plan_seed(&sources, &parse(&text));
        assert!(!plan.additions.iter().any(|a| a.host == "dtm-super-nuc"), "{plan:?}");
        let issue = plan
            .ambiguous
            .iter()
            .find(|i| i.host == "dtm-super-nuc")
            .expect("reported");
        assert!(issue.reason.contains("dtm-p1gen7"), "{}", issue.reason);
    }

    // Protects: two different keys of one type for a host are never resolved by the planner.
    // Detects: silently picking one of two conflicting pins. Needs: nothing. Breadcrumb: plan_seed.
    #[test]
    fn seed_refuses_conflicting_keys_of_one_type() {
        let text = format!(
            "dtm-p1gen9-ts ssh-ed25519 {}\ndtm-p1gen9-tb ssh-ed25519 {}\n",
            other_key(1),
            other_key(2)
        );
        let plan = plan_seed(
            &[SeedSource {
                host: "dtm-p1gen9".into(),
                names: vec!["dtm-p1gen9-ts".into(), "dtm-p1gen9-tb".into()],
            }],
            &parse(&text),
        );
        assert!(plan.additions.is_empty());
        assert_eq!(plan.ambiguous.len(), 1);
        assert_eq!(plan.ambiguous[0].evidence.len(), 2);
    }
}
