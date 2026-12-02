//! Minimal SSH transport client that reads a server's host key: an `ssh-keyscan` equivalent.
//!
//! The probe sends its identification and a KEXINIT that offers only curve25519 key exchange and
//! only the host-key algorithms the caller already pins, sends a KEX_ECDH_INIT carrying a random
//! 32-byte public value, reads the KEX_ECDH_REPLY and returns the host key blob from it. It never
//! derives keys, verifies the exchange signature or authenticates.
//!
//! That is deliberate. `pcai-tb connect` uses the blob to choose a path (discard a candidate
//! address that answers with another host's key), and `ssh` then runs a full key exchange with
//! `StrictHostKeyChecking yes` against the same `known_hosts` entry. ssh is the authenticator;
//! this probe is a path selector. See docs/networking/ssh-resolution.md.

use base64::Engine;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Identification string the probe sends (RFC 4253 section 4.2).
pub const CLIENT_IDENT: &str = "SSH-2.0-pcai_tb_keyprobe_1";

const MSG_DISCONNECT: u8 = 1;
const MSG_IGNORE: u8 = 2;
const MSG_UNIMPLEMENTED: u8 = 3;
const MSG_DEBUG: u8 = 4;
const MSG_KEXINIT: u8 = 20;
const MSG_KEX_ECDH_INIT: u8 = 30;
const MSG_KEX_ECDH_REPLY: u8 = 31;

/// Largest packet the probe accepts. A KEXINIT with post-quantum lists or an RSA-4096 reply is a
/// few KiB; anything near this bound is not an SSH server.
const MAX_PACKET: usize = 256 * 1024;
/// Bytes the probe reads while looking for the server identification line.
const MAX_PRE_IDENT: usize = 16 * 1024;

const KEX_ALGORITHMS: &[&str] = &["curve25519-sha256", "curve25519-sha256@libssh.org"];
const CIPHERS: &str =
    "chacha20-poly1305@openssh.com,aes128-ctr,aes192-ctr,aes256-ctr,aes128-gcm@openssh.com,aes256-gcm@openssh.com";
const MACS: &str =
    "hmac-sha2-256-etm@openssh.com,hmac-sha2-512-etm@openssh.com,hmac-sha2-256,hmac-sha2-512,umac-128-etm@openssh.com";

/// What the probe learned from the server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostKeyProbe {
    /// The server's identification line without CR/LF.
    pub server_ident: String,
    /// The host-key algorithm both sides negotiated.
    pub algorithm: String,
    /// The host key blob (`string K_S` of the reply), as stored base64-encoded in known_hosts.
    pub key_blob: Vec<u8>,
}

impl HostKeyProbe {
    /// The key type named inside the blob (for example `ssh-ed25519` or `ssh-rsa`).
    #[must_use]
    pub fn key_type(&self) -> Option<String> {
        let mut r = Reader::new(&self.key_blob);
        r.string().and_then(|t| String::from_utf8(t.to_vec()).ok())
    }

    /// OpenSSH-style `SHA256:` fingerprint of the key blob.
    #[must_use]
    pub fn fingerprint(&self) -> String {
        fingerprint(&self.key_blob)
    }
}

/// OpenSSH-style `SHA256:<base64 without padding>` fingerprint of a public key blob.
#[must_use]
pub fn fingerprint(blob: &[u8]) -> String {
    let digest = Sha256::digest(blob);
    format!(
        "SHA256:{}",
        base64::engine::general_purpose::STANDARD_NO_PAD.encode(digest)
    )
}

/// Why a probe produced no host key.
#[derive(Debug)]
pub enum ProbeError {
    /// The socket failed or closed.
    Io(std::io::Error),
    /// The peer is not speaking SSH-2 as expected.
    Protocol(String),
    /// The server sent SSH_MSG_DISCONNECT.
    Disconnected(String),
    /// The server offers none of the host-key algorithms pinned for the alias. This is
    /// "unverifiable", never a mismatch.
    NoCommonHostKeyAlgorithm { server: Vec<String> },
    /// The server offers no curve25519 key exchange.
    NoCommonKex { server: Vec<String> },
}

impl std::fmt::Display for ProbeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "i/o: {e}"),
            Self::Protocol(m) => write!(f, "protocol: {m}"),
            Self::Disconnected(m) => write!(f, "server disconnected: {m}"),
            Self::NoCommonHostKeyAlgorithm { server } => {
                write!(
                    f,
                    "server offers no pinned host-key algorithm (server: {})",
                    server.join(",")
                )
            }
            Self::NoCommonKex { server } => {
                write!(
                    f,
                    "server offers no curve25519 key exchange (server: {})",
                    server.join(",")
                )
            }
        }
    }
}

impl std::error::Error for ProbeError {}

impl From<std::io::Error> for ProbeError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Host-key algorithms to offer for the key types pinned in known_hosts, most preferred first.
/// An RSA key is offered with the SHA-2 signature algorithms before legacy `ssh-rsa`; types this
/// probe cannot name (certificates, unknown types) are skipped.
#[must_use]
pub fn host_key_algorithms_for(key_types: &[String]) -> Vec<String> {
    const PREFERENCE: &[(&str, &[&str])] = &[
        ("ssh-ed25519", &["ssh-ed25519"]),
        ("sk-ssh-ed25519@openssh.com", &["sk-ssh-ed25519@openssh.com"]),
        ("ecdsa-sha2-nistp256", &["ecdsa-sha2-nistp256"]),
        ("ecdsa-sha2-nistp384", &["ecdsa-sha2-nistp384"]),
        ("ecdsa-sha2-nistp521", &["ecdsa-sha2-nistp521"]),
        (
            "sk-ecdsa-sha2-nistp256@openssh.com",
            &["sk-ecdsa-sha2-nistp256@openssh.com"],
        ),
        ("ssh-rsa", &["rsa-sha2-512", "rsa-sha2-256", "ssh-rsa"]),
    ];
    let mut out = Vec::new();
    for (key_type, algorithms) in PREFERENCE {
        if key_types.iter().any(|t| t == key_type) {
            out.extend(algorithms.iter().map(|a| (*a).to_string()));
        }
    }
    out
}

/// Reads the server's host key over `stream`, offering only `host_key_algorithms`.
///
/// # Errors
/// Returns a [`ProbeError`] when the stream fails, the peer is not an SSH-2 server, the server
/// disconnects, or no curve25519 exchange or pinned host-key algorithm is shared.
pub async fn probe_host_key<S>(stream: &mut S, host_key_algorithms: &[String]) -> Result<HostKeyProbe, ProbeError>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    if host_key_algorithms.is_empty() {
        return Err(ProbeError::Protocol("no host-key algorithm to offer".to_string()));
    }
    // Identification and KEXINIT go out at once: RFC 4253 lets both sides send without waiting,
    // which saves a round trip on a slow server.
    let mut first = format!("{CLIENT_IDENT}\r\n").into_bytes();
    first.extend(encode_packet(&build_kexinit(host_key_algorithms)));
    stream.write_all(&first).await?;
    stream.flush().await?;

    let mut conn = PacketReader::default();
    let server_ident = conn.read_ident(stream).await?;

    let kexinit = conn.read_payload_skipping_noise(stream).await?;
    if kexinit.first() != Some(&MSG_KEXINIT) {
        return Err(ProbeError::Protocol(format!(
            "expected KEXINIT, got message {}",
            kexinit.first().copied().unwrap_or(0)
        )));
    }
    let server = parse_kexinit(&kexinit)?;
    if !KEX_ALGORITHMS.iter().any(|k| server.kex.iter().any(|s| s == k)) {
        return Err(ProbeError::NoCommonKex { server: server.kex });
    }
    // RFC 4253 section 7.1: the first client algorithm the server also supports.
    let Some(algorithm) = host_key_algorithms
        .iter()
        .find(|a| server.host_key.iter().any(|s| s == *a))
        .cloned()
    else {
        return Err(ProbeError::NoCommonHostKeyAlgorithm {
            server: server.host_key,
        });
    };

    let mut init = vec![MSG_KEX_ECDH_INIT];
    put_string(&mut init, &ephemeral_public_value());
    stream.write_all(&encode_packet(&init)).await?;
    stream.flush().await?;

    let reply = conn.read_payload_skipping_noise(stream).await?;
    if reply.first() != Some(&MSG_KEX_ECDH_REPLY) {
        return Err(ProbeError::Protocol(format!(
            "expected KEX_ECDH_REPLY, got message {}",
            reply.first().copied().unwrap_or(0)
        )));
    }
    let mut r = Reader::new(&reply[1..]);
    let key_blob = r
        .string()
        .ok_or_else(|| ProbeError::Protocol("truncated KEX_ECDH_REPLY".to_string()))?
        .to_vec();
    // A courteous disconnect; the server would otherwise log a timeout. Failure is irrelevant.
    let mut bye = vec![MSG_DISCONNECT];
    bye.extend(11u32.to_be_bytes()); // SSH_DISCONNECT_BY_APPLICATION
    put_string(&mut bye, b"pcai-tb host key probe");
    put_string(&mut bye, b"");
    let _ = stream.write_all(&encode_packet(&bye)).await;
    let _ = stream.shutdown().await;
    Ok(HostKeyProbe {
        server_ident,
        algorithm,
        key_blob,
    })
}

/// Server algorithm lists the probe needs from a KEXINIT payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KexInitLists {
    pub kex: Vec<String>,
    pub host_key: Vec<String>,
}

/// Parses the first two name-lists of a KEXINIT payload (message byte included).
///
/// # Errors
/// Fails on a truncated or non-KEXINIT payload.
pub fn parse_kexinit(payload: &[u8]) -> Result<KexInitLists, ProbeError> {
    if payload.first() != Some(&MSG_KEXINIT) || payload.len() < 17 {
        return Err(ProbeError::Protocol("malformed KEXINIT".to_string()));
    }
    let mut r = Reader::new(&payload[17..]);
    let mut lists = Vec::with_capacity(2);
    for _ in 0..2 {
        let raw = r
            .string()
            .ok_or_else(|| ProbeError::Protocol("truncated KEXINIT".to_string()))?;
        let text = String::from_utf8_lossy(raw);
        lists.push(
            text.split(',')
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect::<Vec<_>>(),
        );
    }
    let host_key = lists.pop().unwrap_or_default();
    let kex = lists.pop().unwrap_or_default();
    Ok(KexInitLists { kex, host_key })
}

/// Builds the probe's KEXINIT payload.
#[must_use]
pub fn build_kexinit(host_key_algorithms: &[String]) -> Vec<u8> {
    let mut p = vec![MSG_KEXINIT];
    p.extend_from_slice(&random_bytes::<16>());
    put_string(&mut p, KEX_ALGORITHMS.join(",").as_bytes());
    put_string(&mut p, host_key_algorithms.join(",").as_bytes());
    put_string(&mut p, CIPHERS.as_bytes());
    put_string(&mut p, CIPHERS.as_bytes());
    put_string(&mut p, MACS.as_bytes());
    put_string(&mut p, MACS.as_bytes());
    put_string(&mut p, b"none");
    put_string(&mut p, b"none");
    put_string(&mut p, b"");
    put_string(&mut p, b"");
    p.push(0); // first_kex_packet_follows
    p.extend(0u32.to_be_bytes()); // reserved
    p
}

/// Frames a payload as an unencrypted SSH binary packet (RFC 4253 section 6).
#[must_use]
pub fn encode_packet(payload: &[u8]) -> Vec<u8> {
    const BLOCK: usize = 8;
    let mut padding = BLOCK - ((5 + payload.len()) % BLOCK);
    if padding < 4 {
        padding += BLOCK;
    }
    let packet_len = 1 + payload.len() + padding;
    let mut out = Vec::with_capacity(4 + packet_len);
    out.extend((packet_len as u32).to_be_bytes());
    out.push(padding as u8);
    out.extend_from_slice(payload);
    out.extend(std::iter::repeat_n(0u8, padding));
    out
}

/// Appends an SSH `string` (uint32 length + bytes).
pub fn put_string(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend((bytes.len() as u32).to_be_bytes());
    out.extend_from_slice(bytes);
}

/// A random-looking 32-byte X25519 public value. It is never used to derive a secret, so it only
/// has to be unpredictable enough not to be a low-order point; SHA-256 of time and process state
/// is that without a new dependency.
fn ephemeral_public_value() -> [u8; 32] {
    random_bytes::<32>()
}

fn random_bytes<const N: usize>() -> [u8; N] {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    let mut h = Sha256::new();
    h.update(nanos.to_le_bytes());
    h.update(std::process::id().to_le_bytes());
    h.update(COUNTER.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    let stack_marker = 0u8;
    h.update((std::ptr::addr_of!(stack_marker) as usize).to_le_bytes());
    let digest = h.finalize();
    let mut out = [0u8; N];
    for (i, b) in out.iter_mut().enumerate() {
        *b = digest[i % digest.len()] ^ (i as u8).wrapping_mul(31);
    }
    out
}

/// Cursor over SSH wire data.
pub struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    #[must_use]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Reads a `uint32`.
    ///
    /// `None` when fewer than four bytes remain.
    pub fn u32(&mut self) -> Option<u32> {
        let bytes = self.data.get(self.pos..self.pos + 4)?;
        self.pos += 4;
        Some(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// Reads a `string`.
    ///
    /// `None` when the length prefix exceeds the remaining data.
    pub fn string(&mut self) -> Option<&'a [u8]> {
        let len = self.u32()? as usize;
        let end = self.pos.checked_add(len)?;
        let bytes = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(bytes)
    }
}

#[derive(Default)]
struct PacketReader {
    buf: Vec<u8>,
}

impl PacketReader {
    async fn fill<S: AsyncRead + Unpin>(&mut self, stream: &mut S, need: usize) -> Result<(), ProbeError> {
        let mut chunk = [0u8; 4096];
        while self.buf.len() < need {
            let n = stream.read(&mut chunk).await?;
            if n == 0 {
                return Err(ProbeError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "server closed the connection",
                )));
            }
            self.buf.extend_from_slice(&chunk[..n]);
        }
        Ok(())
    }

    async fn read_ident<S: AsyncRead + Unpin>(&mut self, stream: &mut S) -> Result<String, ProbeError> {
        loop {
            if let Some(nl) = self.buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = self.buf.drain(..=nl).collect();
                let text = String::from_utf8_lossy(&line)
                    .trim_end_matches(['\r', '\n'])
                    .to_string();
                if text.starts_with("SSH-") {
                    if text.starts_with("SSH-2.0-") || text.starts_with("SSH-1.99-") {
                        return Ok(text);
                    }
                    return Err(ProbeError::Protocol(format!("unsupported protocol version: {text}")));
                }
                // RFC 4253 lets a server send other lines before its identification.
                continue;
            }
            if self.buf.len() > MAX_PRE_IDENT {
                return Err(ProbeError::Protocol("no SSH identification line".to_string()));
            }
            let have = self.buf.len();
            self.fill(stream, have + 1).await?;
        }
    }

    async fn read_payload<S: AsyncRead + Unpin>(&mut self, stream: &mut S) -> Result<Vec<u8>, ProbeError> {
        self.fill(stream, 4).await?;
        let packet_len = u32::from_be_bytes([self.buf[0], self.buf[1], self.buf[2], self.buf[3]]) as usize;
        if !(5..=MAX_PACKET).contains(&packet_len) {
            return Err(ProbeError::Protocol(format!("implausible packet length {packet_len}")));
        }
        self.fill(stream, 4 + packet_len).await?;
        let packet: Vec<u8> = self.buf.drain(..4 + packet_len).collect();
        let padding = packet[4] as usize;
        if padding + 1 > packet_len {
            return Err(ProbeError::Protocol("padding exceeds packet".to_string()));
        }
        Ok(packet[5..4 + packet_len - padding].to_vec())
    }

    async fn read_payload_skipping_noise<S: AsyncRead + Unpin>(
        &mut self,
        stream: &mut S,
    ) -> Result<Vec<u8>, ProbeError> {
        loop {
            let payload = self.read_payload(stream).await?;
            match payload.first().copied() {
                Some(MSG_IGNORE | MSG_DEBUG | MSG_UNIMPLEMENTED) => {}
                Some(MSG_DISCONNECT) => {
                    let mut r = Reader::new(payload.get(1..).unwrap_or_default());
                    let code = r.u32().unwrap_or(0);
                    let text = r
                        .string()
                        .map(|t| String::from_utf8_lossy(t).to_string())
                        .unwrap_or_default();
                    return Err(ProbeError::Disconnected(format!("code {code}: {text}")));
                }
                Some(_) => return Ok(payload),
                None => return Err(ProbeError::Protocol("empty packet".to_string())),
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    //! Wire tests against an in-memory server. Review register: tests/ssh-resolver-review.json.
    use super::*;
    use tokio::io::duplex;

    /// A fixture host key blob: `string "ssh-ed25519"` + `string <32 bytes>`.
    pub(crate) fn ed25519_blob(seed: u8) -> Vec<u8> {
        let mut blob = Vec::new();
        put_string(&mut blob, b"ssh-ed25519");
        put_string(&mut blob, &[seed; 32]);
        blob
    }

    /// Minimal fake sshd: sends `banner_lines`, a KEXINIT offering `host_key_algs`, then answers the
    /// first KEX_ECDH_INIT with `key_blob`. Returns the algorithms the client offered.
    pub(crate) async fn fake_server<S: AsyncRead + AsyncWrite + Unpin>(
        mut s: S,
        banner_lines: &[&str],
        host_key_algs: &str,
        key_blob: Vec<u8>,
    ) -> Option<Vec<String>> {
        let mut out = Vec::new();
        for line in banner_lines {
            out.extend_from_slice(line.as_bytes());
            out.extend_from_slice(b"\r\n");
        }
        let mut kexinit = vec![MSG_KEXINIT];
        kexinit.extend([7u8; 16]);
        put_string(&mut kexinit, b"sntrup761x25519-sha512,curve25519-sha256");
        put_string(&mut kexinit, host_key_algs.as_bytes());
        for _ in 0..8 {
            put_string(&mut kexinit, b"none");
        }
        kexinit.push(0);
        kexinit.extend(0u32.to_be_bytes());
        // A DEBUG packet before KEXINIT exercises the noise skipping.
        let mut debug = vec![MSG_DEBUG, 0];
        put_string(&mut debug, b"hello");
        put_string(&mut debug, b"");
        out.extend(encode_packet(&debug));
        out.extend(encode_packet(&kexinit));
        s.write_all(&out).await.ok()?;
        let mut reader = PacketReader::default();
        let _ident = reader.read_ident(&mut s).await.ok()?;
        let client_kexinit = reader.read_payload(&mut s).await.ok()?;
        let offered = parse_kexinit(&client_kexinit).ok()?.host_key;
        let init = reader.read_payload(&mut s).await.ok()?;
        if init.first() != Some(&MSG_KEX_ECDH_INIT) {
            return None;
        }
        let mut reply = vec![MSG_KEX_ECDH_REPLY];
        put_string(&mut reply, &key_blob);
        put_string(&mut reply, &[9u8; 32]);
        put_string(&mut reply, b"signature-not-checked");
        s.write_all(&encode_packet(&reply)).await.ok()?;
        Some(offered)
    }

    // Protects: the keyscan-equivalent returns the exact K_S blob the server sends, after banner
    // pre-lines and DEBUG noise, offering only the pinned algorithms.
    // Detects: a framing or parsing bug that would make every candidate look like a mismatch (ssh
    // never connects) or match the wrong bytes. Needs: nothing (in-memory duplex).
    // Breadcrumb: src/ssh_wire.rs probe_host_key.
    #[tokio::test]
    async fn probe_reads_host_key_blob_after_banner_noise() {
        let (mut client, server) = duplex(64 * 1024);
        let blob = ed25519_blob(0x42);
        let srv = tokio::spawn(fake_server(
            server,
            &["Welcome", "SSH-2.0-OpenSSH_for_Windows_10.4"],
            "rsa-sha2-512,ssh-ed25519",
            blob.clone(),
        ));
        let probe = probe_host_key(&mut client, &host_key_algorithms_for(&["ssh-ed25519".to_string()]))
            .await
            .expect("probe");
        assert_eq!(probe.key_blob, blob);
        assert_eq!(probe.algorithm, "ssh-ed25519");
        assert_eq!(probe.key_type().as_deref(), Some("ssh-ed25519"));
        assert_eq!(probe.server_ident, "SSH-2.0-OpenSSH_for_Windows_10.4");
        assert_eq!(srv.await.unwrap(), Some(vec!["ssh-ed25519".to_string()]));
    }

    // Protects: a server that offers none of the pinned host-key algorithms is reported as
    // unverifiable, never as a key mismatch. Detects: a mismatch warning (and a hint drop) for a
    // host that only lacks a pinned key of the type it serves. Needs: nothing.
    // Breadcrumb: src/ssh_wire.rs probe_host_key.
    #[tokio::test]
    async fn probe_reports_no_common_host_key_algorithm() {
        let (mut client, server) = duplex(64 * 1024);
        tokio::spawn(fake_server(server, &["SSH-2.0-x"], "rsa-sha2-512", ed25519_blob(1)));
        let err = probe_host_key(&mut client, &["ssh-ed25519".to_string()])
            .await
            .expect_err("no common algorithm");
        assert!(matches!(err, ProbeError::NoCommonHostKeyAlgorithm { .. }), "{err}");
    }

    // Protects: a non-SSH listener is rejected as a protocol error. Detects: a probe that hangs or
    // accepts an HTTP server's bytes as a host key. Needs: nothing. Breadcrumb: read_ident.
    #[tokio::test]
    async fn probe_rejects_non_ssh_peer() {
        let (mut client, mut server) = duplex(64 * 1024);
        tokio::spawn(async move {
            let _ = server.write_all(b"HTTP/1.1 400 Bad Request\r\n\r\n").await;
            let _ = server.shutdown().await;
            let mut sink = Vec::new();
            let _ = server.read_to_end(&mut sink).await;
        });
        let err = probe_host_key(&mut client, &["ssh-ed25519".to_string()])
            .await
            .expect_err("not ssh");
        assert!(matches!(err, ProbeError::Io(_) | ProbeError::Protocol(_)), "{err}");
    }

    // Protects: packet framing matches RFC 4253 (length covers padding byte, payload and padding;
    // padding >= 4; total a multiple of 8). Detects: an sshd rejecting the probe's KEXINIT.
    // Needs: nothing. Breadcrumb: encode_packet.
    #[test]
    fn packet_framing_is_block_aligned_with_minimum_padding() {
        for len in 0..40 {
            let p = encode_packet(&vec![1u8; len]);
            let packet_len = u32::from_be_bytes([p[0], p[1], p[2], p[3]]) as usize;
            assert_eq!(p.len(), 4 + packet_len);
            assert_eq!(p.len() % 8, 0);
            assert!(p[4] >= 4);
        }
    }

    // Protects: RSA pins offer SHA-2 signatures first and ed25519 is preferred over RSA.
    // Detects: a probe that negotiates legacy ssh-rsa (refused by current sshd) or an order that
    // makes the server present a key type that is not pinned. Needs: nothing.
    // Breadcrumb: host_key_algorithms_for.
    #[test]
    fn host_key_algorithm_offer_follows_pinned_types() {
        let algs = host_key_algorithms_for(&["ssh-rsa".to_string(), "ssh-ed25519".to_string()]);
        assert_eq!(algs, ["ssh-ed25519", "rsa-sha2-512", "rsa-sha2-256", "ssh-rsa"]);
        assert!(host_key_algorithms_for(&["ssh-ed25519-cert-v01@openssh.com".to_string()]).is_empty());
    }

    // Protects: fingerprints match OpenSSH's format so log lines compare with `ssh-keygen -lf`.
    // Detects: hex or padded base64 that an operator cannot match. Needs: nothing.
    // Breadcrumb: fingerprint.
    #[test]
    fn fingerprint_is_openssh_sha256_without_padding() {
        let fp = fingerprint(b"abc");
        assert_eq!(fp, "SHA256:ungWv48Bz+pBQUDeXa4iI7ADYaOWF3qctBD/YfIAFa0");
    }
}
