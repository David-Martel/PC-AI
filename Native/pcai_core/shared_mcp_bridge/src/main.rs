//! `shared-mcp-bridge [--dir <DIR>] [--timeout-secs <N>] <SERVICE> <URL>`: a stdio MCP server that forwards every
//! message to a shared streamable-HTTP MCP service with a bearer token read from `<DIR>/<SERVICE>.token`.
//!
//! It exists for MCP clients that can launch a stdio server but cannot add an `Authorization` header without the
//! literal token in their config (for example a client that does not expand environment variables in headers).
//! The token comes from the owner-only file, is checked by the same code as `shared-mcp-header`, and is never put
//! in argv, the environment of a child, or any log line.
//!
//! Exit codes: 0 when stdin closes; 1 when the token file is unusable; 2 for a usage error; 3 when the service
//! rejects the token (HTTP 401 or 403). Transport errors on one request become a JSON-RPC error for that request.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::thread::JoinHandle;
use std::time::Duration;

use reqwest::blocking::{Client, Response};
use reqwest::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use reqwest::StatusCode;
use serde_json::{json, Value};
use url::{Host, Url};

const USAGE: &str = "usage: shared-mcp-bridge [--dir <DIR>] [--timeout-secs <N>] <SERVICE> <URL>

Runs as a stdio MCP server and forwards each message to <URL> (http:// on a loopback address) with the bearer token
from <DIR>/<SERVICE>.token. Without --dir, DIR is $SHARED_MCP_TOKEN_DIR, else <home>/.config/shared-mcp.
--timeout-secs bounds each request (default 300).";

const DEFAULT_TIMEOUT_SECS: u64 = 300;
const SESSION_HEADER: &str = "Mcp-Session-Id";
const PROTOCOL_HEADER: &str = "MCP-Protocol-Version";

#[derive(Debug)]
struct Config {
    dir: Option<PathBuf>,
    service: String,
    url: Url,
    timeout: Duration,
}

enum Parsed {
    Help,
    Version,
    Run(Config),
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Parsed, String> {
    let mut dir = None;
    let mut timeout = None;
    let mut positional = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(Parsed::Help),
            "-V" | "--version" => return Ok(Parsed::Version),
            "--dir" => {
                let value = args.next().ok_or("--dir needs a value")?;
                if dir.replace(PathBuf::from(value)).is_some() {
                    return Err("--dir given twice".into());
                }
            }
            "--timeout-secs" => {
                let value = args.next().ok_or("--timeout-secs needs a value")?;
                let secs: u64 = value
                    .parse()
                    .ok()
                    .filter(|s| *s > 0)
                    .ok_or("--timeout-secs must be a positive integer")?;
                if timeout.replace(Duration::from_secs(secs)).is_some() {
                    return Err("--timeout-secs given twice".into());
                }
            }
            flag if flag.starts_with('-') => return Err(format!("unknown option {flag}")),
            _ => positional.push(arg),
        }
    }
    let [service, url] = <[String; 2]>::try_from(positional)
        .map_err(|_| "exactly two arguments are required: SERVICE and URL".to_string())?;
    Ok(Parsed::Run(Config {
        dir,
        service,
        url: check_url(&url)?,
        timeout: timeout.unwrap_or(Duration::from_secs(DEFAULT_TIMEOUT_SECS)),
    }))
}

/// Accepts only `http://` on a loopback host: the token travels without TLS, so it must not leave the machine.
fn check_url(raw: &str) -> Result<Url, String> {
    let url = Url::parse(raw).map_err(|e| format!("invalid URL: {e}"))?;
    if url.scheme() != "http" {
        return Err("URL must use http:// to a loopback address".into());
    }
    let loopback = match url.host() {
        Some(Host::Ipv4(ip)) => ip.is_loopback(),
        Some(Host::Ipv6(ip)) => ip.is_loopback(),
        Some(Host::Domain(d)) => d.eq_ignore_ascii_case("localhost"),
        None => false,
    };
    if !loopback {
        return Err("URL host must be loopback (127.0.0.1, ::1 or localhost): the token is sent without TLS".into());
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("URL must not carry credentials".into());
    }
    Ok(url)
}

fn log(msg: &str) {
    eprintln!("shared-mcp-bridge: {msg}");
}

/// What a forwarded message means for the bridge as a whole.
enum Outcome {
    Continue,
    /// The service rejected the token; no later request can succeed.
    AuthRejected,
}

struct Bridge {
    client: Client,
    url: Url,
    /// `Bearer <token>`. Never logged, never placed in argv or a child environment.
    auth: String,
    service: String,
    session: RwLock<Option<String>>,
    protocol: RwLock<Option<String>>,
    out: Mutex<std::io::Stdout>,
}

impl Bridge {
    /// Writes one JSON-RPC message as a single line on stdout.
    fn emit(&self, value: &Value) {
        let line = value.to_string();
        let mut out = self.out.lock().unwrap_or_else(PoisonError::into_inner);
        if writeln!(out, "{line}").and_then(|()| out.flush()).is_err() {
            log("could not write to stdout");
        }
    }

    /// Answers a client request with a JSON-RPC error; notifications and responses get nothing.
    fn reply_error(&self, id: Option<&Value>, code: i64, message: &str) {
        if let Some(id) = id {
            self.emit(&json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}}));
        }
    }

    fn remember_protocol(&self, value: &Value) {
        if let Some(v) = value.pointer("/result/protocolVersion").and_then(Value::as_str) {
            *self.protocol.write().unwrap_or_else(PoisonError::into_inner) = Some(v.to_owned());
        }
    }

    fn forward(&self, line: &str) -> Outcome {
        let Ok(msg) = serde_json::from_str::<Value>(line) else {
            log("ignored a stdin line that is not JSON");
            self.emit(&json!({"jsonrpc": "2.0", "id": null,
                "error": {"code": -32700, "message": "shared-mcp-bridge: stdin line is not JSON"}}));
            return Outcome::Continue;
        };
        // Only a request (method + id) expects an answer from us when forwarding fails.
        let request_id = msg.get("method").and(msg.get("id"));
        let is_initialize = msg.get("method").and_then(Value::as_str) == Some("initialize");

        let mut req = self
            .client
            .post(self.url.clone())
            .header(AUTHORIZATION, &self.auth)
            .header(CONTENT_TYPE, "application/json")
            .header(ACCEPT, "application/json, text/event-stream")
            .body(line.to_owned());
        if let Some(s) = self.session.read().unwrap_or_else(PoisonError::into_inner).clone() {
            req = req.header(SESSION_HEADER, s);
        }
        if let Some(p) = self.protocol.read().unwrap_or_else(PoisonError::into_inner).clone() {
            req = req.header(PROTOCOL_HEADER, p);
        }
        let resp = match req.send() {
            Ok(r) => r,
            Err(e) => {
                log(&format!(
                    "request to the {} service failed: {}",
                    self.service,
                    transport_reason(&e)
                ));
                self.reply_error(
                    request_id,
                    -32000,
                    "shared-mcp-bridge: the shared MCP service is unreachable",
                );
                return Outcome::Continue;
            }
        };
        if let Some(sid) = resp.headers().get(SESSION_HEADER).and_then(|v| v.to_str().ok()) {
            *self.session.write().unwrap_or_else(PoisonError::into_inner) = Some(sid.to_owned());
        }
        let status = resp.status();
        if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
            log(&format!(
                "the {} service rejected the bearer token (HTTP {}); check its token file",
                self.service,
                status.as_u16()
            ));
            self.reply_error(
                request_id,
                -32001,
                &format!(
                    "shared-mcp-bridge: the service rejected the token (HTTP {})",
                    status.as_u16()
                ),
            );
            return Outcome::AuthRejected;
        }
        if status == StatusCode::ACCEPTED {
            return Outcome::Continue;
        }
        if !status.is_success() {
            log(&format!(
                "the {} service answered HTTP {}",
                self.service,
                status.as_u16()
            ));
            self.reply_error(
                request_id,
                -32000,
                &format!("shared-mcp-bridge: HTTP {}", status.as_u16()),
            );
            return Outcome::Continue;
        }
        let is_sse = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("text/event-stream"));
        if is_sse {
            self.forward_sse(resp, is_initialize);
        } else {
            self.forward_json(resp, request_id, is_initialize);
        }
        Outcome::Continue
    }

    fn forward_json(&self, resp: Response, request_id: Option<&Value>, is_initialize: bool) {
        let body = match resp.text() {
            Ok(b) => b,
            Err(e) => {
                log(&format!("reading a response failed: {}", transport_reason(&e)));
                self.reply_error(request_id, -32000, "shared-mcp-bridge: response could not be read");
                return;
            }
        };
        if body.trim().is_empty() {
            return;
        }
        match serde_json::from_str::<Value>(&body) {
            Ok(Value::Array(items)) => items.iter().for_each(|v| self.emit(v)),
            Ok(value) => {
                if is_initialize {
                    self.remember_protocol(&value);
                }
                self.emit(&value);
            }
            Err(_) => {
                log("the service sent a response body that is not JSON");
                self.reply_error(request_id, -32000, "shared-mcp-bridge: response was not JSON");
            }
        }
    }

    /// Forwards each server-sent event's `data` (joined across lines) as one JSON-RPC message.
    fn forward_sse(&self, resp: impl Read, is_initialize: bool) {
        let mut data = String::new();
        let dispatch = |data: &mut String| {
            if data.is_empty() {
                return;
            }
            match serde_json::from_str::<Value>(data) {
                Ok(value) => {
                    if is_initialize {
                        self.remember_protocol(&value);
                    }
                    self.emit(&value);
                }
                Err(_) => log("skipped a server-sent event whose data is not JSON"),
            }
            data.clear();
        };
        for line in BufReader::new(resp).lines() {
            let Ok(line) = line else {
                log("the event stream ended with a read error");
                break;
            };
            let line = line.trim_end_matches('\r');
            if line.is_empty() {
                dispatch(&mut data);
            } else if let Some(rest) = line.strip_prefix("data:") {
                if !data.is_empty() {
                    data.push('\n');
                }
                data.push_str(rest.strip_prefix(' ').unwrap_or(rest));
            }
            // Comments (":...") and the event, id and retry fields carry nothing the client needs.
        }
        dispatch(&mut data);
    }

    /// Ends the server session, if it issued one. Best effort: the service may already be gone.
    fn close_session(&self) {
        let session = self.session.read().unwrap_or_else(PoisonError::into_inner).clone();
        if let Some(s) = session {
            let _ = self
                .client
                .delete(self.url.clone())
                .header(AUTHORIZATION, &self.auth)
                .header(SESSION_HEADER, s)
                .timeout(Duration::from_secs(5))
                .send();
        }
    }
}

/// A short, token-free reason for a transport error. reqwest errors name the URL, which carries no credentials.
fn transport_reason(e: &reqwest::Error) -> String {
    if e.is_connect() {
        "connection refused or unreachable".into()
    } else if e.is_timeout() {
        "timed out".into()
    } else {
        e.to_string()
    }
}

fn run(cfg: Config) -> ExitCode {
    // Read and check the token before touching stdin, so a bad file fails loudly at startup.
    let token = shared_mcp_header::validate_service_name(&cfg.service).and_then(|()| {
        match cfg.dir.clone().or_else(shared_mcp_header::default_token_dir) {
            Some(dir) => shared_mcp_header::read_token(&shared_mcp_header::token_path(&dir, &cfg.service)),
            None => Err(shared_mcp_header::HeaderError::NoTokenDir),
        }
    });
    let token = match token {
        Ok(t) => t,
        Err(e) => {
            log(&e.to_string());
            return ExitCode::from(u8::try_from(e.exit_code()).unwrap_or(1));
        }
    };
    let client = match Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(cfg.timeout)
        // Loopback only: a proxy from the environment must never see the token.
        .no_proxy()
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            log(&format!("cannot build the HTTP client: {e}"));
            return ExitCode::from(1);
        }
    };
    let bridge = Arc::new(Bridge {
        client,
        url: cfg.url,
        auth: format!("Bearer {token}"),
        service: cfg.service,
        session: RwLock::new(None),
        protocol: RwLock::new(None),
        out: Mutex::new(std::io::stdout()),
    });

    let mut workers: Vec<JoinHandle<()>> = Vec::new();
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else {
            log("stdin read error; shutting down");
            break;
        };
        if line.trim().is_empty() {
            continue;
        }
        workers.retain(|w| !w.is_finished());
        let b = Arc::clone(&bridge);
        // One thread per message, so a long tool call does not hold up a cancel or a second request.
        workers.push(std::thread::spawn(move || {
            if let Outcome::AuthRejected = b.forward(&line) {
                std::process::exit(3);
            }
        }));
    }
    for w in workers {
        let _ = w.join();
    }
    bridge.close_session();
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    match parse_args(std::env::args().skip(1)) {
        Ok(Parsed::Help) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(Parsed::Version) => {
            println!("shared-mcp-bridge {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Ok(Parsed::Run(cfg)) => run(cfg),
        Err(msg) => {
            log(&format!("{msg}\n{USAGE}"));
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Why: the token is sent without TLS, so any non-loopback or non-http URL must be refused up front.
    #[test]
    fn only_loopback_http_urls_are_accepted() {
        for good in [
            "http://127.0.0.1:9/mcp",
            "http://localhost:9/mcp",
            "http://[::1]:9/mcp",
            "http://127.1.2.3/mcp",
        ] {
            assert!(check_url(good).is_ok(), "{good}");
        }
        for bad in [
            "https://127.0.0.1:9/mcp",
            "http://example.com/mcp",
            "http://10.0.0.1/mcp",
            "http://user:pw@127.0.0.1/mcp",
            "file:///etc/passwd",
            "not a url",
        ] {
            assert!(check_url(bad).is_err(), "{bad}");
        }
    }

    // Why: a token must never be passable on the command line, where process listings would show it.
    #[test]
    fn there_is_no_token_argument() {
        let args = ["--token", "x", "svc", "http://127.0.0.1:9/mcp"].map(String::from);
        let Err(msg) = parse_args(args.into_iter()) else {
            panic!("--token must be rejected")
        };
        assert!(msg.contains("unknown option --token"), "{msg}");
    }
}
