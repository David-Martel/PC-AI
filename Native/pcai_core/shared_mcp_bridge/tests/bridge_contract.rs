//! Black-box contract for `shared-mcp-bridge`: argv, a token directory and stdin in; exit code, stdout and stderr
//! out. A minimal in-process HTTP server stands in for a shared MCP service and enforces the bearer token, so the
//! tests can see exactly what the bridge sent.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

const TOKEN: &str = "Ab3dEf6hIj9lMn2pQr5tUv8xYz1bCd4fGh7jKl0nPq3sTu6wXy9AbCdEfGhIjKlM";
const OTHER_TOKEN: &str = "Zz9yXx8wVv7uTt6sRr5qQq4pPp3oOo2nNn1mMm0lLl9kKk8jJj7iIi6hHh5gGg4f";
static NEXT: AtomicUsize = AtomicUsize::new(0);

// ---------- fixtures ----------

struct TokenDir(PathBuf);

impl TokenDir {
    fn with(service: &str, token: &str) -> Self {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("smb-contract-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        if !token.is_empty() {
            let path = dir.join(format!("{service}.token"));
            std::fs::write(&path, token).expect("write token");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).expect("chmod");
            }
        }
        Self(dir)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TokenDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone, Debug)]
struct Seen {
    method: String,
    auth: Option<String>,
    session: Option<String>,
    protocol: Option<String>,
}

#[derive(Clone, Copy, PartialEq)]
enum Reply {
    Json,
    Sse,
}

/// A one-thread HTTP/1.1 server that answers like a streamable-HTTP MCP service and checks the bearer token.
struct MockService {
    url: String,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl MockService {
    fn start(expected_token: &'static str, reply: Reply) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let url = format!("http://{}/mcp", listener.local_addr().expect("addr"));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                serve_one(stream, expected_token, reply, &log);
            }
        });
        Self { url, seen }
    }

    fn seen(&self) -> Vec<Seen> {
        self.seen.lock().expect("lock").clone()
    }
}

fn serve_one(stream: TcpStream, expected: &str, reply: Reply, log: &Mutex<Vec<Seen>>) {
    let mut reader = BufReader::new(stream.try_clone().expect("clone"));
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).is_err() {
        return;
    }
    let method = request_line.split_whitespace().next().unwrap_or("").to_owned();
    let (mut len, mut auth, mut session, mut protocol) = (0usize, None, None, None);
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
            break;
        }
        let (name, value) = h
            .split_once(':')
            .map(|(n, v)| (n.trim().to_ascii_lowercase(), v.trim().to_owned()))
            .unwrap_or_default();
        match name.as_str() {
            "content-length" => len = value.parse().unwrap_or(0),
            "authorization" => auth = Some(value),
            "mcp-session-id" => session = Some(value),
            "mcp-protocol-version" => protocol = Some(value),
            _ => {}
        }
    }
    let mut body = vec![0; len];
    let _ = reader.read_exact(&mut body);
    log.lock().expect("lock").push(Seen {
        method: method.clone(),
        auth: auth.clone(),
        session,
        protocol,
    });

    let mut out = stream;
    let mut respond = |status: &str, headers: &str, payload: &str| {
        let _ = write!(
            out,
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n{headers}\r\n{payload}",
            payload.len()
        );
        let _ = out.flush();
    };
    if auth.as_deref() != Some(format!("Bearer {expected}").as_str()) {
        respond("401 Unauthorized", "Content-Type: text/plain\r\n", "unauthorized");
        return;
    }
    if method == "DELETE" {
        respond("200 OK", "", "");
        return;
    }
    let msg: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let Some(id) = msg.get("id").filter(|_| msg.get("method").is_some()) else {
        respond("202 Accepted", "", "");
        return;
    };
    let rpc_method = msg["method"].as_str().unwrap_or("");
    let result = if rpc_method == "initialize" {
        json!({"protocolVersion": "2025-06-18", "capabilities": {}, "serverInfo": {"name": "mock", "version": "0"}})
    } else {
        json!({"echo": rpc_method})
    };
    let answer = json!({"jsonrpc": "2.0", "id": id, "result": result});
    let session_header = if rpc_method == "initialize" {
        "Mcp-Session-Id: mock-session\r\n"
    } else {
        ""
    };
    match reply {
        Reply::Json => respond(
            "200 OK",
            &format!("Content-Type: application/json\r\n{session_header}"),
            &answer.to_string(),
        ),
        Reply::Sse => {
            // Split the JSON across two data lines and add a comment, as a real event stream may.
            let text = answer.to_string();
            let (a, b) = text.split_at(text.find(",\"result\"").unwrap_or(text.len() / 2));
            let payload = format!(": keep-alive\n\nevent: message\ndata: {a}\ndata: {b}\n\n");
            respond(
                "200 OK",
                &format!("Content-Type: text/event-stream\r\n{session_header}"),
                &payload,
            );
        }
    }
}

// ---------- running the bridge ----------

fn bridge(dir: &TokenDir, service: &str, url: &str) -> Child {
    Command::new(env!("CARGO_BIN_EXE_shared-mcp-bridge"))
        .args([
            "--dir",
            dir.path().to_str().expect("utf-8"),
            "--timeout-secs",
            "20",
            service,
            url,
        ])
        .env_remove("SHARED_MCP_TOKEN_DIR")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn bridge")
}

fn send(child: &mut Child, msg: &Value) {
    let stdin = child.stdin.as_mut().expect("stdin");
    writeln!(stdin, "{msg}").expect("write stdin");
    stdin.flush().expect("flush");
}

/// The bridge's stdout, read line by line on a helper thread so every read below has a deadline. A bridge that
/// stops answering then fails its test instead of hanging the whole run (a mutation run once hung for hours).
struct Lines(Receiver<String>);

const LINE_DEADLINE: Duration = Duration::from_secs(30);

fn lines(child: &mut Child) -> Lines {
    let stdout: ChildStdout = child.stdout.take().expect("stdout");
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    if tx.send(line).is_err() {
                        break;
                    }
                }
            }
        }
    });
    Lines(rx)
}

fn read_json_line(out: &Lines) -> Value {
    let line = out
        .0
        .recv_timeout(LINE_DEADLINE)
        .unwrap_or_else(|e| panic!("no stdout line from the bridge within {LINE_DEADLINE:?}: {e}"));
    serde_json::from_str(line.trim()).unwrap_or_else(|_| panic!("stdout line is not JSON: {line:?}"))
}

/// Closes stdin and waits (bounded) for exit; returns the remaining stdout and stderr.
fn finish(mut child: Child, out: Option<Lines>) -> (i32, String, String) {
    drop(child.stdin.take());
    let deadline = Instant::now() + Duration::from_secs(30);
    let status = loop {
        if let Some(s) = child.try_wait().expect("try_wait") {
            break s;
        }
        assert!(Instant::now() < deadline, "bridge did not exit after stdin closed");
        std::thread::sleep(Duration::from_millis(20));
    };
    let mut rest = String::new();
    if let Some(o) = out.as_ref() {
        loop {
            match o.0.recv_timeout(LINE_DEADLINE) {
                Ok(line) => rest.push_str(&line),
                Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => panic!("stdout stayed open after the bridge exited"),
            }
        }
    } else if let Some(mut o) = child.stdout.take() {
        let _ = o.read_to_string(&mut rest);
    }
    let mut err = String::new();
    let _ = child.stderr.take().expect("stderr").read_to_string(&mut err);
    (status.code().unwrap_or(-1), rest, err)
}

fn run_args(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_shared-mcp-bridge"))
        .args(args)
        .env_remove("SHARED_MCP_TOKEN_DIR")
        .stdin(Stdio::null())
        .output()
        .expect("spawn")
}

fn init_msg() -> Value {
    json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}})
}

// ---------- tests ----------

// Why: this is the path a client depends on. Requests and their answers must pass through intact, every request
// must carry the bearer token from the file, and the session id and protocol version from initialize must be sent
// on later requests, or a session-bound service would reject them.
#[test]
fn forwards_json_round_trips_with_token_session_and_protocol() {
    let svc = MockService::start(TOKEN, Reply::Json);
    let dir = TokenDir::with("svc", TOKEN);
    let mut child = bridge(&dir, "svc", &svc.url);
    let out = lines(&mut child);

    send(&mut child, &init_msg());
    let init = read_json_line(&out);
    assert_eq!(init["id"], 1);
    assert_eq!(init["result"]["serverInfo"]["name"], "mock");

    send(
        &mut child,
        &json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
    );
    send(&mut child, &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}));
    let list = read_json_line(&out);
    assert_eq!(
        list,
        json!({"jsonrpc": "2.0", "id": 2, "result": {"echo": "tools/list"}})
    );

    let (code, rest, err) = finish(child, Some(out));
    assert_eq!(code, 0, "stderr: {err}");
    assert!(
        rest.trim().is_empty(),
        "a notification must not produce output: {rest:?}"
    );
    assert!(!err.contains(TOKEN), "stderr leaked the token");

    let seen = svc.seen();
    let posts: Vec<_> = seen.iter().filter(|s| s.method == "POST").collect();
    assert_eq!(posts.len(), 3, "{seen:?}");
    assert!(posts
        .iter()
        .all(|s| s.auth.as_deref() == Some(format!("Bearer {TOKEN}").as_str())));
    assert_eq!(posts[0].session, None);
    assert!(
        posts[1..].iter().all(|s| s.session.as_deref() == Some("mock-session")),
        "{seen:?}"
    );
    assert!(
        posts[1..].iter().all(|s| s.protocol.as_deref() == Some("2025-06-18")),
        "{seen:?}"
    );
    // The session is closed on exit.
    assert!(seen
        .iter()
        .any(|s| s.method == "DELETE" && s.session.as_deref() == Some("mock-session")));
}

// Why: streamable-HTTP services may answer with an event stream. The bridge must rebuild each event's data
// (here split over two data lines, after a comment) into one JSON-RPC line.
#[test]
fn forwards_server_sent_events_as_json_lines() {
    let svc = MockService::start(TOKEN, Reply::Sse);
    let dir = TokenDir::with("svc", TOKEN);
    let mut child = bridge(&dir, "svc", &svc.url);
    let out = lines(&mut child);
    send(&mut child, &init_msg());
    assert_eq!(read_json_line(&out)["result"]["protocolVersion"], "2025-06-18");
    send(
        &mut child,
        &json!({"jsonrpc": "2.0", "id": "abc", "method": "tools/call"}),
    );
    assert_eq!(
        read_json_line(&out),
        json!({"jsonrpc": "2.0", "id": "abc", "result": {"echo": "tools/call"}})
    );
    let (code, _, err) = finish(child, Some(out));
    assert_eq!(code, 0, "stderr: {err}");
}

// Why: the 401 path is the one a wrong or rotated token takes. The client must get a JSON-RPC error for its
// request, stderr must say why without the token, and the bridge must exit 3 rather than keep failing silently.
// Positive control: the same mock accepts the right token, so the 401 comes from the token, not the mock.
#[test]
fn rejected_token_answers_the_request_and_exits_3() {
    let svc = MockService::start(TOKEN, Reply::Json);
    let dir = TokenDir::with("svc", OTHER_TOKEN);
    let mut child = bridge(&dir, "svc", &svc.url);
    let out = lines(&mut child);
    send(&mut child, &init_msg());
    let reply = read_json_line(&out);
    assert_eq!(reply["id"], 1);
    assert_eq!(reply["error"]["code"], -32001);
    assert!(reply["error"]["message"].as_str().unwrap_or("").contains("HTTP 401"));
    let (code, _, err) = finish(child, Some(out));
    assert_eq!(code, 3, "stderr: {err}");
    assert!(err.contains("rejected the bearer token (HTTP 401)"), "{err}");
    assert!(
        !err.contains(OTHER_TOKEN) && !err.contains(TOKEN),
        "stderr leaked a token"
    );
    assert_eq!(
        svc.seen()[0].auth.as_deref(),
        Some(format!("Bearer {OTHER_TOKEN}").as_str())
    );

    let good_dir = TokenDir::with("svc", TOKEN);
    let mut good = bridge(&good_dir, "svc", &svc.url);
    let good_out = lines(&mut good);
    send(&mut good, &init_msg());
    assert_eq!(read_json_line(&good_out)["result"]["serverInfo"]["name"], "mock");
    assert_eq!(finish(good, Some(good_out)).0, 0);
}

// Why: a raw request with no Authorization header is the no-token control. It shows the mock really enforces the
// token, so the tests above that pass are not passing against an open server.
#[test]
fn mock_service_refuses_a_request_without_a_token() {
    let svc = MockService::start(TOKEN, Reply::Json);
    let host = svc
        .url
        .trim_start_matches("http://")
        .trim_end_matches("/mcp")
        .to_owned();
    let mut s = TcpStream::connect(&host).expect("connect");
    let body = init_msg().to_string();
    write!(
        s,
        "POST /mcp HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("write");
    let mut status = String::new();
    BufReader::new(s).read_line(&mut status).expect("read");
    assert!(status.starts_with("HTTP/1.1 401"), "{status}");
}

// Why: a missing token file must fail loudly at startup (exit 1, nothing on stdout), not after the client has
// started a session.
#[test]
fn missing_token_file_exits_1_before_reading_stdin() {
    let dir = TokenDir::with("svc", "");
    let out = run_args(&[
        "--dir",
        dir.path().to_str().expect("utf-8"),
        "svc",
        "http://127.0.0.1:9/mcp",
    ]);
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot read token file"));
}

// Why: the bridge reuses the header helper's checks, so an unusable token file (too short here) is refused the same
// way, and its content is not echoed.
#[test]
fn unusable_token_file_exits_1_without_echoing_it() {
    let dir = TokenDir::with("svc", "short-secret-value-123");
    let out = run_args(&[
        "--dir",
        dir.path().to_str().expect("utf-8"),
        "svc",
        "http://127.0.0.1:9/mcp",
    ]);
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("at least 32 are required"), "{err}");
    assert!(!err.contains("short-secret-value-123"), "{err}");
}

// Why: usage mistakes, a non-loopback or TLS URL (the token would leave the host in clear text or be sent to the
// wrong place), an unsafe service name, and any attempt to pass a token on argv must all exit 2 before anything is
// sent.
#[test]
fn usage_errors_exit_2() {
    let dir = TokenDir::with("svc", TOKEN);
    let d = dir.path().to_str().expect("utf-8");
    let cases: &[&[&str]] = &[
        &[],
        &["svc"],
        &["--dir", d, "svc", "http://example.com/mcp"],
        &["--dir", d, "svc", "https://127.0.0.1:9/mcp"],
        &["--dir", d, "../svc", "http://127.0.0.1:9/mcp"],
        &["--token", TOKEN, "svc", "http://127.0.0.1:9/mcp"],
        &["--dir", d, "--timeout-secs", "0", "svc", "http://127.0.0.1:9/mcp"],
    ];
    for args in cases {
        let out = run_args(args);
        assert_eq!(out.status.code(), Some(2), "args {args:?}");
        assert!(out.stdout.is_empty(), "args {args:?}");
        assert!(!String::from_utf8_lossy(&out.stderr).contains(TOKEN), "args {args:?}");
    }
}

// Why: when the service is down (restarting under its supervisor), a request must get a JSON-RPC error instead of
// hanging, and the bridge must stay up so later requests work once the service is back.
#[test]
fn unreachable_service_answers_with_an_error_and_keeps_running() {
    let port = TcpListener::bind("127.0.0.1:0")
        .expect("bind")
        .local_addr()
        .expect("addr")
        .port();
    let dir = TokenDir::with("svc", TOKEN);
    let mut child = bridge(&dir, "svc", &format!("http://127.0.0.1:{port}/mcp"));
    let out = lines(&mut child);
    send(&mut child, &init_msg());
    let reply = read_json_line(&out);
    assert_eq!(reply["id"], 1);
    assert_eq!(reply["error"]["code"], -32000);
    let (code, _, err) = finish(child, Some(out));
    assert_eq!(code, 0, "stderr: {err}");
    assert!(err.contains("unreachable") || err.contains("refused"), "{err}");
}

// Why: a malformed stdin line must be answered with a JSON-RPC parse error and must not stop the bridge.
#[test]
fn non_json_stdin_line_gets_a_parse_error() {
    let svc = MockService::start(TOKEN, Reply::Json);
    let dir = TokenDir::with("svc", TOKEN);
    let mut child = bridge(&dir, "svc", &svc.url);
    let out = lines(&mut child);
    writeln!(child.stdin.as_mut().expect("stdin"), "not json").expect("write");
    let reply = read_json_line(&out);
    assert_eq!(reply["error"]["code"], -32700);
    send(&mut child, &init_msg());
    assert_eq!(read_json_line(&out)["id"], 1);
    assert_eq!(finish(child, Some(out)).0, 0);
    assert!(svc.seen().iter().all(|s| s.method != "POST" || s.auth.is_some()));
}

// Measures one bridge start, an initialize round trip and a clean exit, against the in-process mock. Ignored by
// default; run with `cargo test --release -p shared_mcp_bridge -- --ignored --nocapture timing`.
#[test]
#[ignore = "timing measurement, not a pass/fail check"]
fn timing_start_initialize_exit() {
    let svc = MockService::start(TOKEN, Reply::Json);
    let dir = TokenDir::with("svc", TOKEN);
    let mut samples = Vec::new();
    for _ in 0..20 {
        let t0 = Instant::now();
        let mut child = bridge(&dir, "svc", &svc.url);
        let out = lines(&mut child);
        send(&mut child, &init_msg());
        let _ = read_json_line(&out);
        let first = t0.elapsed();
        assert_eq!(finish(child, Some(out)).0, 0);
        samples.push((first.as_secs_f64() * 1000.0, t0.elapsed().as_secs_f64() * 1000.0));
    }
    let mut firsts: Vec<f64> = samples.iter().map(|s| s.0).collect();
    firsts.sort_by(f64::total_cmp);
    let mut totals: Vec<f64> = samples.iter().map(|s| s.1).collect();
    totals.sort_by(f64::total_cmp);
    println!(
        "start->initialize reply: median {:.0} ms, max {:.0} ms; start->exit: median {:.0} ms, max {:.0} ms (n=20)",
        firsts[10], firsts[19], totals[10], totals[19]
    );
}
