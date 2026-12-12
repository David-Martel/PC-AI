//! `shared-mcp-header [--dir <DIR>] <SERVICE>`: prints the Authorization header JSON for one shared MCP service.
//!
//! Exit codes: 0 with exactly one JSON line on stdout; 1 when the token file is missing or unusable;
//! 2 for a usage error. On any failure stdout stays empty and stderr gets one line that never holds the token.

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: shared-mcp-header [--dir <DIR>] <SERVICE>

Prints {\"Authorization\":\"Bearer <token>\"} for an MCP client header helper. The token is read from
<DIR>/<SERVICE>.token. Without --dir, DIR is $SHARED_MCP_TOKEN_DIR, else <home>/.config/shared-mcp.";

enum Args {
    Help,
    Version,
    Run { dir: Option<PathBuf>, service: String },
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut dir = None;
    let mut service = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(Args::Help),
            "-V" | "--version" => return Ok(Args::Version),
            "--dir" => {
                let value = args.next().ok_or("--dir needs a value")?;
                if dir.replace(PathBuf::from(value)).is_some() {
                    return Err("--dir given twice".into());
                }
            }
            flag if flag.starts_with('-') => return Err(format!("unknown option {flag}")),
            _ => {
                if service.replace(arg).is_some() {
                    return Err("exactly one SERVICE is required".into());
                }
            }
        }
    }
    let service = service.ok_or("SERVICE is required")?;
    Ok(Args::Run { dir, service })
}

fn main() -> ExitCode {
    let args = match parse_args(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("shared-mcp-header: {msg}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let (dir, service) = match args {
        Args::Help => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Args::Version => {
            println!("shared-mcp-header {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        Args::Run { dir, service } => (dir, service),
    };
    match shared_mcp_header::render(&service, dir.as_deref()) {
        Ok(json) => {
            let mut out = std::io::stdout().lock();
            if writeln!(out, "{json}").and_then(|()| out.flush()).is_err() {
                eprintln!("shared-mcp-header: could not write to stdout");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("shared-mcp-header: {e}");
            ExitCode::from(u8::try_from(e.exit_code()).unwrap_or(1))
        }
    }
}
