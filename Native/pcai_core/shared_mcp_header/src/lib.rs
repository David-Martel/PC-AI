//! Reads a shared MCP service's bearer token from its owner-only file and renders the header JSON.
//!
//! MCP clients call a header helper on every connect: Claude Code's `headersHelper` and Codex's
//! `http_headers_helper`, each with a 10 s limit. The helper prints one JSON object of string values,
//! so the token stays in its file and never appears in a client configuration file or in the
//! environment. Error messages name the file and the rule it broke, never the token's content.

use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Largest token file accepted. Real tokens are 64 characters; a large file is a misconfiguration.
pub const MAX_TOKEN_FILE_BYTES: u64 = 4096;

/// Shortest accepted token after trimming. This matches the services' own minimum.
pub const MIN_TOKEN_BYTES: usize = 32;

/// Longest accepted service name.
pub const MAX_SERVICE_NAME_BYTES: usize = 64;

/// Environment variable that overrides the default token directory.
pub const TOKEN_DIR_ENV: &str = "SHARED_MCP_TOKEN_DIR";

/// Why no header could be produced.
#[derive(Debug, PartialEq, Eq)]
pub enum HeaderError {
    /// The service name is empty, too long, starts with a dot or holds a character outside `[A-Za-z0-9_.-]`.
    InvalidServiceName,
    /// Neither `--dir`, the override variable nor a home directory gave a token directory.
    NoTokenDir,
    /// The token path is missing or could not be read.
    Unreadable { path: PathBuf, reason: String },
    /// The token path is a directory, a symbolic link or another non-regular file.
    NotARegularFile { path: PathBuf },
    /// The token file can be read by its group or by others (Unix only).
    TooPermissive { path: PathBuf, mode: u32 },
    /// The token file is larger than [`MAX_TOKEN_FILE_BYTES`].
    TooLarge { path: PathBuf },
    /// The trimmed token holds whitespace or a non-ASCII or control character.
    BadCharacters { path: PathBuf },
    /// The trimmed token is shorter than [`MIN_TOKEN_BYTES`].
    TooShort { path: PathBuf, len: usize },
}

impl HeaderError {
    /// Process exit code: 2 for a usage error, 1 for a token file that could not be used.
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::InvalidServiceName => 2,
            _ => 1,
        }
    }
}

impl fmt::Display for HeaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidServiceName => write!(
                f,
                "invalid service name: use 1-{MAX_SERVICE_NAME_BYTES} characters from [A-Za-z0-9_.-], not starting with '.'"
            ),
            Self::NoTokenDir => write!(
                f,
                "no token directory: pass --dir, set {TOKEN_DIR_ENV}, or set USERPROFILE (Windows) or HOME"
            ),
            Self::Unreadable { path, reason } => {
                write!(f, "cannot read token file {}: {reason}", path.display())
            }
            Self::NotARegularFile { path } => {
                write!(f, "token path is not a regular file: {}", path.display())
            }
            Self::TooPermissive { path, mode } => write!(
                f,
                "token file {} has mode {mode:03o}; it must not be readable by group or others (chmod 600)",
                path.display()
            ),
            Self::TooLarge { path } => write!(
                f,
                "token file {} is larger than {MAX_TOKEN_FILE_BYTES} bytes",
                path.display()
            ),
            Self::BadCharacters { path } => write!(
                f,
                "token in {} must be printable ASCII with no inner whitespace",
                path.display()
            ),
            Self::TooShort { path, len } => write!(
                f,
                "token in {} is {len} bytes; at least {MIN_TOKEN_BYTES} are required",
                path.display()
            ),
        }
    }
}

impl std::error::Error for HeaderError {}

/// Checks that `name` is a safe file stem, so it cannot climb out of the token directory.
pub fn validate_service_name(name: &str) -> Result<(), HeaderError> {
    let allowed = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.');
    if name.is_empty() || name.len() > MAX_SERVICE_NAME_BYTES || name.starts_with('.') || !name.bytes().all(allowed) {
        return Err(HeaderError::InvalidServiceName);
    }
    Ok(())
}

/// Path of the token file for `service` inside `dir`.
pub fn token_path(dir: &Path, service: &str) -> PathBuf {
    dir.join(format!("{service}.token"))
}

/// Token directory when `--dir` is absent: the override variable, else `<home>/.config/shared-mcp`.
pub fn default_token_dir() -> Option<PathBuf> {
    let non_empty = |key: &str| std::env::var_os(key).filter(|v| !v.is_empty());
    if let Some(dir) = non_empty(TOKEN_DIR_ENV) {
        return Some(PathBuf::from(dir));
    }
    let home_key = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    non_empty(home_key).map(|home| PathBuf::from(home).join(".config").join("shared-mcp"))
}

/// Reads, checks and trims the token in `path`.
pub fn read_token(path: &Path) -> Result<String, HeaderError> {
    let unreadable = |e: std::io::Error| HeaderError::Unreadable {
        path: path.to_path_buf(),
        reason: e.kind().to_string(),
    };
    // symlink_metadata does not follow links, so a link planted in place of the file is refused.
    let meta = fs::symlink_metadata(path).map_err(unreadable)?;
    if !meta.file_type().is_file() {
        return Err(HeaderError::NotARegularFile {
            path: path.to_path_buf(),
        });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = meta.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            return Err(HeaderError::TooPermissive {
                path: path.to_path_buf(),
                mode,
            });
        }
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .map_err(unreadable)?
        // Read at most one byte past the limit: a large file is refused without being read in full, and
        // there is no separate size pre-check that a file growing after the check could slip past.
        .take(MAX_TOKEN_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(unreadable)?;
    if bytes.len() as u64 > MAX_TOKEN_FILE_BYTES {
        return Err(HeaderError::TooLarge {
            path: path.to_path_buf(),
        });
    }
    let token = bytes.trim_ascii();
    if !token.iter().all(u8::is_ascii_graphic) {
        return Err(HeaderError::BadCharacters {
            path: path.to_path_buf(),
        });
    }
    if token.len() < MIN_TOKEN_BYTES {
        return Err(HeaderError::TooShort {
            path: path.to_path_buf(),
            len: token.len(),
        });
    }
    // Every byte is printable ASCII, so this cannot fail; map it anyway rather than panic.
    String::from_utf8(token.to_vec())
        .ok()
        .ok_or_else(|| HeaderError::BadCharacters {
            path: path.to_path_buf(),
        })
}

/// Renders `{"Authorization":"Bearer <token>"}`. The token is printable ASCII, so only `"` and `\` need escaping.
pub fn header_json(token: &str) -> String {
    let mut escaped = String::with_capacity(token.len());
    for c in token.chars() {
        if matches!(c, '"' | '\\') {
            escaped.push('\\');
        }
        escaped.push(c);
    }
    format!("{{\"Authorization\":\"Bearer {escaped}\"}}")
}

/// Resolves the directory, reads the token for `service` and renders the header JSON.
pub fn render(service: &str, dir: Option<&Path>) -> Result<String, HeaderError> {
    validate_service_name(service)?;
    let dir = match dir {
        Some(d) => d.to_path_buf(),
        None => default_token_dir().ok_or(HeaderError::NoTokenDir)?,
    };
    let token = read_token(&token_path(&dir, service))?;
    Ok(header_json(&token))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Why: the name becomes a file stem; separators or a leading dot would let a caller read other files.
    #[test]
    fn service_names_cannot_leave_the_token_directory() {
        for bad in ["", "../x", "a/b", "a\\b", ".hidden", "a b", "é", &"x".repeat(65)] {
            assert_eq!(
                validate_service_name(bad),
                Err(HeaderError::InvalidServiceName),
                "{bad:?}"
            );
        }
        for good in [
            "memory_mcp_rs",
            "google-workspace",
            "google-workspace-dtmventures",
            "a.b",
            "x",
        ] {
            assert_eq!(validate_service_name(good), Ok(()), "{good:?}");
        }
    }

    // Why: a token holding a quote or backslash must still produce valid JSON, not a broken header.
    #[test]
    fn header_json_escapes_quote_and_backslash() {
        assert_eq!(header_json(r#"a"b\c"#), r#"{"Authorization":"Bearer a\"b\\c"}"#);
        assert_eq!(header_json("plain"), r#"{"Authorization":"Bearer plain"}"#);
    }

    // Why: error text goes to client logs, so no variant may carry the token's content.
    #[test]
    fn error_messages_never_include_token_bytes() {
        let path = PathBuf::from("dir/svc.token");
        let errors = [
            HeaderError::TooShort {
                path: path.clone(),
                len: 5,
            },
            HeaderError::BadCharacters { path: path.clone() },
            HeaderError::TooLarge { path: path.clone() },
            HeaderError::NotARegularFile { path },
        ];
        for e in errors {
            let text = e.to_string();
            assert!(text.contains("svc.token"), "{text}");
            assert_eq!(e.exit_code(), 1);
        }
        assert_eq!(HeaderError::InvalidServiceName.exit_code(), 2);
    }
}
