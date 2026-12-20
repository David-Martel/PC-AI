use regex::Regex;
use std::sync::OnceLock;

static TOKEN_RE: OnceLock<Regex> = OnceLock::new();

/// Byte lookup table for ASCII token classification matching `TOKEN_RE`:
/// - `1`: ASCII alphanumeric (`[\p{L}\p{N}]` restricted to ASCII)
/// - `2`: ASCII whitespace (`\s` restricted to ASCII: space, `\t`, `\n`, `\r`, `\x0b`, `\x0c`)
/// - `0`: Punctuation / other ASCII byte
const ASCII_CLASS: [u8; 128] = {
    let mut table = [0u8; 128];
    let mut b = 0usize;
    while b < 128 {
        if (b >= b'0' as usize && b <= b'9' as usize)
            || (b >= b'A' as usize && b <= b'Z' as usize)
            || (b >= b'a' as usize && b <= b'z' as usize)
        {
            table[b] = 1;
        } else if matches!(b as u8, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) {
            table[b] = 2;
        }
        b += 1;
    }
    table
};

/// Zero-allocation fast path for pure-ASCII input, identical to `TOKEN_RE`.
fn estimate_tokens_ascii(bytes: &[u8]) -> usize {
    let mut count = 0usize;
    let mut i = 0usize;
    let n = bytes.len();
    while i < n {
        let cls = ASCII_CLASS[bytes[i] as usize];
        if cls == 0 {
            count += 1;
            i += 1;
        } else {
            let start = i;
            i += 1;
            while i < n && ASCII_CLASS[bytes[i] as usize] == cls {
                i += 1;
            }
            let len = i - start;
            if len > 8 {
                count += len.div_ceil(4);
            } else {
                count += 1;
            }
        }
    }
    // Add 1 for the BOS token (caller already returns 0 for empty input).
    count + 1
}

fn estimate_tokens_regex(text: &str) -> usize {
    let re = TOKEN_RE.get_or_init(|| {
        Regex::new(
            r"(?x)
            [\p{L}\p{N}]+ |  # Words or numbers
            \s+           |  # Whitespace
            [^\p{L}\p{N}\s]  # Punctuation/Other
        ",
        )
        .unwrap_or_else(|_| Regex::new(".").unwrap_or_else(|_| unreachable!("catch-all regex is valid")))
        // Fallback to safe catch-all
    });

    let mut count = 0;
    for mat in re.find_iter(text) {
        let piece = mat.as_str();

        // Rough heuristic for SentencePiece:
        // Long words are often split, average of 4 chars per token for typical text.
        let len = piece.len();
        if len > 8 {
            count += len.div_ceil(4);
        } else {
            count += 1;
        }
    }

    // Add 1 for the BOS token if not empty
    count + 1
}

/// Estimates the number of tokens in a string for Gemma-like models.
/// Uses a heuristic approach based on word and punctuation patterns.
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }

    if text.is_ascii() {
        return estimate_tokens_ascii(text.as_bytes());
    }

    estimate_tokens_regex(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn test_estimate_tokens() {
        assert_eq!(estimate_tokens(""), 0);
        assert_eq!(estimate_tokens("Hello world"), 4);
        assert_eq!(estimate_tokens("This is a test."), 9);
        assert_eq!(estimate_tokens("你好世界"), 4);
        assert_eq!(estimate_tokens("internationalization"), 6);
        assert_eq!(estimate_tokens("abcdefghijklm"), 5);
        assert_eq!(estimate_tokens("a,b;c!"), 7);
        assert_eq!(estimate_tokens("\u{1F600}"), 2);
        assert_eq!(estimate_tokens("\u{1F600}\u{1F680}"), 3);
        assert_eq!(estimate_tokens("\u{10437}\u{10437}"), 2);
        assert_eq!(estimate_tokens("\u{10437}\u{10437}\u{10437}"), 4);
    }

    #[test]
    fn test_estimate_tokens_ascii_all_bytes_and_whitespace_parity() {
        for b in 0u8..=127u8 {
            let s = String::from(b as char);
            assert_eq!(
                estimate_tokens(&s),
                estimate_tokens_regex(&s),
                "parity mismatch on ASCII byte 0x{b:02X}"
            );
        }
        let samples = [
            " \t\n\r\x0b\x0c",
            "   \t\t\n\n\r\r\x0b\x0c   ",
            "abcdefghijklmnopqrstuvwxyz0123456789",
            "a1b2c3d4_e5f6g7h8-i9j0",
            "line1\r\nline2\n\n    indented;\x0bform\x0cfeed",
        ];
        for s in samples {
            assert_eq!(estimate_tokens(s), estimate_tokens_regex(s), "parity mismatch on {s:?}");
        }
    }

    proptest! {
        #[test]
        fn prop_estimate_tokens_ascii_matches_regex_reference(s in "[\\x00-\\x7F]{1,256}") {
            prop_assert_eq!(estimate_tokens(&s), estimate_tokens_regex(&s));
        }
    }
}
