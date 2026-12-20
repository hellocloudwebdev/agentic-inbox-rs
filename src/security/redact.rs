//! Log/telemetry redaction.
//!
//! Email bodies and provider credentials must never reach logs. This module is
//! deliberately small and dependency-light so it can be applied at every log
//! boundary, including error messages returned by model providers.

use regex::Regex;
use std::sync::LazyLock;

static BEARER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)bearer\s+[a-z0-9._\-+/=]{8,}").unwrap());
static BASIC_AUTH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)basic\s+[a-z0-9+/=]{8,}").unwrap());
static SK_KEY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bsk-[a-z0-9_\-]{12,}").unwrap());
static AIB_KEY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\baib_live_[a-zA-Z0-9_\-]+").unwrap());
static AWS_KEY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b").unwrap());
static GH_TOKEN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{22,})\b").unwrap()
});
static SLACK_TOKEN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b").unwrap());
static JWT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b").unwrap()
});
static URL_USERINFO: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(https?://)([^/\s:@]+):([^/\s@]+)@").unwrap());
static KEY_VALUE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)(api[_-]?key|password|secret|token)("?\s*[:=]\s*"?)([^\s,"'}]{6,})"#).unwrap()
});

/// Removes credentials and truncates long content before logging.
pub fn redact(input: &str) -> String {
    let mut out = input.to_string();
    for pattern in [
        &*BEARER,
        &*BASIC_AUTH,
        &*SK_KEY,
        &*AIB_KEY,
        &*AWS_KEY,
        &*GH_TOKEN,
        &*SLACK_TOKEN,
        &*JWT,
    ] {
        out = pattern.replace_all(&out, "[REDACTED]").into_owned();
    }
    out = URL_USERINFO
        .replace_all(&out, "$1[REDACTED]:[REDACTED]@")
        .into_owned();
    out = KEY_VALUE.replace_all(&out, "$1$2[REDACTED]").into_owned();
    if out.len() > 2000 {
        // Never split a UTF-8 character when bounding the logged preview.
        let cut = (0..=2000)
            .rev()
            .find(|&index| out.is_char_boundary(index))
            .unwrap_or(0);
        out.truncate(cut);
        out.push_str("…[truncated]");
    }
    out
}

/// True when the text contains a recognizable credential shape. Unlike
/// [`redact`] this never truncates, so it is safe for input validation.
pub fn contains_credentials(input: &str) -> bool {
    [
        &*BEARER,
        &*BASIC_AUTH,
        &*SK_KEY,
        &*AIB_KEY,
        &*AWS_KEY,
        &*GH_TOKEN,
        &*SLACK_TOKEN,
        &*JWT,
        &*URL_USERINFO,
        &*KEY_VALUE,
    ]
    .iter()
    .any(|pattern| pattern.is_match(input))
}

/// Turn untrusted email content into a short, safe log snippet.
/// Redacts before truncating so partial credentials cannot leak across the cut.
pub fn preview_untrusted(input: &str, max_chars: usize) -> String {
    let safe = redact(input);
    safe.chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_common_credential_shapes() {
        let line = "call failed: Authorization: Bearer sk-abcdefghijklmnop api_key=secretvalue123 aib_live_abcdefghijklm";
        let safe = redact(line);
        assert!(!safe.contains("sk-abcdefghijklmnop"));
        assert!(!safe.contains("secretvalue123"));
        assert!(!safe.contains("aib_live_abcdefghijklm"));
        assert!(safe.contains("[REDACTED]"));
    }

    #[test]
    fn truncates_long_content() {
        let safe = redact(&"a".repeat(5000));
        assert!(safe.ends_with("…[truncated]"));
        assert!(safe.len() < 2100);
    }

    #[test]
    fn truncation_never_splits_a_utf8_character() {
        // 3-byte characters: a 2000-byte cut would land mid-character.
        let safe = redact(&"€".repeat(1000));
        assert!(safe.ends_with("…[truncated]"));
        assert!(safe.is_char_boundary(safe.len()));
    }

    #[test]
    fn detects_credentials_without_truncating_clean_text() {
        assert!(contains_credentials("api_key=secretvalue123"));
        assert!(contains_credentials("Authorization: Bearer abcdefghijkl"));
        assert!(contains_credentials("aib_live_short"));
        assert!(contains_credentials("AKIAIOSFODNN7EXAMPLE"));
        assert!(!contains_credentials("Our pricing starts at ten dollars."));
    }

    #[test]
    fn preview_untrusted_redacts_before_truncating() {
        let snippet = preview_untrusted("api_key=secretvalue123456", 14);
        assert!(!snippet.contains("secret"));
    }
}
