//! HTML/plain-text helpers shared by drafting, verification and tools.

use std::sync::LazyLock;

use regex::Regex;

static TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)<[^>]+>").unwrap());
static SCRIPT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<script\b[^>]*>(?:.*?</script>|.*$)").unwrap());
static STYLE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<style\b[^>]*>(?:.*?</style>|.*$)").unwrap());

/// Best-effort HTML → plain text. Decodes common named and numeric entities in
/// a single pass so `&amp;lt;` is never double-unescaped to `<`.
pub fn strip_html_to_text(html: &str) -> String {
    let stripped_scripts = SCRIPT.replace_all(html, " ");
    let no_script = STYLE.replace_all(&stripped_scripts, " ");
    let with_breaks = TAG.replace_all(&no_script, |caps: &regex::Captures| {
        let raw = caps.get(0).map(|m| m.as_str()).unwrap_or("");
        let tag = raw.trim().to_ascii_lowercase();
        let inner = tag.trim_start_matches('<').trim_end_matches('>').trim();
        if inner.starts_with("br")
            && inner[2..]
                .chars()
                .next()
                .is_none_or(|c| c.is_whitespace() || c == '/')
            || inner == "/p"
            || inner == "/div"
            || inner == "/li"
            || inner == "/tr"
        {
            "\n"
        } else {
            " "
        }
    });
    let decoded = decode_entities(&with_breaks);
    let mut lines: Vec<&str> = Vec::new();
    for line in decoded.lines().map(str::trim) {
        // Adjacent block tags emit duplicate blank lines; drop them entirely.
        if line.is_empty() {
            continue;
        }
        lines.push(line);
    }
    lines.join("\n").trim().to_string()
}

fn decode_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';') {
            if semi > 0 && semi <= 10 {
                let entity = &after[..semi];
                let decoded = match entity {
                    "nbsp" => Some(" ".to_string()),
                    "amp" => Some("&".to_string()),
                    "lt" => Some("<".to_string()),
                    "gt" => Some(">".to_string()),
                    "quot" => Some("\"".to_string()),
                    "apos" | "#39" | "#x27" | "#X27" => Some("'".to_string()),
                    _ if entity.starts_with('#') => {
                        let code = if let Some(hex) = entity
                            .strip_prefix("#x")
                            .or_else(|| entity.strip_prefix("#X"))
                        {
                            u32::from_str_radix(hex, 16).ok()
                        } else {
                            entity[1..].parse::<u32>().ok()
                        };
                        code.and_then(char::from_u32).map(|c| c.to_string())
                    }
                    _ => None,
                };
                if let Some(text) = decoded {
                    out.push_str(&text);
                    rest = &after[semi + 1..];
                    continue;
                }
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

/// Escape a string for safe inclusion in HTML text or an attribute.
pub fn escape_html(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

/// Remove CR, LF and NUL characters to prevent SMTP/email header injection.
pub fn sanitize_header_value(value: &str) -> String {
    value
        .chars()
        .filter(|c| !matches!(c, '\r' | '\n' | '\0'))
        .collect()
}

/// Strip zero-width and bidi override/isolate formatting characters.
pub fn strip_bidi_and_zero_width(value: &str) -> String {
    value
        .chars()
        .filter(|c| {
            !matches!(
                c,
                '\u{00ad}'
                    | '\u{200b}'
                    | '\u{200c}'
                    | '\u{200d}'
                    | '\u{feff}'
                    | '\u{2060}'
                    | '\u{202a}'..='\u{202e}'
                    | '\u{2066}'..='\u{2069}'
            )
        })
        .collect()
}

/// Strict check for a single bare email address (no display name, commas,
/// angle brackets, quotes, control chars, whitespace, or consecutive dots).
pub fn is_valid_email_address(value: &str) -> bool {
    let value = value.trim();
    if value.is_empty() || value.len() > 320 {
        return false;
    }
    if value.chars().any(|c| {
        c.is_whitespace()
            || c.is_control()
            || matches!(c, '<' | '>' | ',' | ';' | '"' | '\'' | '\\')
    }) {
        return false;
    }
    let mut parts = value.split('@');
    let (Some(local), Some(domain), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    if local.is_empty() || local.len() > 64 || domain.len() > 255 {
        return false;
    }
    domain.contains('.')
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && !domain.contains("..")
}

/// Escape plain text into HTML, preserving line breaks.
pub fn text_to_html(text: &str) -> String {
    escape_html(text)
        .lines()
        .map(|line| {
            if line.is_empty() {
                "<div><br></div>".to_string()
            } else {
                format!("<div>{line}</div>")
            }
        })
        .collect::<Vec<_>>()
        .join("")
}

/// Split a trailing quoted `<blockquote>` away from the reply body without
/// consuming earlier inline blockquotes inside the reply itself.
pub fn split_quoted_block(html: &str) -> (String, String) {
    let trimmed = html.trim_end();
    let lower = trimmed.to_ascii_lowercase();
    if !lower.ends_with("</blockquote>") {
        return (html.to_string(), String::new());
    }
    // Walk backwards tracking blockquote nesting depth to find the matching
    // opening tag of the trailing blockquote.
    let mut depth = 0usize;
    let mut pos = lower.len();
    let mut open_idx = None;
    while pos > 0 {
        let next_close = lower[..pos].rfind("</blockquote>");
        let next_open = lower[..pos].rfind("<blockquote");
        match (next_open, next_close) {
            (Some(o), Some(c)) if c > o => {
                depth += 1;
                pos = c;
            }
            (Some(o), _) => {
                // Ensure `<blockquote` is a real tag boundary.
                let after = lower.as_bytes().get(o + "<blockquote".len()).copied();
                let is_tag = matches!(after, Some(b'>' | b' ' | b'\t' | b'\r' | b'\n' | b'/'));
                if is_tag {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        open_idx = Some(o);
                        break;
                    }
                }
                pos = o;
            }
            (None, Some(c)) => {
                depth += 1;
                pos = c;
            }
            (None, None) => break,
        }
    }
    let Some(start) = open_idx else {
        return (html.to_string(), String::new());
    };
    let quoted = trimmed[start..].to_string();
    let mut reply_end = start;
    let prefix = trimmed[..start].trim_end();
    let prefix_lower = prefix.to_ascii_lowercase();
    if let Some(br_pos) = prefix_lower.rfind("<br") {
        let tail = prefix_lower[br_pos..].trim();
        if tail == "<br>" || tail == "<br/>" || tail == "<br />" {
            reply_end = prefix[..br_pos].trim_end().len();
        }
    }
    (trimmed[..reply_end].to_string(), quoted)
}

/// Build the quoted original message appended to a reply. Strips HTML and
/// escapes plain text (matching upstream `workers/lib/email-helpers.ts`) to
/// prevent stored XSS when replying to untrusted HTML emails.
pub fn build_quoted_reply_block(date: &str, sender: &str, body_html: Option<&str>) -> String {
    match body_html {
        Some(body) if !body.trim().is_empty() => {
            let plain = strip_html_to_text(body);
            let safe_body = escape_html(&plain).replace('\n', "<br>");
            format!(
                "<br><br>On {}, {} wrote:<br><blockquote>{safe_body}</blockquote>",
                escape_html(date),
                escape_html(sender),
            )
        }
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_html_and_decodes_entities() {
        let html = "<p>Hello &amp; welcome</p><br><blockquote>quoted</blockquote>";
        assert_eq!(strip_html_to_text(html), "Hello & welcome\nquoted");
    }

    #[test]
    fn escapes_html_in_text_to_html() {
        let html = text_to_html("a < b & c\ntwo");
        assert!(html.contains("a &lt; b &amp; c"));
        assert!(html.matches("<div>").count() == 2);
    }

    #[test]
    fn splits_and_reattaches_quoted_block() {
        let body = "<div>Thanks!</div><br><blockquote><div>original</div></blockquote>";
        let (reply, quoted) = split_quoted_block(body);
        assert_eq!(reply, "<div>Thanks!</div>");
        assert!(quoted.contains("original"));
        assert!(build_quoted_reply_block("today", "Ann", Some(&quoted))
            .contains("On today, Ann wrote:"));
    }

    #[test]
    fn escapes_sender_and_date_in_quoted_header() {
        let quoted = build_quoted_reply_block(
            "<b>today</b>",
            "Eve <script>alert(1)</script>",
            Some("<p>original</p>"),
        );
        assert!(!quoted.contains("<script>"));
        assert!(quoted.contains("&lt;script&gt;"));
        assert!(quoted.contains("&lt;b&gt;today&lt;/b&gt;"));
    }

    #[test]
    fn quoted_reply_block_sanitizes_body_html_and_prevents_double_unescape() {
        let quoted = build_quoted_reply_block(
            "today",
            "Eve",
            Some("<p>Hello</p><script>alert(1)</script><img src=x onerror=alert(2)>"),
        );
        assert!(!quoted.contains("<script>"));
        assert!(!quoted.contains("onerror="));
        assert!(quoted.contains("Hello"));

        assert_eq!(decode_entities("&amp;lt;script&amp;gt;"), "&lt;script&gt;");

        let nested =
            "<div>Top</div><blockquote>inline</blockquote><br><blockquote>outer</blockquote>";
        let (reply, tail) = split_quoted_block(nested);
        assert!(reply.contains("inline"));
        assert_eq!(tail, "<blockquote>outer</blockquote>");
    }
}
