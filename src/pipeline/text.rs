//! HTML/plain-text helpers shared by drafting, verification and tools.

use std::sync::LazyLock;

use regex::Regex;

static QUOTED_TAIL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?is)(\s*(?:<br\s*/?>)?\s*)?(<blockquote\b.*</blockquote>)\s*$").unwrap()
});
static TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)<[^>]+>").unwrap());
static SCRIPT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<script\b[^>]*>.*?</script>").unwrap());
static STYLE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<style\b[^>]*>.*?</style>").unwrap());

/// Best-effort HTML → plain text. Deliberately conservative: it only decodes
/// the handful of entities that matter in email bodies.
pub fn strip_html_to_text(html: &str) -> String {
    let stripped_scripts = SCRIPT.replace_all(html, " ");
    let no_script = STYLE.replace_all(&stripped_scripts, " ");
    let with_breaks = TAG.replace_all(&no_script, |caps: &regex::Captures| {
        let tag = caps
            .get(0)
            .map(|m| m.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if tag.starts_with("<br")
            || tag == "</p>"
            || tag == "</div>"
            || tag == "</li>"
            || tag == "</tr>"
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
    input
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
}

/// Escape a string for safe inclusion in HTML text or an attribute.
pub fn escape_html(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

/// Escape plain text into HTML, preserving line breaks.
pub fn text_to_html(text: &str) -> String {
    escape_html(text)
        .lines()
        .map(|line| format!("<div>{line}</div>"))
        .collect::<Vec<_>>()
        .join("")
}

/// Split a trailing quoted `<blockquote>` away from the reply body.
pub fn split_quoted_block(html: &str) -> (String, String) {
    match QUOTED_TAIL.captures(html) {
        Some(caps) => {
            let whole = caps.get(0).map(|m| m.start()).unwrap_or(0);
            let quoted = caps.get(2).map(|m| m.as_str()).unwrap_or("").to_string();
            (html[..whole].to_string(), quoted)
        }
        None => (html.to_string(), String::new()),
    }
}

/// Build the quoted original message appended to a reply.
pub fn build_quoted_reply_block(date: &str, sender: &str, body_html: Option<&str>) -> String {
    match body_html {
        Some(body) if !body.trim().is_empty() => format!(
            "<br><br>On {}, {} wrote:<br><blockquote>{body}</blockquote>",
            escape_html(date),
            escape_html(sender),
        ),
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
}
