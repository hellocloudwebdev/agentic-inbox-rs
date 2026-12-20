//! RFC 822 MIME parser turning raw inbound email bytes into structured
//! [`Email`] records and bounded attachments.

use mail_parser::{HeaderValue, MessageParser, MimeHeaders, PartType};
use uuid::Uuid;

use crate::{
    error::{Error, Result},
    pipeline::{sanitize_header_value, text_to_html},
    storage::{now_rfc3339, unix_to_rfc3339, Email},
};

use super::postgres::NewAttachment;

const MAX_ATTACHMENTS: usize = 20;

#[derive(Debug, Clone)]
pub struct ParsedInboundEmail {
    pub email: Email,
    pub attachments: Vec<NewAttachment>,
}

pub fn parse_raw_inbound(
    raw: &[u8],
    mailbox_override: Option<&str>,
    max_attachment_bytes: usize,
) -> Result<ParsedInboundEmail> {
    let parsed = MessageParser::default()
        .parse(raw)
        .ok_or_else(|| Error::Parse("unable to parse RFC 822 email payload".into()))?;

    let sender = parsed
        .from()
        .and_then(|addr| addr.first())
        .and_then(|a| a.address())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();

    let recipient = mailbox_override
        .map(|m| m.trim().to_ascii_lowercase())
        .filter(|m| !m.is_empty())
        .or_else(|| {
            parsed
                .to()
                .and_then(|addr| addr.first())
                .and_then(|a| a.address())
                .map(|s| s.trim().to_ascii_lowercase())
        })
        .ok_or_else(|| Error::invalid_arg("inbound email has no recipient mailbox"))?;

    let subject = sanitize_header_value(parsed.subject().unwrap_or("(no subject)"));
    let date = parsed
        .date()
        .map(|dt| unix_to_rfc3339(dt.to_timestamp()))
        .unwrap_or_else(now_rfc3339);

    let body_html = match parsed.html_part(0).map(|p| &p.body) {
        Some(PartType::Html(html)) => html.to_string(),
        Some(PartType::Text(text)) => text_to_html(text.as_ref()),
        _ => parsed
            .body_text(0)
            .map(|text| text_to_html(&text))
            .unwrap_or_default(),
    };

    let message_id = parsed
        .message_id()
        .map(|s| s.trim().trim_matches(|c| c == '<' || c == '>').to_string())
        .filter(|s| !s.is_empty());
    let in_reply_to = extract_first_id(parsed.in_reply_to());
    let references = extract_all_ids(parsed.references());

    let id = Uuid::new_v4().to_string();
    let email = Email {
        id: id.clone(),
        mailbox_id: recipient.clone(),
        folder: "inbox".into(),
        subject,
        sender,
        recipient,
        date,
        body_html,
        thread_id: id,
        in_reply_to,
        references,
        message_id,
        read: false,
    };

    let mut attachments = Vec::new();
    for att in parsed.attachments().take(MAX_ATTACHMENTS) {
        let contents = att.contents();
        if contents.len() > max_attachment_bytes {
            continue;
        }
        let filename = sanitize_header_value(att.attachment_name().unwrap_or("attachment.bin"));
        let mimetype = att
            .content_type()
            .map(|ct| match &ct.c_subtype {
                Some(sub) => format!("{}/{}", ct.c_type, sub),
                None => ct.c_type.to_string(),
            })
            .unwrap_or_else(|| "application/octet-stream".into());
        attachments.push(NewAttachment {
            id: Uuid::new_v4().to_string(),
            filename,
            mimetype,
            content_id: att.content_id().map(str::to_string),
            disposition: att.content_disposition().map(|d| d.c_type.to_string()),
            bytes: contents.to_vec(),
        });
    }

    Ok(ParsedInboundEmail { email, attachments })
}

fn extract_first_id(value: &HeaderValue<'_>) -> Option<String> {
    extract_all_ids(value).into_iter().next()
}

fn extract_all_ids(value: &HeaderValue<'_>) -> Vec<String> {
    match value {
        HeaderValue::Text(s) => s
            .split_whitespace()
            .map(|t| t.trim_matches(|c| c == '<' || c == '>').to_string())
            .filter(|t| !t.is_empty())
            .collect(),
        HeaderValue::TextList(list) => list
            .iter()
            .flat_map(|s| s.split_whitespace())
            .map(|t| t.trim_matches(|c| c == '<' || c == '>').to_string())
            .filter(|t| !t.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_plain_text_email_with_threading_and_escaping() {
        let raw = concat!(
            "From: Alice <Alice@Example.com>\r\n",
            "To: Owner@Example.com\r\n",
            "Subject: Hello\r\n",
            "Message-ID: <msg-2@example.com>\r\n",
            "In-Reply-To: <msg-1@example.com>\r\n",
            "References: <root@example.com> <msg-1@example.com>\r\n",
            "Date: Mon, 01 Jan 2024 12:00:00 +0000\r\n",
            "Content-Type: text/plain; charset=utf-8\r\n",
            "\r\n",
            "Hi <script>alert(1)</script> team\r\n",
        );
        let parsed = parse_raw_inbound(raw.as_bytes(), None, 1024).unwrap();
        assert_eq!(parsed.email.sender, "alice@example.com");
        assert_eq!(parsed.email.recipient, "owner@example.com");
        assert_eq!(parsed.email.mailbox_id, "owner@example.com");
        assert_eq!(parsed.email.subject, "Hello");
        assert_eq!(
            parsed.email.message_id.as_deref(),
            Some("msg-2@example.com")
        );
        assert_eq!(
            parsed.email.in_reply_to.as_deref(),
            Some("msg-1@example.com")
        );
        assert_eq!(
            parsed.email.references,
            vec!["root@example.com", "msg-1@example.com"]
        );
        assert!(!parsed.email.body_html.contains("<script>"));
        assert!(parsed.email.body_html.contains("&lt;script&gt;"));
    }

    #[test]
    fn extracts_attachments_and_skips_oversized_ones() {
        let raw = concat!(
            "From: sender@example.com\r\n",
            "To: inbox@example.com\r\n",
            "Subject: Files\r\n",
            "MIME-Version: 1.0\r\n",
            "Content-Type: multipart/mixed; boundary=\"BOUND\"\r\n",
            "\r\n",
            "--BOUND\r\n",
            "Content-Type: text/plain; charset=utf-8\r\n",
            "\r\n",
            "See attached.\r\n",
            "--BOUND\r\n",
            "Content-Type: text/plain; name=\"small.txt\"\r\n",
            "Content-Disposition: attachment; filename=\"small.txt\"\r\n",
            "\r\n",
            "ok\r\n",
            "--BOUND\r\n",
            "Content-Type: application/octet-stream; name=\"big.bin\"\r\n",
            "Content-Disposition: attachment; filename=\"big.bin\"\r\n",
            "\r\n",
            "0123456789abcdef0123456789abcdef\r\n",
            "--BOUND--\r\n",
        );
        let parsed = parse_raw_inbound(raw.as_bytes(), Some("Override@Example.com"), 10).unwrap();
        assert_eq!(parsed.email.mailbox_id, "override@example.com");
        assert_eq!(parsed.attachments.len(), 1);
        assert_eq!(parsed.attachments[0].filename, "small.txt");
    }
}
