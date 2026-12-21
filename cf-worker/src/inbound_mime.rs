//! Pure-Rust RFC 822 MIME parser for Cloudflare Email Routing payloads.

use agentic_inbox_pipeline::{
    error::{Error, Result},
    pipeline::{sanitize_header_value, text_to_html},
    storage::{now_rfc3339, unix_to_rfc3339, Email},
};
use mail_parser::{HeaderValue, MessageParser, MimeHeaders, PartType};
use uuid::Uuid;

use super::neon::NewAttachment;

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

    // Inspect html_part directly so text/plain MIME parts always use our full HTML escaper.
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
        .map(|s| s.trim().trim_matches(['<', '>']).to_string())
        .filter(|s| !s.is_empty());
    let in_reply_to = extract_all_ids(parsed.in_reply_to()).into_iter().next();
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

fn extract_all_ids(value: &HeaderValue<'_>) -> Vec<String> {
    match value {
        HeaderValue::Text(s) => s
            .split_whitespace()
            .map(|t| t.trim_matches(['<', '>']).to_string())
            .filter(|t| !t.is_empty())
            .collect(),
        HeaderValue::TextList(list) => list
            .iter()
            .flat_map(|s| s.split_whitespace())
            .map(|t| t.trim_matches(['<', '>']).to_string())
            .filter(|t| !t.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}
