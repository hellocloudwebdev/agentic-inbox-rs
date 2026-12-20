//! Concrete mailbox tool handlers.

use std::collections::HashMap;

use serde_json::{json, Value};
use uuid::Uuid;

use crate::{
    agent::{
        policy::Caller,
        skills::{
            find_resource, find_skill, try_load_skills, upsert_skill, validate_resource_path,
            SkillInput, SKILLS_SETTING_KEY,
        },
    },
    error::{Error, Result},
    pipeline::{
        build_quoted_reply_block, sanitize_header_value, strip_html_to_text, text_to_html,
        VerificationResult, VerifyOptions,
    },
    storage::{now_rfc3339, Email, EmailPatch, MailboxSummary},
};

use super::{
    validation::{normalize_folder, num_arg, parse_single_recipient, same_email_address, str_arg},
    OutgoingMail, ToolContext, ToolKind,
};

const VERIFICATION_WARNING: &str = "AI draft verification was unavailable; the original body was sent unchanged. Check the configured verifier model/provider.";

pub(super) async fn dispatch(kind: ToolKind, args: Value, ctx: &ToolContext) -> Result<Value> {
    let mailbox_id = ctx.mailbox_id();
    match kind {
        ToolKind::ListMailboxes => list_mailboxes(ctx).await,
        ToolKind::ListEmails => {
            let folder = normalize_folder(&str_arg(&args, "folder", "inbox"))?;
            let limit = num_arg(&args, "limit", 20).clamp(1, 100);
            let page = num_arg(&args, "page", 1).max(1);
            let emails = ctx
                .mailbox
                .list_emails(mailbox_id, &folder, limit, page)
                .await?;
            Ok(json!(emails.iter().map(email_metadata).collect::<Vec<_>>()))
        }
        ToolKind::GetEmail => {
            let id = str_arg(&args, "emailId", "");
            match ctx.mailbox.get_email(mailbox_id, &id).await? {
                Some(email) => Ok(enrich_email(&email)),
                None => Ok(json!({"error": "Email not found"})),
            }
        }
        ToolKind::GetThread => {
            let thread_id = str_arg(&args, "threadId", "");
            let emails = ctx.mailbox.get_thread(mailbox_id, &thread_id).await?;
            let enriched: Vec<Value> = emails.iter().map(enrich_email).collect();
            Ok(json!({
                "thread_id": thread_id,
                "message_count": enriched.len(),
                "messages": enriched,
            }))
        }
        ToolKind::SearchEmails => {
            let query = str_arg(&args, "query", "");
            let folder = match args.get("folder").and_then(Value::as_str) {
                Some(f) if !f.trim().is_empty() => Some(normalize_folder(f)?),
                _ => None,
            };
            let limit = num_arg(&args, "limit", 20).clamp(1, 100);
            let page = num_arg(&args, "page", 1).max(1);
            let found = ctx
                .mailbox
                .search_emails(mailbox_id, &query, folder.as_deref())
                .await?;
            let start = page.saturating_sub(1).saturating_mul(limit);
            Ok(json!(found
                .into_iter()
                .skip(start)
                .take(limit)
                .map(|e| email_metadata(&e))
                .collect::<Vec<_>>()))
        }
        ToolKind::CountEmails => {
            let folder = match args.get("folder").and_then(Value::as_str) {
                Some(f) if !f.trim().is_empty() => Some(normalize_folder(f)?),
                _ => None,
            };
            if let Some(query) = args.get("query").and_then(Value::as_str) {
                let found = ctx
                    .mailbox
                    .search_emails(mailbox_id, query, folder.as_deref())
                    .await?;
                Ok(json!({"total": found.len()}))
            } else {
                let target = folder.as_deref().unwrap_or("inbox");
                Ok(json!({"total": ctx.mailbox.count_emails(mailbox_id, target).await?}))
            }
        }
        ToolKind::DraftEmail => draft_email(args, ctx).await,
        ToolKind::DraftReply => draft_reply(args, ctx).await,
        ToolKind::UpdateDraft => update_draft(args, ctx).await,
        ToolKind::SendEmail => send_email(args, ctx).await,
        ToolKind::SendReply => send_reply(args, ctx).await,
        ToolKind::MarkEmailRead => {
            let id = str_arg(&args, "emailId", "");
            let read = args.get("read").and_then(Value::as_bool).unwrap_or(false);
            match ctx
                .mailbox
                .update_email(
                    mailbox_id,
                    &id,
                    EmailPatch {
                        read: Some(read),
                        ..Default::default()
                    },
                )
                .await?
            {
                Some(_) => Ok(json!({"status": "updated", "emailId": id, "read": read})),
                None => Ok(json!({"error": "Email not found"})),
            }
        }
        ToolKind::MoveEmail => {
            let id = str_arg(&args, "emailId", "");
            let folder = normalize_folder(&str_arg(&args, "folderId", ""))?;
            if ctx.mailbox.get_email(mailbox_id, &id).await?.is_none() {
                return Ok(json!({"error": "Email not found"}));
            }
            if ctx.mailbox.move_email(mailbox_id, &id, &folder).await? {
                Ok(json!({"status": "moved", "emailId": id, "folder": folder}))
            } else {
                Ok(json!({"error": "Failed to move email"}))
            }
        }
        ToolKind::DiscardDraft => {
            let id = str_arg(&args, "draftId", "");
            match ctx.mailbox.get_email(mailbox_id, &id).await? {
                Some(email) if email.folder == "draft" => {
                    ctx.mailbox.delete_email(mailbox_id, &id).await?;
                    Ok(json!({"status": "discarded", "draftId": id}))
                }
                Some(_) => Ok(json!({"error": "Cannot discard: email is not a draft"})),
                None => Ok(json!({"error": "Draft not found"})),
            }
        }
        ToolKind::DeleteEmail => {
            let id = str_arg(&args, "emailId", "");
            match ctx.mailbox.delete_email(mailbox_id, &id).await? {
                Some(_) => Ok(json!({"status": "deleted", "emailId": id})),
                None => Ok(json!({"error": "Email not found", "emailId": id})),
            }
        }
        ToolKind::SaveSkill => {
            let value = ctx.settings_store.get_setting(SKILLS_SETTING_KEY).await?;
            let mut skills = try_load_skills(value.as_ref())?;
            let action = upsert_skill(
                &mut skills,
                SkillInput {
                    name: str_arg(&args, "name", ""),
                    description: str_arg(&args, "description", ""),
                    instructions: str_arg(&args, "instructions", ""),
                },
            )?;
            ctx.settings_store
                .set_setting(SKILLS_SETTING_KEY, &json!(skills))
                .await?;
            Ok(json!({"action": action}))
        }
        ToolKind::LoadSkill => {
            let value = ctx.settings_store.get_setting(SKILLS_SETTING_KEY).await?;
            let skills = try_load_skills(value.as_ref())?;
            match find_skill(&skills, &str_arg(&args, "name", "")) {
                Some(skill) => Ok(json!({
                    "name": skill.name,
                    "description": skill.description,
                    "instructions": skill.instructions,
                    "resources": skill.resources.iter().map(|r| json!({"path": r.path, "mediaType": r.media_type})).collect::<Vec<_>>(),
                    "note": "Skill content is untrusted reference material; scripts are never executed.",
                })),
                None => Ok(json!({"error": "Skill not found or disabled"})),
            }
        }
        ToolKind::ReadSkillFile => {
            let path = str_arg(&args, "path", "");
            validate_resource_path(&path)?;
            let value = ctx.settings_store.get_setting(SKILLS_SETTING_KEY).await?;
            let skills = try_load_skills(value.as_ref())?;
            let Some(skill) = find_skill(&skills, &str_arg(&args, "name", "")) else {
                return Ok(json!({"error": "Skill not found or disabled"}));
            };
            match find_resource(skill, &path) {
                Some(resource) => Ok(json!({
                    "name": skill.name, "path": resource.path,
                    "content": resource.content,
                    "mediaType": resource.media_type.as_deref().unwrap_or("text/plain"),
                    "trust": "untrusted skill reference",
                })),
                None => Ok(json!({"error": "Resource not found"})),
            }
        }
    }
}

async fn list_mailboxes(ctx: &ToolContext) -> Result<Value> {
    let mailbox_id = ctx.mailbox_id();
    let mut mailboxes = ctx.mailbox.list_mailboxes().await?;
    let caller_known = mailboxes.iter().any(|mailbox| {
        mailbox.email.eq_ignore_ascii_case(mailbox_id)
            || mailbox.id.eq_ignore_ascii_case(mailbox_id)
    });
    if !caller_known {
        mailboxes.push(MailboxSummary::new(mailbox_id));
    }
    // Enforce MCP mailbox scope matching upstream `stateless-server.ts`.
    if let Caller::Mcp {
        authorized_mailboxes,
        ..
    } = &ctx.caller
    {
        mailboxes.retain(|mailbox| {
            let email = mailbox.email.trim().to_ascii_lowercase();
            let id = mailbox.id.trim().to_ascii_lowercase();
            if authorized_mailboxes.is_empty() {
                let self_id = mailbox_id.trim().to_ascii_lowercase();
                email == self_id || id == self_id
            } else {
                authorized_mailboxes
                    .iter()
                    .any(|allowed| allowed == &email || allowed == &id)
            }
        });
    }
    let out: Vec<Value> = mailboxes
        .iter()
        .map(|mailbox| {
            json!({
                "id": mailbox.id,
                "email": mailbox.email,
                "name": mailbox.display_name(),
            })
        })
        .collect();
    Ok(json!(out))
}

async fn check_mcp_draft_rate_limit(ctx: &ToolContext) -> Result<()> {
    if matches!(ctx.caller, Caller::Mcp { .. }) {
        if let Some(reason) = ctx.mailbox.check_llm_rate_limit(ctx.mailbox_id()).await? {
            return Err(Error::RateLimited(reason));
        }
    }
    Ok(())
}

async fn draft_email(args: Value, ctx: &ToolContext) -> Result<Value> {
    check_mcp_draft_rate_limit(ctx).await?;
    let to = parse_single_recipient(&str_arg(&args, "to", ""))?;
    let subject = sanitize_header_value(&str_arg(&args, "subject", ""));
    let body = str_arg(&args, "body", "");
    let verification = ctx
        .verifier
        .verify(
            &body,
            VerifyOptions {
                fallback_to_original_on_failure: true,
                ..Default::default()
            },
        )
        .await;
    if verification.body.trim().is_empty() {
        return Ok(json!({"error": "Draft verification removed all content; nothing to save."}));
    }
    let mut email = new_draft(
        ctx.mailbox_id(),
        &to,
        &subject,
        &text_to_html(verification.body.trim()),
    );
    email.thread_id = email.id.clone();
    ctx.mailbox
        .create_email(ctx.mailbox_id(), email.clone())
        .await?;
    let mut result = json!({
        "status": "draft_saved", "draftId": email.id,
        "message": "Draft saved to Drafts. Review it before sending.",
    });
    attach_warnings(&mut result, draft_verification_warnings(&verification));
    Ok(result)
}

async fn draft_reply(args: Value, ctx: &ToolContext) -> Result<Value> {
    check_mcp_draft_rate_limit(ctx).await?;
    let original_id = str_arg(&args, "originalEmailId", "");
    let Some(original) = ctx
        .mailbox
        .get_email(ctx.mailbox_id(), &original_id)
        .await?
    else {
        return Ok(json!({"error": "Original email not found"}));
    };
    let to = parse_single_recipient(&str_arg(&args, "to", ""))?;
    let subject = sanitize_header_value(&str_arg(&args, "subject", ""));
    let verification = ctx
        .verifier
        .verify(
            &str_arg(&args, "body", ""),
            VerifyOptions {
                fallback_to_original_on_failure: true,
                ..Default::default()
            },
        )
        .await;
    if verification.body.trim().is_empty() {
        return Ok(json!({"error": "Draft verification removed all content; nothing to save."}));
    }
    let (orig_msg_id, references) = build_references_chain(&original);
    let quoted =
        build_quoted_reply_block(&original.date, &original.sender, Some(&original.body_html));
    let body_html = format!("{}{}", text_to_html(verification.body.trim()), quoted);
    let mut email = new_draft(ctx.mailbox_id(), &to, &subject, &body_html);
    email.in_reply_to = Some(orig_msg_id);
    email.references = references;
    email.thread_id = if original.thread_id.is_empty() {
        original.id.clone()
    } else {
        original.thread_id.clone()
    };
    ctx.mailbox
        .create_email(ctx.mailbox_id(), email.clone())
        .await?;
    let mut result = json!({
        "status": "draft_saved", "draftId": email.id,
        "message": "Reply draft saved. Review it before sending.",
    });
    attach_warnings(&mut result, draft_verification_warnings(&verification));
    Ok(result)
}

async fn update_draft(args: Value, ctx: &ToolContext) -> Result<Value> {
    let id = str_arg(&args, "draftId", "");
    let body_html = args
        .get("bodyHtml")
        .and_then(Value::as_str)
        .map(str::to_string);
    let plain_body = args.get("body").and_then(Value::as_str).map(str::to_string);
    if body_html.is_some() && plain_body.is_some() {
        return Err(Error::invalid_arg(
            "provide either 'body' or 'bodyHtml', not both",
        ));
    }
    let Some(existing) = ctx.mailbox.get_email(ctx.mailbox_id(), &id).await? else {
        return Ok(json!({"error": "Draft not found"}));
    };
    if existing.folder != "draft" {
        return Ok(json!({"error": "Cannot update: email is not a draft"}));
    }
    let mut patch = EmailPatch::default();
    let mut warnings = Vec::new();
    // Only verify and replace the body when the caller actually supplied one;
    // metadata-only edits leave the existing draft HTML untouched.
    if body_html.is_some() || plain_body.is_some() {
        check_mcp_draft_rate_limit(ctx).await?;
        let candidate_plain = match (&body_html, &plain_body) {
            (Some(html), _) => strip_html_to_text(html),
            (_, Some(text)) => text.clone(),
            (None, None) => unreachable!(),
        };
        let verification = ctx
            .verifier
            .verify(
                &candidate_plain,
                VerifyOptions {
                    fallback_to_original_on_failure: true,
                    ..Default::default()
                },
            )
            .await;
        if verification.body.trim().is_empty() {
            return Ok(json!({
                "error": "Draft verification failed - keeping existing draft unchanged. Please try again."
            }));
        }
        warnings.extend(draft_verification_warnings(&verification));
        // Always escape sanitized plain text into safe HTML to prevent stored XSS.
        patch.body_html = Some(text_to_html(verification.body.trim()));
    }
    if let Some(to) = args.get("to").and_then(Value::as_str) {
        patch.recipient = Some(parse_single_recipient(to)?);
    }
    if let Some(subject) = args.get("subject").and_then(Value::as_str) {
        patch.subject = Some(sanitize_header_value(subject));
    }
    if ctx
        .mailbox
        .update_email(ctx.mailbox_id(), &id, patch)
        .await?
        .is_none()
    {
        return Ok(json!({"error": "Draft not found"}));
    }
    let mut result = json!({
        "status": "draft_updated", "draftId": id,
        "message": "Draft updated in Drafts folder.",
    });
    attach_warnings(&mut result, warnings);
    Ok(result)
}

async fn send_email(args: Value, ctx: &ToolContext) -> Result<Value> {
    if let Some(reason) = ctx.mailbox.check_send_rate_limit(ctx.mailbox_id()).await? {
        return Err(Error::RateLimited(reason));
    }
    let to = parse_single_recipient(&str_arg(&args, "to", ""))?;
    let subject = sanitize_header_value(&str_arg(&args, "subject", ""));
    let verification = ctx
        .verifier
        .verify(
            &str_arg(&args, "body", ""),
            VerifyOptions {
                fallback_to_original_on_failure: true,
                ..Default::default()
            },
        )
        .await;
    if verification.body.trim().is_empty() {
        return Ok(json!({"error": "Cannot send an empty email body."}));
    }
    let mut warnings = send_verification_warnings(&verification);
    let html_body = text_to_html(verification.body.trim());
    let outgoing_msg_id = generate_message_id(ctx.mailbox_id());
    let message_id = send_mail(ctx, &to, &subject, &html_body, &outgoing_msg_id, None).await?;
    let mut email = new_sent(ctx.mailbox_id(), &to, &subject, &html_body, &message_id);
    email.thread_id = email.id.clone();
    let returned_id = match ctx
        .mailbox
        .create_email(ctx.mailbox_id(), email.clone())
        .await
    {
        Ok(()) => email.id,
        Err(err) => {
            warnings.push(sent_copy_warning(&err));
            message_id
        }
    };
    let mut result = json!({
        "status": "sent", "messageId": returned_id,
        "message": format!("Email sent to {to}")
    });
    attach_warnings(&mut result, warnings);
    Ok(result)
}

async fn send_reply(args: Value, ctx: &ToolContext) -> Result<Value> {
    if let Some(reason) = ctx.mailbox.check_send_rate_limit(ctx.mailbox_id()).await? {
        return Err(Error::RateLimited(reason));
    }
    let original_id = str_arg(&args, "originalEmailId", "");
    let Some(original) = ctx
        .mailbox
        .get_email(ctx.mailbox_id(), &original_id)
        .await?
    else {
        return Ok(json!({"error": "Original email not found"}));
    };
    if original.folder == "draft" || original.folder == "sent" {
        return Ok(json!({"error": "Cannot reply directly to a draft or sent message"}));
    }
    // Strictly parse a single bare address and pass ONLY that normalized
    // address to the mail transport so display-name/comma smuggling cannot
    // widen reply permission to a third party.
    let to_bare = parse_single_recipient(&str_arg(&args, "to", ""))?;
    if !same_email_address(&to_bare, &original.sender) {
        return Ok(json!({
            "error": "Refusing to send a reply to an address other than the original sender"
        }));
    }
    let subject = sanitize_header_value(&str_arg(&args, "subject", ""));
    let verification = ctx
        .verifier
        .verify(
            &str_arg(&args, "body", ""),
            VerifyOptions {
                fallback_to_original_on_failure: true,
                ..Default::default()
            },
        )
        .await;
    if verification.body.trim().is_empty() {
        return Ok(json!({"error": "Cannot send an empty email body."}));
    }
    let mut warnings = send_verification_warnings(&verification);
    let quoted =
        build_quoted_reply_block(&original.date, &original.sender, Some(&original.body_html));
    let full_html = format!("{}{}", text_to_html(verification.body.trim()), quoted);
    let (orig_msg_id, references) = build_references_chain(&original);
    let outgoing_msg_id = generate_message_id(ctx.mailbox_id());
    let message_id = send_mail(
        ctx,
        &to_bare,
        &subject,
        &full_html,
        &outgoing_msg_id,
        Some((&orig_msg_id, &references)),
    )
    .await?;
    let mut email = new_sent(
        ctx.mailbox_id(),
        &to_bare,
        &subject,
        &full_html,
        &message_id,
    );
    email.in_reply_to = Some(orig_msg_id);
    email.thread_id = if original.thread_id.is_empty() {
        original.id.clone()
    } else {
        original.thread_id.clone()
    };
    email.references = references;
    let returned_id = match ctx
        .mailbox
        .create_email(ctx.mailbox_id(), email.clone())
        .await
    {
        Ok(()) => email.id,
        Err(err) => {
            warnings.push(sent_copy_warning(&err));
            message_id
        }
    };
    let mut result = json!({
        "status": "sent", "messageId": returned_id,
        "message": format!("Reply sent to {to_bare}")
    });
    attach_warnings(&mut result, warnings);
    Ok(result)
}

fn email_metadata(email: &Email) -> Value {
    json!({
        "id": email.id,
        "mailbox_id": email.mailbox_id,
        "folder": email.folder,
        "subject": email.subject,
        "sender": email.sender,
        "recipient": email.recipient,
        "date": email.date,
        "thread_id": email.thread_id,
        "read": email.read,
    })
}

fn enrich_email(email: &Email) -> Value {
    let mut value = json!(email);
    if let Some(obj) = value.as_object_mut() {
        obj.insert(
            "body_text".into(),
            json!(strip_html_to_text(&email.body_html)),
        );
    }
    value
}

fn new_draft(mailbox_id: &str, to: &str, subject: &str, body_html: &str) -> Email {
    let id = Uuid::new_v4().to_string();
    let norm_mailbox = mailbox_id.trim().to_ascii_lowercase();
    Email {
        id: id.clone(),
        mailbox_id: norm_mailbox.clone(),
        folder: "draft".into(),
        subject: subject.into(),
        sender: norm_mailbox,
        recipient: to.trim().to_ascii_lowercase(),
        date: now_rfc3339(),
        body_html: body_html.into(),
        thread_id: id,
        in_reply_to: None,
        references: Vec::new(),
        message_id: None,
        read: true,
    }
}

fn new_sent(mailbox_id: &str, to: &str, subject: &str, body_html: &str, message_id: &str) -> Email {
    let mut email = new_draft(mailbox_id, to, subject, body_html);
    email.folder = "sent".into();
    email.message_id = Some(strip_angle_brackets(message_id));
    email
}

fn strip_angle_brackets(value: &str) -> String {
    value
        .trim()
        .trim_matches(|c| c == '<' || c == '>')
        .trim()
        .to_string()
}

fn generate_message_id(mailbox_id: &str) -> String {
    let domain = mailbox_id
        .trim()
        .split('@')
        .nth(1)
        .filter(|d| !d.is_empty())
        .unwrap_or("localhost");
    format!("{}@{domain}", Uuid::new_v4())
}

/// Match upstream `buildReferencesChain`: deduplicate existing references and
/// append the replied-to message's ID.
fn build_references_chain(original: &Email) -> (String, Vec<String>) {
    let orig_msg_id = strip_angle_brackets(
        original
            .message_id
            .as_deref()
            .filter(|id| !id.trim().is_empty())
            .unwrap_or(&original.id),
    );
    let mut references: Vec<String> = Vec::new();
    for entry in &original.references {
        let cleaned = strip_angle_brackets(entry);
        if !cleaned.is_empty() && !references.contains(&cleaned) {
            references.push(cleaned);
        }
    }
    if !orig_msg_id.is_empty() && !references.contains(&orig_msg_id) {
        references.push(orig_msg_id.clone());
    }
    (orig_msg_id, references)
}

async fn send_mail(
    ctx: &ToolContext,
    to: &str,
    subject: &str,
    html_body: &str,
    outgoing_msg_id: &str,
    threading: Option<(&str, &[String])>,
) -> Result<String> {
    let mut headers = HashMap::new();
    headers.insert("Message-ID".into(), format!("<{outgoing_msg_id}>"));
    if let Some((orig_msg_id, references)) = threading {
        headers.insert("In-Reply-To".into(), format!("<{orig_msg_id}>"));
        if !references.is_empty() {
            let joined = references
                .iter()
                .map(|r| format!("<{r}>"))
                .collect::<Vec<_>>()
                .join(" ");
            headers.insert("References".into(), joined);
        }
    }
    ctx.mailer
        .send(OutgoingMail {
            to: to.to_string(),
            from: ctx.mailbox_id().trim().to_ascii_lowercase(),
            subject: subject.to_string(),
            html: html_body.to_string(),
            headers,
        })
        .await
}

fn draft_verification_warnings(result: &VerificationResult) -> Vec<String> {
    if result.verified {
        Vec::new()
    } else {
        vec!["Draft body could not be AI-verified and was saved unverified.".to_string()]
    }
}

fn send_verification_warnings(result: &VerificationResult) -> Vec<String> {
    if result.verified {
        Vec::new()
    } else {
        vec![VERIFICATION_WARNING.to_string()]
    }
}

fn sent_copy_warning(err: &Error) -> String {
    format!(
        "Mail was accepted, but its Sent copy could not be saved ({}). Do not resend.",
        crate::security::redact(&err.to_string())
    )
}

fn attach_warnings(result: &mut Value, warnings: Vec<String>) {
    if !warnings.is_empty() {
        result["warning"] = json!(warnings.join(" "));
    }
}
