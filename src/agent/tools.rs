//! Tool definitions, permission-gated registry and concrete mailbox tools.

use std::{collections::HashMap, sync::Arc};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::RwLock;
use uuid::Uuid;

use crate::{
    config::EmailAutomationSettings,
    error::{Error, Result},
    llm::ToolSpec,
    observability::{Decision, Metrics},
    pipeline::{
        build_quoted_reply_block, text_to_html, DraftVerifier, VerificationResult, VerifyOptions,
    },
    storage::{Email, MailboxStore, SettingsStore},
};

use super::{
    policy::{Caller, Capability, PolicyEngine},
    skills::{
        find_resource, find_skill, load_skills, upsert_skill, SkillInput, SKILLS_SETTING_KEY,
    },
};

/// Minimal outgoing mail. Real transports (SMTP, API) implement the trait; the
/// bundled [`RecordingMailer`] captures sends for tests and the demo.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutgoingMail {
    pub to: String,
    pub from: String,
    pub subject: String,
    pub html: String,
    pub headers: HashMap<String, String>,
}

#[async_trait]
pub trait MailTransport: Send + Sync + std::fmt::Debug {
    async fn send(&self, mail: OutgoingMail) -> Result<String>;
}

#[derive(Debug, Default)]
pub struct RecordingMailer {
    sent: Arc<RwLock<Vec<OutgoingMail>>>,
}

impl RecordingMailer {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn sent(&self) -> Vec<OutgoingMail> {
        self.sent.read().await.clone()
    }
}

#[async_trait]
impl MailTransport for RecordingMailer {
    async fn send(&self, mail: OutgoingMail) -> Result<String> {
        let message_id = format!("<{}@local>", Uuid::new_v4());
        self.sent.write().await.push(mail);
        Ok(message_id)
    }
}

/// Everything a tool needs, assembled once per agent turn.
#[derive(Clone)]
pub struct ToolContext {
    pub caller: Caller,
    pub mailbox_id: String,
    pub settings: EmailAutomationSettings,
    pub mailbox: Arc<dyn MailboxStore>,
    pub settings_store: Arc<dyn SettingsStore>,
    pub verifier: Arc<DraftVerifier>,
    pub mailer: Arc<dyn MailTransport>,
}

#[async_trait]
pub trait Tool: Send + Sync + std::fmt::Debug {
    fn spec(&self) -> ToolSpec;
    fn capability(&self) -> Capability;
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<Value>;
}

const FOLDERS: &str = "inbox, sent, draft, archive, trash";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolKind {
    ListMailboxes,
    ListEmails,
    GetEmail,
    GetThread,
    SearchEmails,
    CountEmails,
    DraftEmail,
    DraftReply,
    UpdateDraft,
    SendEmail,
    SendReply,
    MarkEmailRead,
    MoveEmail,
    DiscardDraft,
    DeleteEmail,
    SaveSkill,
    LoadSkill,
    ReadSkillFile,
}

impl ToolKind {
    pub const ALL: [ToolKind; 18] = [
        Self::ListMailboxes,
        Self::ListEmails,
        Self::GetEmail,
        Self::GetThread,
        Self::SearchEmails,
        Self::CountEmails,
        Self::DraftEmail,
        Self::DraftReply,
        Self::UpdateDraft,
        Self::SendEmail,
        Self::SendReply,
        Self::MarkEmailRead,
        Self::MoveEmail,
        Self::DiscardDraft,
        Self::DeleteEmail,
        Self::SaveSkill,
        Self::LoadSkill,
        Self::ReadSkillFile,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::ListMailboxes => "list_mailboxes",
            Self::ListEmails => "list_emails",
            Self::GetEmail => "get_email",
            Self::GetThread => "get_thread",
            Self::SearchEmails => "search_emails",
            Self::CountEmails => "count_emails",
            Self::DraftEmail => "draft_email",
            Self::DraftReply => "draft_reply",
            Self::UpdateDraft => "update_draft",
            Self::SendEmail => "send_email",
            Self::SendReply => "send_reply",
            Self::MarkEmailRead => "mark_email_read",
            Self::MoveEmail => "move_email",
            Self::DiscardDraft => "discard_draft",
            Self::DeleteEmail => "delete_email",
            Self::SaveSkill => "save_skill",
            Self::LoadSkill => "load_skill",
            Self::ReadSkillFile => "read_skill_file",
        }
    }

    fn capability(self) -> Capability {
        match self {
            Self::ListMailboxes => Capability::ListMailboxes,
            Self::SendEmail => Capability::SendNewEmail,
            Self::SendReply => Capability::SendReply,
            Self::DraftEmail | Self::DraftReply => Capability::DraftEmail,
            Self::UpdateDraft | Self::DiscardDraft => Capability::ManageDraft,
            Self::DeleteEmail => Capability::OrganizeMail,
            Self::MarkEmailRead | Self::MoveEmail => Capability::OrganizeMail,
            Self::SaveSkill | Self::LoadSkill | Self::ReadSkillFile => Capability::ManageSkills,
            _ => Capability::ReadEmail,
        }
    }

    fn spec(self) -> ToolSpec {
        let (description, parameters) = match self {
            Self::ListMailboxes => (
                "List all available mailboxes (id, email, name).",
                json!({"type":"object","properties":{}}),
            ),
            Self::ListEmails => (
                "List emails in a folder. Returns metadata (id, subject, sender, date, thread_id).",
                json!({"type":"object","properties":{
                    "folder":{"type":"string","description":FOLDERS},
                    "limit":{"type":"integer","minimum":1,"maximum":100},
                    "page":{"type":"integer","minimum":1}
                }}),
            ),
            Self::GetEmail => (
                "Get a single email with its full body and attachments metadata.",
                json!({"type":"object","required":["emailId"],"properties":{"emailId":{"type":"string"}}}),
            ),
            Self::GetThread => (
                "Get all emails in a conversation thread, sorted chronologically.",
                json!({"type":"object","required":["threadId"],"properties":{"threadId":{"type":"string"}}}),
            ),
            Self::SearchEmails => (
                "Search emails by query across subject and body.",
                json!({"type":"object","required":["query"],"properties":{
                    "query":{"type":"string"},"folder":{"type":"string"},
                    "limit":{"type":"integer","minimum":1,"maximum":100},
                    "page":{"type":"integer","minimum":1}
                }}),
            ),
            Self::CountEmails => (
                "Count emails in a folder or matching a query, for pagination planning.",
                json!({"type":"object","properties":{"folder":{"type":"string"},"query":{"type":"string"}}}),
            ),
            Self::DraftEmail => (
                "Save a new email draft for human review. Does NOT send.",
                json!({"type":"object","required":["to","subject","body"],"properties":{
                    "to":{"type":"string"},"subject":{"type":"string"},"body":{"type":"string"}
                }}),
            ),
            Self::DraftReply => (
                "Save a reply draft for human review. Does NOT send.",
                json!({"type":"object","required":["originalEmailId","to","subject","body"],"properties":{
                    "originalEmailId":{"type":"string"},"to":{"type":"string"},
                    "subject":{"type":"string"},"body":{"type":"string"}
                }}),
            ),
            Self::UpdateDraft => (
                "Update an existing draft in place, keeping its draft ID. Does NOT send.",
                json!({"type":"object","required":["draftId"],"properties":{
                    "draftId":{"type":"string"},"to":{"type":"string"},
                    "subject":{"type":"string"},
                    "body":{"type":"string","description":"Plain-text replacement body"},
                    "bodyHtml":{"type":"string","description":"HTML replacement body"}
                }}),
            ),
            Self::SendEmail => (
                "Send a new email. Only available when the caller's send permission is enabled.",
                json!({"type":"object","required":["to","subject","body"],"properties":{
                    "to":{"type":"string"},"subject":{"type":"string"},"body":{"type":"string"}
                }}),
            ),
            Self::SendReply => (
                "Reply to an existing email in its thread. Requires the reply permission.",
                json!({"type":"object","required":["originalEmailId","to","subject","body"],"properties":{
                    "originalEmailId":{"type":"string"},"to":{"type":"string"},
                    "subject":{"type":"string"},"body":{"type":"string"}
                }}),
            ),
            Self::MarkEmailRead => (
                "Mark an email read or unread.",
                json!({"type":"object","required":["emailId","read"],"properties":{
                    "emailId":{"type":"string"},"read":{"type":"boolean"}
                }}),
            ),
            Self::MoveEmail => (
                "Move an email to another folder.",
                json!({"type":"object","required":["emailId","folderId"],"properties":{
                    "emailId":{"type":"string"},"folderId":{"type":"string","description":FOLDERS}
                }}),
            ),
            Self::DiscardDraft => (
                "Delete a draft that is no longer needed.",
                json!({"type":"object","required":["draftId"],"properties":{"draftId":{"type":"string"}}}),
            ),
            Self::DeleteEmail => (
                "Permanently delete an email by ID.",
                json!({"type":"object","required":["emailId"],"properties":{"emailId":{"type":"string"}}}),
            ),
            Self::SaveSkill => (
                "Create or update a reusable skill from the operator's direct instructions.",
                json!({"type":"object","required":["name","description","instructions"],"properties":{
                    "name":{"type":"string"},"description":{"type":"string"},"instructions":{"type":"string"}
                }}),
            ),
            Self::LoadSkill => (
                "Load the instructions and supporting-file index of an enabled skill.",
                json!({"type":"object","required":["name"],"properties":{"name":{"type":"string"}}}),
            ),
            Self::ReadSkillFile => (
                "Read a text resource bundled with an enabled skill. Files are never executed.",
                json!({"type":"object","required":["name","path"],"properties":{
                    "name":{"type":"string"},"path":{"type":"string"}
                }}),
            ),
        };
        ToolSpec {
            name: self.name().into(),
            description: description.into(),
            parameters,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EmailTool {
    kind: ToolKind,
}

impl EmailTool {
    pub fn new(kind: ToolKind) -> Self {
        Self { kind }
    }
}

#[async_trait]
impl Tool for EmailTool {
    fn spec(&self) -> ToolSpec {
        self.kind.spec()
    }

    fn capability(&self) -> Capability {
        self.kind.capability()
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<Value> {
        match self.kind {
            ToolKind::ListMailboxes => {
                let mut mailboxes = ctx.mailbox.list_mailboxes().await?;
                let caller_known = mailboxes.iter().any(|mailbox| {
                    mailbox.email.eq_ignore_ascii_case(&ctx.mailbox_id)
                        || mailbox.id.eq_ignore_ascii_case(&ctx.mailbox_id)
                });
                if !caller_known {
                    mailboxes.push(crate::storage::MailboxSummary::new(&ctx.mailbox_id));
                }
                let mailboxes: Vec<Value> = mailboxes
                    .iter()
                    .map(|mailbox| {
                        json!({
                            "id": mailbox.id,
                            "email": mailbox.email,
                            "name": mailbox.display_name(),
                        })
                    })
                    .collect();
                Ok(json!(mailboxes))
            }
            ToolKind::ListEmails => {
                let folder = str_arg(&args, "folder", "inbox");
                let limit = num_arg(&args, "limit", 20).clamp(1, 100);
                let page = num_arg(&args, "page", 1).max(1);
                let emails = ctx
                    .mailbox
                    .list_emails(&ctx.mailbox_id, &folder, limit, page)
                    .await?;
                Ok(json!(emails))
            }
            ToolKind::GetEmail => {
                let id = str_arg(&args, "emailId", "");
                match ctx.mailbox.get_email(&ctx.mailbox_id, &id).await? {
                    Some(email) => Ok(json!(email)),
                    None => Ok(json!({"error": "Email not found"})),
                }
            }
            ToolKind::GetThread => {
                let thread_id = str_arg(&args, "threadId", "");
                Ok(json!(
                    ctx.mailbox.get_thread(&ctx.mailbox_id, &thread_id).await?
                ))
            }
            ToolKind::SearchEmails => {
                let query = str_arg(&args, "query", "");
                let folder = args.get("folder").and_then(Value::as_str);
                let limit = num_arg(&args, "limit", 20).clamp(1, 100);
                let page = num_arg(&args, "page", 1).max(1);
                let found = ctx
                    .mailbox
                    .search_emails(&ctx.mailbox_id, &query, folder)
                    .await?;
                let start = page.saturating_sub(1).saturating_mul(limit);
                Ok(json!(found
                    .into_iter()
                    .skip(start)
                    .take(limit)
                    .collect::<Vec<_>>()))
            }
            ToolKind::CountEmails => {
                if let Some(query) = args.get("query").and_then(Value::as_str) {
                    let folder = args.get("folder").and_then(Value::as_str);
                    let found = ctx
                        .mailbox
                        .search_emails(&ctx.mailbox_id, query, folder)
                        .await?;
                    Ok(json!({"total": found.len()}))
                } else {
                    let folder = str_arg(&args, "folder", "inbox");
                    Ok(json!({"total": ctx.mailbox.count_emails(&ctx.mailbox_id, &folder).await?}))
                }
            }
            ToolKind::DraftEmail => {
                let to = str_arg(&args, "to", "");
                let subject = str_arg(&args, "subject", "");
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
                    return Ok(
                        json!({"error": "Draft verification removed all content; nothing to save."}),
                    );
                }
                let mut email = new_draft(
                    &ctx.mailbox_id,
                    &to,
                    &subject,
                    &text_to_html(verification.body.trim()),
                );
                email.thread_id = email.id.clone();
                ctx.mailbox
                    .create_email(&ctx.mailbox_id, email.clone())
                    .await?;
                let mut result = json!({
                    "status": "draft_saved", "draftId": email.id,
                    "message": "Draft saved to Drafts. Review it before sending.",
                });
                if !verification.verified {
                    result["warning"] =
                        json!("Draft body could not be AI-verified and was saved unverified.");
                }
                Ok(result)
            }
            ToolKind::DraftReply => {
                let original_id = str_arg(&args, "originalEmailId", "");
                let original = ctx.mailbox.get_email(&ctx.mailbox_id, &original_id).await?;
                let thread_id = original
                    .as_ref()
                    .map(|e| e.thread_id.clone())
                    .unwrap_or_else(|| original_id.clone());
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
                    return Ok(
                        json!({"error": "Draft verification removed all content; nothing to save."}),
                    );
                }
                let quoted = original
                    .as_ref()
                    .map(|e| build_quoted_reply_block(&e.date, &e.sender, Some(&e.body_html)))
                    .unwrap_or_default();
                let body_html = format!("{}{}", text_to_html(verification.body.trim()), quoted);
                let mut email = new_draft(
                    &ctx.mailbox_id,
                    &str_arg(&args, "to", ""),
                    &str_arg(&args, "subject", ""),
                    &body_html,
                );
                email.in_reply_to = Some(original_id.clone());
                email.thread_id = thread_id;
                ctx.mailbox
                    .create_email(&ctx.mailbox_id, email.clone())
                    .await?;
                let mut result = json!({
                    "status": "draft_saved", "draftId": email.id,
                    "message": "Reply draft saved. Review it before sending.",
                });
                if !verification.verified {
                    result["warning"] =
                        json!("Draft body could not be AI-verified and was saved unverified.");
                }
                Ok(result)
            }
            ToolKind::UpdateDraft => {
                let id = str_arg(&args, "draftId", "");
                let Some(existing) = ctx.mailbox.get_email(&ctx.mailbox_id, &id).await? else {
                    return Ok(json!({"error": "Draft not found"}));
                };
                if existing.folder != "draft" {
                    return Ok(json!({"error": "Cannot update: email is not a draft"}));
                }
                // Prefer the HTML form when supplied, mirroring upstream's
                // `bodyHtml` parameter; otherwise accept the plain-text `body`
                // used by the other Rust tools. With neither, re-verify the
                // existing body so a metadata-only edit still gets a receipt.
                let body_html = args
                    .get("bodyHtml")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let plain_body = args.get("body").and_then(Value::as_str).map(str::to_string);
                let raw_body = body_html
                    .clone()
                    .or_else(|| plain_body.clone())
                    .unwrap_or_else(|| existing.body_html.clone());
                let verification = ctx
                    .verifier
                    .verify(
                        &raw_body,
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
                let mut warnings = Vec::new();
                if !verification.verified {
                    warnings.push(
                        "AI draft verification was unavailable; the draft was saved unverified."
                            .to_string(),
                    );
                }
                let verified_body = if body_html.is_some() || plain_body.is_none() {
                    verification.body.trim().to_string()
                } else {
                    text_to_html(verification.body.trim())
                };
                let mut patch = crate::storage::EmailPatch {
                    body_html: Some(verified_body),
                    ..Default::default()
                };
                if let Some(to) = args.get("to").and_then(Value::as_str) {
                    patch.recipient = Some(to.trim().to_ascii_lowercase());
                }
                if let Some(subject) = args.get("subject").and_then(Value::as_str) {
                    patch.subject = Some(subject.to_string());
                }
                if ctx
                    .mailbox
                    .update_email(&ctx.mailbox_id, &id, patch)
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
            ToolKind::SendEmail => {
                if let Some(reason) = ctx.mailbox.check_send_rate_limit(&ctx.mailbox_id).await? {
                    return Err(Error::RateLimited(reason));
                }
                let to = str_arg(&args, "to", "");
                let subject = str_arg(&args, "subject", "");
                // The verifier is a content-quality check, not the send
                // authorization gate. If it is down, send the explicitly
                // approved body with a warning instead of blocking delivery.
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
                let mut warnings = verification_warnings(&verification);
                // Tool bodies are plain text; escape before placing them in the
                // HTML mail body so model output cannot inject markup.
                let html_body = text_to_html(verification.body.trim());
                let message_id = send_mail(ctx, &to, &subject, &html_body, None).await?;
                let mut email = new_sent(&ctx.mailbox_id, &to, &subject, &html_body, &message_id);
                email.thread_id = email.id.clone();
                let returned_id = match ctx
                    .mailbox
                    .create_email(&ctx.mailbox_id, email.clone())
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
            ToolKind::SendReply => {
                if let Some(reason) = ctx.mailbox.check_send_rate_limit(&ctx.mailbox_id).await? {
                    return Err(Error::RateLimited(reason));
                }
                let original_id = str_arg(&args, "originalEmailId", "");
                let Some(original) = ctx.mailbox.get_email(&ctx.mailbox_id, &original_id).await?
                else {
                    return Ok(json!({"error": "Original email not found"}));
                };
                let to = str_arg(&args, "to", "");
                // Reply permission is not new-email permission. Without this
                // check a caller allowed to reply could address any third party.
                if !same_email_address(&to, &original.sender) {
                    return Ok(json!({
                        "error": "Refusing to send a reply to an address other than the original sender"
                    }));
                }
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
                let mut warnings = verification_warnings(&verification);
                let quoted = build_quoted_reply_block(
                    &original.date,
                    &original.sender,
                    Some(&original.body_html),
                );
                let full_html = format!("{}{}", text_to_html(verification.body.trim()), quoted);
                let subject = str_arg(&args, "subject", "");
                let message_id = send_mail(ctx, &to, &subject, &full_html, Some(&original)).await?;
                let mut email = new_sent(&ctx.mailbox_id, &to, &subject, &full_html, &message_id);
                email.in_reply_to = original.message_id.clone().or(Some(original_id));
                email.thread_id = original.thread_id.clone();
                email.references = original.references.clone();
                let returned_id = match ctx
                    .mailbox
                    .create_email(&ctx.mailbox_id, email.clone())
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
                    "message": format!("Reply sent to {to}")
                });
                attach_warnings(&mut result, warnings);
                Ok(result)
            }
            ToolKind::MarkEmailRead => {
                let id = str_arg(&args, "emailId", "");
                let read = args.get("read").and_then(Value::as_bool).unwrap_or(false);
                match ctx
                    .mailbox
                    .update_email(
                        &ctx.mailbox_id,
                        &id,
                        crate::storage::EmailPatch {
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
                let folder = str_arg(&args, "folderId", "archive");
                if ctx.mailbox.get_email(&ctx.mailbox_id, &id).await?.is_none() {
                    return Ok(json!({"error": "Email not found"}));
                }
                if ctx
                    .mailbox
                    .move_email(&ctx.mailbox_id, &id, &folder)
                    .await?
                {
                    Ok(json!({"status": "moved", "emailId": id, "folder": folder}))
                } else {
                    Ok(json!({"error": "Failed to move email"}))
                }
            }
            ToolKind::DiscardDraft => {
                let id = str_arg(&args, "draftId", "");
                match ctx.mailbox.get_email(&ctx.mailbox_id, &id).await? {
                    Some(email) if email.folder == "draft" => {
                        ctx.mailbox.delete_email(&ctx.mailbox_id, &id).await?;
                        Ok(json!({"status": "discarded", "draftId": id}))
                    }
                    Some(_) => Ok(json!({"error": "Cannot discard: email is not a draft"})),
                    None => Ok(json!({"error": "Draft not found"})),
                }
            }
            ToolKind::DeleteEmail => {
                let id = str_arg(&args, "emailId", "");
                match ctx.mailbox.delete_email(&ctx.mailbox_id, &id).await? {
                    Some(_) => Ok(json!({"status": "deleted", "emailId": id})),
                    None => Ok(json!({"error": "Email not found", "emailId": id})),
                }
            }
            ToolKind::SaveSkill => {
                let value = ctx.settings_store.get_setting(SKILLS_SETTING_KEY).await?;
                let mut skills = load_skills(value.as_ref());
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
                let skills = load_skills(value.as_ref());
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
                super::skills::validate_resource_path(&path)?;
                let value = ctx.settings_store.get_setting(SKILLS_SETTING_KEY).await?;
                let skills = load_skills(value.as_ref());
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
}

fn new_draft(mailbox_id: &str, to: &str, subject: &str, body_html: &str) -> Email {
    let id = Uuid::new_v4().to_string();
    Email {
        id: id.clone(),
        mailbox_id: mailbox_id.into(),
        folder: "draft".into(),
        subject: subject.into(),
        sender: mailbox_id.to_ascii_lowercase(),
        recipient: to.to_ascii_lowercase(),
        date: crate::storage::now_rfc3339(),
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
    email.message_id = Some(
        message_id
            .trim_matches(|c| c == '<' || c == '>')
            .to_string(),
    );
    email
}

async fn send_mail(
    ctx: &ToolContext,
    to: &str,
    subject: &str,
    html_body: &str,
    original: Option<&Email>,
) -> Result<String> {
    let mut headers = HashMap::new();
    if let Some(original) = original {
        headers.insert(
            "In-Reply-To".into(),
            original
                .message_id
                .clone()
                .unwrap_or_else(|| original.id.clone()),
        );
        if !original.references.is_empty() {
            headers.insert("References".into(), original.references.join(" "));
        }
    }
    ctx.mailer
        .send(OutgoingMail {
            to: to.to_string(),
            from: ctx.mailbox_id.clone(),
            subject: subject.to_string(),
            html: html_body.to_string(),
            headers,
        })
        .await
}

fn str_arg(args: &Value, key: &str, default: &str) -> String {
    args.get(key)
        .and_then(Value::as_str)
        .unwrap_or(default)
        .to_string()
}

/// Extract the bare address from `Name <addr@example.com>` so reply
/// authorization cannot be bypassed by changing the display name.
fn normalized_email_address(value: &str) -> String {
    let value = value.trim();
    if let (Some(start), Some(end)) = (value.rfind('<'), value.rfind('>')) {
        if start < end {
            return value[start + 1..end].trim().to_ascii_lowercase();
        }
    }
    value.to_ascii_lowercase()
}

fn same_email_address(a: &str, b: &str) -> bool {
    normalized_email_address(a) == normalized_email_address(b)
}

const VERIFICATION_WARNING: &str = "AI draft verification was unavailable; the original body was sent unchanged. Check the configured verifier model/provider.";

fn verification_warnings(result: &VerificationResult) -> Vec<String> {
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

fn num_arg(args: &Value, key: &str, default: usize) -> usize {
    args.get(key)
        .and_then(Value::as_i64)
        .map(|n| n.max(0) as usize)
        .unwrap_or(default)
}

/// Registry that enforces capability checks before any tool executes.
#[derive(Debug, Clone)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
    policy: Arc<PolicyEngine>,
    metrics: Arc<dyn Metrics>,
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::with_defaults(Arc::new(()))
    }
}

impl ToolRegistry {
    pub fn with_defaults(metrics: Arc<dyn Metrics>) -> Self {
        let mut tools: HashMap<String, Arc<dyn Tool>> = HashMap::new();
        for kind in ToolKind::ALL {
            let tool = Arc::new(EmailTool::new(kind)) as Arc<dyn Tool>;
            tools.insert(kind.name().into(), tool);
        }
        Self {
            tools,
            policy: Arc::new(PolicyEngine),
            metrics,
        }
    }

    pub fn specs(&self) -> Vec<ToolSpec> {
        let mut specs: Vec<ToolSpec> = self.tools.values().map(|t| t.spec()).collect();
        specs.sort_by(|a, b| a.name.cmp(&b.name));
        specs
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    pub async fn execute(&self, name: &str, args: Value, ctx: &ToolContext) -> Result<Value> {
        let tool = self
            .tools
            .get(name)
            .ok_or_else(|| Error::tool(name, "unknown tool"))?;
        self.policy
            .check(tool.capability(), &ctx.caller, &ctx.settings)?;
        validate_args(&tool.spec().parameters, &args)?;

        let outcome = tool.call(args, ctx).await;
        let outcome_label = match &outcome {
            Ok(value) if value.get("error").is_some() => "error_result",
            Ok(_) => "ok",
            Err(_) => "failed",
        };
        self.metrics.counter("tool.call", 1).await;
        self.metrics
            .decision(Decision {
                stage: "tool".into(),
                outcome: outcome_label.into(),
                reason: name.to_string(),
                mailbox_id: Some(ctx.caller.to_string()),
            })
            .await;
        outcome.map_err(|err| Error::tool(name, err.to_string()))
    }
}

fn validate_args(schema: &Value, args: &Value) -> Result<()> {
    let Some(object) = args.as_object() else {
        return Err(Error::config("tool arguments must be a JSON object"));
    };
    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        for key in required.iter().filter_map(Value::as_str) {
            if !object.contains_key(key) {
                return Err(Error::config(format!("missing required argument: {key}")));
            }
        }
    }
    if let Some(properties) = schema.get("properties").and_then(Value::as_object) {
        for (key, value) in object {
            if let Some(kind) = properties
                .get(key)
                .and_then(|p| p.get("type"))
                .and_then(Value::as_str)
            {
                let valid = match kind {
                    "string" => value.is_string(),
                    "integer" | "number" => value.is_number(),
                    "boolean" => value.is_boolean(),
                    _ => true,
                };
                if !valid {
                    return Err(Error::config(format!("argument '{key}' must be {kind}")));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::LlmConfig,
        llm::{MockTransport, RouterBuilder},
        secrets::SecretString,
        storage::InMemoryStore,
    };

    struct Fixture {
        ctx: ToolContext,
        registry: ToolRegistry,
        store: Arc<InMemoryStore>,
        mailer: Arc<RecordingMailer>,
    }

    fn fixture(settings: EmailAutomationSettings) -> Fixture {
        let store = Arc::new(InMemoryStore::with_default_config(SecretString::new("k")));
        let transport = Arc::new(MockTransport::new());
        let router = Arc::new(RouterBuilder::new(store.clone(), transport).build());
        let verifier = Arc::new(DraftVerifier::new(
            router,
            crate::config::AgentConfig::default(),
            Arc::new(()),
        ));
        let mailer = Arc::new(RecordingMailer::new());
        let ctx = ToolContext {
            caller: Caller::Chat {
                mailbox_id: "a@example.com".into(),
            },
            mailbox_id: "a@example.com".into(),
            settings,
            mailbox: store.clone(),
            settings_store: store.clone(),
            verifier,
            mailer: mailer.clone(),
        };
        Fixture {
            ctx,
            registry: ToolRegistry::default(),
            store,
            mailer,
        }
    }

    #[tokio::test]
    async fn registry_denies_send_when_permission_is_off() {
        let fixture = fixture(EmailAutomationSettings::default());
        let result = fixture
            .registry
            .execute(
                "send_email",
                json!({"to":"b@example.com","subject":"hi","body":"hello"}),
                &fixture.ctx,
            )
            .await;
        assert!(matches!(result, Err(Error::PolicyDenied { .. })));
        assert!(fixture.mailer.sent().await.is_empty());
    }

    #[tokio::test]
    async fn enabled_chat_send_actually_saves_sent_copy() {
        let settings = EmailAutomationSettings {
            allow_chat_send_new_emails: true,
            ..Default::default()
        };
        let fixture = fixture(settings);
        fixture
            .store
            .seed_setting(
                "llm.config",
                serde_json::to_value(LlmConfig::with_builtin_defaults(SecretString::new("k")))
                    .unwrap(),
            )
            .await;
        let result = fixture
            .registry
            .execute(
                "send_email",
                json!({"to":"b@example.com","subject":"hi","body":"hello <b>there</b>"}),
                &fixture.ctx,
            )
            .await
            .unwrap();
        assert_eq!(result["status"], "sent");
        let sent = fixture.mailer.sent().await;
        assert_eq!(sent.len(), 1);
        // Plain-text tool output must be escaped, never interpreted as markup.
        assert!(sent[0].html.contains("&lt;b&gt;there&lt;/b&gt;"));
        assert!(!sent[0].html.contains("<b>there</b>"));
        assert_eq!(
            fixture
                .store
                .list_emails("a@example.com", "sent", 10, 1)
                .await
                .unwrap()
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn send_email_survives_a_verifier_outage_with_a_warning() {
        let settings = EmailAutomationSettings {
            allow_chat_send_new_emails: true,
            ..Default::default()
        };
        let fixture = fixture(settings);
        let body = "This is a valid business email body that is long enough to verify.";
        let result = fixture
            .registry
            .execute(
                "send_email",
                json!({"to":"b@example.com","subject":"hi","body":body}),
                &fixture.ctx,
            )
            .await
            .unwrap();

        assert_eq!(result["status"], "sent");
        assert!(result["warning"]
            .as_str()
            .unwrap()
            .contains("verification was unavailable"));
        let sent = fixture.mailer.sent().await;
        assert_eq!(sent.len(), 1);
        // The explicitly approved body still went out unchanged.
        assert!(sent[0].html.contains(body));
    }

    #[tokio::test]
    async fn send_reply_survives_a_verifier_outage_with_a_warning() {
        let settings = EmailAutomationSettings {
            allow_chat_send_replies: true,
            ..Default::default()
        };
        let fixture = fixture(settings);
        let mut original = Email::new("a@example.com", "Question", "<p>Can you help?</p>");
        original.id = "orig-outage".into();
        original.thread_id = "thread-outage".into();
        original.sender = "client@example.net".into();
        fixture.store.seed_email(original).await;
        let body = "This reply body is definitely longer than twenty characters.";

        let result = fixture
            .registry
            .execute(
                "send_reply",
                json!({
                    "originalEmailId":"orig-outage","to":"client@example.net",
                    "subject":"Re: Question","body":body
                }),
                &fixture.ctx,
            )
            .await
            .unwrap();

        assert_eq!(result["status"], "sent");
        assert!(result["warning"]
            .as_str()
            .unwrap()
            .contains("verification was unavailable"));
        let sent = fixture.mailer.sent().await;
        assert_eq!(sent.len(), 1);
        assert!(sent[0].html.contains(body));
        assert!(sent[0].html.contains("blockquote"));
    }

    #[tokio::test]
    async fn empty_bodies_are_never_sent() {
        let settings = EmailAutomationSettings {
            allow_chat_send_new_emails: true,
            ..Default::default()
        };
        let fixture = fixture(settings);
        let result = fixture
            .registry
            .execute(
                "send_email",
                json!({"to":"b@example.com","subject":"hi","body":"   "}),
                &fixture.ctx,
            )
            .await
            .unwrap();
        assert_eq!(result["error"], "Cannot send an empty email body.");
        assert!(fixture.mailer.sent().await.is_empty());
    }

    #[tokio::test]
    async fn reply_permission_cannot_target_a_third_party() {
        let settings = EmailAutomationSettings {
            allow_chat_send_replies: true,
            ..Default::default()
        };
        let fixture = fixture(settings);
        let mut original = Email::new("a@example.com", "Question", "<p>Can you help?</p>");
        original.id = "orig-2".into();
        original.thread_id = "thread-2".into();
        original.sender = "client@example.net".into();
        fixture.store.seed_email(original).await;

        let result = fixture
            .registry
            .execute(
                "send_reply",
                json!({
                    "originalEmailId":"orig-2","to":"attacker@example.org",
                    "subject":"Re: Question","body":"A sufficiently long reply body."
                }),
                &fixture.ctx,
            )
            .await
            .unwrap();
        assert!(result.get("error").is_some());
        assert!(fixture.mailer.sent().await.is_empty());
    }

    #[tokio::test]
    async fn reply_permission_can_address_the_original_sender() {
        let settings = EmailAutomationSettings {
            allow_chat_send_replies: true,
            ..Default::default()
        };
        let fixture = fixture(settings);
        let mut original = Email::new("a@example.com", "Question", "<p>Can you help?</p>");
        original.id = "orig-3".into();
        original.thread_id = "thread-3".into();
        original.sender = "client@example.net".into();
        fixture.store.seed_email(original).await;

        let result = fixture
            .registry
            .execute(
                "send_reply",
                json!({
                    "originalEmailId":"orig-3","to":"Client <client@example.net>",
                    "subject":"Re: Question","body":"Thanks!"
                }),
                &fixture.ctx,
            )
            .await
            .unwrap();
        assert_eq!(result["status"], "sent");
        let sent = fixture.mailer.sent().await;
        assert_eq!(sent.len(), 1);
        assert!(sent[0].html.starts_with("<div>Thanks!</div>"));
    }

    #[tokio::test]
    async fn draft_reply_uses_thread_and_quoted_block() {
        let fixture = fixture(EmailAutomationSettings::default());
        let mut original = Email::new("a@example.com", "Question", "<p>Can you help?</p>");
        original.id = "orig-1".into();
        original.thread_id = "thread-9".into();
        original.sender = "b@example.com".into();
        fixture.store.seed_email(original).await;
        let result = fixture
            .registry
            .execute(
                "draft_reply",
                json!({
                    "originalEmailId":"orig-1","to":"b@example.com","subject":"Re: Question",
                    "body":"Yes, I can help."
                }),
                &fixture.ctx,
            )
            .await
            .unwrap();
        let draft = fixture
            .store
            .get_email("a@example.com", result["draftId"].as_str().unwrap())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(draft.thread_id, "thread-9");
        assert!(draft.body_html.contains("blockquote"));
    }

    #[tokio::test]
    async fn update_draft_edits_in_place_and_keeps_the_id() {
        let fixture = fixture(EmailAutomationSettings::default());
        let mut draft = Email::new("a@example.com", "Old subject", "<p>old body</p>");
        draft.id = "d1".into();
        draft.thread_id = "t1".into();
        draft.folder = "draft".into();
        draft.recipient = "a@b.com".into();
        fixture.store.seed_email(draft).await;

        let body = "A longer replacement body so the model verifier is consulted.";
        let result = fixture
            .registry
            .execute(
                "update_draft",
                json!({
                    "draftId":"d1","subject":"New subject","to":"New@B.com","body":body
                }),
                &fixture.ctx,
            )
            .await
            .unwrap();
        assert_eq!(result["status"], "draft_updated");
        assert_eq!(result["draftId"], "d1");
        assert!(result["warning"]
            .as_str()
            .unwrap()
            .contains("saved unverified"));

        let updated = fixture
            .store
            .get_email("a@example.com", "d1")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(updated.id, "d1");
        assert_eq!(updated.thread_id, "t1");
        assert_eq!(updated.subject, "New subject");
        assert_eq!(updated.recipient, "new@b.com");
        assert!(updated.body_html.contains(body));
    }

    #[tokio::test]
    async fn update_draft_never_touches_a_non_draft_email() {
        let fixture = fixture(EmailAutomationSettings::default());
        let mut email = Email::new("a@example.com", "Received", "<p>keep me</p>");
        email.id = "inbox-1".into();
        email.folder = "inbox".into();
        fixture.store.seed_email(email).await;

        let result = fixture
            .registry
            .execute(
                "update_draft",
                json!({
                    "draftId":"inbox-1","subject":"changed"
                }),
                &fixture.ctx,
            )
            .await
            .unwrap();
        assert_eq!(result["error"], "Cannot update: email is not a draft");
        let unchanged = fixture
            .store
            .get_email("a@example.com", "inbox-1")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(unchanged.subject, "Received");
    }

    #[tokio::test]
    async fn update_draft_reports_missing_drafts() {
        let fixture = fixture(EmailAutomationSettings::default());
        let result = fixture
            .registry
            .execute(
                "update_draft",
                json!({"draftId":"missing","subject":"x"}),
                &fixture.ctx,
            )
            .await
            .unwrap();
        assert_eq!(result["error"], "Draft not found");
    }

    #[tokio::test]
    async fn delete_email_removes_the_message_or_reports_a_miss() {
        let fixture = fixture(EmailAutomationSettings::default());
        let mut email = Email::new("a@example.com", "Disposable", "<p>bye</p>");
        email.id = "gone".into();
        fixture.store.seed_email(email).await;

        let result = fixture
            .registry
            .execute("delete_email", json!({"emailId":"gone"}), &fixture.ctx)
            .await
            .unwrap();
        assert_eq!(result["status"], "deleted");
        assert!(fixture
            .store
            .get_email("a@example.com", "gone")
            .await
            .unwrap()
            .is_none());

        let missing = fixture
            .registry
            .execute("delete_email", json!({"emailId":"gone"}), &fixture.ctx)
            .await
            .unwrap();
        assert_eq!(missing["error"], "Email not found");
    }

    #[tokio::test]
    async fn list_mailboxes_returns_store_mailboxes_and_falls_back_to_the_caller() {
        let fixture = fixture(EmailAutomationSettings::default());
        let result = fixture
            .registry
            .execute("list_mailboxes", json!({}), &fixture.ctx)
            .await
            .unwrap();
        assert_eq!(result.as_array().unwrap().len(), 1);
        assert_eq!(result[0]["email"], "a@example.com");

        fixture
            .store
            .seed_mailbox(crate::storage::MailboxSummary {
                id: "team@example.com".into(),
                email: "team@example.com".into(),
                name: "Team".into(),
            })
            .await;
        let result = fixture
            .registry
            .execute("list_mailboxes", json!({}), &fixture.ctx)
            .await
            .unwrap();
        let mailboxes = result.as_array().unwrap();
        assert_eq!(mailboxes.len(), 2);
        assert!(mailboxes.iter().any(|m| m["name"] == "Team"));
    }

    #[tokio::test]
    async fn registry_exposes_upstream_tool_parity() {
        let registry = ToolRegistry::default();
        for name in ["list_mailboxes", "update_draft", "delete_email"] {
            assert!(registry.contains(name), "missing tool {name}");
        }
        assert_eq!(registry.specs().len(), ToolKind::ALL.len());
    }

    #[tokio::test]
    async fn search_emails_applies_limit_and_page() {
        let fixture = fixture(EmailAutomationSettings::default());
        for index in 0..3 {
            let mut email = Email::new("a@example.com", format!("Hit {index}"), "<p>needle</p>");
            email.id = format!("s{index}");
            email.date = format!("2026-01-0{}T00:00:00Z", index + 1);
            fixture.store.seed_email(email).await;
        }
        let result = fixture
            .registry
            .execute(
                "search_emails",
                json!({
                    "query":"needle","limit":1,"page":2
                }),
                &fixture.ctx,
            )
            .await
            .unwrap();
        let hits = result.as_array().unwrap();
        assert_eq!(hits.len(), 1);
        // Results are newest-first, so page 2 contains the second-newest hit.
        assert_eq!(hits[0]["subject"], "Hit 1");
    }

    #[tokio::test]
    async fn validates_required_arguments() {
        let fixture = fixture(EmailAutomationSettings::default());
        let result = fixture
            .registry
            .execute("get_email", json!({}), &fixture.ctx)
            .await;
        assert!(matches!(result, Err(Error::Config(msg)) if msg.contains("emailId")));
    }
}
