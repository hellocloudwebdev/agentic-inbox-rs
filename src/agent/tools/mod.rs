//! Tool definitions, permission-gated registry and mail transport contracts.

mod handlers;
mod validation;

#[cfg(test)]
mod tests;

use std::{collections::HashMap, sync::Arc};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{Mutex, RwLock};
use uuid::Uuid;

use crate::{
    config::EmailAutomationSettings,
    error::{Error, Result},
    llm::ToolSpec,
    observability::{Decision, Metrics},
    pipeline::DraftVerifier,
    security::redact,
    storage::{MailboxStore, SettingsStore},
};

use super::policy::{Caller, Capability, PolicyEngine};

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

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
pub trait MailTransport: Send + Sync + std::fmt::Debug {
    /// Deliver `mail` and return its RFC 2822 Message-ID. Return
    /// [`Error::MailAmbiguous`] if submission state is unknown (do not retry).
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

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl MailTransport for RecordingMailer {
    async fn send(&self, mail: OutgoingMail) -> Result<String> {
        let message_id = format!("<{}@local>", Uuid::new_v4());
        self.sent.write().await.push(mail);
        Ok(message_id)
    }
}

/// Everything a tool needs, assembled once per agent turn. The active mailbox
/// is derived solely from `caller.mailbox_id()` so caller and target mailbox
/// can never drift out of sync.
#[derive(Clone)]
pub struct ToolContext {
    pub caller: Caller,
    pub settings: EmailAutomationSettings,
    pub mailbox: Arc<dyn MailboxStore>,
    pub settings_store: Arc<dyn SettingsStore>,
    pub verifier: Arc<DraftVerifier>,
    pub mailer: Arc<dyn MailTransport>,
}

impl ToolContext {
    pub fn mailbox_id(&self) -> &str {
        self.caller.mailbox_id()
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
pub trait Tool: Send + Sync + std::fmt::Debug {
    fn spec(&self) -> ToolSpec;
    fn capability(&self) -> Capability;
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<Value>;
}

pub(crate) const FOLDERS: &str = "inbox, sent, draft, archive, trash";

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

    pub(crate) fn name(self) -> &'static str {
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

    pub(crate) fn capability(self) -> Capability {
        match self {
            Self::ListMailboxes => Capability::ListMailboxes,
            Self::SendEmail => Capability::SendNewEmail,
            Self::SendReply => Capability::SendReply,
            Self::DraftEmail | Self::DraftReply => Capability::DraftEmail,
            Self::UpdateDraft | Self::DiscardDraft => Capability::ManageDraft,
            Self::DeleteEmail => Capability::DeleteEmail,
            Self::MarkEmailRead | Self::MoveEmail => Capability::OrganizeMail,
            Self::SaveSkill | Self::LoadSkill | Self::ReadSkillFile => Capability::ManageSkills,
            _ => Capability::ReadEmail,
        }
    }

    fn spec(self) -> ToolSpec {
        let (description, parameters) = match self {
            Self::ListMailboxes => (
                "List available mailboxes (scoped to the caller's authorization).",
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
                "Get a single email with its full body and plain-text extraction.",
                json!({"type":"object","required":["emailId"],"properties":{"emailId":{"type":"string"}}}),
            ),
            Self::GetThread => (
                "Get all emails in a conversation thread, sorted chronologically.",
                json!({"type":"object","required":["threadId"],"properties":{"threadId":{"type":"string"}}}),
            ),
            Self::SearchEmails => (
                "Search emails by query across subject, body, sender, and recipient.",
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
                    "bodyHtml":{"type":"string","description":"HTML replacement body (sanitized to safe text HTML)"}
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

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl Tool for EmailTool {
    fn spec(&self) -> ToolSpec {
        self.kind.spec()
    }

    fn capability(&self) -> Capability {
        self.kind.capability()
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<Value> {
        handlers::dispatch(self.kind, args, ctx).await
    }
}

/// Registry that enforces capability checks before any tool executes.
#[derive(Debug, Clone)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
    policy: Arc<PolicyEngine>,
    metrics: Arc<dyn Metrics>,
    skill_write_lock: Arc<Mutex<()>>,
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
            skill_write_lock: Arc::new(Mutex::new(())),
        }
    }

    pub fn specs(&self) -> Vec<ToolSpec> {
        let mut specs: Vec<ToolSpec> = self.tools.values().map(|t| t.spec()).collect();
        specs.sort_by(|a, b| a.name.cmp(&b.name));
        specs
    }

    /// Return only the tool specs that `caller` is permitted to invoke under
    /// `settings`, matching least-privilege scoping across Chat/MCP/Inbound.
    pub fn specs_for(&self, caller: &Caller, settings: &EmailAutomationSettings) -> Vec<ToolSpec> {
        let mut specs: Vec<ToolSpec> = self
            .tools
            .values()
            .filter(|t| self.policy.check(t.capability(), caller, settings).is_ok())
            .map(|t| t.spec())
            .collect();
        specs.sort_by(|a, b| a.name.cmp(&b.name));
        specs
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    pub async fn execute(&self, name: &str, args: Value, ctx: &ToolContext) -> Result<Value> {
        let Some(tool) = self.tools.get(name) else {
            self.record_outcome(name, "unknown_tool", &ctx.caller).await;
            return Err(Error::tool(name, "unknown tool"));
        };
        if let Err(err) = self
            .policy
            .check(tool.capability(), &ctx.caller, &ctx.settings)
        {
            self.record_outcome(name, "policy_denied", &ctx.caller)
                .await;
            return Err(err);
        }
        if let Err(err) = validation::validate_args(&tool.spec().parameters, &args) {
            self.record_outcome(name, "invalid_args", &ctx.caller).await;
            return Err(err);
        }

        let _skill_guard = if name == "save_skill" {
            Some(self.skill_write_lock.lock().await)
        } else {
            None
        };
        let outcome = tool.call(args, ctx).await;
        let outcome_label = match &outcome {
            Ok(value) if value.get("error").is_some() => "error_result",
            Ok(_) => "ok",
            Err(_) => "failed",
        };
        self.record_outcome(name, outcome_label, &ctx.caller).await;
        outcome.map_err(|err| match err {
            e @ (Error::InvalidArgument(_)
            | Error::PolicyDenied { .. }
            | Error::RateLimited(_)
            | Error::MailAmbiguous(_)) => e,
            other => Error::tool(name, redact(&other.to_string())),
        })
    }

    async fn record_outcome(&self, name: &str, outcome: &str, caller: &Caller) {
        self.metrics.counter("tool.call", 1).await;
        self.metrics
            .decision(Decision {
                stage: "tool".into(),
                outcome: outcome.into(),
                reason: name.to_string(),
                mailbox_id: Some(caller.to_string()),
            })
            .await;
    }
}
