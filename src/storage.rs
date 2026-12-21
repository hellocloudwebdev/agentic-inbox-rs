//! Storage abstractions and an in-memory implementation.
//!
//! The original hard-wired mailbox data to Durable Object SQLite and metadata
//! to Neon. Here the pipeline only knows these traits, so it can run against
//! any backend — the bundled [`InMemoryStore`] makes tests deterministic and
//! lets the demo run with zero infrastructure.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::RwLock;
use uuid::Uuid;

use crate::{
    config::LlmConfig,
    error::{Error, Result},
    secrets::SecretString,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Email {
    pub id: String,
    pub mailbox_id: String,
    pub folder: String,
    pub subject: String,
    pub sender: String,
    pub recipient: String,
    pub date: String,
    pub body_html: String,
    pub thread_id: String,
    pub in_reply_to: Option<String>,
    pub references: Vec<String>,
    pub message_id: Option<String>,
    pub read: bool,
}

/// Non-secret mailbox metadata used by the `list_mailboxes` tool and the
/// notification scheduler. The original read this from Neon; here a store can
/// expose whichever mailboxes it knows about.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MailboxSummary {
    pub id: String,
    pub email: String,
    pub name: String,
}

impl MailboxSummary {
    pub fn new(email: impl Into<String>) -> Self {
        let email = email.into().trim().to_ascii_lowercase();
        Self {
            id: email.clone(),
            email,
            name: String::new(),
        }
    }

    /// The display name falls back to the mailbox address, matching upstream.
    pub fn display_name(&self) -> String {
        if self.name.trim().is_empty() {
            self.id.clone()
        } else {
            self.name.clone()
        }
    }
}

impl Email {
    pub fn new(
        mailbox_id: impl Into<String>,
        subject: impl Into<String>,
        body_html: impl Into<String>,
    ) -> Self {
        let id = Uuid::new_v4().to_string();
        Self {
            id: id.clone(),
            mailbox_id: mailbox_id.into(),
            folder: "inbox".into(),
            subject: subject.into(),
            sender: String::new(),
            recipient: String::new(),
            date: now_rfc3339(),
            body_html: body_html.into(),
            thread_id: id,
            in_reply_to: None,
            references: Vec::new(),
            message_id: None,
            read: false,
        }
    }
}

/// Small UTC timestamp helper returning RFC3339-like seconds. We avoid pulling
/// a date crate into the core crate; deployments can supply their own clock.
pub fn now_rfc3339() -> String {
    unix_to_rfc3339(crate::clock::now_unix_secs())
}

/// Format a Unix timestamp as `YYYY-MM-DDTHH:MM:SSZ`.
pub fn unix_to_rfc3339(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// Parse RFC 3339 timestamps with explicit `Z` or `±HH:MM` UTC offsets and
/// optional fractional seconds. Rejects invalid calendar dates, leap-second
/// overflow, and missing/malformed timezone suffixes.
pub fn parse_rfc3339_secs(value: &str) -> Option<i64> {
    let value = value.trim();
    if value.len() < 20 || !value.is_ascii() {
        return None;
    }
    let bytes = value.as_bytes();
    if bytes[4] != b'-'
        || bytes[7] != b'-'
        || (bytes[10] != b'T' && bytes[10] != b't')
        || bytes[13] != b':'
        || bytes[16] != b':'
    {
        return None;
    }
    let year: i64 = value.get(0..4)?.parse().ok()?;
    let month: i64 = value.get(5..7)?.parse().ok()?;
    let day: i64 = value.get(8..10)?.parse().ok()?;
    let hour: i64 = value.get(11..13)?.parse().ok()?;
    let minute: i64 = value.get(14..16)?.parse().ok()?;
    let second: i64 = value.get(17..19)?.parse().ok()?;
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 59
    {
        return None;
    }
    let days = days_from_civil(year, month, day);
    if civil_from_days(days) != (year, month, day) {
        return None;
    }
    let mut tz = &value[19..];
    if let Some(rest) = tz.strip_prefix('.') {
        let digits_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits_len == 0 {
            return None;
        }
        tz = &rest[digits_len..];
    }
    let offset_secs: i64 = if tz.eq_ignore_ascii_case("z") {
        0
    } else if tz.len() == 6 && (tz.starts_with('+') || tz.starts_with('-')) {
        let tz_bytes = tz.as_bytes();
        if tz_bytes[3] != b':' {
            return None;
        }
        let off_h: i64 = tz.get(1..3)?.parse().ok()?;
        let off_m: i64 = tz.get(4..6)?.parse().ok()?;
        if off_h > 23 || off_m > 59 {
            return None;
        }
        let sign = if tz_bytes[0] == b'-' { -1 } else { 1 };
        sign * (off_h * 3600 + off_m * 60)
    } else {
        return None;
    };
    Some(days * 86_400 + hour * 3600 + minute * 60 + second - offset_secs)
}

/// Howard Hinnant's civil-from-days algorithm (UTC, no date dependency).
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    (y + if m <= 2 { 1 } else { 0 }, m, d)
}

/// Inverse of [`civil_from_days`].
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = month + if month > 2 { -3 } else { 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[derive(Debug, Default, Clone)]
pub struct EmailPatch {
    pub subject: Option<String>,
    pub body_html: Option<String>,
    pub recipient: Option<String>,
    pub read: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationMessage {
    pub id: String,
    pub role: String,
    /// Plain text content, used for chat context and persistence.
    pub text: String,
    /// Tool calls made in this turn, if any.
    #[serde(default)]
    pub tool_calls: Vec<String>,
}

impl ConversationMessage {
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            role: "user".into(),
            text: text.into(),
            tool_calls: Vec::new(),
        }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            role: "assistant".into(),
            text: text.into(),
            tool_calls: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentSkill {
    pub id: String,
    pub name: String,
    pub description: String,
    pub instructions: String,
    pub enabled: bool,
    pub mode: String,
    pub resources: Vec<SkillResource>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillResource {
    pub path: String,
    pub content: String,
    pub media_type: Option<String>,
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
pub trait SettingsStore: Send + Sync + std::fmt::Debug {
    async fn llm_config(&self) -> Result<LlmConfig>;
    async fn set_llm_config(&self, config: &LlmConfig) -> Result<()>;
    async fn get_setting(&self, key: &str) -> Result<Option<Value>>;
    async fn set_setting(&self, key: &str, value: &Value) -> Result<()>;
    async fn mailbox_settings(&self, mailbox_id: &str) -> Result<Option<Value>>;
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
pub trait MailboxStore: Send + Sync + std::fmt::Debug {
    async fn list_emails(
        &self,
        mailbox_id: &str,
        folder: &str,
        limit: usize,
        page: usize,
    ) -> Result<Vec<Email>>;
    async fn search_emails(
        &self,
        mailbox_id: &str,
        query: &str,
        folder: Option<&str>,
    ) -> Result<Vec<Email>>;
    async fn count_emails(&self, mailbox_id: &str, folder: &str) -> Result<usize>;
    async fn get_email(&self, mailbox_id: &str, email_id: &str) -> Result<Option<Email>>;
    async fn get_thread(&self, mailbox_id: &str, thread_id: &str) -> Result<Vec<Email>>;
    async fn create_email(&self, mailbox_id: &str, email: Email) -> Result<()>;
    async fn update_email(
        &self,
        mailbox_id: &str,
        email_id: &str,
        patch: EmailPatch,
    ) -> Result<Option<Email>>;
    async fn move_email(&self, mailbox_id: &str, email_id: &str, folder: &str) -> Result<bool>;
    async fn delete_email(&self, mailbox_id: &str, email_id: &str) -> Result<Option<Email>>;
    /// List mailboxes this store can route. Implementations that only expose a
    /// single tenant can leave the default empty list and the tool will fall
    /// back to the caller's mailbox.
    async fn list_mailboxes(&self) -> Result<Vec<MailboxSummary>> {
        Ok(Vec::new())
    }
    async fn check_send_rate_limit(&self, mailbox_id: &str) -> Result<Option<String>>;
    async fn check_llm_rate_limit(&self, mailbox_id: &str) -> Result<Option<String>>;
    /// Idempotency guard for the inbound workflow. Returns `false` if this
    /// email was already claimed/processed (a retry after a partial failure).
    async fn mark_inbound_processed(
        &self,
        mailbox_id: &str,
        email_id: &str,
        outcome: &str,
    ) -> Result<bool>;
    /// Release a prior inbound claim after a transient failure or missing email
    /// so a retried webhook can run again.
    async fn release_inbound_claim(&self, _mailbox_id: &str, _email_id: &str) -> Result<()> {
        Ok(())
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
pub trait ConversationStore: Send + Sync + std::fmt::Debug {
    async fn messages(&self, conversation_id: &str) -> Result<Vec<ConversationMessage>>;
    async fn append(&self, conversation_id: &str, messages: Vec<ConversationMessage>)
        -> Result<()>;
    /// Atomically replace a conversation transcript. Default implementation
    /// clears then appends; real stores should override with a transaction.
    async fn replace(
        &self,
        conversation_id: &str,
        messages: Vec<ConversationMessage>,
    ) -> Result<()> {
        self.clear(conversation_id).await?;
        self.append(conversation_id, messages).await
    }
    async fn clear(&self, conversation_id: &str) -> Result<()>;
}

/// Low-volume LLM budget used by the demo and tests. Production deployments
/// should implement this trait against their own rate-limit service.
const LLM_LIMIT_PER_HOUR: usize = 200;

fn norm_mailbox(id: &str) -> String {
    id.trim().to_ascii_lowercase()
}

fn compare_dates(a: &str, b: &str) -> std::cmp::Ordering {
    match (parse_rfc3339_secs(a), parse_rfc3339_secs(b)) {
        (Some(sa), Some(sb)) => sa.cmp(&sb),
        _ => a.cmp(b),
    }
}

#[derive(Debug, Default)]
struct MemoryState {
    llm_config: Option<LlmConfig>,
    settings: HashMap<String, Value>,
    mailbox_settings: HashMap<String, Value>,
    mailboxes: HashMap<String, MailboxSummary>,
    emails: HashMap<String, HashMap<String, Email>>,
    processed_inbound: HashSet<(String, String)>,
    conversations: HashMap<String, Vec<ConversationMessage>>,
    llm_events: HashMap<String, Vec<crate::clock::Instant>>,
}

/// Single store implementing every trait, guarded by an async RW lock.
#[derive(Debug, Clone, Default)]
pub struct InMemoryStore {
    state: Arc<RwLock<MemoryState>>,
}

impl InMemoryStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_default_config(key: SecretString) -> Self {
        let store = Self::default();
        let config = LlmConfig::with_builtin_defaults(key);
        // Set synchronously through the blocking lock guard.
        store
            .state
            .try_write()
            .expect("fresh store is uncontended")
            .llm_config = Some(config);
        store
    }

    pub async fn seed_email(&self, email: Email) {
        let mut state = self.state.write().await;
        state
            .emails
            .entry(norm_mailbox(&email.mailbox_id))
            .or_default()
            .insert(email.id.clone(), email);
    }

    pub async fn seed_mailbox_settings(&self, mailbox_id: &str, value: Value) {
        self.state
            .write()
            .await
            .mailbox_settings
            .insert(norm_mailbox(mailbox_id), value);
    }

    pub async fn seed_mailbox(&self, mailbox: MailboxSummary) {
        self.state
            .write()
            .await
            .mailboxes
            .insert(norm_mailbox(&mailbox.id), mailbox);
    }

    pub async fn seed_setting(&self, key: &str, value: Value) {
        self.state
            .write()
            .await
            .settings
            .insert(key.to_string(), value);
    }

    fn prune(events: &mut Vec<crate::clock::Instant>) {
        // `Instant - Duration` can overflow if the process has been running for
        // less than an hour; elapsed() has no such pitfall.
        let window = std::time::Duration::from_secs(3600);
        events.retain(|t| t.elapsed() < window);
    }

    fn trim_conversation(history: &mut Vec<ConversationMessage>) {
        if history.len() > 120 {
            let overflow = history.len() - 120;
            history.drain(..overflow);
            // Keep trimming turn-atomic so an assistant/tool message is never
            // stranded without the user message that initiated its turn.
            if let Some(first_user) = history.iter().position(|m| m.role == "user") {
                if first_user > 0 {
                    history.drain(..first_user);
                }
            } else {
                history.clear();
            }
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl SettingsStore for InMemoryStore {
    async fn llm_config(&self) -> Result<LlmConfig> {
        let state = self.state.read().await;
        state
            .llm_config
            .clone()
            .ok_or_else(|| Error::config("no LLM config configured"))
    }

    async fn set_llm_config(&self, config: &LlmConfig) -> Result<()> {
        let mut state = self.state.write().await;
        state.llm_config = Some(config.clone());
        Ok(())
    }

    async fn get_setting(&self, key: &str) -> Result<Option<Value>> {
        Ok(self.state.read().await.settings.get(key).cloned())
    }

    async fn set_setting(&self, key: &str, value: &Value) -> Result<()> {
        self.state
            .write()
            .await
            .settings
            .insert(key.to_string(), value.clone());
        Ok(())
    }

    async fn mailbox_settings(&self, mailbox_id: &str) -> Result<Option<Value>> {
        Ok(self
            .state
            .read()
            .await
            .mailbox_settings
            .get(&norm_mailbox(mailbox_id))
            .cloned())
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl MailboxStore for InMemoryStore {
    async fn list_emails(
        &self,
        mailbox_id: &str,
        folder: &str,
        limit: usize,
        page: usize,
    ) -> Result<Vec<Email>> {
        let state = self.state.read().await;
        let mut items: Vec<Email> = state
            .emails
            .get(&norm_mailbox(mailbox_id))
            .map(|m| m.values().filter(|e| e.folder == folder).cloned().collect())
            .unwrap_or_default();
        items.sort_by(|a, b| compare_dates(&b.date, &a.date));
        let start = page.saturating_sub(1).saturating_mul(limit);
        Ok(items.into_iter().skip(start).take(limit).collect())
    }

    async fn search_emails(
        &self,
        mailbox_id: &str,
        query: &str,
        folder: Option<&str>,
    ) -> Result<Vec<Email>> {
        let state = self.state.read().await;
        let needle = query.to_lowercase();
        let mut items: Vec<Email> = state
            .emails
            .get(&norm_mailbox(mailbox_id))
            .map(|m| {
                m.values()
                    .filter(|e| folder.is_none_or(|f| e.folder == f))
                    .filter(|e| {
                        let body_text = crate::pipeline::strip_html_to_text(&e.body_html);
                        e.subject.to_lowercase().contains(&needle)
                            || body_text.to_lowercase().contains(&needle)
                            || e.sender.to_lowercase().contains(&needle)
                            || e.recipient.to_lowercase().contains(&needle)
                    })
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        items.sort_by(|a, b| compare_dates(&b.date, &a.date));
        Ok(items)
    }

    async fn count_emails(&self, mailbox_id: &str, folder: &str) -> Result<usize> {
        Ok(self
            .state
            .read()
            .await
            .emails
            .get(&norm_mailbox(mailbox_id))
            .map(|m| m.values().filter(|e| e.folder == folder).count())
            .unwrap_or(0))
    }

    async fn get_email(&self, mailbox_id: &str, email_id: &str) -> Result<Option<Email>> {
        Ok(self
            .state
            .read()
            .await
            .emails
            .get(&norm_mailbox(mailbox_id))
            .and_then(|m| m.get(email_id))
            .cloned())
    }

    async fn get_thread(&self, mailbox_id: &str, thread_id: &str) -> Result<Vec<Email>> {
        let mut items: Vec<Email> = self
            .state
            .read()
            .await
            .emails
            .get(&norm_mailbox(mailbox_id))
            .map(|m| {
                m.values()
                    .filter(|e| e.thread_id == thread_id)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        items.sort_by(|a, b| compare_dates(&a.date, &b.date));
        Ok(items)
    }

    async fn create_email(&self, mailbox_id: &str, email: Email) -> Result<()> {
        let mut state = self.state.write().await;
        state
            .emails
            .entry(norm_mailbox(mailbox_id))
            .or_default()
            .insert(email.id.clone(), email);
        Ok(())
    }

    async fn update_email(
        &self,
        mailbox_id: &str,
        email_id: &str,
        patch: EmailPatch,
    ) -> Result<Option<Email>> {
        let mut state = self.state.write().await;
        let Some(email) = state
            .emails
            .get_mut(&norm_mailbox(mailbox_id))
            .and_then(|m| m.get_mut(email_id))
        else {
            return Ok(None);
        };
        if let Some(v) = patch.subject {
            email.subject = v;
        }
        if let Some(v) = patch.body_html {
            email.body_html = v;
        }
        if let Some(v) = patch.recipient {
            email.recipient = v;
        }
        if let Some(v) = patch.read {
            email.read = v;
        }
        Ok(Some(email.clone()))
    }

    async fn move_email(&self, mailbox_id: &str, email_id: &str, folder: &str) -> Result<bool> {
        let mut state = self.state.write().await;
        match state
            .emails
            .get_mut(&norm_mailbox(mailbox_id))
            .and_then(|m| m.get_mut(email_id))
        {
            Some(email) => {
                email.folder = folder.to_string();
                Ok(true)
            }
            None => Ok(false),
        }
    }

    async fn delete_email(&self, mailbox_id: &str, email_id: &str) -> Result<Option<Email>> {
        let mut state = self.state.write().await;
        Ok(state
            .emails
            .get_mut(&norm_mailbox(mailbox_id))
            .and_then(|m| m.remove(email_id)))
    }

    async fn list_mailboxes(&self) -> Result<Vec<MailboxSummary>> {
        let state = self.state.read().await;
        let mut ids: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        ids.extend(state.mailboxes.keys().cloned());
        ids.extend(state.emails.keys().cloned());
        ids.extend(state.mailbox_settings.keys().cloned());
        let mut items: Vec<MailboxSummary> = ids
            .into_iter()
            .map(|id| {
                state
                    .mailboxes
                    .get(&id)
                    .cloned()
                    .unwrap_or_else(|| MailboxSummary::new(&id))
            })
            .collect();
        items.sort_by(|a, b| a.email.cmp(&b.email));
        Ok(items)
    }

    async fn check_send_rate_limit(&self, _mailbox_id: &str) -> Result<Option<String>> {
        // Compatibility hook for the original `checkSendRateLimit` call sites.
        // Agentic Inbox no longer imposes application-level hourly/daily send
        // quotas; provider-side sending policies still apply.
        Ok(None)
    }

    async fn check_llm_rate_limit(&self, mailbox_id: &str) -> Result<Option<String>> {
        let mut state = self.state.write().await;
        let events = state
            .llm_events
            .entry(norm_mailbox(mailbox_id))
            .or_default();
        Self::prune(events);
        if events.len() >= LLM_LIMIT_PER_HOUR {
            return Ok(Some(format!(
                "LLM rate limit reached ({LLM_LIMIT_PER_HOUR}/hour)"
            )));
        }
        events.push(crate::clock::Instant::now());
        Ok(None)
    }

    async fn mark_inbound_processed(
        &self,
        mailbox_id: &str,
        email_id: &str,
        _outcome: &str,
    ) -> Result<bool> {
        let mut state = self.state.write().await;
        Ok(state
            .processed_inbound
            .insert((norm_mailbox(mailbox_id), email_id.to_string())))
    }

    async fn release_inbound_claim(&self, mailbox_id: &str, email_id: &str) -> Result<()> {
        let mut state = self.state.write().await;
        state
            .processed_inbound
            .remove(&(norm_mailbox(mailbox_id), email_id.to_string()));
        Ok(())
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl ConversationStore for InMemoryStore {
    async fn messages(&self, conversation_id: &str) -> Result<Vec<ConversationMessage>> {
        Ok(self
            .state
            .read()
            .await
            .conversations
            .get(conversation_id)
            .cloned()
            .unwrap_or_default())
    }

    async fn append(
        &self,
        conversation_id: &str,
        messages: Vec<ConversationMessage>,
    ) -> Result<()> {
        let mut state = self.state.write().await;
        let history = state
            .conversations
            .entry(conversation_id.to_string())
            .or_default();
        history.extend(messages);
        // Bound transcript growth like the original DO's 120-message cap.
        Self::trim_conversation(history);
        Ok(())
    }

    async fn replace(
        &self,
        conversation_id: &str,
        mut messages: Vec<ConversationMessage>,
    ) -> Result<()> {
        Self::trim_conversation(&mut messages);
        let mut state = self.state.write().await;
        state
            .conversations
            .insert(conversation_id.to_string(), messages);
        Ok(())
    }

    async fn clear(&self, conversation_id: &str) -> Result<()> {
        self.state
            .write()
            .await
            .conversations
            .remove(conversation_id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn in_memory_store_supports_basic_mailbox_ops() {
        let store = InMemoryStore::new();
        let mut email = Email::new("a@example.com", "Subject", "<p>hello</p>");
        email.sender = "b@example.com".into();
        email.thread_id = "thread-1".into();
        store.seed_email(email.clone()).await;

        assert_eq!(
            store
                .list_emails("a@example.com", "inbox", 10, 1)
                .await
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            store
                .search_emails("a@example.com", "hello", None)
                .await
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            store
                .get_thread("a@example.com", "thread-1")
                .await
                .unwrap()
                .len(),
            1
        );

        assert!(store
            .move_email("a@example.com", &email.id, "archive")
            .await
            .unwrap());
        assert_eq!(
            store
                .list_emails("a@example.com", "inbox", 10, 1)
                .await
                .unwrap()
                .len(),
            0
        );
        assert_eq!(
            store
                .list_emails("a@example.com", "archive", 10, 1)
                .await
                .unwrap()
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn inbound_marking_is_idempotent() {
        let store = InMemoryStore::new();
        assert!(store
            .mark_inbound_processed("a", "id", "draft")
            .await
            .unwrap());
        assert!(!store
            .mark_inbound_processed("a", "id", "draft")
            .await
            .unwrap());
    }

    #[test]
    fn rfc3339_round_trips_and_rejects_garbage() {
        for timestamp in [
            "1970-01-01T00:00:00Z",
            "2024-02-29T23:59:59Z",
            "2026-01-15T09:05:00Z",
            "1999-12-31T00:00:00Z",
        ] {
            let secs = parse_rfc3339_secs(timestamp).unwrap();
            assert_eq!(unix_to_rfc3339(secs), timestamp);
        }
        assert!(parse_rfc3339_secs("not a date").is_none());
        assert!(parse_rfc3339_secs("2026-13-15T09:05:00Z").is_none());
        assert!(parse_rfc3339_secs("2026-01-15 09:05:00Z").is_none());
        assert!(parse_rfc3339_secs("2026-02-31T00:00:00Z").is_none());
        assert!(parse_rfc3339_secs("2026-01-15T09:05:00").is_none());
        assert!(parse_rfc3339_secs("2026-01-15T09:05:00X").is_none());
        assert_eq!(
            parse_rfc3339_secs("2026-01-15T14:35:00+05:30"),
            parse_rfc3339_secs("2026-01-15T09:05:00Z")
        );
    }

    #[tokio::test]
    async fn list_mailboxes_merges_seeded_names_emails_and_settings() {
        let store = InMemoryStore::new();
        store
            .seed_mailbox(MailboxSummary {
                id: "team@example.com".into(),
                email: "team@example.com".into(),
                name: "Team".into(),
            })
            .await;
        store
            .seed_mailbox_settings("b@example.com", serde_json::json!({}))
            .await;
        let mut email = Email::new("c@example.com", "Hi", "<p>x</p>");
        email.id = "e1".into();
        store.seed_email(email).await;

        let mailboxes = store.list_mailboxes().await.unwrap();
        assert_eq!(mailboxes.len(), 3);
        assert!(mailboxes
            .iter()
            .any(|m| m.id == "team@example.com" && m.name == "Team"));
        assert!(mailboxes.iter().any(|m| m.email == "b@example.com"));
        assert!(mailboxes.iter().any(|m| m.email == "c@example.com"));
    }
}
