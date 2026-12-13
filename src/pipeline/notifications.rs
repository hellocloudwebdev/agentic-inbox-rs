//! Portable email notifications: alerts, retry queue, digests and follow-ups.
//!
//! Ported from `workers/lib/email-notifications.ts`. The original persisted its
//! queue in Neon and delivered through Zoho SMTP on a Cloudflare cron trigger.
//! This module keeps the behaviour but moves every side effect behind a trait:
//! state is a JSON value in any [`SettingsStore`], delivery is a
//! [`NotificationSender`], and the scheduler accepts a Unix timestamp so it is
//! deterministic in tests. A host can wire SMTP, a queue, or a Worker cron.

use std::{
    collections::VecDeque,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::RwLock;

use crate::{
    error::{Error, Result},
    observability::{Decision, Metrics},
    pipeline::{strip_html_to_text, EmailIntelligence, EmailPriority},
    storage::{parse_rfc3339_secs, unix_to_rfc3339, Email, MailboxStore, SettingsStore},
};

const STATE_PREFIX: &str = "email-notifications:";
pub const DEFAULT_DIGEST_TIME: &str = "09:00";
/// The original's default timezone is Asia/Kolkata. A portable engine cannot
/// carry an IANA database, so the bundled schedule uses an explicit fixed
/// offset and keeps the timezone name for display.
pub const DEFAULT_UTC_OFFSET_MINUTES: i32 = 330;
const MAX_PENDING: usize = 100;
const MAX_SENT_IDS: usize = 500;
const MAX_REMINDER_IDS: usize = 500;
const DIGEST_WINDOW_MINUTES: u16 = 15;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum NotificationKind {
    NewEmail,
    SentThreadReply,
    Digest,
}

impl NotificationKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NewEmail => "new-email",
            Self::SentThreadReply => "sent-thread-reply",
            Self::Digest => "digest",
        }
    }
}

/// Preferences stored under `mailboxSettings.notifications`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct NotificationSettings {
    pub recipient_email: String,
    pub notify_on_new_email: bool,
    pub notify_on_sent_thread_reply: bool,
    pub daily_digest_enabled: bool,
    pub daily_digest_time: String,
    pub timezone: String,
    /// Fixed offset used by the portable scheduler. `timezone` is informational.
    pub utc_offset_minutes: i32,
    pub follow_up_reminders_enabled: bool,
    pub follow_up_after_days: u32,
    pub ai_briefings_enabled: bool,
}

impl Default for NotificationSettings {
    fn default() -> Self {
        Self {
            recipient_email: String::new(),
            // Upstream treats a missing switch as enabled (`!== false`).
            notify_on_new_email: true,
            notify_on_sent_thread_reply: true,
            daily_digest_enabled: false,
            daily_digest_time: DEFAULT_DIGEST_TIME.into(),
            timezone: "Asia/Kolkata".into(),
            utc_offset_minutes: DEFAULT_UTC_OFFSET_MINUTES,
            follow_up_reminders_enabled: false,
            follow_up_after_days: 3,
            ai_briefings_enabled: true,
        }
    }
}

impl NotificationSettings {
    pub fn from_mailbox_settings(value: Option<&Value>) -> Self {
        value
            .and_then(|value| value.get("notifications"))
            .and_then(|value| serde_json::from_value(value.clone()).ok())
            .unwrap_or_default()
    }

    pub fn normalized_recipient(&self) -> Option<String> {
        let recipient = self.recipient_email.trim().to_ascii_lowercase();
        is_valid_email(&recipient).then_some(recipient)
    }

    pub fn follow_up_days(&self) -> u32 {
        self.follow_up_after_days.clamp(1, 30)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingNotification {
    pub id: String,
    pub recipient: String,
    pub subject: String,
    pub text: String,
    pub queued_at: String,
    pub kind: NotificationKind,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NotificationState {
    pub pending: Vec<PendingNotification>,
    pub sent_ids: Vec<String>,
    pub last_digest_date: Option<String>,
    pub last_digest_at: Option<String>,
    pub reminded_sent_ids: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct IncomingEmailNotification {
    pub mailbox_id: String,
    pub event_id: String,
    pub sender: String,
    pub subject: String,
    pub body: String,
    pub date: String,
    pub thread_id: String,
    pub is_reply_to_sent_email: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotificationMessage {
    pub to: String,
    pub from: String,
    pub subject: String,
    pub text: String,
}

/// Delivery result. `Ambiguous` means the transport cannot prove whether the
/// message was accepted; it is suppressed from retries to avoid duplicates,
/// exactly like the original's `SmtpDeliveryError` handling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeliveryOutcome {
    Sent,
    Ambiguous,
    Failed(String),
}

#[async_trait]
pub trait NotificationSender: Send + Sync + std::fmt::Debug {
    async fn send(&self, message: &NotificationMessage) -> DeliveryOutcome;
}

/// Deterministic sender for tests and the demo. By default every message is
/// accepted; `fail_next` and `ambiguous_next` script transport failures.
#[derive(Debug, Default)]
pub struct RecordingNotificationSender {
    sent: RwLock<Vec<NotificationMessage>>,
    attempts: RwLock<Vec<NotificationMessage>>,
    outcomes: RwLock<VecDeque<DeliveryOutcome>>,
}

impl RecordingNotificationSender {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn sent(&self) -> Vec<NotificationMessage> {
        self.sent.read().await.clone()
    }

    pub async fn attempts(&self) -> Vec<NotificationMessage> {
        self.attempts.read().await.clone()
    }

    pub async fn fail_next(&self, reason: impl Into<String>) {
        self.outcomes
            .write()
            .await
            .push_back(DeliveryOutcome::Failed(reason.into()));
    }

    pub async fn ambiguous_next(&self) {
        self.outcomes
            .write()
            .await
            .push_back(DeliveryOutcome::Ambiguous);
    }
}

#[async_trait]
impl NotificationSender for RecordingNotificationSender {
    async fn send(&self, message: &NotificationMessage) -> DeliveryOutcome {
        self.attempts.write().await.push(message.clone());
        let outcome = self
            .outcomes
            .write()
            .await
            .pop_front()
            .unwrap_or(DeliveryOutcome::Sent);
        if outcome == DeliveryOutcome::Sent {
            self.sent.write().await.push(message.clone());
        }
        outcome
    }
}

#[derive(Debug, Clone)]
pub struct NotificationConfig {
    pub from_address: String,
    /// Used when a mailbox has no `recipientEmail` configured, mirroring the
    /// original `CLERK_ALLOWED_EMAIL` fallback.
    pub default_recipient: Option<String>,
}

impl Default for NotificationConfig {
    fn default() -> Self {
        Self {
            from_address: "notifications@localhost".into(),
            default_recipient: None,
        }
    }
}

/// A host-provided local clock value. The scheduler computes this from a Unix
/// timestamp plus the mailbox's fixed UTC offset, so no timezone database is
/// required.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalNow {
    pub date: String,
    pub minutes_of_day: u16,
    pub epoch_secs: i64,
}

impl LocalNow {
    pub fn from_unix_secs(epoch_secs: i64, utc_offset_minutes: i32) -> Self {
        let local_secs = epoch_secs + i64::from(utc_offset_minutes) * 60;
        let timestamp = unix_to_rfc3339(local_secs);
        let minutes_of_day = (local_secs.rem_euclid(86_400) / 60) as u16;
        Self {
            date: timestamp[..10].to_string(),
            minutes_of_day,
            epoch_secs,
        }
    }

    pub fn now_utc() -> Self {
        let epoch_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        Self::from_unix_secs(epoch_secs, 0)
    }
}

#[derive(Debug, Clone)]
pub struct NotificationEngine {
    mailbox: Arc<dyn MailboxStore>,
    settings_store: Arc<dyn SettingsStore>,
    sender: Arc<dyn NotificationSender>,
    metrics: Arc<dyn Metrics>,
    intelligence: Option<Arc<EmailIntelligence>>,
    config: NotificationConfig,
}

impl NotificationEngine {
    pub fn new(
        mailbox: Arc<dyn MailboxStore>,
        settings_store: Arc<dyn SettingsStore>,
        sender: Arc<dyn NotificationSender>,
        metrics: Arc<dyn Metrics>,
        intelligence: Option<Arc<EmailIntelligence>>,
        config: NotificationConfig,
    ) -> Self {
        Self {
            mailbox,
            settings_store,
            sender,
            metrics,
            intelligence,
            config,
        }
    }

    async fn settings_for(&self, mailbox_id: &str) -> Result<NotificationSettings> {
        Ok(NotificationSettings::from_mailbox_settings(
            self.settings_store
                .mailbox_settings(mailbox_id)
                .await?
                .as_ref(),
        ))
    }

    fn recipient(&self, settings: &NotificationSettings) -> Option<String> {
        settings.normalized_recipient().or_else(|| {
            let fallback = self
                .config
                .default_recipient
                .as_deref()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            is_valid_email(&fallback).then_some(fallback)
        })
    }

    /// Notify the mailbox owner about one incoming email. Returns the queued
    /// notification ID, or `None` when notifications are disabled, the
    /// recipient is invalid, or the event was already delivered.
    pub async fn notify_incoming_email(
        &self,
        input: &IncomingEmailNotification,
    ) -> Result<Option<String>> {
        let settings = self.settings_for(&input.mailbox_id).await?;
        let enabled = if input.is_reply_to_sent_email {
            settings.notify_on_sent_thread_reply
        } else {
            settings.notify_on_new_email
        };
        let Some(recipient) = self.recipient(&settings) else {
            self.record(
                &input.mailbox_id,
                "skipped",
                "no valid notification recipient",
            )
            .await;
            return Ok(None);
        };
        if !enabled {
            self.record(&input.mailbox_id, "skipped", "notification type disabled")
                .await;
            return Ok(None);
        }

        let kind = if input.is_reply_to_sent_email {
            NotificationKind::SentThreadReply
        } else {
            NotificationKind::NewEmail
        };
        let label = if input.is_reply_to_sent_email {
            "Reply to an email you sent"
        } else {
            "New email received"
        };

        let plain_body = clean_text(&input.body);
        let bounded_body: String = plain_body.chars().take(8_000).collect();
        let preview: String = plain_body.chars().take(500).collect();
        let briefing = if settings.ai_briefings_enabled {
            match &self.intelligence {
                Some(intelligence) => Some(
                    intelligence
                        .briefing(&input.sender, &input.subject, &bounded_body)
                        .await,
                ),
                None => None,
            }
        } else {
            None
        };
        let priority_prefix = match briefing.as_ref().map(|briefing| briefing.priority) {
            Some(EmailPriority::Urgent) => "[URGENT] ",
            Some(EmailPriority::Important) => "[IMPORTANT] ",
            _ => "",
        };
        let subject = truncate_chars(
            &format!(
                "[Agentic Inbox] {priority_prefix}{label}: {}",
                if input.subject.trim().is_empty() {
                    "(no subject)"
                } else {
                    input.subject.trim()
                }
            ),
            240,
        );
        let text = [
            label.to_string(),
            format!("Mailbox: {}", input.mailbox_id),
            format!(
                "From: {}",
                if input.sender.trim().is_empty() {
                    "Unknown sender"
                } else {
                    input.sender.trim()
                }
            ),
            format!(
                "Subject: {}",
                if input.subject.trim().is_empty() {
                    "(no subject)"
                } else {
                    input.subject.trim()
                }
            ),
            format!("Date: {}", input.date),
            if input.thread_id.is_empty() {
                String::new()
            } else {
                format!("Thread: {}", input.thread_id)
            },
            briefing
                .as_ref()
                .map(|b| format!("Priority: {}", b.priority.as_str().to_ascii_uppercase()))
                .unwrap_or_default(),
            briefing
                .as_ref()
                .map(|b| format!("AI summary: {}", b.summary))
                .unwrap_or_default(),
            briefing
                .as_ref()
                .map(|b| format!("Suggested action: {}", b.action))
                .unwrap_or_default(),
            briefing
                .as_ref()
                .map(|b| format!("Deadline: {}", b.deadline))
                .unwrap_or_default(),
            String::new(),
            if preview.is_empty() {
                "No text preview available.".into()
            } else {
                format!("Preview: {preview}")
            },
            String::new(),
            "Open Agentic Inbox to read and manage the full conversation.".into(),
        ]
        .into_iter()
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n");

        let item = PendingNotification {
            id: format!("{}:{}", kind.as_str(), input.event_id),
            recipient,
            subject,
            text,
            queued_at: unix_to_rfc3339(
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs() as i64,
            ),
            kind,
        };
        if self.enqueue(&input.mailbox_id, item.clone()).await? {
            Ok(Some(item.id))
        } else {
            Ok(None)
        }
    }

    pub async fn notification_state(&self, mailbox_id: &str) -> Result<NotificationState> {
        self.read_state(mailbox_id).await
    }

    /// Retry every queued notification for a mailbox. Failed deliveries stay
    /// queued; successful and ambiguous deliveries are recorded as sent.
    pub async fn dispatch_pending(&self, mailbox_id: &str) -> Result<usize> {
        let mut state = self.read_state(mailbox_id).await?;
        if state.pending.is_empty() {
            return Ok(0);
        }
        let pending = std::mem::take(&mut state.pending);
        let mut still_pending = Vec::new();
        let mut delivered = 0usize;
        for item in pending {
            let message = NotificationMessage {
                to: item.recipient.clone(),
                from: self.config.from_address.clone(),
                subject: item.subject.clone(),
                text: item.text.clone(),
            };
            match self.sender.send(&message).await {
                DeliveryOutcome::Sent => {
                    delivered += 1;
                    state.sent_ids.push(item.id.clone());
                    self.metrics.counter("notifications.delivered", 1).await;
                    self.record(mailbox_id, "sent", &item.id).await;
                }
                DeliveryOutcome::Ambiguous => {
                    // The transport may have delivered it; retrying could send
                    // a duplicate. Suppress retry but keep an audit record.
                    delivered += 1;
                    state.sent_ids.push(item.id.clone());
                    self.metrics.counter("notifications.ambiguous", 1).await;
                    self.record(
                        mailbox_id,
                        "ambiguous",
                        "suppressing retry to avoid duplicates",
                    )
                    .await;
                }
                DeliveryOutcome::Failed(reason) => {
                    still_pending.push(item);
                    self.metrics.counter("notifications.failed", 1).await;
                    self.record(mailbox_id, "failed", &reason).await;
                }
            }
        }
        state.pending = still_pending;
        cap_tail(&mut state.sent_ids, MAX_SENT_IDS);
        self.write_state(mailbox_id, &state).await?;
        Ok(delivered)
    }

    /// Run the scheduled digest/follow-up pass for every known mailbox.
    /// `now_utc_secs` is a Unix timestamp; each mailbox's fixed offset converts
    /// it to local date/time.
    pub async fn run_scheduled(&self, now_utc_secs: i64) -> Result<()> {
        let mailboxes = self.mailbox.list_mailboxes().await?;
        for mailbox in mailboxes {
            if let Err(err) = self
                .process_mailbox_schedule(&mailbox.id, now_utc_secs)
                .await
            {
                self.record(
                    &mailbox.id,
                    "scheduler_error",
                    &crate::security::redact(&err.to_string()),
                )
                .await;
            }
        }
        Ok(())
    }

    async fn process_mailbox_schedule(&self, mailbox_id: &str, now_utc_secs: i64) -> Result<()> {
        // Retry queued alerts even when digests are disabled.
        self.dispatch_pending(mailbox_id).await?;

        let settings = self.settings_for(mailbox_id).await?;
        let Some(recipient) = self.recipient(&settings) else {
            return Ok(());
        };
        if !settings.daily_digest_enabled && !settings.follow_up_reminders_enabled {
            return Ok(());
        }
        let local = LocalNow::from_unix_secs(now_utc_secs, settings.utc_offset_minutes);
        if !is_digest_schedule_due(local.minutes_of_day, &settings.daily_digest_time) {
            return Ok(());
        }

        let mut state = self.read_state(mailbox_id).await?;
        if state.last_digest_date.as_deref() == Some(local.date.as_str()) {
            return Ok(());
        }

        let inbox = self
            .mailbox
            .list_emails(mailbox_id, "inbox", 100, 1)
            .await?;
        let sent = if settings.follow_up_reminders_enabled {
            self.mailbox.list_emails(mailbox_id, "sent", 100, 1).await?
        } else {
            Vec::new()
        };
        let previous_digest = state
            .last_digest_at
            .as_deref()
            .and_then(parse_rfc3339_secs)
            .unwrap_or(local.epoch_secs - 86_400);
        let new_emails: Vec<Email> = if settings.daily_digest_enabled {
            inbox
                .iter()
                .filter(|email| {
                    parse_rfc3339_secs(&email.date).is_some_and(|sent_at| sent_at > previous_digest)
                })
                .cloned()
                .collect()
        } else {
            Vec::new()
        };
        let follow_ups = if settings.follow_up_reminders_enabled {
            find_unanswered_sent_messages(
                &sent,
                &inbox,
                local.epoch_secs,
                settings.follow_up_days(),
                &state.reminded_sent_ids,
            )
        } else {
            Vec::new()
        };

        let mut sections: Vec<String> = Vec::new();
        if settings.daily_digest_enabled {
            sections.push(format!(
                "Inbox activity: {} new email(s) since the previous digest.",
                new_emails.len()
            ));
            if !new_emails.is_empty() {
                sections.push(format_email_list(&new_emails, 25));
            }
        }
        if !follow_ups.is_empty() {
            sections.push(format!(
                "Follow-up needed: {} sent email(s) have not received a reply after {} day(s).",
                follow_ups.len(),
                settings.follow_up_days()
            ));
            sections.push(format_email_list(&follow_ups, 25));
        }

        let has_content = !new_emails.is_empty() || !follow_ups.is_empty();
        if has_content {
            let subject = if !follow_ups.is_empty() && !new_emails.is_empty() {
                format!(
                    "[Agentic Inbox] Daily digest: {} new · {} follow-ups",
                    new_emails.len(),
                    follow_ups.len()
                )
            } else if !follow_ups.is_empty() {
                format!(
                    "[Agentic Inbox] {} email follow-up reminder(s)",
                    follow_ups.len()
                )
            } else {
                format!(
                    "[Agentic Inbox] Daily digest: {} new email(s)",
                    new_emails.len()
                )
            };
            let text = [
                format!(
                    "Agentic Inbox summary for {} ({})",
                    local.date,
                    if settings.timezone.trim().is_empty() {
                        "UTC"
                    } else {
                        settings.timezone.trim()
                    }
                ),
                String::new(),
            ]
            .into_iter()
            .chain(sections)
            .chain([
                String::new(),
                "This is your scheduled mailbox summary.".into(),
            ])
            .collect::<Vec<_>>()
            .join("\n\n");
            let item = PendingNotification {
                id: format!("digest:{mailbox_id}:{}", local.date),
                recipient,
                subject,
                text,
                queued_at: unix_to_rfc3339(local.epoch_secs),
                kind: NotificationKind::Digest,
            };
            if self.enqueue(mailbox_id, item).await? {
                self.record(mailbox_id, "digest", "queued scheduled summary")
                    .await;
            }
        }

        // Read after enqueue so delivery bookkeeping is not overwritten. If
        // enqueueing fails, the date stays unmarked and the next tick retries.
        state = self.read_state(mailbox_id).await?;
        state.last_digest_date = Some(local.date);
        state.last_digest_at = Some(unix_to_rfc3339(local.epoch_secs));
        let mut reminded = state.reminded_sent_ids.clone();
        reminded.extend(follow_ups.iter().map(|email| email.id.clone()));
        cap_tail(&mut reminded, MAX_REMINDER_IDS);
        state.reminded_sent_ids = reminded;
        self.write_state(mailbox_id, &state).await?;
        Ok(())
    }

    async fn enqueue(&self, mailbox_id: &str, item: PendingNotification) -> Result<bool> {
        let mut state = self.read_state(mailbox_id).await?;
        if state.pending.iter().any(|queued| queued.id == item.id)
            || state.sent_ids.iter().any(|sent| sent == &item.id)
        {
            self.record(mailbox_id, "duplicate", &item.id).await;
            return Ok(false);
        }
        state.pending.push(item);
        cap_tail(&mut state.pending, MAX_PENDING);
        self.write_state(mailbox_id, &state).await?;
        self.dispatch_pending(mailbox_id).await?;
        Ok(true)
    }

    async fn read_state(&self, mailbox_id: &str) -> Result<NotificationState> {
        let key = format!("{STATE_PREFIX}{}", mailbox_id.to_ascii_lowercase());
        match self.settings_store.get_setting(&key).await? {
            Some(value) => Ok(serde_json::from_value(value).unwrap_or_default()),
            None => Ok(NotificationState::default()),
        }
    }

    async fn write_state(&self, mailbox_id: &str, state: &NotificationState) -> Result<()> {
        let key = format!("{STATE_PREFIX}{}", mailbox_id.to_ascii_lowercase());
        let value = serde_json::to_value(state).map_err(|err| Error::config(err.to_string()))?;
        self.settings_store.set_setting(&key, &value).await
    }

    async fn record(&self, mailbox_id: &str, outcome: &str, reason: &str) {
        self.metrics
            .decision(Decision {
                stage: "notifications".into(),
                outcome: outcome.into(),
                reason: reason.into(),
                mailbox_id: Some(mailbox_id.to_string()),
            })
            .await;
    }
}

/// The upstream cron runs every 15 minutes and accepts the following
/// quarter-hour window so small scheduler delays do not skip a digest.
pub fn is_digest_schedule_due(minutes_of_day: u16, digest_time: &str) -> bool {
    let Some((target_hour, target_minute)) = parse_time_of_day(digest_time) else {
        return false;
    };
    let current = i32::from(minutes_of_day.min(1_439));
    let target = i32::from(target_hour) * 60 + i32::from(target_minute);
    (current - target).rem_euclid(1_440) < i32::from(DIGEST_WINDOW_MINUTES)
}

fn parse_time_of_day(value: &str) -> Option<(u8, u8)> {
    let (hour, minute) = value.trim().split_once(':')?;
    let hour: u8 = hour.parse().ok()?;
    let minute: u8 = minute.parse().ok()?;
    (hour < 24 && minute < 60).then_some((hour, minute))
}

/// Determine whether an incoming email is a reply to something the mailbox
/// sent. Used by hosts to pick the `sent-thread-reply` notification label.
pub fn is_reply_to_sent_message(
    thread_id: &str,
    in_reply_to: Option<&str>,
    references: &[String],
    sent_messages: &[Email],
) -> bool {
    let mut refs: std::collections::HashSet<&str> = std::collections::HashSet::new();
    if let Some(value) = in_reply_to {
        if !value.is_empty() {
            refs.insert(value);
        }
    }
    refs.extend(
        references
            .iter()
            .map(String::as_str)
            .filter(|value| !value.is_empty()),
    );
    sent_messages.iter().any(|sent| {
        (!sent.thread_id.is_empty() && sent.thread_id == thread_id)
            || sent
                .message_id
                .as_deref()
                .is_some_and(|message_id| refs.contains(message_id))
            || refs.contains(sent.id.as_str())
    })
}

/// Return sent emails older than `after_days` that have no reply in the inbox.
/// Thread IDs and Message-ID/References links are both considered.
pub fn find_unanswered_sent_messages(
    sent_messages: &[Email],
    inbox_messages: &[Email],
    now_epoch_secs: i64,
    after_days: u32,
    already_reminded: &[String],
) -> Vec<Email> {
    let mut replied_to: std::collections::HashSet<String> = std::collections::HashSet::new();
    for email in inbox_messages {
        if !email.thread_id.is_empty() {
            replied_to.insert(email.thread_id.clone());
        }
        if let Some(in_reply_to) = &email.in_reply_to {
            if !in_reply_to.is_empty() {
                replied_to.insert(in_reply_to.clone());
            }
        }
        for reference in &email.references {
            if !reference.is_empty() {
                replied_to.insert(reference.clone());
            }
        }
    }
    let threshold = i64::from(after_days.clamp(1, 30)) * 86_400;
    let reminded: std::collections::HashSet<&str> =
        already_reminded.iter().map(String::as_str).collect();
    sent_messages
        .iter()
        .filter(|email| {
            if email.id.is_empty() || reminded.contains(email.id.as_str()) {
                return false;
            }
            let Some(sent_at) = parse_rfc3339_secs(&email.date) else {
                return false;
            };
            if now_epoch_secs - sent_at < threshold {
                return false;
            }
            if !email.thread_id.is_empty() && replied_to.contains(&email.thread_id) {
                return false;
            }
            if email
                .message_id
                .as_deref()
                .is_some_and(|message_id| replied_to.contains(message_id))
            {
                return false;
            }
            true
        })
        .cloned()
        .collect()
}

fn format_email_list(emails: &[Email], max: usize) -> String {
    emails
        .iter()
        .take(max)
        .enumerate()
        .map(|(index, email)| {
            format!(
                "{}. {}\n   From: {}\n   Received/sent: {}",
                index + 1,
                if email.subject.trim().is_empty() {
                    "(no subject)"
                } else {
                    email.subject.trim()
                },
                if email.sender.trim().is_empty() {
                    "Unknown sender"
                } else {
                    email.sender.trim()
                },
                if email.date.trim().is_empty() {
                    "Time unavailable"
                } else {
                    email.date.trim()
                },
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn clean_text(value: &str) -> String {
    strip_html_to_text(value)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn truncate_chars(value: &str, max: usize) -> String {
    value.chars().take(max).collect()
}

fn cap_tail<T>(values: &mut Vec<T>, max: usize) {
    if values.len() > max {
        let excess = values.len() - max;
        values.drain(0..excess);
    }
}

fn is_valid_email(value: &str) -> bool {
    let mut parts = value.split('@');
    let (Some(local), Some(domain), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    !local.is_empty()
        && domain.contains('.')
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && !value.chars().any(char::is_whitespace)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::AgentConfig,
        llm::{Completion, MockTransport, RouterBuilder},
        observability::InMemoryMetrics,
        pipeline::EmailIntelligence,
        secrets::SecretString,
        storage::{InMemoryStore, MailboxSummary},
    };
    use serde_json::json;

    async fn store_with_mailbox(mailbox_id: &str, settings: Value) -> Arc<InMemoryStore> {
        let store = Arc::new(InMemoryStore::with_default_config(SecretString::new("k")));
        store.seed_mailbox_settings(mailbox_id, settings).await;
        store
    }

    fn input(mailbox_id: &str, event_id: &str) -> IncomingEmailNotification {
        IncomingEmailNotification {
            mailbox_id: mailbox_id.into(),
            event_id: event_id.into(),
            sender: "client@example.net".into(),
            subject: "Question about the proposal".into(),
            body: "<p>Can you send the revised proposal today?</p>".into(),
            date: "2026-01-15T08:00:00Z".into(),
            thread_id: "thread-1".into(),
            is_reply_to_sent_email: false,
        }
    }

    fn build_engine(
        store: Arc<InMemoryStore>,
        sender: Arc<RecordingNotificationSender>,
    ) -> NotificationEngine {
        NotificationEngine::new(
            store.clone(),
            store,
            sender,
            Arc::new(InMemoryMetrics::new()),
            None,
            NotificationConfig::default(),
        )
    }

    #[tokio::test]
    async fn parses_notification_settings_and_explicit_false_switches() {
        let settings = NotificationSettings::from_mailbox_settings(Some(&json!({
            "notifications": {
                "recipientEmail": " Owner@Example.com ",
                "notifyOnNewEmail": false,
                "dailyDigestEnabled": true,
                "dailyDigestTime": "07:30",
                "utcOffsetMinutes": 0,
                "followUpRemindersEnabled": true,
                "followUpAfterDays": 40
            }
        })));
        assert_eq!(
            settings.normalized_recipient().as_deref(),
            Some("owner@example.com")
        );
        assert!(!settings.notify_on_new_email);
        // Missing switch keeps the upstream `!== false` default.
        assert!(settings.notify_on_sent_thread_reply);
        assert!(settings.daily_digest_enabled);
        assert_eq!(settings.daily_digest_time, "07:30");
        assert_eq!(settings.utc_offset_minutes, 0);
        assert_eq!(settings.follow_up_days(), 30);
    }

    #[test]
    fn digest_window_matches_the_upstream_quarter_hour() {
        assert!(is_digest_schedule_due(9 * 60, "09:00"));
        assert!(is_digest_schedule_due(9 * 60 + 14, "09:00"));
        assert!(!is_digest_schedule_due(9 * 60 + 15, "09:00"));
        assert!(!is_digest_schedule_due(8 * 60 + 59, "09:00"));
        assert!(!is_digest_schedule_due(9 * 60, "not-a-time"));
    }

    #[test]
    fn local_time_uses_the_mailbox_offset() {
        let now = parse_rfc3339_secs("2026-01-15T03:30:00Z").unwrap();
        let local = LocalNow::from_unix_secs(now, 330);
        assert_eq!(local.date, "2026-01-15");
        assert_eq!(local.minutes_of_day, 9 * 60);
        let utc = LocalNow::from_unix_secs(now, 0);
        assert_eq!(utc.minutes_of_day, 3 * 60 + 30);
    }

    #[tokio::test]
    async fn new_email_alerts_are_queued_delivered_and_idempotent() {
        let mailbox = "a@example.com";
        let store = store_with_mailbox(
            mailbox,
            json!({
                "notifications": {"recipientEmail": "owner@example.com"}
            }),
        )
        .await;
        let sender = Arc::new(RecordingNotificationSender::new());
        let engine = build_engine(store.clone(), sender.clone());

        let id = engine
            .notify_incoming_email(&input(mailbox, "event-1"))
            .await
            .unwrap();
        assert!(id.is_some());
        let sent = sender.sent().await;
        assert_eq!(sent.len(), 1);
        assert!(sent[0].subject.contains("New email received"));
        assert!(sent[0]
            .text
            .contains("Preview: Can you send the revised proposal today?"));

        // Same event ID is never delivered twice.
        assert!(engine
            .notify_incoming_email(&input(mailbox, "event-1"))
            .await
            .unwrap()
            .is_none());
        assert_eq!(sender.sent().await.len(), 1);
        let state = engine.notification_state(mailbox).await.unwrap();
        assert!(state.pending.is_empty());
        assert!(state
            .sent_ids
            .iter()
            .any(|sent_id| sent_id == "new-email:event-1"));
    }

    #[tokio::test]
    async fn failed_delivery_stays_queued_and_retries() {
        let mailbox = "a@example.com";
        let store = store_with_mailbox(
            mailbox,
            json!({
                "notifications": {"recipientEmail": "owner@example.com"}
            }),
        )
        .await;
        let sender = Arc::new(RecordingNotificationSender::new());
        sender.fail_next("SMTP timeout").await;
        let engine = build_engine(store, sender.clone());

        engine
            .notify_incoming_email(&input(mailbox, "event-2"))
            .await
            .unwrap();
        assert!(sender.sent().await.is_empty());
        assert_eq!(
            engine
                .notification_state(mailbox)
                .await
                .unwrap()
                .pending
                .len(),
            1
        );

        engine.dispatch_pending(mailbox).await.unwrap();
        assert_eq!(sender.sent().await.len(), 1);
        assert!(engine
            .notification_state(mailbox)
            .await
            .unwrap()
            .pending
            .is_empty());
    }

    #[tokio::test]
    async fn ambiguous_delivery_is_suppressed_to_avoid_duplicates() {
        let mailbox = "a@example.com";
        let store = store_with_mailbox(
            mailbox,
            json!({
                "notifications": {"recipientEmail": "owner@example.com"}
            }),
        )
        .await;
        let sender = Arc::new(RecordingNotificationSender::new());
        sender.ambiguous_next().await;
        let engine = build_engine(store, sender.clone());

        engine
            .notify_incoming_email(&input(mailbox, "event-3"))
            .await
            .unwrap();
        assert_eq!(sender.attempts().await.len(), 1);
        let state = engine.notification_state(mailbox).await.unwrap();
        assert!(state.pending.is_empty());
        assert!(state
            .sent_ids
            .iter()
            .any(|sent_id| sent_id == "new-email:event-3"));
        engine.dispatch_pending(mailbox).await.unwrap();
        assert_eq!(sender.attempts().await.len(), 1);
    }

    #[tokio::test]
    async fn disabled_alerts_and_invalid_recipients_do_nothing() {
        let mailbox = "a@example.com";
        let store = store_with_mailbox(
            mailbox,
            json!({
                "notifications": {"recipientEmail": "not-an-email"}
            }),
        )
        .await;
        let sender = Arc::new(RecordingNotificationSender::new());
        let engine = build_engine(store, sender.clone());
        assert!(engine
            .notify_incoming_email(&input(mailbox, "event-4"))
            .await
            .unwrap()
            .is_none());

        let store = store_with_mailbox(
            mailbox,
            json!({
                "notifications": {
                    "recipientEmail": "owner@example.com",
                    "notifyOnNewEmail": false
                }
            }),
        )
        .await;
        let sender = Arc::new(RecordingNotificationSender::new());
        let engine = build_engine(store, sender.clone());
        assert!(engine
            .notify_incoming_email(&input(mailbox, "event-5"))
            .await
            .unwrap()
            .is_none());
        assert!(sender.attempts().await.is_empty());
    }

    #[tokio::test]
    async fn ai_briefings_add_priority_and_summary_to_alerts() {
        let mailbox = "a@example.com";
        let store = store_with_mailbox(
            mailbox,
            json!({
                "notifications": {"recipientEmail": "owner@example.com"}
            }),
        )
        .await;
        let transport = Arc::new(MockTransport::new());
        transport
            .push(Completion {
                text: json!({
                    "priority": "urgent",
                    "summary": "The client needs the proposal today.",
                    "action": "Send the revised proposal.",
                    "deadline": "Today"
                })
                .to_string(),
                ..Default::default()
            })
            .await;
        let router = Arc::new(RouterBuilder::new(store.clone(), transport).build());
        let intelligence = Arc::new(EmailIntelligence::new(
            router,
            AgentConfig::default(),
            Arc::new(InMemoryMetrics::new()),
        ));
        let sender = Arc::new(RecordingNotificationSender::new());
        let engine = NotificationEngine::new(
            store.clone(),
            store,
            sender.clone(),
            Arc::new(InMemoryMetrics::new()),
            Some(intelligence),
            NotificationConfig::default(),
        );

        engine
            .notify_incoming_email(&input(mailbox, "event-6"))
            .await
            .unwrap();
        let sent = sender.sent().await;
        assert_eq!(sent.len(), 1);
        assert!(sent[0].subject.starts_with("[Agentic Inbox] [URGENT]"));
        assert!(sent[0].text.contains("Priority: URGENT"));
        assert!(sent[0]
            .text
            .contains("AI summary: The client needs the proposal today."));
    }

    #[tokio::test]
    async fn scheduled_digest_includes_new_mail_and_unanswered_follow_ups_once() {
        let mailbox = "a@example.com";
        let store = store_with_mailbox(
            mailbox,
            json!({
                "notifications": {
                    "recipientEmail": "owner@example.com",
                    "dailyDigestEnabled": true,
                    "dailyDigestTime": "09:00",
                    "utcOffsetMinutes": 0,
                    "followUpRemindersEnabled": true,
                    "followUpAfterDays": 3
                }
            }),
        )
        .await;
        store.seed_mailbox(MailboxSummary::new(mailbox)).await;
        let mut inbox = Email::new(mailbox, "Fresh question", "<p>Can you help?</p>");
        inbox.id = "inbox-new".into();
        inbox.sender = "client@example.net".into();
        inbox.thread_id = "thread-inbox".into();
        inbox.date = "2026-01-15T08:00:00Z".into();
        store.seed_email(inbox).await;

        let mut sent = Email::new(mailbox, "Proposal sent", "<p>Here it is.</p>");
        sent.id = "sent-old".into();
        sent.folder = "sent".into();
        sent.thread_id = "thread-sent".into();
        sent.date = "2026-01-10T09:00:00Z".into();
        store.seed_email(sent).await;

        let sender = Arc::new(RecordingNotificationSender::new());
        let engine = build_engine(store.clone(), sender.clone());
        let now = parse_rfc3339_secs("2026-01-15T09:05:00Z").unwrap();
        engine.run_scheduled(now).await.unwrap();

        let sent_messages = sender.sent().await;
        assert_eq!(sent_messages.len(), 1);
        assert!(sent_messages[0].subject.contains("1 new"));
        assert!(sent_messages[0].subject.contains("1 follow-ups"));
        assert!(sent_messages[0].text.contains("Fresh question"));
        assert!(sent_messages[0].text.contains("Proposal sent"));

        let state = engine.notification_state(mailbox).await.unwrap();
        assert_eq!(state.last_digest_date.as_deref(), Some("2026-01-15"));
        assert!(state.reminded_sent_ids.iter().any(|id| id == "sent-old"));

        // Same local date: even another scheduler tick cannot resend.
        engine.run_scheduled(now + 60).await.unwrap();
        assert_eq!(sender.sent().await.len(), 1);
    }

    #[tokio::test]
    async fn scheduled_digest_waits_for_its_window_and_respects_replies() {
        let mailbox = "a@example.com";
        let store = store_with_mailbox(
            mailbox,
            json!({
                "notifications": {
                    "recipientEmail": "owner@example.com",
                    "dailyDigestEnabled": true,
                    "dailyDigestTime": "09:00",
                    "utcOffsetMinutes": 0,
                    "followUpRemindersEnabled": true
                }
            }),
        )
        .await;
        store.seed_mailbox(MailboxSummary::new(mailbox)).await;
        let mut inbox = Email::new(mailbox, "Re: Proposal", "<p>Looks good.</p>");
        inbox.id = "inbox-reply".into();
        inbox.thread_id = "thread-sent".into();
        inbox.in_reply_to = Some("sent-1".into());
        inbox.date = "2026-01-14T10:00:00Z".into();
        store.seed_email(inbox).await;
        let mut sent = Email::new(mailbox, "Proposal", "<p>Attached.</p>");
        sent.id = "sent-1".into();
        sent.folder = "sent".into();
        sent.thread_id = "thread-sent".into();
        sent.message_id = Some("message-1".into());
        sent.date = "2026-01-01T09:00:00Z".into();
        store.seed_email(sent).await;

        let sender = Arc::new(RecordingNotificationSender::new());
        let engine = build_engine(store, sender.clone());
        let before_window = parse_rfc3339_secs("2026-01-15T08:30:00Z").unwrap();
        engine.run_scheduled(before_window).await.unwrap();
        assert!(sender.sent().await.is_empty());

        let in_window = parse_rfc3339_secs("2026-01-15T09:00:00Z").unwrap();
        engine.run_scheduled(in_window).await.unwrap();
        // The only new inbox item is a reply, so no follow-up reminder.
        let sent_messages = sender.sent().await;
        assert_eq!(sent_messages.len(), 1);
        assert!(!sent_messages[0].text.contains("Follow-up needed"));
        assert!(sent_messages[0].text.contains("Re: Proposal"));
    }

    #[test]
    fn reply_detection_matches_threads_message_ids_and_references() {
        let mut sent = Email::new("a@example.com", "Proposal", "<p>x</p>");
        sent.id = "sent-id".into();
        sent.folder = "sent".into();
        sent.thread_id = "thread-1".into();
        sent.message_id = Some("message-1".into());
        let sent_messages = vec![sent];

        assert!(is_reply_to_sent_message(
            "thread-1",
            None,
            &[],
            &sent_messages
        ));
        assert!(is_reply_to_sent_message(
            "other",
            Some("message-1"),
            &[],
            &sent_messages
        ));
        assert!(is_reply_to_sent_message(
            "other",
            None,
            &["sent-id".to_string()],
            &sent_messages
        ));
        assert!(!is_reply_to_sent_message(
            "other",
            Some("message-2"),
            &[],
            &sent_messages
        ));
    }

    #[test]
    fn unanswered_selection_ignores_recent_and_already_remembered_mail() {
        let mut old = Email::new("a@example.com", "Old", "<p>x</p>");
        old.id = "old".into();
        old.folder = "sent".into();
        old.date = "2026-01-01T00:00:00Z".into();
        let mut reminded = old.clone();
        reminded.id = "reminded".into();
        let mut recent = old.clone();
        recent.id = "recent".into();
        recent.date = "2026-01-14T00:00:00Z".into();
        let unanswered = find_unanswered_sent_messages(
            &[old, reminded, recent],
            &[],
            parse_rfc3339_secs("2026-01-15T00:00:00Z").unwrap(),
            3,
            &["reminded".into()],
        );
        assert_eq!(unanswered.len(), 1);
        assert_eq!(unanswered[0].id, "old");
    }
}
