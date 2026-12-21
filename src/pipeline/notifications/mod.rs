//! Portable email notifications: alerts, retry queue, digests and follow-ups.
//!
//! Ported from `workers/lib/email-notifications.ts`. State is persisted behind
//! [`SettingsStore`], delivery behind [`NotificationSender`], and scheduling
//! takes an explicit Unix timestamp so the engine is deterministic in tests.

mod scheduler;
mod settings;
mod state;

#[cfg(test)]
mod tests;

use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};

use async_trait::async_trait;
use tokio::sync::{Mutex, RwLock};

use crate::{
    error::Result,
    observability::{Decision, Metrics},
    pipeline::{
        is_valid_email_address, sanitize_header_value, strip_html_to_text, EmailIntelligence,
        EmailPriority,
    },
    storage::{parse_rfc3339_secs, unix_to_rfc3339, Email, MailboxStore, SettingsStore},
};

pub use scheduler::{
    find_unanswered_sent_messages, is_digest_schedule_due, is_reply_to_sent_message, LocalNow,
};
pub use settings::{
    NotificationConfig, NotificationKind, NotificationSettings, DEFAULT_DIGEST_TIME,
    DEFAULT_UTC_OFFSET_MINUTES,
};
pub use state::{NotificationState, PendingNotification};

use scheduler::{format_email_list, list_folder_paginated};
use state::{
    cap_tail, read_state, retry_backoff_secs, write_state, MAX_DEAD_LETTER, MAX_DELIVERY_ATTEMPTS,
    MAX_PENDING, MAX_REMINDER_IDS, MAX_SENT_IDS,
};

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

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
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

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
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
pub struct NotificationEngine {
    mailbox: Arc<dyn MailboxStore>,
    settings_store: Arc<dyn SettingsStore>,
    sender: Arc<dyn NotificationSender>,
    metrics: Arc<dyn Metrics>,
    intelligence: Option<Arc<EmailIntelligence>>,
    config: NotificationConfig,
    mailbox_locks: Arc<Mutex<HashMap<String, Arc<Mutex<()>>>>>,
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
            mailbox_locks: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    async fn lock_for(&self, mailbox_id: &str) -> Arc<Mutex<()>> {
        let key = mailbox_id.trim().to_ascii_lowercase();
        let mut locks = self.mailbox_locks.lock().await;
        locks
            .entry(key)
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }

    async fn settings_for(&self, mailbox_id: &str) -> Result<NotificationSettings> {
        NotificationSettings::try_from_mailbox_settings(
            self.settings_store
                .mailbox_settings(mailbox_id)
                .await?
                .as_ref(),
        )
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
            is_valid_email_address(&fallback).then_some(fallback)
        })
    }

    /// Notify the mailbox owner about one incoming email. Deduplicates before
    /// calling `EmailIntelligence` so retried webhooks never burn LLM calls.
    pub async fn notify_incoming_email(
        &self,
        input: &IncomingEmailNotification,
    ) -> Result<Option<String>> {
        let mailbox_id = input.mailbox_id.trim().to_ascii_lowercase();
        let settings = self.settings_for(&mailbox_id).await?;
        let enabled = if input.is_reply_to_sent_email {
            settings.notify_on_sent_thread_reply
        } else {
            settings.notify_on_new_email
        };
        let Some(recipient) = self.recipient(&settings) else {
            self.record(&mailbox_id, "skipped", "no valid notification recipient")
                .await;
            return Ok(None);
        };
        if !enabled {
            self.record(&mailbox_id, "skipped", "notification type disabled")
                .await;
            return Ok(None);
        }

        let kind = if input.is_reply_to_sent_email {
            NotificationKind::SentThreadReply
        } else {
            NotificationKind::NewEmail
        };
        let id = format!("{}:{}", kind.as_str(), input.event_id);

        // Check idempotency before running AI briefing so duplicate events
        // never spend model tokens.
        {
            let lock = self.lock_for(&mailbox_id).await;
            let _guard = lock.lock().await;
            if read_state(self.settings_store.as_ref(), &mailbox_id)
                .await?
                .contains_id(&id)
            {
                self.record(&mailbox_id, "duplicate", &id).await;
                return Ok(None);
            }
        }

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
        let clean_subject = sanitize_header_value(input.subject.trim());
        let subject = truncate_chars(
            &format!(
                "[Agentic Inbox] {priority_prefix}{label}: {}",
                if clean_subject.is_empty() {
                    "(no subject)"
                } else {
                    &clean_subject
                }
            ),
            240,
        );
        let text = [
            label.to_string(),
            format!("Mailbox: {mailbox_id}"),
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
                if clean_subject.is_empty() {
                    "(no subject)"
                } else {
                    &clean_subject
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

        let now_secs = now_unix_secs();
        let item = PendingNotification {
            id: id.clone(),
            recipient,
            subject,
            text,
            queued_at: unix_to_rfc3339(now_secs),
            kind,
            attempts: 0,
            next_attempt_at: None,
        };
        if self.enqueue(&mailbox_id, item, Some(now_secs)).await? {
            Ok(Some(id))
        } else {
            Ok(None)
        }
    }

    pub async fn notification_state(&self, mailbox_id: &str) -> Result<NotificationState> {
        read_state(self.settings_store.as_ref(), mailbox_id).await
    }

    /// Retry every queued notification for a mailbox immediately (ignoring
    /// scheduled backoff). Failed deliveries stay queued until
    /// `MAX_DELIVERY_ATTEMPTS`, then move to `dead_letter`.
    pub async fn dispatch_pending(&self, mailbox_id: &str) -> Result<usize> {
        self.dispatch_inner(mailbox_id, now_unix_secs(), false)
            .await
    }

    /// Retry only notifications whose backoff window has elapsed.
    pub async fn dispatch_due(&self, mailbox_id: &str, now_utc_secs: i64) -> Result<usize> {
        self.dispatch_inner(mailbox_id, now_utc_secs, true).await
    }

    async fn dispatch_inner(
        &self,
        mailbox_id: &str,
        now_utc_secs: i64,
        respect_backoff: bool,
    ) -> Result<usize> {
        let lock = self.lock_for(mailbox_id).await;
        let _guard = lock.lock().await;
        self.dispatch_locked(mailbox_id, now_utc_secs, respect_backoff)
            .await
    }

    async fn dispatch_locked(
        &self,
        mailbox_id: &str,
        now_utc_secs: i64,
        respect_backoff: bool,
    ) -> Result<usize> {
        let mut state = read_state(self.settings_store.as_ref(), mailbox_id).await?;
        if state.pending.is_empty() {
            return Ok(0);
        }
        let pending = std::mem::take(&mut state.pending);
        let mut still_pending = Vec::new();
        let mut handled = 0usize;
        for mut item in pending {
            if respect_backoff
                && item
                    .next_attempt_at
                    .is_some_and(|next_at| now_utc_secs < next_at)
            {
                still_pending.push(item);
                continue;
            }
            let message = NotificationMessage {
                to: item.recipient.clone(),
                from: self.config.from_address.clone(),
                subject: sanitize_header_value(&item.subject),
                text: item.text.clone(),
            };
            match self.sender.send(&message).await {
                DeliveryOutcome::Sent => {
                    handled += 1;
                    state.sent_ids.push(item.id.clone());
                    self.metrics.counter("notifications.delivered", 1).await;
                    self.record(mailbox_id, "sent", &item.id).await;
                }
                DeliveryOutcome::Ambiguous => {
                    // The transport may have delivered it; retrying could send
                    // a duplicate. Suppress retry but keep an audit record.
                    handled += 1;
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
                    item.attempts = item.attempts.saturating_add(1);
                    self.metrics.counter("notifications.failed", 1).await;
                    if item.attempts >= MAX_DELIVERY_ATTEMPTS {
                        tracing::warn!(
                            mailbox_id = %mailbox_id,
                            notification_id = %item.id,
                            attempts = item.attempts,
                            "notification exceeded max attempts; moving to dead_letter"
                        );
                        state.dead_letter.push(item);
                        cap_tail(&mut state.dead_letter, MAX_DEAD_LETTER);
                        self.record(mailbox_id, "dead_letter", &reason).await;
                    } else {
                        item.next_attempt_at =
                            Some(now_utc_secs + retry_backoff_secs(item.attempts));
                        still_pending.push(item);
                        self.record(mailbox_id, "failed", &reason).await;
                    }
                }
            }
        }
        state.pending = still_pending;
        cap_tail(&mut state.sent_ids, MAX_SENT_IDS);
        write_state(self.settings_store.as_ref(), mailbox_id, &state).await?;
        Ok(handled)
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
        let mailbox_id = mailbox_id.trim().to_ascii_lowercase();
        let lock = self.lock_for(&mailbox_id).await;
        let _guard = lock.lock().await;

        // Retry due alerts even when digests are disabled.
        self.dispatch_locked(&mailbox_id, now_utc_secs, true)
            .await?;

        let settings = self.settings_for(&mailbox_id).await?;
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

        let mut state = read_state(self.settings_store.as_ref(), &mailbox_id).await?;
        if state.last_digest_date.as_deref() == Some(local.date.as_str()) {
            return Ok(());
        }

        let inbox = list_folder_paginated(self.mailbox.as_ref(), &mailbox_id, "inbox").await?;
        let (sent, received_for_replies) = if settings.follow_up_reminders_enabled {
            let sent = list_folder_paginated(self.mailbox.as_ref(), &mailbox_id, "sent").await?;
            let archive =
                list_folder_paginated(self.mailbox.as_ref(), &mailbox_id, "archive").await?;
            let mut received = inbox.clone();
            received.extend(archive);
            (sent, received)
        } else {
            (Vec::new(), Vec::new())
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
                &received_for_replies,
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
            let follow_up_word = if follow_ups.len() == 1 {
                "follow-up"
            } else {
                "follow-ups"
            };
            let subject = if !follow_ups.is_empty() && !new_emails.is_empty() {
                format!(
                    "[Agentic Inbox] Daily digest: {} new · {} {follow_up_word}",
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
                attempts: 0,
                next_attempt_at: None,
            };
            if self.enqueue_locked(&mailbox_id, item, now_utc_secs).await? {
                self.record(&mailbox_id, "digest", "queued scheduled summary")
                    .await;
            }
        }

        state = read_state(self.settings_store.as_ref(), &mailbox_id).await?;
        state.last_digest_date = Some(local.date);
        if settings.daily_digest_enabled {
            state.last_digest_at = Some(unix_to_rfc3339(local.epoch_secs));
        }
        state
            .reminded_sent_ids
            .extend(follow_ups.iter().map(|email| email.id.clone()));
        cap_tail(&mut state.reminded_sent_ids, MAX_REMINDER_IDS);
        write_state(self.settings_store.as_ref(), &mailbox_id, &state).await?;
        Ok(())
    }

    async fn enqueue(
        &self,
        mailbox_id: &str,
        item: PendingNotification,
        now_utc_secs: Option<i64>,
    ) -> Result<bool> {
        let lock = self.lock_for(mailbox_id).await;
        let _guard = lock.lock().await;
        self.enqueue_locked(mailbox_id, item, now_utc_secs.unwrap_or_else(now_unix_secs))
            .await
    }

    async fn enqueue_locked(
        &self,
        mailbox_id: &str,
        item: PendingNotification,
        now_utc_secs: i64,
    ) -> Result<bool> {
        let mut state = read_state(self.settings_store.as_ref(), mailbox_id).await?;
        if state.contains_id(&item.id) {
            self.record(mailbox_id, "duplicate", &item.id).await;
            return Ok(false);
        }
        state.pending.push(item);
        cap_tail(&mut state.pending, MAX_PENDING);
        write_state(self.settings_store.as_ref(), mailbox_id, &state).await?;
        self.dispatch_locked(mailbox_id, now_utc_secs, false)
            .await?;
        Ok(true)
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

fn now_unix_secs() -> i64 {
    crate::clock::now_unix_secs()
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
