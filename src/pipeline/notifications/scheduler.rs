//! Deterministic schedule checks, reply detection, and pagination helpers.

use std::{
    collections::HashSet,
    time::{SystemTime, UNIX_EPOCH},
};

use crate::{
    error::Result,
    pipeline::sanitize_header_value,
    storage::{parse_rfc3339_secs, unix_to_rfc3339, Email, MailboxStore},
};

const DIGEST_WINDOW_MINUTES: u16 = 15;
const PAGE_SIZE: usize = 100;
const MAX_SCAN_PAGES: usize = 10;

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
    let mut refs: HashSet<&str> = HashSet::new();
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

/// Return sent emails older than `after_days` that have no reply in the
/// provided received messages (callers should include both inbox and archive).
pub fn find_unanswered_sent_messages(
    sent_messages: &[Email],
    received_messages: &[Email],
    now_epoch_secs: i64,
    after_days: u32,
    already_reminded: &[String],
) -> Vec<Email> {
    let mut replied_to: HashSet<String> = HashSet::new();
    for email in received_messages {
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
    let reminded: HashSet<&str> = already_reminded.iter().map(String::as_str).collect();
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

pub(super) async fn list_folder_paginated(
    mailbox: &dyn MailboxStore,
    mailbox_id: &str,
    folder: &str,
) -> Result<Vec<Email>> {
    let mut all = Vec::new();
    for page in 1..=MAX_SCAN_PAGES {
        let batch = mailbox
            .list_emails(mailbox_id, folder, PAGE_SIZE, page)
            .await?;
        let count = batch.len();
        all.extend(batch);
        if count < PAGE_SIZE {
            break;
        }
    }
    Ok(all)
}

pub(super) fn format_email_list(emails: &[Email], max: usize) -> String {
    emails
        .iter()
        .take(max)
        .enumerate()
        .map(|(index, email)| {
            let subject = sanitize_header_value(email.subject.trim());
            let sender = sanitize_header_value(email.sender.trim());
            format!(
                "{}. {}\n   From: {}\n   Received/sent: {}",
                index + 1,
                if subject.is_empty() {
                    "(no subject)"
                } else {
                    &subject
                },
                if sender.is_empty() {
                    "Unknown sender"
                } else {
                    &sender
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
