//! Persistent notification queue state with retry bounds and dead-lettering.

use serde::{Deserialize, Serialize};

use crate::{
    error::{Error, Result},
    storage::SettingsStore,
};

use super::settings::NotificationKind;

pub(super) const STATE_PREFIX: &str = "email-notifications:";
pub(super) const MAX_PENDING: usize = 100;
pub(super) const MAX_SENT_IDS: usize = 500;
pub(super) const MAX_REMINDER_IDS: usize = 500;
pub(super) const MAX_DEAD_LETTER: usize = 50;
pub(super) const MAX_DELIVERY_ATTEMPTS: u32 = 5;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingNotification {
    pub id: String,
    pub recipient: String,
    pub subject: String,
    pub text: String,
    pub queued_at: String,
    pub kind: NotificationKind,
    #[serde(default)]
    pub attempts: u32,
    #[serde(default)]
    pub next_attempt_at: Option<i64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NotificationState {
    pub pending: Vec<PendingNotification>,
    pub sent_ids: Vec<String>,
    pub dead_letter: Vec<PendingNotification>,
    pub last_digest_date: Option<String>,
    pub last_digest_at: Option<String>,
    pub reminded_sent_ids: Vec<String>,
}

impl NotificationState {
    pub(super) fn contains_id(&self, id: &str) -> bool {
        self.pending.iter().any(|queued| queued.id == id)
            || self.sent_ids.iter().any(|sent| sent == id)
            || self.dead_letter.iter().any(|dead| dead.id == id)
    }
}

pub(super) fn state_key(mailbox_id: &str) -> String {
    format!("{STATE_PREFIX}{}", mailbox_id.trim().to_ascii_lowercase())
}

pub(super) async fn read_state(
    store: &dyn SettingsStore,
    mailbox_id: &str,
) -> Result<NotificationState> {
    let key = state_key(mailbox_id);
    let Some(value) = store.get_setting(&key).await? else {
        return Ok(NotificationState::default());
    };
    // Fail loudly instead of silently resetting sent_ids/last_digest_date
    // (which would trigger duplicate alert storms).
    serde_json::from_value(value)
        .map_err(|err| Error::storage(format!("corrupted notification state ({key}): {err}")))
}

pub(super) async fn write_state(
    store: &dyn SettingsStore,
    mailbox_id: &str,
    state: &NotificationState,
) -> Result<()> {
    let key = state_key(mailbox_id);
    let value = serde_json::to_value(state).map_err(|err| Error::config(err.to_string()))?;
    store.set_setting(&key, &value).await
}

pub(super) fn cap_tail<T>(values: &mut Vec<T>, max: usize) {
    if values.len() > max {
        let excess = values.len() - max;
        values.drain(0..excess);
    }
}

pub(super) fn retry_backoff_secs(attempts: u32) -> i64 {
    let shift = attempts.saturating_sub(1).min(6);
    60i64.saturating_mul(1i64 << shift)
}
