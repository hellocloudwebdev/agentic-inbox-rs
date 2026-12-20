//! Notification preferences and configuration types.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    error::{Error, Result},
    pipeline::is_valid_email_address,
};

pub const DEFAULT_DIGEST_TIME: &str = "09:00";
/// The original's default timezone is Asia/Kolkata. A portable engine cannot
/// carry an IANA database, so the bundled schedule uses an explicit fixed
/// offset and keeps the timezone name for display.
pub const DEFAULT_UTC_OFFSET_MINUTES: i32 = 330;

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
    /// Strict parser that returns an error when `notifications` exists but is
    /// malformed, so a broken setting never silently re-enables alerts.
    pub fn try_from_mailbox_settings(value: Option<&Value>) -> Result<Self> {
        let Some(raw) = value.and_then(|v| v.get("notifications")) else {
            return Ok(Self::default());
        };
        serde_json::from_value(raw.clone())
            .map_err(|err| Error::storage(format!("invalid notification settings: {err}")))
    }

    pub fn from_mailbox_settings(value: Option<&Value>) -> Self {
        Self::try_from_mailbox_settings(value).unwrap_or_default()
    }

    pub fn normalized_recipient(&self) -> Option<String> {
        let recipient = self.recipient_email.trim().to_ascii_lowercase();
        is_valid_email_address(&recipient).then_some(recipient)
    }

    pub fn follow_up_days(&self) -> u32 {
        self.follow_up_after_days.clamp(1, 30)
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
