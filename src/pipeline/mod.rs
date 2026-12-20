//! Inbound automation, draft verification, AI email intelligence, notifications
//! and shared text helpers.

mod intelligence;
mod notifications;
mod text;
mod verify;

pub use intelligence::{EmailBriefing, EmailIntelligence, EmailPriority};
pub use notifications::{
    find_unanswered_sent_messages, is_digest_schedule_due, is_reply_to_sent_message,
    DeliveryOutcome, IncomingEmailNotification, LocalNow, NotificationConfig, NotificationEngine,
    NotificationKind, NotificationMessage, NotificationSender, NotificationSettings,
    NotificationState, PendingNotification, RecordingNotificationSender, DEFAULT_DIGEST_TIME,
    DEFAULT_UTC_OFFSET_MINUTES,
};
pub use text::{
    build_quoted_reply_block, escape_html, is_valid_email_address, sanitize_header_value,
    split_quoted_block, strip_bidi_and_zero_width, strip_html_to_text, text_to_html,
};
pub use verify::{DraftVerifier, VerificationResult, VerifyOptions};

pub mod inbound;

pub use inbound::{InboundEvent, InboundOutcome, InboundPipeline, InboundStatus};
