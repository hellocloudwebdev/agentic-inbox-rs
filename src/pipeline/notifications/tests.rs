use std::sync::Arc;

use serde_json::{json, Value};

use super::*;
use crate::{
    config::AgentConfig,
    llm::{Completion, MockTransport, RouterBuilder},
    observability::InMemoryMetrics,
    pipeline::EmailIntelligence,
    secrets::SecretString,
    storage::{InMemoryStore, MailboxSummary},
};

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
    assert!(settings.notify_on_sent_thread_reply);
    assert!(settings.daily_digest_enabled);
    assert_eq!(settings.daily_digest_time, "07:30");
    assert_eq!(settings.utc_offset_minutes, 0);
    assert_eq!(settings.follow_up_days(), 30);

    // Malformed notification settings must fail strictly rather than silently
    // re-enabling alerts.
    let bad = json!({"notifications": {"notifyOnNewEmail": false, "followUpAfterDays": "three"}});
    assert!(NotificationSettings::try_from_mailbox_settings(Some(&bad)).is_err());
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
async fn failed_delivery_stays_queued_retries_and_dead_letters_after_max_attempts() {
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

    // Persistent failures move to dead_letter after MAX_DELIVERY_ATTEMPTS.
    for _ in 0..MAX_DELIVERY_ATTEMPTS {
        sender.fail_next("550 rejected").await;
    }
    engine
        .notify_incoming_email(&input(mailbox, "event-dead"))
        .await
        .unwrap();
    for _ in 1..MAX_DELIVERY_ATTEMPTS {
        engine.dispatch_pending(mailbox).await.unwrap();
    }
    let state = engine.notification_state(mailbox).await.unwrap();
    assert!(state.pending.is_empty());
    assert_eq!(state.dead_letter.len(), 1);
    assert_eq!(state.dead_letter[0].id, "new-email:event-dead");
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
async fn duplicate_alert_does_not_call_ai_briefing_twice() {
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
                "summary": "The client needs the proposal.",
                "action": "Reply now.",
                "deadline": "Today"
            })
            .to_string(),
            ..Default::default()
        })
        .await;
    let router = Arc::new(RouterBuilder::new(store.clone(), transport.clone()).build());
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

    assert!(engine
        .notify_incoming_email(&input(mailbox, "event-6"))
        .await
        .unwrap()
        .is_some());
    assert!(engine
        .notify_incoming_email(&input(mailbox, "event-6"))
        .await
        .unwrap()
        .is_none());
    assert_eq!(transport.call_count().await, 1);
    let sent = sender.sent().await;
    assert_eq!(sent.len(), 1);
    assert!(sent[0].subject.starts_with("[Agentic Inbox] [URGENT]"));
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
async fn scheduled_digest_includes_new_mail_and_singular_follow_up_once() {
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
    assert!(sent_messages[0].subject.contains("1 follow-up"));
    assert!(!sent_messages[0].subject.contains("1 follow-ups"));
    assert!(sent_messages[0].text.contains("Fresh question"));
    assert!(sent_messages[0].text.contains("Proposal sent"));

    let state = engine.notification_state(mailbox).await.unwrap();
    assert_eq!(state.last_digest_date.as_deref(), Some("2026-01-15"));
    assert!(state.reminded_sent_ids.iter().any(|id| id == "sent-old"));

    engine.run_scheduled(now + 60).await.unwrap();
    assert_eq!(sender.sent().await.len(), 1);
}

#[tokio::test]
async fn scheduled_digest_waits_for_its_window_and_respects_archived_replies() {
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
    let mut archived_reply = Email::new(mailbox, "Re: Proposal", "<p>Looks good.</p>");
    archived_reply.id = "archived-reply".into();
    archived_reply.folder = "archive".into();
    archived_reply.thread_id = "thread-sent".into();
    archived_reply.in_reply_to = Some("sent-1".into());
    archived_reply.date = "2026-01-14T10:00:00Z".into();
    store.seed_email(archived_reply).await;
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
    assert!(sender.sent().await.is_empty());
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
