use std::sync::Arc;

use serde_json::json;

use super::*;
use crate::{
    config::LlmConfig,
    llm::{MockTransport, RouterBuilder},
    observability::InMemoryMetrics,
    secrets::SecretString,
    storage::{Email, InMemoryStore, MailboxStore, MailboxSummary},
};

struct Fixture {
    ctx: ToolContext,
    registry: ToolRegistry,
    metrics: Arc<InMemoryMetrics>,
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
    let metrics = Arc::new(InMemoryMetrics::new());
    let ctx = ToolContext {
        caller: Caller::Chat {
            mailbox_id: "a@example.com".into(),
        },
        settings,
        mailbox: store.clone(),
        settings_store: store.clone(),
        verifier,
        mailer: mailer.clone(),
    };
    Fixture {
        ctx,
        registry: ToolRegistry::with_defaults(metrics.clone()),
        metrics,
        store,
        mailer,
    }
}

#[tokio::test]
async fn registry_denies_send_when_permission_is_off_and_records_metric() {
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
    let decisions = fixture.metrics.decisions().await;
    assert!(decisions
        .iter()
        .any(|d| d.stage == "tool" && d.outcome == "policy_denied" && d.reason == "send_email"));
}

#[tokio::test]
async fn enabled_chat_send_actually_saves_sent_copy_with_message_id() {
    let settings = EmailAutomationSettings {
        allow_chat_send_new_emails: true,
        ..Default::default()
    };
    let fixture = fixture(settings);
    fixture
        .store
        .seed_setting(
            "llm.config",
            serde_json::to_value(LlmConfig::with_builtin_defaults(SecretString::new("k"))).unwrap(),
        )
        .await;
    let result = fixture
        .registry
        .execute(
            "send_email",
            json!({"to":"b@example.com","subject":"hi\r\nBcc: evil@x.com","body":"hello <b>there</b>"}),
            &fixture.ctx,
        )
        .await
        .unwrap();
    assert_eq!(result["status"], "sent");
    let sent = fixture.mailer.sent().await;
    assert_eq!(sent.len(), 1);
    assert!(sent[0].headers.contains_key("Message-ID"));
    assert!(!sent[0].subject.contains('\r'));
    assert!(!sent[0].subject.contains('\n'));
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
    assert!(sent[0].html.contains(body));
}

#[tokio::test]
async fn send_reply_survives_a_verifier_outage_and_sets_rfc_threading_headers() {
    let settings = EmailAutomationSettings {
        allow_chat_send_replies: true,
        ..Default::default()
    };
    let fixture = fixture(settings);
    let mut original = Email::new("a@example.com", "Question", "<p>Can you help?</p>");
    original.id = "orig-outage".into();
    original.thread_id = "thread-outage".into();
    original.sender = "client@example.net".into();
    original.message_id = Some("msg-root@example.net".into());
    original.references = vec!["earlier@example.net".into()];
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
    let sent = fixture.mailer.sent().await;
    assert_eq!(sent.len(), 1);
    assert_eq!(
        sent[0].headers.get("In-Reply-To").map(String::as_str),
        Some("<msg-root@example.net>")
    );
    assert_eq!(
        sent[0].headers.get("References").map(String::as_str),
        Some("<earlier@example.net> <msg-root@example.net>")
    );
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
async fn reply_permission_cannot_target_a_third_party_or_smuggled_recipient() {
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

    for target in [
        "attacker@example.org",
        "attacker@example.org, <client@example.net>",
        "attacker@example.org <client@example.net>",
        "client@example.net\r\nBcc: attacker@example.org",
    ] {
        let result = fixture
            .registry
            .execute(
                "send_reply",
                json!({
                    "originalEmailId":"orig-2","to":target,
                    "subject":"Re: Question","body":"A sufficiently long reply body."
                }),
                &fixture.ctx,
            )
            .await;
        let blocked = match result {
            Ok(val) => val.get("error").is_some(),
            Err(Error::InvalidArgument(_)) => true,
            Err(_) => false,
        };
        assert!(blocked, "expected rejection for target: {target:?}");
    }
    assert!(fixture.mailer.sent().await.is_empty());
}

#[tokio::test]
async fn reply_permission_can_address_the_original_sender_and_normalizes_to() {
    let settings = EmailAutomationSettings {
        allow_chat_send_replies: true,
        ..Default::default()
    };
    let fixture = fixture(settings);
    let mut original = Email::new(
        "a@example.com",
        "Question",
        "<p>Hi</p><script>alert(1)</script><img src=x onerror=alert(2)>",
    );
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
    assert_eq!(sent[0].to, "client@example.net");
    assert!(sent[0].html.starts_with("<div>Thanks!</div>"));
    assert!(!sent[0].html.contains("<script>"));
    assert!(!sent[0].html.contains("onerror="));
}

#[tokio::test]
async fn draft_reply_uses_thread_and_escaped_quoted_block() {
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
async fn update_draft_edits_in_place_sanitizes_html_and_skips_verify_for_metadata_only() {
    let fixture = fixture(EmailAutomationSettings::default());
    let mut draft = Email::new("a@example.com", "Old subject", "<p>old body</p>");
    draft.id = "d1".into();
    draft.thread_id = "t1".into();
    draft.folder = "draft".into();
    draft.recipient = "a@b.com".into();
    fixture.store.seed_email(draft).await;

    // Metadata-only edit leaves body intact without calling verifier.
    let meta = fixture
        .registry
        .execute(
            "update_draft",
            json!({"draftId":"d1","subject":"Meta only","to":"New@B.com"}),
            &fixture.ctx,
        )
        .await
        .unwrap();
    assert_eq!(meta["status"], "draft_updated");
    assert!(meta.get("warning").is_none());
    let after_meta = fixture
        .store
        .get_email("a@example.com", "d1")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(after_meta.body_html, "<p>old body</p>");
    assert_eq!(after_meta.recipient, "new@b.com");

    // HTML update strips scripts and escapes tags instead of storing raw XSS.
    let xss = fixture
        .registry
        .execute(
            "update_draft",
            json!({
                "draftId":"d1",
                "bodyHtml":"<div>Safe text</div><script>alert(1)</script><img src=x onerror=alert(2)>"
            }),
            &fixture.ctx,
        )
        .await
        .unwrap();
    assert_eq!(xss["status"], "draft_updated");
    let updated = fixture
        .store
        .get_email("a@example.com", "d1")
        .await
        .unwrap()
        .unwrap();
    assert!(updated.body_html.contains("Safe text"));
    assert!(!updated.body_html.contains("<script>"));
    assert!(!updated.body_html.contains("onerror="));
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
            json!({"draftId":"inbox-1","subject":"changed"}),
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
async fn list_mailboxes_respects_mcp_scope_and_denies_inbound() {
    let mut fixture = fixture(EmailAutomationSettings::default());
    fixture
        .store
        .seed_mailbox(MailboxSummary {
            id: "team@example.com".into(),
            email: "team@example.com".into(),
            name: "Team".into(),
        })
        .await;
    let chat_result = fixture
        .registry
        .execute("list_mailboxes", json!({}), &fixture.ctx)
        .await
        .unwrap();
    assert_eq!(chat_result.as_array().unwrap().len(), 2);

    // MCP caller authorized only for `a@example.com` must NOT see `team@example.com`.
    fixture.ctx.caller = Caller::mcp("a@example.com", "k1", vec!["a@example.com".into()]);
    let mcp_result = fixture
        .registry
        .execute("list_mailboxes", json!({}), &fixture.ctx)
        .await
        .unwrap();
    let mailboxes = mcp_result.as_array().unwrap();
    assert_eq!(mailboxes.len(), 1);
    assert_eq!(mailboxes[0]["email"], "a@example.com");

    // Inbound caller is denied privileged tools.
    fixture.ctx.caller = Caller::Inbound {
        mailbox_id: "a@example.com".into(),
    };
    for forbidden in ["list_mailboxes", "delete_email", "move_email", "save_skill"] {
        let err = fixture
            .registry
            .execute(forbidden, json!({}), &fixture.ctx)
            .await;
        assert!(
            matches!(err, Err(Error::PolicyDenied { .. })),
            "expected PolicyDenied for inbound {forbidden}"
        );
    }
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
            json!({"query":"needle","limit":1,"page":2}),
            &fixture.ctx,
        )
        .await
        .unwrap();
    let hits = result.as_array().unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["subject"], "Hit 1");
}

#[tokio::test]
async fn validates_required_arguments_and_integer_bounds() {
    let fixture = fixture(EmailAutomationSettings::default());
    let missing = fixture
        .registry
        .execute("get_email", json!({}), &fixture.ctx)
        .await;
    assert!(matches!(missing, Err(Error::InvalidArgument(msg)) if msg.contains("emailId")));

    let float_limit = fixture
        .registry
        .execute("list_emails", json!({"limit": 1.5}), &fixture.ctx)
        .await;
    assert!(matches!(float_limit, Err(Error::InvalidArgument(_))));

    let bad_folder = fixture
        .registry
        .execute(
            "move_email",
            json!({"emailId": "x", "folderId": "bogus"}),
            &fixture.ctx,
        )
        .await;
    assert!(matches!(bad_folder, Err(Error::InvalidArgument(_))));
}
