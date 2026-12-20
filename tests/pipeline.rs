//! Integration tests exercising the public API end-to-end with mocks.

use std::sync::Arc;

use agentic_inbox_pipeline::{
    agent::{AgentRunner, AgentServices, Caller, RecordingMailer, ToolContext, ToolRegistry},
    config::{AgentConfig, EmailAutomationSettings},
    llm::{Completion, MockTransport, RouterBuilder, ToolCall},
    observability::InMemoryMetrics,
    pipeline::{DraftVerifier, InboundEvent, InboundPipeline, InboundStatus, VerifyOptions},
    secrets::SecretString,
    security::injection::InjectionScanner,
    storage::{Email, InMemoryStore, MailboxStore},
    Error,
};
use serde_json::json;

struct Harness {
    store: Arc<InMemoryStore>,
    transport: Arc<MockTransport>,
    mailer: Arc<RecordingMailer>,
    pipeline: InboundPipeline,
}

async fn harness(auto_reply: bool) -> Harness {
    let store = Arc::new(InMemoryStore::with_default_config(SecretString::new(
        "test-key",
    )));
    let transport = Arc::new(MockTransport::new());
    let metrics = Arc::new(InMemoryMetrics::new());
    let router = Arc::new(
        RouterBuilder::new(store.clone(), transport.clone())
            .metrics(metrics.clone())
            .build(),
    );
    let scanner = Arc::new(InjectionScanner::new(
        router.clone(),
        AgentConfig::default(),
        metrics.clone(),
    ));
    let verifier = Arc::new(DraftVerifier::new(
        router.clone(),
        AgentConfig::default(),
        metrics.clone(),
    ));
    let mailer = Arc::new(RecordingMailer::new());
    let runner = Arc::new(AgentRunner::new(
        router,
        ToolRegistry::default(),
        AgentServices {
            mailbox: store.clone(),
            settings_store: store.clone(),
            verifier: verifier.clone(),
            mailer: mailer.clone(),
        },
        AgentConfig::default(),
        metrics.clone(),
    ));
    store
        .seed_mailbox_settings(
            "owner@example.com",
            json!({
                "aiEmail": {"autoReplyOnIncoming": auto_reply}
            }),
        )
        .await;
    let pipeline = InboundPipeline::new(
        scanner,
        verifier,
        runner,
        store.clone(),
        store.clone(),
        store.clone(),
        metrics,
        AgentConfig::default(),
    );
    Harness {
        store,
        transport,
        mailer,
        pipeline,
    }
}

async fn seed_message(store: &InMemoryStore) {
    let mut email = Email::new(
        "owner@example.com",
        "Please help",
        "<p>Hello, can you help me?</p>",
    );
    email.id = "msg-1".into();
    email.thread_id = "thread-1".into();
    email.sender = "client@example.net".into();
    store.seed_email(email).await;
}

fn event() -> InboundEvent {
    InboundEvent {
        mailbox_id: "owner@example.com".into(),
        email_id: "msg-1".into(),
        sender: "client@example.net".into(),
        subject: "Please help".into(),
        thread_id: "thread-1".into(),
    }
}

#[tokio::test]
async fn auto_reply_permission_allows_send_and_saves_sent_copy() {
    let harness = harness(true).await;
    seed_message(&harness.store).await;

    harness
        .transport
        .push(Completion {
            text: "NO".into(),
            ..Default::default()
        })
        .await;
    harness
        .transport
        .push(Completion {
            tool_calls: vec![ToolCall {
                id: "c".into(),
                name: "send_reply".into(),
                arguments: json!({
                    "originalEmailId": "msg-1",
                    "to": "client@example.net",
                    "subject": "Re: Please help",
                    "body": "Hello, yes I can help. Let me know what you need.",
                }),
            }],
            ..Default::default()
        })
        .await;
    harness
        .transport
        .push(Completion {
            text: "Hello, yes I can help. Let me know what you need.".into(),
            ..Default::default()
        })
        .await; // verifier
    harness
        .transport
        .push(Completion {
            text: "Reply sent.".into(),
            ..Default::default()
        })
        .await;

    let outcome = harness.pipeline.handle(event()).await.unwrap();
    assert_eq!(outcome.status, InboundStatus::AutoReplyProcessed);
    assert_eq!(harness.mailer.sent().await.len(), 1);
    assert_eq!(
        harness
            .store
            .list_emails("owner@example.com", "sent", 10, 1)
            .await
            .unwrap()
            .len(),
        1
    );
}

#[tokio::test]
async fn disabled_permission_blocks_send_even_when_model_requests_it() {
    let harness = harness(false).await;
    seed_message(&harness.store).await;

    harness
        .transport
        .push(Completion {
            text: "NO".into(),
            ..Default::default()
        })
        .await;
    harness
        .transport
        .push(Completion {
            tool_calls: vec![ToolCall {
                id: "c".into(),
                name: "send_reply".into(),
                arguments: json!({
                    "originalEmailId": "msg-1", "to": "client@example.net",
                    "subject": "Re: Please help", "body": "This must not be sent.",
                }),
            }],
            ..Default::default()
        })
        .await;
    harness
        .transport
        .push(Completion {
            text: "Cannot send; permission disabled.".into(),
            ..Default::default()
        })
        .await;

    let outcome = harness.pipeline.handle(event()).await.unwrap();
    assert_eq!(outcome.status, InboundStatus::NoAction);
    assert!(harness.mailer.sent().await.is_empty());
    assert!(harness
        .store
        .list_emails("owner@example.com", "draft", 10, 1)
        .await
        .unwrap()
        .is_empty());
}

#[tokio::test]
async fn tool_registry_is_the_only_send_boundary() {
    let store = Arc::new(InMemoryStore::with_default_config(SecretString::new("k")));
    let verifier = Arc::new(DraftVerifier::new(
        Arc::new(RouterBuilder::new(store.clone(), Arc::new(MockTransport::new())).build()),
        AgentConfig::default(),
        Arc::new(()),
    ));
    let mailer = Arc::new(RecordingMailer::new());
    let ctx = ToolContext {
        caller: Caller::mcp(
            "owner@example.com",
            "aib_live_key",
            vec!["owner@example.com".into()],
        ),
        settings: EmailAutomationSettings::default(),
        mailbox: store.clone(),
        settings_store: store.clone(),
        verifier,
        mailer: mailer.clone(),
    };
    let result = ToolRegistry::default()
        .execute(
            "send_reply",
            json!({"originalEmailId":"x","to":"a@b.com","subject":"s","body":"body"}),
            &ctx,
        )
        .await;
    assert!(matches!(result, Err(Error::PolicyDenied { .. })));
    assert!(mailer.sent().await.is_empty());
}

#[tokio::test]
async fn verifier_deterministically_removes_agent_artifacts() {
    let store = Arc::new(InMemoryStore::with_default_config(SecretString::new("k")));
    let verifier = DraftVerifier::new(
        Arc::new(RouterBuilder::new(store, Arc::new(MockTransport::new())).build()),
        AgentConfig::default(),
        Arc::new(()),
    );
    let result = verifier.verify(
        "Hello, the attached document looks good.\nDrafted via draft_reply to email f17c9a14-1234\nBest, Sam",
        VerifyOptions::default(),
    ).await;
    assert!(result.verified);
    assert!(!result.body.contains("Drafted via"));
    assert!(result.body.contains("attached document"));
    assert_eq!(result.output_hash.len(), 16);
}
