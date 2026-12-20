//! Agent loop: model → tools → model, with budgets and observable events.

use std::sync::Arc;

use serde_json::json;
use tokio::sync::mpsc;

use crate::{
    config::{AgentConfig, EmailAutomationSettings, LlmRole},
    error::{Error, Result},
    llm::{CompletionRequest, Message, RoleRouter},
    observability::{Decision, Metrics},
    pipeline::DraftVerifier,
    security::redact,
    storage::{MailboxStore, SettingsStore},
};

use super::{
    policy::Caller,
    tools::{MailTransport, ToolContext, ToolRegistry},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    Completed,
    MaxSteps,
}

#[derive(Debug, Clone)]
pub struct AgentRequest {
    pub role: LlmRole,
    pub system: String,
    pub messages: Vec<Message>,
    pub caller: Caller,
    pub settings: EmailAutomationSettings,
    pub max_steps: usize,
}

impl AgentRequest {
    pub fn chat(
        messages: Vec<Message>,
        caller: Caller,
        system: String,
        settings: EmailAutomationSettings,
    ) -> Self {
        Self {
            role: LlmRole::Chat,
            system,
            messages,
            caller,
            settings,
            max_steps: 5,
        }
    }

    pub fn inbound(
        messages: Vec<Message>,
        caller: Caller,
        system: String,
        settings: EmailAutomationSettings,
    ) -> Self {
        Self {
            role: LlmRole::Draft,
            system,
            messages,
            caller,
            settings,
            max_steps: 5,
        }
    }
}

/// Whether a tool call actually succeeded. A denied or failed send must never
/// be reported as a completed send just because the model requested it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolOutcome {
    pub name: String,
    pub success: bool,
    pub error: Option<String>,
    pub draft_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AgentOutcome {
    pub text: String,
    pub steps: usize,
    pub tool_calls: Vec<String>,
    pub tool_results: Vec<ToolOutcome>,
    pub stop_reason: StopReason,
    pub model: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentEventKind {
    ToolCall,
    ToolResult,
    FinalText,
}

#[derive(Debug, Clone)]
pub struct AgentEvent {
    pub step: usize,
    pub kind: AgentEventKind,
    pub name: String,
    pub preview: String,
}

/// External services used by tools. Grouping them makes the runner easy to
/// construct in tests and keeps `AgentRequest` pure data.
#[derive(Debug, Clone)]
pub struct AgentServices {
    pub mailbox: Arc<dyn MailboxStore>,
    pub settings_store: Arc<dyn SettingsStore>,
    pub verifier: Arc<DraftVerifier>,
    pub mailer: Arc<dyn MailTransport>,
}

#[derive(Debug, Clone)]
pub struct AgentRunner {
    router: Arc<RoleRouter>,
    registry: ToolRegistry,
    services: AgentServices,
    config: AgentConfig,
    metrics: Arc<dyn Metrics>,
}

impl AgentRunner {
    pub fn new(
        router: Arc<RoleRouter>,
        registry: ToolRegistry,
        services: AgentServices,
        config: AgentConfig,
        metrics: Arc<dyn Metrics>,
    ) -> Self {
        Self {
            router,
            registry,
            services,
            config,
            metrics,
        }
    }

    pub fn registry(&self) -> &ToolRegistry {
        &self.registry
    }

    pub async fn run(&self, request: AgentRequest) -> Result<AgentOutcome> {
        self.run_inner(request, None).await
    }

    /// Same as [`Self::run`], but emits tool/text events on `events`.
    pub async fn run_streaming(
        &self,
        request: AgentRequest,
        events: mpsc::Sender<AgentEvent>,
    ) -> Result<AgentOutcome> {
        self.run_inner(request, Some(events)).await
    }

    async fn run_inner(
        &self,
        request: AgentRequest,
        events: Option<mpsc::Sender<AgentEvent>>,
    ) -> Result<AgentOutcome> {
        let mailbox_id = request.caller.mailbox_id().to_string();

        // Per-mailbox LLM budget. One slot is reserved per agent turn; scanners
        // and verifiers are short, bounded calls and are not counted here.
        if let Some(reason) = self
            .services
            .mailbox
            .check_llm_rate_limit(&mailbox_id)
            .await?
        {
            self.record(&mailbox_id, "rate_limited", &redact(&reason))
                .await;
            return Err(Error::RateLimited(reason));
        }

        let ctx = ToolContext {
            caller: request.caller.clone(),
            settings: request.settings,
            mailbox: self.services.mailbox.clone(),
            settings_store: self.services.settings_store.clone(),
            verifier: self.services.verifier.clone(),
            mailer: self.services.mailer.clone(),
        };
        let specs = self.registry.specs_for(&request.caller, &request.settings);
        let max_steps = request.max_steps.min(self.config.max_steps).max(1);
        const MAX_TOOL_RESULT_CHARS: usize = 12_000;
        let mut messages = request.messages;
        let mut tool_calls = Vec::new();
        let mut tool_results = Vec::new();
        let mut model = None;
        let mut text = String::new();
        let mut seen_call_ids = std::collections::HashSet::new();

        for step in 1..=max_steps {
            let mut completion_request = CompletionRequest::new(messages.clone())
                .with_system(request.system.clone())
                .with_tools(specs.clone());
            completion_request.temperature = Some(0.2);
            completion_request.max_tokens = Some(4096);

            let routed = self
                .router
                .complete(request.role, completion_request)
                .await?;
            model = Some(routed.model.clone());
            let completion = routed.completion;
            text = completion.text.clone();

            if completion.tool_calls.is_empty() {
                emit(
                    &events,
                    AgentEvent {
                        step,
                        kind: AgentEventKind::FinalText,
                        name: "assistant".into(),
                        preview: crate::security::preview_untrusted(&text, 160),
                    },
                )
                .await;
                self.record(&mailbox_id, "completed", &model_label(&routed.model))
                    .await;
                return Ok(AgentOutcome {
                    text,
                    steps: step,
                    tool_calls,
                    tool_results,
                    stop_reason: StopReason::Completed,
                    model: routed.model.into(),
                });
            }

            // Ensure every tool call ID is non-empty and unique across the turn
            // so strict providers (Anthropic, OpenAI) accept tool_result pairs.
            let mut normalized_calls = Vec::with_capacity(completion.tool_calls.len());
            for (idx, mut call) in completion.tool_calls.into_iter().enumerate() {
                if call.id.trim().is_empty() || !seen_call_ids.insert(call.id.clone()) {
                    call.id = format!("call_{step}_{idx}");
                    seen_call_ids.insert(call.id.clone());
                }
                normalized_calls.push(call);
            }

            // Preserve assistant tool calls so the provider can pair the
            // following tool-result messages with the right call IDs.
            messages.push(Message {
                role: crate::llm::Role::Assistant,
                content: completion.text.clone(),
                tool_call_id: None,
                tool_calls: normalized_calls.clone(),
            });

            for call in &normalized_calls {
                tool_calls.push(call.name.clone());
                emit(
                    &events,
                    AgentEvent {
                        step,
                        kind: AgentEventKind::ToolCall,
                        name: call.name.clone(),
                        preview: crate::security::preview_untrusted(
                            &call.arguments.to_string(),
                            160,
                        ),
                    },
                )
                .await;
                let value = self
                    .registry
                    .execute(&call.name, call.arguments.clone(), &ctx)
                    .await;
                let (result_text, success, error, draft_id) = match value {
                    Ok(value) => {
                        let error = value.get("error").and_then(|v| {
                            v.as_str()
                                .map(str::to_string)
                                .or_else(|| Some(v.to_string()))
                        });
                        let ok_false = value.get("ok").and_then(|v| v.as_bool()) == Some(false);
                        let success = error.is_none() && !ok_false;
                        let draft_id = value
                            .get("draftId")
                            .and_then(|v| v.as_str())
                            .map(str::to_string);
                        let mut serialized = value.to_string();
                        if serialized.chars().count() > MAX_TOOL_RESULT_CHARS {
                            let truncated: String =
                                serialized.chars().take(MAX_TOOL_RESULT_CHARS).collect();
                            serialized = json!({
                                "truncated": true,
                                "preview": truncated,
                            })
                            .to_string();
                        }
                        (serialized, success, error, draft_id)
                    }
                    Err(err) => {
                        let message = redact(&err.to_string());
                        tracing::debug!(
                            mailbox_id = %mailbox_id,
                            tool = %call.name,
                            error = %message,
                            "tool execution returned error"
                        );
                        (
                            json!({"error": message}).to_string(),
                            false,
                            Some(message),
                            None,
                        )
                    }
                };
                tool_results.push(ToolOutcome {
                    name: call.name.clone(),
                    success,
                    error,
                    draft_id,
                });
                emit(
                    &events,
                    AgentEvent {
                        step,
                        kind: AgentEventKind::ToolResult,
                        name: call.name.clone(),
                        preview: crate::security::preview_untrusted(&result_text, 160),
                    },
                )
                .await;
                messages.push(Message::tool_result(&call.id, result_text));
            }
        }

        tracing::warn!(mailbox_id = %mailbox_id, steps = max_steps, "agent reached max_steps");
        self.record(&mailbox_id, "max_steps", &model.clone().unwrap_or_default())
            .await;
        Ok(AgentOutcome {
            text,
            steps: max_steps,
            tool_calls,
            tool_results,
            stop_reason: StopReason::MaxSteps,
            model,
        })
    }

    async fn record(&self, mailbox_id: &str, outcome: &str, reason: &str) {
        self.metrics.counter("agent.run", 1).await;
        self.metrics
            .decision(Decision {
                stage: "agent".into(),
                outcome: outcome.to_string(),
                reason: reason.to_string(),
                mailbox_id: Some(mailbox_id.to_string()),
            })
            .await;
    }
}

fn model_label(model: &str) -> String {
    redact(model).chars().take(80).collect()
}

async fn emit(events: &Option<mpsc::Sender<AgentEvent>>, event: AgentEvent) {
    if let Some(tx) = events {
        let _ = tx.send(event).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::AgentConfig as Cfg,
        llm::{Completion, MockTransport, RouterBuilder, ToolCall},
        observability::InMemoryMetrics,
        secrets::SecretString,
        storage::{InMemoryStore, MailboxStore},
    };

    struct Fixture {
        runner: AgentRunner,
        transport: Arc<MockTransport>,
        events_tx: mpsc::Sender<AgentEvent>,
        events_rx: mpsc::Receiver<AgentEvent>,
        _store: Arc<InMemoryStore>,
    }

    fn fixture() -> Fixture {
        let store = Arc::new(InMemoryStore::with_default_config(SecretString::new("k")));
        let transport = Arc::new(MockTransport::new());
        let router = Arc::new(RouterBuilder::new(store.clone(), transport.clone()).build());
        let verifier = Arc::new(DraftVerifier::new(
            router.clone(),
            Cfg::default(),
            Arc::new(()),
        ));
        let mailer = Arc::new(crate::agent::tools::RecordingMailer::new());
        let services = AgentServices {
            mailbox: store.clone(),
            settings_store: store.clone(),
            verifier,
            mailer,
        };
        let metrics = Arc::new(InMemoryMetrics::new());
        let runner = AgentRunner::new(
            router,
            ToolRegistry::default(),
            services,
            Cfg::default(),
            metrics,
        );
        let (tx, rx) = mpsc::channel(32);
        Fixture {
            runner,
            transport,
            events_tx: tx,
            events_rx: rx,
            _store: store,
        }
    }

    fn request(max_steps: usize) -> AgentRequest {
        AgentRequest {
            role: LlmRole::Chat,
            system: "You are an email assistant".into(),
            messages: vec![Message::user("list my emails")],
            caller: Caller::Chat {
                mailbox_id: "a@example.com".into(),
            },
            settings: EmailAutomationSettings::default(),
            max_steps,
        }
    }

    #[tokio::test]
    async fn executes_tool_calls_then_returns_final_text() {
        let mut fixture = fixture();
        fixture
            .transport
            .push(Completion {
                text: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call-1".into(),
                    name: "list_emails".into(),
                    arguments: json!({"folder":"inbox","limit":5,"page":1}),
                }],
                ..Default::default()
            })
            .await;
        fixture
            .transport
            .push(Completion {
                text: "You have no new mail.".into(),
                ..Default::default()
            })
            .await;

        let outcome = fixture
            .runner
            .run_streaming(request(5), fixture.events_tx.clone())
            .await
            .unwrap();
        assert_eq!(outcome.stop_reason, StopReason::Completed);
        assert_eq!(outcome.text, "You have no new mail.");
        assert_eq!(outcome.tool_calls, vec!["list_emails"]);
        assert_eq!(outcome.steps, 2);

        let mut events = Vec::new();
        while let Ok(event) = fixture.events_rx.try_recv() {
            events.push(event.name);
        }
        assert!(events.contains(&"list_emails".to_string()));
        assert!(events.contains(&"assistant".to_string()));
    }

    #[tokio::test]
    async fn stops_at_the_step_budget() {
        let fixture = fixture();
        for _ in 0..3 {
            fixture
                .transport
                .push(Completion {
                    tool_calls: vec![ToolCall {
                        id: "c".into(),
                        name: "list_emails".into(),
                        arguments: json!({}),
                    }],
                    ..Default::default()
                })
                .await;
        }
        let outcome = fixture.runner.run(request(3)).await.unwrap();
        assert_eq!(outcome.stop_reason, StopReason::MaxSteps);
        assert_eq!(outcome.steps, 3);
    }

    #[tokio::test]
    async fn denial_is_reported_as_a_tool_error_not_a_hard_failure() {
        let fixture = fixture();
        fixture
            .transport
            .push(Completion {
                tool_calls: vec![ToolCall {
                    id: "c".into(),
                    name: "send_email".into(),
                    arguments: json!({"to":"b@example.com","subject":"hi","body":"hello"}),
                }],
                ..Default::default()
            })
            .await;
        fixture
            .transport
            .push(Completion {
                text: "Sending is disabled.".into(),
                ..Default::default()
            })
            .await;
        let mut req = request(5);
        req.messages = vec![Message::user("send an email")];
        let outcome = fixture.runner.run(req).await.unwrap();
        assert_eq!(outcome.text, "Sending is disabled.");
        assert_eq!(outcome.tool_calls, vec!["send_email"]);
        assert!(!outcome.tool_results[0].success);
        assert!(outcome.tool_results[0].error.is_some());
    }

    #[tokio::test]
    async fn rate_limited_mailbox_is_rejected_before_calling_a_model() {
        let fixture = fixture();
        for _ in 0..200 {
            assert!(fixture
                ._store
                .check_llm_rate_limit("a@example.com")
                .await
                .unwrap()
                .is_none());
        }

        let err = fixture.runner.run(request(1)).await.unwrap_err();
        assert!(matches!(err, Error::RateLimited(_)));
        assert_eq!(fixture.transport.call_count().await, 0);
    }
}
