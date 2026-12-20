//! Combined transport routing external providers to [`HttpTransport`] and
//! `ProviderKind::Builtin` models to Cloudflare Workers AI REST API.

use std::time::Duration;

use async_trait::async_trait;
use reqwest::redirect::Policy;
use serde_json::{json, Value};

use crate::{
    config::{LlmProvider, ProviderKind},
    error::{Error, Result, RetryClass},
    llm::{
        Completion, CompletionRequest, HttpTransport, ModelTransport, Role, TokenUsage, ToolCall,
    },
    secrets::SecretString,
    security::redact,
};

#[derive(Clone)]
pub struct RoutingTransport {
    http: HttpTransport,
    cf_client: reqwest::Client,
    cf_account_id: Option<String>,
    cf_api_token: Option<SecretString>,
}

impl std::fmt::Debug for RoutingTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RoutingTransport")
            .field("workers_ai_configured", &self.cf_account_id.is_some())
            .finish()
    }
}

impl RoutingTransport {
    pub fn new(
        http: HttpTransport,
        cf_account_id: Option<String>,
        cf_api_token: Option<SecretString>,
    ) -> Self {
        let cf_client = reqwest::Client::builder()
            .redirect(Policy::none())
            .connect_timeout(Duration::from_secs(10))
            .build()
            .expect("reqwest client");
        Self {
            http,
            cf_client,
            cf_account_id,
            cf_api_token,
        }
    }

    async fn call_workers_ai(
        &self,
        provider: &LlmProvider,
        request: &CompletionRequest,
    ) -> Result<Completion> {
        let (Some(account_id), Some(token)) = (&self.cf_account_id, &self.cf_api_token) else {
            return Err(Error::Provider {
                provider: provider.id.clone(),
                model: request.model.clone(),
                message: "Workers AI fallback not configured (set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN)".into(),
                class: RetryClass::Permanent,
                status: None,
            });
        };
        let url = format!(
            "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{}",
            request.model
        );
        let mut messages = Vec::new();
        if let Some(system) = &request.system {
            messages.push(json!({"role": "system", "content": system}));
        }
        for msg in &request.messages {
            messages.push(match msg.role {
                Role::Tool => json!({
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id.clone().unwrap_or_default(),
                    "content": msg.content,
                }),
                Role::Assistant if !msg.tool_calls.is_empty() => {
                    let calls: Vec<Value> = msg
                        .tool_calls
                        .iter()
                        .map(|c| {
                            json!({
                                "id": c.id,
                                "type": "function",
                                "function": {
                                    "name": c.name,
                                    "arguments": serde_json::to_string(&c.arguments).unwrap_or_else(|_| "{}".into()),
                                }
                            })
                        })
                        .collect();
                    json!({"role": "assistant", "content": msg.content, "tool_calls": calls})
                }
                _ => json!({"role": msg.role.as_str(), "content": msg.content}),
            });
        }
        let mut body = json!({ "messages": messages });
        if !request.tools.is_empty() {
            body["tools"] = json!(request
                .tools
                .iter()
                .map(|t| json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                }))
                .collect::<Vec<_>>());
        }
        if let Some(t) = request.temperature {
            body["temperature"] = json!(t);
        }
        if let Some(max) = request.max_tokens {
            body["max_tokens"] = json!(max);
        }

        let response = self
            .cf_client
            .post(url)
            .bearer_auth(token.expose())
            .json(&body)
            .send()
            .await
            .map_err(|e| Error::Provider {
                provider: provider.id.clone(),
                model: request.model.clone(),
                message: format!("workers ai transport error: {}", redact(&e.to_string())),
                class: RetryClass::Transient,
                status: None,
            })?;
        let status = response.status();
        let raw = response.text().await.map_err(|e| Error::Provider {
            provider: provider.id.clone(),
            model: request.model.clone(),
            message: format!("workers ai read failed: {}", redact(&e.to_string())),
            class: RetryClass::Transient,
            status: Some(status.as_u16()),
        })?;
        if !status.is_success() {
            let class = match status.as_u16() {
                429 => RetryClass::RateLimited,
                408 | 500..=599 => RetryClass::Transient,
                _ => RetryClass::Permanent,
            };
            return Err(Error::Provider {
                provider: provider.id.clone(),
                model: request.model.clone(),
                message: format!(
                    "Workers AI HTTP {}: {}",
                    status.as_u16(),
                    redact(&raw.chars().take(500).collect::<String>())
                ),
                class,
                status: Some(status.as_u16()),
            });
        }
        let value: Value = serde_json::from_str(&raw).map_err(|e| Error::Provider {
            provider: provider.id.clone(),
            model: request.model.clone(),
            message: format!("invalid Workers AI JSON: {}", redact(&e.to_string())),
            class: RetryClass::Permanent,
            status: Some(status.as_u16()),
        })?;
        parse_workers_ai_response(&value).map_err(|e| Error::Provider {
            provider: provider.id.clone(),
            model: request.model.clone(),
            message: e.to_string(),
            class: RetryClass::Permanent,
            status: Some(status.as_u16()),
        })
    }
}

fn parse_workers_ai_response(value: &Value) -> Result<Completion> {
    let result = value.get("result").unwrap_or(value);
    // Support both native `{ response, tool_calls }` and OpenAI-style `{ choices: [...] }`.
    if let Some(choice) = result
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
    {
        let msg = choice
            .get("message")
            .ok_or_else(|| Error::Parse("Workers AI choice missing message".into()))?;
        let text = msg
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mut tool_calls = Vec::new();
        if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
            for call in calls {
                let func = call.get("function");
                let name = func
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                if name.is_empty() {
                    continue;
                }
                let args = match func.and_then(|f| f.get("arguments")) {
                    Some(Value::String(s)) if !s.trim().is_empty() => serde_json::from_str(s)
                        .map_err(|e| Error::Parse(format!("invalid tool args: {e}")))?,
                    Some(obj @ Value::Object(_)) => obj.clone(),
                    _ => json!({}),
                };
                tool_calls.push(ToolCall {
                    id: call
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    name,
                    arguments: args,
                });
            }
        }
        return Ok(Completion {
            text,
            tool_calls,
            finish_reason: choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            usage: TokenUsage::default(),
        });
    }
    let text = result
        .get("response")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let mut tool_calls = Vec::new();
    if let Some(calls) = result.get("tool_calls").and_then(Value::as_array) {
        for (idx, call) in calls.iter().enumerate() {
            let name = call
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if name.is_empty() {
                continue;
            }
            let arguments = call.get("arguments").cloned().unwrap_or_else(|| json!({}));
            tool_calls.push(ToolCall {
                id: format!("cf_{idx}"),
                name,
                arguments,
            });
        }
    }
    Ok(Completion {
        text,
        tool_calls,
        finish_reason: "stop".into(),
        usage: TokenUsage::default(),
    })
}

#[async_trait]
impl ModelTransport for RoutingTransport {
    async fn complete(
        &self,
        provider: &LlmProvider,
        api_key: Option<&SecretString>,
        request: &CompletionRequest,
    ) -> Result<Completion> {
        if provider.kind == ProviderKind::Builtin {
            self.call_workers_ai(provider, request).await
        } else {
            self.http.complete(provider, api_key, request).await
        }
    }
}
