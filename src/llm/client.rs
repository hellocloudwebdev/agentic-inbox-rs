//! Model transport: HTTP providers plus a scriptable mock for tests.

use std::{collections::HashMap, sync::Arc, time::Duration};

use async_trait::async_trait;
use reqwest::Url;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use crate::{
    clock::Instant,
    config::{LlmProvider, ProviderKind},
    error::{Error, Result, RetryClass},
    secrets::SecretString,
    security::{
        redact,
        url::{validate_and_resolve_provider_url, DnsResolver, TokioDnsResolver, UrlPolicy},
    },
};

use super::types::{Completion, CompletionRequest, Role, ToolCall};

const VALIDATED_URL_TTL: Duration = Duration::from_secs(60);
const MAX_VALIDATED_URLS: usize = 128;
const MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
pub trait ModelTransport: Send + Sync + std::fmt::Debug {
    /// Execute one completion against a specific provider with an already
    /// resolved credential. The router handles timeouts, retries and fallback.
    async fn complete(
        &self,
        provider: &LlmProvider,
        api_key: Option<&SecretString>,
        request: &CompletionRequest,
    ) -> Result<Completion>;
}

#[derive(Debug, Clone)]
struct PinnedProvider {
    url: Url,
    client: reqwest::Client,
    expires_at: Instant,
}

#[derive(Debug, Clone)]
pub struct HttpTransport {
    resolver: Arc<dyn DnsResolver>,
    policy: UrlPolicy,
    validated: Arc<RwLock<HashMap<String, PinnedProvider>>>,
}

impl Default for HttpTransport {
    fn default() -> Self {
        Self::new(UrlPolicy::default(), Arc::new(TokioDnsResolver))
    }
}

impl HttpTransport {
    pub fn new(policy: UrlPolicy, resolver: Arc<dyn DnsResolver>) -> Self {
        Self {
            resolver,
            policy,
            validated: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    async fn pinned(&self, provider: &LlmProvider) -> Result<(Url, reqwest::Client)> {
        if let Some(entry) = self.validated.read().await.get(&provider.base_url) {
            if Instant::now() < entry.expires_at {
                return Ok((entry.url.clone(), entry.client.clone()));
            }
        }
        let (parsed, ips) = validate_and_resolve_provider_url(
            &provider.base_url,
            &self.policy,
            self.resolver.as_ref(),
        )
        .await?;
        let url = Url::parse(parsed.as_str())
            .map_err(|e| Error::UnsafeUrl(format!("validated URL could not be parsed: {e}")))?;
        #[cfg(not(target_arch = "wasm32"))]
        let client = {
            let host = url
                .host_str()
                .ok_or_else(|| Error::UnsafeUrl("validated URL has no host".into()))?
                .trim_start_matches('[')
                .trim_end_matches(']')
                .to_string();
            let addrs: Vec<std::net::SocketAddr> = ips
                .into_iter()
                .map(|ip| std::net::SocketAddr::new(ip, 443))
                .collect();
            // No redirects and pinned resolved addresses: prevent both redirect
            // credential leaks and DNS-rebinding TOCTOU windows.
            let mut builder = reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(HTTP_CONNECT_TIMEOUT);
            if !addrs.is_empty() && host.parse::<std::net::IpAddr>().is_err() {
                builder = builder.resolve_to_addrs(&host, &addrs);
            }
            builder
                .build()
                .map_err(|e| Error::Config(format!("failed to build HTTP client: {e}")))?
        };
        #[cfg(target_arch = "wasm32")]
        let client = {
            let _ = ips;
            reqwest::Client::new()
        };
        let mut cache = self.validated.write().await;
        if cache.len() >= MAX_VALIDATED_URLS {
            let now = Instant::now();
            cache.retain(|_, v| now < v.expires_at);
            if cache.len() >= MAX_VALIDATED_URLS {
                cache.clear();
            }
        }
        cache.insert(
            provider.base_url.clone(),
            PinnedProvider {
                url: url.clone(),
                client: client.clone(),
                expires_at: Instant::now() + VALIDATED_URL_TTL,
            },
        );
        Ok((url, client))
    }
}

#[cfg(not(target_arch = "wasm32"))]
async fn read_body_bounded(
    mut response: reqwest::Response,
    provider: &LlmProvider,
    model: &str,
    status: u16,
) -> Result<String> {
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|e| {
        provider_error(
            provider,
            model,
            format!("response read failed: {}", redact(&e.to_string())),
            Some(status),
            RetryClass::Transient,
        )
    })? {
        if bytes.len().saturating_add(chunk.len()) > MAX_RESPONSE_BYTES {
            return Err(provider_error(
                provider,
                model,
                format!("provider response exceeded {MAX_RESPONSE_BYTES} bytes"),
                Some(status),
                RetryClass::Permanent,
            ));
        }
        bytes.extend_from_slice(&chunk);
    }
    String::from_utf8(bytes).map_err(|e| {
        provider_error(
            provider,
            model,
            format!("invalid UTF-8 response: {}", redact(&e.to_string())),
            Some(status),
            RetryClass::Permanent,
        )
    })
}

#[cfg(target_arch = "wasm32")]
async fn read_body_bounded(
    response: reqwest::Response,
    provider: &LlmProvider,
    model: &str,
    status: u16,
) -> Result<String> {
    let bytes = response.bytes().await.map_err(|e| {
        provider_error(
            provider,
            model,
            format!("response read failed: {}", redact(&e.to_string())),
            Some(status),
            RetryClass::Transient,
        )
    })?;
    if bytes.len() > MAX_RESPONSE_BYTES {
        return Err(provider_error(
            provider,
            model,
            format!("provider response exceeded {MAX_RESPONSE_BYTES} bytes"),
            Some(status),
            RetryClass::Permanent,
        ));
    }
    String::from_utf8(bytes.to_vec()).map_err(|e| {
        provider_error(
            provider,
            model,
            format!("invalid UTF-8 response: {}", redact(&e.to_string())),
            Some(status),
            RetryClass::Permanent,
        )
    })
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl ModelTransport for HttpTransport {
    async fn complete(
        &self,
        provider: &LlmProvider,
        api_key: Option<&SecretString>,
        request: &CompletionRequest,
    ) -> Result<Completion> {
        if provider.kind == ProviderKind::Builtin {
            return Err(Error::Config(
                "built-in models require a registered local transport".into(),
            ));
        }
        let api_key = api_key.ok_or_else(|| Error::Config("provider API key is missing".into()))?;
        // Validate that the configured model is allowed for this provider.
        if !provider.models.iter().any(|m| m == &request.model) {
            return Err(Error::Config(format!(
                "model '{}' is not in provider '{}' model list",
                request.model, provider.id
            )));
        }

        let (base, client) = self.pinned(provider).await?;
        let url = endpoint(&base, provider.kind)?;
        let body = match provider.kind {
            ProviderKind::Anthropic => anthropic_body(request),
            ProviderKind::OpenAiResponses => responses_body(request),
            _ => openai_body(request),
        };

        let mut builder = client.post(url.clone());
        match provider.kind {
            ProviderKind::Anthropic => {
                builder = builder
                    .header("x-api-key", api_key.expose())
                    .header("anthropic-version", "2023-06-01");
            }
            _ => {
                builder = builder.bearer_auth(api_key.expose());
            }
        }

        let response = builder.json(&body).send().await.map_err(|e| {
            provider_error(
                provider,
                &request.model,
                format!("transport error: {}", redact(&e.to_string())),
                None,
                RetryClass::Transient,
            )
        })?;

        let status = response.status();
        let raw = read_body_bounded(response, provider, &request.model, status.as_u16()).await?;

        if !status.is_success() {
            let message = extract_error_message(&raw);
            let class = classify_status(status.as_u16());
            return Err(provider_error(
                provider,
                &request.model,
                format!("HTTP {}: {}", status.as_u16(), redact(&message)),
                Some(status.as_u16()),
                class,
            ));
        }

        let value: Value = serde_json::from_str(&raw).map_err(|e| {
            provider_error(
                provider,
                &request.model,
                format!("invalid provider JSON: {}", redact(&e.to_string())),
                Some(status.as_u16()),
                RetryClass::Permanent,
            )
        })?;

        let completion = match provider.kind {
            ProviderKind::Anthropic => parse_anthropic(&value),
            ProviderKind::OpenAiResponses => parse_responses(&value),
            _ => parse_openai(&value),
        }
        .map_err(|e| {
            provider_error(
                provider,
                &request.model,
                e.to_string(),
                Some(status.as_u16()),
                RetryClass::Permanent,
            )
        })?;

        Ok(completion)
    }
}

fn endpoint(base: &Url, kind: ProviderKind) -> Result<Url> {
    let base_path = base.path().trim_end_matches('/');
    let path = match kind {
        ProviderKind::Anthropic => {
            if base_path.ends_with("/v1/messages") {
                base_path.to_string()
            } else if base_path.ends_with("/v1") {
                format!("{base_path}/messages")
            } else {
                format!("{base_path}/v1/messages")
            }
        }
        ProviderKind::OpenAiResponses => {
            if base_path.ends_with("/responses") {
                base_path.to_string()
            } else if base_path.is_empty() {
                "/v1/responses".to_string()
            } else {
                format!("{base_path}/responses")
            }
        }
        _ => {
            if base_path.ends_with("/chat/completions") {
                base_path.to_string()
            } else if base_path.is_empty() {
                "/v1/chat/completions".to_string()
            } else {
                format!("{base_path}/chat/completions")
            }
        }
    };
    let mut url = base.clone();
    url.set_path(&path);
    Ok(url)
}

fn openai_messages(request: &CompletionRequest) -> Vec<Value> {
    let mut out = Vec::new();
    if let Some(system) = &request.system {
        out.push(json!({"role": "system", "content": system}));
    }
    for message in &request.messages {
        out.push(match message.role {
            Role::Tool => json!({
                "role": "tool",
                "tool_call_id": message.tool_call_id.clone().unwrap_or_default(),
                "content": message.content,
            }),
            Role::Assistant if !message.tool_calls.is_empty() => {
                let calls: Vec<Value> = message.tool_calls.iter().map(|call| json!({
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": serde_json::to_string(&call.arguments).unwrap_or_default(),
                    },
                })).collect();
                json!({"role": "assistant", "content": message.content, "tool_calls": calls})
            }
            _ => json!({"role": message.role.as_str(), "content": message.content}),
        });
    }
    out
}

fn openai_tools(request: &CompletionRequest) -> Vec<Value> {
    request
        .tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            })
        })
        .collect()
}

fn openai_body(request: &CompletionRequest) -> Value {
    let mut body = json!({
        "model": request.model,
        "messages": openai_messages(request),
    });
    if !request.tools.is_empty() {
        body["tools"] = json!(openai_tools(request));
    }
    if let Some(t) = request.temperature {
        body["temperature"] = json!(t);
    }
    if let Some(t) = request.max_tokens {
        body["max_tokens"] = json!(t);
    }
    body
}

fn responses_body(request: &CompletionRequest) -> Value {
    let mut instructions_parts: Vec<String> = Vec::new();
    if let Some(system) = &request.system {
        if !system.trim().is_empty() {
            instructions_parts.push(system.clone());
        }
    }
    let mut input: Vec<Value> = Vec::new();
    for message in &request.messages {
        match message.role {
            Role::System => {
                if !message.content.trim().is_empty() {
                    instructions_parts.push(message.content.clone());
                }
            }
            Role::Tool => {
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": message.tool_call_id.clone().unwrap_or_default(),
                    "output": message.content,
                }));
            }
            Role::Assistant if !message.tool_calls.is_empty() => {
                if !message.content.is_empty() {
                    input.push(json!({"role": "assistant", "content": message.content}));
                }
                for call in &message.tool_calls {
                    input.push(json!({
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".into()),
                    }));
                }
            }
            _ => {
                input.push(json!({"role": message.role.as_str(), "content": message.content}));
            }
        }
    }
    let mut body = json!({
        "model": request.model,
        "input": input,
    });
    if !instructions_parts.is_empty() {
        body["instructions"] = json!(instructions_parts.join("\n\n"));
    }
    if let Some(t) = request.temperature {
        body["temperature"] = json!(t);
    }
    if let Some(t) = request.max_tokens {
        body["max_output_tokens"] = json!(t);
    }
    if !request.tools.is_empty() {
        body["tools"] = json!(request
            .tools
            .iter()
            .map(|tool| json!({
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }))
            .collect::<Vec<_>>());
    }
    body
}

fn anthropic_body(request: &CompletionRequest) -> Value {
    let mut system_parts: Vec<String> = Vec::new();
    if let Some(system) = &request.system {
        if !system.trim().is_empty() {
            system_parts.push(system.clone());
        }
    }
    let mut messages: Vec<Value> = Vec::new();
    let mut pending_tool_results: Vec<Value> = Vec::new();
    let flush_tool_results = |messages: &mut Vec<Value>, pending: &mut Vec<Value>| {
        if !pending.is_empty() {
            messages.push(json!({
                "role": "user",
                "content": std::mem::take(pending),
            }));
        }
    };

    for message in &request.messages {
        match message.role {
            Role::System => {
                if !message.content.trim().is_empty() {
                    system_parts.push(message.content.clone());
                }
            }
            Role::Tool => {
                pending_tool_results.push(json!({
                    "type": "tool_result",
                    "tool_use_id": message.tool_call_id.clone().unwrap_or_default(),
                    "content": message.content,
                }));
            }
            Role::Assistant if !message.tool_calls.is_empty() => {
                flush_tool_results(&mut messages, &mut pending_tool_results);
                let mut content: Vec<Value> = Vec::new();
                if !message.content.is_empty() {
                    content.push(json!({"type": "text", "text": message.content}));
                }
                for call in &message.tool_calls {
                    content.push(json!({
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": call.arguments,
                    }));
                }
                messages.push(json!({"role": "assistant", "content": content}));
            }
            _ => {
                flush_tool_results(&mut messages, &mut pending_tool_results);
                if message.content.is_empty() && message.role == Role::Assistant {
                    continue;
                }
                messages.push(json!({
                    "role": message.role.as_str(),
                    "content": message.content,
                }));
            }
        }
    }
    flush_tool_results(&mut messages, &mut pending_tool_results);

    let mut body = json!({
        "model": request.model,
        "max_tokens": request.max_tokens.unwrap_or(4096),
        "messages": messages,
    });
    if !system_parts.is_empty() {
        body["system"] = json!(system_parts.join("\n\n"));
    }
    if let Some(t) = request.temperature {
        body["temperature"] = json!(t);
    }
    if !request.tools.is_empty() {
        body["tools"] = json!(request
            .tools
            .iter()
            .map(|tool| json!({
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }))
            .collect::<Vec<_>>());
    }
    body
}

fn usage_from(value: Option<&Value>) -> super::types::TokenUsage {
    let Some(value) = value else {
        return Default::default();
    };
    super::types::TokenUsage {
        input: value
            .get("prompt_tokens")
            .or_else(|| value.get("input_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output: value
            .get("completion_tokens")
            .or_else(|| value.get("output_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0),
    }
}

fn parse_tool_arguments(value: Option<&Value>, tool_name: &str) -> Result<Value> {
    match value {
        None | Some(Value::Null) => Ok(json!({})),
        Some(Value::String(raw)) if raw.trim().is_empty() => Ok(json!({})),
        Some(Value::String(raw)) => serde_json::from_str(raw).map_err(|e| {
            Error::Parse(format!(
                "invalid JSON arguments for tool '{tool_name}': {e}"
            ))
        }),
        Some(Value::Object(_)) => Ok(value.cloned().unwrap_or_else(|| json!({}))),
        Some(_) => Err(Error::Parse(format!(
            "tool '{tool_name}' arguments must be a JSON string or object"
        ))),
    }
}

fn parse_openai(value: &Value) -> Result<Completion> {
    let choice = value
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .ok_or_else(|| Error::Parse("provider response had no choices".into()))?;
    let message = choice
        .get("message")
        .ok_or_else(|| Error::Parse("choice had no message".into()))?;
    let text = match message.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    };
    let mut tool_calls = Vec::new();
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            let function = call.get("function");
            let name = function
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if name.is_empty() {
                continue;
            }
            let arguments = parse_tool_arguments(function.and_then(|f| f.get("arguments")), &name)?;
            tool_calls.push(ToolCall {
                id: call
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                name,
                arguments,
            });
        }
    }
    Ok(Completion {
        text,
        tool_calls,
        finish_reason: choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        usage: usage_from(value.get("usage")),
    })
}

fn parse_responses(value: &Value) -> Result<Completion> {
    if value.get("status").and_then(Value::as_str) == Some("failed") {
        let msg = value
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
            .unwrap_or("responses API reported failed status");
        return Err(Error::Parse(msg.chars().take(500).collect()));
    }
    let output = value
        .get("output")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Parse("responses API result had no output".into()))?;
    let mut text = String::new();
    let mut tool_calls = Vec::new();
    for item in output {
        let kind = item.get("type").and_then(Value::as_str).unwrap_or("");
        if kind == "message" || kind == "output_text" {
            if let Some(content) = item.get("content").and_then(Value::as_array) {
                for block in content {
                    if let Some(t) = block.get("text").and_then(Value::as_str) {
                        if !text.is_empty() {
                            text.push('\n');
                        }
                        text.push_str(t);
                    }
                }
            } else if let Some(t) = item.get("text").and_then(Value::as_str) {
                text.push_str(t);
            }
        } else if kind == "function_call" {
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if name.is_empty() {
                continue;
            }
            let arguments = parse_tool_arguments(item.get("arguments"), &name)?;
            tool_calls.push(ToolCall {
                id: item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                name,
                arguments,
            });
        }
    }
    Ok(Completion {
        text,
        tool_calls,
        finish_reason: value
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        usage: usage_from(value.get("usage")),
    })
}

fn parse_anthropic(value: &Value) -> Result<Completion> {
    let blocks = value
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Parse("anthropic response had no content".into()))?;
    let mut text = String::new();
    let mut tool_calls = Vec::new();
    for block in blocks {
        match block.get("type").and_then(Value::as_str).unwrap_or("") {
            "text" => {
                if let Some(t) = block.get("text").and_then(Value::as_str) {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(t);
                }
            }
            "tool_use" => {
                let name = block
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                if name.is_empty() {
                    continue;
                }
                tool_calls.push(ToolCall {
                    id: block
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    name,
                    arguments: block.get("input").cloned().unwrap_or_else(|| json!({})),
                });
            }
            _ => {}
        }
    }
    Ok(Completion {
        text,
        tool_calls,
        finish_reason: value
            .get("stop_reason")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        usage: usage_from(value.get("usage")),
    })
}

fn extract_error_message(raw: &str) -> String {
    let msg = if let Ok(value) = serde_json::from_str::<Value>(raw) {
        if let Some(msg) = value
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
        {
            msg.to_string()
        } else if let Some(msg) = value.get("message").and_then(Value::as_str) {
            msg.to_string()
        } else {
            raw.to_string()
        }
    } else {
        raw.to_string()
    };
    msg.chars().take(500).collect()
}

fn classify_status(status: u16) -> RetryClass {
    match status {
        401 | 403 | 400 | 404 | 422 => RetryClass::Permanent,
        429 => RetryClass::RateLimited,
        408 | 500..=599 => RetryClass::Transient,
        _ => RetryClass::Permanent,
    }
}

fn provider_error(
    provider: &LlmProvider,
    model: &str,
    message: String,
    status: Option<u16>,
    class: RetryClass,
) -> Error {
    Error::Provider {
        provider: provider.id.clone(),
        model: model.to_string(),
        message,
        class,
        status,
    }
}

/// Deterministic transport for tests: a queue of scripted completions plus a
/// record of every request made.
#[derive(Debug, Default)]
pub struct MockTransport {
    script: Arc<RwLock<Vec<std::result::Result<Completion, Error>>>>,
    calls: Arc<RwLock<Vec<(String, String, CompletionRequest)>>>,
}

impl MockTransport {
    pub fn new() -> Self {
        Self::default()
    }

    /// Push a successful response to be returned by the next call.
    pub async fn push(&self, completion: Completion) {
        self.script.write().await.push(Ok(completion));
    }

    /// Push a failure to be returned by the next call.
    pub async fn push_error(&self, error: Error) {
        self.script.write().await.push(Err(error));
    }

    pub async fn calls(&self) -> Vec<(String, String, CompletionRequest)> {
        self.calls.read().await.clone()
    }

    pub async fn call_count(&self) -> usize {
        self.calls.read().await.len()
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl ModelTransport for MockTransport {
    async fn complete(
        &self,
        provider: &LlmProvider,
        _api_key: Option<&SecretString>,
        request: &CompletionRequest,
    ) -> Result<Completion> {
        self.calls.write().await.push((
            provider.id.clone(),
            request.model.clone(),
            request.clone(),
        ));
        let mut script = self.script.write().await;
        if script.is_empty() {
            return Err(Error::Config(
                "mock transport has no scripted response".into(),
            ));
        }
        script.remove(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::{builtin_models, BUILTIN_PROVIDER_ID},
        llm::Message,
    };

    fn provider() -> LlmProvider {
        LlmProvider {
            id: "p".into(),
            name: "mock".into(),
            kind: ProviderKind::OpenAiCompatible,
            base_url: String::new(),
            api_key: None,
            models: vec![builtin_models::CHAT.into()],
        }
    }

    #[tokio::test]
    async fn mock_transport_records_and_returns_scripted_calls() {
        let transport = MockTransport::new();
        transport
            .push(Completion {
                text: "hello".into(),
                ..Default::default()
            })
            .await;
        let request = CompletionRequest::new(vec![Message::user("hi")]);
        let mut request = request;
        request.model = builtin_models::CHAT.into();
        let result = transport
            .complete(&provider(), None, &request)
            .await
            .unwrap();
        assert_eq!(result.text, "hello");
        assert_eq!(transport.call_count().await, 1);
        assert!(transport
            .complete(&provider(), None, &request)
            .await
            .is_err());
    }

    #[test]
    fn parses_openai_chat_completions() {
        let body = json!({
            "choices": [{
                "message": {
                    "content": "ok",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "send_reply", "arguments": "{\"to\":\"a@b.com\"}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4}
        });
        let parsed = parse_openai(&body).unwrap();
        assert_eq!(parsed.text, "ok");
        assert_eq!(parsed.tool_calls[0].name, "send_reply");
        assert_eq!(parsed.tool_calls[0].arguments["to"], "a@b.com");
        assert_eq!(parsed.usage.input, 10);
        assert!(parsed.has_tools());
    }

    #[test]
    fn parses_anthropic_tool_use() {
        let body = json!({
            "content": [
                {"type": "text", "text": "Sure"},
                {"type": "tool_use", "id": "tu_1", "name": "draft_reply", "input": {"to": "x@y.com"}}
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 8, "output_tokens": 12}
        });
        let parsed = parse_anthropic(&body).unwrap();
        assert_eq!(parsed.text, "Sure");
        assert_eq!(parsed.tool_calls[0].id, "tu_1");
        assert_eq!(parsed.usage.output, 12);
    }

    #[test]
    fn builtin_provider_is_rejected_by_http_transport() {
        let provider = LlmProvider {
            id: BUILTIN_PROVIDER_ID.into(),
            name: "builtin".into(),
            kind: ProviderKind::Builtin,
            base_url: String::new(),
            api_key: None,
            models: vec![builtin_models::CHAT.into()],
        };
        let request = CompletionRequest::new(vec![Message::user("hi")]);
        let transport = HttpTransport::default();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        assert!(rt
            .block_on(transport.complete(&provider, None, &request))
            .is_err());
    }

    #[test]
    fn endpoint_normalizes_v1_and_bare_hosts() {
        let anthropic_v1 = Url::parse("https://api.anthropic.com/v1").unwrap();
        assert_eq!(
            endpoint(&anthropic_v1, ProviderKind::Anthropic)
                .unwrap()
                .path(),
            "/v1/messages"
        );
        let anthropic_root = Url::parse("https://api.anthropic.com").unwrap();
        assert_eq!(
            endpoint(&anthropic_root, ProviderKind::Anthropic)
                .unwrap()
                .path(),
            "/v1/messages"
        );
        let openai_root = Url::parse("https://api.openai.com").unwrap();
        assert_eq!(
            endpoint(&openai_root, ProviderKind::OpenAiChatCompletions)
                .unwrap()
                .path(),
            "/v1/chat/completions"
        );
        assert_eq!(
            endpoint(&openai_root, ProviderKind::OpenAiResponses)
                .unwrap()
                .path(),
            "/v1/responses"
        );
    }

    #[test]
    fn responses_body_uses_native_tool_items_without_duplicate_system() {
        let mut req = CompletionRequest::new(vec![
            Message::user("hi"),
            Message {
                role: Role::Assistant,
                content: String::new(),
                tool_call_id: None,
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "get_email".into(),
                    arguments: json!({"emailId": "e1"}),
                }],
            },
            Message::tool_result("c1", r#"{"ok":true}"#),
        ])
        .with_system("sys prompt");
        req.temperature = Some(0.1);
        req.max_tokens = Some(256);
        let body = responses_body(&req);
        assert_eq!(body["instructions"], "sys prompt");
        assert_eq!(body["max_output_tokens"], 256);
        let input = body["input"].as_array().unwrap();
        assert!(input
            .iter()
            .all(|item| item.get("role").and_then(Value::as_str) != Some("system")));
        assert_eq!(input[1]["type"], "function_call");
        assert_eq!(input[2]["type"], "function_call_output");
    }

    #[test]
    fn anthropic_body_hoists_system_and_merges_consecutive_tool_results() {
        let req = CompletionRequest::new(vec![
            Message::system("extra sys"),
            Message::user("hi"),
            Message {
                role: Role::Assistant,
                content: String::new(),
                tool_call_id: None,
                tool_calls: vec![
                    ToolCall {
                        id: "c1".into(),
                        name: "a".into(),
                        arguments: json!({}),
                    },
                    ToolCall {
                        id: "c2".into(),
                        name: "b".into(),
                        arguments: json!({}),
                    },
                ],
            },
            Message::tool_result("c1", "r1"),
            Message::tool_result("c2", "r2"),
        ])
        .with_system("main sys");
        let body = anthropic_body(&req);
        assert_eq!(body["system"], "main sys\n\nextra sys");
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[2]["role"], "user");
        assert_eq!(msgs[2]["content"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn malformed_tool_arguments_return_parse_error() {
        let body = json!({
            "choices": [{
                "message": {
                    "content": "",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "send_reply", "arguments": "{broken"}
                    }]
                }
            }]
        });
        assert!(matches!(parse_openai(&body), Err(Error::Parse(_))));
    }
}
