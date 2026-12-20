//! Stateless MCP Streamable HTTP endpoint (`POST /mcp`).
//!
//! Authenticates either hashed `aib_live_*` API keys or Clerk OAuth access
//! tokens, enforces RFC 9728 protected-resource metadata challenges, and gates
//! every tool call through [`McpPrincipal::require_mailbox`] and
//! [`ToolRegistry::execute`].

use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    extract::State,
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde_json::{json, Value};

use crate::{
    agent::{Caller, ToolContext},
    config::EmailAutomationSettings,
    error::Error,
    mcp::{
        authorize_oauth_request, parse_bearer_token, AccessTokenVerifier, McpOAuthConfig,
        McpPrincipal, ProtectedResourceMetadata, StaticAccessTokenVerifier,
    },
    security::redact,
    storage::{MailboxStore, SettingsStore},
};

use super::{auth::extract_bearer_token, http::AppState};

const MCP_PROTOCOL_VERSION: &str = "2025-03-26";

/// Upstream MCP tool allowlist (maps `create_draft` -> internal `draft_email`).
const MCP_TOOLS: [(&str, &str, bool); 14] = [
    ("list_mailboxes", "list_mailboxes", false),
    ("list_emails", "list_emails", true),
    ("get_email", "get_email", true),
    ("get_thread", "get_thread", true),
    ("search_emails", "search_emails", true),
    ("count_emails", "count_emails", true),
    ("draft_reply", "draft_reply", true),
    ("create_draft", "draft_email", true),
    ("update_draft", "update_draft", true),
    ("delete_email", "delete_email", true),
    ("send_reply", "send_reply", true),
    ("send_email", "send_email", true),
    ("mark_email_read", "mark_email_read", true),
    ("move_email", "move_email", true),
];

pub fn oauth_config_for(state: &AppState) -> McpOAuthConfig {
    let mut cfg = McpOAuthConfig::new(state.config.mcp_resource_url.clone());
    cfg.expected_issuer = state.config.clerk_issuer.clone();
    cfg
}

pub fn protected_resource_metadata(state: &AppState) -> ProtectedResourceMetadata {
    let auth_servers = state
        .config
        .clerk_issuer
        .clone()
        .into_iter()
        .collect::<Vec<_>>();
    ProtectedResourceMetadata::new(&oauth_config_for(state), auth_servers)
}

fn resource_metadata_url(resource_url: &str) -> String {
    if let Ok(parsed) = url::Url::parse(resource_url) {
        let origin = parsed.origin().ascii_serialization();
        let path = parsed.path().trim_end_matches('/');
        if path.is_empty() {
            return format!("{origin}/.well-known/oauth-protected-resource");
        }
        return format!("{origin}/.well-known/oauth-protected-resource{path}");
    }
    "/.well-known/oauth-protected-resource".into()
}

pub async fn mcp_options() -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("POST, OPTIONS"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("Authorization, Content-Type, Accept, MCP-Protocol-Version"),
    );
    (StatusCode::NO_CONTENT, headers).into_response()
}

pub async fn mcp_method_not_allowed() -> Response {
    (
        StatusCode::METHOD_NOT_ALLOWED,
        [(header::ALLOW, "POST, OPTIONS")],
        Json(json!({
            "jsonrpc": "2.0",
            "id": null,
            "error": { "code": -32000, "message": "Method not allowed; use POST for stateless MCP" }
        })),
    )
        .into_response()
}

pub async fn mcp_post(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    let principal = match authenticate_mcp(&state, &headers).await {
        Ok(p) => p,
        Err(msg) => {
            let meta_url = resource_metadata_url(&state.config.mcp_resource_url);
            let mut resp_headers = HeaderMap::new();
            if let Ok(val) =
                HeaderValue::from_str(&format!("Bearer resource_metadata=\"{meta_url}\""))
            {
                resp_headers.insert(header::WWW_AUTHENTICATE, val);
            }
            return (
                StatusCode::UNAUTHORIZED,
                resp_headers,
                Json(json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32001, "message": msg }
                })),
            )
                .into_response();
        }
    };

    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": "Parse error: invalid JSON" }
                })),
            )
                .into_response();
        }
    };

    let Some(obj) = req.as_object() else {
        return jsonrpc_error(Value::Null, -32600, "Invalid Request: expected JSON object");
    };
    let id = obj.get("id").cloned();
    let method = match obj.get("method").and_then(Value::as_str) {
        Some(m) => m,
        None => {
            return jsonrpc_error(
                id.unwrap_or(Value::Null),
                -32600,
                "Invalid Request: missing method",
            );
        }
    };
    let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));

    // JSON-RPC notifications omit `id` and expect 202 Accepted with no payload.
    if id.is_none() || method.starts_with("notifications/") {
        return StatusCode::ACCEPTED.into_response();
    }
    let req_id = id.unwrap_or(Value::Null);

    match method {
        "initialize" => jsonrpc_ok(
            req_id,
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": { "tools": {} },
                "serverInfo": {
                    "name": "agentic-inbox-rs",
                    "version": env!("CARGO_PKG_VERSION"),
                }
            }),
        ),
        "ping" => jsonrpc_ok(req_id, json!({})),
        "tools/list" => jsonrpc_ok(req_id, json!({ "tools": mcp_tool_specs(&state) })),
        "tools/call" => handle_tool_call(&state, &principal, req_id, params).await,
        _ => jsonrpc_error(req_id, -32601, &format!("Method not found: {method}")),
    }
}

async fn authenticate_mcp(
    state: &AppState,
    headers: &HeaderMap,
) -> std::result::Result<McpPrincipal, String> {
    let auth_header = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| "Missing Authorization header".to_string())?;

    if parse_bearer_token(auth_header).is_some() {
        return state
            .mcp_auth
            .authenticate_bearer(auth_header)
            .await
            .map_err(|_| "MCP API key verification failed".to_string())?
            .ok_or_else(|| "Invalid or revoked MCP API key".to_string());
    }

    let token = extract_bearer_token(Some(auth_header))
        .ok_or_else(|| "Expected Authorization: Bearer token".to_string())?;
    let claims = state
        .jwks
        .verify(token)
        .await
        .map_err(|_| "Invalid or expired OAuth access token".to_string())?;
    let user = state
        .clerk_users
        .get_user(&claims.subject)
        .await
        .map_err(|_| "Unable to verify OAuth user profile".to_string())?;
    let mailboxes = state
        .store
        .list_mailboxes()
        .await
        .map_err(|_| "Unable to resolve authorized mailboxes".to_string())?;
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let verifier = StaticAccessTokenVerifier::new(claims);
    authorize_oauth_request(
        &verifier,
        token,
        &oauth_config_for(state),
        &user,
        &state.config.clerk_allowed_email,
        &mailboxes,
        now_secs,
    )
    .await
    .map_err(|e| redact(&e.to_string()))
}

fn mcp_tool_specs(state: &AppState) -> Vec<Value> {
    let base_specs = state.tools.specs();
    let mut out = Vec::with_capacity(MCP_TOOLS.len());
    for (public_name, internal_name, needs_mailbox) in MCP_TOOLS {
        let Some(spec) = base_specs.iter().find(|s| s.name == internal_name) else {
            continue;
        };
        let mut schema = spec.parameters.clone();
        if needs_mailbox {
            if let Some(obj) = schema.as_object_mut() {
                let props = obj.entry("properties").or_insert_with(|| json!({}));
                if let Some(props_obj) = props.as_object_mut() {
                    props_obj.insert(
                        "mailboxId".into(),
                        json!({
                            "type": "string",
                            "description": "Authorized mailbox email address"
                        }),
                    );
                }
                let required = obj.entry("required").or_insert_with(|| json!([]));
                if let Some(req_arr) = required.as_array_mut() {
                    if !req_arr.iter().any(|v| v.as_str() == Some("mailboxId")) {
                        req_arr.insert(0, json!("mailboxId"));
                    }
                }
            }
        }
        out.push(json!({
            "name": public_name,
            "description": spec.description,
            "inputSchema": schema,
        }));
    }
    out
}

async fn handle_tool_call(
    state: &AppState,
    principal: &McpPrincipal,
    req_id: Value,
    params: Value,
) -> Response {
    let Some(public_name) = params.get("name").and_then(Value::as_str) else {
        return jsonrpc_error(req_id, -32602, "tools/call requires string params.name");
    };
    let Some(&(_, internal_name, needs_mailbox)) = MCP_TOOLS
        .iter()
        .find(|(exposed, _, _)| *exposed == public_name)
    else {
        return jsonrpc_error(req_id, -32602, &format!("Unknown MCP tool: {public_name}"));
    };

    let mut args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let Some(args_obj) = args.as_object_mut() else {
        return jsonrpc_error(req_id, -32602, "tools/call arguments must be an object");
    };

    let (mailbox_id, settings) = if needs_mailbox {
        let Some(mb) = args_obj
            .remove("mailboxId")
            .and_then(|v| v.as_str().map(str::to_string))
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
        else {
            return mcp_tool_error(req_id, "mailboxId is required");
        };
        if let Err(err) = principal.require_mailbox(&mb) {
            return mcp_tool_error(req_id, &err.to_string());
        }
        let settings_val = match state.store.mailbox_settings(&mb).await {
            Ok(v) => v,
            Err(err) => return mcp_tool_error(req_id, &redact(&err.to_string())),
        };
        (
            mb,
            EmailAutomationSettings::from_settings_value(settings_val.as_ref()),
        )
    } else {
        (
            principal.mailbox_ids.first().cloned().unwrap_or_default(),
            EmailAutomationSettings::default(),
        )
    };

    let ctx = ToolContext {
        caller: Caller::mcp(
            mailbox_id,
            principal.key_id.clone(),
            principal.mailbox_ids.clone(),
        ),
        settings,
        mailbox: std::sync::Arc::new(state.store.clone()),
        settings_store: std::sync::Arc::new(state.store.clone()),
        verifier: state.verifier.clone(),
        mailer: state.mailer.clone(),
    };

    match state.tools.execute(internal_name, args, &ctx).await {
        Ok(value) => {
            let is_error = value.get("error").is_some()
                || value.get("ok").and_then(Value::as_bool) == Some(false);
            jsonrpc_ok(
                req_id,
                json!({
                    "content": [{ "type": "text", "text": value.to_string() }],
                    "isError": is_error
                }),
            )
        }
        Err(err) => {
            let message = match err {
                e @ (Error::InvalidArgument(_)
                | Error::PolicyDenied { .. }
                | Error::RateLimited(_)
                | Error::MailAmbiguous(_)) => e.to_string(),
                other => redact(&other.to_string()),
            };
            mcp_tool_error(req_id, &message)
        }
    }
}

fn jsonrpc_ok(id: Value, result: Value) -> Response {
    (
        StatusCode::OK,
        Json(json!({ "jsonrpc": "2.0", "id": id, "result": result })),
    )
        .into_response()
}

fn jsonrpc_error(id: Value, code: i32, message: &str) -> Response {
    (
        StatusCode::OK,
        Json(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": code, "message": message }
        })),
    )
        .into_response()
}

fn mcp_tool_error(id: Value, message: &str) -> Response {
    jsonrpc_ok(
        id,
        json!({
            "content": [{ "type": "text", "text": json!({ "error": message }).to_string() }],
            "isError": true
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resource_metadata_url_follows_rfc9728() {
        assert_eq!(
            resource_metadata_url("https://inbox.example.com/mcp"),
            "https://inbox.example.com/.well-known/oauth-protected-resource/mcp"
        );
        assert_eq!(
            resource_metadata_url("https://inbox.example.com/"),
            "https://inbox.example.com/.well-known/oauth-protected-resource"
        );
    }

    #[test]
    fn mcp_tool_list_has_14_unique_tools() {
        let mut names = std::collections::HashSet::new();
        for (public, _, _) in MCP_TOOLS {
            assert!(names.insert(public), "duplicate MCP tool {public}");
        }
        assert_eq!(names.len(), 14);
    }
}
