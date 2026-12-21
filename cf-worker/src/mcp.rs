//! Stateless MCP Streamable HTTP endpoint (`POST /mcp`) running inside the Worker.

use agentic_inbox_pipeline::{
    agent::{Caller, ToolContext},
    clock::now_unix_secs,
    config::EmailAutomationSettings,
    error::Error,
    mcp::{
        authorize_oauth_request, parse_bearer_token, AccessTokenVerifier, McpOAuthConfig,
        McpPrincipal, ProtectedResourceMetadata, StaticAccessTokenVerifier,
    },
    security::redact,
    storage::{MailboxStore, SettingsStore},
};
use serde_json::{json, Value};
use worker::{Headers, Method, Request, Response, Result as WorkerResult};

use crate::{auth::extract_bearer_token, AppContext};

const MCP_PROTOCOL_VERSION: &str = "2025-03-26";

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

pub fn oauth_config_for(ctx: &AppContext) -> McpOAuthConfig {
    let mut cfg = McpOAuthConfig::new(ctx.config.mcp_resource_url.clone());
    cfg.expected_issuer = ctx.config.clerk_issuer.clone();
    cfg
}

pub fn protected_resource_metadata(ctx: &AppContext) -> ProtectedResourceMetadata {
    let auth_servers = ctx.config.clerk_issuer.clone().into_iter().collect();
    ProtectedResourceMetadata::new(&oauth_config_for(ctx), auth_servers)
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

pub async fn handle_mcp(mut req: Request, ctx: &AppContext) -> WorkerResult<Response> {
    if req.method() == Method::Options {
        let headers = Headers::new();
        headers.set("Access-Control-Allow-Origin", "*")?;
        headers.set("Access-Control-Allow-Methods", "POST, OPTIONS")?;
        headers.set(
            "Access-Control-Allow-Headers",
            "Authorization, Content-Type, Accept, MCP-Protocol-Version",
        )?;
        headers.set("Access-Control-Expose-Headers", "WWW-Authenticate")?;
        return Ok(Response::empty()?.with_status(204).with_headers(headers));
    }
    if req.method() != Method::Post {
        let headers = Headers::new();
        headers.set("Allow", "POST, OPTIONS")?;
        return json_response(
            405,
            json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": { "code": -32000, "message": "Method not allowed; use POST for stateless MCP" }
            }),
            Some(headers),
        );
    }

    let principal = match authenticate_mcp(&req, ctx).await {
        Ok(p) => p,
        Err(msg) => {
            let meta_url = resource_metadata_url(&ctx.config.mcp_resource_url);
            let headers = Headers::new();
            headers.set(
                "WWW-Authenticate",
                &format!("Bearer resource_metadata=\"{meta_url}\""),
            )?;
            headers.set("Access-Control-Allow-Origin", "*")?;
            headers.set("Access-Control-Expose-Headers", "WWW-Authenticate")?;
            return json_response(
                401,
                json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32001, "message": msg }
                }),
                Some(headers),
            );
        }
    };

    let body: Value = match req.json().await {
        Ok(v) => v,
        Err(_) => {
            return json_response(
                400,
                json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": "Parse error: invalid JSON" }
                }),
                mcp_cors_headers().ok(),
            );
        }
    };
    let Some(obj) = body.as_object() else {
        return rpc_error(Value::Null, -32600, "Invalid Request: expected JSON object");
    };
    let id = obj.get("id").cloned();
    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return rpc_error(
            id.unwrap_or(Value::Null),
            -32600,
            "Invalid Request: missing method",
        );
    };
    let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));

    if id.is_none() || method.starts_with("notifications/") {
        return Ok(Response::empty()?
            .with_status(202)
            .with_headers(mcp_cors_headers()?));
    }
    let req_id = id.unwrap_or(Value::Null);

    match method {
        "initialize" => rpc_ok(
            req_id,
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": { "tools": {} },
                "serverInfo": {
                    "name": "agentic-inbox-rs-worker",
                    "version": env!("CARGO_PKG_VERSION"),
                }
            }),
        ),
        "ping" => rpc_ok(req_id, json!({})),
        "tools/list" => rpc_ok(req_id, json!({ "tools": mcp_tool_specs(ctx) })),
        "tools/call" => handle_tool_call(ctx, &principal, req_id, params).await,
        _ => rpc_error(req_id, -32601, &format!("Method not found: {method}")),
    }
}

async fn authenticate_mcp(req: &Request, ctx: &AppContext) -> Result<McpPrincipal, String> {
    let auth_header = req
        .headers()
        .get("Authorization")
        .ok()
        .flatten()
        .ok_or_else(|| "Missing Authorization header".to_string())?;

    if parse_bearer_token(&auth_header).is_some() {
        return ctx
            .mcp_auth
            .authenticate_bearer(&auth_header)
            .await
            .map_err(|_| "MCP API key verification failed".to_string())?
            .ok_or_else(|| "Invalid or revoked MCP API key".to_string());
    }

    let token = extract_bearer_token(Some(&auth_header))
        .ok_or_else(|| "Expected Authorization: Bearer token".to_string())?;
    let claims = ctx
        .jwt
        .verify(token)
        .await
        .map_err(|_| "Invalid or expired OAuth access token".to_string())?;
    let user = ctx
        .clerk_users
        .get_user(&claims.subject)
        .await
        .map_err(|_| "Unable to verify OAuth user profile".to_string())?;
    let mailboxes = ctx
        .store
        .list_mailboxes()
        .await
        .map_err(|_| "Unable to resolve authorized mailboxes".to_string())?;
    let verifier = StaticAccessTokenVerifier::new(claims);
    authorize_oauth_request(
        &verifier,
        token,
        &oauth_config_for(ctx),
        &user,
        &ctx.config.clerk_allowed_email,
        &mailboxes,
        now_unix_secs(),
    )
    .await
    .map_err(|e| redact(&e.to_string()))
}

fn mcp_tool_specs(ctx: &AppContext) -> Vec<Value> {
    let base_specs = ctx.tools.specs();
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
    ctx: &AppContext,
    principal: &McpPrincipal,
    req_id: Value,
    params: Value,
) -> WorkerResult<Response> {
    let Some(public_name) = params.get("name").and_then(Value::as_str) else {
        return rpc_error(req_id, -32602, "tools/call requires string params.name");
    };
    let Some(&(_, internal_name, needs_mailbox)) = MCP_TOOLS
        .iter()
        .find(|(exposed, _, _)| *exposed == public_name)
    else {
        return rpc_error(req_id, -32602, &format!("Unknown MCP tool: {public_name}"));
    };

    let mut args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
    let Some(args_obj) = args.as_object_mut() else {
        return rpc_error(req_id, -32602, "tools/call arguments must be an object");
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
        let settings_val = match ctx.store.mailbox_settings(&mb).await {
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

    let tool_ctx = ToolContext {
        caller: Caller::mcp(
            mailbox_id,
            principal.key_id.clone(),
            principal.mailbox_ids.clone(),
        ),
        settings,
        mailbox: ctx.store.clone(),
        settings_store: ctx.store.clone(),
        verifier: ctx.verifier.clone(),
        mailer: ctx.mailer.clone(),
    };

    match ctx.tools.execute(internal_name, args, &tool_ctx).await {
        Ok(value) => {
            let is_error = value.get("error").is_some()
                || value.get("ok").and_then(Value::as_bool) == Some(false);
            rpc_ok(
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

fn mcp_cors_headers() -> WorkerResult<Headers> {
    let headers = Headers::new();
    headers.set("Access-Control-Allow-Origin", "*")?;
    headers.set("Access-Control-Expose-Headers", "WWW-Authenticate")?;
    Ok(headers)
}

fn json_response(status: u16, body: Value, headers: Option<Headers>) -> WorkerResult<Response> {
    let mut resp = Response::from_json(&body)?.with_status(status);
    if let Some(h) = headers {
        resp = resp.with_headers(h);
    }
    Ok(resp)
}

fn rpc_ok(id: Value, result: Value) -> WorkerResult<Response> {
    json_response(
        200,
        json!({ "jsonrpc": "2.0", "id": id, "result": result }),
        mcp_cors_headers().ok(),
    )
}

fn rpc_error(id: Value, code: i32, message: &str) -> WorkerResult<Response> {
    json_response(
        200,
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": code, "message": message }
        }),
        mcp_cors_headers().ok(),
    )
}

fn mcp_tool_error(id: Value, message: &str) -> WorkerResult<Response> {
    rpc_ok(
        id,
        json!({
            "content": [{ "type": "text", "text": json!({ "error": message }).to_string() }],
            "isError": true
        }),
    )
}
