//! Configuration types for the pipeline.
//!
//! Everything here is plain data and can be loaded from JSON/Postgres/env. The
//! original stored these in Neon as a single `llm.config` setting; this crate
//! adds a `version` field so a config cache can be invalidated precisely rather
//! than expiring on a fixed 5-second timer.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{
    error::{Error, Result},
    secrets::{ApiKeyMaterial, SecretString},
};

/// The four internal task roles used by the original agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmRole {
    Chat,
    Draft,
    Verifier,
    Scanner,
}

impl LlmRole {
    pub const ALL: [LlmRole; 4] = [
        LlmRole::Chat,
        LlmRole::Draft,
        LlmRole::Verifier,
        LlmRole::Scanner,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Draft => "draft",
            Self::Verifier => "verifier",
            Self::Scanner => "scanner",
        }
    }
}

impl std::fmt::Display for LlmRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for LlmRole {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "chat" => Ok(Self::Chat),
            "draft" => Ok(Self::Draft),
            "verifier" => Ok(Self::Verifier),
            "scanner" => Ok(Self::Scanner),
            other => Err(Error::config(format!("unknown LLM role: {other}"))),
        }
    }
}

/// Wire protocol used to talk to a provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    /// Any endpoint implementing the OpenAI `/chat/completions` shape.
    OpenAiCompatible,
    /// Explicit OpenAI chat-completions endpoint.
    OpenAiChatCompletions,
    /// OpenAI `/responses` endpoint.
    OpenAiResponses,
    /// Anthropic `/v1/messages` endpoint.
    Anthropic,
    /// A host-provided built-in model (Workers AI in the original, any
    /// registered transport here). No base URL or credential is required.
    Builtin,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmProvider {
    pub id: String,
    pub name: String,
    pub kind: ProviderKind,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub api_key: Option<ApiKeyMaterial>,
    #[serde(default)]
    pub models: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoleTarget {
    pub provider_id: String,
    pub model: String,
}

impl RoleTarget {
    pub fn new(provider_id: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            provider_id: provider_id.into(),
            model: model.into(),
        }
    }
}

/// Full LLM configuration. `version` is bumped by a store on every write so
/// caches can refresh deterministically.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmConfig {
    #[serde(default)]
    pub version: u64,
    #[serde(default)]
    pub providers: Vec<LlmProvider>,
    #[serde(default)]
    pub routing: BTreeMap<LlmRole, RoleTarget>,
    #[serde(default)]
    pub fallbacks: BTreeMap<LlmRole, Vec<RoleTarget>>,
    #[serde(default = "default_true")]
    pub fallback_to_builtin: bool,
    /// Secret used to decrypt provider credentials. Never serialized to JSON.
    #[serde(skip)]
    pub encryption_key: SecretString,
}

fn default_true() -> bool {
    true
}

/// Built-in model ids from the original configuration.
pub mod builtin_models {
    pub const CHAT: &str = "@cf/moonshotai/kimi-k2.5";
    pub const DRAFT: &str = "@cf/moonshotai/kimi-k2.5";
    pub const VERIFIER: &str = "@cf/meta/llama-4-scout-17b-16e-instruct";
    pub const SCANNER: &str = "@cf/meta/llama-3.1-8b-instruct-fast";
}

pub const BUILTIN_PROVIDER_ID: &str = "builtin";

impl LlmConfig {
    /// A minimal, safe default: built-in models only, no external keys.
    pub fn with_builtin_defaults(encryption_key: SecretString) -> Self {
        let routing = BTreeMap::from([
            (
                LlmRole::Chat,
                RoleTarget::new(BUILTIN_PROVIDER_ID, builtin_models::CHAT),
            ),
            (
                LlmRole::Draft,
                RoleTarget::new(BUILTIN_PROVIDER_ID, builtin_models::DRAFT),
            ),
            (
                LlmRole::Verifier,
                RoleTarget::new(BUILTIN_PROVIDER_ID, builtin_models::VERIFIER),
            ),
            (
                LlmRole::Scanner,
                RoleTarget::new(BUILTIN_PROVIDER_ID, builtin_models::SCANNER),
            ),
        ]);
        Self {
            version: 1,
            providers: vec![LlmProvider {
                id: BUILTIN_PROVIDER_ID.into(),
                name: "Built-in".into(),
                kind: ProviderKind::Builtin,
                base_url: String::new(),
                api_key: None,
                models: vec![
                    builtin_models::CHAT.into(),
                    builtin_models::VERIFIER.into(),
                    builtin_models::SCANNER.into(),
                ],
            }],
            routing,
            fallbacks: BTreeMap::new(),
            fallback_to_builtin: true,
            encryption_key,
        }
    }

    pub fn add_provider(&mut self, provider: LlmProvider) {
        self.version = self.version.wrapping_add(1);
        if let Some(existing) = self.providers.iter_mut().find(|p| p.id == provider.id) {
            *existing = provider;
        } else {
            self.providers.push(provider);
        }
    }

    /// Ordered, deduplicated targets for a role: primary, configured fallbacks,
    /// built-in.
    pub fn targets_for(&self, role: LlmRole) -> Vec<RoleTarget> {
        let mut targets: Vec<RoleTarget> = Vec::new();
        let mut push_unique = |target: RoleTarget| {
            if !target.provider_id.is_empty()
                && !target.model.is_empty()
                && !targets.contains(&target)
            {
                targets.push(target);
            }
        };
        if let Some(primary) = self.routing.get(&role) {
            push_unique(primary.clone());
        }
        if let Some(extra) = self.fallbacks.get(&role) {
            for target in extra {
                push_unique(target.clone());
            }
        }
        if self.fallback_to_builtin {
            let builtin_model = match role {
                LlmRole::Chat => builtin_models::CHAT,
                LlmRole::Draft => builtin_models::DRAFT,
                LlmRole::Verifier => builtin_models::VERIFIER,
                LlmRole::Scanner => builtin_models::SCANNER,
            };
            push_unique(RoleTarget::new(BUILTIN_PROVIDER_ID, builtin_model));
        }
        targets
    }

    pub fn provider(&self, id: &str) -> Option<&LlmProvider> {
        self.providers.iter().find(|p| p.id == id)
    }
}

/// Independent sending permissions. Defaults are all off — fail closed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct EmailAutomationSettings {
    pub auto_reply_on_incoming: bool,
    pub allow_chat_send_new_emails: bool,
    pub allow_chat_send_replies: bool,
    pub allow_mcp_send_new_emails: bool,
    pub allow_mcp_send_replies: bool,
}

impl EmailAutomationSettings {
    /// Parse the nested `settings.aiEmail` object, including the legacy
    /// combined `allowChatSend`/`allowMcpSend` switches.
    pub fn from_settings_value(value: Option<&serde_json::Value>) -> Self {
        let Some(value) = value else {
            return Self::default();
        };
        let ai = value.get("aiEmail");
        let get = |key: &str| -> bool {
            ai.and_then(|v| v.get(key))
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
        };
        let legacy_chat = get("allowChatSend");
        let legacy_mcp = get("allowMcpSend");
        Self {
            auto_reply_on_incoming: get("autoReplyOnIncoming"),
            allow_chat_send_new_emails: get("allowChatSendNewEmails") || legacy_chat,
            allow_chat_send_replies: get("allowChatSendReplies") || legacy_chat,
            allow_mcp_send_new_emails: get("allowMcpSendNewEmails") || legacy_mcp,
            allow_mcp_send_replies: get("allowMcpSendReplies") || legacy_mcp,
        }
    }
}

/// Runtime budgets. The original hard-coded several of these; here they are
/// explicit so deployments can tune them and tests can shrink them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentConfig {
    pub max_steps: usize,
    pub max_context_messages: usize,
    pub max_context_chars: usize,
    pub injection_scan_timeout_ms: u64,
    pub verification_timeout_ms: u64,
    pub briefing_timeout_ms: u64,
    pub model_timeout_ms: u64,
    pub injection_max_chars: usize,
    pub min_verify_chars: usize,
    pub max_deletion_ratio: u32,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            max_steps: 5,
            max_context_messages: 20,
            max_context_chars: 40_000,
            injection_scan_timeout_ms: 15_000,
            verification_timeout_ms: 20_000,
            briefing_timeout_ms: 15_000,
            model_timeout_ms: 60_000,
            injection_max_chars: 20_000,
            min_verify_chars: 20,
            max_deletion_ratio: 50,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn role_round_trips_through_strings() {
        for role in LlmRole::ALL {
            let s = serde_json::to_string(&role).unwrap();
            assert_eq!(serde_json::from_str::<LlmRole>(&s).unwrap(), role);
        }
    }

    #[test]
    fn targets_include_primary_fallbacks_and_builtin_once() {
        let mut cfg = LlmConfig::with_builtin_defaults(SecretString::new("key"));
        cfg.fallbacks.insert(
            LlmRole::Chat,
            vec![RoleTarget::new("p1", "m1"), RoleTarget::new("p1", "m2")],
        );
        let targets = cfg.targets_for(LlmRole::Chat);
        // Primary is already the built-in chat model, so the built-in fallback
        // is deduplicated: primary + two configured fallbacks.
        assert_eq!(targets.len(), 3);
        assert_eq!(targets[0].provider_id, BUILTIN_PROVIDER_ID);
        assert_eq!(targets[0].model, builtin_models::CHAT);
        assert_eq!(targets.last().unwrap().model, "m2");
    }

    #[test]
    fn automation_defaults_are_all_off() {
        assert_eq!(
            EmailAutomationSettings::from_settings_value(None),
            EmailAutomationSettings::default()
        );
    }

    #[test]
    fn automation_reads_new_and_legacy_switches() {
        let value = json!({ "aiEmail": {
            "autoReplyOnIncoming": true,
            "allowChatSendNewEmails": true,
            "allowMcpSend": true
        }});
        let settings = EmailAutomationSettings::from_settings_value(Some(&value));
        assert!(settings.auto_reply_on_incoming);
        assert!(settings.allow_chat_send_new_emails);
        assert!(!settings.allow_chat_send_replies);
        assert!(settings.allow_mcp_send_new_emails);
        assert!(settings.allow_mcp_send_replies);
    }
}
