//! Portable MCP authentication and authorization.
//!
//! Ported from `workers/lib/mcp-auth.ts`, `workers/lib/mcp-oauth.ts` and the
//! Clerk middleware in `workers/app.ts`. The original authenticated either a
//! hashed `aib_live_…` API key or a Clerk OAuth access token, resolved the
//! principal to a set of mailbox addresses, then checked that every tool's
//! `mailboxId` was inside that set.
//!
//! This module keeps the portable security decisions and leaves only the
//! infrastructure-specific parts to the host:
//!
//! - API-key records and hashing are implemented here.
//! - OAuth signature verification is a [`AccessTokenVerifier`] trait. The host
//!   can verify a Clerk JWT/JWKS (or any OAuth provider) and return claims;
//!   [`authorize_oauth_request`] then enforces audience, expiry, scope,
//!   verified-primary-email allowlisting and mailbox scope.
//! - [`ProtectedResourceMetadata`] renders the RFC 9728 discovery document.

use std::{collections::BTreeSet, fmt, sync::Arc};

use async_trait::async_trait;
use base64::Engine as _;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use tokio::sync::Mutex;
use uuid::Uuid;

use crate::{
    error::{Error, Result},
    storage::{now_rfc3339, MailboxSummary, SettingsStore},
};

pub const MCP_API_KEYS_SETTING: &str = "mcp.apiKeys";
pub const MCP_SESSION_KEY_ID_HEADER: &str = "x-agentic-inbox-mcp-key-id";
const API_KEY_PREFIX: &str = "aib_live_";

/// Stored API-key metadata. `token_hash` is SHA-256 of the bearer token; the
/// token itself is shown once at creation and never persisted.
#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpApiKeyRecord {
    pub id: String,
    pub label: String,
    pub token_hash: String,
    #[serde(default)]
    pub mailbox_ids: Vec<String>,
    pub created_at: String,
    #[serde(default)]
    pub last_used_at: Option<String>,
    #[serde(default)]
    pub revoked_at: Option<String>,
}

impl fmt::Debug for McpApiKeyRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpApiKeyRecord")
            .field("id", &self.id)
            .field("label", &self.label)
            .field("token_hash", &"[redacted]")
            .field("mailbox_ids", &self.mailbox_ids)
            .field("created_at", &self.created_at)
            .field("last_used_at", &self.last_used_at)
            .field("revoked_at", &self.revoked_at)
            .finish()
    }
}

/// Non-secret principal returned by both API-key and OAuth authentication.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpPrincipal {
    pub key_id: String,
    pub mailbox_ids: Vec<String>,
}

impl McpPrincipal {
    pub fn is_mailbox_authorized(&self, mailbox_id: &str) -> bool {
        let mailbox_id = mailbox_id.trim().to_ascii_lowercase();
        self.mailbox_ids
            .iter()
            .any(|allowed| allowed == &mailbox_id)
    }

    /// The MCP server's single mailbox gate. Keeping this in one place mirrors
    /// the upstream `requireMailbox` helper and prevents a new tool from
    /// forgetting the scope check.
    pub fn require_mailbox(&self, mailbox_id: &str) -> Result<()> {
        if self.is_mailbox_authorized(mailbox_id) {
            Ok(())
        } else {
            Err(auth_denied(format!(
                "This MCP credential is not authorized for mailbox \"{mailbox_id}\"."
            )))
        }
    }
}

/// Deduplicate and normalise mailbox identifiers the same way upstream does.
pub fn normalize_mailbox_ids<'a, I>(values: I) -> Vec<String>
where
    I: IntoIterator<Item = &'a str>,
{
    let ids: BTreeSet<String> = values
        .into_iter()
        .map(|value| value.trim().to_ascii_lowercase())
        .filter(|value| !value.is_empty())
        .collect();
    ids.into_iter().collect()
}

/// SHA-256 hex digest used for API-key lookup.
pub fn hash_mcp_api_key(token: &str) -> String {
    let digest = Sha256::digest(token.as_bytes());
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(output, "{byte:02x}");
    }
    output
}

/// Parse `Authorization: Bearer aib_live_…` without copying the token.
pub fn parse_bearer_token(header: &str) -> Option<&str> {
    let header = header.trim();
    let (scheme, token) = header.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = token.trim();
    let body = token.strip_prefix(API_KEY_PREFIX)?;
    if body.is_empty()
        || !body.chars().all(|character| {
            character.is_ascii_alphanumeric() || character == '_' || character == '-'
        })
    {
        return None;
    }
    Some(token)
}

fn constant_time_equal(left: &str, right: &str) -> bool {
    let left = left.as_bytes();
    let right = right.as_bytes();
    if left.len() != right.len() {
        return false;
    }
    let mut difference = 0u8;
    for (a, b) in left.iter().zip(right) {
        difference |= a ^ b;
    }
    difference == 0
}

/// API-key lifecycle and bearer authentication backed by [`SettingsStore`].
#[derive(Debug, Clone)]
pub struct McpAuthenticator {
    store: Arc<dyn SettingsStore>,
    write_lock: Arc<Mutex<()>>,
}

impl McpAuthenticator {
    pub fn new(store: Arc<dyn SettingsStore>) -> Self {
        Self {
            store,
            write_lock: Arc::new(Mutex::new(())),
        }
    }

    pub async fn records(&self) -> Result<Vec<McpApiKeyRecord>> {
        let Some(value) = self.store.get_setting(MCP_API_KEYS_SETTING).await? else {
            return Ok(Vec::new());
        };
        serde_json::from_value(value).map_err(|err| {
            Error::storage(format!(
                "corrupted MCP API key store ({MCP_API_KEYS_SETTING}): {err}"
            ))
        })
    }

    async fn save_records(&self, records: &[McpApiKeyRecord]) -> Result<()> {
        let value = serde_json::to_value(records).map_err(|err| Error::config(err.to_string()))?;
        self.store.set_setting(MCP_API_KEYS_SETTING, &value).await
    }

    /// Resolve a current, non-revoked principal on every tool call so revoking
    /// a key takes effect for already-open sessions.
    pub async fn principal(&self, key_id: &str) -> Result<Option<McpPrincipal>> {
        let records = self.records().await?;
        let Some(record) = records
            .iter()
            .find(|record| record.id == key_id && record.revoked_at.is_none())
        else {
            return Ok(None);
        };
        let mailbox_ids = normalize_mailbox_ids(record.mailbox_ids.iter().map(String::as_str));
        if mailbox_ids.is_empty() {
            return Ok(None);
        }
        Ok(Some(McpPrincipal {
            key_id: record.id.clone(),
            mailbox_ids,
        }))
    }

    /// Authenticate a bearer header. The comparison is constant-time and every
    /// record is inspected, so a caller cannot time-probe record order.
    pub async fn authenticate_bearer(&self, header: &str) -> Result<Option<McpPrincipal>> {
        let Some(token) = parse_bearer_token(header) else {
            return Ok(None);
        };
        let token_hash = hash_mcp_api_key(token);
        let records = self.records().await?;
        let mut matching = None;
        for record in &records {
            if record.revoked_at.is_none()
                && constant_time_equal(&record.token_hash, &token_hash)
                && !record.mailbox_ids.is_empty()
            {
                matching = Some(record);
            }
        }
        let Some(record) = matching else {
            return Ok(None);
        };
        let mailbox_ids = normalize_mailbox_ids(record.mailbox_ids.iter().map(String::as_str));
        if mailbox_ids.is_empty() {
            return Ok(None);
        }
        // Match upstream's non-secret last-used bookkeeping key.
        self.store
            .set_setting(
                &format!("{MCP_API_KEYS_SETTING}.lastUsed:{}", record.id),
                &json!(now_rfc3339()),
            )
            .await?;
        Ok(Some(McpPrincipal {
            key_id: record.id.clone(),
            mailbox_ids,
        }))
    }

    /// Create a key and return it exactly once. The record only stores the
    /// hash. Empty mailbox scopes are rejected (upstream fails closed too).
    pub async fn create_key(
        &self,
        label: impl Into<String>,
        mailbox_ids: impl IntoIterator<Item = String>,
    ) -> Result<(McpApiKeyRecord, String)> {
        let mailbox_ids: Vec<String> = mailbox_ids.into_iter().collect();
        let mailbox_ids = normalize_mailbox_ids(mailbox_ids.iter().map(String::as_str));
        if mailbox_ids.is_empty() {
            return Err(Error::config("an MCP API key needs at least one mailbox"));
        }
        let mut entropy = [0u8; 32];
        rand::Rng::fill(&mut rand::rng(), &mut entropy);
        let token = format!(
            "{API_KEY_PREFIX}{}",
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(entropy)
        );
        let record = McpApiKeyRecord {
            id: Uuid::new_v4().to_string(),
            label: label.into(),
            token_hash: hash_mcp_api_key(&token),
            mailbox_ids,
            created_at: now_rfc3339(),
            last_used_at: None,
            revoked_at: None,
        };
        let _guard = self.write_lock.lock().await;
        let mut records = self.records().await?;
        records.push(record.clone());
        self.save_records(&records).await?;
        Ok((record, token))
    }

    /// Mark a key revoked. Returns `false` when the ID is unknown.
    pub async fn revoke_key(&self, key_id: &str) -> Result<bool> {
        let _guard = self.write_lock.lock().await;
        let mut records = self.records().await?;
        let Some(record) = records.iter_mut().find(|record| record.id == key_id) else {
            return Ok(false);
        };
        if record.revoked_at.is_none() {
            record.revoked_at = Some(now_rfc3339());
            self.save_records(&records).await?;
        }
        Ok(true)
    }
}

// ── Clerk OAuth ─────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClerkEmailVerification {
    #[serde(default)]
    pub status: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClerkEmailAddress {
    pub id: String,
    pub email_address: String,
    #[serde(default)]
    pub verification: Option<ClerkEmailVerification>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClerkUser {
    pub id: String,
    #[serde(default)]
    pub primary_email_address_id: Option<String>,
    #[serde(default)]
    pub email_addresses: Vec<ClerkEmailAddress>,
}

/// Only the verified primary email may authorize this personal workspace.
pub fn is_allowed_clerk_mcp_user(user: &ClerkUser, allowed_emails: &str) -> bool {
    let Some(primary_id) = user.primary_email_address_id.as_deref() else {
        return false;
    };
    let Some(primary) = user
        .email_addresses
        .iter()
        .find(|address| address.id == primary_id)
    else {
        return false;
    };
    if primary
        .verification
        .as_ref()
        .and_then(|verification| verification.status.as_deref())
        != Some("verified")
    {
        return false;
    }
    let allowed: BTreeSet<String> = allowed_emails
        .split(',')
        .map(|value| value.trim().to_ascii_lowercase())
        .filter(|value| !value.is_empty())
        .collect();
    allowed.contains(&primary.email_address.trim().to_ascii_lowercase())
}

/// Resolve a verified OAuth subject to the mailbox addresses it may use.
/// Upstream uses `clerk:<userId>` as the key ID and normalized mailbox emails,
/// not database row IDs, so authorization and the mailbox API agree.
pub fn oauth_principal(user_id: &str, mailboxes: &[MailboxSummary]) -> Option<McpPrincipal> {
    if user_id.trim().is_empty() {
        return None;
    }
    let mailbox_ids = normalize_mailbox_ids(mailboxes.iter().map(|mailbox| {
        if mailbox.email.trim().is_empty() {
            mailbox.id.as_str()
        } else {
            mailbox.email.as_str()
        }
    }));
    if mailbox_ids.is_empty() {
        return None;
    }
    Some(McpPrincipal {
        key_id: format!("clerk:{}", user_id.trim()),
        mailbox_ids,
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessTokenClaims {
    #[serde(rename = "sub")]
    pub subject: String,
    #[serde(
        rename = "aud",
        default,
        deserialize_with = "deserialize_string_or_vec"
    )]
    pub audience: Vec<String>,
    #[serde(rename = "scope", default, deserialize_with = "deserialize_scopes")]
    pub scopes: Vec<String>,
    #[serde(rename = "exp")]
    pub expires_at: i64,
    #[serde(rename = "nbf", default)]
    pub not_before: Option<i64>,
    #[serde(rename = "iss", default)]
    pub issuer: Option<String>,
}

impl AccessTokenClaims {
    pub fn new(
        subject: impl Into<String>,
        audience: impl IntoIterator<Item = String>,
        scopes: impl IntoIterator<Item = String>,
        expires_at: i64,
    ) -> Self {
        Self {
            subject: subject.into(),
            audience: audience.into_iter().collect(),
            scopes: scopes.into_iter().collect(),
            expires_at,
            not_before: None,
            issuer: None,
        }
    }
}

fn deserialize_string_or_vec<'de, D>(deserializer: D) -> std::result::Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    Ok(match OneOrMany::deserialize(deserializer)? {
        OneOrMany::One(value) => vec![value],
        OneOrMany::Many(values) => values,
    })
}

fn deserialize_scopes<'de, D>(deserializer: D) -> std::result::Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Scopes {
        Text(String),
        Many(Vec<String>),
    }
    Ok(match Scopes::deserialize(deserializer)? {
        Scopes::Text(value) => value
            .split_whitespace()
            .map(str::to_string)
            .collect::<Vec<_>>(),
        Scopes::Many(values) => values,
    })
}

/// OAuth resource-server policy. `resource_url` must equal the protected
/// resource identifier Clerk minted the audience for; `required_scopes`
/// mirrors the original's `requiredScopes: ["profile"]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpOAuthConfig {
    pub resource_url: String,
    pub required_scopes: Vec<String>,
    pub expected_issuer: Option<String>,
}

impl McpOAuthConfig {
    pub fn new(resource_url: impl Into<String>) -> Self {
        Self {
            resource_url: resource_url.into(),
            required_scopes: vec!["profile".into()],
            expected_issuer: None,
        }
    }
}

impl Default for McpOAuthConfig {
    fn default() -> Self {
        Self::new("")
    }
}

/// Host-side signature verification. Implementations must validate the token
/// signature and issuer (for example Clerk JWKS); this crate deliberately does
/// not carry a JWT/RSA dependency for a provider-specific endpoint.
#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
pub trait AccessTokenVerifier: Send + Sync + std::fmt::Debug {
    async fn verify(&self, token: &str) -> Result<AccessTokenClaims>;
}

/// Test/demo verifier for already-verified claims. Never use it at a public
/// boundary unless another trusted layer has verified the signature.
#[derive(Debug, Clone)]
pub struct StaticAccessTokenVerifier {
    claims: AccessTokenClaims,
}

impl StaticAccessTokenVerifier {
    pub fn new(claims: AccessTokenClaims) -> Self {
        Self { claims }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl AccessTokenVerifier for StaticAccessTokenVerifier {
    async fn verify(&self, _token: &str) -> Result<AccessTokenClaims> {
        Ok(self.claims.clone())
    }
}

fn normalized_resource(value: &str) -> String {
    let trimmed = value.trim().trim_end_matches('/');
    if let Ok(mut parsed) = url::Url::parse(trimmed) {
        // RFC 3986: scheme and host are case-insensitive, path is case-sensitive.
        let path = parsed.path().trim_end_matches('/').to_string();
        parsed.set_path(&path);
        return parsed.as_str().trim_end_matches('/').to_string();
    }
    trimmed.to_string()
}

/// Enforce audience, expiry, optional `nbf`, and required scopes. Signature and
/// issuer verification belongs to [`AccessTokenVerifier`]; an optional expected
/// issuer is checked here as defence in depth.
pub fn validate_access_token(
    claims: &AccessTokenClaims,
    config: &McpOAuthConfig,
    now_epoch_secs: i64,
) -> Result<()> {
    if claims.subject.trim().is_empty() {
        return Err(auth_denied("OAuth token has no subject"));
    }
    if claims.expires_at <= now_epoch_secs {
        return Err(auth_denied("OAuth token has expired"));
    }
    if let Some(nbf) = claims.not_before {
        if nbf > now_epoch_secs {
            return Err(auth_denied("OAuth token is not yet valid"));
        }
    }
    let resource = normalized_resource(&config.resource_url);
    if resource.is_empty() {
        return Err(Error::config("MCP resource URL is not configured"));
    }
    if !claims
        .audience
        .iter()
        .any(|audience| normalized_resource(audience) == resource)
    {
        return Err(auth_denied(
            "OAuth token audience does not match this MCP resource",
        ));
    }
    for required in &config.required_scopes {
        if !claims.scopes.iter().any(|scope| scope == required) {
            return Err(auth_denied(format!(
                "OAuth token is missing required scope \"{required}\""
            )));
        }
    }
    if let Some(expected) = &config.expected_issuer {
        let actual = claims.issuer.as_deref().map(normalized_resource);
        if actual.as_deref() != Some(normalized_resource(expected).as_str()) {
            return Err(auth_denied("OAuth token issuer does not match"));
        }
    }
    Ok(())
}

/// Full OAuth path: verify the token, enforce claims, require the verified
/// primary email to be allowlisted, require the subject to match the resolved
/// user, then resolve mailbox scope.
pub async fn authorize_oauth_request(
    verifier: &dyn AccessTokenVerifier,
    token: &str,
    config: &McpOAuthConfig,
    user: &ClerkUser,
    allowed_emails: &str,
    mailboxes: &[MailboxSummary],
    now_epoch_secs: i64,
) -> Result<McpPrincipal> {
    let claims = verifier.verify(token).await?;
    validate_access_token(&claims, config, now_epoch_secs)?;
    if claims.subject != user.id {
        return Err(auth_denied(
            "OAuth token subject does not match the resolved user",
        ));
    }
    if !is_allowed_clerk_mcp_user(user, allowed_emails) {
        return Err(auth_denied(
            "MCP OAuth user is not on the verified primary-email allowlist",
        ));
    }
    oauth_principal(&claims.subject, mailboxes)
        .ok_or_else(|| auth_denied("MCP OAuth user has no authorized mailboxes"))
}

/// RFC 9728 protected-resource metadata. The original serves this from
/// `/.well-known/oauth-protected-resource`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProtectedResourceMetadata {
    pub resource: String,
    pub authorization_servers: Vec<String>,
    pub scopes_supported: Vec<String>,
    pub bearer_methods_supported: Vec<String>,
}

impl ProtectedResourceMetadata {
    pub fn new(config: &McpOAuthConfig, authorization_servers: Vec<String>) -> Self {
        Self {
            resource: config.resource_url.clone(),
            authorization_servers,
            scopes_supported: config.required_scopes.clone(),
            bearer_methods_supported: vec!["header".into()],
        }
    }
}

fn auth_denied(reason: impl Into<String>) -> Error {
    Error::PolicyDenied {
        capability: "mcp_access".into(),
        caller: "mcp".into(),
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{secrets::SecretString, storage::InMemoryStore};

    fn store() -> Arc<InMemoryStore> {
        Arc::new(InMemoryStore::with_default_config(SecretString::new("k")))
    }

    fn mailbox(email: &str) -> MailboxSummary {
        MailboxSummary::new(email)
    }

    fn clerk_user() -> ClerkUser {
        ClerkUser {
            id: "user_1".into(),
            primary_email_address_id: Some("email_1".into()),
            email_addresses: vec![
                ClerkEmailAddress {
                    id: "email_1".into(),
                    email_address: "Owner@Example.com".into(),
                    verification: Some(ClerkEmailVerification {
                        status: Some("verified".into()),
                    }),
                },
                ClerkEmailAddress {
                    id: "email_2".into(),
                    email_address: "secondary@example.com".into(),
                    verification: Some(ClerkEmailVerification {
                        status: Some("verified".into()),
                    }),
                },
            ],
        }
    }

    #[tokio::test]
    async fn api_key_lifecycle_hashes_tokens_and_revokes_cleanly() {
        let store = store();
        let auth = McpAuthenticator::new(store.clone());
        let (record, token) = auth
            .create_key(
                "CLI",
                vec!["A@Example.com".into(), " a@example.com ".into()],
            )
            .await
            .unwrap();
        assert!(token.starts_with("aib_live_"));
        assert_eq!(record.mailbox_ids, vec!["a@example.com"]);
        assert_eq!(record.token_hash, hash_mcp_api_key(&token));
        assert!(!format!("{record:?}").contains(&record.token_hash));

        let principal = auth
            .authenticate_bearer(&format!("Bearer {token}"))
            .await
            .unwrap()
            .expect("valid key authenticates");
        assert_eq!(principal.key_id, record.id);
        assert!(principal.is_mailbox_authorized("A@EXAMPLE.COM"));
        assert!(!principal.is_mailbox_authorized("other@example.com"));
        assert!(principal.require_mailbox("a@example.com").is_ok());
        assert!(principal.require_mailbox("other@example.com").is_err());
        assert!(store
            .get_setting(&format!("{MCP_API_KEYS_SETTING}.lastUsed:{}", record.id))
            .await
            .unwrap()
            .is_some());

        assert!(auth
            .authenticate_bearer(&format!("Bearer {token}x"))
            .await
            .unwrap()
            .is_none());
        assert!(auth.revoke_key(&record.id).await.unwrap());
        assert!(auth
            .authenticate_bearer(&format!("Bearer {token}"))
            .await
            .unwrap()
            .is_none());
        assert!(auth.principal(&record.id).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn api_keys_require_at_least_one_mailbox() {
        let auth = McpAuthenticator::new(store());
        assert!(auth.create_key("empty", Vec::new()).await.is_err());
        assert!(auth.create_key("blank", vec!["  ".into()]).await.is_err());
    }

    #[test]
    fn bearer_parser_rejects_wrong_schemes_and_malformed_tokens() {
        assert_eq!(
            parse_bearer_token("Bearer aib_live_abc-123"),
            Some("aib_live_abc-123")
        );
        assert_eq!(
            parse_bearer_token("bearer aib_live_abc-123"),
            Some("aib_live_abc-123")
        );
        assert!(parse_bearer_token("Basic aib_live_abc").is_none());
        assert!(parse_bearer_token("Bearer xyz").is_none());
        assert!(parse_bearer_token("Bearer aib_live_").is_none());
        assert!(parse_bearer_token("Bearer aib_live_bad!").is_none());
        assert!(parse_bearer_token("").is_none());
    }

    #[test]
    fn clerk_oauth_requires_the_verified_primary_email_on_the_allowlist() {
        let user = clerk_user();
        assert!(is_allowed_clerk_mcp_user(
            &user,
            "owner@example.com, admin@example.com"
        ));
        assert!(!is_allowed_clerk_mcp_user(&user, "secondary@example.com"));
        assert!(!is_allowed_clerk_mcp_user(&user, ""));

        let mut unverified = user.clone();
        unverified.email_addresses[0].verification = Some(ClerkEmailVerification {
            status: Some("unverified".into()),
        });
        assert!(!is_allowed_clerk_mcp_user(&unverified, "owner@example.com"));

        let mut no_primary = user;
        no_primary.primary_email_address_id = None;
        assert!(!is_allowed_clerk_mcp_user(&no_primary, "owner@example.com"));
    }

    #[tokio::test]
    async fn oauth_flow_enforces_audience_scope_expiry_and_mailbox_scope() {
        let config = McpOAuthConfig::new("https://inbox.example.com/mcp");
        let claims = AccessTokenClaims::new(
            "user_1",
            vec!["https://inbox.example.com/mcp/".into()],
            vec!["profile".into(), "openid".into()],
            1_800,
        );
        let verifier = StaticAccessTokenVerifier::new(claims.clone());
        let mailboxes = vec![mailbox("A@Example.com"), mailbox("team@example.com")];
        let principal = authorize_oauth_request(
            &verifier,
            "opaque-token",
            &config,
            &clerk_user(),
            "owner@example.com",
            &mailboxes,
            1_000,
        )
        .await
        .unwrap();
        assert_eq!(principal.key_id, "clerk:user_1");
        assert_eq!(
            principal.mailbox_ids,
            vec!["a@example.com".to_string(), "team@example.com".to_string()]
        );

        let expired = StaticAccessTokenVerifier::new(AccessTokenClaims::new(
            "user_1",
            vec!["https://inbox.example.com/mcp".into()],
            vec!["profile".into()],
            500,
        ));
        assert!(authorize_oauth_request(
            &expired,
            "opaque-token",
            &config,
            &clerk_user(),
            "owner@example.com",
            &mailboxes,
            1_000,
        )
        .await
        .is_err());

        let wrong_audience = StaticAccessTokenVerifier::new(AccessTokenClaims::new(
            "user_1",
            vec!["https://other.example.com/mcp".into()],
            vec!["profile".into()],
            1_800,
        ));
        assert!(validate_access_token(
            &AccessTokenClaims::new(
                "user_1",
                vec!["https://other.example.com/mcp".into()],
                vec!["profile".into()],
                1_800,
            ),
            &config,
            1_000,
        )
        .is_err());
        assert!(authorize_oauth_request(
            &wrong_audience,
            "opaque-token",
            &config,
            &clerk_user(),
            "owner@example.com",
            &mailboxes,
            1_000,
        )
        .await
        .is_err());

        let missing_scope = AccessTokenClaims::new(
            "user_1",
            vec!["https://inbox.example.com/mcp".into()],
            vec!["openid".into()],
            1_800,
        );
        assert!(validate_access_token(&missing_scope, &config, 1_000).is_err());

        let wrong_subject = StaticAccessTokenVerifier::new(AccessTokenClaims::new(
            "user_2",
            vec!["https://inbox.example.com/mcp".into()],
            vec!["profile".into()],
            1_800,
        ));
        assert!(authorize_oauth_request(
            &wrong_subject,
            "opaque-token",
            &config,
            &clerk_user(),
            "owner@example.com",
            &mailboxes,
            1_000,
        )
        .await
        .is_err());
    }

    #[test]
    fn access_token_json_accepts_jwt_string_or_array_claims() {
        let claims: AccessTokenClaims = serde_json::from_str(
            r#"{"sub":"user_1","aud":"https://inbox.example.com/mcp","scope":"openid profile","exp":1800}"#,
        )
        .unwrap();
        assert_eq!(claims.audience, vec!["https://inbox.example.com/mcp"]);
        assert_eq!(claims.scopes, vec!["openid", "profile"]);

        let claims: AccessTokenClaims = serde_json::from_str(
            r#"{"sub":"user_1","aud":["a","b"],"scope":["openid"],"exp":1800}"#,
        )
        .unwrap();
        assert_eq!(claims.audience, vec!["a", "b"]);
        assert_eq!(claims.scopes, vec!["openid"]);
    }

    #[test]
    fn protected_resource_metadata_has_rfc9728_fields() {
        let config = McpOAuthConfig::new("https://inbox.example.com/mcp");
        let metadata =
            ProtectedResourceMetadata::new(&config, vec!["https://clerk.example.com".into()]);
        let value = serde_json::to_value(&metadata).unwrap();
        assert_eq!(value["resource"], "https://inbox.example.com/mcp");
        assert_eq!(value["scopes_supported"][0], "profile");
        assert_eq!(value["bearer_methods_supported"][0], "header");
        assert!(value["authorization_servers"].is_array());
    }

    #[test]
    fn oauth_principal_rejects_empty_mailbox_sets() {
        assert!(oauth_principal("user_1", &[]).is_none());
        assert!(oauth_principal("", &[mailbox("a@example.com")]).is_none());
    }

    #[tokio::test]
    async fn corrupted_key_store_fails_closed_instead_of_wiping_keys() {
        let store = store();
        store
            .seed_setting(MCP_API_KEYS_SETTING, serde_json::json!({"not": "an array"}))
            .await;
        let auth = McpAuthenticator::new(store);
        assert!(auth.records().await.is_err());
        assert!(auth
            .create_key("new", vec!["a@example.com".into()])
            .await
            .is_err());
    }

    #[test]
    fn oauth_enforces_nbf_and_path_case_sensitivity() {
        let config = McpOAuthConfig::new("https://inbox.example.com/MCP");
        let mut claims = AccessTokenClaims::new(
            "user_1",
            vec!["https://INBOX.EXAMPLE.COM/MCP/".into()],
            vec!["profile".into()],
            2_000,
        );
        claims.not_before = Some(1_500);
        assert!(validate_access_token(&claims, &config, 1_000).is_err());
        assert!(validate_access_token(&claims, &config, 1_600).is_ok());

        let wrong_path_case = AccessTokenClaims::new(
            "user_1",
            vec!["https://inbox.example.com/mcp".into()],
            vec!["profile".into()],
            2_000,
        );
        assert!(validate_access_token(&wrong_path_case, &config, 1_600).is_err());
    }
}
