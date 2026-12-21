//! Authentication helpers: Clerk JWKS verification (both MCP OAuth access tokens
//! and operator session tokens), Clerk Backend API user lookups, webhook HMAC
//! verification, and constant-time shared-secret checks.

use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use hmac::{Hmac, Mac};
use jsonwebtoken::{
    decode, decode_header,
    jwk::{Jwk, JwkSet},
    Algorithm, DecodingKey, Validation,
};
use reqwest::redirect::Policy;
use serde::Deserialize;
use sha2::Sha256;
use tokio::sync::RwLock;

use crate::{
    error::{Error, Result},
    mcp::{AccessTokenClaims, AccessTokenVerifier, ClerkUser},
    secrets::SecretString,
    security::redact,
};

type HmacSha256 = Hmac<Sha256>;

const JWKS_CACHE_TTL: Duration = Duration::from_secs(600);
const JWKS_REFRESH_MIN_INTERVAL: Duration = Duration::from_secs(30);
const JWKS_MAX_BYTES: usize = 512 * 1024;
const USER_CACHE_TTL: Duration = Duration::from_secs(60);
const USER_CACHE_MAX_ENTRIES: usize = 64;
const HTTP_TIMEOUT: Duration = Duration::from_secs(10);
const WEBHOOK_REPLAY_WINDOW_SECS: i64 = 300;
const CLERK_API_BASE: &str = "https://api.clerk.com";

#[derive(Debug, Clone)]
struct JwksCacheEntry {
    jwks: JwkSet,
    fetched_at: Instant,
}

/// Verifies Clerk-issued RS256/ES256 JWTs against a remote JWKS endpoint with
/// bounded TTL caching and automatic key-rotation refresh on unknown `kid`.
#[derive(Clone)]
pub struct ClerkJwksVerifier {
    jwks_url: Option<String>,
    expected_issuer: Option<String>,
    jwt_key_pem: Option<String>,
    client: reqwest::Client,
    cache: Arc<RwLock<Option<JwksCacheEntry>>>,
}

impl std::fmt::Debug for ClerkJwksVerifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClerkJwksVerifier")
            .field("configured", &self.is_configured())
            .field("has_jwt_key", &self.jwt_key_pem.is_some())
            .field("expected_issuer", &self.expected_issuer)
            .finish()
    }
}

impl ClerkJwksVerifier {
    pub fn new(jwks_url: Option<String>, expected_issuer: Option<String>) -> Self {
        let client = reqwest::Client::builder()
            .redirect(Policy::none())
            .connect_timeout(HTTP_TIMEOUT)
            .timeout(HTTP_TIMEOUT)
            .build()
            .expect("reqwest client");
        Self {
            jwks_url,
            expected_issuer,
            jwt_key_pem: None,
            client,
            cache: Arc::new(RwLock::new(None)),
        }
    }

    /// Attach an optional static PEM public key (`CLERK_JWT_KEY`) so tokens
    /// verify without fetching JWKS, matching upstream Cloudflare secrets.
    pub fn with_jwt_key(mut self, pem: Option<String>) -> Self {
        self.jwt_key_pem = pem
            .map(|raw| raw.replace("\\n", "\n").trim().to_string())
            .filter(|s| !s.is_empty());
        self
    }

    pub fn is_configured(&self) -> bool {
        self.jwks_url.is_some() || self.jwt_key_pem.is_some()
    }

    async fn fetch_jwks(&self) -> Result<JwkSet> {
        let url = self
            .jwks_url
            .as_deref()
            .ok_or_else(|| Error::config("CLERK_JWKS_URL / CLERK_ISSUER is not configured"))?;
        let mut resp =
            self.client.get(url).send().await.map_err(|e| {
                Error::config(format!("JWKS fetch failed: {}", redact(&e.to_string())))
            })?;
        if !resp.status().is_success() {
            return Err(Error::config(format!(
                "JWKS endpoint returned HTTP {}",
                resp.status().as_u16()
            )));
        }
        let mut body = Vec::new();
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| Error::config(format!("JWKS read failed: {}", redact(&e.to_string()))))?
        {
            if body.len().saturating_add(chunk.len()) > JWKS_MAX_BYTES {
                return Err(Error::config("JWKS response exceeds maximum allowed size"));
            }
            body.extend_from_slice(&chunk);
        }
        let jwks: JwkSet = serde_json::from_slice(&body)
            .map_err(|e| Error::Parse(format!("invalid JWKS JSON: {e}")))?;
        let mut guard = self.cache.write().await;
        *guard = Some(JwksCacheEntry {
            jwks: jwks.clone(),
            fetched_at: Instant::now(),
        });
        Ok(jwks)
    }

    async fn find_jwk(&self, kid: &str) -> Result<Jwk> {
        let (cached_match, should_refresh) = {
            let guard = self.cache.read().await;
            match guard.as_ref() {
                Some(entry) if entry.fetched_at.elapsed() < JWKS_CACHE_TTL => {
                    let found = entry.jwks.find(kid).cloned();
                    let stale_for_refresh = entry.fetched_at.elapsed() >= JWKS_REFRESH_MIN_INTERVAL;
                    (found, stale_for_refresh)
                }
                _ => (None, true),
            }
        };
        if let Some(jwk) = cached_match {
            return Ok(jwk);
        }
        if !should_refresh {
            return Err(auth_error("signing key not found in JWKS cache"));
        }
        let refreshed = self.fetch_jwks().await?;
        refreshed
            .find(kid)
            .cloned()
            .ok_or_else(|| auth_error("JWT signing key (kid) not found in Clerk JWKS"))
    }

    async fn decode_with_jwks<T>(&self, token: &str) -> Result<T>
    where
        T: for<'de> Deserialize<'de>,
    {
        if !self.is_configured() {
            return Err(Error::config(
                "Clerk JWT verification is not configured (set CLERK_JWT_KEY, CLERK_PUBLISHABLE_KEY, CLERK_ISSUER, or CLERK_JWKS_URL)",
            ));
        }
        let header = decode_header(token).map_err(|_| auth_error("malformed JWT header"))?;
        let alg = match header.alg {
            Algorithm::RS256 => Algorithm::RS256,
            Algorithm::ES256 => Algorithm::ES256,
            _ => return Err(auth_error("unsupported JWT signing algorithm")),
        };

        let mut validation = Validation::new(alg);
        validation.validate_exp = true;
        validation.validate_nbf = true;
        validation.validate_aud = false;
        validation.leeway = 30;
        if let Some(iss) = self
            .expected_issuer
            .as_deref()
            .map(|s| s.trim().trim_end_matches('/'))
            .filter(|s| !s.is_empty())
        {
            validation.set_issuer(&[iss]);
        }

        // Prefer static CLERK_JWT_KEY PEM when configured (matches existing Cloudflare secret).
        if let Some(pem) = self.jwt_key_pem.as_deref() {
            let static_key = match alg {
                Algorithm::RS256 => DecodingKey::from_rsa_pem(pem.as_bytes()),
                Algorithm::ES256 => DecodingKey::from_ec_pem(pem.as_bytes()),
                _ => unreachable!(),
            };
            if let Ok(decoding_key) = static_key {
                if let Ok(data) = decode::<T>(token, &decoding_key, &validation) {
                    return Ok(data.claims);
                }
                if self.jwks_url.is_none() {
                    return Err(auth_error("JWT signature or claims validation failed"));
                }
            }
        }

        let kid = header
            .kid
            .as_deref()
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| auth_error("JWT header missing kid"))?;
        let jwk = self.find_jwk(kid).await?;
        let decoding_key = DecodingKey::from_jwk(&jwk)
            .map_err(|_| auth_error("invalid JWK material for token verification"))?;

        let data = decode::<T>(token, &decoding_key, &validation)
            .map_err(|_| auth_error("JWT signature or claims validation failed"))?;
        Ok(data.claims)
    }

    /// Verify a Clerk operator session token for `/api/*` routes. Unlike MCP
    /// OAuth access tokens, Clerk session tokens typically omit `aud`/`scope`.
    pub async fn verify_session_token(&self, token: &str) -> Result<SessionClaims> {
        let claims: SessionClaims = self.decode_with_jwks(token).await?;
        if claims.subject.trim().is_empty() {
            return Err(auth_error("session token missing subject"));
        }
        if let Some(expected) = self
            .expected_issuer
            .as_deref()
            .map(|s| s.trim().trim_end_matches('/'))
            .filter(|s| !s.is_empty())
        {
            let actual = claims
                .issuer
                .as_deref()
                .map(|s| s.trim().trim_end_matches('/'));
            if actual != Some(expected) {
                return Err(auth_error("session token issuer mismatch"));
            }
        }
        Ok(claims)
    }
}

#[async_trait]
impl AccessTokenVerifier for ClerkJwksVerifier {
    async fn verify(&self, token: &str) -> Result<AccessTokenClaims> {
        self.decode_with_jwks::<AccessTokenClaims>(token).await
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct SessionClaims {
    #[serde(rename = "sub")]
    pub subject: String,
    #[serde(rename = "iss", default)]
    pub issuer: Option<String>,
    #[serde(rename = "exp")]
    pub expires_at: i64,
    #[serde(rename = "nbf", default)]
    pub not_before: Option<i64>,
}

#[derive(Debug, Clone)]
struct CachedClerkUser {
    user: ClerkUser,
    fetched_at: Instant,
}

/// Fetches Clerk user profiles (used to enforce `is_allowed_clerk_mcp_user` on
/// verified primary emails) with a small bounded in-memory TTL cache.
#[derive(Clone)]
pub struct ClerkUserClient {
    secret_key: Option<SecretString>,
    base_url: String,
    client: reqwest::Client,
    cache: Arc<RwLock<HashMap<String, CachedClerkUser>>>,
}

impl std::fmt::Debug for ClerkUserClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClerkUserClient")
            .field("configured", &self.secret_key.is_some())
            .finish()
    }
}

impl ClerkUserClient {
    pub fn new(secret_key: Option<SecretString>) -> Self {
        Self::with_base_url(secret_key, CLERK_API_BASE)
    }

    pub fn with_base_url(secret_key: Option<SecretString>, base_url: impl Into<String>) -> Self {
        let client = reqwest::Client::builder()
            .redirect(Policy::none())
            .connect_timeout(HTTP_TIMEOUT)
            .timeout(HTTP_TIMEOUT)
            .build()
            .expect("reqwest client");
        Self {
            secret_key,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            client,
            cache: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub fn is_configured(&self) -> bool {
        self.secret_key.is_some()
    }

    pub async fn get_user(&self, user_id: &str) -> Result<ClerkUser> {
        let user_id = user_id.trim();
        if !is_safe_clerk_user_id(user_id) {
            return Err(auth_error("invalid Clerk user identifier"));
        }
        if let Some(entry) = self.cache.read().await.get(user_id) {
            if entry.fetched_at.elapsed() < USER_CACHE_TTL {
                return Ok(entry.user.clone());
            }
        }
        let secret = self
            .secret_key
            .as_ref()
            .ok_or_else(|| Error::config("CLERK_SECRET_KEY is not configured"))?;
        let url = format!("{}/v1/users/{user_id}", self.base_url);
        let resp = self
            .client
            .get(&url)
            .bearer_auth(secret.expose())
            .send()
            .await
            .map_err(|e| {
                Error::config(format!(
                    "Clerk user lookup failed: {}",
                    redact(&e.to_string())
                ))
            })?;
        if !resp.status().is_success() {
            return Err(auth_error(format!(
                "Clerk user lookup returned HTTP {}",
                resp.status().as_u16()
            )));
        }
        let raw: ClerkApiUser = resp
            .json()
            .await
            .map_err(|e| Error::Parse(format!("invalid Clerk user JSON: {e}")))?;
        let user = raw.into_clerk_user();
        let mut cache = self.cache.write().await;
        if cache.len() >= USER_CACHE_MAX_ENTRIES {
            cache.retain(|_, entry| entry.fetched_at.elapsed() < USER_CACHE_TTL);
            if cache.len() >= USER_CACHE_MAX_ENTRIES {
                cache.clear();
            }
        }
        cache.insert(
            user_id.to_string(),
            CachedClerkUser {
                user: user.clone(),
                fetched_at: Instant::now(),
            },
        );
        Ok(user)
    }
}

/// Clerk REST API returns snake_case fields whereas [`ClerkUser`] uses camelCase.
#[derive(Debug, Deserialize)]
struct ClerkApiUser {
    id: String,
    #[serde(default)]
    primary_email_address_id: Option<String>,
    #[serde(default)]
    email_addresses: Vec<ClerkApiEmail>,
}

#[derive(Debug, Deserialize)]
struct ClerkApiEmail {
    id: String,
    email_address: String,
    #[serde(default)]
    verification: Option<crate::mcp::ClerkEmailVerification>,
}

impl ClerkApiUser {
    fn into_clerk_user(self) -> ClerkUser {
        ClerkUser {
            id: self.id,
            primary_email_address_id: self.primary_email_address_id,
            email_addresses: self
                .email_addresses
                .into_iter()
                .map(|e| crate::mcp::ClerkEmailAddress {
                    id: e.id,
                    email_address: e.email_address,
                    verification: e.verification,
                })
                .collect(),
        }
    }
}

fn is_safe_clerk_user_id(user_id: &str) -> bool {
    !user_id.is_empty()
        && user_id.len() <= 128
        && user_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// Derive a domain-separated 256-bit HMAC subkey (lowercase hex) from a
/// master secret so existing Cloudflare deployments do not need extra secrets
/// beyond `LLM_ENCRYPTION_KEY`.
pub fn derive_subkey_hex(master_secret: &str, label: &str) -> String {
    let mut mac = HmacSha256::new_from_slice(master_secret.as_bytes())
        .expect("HMAC accepts keys of any length");
    mac.update(label.as_bytes());
    let bytes = mac.finalize().into_bytes();
    let mut hex = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

/// Verify an inbound webhook HMAC-SHA256 signature computed over
/// `"{timestamp}.{raw_body}"` with a ±300 s replay window. Accepts an optional
/// `sha256=` prefix on the hex signature header.
pub fn verify_webhook_signature(
    secret: &str,
    timestamp_header: &str,
    raw_body: &[u8],
    signature_header: &str,
    now_secs: i64,
) -> Result<()> {
    if secret.is_empty() {
        return Err(Error::config("WEBHOOK_SIGNING_SECRET is empty"));
    }
    let ts_str = timestamp_header.trim();
    let ts: i64 = ts_str
        .parse()
        .map_err(|_| auth_error("invalid webhook timestamp header"))?;
    if now_secs.saturating_sub(ts).unsigned_abs() > WEBHOOK_REPLAY_WINDOW_SECS as u64 {
        return Err(auth_error("webhook timestamp outside replay window"));
    }
    let hex_sig = signature_header
        .trim()
        .strip_prefix("sha256=")
        .or_else(|| signature_header.trim().strip_prefix("SHA256="))
        .unwrap_or(signature_header.trim());
    let sig_bytes =
        decode_hex_32(hex_sig).ok_or_else(|| auth_error("invalid webhook signature encoding"))?;

    let mut mac = HmacSha256::new_from_slice(secret.as_bytes())
        .map_err(|_| Error::config("invalid webhook signing secret"))?;
    mac.update(ts_str.as_bytes());
    mac.update(b".");
    mac.update(raw_body);
    mac.verify_slice(&sig_bytes)
        .map_err(|_| auth_error("webhook signature mismatch"))
}

/// Constant-time verification of `Authorization: Bearer <secret>`.
pub fn verify_shared_secret(auth_header: Option<&str>, expected: &str) -> bool {
    if expected.is_empty() {
        return false;
    }
    let Some(header) = auth_header else {
        return false;
    };
    let Some((scheme, token)) = header.trim().split_once(' ') else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("bearer") {
        return false;
    }
    constant_time_eq(token.trim().as_bytes(), expected.as_bytes())
}

/// Extract a non-empty bearer token string without inspecting its format.
pub fn extract_bearer_token(auth_header: Option<&str>) -> Option<&str> {
    let header = auth_header?.trim();
    let (scheme, token) = header.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = token.trim();
    (!token.is_empty()).then_some(token)
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut diff = 0u8;
    for (a, b) in left.iter().zip(right) {
        diff |= a ^ b;
    }
    diff == 0
}

fn decode_hex_32(input: &str) -> Option<[u8; 32]> {
    if input.len() != 64 {
        return None;
    }
    let bytes = input.as_bytes();
    let mut out = [0u8; 32];
    for (idx, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[idx * 2])?;
        let lo = hex_nibble(bytes[idx * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn auth_error(reason: impl Into<String>) -> Error {
    Error::PolicyDenied {
        capability: "auth".into(),
        caller: "http".into(),
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sign(secret: &str, ts: i64, body: &[u8]) -> String {
        let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(ts.to_string().as_bytes());
        mac.update(b".");
        mac.update(body);
        let bytes = mac.finalize().into_bytes();
        let mut hex = String::with_capacity(64);
        for b in bytes {
            use std::fmt::Write as _;
            let _ = write!(hex, "{b:02x}");
        }
        hex
    }

    #[test]
    fn webhook_signature_accepts_valid_and_sha256_prefix() {
        let body = b"From: a@example.com\r\n\r\nHello";
        let sig = sign("top-secret", 1_700_000_000, body);
        assert!(
            verify_webhook_signature("top-secret", "1700000000", body, &sig, 1_700_000_060).is_ok()
        );
        let prefixed = format!("sha256={}", sig.to_ascii_uppercase());
        assert!(verify_webhook_signature(
            "top-secret",
            "1700000000",
            body,
            &prefixed,
            1_700_000_299
        )
        .is_ok());
    }

    #[test]
    fn webhook_signature_rejects_tampered_stale_and_wrong_secret() {
        let body = b"From: a@example.com\r\n\r\nHello";
        let sig = sign("top-secret", 1_700_000_000, body);
        assert!(verify_webhook_signature(
            "top-secret",
            "1700000000",
            b"From: evil@example.com\r\n\r\nHello",
            &sig,
            1_700_000_010
        )
        .is_err());
        assert!(
            verify_webhook_signature("top-secret", "1700000000", body, &sig, 1_700_000_301)
                .is_err()
        );
        assert!(
            verify_webhook_signature("top-secret", "1700000000", body, &sig, 1_699_999_699)
                .is_err()
        );
        assert!(
            verify_webhook_signature("wrong-secret", "1700000000", body, &sig, 1_700_000_010)
                .is_err()
        );
        assert!(
            verify_webhook_signature("top-secret", "not-a-ts", body, &sig, 1_700_000_010).is_err()
        );
        assert!(
            verify_webhook_signature("top-secret", "1700000000", body, "abcd", 1_700_000_010)
                .is_err()
        );
    }

    #[test]
    fn shared_secret_checks_scheme_and_exact_match() {
        assert!(verify_shared_secret(Some("Bearer s3cr3t"), "s3cr3t"));
        assert!(verify_shared_secret(Some("bearer  s3cr3t "), "s3cr3t"));
        assert!(!verify_shared_secret(Some("Basic s3cr3t"), "s3cr3t"));
        assert!(!verify_shared_secret(Some("Bearer s3cr3t2"), "s3cr3t"));
        assert!(!verify_shared_secret(None, "s3cr3t"));
        assert!(!verify_shared_secret(Some("Bearer "), ""));
    }

    #[test]
    fn derive_subkey_hex_is_deterministic_and_domain_separated() {
        let a = derive_subkey_hex("master", "agentic-inbox:webhook-signing:v1");
        let b = derive_subkey_hex("master", "agentic-inbox:internal-cron:v1");
        assert_eq!(a.len(), 64);
        assert_eq!(b.len(), 64);
        assert_ne!(a, b);
        assert_eq!(
            a,
            derive_subkey_hex("master", "agentic-inbox:webhook-signing:v1")
        );
    }

    #[test]
    fn clerk_user_id_validator_rejects_traversal() {
        assert!(is_safe_clerk_user_id("user_2abcXYZ-123"));
        assert!(!is_safe_clerk_user_id(""));
        assert!(!is_safe_clerk_user_id("../admin"));
        assert!(!is_safe_clerk_user_id("user/123"));
        assert!(!is_safe_clerk_user_id("user?x=1"));
    }
}
