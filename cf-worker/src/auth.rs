//! Clerk JWT verification using native Cloudflare Web Crypto (`crypto.subtle`)
//! so zero C/ring dependencies are needed on `wasm32-unknown-unknown`.

use agentic_inbox_pipeline::{
    clock::now_unix_secs,
    error::{Error, Result},
    mcp::{AccessTokenClaims, AccessTokenVerifier, ClerkEmailAddress, ClerkEmailVerification, ClerkUser},
    secrets::SecretString,
    security::redact,
};
use async_trait::async_trait;
use base64::{engine::general_purpose, Engine as _};
use js_sys::{Array, Object, Reflect, Uint8Array};
use serde::Deserialize;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use web_sys::{Crypto, CryptoKey, SubtleCrypto};

const CLERK_API_BASE: &str = "https://api.clerk.com";

#[derive(Debug, Clone)]
pub struct WebCryptoJwtVerifier {
    jwt_key_pem: Option<String>,
    jwks_url: Option<String>,
    expected_issuer: Option<String>,
    client: reqwest::Client,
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

#[derive(Debug, Deserialize)]
struct JwtHeader {
    alg: String,
    #[serde(default)]
    kid: Option<String>,
}

impl WebCryptoJwtVerifier {
    pub fn new(
        jwt_key_pem: Option<String>,
        jwks_url: Option<String>,
        expected_issuer: Option<String>,
    ) -> Self {
        Self {
            jwt_key_pem: jwt_key_pem
                .map(|raw| raw.replace("\\n", "\n").trim().to_string())
                .filter(|s| !s.is_empty()),
            jwks_url,
            expected_issuer,
            client: reqwest::Client::new(),
        }
    }

    pub async fn verify_session_token(&self, token: &str) -> Result<SessionClaims> {
        let claims: SessionClaims = self.verify_raw(token).await?;
        if claims.subject.trim().is_empty() {
            return Err(auth_error("session token missing subject"));
        }
        self.check_time_and_issuer(claims.expires_at, claims.not_before, claims.issuer.as_deref())?;
        Ok(claims)
    }

    fn check_time_and_issuer(
        &self,
        exp: i64,
        nbf: Option<i64>,
        iss: Option<&str>,
    ) -> Result<()> {
        let now = now_unix_secs();
        if exp + 30 <= now {
            return Err(auth_error("JWT expired"));
        }
        if let Some(nbf_val) = nbf {
            if nbf_val - 30 > now {
                return Err(auth_error("JWT not yet valid"));
            }
        }
        if let Some(expected) = self
            .expected_issuer
            .as_deref()
            .map(|s| s.trim().trim_end_matches('/'))
            .filter(|s| !s.is_empty())
        {
            let actual = iss.map(|s| s.trim().trim_end_matches('/'));
            if actual != Some(expected) {
                return Err(auth_error("JWT issuer mismatch"));
            }
        }
        Ok(())
    }

    async fn verify_raw<T>(&self, token: &str) -> Result<T>
    where
        T: for<'de> Deserialize<'de>,
    {
        let mut parts = token.split('.');
        let (Some(h_b64), Some(p_b64), Some(s_b64), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(auth_error("malformed JWT structure"));
        };
        let header_bytes = decode_b64url(h_b64)?;
        let header: JwtHeader = serde_json::from_slice(&header_bytes)
            .map_err(|_| auth_error("malformed JWT header JSON"))?;
        let alg = header.alg.as_str();
        if alg != "RS256" && alg != "ES256" {
            return Err(auth_error("unsupported JWT signing algorithm"));
        }

        let signing_input = format!("{h_b64}.{p_b64}");
        let sig_bytes = decode_b64url(s_b64)?;

        let subtle = get_subtle_crypto()?;
        let mut verified = false;

        if let Some(pem) = self.jwt_key_pem.as_deref() {
            if let Ok(key) = import_spki_key(&subtle, pem, alg).await {
                verified = verify_sig(&subtle, &key, alg, signing_input.as_bytes(), &sig_bytes)
                    .await
                    .unwrap_or(false);
            }
        }

        if !verified {
            if let Some(jwks_url) = self.jwks_url.as_deref() {
                if let Some(kid) = header.kid.as_deref().filter(|k| !k.trim().is_empty()) {
                    let key = fetch_jwk_key(&self.client, &subtle, jwks_url, kid, alg).await?;
                    verified =
                        verify_sig(&subtle, &key, alg, signing_input.as_bytes(), &sig_bytes)
                            .await
                            .unwrap_or(false);
                }
            }
        }

        if !verified {
            return Err(auth_error("JWT signature verification failed"));
        }
        let payload_bytes = decode_b64url(p_b64)?;
        serde_json::from_slice::<T>(&payload_bytes)
            .map_err(|_| auth_error("invalid JWT payload claims"))
    }
}

#[async_trait(?Send)]
impl AccessTokenVerifier for WebCryptoJwtVerifier {
    async fn verify(&self, token: &str) -> Result<AccessTokenClaims> {
        let claims: AccessTokenClaims = self.verify_raw(token).await?;
        self.check_time_and_issuer(claims.expires_at, claims.not_before, claims.issuer.as_deref())?;
        Ok(claims)
    }
}

#[derive(Clone)]
pub struct ClerkUserClient {
    secret_key: Option<SecretString>,
    client: reqwest::Client,
}

impl std::fmt::Debug for ClerkUserClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClerkUserClient")
            .field("configured", &self.secret_key.is_some())
            .finish()
    }
}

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
    verification: Option<ClerkEmailVerification>,
}

impl ClerkUserClient {
    pub fn new(secret_key: Option<SecretString>) -> Self {
        Self {
            secret_key,
            client: reqwest::Client::new(),
        }
    }

    pub async fn get_user(&self, user_id: &str) -> Result<ClerkUser> {
        let user_id = user_id.trim();
        if user_id.is_empty()
            || user_id.len() > 128
            || !user_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(auth_error("invalid Clerk user identifier"));
        }
        let secret = self
            .secret_key
            .as_ref()
            .ok_or_else(|| Error::config("CLERK_SECRET_KEY is not configured"))?;
        let resp = self
            .client
            .get(format!("{CLERK_API_BASE}/v1/users/{user_id}"))
            .bearer_auth(secret.expose())
            .send()
            .await
            .map_err(|e| Error::config(format!("Clerk user lookup failed: {}", redact(&e.to_string()))))?;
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
        Ok(ClerkUser {
            id: raw.id,
            primary_email_address_id: raw.primary_email_address_id,
            email_addresses: raw
                .email_addresses
                .into_iter()
                .map(|e| ClerkEmailAddress {
                    id: e.id,
                    email_address: e.email_address,
                    verification: e.verification,
                })
                .collect(),
        })
    }
}

pub fn extract_bearer_token(auth_header: Option<&str>) -> Option<&str> {
    let header = auth_header?.trim();
    let (scheme, token) = header.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = token.trim();
    (!token.is_empty()).then_some(token)
}

/// Read a Clerk session token from `Authorization: Bearer ...` or the
/// same-origin `__session` cookie sent by `@clerk/react-router`.
pub fn extract_session_token(req: &worker::Request) -> Option<String> {
    if let Ok(Some(auth)) = req.headers().get("Authorization") {
        if let Some(tok) = extract_bearer_token(Some(&auth)) {
            return Some(tok.to_string());
        }
    }
    let cookie_header = req.headers().get("Cookie").ok().flatten()?;
    for seg in cookie_header.split(';') {
        let (k, v) = seg.split_once('=')?;
        if k.trim() == "__session" {
            let raw = v.trim();
            if raw.is_empty() {
                continue;
            }
            return Some(
                url::form_urlencoded::parse(format!("v={raw}").as_bytes())
                    .find(|(key, _)| key == "v")
                    .map(|(_, val)| val.into_owned())
                    .unwrap_or_else(|| raw.to_string()),
            );
        }
    }
    None
}

fn decode_b64url(input: &str) -> Result<Vec<u8>> {
    general_purpose::URL_SAFE_NO_PAD
        .decode(input)
        .or_else(|_| general_purpose::URL_SAFE.decode(input))
        .map_err(|_| auth_error("invalid base64url encoding in JWT"))
}

fn get_subtle_crypto() -> Result<SubtleCrypto> {
    let crypto_val = Reflect::get(&js_sys::global(), &JsValue::from_str("crypto"))
        .map_err(|_| auth_error("Web Crypto unavailable"))?;
    let crypto: Crypto = crypto_val.unchecked_into();
    Ok(crypto.subtle())
}

fn spki_der_from_pem(pem: &str) -> Result<Vec<u8>> {
    let body: String = pem
        .lines()
        .filter(|l| !l.trim().starts_with("-----"))
        .map(str::trim)
        .collect();
    general_purpose::STANDARD
        .decode(body)
        .map_err(|_| auth_error("invalid CLERK_JWT_KEY PEM"))
}

fn algorithm_object(alg: &str) -> Object {
    let obj = Object::new();
    if alg == "ES256" {
        let _ = Reflect::set(&obj, &"name".into(), &"ECDSA".into());
        let _ = Reflect::set(&obj, &"namedCurve".into(), &"P-256".into());
    } else {
        let _ = Reflect::set(&obj, &"name".into(), &"RSASSA-PKCS1-v1_5".into());
        let _ = Reflect::set(&obj, &"hash".into(), &"SHA-256".into());
    }
    obj
}

fn verify_params_object(alg: &str) -> Object {
    let obj = Object::new();
    if alg == "ES256" {
        let _ = Reflect::set(&obj, &"name".into(), &"ECDSA".into());
        let _ = Reflect::set(&obj, &"hash".into(), &"SHA-256".into());
    } else {
        let _ = Reflect::set(&obj, &"name".into(), &"RSASSA-PKCS1-v1_5".into());
    }
    obj
}

async fn import_spki_key(subtle: &SubtleCrypto, pem: &str, alg: &str) -> Result<CryptoKey> {
    let der = spki_der_from_pem(pem)?;
    let der_arr = Uint8Array::from(der.as_slice());
    let usages = Array::of1(&JsValue::from_str("verify"));
    let promise = subtle
        .import_key_with_object("spki", &der_arr, &algorithm_object(alg), false, &usages)
        .map_err(|_| auth_error("Web Crypto importKey failed"))?;
    let val = JsFuture::from(promise)
        .await
        .map_err(|_| auth_error("Web Crypto SPKI import rejected"))?;
    Ok(val.unchecked_into())
}

async fn fetch_jwk_key(
    client: &reqwest::Client,
    subtle: &SubtleCrypto,
    jwks_url: &str,
    kid: &str,
    alg: &str,
) -> Result<CryptoKey> {
    let resp = client
        .get(jwks_url)
        .send()
        .await
        .map_err(|e| Error::config(format!("JWKS fetch failed: {}", redact(&e.to_string()))))?;
    if !resp.status().is_success() {
        return Err(Error::config(format!(
            "JWKS returned HTTP {}",
            resp.status().as_u16()
        )));
    }
    let jwks: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| Error::Parse(format!("invalid JWKS JSON: {e}")))?;
    let jwk = jwks
        .get("keys")
        .and_then(serde_json::Value::as_array)
        .and_then(|keys| keys.iter().find(|k| k.get("kid").and_then(|v| v.as_str()) == Some(kid)))
        .ok_or_else(|| auth_error("signing kid not found in JWKS"))?;
    let jwk_js = js_sys::JSON::parse(&jwk.to_string())
        .map_err(|_| auth_error("failed to parse JWK object"))?;
    let jwk_obj: Object = jwk_js.unchecked_into();
    let usages = Array::of1(&JsValue::from_str("verify"));
    let promise = subtle
        .import_key_with_object("jwk", &jwk_obj, &algorithm_object(alg), false, &usages)
        .map_err(|_| auth_error("Web Crypto JWK importKey failed"))?;
    let val = JsFuture::from(promise)
        .await
        .map_err(|_| auth_error("Web Crypto JWK import rejected"))?;
    Ok(val.unchecked_into())
}

async fn verify_sig(
    subtle: &SubtleCrypto,
    key: &CryptoKey,
    alg: &str,
    data: &[u8],
    sig: &[u8],
) -> Result<bool> {
    let data_arr = Uint8Array::from(data);
    let sig_arr = Uint8Array::from(sig);
    let promise = subtle
        .verify_with_object_and_buffer_source_and_buffer_source(
            &verify_params_object(alg),
            key,
            &sig_arr,
            &data_arr,
        )
        .map_err(|_| auth_error("Web Crypto verify call failed"))?;
    let val = JsFuture::from(promise)
        .await
        .map_err(|_| auth_error("Web Crypto verify rejected"))?;
    Ok(val.as_bool().unwrap_or(false))
}

fn auth_error(reason: impl Into<String>) -> Error {
    Error::PolicyDenied {
        capability: "auth".into(),
        caller: "worker".into(),
        reason: reason.into(),
    }
}
