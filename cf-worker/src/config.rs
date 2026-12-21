//! Worker environment configuration reusing all existing `agentic-inbox` Cloudflare vars/secrets.

use agentic_inbox_pipeline::{
    error::{Error, Result},
    secrets::SecretString,
};
use base64::{engine::general_purpose, Engine as _};
use worker::Env;

#[derive(Debug, Clone)]
pub struct WorkerConfig {
    pub database_url: SecretString,
    pub llm_encryption_key: SecretString,
    pub mcp_resource_url: String,
    pub clerk_issuer: Option<String>,
    pub clerk_jwks_url: Option<String>,
    pub clerk_jwt_key: Option<SecretString>,
    pub clerk_secret_key: Option<SecretString>,
    pub clerk_allowed_email: String,
    pub domains: Vec<String>,
    pub email_addresses: Vec<String>,
    pub smtp_host: Option<String>,
    pub smtp_port: u16,
    pub smtp_username: Option<String>,
    pub smtp_password: Option<SecretString>,
    pub smtp_from_name: Option<String>,
    pub cors_allowed_origins: Vec<String>,
    pub max_attachment_bytes: usize,
}

impl WorkerConfig {
    pub fn from_env(env: &Env) -> Result<Self> {
        let required = |key: &str| -> Result<String> {
            env.var(key)
                .or_else(|_| env.secret(key))
                .map(|v| v.to_string().trim().to_string())
                .ok()
                .filter(|v| !v.is_empty())
                .ok_or_else(|| Error::config(format!("missing required Cloudflare var/secret: {key}")))
        };
        let optional = |key: &str| -> Option<String> {
            env.var(key)
                .or_else(|_| env.secret(key))
                .map(|v| v.to_string().trim().to_string())
                .ok()
                .filter(|v| !v.is_empty())
        };

        let database_url = SecretString::new(required("DATABASE_URL")?);
        let llm_encryption_key = SecretString::new(required("LLM_ENCRYPTION_KEY")?);
        let clerk_allowed_email = required("CLERK_ALLOWED_EMAIL")?;
        let mcp_resource_url =
            optional("MCP_RESOURCE_URL").unwrap_or_else(|| "https://localhost/mcp".into());

        let clerk_publishable_key = optional("CLERK_PUBLISHABLE_KEY");
        let clerk_issuer = optional("CLERK_ISSUER").or_else(|| {
            clerk_publishable_key
                .as_deref()
                .and_then(derive_clerk_issuer_from_publishable_key)
        });
        let clerk_jwks_url = optional("CLERK_JWKS_URL").or_else(|| {
            clerk_issuer
                .as_deref()
                .map(|iss| format!("{}/.well-known/jwks.json", iss.trim_end_matches('/')))
        });
        let clerk_jwt_key = optional("CLERK_JWT_KEY").map(SecretString::new);
        let clerk_secret_key = optional("CLERK_SECRET_KEY").map(SecretString::new);

        let domains = optional("DOMAINS")
            .unwrap_or_default()
            .split(',')
            .map(|d| d.trim().to_ascii_lowercase())
            .filter(|d| !d.is_empty())
            .collect();

        // Wrangler JSON array vars come back via `to_string()` as e.g. `[]` or comma-joined.
        let email_addresses = optional("EMAIL_ADDRESSES")
            .map(|raw| parse_email_addresses(&raw))
            .unwrap_or_default();

        let smtp_port = optional("ZOHO_SMTP_PORT")
            .as_deref()
            .and_then(|p| p.parse::<u16>().ok())
            .unwrap_or(587);

        let cors_allowed_origins = optional("CORS_ALLOWED_ORIGINS")
            .unwrap_or_default()
            .split(',')
            .map(|o| o.trim().to_string())
            .filter(|o| !o.is_empty())
            .collect();

        Ok(Self {
            database_url,
            llm_encryption_key,
            mcp_resource_url,
            clerk_issuer,
            clerk_jwks_url,
            clerk_jwt_key,
            clerk_secret_key,
            clerk_allowed_email,
            domains,
            email_addresses,
            smtp_host: optional("ZOHO_SMTP_HOST"),
            smtp_port,
            smtp_username: optional("ZOHO_SMTP_USERNAME"),
            smtp_password: optional("ZOHO_SMTP_PASSWORD").map(SecretString::new),
            smtp_from_name: optional("ZOHO_SMTP_FROM_NAME"),
            cors_allowed_origins,
            max_attachment_bytes: 5 * 1024 * 1024,
        })
    }

    pub fn smtp_configured(&self) -> bool {
        self.smtp_host.is_some() && self.smtp_username.is_some() && self.smtp_password.is_some()
    }

    pub fn default_from_address(&self) -> String {
        self.smtp_username
            .clone()
            .or_else(|| self.domains.first().map(|d| format!("mail@{d}")))
            .unwrap_or_else(|| "notifications@localhost".into())
    }
}

pub fn parse_email_addresses(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.starts_with('[') {
        if let Ok(items) = serde_json::from_str::<Vec<String>>(trimmed) {
            return items
                .into_iter()
                .map(|a| a.trim().to_ascii_lowercase())
                .filter(|a| !a.is_empty())
                .collect();
        }
    }
    trimmed
        .split(',')
        .map(|a| a.trim().to_ascii_lowercase())
        .filter(|a| !a.is_empty())
        .collect()
}

pub fn derive_clerk_issuer_from_publishable_key(pk: &str) -> Option<String> {
    let trimmed = pk.trim();
    let encoded = trimmed
        .strip_prefix("pk_test_")
        .or_else(|| trimmed.strip_prefix("pk_live_"))?;
    let padded = match encoded.len() % 4 {
        2 => format!("{encoded}=="),
        3 => format!("{encoded}="),
        _ => encoded.to_string(),
    };
    let bytes = general_purpose::STANDARD
        .decode(&padded)
        .or_else(|_| general_purpose::URL_SAFE.decode(&padded))
        .ok()?;
    let host = String::from_utf8(bytes)
        .ok()?
        .trim()
        .trim_end_matches('$')
        .trim_end_matches('/')
        .to_string();
    if host.is_empty() || host.contains(['/', ' ', '?', '#']) {
        return None;
    }
    Some(format!("https://{host}"))
}
