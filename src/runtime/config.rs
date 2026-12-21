//! Environment-driven server configuration matching upstream variable names.

use base64::{engine::general_purpose, Engine as _};

use crate::{
    error::{Error, Result},
    secrets::SecretString,
};

pub const WEBHOOK_SUBKEY_LABEL: &str = "agentic-inbox:webhook-signing:v1";
pub const INTERNAL_SUBKEY_LABEL: &str = "agentic-inbox:internal-cron:v1";

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub port: u16,
    pub database_url: SecretString,
    pub llm_encryption_key: SecretString,
    pub webhook_signing_secret: SecretString,
    pub internal_shared_secret: SecretString,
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
    pub cloudflare_account_id: Option<String>,
    pub cloudflare_api_token: Option<SecretString>,
    pub cors_allowed_origins: Vec<String>,
    pub allow_loopback_providers: bool,
    pub max_webhook_bytes: usize,
    pub max_attachment_bytes: usize,
}

impl ServerConfig {
    pub fn from_env() -> Result<Self> {
        let required = |key: &str| -> Result<String> {
            std::env::var(key)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
                .ok_or_else(|| {
                    Error::config(format!("missing required environment variable: {key}"))
                })
        };
        let optional = |key: &str| -> Option<String> {
            std::env::var(key)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        let port = optional("PORT")
            .as_deref()
            .map(|p| {
                p.parse::<u16>()
                    .map_err(|_| Error::config(format!("invalid PORT: {p}")))
            })
            .transpose()?
            .unwrap_or(8080);

        let database_url = SecretString::new(required("DATABASE_URL")?);
        let llm_encryption_key = SecretString::new(required("LLM_ENCRYPTION_KEY")?);
        // Validate key format early at boot rather than on first LLM request.
        let _ = crate::secrets::encrypt_aes_gcm("boot-check", &llm_encryption_key)?;

        // Reuse existing Cloudflare secrets when explicit signing/cron secrets
        // are omitted by deriving domain-separated HMAC subkeys from LLM_ENCRYPTION_KEY.
        let webhook_signing_secret = optional("WEBHOOK_SIGNING_SECRET")
            .map(SecretString::new)
            .unwrap_or_else(|| {
                SecretString::new(super::auth::derive_subkey_hex(
                    llm_encryption_key.expose(),
                    WEBHOOK_SUBKEY_LABEL,
                ))
            });
        let internal_shared_secret = optional("INTERNAL_SHARED_SECRET")
            .map(SecretString::new)
            .unwrap_or_else(|| {
                SecretString::new(super::auth::derive_subkey_hex(
                    llm_encryption_key.expose(),
                    INTERNAL_SUBKEY_LABEL,
                ))
            });
        let clerk_allowed_email = required("CLERK_ALLOWED_EMAIL")?;
        let mcp_resource_url =
            optional("MCP_RESOURCE_URL").unwrap_or_else(|| "http://localhost:8080/mcp".into());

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

        let email_addresses = optional("EMAIL_ADDRESSES")
            .map(|raw| parse_email_addresses(&raw))
            .unwrap_or_default();

        let smtp_port = optional("ZOHO_SMTP_PORT")
            .as_deref()
            .map(|p| {
                p.parse::<u16>()
                    .map_err(|_| Error::config(format!("invalid ZOHO_SMTP_PORT: {p}")))
            })
            .transpose()?
            .unwrap_or(587);

        let cors_allowed_origins = optional("CORS_ALLOWED_ORIGINS")
            .unwrap_or_default()
            .split(',')
            .map(|o| o.trim().to_string())
            .filter(|o| !o.is_empty())
            .collect();

        let allow_loopback_providers = optional("ALLOW_LOOPBACK_PROVIDERS")
            .is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1");

        Ok(Self {
            port,
            database_url,
            llm_encryption_key,
            webhook_signing_secret,
            internal_shared_secret,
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
            cloudflare_account_id: optional("CLOUDFLARE_ACCOUNT_ID"),
            cloudflare_api_token: optional("CLOUDFLARE_API_TOKEN").map(SecretString::new),
            cors_allowed_origins,
            allow_loopback_providers,
            max_webhook_bytes: 10 * 1024 * 1024,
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

/// Accept either upstream's JSON array (`["a@b.com"]` or `[]`) or a
/// comma-separated string (`a@b.com,b@c.com`).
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

/// Decode Clerk's publishable key (`pk_test_...` / `pk_live_...`) into its
/// HTTPS Frontend API issuer URL (e.g. `https://example.clerk.accounts.dev`).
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
    if host.is_empty()
        || host.contains('/')
        || host.contains(' ')
        || host.contains('?')
        || host.contains('#')
    {
        return None;
    }
    Some(format!("https://{host}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_email_addresses_as_json_array_or_csv() {
        assert_eq!(parse_email_addresses("[]"), Vec::<String>::new());
        assert_eq!(
            parse_email_addresses(r#"["Alice@Example.com", "  bob@example.com  "]"#),
            vec!["alice@example.com", "bob@example.com"]
        );
        assert_eq!(
            parse_email_addresses("A@Example.com, b@example.com"),
            vec!["a@example.com", "b@example.com"]
        );
    }

    #[test]
    fn derives_clerk_issuer_from_publishable_key() {
        let pk = format!(
            "pk_test_{}",
            general_purpose::STANDARD.encode("peaceful-goblin-6102.clerk.accounts.dev$")
        );
        assert_eq!(
            derive_clerk_issuer_from_publishable_key(&pk).as_deref(),
            Some("https://peaceful-goblin-6102.clerk.accounts.dev")
        );
        assert!(derive_clerk_issuer_from_publishable_key("not-a-key").is_none());
    }
}
