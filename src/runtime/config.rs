//! Environment-driven server configuration matching upstream variable names.

use crate::{
    error::{Error, Result},
    secrets::SecretString,
};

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
        let webhook_signing_secret = SecretString::new(required("WEBHOOK_SIGNING_SECRET")?);
        let internal_shared_secret = SecretString::new(required("INTERNAL_SHARED_SECRET")?);
        let clerk_allowed_email = required("CLERK_ALLOWED_EMAIL")?;
        let mcp_resource_url =
            optional("MCP_RESOURCE_URL").unwrap_or_else(|| "http://localhost:8080/mcp".into());

        // Validate key format early at boot rather than on first LLM request.
        let _ = crate::secrets::encrypt_aes_gcm("boot-check", &llm_encryption_key)?;

        let clerk_issuer = optional("CLERK_ISSUER");
        let clerk_jwks_url = optional("CLERK_JWKS_URL").or_else(|| {
            clerk_issuer
                .as_deref()
                .map(|iss| format!("{}/.well-known/jwks.json", iss.trim_end_matches('/')))
        });
        let clerk_secret_key = optional("CLERK_SECRET_KEY").map(SecretString::new);

        let domains = optional("DOMAINS")
            .unwrap_or_default()
            .split(',')
            .map(|d| d.trim().to_ascii_lowercase())
            .filter(|d| !d.is_empty())
            .collect();

        let email_addresses = optional("EMAIL_ADDRESSES")
            .unwrap_or_default()
            .split(',')
            .map(|a| a.trim().to_ascii_lowercase())
            .filter(|a| !a.is_empty())
            .collect();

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
