//! Neon/PostgreSQL storage adapter reusing upstream's `mailboxes`,
//! `mailbox_settings`, and `app_settings` tables plus durable email,
//! attachment, conversation, idempotency-claim, and rate-limit tables.

use std::collections::BTreeMap;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sqlx::{postgres::PgPoolOptions, PgPool, Row};

use crate::{
    config::{LlmConfig, LlmProvider, LlmRole, ProviderKind, RoleTarget},
    error::{Error, Result},
    secrets::{ApiKeyMaterial, SecretString},
    storage::{
        ConversationMessage, ConversationStore, Email, EmailPatch, MailboxStore, MailboxSummary,
        SettingsStore,
    },
};

const LLM_CONFIG_KEY: &str = "llm.config";
const LLM_LIMIT_PER_HOUR: i64 = 200;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredAttachment {
    pub id: String,
    pub email_id: String,
    pub filename: String,
    pub mimetype: String,
    pub size: i64,
    pub content_id: Option<String>,
    pub disposition: Option<String>,
}

#[derive(Debug, Clone)]
pub struct NewAttachment {
    pub id: String,
    pub filename: String,
    pub mimetype: String,
    pub content_id: Option<String>,
    pub disposition: Option<String>,
    pub bytes: Vec<u8>,
}

#[derive(Clone)]
pub struct PostgresStore {
    pool: PgPool,
    encryption_key: SecretString,
}

impl std::fmt::Debug for PostgresStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PostgresStore")
            .field("pool", &"<PgPool>")
            .finish()
    }
}

impl PostgresStore {
    pub async fn connect(
        database_url: &SecretString,
        encryption_key: SecretString,
    ) -> Result<Self> {
        let pool = PgPoolOptions::new()
            .max_connections(10)
            .acquire_timeout(std::time::Duration::from_secs(10))
            .connect(database_url.expose())
            .await
            .map_err(|e| Error::storage(format!("postgres connect failed: {e}")))?;
        Ok(Self {
            pool,
            encryption_key,
        })
    }

    pub fn from_pool(pool: PgPool, encryption_key: SecretString) -> Self {
        Self {
            pool,
            encryption_key,
        }
    }

    pub fn pool(&self) -> &PgPool {
        &self.pool
    }

    pub async fn ping(&self) -> Result<()> {
        sqlx::query("SELECT 1")
            .execute(&self.pool)
            .await
            .map_err(|e| Error::storage(format!("postgres ping failed: {e}")))?;
        Ok(())
    }

    /// Idempotent schema bootstrap matching upstream Neon table/column names
    /// (`mailboxes`, `mailbox_settings`, `app_settings`) and adding durable
    /// tables replacing Durable Object SQLite.
    pub async fn migrate(&self) -> Result<()> {
        let statements = [
            r#"CREATE TABLE IF NOT EXISTS neon_migrations (
                id SERIAL PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )"#,
            r#"CREATE TABLE IF NOT EXISTS mailboxes (
                id TEXT PRIMARY KEY,
                email TEXT NOT NULL,
                name TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'active',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )"#,
            r#"CREATE INDEX IF NOT EXISTS idx_mailboxes_status ON mailboxes (status)"#,
            r#"CREATE INDEX IF NOT EXISTS idx_mailboxes_email ON mailboxes (email)"#,
            r#"CREATE TABLE IF NOT EXISTS mailbox_settings (
                mailbox_id TEXT PRIMARY KEY REFERENCES mailboxes(id) ON DELETE CASCADE,
                settings_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )"#,
            r#"CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )"#,
            r#"CREATE TABLE IF NOT EXISTS emails (
                mailbox_id TEXT NOT NULL,
                id TEXT NOT NULL,
                folder TEXT NOT NULL DEFAULT 'inbox',
                subject TEXT NOT NULL DEFAULT '',
                sender TEXT NOT NULL DEFAULT '',
                recipient TEXT NOT NULL DEFAULT '',
                date TEXT NOT NULL,
                body_html TEXT NOT NULL DEFAULT '',
                thread_id TEXT NOT NULL,
                in_reply_to TEXT,
                email_references JSONB NOT NULL DEFAULT '[]'::jsonb,
                message_id TEXT,
                read BOOLEAN NOT NULL DEFAULT FALSE,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY (mailbox_id, id)
            )"#,
            r#"CREATE INDEX IF NOT EXISTS idx_emails_folder_date
                ON emails (mailbox_id, folder, date DESC)"#,
            r#"CREATE INDEX IF NOT EXISTS idx_emails_thread
                ON emails (mailbox_id, thread_id, date ASC)"#,
            r#"CREATE INDEX IF NOT EXISTS idx_emails_message_id
                ON emails (mailbox_id, message_id)"#,
            r#"CREATE TABLE IF NOT EXISTS attachments (
                id TEXT PRIMARY KEY,
                mailbox_id TEXT NOT NULL,
                email_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                mimetype TEXT NOT NULL,
                size BIGINT NOT NULL,
                content_id TEXT,
                disposition TEXT,
                content_bytes BYTEA NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                FOREIGN KEY (mailbox_id, email_id)
                    REFERENCES emails (mailbox_id, id) ON DELETE CASCADE
            )"#,
            r#"CREATE INDEX IF NOT EXISTS idx_attachments_email
                ON attachments (mailbox_id, email_id)"#,
            r#"CREATE TABLE IF NOT EXISTS inbound_claims (
                mailbox_id TEXT NOT NULL,
                email_id TEXT NOT NULL,
                outcome TEXT NOT NULL,
                claimed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY (mailbox_id, email_id)
            )"#,
            r#"CREATE TABLE IF NOT EXISTS agent_messages (
                conversation_id TEXT NOT NULL,
                seq INT NOT NULL,
                id TEXT NOT NULL,
                role TEXT NOT NULL,
                text TEXT NOT NULL,
                tool_calls JSONB NOT NULL DEFAULT '[]'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY (conversation_id, seq)
            )"#,
            r#"CREATE TABLE IF NOT EXISTS llm_rate_events (
                id BIGSERIAL PRIMARY KEY,
                mailbox_id TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )"#,
            r#"CREATE INDEX IF NOT EXISTS idx_llm_rate_events_mailbox_time
                ON llm_rate_events (mailbox_id, created_at)"#,
        ];

        for stmt in statements {
            sqlx::query(stmt)
                .execute(&self.pool)
                .await
                .map_err(|e| Error::storage(format!("migration failed: {e}")))?;
        }
        sqlx::query(
            "INSERT INTO neon_migrations (name) VALUES ('rust_runtime_v1') ON CONFLICT (name) DO NOTHING",
        )
        .execute(&self.pool)
        .await
        .map_err(|e| Error::storage(format!("migration record failed: {e}")))?;
        Ok(())
    }

    pub async fn upsert_mailbox(&self, email: &str, name: &str) -> Result<MailboxSummary> {
        let normalized = email.trim().to_ascii_lowercase();
        let display = name.trim();
        sqlx::query(
            r#"INSERT INTO mailboxes (id, email, name, status, updated_at)
               VALUES ($1, $2, $3, 'active', NOW())
               ON CONFLICT (id) DO UPDATE
               SET email = EXCLUDED.email, name = EXCLUDED.name, status = 'active', updated_at = NOW()"#,
        )
        .bind(&normalized)
        .bind(&normalized)
        .bind(display)
        .execute(&self.pool)
        .await
        .map_err(|e| Error::storage(format!("upsert_mailbox failed: {e}")))?;
        Ok(MailboxSummary {
            id: normalized.clone(),
            email: normalized,
            name: display.to_string(),
        })
    }

    pub async fn set_mailbox_settings(&self, mailbox_id: &str, settings: &Value) -> Result<()> {
        let id = norm_id(mailbox_id);
        self.ensure_mailbox_exists(&id).await?;
        sqlx::query(
            r#"INSERT INTO mailbox_settings (mailbox_id, settings_json, updated_at)
               VALUES ($1, $2, NOW())
               ON CONFLICT (mailbox_id) DO UPDATE
               SET settings_json = EXCLUDED.settings_json, updated_at = NOW()"#,
        )
        .bind(&id)
        .bind(settings)
        .execute(&self.pool)
        .await
        .map_err(|e| Error::storage(format!("set_mailbox_settings failed: {e}")))?;
        Ok(())
    }

    async fn ensure_mailbox_exists(&self, mailbox_id: &str) -> Result<()> {
        sqlx::query(
            r#"INSERT INTO mailboxes (id, email, name, status)
               VALUES ($1, $1, '', 'active')
               ON CONFLICT (id) DO NOTHING"#,
        )
        .bind(mailbox_id)
        .execute(&self.pool)
        .await
        .map_err(|e| Error::storage(format!("ensure_mailbox_exists failed: {e}")))?;
        Ok(())
    }

    pub async fn store_attachments(
        &self,
        mailbox_id: &str,
        email_id: &str,
        attachments: &[NewAttachment],
    ) -> Result<()> {
        let mb = norm_id(mailbox_id);
        for att in attachments {
            sqlx::query(
                r#"INSERT INTO attachments
                   (id, mailbox_id, email_id, filename, mimetype, size, content_id, disposition, content_bytes)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                   ON CONFLICT (id) DO NOTHING"#,
            )
            .bind(&att.id)
            .bind(&mb)
            .bind(email_id)
            .bind(&att.filename)
            .bind(&att.mimetype)
            .bind(att.bytes.len() as i64)
            .bind(&att.content_id)
            .bind(&att.disposition)
            .bind(&att.bytes)
            .execute(&self.pool)
            .await
            .map_err(|e| Error::storage(format!("store_attachments failed: {e}")))?;
        }
        Ok(())
    }

    pub async fn list_attachments(
        &self,
        mailbox_id: &str,
        email_id: &str,
    ) -> Result<Vec<StoredAttachment>> {
        let mb = norm_id(mailbox_id);
        let rows = sqlx::query(
            r#"SELECT id, email_id, filename, mimetype, size, content_id, disposition
               FROM attachments
               WHERE mailbox_id = $1 AND email_id = $2
               ORDER BY created_at ASC"#,
        )
        .bind(&mb)
        .bind(email_id)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| Error::storage(format!("list_attachments failed: {e}")))?;
        Ok(rows
            .into_iter()
            .map(|r| StoredAttachment {
                id: r.get("id"),
                email_id: r.get("email_id"),
                filename: r.get("filename"),
                mimetype: r.get("mimetype"),
                size: r.get("size"),
                content_id: r.get("content_id"),
                disposition: r.get("disposition"),
            })
            .collect())
    }

    /// Resolve thread_id by checking `in_reply_to` and `references` against
    /// stored `message_id` or `id` values inside the same mailbox.
    pub async fn find_thread_id(
        &self,
        mailbox_id: &str,
        in_reply_to: Option<&str>,
        references: &[String],
    ) -> Result<Option<String>> {
        let mb = norm_id(mailbox_id);
        let mut candidates: Vec<String> = Vec::new();
        if let Some(irt) = in_reply_to {
            let trimmed = irt.trim();
            if !trimmed.is_empty() {
                candidates.push(trimmed.to_string());
            }
        }
        for r in references.iter().rev() {
            let trimmed = r.trim();
            if !trimmed.is_empty() && !candidates.iter().any(|c| c == trimmed) {
                candidates.push(trimmed.to_string());
            }
        }
        if candidates.is_empty() {
            return Ok(None);
        }
        let row = sqlx::query(
            r#"SELECT thread_id FROM emails
               WHERE mailbox_id = $1 AND (message_id = ANY($2) OR id = ANY($2))
               ORDER BY date ASC
               LIMIT 1"#,
        )
        .bind(&mb)
        .bind(&candidates)
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| Error::storage(format!("find_thread_id failed: {e}")))?;
        Ok(row.map(|r| r.get("thread_id")))
    }
}

fn norm_id(id: &str) -> String {
    id.trim().to_ascii_lowercase()
}

fn escape_like(input: &str) -> String {
    input
        .replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_")
}

fn row_to_email(row: &sqlx::postgres::PgRow) -> Email {
    let refs_val: Value = row.get("email_references");
    let references: Vec<String> = serde_json::from_value(refs_val).unwrap_or_default();
    Email {
        id: row.get("id"),
        mailbox_id: row.get("mailbox_id"),
        folder: row.get("folder"),
        subject: row.get("subject"),
        sender: row.get("sender"),
        recipient: row.get("recipient"),
        date: row.get("date"),
        body_html: row.get("body_html"),
        thread_id: row.get("thread_id"),
        in_reply_to: row.get("in_reply_to"),
        references,
        message_id: row.get("message_id"),
        read: row.get("read"),
    }
}

/// Parse either native Rust `LlmConfig` JSON or upstream TypeScript `llm.config`
/// JSON (with `baseUrl`, `apiKeyEnc`, `providerId`, `fallbackToWorkersAi`).
fn parse_llm_config(value: &Value, encryption_key: SecretString) -> Result<LlmConfig> {
    if value.get("providers").is_some()
        && value
            .get("providers")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter()
                    .any(|p| p.get("apiKeyEnc").is_some() || p.get("baseUrl").is_some())
            })
    {
        return parse_upstream_llm_config(value, encryption_key);
    }
    let mut cfg: LlmConfig = serde_json::from_value(value.clone())
        .map_err(|e| Error::storage(format!("invalid llm.config JSON: {e}")))?;
    cfg.encryption_key = encryption_key;
    Ok(cfg)
}

fn parse_upstream_llm_config(value: &Value, encryption_key: SecretString) -> Result<LlmConfig> {
    let mut providers = Vec::new();
    if let Some(arr) = value.get("providers").and_then(Value::as_array) {
        for p in arr {
            let kind = match p.get("kind").and_then(Value::as_str).unwrap_or("") {
                "anthropic" => ProviderKind::Anthropic,
                "openai-responses" => ProviderKind::OpenAiResponses,
                "openai-chat-completions" => ProviderKind::OpenAiChatCompletions,
                "builtin" => ProviderKind::Builtin,
                _ => ProviderKind::OpenAiCompatible,
            };
            let api_key = p
                .get("apiKeyEnc")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(|ct| ApiKeyMaterial::Encrypted {
                    ciphertext: SecretString::new(ct),
                });
            let models = p
                .get("models")
                .and_then(Value::as_array)
                .map(|m| {
                    m.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            providers.push(LlmProvider {
                id: p
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                name: p
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                kind,
                base_url: p
                    .get("baseUrl")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                api_key,
                models,
            });
        }
    }
    let parse_target = |v: &Value| -> Option<RoleTarget> {
        let provider_id = v.get("providerId").and_then(Value::as_str)?;
        let model = v.get("model").and_then(Value::as_str)?;
        Some(RoleTarget::new(provider_id, model))
    };
    let mut routing = BTreeMap::new();
    let mut fallbacks = BTreeMap::new();
    for role in LlmRole::ALL {
        if let Some(t) = value
            .get("routing")
            .and_then(|r| r.get(role.as_str()))
            .and_then(parse_target)
        {
            routing.insert(role, t);
        }
        if let Some(arr) = value
            .get("fallbacks")
            .and_then(|f| f.get(role.as_str()))
            .and_then(Value::as_array)
        {
            fallbacks.insert(
                role,
                arr.iter().filter_map(parse_target).collect::<Vec<_>>(),
            );
        }
    }
    let fallback_to_builtin = value
        .get("fallbackToWorkersAi")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mut cfg = LlmConfig {
        version: value.get("version").and_then(Value::as_u64).unwrap_or(1),
        providers,
        routing,
        fallbacks,
        fallback_to_builtin,
        encryption_key,
    };
    if cfg.provider(crate::config::BUILTIN_PROVIDER_ID).is_none() {
        cfg.providers.push(LlmProvider {
            id: crate::config::BUILTIN_PROVIDER_ID.into(),
            name: "Built-in (Workers AI)".into(),
            kind: ProviderKind::Builtin,
            base_url: String::new(),
            api_key: None,
            models: vec![
                crate::config::builtin_models::CHAT.into(),
                crate::config::builtin_models::VERIFIER.into(),
                crate::config::builtin_models::SCANNER.into(),
            ],
        });
    }
    Ok(cfg)
}

#[async_trait]
impl SettingsStore for PostgresStore {
    async fn llm_config(&self) -> Result<LlmConfig> {
        let Some(value) = self.get_setting(LLM_CONFIG_KEY).await? else {
            return Ok(LlmConfig::with_builtin_defaults(
                self.encryption_key.clone(),
            ));
        };
        parse_llm_config(&value, self.encryption_key.clone())
    }

    async fn set_llm_config(&self, config: &LlmConfig) -> Result<()> {
        let value = serde_json::to_value(config).map_err(|e| Error::config(e.to_string()))?;
        self.set_setting(LLM_CONFIG_KEY, &value).await
    }

    async fn get_setting(&self, key: &str) -> Result<Option<Value>> {
        let row = sqlx::query("SELECT value_json FROM app_settings WHERE key = $1")
            .bind(key)
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| Error::storage(format!("get_setting failed: {e}")))?;
        Ok(row.map(|r| r.get("value_json")))
    }

    async fn set_setting(&self, key: &str, value: &Value) -> Result<()> {
        sqlx::query(
            r#"INSERT INTO app_settings (key, value_json, updated_at)
               VALUES ($1, $2, NOW())
               ON CONFLICT (key) DO UPDATE
               SET value_json = EXCLUDED.value_json, updated_at = NOW()"#,
        )
        .bind(key)
        .bind(value)
        .execute(&self.pool)
        .await
        .map_err(|e| Error::storage(format!("set_setting failed: {e}")))?;
        Ok(())
    }

    async fn mailbox_settings(&self, mailbox_id: &str) -> Result<Option<Value>> {
        let id = norm_id(mailbox_id);
        let row = sqlx::query("SELECT settings_json FROM mailbox_settings WHERE mailbox_id = $1")
            .bind(&id)
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| Error::storage(format!("mailbox_settings failed: {e}")))?;
        Ok(row.map(|r| r.get("settings_json")))
    }
}

#[async_trait]
impl MailboxStore for PostgresStore {
    async fn list_emails(
        &self,
        mailbox_id: &str,
        folder: &str,
        limit: usize,
        page: usize,
    ) -> Result<Vec<Email>> {
        let mb = norm_id(mailbox_id);
        let limit_i = limit.clamp(1, 100) as i64;
        let offset_i = page.saturating_sub(1).saturating_mul(limit.clamp(1, 100)) as i64;
        let rows = sqlx::query(
            r#"SELECT mailbox_id, id, folder, subject, sender, recipient, date, body_html,
                      thread_id, in_reply_to, email_references, message_id, read
               FROM emails
               WHERE mailbox_id = $1 AND folder = $2
               ORDER BY date DESC
               LIMIT $3 OFFSET $4"#,
        )
        .bind(&mb)
        .bind(folder)
        .bind(limit_i)
        .bind(offset_i)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| Error::storage(format!("list_emails failed: {e}")))?;
        Ok(rows.iter().map(row_to_email).collect())
    }

    async fn search_emails(
        &self,
        mailbox_id: &str,
        query: &str,
        folder: Option<&str>,
    ) -> Result<Vec<Email>> {
        let mb = norm_id(mailbox_id);
        let pattern = format!("%{}%", escape_like(query));
        let rows =
            match folder {
                Some(f) => sqlx::query(
                    r#"SELECT mailbox_id, id, folder, subject, sender, recipient, date, body_html,
                              thread_id, in_reply_to, email_references, message_id, read
                       FROM emails
                       WHERE mailbox_id = $1 AND folder = $2
                         AND (subject ILIKE $3 ESCAPE '\'
                              OR body_html ILIKE $3 ESCAPE '\'
                              OR sender ILIKE $3 ESCAPE '\'
                              OR recipient ILIKE $3 ESCAPE '\')
                       ORDER BY date DESC
                       LIMIT 500"#,
                )
                .bind(&mb)
                .bind(f)
                .bind(&pattern)
                .fetch_all(&self.pool)
                .await,
                None => sqlx::query(
                    r#"SELECT mailbox_id, id, folder, subject, sender, recipient, date, body_html,
                              thread_id, in_reply_to, email_references, message_id, read
                       FROM emails
                       WHERE mailbox_id = $1
                         AND (subject ILIKE $2 ESCAPE '\'
                              OR body_html ILIKE $2 ESCAPE '\'
                              OR sender ILIKE $2 ESCAPE '\'
                              OR recipient ILIKE $2 ESCAPE '\')
                       ORDER BY date DESC
                       LIMIT 500"#,
                )
                .bind(&mb)
                .bind(&pattern)
                .fetch_all(&self.pool)
                .await,
            }
            .map_err(|e| Error::storage(format!("search_emails failed: {e}")))?;
        Ok(rows.iter().map(row_to_email).collect())
    }

    async fn count_emails(&self, mailbox_id: &str, folder: &str) -> Result<usize> {
        let mb = norm_id(mailbox_id);
        let count: i64 =
            sqlx::query_scalar("SELECT COUNT(*) FROM emails WHERE mailbox_id = $1 AND folder = $2")
                .bind(&mb)
                .bind(folder)
                .fetch_one(&self.pool)
                .await
                .map_err(|e| Error::storage(format!("count_emails failed: {e}")))?;
        Ok(count.max(0) as usize)
    }

    async fn get_email(&self, mailbox_id: &str, email_id: &str) -> Result<Option<Email>> {
        let mb = norm_id(mailbox_id);
        let row = sqlx::query(
            r#"SELECT mailbox_id, id, folder, subject, sender, recipient, date, body_html,
                      thread_id, in_reply_to, email_references, message_id, read
               FROM emails
               WHERE mailbox_id = $1 AND id = $2"#,
        )
        .bind(&mb)
        .bind(email_id)
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| Error::storage(format!("get_email failed: {e}")))?;
        Ok(row.as_ref().map(row_to_email))
    }

    async fn get_thread(&self, mailbox_id: &str, thread_id: &str) -> Result<Vec<Email>> {
        let mb = norm_id(mailbox_id);
        let rows = sqlx::query(
            r#"SELECT mailbox_id, id, folder, subject, sender, recipient, date, body_html,
                      thread_id, in_reply_to, email_references, message_id, read
               FROM emails
               WHERE mailbox_id = $1 AND thread_id = $2
               ORDER BY date ASC"#,
        )
        .bind(&mb)
        .bind(thread_id)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| Error::storage(format!("get_thread failed: {e}")))?;
        Ok(rows.iter().map(row_to_email).collect())
    }

    async fn create_email(&self, mailbox_id: &str, email: Email) -> Result<()> {
        let mb = norm_id(mailbox_id);
        let refs_json = json!(email.references);
        sqlx::query(
            r#"INSERT INTO emails
               (mailbox_id, id, folder, subject, sender, recipient, date, body_html,
                thread_id, in_reply_to, email_references, message_id, read)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)
               ON CONFLICT (mailbox_id, id) DO UPDATE SET
                 folder = EXCLUDED.folder,
                 subject = EXCLUDED.subject,
                 sender = EXCLUDED.sender,
                 recipient = EXCLUDED.recipient,
                 date = EXCLUDED.date,
                 body_html = EXCLUDED.body_html,
                 thread_id = EXCLUDED.thread_id,
                 in_reply_to = EXCLUDED.in_reply_to,
                 email_references = EXCLUDED.email_references,
                 message_id = EXCLUDED.message_id,
                 read = EXCLUDED.read"#,
        )
        .bind(&mb)
        .bind(&email.id)
        .bind(&email.folder)
        .bind(&email.subject)
        .bind(&email.sender)
        .bind(&email.recipient)
        .bind(&email.date)
        .bind(&email.body_html)
        .bind(&email.thread_id)
        .bind(&email.in_reply_to)
        .bind(&refs_json)
        .bind(&email.message_id)
        .bind(email.read)
        .execute(&self.pool)
        .await
        .map_err(|e| Error::storage(format!("create_email failed: {e}")))?;
        Ok(())
    }

    async fn update_email(
        &self,
        mailbox_id: &str,
        email_id: &str,
        patch: EmailPatch,
    ) -> Result<Option<Email>> {
        let mb = norm_id(mailbox_id);
        let row = sqlx::query(
            r#"UPDATE emails SET
                 subject = COALESCE($3, subject),
                 body_html = COALESCE($4, body_html),
                 recipient = COALESCE($5, recipient),
                 read = COALESCE($6, read)
               WHERE mailbox_id = $1 AND id = $2
               RETURNING mailbox_id, id, folder, subject, sender, recipient, date, body_html,
                         thread_id, in_reply_to, email_references, message_id, read"#,
        )
        .bind(&mb)
        .bind(email_id)
        .bind(patch.subject)
        .bind(patch.body_html)
        .bind(patch.recipient)
        .bind(patch.read)
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| Error::storage(format!("update_email failed: {e}")))?;
        Ok(row.as_ref().map(row_to_email))
    }

    async fn move_email(&self, mailbox_id: &str, email_id: &str, folder: &str) -> Result<bool> {
        let mb = norm_id(mailbox_id);
        let result = sqlx::query("UPDATE emails SET folder = $3 WHERE mailbox_id = $1 AND id = $2")
            .bind(&mb)
            .bind(email_id)
            .bind(folder)
            .execute(&self.pool)
            .await
            .map_err(|e| Error::storage(format!("move_email failed: {e}")))?;
        Ok(result.rows_affected() > 0)
    }

    async fn delete_email(&self, mailbox_id: &str, email_id: &str) -> Result<Option<Email>> {
        let mb = norm_id(mailbox_id);
        let row = sqlx::query(
            r#"DELETE FROM emails WHERE mailbox_id = $1 AND id = $2
               RETURNING mailbox_id, id, folder, subject, sender, recipient, date, body_html,
                         thread_id, in_reply_to, email_references, message_id, read"#,
        )
        .bind(&mb)
        .bind(email_id)
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| Error::storage(format!("delete_email failed: {e}")))?;
        Ok(row.as_ref().map(row_to_email))
    }

    async fn list_mailboxes(&self) -> Result<Vec<MailboxSummary>> {
        let rows = sqlx::query(
            "SELECT id, email, name FROM mailboxes WHERE status = 'active' ORDER BY email ASC",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(|e| Error::storage(format!("list_mailboxes failed: {e}")))?;
        Ok(rows
            .into_iter()
            .map(|r| MailboxSummary {
                id: r.get("id"),
                email: r.get("email"),
                name: r.get("name"),
            })
            .collect())
    }

    async fn check_send_rate_limit(&self, _mailbox_id: &str) -> Result<Option<String>> {
        // Matches upstream: no application-level hourly/daily send quota.
        Ok(None)
    }

    async fn check_llm_rate_limit(&self, mailbox_id: &str) -> Result<Option<String>> {
        let mb = norm_id(mailbox_id);
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| Error::storage(format!("begin tx failed: {e}")))?;
        // Serialize per-mailbox checks across replicas using a transaction-scoped advisory lock.
        sqlx::query("SELECT pg_advisory_xact_lock(hashtext($1))")
            .bind(format!("llm_rate:{mb}"))
            .execute(&mut *tx)
            .await
            .map_err(|e| Error::storage(format!("advisory lock failed: {e}")))?;
        sqlx::query(
            "DELETE FROM llm_rate_events WHERE mailbox_id = $1 AND created_at < NOW() - INTERVAL '1 hour'",
        )
        .bind(&mb)
        .execute(&mut *tx)
        .await
        .map_err(|e| Error::storage(format!("rate prune failed: {e}")))?;
        let count: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM llm_rate_events WHERE mailbox_id = $1 AND created_at >= NOW() - INTERVAL '1 hour'",
        )
        .bind(&mb)
        .fetch_one(&mut *tx)
        .await
        .map_err(|e| Error::storage(format!("rate count failed: {e}")))?;
        if count >= LLM_LIMIT_PER_HOUR {
            tx.rollback().await.ok();
            return Ok(Some(format!(
                "LLM rate limit reached ({LLM_LIMIT_PER_HOUR}/hour)"
            )));
        }
        sqlx::query("INSERT INTO llm_rate_events (mailbox_id) VALUES ($1)")
            .bind(&mb)
            .execute(&mut *tx)
            .await
            .map_err(|e| Error::storage(format!("rate insert failed: {e}")))?;
        tx.commit()
            .await
            .map_err(|e| Error::storage(format!("commit failed: {e}")))?;
        Ok(None)
    }

    async fn mark_inbound_processed(
        &self,
        mailbox_id: &str,
        email_id: &str,
        outcome: &str,
    ) -> Result<bool> {
        let mb = norm_id(mailbox_id);
        let row = sqlx::query(
            r#"INSERT INTO inbound_claims (mailbox_id, email_id, outcome)
               VALUES ($1, $2, $3)
               ON CONFLICT (mailbox_id, email_id) DO NOTHING
               RETURNING email_id"#,
        )
        .bind(&mb)
        .bind(email_id)
        .bind(outcome)
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| Error::storage(format!("mark_inbound_processed failed: {e}")))?;
        Ok(row.is_some())
    }

    async fn release_inbound_claim(&self, mailbox_id: &str, email_id: &str) -> Result<()> {
        let mb = norm_id(mailbox_id);
        sqlx::query("DELETE FROM inbound_claims WHERE mailbox_id = $1 AND email_id = $2")
            .bind(&mb)
            .bind(email_id)
            .execute(&self.pool)
            .await
            .map_err(|e| Error::storage(format!("release_inbound_claim failed: {e}")))?;
        Ok(())
    }
}

fn trim_messages_turn_atomic(messages: &mut Vec<ConversationMessage>) {
    if messages.len() > 120 {
        let overflow = messages.len() - 120;
        messages.drain(..overflow);
        if let Some(first_user) = messages.iter().position(|m| m.role == "user") {
            if first_user > 0 {
                messages.drain(..first_user);
            }
        } else {
            messages.clear();
        }
    }
}

#[async_trait]
impl ConversationStore for PostgresStore {
    async fn messages(&self, conversation_id: &str) -> Result<Vec<ConversationMessage>> {
        let rows = sqlx::query(
            r#"SELECT id, role, text, tool_calls
               FROM agent_messages
               WHERE conversation_id = $1
               ORDER BY seq ASC"#,
        )
        .bind(conversation_id)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| Error::storage(format!("messages query failed: {e}")))?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let calls_val: Value = r.get("tool_calls");
                let tool_calls: Vec<String> = serde_json::from_value(calls_val).unwrap_or_default();
                ConversationMessage {
                    id: r.get("id"),
                    role: r.get("role"),
                    text: r.get("text"),
                    tool_calls,
                }
            })
            .collect())
    }

    async fn append(
        &self,
        conversation_id: &str,
        messages: Vec<ConversationMessage>,
    ) -> Result<()> {
        let mut combined = self.messages(conversation_id).await?;
        combined.extend(messages);
        self.replace(conversation_id, combined).await
    }

    async fn replace(
        &self,
        conversation_id: &str,
        mut messages: Vec<ConversationMessage>,
    ) -> Result<()> {
        trim_messages_turn_atomic(&mut messages);
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| Error::storage(format!("begin tx failed: {e}")))?;
        sqlx::query("DELETE FROM agent_messages WHERE conversation_id = $1")
            .bind(conversation_id)
            .execute(&mut *tx)
            .await
            .map_err(|e| Error::storage(format!("delete messages failed: {e}")))?;
        for (seq, msg) in messages.iter().enumerate() {
            sqlx::query(
                r#"INSERT INTO agent_messages (conversation_id, seq, id, role, text, tool_calls)
                   VALUES ($1, $2, $3, $4, $5, $6)"#,
            )
            .bind(conversation_id)
            .bind(seq as i32)
            .bind(&msg.id)
            .bind(&msg.role)
            .bind(&msg.text)
            .bind(json!(msg.tool_calls))
            .execute(&mut *tx)
            .await
            .map_err(|e| Error::storage(format!("insert message failed: {e}")))?;
        }
        tx.commit()
            .await
            .map_err(|e| Error::storage(format!("commit failed: {e}")))?;
        Ok(())
    }

    async fn clear(&self, conversation_id: &str) -> Result<()> {
        sqlx::query("DELETE FROM agent_messages WHERE conversation_id = $1")
            .bind(conversation_id)
            .execute(&self.pool)
            .await
            .map_err(|e| Error::storage(format!("clear failed: {e}")))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escape_like_escapes_wildcards_and_backslashes() {
        assert_eq!(escape_like(r"a_b%c\d"), r"a\_b\%c\\d");
    }

    #[test]
    fn parses_upstream_camel_case_llm_config() {
        let raw = json!({
            "version": 3,
            "providers": [
                {
                    "id": "openai",
                    "name": "OpenAI",
                    "kind": "openai-responses",
                    "baseUrl": "https://api.openai.com/v1",
                    "apiKeyEnc": "v1:deadbeef",
                    "models": ["gpt-4.1-mini"]
                }
            ],
            "routing": {
                "chat": { "providerId": "openai", "model": "gpt-4.1-mini" }
            },
            "fallbacks": {
                "chat": [{ "providerId": "builtin", "model": "@cf/meta/llama-3.1-8b-instruct" }]
            },
            "fallbackToWorkersAi": true
        });
        let cfg = parse_llm_config(&raw, SecretString::new("test-key")).unwrap();
        assert_eq!(cfg.version, 3);
        assert!(cfg.fallback_to_builtin);
        let openai = cfg.provider("openai").unwrap();
        assert_eq!(openai.kind, ProviderKind::OpenAiResponses);
        assert_eq!(openai.base_url, "https://api.openai.com/v1");
        assert!(matches!(
            openai.api_key,
            Some(ApiKeyMaterial::Encrypted { .. })
        ));
        assert!(cfg.provider(crate::config::BUILTIN_PROVIDER_ID).is_some());
        assert_eq!(
            cfg.routing.get(&LlmRole::Chat).unwrap().model,
            "gpt-4.1-mini"
        );
    }
}
