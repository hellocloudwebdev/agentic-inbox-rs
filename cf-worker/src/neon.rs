//! Neon Serverless HTTP SQL adapter (`/sql`) running natively inside
//! Cloudflare Workers without TCP pools, Hyperdrive, or Containers.

use std::collections::BTreeMap;

use agentic_inbox_pipeline::{
    config::{builtin_models, LlmConfig, LlmProvider, LlmRole, ProviderKind, RoleTarget, BUILTIN_PROVIDER_ID},
    error::{Error, Result},
    secrets::{ApiKeyMaterial, SecretString},
    storage::{
        ConversationMessage, ConversationStore, Email, EmailPatch, MailboxStore, MailboxSummary,
        SettingsStore,
    },
};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use url::Url;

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
pub struct NeonStore {
    endpoint: String,
    connection_string: SecretString,
    encryption_key: SecretString,
    client: reqwest::Client,
}

impl std::fmt::Debug for NeonStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NeonStore")
            .field("endpoint", &self.endpoint)
            .finish()
    }
}

#[derive(Debug, Deserialize)]
struct NeonResponse {
    #[serde(default)]
    rows: Vec<Value>,
    #[serde(default, rename = "rowCount")]
    row_count: Option<u64>,
}

impl NeonStore {
    pub fn new(database_url: SecretString, encryption_key: SecretString) -> Result<Self> {
        let parsed = Url::parse(database_url.expose())
            .map_err(|_| Error::config("invalid DATABASE_URL format"))?;
        let host = parsed
            .host_str()
            .filter(|h| !h.is_empty())
            .ok_or_else(|| Error::config("DATABASE_URL is missing host"))?;
        Ok(Self {
            endpoint: format!("https://{host}/sql"),
            connection_string: database_url,
            encryption_key,
            client: reqwest::Client::new(),
        })
    }

    async fn query(&self, sql: &str, params: Vec<Value>) -> Result<NeonResponse> {
        let resp = self
            .client
            .post(&self.endpoint)
            .header("Neon-Connection-String", self.connection_string.expose())
            .header("Neon-Array-Mode", "false")
            .json(&json!({ "query": sql, "params": params }))
            .send()
            .await
            .map_err(|e| Error::storage(format!("neon HTTP request failed: {e}")))?;
        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| Error::storage(format!("neon HTTP read failed: {e}")))?;
        if !status.is_success() {
            let preview: String = text.chars().take(400).collect();
            return Err(Error::storage(format!(
                "neon SQL HTTP {}: {}",
                status.as_u16(),
                agentic_inbox_pipeline::security::redact(&preview)
            )));
        }
        serde_json::from_str(&text)
            .map_err(|e| Error::storage(format!("invalid neon SQL JSON: {e}")))
    }

    pub async fn ping(&self) -> Result<()> {
        let _ = self.query("SELECT 1 AS ok", Vec::new()).await?;
        Ok(())
    }

    /// Idempotent schema bootstrap matching upstream Neon tables plus durable
    /// email/attachment/claim/conversation/rate-limit tables.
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
            r#"CREATE INDEX IF NOT EXISTS idx_emails_folder_date ON emails (mailbox_id, folder, date DESC)"#,
            r#"CREATE INDEX IF NOT EXISTS idx_emails_thread ON emails (mailbox_id, thread_id, date ASC)"#,
            r#"CREATE INDEX IF NOT EXISTS idx_emails_message_id ON emails (mailbox_id, message_id)"#,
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
                FOREIGN KEY (mailbox_id, email_id) REFERENCES emails (mailbox_id, id) ON DELETE CASCADE
            )"#,
            r#"CREATE INDEX IF NOT EXISTS idx_attachments_email ON attachments (mailbox_id, email_id)"#,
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
            r#"CREATE INDEX IF NOT EXISTS idx_llm_rate_events_mailbox_time ON llm_rate_events (mailbox_id, created_at)"#,
        ];
        for stmt in statements {
            self.query(stmt, Vec::new()).await?;
        }
        self.query(
            "INSERT INTO neon_migrations (name) VALUES ('rust_worker_v1') ON CONFLICT (name) DO NOTHING",
            Vec::new(),
        )
        .await?;
        Ok(())
    }

    pub async fn upsert_mailbox(&self, email: &str, name: &str) -> Result<MailboxSummary> {
        let normalized = norm_id(email);
        let display = name.trim();
        self.query(
            r#"INSERT INTO mailboxes (id, email, name, status, updated_at)
               VALUES ($1, $2, $3, 'active', NOW())
               ON CONFLICT (id) DO UPDATE
               SET email = EXCLUDED.email, name = EXCLUDED.name, status = 'active', updated_at = NOW()"#,
            vec![json!(normalized), json!(normalized), json!(display)],
        )
        .await?;
        Ok(MailboxSummary {
            id: normalized.clone(),
            email: normalized,
            name: display.to_string(),
        })
    }

    pub async fn set_mailbox_settings(&self, mailbox_id: &str, settings: &Value) -> Result<()> {
        let id = norm_id(mailbox_id);
        self.query(
            r#"INSERT INTO mailboxes (id, email, name, status) VALUES ($1, $1, '', 'active') ON CONFLICT (id) DO NOTHING"#,
            vec![json!(id)],
        )
        .await?;
        self.query(
            r#"INSERT INTO mailbox_settings (mailbox_id, settings_json, updated_at)
               VALUES ($1, $2::jsonb, NOW())
               ON CONFLICT (mailbox_id) DO UPDATE
               SET settings_json = EXCLUDED.settings_json, updated_at = NOW()"#,
            vec![json!(id), json!(settings.to_string())],
        )
        .await?;
        Ok(())
    }

    pub async fn delete_mailbox(&self, mailbox_id: &str) -> Result<bool> {
        let id = norm_id(mailbox_id);
        self.query("DELETE FROM emails WHERE mailbox_id = $1", vec![json!(id)])
            .await?;
        let resp = self
            .query("DELETE FROM mailboxes WHERE id = $1", vec![json!(id)])
            .await?;
        Ok(resp.row_count.unwrap_or(0) > 0)
    }

    pub async fn count_unread(&self, mailbox_id: &str, folder: &str) -> Result<usize> {
        let mb = norm_id(mailbox_id);
        let resp = self
            .query(
                "SELECT COUNT(*) AS cnt FROM emails WHERE mailbox_id = $1 AND folder = $2 AND read = FALSE",
                vec![json!(mb), json!(folder)],
            )
            .await?;
        Ok(resp
            .rows
            .first()
            .and_then(|r| i64_col(r, "cnt"))
            .unwrap_or(0)
            .max(0) as usize)
    }

    pub async fn mark_thread_read(&self, mailbox_id: &str, thread_id: &str) -> Result<()> {
        let mb = norm_id(mailbox_id);
        self.query(
            "UPDATE emails SET read = TRUE WHERE mailbox_id = $1 AND thread_id = $2",
            vec![json!(mb), json!(thread_id)],
        )
        .await?;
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
            let bytea_hex = encode_bytea_hex(&att.bytes);
            self.query(
                r#"INSERT INTO attachments
                   (id, mailbox_id, email_id, filename, mimetype, size, content_id, disposition, content_bytes)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8, decode($9, 'hex'))
                   ON CONFLICT (id) DO NOTHING"#,
                vec![
                    json!(att.id),
                    json!(mb),
                    json!(email_id),
                    json!(att.filename),
                    json!(att.mimetype),
                    json!(att.bytes.len() as i64),
                    json!(att.content_id),
                    json!(att.disposition),
                    json!(bytea_hex),
                ],
            )
            .await?;
        }
        Ok(())
    }

    pub async fn list_attachments(
        &self,
        mailbox_id: &str,
        email_id: &str,
    ) -> Result<Vec<StoredAttachment>> {
        let mb = norm_id(mailbox_id);
        let resp = self
            .query(
                r#"SELECT id, email_id, filename, mimetype, size, content_id, disposition
                   FROM attachments
                   WHERE mailbox_id = $1 AND email_id = $2
                   ORDER BY created_at ASC"#,
                vec![json!(mb), json!(email_id)],
            )
            .await?;
        Ok(resp
            .rows
            .into_iter()
            .filter_map(|r| {
                Some(StoredAttachment {
                    id: str_col(&r, "id")?,
                    email_id: str_col(&r, "email_id")?,
                    filename: str_col(&r, "filename").unwrap_or_default(),
                    mimetype: str_col(&r, "mimetype").unwrap_or_default(),
                    size: i64_col(&r, "size").unwrap_or(0),
                    content_id: r.get("content_id").and_then(Value::as_str).map(str::to_string),
                    disposition: r.get("disposition").and_then(Value::as_str).map(str::to_string),
                })
            })
            .collect())
    }

    pub async fn find_thread_id(
        &self,
        mailbox_id: &str,
        in_reply_to: Option<&str>,
        references: &[String],
    ) -> Result<Option<String>> {
        let mb = norm_id(mailbox_id);
        let mut candidates: Vec<String> = Vec::new();
        if let Some(irt) = in_reply_to.map(str::trim).filter(|s| !s.is_empty()) {
            candidates.push(irt.to_string());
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
        let resp = self
            .query(
                r#"SELECT thread_id FROM emails
                   WHERE mailbox_id = $1 AND (message_id = ANY($2::text[]) OR id = ANY($2::text[]))
                   ORDER BY date ASC
                   LIMIT 1"#,
                vec![json!(mb), json!(candidates)],
            )
            .await?;
        Ok(resp.rows.first().and_then(|r| str_col(r, "thread_id")))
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

fn encode_bytea_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn str_col(row: &Value, key: &str) -> Option<String> {
    row.get(key).and_then(Value::as_str).map(str::to_string)
}

fn i64_col(row: &Value, key: &str) -> Option<i64> {
    match row.get(key) {
        Some(Value::Number(n)) => n.as_i64(),
        Some(Value::String(s)) => s.parse::<i64>().ok(),
        _ => None,
    }
}

fn json_col(row: &Value, key: &str) -> Value {
    match row.get(key) {
        Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| json!(s)),
        Some(v) => v.clone(),
        None => Value::Null,
    }
}

fn row_to_email(row: &Value) -> Option<Email> {
    let refs_val = json_col(row, "email_references");
    let references: Vec<String> = serde_json::from_value(refs_val).unwrap_or_default();
    Some(Email {
        id: str_col(row, "id")?,
        mailbox_id: str_col(row, "mailbox_id")?,
        folder: str_col(row, "folder").unwrap_or_else(|| "inbox".into()),
        subject: str_col(row, "subject").unwrap_or_default(),
        sender: str_col(row, "sender").unwrap_or_default(),
        recipient: str_col(row, "recipient").unwrap_or_default(),
        date: str_col(row, "date").unwrap_or_default(),
        body_html: str_col(row, "body_html").unwrap_or_default(),
        thread_id: str_col(row, "thread_id").unwrap_or_default(),
        in_reply_to: row.get("in_reply_to").and_then(Value::as_str).map(str::to_string),
        references,
        message_id: row.get("message_id").and_then(Value::as_str).map(str::to_string),
        read: row.get("read").and_then(Value::as_bool).unwrap_or(false),
    })
}

fn parse_llm_config(value: &Value, encryption_key: SecretString) -> Result<LlmConfig> {
    if value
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
                id: p.get("id").and_then(Value::as_str).unwrap_or("").to_string(),
                name: p.get("name").and_then(Value::as_str).unwrap_or("").to_string(),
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
        Some(RoleTarget::new(
            v.get("providerId").and_then(Value::as_str)?,
            v.get("model").and_then(Value::as_str)?,
        ))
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
    let mut cfg = LlmConfig {
        version: value.get("version").and_then(Value::as_u64).unwrap_or(1),
        providers,
        routing,
        fallbacks,
        fallback_to_builtin: value
            .get("fallbackToWorkersAi")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        encryption_key,
    };
    if cfg.provider(BUILTIN_PROVIDER_ID).is_none() {
        cfg.providers.push(LlmProvider {
            id: BUILTIN_PROVIDER_ID.into(),
            name: "Built-in (Workers AI)".into(),
            kind: ProviderKind::Builtin,
            base_url: String::new(),
            api_key: None,
            models: vec![
                builtin_models::CHAT.into(),
                builtin_models::VERIFIER.into(),
                builtin_models::SCANNER.into(),
            ],
        });
    }
    Ok(cfg)
}

#[async_trait(?Send)]
impl SettingsStore for NeonStore {
    async fn llm_config(&self) -> Result<LlmConfig> {
        let Some(value) = self.get_setting(LLM_CONFIG_KEY).await? else {
            return Ok(LlmConfig::with_builtin_defaults(self.encryption_key.clone()));
        };
        parse_llm_config(&value, self.encryption_key.clone())
    }

    async fn set_llm_config(&self, config: &LlmConfig) -> Result<()> {
        let value = serde_json::to_value(config).map_err(|e| Error::config(e.to_string()))?;
        self.set_setting(LLM_CONFIG_KEY, &value).await
    }

    async fn get_setting(&self, key: &str) -> Result<Option<Value>> {
        let resp = self
            .query(
                "SELECT value_json FROM app_settings WHERE key = $1",
                vec![json!(key)],
            )
            .await?;
        Ok(resp.rows.first().map(|r| json_col(r, "value_json")))
    }

    async fn set_setting(&self, key: &str, value: &Value) -> Result<()> {
        self.query(
            r#"INSERT INTO app_settings (key, value_json, updated_at)
               VALUES ($1, $2::jsonb, NOW())
               ON CONFLICT (key) DO UPDATE
               SET value_json = EXCLUDED.value_json, updated_at = NOW()"#,
            vec![json!(key), json!(value.to_string())],
        )
        .await?;
        Ok(())
    }

    async fn mailbox_settings(&self, mailbox_id: &str) -> Result<Option<Value>> {
        let id = norm_id(mailbox_id);
        let resp = self
            .query(
                "SELECT settings_json FROM mailbox_settings WHERE mailbox_id = $1",
                vec![json!(id)],
            )
            .await?;
        Ok(resp.rows.first().map(|r| json_col(r, "settings_json")))
    }
}

#[async_trait(?Send)]
impl MailboxStore for NeonStore {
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
        let resp = self
            .query(
                r#"SELECT mailbox_id, id, folder, subject, sender, recipient, date, body_html,
                          thread_id, in_reply_to, email_references, message_id, read
                   FROM emails
                   WHERE mailbox_id = $1 AND folder = $2
                   ORDER BY date DESC
                   LIMIT $3 OFFSET $4"#,
                vec![json!(mb), json!(folder), json!(limit_i), json!(offset_i)],
            )
            .await?;
        Ok(resp.rows.iter().filter_map(row_to_email).collect())
    }

    async fn search_emails(
        &self,
        mailbox_id: &str,
        query: &str,
        folder: Option<&str>,
    ) -> Result<Vec<Email>> {
        let mb = norm_id(mailbox_id);
        let pattern = format!("%{}%", escape_like(query));
        let resp = match folder {
            Some(f) => {
                self.query(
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
                    vec![json!(mb), json!(f), json!(pattern)],
                )
                .await?
            }
            None => {
                self.query(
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
                    vec![json!(mb), json!(pattern)],
                )
                .await?
            }
        };
        Ok(resp.rows.iter().filter_map(row_to_email).collect())
    }

    async fn count_emails(&self, mailbox_id: &str, folder: &str) -> Result<usize> {
        let mb = norm_id(mailbox_id);
        let resp = self
            .query(
                "SELECT COUNT(*) AS cnt FROM emails WHERE mailbox_id = $1 AND folder = $2",
                vec![json!(mb), json!(folder)],
            )
            .await?;
        Ok(resp
            .rows
            .first()
            .and_then(|r| i64_col(r, "cnt"))
            .unwrap_or(0)
            .max(0) as usize)
    }

    async fn get_email(&self, mailbox_id: &str, email_id: &str) -> Result<Option<Email>> {
        let mb = norm_id(mailbox_id);
        let resp = self
            .query(
                r#"SELECT mailbox_id, id, folder, subject, sender, recipient, date, body_html,
                          thread_id, in_reply_to, email_references, message_id, read
                   FROM emails
                   WHERE mailbox_id = $1 AND id = $2"#,
                vec![json!(mb), json!(email_id)],
            )
            .await?;
        Ok(resp.rows.first().and_then(row_to_email))
    }

    async fn get_thread(&self, mailbox_id: &str, thread_id: &str) -> Result<Vec<Email>> {
        let mb = norm_id(mailbox_id);
        let resp = self
            .query(
                r#"SELECT mailbox_id, id, folder, subject, sender, recipient, date, body_html,
                          thread_id, in_reply_to, email_references, message_id, read
                   FROM emails
                   WHERE mailbox_id = $1 AND thread_id = $2
                   ORDER BY date ASC"#,
                vec![json!(mb), json!(thread_id)],
            )
            .await?;
        Ok(resp.rows.iter().filter_map(row_to_email).collect())
    }

    async fn create_email(&self, mailbox_id: &str, email: Email) -> Result<()> {
        let mb = norm_id(mailbox_id);
        let refs_str = json!(email.references).to_string();
        self.query(
            r#"INSERT INTO emails
               (mailbox_id, id, folder, subject, sender, recipient, date, body_html,
                thread_id, in_reply_to, email_references, message_id, read)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11::jsonb,$12,$13)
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
            vec![
                json!(mb),
                json!(email.id),
                json!(email.folder),
                json!(email.subject),
                json!(email.sender),
                json!(email.recipient),
                json!(email.date),
                json!(email.body_html),
                json!(email.thread_id),
                json!(email.in_reply_to),
                json!(refs_str),
                json!(email.message_id),
                json!(email.read),
            ],
        )
        .await?;
        Ok(())
    }

    async fn update_email(
        &self,
        mailbox_id: &str,
        email_id: &str,
        patch: EmailPatch,
    ) -> Result<Option<Email>> {
        let mb = norm_id(mailbox_id);
        let resp = self
            .query(
                r#"UPDATE emails SET
                     subject = COALESCE($3, subject),
                     body_html = COALESCE($4, body_html),
                     recipient = COALESCE($5, recipient),
                     read = COALESCE($6, read)
                   WHERE mailbox_id = $1 AND id = $2
                   RETURNING mailbox_id, id, folder, subject, sender, recipient, date, body_html,
                             thread_id, in_reply_to, email_references, message_id, read"#,
                vec![
                    json!(mb),
                    json!(email_id),
                    json!(patch.subject),
                    json!(patch.body_html),
                    json!(patch.recipient),
                    json!(patch.read),
                ],
            )
            .await?;
        Ok(resp.rows.first().and_then(row_to_email))
    }

    async fn move_email(&self, mailbox_id: &str, email_id: &str, folder: &str) -> Result<bool> {
        let mb = norm_id(mailbox_id);
        let resp = self
            .query(
                "UPDATE emails SET folder = $3 WHERE mailbox_id = $1 AND id = $2",
                vec![json!(mb), json!(email_id), json!(folder)],
            )
            .await?;
        Ok(resp.row_count.unwrap_or(0) > 0)
    }

    async fn delete_email(&self, mailbox_id: &str, email_id: &str) -> Result<Option<Email>> {
        let mb = norm_id(mailbox_id);
        let resp = self
            .query(
                r#"DELETE FROM emails WHERE mailbox_id = $1 AND id = $2
                   RETURNING mailbox_id, id, folder, subject, sender, recipient, date, body_html,
                             thread_id, in_reply_to, email_references, message_id, read"#,
                vec![json!(mb), json!(email_id)],
            )
            .await?;
        Ok(resp.rows.first().and_then(row_to_email))
    }

    async fn list_mailboxes(&self) -> Result<Vec<MailboxSummary>> {
        let resp = self
            .query(
                "SELECT id, email, name FROM mailboxes WHERE status = 'active' ORDER BY email ASC",
                Vec::new(),
            )
            .await?;
        Ok(resp
            .rows
            .into_iter()
            .filter_map(|r| {
                Some(MailboxSummary {
                    id: str_col(&r, "id")?,
                    email: str_col(&r, "email").unwrap_or_default(),
                    name: str_col(&r, "name").unwrap_or_default(),
                })
            })
            .collect())
    }

    async fn check_send_rate_limit(&self, _mailbox_id: &str) -> Result<Option<String>> {
        Ok(None)
    }

    async fn check_llm_rate_limit(&self, mailbox_id: &str) -> Result<Option<String>> {
        let mb = norm_id(mailbox_id);
        self.query(
            "DELETE FROM llm_rate_events WHERE mailbox_id = $1 AND created_at < NOW() - INTERVAL '1 hour'",
            vec![json!(mb)],
        )
        .await?;
        let resp = self
            .query(
                r#"WITH cnt AS (
                     SELECT COUNT(*) AS n FROM llm_rate_events
                     WHERE mailbox_id = $1 AND created_at >= NOW() - INTERVAL '1 hour'
                   ), ins AS (
                     INSERT INTO llm_rate_events (mailbox_id)
                     SELECT $1 FROM cnt WHERE cnt.n < $2
                     RETURNING id
                   )
                   SELECT (SELECT COUNT(*) FROM ins) AS inserted"#,
                vec![json!(mb), json!(LLM_LIMIT_PER_HOUR)],
            )
            .await?;
        let inserted = resp
            .rows
            .first()
            .and_then(|r| i64_col(r, "inserted"))
            .unwrap_or(0);
        if inserted == 0 {
            Ok(Some(format!(
                "LLM rate limit reached ({LLM_LIMIT_PER_HOUR}/hour)"
            )))
        } else {
            Ok(None)
        }
    }

    async fn mark_inbound_processed(
        &self,
        mailbox_id: &str,
        email_id: &str,
        outcome: &str,
    ) -> Result<bool> {
        let mb = norm_id(mailbox_id);
        let resp = self
            .query(
                r#"INSERT INTO inbound_claims (mailbox_id, email_id, outcome)
                   VALUES ($1, $2, $3)
                   ON CONFLICT (mailbox_id, email_id) DO NOTHING
                   RETURNING email_id"#,
                vec![json!(mb), json!(email_id), json!(outcome)],
            )
            .await?;
        Ok(!resp.rows.is_empty())
    }

    async fn release_inbound_claim(&self, mailbox_id: &str, email_id: &str) -> Result<()> {
        let mb = norm_id(mailbox_id);
        self.query(
            "DELETE FROM inbound_claims WHERE mailbox_id = $1 AND email_id = $2",
            vec![json!(mb), json!(email_id)],
        )
        .await?;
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

#[async_trait(?Send)]
impl ConversationStore for NeonStore {
    async fn messages(&self, conversation_id: &str) -> Result<Vec<ConversationMessage>> {
        let resp = self
            .query(
                r#"SELECT id, role, text, tool_calls
                   FROM agent_messages
                   WHERE conversation_id = $1
                   ORDER BY seq ASC"#,
                vec![json!(conversation_id)],
            )
            .await?;
        Ok(resp
            .rows
            .into_iter()
            .filter_map(|r| {
                let calls_val = json_col(&r, "tool_calls");
                let tool_calls: Vec<String> = serde_json::from_value(calls_val).unwrap_or_default();
                Some(ConversationMessage {
                    id: str_col(&r, "id")?,
                    role: str_col(&r, "role").unwrap_or_else(|| "user".into()),
                    text: str_col(&r, "text").unwrap_or_default(),
                    tool_calls,
                })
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
        self.query(
            "DELETE FROM agent_messages WHERE conversation_id = $1",
            vec![json!(conversation_id)],
        )
        .await?;
        for (seq, msg) in messages.iter().enumerate() {
            self.query(
                r#"INSERT INTO agent_messages (conversation_id, seq, id, role, text, tool_calls)
                   VALUES ($1, $2, $3, $4, $5, $6::jsonb)"#,
                vec![
                    json!(conversation_id),
                    json!(seq as i32),
                    json!(msg.id),
                    json!(msg.role),
                    json!(msg.text),
                    json!(json!(msg.tool_calls).to_string()),
                ],
            )
            .await?;
        }
        Ok(())
    }

    async fn clear(&self, conversation_id: &str) -> Result<()> {
        self.query(
            "DELETE FROM agent_messages WHERE conversation_id = $1",
            vec![json!(conversation_id)],
        )
        .await?;
        Ok(())
    }
}
