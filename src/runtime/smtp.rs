//! SMTP adapter (Zoho-compatible) implementing both [`MailTransport`] and
//! [`NotificationSender`] with explicit ambiguous-delivery classification.

use std::time::Duration;

use async_trait::async_trait;
use lettre::{
    message::{Mailbox, MultiPart, SinglePart},
    transport::smtp::{authentication::Credentials, AsyncSmtpTransport},
    AsyncTransport, Message, Tokio1Executor,
};
use uuid::Uuid;

use crate::{
    agent::{MailTransport, OutgoingMail},
    error::{Error, Result},
    pipeline::{
        sanitize_header_value, strip_html_to_text, DeliveryOutcome, NotificationMessage,
        NotificationSender,
    },
    secrets::SecretString,
    security::redact,
};

const SMTP_TIMEOUT: Duration = Duration::from_secs(20);

#[derive(Debug, Clone)]
pub struct SmtpConfig {
    pub host: String,
    pub port: u16,
    pub username: String,
    pub password: SecretString,
    pub from_name: Option<String>,
}

#[derive(Clone)]
pub struct SmtpTransport {
    mailer: AsyncSmtpTransport<Tokio1Executor>,
    username: String,
    from_name: Option<String>,
}

impl std::fmt::Debug for SmtpTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SmtpTransport")
            .field("username", &self.username)
            .field("from_name", &self.from_name)
            .finish()
    }
}

impl SmtpTransport {
    pub fn new(config: SmtpConfig) -> Result<Self> {
        let creds = Credentials::new(
            config.username.clone(),
            config.password.expose().to_string(),
        );
        let builder = if config.port == 465 {
            AsyncSmtpTransport::<Tokio1Executor>::relay(&config.host)
        } else {
            AsyncSmtpTransport::<Tokio1Executor>::starttls_relay(&config.host)
        }
        .map_err(|e| Error::config(format!("invalid SMTP host '{}': {e}", config.host)))?;
        let mailer = builder
            .port(config.port)
            .credentials(creds)
            .timeout(Some(SMTP_TIMEOUT))
            .build();
        Ok(Self {
            mailer,
            username: config.username,
            from_name: config.from_name,
        })
    }

    fn build_from_mailbox(&self, override_from: &str) -> Result<Mailbox> {
        let address = if override_from.trim().is_empty() {
            &self.username
        } else {
            override_from.trim()
        };
        let parsed = address
            .parse()
            .map_err(|e| Error::invalid_arg(format!("invalid From address '{address}': {e}")))?;
        Ok(Mailbox::new(
            self.from_name
                .as_deref()
                .filter(|n| !n.trim().is_empty())
                .map(|n| sanitize_header_value(n.trim())),
            parsed,
        ))
    }

    fn is_ambiguous(err: &lettre::transport::smtp::Error) -> bool {
        if err.is_permanent() || err.is_client() || err.is_tls() || err.is_transport_shutdown() {
            return false;
        }
        if err.is_timeout() || err.is_transient() || err.is_response() {
            return true;
        }
        let mut source = std::error::Error::source(err);
        while let Some(cur) = source {
            if cur.is::<std::io::Error>() {
                return true;
            }
            source = cur.source();
        }
        false
    }
}

#[async_trait]
impl MailTransport for SmtpTransport {
    async fn send(&self, mail: OutgoingMail) -> Result<String> {
        let from = self.build_from_mailbox(&mail.from)?;
        let to: Mailbox =
            mail.to.trim().parse().map_err(|e| {
                Error::invalid_arg(format!("invalid To address '{}': {e}", mail.to))
            })?;
        let domain = from.email.domain().to_string();
        let message_id = mail
            .headers
            .get("Message-ID")
            .cloned()
            .unwrap_or_else(|| format!("<{}@{domain}>", Uuid::new_v4()));

        let mut builder = Message::builder()
            .from(from)
            .to(to)
            .subject(sanitize_header_value(&mail.subject))
            .message_id(Some(message_id.clone()));

        if let Some(in_reply_to) = mail.headers.get("In-Reply-To") {
            builder = builder.in_reply_to(sanitize_header_value(in_reply_to));
        }
        if let Some(references) = mail.headers.get("References") {
            builder = builder.references(sanitize_header_value(references));
        }

        let plain = strip_html_to_text(&mail.html);
        let msg = builder
            .multipart(MultiPart::alternative_plain_html(plain, mail.html))
            .map_err(|e| Error::invalid_arg(format!("failed to compose email: {e}")))?;

        match self.mailer.send(msg).await {
            Ok(_) => Ok(message_id),
            Err(err) if Self::is_ambiguous(&err) => {
                Err(Error::mail_ambiguous(redact(&err.to_string())))
            }
            Err(err) => Err(Error::config(format!(
                "SMTP send rejected before submission: {}",
                redact(&err.to_string())
            ))),
        }
    }
}

#[async_trait]
impl NotificationSender for SmtpTransport {
    async fn send(&self, message: &NotificationMessage) -> DeliveryOutcome {
        let from = match self.build_from_mailbox(&message.from) {
            Ok(mb) => mb,
            Err(err) => return DeliveryOutcome::Failed(redact(&err.to_string())),
        };
        let to: Mailbox = match message.to.trim().parse() {
            Ok(mb) => mb,
            Err(err) => return DeliveryOutcome::Failed(format!("invalid recipient: {err}")),
        };
        let msg = match Message::builder()
            .from(from)
            .to(to)
            .subject(sanitize_header_value(&message.subject))
            .singlepart(SinglePart::plain(message.text.clone()))
        {
            Ok(m) => m,
            Err(err) => return DeliveryOutcome::Failed(format!("compose failed: {err}")),
        };
        match self.mailer.send(msg).await {
            Ok(_) => DeliveryOutcome::Sent,
            Err(err) if Self::is_ambiguous(&err) => DeliveryOutcome::Ambiguous,
            Err(err) => DeliveryOutcome::Failed(redact(&err.to_string())),
        }
    }
}

/// Fail-closed mail transport used when SMTP credentials are not configured yet.
#[derive(Debug, Default, Clone, Copy)]
pub struct UnconfiguredMailer;

#[async_trait]
impl MailTransport for UnconfiguredMailer {
    async fn send(&self, _mail: OutgoingMail) -> Result<String> {
        Err(Error::config(
            "SMTP is not configured; set ZOHO_SMTP_HOST, ZOHO_SMTP_USERNAME, and ZOHO_SMTP_PASSWORD",
        ))
    }
}

#[async_trait]
impl NotificationSender for UnconfiguredMailer {
    async fn send(&self, _message: &NotificationMessage) -> DeliveryOutcome {
        DeliveryOutcome::Failed("SMTP is not configured".into())
    }
}
