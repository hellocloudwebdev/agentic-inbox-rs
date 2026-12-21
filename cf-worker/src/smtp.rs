//! SMTP client built on Cloudflare Workers TCP sockets (`cloudflare:sockets`).
//! Supports port 465 implicit TLS and port 587 STARTTLS using existing
//! `ZOHO_SMTP_*` variables/secrets.

use agentic_inbox_pipeline::{
    agent::{MailTransport, OutgoingMail},
    error::{Error, Result},
    pipeline::{
        sanitize_header_value, strip_html_to_text, DeliveryOutcome, NotificationMessage,
        NotificationSender,
    },
    secrets::SecretString,
    security::redact,
};
use async_trait::async_trait;
use base64::{engine::general_purpose, Engine as _};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use uuid::Uuid;
use worker::{SecureTransport, Socket};

#[derive(Debug, Clone)]
pub struct SmtpConfig {
    pub host: String,
    pub port: u16,
    pub username: String,
    pub password: SecretString,
    pub from_name: Option<String>,
}

#[derive(Clone)]
pub struct WorkersSmtpTransport {
    config: SmtpConfig,
}

impl std::fmt::Debug for WorkersSmtpTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkersSmtpTransport")
            .field("host", &self.config.host)
            .field("port", &self.config.port)
            .field("username", &self.config.username)
            .finish()
    }
}

impl WorkersSmtpTransport {
    pub fn new(config: SmtpConfig) -> Self {
        Self { config }
    }

    async fn read_reply(socket: &mut Socket) -> Result<(u16, String)> {
        let mut buf = Vec::with_capacity(512);
        let mut chunk = [0u8; 1024];
        loop {
            let n = socket
                .read(&mut chunk)
                .await
                .map_err(|e| Error::mail_ambiguous(format!("SMTP read failed: {e}")))?;
            if n == 0 {
                return Err(Error::mail_ambiguous("SMTP connection closed unexpectedly"));
            }
            buf.extend_from_slice(&chunk[..n]);
            if buf.len() > 16 * 1024 {
                return Err(Error::config("SMTP reply exceeded 16 KiB"));
            }
            let text = String::from_utf8_lossy(&buf);
            if text.ends_with("\r\n") || text.ends_with('\n') {
                let mut code = 0u16;
                let mut complete = false;
                for line in text.lines() {
                    if line.len() >= 4 {
                        if let Ok(c) = line[..3].parse::<u16>() {
                            code = c;
                            if line.as_bytes()[3] == b' ' {
                                complete = true;
                            }
                        }
                    } else if line.len() == 3 {
                        if let Ok(c) = line.parse::<u16>() {
                            code = c;
                            complete = true;
                        }
                    }
                }
                if complete {
                    return Ok((code, text.into_owned()));
                }
            }
        }
    }

    async fn cmd(socket: &mut Socket, line: &str, expect_prefix: u16) -> Result<String> {
        let payload = format!("{line}\r\n");
        socket
            .write_all(payload.as_bytes())
            .await
            .map_err(|e| Error::mail_ambiguous(format!("SMTP write failed: {e}")))?;
        let (code, reply) = Self::read_reply(socket).await?;
        if code / 100 != expect_prefix {
            let msg = format!("SMTP rejected command ({code}): {}", redact(reply.trim()));
            return if code >= 400 && code < 500 {
                Err(Error::mail_ambiguous(msg))
            } else {
                Err(Error::config(msg))
            };
        }
        Ok(reply)
    }

    async fn send_raw(
        &self,
        from_addr: &str,
        to_addr: &str,
        subject: &str,
        message_id: &str,
        extra_headers: &[(String, String)],
        raw_body: &str,
    ) -> Result<()> {
        let implicit_tls = self.config.port == 465;
        let mut socket = Socket::builder()
            .secure_transport(if implicit_tls {
                SecureTransport::On
            } else {
                SecureTransport::StartTls
            })
            .connect(&self.config.host, self.config.port)
            .map_err(|e| Error::config(format!("SMTP connect failed: {}", redact(&e.to_string()))))?;

        let (greet_code, greet_msg) = Self::read_reply(&mut socket).await?;
        if greet_code / 100 != 2 {
            return Err(Error::config(format!(
                "SMTP greeting failed ({greet_code}): {}",
                redact(greet_msg.trim())
            )));
        }

        let ehlo_domain = from_addr
            .split_once('@')
            .map(|(_, d)| d)
            .unwrap_or("localhost");
        Self::cmd(&mut socket, &format!("EHLO {ehlo_domain}"), 2).await?;

        if !implicit_tls {
            Self::cmd(&mut socket, "STARTTLS", 2).await?;
            socket = socket.start_tls();
            Self::cmd(&mut socket, &format!("EHLO {ehlo_domain}"), 2).await?;
        }

        Self::cmd(&mut socket, "AUTH LOGIN", 3).await?;
        let user_b64 = general_purpose::STANDARD.encode(self.config.username.as_bytes());
        Self::cmd(&mut socket, &user_b64, 3).await?;
        let pass_b64 = general_purpose::STANDARD.encode(self.config.password.expose().as_bytes());
        Self::cmd(&mut socket, &pass_b64, 2).await?;

        Self::cmd(&mut socket, &format!("MAIL FROM:<{from_addr}>"), 2).await?;
        Self::cmd(&mut socket, &format!("RCPT TO:<{to_addr}>"), 2).await?;
        Self::cmd(&mut socket, "DATA", 3).await?;

        let from_header = match self.config.from_name.as_deref().filter(|s| !s.trim().is_empty()) {
            Some(name) => format!("\"{}\" <{from_addr}>", sanitize_header_value(name.trim()).replace('"', "")),
            None => from_addr.to_string(),
        };

        let mut msg = String::new();
        msg.push_str(&format!("From: {from_header}\r\n"));
        msg.push_str(&format!("To: {to_addr}\r\n"));
        msg.push_str(&format!("Subject: {}\r\n", sanitize_header_value(subject)));
        msg.push_str(&format!("Message-ID: {message_id}\r\n"));
        msg.push_str("MIME-Version: 1.0\r\n");
        for (k, v) in extra_headers {
            msg.push_str(&format!("{k}: {}\r\n", sanitize_header_value(v)));
        }
        msg.push_str(&dot_stuff(raw_body));
        if !msg.ends_with("\r\n") {
            msg.push_str("\r\n");
        }
        msg.push_str(".\r\n");

        socket
            .write_all(msg.as_bytes())
            .await
            .map_err(|e| Error::mail_ambiguous(format!("SMTP DATA write failed: {e}")))?;
        let (data_code, data_reply) = Self::read_reply(&mut socket).await?;
        if data_code / 100 != 2 {
            let err_msg = format!("SMTP DATA rejected ({data_code}): {}", redact(data_reply.trim()));
            return if data_code >= 500 {
                Err(Error::config(err_msg))
            } else {
                Err(Error::mail_ambiguous(err_msg))
            };
        }
        let _ = Self::cmd(&mut socket, "QUIT", 2).await;
        Ok(())
    }
}

fn dot_stuff(body: &str) -> String {
    let mut out = String::with_capacity(body.len() + 32);
    for line in body.split('\n') {
        let clean = line.trim_end_matches('\r');
        if clean.starts_with('.') {
            out.push('.');
        }
        out.push_str(clean);
        out.push_str("\r\n");
    }
    out
}

#[async_trait(?Send)]
impl MailTransport for WorkersSmtpTransport {
    async fn send(&self, mail: OutgoingMail) -> Result<String> {
        let from = if mail.from.trim().is_empty() {
            self.config.username.trim().to_ascii_lowercase()
        } else {
            mail.from.trim().to_ascii_lowercase()
        };
        let to = mail.to.trim().to_ascii_lowercase();
        let domain = from.split_once('@').map(|(_, d)| d).unwrap_or("localhost");
        let message_id = mail
            .headers
            .get("Message-ID")
            .cloned()
            .unwrap_or_else(|| format!("<{}@{domain}>", Uuid::new_v4()));

        let boundary = format!("aib_{}", Uuid::new_v4().simple());
        let plain = strip_html_to_text(&mail.html);
        let body = format!(
            "Content-Type: multipart/alternative; boundary=\"{boundary}\"\r\n\
             \r\n\
             --{boundary}\r\n\
             Content-Type: text/plain; charset=utf-8\r\n\
             Content-Transfer-Encoding: 8bit\r\n\
             \r\n\
             {plain}\r\n\
             --{boundary}\r\n\
             Content-Type: text/html; charset=utf-8\r\n\
             Content-Transfer-Encoding: 8bit\r\n\
             \r\n\
             {}\r\n\
             --{boundary}--\r\n",
            mail.html
        );
        let mut extra = Vec::new();
        if let Some(v) = mail.headers.get("In-Reply-To") {
            extra.push(("In-Reply-To".into(), v.clone()));
        }
        if let Some(v) = mail.headers.get("References") {
            extra.push(("References".into(), v.clone()));
        }
        self.send_raw(&from, &to, &mail.subject, &message_id, &extra, &body)
            .await?;
        Ok(message_id)
    }
}

#[async_trait(?Send)]
impl NotificationSender for WorkersSmtpTransport {
    async fn send(&self, message: &NotificationMessage) -> DeliveryOutcome {
        let from = if message.from.trim().is_empty() {
            self.config.username.trim().to_ascii_lowercase()
        } else {
            message.from.trim().to_ascii_lowercase()
        };
        let to = message.to.trim().to_ascii_lowercase();
        let domain = from.split_once('@').map(|(_, d)| d).unwrap_or("localhost");
        let message_id = format!("<{}@{domain}>", Uuid::new_v4());
        let body = format!(
            "Content-Type: text/plain; charset=utf-8\r\n\
             Content-Transfer-Encoding: 8bit\r\n\
             \r\n\
             {}\r\n",
            message.text
        );
        match self
            .send_raw(&from, &to, &message.subject, &message_id, &[], &body)
            .await
        {
            Ok(()) => DeliveryOutcome::Sent,
            Err(Error::MailAmbiguous(_)) => DeliveryOutcome::Ambiguous,
            Err(err) => DeliveryOutcome::Failed(redact(&err.to_string())),
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct UnconfiguredMailer;

#[async_trait(?Send)]
impl MailTransport for UnconfiguredMailer {
    async fn send(&self, _mail: OutgoingMail) -> Result<String> {
        Err(Error::config(
            "SMTP is not configured; set ZOHO_SMTP_HOST, ZOHO_SMTP_USERNAME, and ZOHO_SMTP_PASSWORD",
        ))
    }
}

#[async_trait(?Send)]
impl NotificationSender for UnconfiguredMailer {
    async fn send(&self, _message: &NotificationMessage) -> DeliveryOutcome {
        DeliveryOutcome::Failed("SMTP is not configured".into())
    }
}
