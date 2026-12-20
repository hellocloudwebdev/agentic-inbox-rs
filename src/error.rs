//! Unified error model with retry classification.
//!
//! The original pipeline threw untyped errors from fetch/SDK calls, which made
//! its fallback layer unable to distinguish "wrong API key" (do not retry) from
//! "provider timed out" (retry the next target). Every provider error here
//! carries a [`RetryClass`] so the router can make that decision explicitly.

use serde::{Deserialize, Serialize};

/// How a caller should treat a failed attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetryClass {
    /// Network error, timeout, 5xx, 429 — try the next target.
    Transient,
    /// 401/403, malformed request, unknown model — never retry this target.
    Permanent,
    /// Explicit rate limit — try the next target after a longer backoff.
    RateLimited,
}

impl RetryClass {
    pub fn is_retryable(self) -> bool {
        matches!(self, Self::Transient | Self::RateLimited)
    }
}

/// A single failed model attempt, reported by the router.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttemptFailure {
    pub provider_id: String,
    pub model: String,
    pub class: RetryClass,
    pub status: Option<u16>,
    pub message: String,
    /// True when the circuit breaker skipped this target without calling it.
    pub skipped: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("configuration error: {0}")]
    Config(String),

    #[error("unsafe provider URL: {0}")]
    UnsafeUrl(String),

    #[error("provider '{provider}' model '{model}' failed: {message}")]
    Provider {
        provider: String,
        model: String,
        message: String,
        class: RetryClass,
        status: Option<u16>,
    },

    #[error("no usable model for role '{role}' (attempts: {attempts:?})")]
    AllModelsFailed {
        role: String,
        attempts: Vec<AttemptFailure>,
    },

    #[error("policy denied '{capability}' for {caller}: {reason}")]
    PolicyDenied {
        capability: String,
        caller: String,
        reason: String,
    },

    #[error("tool '{name}' failed: {message}")]
    Tool { name: String, message: String },

    #[error("prompt injection detected: {signals:?}")]
    Injection { signals: Vec<String> },

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("mail delivery outcome is ambiguous (do not retry): {0}")]
    MailAmbiguous(String),

    #[error("storage error: {0}")]
    Storage(String),

    #[error("rate limited: {0}")]
    RateLimited(String),

    #[error("operation timed out after {0} ms")]
    Timeout(u64),

    #[error("parse error: {0}")]
    Parse(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

impl Error {
    pub fn config(msg: impl Into<String>) -> Self {
        Self::Config(msg.into())
    }
    pub fn storage(msg: impl Into<String>) -> Self {
        Self::Storage(msg.into())
    }
    pub fn tool(name: impl Into<String>, msg: impl Into<String>) -> Self {
        Self::Tool {
            name: name.into(),
            message: msg.into(),
        }
    }
    pub fn invalid_arg(msg: impl Into<String>) -> Self {
        Self::InvalidArgument(msg.into())
    }
    pub fn mail_ambiguous(msg: impl Into<String>) -> Self {
        Self::MailAmbiguous(msg.into())
    }
}

pub type Result<T> = std::result::Result<T, Error>;
