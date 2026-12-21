//! # Agentic Inbox Pipeline (Rust rebuild)
//!
//! A portable, security-first reimplementation of the AI pipeline behind
//! `hellocloudwebdev/agentic-inbox`. The original is a TypeScript application
//! bound to Cloudflare Workers, Durable Objects and Neon. This crate keeps the
//! *behaviour* (model routing, injection scanning, draft verification, tool
//! calling, permission gates, inbound automation, skills) but rebuilds the
//! architecture so it is:
//!
//! - **Portable** — storage, model transport and mail transport are traits;
//!   nothing here requires Cloudflare or a particular database.
//! - **Testable** — every side effect is injectable, so the whole pipeline runs
//!   against deterministic mocks in unit/integration tests.
//! - **Resilient** — versioned config cache, per-target circuit breakers,
//!   classified retries with jittered backoff and per-attempt timeouts.
//! - **Fail-closed by design** — injection scans and send permissions are
//!   enforced at the tool boundary, never only in a prompt or a UI.
//! - **Secret-safe** — API keys use [`secrets::SecretString`] with redacted
//!   formatting and zeroization on drop; logs pass through [`security::redact`].
//!
//! Start with [`pipeline::InboundPipeline`] for the automated email workflow,
//! [`pipeline::EmailIntelligence`] for AI briefings and priority labels,
//! [`agent::AgentRunner`] for chat, and [`llm::RoleRouter`] for model routing.

pub mod agent;
pub mod clock;
pub mod config;
pub mod error;
pub mod llm;
pub mod mcp;
pub mod observability;
pub mod pipeline;
#[cfg(feature = "server")]
pub mod runtime;
pub mod secrets;
pub mod security;
pub mod storage;

pub use error::{Error, Result};
