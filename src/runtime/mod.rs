//! Production server runtime: Postgres (Neon-compatible), Zoho/SMTP, Clerk JWKS,
//! Workers AI REST fallback, RFC 822 MIME ingest, MCP Streamable HTTP, and Axum API.

pub mod auth;
pub mod config;
pub mod http;
pub mod inbound_mime;
pub mod mcp_http;
pub mod postgres;
pub mod smtp;
pub mod workers_ai;

pub use config::ServerConfig;
pub use postgres::PostgresStore;
pub use smtp::{SmtpConfig, SmtpTransport};
pub use workers_ai::RoutingTransport;
