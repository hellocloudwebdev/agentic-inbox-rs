//! Production HTTP/MCP server binary (`agentic-inbox-server`).

use std::{net::SocketAddr, sync::Arc, time::Duration};

use agentic_inbox_pipeline::{
    agent::{AgentRunner, AgentServices, MailTransport, ToolRegistry},
    config::AgentConfig,
    llm::{BreakerRegistry, ConfigCache, HttpTransport, RoleRouter},
    mcp::McpAuthenticator,
    observability::InMemoryMetrics,
    pipeline::{
        DraftVerifier, EmailIntelligence, InboundPipeline, NotificationConfig, NotificationEngine,
        NotificationSender,
    },
    runtime::{
        auth::{ClerkJwksVerifier, ClerkUserClient},
        http::{build_router, AppState},
        smtp::UnconfiguredMailer,
        PostgresStore, RoutingTransport, ServerConfig, SmtpConfig, SmtpTransport,
    },
    security::{
        injection::InjectionScanner,
        url::{TokioDnsResolver, UrlPolicy},
    },
};
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .json()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,tower_http=info")),
        )
        .with_target(true)
        .init();

    let config = ServerConfig::from_env()?;
    tracing::info!(
        port = config.port,
        smtp_configured = config.smtp_configured(),
        workers_ai_configured =
            config.cloudflare_account_id.is_some() && config.cloudflare_api_token.is_some(),
        clerk_jwks_configured = config.clerk_jwks_url.is_some(),
        "starting agentic-inbox-server"
    );

    let store =
        PostgresStore::connect(&config.database_url, config.llm_encryption_key.clone()).await?;
    store.migrate().await?;

    for email in &config.email_addresses {
        if let Err(err) = store.upsert_mailbox(email, "").await {
            tracing::warn!(mailbox = %email, error = %err, "failed to seed mailbox");
        }
    }

    let store_arc = Arc::new(store.clone());
    let metrics = Arc::new(InMemoryMetrics::new());
    let agent_config = AgentConfig::default();

    let url_policy = UrlPolicy {
        allow_loopback: config.allow_loopback_providers,
        allow_private_networks: false,
    };
    let http_transport = HttpTransport::new(url_policy, Arc::new(TokioDnsResolver));
    let routing_transport = Arc::new(RoutingTransport::new(
        http_transport,
        config.cloudflare_account_id.clone(),
        config.cloudflare_api_token.clone(),
    ));

    let cache = Arc::new(ConfigCache::new(store_arc.clone(), Duration::from_secs(30)));
    let router = Arc::new(RoleRouter::new(
        cache,
        routing_transport,
        Arc::new(BreakerRegistry::default()),
        metrics.clone(),
        agent_config.clone(),
    ));

    let (mailer, notif_sender): (Arc<dyn MailTransport>, Arc<dyn NotificationSender>) =
        if config.smtp_configured() {
            let smtp = Arc::new(SmtpTransport::new(SmtpConfig {
                host: config.smtp_host.clone().unwrap_or_default(),
                port: config.smtp_port,
                username: config.smtp_username.clone().unwrap_or_default(),
                password: config
                    .smtp_password
                    .clone()
                    .expect("smtp_configured checked"),
                from_name: config.smtp_from_name.clone(),
            })?);
            (smtp.clone(), smtp)
        } else {
            tracing::warn!(
                "SMTP credentials not set; outbound send and notification alerts will fail closed"
            );
            let unconfigured = Arc::new(UnconfiguredMailer);
            (unconfigured.clone(), unconfigured)
        };

    let scanner = Arc::new(InjectionScanner::new(
        router.clone(),
        agent_config.clone(),
        metrics.clone(),
    ));
    let verifier = Arc::new(DraftVerifier::new(
        router.clone(),
        agent_config.clone(),
        metrics.clone(),
    ));
    let intelligence = Arc::new(EmailIntelligence::new(
        router.clone(),
        agent_config.clone(),
        metrics.clone(),
    ));
    let default_recipient = config
        .clerk_allowed_email
        .split(',')
        .next()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let notifications = Arc::new(NotificationEngine::new(
        store_arc.clone(),
        store_arc.clone(),
        notif_sender,
        metrics.clone(),
        Some(intelligence.clone()),
        NotificationConfig {
            from_address: config.default_from_address(),
            default_recipient,
        },
    ));
    let tools = ToolRegistry::with_defaults(metrics.clone());
    let runner = Arc::new(AgentRunner::new(
        router.clone(),
        tools.clone(),
        AgentServices {
            mailbox: store_arc.clone(),
            settings_store: store_arc.clone(),
            verifier: verifier.clone(),
            mailer: mailer.clone(),
        },
        agent_config.clone(),
        metrics.clone(),
    ));
    let inbound = Arc::new(InboundPipeline::new(
        scanner.clone(),
        verifier.clone(),
        runner.clone(),
        store_arc.clone(),
        store_arc.clone(),
        store_arc.clone(),
        metrics.clone(),
        agent_config.clone(),
    ));

    let jwks = ClerkJwksVerifier::new(config.clerk_jwks_url.clone(), config.clerk_issuer.clone())
        .with_jwt_key(
            config
                .clerk_jwt_key
                .as_ref()
                .map(|k| k.expose().to_string()),
        );
    let clerk_users = ClerkUserClient::new(config.clerk_secret_key.clone());
    let mcp_auth = Arc::new(McpAuthenticator::new(store_arc));

    let addr = SocketAddr::from(([0, 0, 0, 0], config.port));
    let state = AppState {
        config,
        store,
        router,
        scanner,
        verifier,
        intelligence,
        notifications,
        runner,
        inbound,
        tools,
        mcp_auth,
        jwks,
        clerk_users,
        metrics,
        mailer,
        agent_config,
    };

    let listener = TcpListener::bind(addr).await?;
    tracing::info!(%addr, "listening");
    axum::serve(listener, build_router(state))
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    tracing::info!("server stopped cleanly");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
