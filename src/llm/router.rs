//! Config cache, circuit breakers and the role-based fallback router.

use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use tokio::sync::RwLock;

use crate::{
    config::{AgentConfig, LlmConfig, LlmRole},
    error::{AttemptFailure, Error, Result, RetryClass},
    observability::{Decision, Metrics},
    storage::SettingsStore,
};

use super::{
    client::ModelTransport,
    types::{CompletionRequest, RoutedCompletion},
};

/// TTL cache with explicit invalidation. `LlmConfig.version` is carried in the
/// cache entry so an admin reload can observe which config served a request.
#[derive(Debug)]
pub struct ConfigCache {
    store: Arc<dyn SettingsStore>,
    ttl: Duration,
    cached: Arc<RwLock<Option<(LlmConfig, Instant)>>>,
}

impl ConfigCache {
    pub fn new(store: Arc<dyn SettingsStore>, ttl: Duration) -> Self {
        Self {
            store,
            ttl,
            cached: Arc::new(RwLock::new(None)),
        }
    }

    pub async fn get(&self) -> Result<LlmConfig> {
        if let Some((config, loaded_at)) = self.cached.read().await.as_ref() {
            if loaded_at.elapsed() < self.ttl {
                return Ok(config.clone());
            }
        }
        let config = self.store.llm_config().await?;
        *self.cached.write().await = Some((config.clone(), Instant::now()));
        Ok(config)
    }

    pub async fn invalidate(&self) {
        *self.cached.write().await = None;
    }

    /// Write directly through the store and drop the cached entry.
    pub async fn set(&self, config: &LlmConfig) -> Result<()> {
        self.store.set_llm_config(config).await?;
        self.invalidate().await;
        Ok(())
    }

    pub async fn cached_version(&self) -> Option<u64> {
        self.cached.read().await.as_ref().map(|(c, _)| c.version)
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct BreakerState {
    consecutive_failures: u32,
    open_until: Option<Instant>,
}

/// Per-(provider, model) circuit breaker. After `threshold` consecutive
/// failures a target is skipped for `cooldown`, then a single probe is allowed.
#[derive(Debug)]
pub struct BreakerRegistry {
    states: Arc<RwLock<HashMap<String, BreakerState>>>,
    threshold: u32,
    cooldown: Duration,
}

impl Default for BreakerRegistry {
    fn default() -> Self {
        Self::new(3, Duration::from_secs(30))
    }
}

impl BreakerRegistry {
    pub fn new(threshold: u32, cooldown: Duration) -> Self {
        Self {
            states: Arc::new(RwLock::new(HashMap::new())),
            threshold,
            cooldown,
        }
    }

    pub async fn is_available(&self, key: &str) -> bool {
        let mut states = self.states.write().await;
        let state = states.entry(key.to_string()).or_default();
        match state.open_until {
            Some(until) if Instant::now() < until => false,
            Some(_) => {
                // Half-open: allow one probe.
                state.open_until = None;
                true
            }
            None => true,
        }
    }

    pub async fn record_failure(&self, key: &str) {
        let mut states = self.states.write().await;
        let state = states.entry(key.to_string()).or_default();
        state.consecutive_failures += 1;
        if state.consecutive_failures >= self.threshold {
            state.open_until = Some(Instant::now() + self.cooldown);
        }
    }

    pub async fn record_success(&self, key: &str) {
        self.states.write().await.remove(key);
    }

    pub async fn is_open(&self, key: &str) -> bool {
        self.states
            .read()
            .await
            .get(key)
            .and_then(|s| s.open_until)
            .is_some_and(|until| Instant::now() < until)
    }
}

#[derive(Debug)]
pub struct RoleRouter {
    cache: Arc<ConfigCache>,
    transport: Arc<dyn ModelTransport>,
    breakers: Arc<BreakerRegistry>,
    metrics: Arc<dyn Metrics>,
    config: AgentConfig,
}

impl RoleRouter {
    pub fn new(
        cache: Arc<ConfigCache>,
        transport: Arc<dyn ModelTransport>,
        breakers: Arc<BreakerRegistry>,
        metrics: Arc<dyn Metrics>,
        config: AgentConfig,
    ) -> Self {
        Self {
            cache,
            transport,
            breakers,
            metrics,
            config,
        }
    }

    pub fn cache(&self) -> &ConfigCache {
        &self.cache
    }

    /// Resolve a model for `role`, try every configured target in order and
    /// return the first usable completion with a full report of earlier tries.
    pub async fn complete(
        &self,
        role: LlmRole,
        mut request: CompletionRequest,
    ) -> Result<RoutedCompletion> {
        let config = self.cache.get().await?;
        let targets = config.targets_for(role);
        if targets.is_empty() {
            return Err(Error::config(format!(
                "no targets configured for role {role}"
            )));
        }

        let mut attempts = Vec::new();
        let total = targets.len();

        for (index, target) in targets.into_iter().enumerate() {
            let key = format!("{}::{}", target.provider_id, target.model);
            let provider = config.provider(&target.provider_id);
            let Some(provider) = provider else {
                attempts.push(AttemptFailure {
                    provider_id: target.provider_id.clone(),
                    model: target.model.clone(),
                    class: RetryClass::Permanent,
                    status: None,
                    message: "provider is not configured".into(),
                    skipped: false,
                });
                continue;
            };

            if !self.breakers.is_available(&key).await {
                attempts.push(AttemptFailure {
                    provider_id: target.provider_id.clone(),
                    model: target.model.clone(),
                    class: RetryClass::Transient,
                    status: None,
                    message: "circuit breaker is open".into(),
                    skipped: true,
                });
                continue;
            }

            let api_key = if provider.kind == crate::config::ProviderKind::Builtin {
                None
            } else {
                match provider.api_key.as_ref() {
                    Some(material) => match material.resolve(&config.encryption_key) {
                        Ok(key) => Some(key),
                        Err(err) => {
                            attempts.push(AttemptFailure {
                                provider_id: target.provider_id.clone(),
                                model: target.model.clone(),
                                class: RetryClass::Permanent,
                                status: None,
                                message: err.to_string(),
                                skipped: false,
                            });
                            continue;
                        }
                    },
                    None => {
                        attempts.push(AttemptFailure {
                            provider_id: target.provider_id.clone(),
                            model: target.model.clone(),
                            class: RetryClass::Permanent,
                            status: None,
                            message: "no API key configured".into(),
                            skipped: false,
                        });
                        continue;
                    }
                }
            };

            request.model = target.model.clone();
            let timeout_duration = Duration::from_millis(self.config.model_timeout_ms);
            let started = Instant::now();
            let outcome = tokio::time::timeout(
                timeout_duration,
                self.transport
                    .complete(provider, api_key.as_ref(), &request),
            )
            .await;

            let elapsed_ms = started.elapsed().as_millis() as u64;
            self.metrics.counter("llm.attempt", 1).await;
            self.metrics.duration_ms("llm.attempt.ms", elapsed_ms).await;

            match outcome {
                Ok(Ok(completion)) => {
                    self.breakers.record_success(&key).await;
                    self.metrics.counter("llm.success", 1).await;
                    if index > 0 {
                        self.metrics.counter("llm.fallback", 1).await;
                        self.metrics
                            .decision(Decision {
                                stage: "llm.fallback".into(),
                                outcome: "succeeded".into(),
                                reason: format!(
                                    "target #{index} after {} failed attempts",
                                    attempts.len()
                                ),
                                mailbox_id: None,
                            })
                            .await;
                    }
                    return Ok(RoutedCompletion {
                        completion,
                        provider_id: target.provider_id.clone(),
                        model: target.model.clone(),
                        attempts,
                    });
                }
                Ok(Err(err)) => {
                    let (class, message, status) = match err {
                        Error::Provider {
                            class,
                            message,
                            status,
                            ..
                        } => (class, message, status),
                        other => (
                            RetryClass::Permanent,
                            crate::security::redact(&other.to_string()),
                            None,
                        ),
                    };
                    if class.is_retryable() {
                        self.breakers.record_failure(&key).await;
                    }
                    attempts.push(AttemptFailure {
                        provider_id: target.provider_id.clone(),
                        model: target.model.clone(),
                        class,
                        status,
                        message,
                        skipped: false,
                    });
                }
                Err(_) => {
                    self.breakers.record_failure(&key).await;
                    attempts.push(AttemptFailure {
                        provider_id: target.provider_id.clone(),
                        model: target.model.clone(),
                        class: RetryClass::Transient,
                        status: None,
                        message: format!("timeout after {}ms", self.config.model_timeout_ms),
                        skipped: false,
                    });
                }
            }

            // Jittered exponential backoff before the next target. Rate limits
            // get a longer initial delay. We never sleep after the last target.
            if index + 1 < total {
                let base = if attempts
                    .last()
                    .is_some_and(|a| a.class == RetryClass::RateLimited)
                {
                    100
                } else {
                    25
                };
                let exp = 1u64 << index.min(4);
                let jitter = rand::random::<u64>() % 25;
                let delay = Duration::from_millis(base * exp + jitter);
                tokio::time::sleep(delay).await;
            }
        }

        self.metrics.counter("llm.all_failed", 1).await;
        self.metrics
            .decision(Decision {
                stage: "llm".into(),
                outcome: "all_targets_failed".into(),
                reason: format!("{} attempts for role {role}", attempts.len()),
                mailbox_id: None,
            })
            .await;
        Err(Error::AllModelsFailed {
            role: role.to_string(),
            attempts,
        })
    }
}

/// Convenience builder for the common case (store + transport, default
/// metrics, breaker and budgets). Tests and the demo can override each part.
pub struct RouterBuilder {
    store: Arc<dyn SettingsStore>,
    transport: Arc<dyn ModelTransport>,
    metrics: Arc<dyn Metrics>,
    config: AgentConfig,
    breakers: Arc<BreakerRegistry>,
}

impl RouterBuilder {
    pub fn new<S, T>(store: Arc<S>, transport: Arc<T>) -> Self
    where
        S: SettingsStore + 'static,
        T: ModelTransport + 'static,
    {
        Self {
            store,
            transport,
            metrics: Arc::new(()),
            config: AgentConfig::default(),
            breakers: Arc::new(BreakerRegistry::default()),
        }
    }

    pub fn metrics(mut self, metrics: Arc<dyn Metrics>) -> Self {
        self.metrics = metrics;
        self
    }

    pub fn config(mut self, config: AgentConfig) -> Self {
        self.config = config;
        self
    }

    pub fn build(self) -> RoleRouter {
        let cache = Arc::new(ConfigCache::new(self.store, Duration::from_secs(5)));
        RoleRouter::new(
            cache,
            self.transport,
            self.breakers,
            self.metrics,
            self.config,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::{builtin_models, LlmProvider, ProviderKind, RoleTarget, BUILTIN_PROVIDER_ID},
        llm::{
            client::MockTransport,
            types::{Completion, Message},
        },
        observability::InMemoryMetrics,
        secrets::SecretString,
        storage::InMemoryStore,
    };

    fn setup() -> (
        Arc<RoleRouter>,
        Arc<MockTransport>,
        Arc<InMemoryMetrics>,
        Arc<InMemoryStore>,
    ) {
        let store = Arc::new(InMemoryStore::with_default_config(SecretString::new("key")));
        let cache = Arc::new(ConfigCache::new(store.clone(), Duration::from_secs(300)));
        let transport = Arc::new(MockTransport::new());
        let metrics = Arc::new(InMemoryMetrics::new());
        let router = Arc::new(RoleRouter::new(
            cache,
            transport.clone(),
            Arc::new(BreakerRegistry::default()),
            metrics.clone(),
            AgentConfig::default(),
        ));
        (router, transport, metrics, store)
    }

    #[tokio::test]
    async fn falls_back_after_a_transient_failure() {
        let (router, transport, metrics, store) = setup();
        // Add a real second target: the default config only has the built-in
        // primary, with the built-in fallback deduplicated away.
        let mut config = store.llm_config().await.unwrap();
        config.add_provider(LlmProvider {
            id: "p2".into(),
            name: "secondary".into(),
            kind: ProviderKind::OpenAiCompatible,
            base_url: String::new(),
            api_key: Some(crate::secrets::ApiKeyMaterial::plaintext("k")),
            models: vec!["m2".into()],
        });
        config
            .fallbacks
            .insert(LlmRole::Chat, vec![RoleTarget::new("p2", "m2")]);
        store.set_llm_config(&config).await.unwrap();
        router.cache().invalidate().await;

        transport
            .push_error(Error::Provider {
                provider: BUILTIN_PROVIDER_ID.into(),
                model: builtin_models::CHAT.into(),
                message: "503".into(),
                class: RetryClass::Transient,
                status: Some(503),
            })
            .await;
        transport
            .push(Completion {
                text: "fallback answer".into(),
                ..Default::default()
            })
            .await;

        let request = CompletionRequest::new(vec![Message::user("hi")]);
        let result = router.complete(LlmRole::Chat, request).await.unwrap();
        assert_eq!(result.completion.text, "fallback answer");
        assert_eq!(result.provider_id, "p2");
        assert_eq!(result.attempts.len(), 1);
        assert_eq!(transport.call_count().await, 2);
        assert_eq!(metrics.counter_value("llm.fallback").await, 1);
    }

    #[tokio::test]
    async fn reports_all_failures_with_attempt_details() {
        let (router, transport, _, _) = setup();
        transport
            .push_error(Error::Provider {
                provider: BUILTIN_PROVIDER_ID.into(),
                model: builtin_models::CHAT.into(),
                message: "bad key".into(),
                class: RetryClass::Permanent,
                status: Some(401),
            })
            .await;
        let err = router
            .complete(
                LlmRole::Chat,
                CompletionRequest::new(vec![Message::user("hi")]),
            )
            .await
            .unwrap_err();
        match err {
            Error::AllModelsFailed { attempts, .. } => {
                assert_eq!(attempts.len(), 1);
                assert_eq!(attempts[0].class, RetryClass::Permanent);
            }
            other => panic!("unexpected error: {other}"),
        }
    }

    #[tokio::test]
    async fn circuit_breaker_skips_a_repeatedly_failing_target() {
        let store = Arc::new(InMemoryStore::with_default_config(SecretString::new("key")));
        let mut config = store.llm_config().await.unwrap();
        let provider = LlmProvider {
            id: "p1".into(),
            name: "p1".into(),
            kind: ProviderKind::OpenAiCompatible,
            base_url: String::new(),
            api_key: Some(crate::secrets::ApiKeyMaterial::plaintext("k")),
            models: vec!["m1".into()],
        };
        config.add_provider(provider);
        config
            .routing
            .insert(LlmRole::Chat, RoleTarget::new("p1", "m1"));
        config.fallbacks.insert(LlmRole::Chat, vec![]);
        config.fallback_to_builtin = false;
        store.set_llm_config(&config).await.unwrap();

        let cache = Arc::new(ConfigCache::new(store, Duration::from_secs(300)));
        let transport = Arc::new(MockTransport::new());
        for _ in 0..5 {
            transport
                .push_error(Error::Provider {
                    provider: "p1".into(),
                    model: "m1".into(),
                    message: "down".into(),
                    class: RetryClass::Transient,
                    status: Some(503),
                })
                .await;
        }
        let router = RoleRouter::new(
            cache,
            transport.clone(),
            Arc::new(BreakerRegistry::new(2, Duration::from_secs(30))),
            Arc::new(()),
            AgentConfig::default(),
        );
        for expected_calls in [1, 2, 2] {
            let _ = router
                .complete(
                    LlmRole::Chat,
                    CompletionRequest::new(vec![Message::user("hi")]),
                )
                .await;
            assert_eq!(transport.call_count().await, expected_calls);
        }
    }
}
