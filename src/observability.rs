//! Observability: counters, histograms and structured decisions.
//!
//! The original logged to the Worker console with ad-hoc strings. This module
//! gives every pipeline stage a named counter/histogram and a decision log that
//! is safe to inspect in tests — while [`crate::security::redact`] keeps
//! credentials and email bodies out of log lines.

use std::{collections::HashMap, sync::Arc};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Decision {
    pub stage: String,
    pub outcome: String,
    pub reason: String,
    pub mailbox_id: Option<String>,
}

/// Pluggable metrics sink. `record_duration` takes milliseconds.
#[async_trait]
pub trait Metrics: Send + Sync + std::fmt::Debug {
    async fn counter(&self, name: &str, value: u64);
    async fn duration_ms(&self, name: &str, value: u64);
    async fn decision(&self, decision: Decision);
}

#[derive(Debug, Default)]
struct MetricsState {
    counters: HashMap<String, u64>,
    durations: HashMap<String, Vec<u64>>,
    decisions: Vec<Decision>,
}

#[derive(Debug, Clone, Default)]
pub struct InMemoryMetrics {
    state: Arc<RwLock<MetricsState>>,
}

impl InMemoryMetrics {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn counter_value(&self, name: &str) -> u64 {
        *self.state.read().await.counters.get(name).unwrap_or(&0)
    }

    pub async fn decisions(&self) -> Vec<Decision> {
        self.state.read().await.decisions.clone()
    }

    pub async fn average_ms(&self, name: &str) -> f64 {
        let state = self.state.read().await;
        let samples = state.durations.get(name).cloned().unwrap_or_default();
        if samples.is_empty() {
            0.0
        } else {
            samples.iter().sum::<u64>() as f64 / samples.len() as f64
        }
    }
}

#[async_trait]
impl Metrics for InMemoryMetrics {
    async fn counter(&self, name: &str, value: u64) {
        *self
            .state
            .write()
            .await
            .counters
            .entry(name.to_string())
            .or_default() += value;
    }

    async fn duration_ms(&self, name: &str, value: u64) {
        self.state
            .write()
            .await
            .durations
            .entry(name.to_string())
            .or_default()
            .push(value);
    }

    async fn decision(&self, decision: Decision) {
        let mut state = self.state.write().await;
        // Keep the decision log bounded.
        if state.decisions.len() >= 500 {
            state.decisions.remove(0);
        }
        state.decisions.push(decision);
    }
}

#[async_trait]
impl Metrics for () {
    async fn counter(&self, _name: &str, _value: u64) {}
    async fn duration_ms(&self, _name: &str, _value: u64) {}
    async fn decision(&self, _decision: Decision) {}
}
