//! AI draft verification with deterministic pre-cleaning and audit receipts.

use std::sync::{Arc, LazyLock};

use regex::Regex;
use sha2::{Digest, Sha256};

use crate::{
    config::AgentConfig,
    llm::{CompletionRequest, Message, RoleRouter},
    observability::{Decision, Metrics},
};

use super::text::{split_quoted_block, strip_html_to_text, text_to_html};

/// Standalone lines that are unambiguously agent commentary, not email prose.
/// Removing these locally avoids a model round-trip on the common failure mode
/// the original verifier was built for.
/// Matches actual HTML tags rather than arbitrary `<https://...>` URLs or
/// generic type names like `List<String>`.
static HTMLISH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)</?(?:div|p|br|span|a|b|i|u|em|strong|ul|ol|li|blockquote|table|tr|td|th|h[1-6]|pre|code|html|body|head|style|script)\b[^>]*>").unwrap()
});

static ARTIFACT_LINES: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    [
        r"(?i)^\s*\[auto-triggered\].*$",
        r"(?i)^\s*Draft (?:saved|created)\.?\s*$",
        r"(?i)^\s*Drafted via (?:draft_reply|draft_email|update_draft)\b.*$",
        r"(?i)^\s*The operator can review and send from the UI\.?\s*$",
        r"(?i)^\s*I'?ve drafted (?:a reply|an email)(?: for you(?: to review)?)?\.?\s*$",
        r"(?i)^\s*Called (?:get_email|get_thread|list_emails|search_emails|draft_reply|draft_email|send_reply|send_email|update_draft|mark_email_read|move_email)\b.*$",
    ]
    .iter()
    .map(|p| Regex::new(p).expect("static regex"))
    .collect()
});

const VERIFIER_PROMPT: &str = "You are a proofreader for outgoing business emails. You will receive the text of an email draft composed by an AI assistant on behalf of a human.\nThis is a REAL email to a REAL person. URLs, links, questions, pricing, technical details and sign-offs are intentional and MUST be preserved exactly.\nRemove ONLY lines that are the assistant's own commentary about the drafting process (for example 'Draft saved.', 'Drafted via draft_reply to email ...', '[Auto-triggered]').\nIf there are no artifacts, return the text EXACTLY as-is, character for character. When in doubt, KEEP the content. Return ONLY the email text, with no wrapper or explanation.";

#[derive(Debug, Default, Clone)]
pub struct VerifyOptions {
    pub timeout_ms: Option<u64>,
    pub fallback_to_original_on_failure: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationResult {
    pub body: String,
    pub verified: bool,
    pub input_hash: String,
    pub output_hash: String,
    pub signals: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct DraftVerifier {
    router: Arc<RoleRouter>,
    config: AgentConfig,
    metrics: Arc<dyn Metrics>,
}

impl DraftVerifier {
    pub fn new(router: Arc<RoleRouter>, config: AgentConfig, metrics: Arc<dyn Metrics>) -> Self {
        Self {
            router,
            config,
            metrics,
        }
    }

    pub async fn verify(&self, body: &str, options: VerifyOptions) -> VerificationResult {
        let input_hash = short_hash(body);
        if body.trim().is_empty() {
            return VerificationResult {
                body: body.to_string(),
                verified: true,
                input_hash: input_hash.clone(),
                output_hash: input_hash,
                signals: vec![],
            };
        }

        let is_html = HTMLISH.is_match(body);
        let (reply_html, quoted) = if is_html {
            split_quoted_block(body)
        } else {
            (body.to_string(), String::new())
        };
        let reply_text = if is_html {
            strip_html_to_text(&reply_html)
        } else {
            reply_html.clone()
        };

        // Deterministic pass runs even on short drafts so standalone artifacts
        // like "Draft saved." are removed rather than skipped as `too_short`.
        if let Some(cleaned) = remove_artifact_lines(&reply_text) {
            let trimmed_cleaned = cleaned.trim();
            if trimmed_cleaned.is_empty() {
                let final_body = rebuild("", is_html, &quoted);
                self.record("cleaned_locally", "draft contained only artifacts")
                    .await;
                return VerificationResult {
                    body: final_body.clone(),
                    verified: true,
                    input_hash,
                    output_hash: short_hash(&final_body),
                    signals: vec!["local_artifact_removed".into()],
                };
            }
            if exceeds_deletion_limit(
                reply_text.trim(),
                trimmed_cleaned,
                self.config.max_deletion_ratio,
            ) {
                self.record("kept_original", "local artifact removal exceeded limit")
                    .await;
                return VerificationResult {
                    body: body.to_string(),
                    verified: true,
                    input_hash: input_hash.clone(),
                    output_hash: input_hash,
                    signals: vec![format!(
                        "over_deletion_guard:{}%",
                        self.config.max_deletion_ratio
                    )],
                };
            }
            let final_body = rebuild(&cleaned, is_html, &quoted);
            let result = VerificationResult {
                body: final_body.clone(),
                verified: true,
                input_hash,
                output_hash: short_hash(&final_body),
                signals: vec!["local_artifact_removed".into()],
            };
            self.record("cleaned_locally", "local artifact removal")
                .await;
            return result;
        }

        if reply_text.trim().chars().count() < self.config.min_verify_chars {
            return VerificationResult {
                body: body.to_string(),
                verified: true,
                input_hash: input_hash.clone(),
                output_hash: input_hash,
                signals: vec!["too_short".into()],
            };
        }

        let timeout = std::time::Duration::from_millis(
            options
                .timeout_ms
                .unwrap_or(self.config.verification_timeout_ms),
        );
        let request = CompletionRequest::new(vec![Message::user(reply_text.clone())])
            .with_system(VERIFIER_PROMPT);
        let mut request = request;
        request.temperature = Some(0.0);
        request.max_tokens = Some(4096);

        let outcome = self
            .router
            .complete_with_timeout(crate::config::LlmRole::Verifier, request, timeout)
            .await;

        match outcome {
            Ok(routed) => {
                let cleaned = routed.completion.text.trim().to_string();
                if cleaned.is_empty() {
                    return self
                        .failure(
                            body,
                            input_hash,
                            "empty_model_output",
                            options.fallback_to_original_on_failure,
                        )
                        .await;
                }
                if normalize_whitespace(&cleaned) == normalize_whitespace(&reply_text) {
                    self.record("unchanged", "model kept draft as-is").await;
                    return VerificationResult {
                        body: body.to_string(),
                        verified: true,
                        input_hash: input_hash.clone(),
                        output_hash: input_hash,
                        signals: vec!["model_unchanged".into()],
                    };
                }
                let ratio = self.config.max_deletion_ratio;
                if exceeds_deletion_limit(reply_text.trim(), &cleaned, ratio) {
                    self.record("kept_original", "model removed too much content")
                        .await;
                    return VerificationResult {
                        body: body.to_string(),
                        verified: true,
                        input_hash: input_hash.clone(),
                        output_hash: input_hash,
                        signals: vec![format!("over_deletion_guard:{ratio}%")],
                    };
                }
                let final_body = rebuild(&cleaned, is_html, &quoted);
                let result = VerificationResult {
                    body: final_body.clone(),
                    verified: true,
                    input_hash,
                    output_hash: short_hash(&final_body),
                    signals: vec!["model_cleaned".into()],
                };
                self.record("cleaned_by_model", "model removed artifacts")
                    .await;
                result
            }
            Err(crate::error::Error::Timeout(_)) => {
                self.failure(
                    body,
                    input_hash,
                    "timeout",
                    options.fallback_to_original_on_failure,
                )
                .await
            }
            Err(err) => {
                self.failure(
                    body,
                    input_hash,
                    &format!("model_error:{}", crate::security::redact(&err.to_string())),
                    options.fallback_to_original_on_failure,
                )
                .await
            }
        }
    }

    async fn failure(
        &self,
        body: &str,
        input_hash: String,
        reason: &str,
        fallback: bool,
    ) -> VerificationResult {
        self.record("failed", reason).await;
        VerificationResult {
            body: if fallback {
                body.to_string()
            } else {
                String::new()
            },
            verified: false,
            input_hash: input_hash.clone(),
            output_hash: if fallback { input_hash } else { short_hash("") },
            signals: vec![reason.to_string()],
        }
    }

    async fn record(&self, outcome: &str, reason: &str) {
        self.metrics.counter("verification.run", 1).await;
        self.metrics
            .decision(Decision {
                stage: "verification".into(),
                outcome: outcome.to_string(),
                reason: reason.to_string(),
                mailbox_id: None,
            })
            .await;
    }
}

fn remove_artifact_lines(text: &str) -> Option<String> {
    let mut removed = false;
    let mut kept = Vec::new();
    for line in text.lines() {
        if ARTIFACT_LINES.iter().any(|p| p.is_match(line)) {
            removed = true;
        } else {
            kept.push(line);
        }
    }
    if removed {
        Some(kept.join("\n"))
    } else {
        None
    }
}

fn rebuild(cleaned: &str, is_html: bool, quoted: &str) -> String {
    if is_html {
        format!("{}{}", text_to_html(cleaned), quoted)
    } else if quoted.is_empty() {
        cleaned.to_string()
    } else {
        format!("{cleaned}\n\n{quoted}")
    }
}

/// True when removing content deleted more than `max_deletion_ratio` percent
/// of the original character count (using overflow-safe `usize` arithmetic).
fn exceeds_deletion_limit(original: &str, cleaned: &str, max_deletion_ratio: u32) -> bool {
    let orig_len = original.chars().count() as u128;
    let clean_len = cleaned.chars().count() as u128;
    let min_keep_pct = u128::from(100u32.saturating_sub(max_deletion_ratio.min(100)));
    clean_len.saturating_mul(100) < orig_len.saturating_mul(min_keep_pct)
}

fn normalize_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn short_hash(s: &str) -> String {
    let digest = Sha256::digest(s.as_bytes());
    digest.iter().take(8).map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        llm::RouterBuilder,
        llm::{Completion, MockTransport},
        observability::InMemoryMetrics,
        secrets::SecretString,
        storage::InMemoryStore,
    };

    fn verifier() -> (DraftVerifier, Arc<MockTransport>) {
        let store = Arc::new(InMemoryStore::with_default_config(SecretString::new("k")));
        let transport = Arc::new(MockTransport::new());
        let router = Arc::new(RouterBuilder::new(store, transport.clone()).build());
        let metrics = Arc::new(InMemoryMetrics::new());
        (
            DraftVerifier::new(router, AgentConfig::default(), metrics),
            transport,
        )
    }

    #[test]
    fn removes_obvious_artifacts_without_a_model_call() {
        let cleaned = remove_artifact_lines("Thanks for the update.\nDraft saved.\nSee you soon.");
        assert_eq!(
            cleaned.as_deref(),
            Some("Thanks for the update.\nSee you soon.")
        );
        assert!(remove_artifact_lines("This pricing is great and the docs are useful.").is_none());
    }

    #[tokio::test]
    async fn keeps_original_when_model_returns_same_text() {
        let (verifier, transport) = verifier();
        let body = "Thanks for the update. I will review the document and send feedback tomorrow.";
        transport
            .push(Completion {
                text: body.to_string(),
                ..Default::default()
            })
            .await;
        let result = verifier.verify(body, VerifyOptions::default()).await;
        assert_eq!(result.body, body);
        assert!(result.verified);
        assert!(result.signals.contains(&"model_unchanged".to_string()));
    }

    #[tokio::test]
    async fn fails_open_for_drafts_and_closed_for_sends() {
        let (verifier, _) = verifier();
        let body = "A sufficiently long business email body that should be preserved on failure.";
        let draft = verifier
            .verify(
                body,
                VerifyOptions {
                    fallback_to_original_on_failure: true,
                    ..Default::default()
                },
            )
            .await;
        assert_eq!(draft.body, body);
        assert!(!draft.verified);
        let send = verifier.verify(body, VerifyOptions::default()).await;
        assert!(send.body.is_empty());
        assert!(!send.verified);
    }

    #[tokio::test]
    async fn preserves_quoted_block() {
        let (verifier, transport) = verifier();
        transport
            .push(Completion {
                text: "Thanks, that works for me. Let us schedule a call next week.".into(),
                ..Default::default()
            })
            .await;
        let body = "<div>Thanks, that works for me. I will confirm by email.</div><br><blockquote><div>Original message</div></blockquote>";
        let result = verifier.verify(body, VerifyOptions::default()).await;
        assert!(result.body.contains("blockquote"));
        assert!(result.body.contains("Original message"));
        assert!(result.body.contains("schedule a call"));
    }

    #[test]
    fn artifact_regex_preserves_normal_prose_and_url_angle_brackets() {
        assert!(remove_artifact_lines("Called John to confirm our meeting tomorrow.").is_none());
        assert!(
            remove_artifact_lines("I've drafted a reply for your review with final terms.")
                .is_none()
        );
        assert!(!HTMLISH.is_match("See <https://example.com> or List<String>."));
        assert!(HTMLISH.is_match("<div>hello</div>"));
        // 20% max deletion rejects removing 50%.
        assert!(exceeds_deletion_limit("0123456789", "01234", 20));
        assert!(!exceeds_deletion_limit("0123456789", "012345678", 20));
    }

    #[tokio::test]
    async fn removes_short_standalone_artifact() {
        let (verifier, _) = verifier();
        let res = verifier
            .verify("Draft saved.", VerifyOptions::default())
            .await;
        assert!(res.verified);
        assert!(res.body.trim().is_empty());
    }
}
