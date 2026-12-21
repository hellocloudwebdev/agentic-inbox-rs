# Agentic Inbox Pipeline — Rust rebuild

A portable, security-first Rust reimplementation of the AI pipeline in
`hellocloudwebdev/agentic-inbox` (the `0` in `agentic0inbox` is a stylised
hyphen — the repository is `agentic-inbox`). This crate rebuilds the *pipeline*
rather than the whole email client: model routing, injection scanning, draft
verification, tool calling, permission enforcement, skills, notifications and
inbound automation. Storage, model transport and mail transport are traits, so
nothing here requires Cloudflare Workers, Durable Objects, Neon or Zoho.

## What the original pipeline does

I cloned and read the original repository. Its AI path is:

| Stage | Original implementation |
|---|---|
| Model routing | `workers/lib/llm/run.ts`: four roles (`chat`, `draft`, `verifier`, `scanner`), each with a primary target, up to two fallbacks and a Workers AI fallback; `createFallback` retries on provider failure; config cached for 5 s in a module-level variable. |
| Provider integrations | `registry.ts` / `models.ts` / `crypto.ts` / `safe-url.ts`: OpenAI-compatible, OpenAI responses/chat, Anthropic and Workers AI; AES-GCM-encrypted API keys; HTTPS + private-host string checks. |
| Security | `workers/lib/ai.ts`: regex fast path + model-based prompt-injection scan (fail-closed, 15 s timeout) and a draft verifier that strips quoted text, removes agent artifacts with a model, and guards against >50 % deletion. |
| Agent | `workers/agent/index.ts`: `AIChatAgent` with 18 tools, 5-step cap, bounded chat context; inbound workflow pre-reads the thread, scans for injection, then drafts or auto-replies. |
| Permissions | `email-automation.ts`: five independent send switches, checked inside chat/MCP tool closures. |
| Skills | `agent/skills.ts`, tool `save_skill`/`load_skill`/`read_skill_file`: on-demand procedures treated as untrusted reference text. |
| MCP | `workers/mcp/stateless-server.ts`: bearer API keys (`aib_live_`), SHA-256-hashed in Postgres, mailbox-scoped tools; Clerk OAuth with verified-primary-email allowlisting. |

## What is improved here

1. **Portable architecture.** `SettingsStore`, `MailboxStore`, `ConversationStore`,
   `ModelTransport` and `MailTransport` traits replace direct Durable Object /
   Neon / provider SDK coupling. A bundled `InMemoryStore` and `MockTransport`
   make the entire pipeline runnable offline.
2. **Resilient routing.** The TTL cache supports explicit invalidation and
   carries a config version. Each `(provider, model)` has a circuit breaker
   (trip after 3 failures, 30 s cooldown, half-open probe). Failures are
   classified (`Transient`, `RateLimited`, `Permanent`) — permanent errors are
   never retried. Attempts use per-attempt timeouts and jittered exponential
   backoff, and `RoutedCompletion` reports every failed target.
3. **SSRF-aware provider URLs.** The original only inspected the hostname
   string. `security::url` rejects non-HTTPS URLs, credentials, non-443 ports,
   local suffixes, private/literal IPs *and any DNS answer that resolves to a
   special range*; the HTTP client is configured with `redirect::none()` so
   credentials cannot be redirected after validation.
4. **Secret-safe handling.** `SecretString` prints `[REDACTED]` in `Debug`,
   `Display` and serialization, and zeroizes on drop. `ApiKeyMaterial::Encrypted`
   is wire-compatible with the original AES-GCM format (`base64(iv || ct)`),
   while a `Plaintext` variant is explicitly marked for tests/dev. Encrypted
   ciphertext survives config serialization; plaintext keys serialize as
   `[REDACTED]`.
5. **Layered injection detection.** The subject, sender and body are all
   scanned, so instructions cannot hide in metadata the prompt includes.
   High-confidence keyword patterns block immediately and can never be argued
   down by the email itself. Structural signals (zero-width characters, bidi
   controls, long base64 blobs, chat-template tokens) also block when two are
   present, without spending a model call. Model failures and timeouts fail
   closed and are recorded as audit decisions.
6. **Deterministic verification.** Obvious agent artifacts are removed locally
   before any model call. The model path preserves quoted blocks, keeps the
   original when whitespace-normalised text is unchanged, and applies the
   >50 % deletion guard. Every run produces an input/output hash receipt. The
   verifier is a quality check, not the authorization gate: if the verifier is
   unavailable, drafts and sends keep the explicitly approved body and return a
   warning instead of blocking delivery. Empty bodies are still refused.
7. **One permission boundary.** `PolicyEngine` is the single place where
   capabilities are checked. Chat, MCP and inbound callers have independent
   send rights; tests prove a disabled permission blocks the tool even when a
   model requests the action. Reply permission cannot be turned into new-email
   permission: `send_reply` refuses any recipient other than the original
   sender. An LLM budget slot is reserved once per agent turn. There is no
   application-level hourly/daily send quota (matching upstream); the
   `check_send_rate_limit` trait hook remains for deployments that want one.
8. **Inbound idempotency.** A dedupe guard prevents duplicate auto-replies
   after a retried webhook, and every outcome is emitted as a structured audit
   decision.
9. **Observability.** Counters, latency samples and bounded decision logs are
   exposed through a `Metrics` trait, with redaction applied to error strings
   and log previews. Metrics are recorded inline rather than in detached
   tasks, so a decision cannot be lost when the process shuts down.
10. **Safe text and skill handling.** Tool output is escaped before being
    placed in an HTML mail body, quoted sender/date headers are escaped, every
    log or thread-context truncation respects UTF-8 character boundaries, and
    skills containing credential-shaped content are rejected before storage.
11. **AI email intelligence.** `EmailIntelligence` classifies priority
    (urgent/important/normal/low) and produces a bounded summary, suggested
    action and deadline. Model output is schema-checked, length-bounded and
    sanitized; invalid JSON, unknown priorities, provider errors and timeouts
    fall back to deterministic keyword classification. Chat context trimming is
    turn-atomic, so an assistant reply can never survive without the user
    message that started its turn.
12. **Portable notifications.** `NotificationEngine` queues new-email and
    thread-reply alerts, retries failed deliveries, suppresses ambiguous SMTP
    outcomes to avoid duplicates, and runs daily digests plus unanswered-sent
    follow-up reminders. State lives behind `SettingsStore`, delivery behind
    `NotificationSender`, and the scheduler takes a Unix timestamp, so the
    engine is deterministic and infrastructure-free. Optional AI briefings add
    priority and summary lines to each alert.
13. **MCP authorization policy.** API keys use `aib_live_` bearer tokens,
    SHA-256 hashes at rest, revocation and per-mailbox scopes. OAuth access
    tokens are checked for signature (host-provided), issuer, audience, expiry,
    subject and the `profile` scope; Clerk users must have a verified primary
    email on the allowlist. RFC 9728 protected-resource metadata is included.
    Every tool path funnels through one mailbox-scope check.

## Upstream sync

This rebuild tracks the original repository's AI pipeline. The latest review
covered `main` at `1dc8edf` (47 commits after the initial port) and ported:

- **Verifier outages no longer block email delivery.** Sends use the original
  body with an explicit warning when the verifier model is unavailable, and
  refuse only genuinely empty bodies. A failure to save the Sent copy also
  returns `status: sent` with a "do not resend" warning.
- **AI email briefings and priority classification** (new upstream
  `email-intelligence.ts`), including deterministic fallback classification.
- **Turn-atomic chat context trimming**, so a dropped user message cannot leave
  an orphaned assistant/tool message behind.
- **Removal of application-level hourly/daily send quotas**, matching upstream.
- **`list_mailboxes`, `update_draft` and `delete_email` tools**, including
  in-place draft updates with stable IDs and draft-only enforcement.
- **New-email alerts, daily digests and follow-up reminders**, with idempotent
  queueing, bounded retry, ambiguous-delivery suppression, a quarter-hour
  digest window and configurable UTC offsets.
- **MCP API-key and OAuth authorization**: hashed `aib_live_` keys, revocation,
  Clerk verified-primary-email allowlisting, audience/scope/expiry checks,
  mailbox scopes and protected-resource metadata.
- **`search_emails` pagination** with bounded `limit` and `page`.

The remaining upstream code is infrastructure, not pipeline logic: Cloudflare
Worker/Durable Object wiring, Neon Postgres, Zoho SMTP delivery, the React
settings UI and responsive styling. Those plug in through the traits above
(notably `SettingsStore`, `MailboxStore`, `NotificationSender` and
`AccessTokenVerifier`); the portable decisions they depend on are implemented
here.

## Layout

```
src/
  config.rs          roles, providers, routing, permissions, budgets
  secrets.rs         SecretString, AES-GCM credential compatibility
  error.rs           typed errors + RetryClass
  storage.rs         storage traits + InMemoryStore
  llm/               transports, config cache, circuit breakers, router
  security/          injection scanner, URL policy, redaction
  agent/             context, policy, tools, skills, run loop
  pipeline/          inbound workflow, verifier, intelligence, notifications, text
  mcp.rs             API-key lifecycle, OAuth claims, mailbox authorization
  observability.rs   metrics + decisions
  bin/demo.rs        offline end-to-end demonstration
tests/pipeline.rs    public-API integration tests
```

## Run

```bash
cargo test              # unit + integration tests (132 + 4 currently)
cargo run --bin pipeline-demo
```

The demo prints a routing fallback, a normal email that becomes a draft, an
injection that is blocked without any model call, a permission denial, a
verification receipt, an AI email briefing, a delivered notification, an
authenticated MCP principal and the audit decisions recorded during the run. It
contacts no external services. CI runs formatting, Clippy with warnings denied,
tests and a release build on every push and pull request.

## Deploying on Cloudflare (Containers + Worker + Neon Postgres)

The crate now ships an optional `server` feature (enabled by default) providing the
`agentic-inbox-server` binary backed by:

- **PostgreSQL / Neon (`src/runtime/postgres.rs`)** — reuses upstream's
  `mailboxes`, `mailbox_settings`, and `app_settings` tables (including upstream
  camelCase `llm.config` compatibility) and adds `emails`, `attachments`,
  `inbound_claims`, `agent_messages`, and `llm_rate_events`.
- **SMTP (`src/runtime/smtp.rs`)** — Zoho-compatible STARTTLS (587) / implicit
  TLS (465) implementing both `MailTransport` and `NotificationSender`.
- **Workers AI REST fallback (`src/runtime/workers_ai.rs`)** — routes
  `ProviderKind::Builtin` to Cloudflare Workers AI when
  `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` are set.
- **Auth (`src/runtime/auth.rs`)** — Clerk JWKS JWT verification (RS256/ES256)
  for MCP OAuth and `/api/*` operator sessions, Clerk Backend API verified
  primary-email allowlisting, HMAC-SHA256 webhook verification (±300 s window),
  and constant-time internal cron secret verification.
- **Stateless MCP Streamable HTTP (`src/runtime/mcp_http.rs`)** — `POST /mcp`
  with all 14 upstream MCP tools and RFC 9728 `/.well-known/oauth-protected-resource`.
- **Axum REST API (`src/runtime/http.rs`)** — `/healthz`, `/readyz`,
  `/webhooks/inbound`, `/internal/cron`, and Clerk-protected `/api/*` routes.
- **Cloudflare Worker + Container (`worker/src/index.ts`, `wrangler.jsonc`, `Dockerfile`)**
  — modern Durable Object `this.ctx.container` API (`scheduling_policy: "default"`),
  Email Routing raw RFC 822 forwarder (HMAC-signed), `*/15 * * * *` cron trigger,
  and external blocking of `/internal/*`.

### Deployment runbook (reusing existing Cloudflare variables)

`wrangler.jsonc` targets the existing **`agentic-inbox`** Worker and keeps all
existing `vars`, secrets, `ai` binding (`AI`), and Durable Object migrations
(`v1`–`v4` with stub exports for `MailboxDO` and `EmailAgent` so no legacy
SQLite data is deleted; `v5` adds `AgenticInboxContainer`).

No new Cloudflare secrets are required beyond the existing six:
`DATABASE_URL`, `LLM_ENCRYPTION_KEY`, `CLERK_SECRET_KEY`, `CLERK_JWT_KEY`,
`MCP_RESOURCE_URL`, and `ZOHO_SMTP_PASSWORD`.

- `WEBHOOK_SIGNING_SECRET` and `INTERNAL_SHARED_SECRET` are automatically
  derived as domain-separated HMAC-SHA256 subkeys from `LLM_ENCRYPTION_KEY`
  when omitted (explicit secrets override them).
- `CLERK_ISSUER` and `CLERK_JWKS_URL` are derived from `CLERK_PUBLISHABLE_KEY`,
  and `CLERK_JWT_KEY` is used directly for offline JWT verification when set.
- `EMAIL_ADDRESSES` accepts both JSON arrays (`[]`) and comma-separated lists.

1. Ensure Docker is available (required by `wrangler deploy` to build `./Dockerfile`) and run:

   ```bash
   wrangler deploy
   ```

2. (Optional) Set `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` only if you
   want the Rust container to call Workers AI REST API as a fallback for
   `ProviderKind::Builtin`.
3. Point Cloudflare Email Routing for your domain to the `agentic-inbox` Worker.
4. Note: This binary serves the API, inbound webhook, cron, and MCP endpoints;
   pair it with a React frontend (e.g. from the `backup/ts-react` branch,
   adding its origin to `CORS_ALLOWED_ORIGINS`) if you want a browser UI.

### Pre-cutover checks

Before replacing production traffic, verify against a live environment:

- Docker image builds and starts cleanly on Cloudflare Containers.
- `GET /readyz` returns `200` against your Neon Postgres database.
- Sending a test email through Cloudflare Email Routing stores the message, runs
  `InboundPipeline`, and triggers notification delivery via SMTP.
- Clerk login token works on `/api/mailboxes` and `/mcp` (plus `aib_live_*` key auth).
- Cron `*/15 * * * *` reaches `/internal/cron` and dispatches scheduled digests/retries.

## License

Apache-2.0, matching the original project.
