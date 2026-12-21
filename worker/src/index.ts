import { DurableObject } from "cloudflare:workers";

export interface Env {
  AGENTIC_INBOX: DurableObjectNamespace<AgenticInboxContainer>;
  MAILBOX?: DurableObjectNamespace<MailboxDO>;
  EMAIL_AGENT?: DurableObjectNamespace<EmailAgent>;
  AI?: Ai;
  PORT?: string;
  DATABASE_URL: string;
  LLM_ENCRYPTION_KEY: string;
  WEBHOOK_SIGNING_SECRET?: string;
  INTERNAL_SHARED_SECRET?: string;
  CLERK_ALLOWED_EMAIL: string;
  CLERK_PUBLISHABLE_KEY?: string;
  CLERK_JWT_KEY?: string;
  MCP_RESOURCE_URL?: string;
  CLERK_ISSUER?: string;
  CLERK_JWKS_URL?: string;
  CLERK_SECRET_KEY?: string;
  DOMAINS?: string;
  EMAIL_ADDRESSES?: string | string[];
  ZOHO_SMTP_HOST?: string;
  ZOHO_SMTP_PORT?: string;
  ZOHO_SMTP_USERNAME?: string;
  ZOHO_SMTP_PASSWORD?: string;
  ZOHO_SMTP_FROM_NAME?: string;
  CLOUDFLARE_ACCOUNT_ID?: string;
  CLOUDFLARE_API_TOKEN?: string;
  CORS_ALLOWED_ORIGINS?: string;
  ALLOW_LOOPBACK_PROVIDERS?: string;
}

const CONTAINER_PORT = 8080;
const INACTIVITY_TIMEOUT_MS = 10 * 60 * 1000;
const READY_TIMEOUT_MS = 45_000;
const READY_POLL_MS = 250;
const MAX_INBOUND_BYTES = 10 * 1024 * 1024;
const WEBHOOK_SUBKEY_LABEL = "agentic-inbox:webhook-signing:v1";
const INTERNAL_SUBKEY_LABEL = "agentic-inbox:internal-cron:v1";

const FORWARDED_ENV_KEYS: ReadonlyArray<keyof Env> = [
  "PORT",
  "DATABASE_URL",
  "LLM_ENCRYPTION_KEY",
  "WEBHOOK_SIGNING_SECRET",
  "INTERNAL_SHARED_SECRET",
  "CLERK_ALLOWED_EMAIL",
  "CLERK_PUBLISHABLE_KEY",
  "CLERK_JWT_KEY",
  "MCP_RESOURCE_URL",
  "CLERK_ISSUER",
  "CLERK_JWKS_URL",
  "CLERK_SECRET_KEY",
  "DOMAINS",
  "EMAIL_ADDRESSES",
  "ZOHO_SMTP_HOST",
  "ZOHO_SMTP_PORT",
  "ZOHO_SMTP_USERNAME",
  "ZOHO_SMTP_PASSWORD",
  "ZOHO_SMTP_FROM_NAME",
  "CLOUDFLARE_ACCOUNT_ID",
  "CLOUDFLARE_API_TOKEN",
  "CORS_ALLOWED_ORIGINS",
  "ALLOW_LOOPBACK_PROVIDERS",
];

function buildContainerEnv(env: Env): Record<string, string> {
  const out: Record<string, string> = {};
  for (const key of FORWARDED_ENV_KEYS) {
    const value = env[key];
    if (typeof value === "string" && value.length > 0) {
      out[key] = value;
    } else if (Array.isArray(value)) {
      out[key] = JSON.stringify(value);
    }
  }
  if (!out.PORT) {
    out.PORT = String(CONTAINER_PORT);
  }
  return out;
}

function toHex(bytes: ArrayBuffer): string {
  const view = new Uint8Array(bytes);
  let hex = "";
  for (let i = 0; i < view.length; i++) {
    hex += view[i].toString(16).padStart(2, "0");
  }
  return hex;
}

async function deriveSubkeyHex(masterSecret: string, label: string): Promise<string> {
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey(
    "raw",
    enc.encode(masterSecret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const sig = await crypto.subtle.sign("HMAC", key, enc.encode(label));
  return toHex(sig);
}

async function resolveWebhookSecret(env: Env): Promise<string> {
  if (env.WEBHOOK_SIGNING_SECRET && env.WEBHOOK_SIGNING_SECRET.length > 0) {
    return env.WEBHOOK_SIGNING_SECRET;
  }
  return deriveSubkeyHex(env.LLM_ENCRYPTION_KEY, WEBHOOK_SUBKEY_LABEL);
}

async function resolveInternalSecret(env: Env): Promise<string> {
  if (env.INTERNAL_SHARED_SECRET && env.INTERNAL_SHARED_SECRET.length > 0) {
    return env.INTERNAL_SHARED_SECRET;
  }
  return deriveSubkeyHex(env.LLM_ENCRYPTION_KEY, INTERNAL_SUBKEY_LABEL);
}

async function signWebhook(
  secret: string,
  timestamp: string,
  rawBody: Uint8Array
): Promise<string> {
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey(
    "raw",
    enc.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const prefix = enc.encode(`${timestamp}.`);
  const payload = new Uint8Array(prefix.byteLength + rawBody.byteLength);
  payload.set(prefix, 0);
  payload.set(rawBody, prefix.byteLength);
  const sig = await crypto.subtle.sign("HMAC", key, payload);
  return toHex(sig);
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** Preserved stub Durable Object so migration history v1-v4 stays intact and legacy SQLite data is not deleted. */
export class MailboxDO extends DurableObject<Env> {
  override async fetch(): Promise<Response> {
    return new Response(JSON.stringify({ error: "legacy MailboxDO retired" }), {
      status: 410,
      headers: { "content-type": "application/json" },
    });
  }
}

/** Preserved stub Durable Object so migration history v1-v4 stays intact and legacy SQLite data is not deleted. */
export class EmailAgent extends DurableObject<Env> {
  override async fetch(): Promise<Response> {
    return new Response(JSON.stringify({ error: "legacy EmailAgent retired" }), {
      status: 410,
      headers: { "content-type": "application/json" },
    });
  }
}

export class AgenticInboxContainer extends DurableObject<Env> {
  private readonly container: NonNullable<DurableObjectState["container"]>;
  private bootPromise: Promise<void> | null = null;

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    if (!ctx.container) {
      throw new Error("Container runtime is not enabled on this Durable Object binding");
    }
    this.container = ctx.container;
    if (this.container.running) {
      this.container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS);
    }
  }

  private async ensureRunning(): Promise<void> {
    if (!this.bootPromise) {
      this.bootPromise = this.startAndWait().finally(() => {
        this.bootPromise = null;
      });
    }
    await this.bootPromise;
  }

  private async startAndWait(): Promise<void> {
    if (!this.container.running) {
      this.container.start({
        enableInternet: true,
        env: buildContainerEnv(this.env),
      });
    }
    this.container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS);

    const port = this.container.getTcpPort(CONTAINER_PORT);
    const deadline = Date.now() + READY_TIMEOUT_MS;
    while (Date.now() < deadline) {
      try {
        const res = await port.fetch("http://container/healthz");
        if (res.ok) {
          return;
        }
      } catch {
        // Container is still booting its TCP listener.
      }
      await delay(READY_POLL_MS);
    }
    throw new Error("Agentic Inbox container failed to become ready in time");
  }

  override async fetch(request: Request): Promise<Response> {
    await this.ensureRunning();
    const port = this.container.getTcpPort(CONTAINER_PORT);
    return port.fetch(request);
  }
}

function getSingletonStub(env: Env): DurableObjectStub<AgenticInboxContainer> {
  const id = env.AGENTIC_INBOX.idFromName("primary");
  return env.AGENTIC_INBOX.get(id);
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    if (url.pathname.startsWith("/internal/")) {
      return new Response(JSON.stringify({ error: "forbidden" }), {
        status: 403,
        headers: { "content-type": "application/json" },
      });
    }
    const stub = getSingletonStub(env);
    return stub.fetch(request);
  },

  async email(message: ForwardableEmailMessage, env: Env): Promise<void> {
    // Buffer raw RFC 822 stream once (Cloudflare ReadableStream is single-use).
    const rawBuffer = await new Response(message.raw).arrayBuffer();
    if (rawBuffer.byteLength > MAX_INBOUND_BYTES) {
      message.setReject("Message exceeds maximum supported size (10 MiB)");
      return;
    }
    const rawBytes = new Uint8Array(rawBuffer);
    const timestamp = String(Math.floor(Date.now() / 1000));
    const webhookSecret = await resolveWebhookSecret(env);
    const signature = await signWebhook(webhookSecret, timestamp, rawBytes);

    const stub = getSingletonStub(env);
    const res = await stub.fetch("http://container/webhooks/inbound", {
      method: "POST",
      headers: {
        "content-type": "message/rfc822",
        "x-webhook-timestamp": timestamp,
        "x-webhook-signature": `sha256=${signature}`,
        "x-mailbox-id": message.to,
      },
      body: rawBytes,
    });
    if (!res.ok) {
      const detail = await res.text().catch(() => "");
      throw new Error(`inbound webhook failed (HTTP ${res.status}): ${detail.slice(0, 200)}`);
    }
  },

  async scheduled(_controller: ScheduledController, env: Env, ctx: ExecutionContext): Promise<void> {
    const stub = getSingletonStub(env);
    ctx.waitUntil(
      (async () => {
        const internalSecret = await resolveInternalSecret(env);
        const res = await stub.fetch("http://container/internal/cron", {
          method: "POST",
          headers: {
            authorization: `Bearer ${internalSecret}`,
          },
        });
        if (!res.ok) {
          const detail = await res.text().catch(() => "");
          console.error(`scheduled cron failed (HTTP ${res.status}): ${detail.slice(0, 200)}`);
        }
      })()
    );
  },
} satisfies ExportedHandler<Env>;
