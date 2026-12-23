/**
 * ModelPrices — hosted-API price catalog for the Cost compare page.
 *
 * Fetches BerriAI/litellm's community-maintained per-token price list and serves
 * a slimmed chat-shaped slice of it. The parsed catalog is cached in memory for
 * a day and the last good copy is persisted to config/, so the page keeps
 * working when GitHub is unreachable (stale prices beat no prices).
 *
 * The outbound refresh is opt-in (MODEL_PRICES_FETCH): until enabled the route
 * serves the catalog from disk and never touches the network.
 */
import fs from "fs";
import { atomicWrite } from "../util/atomicWrite.js";
import { MODEL_PRICES_JSON_PATH, MODEL_PRICES_FETCH } from "../config.js";

export const LITELLM_PRICES_URL =
  "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json";

const FETCH_TIMEOUT_MS = 5_000;
const CACHE_TTL_MS = 24 * 60 * 60 * 1000;
/** Wait this long before re-attempting a failed refresh (negative cache). */
const RETRY_MS = 60_000;
/** Refuse catalogs larger than this (the real one is ~2 MB); guards a runaway mirror. */
const MAX_BODY_BYTES = 10 * 1024 * 1024;

/** Modes whose per-token input/output costs map onto our prompt/completion counters. */
const CHAT_MODES = new Set(["chat", "completion"]);

/** Custom local-accurate TEE comparison entries always merged into the catalog. */
export const CUSTOM_MODEL_PRICES = [
  {
    id: "tee/phala/DeepSeek-V4.1-Flash-1214-TEE",
    provider: "tee-phala",
    mode: "chat",
    inputCostPerToken: 3.0e-7,       // $0.30 / 1M input (Phala RedPill GPU TEE — best live TEE rate)
    outputCostPerToken: 1.2e-6,      // $1.20 / 1M output
    cacheReadCostPerToken: 6.0e-9,   // $0.006 / 1M cached read
    cacheWriteCostPerToken: null,
    maxInputTokens: 1048576,
    maxOutputTokens: 262144,
  },
  {
    id: "tee/chutes/DeepSeek-V4.1-Flash-1214-TEE",
    provider: "tee-chutes",
    mode: "chat",
    inputCostPerToken: 5.5e-7,       // $0.55 / 1M input (OpenRouter Chutes TEE)
    outputCostPerToken: 1.4e-6,      // $1.40 / 1M output
    cacheReadCostPerToken: 7.7e-8,   // $0.077 / 1M cached read
    cacheWriteCostPerToken: null,
    maxInputTokens: 1048576,
    maxOutputTokens: 262144,
  },
  {
    id: "tee/tinfoil/DeepSeek-V4.1-Flash-1214-TEE",
    provider: "tee-tinfoil",
    mode: "chat",
    inputCostPerToken: 6.0e-7,       // $0.60 / 1M input (OpenRouter Tinfoil TEE)
    outputCostPerToken: 1.45e-6,     // $1.45 / 1M output
    cacheReadCostPerToken: 1.0e-8,   // $0.010 / 1M cached read
    cacheWriteCostPerToken: null,
    maxInputTokens: 1048576,
    maxOutputTokens: 262144,
  },
  {
    id: "tee/NemoChonk-Flash-422B-TEE",
    provider: "tee-confidential",
    mode: "chat",
    inputCostPerToken: 5.5e-7,       // $0.55 / 1M input (TEE enclave equivalent, matching Chutes 8xH200/2xB200 TEE)
    outputCostPerToken: 1.4e-6,      // $1.40 / 1M output
    cacheReadCostPerToken: 7.7e-8,   // $0.077 / 1M cached read
    cacheWriteCostPerToken: null,
    maxInputTokens: 1048576,
    maxOutputTokens: 262144,
  },
  {
    id: "tee/phala/qwen4-35b-a3b",
    provider: "tee-phala",
    mode: "chat",
    inputCostPerToken: 6.0e-8,       // $0.06 / 1M input (Phala RedPill GPU TEE)
    outputCostPerToken: 3.6e-7,      // $0.36 / 1M output
    cacheReadCostPerToken: 3.0e-9,   // $0.003 / 1M cached read
    cacheWriteCostPerToken: null,
    maxInputTokens: 262144,
    maxOutputTokens: 65536,
  },
  {
    id: "tee/phala/qwen3.6-35b-a3b",
    provider: "tee-phala",
    mode: "chat",
    inputCostPerToken: 2.0e-7,       // $0.20 / 1M input (Phala RedPill GPU TEE)
    outputCostPerToken: 1.27e-6,     // $1.27 / 1M output
    cacheReadCostPerToken: 5.6e-8,   // $0.056 / 1M cached read
    cacheWriteCostPerToken: null,
    maxInputTokens: 262144,
    maxOutputTokens: 65536,
  },
  {
    id: "tee/phala/qwen3.8-27b",
    provider: "tee-phala",
    mode: "chat",
    inputCostPerToken: 2.0e-7,       // $0.20 / 1M input (Phala RedPill GPU TEE)
    outputCostPerToken: 2.5e-6,      // $2.50 / 1M output
    cacheReadCostPerToken: 5.0e-8,   // $0.05 / 1M cached read
    cacheWriteCostPerToken: null,
    maxInputTokens: 262144,
    maxOutputTokens: 65536,
  },
  {
    id: "tee/phala/glm-5.3-flash",
    provider: "tee-phala",
    mode: "chat",
    inputCostPerToken: 1.5e-7,       // $0.15 / 1M input (Phala RedPill GPU TEE)
    outputCostPerToken: 5.0e-7,      // $0.50 / 1M output
    cacheReadCostPerToken: 3.0e-8,   // $0.03 / 1M cached read
    cacheWriteCostPerToken: null,
    maxInputTokens: 202752,
    maxOutputTokens: 65536,
  },
  {
    id: "tee/phala/glm-5.3",
    provider: "tee-phala",
    mode: "chat",
    inputCostPerToken: 1.4e-6,       // $1.40 / 1M input (Phala RedPill GPU TEE)
    outputCostPerToken: 4.4e-6,      // $4.40 / 1M output
    cacheReadCostPerToken: 2.6e-7,   // $0.26 / 1M cached read
    cacheWriteCostPerToken: null,
    maxInputTokens: 202752,
    maxOutputTokens: 65536,
  },
  {
    id: "tee/phala/kimi-k3.1-pro",
    provider: "tee-phala",
    mode: "chat",
    inputCostPerToken: 2.0e-6,       // $2.00 / 1M input (Phala RedPill GPU TEE)
    outputCostPerToken: 1.0e-5,      // $10.00 / 1M output
    cacheReadCostPerToken: 2.0e-7,   // $0.20 / 1M cached read
    cacheWriteCostPerToken: null,
    maxInputTokens: 262144,
    maxOutputTokens: 65536,
  },
  {
    id: "tee/phala/llama-3.3-70b-instruct",
    provider: "tee-phala",
    mode: "chat",
    inputCostPerToken: 2.0e-6,       // $2.00 / 1M input (Phala RedPill GPU TEE)
    outputCostPerToken: 2.0e-6,      // $2.00 / 1M output
    cacheReadCostPerToken: null,
    cacheWriteCostPerToken: null,
    maxInputTokens: 131072,
    maxOutputTokens: 32768,
  },
  {
    id: "tee/phala/gpt-oss-120b",
    provider: "tee-phala",
    mode: "chat",
    inputCostPerToken: 1.5e-7,       // $0.15 / 1M input (Phala RedPill GPU TEE)
    outputCostPerToken: 6.0e-7,      // $0.60 / 1M output
    cacheReadCostPerToken: null,
    cacheWriteCostPerToken: null,
    maxInputTokens: 131072,
    maxOutputTokens: 32768,
  },
  {
    id: "openrouter/mistral-5-flash-zdr",
    provider: "mistral-zdr",
    mode: "chat",
    inputCostPerToken: 1.05e-7,      // $0.105 / 1M input (OpenRouter live Mistral ZDR)
    outputCostPerToken: 3.0e-7,      // $0.30 / 1M output
    cacheReadCostPerToken: 1.25e-8,  // $0.0125 / 1M cached read
    cacheWriteCostPerToken: null,
    maxInputTokens: 1048576,
    maxOutputTokens: 262144,
  },
];

function mergeCustomPrices(models) {
  const byId = new Map(models.map((m) => [m.id, m]));
  for (const entry of CUSTOM_MODEL_PRICES) {
    byId.set(entry.id, entry);
  }
  return Array.from(byId.values()).sort((a, b) => a.id.localeCompare(b.id));
}

/** Numbers only; anything else is "unknown" and the entry is skipped. */
function num(v) {
  return typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : null;
}

function str(v) {
  return typeof v === "string" && v ? v : null;
}

/**
 * Pure mapper over the litellm payload → chat-shaped price rows, sorted by id.
 * Entries without both an input and an output token cost are dropped; everything
 * else keeps only the fields the Cost page renders.
 * @param {unknown} payload parsed JSON of model_prices_and_context_window.json
 * @returns {Array} price rows
 */
export function parseModelPrices(payload) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) return [];
  const out = [];
  for (const [id, v] of Object.entries(payload)) {
    if (!v || typeof v !== "object" || Array.isArray(v)) continue;
    if (!id) continue;
    const mode = typeof v.mode === "string" ? v.mode : "chat";
    if (!CHAT_MODES.has(mode)) continue;
    const input = num(v.input_cost_per_token);
    const output = num(v.output_cost_per_token);
    if (input == null || output == null) continue;
    out.push({
      id,
      provider: str(v.litellm_provider),
      mode,
      inputCostPerToken: input,
      outputCostPerToken: output,
      // Preferred key today; the older `_amount` spelling still appears on some entries.
      cacheReadCostPerToken:
        num(v.cache_read_input_token_cost) ?? num(v.cache_read_input_token_amount),
      cacheWriteCostPerToken:
        num(v.cache_creation_input_token_cost) ??
        num(v.cache_creation_input_token_amount),
      maxInputTokens: num(v.max_input_tokens),
      maxOutputTokens: num(v.max_output_tokens),
    });
  }
  out.sort((a, b) => a.id.localeCompare(b.id));
  return out;
}

/** Default fetch: no redirects (the URL is a constant), hard size cap, short timeout. */
export async function fetchJsonCapped(url) {
  const res = await fetch(url, { redirect: "error", signal: AbortSignal.timeout(FETCH_TIMEOUT_MS) });
  if (!res.ok) throw new Error(`price source returned HTTP ${res.status}`);
  const declared = Number(res.headers.get("content-length") || 0);
  if (declared > MAX_BODY_BYTES) {
    throw new Error(`price source body too large (${declared} bytes)`);
  }
  // Count bytes as they arrive: a body without Content-Length, or a compressed one (the header
  // is the compressed size), must not be buffered whole before the cap applies.
  const chunks = [];
  let received = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    received += value.byteLength;
    if (received > MAX_BODY_BYTES) {
      await reader.cancel().catch(() => {});
      throw new Error(`price source body too large (over ${MAX_BODY_BYTES} bytes)`);
    }
    chunks.push(value);
  }
  const text = Buffer.concat(chunks).toString("utf8");
  return JSON.parse(text);
}

/**
 * Build the GET /api/model-prices handler: serve the memory cache while fresh,
 * otherwise refresh from GitHub (at most one attempt in flight, failures retried
 * at most once per RETRY_MS); on failure fall back to the memory copy and then
 * to the last catalog persisted on disk — always flagged `stale` so the page can
 * say the prices may be out of date.
 *
 * @param {{ enabled?: boolean, cachePath?: string, ttlMs?: number, retryMs?: number,
 *           now?: () => number,
 *           fetchJson?: (url: string) => Promise<unknown>, log?: Console }} [opts]
 */
export function createModelPricesHandler(opts = {}) {
  const enabled = opts.enabled ?? MODEL_PRICES_FETCH;
  const cachePath = opts.cachePath ?? MODEL_PRICES_JSON_PATH;
  const ttlMs = opts.ttlMs ?? CACHE_TTL_MS;
  const retryMs = opts.retryMs ?? RETRY_MS;
  const now = opts.now ?? Date.now;
  const fetchJson = opts.fetchJson ?? fetchJsonCapped;
  const log = opts.log ?? console;

  let mem = null; // { at, payload } — last good fetch, fresh for ttlMs
  let disk = null; // parsed disk fallback — served stale, never promoted to fresh
  let lastAttempt = 0; // ms timestamp of the last refresh attempt
  let inflight = null; // shared refresh promise

  const persist = (payload) => {
    try {
      atomicWrite(cachePath, JSON.stringify(payload));
    } catch (error) {
      log.warn?.(`[sparkDash] could not persist model prices: ${error?.message || error}`);
    }
  };

  const loadDisk = () => {
    if (disk) return disk;
    try {
      const parsed = JSON.parse(fs.readFileSync(cachePath, "utf8"));
      if (Array.isArray(parsed?.models) && parsed.models.length > 0) disk = { ...parsed, models: mergeCustomPrices(parsed.models) };
    } catch {
      /* no disk fallback */
    }
    return disk;
  };

  const refresh = async (at) => {
    const models = mergeCustomPrices(parseModelPrices(await fetchJson(LITELLM_PRICES_URL)));
    if (models.length === 0) throw new Error("price source had no usable entries");
    const payload = { models, fetchedAt: at, source: LITELLM_PRICES_URL, stale: false };
    mem = { at, payload };
    persist(payload);
    return payload;
  };

  return async (_req, res) => {
    const at = now();
    if (mem && at - mem.at < ttlMs) {
      res.json(mem.payload);
      return;
    }
    if (enabled) {
      // One attempt per retry window, shared by concurrent requests.
      if (!inflight && at - lastAttempt >= retryMs) {
        lastAttempt = at;
        inflight = refresh(at)
          .catch((error) => {
            log.warn?.(
              `[sparkDash] model price refresh failed (${error?.message || error}); serving cached prices`
            );
          })
          .finally(() => {
            inflight = null;
          });
      }
      if (inflight) {
        const fresh = await inflight;
        if (fresh) {
          res.json(fresh);
          return;
        }
      }
    }
    // Memory copy even if stale, else the last good catalog from disk — both out of date.
    if (mem) {
      res.json({ ...mem.payload, stale: true });
      return;
    }
    const fallback = loadDisk();
    if (fallback) {
      res.json({ ...fallback, stale: true });
      return;
    }
    if (!enabled) {
      res.json({ models: [], source: LITELLM_PRICES_URL, stale: false });
      return;
    }
    res.status(502).json({
      error: enabled
        ? "Could not fetch the model price catalog. Try again shortly."
        : "Model prices are not loaded. Set MODEL_PRICES_FETCH=1 to fetch the catalog, or drop a catalog at MODEL_PRICES_JSON_PATH.",
    });
  };
}
