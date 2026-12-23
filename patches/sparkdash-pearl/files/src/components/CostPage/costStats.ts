/**
 * Pure logic for the Cost compare page: hosted-model pricing math over the same
 * token rows the Token totals page uses. No React, no I/O.
 *
 * Cost model: computed prefill × input price, cached prefill × cache-read price
 * (the input price when the provider does not report one), generated × output
 * price. All prices are USD per token.
 */
import type { ModelPrice } from "../../api/costTypes";
import type { PearlMiningStatus } from "../../api/pearlClient";
import { tallyOf, type Entry, type Tally } from "../TokensPage/tokenStats";

export const AUTO_BEST_TEE_ID = "auto/best-tee";
export const PREFERRED_FALLBACK_TEE_ID = "tee/phala/DeepSeek-V4.1-Flash-1214-TEE";

/** Counters are never negative or non-finite; anything else is treated as zero. */
function nn(v: unknown): number {
  return typeof v === "number" && Number.isFinite(v) && v > 0 ? v : 0;
}

export interface CostTally {
  /** Computed prefill × input price, plus cached prefill at the cache rate. */
  inputCost: number;
  /** Generated tokens × output price. */
  outputCost: number;
  /** What the cached prefill would have cost at the full input rate, minus the cache rate. */
  cacheSavings: number;
  /** inputCost + outputCost. */
  totalCost: number;
}

export interface LocalModelCostRow {
  localModelId: string;
  matchedPrice: ModelPrice;
  tally: Tally;
  cost: CostTally;
}

export interface PearlRevenueSummary {
  paidPrl: number;
  unpaidPrl: number;
  totalPrl: number;
  price30dUsd: number;
  paidUsd: number;
  unpaidUsd: number;
  totalUsd: number;
  windowRange: string | null;
  priceSource: string;
}

export function emptyCost(): CostTally {
  return { inputCost: 0, outputCost: 0, cacheSavings: 0, totalCost: 0 };
}

/** The per-token price actually charged for cached prefill. */
export function cachedRate(price: Pick<ModelPrice, "inputCostPerToken" | "cacheReadCostPerToken">): number {
  return price.cacheReadCostPerToken != null ? price.cacheReadCostPerToken : price.inputCostPerToken;
}

/** Add one entry's cost to `t`. */
export function addCost(
  t: CostTally,
  e: Pick<Entry, "promptTokens" | "completionTokens" | "cachedTokens">,
  price: ModelPrice
): void {
  const prompt = nn(e.promptTokens);
  const cached = Math.min(nn(e.cachedTokens), prompt);
  const computed = prompt - cached;
  const cachedRate_ = cachedRate(price);
  const uncachedValue = cached * price.inputCostPerToken;
  t.inputCost += computed * price.inputCostPerToken + cached * cachedRate_;
  t.outputCost += nn(e.completionTokens) * price.outputCostPerToken;
  if (cachedRate_ < price.inputCostPerToken) t.cacheSavings += uncachedValue - cached * cachedRate_;
  t.totalCost = t.inputCost + t.outputCost;
}

export function costOf(entries: readonly Pick<Entry, "promptTokens" | "completionTokens" | "cachedTokens">[], price: ModelPrice): CostTally {
  const t = emptyCost();
  for (const e of entries) addCost(t, e, price);
  return t;
}

// ─── Best-TEE per-local-model matching ──────────────────

const NOISE_TOKENS = new Set([
  "tee",
  "zdr",
  "chutes",
  "phala",
  "tinfoil",
  "openrouter",
  "confidential",
  "tensorfold",
  "4spark",
  "3spark",
  "2spark",
  "spark",
  "preview",
  "instruct",
  "chat",
  "fp8",
  "fp4",
  "mxfp4",
  "int8",
  "int4",
  "bf16",
  "gguf",
  "awq",
  "gptq",
  "exl2",
  "mlx",
  "uncensored",
  "latest",
]);

function normalizeModelTokens(raw: string): string[] {
  return raw
    .toLowerCase()
    .replace(/[^a-z0-9.]+/g, " ")
    .trim()
    .split(/\s+/)
    .filter((tok) => tok.length > 0 && !NOISE_TOKENS.has(tok));
}

export function isTeeModel(m: Pick<ModelPrice, "id" | "provider">): boolean {
  const id = m.id.toLowerCase();
  const prov = (m.provider || "").toLowerCase();
  return id.startsWith("tee/") || id.includes(":tee") || prov.includes("tee") || prov.includes("zdr") || id.endsWith("-zdr");
}

function blendedScorePerToken(m: ModelPrice): number {
  const cr = cachedRate(m);
  // Representative local fleet mix: heavily cached prompt + 20% output weight
  return 0.4 * m.inputCostPerToken + 0.4 * cr + 0.2 * m.outputCostPerToken;
}

/**
 * Resolve a local model ID (e.g. "DeepSeek-V4.1-Flash-1214" or "NemoChonk-Flash-422B-A24B-Preview")
 * to the best matching TEE hosted model in `models`.
 * Prefers exact normalized model-family matches, breaking ties by lowest blended TEE rate.
 */
export function resolveBestTeeModel(localModelId: string, models: readonly ModelPrice[]): ModelPrice | null {
  if (!models.length) return null;
  const teeModels = models.filter(isTeeModel);
  const pool = teeModels.length > 0 ? teeModels : models;

  const localNorm = (localModelId || "").toLowerCase();
  const localTokens = normalizeModelTokens(localNorm);
  const localSet = new Set(localTokens);

  let best: ModelPrice | null = null;
  let bestScore = -1;
  let bestRate = Number.POSITIVE_INFINITY;

  for (const m of pool) {
    const candTokens = normalizeModelTokens(m.id);
    let score = 0;

    if (localTokens.length > 0 && candTokens.length > 0) {
      // Exact family anchor (first meaningful token, e.g. "deepseek", "nemochonk", "qwen4", "glm", "kimi", "llama", "mistral")
      if (candTokens[0] === localTokens[0]) score += 20;
      else if (candTokens[0] && localTokens[0] && (candTokens[0].startsWith(localTokens[0]) || localTokens[0].startsWith(candTokens[0]))) {
        score += 12;
      }

      // Token overlap (version numbers, size, flash/pro, date code like 1214)
      for (const ct of candTokens) {
        if (localSet.has(ct)) {
          score += /\d/.test(ct) ? 10 : 6;
        }
      }

      // Bonus for exact canonical slug match after stripping provider/harness noise
      if (candTokens.join("-") === localTokens.join("-")) {
        score += 25;
      }
    }

    // Prefer genuine TEE enclaves over ZDR-only endpoints when scores tie
    const isGenuineTee = m.id.toLowerCase().startsWith("tee/") || (m.provider || "").toLowerCase().includes("tee");
    if (score > 0 && isGenuineTee) score += 2;

    const rate = blendedScorePerToken(m);
    if (score > bestScore || (score === bestScore && rate < bestRate)) {
      bestScore = score;
      bestRate = rate;
      best = m;
    }
  }

  if (bestScore > 0 && best) return best;

  // Fallback when localModelId has no matching TEE family: preferred baseline TEE model, else cheapest TEE
  const preferred = pool.find((m) => m.id === PREFERRED_FALLBACK_TEE_ID);
  if (preferred) return preferred;
  return [...pool].sort((a, b) => blendedScorePerToken(a) - blendedScorePerToken(b))[0] ?? null;
}

export function costOfResolved(
  entries: readonly Entry[],
  models: readonly ModelPrice[],
  overridePrice: ModelPrice | null
): CostTally {
  const t = emptyCost();
  for (const e of entries) {
    const p = overridePrice ?? resolveBestTeeModel(e.modelId, models);
    if (p) addCost(t, e, p);
  }
  return t;
}

export function costBucketsResolved(
  rows: readonly (Entry & { t: string })[],
  keys: readonly string[],
  models: readonly ModelPrice[],
  overridePrice: ModelPrice | null
): { key: string; input: number; output: number }[] {
  const wanted = new Set(keys);
  const byKey = new Map<string, Entry[]>();
  for (const r of rows) {
    if (!wanted.has(r.t)) continue;
    const list = byKey.get(r.t);
    if (list) list.push(r);
    else byKey.set(r.t, [r]);
  }
  return keys.map((key) => {
    const t = costOfResolved(byKey.get(key) ?? [], models, overridePrice);
    return { key, input: t.inputCost, output: t.outputCost };
  });
}

/** Per-local-model cost attribution table rows (sorted by totalCost desc). */
export function costByLocalModel(
  entries: readonly Entry[],
  models: readonly ModelPrice[],
  overridePrice: ModelPrice | null
): LocalModelCostRow[] {
  const grouped = new Map<string, { matchedPrice: ModelPrice; list: Entry[]; cost: CostTally }>();
  for (const e of entries) {
    const localId = e.modelId || "(unknown)";
    const matched = overridePrice ?? resolveBestTeeModel(localId, models);
    if (!matched) continue;
    let rec = grouped.get(localId);
    if (!rec) {
      rec = { matchedPrice: matched, list: [], cost: emptyCost() };
      grouped.set(localId, rec);
    }
    rec.list.push(e);
    addCost(rec.cost, e, rec.matchedPrice);
  }
  return Array.from(grouped.entries())
    .map(([localModelId, v]) => ({ localModelId, matchedPrice: v.matchedPrice, tally: tallyOf(v.list), cost: v.cost }))
    .filter((r) => r.tally.total > 0 || r.cost.totalCost > 0)
    .sort((a, b) => b.cost.totalCost - a.cost.totalCost || b.tally.total - a.tally.total || a.localModelId.localeCompare(b.localModelId));
}

/**
 * Extract Pearl mining revenue so far (paid + unpaid PRL) valued at the 30-day average PRL/USD price.
 */
export function pearlRevenueSummary(status: PearlMiningStatus | null | undefined): PearlRevenueSummary | null {
  if (!status?.account) return null;
  const paidPrl = nn(status.account.paidPrl);
  const unpaidPrl = nn(status.account.owedPrl) + nn(status.account.pendingPrl);
  const totalPrl = paidPrl + unpaidPrl;
  const price30dUsd = nn(status.market?.prlPrice30dAvgUsd) || nn(status.market?.prlPriceUsd);
  if (price30dUsd <= 0) return null;
  return {
    paidPrl,
    unpaidPrl,
    totalPrl,
    price30dUsd,
    paidUsd: paidPrl * price30dUsd,
    unpaidUsd: unpaidPrl * price30dUsd,
    totalUsd: totalPrl * price30dUsd,
    windowRange: status.market?.prlPriceWindowRange ?? null,
    priceSource: status.market?.prlPriceSource || "30d avg",
  };
}

/** Per-bucket { input, output } cost stacks, oldest first — for the page's chart. */
export function costBuckets(
  rows: readonly (Entry & { t: string })[],
  keys: readonly string[],
  price: ModelPrice
): { key: string; input: number; output: number }[] {
  return costBucketsResolved(rows, keys, [price], price);
}

// ─── Formatting ──────────────────────────────────────────

/** "$1,234.56"; small values keep four decimals ("$0.0123"). */
export function fmtMoney(v: number): string {
  const n = Number.isFinite(v) ? v : 0;
  const digits = n !== 0 && Math.abs(n) < 0.01 ? 4 : 2;
  return `$${n.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits })}`;
}

/** Human price line for pickers: "$3.00 / 1M in · $15.00 / 1M out". */
export function priceLabel(p: Pick<ModelPrice, "inputCostPerToken" | "outputCostPerToken">): string {
  const perM = (v: number) => `$${(v * 1_000_000).toLocaleString("en-US", { maximumFractionDigits: 2 })}`;
  return `${perM(p.inputCostPerToken)} / 1M in · ${perM(p.outputCostPerToken)} / 1M out`;
}

// ─── Model picker ────────────────────────────────────────

/** Substring matches on id then provider, case-insensitive, prefix matches first, capped. */
export function filterModels(all: readonly ModelPrice[], query: string, cap = 40): ModelPrice[] {
  const q = query.trim().toLowerCase();
  const scored: { p: ModelPrice; s: number }[] = [];
  for (const p of all) {
    const id = p.id.toLowerCase();
    let s = -1;
    if (!q || id.startsWith(q)) s = 0;
    else if (id.includes(q)) s = 1;
    else if (p.provider && p.provider.toLowerCase().includes(q)) s = 2;
    if (s >= 0) scored.push({ p, s });
  }
  return scored
    .sort((a, b) => a.s - b.s || a.p.id.localeCompare(b.p.id))
    .slice(0, cap)
    .map((x) => x.p);
}

/** Blended USD per 1M tokens across the window; null with no tokens. */
export function blendedPerMillion(totalCost: number, totalTokens: number): number | null {
  return totalTokens > 0 ? (totalCost / totalTokens) * 1_000_000 : null;
}

