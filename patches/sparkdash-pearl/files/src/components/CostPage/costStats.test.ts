import { describe, expect, it } from "vitest";
import {
  blendedPerMillion,
  costBuckets,
  costByLocalModel,
  costOf,
  costOfResolved,
  filterModels,
  fmtMoney,
  pearlRevenueSummary,
  priceLabel,
  resolveBestTeeModel,
} from "./costStats";
import type { ModelPrice } from "../../api/costTypes";
import type { PearlMiningStatus } from "../../api/pearlClient";
import type { TokenHistoryRow } from "../../api/types";

const price = (over: Partial<ModelPrice> = {}): ModelPrice => ({
  id: "test-model",
  provider: "test",
  mode: "chat",
  inputCostPerToken: 2e-6, // $2 / 1M
  outputCostPerToken: 1e-5, // $10 / 1M
  cacheReadCostPerToken: 2e-7, // $0.20 / 1M
  cacheWriteCostPerToken: null,
  maxInputTokens: 128000,
  maxOutputTokens: 4096,
  ...over,
});

const row = (over: Partial<TokenHistoryRow>): TokenHistoryRow => ({
  t: "2026-10-16",
  sparkId: "s1",
  port: 8888,
  modelId: "local-model",
  promptTokens: 0,
  completionTokens: 0,
  cachedTokens: 0,
  ...over,
});

describe("costOf", () => {
  it("prices computed prefill, cached prefill and completions separately", () => {
    const t = costOf([row({ promptTokens: 1_000_000, completionTokens: 100_000, cachedTokens: 400_000 })], price());
    // computed 600k @$2/M = $1.20; cached 400k @$0.20/M = $0.08
    expect(t.inputCost).toBeCloseTo(1.28, 6);
    // generated 100k @$10/M = $1
    expect(t.outputCost).toBeCloseTo(1, 6);
    expect(t.totalCost).toBeCloseTo(2.28, 6);
    // savings: 400k at full rate would be $0.80, cache rate is $0.08
    expect(t.cacheSavings).toBeCloseTo(0.72, 6);
  });

  it("charges the full input rate when no cache price is published", () => {
    const p = price({ cacheReadCostPerToken: null });
    const t = costOf([row({ promptTokens: 1000, cachedTokens: 1000 })], p);
    expect(t.inputCost).toBeCloseTo(1000 * 2e-6, 9);
    expect(t.cacheSavings).toBe(0);
  });

  it("clamps cached above prompt and ignores junk counters", () => {
    const t = costOf([row({ promptTokens: 100, cachedTokens: 500, completionTokens: -5 })], price());
    // cached clamps to 100 and is charged the cache rate; nothing computed
    expect(t.inputCost).toBeCloseTo(100 * 2e-7, 9);
    expect(t.outputCost).toBe(0);
  });
});

describe("costBuckets", () => {
  it("sums per requested key only, oldest first", () => {
    const rows = [
      row({ t: "2026-10-15", promptTokens: 1_000_000 }),
      row({ t: "2026-10-16", completionTokens: 1_000_000 }),
      row({ t: "2026-10-14", promptTokens: 1 }), // outside the window
    ];
    const out = costBuckets(rows, ["2026-10-15", "2026-10-16"], price());
    expect(out).toHaveLength(2);
    expect(out[0]!.input).toBeCloseTo(2, 6);
    expect(out[0]!.output).toBe(0);
    expect(out[1]!.output).toBeCloseTo(10, 6);
    expect(out[1]!.input).toBe(0);
  });
});

describe("formatting", () => {
  it("formats money with sensible precision", () => {
    expect(fmtMoney(1234.5)).toBe("$1,234.50");
    expect(fmtMoney(0.012345)).toBe("$0.01");
    expect(fmtMoney(0.0046)).toBe("$0.0046");
    expect(fmtMoney(0)).toBe("$0.00");
    expect(fmtMoney(Number.NaN)).toBe("$0.00");
  });

  it("labels per-million prices", () => {
    expect(priceLabel(price())).toBe("$2 / 1M in · $10 / 1M out");
  });

  it("blends cost over tokens", () => {
    expect(blendedPerMillion(2.28, 1_100_000)).toBeCloseTo(2.0727, 3);
    expect(blendedPerMillion(5, 0)).toBeNull();
  });
});

describe("filterModels", () => {
  const all = [
    price({ id: "claude-sonnet-4-5", provider: "anthropic" }),
    price({ id: "gpt-5.2", provider: "openai" }),
    price({ id: "openai/gpt-5.2-mini", provider: "openai" }),
  ];

  it("ranks prefix matches before substring matches", () => {
    expect(filterModels(all, "gpt").map((m) => m.id)).toEqual(["gpt-5.2", "openai/gpt-5.2-mini"]);
  });

  it("matches on provider and is case-insensitive", () => {
    expect(filterModels(all, "ANTHROPIC").map((m) => m.id)).toContain("claude-sonnet-4-5");
  });

  it("caps results and handles empty queries", () => {
    expect(filterModels(all, "")).toHaveLength(3);
    expect(filterModels(all, "gpt", 1)).toHaveLength(1);
    expect(filterModels(all, "nope-nothing")).toEqual([]);
  });
});

describe("resolveBestTeeModel & per-model attribution", () => {
  const catalog: ModelPrice[] = [
    price({
      id: "tee/chutes/DeepSeek-V4.1-Flash-1214-TEE",
      provider: "tee-chutes",
      inputCostPerToken: 5.5e-7,
      outputCostPerToken: 1.4e-6,
      cacheReadCostPerToken: 7.7e-8,
    }),
    price({
      id: "tee/phala/DeepSeek-V4.1-Flash-1214-TEE",
      provider: "tee-phala",
      inputCostPerToken: 3.0e-7,
      outputCostPerToken: 1.2e-6,
      cacheReadCostPerToken: 6.0e-9,
    }),
    price({
      id: "tee/NemoChonk-Flash-422B-TEE",
      provider: "tee-confidential",
      inputCostPerToken: 5.5e-7,
      outputCostPerToken: 1.4e-6,
      cacheReadCostPerToken: 7.7e-8,
    }),
    price({
      id: "tee/phala/qwen4-35b-a3b",
      provider: "tee-phala",
      inputCostPerToken: 6.0e-8,
      outputCostPerToken: 3.6e-7,
      cacheReadCostPerToken: 3.0e-9,
    }),
  ];

  it("picks the lowest-cost matching TEE provider for each local model", () => {
    expect(resolveBestTeeModel("DeepSeek-V4.1-Flash-1214", catalog)?.id).toBe("tee/phala/DeepSeek-V4.1-Flash-1214-TEE");
    expect(resolveBestTeeModel("deepseek-v4.1-flash-1214-tensorfold-4spark", catalog)?.id).toBe("tee/phala/DeepSeek-V4.1-Flash-1214-TEE");
    expect(resolveBestTeeModel("NemoChonk-Flash-422B-A24B-Preview", catalog)?.id).toBe("tee/NemoChonk-Flash-422B-TEE");
    expect(resolveBestTeeModel("Qwen4-35B-A3B-FP8", catalog)?.id).toBe("tee/phala/qwen4-35b-a3b");
  });

  it("attributes cost per local model in costByLocalModel and sums accurately in costOfResolved", () => {
    const entries = [
      row({ modelId: "DeepSeek-V4.1-Flash-1214", promptTokens: 1_000_000, completionTokens: 100_000 }),
      row({ modelId: "NemoChonk-Flash-422B-A24B-Preview", promptTokens: 1_000_000, completionTokens: 100_000 }),
    ];
    const rows = costByLocalModel(entries, catalog, null);
    expect(rows).toHaveLength(2);
    expect(rows[0]!.localModelId).toBe("NemoChonk-Flash-422B-A24B-Preview");
    expect(rows[0]!.matchedPrice.id).toBe("tee/NemoChonk-Flash-422B-TEE");
    expect(rows[0]!.cost.totalCost).toBeCloseTo(0.69, 6);
    expect(rows[1]!.localModelId).toBe("DeepSeek-V4.1-Flash-1214");
    expect(rows[1]!.matchedPrice.id).toBe("tee/phala/DeepSeek-V4.1-Flash-1214-TEE");
    expect(rows[1]!.cost.totalCost).toBeCloseTo(0.42, 6);
    expect(costOfResolved(entries, catalog, null).totalCost).toBeCloseTo(1.11, 6);
  });
});

describe("pearlRevenueSummary", () => {
  it("combines paid + unpaid (owed + pending) PRL at the 30d average price", () => {
    const rev = pearlRevenueSummary({
      account: {
        fetchedAt: 1,
        paidPrl: 2.07602203,
        owedPrl: 0.27375156,
        pendingPrl: 0.05,
        excludedLegacyPrl: 974.2,
        totalEarnedPrl: 2.39977359,
        totalEarnedUsd: 3.83,
        hashrate1hTmac: 43,
        hashrate24hTmac: 138,
        workersOnline: 1,
        lastShareIso: null,
      },
      market: {
        prlPriceUsd: 1.4,
        prlPrice30dAvgUsd: 1.6,
        prlPriceWindowRange: "2026-11-23..2026-12-23",
        prlPriceSource: "CoinMarketCap (30d avg)",
      },
    } as unknown as PearlMiningStatus);
    expect(rev).not.toBeNull();
    expect(rev!.paidPrl).toBeCloseTo(2.07602203, 6);
    expect(rev!.unpaidPrl).toBeCloseTo(0.32375156, 6);
    expect(rev!.totalPrl).toBeCloseTo(2.39977359, 6);
    expect(rev!.price30dUsd).toBe(1.6);
    expect(rev!.totalUsd).toBeCloseTo(2.39977359 * 1.6, 6);
  });

  it("returns null when Pearl status or price is unavailable", () => {
    expect(pearlRevenueSummary(null)).toBeNull();
    expect(pearlRevenueSummary({ account: { paidPrl: 1 }, market: { prlPrice30dAvgUsd: 0, prlPriceUsd: 0 } } as unknown as PearlMiningStatus)).toBeNull();
  });
});
