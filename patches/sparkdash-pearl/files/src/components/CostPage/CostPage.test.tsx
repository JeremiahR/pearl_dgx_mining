import { act } from "react";
import { beforeEach, expect, it, vi } from "vitest";
import { render, flush } from "../../testing/render";
import { setLocale } from "../../i18n";
import { CostPage } from "./CostPage";
import type { TokenHistoryRow } from "../../api/types";
import type { PearlMiningStatus } from "../../api/pearlClient";
import { bucketKeys } from "../TokensPage/tokenStats";

const history = { hour: [] as TokenHistoryRow[], day: [] as TokenHistoryRow[] };
let pearlMock: PearlMiningStatus | null = null;

vi.mock("../../api/client", () => ({ fetchTokenHistory: vi.fn(async () => history) }));
vi.mock("../../api/llmTokenClient", () => ({ fetchLlmTokenTotals: vi.fn(async () => ({ series: [] })) }));
vi.mock("../../api/pearlClient", () => ({ fetchPearlStatus: vi.fn(async () => pearlMock) }));
vi.mock("../../api/costClient", () => ({
  fetchModelPrices: vi.fn(async () => ({
    source: "fixture",
    models: [
      {
        id: "tee/phala/DeepSeek-V4.1-Flash-1214-TEE",
        provider: "tee-phala",
        mode: "chat",
        inputCostPerToken: 3e-7,
        outputCostPerToken: 1.2e-6,
        cacheReadCostPerToken: 6e-9,
        cacheWriteCostPerToken: null,
        maxInputTokens: 1048576,
        maxOutputTokens: 262144,
      },
      {
        id: "tee/NemoChonk-Flash-422B-TEE",
        provider: "tee-confidential",
        mode: "chat",
        inputCostPerToken: 5.5e-7,
        outputCostPerToken: 1.4e-6,
        cacheReadCostPerToken: 7.7e-8,
        cacheWriteCostPerToken: null,
        maxInputTokens: 1048576,
        maxOutputTokens: 262144,
      },
      {
        id: "unrelated-first-model",
        provider: "test",
        mode: "chat",
        inputCostPerToken: 0.0000003,
        outputCostPerToken: 0.0000125,
        cacheReadCostPerToken: null,
        cacheWriteCostPerToken: null,
        maxInputTokens: 1049000,
        maxOutputTokens: null,
      },
    ],
  })),
}));

beforeEach(() => {
  void setLocale("en");
  localStorage.clear();
  history.hour = [];
  history.day = [];
  pearlMock = null;
});

function dayRow(row: Partial<TokenHistoryRow>): TokenHistoryRow {
  return {
    t: bucketKeys("day", 1, Date.now())[0],
    sparkId: "spark-1",
    port: 8888,
    modelId: "DeepSeek-V4.1-Flash-1214",
    promptTokens: 0,
    completionTokens: 0,
    cachedTokens: 0,
    ...row,
  } as TokenHistoryRow;
}

it("defaults to Auto Best TEE per local model and attributes each local model to its best TEE rate", async () => {
  history.day = [
    dayRow({ modelId: "DeepSeek-V4.1-Flash-1214", promptTokens: 1_000_000, completionTokens: 100_000, cachedTokens: 0 }),
    dayRow({ modelId: "NemoChonk-Flash-422B-A24B-Preview", promptTokens: 1_000_000, completionTokens: 100_000, cachedTokens: 0 }),
  ];
  const { container } = render(<CostPage />);
  await flush();
  expect(container.textContent).toContain("Auto — Best TEE per local model");
  expect(container.textContent).toContain("tee/phala/DeepSeek-V4.1-Flash-1214-TEE");
  expect(container.textContent).toContain("tee/NemoChonk-Flash-422B-TEE");
  // DeepSeek: $0.30 + $0.12 = $0.42; NemoChonk: $0.55 + $0.14 = $0.69 => total $1.11
  expect(container.textContent).toContain("$1.11");
});

it("displays Pearl mining revenue (paid + unpaid @ 30d avg) and combined fleet value", async () => {
  history.day = [
    dayRow({ modelId: "DeepSeek-V4.1-Flash-1214", promptTokens: 1_000_000, completionTokens: 100_000, cachedTokens: 0 }),
  ];
  pearlMock = {
    account: {
      fetchedAt: Date.now(),
      owedPrl: 0.25,
      pendingPrl: 0.05,
      paidPrl: 2.0,
      excludedLegacyPrl: 974.2,
      totalEarnedPrl: 2.3,
      totalEarnedUsd: 3.68,
      hashrate1hTmac: 50,
      hashrate24hTmac: 100,
      workersOnline: 1,
      lastShareIso: null,
    },
    market: {
      prlPriceUsd: 1.6,
      prlPrice30dAvgUsd: 1.6,
      prlPriceWindowRange: "2026-11-23..2026-12-23",
      prlPriceSource: "CoinMarketCap (30d avg)",
    },
  } as unknown as PearlMiningStatus;
  const { container } = render(<CostPage />);
  await flush();
  // Pearl: 2.30 PRL * $1.60 = $3.68; API: $0.42; Combined: $4.10
  expect(container.textContent).toContain("Pearl mining revenue");
  expect(container.textContent).toContain("$3.68");
  expect(container.textContent).toContain("2.30 PRL (2.00 paid + 0.30 unpaid) @ $1.60 30d avg");
  expect(container.textContent).toContain("Combined fleet value");
  expect(container.textContent).toContain("$4.10");
});

it("localizes range phrases and units when a manual model is chosen", async () => {
  localStorage.setItem("sparkdash.cost.model.v3", "unrelated-first-model");
  const { container } = render(<CostPage />);
  await flush();
  await act(() => setLocale("zh-CN"));
  expect(container.textContent).toContain("每 天 费用");
  expect(container.textContent).toContain("最近 7 天 按 unrelated-first-model 标价");
});

it("uses a consistent USD locale for prices and context even with a German browser", async () => {
  const original = Number.prototype.toLocaleString;
  vi.spyOn(Number.prototype, "toLocaleString").mockImplementation(function (this: number, locales, options) {
    return original.call(this, locales ?? "de-DE", options);
  });
  localStorage.setItem("sparkdash.cost.model.v3", "unrelated-first-model");
  const { container } = render(<CostPage />);
  await flush();
  expect(container.textContent).toContain("1,049k context");
  expect(container.textContent).toContain("$0.3 / 1M in · $12.5 / 1M out");
});

it("says the cached share is unreported instead of pricing it as a measured zero", async () => {
  history.day = [dayRow({ promptTokens: 1_000_000, completionTokens: 1000, cachedTokens: 0, cacheReported: false })];
  localStorage.setItem("sparkdash.cost.model.v3", "unrelated-first-model");
  const { container } = render(<CostPage />);
  await flush();
  expect(container.textContent).toContain("this engine reports no cached share");
  expect(container.textContent).toContain("this engine does not report cached prompt tokens");
  expect(container.textContent).not.toContain("0 of them cached");
  expect(container.textContent).not.toContain("no cache discount published");
});

it("keeps the measured cached share when the engine reports one", async () => {
  history.day = [
    dayRow({ promptTokens: 1_000_000, completionTokens: 1000, cachedTokens: 900_000, cacheReported: true }),
  ];
  localStorage.setItem("sparkdash.cost.model.v3", "unrelated-first-model");
  const { container } = render(<CostPage />);
  await flush();
  expect(container.textContent).toContain("of them cached");
  expect(container.textContent).not.toContain("reports no cached share");
});
