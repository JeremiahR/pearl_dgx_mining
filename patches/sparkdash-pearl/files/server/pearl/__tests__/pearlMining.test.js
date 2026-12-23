import { test } from "node:test";
import { strict as assert } from "node:assert";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

function setupFixture({ certVersion = 3, inferCert = 4, tmac = 48.0, inferTflops = 2.0, inferCalls = 12 } = {}) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pearl-test-"));
  const confPath = path.join(tmpDir, "pearl.conf");
  const histPath = path.join(tmpDir, "pearl-mining-history.json");
  fs.writeFileSync(confPath, "PEARL_ENABLE=1\nPEARL_IDLE_POWER_PCT=50\n", "utf8");
  fs.writeFileSync(path.join(tmpDir, "pearl_idle_pct"), "50\n", "utf8");
  const nowS = Math.floor(Date.now() / 1000);
  fs.writeFileSync(
    path.join(tmpDir, "pearl_stats.json"),
    JSON.stringify({
      rank: 0,
      ts: nowS,
      gateway_connected: true,
      cert_version: certVersion,
      protocol: certVersion === 4 ? "v4-fp8" : "v3-int7",
      network: "mainnet",
      pool: "Peryn",
      wallet: "prl1test",
      tmac_s: tmac,
      tflops_s: tmac * 2,
      total_tflops: 100.0,
      idle_tflops: 98.0,
      infer_tflops: inferTflops,
      infer_calls: inferCalls,
      gpu_power_w: 55.0,
      gpu_temp_c: 62.0,
      max_power_w: 100.0,
      idle_power_pct: 50.0,
      idle_duty: 0.55,
      infer_gateway_connected: inferCert === 4,
      infer_network: certVersion === 4 ? "mainnet" : "testnet2",
      infer_cert_version: inferCert,
      infer_proofs_submitted: 1,
      infer_proofs_accepted: 1,
      infer_proofs_rejected: 0,
    }),
    "utf8"
  );
  fs.writeFileSync(
    path.join(tmpDir, "pearl_gateway_stats.json"),
    JSON.stringify({
      ts: nowS,
      uptime_s: 120,
      connected: true,
      pool: "singapore.pool.peryn.ai:3333",
      on_primary_pool: true,
      failovers: 0,
      wallet: "prl1test",
      worker: "dgx4",
      height: 160000,
      cert_version: certVersion,
      share_diff: 1048576,
      shares_submitted: 10,
      shares_accepted: 10,
      shares_rejected: 0,
      shares_stale: 0,
      last_share_ts: nowS - 10,
    }),
    "utf8"
  );
  const monitors = new Map([
    [
      "spark-1",
      {
        snapshot: () => ({
          id: "spark-1",
          name: "Spark 1",
          online: true,
          metrics: { gpu: { power: { draw: 55.0 }, temperature: 62.0, usage: 58 } },
        }),
      },
    ],
    [
      "spark-2",
      {
        snapshot: () => ({
          id: "spark-2",
          name: "Spark 2",
          online: true,
          metrics: { gpu: { power: { draw: 55.0 }, temperature: 64.0, usage: 60 } },
        }),
      },
    ],
  ]);
  return { tmpDir, confPath, histPath, monitors };
}

test("accurate $0.145/kWh electric cost with 12.5W/Spark measured idle floor & health telemetry", async () => {
  const { tmpDir, confPath, histPath, monitors } = setupFixture();
  process.env.PEARL_RUN_DIR = tmpDir;
  process.env.PEARL_CONF_PATH = confPath;
  process.env.PEARL_HISTORY_PATH = histPath;
  process.env.PEARL_DISABLE_MARKET_FETCH = "1";
  const { createPearlMiningService } = await import(`../pearlMining.js?t=1-${Date.now()}`);
  const svc = createPearlMiningService({
    monitors,
    getSettings: () => ({ energyPricePerKwh: 0.145, energyCurrency: "$" }),
  });
  try {
    const st = svc.buildStatus();
    assert.equal(st.labels.idle, "mainnet-int7");
    assert.equal(st.labels.infer, "testnet-fp8");
    assert.equal(st.earnings.energyPricePerKwh, 0.145);
    // 110W total - 2*12.5W measured floor = 85W -> 2.04 kWh/day * $0.145 = $0.2958/day
    assert.equal(st.earnings.incrementalMiningW, 85);
    assert.ok(Math.abs(st.earnings.powerCostPerDay - 0.2958) < 0.005);
    assert.equal(st.health.mainnetGateway.ok, true);
    assert.equal(st.health.testnetFp8.ok, true);
    assert.equal(st.health.cluster.onlineSparks, 2);
    assert.deepEqual(st.windows.map((w) => w.key), ["m5", "m60", "d1", "d30"]);
  } finally {
    svc.stop();
    delete process.env.PEARL_DISABLE_MARKET_FETCH;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("auto-renames labels to mainnet-fp8 when cert_version == 4", async () => {
  const { tmpDir, confPath, histPath, monitors } = setupFixture({ certVersion: 4, inferCert: 4 });
  process.env.PEARL_RUN_DIR = tmpDir;
  process.env.PEARL_CONF_PATH = confPath;
  process.env.PEARL_HISTORY_PATH = histPath;
  process.env.PEARL_DISABLE_MARKET_FETCH = "1";
  const { createPearlMiningService } = await import(`../pearlMining.js?t=2-${Date.now()}`);
  const svc = createPearlMiningService({ monitors, getSettings: () => ({}) });
  try {
    const st = svc.buildStatus();
    assert.equal(st.labels.idle, "mainnet-fp8 (idle)");
    assert.equal(st.labels.infer, "mainnet-fp8 (infer)");
  } finally {
    svc.stop();
    delete process.env.PEARL_DISABLE_MARKET_FETCH;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("counter-reset resilience across miner restarts keeps 5m history accurate", async () => {
  const { tmpDir, confPath, histPath, monitors } = setupFixture({ inferTflops: 50.0, inferCalls: 100 });
  process.env.PEARL_RUN_DIR = tmpDir;
  process.env.PEARL_CONF_PATH = confPath;
  process.env.PEARL_HISTORY_PATH = histPath;
  process.env.PEARL_DISABLE_MARKET_FETCH = "1";
  const { createPearlMiningService } = await import(`../pearlMining.js?t=3-${Date.now()}`);
  const svc = createPearlMiningService({ monitors, getSettings: () => ({}) });
  try {
    svc.recordSample(svc.buildStatus());
    // Simulate dsgb10_rank restart where counters reset from 50 -> 4.0 TFLOPs
    const statsPath = path.join(tmpDir, "pearl_stats.json");
    const raw = JSON.parse(fs.readFileSync(statsPath, "utf8"));
    raw.infer_tflops = 4.0;
    raw.infer_calls = 10;
    fs.writeFileSync(statsPath, JSON.stringify(raw), "utf8");

    svc.recordSample(svc.buildStatus());
    svc.recordSample(svc.buildStatus());
    assert.ok(fs.existsSync(histPath));
    const st = svc.buildStatus();
    // 2 Sparks * 4.0 = 8.0 TFLOPs counted cleanly instead of clamped to 0
    assert.equal(st.history5m[0].inferTflopsDelta, 8);
    assert.equal(st.history5m[0].inferCallsDelta, 20);
  } finally {
    svc.stop();
    delete process.env.PEARL_DISABLE_MARKET_FETCH;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("graceful degradation on missing or corrupt stats files + HTTP config route validation", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pearl-corrupt-"));
  const confPath = path.join(tmpDir, "pearl.conf");
  const histPath = path.join(tmpDir, "hist.json");
  fs.writeFileSync(path.join(tmpDir, "pearl_stats.json"), "{corrupt json", "utf8");
  fs.writeFileSync(histPath, "not-an-array", "utf8");

  process.env.PEARL_RUN_DIR = tmpDir;
  process.env.PEARL_CONF_PATH = confPath;
  process.env.PEARL_HISTORY_PATH = histPath;
  process.env.PEARL_DISABLE_MARKET_FETCH = "1";
  const { registerPearlMiningRoutes } = await import(`../pearlMining.js?t=4-${Date.now()}`);

  const routes = {};
  const fakeApp = {
    get: (p, fn) => { routes[`GET ${p}`] = fn; },
    post: (p, fn) => { routes[`POST ${p}`] = fn; },
  };
  const svc = registerPearlMiningRoutes(fakeApp, { monitors: new Map(), getSettings: () => ({}) });
  try {
    let statusCode = 200;
    let body = null;
    const makeRes = () => ({
      set() { return this; },
      status(c) { statusCode = c; return this; },
      json(b) { body = b; return this; },
    });

    await routes["GET /api/pearl/status"]({}, makeRes());
    assert.equal(statusCode, 200);
    assert.equal(body.minerOnline, false);
    assert.equal(body.health.overall, "offline");

    // Reject out-of-range idlePowerPct
    statusCode = 200;
    routes["POST /api/pearl/config"]({ body: { idlePowerPct: 150 } }, makeRes());
    assert.equal(statusCode, 400);

    // Accept valid idlePowerPct
    statusCode = 200;
    routes["POST /api/pearl/config"]({ body: { idlePowerPct: 35 } }, makeRes());
    assert.equal(statusCode, 200);
    assert.equal(body.config.idlePowerPct, 35);
  } finally {
    svc.stop();
    delete process.env.PEARL_DISABLE_MARKET_FETCH;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("headlineEarnings stays calm on 60m-avg across live dips and never duplicates 5m buckets on rollover", async () => {
  const { tmpDir, confPath, histPath, monitors } = setupFixture({ tmac: 50.0, inferTflops: 10.0, inferCalls: 50 });
  const nowBucket = Math.floor(Date.now() / (5 * 60 * 1000)) * (5 * 60 * 1000);
  // Pre-seed persisted history with a duplicate timestamp to verify deduplication on load
  fs.writeFileSync(
    histPath,
    JSON.stringify([
      { ts: nowBucket - 600000, tmacS: 110.0, powerW: 170.0, pct: 35, inferTflopsDelta: 5, inferCallsDelta: 10, sharesDelta: 2 },
      { ts: nowBucket - 600000, tmacS: 112.0, powerW: 172.0, pct: 36, inferTflopsDelta: 6, inferCallsDelta: 12, sharesDelta: 3 },
      { ts: nowBucket - 300000, tmacS: 108.0, powerW: 168.0, pct: 34, inferTflopsDelta: 4, inferCallsDelta: 8, sharesDelta: 2 },
    ]),
    "utf8"
  );
  process.env.PEARL_RUN_DIR = tmpDir;
  process.env.PEARL_CONF_PATH = confPath;
  process.env.PEARL_HISTORY_PATH = histPath;
  process.env.PEARL_DISABLE_MARKET_FETCH = "1";
  const { createPearlMiningService } = await import(`../pearlMining.js?t=5-${Date.now()}`);
  const svc = createPearlMiningService({ monitors, getSettings: () => ({ energyPricePerKwh: 0.145, energyCurrency: "$" }) });
  try {
    // Simulate a live post-inference dip (tmac_s = 0.42 -> cluster 0.84) while 60m avg is ~110 T-MAC/s
    const statsPath = path.join(tmpDir, "pearl_stats.json");
    const raw = JSON.parse(fs.readFileSync(statsPath, "utf8"));
    raw.tmac_s = 0.42;
    raw.tflops_s = 0.84;
    fs.writeFileSync(statsPath, JSON.stringify(raw), "utf8");

    const st = svc.buildStatus();
    assert.equal(st.headlineEarnings.basis, "60m-avg");
    assert.ok(st.hashrate.avg60mTmacS > 100, `expected calm 60m avg > 100, got ${st.hashrate.avg60mTmacS}`);
    // Duplicate timestamp collapsed from 3 -> 2 buckets
    assert.equal(st.history5m.length, 2);
    assert.equal(st.history5m[0].tmacS, 112.0);

    // Flush twice on same bucket -> must never create duplicate ts
    svc.recordSample(st);
    svc.flushNow();
    svc.flushNow();
    const saved = JSON.parse(fs.readFileSync(histPath, "utf8"));
    const tsSet = new Set(saved.map((b) => b.ts));
    assert.equal(tsSet.size, saved.length, "5m history must never contain duplicate timestamps");
  } finally {
    svc.stop();
    delete process.env.PEARL_DISABLE_MARKET_FETCH;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("stale pre-inference tmac_s is zeroed when infer_calls grows and idle_iters is frozen", async () => {
  const { tmpDir, confPath, histPath, monitors } = setupFixture({ tmac: 22.17, inferTflops: 100.0, inferCalls: 500 });
  const statsPath = path.join(tmpDir, "pearl_stats.json");
  const raw0 = JSON.parse(fs.readFileSync(statsPath, "utf8"));
  raw0.idle_iters = 50000;
  fs.writeFileSync(statsPath, JSON.stringify(raw0), "utf8");

  process.env.PEARL_RUN_DIR = tmpDir;
  process.env.PEARL_CONF_PATH = confPath;
  process.env.PEARL_HISTORY_PATH = histPath;
  process.env.PEARL_DISABLE_MARKET_FETCH = "1";
  const { createPearlMiningService } = await import(`../pearlMining.js?t=6-${Date.now()}`);
  const svc = createPearlMiningService({ monitors, getSettings: () => ({}) });
  try {
    svc.recordSample(svc.buildStatus());
    // Inference runs: infer_calls + infer_tflops jump while idle_iters stays frozen and tmac_s stays stale at 22.17
    const raw1 = JSON.parse(fs.readFileSync(statsPath, "utf8"));
    raw1.infer_calls = 550;
    raw1.infer_tflops = 125.0;
    fs.writeFileSync(statsPath, JSON.stringify(raw1), "utf8");

    const st1 = svc.buildStatus();
    assert.equal(st1.inferringNow, true);
    assert.equal(st1.hashrate.clusterTmacS, 0);
  } finally {
    svc.stop();
    delete process.env.PEARL_DISABLE_MARKET_FETCH;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

function makeJsonResponse(data, ok = true, status = 200) {
  return Promise.resolve({
    ok,
    status,
    json: () => Promise.resolve(data),
  });
}

test("30-day average PRL price from CMC chart drives computeEarnings, persists cache, and honors 6h TTL", async () => {
  const { tmpDir, confPath, histPath, monitors } = setupFixture({ tmac: 50.0 });
  const cachePath = path.join(tmpDir, "pearl-price-30d.json");
  process.env.PEARL_RUN_DIR = tmpDir;
  process.env.PEARL_CONF_PATH = confPath;
  process.env.PEARL_HISTORY_PATH = histPath;
  process.env.PEARL_PRICE_CACHE_PATH = cachePath;
  process.env.PEARL_DISABLE_MARKET_FETCH = "1";

  let chartFetches = 0;
  const fakeFetch = (url) => {
    if (url.includes("peryn.ai/api/live")) {
      return makeJsonResponse({
        pool: {
          networkHashrate: 100e18,
          blockRewardPrl: 2000,
          shareOfNetwork: 0.17,
          networkHeight: 160726,
          networkDifficulty: 67000000,
          activeWorkersLastHour: 34000,
        },
      });
    }
    if (url.includes("detail/lite")) {
      return makeJsonResponse({
        data: {
          id: 41876,
          statistics: { price: 1.48, priceChangePercentage24h: 3.7 },
        },
      });
    }
    if (url.includes("detail/chart?id=41876&range=1M")) {
      chartFetches += 1;
      return makeJsonResponse({
        data: {
          points: {
            "1795406400": { v: [2.10, 1000000] },
            "1796702400": { v: [1.50, 1000000] },
            "1798000923": { v: [1.23, 1000000] },
          },
        },
      });
    }
    if (url.includes("coinbase.com")) {
      return makeJsonResponse({ data: { amount: "1.49" } });
    }
    if (url.includes("app.peryn.ai/api/v1/miner/")) {
      return makeJsonResponse({ balance: { owedPrl: 1.0, pendingPrl: 0, paidPrl: 9.0 } });
    }
    return makeJsonResponse({}, false, 404);
  };

  const { createPearlMiningService, PRICE_30D_TTL_MS } = await import(`../pearlMining.js?t=7-${Date.now()}`);
  assert.equal(PRICE_30D_TTL_MS, 6 * 60 * 60 * 1000);
  const svc = createPearlMiningService({
    monitors,
    getSettings: () => ({ energyPricePerKwh: 0.145, energyCurrency: "$" }),
    fetchImpl: fakeFetch,
  });
  try {
    await svc.refreshMarket(true);
    const st = svc.buildStatus();
    // Mean of [2.10, 1.50, 1.23] = 4.83 / 3 = 1.61
    assert.equal(chartFetches, 1);
    assert.equal(st.market.prlPriceBasis, "30d_avg");
    assert.equal(st.market.prlPriceWindowDays, 30);
    assert.equal(st.market.prlPriceWindowRange, "2026-11-23..2026-12-23");
    assert.equal(st.market.prlPrice30dAvgUsd, 1.61);
    assert.equal(st.market.prlPrice30dMedianUsd, 1.5);
    assert.equal(st.market.prlPrice30dMinUsd, 1.23);
    assert.equal(st.market.prlPrice30dMaxUsd, 2.1);
    assert.equal(st.market.prlPrice30dSamples, 3);
    assert.equal(st.market.prlPriceSpotUsd, 1.48);
    assert.equal(st.market.prlPriceUsd, 1.61);

    // Earnings must use 30d avg ($1.61), NOT live spot ($1.48)
    assert.equal(st.earnings.prlPriceUsd, 1.61);
    assert.equal(st.earnings.prlPrice30dAvgUsd, 1.61);
    assert.equal(st.earnings.prlPriceSpotUsd, 1.48);
    assert.equal(st.earnings.prlPriceBasis, "30d_avg");
    assert.equal(st.earnings.prlPriceWindowRange, "2026-11-23..2026-12-23");
    assert.ok(Math.abs(st.earnings.usdPerDay - st.earnings.prlPerDay * 1.61) < 1e-6);
    assert.ok(Math.abs(st.earnings.usdPerMonth - st.earnings.prlPerMonth * 1.61) < 1e-5);
    assert.ok(Math.abs(st.account.totalEarnedUsd - 10.0 * 1.61) < 1e-6);

    // Persisted cache file written
    assert.ok(fs.existsSync(cachePath));

    // Second refresh within 6h TTL must NOT re-fetch the 30d chart endpoint
    await svc.refreshMarket(true);
    assert.equal(chartFetches, 1, "30d chart should stay cached within 6h TTL");

    // Restarted service restores 30d avg immediately from disk cache before any network call
    const svc2 = createPearlMiningService({ monitors, getSettings: () => ({}), fetchImpl: fakeFetch });
    try {
      const st2 = svc2.buildStatus();
      assert.equal(st2.market.prlPrice30dAvgUsd, 1.61);
      assert.equal(st2.market.prlPriceUsd, 1.61);
      assert.equal(st2.market.prlPriceBasis, "30d_avg");
      assert.equal(st2.market.prlPriceWindowRange, "2026-11-23..2026-12-23");
    } finally {
      svc2.stop();
    }
  } finally {
    svc.stop();
    delete process.env.PEARL_DISABLE_MARKET_FETCH;
    delete process.env.PEARL_PRICE_CACHE_PATH;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("30d price falls back to CoinGecko when CMC chart fails, and to live spot when both 30d feeds fail", async () => {
  const { tmpDir, confPath, histPath, monitors } = setupFixture({ tmac: 50.0 });
  const cachePathCg = path.join(tmpDir, "price-cg.json");
  const cachePathSpot = path.join(tmpDir, "price-spot.json");
  process.env.PEARL_RUN_DIR = tmpDir;
  process.env.PEARL_CONF_PATH = confPath;
  process.env.PEARL_HISTORY_PATH = histPath;
  process.env.PEARL_DISABLE_MARKET_FETCH = "1";

  const makeFetcher = (allowCoinGecko) => (url) => {
    if (url.includes("peryn.ai/api/live")) {
      return makeJsonResponse({
        pool: { networkHashrate: 100e18, blockRewardPrl: 2000, networkHeight: 160726 },
      });
    }
    if (url.includes("detail/lite")) {
      return makeJsonResponse({ data: { id: 41876, statistics: { price: 1.45, priceChangePercentage24h: -1.2 } } });
    }
    if (url.includes("detail/chart")) {
      return makeJsonResponse({}, false, 503);
    }
    if (url.includes("coingecko.com")) {
      return allowCoinGecko
        ? makeJsonResponse({
            prices: [
              [1795406400000, 1.80],
              [1798000923000, 1.40],
            ],
          })
        : makeJsonResponse({}, false, 429);
    }
    return makeJsonResponse({}, false, 404);
  };

  // Case 1: CoinGecko fallback succeeds
  process.env.PEARL_PRICE_CACHE_PATH = cachePathCg;
  const mod1 = await import(`../pearlMining.js?t=8-${Date.now()}`);
  const svcCg = mod1.createPearlMiningService({ monitors, getSettings: () => ({}), fetchImpl: makeFetcher(true) });
  try {
    await svcCg.refreshMarket(true);
    const st = svcCg.buildStatus();
    assert.equal(st.market.prlPriceBasis, "30d_avg");
    assert.equal(st.market.prlPrice30dAvgUsd, 1.6);
    assert.equal(st.market.prlPriceUsd, 1.6);
    assert.equal(st.market.prlPriceSpotUsd, 1.45);
    assert.equal(st.market.prlPriceSource, "CoinGecko (30d avg)");
    assert.ok(Math.abs(st.earnings.usdPerDay - st.earnings.prlPerDay * 1.6) < 1e-6);
  } finally {
    svcCg.stop();
  }

  // Case 2: Both 30d sources fail -> live spot fallback
  process.env.PEARL_PRICE_CACHE_PATH = cachePathSpot;
  const mod2 = await import(`../pearlMining.js?t=9-${Date.now()}`);
  const svcSpot = mod2.createPearlMiningService({ monitors, getSettings: () => ({}), fetchImpl: makeFetcher(false) });
  try {
    await svcSpot.refreshMarket(true);
    const st = svcSpot.buildStatus();
    assert.equal(st.market.prlPriceBasis, "spot");
    assert.equal(st.market.prlPrice30dAvgUsd, null);
    assert.equal(st.market.prlPriceSpotUsd, 1.45);
    assert.equal(st.market.prlPriceUsd, 1.45);
    assert.equal(st.earnings.prlPriceBasis, "spot");
    assert.ok(Math.abs(st.earnings.usdPerDay - st.earnings.prlPerDay * 1.45) < 1e-6);
  } finally {
    svcSpot.stop();
    delete process.env.PEARL_DISABLE_MARKET_FETCH;
    delete process.env.PEARL_PRICE_CACHE_PATH;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("watchdog status key contract, live fleet maxTempC fallback, and actual sparkCount flush", async () => {
  const { tmpDir, confPath, histPath, monitors } = setupFixture({ tmac: 50.0 });
  const cachePath = path.join(tmpDir, "prl_price_30d.json");
  // Write a canonical scripts/fetch_prl_price.py schema_version=1 snapshot (snake_case)
  fs.writeFileSync(
    cachePath,
    JSON.stringify({
      schema_version: 1,
      fetched_at_ts: Math.floor(Date.now() / 1000),
      basis: "30d_avg",
      active_price_usd: 1.609441,
      price_30d: {
        avg_usd: 1.609441,
        median_usd: 1.586539,
        min_usd: 1.297495,
        max_usd: 2.481643,
        samples: 701,
        window_days: 30,
        start_date: "2026-11-23",
        end_date: "2026-12-23",
        window_range: "2026-11-23..2026-12-23",
        source: "CoinMarketCap (detail/chart range=1M)",
        cmc_id: 41876,
      },
    }),
    "utf8"
  );

  process.env.PEARL_RUN_DIR = tmpDir;
  process.env.PEARL_CONF_PATH = confPath;
  process.env.PEARL_HISTORY_PATH = histPath;
  process.env.PEARL_PRICE_CACHE_PATH = cachePath;
  process.env.PEARL_DISABLE_MARKET_FETCH = "1";

  const fakeFetch = (url) => {
    if (url.includes("peryn.ai/api/live")) {
      return makeJsonResponse({
        pool: {
          networkHashrate: 1.05091777245325e20,
          blockRewardPrl: 2076.2053,
          shareOfNetwork: 0.170792,
          networkHeight: 160747,
        },
      });
    }
    return makeJsonResponse({}, false, 404);
  };

  const { createPearlMiningService } = await import(`../pearlMining.js?t=10-${Date.now()}`);
  const svc = createPearlMiningService({
    monitors,
    getSettings: () => ({ energyPricePerKwh: 0.145, energyCurrency: "$" }),
    fetchImpl: fakeFetch,
  });
  try {
    // Without watchdog file, hottestTempC must fall back to live fleet maxTempC (64.0C), NOT 0
    const stNoWd = svc.buildStatus();
    assert.equal(stNoWd.watchdog.online, false);
    assert.equal(stNoWd.watchdog.hottestTempC, 64.0);
    // Loaded fetch_prl_price.py schema_version=1 snapshot cleanly
    assert.equal(stNoWd.market.prlPrice30dAvgUsd, 1.609441);
    assert.equal(stNoWd.market.prlPriceWindowRange, "2026-11-23..2026-12-23");
    assert.equal(stNoWd.market.prlPriceBasis, "30d_avg");

    // Refresh Peryn live stats and verify exact yield & electricity math matches fetch_prl_price.py
    await svc.refreshMarket(true);
    const stLive = svc.buildStatus();
    assert.ok(Math.abs(stLive.market.prlPerDayPerTmac - 0.0087986) < 1e-7);
    // 2 Sparks * 50 T-MAC/s = 100 T-MAC/s -> 0.87986 PRL/day -> $1.416083/day gross
    // 110W - 2*12.5W = 85W incremental -> 2.04 kWh/day * $0.145 = $0.2958/day elec
    assert.ok(Math.abs(stLive.earnings.prlPerDay - 0.87986) < 1e-5);
    assert.ok(Math.abs(stLive.earnings.usdPerDay - 1.416083) < 1e-4);
    assert.ok(Math.abs(stLive.earnings.powerCostPerDay - 0.2958) < 1e-4);
    assert.ok(Math.abs(stLive.earnings.netUsdPerDay - (1.416083 - 0.2958)) < 1e-4);

    // Flush bucket via flushNow() and verify persisted powerCostPerDay uses actual 2 Sparks (not hardcoded 4!)
    svc.recordSample(stLive);
    svc.flushNow();
    const saved = JSON.parse(fs.readFileSync(histPath, "utf8"));
    assert.equal(saved.length, 1);
    assert.ok(Math.abs(saved[0].powerCostPerDay - 0.296) < 0.002, `expected 2-spark powerCostPerDay ~0.296, got ${saved[0].powerCostPerDay}`);

    // Now write a live pearl_watchdog_status.json matching scripts/pearl-watchdog.py schema
    const nowS = Math.floor(Date.now() / 1000);
    fs.writeFileSync(
      path.join(tmpDir, "pearl_watchdog_status.json"),
      JSON.stringify({
        ts: nowS,
        mode: "thermal",
        profile: "med",
        recommended_profile: "med",
        target_temp_c: 70.0,
        warn_temp_c: 70.0,
        crit_temp_c: 80.0,
        max_pct: 85,
        target_idle_pct: 45,
        effective_idle_pct: 52,
        thermal_state: "cooling",
        infer_active: false,
        hottest_spark: "spark-2",
        hottest_temp_c: 71.4,
        thermal_adjustments: 3,
        thermal_backoffs: 3,
        gateway_restarts: 1,
        last_action: "cooling -5% -> 52%",
      }),
      "utf8"
    );
    const stWd = svc.buildStatus();
    assert.equal(stWd.watchdog.online, true);
    assert.equal(stWd.watchdog.thermalState, "cooling");
    assert.equal(stWd.watchdog.hottestSpark, "spark-2");
    assert.equal(stWd.watchdog.hottestTempC, 71.4);
    assert.equal(stWd.watchdog.effectiveIdlePct, 52);
    assert.equal(stWd.watchdog.thermalBackoffs, 3);
    assert.equal(stWd.watchdog.gatewayRestarts, 1);
  } finally {
    svc.stop();
    delete process.env.PEARL_DISABLE_MARKET_FETCH;
    delete process.env.PEARL_PRICE_CACHE_PATH;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("live infer_mine read/toggle via POST /api/pearl/config, strict validation, peer sync, and idle_pct/profile preservation", async () => {
  const { tmpDir, confPath, histPath, monitors } = setupFixture({ tmac: 50.0 });
  const inferFile = path.join(tmpDir, "pearl_infer_mine");
  const pctFile = path.join(tmpDir, "pearl_idle_pct");
  const profileFile = path.join(tmpDir, "pearl_profile");
  const statsPath = path.join(tmpDir, "pearl_stats.json");

  fs.writeFileSync(profileFile, "med\n", "utf8");
  fs.writeFileSync(pctFile, "45\n", "utf8");
  fs.writeFileSync(confPath, "PEARL_ENABLE=1\nPEARL_IDLE_POWER_PCT=45\nPEARL_INFER_MINE=1\n", "utf8");

  // Initially no pearl_infer_mine file; pearl_stats.json reports infer_mine_enabled=false & layers=180
  const rawStats = JSON.parse(fs.readFileSync(statsPath, "utf8"));
  rawStats.infer_mine_enabled = false;
  rawStats.infer_layers_registered = 180;
  fs.writeFileSync(statsPath, JSON.stringify(rawStats), "utf8");

  process.env.PEARL_RUN_DIR = tmpDir;
  process.env.PEARL_CONF_PATH = confPath;
  process.env.PEARL_HISTORY_PATH = histPath;
  process.env.PEARL_DISABLE_MARKET_FETCH = "1";

  const syncedValues = [];
  const { registerPearlMiningRoutes } = await import(`../pearlMining.js?t=11-${Date.now()}`);
  const routes = {};
  const fakeApp = {
    get: (p, fn) => { routes[`GET ${p}`] = fn; },
    post: (p, fn) => { routes[`POST ${p}`] = fn; },
  };
  const svc = registerPearlMiningRoutes(fakeApp, {
    monitors,
    getSettings: () => ({}),
    syncPeerInferMine: (val) => { syncedValues.push(val); },
  });

  try {
    let statusCode = 200;
    let body = null;
    const makeRes = () => ({
      set() { return this; },
      status(c) { statusCode = c; return this; },
      json(b) { body = b; return this; },
    });

    // 1. Reads fallback from pearl_stats.json via both /api/pearl/status and /api/pearl/stats
    await routes["GET /api/pearl/stats"]({}, makeRes());
    assert.equal(statusCode, 200);
    assert.equal(body.infer_mine, false);
    assert.equal(body.inference.enabled, false);
    assert.equal(body.inference.layersRegistered, 180);
    assert.equal(body.config.inferMine, false);
    assert.equal(body.config.idlePowerPct, 45);
    assert.equal(body.config.profile, "med");

    // 2. Rejects non-boolean infer_mine values strictly with HTTP 400 and mutates nothing
    for (const bad of ["true", "false", 1, 0, null, "on", {}]) {
      statusCode = 200;
      body = null;
      routes["POST /api/pearl/config"]({ body: { infer_mine: bad } }, makeRes());
      assert.equal(statusCode, 400, `expected 400 for infer_mine=${JSON.stringify(bad)}`);
      assert.ok(body?.error);
    }
    assert.equal(fs.existsSync(inferFile), false);
    assert.deepEqual(syncedValues, []);

    // 3. Toggle infer_mine ON (true) -> writes 1, updates pearl.conf, syncs peers, preserves idle_pct & profile
    statusCode = 200;
    routes["POST /api/pearl/config"]({ body: { infer_mine: true } }, makeRes());
    assert.equal(statusCode, 200);
    assert.equal(body.infer_mine, true);
    assert.equal(body.inference.enabled, true);
    assert.equal(body.config.inferMine, true);
    assert.equal(body.config.idlePowerPct, 45);
    assert.equal(body.config.profile, "med");
    assert.equal(fs.readFileSync(inferFile, "utf8").trim(), "1");
    assert.equal(fs.readFileSync(pctFile, "utf8").trim(), "45");
    assert.equal(fs.readFileSync(profileFile, "utf8").trim(), "med");
    assert.match(fs.readFileSync(confPath, "utf8"), /^PEARL_INFER_MINE=1$/m);
    assert.deepEqual(syncedValues, [true]);

    // 4. Toggle infer_mine OFF (false) -> writes 0, updates pearl.conf, syncs peers, preserves idle_pct & profile
    statusCode = 200;
    routes["POST /api/pearl/config"]({ body: { infer_mine: false } }, makeRes());
    assert.equal(statusCode, 200);
    assert.equal(body.infer_mine, false);
    assert.equal(body.inference.enabled, false);
    assert.equal(body.config.infer_mine, false);
    assert.equal(body.config.idlePowerPct, 45);
    assert.equal(body.config.profile, "med");
    assert.equal(fs.readFileSync(inferFile, "utf8").trim(), "0");
    assert.match(fs.readFileSync(confPath, "utf8"), /^PEARL_INFER_MINE=0$/m);
    assert.deepEqual(syncedValues, [true, false]);

    // 5. Changing profile or idlePowerPct preserves pearl_infer_mine=0 untouched
    statusCode = 200;
    routes["POST /api/pearl/config"]({ body: { profile: "low" } }, makeRes());
    assert.equal(statusCode, 200);
    assert.equal(body.config.profile, "low");
    assert.equal(body.config.idlePowerPct, 20);
    assert.equal(body.infer_mine, false);
    assert.equal(fs.readFileSync(inferFile, "utf8").trim(), "0");

    statusCode = 200;
    routes["POST /api/pearl/config"]({ body: { idlePowerPct: 60 } }, makeRes());
    assert.equal(statusCode, 200);
    assert.equal(body.config.idlePowerPct, 60);
    assert.equal(body.infer_mine, false);
    assert.equal(fs.readFileSync(inferFile, "utf8").trim(), "0");
    assert.deepEqual(syncedValues, [true, false]);
  } finally {
    svc.stop();
    delete process.env.PEARL_DISABLE_MARKET_FETCH;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("idle bucket power is clamped to idle floor when idle mining is paused (pct=0) or inactive (0 T-MAC/s)", async () => {
  const { tmpDir, confPath, histPath, monitors } = setupFixture({ tmac: 0.0, gpuW: 40.0 });
  fs.writeFileSync(path.join(tmpDir, "pearl_idle_pct"), "0\n", "utf8");
  process.env.PEARL_RUN_DIR = tmpDir;
  process.env.PEARL_CONF_PATH = confPath;
  process.env.PEARL_HISTORY_PATH = histPath;
  process.env.PEARL_DISABLE_MARKET_FETCH = "1";

  const { createPearlMiningService } = await import(`../pearlMining.js?t=12-${Date.now()}`);
  const svc = createPearlMiningService({
    monitors,
    getSettings: () => ({ energyPricePerKwh: 0.145, energyCurrency: "$" }),
    fetchImpl: () => makeJsonResponse({}, false, 404),
  });
  try {
    // 2 Sparks @ 55W each = 110W LLM/benchmark load while idlePowerPct=0 and tmac=0
    const st = svc.buildStatus();
    assert.equal(st.config.idlePowerPct, 0);
    assert.equal(st.hashrate.clusterTmacS, 0);
    assert.equal(st.power.clusterGpuW, 110);

    svc.recordSample(st);
    svc.flushNow();

    const saved = JSON.parse(fs.readFileSync(histPath, "utf8"));
    assert.equal(saved.length, 1);
    // Idle floor = 2 * 12.5W = 25W -> incremental power = 0W -> $0.00/day electricity charged to idle mining
    assert.equal(saved[0].powerW, 25);
    assert.equal(saved[0].powerCostPerDay, 0);
  } finally {
    svc.stop();
    delete process.env.PEARL_DISABLE_MARKET_FETCH;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("wd.cluster_stats overrides rank0 x sparkCount when fresh & >=2 ranks, honors safety guards, and falls back when stale", async () => {
  // rank0 has tmac=40.0, inferTflops=10.0, inferCalls=100, proofsSubmitted=1, proofsAccepted=1; monitors has 2 sparks
  // Extrapolated rank0 * 2 would be: tmac=80.0, inferTflops=20.0, inferCalls=200, proofs=2/2
  const { tmpDir, confPath, histPath, monitors } = setupFixture({
    tmac: 40.0,
    inferTflops: 10.0,
    inferCalls: 100,
  });
  const wdPath = path.join(tmpDir, "pearl_watchdog_status.json");
  const pctPath = path.join(tmpDir, "pearl_idle_pct");
  const nowS = Math.floor(Date.now() / 1000);

  fs.writeFileSync(
    wdPath,
    JSON.stringify({
      ts: nowS,
      mode: "thermal",
      profile: "med",
      infer_active: false,
      hottest_spark: "spark-3",
      hottest_temp_c: 69.2,
      cluster_stats: {
        ranks_reporting: 4,
        cluster_tmac_s: 144.75,
        cluster_infer_tflops: 98.5,
        cluster_infer_calls: 412,
        cluster_infer_proofs_submitted: 19,
        cluster_infer_proofs_accepted: 17,
        per_rank_tmac_s: {
          "spark-1": 40.0,
          "spark-2": 35.5,
          "spark-3": 28.0,
          "spark-4": 41.25,
        },
      },
    }),
    "utf8"
  );

  process.env.PEARL_RUN_DIR = tmpDir;
  process.env.PEARL_CONF_PATH = confPath;
  process.env.PEARL_HISTORY_PATH = histPath;
  process.env.PEARL_DISABLE_MARKET_FETCH = "1";

  const { createPearlMiningService } = await import(`../pearlMining.js?t=13-${Date.now()}`);
  const svc = createPearlMiningService({ monitors, getSettings: () => ({}) });
  try {
    // 1. Fresh 4-rank cluster_stats overrides rank0 * sparkCount accurately
    const st = svc.buildStatus();
    assert.equal(st.hashrate.clusterTmacS, 144.75);
    assert.equal(st.hashrate.clusterTflopsS, 289.5);
    assert.equal(st.hashrate.ranksReporting, 4);
    assert.equal(st.inference.tflopsDone, 98.5);
    assert.equal(st.inference.calls, 412);
    assert.equal(st.inference.proofsSubmitted, 19);
    assert.equal(st.inference.proofsAccepted, 17);
    assert.equal(st.inference.proofsRejected, 2);

    // 2. Safety guard: wd.infer_active=true zeroes clusterTmacS even if cluster_stats.cluster_tmac_s > 0
    const wdInfer = JSON.parse(fs.readFileSync(wdPath, "utf8"));
    wdInfer.infer_active = true;
    fs.writeFileSync(wdPath, JSON.stringify(wdInfer), "utf8");
    const stInfer = svc.buildStatus();
    assert.equal(stInfer.hashrate.clusterTmacS, 0);
    assert.equal(stInfer.hashrate.clusterTflopsS, 0);
    // Inference totals still report true 4-rank sums during inference
    assert.equal(stInfer.inference.tflopsDone, 98.5);

    // 3. Safety guard: idlePowerPct === 0 zeroes clusterTmacS even if cluster_stats.cluster_tmac_s > 0
    wdInfer.infer_active = false;
    fs.writeFileSync(wdPath, JSON.stringify(wdInfer), "utf8");
    fs.writeFileSync(pctPath, "0\n", "utf8");
    const stPaused = svc.buildStatus();
    assert.equal(stPaused.hashrate.clusterTmacS, 0);
    assert.equal(stPaused.hashrate.clusterTflopsS, 0);

    // 4. Fallback to rank0 * sparkCount when watchdog status is stale (>35s)
    fs.writeFileSync(pctPath, "50\n", "utf8");
    wdInfer.ts = nowS - 60;
    fs.writeFileSync(wdPath, JSON.stringify(wdInfer), "utf8");
    const stStale = svc.buildStatus();
    assert.equal(stStale.hashrate.clusterTmacS, 80.0);
    assert.equal(stStale.inference.tflopsDone, 20.0);
    assert.equal(stStale.inference.calls, 200);
    assert.equal(stStale.inference.proofsSubmitted, 2);
    assert.equal(stStale.inference.proofsAccepted, 2);

    // 5. Fallback to rank0 * sparkCount when ranks_reporting < 2
    wdInfer.ts = nowS;
    wdInfer.cluster_stats.ranks_reporting = 1;
    fs.writeFileSync(wdPath, JSON.stringify(wdInfer), "utf8");
    const stSingle = svc.buildStatus();
    assert.equal(stSingle.hashrate.clusterTmacS, 80.0);
    assert.equal(stSingle.inference.calls, 200);
  } finally {
    svc.stop();
    delete process.env.PEARL_DISABLE_MARKET_FETCH;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
