import { execFile } from "child_process";
import fs from "fs";
import os from "os";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, "..", "..");

const HOME = os.homedir();
const RUN_DIR = process.env.PEARL_RUN_DIR || path.join(HOME, "dsgb10", "service", "run");
const STATS_PATH = path.join(RUN_DIR, "pearl_stats.json");
const GATEWAY_STATS_PATH = path.join(RUN_DIR, "pearl_gateway_stats.json");
const PCT_PATH = path.join(RUN_DIR, "pearl_idle_pct");
const PROFILE_PATH = path.join(RUN_DIR, "pearl_profile");
const INFER_MINE_PATH = path.join(RUN_DIR, "pearl_infer_mine");
const WATCHDOG_STATUS_PATH = path.join(RUN_DIR, "pearl_watchdog_status.json");
const DEFAULT_CLUSTER_HOSTS = ["spark-1", "spark-2", "spark-3", "spark-4"];
const CONF_PATH = process.env.PEARL_CONF_PATH || path.join(HOME, "code", "fp8dgx4", "scripts", "pearl.conf");
const HISTORY_PATH = process.env.PEARL_HISTORY_PATH || path.join(ROOT, "config", "pearl-mining-history.json");
const PRICE_30D_CACHE_PATH =
  process.env.PEARL_PRICE_CACHE_PATH ||
  (process.env.PEARL_HISTORY_PATH
    ? path.join(path.dirname(HISTORY_PATH), "pearl-price-30d.json")
    : path.join(ROOT, "config", "pearl-price-30d.json"));

const IDLE_PROFILES = {
  off: {
    key: "off",
    label: "Off",
    pct: 0,
    targetTempC: 0,
    warnTempC: 0,
    critTempC: 82,
    maxPct: 0,
    recommended: false,
    impact: "Inference PoUW only (idle mining off)",
  },
  low: {
    key: "low",
    label: "Low",
    pct: 20,
    targetTempC: 62,
    warnTempC: 62,
    critTempC: 74,
    maxPct: 50,
    recommended: false,
    impact: "Cool & whisper-quiet — auto-tunes power to hold <= 62°C",
  },
  med: {
    key: "med",
    label: "Med",
    pct: 45,
    targetTempC: 70,
    warnTempC: 70,
    critTempC: 80,
    maxPct: 85,
    recommended: true,
    impact: "Recommended sweet spot — auto-tunes power to hold <= 70°C",
  },
  high: {
    key: "high",
    label: "High",
    pct: 75,
    targetTempC: 78,
    warnTempC: 78,
    critTempC: 84,
    maxPct: 100,
    recommended: false,
    impact: "Max safe hashrate — auto-tunes power up to 100% at <= 78°C",
  },
};

// Consensus Pearl target block time = 3m14s = 194 seconds -> 445.3608 blocks/day
const PEARL_BLOCK_TIME_S = 194.0;
const BLOCKS_PER_DAY = 86400.0 / PEARL_BLOCK_TIME_S;
const MARKET_TTL_MS = 60_000;
export const PRICE_30D_TTL_MS = 6 * 60 * 60 * 1000; // Refresh 30-day average PRL price every 6 hours
const DEFAULT_CMC_ID = 41876;
const LIVE_HISTORY_MAX = 360; // 30 minutes at 5s cadence
const BUCKET_MS = 5 * 60 * 1000; // 5-minute persistent buckets
const HISTORY_5M_MAX = 8640; // 30 full days at 5m cadence
const PEAK_CLUSTER_TMAC_S = 296.4; // Measured live v0.3.0 4x DGX Spark 2-stream ping-pong V3 peak (~296.4 T-MAC/s)
const IDLE_BASE_W_PER_SPARK = 12.5; // Measured 4x DGX Spark 0%-mining idle floor (~50W cluster = 12.5W/Spark)
const DEFAULT_KWH_PRICE = 0.145; // 14.5 cents/kWh local electric default
// Optional env override (PEARL_EXCLUDE_PAYOUT_THRESHOLD) to exclude large one-off legacy payouts from displayed mining earnings (0 = disabled)
const EXCLUDED_LEGACY_PAYOUT_THRESHOLD_PRL = Number(process.env.PEARL_EXCLUDE_PAYOUT_THRESHOLD || 0);

function readJsonSafe(filePath) {
  try {
    if (!fs.existsSync(filePath)) return null;
    return JSON.parse(fs.readFileSync(filePath, "utf8"));
  } catch {
    return null;
  }
}

function writeJsonAtomic(filePath, obj) {
  try {
    fs.mkdirSync(path.dirname(filePath), { recursive: true });
    const tmp = `${filePath}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(obj), "utf8");
    fs.renameSync(tmp, filePath);
  } catch {
    // Non-fatal
  }
}

function readIdlePct(fallback = 20) {
  try {
    if (!fs.existsSync(PCT_PATH)) return fallback;
    const raw = fs.readFileSync(PCT_PATH, "utf8").trim();
    if (!raw) return fallback;
    if (/^max$/i.test(raw)) return 100;
    const n = Number(raw);
    if (!Number.isFinite(n)) return fallback;
    return Math.max(0, Math.min(100, Math.round(n * 10) / 10));
  } catch {
    return fallback;
  }
}

function getMtimeMs(filePath) {
  try {
    return fs.existsSync(filePath) ? fs.statSync(filePath).mtimeMs : 0;
  } catch {
    return 0;
  }
}

function readIdleProfile(fallbackPct = 45) {
  try {
    if (fs.existsSync(PROFILE_PATH)) {
      const raw = fs.readFileSync(PROFILE_PATH, "utf8").trim().toLowerCase();
      if (raw && IDLE_PROFILES[raw]) return raw;
    }
  } catch {
    // ignore
  }
  if (fallbackPct <= 0) return "off";
  if (fallbackPct <= 25) return "low";
  if (fallbackPct <= 60) return "med";
  return "high";
}

function writeIdleProfile(profileKey) {
  const key = String(profileKey || "").trim().toLowerCase();
  const prof = IDLE_PROFILES[key];
  if (!prof) throw new Error("profile must be one of: off, low, med, high");
  fs.mkdirSync(RUN_DIR, { recursive: true });
  // Write seed pct first, then profile file so watchdog always locks into thermal mode
  writeIdlePct(prof.pct);
  const ptmp = `${PROFILE_PATH}.tmp`;
  fs.writeFileSync(ptmp, `${key}\n`, "utf8");
  fs.renameSync(ptmp, PROFILE_PATH);
  return prof;
}

function writeIdlePct(pct) {
  const clamped = Math.max(0, Math.min(100, Math.round(Number(pct) * 10) / 10));
  fs.mkdirSync(RUN_DIR, { recursive: true });
  const tmp = `${PCT_PATH}.tmp`;
  fs.writeFileSync(tmp, `${clamped}\n`, "utf8");
  fs.renameSync(tmp, PCT_PATH);

  // Also persist to pearl.conf if present so cluster restarts preserve the user's chosen %
  try {
    if (fs.existsSync(CONF_PATH)) {
      const text = fs.readFileSync(CONF_PATH, "utf8");
      const updated = /^PEARL_IDLE_POWER_PCT=.*/m.test(text)
        ? text.replace(/^PEARL_IDLE_POWER_PCT=.*/m, `PEARL_IDLE_POWER_PCT=${clamped}`)
        : `${text.trimEnd()}\nPEARL_IDLE_POWER_PCT=${clamped}\n`;
      const ctmp = `${CONF_PATH}.tmp`;
      fs.writeFileSync(ctmp, updated, "utf8");
      fs.renameSync(ctmp, CONF_PATH);
    }
  } catch {
    // Non-fatal: live file is already updated
  }
  return clamped;
}

function readInferMine(fallback = true) {
  try {
    if (!fs.existsSync(INFER_MINE_PATH)) return fallback;
    const raw = fs.readFileSync(INFER_MINE_PATH, "utf8").trim().toLowerCase();
    if (!raw) return fallback;
    if (raw === "0" || raw === "false" || raw === "off") return false;
    if (raw === "1" || raw === "true" || raw === "on") return true;
    return fallback;
  } catch {
    return fallback;
  }
}

function resolvePeerHosts() {
  const localHost = os.hostname().split(".")[0].toLowerCase();
  const envHosts = process.env.PEARL_PEER_HOSTS;
  const rawList =
    envHosts !== undefined
      ? envHosts.split(",").map((s) => s.trim()).filter(Boolean)
      : DEFAULT_CLUSTER_HOSTS;
  return rawList.filter((h) => /^[a-zA-Z0-9._-]+$/.test(h) && h.split(".")[0].toLowerCase() !== localHost);
}

function defaultSyncPeerInferMine(enabled) {
  if (process.env.PEARL_DISABLE_PEER_SYNC === "1") return [];
  // Avoid SSHing to live cluster nodes during isolated unit tests unless PEARL_PEER_HOSTS is explicitly set
  if (process.env.PEARL_RUN_DIR && process.env.PEARL_PEER_HOSTS === undefined) return [];
  const val = enabled ? "1" : "0";
  const remoteCmd =
    `mkdir -p ~/dsgb10/service/run && printf '%s\\n' '${val}' > ~/dsgb10/service/run/pearl_infer_mine.tmp ` +
    `&& mv -f ~/dsgb10/service/run/pearl_infer_mine.tmp ~/dsgb10/service/run/pearl_infer_mine`;
  const peers = resolvePeerHosts();
  for (const host of peers) {
    try {
      const child = execFile(
        "ssh",
        ["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", host, remoteCmd],
        { timeout: 5000 },
        () => {
          // Best-effort non-blocking propagation to peer Sparks
        }
      );
      child.unref?.();
    } catch {
      // Non-fatal
    }
  }
  return peers;
}

function writeInferMine(enabled, syncPeerFn = defaultSyncPeerInferMine) {
  if (typeof enabled !== "boolean") {
    throw new Error("infer_mine must be a boolean (true or false)");
  }
  const val = enabled ? "1" : "0";
  fs.mkdirSync(RUN_DIR, { recursive: true });
  const tmp = `${INFER_MINE_PATH}.tmp`;
  fs.writeFileSync(tmp, `${val}\n`, "utf8");
  fs.renameSync(tmp, INFER_MINE_PATH);

  // Also persist to pearl.conf if present so cluster restarts preserve the user's toggle
  try {
    if (fs.existsSync(CONF_PATH)) {
      const text = fs.readFileSync(CONF_PATH, "utf8");
      const updated = /^PEARL_INFER_MINE=.*/m.test(text)
        ? text.replace(/^PEARL_INFER_MINE=.*/m, `PEARL_INFER_MINE=${val}`)
        : `${text.trimEnd()}\nPEARL_INFER_MINE=${val}\n`;
      const ctmp = `${CONF_PATH}.tmp`;
      fs.writeFileSync(ctmp, updated, "utf8");
      fs.renameSync(ctmp, CONF_PATH);
    }
  } catch {
    // Non-fatal: live file is already updated
  }

  if (typeof syncPeerFn === "function") {
    try {
      syncPeerFn(enabled);
    } catch {
      // Non-fatal: local Spark is already updated
    }
  }
  return enabled;
}

function loadPersisted5m() {
  const raw = readJsonSafe(HISTORY_PATH);
  if (!Array.isArray(raw)) return [];
  const byTs = new Map();
  for (const b of raw) {
    if (b && Number.isFinite(b.ts) && Number.isFinite(b.tmacS)) {
      byTs.set(b.ts, b);
    }
  }
  return Array.from(byTs.values())
    .sort((a, b) => a.ts - b.ts)
    .slice(-HISTORY_5M_MAX);
}

function safeDelta(start, end) {
  if (start == null || !Number.isFinite(end)) return 0;
  // Counter-reset resilience across dsgb10_rank or gateway restarts
  return end >= start ? end - start : Math.max(0, end);
}

function utcDateFromSec(tsSec) {
  return new Date(tsSec * 1000).toISOString().slice(0, 10);
}

function summarize30dSeries(pairs, source) {
  const cleaned = [];
  for (const [tsRaw, priceRaw] of pairs) {
    const ts = Math.floor(Number(tsRaw));
    const price = Number(priceRaw);
    if (Number.isFinite(ts) && ts > 0 && Number.isFinite(price) && price > 0) {
      cleaned.push([ts, price]);
    }
  }
  if (cleaned.length === 0) return null;
  cleaned.sort((a, b) => a[0] - b[0]);

  let sum = 0;
  let minUsd = Infinity;
  let maxUsd = -Infinity;
  const sortedPrices = [];
  for (const [, p] of cleaned) {
    sum += p;
    if (p < minUsd) minUsd = p;
    if (p > maxUsd) maxUsd = p;
    sortedPrices.push(p);
  }
  sortedPrices.sort((a, b) => a - b);
  const mid = Math.floor(sortedPrices.length / 2);
  const medianUsd =
    sortedPrices.length % 2 === 1
      ? sortedPrices[mid]
      : (sortedPrices[mid - 1] + sortedPrices[mid]) / 2;

  const avgUsd = sum / cleaned.length;
  const startDate = utcDateFromSec(cleaned[0][0]);
  const endDate = utcDateFromSec(cleaned[cleaned.length - 1][0]);

  return {
    avgUsd: Math.round(avgUsd * 1e6) / 1e6,
    medianUsd: Math.round(medianUsd * 1e6) / 1e6,
    minUsd: Math.round(minUsd * 1e6) / 1e6,
    maxUsd: Math.round(maxUsd * 1e6) / 1e6,
    samples: cleaned.length,
    windowDays: 30,
    startDate,
    endDate,
    windowRange: `${startDate}..${endDate}`,
    source,
  };
}

export function parseCmc30dChart(payload) {
  const points = payload?.data?.points;
  if (!points || typeof points !== "object") return null;
  const pairs = [];
  for (const [tsKey, entry] of Object.entries(points)) {
    const vec = Array.isArray(entry?.v) && entry.v.length > 0 ? entry.v : entry?.c;
    if (!Array.isArray(vec) || vec.length === 0) continue;
    pairs.push([Number(tsKey), Number(vec[0])]);
  }
  return summarize30dSeries(pairs, "CoinMarketCap (30d avg)");
}

export function parseCoinGecko30dChart(payload) {
  const prices = payload?.prices;
  if (!Array.isArray(prices) || prices.length === 0) return null;
  const pairs = [];
  for (const row of prices) {
    if (!Array.isArray(row) || row.length < 2) continue;
    pairs.push([Math.floor(Number(row[0]) / 1000), Number(row[1])]);
  }
  return summarize30dSeries(pairs, "CoinGecko (30d avg)");
}

function loadPersisted30dPrice() {
  const raw = readJsonSafe(PRICE_30D_CACHE_PATH);
  if (!raw || typeof raw !== "object") return null;
  // Support both sparkDash's camelCase cache and scripts/fetch_prl_price.py's schema_version=1 snapshot
  const p30 = raw.price_30d && typeof raw.price_30d === "object" ? raw.price_30d : null;
  const avg = Number(raw.avgUsd ?? p30?.avg_usd);
  if (!Number.isFinite(avg) || avg <= 0) return null;
  const optNum = (a, b) => {
    const v = a ?? b;
    const n = Number(v);
    return v !== undefined && v !== null && Number.isFinite(n) ? n : null;
  };
  const winRangeRaw = raw.windowRange ?? p30?.window_range;
  const startDate = p30?.start_date;
  const endDate = p30?.end_date;
  const windowRange =
    typeof winRangeRaw === "string" && winRangeRaw
      ? winRangeRaw
      : typeof startDate === "string" && startDate && typeof endDate === "string" && endDate
        ? `${startDate}..${endDate}`
        : null;
  const sourceRaw = raw.source ?? p30?.source;
  const fetchedAtRaw =
    raw.fetchedAt !== undefined && raw.fetchedAt !== null
      ? Number(raw.fetchedAt)
      : raw.fetched_at_ts !== undefined && raw.fetched_at_ts !== null
        ? Number(raw.fetched_at_ts) * 1000
        : 0;
  const cmcIdRaw = Number(raw.cmcId ?? p30?.cmc_id);
  return {
    avgUsd: avg,
    medianUsd: optNum(raw.medianUsd, p30?.median_usd),
    minUsd: optNum(raw.minUsd, p30?.min_usd),
    maxUsd: optNum(raw.maxUsd, p30?.max_usd),
    samples: optNum(raw.samples, p30?.samples),
    windowDays: optNum(raw.windowDays, p30?.window_days) ?? 30,
    windowRange,
    source: typeof sourceRaw === "string" && sourceRaw ? sourceRaw : "CoinMarketCap (30d avg)",
    fetchedAt: Number.isFinite(fetchedAtRaw) ? fetchedAtRaw : 0,
    cmcId: Number.isFinite(cmcIdRaw) && cmcIdRaw > 0 ? cmcIdRaw : DEFAULT_CMC_ID,
  };
}

export function createPearlMiningService({ monitors, getSettings, fetchImpl, syncPeerInferMine } = {}) {
  const doFetch = fetchImpl || globalThis.fetch;
  const doSyncPeerInferMine = syncPeerInferMine || defaultSyncPeerInferMine;
  const history = []; // live 5s points (last 30m)
  const history5m = loadPersisted5m(); // persistent 5m buckets (up to 30d)
  let prevLiveTs = 0;
  let prevLiveInferTflops = null;
  let prevLiveInferCalls = null;
  let prevLiveIdleIters = null;
  let lastInferActivityTs = 0;
  let lastIdleActivityTs = 0;
  let lastSparkCount = 4;

  // Current in-progress 5-minute accumulator
  let bucket = {
    startTs: Math.floor(Date.now() / BUCKET_MS) * BUCKET_MS,
    count: 0,
    sumTmac: 0,
    sumPowerW: 0,
    sumPct: 0,
    startShares: null,
    endShares: 0,
    startInferTflops: null,
    endInferTflops: 0,
    startInferCalls: null,
    endInferCalls: 0,
    startInferProofs: null,
    endInferProofs: 0,
  };

  const cached30d = loadPersisted30dPrice();
  const market = {
    fetchedAt: 0,
    fetching: false,
    cmcId: cached30d?.cmcId ?? DEFAULT_CMC_ID,
    networkHashrateMacS: null,
    networkDifficulty: null,
    networkHeight: null,
    blockRewardPrl: null,
    activeWorkers: null,
    poolShareOfNetwork: null,
    payoutMinPrl: 1,
    payoutSchedule: "every 2 hours",
    // Active valuation price used for estimates: 30d avg when available, else spot
    prlPriceUsd: cached30d?.avgUsd ?? null,
    prlPrice30dAvgUsd: cached30d?.avgUsd ?? null,
    prlPrice30dMedianUsd: cached30d?.medianUsd ?? null,
    prlPrice30dMinUsd: cached30d?.minUsd ?? null,
    prlPrice30dMaxUsd: cached30d?.maxUsd ?? null,
    prlPrice30dSamples: cached30d?.samples ?? null,
    prlPrice30dFetchedAt: cached30d?.fetchedAt ?? 0,
    prlPrice30dSource: cached30d?.source ?? null,
    prlPriceSpotUsd: null,
    prlPriceSpotSource: null,
    prlPriceWindowDays: cached30d?.windowDays ?? 30,
    prlPriceWindowRange: cached30d?.windowRange ?? null,
    prlPriceBasis: cached30d?.avgUsd ? "30d_avg" : null,
    prlPriceChange24h: null,
    prlPriceSource: cached30d?.avgUsd ? cached30d.source : null,
    error: null,
  };

  function syncActivePrlPrice() {
    if (Number.isFinite(market.prlPrice30dAvgUsd) && market.prlPrice30dAvgUsd > 0) {
      market.prlPriceUsd = market.prlPrice30dAvgUsd;
      market.prlPriceBasis = "30d_avg";
      market.prlPriceSource = market.prlPrice30dSource || "CoinMarketCap (30d avg)";
    } else if (Number.isFinite(market.prlPriceSpotUsd) && market.prlPriceSpotUsd > 0) {
      market.prlPriceUsd = market.prlPriceSpotUsd;
      market.prlPriceBasis = "spot";
      market.prlPriceSource = market.prlPriceSpotSource || "CoinMarketCap";
    } else {
      market.prlPriceUsd = null;
      market.prlPriceBasis = null;
    }
  }

  const account = {
    fetchedAt: 0,
    owedPrl: null,
    pendingPrl: null,
    paidPrl: null,
    excludedLegacyPrl: 0,
    hashrate1hTmac: null,
    hashrate24hTmac: null,
    workersOnline: null,
    lastShareIso: null,
  };

  function getWalletAddress() {
    const gw = readJsonSafe(GATEWAY_STATS_PATH);
    if (gw?.wallet) return gw.wallet;
    const r0 = readJsonSafe(STATS_PATH);
    if (r0?.wallet) return r0.wallet;
    return "";
  }

  async function refreshMarket(force = false, opts = {}) {
    const now = Date.now();
    if (market.fetching) return;
    const force30d = Boolean(opts?.force30d);
    const chartStale =
      force30d || !market.prlPrice30dAvgUsd || now - market.prlPrice30dFetchedAt >= PRICE_30D_TTL_MS;
    if (
      !force &&
      !force30d &&
      now - market.fetchedAt < MARKET_TTL_MS &&
      market.networkHashrateMacS &&
      market.prlPriceUsd &&
      (!market.prlPrice30dAvgUsd || !chartStale)
    ) {
      return;
    }
    market.fetching = true;
    try {
      const wallet = getWalletAddress();
      const [perynRes, cmcRes, cbRes, acctRes] = await Promise.allSettled([
        doFetch("https://peryn.ai/api/live", {
          headers: { "User-Agent": "Mozilla/5.0 sparkDash-pearl/1.0", Accept: "application/json" },
          signal: AbortSignal.timeout(8000),
        }).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`Peryn HTTP ${r.status}`)))),
        doFetch("https://api.coinmarketcap.com/data-api/v3/cryptocurrency/detail/lite?slug=pearlresearch", {
          headers: { "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36", Accept: "application/json" },
          signal: AbortSignal.timeout(8000),
        }).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`CMC HTTP ${r.status}`)))),
        doFetch("https://api.coinbase.com/v2/prices/PEARL-USD/spot", {
          headers: { "User-Agent": "Mozilla/5.0 sparkDash-pearl/1.0", Accept: "application/json" },
          signal: AbortSignal.timeout(8000),
        }).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`Coinbase HTTP ${r.status}`)))),
        wallet
          ? doFetch(`https://app.peryn.ai/api/v1/miner/${encodeURIComponent(wallet)}`, {
              headers: { "User-Agent": "Mozilla/5.0 sparkDash-pearl/1.0", Accept: "application/json" },
              signal: AbortSignal.timeout(8000),
            }).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`Peryn miner HTTP ${r.status}`))))
          : Promise.resolve(null),
      ]);

      if (perynRes.status === "fulfilled" && perynRes.value?.pool) {
        const p = perynRes.value.pool;
        if (Number.isFinite(p.networkHashrate)) market.networkHashrateMacS = p.networkHashrate;
        if (Number.isFinite(p.networkDifficulty)) market.networkDifficulty = p.networkDifficulty;
        if (Number.isFinite(p.networkHeight)) market.networkHeight = p.networkHeight;
        if (Number.isFinite(p.blockRewardPrl)) market.blockRewardPrl = p.blockRewardPrl;
        if (Number.isFinite(p.activeWorkersLastHour)) market.activeWorkers = p.activeWorkersLastHour;
        if (Number.isFinite(p.shareOfNetwork)) market.poolShareOfNetwork = p.shareOfNetwork;
        if (p.payout?.minPrl) market.payoutMinPrl = p.payout.minPrl;
        if (p.payout?.schedule) market.payoutSchedule = p.payout.schedule;
        market.error = null;
      } else if (perynRes.status === "rejected") {
        market.error = String(perynRes.reason?.message || perynRes.reason || "Peryn fetch failed");
      }

      // Pearl Research ($PRL) live spot price: CoinMarketCap (pearlresearch) primary, Coinbase PEARL-USD fallback
      const cmcData = cmcRes.status === "fulfilled" ? cmcRes.value?.data : null;
      const cmcIdNum = Number(cmcData?.id);
      if (Number.isInteger(cmcIdNum) && cmcIdNum > 0) {
        market.cmcId = cmcIdNum;
      }
      const cmcStats = cmcData?.statistics ?? null;
      const cmcPrice = Number(cmcStats?.price);
      const cbPrice = cbRes.status === "fulfilled" ? Number(cbRes.value?.data?.amount) : NaN;
      if (Number.isFinite(cmcPrice) && cmcPrice > 0) {
        market.prlPriceSpotUsd = cmcPrice;
        market.prlPriceSpotSource = "CoinMarketCap";
        market.prlPriceChange24h = Number.isFinite(Number(cmcStats?.priceChangePercentage24h))
          ? Number(cmcStats.priceChangePercentage24h)
          : null;
      } else if (Number.isFinite(cbPrice) && cbPrice > 0) {
        market.prlPriceSpotUsd = cbPrice;
        market.prlPriceSpotSource = "Coinbase";
      }

      // 30-day average PRL price: refreshed every 6 hours (CMC detail/chart range=1M primary, CoinGecko 30d fallback)
      if (chartStale) {
        let summary30d = null;
        try {
          const chartUrl = `https://api.coinmarketcap.com/data-api/v3/cryptocurrency/detail/chart?id=${market.cmcId}&range=1M`;
          const chartResp = await doFetch(chartUrl, {
            headers: { "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36", Accept: "application/json" },
            signal: AbortSignal.timeout(10000),
          });
          if (chartResp.ok) {
            summary30d = parseCmc30dChart(await chartResp.json());
          }
        } catch {
          // Fall through to CoinGecko fallback
        }

        if (!summary30d) {
          try {
            const cgResp = await doFetch(
              "https://api.coingecko.com/api/v3/coins/pearl-2/market_chart?vs_currency=usd&days=30",
              {
                headers: { "User-Agent": "Mozilla/5.0 sparkDash-pearl/1.0", Accept: "application/json" },
                signal: AbortSignal.timeout(10000),
              }
            );
            if (cgResp.ok) {
              summary30d = parseCoinGecko30dChart(await cgResp.json());
            }
          } catch {
            // Keep prior cached 30d avg or fall back to live spot
          }
        }

        if (summary30d) {
          market.prlPrice30dAvgUsd = summary30d.avgUsd;
          market.prlPrice30dMedianUsd = summary30d.medianUsd;
          market.prlPrice30dMinUsd = summary30d.minUsd;
          market.prlPrice30dMaxUsd = summary30d.maxUsd;
          market.prlPrice30dSamples = summary30d.samples;
          market.prlPriceWindowDays = summary30d.windowDays;
          market.prlPriceWindowRange = summary30d.windowRange;
          market.prlPrice30dSource = summary30d.source;
          market.prlPrice30dFetchedAt = Date.now();
          writeJsonAtomic(PRICE_30D_CACHE_PATH, {
            ...summary30d,
            cmcId: market.cmcId,
            fetchedAt: market.prlPrice30dFetchedAt,
          });
        }
      }

      syncActivePrlPrice();

      if (acctRes.status === "fulfilled" && acctRes.value && typeof acctRes.value === "object") {
        const a = acctRes.value;
        const bal = a.balance || {};
        const owed = Number(bal.owedPrl);
        const pending = Number(bal.pendingPrl);
        const rawPaid = Number(bal.paidPrl);
        if (Number.isFinite(owed)) account.owedPrl = owed;
        if (Number.isFinite(pending)) account.pendingPrl = pending;

        // Optional filter for large one-off legacy payouts when PEARL_EXCLUDE_PAYOUT_THRESHOLD > 0
        let excluded = 0;
        if (EXCLUDED_LEGACY_PAYOUT_THRESHOLD_PRL > 0 && Array.isArray(a.payouts)) {
          for (const po of a.payouts) {
            const amt = Number(po?.amountPrl);
            if (Number.isFinite(amt) && amt >= EXCLUDED_LEGACY_PAYOUT_THRESHOLD_PRL) {
              excluded += amt;
            }
          }
        }
        account.excludedLegacyPrl = excluded;
        if (Number.isFinite(rawPaid)) {
          account.paidPrl = Math.max(0, Math.round((rawPaid - excluded) * 1e8) / 1e8);
        }

        if (Number.isFinite(Number(a.hashrate1h))) account.hashrate1hTmac = Number(a.hashrate1h) / 1e12;
        if (Number.isFinite(Number(a.hashrate24h))) account.hashrate24hTmac = Number(a.hashrate24h) / 1e12;
        if (Number.isFinite(Number(a.workersOnline))) account.workersOnline = Number(a.workersOnline);
        const w0 = Array.isArray(a.workers) ? a.workers[0] : null;
        if (w0?.lastShare) account.lastShareIso = w0.lastShare;
        account.fetchedAt = Date.now();
      }

      market.fetchedAt = Date.now();
    } finally {
      market.fetching = false;
    }
  }

  function collectFleetGpuPower() {
    let totalW = 0;
    let count = 0;
    let maxTempC = 0;
    const nodes = [];
    if (monitors && typeof monitors.values === "function") {
      for (const m of monitors.values()) {
        try {
          const snap =
            typeof m.snapshot === "function"
              ? m.snapshot()
              : typeof m.getSnapshot === "function"
                ? m.getSnapshot()
                : m.snapshot;
          if (!snap) continue;
          const gpu = snap.metrics?.gpu;
          const w = Number(gpu?.power?.draw);
          if (Number.isFinite(w)) {
            totalW += w;
            count += 1;
          }
          const tC = Number(gpu?.temperature);
          const tempRounded = Number.isFinite(tC) ? Math.round(tC * 10) / 10 : null;
          if (tempRounded !== null && tempRounded > maxTempC) {
            maxTempC = tempRounded;
          }
          nodes.push({
            id: snap.id,
            name: snap.name || snap.id,
            online: Boolean(snap.online),
            powerW: Number.isFinite(w) ? Math.round(w * 100) / 100 : null,
            tempC: tempRounded,
            utilPct: Number.isFinite(Number(gpu?.usage)) ? Math.round(Number(gpu.usage)) : null,
          });
        } catch {
          // skip
        }
      }
    }
    return { totalW: Math.round(totalW * 10) / 10, count, nodes, maxTempC };
  }

  function resolveKwhPrice() {
    const settings = typeof getSettings === "function" ? getSettings() : {};
    const raw = Number(settings?.energyPricePerKwh);
    const kwhPrice = Number.isFinite(raw) && raw > 0 ? raw : DEFAULT_KWH_PRICE;
    const currency = settings?.energyCurrency || "$";
    return { kwhPrice, currency };
  }

  function computeEarnings(clusterTmacS, totalGpuPowerW, sparkCount) {
    const netMacS = market.networkHashrateMacS;
    const blockReward = market.blockRewardPrl;
    // Primary valuation basis: 30-day average PRL price; fall back to live spot only if 30d avg unavailable
    const prlUsd =
      Number.isFinite(market.prlPrice30dAvgUsd) && market.prlPrice30dAvgUsd > 0
        ? market.prlPrice30dAvgUsd
        : Number.isFinite(market.prlPriceSpotUsd) && market.prlPriceSpotUsd > 0
          ? market.prlPriceSpotUsd
          : market.prlPriceUsd;
    const { kwhPrice, currency } = resolveKwhPrice();

    let prlPerHour = null;
    let prlPerDay = null;
    let prlPerMonth = null;
    let usdPerDay = null;
    let usdPerMonth = null;
    let networkSharePct = null;

    if (Number.isFinite(netMacS) && netMacS > 0 && Number.isFinite(blockReward) && blockReward > 0) {
      const share = (Math.max(0, clusterTmacS) * 1e12) / netMacS;
      networkSharePct = share * 100;
      const dailyNetPrl = BLOCKS_PER_DAY * blockReward;
      prlPerDay = share * dailyNetPrl;
      prlPerHour = prlPerDay / 24.0;
      prlPerMonth = prlPerDay * 30.0;
      if (Number.isFinite(prlUsd) && prlUsd > 0) {
        usdPerDay = prlPerDay * prlUsd;
        usdPerMonth = prlPerMonth * prlUsd;
      }
    }

    const nSparks = Math.max(1, sparkCount || 4);
    const incrementalMiningW = Math.max(0, totalGpuPowerW - nSparks * IDLE_BASE_W_PER_SPARK);
    const miningKwhPerDay = (incrementalMiningW * 24) / 1000;
    const totalKwhPerDay = (totalGpuPowerW * 24) / 1000;
    const powerCostPerDay = miningKwhPerDay * kwhPrice;
    const powerCostPerMonth = powerCostPerDay * 30.0;
    const totalPowerCostPerDay = totalKwhPerDay * kwhPrice;
    const totalPowerCostPerMonth = totalPowerCostPerDay * 30.0;
    const isUsd = currency === "USD" || currency === "$";
    const netUsdPerDay = usdPerDay !== null && isUsd ? usdPerDay - powerCostPerDay : null;
    const netUsdPerMonth = usdPerMonth !== null && isUsd ? usdPerMonth - powerCostPerMonth : null;
    const netTotalPowerUsdPerDay = usdPerDay !== null && isUsd ? usdPerDay - totalPowerCostPerDay : null;

    return {
      prlPerHour,
      prlPerDay,
      prlPerMonth,
      usdPerDay,
      usdPerMonth,
      networkSharePct,
      prlPriceUsd: prlUsd,
      prlPrice30dAvgUsd: market.prlPrice30dAvgUsd,
      prlPriceSpotUsd: market.prlPriceSpotUsd,
      prlPriceWindowDays: market.prlPriceWindowDays,
      prlPriceWindowRange: market.prlPriceWindowRange,
      prlPriceBasis: market.prlPriceBasis,
      incrementalMiningW: Math.round(incrementalMiningW * 10) / 10,
      miningKwhPerDay: Math.round(miningKwhPerDay * 100) / 100,
      totalKwhPerDay: Math.round(totalKwhPerDay * 100) / 100,
      energyPricePerKwh: kwhPrice,
      energyCurrency: currency,
      powerCostPerDay,
      powerCostPerMonth,
      totalPowerCostPerDay,
      totalPowerCostPerMonth,
      netUsdPerDay,
      netUsdPerMonth,
      netTotalPowerUsdPerDay,
    };
  }

  function makeBucketRecord(
    ts,
    avgTmacS,
    avgPowerW,
    avgPct,
    sharesAccepted,
    sharesDelta,
    inferCalls,
    inferCallsDelta,
    inferTflopsDelta,
    inferProofsDelta,
    sparkCount
  ) {
    const e = computeEarnings(avgTmacS, avgPowerW, sparkCount);
    const estPrlEarned = e.prlPerDay != null ? e.prlPerDay * (BUCKET_MS / 86_400_000) : null;
    const bucketSec = BUCKET_MS / 1000.0;
    const inferTflopsS = Math.max(0, inferTflopsDelta) / bucketSec;
    return {
      ts,
      tmacS: Math.round(avgTmacS * 100) / 100,
      inferTflopsS: Math.round(inferTflopsS * 10000) / 10000,
      powerW: Math.round(avgPowerW * 10) / 10,
      pct: Math.round(avgPct * 10) / 10,
      accepted: sharesAccepted,
      sharesDelta: Math.max(0, sharesDelta),
      inferCalls,
      inferCallsDelta: Math.max(0, inferCallsDelta),
      inferTflopsDelta: Math.round(Math.max(0, inferTflopsDelta) * 1000) / 1000,
      inferProofsDelta: Math.max(0, inferProofsDelta),
      prlPriceUsd: market.prlPriceUsd,
      estPrlEarned: estPrlEarned != null ? Math.round(estPrlEarned * 1e5) / 1e5 : null,
      prlPerDay: e.prlPerDay != null ? Math.round(e.prlPerDay * 1000) / 1000 : null,
      usdPerDay: e.usdPerDay != null ? Math.round(e.usdPerDay * 1000) / 1000 : null,
      powerCostPerDay: e.powerCostPerDay != null ? Math.round(e.powerCostPerDay * 1000) / 1000 : null,
      netUsdPerDay: e.netUsdPerDay != null ? Math.round(e.netUsdPerDay * 1000) / 1000 : null,
    };
  }

  function buildHorizonRow(key, label, periodMs, points, fallback, sparkCount, bootInfer) {
    const now = Date.now();
    const subset = points.filter((p) => p.ts >= now - periodMs);
    const n = subset.length;
    const periodDays = periodMs / 86_400_000;
    const coveredHours = (n * BUCKET_MS) / 3_600_000;

    const avgIdleTmacS = n > 0 ? subset.reduce((a, p) => a + p.tmacS, 0) / n : fallback.tmacS;
    const avgPowerW = n > 0 ? subset.reduce((a, p) => a + p.powerW, 0) / n : fallback.powerW;
    const sharesDelta = n > 0 ? subset.reduce((a, p) => a + (p.sharesDelta || 0), 0) : 0;

    // Inference FP8 totals & average rate across the tracked span in this window
    const bucketInferTflops = subset.reduce((a, p) => a + (p.inferTflopsDelta || 0), 0);
    const bucketInferCalls = subset.reduce((a, p) => a + (p.inferCallsDelta || 0), 0);
    const inferTflops = bucketInferTflops > 0 ? bucketInferTflops : (key !== "m5" ? bootInfer.tflops : 0);
    const inferCalls = bucketInferCalls > 0 ? bucketInferCalls : (key !== "m5" ? bootInfer.calls : 0);
    const trackedSec = Math.max(BUCKET_MS / 1000, n * (BUCKET_MS / 1000));
    const avgInferTflopsS = inferTflops / trackedSec;

    // Project idle & inference over this exact horizon duration (5m, 60m, 1d, 30d)
    const e = computeEarnings(avgIdleTmacS, avgPowerW, sparkCount);
    const projPrl = e.prlPerDay != null ? e.prlPerDay * periodDays : null;
    const projGrossUsd = e.usdPerDay != null ? e.usdPerDay * periodDays : null;
    const projElecUsd = e.powerCostPerDay != null ? e.powerCostPerDay * periodDays : null;
    const projNetUsd = e.netUsdPerDay != null ? e.netUsdPerDay * periodDays : null;

    const earnedDays = (n * BUCKET_MS) / 86_400_000;
    const actualEstPrl = e.prlPerDay != null && n > 0 ? e.prlPerDay * earnedDays : null;
    const actualEstUsd = actualEstPrl != null && market.prlPriceUsd != null ? actualEstPrl * market.prlPriceUsd : null;

    return {
      key,
      label,
      periodDays,
      samples: n,
      coveredHours: Math.round(coveredHours * 100) / 100,
      idle: {
        avgTmacS: Math.round(avgIdleTmacS * 100) / 100,
        avgTflopsS: Math.round(avgIdleTmacS * 2 * 100) / 100,
        avgPowerW: Math.round(avgPowerW * 10) / 10,
        sharesDelta,
        projectedTmacs: Math.round(avgIdleTmacS * (periodMs / 1000) * 10) / 10,
      },
      infer: {
        avgTflopsS: Math.round(avgInferTflopsS * 10000) / 10000,
        avgTmacS: Math.round(avgInferTflopsS * 0.5 * 10000) / 10000,
        tflopsDone: Math.round(inferTflops * 1000) / 1000,
        calls: inferCalls,
        projectedTflops: Math.round(avgInferTflopsS * (periodMs / 1000) * 100) / 100,
      },
      earned: {
        prl: actualEstPrl != null ? Math.round(actualEstPrl * 10000) / 10000 : null,
        usd: actualEstUsd != null ? Math.round(actualEstUsd * 100) / 100 : null,
      },
      projected: {
        prl: projPrl,
        grossUsd: projGrossUsd,
        powerCostUsd: projElecUsd,
        netUsd: projNetUsd,
      },
    };
  }

  function flushCurrentBucket(sparkCount, nextStartTs, replaceLast = false) {
    if (bucket.count <= 0) return;
    const avgTmac = bucket.sumTmac / bucket.count;
    const avgPower = bucket.sumPowerW / bucket.count;
    const avgPct = bucket.sumPct / bucket.count;
    const sharesDelta = safeDelta(bucket.startShares, bucket.endShares);
    const inferCallsDelta = safeDelta(bucket.startInferCalls, bucket.endInferCalls);
    const inferTflopsDelta = safeDelta(bucket.startInferTflops, bucket.endInferTflops);
    const inferProofsDelta = safeDelta(bucket.startInferProofs, bucket.endInferProofs);
    const rec = makeBucketRecord(
      bucket.startTs,
      avgTmac,
      avgPower,
      avgPct,
      bucket.endShares,
      sharesDelta,
      bucket.endInferCalls,
      inferCallsDelta,
      inferTflopsDelta,
      inferProofsDelta,
      sparkCount
    );
    if (history5m.length > 0 && history5m[history5m.length - 1].ts === rec.ts) {
      history5m[history5m.length - 1] = rec;
    } else {
      history5m.push(rec);
      while (history5m.length > HISTORY_5M_MAX) history5m.shift();
    }
    writeJsonAtomic(HISTORY_PATH, history5m);
    if (!replaceLast) {
      bucket = {
        startTs: nextStartTs,
        count: 0,
        sumTmac: 0,
        sumPowerW: 0,
        sumPct: 0,
        startShares: bucket.endShares,
        endShares: bucket.endShares,
        startInferTflops: bucket.endInferTflops,
        endInferTflops: bucket.endInferTflops,
        startInferCalls: bucket.endInferCalls,
        endInferCalls: bucket.endInferCalls,
        startInferProofs: bucket.endInferProofs,
        endInferProofs: bucket.endInferProofs,
      };
    }
  }

  function recordSample(st) {
    let liveInferTflopsS = 0;
    const rawIdleIters = Number(st.hashrate?.idleIters ?? 0);
    if (prevLiveTs > 0 && prevLiveInferTflops !== null && st.ts > prevLiveTs) {
      const dtS = (st.ts - prevLiveTs) / 1000.0;
      const dTf = safeDelta(prevLiveInferTflops, st.inference.tflopsDone);
      const dCalls = prevLiveInferCalls !== null ? safeDelta(prevLiveInferCalls, st.inference.calls) : 0;
      const dIdle = prevLiveIdleIters !== null ? safeDelta(prevLiveIdleIters, rawIdleIters) : 0;
      liveInferTflopsS = Math.round((dTf / dtS) * 10000) / 10000;
      if (dTf > 0 || dCalls > 0) lastInferActivityTs = st.ts;
      if (dIdle > 0) lastIdleActivityTs = st.ts;
    } else if (rawIdleIters > 0 && st.hashrate.clusterTmacS > 0.5) {
      lastIdleActivityTs = st.ts;
    }
    prevLiveTs = st.ts;
    prevLiveInferTflops = st.inference.tflopsDone;
    prevLiveInferCalls = st.inference.calls;
    prevLiveIdleIters = rawIdleIters;

    const sparkCount = st.config.sparkCount || 4;
    lastSparkCount = sparkCount;
    const idleFloorW = sparkCount * IDLE_BASE_W_PER_SPARK;
    // When inference preempts idle mining, idle mining is paused (idlePowerPct <= 0),
    // or idle mining is inactive (clusterTmacS < 0.5), attribute only idle floor W
    // (not LLM inference / benchmark GPU draw) to the idle electricity bucket.
    const idleMiningInactive =
      st.inferringNow || !st.active || st.config.idlePowerPct <= 0 || st.hashrate.clusterTmacS < 0.5;
    const bucketPowerW = idleMiningInactive ? Math.min(st.power.clusterGpuW, idleFloorW) : st.power.clusterGpuW;

    history.push({
      ts: st.ts,
      tmacS: st.hashrate.clusterTmacS,
      inferTflopsS: liveInferTflopsS,
      powerW: st.power.clusterGpuW,
      pct: st.config.idlePowerPct,
      accepted: st.shares.accepted,
    });
    if (history.length > LIVE_HISTORY_MAX) history.shift();

    const slotTs = Math.floor(st.ts / BUCKET_MS) * BUCKET_MS;
    if (slotTs > bucket.startTs && bucket.count > 0) {
      flushCurrentBucket(sparkCount, slotTs, false);
    } else if (slotTs > bucket.startTs) {
      bucket.startTs = slotTs;
    }

    if (bucket.startShares === null) bucket.startShares = st.shares.accepted;
    if (bucket.startInferCalls === null) bucket.startInferCalls = st.inference.calls;
    if (bucket.startInferTflops === null) bucket.startInferTflops = st.inference.tflopsDone;
    if (bucket.startInferProofs === null) bucket.startInferProofs = st.inference.proofsAccepted;
    bucket.count += 1;
    bucket.sumTmac += st.hashrate.clusterTmacS;
    bucket.sumPowerW += bucketPowerW;
    bucket.sumPct += st.config.idlePowerPct;
    bucket.endShares = st.shares.accepted;
    bucket.endInferCalls = st.inference.calls;
    bucket.endInferTflops = st.inference.tflopsDone;
    bucket.endInferProofs = st.inference.proofsAccepted;

    if (bucket.count === 3 || bucket.count % 12 === 0) {
      flushCurrentBucket(st.config.sparkCount, bucket.startTs, true);
    }
  }

  function buildStatus() {
    const rank0 = readJsonSafe(STATS_PATH);
    const gw = readJsonSafe(GATEWAY_STATS_PATH);
    const wd = readJsonSafe(WATCHDOG_STATUS_PATH);
    const idlePowerPct = readIdlePct(rank0?.idle_power_pct ?? 45);
    const fleet = collectFleetGpuPower();
    const nowS = Math.floor(Date.now() / 1000);
    const rank0Fresh = rank0 && Number.isFinite(rank0.ts) && nowS - rank0.ts <= 15;
    const gwFresh = gw && Number.isFinite(gw.ts) && nowS - gw.ts <= 15;
    const wdFresh = wd && Number.isFinite(wd.ts) && nowS - wd.ts <= 35;

    // Instant UI coherence on click: if profile or pct file was just written more recently than
    // watchdog's last status file, reflect the user's new selection immediately without waiting!
    const profMtime = getMtimeMs(PROFILE_PATH);
    const pctMtime = getMtimeMs(PCT_PATH);
    const wdMtime = getMtimeMs(WATCHDOG_STATUS_PATH);
    const profJustClicked = profMtime > wdMtime + 50 && profMtime >= pctMtime - 50;
    const manualJustDragged = pctMtime > wdMtime + 50 && pctMtime > profMtime + 50;

    const diskProfile = readIdleProfile(idlePowerPct);
    const activeMode = profJustClicked
      ? "thermal"
      : manualJustDragged
        ? "manual"
        : String(wd?.mode || "thermal");
    const activeProfile = profJustClicked
      ? diskProfile
      : manualJustDragged
        ? (idlePowerPct <= 0 ? "off" : "custom")
        : (wdFresh && wd.profile ? String(wd.profile) : diskProfile);
    const profDef = IDLE_PROFILES[activeProfile] || IDLE_PROFILES.med;

    const sparkCount = fleet.count || 4;
    lastSparkCount = sparkCount;
    const nowMs = Date.now();
    const wdCluster = wdFresh && wd?.cluster_stats && typeof wd.cluster_stats === "object" ? wd.cluster_stats : null;
    const useClusterStats = Boolean(
      wdCluster && Number.isFinite(Number(wdCluster.ranks_reporting)) && Number(wdCluster.ranks_reporting) >= 2
    );
    const rawIdleIters = Number(rank0?.idle_iters || 0);
    const inferCallsTotal =
      useClusterStats && Number.isFinite(Number(wdCluster.cluster_infer_calls))
        ? Number(wdCluster.cluster_infer_calls)
        : Number(rank0?.infer_calls || 0) * sparkCount;
    const inferTflopsTotal =
      useClusterStats && Number.isFinite(Number(wdCluster.cluster_infer_tflops))
        ? Math.round(Number(wdCluster.cluster_infer_tflops) * 1000) / 1000
        : Math.round(Number(rank0?.infer_tflops || 0) * sparkCount * 1000) / 1000;
    const rawInferCalls = inferCallsTotal;
    const rawInferTflops = inferTflopsTotal;
    // Detect real inference vs idle activity via monotonic counters (guards against stale rank0.tmac_s during long prefill)
    const inferAdvancedNow =
      (prevLiveInferCalls !== null && rawInferCalls > prevLiveInferCalls) ||
      (prevLiveInferTflops !== null && rawInferTflops > prevLiveInferTflops);
    const idleAdvancedNow = prevLiveIdleIters !== null && rawIdleIters > prevLiveIdleIters;
    const inferRecentlyActive =
      inferAdvancedNow || (lastInferActivityTs > 0 && nowMs - lastInferActivityTs < 15_000);
    const idleRecentlyActive =
      idleAdvancedNow || (lastIdleActivityTs > 0 && nowMs - lastIdleActivityTs < 15_000);
    const wdInferActive = Boolean(wdFresh && wd?.infer_active);
    const idleStaleDuringInfer = Boolean(
      (rank0Fresh || useClusterStats) &&
        (wdInferActive ||
          (inferAdvancedNow && prevLiveIdleIters !== null && !idleAdvancedNow) ||
          (inferRecentlyActive && prevLiveIdleIters !== null && !idleRecentlyActive))
    );
    const idleGuardZero = idleStaleDuringInfer || idlePowerPct <= 0;
    const rank0Tmac = rank0Fresh && !idleGuardZero ? Number(rank0.tmac_s || 0) : 0;
    const rank0Tflops = rank0Fresh && !idleGuardZero ? Number(rank0.tflops_s || 0) : 0;
    const clusterTmacS = idleGuardZero
      ? 0
      : useClusterStats && Number.isFinite(Number(wdCluster.cluster_tmac_s))
        ? Math.round(Number(wdCluster.cluster_tmac_s) * 100) / 100
        : Math.round(rank0Tmac * sparkCount * 100) / 100;
    const clusterTflopsS = idleGuardZero
      ? 0
      : useClusterStats && Number.isFinite(Number(wdCluster.cluster_tmac_s))
        ? Math.round(Number(wdCluster.cluster_tmac_s) * 2 * 100) / 100
        : Math.round(rank0Tflops * sparkCount * 100) / 100;
    const maxPowerW = Number(rank0?.max_power_w || 100);
    const totalGpuPowerW =
      fleet.count > 0 ? fleet.totalW : Math.round(Number(rank0?.gpu_power_w || 0) * sparkCount * 10) / 10;

    const certVersion = Number(gw?.cert_version || rank0?.cert_version || 0);
    const protocol = certVersion === 4 ? "v4-fp8" : certVersion === 3 ? "v3-int7" : "idle";

    const earnings = computeEarnings(clusterTmacS, totalGpuPowerW, sparkCount);
    const prlPerDayPerTmac =
      market.networkHashrateMacS && market.blockRewardPrl
        ? (1e12 / market.networkHashrateMacS) * (BLOCKS_PER_DAY * market.blockRewardPrl)
        : null;

    // Effective 5-minute history (persisted + live current bucket preview)
    const effective5m = history5m.slice();
    if (bucket.count > 0) {
      const liveRec = makeBucketRecord(
        bucket.startTs,
        bucket.sumTmac / bucket.count,
        bucket.sumPowerW / bucket.count,
        bucket.sumPct / bucket.count,
        bucket.endShares,
        safeDelta(bucket.startShares, bucket.endShares),
        bucket.endInferCalls,
        safeDelta(bucket.startInferCalls, bucket.endInferCalls),
        safeDelta(bucket.startInferTflops, bucket.endInferTflops),
        safeDelta(bucket.startInferProofs, bucket.endInferProofs),
        sparkCount
      );
      if (effective5m.length > 0 && effective5m[effective5m.length - 1].ts === liveRec.ts) {
        effective5m[effective5m.length - 1] = liveRec;
      } else {
        effective5m.push(liveRec);
      }
    }

    const inferCertVersion = Number(rank0?.infer_cert_version || (certVersion === 4 ? 4 : 0));
    const rank0InferMine =
      typeof rank0?.infer_mine_enabled === "boolean" ? rank0.infer_mine_enabled : true;
    const inferMine = readInferMine(rank0InferMine);
    const inferLayersRegistered =
      rank0?.infer_layers_registered !== undefined &&
      rank0?.infer_layers_registered !== null &&
      Number.isFinite(Number(rank0.infer_layers_registered))
        ? Number(rank0.infer_layers_registered)
        : null;
    const inferGwOnline = Boolean(rank0Fresh && (rank0?.infer_gateway_connected ?? (certVersion === 4 && rank0?.gateway_connected)));
    const inferNetwork = rank0?.infer_network || (certVersion === 4 ? (rank0?.network || "mainnet") : "testnet2");
    const inferProofsSubmitted =
      useClusterStats && Number.isFinite(Number(wdCluster.cluster_infer_proofs_submitted))
        ? Number(wdCluster.cluster_infer_proofs_submitted)
        : Number(rank0?.infer_proofs_submitted || 0) * sparkCount;
    const inferProofsAccepted =
      useClusterStats && Number.isFinite(Number(wdCluster.cluster_infer_proofs_accepted))
        ? Number(wdCluster.cluster_infer_proofs_accepted)
        : Number(rank0?.infer_proofs_accepted || 0) * sparkCount;
    const inferProofsRejected =
      useClusterStats &&
      Number.isFinite(Number(wdCluster.cluster_infer_proofs_submitted)) &&
      Number.isFinite(Number(wdCluster.cluster_infer_proofs_accepted))
        ? Math.max(0, inferProofsSubmitted - inferProofsAccepted)
        : Number(rank0?.infer_proofs_rejected || 0) * sparkCount;

    const mainnetIsFp8 = certVersion === 4;
    const idleLabel = mainnetIsFp8 ? "mainnet-fp8 (idle)" : "mainnet-int7";
    const inferLabel = mainnetIsFp8 || inferNetwork === "mainnet" ? "mainnet-fp8 (infer)" : "testnet-fp8";

    const fallback = { tmacS: clusterTmacS, powerW: totalGpuPowerW };
    const bootInfer = { tflops: inferTflopsTotal, calls: inferCallsTotal };
    const windows = [
      buildHorizonRow("m5", "Last 5m", 5 * 60 * 1000, effective5m, fallback, sparkCount, bootInfer),
      buildHorizonRow("m60", "Last 60m", 60 * 60 * 1000, effective5m, fallback, sparkCount, bootInfer),
      buildHorizonRow("d1", "Last 1d", 24 * 60 * 60 * 1000, effective5m, fallback, sparkCount, bootInfer),
      buildHorizonRow("d30", "Last 30d", 30 * 24 * 60 * 60 * 1000, effective5m, fallback, sparkCount, bootInfer),
    ];

    const totalEarnedPrl =
      account.owedPrl != null || account.paidPrl != null
        ? Math.round(((account.owedPrl || 0) + (account.pendingPrl || 0) + (account.paidPrl || 0)) * 1e6) / 1e6
        : null;
    const totalEarnedUsd =
      totalEarnedPrl != null && market.prlPriceUsd != null ? totalEarnedPrl * market.prlPriceUsd : null;

    // Calm, non-jittering headline projections:
    // Always anchor Projected Daily / 30-Day Net to the 60m rolling average when running
    // (instead of jumping wildly every 4s on live GPU watt spikes or post-inference resume dips).
    const inferringNow = Boolean(
      rank0Fresh &&
        (idleStaleDuringInfer ||
          (idlePowerPct > 0 && clusterTmacS < 1.0 && (inferRecentlyActive || wdInferActive)))
    );
    const explicitlyOff = activeProfile === "off" || (activeMode === "manual" && idlePowerPct <= 0);
    const win60m = windows[1];
    const win24h = windows[2];
    let headlineBasis = "live";
    let headlineEarnings = earnings;
    let avg60mTmacS = clusterTmacS;
    if (explicitlyOff) {
      headlineBasis = "off";
      headlineEarnings = computeEarnings(0, sparkCount * IDLE_BASE_W_PER_SPARK, sparkCount);
      avg60mTmacS = 0;
    } else if (win60m && win60m.samples >= 1 && win60m.idle.avgTmacS > 0.5) {
      headlineBasis = "60m-avg";
      avg60mTmacS = win60m.idle.avgTmacS;
      headlineEarnings = computeEarnings(win60m.idle.avgTmacS, win60m.idle.avgPowerW, sparkCount);
    } else if (account.hashrate1hTmac != null && account.hashrate1hTmac > 0.5) {
      headlineBasis = "60m-avg";
      avg60mTmacS = Math.round(account.hashrate1hTmac * 100) / 100;
      const refW = win24h && win24h.samples > 0 ? win24h.idle.avgPowerW : totalGpuPowerW;
      headlineEarnings = computeEarnings(avg60mTmacS, refW, sparkCount);
    }

    const onlineSparks = fleet.nodes.filter((n) => n.online).length;
    const totalSparks = fleet.nodes.length || sparkCount;
    const maxTempC = fleet.nodes.reduce((mx, n) => (n.tempC != null && n.tempC > mx ? n.tempC : mx), Number(rank0?.gpu_temp_c || 0));
    const gwAgeS = gw && Number.isFinite(gw.ts) ? Math.max(0, nowS - gw.ts) : null;
    const marketAgeS = market.fetchedAt ? Math.max(0, Math.round((nowMs - market.fetchedAt) / 1000)) : null;
    const mainnetOk = Boolean(gwFresh && gw?.connected);
    const testnetOk = Boolean(inferGwOnline && inferCertVersion === 4);
    const marketOk = Boolean(market.prlPriceUsd && market.networkHashrateMacS);
    const overallHealth =
      !rank0Fresh && !mainnetOk
        ? "offline"
        : mainnetOk && (testnetOk || !inferMine) && onlineSparks >= totalSparks && marketOk && maxTempC < 82
          ? "healthy"
          : "degraded";

    return {
      ts: nowMs,
      active: Boolean(rank0Fresh && rank0?.gateway_connected && idlePowerPct > 0),
      infer_mine: inferMine,
      inferringNow,
      minerOnline: Boolean(rank0Fresh),
      gatewayOnline: mainnetOk,
      protocol,
      certVersion,
      network: rank0?.network || "mainnet",
      pool: gw?.pool || rank0?.pool || "Peryn",
      wallet: gw?.wallet || rank0?.wallet || "",
      worker: gw?.worker || "dgx4",
      height: Number(gw?.height || market.networkHeight || 0),
      shareDiff: Number(gw?.share_diff || 0),
      labels: {
        idle: idleLabel,
        infer: inferLabel,
      },
      health: {
        overall: overallHealth,
        mainnetGateway: {
          ok: mainnetOk,
          pool: gw?.pool || rank0?.pool || "Peryn",
          onPrimary: gw?.on_primary_pool !== false,
          failovers: Number(gw?.failovers || 0),
          statsAgeS: gwAgeS,
          jobAgeS: gw?.job_age_s ?? null,
          lastError: gw?.last_error || "",
        },
        testnetFp8: {
          ok: testnetOk,
          network: inferNetwork,
          certVersion: inferCertVersion,
        },
        cluster: {
          onlineSparks,
          totalSparks,
          maxTempC: Math.round(maxTempC * 10) / 10,
        },
        marketFeed: {
          ok: marketOk,
          source: market.prlPriceSource,
          ageS: marketAgeS,
          error: market.error,
        },
        history5m: {
          persistedCount: history5m.length,
          maxBuckets: HISTORY_5M_MAX,
        },
      },
      inference: {
        enabled: inferMine,
        layersRegistered: inferLayersRegistered,
        gatewayOnline: inferGwOnline,
        network: inferNetwork,
        certVersion: inferCertVersion,
        protocol: inferCertVersion === 4 ? "v4-fp8" : "standby",
        calls: inferCallsTotal,
        tflopsDone: inferTflopsTotal,
        proofsSubmitted: inferProofsSubmitted,
        proofsAccepted: inferProofsAccepted,
        proofsRejected: inferProofsRejected,
      },
      config: {
        idlePowerPct,
        inferMine,
        infer_mine: inferMine,
        profile: activeProfile,
        recommendedProfile: "med",
        profiles: Object.values(IDLE_PROFILES),
        maxPowerW,
        targetWattsPerSpark:
          idlePowerPct <= 0
            ? 0
            : idlePowerPct >= 100
              ? maxPowerW
              : Math.round(((maxPowerW * idlePowerPct) / 100) * 10) / 10,
        targetWattsCluster: idlePowerPct <= 0 ? 0 : Math.round(((maxPowerW * idlePowerPct) / 100) * sparkCount),
        sparkCount,
        peakClusterTmacS: PEAK_CLUSTER_TMAC_S,
        idleBaseWPerSpark: IDLE_BASE_W_PER_SPARK,
      },
      watchdog: {
        online: Boolean(wdFresh),
        mode: activeMode,
        profile: activeProfile,
        recommendedProfile: wd?.recommended_profile || "med",
        targetTempC: activeMode === "manual" ? 0 : Number(profJustClicked ? profDef.targetTempC : (wd?.target_temp_c ?? profDef.targetTempC ?? 0)),
        targetIdlePct: Number(profJustClicked ? profDef.pct : (manualJustDragged ? idlePowerPct : (wd?.target_idle_pct ?? profDef.pct))),
        effectiveIdlePct: Number(profJustClicked || manualJustDragged ? idlePowerPct : (wd?.effective_idle_pct ?? idlePowerPct)),
        maxPct: Number(profJustClicked ? profDef.maxPct : (wd?.max_pct ?? profDef.maxPct ?? 100)),
        warnTempC: activeMode === "manual" ? 0 : Number(profJustClicked ? profDef.targetTempC : (wd?.warn_temp_c ?? profDef.targetTempC ?? 0)),
        critTempC: Number(profJustClicked ? profDef.critTempC : (wd?.crit_temp_c ?? profDef.critTempC)),
        inferActive: wdInferActive,
        thermalState: profJustClicked
          ? (activeProfile === "off" ? "idle_off" : "tracking")
          : manualJustDragged
            ? (idlePowerPct <= 0 ? "idle_off" : "manual")
            : String(wd?.thermal_state || (idlePowerPct <= 0 ? "idle_off" : "locked")),
        hottestSpark: String(wd?.hottest_spark || ""),
        hottestTempC:
          wdFresh && Number.isFinite(Number(wd?.hottest_temp_c)) && Number(wd.hottest_temp_c) > 0
            ? Number(wd.hottest_temp_c)
            : Math.round(maxTempC * 10) / 10,
        thermalBackoffs: Number(wd?.thermal_adjustments ?? wd?.thermal_backoffs ?? 0),
        gatewayRestarts: Number(wd?.gateway_restarts ?? 0),
        lastAction: String(wd?.last_action || ""),
        ts: Number(wd?.ts ?? 0),
      },
      hashrate: {
        rank0TmacS: Math.round(rank0Tmac * 100) / 100,
        rank0TflopsS: Math.round(rank0Tflops * 100) / 100,
        clusterTmacS,
        clusterTflopsS,
        ranksReporting: useClusterStats ? Number(wdCluster.ranks_reporting) : (rank0Fresh ? 1 : 0),
        perRankTmacS: useClusterStats && wdCluster.per_rank_tmac_s ? wdCluster.per_rank_tmac_s : null,
        avg60mTmacS,
        idleIters: rawIdleIters,
        totalTflopsDone: Number(rank0?.total_tflops || 0) * sparkCount,
        idleTflopsDone: Number(rank0?.idle_tflops || 0) * sparkCount,
        inferTflopsDone: inferTflopsTotal,
        inferCalls: inferCallsTotal,
        idleDuty: Number(rank0?.idle_duty || 0),
        tmacPerWatt: totalGpuPowerW > 0 ? Math.round((clusterTmacS / totalGpuPowerW) * 100) / 100 : 0,
      },
      shares: {
        submitted: Number(gw?.shares_submitted ?? rank0?.proofs_submitted ?? 0),
        accepted: Number(gw?.shares_accepted ?? rank0?.proofs_accepted ?? 0),
        rejected: Number(gw?.shares_rejected ?? rank0?.proofs_rejected ?? 0),
        stale: Number(gw?.shares_stale ?? 0),
        lastShareTs: Number(gw?.last_share_ts ?? 0),
        uptimeS: Number(gw?.uptime_s ?? 0),
      },
      power: {
        clusterGpuW: totalGpuPowerW,
        rank0GpuW: Number(rank0?.gpu_power_w || 0),
        rank0TempC: Number(rank0?.gpu_temp_c || 0),
        nodes: fleet.nodes,
      },
      market: {
        fetchedAt: market.fetchedAt,
        networkHashrateMacS: market.networkHashrateMacS,
        networkDifficulty: market.networkDifficulty,
        networkHeight: market.networkHeight,
        blockRewardPrl: market.blockRewardPrl,
        activeWorkers: market.activeWorkers,
        poolShareOfNetwork: market.poolShareOfNetwork,
        payoutMinPrl: market.payoutMinPrl,
        payoutSchedule: market.payoutSchedule,
        prlPriceUsd: market.prlPriceUsd,
        prlPrice30dAvgUsd: market.prlPrice30dAvgUsd,
        prlPrice30dMedianUsd: market.prlPrice30dMedianUsd,
        prlPrice30dMinUsd: market.prlPrice30dMinUsd,
        prlPrice30dMaxUsd: market.prlPrice30dMaxUsd,
        prlPrice30dSamples: market.prlPrice30dSamples,
        prlPrice30dFetchedAt: market.prlPrice30dFetchedAt,
        prlPriceSpotUsd: market.prlPriceSpotUsd,
        prlPriceSpotSource: market.prlPriceSpotSource,
        prlPriceWindowDays: market.prlPriceWindowDays,
        prlPriceWindowRange: market.prlPriceWindowRange,
        prlPriceBasis: market.prlPriceBasis,
        prlPriceChange24h: market.prlPriceChange24h,
        prlPriceSource: market.prlPriceSource,
        prlPerDayPerTmac,
        error: market.error,
      },
      account: {
        fetchedAt: account.fetchedAt,
        owedPrl: account.owedPrl,
        pendingPrl: account.pendingPrl,
        paidPrl: account.paidPrl,
        excludedLegacyPrl: account.excludedLegacyPrl,
        totalEarnedPrl,
        totalEarnedUsd,
        hashrate1hTmac: account.hashrate1hTmac != null ? Math.round(account.hashrate1hTmac * 100) / 100 : null,
        hashrate24hTmac: account.hashrate24hTmac != null ? Math.round(account.hashrate24hTmac * 100) / 100 : null,
        workersOnline: account.workersOnline,
        lastShareIso: account.lastShareIso,
      },
      earnings,
      headlineEarnings: {
        basis: headlineBasis,
        ...headlineEarnings,
      },
      windows,
      history: history.slice(-180),
      history5m: effective5m.slice(-288), // last 24h of 5-minute buckets for chart
    };
  }

  const sampleTimer = setInterval(() => {
    recordSample(buildStatus());
  }, 5000);
  sampleTimer.unref?.();

  if (process.env.PEARL_DISABLE_MARKET_FETCH !== "1") {
    void refreshMarket(true);
  }

  return {
    refreshMarket,
    buildStatus,
    writeIdlePct,
    writeIdleProfile,
    writeInferMine: (enabled) => writeInferMine(enabled, doSyncPeerInferMine),
    recordSample,
    flushNow() {
      flushCurrentBucket(lastSparkCount, bucket.startTs, true);
    },
    stop() {
      clearInterval(sampleTimer);
      flushCurrentBucket(lastSparkCount, bucket.startTs, true);
    },
  };
}

export function registerPearlMiningRoutes(app, { monitors, getSettings, fetchImpl, syncPeerInferMine } = {}) {
  const svc = createPearlMiningService({ monitors, getSettings, fetchImpl, syncPeerInferMine });

  const handleStatus = async (_req, res) => {
    void svc.refreshMarket(false);
    res.set("Cache-Control", "no-store").json(svc.buildStatus());
  };
  app.get("/api/pearl/status", handleStatus);
  app.get("/api/pearl/stats", handleStatus);

  app.post("/api/pearl/config", (req, res) => {
    const body = req.body || {};
    const hasInferMine =
      Object.prototype.hasOwnProperty.call(body, "infer_mine") ||
      Object.prototype.hasOwnProperty.call(body, "inferMine");
    const hasProfile =
      body.profile !== undefined && body.profile !== null && String(body.profile).trim() !== "";
    const hasIdlePct =
      Object.prototype.hasOwnProperty.call(body, "idlePowerPct") &&
      body.idlePowerPct !== undefined &&
      body.idlePowerPct !== null;

    if (!hasInferMine && !hasProfile && !hasIdlePct) {
      return res.status(400).json({ error: "Provide idlePowerPct, profile, or infer_mine (boolean)" });
    }

    let inferMineVal = null;
    if (hasInferMine) {
      const rawInfer = Object.prototype.hasOwnProperty.call(body, "infer_mine")
        ? body.infer_mine
        : body.inferMine;
      if (typeof rawInfer !== "boolean") {
        return res.status(400).json({ error: "infer_mine must be a boolean (true or false)" });
      }
      inferMineVal = rawInfer;
    }

    let pctVal = null;
    if (!hasProfile && hasIdlePct) {
      pctVal = Number(body.idlePowerPct);
      if (!Number.isFinite(pctVal) || pctVal < 0 || pctVal > 100) {
        return res.status(400).json({ error: "idlePowerPct must be a number between 0 and 100" });
      }
    }

    try {
      if (hasProfile) {
        svc.writeIdleProfile(String(body.profile));
      } else if (hasIdlePct) {
        svc.writeIdlePct(pctVal);
      }
      if (hasInferMine) {
        svc.writeInferMine(inferMineVal);
      }
      return res.set("Cache-Control", "no-store").json(svc.buildStatus());
    } catch (err) {
      const isBadProfile = hasProfile && /profile must be one of/i.test(String(err?.message || ""));
      return res.status(isBadProfile ? 400 : 500).json({ error: err.message || "Failed to update Pearl mining config" });
    }
  });

  return svc;
}
