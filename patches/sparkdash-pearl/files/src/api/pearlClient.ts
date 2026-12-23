import { authHeaders, reportAuthRequired } from "./authToken";

export interface PearlHistoryPoint {
  ts: number;
  tmacS: number;
  inferTflopsS: number;
  powerW: number;
  pct: number;
  accepted: number;
}

export interface PearlBucket5m {
  ts: number;
  tmacS: number;
  inferTflopsS: number;
  powerW: number;
  pct: number;
  accepted: number;
  sharesDelta: number;
  inferCalls: number;
  inferCallsDelta: number;
  inferTflopsDelta: number;
  inferProofsDelta: number;
  prlPriceUsd: number | null;
  estPrlEarned: number | null;
  prlPerDay: number | null;
  usdPerDay: number | null;
  powerCostPerDay: number | null;
  netUsdPerDay: number | null;
}

export interface PearlHorizonRow {
  key: "m5" | "m60" | "d1" | "d30";
  label: string;
  periodDays: number;
  samples: number;
  coveredHours: number;
  idle: {
    avgTmacS: number;
    avgTflopsS: number;
    avgPowerW: number;
    sharesDelta: number;
    projectedTmacs: number;
  };
  infer: {
    avgTflopsS: number;
    avgTmacS: number;
    tflopsDone: number;
    calls: number;
    projectedTflops: number;
  };
  earned: {
    prl: number | null;
    usd: number | null;
  };
  projected: {
    prl: number | null;
    grossUsd: number | null;
    powerCostUsd: number | null;
    netUsd: number | null;
  };
}

export interface PearlInferenceStatus {
  enabled: boolean;
  layersRegistered?: number | null;
  gatewayOnline: boolean;
  network: string;
  certVersion: number;
  protocol: "v4-fp8" | "standby";
  calls: number;
  tflopsDone: number;
  proofsSubmitted: number;
  proofsAccepted: number;
  proofsRejected: number;
}

export interface PearlAccountStats {
  fetchedAt: number;
  owedPrl: number | null;
  pendingPrl: number | null;
  paidPrl: number | null;
  excludedLegacyPrl: number;
  totalEarnedPrl: number | null;
  totalEarnedUsd: number | null;
  hashrate1hTmac: number | null;
  hashrate24hTmac: number | null;
  workersOnline: number | null;
  lastShareIso: string | null;
}

export interface PearlNodePower {
  id: string;
  name: string;
  online: boolean;
  powerW: number | null;
  tempC: number | null;
  utilPct: number | null;
}

export interface PearlHealthStatus {
  overall: "healthy" | "degraded" | "offline";
  mainnetGateway: {
    ok: boolean;
    pool: string;
    onPrimary: boolean;
    failovers: number;
    statsAgeS: number | null;
    jobAgeS: number | null;
    lastError: string;
  };
  testnetFp8: {
    ok: boolean;
    network: string;
    certVersion: number;
  };
  cluster: {
    onlineSparks: number;
    totalSparks: number;
    maxTempC: number;
  };
  marketFeed: {
    ok: boolean;
    source: string | null;
    ageS: number | null;
    error: string | null;
  };
  history5m: {
    persistedCount: number;
    maxBuckets: number;
  };
}

export type PearlProfileKey = "off" | "low" | "med" | "high";

export interface PearlProfileOption {
  key: PearlProfileKey;
  label: string;
  pct: number;
  targetTempC?: number;
  warnTempC: number;
  critTempC: number;
  maxPct?: number;
  recommended: boolean;
  impact: string;
}

export interface PearlWatchdogStatus {
  online: boolean;
  mode?: "thermal" | "manual";
  profile: PearlProfileKey | "custom";
  recommendedProfile: PearlProfileKey;
  targetTempC?: number;
  targetIdlePct: number;
  effectiveIdlePct: number;
  maxPct?: number;
  warnTempC: number;
  critTempC: number;
  inferActive?: boolean;
  thermalState: string;
  hottestSpark: string;
  hottestTempC: number;
  thermalBackoffs: number;
  gatewayRestarts: number;
  lastAction: string;
  ts: number;
}

export interface PearlMiningStatus {
  ts: number;
  active: boolean;
  infer_mine?: boolean;
  inferringNow?: boolean;
  minerOnline: boolean;
  gatewayOnline: boolean;
  protocol: "v3-int7" | "v4-fp8" | "idle";
  certVersion: number;
  network: string;
  pool: string;
  wallet: string;
  worker: string;
  height: number;
  shareDiff: number;
  labels: {
    idle: string;
    infer: string;
  };
  health?: PearlHealthStatus;
  inference: PearlInferenceStatus;
  config: {
    idlePowerPct: number;
    inferMine?: boolean;
    infer_mine?: boolean;
    profile?: PearlProfileKey;
    recommendedProfile?: PearlProfileKey;
    profiles?: PearlProfileOption[];
    maxPowerW: number;
    targetWattsPerSpark: number;
    targetWattsCluster: number;
    sparkCount: number;
    peakClusterTmacS: number;
    idleBaseWPerSpark: number;
  };
  watchdog?: PearlWatchdogStatus;
  hashrate: {
    rank0TmacS: number;
    rank0TflopsS: number;
    clusterTmacS: number;
    clusterTflopsS: number;
    avg60mTmacS?: number;
    idleIters?: number;
    totalTflopsDone: number;
    idleTflopsDone: number;
    inferTflopsDone: number;
    inferCalls: number;
    idleDuty: number;
    tmacPerWatt: number;
  };
  shares: {
    submitted: number;
    accepted: number;
    rejected: number;
    stale: number;
    lastShareTs: number;
    uptimeS: number;
  };
  power: {
    clusterGpuW: number;
    rank0GpuW: number;
    rank0TempC: number;
    nodes: PearlNodePower[];
  };
  market: {
    fetchedAt: number;
    networkHashrateMacS: number | null;
    networkDifficulty: number | null;
    networkHeight: number | null;
    blockRewardPrl: number | null;
    activeWorkers: number | null;
    poolShareOfNetwork: number | null;
    payoutMinPrl: number;
    payoutSchedule: string;
    prlPriceUsd: number | null;
    prlPrice30dAvgUsd?: number | null;
    prlPrice30dMedianUsd?: number | null;
    prlPrice30dMinUsd?: number | null;
    prlPrice30dMaxUsd?: number | null;
    prlPrice30dSamples?: number | null;
    prlPrice30dFetchedAt?: number;
    prlPriceSpotUsd?: number | null;
    prlPriceSpotSource?: string | null;
    prlPriceWindowDays?: number;
    prlPriceWindowRange?: string | null;
    prlPriceBasis?: "30d_avg" | "spot" | null;
    prlPriceChange24h: number | null;
    prlPriceSource: string | null;
    prlPerDayPerTmac: number | null;
    error: string | null;
  };
  account: PearlAccountStats;
  earnings: {
    prlPerHour: number | null;
    prlPerDay: number | null;
    prlPerMonth: number | null;
    usdPerDay: number | null;
    usdPerMonth: number | null;
    networkSharePct: number | null;
    prlPriceUsd: number | null;
    prlPrice30dAvgUsd?: number | null;
    prlPriceSpotUsd?: number | null;
    prlPriceWindowDays?: number;
    prlPriceWindowRange?: string | null;
    prlPriceBasis?: "30d_avg" | "spot" | null;
    incrementalMiningW: number;
    miningKwhPerDay: number;
    totalKwhPerDay: number;
    energyPricePerKwh: number | null;
    energyCurrency: string;
    powerCostPerDay: number | null;
    powerCostPerMonth: number | null;
    totalPowerCostPerDay: number | null;
    totalPowerCostPerMonth: number | null;
    netUsdPerDay: number | null;
    netUsdPerMonth: number | null;
    netTotalPowerUsdPerDay: number | null;
    basis?: "live" | "60m-avg" | "off";
  };
  headlineEarnings?: PearlMiningStatus["earnings"] & {
    basis: "live" | "60m-avg" | "off";
  };
  windows: PearlHorizonRow[];
  history: PearlHistoryPoint[];
  history5m: PearlBucket5m[];
}

export async function fetchPearlStatus(): Promise<PearlMiningStatus> {
  const res = await fetch("/api/pearl/status", {
    headers: authHeaders(),
    cache: "no-store",
  });
  if (res.status === 401) {
    reportAuthRequired();
    throw new Error("Authentication required");
  }
  if (!res.ok) throw new Error(`Failed to fetch Pearl status (${res.status})`);
  return res.json();
}

export interface PearlConfigPatch {
  idlePowerPct?: number;
  profile?: PearlProfileKey;
  infer_mine?: boolean;
}

export async function setPearlConfig(patch: PearlConfigPatch): Promise<PearlMiningStatus> {
  const res = await fetch("/api/pearl/config", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify(patch),
  });
  if (res.status === 401) {
    reportAuthRequired();
    throw new Error("Authentication required");
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.error || `Failed to update Pearl mining config (${res.status})`);
  }
  return res.json();
}

export async function updatePearlIdlePct(idlePowerPct: number): Promise<PearlMiningStatus> {
  return setPearlConfig({ idlePowerPct });
}

export async function updatePearlProfile(profile: PearlProfileKey): Promise<PearlMiningStatus> {
  return setPearlConfig({ profile });
}

export async function setInferenceMining(enabled: boolean): Promise<PearlMiningStatus> {
  return setPearlConfig({ infer_mine: enabled });
}
