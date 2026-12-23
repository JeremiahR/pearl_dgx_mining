import { useCallback, useEffect, useMemo, useState } from "react";
import type { Settings, SparkSnapshot } from "../../api/types";
import { usePearlAnonymize } from "../../hooks/usePearlAnonymize";
import {
  fetchPearlStatus,
  setInferenceMining,
  updatePearlIdlePct,
  updatePearlProfile,
  type PearlBucket5m,
  type PearlHistoryPoint,
  type PearlMiningStatus,
  type PearlProfileKey,
} from "../../api/pearlClient";
import "../../styles/mining.css";

interface MiningPageProps {
  sparks: SparkSnapshot[];
  settings: Settings | null;
  onSelectSpark?: (id: string) => void;
}

const PROFILE_CARDS: Array<{
  key: PearlProfileKey;
  label: string;
  targetTemp: string;
  sub: string;
  typicalTmac: number;
  typicalW: number;
  recommended?: boolean;
}> = [
  { key: "off", label: "Off", targetTemp: "Idle Off", sub: "Inference only", typicalTmac: 0, typicalW: 50 },
  { key: "low", label: "Low", targetTemp: "≤ 62°C", sub: "Whisper quiet", typicalTmac: 45.6, typicalW: 97 },
  { key: "med", label: "Med", targetTemp: "≤ 70°C", sub: "Sweet spot", typicalTmac: 190.1, typicalW: 263, recommended: true },
  { key: "high", label: "High", targetTemp: "≤ 78°C", sub: "Max safe hash", typicalTmac: 259.6, typicalW: 278 },
];

function fmtPrl(v: number | null | undefined, digits = 2): string {
  if (v == null || !Number.isFinite(v)) return "—";
  if (Math.abs(v) > 0 && Math.abs(v) < 0.01 && digits <= 2) return `${v.toFixed(4)} PRL`;
  return `${v.toFixed(digits)} PRL`;
}

function fmtUsd(v: number | null | undefined, showPlus = false): string {
  if (v == null || !Number.isFinite(v)) return "—";
  const sign = v < 0 ? "-" : showPlus && v > 0 ? "+" : "";
  const abs = Math.abs(v);
  const digits = abs > 0 && abs < 0.05 ? 3 : 2;
  return `${sign}$${abs.toFixed(digits)}`;
}

function fmtFp8Rate(tflopsS: number): string {
  if (!Number.isFinite(tflopsS) || tflopsS <= 0) return "0.0 GFLOP/s";
  if (tflopsS >= 1) return `${tflopsS.toFixed(2)} TFLOP/s`;
  return `${(tflopsS * 1000).toFixed(1)} GFLOP/s`;
}

function fmtRelativeTs(tsSec: number): string {
  if (!tsSec) return "waiting…";
  const delta = Math.max(0, Math.floor(Date.now() / 1000) - tsSec);
  if (delta < 60) return `${delta}s ago`;
  if (delta < 3600) return `${Math.floor(delta / 60)}m ago`;
  const h = Math.floor(delta / 3600);
  const m = Math.floor((delta % 3600) / 60);
  return `${h}h ${m}m ago`;
}

function fmtTimeShort(tsMs: number): string {
  try {
    return new Date(tsMs).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch {
    return "—";
  }
}

function DualHashrateChart({
  points,
  idleLabel,
  inferLabel,
}: {
  points: Array<PearlHistoryPoint | PearlBucket5m>;
  idleLabel: string;
  inferLabel: string;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  if (points.length < 2) {
    return (
      <div
        className="pm-chart-wrap"
        style={{ display: "flex", alignItems: "center", justifyContent: "center", color: "var(--color-muted)", fontSize: 12 }}
      >
        Collecting {idleLabel} &amp; {inferLabel} hashrate history…
      </div>
    );
  }
  const W = 560;
  const H = 176;
  const padL = 46;
  const padR = 52;
  const padT = 14;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const maxIdle = Math.max(20, ...points.map((h) => h.tmacS)) * 1.15;
  const rawMaxInfer = Math.max(0, ...points.map((h) => h.inferTflopsS || 0));
  const useGflops = rawMaxInfer < 1.0;
  const maxInfer = Math.max(useGflops ? 0.01 : 1.0, rawMaxInfer * 1.25);

  const toX = (i: number) => padL + (i / (points.length - 1)) * plotW;
  const toYIdle = (v: number) => padT + plotH - (Math.max(0, v) / maxIdle) * plotH;
  const toYInfer = (v: number) => padT + plotH - (Math.max(0, v) / maxInfer) * plotH;

  const idlePts = points.map((h, i) => `${toX(i).toFixed(1)},${toYIdle(h.tmacS).toFixed(1)}`).join(" ");
  const inferPts = points.map((h, i) => `${toX(i).toFixed(1)},${toYInfer(h.inferTflopsS || 0).toFixed(1)}`).join(" ");
  const idleArea = `${padL},${padT + plotH} ${idlePts} ${(padL + plotW).toFixed(1)},${padT + plotH}`;
  const inferArea = `${padL},${padT + plotH} ${inferPts} ${(padL + plotW).toFixed(1)},${padT + plotH}`;

  const tStart = fmtTimeShort(points[0].ts);
  const tMid = fmtTimeShort(points[Math.floor(points.length / 2)].ts);
  const tEnd = fmtTimeShort(points[points.length - 1].ts);
  const hp = hoverIdx != null && hoverIdx >= 0 && hoverIdx < points.length ? points[hoverIdx] : null;

  return (
    <div className="pm-chart-wrap" onMouseLeave={() => setHoverIdx(null)}>
      {hp ? (
        <div className="pm-chart-tip">
          <b>{fmtTimeShort(hp.ts)}</b> ·{" "}
          <span style={{ color: "#60a5fa" }}>{idleLabel}: {hp.tmacS.toFixed(1)} T-MAC/s</span> ·{" "}
          <span style={{ color: "#34d399" }}>{inferLabel}: {fmtFp8Rate(hp.inferTflopsS || 0)}</span> ·{" "}
          <span>{hp.powerW.toFixed(0)}W</span>
        </div>
      ) : null}
      <svg
        className="pm-chart"
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        role="img"
        aria-label={`${idleLabel} and ${inferLabel} hashrate`}
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * W;
          const frac = Math.max(0, Math.min(1, (relX - padL) / plotW));
          setHoverIdx(Math.round(frac * (points.length - 1)));
        }}
      >
        <defs>
          <linearGradient id="pmIdleGrad" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="#60a5fa" stopOpacity="0.25" />
            <stop offset="100%" stopColor="#60a5fa" stopOpacity="0.02" />
          </linearGradient>
          <linearGradient id="pmInferGrad" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="#34d399" stopOpacity="0.28" />
            <stop offset="100%" stopColor="#34d399" stopOpacity="0.02" />
          </linearGradient>
        </defs>
        {[0, 0.5, 1].map((frac) => {
          const y = padT + plotH * (1 - frac);
          const inferVal = maxInfer * frac;
          const inferAxis = useGflops ? `${(inferVal * 1000).toFixed(0)}G` : `${inferVal.toFixed(1)}T`;
          return (
            <g key={frac}>
              <line x1={padL} y1={y} x2={padL + plotW} y2={y} stroke="var(--color-border)" strokeWidth="1" strokeDasharray="3 3" />
              <text x={padL - 6} y={y + 3.5} textAnchor="end" fontSize="9.5" fill="#60a5fa">
                {(maxIdle * frac).toFixed(0)}T
              </text>
              <text x={padL + plotW + 6} y={y + 3.5} textAnchor="start" fontSize="9.5" fill="#34d399">
                {inferAxis}
              </text>
            </g>
          );
        })}
        <polygon points={idleArea} fill="url(#pmIdleGrad)" />
        <polygon points={inferArea} fill="url(#pmInferGrad)" />
        <polyline points={idlePts} fill="none" stroke="#60a5fa" strokeWidth="2" strokeLinejoin="round" />
        <polyline points={inferPts} fill="none" stroke="#34d399" strokeWidth="2" strokeLinejoin="round" />
        {hp && hoverIdx != null ? (
          <g>
            <line x1={toX(hoverIdx)} y1={padT} x2={toX(hoverIdx)} y2={padT + plotH} stroke="var(--color-muted)" strokeWidth="1" strokeDasharray="2 2" />
            <circle cx={toX(hoverIdx)} cy={toYIdle(hp.tmacS)} r="3.5" fill="#60a5fa" />
            <circle cx={toX(hoverIdx)} cy={toYInfer(hp.inferTflopsS || 0)} r="3.5" fill="#34d399" />
          </g>
        ) : null}
        <text x={padL} y={H - 4} fontSize="9.5" fill="var(--color-muted)">{tStart}</text>
        <text x={padL + plotW / 2} y={H - 4} textAnchor="middle" fontSize="9.5" fill="var(--color-muted)">{tMid}</text>
        <text x={padL + plotW} y={H - 4} textAnchor="end" fontSize="9.5" fill="var(--color-muted)">{tEnd}</text>
      </svg>
    </div>
  );
}

export function MiningPage({ sparks, settings, onSelectSpark }: MiningPageProps) {
  const [status, setStatus] = useState<PearlMiningStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [draftPct, setDraftPct] = useState<number | null>(null);
  const [saving, setSaving] = useState(false);
  const [inferSaving, setInferSaving] = useState(false);
  const [optimisticInfer, setOptimisticInfer] = useState<boolean | null>(null);
  const [saveMsg, setSaveMsg] = useState<string | null>(null);
  const [chartMode, setChartMode] = useState<"5m" | "live">("5m");
  const { anonymize, toggle: toggleAnonymize } = usePearlAnonymize(true);

  const load = useCallback(async () => {
    try {
      const data = await fetchPearlStatus();
      setStatus(data);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load Pearl mining status");
    }
  }, []);

  useEffect(() => {
    void load();
    const id = setInterval(() => void load(), 3000);
    return () => clearInterval(id);
  }, [load]);

  const currentPct = draftPct ?? status?.config.idlePowerPct ?? 20;

  const applyPct = useCallback(async (pct: number) => {
    const clamped = Math.max(0, Math.min(100, Math.round(pct)));
    setSaving(true);
    setSaveMsg(null);
    try {
      const updated = await updatePearlIdlePct(clamped);
      setStatus(updated);
      setDraftPct(null);
      setSaveMsg(`Applied ${clamped}% live across all Sparks`);
      setTimeout(() => setSaveMsg(null), 3500);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update power %");
    } finally {
      setSaving(false);
    }
  }, []);

  const applyProfile = useCallback(async (profile: PearlProfileKey) => {
    setSaving(true);
    setSaveMsg(null);
    try {
      const updated = await updatePearlProfile(profile);
      setStatus(updated);
      setDraftPct(null);
      const card = PROFILE_CARDS.find((c) => c.key === profile);
      setSaveMsg(`Applied ${card?.label ?? profile} thermal profile (${card?.targetTemp ?? "auto"}) across all 4 Sparks`);
      setTimeout(() => setSaveMsg(null), 3500);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to apply mining profile");
    } finally {
      setSaving(false);
    }
  }, []);

  const liveInferEnabled = status?.infer_mine ?? status?.inference?.enabled ?? true;
  const inferEnabled = optimisticInfer ?? liveInferEnabled;

  const toggleInferMine = useCallback(async () => {
    const next = !inferEnabled;
    setOptimisticInfer(next);
    setInferSaving(true);
    setSaveMsg(null);
    setError(null);
    try {
      const updated = await setInferenceMining(next);
      setStatus(updated);
      setOptimisticInfer(null);
      setSaveMsg(
        next
          ? "Inference Mining ON across all 4 Sparks (prefill + decode PoUW active)"
          : "Inference Mining OFF across all 4 Sparks (prefill 0% overhead; decode PoUW bypassed live)"
      );
      setTimeout(() => setSaveMsg(null), 4000);
    } catch (err) {
      setOptimisticInfer(null);
      setError(err instanceof Error ? err.message : "Failed to toggle inference mining");
    } finally {
      setInferSaving(false);
    }
  }, [inferEnabled]);

  const kwhRate = status?.earnings.energyPricePerKwh ?? settings?.energyPricePerKwh ?? 0.145;
  const idleLabel = status?.labels?.idle ?? (status?.protocol === "v4-fp8" ? "mainnet-fp8 (idle)" : "mainnet-int7");
  const inferLabel = status?.labels?.infer ?? "testnet-fp8";

  // Projected net earnings for each thermal target card (based on live PRL price, Peryn yield & electric rate)
  const profileProjections = useMemo(() => {
    const baseClusterW = (status?.config.idleBaseWPerSpark || 12.5) * (status?.config.sparkCount || 4);
    const prlPerTmac = status?.market.prlPerDayPerTmac ?? null;
    const prlPrice = status?.market.prlPriceUsd ?? null;
    const out: Record<string, { prlDay: number | null; elecDay: number; netDay: number | null; netMonth: number | null }> = {};
    for (const p of PROFILE_CARDS) {
      if (p.key === "off") {
        out[p.key] = { prlDay: 0, elecDay: 0, netDay: 0, netMonth: 0 };
        continue;
      }
      const incW = Math.max(0, p.typicalW - baseClusterW);
      const elecDay = ((incW * 24) / 1000) * kwhRate;
      const prlDay = prlPerTmac != null ? p.typicalTmac * prlPerTmac : null;
      const usdDay = prlDay != null && prlPrice != null ? prlDay * prlPrice : null;
      const netDay = usdDay != null ? usdDay - elecDay : null;
      out[p.key] = { prlDay, elecDay, netDay, netMonth: netDay != null ? netDay * 30 : null };
    }
    return out;
  }, [status, kwhRate]);

  // Live "what-if" / active target estimate (includes $0.145/kWh electric cost & net profit)
  const preview = useMemo(() => {
    if (!status) return null;
    const peak = status.config.peakClusterTmacS || 296.4;
    const maxW = status.config.maxPowerW || 100;
    const nSparks = status.config.sparkCount || 4;
    const baseW = status.config.idleBaseWPerSpark || 12.5;
    const pct = currentPct;
    const targetPerSpark = pct <= 0 ? baseW : Math.max(baseW, (maxW * pct) / 100);
    const activeFrac = pct <= 0 ? 0 : Math.min(1, Math.max(0, (targetPerSpark - baseW) / (maxW - baseW)));
    const estTmac = peak * activeFrac;
    const estClusterW = targetPerSpark * nSparks;
    const incMiningW = Math.max(0, estClusterW - baseW * nSparks);
    const elecCostDay = ((incMiningW * 24) / 1000) * kwhRate;
    const prlPerTmac = status.market.prlPerDayPerTmac;
    const prlDay = prlPerTmac != null ? estTmac * prlPerTmac : null;
    const usdDay = prlDay != null && status.market.prlPriceUsd != null ? prlDay * status.market.prlPriceUsd : null;
    const netDay = usdDay != null ? usdDay - elecCostDay : null;
    return { estTmac, estClusterW: Math.round(estClusterW), prlDay, usdDay, elecCostDay, netDay };
  }, [status, currentPct, kwhRate]);

  const sparkRows = useMemo(() => {
    const gpuSparks = sparks.filter((s) => s.metrics?.gpu != null);
    if (gpuSparks.length > 0) {
      return gpuSparks.map((s) => ({
        id: s.id,
        name: s.name,
        online: s.online,
        powerW: s.metrics.gpu?.power?.draw ?? null,
        tempC: s.metrics.gpu?.temperature ?? null,
        utilPct: s.metrics.gpu?.usage ?? null,
      }));
    }
    return status?.power.nodes ?? [];
  }, [sparks, status]);

  const liveClusterW = useMemo(() => {
    const sum = sparkRows.reduce((acc, r) => acc + (r.powerW ?? 0), 0);
    return sum > 0 ? sum : status?.power.clusterGpuW ?? 0;
  }, [sparkRows, status]);

  const inferOnline = Boolean(status?.inference?.gatewayOnline && status.inference.certVersion === 4);
  const chartPoints =
    chartMode === "5m" && (status?.history5m?.length ?? 0) >= 2
      ? status!.history5m
      : status?.history ?? [];

  const priceChg = status?.market.prlPriceChange24h;
  const priceBasis = status?.market.prlPriceBasis ?? (status?.market.prlPrice30dAvgUsd ? "30d_avg" : "spot");
  const is30dBasis = priceBasis === "30d_avg";
  const priceBasisLabel = is30dBasis ? "30d avg" : "spot";
  const priceWindowRange = status?.market.prlPriceWindowRange ?? null;
  const spotPrice = status?.market.prlPriceSpotUsd ?? null;
  const hero = status?.headlineEarnings ?? status?.earnings;
  const h = status?.health;

  return (
    <div className="pm-page">
      <div className="pm-header">
        <div>
          <h1>Pearl Mining · 4x DGX Spark</h1>
          <div className="pm-meta">
            {status?.inferringNow ? (
              <span className="pm-badge pm-badge--proto">⚡ Serving {inferLabel} Inference</span>
            ) : (
              <span className={`pm-badge ${status?.active ? "pm-badge--live" : "pm-badge--paused"}`}>
                {status?.active ? `● ${idleLabel}` : `○ ${idleLabel} off`}
              </span>
            )}
            <span className={`pm-badge ${inferEnabled && inferOnline ? "pm-badge--live" : "pm-badge--paused"}`}>
              {!inferEnabled
                ? `○ ${inferLabel} off`
                : inferOnline
                  ? `● ${inferLabel}`
                  : `○ ${inferLabel} standby`}
            </span>
            {status?.market.prlPriceUsd ? (
              <span>
                PRL:{" "}
                <a
                  href="https://coinmarketcap.com/currencies/pearlresearch/"
                  target="_blank"
                  rel="noreferrer"
                  style={{ color: "var(--color-text-strong)", fontWeight: 700, textDecoration: "none" }}
                  title={
                    is30dBasis
                      ? `30-day avg PRL valuation (${priceWindowRange || "last 30d"} · ${status.market.prlPrice30dSamples ?? "?"} pts) · Source: ${status.market.prlPriceSource || "CoinMarketCap"}`
                      : `Live spot PRL valuation · Source: ${status.market.prlPriceSource || "CoinMarketCap"}`
                  }
                >
                  ${status.market.prlPriceUsd.toFixed(2)} ({priceBasisLabel})
                </a>
                {is30dBasis && spotPrice != null ? (
                  <span style={{ marginLeft: 5, color: "var(--color-muted)" }}>
                    · spot ${spotPrice.toFixed(2)}
                    {priceChg != null ? (
                      <span style={{ marginLeft: 3, color: priceChg >= 0 ? "#4ade80" : "#f87171", fontWeight: 600 }}>
                        ({priceChg >= 0 ? "+" : ""}{priceChg.toFixed(1)}%)
                      </span>
                    ) : null}
                  </span>
                ) : priceChg != null ? (
                  <span style={{ marginLeft: 4, color: priceChg >= 0 ? "#4ade80" : "#f87171", fontWeight: 600 }}>
                    ({priceChg >= 0 ? "+" : ""}{priceChg.toFixed(1)}%)
                  </span>
                ) : null}
              </span>
            ) : null}
            <span>Electric: <b>{(kwhRate * 100).toFixed(1)}¢/kWh</b></span>
            {status?.height ? <span>Block <b>#{status.height.toLocaleString()}</b></span> : null}
          </div>
        </div>
        <div className="pm-header-right">
          <button
            type="button"
            className={`pm-anon-btn ${anonymize ? "is-active" : ""}`}
            aria-pressed={anonymize}
            onClick={toggleAnonymize}
            title="Hide exact earnings & payout address (shortcut: P)"
          >
            <span>{anonymize ? "Anonymized" : "Anonymize"}</span>
            <kbd>P</kbd>
          </button>
          {h ? (
            <div className="pm-health-strip" aria-label="Stack self-healing health">
              <span className={`pm-hdot ${h.mainnetGateway.ok ? "is-ok" : "is-bad"}`} title={h.mainnetGateway.pool}>
                Peryn{h.mainnetGateway.onPrimary ? "" : " (backup)"}
              </span>
              <span className={`pm-hdot ${h.testnetFp8.ok ? "is-ok" : "is-warn"}`}>
                FP8 {h.testnetFp8.network}
              </span>
              <span className={`pm-hdot ${h.cluster.onlineSparks >= h.cluster.totalSparks ? "is-ok" : "is-warn"}`}>
                {h.cluster.onlineSparks}/{h.cluster.totalSparks} Sparks · {h.cluster.maxTempC.toFixed(0)}°C
              </span>
              <span className={`pm-hdot ${h.marketFeed.ok ? "is-ok" : "is-warn"}`}>
                {h.marketFeed.source || "Price"}
              </span>
              <span className="pm-hdot is-ok" title="5-minute persistent history buckets saved to disk">
                {h.history5m.persistedCount}×5m saved
              </span>
            </div>
          ) : null}
        </div>
      </div>

      {error ? (
        <div className="panel" style={{ padding: "10px 14px", borderColor: "rgb(239 68 68 / 0.5)", color: "#f87171", fontSize: 12.5 }}>
          {error}
        </div>
      ) : null}

      {/* Prominent Earnings & Live Dual-Mode KPIs */}
      <div className="pm-kpis">
        <div className="pm-kpi pm-kpi--hero">
          <div className="pm-kpi__label">
            Projected Daily Net (@ {(kwhRate * 100).toFixed(1)}¢ · {priceBasisLabel} PRL){status?.headlineEarnings?.basis === "60m-avg" ? " · 60m hash" : ""}
          </div>
          <div className="pm-kpi__value" style={{ color: anonymize ? "var(--color-muted)" : (hero?.netUsdPerDay ?? 0) >= 0 ? "#4ade80" : "#f87171" }}>
            {anonymize ? "••• / d" : `${fmtUsd(hero?.netUsdPerDay, true)} / d`}
          </div>
          <div className="pm-kpi__sub">
            {anonymize
              ? "Exact earnings hidden (press P to show)"
              : hero?.usdPerDay != null
                ? `Gross ${fmtPrl(hero.prlPerDay, 2)} (${fmtUsd(hero.usdPerDay)}) − ${fmtUsd(hero.powerCostPerDay)} elec`
                : "Fetching Pearl Research & Peryn stats…"}
          </div>
        </div>

        <div className="pm-kpi pm-kpi--hero">
          <div className="pm-kpi__label">
            Projected 30-Day Net ({priceBasisLabel} PRL){status?.headlineEarnings?.basis === "60m-avg" ? " · 60m hash" : ""}
          </div>
          <div className="pm-kpi__value" style={{ color: anonymize ? "var(--color-muted)" : (hero?.netUsdPerMonth ?? 0) >= 0 ? "#4ade80" : "#f87171" }}>
            {anonymize ? "••• / 30d" : `${fmtUsd(hero?.netUsdPerMonth, true)} / 30d`}
          </div>
          <div className="pm-kpi__sub">
            {anonymize
              ? "Exact earnings hidden (press P to show)"
              : hero?.usdPerMonth != null
                ? `Gross ${fmtPrl(hero.prlPerMonth, 1)} (${fmtUsd(hero.usdPerMonth)}) − ${fmtUsd(hero.powerCostPerMonth)} elec`
                : "—"}
          </div>
        </div>

        <div className="pm-kpi">
          <div className="pm-kpi__label">Actual Mining Earnings</div>
          <div className="pm-kpi__value" style={anonymize ? { color: "var(--color-muted)" } : undefined}>
            {anonymize
              ? "••• PRL"
              : status?.account?.totalEarnedPrl != null
                ? fmtPrl(status.account.totalEarnedPrl, 3)
                : "—"}
          </div>
          <div className="pm-kpi__sub">
            {status?.account
              ? anonymize
                ? `Owed ••• · Paid ••• · ${status.shares.accepted} sh (${fmtRelativeTs(status.shares.lastShareTs)})`
                : `${fmtUsd(status.account.totalEarnedUsd)} · Owed ${fmtPrl(status.account.owedPrl, 3)} · Paid ${fmtPrl(status.account.paidPrl, 3)} · ${status.shares.accepted} sh (${fmtRelativeTs(status.shares.lastShareTs)})`
              : "—"}
          </div>
        </div>

        <div className="pm-kpi">
          <div className="pm-kpi__label">
            Hashrate ({idleLabel}){status?.headlineEarnings?.basis === "60m-avg" ? " · 60m avg" : ""}
          </div>
          <div className="pm-kpi__value">
            {status
              ? `${(status.hashrate.avg60mTmacS ?? status.hashrate.clusterTmacS).toFixed(1)} T-MAC/s`
              : "—"}
          </div>
          <div className="pm-kpi__sub">
            {status
              ? `${status.inferringNow ? "Idle paused (inferring)" : `Live ${status.hashrate.clusterTmacS.toFixed(1)} T-MAC/s`} · ${liveClusterW.toFixed(0)}W · ${inferLabel}: ${status.inference.tflopsDone.toFixed(1)} TF`
              : "—"}
          </div>
        </div>
      </div>

      {/* Power Control + Dual-Series Hashrate Chart */}
      <div className="pm-grid2">
        <section className="pm-card">
          <div className="pm-card__head">
            <h2 className="pm-card__title">Idle Mining Thermal Target (Auto-Tuned)</h2>
            <span style={{ fontSize: 11.5, color: "var(--color-muted)" }}>
              Net of {(kwhRate * 100).toFixed(1)}¢/kWh electric · PRL {status?.market.prlPriceUsd ? `$${status.market.prlPriceUsd.toFixed(2)} (${priceBasisLabel})` : priceBasisLabel} · Preempts &lt;2 ms for {inferLabel}
            </span>
          </div>

          <div className="pm-profiles" role="group" aria-label="Idle mining thermal profiles">
            {PROFILE_CARDS.map((p) => {
              const wdMode = status?.watchdog?.mode ?? "thermal";
              const activeProf = status?.watchdog?.profile ?? status?.config.profile;
              const isSelected = draftPct === null && wdMode !== "manual" && activeProf === p.key;
              const proj = profileProjections[p.key];
              const netColor = anonymize
                ? "var(--color-muted)"
                : p.key === "off"
                  ? "var(--color-muted)"
                  : (proj?.netMonth ?? 0) >= 0
                    ? "#4ade80"
                    : "#f87171";
              return (
                <button
                  key={p.key}
                  type="button"
                  disabled={saving}
                  className={`pm-profile-btn ${isSelected ? "is-active" : ""} ${p.recommended ? "is-rec" : ""}`}
                  onClick={() => void applyProfile(p.key)}
                  title={`${p.label} (${p.targetTemp}): ${p.sub} · ~${p.typicalTmac} T-MAC/s · ~${p.typicalW}W`}
                >
                  <span className="pm-profile-btn__top">
                    <span className="pm-profile-btn__name">{p.label}</span>
                    {p.recommended ? <span className="pm-profile-btn__tag">Rec</span> : <span className="pm-profile-btn__pct">{p.targetTemp}</span>}
                  </span>
                  <span className="pm-profile-btn__sub" style={{ fontWeight: 700, fontVariantNumeric: "tabular-nums" }}>
                    {p.recommended ? `${p.targetTemp} · ${p.sub}` : p.sub}
                  </span>
                  <span className="pm-profile-btn__earn" style={{ color: netColor, fontWeight: 700, fontSize: 11.5, fontVariantNumeric: "tabular-nums" }}>
                    {p.key === "off"
                      ? "$0.00 net/d (infer only)"
                      : anonymize
                        ? "••• net/d · •••/mo"
                        : proj?.netDay != null
                          ? `${fmtUsd(proj.netDay, true)} net/d (${fmtUsd(proj.netMonth, true)}/mo)`
                          : "—"}
                  </span>
                  <span className="pm-profile-btn__meta">
                    {p.key === "off"
                      ? "~50 W floor · $0 elec"
                      : `~${p.typicalTmac} T-MAC/s · ${p.typicalW}W (−${fmtUsd(proj?.elecDay)} elec)`}
                  </span>
                </button>
              );
            })}
          </div>

          {status?.watchdog?.online ? (
            <div className={`pm-wd-bar pm-wd-bar--${status.watchdog.thermalState === "cooling" || status.watchdog.thermalState === "critical_cutoff" || status.watchdog.thermalState === "mem_guard" ? "warn" : "ok"}`}>
              <span>
                <b>Thermal Controller</b>:{" "}
                {status.watchdog.mode === "manual"
                  ? `Manual override (${status.watchdog.effectiveIdlePct}%) · hottest ${status.watchdog.hottestSpark} ${status.watchdog.hottestTempC.toFixed(1)}°C (crit ${status.watchdog.critTempC}°C)`
                  : status.watchdog.profile === "off"
                    ? `Idle mining off · hottest ${status.watchdog.hottestSpark} ${status.watchdog.hottestTempC.toFixed(1)}°C`
                    : status.watchdog.thermalState === "critical_cutoff"
                      ? `Critical cutoff on ${status.watchdog.hottestSpark} (${status.watchdog.hottestTempC.toFixed(1)}°C) → 0%`
                      : status.watchdog.thermalState === "mem_guard"
                        ? `Memory guard active → 0% · hottest ${status.watchdog.hottestSpark} ${status.watchdog.hottestTempC.toFixed(1)}°C`
                      : status.watchdog.thermalState === "infer_yield"
                        ? `Yielded to LLM inference (holding ${status.watchdog.effectiveIdlePct}% ready) · hottest ${status.watchdog.hottestSpark} ${status.watchdog.hottestTempC.toFixed(1)}°C`
                        : status.watchdog.thermalState === "post_infer_cool" || status.watchdog.thermalState === "cooling_hold"
                          ? `Settling ${status.watchdog.hottestSpark} (${status.watchdog.hottestTempC.toFixed(1)}°C → ≤ ${status.watchdog.targetTempC ?? status.watchdog.warnTempC}°C) · holding ${status.watchdog.effectiveIdlePct}%`
                          : status.watchdog.thermalState === "cooling"
                            ? `Cooling ${status.watchdog.hottestSpark} (${status.watchdog.hottestTempC.toFixed(1)}°C > ${status.watchdog.targetTempC ?? status.watchdog.warnTempC}°C) → auto ${status.watchdog.effectiveIdlePct}%`
                            : status.watchdog.thermalState === "ramping" || status.watchdog.thermalState === "ramping_hold"
                              ? `Headroom on ${status.watchdog.hottestSpark} (${status.watchdog.hottestTempC.toFixed(1)}°C < ${status.watchdog.targetTempC ?? status.watchdog.warnTempC}°C) → auto ${status.watchdog.effectiveIdlePct}%`
                          : status.watchdog.thermalState === "tracking"
                            ? `Adjusting to ≤ ${status.watchdog.targetTempC ?? status.watchdog.warnTempC}°C · hottest ${status.watchdog.hottestSpark} ${status.watchdog.hottestTempC.toFixed(1)}°C · starting ${status.watchdog.effectiveIdlePct}%`
                            : `Locked ${status.watchdog.hottestSpark} @ ${status.watchdog.hottestTempC.toFixed(1)}°C (target ≤ ${status.watchdog.targetTempC ?? status.watchdog.warnTempC}°C) · auto ${status.watchdog.effectiveIdlePct}%`}
              </span>
              {status.watchdog.thermalBackoffs > 0 ? (
                <span style={{ fontVariantNumeric: "tabular-nums" }}>
                  {status.watchdog.thermalBackoffs} auto-tune{status.watchdog.thermalBackoffs === 1 ? "" : "s"}
                </span>
              ) : null}
            </div>
          ) : null}

          <div className="pm-slider-row">
            <span style={{ fontSize: 11, color: "var(--color-muted)", whiteSpace: "nowrap" }}>
              {status?.watchdog?.mode === "manual" || draftPct !== null ? "Manual % Override" : "Auto-Tuned Power"}
            </span>
            <input
              type="range"
              min={0}
              max={100}
              step={1}
              value={currentPct}
              disabled={saving}
              onChange={(e) => setDraftPct(Number(e.target.value))}
              onMouseUp={() => { if (draftPct !== null) void applyPct(draftPct); }}
              onTouchEnd={() => { if (draftPct !== null) void applyPct(draftPct); }}
              onKeyUp={() => { if (draftPct !== null) void applyPct(draftPct); }}
              className="pm-slider"
              aria-label="Manual idle power percentage override"
            />
            <span className="pm-pct-pill">{currentPct}%</span>
          </div>

          {preview ? (
            <div className="pm-preview pm-preview--4">
              <div className="pm-preview__item">
                <span className="pm-preview__label">
                  {status?.watchdog?.mode === "thermal" && draftPct === null && (status?.watchdog?.targetTempC ?? 0) > 0
                    ? `Thermal Target ≤ ${status.watchdog.targetTempC}°C`
                    : `Manual Target @ ${currentPct}%`}
                </span>
                <span className="pm-preview__val">
                  {currentPct}% · ~{preview.estClusterW} W ({Math.round(preview.estClusterW / (status?.config.sparkCount || 4))} W/Spark)
                </span>
              </div>
              <div className="pm-preview__item">
                <span className="pm-preview__label">{idleLabel}</span>
                <span className="pm-preview__val">~{preview.estTmac.toFixed(1)} T-MAC/s</span>
              </div>
              <div className="pm-preview__item">
                <span className="pm-preview__label">Gross / Elec</span>
                <span className="pm-preview__val">
                  {anonymize ? "•••" : `${fmtUsd(preview.usdDay)} − ${fmtUsd(preview.elecCostDay)}`}
                </span>
              </div>
              <div className="pm-preview__item">
                <span className="pm-preview__label">Est. Net Profit</span>
                <span className="pm-preview__val" style={{ color: anonymize ? "var(--color-muted)" : (preview.netDay ?? 0) >= 0 ? "#4ade80" : "#f87171" }}>
                  {anonymize ? "•••/d" : `${fmtUsd(preview.netDay, true)}/d (${fmtUsd(preview.netDay != null ? preview.netDay * 30 : null, true)}/30d)`}
                </span>
              </div>
            </div>
          ) : null}

          <div className="pm-infer-row">
            <div className="pm-infer-info">
              <div className="pm-infer-title">
                <span>Inference Mining ({inferLabel})</span>
                <span className={`pm-badge ${inferEnabled ? "pm-badge--live" : "pm-badge--paused"}`}>
                  {inferEnabled ? "ON" : "OFF"}
                </span>
              </div>
              <div className="pm-infer-note">
                Zero-restart toggle across spark-1..4: prefill bypasses Pearl immediately (0% overhead); captured decode graphs bypass PoUW hashing/lottery live (restart cluster for stock decode GEMV).
              </div>
              {inferEnabled && status?.inference?.layersRegistered === 0 ? (
                <div className="pm-infer-note pm-infer-note--warn">
                  Engine started with PEARL_INFER_MINE=0 (0 FP8 layers registered) — restart cluster to activate inference mining.
                </div>
              ) : null}
            </div>
            <button
              type="button"
              disabled={inferSaving}
              aria-pressed={inferEnabled}
              className={`pm-infer-toggle ${inferEnabled ? "is-on" : "is-off"}`}
              onClick={() => void toggleInferMine()}
              title="Toggle FP8 inference PoUW across all 4 Sparks without restarting the engine"
            >
              <span className="pm-infer-toggle__dot" aria-hidden="true" />
              <span>{inferSaving ? "Applying…" : `Inference Mining: ${inferEnabled ? "ON" : "OFF"}`}</span>
            </button>
          </div>

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 11.5, color: "var(--color-muted)", flexWrap: "wrap", gap: 6 }}>
            <span>
              {saveMsg ? <strong style={{ color: "#4ade80" }}>{saveMsg}</strong> : "Live-applies across all 4 Sparks with zero restart."}
            </span>
            {status?.earnings.powerCostPerDay != null ? (
              <span>
                Mining elec: {anonymize ? "•••/d" : `${fmtUsd(status.earnings.powerCostPerDay)}/d`} ({status.earnings.miningKwhPerDay.toFixed(2)} kWh/d @ {(kwhRate * 100).toFixed(1)}¢)
              </span>
            ) : null}
          </div>
        </section>

        <section className="pm-card">
          <div className="pm-card__head">
            <h2 className="pm-card__title">Hashrate: {idleLabel} &amp; {inferLabel}</h2>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span style={{ fontSize: 11, color: "var(--color-muted)" }}>
                <span style={{ color: "#60a5fa" }}>■</span> {idleLabel} &nbsp;
                <span style={{ color: "#34d399" }}>■</span> {inferLabel}
              </span>
              <div className="pm-seg">
                <button type="button" className={chartMode === "5m" ? "is-active" : ""} onClick={() => setChartMode("5m")}>
                  5m
                </button>
                <button type="button" className={chartMode === "live" ? "is-active" : ""} onClick={() => setChartMode("live")}>
                  Live
                </button>
              </div>
            </div>
          </div>
          <DualHashrateChart points={chartPoints} idleLabel={idleLabel} inferLabel={inferLabel} />
          <div style={{ display: "flex", flexWrap: "wrap", gap: "6px 16px", fontSize: 11.5, color: "var(--color-muted)" }}>
            <span>
              Network: <b>{status?.market.networkHashrateMacS ? `${(status.market.networkHashrateMacS / 1e18).toFixed(2)} E-MAC/s` : "—"}</b>
            </span>
            <span>
              Block reward: <b>{status?.market.blockRewardPrl ? `${status.market.blockRewardPrl.toFixed(1)} PRL` : "—"}</b>
            </span>
            <span>
              Peryn 24h: <b>{status?.account?.hashrate24hTmac != null ? `${status.account.hashrate24hTmac.toFixed(1)} T-MAC/s` : "—"}</b>
            </span>
            <span>
              {inferLabel} proofs: <b>{status?.inference?.proofsAccepted ?? 0}/{status?.inference?.proofsSubmitted ?? 0}</b>
            </span>
          </div>
        </section>
      </div>

      {/* Simplified 4-Window Breakout & Projections (5m / 60m / 1d / 30d) */}
      <section className="pm-card">
        <div className="pm-card__head">
          <h2 className="pm-card__title">Recent Mining &amp; Projections (5m · 60m · 1d · 30d)</h2>
          <span style={{ fontSize: 11.5, color: "var(--color-muted)" }}>
            Tracked every 5m · Split by Idle ({idleLabel}) &amp; Inference ({inferLabel}) · PRL {status?.market.prlPriceUsd ? `$${status.market.prlPriceUsd.toFixed(2)} (${priceBasisLabel}${priceWindowRange ? `, ${priceWindowRange}` : ""})` : priceBasisLabel} · Electric {(kwhRate * 100).toFixed(1)}¢/kWh
          </span>
        </div>
        <table className="pm-table">
          <thead>
            <tr>
              <th>Window</th>
              <th className="num">{idleLabel} (Idle)</th>
              <th className="num">{inferLabel} (Inference)</th>
              <th className="num">Projected PRL</th>
              <th className="num">Gross USD</th>
              <th className="num">Electric</th>
              <th className="num">Projected Net</th>
            </tr>
          </thead>
          <tbody>
            {(status?.windows ?? []).map((w) => (
              <tr key={w.key}>
                <td style={{ fontWeight: 600, color: "var(--color-text-strong)" }}>
                  {w.label}
                  <div style={{ fontSize: 10.5, fontWeight: 400, color: "var(--color-muted)" }}>
                    {w.samples > 0 ? `${w.samples}×5m · ${w.idle.avgPowerW.toFixed(0)}W` : "live"}
                  </div>
                </td>
                <td className="num">
                  <b>{w.idle.avgTmacS.toFixed(1)} T-MAC/s</b>
                  <div style={{ fontSize: 10.5, color: "var(--color-muted)" }}>
                    {w.idle.sharesDelta > 0 ? `+${w.idle.sharesDelta} shares` : `${w.idle.avgTflopsS.toFixed(0)} TFLOP/s`}
                  </div>
                </td>
                <td className="num">
                  <b style={{ color: "#34d399" }}>{fmtFp8Rate(w.infer.avgTflopsS)}</b>
                  <div style={{ fontSize: 10.5, color: "var(--color-muted)" }}>
                    {w.infer.calls.toLocaleString()} calls · {w.infer.tflopsDone.toFixed(2)} TF
                  </div>
                </td>
                <td className="num">{anonymize ? "•••" : fmtPrl(w.projected.prl, w.key === "d30" ? 1 : 2)}</td>
                <td className="num">{anonymize ? "•••" : fmtUsd(w.projected.grossUsd)}</td>
                <td className="num">{anonymize ? "•••" : fmtUsd(w.projected.powerCostUsd)}</td>
                <td className="num" style={{ fontWeight: 700, color: anonymize ? "var(--color-muted)" : (w.projected.netUsd ?? 0) >= 0 ? "#4ade80" : "#f87171" }}>
                  {anonymize ? "•••" : fmtUsd(w.projected.netUsd, true)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="pm-card">
        <div className="pm-card__head">
          <h2 className="pm-card__title">4x DGX Spark Mining Fleet</h2>
          <span style={{ fontSize: 11.5, color: "var(--color-muted)" }}>
            Since boot: {status ? `${(status.hashrate.idleTflopsDone / 2).toFixed(1)} T-MACs (${idleLabel}) · ${status.hashrate.inferTflopsDone.toFixed(2)} TFLOPs (${inferLabel})` : "—"}
          </span>
        </div>
        <table className="pm-table">
          <thead>
            <tr>
              <th>Spark</th>
              <th>Status</th>
              <th className="num">GPU Power</th>
              <th className="num">Temp</th>
              <th className="num">GPU Util</th>
              <th className="num">Target Cap</th>
            </tr>
          </thead>
          <tbody>
            {sparkRows.map((row) => (
              <tr
                key={row.id}
                style={{ cursor: onSelectSpark ? "pointer" : undefined }}
                onClick={() => onSelectSpark?.(row.id)}
              >
                <td style={{ fontWeight: 600, color: "var(--color-text-strong)" }}>{row.name}</td>
                <td>
                  <span className={`pm-badge ${row.online ? "pm-badge--live" : "pm-badge--paused"}`}>
                    {row.online ? "Online" : "Offline"}
                  </span>
                </td>
                <td className="num">{row.powerW != null ? `${row.powerW.toFixed(1)} W` : "—"}</td>
                <td className="num">{row.tempC != null ? `${row.tempC.toFixed(0)} °C` : "—"}</td>
                <td className="num">{row.utilPct != null ? `${row.utilPct}%` : "—"}</td>
                <td className="num">{status ? `${status.config.idlePowerPct}% (~${status.config.targetWattsPerSpark} W)` : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      {status?.wallet && !anonymize ? (
        <div className="pm-footer-wallet">
          <div className="pm-wallet" title={status.wallet}>
            <span style={{ color: "var(--color-muted)" }}>Payout address:</span>
            <span>{status.wallet.slice(0, 12)}…{status.wallet.slice(-8)}.{status.worker}</span>
            <a href="https://app.peryn.ai/address" target="_blank" rel="noreferrer">
              Peryn ↗
            </a>
          </div>
        </div>
      ) : null}
    </div>
  );
}
