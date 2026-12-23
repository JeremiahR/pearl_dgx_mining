import { useCallback, useEffect, useState } from "react";
import {
  fetchPearlStatus,
  updatePearlProfile,
  type PearlMiningStatus,
  type PearlProfileKey,
} from "../../api/pearlClient";
import { usePearlAnonymize } from "../../hooks/usePearlAnonymize";
import "../../styles/mining.css";

interface PearlMiningCardProps {
  onOpenDetails?: () => void;
}

const QUICK_PROFILES: Array<{ key: PearlProfileKey; label: string; temp: string; rec?: boolean }> = [
  { key: "off", label: "Off", temp: "0%" },
  { key: "low", label: "Low 62°C", temp: "≤ 62°C" },
  { key: "med", label: "Med 70°C ★", temp: "≤ 70°C", rec: true },
  { key: "high", label: "High 78°C", temp: "≤ 78°C" },
];

export function PearlMiningCard({ onOpenDetails }: PearlMiningCardProps) {
  const [st, setSt] = useState<PearlMiningStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const { anonymize, toggle: toggleAnonymize } = usePearlAnonymize(true);

  const load = useCallback(async () => {
    try {
      setSt(await fetchPearlStatus());
    } catch {
      // Hide silently if backend not running Pearl
    }
  }, []);

  useEffect(() => {
    void load();
    const id = setInterval(() => void load(), 4000);
    return () => clearInterval(id);
  }, [load]);

  if (!st || (!st.minerOnline && !st.gatewayOnline)) return null;

  const selectProfile = async (profile: PearlProfileKey) => {
    setBusy(true);
    try {
      setSt(await updatePearlProfile(profile));
    } finally {
      setBusy(false);
    }
  };

  const activeProfile = st.watchdog?.profile ?? st.config.profile;

  const hero = st.headlineEarnings ?? st.earnings;
  const displayTmac = st.hashrate.avg60mTmacS ?? st.hashrate.clusterTmacS;
  const net = hero.netUsdPerDay;
  const netLabel =
    net != null ? `${net >= 0 ? "+" : "-"}$${Math.abs(net).toFixed(2)} net/d` : null;
  const is30dBasis = (st.market.prlPriceBasis ?? (st.market.prlPrice30dAvgUsd ? "30d_avg" : "spot")) === "30d_avg";
  const priceTag = is30dBasis ? "30d avg" : "spot";
  const priceTooltip = is30dBasis
    ? `Estimates use 30d avg PRL ($${st.market.prlPriceUsd?.toFixed(4) ?? "—"}, ${st.market.prlPriceWindowRange || "last 30d"})${st.market.prlPriceSpotUsd ? ` · live spot $${st.market.prlPriceSpotUsd.toFixed(4)}` : ""}`
    : `Estimates use live spot PRL ($${st.market.prlPriceUsd?.toFixed(4) ?? "—"})`;

  return (
    <section className="panel ov-card pm-ov-card" aria-label="Pearl Mining">
      <div className="pm-ov-row">
        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <span style={{ fontWeight: 600, fontSize: 12.5, color: "var(--color-text-strong)" }}>Pearl Mining</span>
          <span className={`pm-badge ${st.active ? "pm-badge--live" : "pm-badge--paused"}`}>
            {st.active ? `${(activeProfile || "custom").toUpperCase()} · ${st.config.idlePowerPct}%` : "Off"}
          </span>
          {st.watchdog?.online && st.watchdog.hottestTempC > 0 ? (
            <span
              className={`pm-badge ${
                st.watchdog.thermalState === "cooling" ||
                st.watchdog.thermalState === "critical_cutoff" ||
                st.watchdog.thermalState === "mem_guard"
                  ? "pm-badge--paused"
                  : ""
              }`}
              title={`Thermal watchdog: ${st.watchdog.hottestSpark} ${st.watchdog.hottestTempC.toFixed(1)}°C (warn ${st.watchdog.warnTempC}°C)`}
            >
              {st.watchdog.hottestTempC.toFixed(0)}°C
            </span>
          ) : null}
          {st.inference?.gatewayOnline && st.inference.certVersion === 4 ? (
            <span className="pm-badge pm-badge--proto" title={`Inference PoUW: ${st.labels?.infer ?? "testnet-fp8"}`}>
              {st.labels?.infer ?? "testnet-fp8"}
            </span>
          ) : null}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <button
            type="button"
            className={`pm-anon-btn pm-anon-btn--sm ${anonymize ? "is-active" : ""}`}
            aria-pressed={anonymize}
            onClick={toggleAnonymize}
            title="Hide exact earnings (shortcut: P)"
          >
            {anonymize ? "Hidden (P)" : "Hide (P)"}
          </button>
          {onOpenDetails ? (
            <button type="button" className="pm-link-btn" onClick={onOpenDetails}>
              Details →
            </button>
          ) : null}
        </div>
      </div>

      <div className="pm-ov-row">
        <div>
          <div className="pm-ov-stat">
            {displayTmac.toFixed(1)} T-MAC/s
            {hero.basis === "60m-avg" ? (
              <span style={{ fontSize: 10.5, fontWeight: 500, color: "var(--color-muted)", marginLeft: 5 }}>60m avg</span>
            ) : null}
          </div>
          <div className="pm-ov-sub">
            {anonymize ? (
              "Earnings hidden (P)"
            ) : (
              <>
                {hero.prlPerDay != null ? `${hero.prlPerDay.toFixed(2)} PRL/d` : "—"}
                {hero.usdPerDay != null ? ` ($${hero.usdPerDay.toFixed(2)})` : ""}
                {netLabel ? (
                  <span style={{ color: (net ?? 0) >= 0 ? "#4ade80" : "#f87171", fontWeight: 600 }}>
                    {" "}· {netLabel}
                  </span>
                ) : null}
              </>
            )}
          </div>
        </div>
        <div className="pm-ov-sub" style={{ textAlign: "right" }}>
          <div title={priceTooltip}>
            {st.market.prlPriceUsd ? `$${st.market.prlPriceUsd.toFixed(2)}/PRL (${priceTag})` : st.pool.split(":")[0]}
          </div>
          <div>
            {st.shares.accepted} shares · {st.protocol.toUpperCase()}
          </div>
        </div>
      </div>

      <div className="pm-presets">
        {QUICK_PROFILES.map((p) => (
          <button
            key={p.key}
            type="button"
            disabled={busy}
            className={`pm-preset ${st.watchdog?.mode !== "manual" && activeProfile === p.key ? "is-active" : ""}`}
            style={{ padding: "3px 8px", fontSize: 11 }}
            onClick={() => void selectProfile(p.key)}
            title={`Auto-tune cluster power to hold ${p.temp}`}
          >
            {p.label}
          </button>
        ))}
      </div>
    </section>
  );
}
