import { useCallback, useEffect, useState } from "react";
import { fetchPearlStatus, updatePearlIdlePct, type PearlMiningStatus } from "../../api/pearlClient";
import { usePearlAnonymize } from "../../hooks/usePearlAnonymize";
import "../../styles/mining.css";

interface PearlMiningCardProps {
  onOpenDetails?: () => void;
}

const QUICK_PCTS = [0, 20, 50, 100];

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

  const setPct = async (pct: number) => {
    setBusy(true);
    try {
      setSt(await updatePearlIdlePct(pct));
    } finally {
      setBusy(false);
    }
  };

  const net = st.earnings.netUsdPerDay;
  const netLabel =
    net != null ? `${net >= 0 ? "+" : "-"}$${Math.abs(net).toFixed(2)} net/d` : null;

  return (
    <section className="panel ov-card pm-ov-card" aria-label="Pearl Mining">
      <div className="pm-ov-row">
        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <span style={{ fontWeight: 600, fontSize: 12.5, color: "var(--color-text-strong)" }}>Pearl Mining</span>
          <span className={`pm-badge ${st.active ? "pm-badge--live" : "pm-badge--paused"}`}>
            {st.active ? `${st.config.idlePowerPct}%` : "Off"}
          </span>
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
          <div className="pm-ov-stat">{st.hashrate.clusterTmacS.toFixed(1)} T-MAC/s</div>
          <div className="pm-ov-sub">
            {anonymize ? (
              "Earnings hidden (P)"
            ) : (
              <>
                {st.earnings.prlPerDay != null ? `${st.earnings.prlPerDay.toFixed(2)} PRL/d` : "—"}
                {st.earnings.usdPerDay != null ? ` ($${st.earnings.usdPerDay.toFixed(2)})` : ""}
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
          <div>{st.market.prlPriceUsd ? `$${st.market.prlPriceUsd.toFixed(2)}/PRL` : st.pool.split(":")[0]}</div>
          <div>
            {st.shares.accepted} shares · {st.protocol.toUpperCase()}
          </div>
        </div>
      </div>

      <div className="pm-presets">
        {QUICK_PCTS.map((p) => (
          <button
            key={p}
            type="button"
            disabled={busy}
            className={`pm-preset ${Math.round(st.config.idlePowerPct) === p ? "is-active" : ""}`}
            style={{ padding: "3px 8px", fontSize: 11 }}
            onClick={() => void setPct(p)}
          >
            {p === 0 ? "Off" : p === 100 ? "Max" : `${p}%`}
          </button>
        ))}
      </div>
    </section>
  );
}
