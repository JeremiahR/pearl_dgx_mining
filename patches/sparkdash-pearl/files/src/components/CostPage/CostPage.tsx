import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchTokenHistory } from "../../api/client";
import { fetchLlmTokenTotals } from "../../api/llmTokenClient";
import { fetchModelPrices } from "../../api/costClient";
import { fetchPearlStatus, type PearlMiningStatus } from "../../api/pearlClient";
import type { ModelPrice } from "../../api/costTypes";
import type { TokenHistory, TokenHistoryRow } from "../../api/types";
import { formatTokensCompact } from "../../shared/tokenFormat";
import { StackedBarChart, type BarBucket, type BarSeries } from "../ui/StackedBarChart";
import {
  RANGES,
  bucketLabel,
  bucketTitle,
  entriesFromTotals,
  rowsIn,
  tallyOf,
  trackedBuckets,
  windowFor,
  type Entry,
  type RangeKey,
  type Tally,
} from "../TokensPage/tokenStats";
import {
  AUTO_BEST_TEE_ID,
  blendedPerMillion,
  costBucketsResolved,
  costByLocalModel,
  costOfResolved,
  filterModels,
  fmtMoney,
  pearlRevenueSummary,
  priceLabel,
  type LocalModelCostRow,
  type PearlRevenueSummary,
} from "./costStats";
import "../../styles/tokens.css";
import "../../styles/cost.css";

const POLL_MS = 30_000;
const fmt = formatTokensCompact;
const MODEL_KEY = "sparkdash.cost.model.v3";

interface Usage {
  history: TokenHistory;
  /** Lifetime totals per model; null when that endpoint failed (All time then falls back to retained days). */
  lifetime: Entry[] | null;
}

interface Prices {
  models: ModelPrice[];
  at: number | null;
  stale: boolean;
}

export function CostPage() {
  const { t } = useTranslation("statistics");
  const [range, setRange] = useState<RangeKey>("7d");
  const [usage, setUsage] = useState<Usage | null>(null);
  const [prices, setPrices] = useState<Prices | null>(null);
  const [pearlStatus, setPearlStatus] = useState<PearlMiningStatus | null>(null);
  const [pricesError, setPricesError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  const [modelId, setModelId] = useState<string>(() => {
    try {
      return localStorage.getItem(MODEL_KEY) || AUTO_BEST_TEE_ID;
    } catch {
      return AUTO_BEST_TEE_ID;
    }
  });

  // Usage + Pearl revenue poll together; prices load once (and on retry) so a slow
  // or dead price source never holds the usage view hostage.
  useEffect(() => {
    let cancelled = false;
    const run = () => {
      Promise.all([
        fetchTokenHistory(),
        fetchLlmTokenTotals("all")
          .then((r) => r.series || [])
          .catch(() => null),
        fetchPearlStatus().catch(() => null),
      ])
        .then(([history, lifetimeSeries, pearl]) => {
          if (cancelled) return;
          setUsage({ history, lifetime: lifetimeSeries ? entriesFromTotals(lifetimeSeries) : null });
          if (pearl) setPearlStatus(pearl);
          setError(null);
        })
        .catch((e: unknown) => {
          if (!cancelled) setError(e instanceof Error ? e.message : t("cost.usageLoadFailed"));
        });
    };
    run();
    const id = setInterval(() => {
      if (!document.hidden) run();
    }, POLL_MS);
    const onVisible = () => {
      if (!document.hidden) run();
    };
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      cancelled = true;
      clearInterval(id);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [tick, t]);

  useEffect(() => {
    let cancelled = false;
    fetchModelPrices()
      .then((res) => {
        if (cancelled) return;
        setPrices({ models: res.models ?? [], at: res.fetchedAt ?? null, stale: res.stale ?? false });
        setPricesError(null);
      })
      .catch((e: unknown) => {
        if (!cancelled) setPricesError(e instanceof Error ? e.message : t("cost.catalogLoadFailed"));
      });
    return () => {
      cancelled = true;
    };
  }, [tick, t]);

  const selectModel = useCallback((id: string) => {
    setModelId(id);
    try {
      localStorage.setItem(MODEL_KEY, id);
    } catch {
      /* private mode: the pick just does not survive a reload */
    }
  }, []);

  const isAutoTee = modelId === AUTO_BEST_TEE_ID;

  const manualPrice = useMemo(
    () => (isAutoTee ? null : prices?.models.find((m) => m.id === modelId) ?? null),
    [prices, modelId, isAutoTee]
  );

  const hasCatalog = (prices?.models.length ?? 0) > 0;
  const pricingReady = hasCatalog && (isAutoTee || manualPrice != null);

  const pearlRev = useMemo(() => pearlRevenueSummary(pearlStatus), [pearlStatus]);

  const view = useMemo(() => {
    if (!usage || !prices || !pricingReady) return null;
    const { history, lifetime } = usage;
    const at = Date.now();
    const w = windowFor(range, history, at);
    const inRange: TokenHistoryRow[] = rowsIn(w.spec.unit === "hour" ? history.hour : history.day, w.keys);
    const useLifetime = range === "all" && lifetime != null;
    const priced: readonly Entry[] = useLifetime ? lifetime : inRange;
    const days =
      w.spec.count ?? (useLifetime ? trackedBuckets(w.firstKey, "day", at) ?? w.keys.length : w.keys.length);
    const override = isAutoTee ? null : manualPrice;
    return {
      w,
      inRange,
      days,
      cost: costOfResolved(priced, prices.models, override),
      tally: tallyOf(priced),
      buckets: costBucketsResolved(inRange, w.keys, prices.models, override),
      breakdown: costByLocalModel(priced, prices.models, override),
      useLifetime,
    };
  }, [usage, prices, pricingReady, range, isAutoTee, manualPrice]);

  const spec = RANGES.find((r) => r.key === range) ?? RANGES[1];
  const unitWord = costUnit(t, spec.unit);
  const rangePhrase = costRangePhrase(t, spec.key);
  const chartModelLabel = isAutoTee ? t("cost.autoTeeChartModel") : manualPrice?.id ?? "";

  const series: BarSeries[] = [
    { id: "input", label: t("cost.input"), color: "var(--color-accent)" },
    { id: "output", label: t("cost.output"), color: "var(--color-violet)" },
  ];
  const chartBuckets: BarBucket[] = (view?.buckets ?? []).map((b) => ({
    key: b.key,
    label: bucketLabel(b.key, spec.unit),
    title: bucketTitle(b.key, spec.unit),
    values: { input: b.input, output: b.output },
  }));

  return (
    <div className="tk cp">
      <header className="page-head">
        <div>
          <h1>{t("cost.title")}</h1>
          <p className="page-head__sub">{t("cost.subtitle")}</p>
        </div>
      </header>

      {error ? (
        <div className="panel tk-note tk-note--err" role="alert">
          <span>{usage ? t("cost.staleError", { error }) : t("cost.loadError", { error })}</span>
          <button type="button" className="btn btn--sm" onClick={() => setTick((v) => v + 1)}>
            {t("cost.retry")}
          </button>
        </div>
      ) : null}

      <section className="panel tk-card" aria-labelledby="cp-pick-title">
        <div className="tk-card__head">
          <div>
            <h2 id="cp-pick-title" className="tk-card__title">
              {t("cost.pricedAs")}
            </h2>
            {isAutoTee && hasCatalog ? (
              <p className="tk-card__sub">
                {t("cost.autoTeeSub", { count: view?.breakdown.length ?? 0 })}
              </p>
            ) : manualPrice ? (
              <PriceLine price={manualPrice} />
            ) : (
              <p className="tk-card__sub">{t("cost.chooseModel")}</p>
            )}
          </div>
          <ModelPicker
            models={prices?.models ?? []}
            selectedId={isAutoTee ? AUTO_BEST_TEE_ID : manualPrice?.id ?? null}
            onSelect={selectModel}
          />
        </div>
      </section>

      {view && pricingReady ? (
        <>
          <CostTiles
            cost={view.cost}
            tally={view.tally}
            range={spec}
            days={view.days}
            pearl={pearlRev}
          />

          <section className="panel tk-card" aria-labelledby="cp-chart-title">
            <div className="tk-card__head">
              <div>
                <h2 id="cp-chart-title" className="tk-card__title">
                  {t("cost.perUnit", { unit: unitWord })}
                </h2>
                <p className="tk-card__sub">
                  {t("cost.chartSummary", { range: rangePhrase, model: chartModelLabel })}
                  {view.useLifetime ? t("cost.retainedBuckets") : ""}
                </p>
              </div>
              <div className="tk-card__tools">
                <div className="seg" role="group" aria-label={t("cost.rangeAria")}>
                  {RANGES.map((r) => (
                    <button
                      key={r.key}
                      type="button"
                      className={r.key === range ? "is-on" : undefined}
                      aria-pressed={r.key === range}
                      onClick={() => setRange(r.key)}
                    >
                      {r.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
            <StackedBarChart
              buckets={chartBuckets}
              series={series}
              height={240}
              format={fmtMoney}
              unit="spent"
              empty={t("cost.emptyChart")}
              totalLabel={t("cost.total")}
              ariaLabel={t("cost.chartAria", { unit: unitWord, model: chartModelLabel })}
            />
            <ul className="legend tk-legend">
              {series.map((s) => (
                <li key={s.id} style={{ "--c": s.color } as React.CSSProperties}>
                  <span>{s.label}</span>
                  <em className="mono">{fmtMoney(s.id === "input" ? view.cost.inputCost : view.cost.outputCost)}</em>
                </li>
              ))}
            </ul>
          </section>

          {view.breakdown.length > 0 ? (
            <LocalModelBreakdown rows={view.breakdown} rangePhrase={rangePhrase} />
          ) : null}

          <section className="panel tk-card tk-about" aria-labelledby="cp-about-title">
            <h2 id="cp-about-title" className="tk-card__title">
              {t("cost.howPriced")}
            </h2>
            <ul>
              {isAutoTee ? (
                <li>{t("cost.autoTeeHowPriced")}</li>
              ) : manualPrice ? (
                <>
                  <li>
                    {t("cost.computedRate", {
                      input: fmtMoney(manualPrice.inputCostPerToken * 1_000_000),
                      output: fmtMoney(manualPrice.outputCostPerToken * 1_000_000),
                    })}
                  </li>
                  <li>
                    {manualPrice.cacheReadCostPerToken != null
                      ? t("cost.cachedRate", {
                          rate: fmtMoney(manualPrice.cacheReadCostPerToken * 1_000_000),
                          savings: fmtMoney(view.cost.cacheSavings),
                          range: rangePhrase,
                        })
                      : t("cost.noCachedRate")}
                  </li>
                </>
              ) : null}
              {pearlRev ? (
                <li>
                  {t("cost.pearlHowPriced", {
                    price: fmtMoney(pearlRev.price30dUsd),
                    window: pearlRev.windowRange || pearlRev.priceSource,
                  })}
                </li>
              ) : null}
              <li>
                {t("cost.catalogPrefix")}{" "}
                <a
                  href="https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json"
                  target="_blank"
                  rel="noreferrer"
                >
                  {t("cost.catalogLink")}
                </a>
                {t("cost.catalogSuffix", {
                  fetched: prices?.at ? t("cost.catalogFetched", { date: new Date(prices.at).toLocaleString() }) : "",
                  stale: prices?.stale ? t("cost.catalogStale") : "",
                })}
              </li>
              <li>{t("cost.tokenCounters")}</li>
            </ul>
          </section>
        </>
      ) : usage ? (
        pricesError ? (
          <div className="panel tk-note tk-note--err" role="status">
            <b>{t("cost.catalogError")}</b> {pricesError}
            <button type="button" className="btn btn--sm" onClick={() => setTick((v) => v + 1)}>
              {t("cost.retry")}
            </button>
          </div>
        ) : prices && prices.models.length === 0 ? (
          <div className="panel tk-note" role="status">
            <b>{t("cost.noPriceData")}</b> {t("cost.noPriceDataHelp")}
            <button type="button" className="btn btn--sm" onClick={() => setTick((v) => v + 1)}>
              {t("cost.retry")}
            </button>
          </div>
        ) : prices ? (
          <div className="panel tk-note" role="status">
            {t("cost.chooseModel")}
          </div>
        ) : (
          <div className="panel tk-note" role="status">
            {t("cost.loadingPrices")}
          </div>
        )
      ) : (
        <div className="panel tk-note" role="status">
          {t("cost.loading")}
        </div>
      )}
    </div>
  );
}

function LocalModelBreakdown({ rows, rangePhrase }: { rows: LocalModelCostRow[]; rangePhrase: string }) {
  const { t } = useTranslation("statistics");
  return (
    <section className="panel tk-card" aria-labelledby="cp-breakdown-title">
      <div className="tk-card__head">
        <div>
          <h2 id="cp-breakdown-title" className="tk-card__title">
            {t("cost.breakdownTitle")}
          </h2>
          <p className="tk-card__sub">{t("cost.breakdownSub", { range: rangePhrase })}</p>
        </div>
      </div>
      <div className="cp-table-wrap">
        <table className="cp-table">
          <thead>
            <tr>
              <th>{t("cost.colLocalModel")}</th>
              <th>{t("cost.colMatchedTee")}</th>
              <th className="num">{t("cost.colTokens")}</th>
              <th className="num">{t("cost.colInput")}</th>
              <th className="num">{t("cost.colOutput")}</th>
              <th className="num">{t("cost.colTotal")}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.localModelId}>
                <td className="mono">{r.localModelId}</td>
                <td>
                  <span className="mono">{r.matchedPrice.id}</span>
                  <span className="cp-table__sub">{priceLabel(r.matchedPrice)}</span>
                </td>
                <td className="num mono">{fmt(r.tally.total)}</td>
                <td className="num mono">{fmtMoney(r.cost.inputCost)}</td>
                <td className="num mono">{fmtMoney(r.cost.outputCost)}</td>
                <td className="num mono">
                  <b>{fmtMoney(r.cost.totalCost)}</b>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function PriceLine({ price }: { price: ModelPrice }) {
  const { t } = useTranslation("statistics");
  const ctx = [
    price.provider,
    price.maxInputTokens ? t("cost.context", { count: Math.round(price.maxInputTokens / 1000).toLocaleString("en-US") }) : null,
  ].filter(Boolean);
  return (
    <p className="tk-card__sub">
      <span className="mono">{price.id}</span>
      {ctx.length ? ` · ${ctx.join(" · ")}` : ""} · {priceLabel(price)}
    </p>
  );
}

function CostTiles({
  cost,
  tally,
  range,
  days,
  pearl,
}: {
  cost: { inputCost: number; outputCost: number; cacheSavings: number; totalCost: number };
  tally: Tally;
  range: (typeof RANGES)[number];
  /** Buckets the per-day average is spread over (All time: every tracked day). */
  days: number;
  pearl: PearlRevenueSummary | null;
}) {
  const { t } = useTranslation("statistics");
  const per = costUnit(t, range.unit);
  const rangePhrase = costRangePhrase(t, range.key);
  const blended = blendedPerMillion(cost.totalCost, tally.total);
  const outputShare = cost.totalCost > 0 ? cost.outputCost / cost.totalCost : 0;
  const cacheUnknown = tally.cacheReported === false;
  const fmtPrl = (v: number) => v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  return (
    <section className="tk-tiles" aria-label={t("cost.summaryAria", { range: rangePhrase })}>
      <Tile
        label={t("cost.totalCost")}
        value={fmtMoney(cost.totalCost)}
        sub={t("cost.forRange", { range: rangePhrase })}
        title={cost.totalCost.toFixed(6)}
      />
      {pearl ? (
        <Tile
          label={t("cost.pearlRevenue")}
          value={fmtMoney(pearl.totalUsd)}
          sub={t("cost.pearlRevenueSub", {
            total: fmtPrl(pearl.totalPrl),
            paid: fmtPrl(pearl.paidPrl),
            unpaid: fmtPrl(pearl.unpaidPrl),
            price: fmtMoney(pearl.price30dUsd),
          })}
          title={`${pearl.totalPrl.toFixed(6)} PRL (${pearl.paidPrl.toFixed(6)} paid + ${pearl.unpaidPrl.toFixed(6)} unpaid) @ $${pearl.price30dUsd.toFixed(6)}`}
          className="cp-tile--pearl"
        />
      ) : null}
      {pearl ? (
        <Tile
          label={t("cost.combinedValue")}
          value={fmtMoney(cost.totalCost + pearl.totalUsd)}
          sub={t("cost.combinedValueSub", {
            api: fmtMoney(cost.totalCost),
            range: rangePhrase,
            pearl: fmtMoney(pearl.totalUsd),
          })}
          title={(cost.totalCost + pearl.totalUsd).toFixed(6)}
          className="cp-tile--combined"
        />
      ) : null}
      <Tile
        label={t("cost.input")}
        value={fmtMoney(cost.inputCost)}
        sub={
          cacheUnknown
            ? t("cost.cacheUnknown", { prompt: fmt(tally.prompt) })
            : t("cost.cacheKnown", { prompt: fmt(tally.prompt), cached: fmt(tally.cached) })
        }
        title={cost.inputCost.toFixed(6)}
      />
      <Tile
        label={t("cost.output")}
        value={fmtMoney(cost.outputCost)}
        sub={t("cost.outputSub", { tokens: fmt(tally.generated), share: (outputShare * 100).toFixed(0) })}
        title={cost.outputCost.toFixed(6)}
      />
      <Tile
        label={t("cost.cacheSavings")}
        value={cost.cacheSavings > 0 ? fmtMoney(cost.cacheSavings) : "—"}
        sub={
          cost.cacheSavings > 0
            ? t("cost.cacheSavingsSub")
            : cacheUnknown
              ? t("cost.cacheUnknownShort")
              : t("cost.noCacheDiscount")
        }
      />
      <Tile
        label={t("cost.average", { unit: per })}
        value={fmtMoney(cost.totalCost / Math.max(1, days))}
        unit={t("cost.perUnitSuffix", { unit: per })}
        sub={t("cost.averageSub", { days, unit: per, tracked: range.count == null ? t("cost.tracked") : "" })}
      />
      <Tile
        label={t("cost.blendedRate")}
        value={blended == null ? "—" : `$${blended.toFixed(2)}`}
        unit={t("cost.perMillionTokens")}
        sub={t("cost.tokensPriced", { tokens: fmt(tally.total) })}
      />
    </section>
  );
}

function costRangePhrase(t: ReturnType<typeof useTranslation>["t"], range: RangeKey) {
  if (range === "24h") return t("cost.period24h");
  if (range === "7d") return t("cost.period7d");
  if (range === "14d") return t("cost.period14d");
  if (range === "30d") return t("cost.period30d");
  return t("cost.periodAll");
}

function costUnit(t: ReturnType<typeof useTranslation>["t"], unit: "hour" | "day") {
  return unit === "hour" ? t("cost.hour") : t("cost.day");
}

function Tile({
  label,
  value,
  unit,
  sub,
  title,
  className,
}: {
  label: string;
  value: string;
  unit?: string;
  sub?: string;
  title?: string;
  className?: string;
}) {
  return (
    <div className={className ? `tk-tile ${className}` : "tk-tile"} title={title}>
      <span className="eyebrow">{label}</span>
      <div className="big-num">
        {value}
        {unit ? <small>{unit}</small> : null}
      </div>
      {sub ? <p className="tk-tile__sub">{sub}</p> : null}
    </div>
  );
}

interface PickerOption {
  id: string;
  label: string;
  meta: string;
}

/** Searchable dropdown over Auto Best TEE + the whole catalog (thousands of chat models). */
function ModelPicker({
  models,
  selectedId,
  onSelect,
}: {
  models: ModelPrice[];
  selectedId: string | null;
  onSelect: (id: string) => void;
}) {
  const { t } = useTranslation("statistics");
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const rootRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const isAuto = selectedId === AUTO_BEST_TEE_ID;
  const selected = isAuto ? null : models.find((m) => m.id === selectedId) ?? null;

  const options = useMemo<PickerOption[]>(() => {
    const q = query.trim().toLowerCase();
    const out: PickerOption[] = [];
    const autoLabel = t("cost.autoTeeLabel");
    if (!q || "auto best tee".includes(q) || autoLabel.toLowerCase().includes(q) || q.includes("tee") || q.includes("auto")) {
      out.push({ id: AUTO_BEST_TEE_ID, label: autoLabel, meta: t("cost.autoTeeMeta") });
    }
    for (const m of filterModels(models, query)) {
      out.push({ id: m.id, label: m.id, meta: priceLabel(m) });
    }
    return out;
  }, [models, query, t]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, [open]);

  useEffect(() => {
    if (open) inputRef.current?.focus();
    else setActive(0);
  }, [open]);

  const pick = (id: string) => {
    onSelect(id);
    setOpen(false);
  };

  return (
    <div className="cp-picker" ref={rootRef}>
      <button type="button" className="cp-toggle" onClick={() => setOpen((v) => !v)} aria-haspopup="listbox" aria-expanded={open}>
        <span className="cp-toggle__id">
          {isAuto ? t("cost.autoTeeLabel") : selected ? selected.id : t("cost.chooseModelEllipsis")}
        </span>
        {isAuto ? (
          <span className="cp-toggle__price">{t("cost.autoTeeMeta")}</span>
        ) : selected ? (
          <span className="cp-toggle__price">{priceLabel(selected)}</span>
        ) : null}
      </button>
      {open ? (
        <div className="cp-pop" role="listbox" aria-label={t("cost.catalogAria")}>
          <div className="cp-search">
            <input
              ref={inputRef}
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setActive(0);
              }}
              onKeyDown={(e) => {
                if (e.key === "Escape") setOpen(false);
                else if (e.key === "ArrowDown") setActive((a) => Math.min(a + 1, options.length - 1));
                else if (e.key === "ArrowUp") setActive((a) => Math.max(a - 1, 0));
                else if (e.key === "Enter") {
                  const opt = options[active];
                  if (opt) pick(opt.id);
                  e.preventDefault();
                }
              }}
              placeholder={t("cost.searchPlaceholder", { count: models.length })}
              aria-label={t("cost.searchAria")}
            />
          </div>
          <ul className="cp-list">
            {options.map((opt, i) => (
              <li key={opt.id}>
                <button
                  type="button"
                  role="option"
                  aria-selected={opt.id === selectedId}
                  className={`cp-item${i === active ? " is-active" : ""}`}
                  onMouseEnter={() => setActive(i)}
                  onClick={() => pick(opt.id)}
                >
                  <span className="cp-item__id">{opt.label}</span>
                  <span className="cp-item__meta">{opt.meta}</span>
                </button>
              </li>
            ))}
            {options.length === 0 ? <li className="cp-empty">{t("cost.noModels", { query })}</li> : null}
          </ul>
        </div>
      ) : null}
    </div>
  );
}
