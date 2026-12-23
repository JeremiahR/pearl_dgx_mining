#!/usr/bin/env python3
"""Fetch 30-day average Pearl (PRL) price and live Peryn network stats.

Zero-dependency Python 3 stdlib tool used for release notes, benchmark snapshots,
and reproducible mining economics.

Primary 30-day price source:
  1. CoinMarketCap keyless public data-api/v3:
     - detail/lite?slug=pearlresearch  -> CMC id + live spot price & 24h change
     - detail/chart?id=<id>&range=1M   -> ~700 hourly points across the last 30 days
  2. Fallback 30-day source:
     - CoinGecko coins/pearl-2/market_chart?vs_currency=usd&days=30
  3. Last-resort spot fallback:
     - CoinMarketCap live spot -> Coinbase PEARL-USD spot

Live Pearl network yield source:
  - Peryn public API: https://peryn.ai/api/live

Examples:
  python3 scripts/fetch_prl_price.py --out benchmarks/prl_price_30d.json --markdown
  python3 scripts/fetch_prl_price.py --self-test
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

CMC_LITE_URL = "https://api.coinmarketcap.com/data-api/v3/cryptocurrency/detail/lite?slug=pearlresearch"
CMC_CHART_URL_TMPL = "https://api.coinmarketcap.com/data-api/v3/cryptocurrency/detail/chart?id={cmc_id}&range=1M"
COINGECKO_30D_URL = "https://api.coingecko.com/api/v3/coins/pearl-2/market_chart?vs_currency=usd&days=30"
COINBASE_SPOT_URL = "https://api.coinbase.com/v2/prices/PEARL-USD/spot"
PERYN_LIVE_URL = "https://peryn.ai/api/live"

DEFAULT_CMC_ID = 41876
PEARL_BLOCK_TIME_S = 194.0  # Consensus 3m14s target block time
BLOCKS_PER_DAY = 86400.0 / PEARL_BLOCK_TIME_S
DEFAULT_KWH_RATE = 0.145
DUPLEX_J_PER_TF = 0.447  # Measured 36-trial 2x2 factorial marginal duplex energy (e2e_economic_crossover_v02.json)
IDLE_BASE_W_PER_SPARK = 12.5
DEFAULT_SPARK_COUNT = 4

# Reference 4x DGX Spark thermal profiles (matching sparkDash PearlMiningCard / MiningPage)
THERMAL_PROFILES = (
    ("Low (<=62C)", 40.0, 99.0),
    ("Med (<=70C, Rec)", 115.0, 175.0),
    ("High (<=78C)", 270.0, 325.0),
)

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 pearl-dgx-mining/1.0"


def _is_pos_finite(val: Any) -> bool:
    try:
        f = float(val)
        return math.isfinite(f) and f > 0.0
    except (TypeError, ValueError):
        return False


def _utc_date_from_ts(ts_sec: float) -> str:
    return dt.datetime.fromtimestamp(ts_sec, tz=dt.timezone.utc).strftime("%Y-%m-%d")


def _utc_iso_from_ts(ts_sec: float) -> str:
    return dt.datetime.fromtimestamp(ts_sec, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_json(url: str, timeout: float = 15.0) -> Any:
    """Fetch and decode JSON from a URL using stdlib urllib."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if status < 200 or status >= 300:
            raise RuntimeError(f"HTTP {status} from {url}")
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


def summarize_price_series(
    points: list[tuple[int, float]],
    *,
    source: str,
    window_days: int = 30,
    cmc_id: int | None = None,
) -> dict[str, Any] | None:
    """Compute exact 30-day statistics from sorted (timestamp_sec, price_usd) pairs."""
    cleaned: list[tuple[int, float]] = []
    for ts_raw, price_raw in points:
        try:
            ts_int = int(ts_raw)
            price = float(price_raw)
        except (TypeError, ValueError):
            continue
        if ts_int > 0 and math.isfinite(price) and price > 0.0:
            cleaned.append((ts_int, price))

    if not cleaned:
        return None

    cleaned.sort(key=lambda pair: pair[0])
    prices = [p for _, p in cleaned]
    start_ts = cleaned[0][0]
    end_ts = cleaned[-1][0]
    start_date = _utc_date_from_ts(start_ts)
    end_date = _utc_date_from_ts(end_ts)

    avg_usd = statistics.fmean(prices)
    median_usd = statistics.median(prices)
    min_usd = min(prices)
    max_usd = max(prices)
    stddev_usd = statistics.pstdev(prices) if len(prices) > 1 else 0.0

    summary: dict[str, Any] = {
        "source": source,
        "window_days": window_days,
        "start_date": start_date,
        "end_date": end_date,
        "window_range": f"{start_date}..{end_date}",
        "start_ts": start_ts,
        "end_ts": end_ts,
        "samples": len(prices),
        "avg_usd": round(avg_usd, 6),
        "median_usd": round(median_usd, 6),
        "min_usd": round(min_usd, 6),
        "max_usd": round(max_usd, 6),
        "stddev_usd": round(stddev_usd, 6),
    }
    if cmc_id is not None:
        summary["cmc_id"] = cmc_id
    return summary


def parse_cmc_lite(payload: Any) -> dict[str, Any]:
    """Parse CoinMarketCap detail/lite response for id, spot price, and 24h change."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        raise ValueError("CMC lite payload missing 'data' object")

    raw_id = data.get("id")
    cmc_id = DEFAULT_CMC_ID
    try:
        if raw_id is not None and not isinstance(raw_id, bool):
            parsed_id = float(raw_id)
            if math.isfinite(parsed_id) and parsed_id > 0 and parsed_id.is_integer():
                cmc_id = int(parsed_id)
    except (TypeError, ValueError):
        cmc_id = DEFAULT_CMC_ID
    stats = data.get("statistics") if isinstance(data.get("statistics"), dict) else {}
    spot = stats.get("price")
    if not _is_pos_finite(spot):
        raise ValueError("CMC lite payload missing positive statistics.price")

    chg_raw = stats.get("priceChangePercentage24h")
    chg_24h: float | None = None
    try:
        chg_f = float(chg_raw)
        if math.isfinite(chg_f):
            chg_24h = round(chg_f, 4)
    except (TypeError, ValueError):
        chg_24h = None

    return {
        "cmc_id": cmc_id,
        "price_usd": round(float(spot), 6),
        "change_24h_pct": chg_24h,
        "source": "CoinMarketCap (detail/lite slug=pearlresearch)",
    }


def parse_cmc_30d_chart(payload: Any, *, cmc_id: int = DEFAULT_CMC_ID) -> dict[str, Any] | None:
    """Parse CoinMarketCap detail/chart?range=1M response into a 30-day summary."""
    data = payload.get("data") if isinstance(payload, dict) else None
    points_map = data.get("points") if isinstance(data, dict) else None
    if not isinstance(points_map, dict) or not points_map:
        return None

    series: list[tuple[int, float]] = []
    for ts_key, entry in points_map.items():
        if not isinstance(entry, dict):
            continue
        vec = entry.get("v")
        if not isinstance(vec, list) or not vec:
            vec = entry.get("c")
        if not isinstance(vec, list) or not vec:
            continue
        try:
            ts_sec = int(float(ts_key))
            price = float(vec[0])
        except (TypeError, ValueError):
            continue
        if ts_sec > 0 and math.isfinite(price) and price > 0.0:
            series.append((ts_sec, price))

    return summarize_price_series(
        series,
        source="CoinMarketCap (detail/chart range=1M)",
        window_days=30,
        cmc_id=cmc_id,
    )


def parse_coingecko_30d_chart(payload: Any) -> dict[str, Any] | None:
    """Parse CoinGecko market_chart?days=30 response into a 30-day summary."""
    prices = payload.get("prices") if isinstance(payload, dict) else None
    if not isinstance(prices, list) or not prices:
        return None

    series: list[tuple[int, float]] = []
    for row in prices:
        if not isinstance(row, list) or len(row) < 2:
            continue
        try:
            ts_sec = int(float(row[0]) / 1000.0)
            price = float(row[1])
        except (TypeError, ValueError):
            continue
        if ts_sec > 0 and math.isfinite(price) and price > 0.0:
            series.append((ts_sec, price))

    return summarize_price_series(
        series,
        source="CoinGecko (coins/pearl-2/market_chart days=30)",
        window_days=30,
    )


def parse_coinbase_spot(payload: Any) -> dict[str, Any]:
    """Parse Coinbase PEARL-USD spot price response."""
    data = payload.get("data") if isinstance(payload, dict) else None
    amt = data.get("amount") if isinstance(data, dict) else None
    if not _is_pos_finite(amt):
        raise ValueError("Coinbase payload missing positive data.amount")
    return {
        "price_usd": round(float(amt), 6),
        "change_24h_pct": None,
        "source": "Coinbase (PEARL-USD spot)",
    }


def parse_peryn_live(payload: Any, active_price_usd: float | None = None) -> dict[str, Any]:
    """Parse Peryn /api/live pool statistics and derive per-T-MAC/s yield."""
    pool = payload.get("pool") if isinstance(payload, dict) else None
    if not isinstance(pool, dict):
        raise ValueError("Peryn payload missing 'pool' object")

    if "networkHashrate" not in pool or "blockRewardPrl" not in pool:
        raise ValueError("Peryn payload missing networkHashrate or blockRewardPrl")
    try:
        net_hashrate = float(pool["networkHashrate"])
        block_reward = float(pool["blockRewardPrl"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Peryn payload has non-numeric networkHashrate or blockRewardPrl: {exc}") from exc
    if not (_is_pos_finite(net_hashrate) and _is_pos_finite(block_reward)):
        raise ValueError("Peryn payload missing valid networkHashrate or blockRewardPrl")

    daily_network_prl = BLOCKS_PER_DAY * block_reward
    prl_per_day_per_tmac = (1e12 / net_hashrate) * daily_network_prl
    usd_per_day_per_tmac = (
        prl_per_day_per_tmac * active_price_usd if _is_pos_finite(active_price_usd) else None
    )

    def _opt_float(key: str, ndigits: int = 6) -> float | None:
        v = pool.get(key)
        try:
            f = float(v)
            return round(f, ndigits) if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    def _opt_int(key: str) -> int | None:
        v = pool.get(key)
        try:
            return int(v)
        except (TypeError, ValueError):
            return None

    return {
        "source": f"Peryn ({PERYN_LIVE_URL})",
        "network_height": _opt_int("networkHeight"),
        "network_difficulty": _opt_float("networkDifficulty", 4),
        "network_hashrate_mac_s": net_hashrate,
        "network_hashrate_emac_s": round(net_hashrate / 1e18, 4),
        "block_reward_prl": round(block_reward, 6),
        "pool_share_of_network": _opt_float("shareOfNetwork", 6),
        "active_workers_last_hour": _opt_int("activeWorkersLastHour"),
        "target_block_time_s": PEARL_BLOCK_TIME_S,
        "blocks_per_day": round(BLOCKS_PER_DAY, 6),
        "daily_network_prl": round(daily_network_prl, 4),
        "prl_per_day_per_tmac": round(prl_per_day_per_tmac, 8),
        "usd_per_day_per_tmac": round(usd_per_day_per_tmac, 8) if usd_per_day_per_tmac is not None else None,
    }


def compute_workload_estimates(
    network: dict[str, Any] | None,
    active_price_usd: float | None,
    *,
    kwh_rate: float = DEFAULT_KWH_RATE,
) -> dict[str, Any] | None:
    """Compute per-TF and per-key-workload PRL & USD gross/net estimates at active_price_usd.

    Unit conversion: 1 MAC = 2 FLOPs => 1 TF = 0.5 T-MAC, 1 T-MAC/s for 1 day = 172,800 TF.
    Marginal duplex electricity uses measured 0.447 J/TF (e2e_economic_crossover_v02.json).
    """
    if not network or not _is_pos_finite(active_price_usd):
        return None
    prl_per_day_per_tmac = network.get("prl_per_day_per_tmac")
    if not _is_pos_finite(prl_per_day_per_tmac):
        return None
    kwh = float(kwh_rate)
    if not math.isfinite(kwh) or kwh < 0.0:
        raise ValueError(f"kwh_rate must be a non-negative finite number, got {kwh_rate!r}")

    price = float(active_price_usd)
    prl_day_tmac = float(prl_per_day_per_tmac)
    prl_per_tmac = prl_day_tmac / 86400.0
    prl_per_tf = prl_per_tmac * 0.5  # 1 TF = 0.5 T-MAC
    prl_per_1m_tf = prl_per_tf * 1_000_000.0
    usd_per_1m_tf = prl_per_1m_tf * price
    duplex_elec_usd_per_1m_tf = (1_000_000.0 * DUPLEX_J_PER_TF / 3_600_000.0) * kwh
    duplex_net_usd_per_1m_tf = usd_per_1m_tf - duplex_elec_usd_per_1m_tf
    duplex_margin_pct = (duplex_net_usd_per_1m_tf / usd_per_1m_tf) * 100.0 if usd_per_1m_tf > 0.0 else 0.0

    prl_day_tfs = prl_day_tmac * 0.5  # 1 TF/s = 0.5 T-MAC/s
    usd_day_tfs = prl_day_tfs * price

    # Per-1,000-request prompt-prefill workloads (V4 FP8 useful PoUW, mainnet-parity estimate)
    prl_64k_1k = 236.0 * 1000.0 * prl_per_tf
    prl_92k_1k = 346.0 * 1000.0 * prl_per_tf
    prl_256k_1k = 1005.0 * 1000.0 * prl_per_tf

    # Sustained duplex inference (44 TF/s = 22 T-MAC/s, 24h/day * 30d)
    prl_44tfs_30d = 44.0 * prl_day_tfs * 30.0
    # Sustained idle mining (260 T-MAC/s, 18h/day = 75% duty * 30d)
    prl_260tmac_18h_30d = 260.0 * (18.0 / 24.0) * prl_day_tmac * 30.0
    # Sustained idle mining (260 T-MAC/s, 24h/day * 30d)
    prl_260tmac_24h_30d = 260.0 * prl_day_tmac * 30.0

    return {
        "price_usd_used": round(price, 6),
        "flops_per_mac": 2,
        "duplex_j_per_tf": DUPLEX_J_PER_TF,
        "kwh_rate_usd": round(kwh, 6),
        "prl_per_1m_tf": round(prl_per_1m_tf, 6),
        "usd_per_1m_tf": round(usd_per_1m_tf, 6),
        "duplex_elec_usd_per_1m_tf": round(duplex_elec_usd_per_1m_tf, 6),
        "duplex_net_usd_per_1m_tf": round(duplex_net_usd_per_1m_tf, 6),
        "duplex_margin_pct": round(duplex_margin_pct, 2),
        "prl_per_day_per_tfs": round(prl_day_tfs, 8),
        "usd_per_day_per_tfs": round(usd_day_tfs, 8),
        "est_64k_236tf_per_1k_reqs_prl": round(prl_64k_1k, 6),
        "est_64k_236tf_per_1k_reqs_usd": round(prl_64k_1k * price, 4),
        "est_92k_346tf_per_1k_reqs_prl": round(prl_92k_1k, 6),
        "est_92k_346tf_per_1k_reqs_usd": round(prl_92k_1k * price, 4),
        "est_256k_1005tf_per_1k_reqs_prl": round(prl_256k_1k, 6),
        "est_256k_1005tf_per_1k_reqs_usd": round(prl_256k_1k * price, 4),
        "est_44tfs_monthly_prl": round(prl_44tfs_30d, 4),
        "est_44tfs_monthly_gross_usd": round(prl_44tfs_30d * price, 2),
        "est_260tmac_18h_monthly_prl": round(prl_260tmac_18h_30d, 4),
        "est_260tmac_18h_monthly_gross_usd": round(prl_260tmac_18h_30d * price, 2),
        "est_260tmac_24h_monthly_prl": round(prl_260tmac_24h_30d, 4),
        "est_260tmac_24h_monthly_gross_usd": round(prl_260tmac_24h_30d * price, 2),
    }


def collect_prl_snapshot(
    *,
    fetcher: Callable[[str, float], Any] | None = None,
    timeout: float = 15.0,
    now_ts: int | None = None,
    kwh_rate: float = DEFAULT_KWH_RATE,
) -> dict[str, Any]:
    """Fetch 30-day average PRL price, live spot price, and Peryn network stats."""
    fetch_fn = fetcher if fetcher is not None else fetch_json
    ts = int(now_ts if now_ts is not None else time.time())
    errors: list[str] = []

    cmc_id = DEFAULT_CMC_ID
    spot: dict[str, Any] | None = None

    # 1. CoinMarketCap lite -> id + live spot
    try:
        lite_payload = fetch_fn(CMC_LITE_URL, timeout)
        parsed_lite = parse_cmc_lite(lite_payload)
        cmc_id = parsed_lite["cmc_id"]
        spot = {
            "price_usd": parsed_lite["price_usd"],
            "change_24h_pct": parsed_lite["change_24h_pct"],
            "source": parsed_lite["source"],
        }
    except Exception as exc:
        errors.append(f"cmc_lite: {exc}")

    # 2. Primary 30-day historical chart: CoinMarketCap range=1M
    price_30d: dict[str, Any] | None = None
    try:
        chart_url = CMC_CHART_URL_TMPL.format(cmc_id=cmc_id)
        chart_payload = fetch_fn(chart_url, timeout)
        price_30d = parse_cmc_30d_chart(chart_payload, cmc_id=cmc_id)
        if price_30d is None:
            errors.append("cmc_chart_1m: no valid price points returned")
    except Exception as exc:
        errors.append(f"cmc_chart_1m: {exc}")

    # 3. Fallback 30-day historical chart: CoinGecko days=30
    if price_30d is None:
        try:
            cg_payload = fetch_fn(COINGECKO_30D_URL, timeout)
            price_30d = parse_coingecko_30d_chart(cg_payload)
            if price_30d is None:
                errors.append("coingecko_30d: no valid price points returned")
        except Exception as exc:
            errors.append(f"coingecko_30d: {exc}")

    # 4. Spot fallback via Coinbase if CMC lite failed
    if spot is None:
        try:
            cb_payload = fetch_fn(COINBASE_SPOT_URL, timeout)
            spot = parse_coinbase_spot(cb_payload)
        except Exception as exc:
            errors.append(f"coinbase_spot: {exc}")

    # Active valuation price: 30d average preferred, spot only if 30d unavailable
    if price_30d is not None and _is_pos_finite(price_30d.get("avg_usd")):
        basis = "30d_avg"
        active_price_usd = price_30d["avg_usd"]
    elif spot is not None and _is_pos_finite(spot.get("price_usd")):
        basis = "spot"
        active_price_usd = spot["price_usd"]
    else:
        basis = None
        active_price_usd = None

    # 5. Live Peryn network stats
    network: dict[str, Any] | None = None
    try:
        peryn_payload = fetch_fn(PERYN_LIVE_URL, timeout)
        network = parse_peryn_live(peryn_payload, active_price_usd=active_price_usd)
    except Exception as exc:
        errors.append(f"peryn_live: {exc}")

    workload_estimates = compute_workload_estimates(network, active_price_usd, kwh_rate=kwh_rate)

    return {
        "schema_version": 1,
        "fetched_at_utc": _utc_iso_from_ts(ts),
        "fetched_at_ts": ts,
        "basis": basis,
        "active_price_usd": active_price_usd,
        "price_30d": price_30d,
        "spot": spot,
        "network": network,
        "workload_estimates": workload_estimates,
        "errors": errors,
    }


def render_markdown(
    snapshot: dict[str, Any],
    *,
    kwh_rate: float = DEFAULT_KWH_RATE,
    spark_count: int = DEFAULT_SPARK_COUNT,
) -> str:
    """Render a release-note-ready economics callout & table."""
    basis = snapshot.get("basis")
    active_price = snapshot.get("active_price_usd")
    p30 = snapshot.get("price_30d")
    spot = snapshot.get("spot")
    net = snapshot.get("network")

    lines: list[str] = []
    lines.append("### Pearl (`PRL`) Mining Economics Snapshot (30-Day Average PRL Price)")
    lines.append("")

    if basis == "30d_avg" and p30:
        callout = (
            f"> **Valuation Basis:** All USD mining estimates use the **30-day average `PRL` price** of "
            f"**`${p30['avg_usd']:.4f}/PRL`** over **`{p30['window_range']}`** "
            f"(UTC, `{p30['samples']}` samples; median `${p30['median_usd']:.4f}`, "
            f"min `${p30['min_usd']:.4f}`, max `${p30['max_usd']:.4f}`; source: {p30['source']})."
        )
        if spot and _is_pos_finite(spot.get("price_usd")):
            chg = spot.get("change_24h_pct")
            chg_str = f" ({chg:+.1f}% 24h)" if chg is not None else ""
            callout += f" Live spot at snapshot: `${spot['price_usd']:.4f}/PRL`{chg_str}."
        lines.append(callout)
    elif active_price is not None:
        lines.append(
            f"> **Valuation Basis:** 30-day chart unavailable at snapshot; fell back to live spot "
            f"**`${active_price:.4f}/PRL`** (source: {(spot or {}).get('source', 'unknown')})."
        )
    else:
        lines.append("> **Valuation Basis:** PRL price unavailable at snapshot.")

    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Snapshot Timestamp (UTC) | `{snapshot.get('fetched_at_utc', 'n/a')}` |")
    if p30:
        lines.append(f"| **30-Day Avg PRL Price (`{p30['window_range']}`)** | **`${p30['avg_usd']:.4f}`** |")
        lines.append(f"| 30-Day Median / Min–Max (`n={p30['samples']}`) | `${p30['median_usd']:.4f}` (`${p30['min_usd']:.4f}`–`${p30['max_usd']:.4f}`) |")
    if spot and _is_pos_finite(spot.get("price_usd")):
        lines.append(f"| Live Spot PRL Price (Reference Only) | `${spot['price_usd']:.4f}` |")
    if net:
        lines.append(f"| Peryn Network Hashrate (Block `#{net.get('network_height', 'n/a')}`) | `{net['network_hashrate_emac_s']:.2f} E-MAC/s` |")
        lines.append(f"| Block Reward / Pool Share | `{net['block_reward_prl']:.4f} PRL` / `{(net.get('pool_share_of_network') or 0) * 100:.2f}%` |")
        lines.append(f"| Yield per `1 T-MAC/s` | `{net['prl_per_day_per_tmac']:.6f} PRL/day` (`${(net.get('usd_per_day_per_tmac') or 0):.4f}/day`) |")

    if net and _is_pos_finite(active_price):
        prl_per_tmac = net["prl_per_day_per_tmac"]
        base_cluster_w = IDLE_BASE_W_PER_SPARK * spark_count
        lines.append("")
        lines.append(
            f"#### Reference 4x DGX Spark Idle Profiles (@ `${active_price:.4f}/PRL` "
            f"{'30d avg' if basis == '30d_avg' else 'spot'}, `${kwh_rate:.3f}/kWh`, "
            f"`{base_cluster_w:.0f} W` idle floor)"
        )
        lines.append("")
        lines.append("| Profile | Typical Hashrate | Cluster Power | Est. PRL/day | Gross USD/day | Incremental Elec/day | Net USD/day | Net USD/30d |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for label, tmac, cluster_w in THERMAL_PROFILES:
            inc_w = max(0.0, cluster_w - base_cluster_w)
            elec_day = ((inc_w * 24.0) / 1000.0) * kwh_rate
            prl_day = tmac * prl_per_tmac
            gross_day = prl_day * active_price
            net_day = gross_day - elec_day
            net_30d = net_day * 30.0
            net_day_str = f"+${net_day:.2f}" if net_day >= 0 else f"-${abs(net_day):.2f}"
            net_30d_str = f"+${net_30d:.2f}" if net_30d >= 0 else f"-${abs(net_30d):.2f}"
            lines.append(
                f"| {label} | `{tmac:.0f} T-MAC/s` | `{cluster_w:.0f} W` | `{prl_day:.3f} PRL` | "
                f"`${gross_day:.2f}` | `${elec_day:.2f}` | **`{net_day_str}`** | **`{net_30d_str}`** |"
            )

    wl = snapshot.get("workload_estimates")
    if wl and _is_pos_finite(active_price):
        basis_tag = "30d avg" if basis == "30d_avg" else "spot"
        lines.append("")
        lines.append(
            f"#### Key Workload & Per-TF Gross USD Estimates (@ `${active_price:.4f}/PRL` {basis_tag})"
        )
        lines.append("")
        lines.append(
            "> *Note:* `V4 FP8` useful inference PoUW figures (`TF` / `TF/s`) represent **mainnet-parity gross estimates** "
            "(useful PoUW is currently on `testnet2` until mainnet activation); `V3 INT7` standalone idle (`T-MAC/s`) earns on **mainnet today**."
        )
        lines.append("")
        lines.append("| Workload / Metric | Compute | Est. PRL | Gross USD |")
        lines.append("|---|---|---:|---:|")
        lines.append(
            f"| Per `1,000,000 TF` (`1M TF` = `500K T-MAC`) | `1,000,000 TF` | `{wl['prl_per_1m_tf']:.5f} PRL` | **`${wl['usd_per_1m_tf']:.4f}`** |"
        )
        lines.append(
            f"| `64K` prompt prefill (`236 TF/req` × `1,000 reqs`) | `236,000 TF` | `{wl['est_64k_236tf_per_1k_reqs_prl']:.5f} PRL` | **`${wl['est_64k_236tf_per_1k_reqs_usd']:.4f}`** |"
        )
        lines.append(
            f"| `92K` canonical prompt (`346 TF/req` × `1,000 reqs`) | `346,000 TF` | `{wl['est_92k_346tf_per_1k_reqs_prl']:.5f} PRL` | **`${wl['est_92k_346tf_per_1k_reqs_usd']:.4f}`** |"
        )
        lines.append(
            f"| `256K` long-context prompt (`1,005 TF/req` × `1,000 reqs`) | `1,005,000 TF` | `{wl['est_256k_1005tf_per_1k_reqs_prl']:.5f} PRL` | **`${wl['est_256k_1005tf_per_1k_reqs_usd']:.4f}`** |"
        )
        lines.append(
            f"| Sustained `44 TF/s` duplex inference (`24h/d × 30d`, `V4 FP8` parity) | `44 TF/s` (`22 T-MAC/s`) | `{wl['est_44tfs_monthly_prl']:.2f} PRL/mo` | **`${wl['est_44tfs_monthly_gross_usd']:.2f}/mo`** |"
        )
        lines.append(
            f"| Idle mining `260 T-MAC/s` (`18h/d × 30d`, `V3 INT7` mainnet) | `260 T-MAC/s` (`75%` duty) | `{wl['est_260tmac_18h_monthly_prl']:.2f} PRL/mo` | **`${wl['est_260tmac_18h_monthly_gross_usd']:.2f}/mo`** |"
        )
        lines.append(
            f"| Idle mining `260 T-MAC/s` (`24h/d × 30d`, `V3 INT7` mainnet) | `260 T-MAC/s` (`100%` duty) | `{wl['est_260tmac_24h_monthly_prl']:.2f} PRL/mo` | **`${wl['est_260tmac_24h_monthly_gross_usd']:.2f}/mo`** |"
        )

    return "\n".join(lines)


def write_json_atomic(out_path: Path, data: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)


def run_self_test() -> int:
    """Run deterministic offline self-tests covering primary & fallback paths."""
    sample_lite = {
        "data": {
            "id": 41876,
            "statistics": {"price": 1.48, "priceChangePercentage24h": 5.2},
        }
    }
    sample_chart = {
        "data": {
            "points": {
                "1795406400": {"v": [2.00, 1000000.0]},
                "1796702400": {"v": [1.50, 1000000.0]},
                "1798000923": {"v": [1.30, 1000000.0]},
            }
        }
    }
    sample_peryn = {
        "pool": {
            "networkHashrate": 100e18,
            "blockRewardPrl": 2000.0,
            "shareOfNetwork": 0.17,
            "networkHeight": 160724,
            "networkDifficulty": 67000000.0,
            "activeWorkersLastHour": 34000,
        }
    }

    def fake_fetch_primary(url: str, _timeout: float) -> Any:
        if "detail/lite" in url:
            return sample_lite
        if "detail/chart" in url:
            return sample_chart
        if "peryn.ai" in url:
            return sample_peryn
        raise RuntimeError(f"Unexpected URL {url}")

    snap = collect_prl_snapshot(fetcher=fake_fetch_primary, now_ts=1798001000)
    assert snap["basis"] == "30d_avg", snap
    assert abs(snap["active_price_usd"] - 1.6) < 1e-6, snap["active_price_usd"]
    assert snap["price_30d"]["samples"] == 3
    assert snap["price_30d"]["median_usd"] == 1.5
    assert snap["price_30d"]["min_usd"] == 1.3
    assert snap["price_30d"]["max_usd"] == 2.0
    assert snap["price_30d"]["window_range"] == "2026-11-23..2026-12-23", snap["price_30d"]
    assert snap["spot"]["price_usd"] == 1.48
    expected_prl_tmac = (1e12 / 100e18) * (BLOCKS_PER_DAY * 2000.0)
    assert abs(snap["network"]["prl_per_day_per_tmac"] - expected_prl_tmac) < 1e-8
    wl = snap["workload_estimates"]
    assert wl is not None
    expected_usd_1m_tf = (expected_prl_tmac / 172800.0) * 1_000_000.0 * 1.6
    assert abs(wl["usd_per_1m_tf"] - expected_usd_1m_tf) < 1e-5
    expected_elec_1m_tf = (1_000_000.0 * DUPLEX_J_PER_TF / 3_600_000.0) * DEFAULT_KWH_RATE
    expected_margin_pct = ((expected_usd_1m_tf - expected_elec_1m_tf) / expected_usd_1m_tf) * 100.0
    assert abs(wl["duplex_elec_usd_per_1m_tf"] - expected_elec_1m_tf) < 1e-5
    assert abs(wl["duplex_net_usd_per_1m_tf"] - (expected_usd_1m_tf - expected_elec_1m_tf)) < 1e-5
    assert abs(wl["duplex_margin_pct"] - expected_margin_pct) < 0.02
    assert abs(wl["est_44tfs_monthly_gross_usd"] - round(22.0 * expected_prl_tmac * 30.0 * 1.6, 2)) < 1e-6
    assert abs(wl["est_260tmac_18h_monthly_gross_usd"] - round(260.0 * 0.75 * expected_prl_tmac * 30.0 * 1.6, 2)) < 1e-6
    md = render_markdown(snap)
    assert "30-day average `PRL` price" in md
    assert "2026-11-23..2026-12-23" in md
    assert "Key Workload & Per-TF Gross USD Estimates" in md

    # Fallback path: CMC chart fails -> CoinGecko succeeds
    def fake_fetch_cg(url: str, _timeout: float) -> Any:
        if "detail/lite" in url:
            return sample_lite
        if "detail/chart" in url:
            raise RuntimeError("CMC 429")
        if "coingecko.com" in url:
            return {
                "prices": [
                    [1795406400000, 1.80],
                    [1798000923000, 1.40],
                ]
            }
        if "peryn.ai" in url:
            return sample_peryn
        raise RuntimeError(f"Unexpected URL {url}")

    snap_cg = collect_prl_snapshot(fetcher=fake_fetch_cg, now_ts=1798001000)
    assert snap_cg["basis"] == "30d_avg"
    assert abs(snap_cg["active_price_usd"] - 1.6) < 1e-6
    assert "CoinGecko" in snap_cg["price_30d"]["source"]

    # Last-resort spot fallback: both 30d sources fail -> Coinbase spot
    def fake_fetch_spot_only(url: str, _timeout: float) -> Any:
        if "coinbase.com" in url:
            return {"data": {"amount": "1.55"}}
        if "peryn.ai" in url:
            return sample_peryn
        raise RuntimeError("upstream down")

    snap_spot = collect_prl_snapshot(fetcher=fake_fetch_spot_only, now_ts=1798001000)
    assert snap_spot["basis"] == "spot"
    assert snap_spot["active_price_usd"] == 1.55
    assert "Coinbase" in snap_spot["spot"]["source"]

    print("fetch_prl_price.py --self-test: OK (3/3 scenarios passed)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch 30-day average Pearl (PRL) price and live Peryn network stats."
    )
    parser.add_argument("--out", type=Path, default=None, help="Write JSON snapshot to this path")
    parser.add_argument("--markdown", action="store_true", help="Print release-note markdown economics callout & table")
    parser.add_argument("--json", action="store_true", help="Print full JSON snapshot to stdout")
    parser.add_argument("--kwh-rate", type=float, default=DEFAULT_KWH_RATE, help="Electric rate in USD/kWh (default: 0.145)")
    parser.add_argument("--timeout", type=float, default=15.0, help="HTTP timeout per request in seconds (default: 15)")
    parser.add_argument("--self-test", action="store_true", help="Run built-in deterministic offline self-tests")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    snapshot = collect_prl_snapshot(timeout=args.timeout, kwh_rate=args.kwh_rate)
    if args.out is not None:
        write_json_atomic(args.out, snapshot)

    if args.markdown:
        print(render_markdown(snapshot, kwh_rate=args.kwh_rate))
    elif args.json or args.out is None:
        print(json.dumps(snapshot, indent=2))

    if snapshot.get("active_price_usd") is None:
        print("ERROR: Could not obtain PRL price from any source.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
