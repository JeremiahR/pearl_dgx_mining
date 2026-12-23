#!/usr/bin/env python3
"""Pull live DeepSeek-V4.1-Flash TEE & batch inference API prices and model the
exact customer fee discount a batched TEE provider can pass on using Pearl mining.

Models realistic cluster utilization (50% / 70% / 90% busy serving batched inference,
with the remaining 50% / 30% / 10% idle hours mining Pearl V3 mainnet + busy hours
mining V4 FP8 duplex PoUW) grounded in measured 4x NVIDIA DGX Spark throughput
(11,885 tok/s C=8 prefill, 252 tok/s C=16 decode, 259.6 T-MAC/s idle V3 @ 277.7W).

Live keyless sources:
  - OpenRouter API (`https://openrouter.ai/api/v1/models/{id}/endpoints`):
      * `deepseek/deepseek-v4.1-flash-1214:tee` (Chutes, Tinfoil)
      * `deepseek/deepseek-v4.1-flash-1017:tee` (Near AI)
      * `deepseek/deepseek-v4.1-flash-1214:batch` (Morph, Sail Research)
      * `deepseek/deepseek-v4.1-flash-1214` (Pearl Research, DeepSeek official, Morph sync)
  - Phala RedPill API (`https://api.redpill.ai/v1/models`):
      * `deepseek/deepseek-v4.1-flash-1214` (Phala GPU TEE)

Usage:
  python3 scripts/fetch_tee_prices.py --out benchmarks/tee_prices_live.json --markdown
  python3 scripts/fetch_tee_prices.py --self-test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRL_JSON = REPO_ROOT / "benchmarks" / "prl_price_30d.json"

OPENROUTER_ENDPOINTS_FMT = "https://openrouter.ai/api/v1/models/{model_id}/endpoints"
REDPILL_MODELS_URL = "https://api.redpill.ai/v1/models"

# Measured 4x DGX Spark v0.5.0 cluster constants (Pearl ON)
DEEPSEEK_FLASH_FP8_TF_PER_1M_IN = 3723.0  # 3.723 GFLOPs/tok (100% dense FP8 attention, L=0..19)
MEASURED_PREFILL_TOK_S = 11885.0          # C=8 prefill (goal10 10-repeat median, Pearl ON)
MEASURED_DECODE_TOK_S = 252.0             # C=16 decode (sparkDash v0.5.0 3-repeat median, Pearl ON)
MEASURED_IDLE_TMAC_S = 259.6              # Mode B 75W TMA 10-repeat median (mainnet V3)
MEASURED_IDLE_DW_KW = 0.238               # 277.7 W active idle - 39.5 W quiet cluster base
DUPLEX_J_PER_TF = 0.447                   # Measured 36-trial 2x2 factorial marginal duplex energy
SECS_PER_MONTH = 30.0 * 86400.0
HRS_PER_MONTH = 30.0 * 24.0


def http_get_json(url: str, timeout: int = 15) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "pearl-dgx-mining/0.5"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _per_m(val: Any) -> float:
    try:
        return round(float(val or 0.0) * 1e6, 4)
    except Exception:
        return 0.0


def _blended_per_m(in_m: float, out_m: float, in_share: float = 0.80) -> float:
    return round(in_m * in_share + out_m * (1.0 - in_share), 4)


def fetch_tee_catalog(fetcher: Callable[[str], Any] = http_get_json) -> Dict[str, Any]:
    """Fetch live DeepSeek-V4.1-Flash TEE, batch, and sync reference prices."""
    tee_providers: List[Dict[str, Any]] = []
    batch_non_tee: List[Dict[str, Any]] = []
    reference_sync: List[Dict[str, Any]] = []
    errors: List[str] = []

    for slug, fallback_name in [
        ("deepseek/deepseek-v4.1-flash-1214:tee", "OpenRouter TEE"),
        ("deepseek/deepseek-v4.1-flash-1017:tee", "Near AI"),
    ]:
        try:
            ep = fetcher(OPENROUTER_ENDPOINTS_FMT.format(model_id=slug))
            for e in (ep.get("data") or {}).get("endpoints") or []:
                p = e.get("pricing") or {}
                in_m, out_m, cache_m = _per_m(p.get("prompt")), _per_m(p.get("completion")), _per_m(p.get("input_cache_read"))
                if in_m > 0 or out_m > 0:
                    tee_providers.append({
                        "provider": e.get("provider_name") or e.get("tag") or fallback_name,
                        "model": slug,
                        "source": "OpenRouter",
                        "in_per_m_usd": in_m,
                        "out_per_m_usd": out_m,
                        "cache_per_m_usd": cache_m,
                        "blended_80_20_per_m_usd": _blended_per_m(in_m, out_m, 0.80),
                        "batch_50pct_in_per_m_usd": round(in_m * 0.5, 4),
                        "batch_50pct_out_per_m_usd": round(out_m * 0.5, 4),
                        "batch_50pct_blended_80_20_per_m_usd": _blended_per_m(in_m * 0.5, out_m * 0.5, 0.80),
                        "batch_50pct_blended_95_5_per_m_usd": _blended_per_m(in_m * 0.5, out_m * 0.5, 0.95),
                    })
        except Exception as ex:
            errors.append(f"openrouter {slug}: {ex}")

    try:
        ep_batch = fetcher(OPENROUTER_ENDPOINTS_FMT.format(model_id="deepseek/deepseek-v4.1-flash-1214:batch"))
        for e in (ep_batch.get("data") or {}).get("endpoints") or []:
            p = e.get("pricing") or {}
            in_m, out_m, cache_m = _per_m(p.get("prompt")), _per_m(p.get("completion")), _per_m(p.get("input_cache_read"))
            if in_m > 0 or out_m > 0:
                batch_non_tee.append({
                    "provider": e.get("provider_name") or e.get("tag") or "OpenRouter Batch",
                    "model": "deepseek/deepseek-v4.1-flash-1214:batch",
                    "source": "OpenRouter",
                    "in_per_m_usd": in_m,
                    "out_per_m_usd": out_m,
                    "cache_per_m_usd": cache_m,
                    "blended_80_20_per_m_usd": _blended_per_m(in_m, out_m, 0.80),
                })
    except Exception as ex:
        errors.append(f"openrouter 1214:batch: {ex}")

    try:
        ep_sync = fetcher(OPENROUTER_ENDPOINTS_FMT.format(model_id="deepseek/deepseek-v4.1-flash-1214"))
        for e in (ep_sync.get("data") or {}).get("endpoints") or []:
            prov = str(e.get("provider_name") or "")
            tag = str(e.get("tag") or "")
            if prov.lower() in ("deepseek", "pearl research", "morph") and "fast" not in tag.lower():
                p = e.get("pricing") or {}
                in_m, out_m, cache_m = _per_m(p.get("prompt")), _per_m(p.get("completion")), _per_m(p.get("input_cache_read"))
                reference_sync.append({
                    "provider": prov,
                    "tag": tag,
                    "model": "deepseek/deepseek-v4.1-flash-1214",
                    "source": "OpenRouter",
                    "in_per_m_usd": in_m,
                    "out_per_m_usd": out_m,
                    "cache_per_m_usd": cache_m,
                    "blended_80_20_per_m_usd": _blended_per_m(in_m, out_m, 0.80),
                })
    except Exception as ex:
        errors.append(f"openrouter 1214 sync: {ex}")

    try:
        rp = fetcher(REDPILL_MODELS_URL)
        for m in rp.get("data") or []:
            if m.get("id") == "deepseek/deepseek-v4.1-flash-1214":
                p = m.get("pricing") or {}
                in_m, out_m, cache_m = _per_m(p.get("prompt")), _per_m(p.get("completion")), _per_m(p.get("input_cache_read"))
                tee_providers.append({
                    "provider": "Phala (RedPill GPU TEE)",
                    "model": "deepseek/deepseek-v4.1-flash-1214",
                    "source": "RedPill",
                    "in_per_m_usd": in_m,
                    "out_per_m_usd": out_m,
                    "cache_per_m_usd": cache_m,
                    "blended_80_20_per_m_usd": _blended_per_m(in_m, out_m, 0.80),
                    "batch_50pct_in_per_m_usd": round(in_m * 0.5, 4),
                    "batch_50pct_out_per_m_usd": round(out_m * 0.5, 4),
                    "batch_50pct_blended_80_20_per_m_usd": _blended_per_m(in_m * 0.5, out_m * 0.5, 0.80),
                    "batch_50pct_blended_95_5_per_m_usd": _blended_per_m(in_m * 0.5, out_m * 0.5, 0.95),
                })
                break
    except Exception as ex:
        errors.append(f"redpill: {ex}")

    tee_providers.sort(key=lambda x: x["blended_80_20_per_m_usd"])
    return {
        "tee_providers": tee_providers,
        "batch_non_tee": batch_non_tee,
        "reference_sync": reference_sync,
        "errors": errors,
    }


def load_prl_economics(prl_json: Path) -> Dict[str, Any]:
    if prl_json.exists():
        doc = json.loads(prl_json.read_text(encoding="utf-8"))
        p30 = doc.get("price_30d") or {}
        price_30d = float(p30.get("mean_usd") or doc.get("active_price_usd") or 1.6104)
        s_date = p30.get("start_date") or "2026-11-23"
        e_date = p30.get("end_date") or "2026-12-23"
        net = doc.get("network") or {}
        raw_yield = net.get("prl_per_day_per_tmac")
        if raw_yield is None:
            raw_yield = net.get("prl_per_day_per_tmac_s")
        if raw_yield is None or float(raw_yield) <= 0.0:
            raise ValueError(
                f"{prl_json} is missing a positive network.prl_per_day_per_tmac value"
            )
        prl_day_per_tmac = float(raw_yield)
        raw_emac = net.get("network_hashrate_emac_s")
        if raw_emac is None or float(raw_emac) <= 0.0:
            raise ValueError(
                f"{prl_json} is missing a positive network.network_hashrate_emac_s value"
            )
        net_emac = float(raw_emac)
        return {
            "prl_30d_avg_usd": round(price_30d, 6),
            "prl_window_range": f"{s_date}..{e_date}",
            "prl_day_per_tmac_s": prl_day_per_tmac,
            "network_emac_s": round(net_emac, 2),
            "usd_day_per_tmac_s": prl_day_per_tmac * price_30d,
            "usd_mo_per_tmac_s": prl_day_per_tmac * price_30d * 30.0,
            "usd_per_tf": (prl_day_per_tmac * price_30d) / 172800.0,
        }
    prl_day = 0.00865888
    price_30d = 1.610372
    return {
        "prl_30d_avg_usd": price_30d,
        "prl_window_range": "2026-11-23..2026-12-23",
        "prl_day_per_tmac_s": prl_day,
        "network_emac_s": 106.79,
        "usd_day_per_tmac_s": prl_day * price_30d,
        "usd_mo_per_tmac_s": prl_day * price_30d * 30.0,
        "usd_per_tf": (prl_day * price_30d) / 172800.0,
    }


def compute_provider_pass_through(
    catalog: Dict[str, Any],
    prl_econ: Dict[str, Any],
    kwh_rate: float = 0.145,
) -> Dict[str, Any]:
    """Model batched TEE provider customer fee discounts at 50% / 70% / 90% busy utilization."""
    usd_per_tf = prl_econ["usd_per_tf"]
    usd_mo_per_tmac = prl_econ["usd_mo_per_tmac_s"]

    tiers = catalog["tee_providers"]
    min_sync_in = min((p["in_per_m_usd"] for p in tiers), default=0.30)
    max_sync_in = max((p["in_per_m_usd"] for p in tiers), default=0.60)

    # 1. Pure per-token V4 FP8 PoUW alone (100% busy, 0% idle)
    direct_gross_per_1m_in = DEEPSEEK_FLASH_FP8_TF_PER_1M_IN * usd_per_tf
    direct_elec_per_1m_in = (DEEPSEEK_FLASH_FP8_TF_PER_1M_IN * DUPLEX_J_PER_TF / 3_600_000.0) * kwh_rate
    direct_net_per_1m_in = max(0.0, direct_gross_per_1m_in - direct_elec_per_1m_in)

    # 2. Realistic batched TEE provider utilization scenarios (grounded in measured 4x Spark tok/s)
    workloads: List[Dict[str, Any]] = []
    for mix_key, mix_label, in_frac in [
        ("balanced_80_20", "80/20 balanced batch (input/output)", 0.80),
        ("prefill_heavy_95_5", "95/5 prefill-heavy batch (RAG / indexing)", 0.95),
    ]:
        out_frac = 1.0 - in_frac
        sec_per_m = (in_frac * 1e6) / MEASURED_PREFILL_TOK_S + (out_frac * 1e6) / MEASURED_DECODE_TOK_S
        eff_tok_s = 1e6 / sec_per_m

        min_batch_blend = min((_blended_per_m(p["batch_50pct_in_per_m_usd"], p["batch_50pct_out_per_m_usd"], in_frac) for p in tiers), default=0.24)
        max_batch_blend = max((_blended_per_m(p["batch_50pct_in_per_m_usd"], p["batch_50pct_out_per_m_usd"], in_frac) for p in tiers), default=0.385)

        util_rows: List[Dict[str, Any]] = []
        for busy_pct in (50, 70, 90):
            idle_pct = 100 - busy_pct
            busy_s = SECS_PER_MONTH * (busy_pct / 100.0)
            vol_m = busy_s / sec_per_m
            in_m = vol_m * in_frac

            # Idle V3 net profit during idle_pct% of month
            idle_gross = (MEASURED_IDLE_TMAC_S * (idle_pct / 100.0)) * usd_mo_per_tmac
            idle_elec = MEASURED_IDLE_DW_KW * (HRS_PER_MONTH * (idle_pct / 100.0)) * kwh_rate
            idle_net = max(0.0, idle_gross - idle_elec)

            # Duplex V4 FP8 net profit during busy_pct% of month
            tf_mo = in_m * DEEPSEEK_FLASH_FP8_TF_PER_1M_IN
            dup_gross = tf_mo * usd_per_tf
            dup_elec = (tf_mo * DUPLEX_J_PER_TF / 3_600_000.0) * kwh_rate
            dup_net = max(0.0, dup_gross - dup_elec)

            tot_net = idle_net + dup_net
            disc_per_m = tot_net / vol_m

            # Bulk 15B tokens/month (500M tok/day) fleet scaling
            bulk_m = 15000.0
            nodes_for_15b = bulk_m / vol_m
            bulk_idle_net = idle_net * nodes_for_15b
            bulk_dup_net = dup_net * nodes_for_15b
            bulk_tot_net = tot_net * nodes_for_15b

            util_rows.append({
                "busy_pct": busy_pct,
                "idle_pct": idle_pct,
                "tokens_served_m_mo": round(vol_m, 1),
                "idle_net_usd_mo": round(idle_net, 2),
                "duplex_net_usd_mo": round(dup_net, 2),
                "total_net_usd_mo": round(tot_net, 2),
                "idle_share_of_discount_pct": round((idle_net / tot_net) * 100.0, 1) if tot_net > 0 else 0.0,
                "pass_through_discount_per_m_usd": round(disc_per_m, 4),
                "batch_tee_blend_range_usd": [round(min_batch_blend, 4), round(max_batch_blend, 4)],
                "batch_tee_discount_pct_range": [
                    round((disc_per_m / max_batch_blend) * 100.0, 2),
                    round((disc_per_m / min_batch_blend) * 100.0, 2),
                ],
                "bulk_15b_mo": {
                    "tokens_m": int(bulk_m),
                    "nodes_required_4x_spark": round(nodes_for_15b, 2),
                    "batch_tee_bill_range_usd_mo": [round(bulk_m * min_batch_blend, 2), round(bulk_m * max_batch_blend, 2)],
                    "idle_net_usd_mo": round(bulk_idle_net, 2),
                    "duplex_net_usd_mo": round(bulk_dup_net, 2),
                    "total_rebate_usd_mo": round(bulk_tot_net, 2),
                },
            })

        workloads.append({
            "key": mix_key,
            "label": mix_label,
            "input_fraction": in_frac,
            "effective_cluster_tok_s": round(eff_tok_s, 1),
            "sec_per_1m_tokens": round(sec_per_m, 1),
            "utilization_rows": util_rows,
        })

    return {
        "cluster_assumptions": {
            "prefill_tok_s": MEASURED_PREFILL_TOK_S,
            "decode_tok_s": MEASURED_DECODE_TOK_S,
            "idle_tmac_s": MEASURED_IDLE_TMAC_S,
            "idle_dw_kw": MEASURED_IDLE_DW_KW,
            "kwh_rate_usd": kwh_rate,
        },
        "direct_per_token_v4_fp8_100pct_busy": {
            "tf_per_1m_cold_input_tokens": DEEPSEEK_FLASH_FP8_TF_PER_1M_IN,
            "gross_usd_per_1m_input": round(direct_gross_per_1m_in, 6),
            "elec_usd_per_1m_input": round(direct_elec_per_1m_in, 6),
            "net_usd_per_1m_input": round(direct_net_per_1m_in, 6),
            "pct_off_sync_tee_input_range": [
                round((direct_net_per_1m_in / max_sync_in) * 100.0, 3),
                round((direct_net_per_1m_in / min_sync_in) * 100.0, 3),
            ],
            "pct_off_batch_tee_input_range": [
                round((direct_net_per_1m_in / (max_sync_in * 0.5)) * 100.0, 3),
                round((direct_net_per_1m_in / (min_sync_in * 0.5)) * 100.0, 3),
            ],
        },
        "provider_utilization_models": workloads,
    }


def render_markdown(doc: Dict[str, Any]) -> str:
    pe = doc["prl_economics"]
    sub = doc["subsidy_analysis"]
    dpt = sub["direct_per_token_v4_fp8_100pct_busy"]
    lines = [
        f"### Live DeepSeek-V4.1-Flash TEE & Batched-TEE Pricing ({doc['timestamp_utc'][:10]})",
        f"*PRL valuation: **${pe['prl_30d_avg_usd']:.4f}/PRL (30d avg, {pe['prl_window_range']})**, live Peryn `{pe['network_emac_s']:.2f} E-MAC/s`, `$0.145/kWh`.*",
        "",
        "| Provider | Model / Endpoint | Sync In / Out (per 1M) | Sync 80/20 Blend | Batched 50% Est. In / Out | Batched 80/20 Blend |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for p in doc["catalog"]["tee_providers"]:
        lines.append(
            f"| **{p['provider']}** ({p['source']}) | `{p['model']}` | `${p['in_per_m_usd']:.3f}` / `${p['out_per_m_usd']:.3f}` | "
            f"`${p['blended_80_20_per_m_usd']:.3f}/M` | `${p['batch_50pct_in_per_m_usd']:.3f}` / `${p['batch_50pct_out_per_m_usd']:.3f}` | "
            f"`${p['batch_50pct_blended_80_20_per_m_usd']:.3f}/M` |"
        )
    lines += [
        "",
        f"- **100% busy (pure V4 FP8 inference PoUW alone, 0% idle):** `3,723 TF / 1M` cold input tokens = **`${dpt['gross_usd_per_1m_input']:.5f}/M` gross (`${dpt['net_usd_per_1m_input']:.5f}/M` net)** — **`-{dpt['pct_off_batch_tee_input_range'][0]:.2f}%` to `-{dpt['pct_off_batch_tee_input_range'][1]:.2f}%`** off batched TEE input.",
        "",
        "#### Bulk `15B tok/mo` (`500M tok/day`) Batched TEE Customer Discount (Measured 4x DGX Spark Throughput)",
        "",
        "| Batch Mix & Fleet Utilization | Nodes (4x Spark) | `15B/mo` Batched TEE Bill | Net Pearl Rebate (Idle + Duplex) | Discount / 1M | **Batched TEE Fee Cut (Tinfoil → Phala)** |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for wl in sub["provider_utilization_models"]:
        short = "80/20" if wl["input_fraction"] == 0.80 else "95/5"
        for r in wl["utilization_rows"]:
            d0, d1 = r["batch_tee_discount_pct_range"]
            b = r["bulk_15b_mo"]
            b0, b1 = b["batch_tee_bill_range_usd_mo"]
            star = " ★" if (short == "80/20" and r["busy_pct"] == 70) else ""
            lines.append(
                f"| **{short} · {r['busy_pct']}% busy / {r['idle_pct']}% idle{star}** | `{b['nodes_required_4x_spark']:.1f}` | "
                f"`${b0:,.0f}–${b1:,.0f}` | `-${b['total_rebate_usd_mo']:,.2f}/mo` (`${b['idle_net_usd_mo']:.0f}` + `${b['duplex_net_usd_mo']:.2f}`) | "
                f"**`-${r['pass_through_discount_per_m_usd']:.4f}/M`** | **`-{d0:.1f}% to -{d1:.1f}%`** |"
            )
    return "\n".join(lines) + "\n"


def run_self_test() -> None:
    def fake_fetch(url: str) -> Any:
        if "1214:tee" in url:
            return {"data": {"endpoints": [
                {"provider_name": "Chutes", "pricing": {"prompt": "0.00000055", "completion": "0.0000014", "input_cache_read": "0.000000077"}},
                {"provider_name": "Tinfoil", "pricing": {"prompt": "0.0000006", "completion": "0.00000145", "input_cache_read": "0.00000001"}},
            ]}}
        if "1017:tee" in url:
            return {"data": {"endpoints": [
                {"provider_name": "Near AI", "pricing": {"prompt": "0.0000003", "completion": "0.0000012", "input_cache_read": "0.000000006"}},
            ]}}
        if "1214:batch" in url:
            return {"data": {"endpoints": [
                {"provider_name": "Morph", "pricing": {"prompt": "0.000000037", "completion": "0.000000144", "input_cache_read": "0.000000001"}},
            ]}}
        if "redpill" in url:
            return {"data": [{"id": "deepseek/deepseek-v4.1-flash-1214", "pricing": {"prompt": "0.0000003", "completion": "0.0000012", "input_cache_read": "0.000000006"}}]}
        return {"data": {"endpoints": []}}

    cat = fetch_tee_catalog(fetcher=fake_fetch)
    assert len(cat["tee_providers"]) == 4
    prl = load_prl_economics(Path("/nonexistent.json"))
    sub = compute_provider_pass_through(cat, prl)
    row70 = [r for r in sub["provider_utilization_models"][0]["utilization_rows"] if r["busy_pct"] == 70][0]
    assert 2000.0 < row70["tokens_served_m_mo"] < 2200.0
    assert 2.5 < row70["batch_tee_discount_pct_range"][0] < 4.0
    assert 4.0 < row70["batch_tee_discount_pct_range"][1] < 6.0
    doc = {"timestamp_utc": "2026-12-23T05:25:00Z", "prl_economics": prl, "catalog": cat, "subsidy_analysis": sub}
    md = render_markdown(doc)
    assert "70% busy / 30% idle" in md and "Tinfoil" in md
    print("fetch_tee_prices.py --self-test: OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch live DeepSeek-V4.1-Flash TEE prices and model batched TEE provider pass-through discounts.")
    ap.add_argument("--prl-json", type=Path, default=DEFAULT_PRL_JSON, help="Path to prl_price_30d.json")
    ap.add_argument("--kwh-rate", type=float, default=0.145, help="Electricity cost in $/kWh")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON path")
    ap.add_argument("--markdown", action="store_true", help="Print Markdown summary table")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    prl = load_prl_economics(args.prl_json)
    cat = fetch_tee_catalog()
    sub = compute_provider_pass_through(cat, prl, kwh_rate=args.kwh_rate)
    doc = {
        "schema": 1,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kwh_rate_usd": args.kwh_rate,
        "prl_economics": prl,
        "catalog": cat,
        "subsidy_analysis": sub,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"Saved live TEE pricing & provider pass-through snapshot -> {args.out}", file=sys.stderr)
    if args.markdown:
        print(render_markdown(doc))
    elif not args.out:
        print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
