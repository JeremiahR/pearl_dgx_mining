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
import math
import statistics
import sys
import tempfile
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


def _require_pos_finite(val: Any, field_name: str, src: Path) -> float:
    if val is None or isinstance(val, bool):
        raise ValueError(f"{src} is missing a positive {field_name} value")
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{src} has non-numeric {field_name}={val!r}") from exc
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{src} has non-positive or non-finite {field_name}={val!r}")
    return f


def load_prl_economics(prl_json: Path, *, allow_offline_defaults: bool = False) -> Dict[str, Any]:
    if not prl_json.exists():
        if not allow_offline_defaults:
            raise FileNotFoundError(
                f"PRL economics JSON not found: {prl_json}. "
                f"Run `python3 scripts/fetch_prl_price.py --out {prl_json}` "
                f"or pass --allow-offline-defaults explicitly."
            )
        prl_day = 0.0087986
        price_30d = 1.609441
        return {
            "prl_30d_avg_usd": price_30d,
            "prl_window_range": "2026-11-23..2026-12-23",
            "prl_day_per_tmac_s": prl_day,
            "network_emac_s": 105.09,
            "usd_day_per_tmac_s": prl_day * price_30d,
            "usd_mo_per_tmac_s": prl_day * price_30d * 30.0,
            "usd_per_tf": (prl_day * price_30d) / 172800.0,
            "offline_default": True,
        }

    doc = json.loads(prl_json.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"{prl_json} must contain a JSON object")

    p30 = doc.get("price_30d")
    if p30 is not None and not isinstance(p30, dict):
        raise ValueError(f"{prl_json} has invalid price_30d (expected object or null)")
    p30_dict = p30 or {}

    # Canonical key produced by scripts/fetch_prl_price.py is price_30d.avg_usd;
    # fall back only to price_30d.mean_usd or active_price_usd (e.g. spot snapshot).
    raw_price = p30_dict.get("avg_usd")
    price_field = "price_30d.avg_usd"
    if raw_price is None:
        raw_price = p30_dict.get("mean_usd")
        price_field = "price_30d.mean_usd"
    if raw_price is None:
        raw_price = doc.get("active_price_usd")
        price_field = "active_price_usd"
    price_30d = _require_pos_finite(raw_price, price_field, prl_json)

    # Strictly validate window range (zero silent stale date fallback)
    window_range = p30_dict.get("window_range")
    if isinstance(window_range, str) and window_range.strip():
        window_str = window_range.strip()
    else:
        s_date = p30_dict.get("start_date")
        e_date = p30_dict.get("end_date")
        if isinstance(s_date, str) and s_date.strip() and isinstance(e_date, str) and e_date.strip():
            window_str = f"{s_date.strip()}..{e_date.strip()}"
        elif p30 is None and isinstance(doc.get("fetched_at_utc"), str) and len(doc["fetched_at_utc"]) >= 10:
            window_str = f"spot {doc['fetched_at_utc'][:10]}"
        else:
            raise ValueError(
                f"{prl_json} is missing price_30d.window_range (or start_date & end_date)"
            )

    net = doc.get("network")
    if not isinstance(net, dict):
        raise ValueError(f"{prl_json} is missing 'network' object")
    # Strictly require canonical key network.prl_per_day_per_tmac (zero silent key-typo fallback)
    prl_day_per_tmac = _require_pos_finite(
        net.get("prl_per_day_per_tmac"), "network.prl_per_day_per_tmac", prl_json
    )
    net_emac = _require_pos_finite(
        net.get("network_hashrate_emac_s"), "network.network_hashrate_emac_s", prl_json
    )
    return {
        "prl_30d_avg_usd": round(price_30d, 6),
        "prl_window_range": window_str,
        "prl_day_per_tmac_s": prl_day_per_tmac,
        "network_emac_s": round(net_emac, 2),
        "usd_day_per_tmac_s": prl_day_per_tmac * price_30d,
        "usd_mo_per_tmac_s": prl_day_per_tmac * price_30d * 30.0,
        "usd_per_tf": (prl_day_per_tmac * price_30d) / 172800.0,
    }


def verify_measured_constants(benchmarks_dir: Path = REPO_ROOT / "benchmarks") -> Dict[str, Any]:
    """Cross-check hardcoded cluster constants against committed raw benchmark JSONs.

    Raises ValueError if any constant drifts beyond rounding tolerance from the
    raw benchmark measurements in `benchmarks/`.
    """
    eco_path = benchmarks_dir / "e2e_economic_crossover_v02.json"
    mode_b_path = benchmarks_dir / "goal10_modeB_idle75_3_pearl_opt_only.json"
    mode_a_path = benchmarks_dir / "goal10_modeA_3_pearl_opt_only.json"
    sd_path = benchmarks_dir / "v050_sparkdash_pearl_v050_on.json"

    for p in (eco_path, mode_b_path, mode_a_path, sd_path):
        if not p.exists():
            raise FileNotFoundError(f"Required benchmark JSON missing: {p}")

    # 1. DUPLEX_J_PER_TF from e2e_economic_crossover_v02.json (low_util_mixed: duplex_only - pure_inference)
    eco = json.loads(eco_path.read_text(encoding="utf-8"))
    low_off = [t for t in eco["trials"] if t["workload"] == "low_util_mixed" and t["config"] == "pure_inference"]
    low_dup = [t for t in eco["trials"] if t["workload"] == "low_util_mixed" and t["config"] == "duplex_only"]
    if not low_off or not low_dup:
        raise ValueError(f"{eco_path} missing low_util_mixed pure_inference/duplex_only trials")
    e_off_j = statistics.mean(t["energy"]["energy_wh"] * 3600.0 for t in low_off)
    e_dup_j = statistics.mean(t["energy"]["energy_wh"] * 3600.0 for t in low_dup)
    tf_dup = statistics.mean(t["cluster_duplex_fp8_tflops"] for t in low_dup)
    measured_duplex_j_per_tf = (e_dup_j - e_off_j) / tf_dup

    # 2. MEASURED_IDLE_TMAC_S and MEASURED_IDLE_DW_KW from goal10_modeB_idle75_3_pearl_opt_only.json
    mode_b = json.loads(mode_b_path.read_text(encoding="utf-8"))
    measured_idle_tmac = float(mode_b["tmac_s"]["median"])
    measured_idle_dw_kw = (float(mode_b["cluster_w"]["median"]) - float(mode_b["quiet_base_w"])) / 1000.0

    # 3. MEASURED_PREFILL_TOK_S and DEEPSEEK_FLASH_FP8_TF_PER_1M_IN from goal10_modeA_3_pearl_opt_only.json
    mode_a = json.loads(mode_a_path.read_text(encoding="utf-8"))
    measured_prefill_tok_s = float(mode_a["concurrent"]["c8_prefill_64k_1"]["ptok_s"]["median"])
    c1_64 = mode_a["c1"]["64k_code_frozen"]
    measured_tf_per_1m_in = (float(c1_64["cluster_tf_prefill"]["median"]) / float(c1_64["prompt_tokens"])) * 1e6

    # 4. MEASURED_DECODE_TOK_S from v050_sparkdash_pearl_v050_on.json (C=16 decode aggregate_tok_s)
    sd = json.loads(sd_path.read_text(encoding="utf-8"))
    dec16_rows = [row for row in sd["decode"] if row["concurrency"] == 16]
    if not dec16_rows:
        raise ValueError(f"{sd_path} missing concurrency=16 decode row")
    measured_decode_tok_s = float(dec16_rows[0]["aggregate_tok_s"])

    checks = [
        ("DUPLEX_J_PER_TF", DUPLEX_J_PER_TF, measured_duplex_j_per_tf, 0.001),
        ("MEASURED_IDLE_TMAC_S", MEASURED_IDLE_TMAC_S, measured_idle_tmac, 0.05),
        ("MEASURED_IDLE_DW_KW", MEASURED_IDLE_DW_KW, measured_idle_dw_kw, 0.001),
        ("MEASURED_PREFILL_TOK_S", MEASURED_PREFILL_TOK_S, measured_prefill_tok_s, 1.0),
        ("MEASURED_DECODE_TOK_S", MEASURED_DECODE_TOK_S, measured_decode_tok_s, 0.1),
        ("DEEPSEEK_FLASH_FP8_TF_PER_1M_IN", DEEPSEEK_FLASH_FP8_TF_PER_1M_IN, measured_tf_per_1m_in, 1.0),
    ]
    out: Dict[str, Any] = {}
    for name, const_val, raw_val, tol in checks:
        diff = abs(const_val - raw_val)
        if diff > tol:
            raise ValueError(
                f"Constant {name}={const_val} diverges from raw benchmark value {raw_val:.6f} "
                f"(diff={diff:.6f} > tol={tol})"
            )
        out[name] = {"constant": const_val, "measured": round(raw_val, 6), "diff": round(diff, 6), "tol": tol}
    return out


def compute_provider_pass_through(
    catalog: Dict[str, Any],
    prl_econ: Dict[str, Any],
    kwh_rate: float = 0.145,
) -> Dict[str, Any]:
    """Model batched TEE provider customer fee discounts at 50% / 70% / 90% busy utilization."""
    usd_per_tf = prl_econ["usd_per_tf"]
    usd_mo_per_tmac = prl_econ["usd_mo_per_tmac_s"]

    tiers = catalog.get("tee_providers") or []
    if not tiers:
        raise ValueError("catalog['tee_providers'] is empty; cannot compute TEE pass-through discounts without live provider pricing")
    sync_in_prices = [float(p["in_per_m_usd"]) for p in tiers if float(p.get("in_per_m_usd", 0.0)) > 0.0]
    if not sync_in_prices:
        raise ValueError("catalog['tee_providers'] contains no positive in_per_m_usd prices")
    min_sync_in = min(sync_in_prices)
    max_sync_in = max(sync_in_prices)

    # 1. Pure per-token V4 FP8 PoUW alone (100% busy, 0% idle)
    direct_gross_per_1m_in = DEEPSEEK_FLASH_FP8_TF_PER_1M_IN * usd_per_tf
    direct_elec_per_1m_in = (DEEPSEEK_FLASH_FP8_TF_PER_1M_IN * DUPLEX_J_PER_TF / 3_600_000.0) * kwh_rate
    direct_net_per_1m_in = max(0.0, direct_gross_per_1m_in - direct_elec_per_1m_in)
    direct_margin_pct = (
        ((direct_gross_per_1m_in - direct_elec_per_1m_in) / direct_gross_per_1m_in) * 100.0
        if direct_gross_per_1m_in > 0.0
        else 0.0
    )

    # 2. Realistic batched TEE provider utilization scenarios (grounded in measured 4x Spark tok/s)
    workloads: List[Dict[str, Any]] = []
    for mix_key, mix_label, in_frac in [
        ("balanced_80_20", "80/20 balanced batch (input/output)", 0.80),
        ("prefill_heavy_95_5", "95/5 prefill-heavy batch (RAG / indexing)", 0.95),
    ]:
        out_frac = 1.0 - in_frac
        sec_per_m = (in_frac * 1e6) / MEASURED_PREFILL_TOK_S + (out_frac * 1e6) / MEASURED_DECODE_TOK_S
        eff_tok_s = 1e6 / sec_per_m

        batch_blends = [
            _blended_per_m(p["batch_50pct_in_per_m_usd"], p["batch_50pct_out_per_m_usd"], in_frac)
            for p in tiers
        ]
        batch_blends = [b for b in batch_blends if b > 0.0]
        if not batch_blends:
            raise ValueError(f"catalog['tee_providers'] produced no positive batched blend prices for {mix_key}")
        min_batch_blend = min(batch_blends)
        max_batch_blend = max(batch_blends)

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
            "duplex_j_per_tf": DUPLEX_J_PER_TF,
            "kwh_rate_usd": kwh_rate,
        },
        "direct_per_token_v4_fp8_100pct_busy": {
            "tf_per_1m_cold_input_tokens": DEEPSEEK_FLASH_FP8_TF_PER_1M_IN,
            "gross_usd_per_1m_input": round(direct_gross_per_1m_in, 6),
            "elec_usd_per_1m_input": round(direct_elec_per_1m_in, 6),
            "net_usd_per_1m_input": round(direct_net_per_1m_in, 6),
            "duplex_margin_pct": round(direct_margin_pct, 2),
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
    kwh = float(sub.get("cluster_assumptions", {}).get("kwh_rate_usd", doc.get("kwh_rate_usd", 0.145)))
    lines = [
        f"### Live DeepSeek-V4.1-Flash TEE & Batched-TEE Pricing ({doc['timestamp_utc'][:10]})",
        f"*PRL valuation: **${pe['prl_30d_avg_usd']:.4f}/PRL (30d avg, {pe['prl_window_range']})**, live Peryn `{pe['network_emac_s']:.2f} E-MAC/s`, `${kwh:.3f}/kWh`.*",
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
    fixture_prl = {
        "schema_version": 1,
        "basis": "30d_avg",
        "active_price_usd": 1.609441,
        "price_30d": {
            "avg_usd": 1.609441,
            "start_date": "2026-11-23",
            "end_date": "2026-12-23",
            "window_range": "2026-11-23..2026-12-23",
        },
        "network": {
            "prl_per_day_per_tmac": 0.0087986,
            "network_hashrate_emac_s": 105.0918,
        },
    }
    with tempfile.TemporaryDirectory() as td:
        prl_path = Path(td) / "prl_price_30d.json"
        prl_path.write_text(json.dumps(fixture_prl), encoding="utf-8")
        prl = load_prl_economics(prl_path)
    sub = compute_provider_pass_through(cat, prl)
    assert abs(sub["direct_per_token_v4_fp8_100pct_busy"]["duplex_margin_pct"] - 78.03) < 0.05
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
    ap.add_argument("--allow-offline-defaults", action="store_true", help="Explicitly allow offline fallback PRL defaults if --prl-json does not exist")
    ap.add_argument("--kwh-rate", type=float, default=0.145, help="Electricity cost in $/kWh")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON path")
    ap.add_argument("--markdown", action="store_true", help="Print Markdown summary table")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    prl = load_prl_economics(args.prl_json, allow_offline_defaults=args.allow_offline_defaults)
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
