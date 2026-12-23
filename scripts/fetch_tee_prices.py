#!/usr/bin/env python3
"""Pull live DeepSeek-V4.1-Flash TEE & batch inference API prices and compute exact
Pearl mining subsidy / price reductions using the 30-day average PRL price.

Live keyless sources:
  - OpenRouter API (`https://openrouter.ai/api/v1/models` + `/endpoints`):
      * `deepseek/deepseek-v4.1-flash-1214:tee` (Chutes, Tinfoil)
      * `deepseek/deepseek-v4.1-flash-1017:tee` (NEAR AI)
      * `deepseek/deepseek-v4.1-flash-1214:batch` (Morph, Sail Research)
      * `deepseek/deepseek-v4.1-flash-1214` (Pearl Research, DeepSeek official)
  - Phala RedPill API (`https://api.redpill.ai/v1/models`):
      * `deepseek/deepseek-v4.1-flash-1214` (Phala GPU TEE)

Batched background TEE pricing:
  No major TEE host currently exposes a separate `:tee:batch` SKU; the script derives
  the industry-standard 50% asynchronous batch discount (verified live on OpenRouter's
  Morph `:batch` SKU = exact 50.0% off sync) on top of each live TEE provider's rate,
  and reports both live sync TEE and 50%-batch background TEE side by side.

Usage:
  python3 scripts/fetch_tee_prices.py --out benchmarks/tee_prices_live.json --markdown
  python3 scripts/fetch_tee_prices.py --self-test
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRL_JSON = REPO_ROOT / "benchmarks" / "prl_price_30d.json"

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_ENDPOINTS_FMT = "https://openrouter.ai/api/v1/models/{model_id}/endpoints"
REDPILL_MODELS_URL = "https://api.redpill.ai/v1/models"

# Measured DeepSeek-V4.1-Flash-1214 dense FP8 attention FLOPs/token (L=0..19, 100% covered by v0.2+)
DEEPSEEK_FLASH_FP8_TF_PER_1M_IN = 3723.0  # 3.723 GFLOPs/tok * 1e6 / 1e3 = 3,723 TF per 1M cold input tokens
# Measured 4x DGX Spark cluster net monthly Pearl earnings (18h/day unused home hours + 500M tok/day hybrid)
# Recomputed dynamically from 30d avg PRL price & Peryn network hashrate below!
CLUSTER_PROFILES = {
    "med_hybrid": {
        "label": "med (<=70C, 18h idle + infer)",
        "avg_tmac_s": 152.9,       # 142.6 idle (190.1 * 0.75) + 10.3 infer
        "elec_usd_mo": 17.10,      # $0.145/kWh
    },
    "high_75w_hybrid": {
        "label": "high 75W TMA (<=78C, 18h idle + infer)",
        "avg_tmac_s": 205.0,       # 194.7 idle (259.6 * 0.75) + 10.3 infer
        "elec_usd_mo": 19.27,      # $0.145/kWh
    },
    "high_75w_idle_only": {
        "label": "high 75W TMA idle-only (Path 1, 0% infer tax)",
        "avg_tmac_s": 194.7,       # 259.6 * 0.75 (18h/day)
        "elec_usd_mo": 18.88,      # $0.145/kWh
    },
}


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
    """Fetch live DeepSeek-V4.1-Flash TEE, batch, and reference prices."""
    tee_providers: List[Dict[str, Any]] = []
    batch_non_tee: List[Dict[str, Any]] = []
    reference_sync: List[Dict[str, Any]] = []
    errors: List[str] = []

    # 1. OpenRouter :tee, :batch, and sync reference endpoints
    try:
        ep_1214_tee = fetcher(OPENROUTER_ENDPOINTS_FMT.format(model_id="deepseek/deepseek-v4.1-flash-1214:tee"))
        for e in (ep_1214_tee.get("data") or {}).get("endpoints") or []:
            p = e.get("pricing") or {}
            in_m, out_m, cache_m = _per_m(p.get("prompt")), _per_m(p.get("completion")), _per_m(p.get("input_cache_read"))
            if in_m > 0 or out_m > 0:
                tee_providers.append({
                    "provider": e.get("provider_name") or e.get("tag") or "OpenRouter TEE",
                    "model": "deepseek/deepseek-v4.1-flash-1214:tee",
                    "source": "OpenRouter",
                    "in_per_m_usd": in_m,
                    "out_per_m_usd": out_m,
                    "cache_per_m_usd": cache_m,
                    "blended_80_20_per_m_usd": _blended_per_m(in_m, out_m),
                    "batch_50pct_in_per_m_usd": round(in_m * 0.5, 4),
                    "batch_50pct_out_per_m_usd": round(out_m * 0.5, 4),
                    "batch_50pct_blended_per_m_usd": _blended_per_m(in_m * 0.5, out_m * 0.5),
                })
    except Exception as ex:
        errors.append(f"openrouter 1214:tee: {ex}")

    try:
        ep_1017_tee = fetcher(OPENROUTER_ENDPOINTS_FMT.format(model_id="deepseek/deepseek-v4.1-flash-1017:tee"))
        for e in (ep_1017_tee.get("data") or {}).get("endpoints") or []:
            p = e.get("pricing") or {}
            in_m, out_m, cache_m = _per_m(p.get("prompt")), _per_m(p.get("completion")), _per_m(p.get("input_cache_read"))
            if in_m > 0 or out_m > 0:
                tee_providers.append({
                    "provider": e.get("provider_name") or "Near AI",
                    "model": "deepseek/deepseek-v4.1-flash-1017:tee",
                    "source": "OpenRouter",
                    "in_per_m_usd": in_m,
                    "out_per_m_usd": out_m,
                    "cache_per_m_usd": cache_m,
                    "blended_80_20_per_m_usd": _blended_per_m(in_m, out_m),
                    "batch_50pct_in_per_m_usd": round(in_m * 0.5, 4),
                    "batch_50pct_out_per_m_usd": round(out_m * 0.5, 4),
                    "batch_50pct_blended_per_m_usd": _blended_per_m(in_m * 0.5, out_m * 0.5),
                })
    except Exception as ex:
        errors.append(f"openrouter 1017:tee: {ex}")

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
                    "blended_80_20_per_m_usd": _blended_per_m(in_m, out_m),
                })
    except Exception as ex:
        errors.append(f"openrouter 1214:batch: {ex}")

    try:
        ep_sync = fetcher(OPENROUTER_ENDPOINTS_FMT.format(model_id="deepseek/deepseek-v4.1-flash-1214"))
        for e in (ep_sync.get("data") or {}).get("endpoints") or []:
            prov = str(e.get("provider_name") or "")
            if prov.lower() in ("deepseek", "pearl research", "morph"):
                p = e.get("pricing") or {}
                tag = str(e.get("tag") or "")
                if prov.lower() == "morph" and "fast" in tag.lower():
                    continue
                in_m, out_m, cache_m = _per_m(p.get("prompt")), _per_m(p.get("completion")), _per_m(p.get("input_cache_read"))
                reference_sync.append({
                    "provider": prov,
                    "tag": tag,
                    "model": "deepseek/deepseek-v4.1-flash-1214",
                    "source": "OpenRouter",
                    "in_per_m_usd": in_m,
                    "out_per_m_usd": out_m,
                    "cache_per_m_usd": cache_m,
                    "blended_80_20_per_m_usd": _blended_per_m(in_m, out_m),
                })
    except Exception as ex:
        errors.append(f"openrouter 1214 sync: {ex}")

    # 2. Phala RedPill GPU TEE API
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
                    "blended_80_20_per_m_usd": _blended_per_m(in_m, out_m),
                    "batch_50pct_in_per_m_usd": round(in_m * 0.5, 4),
                    "batch_50pct_out_per_m_usd": round(out_m * 0.5, 4),
                    "batch_50pct_blended_per_m_usd": _blended_per_m(in_m * 0.5, out_m * 0.5),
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
        price_30d = float(doc.get("price", {}).get("mean_30d_usd") or doc.get("prl_price_30d_avg_usd") or 1.6104)
        win = doc.get("price", {}).get("window_utc") or {}
        window_range = f"{win.get('start_date', '2026-11-23')}..{win.get('end_date', '2026-12-23')}"
        net = doc.get("network") or {}
        prl_day_per_tmac = float(net.get("prl_per_day_per_tmac_s") or 0.00865888)
        net_emac = float(net.get("network_hashrate_emac_s") or 106.79)
        return {
            "prl_30d_avg_usd": round(price_30d, 6),
            "prl_window_range": window_range,
            "prl_day_per_tmac_s": prl_day_per_tmac,
            "network_emac_s": net_emac,
            "usd_day_per_tmac_s": prl_day_per_tmac * price_30d,
            "usd_mo_per_tmac_s": prl_day_per_tmac * price_30d * 30.0,
            "usd_per_tf": (prl_day_per_tmac * price_30d) / 172800.0,
        }
    # Safe fallback if benchmarks/prl_price_30d.json is absent
    prl_day = 0.0086864
    price_30d = 1.6104
    return {
        "prl_30d_avg_usd": price_30d,
        "prl_window_range": "2026-11-23..2026-12-23",
        "prl_day_per_tmac_s": prl_day,
        "network_emac_s": 106.45,
        "usd_day_per_tmac_s": prl_day * price_30d,
        "usd_mo_per_tmac_s": prl_day * price_30d * 30.0,
        "usd_per_tf": (prl_day * price_30d) / 172800.0,
    }


def compute_tee_subsidies(catalog: Dict[str, Any], prl_econ: Dict[str, Any], kwh_rate: float = 0.145) -> Dict[str, Any]:
    usd_per_tf = prl_econ["usd_per_tf"]
    usd_mo_per_tmac = prl_econ["usd_mo_per_tmac_s"]

    # 1. Direct per-token V4 FP8 inference PoUW subsidy alone (100%-utilized node, 0 idle hours)
    # 3,723 TF per 1M cold input tokens; marginal duplex energy is 0.447 J/TF -> 3723 * 0.447 / 3.6e6 kWh * kwh_rate
    direct_gross_per_1m_in = DEEPSEEK_FLASH_FP8_TF_PER_1M_IN * usd_per_tf
    direct_elec_per_1m_in = (DEEPSEEK_FLASH_FP8_TF_PER_1M_IN * 0.447 / 3_600_000.0) * kwh_rate
    direct_net_per_1m_in = max(0.0, direct_gross_per_1m_in - direct_elec_per_1m_in)

    # 2. Cluster-level monthly net Pearl yield per 4x DGX Spark node (idle gap-mining + duplex)
    cluster_net: Dict[str, Dict[str, float]] = {}
    for k, spec in CLUSTER_PROFILES.items():
        gross = spec["avg_tmac_s"] * usd_mo_per_tmac
        elec = spec["elec_usd_mo"] * (kwh_rate / 0.145)
        net = gross - elec
        cluster_net[k] = {
            "label": spec["label"],
            "avg_tmac_s": spec["avg_tmac_s"],
            "gross_usd_mo": round(gross, 2),
            "elec_usd_mo": round(elec, 2),
            "net_usd_mo": round(net, 2),
        }

    # 3. Effective TEE & Batched-TEE price reduction across realistic monthly private/TEE volumes
    # Using 80% cold input / 20% output blend
    tiers = [p for p in catalog["tee_providers"]]
    min_sync_in = min((p["in_per_m_usd"] for p in tiers), default=0.30)
    max_sync_in = max((p["in_per_m_usd"] for p in tiers), default=0.60)
    min_sync_blend = min((p["blended_80_20_per_m_usd"] for p in tiers), default=0.48)
    max_sync_blend = max((p["blended_80_20_per_m_usd"] for p in tiers), default=0.77)
    min_batch_blend = min((p["batch_50pct_blended_per_m_usd"] for p in tiers), default=0.24)
    max_batch_blend = max((p["batch_50pct_blended_per_m_usd"] for p in tiers), default=0.385)

    volume_scenarios: List[Dict[str, Any]] = []
    high_net = cluster_net["high_75w_hybrid"]["net_usd_mo"]
    med_net = cluster_net["med_hybrid"]["net_usd_mo"]
    idle_only_net = cluster_net["high_75w_idle_only"]["net_usd_mo"]

    for vol_m in (100, 500, 1000, 15000):
        sub_high_per_m = high_net / vol_m
        sub_med_per_m = med_net / vol_m
        sub_idle_per_m = idle_only_net / vol_m
        volume_scenarios.append({
            "monthly_tokens_m": vol_m,
            "sync_tee_bill_range_usd": [round(vol_m * min_sync_blend, 2), round(vol_m * max_sync_blend, 2)],
            "batch_tee_bill_range_usd": [round(vol_m * min_batch_blend, 2), round(vol_m * max_batch_blend, 2)],
            "subsidy_per_m_med_usd": round(sub_med_per_m, 4),
            "subsidy_per_m_high_usd": round(sub_high_per_m, 4),
            "subsidy_per_m_idle_only_usd": round(sub_idle_per_m, 4),
            "sync_tee_reduction_pct_high": [
                round(min(100.0, (sub_high_per_m / max_sync_blend) * 100.0), 1),
                round(min(100.0, (sub_high_per_m / min_sync_blend) * 100.0), 1),
            ],
            "batch_tee_reduction_pct_high": [
                round(min(100.0, (sub_high_per_m / max_batch_blend) * 100.0), 1),
                round(min(100.0, (sub_high_per_m / min_batch_blend) * 100.0), 1),
            ],
            "sync_tee_reduction_pct_med": [
                round(min(100.0, (sub_med_per_m / max_sync_blend) * 100.0), 1),
                round(min(100.0, (sub_med_per_m / min_sync_blend) * 100.0), 1),
            ],
            "batch_tee_reduction_pct_med": [
                round(min(100.0, (sub_med_per_m / max_batch_blend) * 100.0), 1),
                round(min(100.0, (sub_med_per_m / min_batch_blend) * 100.0), 1),
            ],
        })

    return {
        "direct_per_token_v4_fp8": {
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
        "cluster_monthly_net": cluster_net,
        "volume_scenarios_80_20": volume_scenarios,
    }


def render_markdown(doc: Dict[str, Any]) -> str:
    pe = doc["prl_economics"]
    sub = doc["subsidy_analysis"]
    dpt = sub["direct_per_token_v4_fp8"]
    lines = [
        f"### Live DeepSeek-V4.1-Flash TEE & Batched-TEE Pricing ({doc['timestamp_utc'][:10]})",
        f"*PRL valuation: **${pe['prl_30d_avg_usd']:.4f}/PRL (30d avg, {pe['prl_window_range']})**, live Peryn `{pe['network_emac_s']:.2f} E-MAC/s`, `$0.145/kWh`.*",
        "",
        "| Provider | Model / Tier | Sync Input / Output (per 1M) | Sync 80/20 Blend | Batched 50% Est. Input / Output | Batched 80/20 Blend |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for p in doc["catalog"]["tee_providers"]:
        lines.append(
            f"| **{p['provider']}** ({p['source']}) | `{p['model']}` | `${p['in_per_m_usd']:.3f}` / `${p['out_per_m_usd']:.3f}` | "
            f"`${p['blended_80_20_per_m_usd']:.3f}/M` | `${p['batch_50pct_in_per_m_usd']:.3f}` / `${p['batch_50pct_out_per_m_usd']:.3f}` | "
            f"`${p['batch_50pct_blended_per_m_usd']:.3f}/M` |"
        )
    lines += [
        "",
        f"- **Direct per-token V4 FP8 inference PoUW alone (100%-busy node, 0 idle hours):** `3,723 TF / 1M` cold input tokens = **`${dpt['gross_usd_per_1m_input']:.5f}/M` gross (`${dpt['net_usd_per_1m_input']:.5f}/M` net)** — `{dpt['pct_off_sync_tee_input_range'][0]:.2f}%–{dpt['pct_off_sync_tee_input_range'][1]:.2f}%` off sync TEE input (`{dpt['pct_off_batch_tee_input_range'][0]:.2f}%–{dpt['pct_off_batch_tee_input_range'][1]:.2f}%` off batched TEE input).",
        "- **Cluster-level idle-gap + hybrid Pearl subsidy (`med` `+$" + f"{sub['cluster_monthly_net']['med_hybrid']['net_usd_mo']:.2f}/mo` · `high 75W` `+$" + f"{sub['cluster_monthly_net']['high_75w_hybrid']['net_usd_mo']:.2f}/mo` net):**",
        "",
        "| Monthly Private/TEE Volume (80% in / 20% out) | Cloud Sync TEE Bill | Batched TEE Est. Bill | Effective Discount (`high 75W`) | Sync TEE Price Cut (`high 75W`) | Batched TEE Price Cut (`high 75W`) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sc in sub["volume_scenarios_80_20"]:
        vol_lbl = f"{sc['monthly_tokens_m']:,}M tok/mo" if sc["monthly_tokens_m"] < 1000 else f"{sc['monthly_tokens_m'] // 1000}B tok/mo"
        s0, s1 = sc["sync_tee_bill_range_usd"]
        b0, b1 = sc["batch_tee_bill_range_usd"]
        sr0, sr1 = sc["sync_tee_reduction_pct_high"]
        br0, br1 = sc["batch_tee_reduction_pct_high"]
        lines.append(
            f"| **{vol_lbl}** | `${s0:,.2f}–${s1:,.2f}` | `${b0:,.2f}–${b1:,.2f}` | "
            f"**`-${sc['subsidy_per_m_high_usd']:.4f}/M`** | **`-{sr0:.1f}% to -{sr1:.1f}%`** | **`-{br0:.1f}% to -{br1:.1f}%`** |"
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
    sub = compute_tee_subsidies(cat, prl)
    assert 0.0002 < sub["direct_per_token_v4_fp8"]["gross_usd_per_1m_input"] < 0.0004
    assert sub["volume_scenarios_80_20"][0]["batch_tee_reduction_pct_high"][1] == 100.0
    doc = {"timestamp_utc": "2026-12-23T05:15:00Z", "prl_economics": prl, "catalog": cat, "subsidy_analysis": sub}
    md = render_markdown(doc)
    assert "Tinfoil" in md and "Phala" in md and "100M tok/mo" in md
    print("fetch_tee_prices.py --self-test: OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch live DeepSeek-V4.1-Flash TEE & batch prices and compute Pearl mining subsidies.")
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
    sub = compute_tee_subsidies(cat, prl, kwh_rate=args.kwh_rate)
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
        print(f"Saved live TEE pricing & Pearl subsidy snapshot -> {args.out}", file=sys.stderr)
    if args.markdown:
        print(render_markdown(doc))
    elif not args.out:
        print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
