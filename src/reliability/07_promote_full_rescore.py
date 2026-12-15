"""Stage 22.2 - promote the full rescore to the canonical study dataset.

The primary coder of the full rescore (DeepSeek V4.1 Flash, administration 1) becomes the
confirmatory dataset; administration 2 is its test-retest replicate. No network calls.

    python3 src/reliability/07_promote_full_rescore.py

Steps:
  1. run_metadata.json for each primary administration (readout diagnostics, cost from the ledger);
  2. administration 1 through 02_promote_primary.py (Stage 12 tables and analysis inputs);
  3. the primary forecasts under the Stage 18 file names that 10_calibrate_ecbss.py reads.
Then:
    python3 src/analysis/run_pipeline.py --force
    RETEST_RUNS=<a1>,<a2> python3 src/reliability/03_test_retest_metrics.py
    python3 src/meta_analysis/10_calibrate_ecbss.py && python3 src/meta_analysis/11_generate_tables.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((ROOT / "src/reliability/settings/full_rescore.yaml").read_text())
S22 = ROOT / "src/review_stages/22_full_rescore/outputs"
MA_OUT = ROOT / "src/review_stages/18_meta_analytic_calibration/outputs"


def _ledger() -> pd.DataFrame:
    rows = [json.loads(x) for x in (S22 / "spend_ledger.jsonl").read_text().splitlines() if x.strip()]
    return pd.DataFrame(rows)


def _metadata(m: dict, a: int, led: pd.DataFrame) -> dict:
    d = S22 / m["key"] / f"a{a}"
    raw = pd.read_csv(d / "ecbss_raw.csv")
    vac = pd.read_csv(d / "emotion_vacus.csv")
    sc = m["scoring"]
    n_adm = int(m.get("administrations", 1))
    mine = led[(led["model"] == m["key"]) & led["task"].isin(["ecbss", "vacus", "profiles"])]
    ts = pd.to_datetime(mine["t"], unit="s", utc=True) if len(mine) else None
    diag = {"n_distinct_cells": int(raw["ecbss"].round(1).nunique())}
    if "ecbss_stated" in raw:
        diag.update({
            "n_distinct_stated": int(raw["ecbss_stated"].nunique()),
            "pct_cells_on_multiple_of_50": float(np.mean(np.isclose(raw["ecbss"] % 50, 0)) * 100),
            "pct_stated_on_multiple_of_50": float(np.mean(np.isclose(raw["ecbss_stated"] % 50, 0)) * 100),
            "r_readout_vs_stated": float(np.corrcoef(raw["ecbss"], raw["ecbss_stated"])[0, 1]),
            "mean_p_sign": float(raw["p_sign"].mean()),
            "median_p_mode": float(raw["p_mode"].median()),
            "median_n_candidates": float(raw["n_candidates"].median()),
        })
    ep = sc["endpoint"]
    return {
        "run_id": f"s22-{m['key']}-a{a}",
        "model": m["model"],
        "label": m["label"],
        "provider": ep["provider"],
        "quantizations": ",".join(ep.get("quantizations") or []) or "provider default",
        "instrument": "v2: unchanged v1 prompts and JSON format; " + (
            "probability-weighted readout of the value token" if sc["readout"] == "logprob"
            else f"sign-conditioned mean of {sc.get('k', 5)} samples"),
        "temperature": sc.get("temperature"),
        "reasoning": json.dumps(sc.get("reasoning")),
        "top_logprobs": 20 if sc["readout"] == "logprob" else None,
        "n_ecbss_cells": int(len(raw)),
        "n_emotion_ok": int((vac["status"] == "ok").sum()),
        "n_errors": 0,
        "cost_usd": round(float(mine["usd"].sum()) / n_adm, 6),
        "cost_note": "scoring cost of this model split equally over its administrations",
        "first_call_utc": ts.min().strftime("%Y-%m-%dT%H:%M:%SZ") if ts is not None else None,
        "last_call_utc": ts.max().strftime("%Y-%m-%dT%H:%M:%SZ") if ts is not None else None,
        "diagnostics": diag,
    }


def main() -> None:
    led = _ledger()
    prim = next(m for m in CFG["models"] if m["role"] == "primary")
    for m in CFG["models"]:
        for a in range(1, int(m.get("administrations", 1)) + 1):
            d = S22 / m["key"] / f"a{a}"
            if (d / "ecbss_direct.csv").exists():
                meta = _metadata(m, a, led)
                (d / "run_metadata.json").write_text(json.dumps(meta, indent=2))
                if "ecbss_stated" in pd.read_csv(d / "ecbss_raw.csv", nrows=1):
                    shutil.copy(d / "ecbss_raw.csv", d / "ecbss_readout_raw.csv")
                print(f"metadata: {m['key']} a{a}  cost USD {meta['cost_usd']:.4f}  {meta['diagnostics']}")
    a1 = S22 / prim["key"] / "a1"
    subprocess.run([sys.executable, str(ROOT / "src/reliability/02_promote_primary.py"), "--src", str(a1)], check=True)

    # forecasts of the primary coder under the Stage 18 names
    fc_led = led[(led["model"] == prim["key"]) & led["task"].str.startswith("forecast")]
    for mode, reps in prim["forecasts"]["regimes"].items():
        for r in range(1, int(reps) + 1):
            src = S22 / prim["key"] / f"forecast_{mode}_r{r}.csv"
            if not src.exists():
                print(f"forecasts not ready, skipped: {src.name}")
                continue
            f = pd.read_csv(src)
            f.to_csv(MA_OUT / f"09_resolution_preserved_{mode}_r{r}.csv", index=False)
            ok = f[f["status"] == "ok"]
            col = "ecbss_rp" if mode == "rubric" else "g_hat"
            task_led = fc_led[fc_led["task"] == f"forecast_{mode}"]
            summ = {"mode": mode, "run": f"r{r}", "model": prim["model"],
                    "temperature": 0.0, "reasoning_enabled": mode == "deliberative",
                    "endpoint": prim["forecasts"]["endpoint"]["provider"],
                    "n_contrasts": int(len(f)), "n_ok": int(len(ok)), "value_column": col,
                    "describe": ok[col].describe().to_dict(),
                    "pct_positive": float((ok[col] > 0).mean() * 100),
                    "n_distinct_values": int(ok[col].nunique()),
                    "usage": {"calls": int(len(task_led)), "prompt_tokens": int(task_led["prompt"].sum()),
                              "completion_tokens": int(task_led["completion"].sum()),
                              "reasoning_tokens": int(task_led["reasoning"].sum()),
                              "cost_usd": round(float(task_led["usd"].sum()) / int(reps), 6)},
                    "source": str(src.relative_to(ROOT))}
            (MA_OUT / f"09_resolution_preserved_summary_{mode}_r{r}.json").write_text(json.dumps(summ, indent=2, default=float))
            if mode == "deliberative" and r == 1:
                f.to_csv(MA_OUT / "09_resolution_preserved.csv", index=False)
            print(f"forecasts: {mode} r{r}  {len(ok)}/{len(f)} ok")
    print("promoted; next: run_pipeline.py --force, 03 (RETEST_RUNS), 10_calibrate_ecbss.py, 11_generate_tables.py")


if __name__ == "__main__":
    main()
