"""Stage 19 (instrument v2) - probability-weighted readout of the unchanged instrument.

Same prompts, JSON format, model, temperature and reasoning setting as the v1 administrations;
each call also returns token log-probabilities, and every score is read out as the model's stated
sign times its probability-weighted mean magnitude (src/cbias/scoring/probability_weighted.py).
The stated value of the same call is stored beside it, so the v1-style integer is reproduced
within the same administration. Bias-family sensitivity profiles are not re-elicited (not on the
heaped rubric) and are copied from the v1 administration of the same occasion.

    python3 src/reliability/05_run_probability_weighted.py --run v2r1 [--budget 1.0]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/reliability"))

import _lib as rl  # noqa: E402
from cbias.scoring import probability_weighted as pw  # noqa: E402

MODEL = os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-v4-flash-0731")
PROVIDER = os.getenv("OPENROUTER_PROVIDER", "cohere")
QUANT = os.getenv("OPENROUTER_QUANTIZATIONS", "fp8")
DIMS = rl.DIMS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--budget", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    out = rl.STAGE_DIR / "outputs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    emotions = sorted(rl.load_emotion_lexicon(), key=str.lower)
    fams = list(rl.BIAS_FAMILY_DESCRIPTIONS)
    cl = pw.ReadoutClient(MODEL, PROVIDER, QUANT.split(",") if QUANT else None)
    emo_sys = rl.emotion_system_prompt()

    def ecbss(item):
        e, fk = item
        if cl.cost_usd >= a.budget:
            return {"emotion": e, "family_key": fk, "status": "budget"}
        prompt = rl.ECBSS_USER_TEMPLATE.format(emotion=e, family_name=fk.replace("_", " ").title(),
                                               family_description=rl.BIAS_FAMILY_DESCRIPTIONS[fk][:600])

        def call():
            _, toks = cl.tokens(rl.ECBSS_SYSTEM_PROMPT, prompt, max_tokens=16)
            vals = pw.read_values(toks, "ecbss")
            if not vals:
                raise ValueError("no ecbss value in the token stream")
            v = vals[0]
            return {"emotion": e, "family_key": fk, "ecbss": max(-1000.0, min(1000.0, v["value"])),
                    "ecbss_stated": v["stated"], "p_sign": v["p_sign"], "p_mode": v["p_mode"],
                    "n_candidates": v["n_candidates"], "status": "ok"}
        r = pw.with_retries(call)
        return r if r.get("status") == "ok" else {"emotion": e, "family_key": fk, **r}

    def vacus(e):
        if cl.cost_usd >= a.budget:
            return {"emotion": e, "status": "budget"}

        def call():
            content, toks = cl.tokens(emo_sys, rl.emotion_user_prompt(e), max_tokens=420)
            parsed = json.loads(content)
            blob = parsed.get("scores", {}) or {}
            stated = {d: int((blob.get(d) or {}).get("right_pole_score_0_1000")) for d in DIMS}
            vals = pw.read_values(toks, "right_pole_score_0_1000")
            row = {"emotion": e, "status": "ok"}
            for d, v in zip(DIMS, vals[:5]):
                if int(abs(v["stated"])) != stated[d]:
                    raise ValueError(f"readout order mismatch at {d}")
                row[d] = 2 * v["value"] - 1000          # signed -1000..+1000, as in v1
                row[f"{d}_stated"] = 2 * stated[d] - 1000
            if len(vals) < 5:
                raise ValueError("fewer than five component values")
            return row
        r = pw.with_retries(call)
        return r if r.get("status") == "ok" else {"emotion": e, **r}

    t0 = time.time()
    rows_e, rows_v = [], []
    with ThreadPoolExecutor(a.workers) as pool:
        fv = [pool.submit(vacus, e) for e in emotions]
        fe = [pool.submit(ecbss, (e, f)) for e in emotions for f in fams]
        for i, f in enumerate(as_completed(fv + fe), 1):
            r = f.result()
            (rows_v if "family_key" not in r else rows_e).append(r)
            if i % 500 == 0 or i == len(fv) + len(fe):
                print(f"  {a.run}: {i}/{len(fv) + len(fe)} | {time.time()-t0:.0f}s | USD {cl.cost_usd:.4f}", flush=True)
    raw = pd.DataFrame(rows_e)
    raw.to_csv(out / "ecbss_readout_raw.csv", index=False)
    ok = raw[raw["status"] == "ok"]
    mat = ok.pivot_table(index="emotion", columns="family_key", values="ecbss").reindex(index=emotions, columns=fams)
    mat = mat.round(1)
    mat.index.name = "emotion"
    mat.to_csv(out / "ecbss_direct.csv")
    st = ok.pivot_table(index="emotion", columns="family_key", values="ecbss_stated").reindex(index=emotions, columns=fams)
    st.index.name = "emotion"
    st.to_csv(out / "ecbss_stated.csv")
    vac = pd.DataFrame(rows_v).set_index("emotion").reindex(emotions)
    vac["status"] = vac["status"].fillna("error")
    vac[DIMS] = vac[DIMS].astype(float).round(1)
    vac.reset_index().to_csv(out / "emotion_vacus.csv", index=False)
    src_prof = rl.STAGE_DIR / "outputs" / ("run1" if a.run.endswith("1") else "run2") / "bias_sensitivity_profiles.json"
    shutil.copy(src_prof, out / "bias_sensitivity_profiles.json")
    v = mat.stack()
    s = st.stack().reindex(v.index)
    diag = {"n_distinct_cells": int(v.nunique()), "n_distinct_stated": int(s.nunique()),
            "pct_cells_on_multiple_of_50": float((v % 50 == 0).mean() * 100),
            "pct_stated_on_multiple_of_50": float((s % 50 == 0).mean() * 100),
            "r_readout_vs_stated": float(np.corrcoef(v, s)[0, 1]),
            "mean_p_sign": float(ok["p_sign"].mean()), "median_p_mode": float(ok["p_mode"].median())}
    meta = {"run_id": a.run, "model": MODEL, "provider": PROVIDER, "quantizations": QUANT,
            "instrument": "v2: unchanged v1 prompts and JSON format; probability-weighted readout of the value token",
            "temperature": 0.0, "reasoning": "disabled", "top_logprobs": 20,
            "n_ecbss_cells": int(mat.notna().sum().sum()), "n_emotion_ok": int((vac["status"] == "ok").sum()),
            "n_errors": int((raw["status"] != "ok").sum()) + int((vac["status"] != "ok").sum()),
            "cost_usd": round(cl.cost_usd, 6), "elapsed_seconds": round(time.time() - t0, 1),
            "diagnostics": diag, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
