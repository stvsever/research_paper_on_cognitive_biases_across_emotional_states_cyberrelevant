"""Stage 19.2 - Promote a scoring replicate to the canonical study dataset.

Replicate `run1` is the confirmatory dataset. This stage copies it into the
canonical Stage 12 and analysis-output locations that the downstream statistical
pipeline reads, so that every figure, table and reported statistic derives from
one explicitly identified administration.

Usage:  python3 src/reliability/02_promote_primary.py [--run run1 | --src <administration folder>]
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STAGE19 = ROOT / "src/review_stages/19_reliability_test_retest/outputs"
STAGE12 = ROOT / "src/review_stages/12_emotion_dimension_calibration/outputs"
ANALYSIS = ROOT / "src/review_stages/analysis_outputs"
DIMS = ["V", "A", "C", "U", "S"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run1")
    ap.add_argument("--src", default="", help="an administration folder elsewhere (e.g. Stage 22 outputs/v41flash/a1)")
    args = ap.parse_args()
    src = Path(args.src).resolve() if args.src else STAGE19 / args.run
    if not (src / "ecbss_direct.csv").exists():
        raise SystemExit(f"Replicate {args.run} is incomplete: {src}")

    STAGE12.mkdir(parents=True, exist_ok=True)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src / "run_metadata.json").read_text())

    # ── Stage 12 wide/long affective-component tables ───────────────────────
    emo = pd.read_csv(src / "emotion_vacus.csv")
    wide_rows, long_rows = [], []
    for _, r in emo.iterrows():
        row = {"emotion": r["emotion"], "model_used": meta["model"],
               "status": "ok" if r["status"] == "ok" else "error",
               "error": "" if r["status"] == "ok" else str(r["status"]),
               "rationale": str(r.get("rationale", ""))}
        for d in DIMS:
            signed = round(float(r[d]), 1)   # v2 scores are continuous (probability-weighted)
            right = round((signed + 1000) / 2, 1)
            conf = float(r.get(f"{d}_conf", 0.5))
            row[f"{d}_right_pole_score_0_1000"] = right
            row[f"{d}_left_pole_score_0_1000"] = 1000 - right
            row[f"{d}_signed_score_m1000_to_p1000"] = signed
            row[f"{d}_direction_code"] = 1 if signed > 0 else (-1 if signed < 0 else 0)
            row[f"{d}_confidence_0_1"] = conf
            long_rows.append({
                "emotion": r["emotion"], "dimension": d,
                "right_pole_score_0_1000": right, "left_pole_score_0_1000": 1000 - right,
                "signed_score_m1000_to_p1000": signed, "confidence_0_1": conf,
                "model_used": meta["model"], "status": row["status"],
            })
        wide_rows.append(row)

    def _write(path: Path, rows: list[dict]) -> None:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write(STAGE12 / "emotion_semantic_scores_wide.csv", wide_rows)
    _write(STAGE12 / "emotion_semantic_scores_long.csv", long_rows)

    # ── Canonical analysis inputs ───────────────────────────────────────────
    shutil.copy(src / "ecbss_direct.csv", ANALYSIS / "ecbss_direct.csv")
    for raw in ("ecbss_direct_raw.jsonl", "ecbss_readout_raw.csv"):  # v1 or v2 raw record
        if (src / raw).exists():
            shutil.copy(src / raw, ANALYSIS / raw)
    profiles = json.loads((src / "bias_sensitivity_profiles.json").read_text())
    (ANALYSIS / "bias_sensitivity_profiles.json").write_text(json.dumps(profiles, indent=2))
    (ANALYSIS / "primary_run_provenance.json").write_text(json.dumps(meta, indent=2))

    print(json.dumps({
        "promoted_run": str(src.relative_to(ROOT)) if args.src else args.run,
        "model": meta["model"],
        "n_emotions": len(wide_rows),
        "n_ecbss_cells": meta["n_ecbss_cells"],
        "cost_usd": meta.get("cost_usd", (meta.get("usage") or {}).get("cost_usd")),
        "targets": [str(STAGE12), str(ANALYSIS)],
    }, indent=2))


if __name__ == "__main__":
    main()
