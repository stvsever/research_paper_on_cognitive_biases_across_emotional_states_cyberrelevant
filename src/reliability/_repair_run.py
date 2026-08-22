"""Fill residual gaps in a scoring replicate.

At a few thousand calls a handful of requests fail past the retry ladder, which
leaves a small number of empty cells. Those gaps are not missing at random with
respect to anything the analysis models, but they do reduce the cells available
for test-retest comparison, so they are re-elicited with the identical prompt,
schema, temperature and model.

Not part of the sequential pipeline: run it after `01_run_scoring_replicate.py`
if that run reports any failures.

Usage:  python3 src/reliability/_repair_run.py --run run1
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("reliability_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    out = lib.STAGE_DIR / "outputs" / args.run

    emo = pd.read_csv(out / "emotion_vacus.csv")
    bad = emo.loc[emo["status"] != "ok", "emotion"].tolist()
    if bad:
        print(f"re-eliciting {len(bad)} affective-component ratings: {bad}")
        fixed = lib.score_emotions(bad)
        emo = emo.set_index("emotion")
        for e in fixed.index:
            if fixed.loc[e, "status"] == "ok":
                for c in fixed.columns:
                    emo.loc[e, c] = fixed.loc[e, c]
        emo.reset_index().to_csv(out / "emotion_vacus.csv", index=False)

    mat = pd.read_csv(out / "ecbss_direct.csv", index_col="emotion")
    gaps = [(e, f) for e in mat.index for f in mat.columns if pd.isna(mat.loc[e, f])]
    if gaps:
        print(f"re-eliciting {len(gaps)} ECBSS cells: {gaps}")
        emotions = sorted({e for e, _ in gaps})
        fams = sorted({f for _, f in gaps})
        sub, rows = lib.score_ecbss(emotions, fams)
        for e, f in gaps:
            v = sub.loc[e, f] if (e in sub.index and f in sub.columns) else np.nan
            if pd.notna(v):
                mat.loc[e, f] = v
        mat.to_csv(out / "ecbss_direct.csv")
        with open(out / "ecbss_direct_raw.jsonl", "a") as fh:
            for r in rows:
                if (r["emotion"], r["family_key"]) in set(gaps):
                    fh.write(json.dumps(r) + "\n")

    meta_path = out / "run_metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["n_ecbss_cells"] = int(mat.notna().sum().sum())
    meta["n_emotion_ok"] = int((pd.read_csv(out / "emotion_vacus.csv")["status"] == "ok").sum())
    meta["repaired"] = {"n_emotion_ratings": len(bad), "n_ecbss_cells": len(gaps)}
    meta_path.write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ["run_id", "n_ecbss_cells", "n_emotion_ok", "repaired"]}, indent=2))


if __name__ == "__main__":
    main()
