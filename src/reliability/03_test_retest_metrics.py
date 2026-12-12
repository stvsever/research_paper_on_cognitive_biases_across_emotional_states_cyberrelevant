"""Stage 19.3 - Test-retest reliability of the LLM scoring instrument.

Compares two independent, fully identical administrations of the elicitation
protocol (run1 = confirmatory dataset, run2 = re-administration) and quantifies
agreement at three levels:

  instrument level : all 2,629 ECBSS cells and all 1,195 affective-component
                     ratings pooled
  sub-domain level : separately within each of the 11 bias families, each of the
                     6 emotion clusters, and each of the 5 V-A-C-U-S components
  conclusion level : stability of the confirmatory mixed-effects coefficients and
                     of the k-means emotion partition (adjusted Rand index)

Reported statistics: Pearson r, Spearman rho, ICC(2,1) absolute agreement,
ICC(3,1) consistency, mean and median absolute difference, RMSE, exact- and
tolerance-band agreement, sign concordance, standard error of measurement, and
the smallest detectable change.

Usage:  python3 src/reliability/03_test_retest_metrics.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("rel_lib", _LIB)
rlib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rlib)

ROOT = rlib.ROOT
sys.path.insert(0, str(ROOT / "src"))
from analysis.data_loader import get_cluster_labels, get_family_short_labels  # noqa: E402

CLUSTER_NAMES = get_cluster_labels()
from analysis.statistical_analysis import cluster_emotions  # noqa: E402

_MLIB = ROOT / "src/meta_analysis/_lib.py"
_ms = importlib.util.spec_from_file_location("ma_lib", _MLIB)
mlib = importlib.util.module_from_spec(_ms)
_ms.loader.exec_module(mlib)

STAGE = ROOT / "src/review_stages/19_reliability_test_retest"
OUT = STAGE / "outputs"
ANALYSIS = ROOT / "src/review_stages/analysis_outputs"
DIMS = ["V", "A", "C", "U", "S"]


def agreement(x, y, tol_bands=(0, 50, 100, 200)) -> dict:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3:
        return {"n": int(n)}
    diff = y - x
    icc = mlib.icc_two_way(x, y)
    r, p_r = stats.pearsonr(x, y)
    rho, p_rho = stats.spearmanr(x, y)
    sd_pooled = float(np.std(np.concatenate([x, y]), ddof=1))
    sem = sd_pooled * math.sqrt(max(0.0, 1.0 - icc["icc21"]))
    nz = (x != 0) | (y != 0)
    out = {
        "n": int(n),
        "pearson_r": float(r), "pearson_p": float(p_r),
        "spearman_rho": float(rho), "spearman_p": float(p_rho),
        "icc21": icc["icc21"], "icc31": icc["icc31"],
        "mean_abs_diff": float(np.mean(np.abs(diff))),
        "median_abs_diff": float(np.median(np.abs(diff))),
        "mean_diff": float(np.mean(diff)),
        "sd_diff": float(np.std(diff, ddof=1)),
        "rmse": float(math.sqrt(np.mean(diff ** 2))),
        "loa_low": float(np.mean(diff) - 1.96 * np.std(diff, ddof=1)),
        "loa_high": float(np.mean(diff) + 1.96 * np.std(diff, ddof=1)),
        "sd_pooled": sd_pooled,
        "sem": float(sem),
        "sdc95": float(1.96 * math.sqrt(2) * sem),
        "sign_concordance": float(np.mean(np.sign(x[nz]) == np.sign(y[nz]))) if nz.sum() else np.nan,
    }
    for t in tol_bands:
        out[f"pct_within_{t}"] = float(np.mean(np.abs(diff) <= t) * 100)
    return out


def main() -> None:
    # Instrument v2 (probability-weighted) administrations when present, else the v1 pair.
    pair = os.getenv("RETEST_RUNS") or ("v2r1,v2r2" if (OUT / "v2r2" / "ecbss_direct.csv").exists() else "run1,run2")
    r1, r2 = (OUT / x.strip() for x in pair.split(","))
    e1 = pd.read_csv(r1 / "emotion_vacus.csv", index_col="emotion")
    e2 = pd.read_csv(r2 / "emotion_vacus.csv", index_col="emotion")
    m1 = pd.read_csv(r1 / "ecbss_direct.csv", index_col="emotion")
    m2 = pd.read_csv(r2 / "ecbss_direct.csv", index_col="emotion")
    p1 = json.loads((r1 / "bias_sensitivity_profiles.json").read_text())
    p2 = json.loads((r2 / "bias_sensitivity_profiles.json").read_text())

    emos = e1.index.intersection(e2.index)
    fams = [c for c in m1.columns if c in m2.columns]
    cells = m1.index.intersection(m2.index)
    short = get_family_short_labels()

    res: dict = {"design": {
        "model": json.loads((r1 / "run_metadata.json").read_text())["model"],
        "temperature": 0.0,
        "n_emotions": int(len(emos)),
        "n_families": int(len(fams)),
        "n_ecbss_cells": int(len(cells) * len(fams)),
        "n_component_ratings": int(len(emos) * len(DIMS)),
    }}

    # ── ECBSS ────────────────────────────────────────────────────────────────
    x = m1.loc[cells, fams].values.ravel()
    y = m2.loc[cells, fams].values.ravel()
    res["ecbss_overall"] = agreement(x, y)
    res["ecbss_by_family"] = {
        short[f]: agreement(m1.loc[cells, f].values, m2.loc[cells, f].values) for f in fams
    }
    # The same two administrations read as stated integers (the v1 readout), when the raw readout is kept.
    raws = [r / "ecbss_readout_raw.csv" for r in (r1, r2)]
    if all(p.exists() for p in raws):
        s1, s2 = (pd.read_csv(p).pivot_table(index="emotion", columns="family_key", values="ecbss_stated")
                  .reindex(index=cells, columns=fams) for p in raws)
        if s1.notna().all().all() and s2.notna().all().all():
            res["ecbss_stated_overall"] = agreement(s1.values.ravel(), s2.values.ravel())

    clusters = pd.read_csv(ANALYSIS / "emotion_cluster_labels.csv", index_col=0).iloc[:, 0]
    res["ecbss_by_cluster"] = {}
    for cid, name in CLUSTER_NAMES.items():
        members = [e for e in clusters[clusters == cid].index if e in cells]
        if len(members) < 3:
            continue
        res["ecbss_by_cluster"][name] = agreement(
            m1.loc[members, fams].values.ravel(), m2.loc[members, fams].values.ravel()
        )

    # ── Affective components ────────────────────────────────────────────────
    res["vacus_overall"] = agreement(
        e1.loc[emos, DIMS].values.ravel(), e2.loc[emos, DIMS].values.ravel()
    )
    res["vacus_by_component"] = {
        d: agreement(e1.loc[emos, d].values, e2.loc[emos, d].values) for d in DIMS
    }

    # ── Bias-family sensitivity weights ─────────────────────────────────────
    wx = np.array([[p1[f][d] for d in DIMS] for f in fams], float).ravel()
    wy = np.array([[p2[f][d] for d in DIMS] for f in fams], float).ravel()
    res["sensitivity_weights"] = agreement(wx, wy, tol_bands=(0, 5, 10, 20))

    # ── Conclusion-level stability ──────────────────────────────────────────
    def fit_betas(emo_df: pd.DataFrame, mat: pd.DataFrame) -> dict:
        recs = []
        for f in fams:
            for e in mat.index:
                if e in emo_df.index:
                    recs.append({"ecbss": mat.loc[e, f], "family": f,
                                 **{d: emo_df.loc[e, d] / 1000.0 for d in DIMS}})
        long = pd.DataFrame(recs).dropna()
        fit = smf.mixedlm("ecbss ~ V + A + C + U + S", long, groups=long["family"]).fit(reml=False)
        return {"params": {k: float(v) for k, v in fit.params.items()},
                "bse": {k: float(v) for k, v in fit.bse.items()},
                "pvalues": {k: float(v) for k, v in fit.pvalues.items()}}

    b1 = fit_betas(e1.loc[emos], m1.loc[cells, fams])
    b2 = fit_betas(e2.loc[emos], m2.loc[cells, fams])
    keys = ["Intercept"] + DIMS
    v1 = np.array([b1["params"][k] for k in keys])
    v2 = np.array([b2["params"][k] for k in keys])
    res["coefficient_stability"] = {
        "run1": b1, "run2": b2,
        "max_abs_delta": float(np.max(np.abs(v1 - v2))),
        "mean_abs_delta": float(np.mean(np.abs(v1 - v2))),
        "pearson_r": float(stats.pearsonr(v1, v2)[0]),
        "sign_agreement": float(np.mean(np.sign(v1) == np.sign(v2))),
        "all_within_run1_ci": bool(np.all(
            np.abs(v1 - v2) <= 1.96 * np.array([b1["bse"][k] for k in keys])
        )),
    }

    c1, _ = cluster_emotions(e1.loc[emos, DIMS])
    c2, _ = cluster_emotions(e2.loc[emos, DIMS])
    conf_raw = pd.crosstab(c1.reindex(emos), c2.reindex(emos)).reindex(
        index=range(6), columns=range(6), fill_value=0)
    # k-means labels are arbitrary across runs; align administration 2 to
    # administration 1 by maximum overlap so the confusion matrix is readable.
    # The adjusted Rand index itself is invariant to this relabelling.
    row_ind, col_ind = linear_sum_assignment(-conf_raw.values)
    mapping = {int(c): int(r) for r, c in zip(row_ind, col_ind)}
    conf = conf_raw.iloc[:, [c for _, c in sorted((mapping[c], c) for c in mapping)]]
    conf.columns = sorted(mapping.values())
    res["partition_stability"] = {
        "adjusted_rand_index": float(adjusted_rand_score(c1.reindex(emos), c2.reindex(emos))),
        "n_emotions": int(len(emos)),
        "confusion_matrix": conf.values.tolist(),
        "label_alignment_run2_to_run1": mapping,
        "n_matched": int(np.trace(conf.values)),
        "pct_matched": float(100 * np.trace(conf.values) / len(emos)),
        "run1_sizes": c1.value_counts().sort_index().tolist(),
        "run2_sizes": c2.value_counts().sort_index().tolist(),
    }

    # Tidy per-cell frame for figure generation.
    tidy = pd.DataFrame({
        "emotion": np.repeat(list(cells), len(fams)),
        "family": np.tile([short[f] for f in fams], len(cells)),
        "run1": m1.loc[cells, fams].values.ravel(),
        "run2": m2.loc[cells, fams].values.ravel(),
    })
    tidy["cluster"] = tidy["emotion"].map(clusters).map(CLUSTER_NAMES)
    tidy.to_csv(OUT / "test_retest_cells.csv", index=False)

    vt = pd.DataFrame({
        "emotion": np.repeat(list(emos), len(DIMS)),
        "component": np.tile(DIMS, len(emos)),
        "run1": e1.loc[emos, DIMS].values.ravel(),
        "run2": e2.loc[emos, DIMS].values.ravel(),
    })
    vt.to_csv(OUT / "test_retest_vacus.csv", index=False)

    (OUT / "test_retest_metrics.json").write_text(json.dumps(res, indent=2, default=mlib._json_default))
    print(json.dumps({
        "ecbss_r": round(res["ecbss_overall"]["pearson_r"], 3),
        "ecbss_icc21": round(res["ecbss_overall"]["icc21"], 3),
        "ecbss_mad": round(res["ecbss_overall"]["mean_abs_diff"], 1),
        "vacus_r": round(res["vacus_overall"]["pearson_r"], 3),
        "vacus_icc21": round(res["vacus_overall"]["icc21"], 3),
        "ari": round(res["partition_stability"]["adjusted_rand_index"], 3),
        "coef_r": round(res["coefficient_stability"]["pearson_r"], 4),
    }, indent=2))


if __name__ == "__main__":
    main()
