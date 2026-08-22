"""Stage 18.8 - Random-effects meta-analysis of the empirical benchmark.

Fits the pooled models that define the empirical ground truth against which the
LLM-elicited ECBSS matrix is calibrated in Stage 18.10:

  * overall random-effects pooling (REML, Knapp-Hartung interval)
  * subgroup pooling by bias family, by emotion block, and by emotion cluster
  * cell-level pooling for every emotion-cluster x bias-family cell with k >= 2
  * heterogeneity (Q, I^2, tau^2, prediction interval)
  * small-study effects (Egger regression, Duval-Tweedie trim-and-fill)
  * weighted meta-regression of g on the five V-A-C-U-S affective components,
    the empirical counterpart of the confirmatory mixed-effects model
  * moderator contrasts for design, induction type, study quality, cyber context

Usage:  python3 src/meta_analysis/08_meta_models.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("ma_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)

import sys  # noqa: E402
sys.path.insert(0, str(lib.ROOT / "src"))
from analysis.data_loader import get_cluster_labels  # noqa: E402

CLUSTER_NAMES = get_cluster_labels()



def subgroup(df: pd.DataFrame, key: str, min_k: int = 2) -> dict:
    out = {}
    for lvl, grp in df.groupby(key):
        if len(grp) < min_k:
            continue
        res = lib.random_effects(grp["g"], grp["var_g"])
        res["n_studies"] = int(grp["study_key"].nunique())
        res["n_participants"] = int(grp["n_analysis"].sum())
        out[str(lvl)] = res
    return out


def meta_regression(df: pd.DataFrame, predictors: list[str], label: str) -> dict:
    """Weighted least squares with random-effects weights (tau^2 from the null model)."""
    d = df.dropna(subset=predictors + ["g", "var_g"]).copy()
    if len(d) < len(predictors) + 3:
        return {"label": label, "k": int(len(d)), "note": "insufficient k"}
    tau2 = lib.random_effects(d["g"], d["var_g"])["tau2"]
    w = 1.0 / (d["var_g"].values + tau2)
    X = sm.add_constant(d[predictors].values / 1000.0)  # components on the +/-1 scale
    fit = sm.WLS(d["g"].values, X, weights=w).fit(cov_type="HC3")
    names = ["intercept"] + predictors
    resid_tau2 = lib.random_effects(pd.Series(fit.resid), d["var_g"])["tau2"]
    return {
        "label": label,
        "k": int(len(d)),
        "n_studies": int(d["study_key"].nunique()),
        "coefficients": {n: float(b) for n, b in zip(names, fit.params)},
        "se": {n: float(s) for n, s in zip(names, fit.bse)},
        "p": {n: float(p) for n, p in zip(names, fit.pvalues)},
        "ci_low": {n: float(c) for n, c in zip(names, fit.conf_int()[:, 0])},
        "ci_high": {n: float(c) for n, c in zip(names, fit.conf_int()[:, 1])},
        "r2": float(fit.rsquared),
        "tau2_null": float(tau2),
        "tau2_residual": float(resid_tau2),
        "r2_heterogeneity_explained": float(max(0.0, 1.0 - resid_tau2 / tau2)) if tau2 > 0 else np.nan,
    }


def main() -> None:
    agg = pd.read_csv(lib.OUT / "07_effects_aggregated.csv")
    raw = pd.read_csv(lib.OUT / "07_effects_harmonised.csv")
    agg["cluster_name"] = agg["modal_cluster"].map(CLUSTER_NAMES)

    overall = lib.random_effects(agg["g"], agg["var_g"])
    overall["n_studies"] = int(agg["study_key"].nunique())
    overall["n_participants"] = int(agg["n_analysis"].sum())
    overall_abs = lib.random_effects(agg["g"].abs(), agg["var_g"])

    egger = lib.eggers_test(agg["g"], agg["var_g"])
    tf = lib.trim_and_fill(agg["g"], agg["var_g"])

    by_family = subgroup(agg, "family_label")
    by_block = subgroup(agg, "emotion_block")
    by_cluster = subgroup(agg, "cluster_name")
    by_design = subgroup(agg, "design")
    by_quality = subgroup(agg, "quality")
    by_induction = subgroup(agg, "induction", min_k=3)
    by_cyber = subgroup(agg, "cyber_context")

    cells = {}
    for (cl, fam), grp in agg.groupby(["modal_cluster", "family_label"]):
        if len(grp) < 2:
            continue
        res = lib.random_effects(grp["g"], grp["var_g"])
        res["n_studies"] = int(grp["study_key"].nunique())
        cells[f"{int(cl)}|{fam}"] = res

    # Family-level Egger tests where k permits
    egger_by_family = {
        lvl: lib.eggers_test(g["g"], g["var_g"])
        for lvl, g in agg.groupby("family_label") if len(g) >= 6
    }

    metareg = meta_regression(agg, [f"{d}_block" for d in lib.DIMS], "g ~ V+A+C+U+S")
    metareg_valence = meta_regression(agg, ["V_block"], "g ~ V only")

    results = {
        "overall": overall,
        "overall_absolute_magnitude": overall_abs,
        "small_study_effects": {"egger": egger, "trim_and_fill": tf, "egger_by_family": egger_by_family},
        "by_bias_family": by_family,
        "by_emotion_block": by_block,
        "by_emotion_cluster": by_cluster,
        "by_design": by_design,
        "by_quality": by_quality,
        "by_induction": by_induction,
        "by_cyber_context": by_cyber,
        "cluster_by_family_cells": cells,
        "meta_regression_vacus": metareg,
        "meta_regression_valence_only": metareg_valence,
        "counts": {
            "n_effects_raw": int(len(raw)),
            "n_effects_aggregated": int(len(agg)),
            "n_studies": int(agg["study_key"].nunique()),
            "n_participants_total": int(agg.groupby("study_key")["n_analysis"].max().sum()),
            "n_families_with_k_ge_3": int(sum(v["k"] >= 3 for v in by_family.values())),
            "n_cells_k_ge_2": len(cells),
        },
    }
    lib.save_json(results, "08_meta_results.json")

    fam_tbl = pd.DataFrame(by_family).T.reset_index().rename(columns={"index": "family_label"})
    fam_tbl.to_csv(lib.OUT / "08_pooled_by_family.csv", index=False)
    cl_tbl = pd.DataFrame(by_cluster).T.reset_index().rename(columns={"index": "cluster_name"})
    cl_tbl.to_csv(lib.OUT / "08_pooled_by_cluster.csv", index=False)
    cell_tbl = pd.DataFrame(cells).T.reset_index().rename(columns={"index": "cell"})
    cell_tbl.to_csv(lib.OUT / "08_pooled_cells.csv", index=False)

    print(json.dumps({
        "overall_g": round(overall["estimate"], 3),
        "ci": [round(overall["ci_low"], 3), round(overall["ci_high"], 3)],
        "k": overall["k"], "I2": round(overall["I2"], 1), "tau2": round(overall["tau2"], 4),
        "egger_p": None if not np.isfinite(egger.get("p", np.nan)) else round(egger["p"], 4),
        "trim_fill_k0": tf.get("k0"),
        "n_family_subgroups": len(by_family), "n_cells": len(cells),
        "metareg_r2": None if "r2" not in metareg else round(metareg["r2"], 3),
    }, indent=2))


if __name__ == "__main__":
    main()
