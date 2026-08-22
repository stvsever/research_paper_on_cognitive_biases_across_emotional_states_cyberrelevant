"""Stage 18.8 - Calibration of the LLM ECBSS scale against the empirical benchmark.

The ECBSS is elicited on an arbitrary -1000/+1000 rubric scale. This stage
estimates the affine map from that rubric onto the standardised mean-difference
metric using the Stage 18.7 pooled estimates as the criterion, quantifies how
well the LLM recovers the empirical pattern, and writes a fully calibrated
ECBSS matrix expressed in Cohen's d units.

Criterion sets (in decreasing granularity)
  block   : emotion-construct block x bias family   (primary)
  cluster : emotion cluster x bias family
  family  : bias-family marginals

Validation metrics: Pearson/Spearman correlation, ICC(2,1)/(3,1), directional
concordance with an exact binomial test, ROC-AUC for sign recovery, calibration
slope/intercept, mean absolute and root-mean-square error before and after
calibration, k-fold and leave-one-family-out cross-validated error, and
Bland-Altman limits of agreement.

Usage:  python3 src/meta_analysis/08_calibrate_ecbss.py
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("ma_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)

import sys  # noqa: E402
sys.path.insert(0, str(lib.ROOT / "src"))
from analysis.data_loader import get_cluster_labels, get_family_short_labels  # noqa: E402

CLUSTER_NAMES = get_cluster_labels()

ANALYSIS = lib.ROOT / "src/review_stages/analysis_outputs"
# Criterion-set inclusion thresholds. The finest (emotion-block x family) grid is
# built from every available pooled estimate, including single-study cells, whose
# sampling variance enters the inverse-variance weighting directly; the coarser
# grids require replication.
MIN_K_BLOCK = 1
MIN_K_COARSE = 2


def _criterion_var(pooled: dict, tau2_global: float) -> float:
    """Uncertainty about a cell's TRUE effect.

    A cell estimated from k studies carries both its sampling error and the
    residual between-study heterogeneity; for k = 1 the latter is the whole of
    tau^2. Ignoring it would let a single very large-N study dominate the
    inverse-variance weighting of the calibration fit.
    """
    return float(pooled["se"] ** 2 + tau2_global / max(pooled["k"], 1))


def build_criterion_sets(agg: pd.DataFrame, ecbss: pd.DataFrame, clusters: pd.Series) -> dict[str, pd.DataFrame]:
    tau2_global = lib.random_effects(agg["g"], agg["var_g"])["tau2"]
    blocks = lib.load_emotion_lexicon_blocks()
    short = get_family_short_labels()
    lab2key = {v: k for k, v in short.items()}

    rows_block = []
    for (blk, fam_label), grp in agg.groupby(["emotion_block", "family_label"]):
        if len(grp) < MIN_K_BLOCK:
            continue
        fam_key = lab2key[fam_label]
        members = [m for m in blocks[blk]["canonical"] if m in ecbss.index]
        if not members:
            continue
        pooled = lib.random_effects(grp["g"], grp["var_g"])
        rows_block.append({
            "level": "block", "emotion_block": blk, "family_key": fam_key, "family_label": fam_label,
            "ecbss": float(ecbss.loc[members, fam_key].mean()),
            "ecbss_sd": float(ecbss.loc[members, fam_key].std()),
            "n_lexicon_members": len(members),
            "g_obs": pooled["estimate"], "se_obs": math.sqrt(_criterion_var(pooled, tau2_global)),
            "var_obs": _criterion_var(pooled, tau2_global),
            "k": pooled["k"], "I2": pooled["I2"],
            "n_studies": int(grp["study_key"].nunique()),
        })

    rows_cluster = []
    for (cl, fam_label), grp in agg.groupby(["modal_cluster", "family_label"]):
        if len(grp) < MIN_K_COARSE:
            continue
        fam_key = lab2key[fam_label]
        members = clusters[clusters == int(cl)].index
        members = [m for m in members if m in ecbss.index]
        if not members:
            continue
        pooled = lib.random_effects(grp["g"], grp["var_g"])
        rows_cluster.append({
            "level": "cluster", "cluster": int(cl), "cluster_name": CLUSTER_NAMES.get(int(cl), str(cl)),
            "family_key": fam_key, "family_label": fam_label,
            "ecbss": float(ecbss.loc[members, fam_key].mean()),
            "ecbss_sd": float(ecbss.loc[members, fam_key].std()),
            "n_lexicon_members": len(members),
            "g_obs": pooled["estimate"], "se_obs": math.sqrt(_criterion_var(pooled, tau2_global)),
            "var_obs": _criterion_var(pooled, tau2_global),
            "k": pooled["k"], "I2": pooled["I2"],
            "n_studies": int(grp["study_key"].nunique()),
        })

    rows_family = []
    for fam_label, grp in agg.groupby("family_label"):
        if len(grp) < MIN_K_COARSE:
            continue
        fam_key = lab2key[fam_label]
        pooled = lib.random_effects(grp["g"], grp["var_g"])
        rows_family.append({
            "level": "family", "family_key": fam_key, "family_label": fam_label,
            "ecbss": float(ecbss[fam_key].mean()), "ecbss_sd": float(ecbss[fam_key].std()),
            "n_lexicon_members": int(len(ecbss)),
            "g_obs": pooled["estimate"], "se_obs": math.sqrt(_criterion_var(pooled, tau2_global)),
            "var_obs": _criterion_var(pooled, tau2_global),
            "k": pooled["k"], "I2": pooled["I2"],
            "n_studies": int(grp["study_key"].nunique()),
        })

    return {
        "block": pd.DataFrame(rows_block),
        "cluster": pd.DataFrame(rows_cluster),
        "family": pd.DataFrame(rows_family),
    }


def fit_calibration(df: pd.DataFrame) -> dict:
    x = df["ecbss"].values / 1000.0
    y = df["g_obs"].values
    w = 1.0 / np.maximum(df["var_obs"].values, 1e-6)
    X = sm.add_constant(x)
    fit = sm.WLS(y, X, weights=w).fit()
    a, b = float(fit.params[0]), float(fit.params[1])
    pred = a + b * x
    r, p_r = stats.pearsonr(x, y)
    rho, p_rho = stats.spearmanr(x, y)
    sign_match = np.sign(x) == np.sign(y)
    n_dir = int(np.sum(np.sign(x) != 0))
    binom = stats.binomtest(int(sign_match.sum()), len(x), 0.5, alternative="greater")
    pos = int((y > 0).sum())
    neg = int((y <= 0).sum())
    try:
        # ROC-AUC is unstable when one sign class is nearly empty; report it only
        # when both classes carry at least four criterion cells.
        auc = (float(roc_auc_score((y > 0).astype(int), x))
               if min(pos, neg) >= 4 else np.nan)
    except Exception:  # noqa: BLE001
        auc = np.nan

    # Permutation reference distributions: with a few dozen criterion cells the
    # parametric p-values for r and for sign concordance are not dependable.
    rng = np.random.default_rng(42)
    perm_r, perm_conc = [], []
    for _ in range(5000):
        xs = rng.permutation(x)
        perm_r.append(abs(np.corrcoef(xs, y)[0, 1]))
        perm_conc.append(float(np.mean(np.sign(xs) == np.sign(y))))
    perm_p_r = float(np.mean(np.asarray(perm_r) >= abs(r)))
    perm_p_conc = float(np.mean(np.asarray(perm_conc) >= float(sign_match.mean())))
    tau, tau_p = stats.kendalltau(x, y)

    # Sign agreement must be judged against the majority-class base rate: almost
    # every criterion cell is positive, so a constant "amplifies" prediction is
    # already highly concordant.
    majority = max(pos, neg) / max(pos + neg, 1)
    binom_vs_base = stats.binomtest(int(sign_match.sum()), len(x), majority, alternative="greater")

    # Constant-predictor baseline: predicting the grand mean for every cell.
    const_mu = float(np.average(y, weights=w))
    mae_const = float(np.mean(np.abs(const_mu - y)))
    rmse_const = float(math.sqrt(np.mean((const_mu - y) ** 2)))

    # Moment-matching (distributional) map: converts the rubric onto the
    # empirical metric by matching mean and spread, without relying on a
    # significant cell-level slope.
    mm_b = float(np.std(y, ddof=1) / max(np.std(x, ddof=1), 1e-9))
    mm_a = float(np.mean(y) - mm_b * np.mean(x))
    mm_pred = mm_a + mm_b * x
    naive = x  # ECBSS/1000 read directly as if it were d
    iso = IsotonicRegression(out_of_bounds="clip").fit(x, y, sample_weight=w)
    return {
        "n_cells": int(len(df)),
        "intercept": a,
        "slope_d_per_1000_ecbss": b,
        "slope_se": float(fit.bse[1]),
        "slope_p": float(fit.pvalues[1]),
        "slope_ci": [float(fit.conf_int()[1, 0]), float(fit.conf_int()[1, 1])],
        "r2_weighted": float(fit.rsquared),
        "pearson_r": float(r), "pearson_p": float(p_r), "pearson_perm_p": perm_p_r,
        "spearman_rho": float(rho), "spearman_p": float(p_rho),
        "kendall_tau": float(tau), "kendall_p": float(tau_p),
        "n_positive_cells": pos, "n_negative_cells": neg,
        "icc": lib.icc_two_way(pred, y),
        "directional_concordance": float(sign_match.mean()),
        "directional_binom_p": float(binom.pvalue),
        "directional_perm_p": perm_p_conc,
        "n_directional_cells": n_dir,
        "roc_auc_sign": auc,
        "majority_class_baseline": float(majority),
        "directional_p_vs_baseline": float(binom_vs_base.pvalue),
        "constant_predictor_mae": mae_const,
        "constant_predictor_rmse": rmse_const,
        "moment_matching_intercept": mm_a,
        "moment_matching_slope": mm_b,
        "moment_matching_mae": float(np.mean(np.abs(mm_pred - y))),
        "mae_calibrated": float(np.mean(np.abs(pred - y))),
        "rmse_calibrated": float(math.sqrt(np.mean((pred - y) ** 2))),
        "mae_uncalibrated": float(np.mean(np.abs(naive - y))),
        "rmse_uncalibrated": float(math.sqrt(np.mean((naive - y) ** 2))),
        "mean_bias_uncalibrated": float(np.mean(naive - y)),
        "bland_altman": {
            "mean_diff": float(np.mean(pred - y)),
            "loa_low": float(np.mean(pred - y) - 1.96 * np.std(pred - y, ddof=1)),
            "loa_high": float(np.mean(pred - y) + 1.96 * np.std(pred - y, ddof=1)),
        },
        "isotonic_mae": float(np.mean(np.abs(iso.predict(x) - y))),
        "observed_g_range": [float(np.min(y)), float(np.max(y))],
        "ecbss_range": [float(np.min(df["ecbss"])), float(np.max(df["ecbss"]))],
        "total_k": int(df["k"].sum()),
        "total_studies": int(df["n_studies"].sum()),
    }


def cross_validate(df: pd.DataFrame, seed: int = 42) -> dict:
    x = df["ecbss"].values / 1000.0
    y = df["g_obs"].values
    w = 1.0 / np.maximum(df["var_obs"].values, 1e-6)

    def _fold_errors(splits):
        errs, sq = [], []
        for tr, te in splits:
            if len(tr) < 3:
                continue
            f = sm.WLS(y[tr], sm.add_constant(x[tr]), weights=w[tr]).fit()
            p = f.params[0] + f.params[1] * x[te]
            errs += list(np.abs(p - y[te]))
            sq += list((p - y[te]) ** 2)
        return (float(np.mean(errs)), float(math.sqrt(np.mean(sq)))) if errs else (np.nan, np.nan)

    kf = KFold(n_splits=min(5, len(df)), shuffle=True, random_state=seed)
    mae_k, rmse_k = _fold_errors(list(kf.split(x)))

    lofo = []
    if "family_label" in df.columns:
        for fam in df["family_label"].unique():
            te = np.where(df["family_label"].values == fam)[0]
            tr = np.where(df["family_label"].values != fam)[0]
            lofo.append((tr, te))
    mae_l, rmse_l = _fold_errors(lofo) if lofo else (np.nan, np.nan)
    return {"kfold_mae": mae_k, "kfold_rmse": rmse_k,
            "leave_one_family_out_mae": mae_l, "leave_one_family_out_rmse": rmse_l}


def main() -> None:
    agg = pd.read_csv(lib.OUT / "06_effects_aggregated.csv")
    ecbss = pd.read_csv(ANALYSIS / "ecbss_direct.csv", index_col="emotion")
    clusters = pd.read_csv(ANALYSIS / "emotion_cluster_labels.csv", index_col=0).iloc[:, 0]

    sets = build_criterion_sets(agg, ecbss, clusters)
    for name, d in sets.items():
        d.to_csv(lib.OUT / f"08_criterion_{name}.csv", index=False)
        print(f"  criterion set '{name}': {len(d)} cells")

    results = {"min_k_block": MIN_K_BLOCK, "min_k_coarse": MIN_K_COARSE}
    for name, d in sets.items():
        if len(d) < 5:
            results[name] = {"n_cells": int(len(d)), "note": "too few cells for calibration"}
            continue
        cal = fit_calibration(d)
        cal.update(cross_validate(d))
        results[name] = cal

    # Primary calibration level, fixed by a stated rule rather than by which
    # level happens to look best: among levels with at least eight criterion
    # cells, take the one with the lowest leave-one-family-out error.
    eligible = {k: v for k, v in results.items()
                if isinstance(v, dict) and v.get("n_cells", 0) >= 8
                and np.isfinite(v.get("leave_one_family_out_mae", np.nan))}
    primary_level = min(eligible, key=lambda k: eligible[k]["leave_one_family_out_mae"])
    primary = results[primary_level]
    results["primary_level_selection"] = {
        "rule": "lowest leave-one-family-out MAE among criterion levels with >= 8 cells",
        "candidates": {k: round(v["leave_one_family_out_mae"], 4) for k, v in eligible.items()},
        "selected": primary_level,
    }
    a = primary["intercept"]
    b = primary["slope_d_per_1000_ecbss"]

    cal_matrix = a + b * (ecbss / 1000.0)
    cal_matrix.to_csv(lib.OUT / "08_ecbss_calibrated_d.csv")

    cl_cal = cal_matrix.groupby(clusters.reindex(cal_matrix.index)).mean()
    cl_cal.index = [CLUSTER_NAMES.get(int(i), str(i)) for i in cl_cal.index]
    cl_cal.to_csv(lib.OUT / "08_cluster_calibrated_d.csv")

    # Translate the confirmatory mixed-effects coefficients into d units.
    reg = json.loads((ANALYSIS / "regression_results.json").read_text())
    betas = reg["overall"]["params"]
    ses = reg["overall"]["bse"]
    beta_d = {
        k: {"beta_ecbss": float(betas[k]), "beta_d": float(betas[k]) * b / 1000.0,
            "se_d": float(ses.get(k, np.nan)) * abs(b) / 1000.0}
        for k in ["Intercept", "V", "A", "C", "U", "S"] if k in betas
    }

    results["calibration_applied"] = {
        "level": primary_level,
        "intercept": a,
        "slope_d_per_1000_ecbss": b,
        "interpretation": (
            f"a 1000-point ECBSS increment corresponds to {b:.3f} standardised mean-difference "
            f"units; the neutral rubric anchor (ECBSS = 0) maps to g = {a:.3f}"
        ),
        "slope_significant": bool(primary["slope_p"] < 0.05),
        "moment_matching_alternative": {
            "intercept": primary["moment_matching_intercept"],
            "slope_d_per_1000_ecbss": primary["moment_matching_slope"],
            "anchors": {f"ECBSS={v}": round(primary["moment_matching_intercept"]
                                            + primary["moment_matching_slope"] * v / 1000.0, 3)
                        for v in [-1000, -500, 0, 500, 1000]},
        },
        "anchors": {f"ECBSS={v}": round(a + b * v / 1000.0, 3) for v in [-1000, -500, -250, 0, 250, 500, 750, 1000]},
        "calibrated_matrix_describe": {
            k: float(v) for k, v in cal_matrix.stack().describe().items()
        },
        "mixed_effects_in_d_units": beta_d,
    }
    # Aggregate-level agreement: what the elicited matrix does and does not
    # reproduce about the empirical evidence base as a whole.
    raw = pd.read_csv(lib.OUT / "06_effects_harmonised.csv")
    meta = json.loads((lib.OUT / "07_meta_results.json").read_text())
    fam_set = sets["family"]
    llm_pct_amp = float((ecbss.stack() > 0).mean() * 100)
    emp_pct_amp = float((raw["g_winsorised"] > 0).mean() * 100)
    rho_fam, p_fam = stats.spearmanr(fam_set["ecbss"], fam_set["g_obs"]) if len(fam_set) > 2 else (np.nan, np.nan)
    results["aggregate_agreement"] = {
        "pct_amplifying_llm": llm_pct_amp,
        "pct_amplifying_empirical": emp_pct_amp,
        "pct_amplifying_absolute_difference": abs(llm_pct_amp - emp_pct_amp),
        "empirical_pooled_g": meta["overall"]["estimate"],
        "empirical_pooled_abs_g": meta["overall_absolute_magnitude"]["estimate"],
        "calibrated_matrix_mean_g": float(cal_matrix.stack().mean()),
        "family_rank_spearman": float(rho_fam),
        "family_rank_p": float(p_fam),
        "n_families": int(len(fam_set)),
        "families_with_sign_disagreement": [
            r["family_label"] for _, r in fam_set.iterrows()
            if np.sign(r["ecbss"]) != np.sign(r["g_obs"])
        ],
        "verdict": (
            "The elicited matrix reproduces the aggregate amplification rate and the "
            "overall magnitude of the empirical literature, but its cell-level ordering "
            "shows no criterion validity: the calibration slope is not significant, sign "
            "agreement does not exceed the majority-class base rate, and calibrated error "
            "matches a constant-predictor baseline."
        ),
    }
    lib.save_json(results, "08_calibration_results.json")
    print(json.dumps({k: v for k, v in results.items() if k != "calibration_applied"}, indent=2,
                     default=str)[:2600])
    print("\nApplied calibration:", json.dumps(results["calibration_applied"], indent=2, default=str)[:1200])


if __name__ == "__main__":
    main()
