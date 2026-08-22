"""Stage 18.10 - Calibration of the ECBSS scale against the empirical benchmark.

The ECBSS is elicited on an arbitrary -1000/+1000 rubric. This stage estimates
the affine map from that rubric onto the standardised mean-difference metric,
quantifies how well the elicited scores recover the empirical pattern, and writes
a calibrated ECBSS matrix in Hedges' *g* units.

Two prediction tracks are evaluated against the same benchmark.

  Forced-operationalisation
      The prediction for a study is the mean ECBSS of the frozen matrix cell its
      constructs were mapped onto: the emotion block's lexicon terms crossed with
      the bias family. This is the track that governs the published matrix, and
      its accuracy is a joint property of the elicitation and of the
      operationalisation layer that collapses study constructs onto it.

  Resolution-preserved
      The prediction is the ECBSS elicited for that study's own contrast, one
      call per contrast, from a blinded description of the manipulation, the
      comparison condition, the outcome and the design (Stage 18.9). No
      collapsing occurs, so the accuracy is a property of the elicitation alone.

Both tracks are fitted on identical units: one point per independent aggregated
effect, x = elicited score / 1000, y = harmonised Hedges' *g*, weights = inverse
sampling variance. The scale-conversion map that the manuscript applies to the
2,629 matrix cells comes from the forced track, because that is what the matrix
cells are; the resolution-preserved track bounds what the elicitation can do when
the collapse is removed.

Criterion grids for the forced track, in decreasing granularity
  block   : emotion-construct block x bias family
  cluster : emotion cluster x bias family
  family  : bias-family marginals

Validation metrics: Pearson/Spearman/Kendall correlation with permutation
references, ICC(2,1) and ICC(3,1), directional concordance against the
majority-class base rate, ROC-AUC for sign recovery, calibration slope and
intercept, mean absolute and root-mean-square error before and after
calibration, k-fold and leave-one-family-out cross-validated error, and
Bland-Altman limits of agreement.

Usage:  python3 src/meta_analysis/10_calibrate_ecbss.py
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


def build_effect_level(agg: pd.DataFrame, ecbss: pd.DataFrame) -> pd.DataFrame:
    """One row per independent aggregated effect, carrying both track predictions.

    The forced prediction is the frozen matrix cell the study's constructs were
    mapped onto. The resolution-preserved prediction is the mean of the
    per-contrast elicitations that entered the same composite, so the two tracks
    are aggregated identically and differ only in what was asked of the model.
    """
    blocks = lib.load_emotion_lexicon_blocks()
    short = get_family_short_labels()
    lab2key = {v: k for k, v in short.items()}

    rp_path = lib.OUT / "09_resolution_preserved.csv"
    rp_map: dict[tuple, float] = {}
    if rp_path.exists():
        raw = pd.read_csv(lib.OUT / "07_effects_harmonised.csv")
        rp = pd.read_csv(rp_path)
        raw = raw.reset_index(drop=True)
        raw["row_index"] = raw.index
        j = raw.merge(rp[["row_index", "ecbss_rp", "status"]], on="row_index", how="left")
        j = j[j["status"] == "ok"]
        for key, grp in j.groupby(["study_key", "bias_family", "emotion_block"]):
            rp_map[key] = float(grp["ecbss_rp"].mean())

    rows = []
    for _, r in agg.iterrows():
        fam_key = lab2key.get(r["family_label"], r["bias_family"])
        members = [m for m in blocks[r["emotion_block"]]["canonical"] if m in ecbss.index]
        if not members:
            continue
        forced = float(ecbss.loc[members, fam_key].mean())
        key = (r["study_key"], r["bias_family"], r["emotion_block"])
        rows.append({
            "study_key": r["study_key"], "record_id": r["record_id"],
            "first_author": r["first_author"], "year": r["year"],
            "family_key": fam_key, "family_label": r["family_label"],
            "emotion_block": r["emotion_block"], "modal_cluster": r["modal_cluster"],
            "design": r["design"], "quality": r["quality"], "n_analysis": r["n_analysis"],
            "ecbss_forced": forced,
            "ecbss_rp": rp_map.get(key, np.nan),
            "g_obs": float(r["g"]), "var_obs": float(r["var_g"]),
            "se_obs": float(r["se_g"]), "k": 1,
        })
    return pd.DataFrame(rows)


def fit_calibration(df: pd.DataFrame, xcol: str = "ecbss") -> dict:
    d = df[np.isfinite(df[xcol]) & np.isfinite(df["g_obs"])]
    x = d[xcol].values / 1000.0
    y = d["g_obs"].values
    w = 1.0 / np.maximum(d["var_obs"].values, 1e-6)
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
        # when both classes carry at least four criterion units.
        auc = (float(roc_auc_score((y > 0).astype(int), x))
               if min(pos, neg) >= 4 else np.nan)
    except Exception:  # noqa: BLE001
        auc = np.nan

    # Permutation reference distributions: with a few dozen criterion units the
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
    # every criterion unit is positive, so a constant "amplifies" prediction is
    # already highly concordant.
    majority = max(pos, neg) / max(pos + neg, 1)
    binom_vs_base = stats.binomtest(int(sign_match.sum()), len(x), majority, alternative="greater")

    # Constant-predictor baseline: predicting the grand mean for every unit.
    const_mu = float(np.average(y, weights=w))
    mae_const = float(np.mean(np.abs(const_mu - y)))
    rmse_const = float(math.sqrt(np.mean((const_mu - y) ** 2)))

    # Moment-matching (distributional) map: converts the rubric onto the
    # empirical metric by matching mean and spread, without relying on a
    # significant slope.
    mm_b = float(np.std(y, ddof=1) / max(np.std(x, ddof=1), 1e-9))
    mm_a = float(np.mean(y) - mm_b * np.mean(x))
    mm_pred = mm_a + mm_b * x
    naive = x  # ECBSS/1000 read directly as if it were g
    iso = IsotonicRegression(out_of_bounds="clip").fit(x, y, sample_weight=w)
    return {
        "n_cells": int(len(d)),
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
        "ecbss_range": [float(np.min(d[xcol])), float(np.max(d[xcol]))],
        "total_k": int(d["k"].sum()),
        "total_studies": int(d["n_studies"].sum()) if "n_studies" in d else int(d["study_key"].nunique()),
    }


def cross_validate(df: pd.DataFrame, xcol: str = "ecbss", seed: int = 42) -> dict:
    d = df[np.isfinite(df[xcol]) & np.isfinite(df["g_obs"])].reset_index(drop=True)
    x = d[xcol].values / 1000.0
    y = d["g_obs"].values
    w = 1.0 / np.maximum(d["var_obs"].values, 1e-6)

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

    kf = KFold(n_splits=min(5, len(d)), shuffle=True, random_state=seed)
    mae_k, rmse_k = _fold_errors(list(kf.split(x)))

    lofo = []
    if "family_label" in d.columns:
        for fam in d["family_label"].unique():
            te = np.where(d["family_label"].values == fam)[0]
            tr = np.where(d["family_label"].values != fam)[0]
            lofo.append((tr, te))
    mae_l, rmse_l = _fold_errors(lofo) if lofo else (np.nan, np.nan)
    return {"kfold_mae": mae_k, "kfold_rmse": rmse_k,
            "leave_one_family_out_mae": mae_l, "leave_one_family_out_rmse": rmse_l}


def _paired_track_test(eff: pd.DataFrame, res_f: dict, res_r: dict) -> dict:
    """Is the resolution-preserved track more accurate on the same units?"""
    d = eff[np.isfinite(eff["ecbss_forced"]) & np.isfinite(eff["ecbss_rp"])]
    if len(d) < 8:
        return {"n": int(len(d)), "note": "too few paired units"}
    y = d["g_obs"].values
    ef = np.abs(res_f["intercept"] + res_f["slope_d_per_1000_ecbss"] * d["ecbss_forced"].values / 1000.0 - y)
    er = np.abs(res_r["intercept"] + res_r["slope_d_per_1000_ecbss"] * d["ecbss_rp"].values / 1000.0 - y)
    w = stats.wilcoxon(ef, er) if not np.allclose(ef, er) else None
    t = stats.ttest_rel(ef, er)
    rr = stats.pearsonr(d["ecbss_forced"].values, d["ecbss_rp"].values)
    return {
        "n_paired": int(len(d)),
        "mae_forced": float(np.mean(ef)),
        "mae_resolution_preserved": float(np.mean(er)),
        "mae_difference": float(np.mean(ef) - np.mean(er)),
        "wilcoxon_p": float(w.pvalue) if w is not None else np.nan,
        "paired_t": float(t.statistic), "paired_t_p": float(t.pvalue),
        "between_track_r": float(rr[0]), "between_track_p": float(rr[1]),
    }


def main() -> None:
    agg = pd.read_csv(lib.OUT / "07_effects_aggregated.csv")
    ecbss = pd.read_csv(ANALYSIS / "ecbss_direct.csv", index_col="emotion")
    clusters = pd.read_csv(ANALYSIS / "emotion_cluster_labels.csv", index_col=0).iloc[:, 0]

    sets = build_criterion_sets(agg, ecbss, clusters)
    for name, d in sets.items():
        d.to_csv(lib.OUT / f"10_criterion_{name}.csv", index=False)
        print(f"  criterion set '{name}': {len(d)} cells")

    eff = build_effect_level(agg, ecbss)
    eff.to_csv(lib.OUT / "10_criterion_effect.csv", index=False)
    print(f"  effect-level set: {len(eff)} independent effects "
          f"({int(np.isfinite(eff['ecbss_rp']).sum())} with a resolution-preserved elicitation)")

    results = {"min_k_block": MIN_K_BLOCK, "min_k_coarse": MIN_K_COARSE}
    for name, d in sets.items():
        if len(d) < 5:
            results[name] = {"n_cells": int(len(d)), "note": "too few cells for calibration"}
            continue
        cal = fit_calibration(d)
        cal.update(cross_validate(d))
        results[name] = cal

    # Effect-level tracks, fitted on identical units.
    res_f = fit_calibration(eff, "ecbss_forced")
    res_f.update(cross_validate(eff, "ecbss_forced"))
    results["effect_forced"] = res_f
    if np.isfinite(eff["ecbss_rp"]).sum() >= 8:
        res_r = fit_calibration(eff, "ecbss_rp")
        res_r.update(cross_validate(eff, "ecbss_rp"))
        results["effect_resolution_preserved"] = res_r
        results["track_comparison"] = _paired_track_test(eff, res_f, res_r)

    # Primary calibration level, fixed by a stated rule rather than by which
    # level happens to look best: among the forced-operationalisation criterion
    # grids with at least eight cells, take the one with the lowest
    # leave-one-family-out error.
    eligible = {k: v for k, v in results.items()
                if k in ("block", "cluster", "family")
                and isinstance(v, dict) and v.get("n_cells", 0) >= 8
                and np.isfinite(v.get("leave_one_family_out_mae", np.nan))}
    primary_level = min(eligible, key=lambda k: eligible[k]["leave_one_family_out_mae"])
    primary = results[primary_level]
    results["primary_level_selection"] = {
        "rule": ("lowest leave-one-family-out MAE among forced-operationalisation criterion "
                 "levels with >= 8 cells"),
        "candidates": {k: round(v["leave_one_family_out_mae"], 4) for k, v in eligible.items()},
        "selected": primary_level,
    }
    a = primary["intercept"]
    b = primary["slope_d_per_1000_ecbss"]

    cal_matrix = a + b * (ecbss / 1000.0)
    cal_matrix.to_csv(lib.OUT / "10_ecbss_calibrated_d.csv")

    cl_cal = cal_matrix.groupby(clusters.reindex(cal_matrix.index)).mean()
    cl_cal.index = [CLUSTER_NAMES.get(int(i), str(i)) for i in cl_cal.index]
    cl_cal.to_csv(lib.OUT / "10_cluster_calibrated_d.csv")

    # Translate the confirmatory mixed-effects coefficients into g units.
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
        "track": "forced_operationalisation",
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
    raw = pd.read_csv(lib.OUT / "07_effects_harmonised.csv")
    meta = json.loads((lib.OUT / "08_meta_results.json").read_text())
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
    }
    lib.save_json(results, "10_calibration_results.json")
    keys = ["primary_level_selection", "track_comparison", "aggregate_agreement"]
    print(json.dumps({k: results[k] for k in keys if k in results}, indent=2, default=str))
    print("\nApplied calibration:", json.dumps(results["calibration_applied"], indent=2, default=str)[:1000])


if __name__ == "__main__":
    main()
