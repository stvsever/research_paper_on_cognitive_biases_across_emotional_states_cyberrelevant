"""Stage 18.10 - Criterion validity of both elicitation tracks and calibration of the ECBSS scale.

Two prediction tracks are evaluated against the same benchmark, on identical
units (one point per independent aggregated effect, y = harmonised Hedges' g,
weights = inverse criterion variance).

  Forced-operationalisation
      The prediction for a study is the mean ECBSS of the frozen matrix cell its
      constructs were mapped onto: the emotion block's lexicon terms crossed with
      the bias family. This is the track that governs the published matrix, and
      its accuracy is a joint property of the elicitation and of the
      operationalisation layer that collapses study constructs onto it. Its
      predictions live on the rubric, so an affine map onto g is fitted.

  Resolution-preserved
      The prediction is a blinded forecast of the study's own contrast (Stage
      18.9): one call per contrast, in the criterion's own metric (Hedges' g),
      with the coder's sign convention stated. No collapsing and no scale
      conversion stand between the forecast and the criterion, so raw forecast
      error, the calibration slope (ideal 1) and absolute-agreement ICC are all
      interpretable as they stand. Three generation regimes are scored: the
      original rubric administered per contrast, a direct g forecast with
      chain-of-thought suppressed, and a deliberative g forecast (primary).

The scale-conversion map that the manuscript applies to the 2,629 matrix cells
comes from the forced track, because that is what the matrix cells are.

Validation metrics: Pearson/Spearman/Kendall correlation with permutation
references, the disattenuated correlation given the criterion's own reliability,
ICC(2,1) and ICC(3,1) on raw and on calibrated predictions, directional
concordance against the majority-class base rate, sign-recovery AUC from the
forecast and from the stated sign probability, Brier score, 80% interval
coverage, calibration slope and intercept, mean absolute and root-mean-square
error raw and calibrated, k-fold and leave-one-family-out cross-validated
error, two baselines (a constant predictor and a leave-one-out family-mean
predictor), Bland-Altman limits of agreement, design-restricted subsets, paired
track and regime comparisons, and the forecast's own test-retest agreement.

Usage:  python3 src/meta_analysis/10_calibrate_ecbss.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import KFold

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("ma_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)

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

# Forecast regimes of Stage 18.9, in the order they are reported. The primary
# resolution-preserved track is the deliberative forecast.
MODES = ["rubric", "direct", "deliberative"]
PRIMARY_MODE = "deliberative"
TRACK_COLS = {"rubric": "ecbss_rubric", "direct": "g_direct", "deliberative": "g_delib"}
TRACK_SCALE = {"ecbss_forced": 1000.0, "ecbss_rubric": 1000.0, "g_direct": 1.0, "g_delib": 1.0,
               "g_delib_r2": 1.0, "g_delib_mean": 1.0}
N_PERM = 5000


def _criterion_var(pooled: dict, tau2_global: float) -> float:
    """Uncertainty about a cell's TRUE effect.

    A cell estimated from k studies carries both its sampling error and the
    residual between-study heterogeneity; for k = 1 the latter is the whole of
    tau^2. Ignoring it would let a single very large-N study dominate the
    inverse-variance weighting of the calibration fit.
    """
    return float(pooled["se"] ** 2 + tau2_global / max(pooled["k"], 1))


# ── Criterion grids for the forced track ──────────────────────────────────────

def build_criterion_sets(agg: pd.DataFrame, ecbss: pd.DataFrame, clusters: pd.Series) -> dict[str, pd.DataFrame]:
    tau2_global = lib.random_effects(agg["g"], agg["var_g"])["tau2"]
    blocks = lib.load_emotion_lexicon_blocks()
    short = get_family_short_labels()
    lab2key = {v: k for k, v in short.items()}

    def _row(level: str, grp: pd.DataFrame, members: list[str], fam_key: str, fam_label: str, **extra) -> dict:
        pooled = lib.random_effects(grp["g"], grp["var_g"])
        return {
            "level": level, "family_key": fam_key, "family_label": fam_label, **extra,
            "ecbss": float(ecbss.loc[members, fam_key].mean()),
            "ecbss_sd": float(ecbss.loc[members, fam_key].std()),
            "n_lexicon_members": len(members),
            "g_obs": pooled["estimate"], "se_obs": math.sqrt(_criterion_var(pooled, tau2_global)),
            "var_obs": _criterion_var(pooled, tau2_global),
            "k": pooled["k"], "I2": pooled["I2"],
            "n_studies": int(grp["study_key"].nunique()),
        }

    rows_block, rows_cluster, rows_family = [], [], []
    for (blk, fam_label), grp in agg.groupby(["emotion_block", "family_label"]):
        members = [m for m in blocks[blk]["canonical"] if m in ecbss.index]
        if len(grp) < MIN_K_BLOCK or not members:
            continue
        rows_block.append(_row("block", grp, members, lab2key[fam_label], fam_label, emotion_block=blk))
    for (cl, fam_label), grp in agg.groupby(["modal_cluster", "family_label"]):
        members = [m for m in clusters[clusters == int(cl)].index if m in ecbss.index]
        if len(grp) < MIN_K_COARSE or not members:
            continue
        rows_cluster.append(_row("cluster", grp, members, lab2key[fam_label], fam_label,
                                 cluster=int(cl), cluster_name=CLUSTER_NAMES.get(int(cl), str(cl))))
    for fam_label, grp in agg.groupby("family_label"):
        if len(grp) < MIN_K_COARSE:
            continue
        rows_family.append(_row("family", grp, list(ecbss.index), lab2key[fam_label], fam_label))
    return {"block": pd.DataFrame(rows_block), "cluster": pd.DataFrame(rows_cluster),
            "family": pd.DataFrame(rows_family)}


# ── Effect-level units carrying every track ───────────────────────────────────

def _load_forecast(mode: str, run: str) -> pd.DataFrame | None:
    path = lib.OUT / f"09_resolution_preserved_{mode}_{run}.csv"
    if not path.exists():
        return None
    f = pd.read_csv(path)
    return f[f["status"] == "ok"].copy()


def build_effect_level(agg: pd.DataFrame, ecbss: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per independent aggregated effect, carrying all track predictions.

    The forced prediction is the frozen matrix cell the study's constructs were
    mapped onto. Each forecast regime's prediction is the mean of the
    per-contrast forecasts that entered the same composite, so every track is
    aggregated identically and the tracks differ only in what was asked.
    """
    blocks = lib.load_emotion_lexicon_blocks()
    short = get_family_short_labels()
    lab2key = {v: k for k, v in short.items()}
    raw = pd.read_csv(lib.OUT / "07_effects_harmonised.csv").reset_index(drop=True)
    raw["row_index"] = raw.index
    key_cols = ["study_key", "bias_family", "emotion_block"]

    track_maps: dict[str, dict[tuple, dict]] = {}
    available: dict[str, bool] = {}
    for mode in MODES:
        f = _load_forecast(mode, "r1")
        available[mode] = f is not None
        if f is None:
            continue
        val = "ecbss_rp" if mode == "rubric" else "g_hat"
        extra = [] if mode == "rubric" else ["p_positive", "g_low80", "g_high80",
                                             "manipulation_strength", "outcome_directness"]
        j = raw.merge(f[["row_index", val] + extra], on="row_index", how="inner")
        m: dict[tuple, dict] = {}
        for key, grp in j.groupby(key_cols):
            d = {"value": float(grp[val].mean()), "n": int(len(grp))}
            for e in extra:
                d[e] = float(grp[e].mean()) if grp[e].notna().any() else np.nan
            m[key] = d
        track_maps[mode] = m
    retest = _load_forecast(PRIMARY_MODE, "r2")
    retest_map: dict[tuple, float] = {}
    if retest is not None:
        j = raw.merge(retest[["row_index", "g_hat"]], on="row_index", how="inner")
        retest_map = {k: float(g["g_hat"].mean()) for k, g in j.groupby(key_cols)}

    rows = []
    for _, r in agg.iterrows():
        fam_key = lab2key.get(r["family_label"], r["bias_family"])
        members = [m for m in blocks[r["emotion_block"]]["canonical"] if m in ecbss.index]
        if not members:
            continue
        key = (r["study_key"], r["bias_family"], r["emotion_block"])
        row = {
            "study_key": r["study_key"], "record_id": r["record_id"],
            "first_author": r["first_author"], "year": r["year"],
            "family_key": fam_key, "family_label": r["family_label"],
            "emotion_block": r["emotion_block"], "modal_cluster": r["modal_cluster"],
            "design": r["design"], "induction": r["induction"], "quality": r["quality"],
            "cyber_context": r["cyber_context"], "n_analysis": r["n_analysis"],
            "ecbss_forced": float(ecbss.loc[members, fam_key].mean()),
            "g_obs": float(r["g"]), "var_obs": float(r["var_g"]), "se_obs": float(r["se_g"]), "k": 1,
        }
        for mode in MODES:
            col = TRACK_COLS[mode]
            d = track_maps.get(mode, {}).get(key)
            row[col] = d["value"] if d else np.nan
            if mode != "rubric":
                pref = "direct" if mode == "direct" else "delib"
                for e in ["p_positive", "g_low80", "g_high80", "manipulation_strength", "outcome_directness"]:
                    row[f"{e}_{pref}"] = d[e] if d else np.nan
        row["g_delib_r2"] = retest_map.get(key, np.nan)
        rows.append(row)
    return pd.DataFrame(rows), available


# ── Validation of one prediction column against the criterion ─────────────────

def _family_loo_baseline(d: pd.DataFrame, w: np.ndarray) -> tuple[float, float]:
    """Leave-one-out family-mean predictor: what knowing only the family buys."""
    y = d["g_obs"].values
    fam = d["family_label"].values
    pred = np.empty(len(y))
    for i in range(len(y)):
        mask = (fam == fam[i])
        mask[i] = False
        pred[i] = np.average(y[mask], weights=w[mask]) if mask.sum() > 0 else np.average(y, weights=w)
    return float(np.mean(np.abs(pred - y))), float(math.sqrt(np.mean((pred - y) ** 2)))


def fit_calibration(df: pd.DataFrame, xcol: str = "ecbss", scale: float | None = None,
                    p_col: str | None = None, lo_col: str | None = None, hi_col: str | None = None) -> dict:
    scale = TRACK_SCALE.get(xcol, 1000.0) if scale is None else scale
    d = df[np.isfinite(df[xcol]) & np.isfinite(df["g_obs"])].reset_index(drop=True)
    x = d[xcol].values / scale
    y = d["g_obs"].values
    w = 1.0 / np.maximum(d["var_obs"].values, 1e-6)
    X = sm.add_constant(x)
    fit = sm.WLS(y, X, weights=w).fit()
    a, b = float(fit.params[0]), float(fit.params[1])
    pred = a + b * x
    r, p_r = stats.pearsonr(x, y)
    rho, p_rho = stats.spearmanr(x, y)
    tau, tau_p = stats.kendalltau(x, y)
    sign_match = np.sign(x) == np.sign(y)
    pos, neg = int((y > 0).sum()), int((y <= 0).sum())

    def _auc(score):
        try:
            return float(roc_auc_score((y > 0).astype(int), score)) if min(pos, neg) >= 4 else np.nan
        except Exception:  # noqa: BLE001
            return np.nan

    # Permutation reference distributions for r and for sign concordance.
    rng = np.random.default_rng(42)
    perm_r, perm_conc = [], []
    for _ in range(N_PERM):
        xs = rng.permutation(x)
        perm_r.append(abs(np.corrcoef(xs, y)[0, 1]))
        perm_conc.append(float(np.mean(np.sign(xs) == np.sign(y))))
    perm_p_r = float(np.mean(np.asarray(perm_r) >= abs(r)))
    perm_p_conc = float(np.mean(np.asarray(perm_conc) >= float(sign_match.mean())))

    # Sign agreement is judged against the majority-class base rate: most
    # criterion units are positive, so a constant "amplifies" prediction is
    # already highly concordant.
    majority = max(pos, neg) / max(pos + neg, 1)
    binom_vs_base = stats.binomtest(int(sign_match.sum()), len(x), majority, alternative="greater")

    # Baselines. Constant: the weighted grand mean for every unit. Family: the
    # leave-one-out weighted mean of the unit's own family.
    const_mu = float(np.average(y, weights=w))
    mae_const = float(np.mean(np.abs(const_mu - y)))
    rmse_const = float(math.sqrt(np.mean((const_mu - y) ** 2)))
    mae_fam, rmse_fam = _family_loo_baseline(d, w) if "family_label" in d else (np.nan, np.nan)

    # Criterion reliability on these units, and the correlation ceiling it implies.
    var_y = float(np.var(y, ddof=1))
    rel = float(max(0.0, 1.0 - float(np.mean(d["var_obs"].values)) / var_y)) if var_y > 0 else np.nan
    r_max = float(math.sqrt(rel)) if np.isfinite(rel) else np.nan

    mm_b = float(np.std(y, ddof=1) / max(np.std(x, ddof=1), 1e-9))
    mm_a = float(np.mean(y) - mm_b * np.mean(x))
    iso = IsotonicRegression(out_of_bounds="clip").fit(x, y, sample_weight=w)
    raw_err = x - y
    out = {
        "n_cells": int(len(d)),
        "scale": scale,
        "intercept": a,
        "slope_d_per_1000_ecbss": b,            # per unit of x (per 1000 rubric points, or per g)
        "slope_se": float(fit.bse[1]),
        "slope_p": float(fit.pvalues[1]),
        "slope_ci": [float(fit.conf_int()[1, 0]), float(fit.conf_int()[1, 1])],
        "slope_vs_unity_p": float(2 * (1 - stats.t.cdf(abs((b - 1.0) / max(fit.bse[1], 1e-9)), len(x) - 2))),
        "r2_weighted": float(fit.rsquared),
        "pearson_r": float(r), "pearson_p": float(p_r), "pearson_perm_p": perm_p_r,
        "criterion_reliability": rel, "r_ceiling": r_max,
        "pearson_r_disattenuated": float(r / r_max) if np.isfinite(r_max) and r_max > 0 else np.nan,
        "spearman_rho": float(rho), "spearman_p": float(p_rho),
        "kendall_tau": float(tau), "kendall_p": float(tau_p),
        "n_positive_cells": pos, "n_negative_cells": neg,
        "icc": lib.icc_two_way(pred, y),
        "icc_raw": lib.icc_two_way(x, y),
        "directional_concordance": float(sign_match.mean()),
        "directional_perm_p": perm_p_conc,
        "majority_class_baseline": float(majority),
        "directional_p_vs_baseline": float(binom_vs_base.pvalue),
        "roc_auc_sign": _auc(x),
        "constant_predictor_mae": mae_const,
        "constant_predictor_rmse": rmse_const,
        "family_mean_loo_mae": mae_fam,
        "family_mean_loo_rmse": rmse_fam,
        "moment_matching_intercept": mm_a,
        "moment_matching_slope": mm_b,
        "mae_calibrated": float(np.mean(np.abs(pred - y))),
        "rmse_calibrated": float(math.sqrt(np.mean((pred - y) ** 2))),
        "mae_uncalibrated": float(np.mean(np.abs(raw_err))),
        "rmse_uncalibrated": float(math.sqrt(np.mean(raw_err ** 2))),
        "mean_bias_uncalibrated": float(np.mean(raw_err)),
        "bland_altman": {
            "mean_diff": float(np.mean(pred - y)),
            "loa_low": float(np.mean(pred - y) - 1.96 * np.std(pred - y, ddof=1)),
            "loa_high": float(np.mean(pred - y) + 1.96 * np.std(pred - y, ddof=1)),
        },
        "bland_altman_raw": {
            "mean_diff": float(np.mean(raw_err)),
            "loa_low": float(np.mean(raw_err) - 1.96 * np.std(raw_err, ddof=1)),
            "loa_high": float(np.mean(raw_err) + 1.96 * np.std(raw_err, ddof=1)),
        },
        "isotonic_mae": float(np.mean(np.abs(iso.predict(x) - y))),
        "observed_g_range": [float(np.min(y)), float(np.max(y))],
        "prediction_range": [float(np.min(d[xcol])), float(np.max(d[xcol]))],
        "prediction_sd": float(np.std(d[xcol], ddof=1)),
        "n_distinct_predictions": int(pd.Series(d[xcol]).round(3).nunique()),
        "total_k": int(d["k"].sum()),
        "total_studies": int(d["n_studies"].sum()) if "n_studies" in d else int(d["study_key"].nunique()),
    }
    if p_col and p_col in d and d[p_col].notna().sum() >= 10:
        pp = np.clip(d[p_col].values / 100.0, 0.0, 1.0)
        ok = np.isfinite(pp)
        out["sign_probability"] = {
            "n": int(ok.sum()),
            "auc": _auc(pp[ok]) if ok.sum() == len(y) else np.nan,
            "brier": float(brier_score_loss((y[ok] > 0).astype(int), pp[ok])),
            "brier_base_rate": float(np.mean(((y[ok] > 0).astype(float) - np.mean(y[ok] > 0)) ** 2)),
            "mean_p": float(np.mean(pp[ok])),
            "observed_positive_rate": float(np.mean(y[ok] > 0)),
        }
    if lo_col and hi_col and lo_col in d and d[lo_col].notna().sum() >= 10:
        lo, hi = d[lo_col].values, d[hi_col].values
        ok = np.isfinite(lo) & np.isfinite(hi)
        out["interval_80"] = {
            "n": int(ok.sum()),
            "coverage": float(np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok]))),
            "median_width": float(np.median(hi[ok] - lo[ok])),
        }
    return out


def cross_validate(df: pd.DataFrame, xcol: str = "ecbss", seed: int = 42) -> dict:
    scale = TRACK_SCALE.get(xcol, 1000.0)
    d = df[np.isfinite(df[xcol]) & np.isfinite(df["g_obs"])].reset_index(drop=True)
    x = d[xcol].values / scale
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


def _paired_error_test(eff: pd.DataFrame, err_a: np.ndarray, err_b: np.ndarray, label_a: str, label_b: str) -> dict:
    ok = np.isfinite(err_a) & np.isfinite(err_b)
    ea, eb = err_a[ok], err_b[ok]
    if ok.sum() < 8:
        return {"n": int(ok.sum()), "note": "too few paired units"}
    w = stats.wilcoxon(ea, eb) if not np.allclose(ea, eb) else None
    t = stats.ttest_rel(ea, eb)
    return {"n_paired": int(ok.sum()), "a": label_a, "b": label_b,
            "mae_a": float(np.mean(ea)), "mae_b": float(np.mean(eb)),
            "mae_difference_a_minus_b": float(np.mean(ea) - np.mean(eb)),
            "wilcoxon_p": float(w.pvalue) if w is not None else np.nan,
            "paired_t": float(t.statistic), "paired_t_p": float(t.pvalue)}


def _errors(eff: pd.DataFrame, res: dict, xcol: str, calibrated: bool) -> np.ndarray:
    x = eff[xcol].values / TRACK_SCALE.get(xcol, 1000.0)
    pred = (res["intercept"] + res["slope_d_per_1000_ecbss"] * x) if calibrated else x
    return np.abs(pred - eff["g_obs"].values)


def main() -> None:
    agg = pd.read_csv(lib.OUT / "07_effects_aggregated.csv")
    ecbss = pd.read_csv(ANALYSIS / "ecbss_direct.csv", index_col="emotion")
    clusters = pd.read_csv(ANALYSIS / "emotion_cluster_labels.csv", index_col=0).iloc[:, 0]

    sets = build_criterion_sets(agg, ecbss, clusters)
    for name, d in sets.items():
        d.to_csv(lib.OUT / f"10_criterion_{name}.csv", index=False)
        print(f"  criterion set '{name}': {len(d)} cells")

    eff, available = build_effect_level(agg, ecbss)
    eff.to_csv(lib.OUT / "10_criterion_effect.csv", index=False)
    print(f"  effect-level set: {len(eff)} independent effects; forecast regimes available: "
          f"{[m for m, ok in available.items() if ok]}")

    results: dict = {"min_k_block": MIN_K_BLOCK, "min_k_coarse": MIN_K_COARSE,
                     "primary_forecast_mode": PRIMARY_MODE, "n_permutations": N_PERM}
    for name, d in sets.items():
        if len(d) < 5:
            results[name] = {"n_cells": int(len(d)), "note": "too few cells for calibration"}
            continue
        cal = fit_calibration(d)
        cal.update(cross_validate(d))
        results[name] = cal

    # ── Effect-level tracks, fitted on identical units ───────────────────────
    res_f = fit_calibration(eff, "ecbss_forced")
    res_f.update(cross_validate(eff, "ecbss_forced"))
    results["effect_forced"] = res_f
    track_res: dict[str, dict] = {}
    for mode in MODES:
        col = TRACK_COLS[mode]
        if col not in eff or np.isfinite(eff[col]).sum() < 8:
            continue
        pref = {"direct": "direct", "deliberative": "delib"}.get(mode)
        kw = {}
        if pref:
            kw = dict(p_col=f"p_positive_{pref}", lo_col=f"g_low80_{pref}", hi_col=f"g_high80_{pref}")
        res = fit_calibration(eff, col, **kw)
        res.update(cross_validate(eff, col))
        results[f"effect_rp_{mode}"] = res
        track_res[mode] = res
    if PRIMARY_MODE in track_res:
        results["effect_resolution_preserved"] = track_res[PRIMARY_MODE]
    primary_col = TRACK_COLS[PRIMARY_MODE]

    # ── Track comparison on shared units ─────────────────────────────────────
    if PRIMARY_MODE in track_res:
        rp = track_res[PRIMARY_MODE]
        e_forced_cal = _errors(eff, res_f, "ecbss_forced", calibrated=True)
        e_rp_raw = _errors(eff, rp, primary_col, calibrated=False)
        e_rp_cal = _errors(eff, rp, primary_col, calibrated=True)
        ok = np.isfinite(eff["ecbss_forced"].values) & np.isfinite(eff[primary_col].values)
        rr = stats.pearsonr(eff.loc[ok, "ecbss_forced"], eff.loc[ok, primary_col])
        results["track_comparison"] = {
            "forced_calibrated_vs_rp_raw": _paired_error_test(
                eff, e_forced_cal, e_rp_raw, "forced (calibrated)", "resolution-preserved (raw forecast)"),
            "forced_calibrated_vs_rp_calibrated": _paired_error_test(
                eff, e_forced_cal, e_rp_cal, "forced (calibrated)", "resolution-preserved (calibrated)"),
            "between_track_r": float(rr[0]), "between_track_p": float(rr[1]),
            "n_paired": int(ok.sum()),
        }

    # ── Regime comparison: what resolution, metric and deliberation each buy ──
    if len(track_res) >= 2:
        comp = {}
        order = [m for m in MODES if m in track_res]
        for i in range(len(order)):
            for j in range(i + 1, len(order)):
                ma, mb = order[i], order[j]
                ca, cb = TRACK_COLS[ma], TRACK_COLS[mb]
                ea = _errors(eff, track_res[ma], ca, calibrated=True)
                eb = _errors(eff, track_res[mb], cb, calibrated=True)
                comp[f"{ma}_vs_{mb}"] = _paired_error_test(eff, ea, eb, f"{ma} (calibrated)", f"{mb} (calibrated)")
                ok = np.isfinite(eff[ca].values) & np.isfinite(eff[cb].values)
                comp[f"{ma}_vs_{mb}"]["between_regime_r"] = float(
                    stats.pearsonr(eff.loc[ok, ca], eff.loc[ok, cb])[0]) if ok.sum() > 3 else np.nan
        comp["summary"] = {m: {"pearson_r": track_res[m]["pearson_r"],
                               "pearson_perm_p": track_res[m]["pearson_perm_p"],
                               "slope": track_res[m]["slope_d_per_1000_ecbss"],
                               "slope_p": track_res[m]["slope_p"],
                               "mae_raw": track_res[m]["mae_uncalibrated"],
                               "mae_calibrated": track_res[m]["mae_calibrated"],
                               "leave_one_family_out_mae": track_res[m]["leave_one_family_out_mae"],
                               "icc21_raw": track_res[m]["icc_raw"]["icc21"],
                               "n_distinct_predictions": track_res[m]["n_distinct_predictions"]}
                           for m in order}
        results["regime_comparison"] = comp

    # ── Design-restricted subsets for the primary forecast ───────────────────
    if PRIMARY_MODE in track_res:
        subsets = {
            "all": np.ones(len(eff), bool),
            "experimental_induction": (eff["design"].isin(["between", "within"]) & (eff["induction"] != "measured")).values,
            "measured_or_correlational": (~(eff["design"].isin(["between", "within"]) & (eff["induction"] != "measured"))).values,
            "high_directness": (eff["quality"] == "high").values,
            "cyber_context": (eff["cyber_context"].astype(str).str.lower() == "yes").values,
        }
        sub_res = {}
        for name, mask in subsets.items():
            d = eff[mask & np.isfinite(eff[primary_col].values)]
            if len(d) < 12:
                sub_res[name] = {"n": int(len(d)), "note": "too few units"}
                continue
            r = fit_calibration(d, primary_col, p_col="p_positive_delib",
                                lo_col="g_low80_delib", hi_col="g_high80_delib")
            rf = fit_calibration(d, "ecbss_forced")
            sub_res[name] = {
                "n": int(len(d)),
                "rp_pearson_r": r["pearson_r"], "rp_pearson_perm_p": r["pearson_perm_p"],
                "rp_spearman_rho": r["spearman_rho"],
                "rp_slope": r["slope_d_per_1000_ecbss"], "rp_slope_p": r["slope_p"],
                "rp_icc21_raw": r["icc_raw"]["icc21"],
                "rp_mae_raw": r["mae_uncalibrated"], "rp_mae_calibrated": r["mae_calibrated"],
                "constant_predictor_mae": r["constant_predictor_mae"],
                "family_mean_loo_mae": r["family_mean_loo_mae"],
                "rp_sign_auc": r["roc_auc_sign"],
                "rp_interval_coverage": r.get("interval_80", {}).get("coverage", np.nan),
                "forced_pearson_r": rf["pearson_r"], "forced_pearson_perm_p": rf["pearson_perm_p"],
                "forced_slope": rf["slope_d_per_1000_ecbss"], "forced_slope_p": rf["slope_p"],
                "forced_mae_calibrated": rf["mae_calibrated"],
            }
        results["subsets"] = sub_res

    # ── Forecast test-retest (primary regime, two administrations) ───────────
    if "g_delib_r2" in eff and np.isfinite(eff["g_delib_r2"]).sum() >= 10:
        d = eff[np.isfinite(eff[primary_col]) & np.isfinite(eff["g_delib_r2"])]
        x1, x2 = d[primary_col].values, d["g_delib_r2"].values
        diff = x2 - x1
        icc = lib.icc_two_way(x1, x2)
        nz = (x1 != 0) | (x2 != 0)
        r2_res = fit_calibration(d, "g_delib_r2")
        results["forecast_retest"] = {
            "n": int(len(d)),
            "pearson_r": float(stats.pearsonr(x1, x2)[0]),
            "spearman_rho": float(stats.spearmanr(x1, x2)[0]),
            "icc21": icc["icc21"], "icc31": icc["icc31"],
            "mean_abs_diff": float(np.mean(np.abs(diff))),
            "median_abs_diff": float(np.median(np.abs(diff))),
            "mean_diff": float(np.mean(diff)),
            "sd_diff": float(np.std(diff, ddof=1)),
            "sign_concordance": float(np.mean(np.sign(x1[nz]) == np.sign(x2[nz]))),
            "pct_within_0.10": float(np.mean(np.abs(diff) <= 0.10) * 100),
            "pct_within_0.20": float(np.mean(np.abs(diff) <= 0.20) * 100),
            "r2_administration_validity": {"pearson_r": r2_res["pearson_r"],
                                           "pearson_perm_p": r2_res["pearson_perm_p"],
                                           "slope": r2_res["slope_d_per_1000_ecbss"],
                                           "mae_raw": r2_res["mae_uncalibrated"]},
            "pooled_two_administration_validity": fit_calibration(
                d.assign(g_delib_mean=(x1 + x2) / 2), "g_delib_mean")["pearson_r"],
        }

    # ── Primary calibration level for the published matrix ───────────────────
    # Fixed by a stated rule rather than by which level happens to look best:
    # among the forced-operationalisation criterion grids with at least eight
    # cells, take the one with the lowest leave-one-family-out error.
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
        },
        "anchors": {f"ECBSS={v}": round(a + b * v / 1000.0, 3) for v in [-1000, -500, -250, 0, 250, 500, 750, 1000]},
        "calibrated_matrix_describe": {k: float(v) for k, v in cal_matrix.stack().describe().items()},
        "mixed_effects_in_d_units": beta_d,
    }

    # ── Aggregate-level agreement ────────────────────────────────────────────
    raw = pd.read_csv(lib.OUT / "07_effects_harmonised.csv")
    meta = json.loads((lib.OUT / "08_meta_results.json").read_text())
    fam_set = sets["family"]
    llm_pct_amp = float((ecbss.stack() > 0).mean() * 100)
    emp_pct_amp = float((raw["g_winsorised"] > 0).mean() * 100)
    rho_fam, p_fam = stats.spearmanr(fam_set["ecbss"], fam_set["g_obs"]) if len(fam_set) > 2 else (np.nan, np.nan)
    agg_agree = {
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
            r["family_label"] for _, r in fam_set.iterrows() if np.sign(r["ecbss"]) != np.sign(r["g_obs"])
        ],
    }
    if PRIMARY_MODE in track_res:
        fam_rp = eff.groupby("family_label")[primary_col].mean()
        fam_obs = fam_set.set_index("family_label")["g_obs"]
        common = fam_rp.index.intersection(fam_obs.index)
        rho_rp, p_rp = stats.spearmanr(fam_rp.loc[common], fam_obs.loc[common])
        agg_agree.update({
            "pct_positive_rp": float((eff[primary_col] > 0).mean() * 100),
            "rp_mean_forecast_g": float(eff[primary_col].mean()),
            "family_rank_spearman_rp": float(rho_rp), "family_rank_p_rp": float(p_rp),
            "family_forecast_means": {k: float(v) for k, v in fam_rp.loc[common].items()},
        })
    results["aggregate_agreement"] = agg_agree

    lib.save_json(results, "10_calibration_results.json")
    keys = ["primary_level_selection", "track_comparison", "regime_comparison", "subsets",
            "forecast_retest", "aggregate_agreement"]
    print(json.dumps({k: results[k] for k in keys if k in results}, indent=2, default=str)[:6000])
    print("\nApplied calibration:", json.dumps(results["calibration_applied"]["anchors"]))
    if PRIMARY_MODE in track_res:
        rp = track_res[PRIMARY_MODE]
        print(f"\nPrimary forecast track: r = {rp['pearson_r']:.3f} (perm p = {rp['pearson_perm_p']:.4f}), "
              f"slope = {rp['slope_d_per_1000_ecbss']:.2f} (p = {rp['slope_p']:.2g}), "
              f"ICC(2,1) raw = {rp['icc_raw']['icc21']:.3f}, MAE raw = {rp['mae_uncalibrated']:.3f} "
              f"vs constant {rp['constant_predictor_mae']:.3f} vs family-LOO {rp['family_mean_loo_mae']:.3f}")


if __name__ == "__main__":
    main()
