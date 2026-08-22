"""Stage 18.10 - Criterion validity of both elicitation tracks and calibration of the ECBSS scale.

Two prediction tracks are evaluated against the same benchmark, on identical
units (one point per independent aggregated effect, y = harmonised Hedges' g,
weights = inverse criterion variance).

  Forcibly-operationalised
      The prediction for a study is the mean ECBSS of the frozen matrix cell its
      constructs were mapped onto: the emotion block's lexicon terms crossed with
      the bias family. This is the track that governs the published matrix, and
      its accuracy is a joint property of the elicitation and of the
      operationalisation layer that collapses study constructs onto it. Its
      predictions live on the rubric, so an affine map onto g is fitted. At every
      criterion level the elicited value is standardised to the emotion mix the
      criterion cell was actually estimated from, so that the two sides of the
      comparison are marginals over the same population of emotional states.

  Resolution-preserved
      The prediction is a blinded forecast of the study's own contrast (Stage
      18.9): one call per contrast, in the criterion's own metric (Hedges' g),
      with the coder's sign convention stated. No collapsing and no scale
      conversion stand between the forecast and the criterion, so raw forecast
      error, the calibration slope (ideal 1) and absolute-agreement ICC are all
      interpretable as they stand. Three generation regimes are scored: the
      original rubric administered per contrast, a direct g forecast with
      chain-of-thought suppressed, and a deliberative g forecast. The primary
      prediction is the mean of three independent deliberative administrations,
      which is a composite rating in the ordinary psychometric sense; each single
      administration is reported alongside it.

The scale-conversion map that the manuscript applies to the 2,629 matrix cells
comes from the forcibly-operationalised track, because that is what the matrix
cells are.

All fits are weighted by 1 / (v_i + tau^2), the random-effects meta-regression
weight. Weighting by 1 / v_i alone would let the handful of very large-sample
effects carry most of the weight, which is the wrong inference when between-study
heterogeneity is the dominant variance component.

Validation metrics: Pearson/Spearman/Kendall correlation with permutation
references and bootstrap intervals, Lin's concordance correlation coefficient, the disattenuated correlation given the criterion's own reliability,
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
# The primary resolution-preserved prediction is the mean of these independent
# administrations of the deliberative regime; each is also scored on its own.
DELIB_RUNS = ["r1", "r2", "r3"]
TRACK_COLS = {"rubric": "ecbss_rubric", "direct": "g_direct", "deliberative": "g_delib"}
TRACK_SCALE = {"ecbss_forced": 1000.0, "ecbss_rubric": 1000.0, "g_direct": 1.0, "g_delib": 1.0,
               "g_delib_r2": 1.0, "g_delib_r3": 1.0, "g_delib_mean": 1.0}
N_PERM = 5000
N_BOOT = 2000


def _criterion_var(pooled: dict, tau2_global: float) -> float:
    """Uncertainty about a cell's TRUE effect.

    A cell estimated from k studies carries both its sampling error and the
    residual between-study heterogeneity; for k = 1 the latter is the whole of
    tau^2. Ignoring it would let a single very large-N study dominate the
    inverse-variance weighting of the calibration fit.
    """
    return float(pooled["se"] ** 2 + tau2_global / max(pooled["k"], 1))


# ── Criterion grids for the forcibly-operationalised track ───────────────────

def build_criterion_sets(agg: pd.DataFrame, ecbss: pd.DataFrame, clusters: pd.Series) -> dict[str, pd.DataFrame]:
    tau2_global = lib.random_effects(agg["g"], agg["var_g"])["tau2"]
    blocks = lib.load_emotion_lexicon_blocks()
    short = get_family_short_labels()
    lab2key = {v: k for k, v in short.items()}

    def _standardised(grp: pd.DataFrame, members: list[str], fam_key: str) -> float:
        """Elicited marginal at the same resolution, and under the same weights,
        as the criterion cell it is compared with.

        A criterion cell is a random-effects weighted mean over whatever emotional
        states the literature happens to have studied. Reading the matrix over its
        full 239-term lexicon, or over the unweighted membership of the matching
        unit, would put a differently composed marginal on the other side of the
        comparison. So each contributing emotion block is given exactly the weight
        its studies carry in the pooled estimate, and only lexicon terms inside the
        matching unit contribute:

            block x family    one block; the block's own lexicon mean
            cluster x family  the blocks studied in that cluster, RE-weighted
            family marginal   every block studied in that family, RE-weighted

        Below the emotion block the instrument has no finer resolution, so that is
        where matching stops; the residual mismatch is stated in the manuscript.
        """
        allowed = set(members)
        pooled = lib.random_effects(grp["g"], grp["var_g"])
        w = 1.0 / (grp["var_g"].values + pooled["tau2"])
        num, den = 0.0, 0.0
        for blk, wt in pd.Series(w, index=grp["emotion_block"].values).groupby(level=0).sum().items():
            terms = [m for m in blocks.get(blk, {}).get("canonical", []) if m in allowed]
            if not terms:
                continue
            num += wt * float(ecbss.loc[terms, fam_key].mean())
            den += wt
        if den <= 0:
            return float(ecbss.loc[members, fam_key].mean())
        return num / den

    def _row(level: str, grp: pd.DataFrame, members: list[str], fam_key: str, fam_label: str, **extra) -> dict:
        pooled = lib.random_effects(grp["g"], grp["var_g"])
        return {
            "level": level, "family_key": fam_key, "family_label": fam_label, **extra,
            "ecbss": _standardised(grp, members, fam_key),
            "ecbss_unstandardised": float(ecbss.loc[members, fam_key].mean()),
            "ecbss_sd": float(ecbss.loc[members, fam_key].std()),
            "n_lexicon_members": len(members),
            "g_obs": pooled["estimate"], "se_obs": math.sqrt(_criterion_var(pooled, tau2_global)),
            "var_obs": _criterion_var(pooled, tau2_global), "tau2_level": 0.0,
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
    # Further administrations of the primary regime: each scored on its own and
    # averaged into the composite that is the primary prediction. The sign
    # probability and the interval bounds are averaged over the same
    # administrations, so every composite quantity comes from the same set.
    admin_maps: dict[str, dict[tuple, float]] = {}
    admin_extra: dict[str, dict[tuple, dict]] = {}
    extra_cols = ["p_positive", "g_low80", "g_high80", "manipulation_strength", "outcome_directness"]
    for run in DELIB_RUNS[1:]:
        f = _load_forecast(PRIMARY_MODE, run)
        if f is None:
            continue
        cols = ["row_index", "g_hat"] + [c for c in extra_cols if c in f.columns]
        j = raw.merge(f[cols], on="row_index", how="inner")
        admin_maps[run] = {k: float(g["g_hat"].mean()) for k, g in j.groupby(key_cols)}
        admin_extra[run] = {
            k: {c: (float(g[c].mean()) if c in g and g[c].notna().any() else np.nan) for c in extra_cols}
            for k, g in j.groupby(key_cols)}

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
        for run, m in admin_maps.items():
            row[f"g_delib_{run}"] = m.get(key, np.nan)
        admins = [row.get("g_delib")] + [row.get(f"g_delib_{r}") for r in admin_maps]
        admins = [a for a in admins if a is not None and np.isfinite(a)]
        row["g_delib_mean"] = float(np.mean(admins)) if admins else np.nan
        row["n_administrations"] = len(admins)
        for e in extra_cols:
            vals = [row.get(f"{e}_delib")] + [admin_extra[r].get(key, {}).get(e) for r in admin_extra]
            vals = [v for v in vals if v is not None and np.isfinite(v)]
            row[f"{e}_delib"] = float(np.mean(vals)) if vals else np.nan
        rows.append(row)
    return pd.DataFrame(rows), available


# ── Validation of one prediction column against the criterion ─────────────────

def lins_ccc(x: np.ndarray, y: np.ndarray) -> float:
    """Lin's concordance correlation: agreement about the identity line.

    Unlike Pearson's r it is not invariant to a shift or a rescaling of the
    prediction, so it answers whether the predicted value IS the observed value
    rather than whether the two are linearly related.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    sxy = float(np.mean((x - x.mean()) * (y - y.mean())))
    den = float(np.var(x) + np.var(y) + (x.mean() - y.mean()) ** 2)
    return float(2 * sxy / den) if den > 0 else np.nan


def _boot_rank(x: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT, seed: int = 7) -> list[float]:
    """Percentile interval for Spearman's rho, the rank-stability statistic."""
    rng = np.random.default_rng(seed)
    n = len(x)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(x[idx])) < 3 or len(np.unique(y[idx])) < 3:
            continue
        vals.append(float(stats.spearmanr(x[idx], y[idx])[0]))
    if not vals:
        return [np.nan, np.nan]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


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
    # Random-effects meta-regression weights. The criterion grids already carry
    # tau^2/k inside var_obs; the effect-level set carries sampling variance only
    # and has tau^2 added through tau2_level.
    tau2 = float(d["tau2_level"].iloc[0]) if "tau2_level" in d and len(d) else 0.0
    w = 1.0 / np.maximum(d["var_obs"].values + tau2, 1e-6)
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
        "spearman_ci": _boot_rank(x, y),
        "kendall_tau": float(tau), "kendall_p": float(tau_p),
        "lins_ccc": lins_ccc(x, y),
        "lins_ccc_calibrated": lins_ccc(pred, y),
        "tau2_weight": tau2,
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
    tau2 = float(d["tau2_level"].iloc[0]) if "tau2_level" in d and len(d) else 0.0
    w = 1.0 / np.maximum(d["var_obs"].values + tau2, 1e-6)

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
    resolution_match: dict[str, dict] = {}
    for name, d in sets.items():
        d.to_csv(lib.OUT / f"10_criterion_{name}.csv", index=False)
        print(f"  criterion set '{name}': {len(d)} cells")
        if len(d) >= 5 and "ecbss_unstandardised" in d:
            # What the resolution matching costs or buys at this level: the
            # unstandardised marginal is the matrix read over the whole matching
            # unit, the standardised one over the emotion mix actually studied.
            fit_u = fit_calibration(d.assign(ecbss=d["ecbss_unstandardised"]))
            fit_s = fit_calibration(d)
            resolution_match[name] = {
                "n_cells": int(len(d)),
                "mean_lexicon_members": float(d["n_lexicon_members"].mean()),
                "r_between_the_two_readings": float(np.corrcoef(d["ecbss"], d["ecbss_unstandardised"])[0, 1])
                if len(d) > 2 else np.nan,
                "unstandardised": {"pearson_r": fit_u["pearson_r"], "spearman_rho": fit_u["spearman_rho"],
                                   "slope": fit_u["slope_d_per_1000_ecbss"], "slope_p": fit_u["slope_p"],
                                   "lins_ccc": fit_u["lins_ccc"]},
                "standardised": {"pearson_r": fit_s["pearson_r"], "spearman_rho": fit_s["spearman_rho"],
                                 "slope": fit_s["slope_d_per_1000_ecbss"], "slope_p": fit_s["slope_p"],
                                 "lins_ccc": fit_s["lins_ccc"]},
            }

    eff, available = build_effect_level(agg, ecbss)
    # Effect-level units carry sampling variance only; the random-effects
    # meta-regression weight needs the residual between-study variance as well.
    eff["tau2_level"] = float(lib.random_effects(agg["g"], agg["var_g"])["tau2"])
    eff.to_csv(lib.OUT / "10_criterion_effect.csv", index=False)
    print(f"  effect-level set: {len(eff)} independent effects; forecast regimes available: "
          f"{[m for m, ok in available.items() if ok]}")

    results: dict = {"min_k_block": MIN_K_BLOCK, "min_k_coarse": MIN_K_COARSE,
                     "primary_forecast_mode": PRIMARY_MODE, "n_permutations": N_PERM,
                     "resolution_matching": resolution_match}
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

    # The primary resolution-preserved prediction is the composite of the
    # independent deliberative administrations; a composite of k ratings is more
    # reliable than any one of them by the Spearman-Brown relation, so the single
    # administrations are reported beside it rather than replaced by it.
    n_admin = int(eff["n_administrations"].max()) if "n_administrations" in eff else 1
    if n_admin > 1 and np.isfinite(eff["g_delib_mean"]).sum() >= 8:
        primary_col = "g_delib_mean"
        res_c = fit_calibration(eff, primary_col, p_col="p_positive_delib",
                                lo_col="g_low80_delib", hi_col="g_high80_delib")
        res_c.update(cross_validate(eff, primary_col))
        res_c["n_administrations"] = n_admin
        results["effect_rp_composite"] = res_c
        track_res["composite"] = res_c
        results["effect_resolution_preserved"] = res_c
    else:
        primary_col = TRACK_COLS[PRIMARY_MODE]
        if PRIMARY_MODE in track_res:
            results["effect_resolution_preserved"] = track_res[PRIMARY_MODE]
    results["primary_resolution_preserved_column"] = primary_col

    # ── Track comparison on shared units ─────────────────────────────────────
    primary_key = "composite" if "composite" in track_res else PRIMARY_MODE
    if primary_key in track_res:
        rp = track_res[primary_key]
        e_forced_cal = _errors(eff, res_f, "ecbss_forced", calibrated=True)
        e_rp_raw = _errors(eff, rp, primary_col, calibrated=False)
        e_rp_cal = _errors(eff, rp, primary_col, calibrated=True)
        ok = np.isfinite(eff["ecbss_forced"].values) & np.isfinite(eff[primary_col].values)
        rr = stats.pearsonr(eff.loc[ok, "ecbss_forced"], eff.loc[ok, primary_col])
        results["track_comparison"] = {
            "forced_calibrated_vs_rp_raw": _paired_error_test(
                eff, e_forced_cal, e_rp_raw, "forcibly-operationalised (calibrated)",
                "resolution-preserved (raw forecast)"),
            "forced_calibrated_vs_rp_calibrated": _paired_error_test(
                eff, e_forced_cal, e_rp_cal, "forcibly-operationalised (calibrated)",
                "resolution-preserved (calibrated)"),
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
    if primary_key in track_res:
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

    # ── Forecast agreement across the independent administrations ────────────
    if "g_delib_r2" in eff and np.isfinite(eff["g_delib_r2"]).sum() >= 10:
        d = eff[np.isfinite(eff["g_delib"]) & np.isfinite(eff["g_delib_r2"])]
        x1, x2 = d["g_delib"].values, d["g_delib_r2"].values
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
            "single_administration_validity": {
                run: fit_calibration(eff, col)["pearson_r"]
                for run, col in [("r1", "g_delib"), ("r2", "g_delib_r2"), ("r3", "g_delib_r3")]
                if col in eff and np.isfinite(eff[col]).sum() >= 8},
            "composite_validity_pearson_r": (
                results["effect_rp_composite"]["pearson_r"] if "effect_rp_composite" in results else np.nan),
            "n_administrations": n_admin,
            "icc_2k_composite": (float(n_admin * icc["icc21"] / (1 + (n_admin - 1) * icc["icc21"]))
                                 if np.isfinite(icc["icc21"]) and icc["icc21"] > 0 else np.nan),
        }

    # ── Primary calibration level for the published matrix ───────────────────
    # Fixed by a stated rule rather than by which level happens to look best:
    # among the forcibly-operationalised criterion grids with at least eight
    # cells, take the one with the lowest leave-one-family-out error.
    eligible = {k: v for k, v in results.items()
                if k in ("block", "cluster", "family")
                and isinstance(v, dict) and v.get("n_cells", 0) >= 8
                and np.isfinite(v.get("leave_one_family_out_mae", np.nan))}
    primary_level = min(eligible, key=lambda k: eligible[k]["leave_one_family_out_mae"])
    primary = results[primary_level]
    results["primary_level_selection"] = {
        "rule": ("lowest leave-one-family-out MAE among forcibly-operationalised criterion "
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
        "track": "forcibly_operationalised",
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
    if primary_key in track_res:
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

    # ── Where in the hierarchy the signal sits ───────────────────────────────
    # A correlation computed over all effects mixes two things: whether a track
    # orders the bias families correctly, and whether it orders the effects
    # inside a family correctly. Splitting each side into its family mean and its
    # within-family deviation separates them, on the same units, for both tracks.
    def _decompose(col: str) -> dict | None:
        d = eff[np.isfinite(eff[col]) & np.isfinite(eff["g_obs"])]
        if len(d) < 20:
            return None
        x = d[col].values / TRACK_SCALE.get(col, 1000.0)
        y = d["g_obs"].values
        fam = d["family_label"].values
        w = 1.0 / (d["var_obs"].values + float(d["tau2_level"].iloc[0]))
        fx, fy = {}, {}
        for f in np.unique(fam):
            m = fam == f
            fx[f] = float(np.average(x[m], weights=w[m]))
            fy[f] = float(np.average(y[m], weights=w[m]))
        bx = np.array([fx[f] for f in fam])
        by = np.array([fy[f] for f in fam])
        out = {"n": int(len(d)), "n_families": int(len(fx))}
        if len(fx) > 2:
            mx = np.array([fx[f] for f in sorted(fx)])
            my = np.array([fy[f] for f in sorted(fy)])
            out["between_family_r"] = float(stats.pearsonr(mx, my)[0])
            out["between_family_rho"] = float(stats.spearmanr(mx, my)[0])
        wx, wy = x - bx, y - by
        if np.std(wx) > 1e-9 and np.std(wy) > 1e-9:
            out["within_family_r"] = float(stats.pearsonr(wx, wy)[0])
            out["within_family_rho"] = float(stats.spearmanr(wx, wy)[0])
        out["share_of_prediction_variance_between_family"] = (
            float(np.var(bx) / np.var(x)) if np.var(x) > 0 else np.nan)
        out["share_of_criterion_variance_between_family"] = (
            float(np.var(by) / np.var(y)) if np.var(y) > 0 else np.nan)
        return out

    results["variance_decomposition"] = {
        k: v for k, v in [
            ("resolution_preserved", _decompose(primary_col)),
            ("forcibly_operationalised", _decompose("ecbss_forced")),
        ] if v}

    # ── Validity as a function of resolution ─────────────────────────────────
    # One rung per level at which the two sides can be compared, from the single
    # contrast up to the family marginal, so that the answer to "does the
    # elicitation recover the literature" is read off the hierarchy rather than
    # from one number. Every rung is matched: the elicited side is aggregated the
    # same way, and under the same weights, as the criterion side.
    def _rung(label: str, src: dict | None, unit: str) -> dict | None:
        if not src or "pearson_r" not in src:
            return None
        return {
            "level": label, "unit": unit, "n": int(src["n_cells"]),
            "pearson_r": src["pearson_r"], "pearson_perm_p": src["pearson_perm_p"],
            "spearman_rho": src["spearman_rho"], "spearman_ci": src.get("spearman_ci"),
            "lins_ccc": src["lins_ccc"],
            "slope": src["slope_d_per_1000_ecbss"], "slope_p": src["slope_p"],
            "icc21_raw": src["icc_raw"]["icc21"],
            "mae_as_given": src["mae_uncalibrated"], "mae_calibrated": src["mae_calibrated"],
            "constant_predictor_mae": src["constant_predictor_mae"],
        }

    ladder = [
        _rung("resolution-preserved forecast", results.get("effect_resolution_preserved"),
              "one extracted contrast"),
        _rung("forcibly-operationalised, effect", results.get("effect_forced"),
              "one extracted contrast"),
        _rung("forcibly-operationalised, emotion block x family", results.get("block"),
              "pooled cell"),
        _rung("forcibly-operationalised, emotion cluster x family", results.get("cluster"),
              "pooled cell"),
        _rung("forcibly-operationalised, bias-family marginal", results.get("family"),
              "pooled marginal"),
    ]
    results["validity_by_resolution"] = [r for r in ladder if r]

    lib.save_json(results, "10_calibration_results.json")
    keys = ["validity_by_resolution", "variance_decomposition", "resolution_matching",
            "primary_level_selection",
            "track_comparison", "regime_comparison", "subsets", "forecast_retest",
            "aggregate_agreement"]
    print(json.dumps({k: results[k] for k in keys if k in results}, indent=2, default=str)[:6000])
    print("\nApplied calibration:", json.dumps(results["calibration_applied"]["anchors"]))
    if primary_key in track_res:
        rp = track_res[primary_key]
        print(f"\nPrimary forecast track: r = {rp['pearson_r']:.3f} (perm p = {rp['pearson_perm_p']:.4f}), "
              f"slope = {rp['slope_d_per_1000_ecbss']:.2f} (p = {rp['slope_p']:.2g}), "
              f"ICC(2,1) raw = {rp['icc_raw']['icc21']:.3f}, MAE raw = {rp['mae_uncalibrated']:.3f} "
              f"vs constant {rp['constant_predictor_mae']:.3f} vs family-LOO {rp['family_mean_loo_mae']:.3f}")


if __name__ == "__main__":
    main()
