"""Statistical analyses: clustering, mixed-effects regression, PCA, composite emotions."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import statsmodels.formula.api as smf
from statsmodels.regression.mixed_linear_model import MixedLM
from dotenv import load_dotenv

from cbias.scoring.openrouter_client import OpenRouterClient
from analysis.data_loader import BIAS_FAMILY_DESCRIPTIONS

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "src/review_stages/analysis_outputs"
load_dotenv(ROOT / ".env", override=False)


# ── Emotion Clustering ──────────────────────────────────────────────────────

EMOTION_CLUSTER_NAMES = {
    0: "High-Arousal Negative\n(Fear/Panic/Alarm)",
    1: "Low-Valence Withdrawn\n(Grief/Desolation)",
    2: "Calm Positive\n(Trust/Contentment)",
    3: "High-Arousal Positive\n(Enthusiasm/Elation)",
    4: "Social Threat / Shame\n(Humiliation/Guilt)",
    5: "Hostile / Defiant\n(Anger/Contempt)",
}

N_EMOTION_CLUSTERS = 6


def cluster_emotions(
    emotion_df: pd.DataFrame,
    n_clusters: int = N_EMOTION_CLUSTERS,
    random_state: int = 42,
) -> tuple[pd.Series, np.ndarray]:
    """K-means cluster emotions based on V, A, C, U, S dimensional scores.

    Returns (cluster_labels Series, cluster_centers array).
    """
    scaler = StandardScaler()
    X = scaler.fit_transform(emotion_df[["V", "A", "C", "U", "S"]].values)

    km = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
    labels_raw = km.fit_predict(X)

    # Assign the semantic cluster names by optimal one-to-one matching (Hungarian algorithm) of
    # each centroid to the prototype profile that defines the name (the centroids of the first
    # administration, CLUSTER_PROTOTYPES). Names therefore follow the affective profile, not the
    # arbitrary k-means index or a sort order that can flip between administrations.
    from scipy.optimize import linear_sum_assignment
    from analysis.data_loader import CLUSTER_PROTOTYPES
    cols = ["V", "A", "C", "U", "S"]
    cents = np.array([emotion_df.loc[labels_raw == cid, cols].mean().values for cid in range(n_clusters)])
    protos = np.array([CLUSTER_PROTOTYPES[k] for k in sorted(CLUSTER_PROTOTYPES)])
    cost = ((cents[:, None, :] - protos[None, :, :]) ** 2).sum(-1)
    rows, cols_idx = linear_sum_assignment(cost)
    remap = {int(r): int(sorted(CLUSTER_PROTOTYPES)[c]) for r, c in zip(rows, cols_idx)}
    labels = pd.Series([remap[l] for l in labels_raw], index=emotion_df.index, name="emotion_cluster")

    centers = km.cluster_centers_
    return labels, centers


def get_emotion_cluster_profiles(
    emotion_df: pd.DataFrame,
    cluster_labels: pd.Series,
) -> pd.DataFrame:
    """Return mean V, A, C, U, S per emotion cluster."""
    joined = emotion_df.join(cluster_labels)
    return joined.groupby("emotion_cluster")[["V", "A", "C", "U", "S"]].mean()


def hierarchical_clustering_emotions(emotion_df: pd.DataFrame) -> np.ndarray:
    """Compute hierarchical linkage for emotion dendrogram."""
    X = StandardScaler().fit_transform(emotion_df[["V", "A", "C", "U", "S"]].values)
    return linkage(X, method="ward")


def hierarchical_clustering_biases(ecbss_df: pd.DataFrame) -> np.ndarray:
    """Compute hierarchical linkage for bias families based on emotion profiles."""
    # Each bias family described by its ECBSS profile across emotions
    X = ecbss_df.T.values  # (N_families × N_emotions)
    X_scaled = StandardScaler().fit_transform(X)
    return linkage(X_scaled, method="ward")


# ── PCA / UMAP ──────────────────────────────────────────────────────────────

def run_pca(emotion_df: pd.DataFrame) -> tuple[np.ndarray, PCA]:
    """PCA on V, A, C, U, S — return (coords_2d, fitted_pca)."""
    X = emotion_df[["V", "A", "C", "U", "S"]].values
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    return coords, pca


def run_umap(emotion_df: pd.DataFrame, n_neighbors: int = 20, min_dist: float = 0.3) -> np.ndarray:
    """UMAP embedding of emotions in 2D using V, A, C, U, S features."""
    import umap
    X = StandardScaler().fit_transform(emotion_df[["V", "A", "C", "U", "S"]].values)
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=42, n_components=2)
    return reducer.fit_transform(X)


# ── ECBSS Cluster Summaries ─────────────────────────────────────────────────

def compute_cluster_ecbss(
    ecbss_df: pd.DataFrame,
    cluster_labels: pd.Series,
) -> pd.DataFrame:
    """Average ECBSS per emotion cluster × bias family.

    Returns DataFrame[N_clusters × N_families].
    """
    aligned = ecbss_df.join(cluster_labels)
    return aligned.groupby("emotion_cluster").mean()


# ── Mixed-Effects Regression ─────────────────────────────────────────────────

_RE_KEY = "Group Var"


def _fixed_effects(series) -> dict:
    """Fixed-effect entries of a statsmodels MixedLM result vector (the random-intercept entry dropped)."""
    return {k: float(v) for k, v in series.items() if k != _RE_KEY}


def _random_intercept(fit, units: str) -> dict:
    """Random-intercept variance of a MixedLM fit in the outcome's own units.

    statsmodels reports the "Group Var" parameter as a ratio to the residual variance, so
    tau^2 in outcome units is that ratio times the residual scale (``fit.cov_re``).
    """
    return {
        "tau2": float(fit.cov_re.iloc[0, 0]),
        "units": units,
        "residual_variance": float(fit.scale),
        "tau2_over_residual": float(fit.params[_RE_KEY]),
        "se_tau2_over_residual": float(fit.bse[_RE_KEY]),
        "wald_p": float(fit.pvalues[_RE_KEY]),
    }


_DIMS = ["V", "A", "C", "U", "S"]


def _fit_crossed(df: pd.DataFrame) -> dict:
    """Crossed random intercepts for emotion and bias family (REML), the primary inference model.

    The components vary only between emotions, so the 11 cells of one emotion share its
    component values; an emotion intercept makes the coefficient tests respect that
    clustering. statsmodels fits crossed effects as variance components within a single
    group. The column C is renamed (Ctl) because it collides with patsy's C() operator.
    """
    d = df.rename(columns={"C": "Ctl"}).copy()
    d["one"] = 1
    vc = {"emotion": "0 + C(emotion)", "family": "0 + C(family)"}
    fit = smf.mixedlm("ecbss ~ V + A + Ctl + U + S", d, groups=d["one"], vc_formula=vc).fit(reml=True)
    ren = {"Ctl": "C"}
    names = list(fit.fe_params.index)
    ci = fit.conf_int().loc[names]
    cov = fit.cov_params().loc[names, names]
    out = {
        "params": {ren.get(k, k): float(fit.fe_params[k]) for k in names},
        "bse": {ren.get(k, k): float(fit.bse_fe[k]) for k in names},
        "z": {ren.get(k, k): float(fit.fe_params[k] / fit.bse_fe[k]) for k in names},
        "pvalues": {ren.get(k, k): float(fit.pvalues[k]) for k in names},
        "ci_low": {ren.get(k, k): float(ci.loc[k, 0]) for k in names},
        "ci_high": {ren.get(k, k): float(ci.loc[k, 1]) for k in names},
        "variance_components": {n: float(v) for n, v in zip(fit.model.exog_vc.names, fit.vcomp)},
        "residual_variance": float(fit.scale),
        "method": "REML; crossed random intercepts for emotion and family (variance components)",
        "converged": bool(fit.converged),
    }
    out["cov_fe"] = {ren.get(a, a): {ren.get(b, b): float(cov.loc[a, b]) for b in names} for a in names}
    return out


def _rank_contrasts(crossed: dict, dims=("A", "C", "U", "V")) -> dict:
    """Differences in absolute magnitude between coefficient pairs, with Wald intervals.

    |b1| - |b2| = s1*b1 - s2*b2 for the observed signs s; its variance follows from the
    fixed-effect covariance matrix of the crossed model.
    """
    from scipy import stats as _st
    b, V = crossed["params"], crossed["cov_fe"]
    out = {}
    for i, d1 in enumerate(dims):
        for d2 in dims[i + 1:]:
            s1, s2 = np.sign(b[d1]), np.sign(b[d2])
            est = s1 * b[d1] - s2 * b[d2]
            var = V[d1][d1] + V[d2][d2] - 2 * s1 * s2 * V[d1][d2]
            se = float(np.sqrt(var))
            out[f"|{d1}|-|{d2}|"] = {"estimate": float(est), "se": se,
                                     "ci_low": float(est - 1.959964 * se), "ci_high": float(est + 1.959964 * se),
                                     "p": float(2 * _st.norm.sf(abs(est / se)))}
    return out


def _conditional_effects(ecbss_df: pd.DataFrame, emotion_df: pd.DataFrame, ecbss_sd: float) -> dict:
    """Simple and partial associations of uncertainty and control with the emotion-mean shift.

    In this balanced design the coefficients of the cell-level model equal those of an OLS
    regression of each emotion's mean shift (SD units of all cells) on its z-scored
    components, so nested emotion-level regressions show how each coefficient depends on
    what is held constant. Per-family correlations give the simple association by family.
    """
    import statsmodels.api as sm
    em = ecbss_df.mean(axis=1) / ecbss_sd
    Z = emotion_df.loc[em.index, _DIMS].astype(float)
    Z = (Z - Z.mean()) / Z.std(ddof=1)

    def _coef(target: str, cols: list[str]) -> dict:
        fit = sm.OLS(em.values, sm.add_constant(Z[cols].values)).fit()
        j = cols.index(target) + 1
        lo, hi = fit.conf_int()[j]
        return {"held_constant": [c for c in cols if c != target], "beta": float(fit.params[j]),
                "ci_low": float(lo), "ci_high": float(hi), "p": float(fit.pvalues[j])}

    sets = {"U": [["U"], ["U", "A"], ["U", "C"], ["U", "A", "C"], ["U", "V", "A", "C"], list(_DIMS)],
            "C": [["C"], ["C", "U"], ["C", "A"], ["C", "A", "U"], ["C", "V"], ["C", "V", "A", "U"], list(_DIMS)],
            "V": [["V"], ["V", "C"], list(_DIMS)]}
    nested = {t: {"+".join(cols): _coef(t, cols) for cols in lists} for t, lists in sets.items()}
    per_family_r = {
        d: {fam: float(pearsonr(Z[d].values, ecbss_df.loc[em.index, fam].values)[0]) for fam in ecbss_df.columns}
        for d in _DIMS
    }
    simple_r = {d: float(pearsonr(Z[d].values, em.values)[0]) for d in _DIMS}
    return {"unit": "emotion means (n = %d), SD units of all cells; components z-scored" % len(em),
            "nested_coefficients": nested, "simple_r_with_emotion_mean": simple_r,
            "per_family_simple_r": per_family_r,
            "component_correlations": Z.corr().round(4).to_dict()}


def run_mixed_effects_regression(
    ecbss_df: pd.DataFrame,
    emotion_df: pd.DataFrame,
) -> dict:
    """Run mixed-effects models: ECBSS ~ V + A + C + U + S with crossed random intercepts for
    emotion and family (primary inference) and with family intercepts only.

    Returns dict with overall model results, per-family OLS betas, and
    matched valence-only baseline comparisons for RQ4 reporting.
    """
    # Build long-format DataFrame
    records = []
    for family in ecbss_df.columns:
        for emotion in ecbss_df.index:
            if emotion in emotion_df.index:
                row = {
                    "emotion": emotion,
                    "family": family,
                    "ecbss": ecbss_df.loc[emotion, family],
                    "V": emotion_df.loc[emotion, "V"] / 1000.0,
                    "A": emotion_df.loc[emotion, "A"] / 1000.0,
                    "C": emotion_df.loc[emotion, "C"] / 1000.0,
                    "U": emotion_df.loc[emotion, "U"] / 1000.0,
                    "S": emotion_df.loc[emotion, "S"] / 1000.0,
                }
                records.append(row)

    long_df = pd.DataFrame(records)

    # Mixed-effects model with random intercepts by family
    try:
        md = smf.mixedlm("ecbss ~ V + A + C + U + S", long_df, groups=long_df["family"])
        mdf = md.fit(reml=False)
        overall_params = {
            "params": _fixed_effects(mdf.params),
            "pvalues": _fixed_effects(mdf.pvalues),
            "bse": _fixed_effects(mdf.bse),
            "random_intercept": _random_intercept(mdf, "rubric points squared"),
            "aic": float(mdf.aic),
            "llf": float(mdf.llf),
            "converged": True,
        }
    except Exception as e:
        print(f"Mixed-effects model failed: {e}. Using OLS.")
        import statsmodels.api as sm
        X = sm.add_constant(long_df[["V", "A", "C", "U", "S"]].values)
        ols = sm.OLS(long_df["ecbss"].values, X).fit()
        overall_params = {
            "params": dict(zip(["const", "V", "A", "C", "U", "S"], ols.params.tolist())),
            "pvalues": dict(zip(["const", "V", "A", "C", "U", "S"], ols.pvalues.tolist())),
            "bse": dict(zip(["const", "V", "A", "C", "U", "S"], ols.bse.tolist())),
            "aic": float(ols.aic),
            "llf": float(ols.llf),
            "converged": True,
        }

    # Stacked OLS comparison: full model vs valence-only baseline
    import statsmodels.api as sm
    full_X = sm.add_constant(long_df[["V", "A", "C", "U", "S"]].values)
    valence_X = sm.add_constant(long_df[["V"]].values)
    overall_ols_full = sm.OLS(long_df["ecbss"].values, full_X).fit()
    overall_ols_valence = sm.OLS(long_df["ecbss"].values, valence_X).fit()

    # Per-family OLS regression
    per_family = {}
    per_family_valence = {}
    dims = ["V", "A", "C", "U", "S"]
    for family in ecbss_df.columns:
        fam_df = long_df[long_df["family"] == family].dropna()
        if len(fam_df) < 10:
            continue
        X = sm.add_constant(fam_df[dims].values)
        y = fam_df["ecbss"].values
        try:
            ols = sm.OLS(y, X).fit()
            per_family[family] = {
                "params": dict(zip(["const"] + dims, ols.params.tolist())),
                "pvalues": dict(zip(["const"] + dims, ols.pvalues.tolist())),
                "bse": dict(zip(["const"] + dims, ols.bse.tolist())),
                "rsquared": float(ols.rsquared),
                "rsquared_adj": float(ols.rsquared_adj),
                "n": len(fam_df),
            }
        except Exception:
            pass
        try:
            val_ols = sm.OLS(
                fam_df["ecbss"].values,
                sm.add_constant(fam_df[["V"]].values),
            ).fit()
            per_family_valence[family] = {
                "params": {
                    "const": float(val_ols.params[0]),
                    "V": float(val_ols.params[1]),
                },
                "pvalues": {
                    "const": float(val_ols.pvalues[0]),
                    "V": float(val_ols.pvalues[1]),
                },
                "bse": {
                    "const": float(val_ols.bse[0]),
                    "V": float(val_ols.bse[1]),
                },
                "rsquared": float(val_ols.rsquared),
                "rsquared_adj": float(val_ols.rsquared_adj),
                "n": len(fam_df),
            }
        except Exception:
            pass

    # Family-specific comparison (the RQ4 test). Valence effects differ in sign between
    # families, so a single slope pooled over families cancels them; every model below
    # gives each family its own intercept and slopes (equivalent to the per-family OLS
    # fits stacked). Fit is reported within families (variance around each family mean),
    # in total, and out of sample with folds over emotions, and the nested models are
    # compared with an F test (44 = 4 extra slopes x 11 families).
    from sklearn.model_selection import KFold
    emotions_all = np.array(sorted(long_df["emotion"].unique()))
    folds = list(KFold(n_splits=10, shuffle=True, random_state=1).split(emotions_all))
    ssr = {"valence": 0.0, "five": 0.0}
    press = {"valence": 0.0, "five": 0.0}
    sst_within = 0.0
    cv_by_family = {}
    for family in ecbss_df.columns:
        fam_df = long_df[long_df["family"] == family].dropna().set_index("emotion")
        if len(fam_df) < 10:
            continue
        y_f = fam_df["ecbss"]
        sst_f = float(((y_f - y_f.mean()) ** 2).sum())
        sst_within += sst_f
        cv_by_family[family] = {}
        for name, cols in (("valence", ["V"]), ("five", dims)):
            fit_f = sm.OLS(y_f.values, sm.add_constant(fam_df[cols].values)).fit()
            ssr[name] += float(fit_f.ssr)
            pred = pd.Series(np.nan, index=fam_df.index)
            for tr, te in folds:
                tr_e = [e for e in emotions_all[tr] if e in fam_df.index]
                te_e = [e for e in emotions_all[te] if e in fam_df.index]
                if not te_e:
                    continue
                fit_cv = sm.OLS(fam_df.loc[tr_e, "ecbss"].values,
                                sm.add_constant(fam_df.loc[tr_e, cols].values)).fit()
                pred[te_e] = fit_cv.predict(sm.add_constant(fam_df.loc[te_e, cols].values,
                                                            has_constant="add"))
            press_f = float(((y_f - pred) ** 2).sum())
            press[name] += press_f
            cv_by_family[family][name] = 1.0 - press_f / sst_f
    sst_total = float(((long_df["ecbss"] - long_df["ecbss"].mean()) ** 2).sum())
    n_cells = int(long_df["ecbss"].notna().sum())
    n_fam = len(cv_by_family)
    df1 = 4 * n_fam
    df2 = n_cells - n_fam * (len(dims) + 1)
    f_stat = ((ssr["valence"] - ssr["five"]) / df1) / (ssr["five"] / df2)
    from scipy import stats as _st
    comp = long_df.drop_duplicates("emotion")[dims]
    corr = comp.corr()
    vif = dict(zip(dims, np.diag(np.linalg.inv(corr.values)).tolist()))
    family_specific = {
        "within_r2_valence": 1.0 - ssr["valence"] / sst_within,
        "within_r2_five": 1.0 - ssr["five"] / sst_within,
        "cv_within_r2_valence": 1.0 - press["valence"] / sst_within,
        "cv_within_r2_five": 1.0 - press["five"] / sst_within,
        "total_r2_valence": 1.0 - ssr["valence"] / sst_total,
        "total_r2_five": 1.0 - ssr["five"] / sst_total,
        "f_test": {"F": float(f_stat), "df1": df1, "df2": df2,
                   "p": float(_st.f.sf(f_stat, df1, df2))},
        "cv": "10 folds over emotions (seed 1); each emotion's cells held out together",
        "mean_family_cv_r2_valence": float(np.mean([v["valence"] for v in cv_by_family.values()])),
        "mean_family_cv_r2_five": float(np.mean([v["five"] for v in cv_by_family.values()])),
        "cv_r2_by_family": cv_by_family,
    }
    component_collinearity = {"correlations": corr.round(4).to_dict(), "vif": vif}

    full_r2 = [res["rsquared"] for res in per_family.values()]
    valence_r2 = [
        per_family_valence[f]["rsquared"]
        for f in per_family
        if f in per_family_valence
    ]
    delta_by_family = {
        family: float(per_family[family]["rsquared"] - per_family_valence[family]["rsquared"])
        for family in per_family
        if family in per_family_valence
    }

    # Standardised metric. The rubric (-1000 to +1000) is the elicitation format only; every
    # coefficient is also reported in standardised form: the outcome in units of the SD of
    # all elicited cells (zero kept at "no shift"), each component as a z-score across the
    # lexicon. A coefficient then reads "SD change in bias shift per SD of the component".
    ecbss_sd = float(long_df["ecbss"].std(ddof=1))
    std_df = long_df.copy()
    std_df["ecbss"] = std_df["ecbss"] / ecbss_sd
    comp_sd = {}
    for d in dims:
        comp_sd[d] = float(std_df[d].std(ddof=1))
        std_df[d] = (std_df[d] - std_df[d].mean()) / comp_sd[d]
    try:
        smd = smf.mixedlm("ecbss ~ V + A + C + U + S", std_df, groups=std_df["family"]).fit(reml=False)
        ci = smd.conf_int()
        # Likelihood-ratio test of the family random intercept against OLS (both ML). The null
        # value tau^2 = 0 lies on the boundary, so the p-value is half the chi-square(1) tail.
        from scipy import stats as _st2
        ols_std = sm.OLS(std_df["ecbss"].values, sm.add_constant(std_df[dims].values)).fit()
        lr = float(2 * (smd.llf - ols_std.llf))
        ri = _random_intercept(smd, "SD squared")
        ri["lrt_chi2"] = lr
        ri["lrt_df"] = 1
        ri["lrt_p_boundary"] = float(0.5 * _st2.chi2.sf(lr, 1))
        ri["lrt_note"] = "ML family-intercept model against OLS; halved chi-square(1) p for the boundary"
        standardised = {
            "params": _fixed_effects(smd.params), "pvalues": _fixed_effects(smd.pvalues),
            "bse": _fixed_effects(smd.bse),
            "ci_low": _fixed_effects(ci[0]), "ci_high": _fixed_effects(ci[1]),
            "random_intercept": ri,
            "ecbss_sd_points": ecbss_sd, "component_sd_units": comp_sd,
            "note": ("outcome in SD units of all cells (zero = no shift); predictors z-scored. "
                     "Family-intercept model (ML): Wald tests treat the 11 cells of an emotion as "
                     "independent; inference is taken from crossed_standardised."),
        }
    except Exception as e:  # noqa: BLE001
        standardised = {"error": str(e)}
    # Primary inference: crossed random intercepts for emotion and family, standardised and on
    # the rubric. Fixed-effect estimates equal those of the family-intercept model in this
    # balanced design; the standard errors respect the clustering of cells within emotions.
    try:
        crossed_std = _fit_crossed(std_df)
        crossed_std["rank_contrasts"] = _rank_contrasts(crossed_std)
        crossed_std["note"] = "outcome in SD units of all cells; predictors z-scored"
    except Exception as e:  # noqa: BLE001
        crossed_std = {"error": str(e)}
    try:
        crossed_rubric = _fit_crossed(long_df)
        crossed_rubric["note"] = "ECBSS points; components on the [-1, +1] scale"
    except Exception as e:  # noqa: BLE001
        crossed_rubric = {"error": str(e)}
    wide = long_df.pivot(index="emotion", columns="family", values="ecbss")
    comp_by_emotion = long_df.drop_duplicates("emotion").set_index("emotion")[dims]
    conditional = _conditional_effects(wide, comp_by_emotion, ecbss_sd)
    per_family_std = {}
    for family in ecbss_df.columns:
        fam_df = std_df[std_df["family"] == family].dropna()
        if len(fam_df) < 10:
            continue
        ols = sm.OLS(fam_df["ecbss"].values, sm.add_constant(fam_df[dims].values)).fit()
        per_family_std[family] = {"params": dict(zip(["const"] + dims, ols.params.tolist())),
                                  "pvalues": dict(zip(["const"] + dims, ols.pvalues.tolist()))}

    results = {
        "overall": overall_params,
        "standardised": standardised,
        "crossed_standardised": crossed_std,
        "crossed_rubric": crossed_rubric,
        "conditional_effects": conditional,
        "per_family_standardised": per_family_std,
        "per_family": per_family,
        "component_collinearity": component_collinearity,
        "rq4_comparison": {
            "family_specific": family_specific,
            "mean_family_r2_adj_full": float(np.mean([r["rsquared_adj"] for r in per_family.values()])),
            "mean_family_r2_adj_valence_only": float(np.mean([r["rsquared_adj"] for r in per_family_valence.values()])),
            "pooled_note": ("overall_ols_* fit one common slope over all families and are kept "
                            "for reference only: they understate valence, whose effects differ "
                            "in sign between families. RQ4 is answered by family_specific."),
            "overall_ols_full": {
                "rsquared": float(overall_ols_full.rsquared),
                "rsquared_adj": float(overall_ols_full.rsquared_adj),
                "aic": float(overall_ols_full.aic),
            },
            "overall_ols_valence_only": {
                "rsquared": float(overall_ols_valence.rsquared),
                "rsquared_adj": float(overall_ols_valence.rsquared_adj),
                "aic": float(overall_ols_valence.aic),
            },
            "overall_delta_r2": float(overall_ols_full.rsquared - overall_ols_valence.rsquared),
            "per_family_valence_only": per_family_valence,
            "per_family_delta_r2": delta_by_family,
            "mean_family_r2_full": float(np.mean(full_r2)) if full_r2 else np.nan,
            "mean_family_r2_valence_only": float(np.mean(valence_r2)) if valence_r2 else np.nan,
            "mean_family_delta_r2": float(np.mean(list(delta_by_family.values()))) if delta_by_family else np.nan,
        },
    }

    out_path = OUTPUTS / "regression_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"Saved regression results to {out_path}")
    return results


# ── Validation: Analytical vs LLM Direct ───────────────────────────────────

def validate_analytical_vs_direct(
    analytical: pd.DataFrame,
    direct: pd.DataFrame,
) -> dict:
    """Compute correlation between analytical and LLM direct ECBSS."""
    common_emotions = analytical.index.intersection(direct.index)
    common_families = analytical.columns.intersection(direct.columns)

    flat_analytical = analytical.loc[common_emotions, common_families].values.flatten()
    flat_direct = direct.loc[common_emotions, common_families].values.flatten()

    mask = ~np.isnan(flat_direct) & ~np.isnan(flat_analytical)
    r_pearson, p_pearson = pearsonr(flat_analytical[mask], flat_direct[mask])
    r_spearman, p_spearman = spearmanr(flat_analytical[mask], flat_direct[mask])

    # Per-family correlations
    per_family_r = {}
    for family in common_families:
        a = analytical.loc[common_emotions, family].values
        d = direct.loc[common_emotions, family].values
        m = ~np.isnan(d) & ~np.isnan(a)
        if m.sum() > 5:
            r, p = pearsonr(a[m], d[m])
            per_family_r[family] = {"pearson_r": float(r), "p": float(p)}

    result = {
        "pearson_r": float(r_pearson),
        "pearson_p": float(p_pearson),
        "spearman_r": float(r_spearman),
        "spearman_p": float(p_spearman),
        "n_pairs": int(mask.sum()),
        "per_family": per_family_r,
    }

    out_path = OUTPUTS / "validation_correlation.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Analytical vs Direct correlation: r={r_pearson:.3f}, ρ={r_spearman:.3f}")
    return result


# ── Composite Emotion Non-Additivity ────────────────────────────────────────

COMPOSITE_PAIRS = [
    ("afraid", "angry"),        # fear + anger → fight-or-flight
    ("anxious", "curious"),     # anxiety + curiosity → vigilant exploration
    ("enthusiastic", "distracted"),   # enthusiasm - focus
    ("calm", "suspicious"),     # calm vigilance
    ("desperate", "trusting"),  # desperation + trust → high compliance risk
    ("confused", "urgent"),     # if "urgent" not present, use "restless"
]

COMPOSITE_DYADS = [
    ("afraid", "angry"),
    ("anxious", "curious"),
    ("enthusiastic", "aroused"),
    ("calm", "suspicious"),
    ("desperate", "trusting"),
    ("confused", "restless"),
]


def test_composite_non_additivity(
    ecbss_df: pd.DataFrame,
    emotion_df: pd.DataFrame,
    composite_dyads: list[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Test whether composite emotions deviate from additive prediction.

    For dyad (e1, e2):
    - Predicted composite ECBSS = mean(ECBSS_e1, ECBSS_e2) [additive baseline]
    - Available via dimensional interpolation (mean of dimension scores)
    - Compare deviation from simple average

    Returns DataFrame with non-additivity analysis.

    When OpenRouter credentials are available, the function also scores each
    blended dyad directly as a composite emotional state. This yields an
    empirical blend score and a signed non-additivity estimate:

        signed_nonadditivity = observed_blend - additive_pred
    """
    if composite_dyads is None:
        composite_dyads = COMPOSITE_DYADS

    # Filter to available emotions
    available = set(ecbss_df.index)
    valid_dyads = [(e1, e2) for e1, e2 in composite_dyads if e1 in available and e2 in available]

    blend_scores: dict[tuple[str, str], dict[str, float]] = {}
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    model = os.getenv("OPENROUTER_MODEL", "google/gemini-3-flash-preview").strip()
    # Blend scores are cached per model, so rerunning the offline analysis neither pays again nor drifts.
    cache_path = OUTPUTS / "composite_blend_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    want = {f"{e1} + {e2}" for e1, e2 in valid_dyads}
    if cache.get("model") == model and want <= set(cache.get("scores", {})):
        blend_scores = {(e1, e2): cache["scores"][f"{e1} + {e2}"] for e1, e2 in valid_dyads}
    elif cache.get("scores") and os.getenv("COMPOSITE_RESCORE", "") != "1":
        # A cache from another model is kept and used rather than overwritten; set COMPOSITE_RESCORE=1 to re-score.
        print(f"Composite blends: using the cached scores of {cache.get('model')} (OPENROUTER_MODEL is {model})")
        blend_scores = {(e1, e2): cache["scores"][f"{e1} + {e2}"] for e1, e2 in valid_dyads
                        if f"{e1} + {e2}" in cache["scores"]}
    elif api_key:
        blend_scores = _score_composite_blends(valid_dyads, list(ecbss_df.columns), api_key, model)
        complete = all(np.isfinite(v) for d in blend_scores.values() for v in d.values())
        if complete:  # never cache a run with failed calls
            cache_path.write_text(json.dumps({"model": model, "scores": {f"{e1} + {e2}": v for (e1, e2), v in
                                                                          blend_scores.items()}}, indent=2, default=float))

    records = []
    for e1, e2 in valid_dyads:
        # Additive prediction: mean of individual ECBSS vectors
        pred = (ecbss_df.loc[e1] + ecbss_df.loc[e2]) / 2.0

        # Composite dimension profile
        if e1 in emotion_df.index and e2 in emotion_df.index:
            comp_dims = (emotion_df.loc[e1] + emotion_df.loc[e2]) / 2.0
        else:
            comp_dims = None

        for family in ecbss_df.columns:
            blend_val = blend_scores.get((e1, e2), {}).get(family, np.nan)
            records.append({
                "e1": e1,
                "e2": e2,
                "dyad": f"{e1} + {e2}",
                "family": family,
                "ecbss_e1": float(ecbss_df.loc[e1, family]),
                "ecbss_e2": float(ecbss_df.loc[e2, family]),
                "additive_pred": float(pred[family]),
                "abs_diff_e1_e2": abs(float(ecbss_df.loc[e1, family]) - float(ecbss_df.loc[e2, family])),
                "ecbss_blend": float(blend_val) if not pd.isna(blend_val) else np.nan,
            })

    df = pd.DataFrame(records)
    df["amplification_potential"] = df[["ecbss_e1", "ecbss_e2"]].max(axis=1)
    df["attenuation_potential"] = df[["ecbss_e1", "ecbss_e2"]].min(axis=1)
    if "ecbss_blend" in df.columns:
        df["signed_nonadditivity"] = df["ecbss_blend"] - df["additive_pred"]
        df["absolute_nonadditivity"] = df["signed_nonadditivity"].abs()
        df["blend_minus_max_component"] = df["ecbss_blend"] - df["amplification_potential"]
        df["blend_minus_min_component"] = df["ecbss_blend"] - df["attenuation_potential"]

    out_path = OUTPUTS / "composite_analysis.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved composite analysis to {out_path}")
    return df


COMPOSITE_SYSTEM_PROMPT = """You are an expert in affective science, cognitive bias theory, and
cybersecurity decision-making. Rate how a blended emotional state modulates
susceptibility to a cognitive bias family in cyber-relevant decision contexts.

The Emotion-Conditioned Bias Shift Score (ECBSS) ranges from -1000 to +1000.
- +1000: the blended state maximally amplifies susceptibility
- 0: no material shift
- -1000: the blended state maximally attenuates susceptibility

Judge the composite emotion as a simultaneous mixed state, not as two separate
emotions scored independently and averaged post hoc. Return strict JSON only."""


COMPOSITE_USER_PROMPT_TEMPLATE = """Rate the ECBSS for this blended emotional state:

Composite emotional state: "{dyad_label}"
Component emotions: "{e1}" and "{e2}"
Cognitive bias family: "{family_name}"
Family description: {family_description}

Context: A person simultaneously experiences both component emotions while making
cybersecurity-relevant decisions involving digital trust, security warnings,
authentication, privacy disclosure, or authority-laden communications.

Respond with valid JSON:
{{
  "ecbss": <integer -1000 to +1000>,
  "direction": "amplify" | "attenuate" | "neutral",
  "confidence": <integer 0-100>,
  "rationale": "<2 sentences: why the blended state increases, decreases, or reorganizes susceptibility>"
}}"""


def _score_composite_blends(
    valid_dyads: list[tuple[str, str]],
    families: list[str],
    api_key: str,
    model: str,
) -> dict[tuple[str, str], dict[str, float]]:
    """Score blended dyads directly with the configured OpenRouter model."""
    # Same readout as the primary matrix (instrument v2): stated sign x probability-weighted
    # magnitude of the value token, provider with logprobs pinned (default Cohere fp8).
    from cbias.scoring import probability_weighted as pw
    rclient = pw.ReadoutClient(model, os.getenv("OPENROUTER_PROVIDER", "cohere"),
                               os.getenv("OPENROUTER_QUANTIZATIONS", "fp8").split(","), api_key=api_key)
    results: dict[tuple[str, str], dict[str, float]] = {}

    for e1, e2 in valid_dyads:
        dyad_scores: dict[str, float] = {}
        dyad_label = f"{e1} + {e2}"
        for family in families:
            family_name = family.replace("_", " ").title()
            prompt = COMPOSITE_USER_PROMPT_TEMPLATE.format(
                dyad_label=dyad_label,
                e1=e1,
                e2=e2,
                family_name=family_name,
                family_description=BIAS_FAMILY_DESCRIPTIONS.get(family, family)[:700],
            )
            try:
                _, toks = rclient.tokens(COMPOSITE_SYSTEM_PROMPT, prompt, max_tokens=16)
                vals = pw.read_values(toks, "ecbss")
                dyad_scores[family] = float(np.clip(vals[0]["value"], -1000, 1000))
            except Exception as exc:
                print(f"Composite blend scoring failed for {dyad_label} × {family}: {exc}")
                dyad_scores[family] = np.nan
        results[(e1, e2)] = dyad_scores

    return results


# ── Summary Statistics ───────────────────────────────────────────────────────

def compute_summary_stats(
    ecbss_df: pd.DataFrame,
    cluster_labels: pd.Series,
) -> dict:
    """Compute key summary statistics for paper reporting."""
    stats = {}

    # Overall ECBSS distribution
    flat = ecbss_df.values.flatten()
    stats["ecbss_mean"] = float(np.nanmean(flat))
    stats["ecbss_std"] = float(np.nanstd(flat))
    stats["ecbss_median"] = float(np.nanmedian(flat))
    stats["pct_amplifying"] = float(np.mean(flat > 0)) * 100  # sign-based, as in the benchmark
    stats["pct_attenuating"] = float(np.mean(flat < 0)) * 100
    stats["pct_neutral"] = float(np.mean(flat == 0)) * 100

    # Top amplifying pairs
    rows = []
    for fam in ecbss_df.columns:
        for emo in ecbss_df.index:
            rows.append({"emotion": emo, "family": fam, "ecbss": ecbss_df.loc[emo, fam]})
    pairs_df = pd.DataFrame(rows).sort_values("ecbss", ascending=False)
    stats["top_amplifying"] = pairs_df.head(10).to_dict("records")
    stats["top_attenuating"] = pairs_df.tail(10).iloc[::-1].to_dict("records")  # lowest first

    # Cluster-level stats
    cluster_ecbss = ecbss_df.join(cluster_labels).groupby("emotion_cluster").mean()
    stats["cluster_mean_ecbss"] = cluster_ecbss.to_dict()

    out_path = OUTPUTS / "summary_stats.json"
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2, default=float)
    print(f"Saved summary stats to {out_path}")
    return stats
