"""Supplementary checks of the assumptions of the component model, with non-parametric and
non-linear alternatives (one figure, one JSON).

Model checked: bias shift (SD units) on the five z-scored components with family intercepts
(the fixed part of the crossed random-intercepts model; equal coefficients in this balanced design).
  1. Residual diagnostics at cell level: residuals against fitted values, normal Q-Q,
     scale-location with the Breusch-Pagan test, skewness and excess kurtosis.
  2. Linearity at emotion level (the level at which the components vary): partial-residual
     plots with LOWESS for every component.
  3. Non-linearity and interactions: grouped cross-validated R2 (10 folds over emotions) of the
     linear model, an additive spline model (natural cubic regression splines, 4 df per
     component), both again with family-specific slopes, and gradient-boosted trees on the
     components and family (free to form any interaction).
  4. Coefficients under alternative estimators: emotion-cluster bootstrap (2,000 resamples),
     cluster-robust OLS (clusters = emotions), Huber robust regression, and a rank-based
     regression on emotion means (ranks of outcome and components) with Freedman-Lane permutation
     p-values (10,000 permutations).
No network calls. Usage: python3 src/analysis/assumption_checks.py [--matrix PATH]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.diagnostic import het_breuschpagan

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("viz2", ROOT / "src/analysis/visualizations_v2.py")
viz = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(viz)
_dl = importlib.util.spec_from_file_location("dl", ROOT / "src/analysis/data_loader.py")
dl = importlib.util.module_from_spec(_dl)
_dl.loader.exec_module(dl)
DIMS = ["V", "A", "C", "U", "S"]
Z = ["z" + d for d in DIMS]
RHS = " + ".join(Z)
NAMES = {"V": "Valence", "A": "Arousal", "C": "Control", "U": "Uncertainty", "S": "Social orientation"}
BLUE, RED, GREY, DARK = "#1a6fa3", "#c0392b", "#8c8c8c", "#333333"
plt.rcParams["mathtext.fontset"] = "stix"


def load(matrix: Path) -> pd.DataFrame:
    M = pd.read_csv(matrix).set_index("emotion")
    comp = dl.load_emotion_scores().reindex(M.index)
    long = M.stack().rename("ecbss").reset_index().rename(columns={"level_1": "family"})
    long = long.merge(comp, left_on="emotion", right_index=True)
    sd = long["ecbss"].std(ddof=1)
    long["y"] = long["ecbss"] / sd
    for d in DIMS:
        long["z" + d] = (long[d] - long[d].mean()) / long[d].std(ddof=1)
    return long.drop(columns=DIMS)  # raw columns removed: a column named C would shadow patsy's C()


def cv_r2(long: pd.DataFrame, kind: str, seed: int = 0) -> float:
    g = pd.factorize(long["emotion"])[0]
    gkf = GroupKFold(n_splits=10)
    pred = np.zeros(len(long))
    for tr, te in gkf.split(long, groups=g):
        a, b = long.iloc[tr], long.iloc[te]
        if kind == "linear":
            m = smf.ols("y ~ C(family) + " + RHS, a).fit()
            pred[te] = m.predict(b)
        elif kind == "linear_family_slopes":
            m = smf.ols("y ~ C(family) * (" + RHS + ")", a).fit()
            pred[te] = m.predict(b)
        elif kind == "spline_family_slopes":
            f = "y ~ C(family) * (" + " + ".join(f"cr({z}, df=3)" for z in Z) + ")"
            m = smf.ols(f, a).fit()
            pred[te] = m.predict(b)
        elif kind == "spline":
            f = "y ~ C(family) + " + " + ".join(f"cr({z}, df=4)" for z in Z)
            m = smf.ols(f, a).fit()
            pred[te] = m.predict(b)
        elif kind == "boosting":
            X = pd.get_dummies(long[Z + ["family"]], columns=["family"], dtype=float)
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=20, random_state=seed)
            m.fit(X.iloc[tr], a["y"])
            pred[te] = m.predict(X.iloc[te])
    y = long["y"].to_numpy()
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default=str(ROOT / "src/review_stages/analysis_outputs/ecbss_direct.csv"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=10000)
    a = ap.parse_args()
    rng = np.random.default_rng(20261215)
    long = load(Path(a.matrix))
    ols = smf.ols("y ~ C(family) + " + RHS, long).fit()
    fitted, resid = ols.fittedvalues.to_numpy(), ols.resid.to_numpy()
    bp = het_breuschpagan(resid, ols.model.exog)
    out = {"n_cells": int(len(long)), "n_emotions": int(long["emotion"].nunique()),
           "ols_beta": {d: float(ols.params["z" + d]) for d in DIMS},
           "residuals": {"skewness": float(stats.skew(resid)), "excess_kurtosis": float(stats.kurtosis(resid)),
                         "breusch_pagan_lm": float(bp[0]), "breusch_pagan_p": float(bp[1])}}
    # cluster-robust OLS
    cr = ols.get_robustcov_results(cov_type="cluster", groups=pd.factorize(long["emotion"])[0])
    ci = cr.conf_int()
    names = list(ols.params.index)
    out["cluster_robust"] = {d: [float(cr.params[names.index("z" + d)]), float(ci[names.index("z" + d)][0]), float(ci[names.index("z" + d)][1])] for d in DIMS}
    # Huber
    X = pd.get_dummies(long[["family"] + Z], columns=["family"], drop_first=True, dtype=float)
    X = sm.add_constant(X)
    hub = sm.RLM(long["y"], X, M=sm.robust.norms.HuberT()).fit()
    hci = hub.conf_int()
    out["huber"] = {d: [float(hub.params["z" + d]), float(hci.loc["z" + d, 0]), float(hci.loc["z" + d, 1])] for d in DIMS}
    # emotion-cluster bootstrap
    emos = long["emotion"].unique()
    groups = {e: g for e, g in long.groupby("emotion")}
    boots = []
    for _ in range(a.n_boot):
        samp = rng.choice(emos, size=len(emos), replace=True)
        bl = pd.concat([groups[e] for e in samp], ignore_index=True)
        boots.append(smf.ols("y ~ C(family) + " + RHS, bl).fit().params[Z].to_numpy())
    boots = np.array(boots)
    out["cluster_bootstrap"] = {d: [float(ols.params["z" + d]), float(np.percentile(boots[:, i], 2.5)), float(np.percentile(boots[:, i], 97.5))] for i, d in enumerate(DIMS)}
    # rank-based regression on emotion means with Freedman-Lane permutation
    em = long.groupby("emotion")[["y"] + Z].mean()
    em.columns = ["y"] + DIMS
    R = em.rank()
    R = (R - R.mean()) / R.std(ddof=1)
    Xr = sm.add_constant(R[DIMS])
    rfit = sm.OLS(R["y"], Xr).fit()
    rank = {}
    for d in DIMS:
        others = [x for x in DIMS if x != d]
        red = sm.OLS(R["y"], sm.add_constant(R[others])).fit()
        t_obs = abs(rfit.tvalues[d])
        ge = 0
        for _ in range(a.n_perm):
            ystar = red.fittedvalues + rng.permutation(red.resid.to_numpy())
            t = abs(sm.OLS(ystar, Xr).fit().tvalues[d])
            ge += t >= t_obs
        bci = []
        for _ in range(500):
            idx = rng.integers(0, len(R), len(R))
            bci.append(sm.OLS(R["y"].iloc[idx], Xr.iloc[idx]).fit().params[d])
        rank[d] = [float(rfit.params[d]), float(np.percentile(bci, 2.5)), float(np.percentile(bci, 97.5)), float((ge + 1) / (a.n_perm + 1))]
    out["rank_regression_emotion_means"] = rank
    # mixed model reference
    reg = json.loads((ROOT / "src/review_stages/analysis_outputs/regression_results.json").read_text())
    cs = reg["crossed_standardised"]
    out["mixed_model"] = {d: [float(cs["params"][d]), float(cs["ci_low"][d]), float(cs["ci_high"][d])] for d in DIMS}
    # CV R2
    out["cv_r2_10fold_over_emotions"] = {k: cv_r2(long, k) for k in ("linear", "spline", "linear_family_slopes", "spline_family_slopes", "boosting")}
    # ---------- figure ----------
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 7.2))
    ax = axes.ravel()
    lw = lowess(resid, fitted, frac=0.3, return_sorted=True)
    ax[0].hexbin(fitted, resid, gridsize=40, cmap="Greys", mincnt=1, linewidths=0)
    ax[0].plot(lw[:, 0], lw[:, 1], color=RED, lw=1.2); ax[0].axhline(0, color=DARK, lw=0.6, ls=":")
    ax[0].set_xlabel("Fitted (SD units)"); ax[0].set_ylabel("Residual"); ax[0].set_title("Residuals against fitted", loc="left")
    (osm, osr), (sl, ic, _) = stats.probplot(resid, dist="norm")
    ax[1].scatter(osm, osr, s=2, color=BLUE, alpha=0.4, lw=0); ax[1].plot(osm, sl * osm + ic, color=DARK, lw=0.8, ls=":")
    ax[1].set_xlabel("Normal quantile"); ax[1].set_ylabel("Residual quantile")
    ax[1].set_title(f"Normal Q-Q (skew {out['residuals']['skewness']:.2f})", loc="left")
    sr = np.sqrt(np.abs(resid / resid.std()))
    lw2 = lowess(sr, fitted, frac=0.3, return_sorted=True)
    ax[2].hexbin(fitted, sr, gridsize=40, cmap="Greys", mincnt=1, linewidths=0)
    ax[2].plot(lw2[:, 0], lw2[:, 1], color=RED, lw=1.2)
    bpp = out["residuals"]["breusch_pagan_p"]
    ax[2].set_xlabel("Fitted (SD units)"); ax[2].set_ylabel(r"$\sqrt{|\mathrm{standardised\;residual}|}$")
    ax[2].set_title("Scale-location" + (" (Breusch-Pagan p < .001)" if bpp < 0.001 else f" (Breusch-Pagan p = {bpp:.3f})"), loc="left", fontsize=8)
    emf = sm.OLS(em["y"], sm.add_constant(em[DIMS])).fit()
    for k, d in enumerate(DIMS):
        axk = ax[3 + k]
        pr = emf.resid + emf.params[d] * em[d]
        axk.scatter(em[d], pr, s=5, color=BLUE, alpha=0.6, lw=0)
        xs = np.linspace(em[d].min(), em[d].max(), 50)
        axk.plot(xs, emf.params[d] * xs, color=DARK, lw=0.9, ls="--")
        l3 = lowess(pr, em[d], frac=0.6, return_sorted=True)
        axk.plot(l3[:, 0], l3[:, 1], color=RED, lw=1.2)
        axk.set_xlabel(f"{NAMES[d]} (z)"); axk.set_ylabel("Partial residual")
        axk.set_title(f"{NAMES[d]}: linear vs LOWESS", loc="left", fontsize=8)
    # forest
    meth = [("mixed_model", "Mixed model", DARK), ("cluster_bootstrap", "Emotion bootstrap", BLUE),
            ("cluster_robust", "Cluster-robust OLS", GREY), ("huber", "Huber robust", "#6a3d9a"),
            ("rank_regression_emotion_means", "Rank-based (emotion means)", RED)]
    axf = ax[8]
    for i, d in enumerate(DIMS):
        for j, (key, lab, col) in enumerate(meth):
            v = out[key][d]
            y = i + (j - 2) * 0.15
            axf.plot([v[1], v[2]], [y, y], color=col, lw=1.0)
            axf.plot(v[0], y, "o", color=col, ms=3, label=lab if i == 0 else None)
    axf.axvline(0, color=DARK, lw=0.6, ls=":")
    axf.set_yticks(range(len(DIMS)), [NAMES[d] for d in DIMS], fontsize=7)
    axf.invert_yaxis(); axf.set_xlabel(r"$\beta^{*}$ (95% interval)")
    axf.set_title("Coefficients across estimators", loc="left", fontsize=8)
    axf.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.45, -0.34), ncol=2,
               handletextpad=0.3, columnspacing=0.8)
    for k, s in enumerate("ABCDEFGHI"):
        ax[k].text(-0.18, 1.08, s, transform=ax[k].transAxes, fontsize=12, fontweight="bold", va="bottom")
    fig.tight_layout(w_pad=1.0, h_pad=1.4)
    fig.subplots_adjust(bottom=0.14)
    viz._save(fig, "figS_model_assumptions")
    (ROOT / "src/review_stages/analysis_outputs/assumption_checks.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("residuals", "cv_r2_10fold_over_emotions", "rank_regression_emotion_means")}, indent=1))


if __name__ == "__main__":
    main()
