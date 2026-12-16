"""Stage 23.4 - Phase 1 reference values of H1 and H2 on the rebuilt benchmark (protocol Sections 3.2, 8.3).

    python3 src/reliability/12_forecast_reference_values.py

No network calls. Reads the five models' deliberative forecasts of every harmonised contrast
(src/review_stages/23_leaf_rescore/forecasts/outputs/<model>/forecast_deliberative_r1.csv), the
harmonised contrasts and the independent effects of Stage 18 (07), and the pooled estimates (08).

For each independent effect (study x bias family x emotion block, the aggregation unit of Stage 18.07)
the forecast of a model is the mean of its forecasts of the contrasts that form the effect, and F is the
mean over the five models (a missing model forecast is left out of that mean). Reported, in sample:
  H1  Pearson r of F with the observed g (unweighted), with a bootstrap interval over effects;
  H2  mean absolute error of F, of the constant baseline (the overall pooled estimate) and of the
      family baseline (the pooled estimate of the effect's family), and the paired standardised
      differences d_z of the absolute errors;
and the same for every model alone. Writes forecasts/reference_values.json and forecasts/effects.csv.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
S18 = ROOT / "src/review_stages/18_meta_analytic_calibration/outputs"
FC = ROOT / "src/review_stages/23_leaf_rescore/forecasts"
MODELS = {"v41flash": "DeepSeek V4.1 Flash", "haiku": "Claude Haiku 5.5", "luna": "GPT-6 Luna",
          "muse": "Muse Ember", "glm": "GLM-5.3 Flash"}
KEY = ["study_key", "bias_family", "emotion_block"]
N_BOOT = 5000


def _boot_r(x: np.ndarray, y: np.ndarray, seed: int = 20261216) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    rs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            rs.append(np.corrcoef(x[i], y[i])[0, 1])
    return [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))]


def _dz(err_a: np.ndarray, err_b: np.ndarray) -> float:
    d = err_b - err_a
    return float(d.mean() / d.std(ddof=1))


def lins_ccc(x: np.ndarray, y: np.ndarray) -> float:
    mx, my = x.mean(), y.mean()
    return float(2 * np.mean((x - mx) * (y - my)) / (x.var() + y.var() + (mx - my) ** 2))


def agreement(ok: pd.DataFrame, meta: dict) -> dict:
    """RQ5 metrics of the five-model mean forecast F against the observed g, one point per independent
    effect: correlations with a permutation test, the random-effects-weighted calibration line, Lin's
    concordance, sign agreement and the AUC of the stated sign probability, 80% interval coverage, and
    between- and within-family correlations."""
    import statsmodels.api as sm
    from scipy import stats
    from sklearn.metrics import roc_auc_score
    x, y = ok["F"].to_numpy(), ok["g"].to_numpy()
    tau2 = float(meta["overall"]["tau2"])
    w = 1.0 / (ok["var_g"].to_numpy() + tau2)
    rng = np.random.default_rng(20261216)
    r = float(np.corrcoef(x, y)[0, 1])
    perm = np.array([np.corrcoef(rng.permutation(x), y)[0, 1] for _ in range(5000)])
    fit = sm.WLS(y, sm.add_constant(x), weights=w).fit()
    ci = fit.conf_int()
    rho, p_rho = stats.spearmanr(x, y)
    sign = float(np.mean(np.sign(x) == np.sign(y)))
    base = float(max(np.mean(y > 0), np.mean(y <= 0)))
    auc = float(roc_auc_score((y > 0).astype(int), ok["P"].to_numpy())) if ok["P"].notna().all() else None
    cover = float(np.mean((y >= ok["L80"].to_numpy()) & (y <= ok["H80"].to_numpy())))
    fm = ok.groupby("family_label").agg(F=("F", "mean"), g=("g", "mean"), k=("g", "size"))
    within = ok.assign(Fc=ok["F"] - ok.groupby("family_label")["F"].transform("mean"),
                       gc=ok["g"] - ok.groupby("family_label")["g"].transform("mean"))
    r_within = float(np.corrcoef(within["Fc"], within["gc"])[0, 1])
    r_between = float(np.corrcoef(fm["F"], fm["g"])[0, 1])
    fam_pooled = {k: v["estimate"] for k, v in meta["by_bias_family"].items()}
    fm["g_pooled"] = [fam_pooled.get(f, np.nan) for f in fm.index]
    rho_fam, p_fam = stats.spearmanr(fm["F"], fm["g_pooled"])
    return {"pearson_r": r, "pearson_perm_p": float((np.sum(np.abs(perm) >= abs(r)) + 1) / (len(perm) + 1)),
            "spearman_rho": float(rho), "spearman_p": float(p_rho),
            "slope": float(fit.params[1]), "slope_ci": [float(ci[1][0]), float(ci[1][1])],
            "intercept": float(fit.params[0]), "lins_ccc": lins_ccc(x, y),
            "sign_agreement": sign, "sign_base_rate": base, "sign_auc": auc, "coverage_80": cover,
            "pct_positive_forecasts": float(np.mean(x > 0)), "pct_positive_effects": float(np.mean(y > 0)),
            "within_family_r": r_within, "between_family_r": r_between, "n_families": int(len(fm)),
            "family_rank_rho": float(rho_fam), "family_rank_p": float(p_fam),
            "family_forecast_means": {k: float(v) for k, v in fm["F"].items()}}


def main() -> None:
    con = pd.read_csv(S18 / "07_effects_harmonised.csv").reset_index(drop=True)
    con["row_index"] = con.index
    agg = pd.read_csv(S18 / "07_effects_aggregated.csv")
    meta = json.loads((S18 / "08_meta_results.json").read_text())
    fam = meta["by_bias_family"]
    g_const = float(meta["overall"]["estimate"])

    eff = agg[KEY + ["first_author", "year", "family_label", "g", "var_g"]].copy()
    for mk in MODELS:
        p = FC / "outputs" / mk / "forecast_deliberative_r1.csv"
        c = FC / "outputs" / mk / "cache" / "forecast_deliberative_r1.jsonl"
        if p.exists():
            f = pd.read_csv(p)
            f = f[f["status"] == "ok"][["row_index", "g_hat", "p_positive", "g_low80", "g_high80"]]
        elif c.exists():        # a part still running: its cached answers
            f = pd.DataFrame([json.loads(x) for x in c.read_text().splitlines() if x.strip()])
            f = f[f["g_hat"].notna()][["row_index", "g_hat", "p_positive", "g_low80", "g_high80"]]
            f = f.drop_duplicates("row_index", keep="last")
        else:
            raise SystemExit(f"missing forecasts of {mk}: {p}")
        j = con[["row_index"] + KEY].merge(f, on="row_index", how="inner")
        m = j.groupby(KEY)[["g_hat", "p_positive", "g_low80", "g_high80"]].mean()
        m.columns = [f"F_{mk}", f"P_{mk}", f"L_{mk}", f"H_{mk}"]
        eff = eff.merge(m, left_on=KEY, right_index=True, how="left")
    cols = [f"F_{mk}" for mk in MODELS]
    eff["F"] = eff[cols].mean(axis=1, skipna=True)
    eff["n_models"] = eff[cols].notna().sum(axis=1)
    eff["P"] = eff[[f"P_{mk}" for mk in MODELS]].mean(axis=1, skipna=True) / 100.0
    eff["L80"] = eff[[f"L_{mk}" for mk in MODELS]].mean(axis=1, skipna=True)
    eff["H80"] = eff[[f"H_{mk}" for mk in MODELS]].mean(axis=1, skipna=True)
    lab = {v.get("label", k): v["estimate"] for k, v in fam.items()} if isinstance(fam, dict) else {}
    eff["B_fam"] = [float(fam[k]["estimate"]) if k in fam else np.nan for k in eff["bias_family"]]
    if eff["B_fam"].isna().any():
        eff["B_fam"] = eff["B_fam"].fillna(eff["family_label"].map(lab))
    eff["B_const"] = g_const
    ok = eff.dropna(subset=["F", "g", "B_fam"]).copy()
    y = ok["g"].to_numpy()

    def score(x: np.ndarray) -> dict:
        r = float(np.corrcoef(x, y)[0, 1])
        return {"r": r, "r_ci95": _boot_r(x, y), "mae": float(np.mean(np.abs(x - y)))}

    e_c = np.abs(ok["B_const"].to_numpy() - y)
    e_f = np.abs(ok["B_fam"].to_numpy() - y)
    out = {"n_contrasts": int(len(con)), "n_independent_effects": int(len(ok)),
           "baselines": {"constant_g": g_const, "mae_constant": float(e_c.mean()),
                         "family_g": {k: float(v["estimate"]) for k, v in fam.items()},
                         "mae_family": float(e_f.mean())},
           "five_model_mean": score(ok["F"].to_numpy()), "models": {}}
    e_F = np.abs(ok["F"].to_numpy() - y)
    out["five_model_mean"].update({"dz_vs_constant": _dz(e_F, e_c), "dz_vs_family": _dz(e_F, e_f)})
    for mk, label in MODELS.items():
        sub = ok.dropna(subset=[f"F_{mk}"])
        x = sub[f"F_{mk}"].to_numpy()
        yy = sub["g"].to_numpy()
        out["models"][mk] = {"label": label, "n": int(len(sub)), "r": float(np.corrcoef(x, yy)[0, 1]),
                             "mae": float(np.mean(np.abs(x - yy)))}
    pair = ok[cols].dropna()
    out["model_intercorrelation"] = {"min": float(pair.corr().where(~np.eye(5, dtype=bool)).min().min()),
                                     "max": float(pair.corr().where(~np.eye(5, dtype=bool)).max().max())}
    out["agreement"] = agreement(ok, meta)
    ok.to_csv(FC / "effects.csv", index=False)
    (FC / "reference_values.json").write_text(json.dumps(out, indent=2))
    fm = out["five_model_mean"]
    print(f"{out['n_independent_effects']} independent effects ({out['n_contrasts']} contrasts)")
    print(f"H1  five-model mean r = {fm['r']:.3f} [{fm['r_ci95'][0]:.3f}, {fm['r_ci95'][1]:.3f}]")
    print(f"H2  MAE F {fm['mae']:.3f}; constant ({g_const:.3f}) {out['baselines']['mae_constant']:.3f}; "
          f"family {out['baselines']['mae_family']:.3f}; d_z {fm['dz_vs_constant']:.2f} / {fm['dz_vs_family']:.2f}")
    ag = out["agreement"]
    print(f"    perm p {ag['pearson_perm_p']:.4f}; rho {ag['spearman_rho']:.3f}; slope {ag['slope']:.2f} "
          f"[{ag['slope_ci'][0]:.2f}, {ag['slope_ci'][1]:.2f}]; CCC {ag['lins_ccc']:.2f}; sign {ag['sign_agreement']:.2f} "
          f"(base {ag['sign_base_rate']:.2f}); AUC {ag['sign_auc']}; 80% coverage {ag['coverage_80']:.2f}; "
          f"within-family r {ag['within_family_r']:.2f}; between r {ag['between_family_r']:.2f}; "
          f"family rank rho {ag['family_rank_rho']:.2f} (p {ag['family_rank_p']:.3f})")
    for mk, v in out["models"].items():
        print(f"    {v['label']:22s} r = {v['r']:.3f}  MAE {v['mae']:.3f}  n {v['n']}")


if __name__ == "__main__":
    main()
