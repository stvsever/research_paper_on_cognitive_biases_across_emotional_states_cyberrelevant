"""Stage 22.3 - analysis of the full rescore.

Cross-provider agreement on the complete 239 x 11 matrix, conclusion-level replication per coder,
forecast validity per coder and for the five-model ensemble, forecast retest per coder, and the
estimator check (probability-weighted readout against the five-sample mean on the primary coder).
No network calls.

    python3 src/reliability/08_full_rescore_analysis.py

Run after 07_promote_full_rescore.py and src/meta_analysis/10_calibrate_ecbss.py (criterion file).
Output: src/review_stages/22_full_rescore/analysis/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/reliability"))
import _lib as rl  # noqa: E402

CFG = yaml.safe_load((ROOT / "src/reliability/settings/full_rescore.yaml").read_text())
S22 = ROOT / "src/review_stages/22_full_rescore"
OUT_DIR, AN = S22 / "outputs", S22 / "analysis"
MA_OUT = ROOT / "src/review_stages/18_meta_analytic_calibration/outputs"
DIMS = rl.DIMS
FAMS = list(rl.BIAS_FAMILY_DESCRIPTIONS)
KEYCOLS = ["study_key", "family_key", "emotion_block"]


def icc_2(x: np.ndarray) -> tuple[float, float]:
    """ICC(2,1) and ICC(2,k) for an n x k matrix without missing values (Shrout and Fleiss, 1979)."""
    n, k = x.shape
    gm = x.mean()
    ssr = k * ((x.mean(1) - gm) ** 2).sum()
    ssc = n * ((x.mean(0) - gm) ** 2).sum()
    sse = ((x - gm) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    return (float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)),
            float((msr - mse) / (msr + (msc - mse) / n)))


def kripp_interval(x: np.ndarray) -> float:
    """Krippendorff's alpha, interval metric, no missing values (closed form of the pairwise means)."""
    n_all, k = x.size, x.shape[1]
    d_o = np.mean(2 * x.var(axis=1) * k / (k - 1))
    d_e = 2 * x.ravel().var() * n_all / (n_all - 1)
    return float(1 - d_o / d_e)


def std_coefs(ecb: pd.DataFrame, vac: pd.DataFrame) -> dict[str, float]:
    """Standardised coefficients of ECBSS on V-A-C-U-S with family fixed effects (OLS)."""
    long = ecb.stack().rename("y").reset_index()
    long.columns = ["emotion", "family", "y"]
    long = long.merge(vac[["emotion"] + DIMS], on="emotion")
    z = lambda s: (s - s.mean()) / s.std(ddof=0)  # noqa: E731
    long["y"] = z(long["y"])
    for d in DIMS:
        long[d] = z(long[d].astype(float))
    fam = pd.get_dummies(long["family"], drop_first=True, dtype=float)
    X = np.column_stack([np.ones(len(long)), long[DIMS].values, fam.values])
    beta, *_ = np.linalg.lstsq(X, long["y"].values, rcond=None)
    return {d: float(b) for d, b in zip(DIMS, beta[1:6])}


def rl_wls(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    """Weighted least-squares slope of y on x with its 95% interval (t reference, n - 2 df)."""
    X = np.column_stack([np.ones(len(x)), x])
    W = w / w.sum() * len(w)
    XtWX_inv = np.linalg.inv(X.T @ (X * W[:, None]))
    beta = XtWX_inv @ X.T @ (W * y)
    resid = y - X @ beta
    s2 = float((W * resid ** 2).sum() / (len(x) - 2))
    se = float(np.sqrt(s2 * XtWX_inv[1, 1]))
    tc = float(stats.t.ppf(0.975, len(x) - 2))
    return {"slope": float(beta[1]), "se": se, "ci": [float(beta[1] - tc * se), float(beta[1] + tc * se)]}


def _boot_r(x: np.ndarray, y: np.ndarray, rng, n: int = 2000) -> list[float]:
    rs = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        rs.append(stats.pearsonr(x[i], y[i])[0])
    return [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))]


def _ledger() -> pd.DataFrame:
    p = OUT_DIR / "spend_ledger.jsonl"
    return pd.DataFrame([json.loads(x) for x in p.read_text().splitlines() if x.strip()]) if p.exists() else pd.DataFrame()


def _cost_actual(led: pd.DataFrame, label: dict, res: dict) -> None:
    """Plan against actual spend per model and task (plan/cost_actual.md), and the cost of re-scoring one family."""
    plan = json.loads((S22 / "plan/cost_plan.json").read_text())
    pt = pd.read_csv(S22 / "plan/cost_plan_by_task.csv")
    act = led.groupby(["model", "task"]).agg(calls=("usd", "size"), usd=("usd", "sum")).reset_index()
    rows = []
    for m in plan["by_model"]:
        a = act[act["model"] == m["model"]]
        rows.append({"model": label.get(m["model"], m["model"]), "calls_planned": int(m["calls"]),
                     "calls_made": int(a["calls"].sum()), "usd_planned": m["usd"], "usd_spent": float(a["usd"].sum())})
    df = pd.DataFrame(rows)
    tot = df[["calls_planned", "calls_made", "usd_planned", "usd_spent"]].sum()
    fam = act[act["task"] == "ecbss"].copy()
    adm = {m["key"]: int(m.get("administrations", 1)) for m in CFG["models"]}
    per_family = float(sum(r.usd / CFG["families"] / adm.get(r.model, 1) for r in fam.itertuples()))
    res["cost_actual"] = {"by_model": rows, "total_usd": float(tot["usd_spent"]), "planned_usd": float(tot["usd_planned"]),
                          "rescore_one_family_all_five_models_one_administration_usd": per_family}
    L = ["# Stage 22: planned against actual cost", "",
         "Calls made include retries; the plan counts one call per item (k calls for a five-sample item).", "",
         "| Model | Calls planned | Calls made | USD planned | USD spent |", "| --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        L.append(f"| {r['model']} | {r['calls_planned']:,} | {r['calls_made']:,} | {r['usd_planned']:.2f} | {r['usd_spent']:.2f} |")
    L.append(f"| **Total** | **{int(tot['calls_planned']):,}** | **{int(tot['calls_made']):,}** | **{tot['usd_planned']:.2f}** | **{tot['usd_spent']:.2f}** |")
    L += ["", f"Re-scoring one bias family with all five models (one administration, ECBSS cells only): about USD {per_family:.2f}.",
          "Forecasts are per contrast and do not change when a family's leaf list changes.", ""]
    (S22 / "plan/cost_actual.md").write_text("\n".join(L))


def main() -> None:
    AN.mkdir(parents=True, exist_ok=True)
    emotions = sorted(rl.load_emotion_lexicon(), key=str.lower)
    models = [m for m in CFG["models"] if (OUT_DIR / m["key"] / "a1" / "ecbss_direct.csv").exists()]
    keys = [m["key"] for m in models]
    label = {m["key"]: m["label"] for m in CFG["models"]}
    prim = keys[0]
    mats = {k: pd.read_csv(OUT_DIR / k / "a1/ecbss_direct.csv", index_col="emotion").reindex(index=emotions, columns=FAMS)
            for k in keys}
    vacs = {k: pd.read_csv(OUT_DIR / k / "a1/emotion_vacus.csv") for k in keys}
    X = np.column_stack([mats[k].values.ravel() for k in keys])
    ok = np.isfinite(X).all(1)
    X = X[ok]
    res: dict = {"n_cells": int(ok.sum()), "raters": keys, "labels": [label[k] for k in keys],
                 "readout": {m["key"]: m["scoring"]["readout"] for m in models}}
    res["icc21_all"], res["icc2k_all"] = icc_2(X)
    res["kripp_alpha_interval_all"] = kripp_interval(X)
    if X.shape[1] > 2:
        res["icc21_cross_provider"], res["icc2k_cross_provider"] = icc_2(X[:, 1:])
    per = {}
    for j, k in enumerate(keys):
        x = X[:, j]
        others = np.delete(X, j, axis=1).mean(1)
        nz = (x != 0) & (X[:, 0] != 0)
        per[k] = {"label": label[k], "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
                  "pct_amplifying": float((x > 0).mean() * 100),
                  "r_with_primary": float(stats.pearsonr(x, X[:, 0])[0]),
                  "icc21_with_primary": icc_2(np.column_stack([x, X[:, 0]]))[0],
                  "mae_to_primary": float(np.abs(x - X[:, 0]).mean()),
                  "sign_agreement_with_primary": float((np.sign(x[nz]) == np.sign(X[nz, 0])).mean() * 100),
                  "r_with_mean_of_others": float(stats.pearsonr(x, others)[0]),
                  "n_distinct_values": int(len(np.unique(np.round(x, 1)))),
                  "pct_multiple_of_50": float(np.mean(np.isclose(x % 50, 0)) * 100)}
    res["per_rater"] = per
    # sensitivity: the plain five-sample mean instead of the pre-specified sign-conditioned mean
    plain = {}
    for k in keys:
        raw = pd.read_csv(OUT_DIR / k / "a1/ecbss_raw.csv")
        if "ecbss_mean_all" in raw:
            plain[k] = raw.pivot_table(index="emotion", columns="family_key", values="ecbss_mean_all").reindex(
                index=emotions, columns=FAMS).values.ravel()[ok]
    if plain:
        Xp = np.column_stack([plain.get(k, X[:, j]) for j, k in enumerate(keys)])
        res["sensitivity_plain_mean"] = {
            "icc21_all": icc_2(Xp)[0], "icc2k_all": icc_2(Xp)[1],
            "r_with_primary": {k: float(stats.pearsonr(Xp[:, j], Xp[:, 0])[0]) for j, k in enumerate(keys)}}
    res["pairwise_r"] = pd.DataFrame(np.corrcoef(X.T), index=keys, columns=keys).round(4).to_dict()
    off = np.corrcoef(X.T)[np.triu_indices(len(keys), 1)]
    res["pairwise_r_range"] = [float(off.min()), float(off.max())] if len(off) else []
    fam_means = pd.DataFrame({k: mats[k].mean(0) for k in keys})
    emo_means = pd.DataFrame({k: mats[k].mean(1) for k in keys})
    res["family_mean_rank_rho_with_primary"] = {k: float(stats.spearmanr(fam_means[k], fam_means[prim])[0]) for k in keys}
    res["emotion_mean_r_with_primary"] = {k: float(stats.pearsonr(emo_means[k], emo_means[prim])[0]) for k in keys}
    res["family_means"] = fam_means.round(1).to_dict()
    coefs = {k: std_coefs(mats[k], vacs[k]) for k in keys}
    res["std_coefficients"] = coefs
    cdf = pd.DataFrame(coefs)
    res["coefficient_sign_agreement_with_primary"] = {k: int((np.sign(cdf[k]) == np.sign(cdf[prim])).sum()) for k in keys}
    res["coefficient_profile_r_with_primary"] = {k: float(stats.pearsonr(cdf[k], cdf[prim])[0]) for k in keys}
    res["sign_pattern"] = {d: {k: ("+" if coefs[k][d] > 0 else "-") for k in keys} for d in DIMS}
    vac_icc = {}
    for d in DIMS:
        M = np.column_stack([vacs[k].set_index("emotion").reindex(emotions)[d].astype(float).values for k in keys])
        M = M[np.isfinite(M).all(1)]
        vac_icc[d] = icc_2(M)[0] if M.shape[1] > 1 else float("nan")
    res["vacus_icc21"] = vac_icc

    # forecasts: per coder composite (mean of the deliberative administrations), effect level
    crit = pd.read_csv(MA_OUT / "10_criterion_effect.csv").set_index(KEYCOLS)
    y = crit["g_obs"]
    comp, retest, status = {}, {}, {}
    for m in models:
        reps = int(m["forecasts"]["regimes"].get("deliberative", 0))
        files = [OUT_DIR / m["key"] / f"forecast_deliberative_r{r}.csv" for r in range(1, reps + 1)]
        files = [f for f in files if f.exists()]
        if not files:
            continue
        frames = [pd.read_csv(f) for f in files]
        status[m["key"]] = {"n_ok": [int((f["status"] == "ok").sum()) for f in frames], "n": int(len(frames[0]))}
        wide = pd.concat([f.set_index("row_index")["g_hat"].where(f.set_index("row_index")["status"] == "ok")
                          .rename(f"r{i + 1}") for i, f in enumerate(frames)], axis=1)
        if wide.shape[1] > 1:
            w = wide.dropna()
            retest[m["key"]] = {"icc21": icc_2(w.values)[0], "icc2k": icc_2(w.values)[1], "n": int(len(w))}
        base = frames[0].set_index("row_index")[["study_key", "bias_family", "emotion_block"]].rename(columns={"bias_family": "family_key"})
        base["g"] = wide.mean(1)
        comp[m["key"]] = base.dropna().groupby(KEYCOLS)["g"].mean()
    F = pd.DataFrame(comp).reindex(crit.index)
    eligible = [k for k in F.columns if min(status[k]["n_ok"]) >= 0.9 * status[k]["n"]]
    if len(eligible) > 1:
        F["ensemble"] = F[eligible].mean(1, skipna=False)
    rng = np.random.default_rng(20261212)
    # Random-effects weights 1/(v_i + tau^2), as for the primary forecast (protocol Section 7.2):
    # the slope of observed on forecast is reported weighted, so that the panel slopes are on
    # the same footing as the primary composite's; r, rho and MAE stay unweighted.
    wts = 1.0 / (crit["var_obs"] + crit["tau2_level"])
    val = {}
    for c in F.columns:
        d = pd.concat([F[c], y, wts.rename("w")], axis=1).dropna()
        x, yy, ww = d.iloc[:, 0].values, d.iloc[:, 1].values, d["w"].values
        wfit = rl_wls(x, yy, ww)
        val[c] = {"n": int(len(d)), "pearson_r": float(stats.pearsonr(x, yy)[0]), "r_ci95": _boot_r(x, yy, rng),
                  "spearman_rho": float(stats.spearmanr(x, yy)[0]), "mae": float(np.abs(x - yy).mean()),
                  "slope_obs_on_pred": float(np.polyfit(x, yy, 1)[0]),
                  "slope_obs_on_pred_weighted": wfit["slope"], "slope_weighted_ci95": wfit["ci"],
                  "mean_pred": float(x.mean()), "sd_pred": float(x.std(ddof=1)),
                  "mean_obs": float(yy.mean()), "sd_obs": float(yy.std(ddof=1))}
    # Ensemble against the primary composite on the same effects: paired bootstrap of the
    # differences in r, weighted slope and MAE (4,000 resamples of effects).
    if "ensemble" in F.columns:
        d = pd.concat([F[prim], F["ensemble"], y, wts.rename("w")], axis=1).dropna()
        xp, xe, yy, ww = (d.iloc[:, i].values for i in range(4))
        rng_b = np.random.default_rng(3)
        dr, ds, dm = [], [], []
        for _ in range(4000):
            i = rng_b.integers(0, len(d), len(d))
            dr.append(stats.pearsonr(xe[i], yy[i])[0] - stats.pearsonr(xp[i], yy[i])[0])
            ds.append(rl_wls(xe[i], yy[i], ww[i])["slope"] - rl_wls(xp[i], yy[i], ww[i])["slope"])
            dm.append(np.abs(xe[i] - yy[i]).mean() - np.abs(xp[i] - yy[i]).mean())
        pct = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
        res["ensemble_vs_primary"] = {
            "n": int(len(d)),
            "r_difference": float(stats.pearsonr(xe, yy)[0] - stats.pearsonr(xp, yy)[0]), "r_difference_ci95": pct(dr),
            "weighted_slope_difference": float(rl_wls(xe, yy, ww)["slope"] - rl_wls(xp, yy, ww)["slope"]),
            "weighted_slope_difference_ci95": pct(ds),
            "mae_difference": float(np.abs(xe - yy).mean() - np.abs(xp - yy).mean()), "mae_difference_ci95": pct(dm),
            "sd_pred": {"primary": float(xp.std(ddof=1)), "ensemble": float(xe.std(ddof=1))},
            "note": "ensemble minus primary composite; paired bootstrap over effects (4,000 resamples, seed 3)"}
    if "g_delib_mean" in crit:
        d = pd.concat([F[prim], crit["g_delib_mean"]], axis=1).dropna()
        res["primary_composite_matches_criterion_file"] = float(np.abs(d.iloc[:, 0] - d.iloc[:, 1]).max())
    res["forecast_validity"] = val
    res["forecast_ensemble_members"] = eligible
    res["forecast_call_status"] = status
    res["forecast_retest"] = retest
    res["forecast_intercorrelation"] = F.drop(columns=[c for c in ["ensemble"] if c in F]).corr().round(3).to_dict()
    F.reset_index().to_csv(AN / "forecast_effect_level.csv", index=False)

    # estimator check on the primary coder
    ec_path = OUT_DIR / prim / "estimator_check.csv"
    if ec_path.exists():
        ec = pd.read_csv(ec_path)
        ec = ec[ec["status"] == "ok"]
        raw = pd.read_csv(OUT_DIR / prim / "a1/ecbss_raw.csv").set_index(["emotion", "family_key"])
        j = ec.set_index(["emotion", "family_key"]).join(raw[["ecbss", "ecbss_stated", "p_sign"]], rsuffix="_readout")
        a, b = j["ecbss"].values, j["ecbss_readout"].values
        res["estimator_check"] = {
            "n_cells": int(len(j)), "k": int(CFG["models"][0]["estimator_check"]["k"]),
            "r_sample_mean_vs_readout": float(stats.pearsonr(a, b)[0]),
            "icc21_sample_mean_vs_readout": icc_2(np.column_stack([a, b]))[0],
            "mae": float(np.abs(a - b).mean()), "median_abs_diff": float(np.median(np.abs(a - b))),
            "mean_diff_sample_minus_readout": float((a - b).mean()),
            "sign_agreement_pct": float((np.sign(a) == np.sign(b)).mean() * 100),
            "r_plain_mean_vs_readout": float(stats.pearsonr(j["ecbss_mean_all"].values, b)[0]),
            "r_readout_vs_stated": float(stats.pearsonr(b, j["ecbss_stated"].values)[0]),
            "r_sample_mean_vs_stated": float(stats.pearsonr(a, j["ecbss_stated"].values)[0]),
            "mae_where_p_sign_below_0_8": float(np.abs(a - b)[j["p_sign"].values < 0.8].mean())
            if (j["p_sign"].values < 0.8).any() else None,
            "n_p_sign_below_0_8": int((j["p_sign"].values < 0.8).sum())}

    led = _ledger()
    if len(led):
        res["spend_usd"] = {k: round(float(v), 4) for k, v in led.groupby("model")["usd"].sum().items()}
        res["spend_usd_total"] = round(float(led["usd"].sum()), 4)
        res["calls"] = {k: int(v) for k, v in led.groupby("model").size().items()}
        _cost_actual(led, label, res)
    (AN / "panel_results.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({k: res[k] for k in ["n_cells", "raters", "icc21_all", "icc2k_all", "kripp_alpha_interval_all"]}, indent=2))
    print("per rater r with primary:", {k: round(v["r_with_primary"], 3) for k, v in per.items()})
    print("coefficients:", pd.DataFrame(coefs).round(3).to_string())
    print("forecast validity (r, r CI, unweighted slope, weighted slope [CI]):",
          {k: (round(v["pearson_r"], 3), [round(x, 2) for x in v["r_ci95"]], round(v["slope_obs_on_pred"], 2),
               round(v["slope_obs_on_pred_weighted"], 2), [round(x, 2) for x in v["slope_weighted_ci95"]])
           for k, v in val.items()})
    if "ensemble_vs_primary" in res:
        print("ensemble vs primary:", res["ensemble_vs_primary"])
    if "estimator_check" in res:
        print("estimator check:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["estimator_check"].items()})


if __name__ == "__main__":
    main()
