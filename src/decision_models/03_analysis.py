"""Stage 25 (supplementary comparison): structured decision models against the language-model map.

No network calls. Reads the five decision models' matrices and retest answers (01_score_matrix.py), their
forecasts of the benchmark (02_benchmark_forecasts.py) and the Stage 23 outputs of the five language
models, and reports for every decision model and for their mean:
  - agreement of the cells with the five-language-model map (Pearson r over the 61,662 cells, and the
    cluster-by-family profile in SD units);
  - test-retest agreement on the Stage 23 retest subsample (ICC(2,1), Pearson r);
  - the component model of the manuscript (Equation 1; nested random intercepts, the five-language-model
    component scores), as standardised coefficients with 95% intervals;
  - recovery of the 430 independent benchmark effects (Pearson r with a bootstrap interval, mean absolute
    error, the within-family correlation and the random-effects-weighted slope).
Writes outputs/results.json, outputs/results.md and the supplementary figure figS_decision_models.
Usage: python src/decision_models/03_analysis.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/reliability"))
from analysis.data_loader import load_taxonomy  # noqa: E402
import analysis.visualizations_v2 as vz  # noqa: E402

_spec = importlib.util.spec_from_file_location("leaf_analysis", ROOT / "src/reliability/10_leaf_analysis.py")
la = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(la)

S25 = ROOT / "src/review_stages/25_structured_decision_models/outputs"
S23 = ROOT / "src/review_stages/23_leaf_rescore"
S18 = ROOT / "src/review_stages/18_meta_analytic_calibration/outputs"
S22 = ROOT / "src/review_stages/22_full_rescore/outputs"
DIMS = ["V", "A", "C", "U", "S"]
KEY = ["study_key", "bias_family", "emotion_block"]

DM = {"jev": "Jev 1.14", "decider": "Decider V1.2", "luna_dec": "GPT-6 Luna Decisions",
      "gemini_dec": "Gemini Decision 1", "d13ultra": "d1.3-ultra"}
SLUG = {"typesafe/jev-1.14": "jev", "perplexity/pplx-decider-v1.2": "decider",
        "openai/gpt-6-luna-decisions": "luna_dec", "google/gemini-decision-1": "gemini_dec",
        "liquid/d1.3-ultra": "d13ultra"}
LM = {"v41flash": "DeepSeek V4.1 Flash", "haiku": "Claude Haiku 5.5", "luna": "GPT-6 Luna",
      "muse": "Muse Ember", "glm": "GLM-5.3 Flash"}
C_DM, C_LM = "#0f7c80", "#5b6270"
GREY, GRID = "#444444", "#e6e6e6"


def boot_r(x: np.ndarray, y: np.ndarray, n: int = 2000, seed: int = 20261216) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    rs = [np.corrcoef(x[i], y[i])[0, 1] for i in idx]
    return [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))]


def wls_slope(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    X = np.column_stack([np.ones_like(x), x])
    W = np.diag(w)
    b = np.linalg.solve(X.T @ W @ X, X.T @ W @ y)
    return float(b[1])


def load() -> dict:
    _, tax = load_taxonomy()
    meta = tax.set_index("leaf_bias")[["family", "cluster", "family_label"]]
    lm_mean = pd.read_csv(S23 / "analysis/matrices/five_model_mean.csv", index_col=0)
    leaves, emos = list(lm_mean.columns), list(lm_mean.index)
    lms = {k: pd.read_csv(S23 / f"analysis/matrices/{k}.csv", index_col=0).reindex(index=emos, columns=leaves)
           for k in LM}
    dms = {k: pd.read_csv(S25 / f"matrix/matrix_{k}.csv", index_col=0).reindex(index=emos, columns=leaves) for k in DM}
    dm_mean = sum(dms.values()) / len(dms)
    vac = pd.read_csv(S22 / "emotion_vacus_five_model_mean.csv").set_index("emotion")
    cl = pd.read_csv(ROOT / "src/review_stages/analysis_outputs/emotion_cluster_labels.csv").set_index("emotion")
    return {"meta": meta, "lm_mean": lm_mean, "lms": lms, "dms": dms, "dm_mean": dm_mean, "vac": vac,
            "clusters": cl["emotion_cluster"].reindex(emos), "leaves": leaves, "emotions": emos}


def cells(d: dict) -> dict:
    y = d["lm_mean"].to_numpy().ravel()
    out = {}
    for k, m in {**d["dms"], "decision_mean": d["dm_mean"]}.items():
        x = m.to_numpy().ravel()
        ok = np.isfinite(x) & np.isfinite(y)
        out[k] = {"n_cells": int(ok.sum()), "r_with_lm_mean": float(np.corrcoef(x[ok], y[ok])[0, 1]),
                  "sd": float(np.nanstd(x, ddof=1)), "mean": float(np.nanmean(x)),
                  "share_amplifying": float(np.mean(x[ok] > 0)), "n_distinct": int(len(np.unique(np.round(x[ok], 1))))}
    out["lm_mean"] = {"n_cells": int(np.isfinite(y).sum()), "sd": float(np.nanstd(y, ddof=1)),
                      "mean": float(np.nanmean(y)), "share_amplifying": float(np.mean(y[np.isfinite(y)] > 0))}
    # each language model against the mean of the other four, for reference
    for k in LM:
        others = sum(v for kk, v in d["lms"].items() if kk != k) / 4
        a, b = d["lms"][k].to_numpy().ravel(), others.to_numpy().ravel()
        ok = np.isfinite(a) & np.isfinite(b)
        out[f"lm_{k}"] = {"r_with_mean_of_other_four": float(np.corrcoef(a[ok], b[ok])[0, 1])}
    # cluster-by-family profiles in SD units of the language-model map
    sd = out["lm_mean"]["sd"]
    fam = d["meta"].loc[d["leaves"], "family"].values

    def prof(m: pd.DataFrame) -> pd.DataFrame:
        f = m.T.groupby(fam).mean().T
        return f.groupby(d["clusters"].values).mean() / sd
    p_lm, p_dm = prof(d["lm_mean"]), prof(d["dm_mean"])
    out["cluster_family_profile_r"] = float(np.corrcoef(p_lm.to_numpy().ravel(), p_dm.to_numpy().ravel())[0, 1])
    fam_lm, fam_dm = d["lm_mean"].T.groupby(fam).mean().T, d["dm_mean"].T.groupby(fam).mean().T
    out["emotion_family_r"] = float(np.corrcoef(fam_lm.to_numpy().ravel(), fam_dm.to_numpy().ravel())[0, 1])
    em_lm, em_dm = d["lm_mean"].mean(axis=1), d["dm_mean"].mean(axis=1)
    out["emotion_mean_r"] = float(np.corrcoef(em_lm, em_dm)[0, 1])
    return out


def retest(d: dict) -> dict:
    out, pairs_all = {}, []
    for k in DM:
        p = S25 / f"matrix/retest_{k}.jsonl"
        rows = [r for r in map(json.loads, p.read_text().splitlines()) if r.get("ok")]
        long = pd.DataFrame([{"emotion": r["emotion"], "leaf": lv, "v2": v} for r in rows
                             for lv, v in zip(r["leaves"], r["values"])])
        m = d["dms"][k]
        long["v1"] = [m.at[e, lv] if lv in m.columns and e in m.index else np.nan for e, lv in zip(long.emotion, long.leaf)]
        long = long.dropna()
        x = long[["v1", "v2"]].to_numpy()
        icc21, _ = la.icc_2(x)
        out[k] = {"n": int(len(long)), "icc21": icc21, "r": float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]),
                  "mean_abs_diff": float(np.mean(np.abs(x[:, 0] - x[:, 1])))}
        pairs_all.append(long.assign(model=k))
    allp = pd.concat(pairs_all)
    wide = allp.pivot_table(index=["emotion", "leaf"], columns="model", values=["v1", "v2"])
    wide = wide.dropna()
    v1, v2 = wide["v1"].mean(axis=1).to_numpy(), wide["v2"].mean(axis=1).to_numpy()
    icc21, _ = la.icc_2(np.column_stack([v1, v2]))
    out["decision_mean"] = {"n": int(len(wide)), "icc21": icc21, "r": float(np.corrcoef(v1, v2)[0, 1]),
                            "mean_abs_diff": float(np.mean(np.abs(v1 - v2)))}
    lmr = pd.read_csv(S23 / "analysis/tables/retest_instrument.csv").set_index("target")
    for k in list(LM) + ["five_model_mean"]:
        out[f"lm_{k}"] = {"n": int(lmr.at[k, "n"]), "icc21": float(lmr.at[k, "icc21"]), "r": float(lmr.at[k, "pearson_r"])}
    return out


def components(d: dict) -> dict:
    out = {}
    targets = {**{k: d["dms"][k] for k in DM}, "decision_mean": d["dm_mean"], "lm_mean": d["lm_mean"]}
    for k, Y in targets.items():
        r = la.main_model(Y, d["vac"], d["meta"][["family", "cluster"]], nonparametric=False)
        sdy = r["y_sd"]
        out[k] = {t: {"estimate": v["estimate"], "standardised": v["standardised"],
                      "ci_low": v["ci95"][0] / sdy, "ci_high": v["ci95"][1] / sdy, "se": v["se"], "p": v["p"]}
                  for t, v in r["fixed"].items()}
        out[k]["_variance_share"] = r["variance_share"]
    return out


def benchmark() -> tuple[dict, pd.DataFrame]:
    con = pd.read_csv(S18 / "07_effects_harmonised.csv").reset_index(drop=True)
    con["row"] = con.index
    fc = pd.read_csv(S25 / "benchmark/forecasts.csv")
    fc["m"] = fc["model"].map(SLUG)
    j = fc.merge(con[["row"] + KEY], on="row")
    w = j.pivot_table(index=KEY, columns="m", values="g_expected", aggfunc="mean")
    w["decision_mean"] = w[list(DM)].mean(axis=1)
    eff = pd.read_csv(S23 / "forecasts/effects.csv")
    agg = pd.read_csv(S18 / "07_effects_aggregated.csv")[KEY + ["n_analysis"]]
    eff = eff.merge(w, left_on=KEY, right_index=True, how="left").merge(agg, on=KEY, how="left")
    tau2 = float(json.loads((S18 / "08_meta_results.json").read_text())["overall"]["tau2"])
    y = eff["g"].to_numpy()
    wt = 1.0 / (eff["var_g"].to_numpy() + tau2)
    cols = list(DM) + ["decision_mean"] + [f"F_{k}" for k in LM] + ["F"]
    out = {}
    for c in cols:
        x = eff[c].to_numpy(dtype=float)
        ok = np.isfinite(x)
        dev_x = eff.loc[ok, c] - eff.loc[ok].groupby("family_label")[c].transform("mean")
        dev_y = eff.loc[ok, "g"] - eff.loc[ok].groupby("family_label")["g"].transform("mean")
        out[c] = {"n": int(ok.sum()), "r": float(np.corrcoef(x[ok], y[ok])[0, 1]), "r_ci95": boot_r(x[ok], y[ok]),
                  "mae": float(np.mean(np.abs(x[ok] - y[ok]))), "r_within_family": float(np.corrcoef(dev_x, dev_y)[0, 1]),
                  "slope": wls_slope(x[ok], y[ok], wt[ok]), "sd_forecast": float(np.std(x[ok], ddof=1))}
    ok = eff[["decision_mean", "F"]].notna().all(axis=1)
    out["r_decision_mean_with_lm_mean"] = float(np.corrcoef(eff.loc[ok, "decision_mean"], eff.loc[ok, "F"])[0, 1])
    return out, eff


def figure(d: dict, res: dict, eff: pd.DataFrame) -> None:
    plt.rcParams.update(vz._SANS_RC)
    fs, fst = 6.6, 7.3
    fig = plt.figure(figsize=(7.2, 8.6))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.62, left=0.17, right=0.985, top=0.965, bottom=0.06)

    def style(ax, title, letter, lx=-0.30):
        ax.set_title(title, fontsize=fst, loc="left", color=GREY)
        ax.tick_params(labelsize=fs)
        vz._despine(ax)
        ax.grid(lw=0.4, color=GRID, zorder=0)
        ax.set_axisbelow(True)
        vz._panel_label(ax, letter, x=lx, y=1.10)

    def note(ax, text, loc="upper left"):
        xy = {"upper left": (0.03, 0.97, "left", "top"), "lower right": (0.97, 0.04, "right", "bottom")}[loc]
        ax.text(xy[0], xy[1], text, transform=ax.transAxes, fontsize=fs - 0.3, ha=xy[2], va=xy[3], linespacing=1.3,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#b0b0b0", lw=0.5, alpha=0.92))

    sd = res["cells"]["lm_mean"]["sd"]
    # A: cells
    ax = fig.add_subplot(gs[0, 0])
    x = d["lm_mean"].to_numpy().ravel() / sd
    y = d["dm_mean"].to_numpy().ravel() / sd
    ok = np.isfinite(x) & np.isfinite(y)
    hb = ax.hexbin(x[ok], y[ok], gridsize=55, cmap="Greys", bins="log", mincnt=1, linewidths=0, zorder=2)
    lim = (-3.2, 4.6)
    ax.plot(lim, lim, color="#9a9a9a", lw=0.7, ls=":", zorder=3)
    b = np.polyfit(x[ok], y[ok], 1)
    ax.plot(lim, np.polyval(b, lim), color=C_DM, lw=1.4, zorder=4)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Language-model map (five-model mean), SD units", fontsize=fs)
    ax.set_ylabel("Decision-model map (five-model mean), SD units", fontsize=fs)
    c = res["cells"]
    note(ax, f"$r$ = {c['decision_mean']['r_with_lm_mean']:.2f} over {c['decision_mean']['n_cells']:,} cells\n"
             f"amplifying: {100 * c['decision_mean']['share_amplifying']:.1f}% against "
             f"{100 * c['lm_mean']['share_amplifying']:.1f}%\n"
             f"$SD$ {c['decision_mean']['sd']:.0f} against {c['lm_mean']['sd']:.0f} points")
    cb = fig.colorbar(hb, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("cells (log)", fontsize=fs - 0.5)
    cb.ax.tick_params(labelsize=fs - 1)
    style(ax, "Cells of the two maps", "A", lx=-0.36)

    # B: agreement per model
    ax = fig.add_subplot(gs[0, 1])
    rows = [(DM[k], c[k]["r_with_lm_mean"], C_DM, "o") for k in DM]
    rows += [("Decision-model mean", c["decision_mean"]["r_with_lm_mean"], C_DM, "D")]
    rows += [(LM[k], c[f"lm_{k}"]["r_with_mean_of_other_four"], C_LM, "o") for k in LM]
    for i, (lab, v, col, mk) in enumerate(rows[::-1]):
        ax.scatter(v, i, s=26 if mk == "D" else 18, color=col, marker=mk, zorder=3, ec="white", lw=0.5)
        ax.text(v + 0.012, i, f"{v:.2f}", fontsize=fs - 0.6, va="center", color=GREY)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=fs - 0.2)
    ax.set_xlim(0.3, 1.0)
    ax.axhline(len(LM) - 0.5, color="#cccccc", lw=0.6)
    ax.set_xlabel("Pearson $r$ over the 61,662 cells", fontsize=fs)
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", color=C_DM, ms=4, label="with language-model mean"),
                       Line2D([], [], marker="o", ls="none", color=C_LM, ms=4, label="with mean of other four")],
              fontsize=fs - 0.9, loc="lower left", frameon=True, framealpha=0.95, borderpad=0.3, handletextpad=0.3)
    style(ax, "Agreement with the language-model map", "B", lx=-0.62)

    # C: retest
    ax = fig.add_subplot(gs[1, 0])
    rt = res["retest"]
    rows = [(DM[k], rt[k]["icc21"], C_DM, "o") for k in DM] + [("Decision-model mean", rt["decision_mean"]["icc21"], C_DM, "D")]
    rows += [(LM[k], rt[f"lm_{k}"]["icc21"], C_LM, "o") for k in LM]
    rows += [("Language-model mean", rt["lm_five_model_mean"]["icc21"], C_LM, "D")]
    for i, (lab, v, col, mk) in enumerate(rows[::-1]):
        ax.scatter(v, i, s=26 if mk == "D" else 18, color=col, marker=mk, zorder=3, ec="white", lw=0.5)
        ax.text(v + 0.01, i, f"{v:.3f}" if v > 0.995 else f"{v:.2f}", fontsize=fs - 0.6, va="center", color=GREY)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=fs - 0.2)
    ax.axhline(len(LM) + 0.5, color="#cccccc", lw=0.6)
    ax.set_xlim(0.7, 1.07)
    ax.set_xlabel("ICC(2,1), retest subsample (4,541 cells per model)", fontsize=fs)
    style(ax, "Test-retest agreement", "C", lx=-0.62)

    # D: components
    ax = fig.add_subplot(gs[1, 1])
    cm = res["components"]
    for i, dim in enumerate(DIMS[::-1]):
        for off, key, col in ((0.14, "lm_mean", C_LM), (-0.14, "decision_mean", C_DM)):
            t = cm[key][dim]
            ax.plot([t["ci_low"], t["ci_high"]], [i + off, i + off], color=col, lw=1.6, solid_capstyle="round", zorder=3)
            ax.scatter(t["standardised"], i + off, s=22, color=col, ec="white", lw=0.5, zorder=4)
        ax.scatter([cm[k][dim]["standardised"] for k in DM], [i - 0.14] * len(DM), s=7, color=C_DM, alpha=0.45,
                   marker="|", zorder=2)
    ax.axvline(0, color="#333333", lw=0.6, ls="--")
    ax.set_yticks(range(len(DIMS)))
    ax.set_yticklabels([vz.DIM_LABELS[k] for k in DIMS[::-1]], fontsize=fs)
    ax.set_xlabel(r"$\beta^{*}$ (SD of the map per SD of the component)", fontsize=fs)
    ax.legend(handles=[Line2D([], [], color=C_LM, lw=1.6, marker="o", ms=3.5, label="language-model mean, 95% CI"),
                       Line2D([], [], color=C_DM, lw=1.6, marker="o", ms=3.5, label="decision-model mean, 95% CI"),
                       Line2D([], [], color=C_DM, ls="none", marker="|", ms=5, alpha=0.6, label="single decision models")],
              fontsize=fs - 0.9, loc="upper left", frameon=True, framealpha=0.95, borderpad=0.3, ncol=1)
    ax.set_ylim(-0.6, len(DIMS) + 0.75)
    style(ax, "Affective components (Equation 1)", "D", lx=-0.36)

    # E: benchmark scatter
    ax = fig.add_subplot(gs[2, 0])
    bm = res["benchmark"]
    xe, ye = eff["decision_mean"].to_numpy(), eff["g"].to_numpy()
    n = eff["n_analysis"].to_numpy(dtype=float)
    logn = np.log10(np.clip(np.nan_to_num(n, nan=np.nanmedian(n)), 10, None))
    sz = 1.5 + 9 * (logn - logn.min()) / max(logn.max() - logn.min(), 1e-9)
    ax.scatter(xe, ye, s=sz, color=C_DM, alpha=0.35, ec="none", zorder=3)
    tau2 = float(json.loads((S18 / "08_meta_results.json").read_text())["overall"]["tau2"])
    wt = 1.0 / (eff["var_g"].to_numpy() + tau2)
    X = np.column_stack([np.ones_like(xe), xe])
    bb = np.linalg.solve(X.T @ (wt[:, None] * X), X.T @ (wt * ye))
    gx = np.linspace(np.nanmin(xe), np.nanmax(xe), 50)
    ax.plot(gx, bb[0] + bb[1] * gx, color=C_DM, lw=1.8, zorder=4)
    lo, hi = -0.8, 1.0
    ax.plot([lo, hi], [lo, hi], color="#9a9a9a", lw=0.7, ls=":", zorder=2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(np.percentile(ye, 0.5) - 0.2, np.percentile(ye, 99.5) + 0.4)
    ax.axhline(0, color="#bbbbbb", lw=0.5)
    ax.axvline(0, color="#bbbbbb", lw=0.5)
    ax.set_xlabel("Forecast Hedges' $g$ (decision-model mean)", fontsize=fs)
    ax.set_ylabel("Observed Hedges' $g$", fontsize=fs)
    t = bm["decision_mean"]
    note(ax, f"$r$ = {t['r']:.2f} [{t['r_ci95'][0]:.2f}, {t['r_ci95'][1]:.2f}]; slope {t['slope']:.2f}\n"
             f"within families $r$ = {t['r_within_family']:.2f}; MAE {t['mae']:.3f}\n"
             f"{t['n']} effects; size: log $N$")
    style(ax, "Benchmark: forecast against observed effect", "E", lx=-0.36)

    # F: benchmark per model
    ax = fig.add_subplot(gs[2, 1])
    rows = [(DM[k], bm[k], C_DM, "o") for k in DM] + [("Decision-model mean", bm["decision_mean"], C_DM, "D")]
    rows += [(LM[k], bm[f"F_{k}"], C_LM, "o") for k in LM] + [("Language-model mean", bm["F"], C_LM, "D")]
    for i, (lab, t, col, mk) in enumerate(rows[::-1]):
        ax.plot(t["r_ci95"], [i, i], color=col, lw=1.0, alpha=0.6, zorder=2)
        ax.scatter(t["r"], i, s=26 if mk == "D" else 18, color=col, marker=mk, zorder=3, ec="white", lw=0.5)
        ax.text(1.02, i, f"{t['mae']:.3f}", transform=ax.get_yaxis_transform(), fontsize=fs - 0.6, va="center",
                color=GREY)
    ax.text(1.02, len(rows) - 0.3, "MAE", transform=ax.get_yaxis_transform(), fontsize=fs - 0.4, color=GREY)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=fs - 0.2)
    ax.axhline(len(LM) + 0.5, color="#cccccc", lw=0.6)
    ax.set_xlim(0.15, 0.65)
    ax.set_xlabel("Pearson $r$ with the observed $g$ (95% bootstrap CI)", fontsize=fs)
    style(ax, "Benchmark recovery per model", "F", lx=-0.62)

    out = ROOT / "paper/assets/figures"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figS_decision_models.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    d = load()
    res = {"models": DM, "language_models": LM, "cells": cells(d), "retest": retest(d), "components": components(d)}
    res["benchmark"], eff = benchmark()
    fc = pd.read_csv(S25 / "benchmark/forecasts.csv")
    res["cost_usd"] = {"benchmark": float(fc["cost"].sum())}
    for k in DM:
        p = S25 / f"matrix/{k}.jsonl"
        res["cost_usd"][f"matrix_{k}"] = float(sum((json.loads(x).get("cost") or 0) for x in p.read_text().splitlines()))
        p = S25 / f"matrix/retest_{k}.jsonl"
        res["cost_usd"][f"retest_{k}"] = float(sum((json.loads(x).get("cost") or 0) for x in p.read_text().splitlines()))
    (S25 / "results.json").write_text(json.dumps(res, indent=2))
    c, rt, cm, bm = res["cells"], res["retest"], res["components"], res["benchmark"]
    lines = ["# Stage 25: structured decision models against the language-model map", "",
             "| Model | r with language-model map | Retest ICC(2,1) | Benchmark r [95% CI] | MAE |",
             "| --- | ---: | ---: | --- | ---: |"]
    for k in list(DM) + ["decision_mean"]:
        name = DM.get(k, "Decision-model mean")
        b = bm[k]
        lines.append(f"| {name} | {c[k]['r_with_lm_mean']:.3f} | {rt[k]['icc21']:.3f} | {b['r']:.3f} "
                     f"[{b['r_ci95'][0]:.2f}, {b['r_ci95'][1]:.2f}] | {b['mae']:.3f} |")
    b = bm["F"]
    lines.append(f"| Language-model mean | | {rt['lm_five_model_mean']['icc21']:.3f} | {b['r']:.3f} "
                 f"[{b['r_ci95'][0]:.2f}, {b['r_ci95'][1]:.2f}] | {b['mae']:.3f} |")
    lines += ["", "Component coefficients (standardised, own SD), decision-model mean against language-model mean: " +
              "; ".join(f"{k} {cm['decision_mean'][k]['standardised']:+.2f} vs {cm['lm_mean'][k]['standardised']:+.2f}" for k in DIMS),
              f"Cluster-by-family profile r = {c['cluster_family_profile_r']:.3f}; emotion-by-family r = "
              f"{c['emotion_family_r']:.3f}; emotion means r = {c['emotion_mean_r']:.3f}; benchmark forecasts of the two "
              f"means r = {bm['r_decision_mean_with_lm_mean']:.3f}.",
              f"Cost USD: {sum(res['cost_usd'].values()):.2f} in total."]
    (S25 / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    figure(d, res, eff)


if __name__ == "__main__":
    main()
