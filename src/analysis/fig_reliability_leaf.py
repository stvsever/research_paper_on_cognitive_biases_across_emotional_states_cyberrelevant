"""Supplementary figure: reliability of the bias-level map (test-retest and cross-provider agreement).

Reads the Stage 23 outputs only (no new model calls):
  A  retest cells of the five-model mean, administration 1 against 2 (4,541 cells)
  B  ICC(2,1) and smallest detectable change per model and for the five-model mean
  C  ICC(2,1) of the five-model mean within each bias family
  D  conclusion-level retest: every fixed coefficient of Equation 1 in administration 1 against 2
  E  pairwise agreement of the five models over the 61,662 cells, with ICC(2,1) and ICC(2,5)
  F  component coefficients of every model with its own component ratings (95% CI)
Writes paper/assets/figures/figS_reliability.pdf and .png.
Usage: python src/analysis/fig_reliability_leaf.py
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
import analysis.visualizations_v2 as vz  # noqa: E402
from analysis.data_loader import load_taxonomy  # noqa: E402

_spec = importlib.util.spec_from_file_location("leaf_analysis", ROOT / "src/reliability/10_leaf_analysis.py")
la = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(la)

S23 = ROOT / "src/review_stages/23_leaf_rescore"
T = S23 / "analysis/tables"
LM = {"v41flash": "DeepSeek V4.1 Flash", "haiku": "Claude Haiku 5.5", "luna": "GPT-6 Luna",
      "muse": "Muse Ember", "glm": "GLM-5.3 Flash"}
MODEL_COL = {"v41flash": "#4c6ef5", "haiku": "#d9480f", "luna": "#2b8a3e", "muse": "#ae3ec9", "glm": "#e8590c",
             "five_model_mean": "#1f2a36"}
MODEL_COL["glm"] = "#c2255c"
DIMS = ["V", "A", "C", "U", "S"]
GREY, GRID = "#444444", "#e6e6e6"


def main() -> None:
    _, tax = load_taxonomy()
    meta = tax.set_index("leaf_bias")
    fam_lab = dict(vz.FAMILY_SHORT)
    fam_col = {f: vz.FAMILY_COLORS_CB[i] for i, f in enumerate(pd.unique(tax["family"]))}
    sd_all = float(np.nanstd(pd.read_csv(S23 / "analysis/matrices/five_model_mean.csv", index_col=0).to_numpy(), ddof=1))

    data = la.load_stage23(S23 / "outputs")
    m2 = la.leaf_meta(data)
    frames = {k: la.retest_frame(d, m2) for k, d in data.items() if k in LM}
    frames = {k: f for k, f in frames.items() if f is not None}
    mean_f = la.mean_retest_frame(frames)

    ri = pd.read_csv(T / "retest_instrument.csv").set_index("target")
    rf = pd.read_csv(T / "retest_by_family.csv")
    rc = pd.read_csv(T / "retest_conclusion.csv")
    coef = pd.read_csv(T / "main_model_coefficients.csv")
    res = json.loads((S23 / "analysis/leaf_results.json").read_text())
    ca = res["c_agreement"]

    plt.rcParams.update(vz._SANS_RC)
    fs, fst = 6.6, 7.3
    fig = plt.figure(figsize=(7.2, 8.4))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.58, left=0.14, right=0.985, top=0.965, bottom=0.06)

    def style(ax, title, letter, lx=-0.30, grid=True):
        ax.set_title(title, fontsize=fst, loc="left", color=GREY)
        ax.tick_params(labelsize=fs)
        vz._despine(ax)
        if grid:
            ax.grid(lw=0.4, color=GRID, zorder=0)
            ax.set_axisbelow(True)
        vz._panel_label(ax, letter, x=lx, y=1.10)

    def note(ax, text, loc="upper left"):
        xy = {"upper left": (0.03, 0.97, "left", "top"), "lower right": (0.97, 0.04, "right", "bottom")}[loc]
        ax.text(xy[0], xy[1], text, transform=ax.transAxes, fontsize=fs - 0.3, ha=xy[2], va=xy[3], linespacing=1.3,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#b0b0b0", lw=0.5, alpha=0.92))

    # A: retest cells of the five-model mean
    ax = fig.add_subplot(gs[0, 0])
    x, y = mean_f["x"].to_numpy() / sd_all, mean_f["y"].to_numpy() / sd_all
    ax.scatter(x, y, s=2.2, c=[fam_col.get(f, "#888888") for f in mean_f["family"]], alpha=0.35, ec="none", zorder=3)
    lim = (min(x.min(), y.min()) - 0.2, max(x.max(), y.max()) + 0.2)
    ax.plot(lim, lim, color="#555555", lw=0.7, ls=":", zorder=4)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Administration 1 (SD units)", fontsize=fs)
    ax.set_ylabel("Administration 2 (SD units)", fontsize=fs)
    r0 = ri.loc["five_model_mean"]
    note(ax, f"five-model mean, {int(r0['n']):,} cells\nICC(2,1) = {r0['icc21']:.3f}\n"
             f"SDC = {r0['sdc95'] / sd_all:.2f} SD; sign changes {100 * r0['sign_flip_share']:.1f}%\n"
             f"within-family deviations $r$ = {r0['leaf_deviation_r']:.2f}")
    style(ax, "Retest cells (colour: bias family)", "A", lx=-0.30)

    # B: ICC and SDC per model
    ax = fig.add_subplot(gs[0, 1])
    keys = list(LM) + ["five_model_mean"]
    labels = [LM.get(k, "Five-model mean") for k in keys]
    for i, k in enumerate(keys[::-1]):
        v = ri.loc[k]
        mk = "D" if k == "five_model_mean" else "o"
        ax.scatter(v["icc21"], i, s=30 if mk == "D" else 20, color=MODEL_COL[k], marker=mk, ec="white", lw=0.5, zorder=3)
        ax.text(v["icc21"] + 0.006, i + 0.05, f"{v['icc21']:.2f}", fontsize=fs - 0.6, va="center", color=GREY)
        ax.text(1.03, i, f"{v['sdc95'] / sd_all:.2f}", transform=ax.get_yaxis_transform(), fontsize=fs - 0.5,
                va="center", color=GREY)
    ax.text(1.03, len(keys) - 0.35, "SDC (SD)", transform=ax.get_yaxis_transform(), fontsize=fs - 0.5, color=GREY)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels(labels[::-1], fontsize=fs)
    ax.set_xlim(0.75, 1.0)
    ax.set_ylim(-0.6, len(keys) - 0.4)
    ax.set_xlabel("ICC(2,1), administration 1 against 2", fontsize=fs)
    style(ax, "Test-retest agreement per model", "B", lx=-0.62)

    # C: retest within families (five-model mean)
    ax = fig.add_subplot(gs[1, 0])
    f5 = rf[rf["target"] == "five_model_mean"].sort_values("icc21")
    singles = rf[rf["target"].isin(list(LM))]
    for i, r in enumerate(f5.itertuples()):
        s = singles[singles["family"] == r.family]
        ax.plot([s["icc21"].min(), s["icc21"].max()], [i, i], color=fam_col.get(r.family, "#888"), lw=1.2, alpha=0.35,
                solid_capstyle="round", zorder=2)
        ax.scatter(r.icc21, i, s=24, color=fam_col.get(r.family, "#888"), ec="white", lw=0.5, zorder=3)
        ax.text(1.01, i, f"{int(r.n_cells)}", transform=ax.get_yaxis_transform(), fontsize=fs - 0.6, va="center",
                color=GREY)
    ax.text(1.01, len(f5) - 0.3, "cells", transform=ax.get_yaxis_transform(), fontsize=fs - 0.6, color=GREY)
    ax.set_yticks(range(len(f5)))
    ax.set_yticklabels([fam_lab.get(f, f) for f in f5["family"]], fontsize=fs - 0.2)
    ax.set_xlim(0.6, 1.0)
    ax.set_xlabel("ICC(2,1) within the family (dot: five-model mean;\nbar: range of the single models)", fontsize=fs)
    style(ax, "Test-retest agreement per bias family", "C", lx=-0.62)

    # D: conclusion-level retest
    ax = fig.add_subplot(gs[1, 1])
    w = rc.pivot_table(index=["target", "term"], columns="administration", values="estimate").reset_index()
    a1, a2 = [c for c in w.columns if str(c).startswith("administration")][:2]
    for k in keys:
        s = w[(w["target"] == k) & (w["term"] != "intercept")]
        ax.scatter(s[a1], s[a2], s=26 if k == "five_model_mean" else 12, marker="D" if k == "five_model_mean" else "o",
                   color=MODEL_COL[k], ec="white", lw=0.4, zorder=4 if k == "five_model_mean" else 3, alpha=0.9)
    lim = (min(w[a1].min(), w[a2].min()) - 5, max(w.loc[w["term"] != "intercept", a1].max(), 60) + 5)
    ax.plot(lim, lim, color="#555555", lw=0.7, ls=":", zorder=2)
    ax.axhline(0, color="#bbbbbb", lw=0.5)
    ax.axvline(0, color="#bbbbbb", lw=0.5)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    for t, (xx, yy) in {"Arousal": (40, 55), "Control": (-60, -30), "Uncertainty": (-40, -12)}.items():
        pass
    m5 = w[(w["target"] == "five_model_mean") & (w["term"] != "intercept")]
    r_c = float(np.corrcoef(w.loc[w["term"] != "intercept", a1], w.loc[w["term"] != "intercept", a2])[0, 1])
    note(ax, f"component coefficients of Equation 1\n(points per SD), all models: $r$ = {r_c:.3f}\n"
             f"largest change, five-model mean: {np.max(np.abs(m5[a1] - m5[a2])):.1f} points", loc="upper left")
    ax.set_xlabel("Coefficient, administration 1", fontsize=fs)
    ax.set_ylabel("Coefficient, administration 2", fontsize=fs)
    ax.legend(handles=[Line2D([], [], marker="D" if k == "five_model_mean" else "o", ls="none", color=MODEL_COL[k], ms=3.4,
                              label=LM.get(k, "five-model mean")) for k in keys],
              fontsize=fs - 1.0, loc="lower right", frameon=True, framealpha=0.95, borderpad=0.3, handletextpad=0.2)
    style(ax, "Retest of the conclusions", "D", lx=-0.36)

    # E: pairwise agreement between the models
    ax = fig.add_subplot(gs[2, 0])
    pr = pd.DataFrame(ca["pairwise_r"]).loc[list(LM), list(LM)]
    M = pr.to_numpy().copy()
    np.fill_diagonal(M, np.nan)
    im = ax.imshow(M, cmap="Greys", vmin=0.55, vmax=0.85)
    for i, a in enumerate(LM):
        for j, b in enumerate(LM):
            if i == j:
                ax.text(j, i, f"{ca['r_with_mean_of_others'][a]:.2f}", ha="center", va="center", fontsize=fs - 0.6,
                        color=MODEL_COL[a], fontweight="bold")
            else:
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=fs - 0.6,
                        color="white" if M[i, j] > 0.70 else "#222222")
    ax.set_xticks(range(len(LM)))
    ax.set_yticks(range(len(LM)))
    short = {"v41flash": "DeepSeek", "haiku": "Haiku", "luna": "Luna", "muse": "Muse", "glm": "GLM"}
    ax.set_xticklabels([short[k] for k in LM], fontsize=fs - 0.2)
    ax.set_yticklabels([LM[k] for k in LM], fontsize=fs - 0.2)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Cross-provider agreement over 61,662 cells", fontsize=fst, loc="left", color=GREY)
    ax.text(0.0, -0.20, f"off-diagonal: pairwise $r$; diagonal: $r$ with the mean of the other four\n"
                        f"ICC(2,1) = {ca['icc21']:.2f}, ICC(2,5) = {ca['icc25']:.2f}; within-family deviations "
                        f"ICC(2,1) = {ca['icc21_leaf_deviations']:.2f}",
            transform=ax.transAxes, fontsize=fs - 0.5, va="top", color=GREY)
    vz._panel_label(ax, "E", x=-0.62, y=1.10)

    # F: component coefficients per model, own component ratings
    ax = fig.add_subplot(gs[2, 1])
    c5 = coef[coef["term"].isin(DIMS)]
    offs = np.linspace(-0.30, 0.30, len(keys))
    for i, dim in enumerate(DIMS[::-1]):
        for o, k in zip(offs, keys):
            r = c5[(c5["target"] == k) & (c5["term"] == dim)].iloc[0]
            sdy = r["estimate"] / r["standardised"] if r["standardised"] else np.nan
            lo, hi = r["ci_low"] / sdy, r["ci_high"] / sdy
            mk = "D" if k == "five_model_mean" else "o"
            ax.plot([lo, hi], [i + o, i + o], color=MODEL_COL[k], lw=1.0, zorder=2)
            ax.scatter(r["standardised"], i + o, s=16 if mk == "D" else 10, marker=mk, color=MODEL_COL[k], zorder=3,
                       ec="white", lw=0.3)
        vals = c5[(c5["term"] == dim) & (c5["target"].isin(list(LM)))]["standardised"]
        ax.text(1.02, i, f"{vals.min():+.2f} to {vals.max():+.2f}", transform=ax.get_yaxis_transform(),
                fontsize=fs - 0.7, va="center", color=GREY)
    ax.text(1.02, len(DIMS) - 0.35, "range, single models", transform=ax.get_yaxis_transform(), fontsize=fs - 0.7,
            color=GREY)
    ax.axvline(0, color="#333333", lw=0.6, ls="--")
    ax.set_yticks(range(len(DIMS)))
    ax.set_yticklabels([vz.DIM_LABELS[k] for k in DIMS[::-1]], fontsize=fs)
    ax.set_ylim(-0.6, len(DIMS) - 0.4)
    ax.set_xlabel(r"$\beta^{*}$ per model, own component ratings (95% CI)", fontsize=fs)
    style(ax, "The component structure in every model", "F", lx=-0.36)

    out = ROOT / "paper/assets/figures"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figS_reliability.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved figS_reliability; conclusion r", round(r_c, 4))


if __name__ == "__main__":
    main()
