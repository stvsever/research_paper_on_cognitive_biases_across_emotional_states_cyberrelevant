"""
visualizations_meta.py - Publication figures for the meta-analytic calibration
benchmark (Stage 18) and the test-retest reliability assessment (Stage 19).

Style conventions are inherited from visualizations_v2: left-aligned bold titles
and italic notes live in the LaTeX caption rather than inside the artwork, panel
labels are bold upper-case letters, panels carry short descriptive subtitles,
and every figure is written as PDF + PNG at 300 dpi.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats

from analysis.visualizations_v2 import (
    FIG_DIR, ECBSS_CMAP, CLUSTER_COLORS, FAMILY_COLORS, DIM_COLORS, DIM_LABELS,
    CLUSTER_LABELS, FAMILY_SHORT, _save, _panel_label, _despine, _sig_marker,
)

ROOT = Path(__file__).resolve().parents[2]
MA_OUT = ROOT / "src/review_stages/18_meta_analytic_calibration/outputs"
REL_OUT = ROOT / "src/review_stages/19_reliability_test_retest/outputs"

INK = "#1a1a1a"
GRID = "#d9d9d9"
AMP = "#c0392b"
ATT = "#1a6fa3"
NEUT = "#7f8c8d"
ACCENT = "#6a3d9a"


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _fmt_p(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "n.s."
    return "p < .001" if p < 0.001 else f"p = {p:.3f}".replace("0.", ".")


def _annot(ax, text, loc="upper left", fontsize=7.2, pad=0.35):
    xy = {"upper left": (0.03, 0.97, "left", "top"),
          "lower right": (0.97, 0.04, "right", "bottom"),
          "upper right": (0.97, 0.97, "right", "top"),
          "lower left": (0.03, 0.04, "left", "bottom")}[loc]
    ax.text(xy[0], xy[1], text, transform=ax.transAxes, fontsize=fontsize,
            ha=xy[2], va=xy[3], linespacing=1.35,
            bbox=dict(boxstyle=f"round,pad={pad}", fc="white", ec="#b0b0b0", lw=0.5, alpha=0.92))


_ROUTE_LABEL = {
    "europepmc_xml": "Europe PMC",
    "pmc_efetch": "PMC",
    "unpaywall_pdf": "OA PDF",
    "unpaywall_html": "OA HTML",
    "cache": "cached",
}


# ════════════════════════════════════════════════════════════════════════════
# MAIN FIGURE: meta-analytic benchmark and calibration (six panels)
# ════════════════════════════════════════════════════════════════════════════

TRACK_STYLE = {
    "forced": {"color": "#4a6fa5", "marker": "o", "label": "Forcibly-operationalised (matrix cell)"},
    "rp": {"color": "#c9651f", "marker": "^", "label": "Resolution-preserved (per-contrast forecast)"},
}
EMP = "#2e7d5b"
COHEN_BANDS = [(0.0, 0.2, "#fbfbfb", "negligible"), (0.2, 0.5, "#fdf1ee", "small"),
               (0.5, 0.8, "#fbdfd7", "medium"), (0.8, 3.0, "#f7c6b8", "large")]


def _wls_line(x, y, w, ax, color, lw=2.0, zorder=5, pad=0.03, ls="-"):
    """Inverse-variance-weighted line with a 95% band, returned for legends."""
    import statsmodels.api as sm
    fit = sm.WLS(y, sm.add_constant(x), weights=w).fit()
    gx = np.linspace(x.min() - pad, x.max() + pad, 120)
    gy = fit.params[0] + fit.params[1] * gx
    resid = y - (fit.params[0] + fit.params[1] * x)
    s_e = np.sqrt(np.sum(w * resid ** 2) / max(len(x) - 2, 1) / np.mean(w))
    band = 1.96 * s_e * np.sqrt(1 / len(x) + (gx - x.mean()) ** 2 / max(np.sum((x - x.mean()) ** 2), 1e-9))
    ax.fill_between(gx, gy - band, gy + band, color=color, alpha=0.12, lw=0, zorder=zorder - 4)
    ax.plot(gx, gy, color=color, lw=lw, ls=ls, zorder=zorder)
    return fit


def fig4_meta_calibration() -> None:
    meta = _load(MA_OUT / "08_meta_results.json")
    cal = _load(MA_OUT / "10_calibration_results.json")
    agg = pd.read_csv(MA_OUT / "07_effects_aggregated.csv")
    eff = pd.read_csv(MA_OUT / "10_criterion_effect.csv")
    raw_mat = pd.read_csv(ROOT / "src/review_stages/analysis_outputs/ecbss_direct.csv", index_col="emotion")
    a = cal["calibration_applied"]["intercept"]
    b = cal["calibration_applied"]["slope_d_per_1000_ecbss"]
    rp_key = "effect_resolution_preserved"
    rp_col = cal.get("primary_resolution_preserved_column", "g_delib")
    has_rp = rp_key in cal and rp_col in eff.columns
    stF = cal["effect_forced"]
    stR = cal.get(rp_key, {})
    ov = meta["overall"]

    fig = plt.figure(figsize=(10.4, 12.2))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.36, wspace=0.34,
                           height_ratios=[1.08, 1.0, 1.0],
                           left=0.10, right=0.975, top=0.965, bottom=0.045)

    # ── A: forest plot over the raw effect distribution ─────────────────────
    axA = fig.add_subplot(gs[0, 0])
    _panel_label(axA, "A", x=-0.40, y=1.06)
    axA.set_title("Pooled empirical effect by bias family", fontsize=9, loc="left", pad=6)
    fam = pd.DataFrame(meta["by_bias_family"]).T
    fam.index.name = "family"
    fam = fam.reset_index().sort_values("estimate")
    order = list(fam["family"])
    rng = np.random.default_rng(7)
    wmax = 1.0 / np.sqrt(max(agg["var_g"].min(), 1e-4))
    for i, f in enumerate(order):
        raw = agg[agg["family_label"] == f]
        if len(raw):
            jitter = rng.uniform(-0.22, 0.22, len(raw))
            ss = 3.0 + 18.0 * (1.0 / np.sqrt(np.maximum(raw["var_g"].values, 1e-4))) / wmax
            axA.scatter(raw["g"], i + jitter, s=np.clip(ss, 3.0, 22.0), color="#aab8c8",
                        alpha=0.65, ec="none", zorder=2)
            axA.plot([raw["g"].median()] * 2, [i - 0.32, i + 0.32], color="#4a4a4a",
                     lw=1.0, ls=(0, (2.2, 1.5)), zorder=3)
    for i, r in enumerate(fam.itertuples()):
        col = AMP if r.estimate > 0 else ATT
        axA.plot([r.ci_low, r.ci_high], [i, i], color=col, lw=1.5, solid_capstyle="round", zorder=4)
        for xv in (r.ci_low, r.ci_high):
            axA.plot([xv, xv], [i - .16, i + .16], color=col, lw=1.0, zorder=4)
        axA.scatter(r.estimate, i, s=20 + 5.0 * math.sqrt(max(r.k, 1)), color=col,
                    ec="white", lw=0.7, zorder=5)
    axA.add_patch(Polygon([[ov["ci_low"], -1.05], [ov["estimate"], -0.72],
                           [ov["ci_high"], -1.05], [ov["estimate"], -1.38]],
                          closed=True, fc="#2c3e50", ec="#2c3e50", lw=0.8, zorder=6))
    axA.axvline(0, color=INK, lw=0.8, ls="--", zorder=1)
    axA.set_yticks(list(np.arange(len(fam))) + [-1.05])
    axA.set_yticklabels(order + ["Overall (RE)"], fontsize=7.0)
    axA.get_yticklabels()[-1].set_fontweight("bold")
    axA.set_ylim(-1.95, len(fam) - 0.25)
    axA.set_xlim(min(agg["g"].min(), fam["ci_low"].min()) - 0.15,
                 max(agg["g"].max(), fam["ci_high"].max()) + 0.15)
    axA.set_xlabel("Hedges' $g$ (positive = amplifies bias-consistent responding)", fontsize=8)
    for i, r in enumerate(fam.itertuples()):
        axA.text(1.005, i, f"k={int(r.k)}", transform=axA.get_yaxis_transform(),
                 fontsize=7.6, va="center", ha="left", color="#666")
    axA.text(1.005, -1.05, f"k={int(ov['k'])}", transform=axA.get_yaxis_transform(),
             fontsize=7.6, va="center", ha="left", color="#333", fontweight="bold")
    _despine(axA)
    axA.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    axA.set_axisbelow(True)
    axA.legend(handles=[
        Line2D([], [], marker="o", ls="none", color="#aab8c8", ms=3.6, label="independent effect (area = precision)"),
        Line2D([], [], color="#4a4a4a", lw=1.0, ls=(0, (2.2, 1.5)), label="family median"),
        Line2D([], [], color=AMP, marker="o", ls="-", ms=4.0, label="pooled RE mean, 95% CI"),
    ], fontsize=7.2, loc="upper right", frameon=True, borderpad=0.28, labelspacing=0.22,
        handlelength=1.5, framealpha=0.93)
    _annot(axA, f"overall $g$ = {ov['estimate']:.2f} [{ov['ci_low']:.2f}, {ov['ci_high']:.2f}]\n"
                f"$I^2$ = {ov['I2']:.0f}%, $\\tau^2$ = {ov['tau2']:.3f}\n"
                f"median $g$ = {agg['g'].median():.2f}; {(agg['g'] > 0).mean()*100:.0f}% amplifying",
           loc="lower left", fontsize=7.6)

    # ── B: both tracks against the criterion on one predicted-g axis ────────
    axB = fig.add_subplot(gs[0, 1])
    _panel_label(axB, "B", x=-0.17, y=1.06)
    axB.set_title("Predicted against observed effect, by elicitation track", fontsize=9, loc="left", pad=6)
    y = eff["g_obs"].values
    w = 1.0 / np.maximum(eff["var_obs"].values, 1e-6)
    sz = 7 + 26 * (w - w.min()) / max(w.max() - w.min(), 1e-9)
    xf = a + b * eff["ecbss_forced"].values / 1000.0
    lo_all, hi_all = [xf.min()], [xf.max()]
    handles, lines = [], []
    stl = TRACK_STYLE["forced"]
    axB.scatter(xf, y, s=sz, color=stl["color"], alpha=0.50, ec="white", lw=0.3, marker=stl["marker"], zorder=3)
    _wls_line(xf, y, w, axB, stl["color"], lw=2.0)
    handles.append(Line2D([], [], color=stl["color"], marker=stl["marker"], ls="-", ms=4.4, lw=1.8,
                          label="forcibly-operationalised (calibrated matrix cell)"))
    lines.append(f"forcibly-operationalised: $r$ = {stF['pearson_r']:.2f} "
                 f"({_fmt_p(stF['pearson_perm_p'])}), slope {_fmt_p(stF['slope_p'])}")
    if has_rp:
        ok = np.isfinite(eff[rp_col].values)
        xr = eff[rp_col].values[ok]
        stl = TRACK_STYLE["rp"]
        axB.scatter(xr, y[ok], s=sz[ok], color=stl["color"], alpha=0.55, ec="white", lw=0.3,
                    marker=stl["marker"], zorder=4)
        _wls_line(xr, y[ok], w[ok], axB, stl["color"], lw=2.0, zorder=6)
        handles.append(Line2D([], [], color=stl["color"], marker=stl["marker"], ls="-", ms=4.6, lw=1.8,
                              label="resolution-preserved (forecast of the contrast)"))
        lines.append(f"resolution-preserved: $r$ = {stR['pearson_r']:.2f} ({_fmt_p(stR['pearson_perm_p'])}), "
                     f"$b$ = {stR['slope_d_per_1000_ecbss']:.2f} [{stR['slope_ci'][0]:.2f}, {stR['slope_ci'][1]:.2f}]")
        lo_all.append(xr.min()); hi_all.append(xr.max())
    lo, hi = min(lo_all) - 0.1, max(hi_all) + 0.1
    axB.plot([lo, hi], [lo, hi], color="#9a9a9a", lw=0.8, ls=":", zorder=2)
    handles.append(Line2D([], [], color="#9a9a9a", lw=0.8, ls=":", label="identity (prediction = observation)"))
    axB.axhline(0, color="#bbb", lw=0.5, ls="-", zorder=1)
    axB.axvline(0, color="#bbb", lw=0.5, ls="-", zorder=1)
    axB.set_xlim(lo, hi)
    axB.set_ylim(y.min() - 0.25, y.max() + 0.75)
    axB.set_xlabel("Predicted Hedges' $g$", fontsize=8)
    axB.set_ylabel("Observed Hedges' $g$", fontsize=8)
    _despine(axB)
    axB.grid(lw=0.4, color=GRID, zorder=0)
    axB.set_axisbelow(True)
    axB.legend(handles=handles, fontsize=7.4, loc="lower right", frameon=True,
               borderpad=0.4, labelspacing=0.3, framealpha=0.95)
    _annot(axB, "\n".join(lines) + f"\n{len(eff)} independent effects", loc="upper left", fontsize=7.6)

    # ── C: recovery accuracy of both tracks against two baselines ───────────
    axC = fig.add_subplot(gs[1, 0])
    _panel_label(axC, "C", x=-0.19, y=1.06)
    axC.set_title("Recovery error against the empirical benchmark", fontsize=9, loc="left", pad=6)
    labels = ["as predicted", "calibrated", "5-fold CV", "leave-family-\nout CV"]
    xpos = np.arange(len(labels))
    width = 0.36
    mae_forced_applied = float(np.mean(np.abs(xf - y)))
    series = [("forced", [mae_forced_applied, stF["mae_calibrated"], stF["kfold_mae"], stF["leave_one_family_out_mae"]])]
    if has_rp:
        series.append(("rp", [stR["mae_uncalibrated"], stR["mae_calibrated"], stR["kfold_mae"],
                              stR["leave_one_family_out_mae"]]))
    for j, (key, vals) in enumerate(series):
        stl = TRACK_STYLE[key]
        bars = axC.bar(xpos + (j - 0.5 * (len(series) - 1)) * width, vals, width=width * 0.92,
                       color=stl["color"], ec="white", lw=0.7, zorder=3)
        for rct, v in zip(bars, vals):
            if np.isfinite(v):
                axC.text(rct.get_x() + rct.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center",
                         va="bottom", fontsize=7.5, color=INK)
    base_c = stF["constant_predictor_mae"]
    base_f = stF.get("family_mean_loo_mae", np.nan)
    axC.axhline(base_c, color="#7a7a7a", lw=1.0, ls="--", zorder=4)
    if np.isfinite(base_f):
        axC.axhline(base_f, color="#7a7a7a", lw=1.0, ls=":", zorder=4)
    axC.set_xticks(xpos)
    axC.set_xticklabels(labels, fontsize=7.6)
    axC.set_ylabel("Mean absolute error (Hedges' $g$)", fontsize=8)
    allv = [v for _, vals in series for v in vals if np.isfinite(v)] + [base_c]
    axC.set_ylim(0, max(allv) * 2.05)
    axC.set_xlim(-0.6, len(labels) - 0.35)
    _despine(axC)
    axC.grid(axis="y", lw=0.4, color=GRID, zorder=0)
    axC.set_axisbelow(True)
    legend_handles = [plt.Rectangle((0, 0), 1, 1, fc=TRACK_STYLE[k]["color"],
                                    label=["forcibly-operationalised", "resolution-preserved"][j])
                      for j, (k, _) in enumerate(series)]
    legend_handles.append(Line2D([], [], color="#7a7a7a", lw=1.0, ls="--",
                                 label=f"constant predictor ({base_c:.3f})"))
    if np.isfinite(base_f):
        legend_handles.append(Line2D([], [], color="#7a7a7a", lw=1.0, ls=":",
                                     label=f"family-mean predictor ({base_f:.3f})"))
    axC.legend(handles=legend_handles, fontsize=7.5, loc="upper left", frameon=True,
               borderpad=0.3, labelspacing=0.25, handlelength=1.6)
    txt = (f"ICC(2,1): forcibly-op. {stF['icc']['icc21']:.2f}" +
           (f", resolution-preserved {stR['icc_raw']['icc21']:.2f} (raw forecast)" if has_rp else ""))
    if has_rp and "sign_probability" in stR:
        sp = stR["sign_probability"]
        txt += f"\nsign AUC = {sp['auc']:.2f} from stated probability; Brier {sp['brier']:.3f}"
    tc = cal.get("track_comparison", {}).get("forced_calibrated_vs_rp_raw", {})
    if tc.get("n_paired"):
        txt += f"\npaired error difference: Wilcoxon {_fmt_p(tc['wilcoxon_p'])}"
    # Placed below the legend rather than beside it: the legend is wide enough
    # that an upper-right box would sit on top of it.
    axC.text(0.985, 0.725, txt, transform=axC.transAxes, fontsize=7.4, ha="right", va="top",
             linespacing=1.35,
             bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#b0b0b0", lw=0.5, alpha=0.94))

    # ── D: the conversion applied to the rubric ─────────────────────────────
    axD = fig.add_subplot(gs[1, 1])
    _panel_label(axD, "D", x=-0.17, y=1.06)
    axD.set_title("Conversion of the rubric onto Hedges' $g$", fontsize=9, loc="left", pad=6)
    ee = np.linspace(-1000, 1000, 400)
    dd = a + b * ee / 1000.0
    ylo = float(min(dd.min(), -0.25) - 0.55)
    yhi = float(max(dd.max(), 0.25) + 0.35)
    for lo_, hi_, colr, lab in COHEN_BANDS:
        axD.axhspan(lo_, hi_, color=colr, lw=0, zorder=0)
        axD.axhspan(-hi_, -lo_, color=colr, lw=0, zorder=0)
        if lo_ < yhi:
            axD.text(-1030, min(lo_ + 0.03, yhi - 0.05), lab, fontsize=7.2, color="#9a6b5f", va="bottom", ha="left")
    counts, edges = np.histogram(raw_mat.stack().values, bins=48, range=(-1000, 1000))
    scaled = ylo + (counts / counts.max()) * 0.26 * (yhi - ylo)
    axD.stairs(scaled, edges, baseline=ylo, fill=True, color="#4a6fa5", alpha=0.28,
               lw=0.6, ec="#3a5a86", zorder=2)
    axD.text(-1030, ylo + 0.012 * (yhi - ylo), "distribution of the 2,629 matrix cells",
             fontsize=7.5, color="#3a5a86", va="bottom", ha="left", zorder=7)
    axD.axhline(ov["estimate"], color=EMP, lw=1.0, ls=(0, (3, 2)), zorder=4)
    # Left-hand anchor: the right side of this panel carries the conversion
    # annotations, which the label would otherwise sit on top of.
    axD.text(-1030, ov["estimate"] + 0.02, f"empirical pooled $g$ = {ov['estimate']:.2f}", fontsize=7.6,
             color=EMP, va="bottom", ha="left", zorder=7)
    axD.plot(ee, dd, color="white", lw=4.0, solid_capstyle="round", zorder=5.5)
    axD.plot(ee, dd, color=INK, lw=2.3, solid_capstyle="round", zorder=6)
    axD.axhline(0, color="#8a8a8a", lw=0.7, ls=":", zorder=4)
    axD.axvline(0, color="#8a8a8a", lw=0.7, ls=":", zorder=4)
    for v in (-1000, -500, 0, 500, 1000):
        gv = a + b * v / 1000.0
        axD.plot([v], [gv], "o", ms=4.2, color=INK, mec="white", mew=0.8, zorder=8)
        axD.annotate(f"{gv:+.2f}", (v, gv), textcoords="offset points", xytext=(6, -11),
                     fontsize=7.6, fontweight="bold", color=INK, zorder=8)
    axD.set_xlabel("ECBSS (rubric points)", fontsize=8)
    axD.set_ylabel("Calibrated Hedges' $g$", fontsize=8)
    axD.set_xlim(-1050, 1050)
    axD.set_ylim(ylo, yhi)
    _despine(axD)
    axD.legend(handles=[Line2D([], [], color=INK, lw=2.2,
                               label=f"applied map: $g$ = {a:.3f} + {b:.3f} $\\times$ ECBSS/1000\n"
                                     f"(forcibly-operationalised track, "
                                     f"{cal['calibration_applied']['level']}-level criterion)")],
               fontsize=7.0, loc="upper left", frameon=True, borderpad=0.3, labelspacing=0.22, framealpha=0.93)

    # ── E: component coefficients, empirical against elicited ───────────────
    axE = fig.add_subplot(gs[2, 0])
    _panel_label(axE, "E", x=-0.26, y=1.06)
    axE.set_title("Affective-component coefficients: empirical vs elicited", fontsize=9, loc="left", pad=6)
    mr = meta["meta_regression_vacus"]
    dims = ["V", "A", "C", "U", "S"]
    emp = [mr["coefficients"].get(f"{d}_block", np.nan) for d in dims]
    emp_lo = [mr["ci_low"].get(f"{d}_block", np.nan) for d in dims]
    emp_hi = [mr["ci_high"].get(f"{d}_block", np.nan) for d in dims]
    emp_p = [mr["p"].get(f"{d}_block", np.nan) for d in dims]
    llm = [cal["calibration_applied"]["mixed_effects_in_d_units"][d]["beta_d"] for d in dims]
    llm_se = [cal["calibration_applied"]["mixed_effects_in_d_units"][d]["se_d"] for d in dims]
    yy = np.arange(len(dims))
    off = 0.19
    for i, _d in enumerate(dims):
        axE.plot([emp_lo[i], emp_hi[i]], [yy[i] + off] * 2, color=EMP, lw=1.3, solid_capstyle="round")
        axE.scatter(emp[i], yy[i] + off, s=42, color=EMP, marker="o", ec="white", lw=0.7, zorder=3)
        axE.plot([llm[i] - 1.96 * llm_se[i], llm[i] + 1.96 * llm_se[i]], [yy[i] - off] * 2,
                 color=ACCENT, lw=1.3, solid_capstyle="round")
        axE.scatter(llm[i], yy[i] - off, s=42, color=ACCENT, marker="s", ec="white", lw=0.7, zorder=3)
        m = _sig_marker(emp_p[i])
        if m:
            axE.text(emp_hi[i] + 0.03, yy[i] + off, m, fontsize=7, va="center", color=EMP)
    axE.axvline(0, color=INK, lw=0.8, ls="--")
    axE.set_yticks(yy)
    axE.set_yticklabels([DIM_LABELS[d] for d in dims], fontsize=7.8)
    axE.set_xlabel("Coefficient (Hedges' $g$ per unit component)", fontsize=8)
    axE.set_ylim(-0.65, len(dims) - 0.35)
    _despine(axE)
    axE.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    axE.set_axisbelow(True)
    rr = stats.pearsonr(np.array(emp), np.array(llm))
    axE.legend(handles=[Line2D([], [], color=EMP, marker="o", ls="-", ms=5,
                               label=f"meta-regression (k = {mr['k']})"),
                        Line2D([], [], color=ACCENT, marker="s", ls="-", ms=5,
                               label="elicited mixed model (calibrated)")],
               fontsize=7.6, loc="lower left", frameon=True, borderpad=0.32, labelspacing=0.25)
    _annot(axE, f"profile agreement $r$ = {rr[0]:.2f}\n"
                f"sign agreement = {np.mean(np.sign(emp) == np.sign(llm))*100:.0f}%\n"
                f"meta-regression $R^2$ = {mr['r2']:.2f}", loc="upper right", fontsize=7.6)

    # ── F: family marginals: empirical, calibrated matrix, forecast ─────────
    axF = fig.add_subplot(gs[2, 1])
    _panel_label(axF, "F", x=-0.24, y=1.06)
    axF.set_title("Family marginals: empirical, matrix and forecast", fontsize=9, loc="left", pad=6)
    fmar = pd.read_csv(MA_OUT / "10_criterion_family.csv")
    fmar["g_cal"] = a + b * fmar["ecbss"] / 1000.0
    fmar = fmar.sort_values("g_obs").reset_index(drop=True)
    ag = cal["aggregate_agreement"]
    fc = ag.get("family_forecast_means", {})
    fmar["g_rp"] = fmar["family_label"].map(fc)
    yg = np.arange(len(fmar))
    for i, r in enumerate(fmar.itertuples()):
        xs = [v for v in (r.g_cal, r.g_obs, getattr(r, "g_rp", np.nan)) if np.isfinite(v)]
        axF.plot([min(xs), max(xs)], [i, i], color="#c8c8c8", lw=1.0, zorder=2)
    axF.scatter(fmar["g_cal"], yg, s=36, color=ACCENT, marker="s", ec="white", lw=0.6, zorder=3,
                label="calibrated matrix (forcibly-op.)")
    if fmar["g_rp"].notna().any():
        axF.scatter(fmar["g_rp"], yg, s=40, color=TRACK_STYLE["rp"]["color"], marker="^", ec="white", lw=0.6,
                    zorder=3, label="per-contrast forecast, family mean")
    axF.scatter(fmar["g_obs"], yg, s=42, color=EMP, marker="o", ec="white", lw=0.6, zorder=4,
                label="empirical pooled")
    axF.axvline(0, color=INK, lw=0.8, ls="--", zorder=1)
    axF.set_yticks(yg)
    axF.set_yticklabels(fmar["family_label"], fontsize=7.6)
    axF.set_xlabel("Hedges' $g$", fontsize=8)
    axF.set_ylim(-0.9, len(fmar) - 0.3)
    xl = axF.get_xlim()
    axF.set_xlim(xl[0], xl[1] + 0.13 * (xl[1] - xl[0]))
    _despine(axF)
    axF.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    axF.set_axisbelow(True)
    axF.legend(fontsize=7.6, loc="lower right", frameon=True, borderpad=0.3, labelspacing=0.25)
    txt = (f"rank agreement with empirical: matrix $\\rho$ = {ag['family_rank_spearman']:.2f} "
           f"({_fmt_p(ag['family_rank_p'])})")
    if "family_rank_spearman_rp" in ag:
        txt += f"\nforecast $\\rho$ = {ag['family_rank_spearman_rp']:.2f} ({_fmt_p(ag['family_rank_p_rp'])})"
    txt += (f"\namplifying: {ag['pct_amplifying_llm']:.0f}% matrix, "
            + (f"{ag['pct_positive_rp']:.0f}% forecast, " if "pct_positive_rp" in ag else "")
            + f"{ag['pct_amplifying_empirical']:.0f}% empirical")
    _annot(axF, txt, loc="upper left", fontsize=7.0)

    _save(fig, "fig4_meta_calibration")


# ════════════════════════════════════════════════════════════════════════════
# SUPPLEMENTARY: PRISMA-informed evidence flow of the meta-analytic search
# ════════════════════════════════════════════════════════════════════════════

def figS_meta_prisma() -> None:
    """Evidence flow in the visual grammar of the taxonomy-curation workflow figure.

    A log-scaled retention strip runs down the left of the main boxes: its
    thickness at each stage is log10(n) / log10(n_identified), so the flow from
    183,519 records to 302 contributing studies stays legible on one page.
    """
    harvest_parts = [json.loads(f.read_text()) for f in sorted(MA_OUT.glob("01_harvest_summary*.json"))]
    by_source: dict[str, int] = {}
    for h in harvest_parts:
        for k, v in h["by_source"].items():
            by_source[k] = by_source.get(k, 0) + v
    hv = {"n_raw_records": sum(h["n_raw_records"] for h in harvest_parts),
          "n_queries": max(h["n_queries"] for h in harvest_parts)}
    dd = _load(MA_OUT / "02_dedup_summary.json")
    sc = _load(MA_OUT / "03_screening_summary.json")
    ft = _load(MA_OUT / "04_fulltext_summary.json")
    ev = _load(MA_OUT / "05_evidence_summary.json")
    ex = _load(MA_OUT / "06_extraction_summary.json")
    hm = _load(MA_OUT / "07_harmonisation_summary.json")
    src_names = {"europepmc": "Europe PMC", "crossref": "Crossref", "openalex": "OpenAlex"}
    src_txt = ", ".join(f"{src_names.get(k, k)} {v:,}" for k, v in sorted(by_source.items(), key=lambda kv: -kv[1]))
    reasons = sorted(sc.get("exclusion_reason_counts", {}).items(), key=lambda kv: -kv[1])[:4]
    reason_txt = "\n".join(f"{k.replace('_', ' ').capitalize()}: n = {v:,}" for k, v in reasons)
    routes = sorted(ft.get("by_route", {}).items(), key=lambda kv: -kv[1])[:4]
    route_parts = [f"{_ROUTE_LABEL.get(k, k)} {v:,}" for k, v in routes]
    route_txt = "; ".join(route_parts[:2]) + "\n" + "; ".join(route_parts[2:])

    rows = [
        {"stage": "Identification", "n": hv["n_raw_records"],
         "main_title": "Records identified",
         "main_body": (f"{hv['n_queries']} structured Boolean queries against three sources\n"
                       f"{src_txt}\nRecords retrieved: n = {hv['n_raw_records']:,}"),
         "side_title": "Removed before screening",
         "side_body": (f"Duplicate records: n = {dd['n_duplicates_removed']:,}\n"
                       f"No abstract or title: n = {dd['n_dropped_no_abstract_or_title']:,}\n"
                       f"Unique records: n = {dd['n_unique_records']:,}")},
        {"stage": "Screening", "n": sc["n_screened"],
         "main_title": "Title and abstract screened",
         "main_body": (f"n = {sc['n_screened']:,} unique records screened\n"
                       f"n = {sc['n_excluded_title_abstract']:,} excluded by the weighted rule set\n"
                       f"n = {sc['n_included_title_abstract']:,} retained"),
         "side_title": "Excluded at title/abstract",
         "side_body": reason_txt},
        {"stage": "Retrieval", "n": sc["n_included_title_abstract"],
         "main_title": "Reports sought for retrieval",
         "main_body": (f"n = {ft['n_attempted']:,} prioritised by paradigm match,\n"
                       f"statistic presence and construct coverage\n"
                       f"n = {ft['n_retrieved']:,} open-access full texts obtained ({ft['retrieval_rate']*100:.0f}%)"),
         "side_title": "Not retrieved",
         "side_body": (f"No open-access copy: n = {ft['n_attempted'] - ft['n_retrieved']:,}\n"
                       f"Retrieved by best route:\n{route_txt}")},
        {"stage": "Eligibility", "n": ft["n_retrieved"],
         "main_title": "Full records assessed",
         "main_body": (f"n = {ev['n_packets']:,} evidence packets assembled\n"
                       f"n = {ex['n_records_assessed_full']:,} read in full, in codability order,\n"
                       f"each coded by hand from the packet"),
         "side_title": "Excluded at full record",
         "side_body": (f"Affect not the predictor, outcome not a\nbias measure, no computable statistic,\n"
                       f"or no reported direction: n = {ex['n_records_excluded_full']:,}")},
        {"stage": "Inclusion", "n": ex["n_studies"],
         "main_title": "Studies contributing effects",
         "main_body": (f"n = {ex['n_studies']:,} studies\n"
                       f"n = {hm['n_effects_raw']:,} coded contrasts, {hm['n_effects_aggregated']:,} independent\n"
                       f"N = {ex['total_participants']:,} participants"),
         "side_title": "Coverage",
         "side_body": (f"Bias families: {ex['families_covered']}/11\n"
                       f"Emotion blocks: {ex['emotion_blocks_covered']}/35\n"
                       f"Years {ex['year_range'][0]}-{ex['year_range'][1]}")},
    ]

    fig, ax = plt.subplots(figsize=(13.0, 15.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    y_positions = np.linspace(0.885, 0.115, len(rows))
    main_h, side_h, stage_h = 0.074, 0.066, 0.074
    x_stage, w_stage = 0.025, 0.098
    x_strip_c, w_strip = 0.172, 0.072
    x_main, w_main = 0.228, 0.470
    x_side, w_side = 0.722, 0.263

    # Log-scaled retention strip: one polygon whose half-width at each stage is
    # proportional to log10(n) / log10(n_identified).
    n0 = rows[0]["n"]
    widths = [w_strip * math.log10(max(r["n"], 10)) / math.log10(n0) for r in rows]
    w_end = w_strip * math.log10(max(hm["n_effects_aggregated"], 10)) / math.log10(n0)
    ys_poly = list(y_positions) + [y_positions[-1] - main_h]
    ws_poly = widths + [w_end]
    left = [(x_strip_c - w / 2, yv) for w, yv in zip(ws_poly, ys_poly)]
    right = [(x_strip_c + w / 2, yv) for w, yv in zip(ws_poly, ys_poly)][::-1]
    ax.add_patch(Polygon(left + right, closed=True, fc="#dfe7f1", ec="#5b7fa8", lw=1.4, zorder=1))
    for r, yv, w in zip(rows, y_positions, widths):
        pct = 100.0 * r["n"] / n0
        lab = f"{pct:.0f}%" if pct >= 10 else (f"{pct:.1f}%" if pct >= 1 else f"{pct:.2f}%")
        ax.text(x_strip_c, yv, lab, rotation=90, ha="center", va="center", fontsize=8.2,
                color="#2f4a6e", fontweight="bold", zorder=3)
    ax.text(x_strip_c, y_positions[0] + stage_h + 0.012, "retained\n(log scale)", ha="center", va="bottom",
            fontsize=8.2, color="#2f4a6e", linespacing=1.1)

    for idx, (row, yv) in enumerate(zip(rows, y_positions)):
        last = idx == len(rows) - 1
        ax.add_patch(FancyBboxPatch((x_stage, yv - stage_h), w_stage, stage_h * 2,
                                    boxstyle="round,pad=0.005,rounding_size=0.008",
                                    facecolor="#e7d26d", edgecolor="#c49900", linewidth=2.2, zorder=2))
        ax.text(x_stage + w_stage / 2, yv, row["stage"], rotation=90, ha="center", va="center",
                fontsize=14, fontweight="bold", color="#4a3d08", zorder=3)
        ax.add_patch(FancyBboxPatch((x_main, yv - main_h), w_main, main_h * 2,
                                    boxstyle="round,pad=0.007,rounding_size=0.010",
                                    facecolor="#f7dbd4" if last else "#f2f2f2",
                                    edgecolor=AMP if last else "#888888", linewidth=2.2, zorder=2))
        ax.text(x_main + w_main / 2, yv + main_h * 0.58, row["main_title"], ha="center", va="center",
                fontsize=12.5, fontweight="bold", color="#1e1e1e", zorder=3)
        ax.text(x_main + w_main / 2, yv - main_h * 0.22, row["main_body"], ha="center", va="center",
                fontsize=10.2, color="#2f2f2f", linespacing=1.32, zorder=3)
        ax.annotate("", xy=(x_side - 0.002, yv), xytext=(x_main + w_main + 0.003, yv),
                    arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.8, mutation_scale=18), zorder=4)
        ax.add_patch(FancyBboxPatch((x_side, yv - side_h), w_side, side_h * 2,
                                    boxstyle="round,pad=0.007,rounding_size=0.010",
                                    facecolor="#fdf5d9", edgecolor="#bea84f", linewidth=2.2, zorder=2))
        ax.text(x_side + w_side / 2, yv + side_h * 0.58, row["side_title"], ha="center", va="center",
                fontsize=11.0, fontweight="bold", color="#1e1e1e", zorder=3)
        ax.text(x_side + w_side / 2, yv - side_h * 0.22, row["side_body"], ha="center", va="center",
                fontsize=9.2, color="#2f2f2f", linespacing=1.30, zorder=3)
        if not last:
            ax.annotate("", xy=(x_main + w_main / 2, y_positions[idx + 1] + main_h + 0.004),
                        xytext=(x_main + w_main / 2, yv - main_h - 0.004),
                        arrowprops=dict(arrowstyle="-|>", color="#555555", lw=2.2, mutation_scale=22), zorder=4)

    _save(fig, "figS_meta_prisma")


# ════════════════════════════════════════════════════════════════════════════
# SUPPLEMENTARY: meta-analytic evidence base
# ════════════════════════════════════════════════════════════════════════════

def figS_meta_forest() -> None:
    """Full caterpillar forest of every independent effect, grouped by family.

    Kept as its own full-page figure: with several hundred contributing effects a
    forest sharing a page with summary panels compresses each estimate to a
    hairline, and the point of the panel is that individual estimates remain
    inspectable.
    """
    meta = _load(MA_OUT / "08_meta_results.json")
    agg = pd.read_csv(MA_OUT / "07_effects_aggregated.csv")

    n_eff = len(agg)
    # The page, not the number of effects, sets the aspect ratio: at \textwidth a
    # taller box than about 1.15 x its width no longer fits above the caption.
    width = 10.6
    height = float(np.clip(0.038 * n_eff + 2.2, 6.5, width * 1.14))
    fig, axA = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=0.275, right=0.985, top=0.962, bottom=0.052)
    axA.set_title("All contributing effect estimates, grouped by bias family",
                  fontsize=9, loc="left", pad=6)
    order = (agg.groupby("family_label")["g"].mean().sort_values(ascending=False).index.tolist())
    famcol = {f: FAMILY_COLORS[i % len(FAMILY_COLORS)] for i, f in enumerate(order)}
    lw = 0.75 if n_eff <= 140 else (0.55 if n_eff <= 320 else 0.42)
    ms = 9.0 if n_eff <= 140 else (5.5 if n_eff <= 320 else 3.6)
    y, ticks, labels, seps = 0.0, [], [], []
    for fam in order:
        grp = agg[agg["family_label"] == fam].sort_values("g")
        y_start = y
        for _, r in grp.iterrows():
            axA.plot([r["g"] - 1.96 * r["se_g"], r["g"] + 1.96 * r["se_g"]], [y, y],
                     color=famcol[fam], lw=lw, alpha=0.75, solid_capstyle="round")
            axA.scatter(r["g"], y, s=ms + 40 / max(r["se_g"] * 8, 0.4), color=famcol[fam],
                        ec="white", lw=0.25, zorder=3)
            y += 1
        pooled = meta["by_bias_family"].get(fam)
        if pooled:
            dh = max(1.0, n_eff / 90.0)
            axA.add_patch(Polygon([[pooled["ci_low"], y + dh / 2], [pooled["estimate"], y + dh],
                                   [pooled["ci_high"], y + dh / 2], [pooled["estimate"], y]],
                                  closed=True, fc=famcol[fam], ec=INK, lw=0.6, zorder=4))
            ticks.append((y_start + y) / 2)
            labels.append(f"{fam}  ($k$={pooled['k']}, $g$={pooled['estimate']:+.2f}, "
                          f"$I^2$={pooled['I2']:.0f}%)")
            y += dh
        y += max(1.6, n_eff / 130.0)
        seps.append(y - 0.8)
    for sp in seps[:-1]:
        axA.axhline(sp, color="#e4e4e4", lw=0.6)
    axA.axvline(0, color=INK, lw=0.9, ls="--")
    ov = meta["overall"]
    axA.axvspan(ov["ci_low"], ov["ci_high"], color="#2c3e50", alpha=0.10, lw=0)
    axA.axvline(ov["estimate"], color="#2c3e50", lw=1.1, ls="-")
    axA.set_yticks(ticks)
    axA.set_yticklabels(labels, fontsize=6.4)
    # Leave a clear band under the last family so the summary caption sits on
    # white space rather than over the lowest interval.
    axA.set_ylim(-max(6.0, n_eff / 26.0), y)
    lo = np.percentile(agg["g"] - 1.96 * agg["se_g"], 1) - 0.2
    hi = np.percentile(agg["g"] + 1.96 * agg["se_g"], 99) + 0.2
    axA.set_xlim(lo, hi + 0.06 * (hi - lo))
    axA.set_xlabel("Hedges' $g$ (positive = emotion amplifies bias-consistent responding)", fontsize=8)
    _despine(axA)
    axA.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    axA.set_axisbelow(True)
    axA.text(0.995, 0.004,
             f"{n_eff} independent effects from {agg['study_key'].nunique()} studies\n"
             f"overall $g$ = {ov['estimate']:.2f} [{ov['ci_low']:.2f}, {ov['ci_high']:.2f}]",
             transform=axA.transAxes, fontsize=6.4, ha="right", va="bottom", linespacing=1.35,
             bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#b0b0b0", lw=0.5, alpha=0.95),
             zorder=6)
    _save(fig, "figS_meta_forest")


def figS_meta_evidence() -> None:
    meta = _load(MA_OUT / "08_meta_results.json")
    agg = pd.read_csv(MA_OUT / "07_effects_aggregated.csv")
    raw = pd.read_csv(MA_OUT / "07_effects_harmonised.csv")
    ov = meta["overall"]

    fig = plt.figure(figsize=(12.4, 8.6))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.34,
                           left=0.065, right=0.982, top=0.945, bottom=0.075)

    # ── B: funnel plot ──────────────────────────────────────────────────────
    axB = fig.add_subplot(gs[0, 0])
    _panel_label(axB, "A", x=-0.22, y=1.07)
    axB.set_title("Funnel plot with pseudo confidence contours", fontsize=9, loc="left", pad=6)
    se = agg["se_g"].values
    g = agg["g"].values
    mu = ov["estimate"]
    se_grid = np.linspace(1e-3, se.max() * 1.05, 100)
    for z, alpha in [(1.96, 0.16), (2.58, 0.09)]:
        axB.fill_betweenx(se_grid, mu - z * se_grid, mu + z * se_grid, color="#5b7fa8", alpha=alpha, lw=0)
    axB.scatter(g, se, s=16, color="#34495e", alpha=0.7, ec="white", lw=0.35, zorder=3)
    axB.axvline(mu, color=INK, lw=1.1)
    axB.axvline(0, color="#999", lw=0.7, ls=":")
    axB.invert_yaxis()
    axB.set_xlabel("Hedges' $g$", fontsize=8)
    axB.set_ylabel("Standard error", fontsize=8)
    _despine(axB)
    eg = meta["small_study_effects"]["egger"]
    tf = meta["small_study_effects"]["trim_and_fill"]
    _annot(axB, f"Egger intercept = {eg['intercept']:.2f} ({_fmt_p(eg['p'])})\n"
                f"trim-and-fill: $k_0$ = {tf['k0']}\nadjusted $g$ = {tf['adjusted']:.3f}",
           loc="lower left", fontsize=6.5)

    # ── C: heterogeneity by subgroup ────────────────────────────────────────
    axC = fig.add_subplot(gs[0, 1])
    _panel_label(axC, "B", x=-0.20, y=1.07)
    axC.set_title("Heterogeneity across subgroups", fontsize=9, loc="left", pad=6)
    het = [(k, v["I2"], v["k"]) for k, v in meta["by_bias_family"].items()]
    het.sort(key=lambda t: t[1])
    names = [h[0] for h in het]
    i2 = [h[1] for h in het]
    ks = [h[2] for h in het]
    cols = ["#8fbf9f" if v < 25 else "#f0c674" if v < 50 else "#e8946a" if v < 75 else "#c0392b" for v in i2]
    axC.barh(range(len(names)), i2, color=cols, ec="white", lw=0.7, height=0.7)
    for i, (v, k) in enumerate(zip(i2, ks)):
        axC.text(v + 1.5, i, f"{v:.0f}%  (k={k})", va="center", fontsize=6.2, color="#444")
    axC.set_yticks(range(len(names)))
    axC.set_yticklabels(names, fontsize=6.6)
    axC.set_xlabel("$I^2$ (%)", fontsize=8)
    # Headroom for the value labels, which otherwise run past the panel edge.
    axC.set_xlim(0, 128)
    for t, lab in [(25, "low"), (50, "moderate"), (75, "high")]:
        axC.axvline(t, color="#bbb", lw=0.6, ls=":")
        axC.text(t, len(names) - 0.2, lab, fontsize=5.6, color="#888", ha="center")
    _despine(axC)
    axC.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    axC.set_axisbelow(True)

    # ── D: pooled effects by emotion cluster ────────────────────────────────
    axD = fig.add_subplot(gs[0, 2])
    _panel_label(axD, "C", x=-0.20, y=1.07)
    axD.set_title("Pooled empirical effect by emotion cluster", fontsize=9, loc="left", pad=6)
    cl = pd.DataFrame(meta["by_emotion_cluster"]).T.reset_index().rename(columns={"index": "cluster"})
    cl = cl.sort_values("estimate")
    name2id = {v: k for k, v in CLUSTER_LABELS.items()}
    for i, r in enumerate(cl.itertuples()):
        col = CLUSTER_COLORS[name2id.get(r.cluster, 0)]
        axD.plot([r.ci_low, r.ci_high], [i, i], color=col, lw=1.4, solid_capstyle="round")
        axD.scatter(r.estimate, i, s=32 + 5 * math.sqrt(max(r.k, 1)), color=col, ec="white", lw=0.7, zorder=3)
        axD.text(1.005, i, f"k={int(r.k)}", transform=axD.get_yaxis_transform(),
                 fontsize=5.9, va="center", color="#666")
    axD.axvline(0, color=INK, lw=0.8, ls="--")
    axD.set_yticks(range(len(cl)))
    axD.set_yticklabels(cl["cluster"], fontsize=7)
    axD.set_xlabel("Hedges' $g$", fontsize=8)
    _despine(axD)
    axD.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    axD.set_axisbelow(True)

    # ── E: composition of the evidence base ─────────────────────────────────
    axE = fig.add_subplot(gs[1, 0])
    _panel_label(axE, "D", x=-0.22, y=1.07)
    axE.set_title("Composition of extracted contrasts", fontsize=9, loc="left", pad=6)
    comp = [("Design", raw["design"].value_counts()),
            ("Statistic", raw["es_type"].value_counts()),
            ("Directness", raw["quality"].value_counts())]
    palettes = [["#3f6f9c", "#6f9fc4", "#a8c8de", "#d5e5ef"],
                ["#7a5195", "#bc5090", "#ef5675", "#ff764a", "#ffa600", "#c9b7d4", "#8ea6b8", "#5f7d8c", "#a3b18a"],
                ["#2e7d5b", "#7fb99a", "#c7e0d2"]]
    ybase = 0
    yt, ylab = [], []
    for (name, vc), pal in zip(comp, palettes):
        left = 0.0
        total = vc.sum()
        for j, (k, v) in enumerate(vc.items()):
            axE.barh(ybase, v / total * 100, left=left, height=0.62,
                     color=pal[j % len(pal)], ec="white", lw=0.7)
            if v / total > 0.07:
                axE.text(left + v / total * 50, ybase, f"{k}\n{v}", ha="center", va="center",
                         fontsize=5.5, color="white", fontweight="bold", linespacing=1.0)
            left += v / total * 100
        yt.append(ybase)
        ylab.append(name)
        ybase -= 1
    axE.set_yticks(yt)
    axE.set_yticklabels(ylab, fontsize=7.6)
    axE.set_xlabel("Share of extracted contrasts (%)", fontsize=8)
    axE.set_xlim(0, 100)
    axE.set_ylim(ybase + 0.5, 0.6)
    _despine(axE, left=True)
    axE.tick_params(axis="y", length=0)

    # ── F: temporal and sample profile ──────────────────────────────────────
    axF = fig.add_subplot(gs[1, 1])
    _panel_label(axF, "E", x=-0.20, y=1.07)
    axF.set_title("Publication year and sample size", fontsize=9, loc="left", pad=6)
    axF.hist(raw["year"].dropna(), bins=np.arange(raw["year"].min() - 0.5, raw["year"].max() + 1.5, 2),
             color="#5b7fa8", ec="white", lw=0.7)
    axF.set_xlabel("Publication year", fontsize=8)
    axF.set_ylabel("Contrasts", fontsize=8)
    _despine(axF)
    # The year distribution is right-heavy, so the sample-size inset goes on the
    # left, above the sparse early years, with headroom added so neither the
    # inset nor the summary box can sit on top of a bar.
    ymax = axF.get_ylim()[1]
    axF.set_ylim(0, ymax * 1.42)
    axFi = axF.inset_axes([0.14, 0.60, 0.38, 0.36])
    axFi.hist(np.log10(raw["n_analysis"].clip(lower=5)), bins=18, color="#c0392b", ec="white", lw=0.5)
    axFi.set_xlabel("$\\log_{10}$ N", fontsize=6, labelpad=1.5)
    axFi.set_ylabel("Contrasts", fontsize=6, labelpad=1.5)
    axFi.tick_params(labelsize=5.5, pad=1.5)
    _despine(axFi)
    _annot(axF, f"median N = {raw['n_analysis'].median():.0f}\n"
                f"total participants = {int(raw.groupby('study_key')['n_analysis'].max().sum()):,}",
           loc="upper right", fontsize=6.4)

    # ── G: moderator contrasts ──────────────────────────────────────────────
    axG = fig.add_subplot(gs[1, 2])
    _panel_label(axG, "F", x=-0.20, y=1.07)
    axG.set_title("Moderator contrasts", fontsize=9, loc="left", pad=6)
    rows = []
    for src, tag in [("by_design", "Design"), ("by_quality", "Directness"), ("by_cyber_context", "Cyber context")]:
        for lvl, v in meta.get(src, {}).items():
            rows.append((f"{tag}: {lvl}", v["estimate"], v["ci_low"], v["ci_high"], v["k"], tag))
    rows.sort(key=lambda r: (r[5], r[1]))
    tagcol = {"Design": "#3f6f9c", "Directness": "#2e7d5b", "Cyber context": "#a0522d"}
    for i, (lab, est, lo, hi, k, tag) in enumerate(rows):
        axG.plot([lo, hi], [i, i], color=tagcol[tag], lw=1.3, solid_capstyle="round")
        axG.scatter(est, i, s=30, color=tagcol[tag], ec="white", lw=0.6, zorder=3)
        axG.text(1.005, i, f"k={k}", transform=axG.get_yaxis_transform(), fontsize=5.8,
                 va="center", color="#666")
    axG.axvline(0, color=INK, lw=0.8, ls="--")
    axG.axvline(ov["estimate"], color="#2c3e50", lw=0.8, ls=":")
    axG.set_yticks(range(len(rows)))
    axG.set_yticklabels([r[0] for r in rows], fontsize=6.4)
    axG.set_xlabel("Hedges' $g$", fontsize=8)
    _despine(axG)
    axG.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    axG.set_axisbelow(True)

    _save(fig, "figS_meta_evidence")


# ════════════════════════════════════════════════════════════════════════════
# SUPPLEMENTARY: calibration and forecast diagnostics
# ════════════════════════════════════════════════════════════════════════════

def figS_meta_calibration_diagnostics() -> None:
    cal = _load(MA_OUT / "10_calibration_results.json")
    clu = pd.read_csv(MA_OUT / "10_criterion_cluster.csv")
    fam = pd.read_csv(MA_OUT / "10_criterion_family.csv")
    eff = pd.read_csv(MA_OUT / "10_criterion_effect.csv")
    stR = cal.get("effect_resolution_preserved", {})
    rp_col = cal.get("primary_resolution_preserved_column", "g_delib")
    has_rp = bool(stR) and rp_col in eff.columns

    fig = plt.figure(figsize=(13.6, 9.4))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.44, wspace=0.34,
                           left=0.06, right=0.985, top=0.955, bottom=0.075)

    def _scatter(ax, df, title, colour):
        x = df["ecbss"].values / 1000.0
        y = df["g_obs"].values
        w = 1.0 / np.maximum(df["var_obs"].values, 1e-6)
        s = 16 + 44 * (w - w.min()) / max(w.max() - w.min(), 1e-9)
        ax.scatter(x, y, s=s, color=colour, alpha=0.8, ec="white", lw=0.5, zorder=3)
        if len(df) >= 3:
            coef = np.polyfit(x, y, 1, w=np.sqrt(w))
            xs = np.linspace(x.min() - 0.03, x.max() + 0.03, 60)
            ax.plot(xs, np.polyval(coef, xs), color=INK, lw=1.4, zorder=4)
            r, p = stats.pearsonr(x, y)
            _annot(ax, f"cells = {len(df)}\n$r$ = {r:.2f} ({_fmt_p(p)})\nslope = {coef[0]:.3f} per 1000",
                   loc="upper left", fontsize=6.4)
        ax.axhline(0, color="#999", lw=0.6, ls=":")
        ax.axvline(0, color="#999", lw=0.6, ls=":")
        ax.set_title(title, fontsize=9, loc="left", pad=6)
        ax.set_xlabel("Matrix ECBSS / 1000, standardised to the cell's emotion mix", fontsize=7.4)
        ax.set_ylabel("Pooled Hedges' $g$", fontsize=8)
        _despine(ax)
        ax.grid(lw=0.4, color=GRID, zorder=0)
        ax.set_axisbelow(True)

    axA = fig.add_subplot(gs[0, 0])
    _panel_label(axA, "A", x=-0.19, y=1.06)
    _scatter(axA, clu, "Forcibly-operationalised: emotion cluster $\\times$ bias family", "#3f6f9c")
    axB = fig.add_subplot(gs[0, 1])
    _panel_label(axB, "B", x=-0.19, y=1.06)
    _scatter(axB, fam, "Forcibly-operationalised: bias-family marginals", "#2e7d5b")

    # ── C: Bland-Altman of the raw forecast ─────────────────────────────────
    axC = fig.add_subplot(gs[0, 2])
    _panel_label(axC, "C", x=-0.19, y=1.06)
    axC.set_title("Forecast agreement without calibration", fontsize=9, loc="left", pad=6)
    if has_rp:
        d = eff[np.isfinite(eff[rp_col])]
        pred, obs = d[rp_col].values, d["g_obs"].values
        mean, diff = (pred + obs) / 2, pred - obs
        axC.scatter(mean, diff, s=14, color="#c9651f", alpha=0.65, ec="white", lw=0.4, zorder=3)
        md, sd = float(np.mean(diff)), float(np.std(diff, ddof=1))
        axC.axhline(md, color=INK, lw=1.2)
        for k in (1.96, -1.96):
            axC.axhline(md + k * sd, color="#c0392b", lw=1.0, ls="--")
            axC.text(axC.get_xlim()[1], md + k * sd, f" {md + k*sd:+.2f}", fontsize=6, color="#c0392b", va="center")
        axC.axhline(0, color="#999", lw=0.6, ls=":")
        cov = stR.get("interval_80", {})
        _annot(axC, f"bias = {md:+.3f}\nLoA = [{md-1.96*sd:.2f}, {md+1.96*sd:.2f}]\n"
                    f"ICC(2,1) = {stR['icc_raw']['icc21']:.2f}\n"
                    + (f"80% interval coverage = {cov['coverage']*100:.0f}%\n(median width {cov['median_width']:.2f})"
                       if cov else ""), loc="upper left", fontsize=6.2)
    axC.set_xlabel("Mean of forecast and observed $g$", fontsize=8)
    axC.set_ylabel("Forecast $-$ observed", fontsize=8)
    _despine(axC)
    axC.grid(lw=0.4, color=GRID, zorder=0)
    axC.set_axisbelow(True)

    # ── D: generation regimes of the per-contrast elicitation ───────────────
    axD = fig.add_subplot(gs[1, 0])
    _panel_label(axD, "D", x=-0.19, y=1.06)
    axD.set_title("What resolution, metric and deliberation each add", fontsize=9, loc="left", pad=6)
    regimes = [("effect_forced", "matrix cell\n(forcibly\noperationalised)", "#4a6fa5"),
               ("effect_rp_rubric", "per contrast,\nrubric", "#8d6e9e"),
               ("effect_rp_direct", "per contrast,\n$g$ forecast", "#d9a25f"),
               ("effect_rp_deliberative", "per contrast,\n$g$ forecast,\ndeliberative", "#c9651f"),
               ("effect_rp_composite", "per contrast,\n$g$ forecast,\ncomposite", "#a03d13")]
    regimes = [(k, lab, col) for k, lab, col in regimes if k in cal]
    xs = np.arange(len(regimes))
    rs = [cal[k]["pearson_r"] for k, _, _ in regimes]
    lo = [cal[k]["pearson_r"] - 1.96 * np.sqrt((1 - cal[k]["pearson_r"] ** 2) / max(cal[k]["n_cells"] - 2, 1))
          for k, _, _ in regimes]
    hi = [cal[k]["pearson_r"] + 1.96 * np.sqrt((1 - cal[k]["pearson_r"] ** 2) / max(cal[k]["n_cells"] - 2, 1))
          for k, _, _ in regimes]
    axD.bar(xs, rs, color=[c for _, _, c in regimes], ec="white", lw=0.7, width=0.62, zorder=3)
    axD.errorbar(xs, rs, yerr=[np.array(rs) - np.array(lo), np.array(hi) - np.array(rs)], fmt="none",
                 ecolor=INK, elinewidth=0.9, capsize=3, zorder=4)
    for i, (k, _, _) in enumerate(regimes):
        axD.text(i, hi[i] + 0.015, f"{rs[i]:.2f}\n{_fmt_p(cal[k]['pearson_perm_p'])}", ha="center",
                 va="bottom", fontsize=6.0)
    axD.axhline(0, color=INK, lw=0.8)
    if has_rp and np.isfinite(stR.get("r_ceiling", np.nan)):
        _annot(axD, f"attainable ceiling from criterion\nreliability: $r$ = {stR['r_ceiling']:.2f}",
               loc="upper left", fontsize=6.0)
    axD.set_xticks(xs)
    axD.set_xticklabels([lab for _, lab, _ in regimes], fontsize=6.6)
    axD.set_ylabel("Pearson $r$ with observed $g$ (95% CI)", fontsize=8)
    axD.set_ylim(min(-0.05, min(lo) - 0.05), max(hi) + 0.22)
    _despine(axD)
    axD.grid(axis="y", lw=0.4, color=GRID, zorder=0)
    axD.set_axisbelow(True)

    # ── E: design-restricted subsets ────────────────────────────────────────
    axE = fig.add_subplot(gs[1, 1])
    _panel_label(axE, "E", x=-0.19, y=1.06)
    axE.set_title("Criterion validity within design subsets", fontsize=9, loc="left", pad=6)
    subs = cal.get("subsets", {})
    names = [("all", "all effects"), ("experimental_induction", "experimental inductions"),
             ("measured_or_correlational", "measured or correlational"),
             ("high_directness", "high-directness outcomes"), ("cyber_context", "cyber context")]
    names = [(k, lab) for k, lab in names if k in subs and "rp_pearson_r" in subs[k]]
    ys = np.arange(len(names))
    for i, (k, _) in enumerate(names):
        s = subs[k]
        axE.scatter(s["forced_pearson_r"], i + 0.17, s=38, color="#4a6fa5", marker="o", ec="white", lw=0.6, zorder=3)
        axE.scatter(s["rp_pearson_r"], i - 0.17, s=44, color="#c9651f", marker="^", ec="white", lw=0.6, zorder=3)
        axE.text(1.01, i, f"n = {s['n']}", transform=axE.get_yaxis_transform(), fontsize=5.9, va="center", color="#666")
        for v, yy_, col in ((s["forced_pearson_r"], i + 0.17, "#4a6fa5"), (s["rp_pearson_r"], i - 0.17, "#c9651f")):
            axE.plot([0, v], [yy_, yy_], color=col, lw=1.0, alpha=0.6, zorder=2)
    axE.axvline(0, color=INK, lw=0.8, ls="--")
    axE.set_yticks(ys)
    axE.set_yticklabels([lab for _, lab in names], fontsize=7)
    axE.set_xlabel("Pearson $r$ with observed $g$", fontsize=8)
    axE.legend(handles=[Line2D([], [], color="#4a6fa5", marker="o", ls="", ms=5, label="forcibly-operationalised"),
                        Line2D([], [], color="#c9651f", marker="^", ls="", ms=5.5, label="resolution-preserved")],
               fontsize=6, loc="lower right", frameon=True, borderpad=0.3)
    _despine(axE)
    axE.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    axE.set_axisbelow(True)

    # ── F: reliability of the stated sign probability ───────────────────────
    axF = fig.add_subplot(gs[1, 2])
    _panel_label(axF, "F", x=-0.19, y=1.06)
    axF.set_title("Calibration of the forecast's sign probability", fontsize=9, loc="left", pad=6)
    if has_rp and "p_positive_delib" in eff.columns:
        d = eff[np.isfinite(eff["p_positive_delib"]) & np.isfinite(eff["g_obs"])]
        pp = np.clip(d["p_positive_delib"].values / 100.0, 0, 1)
        pos = (d["g_obs"].values > 0).astype(float)
        bins = np.array([0, 0.5, 0.7, 0.8, 0.9, 1.0001])
        idx = np.digitize(pp, bins) - 1
        xs_, ys_, ns_ = [], [], []
        for bi in range(len(bins) - 1):
            m = idx == bi
            if m.sum() >= 3:
                xs_.append(pp[m].mean()); ys_.append(pos[m].mean()); ns_.append(int(m.sum()))
        axF.plot([0, 1], [0, 1], color="#999", lw=0.8, ls=":")
        axF.plot(xs_, ys_, color="#c9651f", lw=1.4, zorder=3)
        axF.scatter(xs_, ys_, s=[18 + 2.2 * n for n in ns_], color="#c9651f", ec="white", lw=0.6, zorder=4)
        for x_, y_, n_ in zip(xs_, ys_, ns_):
            axF.text(x_, y_ + 0.05, f"n={n_}", ha="center", fontsize=5.8, color="#555")
        sp = stR.get("sign_probability", {})
        if sp:
            _annot(axF, f"AUC = {sp['auc']:.2f}\nBrier = {sp['brier']:.3f} (base rate {sp['brier_base_rate']:.3f})\n"
                        f"mean $p$ = {sp['mean_p']:.2f}; observed positive = {sp['observed_positive_rate']:.2f}",
                   loc="lower right", fontsize=6.2)
        axF.set_xlim(0, 1.02)
        axF.set_ylim(0, 1.12)
    axF.set_xlabel("Stated probability that $g > 0$", fontsize=8)
    axF.set_ylabel("Observed proportion with $g > 0$", fontsize=8)
    _despine(axF)
    axF.grid(lw=0.4, color=GRID, zorder=0)
    axF.set_axisbelow(True)

    _save(fig, "figS_meta_calibration_diagnostics")


# ════════════════════════════════════════════════════════════════════════════
# SUPPLEMENTARY: test-retest reliability
# ════════════════════════════════════════════════════════════════════════════

def figS_test_retest() -> None:
    m = _load(REL_OUT / "test_retest_metrics.json")
    cells = pd.read_csv(REL_OUT / "test_retest_cells.csv")
    vac = pd.read_csv(REL_OUT / "test_retest_vacus.csv")

    fig = plt.figure(figsize=(12.6, 13.4))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.34, wspace=0.34,
                           left=0.062, right=0.980, top=0.965, bottom=0.048)

    ov = m["ecbss_overall"]

    # ── A: run1 vs run2 ECBSS ───────────────────────────────────────────────
    axA = fig.add_subplot(gs[0, 0])
    _panel_label(axA, "A", x=-0.20, y=1.06)
    axA.set_title("ECBSS agreement across administrations", fontsize=9, loc="left", pad=6)
    hb = axA.hexbin(cells["run1"], cells["run2"], gridsize=42, cmap="Blues", mincnt=1, linewidths=0.15)
    lims = [min(cells[["run1", "run2"]].min()) - 40, max(cells[["run1", "run2"]].max()) + 40]
    axA.plot(lims, lims, color="#c0392b", lw=1.1, ls="--", zorder=4)
    sl, ic = np.polyfit(cells["run1"], cells["run2"], 1)
    axA.plot(np.array(lims), ic + sl * np.array(lims), color=INK, lw=1.3, zorder=4)
    axA.set_xlim(lims); axA.set_ylim(lims)
    axA.set_xlabel("ECBSS, administration 1", fontsize=8)
    axA.set_ylabel("ECBSS, administration 2", fontsize=8)
    cb = fig.colorbar(hb, ax=axA, fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    cb.set_label("Cells", fontsize=6.5)
    _despine(axA)
    _annot(axA, f"N = {ov['n']:,} cells\n$r$ = {ov['pearson_r']:.3f}   $\\rho$ = {ov['spearman_rho']:.3f}\n"
                f"ICC(2,1) = {ov['icc21']:.3f}\nslope = {sl:.2f}", loc="upper left", fontsize=6.4)

    # ── B: Bland-Altman ─────────────────────────────────────────────────────
    axB = fig.add_subplot(gs[0, 1])
    _panel_label(axB, "B", x=-0.20, y=1.06)
    axB.set_title("Difference against mean of the two administrations", fontsize=9, loc="left", pad=6)
    mean = (cells["run1"] + cells["run2"]) / 2
    diff = cells["run2"] - cells["run1"]
    axB.scatter(mean, diff, s=5, color="#34495e", alpha=0.22, lw=0, zorder=2)
    axB.axhline(ov["mean_diff"], color=INK, lw=1.2, zorder=4)
    for k in (1.96, -1.96):
        v = ov["mean_diff"] + k * ov["sd_diff"]
        axB.axhline(v, color="#c0392b", lw=1.0, ls="--", zorder=4)
        axB.text(axB.get_xlim()[1], v, f" {v:+.0f}", fontsize=6, color="#c0392b", va="center")
    axB.axhline(0, color="#999", lw=0.6, ls=":")
    axB.set_xlabel("Mean ECBSS of the two administrations", fontsize=8)
    axB.set_ylabel("Administration 2 $-$ administration 1", fontsize=8)
    _despine(axB)
    axB.grid(lw=0.4, color=GRID, zorder=0)
    axB.set_axisbelow(True)
    _annot(axB, f"bias = {ov['mean_diff']:+.1f}\nLoA = [{ov['loa_low']:.0f}, {ov['loa_high']:.0f}]\n"
                f"SEM = {ov['sem']:.0f}   SDC$_{{95}}$ = {ov['sdc95']:.0f}",
           loc="upper left", fontsize=6.4)

    # ── C: absolute-difference distribution ─────────────────────────────────
    axC = fig.add_subplot(gs[0, 2])
    _panel_label(axC, "C", x=-0.20, y=1.06)
    axC.set_title("Distribution of absolute retest differences", fontsize=9, loc="left", pad=6)
    ad = np.abs(diff)
    axC.hist(ad, bins=np.arange(0, min(ad.max(), 600) + 20, 20), color="#5b7fa8", ec="white", lw=0.5)
    for q, c in [(0.5, "#c0392b"), (0.9, "#e8946a"), (0.95, "#f0c674")]:
        v = np.quantile(ad, q)
        axC.axvline(v, color=c, lw=1.1, ls="--")
        axC.text(v, axC.get_ylim()[1] * 0.60, f" p{int(q*100)} = {v:.0f}", fontsize=6,
                 color=c, rotation=90, va="center")
    axC.set_xlabel("|ECBSS$_2$ $-$ ECBSS$_1$| (rubric points)", fontsize=8)
    axC.set_ylabel("Cells", fontsize=8)
    _despine(axC)
    _annot(axC, "\n".join(
        [f"identical: {ov['pct_within_0']:.0f}%"] +
        [f"within {t}: {ov[f'pct_within_{t}']:.0f}%" for t in (50, 100, 200)] +
        [f"sign agreement: {ov['sign_concordance']*100:.1f}%"]), loc="upper right", fontsize=6.4)

    # ── D: reliability by bias family ───────────────────────────────────────
    axD = fig.add_subplot(gs[1, 0])
    _panel_label(axD, "D", x=-0.28, y=1.06)
    axD.set_title("Reliability within each bias family", fontsize=9, loc="left", pad=6)
    fam = pd.DataFrame(m["ecbss_by_family"]).T.sort_values("icc21")
    ypos = np.arange(len(fam))
    axD.barh(ypos, fam["icc21"], color="#3f6f9c", ec="white", lw=0.7, height=0.62, zorder=3, label="ICC(2,1)")
    axD.scatter(fam["pearson_r"], ypos, s=26, color="#c0392b", marker="D", ec="white",
                lw=0.5, zorder=4, label="Pearson $r$")
    for i, (icc, mad) in enumerate(zip(fam["icc21"], fam["mean_abs_diff"])):
        axD.text(0.012, i, f"MAD = {mad:.0f}", fontsize=5.7, va="center", color="white", fontweight="bold")
    axD.set_yticks(ypos)
    axD.set_yticklabels(fam.index, fontsize=6.7)
    axD.set_xlim(0, 1.04)
    axD.set_xlabel("Agreement coefficient", fontsize=8)
    for t in (0.75, 0.9):
        axD.axvline(t, color="#999", lw=0.6, ls=":")
    axD.legend(fontsize=6, loc="lower right", frameon=True, borderpad=0.3)
    _despine(axD)
    axD.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    axD.set_axisbelow(True)

    # ── E: reliability by emotion cluster ───────────────────────────────────
    axE = fig.add_subplot(gs[1, 1])
    _panel_label(axE, "E", x=-0.22, y=1.06)
    axE.set_title("Reliability within each emotion cluster", fontsize=9, loc="left", pad=6)
    cl = pd.DataFrame(m["ecbss_by_cluster"]).T
    name2id = {v: k for k, v in CLUSTER_LABELS.items()}
    cl = cl.loc[[c for c in CLUSTER_LABELS.values() if c in cl.index]]
    ypos = np.arange(len(cl))
    cols = [CLUSTER_COLORS[name2id[c]] for c in cl.index]
    axE.barh(ypos, cl["icc21"], color=cols, ec="white", lw=0.7, height=0.62, zorder=3)
    axE.scatter(cl["pearson_r"], ypos, s=26, color=INK, marker="D", ec="white", lw=0.5, zorder=4)
    for i, (icc, mad, n) in enumerate(zip(cl["icc21"], cl["mean_abs_diff"], cl["n"])):
        axE.text(0.012, i, f"MAD = {mad:.0f}   n = {int(n)}", fontsize=5.7, va="center",
                 color="white", fontweight="bold")
    axE.set_yticks(ypos)
    axE.set_yticklabels(cl.index, fontsize=7)
    axE.set_xlim(0, 1.04)
    axE.set_xlabel("Agreement coefficient", fontsize=8)
    for t in (0.75, 0.9):
        axE.axvline(t, color="#999", lw=0.6, ls=":")
    axE.legend(handles=[Line2D([], [], color="#777", marker="s", ls="", ms=6, label="ICC(2,1)"),
                        Line2D([], [], color=INK, marker="D", ls="", ms=4.5, label="Pearson $r$")],
               fontsize=6, loc="lower right", frameon=True, borderpad=0.3, framealpha=0.95)
    _despine(axE)
    axE.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    axE.set_axisbelow(True)

    # ── F: affective component reliability ──────────────────────────────────
    axF = fig.add_subplot(gs[1, 2])
    _panel_label(axF, "F", x=-0.22, y=1.06)
    axF.set_title("Reliability of the affective-component ratings", fontsize=9, loc="left", pad=6)
    comp = m["vacus_by_component"]
    dims = ["V", "A", "C", "U", "S"]
    xpos = np.arange(len(dims))
    axF.bar(xpos - 0.19, [comp[d]["icc21"] for d in dims], width=0.36,
            color=[DIM_COLORS[d] for d in dims], ec="white", lw=0.7, label="ICC(2,1)")
    axF.bar(xpos + 0.19, [comp[d]["pearson_r"] for d in dims], width=0.36,
            color=[DIM_COLORS[d] for d in dims], ec="white", lw=0.7, alpha=0.48, label="Pearson $r$")
    for i, d in enumerate(dims):
        axF.text(i - 0.19, comp[d]["icc21"] + 0.012, f"{comp[d]['icc21']:.2f}",
                 ha="center", fontsize=6.2, fontweight="bold")
        axF.text(i + 0.19, comp[d]["pearson_r"] + 0.012, f"{comp[d]['pearson_r']:.2f}",
                 ha="center", fontsize=6.2)
        axF.text(i, 0.10, f"MAD\n{comp[d]['mean_abs_diff']:.0f}", ha="center", fontsize=5.6,
                 color="white", fontweight="bold", linespacing=1.0, va="bottom")
    axF.set_xticks(xpos)
    axF.set_xticklabels([DIM_LABELS[d] for d in dims], fontsize=7)
    axF.set_ylim(0, 1.09)
    axF.set_ylabel("Agreement coefficient", fontsize=8)
    axF.axhline(0.9, color="#999", lw=0.6, ls=":")
    axF.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False,
               borderpad=0.3, ncol=2)
    _despine(axF)
    axF.grid(axis="y", lw=0.4, color=GRID, zorder=0)
    axF.set_axisbelow(True)

    # ── G: coefficient stability ────────────────────────────────────────────
    axG = fig.add_subplot(gs[2, 0])
    _panel_label(axG, "G", x=-0.28, y=1.06)
    axG.set_title("Stability of the confirmatory model coefficients", fontsize=9, loc="left", pad=6)
    cs = m["coefficient_stability"]
    keys = ["V", "A", "C", "U", "S"]
    ypos = np.arange(len(keys))
    for i, k in enumerate(keys):
        p1, s1 = cs["run1"]["params"][k], cs["run1"]["bse"][k]
        p2, s2 = cs["run2"]["params"][k], cs["run2"]["bse"][k]
        axG.plot([p1 - 1.96 * s1, p1 + 1.96 * s1], [i + 0.17] * 2, color="#3f6f9c", lw=1.3)
        axG.scatter(p1, i + 0.17, s=40, color="#3f6f9c", ec="white", lw=0.6, zorder=3)
        axG.plot([p2 - 1.96 * s2, p2 + 1.96 * s2], [i - 0.17] * 2, color="#c0392b", lw=1.3)
        axG.scatter(p2, i - 0.17, s=40, color="#c0392b", marker="s", ec="white", lw=0.6, zorder=3)
    axG.axvline(0, color=INK, lw=0.8, ls="--")
    axG.set_yticks(ypos)
    axG.set_yticklabels([DIM_LABELS[k] for k in keys], fontsize=7.5)
    axG.set_xlabel("Mixed-effects coefficient (ECBSS points)", fontsize=8)
    axG.legend(handles=[Line2D([], [], color="#3f6f9c", marker="o", ls="-", ms=5, label="Administration 1"),
                        Line2D([], [], color="#c0392b", marker="s", ls="-", ms=5, label="Administration 2")],
               fontsize=6, loc="lower left", frameon=True, borderpad=0.3)
    _despine(axG)
    axG.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    axG.set_axisbelow(True)
    _annot(axG, f"$r$ = {cs['pearson_r']:.4f}\nmax |$\\Delta\\beta$| = {cs['max_abs_delta']:.1f}\n"
                f"sign agreement = {cs['sign_agreement']*100:.0f}%", loc="upper right", fontsize=6.4)

    # ── H: partition stability ──────────────────────────────────────────────
    axH = fig.add_subplot(gs[2, 1])
    _panel_label(axH, "H", x=-0.22, y=1.06)
    axH.set_title("Stability of the emotion partition", fontsize=9, loc="left", pad=6)
    conf = np.array(m["partition_stability"]["confusion_matrix"], float)
    norm = conf / np.maximum(conf.sum(axis=1, keepdims=True), 1)
    im = axH.imshow(norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(conf.shape[0]):
        for j in range(conf.shape[1]):
            if conf[i, j] > 0:
                axH.text(j, i, f"{int(conf[i, j])}", ha="center", va="center", fontsize=6.6,
                         color="white" if norm[i, j] > 0.55 else INK, fontweight="bold")
    axH.set_xticks(range(conf.shape[1]))
    axH.set_yticks(range(conf.shape[0]))
    axH.set_xticklabels([CLUSTER_LABELS.get(i, i) for i in range(conf.shape[1])],
                        fontsize=6, rotation=35, ha="right")
    axH.set_yticklabels([CLUSTER_LABELS.get(i, i) for i in range(conf.shape[0])], fontsize=6)
    axH.set_xlabel("Partition from administration 2", fontsize=8)
    axH.set_ylabel("Partition from administration 1", fontsize=8)
    cb = fig.colorbar(im, ax=axH, fraction=0.043, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    cb.set_label("Row proportion", fontsize=6.5)
    for sp in axH.spines.values():
        sp.set_visible(False)
    ps = m["partition_stability"]
    _annot(axH, f"adjusted Rand index = {ps['adjusted_rand_index']:.3f}\n"
                f"{ps.get('n_matched', 0)}/{ps['n_emotions']} emotions "
                f"({ps.get('pct_matched', 0):.0f}%) retained membership",
           loc="upper right", fontsize=6.2)

    # ── I: instrument-level summary ─────────────────────────────────────────
    axI = fig.add_subplot(gs[2, 2])
    _panel_label(axI, "I", x=-0.22, y=1.06)
    axI.set_title("Reliability summary by measurement layer", fontsize=9, loc="left", pad=6)
    layers = [("ECBSS matrix", m["ecbss_overall"]),
              ("V-A-C-U-S ratings", m["vacus_overall"]),
              ("Sensitivity weights", m["sensitivity_weights"])]
    xpos = np.arange(len(layers))
    for i, (name, s) in enumerate(layers):
        axI.bar(i - 0.19, s["icc21"], width=0.36, color="#3f6f9c", ec="white", lw=0.7)
        axI.bar(i + 0.19, s["pearson_r"], width=0.36, color="#c0392b", ec="white", lw=0.7, alpha=0.75)
        axI.text(i - 0.19, s["icc21"] + 0.012, f"{s['icc21']:.3f}", ha="center", fontsize=6.4,
                 fontweight="bold")
        axI.text(i + 0.19, s["pearson_r"] + 0.012, f"{s['pearson_r']:.3f}", ha="center", fontsize=6.4)
        axI.text(i, 0.09, f"n = {s['n']:,}", ha="center", fontsize=5.9, color="white",
                 fontweight="bold", va="bottom")
    axI.set_xticks(xpos)
    axI.set_xticklabels([l[0] for l in layers], fontsize=7)
    axI.set_ylim(0, 1.09)
    axI.set_ylabel("Agreement coefficient", fontsize=8)
    axI.axhline(0.9, color="#999", lw=0.6, ls=":")
    axI.text(len(layers) - 0.55, 0.905, "excellent", fontsize=5.6, color="#888")
    axI.axhline(0.75, color="#999", lw=0.6, ls=":")
    axI.text(len(layers) - 0.55, 0.755, "good", fontsize=5.6, color="#888")
    axI.legend(handles=[Line2D([], [], color="#3f6f9c", marker="s", ls="", ms=6, label="ICC(2,1)"),
                        Line2D([], [], color="#c0392b", marker="s", ls="", ms=6, label="Pearson $r$")],
               fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False,
               borderpad=0.3, ncol=2)
    _despine(axI)
    axI.grid(axis="y", lw=0.4, color=GRID, zorder=0)
    axI.set_axisbelow(True)

    _save(fig, "figS_test_retest")


def run_meta_figures(include_reliability: bool = True) -> None:
    print("=" * 60)
    print("Generating meta-analysis and reliability figures -> " + str(FIG_DIR))
    print("=" * 60)
    fig4_meta_calibration()
    figS_meta_prisma()
    figS_meta_forest()
    figS_meta_evidence()
    figS_meta_calibration_diagnostics()
    if include_reliability:
        figS_test_retest()
    print("Done.")
