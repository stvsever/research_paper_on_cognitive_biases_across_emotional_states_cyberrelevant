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


# ════════════════════════════════════════════════════════════════════════════
# MAIN FIGURE: meta-analytic calibration
# ════════════════════════════════════════════════════════════════════════════

_ROUTE_LABEL = {
    "europepmc_xml": "Europe PMC",
    "pmc_efetch": "PMC",
    "unpaywall_pdf": "OA PDF",
    "unpaywall_html": "OA HTML",
    "cache": "cached",
}


def _prisma_flow(ax, flow: dict) -> None:
    """PRISMA-informed evidence flow: retained stream left, exclusions right.

    Uses the same visual grammar as the taxonomy-curation workflow figure, so the
    two review processes reported in this paper read as one method.
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    hv = flow["harvest"]
    dd = flow["dedup"]
    sc = flow["screen"]
    ft = flow["fulltext"]
    ev = flow["evidence"]
    ex = flow["extract"]
    hm = flow["harm"]

    reasons = sorted(sc.get("exclusion_reason_counts", {}).items(), key=lambda kv: -kv[1])[:4]
    reason_txt = "\n".join(
        f"{k.replace('_', ' ').capitalize()}: n = {v:,}" for k, v in reasons)
    src_txt = ", ".join(f"{k} {v:,}" for k, v in sorted(hv["by_source"].items(), key=lambda kv: -kv[1]))

    rows = [
        ("Identification", "Records identified",
         f"{hv['n_queries']} structured Boolean queries\n{src_txt}\nRecords retrieved: n = {hv['n_raw_records']:,}",
         "Removed before screening",
         f"Duplicate records: n = {dd['n_duplicates_removed']:,}\n"
         f"No abstract or title: n = {dd['n_dropped_no_abstract_or_title']:,}\n"
         f"Unique records: n = {dd['n_unique_records']:,}"),
        ("Screening", "Title and abstract screened",
         f"n = {sc['n_screened']:,} records screened\n"
         f"n = {sc['n_excluded_title_abstract']:,} excluded by the weighted rule set\n"
         f"n = {sc['n_included_title_abstract']:,} retained",
         "Excluded at title/abstract",
         reason_txt),
        ("Retrieval", "Reports sought for retrieval",
         f"n = {ft['n_attempted']:,} prioritised for full-record work\n"
         f"n = {ft['n_retrieved']:,} open-access full texts obtained "
         f"({ft['retrieval_rate']*100:.0f}%)",
         "Not retrieved",
         f"No open-access copy: n = {ft['n_attempted'] - ft['n_retrieved']:,}\n"
         f"Retrieved by best route:\n"
         + ", ".join(f"{_ROUTE_LABEL.get(k, k)} {v:,}"
                     for k, v in sorted(ft.get("by_route", {}).items(), key=lambda kv: -kv[1])[:4])),
        ("Eligibility", "Full records assessed",
         f"n = {ev['n_packets']:,} evidence packets assembled\n"
         f"n = {ex.get('n_records_assessed_full', 0):,} read in full, in codability order\n"
         f"each coded by hand from the packet",
         "Excluded at full record",
         f"Affect not the predictor, outcome\nnot a bias measure, or no\ncomputable statistic: "
         f"n = {ex.get('n_records_excluded_full', 0):,}"),
        ("Inclusion", "Studies contributing effects",
         f"n = {ex['n_studies']:,} studies\n"
         f"n = {hm['n_effects_raw']:,} coded contrasts, {hm['n_effects_aggregated']:,} independent\n"
         f"N = {ex['total_participants']:,} participants",
         "Coverage",
         f"Bias families: {ex['families_covered']}/11\n"
         f"Emotion blocks: {ex['emotion_blocks_covered']}\n"
         f"Years {ex['year_range'][0]}-{ex['year_range'][1]}"),
    ]

    ys = np.linspace(0.900, 0.100, len(rows))
    mh = 0.080
    sh = 0.078
    for i, ((stage, mt, mb, st, sb), y) in enumerate(zip(rows, ys)):
        last = i == len(rows) - 1
        ax.add_patch(FancyBboxPatch((0.012, y - mh), 0.062, 2 * mh,
                                    boxstyle="round,pad=0.004,rounding_size=0.008",
                                    fc="#e7d26d", ec="#c49900", lw=1.1, transform=ax.transAxes, zorder=2))
        ax.text(0.043, y, stage, rotation=90, ha="center", va="center", fontsize=7.0,
                fontweight="bold", color="#4a3d08", transform=ax.transAxes, zorder=3)

        ax.add_patch(FancyBboxPatch((0.090, y - mh), 0.505, 2 * mh,
                                    boxstyle="round,pad=0.005,rounding_size=0.010",
                                    fc="#f7dbd4" if last else "#f2f2f2",
                                    ec=AMP if last else "#8a8a8a",
                                    lw=1.1, transform=ax.transAxes, zorder=2))
        ax.text(0.343, y + mh * 0.60, mt, ha="center", va="center", fontsize=7.2,
                fontweight="bold", color=INK, transform=ax.transAxes, zorder=3)
        ax.text(0.343, y - mh * 0.20, mb, ha="center", va="center", fontsize=6.0,
                color="#333", linespacing=1.30, transform=ax.transAxes, zorder=3)

        ax.add_patch(FancyArrowPatch((0.597, y), (0.628, y), arrowstyle="-|>",
                                     mutation_scale=8, lw=0.9, color="#777",
                                     transform=ax.transAxes, zorder=4))
        ax.add_patch(FancyBboxPatch((0.630, y - sh), 0.358, 2 * sh,
                                    boxstyle="round,pad=0.005,rounding_size=0.010",
                                    fc="#fdf5d9", ec="#bea84f", lw=1.1,
                                    transform=ax.transAxes, zorder=2))
        ax.text(0.809, y + sh * 0.66, st, ha="center", va="center", fontsize=6.6,
                fontweight="bold", color=INK, transform=ax.transAxes, zorder=3)
        ax.text(0.809, y - sh * 0.18, sb, ha="center", va="center", fontsize=5.7,
                color="#333", linespacing=1.30, transform=ax.transAxes, zorder=3)

        if not last:
            ax.add_patch(FancyArrowPatch((0.343, y - mh - 0.004), (0.343, ys[i + 1] + mh + 0.004),
                                         arrowstyle="-|>", mutation_scale=10, lw=1.1,
                                         color="#666", transform=ax.transAxes, zorder=4))


def fig4_meta_calibration() -> None:
    meta = _load(MA_OUT / "08_meta_results.json")
    cal = _load(MA_OUT / "10_calibration_results.json")
    harvest_parts = [json.loads(f.read_text()) for f in sorted(MA_OUT.glob("01_harvest_summary*.json"))]
    by_source: dict[str, int] = {}
    for h in harvest_parts:
        for k, v in h["by_source"].items():
            by_source[k] = by_source.get(k, 0) + v
    flow = {
        "harvest": {"n_raw_records": sum(h["n_raw_records"] for h in harvest_parts),
                    "n_queries": max(h["n_queries"] for h in harvest_parts),
                    "by_source": by_source},
        "dedup": _load(MA_OUT / "02_dedup_summary.json"),
        "screen": _load(MA_OUT / "03_screening_summary.json"),
        "fulltext": _load(MA_OUT / "04_fulltext_summary.json"),
        "evidence": _load(MA_OUT / "05_evidence_summary.json"),
        "extract": _load(MA_OUT / "06_extraction_summary.json"),
        "harm": _load(MA_OUT / "07_harmonisation_summary.json"),
    }
    agg = pd.read_csv(MA_OUT / "07_effects_aggregated.csv")
    eff = pd.read_csv(MA_OUT / "10_criterion_effect.csv")
    cal_mat = pd.read_csv(MA_OUT / "10_ecbss_calibrated_d.csv", index_col="emotion")
    raw_mat = pd.read_csv(ROOT / "src/review_stages/analysis_outputs/ecbss_direct.csv", index_col="emotion")

    fig = plt.figure(figsize=(10.4, 15.4))
    gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.34, wspace=0.30,
                           height_ratios=[1.34, 1.0, 1.0, 1.0],
                           left=0.085, right=0.975, top=0.972, bottom=0.038)

    # ── A: PRISMA-informed evidence flow ────────────────────────────────────
    axA = fig.add_subplot(gs[0, :])
    _panel_label(axA, "A", x=-0.045, y=1.035)
    axA.set_title("Evidence flow from structured search to contributing studies",
                  fontsize=9, loc="left", pad=6)
    _prisma_flow(axA, flow)

    # ── B: forest plot with the raw effect distribution ─────────────────────
    axB = fig.add_subplot(gs[1, 0])
    _panel_label(axB, "B", x=-0.34, y=1.05)
    axB.set_title("Pooled empirical effect by bias family", fontsize=9, loc="left", pad=6)
    fam = pd.DataFrame(meta["by_bias_family"]).T
    fam.index.name = "family"
    fam = fam.reset_index().sort_values("estimate")
    order = list(fam["family"])
    rng = np.random.default_rng(7)
    for i, f in enumerate(order):
        raw = agg[agg["family_label"] == f]
        if len(raw):
            jitter = rng.uniform(-0.21, 0.21, len(raw))
            ss = 3.5 + 20.0 * (1.0 / np.sqrt(np.maximum(raw["var_g"].values, 1e-4))) / \
                max(1.0 / np.sqrt(max(agg["var_g"].min(), 1e-4)), 1e-9)
            axB.scatter(raw["g"], i + jitter, s=np.clip(ss, 3.0, 26.0), color="#9fb4c9",
                        alpha=0.62, ec="none", zorder=2)
            axB.plot([raw["g"].median()] * 2, [i - 0.30, i + 0.30], color="#4a4a4a",
                     lw=1.0, ls=(0, (2.4, 1.6)), zorder=3)
    for i, r in enumerate(fam.itertuples()):
        col = AMP if r.estimate > 0 else ATT
        axB.plot([r.ci_low, r.ci_high], [i, i], color=col, lw=1.5, solid_capstyle="round", zorder=4)
        axB.plot([r.ci_low, r.ci_low], [i - .15, i + .15], color=col, lw=1.0, zorder=4)
        axB.plot([r.ci_high, r.ci_high], [i - .15, i + .15], color=col, lw=1.0, zorder=4)
        axB.scatter(r.estimate, i, s=22 + 5.5 * math.sqrt(max(r.k, 1)), color=col,
                    ec="white", lw=0.7, zorder=5)
    ov = meta["overall"]
    axB.add_patch(Polygon([[ov["ci_low"], -1.05], [ov["estimate"], -0.75],
                           [ov["ci_high"], -1.05], [ov["estimate"], -1.35]],
                          closed=True, fc="#2c3e50", ec="#2c3e50", lw=0.8, zorder=6))
    axB.axvline(0, color=INK, lw=0.8, ls="--", zorder=1)
    axB.set_yticks(list(np.arange(len(fam))) + [-1.05])
    axB.set_yticklabels(order + ["Overall (RE)"], fontsize=7.0)
    axB.get_yticklabels()[-1].set_fontweight("bold")
    axB.set_ylim(-1.95, len(fam) - 0.25)
    lo = min(agg["g"].min(), fam["ci_low"].min()) - 0.15
    hi = max(agg["g"].max(), fam["ci_high"].max()) + 0.15
    axB.set_xlim(lo, hi)
    axB.set_xlabel("Hedges' $g$ (positive = amplifies bias)", fontsize=8)
    for i, r in enumerate(fam.itertuples()):
        axB.text(1.005, i, f"k={int(r.k)}", transform=axB.get_yaxis_transform(),
                 fontsize=5.7, va="center", ha="left", color="#666")
    axB.text(1.005, -1.05, f"k={int(ov['k'])}", transform=axB.get_yaxis_transform(),
             fontsize=5.7, va="center", ha="left", color="#333", fontweight="bold")
    _despine(axB)
    axB.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    axB.legend(handles=[
        Line2D([], [], marker="o", ls="none", color="#9fb4c9", ms=3.6, label="individual effect"),
        Line2D([], [], color="#4a4a4a", lw=1.0, ls=(0, (2.4, 1.6)), label="family median"),
        Line2D([], [], color=AMP, marker="o", ls="-", ms=4.0, label="pooled RE mean, 95% CI"),
    ], fontsize=5.4, loc="lower right", frameon=True, borderpad=0.28, labelspacing=0.22,
        handlelength=1.5, framealpha=0.93)
    _annot(axB, f"Overall $g$ = {ov['estimate']:.2f} [{ov['ci_low']:.2f}, {ov['ci_high']:.2f}]\n"
                f"$I^2$ = {ov['I2']:.0f}%, $\\tau^2$ = {ov['tau2']:.3f}\n"
                f"median $g$ = {agg['g'].median():.2f}, {(agg['g'] > 0).mean()*100:.0f}% amplifying",
           loc="lower left", fontsize=6.2)

    # ── C: two elicitation tracks against the same benchmark ────────────────
    axC = fig.add_subplot(gs[1, 1])
    _panel_label(axC, "C", x=-0.15, y=1.05)
    axC.set_title("Elicited score against empirical effect, by elicitation track",
                  fontsize=9, loc="left", pad=6)
    tracks = [
        ("ecbss_forced", "effect_forced", "Forced-operationalisation", "#5b7fa8", "o"),
        ("ecbss_rp", "effect_resolution_preserved", "Resolution-preserved", "#c76a1f", "^"),
    ]
    y = eff["g_obs"].values
    handles = []
    txt_lines = []
    for xcol, key, label, col, mk in tracks:
        if key not in cal or xcol not in eff:
            continue
        st = cal[key]
        d = eff[np.isfinite(eff[xcol])]
        xx = d[xcol].values / 1000.0
        yy = d["g_obs"].values
        w = 1.0 / np.maximum(d["var_obs"].values, 1e-6)
        sz = 8 + 30 * (w - w.min()) / max(w.max() - w.min(), 1e-9)
        axC.scatter(xx, yy, s=sz, color=col, alpha=0.55, ec="white", lw=0.35, marker=mk, zorder=3)
        gx = np.linspace(xx.min() - 0.03, xx.max() + 0.03, 120)
        gy = st["intercept"] + st["slope_d_per_1000_ecbss"] * gx
        axC.plot(gx, gy, color=col, lw=2.0, zorder=5)
        resid = yy - (st["intercept"] + st["slope_d_per_1000_ecbss"] * xx)
        s_e = np.sqrt(np.sum(w * resid**2) / max(len(xx) - 2, 1) / np.mean(w))
        band = 1.96 * s_e * np.sqrt(1 / len(xx) + (gx - xx.mean())**2 / max(np.sum((xx - xx.mean())**2), 1e-9))
        axC.fill_between(gx, gy - band, gy + band, color=col, alpha=0.13, lw=0, zorder=1)
        handles.append(Line2D([], [], color=col, marker=mk, ls="-", ms=4.6, lw=1.8, label=label))
        txt_lines.append(f"{label[:9]}.: $r$ = {st['pearson_r']:.2f} ({_fmt_p(st['pearson_perm_p'])}), "
                         f"$b$ = {st['slope_d_per_1000_ecbss']:.2f} ({_fmt_p(st['slope_p'])})")
    axC.axhline(0, color="#999", lw=0.6, ls=":")
    axC.axvline(0, color="#999", lw=0.6, ls=":")
    axC.set_xlabel("Elicited ECBSS / 1000", fontsize=8)
    axC.set_ylabel("Observed Hedges' $g$", fontsize=8)
    _despine(axC)
    axC.grid(lw=0.4, color=GRID, zorder=0)
    axC.set_ylim(min(y) - 0.30, max(y) + 0.62)
    axC.legend(handles=handles, fontsize=5.8, loc="lower right", frameon=True,
               borderpad=0.3, labelspacing=0.25, framealpha=0.93)
    tc = cal.get("track_comparison", {})
    extra = (f"\nMAE {tc['mae_forced']:.3f} vs {tc['mae_resolution_preserved']:.3f} "
             f"({_fmt_p(tc.get('wilcoxon_p'))})" if tc.get("n_paired") else "")
    _annot(axC, "\n".join(txt_lines) + f"\n{len(eff)} independent effects" + extra,
           loc="upper left", fontsize=5.9)

    # ── D: recovery accuracy of both tracks ─────────────────────────────────
    axD = fig.add_subplot(gs[2, 0])
    _panel_label(axD, "D", x=-0.16, y=1.05)
    axD.set_title("Recovery accuracy against the empirical benchmark", fontsize=9, loc="left", pad=6)
    labels = ["raw\nrubric", "calibrated", "5-fold\nCV", "leave-family-\nout CV"]
    keys = ["mae_uncalibrated", "mae_calibrated", "kfold_mae", "leave_one_family_out_mae"]
    xpos = np.arange(len(labels))
    width = 0.36
    base = cal["effect_forced"]["constant_predictor_mae"]
    for j, (xcol, key, label, col, _mk) in enumerate(tracks):
        if key not in cal:
            continue
        st = cal[key]
        vals = [st.get(k, np.nan) for k in keys]
        bars = axD.bar(xpos + (j - 0.5) * width, vals, width=width * 0.92, color=col,
                       ec="white", lw=0.7, label=label, zorder=3)
        for r, v in zip(bars, vals):
            if np.isfinite(v):
                axD.text(r.get_x() + r.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center",
                         va="bottom", fontsize=5.7, color=INK, rotation=90)
    axD.axhline(base, color="#9a9a9a", lw=1.0, ls="--", zorder=2)
    axD.text(len(labels) - 0.52, base, f" constant predictor {base:.3f}", fontsize=5.9,
             color="#666", va="bottom", ha="right")
    axD.set_xticks(xpos)
    axD.set_xticklabels(labels, fontsize=6.6)
    axD.set_ylabel("Mean absolute error in Hedges' $g$", fontsize=8)
    allv = [cal[k].get(m, np.nan) for _, k, _, _, _ in tracks if k in cal for m in keys]
    axD.set_ylim(0, np.nanmax(allv + [base]) * 1.34)
    _despine(axD)
    axD.grid(axis="y", lw=0.4, color=GRID, zorder=0)
    axD.set_axisbelow(True)
    axD.legend(fontsize=5.8, loc="upper left", frameon=True, borderpad=0.3, labelspacing=0.25)
    stF = cal["effect_forced"]
    _annot(axD,
           f"sign agreement = {stF['directional_concordance']*100:.0f}% "
           f"(base rate {stF['majority_class_baseline']*100:.0f}%, "
           f"{_fmt_p(stF['directional_p_vs_baseline'])})\n"
           f"ICC(2,1) = {stF['icc']['icc21']:.2f} forced, "
           f"{cal['effect_resolution_preserved']['icc']['icc21']:.2f} resolution-preserved",
           loc="upper right", fontsize=5.9)

    # ── E: the fitted conversion from rubric points to g ────────────────────
    axE = fig.add_subplot(gs[2, 1])
    _panel_label(axE, "E", x=-0.15, y=1.05)
    axE.set_title("Calibrated ECBSS scale", fontsize=9, loc="left", pad=6)
    a = cal["calibration_applied"]["intercept"]
    b = cal["calibration_applied"]["slope_d_per_1000_ecbss"]
    ee = np.linspace(-1000, 1000, 400)
    dd = a + b * ee / 1000.0
    rp = cal.get("effect_resolution_preserved")
    dd_rp = (rp["intercept"] + rp["slope_d_per_1000_ecbss"] * ee / 1000.0) if rp else None

    # The panel is scaled to the map that is actually applied to the matrix, so
    # the Cohen bands stay readable; the steeper resolution-preserved map runs
    # past the frame, which is itself the point of showing them together.
    ylo = float(min(dd.min(), -0.25) - 0.62)
    yhi = float(max(dd.max(), 0.25) + 0.42)
    for lo_, hi_, colr in [(0.0, 0.2, "#fbfbfb"), (0.2, 0.5, "#fdf1ee"),
                           (0.5, 0.8, "#fbdfd7"), (0.8, 3.0, "#f7c6b8")]:
        axE.axhspan(lo_, hi_, color=colr, lw=0, zorder=0)
        axE.axhspan(-hi_, -lo_, color=colr, lw=0, zorder=0)
    counts, edges = np.histogram(raw_mat.stack().values, bins=48, range=(-1000, 1000))
    hist_top = ylo + 0.30 * (yhi - ylo)
    scaled = ylo + (counts / counts.max()) * 0.28 * (yhi - ylo)
    axE.stairs(scaled, edges, baseline=ylo, fill=True, color="#5b7fa8", alpha=0.32,
               lw=0.6, ec="#3f6f9c", zorder=2)
    axE.text(1020, ylo + 0.015 * (yhi - ylo), "distribution of the 2,629 elicited cells",
             fontsize=5.8, color="#3f6f9c", va="bottom", ha="right", zorder=7)
    _ = hist_top
    if dd_rp is not None:
        axE.plot(ee, dd_rp, color="#c76a1f", lw=1.7, ls=(0, (4.5, 2.2)), zorder=5)
    axE.plot(ee, dd, color="white", lw=4.2, solid_capstyle="round", zorder=5.5)
    axE.plot(ee, dd, color=INK, lw=2.4, solid_capstyle="round", zorder=6)
    axE.axhline(0, color="#8a8a8a", lw=0.7, ls=":", zorder=4)
    axE.axvline(0, color="#8a8a8a", lw=0.7, ls=":", zorder=4)
    for v in (-1000, -500, 0, 500, 1000):
        gv = a + b * v / 1000.0
        axE.plot([v], [gv], "o", ms=4.4, color=INK, mec="white", mew=0.8, zorder=8)
        axE.annotate(f"{gv:+.2f}", (v, gv), textcoords="offset points", xytext=(5, 7),
                     fontsize=6.3, fontweight="bold", color=INK, zorder=8)
    axE.set_xlabel("ECBSS (rubric scale)", fontsize=8)
    axE.set_ylabel("Calibrated Hedges' $g$", fontsize=8)
    axE.set_xlim(-1050, 1050)
    axE.set_ylim(ylo, yhi)
    _despine(axE)
    band_h = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="#dcdcdc", lw=0.3)
              for c in ["#fbfbfb", "#fdf1ee", "#fbdfd7", "#f7c6b8"]]
    leg1 = axE.legend(band_h, ["negligible", "small", "medium", "large"], fontsize=5.6,
                      loc="lower right", frameon=True, title="Cohen benchmark",
                      title_fontsize=5.8, handlelength=1.1, borderpad=0.28, labelspacing=0.18)
    axE.add_artist(leg1)
    line_h = [Line2D([], [], color=INK, lw=2.2, label="applied map (forced-op.)")]
    if dd_rp is not None:
        line_h.append(Line2D([], [], color="#c76a1f", lw=1.6, ls=(0, (4.5, 2.2)),
                             label="resolution-preserved map"))
    axE.legend(handles=line_h, fontsize=5.7, loc="upper left", frameon=True,
               borderpad=0.3, labelspacing=0.22, framealpha=0.93)

    # ── F: component coefficients, empirical against elicited ───────────────
    axF = fig.add_subplot(gs[3, 0])
    _panel_label(axF, "F", x=-0.24, y=1.05)
    axF.set_title("Affective-component coefficients: empirical vs elicited", fontsize=9, loc="left", pad=6)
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
        axF.plot([emp_lo[i], emp_hi[i]], [yy[i] + off] * 2, color="#2e7d5b", lw=1.3, solid_capstyle="round")
        axF.scatter(emp[i], yy[i] + off, s=44, color="#2e7d5b", marker="o", ec="white", lw=0.7, zorder=3)
        axF.plot([llm[i] - 1.96 * llm_se[i], llm[i] + 1.96 * llm_se[i]], [yy[i] - off] * 2,
                 color=ACCENT, lw=1.3, solid_capstyle="round")
        axF.scatter(llm[i], yy[i] - off, s=44, color=ACCENT, marker="s", ec="white", lw=0.7, zorder=3)
        m = _sig_marker(emp_p[i])
        if m:
            axF.text(emp_hi[i] + 0.03, yy[i] + off, m, fontsize=7, va="center", color="#2e7d5b")
    axF.axvline(0, color=INK, lw=0.8, ls="--")
    axF.set_yticks(yy)
    axF.set_yticklabels([DIM_LABELS[d] for d in dims], fontsize=7.8)
    axF.set_xlabel("Coefficient (Hedges' $g$ per unit component)", fontsize=8)
    axF.set_ylim(-0.65, len(dims) - 0.35)
    _despine(axF)
    axF.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    axF.set_axisbelow(True)
    rr = stats.pearsonr(np.array(emp), np.array(llm))
    axF.legend(handles=[Line2D([], [], color="#2e7d5b", marker="o", ls="-", ms=5,
                               label=f"Meta-regression (k = {mr['k']})"),
                        Line2D([], [], color=ACCENT, marker="s", ls="-", ms=5,
                               label="LLM mixed model (calibrated)")],
               fontsize=5.9, loc="lower left", frameon=True, borderpad=0.32, labelspacing=0.25)
    _annot(axF, f"profile agreement $r$ = {rr[0]:.2f}\n"
                f"sign agreement = {np.mean(np.sign(emp) == np.sign(llm))*100:.0f}%\n"
                f"meta-regression $R^2$ = {mr['r2']:.2f}", loc="upper right", fontsize=6.2)

    # ── G: family marginals, empirical against calibrated elicited ──────────
    axG = fig.add_subplot(gs[3, 1])
    _panel_label(axG, "G", x=-0.22, y=1.05)
    axG.set_title("Family marginals: empirical vs calibrated elicited", fontsize=9, loc="left", pad=6)
    fmar = pd.read_csv(MA_OUT / "10_criterion_family.csv")
    fmar["g_cal"] = a + b * fmar["ecbss"] / 1000.0
    fmar = fmar.sort_values("g_obs")
    yg = np.arange(len(fmar))
    for i, r in enumerate(fmar.itertuples()):
        axG.plot([r.g_cal, r.g_obs], [i, i], color="#b6b6b6", lw=1.1, zorder=2)
    axG.scatter(fmar["g_cal"], yg, s=38, color=ACCENT, marker="s", ec="white", lw=0.6,
                zorder=3, label="calibrated elicited")
    axG.scatter(fmar["g_obs"], yg, s=42, color="#2e7d5b", marker="o", ec="white", lw=0.6,
                zorder=3, label="empirical pooled")
    axG.axvline(0, color=INK, lw=0.8, ls="--", zorder=1)
    axG.set_yticks(yg)
    axG.set_yticklabels(fmar["family_label"], fontsize=6.8)
    axG.set_xlabel("Hedges' $g$", fontsize=8)
    axG.set_ylim(-0.7, len(fmar) - 0.3)
    _despine(axG)
    axG.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    axG.set_axisbelow(True)
    axG.legend(fontsize=5.9, loc="lower right", frameon=True, borderpad=0.3, labelspacing=0.25)
    ag = cal["aggregate_agreement"]
    _annot(axG, f"rank agreement $\\rho$ = {ag['family_rank_spearman']:.2f} "
                f"({_fmt_p(ag['family_rank_p'])})\n"
                f"amplifying: {ag['pct_amplifying_llm']:.0f}% elicited vs "
                f"{ag['pct_amplifying_empirical']:.0f}% empirical\n"
                f"sign disagreements: {len(ag['families_with_sign_disagreement'])}/11",
           loc="upper left", fontsize=6.0)

    _save(fig, "fig4_meta_calibration")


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
    height = float(np.clip(0.040 * n_eff + 2.2, 6.5, 12.6))
    fig, axA = plt.subplots(figsize=(9.6, height))
    fig.subplots_adjust(left=0.30, right=0.985, top=0.965, bottom=0.055)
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
    axA.set_ylim(-1.5, y)
    axA.set_xlim(np.percentile(agg["g"] - 1.96 * agg["se_g"], 1) - 0.2,
                 np.percentile(agg["g"] + 1.96 * agg["se_g"], 99) + 0.2)
    axA.set_xlabel("Hedges' $g$ (positive = emotion amplifies bias-consistent responding)", fontsize=8)
    _despine(axA)
    axA.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    axA.set_axisbelow(True)
    _annot(axA, f"{n_eff} independent effects from "
                f"{agg['study_key'].nunique()} studies\noverall $g$ = {ov['estimate']:.2f} "
                f"[{ov['ci_low']:.2f}, {ov['ci_high']:.2f}]", loc="lower right", fontsize=6.4)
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
    axC.set_xlim(0, 108)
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
    axFi = axF.inset_axes([0.56, 0.55, 0.42, 0.42])
    axFi.hist(np.log10(raw["n_analysis"].clip(lower=5)), bins=18, color="#c0392b", ec="white", lw=0.5)
    axFi.set_xlabel("$\\log_{10}$ N", fontsize=6)
    axFi.set_ylabel("Contrasts", fontsize=6)
    axFi.tick_params(labelsize=5.5)
    _despine(axFi)
    _annot(axF, f"median N = {raw['n_analysis'].median():.0f}\n"
                f"total participants = {int(raw.groupby('study_key')['n_analysis'].max().sum()):,}",
           loc="upper left", fontsize=6.4)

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
# SUPPLEMENTARY: calibration diagnostics
# ════════════════════════════════════════════════════════════════════════════

def figS_meta_calibration_diagnostics() -> None:
    cal = _load(MA_OUT / "10_calibration_results.json")
    blk = pd.read_csv(MA_OUT / "10_criterion_block.csv")
    clu = pd.read_csv(MA_OUT / "10_criterion_cluster.csv")
    fam = pd.read_csv(MA_OUT / "10_criterion_family.csv")
    cal_mat = pd.read_csv(MA_OUT / "10_ecbss_calibrated_d.csv", index_col="emotion")
    raw_mat = pd.read_csv(ROOT / "src/review_stages/analysis_outputs/ecbss_direct.csv", index_col="emotion")

    a = cal["calibration_applied"]["intercept"]
    b = cal["calibration_applied"]["slope_d_per_1000_ecbss"]
    lvl = cal["calibration_applied"]["level"]
    stat = cal[lvl]

    fig = plt.figure(figsize=(13.6, 9.2))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.32,
                           left=0.055, right=0.985, top=0.955, bottom=0.07)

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
            _annot(ax, f"cells = {len(df)}\n$r$ = {r:.2f} ({_fmt_p(p)})\nslope = {coef[0]:.3f}",
                   loc="upper left", fontsize=6.4)
        ax.axhline(0, color="#999", lw=0.6, ls=":")
        ax.axvline(0, color="#999", lw=0.6, ls=":")
        ax.set_title(title, fontsize=9, loc="left", pad=6)
        ax.set_xlabel("Mean ECBSS / 1000", fontsize=8)
        ax.set_ylabel("Pooled Hedges' $g$", fontsize=8)
        _despine(ax)
        ax.grid(lw=0.4, color=GRID, zorder=0)
        ax.set_axisbelow(True)

    axA = fig.add_subplot(gs[0, 0])
    _panel_label(axA, "A", x=-0.19, y=1.06)
    _scatter(axA, clu, "Emotion cluster x bias family", "#3f6f9c")

    axB = fig.add_subplot(gs[0, 1])
    _panel_label(axB, "B", x=-0.19, y=1.06)
    _scatter(axB, fam, "Bias-family marginals", "#2e7d5b")

    # ── C: Bland-Altman ─────────────────────────────────────────────────────
    axC = fig.add_subplot(gs[0, 2])
    _panel_label(axC, "C", x=-0.19, y=1.06)
    axC.set_title("Bland-Altman agreement after calibration", fontsize=9, loc="left", pad=6)
    pred = a + b * blk["ecbss"].values / 1000.0
    obs = blk["g_obs"].values
    mean = (pred + obs) / 2
    diff = pred - obs
    axC.scatter(mean, diff, s=22, color="#7a5195", alpha=0.8, ec="white", lw=0.5, zorder=3)
    md, sd = float(np.mean(diff)), float(np.std(diff, ddof=1))
    axC.axhline(md, color=INK, lw=1.2)
    for k, ls in [(1.96, "--"), (-1.96, "--")]:
        axC.axhline(md + k * sd, color="#c0392b", lw=1.0, ls=ls)
        axC.text(axC.get_xlim()[1], md + k * sd, f" {md + k*sd:+.2f}", fontsize=6,
                 color="#c0392b", va="center")
    axC.axhline(0, color="#999", lw=0.6, ls=":")
    axC.set_xlabel("Mean of calibrated and observed $g$", fontsize=8)
    axC.set_ylabel("Calibrated $-$ observed", fontsize=8)
    _despine(axC)
    axC.grid(lw=0.4, color=GRID, zorder=0)
    axC.set_axisbelow(True)
    _annot(axC, f"bias = {md:+.3f}\nLoA = [{md-1.96*sd:.2f}, {md+1.96*sd:.2f}]",
           loc="upper left", fontsize=6.4)

    # ── D: linear vs isotonic calibration ───────────────────────────────────
    axD = fig.add_subplot(gs[1, 0])
    _panel_label(axD, "D", x=-0.19, y=1.06)
    axD.set_title("Linear versus monotone calibration map", fontsize=9, loc="left", pad=6)
    from sklearn.isotonic import IsotonicRegression
    x = blk["ecbss"].values / 1000.0
    y = blk["g_obs"].values
    w = 1.0 / np.maximum(blk["var_obs"].values, 1e-6)
    iso = IsotonicRegression(out_of_bounds="clip").fit(x, y, sample_weight=w)
    xs = np.linspace(x.min(), x.max(), 200)
    axD.scatter(x, y, s=18, color="#b0b0b0", ec="white", lw=0.4, zorder=2)
    axD.plot(xs, a + b * xs, color=INK, lw=1.7, label="weighted linear", zorder=4)
    axD.plot(xs, iso.predict(xs), color="#c0392b", lw=1.5, ls="--", label="isotonic", zorder=4)
    axD.set_xlabel("Mean ECBSS / 1000", fontsize=8)
    axD.set_ylabel("Hedges' $g$", fontsize=8)
    axD.legend(fontsize=6.2, loc="upper left", frameon=True, borderpad=0.3)
    _despine(axD)
    axD.grid(lw=0.4, color=GRID, zorder=0)
    axD.set_axisbelow(True)
    _annot(axD, f"linear MAE = {stat['mae_calibrated']:.3f}\nisotonic MAE = {stat['isotonic_mae']:.3f}",
           loc="lower right", fontsize=6.4)

    # ── E: rubric versus calibrated distribution ────────────────────────────
    axE = fig.add_subplot(gs[1, 1])
    _panel_label(axE, "E", x=-0.19, y=1.06)
    axE.set_title("Score distribution before and after calibration", fontsize=9, loc="left", pad=6)
    axE.hist(raw_mat.stack().values / 1000.0, bins=46, color="#8fa9c2", alpha=0.75,
             lw=0.4, ec="white", label="rubric ECBSS / 1000")
    axE.hist(cal_mat.stack().values, bins=46, color="#c0392b", alpha=0.62,
             lw=0.4, ec="white", label="calibrated $g$")
    axE.axvline(0, color="#666", lw=0.7, ls=":")
    for t, lab in [(0.2, "small"), (0.5, "medium"), (0.8, "large")]:
        axE.axvline(t, color="#999", lw=0.6, ls="--")
        axE.text(t, axE.get_ylim()[1] * 0.97, f" {lab}", fontsize=5.6, color="#777",
                 rotation=90, va="top")
    axE.set_xlabel("Effect magnitude", fontsize=8)
    axE.set_ylabel("Emotion-family cells", fontsize=8)
    axE.legend(fontsize=6.2, loc="upper left", frameon=True, borderpad=0.3)
    _despine(axE)
    _annot(axE, f"calibrated mean = {cal_mat.stack().mean():.2f}\n"
                f"calibrated SD = {cal_mat.stack().std():.2f}\n"
                f"|g| > 0.5 in {100*np.mean(np.abs(cal_mat.stack().values) > 0.5):.0f}% of cells",
           loc="upper right", fontsize=6.3)

    # ── F: metric summary ───────────────────────────────────────────────────
    axF = fig.add_subplot(gs[1, 2])
    _panel_label(axF, "F", x=-0.19, y=1.06)
    axF.set_title("Validation metrics across criterion levels", fontsize=9, loc="left", pad=6)
    metrics = [("Pearson $r$", "pearson_r"), ("Spearman $\\rho$", "spearman_rho"),
               ("ICC(2,1)", None), ("Sign concordance", "directional_concordance"),
               ("Sign gain over base rate", "__signgain__"), ("$R^2_w$", "r2_weighted")]
    levels = [("block", "Block x family"), ("cluster", "Cluster x family"), ("family", "Family")]
    M = np.full((len(metrics), len(levels)), np.nan)
    for j, (lv, _) in enumerate(levels):
        s = cal.get(lv, {})
        if "pearson_r" not in s:
            continue
        for i, (_, key) in enumerate(metrics):
            if key is None:
                M[i, j] = s["icc"]["icc21"]
            elif key == "__signgain__":
                M[i, j] = s["directional_concordance"] - s["majority_class_baseline"]
            else:
                M[i, j] = s.get(key, np.nan)
    im = axF.imshow(M, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                axF.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.4,
                         fontweight="bold", color="#1a1a1a")
    axF.set_xticks(range(len(levels)))
    axF.set_xticklabels([l[1] for l in levels], fontsize=7)
    axF.set_yticks(range(len(metrics)))
    axF.set_yticklabels([m[0] for m in metrics], fontsize=7)
    axF.set_xticks(np.arange(-.5, len(levels), 1), minor=True)
    axF.set_yticks(np.arange(-.5, len(metrics), 1), minor=True)
    axF.grid(which="minor", color="white", lw=1.4)
    axF.tick_params(which="minor", length=0)
    for sp in axF.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=axF, fraction=0.042, pad=0.03)
    cb.ax.tick_params(labelsize=6)
    cb.set_label("Agreement", fontsize=7)
    counts = " | ".join(f"{l[1]}: {cal.get(l[0], {}).get('n_cells', 0)} cells" for l in levels)
    bases = " | ".join(f"base rate {cal.get(l[0], {}).get('majority_class_baseline', float('nan'))*100:.0f}%"
                       for l in levels)
    axF.set_xlabel(counts + "\n" + bases, fontsize=6.0)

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
    figS_meta_forest()
    figS_meta_evidence()
    figS_meta_calibration_diagnostics()
    if include_reliability:
        figS_test_retest()
    print("Done.")
