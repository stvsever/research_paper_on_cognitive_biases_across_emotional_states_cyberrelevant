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
MA_DATA = ROOT / "src/meta_analysis/data"
REL_OUT = ROOT / "src/review_stages/19_reliability_test_retest/outputs"

INK = "#1a1a1a"
GRID = "#d9d9d9"
AMP = "#c0392b"
ATT = "#1a6fa3"
NEUT = "#7f8c8d"
ACCENT = "#6a3d9a"


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


KEY_EFF = ["study_key", "bias_family", "emotion_block"]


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
    "openalex_pdf": "OA PDF",
    "openalex_html": "OA HTML",
    "cache": "cached",
}


# ════════════════════════════════════════════════════════════════════════════
# MAIN FIGURE: meta-analytic benchmark and forecast recovery (four panels)
# ════════════════════════════════════════════════════════════════════════════

TRACK_STYLE = {
    "rp": {"color": "#c9651f", "marker": "^", "label": "Resolution-preserved (per-contrast forecast)"},
}
EMP = "#2e7d5b"
COHEN_BANDS = [(0.0, 0.2, "#fbfbfb", "negligible"), (0.2, 0.5, "#fdf1ee", "small"),
               (0.5, 0.8, "#fbdfd7", "medium"), (0.8, 3.0, "#f7c6b8", "large")]


def _nudge(ax, dx: float, label: str, lx: float, ly: float) -> None:
    """Move a panel sideways by dx (figure fraction) while its panel letter keeps its place."""
    p = ax.get_position()
    ax.set_position([p.x0 + dx, p.y0, p.width, p.height])
    _panel_label(ax, label, x=lx - dx / p.width, y=ly)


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


FORECASTS = ROOT / "src/review_stages/23_leaf_rescore/forecasts"


def _family_colours() -> dict[str, str]:
    """Family label -> the colour the family has in Figure 1 (taxonomy order, validated palette)."""
    from analysis.data_loader import load_taxonomy
    from analysis.visualizations_v2 import FAMILY_COLORS_CB
    _, tax = load_taxonomy()
    fams = list(pd.unique(tax["family"]))
    return {FAMILY_SHORT.get(f, f): FAMILY_COLORS_CB[i] for i, f in enumerate(fams)}


def fig4_meta_calibration() -> None:
    """Figure 5: the meta-analytic benchmark and the recovery of the observed effects by the
    five-model mean of the per-contrast forecasts (one point per independent effect)."""
    from analysis.visualizations_v2 import _sans_figure

    @_sans_figure
    def _draw() -> None:
        meta = _load(MA_OUT / "08_meta_results.json")
        ref = _load(FORECASTS / "reference_values.json")
        ag = ref["agreement"]
        eff = pd.read_csv(FORECASTS / "effects.csv")
        agg = pd.read_csv(MA_OUT / "07_effects_aggregated.csv")
        fcol = _family_colours()
        ov = meta["overall"]
        fs, fst = 6.6, 7.5

        fig = plt.figure(figsize=(7.2, 6.9))
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.64, height_ratios=[1.12, 1.0],
                               left=0.142, right=0.988, top=0.955, bottom=0.075)

        # A: pooled effect per family over the independent effects
        axA = fig.add_subplot(gs[0, 0])
        fam = pd.DataFrame(meta["by_bias_family"]).T
        fam.index.name = "family"
        fam = fam.reset_index().sort_values("estimate")
        order = list(fam["family"])
        rng = np.random.default_rng(7)
        for i, f in enumerate(order):
            raw = agg[agg["family_label"] == f]
            c = fcol.get(f, "#888888")
            ss = 2.0 + 14.0 * np.sqrt(1.0 / np.maximum(raw["var_g"].values, 1e-3)) / np.sqrt(1.0 / max(agg["var_g"].min(), 1e-3))
            axA.scatter(raw["g"], i + rng.uniform(-0.24, 0.24, len(raw)), s=np.clip(ss, 2.0, 16.0), color=c,
                        alpha=0.30, ec="none", zorder=2)
        for i, r in enumerate(fam.itertuples()):
            c = fcol.get(r.family, "#444444")
            axA.plot([r.ci_low_kh, r.ci_high_kh], [i, i], color=c, lw=2.2, solid_capstyle="round", zorder=4)
            axA.scatter(r.estimate, i, s=26, color=c, ec="white", lw=0.8, zorder=5)
            axA.text(1.01, i, f"{int(r.k)}", transform=axA.get_yaxis_transform(), fontsize=fs - 0.3, va="center",
                     ha="left", color="#666666")
        axA.add_patch(Polygon([[ov["ci_low_kh"], -1.1], [ov["estimate"], -0.8], [ov["ci_high_kh"], -1.1],
                               [ov["estimate"], -1.4]], closed=True, fc="#2c3e50", ec="#2c3e50", lw=0.8, zorder=6))
        axA.text(1.01, -1.1, f"{int(ov['k'])}", transform=axA.get_yaxis_transform(), fontsize=fs - 0.3, va="center",
                 ha="left", color="#333333", fontweight="bold")
        axA.text(1.01, len(fam) - 0.2, "$k$", transform=axA.get_yaxis_transform(), fontsize=fs, ha="left", color="#666666")
        axA.axvline(0, color=INK, lw=0.7, ls="--", zorder=1)
        axA.set_yticks(list(range(len(fam))) + [-1.1])
        axA.set_yticklabels(order + ["Overall"], fontsize=fs)
        axA.get_yticklabels()[-1].set_fontweight("bold")
        axA.set_ylim(-1.8, len(fam) - 0.3)
        axA.set_xlim(-1.6, 2.4)
        axA.set_xlabel("Hedges' $g$ (positive: bias amplified)", fontsize=fs + 0.2)
        axA.set_title("Pooled effect per family (95% CI)", fontsize=fst, loc="left", color="#444444")
        axA.tick_params(labelsize=fs)
        _despine(axA)
        axA.grid(axis="x", lw=0.4, color=GRID, zorder=0)
        axA.set_axisbelow(True)
        _annot(axA, f"$g$ = {ov['estimate']:.2f} [{ov['ci_low_kh']:.2f}, {ov['ci_high_kh']:.2f}]\n"
                    f"$I^2$ = {ov['I2']:.0f}%, {int(ov['n_studies'])} studies", loc="lower right", fontsize=fs - 0.2)
        _panel_label(axA, "A", x=-0.56, y=1.07)

        # B: five-model mean forecast against the observed effect
        axB = fig.add_subplot(gs[0, 1])
        x, y = eff["F"].to_numpy(), eff["g"].to_numpy()
        w = 1.0 / (eff["var_g"].to_numpy() + float(ov["tau2"]))
        n_eff = eff.merge(agg[KEY_EFF + ["n_analysis"]], on=KEY_EFF, how="left")["n_analysis"].to_numpy(dtype=float)
        logn = np.log10(np.clip(np.nan_to_num(n_eff, nan=np.nanmedian(n_eff)), 10, None))
        sz = 1.5 + 9.0 * (logn - logn.min()) / max(logn.max() - logn.min(), 1e-9)
        axB.scatter(x, y, s=sz, c=[fcol.get(f, "#888888") for f in eff["family_label"]], alpha=0.38, ec="none",
                    zorder=4)
        import statsmodels.api as sm
        for f, sub in eff.groupby("family_label"):
            if len(sub) < 5:
                continue
            ws = 1.0 / (sub["var_g"].to_numpy() + float(ov["tau2"]))
            fit = sm.WLS(sub["g"].to_numpy(), sm.add_constant(sub["F"].to_numpy()), weights=ws).fit()
            gx = np.linspace(sub["F"].min(), sub["F"].max(), 50)
            axB.plot(gx, fit.params[0] + fit.params[1] * gx, color=fcol.get(f, "#888888"), lw=0.45, alpha=0.85, zorder=5)
        _wls_line(x, y, w, axB, "#1f2a36", lw=2.4, zorder=7)
        lo, hi = min(x.min(), -0.3) - 0.1, x.max() + 0.1
        axB.axhline(0, color="#bbbbbb", lw=0.5, zorder=1)
        axB.axvline(0, color="#bbbbbb", lw=0.5, zorder=1)
        axB.set_xlim(lo, hi)
        axB.set_ylim(np.percentile(y, 0.5) - 0.3, np.percentile(y, 99.5) + 0.6)
        axB.set_xlabel("Forecast Hedges' $g$ (five-model mean)", fontsize=fs + 0.2)
        axB.set_ylabel("Observed Hedges' $g$", fontsize=fs + 0.2)
        axB.set_title("Forecast against observed effect", fontsize=fst, loc="left", color="#444444")
        axB.tick_params(labelsize=fs)
        _despine(axB)
        axB.grid(lw=0.4, color=GRID, zorder=0)
        axB.set_axisbelow(True)
        axB.legend(handles=[
            Line2D([], [], color="#1f2a36", lw=2.4, label="all effects: weighted fit, 95% band"),
            Line2D([], [], color="#8a8a8a", lw=0.45, label="per family (colours of A)"),
            Line2D([], [], marker="o", ls="none", color="#8a8a8a", alpha=0.6, ms=3.2, label="effect; size: log $N$")],
            fontsize=fs - 0.4, loc="lower right", frameon=True, borderpad=0.35, labelspacing=0.25, framealpha=0.95,
            handlelength=1.8)
        _annot(axB, f"$r$ = {ag['pearson_r']:.2f} ({_fmt_p(ag['pearson_perm_p'])}), $\\rho$ = {ag['spearman_rho']:.2f}\n"
                    f"slope = {ag['slope']:.2f} [{ag['slope_ci'][0]:.2f}, {ag['slope_ci'][1]:.2f}]\n"
                    f"within families $r$ = {ag['within_family_r']:.2f}; {len(eff)} effects",
               loc="upper left", fontsize=fs - 0.2)
        _nudge(axB, -0.025, "B", -0.30, 1.07)

        # C: affective components of the emotional states in the record
        axC = fig.add_subplot(gs[1, 0])
        mr = meta["meta_regression_vacus"]
        dims = ["V", "A", "C", "U", "S"]
        for i, d in enumerate(dims):
            b, l, h, p = (mr["coefficients"][f"{d}_block"], mr["ci_low"][f"{d}_block"], mr["ci_high"][f"{d}_block"],
                          mr["p"][f"{d}_block"])
            c = DIM_COLORS[d]
            axC.add_patch(FancyBboxPatch((l, i - 0.17), h - l, 0.34, boxstyle="round,pad=0,rounding_size=0.12",
                                         fc=c, ec="none", alpha=0.20, zorder=2, mutation_aspect=0.4))
            axC.plot([l, h], [i, i], color=c, lw=0.9, zorder=3)
            axC.scatter(b, i, s=34, color=c, ec="white", lw=0.8, zorder=4)
            axC.text(1.01, i, "< .001" if p < 0.001 else f"{p:.3f}".lstrip("0"),
                     transform=axC.get_yaxis_transform(), fontsize=fs - 0.3, va="center", ha="left", color="#555555")
        axC.text(1.01, len(dims) - 0.35, "$p$", transform=axC.get_yaxis_transform(), fontsize=fs, ha="left", color="#666666")
        axC.axvline(0, color=INK, lw=0.7, ls="--", zorder=1)
        axC.set_yticks(range(len(dims)))
        axC.set_yticklabels([DIM_LABELS[d] for d in dims], fontsize=fs)
        axC.set_ylim(-0.7, len(dims) - 0.2)
        axC.set_xlabel("Hedges' $g$ per unit of the component (95% CI)", fontsize=fs + 0.2)
        axC.set_title("Affective components in the human record", fontsize=fst, loc="left", color="#444444")
        axC.tick_params(labelsize=fs)
        _despine(axC)
        axC.grid(axis="x", lw=0.4, color=GRID, zorder=0)
        axC.set_axisbelow(True)
        _annot(axC, f"meta-regression, $k$ = {mr['k']}; $R^2$ = {mr['r2_heterogeneity_explained']:.2f}",
               loc="lower right", fontsize=fs - 0.2)
        _nudge(axC, -0.025, "C", -0.56, 1.07)

        # D: family means, observed against forecast
        axD = fig.add_subplot(gs[1, 1])
        fmf = ag["family_forecast_means"]
        fam2 = pd.DataFrame(meta["by_bias_family"]).T[["estimate"]].rename(columns={"estimate": "g_obs"})
        fam2["g_fc"] = [fmf.get(f, np.nan) for f in fam2.index]
        fam2 = fam2.sort_values("g_obs")
        for i, (f, r) in enumerate(fam2.iterrows()):
            c = fcol.get(f, "#888888")
            axD.plot([r.g_obs, r.g_fc], [i, i], color=c, lw=1.4, alpha=0.55, zorder=2)
            axD.scatter(r.g_obs, i, s=30, color=c, marker="o", ec="white", lw=0.7, zorder=4)
            axD.scatter(r.g_fc, i, s=32, facecolor="white", edgecolor=c, marker="^", lw=1.1, zorder=4)
        axD.axvline(0, color=INK, lw=0.7, ls="--", zorder=1)
        axD.set_yticks(range(len(fam2)))
        axD.set_yticklabels(fam2.index, fontsize=fs)
        axD.set_ylim(-0.7, len(fam2) - 0.3)
        axD.set_xlim(-0.05, max(1.05, float(np.nanmax(fam2.values)) + 0.15))
        axD.set_xlabel("Hedges' $g$", fontsize=fs + 0.2)
        axD.set_title("Family means: observed and forecast", fontsize=fst, loc="left", color="#444444")
        axD.tick_params(labelsize=fs)
        _despine(axD)
        axD.grid(axis="x", lw=0.4, color=GRID, zorder=0)
        axD.set_axisbelow(True)
        axD.legend(handles=[
            Line2D([], [], marker="o", ls="none", color="#555555", ms=4.2, label="observed (random effects)"),
            Line2D([], [], marker="^", ls="none", mfc="white", mec="#555555", ms=4.6, label="forecast, family mean")],
            fontsize=fs - 0.4, loc="lower right", frameon=True, borderpad=0.35, labelspacing=0.25, framealpha=0.95)
        axD.text(0.97, 0.47, f"rank agreement\n$\\rho$ = {ag['family_rank_rho']:.2f} ({_fmt_p(ag['family_rank_p'])})",
                 transform=axD.transAxes, fontsize=fs - 0.2, ha="right", va="center", linespacing=1.35,
                 bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#b0b0b0", lw=0.5, alpha=0.92))
        _panel_label(axD, "D", x=-0.47, y=1.07)

        _save(fig, "fig5_meta_benchmark")

    _draw()


# ════════════════════════════════════════════════════════════════════════════
# SUPPLEMENTARY: PRISMA-informed evidence flow of the meta-analytic search
# ════════════════════════════════════════════════════════════════════════════

def figS_meta_prisma() -> None:
    """PRISMA 2020-style evidence flow of the meta-analytic benchmark.

    Every count is read from the stage summaries in ``MA_OUT`` (harvest,
    deduplication, screening, retrieval, evidence packets, extraction,
    harmonisation and the emotion-block map); the number of bias families is
    read from the taxonomy. The share of identified records still retained at
    each stage is printed in grey beside the stage.
    """
    from analysis.data_loader import load_taxonomy
    from analysis.visualizations_v2 import _SANS_RC, _prisma_flow

    harvest_parts = [json.loads(f.read_text()) for f in sorted(MA_OUT.glob("01_harvest_summary*.json"))]
    by_source: dict[str, int] = {}
    for h in harvest_parts:
        if "by_source" not in h:   # abstract-recovery phase: records re-fetched from OpenAlex by DOI
            h = {"by_source": {"openalex": int(h.get("n_abstracts_recovered", 0))},
                 "n_raw_records": int(h.get("n_abstracts_recovered", 0))}
            harvest_parts[harvest_parts.index(next(x for x in harvest_parts if "by_source" not in x))] = h
        for k, v in h["by_source"].items():
            by_source[k] = by_source.get(k, 0) + v
    n_identified = sum(h["n_raw_records"] for h in harvest_parts)
    dd = _load(MA_OUT / "02_dedup_summary.json")
    sc = _load(MA_OUT / "03_screening_summary.json")
    ft = _load(MA_OUT / "04_fulltext_summary.json")
    ev = _load(MA_OUT / "05_evidence_summary.json")
    ex = _load(MA_OUT / "06_extraction_summary.json")
    hm = _load(MA_OUT / "07_harmonisation_summary.json")
    n_blocks = len(pd.read_csv(MA_OUT / "06_emotion_block_map.csv"))
    n_families = load_taxonomy()[1]["family"].nunique()

    src_names = {"europepmc": "Europe PMC", "crossref": "Crossref", "openalex": "OpenAlex"}
    route_names = {"europepmc_xml": "Europe PMC XML", "pmc_efetch": "PubMed Central",
                   "unpaywall_pdf": "Unpaywall PDF", "unpaywall_html": "Unpaywall HTML",
                   "openalex_pdf": "Open-access PDF", "openalex_html": "Open-access HTML"}
    reason_names = {
        "no_bias_construct": "No bias construct",
        "no_emotion_construct": "No emotion construct",
        "non_primary_genre": "Not a primary study",
        "affect_is_outcome_not_predictor": "Affect is the outcome, not the predictor",
        "non_human_subjects": "Non-human subjects",
        "below_score_threshold": "Below the score threshold",
        "offtarget_bias_sense": "Off-target sense of “bias”",
        "no_primary_study_signal": "No primary-study signal",
    }

    def reason(k: str) -> str:
        return reason_names.get(k, k.replace("_", " ").capitalize())

    sources = sorted(by_source.items(), key=lambda kv: -kv[1])
    reasons = sorted(sc.get("exclusion_reason_counts", {}).items(), key=lambda kv: -kv[1])
    # Since December 2026 the summary also gives routes with cached bodies resolved to
    # the route that first retrieved them.
    routes = sorted((ft.get("by_route_original") or ft.get("by_route", {})).items(), key=lambda kv: -kv[1])
    n_screened, n_kept = sc["n_screened"], sc["n_included_title_abstract"]
    n_sought, n_got = ft["n_attempted"], ft["n_retrieved"]
    n_assessed, n_excl_full = ex["n_records_assessed_full"], ex["n_records_excluded_full"]
    n_studies = ex["n_studies"]
    pf = json.loads((MA_OUT / "extraction_batches" / "manifest.json").read_text())
    ing = _load(MA_OUT / "extraction_ingest_summary.json") or {}
    thr = ing.get("min_codability", 12.0)
    pf_names = {"no_statistic_in_body": "No inferential statistic in the body",
                "no_affective_state_term_with_induction_or_measure": "No induced or measured affective state",
                "no_comparison_with_statistic": "No condition comparison with a statistic",
                "no_bias_or_judgment_outcome_term": "No bias or judgment outcome"}
    pf_reasons = sorted(pf["prefilter_drop_reasons"].items(), key=lambda kv: -kv[1])
    rej_names = {"no_bias_outcome": "Outcome is not a bias measure",
                 "stimulus_not_state": "Emotion in the stimulus, not the participant",
                 "non_affective_predictor": "Predictor is not affective",
                 "trait_not_state": "Trait, not a state",
                 "no_convertible_statistic": "No convertible focal statistic",
                 "diagnosis_not_state": "Clinical group, not a state",
                 "affect_is_outcome": "Affect is the outcome",
                 "packet_incomplete": "Focal result not in the text",
                 "duplicate_report": "Duplicate report",
                 "manipulation_check_only": "Manipulation check only",
                 "other_person_state": "State of another person",
                 "other": "Other reasons"}
    rej_reasons = sorted(((k, v) for k, v in ing.get("rejection_codes", {}).items()
                          if not k.startswith("included by the agent") and k != "other"), key=lambda kv: -kv[1])
    rej_reasons.append(("other", sum(v for k, v in ing.get("rejection_codes", {}).items()
                                      if k == "other" or k.startswith(("E1_", "no_human")))))
    rej_reasons = [kv for kv in rej_reasons if not kv[0].startswith(("E1_", "no_human"))]
    kept_ids = set(pd.read_csv(MA_OUT / "extraction_batches" / "records.csv", usecols=["record_id"]).record_id)
    assessed_ids = set(pd.read_csv(MA_DATA / "extractions_curated.tsv", sep="\t", usecols=["record_id"]).record_id)
    assessed_ids |= {ln.split("#")[0].strip() for ln in (MA_DATA / "extraction_rejected.txt").read_text().splitlines()
                     if ln.strip() and not ln.startswith("#")}
    n_hi = int(ing.get("n_records_at_or_above_threshold", 0))
    n_not_read = len(kept_ids - assessed_ids)
    n_outside = len(assessed_ids - kept_ids)
    n_valfail = sum(v for k, v in ing.get("rejection_codes", {}).items() if k.startswith("included by the agent"))
    if n_valfail:
        rej_reasons.append(("failed_validation", n_valfail))
        rej_names["failed_validation"] = "Coded rows failed validation"

    def pct(n: int) -> str:
        p = 100.0 * n / n_identified
        return f"{p:.0f}%" if p >= 10 else (f"{p:.1f}%" if p >= 1 else f"{p:.2f}%")

    rows = [
        {"head": f"Records identified (n = {n_identified:,})", "pct": pct(n_identified),
         "body": [f"{src_names.get(k, k)} (n = {v:,})" for k, v in sources],
         "side": {"head": "Records removed before screening",
                  "body": [f"Duplicate records (n = {dd['n_duplicates_removed']:,})",
                           f"No title or abstract (n = {dd['n_dropped_no_abstract_or_title']:,})"]}},
        {"head": f"Records screened (n = {n_screened:,})", "pct": pct(n_screened),
         "body": ["Title and abstract, deterministic weighted rule set"],
         "side": {"head": f"Records excluded (n = {sc['n_excluded_title_abstract']:,})",
                  "body": [f"{reason(k)} (n = {v:,})" for k, v in reasons]
                          + [("muted", "A record can meet several exclusion rules")]}},
        {"head": f"Reports sought for retrieval (n = {n_sought:,})", "pct": pct(n_sought),
         "body": [f"All {n_kept:,} retained records, open-access full text only"],
         "side": {"head": f"Reports not retrieved (n = {n_sought - n_got:,})",
                  "body": ["No open-access full text"]}},
        {"head": f"Reports retrieved (n = {n_got:,})", "pct": pct(n_got),
         "body": [f"{100 * ft['retrieval_rate']:.0f}% of reports sought; best open-access route:"]
                 + [f"{route_names.get(k, k)} (n = {v:,})" for k, v in routes],
         "side": {"head": f"Reports excluded by the full-text prefilter (n = {pf['prefilter_dropped']:,})",
                  "body": [f"{pf_names.get(k, k)} (n = {v:,})" for k, v in pf_reasons]}},
        {"head": f"Reports ranked by codability (n = {pf['prefilter_kept']:,})", "pct": pct(pf['prefilter_kept']),
         "body": ["Full-text evidence of a usable emotion-by-judgment contrast"],
         "side": {"head": f"Reports not read in full (n = {n_not_read:,})",
                  "body": [f"Codability below {thr:g} and outside the coverage sample"]}},
        {"head": f"Reports assessed for eligibility (n = {n_assessed:,})", "pct": pct(n_assessed),
         "body": [f"Codability of {thr:g} or more (n = {n_hi:,})",
                  f"Coverage sample stratified by bias family and emotion block (n = {n_assessed - n_hi:,})"]
                 + ([("muted", f"{n_outside} of them retrieved outside the open-access routes above")] if n_outside else []),
         "side": {"head": f"Reports excluded (n = {n_excl_full:,})",
                  "body": [f"{rej_names.get(k, k.replace('_', ' ').capitalize())} (n = {v:,})"
                           for k, v in rej_reasons[:7]]
                          + ([f"Other reasons (n = {sum(v for _, v in rej_reasons[7:]):,})"] if len(rej_reasons) > 7 else [])}},
        {"head": f"Studies included (n = {n_studies:,})", "pct": pct(n_studies), "highlight": True,
         "body": [f"{hm['n_effects_raw']:,} coded contrasts, {hm['n_effects_aggregated']:,} independent",
                  f"N = {ex['total_participants']:,} participants"],
         "side": {"kind": "note", "head": "Coverage",
                  "body": [f"Bias families: {ex['families_covered']} of {n_families}",
                           f"Emotion blocks: {ex['emotion_blocks_covered']} of {n_blocks}",
                           f"Publication years: {ex['year_range'][0]}–{ex['year_range'][1]}"]}},
    ]
    bands = [("Identification", 0, 0), ("Screening", 1, 5), ("Included", 6, 6)]
    with plt.rc_context(_SANS_RC):
        _prisma_flow(rows, bands, "figS_meta_prisma", pct_header="Retained")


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
    eff = pd.read_csv(MA_OUT / "10_criterion_effect.csv")
    stR = cal.get("effect_resolution_preserved", {})
    rp_col = cal.get("primary_resolution_preserved_column", "g_delib")
    has_rp = bool(stR) and rp_col in eff.columns

    fig = plt.figure(figsize=(10.4, 8.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.30,
                           left=0.08, right=0.975, top=0.955, bottom=0.075)

    # ── A: Bland-Altman of the raw forecast ─────────────────────────────────
    axC = fig.add_subplot(gs[0, 0])
    _panel_label(axC, "A", x=-0.15, y=1.06)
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

    # ── B: design-restricted subsets ────────────────────────────────────────
    axE = fig.add_subplot(gs[0, 1])
    _panel_label(axE, "B", x=-0.15, y=1.06)
    axE.set_title("Agreement with the observed effects within design subsets", fontsize=9, loc="left", pad=6)
    subs = cal.get("subsets", {})
    names = [("all", "all effects"), ("experimental_induction", "experimental inductions"),
             ("measured_or_correlational", "measured or correlational"),
             ("high_directness", "high-directness outcomes"), ("cyber_context", "cyber context")]
    names = [(k, lab) for k, lab in names if k in subs and "rp_pearson_r" in subs[k]]
    ys = np.arange(len(names))
    for i, (k, _) in enumerate(names):
        s = subs[k]
        axE.scatter(s["rp_pearson_r"], i, s=46, color="#c9651f", marker="^", ec="white", lw=0.6, zorder=3)
        axE.text(s["rp_pearson_r"] + 0.02, i + 0.22, f"{s['rp_pearson_r']:.2f}", fontsize=6.6, color="#555")
        axE.text(1.01, i, f"n = {s['n']}", transform=axE.get_yaxis_transform(), fontsize=5.9, va="center", color="#666")
        axE.plot([0, s["rp_pearson_r"]], [i, i], color="#c9651f", lw=1.0, alpha=0.6, zorder=2)
    axE.axvline(0, color=INK, lw=0.8, ls="--")
    axE.set_yticks(ys)
    axE.set_yticklabels([lab for _, lab in names], fontsize=7)
    axE.set_xlabel("Pearson $r$ with observed $g$", fontsize=8)
    axE.set_xlim(0, max(subs[k]["rp_pearson_r"] for k, _ in names) + 0.15)
    _despine(axE)
    axE.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    axE.set_axisbelow(True)

    # ── C: reliability of the stated sign probability ───────────────────────
    axF = fig.add_subplot(gs[1, 0])
    _panel_label(axF, "C", x=-0.15, y=1.06)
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

    # ── D: agreement of independent forecast administrations ───────────────
    axR = fig.add_subplot(gs[1, 1])
    _panel_label(axR, "D", x=-0.15, y=1.06)
    axR.set_title("Forecast retest: two administrations", fontsize=9, loc="left", pad=6)
    rt = cal.get("forecast_retest", {})
    if {"g_delib", "g_delib_r2"} <= set(eff.columns):
        d2 = eff[np.isfinite(eff["g_delib"]) & np.isfinite(eff["g_delib_r2"])]
        jit = np.random.default_rng(3).uniform(-0.012, 0.012, (2, len(d2)))
        axR.scatter(d2["g_delib"] + jit[0], d2["g_delib_r2"] + jit[1], s=14, color="#a03d13", alpha=0.55,
                    ec="white", lw=0.3, zorder=3)
        lo_ = float(min(d2["g_delib"].min(), d2["g_delib_r2"].min())) - 0.1
        hi_ = float(max(d2["g_delib"].max(), d2["g_delib_r2"].max())) + 0.1
        axR.plot([lo_, hi_], [lo_, hi_], color="#9a9a9a", lw=0.8, ls=":", zorder=2)
        axR.set_xlim(lo_, hi_)
        axR.set_ylim(lo_, hi_)
        if rt:
            _annot(axR, f"ICC(2,1) = {rt['icc21']:.2f}; composite of {rt['n_administrations']} "
                        f"ICC(2,k) = {rt['icc_2k_composite']:.2f}\n"
                        f"{rt['pct_within_0.10']:.0f}% within 0.10; same sign {rt['sign_concordance']*100:.0f}%",
                   loc="upper left", fontsize=6.8)
    axR.set_xlabel("Forecast $g$, administration 1", fontsize=8)
    axR.set_ylabel("Forecast $g$, administration 2", fontsize=8)
    _despine(axR)
    axR.grid(lw=0.4, color=GRID, zorder=0)
    axR.set_axisbelow(True)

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


S22_AN = ROOT / "src/review_stages/22_full_rescore/analysis"
CODER_COLORS = ["#1a1a1a", "#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00"]


def figS_cross_provider() -> None:
    """Five coders on the complete matrix: cell agreement, component coefficients, forecast validity."""
    res = _load(S22_AN / "panel_results.json")
    keys, labels = res["raters"], res["labels"]
    col = {k: CODER_COLORS[i] for i, k in enumerate(keys)}
    lab = dict(zip(keys, labels))
    fig = plt.figure(figsize=(8.4, 6.6))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.62, wspace=0.55,
                           left=0.09, right=0.985, top=0.93, bottom=0.11, width_ratios=[1.0, 1.1, 1.1])

    # A: pairwise r on the 2,629 cells (lower triangle without the diagonal)
    axA = fig.add_subplot(gs[0, 0])
    _panel_label(axA, "A", x=-0.32, y=1.16)
    icc = f"ICC(2,1) = {res['icc21_all']:.2f}, ICC(2,{len(keys)}) = {res['icc2k_all']:.2f}".replace("0.", ".")
    axA.set_title(f"Cell agreement, {res['n_cells']:,} cells\n{icc}", fontsize=9, loc="left", pad=6)
    R = pd.DataFrame(res["pairwise_r"]).loc[keys, keys].values
    n = len(keys)
    sub = R[1:, :-1]
    tri = np.tril(np.ones_like(sub, bool))
    im = axA.imshow(np.where(tri, sub, np.nan), cmap="Blues", vmin=0.3, vmax=1.0)
    for i in range(n - 1):
        for j in range(i + 1):
            axA.text(j, i, f"{sub[i, j]:.2f}".replace("0.", "."), ha="center", va="center", fontsize=7.5,
                     color="white" if sub[i, j] > 0.75 else INK)
    short = [lab[k].replace("DeepSeek ", "DS ").replace("Claude ", "").replace(" Flash", "") for k in keys]
    axA.set_xticks(range(n - 1), short[:-1], rotation=40, ha="right", fontsize=7)
    axA.set_yticks(range(n - 1), short[1:], fontsize=7)
    for sp in axA.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=axA, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6)
    cb.set_label("Pearson $r$", fontsize=7)

    # B: standardised component coefficients per coder
    axB = fig.add_subplot(gs[0, 1:])
    _panel_label(axB, "B", x=-0.08, y=1.10)
    axB.set_title("Component coefficients, each coder with its own component ratings", fontsize=9, loc="left", pad=6)
    dims = ["V", "A", "C", "U", "S"]
    width = 0.8 / n
    for i, k in enumerate(keys):
        vals = [res["std_coefficients"][k][d] for d in dims]
        xs = np.arange(len(dims)) - 0.4 + width * (i + 0.5)
        axB.bar(xs, vals, width=width * 0.86, color=col[k], label=lab[k],
                zorder=3, edgecolor="white", linewidth=0.4)
    axB.axhline(0, color=INK, lw=0.6)
    axB.set_xticks(range(len(dims)), [DIM_LABELS.get(d, d) if isinstance(DIM_LABELS, dict) else d for d in dims], fontsize=8)
    axB.set_ylabel("Standardised coefficient ($\\beta$)", fontsize=8)
    axB.tick_params(labelsize=7)
    axB.grid(axis="y", lw=0.4, color=GRID, zorder=0)
    axB.legend(fontsize=6.3, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=False, columnspacing=0.8, handlelength=1.2)
    _despine(axB)

    # C: family means per coder, families ordered by the primary coder
    axC = fig.add_subplot(gs[1, 0:2])
    _panel_label(axC, "C", x=-0.07, y=1.10)
    axC.set_title("Family means across the 239 emotions", fontsize=9, loc="left", pad=6)
    fm = pd.DataFrame(res["family_means"])[keys]
    order = fm[keys[0]].sort_values().index
    for i, k in enumerate(keys):
        axC.plot(range(len(order)), fm.loc[order, k].values, marker="o", ms=3.6 if i else 4.6,
                 lw=1.6 if i == 0 else 0.9, color=col[k], zorder=4 if i == 0 else 3, label=lab[k])
    axC.axhline(0, color=INK, lw=0.6)
    axC.set_xticks(range(len(order)), [FAMILY_SHORT.get(f, f) for f in order], rotation=35, ha="right", fontsize=6.6)
    axC.set_ylabel("Mean ECBSS", fontsize=8)
    axC.tick_params(axis="y", labelsize=7)
    axC.grid(axis="y", lw=0.4, color=GRID, zorder=0)
    rhos = [v for k, v in res["family_mean_rank_rho_with_primary"].items() if k != keys[0]]
    if rhos:
        axC.text(0.01, 0.95, f"rank agreement with DeepSeek V4.1 Flash: $\\rho$ = {min(rhos):.2f} to {max(rhos):.2f}".replace("0.", "."),
                 transform=axC.transAxes, fontsize=7, va="top", color=INK)
    _despine(axC)

    # D: forecast validity per coder and the ensemble
    axD = fig.add_subplot(gs[1, 2])
    _panel_label(axD, "D", x=-0.30, y=1.10)
    axD.set_title("Forecasts against the observed effects", fontsize=9, loc="left", pad=6)
    fv = res.get("forecast_validity", {})
    rows = [k for k in keys if k in fv] + (["ensemble"] if "ensemble" in fv else [])
    for i, k in enumerate(rows):
        v = fv[k]
        c = col.get(k, AMP)
        axD.errorbar(v["pearson_r"], i, xerr=[[v["pearson_r"] - v["r_ci95"][0]], [v["r_ci95"][1] - v["pearson_r"]]],
                     fmt="D" if k == "ensemble" else "o", color=c, ms=5 if k == "ensemble" else 4, capsize=2, lw=1)
        axD.text(v["r_ci95"][1] + 0.015, i, f"{v['pearson_r']:.2f}".replace("0.", "."), va="center", fontsize=6.5)
    axD.set_yticks(range(len(rows)), [("Ensemble (%d)" % len(res.get("forecast_ensemble_members", [])))
                                      if k == "ensemble" else lab[k] for k in rows], fontsize=7)
    axD.invert_yaxis()
    axD.axvline(0, color=INK, lw=0.6)
    axD.set_xlabel("Pearson $r$ with observed $g$ (95% CI)", fontsize=8)
    axD.tick_params(axis="x", labelsize=7)
    axD.grid(axis="x", lw=0.4, color=GRID, zorder=0)
    _despine(axD)
    _save(fig, "figS_cross_provider")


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
    if (S22_AN / "panel_results.json").exists():
        figS_cross_provider()
    print("Done.")
