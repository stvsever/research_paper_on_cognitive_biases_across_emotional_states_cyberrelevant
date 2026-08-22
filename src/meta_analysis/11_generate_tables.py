"""Stage 18.11 - LaTeX tables for the meta-analytic benchmark and reliability.

Writes into paper/assets/tables/:
  tableM1_meta_family.tex        pooled empirical effect per bias family (main body)
  tableM2_track_validity.tex     criterion validity of the elicitation tracks (main body)
  tableS_meta_calibration.tex    calibration and recovery metrics by criterion level
  tableS_meta_studies.tex        full inventory of contributing studies (longtable)
  tableS_test_retest.tex         test-retest agreement by measurement sub-domain

Usage:  python3 src/meta_analysis/11_generate_tables.py
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("ma_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)

TABLES = lib.ROOT / "paper/assets/tables"
TABLES.mkdir(parents=True, exist_ok=True)
REL = lib.ROOT / "src/review_stages/19_reliability_test_retest/outputs"


def esc(x) -> str:
    s = str(x)
    for a, b in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("$", r"\$"), ("{", r"\{"), ("}", r"\}")]:
        s = s.replace(a, b)
    return s


def _p(p) -> str:
    if p is None or not np.isfinite(p):
        return "n/a"
    return "$<$.001" if p < 0.001 else f"{p:.3f}".lstrip("0")


def table_meta_family(meta: dict) -> None:
    egg = meta["small_study_effects"]["egger_by_family"]
    rows = sorted(meta["by_bias_family"].items(), key=lambda kv: -kv[1]["estimate"])
    out = ["% Pooled empirical effect sizes by bias family",
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrlrrl@{}}", r"\toprule",
           r"Bias family & $k$ & Studies & $N$ & $g$ [95\% CI] & $I^2$ & $\tau^2$ & Egger $p$ \\",
           r"\midrule"]
    for fam, v in rows:
        e = egg.get(fam, {})
        out.append(
            f"{esc(fam)} & {int(v['k'])} & {int(v['n_studies'])} & {int(v['n_participants']):,} & "
            f"${v['estimate']:+.2f}$ [{v['ci_low']:+.2f}, {v['ci_high']:+.2f}] & "
            f"{v['I2']:.0f}\\% & {v['tau2']:.3f} & {_p(e.get('p'))} \\\\"
        )
    ov = meta["overall"]
    out += [r"\midrule",
            f"\\textit{{Overall (random effects)}} & {int(ov['k'])} & {int(ov['n_studies'])} & "
            f"{int(ov['n_participants']):,} & ${ov['estimate']:+.2f}$ "
            f"[{ov['ci_low']:+.2f}, {ov['ci_high']:+.2f}] & {ov['I2']:.0f}\\% & {ov['tau2']:.3f} & "
            f"{_p(meta['small_study_effects']['egger'].get('p'))} \\\\",
            r"\bottomrule", r"\end{tabular*}"]
    (TABLES / "tableM1_meta_family.tex").write_text("\n".join(out) + "\n")


def _r(x, nd=2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def table_track_validity(cal: dict) -> None:
    """Both tracks and the three per-contrast regimes on the same effect-level units."""
    cols = [("effect_forced", "Forcibly-op."), ("effect_rp_rubric", "Rubric"),
            ("effect_rp_direct", "$g$ direct"), ("effect_rp_deliberative", "$g$ delib."),
            ("effect_rp_composite", "$g$ composite")]
    cols = [(k, lab) for k, lab in cols if k in cal]
    rows = [
        ("Independent effects", lambda s: f"{int(s['n_cells'])}"),
        ("Pearson $r$ (permutation $p$)", lambda s: f"{s['pearson_r']:.2f} ({_p(s['pearson_perm_p'])})"),
        ("Spearman $\\rho$ [95\\% CI]", lambda s: f"{s['spearman_rho']:.2f} "
                                                 f"[{s['spearman_ci'][0]:.2f}, {s['spearman_ci'][1]:.2f}]"),
        ("Lin's CCC, prediction as given", lambda s: _r(s.get("lins_ccc"))),
        ("Disattenuated $r$", lambda s: _r(s.get("pearson_r_disattenuated"))),
        ("Calibration slope [95\\% CI]", lambda s: f"{s['slope_d_per_1000_ecbss']:.2f} "
                                                 f"[{s['slope_ci'][0]:.2f}, {s['slope_ci'][1]:.2f}]"),
        ("Slope $p$", lambda s: _p(s["slope_p"])),
        ("ICC(2,1), prediction as given", lambda s: _r(s["icc_raw"]["icc21"])),
        ("ICC(2,1), after calibration", lambda s: _r(s["icc"]["icc21"])),
        ("Sign agreement (base rate)", lambda s: f"{s['directional_concordance']*100:.0f}\\% "
                                                f"({s['majority_class_baseline']*100:.0f}\\%)"),
        ("Sign-recovery AUC", lambda s: _r(s.get("roc_auc_sign"))),
        ("MAE, prediction as given", lambda s: _r(s["mae_uncalibrated"], 3)),
        ("MAE, calibrated", lambda s: _r(s["mae_calibrated"], 3)),
        ("MAE, leave-one-family-out", lambda s: _r(s["leave_one_family_out_mae"], 3)),
        ("MAE, constant predictor", lambda s: _r(s["constant_predictor_mae"], 3)),
        ("MAE, family-mean predictor", lambda s: _r(s.get("family_mean_loo_mae"), 3)),
        ("Distinct predicted values", lambda s: f"{int(s['n_distinct_predictions'])}"),
    ]
    out = ["% Criterion validity of the elicitation tracks on identical effect-level units",
           r"\begin{tabular}{@{}l" + "l" * len(cols) + "@{}}", r"\toprule",
           "Metric & " + " & ".join(lab for _, lab in cols) + r" \\", r"\midrule"]
    for name, fn in rows:
        cells = []
        for k, _ in cols:
            try:
                cells.append(fn(cal[k]))
            except (KeyError, TypeError):
                cells.append("n/a")
        out.append(f"{name} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "tableM2_track_validity.tex").write_text("\n".join(out) + "\n")


def table_calibration(cal: dict) -> None:
    """Validity as a function of the resolution at which the comparison is made.

    One column per rung of the hierarchy, from a single extracted contrast up to
    the bias-family marginal. Every rung is matched: the elicited side is
    aggregated the same way, and under the same random-effects weights, as the
    criterion side, so the columns differ in resolution and in nothing else.
    """
    ladder = cal.get("validity_by_resolution", [])
    labels = {
        "resolution-preserved forecast": r"Forecast, per contrast",
        "forcibly-operationalised, effect": r"Matrix, per contrast",
        "forcibly-operationalised, emotion block x family": r"Matrix, block $\times$ fam.",
        "forcibly-operationalised, emotion cluster x family": r"Matrix, cluster $\times$ fam.",
        "forcibly-operationalised, bias-family marginal": r"Matrix, family marg.",
    }
    cols = [(r, labels.get(r["level"], r["level"])) for r in ladder]
    metrics = [
        ("Units compared", lambda r: f"{int(r['n'])}"),
        ("Pearson $r$ (permutation $p$)", lambda r: f"{r['pearson_r']:.2f} ({_p(r['pearson_perm_p'])})"),
        ("Spearman $\\rho$ [95\\% CI]", lambda r: (
            f"{r['spearman_rho']:.2f} [{r['spearman_ci'][0]:.2f}, {r['spearman_ci'][1]:.2f}]"
            if r.get("spearman_ci") else f"{r['spearman_rho']:.2f}")),
        ("Lin's CCC", lambda r: _r(r["lins_ccc"])),
        ("Slope on the criterion ($p$)", lambda r: f"{r['slope']:.2f} ({_p(r['slope_p'])})"),
        ("ICC(2,1), as given", lambda r: _r(r["icc21_raw"])),
        ("MAE, as given", lambda r: _r(r["mae_as_given"], 3)),
        ("MAE, calibrated", lambda r: _r(r["mae_calibrated"], 3)),
        ("MAE, constant predictor", lambda r: _r(r["constant_predictor_mae"], 3)),
    ]
    out = ["% Criterion validity as a function of resolution",
           r"\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}", r"\toprule",
           "Metric & " + " & ".join(lab for _, lab in cols) + r" \\", r"\midrule"]
    for name, fn in metrics:
        cells = []
        for r, _ in cols:
            try:
                cells.append(fn(r))
            except (KeyError, TypeError, IndexError):
                cells.append("n/a")
        out.append(f"{name} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "tableS_meta_calibration.tex").write_text("\n".join(out) + "\n")


# Reporting order of the bias families in the study inventory: the families are
# the grouping variable there, so the order is fixed rather than data-dependent.
FAMILY_ORDER = [
    "Evidence & Belief", "Social & Authority", "Risk & Probability", "Self-Assessment",
    "Attention & Salience", "Temporal & Commitment", "Interface & Automation",
    "Memory & Source", "Trust & Credibility", "Affect & Mood", "Privacy & Disclosure",
]


def _clip(text: str, limit: int) -> str:
    """Keep every cell to a single line: truncate and mark the truncation."""
    t = " ".join(str(text).split())
    return t if len(t) <= limit else t[: limit - 3].rstrip(" ,;:-") + "..."


def table_studies(agg: pd.DataFrame, raw: pd.DataFrame) -> None:
    """Study inventory, grouped by bias family rather than repeating it in a column.

    Dropping the family column frees the width for the two identifying fields,
    the byline and the emotion construct the authors actually studied. Bylines are
    written as they would be cited: two authors joined by an ampersand, three or
    more abbreviated.
    """
    authors = {}
    path = lib.DATA_DIR / "study_authors.tsv"
    if path.exists():
        a = pd.read_csv(path, sep="\t")
        authors = dict(zip(a["doi"], a["authors_label"].fillna("")))

    key = ["study_key", "bias_family", "emotion_block"]
    construct = raw.groupby(key)["emotion_construct"].first()
    d = agg.sort_values(["family_label", "year", "first_author"]).copy()

    lines = [
        "% Inventory of studies contributing to the meta-analytic benchmark",
        r"\setlength{\tabcolsep}{3pt}%",
        r"\begin{longtable}{@{}p{0.315\textwidth}>{\raggedleft\arraybackslash}p{0.05\textwidth}"
        r"p{0.335\textwidth}>{\centering\arraybackslash}p{0.07\textwidth}"
        r">{\raggedleft\arraybackslash}p{0.065\textwidth}>{\raggedleft\arraybackslash}p{0.06\textwidth}@{}}",
        r"\caption{Studies contributing effect estimates to the meta-analytic benchmark}",
        r"\label{tab:s-meta-studies}\\",
        r"\toprule",
        r"Study & $N$ & Emotion construct & Design & $g$ & $SE$ \\",
        r"\midrule", r"\endfirsthead",
        r"\multicolumn{6}{@{}l}{\textit{Table \thetable\ continued}}\\",
        r"\toprule",
        r"Study & $N$ & Emotion construct & Design & $g$ & $SE$ \\",
        r"\midrule", r"\endhead",
        r"\midrule\multicolumn{6}{r@{}}{\textit{continued on next page}}\\", r"\endfoot",
        r"\bottomrule", r"\endlastfoot",
    ]
    design_abbr = {"between": "BS", "within": "WS", "correlational": "Corr", "quasi": "Quasi"}
    order = [f for f in FAMILY_ORDER if f in set(d["family_label"])]
    order += [f for f in d["family_label"].unique() if f not in order]
    for fam in order:
        sub = d[d["family_label"] == fam]
        lines.append(r"\addlinespace[2pt]\multicolumn{6}{@{}l}{\textbf{"
                     + esc(fam) + f"}} ($k = {len(sub)}$)}} \\\\")
        for _, r in sub.iterrows():
            byline = authors.get(r["study_key"]) or f"{r['first_author']} et al."
            study = f"{byline} ({int(r['year'])})"
            emo = construct.get((r["study_key"], r["bias_family"], r["emotion_block"]),
                                str(r["emotion_block"]).replace("_", " "))
            lines.append(
                f"{_clip(esc(study), 29)} & {int(r['n_analysis'])} & {_clip(esc(emo), 32)} & "
                f"{design_abbr.get(r['design'], r['design'])} & "
                f"${r['g']:+.2f}$ & {r['se_g']:.3f} \\\\"
            )
    lines.append(r"\end{longtable}")
    (TABLES / "tableS_meta_studies.tex").write_text("\n".join(lines) + "\n")


def table_test_retest(rel: dict, forecast_retest: dict | None = None) -> None:
    def block(title: str, items: dict) -> list[str]:
        out = [f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\"]
        for name, s in items.items():
            tol = next((f"{s[k]:.1f}\\%" for k in ("pct_within_100", "pct_within_10")
                        if k in s), "n/a")
            sign = f"{s['sign_concordance']*100:.1f}\\%" if np.isfinite(s.get("sign_concordance", np.nan)) else "n/a"
            out.append(
                f"\\hspace{{1em}}{esc(name)} & {int(s['n']):,} & {s['pearson_r']:.3f} & "
                f"{s['spearman_rho']:.3f} & {s['icc21']:.3f} & {s['mean_abs_diff']:.1f} & "
                f"{tol} & {sign} \\\\"
            )
        return out

    out = ["% Test-retest agreement by measurement sub-domain",
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}", r"\toprule",
           r"Sub-domain & $n$ & $r$ & $\rho$ & ICC(2,1) & MAD & Within tol. & Sign \\",
           r"\midrule"]
    out += block("Instrument level", {
        "All ECBSS cells": rel["ecbss_overall"],
        "All affective-component ratings": rel["vacus_overall"],
        "Bias-family sensitivity weights": rel["sensitivity_weights"],
    })
    out.append(r"\midrule")
    out += block("Bias-family sub-domains", rel["ecbss_by_family"])
    out.append(r"\midrule")
    out += block("Emotion-cluster sub-domains", rel["ecbss_by_cluster"])
    out.append(r"\midrule")
    names = {"V": "Valence", "A": "Arousal", "C": "Control", "U": "Uncertainty", "S": "Social orientation"}
    out += block("Affective-component sub-domains",
                 {names[k]: v for k, v in rel["vacus_by_component"].items()})
    if forecast_retest:
        f = forecast_retest
        out.append(r"\midrule")
        out.append(r"\multicolumn{8}{@{}l}{\textit{Per-contrast forecast (Hedges' $g$ units)}} \\")
        out.append(
            f"\\hspace{{1em}}Deliberative forecast & {int(f['n']):,} & {f['pearson_r']:.3f} & "
            f"{f['spearman_rho']:.3f} & {f['icc21']:.3f} & {f['mean_abs_diff']:.3f} & "
            f"{f['pct_within_0.20']:.1f}\\% & {f['sign_concordance']*100:.1f}\\% \\\\"
        )
    out += [r"\bottomrule", r"\end{tabular*}"]
    (TABLES / "tableS_test_retest.tex").write_text("\n".join(out) + "\n")


def main() -> None:
    meta = json.loads((lib.OUT / "08_meta_results.json").read_text())
    cal = json.loads((lib.OUT / "10_calibration_results.json").read_text())
    agg = pd.read_csv(lib.OUT / "07_effects_aggregated.csv")
    raw = pd.read_csv(lib.OUT / "07_effects_harmonised.csv")

    table_meta_family(meta)
    table_track_validity(cal)
    table_calibration(cal)
    table_studies(agg, raw)

    rel_path = REL / "test_retest_metrics.json"
    if rel_path.exists():
        table_test_retest(json.loads(rel_path.read_text()), cal.get("forecast_retest"))
        print("  wrote tableS_test_retest.tex")
    print(f"Tables written to {TABLES}")


if __name__ == "__main__":
    main()
