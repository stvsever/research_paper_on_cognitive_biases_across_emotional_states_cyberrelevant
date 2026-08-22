"""Stage 18.9 - LaTeX tables for the meta-analytic benchmark and reliability.

Writes into paper/assets/tables/:
  tableM1_meta_family.tex        pooled empirical effect per bias family (main body)
  tableS_meta_calibration.tex    calibration and recovery metrics by criterion level
  tableS_meta_studies.tex        full inventory of contributing studies (longtable)
  tableS_test_retest.tex         test-retest agreement by measurement sub-domain

Usage:  python3 src/meta_analysis/09_generate_tables.py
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
           r"\begin{tabular}{@{}lrrrlrrl@{}}", r"\toprule",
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
            f"{int(ov['n_participants']):,} & $\\mathbf{{{ov['estimate']:+.2f}}}$ "
            f"[{ov['ci_low']:+.2f}, {ov['ci_high']:+.2f}] & {ov['I2']:.0f}\\% & {ov['tau2']:.3f} & "
            f"{_p(meta['small_study_effects']['egger'].get('p'))} \\\\",
            r"\bottomrule", r"\end{tabular}"]
    (TABLES / "tableM1_meta_family.tex").write_text("\n".join(out) + "\n")


def table_calibration(cal: dict) -> None:
    levels = [("block", "Emotion block $\\times$ family"),
              ("cluster", "Emotion cluster $\\times$ family"),
              ("family", "Bias-family marginals")]
    metrics = [
        ("Criterion cells", lambda s: f"{int(s['n_cells'])}"),
        ("Pooled estimates ($k$)", lambda s: f"{int(s['total_k'])}"),
        ("Pearson $r$", lambda s: f"{s['pearson_r']:.2f} ({_p(s['pearson_p'])})"),
        ("Spearman $\\rho$", lambda s: f"{s['spearman_rho']:.2f}"),
        ("ICC(2,1)", lambda s: f"{s['icc']['icc21']:.2f}"),
        ("Weighted $R^2$", lambda s: f"{s['r2_weighted']:.2f}"),
        ("Directional concordance", lambda s: f"{s['directional_concordance']*100:.0f}\\%"),
        ("Sign-recovery AUC", lambda s: "n/a" if not np.isfinite(s.get('roc_auc_sign', np.nan))
                                        else f"{s['roc_auc_sign']:.2f}"),
        ("Calibration slope ($g$ per 1000)", lambda s: f"{s['slope_d_per_1000_ecbss']:.3f}"),
        ("Calibration intercept", lambda s: f"{s['intercept']:+.3f}"),
        ("MAE, uncalibrated", lambda s: f"{s['mae_uncalibrated']:.3f}"),
        ("MAE, calibrated", lambda s: f"{s['mae_calibrated']:.3f}"),
        ("RMSE, calibrated", lambda s: f"{s['rmse_calibrated']:.3f}"),
        ("MAE, 5-fold cross-validated", lambda s: f"{s['kfold_mae']:.3f}"),
        ("MAE, leave-one-family-out", lambda s: "n/a" if not np.isfinite(s.get('leave_one_family_out_mae', np.nan))
                                                else f"{s['leave_one_family_out_mae']:.3f}"),
    ]
    out = ["% ECBSS calibration and recovery metrics",
           r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
           "Metric & " + " & ".join(l[1] for l in levels) + r" \\", r"\midrule"]
    for name, fn in metrics:
        cells = []
        for lv, _ in levels:
            s = cal.get(lv, {})
            cells.append(fn(s) if "pearson_r" in s else "n/a")
        out.append(f"{name} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "tableS_meta_calibration.tex").write_text("\n".join(out) + "\n")


def table_studies(agg: pd.DataFrame, raw: pd.DataFrame) -> None:
    short_block = {b: b.replace("_", " ") for b in raw["emotion_block"].unique()}
    fam_abbr = {
        "Attention & Salience": "Att", "Trust & Credibility": "Tru", "Evidence & Belief": "Evi",
        "Memory & Source": "Mem", "Risk & Probability": "Ris", "Temporal & Commitment": "Tem",
        "Social & Authority": "Soc", "Self-Assessment": "Slf", "Interface & Automation": "Int",
        "Privacy & Disclosure": "Pri", "Affect & Mood": "Aff",
    }
    d = agg.sort_values(["family_label", "emotion_block", "year"]).copy()
    lines = [
        "% Inventory of studies contributing to the meta-analytic benchmark",
        r"\begin{longtable}{@{}p{3.5cm}rp{2.6cm}p{2.9cm}crr@{}}",
        r"\caption{Studies contributing effect estimates to the meta-analytic benchmark}",
        r"\label{tab:s-meta-studies}\\",
        r"\toprule",
        r"Study & $N$ & Emotion construct & Bias family & Design & $g$ & $SE$ \\",
        r"\midrule", r"\endfirsthead",
        r"\multicolumn{7}{@{}l}{\textit{Table \thetable\ continued}}\\",
        r"\toprule",
        r"Study & $N$ & Emotion construct & Bias family & Design & $g$ & $SE$ \\",
        r"\midrule", r"\endhead",
        r"\midrule\multicolumn{7}{r@{}}{\textit{continued on next page}}\\", r"\endfoot",
        r"\bottomrule", r"\endlastfoot",
    ]
    design_abbr = {"between": "BS", "within": "WS", "correlational": "Corr", "quasi": "Quasi"}
    for _, r in d.iterrows():
        study = f"{r['first_author']} ({int(r['year'])})" if str(r["first_author"]) else f"({int(r['year'])})"
        lines.append(
            f"{esc(study)} & {int(r['n_analysis'])} & {esc(short_block[r['emotion_block']])} & "
            f"{esc(r['family_label'])} & {design_abbr.get(r['design'], r['design'])} & "
            f"${r['g']:+.2f}$ & {r['se_g']:.3f} \\\\"
        )
    lines.append(r"\end{longtable}")
    (TABLES / "tableS_meta_studies.tex").write_text("\n".join(lines) + "\n")
    _ = fam_abbr


def table_test_retest(rel: dict) -> None:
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
           r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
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
    out += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "tableS_test_retest.tex").write_text("\n".join(out) + "\n")


def main() -> None:
    meta = json.loads((lib.OUT / "07_meta_results.json").read_text())
    cal = json.loads((lib.OUT / "08_calibration_results.json").read_text())
    agg = pd.read_csv(lib.OUT / "06_effects_aggregated.csv")
    raw = pd.read_csv(lib.OUT / "06_effects_harmonised.csv")

    table_meta_family(meta)
    table_calibration(cal)
    table_studies(agg, raw)

    rel_path = REL / "test_retest_metrics.json"
    if rel_path.exists():
        table_test_retest(json.loads(rel_path.read_text()))
        print("  wrote tableS_test_retest.tex")
    print(f"Tables written to {TABLES}")


if __name__ == "__main__":
    main()
