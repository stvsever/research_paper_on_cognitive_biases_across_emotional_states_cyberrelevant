"""Generate LaTeX tables used by the manuscript and supplementary materials."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from analysis.data_loader import (load_emotion_scores, load_taxonomy,
                                  get_family_short_labels, get_cluster_labels)

OUTPUTS = ROOT / "src/review_stages/analysis_outputs"
TABLES = ROOT / "paper/assets/tables"
TABLES.mkdir(parents=True, exist_ok=True)

SHORT = get_family_short_labels()
CLUSTER_LABELS = get_cluster_labels()
CLUSTER_SHORT = get_cluster_labels(short=True)
DIMS = ["V", "A", "C", "U", "S"]


def esc(value: object) -> str:
    """Escape a value for LaTeX."""
    text = str(value)
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
        "#": r"\#",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def write_table(name: str, content: str) -> None:
    (TABLES / name).write_text(content.rstrip() + "\n", encoding="utf-8")
    print(f"wrote {name}")


def cluster_representatives(emotion_df: pd.DataFrame, cluster_labels: pd.Series, n: int = 6) -> dict[int, str]:
    """Return centroid-nearest exemplar emotions for each cluster."""
    z = pd.DataFrame(
        StandardScaler().fit_transform(emotion_df[DIMS]),
        index=emotion_df.index,
        columns=DIMS,
    )
    joined = z.join(cluster_labels.rename("emotion_cluster")).dropna()
    centroids = joined.groupby("emotion_cluster")[DIMS].mean()

    reps: dict[int, str] = {}
    for cid in sorted(centroids.index.astype(int)):
        sub = joined[joined["emotion_cluster"] == cid][DIMS]
        dist = ((sub - centroids.loc[cid]) ** 2).sum(axis=1).sort_values()
        reps[int(cid)] = ", ".join(esc(e) for e in dist.index[:n])
    return reps


def make_cluster_matrix(cluster_ecbss: pd.DataFrame, families: list[str]) -> str:
    """One panel of the cluster-by-family matrix, spread across the full text width."""
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l" + "r" * len(families) + "r@{}}",
        r"\toprule",
        "Cluster & " + " & ".join(esc(SHORT[f]) for f in families) + r" & \textit{Mean} \\",
        r"\midrule",
    ]
    for cid in sorted(cluster_ecbss.index.astype(int)):
        vals = [f"{cluster_ecbss.loc[cid, fam]:+.0f}" for fam in families]
        row_mean = cluster_ecbss.loc[cid, families].mean()
        lines.append(f"{esc(CLUSTER_SHORT[cid])} & " + " & ".join(vals) + f" & \\textit{{{row_mean:+.0f}}} \\\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    return "\n".join(lines)


def _fmt_p(p: float) -> str:
    return "$<.001$" if p < 0.001 else "$" + f"{p:.3f}".lstrip("0") + "$"


def make_mixed_effects_table(reg: dict, perm: dict | None = None) -> str:
    """Table 1: standardised and rubric coefficients from the crossed random-intercepts model.

    Intervals and p-values come from the model with crossed random intercepts for emotion
    and family (REML). The family random-intercept variance is from the family-intercept model
    (ML) with its boundary-corrected likelihood-ratio test against OLS. The emotion-level
    permutation tests are reported in a separate supplementary table
    (make_permutation_table).
    """
    cs, cr = reg["crossed_standardised"], reg["crossed_rubric"]
    names = {"V": "Valence (V)", "A": "Arousal (A)", "C": "Control (C)", "U": "Uncertainty (U)",
             "S": "Social orientation (S)"}
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Predictor & $\beta^{*}$ [95\% CI] & $p$ & $\beta$ (rubric) & $SE$ \\",
        r"\midrule",
        (rf"Intercept\textsuperscript{{a}} & ${cs['params']['Intercept']:+.2f}$ "
         rf"$[{cs['ci_low']['Intercept']:+.2f}, {cs['ci_high']['Intercept']:+.2f}]$ & "
         rf"{_fmt_p(cs['pvalues']['Intercept'])} & ${cr['params']['Intercept']:+.1f}$ & "
         rf"{cr['bse']['Intercept']:.1f} \\"),
    ]
    for d in DIMS:
        lines.append(
            rf"{names[d]} & ${cs['params'][d]:+.2f}$ $[{cs['ci_low'][d]:+.2f}, {cs['ci_high'][d]:+.2f}]$ & "
            rf"{_fmt_p(cs['pvalues'][d])} & ${cr['params'][d]:+.1f}$ & {cr['bse'][d]:.1f} \\"
        )
    ri = reg["standardised"]["random_intercept"]
    vc = cs["variance_components"]
    lrt_p = "p < .001" if ri["lrt_p_boundary"] < 0.001 else f"p = {ri['lrt_p_boundary']:.3f}".replace("0.", ".")
    lines += [
        r"\midrule",
        (rf"Random intercept (family) & \multicolumn{{4}}{{l}}{{$\hat{{\tau}}^2 = {ri['tau2']:.3f}$; "
         rf"likelihood-ratio $\chi^2(1) = {ri['lrt_chi2']:.1f}$, ${lrt_p}$}} \\"),
        (rf"Random intercepts (crossed) & \multicolumn{{4}}{{l}}{{emotion ${vc['emotion']:.3f}$; family "
         rf"${vc['family']:.3f}$; residual ${cs['residual_variance']:.3f}$}} \\"),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines)


def make_permutation_table(reg: dict, perm: dict) -> str:
    """Supplementary table: emotion-level permutation tests of the component coefficients.

    Freedman-Lane: the reduced model's residuals are permuted across emotions (exchangeable
    under the null of no effect of that component). Profile permutation: whole component
    profiles are shuffled across emotions, a null in which no component matters.
    """
    cs = reg["crossed_standardised"]
    fl = perm.get("freedman_lane", {}).get("p_values", {})
    pp = perm.get("p_values", {})
    names = {"V": "Valence (V)", "A": "Arousal (A)", "C": "Control (C)", "U": "Uncertainty (U)",
             "S": "Social orientation (S)"}
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Predictor & $\beta^{*}$ & Model $p$ & Freedman--Lane $p$ & Profile permutation $p$ \\",
        r"\midrule",
    ]
    for d in DIMS:
        lines.append(
            rf"{names[d]} & ${cs['params'][d]:+.2f}$ & {_fmt_p(cs['pvalues'][d])} & "
            rf"{_fmt_p(fl[d]) if d in fl else 'n/a'} & {_fmt_p(pp[d]) if d in pp else 'n/a'} \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def make_longtable(
    name: str,
    caption: str,
    label: str,
    colspec: str,
    header: str,
    body_lines: list[str],
    n_cols: int,
) -> None:
    content = "\n".join(
        [
            rf"\begin{{longtable}}{{{colspec}}}",
            rf"\caption{{{caption}}}\label{{{label}}}\\",
            r"\toprule",
            header,
            r"\midrule",
            r"\endfirsthead",
            rf"\multicolumn{{{n_cols}}}{{@{{}}l}}{{\textbf{{Table \thetable\ (continued)}}}}\\",
            rf"\multicolumn{{{n_cols}}}{{@{{}}p{{\textwidth}}@{{}}}}{{{caption}}}\\",
            r"\toprule",
            header,
            r"\midrule",
            r"\endhead",
            r"\midrule",
            rf"\multicolumn{{{n_cols}}}{{r}}{{\textit{{Continued on next page}}}}\\",
            r"\endfoot",
            r"\bottomrule",
            r"\endlastfoot",
            *body_lines,
            r"\end{longtable}",
        ]
    )
    write_table(name, content)


def main() -> None:
    _, taxonomy_df = load_taxonomy()
    emotion_df = load_emotion_scores()
    ecbss_df = pd.read_csv(OUTPUTS / "ecbss_direct.csv", index_col="emotion")
    regression_results = json.loads((OUTPUTS / "regression_results.json").read_text())
    cluster_ecbss = pd.read_csv(OUTPUTS / "cluster_ecbss.csv", index_col="emotion_cluster")
    cluster_labels = pd.read_csv(OUTPUTS / "emotion_cluster_labels.csv").set_index("emotion")["emotion_cluster"]

    s23 = ROOT / "src/review_stages/23_leaf_rescore/analysis/tables"
    leaf = pd.read_csv(OUTPUTS / "ecbss_leaf.csv", index_col="emotion")
    sd_leaf = float(np.nanstd(leaf.to_numpy(dtype=float), ddof=1))
    tax = taxonomy_df.set_index("leaf_bias")

    # Main Table 1: the nested mixed model of the five-model mean (Stage 23)
    coef = pd.read_csv(s23 / "main_model_coefficients.csv")
    coef = coef[coef["target"] == "five_model_mean"].set_index("term")
    vc = pd.read_csv(s23 / "main_model_variance_components.csv")
    vc = vc[vc["target"] == "five_model_mean"].set_index("level")
    names = {"intercept": "Intercept", "V": "Valence (V)", "A": "Arousal (A)", "C": "Control (C)",
             "U": "Uncertainty (U)", "S": "Social orientation (S)"}
    lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}",
        r"\toprule",
        r"Predictor & $\beta^{*}$ & $SE$ & 95\% CI & $p$ & Permutation $p$ & $\beta$ (points per $SD$) \\",
        r"\midrule",
    ]
    for t in ["intercept"] + DIMS:
        r = coef.loc[t]
        lo, hi = r["ci_low"] / sd_leaf, r["ci_high"] / sd_leaf
        perm = "" if t == "intercept" or pd.isna(r["freedman_lane_p"]) else _fmt_p(float(r["freedman_lane_p"]))
        lines.append(rf"{names[t]} & ${r['standardised']:+.2f}$ & {r['se'] / sd_leaf:.3f} & $[{lo:+.2f}, {hi:+.2f}]$ & "
                     rf"{_fmt_p(float(r['p']))} & {perm} & ${r['estimate']:+.1f}$ \\")
    shares = "; ".join(f"{lab} {100 * vc.loc[k, 'share']:.1f}\\%" for k, lab in
                       (("emotion", "emotion"), ("family", "family"), ("cluster", "cluster"), ("leaf", "bias"),
                        ("residual", "residual")))
    lines += [r"\midrule", rf"Variance shares & \multicolumn{{6}}{{l}}{{{shares}}} \\", r"\bottomrule",
              r"\end{tabular*}"]
    write_table("table_mixed_effects.tex", "\n".join(lines))

    # Supplementary Table S2: the 12 strongest amplifying and attenuating emotion-bias pairs
    z = leaf / sd_leaf
    long = z.stack().rename("v").reset_index().rename(columns={"level_1": "leaf_bias"})
    long["family"] = long["leaf_bias"].map(tax["family"])
    long["label"] = long["leaf_bias"].map(tax["leaf_label"])
    emotion_to_cluster = cluster_labels.to_dict()
    lines = [
        r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}X"
        r">{\raggedright\arraybackslash}p{3.6cm}>{\raggedleft\arraybackslash}p{1.2cm}>{\raggedright\arraybackslash}p{2.5cm}@{}}",
        r"\toprule",
        r"Emotion & Bias & Family & Shift & Emotion cluster \\",
        r"\midrule",
    ]
    for title, sel in (("Strongest amplifying pairs", long.nlargest(12, "v")),
                       ("Strongest attenuating pairs", long.nsmallest(12, "v"))):
        lines.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textbf{{{title}}}}} \\[2pt]")
        for _, r in sel.iterrows():
            cl = emotion_to_cluster.get(r["emotion"])
            lines.append(f"{esc(str(r['emotion']))} & {esc(str(r['label']))} & {esc(SHORT[r['family']])} & "
                         f"${r['v']:+.2f}$ & {esc(CLUSTER_LABELS.get(int(cl), '')) if cl is not None else ''} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabularx}")
    write_table("table2_top_pairs.tex", "\n".join(lines))

    # Supplementary Table S3: family-specific slopes (standardised) and within-family R2
    sl = pd.read_csv(s23 / "component_slopes_by_family.csv")
    sl = sl[sl["target"] == "five_model_mean"]
    r2 = pd.read_csv(s23 / "component_r2_by_family.csv")
    r2 = r2[(r2["target"] == "five_model_mean")]
    r2f = r2[r2["spec"] == "five_components"].set_index("family")
    r2v = r2[r2["spec"].str.contains("valence")].set_index("family") if r2["spec"].str.contains("valence").any() else None
    lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}",
        r"\toprule",
        "Bias family & " + " & ".join(f"$\\beta^{{*}}_{{{d}}}$" for d in DIMS) + r" & $R^2$ & $R^2_{V}$ \\",
        r"\midrule",
    ]
    for fam in [f for f in SHORT if f in set(sl["family"])]:
        sub = sl[sl["family"] == fam].set_index("component")
        cells = []
        for d in DIMS:
            b, se = float(sub.loc[d, "beta_reml"]), float(sub.loc[d, "se_reml"])
            zv = abs(b / se) if se > 0 else 0
            sig = "***" if zv > 3.29 else ("**" if zv > 2.58 else ("*" if zv > 1.96 else ""))
            cells.append(f"${b:+.2f}{'^{' + sig + '}' if sig else ''}$")
        rv = f"{float(r2v.loc[fam, 'r2_within_family']):.3f}" if r2v is not None and fam in r2v.index else ""
        lines.append(f"{esc(SHORT[fam])} ({int(r2f.loc[fam, 'n_leaves'])}) & " + " & ".join(cells) +
                     f" & {float(r2f.loc[fam, 'r2_within_family']):.3f} & {rv} \\\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    write_table("table3_regression.tex", "\n".join(lines))

    # Supplementary Table: test-retest agreement of the bias-level instrument (Stage 23)
    labels = {"five_model_mean": "Five-model mean", "v41flash": "DeepSeek V4.1 Flash", "haiku": "Claude Haiku 5.5",
              "luna": "GPT-6 Luna", "muse": "Muse Ember", "glm": "GLM-5.3 Flash"}
    ri = pd.read_csv(s23 / "retest_instrument.csv").set_index("target")
    cr = pd.read_csv(s23 / "components_retest.csv")
    cr = cr[cr["component"] == "all"].set_index("target")
    lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}",
        r"\toprule",
        r"Model & ICC$(2,1)$ & $SEM$ & $SDC_{95}$ & Sign changes & Bias-deviation $r$ & Components ICC$(2,1)$ \\",
        r"\midrule",
    ]
    for k, lab in labels.items():
        if k not in ri.index:
            continue
        r = ri.loc[k]
        c = f"{cr.loc[k, 'icc21']:.3f}" if k in cr.index else ""
        lines.append(f"{lab} & {r['icc21']:.3f} & {r['sem']:.1f} & {r['sdc95']:.1f} & "
                     f"{100 * r['sign_flip_share']:.1f}\\% & {r['leaf_deviation_r']:.3f} & {c} \\\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    write_table("tableS_test_retest.tex", "\n".join(lines))

    # Supplementary Table S4a-c: cluster x family matrix, at most four families
    # per panel so that every column keeps its full family label.
    matrix_families = [f for f in SHORT if f in cluster_ecbss.columns]
    panels = [matrix_families[i:i + 4] for i in range(0, len(matrix_families), 4)]
    for suffix, fams in zip("abc", panels):
        write_table(f"tableS4{suffix}_cluster_ecbss.tex", make_cluster_matrix(cluster_ecbss, fams))

    # Supplementary Table S5: cluster profiles and exemplar emotions
    cluster_summary = (
        emotion_df.join(cluster_labels.rename("emotion_cluster"))
        .groupby("emotion_cluster")[DIMS]
        .mean()
    )  # rounded once, at formatting, from the unrounded means
    cluster_counts = cluster_labels.value_counts().sort_index()
    representatives = cluster_representatives(emotion_df, cluster_labels)
    lines = [
        r"\begin{tabularx}{\textwidth}{lcrrrrr>{\raggedright\arraybackslash}X}",
        r"\toprule",
        r"Cluster & $n$ & V & A & C & U & S & Representative emotions \\",
        r"\midrule",
    ]
    for cid in sorted(cluster_summary.index.astype(int)):
        row = cluster_summary.loc[cid]
        lines.append(
            f"{esc(CLUSTER_LABELS[cid])} & {int(cluster_counts.loc[cid])} & "
            f"{row['V']:.0f} & {row['A']:.0f} & {row['C']:.0f} & {row['U']:.0f} & {row['S']:.0f} & "
            f"{representatives[cid]} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabularx}"]
    write_table("tableS5_cluster_profiles.tex", "\n".join(lines))


    # Supplementary Table S7: grouped emotion lexicon with full V-A-C-U-S scores
    lexicon_df = (
        emotion_df.join(cluster_labels.rename("emotion_cluster"))
        .reset_index()
        .rename(columns={"index": "emotion"})
        .sort_values(["emotion_cluster", "emotion"])
        .reset_index(drop=True)
    )
    body_lines = []
    for cid in sorted(lexicon_df["emotion_cluster"].astype(int).unique()):
        sub = lexicon_df[lexicon_df["emotion_cluster"] == cid]
        body_lines.append(
            rf"\addlinespace[2pt]\multicolumn{{6}}{{@{{}}l}}{{\textbf{{{esc(CLUSTER_LABELS[cid])}}} "
            rf"($n={len(sub)}$)}} \\"
        )
        for row in sub.itertuples(index=False):
            body_lines.append(
                f"{esc(str(row.emotion).title())} & "
                f"{int(row.V):+d} & {int(row.A):+d} & {int(row.C):+d} & {int(row.U):+d} & {int(row.S):+d} \\\\"
            )
    make_longtable(
        name="tableS8_emotion_lexicon.tex",
        caption="Emotion states in the final lexicon with affective component scores (V = Valence, A = Arousal, C = Control/Coping, U = Uncertainty, S = Social Orientation)",
        label="tab:s8-emotions",
        colspec=(r"@{}p{0.47\textwidth}" + 5 * r">{\raggedleft\arraybackslash}p{0.078\textwidth}" + r"@{}"),
        header=r"Emotion & V & A & C & U & S \\",
        body_lines=body_lines,
        n_cols=6,
    )

    # Supplementary Table S10: full hierarchical leaf inventory
    tax_counts = taxonomy_df.groupby(["family", "cluster"]).size().rename("cluster_n").reset_index()
    fam_counts = taxonomy_df.groupby("family").size().rename("family_n").reset_index()
    s10_df = taxonomy_df.merge(tax_counts, on=["family", "cluster"], how="left")
    s10_df = s10_df.merge(fam_counts, on="family", how="left")
    s10_df = s10_df.sort_values(["family", "cluster", "leaf_label"]) 

    body_s10: list[str] = []
    for fam in [f for f in SHORT if f in s10_df["family"].unique()]:
        fam_sub = s10_df[s10_df["family"] == fam]
        body_s10.append(
            rf"\addlinespace[2pt]\multicolumn{{4}}{{@{{}}l}}{{\textbf{{{esc(SHORT[fam])}}} ($n_{{\mathrm{{leaves}}}}={len(fam_sub)}$)}} \\"
        )
        seen = ""
        for row in fam_sub.itertuples(index=False):
            # The cluster name is printed on the first row of its block only:
            # repeating a long name on every leaf wraps the column and adds nothing.
            label = "" if str(row.cluster_label) == seen else esc(str(row.cluster_label))
            seen = str(row.cluster_label)
            body_s10.append(
                f"{label} & {esc(str(row.leaf_label))} & {int(row.cluster_n)} & {int(row.family_n)} \\\\"
            )

    make_longtable(
        name="tableS10_taxonomy_leaf_inventory.tex",
        caption="Full hierarchical cognitive-bias inventory at leaf level",
        label="tab:s10-taxonomy",
        colspec=(r"@{}p{0.43\textwidth}p{0.33\textwidth}"
                r">{\raggedleft\arraybackslash}p{0.09\textwidth}"
                r">{\raggedleft\arraybackslash}p{0.09\textwidth}@{}"),
        header=r"Cluster & Leaf bias label & Cluster $n$ & Family $n$ \\",
        body_lines=body_s10,
        n_cols=4,
    )

    print("All tables generated successfully.")


if __name__ == "__main__":
    main()
