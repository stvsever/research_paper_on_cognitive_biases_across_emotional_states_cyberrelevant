"""Figure 3: the emotion-by-bias map in detail.

A  every emotion ranked by its mean shift across the bias families, with the range over families
B  the distribution of shifts within every bias family, with the share of amplifying cells
C  the strongest amplifying and attenuating single pairings
D  breadth against selectivity: an emotion's mean shift against its spread over the families
E  the full profile of the emotions with the largest and the most negative mean shifts
Values are bias shifts in SD units (each cell divided by the SD of all elicited cells).
Usage: python src/analysis/fig_mapping_detail.py  (writes paper/assets/figures/fig3_mapping_detail.pdf/png)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import analysis.visualizations_v2 as vz  # noqa: E402  (style, palettes, helpers)

OUT = ROOT / "src/review_stages/analysis_outputs"
MINUS = "−"


def fmt(v: float, nd: int = 1) -> str:
    return f"{v:+.{nd}f}".replace("-", MINUS)


def load() -> tuple[pd.DataFrame, pd.Series, float]:
    m = pd.read_csv(OUT / "ecbss_direct.csv", index_col="emotion")
    cl = pd.read_csv(OUT / "emotion_cluster_labels.csv", index_col="emotion")["emotion_cluster"].astype(int)
    sd = vz._ecbss_sd(m)
    common = m.index.intersection(cl.index)
    return m.loc[common] / sd, cl.loc[common], sd


@vz._sans_figure
def make() -> None:
    z, cl, sd = load()
    fams = list(z.columns)
    short = {f: vz.FAMILY_SHORT.get(f, f) for f in fams}
    col = {e: vz.CLUSTER_COLORS[c % len(vz.CLUSTER_COLORS)] for e, c in cl.items()}
    mean_e = z.mean(axis=1).sort_values(ascending=False)
    sd_e = z.std(axis=1, ddof=1)

    fig = plt.figure(figsize=(7.2, 10.0))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.15, 1.25], width_ratios=[1.35, 1.0],
                          hspace=0.42, wspace=0.42, left=0.08, right=0.92, top=0.935, bottom=0.075)

    # A: every emotion ranked
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(mean_e))
    lo, hi = z.loc[mean_e.index].min(axis=1), z.loc[mean_e.index].max(axis=1)
    ax.vlines(x, lo, hi, color="#d9d9d9", lw=0.6, zorder=1)
    ax.scatter(x, mean_e.values, s=6, c=[col[e] for e in mean_e.index], zorder=3, linewidths=0)
    ax.axhline(0, color="#7f7f7f", lw=0.6)
    top, bot = mean_e.index[:5], mean_e.index[-5:]
    ax.text(0.99, 0.97, "Largest mean shift\n" + "\n".join(f"{e} {fmt(mean_e[e], 2)}" for e in top),
            transform=ax.transAxes, ha="right", va="top", fontsize=6.3, linespacing=1.25)
    ax.text(0.02, 0.03, "Smallest mean shift\n" + "\n".join(f"{e} {fmt(mean_e[e], 2)}" for e in bot),
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.3, linespacing=1.25)
    ax.set_xlim(-3, len(mean_e) + 2)
    ax.set_xticks([])
    ax.set_xlabel(f"{len(mean_e)} emotional states, ranked by mean shift")
    ax.set_ylabel("Bias shift (SD units)")
    ax.set_title("Mean over the 11 families (dot) and range (line)", fontsize=7.5, loc="left", color="#444444")
    vz._panel_label(ax, "A", x=-0.13)

    # B: per family distribution
    ax = fig.add_subplot(gs[0, 1])
    order = z.median().sort_values().index.tolist()
    data = [z[f].values for f in order]
    parts = ax.violinplot(data, vert=False, showextrema=False, widths=0.85)
    for b in parts["bodies"]:
        b.set_facecolor("#c9d6e3"); b.set_edgecolor("none"); b.set_alpha(0.9)
    for i, f in enumerate(order, 1):
        q1, med, q3 = np.percentile(z[f], [25, 50, 75])
        ax.hlines(i, q1, q3, color="#3b4a5a", lw=2.2)
        ax.plot(med, i, "o", ms=3.2, color="white", mec="#3b4a5a", mew=0.9)
        share = (z[f] > 0).mean()
        ax.text(1.02, i, f"{100 * share:.0f}%", transform=ax.get_yaxis_transform(), va="center", fontsize=6.3, color="#555555")
    ax.text(1.02, len(order) + 0.75, "amplify", transform=ax.get_yaxis_transform(), fontsize=6.3, color="#555555")
    ax.axvline(0, color="#7f7f7f", lw=0.6)
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels([short[f] for f in order], fontsize=6.6)
    ax.set_xlabel("Bias shift (SD units)")
    ax.set_title("Distribution over the 239 emotions", fontsize=7.5, loc="left", color="#444444")
    vz._panel_label(ax, "B", x=-0.62)

    # C: strongest single pairings
    ax = fig.add_subplot(gs[1, 0])
    long = z.stack().rename("v").reset_index().rename(columns={"level_1": "family"})
    amp = long.nlargest(10, "v").iloc[::-1]
    att = long.nsmallest(10, "v")
    sel = pd.concat([att, amp], ignore_index=True)
    y = np.arange(len(sel))
    ax.hlines(y, 0, sel["v"], color="#bdbdbd", lw=1.0)
    ax.scatter(sel["v"], y, s=22, c=[col[e] for e in sel["emotion"]], zorder=3, linewidths=0)
    ax.axvline(0, color="#7f7f7f", lw=0.6)
    ax.axhline(9.5, color="#e0e0e0", lw=0.6, ls=(0, (2, 2)))
    ax.set_yticks(y)
    ax.set_yticklabels([f"{e} · {short[f]}" for e, f in zip(sel["emotion"], sel["family"])], fontsize=6.3)
    ax.set_xlabel("Bias shift (SD units)")
    ax.set_title("The 10 strongest attenuating and amplifying pairings", fontsize=7.5, loc="left", color="#444444")
    vz._panel_label(ax, "C", x=-0.62)

    # D: breadth vs selectivity
    ax = fig.add_subplot(gs[1, 1])
    ax.scatter(z.mean(axis=1), sd_e, s=8, c=[col[e] for e in z.index], alpha=0.85, linewidths=0)
    ax.axvline(0, color="#7f7f7f", lw=0.6)
    ann = list(sd_e.nlargest(3).index) + list(z.mean(axis=1).nlargest(1).index) + list(z.mean(axis=1).nsmallest(2).index)
    seen = set()
    for e in ann:
        if e in seen:
            continue
        seen.add(e)
        ax.annotate(e, (z.loc[e].mean(), sd_e[e]), xytext=(3, 2), textcoords="offset points", fontsize=6, color="#333333")
    r = np.corrcoef(z.mean(axis=1), sd_e)[0, 1]
    ax.text(0.03, 0.97, f"r = {r:.2f}".replace("-", MINUS), transform=ax.transAxes, va="top", fontsize=6.6)
    ax.set_xlabel("Mean shift over families (SD units)")
    ax.set_ylabel("Spread over families (SD)")
    ax.set_title("Broad against selective shifts", fontsize=7.5, loc="left", color="#444444")
    vz._panel_label(ax, "D", x=-0.24)

    # E: profiles of the extreme emotions
    ax = fig.add_subplot(gs[2, :])
    rows = list(mean_e.index[:12]) + list(mean_e.index[-12:])
    fam_order = z.mean().sort_values(ascending=False).index.tolist()
    H = z.loc[rows, fam_order]
    vmax = float(np.ceil(np.abs(H.values).max() * 2) / 2)
    im = ax.imshow(H.values, aspect="auto", cmap=vz.ECBSS_CMAP, norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax),
                   interpolation="nearest")
    for i in range(1, len(rows)):
        ax.axhline(i - 0.5, color="white", lw=0.5 if i != 12 else 2.0)
    for j in range(1, len(fam_order)):
        ax.axvline(j - 0.5, color="white", lw=0.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=6.2)
    for t, e in zip(ax.get_yticklabels(), rows):
        t.set_color(col[e])
    ax.set_xticks(range(len(fam_order)))
    ax.set_xticklabels([short[f] for f in fam_order], fontsize=6.6, rotation=30, ha="right", rotation_mode="anchor")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Full profiles of the 12 emotions with the largest and the 12 with the smallest mean shift",
                 fontsize=7.5, loc="left", color="#444444")
    pos = ax.get_position()
    cax = fig.add_axes([0.935, pos.y0 + pos.height * 0.25, 0.012, pos.height * 0.5])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("SD units", fontsize=6.6)
    cb.ax.tick_params(labelsize=6.2, length=2)
    cb.outline.set_linewidth(0.4)
    vz._panel_label(ax, "E", x=-0.10)

    handles = [Line2D([], [], marker="o", ls="", ms=4.5, color=vz.CLUSTER_COLORS[c % len(vz.CLUSTER_COLORS)],
                      label=vz.CLUSTER_LABELS.get(c, f"C{c}")) for c in sorted(cl.unique())]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=6.4,
               bbox_to_anchor=(0.5, 0.995), handletextpad=0.2, columnspacing=1.0,
               title="Emotion cluster (dot colour in A, C and D; label colour in E)", title_fontsize=6.6)
    vz._save(fig, "fig3_mapping_detail")


if __name__ == "__main__":
    make()
