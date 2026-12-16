"""Supplementary figure: the bias-shift map at every level of the two hierarchies.

Rows of panels go from the coarsest to the finest level of the bias taxonomy (11 families, 41 clusters,
258 biases); the left column keeps the emotions at the level of the six affective clusters, the right
column shows the 239 single emotions, so panel F is the full emotion-by-bias map. Every cell is a mean of
the five-model bias shifts in SD units of all 61,662 cells. Columns are ordered by the taxonomy (families,
clusters within families, biases within clusters by their mean shift); rows by cluster and, within a
cluster, by the emotion's mean shift. Colour strips mark the bias family of every column and the emotion
cluster of every row.
Writes paper/assets/figures/figS_multilevel_map.pdf and .png.
Usage: python src/analysis/fig_multilevel_map.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import analysis.visualizations_v2 as vz  # noqa: E402
from analysis.data_loader import get_cluster_labels, load_taxonomy  # noqa: E402

OUT = ROOT / "src/review_stages/analysis_outputs"
GREY = "#444444"


def main() -> None:
    _, tax = load_taxonomy()
    leaf = pd.read_csv(OUT / "ecbss_leaf.csv", index_col="emotion")
    sd = float(np.nanstd(leaf.to_numpy(dtype=float), ddof=1))
    Z = leaf / sd
    cl = pd.read_csv(OUT / "emotion_cluster_labels.csv").set_index("emotion")["emotion_cluster"].reindex(Z.index)
    names = get_cluster_labels()

    meta = tax.set_index("leaf_bias").loc[Z.columns]
    fams = list(pd.unique(tax["family"]))
    fam_col = {f: vz.FAMILY_COLORS_CB[i] for i, f in enumerate(fams)}
    col_mean = Z.mean(axis=0)
    order_leaf, order_clu = [], []
    for f in fams:
        for c in pd.unique(tax.loc[tax["family"] == f, "cluster"]):
            lv = meta.index[(meta["family"] == f) & (meta["cluster"] == c)]
            order_leaf += list(col_mean.loc[lv].sort_values(ascending=False).index)
            order_clu.append((f, c))
    cl_order = list(Z.mean(axis=1).groupby(cl).mean().sort_values(ascending=False).index)
    em_mean = Z.mean(axis=1)
    order_em = []
    for c in cl_order:
        order_em += list(em_mean[cl == c].sort_values(ascending=False).index)

    Zl = Z.loc[order_em, order_leaf]
    by_clu = pd.DataFrame({f"{f}|{c}": Zl[meta.loc[order_leaf].index[(meta.loc[order_leaf, "family"] == f).values
                                                                   & (meta.loc[order_leaf, "cluster"] == c).values]].mean(axis=1)
                           for f, c in order_clu})
    by_fam = pd.DataFrame({f: Zl[meta.loc[order_leaf].index[(meta.loc[order_leaf, "family"] == f).values]].mean(axis=1)
                           for f in fams})
    em_cl = cl.loc[order_em]
    levels = [
        ("bias families", by_fam, np.array(fams)),
        ("bias clusters", by_clu, np.array([k.split("|")[0] for k in by_clu.columns])),
        ("single biases", Zl, meta.loc[order_leaf, "family"].to_numpy()),
    ]

    plt.rcParams.update(vz._SANS_RC)
    fs, fst = 6.4, 7.2
    fig = plt.figure(figsize=(7.2, 9.0))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.40, wspace=0.12,
                           left=0.135, right=0.985, top=0.955, bottom=0.085, width_ratios=[1, 1])
    norm = TwoSlopeNorm(vmin=-2.5, vcenter=0, vmax=2.5)
    fam_idx = {f: i for i, f in enumerate(fams)}
    fam_cmap = ListedColormap([fam_col[f] for f in fams])
    clu_cmap = ListedColormap([vz.CLUSTER_COLORS[c % len(vz.CLUSTER_COLORS)] for c in range(6)])
    letters = iter("ABCDEF")
    im = None
    for r, (lev, M, colfam) in enumerate(levels):
        for side in (0, 1):
            ax = fig.add_subplot(gs[r, side])
            if side == 0:
                H = M.groupby(em_cl.values).mean().loc[cl_order]
                rows_cl = np.array(cl_order)
                rlab = f"{len(cl_order)} emotion clusters"
            else:
                H = M
                rows_cl = em_cl.to_numpy()
                rlab = f"{len(H)} emotions"
            im = ax.imshow(H.to_numpy(dtype=float), aspect="auto", cmap=vz.ECBSS_CMAP, norm=norm, interpolation="nearest")
            ax.set_xticks([])
            if side == 0:
                ax.set_yticks(range(len(cl_order)))
                ax.set_yticklabels([names[c] for c in cl_order], fontsize=fs - 0.2)
                for t, c in zip(ax.get_yticklabels(), cl_order):
                    t.set_color(vz.CLUSTER_COLORS[c % len(vz.CLUSTER_COLORS)])
            else:
                ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.tick_params(length=0, pad=5)
            top = ax.inset_axes([0, 1.012, 1, 0.035])
            top.imshow(np.array([[fam_idx[f] for f in colfam]]), aspect="auto", cmap=fam_cmap, vmin=-0.5,
                       vmax=len(fams) - 0.5, interpolation="nearest")
            top.set_axis_off()
            left = ax.inset_axes([-0.028 if side == 1 else -0.02, 0, 0.018, 1])
            left.imshow(rows_cl.reshape(-1, 1), aspect="auto", cmap=clu_cmap, vmin=-0.5, vmax=5.5, interpolation="nearest")
            left.set_axis_off()
            if lev == "bias families":
                for j, f in enumerate(fams):
                    ax.text(j, len(H) - 0.5 + (0.08 * len(H) if side == 1 else 0.12), vz.FAMILY_ABBR.get(f, f[:3]),
                            ha="center", va="top", fontsize=fs - 1.2, color=GREY, rotation=0)
            ax.set_title(f"{rlab} × {M.shape[1]} {lev}", fontsize=fst, loc="left", color=GREY, pad=9)
            vz._panel_label(ax, next(letters), x=-0.46 if side == 0 else -0.09, y=1.16)

    h1 = [Patch(fc=fam_col[f], ec="none", label=vz.FAMILY_SHORT.get(f, f)) for f in fams]
    leg1 = fig.legend(handles=h1, loc="lower left", bbox_to_anchor=(0.135, 0.0), ncol=4, fontsize=fs - 0.8, frameon=False,
                      title="Bias family (column strip)", title_fontsize=fs - 0.4, handlelength=1.0, columnspacing=1.0)
    leg1._legend_box.align = "left"
    cax = fig.add_axes([0.80, 0.035, 0.17, 0.011])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Bias shift (SD units)", fontsize=fs - 0.6)
    cb.ax.tick_params(labelsize=fs - 1.2, length=2)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"paper/assets/figures/figS_multilevel_map.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved figS_multilevel_map")


if __name__ == "__main__":
    main()
