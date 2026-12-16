"""Figure 3: the emotion-by-bias map in detail (bias level).

A  every emotion ranked by its mean shift over the 258 biases (dot), with the interquartile range over
   the biases (bar), coloured by emotion cluster; the five largest and smallest are named
B  the distribution of all cells of each bias family (emotions x biases of the family), with the
   median, the interquartile range and the share of amplifying cells
C  the biases inside each family: every bias at its mean shift over the 239 emotions, in the family's
   colour (the colours of Figure 1); the five most and least amplified biases overall are named
D  the profiles of the 12 emotions with the largest and the 12 with the smallest mean shift over the
   families, each labelled with its mean and SD over the 258 biases
Values are bias shifts in SD units (each cell divided by the SD of all elicited cells).

Usage: python src/analysis/fig_mapping_detail.py [--matrix PATH] [--name NAME]
       (default: the five-model mean of Stage 23; writes paper/assets/figures/fig3_mapping_detail.pdf/png)
"""
from __future__ import annotations

import argparse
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
from analysis.data_loader import load_taxonomy  # noqa: E402

OUT = ROOT / "src/review_stages/analysis_outputs"
LEAF_MATRIX = ROOT / "src/review_stages/23_leaf_rescore/analysis/matrices/five_model_mean.csv"
MINUS = "−"
GREY = "#444444"


def fmt(v: float, nd: int = 2) -> str:
    return f"{v:+.{nd}f}".replace("-", MINUS)


def listing(ax, x: float, y: float, head: str, items: list[str], ha: str, va: str, fs_head: float,
            fs_item: float, color: str = "#1d1d1d", box: bool = False, zorder: int = 6) -> None:
    """A short ranked list in a panel: the heading in regular type, the items smaller and in italics.
    (x, y) is the anchor in axes coordinates; va is "top", "bottom" or "center" for the whole block."""
    ls = 1.25
    head_h, item_h = fs_head * ls, len(items) * fs_item * ls
    if va == "top":
        dy_head, dy_items = 0.0, -head_h
    elif va == "bottom":
        dy_head, dy_items = item_h + head_h + 0.5, item_h
    else:
        dy_head, dy_items = (head_h + item_h) / 2, (head_h + item_h) / 2 - head_h
    bb = dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.1) if box else None
    common = dict(xycoords="axes fraction", textcoords="offset points", ha=ha, va="top", color=color,
                  linespacing=ls, zorder=zorder, annotation_clip=False)
    ax.annotate(head, (x, y), xytext=(0, dy_head), fontsize=fs_head, bbox=bb, **common)
    ax.annotate("\n".join(items), (x, y), xytext=(0, dy_items), fontsize=fs_item, style="italic", bbox=bb, **common)


def load(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    m = pd.read_csv(path, index_col=0)
    m.index.name = "emotion"
    _, tax = load_taxonomy()
    tax = tax.set_index("leaf_bias")
    leaves = [lf for lf in tax.index if lf in m.columns]
    m = m[leaves]
    cl = pd.read_csv(OUT / "emotion_cluster_labels.csv", index_col="emotion")["emotion_cluster"].astype(int)
    common = m.index.intersection(cl.index)
    sd = float(np.nanstd(m.to_numpy(dtype=float), ddof=1))
    return m.loc[common] / sd, tax.loc[leaves], cl.loc[common]


def family_colours(tax: pd.DataFrame) -> dict[str, str]:
    """The family colours of Figure 1 (taxonomy order, validated palette)."""
    return {f: vz.FAMILY_COLORS_CB[i] for i, f in enumerate(pd.unique(tax["family"]))}


@vz._sans_figure
def make(path: Path = LEAF_MATRIX, name: str = "fig3_mapping_detail") -> None:
    z, tax, cl = load(path)
    fam_of = tax["family"]
    fams = list(pd.unique(fam_of))
    short = {f: vz.FAMILY_SHORT.get(f, f) for f in fams}
    fcol = family_colours(tax)
    col = {e: vz.CLUSTER_COLORS[c % len(vz.CLUSTER_COLORS)] for e, c in cl.items()}
    n_e, n_l = z.shape
    mean_e = z.mean(axis=1).sort_values(ascending=False)
    sd_e = z.std(axis=1, ddof=1)
    zf = z.T.groupby(fam_of).mean().T            # emotion x family: mean over the family's biases

    fig = plt.figure(figsize=(7.2, 9.8))
    outer = fig.add_gridspec(3, 1, height_ratios=[0.80, 1.05, 1.30], hspace=0.36,
                             left=0.215, right=0.985, top=0.955, bottom=0.075)

    # A: every emotion ranked, full width
    ax = fig.add_subplot(outer[0])
    x = np.arange(n_e)
    q1 = z.loc[mean_e.index].quantile(0.25, axis=1)
    q3 = z.loc[mean_e.index].quantile(0.75, axis=1)
    ax.vlines(x, q1, q3, color="#d4d4d4", lw=1.15, zorder=1)
    ax.scatter(x, mean_e.values, s=7, c=[col[e] for e in mean_e.index], zorder=3, linewidths=0)
    ax.axhline(0, color="#7f7f7f", lw=0.6)
    top, bot = mean_e.index[:5], mean_e.index[-5:]
    listing(ax, 0.995, 0.97, "Largest mean shift", [f"{e}  {fmt(mean_e[e])}" for e in top],
            ha="right", va="top", fs_head=6.3, fs_item=5.7)
    listing(ax, 0.008, 0.04, "Smallest mean shift", [f"{e}  {fmt(mean_e[e])}" for e in bot],
            ha="left", va="bottom", fs_head=6.3, fs_item=5.7, box=True)
    ax.set_xlim(-2, n_e + 1)
    ax.set_xticks([])
    ax.set_xlabel(f"{n_e} emotional states, ranked by their mean shift over the {n_l} biases")
    ax.set_ylabel("Bias shift (SD units)")
    ax.set_title(f"Mean over the {n_l} biases (dot) and interquartile range over the biases (bar)",
                 fontsize=7.5, loc="left", color=GREY)
    vz._despine(ax)
    pos = ax.get_position()
    ax.set_position([0.075, pos.y0, 0.985 - 0.075, pos.height])
    vz._panel_label(ax, "A", x=-0.065, y=1.06)

    # B and C share the family rows
    mid = outer[1].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.09)
    order = sorted(fams, key=lambda f: np.nanmedian(z.loc[:, fam_of[fam_of == f].index].to_numpy()))
    axb = fig.add_subplot(mid[0, 0])
    data = [z.loc[:, fam_of[fam_of == f].index].to_numpy().ravel() for f in order]
    parts = axb.violinplot(data, vert=False, showextrema=False, widths=0.85, points=200)
    for b, f in zip(parts["bodies"], order):
        b.set_facecolor(fcol[f]); b.set_edgecolor("none"); b.set_alpha(0.30)
    for i, d in enumerate(data, 1):
        a, med, c = np.nanpercentile(d, [25, 50, 75])
        axb.hlines(i, a, c, color="#3b4a5a", lw=2.0)
        axb.plot(med, i, "o", ms=3.0, color="white", mec="#3b4a5a", mew=0.9)
        axb.text(0.995, i, f"{100 * np.nanmean(d > 0):.0f}%", transform=axb.get_yaxis_transform(), ha="right",
                 va="center", fontsize=6.2, color="#555555")
    axb.text(0.995, len(order) + 0.62, "amplifying", transform=axb.get_yaxis_transform(), ha="right",
             fontsize=6.2, color="#555555")
    axb.axvline(0, color="#7f7f7f", lw=0.6)
    axb.set_yticks(range(1, len(order) + 1))
    axb.set_yticklabels([f"{short[f]} ({int((fam_of == f).sum())})" for f in order], fontsize=6.5)
    axb.set_ylim(0.4, len(order) + 1.05)
    axb.set_xlabel("Bias shift (SD units)")
    axb.set_title("All cells of each family (emotions × biases)", fontsize=7.5, loc="left", color=GREY)
    vz._despine(axb)
    pb = axb.get_position()   # a little to the left; the panel letter keeps its place
    axb.set_position([pb.x0 - 0.02, pb.y0, pb.width, pb.height])
    vz._panel_label(axb, "B", x=-0.53 + 0.02 / pb.width, y=1.08)

    axc = fig.add_subplot(mid[0, 1], sharey=axb)
    leaf_mean = z.mean(axis=0)
    rng = np.random.default_rng(7)
    for i, f in enumerate(order, 1):
        lv = fam_of[fam_of == f].index
        v = leaf_mean[lv].to_numpy()
        axc.hlines(i, v.min(), v.max(), color=fcol[f], lw=0.8, alpha=0.55, zorder=2)
        axc.scatter(v, i + rng.uniform(-0.2, 0.2, len(v)), s=10, color=fcol[f], alpha=0.9, linewidths=0.3,
                    edgecolors="white", zorder=3)
    def _key(lfs) -> list[str]:
        return [f"{tax.loc[lf, 'leaf_label']}  {fmt(leaf_mean[lf])}" for lf in lfs]
    hi_l, lo_l = list(leaf_mean.nlargest(5).index), list(leaf_mean.nsmallest(5).index)
    for lf in hi_l + lo_l:
        i = order.index(fam_of[lf]) + 1
        axc.scatter([leaf_mean[lf]], [i], s=26, facecolors="none", edgecolors="#222222", linewidths=0.7, zorder=4)
    listing(axc, 0.015, 0.50, "Most amplified", _key(hi_l), ha="left", va="center", fs_head=5.9, fs_item=5.3,
            color="#333333", box=True)
    listing(axc, 0.015, 0.97, "Least amplified", _key(lo_l), ha="left", va="top", fs_head=5.9, fs_item=5.3,
            color="#333333", box=True)
    span = float(leaf_mean.max() - leaf_mean.min())
    axc.set_xlim(float(leaf_mean.min()) - 0.95 * span, float(leaf_mean.max()) + 0.06 * span)
    axc.axvline(0, color="#7f7f7f", lw=0.6)
    plt.setp(axc.get_yticklabels(), visible=False)
    axc.tick_params(axis="y", length=0)
    axc.set_xlabel(f"Mean shift of each bias over the {n_e} emotions (SD units)")
    axc.set_title("Each bias inside its family", fontsize=7.5, loc="left", color=GREY)
    vz._despine(axc)
    vz._panel_label(axc, "C", x=-0.085, y=1.08)

    # D and E: per-family profiles of selected emotions, families as columns, one colour scale
    fam_order = zf.mean().sort_values(ascending=False).index.tolist()
    rows_d = list(mean_e.index[:12]) + list(mean_e.index[-12:])

    def _extremes(high: bool) -> list[tuple[str, str]]:
        """For every family the emotion with its largest (or smallest) value, each emotion used once."""
        st = zf.stack().sort_values(ascending=not high)
        picked, used_f, used_e = [], set(), set()
        for (e, f), _ in st.items():
            if f in used_f or e in used_e:
                continue
            picked.append((e, f)); used_f.add(f); used_e.add(e)
            if len(used_f) == len(fam_order):
                break
        picked.sort(key=lambda ef: zf.loc[ef[0], ef[1]], reverse=True)
        return picked

    hi_e, lo_e = _extremes(True), _extremes(False)
    rows_e = [e for e, _ in hi_e] + [e for e, _ in lo_e]
    sel_f = dict(hi_e + lo_e)
    vmax = float(np.ceil(np.abs(zf.loc[rows_d + rows_e, fam_order].values).max() * 2) / 2)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    tmp = fig.add_subplot(outer[2]); box = tmp.get_position(); tmp.remove()
    axd = fig.add_axes([0.150, box.y0, 0.305, box.height])
    axe = fig.add_axes([0.625, box.y0, 0.305, box.height])
    for axh, rows, split in ((axd, rows_d, 12), (axe, rows_e, len(hi_e))):
        H = zf.loc[rows, fam_order]
        im = axh.imshow(H.values, aspect="auto", cmap=vz.ECBSS_CMAP, norm=norm, interpolation="nearest")
        for i in range(1, len(rows)):
            axh.axhline(i - 0.5, color="white", lw=0.5 if i != split else 2.2)
        for j in range(1, len(fam_order)):
            axh.axvline(j - 0.5, color="white", lw=0.5)
        axh.set_yticks(range(len(rows)))
        axh.set_xticks(range(len(fam_order)))
        axh.set_xticklabels([short[f] for f in fam_order], fontsize=5.7, rotation=40, ha="right", rotation_mode="anchor")
        axh.tick_params(length=0)
        for sp in axh.spines.values():
            sp.set_visible(False)
    axd.set_yticklabels([f"{e}  {fmt(mean_e[e])} ± {sd_e[e]:.2f}" for e in rows_d], fontsize=5.6)
    axe.set_yticklabels([f"{e}  {fmt(zf.loc[e, sel_f[e]])}" for e in rows_e], fontsize=5.6)
    for axh, rows in ((axd, rows_d), (axe, rows_e)):
        for t, e in zip(axh.get_yticklabels(), rows):
            t.set_color(col[e])
    for i, e in enumerate(rows_e):
        j = fam_order.index(sel_f[e])
        axe.scatter([j], [i], s=7, c="#111111", linewidths=0, zorder=5)
    axd.set_title("12 highest and 12 lowest emotions by mean shift\n(label: mean ± SD over the biases)",
                  fontsize=7.0, loc="left", color=GREY)
    axe.set_title("Strongest amplifier and attenuator of each family\n(dot: the selected cell; label: its value)",
                  fontsize=7.0, loc="left", color=GREY)
    cax = fig.add_axes([0.948, box.y0 + box.height * 0.25, 0.010, box.height * 0.5])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("SD units", fontsize=6.4)
    cb.ax.tick_params(labelsize=6.0, length=2)
    cb.outline.set_linewidth(0.4)
    vz._panel_label(axd, "D", x=-0.47, y=1.09)
    vz._panel_label(axe, "E", x=-0.40, y=1.09)

    handles = [Line2D([], [], marker="o", ls="", ms=4.5, color=vz.CLUSTER_COLORS[c % len(vz.CLUSTER_COLORS)],
                      label=vz.CLUSTER_LABELS.get(c, f"C{c}")) for c in sorted(cl.unique())]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=6.4,
               bbox_to_anchor=(0.5, 0.999), handletextpad=0.2, columnspacing=1.0)
    vz._save(fig, name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default=str(LEAF_MATRIX))
    ap.add_argument("--name", default="fig3_mapping_detail")
    a = ap.parse_args()
    make(Path(a.matrix), a.name)
