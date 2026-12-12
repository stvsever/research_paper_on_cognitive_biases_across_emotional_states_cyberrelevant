"""Most amplifying and most attenuating emotions and single emotion x family cells.

Reads the primary matrix (first administration, promoted to analysis_outputs), the second
administration and the four cross-provider coders of Stage 22, and writes
analysis_outputs/top_emotions.csv and top_cells.csv. Scores are in SD units of each
coder's own cells (zero kept at "no shift"); the panel value is the mean of the five
coders' standardised scores, so a listed state can be checked for robustness.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from analysis.data_loader import get_cluster_labels, get_family_short_labels  # noqa: E402

OUT = ROOT / "src/review_stages/analysis_outputs"
S22 = ROOT / "src/review_stages/22_full_rescore/outputs"
CODERS = ["haiku", "luna", "muse", "glm"]
N_TOP = 12


def _std(m: pd.DataFrame) -> pd.DataFrame:
    return m / float(m.stack().std(ddof=1))


def main() -> None:
    primary = pd.read_csv(OUT / "ecbss_direct.csv", index_col="emotion")
    second = pd.read_csv(S22 / "v41flash/a2/ecbss_direct.csv", index_col="emotion").reindex_like(primary)
    panel = [_std(primary)] + [
        _std(pd.read_csv(S22 / c / "a1/ecbss_direct.csv", index_col="emotion").reindex_like(primary))
        for c in CODERS
    ]
    panel_mean = sum(panel) / len(panel)
    p, s2 = _std(primary), _std(second)
    short = get_family_short_labels()
    names = get_cluster_labels()
    clusters = pd.read_csv(OUT / "emotion_cluster_labels.csv", index_col=0).iloc[:, 0]

    em = pd.DataFrame({
        "mean_sd": p.mean(axis=1),
        "mean_sd_second_administration": s2.mean(axis=1),
        "mean_sd_five_model_panel": panel_mean.mean(axis=1),
    })
    em["rank_primary"] = em["mean_sd"].rank(ascending=False).astype(int)
    em["rank_panel"] = em["mean_sd_five_model_panel"].rank(ascending=False).astype(int)
    em["cluster"] = clusters.reindex(em.index).map(names)
    tops = []
    for e in em.index:
        row = p.loc[e].sort_values(ascending=False)
        tops.append("; ".join(f"{short.get(f, f)} {v:+.2f}" for f, v in row.head(3).items()))
    em["strongest_families"] = tops
    lows = []
    for e in em.index:
        row = p.loc[e].sort_values()
        lows.append("; ".join(f"{short.get(f, f)} {v:+.2f}" for f, v in row.head(3).items()))
    em["most_attenuated_families"] = lows
    em = em.sort_values("mean_sd", ascending=False)
    sel = pd.concat([em.head(N_TOP).assign(group="most amplifying"),
                     em.tail(N_TOP).iloc[::-1].assign(group="most attenuating")])
    sel.round(3).to_csv(OUT / "top_emotions.csv", index_label="emotion")

    cells = p.stack().rename("sd").reset_index()
    cells.columns = ["emotion", "family", "sd"]
    cells["family_label"] = cells["family"].map(lambda f: short.get(f, f))
    cells["sd_second_administration"] = [s2.loc[e, f] for e, f in zip(cells.emotion, cells.family)]
    cells["sd_five_model_panel"] = [panel_mean.loc[e, f] for e, f in zip(cells.emotion, cells.family)]
    cells = cells.sort_values("sd", ascending=False)
    top_cells = pd.concat([cells.head(15).assign(group="most amplifying"),
                           cells.tail(15).iloc[::-1].assign(group="most attenuating")])
    top_cells.round(3).to_csv(OUT / "top_cells.csv", index=False)

    # Strongest pairs per family: the three most amplifying and the most attenuating
    # emotion in each family, with the second administration and the panel for checking.
    rows = []
    for fam, g in cells.groupby("family", sort=False):
        g = g.sort_values("sd", ascending=False)
        for rank, (_, r) in enumerate(g.head(3).iterrows(), start=1):
            rows.append({**r.to_dict(), "group": "most amplifying", "rank_in_family": rank})
        r = g.iloc[-1]
        rows.append({**r.to_dict(), "group": "most attenuating", "rank_in_family": 1})
    by_fam = pd.DataFrame(rows)
    by_fam["panel_same_sign"] = (by_fam["sd"] * by_fam["sd_five_model_panel"]) > 0
    by_fam.round(3).to_csv(OUT / "top_by_family.csv", index=False)
    print(by_fam[by_fam.rank_in_family == 1][["family_label", "group", "emotion", "sd",
          "sd_second_administration", "sd_five_model_panel"]].round(2).to_string(index=False))
    print(sel[["mean_sd", "mean_sd_second_administration", "mean_sd_five_model_panel",
               "rank_panel", "cluster", "strongest_families"]].round(2).to_string())
    print(top_cells[["group", "emotion", "family_label", "sd", "sd_second_administration",
                     "sd_five_model_panel"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
