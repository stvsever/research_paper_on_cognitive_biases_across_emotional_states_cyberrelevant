"""Vulnerability profiles derived from the map itself, compared with the affective clusters.

The affective clusters (k-means on the V-A-C-U-S components) are defined without the bias
scores. This script asks the complementary question from the side of the map:
  1. cluster emotions on their bias-shift profiles (rows of the matrix, each bias column
     standardised across emotions) with Ward's hierarchical clustering, choosing the number of
     profiles by silhouette and by bootstrap stability over emotions;
  2. quantify the agreement of that profile partition with the affective partition (adjusted
     Rand index);
  3. test whether the affective clusters differ in the shape of their profiles beyond their mean
     level: the between-cluster share of the row-centred profiles, against a permutation of the
     cluster labels across emotions.
No network calls. Reads src/review_stages/analysis_outputs/ecbss_direct.csv and
emotion_cluster_labels.csv; writes analysis_outputs/profile_clustering.json.
Usage: python3 src/analysis/profile_clustering.py [--matrix PATH] [--labels PATH] [--out PATH]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score, silhouette_score

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "src/review_stages/analysis_outputs"


def ward_labels(X: np.ndarray, k: int) -> np.ndarray:
    return fcluster(linkage(X, method="ward"), t=k, criterion="maxclust")


def shape_statistic(Y: np.ndarray, labels: np.ndarray) -> float:
    """Between-cluster share of the sum of squares of row-centred profiles (profile shape)."""
    S = Y - Y.mean(axis=1, keepdims=True)          # remove each emotion's mean level
    S = S - S.mean(axis=0, keepdims=True)
    ss_tot = float((S ** 2).sum())
    ss_b = 0.0
    for g in np.unique(labels):
        m = S[labels == g].mean(axis=0)
        ss_b += float((labels == g).sum() * (m ** 2).sum())
    return ss_b / ss_tot


def level_statistic(Y: np.ndarray, labels: np.ndarray) -> float:
    lv = Y.mean(axis=1)
    lv = lv - lv.mean()
    ss_tot = float((lv ** 2).sum())
    return sum(float((labels == g).sum() * lv[labels == g].mean() ** 2) for g in np.unique(labels)) / ss_tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default=str(OUT_DIR / "ecbss_direct.csv"))
    ap.add_argument("--labels", default=str(OUT_DIR / "emotion_cluster_labels.csv"))
    ap.add_argument("--out", default=str(OUT_DIR / "profile_clustering.json"))
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261215)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    M = pd.read_csv(a.matrix).set_index("emotion")
    lab = pd.read_csv(a.labels).set_index("emotion")["emotion_cluster"].reindex(M.index)
    assert lab.notna().all()
    Y = M.to_numpy(float)
    Z = (Y - Y.mean(axis=0)) / Y.std(axis=0, ddof=1)   # each bias column standardised across emotions
    aff = lab.to_numpy(int)

    # 1. profile clustering, k = 2..8
    ks = list(range(2, 9))
    sil, stab, ari_aff = {}, {}, {}
    full = {k: ward_labels(Z, k) for k in ks}
    n = Z.shape[0]
    for k in ks:
        sil[k] = float(silhouette_score(Z, full[k]))
        ari_aff[k] = float(adjusted_rand_score(aff, full[k]))
        vals = []
        for _ in range(a.n_boot):
            idx = np.unique(rng.integers(0, n, n))
            lb = ward_labels(Z[idx], k)
            vals.append(adjusted_rand_score(full[k][idx], lb))
        stab[k] = float(np.mean(vals))
    k_best = max(ks, key=lambda k: (round(sil[k], 3), stab[k]))
    prof = full[k_best]
    # profile description: mean standardised shift per bias column for each profile, in SD of all cells
    sd_all = float(Y.std(ddof=1))
    desc = {}
    for g in np.unique(prof):
        rows = Y[prof == g]
        desc[int(g)] = {
            "n": int((prof == g).sum()),
            "mean_shift_sd": float(rows.mean() / sd_all),
            "family_means_sd": {c: float(v / sd_all) for c, v in zip(M.columns, rows.mean(axis=0))},
            "affective_cluster_counts": {int(c): int(((prof == g) & (aff == c)).sum()) for c in np.unique(aff)},
            "examples": list(M.index[prof == g][:8]),
        }
    cont = pd.crosstab(pd.Series(aff, name="affective"), pd.Series(prof, name="profile"))

    # 3. shape test for the affective clusters
    obs_shape, obs_level = shape_statistic(Y, aff), level_statistic(Y, aff)
    ge_s = ge_l = 0
    for _ in range(a.n_perm):
        p = rng.permutation(aff)
        ge_s += shape_statistic(Y, p) >= obs_shape
        ge_l += level_statistic(Y, p) >= obs_level
    res = {
        "n_emotions": int(n), "n_biases": int(Y.shape[1]),
        "k_grid": ks, "silhouette": sil, "bootstrap_stability_ari": stab, "ari_with_affective_k6": ari_aff,
        "k_selected": int(k_best), "rule": "highest silhouette (3 decimals), ties broken by bootstrap stability",
        "ari_selected_vs_affective": ari_aff[k_best],
        "profiles": desc, "contingency_affective_by_profile": cont.to_dict(),
        "shape_test": {"between_cluster_share_of_profile_shape_ss": obs_shape,
                       "p_perm": (ge_s + 1) / (a.n_perm + 1), "n_perm": a.n_perm},
        "level_test": {"between_cluster_share_of_level_ss": obs_level,
                       "p_perm": (ge_l + 1) / (a.n_perm + 1)},
        "matrix": str(Path(a.matrix).relative_to(ROOT)) if a.matrix.startswith(str(ROOT)) else a.matrix,
    }
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("k_selected", "silhouette", "bootstrap_stability_ari", "ari_with_affective_k6", "shape_test", "level_test")}, indent=1))
    print(cont)


if __name__ == "__main__":
    main()
