"""Confirmatory analysis orchestrator.

Consumes the frozen elicitation outputs promoted by
`src/reliability/02_promote_primary.py` and produces every statistic, figure and
table that the manuscript reports. No network calls are made here: the LLM
elicitation is a separate, explicitly versioned stage, so this pipeline is
deterministic and re-runnable offline.

Stage order
    1  data assets                taxonomy, emotion lexicon, V-A-C-U-S matrix
    2  bias sensitivity profiles  family-level component weights (frozen)
    3  analytical ECBSS           component-weighted linear benchmark
    4  direct ECBSS               primary 239 x 11 elicited matrix
    5  core statistics            clustering, PCA, UMAP, mixed model, validation
    6  advanced statistics        factor analysis, bootstrap, permutation, ANOVA
    7  network analysis           bipartite cluster-family graph
    8  figures                    main + supplementary (incl. meta-analysis)
    9  tables                     manuscript and supplementary LaTeX
   10  results summary            results_for_paper.json

Usage:  python3 src/analysis/run_pipeline.py [--force] [--skip-figures]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

import numpy as np
import pandas as pd

OUTPUTS = ROOT / "src/review_stages/analysis_outputs"
META_OUT = ROOT / "src/review_stages/18_meta_analytic_calibration/outputs"
REL_OUT = ROOT / "src/review_stages/19_reliability_test_retest/outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)


def _banner(step: str, total: int, text: str) -> None:
    print(f"\n[{step}/{total}] {text}", flush=True)


def _network_summary(G, net_metrics: dict, ecbss_sd: float) -> dict:
    """Threshold, density and link counts of the bipartite cluster-family network."""
    thr = float(net_metrics.get("ecbss_threshold", G.graph.get("ecbss_threshold", float("nan"))))
    deg = net_metrics.get("degree", {})
    return {
        "ecbss_threshold_points": thr,
        "ecbss_threshold_sd": thr / ecbss_sd,
        "n_links": int(G.number_of_edges()),
        "n_possible_links": net_metrics.get("n_possible_links"),
        "density": float(net_metrics["density"]),
        "density_definition": net_metrics.get("density_definition"),
        "n_amplifying_links": net_metrics.get("n_amplifying_edges"),
        "n_attenuating_links": net_metrics.get("n_attenuating_edges"),
        "mean_link_weight_points": net_metrics.get("mean_edge_weight"),
        "mean_link_weight_sd": (net_metrics.get("mean_edge_weight") or float("nan")) / ecbss_sd,
        "family_degree": {k[3:]: v for k, v in deg.items() if k.startswith("bf_")},
        "cluster_degree": {k[3:]: v for k, v in deg.items() if k.startswith("ec_")},
        "betweenness_distance": net_metrics.get("betweenness_distance"),
    }


def _meta_subgroup_contrasts(meta: dict) -> dict:
    """Tests of the meta-analytic subgroup differences reported in the text.

    Two-subgroup contrasts use z = (g1 - g2) / sqrt(se1^2 + se2^2); the emotion-cluster
    subgroups are compared with the fixed-effect Q_between over the subgroup estimates.
    """
    from scipy import stats

    def _z(a: dict, b: dict) -> dict:
        z = (a["estimate"] - b["estimate"]) / np.sqrt(a["se"] ** 2 + b["se"] ** 2)
        return {"difference": float(a["estimate"] - b["estimate"]), "z": float(z),
                "p": float(2 * stats.norm.sf(abs(z))), "k": [int(a["k"]), int(b["k"])]}

    def _qb(groups: dict) -> dict:
        est = np.array([v["estimate"] for v in groups.values()])
        se = np.array([v["se"] for v in groups.values()])
        w = 1 / se ** 2
        mu = float((w * est).sum() / w.sum())
        q = float((w * (est - mu) ** 2).sum())
        return {"Q_between": q, "df": int(len(est) - 1), "p": float(stats.chi2.sf(q, len(est) - 1))}

    out = {}
    if "within" in meta.get("by_design", {}) and "between" in meta.get("by_design", {}):
        out["within_vs_between_design"] = _z(meta["by_design"]["within"], meta["by_design"]["between"])
    if {"yes", "no"} <= set(meta.get("by_cyber_context", {})):
        out["cyber_vs_other"] = _z(meta["by_cyber_context"]["yes"], meta["by_cyber_context"]["no"])
    if meta.get("by_emotion_cluster"):
        out["emotion_clusters"] = _qb(meta["by_emotion_cluster"])
    if meta.get("by_bias_family"):
        out["bias_families"] = _qb(meta["by_bias_family"])
    return out


def _criterion_summary(cal: dict) -> dict:
    """Criterion shares and the significance of the between-family correlation (n = 11 means)."""
    from scipy import stats

    out = {}
    comp = cal.get("effect_rp_composite", {})
    if comp.get("n_cells"):
        out["n_independent_effects"] = int(comp["n_cells"])
        out["pct_positive_independent_effects"] = 100.0 * comp["n_positive_cells"] / comp["n_cells"]
    dec = cal.get("variance_decomposition", {}).get("resolution_preserved", {})
    if "between_family_r" in dec:
        r, n = float(dec["between_family_r"]), int(dec["n_families"])
        t = r * np.sqrt(n - 2) / np.sqrt(1 - r ** 2)
        out["between_family_r"] = r
        out["between_family_p"] = float(2 * stats.t.sf(abs(t), n - 2))
        out["between_family_n"] = n
        out["within_family_r"] = float(dec.get("within_family_r", float("nan")))
    return out


def run_pipeline(force: bool = False, skip_figures: bool = False) -> None:
    t0 = time.time()
    N = 10
    print("=" * 72)
    print("COGNITIVE BIAS VULNERABILITY - CONFIRMATORY ANALYSIS PIPELINE")
    print("=" * 72)

    # ── 1. Data assets ──────────────────────────────────────────────────────
    _banner(1, N, "Loading data assets...")
    from analysis.data_loader import load_taxonomy, load_emotion_scores, load_emotion_lexicon

    _, taxonomy_df = load_taxonomy()
    emotion_df = load_emotion_scores()
    lexicon = load_emotion_lexicon()
    prov_path = OUTPUTS / "primary_run_provenance.json"
    provenance = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    print(f"  Taxonomy: {len(taxonomy_df)} leaf biases, {taxonomy_df['cluster'].nunique()} clusters, "
          f"{taxonomy_df['family'].nunique()} families")
    print(f"  Emotion lexicon: {len(lexicon)} terms; component scores: {len(emotion_df)}")
    if provenance:
        print(f"  Primary elicitation: {provenance.get('run_id')} / {provenance.get('model')}")

    # ── 2. Bias-family sensitivity profiles ─────────────────────────────────
    _banner(2, N, "Bias-family dimensional sensitivity profiles...")
    profiles_path = OUTPUTS / "bias_sensitivity_profiles.json"
    if not profiles_path.exists():
        raise SystemExit("Missing bias_sensitivity_profiles.json - run the elicitation stage first")
    bias_profiles = json.loads(profiles_path.read_text())
    print(f"  Loaded {len(bias_profiles)} family profiles")

    # ── 3. Analytical ECBSS benchmark ───────────────────────────────────────
    _banner(3, N, "Analytical ECBSS benchmark...")
    from analysis.ecbss_scorer import compute_analytical_ecbss, save_analytical_ecbss

    analytical_ecbss = compute_analytical_ecbss(emotion_df, bias_profiles)
    save_analytical_ecbss(analytical_ecbss)
    print(f"  Analytical matrix: {analytical_ecbss.shape}")

    # ── 4. Direct ECBSS matrix ──────────────────────────────────────────────
    _banner(4, N, "Primary elicited ECBSS matrix...")
    direct_path = OUTPUTS / "ecbss_direct.csv"
    if not direct_path.exists():
        raise SystemExit("Missing ecbss_direct.csv - run src/reliability/01 then 02 first")
    direct_ecbss = pd.read_csv(direct_path, index_col="emotion")
    print(f"  Direct matrix: {direct_ecbss.shape} ({int(direct_ecbss.notna().sum().sum())} scored cells)")

    # ── 5. Core statistics ──────────────────────────────────────────────────
    _banner(5, N, "Core statistical analysis...")
    from analysis.statistical_analysis import (
        cluster_emotions, get_emotion_cluster_profiles, hierarchical_clustering_emotions,
        hierarchical_clustering_biases, run_pca, run_umap, compute_cluster_ecbss,
        run_mixed_effects_regression, validate_analytical_vs_direct,
        test_composite_non_additivity, compute_summary_stats,
    )

    common = emotion_df.index.intersection(direct_ecbss.index)
    primary = direct_ecbss.loc[common]
    emotion_aligned = emotion_df.loc[common]
    analytical_aligned = analytical_ecbss.loc[analytical_ecbss.index.intersection(common)]
    print(f"  Aligned emotions: {len(common)}")

    cluster_labels, _ = cluster_emotions(emotion_aligned)
    cluster_labels.to_csv(OUTPUTS / "emotion_cluster_labels.csv")
    get_emotion_cluster_profiles(emotion_aligned, cluster_labels).to_csv(OUTPUTS / "cluster_profiles.csv")
    cluster_ecbss = compute_cluster_ecbss(primary, cluster_labels)
    cluster_ecbss.to_csv(OUTPUTS / "cluster_ecbss.csv")
    print(f"  Clusters: {cluster_labels.nunique()}; cluster x family matrix {cluster_ecbss.shape}")

    np.save(OUTPUTS / "linkage_emotions.npy", hierarchical_clustering_emotions(emotion_aligned))
    np.save(OUTPUTS / "linkage_biases.npy", hierarchical_clustering_biases(primary))

    pca_coords, pca_model = run_pca(emotion_aligned)
    np.save(OUTPUTS / "pca_coords.npy", pca_coords)
    ev = pca_model.explained_variance_ratio_
    print("  PCA: " + ", ".join(f"PC{i+1}={v*100:.1f}%" for i, v in enumerate(ev)))

    umap_path = OUTPUTS / "umap_coords.npy"
    if umap_path.exists() and not force:
        umap_coords = np.load(umap_path)
        print("  UMAP: loaded from cache")
    else:
        umap_coords = run_umap(emotion_aligned)
        np.save(umap_path, umap_coords)
        print("  UMAP: recomputed")

    regression_results = run_mixed_effects_regression(primary, emotion_aligned)
    validation = validate_analytical_vs_direct(analytical_aligned, primary)
    composite_df = test_composite_non_additivity(primary, emotion_aligned)
    summary = compute_summary_stats(primary, cluster_labels)
    print(f"  Mixed model + validation (r={validation['pearson_r']:.3f}) + composite tests complete")
    print(f"  Summary: {summary['pct_amplifying']:.1f}% amplifying / "
          f"{summary['pct_attenuating']:.1f}% attenuating")

    # ── 6. Advanced statistics ──────────────────────────────────────────────
    _banner(6, N, "Advanced statistical analysis...")
    from analysis.advanced_analysis import run_all_advanced

    advanced = run_all_advanced(force=True)
    print(f"  Completed {len(advanced)} advanced analyses")

    # ── 7. Network analysis ─────────────────────────────────────────────────
    _banner(7, N, "Bipartite network analysis...")
    from analysis.network_analysis import (
        build_bipartite_network, compute_network_metrics,
        compute_emotion_emotion_similarity, compute_bias_bias_similarity,
    )

    G = build_bipartite_network(cluster_ecbss, ecbss_threshold=80)
    net_metrics = compute_network_metrics(G)
    (OUTPUTS / "network_metrics.json").write_text(json.dumps(net_metrics, indent=2, default=float))
    compute_emotion_emotion_similarity(primary).to_csv(OUTPUTS / "emotion_similarity.csv")
    compute_bias_bias_similarity(primary).to_csv(OUTPUTS / "bias_similarity.csv")
    print(f"  Network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges, "
          f"density {net_metrics['density']:.3f}")

    # ── 8. Figures ──────────────────────────────────────────────────────────
    _banner(8, N, "Figure generation...")
    if skip_figures:
        print("  Skipped (--skip-figures)")
    else:
        import subprocess

        subprocess.run([sys.executable, str(ROOT / "src/analysis/generate_figures_v2.py")], check=True)
        if (META_OUT / "10_calibration_results.json").exists():
            from analysis.visualizations_meta import run_meta_figures

            run_meta_figures(include_reliability=(REL_OUT / "test_retest_metrics.json").exists())
        else:
            print("  Meta-analysis figures skipped - Stage 18 outputs not present yet")

    # ── 9. Tables ───────────────────────────────────────────────────────────
    _banner(9, N, "Table generation...")
    import subprocess

    subprocess.run([sys.executable, str(ROOT / "src/analysis/generate_tables.py")], check=True)
    if (META_OUT / "10_calibration_results.json").exists():
        subprocess.run([sys.executable, str(ROOT / "src/meta_analysis/11_generate_tables.py")], check=True)

    # ── 10. Results summary ─────────────────────────────────────────────────
    _banner(10, N, "Assembling results summary...")
    from analysis.data_loader import get_family_short_labels

    short = get_family_short_labels()
    family_means = primary.mean().sort_values(ascending=False)
    cluster_means = cluster_ecbss.mean(axis=1).sort_values(ascending=False)

    results = {
        "provenance": provenance,
        "n_families": int(taxonomy_df["family"].nunique()),
        "n_clusters": int(taxonomy_df["cluster"].nunique()),
        "n_leaf_biases": int(len(taxonomy_df)),
        "n_emotions_scored": int(len(common)),
        "n_ecbss_pairs": int(primary.notna().sum().sum()),
        "ecbss_grand_mean": float(primary.stack().mean()),
        "ecbss_sd": float(primary.stack().std()),
        "ecbss_median": float(primary.stack().median()),
        "pct_amplifying": float(summary["pct_amplifying"]),
        "pct_attenuating": float(summary["pct_attenuating"]),
        "pct_neutral": float(summary["pct_neutral"]),
        "family_means": {short.get(k, k): float(v) for k, v in family_means.items()},
        "cluster_means": {int(k): float(v) for k, v in cluster_means.items()},
        "cluster_sizes": {int(k): int(v) for k, v in cluster_labels.value_counts().items()},
        "validation_pearson_r": float(validation["pearson_r"]),
        "validation_spearman_r": float(validation["spearman_r"]),
        "top_amplifying": summary["top_amplifying"][:8],
        "top_attenuating": summary["top_attenuating"][:8],
        "network_density": float(net_metrics["density"]),
        "n_network_edges": int(G.number_of_edges()),
        "pca_explained_variance": [float(x) for x in ev],
        "overall_regression": {
            "params": regression_results["overall"].get("params", {}),
            "pvalues": regression_results["overall"].get("pvalues", {}),
            "bse": regression_results["overall"].get("bse", {}),
            "random_intercept": regression_results["overall"].get("random_intercept", {}),
        },
        "standardised_regression": regression_results.get("standardised", {}),
        "per_family_standardised": regression_results.get("per_family_standardised", {}),
        "ecbss_grand_mean_sd_units": float(primary.stack().mean() / primary.stack().std()),
        "family_means_sd_units": {short.get(k, k): float(v / primary.stack().std()) for k, v in family_means.items()},
        "cluster_means_sd_units": {int(k): float(v / primary.stack().std()) for k, v in cluster_means.items()},
        "rq4_comparison": regression_results.get("rq4_comparison", {}),
        "component_collinearity": regression_results.get("component_collinearity", {}),
        # Primary inference: crossed random intercepts for emotion and family.
        "crossed_regression": regression_results.get("crossed_standardised", {}),
        "crossed_regression_rubric": regression_results.get("crossed_rubric", {}),
        "conditional_effects": regression_results.get("conditional_effects", {}),
        "profile_permutation_p": advanced.get("permutation_test_regression", {}).get("p_values", {}),
        "freedman_lane": advanced.get("permutation_test_regression", {}).get("freedman_lane", {}),
        "variance_decomposition": advanced.get("variance_decomposition", {}),
        "silhouette_scores": advanced.get("silhouette_analysis", {}).get("scores", {}),
        "cluster_contrasts": advanced.get("cluster_contrasts", {}),
        "cluster_k7_comparison": advanced.get("cluster_k7_comparison", {}),
        "network": _network_summary(G, net_metrics, float(primary.stack().std())),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    if (META_OUT / "08_meta_results.json").exists():
        results["meta_analysis"] = json.loads((META_OUT / "08_meta_results.json").read_text())
        results["meta_subgroup_contrasts"] = _meta_subgroup_contrasts(results["meta_analysis"])
    if (META_OUT / "10_calibration_results.json").exists():
        # The matrix-cell comparison is archived, not reported (see archived_track.py).
        from analysis.archived_track import split_calibration, write_archive

        cal = json.loads((META_OUT / "10_calibration_results.json").read_text())
        results["calibration"] = split_calibration(cal)[0]
        write_archive(cal)
        results["criterion_summary"] = _criterion_summary(results["calibration"])
    rel = REL_OUT / "test_retest_metrics.json"
    if rel.exists():
        results["reliability"] = json.loads(rel.read_text())

    (OUTPUTS / "results_for_paper.json").write_text(json.dumps(results, indent=2, default=float))
    print(f"  Written to {OUTPUTS / 'results_for_paper.json'}")

    print("\n" + "=" * 72)
    print(f"PIPELINE COMPLETE in {time.time() - t0:.0f}s")
    print("=" * 72)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run the confirmatory analysis pipeline")
    ap.add_argument("--force", action="store_true", help="Recompute cached embeddings (UMAP)")
    ap.add_argument("--skip-figures", action="store_true", help="Statistics and tables only")
    args = ap.parse_args()
    run_pipeline(force=args.force, skip_figures=args.skip_figures)
