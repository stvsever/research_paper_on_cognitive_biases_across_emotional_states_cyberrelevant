# Analysis outputs

Canonical datasets written by `src/analysis/run_pipeline.py` from the bias-level map; the figures and tables of the paper are built from these files.

| File | Contents |
| --- | --- |
| `ecbss_leaf.csv` | **The map:** 239 emotions x 258 biases, five-model mean, rubric points from -1000 to +1000 against a neutral state |
| `ecbss_direct.csv`, `ecbss_readout_raw.csv` | Family means of the map (239 x 11), wide and long |
| `primary_run_provenance.json` | Which run the canonical files come from, with the scale of the map |
| `emotion_cluster_labels.csv`, `cluster_profiles.csv`, `cluster_ecbss.csv`, `silhouette_analysis.json`, `cluster_k7_comparison.json` | The six emotion clusters: membership, component profiles, family means and the choice of six |
| `bootstrap_cluster_means.json`, `cluster_contrasts.json`, `profile_clustering.json` | Bootstrap intervals and tests of the cluster profiles, and the clustering of emotions on their bias-level profiles |
| `regression_results.json`, `permutation_test_regression.json`, `variance_decomposition.json`, `assumption_checks.json` | The component model, its permutation tests, the variance decomposition and assumption checks |
| `factor_analysis.json`, `pca_with_loadings*.{json,csv}`, `canonical_correlation.json` | Factor analysis, PCA and canonical correlation |
| `emotion_similarity.csv`, `bias_similarity.csv`, `network_metrics.json` | Similarity of emotions and of families |
| `top_cells.csv`, `top_by_family.csv`, `top_emotions.csv`, `summary_stats.json` | Strongest cells and summary statistics |
| `readout_investigation.json` | The answer-format investigation (Supplementary Figure S4) |
| `advanced_analysis_summary.json`, `composite_blend_cache.json`, `cohen_d_*.json` | Intermediate results of the advanced analyses |

The statistics the manuscript reports come from `../23_leaf_rescore/analysis/results.md` (map, components, reliability), `../23_leaf_rescore/forecasts/reference_values.json` (agreement with the observed effects) and `../18_meta_analytic_calibration/outputs/08_meta_results.json` (benchmark).
