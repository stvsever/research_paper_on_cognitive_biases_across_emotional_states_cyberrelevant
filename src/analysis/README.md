# Statistical analysis, figures and tables

## Environment

Python 3.11 or later.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e .
cp .env.example .env        # then set OPENROUTER_API_KEY
```

`make setup` does the same. The API key is needed only for the steps that call a language model; it is read from the local `.env` file, which is listed in `.gitignore` and never committed. A container definition is in [`docker/`](../../docker/) (`docker compose -f docker/docker-compose.yml up --build`).

## Offline pipeline

These steps make no network call and are deterministic.

```bash
.venv/bin/python src/reliability/10_leaf_analysis.py                # bias-level matrices, mixed models, reliability, agreement
.venv/bin/python src/reliability/12_forecast_reference_values.py    # agreement of the forecasts with the observed effects
.venv/bin/python src/analysis/run_pipeline.py                       # clusters, profiles, factor analysis, figures, tables
.venv/bin/python src/analysis/profile_clustering.py --matrix src/review_stages/analysis_outputs/ecbss_leaf.csv
.venv/bin/python src/analysis/export_prompts.py                     # docs/prompts/ with the model settings
make paper                                                          # compiles paper/report/main.tex with tectonic
```

## Which script writes each figure and table

| Output (in `paper/assets/`) | Script | Run by `run_pipeline.py` |
| --- | --- | --- |
| Figure 1 (`fig1_taxonomy_tree`), Figure 2 (`fig2_emotion_landscape`), Figure 4 (`fig4_cluster_family_heatmap`) | `src/analysis/visualizations_v2.py` | yes |
| Figure 3 (`fig3_mapping_detail`) | `src/analysis/fig_mapping_detail.py` | yes |
| Figure 5 (`fig5_meta_benchmark`) | `src/analysis/visualizations_meta.py` | yes |
| `figSPRISMA_review_flow`, `figS1_*`, `figS2_*`, `figS4_*`, `figS5_*` | `src/analysis/visualizations_v2.py` | yes |
| `figS_meta_prisma`, `figS_meta_forest`, `figS_meta_evidence` | `src/analysis/visualizations_meta.py` | yes |
| `figS_readout_investigation` | `src/analysis/fig_readout_investigation.py` | no |
| `figS_batching_check` | `src/reliability/12_batching_check.py` (calls the models) | no |
| `figS_reliability` (test-retest and cross-provider agreement) | `src/analysis/fig_reliability_leaf.py` | no |
| `figS_multilevel_map` (the map at every level of both hierarchies) | `src/analysis/fig_multilevel_map.py` | no |
| `figS_decision_models` (structured decision models) | `src/decision_models/03_analysis.py` | no |
| `table_mixed_effects`, `table2_top_pairs`, `table3_regression`, `tableS5_*`, `tableS8_*`, `tableS10_*`, `tableS_test_retest` | `src/analysis/generate_tables.py` | yes |
| `tableM1_meta_family`; study inventory [`src/meta_analysis/data/benchmark_studies.csv`](../../src/meta_analysis/data/benchmark_studies.csv) | `src/meta_analysis/11_generate_tables.py` | yes |
