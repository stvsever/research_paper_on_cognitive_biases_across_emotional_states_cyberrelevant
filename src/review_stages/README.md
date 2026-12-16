# Numbered stages

Each folder holds the inputs and outputs of one stage of the study. The code that runs a stage lives in the `src/` package named in the table; its own README has the runbook. Folders with many files have a README of their own: [18](18_meta_analytic_calibration/README.md), [19](19_reliability_test_retest/README.md), [22](22_full_rescore/README.md), [23](23_leaf_rescore/README.md), [24](24_taxonomy_review_round3/README.md), [25](25_structured_decision_models/README.md) and [`analysis_outputs`](analysis_outputs/README.md).

| Stage | Folder | What it is |
| --- | --- | --- |
| 01 to 17 | `01_protocol` to `17_manuscript_preparation` | Stage scaffold of the `cbias` package (protocol, searches, screening, extraction, taxonomy, lexicon, calibration, scoring, freeze, manuscript). Empty placeholders except `12_emotion_dimension_calibration`, which holds the canonical V-A-C-U-S ratings of the 239 emotions |
| 18 | `18_meta_analytic_calibration` | Meta-analytic benchmark and per-contrast forecasts (`src/meta_analysis/`) |
| 19 | `19_reliability_test_retest` | Test-retest administrations and agreement metrics (`src/reliability/01` to `03` and `05`) |
| 20 | (not included) | Development panel on a subsample, superseded by Stage 22 |
| 21 | `21_taxonomy_review_round2` | Taxonomy review on open bibliographic databases (`src/taxonomy_review/`) |
| 22 | `22_full_rescore` | Family-level development rounds of the five models and their V-A-C-U-S ratings (the component scores of the paper are the five-model mean, `outputs/emotion_vacus_five_model_mean.csv`) (`src/reliability/06` to `08`) |
| 23 | `23_leaf_rescore` | The map of the paper: bias-level elicitation (239 emotions x 258 biases, five models), retest subsample, component retest, the five models' forecasts of the benchmark, the blinded mapping of its contrasts, the batching check and the analysis (`src/reliability/09` to `12`; matrices in `analysis/matrices/`; elicited on 15 and 16 Dec 2026 from the snapshots `deepseek-v4.1-flash-20260910`, `claude-haiku-5.5-20261007`, `gpt-6-luna-20260922`, `muse-ember-20261109` and `glm-5.3-flash-20260826`) |
| 24 | `24_taxonomy_review_round3` | Taxonomy review, round 3: bottom-up construction (`src/taxonomy_review/`, run with `--stage 24_taxonomy_review_round3`) |
| 25 | `25_structured_decision_models` | Supplementary comparison: the matrix, the retest subsample and the benchmark forecasts of five structured decision models (OpenRouter Decisions API), with the comparison against the language-model map (`src/decision_models/01` to `03`; Supplementary Methods S1, Supplementary Figure S2) |
| | `analysis_outputs` | Canonical datasets written by `src/analysis/run_pipeline.py`: the bias-level map (`ecbss_leaf.csv`), its family means, emotion clusters, profile groups, factor analysis and PCA. The statistics the manuscript reports come from `23_leaf_rescore/analysis/results.md` (map, components, reliability), `23_leaf_rescore/forecasts/reference_values.json` (agreement with the observed effects) and `18_meta_analytic_calibration/outputs/08_meta_results.json` (benchmark) |

## Where each part is run

The Stage 22 and Stage 23 runners read their settings from `src/reliability/settings/`, send every call through one pinned OpenRouter endpoint per model and task, and cache every answer, so a stopped run resumes without repeating finished calls. Their `plan` step checks the endpoints without calling a model.

- Family-level instrument with five models (Stage 22): `src/reliability/06_full_rescore.py`, then `07_promote_full_rescore.py` and `08_full_rescore_analysis.py`; sequence in [`src/reliability/README.md`](../../src/reliability/README.md).
- Bias-level instrument (Stage 23): `src/reliability/09_leaf_rescore.py`, `10_leaf_analysis.py` and `11_leaf_criterion_validity.py`; runbook in [`src/review_stages/23_leaf_rescore/README.md`](../../src/review_stages/23_leaf_rescore/README.md).
- Structured decision models (Stage 25): `src/decision_models/01_score_matrix.py --run` (and `--retest`, then `--assemble`), `02_benchmark_forecasts.py`, then `03_analysis.py` (no calls; writes the comparison and its figure).
- Meta-analytic benchmark (Stage 18): eleven scripts run in order; runbook in [`src/meta_analysis/README.md`](../../src/meta_analysis/README.md).
- Taxonomy review: [`src/taxonomy_review/README.md`](../../src/taxonomy_review/README.md).

Offline checks of the elicitation engine and the bias-level analysis:

```bash
.venv/bin/python src/reliability/tests/test_rescore_offline.py
.venv/bin/python src/reliability/tests/test_criterion_validity_offline.py
```

## Bias-level elicitation (calls the models; already run, results included)

```bash
.venv/bin/python src/reliability/09_leaf_rescore.py plan                      # live cost plan, no call
.venv/bin/python src/reliability/09_leaf_rescore.py run --max-usd 17.4         # matrix, retest subsample, component retest
.venv/bin/python src/reliability/06_full_rescore.py run --max-usd 3 --out-dir src/review_stages/23_leaf_rescore/forecasts \
    --contrasts src/review_stages/18_meta_analytic_calibration/outputs/07_effects_harmonised.csv --regimes deliberative:1 --parts forecasts
.venv/bin/python src/reliability/11_leaf_criterion_validity.py map --max-usd 2.6   # blinded mapping of the contrasts onto the biases
```
