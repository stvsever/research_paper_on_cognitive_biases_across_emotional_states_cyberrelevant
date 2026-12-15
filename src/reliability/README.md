# Elicitation runners and reliability (Stages 19, 22 and 23)

The scripts that elicit the language-model judgments of the study and measure their reliability.
Scripts are numbered in the order they were introduced; within a stage they run in order. Outputs go
to the stage folder named in each section under `src/review_stages/`.

| Folder or file | Contents |
| --- | --- |
| `settings/full_rescore.yaml` | Settings of Stage 22: models, pinned endpoints, readout, samples per cell, temperature, reasoning, forecast regimes |
| `settings/leaf_rescore.yaml` | Settings of Stage 23: taxonomy file, batching, retest subsample, models, criterion-validity mapping and analysis |
| `_lib.py` | Shared prompts and the parallel execution driver of the family-level instrument |
| `_rescore_engine.py` | Shared engine of Stages 22 and 23: pinned calls, retry ladder, per-item cache and resume, live endpoint look-up |
| `tests/` | Offline checks of the engine, Stage 23 and the criterion-validity analysis (no request leaves the machine) |

The model settings of every instrument are also listed, generated from `settings/`, in
[`docs/prompts/README.md`](../../docs/prompts/README.md#model-settings).

## Stage 19: test-retest reliability

Outputs: `src/review_stages/19_reliability_test_retest/outputs/`.

| Script | Does |
|---|---|
| `01_run_scoring_replicate.py --run run1\|run2` | Executes one complete administration: 239 emotion V-A-C-U-S ratings, 11 bias-family sensitivity profiles, and 2,629 direct ECBSS scores. Prompts, schema, model and temperature are identical across administrations. |
| `02_promote_primary.py --run run1` | Promotes one administration to the canonical study dataset that the confirmatory pipeline reads (Stage 12 outputs and `analysis_outputs/`). |
| `_repair_run.py --run run1\|run2` | Re-elicits the small number of cells a run leaves empty after the retry ladder, with the identical prompt, schema, temperature and model. Not part of the sequential pipeline; run it only when a replicate reports failures. |
| `03_test_retest_metrics.py` | Agreement at instrument, sub-domain and conclusion level: Pearson/Spearman, ICC(2,1) and ICC(3,1), MAD, RMSE, tolerance bands, sign concordance, SEM, smallest detectable change, mixed-model coefficient stability, and adjusted Rand index for the emotion partition. `RETEST_RUNS=<a1>,<a2>` selects the two administrations. |
| `05_run_probability_weighted.py --run <name>` | One administration of the unchanged instrument with the probability-weighted readout (stated sign times the probability-weighted magnitude of the value token). |

## Stage 22: full rescoring with five models

Settings: `settings/full_rescore.yaml`. Design and outputs: [`src/review_stages/22_full_rescore/`](../review_stages/22_full_rescore/README.md).

| Script | Does |
|---|---|
| `06_full_rescore.py plan\|smoke\|run\|assemble` | Checks the pinned endpoints (`plan`, no model call), runs a few real calls per model and task (`smoke`), elicits the complete family-level instrument with every model (`run`, resumable), and rebuilds the outputs from the caches (`assemble`). |
| `07_promote_full_rescore.py` | Promotes administration 1 of DeepSeek V4.1 Flash to the canonical study dataset and its forecasts to the Stage 18 file names. No network calls. |
| `08_full_rescore_analysis.py` | Cross-model agreement, conclusion-level replication per model, forecast validity per model and for the five-model ensemble, forecast retest, and the readout-against-sampling check. No network calls. |

## Stage 23: bias-level (leaf) elicitation

Settings: `settings/leaf_rescore.yaml`. Design and outputs: [`src/review_stages/23_leaf_rescore/`](../review_stages/23_leaf_rescore/README.md).

| Script | Does |
|---|---|
| `09_leaf_rescore.py plan\|balance\|smoke\|run\|assemble` | Every emotion against every leaf bias of the taxonomy by five models in randomised batches, with a retest subsample, a component retest and leaf sensitivity weights. `plan` reads live endpoint data and makes no model call; `assemble` rebuilds the outputs from the caches. |
| `10_leaf_analysis.py` | Analysis of the leaf-level matrices: per model and five-model mean, test-retest, agreement across models, analytical prediction, mixed models. No network calls. |
| `11_leaf_criterion_validity.py map\|freeze\|analyse\|synthetic` | Blinded mapping of every benchmark contrast onto emotion terms and leaf biases (two coders), the frozen mapping, and the multilevel meta-regression of the observed effects on the leaf-level prediction. |
| `12_batching_check.py` | Whether a bias receives the same score when rated in a batch, in another order, alone, or in small batches (Supplementary Figure, batching check). |

Offline checks, to run after any change to the engine, Stage 23 or the settings:

```bash
.venv/bin/python src/reliability/tests/test_rescore_offline.py
.venv/bin/python src/reliability/tests/test_criterion_validity_offline.py
```

## Typical sequence of the family-level study

```bash
python3 src/reliability/06_full_rescore.py plan
python3 src/reliability/06_full_rescore.py run <options>       # options: --help
python3 src/reliability/07_promote_full_rescore.py
python3 src/analysis/run_pipeline.py --force                  # statistics, figures, tables
RETEST_RUNS=<a1>,<a2> python3 src/reliability/03_test_retest_metrics.py
python3 src/meta_analysis/10_calibrate_ecbss.py && python3 src/meta_analysis/11_generate_tables.py
python3 src/reliability/08_full_rescore_analysis.py
```
