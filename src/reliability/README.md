# Stage 19: Test-retest reliability of the elicitation protocol

Generation is stochastic even at temperature 0, so the complete elicitation is
administered twice and the agreement between administrations is quantified.

Scripts execute strictly in order. Outputs go to
`src/review_stages/19_reliability_test_retest/outputs/`.

| Script | Does |
|---|---|
| `01_run_scoring_replicate.py --run run1\|run2` | Executes one complete administration: 239 emotion V-A-C-U-S ratings, 11 bias-family sensitivity profiles, and 2,629 direct ECBSS scores. Prompts, schema, model and temperature are identical across administrations. |
| `02_promote_primary.py --run run1` | Promotes one administration to the canonical study dataset that the confirmatory pipeline reads (Stage 12 outputs and `analysis_outputs/`). |
| `_repair_run.py --run run1\|run2` | Re-elicits the small number of cells a run leaves empty after the retry ladder, with the identical prompt, schema, temperature and model. Not part of the sequential pipeline; run it only when a replicate reports failures. |
| `03_test_retest_metrics.py` | Agreement at instrument, sub-domain and conclusion level: Pearson/Spearman, ICC(2,1) and ICC(3,1), MAD, RMSE, tolerance bands, sign concordance, SEM, smallest detectable change, mixed-model coefficient stability, and adjusted Rand index for the emotion partition. |

`_lib.py` holds the shared prompts and the parallel execution driver.

Typical sequence for a full study run:

```bash
python3 src/reliability/01_run_scoring_replicate.py --run run1
python3 src/reliability/_repair_run.py --run run1          # only if that run reported failures
python3 src/reliability/02_promote_primary.py --run run1
python3 src/analysis/run_pipeline.py                      # statistics, figures, tables
python3 src/reliability/01_run_scoring_replicate.py --run run2
python3 src/reliability/_repair_run.py --run run2
python3 src/reliability/03_test_retest_metrics.py
```
