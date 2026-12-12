# Archived: matrix-cell ("forcibly operationalised") criterion comparison

Removed from the paper, the figures, the results summary and the slides on 12 December 2026, by decision of the first author. It is kept here so that the analysis stays complete and reproducible. Repository commit `3323edd` is the last version in which the paper reported it; `paper_main_3323edd.tex` is that manuscript.

## What it was

For each of the 312 independent effects of the meta-analytic benchmark, the study's emotion construct was mapped onto one of 35 emotion blocks and its outcome onto one of 11 bias families. The prediction was the mean ECBSS of the matrix cells that pair the lexicon terms of that block with that family. These predictions were compared with the pooled Hedges' g at four levels of resolution: the individual effect, emotion block x family, emotion cluster x family, and the bias-family marginal. The family-level fit also supplied the rubric-to-g conversion.

## Results at removal (instrument v2, commit 3323edd)

| Level | Units | Pearson r (permutation p) | Slope on criterion, per 1,000 points (p) |
| --- | --- | --- | --- |
| Individual effect | 312 | .09 (.132) | 0.19 (.196) |
| Emotion block x family | 103 | .01 (.941) | 0.12 (.458) |
| Emotion cluster x family | 41 | -.09 (.589) | 0.09 (.609) |
| Bias-family marginal | 11 | .44 (.167) | 0.60 (.077) |

- ICC(2,1) at the effect level, after calibration: .01.
- Family-level conversion: g = 0.245 + 0.602 x ECBSS/1000.
- Between and within families: between-family r = .48, within-family r = .00. 34% of the variance of the matrix predictions lay between families.
- Against the per-contrast forecast on the same effects: mean absolute error 0.428 against 0.388 (Wilcoxon p = .001).
- With instrument v1 the effect-level and family-level correlations were .10 and .50.

## Files

- `forced_track_results.json`: every matrix-cell quantity of Stage 10. It is written by `src/analysis/archived_track.py` from `10_calibration_results.json` on each pipeline run.
- `data/`: the criterion grids (`10_criterion_*.csv`) and the matrix converted to g with the family-level map (`10_ecbss_calibrated_d.csv`, `10_cluster_calibrated_d.csv`).
- `tables/`, `figures/`: Table M2 with the matrix column, the validity-by-resolution table, and the two figures with the matrix panels, as last reported.

Stage 10 (`src/meta_analysis/10_calibrate_ecbss.py`) still computes the comparison. No reported output uses it.
