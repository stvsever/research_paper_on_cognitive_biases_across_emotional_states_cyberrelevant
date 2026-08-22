# Extraction table change log

Second-pass audit of `extractions_curated.tsv` (2026-08-22), performed before the
resolution-preserved forecasts were re-elicited.

## New codebook field

`bias_pole` states, for every contrast, which direction on the outcome measure
counts as bias-consistent responding (the direction that `outcome_direction = +1`
and positive Hedges' *g* refer to). For constructs that already name a bias it is
"greater <construct>"; for outcome-phrased constructs it was written from the
family's theoretical bias direction and the study's own operationalisation. The
field exists so that the forecaster and the coder share one sign convention: a
forecast can no longer be scored wrong purely because the coder's pole was
implicit.

## Corrections

| Row (record) | Change | Reason |
|---|---|---|
| Ellis 2018 (R9CF30D5A0) | `bias_construct` "willingness to use risky treatment" rewritten as "willingness to take a preventive medication that carries side-effect risk" | the original label inverted the study's framing; fear increased willingness to take the risk-reducing medication (beta = 0.14), which is the fear-congruent pole the coder had scored as +1 |
| Williams 2024 (R10FA1D451) | `outcome_direction` recoded from -1 to +1 | affective appraisals produced fewer "do not know" responses; affect-driven certainty is the bias-consistent pole under the affect heuristic, so the original -1 scored the finding against its own convention |
| Gross 2017 (hindsight bias under dysphoria) | row removed, record added to `extraction_rejected.txt` | the group difference was non-significant and the sign had been set to the hypothesised direction, which violates the stated inclusion rule (non-significant estimates are retained only when the reported contrast has an unambiguous direction) |

All other rows are unchanged. The benchmark therefore holds 317 coded contrasts
from 302 studies.
