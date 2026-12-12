# Stage 20: cross-provider panel (development phase, exploratory)

Specified on 12 Dec 2026, before any panel output was generated. Committed before the run.

Question. Do the elicited instrument and the per-contrast forecast depend on the provider of the
primary model (DeepSeek V4 Flash, 0731 snapshot)?

Panel. The five models of the authors' LLM-assisted scoping review (`config/model_panel.yaml`):
DeepSeek V4.1 Flash (successor of the primary), Claude Haiku 5.5, GPT-6 Luna, Muse Ember and
GLM-5.3 Flash. One pinned provider per model, no data collection, a price ceiling per request.
Reasoning is off where the model allows it; Muse Ember and GLM-5.3 Flash run at low effort because
reasoning cannot be disabled. Claude Haiku 5.5 and GPT-6 Luna accept no temperature parameter and
run at their default sampling. Hard budget: USD 6 for the whole stage.

Part A, instrument. A stratified subsample of 30 emotions (5 per k-means emotion cluster, seed
20261212) is rescored by every panel model with the frozen prompts: V-A-C-U-S ratings (30 calls) and
ECBSS for all 11 families (330 calls). Metrics on
the 330 cells, primary run (`run1`) as reference:
- ICC(2,1) and ICC(2,k) across the six raters (primary plus five panel models), Krippendorff's
  alpha (interval), pairwise Pearson r, sign agreement, mean offset of each model;
- agreement of every model with the primary and, as a ceiling, of the primary with its own second
  administration (`run2`) on the same cells;
- conclusion level: the component regression of ECBSS on each model's own V-A-C-U-S ratings
  (OLS with family fixed effects on the subsample), reported as standardised coefficients; sign
  agreement and rank correlation of the five coefficients across models.

Part B, forecast. Every panel model forecasts the 316 extracted contrasts once in the deliberative
regime with the frozen prompt (`src/meta_analysis/09_elicit_resolution_preserved.py`). Metrics
against the observed Hedges' g, on the 312 independent effects, exactly as for the primary track:
Pearson r, Spearman rho, MAE, calibration slope; and for the pre-specified panel ensemble, the
unweighted mean of the six forecasts (primary composite plus five panel models). The ensemble is
fixed in advance; no weighting, model selection or exclusion is chosen after seeing the results.
A model with more than 10% failed calls is reported and kept out of the ensemble.

Status. Exploratory, development phase: the 312 effects were already seen when the primary track was
built, so none of this is a confirmatory test. It informs the choice of models for Phase 2.

## Amendment, 12 Dec 2026 (before any panel call; blind)

The primary instrument moved to v2 (probability-weighted, order-counterbalanced scoring; see
`src/cbias/scoring/probability_weighted.py`) because v1 heaped on multiples of 50. Probability
weighting needs token log-probabilities from a reasoning-free answer, which Claude Haiku 5.5 (no
logprobs), Muse Ember and GLM-5.3 Flash (reasoning cannot be disabled) do not provide. Part A is
therefore run in the stated-integer form for every rater, with the v2 prompt text (single-point
resolution instruction), and the primary model is added to the panel in that same form
(`v4flash`, pinned to DeepInfra fp8), so that six raters share one response format. Agreement of
each stated-form rater with the v2 probability-weighted primary is reported alongside. Overall cap
for all paid calls of this revision: USD 8.
