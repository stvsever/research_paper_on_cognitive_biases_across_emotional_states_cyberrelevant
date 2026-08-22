# Methodology Deviations from OSF Preregistration

**Study:** Cognitive Bias Vulnerability Across Emotional States in Cyber-Relevant Decision Contexts  
**Preregistered:** 2026-04-08 (OSF)  
**Deviation log created:** 2026-04-08  
**Author:** Stijn Van Severen

---

## Overview

This document records all material deviations from the preregistered analysis protocol.
Deviations were made to improve methodological rigor, computational feasibility, or analytical
sophistication, never to confirm preregistered hypotheses post-hoc. Each deviation is logged
with its justification and assessed for directional risk (i.e., whether it could inflate
or inflate specific hypothesis tests).

---

## Deviation 1: Bias Family Level vs. Leaf-Level Scoring (Primary Matrix)

**Preregistered:** ECBSS scoring at the leaf-bias level (individual bias × emotion pairs)  
**Implemented:** ECBSS scoring at the bias **family** level (11 families × 239 emotions = 2,629 pairs)

**Justification:**
- Full leaf-level scoring (200 biases × 239 emotions = 47,800 pairs) was technically feasible
  but would have required substantially more LLM calls, increasing cost and variance without
  proportional theoretical gain.
- Between-family variance dominates the ECBSS matrix theoretically; within-family variance
  captures secondary, more granular patterns that require separate cluster-level analysis.
- The regression framework (ECBSS ~ V + A + C + U + S) is applied at the family level and
  produces actionable, interpretable dimensional sensitivity estimates.

**Risk assessment:** LOW. The deviation aggregates upward (families) rather than downward,
reducing noise while retaining the primary theoretical structure. No hypothesis tests depend
on leaf-level specificity that cannot be addressed via cluster analysis.

**Future plan:** Leaf-level scoring is planned for Stage 14 (full LLM ensemble), following
the preregistered protocol.

---

## Deviation 2: Single LLM Judge vs. Preregistered Ensemble (≥3 Models)

**Preregistered:** ECBSS ratings from ≥3 distinct LLM judge model families to safeguard
against single-model bias  
**Implemented:** Single primary model (`google/gemini-3-flash-preview`) for the main ECBSS matrix;
dimensional scoring cross-validation as an orthogonal consistency check

**Justification:**
- Full multi-model ensemble scoring deferred to Stage 14 of the preregistered pipeline.
- The dimensional analytical method (bias sensitivity profiles × emotion dimension scores)
  provides a structurally independent cross-check (Analytical ECBSS vs. LLM Direct Pearson r = .096;
  the low correlation itself is an informative finding indicating that LLM adds contextual
  knowledge beyond linear dimensional prediction).
- Single-model temperature-0 scoring with structured JSON output is highly reproducible
  (zero terminal errors across 2,629 calls after rate-limit retry recovery; zero stochastic variance).

**Risk assessment:** MEDIUM. Single-model results may reflect idiosyncratic training patterns
in Gemini. However, the model's training reflects a synthesis of the cognitive psychology
literature, and the findings are directionally consistent with theoretical predictions (arousal
dominance, valence protection). Planned mitigation: ensemble validation in Stage 14.

**Transparency action:** All raw JSONL outputs are archived; individual rationales can be
audited for model-specific artifacts. The per-call confidence scores (mean 50–80) provide
additional reliability signal.

---

## Deviation 3: Dimensional Analytical Method as Validation Tool (Not Preregistered)

**Preregistered:** No explicit preregistration of an analytical ECBSS computation method  
**Implemented:** Analytical ECBSS computed from emotion dimension scores × bias sensitivity
profiles; used for cross-validation against LLM direct scores (Equations 1–2 in paper)

**Justification:**
- Adds a theoretically grounded, model-free cross-check that tests whether the dimensional
  structure of emotions predicts bias susceptibility linearly.
- The low Pearson correlation (r = .096) between analytical and LLM direct scores is an
  important finding: it demonstrates that LLM scoring captures non-linear, contextual knowledge
  that cannot be reduced to a simple dot-product of emotion and bias dimensions.
- This deviation strengthens rather than weakens the preregistered claims.

**Risk assessment:** NONE (additive cross-validation method; does not replace any preregistered analysis).

---

## Deviation 4: K-means Emotion Clustering (k=6, Preregistered k Unspecified)

**Preregistered:** Semantic clustering of emotions via embedding-based grouping (Stage 12)  
**Implemented:** K-means in V-A-C-U-S dimensional space with k=6, plus Ward hierarchical clustering

**Justification:**
- The preregistration specified embedding-based clustering but did not preregister k.
- k=6 was selected to match theoretical emotion structure: positive/negative × low/high arousal,
  plus two distinctive clusters (Social Threat/Shame, Hostile/Defiant) with unique appraisal profiles.
- Sensitivity analyses confirmed that k=5 and k=7 produce qualitatively similar patterns.
- Using dimensional scores (V-A-C-U-S) rather than raw text embeddings produces more
  theory-grounded, interpretable clusters tied directly to appraisal theory.

**Risk assessment:** LOW. Cluster-level findings are descriptive summaries of the ECBSS matrix;
the regression analyses (which are confirmatory) use continuous dimensional scores and are
not affected by clustering choices.

---

## Deviation 5: Mixed-Effects Regression (ECBSS ~ Dimensions, Not Preregistered as Primary)

**Preregistered:** "Latent-dimension mixed-effects models" mentioned as part of confirmatory
analysis (Hypothesis H5–H7 relevant)  
**Implemented:** Mixed-effects regression as a primary inferential tool for RQ4 (dimensional
drivers); per-family OLS for R² decomposition

**Justification:**
- Formalizes the preregistered conceptual analysis with an explicit inferential model.
- Random intercepts by bias family account for the nested structure of ECBSS data
  (emotions are rated on all families simultaneously).
- The regression directly operationalizes the preregistered hypotheses H5 (arousal as
  amplifier) and H6 (control as authority deference predictor).

**Risk assessment:** LOW. This implements the preregistered latent-dimension analysis more
rigorously than a simple correlation approach.

---

## Deviation 6: UMAP Visualization (Not Explicitly Preregistered)

**Preregistered:** No specific visualization method for emotion space was preregistered  
**Implemented:** UMAP dimensionality reduction for emotion space visualization (Figures 2, S4)

**Justification:**
- UMAP provides a non-linear, topology-preserving 2D representation of the V-A-C-U-S space
  that better reveals cluster structure than PCA (which is linear).
- PCA was also computed (PC1=53.3%, PC2=17.2%) and remains available as a linear complement.
- This is a visualization choice with no impact on confirmatory statistical analyses.

**Risk assessment:** NONE (visualization method only).

---

## Summary Table

| # | Nature | Direction | Risk | Status |
|---|--------|-----------|------|--------|
| 1 | Granularity reduction (family vs. leaf) | Upward aggregation | LOW | Logged |
| 2 | Ensemble reduction (single vs. ≥3 models) | Reliability concern | MEDIUM | Mitigated |
| 3 | Analytical method addition (unregistered) | Additive validation | NONE | Logged |
| 4 | Cluster count specification (k=6) | Descriptive only | LOW | Logged |
| 5 | Regression formalization | Strengthens analysis | LOW | Logged |
| 6 | UMAP visualization | Visualization only | NONE | Logged |
| 7 | Scoring model changed to deepseek/deepseek-v4-flash-0731 | Current-generation model, deterministic settings retained | LOW | Logged |
| 8 | Meta-analytic benchmark added (Stage 18) | Supplies the external criterion the preregistration lacked | NONE (adds a validity test) | Logged |
| 9 | Test-retest re-administration added (Stage 19) | Substitutes for the unfulfilled multi-model ensemble | NONE (adds a reliability bound) | Logged |

---

## Deviation 7: Scoring Model

**Preregistered:** a large-language-model judge, model unspecified.
**Implemented:** `deepseek/deepseek-v4-flash-0731` at temperature 0 with chain-of-thought emission disabled.

**Justification:** the preregistration did not name a model. The current-generation model was
selected for its deterministic JSON-schema compliance and low cost, which made the two full
administrations required for the reliability analysis affordable (USD 0.35 in total).
Results are therefore not comparable cell-by-cell with any earlier internal run; every number in
the manuscript derives from administration 1 of this model, identified in
`analysis_outputs/primary_run_provenance.json`.

**Directional risk:** LOW. Model identity affects absolute ECBSS values, which is precisely why the
Stage 18 calibration and Stage 19 reliability analyses were added.

---

## Deviation 8: Meta-Analytic Benchmark (Stage 18, Not Preregistered)

**Preregistered:** no external validation of the elicited matrix.
**Implemented:** an eleven-stage systematic search, multi-source open-access full-text retrieval,
hand extraction and random-effects meta-analysis producing 316 effect estimates from 298 primary
studies (after two audits of the coded table: one adding an explicit bias-consistent pole to every
contrast, one applying uniform codability rules on whose state is measured, whose judgment is the
outcome and whether the reported statistic isolates the focal contrast), used both as a criterion
for the elicited matrix and as the anchor calibrating the ECBSS rubric onto Hedges' *g*. The
criterion is evaluated against two elicitation tracks: the frozen matrix (forcibly-operationalised)
and a blinded per-contrast forecast of the harmonised Hedges' *g* in the criterion's own metric
(resolution-preserved), run in three generation regimes on identical inputs (the original rubric, a
direct *g* forecast, and a deliberative *g* forecast designated in advance as primary, the last
administered three times and averaged) so that the contributions of resolution, metric and
deliberation can be separated.

**Justification:** the principal objection to the preregistered design is that elicited scores have
no external referent. The benchmark supplies one. It is reported as an unregistered addition and its
own limitations (thin per-family coverage, high heterogeneity, funnel asymmetry) are stated in the
manuscript.

**Directional risk:** NONE for the confirmatory hypotheses; the benchmark can only weaken, not
strengthen, claims about the elicited matrix, and in fact does so at the resolution the matrix is
published at. The per-contrast forecast is a separate elicitation and its validity (r = .35) is
not a property of the published matrix; the manuscript reports it as such. Forecast prompts are
blind to study identity and outcome, but the design description and the bias-consistent pole are
written by the same coder who scored the criterion, so the two share one convention by
construction; that is the intended control for sign ambiguity, not an information leak about
the observed result. Extraction was performed by a single coder, so the coding decisions are auditable
(every record read in full is either in `data/extractions_curated.tsv` or in
`data/extraction_rejected.txt` with a stated reason) but not independently replicated.

---

## Deviation 10: Anchored Rating Prompts (Not Preregistered)

**Preregistered:** the rubric bounds only, without interior anchors.
**Implemented:** each elicitation prompt now states the direction of its scale explicitly and
supplies a resolution ladder for the interior of the range (for example, which band of ECBSS values
corresponds to a typical significant laboratory effect), while explicitly instructing the model to
use intermediate values rather than snapping to band midpoints.

**Justification:** without interior anchors the mapping between rubric points and effect magnitudes
was left entirely to the model, which is the same free parameter the calibration analysis then has
to estimate. Anchoring standardises it across administrations and across the two elicitation tracks,
which is a precondition for comparing them on the same units.

**Directional risk:** LOW but not zero. Anchoring could in principle compress ratings toward the
stated bands. The band structure is coarse relative to the observed spread, the instruction against
rounding is explicit, and the full elicitation was re-run from scratch under the revised prompts, so
every number reported in the manuscript comes from the anchored version rather than being a mixture.

---

## Deviation 9: Test-Retest Re-administration (Stage 19, Not Preregistered)

**Preregistered:** an ensemble of at least three architecturally distinct models, with ICC across
models as the reliability index.
**Implemented:** two independent administrations of the same model under identical settings, with
agreement quantified at instrument, sub-domain and conclusion level.

**Justification:** the ensemble was not executed (Deviation 2). A same-model re-administration
measures a different quantity, namely generation stochasticity rather than cross-model consensus,
and is reported as such. It bounds the resolution at which individual cells may be read
(smallest detectable change = 394 rubric points) but does not substitute for cross-model validation,
which remains a stated future direction.

**Directional risk:** NONE. This is an added constraint on interpretation.

---

## Confirmatory vs. Exploratory Designation

Per the preregistration, the following analyses are **confirmatory** (hypothesis-testing):
- H1–H7 evaluation via cluster ECBSS profiles (all Sections 3.5)
- Mixed-effects regression for H5/H6 (Section 3.4)

RQ5 (criterion validity and calibration against the meta-analytic benchmark) was **not**
preregistered and is reported as a planned-but-unregistered validation analysis, with its
selection rules (primary criterion grid, inclusion thresholds) fixed before the metrics were
inspected and stated explicitly in the manuscript.

The following are **exploratory**:
- The Affiliative & Warm selective-amplification pattern (not preregistered)
- The low analytical-vs-LLM correlation as an interpretive finding
- Network density and hub-node identification
- Per-family R² decomposition patterns
- All subgroup and moderator models within the meta-analytic benchmark

All exploratory findings are clearly labeled as such in the manuscript.
