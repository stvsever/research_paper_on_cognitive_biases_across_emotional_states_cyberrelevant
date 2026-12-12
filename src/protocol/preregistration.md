# Cognitive Bias Vulnerability Across Emotional States in Cyber-Relevant Decision Contexts

## Elicited Emotion-by-Bias Estimates, a Meta-Analytic Criterion, and a Prospective Test of Their Validity

**Study protocol, working draft v0.3.0 (not registered), 12 December 2026**

Stijn Van Severen<sup>1</sup>, Salvatore Lo Bue<sup>2</sup>

<sup>1</sup> Ghent University, Ghent, Belgium<br>
<sup>2</sup> Royal Military Academy, Brussels, Belgium

Corresponding author: stijn.vanseveren@ugent.be

---

## 0. Administrative information

| Field | Entry |
|-------|-------|
| Status | Working draft v0.3.0, not registered. Phase 1 (development) has been run and its results have been inspected; it is disclosed in full in Section 9. Phase 2 (confirmatory) has not started. |
| Registration target | OSF Registries, as a registration of the associated OSF project (https://osf.io/46tnm), with this file frozen at a named repository commit. Registration precedes every Phase 2 step that generates or inspects data. |
| Study type | Computational elicitation study, with a systematic search and meta-analysis of published human experiments as the criterion. No new human participants and no personal data. |
| Data status | Phase 1 complete (April to August 2026). Phase 2 not started: no report made public after registration has been searched, coded or forecast, and no additional model has been queried. |
| Repository | https://github.com/stvsever/research_paper_on_cognitive_biases_across_emotional_states_cyberrelevant (MIT licence) |
| Funding and competing interests | No dedicated funding. The authors declare no competing interests. |

**Changes after registration.** This file is the source of record. Any departure made after registration is entered in [`methodological_deviations.md`](methodological_deviations.md) in the commit that makes it, with the date, the reason, and whether it was decided before or after the affected result was inspected. Analyses downstream of a change decided after inspection are reported as exploratory.

---

## 1. Summary

Transient emotional states change which judgment shortcuts people rely on, and social engineering deliberately manufactures such states (Lerner et al., 2015; Vishwanath et al., 2011; Workman, 2008). No resource maps the full space of emotional states onto the full space of cognitive biases that matter for security decisions, and the empirical literature has examined only a small part of that space. This study builds such a map by structured elicitation from a large language model, and its central question is how far that map can be trusted.

Phase 1 is complete. A frozen taxonomy of 200 cyber-relevant cognitive biases in 11 families was crossed with a lexicon of 239 emotional states to yield 2,629 Emotion-Conditioned Bias Shift Scores (ECBSS), each a signed rating of how an emotional state shifts susceptibility to a bias family relative to a neutral state. An independent criterion was assembled from 316 hand-coded contrasts in 298 human studies, combined into 312 independent effects. Against that criterion, the matrix showed no association that reached significance at any level of resolution: *r* = .50 across the 11 bias-family means (permutation *p* = .12), *r* = .10 across the 312 independent effects (permutation *p* = .070), and *r* = .01 within families. Blind forecasts of each coded contrast's Hedges' *g* by the same model, by contrast, tracked the observed effects (*r* = .42). Because Phase 1 was designed, coded and analysed iteratively with its results in view, every Phase 1 estimate is exploratory.

Phase 2 is the confirmatory part of this protocol. Its main test addresses the strongest alternative explanation of the forecast result, namely that the model recalls published findings rather than infers them. The frozen instruments forecast effects from reports first made public after registration, two coders code those reports before any forecast is generated, and the forecasts stay sealed until the benchmark closes. A second test asks whether the affective structure of the elicited map replicates in other model families.

---

## 2. Background and rationale

### 2.1 Emotion as a moderator of cyber-relevant judgment

Dual-process accounts attribute cognitive biases to heuristic processing, which gains ground under time pressure, cognitive load and physiological activation (Evans, 2008; Tversky & Kahneman, 1974). Research on appraisal tendencies adds that the specific emotion matters beyond its valence. Fear and anger are both unpleasant, yet fear raises and anger lowers estimates of risk (Lerner & Keltner, 2000, 2001), and affective reactions can substitute for deliberate evaluation altogether (Forgas, 1995; Loewenstein et al., 2001; Slovic et al., 2007). Security behaviour shows the same dependence: urgency cues reduce the elaboration of phishing messages, and affect shapes the perception of cyber risk (van Schaik et al., 2020; Vishwanath et al., 2011; Workman, 2008). The evidence remains fragmented across paradigms, however, and emotion is rarely measured with the differentiation that appraisal theory implies (Alsharida et al., 2023; Renaud et al., 2021).

This study therefore describes each emotional state both by its label and by five affective components, abbreviated V-A-C-U-S: valence and arousal (Russell, 1980), appraisals of control and uncertainty (Smith & Ellsworth, 1985), and social orientation. The components beyond valence and arousal are included because two dimensions do not suffice to separate emotional states (Fontaine et al., 2007; Scherer, 2005).

### 2.2 Elicitation as an instrument that must be validated

Language models produce structured judgments at a scale that no survey can reach (Argyle et al., 2023; Zheng et al., 2023). Using those judgments as evidence about human psychology is contested, because they reflect training data rather than sampled behaviour, depend on prompt wording, and can misrepresent the populations they are taken to stand for (Abdurahman et al., 2024; Bisbee et al., 2024; Dillion et al., 2023; Harding et al., 2024; Schröder et al., 2025; Wang et al., 2025). The defensible position is to treat an elicited quantity as a measurement whose validity against an external criterion is an empirical question (Hullman et al., 2026).

Two developments make that question answerable here. Forecasts of study outcomes can be scored against what the studies actually report (DellaVigna et al., 2019), and language models have forecast the results of social-science and neuroscience experiments with considerable accuracy (Ashokkumar et al., 2026; Luo et al., 2025). The same work raises the standard objection to any such forecast: a model trained on the literature may retrieve a published result instead of inferring it (Sainz et al., 2023). Phase 2 is built to rule that explanation in or out.

### 2.3 Definitions

**Emotion-Conditioned Bias Shift Score (ECBSS).** A signed integer from −1000 to +1000 (the rubric) expressing how being in an emotional state changes the likelihood of bias-consistent responding in one bias family, relative to the same person in an affectively neutral state, in a cyber-relevant decision. Positive values denote amplification and negative values attenuation.

**Emotion block.** One of 35 coding categories for emotion constructs as they appear in the empirical literature (for example, fear and anxiety, calm and relaxation, or unspecified negative affect), each linked to a fixed set of terms in the frozen lexicon. Blocks are distinct from the 25 emotion-construct groups of the search (Section 6.2) and from the six emotion clusters obtained by *k*-means (Section 7.1).

**Bias-consistent pole.** For an empirical contrast, the direction on the outcome measure that counts as bias-consistent responding (for example, steeper delay discounting). Coder and forecaster share this sign convention, so that a positive effect always denotes amplification.

**Independent effect.** One harmonised effect per study, bias family and emotion block, obtained by combining the dependent contrasts within that combination (Borenstein et al., 2009). All analyses treat independent effects as independent units.

**Resolution-preserved forecast (F).** A blind forecast, by the elicitation model, of the Hedges' *g* that a coded contrast reported, given the design as the authors ran it and nothing about the result (Section 5.5).

**Forcibly operationalised prediction (M).** For an independent effect, the unweighted mean ECBSS over the matrix cells that pair each lexicon term of its emotion block with its bias family, converted to *g* with the frozen calibration equation of Section 7.4. The study's own constructs are thereby forced onto the coarser categories of the matrix. F and M are the two elicitation tracks compared throughout this protocol.

---

## 3. Research questions and hypotheses

### 3.1 Research questions

- **RQ1.** Do emotional states systematically shift susceptibility to cyber-relevant cognitive biases?
- **RQ2.** Which affective components (valence, arousal, control, uncertainty, social orientation) predict amplification or attenuation?
- **RQ3.** Do clusters of emotional states produce qualitatively different vulnerability profiles across bias families?
- **RQ4.** Does the five-component account explain more variance than a valence-only account?
- **RQ5.** How closely do elicited estimates recover effect sizes observed in human experiments, at which level of resolution, and which standardised magnitudes (Hedges' *g*) correspond to points on the ECBSS rubric?
- **RQ6.** Does the affective structure of the elicited map replicate across model families?

Phase 1 addressed RQ1 to RQ5, and all of its answers are exploratory (Section 9). Phase 2 tests the validity part of RQ5 through H1 to H3, and RQ6 through H4, with confirmatory status.

### 3.2 Confirmatory hypotheses (Phase 2)

Each hypothesis states a prediction derived from Phase 1 and is tested on data that did not exist, or had not been inspected, when the prediction was fixed.

**H1. Prospective criterion validity.** Across independent effects from reports first made public after registration, the resolution-preserved forecast F correlates positively with the observed Hedges' *g*. In Phase 1 the correlation was *r* = .42. The expected value is lower, about *r* = .30, because Phase 1 was developed iteratively and may include recall.

**H2. Accuracy against uninformed baselines.** On the same effects, F has a lower absolute error than both a constant predictor and a family predictor, each fixed from Phase 1 (Section 8.3). Applied to the 312 Phase 1 effects, these baselines gave mean absolute errors of 0.427 and 0.417, against 0.388 for the forecast (*d*<sub>z</sub> = 0.13 and 0.10, in sample).

**H3. Resolution.** On the same effects, F has a lower absolute error than the calibrated forcibly operationalised prediction M. With M computed through the frozen calibration equation, the Phase 1 errors were 0.388 and 0.435 (*d*<sub>z</sub> = 0.17), in sample, because the equation was fitted to the same benchmark.

**H4. Structure across model families.** Two additional model families each re-administer the frozen V-A-C-U-S and ECBSS instruments. In both, a mixed model with crossed random intercepts for bias family and emotional state (Section 8.4) yields a positive arousal coefficient and a negative control coefficient. In the primary Phase 1 administration these were the strongest amplifier (β = +288.7) and the strongest attenuator (β = −206.1).

### 3.3 Exploratory analyses

Phase 2 also reports the exploratory analyses specified in Section 8.8:

- criterion validity at each level of the resolution hierarchy (Section 7.3), on the prospective effects and on the combined benchmark;
- a design-only baseline;
- whether validity differs between contrasts the model can and cannot identify;
- the coverage of the forecast's 80% prediction intervals, raw and rescaled;
- forecasts by the two additional model families;
- the reliability of the Phase 1 coding.

---

## 4. Design overview

| Phase | Block | Content | Status |
|-------|-------|---------|--------|
| 1 | Taxonomy and lexicon | Review, concept consolidation, taxonomy, emotion lexicon | Complete, frozen |
| 1 | Elicitation | V-A-C-U-S ratings and the ECBSS matrix | Complete (primary administration) |
| 1 | Analysis of the map | RQ1 to RQ4 | Complete, exploratory |
| 1 | Meta-analytic criterion | Search, screening, full text, coding, harmonisation, pooling | Complete, frozen as the Phase 1 benchmark |
| 1 | Validity and calibration | Forecasts, the two tracks, calibration | Complete, exploratory |
| 1 | Reliability | Second administration and agreement | Complete |
| 2 | Prospective benchmark | The frozen procedures of Section 6, applied to reports made public after registration | Not started |
| 2 | Forecasts and tests | The frozen instruments of Sections 5.5 and 7; H1 to H3 | Not started |
| 2 | Cross-model replication | The frozen instruments of Sections 5.2 and 5.3 in two model families; H4 | Not started |

Every procedure is a script in the repository. The meta-analytic and reliability stages are numbered scripts that write to `src/review_stages/18_meta_analytic_calibration/outputs/` and `src/review_stages/19_reliability_test_retest/outputs/`, and the analysis of the elicited map (Section 7.1), including the frozen ECBSS matrix, writes to `src/review_stages/analysis_outputs/`. The instruments and procedures of Sections 5 to 7 are frozen as implemented at registration, and Section 8 states how Phase 2 uses and, where Phase 1 was deficient, replaces them.

---

## 5. Instruments

### 5.1 Bias taxonomy

A three-level, mechanism-based taxonomy was built in two steps. A scaffold of families, clusters and leaf biases was generated with GPT-5.4 (OpenAI, 2026) and then curated through a review reported in the PRISMA format (Page et al., 2021). According to the review record, which is not archived in the repository, database searches (PsycINFO, Web of Science, ACM Digital Library and IEEE Xplore) returned 716 records and citation tracing a further 63. After deduplication, 712 records were screened on title and abstract, 221 full texts were assessed, and 127 sources were retained. A concept entered the taxonomy only if it was documented in cyber or security-adjacent research, or could be mapped onto a cyber-relevant decision function such as trust assessment, urgency handling, disclosure or compliance.

The frozen taxonomy holds 200 leaf biases in 40 clusters and 11 families: Evidence and Belief (38 leaves), Social and Authority (24), Risk and Probability (24), Self-Assessment (22), Attention and Salience (20), Temporal and Commitment (17), Interface and Automation (14), Memory and Source (14), Trust and Credibility (14), Affect and Mood (7), and Privacy and Disclosure (6). Because the review's screening records are not archived, the taxonomy is treated as a fixed instrument whose construction is described rather than re-executable. The elicitation prompts present only the 11 family names and their descriptions of two to three sentences.

### 5.2 Emotion lexicon and affective components

The lexicon contains 239 unique emotion terms (`src/ontologies/emotions/emotional_states.txt`). Its sources and selection rules are not archived either, so, like the taxonomy, it is a fixed instrument whose construction is described rather than re-executable.

Each term was rated on five bipolar components, each scored from 0 (the first pole named below) to 1000 (the second pole), with 500 as the neutral midpoint: valence, from negative to positive; arousal, from low to high activation; control, from low to high coping potential and agency; uncertainty, from expected or certain to uncertain or unpredictable; and social orientation, from self-oriented to other-oriented. The prompt asks for the prototypical experience of the state, gives anchored bands (for example, 800 to 949 "clearly and strongly", 480 to 519 "neutral or not applicable"), and forbids rounding to multiples of 100. Ratings are stored as signed scores, 2 × rating − 1000, so each component runs from −1000 to +1000.

### 5.3 ECBSS elicitation

Each of the 2,629 emotion-by-family cells is elicited in a single call. The system prompt names five cyber-relevant decision contexts: phishing detection, software installation, trust assessment of digital communications, responses to security alerts, and access control. It defines the scale against an affectively neutral baseline and gives anchored bands. Magnitudes of 100 to 299 are small but real, 300 to 599 moderate, 600 to 899 strong, and 900 to 1000 near-deterministic, mirrored for attenuation, and −99 to +99 counts as no material change. The prompt also states that amplification is not the default. The user prompt names the emotional state and the bias family with its description, and asks the model to compare a person in that state with the same person, in a neutral state, facing the same decision. The response is a JSON object with the ECBSS, a direction label, a confidence value from 0 to 100, and a two-sentence mechanism.

A family-level sensitivity profile is elicited separately: for each family, the effect of increasing each affective component, on an integer scale from −100 to +100. Combining these profiles with the V-A-C-U-S ratings defines an analytical benchmark that is used for comparison only.

### 5.4 Elicitation settings

| Setting | Value |
|---------|-------|
| Model and route | `deepseek/deepseek-v4-flash-0731` (DeepSeek-AI, 2026) through the OpenRouter chat-completions API, with OpenRouter's default provider routing (no provider pinned; the serving provider was not logged in Phase 1 and is logged for every Phase 2 call) |
| Decoding | Temperature 0; reasoning disabled for the V-A-C-U-S, profile and ECBSS instruments; JSON mode; no token limit |
| Failure handling | Up to four attempts with exponential back-off (1.5, 3 and 6 s). Component ratings and ECBSS cells that still fail are re-elicited in one further four-attempt pass, and their number is logged; a failed family profile is stored as zeros and must be re-run by hand. Repair calls are not included in the call and cost figures below. |
| Execution | 48 parallel workers for ratings and cells, 11 for profiles; fixed task order |
| Phase 1 administrations | Two, on 22 August 2026: 2,935 and 2,931 calls, USD 0.205 and 0.201, about 13 minutes each; repairs: one rating and two cells in the first administration, one cell in the second |
| Phase 1 cross-provider panel (Stage 20, added in v0.3.0) | Exploratory. The five models of the authors' LLM-assisted scoping review, one pinned provider each, no data collection, a per-request price ceiling, USD 6 cap (`config/model_panel.yaml`): DeepSeek V4.1 Flash (successor of the primary), Claude Haiku 5.5, GPT-6 Luna, Muse Ember and GLM-5.3 Flash. Each rescores a stratified 30-emotion subsample on V-A-C-U-S and on all 11 families, and forecasts the 316 extracted contrasts once in the deliberative regime; the plan, metrics and the unweighted six-forecast ensemble were fixed before the run (`src/review_stages/20_cross_provider_panel/README.md`). Two of the five accept no temperature parameter and two cannot disable reasoning (run at low effort). |
| Phase 2 models (H4) | Two model families from developers other than DeepSeek and Google, at least one with open weights (a Google model produced the April 2026 elicitation, whose results have been inspected), chosen from the Stage 20 panel on its Phase 1 instrument reliability; exact snapshot identifiers, providers and access dates are fixed at registration (Section 12) |

### 5.5 Per-contrast forecast instrument

The resolution-preserved forecast is one call per coded contrast. The prompt shows only these fields: the emotion construct and how it was established; the comparison condition; the bias construct and its bias-consistent pole; the family label and definition; the design; the analysed sample size, with group sizes where reported; the type of statistic the authors reported; and whether the study is set in a cyber or online-deception context. Title, authors, year, identifiers, statistic values, *p*-values and the observed direction are never shown.

The system prompt defines the target as the harmonised, small-sample-corrected Hedges' *g* on the between-subjects metric. It gives the conversions from *r*, β, partial η², *F*(1, df), odds ratios, paired *t* and means, with worked values for *r*, partial η² and odds ratios (independent *t* has no row), and it instructs the model that statistics converted through a correlation yield larger *g*. The prompt fixes the sign convention relative to the stated pole and supplies magnitude bands by design type (for example, 0.35 to 0.55 for a brief between-subjects induction with a direct outcome; 0.08 to 0.25 when *N* exceeds 1,000). The response lists, in order: a mechanism statement, ratings of manipulation strength and outcome directness (1 to 5), an anchor band, the probability that the published sign is positive, the forecast *g* to two decimals, and an 80% prediction interval.

The forecast is run in three regimes:

- **rubric**: the ECBSS rubric per contrast, reasoning disabled;
- **direct**: a *g* forecast, reasoning disabled;
- **deliberative**: a *g* forecast, reasoning enabled.

The direct and deliberative regimes receive every field listed above. The rubric regime receives the same fields except the statistic type, and it sees the sample only as a total *N*. The deliberative regime is primary. It is administered three times, and the mean of the three administrations is F. Calls use temperature 0 and up to five attempts. In Phase 1 the three deliberative administrations cost USD 1.10 in total.

---

## 6. Meta-analytic criterion

### 6.1 Eligibility

A contrast is eligible when all of the following hold:

1. An emotional state of the participant who makes the judgment is the predictor, whether induced or measured.
2. It is compared with a neutral or contrasting condition, or it varies continuously.
3. The outcome is that participant's own judgment, choice or bias measure, and it instantiates the mechanism of the bias family it is assigned to.
4. The report gives a statistic that isolates the focal contrast and can be converted, together with the sample size.

Non-significant estimates are retained whenever their direction is unambiguous. Four kinds of contrast are not eligible:

- designs in which affect is the outcome rather than the predictor;
- contrasts in which the state belongs to a stimulus or to a third party;
- reports that give only manipulation-check statistics;
- three-way interaction terms, or analyses of classifier attributions.

For the disclosure family, only disclosure through public or networked channels is eligible.

### 6.2 Information sources and search

The search uses 305 Boolean queries in three blocks:

- a grid of 275 that crosses 25 emotion-construct groups with phrase sets for the 11 bias families;
- 10 cyber-context queries;
- 20 family-agnostic paradigm queries, which retrieve emotion-to-judgment studies that name the manipulation and the outcome but no bias construct.

The queries run against three sources. Europe PMC (Ferguson et al., 2021) is restricted to records with an abstract and capped at 700 records per query. Crossref is capped at 100 records per query. OpenAlex (Priem et al., 2022) is restricted to articles with an abstract and returns 100 records per query for each of two orderings (citation count and relevance); its queries run sequentially, and it is disabled for the rest of the run after 12 consecutive rate-limit responses. No language or date filter is applied. The Phase 1 search ran on 22 August 2026 and returned 183,519 records; OpenAlex stopped after 50 queries.

### 6.3 Screening

Records without a title key or with an abstract shorter than 120 characters are dropped. The remainder are deduplicated on DOI, or on the normalised title when no DOI exists. Each unique record is then scored by a deterministic, weighted rule set, which adds capped terms for seven kinds of evidence:

- the emotion blocks and bias families detected by construct lexicons, including a 333-term bias lexicon;
- design, statistical and human-participant markers;
- title matches;
- cyber context;
- citations;
- predictor markers;
- matches to ten regular expressions for the core emotion-to-judgment paradigm.

Penalties apply to non-primary genres, non-human subjects, off-target senses of "bias", and affect measured as an outcome. A record passes only if all of the following hold:

- it registers at least one emotion construct and one bias construct;
- it carries a design or human-participant marker;
- it contains no non-primary-genre or non-human-subject term;
- it contains no off-target sense of "bias", unless a bias term appears in the title;
- it does not have two or more affect-as-outcome markers without a predictor marker;
- it scores at least 6.0.

In Phase 1, 70,600 unique records were screened and 14,703 passed.

### 6.4 Full-text acquisition and evidence packets

Passing records are ranked by paradigm match, the presence of a statistic, predictor markers and the screening score. They are then stratified so that every bias family and emotion block is represented: the top 320 records per family and the top 90 per emotion block are taken, and the pool is filled by rank to 5,200 records. For each record, open-access full text is sought from Europe PMC XML, then PubMed Central, then up to three Unpaywall locations (trying each location's PDF link before its landing page), and the first text of at least 4,000 characters is kept. Phase 1 obtained 3,711 full texts.

Each report becomes an evidence packet holding the bibliographic header, provisional construct assignments, sample-size and design evidence, and ranked result sentences whose statistics are parsed mechanically into (type, value, degrees of freedom) triples. Packets are read in descending order of a codability score.

### 6.5 Coding

Contrasts are coded by hand from the packet into a 22-field table. Its fields include the design, the induction type, the emotion block, the bias family, the bias construct, the bias-consistent pole, the outcome direction relative to that pole, the statistic type and value, the cyber context, and the directness of the outcome as a bias measure. Reports read in full but not coded are logged with a reason.

In Phase 1 one coder assessed 459 reports and coded 316 contrasts from 298 studies (158,248 participants, 2006 to 2026). The table went through two audits: the first introduced the pole field, and the second applied the codability rules of Section 6.1 uniformly. Both audits are documented row by row in `src/meta_analysis/data/extraction_changelog.md`.

### 6.6 Harmonisation and dependency

Every statistic is converted to a standardised mean difference and corrected to Hedges' *g* (Hedges, 1981), using these identities:

- correlations and standardised slopes: *d* = 2*r*/√(1 − *r*²);
- partial η²: through its correlation;
- *F*(1, df): *d* = 2√(*F*/df);
- *t* statistics: their standard identities (Dunlap et al., 1996);
- odds ratios: the logit transformation (Chinn, 2000).

Magnitudes are coded unsigned; the sign comes only from the coded direction relative to the pole. For within-subject designs an inter-measure correlation of .5 is assumed. It enters the conversion of paired *t* and the sampling variance of every within-subject effect; other within-subject statistics are converted with the between-subjects identities above. Values of *g* beyond ±3 are winsorised to ±3 (none in Phase 1). Dependent contrasts sharing a study, family and emotion block are then combined into a composite, the mean *g*, with an assumed inter-outcome correlation of .6 (Borenstein et al., 2009). In Phase 1 this yielded 312 independent effects; 14 studies contribute two, in different families or emotion blocks.

### 6.7 Synthesis

Effects are pooled under a random-effects model with restricted maximum-likelihood τ² (Viechtbauer, 2005), initialised at the DerSimonian and Laird (1986) estimate, with Knapp and Hartung (2003) intervals. Heterogeneity is summarised by *Q*, *I*² from the fixed-effect *Q*, and τ² (Higgins & Thompson, 2002). The 95% prediction interval is μ ± 1.96√(τ² + *se*²), with *se* the unadjusted standard error.

Small-study effects are assessed with Egger's regression (Egger et al., 1997) and trim-and-fill (Duval & Tweedie, 2000). Subgroup estimates are reported by bias family, emotion block, emotion cluster, design, induction type, coding directness and cyber context.

A weighted least-squares meta-regression of *g* on the five components of each emotion block gives the empirical counterpart of the mixed model in Section 7.1. The components are divided by 1000, the weights are 1/(*v* + τ²) with τ² from the intercept-only model, and standard errors are HC3.

No formal risk-of-bias tool is applied. The directness of the outcome is coded and analysed as a moderator. Approximate conversions (partial η², β, odds ratios and paired *t*; 161 of 316 contrasts in Phase 1) are flagged and examined only in the robustness analyses of Section 8.7.

---

## 7. Validity, calibration and reliability procedures

This section describes the procedures as implemented in Phase 1. Where Phase 2 replaces a procedure, Section 8 says so.

### 7.1 Analysis of the elicited map

The primary model regresses the 2,629 ECBSS values on the five components, with a random intercept for bias family. The components are rescaled to [−1, +1] by dividing the signed scores by 1000. Each coefficient is therefore the change in ECBSS per unit of a component, from the neutral midpoint to one pole, which is half the component's range. The model is estimated by maximum likelihood with `statsmodels` (Seabold & Perktold, 2010). RQ4 compares ordinary least-squares *R*² for the five-component and valence-only models, both stacked and within each family.

Emotional states are clustered by *k*-means on the standardised component matrix (*k* = 6, 20 initialisations, seed 42). Cluster-by-family means receive bootstrap intervals from 1,000 resamples of emotions within clusters.

In Phase 1, coefficient *p*-values were complemented by a permutation test that shuffled the 2,629 stacked cells (1,000 permutations). Because the components vary only across the 239 emotional states, that test and the family-intercept model's Wald tests are anti-conservative. For H4, Phase 2 replaces the Wald tests with those of a model with crossed random intercepts for bias family and emotional state (Section 8.4), and replaces the cell-level permutation with an emotion-level Freedman-Lane test that is reported as a robustness analysis (Section 8.7).

### 7.2 Units, weights and metrics

Criterion validity is evaluated with one point per independent effect. The regression fits are weighted by 1/(*v*<sub>*i*</sub> + τ²), the random-effects meta-regression weight (Thompson & Higgins, 2002), with τ² the overall estimate of Section 6.7, so that a few very large samples cannot dominate when between-study heterogeneity is the main source of variance. These weighted fits are the slope of observed on predicted, the affine calibration and its cross-validated refits. The two baseline means are weighted in the same way. All other metrics are unweighted:

- Pearson's *r* with a two-sided permutation *p* (5,000 permutations of the predictions, seed 42);
- Spearman's ρ with a 2,000-resample percentile bootstrap interval (seed 7);
- Kendall's τ with its analytic *p*;
- Lin's (1989) concordance coefficient;
- ICC(2,1) and ICC(3,1) (Shrout & Fleiss, 1979);
- the correlation divided by the square root of the criterion's reliability, where reliability is 1 minus the ratio of mean sampling variance to the variance of the observed *g* (defined at the effect level only);
- sign agreement, tested against the majority-class base rate;
- the area under the ROC curve and the Brier (1950) score for the stated sign probability;
- the coverage of the 80% prediction intervals;
- Bland and Altman (1986) limits of agreement;
- mean absolute and root-mean-square error, both as predicted and after calibration, under five-fold and leave-one-family-out cross-validation.

Two baselines make the errors interpretable: the weighted grand mean, and a leave-one-out weighted family mean.

### 7.3 Resolution hierarchy

The matrix and the criterion can be matched at four levels of resolution, called rungs, from finest to coarsest:

1. the independent effect, with per-contrast forecasts averaged within it;
2. the grid of emotion blocks by bias families, using cells with at least one effect;
3. the grid of emotion clusters by bias families, with each block assigned to the modal cluster of its lexicon terms, using cells with at least two effects;
4. the bias-family means, using families with at least two effects.

At every rung the elicited side is aggregated in the same way as the criterion side. On the elicited side, each emotion block carries the weight it has in the criterion cell, so both sides are means over the same emotional states. A cell that pools *k* effects has criterion variance *se*² + τ²/*k*, where *se* is the cell's random-effects standard error and τ² the overall estimate; the inverse of that variance is the cell's weight. Both sides are also decomposed into a family mean and a within-family deviation, which separates validity between families from validity within them.

### 7.4 Calibration

The ECBSS rubric is converted to Hedges' *g* by a weighted least-squares regression of pooled criterion estimates on ECBSS/1000. A fixed rule chooses the level at which this regression is fitted: among the grids with at least eight cells, the one with the lowest leave-one-family-out mean absolute error. The resulting equation converts all 2,629 cells and rescales the mixed-model coefficients. The Phase 1 equation, fitted on the bias-family grid, is *g* = 0.238 + 0.679 × ECBSS/1000, and it is frozen for Phase 2.

### 7.5 Test-retest reliability

The complete elicitation is administered twice with identical prompts, model, settings and task order. Agreement is computed at three levels:

- **Instrument**: all cells, component ratings and profile weights.
- **Sub-domain**: within each family, emotion cluster and component.
- **Conclusion**: the refitted coefficients, and the adjusted Rand index (ARI) of the re-derived partition (Hubert & Arabie, 1985).

The statistics are Pearson and Spearman coefficients, ICC(2,1) and ICC(3,1) (Koo & Li, 2016), absolute differences, tolerance bands, sign concordance, the standard error of measurement and the smallest detectable change.

The deliberative forecast is administered three times. Agreement between the first two administrations is computed on effect-level means (Pearson and Spearman coefficients, ICC(2,1) and ICC(3,1), absolute differences, tolerance bands of 0.10 and 0.20 *g*, and sign concordance). The reliability of the three-administration mean is projected with the Spearman-Brown formula.

---

## 8. Phase 2: confirmatory procedures and analysis plan

### 8.1 Prospective benchmark

A report's first public date is the earliest of three dates:

- the posting date of any earlier version (a preprint, conference paper or thesis), taken from the Crossref posting date of a related record, the Europe PMC preprint record, or the earliest dated OpenAlex work with a matching title;
- its online publication date;
- its print publication date.

The prospective benchmark contains only reports whose first public date is on or after the registration date, T0. Because T0 falls after 31 July 2026, the date in the model snapshot identifier, this rule also excludes every report whose earlier versions, as recorded in these indexes, could have entered the snapshot's training data. Reports authored by the study authors are excluded, as are Phase 1 records, by identifier.

The frozen queries, sources and procedures of Sections 6.2 to 6.4 are re-executed every three months after T0, with one registered change: at each source, every query is restricted to records with a publication or posting date on or after T0, so that the per-query caps apply only to recent records. The first-public-date rule is then applied to every retrieved record. Each quarterly search thus retrieves the records with a first public date between T0 and the search date that did not enter an earlier batch, so records indexed late enter the next batch. For every source and query, the number of records returned and whether the cap was reached are logged, and a reached cap, or OpenAlex being disabled by its rate-limit rule, is reported with the batch.

### 8.2 Coding and blinding

Two coders code every eligible contrast independently, using the frozen eligibility rules and codebook of Sections 6.1 and 6.5. At least one coder has had no access to Phase 1 results. Neither coder sees forecasts, which are sealed (Section 8.3), and neither computes or inspects matrix predictions or baseline errors for Phase 2 effects before closure; because the matrix, the calibration equation and the baseline values are public, this is a commitment rather than a sealed step. For each quarterly batch, Cohen's (1960) κ summarises agreement on inclusion (whether each contrast identified by either coder is eligible) and, over the contrasts both coders included, on the bias family, the emotion block, the outcome direction relative to the bias-consistent pole and the design. Agreement on the harmonised *g* is summarised by ICC(2,1) over the same contrasts.

Disagreements are resolved by discussion between the two coders. If κ falls below .60 on any of these fields, the batch is flagged and every disagreement in it is decided by a third reader instead. The batch's consensus table is then committed to the repository, with its SHA-256 hash, before any forecast for that batch is generated.

As a separate exploratory reliability check, the second coder re-codes a family-stratified random sample of 20% of the Phase 1 contrasts.

### 8.3 Predictions, baselines and sealing

Immediately after each lock, the frozen instrument of Section 5.5 generates three deliberative forecasts per contrast with the frozen model snapshot, plus the direct and rubric regimes. The forecast script encrypts its output as it writes it, using the public key of a named key holder who does not code, so whoever runs the script cannot decrypt the output and no forecast is displayed to anyone before closure. The script writes no plaintext summary of forecast values and reports only the number of successful and failed calls. Only the ciphertext and the SHA-256 hash of the plaintext are committed, and the private key is held by the key holder alone until closure, when the files are decrypted, checked against their hashes and scored once. For each independent effect the predictions are:

- **F**, the forecast: within each deliberative administration, the mean forecast over the contrasts that form the effect; then the mean over administrations.
- **M**, the matrix prediction: as defined in Section 2.3, with the frozen ECBSS matrix and the frozen calibration equation.
- **B**<sub>const</sub>, the constant baseline: the Phase 1 pooled estimate, *g* = 0.442.
- **B**<sub>fam</sub>, the family baseline: the Phase 1 pooled estimate for the effect's family, frozen at these values: Affect and Mood 0.600; Attention and Salience 0.594; Evidence and Belief 0.560; Trust and Credibility 0.507; Social and Authority 0.421; Memory and Source 0.356; Self-Assessment 0.352; Privacy and Disclosure 0.322; Interface and Automation 0.304; Risk and Probability 0.303; Temporal and Commitment 0.256.

All four are fixed before any Phase 2 outcome exists, so every comparison is out of sample.

### 8.4 Cross-model replication

Each of the two additional models of Section 5.4 administers the frozen V-A-C-U-S and ECBSS instruments once, over the full 239 × 11 design, with the same settings and failure handling. The serving provider is logged. For each model, the ECBSS values are regressed on that model's own component ratings in a mixed model with crossed random intercepts for bias family and emotional state (Baayen et al., 2008). The crossed intercepts are needed because each emotional state contributes one component vector to 11 cells. The model is estimated by maximum likelihood. A fit that raises an error or a convergence warning is reported as failed and is not replaced by ordinary least squares.

### 8.5 Tests and decision rules

| Hypothesis | Statistic | Test | Smallest effect of interest |
|------------|-----------|------|------------------------------|
| H1 | Pearson *r*(F, *g*), unweighted | One-sided permutation test, 10,000 permutations of F | *r* = .10 |
| H2 | Hodges-Lehmann estimate of the paired error advantage, \|*g* − B\| − \|*g* − F\|, for B<sub>const</sub> and for B<sub>fam</sub> | One-sided Wilcoxon (1945) signed-rank test for each baseline; *p* = the larger of the two, so H2 can be supported only if F is significantly more accurate than both baselines (an intersection-union test) | 0.02 *g* |
| H3 | Hodges-Lehmann estimate of \|*g* − M\| − \|*g* − F\| | One-sided Wilcoxon signed-rank test | 0.02 *g* |
| H4 | β<sub>A</sub> > 0 and β<sub>C</sub> < 0, in the crossed model of each additional model | Four one-sided Wald tests; *p* = the largest of the four, so H4 can be supported only if all four coefficients differ from zero in the predicted direction (an intersection-union test) | β = 50 ECBSS points per unit of the component (a 100-point shift from pole to pole, the edge of the no-material-change band) |

The four hypothesis-level *p*-values are adjusted with Holm's (1979) procedure at a familywise α of .05. Each hypothesis is then classified as follows (Lakens et al., 2018):

- **Supported**: the Holm-adjusted *p* is below .05 and no Not supported rule below applies. A hypothesis that meets both is classified as Not supported, and the report states that the effect differs from zero in the predicted direction but is smaller than the smallest effect of interest.
- **Not supported**, for H1: the upper bound of the 90% bootstrap interval of *r* (10,000 resamples of effects) is below .10.
- **Not supported**, for H2 and H3: the upper bound of the 90% bootstrap interval of the Hodges-Lehmann estimate (Hodges & Lehmann, 1963) is below 0.02 *g*. For H2 this applies if it holds for either baseline.
- **Not supported**, for H4: in either additional model, the 90% interval of β<sub>A</sub> lies entirely below +50, or the 90% interval of β<sub>C</sub> lies entirely above −50.
- **Inconclusive**: every other case. A wide interval is therefore never reported as a null result.

### 8.6 Sample size, stopping rule and power

The unit of stopping is the quarterly batch. Every packet of a batch that passes screening and has full text is read before the batch is locked. The target is 150 independent effects. The benchmark closes with the first batch whose lock brings the cumulative count to 150 or more, and all effects of that batch are included. If the target is not reached, the benchmark closes with the batch whose search runs at T0 plus 12 months. If fewer than 60 effects have been coded by then, the window is extended once, to T0 plus 24 months, a decision that depends on the count alone. If fewer than 60 effects exist at the final closure, H1 to H3 are reported descriptively, and their *p*-values enter the Holm procedure as 1.

H4 does not depend on the benchmark and is run within one month of T0. Its unadjusted *p*-value and intervals are then reported as provisional; its classification becomes final only when Holm's procedure is applied to all four *p*-values at closure.

Power calculations for 150 effects, one-sided tests:

- **H1**: power is .98 for *r* = .30 at α = .05, and .93 at the strictest Holm step (α = .0125). For *r* = .20 at α = .05 it is .79. With 60 effects, power for *r* = .30 is .76 at α = .05 and .54 at α = .0125.
- **H2 and H3**: using the *t* approximation with an asymptotic relative efficiency of 0.955, the Wilcoxon test has 80% power for *d*<sub>z</sub> = 0.21 at α = .05, and for *d*<sub>z</sub> = 0.26 at α = .0125. At the Phase 1 differences, power at α = .05 (and at .0125) is:
  - .64 (.40) for H3, with *d*<sub>z</sub> = 0.17;
  - .47 (.25) for H2 against B<sub>const</sub>, with *d*<sub>z</sub> = 0.13;
  - .32 (.14) against B<sub>fam</sub>, with *d*<sub>z</sub> = 0.10. Under the intersection-union rule this comparison governs H2.
- H2 and H3 are therefore expected to be inconclusive unless the prospective advantages are larger, and the decision rules classify that outcome as inconclusive rather than as not supported.
- **H4**: in the primary Phase 1 administration, the crossed model gives *z* = 12.0 for arousal and *z* = −5.1 for control. H4 therefore has high power unless the structure is specific to the primary model.

### 8.7 Robustness analyses

These analyses are reported next to each confirmatory result and do not change its classification:

- Spearman's ρ;
- the random-effects-weighted correlation;
- the first deliberative administration alone;
- exclusion of approximate conversions and of effects with |*g*| > 2;
- each coder's observed *g* in place of the consensus *g*, for the contrasts present in both that coder's table and the consensus table, with F, M and the baselines kept as computed from the consensus table;
- exclusion of contrasts the identification probe flags;
- the mean-based paired error advantage in place of the Hodges-Lehmann estimate.

For H4, the robustness analyses are:

- the primary model's component ratings in place of each model's own;
- the family-intercept-only model of Section 7.1;
- a Freedman-Lane permutation test that permutes residuals at the level of emotional states (Freedman & Lane, 1983; 10,000 permutations).

### 8.8 Exploratory analyses

- **Full metric set**: the metrics of Section 7.2 and the resolution hierarchy of Section 7.3, on the prospective effects and on the combined benchmark.
- **Design-only baseline**: a random-effects-weighted regression of *g* on design, induction type, statistic type and log sample size. It is fitted on the Phase 1 effects and applied unchanged, to show how much of the forecast's accuracy exceeds what the design description alone predicts.
- **Identification probe**: the model is asked for the first author, year and title of each blinded contrast, both in the prospective benchmark and in a random sample of 100 Phase 1 contrasts. An identification counts when the author and year are both correct, or when the title reaches a token-set similarity of at least .80. Forecast validity is then compared between identified and unidentified contrasts.
- **Interval coverage**: coverage of the 80% intervals, raw and after scaling their half-width by the factor that gave 80% coverage in Phase 1.
- **Other models' forecasts**: forecasts of the prospective contrasts by the two additional models, generated after each lock and encrypted, hashed and scored at closure in the same way as F (Section 8.3).
- **Coding reliability**: the Phase 1 coding reliability from Section 8.2.

### 8.9 Failures, missing data and exclusions

Elicitation failures are handled as frozen in Sections 5.4 and 5.5: up to four attempts and one repair pass for ratings and cells, and up to five attempts for forecasts. A forecast still missing afterwards is treated as missing. An effect enters H1 to H3 only if at least two deliberative administrations yield a forecast for at least one of its contrasts. Within an administration, F uses the mean over the contrasts that have a forecast, and the mean is then taken over the administrations that yield one. The number of effects excluded on this ground, and the number with incomplete coverage of their contrasts, are reported.

For each additional model, an ECBSS cell still missing after the repair pass is left out of that model's mixed-model fit. If more than 5% of that model's 2,629 cells are missing, its H4 tests are reported and flagged. Coded effects are never excluded on the basis of their value, apart from the pre-specified robustness analysis.

### 8.10 Contingency for model availability

If the primary snapshot is no longer served through OpenRouter, the identical snapshot is used from another host, or from its open weights, with the same prompts and decoding settings. If no identical snapshot can be obtained for a batch, the confirmatory benchmark closes with the last batch forecast by the identical snapshot, and H1 to H3 are tested on the effects of those batches under Sections 8.5 and 8.6, including the 60-effect rule. Later batches are forecast with the closest successor and analysed only as exploratory. If no batch was forecast with the identical snapshot, H1 to H3 are not testable as registered: they are run with the closest successor, reported as exploratory, and their *p*-values enter the Holm procedure as 1. Generating each batch's forecasts immediately after its lock limits this risk.

---

## 9. Implementation status and prior knowledge of the data

This section follows guidance for preregistering analyses of data that already exist (Nosek et al., 2018; van den Akker et al., 2021).

### 9.1 Timeline

| Date | Event | Results inspected |
|------|-------|-------------------|
| 8 April 2026 | Protocol draft written; never registered | n/a |
| 10 April 2026 | Taxonomy, lexicon, a first complete elicitation with `google/gemini-3-flash-preview`, all analyses and the manuscript committed together | Yes |
| 21 and 22 August 2026 (overnight) | First two administrations with `deepseek/deepseek-v4-flash-0731` (superseded) and a first meta-analytic benchmark of 74 coded contrasts | Yes |
| 22 August 2026 (afternoon) | 305-query search; V-A-C-U-S, profile and ECBSS prompts revised with interior anchors; primary and second administrations re-run under the revised prompts (the administrations reported here); benchmark rebuilt; the two elicitation tracks separated | Yes |
| 22 and 23 August 2026 | Forecast instrument revised to a *g* forecast with three regimes; pole audit; codability audit; resolution hierarchy; three deliberative administrations | Yes |
| After T0 | Phase 2 | No |

The taxonomy and the lexicon first appear in the repository in the same commit as the first elicitation, so no record shows that they were frozen before scoring. The first elicitation had already produced the main pattern of the component coefficients: control and uncertainty negative, arousal positive, social orientation null. The benchmark was built, audited and re-coded while validity results from earlier rounds were known to the coder, and the prompts were revised between rounds.

### 9.2 Phase 1 results

| Quantity | Estimate |
|----------|----------|
| Share of cells above +99 (amplification) / below −99 (attenuation), outside the no-material-change band of Section 5.3 | 74.7% / 24.6% |
| Mixed-model coefficients, ECBSS points per unit of the component on the [−1, +1] scale (half the full range), with SE | Arousal +288.7 (12.7); control −206.1 (21.3); uncertainty −137.5 (16.6); valence +84.2 (12.8); social orientation −12.8 (13.7), *p* = .35, and −56.9, *p* < .001, in the second administration |
| Variance explained, five components / valence only | 16.3% / 0.1% |
| Benchmark | 316 contrasts in 298 studies (312 independent effects); *g* = 0.44, 95% Knapp-Hartung CI [0.38, 0.51]; *I*² = 95.0%; τ² = 0.287; Egger *p* < .001; trim-and-fill adjusted *g* = 0.39 |
| Forecast F (three-administration mean), 312 effects | *r* = .42, ρ = .43 [.33, .53]; slope 0.73 [0.55, 0.91]; concordance .36; mean absolute error 0.388, against 0.427 (weighted grand mean) and 0.433 (leave-one-out family mean); sign-probability AUC .81; 80% interval coverage 61% |
| Matrix at each rung (*r*) | Independent effect .10 (permutation *p* = .070); block by family −.02 (103 cells); cluster by family −.06 (43 cells); family means .50 (11 cells; permutation *p* = .12; ρ = .26; slope *p* = .050) |
| Between-family / within-family *r*, matrix and forecast | .54 / .01 and .56 / .40 |
| Calibration equation | *g* = 0.238 + 0.679 × ECBSS/1000; the rubric range spans *g* = −0.44 to 0.92 |
| Test-retest agreement | ECBSS ICC(2,1) = .753, smallest detectable change 394 points (*g* ≈ 0.27); V-A-C-U-S ICC(2,1) = .923; coefficients *r* = .991; partition ARI = .676; forecast ICC(2,1) = .83 (deliberative administrations 1 and 2, 311 effects) |

### 9.3 Relation to the April 2026 draft

The April draft planned a larger design than Phase 1 implemented. Several planned elements were not implemented and are not part of this protocol: leaf-level scoring, scenario and persona variation, prompt variants and order randomisation, a composite set of emotional dyads and triads, held-out-emotion generalisation tests, and reliability tiers. The planned ensemble of at least three judge models is taken up, in reduced form, by H4. The draft's hypotheses were never tested with the comparators and inference criteria that a confirmatory test requires. Read descriptively against the Phase 1 outputs, the expectation that low control amplifies vulnerability held, the expectation that high uncertainty amplifies it was reversed, and the social-orientation expectation received no consistent support. These readings motivated RQ2 but are not claimed as confirmations.

### 9.4 Consequences for inference

All Phase 1 estimates, including those for RQ1 to RQ4, the criterion-validity results and the calibration, are exploratory. They carry an unknown degree of optimism, because the coding, the prompts and the analysis were refined with results in view. Phase 2 inherits the instruments and the numerical predictions of Phase 1, but not its estimates: its tests use only effects that did not exist at registration, codes locked before any forecast, and baselines fixed in advance.

Because every prospective report, and every earlier version of it recorded in the indexes of Section 8.1, was first made public after the model snapshot, retrieval of those reports is unlikely to contribute to the Phase 2 forecasts; the identification probe (Section 8.8) checks for earlier versions that the date rule missed. If H1 is supported, forecast validity does not depend on recall of the tested reports, although recall may still have inflated the Phase 1 estimate; H2 and H3 then show whether the forecast exceeds uninformed baselines and the matrix. If H1 is not supported, the Phase 1 validity result is not generalised beyond the Phase 1 benchmark, and recall, development on known data, coder differences and a changed population of reports remain candidate explanations. Inconclusive outcomes are reported as inconclusive and are not read as evidence for or against recall.

---

## 10. Data, code and reproducibility

The repository releases, under the MIT licence:

- all scripts and prompts;
- the frozen taxonomy and lexicon;
- the elicited matrices of both administrations;
- the coding table, with its audit and rejection logs;
- every output.

Each elicitation run stores its model identifier, settings, token usage, cost and timestamps; Phase 2 runs also store the serving provider. Large search intermediates and the full-text cache are regenerated by the numbered scripts and are not redistributed.

For each quarterly batch, Phase 2 adds the search snapshot, each coder's table, the locked and hashed consensus table, and the encrypted forecast files with their plaintext hashes. The Phase 2 scoring script is committed before registration and tested on simulated data.

---

## 11. Ethics, copyright and dual use

The study involves no human participants and processes no personal data. It uses published, aggregate results only, so the General Data Protection Regulation (Regulation (EU) 2016/679, 2016) does not bear on the design. Full texts are retrieved through open-access routes for coding, and only coded values and bibliographic identifiers are redistributed. The elicited map describes population-level vulnerability and is not a targeting tool: it contains no individual profiling, no message templates and no operational guidance. Any later application that infers the emotional state of identifiable users would require separate ethical review and an assessment under the Artificial Intelligence Act (Regulation (EU) 2024/1689, 2024, Art. 5(1)(f)), which prohibits AI systems that infer the emotions of natural persons in workplaces and educational institutions, except for medical or safety reasons.

---

## 12. Open items before registration

1. Select the two replication models, from developers other than DeepSeek and Google, that accept temperature 0, disabled reasoning and JSON mode through the chosen route, and record their exact snapshot identifiers, providers and access dates.
2. Draw, with a recorded seed, the family-stratified 20% reliability sample of Phase 1 contrasts; name the second coder, the third reader and the key holder; and train both coders on 20 Phase 1 packets that are not part of the reliability sample.
3. Implement and test, on simulated data, the date-bounded quarterly search and the first-public-date retrieval, the batch lock, public-key forecast encryption with no plaintext summary of forecast values, logging of the serving provider for every call, the crossed random-intercept model, the emotion-level permutation test, and the scoring and decision-rule script.
4. Freeze the Phase 1 interval scaling factor and the coefficients of the design-only baseline in the registered commit.
5. Transfer this protocol to the OSF preregistration template and record the registration date as T0.

---

## 13. Contributions

**Stijn Van Severen**: conceptualisation, methodology, software, data curation, formal analysis, writing (original draft). **Salvatore Lo Bue**: methodology (criterion validation), writing (review and editing).

---

## 14. References

Abdurahman, S., Atari, M., Karimi-Malekabadi, F., Xue, M. J., Trager, J., Park, P. S., Golazizian, P., Omrani, A., & Dehghani, M. (2024). Perils and opportunities in using large language models in psychological research. *PNAS Nexus*, *3*(7), Article pgae245. https://doi.org/10.1093/pnasnexus/pgae245

Alsharida, R. A., Al-rimy, B. A. S., Al-Emran, M., & Zainal, A. (2023). A systematic review of multi perspectives on human cybersecurity behavior. *Technology in Society*, *73*, Article 102258. https://doi.org/10.1016/j.techsoc.2023.102258

Argyle, L. P., Busby, E. C., Fulda, N., Gubler, J. R., Rytting, C., & Wingate, D. (2023). Out of one, many: Using language models to simulate human samples. *Political Analysis*, *31*(3), 337–351. https://doi.org/10.1017/pan.2023.2

Ashokkumar, A., Hewitt, L., Ghezae, I., & Willer, R. (2026). Large language models can predict the results of social science experiments. *Nature*, *656*(8126), 115–122. https://doi.org/10.1038/s41586-026-10742-x

Baayen, R. H., Davidson, D. J., & Bates, D. M. (2008). Mixed-effects modeling with crossed random effects for subjects and items. *Journal of Memory and Language*, *59*(4), 390–412. https://doi.org/10.1016/j.jml.2007.12.005

Bisbee, J., Clinton, J. D., Dorff, C., Kenkel, B., & Larson, J. M. (2024). Synthetic replacements for human survey data? The perils of large language models. *Political Analysis*, *32*(4), 401–416. https://doi.org/10.1017/pan.2024.5

Bland, J. M., & Altman, D. G. (1986). Statistical methods for assessing agreement between two methods of clinical measurement. *The Lancet*, *327*(8476), 307–310. https://doi.org/10.1016/S0140-6736(86)90837-8

Borenstein, M., Hedges, L. V., Higgins, J. P. T., & Rothstein, H. R. (2009). *Introduction to meta-analysis*. Wiley. https://doi.org/10.1002/9780470743386

Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, *78*(1), 1–3. https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2

Chinn, S. (2000). A simple method for converting an odds ratio to effect size for use in meta-analysis. *Statistics in Medicine*, *19*(22), 3127–3131. https://doi.org/10.1002/1097-0258(20001130)19:22%3C3127::AID-SIM784%3E3.0.CO;2-M

Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, *20*(1), 37–46. https://doi.org/10.1177/001316446002000104

DeepSeek-AI. (2026). *DeepSeek-V4: Towards highly efficient million-token context intelligence* (arXiv:2606.19348). arXiv. https://doi.org/10.48550/arXiv.2606.19348

DellaVigna, S., Pope, D., & Vivalt, E. (2019). Predict science to improve science. *Science*, *366*(6464), 428–429. https://doi.org/10.1126/science.aaz1704

DerSimonian, R., & Laird, N. (1986). Meta-analysis in clinical trials. *Controlled Clinical Trials*, *7*(3), 177–188. https://doi.org/10.1016/0197-2456(86)90046-2

Dillion, D., Tandon, N., Gu, Y., & Gray, K. (2023). Can AI language models replace human participants? *Trends in Cognitive Sciences*, *27*(7), 597–600. https://doi.org/10.1016/j.tics.2023.04.008

Dunlap, W. P., Cortina, J. M., Vaslow, J. B., & Burke, M. J. (1996). Meta-analysis of experiments with matched groups or repeated measures designs. *Psychological Methods*, *1*(2), 170–177. https://doi.org/10.1037/1082-989X.1.2.170

Duval, S., & Tweedie, R. (2000). Trim and fill: A simple funnel-plot-based method of testing and adjusting for publication bias in meta-analysis. *Biometrics*, *56*(2), 455–463. https://doi.org/10.1111/j.0006-341X.2000.00455.x

Egger, M., Davey Smith, G., Schneider, M., & Minder, C. (1997). Bias in meta-analysis detected by a simple, graphical test. *BMJ*, *315*(7109), 629–634. https://doi.org/10.1136/bmj.315.7109.629

Evans, J. St. B. T. (2008). Dual-processing accounts of reasoning, judgment, and social cognition. *Annual Review of Psychology*, *59*(1), 255–278. https://doi.org/10.1146/annurev.psych.59.103006.093629

Ferguson, C., Araújo, D., Faulk, L., Gou, Y., Hamelers, A., Huang, Z., Ide-Smith, M., Levchenko, M., Marinos, N., Nambiar, R., Nassar, M., Parkin, M., Pi, X., Rahman, F., Rogers, F., Roochun, Y., Saha, S., Selim, M., Shafique, Z., . . . McEntyre, J. (2021). Europe PMC in 2020. *Nucleic Acids Research*, *49*(D1), D1507–D1514. https://doi.org/10.1093/nar/gkaa994

Fontaine, J. R. J., Scherer, K. R., Roesch, E. B., & Ellsworth, P. C. (2007). The world of emotions is not two-dimensional. *Psychological Science*, *18*(12), 1050–1057. https://doi.org/10.1111/j.1467-9280.2007.02024.x

Forgas, J. P. (1995). Mood and judgment: The affect infusion model (AIM). *Psychological Bulletin*, *117*(1), 39–66. https://doi.org/10.1037/0033-2909.117.1.39

Freedman, D., & Lane, D. (1983). A nonstochastic interpretation of reported significance levels. *Journal of Business & Economic Statistics*, *1*(4), 292–298. https://doi.org/10.1080/07350015.1983.10509354

Harding, J., D'Alessandro, W., Laskowski, N. G., & Long, R. (2024). AI language models cannot replace human research participants. *AI & Society*, *39*(5), 2603–2605. https://doi.org/10.1007/s00146-023-01725-x

Hedges, L. V. (1981). Distribution theory for Glass's estimator of effect size and related estimators. *Journal of Educational Statistics*, *6*(2), 107–128. https://doi.org/10.3102/10769986006002107

Higgins, J. P. T., & Thompson, S. G. (2002). Quantifying heterogeneity in a meta-analysis. *Statistics in Medicine*, *21*(11), 1539–1558. https://doi.org/10.1002/sim.1186

Hodges, J. L., & Lehmann, E. L. (1963). Estimates of location based on rank tests. *The Annals of Mathematical Statistics*, *34*(2), 598–611. https://doi.org/10.1214/aoms/1177704172

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, *6*(2), 65–70.

Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification*, *2*(1), 193–218. https://doi.org/10.1007/BF01908075

Hullman, J., Broska, D., Sun, H., & Shaw, A. (2026). *This human study did not involve human subjects: Validating LLM simulations as behavioral evidence* (arXiv:2602.15785). arXiv. https://doi.org/10.48550/arXiv.2602.15785

Knapp, G., & Hartung, J. (2003). Improved tests for a random effects meta-regression with a single covariate. *Statistics in Medicine*, *22*(17), 2693–2710. https://doi.org/10.1002/sim.1482

Koo, T. K., & Li, M. Y. (2016). A guideline of selecting and reporting intraclass correlation coefficients for reliability research. *Journal of Chiropractic Medicine*, *15*(2), 155–163. https://doi.org/10.1016/j.jcm.2016.02.012

Lakens, D., Scheel, A. M., & Isager, P. M. (2018). Equivalence testing for psychological research: A tutorial. *Advances in Methods and Practices in Psychological Science*, *1*(2), 259–269. https://doi.org/10.1177/2515245918770963

Lerner, J. S., & Keltner, D. (2000). Beyond valence: Toward a model of emotion-specific influences on judgement and choice. *Cognition and Emotion*, *14*(4), 473–493. https://doi.org/10.1080/026999300402763

Lerner, J. S., & Keltner, D. (2001). Fear, anger, and risk. *Journal of Personality and Social Psychology*, *81*(1), 146–159. https://doi.org/10.1037/0022-3514.81.1.146

Lerner, J. S., Li, Y., Valdesolo, P., & Kassam, K. S. (2015). Emotion and decision making. *Annual Review of Psychology*, *66*(1), 799–823. https://doi.org/10.1146/annurev-psych-010213-115043

Lin, L. I.-K. (1989). A concordance correlation coefficient to evaluate reproducibility. *Biometrics*, *45*(1), 255–268. https://doi.org/10.2307/2532051

Loewenstein, G. F., Weber, E. U., Hsee, C. K., & Welch, N. (2001). Risk as feelings. *Psychological Bulletin*, *127*(2), 267–286. https://doi.org/10.1037/0033-2909.127.2.267

Luo, X., Rechardt, A., Sun, G., Nejad, K. K., Yáñez, F., Yilmaz, B., Lee, K., Cohen, A. O., Borghesani, V., Pashkov, A., Marinazzo, D., Nicholas, J., Salatiello, A., Sucholutsky, I., Minervini, P., Razavi, S., Rocca, R., Yusifov, E., Okalova, T., . . . Love, B. C. (2025). Large language models surpass human experts in predicting neuroscience results. *Nature Human Behaviour*, *9*(2), 305–315. https://doi.org/10.1038/s41562-024-02046-9

Nosek, B. A., Ebersole, C. R., DeHaven, A. C., & Mellor, D. T. (2018). The preregistration revolution. *Proceedings of the National Academy of Sciences*, *115*(11), 2600–2606. https://doi.org/10.1073/pnas.1708274114

OpenAI. (2026). *GPT-5.4 Thinking system card*. https://deploymentsafety.openai.com/gpt-5-4-thinking

Page, M. J., McKenzie, J. E., Bossuyt, P. M., Boutron, I., Hoffmann, T. C., Mulrow, C. D., Shamseer, L., Tetzlaff, J. M., Akl, E. A., Brennan, S. E., Chou, R., Glanville, J., Grimshaw, J. M., Hróbjartsson, A., Lalu, M. M., Li, T., Loder, E. W., Mayo-Wilson, E., McDonald, S., . . . Moher, D. (2021). The PRISMA 2020 statement: An updated guideline for reporting systematic reviews. *BMJ*, *372*, Article n71. https://doi.org/10.1136/bmj.n71

Priem, J., Piwowar, H., & Orr, R. (2022). *OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts* (arXiv:2205.01833). arXiv. https://doi.org/10.48550/arXiv.2205.01833

Regulation (EU) 2016/679 of the European Parliament and of the Council of 27 April 2016 on the protection of natural persons with regard to the processing of personal data and on the free movement of such data, and repealing Directive 95/46/EC (General Data Protection Regulation). (2016). *Official Journal of the European Union*, L 119, 1–88. https://eur-lex.europa.eu/eli/reg/2016/679/oj

Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024 laying down harmonised rules on artificial intelligence and amending Regulations (EC) No 300/2008, (EU) No 167/2013, (EU) No 168/2013, (EU) 2018/858, (EU) 2018/1139 and (EU) 2019/2144 and Directives 2014/90/EU, (EU) 2016/797 and (EU) 2020/1828 (Artificial Intelligence Act). (2024). *Official Journal of the European Union*, L series, 2024/1689. https://eur-lex.europa.eu/eli/reg/2024/1689/oj

Renaud, K., Zimmermann, V., Schürmann, T., & Böhm, C. (2021). Exploring cybersecurity-related emotions and finding that they are challenging to measure. *Humanities and Social Sciences Communications*, *8*(1), Article 75. https://doi.org/10.1057/s41599-021-00746-5

Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology*, *39*(6), 1161–1178. https://doi.org/10.1037/h0077714

Sainz, O., Campos, J., García-Ferrero, I., Etxaniz, J., Lopez de Lacalle, O., & Agirre, E. (2023). NLP evaluation in trouble: On the need to measure LLM data contamination for each benchmark. In H. Bouamor, J. Pino, & K. Bali (Eds.), *Findings of the Association for Computational Linguistics: EMNLP 2023* (pp. 10776–10787). Association for Computational Linguistics. https://doi.org/10.18653/v1/2023.findings-emnlp.722

Scherer, K. R. (2005). What are emotions? And how can they be measured? *Social Science Information*, *44*(4), 695–729. https://doi.org/10.1177/0539018405058216

Schröder, S., Morgenroth, T., Kuhl, U., Vaquet, V., & Paaßen, B. (2025). *Large language models do not simulate human psychology* (arXiv:2508.06950). arXiv. https://doi.org/10.48550/arXiv.2508.06950

Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. In S. van der Walt & J. Millman (Eds.), *Proceedings of the 9th Python in Science Conference* (pp. 92–96). SciPy. https://doi.org/10.25080/Majora-92bf1922-011

Shrout, P. E., & Fleiss, J. L. (1979). Intraclass correlations: Uses in assessing rater reliability. *Psychological Bulletin*, *86*(2), 420–428. https://doi.org/10.1037/0033-2909.86.2.420

Slovic, P., Finucane, M. L., Peters, E., & MacGregor, D. G. (2007). The affect heuristic. *European Journal of Operational Research*, *177*(3), 1333–1352. https://doi.org/10.1016/j.ejor.2005.04.006

Smith, C. A., & Ellsworth, P. C. (1985). Patterns of cognitive appraisal in emotion. *Journal of Personality and Social Psychology*, *48*(4), 813–838. https://doi.org/10.1037/0022-3514.48.4.813

Thompson, S. G., & Higgins, J. P. T. (2002). How should meta-regression analyses be undertaken and interpreted? *Statistics in Medicine*, *21*(11), 1559–1573. https://doi.org/10.1002/sim.1187

Tversky, A., & Kahneman, D. (1974). Judgment under uncertainty: Heuristics and biases. *Science*, *185*(4157), 1124–1131. https://doi.org/10.1126/science.185.4157.1124

van den Akker, O. R., Weston, S., Campbell, L., Chopik, B., Damian, R., Davis-Kean, P., Hall, A., Kosie, J., Kruse, E., Olsen, J., Ritchie, S., Valentine, K. D., van 't Veer, A., & Bakker, M. (2021). Preregistration of secondary data analysis: A template and tutorial. *Meta-Psychology*, *5*. https://doi.org/10.15626/MP.2020.2625

van Schaik, P., Renaud, K., Wilson, C., Jansen, J., & Onibokun, J. (2020). Risk as affect: The affect heuristic in cybersecurity. *Computers & Security*, *90*, Article 101651. https://doi.org/10.1016/j.cose.2019.101651

Viechtbauer, W. (2005). Bias and efficiency of meta-analytic variance estimators in the random-effects model. *Journal of Educational and Behavioral Statistics*, *30*(3), 261–293. https://doi.org/10.3102/10769986030003261

Vishwanath, A., Herath, T., Chen, R., Wang, J., & Rao, H. R. (2011). Why do people get phished? Testing individual differences in phishing vulnerability within an integrated, information processing model. *Decision Support Systems*, *51*(3), 576–586. https://doi.org/10.1016/j.dss.2011.03.002

Wang, A., Morgenstern, J., & Dickerson, J. P. (2025). Large language models that replace human participants can harmfully misportray and flatten identity groups. *Nature Machine Intelligence*, *7*(3), 400–411. https://doi.org/10.1038/s42256-025-00986-z

Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, *1*(6), 80–83. https://doi.org/10.2307/3001968

Workman, M. (2008). Wisecrackers: A theory-grounded investigation of phishing and pretext social engineering threats to information security. *Journal of the American Society for Information Science and Technology*, *59*(4), 662–674. https://doi.org/10.1002/asi.20779

Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *Advances in Neural Information Processing Systems*, *36*, 46595–46623. https://doi.org/10.52202/075280-2020
