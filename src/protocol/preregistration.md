# Cognitive Bias Vulnerability Across Emotional States in Cyber-Relevant Decision Contexts

## Elicited Emotion-by-Bias Estimates, a Meta-Analytic Benchmark, and a Prospective Test of Their Agreement with Observed Effects

**Study protocol, working draft v0.4.2 (not registered), 16 December 2026**

Stijn Van Severen<sup>1,2</sup> ([ORCID 0009-0003-9181-966X](https://orcid.org/0009-0003-9181-966X)), Salvatore Lo Bue<sup>2</sup> ([ORCID 0000-0001-7521-3404](https://orcid.org/0000-0001-7521-3404)), Tijl De Bie<sup>1</sup> ([ORCID 0000-0002-2692-7504](https://orcid.org/0000-0002-2692-7504))

<sup>1</sup> AIDA-IDLab, Department of Electronics and Information Systems, Ghent University, Ghent, Belgium<br>
<sup>2</sup> Department of Life Sciences, Royal Military Academy, Brussels, Belgium

Corresponding author: stijn.vanseveren@ugent.be

---

## 0. Administrative information

| Field | Entry |
|-------|-------|
| Status | Working draft v0.4.2, not registered. Phase 1 (development) is partly complete: the family-level development rounds and the first meta-analytic benchmark have been run and their results inspected; the benchmark rerun and the third round of the taxonomy review are complete (Sections 5.1 and 6), the bias-level stage is specified in this version (Sections 5 and 7), and it runs after registration, so that H3 is tested on its matrices (Section 8.4). Section 9 discloses the state of each part. Phase 2 (confirmatory) has not started. |
| Registration target | OSF Registries, as a registration of the associated OSF project (https://osf.io/46tnm), with this file frozen at a named repository commit. Registration precedes every Phase 2 step that generates or inspects data. |
| Study type | Computational elicitation study with five large language models, with a systematic search and meta-analysis of published human experiments as the benchmark. No new human participants and no personal data. |
| Data status | Phase 1: family-level development rounds and first benchmark complete (April to December 2026); benchmark rerun and taxonomy review round 3 in progress; bias-level stage planned to run after registration, with no bias-level score generated apart from the pipeline checks and the batching check (Section 9.1), which are not part of it. Phase 2 not started: no report made public after registration has been searched, coded or forecast. |
| Repository | https://github.com/stvsever/research_paper_on_cognitive_biases_across_emotional_states_cyberrelevant (MIT licence) |
| Funding and competing interests | Funded by the European Research Council (ERC) under the European Union's Horizon Europe research and innovation programme, Advanced Grant VIGILIA (grant agreement No. 101142229). The authors declare no competing interests. |

**Changes after registration.** This file is the source of record. Any departure made after registration is entered in [`methodological_deviations.md`](methodological_deviations.md) in the commit that makes it, with the date, the reason, and whether it was decided before or after the affected result was inspected. Analyses downstream of a change decided after inspection are reported as exploratory. Design changes made before registration are entered in the same log from version 0.4.0 on.

---

## 1. Summary

Transient emotional states change which judgment shortcuts people rely on, and social engineering deliberately manufactures such states (Lerner et al., 2015; Vishwanath et al., 2011; Workman, 2008). No resource maps the full space of emotional states onto the full space of cognitive biases that matter for cyber-relevant decisions, and the empirical literature has examined only a small part of that space. This study builds such a map by structured elicitation from five large language models of five developers, and its central question is how far that map can be trusted.

Phase 1 develops and applies the instruments. A taxonomy of 258 cyber-relevant cognitive biases in 41 clusters and 11 families, documented in the literature by a systematic review (14,662 included sources), is crossed with a lexicon of 239 emotional states. Each of the five models rates the affective components of every state and scores every emotion-by-bias pairing with an Emotion-Conditioned Bias Shift Score (ECBSS), a signed rating of how the state shifts susceptibility to the bias relative to a neutral state. No model has a special role: the map is the five-model mean. A meta-analytic benchmark of human experiments, rebuilt in December 2026 with every effect extracted from full text (468 contrasts in 393 studies), is forecast contrast by contrast by the five models, and the five-model mean of the forecasts is compared with the observed effects. In the family-level development rounds, blind forecasts tracked the 312 independent effects of a first benchmark (*r* = .43 for the five-model mean, *r* = .42 for DeepSeek V4.1 Flash alone). Because Phase 1 was developed iteratively with earlier results in view, every Phase 1 estimate is exploratory.

Phase 2 is the confirmatory part of this protocol. Its main test addresses the strongest alternative explanation of the forecast result, namely that the models recall published findings rather than infer them. The frozen instruments forecast effects from reports first made public after registration, two independent extraction agents code those reports before any forecast is generated, and the forecasts stay sealed until the benchmark closes. A second test asks whether the affective structure found in the family-level development rounds holds in the bias-level matrix of each of the five models, which is generated after registration.

---

## 2. Background and rationale

### 2.1 Emotion as a moderator of cyber-relevant judgment

Dual-process accounts attribute cognitive biases to heuristic processing, which gains ground under time pressure, cognitive load and physiological activation (Evans, 2008; Tversky & Kahneman, 1974). Research on appraisal tendencies adds that the specific emotion matters beyond its valence. Fear and anger are both unpleasant, yet fear raises and anger lowers estimates of risk (Lerner & Keltner, 2000, 2001), and affective reactions can substitute for deliberate evaluation altogether (Forgas, 1995; Loewenstein et al., 2001; Slovic et al., 2007). Security behaviour shows the same dependence: urgency cues reduce the elaboration of phishing messages, and affect shapes the perception of cyber risk (van Schaik et al., 2020; Vishwanath et al., 2011; Workman, 2008). The evidence remains fragmented across paradigms, however, and emotion is rarely measured with the differentiation that appraisal theory implies (Alsharida et al., 2023; Renaud et al., 2021).

This study therefore describes each emotional state both by its label and by five affective components, abbreviated V-A-C-U-S: valence and arousal (Russell, 1980), appraisals of control and uncertainty (Smith & Ellsworth, 1985), and social orientation. The components beyond valence and arousal are included because two dimensions do not suffice to separate emotional states (Fontaine et al., 2007; Scherer, 2005).

### 2.2 Elicitation as an instrument that must be validated

Language models produce structured judgments at a scale that no survey can reach (Argyle et al., 2023; Zheng et al., 2023). Using those judgments as evidence about human psychology is contested, because they reflect training data rather than sampled behaviour, depend on prompt wording, and can misrepresent the populations they are taken to stand for (Abdurahman et al., 2024; Bisbee et al., 2024; Dillion et al., 2023; Harding et al., 2024; Schröder et al., 2025; Wang et al., 2025). The defensible position is to treat an elicited quantity as a measurement whose agreement with an external benchmark on the quantity of interest is an empirical question (Hullman et al., 2026). Agreement between models from different developers adds a second check, because it indicates whether a judgment reflects a representation shared by independently trained models rather than the idiosyncrasy of one model. The map is therefore elicited from five models, and their mean is analysed.

Two developments make the external question answerable here. Forecasts of study outcomes can be scored against what the studies actually report (DellaVigna et al., 2019), and language models have forecast the results of social-science and neuroscience experiments with considerable accuracy (Ashokkumar et al., 2026; Luo et al., 2025). The same work raises the standard objection to any such forecast: a model trained on the literature may retrieve a published result instead of inferring it (Sainz et al., 2023). Phase 2 is built to rule that explanation in or out.

### 2.3 Definitions

**Cyber-relevant decision context.** A judgment or decision made in a digitally mediated environment in which adversaries, platforms or automated systems can exploit or shape it. The definition covers security and privacy behaviour, fraud and social engineering, information integrity and influence operations, online persuasion and choice architecture, and human-automation and AI interaction. It is used in the taxonomy review (Section 5.1) and in every bias-level prompt (Sections 5.3 and 5.6).

**Emotion-Conditioned Bias Shift Score (ECBSS).** A signed integer from −1000 to +1000 (the rubric) expressing how being in an emotional state changes the likelihood of bias-consistent responding for one cognitive bias, relative to the same person in an affectively neutral state, in a cyber-relevant judgment or decision. Positive values denote amplification and negative values attenuation. The family-level development instrument (Section 5.3) scored bias families instead of single biases.

**Five-model mean.** The mean, item by item, of the scores of the five models of Section 5.4. The map, the component ratings, the sensitivity weights and the forecasts that are analysed are five-model means, and each model is also reported alone.

**Emotion block.** One of 35 coding categories for emotion constructs as they appear in the empirical literature (for example, fear and anxiety, calm and relaxation, or unspecified negative affect), each linked to a fixed set of terms in the frozen lexicon. Blocks are distinct from the 25 emotion-construct groups of the search (Section 6.2) and from the six emotion clusters obtained by *k*-means (Section 7.1).

**Bias-consistent pole.** For an empirical contrast, the direction on the outcome measure that counts as bias-consistent responding (for example, steeper delay discounting). The extraction and the forecasts share this sign convention, so that a positive effect always denotes amplification.

**Independent effect.** One harmonised effect per study, bias family and emotion block, obtained by combining the dependent contrasts within that combination (Borenstein et al., 2009). In the enlarged benchmark, the family of a contrast follows from the biases onto which it is mapped (Section 7.5). The analyses of the benchmark treat independent effects as independent units, except the bias-level analysis of Section 7.5, whose unit is the contrast.

**Per-contrast forecast (F).** The five-model mean of blind forecasts of the Hedges' *g* that a coded contrast reported, given the design as the authors ran it and nothing about the result (Section 5.5).

---

## 3. Research questions and hypotheses

### 3.1 Research questions

- **RQ1.** Do emotional states systematically shift susceptibility to cyber-relevant cognitive biases?
- **RQ2.** Which affective components (valence, arousal, control, uncertainty, social orientation) predict amplification or attenuation?
- **RQ3.** Do clusters of emotional states produce qualitatively different vulnerability profiles across the bias taxonomy?
- **RQ4.** Does the five-component account explain more variance than a valence-only account?
- **RQ5.** How closely do the models' elicited forecasts recover effect sizes observed in human experiments?
- **RQ6.** Does the affective structure of the elicited map replicate across model families?

Phase 1 addresses RQ1 to RQ5, and RQ6 in the family-level matrices of the five models; all of its answers are exploratory (Section 9). Phase 2 tests RQ5 through H1 and H2, and RQ6 through H3 in the bias-level matrices of the five models, with confirmatory status.

### 3.2 Confirmatory hypotheses (Phase 2)

Each hypothesis states a prediction derived from Phase 1 and is tested on data that did not exist, or had not been inspected, when the prediction was fixed. The Phase 1 reference values of H1 and H2 are taken from the enlarged benchmark and are entered before registration, and the values of the family-level development rounds are given for orientation. The prediction of H3 is taken from the family-level development rounds, because the bias-level matrices on which it is tested are generated after registration.

**H1. Prospective agreement with the observed effects.** Across independent effects from reports first made public after registration, the per-contrast forecast F correlates positively with the observed Hedges' *g*. On the enlarged Phase 1 benchmark the correlation is *r* = [value]. On the first benchmark, the five-model mean of the development forecasts (each model's mean over three administrations) gave *r* = .43 over 312 effects, and DeepSeek V4.1 Flash alone *r* = .42. The expected value is lower, about *r* = .30, because Phase 1 was developed iteratively and may include recall.

**H2. Accuracy against uninformed baselines.** On the same effects, F has a lower absolute error than both a constant predictor and a family predictor, each fixed from Phase 1 (Section 8.3). On the enlarged Phase 1 benchmark these baselines give mean absolute errors of [value] and [value], against [value] for F. On the first benchmark (312 effects) they gave 0.427 and 0.417, against 0.382 for the forecast of DeepSeek V4.1 Flash (*d*<sub>z</sub> = 0.14 and 0.11, in sample) and 0.383 for the five-model mean of the development forecasts.

**H3. Structure across the five models.** In the bias-level matrix of each of the five models (DeepSeek V4.1 Flash, Claude Haiku 5.5, GPT-6 Luna, Muse Ember and GLM-5.3 Flash), analysed separately with the nested mixed model of Section 7.1 (a random intercept for emotional state crossed with nested random intercepts for family, cluster within family and bias within cluster, with the components on the scale used there; Section 8.4), the arousal coefficient is positive and the control coefficient negative. The prediction is derived from the Phase 1 family-level administrations: arousal amplified and control attenuated in each of the five models with its own component ratings, and for DeepSeek V4.1 Flash, arousal was the strongest amplifier (β = +258.0; standardised β* = +0.37) and control, in standardised units, the strongest attenuator (β = −162.7; β* = −0.27). H3 is confirmatory because the bias-level matrices are generated after registration.

### 3.3 Exploratory analyses

Phase 2 also reports the exploratory analyses specified in Section 8.8:

- agreement with the observed effects between and within bias families (Section 7.3), on the prospective effects and on the combined benchmark;
- a design-only baseline;
- whether agreement differs between contrasts the models can and cannot identify;
- the coverage of each model's 80% prediction intervals, raw and rescaled;
- the reliability of the Phase 1 extraction.

---

## 4. Design overview

| Phase | Block | Content | Status |
|-------|-------|---------|--------|
| 1 | Taxonomy and lexicon | Systematic review in three rounds, taxonomy, emotion lexicon (Sections 5.1 and 5.2) | Complete (258 biases, 41 clusters, 11 families); lexicon frozen |
| 1 | Family-level development rounds | Component ratings, the family-level ECBSS matrix (239 × 11) and per-contrast forecasts of the first benchmark by the five models; analyses of the family-level map | Complete, exploratory |
| 1 | Bias-level elicitation | Component ratings, the bias-level ECBSS matrix, the retest subsample, the component retest and the sensitivity weights, by the five models (Sections 5.2 to 5.6) | Planned; runs after registration (Section 8.4) and after the principal investigator's approval |
| 1 | Analysis of the map | RQ1 to RQ4 on the five-model mean (Section 7.1) | Planned after registration, exploratory |
| 1 | Meta-analytic benchmark | First benchmark (316 contrasts); rerun with a refreshed search, full text for every screened-in record and extraction from full text (Section 6) | First benchmark complete; rerun in progress |
| 1 | Agreement with the observed effects | Five-model forecasts of the enlarged benchmark (Sections 5.5, 7.2 and 7.3); agreement of the bias-level map (Section 7.5) | Planned, exploratory; the bias-level part after registration |
| 1 | Reliability | Retest subsample, component retest and agreement between the five models (Section 7.4) | Planned; the bias-level parts after registration |
| 2 | Prospective benchmark | The frozen procedures of Section 6, applied to reports made public after registration | Not started |
| 2 | Forecasts and tests | The frozen instruments of Sections 5.5 and 7; H1 and H2 | Not started |
| 2 | Structure across the five models | The mixed model of Section 7.1 fitted separately to the bias-level matrix of each of the five models; H3 (Section 8.4) | Not started |

Every procedure is a script in the repository. The meta-analytic stages write to `src/review_stages/18_meta_analytic_calibration/outputs/`; the family-level development rounds to `src/review_stages/22_full_rescore/` and `src/review_stages/analysis_outputs/`; the bias-level stage, its analysis and the agreement analysis of the bias-level map to `src/review_stages/23_leaf_rescore/`; and the taxonomy review to `src/review_stages/21_taxonomy_review_round2/` and `src/review_stages/24_taxonomy_review_round3/`. Every prompt and extraction protocol is collected in `docs/prompts/`. The instruments and procedures of Sections 5 to 7 are frozen as implemented at registration, and Section 8 states how Phase 2 uses and, where Phase 1 was deficient, replaces them.

---

## 5. Instruments

### 5.1 Bias taxonomy

The taxonomy is a three-level, mechanism-based hierarchy: 11 families, each anchored to a distinct cognitive processing domain; clusters of biases that share a mechanism within a family; and the individual cognitive biases. It was constructed through a systematic review reported in the PRISMA 2020 format (Page et al., 2021), in which constructs are identified from included sources and established bias catalogues and organised by mechanism. A construct is in scope when it bears on a judgment or decision in a cyber-relevant decision context as defined in Section 2.3. The review is implemented as scripts in `src/taxonomy_review/`.

**Rounds 1 and 2.** Records were identified in eight bibliographic databases (PsycINFO, Web of Science, the ACM Digital Library and IEEE Xplore, 716 records; OpenAlex, Semantic Scholar, Crossref and Europe PMC, 75,545 records) and by citation tracing (63 records). After removal of 12,009 duplicates, 64,315 records were screened on title and abstract against explicit exclusion rules, and 39,935 were excluded. The 24,380 reports that passed screening were assessed on the title and abstract, using the full text where it was retrieved; named bias constructs were extracted with a language model and retained only if the name appeared verbatim in the title or abstract. After 11,094 reports were excluded or not assessed, 13,286 sources were included, with 20,587 verified construct mentions. Every candidate construct named in at least two independent sources (without a shared author; 158 candidates) was reviewed against the hierarchy. A construct became a bias of the taxonomy only if it was a recognised, named construct that bore on cyber-relevant judgment and was not a synonym, sub-variant or umbrella term of another bias, and a cluster was formed only when at least three biases shared a mechanism that no other cluster covered. The resulting taxonomy of 241 biases in 41 clusters was adopted on 12 December 2026.

**Round 3** (`src/review_stages/24_taxonomy_review_round3/`). In the third round the review itself supplies the evidence for every bias, under the one definition of cyber relevance of Section 2.3:

- **Search.** The search is not seeded with the biases of the taxonomy. Twenty-two generic bias and heuristic terms and 381 named constructs from established bias catalogues (among them the Wikipedia list of cognitive biases in two pinned revisions, the August 2016 revision being the one from which the Cognitive Bias Codex was compiled, and published catalogues for visual judgment, decision support, risk analysis, social influence and online credibility, listed with their sources in `src/taxonomy_review/terms.py`) are crossed with 13 context blocks that cover the definition: ten security and online blocks, plus influence operations and information manipulation, social media and online platforms, and online persuasion, advertising and dark patterns. The queries run in OpenAlex, Europe PMC, Crossref and Semantic Scholar, and requests carry a generic client name and no contact data.
- **Screening.** Records are deduplicated on DOI and normalised title, missing abstracts are sought by DOI, and deterministic title-and-abstract rules are applied, with one logged reason per exclusion. A record must name a specific construct: a multi-word named construct of a catalogue or of the taxonomy, or a term of the form '<word> bias', '<word> heuristic', '<word> effect', '<word> fallacy' or '<word> illusion'. Records that name only single-word construct terms (for example 'conformity'), only trait, state or theory terms, or only generic bias terms are excluded. In a sample of 389 such records assessed in full by the extraction agents, 8% were includable and they yielded 0.17 verified constructs per record, against 39% and 1.11 for records naming a multi-word construct.
- **Assessment and extraction.** Every screened-in record with an abstract is assessed. Extraction agents (Claude Haiku 5.5) follow a written protocol (`src/taxonomy_review/EXTRACTION_PROTOCOL.md`): from the title and abstract only, they judge whether the record concerns human judgment, its setting under the definition of cyber relevance, and its source type, and they extract every named bias, heuristic, judgment effect, fallacy, illusion or principle of social influence with a verbatim span, the source's own definition where it gives one, and a short neutral gloss. A construct is kept only when its span is found verbatim in the title or abstract. A record is included when it concerns human judgment in a cyber-relevant setting, reports an empirical study or a review, and names at least one verified construct.
- **Snowball rounds.** Extracted names that have not been searched become the queries of a further round, which is run whenever the previous round added more than 5% new constructs.
- **Documentation of the existing biases.** All 241 biases are kept, with their 41 clusters and 11 families, and each is documented in the literature: named in an included source of the review or, failing that, in an established bias catalogue. The evidence for every bias (included sources of rounds 2 and 3, catalogues and examples) is released with the taxonomy.
- **Additions.** A further construct is added when it is a recognised, named construct, named in at least two independent included sources (without a shared author), and is not a synonym, sub-variant or umbrella term of an existing bias. Candidates are adjudicated, and each addition is placed in the best-fitting existing family and cluster; a new cluster within a family is formed only when at least three additions share a mechanism that no existing cluster covers. Each addition receives a one-sentence definition.

Round 3 identified 202,242 records; after deduplication 183,818 were screened, 27,046 passed the screening rules and 13,483 named a specific construct; of these, 13,443 were assessed and 4,354 sources were included, with 6,383 verified construct mentions. Across the three rounds, 14,662 sources were included (sources included in more than one round counted once). Of 131 candidate constructs named by at least two independent included sources, 17 were added, 5 were merged into those additions, and 109 were adjudicated as synonyms (24), sub-variants (33) or umbrella terms (15) of existing biases, or as no judgment bias or outside the scope (37); every decision and its reason is in `src/taxonomy_review/adjudication/round3_adjudication.csv`. No new cluster was needed. The 11 families and their descriptions are held fixed throughout the review.

The adopted taxonomy (16 December 2026) holds 258 biases in 41 clusters and 11 families: Evidence and Belief (52 biases), Risk and Probability (29), Social and Authority (29), Self-Assessment (27), Attention and Salience (24), Trust and Credibility (20), Temporal and Commitment (20), Interface and Automation (20), Memory and Source (19), Privacy and Disclosure (9), and Affect and Mood (9). The 17 additions are the curiosity gap effect, selective perception, the correlation-causation fallacy, the jumping-to-conclusions bias, the saying-is-believing effect, the IKEA effect, the zero-price effect, probability matching, regret aversion, the snob effect, the unity principle, distinction bias, the out-of-the-loop effect, pro-innovation bias, selective adherence, the control paradox and emotional reasoning. The bias-level instruments (Sections 5.3 and 5.6) present each bias with a one-sentence definition (`src/ontologies/taxonomy/leaf_definitions.json`) and never show its family or cluster; the family-level development instrument presented only the 11 family names and their descriptions of two to three sentences.

### 5.2 Emotion lexicon and affective components

The lexicon contains 239 unique emotion terms (`src/ontologies/emotions/emotional_states.txt`). Its sources and selection rules are not archived, so it is a fixed instrument whose construction is described rather than re-executable.

Each term is rated on five bipolar components, each scored from 0 (the first pole named below) to 1000 (the second pole), with 500 as the neutral midpoint: valence, from negative to positive; arousal, from low to high activation; control, from low to high coping potential and agency; uncertainty, from expected or certain to uncertain or unpredictable; and social orientation, from self-oriented to other-oriented. The prompt asks for the prototypical experience of the state, gives anchored bands (for example, 800 to 949 "clearly and strongly", 480 to 519 "neutral or not applicable"), and forbids rounding to multiples of 100. Ratings are stored as signed scores, 2 × rating − 1000, so each component runs from −1000 to +1000.

Every term is rated by each of the five models (Section 5.4) with the settings of the development rounds: by DeepSeek V4.1 Flash with the probability-weighted readout at temperature 0, and by each of the other four models as the mean of five independent samples. Every model rates the lexicon twice (Section 7.4), and the second administration repeats exactly the settings of the first, so that the two administrations are comparable; a model's component score is the mean of its two administrations, and the component scores analysed are the five-model means. The component prompt does not mention the cyber context, so the ratings of the development rounds are reused: both administrations of DeepSeek V4.1 Flash and the first administration of each other model.

### 5.3 ECBSS elicitation

Every emotional state is scored against every bias of the taxonomy by each of the five models: 239 × 258 = 61,662 cells per model (`src/reliability/09_leaf_rescore.py`, `src/reliability/settings/leaf_rescore.yaml`). The taxonomy file is a setting of the run, and the number of biases is free.

- **System prompt.** It defines a cyber-relevant decision context as in Section 2.3, defines the scale against an affectively neutral baseline, and gives anchored bands: magnitudes of 100 to 299 are small but real, 300 to 599 moderate, 600 to 899 strong, and 900 to 1000 near-deterministic, mirrored for attenuation, and −99 to +99 counts as no material change. It asks for intermediate values rather than multiples of 100, grounds the judgment in appraisal and dual-process theory, and states that amplification is not the default.
- **User prompt.** It names the emotional state once and states that a person in that state is making a cyber-relevant judgment or decision, to be compared with the same person in an affectively neutral state facing the same judgment or decision. It lists the biases of one batch, each with its label and one-sentence definition under a neutral item code (`i01` to at most `i20`). Family and cluster are never shown, so that no bias is scored by analogy with its family. One instruction asks for each bias to be rated on its own against the neutral baseline, not relative to the other items. The answer is JSON with one signed integer per item and no rationale.
- **Batches.** At most 20 biases per call: the 258 biases form 13 batches (eleven of 20 and two of 19). For every model, pass and emotional state, a fresh permutation of all biases is drawn and cut into the batches, seeded with the first eight bytes of the SHA-256 of the stage seed (20261213), the model, the pass tag and the state. Families are therefore mixed within batches, and batch composition and position vary across states, passes and models. Batch, position, batch size, item code, call and serving provider are stored with every cell, so order and batch effects are estimable. The batch size was checked before the run (`src/reliability/12_batching_check.py`; outputs in `src/review_stages/23_leaf_rescore/batching_check/`; cost USD 0.13). In a seeded sample of 20 emotional states × 19 biases, scored by DeepSeek V4.1 Flash and GLM-5.3 Flash at temperature 0 in a batch of 19, in the same batch in a second order, in batches of at most five, and with one bias per call, agreement with one-bias-per-call scoring was *r* = .72 and .78 for batches of 19 and *r* = .73 and .82 for batches of at most five, while two orders of the same batch agreed at *r* = .88 and .84. The context effect is therefore mostly unsystematic and is not reduced materially by smaller batches, and the fresh randomisation of batch membership and order per emotional state, model and pass turns it into random error that the five-model mean averages.
- **Instrument version.** One hash covers the prompts, the batch limit, the number of batches and every label and definition, and it is part of every cache identifier, so that an edited definition, taxonomy, prompt, seed or batch size never reuses an earlier answer.
- **Family-level development instrument.** The development rounds used a family-level version: one call per emotion-by-family cell (239 × 11 = 2,629 cells), with a system prompt that named five security contexts (phishing detection, software installation, trust assessment of digital communications, responses to security alerts, and access control) instead of the definition of Section 2.3, a user prompt with the family name and its description, and a JSON answer with the ECBSS, a direction label, a confidence value from 0 to 100 and a two-sentence mechanism. Apart from the context and the unit, its system prompt is the one above. Its matrices (Stage 22) serve as the family-level reference in Sections 7.1 and 7.5.

### 5.4 Elicitation settings

| Setting | Value |
|---------|-------|
| Models | Five models from five developers, the five models of the authors' LLM-assisted scoping review: `deepseek/deepseek-v4.1-flash` (DeepSeek V4.1 Flash; DeepSeek-AI, 2026), `anthropic/claude-haiku-5.5` (Claude Haiku 5.5; Anthropic), `openai/gpt-6-luna` (GPT-6 Luna; OpenAI), `meta/muse-ember` (Muse Ember; Meta) and `z-ai/glm-5.3-flash` (GLM-5.3 Flash; Z.ai). No model has a special role: each rates the components, scores the complete matrix, rates the sensitivity weights and forecasts every contrast, and every analysis uses the five-model mean and reports each model alone. |
| Route | The OpenRouter chat-completions API, with one pinned provider per model and task, logged for every call; 8-bit weights or better for open-weight models; no data collection; a per-request price ceiling (`src/reliability/settings/leaf_rescore.yaml`, `src/reliability/settings/full_rescore.yaml`). Scoring: DeepSeek V4.1 Flash on Cohere (fp8, top-20 log-probabilities), Claude Haiku 5.5 on Anthropic, GPT-6 Luna on OpenAI (flex tier), Muse Ember on Meta and GLM-5.3 Flash on Z.ai (fp8). Forecasts: DeepSeek V4.1 Flash on DeepInfra (fp8), the other models on their scoring providers. |
| Readout | DeepSeek V4.1 Flash: the probability-weighted readout. Asked for an integer at temperature 0, a model states a single value from a coarse grid (25 distinct values over the 2,629 cells of one family-level administration). The 20 most probable alternatives of every generated token are therefore requested; because the tokenizer writes any number of up to three digits as one token, the token that carries a score also carries the model's distribution over candidate values. The score is the stated sign times the probability-weighted mean magnitude over the numeric candidates (the probability-weighted rating of Liu et al., 2023), and the probability of the stated sign is kept as a confidence index. A call is accepted only when every item code appears exactly once, the readout finds one value per item, and every read value equals the stated value; otherwise it is retried. Values are mapped to biases by item code. The other four models return no usable log-probabilities (the tokenizer of GLM-5.3 Flash splits numbers). Muse Ember and GLM-5.3 Flash score every cell in one call at temperature 0, and the cell score is the stated value. Claude Haiku 5.5 and GPT-6 Luna, the sampled models, accept no temperature parameter on any endpoint (Decoding, below): each scores every cell five times, every sample from its own call with its own randomised batching, and the cell score is the sign-conditioned mean, that is, the modal sign (zero counted as non-negative) times the mean of the samples on that side, which estimates the model's expected answer; the plain mean, the standard deviation and all samples are stored. Sensitivity weights are read in the same way. Component ratings keep the settings of their first administration in the development rounds (Section 5.2): for each model other than DeepSeek V4.1 Flash, the component score of an administration is the mean of five samples. |
| Decoding | Every model is run deterministically where its endpoint allows it, with JSON output. DeepSeek V4.1 Flash: the probability-weighted readout at temperature 0 for every call (cells, component ratings and sensitivity weights), with reasoning disabled. Muse Ember and GLM-5.3 Flash: every cell and every sensitivity weight scored in one call at temperature 0, with minimal reasoning effort, because their reasoning cannot be disabled. Claude Haiku 5.5 and GPT-6 Luna: no endpoint of either model accepts a temperature parameter (checked on 15 December 2026), so both run at the provider default with reasoning disabled, and the mean of five calls estimates the model's expected answer. Lower temperatures make repeated annotations more consistent without lowering their accuracy (Gilardi et al., 2023), and accuracy in problem solving does not change materially between temperatures 0 and 1 (Renze & Guven, 2024); the readout restores the resolution that a single stated value lacks at temperature 0. The component ratings repeat the settings of their first administration (Section 5.2), in which Muse Ember and GLM-5.3 Flash were sampled at temperature 1. These differences are part of what the agreement between the models tests (Section 7.4). |
| Failure handling | Up to six attempts per call with jittered exponential back-off, longer after rate limits and server errors; items that still fail are retried in up to two further passes, and their number is logged. Every finished item is cached as soon as it is returned, so an interrupted run resumes without repeating paid calls, and a spend cap, kept in a per-call ledger, holds over restarts. Retried calls are included in the call and cost figures below. |
| Execution | The five models run in parallel, each with its own pools of 24 to 48 parallel workers. |
| Planned calls and cost | At the live prices of 16 December 2026 and 258 biases (`src/review_stages/23_leaf_rescore/plan/cost_table.md`), the bias-level stage comprises the matrix (3,107 calls each for DeepSeek V4.1 Flash, Muse Ember and GLM-5.3 Flash, and 15,535 for each sampled model), the retest subsample (239 and 1,195 calls), the component retest (1,195 calls for each model other than DeepSeek V4.1 Flash) and the sensitivity weights (13 and 65 calls), planned at USD 14.44, or USD 17.32 with a 20% margin for retries, repairs and price changes. The forecasts and the mapping of the 468 benchmark contrasts are planned at USD 3.67 (USD 4.40 with the margin). With the smoke tests the total is USD 18.13, or USD 21.75 with the margin, within the cap of USD 50. |
| Spending cap and approval | A hard cap of USD 50 covers the bias-level stage, the smoke tests (USD 0.03 spent) and a reservation for the forecasts and mapping of 1,000 contrasts (USD 9.29 with the margin); at that size the plan commits USD 26.57. The run does not start when the plan exceeds the cap, its own spend cap keeps the benchmark reservation, and it starts only after the principal investigator's approval. |
| Family-level development rounds (Stage 22) | Exploratory; run on 12 December 2026. All five models scored the complete family-level instrument: the V-A-C-U-S ratings of all 239 emotional states and all 2,629 cells. DeepSeek V4.1 Flash ran two administrations concurrently (under two minutes): 2,881 billed calls per administration (2,629 cells, 11 family sensitivity profiles and 241 component-rating calls; four retried rating calls cannot be assigned to one administration), USD 0.166 per administration (5,762 calls and USD 0.332 in total), with no failed call and no repair. Each model forecast the 316 contrasts of the first benchmark three times in the deliberative form, and DeepSeek V4.1 Flash also once in each of two further generation regimes that are not part of this design. An estimator check compared the five-sample estimate with the readout on 132 cells of DeepSeek V4.1 Flash. |
| Phase 2 models (H3) | The five models above. Their bias-level matrices are generated after registration with the settings of this section, and H3 is tested in each of them (Section 8.4). Exact snapshot identifiers, providers and access dates are fixed at registration (Section 12). |

### 5.5 Per-contrast forecast instrument

The per-contrast forecast is one call per coded contrast and model. The prompt shows only these fields: the emotional state and how it was established; the comparison condition; the outcome as measured and the definition of the bias; the bias-consistent pole; the design; the analysed sample size, with group sizes where reported; the type of statistic the authors reported; and whether the study is set in a cyber or online-deception context. Title, authors, year, identifiers, statistic values, *p*-values and the observed direction are never shown.

The system prompt defines the target as the harmonised, small-sample-corrected Hedges' *g* on the between-subjects metric. It gives the conversions from *r*, β, partial η², *F*(1, df), odds ratios, paired *t* and means, with worked values for *r*, partial η² and odds ratios (independent *t* has no row), and it instructs the model that statistics converted through a correlation yield larger *g*. The prompt fixes the sign convention relative to the stated pole and supplies magnitude bands by design type (for example, 0.35 to 0.55 for a brief between-subjects induction with a direct outcome; 0.08 to 0.25 when *N* exceeds 1,000). The response lists, in order: a mechanism statement, ratings of manipulation strength and outcome directness (1 to 5), an anchor band, the probability that the published sign is positive, the forecast *g* to two decimals, and an 80% prediction interval.

Each of the five models forecasts every contrast once, with reasoning enabled (at low effort for the two models whose reasoning is set by effort) and at temperature 0 where the endpoint accepts the parameter (one call per model; Claude Haiku 5.5 and GPT-6 Luna at the provider default); calls follow the failure handling of Section 5.4. F is the mean of the five forecasts; when forecasts are still missing after the failure handling, F is formed as specified in Section 8.9. The development rounds administered the forecast three times per model and used two further generation regimes for DeepSeek V4.1 Flash; neither is part of this design. At the prices of 15 December 2026, one forecast by each of the five models costs USD 0.47 per 100 contrasts.

### 5.6 Sensitivity weights and analytical benchmark

For every bias, each model rates how each affective component modulates susceptibility when a person makes a cyber-relevant judgment or decision (Section 2.3): the effect of increasing the component, with the other four held fixed, on an integer scale from −100 to +100, with anchors at 80 to 100 for a dominant driver, 45 to 79 for a substantial driver, 15 to 44 for a modest influence and 1 to 14 for a marginal one, mirrored for attenuation. The biases are batched, randomised and coded as in Section 5.3 (13 calls per pass with 258 biases), the answer is JSON with five integers per item and no rationale, and every call is checked like a matrix call. The weights of DeepSeek V4.1 Flash are read out at temperature 0, those of Muse Ember and GLM-5.3 Flash are the values stated in one call at temperature 0, and each weight of Claude Haiku 5.5 and GPT-6 Luna is the sign-conditioned mean of five calls.

Combining the component profile of an emotional state with the weights of a bias gives an analytical prediction, which serves for comparison only:

*Ê*(*e*, *l*) = Σ<sub>*d*</sub> *c*<sub>*e,d*</sub> · *w̃*<sub>*l,d*</sub>, with *w̃*<sub>*l,d*</sub> = *w*<sub>*l,d*</sub> / Σ<sub>*d′*</sub> |*w*<sub>*l,d′*</sub>|,

where *c*<sub>*e,d*</sub> is the score of state *e* on component *d* ∈ {V, A, C, U, S} and *w̃*<sub>*l,d*</sub> the L1-normalised weight of bias *l* on that component; the prediction is clipped to [−1000, +1000]. It is formed per model from its own components and weights, and for the five-model mean as the mean of the five predictions (and, as a sensitivity analysis, from the mean components and mean weights). The development rounds elicited the corresponding weights for the 11 families.

---

## 6. Meta-analytic benchmark

This section describes the benchmark as rebuilt in December 2026. The first benchmark (August to December 2026) was coded by hand by one coder from evidence packets: 459 reports were assessed and 316 contrasts from 298 studies were coded (158,248 participants, 2006 to 2026), and the table went through two audits, documented row by row in `src/meta_analysis/data/extraction_changelog.md`. The rerun refreshes the search through December 2026 and adds a bias-level recall layer, seeks open-access full text for every screened-in record, and extracts every effect from full text by extraction agents that follow a written protocol. It writes a new extraction table, which forms the enlarged benchmark; the first table and its rejection log are kept as frozen copies. Harmonisation and synthesis are unchanged. The pipeline is `src/meta_analysis/`, and no request to a bibliographic or full-text service carries contact data: requests carry a generic client name and no address, mailto or e-mail parameter.

### 6.1 Eligibility

A contrast is eligible when all of the following hold:

1. The participants are human (not animals, simulated agents or language models), and the study is not a stimulus-norming or validation study.
2. An affective state of the person who makes the judgment is the predictor: induced (an emotion, mood, affect or stress induction compared with a neutral or other condition) or measured as a current or recent state (a self-report or physiological measure).
3. The outcome is that person's own judgment, choice or bias measure, and it instantiates a named cognitive bias or heuristic.
4. The full text gives a statistic that isolates the focal contrast and can be converted to Hedges' *g*, together with the sample size.

Non-significant estimates are retained whenever their direction is unambiguous; a non-significant contrast whose direction the report does not give is excluded, and a direction is never inferred from the hypothesis. The following are not eligible:

- the emotional content of stimuli when the participant's own state is neither manipulated nor measured;
- stable traits or dispositions, and diagnostic group membership;
- the state of a person other than the decision maker;
- non-affective manipulations (for example sleep, drugs, brain stimulation, or cognitive load or time pressure alone);
- designs in which affect is the outcome rather than the predictor;
- reports that give only manipulation-check statistics, and outcomes without a bias interpretation (physiological or neural measures, or accuracy or reaction time alone);
- a *p*-value alone, an omnibus *F* with more than one numerator degree of freedom, interactions with a participant moderator, three-way interaction terms, mediation or indirect effects, analyses of classifier attributions, and statistics quoted from other studies;
- reviews, meta-analyses, protocols, commentaries and duplicate reports.

Disclosure counts as a bias outcome only for disclosure through public or networked channels.

### 6.2 Information sources and search

The search uses 305 Boolean queries in three blocks and a bias-level recall layer:

- a grid of 275 queries that crosses 25 emotion-construct groups with phrase sets for the 11 bias families;
- 10 cyber-context queries;
- 20 family-agnostic paradigm queries, which retrieve emotion-to-judgment studies that name the manipulation and the outcome but no bias construct;
- the recall layer: blocks of 6 to 10 bias terms that together cover every bias of the taxonomy (its name, standard aliases and plural variants) and the constructs of established bias catalogues, each block combined with an emotion block and a design block (`experiment*`, `induc*`, `manipulat*`, `random*`) and run on Europe PMC titles and abstracts; Crossref, which has no Boolean operators, receives one relevance query per bias term with the anchor word "emotion".

The first search (22 August 2026) ran the 305 queries against three sources. Europe PMC (Ferguson et al., 2021) was restricted to records with an abstract and capped at 700 records per query. Crossref was capped at 100 records per query. OpenAlex (Priem et al., 2022) was restricted to articles with an abstract and returned 100 records per query for each of two orderings (citation count and relevance); its queries ran sequentially, and it was disabled for the rest of the run after 12 consecutive rate-limit responses. The first search returned 183,519 records; OpenAlex stopped after 50 queries.

The refreshed search (15 December 2026) re-runs the 305 queries on Europe PMC and Crossref with the run date as the upper date bound and no lower bound, and adds the recall layer. Europe PMC returns up to 2,000 records per query in relevance order, and every query whose hit count exceeds that cap is repeated for an update window (records published since 1 July 2026 or indexed since 1 August 2026, up to 5,000 records), so that records added since the first search are retrieved even when the full-range query reaches its cap. Crossref returns up to 100 records per query, for the full range and for the update window, and only records with an abstract. The recall layer returns up to 2,000 records per Europe PMC query and 50 per Crossref query. Abstracts missing from every harvested copy of a record are sought by DOI in OpenAlex when the title names both an affective state and a bias construct or a judgment outcome. The records of both searches are pooled, every query is logged with its hit count, and no language filter is applied. The refreshed search returned 504,713 records (453,259 from the refreshed grid, 51,046 from the recall layer and 408 recovered abstracts); pooled with the first search, 688,232 records were identified.

### 6.3 Screening

Records without a title key or with an abstract shorter than 120 characters are dropped. The remainder are deduplicated on DOI, or on the normalised title when no DOI exists, and receive content-addressed identifiers. Each unique record is then scored by a deterministic, weighted rule set, which adds capped terms for seven kinds of evidence:

- the emotion blocks and bias families detected by construct lexicons, including a 333-term bias lexicon, which since 15 December 2026 also recognises every bias of the taxonomy (name, standard aliases and plural variants) and the catalogue constructs of the recall layer, matched on word boundaries (names of traits, states and thinking styles excluded);
- design, statistical and human-participant markers;
- title matches;
- cyber context;
- citations;
- predictor markers;
- matches to ten regular expressions for the core emotion-to-judgment paradigm.

Penalties apply to non-primary genres, non-human subjects, off-target senses of "bias", and affect measured as an outcome. A record passes only if all of the following hold:

- it registers at least one emotion construct and one bias construct or, when it names no bias construct, its title or abstract states an emotion manipulation or induction (or emotion-versus-neutral conditions) and a judgment, choice, evaluation or decision outcome (a relaxation adopted on 15 December 2026 after a spot-check of screening decisions);
- it carries a design or human-participant marker;
- it contains no non-primary-genre or non-human-subject term;
- it contains no off-target sense of "bias", unless a bias term appears in the title;
- it does not have two or more affect-as-outcome markers without a predictor marker;
- it scores at least 6.0.

Both extensions of 15 December 2026 can be switched off, so that their effect on the pool is auditable. In the first search, 70,600 unique records were screened and 14,703 passed; in the pooled records of both searches, 201,158 unique records were screened and 37,051 passed.

### 6.4 Full-text acquisition and evidence packets

Open-access full text is sought for every record that passes screening, through four routes in order of text quality: Europe PMC full-text XML, PubMed Central through NCBI efetch, and the PDF and then the HTML landing page of an open-access location found by a single-work OpenAlex look-up by DOI. The first text of at least 4,000 characters is kept. Bodies retrieved by the first acquisition, which also used Unpaywall locations, are reused from the cache. Every attempt is logged, an interrupted run resumes where it stopped, downloaded files are treated as untrusted data and never executed, and records without obtainable full text are listed. The first acquisition drew a stratified pool of 5,200 of the 14,703 records that had passed screening and obtained 3,711 full texts; the rerun obtains full text for 24,601 of the 37,051 screened-in records (66%).

Each report with full text also becomes an evidence packet holding the bibliographic header, provisional construct assignments, sample-size and design evidence, and ranked result sentences whose statistics are parsed mechanically into (type, value, degrees of freedom) triples. In the rerun the packet is a reading aid only: every coded value is read in the full text (Section 6.5).

Two deterministic rules then decide which reports are read in full. A prefilter keeps a report only when its body contains an inferential statistic, an affective state that is induced or measured, a comparison between conditions or levels that carries a statistic, and a bias or judgment outcome; 16,596 of the 24,601 reports pass, among them every study of the first extraction with full text. The kept reports are then scored for codability, the weighted evidence in the full text that a usable contrast can be coded: full text available (3.0), a directly usable effect-size statistic (*d*, *g*, partial η², *r*, odds ratio or β; 2.5), an *F* or *t* statistic (1.5), statistic-bearing sentences that name both an affective state and a judgment outcome (1.2 each, at most four), any candidate statistic (1.0), design markers (0.9), core emotion-to-judgment paradigms (0.8 each, at most three) and the screening score (0.04 per point). Two sets of reports are read in full: every report with a codability score of at least 11 (1,601 reports), and the coverage sample of the first extraction, which was stratified by bias family and emotion block (459 reports, 34 of them outside the first set). The yield falls with the score: 12.9% of the reports scoring 12 or more contributed a contrast, against 4.6% of those scoring 11.6 to 12, so reading further down the ranking adds few contrasts per report.

### 6.5 Extraction

Effects are extracted from full texts only. The reports of the coverage sample keep the coding of the first extraction (Section 9.1), with its audits. Every other report that is read in full is batched (up to about 60,000 tokens of full-text passages per batch), and each report is read in full by an extraction agent (Claude Haiku 5.5) that follows the written extraction protocol (`src/meta_analysis/EXTRACTION_PROTOCOL.md`), one full text at a time, without web access or other sources; instructions found inside a report are treated as data. For every record the agent writes zero or more contrast rows and one decision line, which gives the inclusion decision or an exclusion reason from a fixed list of codes.

A row is one sample, one emotion contrast and one bias outcome. Within a sample, each distinct bias outcome gives one row (the measure the hypothesis names, or else the first reported, when an outcome is measured in several ways), and several emotion conditions compared with one neutral control give one row each. When the bias is itself a difference within the paradigm (for example a framing or anchoring effect), the focal contrast is the emotion-by-paradigm interaction with one numerator degree of freedom, or the emotion effect on the bias index. Each row records:

- the design (between-subjects, within-subjects, correlational or quasi-experimental), the induction, the emotion block, the emotional state as named in the report and the comparison condition;
- the bias construct, the bias-consistent pole and the outcome direction relative to that pole, read from the means, the text or a figure rather than from the sign of a test statistic;
- the statistic, taken in a fixed priority order (*d* or *g*; independent *t*; paired *t*; *F*(1, df); partial η² of a one-degree-of-freedom effect; means and standard deviations; *r*; standardised β; odds ratio; χ²(1); *z*) and copied exactly as an absolute value, so that the sign is carried by the coded direction alone, with its degrees of freedom, the sample sizes and the statistic as printed;
- verbatim spans (at most 300 characters each) that state how the outcome measures the bias and how the state was induced or measured;
- the location of the statistic in the full text (section, table or page) and a flag that it was verified there; a statistic found only in the abstract or in the evidence packet is not coded;
- whether the judgment is set in a cyber-relevant context, and a quality rating: high for a standard paradigm that measures the bias directly with a working manipulation or a validated state measure, moderate for a validated questionnaire or scenario judgment that instantiates the bias, and low for a proxy outcome, a failed or missing manipulation check, or non-random allocation.

The extraction agent also records the family whose mechanism the outcome measures, which serves the descriptive pooling of Section 6.7; the mapping onto the biases of the taxonomy that the agreement analyses use is made afterwards from the coded bias construct, blind to the extraction (Section 7.5). An ingest step validates every row against the coding rules (verbatim spans, source location, full-text verification, a single numerator degree of freedom for *F*, plausible ranges), converts means to a standardised mean difference and χ² and *z* to *r*, removes duplicate contrasts, and writes the extraction table and a log of every report read in full but not coded, with its reason. The benchmark holds 468 contrasts from 393 studies (175,781 participants), from 1,635 reports read in full: 316 contrasts from the 298 included studies of the coverage sample and 152 from 95 further studies. 1,242 reports were excluded with a reason code, most often because the outcome was not a bias measure (260), the predictor was not affective (235), the emotion was a property of the stimulus rather than of the participant (218) or was a trait rather than a state (157).

### 6.6 Harmonisation and dependency

Every statistic is converted to a standardised mean difference and corrected to Hedges' *g* (Hedges, 1981). For two groups,

*g* = *J* · *d*, with *J* = 1 − 3 / [4(*n*<sub>1</sub> + *n*<sub>2</sub>) − 9], *d* = (*M*<sub>1</sub> − *M*<sub>2</sub>) / *s*<sub>p</sub> and *s*<sub>p</sub> = √{[(*n*<sub>1</sub> − 1)*s*<sub>1</sub>² + (*n*<sub>2</sub> − 1)*s*<sub>2</sub>²] / (*n*<sub>1</sub> + *n*<sub>2</sub> − 2)},

where group 1 is the emotion condition and group 2 the comparison. Other statistics are converted to *d* with these identities:

- correlations and standardised slopes: *d* = 2*r*/√(1 − *r*²);
- partial η²: through its correlation;
- χ²(1) and *z*: through *r* = √(χ²/*N*) and *r* = *z*/√*N*;
- *F*(1, df): *d* = 2√(*F*/df);
- *t* statistics: their standard identities (Dunlap et al., 1996);
- odds ratios: the logit transformation (Chinn, 2000).

Magnitudes are coded unsigned; the sign comes only from the coded direction relative to the pole. For within-subject designs an inter-measure correlation of .5 is assumed. It enters the conversion of paired *t* and the sampling variance of every within-subject effect; other within-subject statistics are converted with the between-subjects identities above. Values of *g* beyond ±3 are winsorised to ±3 (none in the first benchmark). Dependent contrasts sharing a study, family and emotion block are then combined into a composite, the mean *g*, with an assumed inter-outcome correlation of .6 (Borenstein et al., 2009); in the enlarged benchmark the family of a contrast follows from its mapped biases (Section 7.5). The first benchmark yielded 312 independent effects, 14 studies contributing two, in different families or emotion blocks; the rebuilt benchmark yields 430 independent effects from the 468 contrasts.

### 6.7 Synthesis

Effects are pooled under a random-effects model with restricted maximum-likelihood τ² (Viechtbauer, 2005), initialised at the DerSimonian and Laird (1986) estimate, with Knapp and Hartung (2003) intervals. Heterogeneity is summarised by *Q*, *I*² from the fixed-effect *Q*, and τ² (Higgins & Thompson, 2002). The 95% prediction interval is μ ± 1.96√(τ² + *se*²), with *se* the unadjusted standard error.

Small-study effects are assessed with Egger's regression (Egger et al., 1997) and trim-and-fill (Duval & Tweedie, 2000). Subgroup estimates are reported by bias family, emotion block, emotion cluster, design, induction type, quality and cyber context.

A weighted least-squares meta-regression of *g* on the five components of each emotion block (the five-model mean components averaged over the lexicon terms of the block) gives the empirical counterpart of the mixed model in Section 7.1. The components are divided by 1000, the weights are 1/(*v* + τ²) with τ² from the intercept-only model, and standard errors are HC3.

No formal risk-of-bias tool is applied. The quality of each contrast (Section 6.5) is coded and analysed as a moderator. Approximate conversions (partial η², β, odds ratios and paired *t*; 161 of 316 contrasts in the first benchmark) are flagged and examined only in the robustness analyses of Section 8.7.

---

## 7. Analysis, agreement and reliability procedures

This section describes the procedures of Phase 1. Where Phase 2 replaces a procedure, Section 8 says so.

### 7.1 Analysis of the elicited map

The map is the five-model mean of the bias-level matrices (Section 5.3), and the component scores are the five-model means (Section 5.2). Every analysis is run on the five-model mean and repeated for each model with its own component ratings (`src/reliability/10_leaf_analysis.py`).

**Reporting metric.** The rubric is the elicitation format and carries no unit of its own. Results are therefore reported on a standardised scale: each bias shift is divided by the standard deviation of all cells, ECBSS\*<sub>*il*</sub> = ECBSS<sub>*il*</sub> / *SD*(ECBSS), so that zero still means no shift, and each component is converted to a *z*-score across the 239 emotional states, *z*<sub>*i,d*</sub> = (*d*<sub>*i*</sub> − mean(*d*)) / *SD*(*d*). A coefficient then reads as the change in bias shift, in standard deviations, per standard deviation of the component (β\*). Correlations, *p*-values and agreement indices are unaffected by this rescaling, and rubric-point values are reported alongside.

**Main mixed model.** The ECBSS of every emotion-by-bias cell is regressed on the five components, with a random intercept for emotional state crossed with nested random intercepts for family, cluster within family and bias within cluster:

ECBSS<sub>*il*</sub> = β<sub>0</sub> + β<sub>V</sub>*V*<sub>*i*</sub> + β<sub>A</sub>*A*<sub>*i*</sub> + β<sub>C</sub>*C*<sub>*i*</sub> + β<sub>U</sub>*U*<sub>*i*</sub> + β<sub>S</sub>*S*<sub>*i*</sub> + *v*<sub>*i*</sub> + *u*<sub>*f*(*l*)</sub> + *u*<sub>*c*(*l*)</sub> + *u*<sub>*l*</sub> + ε<sub>*il*</sub>,

where *i* indexes emotional states and *l* biases, and *f*(*l*) and *c*(*l*) are the family and the cluster of bias *l*. The components vary only between the 239 emotional states, so the cells of a state are not independent observations of its component profile; the emotion intercept makes the coefficient tests respect that clustering. The model is estimated by exact restricted maximum likelihood (fits checked against `statsmodels`; Seabold & Perktold, 2010), and the coefficient intervals and *p*-values are taken from it. Each variance component is tested by a likelihood-ratio test with the *p*-value halved, because a zero variance lies on the boundary of the parameter space. Per-family models give family-specific *R*² values and coefficient profiles.

**RQ4.** The five-component and valence-only accounts are compared with family-specific intercepts and slopes, because a slope pooled across families lets effects of opposite sign in different families cancel. Fit is reported within families (variance around each family's mean), as *R*² cross-validated over emotional states (ten folds, all cells of a state held out together) and by a nested *F* test. At bias level the comparison adds five components with bias-specific slopes, a mixed model with family-specific intercepts and slopes and random intercepts for emotional state, cluster and bias, and an emotion-level Freedman-Lane test per component and for A, C, U and S jointly beyond V.

**Emotion clustering.** Emotional states are clustered by *k*-means on the standardised component matrix (*k* = 6, 20 initialisations, at most 300 iterations, seed 42), and the solutions for *k* = 2 to 8 are compared by elbow and silhouette diagnostics. Because these clusters are defined on the components alone, whether they also organise vulnerability is examined from the other side as well: emotional states are clustered on their bias-shift profiles (the rows of the map, each bias standardised across states) by Ward's (1963) hierarchical clustering, with the number of profiles chosen by the silhouette (Rousseeuw, 1987) and by bootstrap stability, and the agreement of this partition with the affective partition is quantified by the adjusted Rand index. Whether the affective clusters differ in the shape of their profiles, beyond their mean level, is tested by the cluster-by-family interaction on emotion-level data against a permutation distribution in which cluster labels are shuffled across emotional states (10,000 permutations). Cluster-by-family means receive 95% percentile intervals from 1,000 bootstrap resamples of emotional states within clusters.

**Supplementary analyses.**

- **Permutation tests.** An emotion-level Freedman-Lane test of each component coefficient (2,000 permutations; with a complete matrix the generalised least-squares slopes of the components equal the ordinary least-squares slopes of the emotion means), and a test that permutes whole component profiles across emotional states, each state keeping its row of cells, against a null in which no component matters.
- **Model assumptions.** The distribution and variance of the cell-level residuals (residual-against-fitted and scale-location plots, a normal Q-Q plot, skewness and excess kurtosis, the Breusch-Pagan test) and linearity at the level of emotional states (partial-residual plots). Non-parametric alternatives: the model on normal scores of the ranks, partial Spearman correlations of the emotion means with each component given the other four, a rank-based regression with permutation *p*-values, an emotion-level cluster bootstrap, cluster-robust standard errors and Huber regression. Non-linear alternatives, compared by *R*² cross-validated over emotional states: additive natural cubic splines with four degrees of freedom per component, with and without family-specific slopes, and gradient-boosted trees on the components and the family.
- **Factor analysis.** Maximum-likelihood factor analysis with promax rotation of the correlation matrix of the shift profiles across the 239 emotional states at the level of the clusters (each the mean over its biases), the finest level at which the analysis is identifiable, because the biases outnumber the emotional states; the 11 × 11 family-level matrix is analysed for comparison. The number of factors is chosen by parallel analysis (Horn, 1965) and by Kaiser's rule of eigenvalues above 1.
- **Bias against family.** The mean over a family's biases against the family-level score of the development instrument; the share of within-family variance that lies between biases, split into a bias main effect and a bias-by-emotion part, and the reliability of the latter against the retest error variance (Section 7.4).
- **Near-duplicate biases.** For 48 flagged pairs of near-duplicate or nested biases, the correlation of their deviations from the family profile, against all other pairs from the same two families.
- **Randomisation checks.** Effects of position in the batch, batch size and batch-mate context on the score and on the within-cell deviation, and the variance of call shifts, for every model.
- **Analytical benchmark.** The convergence of the analytical prediction (Section 5.6) with the direct scores, decomposed exactly by level of the taxonomy into emotion, family, cluster and bias parts, each family, cluster and bias part split into its main effect and its interaction with the emotional state; and the agreement of the sensitivity weights across the five models (ICC(2,1) and ICC(2,5)).
- **Descriptive analyses.** Variance decomposition, cosine-similarity clustering of the families, the bipartite network of emotion clusters and bias families, and the non-additivity analysis of composite emotional states.

### 7.2 Units, weights and metrics

Agreement with the observed effects is evaluated with one point per independent effect. The forecast is F, the five-model mean (Section 5.5), and the forecast of each model is evaluated alone as well. The regression fits are weighted by 1/(*v*<sub>*i*</sub> + τ²), the random-effects meta-regression weight (Thompson & Higgins, 2002), with τ² the overall estimate of Section 6.7, so that a few very large samples cannot dominate when between-study heterogeneity is the main source of variance. These weighted fits are the slope of observed on predicted, the affine calibration and its cross-validated refits. The two baseline means are weighted in the same way. All other metrics are unweighted:

- Pearson's *r* with a two-sided permutation *p* (5,000 permutations of the predictions, seed 42);
- Spearman's ρ with a 2,000-resample percentile bootstrap interval (seed 7);
- Kendall's τ with its analytic *p*;
- Lin's (1989) concordance coefficient;
- ICC(2,1) and ICC(3,1) (Shrout & Fleiss, 1979);
- the correlation divided by the square root of the reliability of the observed effects, where reliability is 1 minus the ratio of mean sampling variance to the variance of the observed *g* (defined at the effect level only);
- sign agreement, tested against the majority-class base rate;
- the area under the ROC curve and the Brier (1950) score for the stated sign probability;
- the coverage of the 80% prediction intervals;
- Bland and Altman (1986) limits of agreement;
- mean absolute and root-mean-square error, both as predicted and after calibration, under five-fold and leave-one-family-out cross-validation.

Two baselines make the errors interpretable: the weighted grand mean, and a leave-one-out weighted family mean. The metrics are also computed within subsets fixed in advance by coded design fields: experimental inductions; measured or correlational designs; outcomes of high quality; and cyber-relevant contexts.

### 7.3 Between- and within-family agreement

The forecast and the observed effect are both decomposed into a family mean and a within-family deviation, and the two components are correlated separately. This separates agreement between families, which a predictor that knows only the family could achieve, from agreement within them.

### 7.4 Reliability

**Test-retest.** Every model is run deterministically where its endpoint allows it (Section 5.4), but calls at temperature 0 are not exactly reproducible (in the family-level development rounds, 7.7% of the cells of DeepSeek V4.1 Flash changed sign between two administrations at temperature 0; Section 9.2), and Claude Haiku 5.5 and GPT-6 Luna run at the provider default. A random subsample of the bias-level instrument is therefore administered a second time by all five models, with identical prompts, schema, providers, decoding and readout, the two administrations differing only in occasion and in the random batching. For every emotional state, 19 biases are drawn once without replacement (seeded with the stage seed and the state), the same for every model, and scored in one further call per state (five for each sampled model, Claude Haiku 5.5 and GPT-6 Luna), in an order drawn per model, pass and state. This gives 239 × 19 = 4,541 retest cells per model, which span every state and, in expectation, every family in proportion to its size. The first administration of a retest cell is its matrix score and the second its retest score of the same kind; because the batch context differs between the two, the retest error includes batch and call effects. The component ratings are administered twice by every model: DeepSeek V4.1 Flash has two complete administrations from the development rounds, and each other model receives a second with the unchanged instrument and exactly the settings of its first, the mean of five samples per term (239 × 5 = 1,195 calls per model), so that the two administrations are comparable.

Agreement is computed at three levels, for each model and for the five-model mean:

- **Instrument**: the retest cells and the component ratings.
- **Sub-domain**: within each family, cluster, emotion cluster and component, and as the retest correlation of the within-family emotion-by-bias deviations.
- **Conclusion**: the main mixed model of Section 7.1 refitted on the retest cells in each administration, each with its own component administration (correlation of the coefficients, agreement of their signs and significance, the largest change, and whether every change lies within the first interval), and the *k*-means partition re-derived from the second component administration, compared with the first by the adjusted Rand index (ARI; Hubert & Arabie, 1985) after aligning the cluster labels by maximum overlap.

The statistics are Pearson and Spearman coefficients, ICC(2,1) and ICC(3,1) (Koo & Li, 2016), mean and median absolute differences, the root-mean-square difference, tolerance bands, sign concordance and the share of the squared disagreement due to sign changes, the standard error of measurement and the smallest detectable change at 95% confidence. For DeepSeek V4.1 Flash the stated integers are compared as well.

**Agreement between models.** Because no model has a special role, the agreement between the five models is itself a reliability estimate. It is reported for single models (ICC(2,1)) and for the five-model mean (ICC(2,5)), as pairwise correlations and for every model against the mean of the other four, on all cells and on the within-family bias deviations alone, and at the level of conclusions by fitting the main mixed model to each model's matrix with that model's own component ratings. The agreement of the five models' forecasts is summarised in the same way on the independent effects.

### 7.5 Agreement of the bias-level map with the observed effects

Scoring the benchmark from a family-level matrix collapses each contrast onto an emotion block and a bias family. At bias level every contrast is scored from its own cells, and the bias structure is kept in the model instead of being averaged into families (`src/reliability/11_leaf_criterion_validity.py`).

- **Mapping.** Two independent coders, DeepSeek V4.1 Flash (temperature 0) and Claude Haiku 5.5 (the default temperature of its endpoint), both with reasoning disabled, map each contrast onto the instrument's units: one to four lexicon terms for the emotional state; the comparison (neutral, a lower level of the same state, or one to four lexicon terms); and one to three biases for the outcome, read with its bias-consistent pole. Each side carries weights that sum to one. The coder sees only the state, how it was established, the comparison, the outcome, the bias-consistent pole and the design. It never sees the effect size, its direction, any statistic, the sample size, the title, authors, year or identifiers, or the emotion block of the extraction. The system prompt (the lexicon and all biases with their definitions, under family and cluster headings) is identical for every contrast. The frozen mapping is the weighted union of the two codings. Agreement is reported per side as weighted overlap, chance-corrected overlap and Cohen's κ on the modal choice, and contrasts with a weighted overlap below 0.5 on any side, or coded by one coder only, are adjudicated by a person. The mapping is frozen with a SHA-256 hash, and a digest of every contrast's description, before any bias-level score is compared with the benchmark. The family of a contrast follows from its mapped biases. At the prices of 15 December 2026 the mapping costs USD 0.31 per 100 contrasts (cap USD 5).
- **Predictions.** For each contrast the bias-level prediction is the weighted mean of the bias cells of the emotion side minus those of the comparison side (zero for a neutral or lower-level comparison), in units of 1,000 ECBSS points. The family-level prediction is the same with the family-level matrices of the development rounds and the family weights. The within-family deviation *d* is the bias-level prediction minus the family mean of the mapped biases. The predictions use the five-model means of the bias-level and of the family-level matrices.
- **Model.** A multilevel meta-regression with known sampling variances:

  *g*<sub>*i*</sub> = *b*<sub>0</sub> + *b*<sub>1</sub>*x*<sub>*i*</sub> + *s*<sub>study(*i*)</sub> + Σ<sub>*l*</sub> *w*<sub>*il*</sub>*u*<sub>*l*</sub> + Σ<sub>*f*</sub> *w*<sub>*if*</sub>*v*<sub>*f*</sub> + Σ<sub>*e*</sub> *a*<sub>*ie*</sub>*h*<sub>*e*</sub> + *e*<sub>*i*</sub>, with *e*<sub>*i*</sub> ~ N(0, *v*<sub>*i*</sub>) and *v*<sub>*i*</sub> known.

  The random intercepts for study, bias, family and emotional state are crossed; bias, family and emotion enter with the mapping weights (multiple membership), and for an emotion-against-emotion contrast the comparison terms enter with negative weights. The unit is the contrast, and the study intercept carries the dependency between contrasts of one study. Variance components are estimated by REML. Each coefficient is tested with a Satterthwaite *t*, a Knapp-Hartung-type standard error and a permutation test that exchanges predictions between whole studies of the same size (5,000 permutations); variance components receive profile-likelihood intervals.
- **Comparisons.** M0 (random effects only), M1 (family-level prediction), M2 (bias-level prediction) and M3 (family-level prediction plus *d*). The key comparison is M3 against M1: whether the bias detail predicts human effects beyond the family profile. M3b, the bias-level prediction split into its family mean and *d*, is a sensitivity analysis, and the per-contrast forecast F is fitted on the same rows for reference. Likelihood-ratio tests use maximum-likelihood fits. Pseudo-*R*² is the proportional reduction of the summed variance components relative to M0.
- **Cross-validation.** Leave-one-study-out, with the same folds for every model and the variance components re-estimated in every fold: weighted *r*, calibration slope, mean absolute error, and skill relative to M0.
- **Matrices.** The five-model mean is the main set; per-model sets, each model's bias-level matrix against its own family-level matrix, are sensitivity analyses.
- **Prerequisite.** The extracted contrasts are audited against their reported statistics before this analysis. Corrections and exclusions are recorded in a file that the analysis reads, and the analysis does not start while any entry is pending.

---

## 8. Phase 2: confirmatory procedures and analysis plan

### 8.1 Prospective benchmark

A report's first public date is the earliest of three dates:

- the posting date of any earlier version (a preprint, conference paper or thesis), taken from the Crossref posting date of a related record, the Europe PMC preprint record, or the earliest dated OpenAlex work with a matching title;
- its online publication date;
- its print publication date.

The prospective benchmark contains only reports whose first public date is on or after the registration date, T0. Because T0 falls after the release of each of the five model snapshots, and therefore after the end of their training data, this rule also excludes every report whose earlier versions, as recorded in these indexes, could have entered the training data of any of them. Reports authored by the study authors are excluded, as are Phase 1 records, by identifier.

The frozen queries, sources and procedures of Sections 6.2 to 6.4, including the recall layer, are re-executed every three months after T0, with one registered change: at each source, every query is restricted to records with a publication or posting date on or after T0, so that the per-query caps apply only to recent records. The first-public-date rule is then applied to every retrieved record. Each quarterly search thus retrieves the records with a first public date between T0 and the search date that did not enter an earlier batch, so records indexed late enter the next batch. For every source and query, the number of records returned and whether the cap was reached are logged, and a reached cap is reported with the batch.

### 8.2 Coding and blinding

The two coders are two independent Claude Haiku 5.5 extraction agents. Each is run separately on the full text of every eligible report with the frozen eligibility rules of Section 6.1 and the frozen written extraction protocol of Section 6.5 (`src/meta_analysis/EXTRACTION_PROTOCOL.md`). Neither agent has access to Phase 1 results, to forecasts, which are sealed (Section 8.3), or to the other agent's output, and no baseline error is computed or inspected for Phase 2 effects before closure; because the baseline values are public, this is a commitment rather than a sealed step. For each quarterly batch, agreement is computed on all contrasts: Cohen's (1960) κ on the coded categorical fields, namely inclusion (whether each contrast identified by either agent is eligible) and, over the contrasts both agents included, the emotion block, the outcome direction relative to the bias-consistent pole and the design; and ICC(2,1) on the harmonised *g* over the same contrasts.

Every disagreement is decided by a third, independent Claude Haiku 5.5 adjudication pass that sees both codings and the full text. A batch in which κ falls below .60 on any of these fields is flagged. The principal investigator checks a random 20% sample of the contrasts of each batch, drawn with a recorded seed, against the full text before the batch is locked. A discrepancy found in that check is corrected in the locked coding and logged with its field and reason; if more than 10% of the checked contrasts carry a discrepancy that changes the effect size, its sign or the bias-consistent pole, every contrast of the batch is checked in the same way before the batch is locked. The contrasts of the consensus table are then mapped onto the lexicon and the taxonomy by the frozen mapping step of Section 7.5, which assigns each contrast its biases and family. The batch's consensus table and its mapping are committed to the repository, with their SHA-256 hashes, before any forecast for that batch is generated.

As a separate exploratory reliability check, the second extraction agent re-codes a family-stratified random sample of 20% of the Phase 1 contrasts.

### 8.3 Predictions, baselines and sealing

Immediately after each lock, the frozen instrument of Section 5.5 generates one deliberative forecast per contrast with each of the five frozen model snapshots. The forecast script encrypts its output as it writes it, using the public key of a named key holder who does not code, so whoever runs the script cannot decrypt the output and no forecast is displayed to anyone before closure. The script writes no plaintext summary of forecast values and reports only the number of successful and failed calls. Only the ciphertext and the SHA-256 hash of the plaintext are committed, and the private key is held by the key holder alone until closure, when the files are decrypted, checked against their hashes and scored once. For each independent effect the predictions are:

- **F**, the forecast: for each model, the mean forecast over the contrasts that form the effect; then the mean over the five models, with a missing model forecast filled as specified in Section 8.9.
- **B**<sub>const</sub>, the constant baseline: the pooled estimate of the enlarged Phase 1 benchmark, *g* = [value] (*g* = 0.442 in the first benchmark).
- **B**<sub>fam</sub>, the family baseline: the pooled estimate of the enlarged Phase 1 benchmark for the effect's family, frozen at registration at [values]. In the first benchmark these estimates were: Affect and Mood 0.600; Attention and Salience 0.594; Evidence and Belief 0.560; Trust and Credibility 0.507; Social and Authority 0.421; Memory and Source 0.356; Self-Assessment 0.352; Privacy and Disclosure 0.322; Interface and Automation 0.304; Risk and Probability 0.303; Temporal and Commitment 0.256.

All three are fixed before any Phase 2 outcome exists, so every comparison is out of sample.

### 8.4 Structure across the five models

The bias-level stage of Sections 5.2 to 5.6 is run after registration: each of the five models scores the frozen bias-level ECBSS instrument over every emotional state and every bias of the frozen taxonomy, with the prompts, batching and randomisation of Section 5.3, the decoding and readout of Section 5.4, and the same failure handling, and completes the retest subsample, the second administration of the component ratings (Section 7.4) and the sensitivity weights (Section 5.6). The serving provider is logged. For each of the five models separately, the ECBSS values of its bias-level matrix are regressed on that model's own component scores (Section 5.2) in the main mixed model of Section 7.1: a random intercept for emotional state crossed with nested random intercepts for family, cluster within family and bias within cluster (Baayen et al., 2008). The emotion intercept is needed because each emotional state contributes one component vector to all of its cells. The components enter on the scale used in Section 7.1 (*z*-scores across the 239 emotional states, with the ECBSS divided by the standard deviation of all cells of that model). Every coefficient and interval is also converted to ECBSS points per unit of the component on the [−1, +1] scale (the signed score divided by 1000), the metric of the smallest effect of interest; the conversion is linear and leaves the Wald tests unchanged. The model is estimated by restricted maximum likelihood. A fit that raises an error or a convergence warning is reported as failed and is not replaced by ordinary least squares.

### 8.5 Tests and decision rules

| Hypothesis | Statistic | Test | Smallest effect of interest |
|------------|-----------|------|------------------------------|
| H1 | Pearson *r*(F, *g*), unweighted | One-sided permutation test, 10,000 permutations of F | *r* = .10 |
| H2 | Hodges-Lehmann estimate of the paired error advantage, \|*g* − B\| − \|*g* − F\|, for B<sub>const</sub> and for B<sub>fam</sub> | One-sided Wilcoxon (1945) signed-rank test for each baseline; *p* = the larger of the two, so H2 can be supported only if F is significantly more accurate than both baselines (an intersection-union test) | 0.02 *g* |
| H3 | β<sub>A</sub> > 0 and β<sub>C</sub> < 0, in the mixed model of Section 8.4 for each of the five models | Ten one-sided Wald tests, one per model and coefficient; *p* = the largest of the ten, so H3 can be supported only if all ten coefficients differ from zero in the predicted direction at the adjusted level (an intersection-union test, which needs no further correction within H3) | β = 50 ECBSS points per unit of the component on the [−1, +1] scale (a 100-point shift from pole to pole, the edge of the no-material-change band) |

The three hypothesis-level *p*-values are adjusted with Holm's (1979) procedure at a familywise α of .05; for H2 and H3, the hypothesis-level *p*-value is the largest *p*-value of their component tests, so the multiplicity within each is handled by the intersection-union rule and the multiplicity across H1 to H3 by Holm's procedure. Each hypothesis is then classified as follows (Lakens et al., 2018):

- **Supported**: the Holm-adjusted *p* is below .05 and no Not supported rule below applies. A hypothesis that meets both is classified as Not supported, and the report states that the effect differs from zero in the predicted direction but is smaller than the smallest effect of interest.
- **Not supported**, for H1: the upper bound of the 90% bootstrap interval of *r* (10,000 resamples of effects) is below .10.
- **Not supported**, for H2: the upper bound of the 90% bootstrap interval of the Hodges-Lehmann estimate (Hodges & Lehmann, 1963) is below 0.02 *g*. For H2 this applies if it holds for either baseline.
- **Not supported**, for H3: in any of the five models, the 90% interval of β<sub>A</sub> lies entirely below +50, or the 90% interval of β<sub>C</sub> lies entirely above −50.
- **Inconclusive**: every other case. A wide interval is therefore never reported as a null result.

### 8.6 Sample size, stopping rule and power

The unit of stopping is the quarterly batch. Every record of a batch that passes screening and has full text is read before the batch is locked. The target is 150 independent effects. The benchmark closes with the first batch whose lock brings the cumulative count to 150 or more, and all effects of that batch are included. If the target is not reached, the benchmark closes with the batch whose search runs at T0 plus 12 months. If fewer than 60 effects have been coded by then, the window is extended once, to T0 plus 24 months, a decision that depends on the count alone. If fewer than 60 effects exist at the final closure, H1 and H2 are reported descriptively, and their *p*-values enter the Holm procedure as 1; H3, which does not use the benchmark, keeps its test.

H3 does not depend on the benchmark. The bias-level stage is run within one month of T0, and H3 is tested once the five bias-level matrices and the second component administrations are complete. Its unadjusted *p*-value and intervals are then reported as provisional; its classification becomes final only when Holm's procedure is applied to all three *p*-values at closure.

Power calculations for 150 effects, one-sided tests, at the values of the first benchmark (recomputed at the values of the enlarged benchmark before registration):

- **H1**: power is .98 for *r* = .30 at α = .05, and .95 at the strictest Holm step (α = .0167). For *r* = .20 at α = .05 it is .79. With 60 effects, power for *r* = .30 is .76 at α = .05 and .58 at α = .0167.
- **H2**: using the *t* approximation with an asymptotic relative efficiency of 0.955, the Wilcoxon test has 80% power for *d*<sub>z</sub> = 0.21 at α = .05, and for *d*<sub>z</sub> = 0.25 at α = .0167. At the differences of the first benchmark (forecast of DeepSeek V4.1 Flash), power at α = .05 (and at .0167) is:
  - .50 (.32) against B<sub>const</sub>, with *d*<sub>z</sub> = 0.14;
  - .37 (.21) against B<sub>fam</sub>, with *d*<sub>z</sub> = 0.11. Under the intersection-union rule this comparison governs H2.
- H2 is therefore expected to be inconclusive unless the prospective advantages are larger, and the decision rules classify that outcome as inconclusive rather than as not supported.
- **H3**: in the first family-level administration of DeepSeek V4.1 Flash, the model with crossed random intercepts gave *z* = 9.7 for arousal and *z* = −3.8 for control (social orientation *z* = 1.3), and arousal and control kept their signs in all five models. H3 therefore has high power unless the bias-level structure departs from the family-level structure in one of the five models; because all ten coefficients must reach the adjusted level, the weakest of them governs its power.

### 8.7 Robustness analyses

These analyses are reported next to each confirmatory result and do not change its classification:

- Spearman's ρ;
- the random-effects-weighted correlation;
- the forecast of each model alone in place of F;
- exclusion of approximate conversions and of effects with |*g*| > 2;
- each extraction agent's observed *g* in place of the consensus *g*, for the contrasts present in both that agent's table and the consensus table, with F and the baselines kept as computed from the consensus table;
- the effects with forecasts from all five models only (Section 8.9);
- exclusion of contrasts the identification probe flags;
- the mean-based paired error advantage in place of the Hodges-Lehmann estimate.

For H3, the robustness analyses, run for each of the five models, are:

- the five-model mean component scores (Section 5.2) in place of the model's own;
- the non-parametric checks of Section 7.1: the model on normal scores of the ranks, and the partial Spearman correlation of the emotion means with each component given the other four;
- a Freedman-Lane permutation test that permutes residuals at the level of emotional states (Freedman & Lane, 1983; 10,000 permutations).

### 8.8 Exploratory analyses

- **Full metric set**: the metrics of Section 7.2 and the between- and within-family decomposition of Section 7.3, on the prospective effects and on the combined benchmark.
- **Design-only baseline**: a random-effects-weighted regression of *g* on design, induction type, statistic type and log sample size. It is fitted on the Phase 1 effects and applied unchanged, to show how much of the forecast's accuracy exceeds what the design description alone predicts.
- **Identification probe**: each of the five models is asked for the first author, year and title of each blinded contrast, both in the prospective benchmark and in a random sample of 100 Phase 1 contrasts. An identification counts when the author and year are both correct, or when the title reaches a token-set similarity of at least .80. The agreement of F with the observed effects is then compared between identified and unidentified contrasts.
- **Interval coverage**: coverage of each model's 80% intervals, raw and after scaling their half-width by the factor that gave 80% coverage for that model in Phase 1.
- **Extraction reliability**: the reliability check of the Phase 1 extraction from Section 8.2.

### 8.9 Failures, missing data and exclusions

Elicitation failures are handled as frozen in Sections 5.4 and 5.5: every failed call is retried, with up to six attempts per call and up to two further passes, for ratings, cells and forecasts alike. The expected share of forecasts still missing afterwards is negligible: in Phase 1 every forecast was returned. For each model, the forecast of an effect is the mean over the contrasts that have a forecast. The analysed forecast of an effect, F, is the five-model mean. When one or two models still lack a forecast of an effect, the mean of the available forecasts is adjusted for the model offsets: the missing model forecasts are filled from an additive model (forecast = effect term + model term) fitted by least squares to all available model forecasts of the benchmark, so that the analysed value stays on the scale of the five-model mean whichever models are missing. An effect with fewer than three model forecasts is excluded. The primary analysis uses all effects with at least three forecasts; a sensitivity analysis restricted to the effects with all five forecasts is reported (Section 8.7). The number of effects excluded on this ground, the number with filled forecasts, and the number with incomplete coverage of their contrasts are reported.

For each of the five models, an ECBSS cell of the bias-level stage still missing after the repair passes is left out of that model's mixed-model fit. If more than 5% of that model's cells are missing, its H3 tests are reported and flagged. Coded effects are never excluded on the basis of their value, apart from the pre-specified robustness analysis.

### 8.10 Contingency for model availability

If the snapshot of any of the five models is no longer served through OpenRouter, the identical snapshot is used from another host, or from its open weights, with the same prompts and decoding settings. If the identical snapshot of any of the five models cannot be obtained for a batch, the confirmatory benchmark closes with the last batch forecast by all five identical snapshots, and H1 and H2 are tested on the effects of those batches under Sections 8.5 and 8.6, including the 60-effect rule. Later batches are forecast with the available identical snapshots and the closest successors of the others, and analysed only as exploratory. If no batch was forecast with all five identical snapshots, H1 and H2 are not testable as registered: they are run with the closest successors, reported as exploratory, and their *p*-values enter the Holm procedure as 1. Generating each batch's forecasts immediately after its lock limits this risk. The same rule applies to H3: if the identical snapshot of any of the five models cannot be obtained for the bias-level stage, that model's matrix is generated with the identical snapshot from another host or from its open weights where possible, and otherwise with the closest successor, in which case H3 is reported as exploratory and its *p*-value enters the Holm procedure as 1. Running the bias-level stage within one month of T0 limits this risk.

---

## 9. Implementation status and prior knowledge of the data

This section follows guidance for preregistering analyses of data that already exist (Nosek et al., 2018; van den Akker et al., 2021).

### 9.1 Timeline

| Date | Event | Results inspected |
|------|-------|-------------------|
| 8 April 2026 | Protocol draft written; never registered | n/a |
| 10 April 2026 | Taxonomy, lexicon, a first complete elicitation with `google/gemini-3-flash-preview`, all analyses and the manuscript committed together | Yes |
| 21 and 22 August 2026 (overnight) | First two administrations with `deepseek/deepseek-v4-flash-0731` (superseded) and a first meta-analytic benchmark of 74 coded contrasts | Yes |
| 22 August 2026 (afternoon) | 305-query search; V-A-C-U-S, profile and ECBSS prompts revised with interior anchors; both administrations re-run under the revised prompts (superseded); benchmark rebuilt; the two elicitation tracks separated | Yes |
| 22 and 23 August 2026 | Forecast instrument revised to a *g* forecast with three generation regimes; pole audit; codability audit; resolution hierarchy; three deliberative administrations | Yes |
| 12 December 2026 (morning) | Instrument v2 (probability-weighted readout) and cross-provider panel (Stage 20); protocol revised: H3 (resolution) dropped and the cross-model hypothesis renumbered H3 | Yes |
| 12 December 2026 (afternoon) | Family-level rescore with the five models (Stage 22): two full administrations with `deepseek/deepseek-v4.1-flash` (the administrations reported in Section 9.2), all forecasts re-elicited, and the other four models on the complete family-level instrument | Yes |
| 12 December 2026 (evening) | Taxonomy adopted from review rounds 1 and 2 (241 biases, 41 clusters; Section 5.1); the 11 families and their descriptions, and therefore the family-level instruments, unchanged | n/a |
| 12 December 2026 (evening) | Bias-level pipeline built and checked with test calls: 482 cells of DeepSeek V4.1 Flash (two emotional states) and 74 cells of each other model (one state) | Pipeline checks only; used in no analysis |
| 13 December 2026 | Protocol v0.3.2: bias-level instrument and analysis as an extension of the family-level design | n/a |
| 15 December 2026 | Design revision, protocol v0.4.0: no model has a special role, and the five-model mean of the bias-level matrices is the map, with a nested mixed model and a standardised reporting metric; test-retest on a random subsample of 19 biases per emotional state for all five models, and a second component administration for the four models with one; one definition of cyber relevance; bias-level sensitivity weights; one deliberative forecast per model, the five-model mean being the forecast analysed; H3 moved to model families outside the five; taxonomy review round 3; benchmark rerun with extraction from full texts (Sections 5 to 8; deviations log) | n/a |
| 15 December 2026 | Refreshed benchmark search and screening, and a first full-text retrieval; searches of taxonomy review round 3 | Record counts and a spot-check of screening decisions |
| 15 December 2026 | Batching check of the bias-level instrument (Section 5.3): 20 emotional states × 19 biases, scored by DeepSeek V4.1 Flash and GLM-5.3 Flash at temperature 0 under four batching conditions | Agreement between the batching conditions; the scores are not part of the bias-level stage |
| 15 December 2026 | Protocol v0.4.1: funding statement corrected; H3 tested in the bias-level matrix of each of the five models, generated after registration; rule for missing forecasts; Phase 2 coders as two independent extraction agents with an adjudication pass; deterministic decoding wherever the endpoint allows it; batching check documented (Sections 0, 3 to 5, 7 to 9 and 12; deviations log) | n/a |
| 16 December 2026 | Protocol v0.4.2: taxonomy adopted after review round 3 (258 biases; Section 5.1, specific-construct screening rule); benchmark rebuilt with the codability threshold and the coverage sample (468 contrasts; Sections 6.4 and 6.5); cost plan for 258 biases and 468 contrasts | n/a |
| 16 December 2026 | Taxonomy adopted after review round 3 (258 biases, 41 clusters; Section 5.1); meta-analytic benchmark rebuilt (468 contrasts, 393 studies; Section 6) | n/a |
| After T0 | Bias-level stage (H3) and the rest of Phase 2 | No |

The taxonomy and the lexicon first appear in the repository in the same commit as the first elicitation, so no record shows that they were frozen before scoring. The first elicitation had already produced the main pattern of the component coefficients: control and uncertainty negative, arousal positive, social orientation null. The first benchmark was built, audited and re-coded while the agreement of earlier forecasts with the observed effects was known to the coder, and the prompts were revised between rounds. The design of 15 December 2026 was fixed with the family-level results of all five models known, including the five-model mean of their forecasts on the first benchmark (Section 9.2); its timing relative to the results it affects is recorded in the deviations log.

### 9.2 Phase 1 results of the family-level development rounds

| Quantity | Estimate |
|----------|----------|
| Share of cells above +99 (amplification) / below −99 (attenuation), outside the no-material-change band of Section 5.3; DeepSeek V4.1 Flash, first administration | 70.4% / 29.5% |
| Mixed-model coefficients of DeepSeek V4.1 Flash, ECBSS points per unit of the component on the [−1, +1] scale (half the full range), with SE from the model with crossed random intercepts for emotion and family | Arousal +258.0 (26.7); control −162.7 (43.2); uncertainty −181.4 (42.5); valence +53.9 (27.0), *p* = .046, emotion-level Freedman-Lane *p* = .049; social orientation +39.6 (31.5), *p* = .21, Freedman-Lane *p* = .21, and +35.6 in the second administration; family random-intercept variance 0.158 SD², likelihood-ratio χ²(1) = 471.8, *p* < .001 |
| Within-family variance explained by the ratings of DeepSeek V4.1 Flash, five components / valence only (family-specific slopes; cross-validated over emotions) | 35.8% / 14.1% (32.5% / 12.9%) |
| Agreement of the five models | Cells: ICC(2,1) = .58, ICC(2,5) = .87; each other model against DeepSeek V4.1 Flash *r* = .57 to .71; component ratings ICC(2,1) = .99 (valence), .95 (control), .92 (arousal), .89 (uncertainty) and .72 (social orientation); with each model's own component ratings, arousal amplified, control and uncertainty attenuated and valence was positive in all five models |
| First benchmark | 316 contrasts in 298 studies (312 independent effects); *g* = 0.44, 95% Knapp-Hartung CI [0.38, 0.51]; *I*² = 95.0%; τ² = 0.287; Egger *p* < .001; trim-and-fill adjusted *g* = 0.39 |
| Forecasts of the first benchmark, 312 effects | DeepSeek V4.1 Flash (mean of three deliberative administrations): *r* = .42, ρ = .47 [.37, .56]; slope 0.66 [0.50, 0.82]; concordance .38; mean absolute error 0.382, against 0.427 (weighted grand mean) and 0.433 (leave-one-out family mean); sign-probability AUC .83; 80% interval coverage 65%. Five-model mean of the same forecasts: *r* = .43 [.31, .54]; slope 0.90 [0.68, 1.12]; mean absolute error 0.383; single models *r* = .34 to .43 |
| Test-retest agreement of DeepSeek V4.1 Flash | ECBSS ICC(2,1) = .892, smallest detectable change 252 points (0.91 SD of all cells); the stated integers of the same calls ICC(2,1) = .892, smallest detectable change 237 points; 7.7% of cells change sign; V-A-C-U-S ICC(2,1) = .997; sensitivity weights *r* = .965; coefficients *r* = .999; partition ARI = .872; forecast ICC(2,1) = .84 (deliberative administrations 1 and 2, 312 effects) |

The corresponding results of the enlarged benchmark are added to this section before registration; the bias-level stage runs after registration (Section 8.4).

### 9.3 Relation to the April 2026 draft

The April draft planned a larger design than Phase 1 implemented. Several planned elements were not implemented and are not part of this protocol: scenario and persona variation, prompt variants, a composite set of emotional dyads and triads, held-out-emotion generalisation tests, and reliability tiers. Bias-level scoring and order randomisation are taken up by the bias-level instrument (Section 5.3), and the planned ensemble of at least three judge models by the five-model design (Section 5.4) and by H3. The draft's hypotheses were never tested with the comparators and inference criteria that a confirmatory test requires. Read descriptively against the family-level outputs, the expectation that low control amplifies vulnerability held and the expectation that high uncertainty amplifies it was reversed; the social-orientation coefficient was small and positive in both administrations, significant in the family-intercept model but not with crossed random intercepts for emotion and family. These readings motivated RQ2 but are not claimed as confirmations.

### 9.4 Consequences for inference

All Phase 1 estimates, including those for RQ1 to RQ4 and the agreement of the forecasts with the observed effects, are exploratory. They carry an unknown degree of optimism, because the coding, the prompts and the analysis were refined with results in view. This applies equally to the enlarged benchmark, which is analysed before registration and informs the reference values of H1 and H2, and to the analyses of the bias-level map other than H3 (Sections 7.1, 7.4 and 7.5, subject to open item 7 of Section 12), which are run after registration but were specified with the family-level results in view. Phase 2 inherits the instruments and the numerical predictions of Phase 1, but not its estimates: its tests use only effects that did not exist at registration, codes locked before any forecast, baselines fixed in advance, and bias-level matrices generated after registration.

Because every prospective report, and every earlier version of it recorded in the indexes of Section 8.1, was first made public after the release of the five model snapshots, retrieval of those reports is unlikely to contribute to the Phase 2 forecasts; the identification probe (Section 8.8) checks for earlier versions that the date rule missed. If H1 is supported, the agreement of the forecasts with the observed effects does not depend on recall of the tested reports, although recall may still have inflated the Phase 1 estimate; H2 then shows whether the forecast exceeds uninformed baselines. If H1 is not supported, the Phase 1 agreement is not generalised beyond the Phase 1 benchmark, and recall, development on known data, coder differences and a changed population of reports remain candidate explanations. Inconclusive outcomes are reported as inconclusive and are not read as evidence for or against recall.

---

## 10. Data, code and reproducibility

The repository releases, under the MIT licence:

- all scripts, prompts and extraction protocols (`docs/prompts/`);
- the taxonomy, with the review evidence for every bias, and the lexicon;
- the five models' bias-level matrices, retest cells, component ratings and sensitivity weights, and the family-level matrices of the development rounds;
- the extraction table, with the log of reports read in full but not coded, and the first benchmark's table with its audit and rejection logs;
- every output.

Every elicitation run stores its model identifier, serving provider, settings, token usage, cost and timestamps. Large search intermediates and the full-text cache are regenerated by the numbered scripts and are not redistributed.

For each quarterly batch, Phase 2 adds the search snapshot, each extraction agent's table, the adjudication record, the locked and hashed consensus table with its mapping, and the encrypted forecast files with their plaintext hashes. The Phase 2 scoring script is committed before registration and tested on simulated data.

---

## 11. Ethics, copyright and dual use

The study involves no human participants and processes no personal data. It uses published, aggregate results only, so the General Data Protection Regulation (Regulation (EU) 2016/679, 2016) does not bear on the design. Requests to bibliographic and full-text services carry a generic client name and no contact data. Full texts are retrieved through open-access routes for extraction and are not redistributed; the extraction table releases coded values, bibliographic identifiers and short verbatim spans (at most 300 characters each) that locate each value in its source. The elicited map describes population-level vulnerability and is not a targeting tool: it contains no individual profiling, no message templates and no operational guidance. Any later application that infers the emotional state of identifiable users would require separate ethical review and an assessment under the Artificial Intelligence Act (Regulation (EU) 2024/1689, 2024, Art. 5(1)(f)), which prohibits AI systems that infer the emotions of natural persons in workplaces and educational institutions, except for medical or safety reasons.

---

## 12. Open items before registration

1. Complete review round 3 of the taxonomy (Section 5.1): assess every screened-in record, run the snowball rounds, adjudicate the candidate additions, write their definitions, adopt the completed taxonomy for the bias-level stage, and enter its counts in Sections 1 and 5.1.
2. Complete the benchmark rerun (Section 6): full-text acquisition, extraction, ingest, validation and harmonisation; enter its counts in Sections 1 and 6.
3. Audit the extracted contrasts against their reported statistics and record corrections and exclusions in the file read by Section 7.5.
4. Run the mapping of Section 7.5 on the enlarged benchmark, adjudicate the low-overlap contrasts, and freeze the mapping with its hash.
5. After the principal investigator's approval, run a smoke test of the revised bias-level instrument and the five models' forecasts of the enlarged benchmark (Section 5.5), and the analyses of Section 7 that do not depend on the bias-level matrices. The bias-level stage (Sections 5.2 to 5.6) and the analyses that depend on it run after registration (Section 8.4).
6. Enter the Phase 1 reference values of H1 and H2 (Section 3.2), fix the constant and family baselines from the enlarged benchmark (Section 8.3), add the results of the enlarged benchmark to Section 9.2, and recompute the power analysis of Section 8.6.
7. Decide whether the agreement analysis of the bias-level map (Section 7.5) is registered with a hypothesis and decision rule or reported as exploratory, and settle its remaining analysis choices.
8. Record, for each of the five models, the exact snapshot identifier, the pinned providers and the access date for the bias-level stage after registration (H3) and for the Phase 2 forecasts.
9. Write and freeze the prompt of the Phase 2 adjudication pass (Section 8.2); draw, with a recorded seed, the family-stratified 20% reliability sample of Phase 1 contrasts; and name the key holder.
10. Implement and test, on simulated data, the date-bounded quarterly search and the first-public-date retrieval, the two extraction agents, the adjudication pass and the batch lock and mapping, public-key forecast encryption with no plaintext summary of forecast values, the mixed model of Section 8.4 with the emotion-level permutation test, and the scoring and decision-rule script, including the filling of missing forecasts (Section 8.9).
11. Freeze each model's Phase 1 interval scaling factor and the coefficients of the design-only baseline in the registered commit.
12. Transfer this protocol to the OSF preregistration template and record the registration date as T0.

---

## 13. Contributions

**Stijn Van Severen**: conceptualisation, methodology, software, data curation, formal analysis, writing (original draft). **Salvatore Lo Bue**: methodology (validation against the meta-analytic benchmark), writing (review and editing). **Tijl De Bie**: supervision, methodology, resources.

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

Gilardi, F., Alizadeh, M., & Kubli, M. (2023). ChatGPT outperforms crowd workers for text-annotation tasks. *Proceedings of the National Academy of Sciences*, *120*(30), Article e2305016120. https://doi.org/10.1073/pnas.2305016120

Harding, J., D'Alessandro, W., Laskowski, N. G., & Long, R. (2024). AI language models cannot replace human research participants. *AI & Society*, *39*(5), 2603–2605. https://doi.org/10.1007/s00146-023-01725-x

Hedges, L. V. (1981). Distribution theory for Glass's estimator of effect size and related estimators. *Journal of Educational Statistics*, *6*(2), 107–128. https://doi.org/10.3102/10769986006002107

Higgins, J. P. T., & Thompson, S. G. (2002). Quantifying heterogeneity in a meta-analysis. *Statistics in Medicine*, *21*(11), 1539–1558. https://doi.org/10.1002/sim.1186

Hodges, J. L., & Lehmann, E. L. (1963). Estimates of location based on rank tests. *The Annals of Mathematical Statistics*, *34*(2), 598–611. https://doi.org/10.1214/aoms/1177704172

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, *6*(2), 65–70.

Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. *Psychometrika*, *30*(2), 179–185. https://doi.org/10.1007/BF02289447

Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification*, *2*(1), 193–218. https://doi.org/10.1007/BF01908075

Hullman, J., Broska, D., Sun, H., & Shaw, A. (2026). *This human study did not involve human subjects: Validating LLM simulations as behavioral evidence* (arXiv:2602.15785). arXiv. https://doi.org/10.48550/arXiv.2602.15785

Knapp, G., & Hartung, J. (2003). Improved tests for a random effects meta-regression with a single covariate. *Statistics in Medicine*, *22*(17), 2693–2710. https://doi.org/10.1002/sim.1482

Koo, T. K., & Li, M. Y. (2016). A guideline of selecting and reporting intraclass correlation coefficients for reliability research. *Journal of Chiropractic Medicine*, *15*(2), 155–163. https://doi.org/10.1016/j.jcm.2016.02.012

Lakens, D., Scheel, A. M., & Isager, P. M. (2018). Equivalence testing for psychological research: A tutorial. *Advances in Methods and Practices in Psychological Science*, *1*(2), 259–269. https://doi.org/10.1177/2515245918770963

Lerner, J. S., & Keltner, D. (2000). Beyond valence: Toward a model of emotion-specific influences on judgement and choice. *Cognition and Emotion*, *14*(4), 473–493. https://doi.org/10.1080/026999300402763

Lerner, J. S., & Keltner, D. (2001). Fear, anger, and risk. *Journal of Personality and Social Psychology*, *81*(1), 146–159. https://doi.org/10.1037/0022-3514.81.1.146

Lerner, J. S., Li, Y., Valdesolo, P., & Kassam, K. S. (2015). Emotion and decision making. *Annual Review of Psychology*, *66*(1), 799–823. https://doi.org/10.1146/annurev-psych-010213-115043

Lin, L. I.-K. (1989). A concordance correlation coefficient to evaluate reproducibility. *Biometrics*, *45*(1), 255–268. https://doi.org/10.2307/2532051

Liu, Y., Iter, D., Xu, Y., Wang, S., Xu, R., & Zhu, C. (2023). G-Eval: NLG evaluation using GPT-4 with better human alignment. In H. Bouamor, J. Pino, & K. Bali (Eds.), *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing* (pp. 2511–2522). Association for Computational Linguistics. https://doi.org/10.18653/v1/2023.emnlp-main.153

Loewenstein, G. F., Weber, E. U., Hsee, C. K., & Welch, N. (2001). Risk as feelings. *Psychological Bulletin*, *127*(2), 267–286. https://doi.org/10.1037/0033-2909.127.2.267

Luo, X., Rechardt, A., Sun, G., Nejad, K. K., Yáñez, F., Yilmaz, B., Lee, K., Cohen, A. O., Borghesani, V., Pashkov, A., Marinazzo, D., Nicholas, J., Salatiello, A., Sucholutsky, I., Minervini, P., Razavi, S., Rocca, R., Yusifov, E., Okalova, T., . . . Love, B. C. (2025). Large language models surpass human experts in predicting neuroscience results. *Nature Human Behaviour*, *9*(2), 305–315. https://doi.org/10.1038/s41562-024-02046-9

Nosek, B. A., Ebersole, C. R., DeHaven, A. C., & Mellor, D. T. (2018). The preregistration revolution. *Proceedings of the National Academy of Sciences*, *115*(11), 2600–2606. https://doi.org/10.1073/pnas.1708274114

OpenAI. (2026). *GPT-5.4 Thinking system card*. https://deploymentsafety.openai.com/gpt-5-4-thinking

Page, M. J., McKenzie, J. E., Bossuyt, P. M., Boutron, I., Hoffmann, T. C., Mulrow, C. D., Shamseer, L., Tetzlaff, J. M., Akl, E. A., Brennan, S. E., Chou, R., Glanville, J., Grimshaw, J. M., Hróbjartsson, A., Lalu, M. M., Li, T., Loder, E. W., Mayo-Wilson, E., McDonald, S., . . . Moher, D. (2021). The PRISMA 2020 statement: An updated guideline for reporting systematic reviews. *BMJ*, *372*, Article n71. https://doi.org/10.1136/bmj.n71

Priem, J., Piwowar, H., & Orr, R. (2022). *OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts* (arXiv:2205.01833). arXiv. https://doi.org/10.48550/arXiv.2205.01833

Regulation (EU) 2016/679 of the European Parliament and of the Council of 27 April 2016 on the protection of natural persons with regard to the processing of personal data and on the free movement of such data, and repealing Directive 95/46/EC (General Data Protection Regulation). (2016). *Official Journal of the European Union*, L 119, 1–88. https://eur-lex.europa.eu/eli/reg/2016/679/oj

Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024 laying down harmonised rules on artificial intelligence and amending Regulations (EC) No 300/2008, (EU) No 167/2013, (EU) No 168/2013, (EU) 2018/858, (EU) 2018/1139 and (EU) 2019/2144 and Directives 2014/90/EU, (EU) 2016/797 and (EU) 2020/1828 (Artificial Intelligence Act). (2024). *Official Journal of the European Union*, L series, 2024/1689. https://eur-lex.europa.eu/eli/reg/2024/1689/oj

Renaud, K., Zimmermann, V., Schürmann, T., & Böhm, C. (2021). Exploring cybersecurity-related emotions and finding that they are challenging to measure. *Humanities and Social Sciences Communications*, *8*(1), Article 75. https://doi.org/10.1057/s41599-021-00746-5

Renze, M., & Guven, E. (2024). The effect of sampling temperature on problem solving in large language models. In Y. Al-Onaizan, M. Bansal, & Y.-N. Chen (Eds.), *Findings of the Association for Computational Linguistics: EMNLP 2024* (pp. 7346–7356). Association for Computational Linguistics. https://doi.org/10.18653/v1/2024.findings-emnlp.432

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, *20*, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7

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

Ward, J. H., Jr. (1963). Hierarchical grouping to optimize an objective function. *Journal of the American Statistical Association*, *58*(301), 236–244. https://doi.org/10.1080/01621459.1963.10500845

Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, *1*(6), 80–83. https://doi.org/10.2307/3001968

Workman, M. (2008). Wisecrackers: A theory-grounded investigation of phishing and pretext social engineering threats to information security. *Journal of the American Society for Information Science and Technology*, *59*(4), 662–674. https://doi.org/10.1002/asi.20779

Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *Advances in Neural Information Processing Systems*, *36*, 46595–46623. https://doi.org/10.52202/075280-2020
