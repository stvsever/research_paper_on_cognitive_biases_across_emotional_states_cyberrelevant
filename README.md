<div align="center">

# Cognitive Bias Vulnerability Across Emotional States in Cyber-Relevant Decision Contexts

### Hierarchical Emotion-Bias Mapping via LLM-based Synthetic Scoring with Latent Affective Component Analysis

**Stijn Van Severen**<sup>1</sup> <a href="https://orcid.org/0009-0003-9181-966X"><img src="https://orcid.org/sites/default/files/images/orcid_16x16.png" alt="ORCID iD" width="14" height="14"></a> &nbsp;&nbsp; **Salvatore Lo Bue**<sup>2</sup> <a href="https://orcid.org/0000-0001-7521-3404"><img src="https://orcid.org/sites/default/files/images/orcid_16x16.png" alt="ORCID iD" width="14" height="14"></a>

<sup>1</sup> Ghent University, Ghent, Belgium<br>
<sup>2</sup> Royal Military Academy, Brussels, Belgium

[![Research](https://img.shields.io/badge/Research-cyberpsychology-8A2BE2)](paper/report/main.tex)
[![Protocol](https://img.shields.io/badge/Preregistration-working%20draft-0F766E)](src/protocol/preregistration.md)
[![Dockerized](https://img.shields.io/badge/Docker-ready-2496ED)](docker/)
[![MIT License](https://img.shields.io/badge/License-MIT-16A34A)](LICENSE)

---

</div>

## Contents

- [Abstract](#abstract)
- [Main figures](#main-figures)
- [Key findings](#key-findings)
- [Why the benchmark is posed as a forecast](#why-the-benchmark-is-posed-as-a-forecast)
- [Full paper](#full-paper)
- [Study protocol](#study-protocol)
- [Repository structure](#repository-structure)
- [Setup](#setup)
- [Usage](#usage)
- [Pipeline overview](#pipeline-overview)
- [Outputs](#outputs)
- [Citation](#citation)
- [License](#license)

## Abstract

Human susceptibility to cognitive biases in cybersecurity is modulated by transient emotional states, yet no unified framework maps the full cross-domain interaction, and none has asked whether such a map recovers what the empirical literature reports. This study combines a hierarchical systematic-review taxonomy (241 leaf biases, 41 clusters, 11 families) with LLM-as-judge elicitation, then benchmarks the result against a meta-analysis of human experimental work.

**2,629 Emotion-Conditioned Bias Shift Scores (ECBSS)** were elicited across 239 emotions and 11 bias families with *deepseek/deepseek-v4.1-flash* at temperature 0, and each answer is read as a **probability-weighted value** (stated sign times the probability-weighted magnitude of the value token) instead of a rounded integer. Emotions were characterised on five appraisal components (Valence, Arousal, Control, Uncertainty, Social orientation; **V-A-C-U-S**). In standardised units, **arousal** amplifies (beta* = 0.37 SD per SD), and **control** (-0.27) and **uncertainty** (-0.21) attenuate as partial effects (control at a given valence, uncertainty at fixed arousal and control); the three magnitudes cannot be ranked against one another. Four models from four other developers reproduce this structure on the complete matrix.

A structured search of **183,519 records** produced **316 effect estimates in 298 primary studies (158,248 participants)**, hand-coded across all 11 families with an explicit bias-consistent pole. Random-effects pooling gave *g* = 0.44, 95% Knapp-Hartung CI [0.38, 0.51], *I*² = 95.0%.

Asked to forecast each extracted contrast blind, in the criterion's own metric, the model tracks the observed effects (*r* = .42, permutation *p* < .001; slope 0.66) and beats a constant and a family-mean predictor out of sample. Each of the five models does so on its own (*r* = .34 to .43), and their pre-specified ensemble matches the primary model's correlation (*r* = .43 against .42) with a random-effects-weighted slope closer to 1 (0.90 [0.68, 1.12] against 0.66): averaging across developers improves the forecast's scale, not its accuracy. The probability-weighted readout resolves 2,139 distinct cell values where the stated integers take 25, at the same test-retest reliability (ICC .89).

## Main figures

**Figure 1. Taxonomy of cyber-relevant cognitive biases**

![Taxonomy of cyber-relevant cognitive biases](paper/assets/figures/fig1_taxonomy_tree.png)

Circular dendrogram of the three-level taxonomy: 11 families (coloured arcs), 41 mechanistic clusters (inner nodes) and 241 leaf biases (labelled). Curated through one PRISMA-informed systematic review: searches of eight bibliographic databases (PsycINFO, Web of Science, ACM Digital Library, IEEE Xplore, OpenAlex, Semantic Scholar, Crossref and Europe PMC) and citation tracing, title-and-abstract screening, eligibility judged on the title and abstract with the full text where retrieved, and manual curation of the constructs from 13,286 included sources (Supplementary Figure S1).

**Figure 2. Emotion landscape in affective component space**

![Emotion landscape in affective component space](paper/assets/figures/fig2_emotion_landscape.png)

UMAP projection of the 239-term lexicon in V-A-C-U-S space, coloured by mean ECBSS (A), arousal (B) and valence (C) with the ten highest and lowest states annotated, and by k-means cluster (D).

**Figure 3. Cluster-by-family mean ECBSS heatmap**

![Cluster-by-family ECBSS heatmap](paper/assets/figures/fig3_ecbss_heatmap.png)

Mean bias shift in SD units for each of the six emotion clusters (rows) and 11 bias families (columns). Both axes are hierarchically clustered. Red = amplification; blue = attenuation. Asterisks mark cells whose 95% bootstrap CI excludes zero.

**Figure 4. Bipartite network of emotion clusters and bias families**

![Bipartite network of emotion clusters and bias families](paper/assets/figures/fig5_network.png)

Edge weight is the mean ECBSS of the cluster-family pair; node size is the marginal amplification of each family.

**Figure 5. Meta-analytic benchmark and criterion validity of the per-contrast forecast**

![Meta-analytic benchmark and criterion validity of the per-contrast forecast](paper/assets/figures/fig4_meta_calibration.png)

Pooled Hedges' *g* per bias family over the raw effect distribution (A); the per-contrast forecast against the observed effect (B); forecast error against a constant and a family-mean predictor (C); correlation of the four generation regimes run on identical inputs (D); affective-component coefficients from the empirical meta-regression (E); and family means, empirical against the per-contrast forecasts (F).

## Key findings

**Structure of the elicited map** (bias shift in SD units of all cells, SD = 278 rubric points; predictors standardised)

- **Arousal amplifies** (beta* = 0.37 [0.29, 0.44]); **control** (-0.27 [-0.41, -0.13]) and **uncertainty** (-0.21 [-0.31, -0.11]) attenuate as partial effects: uncertainty on its own is unrelated to the emotion-mean shift (+0.05) and turns negative only at fixed arousal and control (-0.20); control on its own is -0.06 and reaches -0.27 once valence (r = .82 with control) is held constant. Arousal is the largest coefficient in point terms only (arousal minus control 0.10 [-0.05, 0.24]). **Valence** is weakly positive at a given control (0.12 [0.00, 0.24], p = .046; Freedman-Lane p = .049); social orientation is not significant (0.04, p = .21). Intervals and p-values are from crossed random intercepts for emotion and family.
- **Valence alone is insufficient**: with family-specific slopes the five components explain 35.8% of the within-family variance against 14.1% for valence alone (cross-validated over emotions 32.5% against 12.9%); mean family R² .342 against .132. Valence and control correlate at r = .82, so their per-family coefficients are read together.
- **Comfortable activation is as risky as threat**: the High-Arousal Positive cluster (amused, excited, elated, thrilled; mean 0.78 SD, against 0.74 for Alarmed & Uncertain, a difference of 0.04 SD [-0.16, 0.25] on the emotion means) amplifies 9 of the 11 families with bootstrap intervals excluding zero, after affect and mood most of all privacy and disclosure, self-assessment and trust (Discussion: feelings-as-information, humour and reduced counterarguing).
- **Warm states open a specific surface**: Affiliative & Warm emotions amplify privacy disclosure, social influence and trust while leaving attention, evidence processing and risk valuation close to zero; Calm Positive states clearly attenuate only attention.

**Instrument**

- **Resolution restored without changing the question**: the stated integers take 25 distinct values; the probability-weighted readout gives 2,139 distinct values at the same test-retest reliability (ICC .892 for both; smallest detectable change 252 points). Retest disagreement is almost entirely sign changes (7.7% of cells), concentrated where the readout's sign probability is low.
- **Cross-provider panel** (DeepSeek V4.1 Flash as primary; Claude Haiku 5.5, GPT-6 Luna, Muse Ember and GLM-5.3 Flash on the complete 2,629-cell matrix): cell-level agreement is moderate (ICC(2,1) = .58; five-coder ICC(2,5) = .87), the arousal, control, uncertainty and valence signs replicate in all five models (social orientation does not), and forecast validity is provider-general.

**What the empirical benchmark shows**

- **The model's judgments track the human record**: per-contrast forecasts correlate with the observed effects at r = .42 (random-effects-weighted slope 0.66; forecasts unbiased in level, so the slope below one is regression dilution, not overestimation), also within families (within-family r = .40; the between-family r = .58 over 11 family means has p = .061), and beat a constant and a family-mean predictor out of sample; the five-model ensemble reaches r = .43 with a weighted slope of 0.90, the same accuracy as the primary model on a scale closer to the criterion's.
- **The space is nearly unexplored**: only 103 of the 385 emotion-block x family cells have any published estimate.

## Why the benchmark is posed as a forecast

A benchmark can only score an answer to the question it asks. The criterion here is a set of standardised effect sizes for named contrasts, each one a specific manipulation of a specific state, measured on a specific outcome, in a specific sample. The model is therefore asked the criterion's own question: shown the design as the authors ran it and nothing about the result, it returns the harmonised Hedges' *g* it expects, with a prediction interval and a sign probability.

That makes the comparison direct in two ways. The prediction and the criterion are in the same units at the same resolution, so error, calibration slope and agreement are interpretable without any fitted conversion. And a forecast has a truth value that a rubric score does not: the study either reported that effect or it did not, and the model was never told which.

## Full paper

- PDF: [paper/report/main.pdf](paper/report/main.pdf)
- LaTeX source: [paper/report/main.tex](paper/report/main.tex)
- References: [paper/report/other/references.bib](paper/report/other/references.bib)

## Study protocol

The study protocol is maintained as a working draft in [`src/protocol/preregistration.md`](src/protocol/preregistration.md) and will be registered on OSF before its confirmatory phase begins. Every result reported in this repository belongs to the development phase and is therefore exploratory. The confirmatory phase forecasts effects from reports first published after registration, which two coders code before any forecast is generated, and it replicates the affective structure of the elicited map with two further model families. Departures from the registered protocol are recorded in [`src/protocol/methodological_deviations.md`](src/protocol/methodological_deviations.md).

## Repository structure

```text
├── config/                     # pipeline, protocol and search-query settings
├── docker/                     # container image and compose service
├── paper/
│   ├── assets/figures/         # generated publication figures
│   ├── assets/tables/          # generated LaTeX tables
│   └── report/main.tex         # manuscript source, compiles to main.pdf
└── src/
    ├── cbias/                  # package: CLI, stage orchestration, OpenRouter scoring
    ├── analysis/               # confirmatory analysis, figures and tables
    ├── meta_analysis/          # stage 18: search, extraction, pooling, calibration
    ├── reliability/            # stage 19: repeated administrations and agreement
    ├── ontologies/             # frozen taxonomy and emotion lexicon
    ├── protocol/               # study protocol (working draft) and deviations log
    └── review_stages/          # numbered stage directories, each inputs/ and outputs/
```

Every stage writes to `src/review_stages/NN_<stage>/outputs/`; the confirmatory
datasets used by the manuscript are in `src/review_stages/analysis_outputs/`.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -e .
cp .env.example .env   # set OPENROUTER_API_KEY
```

Or with Docker:

```bash
docker compose -f docker/docker-compose.yml up --build
```

## Usage

The study runs as three ordered blocks. Every script is idempotent.

```bash
# 1. Elicitation: the five-model set (Stage 22; LLM; plan is free, run is capped and resumable)
python3 src/reliability/06_full_rescore.py plan
python3 src/reliability/06_full_rescore.py run --max-usd 18 --reserve-usd 2.70 --key-file <env file>
python3 src/reliability/07_promote_full_rescore.py          # primary administration 1 -> canonical inputs

# 2. Confirmatory analysis, figures and tables (offline, deterministic)
python3 src/analysis/run_pipeline.py

# 3. Reliability and cross-provider robustness (offline)
RETEST_RUNS=<a1>,<a2> python3 src/reliability/03_test_retest_metrics.py
python3 src/reliability/08_full_rescore_analysis.py
```

The meta-analytic benchmark is a separate eleven-step pipeline with its own
runbook in [`src/meta_analysis/README.md`](src/meta_analysis/README.md); the
scripts are numbered `01_` to `11_` and run in order.

Build the manuscript:

```bash
tectonic -X compile paper/report/main.tex
```

## Pipeline overview

```text
[Stages 1-11: protocol -> taxonomy -> emotion lexicon]

Stage 12  Emotion dimensional calibration (V-A-C-U-S per emotion)
Stage 13  Scenario/persona prompt calibration
Stage 14  LLM scoring of the 239 x 11 matrix
Stage 15  Robustness, sensitivity and network analyses
Stage 16  Confirmatory output freeze
Stage 17  Manuscript preparation

Stage 18  Meta-analytic benchmark and forecast validity
   01 harvest -> 02 deduplicate -> 03 screen -> 04 full text -> 05 packets
   06 hand extraction -> 07 harmonise to Hedges' g -> 08 random-effects models
   09 per-contrast forecasts (three regimes, three administrations)
   10 criterion validity of the per-contrast forecasts -> 11 tables

Stage 19  Test-retest metrics (computed on the two primary administrations of Stage 22)
Stage 20  Development cross-provider panel on a subsample (superseded by Stage 22)
Stage 21  Taxonomy review: open-database searches, screening, construct extraction and curation
          (src/taxonomy_review; one PRISMA flow with the other searches in review_flow.py)
Stage 22  Full rescore with the five-model set: primary (two administrations, all forecasts) and four cross-provider coders on the complete instrument

[Confirmatory analysis: src/analysis/run_pipeline.py]
   analytical ECBSS benchmark, k-means clustering in V-A-C-U-S space,
   mixed-effects regression, factor analysis and resampling tests,
   bipartite network analysis, 5 main and 15 supplementary figures, LaTeX tables
```

## Outputs

| File | Description |
|------|-------------|
| `src/review_stages/analysis_outputs/ecbss_direct.csv` | Elicited ECBSS matrix (239 emotions x 11 families) |
| `src/review_stages/analysis_outputs/results_for_paper.json` | Every statistic reported in the manuscript |
| `src/meta_analysis/data/extractions_curated.tsv` | Hand-coded extraction table, one row per contrast, with the bias-consistent pole of each |
| `src/meta_analysis/data/extraction_changelog.md` | Both audits of that table, rule by rule and row by row |
| `src/review_stages/18_meta_analytic_calibration/outputs/08_meta_results.json` | Pooled effects, heterogeneity, publication bias, meta-regression |
| `src/review_stages/18_meta_analytic_calibration/outputs/10_calibration_results.json` | Criterion validity of the per-contrast forecast regimes |
| `src/review_stages/19_reliability_test_retest/outputs/test_retest_metrics.json` | Agreement at instrument, sub-domain and conclusion level |
| `paper/report/main.pdf` | Compiled manuscript |

## Citation

```bibtex
@misc{vanseveren2026cbias,
  title        = {Cognitive Bias Vulnerability Across Emotional States in Cyber-Relevant Decision Contexts},
  author       = {Van Severen, Stijn and Lo Bue, Salvatore},
  year         = {2026},
  institution  = {Ghent University and Royal Military Academy},
  address      = {Ghent and Brussels, Belgium},
  note         = {ORCID 0009-0003-9181-966X, 0000-0001-7521-3404}
}
```

## License

Released under the MIT License. See [LICENSE](LICENSE).
