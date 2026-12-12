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

Human susceptibility to cognitive biases in cybersecurity is modulated by transient emotional states, yet no unified framework maps the full cross-domain interaction, and none has asked whether such a map recovers what the empirical literature reports. This study combines a hierarchical systematic-review taxonomy (200 leaf biases, 40 clusters, 11 families) with LLM-as-judge elicitation, then benchmarks the result against a purpose-built meta-analysis of human experimental work.

**2,629 Emotion-Conditioned Bias Shift Scores (ECBSS)** were elicited across 239 emotions and 11 bias families with *deepseek/deepseek-v4-flash-0731* at temperature 0, and each answer is read as a **probability-weighted value** (stated sign times the probability-weighted magnitude of the value token) instead of a rounded integer. Emotions were characterised on five appraisal components (Valence, Arousal, Control, Uncertainty, Social orientation; **V-A-C-U-S**). In standardised units, **arousal** is the dominant amplifier (beta* = 0.55 SD per SD) and **control** (-0.40) and **uncertainty** (-0.33) the strongest attenuators; five models from four other developers reproduce this structure.

A structured search of **183,519 records** produced **316 effect estimates in 298 primary studies (158,248 participants)**, hand-coded across all 11 families with an explicit bias-consistent pole. Random-effects pooling gave *g* = 0.44, 95% CI [0.38, 0.51], *I*² = 95.0%.

Asked to forecast each extracted contrast blind, in the criterion's own metric, the model tracks the observed effects (*r* = .42, permutation *p* < .001; slope 0.73) and beats a constant and a family-mean predictor out of sample. Every model of a five-model cross-provider panel does so on its own (*r* = .35 to .42), and the pre-specified six-model ensemble is exactly on scale (*r* = .44, slope 1.03). The matrix, queried at its own resolution, is informative only about the bias-family marginals (*r* = .44 on 11 points) and carries nothing within families: the loss is in the operationalisation layer, not in the model. The probability-weighted readout raised cell test-retest reliability from ICC .75 to .95.

## Main figures

**Figure 1. Taxonomy of cyber-relevant cognitive biases**

![Taxonomy of cyber-relevant cognitive biases](paper/assets/figures/fig1_taxonomy_tree.png)

Circular dendrogram of the three-level taxonomy: 11 families (coloured arcs), 40 mechanistic clusters (inner nodes) and 200 leaf biases (labelled). Built through a PRISMA-informed systematic review with generative scaffolding.

**Figure 2. Emotion landscape in affective component space**

![Emotion landscape in affective component space](paper/assets/figures/fig2_emotion_landscape.png)

UMAP projection of the 239-term lexicon in V-A-C-U-S space, coloured by mean ECBSS (A), arousal (B) and valence (C) with the ten highest and lowest states annotated, and by k-means cluster (D).

**Figure 3. Cluster-by-family mean ECBSS heatmap**

![Cluster-by-family ECBSS heatmap](paper/assets/figures/fig3_ecbss_heatmap.png)

Mean bias shift in SD units for each of the six emotion clusters (rows) and 11 bias families (columns). Both axes are hierarchically clustered. Red = amplification; blue = attenuation. Asterisks mark cells whose 95% bootstrap CI excludes zero.

**Figure 4. Bipartite network of emotion clusters and bias families**

![Bipartite network of emotion clusters and bias families](paper/assets/figures/fig5_network.png)

Edge weight is the mean ECBSS of the cluster-family pair; node size is the marginal amplification of each family.

**Figure 5. Meta-analytic benchmark and calibration**

![Meta-analytic benchmark and calibration of the elicited scale](paper/assets/figures/fig4_meta_calibration.png)

Pooled Hedges' *g* per bias family over the raw effect distribution (A); predicted against observed effect for both elicitation tracks on one predicted-*g* axis (B); recovery error of each track against a constant and a family-mean predictor (C); the conversion from rubric points to Hedges' *g* with the distribution of the 2,629 cells (D); affective-component coefficients from the empirical meta-regression beside the elicited model on the same metric (E); and family marginals, empirical against the calibrated matrix and the per-contrast forecasts (F).

## Key findings

**Structure of the elicited map** (bias shift in SD units of all cells, SD = 317 rubric points; predictors standardised)

- **Arousal dominates** (beta* = 0.55 [0.51, 0.59]); **control** (-0.40) and **uncertainty** (-0.33) attenuate; **positive valence amplifies** (0.26); social orientation is small (-0.05).
- **Valence alone is insufficient**: the five components explain 21.3% of the variance against 0.03% for valence alone; mean family R² .425 against .111.
- **Comfortable activation is the most uniform risk**: the High-Arousal Positive cluster (amused, excited, elated, thrilled; mean 1.18 SD) amplifies all 11 families, most of all privacy and disclosure, self-assessment and trust (Discussion: feelings-as-information, humour and reduced counterarguing).
- **Warm states open a specific surface**: Affiliative & Warm emotions amplify privacy disclosure, social influence and trust while attenuating attention and warning response; Calm Positive states close the analytic surface.

**Instrument**

- **Resolution restored without changing the question**: stated integers heaped on multiples of 50 (76 distinct values); the probability-weighted readout gives 2,150 distinct values and raises test-retest ICC from .753 to .952 (smallest detectable change 394 -> 192 points).
- **Cross-provider panel** (DeepSeek V4.1 Flash, Claude Haiku 5.5, GPT-6 Luna, Muse Ember, GLM-5.3 Flash): cell-level agreement is moderate (ICC(2,1) = .58, panel ICC(2,6) = .89), every component sign replicates in five or six of six models, and forecast validity is provider-general.

**What the empirical benchmark shows**

- **Validity is level-dependent**: per-contrast forecasts track the human record (r = .42; ensemble .44, slope 1.03); the matrix recovers the family marginals at best (r = .44, p = .17 on 11 points) and nothing within families (.00 against .40 for the forecast).
- **The space is nearly unexplored**: only 103 of the 385 emotion-block x family cells have any published estimate.

## Why the benchmark is posed as a forecast

A benchmark can only score an answer to the question it asks. The criterion here is a set of standardised effect sizes for named contrasts, each one a specific manipulation of a specific state, measured on a specific outcome, in a specific sample. The published matrix answers a different question: a rubric score for an emotion term crossed with a bias family, with no study in view. Scoring the matrix against the criterion therefore requires collapsing every study onto that coarser grid, and whatever comes out is a joint property of the model and of the collapse.

Asking the model to forecast each extracted contrast removes the collapse. The model is shown the design as the authors ran it and nothing about the result, and it returns the harmonised Hedges' *g* it expects, with a prediction interval and a sign probability. That makes the comparison direct in two ways. The prediction and the criterion are in the same units at the same resolution, so error, calibration slope and agreement are interpretable without any fitted conversion. And a forecast has a truth value that a rubric score does not: the study either reported that effect or it did not, and the model was never told which.

The two tracks are therefore not two attempts at the same test. **Resolution-preserved** asks the criterion's own question and measures what the model knows. **Forcibly-operationalised** asks the matrix's question and measures what survives the mapping onto the frozen lexicon and taxonomy. Reporting both is what separates the model from the instrument built on top of it.

The second track then has to be scored down the hierarchy rather than at one point, because the matrix and the criterion meet at several levels: the individual contrast, the emotion block × family cell, the emotion cluster × family cell, and the bias-family marginal. Every rung is matched, meaning the elicited side is aggregated the same way, and under the same random-effects weights, as the criterion side, so the rungs differ in resolution and in nothing else. The result is that the matrix is valid at the family marginal and at no finer level, which is a usable statement about the instrument rather than a single correlation that hides where the signal lives.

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
# 1. Elicitation (LLM; instrument v2, probability-weighted readout; about 1 min and USD 0.12 per administration)
python3 src/reliability/05_run_probability_weighted.py --run v2r1
python3 src/reliability/05_run_probability_weighted.py --run v2r2
python3 src/reliability/02_promote_primary.py --run v2r1

# 2. Confirmatory analysis, figures and tables (offline, deterministic)
python3 src/analysis/run_pipeline.py

# 3. Reliability: agreement between v2r1 and v2r2, and the cross-provider panel (Stage 20)
python3 src/reliability/03_test_retest_metrics.py
python3 src/reliability/04_cross_provider_panel.py instrument
python3 src/reliability/04_cross_provider_panel.py forecast
python3 src/reliability/04_cross_provider_panel.py analyse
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

Stage 18  Meta-analytic benchmark and effect-size calibration
   01 harvest -> 02 deduplicate -> 03 screen -> 04 full text -> 05 packets
   06 hand extraction -> 07 harmonise to Hedges' g -> 08 random-effects models
   09 per-contrast forecasts (three regimes, three administrations)
   10 two-track criterion validity and the ECBSS -> g map -> 11 tables

Stage 19  Repeated administration and test-retest agreement (v1 stated integers: run1, run2; v2 readout: v2r1, v2r2)
Stage 20  Cross-provider panel: five models from four other developers (subsample rescoring and per-contrast forecasts)

[Confirmatory analysis: src/analysis/run_pipeline.py]
   analytical ECBSS benchmark, k-means clustering in V-A-C-U-S space,
   mixed-effects regression, factor analysis and resampling tests,
   bipartite network analysis, 5 main and 14 supplementary figures, LaTeX tables
```

## Outputs

| File | Description |
|------|-------------|
| `src/review_stages/analysis_outputs/ecbss_direct.csv` | Elicited ECBSS matrix (239 emotions x 11 families) |
| `src/review_stages/analysis_outputs/results_for_paper.json` | Every statistic reported in the manuscript |
| `src/meta_analysis/data/extractions_curated.tsv` | Hand-coded extraction table, one row per contrast, with the bias-consistent pole of each |
| `src/meta_analysis/data/extraction_changelog.md` | Both audits of that table, rule by rule and row by row |
| `src/review_stages/18_meta_analytic_calibration/outputs/08_meta_results.json` | Pooled effects, heterogeneity, publication bias, meta-regression |
| `src/review_stages/18_meta_analytic_calibration/outputs/10_calibration_results.json` | Criterion validity of both tracks and the ECBSS-to-*g* map |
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
