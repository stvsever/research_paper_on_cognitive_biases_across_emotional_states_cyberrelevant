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

**2,629 Emotion-Conditioned Bias Shift Scores (ECBSS)** were elicited across 239 emotions and 11 bias families using *deepseek/deepseek-v4-flash-0731* at temperature 0. Emotions were characterised on five appraisal-grounded affective components (Valence, Arousal, Control, Uncertainty, Social orientation; **V-A-C-U-S**). Mixed-effects regression identified **arousal** as the dominant amplifier (β = 288.7, *p* < .001) and **control/coping** as the strongest attenuator (β = −206.1, *p* < .001).

A structured search of **183,519 records** produced **3,711 open-access full texts**, from which **316 effect estimates in 298 primary studies (158,248 participants)** were hand-coded across all 11 families, each with an explicit bias-consistent pole. Random-effects pooling gave *g* = 0.44, 95% CI [0.38, 0.51], *I²* = 95.0%, with every family marginal positive.

Criterion validity depends on how the model is asked and at what resolution the answer is scored. Asked to forecast each extracted contrast blind, in the criterion's own metric (**resolution-preserved**), the model's Hedges' *g* estimates track the observed effects (*r* = .42, ρ = .43 [.33, .53], permutation *p* < .001; slope of observed on forecast *b* = 0.73; Lin's concordance .36) and beat both a constant predictor (MAE 0.388 vs 0.427) and a family-mean predictor (0.433) out of sample without any calibration. The published matrix, queried at its own resolution after study constructs are collapsed onto the frozen lexicon and taxonomy (**forcibly-operationalised**), is valid at exactly one rung of the hierarchy: it recovers the bias-family marginals (*r* = .50, slope 0.68, *p* = .050) and nothing inside them (between families *r* = .54 against .56 for the forecast; within families .01 against .40). The loss is in the operationalisation layer and the arbitrary rubric, not in the model.

Calibration places the rubric on an interpretable metric (*g* = 0.238 + 0.679 × ECBSS/1000; matrix mean *g* = 0.37 against an empirical 0.44), and an independent re-administration gives ICC(2,1) = .753 for ECBSS and *r* = .991 for the model coefficients. The map is therefore a **calibrated, reliability-bounded prior** that is valid at family level, and per-contrast forecasting in the criterion's metric is the form in which the elicitation validates at full resolution.

## Main figures

**Figure 1. Taxonomy of cyber-relevant cognitive biases**

![Taxonomy of cyber-relevant cognitive biases](paper/assets/figures/fig1_taxonomy_sunburst.png)

Sunburst of the three-level taxonomy: 200 cognitive biases (outer ring) nested in 40 mechanistic clusters (middle ring) across 11 bias families (inner ring). Segment area reflects bias count per cluster. The taxonomy was built through a PRISMA-informed systematic review with generative scaffolding.

**Figure 2. Emotion landscape in affective component space**

![Emotion landscape in affective component space](paper/assets/figures/fig2_emotion_landscape.png)

UMAP projection of the 239-term lexicon in V-A-C-U-S space, coloured by mean ECBSS (A), arousal (B) and valence (C) with the ten highest and lowest states annotated, and by k-means cluster (D).

**Figure 3. Cluster-by-family mean ECBSS heatmap**

![Cluster-by-family ECBSS heatmap](paper/assets/figures/fig3_ecbss_heatmap.png)

Mean Emotion-Conditioned Bias Shift Score for each of the six emotion clusters (rows) and 11 bias families (columns). Both axes are hierarchically clustered. Red = amplification; blue = attenuation. Asterisks mark cells whose 95% bootstrap CI excludes zero.

**Figure 4. Bipartite network of emotion clusters and bias families**

![Bipartite network of emotion clusters and bias families](paper/assets/figures/fig5_network.png)

Edge weight is the mean ECBSS of the cluster-family pair; node size is the marginal amplification of each family.

**Figure 5. Meta-analytic benchmark and calibration**

![Meta-analytic benchmark and calibration of the elicited scale](paper/assets/figures/fig4_meta_calibration.png)

Pooled Hedges' *g* per bias family over the raw effect distribution (A); predicted against observed effect for both elicitation tracks on one predicted-*g* axis (B); recovery error of each track against a constant and a family-mean predictor (C); the conversion from rubric points to Hedges' *g* with the distribution of the 2,629 cells (D); affective-component coefficients from the empirical meta-regression beside the elicited model on the same metric (E); and family marginals, empirical against the calibrated matrix and the per-contrast forecasts (F).

## Key findings

**Structure of the elicited map**

- **Arousal dominates.** High-arousal states are the strongest amplifier of bias susceptibility (β = 288.7, *p* < .001; *g* = 0.196 per unit on the calibrated metric). This reframes the security discourse from negative affect to *activation level*.
- **Control attenuates.** High perceived control is the strongest protective component (β = −206.1, *p* < .001).
- **Positive valence amplifies** (β = +84.2, *p* < .001), consistent with broaden-and-build accounts reducing threat vigilance.
- **Valence alone is insufficient.** The five-component model explains 16.3% of ECBSS variance versus 0.1% for valence alone; across families mean R² rises from .093 to .330.
- **Warm states open a specific surface.** Affiliative & Warm emotions amplify privacy disclosure (+349), social influence (+334) and trust (+283) while *attenuating* attention (−84) and warning response (−67). Calm Positive states show the mirror pattern with no social opening, so "positive mood" is not a single risk category.

**What the empirical benchmark shows**

- **Validity is level-dependent.** Forecasting each contrast in Hedges' *g* with the sign convention stated tracks the empirical record (*r* = .42, *p* < .001; slope 0.73; MAE 0.388 vs 0.427 for a constant predictor). The published matrix recovers the bias-family marginals (*r* = .50) and carries no within-family information (.01).
- **Matching the comparison matters.** A criterion cell pools only the emotions the literature studied. Standardising the elicited side to that same emotion mix, under the same random-effects weights, raises the family-level correlation from .38 to .50 without changing a single elicited score.
- **Where the gain comes from.** Three generation regimes on identical inputs: the explicit pole and contrast resolution raise *r* from .10 to .29 on the original rubric, the criterion metric raises it to .36, and deliberation to .43. Averaging three administrations does not raise *r* further (.42), but it is what makes that value an estimate rather than a draw: single administrations ranged from .36 to .43, whereas the composite has ICC(2,k) = .94, the best rank agreement of any regime (ρ = .43) and the lowest error (0.388).
- **The rubric was never claiming large effects.** Calibration maps the full ±1000 range onto *g* = -0.44 to 0.92, so coefficients of several hundred rubric points correspond to modest standardised effects.
- **The space is nearly unexplored.** Only 103 of the 385 emotion-block × family cells have any published estimate, and 59 have more than one.

**Instrument reliability (two independent administrations)**

- ECBSS cells: ICC(2,1) = .753, MAD = 124 rubric points, 87.2% sign concordance, smallest detectable change 394 points (*g* = 0.27).
- V-A-C-U-S ratings: ICC(2,1) = .923 (valence .991 to social orientation .694).
- Conclusions are far more stable than cells: model coefficients *r* = .991 with all signs preserved.
- Per-contrast forecast: ICC(2,1) = .83 between administrations, rising to a projected ICC(2,k) = .94 for the three-administration composite that is the primary track.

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
# 1. Elicitation (LLM; about 13 min per administration)
python3 src/reliability/01_run_scoring_replicate.py --run run1
python3 src/reliability/02_promote_primary.py --run run1

# 2. Confirmatory analysis, figures and tables (offline, deterministic)
python3 src/analysis/run_pipeline.py

# 3. Reliability: second administration and agreement metrics
python3 src/reliability/01_run_scoring_replicate.py --run run2
python3 src/reliability/03_test_retest_metrics.py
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

Stage 19  Repeated administration and test-retest agreement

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
