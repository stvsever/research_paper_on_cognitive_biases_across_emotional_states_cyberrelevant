<div align="center">

# Cognitive Bias Vulnerability Across Emotional States in Cyber-Relevant Decision Contexts

### Hierarchical Emotion-Bias Mapping via LLM-based Synthetic Scoring with Latent Affective Component Analysis

**Stijn Van Severen**  
*Ghent University, Ghent, Belgium*

[![Research](https://img.shields.io/badge/Research-cyberpsychology-8A2BE2)](paper/report/main.tex)
[![OSF](https://img.shields.io/badge/OSF-registered-0F766E)](src/protocol/osf/osf_preregistration.md)
[![Dockerized](https://img.shields.io/badge/Docker-ready-2496ED)](docker/)
[![MIT License](https://img.shields.io/badge/License-MIT-16A34A)](LICENSE)

---

</div>

## 📋 Table of Contents

- [📝 Abstract](#-abstract)
- [📌 Key Findings](#-key-findings)
- [📄 Full Paper](#-full-paper)
- [🗂️ Repository Structure](#-repository-structure)
- [🛠️ Setup and Installation](#-setup-and-installation)
- [🚀 Usage](#-usage)
- [🧬 Pipeline Overview](#-pipeline-overview)
- [📦 Outputs](#-outputs)
- [🔬 Methodological Notes](#-methodological-notes)
- [📚 Citation](#-citation)
- [⚖️ License](#-license)

## 📝 Abstract

Human susceptibility to cognitive biases in cybersecurity contexts is modulated by transient emotional states, yet no unified framework maps the full cross-domain interaction, and none has asked whether such a map recovers what the empirical literature reports. This preregistered study combines a hierarchical rapid-review taxonomy (200 leaf biases, 40 clusters, 11 families) with LLM-as-judge elicitation, then benchmarks the result against a purpose-built meta-analysis of human experimental work.

**2,629 Emotion-Conditioned Bias Shift Scores (ECBSS)** were elicited across 239 emotions and 11 bias families using *deepseek/deepseek-v4-flash-0731* at temperature 0. Emotions were characterised on five factor-analytically grounded affective components (Valence, Arousal, Control, Uncertainty, Social orientation; **V-A-C-U-S**). Mixed-effects regression identified **arousal** as the dominant amplifier (β = 288.7, *p* < .001) and **control/coping** as the strongest attenuator (β = −206.1, *p* < .001).

A structured search of **183,519 records** produced **3,711 open-access full texts**, from which **317 effect estimates in 302 primary studies (245,414 participants)** were hand-coded across all 11 families, each with an explicit bias-consistent pole. Random-effects pooling gave *g* = 0.42, 95% CI [0.35, 0.48], *I²* = 95.6%. Criterion validity depends on how the model is asked. Given each extracted contrast as a blinded forecasting problem in the criterion's own metric (**resolution-preserved**), the model's Hedges' *g* forecasts track observed effects (*r* = .35, ρ = .39, permutation *p* < .001; slope of observed on forecast *b* = 0.79 [0.61, 0.98]), carry magnitude information, and beat both a constant predictor (MAE 0.39 vs 0.46) and a family-mean predictor (0.46) out of sample without any calibration; the stated sign probability discriminates positive from negative effects (AUC = .82). The published matrix, queried at its own resolution after study constructs are collapsed onto the frozen lexicon and taxonomy (**forced-operationalisation**), does not (*r* = .13, slope *p* = .46, error no better than baseline). The loss is in the operationalisation layer and the arbitrary rubric, not in the model. Calibration places the rubric on an interpretable metric (*g* = 0.33 + 0.51 × ECBSS/1000; matrix mean *g* = 0.43 against an empirical 0.42), and an independent re-administration gives ICC(2,1) = .753 for ECBSS and *r* = .991 for the model coefficients. The map is therefore a **calibrated, reliability-bounded prior** over the emotion-by-bias space, and per-contrast forecasting in the criterion's metric is the form in which the elicitation validates.

## 🔑 Primary Results at a Glance

The two figures below capture the structure of the taxonomy and the core vulnerability map.

**Figure 1: Taxonomy of cyber-relevant cognitive biases**

![Taxonomy of cyber-relevant cognitive biases: Panel A: sunburst](paper/assets/figures/fig1_taxonomy_sunburst.png)

*Sunburst visualisation of the three-level taxonomy: 200 cognitive biases (outer ring) nested in 40 mechanistic clusters (middle ring) across 11 bias families (inner ring). Segment area reflects bias count per cluster. The taxonomy was constructed through a PRISMA-informed rapid review with generative scaffolding.*

---

**Figure 3: Cluster-by-family mean ECBSS heatmap**

![Cluster-by-family ECBSS heatmap](paper/assets/figures/fig3_ecbss_heatmap.png)

*Mean Emotion-Conditioned Bias Shift Score for each of the six emotion clusters (rows) and 11 bias families (columns). Both axes are hierarchically clustered. Red = amplification; blue = attenuation. Asterisks mark cells where the 95% bootstrap CI excludes zero. The upper colour axis gives the same scale in calibrated Hedges' g. The High-Arousal Positive cluster amplifies every family; Affiliative & Warm and Calm Positive states attenuate the analytic families while only the former opens the social-trust surface.*


---

**Figure 5: Meta-analytic benchmark and calibration**

![Meta-analytic benchmark and calibration of the elicited scale](paper/assets/figures/fig4_meta_calibration.png)

*Random-effects pooled Hedges' g per bias family over the raw effect distribution (A); predicted against observed effect for both elicitation tracks on one predicted-g axis, the forced track after the applied conversion and the resolution-preserved track as forecast (B); recovery error of each track against a constant and a family-mean predictor (C); the conversion applied to the published matrix, from rubric points to Hedges' g, with the distribution of the 2,629 cells (D); affective-component coefficients from the empirical meta-regression beside the elicited model rescaled onto the same metric (E); and family marginals, empirical against the calibrated matrix and the per-contrast forecasts (F). The PRISMA-informed evidence flow is a separate supplementary figure.*

---

## 📌 Key Findings

**Structure of the elicited map**

- **Arousal dominates**: high-arousal states are the strongest amplifier of bias susceptibility (β = 288.7, *p* < .001; *g* = 0.147 per unit on the calibrated metric). This reframes the security discourse from negative affect to *activation level*.
- **Control attenuates**: high perceived control/agency is the strongest protective component (β = −231.1, *p* < .001; *g* = −0.052 per unit).
- **Positive valence amplifies**: positive states also amplify (β = +83.5, *p* < .001), consistent with broaden-and-build accounts reducing threat vigilance.
- **Valence alone is insufficient**: the five-component model explains 17.9% of ECBSS variance versus 0.3% for valence alone; across families mean R² rises from .084 to .358.
- **Warm states open a specific surface**: Affiliative & Warm emotions amplify privacy disclosure (+409), social influence (+362) and trust (+305) while *attenuating* attention (−127) and evidence processing (−55). Calm Positive states show the mirror pattern with no social opening, so "positive mood" is not a single risk category.

**What the empirical benchmark shows**

- **How the model is asked decides validity**: forecasting each contrast in Hedges' *g* with the sign convention stated tracks the empirical record (*r* = .35, *p* < .001; slope 0.79; MAE 0.39 vs 0.46 for a constant predictor); the published matrix queried at its own resolution does not (*r* = .13, slope *p* = .46). The calibrated grand mean (*g* = 0.43) still falls inside the CI of the pooled empirical estimate (*g* = 0.42 [0.35, 0.48]).
- **Where the gain comes from**: three generation regimes on identical inputs show that the explicit pole and contrast resolution raise *r* from .13 to .27 on the original rubric, the criterion metric raises it to .35, and deliberation adds resolution (78 vs 34 distinct values) and lower error rather than ordering.
- **The rubric was never claiming large effects**: calibration maps the full ±1000 range onto *g* = −0.18 to 0.84, so coefficients of several hundred rubric points correspond to modest standardized effects.
- **Cell-level validity of the matrix is absent**: slope *p* = .46, ICC(2,1) = −.01, sign agreement below the base rate, and no gain over a constant or family-mean predictor.
- **The space is nearly unexplored**: only 101 of 2,629 emotion-by-family cells have any published estimate, and 43 have more than one.

**Instrument reliability (two independent administrations)**

- ECBSS cells: ICC(2,1) = .776, MAD = 127 rubric points, 89.3% sign concordance, smallest detectable change 417 points (*g* = 0.094).
- V-A-C-U-S ratings: ICC(2,1) = .915 (valence .987 → social orientation .712).
- Conclusions are far more stable than cells: model coefficients *r* = .998 with all signs preserved; emotion partition adjusted Rand index .725 (88% of emotions retain membership).
- Per-contrast forecast: ICC(2,1) = .79 across two administrations (median absolute difference 0.07 *g*, 96.5% sign concordance); the second administration reproduces the criterion validity on its own (*r* = .41), and the mean of both gives *r* = .40.

## 📄 Full Paper

- PDF: [paper/report/main.pdf](paper/report/main.pdf)
- LaTeX source: [paper/report/main.tex](paper/report/main.tex)
- References: [paper/report/other/references.bib](paper/report/other/references.bib)

## 🗂️ Repository Structure

```text
research_paper_on_cognitive_biases_across_emotional_states/ # project root
├── README.md # project overview and workflow entry guide
├── LICENSE # MIT license
├── Makefile # shortcuts for setup, scoring, and paper build
├── pyproject.toml # package metadata and dependencies
├── .env.example # environment variable template
├── config/ # runtime and protocol configuration
│   ├── pipeline.yaml # stage toggles and canonical paths
│   ├── protocol.yaml # preregistration-linked modeling settings
│   └── search_queries.yaml # literature search query presets
├── docker/ # reproducible container setup
│   ├── .dockerignore # container context exclusions
│   ├── docker-compose.yml # compose service for workflow execution
│   └── Dockerfile # image definition for pipeline runtime
├── paper/ # manuscript sources and build artifacts
│   ├── figures/ # generated publication figures
│   ├── tables/ # generated LaTeX tables
│   └── report/ # LaTeX manuscript workspace
│       ├── generated/ # auto-generated tex fragments and exports
│       ├── main.tex # main manuscript source
│       ├── other/references.bib # bibliography database
│       └── main.pdf # compiled manuscript output
└── src/ # source-of-truth research code and data assets
  ├── cbias/ # Python package for pipeline execution
  │   ├── cli.py # command-line entrypoints
  │   ├── pipeline/ # stage orchestration logic
  │   ├── taxonomy/ # taxonomy loading and normalization helpers
  │   ├── emotion/ # emotion lexicon and affective-component prep helpers
  │   ├── scoring/ # OpenRouter semantic scoring modules
  │   ├── analysis/ # robustness and diagnostics helpers
  │   └── reporting/ # export and reporting utilities
  ├── ontologies/ # frozen conceptual resources used by the pipeline
  │   ├── taxonomy/
  │   │   └── taxonomy_cognitive_biases_cyberrelevant.json # hierarchical bias taxonomy
  │   └── emotions/
  │       └── emotional_states.txt # canonical emotion lexicon
  ├── meta_analysis/ # stage 18 pipeline: 01_ .. 09_ scripts, lexicons, curated extractions
  ├── reliability/ # stage 19 pipeline: 01_ .. 03_ scripts for the two administrations
  ├── protocol/ # preregistration and governance documents
  │   └── osf/
  │       └── osf_preregistration.md # registered protocol text
  └── review_stages/ # outputs organized by preregistered stage
    ├── 01_protocol/ # stage 1: protocol finalization
    │   ├── inputs/ # inputs consumed by this stage
    │   └── outputs/ # outputs produced by this stage
    ├── 02_search_development/ # stage 2: query design and validation
    │   ├── inputs/
    │   └── outputs/
    ├── 03_database_search/ # stage 3: database retrieval runs
    │   ├── inputs/
    │   └── outputs/
    ├── 04_record_management/ # stage 4: deduplication and record curation
    │   ├── inputs/
    │   └── outputs/
    ├── 05_title_abstract_screening/ # stage 5: title/abstract screening
    │   ├── inputs/
    │   └── outputs/
    ├── 06_full_text_eligibility/ # stage 6: full-text eligibility decisions
    │   ├── inputs/
    │   └── outputs/
    ├── 07_concept_extraction/ # stage 7: concept extraction and coding
    │   ├── inputs/
    │   └── outputs/
    ├── 08_synonym_consolidation/ # stage 8: concept/synonym harmonization
    │   ├── inputs/
    │   └── outputs/
    ├── 09_cyber_relevance_tagging/ # stage 9: cyber relevance tagging
    │   ├── inputs/
    │   └── outputs/
    ├── 10_taxonomy_construction/ # stage 10: taxonomy assembly and QA
    │   ├── inputs/
    │   └── outputs/
    ├── 11_emotion_lexicon_finalization/ # stage 11: lexicon finalization
    │   ├── inputs/
    │   └── outputs/
    ├── 12_emotion_dimension_calibration/ # stage 12: LLM semantic calibration
    │   ├── inputs/
    │   └── outputs/
    │       ├── emotion_semantic_scores_wide.csv # one row per emotion
    │       ├── emotion_semantic_scores_long.csv # one row per emotion x affective component
    │       └── emotion_semantic_scores_raw.jsonl # raw model payloads per emotion
    ├── 13_scenario_persona_prompt_calibration/ # stage 13: scenario/persona prompt setup
    │   ├── inputs/
    │   └── outputs/
    ├── 14_llm_ensemble_scoring/ # stage 14: multi-model scoring runs
    │   ├── inputs/
    │   └── outputs/
    ├── 15_robustness_sensitivity_network/ # stage 15: robustness and network analyses
    │   ├── inputs/
    │   └── outputs/
    ├── 16_confirmatory_output_freeze/ # stage 16: confirmatory freeze artifacts
    │   ├── inputs/
    │   └── outputs/
    ├── 17_manuscript_preparation/ # stage 17: manuscript integration assets
    │   ├── inputs/
    │   └── outputs/
    ├── 18_meta_analytic_calibration/ # stage 18: benchmark search, extraction, calibration
    │   ├── inputs/
    │   └── outputs/
    └── 19_reliability_test_retest/ # stage 19: two administrations and agreement metrics
        ├── inputs/
        └── outputs/
```

## 🛠️ Setup and Installation

### Option A. Local setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
cp .env.example .env
```

### Option B. Docker

```bash
docker compose -f docker/docker-compose.yml up --build
```

## 🚀 Usage

The study runs as three ordered blocks. Every script is idempotent and writes to a numbered stage directory.

```bash
# 1. Elicitation (LLM; ~9 min per administration, ~USD 0.18 each)
python3 src/reliability/01_run_scoring_replicate.py --run run1
python3 src/reliability/02_promote_primary.py --run run1

# 2. Confirmatory analysis, figures and tables (offline, deterministic)
python3 src/analysis/run_pipeline.py

# 3. Reliability: second administration and test-retest metrics
python3 src/reliability/01_run_scoring_replicate.py --run run2
python3 src/reliability/03_test_retest_metrics.py
```

The meta-analytic benchmark is a separate eleven-stage pipeline (see [`src/meta_analysis/README.md`](src/meta_analysis/README.md)):

```bash
python3 src/meta_analysis/01_harvest_records.py --phase epmc_crossref
python3 src/meta_analysis/01_harvest_records.py --phase openalex
python3 src/meta_analysis/02_deduplicate_records.py
python3 src/meta_analysis/03_screen_title_abstract.py
python3 src/meta_analysis/04_acquire_fulltext.py --limit 5200 --workers 18
python3 src/meta_analysis/05_build_evidence_packets.py
# ── manual full-record extraction into src/meta_analysis/data/extractions_curated.tsv ──
python3 src/meta_analysis/06_validate_extractions.py
python3 src/meta_analysis/07_harmonize_effect_sizes.py
python3 src/meta_analysis/08_meta_models.py
python3 src/meta_analysis/09_elicit_resolution_preserved.py --mode deliberative --run r1
python3 src/meta_analysis/09_elicit_resolution_preserved.py --mode direct --run r1
python3 src/meta_analysis/09_elicit_resolution_preserved.py --mode rubric --run r1
python3 src/meta_analysis/09_elicit_resolution_preserved.py --mode deliberative --run r2
python3 src/meta_analysis/10_calibrate_ecbss.py
python3 src/meta_analysis/11_generate_tables.py
```

Build the manuscript:

```bash
tectonic -X compile paper/report/main.tex
```

## 🧬 Pipeline Overview

```text
[Stages 1-11: Preregistered protocol → taxonomy → emotion lexicon]

Stage 12  Emotion dimensional calibration (V-A-C-U-S per emotion)
Stage 13  Scenario/persona prompt calibration
Stage 14  LLM ensemble scoring
Stage 15  Robustness, sensitivity and network analyses
Stage 16  Confirmatory output freeze
Stage 17  Manuscript preparation
   │
Stage 18  Meta-analytic benchmark and effect-size calibration
   │   ├── 01 harvest        305 Boolean queries × 3 sources → 183,519 records
   │   ├── 02 deduplicate    content-addressed ids → 70,600 unique works
   │   ├── 03 screen         weighted rule set + paradigm detector → 14,703
   │   ├── 04 full text      4 open-access routes → 3,711 of 5,200 bodies (71%)
   │   ├── 05 packets        structured statistic parsing + codability ranking
   │   ├── 06 extraction     hand-coded contrasts → 317 effects from 302 studies, audited
   │   ├── 07 harmonise      all statistics → signed Hedges' g with variance
   │   ├── 08 meta-models    random effects, subgroups, publication bias, meta-regression
   │   ├── 09 forecasts      per-contrast Hedges' g forecasts, blind to identity and outcome,
   │   │                     three generation regimes (rubric, direct, deliberative)
   │   ├── 10 calibration    two-track validity on identical units, ECBSS → g map, calibrated matrix
   │   └── 11 tables
   │
Stage 19  Test-retest reliability
       ├── 01 replicate      second identical administration
       ├── 02 promote        designate the confirmatory dataset
       └── 03 metrics        instrument, sub-domain and conclusion level agreement

[Confirmatory analysis: src/analysis/run_pipeline.py]
   ├── Analytical ECBSS benchmark (component-weighted dot product)
   ├── Emotion clustering (k-means k=6 in V-A-C-U-S space + UMAP)
   ├── Mixed-effects regression (ECBSS ~ V + A + C + U + S)
   ├── Advanced statistics (factor analysis, bootstrap, permutation, ANOVA, ICC)
   ├── Bipartite network analysis
   └── Figures (5 main + 13 supplementary) and LaTeX tables


[Manuscript: paper/report/main.tex → main.pdf]
```

## 📦 Key Outputs

| File | Description |
|------|-------------|
| `src/review_stages/12_emotion_dimension_calibration/outputs/emotion_semantic_scores_wide.csv` | V-A-C-U-S scores for 239 emotions |
| `src/review_stages/analysis_outputs/ecbss_direct.csv` | Elicited ECBSS matrix (239 × 11) |
| `src/review_stages/analysis_outputs/regression_results.json` | Mixed-effects regression output |
| `src/review_stages/analysis_outputs/results_for_paper.json` | Consolidated statistics for the manuscript |
| `src/meta_analysis/data/extractions_curated.tsv` | Hand-coded meta-analytic extraction table (317 contrasts, 302 studies) with the explicit bias-consistent pole of every contrast |
| `src/meta_analysis/data/extraction_changelog.md` | Second-pass audit: the new `bias_pole` field and the three corrected rows |
| `src/meta_analysis/data/extraction_rejected.txt` | Records read in full but carrying no codable contrast, with reasons |
| `src/review_stages/18_meta_analytic_calibration/outputs/08_meta_results.json` | Pooled effects, heterogeneity, publication bias, meta-regression |
| `src/review_stages/18_meta_analytic_calibration/outputs/09_resolution_preserved_{rubric,direct,deliberative}_r1.csv` | Per-contrast forecasts of every generation regime; the deliberative forecast (also `09_resolution_preserved.csv`) is the primary track |
| `src/review_stages/18_meta_analytic_calibration/outputs/10_calibration_results.json` | Calibration map and all criterion-validity metrics, both tracks |
| `src/review_stages/18_meta_analytic_calibration/outputs/10_ecbss_calibrated_d.csv` | Full ECBSS matrix expressed in Hedges' *g* |
| `src/review_stages/19_reliability_test_retest/outputs/test_retest_metrics.json` | Reliability at instrument, sub-domain and conclusion level |
| `paper/assets/figures/*.pdf` | All publication figures (5 main + 13 supplementary) |
| `paper/report/main.pdf` | **Compiled manuscript** |

## 🔬 Methodological Notes

### ECBSS framework
The **Emotion-Conditioned Bias Shift Score (ECBSS)** quantifies how a specific emotional state modulates susceptibility to a cognitive bias family on a rubric scale from −1000 (maximal attenuation) to +1000 (maximal amplification). Scores are obtained via structured zero-temperature prompting of *deepseek/deepseek-v4-flash-0731* through the OpenRouter API, with chain-of-thought emission disabled so each request returns a single schema-conforming verdict.

### Reading ECBSS in interpretable units
The rubric scale has no intrinsic meaning. Stage 18 calibrates it against pooled meta-analytic effect sizes:

```
g = 0.326 + 0.509 × (ECBSS / 1000)
```

so the full ±1000 range corresponds to *g* = −0.18 to 0.84. A calibrated matrix in Hedges' *g* is written to `10_ecbss_calibrated_d.csv`. **This map comes from the forced-operationalisation track and its slope is not statistically significant**, so it should be used for unit conversion and for reading magnitudes on a familiar scale, not as evidence that individual matrix cells predict empirical effects. The resolution-preserved track, a per-contrast Hedges' *g* forecast that is on scale (slope 0.79 [0.61, 0.98]) and beats both baselines without calibration, is reported alongside it. The full validity picture for every track and regime is in `10_calibration_results.json`.

### Resolution limits
Test-retest analysis puts the smallest detectable change at 394 rubric points (*g* = 0.20). Differences smaller than that are not distinguishable from generation noise, so the matrix should be read at cluster and family level rather than cell by cell.

### V-A-C-U-S components
Five factor-analytically grounded affective components characterise each emotion:
- **V** (Valence): negative → positive emotional tone
- **A** (Arousal): low activation → high activation
- **C** (Control): low perceived control → high control
- **U** (Uncertainty): certain/expected → uncertain/unexpected
- **S** (Social orientation): self-focused → other-focused

### Preregistration deviations
Key deviations from the OSF preregistration: (1) family-level rather than leaf-level scoring; (2) a single LLM judge rather than the preregistered ensemble of ≥3 models, with two independent administrations of that judge substituted as the reliability check; (3) addition of the Stage 18 meta-analytic benchmark and Stage 19 reliability assessment, neither of which was preregistered and both of which are reported as such.

## 📚 Citation

```bibtex
@misc{vanseveren2026cbias,
  title        = {Cognitive Bias Vulnerability Across Emotional States in Cyber-Relevant Decision Contexts},
  author       = {Van Severen, Stijn},
  year         = {2026},
  institution  = {Ghent University},
  address      = {Ghent, Belgium},
  note         = {Preregistered study}
}
```

## ⚖️ License

This project is released under the MIT License. See [LICENSE](LICENSE).
