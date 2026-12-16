<div align="center">

# Cognitive Bias Vulnerability Across Emotional States in Cyber-Relevant Decision Contexts

**Stijn Van Severen**<sup>1</sup> <a href="https://orcid.org/0009-0003-9181-966X"><img src="https://orcid.org/sites/default/files/images/orcid_16x16.png" alt="ORCID iD" width="14" height="14"></a> &nbsp;&nbsp; **Salvatore Lo Bue**<sup>2</sup> <a href="https://orcid.org/0000-0001-7521-3404"><img src="https://orcid.org/sites/default/files/images/orcid_16x16.png" alt="ORCID iD" width="14" height="14"></a> &nbsp;&nbsp; **Tijl De Bie**<sup>1</sup> <a href="https://orcid.org/0000-0002-2692-7504"><img src="https://orcid.org/sites/default/files/images/orcid_16x16.png" alt="ORCID iD" width="14" height="14"></a>

<sup>1</sup> Department of Electronics and Information Systems, Ghent University, Ghent, Belgium<br>
<sup>2</sup> Department of Life Sciences, Royal Military Academy, Brussels, Belgium

[![Paper](https://img.shields.io/badge/Paper-PDF-8A2BE2)](paper/report/main.pdf)
[![Registration](https://img.shields.io/badge/Registration-OSF%2036q5c-0F766E)](https://osf.io/36q5c)
[![Prompts](https://img.shields.io/badge/Prompts-docs%2Fprompts-2563EB)](docs/prompts/README.md)
[![Public guide](https://img.shields.io/badge/Public%20guide-EN%20%C2%B7%20NL%20%C2%B7%20FR%20%C2%B7%20DE-0F766E)](docs/public_guide/README.md)
[![Agent skill](https://img.shields.io/badge/Agent%20skill-cognitive%20vulnerability%20patching-B45309)](skill/COGNITIVE_VULNERABILITY_PATCH.md)
[![MIT License](https://img.shields.io/badge/License-MIT-16A34A)](LICENSE)

</div>

## Contents

- [Summary](#summary)
- [Repository map](#repository-map)
- [Reproduce](#reproduce)
- [Main figures](#main-figures)
- [Agent skill](#agent-skill)
- [Citation](#citation)
- [Licence](#licence)
- [Funding](#funding)

## Summary

Human-centred failures in cybersecurity are increasingly traced to transient emotional states. This study maps how emotional states shift susceptibility to the cognitive biases that matter in cyber-relevant decisions, and compares that map with the human experimental record. It has five parts:

1. **Taxonomy.** A PRISMA-informed systematic review yields a three-layer taxonomy of 258 cyber-relevant cognitive biases in 41 mechanistic clusters and 11 families, each with a technical definition ([`src/ontologies/taxonomy/resource/`](src/ontologies/taxonomy/resource/)).
2. **Emotion lexicon.** A lexicon of 239 emotional states, each rated on five affective components: valence, arousal, control, uncertainty and social orientation (V-A-C-U-S).
3. **Emotion-conditioned bias shift scores (ECBSS).** Five language models from five developers rate how each emotional state shifts susceptibility to each bias, relative to a neutral state, and mixed-effects models relate the shifts to the affective components.
4. **Reliability.** Repeated administrations of the same protocol give test-retest agreement, and the five models give agreement across models and developers.
5. **Meta-analytic benchmark.** A structured search and full-text extraction of human experiments that manipulate or measure an emotional state and measure a bias give 468 contrasts from 393 studies, pooled per bias family. The models also forecast the effect of each extracted contrast without seeing its result, and the forecasts are compared with the observed effects.

**Main results.** Across the 61,662 emotion-by-bias cells, 79.8% amplify susceptibility. Arousal amplifies ($\beta^{*}$ = 0.29 SD per SD), and perceived control (-0.27) and uncertainty (-0.18) attenuate as partial effects; valence carries no effect at given levels of the other components, and the structure replicates in each of the five models. Three-quarters of the variance within a bias family lies between its biases. The five-model map is reliable on re-administration (ICC(2,1) = .95). The human benchmark pools to g = 0.39 [0.34, 0.44], and the models' mean forecast of each contrast tracks the observed effects (r = .47 over 430 independent effects; calibration slope 0.96; within families r = .45).

The manuscript is [`paper/report/main.pdf`](paper/report/main.pdf) (source: [`main.tex`](paper/report/main.tex)). The study protocol was registered on the Open Science Framework before the bias-level elicitation: [osf.io/36q5c](https://osf.io/36q5c) (project [osf.io/46tnm](https://osf.io/46tnm); protocol and deviations log in [`src/protocol/`](src/protocol/)).

## Repository map

| Folder or file | Contents | Paper section |
| --- | --- | --- |
| [`paper/report/`](paper/report/) | Manuscript source (`main.tex`), compiled PDF (`main.pdf`) and references (`other/references.bib`) | All |
| [`paper/assets/figures/`](paper/assets/figures/) | The five main figures and every supplementary figure that `main.tex` includes, as PDF and PNG; generated, never edited by hand | Figures 1 to 5; Supplementary Figures |
| [`paper/assets/tables/`](paper/assets/tables/) | LaTeX tables included by `main.tex`; generated | Tables; Supplementary Tables |
| [`docs/prompts/`](docs/prompts/README.md) | Every prompt and response instruction given to a language model, one file per instrument, and the model settings of every instrument (model id, developer, provider, readout, calls per cell, temperature, reasoning); generated from the code by `src/analysis/export_prompts.py` | Methods; Code and Data Availability |
| [`docs/public_guide/`](docs/public_guide/README.md) | Illustrated guide for a wider audience, one poster per bias family, in English, Dutch, French and German, in two layouts (`normal/`, `to_scale/`) | Applies the map |
| [`src/ontologies/`](src/ontologies/) | The bias taxonomy (`taxonomy/taxonomy_cognitive_biases_cyberrelevant.json`), leaf definitions, and the emotion lexicon (`emotions/emotional_states.txt`) | Methods: Construction of the Cognitive Bias Taxonomy; Emotion Lexicon and Affective Component Scoring |
| [`src/taxonomy_review/`](src/taxonomy_review/README.md) | The systematic review behind the taxonomy: query grid, database harvests, deduplication, screening, construct extraction, consolidation, and the combined PRISMA flow (`review_flow.py`) | Methods: Construction of the Cognitive Bias Taxonomy; Supplementary Figure (PRISMA flow of the review) |
| [`src/cbias/`](src/cbias/) | Python package: command-line interface, OpenRouter client, affective component scoring, probability-weighted readout (`scoring/probability_weighted.py`) | Methods: Emotion Lexicon and Affective Component Scoring; Probability-weighted readout |
| [`src/reliability/`](src/reliability/README.md) | Elicitation runners and reliability: Stage 19 (test-retest), Stage 22 (five-model rescoring of the family-level instrument), Stage 23 (bias-level elicitation and benchmark mapping), the batching check, their settings (`settings/`) and offline tests (`tests/`) | Methods: Emotion-Conditioned Bias Shift Scores; Reliability of the Elicitation Protocol; Results: Reliability; Supplementary Results |
| [`src/analysis/`](src/analysis/) | Statistical analysis, figures and tables: `run_pipeline.py` (entry point), `statistical_analysis.py`, `advanced_analysis.py`, `visualizations_v2.py`, `visualizations_meta.py`, `fig_mapping_detail.py`, `generate_tables.py`, `export_prompts.py` | Methods: Statistical Analysis; Results; Supplementary Methods and Results |
| [`src/decision_models/`](src/decision_models/) | Structured decision models (Stage 25): `01_score_matrix.py` (matrix and retest), `02_benchmark_forecasts.py` (benchmark), `03_analysis.py` (comparison and Supplementary Figure S2) | Supplementary Methods S1 |
| [`src/meta_analysis/`](src/meta_analysis/README.md) | Meta-analytic benchmark (Stage 18), scripts `01_` to `11_`: search, deduplication, screening, full text, evidence packets, hand-coded extraction (`data/extractions_curated.tsv`), harmonisation to Hedges' *g*, random-effects models, per-contrast forecasts, agreement with the observed effects, tables | Methods: Meta-Analytic Benchmark; Results: Meta-Analytic Benchmark and Recovery of the Observed Effects; Supplementary Methods (meta-analytic benchmark) |
| [`src/review_stages/`](src/review_stages/) | One folder per numbered stage with its inputs and outputs (see below) | As per stage |
| [`src/protocol/`](src/protocol/) | Study protocol (`preregistration.md`) and the log of departures from it (`methodological_deviations.md`); the protocol is also on [OSF](https://osf.io/46tnm) | Code and Data Availability |
| [`skill/`](skill/) | Agent skill for cognitive vulnerability patching: the playbook and the complete bias-level map, usable on its own ([below](#agent-skill)) | Applies the map |
| [`docker/`](docker/), `Makefile`, `pyproject.toml` | Container image, convenience targets and package definition | |
| `.env.example` | Template of the local `.env` file (API key and paths) | |

### Numbered stages in `src/review_stages/`

| Stage | Folder | What it is |
| --- | --- | --- |
| 01 to 17 | `01_protocol` to `17_manuscript_preparation` | Stage scaffold of the `cbias` package (protocol, searches, screening, extraction, taxonomy, lexicon, calibration, scoring, freeze, manuscript). Empty placeholders except `12_emotion_dimension_calibration`, which holds the canonical V-A-C-U-S ratings of the 239 emotions |
| 18 | `18_meta_analytic_calibration` | Meta-analytic benchmark and per-contrast forecasts (`src/meta_analysis/`) |
| 19 | `19_reliability_test_retest` | Test-retest administrations and agreement metrics (`src/reliability/01` to `03` and `05`) |
| 20 | (not included) | Development panel on a subsample, superseded by Stage 22 |
| 21 | `21_taxonomy_review_round2` | Taxonomy review on open bibliographic databases (`src/taxonomy_review/`) |
| 22 | `22_full_rescore` | Family-level development rounds of the five models and their V-A-C-U-S ratings (the component scores of the paper are the five-model mean, `outputs/emotion_vacus_five_model_mean.csv`) (`src/reliability/06` to `08`) |
| 23 | `23_leaf_rescore` | The map of the paper: bias-level elicitation (239 emotions x 258 biases, five models), retest subsample, component retest, the five models' forecasts of the benchmark, the blinded mapping of its contrasts, the batching check and the analysis (`src/reliability/09` to `12`; matrices in `analysis/matrices/`; elicited on 15 and 16 Dec 2026 from the snapshots `deepseek-v4.1-flash-20260910`, `claude-haiku-5.5-20261007`, `gpt-6-luna-20260922`, `muse-ember-20261109` and `glm-5.3-flash-20260826`) |
| 24 | `24_taxonomy_review_round3` | Taxonomy review, round 3: bottom-up construction (`src/taxonomy_review/`, run with `--stage 24_taxonomy_review_round3`) |
| 25 | `25_structured_decision_models` | Supplementary comparison: the matrix, the retest subsample and the benchmark forecasts of five structured decision models (OpenRouter Decisions API), with the comparison against the language-model map (`src/decision_models/01` to `03`; Supplementary Methods S1, Supplementary Figure S2) |
| | `analysis_outputs` | Canonical datasets written by `src/analysis/run_pipeline.py`: the bias-level map (`ecbss_leaf.csv`), its family means, emotion clusters, profile groups, factor analysis and PCA. The statistics the manuscript reports come from `23_leaf_rescore/analysis/results.md` (map, components, reliability), `23_leaf_rescore/forecasts/reference_values.json` (agreement with the observed effects) and `18_meta_analytic_calibration/outputs/08_meta_results.json` (benchmark) |

## Reproduce

### Environment

Python 3.11 or later.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e .
cp .env.example .env        # then set OPENROUTER_API_KEY
```

`make setup` does the same. The API key is needed only for the steps that call a language model; it is read from the local `.env` file, which is listed in `.gitignore` and never committed. A container definition is in [`docker/`](docker/) (`docker compose -f docker/docker-compose.yml up --build`).

### Bias-level elicitation (calls the models; already run, results included)

```bash
.venv/bin/python src/reliability/09_leaf_rescore.py plan                      # live cost plan, no call
.venv/bin/python src/reliability/09_leaf_rescore.py run --max-usd 17.4         # matrix, retest subsample, component retest
.venv/bin/python src/reliability/06_full_rescore.py run --max-usd 3 --out-dir src/review_stages/23_leaf_rescore/forecasts \
    --contrasts src/review_stages/18_meta_analytic_calibration/outputs/07_effects_harmonised.csv --regimes deliberative:1 --parts forecasts
.venv/bin/python src/reliability/11_leaf_criterion_validity.py map --max-usd 2.6   # blinded mapping of the contrasts onto the biases
```

### Analysis, figures and tables (offline)

These steps make no network call and are deterministic.

```bash
.venv/bin/python src/reliability/10_leaf_analysis.py                # bias-level matrices, mixed models, reliability, agreement
.venv/bin/python src/reliability/12_forecast_reference_values.py    # agreement of the forecasts with the observed effects
.venv/bin/python src/analysis/run_pipeline.py                       # clusters, profiles, factor analysis, figures, tables
.venv/bin/python src/analysis/profile_clustering.py --matrix src/review_stages/analysis_outputs/ecbss_leaf.csv
.venv/bin/python src/analysis/export_prompts.py                     # docs/prompts/ with the model settings
make paper                                                          # compiles paper/report/main.tex with tectonic
```

| Output (in `paper/assets/`) | Script | Run by `run_pipeline.py` |
| --- | --- | --- |
| Figure 1 (`fig1_taxonomy_tree`), Figure 2 (`fig2_emotion_landscape`), Figure 4 (`fig4_cluster_family_heatmap`) | `src/analysis/visualizations_v2.py` | yes |
| Figure 3 (`fig3_mapping_detail`) | `src/analysis/fig_mapping_detail.py` | yes |
| Figure 5 (`fig5_meta_benchmark`) | `src/analysis/visualizations_meta.py` | yes |
| `figSPRISMA_review_flow`, `figS1_*`, `figS2_*`, `figS4_*`, `figS5_*` | `src/analysis/visualizations_v2.py` | yes |
| `figS_meta_prisma`, `figS_meta_forest`, `figS_meta_evidence` | `src/analysis/visualizations_meta.py` | yes |
| `figS_readout_investigation` | `src/analysis/fig_readout_investigation.py` | no |
| `figS_batching_check` | `src/reliability/12_batching_check.py` (calls the models) | no |
| `figS_reliability` (test-retest and cross-provider agreement) | `src/analysis/fig_reliability_leaf.py` | no |
| `figS_multilevel_map` (the map at every level of both hierarchies) | `src/analysis/fig_multilevel_map.py` | no |
| `figS_decision_models` (structured decision models) | `src/decision_models/03_analysis.py` | no |
| `table_mixed_effects`, `table2_top_pairs`, `table3_regression`, `tableS5_*`, `tableS8_*`, `tableS10_*`, `tableS_test_retest` | `src/analysis/generate_tables.py` | yes |
| `tableM1_meta_family`; study inventory [`src/meta_analysis/data/benchmark_studies.csv`](src/meta_analysis/data/benchmark_studies.csv) | `src/meta_analysis/11_generate_tables.py` | yes |

### Elicitation and benchmark (calls language models)

The Stage 22 and Stage 23 runners read their settings from `src/reliability/settings/`, send every call through one pinned OpenRouter endpoint per model and task, and cache every answer, so a stopped run resumes without repeating finished calls. Their `plan` step checks the endpoints without calling a model.

- Family-level instrument with five models (Stage 22): `src/reliability/06_full_rescore.py`, then `07_promote_full_rescore.py` and `08_full_rescore_analysis.py`; sequence in [`src/reliability/README.md`](src/reliability/README.md).
- Bias-level instrument (Stage 23): `src/reliability/09_leaf_rescore.py`, `10_leaf_analysis.py` and `11_leaf_criterion_validity.py`; runbook in [`src/review_stages/23_leaf_rescore/README.md`](src/review_stages/23_leaf_rescore/README.md).
- Structured decision models (Stage 25): `src/decision_models/01_score_matrix.py --run` (and `--retest`, then `--assemble`), `02_benchmark_forecasts.py`, then `03_analysis.py` (no calls; writes the comparison and its figure).
- Meta-analytic benchmark (Stage 18): eleven scripts run in order; runbook in [`src/meta_analysis/README.md`](src/meta_analysis/README.md).
- Taxonomy review: [`src/taxonomy_review/README.md`](src/taxonomy_review/README.md).

Offline checks of the elicitation engine and the bias-level analysis:

```bash
.venv/bin/python src/reliability/tests/test_rescore_offline.py
.venv/bin/python src/reliability/tests/test_criterion_validity_offline.py
```

## Main figures

**Figure 1. Taxonomy of cyber-relevant cognitive biases**

![Taxonomy of cyber-relevant cognitive biases](paper/assets/figures/fig1_taxonomy_tree.png)

Circular dendrogram of the three-layer taxonomy: families (coloured arcs and outer labels), mechanistic clusters (inner nodes) and leaf biases (labelled radially).

**Figure 2. Emotion landscape in affective component space**

![Emotion landscape in affective component space](paper/assets/figures/fig2_emotion_landscape.png)

UMAP projection of the emotion lexicon in V-A-C-U-S space, coloured by mean bias shift (A), arousal (B) and valence (C), and by *k*-means cluster (D).

**Figure 3. The emotion-by-bias map in detail**

![The emotion-by-bias map in detail](paper/assets/figures/fig3_mapping_detail.png)

Bias shifts in standard-deviation units: every emotion ranked by its mean shift over the 258 biases (A), all cells of each bias family (B), every bias at its mean shift within its family (C), the family profiles of the 12 emotions with the largest and the 12 with the smallest mean shift (D), and for each family its strongest amplifying and attenuating emotion (E).

**Figure 4. Cluster-by-family mean bias shift**

![Cluster-by-family mean bias shift](paper/assets/figures/fig4_cluster_family_heatmap.png)

Mean bias shift for each emotion cluster (rows) and bias family (columns), each cell the mean over the cluster's emotions and the family's biases, both margins hierarchically clustered. Attenuation of single biases is diluted in these means; it is shown per bias in Figure 3. Red indicates amplification and blue attenuation relative to a neutral state; asterisks mark cells whose bootstrap interval excludes zero.

**Figure 5. Meta-analytic benchmark and recovery of the observed effects by the per-contrast forecasts**

![Meta-analytic benchmark and recovery of the observed effects](paper/assets/figures/fig5_meta_benchmark.png)

Pooled Hedges' *g* per bias family with every independent effect (A); the per-contrast forecast against the observed effect (B); affective-component coefficients from the weighted meta-regression of the observed effects (C); bias-family means, observed against forecast (D).

## Agent skill

The folder [`skill/`](skill/) applies the map to design work and is usable on its own, without the rest of this repository. [`COGNITIVE_VULNERABILITY_PATCH.md`](skill/COGNITIVE_VULNERABILITY_PATCH.md) is a playbook for coding and design agents: from the decision points of an interface, flow, warning, prompt or AI output and the emotional states likely at each, it rates the cognitive vulnerabilities and turns them into design patches and user tests. [`ecbss_matrix.csv`](skill/ecbss_matrix.csv) is the complete bias-level map (239 states x 258 biases, five-model mean). To use it, copy the folder into a project or into an agent's skills folder (where the agent expects `SKILL.md`, rename the playbook); [`skill/README.md`](skill/README.md) gives the steps. Defensive use only.

## Citation

```bibtex
@misc{vanseveren2026cbias,
  title        = {Cognitive Bias Vulnerability Across Emotional States in Cyber-Relevant Decision Contexts},
  author       = {Van Severen, Stijn and Lo Bue, Salvatore and De Bie, Tijl},
  year         = {2026},
  howpublished = {\url{https://github.com/stvsever/research_paper_on_cognitive_biases_across_emotional_states_cyberrelevant}},
  note         = {Protocol: \url{https://osf.io/46tnm}}
}
```

## Licence

Released under the MIT License. See [LICENSE](LICENSE).

## Funding

<a href="https://cordis.europa.eu/project/id/101142229"><img src="docs/assets/erc-eu-funded.png" alt="Funded by the European Union (ERC, VIGILIA, 101142229)" height="90"></a>

This work was supported by the European Research Council (ERC) under the European Union's Horizon Europe research and innovation programme (Advanced Grant VIGILIA, grant agreement No. 101142229). Views and opinions expressed are those of the authors only and do not necessarily reflect those of the European Union or the European Research Council Executive Agency; neither the European Union nor the granting authority can be held responsible for them.
