# Paper

The manuscript source is [`report/main.tex`](report/main.tex) and the compiled PDF [`report/main.pdf`](report/main.pdf); figures and tables are generated into [`assets/`](assets/) (see [`src/analysis/README.md`](../src/analysis/README.md)). Compile with `make paper` from the repository root.

## Code and data behind each part of the paper

| Folder or file | Contents | Paper section |
| --- | --- | --- |
| [`paper/report/`](../paper/report/) | Manuscript source (`main.tex`), compiled PDF (`main.pdf`) and references (`other/references.bib`) | All |
| [`paper/assets/figures/`](../paper/assets/figures/) | The five main figures and every supplementary figure that `main.tex` includes, as PDF and PNG; generated, never edited by hand | Figures 1 to 5; Supplementary Figures |
| [`paper/assets/tables/`](../paper/assets/tables/) | LaTeX tables included by `main.tex`; generated | Tables; Supplementary Tables |
| [`docs/prompts/`](../docs/prompts/README.md) | Every prompt and response instruction given to a language model, one file per instrument, and the model settings of every instrument (model id, developer, provider, readout, calls per cell, temperature, reasoning); generated from the code by `src/analysis/export_prompts.py` | Methods; Code and Data Availability |
| [`docs/public_guide/`](../docs/public_guide/README.md) | Illustrated guide for a wider audience, one poster per bias family, in English, Dutch, French and German, in two layouts (`normal/`, `to_scale/`) | Applies the map |
| [`src/ontologies/`](../src/ontologies/) | The bias taxonomy (`taxonomy/taxonomy_cognitive_biases_cyberrelevant.json`), leaf definitions, and the emotion lexicon (`emotions/emotional_states.txt`) | Methods: Construction of the Cognitive Bias Taxonomy; Emotion Lexicon and Affective Component Scoring |
| [`src/taxonomy_review/`](../src/taxonomy_review/README.md) | The systematic review behind the taxonomy: query grid, database harvests, deduplication, screening, construct extraction, consolidation, and the combined PRISMA flow (`review_flow.py`) | Methods: Construction of the Cognitive Bias Taxonomy; Supplementary Figure (PRISMA flow of the review) |
| [`src/cbias/`](../src/cbias/) | Python package: command-line interface, OpenRouter client, affective component scoring, probability-weighted readout (`scoring/probability_weighted.py`) | Methods: Emotion Lexicon and Affective Component Scoring; Probability-weighted readout |
| [`src/reliability/`](../src/reliability/README.md) | Elicitation runners and reliability: Stage 19 (test-retest), Stage 22 (five-model rescoring of the family-level instrument), Stage 23 (bias-level elicitation and benchmark mapping), the batching check, their settings (`settings/`) and offline tests (`tests/`) | Methods: Emotion-Conditioned Bias Shift Scores; Reliability of the Elicitation Protocol; Results: Reliability; Supplementary Results |
| [`src/analysis/`](../src/analysis/) | Statistical analysis, figures and tables: `run_pipeline.py` (entry point), `statistical_analysis.py`, `advanced_analysis.py`, `visualizations_v2.py`, `visualizations_meta.py`, `fig_mapping_detail.py`, `generate_tables.py`, `export_prompts.py` | Methods: Statistical Analysis; Results; Supplementary Methods and Results |
| [`src/decision_models/`](../src/decision_models/) | Structured decision models (Stage 25): `01_score_matrix.py` (matrix and retest), `02_benchmark_forecasts.py` (benchmark), `03_analysis.py` (comparison and Supplementary Figure S2) | Supplementary Methods S1 |
| [`src/meta_analysis/`](../src/meta_analysis/README.md) | Meta-analytic benchmark (Stage 18), scripts `01_` to `11_`: search, deduplication, screening, full text, evidence packets, hand-coded extraction (`data/extractions_curated.tsv`), harmonisation to Hedges' *g*, random-effects models, per-contrast forecasts, agreement with the observed effects, tables | Methods: Meta-Analytic Benchmark; Results: Meta-Analytic Benchmark and Recovery of the Observed Effects; Supplementary Methods (meta-analytic benchmark) |
| [`src/review_stages/`](../src/review_stages/) | One folder per numbered stage with its inputs and outputs ([stage list](../src/review_stages/README.md)) | As per stage |
| [`src/protocol/`](../src/protocol/) | Study protocol (`preregistration.md`) and the log of departures from it (`methodological_deviations.md`); the protocol is also on [OSF](https://osf.io/46tnm) | Code and Data Availability |
| [`skill/`](../skill/) | Agent skill for cognitive vulnerability patching in the Agent Skills format: workflow, risk rating, patch library, query script and the complete bias-level map, usable on its own ([details](../README.md#agent-skill)) | Applies the map |
| [`docker/`](../docker/), `Makefile`, `pyproject.toml` | Container image, convenience targets and package definition | |
| `.env.example` | Template of the local `.env` file (API key and paths) | |
