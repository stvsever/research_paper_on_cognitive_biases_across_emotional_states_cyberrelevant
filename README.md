<div align="center">

# Cognitive Bias Vulnerability Across Emotional States in Cyber-Relevant Decision Contexts

**Stijn Van Severen**<sup>1</sup> <a href="https://orcid.org/0009-0003-9181-966X"><img src="https://orcid.org/sites/default/files/images/orcid_16x16.png" alt="ORCID iD" width="14" height="14"></a> &nbsp;&nbsp; **Salvatore Lo Bue**<sup>2</sup> <a href="https://orcid.org/0000-0001-7521-3404"><img src="https://orcid.org/sites/default/files/images/orcid_16x16.png" alt="ORCID iD" width="14" height="14"></a> &nbsp;&nbsp; **Tijl De Bie**<sup>1</sup> <a href="https://orcid.org/0000-0002-2692-7504"><img src="https://orcid.org/sites/default/files/images/orcid_16x16.png" alt="ORCID iD" width="14" height="14"></a>

<sup>1</sup> Department of Electronics and Information Systems, Ghent University, Ghent, Belgium<br>
<sup>2</sup> Department of Life Sciences, Royal Military Academy, Brussels, Belgium

[![Paper](https://img.shields.io/badge/Paper-PDF-8A2BE2)](paper/report/main.pdf)
[![Registration](https://img.shields.io/badge/Registration-OSF%2036q5c-0F766E)](https://osf.io/36q5c)
[![Agent skill](https://img.shields.io/badge/Agent%20skill-cognitive%20vulnerability%20patching-B45309)](skill/cognitive-vulnerability-patch/SKILL.md)
[![CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-16A34A)](LICENSE)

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

| Folder | Contents |
| --- | --- |
| [`paper/`](paper/README.md) | Manuscript ([`main.pdf`](paper/report/main.pdf), [`main.tex`](paper/report/main.tex)), figures and tables; which code produces each part of the paper |
| [`src/ontologies/`](src/ontologies/README.md) | The bias taxonomy with a definition for every bias, cluster and family, and the emotion lexicon |
| [`src/taxonomy_review/`](src/taxonomy_review/README.md) | Systematic review behind the taxonomy |
| [`src/reliability/`](src/reliability/README.md) | Elicitation runners for the language models and the reliability analyses |
| [`src/meta_analysis/`](src/meta_analysis/README.md) | Meta-analytic benchmark of human experiments and the per-contrast forecasts |
| [`src/decision_models/`](src/decision_models/README.md) | Supplementary comparison with structured decision models |
| [`src/analysis/`](src/analysis/README.md) | Statistical analysis, figures and tables |
| [`src/cbias/`](src/cbias/README.md) | Python package: command-line interface, OpenRouter client, scoring |
| [`src/review_stages/`](src/review_stages/README.md) | Inputs and outputs of every numbered stage, including the bias-level map |
| [`src/protocol/`](src/protocol/README.md) | Registered protocol and the log of departures from it |
| [`docs/prompts/`](docs/prompts/README.md) | Every prompt given to a language model, with the model settings |
| [`docs/public_guide/`](docs/public_guide/README.md) | Illustrated guide for a wider audience in English, Dutch, French and German |
| [`skill/`](skill/README.md) | Agent skill for cognitive vulnerability patching ([below](#agent-skill)) |

## Reproduce

Python 3.11 or later. All model outputs are included, so the analysis, figures, tables and paper rebuild offline and deterministically:

```bash
python3.11 -m venv .venv && .venv/bin/python -m pip install -e .
.venv/bin/python src/reliability/10_leaf_analysis.py
.venv/bin/python src/reliability/12_forecast_reference_values.py
.venv/bin/python src/analysis/run_pipeline.py
make paper
```

Steps that call language models need an OpenRouter key in a local `.env` file (`cp .env.example .env`; never committed). The full offline pipeline and which script writes each figure and table are in [`src/analysis/README.md`](src/analysis/README.md); the numbered stages and how to rerun the elicitation, the benchmark and the reviews are in [`src/review_stages/README.md`](src/review_stages/README.md). A container definition is in [`docker/`](docker/).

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

The folder [`skill/`](skill/README.md) holds an agent skill in the open Agent Skills format, usable on its own without the rest of this repository. [`cognitive-vulnerability-patch/SKILL.md`](skill/cognitive-vulnerability-patch/SKILL.md) guides coding, design and review agents to find the decision points where an emotional state makes a security, privacy or trust decision go wrong, rate the risk on OWASP-style likelihood and impact scales with CAPEC and ATT&CK tags, and patch it in proportion, from removing the dependence on the judgment to in-the-moment support, with an optional evaluation plan. It ships with the complete bias-level map ([`ecbss_matrix.csv`](skill/cognitive-vulnerability-patch/assets/ecbss_matrix.csv), 239 states x 258 biases), a query and rating script and focused references. To use it, copy the folder into the folder from which an agent loads skills; [`skill/README.md`](skill/README.md) gives the steps. Defensive use only.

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

Released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0). See [LICENSE](LICENSE).

## Funding

<a href="https://cordis.europa.eu/project/id/101142229"><img src="docs/assets/erc-eu-funded.png" alt="Funded by the European Union (ERC, VIGILIA, 101142229)" height="90"></a>

The research leading to these results was funded by the European Union (ERC, VIGILIA, 101142229), and the Flemish Government under the “Onderzoeksprogramma Artificiële Intelligentie (AI) Vlaanderen” programme. Views and opinions expressed are however those of the authors only and do not necessarily reflect those of the European Union or the European Research Council Executive Agency. Neither the European Union nor the granting authority can be held responsible for them.
