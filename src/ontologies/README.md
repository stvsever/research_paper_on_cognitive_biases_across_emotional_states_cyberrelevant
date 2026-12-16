# Ontologies

The two inputs that define the map: the cognitive-bias taxonomy (the columns) and the emotion lexicon (the rows).

## `taxonomy/`

A three-layer taxonomy of 258 cyber-relevant cognitive biases, grouped by mechanism into 41 clusters and 11 families. How it was built: [`src/taxonomy_review/`](../taxonomy_review/README.md).

| File | Contents |
| --- | --- |
| `taxonomy_cognitive_biases_cyberrelevant.json` | The hierarchy (families, clusters, biases) that every script reads |
| `leaf_definitions.json` | Label and one-sentence technical definition of each of the 258 biases; the definitions appear in the elicitation prompts |
| `upper_level_definitions.json` | Definitions of the 41 clusters and 11 families |
| `leaf_definitions_review.md` | Review table of the bias definitions, with notes on near-duplicate and nested pairs; read by `src/reliability/10_leaf_analysis.py pairs` |
| [`resource/`](taxonomy/resource/README.md) | The open taxonomy resource: `taxonomy.csv` and `taxonomy.json`, one row per bias with its cluster, family and the definition at every level |
| `export_taxonomy_resource.py` | Writes `resource/` from the three JSON files above |

## `emotions/`

`emotional_states.txt` lists the 239 emotional states (comma-separated). Their affective component ratings (valence, arousal, control, uncertainty, social orientation) are in `src/review_stages/22_full_rescore/outputs/emotion_vacus_five_model_mean.csv`, and their six clusters in `src/review_stages/analysis_outputs/emotion_cluster_labels.csv`.
