# Prompts and protocols

Every instruction given to a language model in this study, one file per instrument, generated from the code by `src/analysis/export_prompts.py`. Decoding settings, endpoints and providers are in `config/`.

| Instrument | What it does | Paper |
| --- | --- | --- |
| [Affective component ratings (V-A-C-U-S)](01_affective_components.md) | Rates one emotion term on valence, arousal, control/coping, uncertainty and social orientation. | Methods 2.2 |
| [Emotion-conditioned bias shift scores, bias level](02_bias_shift_bias_level.md) | Scores how one emotional state shifts susceptibility to each bias of a randomised batch (at most 19 per call). | Methods 2.3.1 |
| [Dimensional sensitivity weights, bias level](03_sensitivity_weights_bias_level.md) | Rates how each affective component modulates susceptibility to each bias (analytical benchmark). | Methods 2.3.3 |
| [Emotion-conditioned bias shift scores, bias-family level](04_bias_shift_family_level.md) | Family-level instrument of the administrations reported in the current results and in the supplement. | Results; Supplementary Results S5 |
| [Dimensional sensitivity weights, bias-family level](05_sensitivity_weights_family_level.md) | Family-level sensitivity weights of the analytical benchmark in the current results. | Supplementary Results S4 |
| [Composite (blended) emotional states](06_composite_emotions.md) | Scores blended emotional states for the non-additivity analysis. | Supplementary Methods S2 |
| [Per-contrast forecast of Hedges' g](07_per_contrast_forecast.md) | Blinded forecast of the harmonised effect size of one extracted contrast, with an 80% prediction interval and a sign probability. | Methods 2.5.2 |
| [Blinded mapping of extracted contrasts onto emotions and biases](08_leaf_mapping_of_contrasts.md) | Codes the emotion and the bias of each extracted contrast onto the lexicon and the taxonomy, blind to the result. | Supplementary Methods S1 |
| [Taxonomy review: construct extraction (extraction agents)](../../src/taxonomy_review/EXTRACTION_PROTOCOL.md) | Written protocol followed by the extraction agents | Methods 2.1 |
| [Meta-analytic benchmark: effect extraction from full texts (extraction agents)](../../src/meta_analysis/EXTRACTION_PROTOCOL.md) | Written protocol followed by the extraction agents | Methods 2.5.1; Supplementary Methods S1 |
