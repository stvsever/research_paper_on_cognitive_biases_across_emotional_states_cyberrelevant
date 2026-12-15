# Prompts and protocols

Every instruction given to a language model in this study, one file per instrument, generated from the code by `src/analysis/export_prompts.py`. The model settings of every instrument are listed below the index ([Model settings](#model-settings)).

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

## Model settings

Generated from the settings files in `src/reliability/settings/`. Every call goes through one pinned OpenRouter endpoint per model and task, without fallback routing. Readout: *probability-weighted* is the stated sign times the probability-weighted magnitude of the value token (top-20 log-probabilities, one call); *mean of k samples* averages k independent calls (sign-conditioned for bias shift scores and sensitivity weights); *stated value* is the value in the JSON answer of one call.

### Affective component ratings (V-A-C-U-S)

Source: [`src/reliability/settings/full_rescore.yaml`](../../src/reliability/settings/full_rescore.yaml), `models[].scoring`.

| Model id | Developer | Provider | Readout | Calls per cell | Temperature | Reasoning |
| --- | --- | --- | --- | --- | --- | --- |
| `deepseek/deepseek-v4.1-flash` | DeepSeek | cohere (fp8) | probability-weighted | 1 | 0 | off |
| `anthropic/claude-haiku-5.5` | Anthropic | anthropic | mean of 5 samples | 5 | provider default (not settable) | off |
| `openai/gpt-6-luna` | OpenAI | openai (flex tier) | mean of 5 samples | 5 | provider default (not settable) | off |
| `meta/muse-ember` | Meta | meta | mean of 5 samples | 5 | 1 | minimal effort |
| `z-ai/glm-5.3-flash` | Z.ai | z-ai (fp8) | mean of 5 samples | 5 | 1 | minimal effort |

Complete administrations in Stage 22: DeepSeek V4.1 Flash (2); one for every other model.

### Emotion-conditioned bias shift scores, bias level

Source: [`src/reliability/settings/leaf_rescore.yaml`](../../src/reliability/settings/leaf_rescore.yaml), `models[].scoring`.

| Model id | Developer | Provider | Readout | Calls per cell | Temperature | Reasoning |
| --- | --- | --- | --- | --- | --- | --- |
| `deepseek/deepseek-v4.1-flash` | DeepSeek | cohere (fp8) | probability-weighted | 1 | 0 | off |
| `anthropic/claude-haiku-5.5` | Anthropic | anthropic | mean of 5 samples | 5 | provider default (not settable) | off |
| `openai/gpt-6-luna` | OpenAI | openai (flex tier) | mean of 5 samples | 5 | provider default (not settable) | off |
| `meta/muse-ember` | Meta | meta | stated value | 1 | 0 | minimal effort |
| `z-ai/glm-5.3-flash` | Z.ai | z-ai (fp8) | stated value | 1 | 0 | minimal effort |

One call scores one emotion against a randomised batch of at most 20 biases; calls per cell counts the independent calls that score each emotion-by-bias cell.

### Dimensional sensitivity weights, bias level

Source: [`src/reliability/settings/leaf_rescore.yaml`](../../src/reliability/settings/leaf_rescore.yaml), `models[].scoring`.

| Model id | Developer | Provider | Readout | Calls per cell | Temperature | Reasoning |
| --- | --- | --- | --- | --- | --- | --- |
| `deepseek/deepseek-v4.1-flash` | DeepSeek | cohere (fp8) | probability-weighted | 1 | 0 | off |
| `anthropic/claude-haiku-5.5` | Anthropic | anthropic | mean of 5 samples | 5 | provider default (not settable) | off |
| `openai/gpt-6-luna` | OpenAI | openai (flex tier) | mean of 5 samples | 5 | provider default (not settable) | off |
| `meta/muse-ember` | Meta | meta | stated value | 1 | 0 | minimal effort |
| `z-ai/glm-5.3-flash` | Z.ai | z-ai (fp8) | stated value | 1 | 0 | minimal effort |

One call scores one emotion against a randomised batch of at most 20 biases; calls per cell counts the independent calls that score each emotion-by-bias cell.

### Emotion-conditioned bias shift scores, bias-family level

Source: [`src/reliability/settings/full_rescore.yaml`](../../src/reliability/settings/full_rescore.yaml), `models[].scoring`.

| Model id | Developer | Provider | Readout | Calls per cell | Temperature | Reasoning |
| --- | --- | --- | --- | --- | --- | --- |
| `deepseek/deepseek-v4.1-flash` | DeepSeek | cohere (fp8) | probability-weighted | 1 | 0 | off |
| `anthropic/claude-haiku-5.5` | Anthropic | anthropic | mean of 5 samples | 5 | provider default (not settable) | off |
| `openai/gpt-6-luna` | OpenAI | openai (flex tier) | mean of 5 samples | 5 | provider default (not settable) | off |
| `meta/muse-ember` | Meta | meta | mean of 5 samples | 5 | 1 | minimal effort |
| `z-ai/glm-5.3-flash` | Z.ai | z-ai (fp8) | mean of 5 samples | 5 | 1 | minimal effort |

Complete administrations in Stage 22: DeepSeek V4.1 Flash (2); one for every other model.

### Dimensional sensitivity weights, bias-family level

Source: [`src/reliability/settings/full_rescore.yaml`](../../src/reliability/settings/full_rescore.yaml), `models[].scoring`, models with `profiles: true`.

| Model id | Developer | Provider | Readout | Calls per bias family | Temperature | Reasoning |
| --- | --- | --- | --- | --- | --- | --- |
| `deepseek/deepseek-v4.1-flash` | DeepSeek | cohere (fp8) | stated value | 1 | 0 | off |

Per administration.

### Composite (blended) emotional states

Not set in the settings files: `src/analysis/statistical_analysis.py` reads the model and provider from the environment (`OPENROUTER_MODEL`, `OPENROUTER_PROVIDER`) and uses the probability-weighted readout, one call per blended state and bias family. The cached scores in `src/review_stages/analysis_outputs/composite_blend_cache.json` were elicited with `deepseek/deepseek-v4.1-flash`.

### Per-contrast forecast of Hedges' g

Source: [`src/reliability/settings/full_rescore.yaml`](../../src/reliability/settings/full_rescore.yaml), `models[].forecasts`; temperature and reasoning per regime as in `forecast_one` of `src/reliability/06_full_rescore.py`.

| Model id | Developer | Provider | Readout | Calls per contrast | Temperature | Reasoning |
| --- | --- | --- | --- | --- | --- | --- |
| `deepseek/deepseek-v4.1-flash` | DeepSeek | deepinfra (fp8) | stated forecast | rubric 1, direct 1, deliberative 3 | 0 | rubric: off; direct: off; deliberative: on |
| `anthropic/claude-haiku-5.5` | Anthropic | anthropic | stated forecast | deliberative 3 | provider default (not settable) | deliberative: on |
| `openai/gpt-6-luna` | OpenAI | openai (flex tier) | stated forecast | deliberative 3 | provider default (not settable) | deliberative: on |
| `meta/muse-ember` | Meta | meta | stated forecast | deliberative 3 | 0 | deliberative: low effort |
| `z-ai/glm-5.3-flash` | Z.ai | z-ai (fp8) | stated forecast | deliberative 3 | 0 | deliberative: low effort |

Calls per contrast and regime. Regimes: rubric (the bias shift rubric), direct (Hedges' g) and deliberative (Hedges' g after reasoning); the mean of the deliberative administrations is the forecast of a model.

### Blinded mapping of extracted contrasts onto emotions and biases

Source: [`src/reliability/settings/leaf_rescore.yaml`](../../src/reliability/settings/leaf_rescore.yaml), `criterion_validity.mapping.coders`; model id and endpoint from `src/reliability/settings/full_rescore.yaml`.

| Model id | Developer | Provider | Readout | Calls per contrast | Temperature | Reasoning |
| --- | --- | --- | --- | --- | --- | --- |
| `deepseek/deepseek-v4.1-flash` | DeepSeek | deepinfra (fp8) | stated value | 1 | 0 | off |
| `anthropic/claude-haiku-5.5` | Anthropic | anthropic | stated value | 1 | provider default (not settable) | off |

Two independent coders.
