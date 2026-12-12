# Full rescore: cost at live OpenRouter prices (2026-12-12)

## By model

| Model | Role | Endpoint (scoring; forecasts) | Calls | USD | USD with margin |
|---|---|---|---:|---:|---:|
| DeepSeek V4.1 Flash | primary | cohere/fp8; deepinfra/fp8/flex | 7,998 | 3.57 | 4.28 |
| Claude Haiku 5.5 | cross-provider | anthropic; anthropic | 15,288 | 3.46 | 4.16 |
| GPT-6 Luna | cross-provider | openai/flex; openai/flex | 15,288 | 1.05 | 1.26 |
| Muse Ember | cross-provider | meta; meta | 15,288 | 3.46 | 4.15 |
| GLM-5.3 Flash | cross-provider | z-ai/fp8; z-ai/fp8 | 15,288 | 2.96 | 3.55 |
| **Total** | | | **69,150** | **14.50** | **17.40** |

## By task

| Model | Role | Readout | Task | Calls | Tokens in / out (M) | USD |
|---|---|---|---|---:|---:|---:|
| DeepSeek V4.1 Flash | primary | log-probabilities | V-A-C-U-S ratings | 478 | 0.29 / 0.13 | 0.14 |
| DeepSeek V4.1 Flash | primary | log-probabilities | ECBSS cells | 5,258 | 3.17 / 0.08 | 0.67 |
| DeepSeek V4.1 Flash | primary | log-probabilities | Family sensitivity profiles | 22 | 0.01 / 0.00 | 0.00 |
| DeepSeek V4.1 Flash | primary | log-probabilities | Forecasts, rubric regime | 316 | 0.21 / 0.04 | 0.04 |
| DeepSeek V4.1 Flash | primary | log-probabilities | Forecasts, g direct | 316 | 0.49 / 0.06 | 0.07 |
| DeepSeek V4.1 Flash | primary | log-probabilities | Forecasts, g deliberative | 948 | 1.51 / 7.04 | 2.53 |
| DeepSeek V4.1 Flash | primary | log-probabilities | Estimator check (readout vs samples) | 660 | 0.40 / 0.04 | 0.11 |
| Claude Haiku 5.5 | cross-provider | mean of 5 samples | V-A-C-U-S ratings | 1,195 | 1.03 / 0.51 | 0.36 |
| Claude Haiku 5.5 | cross-provider | mean of 5 samples | ECBSS cells | 13,145 | 13.05 / 2.60 | 2.61 |
| Claude Haiku 5.5 | cross-provider | mean of 5 samples | Forecasts, g deliberative | 948 | 2.24 / 0.56 | 0.50 |
| GPT-6 Luna | cross-provider | mean of 5 samples | V-A-C-U-S ratings | 1,195 | 0.73 / 0.29 | 0.11 |
| GPT-6 Luna | cross-provider | mean of 5 samples | ECBSS cells | 13,145 | 8.00 / 1.37 | 0.74 |
| GPT-6 Luna | cross-provider | mean of 5 samples | Forecasts, g deliberative | 948 | 1.49 / 0.51 | 0.20 |
| Muse Ember | cross-provider | mean of 5 samples | V-A-C-U-S ratings | 1,195 | 0.74 / 0.42 | 0.29 |
| Muse Ember | cross-provider | mean of 5 samples | ECBSS cells | 13,145 | 8.12 / 3.77 | 2.70 |
| Muse Ember | cross-provider | mean of 5 samples | Forecasts, g deliberative | 948 | 1.49 / 0.65 | 0.47 |
| GLM-5.3 Flash | cross-provider | mean of 5 samples | V-A-C-U-S ratings | 1,195 | 0.74 / 0.29 | 0.26 |
| GLM-5.3 Flash | cross-provider | mean of 5 samples | ECBSS cells | 13,145 | 8.16 / 2.26 | 2.36 |
| GLM-5.3 Flash | cross-provider | mean of 5 samples | Forecasts, g deliberative | 948 | 1.50 / 0.24 | 0.34 |
| **Total** | | | | **69,150** | **53.4 / 20.9** | **14.50** |
| **With 20% margin** | | | | | | **17.40** |
