| Model | Readout | Passes | Calls | Tokens per call (prompt / completion) | USD per pass | USD | USD with margin |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash | logprob | 2 | 6,214 | 1,192 / 308 | 1.35 | 2.71 | 3.25 |
| Claude Haiku 5.5 | sample_mean, k = 5 | 5 | 15,535 | 1,893 / 350 | 1.13 | 5.66 | 6.79 |
| GPT-6 Luna | sample_mean, k = 5 | 5 | 15,535 | 1,193 / 312 | 0.43 | 2.14 | 2.57 |
| Muse Ember | sample_mean, k = 5 | 5 | 15,535 | 1,202 / 714 | 1.48 | 7.42 | 8.90 |
| GLM-5.3 Flash | sample_mean, k = 5 | 5 | 15,535 | 1,210 / 528 | 1.38 | 6.92 | 8.30 |
| **Total** | | | 68,354 | | | **24.83** | **29.80** |

Smoke tests spent USD 0.03. Committed (plan with 20% margin plus smoke tests): USD 29.83 of the USD 50.00 cap. Prices checked 2026-12-12T21:38:57Z; token source: smoke test.
Highest common k for the cross-provider coders within the cap: 5; greedy per model: haiku 5, luna 5, muse 5, glm 5.
