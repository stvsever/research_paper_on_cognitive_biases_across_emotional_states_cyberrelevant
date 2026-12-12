| Model | Readout | Passes | Calls | Tokens per call (prompt / completion) | USD per pass | USD | USD with margin |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash | logprob | 2 | 7,648 | 1,080 / 252 | 1.44 | 2.88 | 3.46 |
| Claude Haiku 5.5 | sample_mean, k = 5 | 5 | 19,120 | 1,738 / 290 | 1.22 | 6.10 | 7.32 |
| GPT-6 Luna | sample_mean, k = 5 | 5 | 19,120 | 1,092 / 260 | 0.46 | 2.29 | 2.74 |
| Muse Ember | sample_mean, k = 5 | 5 | 19,120 | 1,096 / 584 | 1.54 | 7.68 | 9.22 |
| GLM-5.3 Flash | sample_mean, k = 5 | 5 | 19,120 | 1,100 / 490 | 1.57 | 7.84 | 9.40 |
| **Total** | | | 84,128 | | | **26.78** | **32.14** |

Smoke tests spent USD 0.01. Committed (plan with 20% margin plus smoke tests): USD 32.16 of the USD 50.00 cap. Prices checked 2026-12-12T17:57:05Z; token source: smoke test.
Highest common k for the cross-provider coders within the cap: 5; greedy per model: haiku 5, luna 5, muse 5, glm 5.
