# Stage 22: full rescoring with the five-model set

Run on 12 December 2026 (15:52 to 17:26), complete. Script: `src/reliability/06_full_rescore.py`. Configuration: `src/reliability/settings/full_rescore.yaml`. Promotion: `src/reliability/07_promote_full_rescore.py`. Analysis: `src/reliability/08_full_rescore_analysis.py`.

## Design

The five models are those of the authors' LLM-assisted scoping review. DeepSeek V4.1 Flash is the primary coder; Claude Haiku 5.5 (Anthropic), GPT-6 Luna (OpenAI), Muse Ember (Meta) and GLM-5.3 Flash (Z.ai) are the cross-provider coders.

| Part | Primary (DeepSeek V4.1 Flash) | Each cross-provider coder |
| --- | --- | --- |
| V-A-C-U-S ratings, 239 emotions | 2 administrations (test-retest) | 1 administration |
| ECBSS matrix, 2,629 cells | 2 administrations | 1 administration (full matrix, not a subsample) |
| Family sensitivity profiles, 11 | 2 administrations | not elicited |
| Forecasts of the 316 contrasts | rubric x1, *g* direct x1, *g* deliberative x3 | *g* deliberative x3 |
| Estimator check | readout against a 5-sample mean on 132 cells | not run |

The prompts are the unchanged v1 instrument for every model. Each model uses one pinned provider per task, 8-bit or better for open-weight models, with no data collection and a `max_price` ceiling. The primary's forecasts ran on DeepInfra's standard fp8 tier: its flex tier was degraded during the run (no forecast returned), so the standard tier replaced it before any forecast was stored.

## Resolution: no rounded scores

A cell is never a single rounded integer. Each model's score is an expectation over its own answer distribution:

- **DeepSeek V4.1 Flash: probability-weighted readout.** One call at temperature 0 returns the top-20 log-probabilities of the value token; the score is the stated sign times the probability-weighted mean magnitude. Cohere (fp8) returns them; CoreWeave lists them but sends none. DeepSeek writes every number up to three digits as one token.
- **Claude Haiku, GPT-6 Luna, Muse Ember and GLM-5.3 Flash: mean of five samples.** No usable log-probabilities (none returned, or GLM's tokenizer splits numbers: 780 becomes "7" + "80"). The score is the modal sign of five independent samples (zero counts as non-negative) times the mean magnitude of the samples with that sign, the sampling analogue of the readout. The plain mean and all five values are stored.
- **Guard.** The readout stops with an error when a number continues in the next token.

## Runner

- Every finished item is appended to a JSONL cache at once (`outputs/<model>/cache/`, not in git), so a stopped run resumes without paying twice.
- A per-call ledger (`outputs/spend_ledger.jsonl`, not in git) carries the spend over restarts; the cap holds over all runs. `--reserve-usd` stops the run when the OpenRouter account balance falls to the reserve.
- Models run in parallel, each with a scoring pool and a forecast pool. Up to six attempts per call with jittered back-off (longer after 429 and 5xx), then up to two further passes over items that still failed. HTTP 402 or a key limit stops the run.
- A live dashboard in the terminal (also `outputs/progress.txt`).

```bash
python3 src/reliability/06_full_rescore.py plan                    # live prices, no paid call
python3 src/reliability/06_full_rescore.py run --max-usd 18 --reserve-usd 2.70 --key-file <env file>
python3 src/reliability/06_full_rescore.py assemble                # rebuild outputs from the caches, no calls
python3 src/reliability/07_promote_full_rescore.py
python3 src/analysis/run_pipeline.py --force
RETEST_RUNS=<a1>,<a2> python3 src/reliability/03_test_retest_metrics.py
python3 src/meta_analysis/06_validate_extractions.py   # then 07, 08, 10, 11 (block profiles and clusters follow the new ratings)
python3 src/reliability/08_full_rescore_analysis.py
```

## Cost

Planned against actual: `plan/cost_actual.md`. USD 13.92 spent of USD 14.50 planned (69,417 calls including retries). Re-scoring one bias family with all five models costs about USD 0.70.

| Model | USD planned | USD spent |
| --- | ---: | ---: |
| DeepSeek V4.1 Flash | 3.57 | 3.81 |
| Claude Haiku 5.5 | 3.46 | 3.47 |
| GPT-6 Luna | 1.05 | 1.03 |
| Muse Ember | 3.46 | 2.86 |
| GLM-5.3 Flash | 2.96 | 2.75 |
| **Total** | **14.50** | **13.92** |

## Results (analysis/panel_results.json)

- Primary readout: 2,139 distinct cell values (25 for the stated integers; r = .97 between them).
- Test-retest of the primary (Stage 19 outputs): ECBSS ICC(2,1) .892 (stated integers also .892); 7.7% of cells change sign and carry 96% of the squared disagreement (r = .996 in the others); components .997; weights r .965.
- Five coders on 2,629 cells: ICC(2,1) .58, ICC(2,5) .87; r with the primary .57 to .71.
- Component coefficients (own ratings): arousal +, control -, uncertainty -, valence + in all five; social orientation -0.05 to +0.04.
- Forecasts: r = .34 to .43 per model; five-model ensemble r = .43 [.31, .54], slope 0.94.
- Estimator check (132 primary cells): sign-conditioned five-sample mean against readout r = .78, plain mean r = .83; disagreement concentrated where the sign probability is below .80.

## Smoke test (12 Dec 2026, USD 0.08)

The reports are in `smoke/`. Fixes made during the smoke test: the flex tiers of OpenAI and DeepInfra need `service_tier: flex`; reasoning cannot be switched off for GLM and Muse, so both run at `effort: minimal`; Near AI rate-limited GLM at four parallel calls, so GLM uses the Z.ai endpoint.
