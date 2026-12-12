# Stage 22: full rescoring with the five-model set

Prepared on 12 December 2026, **not run yet**. The run starts after the team decides on it. Script: `src/reliability/06_full_rescore.py`. Configuration: `config/full_rescore.yaml`.

## Design

The five models are those of the authors' LLM-assisted scoping review. DeepSeek V4.1 Flash is the primary coder; Claude Haiku 5.5 (Anthropic), GPT-6 Luna (OpenAI), Muse Ember (Meta) and GLM-5.3 Flash (Z.ai) are the cross-provider coders.

| Part | Primary (DeepSeek V4.1 Flash) | Each cross-provider coder |
| --- | --- | --- |
| V-A-C-U-S ratings, 239 emotions | 2 administrations (test-retest) | 1 administration |
| ECBSS matrix, 2,629 cells | 2 administrations | 1 administration (full matrix, not a subsample) |
| Family sensitivity profiles, 11 | 2 administrations | not elicited |
| Forecasts of the 316 contrasts | rubric x1, *g* direct x1, *g* deliberative x3 | *g* deliberative x3 |
| Estimator check | readout against a 5-sample mean on 132 cells | not run |

The prompts are the unchanged v1 instrument for every model. Each model uses one pinned provider per task, 8-bit or better for open-weight models, with no data collection and a `max_price` ceiling.

## Resolution: no rounded scores

A cell is never a single rounded integer. Each model's score is an expectation over its own answer distribution:

- **DeepSeek V4.1 Flash: probability-weighted readout.** One call at temperature 0 returns the top-20 log-probabilities of the value token, and the score is the stated sign times the probability-weighted mean magnitude. Of the providers that list log-probabilities, Cohere (fp8) returns them; CoreWeave lists them but sends none. DeepSeek writes every number up to three digits as one token.
- **Claude Haiku, GPT-6 Luna and Muse Ember: mean of five samples.** No provider of these models returns log-probabilities. The score is the modal sign of five independent samples, times the mean magnitude of the samples with that sign, which mirrors the readout. The plain mean and all five values are stored as well.
- **GLM-5.3 Flash: mean of five samples.** Its endpoints return log-probabilities, but its tokenizer splits some numbers (780 becomes "7" + "80"), so a single-token readout is not valid for it.
- **Guard.** The readout code now stops with an error when a number continues in the next token, so a split number can never be read silently.

## Smoke test (12 Dec 2026, USD 0.08 in total)

| Model | Endpoint | Cells scored | Cells not on a multiple of 10 |
| --- | --- | --- | --- |
| DeepSeek V4.1 Flash | cohere/fp8 | 4/4 | 4/4 (20 candidates each) |
| GPT-6 Luna | openai/flex | 4/4 | 4/4 |
| GLM-5.3 Flash | z-ai/fp8 | 4/4 | 3/4 |
| Claude Haiku 5.5 | anthropic | 4/4 | 2/4 |
| Muse Ember | meta | 4/4 | 2/4 |

Component ratings, forecasts and profiles all ran.

Fixes made during the smoke test:
- the flex tiers of OpenAI and DeepInfra need `service_tier: flex`;
- reasoning cannot be switched off for GLM and Muse, so both run at `effort: minimal`, which is about 2.5 times cheaper than `low`;
- Near AI rate-limited GLM at four parallel calls, so GLM uses the Z.ai endpoint.

The reports are in `smoke/`.

## Cost at live prices

The tables are in `plan/cost_table.md` and `plan/cost_plan.json`. Token use per call comes from the smoke test. The deliberative forecasts use the Stage 20 panel runs over all 316 contrasts.

| Model | Calls | USD | With 20% margin |
| --- | ---: | ---: | ---: |
| DeepSeek V4.1 Flash (primary) | 7,998 | 3.57 | 4.28 |
| Claude Haiku 5.5 | 15,288 | 3.46 | 4.16 |
| GPT-6 Luna | 15,288 | 1.05 | 1.26 |
| Muse Ember | 15,288 | 3.46 | 4.15 |
| GLM-5.3 Flash | 15,288 | 2.96 | 3.55 |
| **Total** | **69,150** | **14.50** | **17.40** |

Recompute the plan before the run: `python3 src/reliability/06_full_rescore.py plan` (free).

## Run

```bash
export OPENROUTER_API_KEY=...        # or --key-file <env file>; never printed
python3 src/reliability/06_full_rescore.py plan
python3 src/reliability/06_full_rescore.py run --max-usd 18
```

The run resumes from what is on disk and stops issuing requests at the cap. `--only v41flash` runs the primary first.

Outputs go to `outputs/<model>/a<n>/`, in the same file formats as the primary pipeline:
- `emotion_vacus.csv`;
- `ecbss_direct.csv` and `ecbss_raw.csv`;
- `bias_sensitivity_profiles.json`;
- `outputs/<model>/forecast_<regime>_r<n>.csv`.
