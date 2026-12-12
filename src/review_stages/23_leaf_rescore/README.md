# Stage 23: leaf-level ECBSS

Status on 12 December 2026: implemented, checked offline, smoke-tested with real calls (USD 0.015) and planned. The full run has not been started; it waits for the team's approval.

Script: `src/reliability/09_leaf_rescore.py`. Configuration: `config/leaf_rescore.yaml`. Engine shared with Stage 22: `src/reliability/_rescore_engine.py`. Offline checks: `src/reliability/tests/test_rescore_offline.py`.

## Aim

The ECBSS at the highest resolution of the taxonomy: every emotion against every leaf bias, 239 x 241 = 57,599 cells per model, with the five-model set of Stage 22. DeepSeek V4.1 Flash is the primary coder; Claude Haiku 5.5, GPT-6 Luna, Muse Ember and GLM-5.3 Flash are the cross-provider coders. A call per cell would pay the system prompt and context once per cell instead of once per batch, at about five times the cost, so items are batched.

## Design

### Instrument

- **System prompt.** The family-level ECBSS system prompt of Stage 22 (`rl.ECBSS_SYSTEM_PROMPT`: scale, direction, resolution anchors, cyber-relevant decision contexts, neutral referent, appraisal and dual-process basis), with two edits so that it speaks of single biases: "susceptibility to cognitive bias families" becomes "susceptibility to individual cognitive biases", and "the direction the bias family predicts" becomes "the direction the bias predicts". Nothing else changes; the script stops if the Stage 22 text no longer contains either phrase.
- **User prompt.** The emotion is named once, followed by the Stage 22 context and neutral-comparison sentences. The leaves follow in the drawn order, each on one line under a neutral item code in presented order (`i01` to `i16`), with its label and definition from `src/ontologies/taxonomy/leaf_definitions.json`. The family and cluster are never shown, to avoid family-level anchoring. One added instruction asks for each bias to be rated on its own against the neutral baseline, not relative to the other items.
- **Answer.** JSON without a rationale: `{"scores": [{"item": "i01", "ecbss": <int>}, ...]}`, in the presented order.
- **Taxonomy.** `taxonomy_cognitive_biases_cyberrelevant_v3.json` when it exists, otherwise `taxonomy_cognitive_biases_cyberrelevant.json` (241 leaves, 11 families, 41 clusters). A real run stops when the file does not have 241 leaves or when any leaf lacks a definition.
- **Instrument version.** A hash of the system prompt, the user template and every label and definition (`instrument_hash`, `7aba65b26d` at the smoke test) is part of every cache id, so an edited definition, taxonomy or seed never reuses an earlier answer.

### Batching and randomisation

- One call scores one emotion against one batch. The 241 leaves are cut into 16 batches: one of 16 and fifteen of 15.
- For every model, administration or sample, and emotion, a fresh permutation of all 241 leaves is drawn and cut into the 16 batches. The generator is seeded with the first eight bytes of `sha256("<seed>|<model>|<tag>|<emotion>")`, where the stage seed is 20261213 and the tag is `a1`, `a2` (primary administrations) or `a1s1` to `a1s5` (coder samples). The draw is reproducible, and batch composition and position differ across emotions, administrations, samples and models.
- Families are mixed within batches: over 2,868 checked draws (three models, four tags, 239 emotions) every batch held at least four of the eleven families, and the typical smallest batch of a draw held six. Order and batch effects are therefore randomised, and estimable because every scored cell stores `emotion, leaf_id, family, cluster, batch, position, batch_size, item_code, call_id` (plus the OpenRouter generation id and provider).

### Readout and checks

- **Primary, DeepSeek V4.1 Flash** (Cohere fp8, temperature 0, reasoning off, top-20 log-probabilities). Every `"ecbss"` value in the token stream is read with the probability-weighted readout (`pw.read_values`: stated sign times the probability-weighted mean magnitude). A call is accepted only when the JSON holds every presented item code exactly once, the readout finds exactly one value per item, and each read value equals the stated JSON value in answer order. Any mismatch, and any number split across tokens (the guard in `read_values`), fails the attempt and the call is retried. Values map to leaves by item code, so an answer in another order is still mapped correctly (and flagged in `presented_order`). Two administrations for test-retest, each with its own randomisation.
- **Cross-provider coders** (endpoints, temperatures and reasoning settings as in `config/full_rescore.yaml`). k = 5 independent samples per cell, each from its own call with its own randomised batching, so each cell gets five values from five different calls and five different batch contexts. The cell score is the sign-conditioned mean of Stage 22 (modal sign, zero counted non-negative, times the mean of the samples on that side; `_rescore_engine.sign_conditioned`). The plain mean, the standard deviation, the share on the modal side and all samples are stored.

### Choice of k

The plan with measured tokens leaves room for k = 5 for every coder (USD 32.16 committed of USD 50), so k is at its maximum for all four. Equal k keeps the coders' cell precision comparable. `plan` also reports the highest common k and a greedy per-model k that would fit should prices or token counts rise.

## Resolution per model

| Model | Cell score | Smoke test |
| --- | --- | --- |
| DeepSeek V4.1 Flash | readout, continuous | 482 cells: 467 distinct readout values against 81 distinct stated integers; every stated value a multiple of 10, 17% a multiple of 100; r = .988 between readout and stated; mean absolute difference 29 points; 20 numeric candidates at every value; median probability of the stated value .35; no sign flips |
| Claude Haiku 5.5 | mean of 5 samples | 61 values, 28 distinct, 11% multiples of 50 |
| GPT-6 Luna | mean of 5 samples | 61 values, 24 distinct, 52% multiples of 50 |
| Muse Ember | mean of 5 samples | 61 values, 48 distinct, 26% multiples of 50 |
| GLM-5.3 Flash | mean of 5 samples | 61 values, 21 distinct, 79% multiples of 50 |

The coders answer on a coarse grid; the mean of five samples from five calls in five different batch contexts gives intermediate values and a per-cell dispersion.

## Cost plan

`plan` reads the live prices of the pinned endpoints (`https://openrouter.ai/api/v1/models/<id>/endpoints`, free), uses the tokens per call measured in the smoke test, adds the 20% margin, adds the smoke-test spend, and stops with an error when the total exceeds the USD 50 cap. Checked 12 December 2026, 17:57 UTC (`plan/cost_table.md`, `plan/cost_plan.json`):

| Model | Readout | Passes | Calls | Tokens per call (prompt / completion) | USD | USD with margin |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash | readout | 2 administrations | 7,648 | 1,080 / 252 | 2.88 | 3.46 |
| Claude Haiku 5.5 | k = 5 | 5 samples | 19,120 | 1,738 / 290 | 6.10 | 7.32 |
| GPT-6 Luna | k = 5 | 5 samples | 19,120 | 1,092 / 260 | 2.29 | 2.74 |
| Muse Ember | k = 5 | 5 samples | 19,120 | 1,096 / 584 | 7.68 | 9.22 |
| GLM-5.3 Flash | k = 5 | 5 samples | 19,120 | 1,100 / 490 | 7.84 | 9.40 |
| **Total** | | | **84,128** | | **26.78** | **32.14** |

With the smoke test (USD 0.015) the stage commits USD 32.16 of the USD 50 cap. Completion tokens include reasoning for Muse Ember (339 per call) and GLM-5.3 Flash (236 per call), measured on four calls each; reasoning length varies, which the margin and the remaining USD 17.84 below the cap absorb. All five endpoints were live at the configured price ceilings, and Cohere returns log-probabilities.

**Account.** At the smoke test the OpenRouter balance was USD 4.55, so USD 1.85 above the USD 2.70 reserve. The run stops on its own when the balance reaches the reserve; the planned run with margin (USD 32.14) needs about USD 30.30 more on the account.

## Smoke test (12 December 2026, USD 0.015)

Primary: 2 emotions (alarmed, amused) x all 16 batches of administration 1. Each coder: 1 emotion (curious) x 4 batches x 1 sample. Cap USD 0.25, reserve USD 2.70.

| Model | Calls | Items read | Retries | Spend USD |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash | 32 / 32 | 482 / 482 | 0 | 0.0098 |
| Claude Haiku 5.5 | 4 / 4 | 61 / 61 | 0 | 0.0013 |
| GPT-6 Luna | 4 / 4 | 61 / 61 | 0 | 0.0005 |
| Muse Ember | 4 / 4 | 61 / 61 | 0 | 0.0015 |
| GLM-5.3 Flash | 4 / 4 | 61 / 61 | 0 | 0.0016 |

- Every item value was read, every leaf appeared exactly once per emotion, every answer kept the presented order, and no attempt failed (no split number, no count or order mismatch, no HTTP error).
- Note on a diagnostic: one primary cell of 482 (stated +70) has a sign probability of 0. The sign-probability diagnostic in `probability_weighted.py` counts only whitespace-only candidates as the positive alternative; when the tokenizer writes the space and the digits as one token, the positive mass is not counted. The value itself keeps the stated sign and is unaffected; Stage 22 has no such cell (lowest sign probability .50 in both administrations). Treat `p_sign` as a diagnostic only.

Reports: `smoke/smoke_report_20261212-185631.json` (summary and every call), `smoke/cells_<model>.csv` (one row per scored cell with the randomisation fields), `smoke/token_profile.json` (tokens per call, read by `plan`).

## Outputs

`outputs/<model>/a<n>/` per model and administration (the coders have one administration with five samples):

| File | Content |
| --- | --- |
| `cells_long.csv` | One row per scored value: emotion, leaf_id, family, cluster, sample (coders), batch, position, batch_size, item_code, call_id, ecbss; for the primary also ecbss_stated, p_sign, p_mode, n_candidates; presented_order, provider, generation_id |
| `cells.csv` | Coders: one row per cell with the sign-conditioned score, plain mean, standard deviation, share on the modal side and the five samples |
| `ecbss_matrix.csv` | 239 x 241 cell scores (emotions in lexicon order, leaves in taxonomy order); written only when the administration is complete |
| `ecbss_stated_matrix.csv` | Primary: the stated integers, 239 x 241 |
| `readout_diagnostics.json` | Primary: distinct values (readout and stated), heaping shares, readout against stated, candidate counts, sign and mode probabilities, answer order, mean score by position |
| `run_metadata.json` | Model, endpoint, settings, seed, randomisation tags, instrument hash, taxonomy and definitions files (with a hash), calls and cells done |

`outputs/run_metadata_<time>.json` holds the spend by model, the failed attempts by kind and the state of every part. Per-call caches (`outputs/<model>/cache/`), the spend ledger and `progress.txt` stay local (`.gitignore`).

## Runner

The engine of Stage 22, factored into `src/reliability/_rescore_engine.py` without a change in behaviour and imported by both stages: a per-item JSONL cache (a stopped run resumes without paying twice), a per-call spend ledger whose cap holds over restarts, the account reserve (`--reserve-usd`), models in parallel with their own pools, up to six attempts per call with jittered back-off plus two further passes over failed items, a stop on HTTP 402 or a key limit, and the live dashboard (`outputs/progress.txt`). The run cap is the approved cap minus what the smoke tests spent, and never more than the account balance minus the reserve. `run` repeats the plan at live prices first and does not start when the plan exceeds the cap.

Stage 22 after the refactor: `06_full_rescore.py assemble` rebuilds all 51 of its output files byte for byte identical to the files before the change, and its caches and ledger are untouched. A Stage 22 run through the shared engine was also checked offline.

## Offline checks

```bash
.venv/bin/python src/reliability/tests/test_rescore_offline.py
```

Nine checks with a fake OpenRouter (no request leaves the machine; outputs go to a temporary directory), all passing: randomisation reproducible and distinct across administration, emotion, model and seed; every leaf exactly once per emotion and pass; the 16 + 15 x 15 partition; prompt content (emotion once, codes in order, no family name); the readout checks (count, order, split guard) and the readout values; item-to-leaf mapping, including answers in shuffled order; injected first-attempt faults (HTTP 500, split number, stated value that differs from the token stream, missing item) retried and recovered; a run stopped by HTTP 402 and resumed without requesting any cached item again, with the ledger carried over; the spend cap; assembly of the long CSV, cells, matrices and diagnostics, reproduced exactly by `assemble`; the smoke test and the plan, including the error when the plan exceeds the cap; the sign-conditioned mean against the Stage 22 formula; and a Stage 22 run through the shared engine.

## Commands after approval

```bash
python3 src/reliability/09_leaf_rescore.py plan       # live prices; stops when the plan exceeds the cap
python3 src/reliability/09_leaf_rescore.py run --max-usd 50 --reserve-usd 2.70 --key-file <env file>
python3 src/reliability/09_leaf_rescore.py assemble   # rebuild outputs from the caches, no calls
```

Rerun the same `run` command to resume after a stop. `--only v41flash` (or any comma-separated model keys) restricts the run to some models. Expected wall time, estimated from the smoke test: about one to one and a half hours, bounded by GLM-5.3 Flash (about 9 s per call with reasoning, 40 parallel calls).
