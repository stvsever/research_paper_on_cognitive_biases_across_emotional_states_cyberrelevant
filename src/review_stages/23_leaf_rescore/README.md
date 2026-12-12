# Stage 23: leaf-level ECBSS

Status on 12 December 2026: implemented with at most 20 biases per call, checked offline, smoke-tested with real calls (USD 0.030 over two smoke tests) and planned. The analysis stage is ready and tested end to end on synthetic data. The full run has not been started; it waits for the team's approval and an account top-up.

Runner: `src/reliability/09_leaf_rescore.py`. Analysis: `src/reliability/10_leaf_analysis.py`. Configuration: `config/leaf_rescore.yaml`. Engine shared with Stage 22: `src/reliability/_rescore_engine.py`. Offline checks: `src/reliability/tests/test_rescore_offline.py`.

## Runbook (after approval)

All commands from the repository root. Nothing below edits the manuscript.

1. **Top-up check** (free):
   `python3 src/reliability/09_leaf_rescore.py balance --key-file <env file>`
   This prints the OpenRouter balance, the room above the USD 2.70 reserve and what the run still needs. On 12 December the room was USD 1.82 against USD 29.80 needed, so the account needs at least USD 27.98 more. The run does not fail without a top-up: it stops at the reserve and resumes after one.
2. **Plan at live prices** (free):
   `python3 src/reliability/09_leaf_rescore.py plan`
   This writes `plan/cost_table.md` and `plan/cost_plan.json` and stops with an error when the plan with its 20% margin, plus what the smoke tests spent, exceeds USD 50.
3. **Run:**
   `python3 src/reliability/09_leaf_rescore.py run --max-usd 50 --reserve-usd 2.70 --key-file <env file>`
   - `run` repeats the plan first and does not start when it exceeds the cap.
   - Progress is shown live and written to `outputs/progress.txt`.
   - Ctrl-C stops safely, and the same command resumes without paying twice.
   - `--only v41flash` (or other comma-separated keys) restricts the run to some models.
   - **Expected duration:** about one to one and a half hours, bounded by GLM-5.3 Flash (about 9 s per call with minimal reasoning in the first smoke test, 40 calls in parallel). The primary takes about 10 minutes.
   - **Expected cost:** USD 24.83 at the prices of 12 December, USD 29.80 with the margin.
4. **Assemble** (no calls; `run` already assembles at the end, so this only rebuilds the outputs from the caches):
   `python3 src/reliability/09_leaf_rescore.py assemble`
5. **Analysis** (no calls; about half a minute and at most about 1.3 GB of memory at full size):
   `python3 src/reliability/10_leaf_analysis.py`
   This writes `analysis/leaf_results.json`, `analysis/results.md`, `analysis/tables/*.csv` and `analysis/matrices/*.csv`.

## Aim

The ECBSS at the highest resolution of the taxonomy: every emotion against every leaf bias, with the five-model set of Stage 22. That is 239 x 241 = 57,599 cells per model. DeepSeek V4.1 Flash is the primary coder; Claude Haiku 5.5, GPT-6 Luna, Muse Ember and GLM-5.3 Flash are the cross-provider coders. A call per cell would pay the system prompt and context once per cell instead of once per batch, at several times the cost, so items are batched.

## Design

### Instrument

- **System prompt.** The family-level ECBSS system prompt of Stage 22 (`rl.ECBSS_SYSTEM_PROMPT`): scale, direction, resolution anchors, cyber-relevant decision contexts, neutral referent, and the appraisal and dual-process basis. Two edits make it speak of single biases:
  - "susceptibility to cognitive bias families" becomes "susceptibility to individual cognitive biases";
  - "the direction the bias family predicts" becomes "the direction the bias predicts".

  Nothing else changes. The script stops if the Stage 22 text no longer contains either phrase.
- **User prompt.**
  - The emotion is named once, followed by the Stage 22 context and neutral-comparison sentences.
  - The leaves follow in the drawn order, one per line, under a neutral item code in presented order (`i01` to at most `i20`; `i19` at the current size). Each line gives the leaf's label and its definition from `src/ontologies/taxonomy/leaf_definitions.json`.
  - The family and cluster are never shown, to avoid family-level anchoring.
  - One added instruction asks for each bias to be rated on its own against the neutral baseline, not relative to the other items.
- **Answer.** JSON without a rationale: `{"scores": [{"item": "i01", "ecbss": <int>}, ...]}`, in the presented order.
- **Taxonomy.** `taxonomy_cognitive_biases_cyberrelevant_v3.json` when it exists, otherwise `taxonomy_cognitive_biases_cyberrelevant.json` (241 leaves, 11 families, 41 clusters). A real run stops when the file does not have 241 leaves or when any leaf lacks a definition.
- **Instrument version.** One hash covers the system prompt, the user template, the batch-size limit, the number of batches and every label and definition. It is part of every cache id (`instrument_hash` `e59b5fdc6d` at the current smoke test; `7aba65b26d` was the 16-batch layout). An edited definition, taxonomy, seed or batch size therefore never reuses an earlier answer.

### Batching and randomisation

- **At most 20 biases per call.** One call scores one emotion against one batch. The fewest batches that respect the limit, as equal as possible: 241 leaves go into 13 batches, seven of 19 and six of 18.
- **Seeded draw.** For every model, administration or sample, and emotion, a fresh permutation of all 241 leaves is drawn and cut into the 13 batches.
  - The generator is seeded with the first eight bytes of `sha256("<seed>|<model>|<tag>|<emotion>")`.
  - The stage seed is 20261213. The tag is `a1` or `a2` for the primary administrations, and `a1s1` to `a1s5` for the coder samples.
  - The draw is reproducible, and batch composition and position differ across emotions, administrations, samples and models.
- **Mixed families.** Families are mixed within batches, so order and batch effects are randomised.
- **Stored fields.** Every scored cell stores `emotion, leaf_id, family, cluster, batch, position, batch_size, item_code, call_id`, plus the OpenRouter generation id and provider. Order and batch effects are therefore also estimable.

### Readout and checks

- **Primary, DeepSeek V4.1 Flash** (Cohere fp8, temperature 0, reasoning off, top-20 log-probabilities).
  - Every `"ecbss"` value in the token stream is read with the probability-weighted readout (`pw.read_values`: stated sign times the probability-weighted mean magnitude).
  - A call is accepted only when three checks hold: the JSON holds every presented item code exactly once; the readout finds exactly one value per item; each read value equals the stated JSON value, in answer order.
  - Any mismatch, and any number split across tokens (the guard in `read_values`), fails the attempt and the call is retried.
  - Values map to leaves by item code, so an answer in another order is still mapped correctly (and flagged in `presented_order`).
  - Two administrations for test-retest, each with its own randomisation.
- **Cross-provider coders** (endpoints, temperatures and reasoning settings as in `config/full_rescore.yaml`).
  - k = 5 independent samples per cell, as in Stage 22. Each sample comes from its own call with its own randomised batching, so each cell gets five values from five different calls and batch contexts.
  - The cell score is the sign-conditioned mean of Stage 22: the modal sign (zero counted non-negative) times the mean of the samples on that side (`_rescore_engine.sign_conditioned`).
  - The plain mean, the standard deviation, the share on the modal side and all samples are stored.

### Choice of k

k = 5 for every coder, as in Stage 22. The plan with measured tokens leaves room for it: USD 29.83 committed of USD 50. Equal k keeps the coders' cell precision comparable. `plan` also reports the highest common k and a greedy per-model k that would fit should prices or token counts rise.

## Cost plan

`plan` works as follows:
- it reads the live prices of the pinned endpoints (`https://openrouter.ai/api/v1/models/<id>/endpoints`, free);
- it uses the tokens per call measured in the smoke test at the current batch size (a token profile measured at another batch size is ignored);
- it adds the 20% margin and the smoke-test spend;
- it stops with an error when the total exceeds the USD 50 cap.

Checked 12 December 2026, 21:39 UTC (`plan/cost_table.md`, `plan/cost_plan.json`):

| Model | Readout | Passes | Calls | Tokens per call (prompt / completion) | USD | USD with margin |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash | readout | 2 administrations | 6,214 | 1,192 / 308 | 2.71 | 3.25 |
| Claude Haiku 5.5 | k = 5 | 5 samples | 15,535 | 1,893 / 350 | 5.66 | 6.79 |
| GPT-6 Luna | k = 5 | 5 samples | 15,535 | 1,193 / 312 | 2.14 | 2.57 |
| Muse Ember | k = 5 | 5 samples | 15,535 | 1,202 / 714 | 7.42 | 8.90 |
| GLM-5.3 Flash | k = 5 | 5 samples | 15,535 | 1,210 / 528 | 6.92 | 8.30 |
| **Total** | | | **68,354** | | **24.83** | **29.80** |

- **Margin and cap.** With the two smoke tests (USD 0.030) the stage commits USD 29.83 of the USD 50 cap.
- **Reasoning tokens.** Completion tokens include reasoning for Muse Ember (402 per call) and GLM-5.3 Flash (222 per call), measured on four calls each. Reasoning length varies; the margin and the remaining USD 20.17 below the cap absorb it.
- **Endpoints.** All five were live at the configured price ceilings, and Cohere returns log-probabilities.
- **Compared with the 16-batch layout.** Batches of 19 and 18 instead of 15 and 16 cut the calls from 84,128 to 68,354 and the planned cost from USD 26.78 to USD 24.83.

## Smoke test at 19 and 18 items per call (12 December 2026, USD 0.015)

Design: the primary scored 2 emotions (alarmed, amused) x all 13 batches of administration 1, that is 14 calls of 19 items and 12 of 18. Each coder scored 1 emotion (curious) x batches 1, 2, 12 and 13 of sample 1, that is 2 calls of 19 and 2 of 18. Cap USD 0.10, reserve USD 2.70.

| Model | Calls (19 items, 18 items) | Items read | Retries | Providers | Spend USD |
| --- | --- | ---: | ---: | --- | ---: |
| DeepSeek V4.1 Flash | 26 / 26 (14, 12) | 482 / 482 | 0 | Cohere | 0.0094 |
| Claude Haiku 5.5 | 4 / 4 (2, 2) | 74 / 74 | 0 | Anthropic | 0.0015 |
| GPT-6 Luna | 4 / 4 (2, 2) | 74 / 74 | 0 | OpenAI | 0.0006 |
| Muse Ember | 4 / 4 (2, 2) | 74 / 74 | 0 | Meta | 0.0019 |
| GLM-5.3 Flash | 4 / 4 (2, 2) | 74 / 74 | 0 | Z.AI | 0.0018 |

- **Checks.** Every item value was read, every leaf appeared exactly once per emotion, and every answer kept the presented order. Each read value matched the stated value. No attempt failed: no split number, no count or order mismatch, no HTTP error.
- **Primary resolution.** 472 distinct readout values against 84 distinct stated integers. Every stated value is a multiple of 10, 38% a multiple of 50 and 22% a multiple of 100. Readout and stated correlate at r = .984, with a mean absolute difference of 30 points. Every value had 20 numeric candidates; the median probability of the stated value was .35. There were no sign flips, and no cell had a sign probability of 0 this time.
- **Coders.** Distinct values on 74 items: Haiku 33, Luna 27, Muse 61, GLM 20. Shares at multiples of 50: .14, .35, .15 and .84. The mean of five samples from five calls in five batch contexts gives intermediate values and a per-cell dispersion.
- **Sign-probability diagnostic.** The first smoke test (16 batches) had one primary cell with a sign probability of 0. The diagnostic in `probability_weighted.py` counts only whitespace-only candidates as the positive alternative, so it misses the positive mass when the tokenizer writes the space and the digits as one token. The value itself keeps the stated sign and is unaffected. Treat `p_sign` as a diagnostic only.

Reports:
- `smoke/smoke_report_20261212-223849.json`: summary and every call.
- `smoke/cells_<model>.csv`: one row per scored cell, with the randomisation fields.
- `smoke/token_profile.json`: tokens per call, tagged with the batch size and read by `plan`.

The first smoke test (16 batches, USD 0.015) is kept in `smoke/archive_16_batches/`, and its spend still counts towards the cap.

## Outputs of the run

`outputs/<model>/a<n>/`, per model and administration (the coders have one administration with five samples):

| File | Content |
| --- | --- |
| `cells_long.csv` | One row per scored value: emotion, leaf_id, family, cluster, sample (coders), batch, position, batch_size, item_code, call_id, ecbss; for the primary also ecbss_stated, p_sign, p_mode, n_candidates; presented_order, provider, generation_id |
| `cells.csv` | Coders: one row per cell with the sign-conditioned score, plain mean, standard deviation, share on the modal side and the five samples |
| `ecbss_matrix.csv` | 239 x 241 cell scores (emotions in lexicon order, leaves in taxonomy order); written only when the administration is complete |
| `ecbss_stated_matrix.csv` | Primary: the stated integers, 239 x 241 |
| `readout_diagnostics.json` | Primary: distinct values (readout and stated), heaping shares, readout against stated, candidate counts, sign and mode probabilities, answer order, mean score by position |
| `run_metadata.json` | Model, endpoint, settings, seed, batch size and number of batches, randomisation tags, instrument hash, taxonomy and definitions files (with a hash), calls and cells done |

- `outputs/run_metadata_<time>.json` holds the spend by model, the failed attempts by kind and the state of every part.
- Per-call caches (`outputs/<model>/cache/`), the spend ledger and `progress.txt` stay local (`.gitignore`).

## Analysis (`10_leaf_analysis.py`)

The script reads the assembled Stage 23 outputs, plus each model's Stage 22 family matrix and V-A-C-U-S ratings (the primary as the mean of its two administrations). It writes:
- `analysis/leaf_results.json`;
- `analysis/results.md`, a short report;
- `analysis/tables/`: retest by family, coder pairwise r, leaf to family by family, component R2, slopes, summary and correlations with VIFs, near-duplicate agreement, randomisation effects and by position, within-cell agreement;
- `analysis/matrices/`: per coder, the primary per administration and as their mean, and the five-coder consensus.

Sections:

- **a. Matrices.**
  - The 239 x 241 matrix per coder.
  - The primary as the mean of its two administrations.
  - The five-coder consensus (mean of the five).
- **b. Primary test-retest at leaf level.**
  - ICC(2,1), ICC(3,1), SEM, SDC and agreement bands, with the Stage 19 definitions (checked against `src/meta_analysis/_lib.py`).
  - Sign flips: their share and their share of the squared disagreement.
  - The same statistics by family and for the stated integers.
  - The retest r of the leaf deviations from the family profile.
- **c. Five-coder agreement.**
  - ICC(2,1), ICC(2,5) and pairwise r over 57,599 cells.
  - The same ICCs on the leaf deviations alone.
- **d. Leaf to family**, per model and for the consensus.
  - The mean over a family's leaves, correlated with the Stage 22 family score per emotion (all cells and per family).
  - The share of within-family variance between leaves, split into leaf main effect and leaf x emotion.
  - The reliability of the leaf x emotion variance against the measurement error: from the retest for the primary, from the sample dispersion for the coders. Leaf resolution adds information to the extent that this reliability and the retest of the leaf deviations are high.
- **e. Components at leaf level.**
  - Family-specific slopes, never a common slope across families, because valence effects differ in sign across families.
  - Within-family R2, and cross-validated R2 with ten folds over emotions. Three specifications are compared: valence only, five components, and five components with leaf-specific slopes.
  - A crossed random-intercepts model (emotion; leaf nested in family) with family-specific slopes, its variance components and slopes with SEs.
  - An emotion-level permutation test per component, and for A, C, U and S jointly beyond V (Freedman-Lane, 2,000 permutations).
  - Component correlations and VIFs (V and C correlate .82 across emotions).
- **f. Near-duplicate pairs.**
  - The data file `near_duplicate_pairs.csv` is built from the notes in `leaf_definitions_review.md` (`10_leaf_analysis.py pairs`). It holds 48 pairs: 25 near-duplicates and 17 nested pairs, analysed together as flagged overlaps, plus 2 counterparts (such as halo and horn effect), 2 siblings and 2 explicitly distinguished pairs kept as contrasts.
  - Each pair is compared with all other pairs from the same two families. The headline statistic is the correlation of the leaf deviations from the family profile. Same-family leaves share the family profile, so their raw profiles correlate highly for any pair; the raw r and the mean absolute difference are reported beside it.
- **g. Randomisation checks.**
  - Position in batch and batch size, on the score: a mixed model with emotion, leaf and call random intercepts. The call intercept captures a shift shared by all items of a call.
  - Batch-mate context: the leave-one-out mean of the batch-mates' scores from the independent passes, relative to the emotion. It is fitted with emotion and leaf random intercepts and cluster-robust SEs by emotion. A call intercept would compare items within a call, where the leave-one-out mean is mechanically lower for the item with the higher own value.
  - All three effects again on the within-cell deviation, with within-cell centred predictors and cluster-robust SEs.
  - The call-shift variance, and for the coders the agreement between the five samples within a cell: ICC(1,1), ICC(1,5), sign unanimity.

Implementation notes:
- **Mixed models.** Fitted by exact REML for crossed random intercepts, through Henderson's mixed-model equations on the profiled restricted likelihood. The call factor is absorbed through the Schur complement, so 288,000 rows with 15,535 calls fit in seconds. The fits match statsmodels (offline check), and the optimiser uses several starts plus coordinate-wise grid searches because the likelihood is flat where a variance ratio is negligible.
- **Robust standard errors.** In a simulation of this design, cluster-robust SEs by emotion were nominal at 239 emotions (5.0% rejections at the 5% level). At 40 emotions they were somewhat liberal (10.7%).

**On the smoke cells** (`python3 src/reliability/10_leaf_analysis.py smoke`, written to `analysis/smoke/`): two emotions in one administration allow only parts of sections a, d, f and g.
- d: the leaf mean per family correlates r = .63 with the Stage 22 family score over the 22 cells, and 84% of the within-family variance lies between leaves.
- f: flagged pairs differ by 114 points on average, against 229 for other pairs from the same families (mean similarity percentile .74).
- g: position effect 2.35 points per step [-1.39, 6.10]; batch of 19 against 18: -10.2 [-61.3, 40.8].
- Not possible on these cells: retest, coder agreement, the component models, batch-mate context and within-cell agreement.

## Runner

The engine of Stage 22 is factored into `src/reliability/_rescore_engine.py` without a change in behaviour, and both stages import it. It provides:
- a per-item JSONL cache, so a stopped run resumes without paying twice;
- a per-call spend ledger whose cap holds over restarts;
- the account reserve (`--reserve-usd`);
- models in parallel, each with its own pools;
- up to six attempts per call with jittered back-off, plus two further passes over failed items;
- a stop on HTTP 402 or a key limit;
- the live dashboard (`outputs/progress.txt`).

The run cap is the approved cap minus what the smoke tests spent, and never more than the account balance minus the reserve.

Stage 22 after the refactor and after this follow-up: `06_full_rescore.py assemble` rebuilds all 51 of its output files byte for byte identical to the files before any change, and its caches and ledger are untouched (checked again on 12 December after the batch-size change).

## Offline checks

```bash
.venv/bin/python src/reliability/tests/test_rescore_offline.py
```

Fourteen checks with a fake OpenRouter, all passing. No request leaves the machine, outputs go to a temporary directory, and the fake's noise is seeded per prompt, so results do not depend on thread timing. They cover:

- **Randomisation and prompt.**
  - Randomisation reproducible, and distinct across administration, emotion, model and seed.
  - The partition into 13 batches of 19 and 18; every leaf exactly once per emotion and pass.
  - Prompt content: emotion once, codes in order, no family name.
- **Readout and runner.**
  - The readout checks (count, order, split guard) and the readout values.
  - Item-to-leaf mapping, including answers in shuffled order.
  - Injected first-attempt faults retried and recovered: HTTP 500, split number, stated value that differs from the token stream, missing item.
  - A run stopped by HTTP 402 and resumed without requesting any cached item again, with the ledger carried over.
  - The spend cap.
  - Assembly, reproduced exactly by `assemble`.
  - The smoke test (at least one 19-item call per model), and the plan, including the error when it exceeds the cap.
  - The sign-conditioned mean against the Stage 22 formula, and a Stage 22 run through the shared engine.
- **Analysis.**
  - REML against statsmodels, with two crossed factors and with the absorbed call factor.
  - The retest statistics against the Stage 19 helper.
  - The near-duplicate pair file.
  - The smoke-mode analysis.
  - **The full chain** run, assemble and `10_leaf_analysis.py` on a synthetic study with planted structure: 40 emotions, k = 2, family-specific slopes with valence of opposite signs across families, no effect of S, leaf-specific slopes, identical parameters within flagged near-duplicate groups, a call shift, and no effect of position, batch size or batch-mates. The analysis recovers:
    - the slopes (r > .97 with the planted values, valence signs right in every family);
    - five components over valence only and leaf slopes over family slopes in cross-validated R2;
    - permutation p < .01 for V, A, C and U, with no contribution of S;
    - near-duplicates at the 90th percentile;
    - the call-shift variance;
    - the zero effects of position, batch size and context (all |z| < 3.5);
    - a planted position effect of +4 points per step, on both outcomes.

A full-size synthetic run was also checked outside the suite: 239 emotions, k = 5, 68,354 fake calls in 91 s, analysis in 22 s, 1.25 GB of memory, and every null term within |z| < 2.
