# Stage 18: Meta-analytic benchmark and forecast validity

Builds an independent benchmark of human experimental effect sizes for the
emotion-by-cognitive-bias space, and uses it to test the criterion validity of
the model's blinded per-contrast forecasts.

Scripts execute strictly in order. Each writes to
`src/review_stages/18_meta_analytic_calibration/outputs/` under its own stage
prefix.

| Script | Does |
|---|---|
| `01_harvest_records.py` | Runs the 305-query Boolean grid (11 bias families x 25 emotion groups, plus 10 cyber-context and 20 family-agnostic paradigm queries) and the leaf-level recall layer (blocks of 6 to 10 terms covering all 241 taxonomy leaves and the external catalogue terms, each AND an emotion block AND a design block). One raw file per phase with its run date; every query is logged with its hit count (`01_query_log_<phase>.csv`). Phases: `epmc_crossref` and `openalex` (22 Aug 2026, kept as harvested), `grid_update` and `leaf_recall` (15 Dec 2026, upper date bound the run date). OpenAlex search pages draw on a shared credit budget and run only with `--allow-openalex-search`. |
| `02_deduplicate_records.py` | Merges all harvest phases, deduplicates on DOI then normalised title, pools identifiers (PMCID, PMID) across duplicates, assigns content-addressed record ids, and records PRISMA identification counts per phase with run dates. |
| `03_screen_title_abstract.py` | Deterministic weighted screening on seven evidence axes plus three exclusion axes, including a core emotion-to-judgment paradigm detector. Since 15 Dec 2026 the bias matcher also knows the current taxonomy leaves and catalogue constructs (R0), and a documented relaxation (R1) keeps emotion-induction studies with a judgment outcome that name no bias construct; see `data/screening_changelog.md`. |
| `04_acquire_fulltext.py` | Retrieves open-access full text for every screened-in record, in codability order, through four routes in quality order (Europe PMC XML, PMC efetch, OpenAlex open-access PDF, OpenAlex open-access HTML; OpenAlex single-work look-ups by DOI only), caching every body, logging every attempt (resumable), and listing the records without obtainable full text (`04_fulltext_missing.csv`). |
| `05_build_evidence_packets.py` | Turns each report of the pool into an extraction packet: header, construct cues, sample-size and design evidence, and ranked result sentences with their statistics parsed into structured (type, value, df) triples; writes a rendered packet text per record with full text (`outputs/_packets/`). |
| `06_validate_extractions.py` | Schema-validates `data/extractions_curated.tsv` and resolves every coded construct onto the frozen emotion lexicon and bias taxonomy. |
| `07_harmonize_effect_sizes.py` | Converts every statistic to a signed Hedges' *g* with a design-appropriate variance, and composites dependent effects within study. |
| `08_meta_models.py` | Random-effects pooling, subgroup models, heterogeneity, small-study effects, and the V-A-C-U-S meta-regression. |
| `09_elicit_resolution_preserved.py` | Asks the model the criterion's own question: one blinded forecast of the harmonised Hedges' *g* per extracted contrast (manipulation, comparison, outcome, bias-consistent pole, design, sample, reported-statistic type), with an 80% prediction interval and a sign probability. Three generation regimes on identical inputs (`--mode rubric`, `direct`, `deliberative`) separate what resolution, metric and deliberation each add; the deliberative regime is administered three times (`--run r1|r2|r3`) and the mean of the three is the primary resolution-preserved prediction. |
| `10_calibrate_ecbss.py` | Builds the effect-level set and validates every forecast regime on identical random-effects-weighted units (raw and recalibrated error, rank agreement with a bootstrap interval, Lin's concordance, disattenuated *r*, ICC, sign AUC and Brier, interval coverage, constant and family-mean baselines, design subsets, agreement across administrations). It also computes a matrix-cell comparison, which is archived in `archive/forcibly_operationalised_track/` and not reported. |
| `11_generate_tables.py` | LaTeX tables for the manuscript and supplementary materials. |

`_lib.py` holds shared paths, the generic client name used for every request
(no contact address, mailto or email parameter is sent anywhere), the
effect-size conversion algebra and the random-effects machinery.
`_leaf_terms.py` reads the taxonomy leaves and the term lists of
`src/taxonomy_review/terms.py` (parsed, never executed) for the recall layer and
the screening matcher. `_enrich_abstracts.py` is the `abstract_enrichment` harvest
phase: harvested DOIs that never came with an abstract and whose title names an
affective state and a bias or judgment are looked up one by one in OpenAlex (free
single-work look-ups) and written as their own raw file. `_screening_spotcheck.py`
draws the screening spot-check samples (judgments in `data/screening_spotcheck.csv`,
summary in `data/screening_changelog.md`). `_render_packets.py` and `_append_rows.py` are the
reading aid and the validating writer used during the manual extraction step
between stages 5 and 6; they are not part of the sequential pipeline.

`data/extractions_curated.tsv` is the hand-coded extraction table: one row per
independent contrast, with the coding schema documented at the top of
`06_validate_extractions.py`. Its `bias_pole` field states, for every contrast,
the direction on the outcome that counts as bias-consistent responding, so the
coder and the forecaster share one sign convention. `data/extraction_changelog.md`
records the two audits of the table: the second-pass audit that introduced the
pole field, and the third-pass construct-validity audit that applied the
codability rules uniformly and re-searched the disclosure family.
`data/extraction_rejected.txt` lists every record read in full but not coded,
with its reason. `data/study_authors.tsv` caches the Crossref bylines used in the
study inventory table and is refreshed by `_fetch_author_labels.py`.

Large search intermediates (`*.parquet`, `_fulltext_cache/`) are git-ignored and
are regenerated by re-running stages 01 to 05.

## Round 2 (December 2026): full-text extraction by agents

Extraction now reads full texts only. The long unattended part runs through one
driver:

```bash
zsh src/meta_analysis/run_fulltext_driver.sh   # detaches; log in outputs/_logs/driver_*.log
```

It runs `04` for the whole screened-in pool, `04 --retry-transient`, a retry of
PubMed Central article pages that refused automated requests in the first pass,
`05`, and `_build_extraction_batches.py`. The batch builder applies a deterministic
full-text eligibility prefilter (`_extraction_packets.py`: a report is dropped only
when its body has no affective-state term next to an induction or state measure,
no comparison with a reported statistic, or no bias or judgment outcome term; every
decision is logged in `prefilter_log.csv`, and the records coded in round 1 serve
as the validation set), writes one extraction packet per kept record
(`outputs/_packets/extraction/`, git-ignored: title, abstract, method passages and every
statistic-bearing passage of the body, each labelled with its page, section or
passage number), and fills `outputs/extraction_batches/batch_XXX.jsonl` in
codability order up to about 60,000 packet tokens per batch. Its manifest reports
the counts by codability band, tokens per batch and the estimated input tokens;
it also freezes the round-1 table and rejection log and lists which round-1
effects now have a full text (`legacy_effects_fulltext.tsv`).

Extraction agents follow `EXTRACTION_PROTOCOL.md`, one packet at a time, and write
`outputs/extraction_agent_out/batch_XXX.tsv` plus `batch_XXX_decisions.jsonl`.
They code the outcome construct as the report names it and the bias family by
mechanism, as in round 1; the mapping onto taxonomy leaves is a later, blinded
step and does not depend on the leaf list. `_ingest_agent_extractions.py`
validates the outputs with the Stage 18.6 rules and the round-2 rules, converts
means, chi-square and z, removes duplicate contrasts and writes a new
`data/extractions_curated.tsv` and `data/extraction_rejected.txt`.

### Leaves added to the taxonomy later

`_supplementary_leaf_harvest.py --terms new_leaves.json --tag <date>` runs only the
leaf-level recall layer for new leaves (a JSON list of `leaf`, `family`, `label`,
`synonyms`) through the same sources, blocks and date bound, as harvest phase
`leaf_supplement_<tag>`; stores the terms in `lexicons/leaf_supplements/` so that
screening recognises them; reruns 02 and 03 (deduplication against everything
harvested before; record ids are stable), 04 (only never-attempted records are
fetched) and 05; and writes the new records that pass the prefilter to extra
batches `batch_s<tag>_XXX.jsonl` without touching the existing ones. `--dry-run`
validates the term file and prints the queries.

## Typical full run

```bash
python3 src/meta_analysis/01_harvest_records.py --phase grid_update,leaf_recall
python3 src/meta_analysis/_enrich_abstracts.py
python3 src/meta_analysis/02_deduplicate_records.py
python3 src/meta_analysis/03_screen_title_abstract.py
zsh src/meta_analysis/run_fulltext_driver.sh            # 04, 05 and the extraction batches
#   agent extraction (EXTRACTION_PROTOCOL.md), then:
python3 src/meta_analysis/_ingest_agent_extractions.py
python3 src/meta_analysis/06_validate_extractions.py
python3 src/meta_analysis/07_harmonize_effect_sizes.py
python3 src/meta_analysis/08_meta_models.py
for r in r1 r2 r3; do
  python3 src/meta_analysis/09_elicit_resolution_preserved.py --mode deliberative --run $r
done
python3 src/meta_analysis/09_elicit_resolution_preserved.py --mode direct --run r1
python3 src/meta_analysis/09_elicit_resolution_preserved.py --mode rubric --run r1
python3 src/meta_analysis/10_calibrate_ecbss.py
python3 src/meta_analysis/11_generate_tables.py
```
