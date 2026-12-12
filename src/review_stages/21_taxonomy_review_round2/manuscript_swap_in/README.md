# Manuscript swap-in: taxonomy v3

> **Historical. Applied on 12 December 2026** after the team adopted the 241-bias taxonomy
> (`build_swap_in.py --compile`, then `--apply`; the replaced `main.tex`, figures and tables are
> in `backup/20261212-183910/`). The follow-ups are done: the taxonomy file
> `src/ontologies/taxonomy/taxonomy_cognitive_biases_cyberrelevant.json` now holds the 241-bias
> taxonomy (no separate v3 file; the 200-leaf version is in git history, commit `9559451`), and
> `figSPRISMA_review_flow` in `src/analysis/visualizations_v2.py` draws the one-review flow from
> `src/taxonomy_review/review_flow.py`. `src/analysis/run_pipeline.py` therefore reproduces every
> asset this folder built, and `build_swap_in.py` stops with a message when run. The text below
> describes the swap-in as prepared; the section on family-structure changes still applies.

Prepared on 12 December 2026 for the team decision on Monday 14 December 2026. It does not
change the manuscript: `paper/report/main.tex`, `paper/assets/` and all shared code are left
as they are. After a yes, one command switches the manuscript to taxonomy v3.

**`main_taxonomy_v3.tex` must be rebuilt with `build_swap_in.py` on the final `main.tex`.**
The copy in this folder reflects `main.tex` as it stood at the last build; co-authors are still
editing it. Rebuild after the last edits (command below) and check the PDF before applying.

Taxonomy v3 (`src/ontologies/taxonomy/taxonomy_cognitive_biases_cyberrelevant_v3.json`) keeps
the 11 families and the family descriptions used in the scoring prompts, so no score, statistic
or family-level result changes. Only leaf-level content and the review description change.

## What changes between the current manuscript and v3

The review is described and drawn as one PRISMA-informed systematic review: one search across
eight databases plus citation tracing, one screening and eligibility process, concept
extraction, manual curation, and the resulting taxonomy.

- **Taxonomy counts**: 241 leaf biases in 41 clusters and 11 families (was 200 in 40 and 11).
  Family sizes range from 8 to 49 (was 6 to 38).
- **Abstract**: taxonomy counts.
- **Methods, Taxonomy Construction**: the second paragraph is replaced by four paragraphs:
  inclusion rule (unchanged); identification in the subscription databases (PsycINFO, Web of
  Science, ACM DL, IEEE Xplore: 716 records), the open databases (OpenAlex, Semantic Scholar,
  Crossref, Europe PMC: 75,545 records) and citation tracing (63), the search described by its
  databases and Boolean search strings only (shown in Figure S1); 12,009 duplicates; 64,315 screened, 39,935 excluded; eligibility judged on the
  title and abstract, using the full text where retrieved, for 19,823 reports (LLM extraction
  with a verbatim check; no full-text versus abstract split is reported); 6,537 excluded;
  13,286 sources included with 20,587 verified construct mentions; manual curation against the
  draft hierarchy (158 candidates with two or more independent sources), curation rules, the two
  merged leaves, the result, and the statement that families and their scoring descriptions were
  held fixed.
- **Results, Taxonomy Structure**: counts, family size range, support in titles and abstracts of
  the included sources (228 of 241 leaves; 13 rest on criterion b), support range across
  families (3,024 to 70 sources).
- **Figure 1** (taxonomy tree) and its note; **Figure 5** (family node sizes and n labels);
  **Supplementary Figure S1** (one PRISMA 2020 flow with single totals per box, new caption
  and note; set at text width with `height=0.82\textheight,keepaspectratio` and placement
  `[!htbp]`, so it sits below the Supplementary headings with its note, or on its own page).
- **Supplementary Tables S1, S6, S10** (counts per family, cluster and leaf inventories).
- **Discussion**: Limitations range "12--25 biases per family" becomes "8--49" (the old range
  matched neither taxonomy); Future Directions "all 200 biases" becomes "all 241 biases".
- **Supplementary Methods S1**: the meta-analytic screening lexicon is described as "a 333-term
  lexicon of bias constructs and their literature synonyms" (it is not rebuilt).
- Introduction: no taxonomy counts, unchanged.

### Combined review counts (Figure S1, checked by the script)

The figure and the text give the totals only. The parts column is provenance for the team.

| Stage | Count | Parts |
| --- | ---: | --- |
| Records identified | 76,324 | subscription databases 716; OpenAlex 37,320; Semantic Scholar 25,097; Crossref 7,297; Europe PMC 5,831; citation tracing 63 |
| Duplicates removed | 12,009 | 67 + 11,942 |
| Records screened | 64,315 | 712 + 63,603 |
| Records excluded | 39,935 | merged categories, see figure |
| Reports sought | 24,380 | 221 full text, 24,159 abstract |
| Reports not assessed | 4,557 | abstract not retrievable 125; extraction budget reached 4,432 |
| Reports assessed | 19,823 | 221 full text, 19,602 abstract |
| Reports excluded | 6,537 | merged categories, see figure |
| Sources included | 13,286 | 127 full text, 13,159 abstract |

**Deduplication across the two record sets is not exact.** The records of the subscription
database searches and of citation tracing are not archived at record level anywhere in the
repository (the stage folders `src/review_stages/01_protocol` to `10_taxonomy_construction`
hold only `.gitkeep`; the preregistration states that the review record is not archived). They
cannot be matched by DOI or title against the open-database records, so the counts are summed
and the duplicates are those removed within each set. The Figure S1 note says so. No
per-database counts exist for PsycINFO, Web of Science, ACM DL and IEEE Xplore (only their
total of 716), so the figure gives them as one group. The merged exclusion categories map every
logged reason exactly once (`SCREEN_CATEGORIES`, `ELIGIBILITY_CATEGORIES` in the script);
the 49 duplicates found during screening of the subscription-database records stay a screening
exclusion, as recorded.

## Files

| File | What it is |
| --- | --- |
| `build_swap_in.py` | Rerunnable build: figures, tables, `main_taxonomy_v3.tex`, optional compile and apply |
| `main_taxonomy_v3.tex`, `.pdf` | The v3 manuscript; compiles from this folder (other assets point to `paper/assets/`) |
| `main_taxonomy_v3.compile.log` | Tectonic output of the last compile |
| `assets/figures/` | `fig1_taxonomy_tree`, `fig5_network`, `figSPRISMA_review_flow` (pdf, png) |
| `assets/tables/` | `table1_taxonomy.tex`, `tableS6_taxonomy_inventory.tex`, `tableS10_taxonomy_leaf_inventory.tex` |
| `other/references.bib` | Copy of `paper/report/other/references.bib`, refreshed on every build |

The script imports the shared functions (`fig1_taxonomy_tree`, `fig5_network`, `_prisma_flow`,
`generate_tables.main`) and patches only the taxonomy path and the output folders in its own
process. Every number in the text is read from `../outputs/` (open-database searches), the
taxonomy files, or the subscription-database counts in `figSPRISMA_review_flow` (read from its
source); every PRISMA total is checked against its parts before anything is written. Figure S1
is drawn with 7.2 pt body text on a canvas set at text width; the build stops if the body text
would fall below 7 pt on the page (it is 7.16 pt; headings 7.7 pt).

## Rebuild (any time, and always on the final main.tex)

```bash
.venv/bin/python src/review_stages/21_taxonomy_review_round2/manuscript_swap_in/build_swap_in.py --compile
```

- `--text-only` skips the figures and tables; `--main PATH` reads another manuscript.
- If a passage cannot be found, the build stops with the rule name and section
  (`SWAP-IN STOPPED: [rule] section ...`); adapt that rule's pattern in `build_rules()`.
- If a passage that is rewritten as a whole was edited by co-authors, a `WARNING` shows a
  sentence-level diff; carry the edit into the new text of that rule if it matters.
- If a new mention of the old taxonomy or review counts appears (for example "200 biases",
  "40 clusters", "716", "127 sources"), the build stops and names the line, so a rule can be
  added.
- The build also stops if a rewritten passage or the figure presents the review as sequential
  (words such as "round", "expanded", "added later", "updated"; list in `SEQUENCE_WORDS`), or
  if the review search is described by a term grid (`FORBIDDEN_TERMS`: "query grid", "388",
  "x 10"). "388" and "x 10" are checked in the whole manuscript; "query grid" in the taxonomy
  sections, Figure 1 and Figure S1 and in every rewritten passage, because Supplementary
  Methods S1 describes the separate meta-analytic search by its own query grid.
- Figure 5 and Table S1 also read the analysis outputs (`src/review_stages/analysis_outputs/`),
  which the running pipeline is rewriting. Rebuild once that run has finished.

## Apply after the team's yes

1. Make sure the analysis pipeline run and the last edits to `main.tex` are finished, then
   rebuild and check the PDF:
   ```bash
   .venv/bin/python src/review_stages/21_taxonomy_review_round2/manuscript_swap_in/build_swap_in.py --compile
   ```
2. Switch the manuscript in one step (writes `paper/report/main.tex`, the three figures and
   three tables into `paper/assets/`; originals go to `manuscript_swap_in/backup/<timestamp>/`;
   it refuses to run twice):
   ```bash
   .venv/bin/python src/review_stages/21_taxonomy_review_round2/manuscript_swap_in/build_swap_in.py --apply
   cd paper/report && tectonic --reruns 4 main.tex
   ```
3. Make the pipeline reproduce v3, otherwise the next `run_pipeline.py` redraws Figures 1 and 5
   and the taxonomy tables from v2 and Figure S1 as the old flow:
   - `src/analysis/data_loader.py`: set `TAXONOMY_PATH` to
     `src/ontologies/taxonomy/taxonomy_cognitive_biases_cyberrelevant_v3.json` (and
     `DEFAULT_TAXONOMY_PATH` in `src/cbias/taxonomy/build_taxonomy.py` if the CLI is used).
   - `src/analysis/visualizations_v2.py`: replace the body of `figSPRISMA_review_flow` with the
     combined flow (`combined_flow`, `build_review_flow` and the category maps in
     `build_swap_in.py`). Until then, restore the figure after each pipeline run:
     `cp src/review_stages/21_taxonomy_review_round2/manuscript_swap_in/assets/figures/figSPRISMA_review_flow.* paper/assets/figures/`
4. Commit as usual.

## If a future decision changes the family structure

Families are the scoring units, so any change in a family's membership or description
invalidates its scores. In order:

1. **Taxonomy and labels**: a new taxonomy file; `BIAS_FAMILY_DESCRIPTIONS` and
   `get_family_short_labels` in `src/analysis/data_loader.py`; `FAMILY_SHORT`, `FAMILY_ABBR`,
   `FAMILY_FULL_LABEL` in `src/analysis/visualizations_v2.py` (`FAMILY_COLORS_CB` holds 11
   validated colours, so a 12th family needs a 12th colour).
2. **Re-scoring of the affected families** (paid): the 239 ECBSS cells and the sensitivity
   profile of each new or changed family, for the primary model in both administrations and for
   the cross-provider coders (Stage 22: `src/reliability/06_full_rescore.py plan`, then `run`,
   then `07_promote_full_rescore.py`). The scripts take no family subset; whether cached cells of
   unchanged families are reused is to confirm before the run.
3. **Meta-analytic benchmark**: remap the coded bias constructs to the new families
   (`src/meta_analysis/lexicons/bias_constructs.json`, `06_validate_extractions.py`), re-pool
   (`08_meta_models.py`), re-elicit the per-contrast forecasts of the affected families
   (`09_elicit_resolution_preserved.py` uses the family descriptions), then
   `10_calibrate_ecbss.py` and `11_generate_tables.py`.
4. **Analysis pipeline**: `src/analysis/run_pipeline.py --force`, then
   `src/reliability/03_test_retest_metrics.py` and `08_full_rescore_analysis.py`.
5. **Manuscript**: every family-level result changes (a 239 x 12 matrix has 2,868 cells), not
   only the taxonomy passages this swap-in covers.

## For Monday: the two proposed family changes

Source: `../outputs/family_structure_proposal.md`. Its recommendation is to keep the 11 families
for this paper (every family has support in the included sources, every curated construct fits
an existing family, and no merger of families is supported: the highest source overlap between
two families is a Jaccard index of 0.08). It proposes two changes for the next instrument
version, each requiring re-scoring of the affected families:

1. **Warning and alert response sits in two families.** Alarm fatigue, warning habituation, the
   cry-wolf effect and banner blindness are in Attention (919 sources in that cluster), whereas
   habituation, capture, post-completion and mode errors are in Interface (55 sources).
   Proposal: move the routine interaction and alert response cluster into Attention, renamed to
   cover warning responses. Affects Attention and Interface.
2. **Interface, automation and warning response mixes two mechanisms.** 2,211 of its 2,390
   sources (93%) concern automation and algorithm reliance. Proposal: a 12th family "Automation
   and algorithm reliance" (automation bias, complacency, algorithm appreciation and aversion,
   machine heuristic, Eliza effect), with option-structure and order effects remaining as
   "Choice architecture". Affects Interface and adds one family.
