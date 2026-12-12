# Taxonomy review, round 2 (open databases)

A reproducible second review round behind the cognitive-bias taxonomy. It harvests open
bibliographic databases with a query grid, deduplicates, screens titles and abstracts with
deterministic rules, extracts named bias constructs from abstracts with a pinned LLM (verified
against the abstract text), consolidates them against the 200 leaves of the frozen taxonomy
(v2), and writes a revised taxonomy (v3) plus a family-structure proposal.

The records of the PsycINFO, Web of Science, ACM DL and IEEE Xplore searches and of citation
tracing (716 database records, 63 from citation tracing, 127 sources) are not archived; their
counts are the review record kept in `review_flow.py`. These stages do not claim access to those
databases or to Scopus. OpenAlex indexes most of their journal and proceedings content.

Outputs: `src/review_stages/21_taxonomy_review_round2/outputs/`.

**Adopted on 12 Dec 2026.** The taxonomy written by stage 11 (v3: 241 leaves, 41 clusters,
11 families) replaced `src/ontologies/taxonomy/taxonomy_cognitive_biases_cyberrelevant.json`;
there is no separate v3 file. The 200-leaf input of these stages (v2) is read from git history
(commit `9559451`, `REVIEW_INPUT_REF` in `common.py`), so a rerun of stages 01 to 13 still starts
from v2 and stage 11 rewrites the taxonomy file.

The manuscript reports the whole review as one systematic review with one PRISMA 2020 flow
(Supplementary Figure S1). `review_flow.py` combines the counts of all record sets (summed: the
unarchived records cannot be matched by DOI or title, so duplicates are those removed within
each set), merges the exclusion reasons into one set of categories, checks every total and
supplies the box text; `src/analysis/visualizations_v2.py` (`figSPRISMA_review_flow`) draws it.
The figure and the manuscript describe the search by its databases and search strings only.

## Stages

Run from the repository root with the project venv (`.venv/bin/python`). Every stage is
resumable and caches what it fetched, so a rerun only does missing work.

| Script | Does | Writes |
| --- | --- | --- |
| `01_query_grid.py` | Bias and heuristic terms (22 generic, 200 leaves with aliases, 166 catalogue terms) x 10 security and online contexts | `query_grid.csv`, `query_grid_terms.csv` |
| `02_harvest_openalex.py vocab` | Resolves bias and context terms to OpenAlex keyword IDs and context topics (free look-ups) | `openalex_vocabulary.json` |
| `02_harvest_openalex.py harvest` | A: keyword x keyword filters; B: bias keywords x context topics; C: title-and-abstract Boolean searches | `raw/openalex/`, `query_log_openalex.csv`, `harvest_openalex_meta.json` |
| `03_harvest_europepmc.py` | `TITLE_ABS` field search: per bias query x per context at first, then (after the service slowed to about 10 s per query with HTTP 5xx) one query per bias query over all ten contexts; both logged | `raw/europepmc/`, `query_log_europepmc.csv` |
| `04_harvest_crossref.py` | Generic and leaf terms x context headline, records with abstracts, top 50 / 10 per query | `raw/crossref/`, `query_log_crossref.csv` |
| `05_harvest_semanticscholar.py` | Bias blocks of 25 terms x every context, bulk search, up to 1,000 per query | `raw/semanticscholar/`, `query_log_semanticscholar.csv` |
| `06_deduplicate.py` | Within-database then cross-database deduplication (DOI, then normalised title); stable record IDs | `records.csv.gz`, `records_identified.csv.gz`, `dedup_counts.json` |
| `07_enrich_abstracts.py` | Missing abstracts by DOI from OpenAlex, Europe PMC and Semantic Scholar | updates `records.csv.gz`; `enrichment_counts.json` |
| `08_screen.py` | Deterministic title-and-abstract rules S1 to S7, one logged reason per exclusion; priority tiers | `screening_log.csv.gz`, `screening_counts.json` |
| `09_extract_llm.py` | Abstract-level eligibility and construct extraction (LLM), verbatim verification; `eligibility` subcommand rebuilds the log only | `extraction.jsonl`, `eligibility_log.csv`, `llm_price_check.json`, `llm_ledger.json` |
| `10_consolidate.py` | Maps constructs to leaves (aliases, then LLM classification of unmatched names, then the curated corrections in `curation_round2.MAPPING_OVERRIDES`); evidence per leaf and per candidate; `--no-llm` runs on cached classifications only | `mentions.csv.gz`, `leaf_support.csv`, `construct_candidates.csv`, `consolidation_llm.jsonl`, `consolidation_summary.json` |
| `curation_round2.py` | The curation decisions (data, not code): new leaves, new clusters, merges, flags, rejected candidates with reasons | (read by 11 and 12) |
| `11_build_taxonomy_v3.py` | Checks every decision against the evidence, writes v3 and the change log | taxonomy v3, `consolidation_table.csv` |
| `12_family_structure.py` | Family-level evidence (coverage, function profiles, overlap, orphan concepts) and the proposal (text in `family_proposal_text.py`) | `family_structure_evidence.json`, `family_structure_proposal.md` |
| `13_prisma_and_metadata.py` | PRISMA counts with checked sums; run metadata (dates, queries, credits, LLM spend) | `prisma_counts.json`, `run_metadata.json` |
| `review_flow.py` | One PRISMA 2020 flow over all record sets: summed counts, merged exclusion categories, checked totals, box text (no network) | read by `figSPRISMA_review_flow` in `src/analysis/visualizations_v2.py` |

Full rerun:

```bash
for s in 01_query_grid "02_harvest_openalex vocab" "02_harvest_openalex harvest" 03_harvest_europepmc \
         04_harvest_crossref 05_harvest_semanticscholar 06_deduplicate 07_enrich_abstracts 08_screen \
         09_extract_llm 10_consolidate 11_build_taxonomy_v3 12_family_structure 13_prisma_and_metadata; do
  set -- $s; .venv/bin/python src/taxonomy_review/$1.py $2 || break
done
```

After a harvest is extended, rerun 06 to 13: record IDs are hashes of the DOI (or OpenAlex ID,
or normalised title), so cached extractions stay attached to their records and only new
records are sent to the model.

## Constraints to know before rerunning

- **Requests.** Every request carries the User-Agent `cbias-taxonomy-review/1.0` and no name,
  e-mail address or contact parameter.
- **OpenAlex budget.** Without an API key OpenAlex gives one free daily budget per IP address
  (1,000 credits on 12 Dec 2026, shared by every device on the network): a filter page costs
  1 credit, a search page 10, single-record look-ups and autocomplete are free. Cursor paging is
  refused without a key; the harvest uses basic paging. Kinds A and B are exhaustive; kind C
  pages in relevance order until 60 credits remain. A fresh harvest needs a new day's budget
  (or a free key, which requires an account e-mail and therefore the first author's decision).
- **Crossref** allows about one request per second without a contact address; at about 3.7 s
  per query the catalogue-term rows were left out (covered by the other three databases).
- **Semantic Scholar** unauthenticated requests share a global rate limit; queries that still
  fail after back-off are logged and retried on the next run.
- **Europe PMC** answered in about 10 s per query on 12 Dec 2026, with intermittent HTTP 5xx; the
  per-context grid was replaced by combined-context queries after 546 of 3,880 queries (see
  `03_harvest_europepmc.py`). Planned versus executed queries per database are in
  `run_metadata.json`.
- **LLM.** `deepseek/deepseek-v4.1-flash`, temperature 0, JSON output, reasoning off, one pinned
  provider (`provider.order = ["baidu"]`, fp8, `allow_fallbacks: false`,
  `require_parameters: true`, `max_price`, no data collection). The live endpoint price is read
  before any paid call and the run refuses to start above `max_price`. Cost comes from the
  usage block of each response; every call is appended to `llm_calls.jsonl` under a file lock
  (so concurrent processes see each other's spend) and summarised in `llm_ledger.json`.
  Extraction stops at USD 1.68 and all paid calls at USD 1.80 (hard cap USD 2.00). Records not
  assessed because of the cap are reported as such (eligibility reason E1). Spend made before
  the call log existed is carried into it as documented rows (12-record prompt pilot, runs 1-2
  summed from `extraction.jsonl`, and two upper-bound entries for calls whose cost was not
  recorded: a first consolidation pass and in-flight calls of an interrupted run). The key is read inside Python from
  `~/.config/x_recommender_study/secrets.env` and never printed or written.
- **Abstract level only.** No full texts were retrieved. A source counts as included only when
  its title or abstract names the construct (verbatim check of the extracted span).

## Curation rules (stage 11)

A new leaf needs all of: a recognised, named construct; at least two independent included
sources (no shared OpenAlex author, or no shared rare author-name token when IDs are missing),
identified by DOI or OpenAlex ID from the harvested records; not a synonym, sub-variant or
umbrella of an existing leaf; and inclusion rule (a) direct documentation in a cyber or
security-adjacent context, or (b) a structural mapping to one of the six decision functions of
the Methods. New leaves go to the best existing family and cluster; a new cluster needs at
least three leaves that share a mechanism no existing cluster covers. Existing leaves are
removed only with a stated reason (see `consolidation_table.csv`). Families are not changed in
v3; family-level changes are a proposal only.
