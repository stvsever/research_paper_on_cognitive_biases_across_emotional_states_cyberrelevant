# Stage 24: bottom-up taxonomy review

Outputs of the systematic review behind the taxonomy; the scripts are in [`src/taxonomy_review/`](../../taxonomy_review/README.md) (run with `--stage 24_taxonomy_review_round3`).

| Files in `outputs/` | Step |
| --- | --- |
| `query_grid.csv`, `query_grid_terms.csv`, `openalex_vocabulary.json` | The search grid and its terms |
| `query_log_*.csv`, `harvest_openalex_meta.json` | Queries and hits per database (Crossref, Europe PMC, OpenAlex, Semantic Scholar) |
| `dedup_counts.json`, `enrichment_counts.json` | Deduplication and abstract enrichment |
| `screening_log.csv.gz`, `screening_counts.json`, `eligibility_log.csv`, `screened_in_without_abstract.csv` | Screening and eligibility decisions |
| `ingest_report.json`, `prisma_counts.json`, `run_metadata.json` | Ingestion of the extracted constructs and the PRISMA counts (Supplementary Figure S1) |
| `taxonomy_evidence/` | Evidence per bias (`leaf_evidence.csv`, `leaf_sources.csv`), candidate new biases, near-duplicates, unmatched names, the clustering diagnostics and the change report |
