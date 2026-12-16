# Stage 18: meta-analytic benchmark

Outputs of the benchmark of human experiments; the scripts and the runbook are in [`src/meta_analysis/`](../../meta_analysis/README.md). The number at the start of each file names the script that wrote it.

| Files in `outputs/` | Step |
| --- | --- |
| `01_*` | Search: harvest summaries and query logs per database |
| `02_dedup_summary.json` | Deduplication |
| `03_screening_summary*.json` | Title and abstract screening |
| `04_fulltext_*` | Full-text retrieval: provenance and missing reports |
| `05_evidence_summary.json` | Evidence excerpts taken from the full texts |
| `extraction_batches/` | Batches for extraction: records, prefilter log and manifest |
| `extraction_agent_out/` | Extraction per batch: coded effects (`batch_*.tsv`) and the decision on every record (`batch_*_decisions.jsonl`) |
| `extraction_ingest_*.json`, `06_*` | Validation of the extractions and the emotion-block map |
| `07_effects_harmonised.csv`, `07_effects_aggregated.csv` | Effects harmonised to Hedges' *g*, and aggregated to one per study and cell |
| `08_meta_results.json`, `08_pooled_*.csv` | Random-effects models: pooled effects overall, per family, cluster and cell |
| `09_*`, `10_*` | Forecasts of each contrast by a single model in three answer modes, and their agreement with the observed effects per emotion block, cluster and family (the five-model forecasts reported in the paper are in `../23_leaf_rescore/forecasts/`) |
