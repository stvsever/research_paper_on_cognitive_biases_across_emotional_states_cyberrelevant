# `cbias` package

Shared Python code, installed with `pip install -e .` and callable as `python -m cbias`. The study's runners in `src/reliability/`, `src/meta_analysis/` and `src/analysis/` import from it.

| Module | Contents |
| --- | --- |
| `scoring/openrouter_client.py` | OpenRouter client: chat requests with an optional pinned provider, JSON parsing of the answer and a usage and cost ledger |
| `scoring/probability_weighted.py` | Probability-weighted readout of a value answer from the token probabilities (Supplementary Figure S4) |
| `scoring/emotion_semantic_scoring.py`, `scoring/semantic_dimensions.py` | Affective component scoring of the emotion terms and the component definitions |
| `scoring/ensemble_scoring.py` | Output schema of the scoring stages |
| `taxonomy/build_taxonomy.py` | Reading and flattening the bias taxonomy |
| `emotion/calibrate_dimensions.py` | Reads the emotion lexicon and builds the template for the component ratings |
| `analysis/robustness.py` | Agreement rate between labels |
| `pipeline/run_all.py`, `cli.py`, `__main__.py` | Command-line interface and the stage runner |
| `reporting/export_assets.py` | Helpers for writing report assets |
