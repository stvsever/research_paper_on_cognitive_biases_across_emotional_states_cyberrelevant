# Structured decision models (Stage 25)

A supplementary comparison (Supplementary Methods S1, Supplementary Figure S2): five structured decision models, which answer with a probability distribution over ordered levels instead of text, score the same emotion-by-bias matrix and forecast the same benchmark as the language models. Outputs: [`src/review_stages/25_structured_decision_models/`](../review_stages/25_structured_decision_models/README.md).

| Script | Does | Calls models |
| --- | --- | --- |
| `01_score_matrix.py` | Scores the matrix (`--run`) and the retest subsample (`--retest`) through the OpenRouter Decisions API, then builds the matrices (`--assemble`) | yes |
| `02_benchmark_forecasts.py` | Forecasts each benchmark contrast from the same blinded description the language models received | yes |
| `03_analysis.py` | Compares the decision models with the language-model map, its retest agreement, the component model and the benchmark; writes `results.md`, `results.json` and the figure | no |
