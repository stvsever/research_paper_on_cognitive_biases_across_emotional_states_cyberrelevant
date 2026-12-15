# Stage 23 smoke-test analysis

v41flash: 2 emotions x 241 leaves, one pass. Not possible on the smoke cells: b_retest (one call per emotion and model in the smoke test); c_agreement (the models scored different emotions); e_components (needs many emotions); g_context (needs an independent pass for every batch-mate); g_within_cell_agreement (one sample per coder).

- d: leaf mean per family against the Stage 22 family score (22 cells): r 0.630; share of within-family variance between leaves 0.842.
- f: 42 flagged pairs; mean absolute difference over the emotions 114.4 against 228.9 for other pairs from the same families (mean percentile of similarity 0.74).
- g: position 2.35 points per step [-1.39, 6.10]; largest batch -10.2 [-61.3, 40.8] (emotion, leaf and call random intercepts).
- Readout: 472 distinct values against 84 stated; r 0.984.
- Other models: haiku 74 cells, 33 distinct values; luna 74 cells, 27 distinct values; muse 74 cells, 61 distinct values; glm 74 cells, 20 distinct values.
