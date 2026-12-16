# Stage 19: test-retest reliability of the family-level instrument

Two complete administrations of the same instrument (239 emotions x 11 families, plus the component ratings), and their agreement. Scripts: [`src/reliability/01` to `05`](../../reliability/README.md#stage-19-test-retest-reliability).

| Folder or file in `outputs/` | Contents |
| --- | --- |
| `run1/`, `run2/` | The two administrations with the stated integer answer |
| `v2r1/`, `v2r2/` | The two administrations with the probability-weighted readout (Supplementary Figure S4) |
| `pilot_letter_format_rejected/` | A counterbalanced letter-scale answer format that was tested and not adopted |
| `test_retest_cells.csv`, `test_retest_vacus.csv` | Paired cells of the two administrations |
| `test_retest_metrics.json` | Agreement at cell, family, cluster and conclusion level (ICC, SEM, smallest detectable change, coefficient and partition stability) |

The bias-level map of the paper has its own retest in [`../23_leaf_rescore/`](../23_leaf_rescore/README.md).
