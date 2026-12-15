# Screening change log

## 15 December 2026: search update, lexicon alignment (R0) and relaxation R1

The title/abstract rules of `03_screen_title_abstract.py` are unchanged: seven
evidence axes, three exclusion axes, the core emotion-to-judgment paradigm
detector, the same weights and the same minimum score (6.0). Two documented
changes were made.

### R0: lexicon alignment

The leaf-level recall layer of Stage 18.1 searches for every leaf of the current
taxonomy (241 leaves: leaf phrase, standard aliases, plural variants) and the
external catalogue constructs of `src/taxonomy_review/terms.py`. The screening
lexicon of August 2026 (`lexicons/bias_constructs.json`, 333 terms) predates that
taxonomy, so records retrieved for a leaf it does not name would have been
excluded as `no_bias_construct`. The matcher therefore also recognises those
forms (686 new terms; trait, state and thinking-style names from
TRAIT_STATE_TERMS left out, and eight forms whose usual sense in this corpus is
not a judgment bias, such as epidemiological "information bias" and genetic
"position effect"). New terms match on word boundaries; the August terms keep
their substring matching.

### Spot-check

Two samples of exclusions were read from the screening run without R1
(`03_records_screened_noR1.parquet`, drawn by `_screening_spotcheck.py`, judgments
in `screening_spotcheck.csv`; read from title and abstract):

| Sample | Pool | Relevant | Borderline | Not relevant |
| --- | --- | --- | --- | --- |
| `below_threshold`: the 30 highest-scoring exclusions whose only reason is the score threshold | 2,228 | 0 | 0 | 30 |
| `no_bias_induction`: 30 exclusions (hash-order draw, seed 15) whose only reason is `no_bias_construct` and that mention an emotion induction | 1,816 | 1 | 2 | 27 |

The threshold loses nothing relevant: records just below 6.0 are off-topic
(clinical reports, policy, genetics, surveys without an affective-state contrast),
so the threshold is kept. Most `no_bias_construct` exclusions that mention an
induction are also correctly excluded (affect as the outcome, physiology, neural
measures, interventions, animals), but the sample contains an obviously relevant
experiment (induced emotions and the evaluation of entrepreneurial
opportunities), and a preliminary reading of the August screening found two more
(anger and gratitude induction and advice-taking; music-induced mood and
Ultimatum Game decisions). These studies name a judgment or decision outcome but
no catalogued bias construct, which is how incidental-emotion experiments are
often written up. A first, broad version of R1 (any induction mention and any
judgment word) was read on 30 admitted records and kept about 3 relevant ones
(semiconductor "bias temperature instability" and plant "osmotic stress" records
passed it), so R1 was narrowed to the rule below before use. Its third sample:

| Sample | Pool | Relevant | Borderline | Not relevant |
| --- | --- | --- | --- | --- |
| `r1_admitted`: 30 records (same hash order) retained by the final R1 | 233 | 12 | 7 | 11 |

Relevant examples: induced anger and heuristic versus analytic judgment; mood and
information use in satisfaction judgments; anticipatory stress and deontological
moral judgments; threat-induced anxiety and selfish resource sharing; mood
manipulation and the evaluation of native advertising. Whether each admitted
record really measures a bias is decided at full text (EXTRACTION_PROTOCOL.md, E3).

### R1: emotion induction with a judgment outcome

A record excluded only because no named bias construct was found is retained
when its title or abstract states that an emotional state was induced or
manipulated (mood or emotion induction or manipulation, an induced or elicited
state, emotion-versus-neutral conditions, a standard stressor such as the TSST,
cold pressor or threat of shock, Cyberball, random assignment to an emotion
condition), names a judgment, evaluation, choice or decision outcome or a named
bias measure, reports human participants, and carries no intervention or
clinical-trial language (`EMO_INDUCTION_RE`, `JUDGMENT_RE`, `HUMAN_RE` and
`OUTCOME_MARKERS` in the script). These records carry
`bias_construct_source = R1_induction_judgment` and `top_bias_family =
unmapped_judgment`; whether the outcome instantiates a bias is decided at full
text (EXTRACTION_PROTOCOL.md, criterion E3). The score threshold still applies.

### Effect on the counts (union of all harvest phases, 201,158 unique records)

| Run | Included at title/abstract |
| --- | --- |
| August lexicon only would admit (`bias_construct_source = august_lexicon`) | 32,897 |
| plus R0 lexicon alignment | 36,818 (+3,921) |
| plus R1 (canonical run, `03_records_screened.parquet`) | 37,051 (+233) |

The audit run without R1 is `03_records_screened_noR1.parquet` and
`03_screening_summary_noR1.json`. Of the 14,703 records included in August,
14,702 are still included (one is now excluded).
