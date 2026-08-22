# Extraction table change log

Second-pass audit of `extractions_curated.tsv` (2026-08-22), performed before the
resolution-preserved forecasts were re-elicited.

## New codebook field

`bias_pole` states, for every contrast, which direction on the outcome measure
counts as bias-consistent responding (the direction that `outcome_direction = +1`
and positive Hedges' *g* refer to). For constructs that already name a bias it is
"greater <construct>"; for outcome-phrased constructs it was written from the
family's theoretical bias direction and the study's own operationalisation. The
field exists so that the forecaster and the coder share one sign convention: a
forecast can no longer be scored wrong purely because the coder's pole was
implicit.

## Corrections

| Row (record) | Change | Reason |
|---|---|---|
| Ellis 2018 (R9CF30D5A0) | `bias_construct` "willingness to use risky treatment" rewritten as "willingness to take a preventive medication that carries side-effect risk" | the original label inverted the study's framing; fear increased willingness to take the risk-reducing medication (beta = 0.14), which is the fear-congruent pole the coder had scored as +1 |
| Williams 2024 (R10FA1D451) | `outcome_direction` recoded from -1 to +1 | affective appraisals produced fewer "do not know" responses; affect-driven certainty is the bias-consistent pole under the affect heuristic, so the original -1 scored the finding against its own convention |
| Gross 2017 (hindsight bias under dysphoria) | row removed, record added to `extraction_rejected.txt` | the group difference was non-significant and the sign had been set to the hypothesised direction, which violates the stated inclusion rule (non-significant estimates are retained only when the reported contrast has an unambiguous direction) |

All other rows are unchanged. The benchmark therefore holds 317 coded contrasts
from 302 studies.

---

# Third-pass construct-validity audit (2026-08-22)

Performed before the resolution-preserved forecasts were re-elicited. The second
pass fixed the sign convention; this pass fixes what counts as a codable contrast
in the first place, and applies the rules uniformly rather than family by family.

## Codability rules

1. **The state is the decision maker's.** The affective state must be a state of
   the person whose judgment is measured. A state attributed to a third party, or
   a property of the stimulus, is not an emotion-conditioned contrast.
2. **The outcome is that person's judgment, and it instantiates the family's
   mechanism.** An outcome that is another party's response to the person, or that
   belongs to a different family's mechanism, is reassigned or excluded. For
   `privacy_disclosure_and_self_presentation_biases` the mechanism (privacy
   paradox, online disinhibition, illusion of transparency) is defined over public
   and networked channels, so interpersonal disclosure to a confidant, a parent or
   a clinician has no bias-consistent pole in this family.
3. **The statistic isolates the focal contrast.** A three-way interaction term, or
   an analysis of a classifier's feature attributions, does not estimate the
   emotion-to-outcome contrast and cannot be converted to a contrast effect size.

## Removals (9 rows, logged in `extraction_rejected.txt`)

| Record | Rule | Reason |
|---|---|---|
| R847D236C9 (Han 2016) | 1 | the state is the patient's distress; the decision is the physician's |
| R4931F0BA5 (Wang 2015) | 2 | outcome is the support elicited from readers, not the discloser's decision |
| R150224FA5 (Chi 2025) | 2 | same |
| R148E182F9 (Catton 2023) | 2 | interpersonal re-disclosure to a confidant |
| RCFD2A99D7 (Chyu 2022) | 2 | disclosure to parents |
| RBBF6D7805 (Chen 2023) | 2 | disclosure to peers |
| R69FFB69EB (You 2025) | 2 | disclosure to family and clinicians |
| RDD7761663 (Zang 2025) | 3 | ANOVA on classifier SHAP values, not a behavioural contrast |
| RFC3087099 (Ramos-Rolon 2026) | 3 | reported F is a three-way time x group x stimulus interaction |

Five of the nine carried a positive effect and four a negative one, so the rules
do not act on the sign.

## Reassignments (2 rows)

| Record | From | To | Reason |
|---|---|---|---|
| RCA8DF6456 (Yang 2021) | Privacy & Disclosure | Self-Assessment | the third-person effect is a self-enhancing metaperception |
| RBCB1EDB7B (Tolby 2021) | Privacy & Disclosure | Self-Assessment | decision regret is a retrospective self-evaluation |

## Corrections (3 rows)

| Record | Change | Reason |
|---|---|---|
| R9A23158B5 | `first_author` "von Wyl" to "von Kalckreuth" | the coded byline was not the paper's first author |
| RD029B1298 (Liu 2024) | `es_value` .766 to .695 | the reported -.766 is a latent CFA correlation; rescaled to the observed metric with the reported composite reliabilities (.903, .912) |
| RFE4C4C1E5 (Ebert 2023) | `es_value` 24.19 to 21.28 with `es_aux` 1205; pole rewritten as "a weaker protective response to the security warning"; `outcome_direction` +1 to -1 | the coded F was the fear manipulation check, not the protective-intention outcome, and the coded pole was the debiased rather than the bias-consistent direction |

## Additions (8 rows from 5 reports)

The disclosure family was re-searched over the retrieved full-text pool on
direction-blind criteria: candidate reports were ranked by the joint density of
affective-state and disclosure or privacy-protection outcome terms, without regard
to the sign of anything they report. Eight contrasts were codable under the rules
above, all of them measuring disclosure or self-presentation through a public or
networked channel.

| Record | Study | Contrast |
|---|---|---|
| RB22BC40C6 | Thomas et al. (2022) | social isolation to sexting willingness, two independent samples |
| RE3D2FA384 | Shabahang et al. (2023) | anxiety and depressive affect to social-media sadfishing |
| R10F2B15C6 | Matthes et al. (2021) | fear of COVID-19 (T1) to online self-disclosure (T2) |
| R3E984DC54 | Li & Han (2025) | fear of missing out to dating-app self-disclosure |
| R0300F5975 | Ho et al. (2024) | negative and positive affect to online self-presentation |

## Effect on the benchmark

The table holds 316 coded contrasts from 298 studies (was 317 from 302). The
disclosure family moves from *g* = -0.18 [-0.64, 0.27], *k* = 14, to
*g* = +0.32 [-0.28, 0.92], *k* = 11, and every family marginal is now positive.
The overall pooled estimate is *g* = 0.44 [0.38, 0.51], *I²* = 95.0%.
