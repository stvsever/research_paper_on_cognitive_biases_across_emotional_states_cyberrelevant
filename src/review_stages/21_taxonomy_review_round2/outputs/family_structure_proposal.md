# Family-level check of the taxonomy (review round 2)

Status: proposal only. Taxonomy v3 keeps the 11 families of v2 unchanged; nothing below is applied.
Evidence: `family_structure_evidence.json` (stage 12), computed on the verified construct mentions of
the 11,837 included sources whose constructs map to a v3 leaf (15,782 mentions; 4,805 further mentions map to no leaf).

## Recommendation

**Keep the 11 families for the current paper.** Every family has round-2 support, every accepted new
construct fits an existing family (one new cluster was needed, none outside a family), and the frequent
constructs that fit no leaf are not cognitive biases (theories, motivational states, traits and
information-environment structures). Two boundary problems are worth fixing in the next instrument
version, which would require re-scoring the affected families:

1. **Warning and alert response is split over two families.** Alarm fatigue, warning habituation, cry-wolf
   and banner blindness sit in Attention (919 sources in that cluster), while habituation and
   capture, post-completion and mode errors sit in Interface (55 sources). Proposal: move the routine
   interaction and alert response cluster into the Attention family, renamed to cover warning responses.
2. **Interface, automation and warning response mixes two mechanisms.** 2,211 of its 2,390
   sources (93%) concern automation and algorithm reliance, a distinct
   decision function (human-automation trust) with its own literature, while option-structure effects are
   choice-architecture biases. Proposal: a separate family 'Automation and algorithm reliance' (automation
   bias, complacency, algorithm appreciation and aversion, machine heuristic, Eliza effect), with option
   structure and order effects staying as 'Choice architecture'. This would give 12 families.

No merger of families is supported: the closest pairs by shared sources stay well apart (table below).

## Coverage per family (v3 leaves, round-2 evidence)

| Family | Leaves | Leaves with support | Sources | Share of sources | Studied in cyber context | Dominant function |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Evidence search and belief updating | 49 | 49 | 3,024 | 26% | 56% | evidence |
| Social influence and identity | 27 | 26 | 2,689 | 23% | 25% | social |
| Interface, automation and warning response | 16 | 15 | 2,390 | 20% | 65% | evidence |
| Privacy disclosure and self-presentation | 8 | 7 | 1,263 | 11% | 61% | privacy |
| Attention and signal detection | 23 | 22 | 1,233 | 10% | 55% | evidence |
| Self-assessment and attribution | 27 | 26 | 883 | 8% | 52% | evidence |
| Risk and outcome valuation | 26 | 23 | 797 | 7% | 38% | evidence |
| Trust and truth judgment | 20 | 20 | 675 | 6% | 54% | evidence |
| Temporal choice, defaults and commitment | 19 | 18 | 438 | 4% | 43% | evidence |
| Memory and source monitoring | 18 | 16 | 336 | 3% | 41% | evidence |
| Affective evaluation | 8 | 6 | 70 | 0.6% | 46% | evidence |

Reading. Evidence is concentrated: Evidence search and belief updating, Social influence and identity, Interface, automation and warning response hold 68% of the
mapped sources (a source can name several families), while Affective evaluation has 70
sources for 8 leaves. The affective family is thin
because cyber abstracts name emotions (fear, anger, FOMO) rather than affect-based bias constructs; it
remains necessary for this paper, whose question is how emotional states shift bias susceptibility.

## Do the decision functions separate the families?

Across all mapped mentions, 57% were assigned to information search and evidence evaluation.
Function profiles therefore overlap strongly (highest cosine similarities below). Families whose
mentions are less than 60% evidence evaluation: Social influence and identity (11% evidence, dominant other function: social); Privacy disclosure and self-presentation (14% evidence, dominant other function: privacy); Attention and signal detection (45% evidence, dominant other function: compliance); Trust and truth judgment (53% evidence, dominant other function: trust); Temporal choice, defaults and commitment (30% evidence, dominant other function: compliance).
The other families are almost entirely evidence evaluation. The six decision functions of the inclusion
rule describe where a bias matters, not how it works; they are a poor basis for families, and the
current mechanism-based families should stay.

| Family pair | Cosine (function profile) |
| --- | ---: |
| Evidence search and belief updating / Memory and source monitoring | 1.00 |
| Memory and source monitoring / Self-assessment and attribution | 1.00 |
| Self-assessment and attribution / Affective evaluation | 1.00 |
| Evidence search and belief updating / Self-assessment and attribution | 1.00 |
| Memory and source monitoring / Affective evaluation | 0.99 |
| Evidence search and belief updating / Affective evaluation | 0.99 |

## Overlap: families named together in the same source

| Family pair | Shared sources | Jaccard |
| --- | ---: | ---: |
| Risk and outcome valuation / Self-assessment and attribution | 125 | 0.08 |
| Risk and outcome valuation / Temporal choice, defaults and commitment | 65 | 0.06 |
| Evidence search and belief updating / Self-assessment and attribution | 189 | 0.05 |
| Memory and source monitoring / Affective evaluation | 19 | 0.05 |
| Evidence search and belief updating / Social influence and identity | 256 | 0.05 |
| Evidence search and belief updating / Memory and source monitoring | 147 | 0.05 |

## Orphan concepts

Most frequent names classified as not a cognitive bias (sources):

cognitive dissonance (304), fear of missing out (131), heuristic processing (117), bounded rationality (102), echo chamber (97), false memory (83), cognitive bias (70), emotional contagion (68), heuristic (64), social influence (61), cognitive offloading (57), algorithmic bias (54), persuasion knowledge (45), heuristics (45), cognitive biases (42).

These are theories (cognitive dissonance, bounded rationality, heuristic processing), motivational or
affective states (fear of missing out, emotional contagion), information-environment structures (echo
chambers), biases of machines rather than people (algorithmic bias), memory outcomes covered by existing
leaves (false memory) and generic labels. None calls for a new family of human judgment biases;
dissonance-driven effects are covered by selective exposure, effort justification and motivated reasoning.
Fear of missing out and emotional contagion belong to the emotion side of the paper (states), not to the
bias taxonomy.

Candidates with at least two independent sources that were not added, with the reason (number of
included sources naming them):

- filter bubble (90): algorithmic or network-structural exposure phenomenon, not an individual judgment bias
- conspiracy mentality (91): individual-difference disposition (trait), not a judgment bias
- positivity bias (44): ambiguous construct boundary: sources use the label for learning asymmetries, positive self-expression and rating skew
- conspiracy belief (33): belief content, not a bias construct
- homophily (26): network tie-formation tendency; the judgment component is the similarity-attraction effect
- disposition effect (22): investment-specific; no cyber-relevant decision function documented
- information cascade (21): sub-variant of the bandwagon effect (herding on predecessors' choices)
- bullshit receptivity (22): individual-difference measure (trait)
- implicit bias (16): umbrella over stereotype and intergroup biases
- sycophancy (16): behaviour of language models in the included sources, not human judgment
- regret aversion (15): investment-specific in the included sources; no cyber-relevant decision function documented
- automation surprise (15): system-induced event in human-automation interaction, not a judgment bias
- affective polarization (13): intergroup attitude outcome; a form of in-group bias
- deindividuation (12): psychological state and mechanism of the online disinhibition effect
- undertrust (12): sub-variant of algorithm aversion (disuse of automation)
- first person effect (9): sub-variant of third-person perception (same self-other asymmetry)
- egocentric bias (8): umbrella label: the sources use it for advice discounting, perspective-taking failures and self-other misperception, covered by curse of knowledge, false consensus and self-serving bias
- impulse buying (8): behaviour, not a bias construct
- information cocoon (8): as filter bubble (structural exposure phenomenon)
- ikea effect (9): sub-variant of effort justification and the endowment effect; no cyber function documented
- acquiescence bias (7): survey response style (method bias)
- preference reversal (7): consequence of hyperbolic discounting and elicitation effects, not a separate bias
- trust bias (7): ambiguous label: used for truth bias and for position-based trust in rankings
- self censorship (6): behaviour; its bias component is the spiral of silence
- self deception (6): umbrella motivational construct
- self fulfilling prophecy (6): social process, not an individual judgment bias
- demand characteristics (6): experimental artefact (method bias)
- interrogative suggestibility (6): individual-difference measure (trait)
- social loafing (6): group effort reduction; related to diffusion of responsibility, not a judgment bias
- chilling effect (5): behavioural deterrence under surveillance, not a judgment bias
- liars dividend (5): strategic exploitation of scepticism by a communicator, not an individual judgment bias
- narrative transportation (5): persuasion process (absorption in a story), not a bias
- selective sharing (5): behaviour, not a bias construct
- self reference effect (5): memory encoding advantage, not a judgment bias
- search engine manipulation effect (6): domain instance of position bias in ranked results
- influence of presumed influence (5): media-effects model extending third-person perception
- retrieval enhanced suggestibility (5): sub-variant of the misinformation effect
- diminishing sensitivity (4): component of reference-dependent valuation (prospect theory value function)
- drm effect (4): laboratory false-memory paradigm
- mandela effect (4): popular label for shared false memories
- news finds me perception (4): media-use belief, not a judgment bias
- snob effect (4): consumer demand effect; no cyber-relevant decision function documented
- word of mouth effect (4): marketing phenomenon; the judgment component is social proof
- boomerang effect (4): persuasion analogue of the backfire effect; mechanism covered by psychological reactance
- conspiracist ideation (3): individual-difference disposition (trait)
- design fixation (3): sub-variant of functional fixedness
- epistemic bubble (3): information-environment structure, not an individual judgment bias
- false balance (3): communication practice, not an individual judgment bias
- false dichotomy (3): argumentation fallacy committed by a communicator, not a cognitive bias
- filter bubble effect (3): as filter bubble (structural exposure phenomenon)
- hypothetical bias (3): elicitation-method bias (stated versus revealed preferences)
- identifiable victim effect (3): charitable-giving context only; no cyber-relevant decision function documented
- irony of automation (3): system-design paradox, not a judgment bias
- presumed influence (3): media-effects model extending third-person perception
- pseudo profound bullshit receptivity (3): individual-difference measure (trait)
- psychic numbing (3): sub-variant of scope insensitivity
- reflection effect (3): component of reference-dependent risk attitude (prospect theory)
- selective retention (3): memory form of confirmatory processing (selective exposure, biased assimilation)
- transparency paradox (3): policy argument about notice and consent, not a judgment bias
- under trust (3): sub-variant of algorithm aversion (disuse of automation)
- compassion fade (3): charitable-giving context only; no cyber-relevant decision function documented
- conspiracy thinking (3): individual-difference disposition (trait)
- false negative bias (3): label for a detection criterion shift, not a named construct
- false positive bias (3): label for a detection criterion shift, not a named construct
- moral wiggle room (3): strategic use of uncertainty; a form of information avoidance
- ontological confusions (3): thinking-style disposition (trait)
- aesthetic usability effect (2): sub-variant of the halo effect
- attitude behavior gap (2): behavioural gap, not a bias; its privacy form is the privacy paradox
- authenticity heuristic (2): not an established named construct; overlaps the realism and reputation heuristics
- clinical inertia (2): clinical-practice form of status quo bias
- diagnostic momentum (2): clinical-reasoning form of anchoring and premature closure
- distractor devaluation (2): attention-evaluation effect; no cyber-relevant decision function documented
- downward comparison (2): social comparison process, not a bias
- effort aversion (2): sub-variant of cognitive miserliness
- endorsement heuristic (2): sub-variant of social proof (credibility from others' endorsement)
- ethnocentrism (2): attitude; umbrella of in-group bias
- euphemistic labeling (2): moral disengagement mechanism, not a judgment bias
- evaluation bias (2): unspecific label
- expectancy violation bias (2): unspecific label; overlaps expectancy violation in credibility research
- expectation bias (2): perceptual form of confirmation bias
- expressive responding (2): survey response behaviour, not a judgment bias
- false polarization (2): consequence of naive realism
- funding bias (2): research sponsorship bias (method)
- generalized communicative suspicion (2): individual-difference disposition (trait)
- generation effect (2): memory encoding advantage, not a judgment bias; no cyber decision function documented
- hawthorne effect (2): observation artefact (method)
- heuristic acceptance (2): unspecific label
- human favoritism (2): sub-variant of algorithm aversion
- illusion of learning (2): sub-variant of overestimation and fluency-based metacognitive error
- illusion of objectivity (2): sub-variant of naive realism and the bias blind spot
- interpretive bias (2): label used for two unrelated interpretation errors in the sources
- interviewer bias (2): method bias
- majority illusion (2): network-structural artefact of perceived prevalence
- momentum effect (2): investment-specific; no cyber-relevant decision function documented
- nocebo effect (2): expectation-induced symptom effect, not a judgment bias
- not invented here (2): sub-variant of reactive devaluation (devaluing proposals by their origin)
- pain of paying (2): consumer-payment effect; no cyber-relevant decision function documented
- post purchase dissonance (2): dissonance state after purchase, not a bias
- proteus effect (2): behavioural effect of avatars, not a judgment bias
- second person effect (2): variant of third-person perception
- silencing effect (2): behavioural outcome; its bias component is the spiral of silence
- stereotype threat (2): performance effect of stereotypes, not a judgment bias
- straw man fallacy (2): argumentation fallacy committed by a communicator, not a cognitive bias
- testimonial injustice (2): credibility deficit from prejudice; a form of stereotype bias in source judgments
- trust miscalibration (2): umbrella over automation bias and algorithm aversion
- underreaction (2): investment-specific; sub-variant of conservatism in belief revision
- uniqueness neglect (2): mechanism of algorithm aversion (resistance to AI judging one's unique case)
- upward social comparison (2): social comparison process, not a bias

## Leaves without round-2 support

Kept under inclusion rule (b); listed so that their status can be reviewed:

- Social influence and identity: reactive_devaluation
- Interface, automation and warning response: capture_error
- Privacy disclosure and self-presentation: false_uniqueness_effect
- Attention and signal detection: goal_shielding
- Self-assessment and attribution: self_licensing_effect
- Risk and outcome valuation: possibility_effect, pseudo_certainty_effect, scope_insensitivity
- Temporal choice, defaults and commitment: inaction_inertia
- Memory and source monitoring: cryptomnesia, telescoping_effect
- Affective evaluation: state_dependent_memory, visceral_bias
