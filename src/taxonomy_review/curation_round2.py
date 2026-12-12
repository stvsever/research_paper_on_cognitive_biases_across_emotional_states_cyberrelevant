"""Curation decisions of review round 2 (data read by stages 10 to 12).

Every decision states its reason. Stage 11 re-checks each new leaf against the evidence files
(at least two independent included sources, family and cluster exist, inclusion rule a or b)
and refuses to write v3 if any check fails.
"""

# ── Corrections of the model's name classification (stage 10) ────────────────
# relation: synonym | subvariant (with leaf) | distinct (with canonical) | not_a_bias
MAPPING_OVERRIDES: dict[str, dict] = {
    "echo chamber": {"relation": "not_a_bias", "reason": "network or media-structure phenomenon; "
                     "not the belief echo effect (lingering attitudes after a correction)"},
    "echo chamber effect": {"relation": "not_a_bias", "reason": "as 'echo chamber'"},
    "echo chambers": {"relation": "not_a_bias", "reason": "as 'echo chamber'"},
    "commitment and consistency": {"relation": "distinct", "canonical": "commitment and consistency",
                                   "reason": "Cialdini's commitment and consistency principle, not the "
                                   "memory consistency bias"},
    "commitment and consistency principle": {"relation": "distinct", "canonical": "commitment and consistency",
                                             "reason": "as 'commitment and consistency'"},
    "consistency principle": {"relation": "distinct", "canonical": "commitment and consistency",
                              "reason": "as 'commitment and consistency'"},
    "commitment": {"relation": "distinct", "canonical": "commitment and consistency",
                   "reason": "named as Cialdini's commitment principle in persuasion research"},
    "consistency": {"relation": "distinct", "canonical": "commitment and consistency",
                    "reason": "named as Cialdini's consistency principle in persuasion research"},
    "foot in the door": {"relation": "distinct", "canonical": "commitment and consistency",
                         "reason": "foot-in-the-door effect, the classic demonstration of the consistency principle"},
    "foot in the door effect": {"relation": "distinct", "canonical": "commitment and consistency",
                                "reason": "as 'foot in the door'"},
    "regret aversion": {"relation": "distinct", "canonical": "regret aversion",
                        "reason": "anticipated-regret avoidance (Loomes and Sugden); explains but is not omission bias"},
    "anticipated regret": {"relation": "distinct", "canonical": "regret aversion", "reason": "as 'regret aversion'"},
    "out group bias": {"relation": "synonym", "leaf": "in_group_bias",
                       "reason": "intergroup bias against the out-group, not out-group homogeneity"},
    "outgroup bias": {"relation": "synonym", "leaf": "in_group_bias", "reason": "as 'out group bias'"},
    "outgroup derogation": {"relation": "subvariant", "leaf": "in_group_bias",
                            "reason": "derogation form of intergroup bias"},
    "self other discrepancy": {"relation": "synonym", "leaf": "third_person_effect",
                               "reason": "self-other discrepancy in perceived media effects is third-person perception"},
    "authority": {"relation": "synonym", "leaf": "authority_bias",
                  "reason": "Cialdini's authority principle named as the mechanism"},
    "authority principle": {"relation": "synonym", "leaf": "authority_bias", "reason": "as 'authority'"},
    "informational social influence": {"relation": "synonym", "leaf": "social_proof",
                                       "reason": "Deutsch and Gerard's informational influence is the mechanism of social proof"},
    "informational influence": {"relation": "synonym", "leaf": "social_proof",
                                "reason": "as 'informational social influence'"},
    "normative social influence": {"relation": "synonym", "leaf": "conformity_bias",
                                   "reason": "Deutsch and Gerard's normative influence is the mechanism of conformity"},
    "normative influence": {"relation": "synonym", "leaf": "conformity_bias",
                            "reason": "as 'normative social influence'"},
    "gender bias": {"relation": "subvariant", "leaf": "stereotype_bias",
                    "reason": "gender stereotyping in human judgment is a form of stereotype bias"},
    "ideological bias": {"relation": "subvariant", "leaf": "myside_bias",
                         "reason": "ideologically congruent evaluation of evidence (as partisan bias)"},
    "desirability bias": {"relation": "synonym", "leaf": "optimism_bias",
                          "reason": "desirability bias (wishful thinking) is optimism about desired outcomes"},
    "risk homeostasis theory": {"relation": "synonym", "leaf": "risk_compensation",
                                "reason": "risk homeostasis is a listed alias of risk compensation"},
    "commission errors": {"relation": "subvariant", "leaf": "automation_bias",
                          "reason": "errors of commission are one of the two forms of automation bias (Mosier and Skitka)"},
    "fluency": {"relation": "synonym", "leaf": "processing_fluency_effect",
                "reason": "named as the fluency cue to truth or liking"},
    "control paradox": {"relation": "subvariant", "leaf": "illusion_of_control",
                        "reason": "perceived control over publication increases disclosure (Brandimarte et al.)"},
    "unity": {"relation": "subvariant", "leaf": "in_group_bias",
              "reason": "Cialdini's unity principle: influence through shared identity"},
    "allais paradox": {"relation": "subvariant", "leaf": "certainty_effect",
                       "reason": "the Allais paradox is the classic demonstration of the certainty effect"},
    "ellsberg paradox": {"relation": "subvariant", "leaf": "ambiguity_aversion",
                         "reason": "the Ellsberg paradox is the classic demonstration of ambiguity aversion"},
    "door in the face technique": {"relation": "subvariant", "leaf": "reciprocity_norm",
                                   "reason": "door-in-the-face works through reciprocal concessions"},
    "door in the face": {"relation": "subvariant", "leaf": "reciprocity_norm",
                         "reason": "as 'door in the face technique'"},
    "mirror imaging": {"relation": "subvariant", "leaf": "false_consensus_effect",
                       "reason": "intelligence-analysis form of social projection (assuming the adversary reasons "
                                 "like oneself)"},
}

# ── New clusters: family -> {cluster_key: mechanism no existing cluster covers} ─
NEW_CLUSTERS: dict[str, dict[str, str]] = {
    "evidence_search_hypothesis_testing_and_belief_updating_biases": {
        "bounded_search_and_stopping_heuristics":
            "limited search with simple stopping and decision rules (Simon; Gigerenzer's adaptive toolbox): "
            "search ends at the first good-enough option or the first discriminating cue, or cues are merely "
            "counted; no existing cluster covers how much evidence is gathered before a judgment",
    },
}

# ── New leaves: leaf_key -> decision ───────────────────────────────────────────
# canonicals: candidate names in construct_candidates.csv whose sources count for this leaf
# function: decision function of the Methods (stated for every leaf; required for rule b)
_EV = "evidence_search_hypothesis_testing_and_belief_updating_biases"
_SOC = "social_influence_authority_affiliation_and_identity_biases"
_SELF = "self_assessment_attribution_and_metacognitive_biases"
_MEM = "memory_familiarity_and_source_monitoring_biases"
NEW_LEAVES: dict[str, dict] = {
    "spiral_of_silence": {
        "canonicals": ["spiral of silence"], "family": "privacy_disclosure_and_self_presentation_biases",
        "cluster": "self_presentation_visibility_and_audience_misperception",
        "function": "privacy disclosure and self-presentation",
        "rationale": "Withholding one's opinion when it is perceived to be in the minority (Noelle-Neumann); "
                     "documented for online expression and comment sections; distinct from pluralistic "
                     "ignorance (misperceiving others' private views) and conformity (adopting the majority view)."},
    "backfire_effect": {
        "canonicals": ["backfire effect", "familiarity backfire effect"], "family": _EV, "cluster": "updating_failures",
        "function": "information search and evidence evaluation",
        "rationale": "A correction strengthens the corrected belief (Nyhan and Reifler); central to misinformation "
                     "correction research; distinct from belief perseverance (no strengthening) and the continued "
                     "influence effect (reliance despite a correction)."},
    "overcorrection_effect": {
        "canonicals": ["overcorrection"], "family": _EV, "cluster": "updating_failures",
        "function": "information search and evidence evaluation",
        "rationale": "Judgments move beyond the no-misinformation baseline in the direction of a correction; the "
                     "documented counterpart of the continued influence effect in misinformation correction."},
    "information_avoidance": {
        "canonicals": ["information avoidance", "willful ignorance", "deliberate ignorance",
                       "willful information avoidance"], "family": _EV, "cluster": "confirmatory_processing",
        "function": "information search and evidence evaluation",
        "rationale": "Avoiding available, decision-relevant information to escape its anticipated negative "
                     "consequences (Golman et al.); documented for privacy and data-breach information; broader "
                     "than selective exposure, which concerns attitude-congruent sources."},
    "belief_bias": {
        "canonicals": ["belief bias"], "family": _EV, "cluster": "confirmatory_processing",
        "function": "information search and evidence evaluation",
        "rationale": "Judging an argument's validity by the believability of its conclusion (Evans et al.); "
                     "studied in truth discernment of news; distinct from confirmation bias (search) and "
                     "motivated reasoning (goal-driven)."},
    "contrast_effect": {
        "canonicals": ["contrast effect"], "family": _EV, "cluster": "anchoring_and_framing",
        "function": "trust and source-credibility assessment",
        "rationale": "An evaluation shifts away from a preceding or co-present comparison standard; documented "
                     "for trust adjustment in automation and for disclosure judgments; the assimilation "
                     "counterpart is anchoring."},
    "survivorship_bias": {
        "canonicals": ["survivorship bias"], "family": _EV, "cluster": "representativeness_and_diagnosticity_errors",
        "function": "information search and evidence evaluation",
        "rationale": "Inferring from the cases that passed a selection process while ignoring those that did "
                     "not; a diagnosticity error in evaluating evidence (e.g. absence of observed incidents)."},
    "satisficing": {
        "canonicals": ["satisficing"], "family": _EV, "cluster": "bounded_search_and_stopping_heuristics",
        "function": "information search and evidence evaluation",
        "rationale": "Stopping search at the first option that meets an aspiration level (Simon); documented "
                     "for privacy decisions and cyber incident response."},
    "take_the_best_heuristic": {
        "canonicals": ["take the best heuristic"], "family": _EV, "cluster": "bounded_search_and_stopping_heuristics",
        "function": "information search and evidence evaluation",
        "rationale": "Deciding on the first cue that discriminates between options (Gigerenzer and Goldstein); "
                     "documented for privacy-relevant app adoption."},
    "tallying_heuristic": {
        "canonicals": ["tallying heuristic"], "family": _EV, "cluster": "bounded_search_and_stopping_heuristics",
        "function": "information search and evidence evaluation",
        "rationale": "Counting favourable cues without weighting them; maps to the evaluation of several "
                     "legitimacy cues in a message (rule b)."},
    "group_polarization": {
        "canonicals": ["group polarization"], "family": _SOC, "cluster": "conformity_and_consensus",
        "function": "authority and social-influence processing",
        "rationale": "Group discussion shifts members toward a more extreme position than their initial mean "
                     "(Moscovici and Zavalloni); documented for online discussion and misinformation; distinct "
                     "from attitude polarization after mixed evidence (individual level)."},
    "system_justification": {
        "canonicals": ["system justification"], "family": _SOC, "cluster": "group_identity_and_intergroup_judgment",
        "function": "authority and social-influence processing",
        "rationale": "Motivated defence and legitimation of the prevailing social system (Jost and Banaji); "
                     "studied for information consumption and support for censorship."},
    "commitment_consistency_effect": {
        "canonicals": ["commitment and consistency", "foot in the door technique", "foot in the door effect"], "family": _SOC, "cluster": "authority_deference_and_compliance",
        "function": "compliance and exception management",
        "rationale": "Compliance with requests that are consistent with an earlier commitment (Cialdini; "
                     "foot-in-the-door); the one principle of influence not yet in the taxonomy; documented in "
                     "phishing and internet fraud."},
    "decision_fatigue": {
        "canonicals": ["decision fatigue"], "family": "temporal_choice_default_action_and_commitment_biases",
        "cluster": "inertia_delay_and_nonaction", "function": "compliance and exception management",
        "rationale": "Decline of decision quality after a sequence of decisions, with a shift to defaults and "
                     "simplest options; documented for social engineering awareness, IT operations and "
                     "decision support; distinct from alarm fatigue (desensitisation to signals)."},
    "mental_accounting": {
        "canonicals": ["mental accounting"], "family": "risk_probability_uncertainty_and_outcome_valuation_biases",
        "cluster": "reference_dependence_and_risk_attitude", "function": "privacy disclosure and self-presentation",
        "rationale": "Assigning outcomes to separate mental accounts with different valuations (Thaler); "
                     "documented for willingness to share personal data and digital payments."},
    "eliza_effect": {
        "canonicals": ["eliza effect"], "family": "interface_choice_architecture_automation_and_warning_response_biases",
        "cluster": "automation_and_algorithm_reliance", "function": "trust and source-credibility assessment",
        "rationale": "Attributing understanding and human-like knowledge to a conversational program "
                     "(Weizenbaum); documented for chatbots and recommender systems; distinct from the machine "
                     "heuristic (objectivity) and automation bias (reliance on output)."},
    "barnum_effect": {
        "canonicals": ["barnum effect"], "family": "trust_source_credibility_and_truth_judgment_biases",
        "cluster": "first_impression_and_surface_inference", "function": "trust and source-credibility assessment",
        "rationale": "Accepting vague, generally valid statements as specifically accurate about oneself "
                     "(Forer); documented for susceptibility to fake news and pseudo-mediumship."},
    "google_effect": {
        "canonicals": ["google effect", "digital amnesia"], "family": _MEM, "cluster": "availability_and_retrievability",
        "function": "information search and evidence evaluation",
        "rationale": "Lower recall of information expected to remain retrievable online (Sparrow et al.); "
                     "discussed for AI chatbots and search; a retrievability effect on what is remembered."},
    "imagination_inflation": {
        "canonicals": ["imagination inflation"], "family": _MEM, "cluster": "reconstructive_memory_distortions",
        "function": "information search and evidence evaluation",
        "rationale": "Imagining an event increases confidence that it happened (Garry et al.); studied for "
                     "false memories of fabricated and misleading content."},
    "memory_conformity": {
        "canonicals": ["memory conformity", "memory conformity effect"], "family": _MEM, "cluster": "reconstructive_memory_distortions",
        "function": "authority and social-influence processing",
        "rationale": "Reports of an event converge on another person's account after discussion (Wright et "
                     "al.); studied with misinformation paradigms."},
    "just_world_belief": {
        "canonicals": ["belief in a just world"], "family": _SELF, "cluster": "attribution_biases",
        "function": "compliance and exception management",
        "rationale": "Belief that people get what they deserve, leading to victim blaming (Lerner); studied "
                     "for fraud victims and the fraud justice network."},
    "hostile_attribution_bias": {
        "canonicals": ["hostile attribution bias"], "family": _SELF, "cluster": "attribution_biases",
        "function": "trust and source-credibility assessment",
        "rationale": "Attributing hostile intent to ambiguous behaviour (Dodge); studied for responses to "
                     "fake news and online interaction."},
    "curse_of_knowledge": {
        "canonicals": ["curse of knowledge"], "family": _SELF, "cluster": "explanatory_forecasting_and_projection_illusions",
        "function": "information search and evidence evaluation",
        "rationale": "Failing to ignore one's own knowledge when judging what less-informed others know "
                     "(Camerer et al.); maps to experts' security and correction communication (rule b)."},
    "choice_blindness": {
        "canonicals": ["choice blindness"], "family": _SELF, "cluster": "reflective_blind_spots_and_closure",
        "function": "information search and evidence evaluation",
        "rationale": "Failing to notice that a chosen outcome was swapped and justifying it (Johansson and Hall); "
                     "studied for manipulated self-reports and political attitudes."},
    "lie_bias": {
        "canonicals": ["lie bias"], "family": "trust_source_credibility_and_truth_judgment_biases",
        "cluster": "familiarity_fluency_and_repetition", "function": "trust and source-credibility assessment",
        "rationale": "Tendency to judge messages as deceptive regardless of their veracity; the mirror of truth "
                     "bias in deception detection (Levine), documented for suspicious receivers and non-native "
                     "speakers; a response bias of its own, not a synonym of truth bias."},
    "realism_heuristic": {
        "canonicals": ["realism heuristic"], "family": "trust_source_credibility_and_truth_judgment_biases",
        "cluster": "first_impression_and_surface_inference", "function": "trust and source-credibility assessment",
        "rationale": "Treating perceptually realistic content (photos, video) as more likely to be true "
                     "(Sundar's MAIN model); documented for photorealistic misinformation and deepfakes."},
    "satisfaction_of_search": {
        "canonicals": ["satisfaction of search"], "family": "attention_salience_and_signal_detection_biases",
        "cluster": "attentional_selection_under_load", "function": "information search and evidence evaluation",
        "rationale": "Missing further targets after a first one is found (radiology); documented for web "
                     "application security review and AI-assisted image reading."},
    "attentional_blink": {
        "canonicals": ["attentional blink"], "family": "attention_salience_and_signal_detection_biases",
        "cluster": "attentional_selection_under_load", "function": "urgency and temporal-pressure responses",
        "rationale": "Failure to detect a second target shortly after a first (Raymond et al.); documented for "
                     "alarms in close temporal proximity and in-vehicle hazards."},
    "low_prevalence_effect": {
        "canonicals": ["prevalence effect", "low prevalence effect"],
        "family": "attention_salience_and_signal_detection_biases",
        "cluster": "threat_and_warning_signal_processing", "function": "trust and source-credibility assessment",
        "rationale": "Rare targets are missed more often (Wolfe et al.); documented as the prevalence paradox of "
                     "phishing detection and in rare-event labelling."},
    "interpretation_bias": {
        "canonicals": ["interpretation bias"], "family": "affective_evaluation_and_mood_congruent_judgment_biases",
        "cluster": "mood_congruence_and_state_dependence", "function": "trust and source-credibility assessment",
        "rationale": "Resolving ambiguous information in a mood- or anxiety-congruent (typically threatening) "
                     "way (Mathews and MacLeod); maps to judging ambiguous messages and requests (rule b)."},
    "exponential_growth_bias": {
        "canonicals": ["exponential growth bias"],
        "family": "risk_probability_uncertainty_and_outcome_valuation_biases",
        "cluster": "vulnerability_and_severity_estimation", "function": "information search and evidence evaluation",
        "rationale": "Linearising exponential growth when projecting it (Stango and Zinman); discussed for threat "
                     "evaluation and AI; maps to estimating the spread of threats (rule b)."},
    "transparency_heuristic": {
        "canonicals": ["transparency heuristic"], "family": "privacy_disclosure_and_self_presentation_biases",
        "cluster": "privacy_and_disclosure_tradeoffs", "function": "privacy disclosure and self-presentation",
        "rationale": "Inferring trustworthiness of data handling from a system's openness about it (Sundar et al. "
                     "privacy heuristics); documented for data-sharing preferences and AI design."},
    "zeigarnik_effect": {
        "canonicals": ["zeigarnik effect"], "family": _MEM, "cluster": "availability_and_retrievability",
        "function": "urgency and temporal-pressure responses",
        "rationale": "Unfinished tasks stay more accessible and pull toward completion (Zeigarnik); discussed for "
                     "notification and engagement design; maps to responses to pending prompts (rule b)."},
    "functional_fixedness": {
        "canonicals": ["functional fixedness"], "family": _EV, "cluster": "updating_failures",
        "function": "information search and evidence evaluation",
        "rationale": "Persisting with the habitual function of a tool or object (Duncker); documented for how "
                     "users approach LLM-enabled search."},
    "mode_error": {
        "canonicals": ["mode confusion", "mode error"],
        "family": "interface_choice_architecture_automation_and_warning_response_biases",
        "cluster": "routine_interaction_and_alert_response", "function": "compliance and exception management",
        "rationale": "Acting as if a system were in another mode (Norman; Sarter and Woods); documented for "
                     "automated driving and aviation automation; an action slip like capture errors."},
    "illusory_correlation": {
        "canonicals": ["illusory correlation"], "family": _EV, "cluster": "causal_pattern_and_story_completion",
        "function": "information search and evidence evaluation",
        "rationale": "Perceiving a relation between variables that are unrelated (Chapman); documented for "
                     "conspiracy beliefs and AI design."},
    "urgency_bias": {
        "canonicals": ["urgency bias", "urgency effect"], "family": "temporal_choice_default_action_and_commitment_biases",
        "cluster": "present_oriented_choice", "function": "urgency and temporal-pressure responses",
        "rationale": "Prioritising and complying with requests framed as urgent over more important or more "
                     "careful options (the mere urgency effect, Zhu, Yang and Hsee 2018); named as a cognitive "
                     "bias exploited by social engineering and fraud; the only leaf for the urgency function of "
                     "the inclusion rule; distinct from scarcity (value of what is scarce) and present bias "
                     "(intertemporal discounting)."},
    "underconfidence": {
        "canonicals": ["underconfidence"], "family": _SELF, "cluster": "confidence_calibration_errors",
        "function": "compliance and exception management",
        "rationale": "Confidence below accuracy (calibration research, hard-easy effect); documented for "
                     "investment fraud exposure and calibration feedback; the counterpart of the overconfidence "
                     "leaves."},
    "implied_truth_effect": {
        "canonicals": ["implied truth effect"], "family": "trust_source_credibility_and_truth_judgment_biases",
        "cluster": "first_impression_and_surface_inference", "function": "trust and source-credibility assessment",
        "rationale": "Content without a warning label is judged more accurate when other content is labelled "
                     "(Pennycook et al. 2020); documented for rumour labelling and content removal."},
    "effort_heuristic": {
        "canonicals": ["effort heuristic"], "family": "trust_source_credibility_and_truth_judgment_biases",
        "cluster": "source_credibility_shortcuts", "function": "trust and source-credibility assessment",
        "rationale": "Judging quality by the perceived effort behind a product (Kruger et al. 2004); documented "
                     "for the evaluation of AI-generated work and services."},
    "fairness_heuristic": {
        "canonicals": ["fairness heuristic"], "family": "trust_source_credibility_and_truth_judgment_biases",
        "cluster": "source_credibility_shortcuts", "function": "trust and source-credibility assessment",
        "rationale": "Using perceived procedural fairness as a shortcut for whether an authority can be trusted "
                     "(Lind's fairness heuristic); applied to AI-based allocation and to reputation in online "
                     "transactions."},
    "betrayal_aversion": {
        "canonicals": ["betrayal aversion"], "family": "risk_probability_uncertainty_and_outcome_valuation_biases",
        "cluster": "reference_dependence_and_risk_attitude", "function": "trust and source-credibility assessment",
        "rationale": "Greater reluctance to accept a risk when the loss would come from another's betrayal than "
                     "from chance (Bohnet and Zeckhauser); documented for trust in networks of humans and "
                     "computers and for trust in AI."},
    "normalization_of_deviance": {
        "canonicals": ["normalization of deviance"], "family": "risk_probability_uncertainty_and_outcome_valuation_biases",
        "cluster": "vulnerability_and_severity_estimation", "function": "compliance and exception management",
        "rationale": "Gradual acceptance of repeated deviations from rules as normal when no harm follows "
                     "(Vaughan); documented for compliance with operational warning signals and human-AI safety; "
                     "distinct from normalcy bias (underestimating an unfolding threat)."},
}

# ── Candidates with at least two independent sources that were not added ──────
REJECTED: dict[str, str] = {
    "filter bubble": "algorithmic or network-structural exposure phenomenon, not an individual judgment bias",
    "information cocoon": "as filter bubble (structural exposure phenomenon)",
    "conspiracy mentality": "individual-difference disposition (trait), not a judgment bias",
    "conspiracy belief": "belief content, not a bias construct",
    "bullshit receptivity": "individual-difference measure (trait)",
    "pseudo profound bullshit receptivity": "individual-difference measure (trait)",
    "generalized communicative suspicion": "individual-difference disposition (trait)",
    "information cascade": "sub-variant of the bandwagon effect (herding on predecessors' choices)",
    "positivity bias": "ambiguous construct boundary: sources use the label for learning asymmetries, "
                       "positive self-expression and rating skew",
    "disposition effect": "investment-specific; no cyber-relevant decision function documented",
    "regret aversion": "investment-specific in the included sources; no cyber-relevant decision function documented",
    "liars dividend": "strategic exploitation of scepticism by a communicator, not an individual judgment bias",
    "deindividuation": "psychological state and mechanism of the online disinhibition effect",
    "homophily": "network tie-formation tendency; the judgment component is the similarity-attraction effect",
    "undertrust": "sub-variant of algorithm aversion (disuse of automation)",
    "first person effect": "sub-variant of third-person perception (same self-other asymmetry)",
    "influence of presumed influence": "media-effects model extending third-person perception",
    "ikea effect": "sub-variant of effort justification and the endowment effect; no cyber function documented",
    "implicit bias": "umbrella over stereotype and intergroup biases",
    "selective sharing": "behaviour, not a bias construct",
    "trust bias": "ambiguous label: used for truth bias and for position-based trust in rankings",
    "automation surprise": "system-induced event in human-automation interaction, not a judgment bias",
    "compassion fade": "charitable-giving context only; no cyber-relevant decision function documented",
    "diminishing sensitivity": "component of reference-dependent valuation (prospect theory value function)",
    "majority illusion": "network-structural artefact of perceived prevalence",
    "preference reversal": "consequence of hyperbolic discounting and elicitation effects, not a separate bias",
    "self fulfilling prophecy": "social process, not an individual judgment bias",
    "social loafing": "group effort reduction; related to diffusion of responsibility, not a judgment bias",
    "straw man fallacy": "argumentation fallacy committed by a communicator, not a cognitive bias",
    "sycophancy": "behaviour of language models in the included sources, not human judgment",
    "underreaction": "investment-specific; sub-variant of conservatism in belief revision",
    "word of mouth effect": "marketing phenomenon; the judgment component is social proof",
    "affective polarization": "intergroup attitude outcome; a form of in-group bias",
    "egocentric bias": "umbrella label: the sources use it for advice discounting, perspective-taking failures "
                       "and self-other misperception, covered by curse of knowledge, false consensus and "
                       "self-serving bias",
    "self censorship": "behaviour; its bias component is the spiral of silence",
    "interrogative suggestibility": "individual-difference measure (trait)",
    "impulse buying": "behaviour, not a bias construct",
    "epistemic bubble": "information-environment structure, not an individual judgment bias",
    "identifiable victim effect": "charitable-giving context only; no cyber-relevant decision function documented",
    "psychic numbing": "sub-variant of scope insensitivity",
    "self deception": "umbrella motivational construct",
    "transparency paradox": "policy argument about notice and consent, not a judgment bias",
    "boomerang effect": "persuasion analogue of the backfire effect; mechanism covered by psychological reactance",
    "false negative bias": "label for a detection criterion shift, not a named construct",
    "false positive bias": "label for a detection criterion shift, not a named construct",
    "moral wiggle room": "strategic use of uncertainty; a form of information avoidance",
    "endorsement heuristic": "sub-variant of social proof (credibility from others' endorsement)",
    "ethnocentrism": "attitude; umbrella of in-group bias",
    "expectation bias": "perceptual form of confirmation bias",
    "expressive responding": "survey response behaviour, not a judgment bias",
    "generation effect": "memory encoding advantage, not a judgment bias; no cyber decision function documented",
    "human favoritism": "sub-variant of algorithm aversion",
    "irony of automation": "system-design paradox, not a judgment bias",
    "proteus effect": "behavioural effect of avatars, not a judgment bias",
    "under trust": "sub-variant of algorithm aversion (disuse of automation)",
    "acquiescence bias": "survey response style (method bias)",
    "demand characteristics": "experimental artefact (method bias)",
    "chilling effect": "behavioural deterrence under surveillance, not a judgment bias",
    "narrative transportation": "persuasion process (absorption in a story), not a bias",
    "self reference effect": "memory encoding advantage, not a judgment bias",
    "search engine manipulation effect": "domain instance of position bias in ranked results",
    "retrieval enhanced suggestibility": "sub-variant of the misinformation effect",
    "drm effect": "laboratory false-memory paradigm",
    "mandela effect": "popular label for shared false memories",
    "news finds me perception": "media-use belief, not a judgment bias",
    "snob effect": "consumer demand effect; no cyber-relevant decision function documented",
    "conspiracist ideation": "individual-difference disposition (trait)",
    "conspiracy thinking": "individual-difference disposition (trait)",
    "ontological confusions": "thinking-style disposition (trait)",
    "design fixation": "sub-variant of functional fixedness",
    "false balance": "communication practice, not an individual judgment bias",
    "false dichotomy": "argumentation fallacy committed by a communicator, not a cognitive bias",
    "filter bubble effect": "as filter bubble (structural exposure phenomenon)",
    "hypothetical bias": "elicitation-method bias (stated versus revealed preferences)",
    "presumed influence": "media-effects model extending third-person perception",
    "reflection effect": "component of reference-dependent risk attitude (prospect theory)",
    "selective retention": "memory form of confirmatory processing (selective exposure, biased assimilation)",
    "aesthetic usability effect": "sub-variant of the halo effect",
    "attitude behavior gap": "behavioural gap, not a bias; its privacy form is the privacy paradox",
    "authenticity heuristic": "not an established named construct; overlaps the realism and reputation heuristics",
    "clinical inertia": "clinical-practice form of status quo bias",
    "diagnostic momentum": "clinical-reasoning form of anchoring and premature closure",
    "distractor devaluation": "attention-evaluation effect; no cyber-relevant decision function documented",
    "downward comparison": "social comparison process, not a bias",
    "upward social comparison": "social comparison process, not a bias",
    "effort aversion": "sub-variant of cognitive miserliness",
    "euphemistic labeling": "moral disengagement mechanism, not a judgment bias",
    "evaluation bias": "unspecific label",
    "expectancy violation bias": "unspecific label; overlaps expectancy violation in credibility research",
    "false polarization": "consequence of naive realism",
    "funding bias": "research sponsorship bias (method)",
    "hawthorne effect": "observation artefact (method)",
    "heuristic acceptance": "unspecific label",
    "illusion of learning": "sub-variant of overestimation and fluency-based metacognitive error",
    "illusion of objectivity": "sub-variant of naive realism and the bias blind spot",
    "interpretive bias": "label used for two unrelated interpretation errors in the sources",
    "interviewer bias": "method bias",
    "momentum effect": "investment-specific; no cyber-relevant decision function documented",
    "nocebo effect": "expectation-induced symptom effect, not a judgment bias",
    "not invented here": "sub-variant of reactive devaluation (devaluing proposals by their origin)",
    "pain of paying": "consumer-payment effect; no cyber-relevant decision function documented",
    "post purchase dissonance": "dissonance state after purchase, not a bias",
    "second person effect": "variant of third-person perception",
    "silencing effect": "behavioural outcome; its bias component is the spiral of silence",
    "stereotype threat": "performance effect of stereotypes, not a judgment bias",
    "testimonial injustice": "credibility deficit from prejudice; a form of stereotype bias in source judgments",
    "trust miscalibration": "umbrella over automation bias and algorithm aversion",
    "uniqueness neglect": "mechanism of algorithm aversion (resistance to AI judging one's unique case)",
}

# ── Existing leaves merged into another leaf or removed ────────────────────────
MERGES: dict[str, dict] = {
    "denominator_insensitivity": {
        "into": "denominator_neglect",
        "reason": "same construct (attention to numerators while ignoring denominators in ratio judgments), "
                  "listed twice in two families; no round-2 source used the term"},
    "unrealistic_optimism": {
        "into": "optimism_bias",
        "reason": "same construct in the same cluster: Weinstein's unrealistic optimism is the origin of the "
                  "optimism bias label and round-2 sources use the terms interchangeably"},
}

# ── Existing leaves flagged (duplicate-like or weakly supported) but kept ───────
FLAGGED: dict[str, str] = {
    "correspondence_bias": "near-synonym of fundamental_attribution_error (Gilbert and Malone); kept because "
                           "part of the literature separates the two",
    "in_group_favoritism": "component of in_group_bias (favouritism versus derogation); kept as the narrower construct",
    "obedience_to_authority": "behavioural counterpart of authority_bias; kept because obedience is studied separately",
    "warning_habituation": "domain-specific sub-variant of habituation (other family); kept for its cyber evidence",
    "self_licensing_effect": "umbrella of moral_licensing; no round-2 source",
    "immediacy_effect": "near-synonym of present_bias; one round-2 source",
    "retrievability_bias": "sub-form of the availability heuristic (Tversky and Kahneman)",
    "base_rate_dilution": "uncommon label; the round-2 sources name it the dilution effect (Nisbett et al.)",
    "goal_shielding": "self-regulation mechanism rather than a judgment bias; no round-2 source",
    "belief_echo_effect": "most raw hits were 'echo chamber' (corrected as not a bias); support rests on the "
                          "sources that name belief echoes",
}
