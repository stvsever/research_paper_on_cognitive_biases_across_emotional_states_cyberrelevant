"""Term lists of the second review round: the query grid and the screening lexicons.

Three bias-term sources form axis (i) of the grid:
  generic   generic bias and heuristic terms;
  leaf      the 200 leaf names of the frozen taxonomy (v2) with their standard aliases;
  catalogue named constructs from well-known public bias catalogues that are not leaves:
            the Wikipedia list of cognitive biases and the Cognitive Bias Codex (Benson and
            Manoogian 2016), Dimara et al. (2018, IEEE TVCG) for visual judgement, Arnott (2006)
            for decision support, Montibeller and von Winterfeldt (2015) for risk analysis,
            Cialdini's principles of influence, Sundar's MAIN-model and privacy heuristics
            (2008; Sundar et al. 2020) and the credibility heuristics of Metzger et al. (2010).
Axis (ii) is the ten security and online decision contexts of the protocol.

Catalogue terms are search terms only; whether a construct enters the taxonomy is decided
from the harvested evidence (stage 09), never from its presence in this list.

Round 3 (bottom-up; common.BOTTOM_UP) searches without the leaves: axis (i) is the generic terms and
the catalogue axis CATALOGUE_TERMS plus the Wikipedia list of cognitive biases in two pinned
revisions (catalogues/wikipedia_list_of_cognitive_biases.json, written by catalogue_wikipedia.py),
because CATALOGUE_TERMS left out every catalogue entry that was a v2 leaf. Axis (ii) has 13 blocks:
the ten of round 2 (unchanged, so identical queries of the 12 Dec harvest can be reused) plus
influence operations and information manipulation, social media and online platforms, and online
persuasion, advertising and dark patterns. At screening, each block is its query terms plus the
screening-only terms in CONTEXT_SCREEN_EXTRA (variants and the specific online terms of round 2's
ONLINE_TERMS, assigned to their block); ONLINE_TERMS itself is not used in round 3.
"""

from __future__ import annotations

import json
from pathlib import Path

from common import BOTTOM_UP, load_taxonomy, norm_text, taxonomy_rows

# ── Axis (i): bias and heuristic terms ─────────────────────────────────────────

GENERIC_BIAS_TERMS = [
    "cognitive bias", "cognitive biases", "heuristics and biases", "judgment bias", "judgement bias",
    "decision bias", "decision-making bias", "reasoning bias", "behavioral bias", "behavioural bias",
    "cognitive heuristic", "cognitive heuristics", "judgmental heuristic", "mental shortcut",
    "mental shortcuts", "bounded rationality", "dual-process", "heuristic processing",
    "heuristic-systematic", "cognitive illusion", "decision error", "thinking error",
]

# Leaf key -> phrase used for the key itself, when the automatic underscore-to-space form is
# not the usual spelling.
_LEAF_PHRASE_FIX = {
    "von_restorff_effect": "von restorff effect",
    "dunning_kruger_effect": "dunning kruger effect",
    "gambler_fallacy": "gamblers fallacy",
    "hot_cold_empathy_gap": "hot cold empathy gap",
    "peak_end_rule": "peak end rule",
    "pseudo_certainty_effect": "pseudocertainty effect",
    "out_group_homogeneity_bias": "outgroup homogeneity",
    "in_group_bias": "ingroup bias",
    "in_group_favoritism": "ingroup favoritism",
}

# Standard aliases and spelling variants (literature usage). An alias maps a surface form to
# exactly one leaf; forms that are sub-variants are mapped in stage 09, not here.
LEAF_ALIASES: dict[str, list[str]] = {
    "salience_bias": ["salience effect", "perceptual salience bias"],
    "vividness_effect": ["vividness bias", "vividness"],
    "picture_superiority_effect": ["picture superiority"],
    "von_restorff_effect": ["isolation effect", "von restorff"],
    "novelty_effect": ["novelty bias"],
    "prominence_effect": ["prominence bias"],
    "attentional_bias": ["attention bias", "attentional biases"],
    "inattentional_blindness": ["inattention blindness"],
    "cognitive_tunneling": ["attentional tunneling", "attentional tunnelling", "cognitive tunnelling", "tunnel vision"],
    "attentional_narrowing": ["attention narrowing", "narrowing of attention"],
    "divided_attention_effect": ["divided attention"],
    "vigilance_decrement": ["vigilance decline"],
    "negativity_bias": ["negativity effect"],
    "threat_superiority_effect": ["threat superiority", "threat detection advantage"],
    "alarm_fatigue": ["alert fatigue", "alarm fatigue", "warning fatigue"],
    "warning_habituation": ["habituation to warnings", "habituation to security warnings", "security warning habituation"],
    "cry_wolf_effect": ["cry wolf effect", "cry wolf"],
    "banner_blindness": ["banner blindness"],
    "halo_effect": ["halo bias", "halo error"],
    "horn_effect": ["horns effect", "reverse halo effect", "devil effect"],
    "prestige_bias": ["prestige heuristic"],
    "reputation_heuristic": ["reputation cue"],
    "expertise_heuristic": ["expert heuristic", "expertise cue"],
    "truth_bias": ["truth default", "truth default theory", "truth bias"],
    "illusory_truth_effect": ["illusory truth", "truth effect", "repetition induced truth effect", "illusion of truth"],
    "fluency_heuristic": ["fluency effect"],
    "processing_fluency_effect": ["processing fluency", "cognitive fluency", "perceptual fluency"],
    "familiarity_heuristic": ["familiarity bias", "familiarity effect"],
    "recognition_heuristic": ["recognition heuristic"],
    "mere_exposure_effect": ["mere exposure", "exposure effect"],
    "first_impression_bias": ["first impression effect", "first impressions"],
    "primacy_effect": ["primacy bias"],
    "confirmation_bias": ["confirmatory bias", "confirmation biases"],
    "myside_bias": ["my side bias"],
    "belief_perseverance": ["belief persistence", "belief perseverance effect"],
    "motivated_reasoning": ["motivated cognition", "motivated reasoning bias"],
    "selective_exposure": ["selective exposure effect", "congeniality bias"],
    "selective_scrutiny": ["disconfirmation bias"],
    "biased_assimilation": ["biased assimilation"],
    "attitude_polarization": ["attitude polarisation", "belief polarization", "belief polarisation"],
    "anchoring_effect": ["anchoring bias", "anchoring heuristic", "anchoring and adjustment", "anchoring"],
    "insufficient_adjustment": ["anchoring and insufficient adjustment"],
    "framing_effect": ["framing bias", "framing effects"],
    "attribute_substitution": ["substitution heuristic"],
    "attribute_framing": ["attribute framing effect"],
    "goal_framing": ["goal framing effect"],
    "representativeness_heuristic": ["representativeness bias", "representativeness"],
    "base_rate_neglect": ["base rate fallacy", "base rate bias", "neglect of base rates"],
    "conjunction_fallacy": ["conjunction effect"],
    "disjunction_fallacy": ["disjunction effect"],
    "law_of_small_numbers": ["belief in the law of small numbers"],
    "insensitivity_to_sample_size": ["sample size neglect", "sample size insensitivity"],
    "ratio_bias": ["ratio bias effect"],
    "denominator_neglect": ["denominator bias"],
    "regression_fallacy": ["regression to the mean fallacy"],
    "narrative_fallacy": ["narrative bias"],
    "apophenia": ["patternicity"],
    "clustering_illusion": ["clustering illusion"],
    "illusion_of_validity": ["illusion of validity"],
    "proportionality_bias": ["proportionality bias"],
    "intentionality_bias": ["intentionality bias"],
    "teleological_bias": ["teleological thinking", "promiscuous teleology"],
    "causal_oversimplification": ["single cause fallacy"],
    "conservatism_bias": ["conservatism in belief revision", "conservatism bias"],
    "order_effect": ["order effects", "order bias"],
    "recency_bias": ["recency effect"],
    "continued_influence_effect": ["continued influence", "continued influence of misinformation"],
    "misinformation_effect": ["misinformation effect"],
    "belief_echo_effect": ["belief echoes", "belief echo"],
    "premature_closure": ["premature closure"],
    "availability_heuristic": ["availability bias", "availability effect"],
    "availability_cascade": ["availability cascade"],
    "retrievability_bias": ["ease of retrieval", "retrievability"],
    "source_monitoring_error": ["source monitoring", "source monitoring errors", "source memory error"],
    "source_confusion": ["source confusion"],
    "misattribution": ["memory misattribution"],
    "false_attribution": ["false attribution"],
    "cryptomnesia": ["inadvertent plagiarism"],
    "sleeper_effect": ["sleeper effect"],
    "hindsight_bias": ["knew it all along", "creeping determinism", "hindsight effect"],
    "consistency_bias": ["consistency bias"],
    "rosy_retrospection": ["rosy retrospection"],
    "telescoping_effect": ["telescoping"],
    "peak_end_rule": ["peak end effect"],
    "risk_aversion": ["risk averse", "risk aversion bias"],
    "loss_aversion": ["loss aversion bias"],
    "endowment_effect": ["endowment effect"],
    "status_quo_bias": ["status quo effect"],
    "omission_bias": ["omission bias"],
    "reference_dependence": ["reference point dependence", "reference dependent"],
    "probability_neglect": ["neglect of probability"],
    "certainty_effect": ["certainty bias"],
    "possibility_effect": ["possibility effect"],
    "zero_risk_bias": ["zero risk bias"],
    "ambiguity_aversion": ["ambiguity effect", "uncertainty aversion"],
    "probability_weighting": ["probability weighting", "nonlinear probability weighting"],
    "scope_insensitivity": ["scope neglect", "scope insensitivity", "insensitivity to scope"],
    "denominator_insensitivity": ["denominator insensitivity"],
    "optimism_bias": ["optimistic bias", "comparative optimism"],
    "unrealistic_optimism": ["unrealistic optimism"],
    "normalcy_bias": ["normality bias", "normalcy bias"],
    "invulnerability_bias": ["illusion of invulnerability", "perceived invulnerability", "invulnerability illusion"],
    "pessimism_bias": ["pessimistic bias"],
    "dread_risk_effect": ["dread risk"],
    "gambler_fallacy": ["gamblers fallacy", "monte carlo fallacy"],
    "hot_hand_fallacy": ["hot hand", "hot hand effect"],
    "base_rate_dilution": ["base rate dilution"],
    "present_bias": ["present biased", "present bias"],
    "hyperbolic_discounting": ["hyperbolic discounting"],
    "immediacy_effect": ["immediacy bias"],
    "delay_discounting": ["temporal discounting", "time discounting"],
    "myopic_loss_aversion": ["myopic loss aversion"],
    "default_effect": ["default bias", "defaults effect", "default option effect"],
    "inertia_bias": ["inertia effect", "user inertia"],
    "procrastination": ["procrastination"],
    "inaction_inertia": ["inaction inertia"],
    "sunk_cost_fallacy": ["sunk cost effect", "sunk cost bias", "sunk costs"],
    "escalation_of_commitment": ["commitment escalation", "escalation of commitment"],
    "plan_continuation_bias": ["plan continuation", "get there itis"],
    "entrapment": ["psychological entrapment"],
    "effort_justification": ["effort justification"],
    "illusion_of_control": ["control illusion", "illusory control"],
    "action_bias": ["action bias"],
    "risk_compensation": ["risk homeostasis", "peltzman effect"],
    "bandwagon_effect": ["bandwagon heuristic", "bandwagon bias", "herd behavior", "herd behaviour", "herding"],
    "social_proof": ["social proof principle", "consensus heuristic", "social validation"],
    "conformity_bias": ["conformity", "conformity effect"],
    "false_consensus_effect": ["false consensus", "false consensus bias"],
    "pluralistic_ignorance": ["pluralistic ignorance"],
    "groupthink": ["group think"],
    "authority_bias": ["authority heuristic", "authority principle", "authority cue", "deference to authority"],
    "obedience_to_authority": ["obedience to authority", "obedience"],
    "psychological_reactance": ["reactance"],
    "liking_bias": ["liking principle", "liking heuristic"],
    "similarity_attraction_effect": ["similarity attraction", "similarity attraction hypothesis"],
    "reciprocity_norm": ["norm of reciprocity", "reciprocity principle", "reciprocity norm"],
    "scarcity_effect": ["scarcity heuristic", "scarcity principle", "scarcity bias"],
    "in_group_bias": ["in group bias", "ingroup bias", "intergroup bias"],
    "in_group_favoritism": ["ingroup favouritism", "in group favouritism", "in group favoritism"],
    "out_group_homogeneity_bias": ["out group homogeneity", "outgroup homogeneity effect"],
    "stereotype_bias": ["stereotyping", "stereotype bias"],
    "identity_protective_cognition": ["identity protective reasoning"],
    "hostile_media_effect": ["hostile media bias", "hostile media perception"],
    "reactive_devaluation": ["reactive devaluation"],
    "diffusion_of_responsibility": ["responsibility diffusion"],
    "bystander_effect": ["bystander apathy"],
    "social_desirability_bias": ["social desirability"],
    "evaluation_apprehension": ["evaluation apprehension"],
    "overconfidence_effect": ["overconfidence", "overconfidence bias"],
    "overestimation": ["overestimation bias"],
    "overplacement": ["better than average effect", "illusory superiority", "above average effect"],
    "overprecision": ["overprecision", "overprecision bias"],
    "dunning_kruger_effect": ["dunning kruger"],
    "overclaiming_bias": ["overclaiming"],
    "illusion_of_explanatory_depth": ["illusion of explanatory depth"],
    "planning_fallacy": ["planning fallacy"],
    "projection_bias": ["projection bias"],
    "affective_forecasting_error": ["affective forecasting", "affective forecasting errors"],
    "fundamental_attribution_error": ["fundamental attribution error"],
    "correspondence_bias": ["correspondence bias"],
    "actor_observer_bias": ["actor observer asymmetry", "actor observer effect"],
    "self_serving_bias": ["self serving attribution", "self serving bias"],
    "defensive_attribution": ["defensive attribution hypothesis"],
    "bias_blind_spot": ["bias blind spot"],
    "naive_realism": ["naive realism"],
    "cognitive_miserliness": ["cognitive miser", "cognitive misers", "miserly processing"],
    "need_for_closure": ["need for cognitive closure", "need for closure"],
    "outcome_bias": ["outcome bias"],
    "moral_licensing": ["moral licensing", "moral credentialing"],
    "self_licensing_effect": ["self licensing", "licensing effect"],
    "position_bias": ["position effect", "position effects"],
    "serial_position_effect": ["serial position"],
    "decoy_effect": ["attraction effect", "asymmetric dominance effect", "decoy effect"],
    "compromise_effect": ["compromise effect"],
    "partition_dependence": ["partition dependence"],
    "choice_overload": ["choice overload", "overchoice", "too much choice"],
    "automation_bias": ["automation bias"],
    "automation_complacency": ["automation complacency", "complacency"],
    "algorithm_appreciation": ["algorithm appreciation"],
    "algorithm_aversion": ["algorithm aversion"],
    "machine_heuristic": ["machine heuristic"],
    "habituation": ["habituation"],
    "capture_error": ["capture slip", "capture error"],
    "post_completion_error": ["post completion error"],
    "pseudo_certainty_effect": ["pseudo certainty effect"],
    "privacy_paradox": ["privacy paradox"],
    "third_person_effect": ["third person perception", "third person effect"],
    "online_disinhibition_effect": ["online disinhibition"],
    "spotlight_effect": ["spotlight effect"],
    "illusion_of_transparency": ["illusion of transparency"],
    "false_uniqueness_effect": ["false uniqueness"],
    "affect_heuristic": ["affect heuristic"],
    "misattribution_of_affect": ["affect misattribution", "misattribution of arousal"],
    "mood_congruent_judgment": ["mood congruent judgement", "mood congruence", "mood congruency effect"],
    "mood_congruent_memory": ["mood congruent recall"],
    "state_dependent_memory": ["state dependent learning", "state dependent recall"],
    "hot_cold_empathy_gap": ["hot cold empathy gap", "empathy gap"],
    "visceral_bias": ["visceral factors", "visceral influences"],
    "goal_shielding": ["goal shielding"],
    "change_blindness": ["change blindness"],
}

# Catalogue terms (axis i, third source). (term, catalogue) pairs; not leaves of v2.
CATALOGUE_TERMS: list[tuple[str, str]] = [(t, "general_catalogue") for t in [
    "curse of knowledge", "ostrich effect", "information avoidance", "ikea effect", "zero price effect",
    "information bias", "pro innovation bias", "choice supportive bias", "semmelweis reflex",
    "functional fixedness", "illusory correlation", "illusion of asymmetric insight", "impact bias",
    "ben franklin effect", "barnum effect", "forer effect", "backfire effect", "belief bias",
    "distinction bias", "focusing effect", "focalism", "frequency illusion", "hard easy effect",
    "hostile attribution bias", "identifiable victim effect", "less is better effect", "mere ownership effect",
    "naive cynicism", "not invented here", "observer expectancy effect", "post purchase rationalization",
    "restraint bias", "rhyme as reason effect", "selective perception", "social comparison bias",
    "subadditivity effect", "subjective validation", "survivorship bias", "system justification",
    "time saving bias", "unit bias", "zero sum bias", "zeigarnik effect", "worse than average effect",
    "egocentric bias", "false memory", "google effect", "just world hypothesis", "belief in a just world",
    "mental accounting", "money illusion", "contrast effect", "decoy", "cognitive dissonance",
    "choice blindness", "satisficing", "illusion of knowledge", "positivity bias", "familiarity backfire",
    "implied truth effect", "worldview backfire effect", "fading affect bias", "risk as feelings",
    "description experience gap", "single action bias", "group polarization", "information cascade",
    "spiral of silence", "foot in the door", "door in the face", "commitment and consistency",
    "consistency principle", "unity principle", "low prevalence effect", "prevalence effect",
    "satisfaction of search", "mode error", "aesthetic usability effect", "eliza effect",
    "anthropomorphism bias", "truth default", "veracity effect", "othello error", "lie bias",
    "mere urgency effect", "urgency bias", "urgency effect", "time pressure bias", "deadline effect",
    "scarcity mindset", "control paradox", "privacy calculus bias", "hyperbolic discounting of privacy",
    "optimistic bias in security", "security fatigue", "decision fatigue", "ego depletion",
    "pseudo inefficacy", "psychic numbing", "compassion fade", "default trust", "trust bias",
    "overtrust", "overreliance", "automation surprise", "out of the loop", "complacency bias",
    "effort heuristic", "price quality heuristic", "brand heuristic", "beauty is good",
    "attractiveness halo", "liking gap", "authority gradient", "status bias", "uniform effect",
    "credential heuristic", "inattentional deafness", "attentional blink", "visual heuristic",
    "illusion of skill", "illusion of control in security", "planning bias", "projection heuristic",
    "consistency heuristic", "endorsement heuristic", "expectancy violation heuristic",
    "persuasive intent heuristic", "self confirmation heuristic", "realism heuristic",
    "bandwagon heuristic", "authority heuristic", "novelty heuristic", "coolness heuristic",
    "intrusiveness heuristic", "publicness heuristic", "transparency heuristic", "benefit heuristic",
    "ephemerality heuristic", "instant gratification heuristic", "security heuristic",
    "sense of community heuristic", "fuzzy boundary heuristic", "bubble heuristic",
    "reciprocity heuristic", "online security cue", "take the best heuristic", "fast and frugal heuristics",
    "affect infusion", "emotional contagion", "negativity dominance", "loss framing",
    "gain loss framing", "presentation bias", "ranking bias", "search engine manipulation effect",
    "position effect in search", "trust in search rankings", "clickbait susceptibility",
    "bullshit receptivity", "illusion of understanding", "overclaiming", "naive scepticism",
    "lazy thinking", "intuitive thinking", "reflexive open mindedness", "illusory pattern perception",
    "conspiracy mentality", "jumping to conclusions", "need for cognition",
]]


# Catalogue search terms that name traits, states, thinking styles or theories rather than
# biases. They stay in the search grid (they retrieve relevant literature) but a record that
# names only these is assessed after records that name a bias construct (stage 08, tier 3).
TRAIT_STATE_TERMS = {
    "need for cognition", "conspiracy mentality", "bullshit receptivity", "reflexive open mindedness",
    "intuitive thinking", "lazy thinking", "emotional contagion", "cognitive dissonance",
    "decision fatigue", "ego depletion", "security fatigue", "scarcity mindset",
    "clickbait susceptibility", "naive scepticism", "privacy calculus bias",
}


# ── Axis (ii): security and online decision contexts ──────────────────────────

CONTEXTS_ROUND2: dict[str, list[str]] = {
    "phishing": ["phishing", "spear phishing", "smishing", "vishing", "phishing email",
                 "malicious email", "suspicious email", "email deception"],
    "social_engineering": ["social engineering", "pretexting", "impersonation attack",
                           "business email compromise", "manipulation attack", "baiting attack"],
    "cybersecurity_behaviour": ["cybersecurity", "cyber security", "information security",
                                "security behavior", "security behaviour", "cyber hygiene",
                                "security awareness", "usable security", "insider threat",
                                "security decision"],
    "privacy_disclosure": ["privacy", "self-disclosure", "information disclosure", "personal data",
                           "privacy decision", "data sharing", "privacy settings", "online disclosure"],
    "misinformation_deception": ["misinformation", "disinformation", "fake news", "online deception",
                                 "deepfake", "rumor", "rumour", "false news", "clickbait",
                                 "fact checking", "conspiracy theories"],
    "warnings_alerts": ["security warning", "security warnings", "warning message", "browser warning",
                        "security alert", "security alerts", "alert", "warning label", "notification",
                        "pop-up"],
    "authentication": ["authentication", "password", "passwords", "two-factor", "multi-factor",
                       "login", "credential", "passphrase"],
    "security_compliance": ["security compliance", "policy compliance", "security policy",
                            "information security policy", "compliance behavior", "compliance behaviour",
                            "security policy violation", "non-compliance"],
    "scams_fraud": ["scam", "scams", "fraud", "online fraud", "fraud victimization",
                    "fraud victimisation", "romance scam", "investment fraud", "identity theft",
                    "cybercrime", "consumer fraud", "financial exploitation"],
    "human_automation_trust": ["automation", "automated decision", "decision support system",
                               "algorithmic advice", "artificial intelligence", "AI advice", "human-AI",
                               "human-automation", "human-machine", "chatbot", "large language model",
                               "recommender system", "trust in automation", "autonomous system"],
}

# Round 3: three further blocks under the broad definition of cyber relevance (human judgment in
# digitally mediated environments where adversaries, platforms or automated systems can exploit or
# shape it). Query terms are specific; generic online words are screening-only (below).
CONTEXTS_ROUND3_NEW: dict[str, list[str]] = {
    "influence_operations": ["influence operation", "influence operations", "information operations",
                             "information manipulation", "foreign information manipulation", "FIMI",
                             "foreign interference", "election interference", "propaganda",
                             "computational propaganda", "coordinated inauthentic behavior",
                             "coordinated inauthentic behaviour", "astroturfing", "troll farm", "social bots",
                             "information warfare", "cognitive warfare", "psychological operations",
                             "disinformation campaign"],
    "social_media_platforms": ["social media", "social networking site", "social networking sites",
                               "social network site", "online social network", "online platform",
                               "online platforms", "digital platform", "digital platforms", "Facebook",
                               "Twitter", "Instagram", "TikTok", "YouTube", "WhatsApp", "Telegram", "Reddit",
                               "Weibo", "news feed", "online community", "influencer", "content moderation",
                               "user-generated content"],
    "online_persuasion_advertising": ["online advertising", "digital advertising", "online advertisement",
                                      "targeted advertising", "personalized advertising",
                                      "personalised advertising", "behavioral advertising",
                                      "behavioural advertising", "microtargeting", "native advertising",
                                      "sponsored content", "influencer marketing", "dark pattern",
                                      "dark patterns", "deceptive design", "manipulative design",
                                      "online choice architecture", "digital nudge", "digital nudging",
                                      "persuasive technology", "persuasive design", "online persuasion",
                                      "e-commerce", "online shopping", "online purchase", "online marketplace",
                                      "online reviews", "cookie consent", "cookie banner"],
}

CONTEXTS: dict[str, list[str]] = {**CONTEXTS_ROUND2, **CONTEXTS_ROUND3_NEW} if BOTTOM_UP else CONTEXTS_ROUND2

# Round 3, screening only (rule S4): each block's query terms plus these terms of the same block. The
# specific words of round 2's ONLINE_TERMS are assigned to their block; generic words for a digitally
# mediated setting (online, internet, web, e-mail, digital, app, ...) are part of the social media
# and online platforms block, so that S4 removes only records without any digital setting; whether
# adversaries, platforms or automated systems can exploit or shape the judgment is decided at
# eligibility (E3). Not carried over from ONLINE_TERMS: "security" and "surveillance" alone, "news
# media", "intelligence analysis", "intelligence analysts" and "blockchain" (no digital or
# adversarial setting implied).
CONTEXT_SCREEN_EXTRA: dict[str, list[str]] = {
    "phishing": ["phish", "phished", "phishers", "spam", "spam email", "suspicious link", "malicious link",
                 "malicious links"],
    "social_engineering": ["pretext", "baiting", "voice cloning", "ceo fraud"],
    "cybersecurity_behaviour": ["cyber", "cyberattack", "cyberattacks", "cyber attack", "cyber attacks", "malware",
                                "ransomware", "hacker", "hackers", "hacking", "data breach", "data breaches",
                                "network security", "it security", "computer security", "security incident",
                                "security incidents", "cyber threat", "cyber threats", "cyber risk", "cyberthreat",
                                "cyberthreats"],
    "privacy_disclosure": ["online surveillance", "digital surveillance", "data protection", "personal information",
                           "privacy policy", "privacy policies", "privacy notice", "data privacy"],
    "misinformation_deception": ["deception", "deceptive", "fake", "hoax", "hoaxes", "conspiracy", "infodemic",
                                 "manipulated media", "synthetic media", "false information", "debunking",
                                 "prebunking", "fact checkers", "online news", "news credibility"],
    "warnings_alerts": ["security indicator", "security indicators", "warning messages", "notifications",
                        "phishing warning", "phishing warnings"],
    "authentication": ["biometric authentication", "captcha", "2fa", "mfa", "single sign on", "password manager",
                       "password managers"],
    "security_compliance": ["security policies", "acceptable use policy", "bring your own device", "byod",
                            "shadow it"],
    "scams_fraud": ["fraudulent", "fraudster", "fraudsters", "scammer", "scammers", "cryptocurrency", "bitcoin",
                    "crypto", "ponzi", "advance fee", "tech support scam", "sextortion", "money mule",
                    "money mules"],
    "human_automation_trust": ["algorithm", "algorithms", "algorithmic", "ai", "machine learning", "robot", "robots",
                               "automated", "autonomous vehicle", "autonomous vehicles", "automated driving",
                               "self driving", "decision aid", "decision aids", "decision support",
                               "clinical decision support", "generative ai", "chatgpt", "llm", "llms",
                               "conversational agent", "conversational agents", "virtual assistant",
                               "voice assistant", "explainable ai", "xai", "recommender systems",
                               "recommendation system", "recommendation systems"],
    "influence_operations": ["troll", "trolls", "bot", "bots", "social bot", "state sponsored", "psyops",
                             "hybrid threat", "hybrid threats", "hybrid warfare", "narrative warfare",
                             "influence campaign", "influence campaigns", "information disorder",
                             "political manipulation", "disinformation campaigns", "troll farms"],
    "social_media_platforms": ["social network", "social networks", "social networking", "online communities",
                               "influencers", "microblog", "microblogging", "wechat", "snapchat", "linkedin",
                               "mastodon", "bluesky", "tweet", "tweets", "retweet", "retweets", "online",
                               "internet", "web", "website", "websites", "web page", "webpage", "e mail", "email",
                               "emails", "smartphone", "smartphones", "mobile app", "mobile apps", "app", "apps",
                               "digital", "computer", "computers", "browser", "virtual", "metaverse",
                               "information system", "information systems", "information technology"],
    "online_persuasion_advertising": ["ecommerce", "online retail", "online retailer", "online retailers",
                                      "online consumer", "online consumers", "online purchasing", "online purchases",
                                      "online review", "product reviews", "customer reviews", "online ratings",
                                      "online advertisements", "online ads", "mobile advertising", "banner ads",
                                      "pop up ads", "loot box", "loot boxes", "in app purchase", "in app purchases",
                                      "online gambling", "online gaming", "online auction", "online auctions"],
}

# Context words used by the screening rule in addition to the ten blocks above: general
# online and digital decision settings (security-adjacent, protocol rule b). Round 2 only.
ONLINE_TERMS = [
    "online", "internet", "web", "website", "websites", "e mail", "email", "emails", "social media",
    "social network", "social networking", "digital", "cyber", "computer", "computers", "smartphone",
    "mobile app", "app", "apps", "e commerce", "online shopping", "facebook", "twitter", "instagram",
    "tiktok", "youtube", "whatsapp", "telegram", "reddit", "news feed", "browser", "malware",
    "ransomware", "hacker", "hackers", "hacking", "cyberattack", "cyberattacks", "cyber attack",
    "data breach", "surveillance", "spam", "virtual", "ai", "algorithm", "algorithms", "algorithmic",
    "robot", "robots", "machine learning", "information technology", "information system",
    "information systems", "it security", "cryptocurrency", "blockchain", "bitcoin",
    "network security", "security", "deception", "deceptive", "fraudulent", "automated",
    "autonomous vehicle", "autonomous vehicles", "automated driving", "decision aid", "decision aids",
    "decision support", "intelligence analysis", "intelligence analysts", "online news", "news media",
]


# ── Helpers ────────────────────────────────────────────────────────────────────

def leaf_phrase(leaf: str) -> str:
    return _LEAF_PHRASE_FIX.get(leaf, leaf.replace("_", " "))


def leaf_surface_forms() -> dict[str, list[str]]:
    """Leaf key -> normalised surface forms (key phrase first, then aliases)."""
    rows = taxonomy_rows(load_taxonomy())
    out: dict[str, list[str]] = {}
    for r in rows:
        leaf = r["leaf"]
        forms = [norm_text(leaf_phrase(leaf))] + [norm_text(a) for a in LEAF_ALIASES.get(leaf, [])]
        seen, uniq = set(), []
        for f in forms:
            if f and f not in seen:
                uniq.append(f)
                seen.add(f)
        out[leaf] = uniq
    return out


def alias_index() -> dict[str, str]:
    """Normalised surface form -> leaf key. Raises if one form maps to two leaves."""
    idx: dict[str, str] = {}
    for leaf, forms in leaf_surface_forms().items():
        for f in forms:
            if f in idx and idx[f] != leaf:
                raise ValueError(f"alias collision: {f!r} -> {idx[f]} and {leaf}")
            idx[f] = leaf
    return idx


def all_context_terms() -> list[str]:
    """Screening lexicon of rule S4. Round 2: the ten blocks plus ONLINE_TERMS. Round 3: the 13 blocks,
    each with its screening-only terms (CONTEXT_SCREEN_EXTRA)."""
    terms = [t for block in CONTEXTS.values() for t in block]
    if BOTTOM_UP:
        return sorted({norm_text(t) for t in terms + [t for b in CONTEXT_SCREEN_EXTRA.values() for t in b]})
    return sorted({norm_text(t) for t in terms + ONLINE_TERMS})


def context_block_terms() -> dict[str, list[str]]:
    """Block -> normalised screening terms (query terms plus screening-only terms in round 3)."""
    out = {}
    for b, terms in CONTEXTS.items():
        extra = CONTEXT_SCREEN_EXTRA.get(b, []) if BOTTOM_UP else []
        out[b] = sorted({norm_text(t) for t in terms + extra})
    return out


# ── Round 3: the catalogue axis without leaf seeding ─────────────────────────

WIKIPEDIA_CATALOGUE = Path(__file__).resolve().parent / "catalogues" / "wikipedia_list_of_cognitive_biases.json"


def bottom_up_catalogue() -> list[dict]:
    """CATALOGUE_TERMS plus the Wikipedia list (two revisions), merged by normalised form. Each entry:
    {"term": query form, "sources": [...]} with sources 'catalogue_terms_round2' and/or
    'wikipedia_current' / 'wikipedia_2016'. Generic terms are excluded (they form their own axis)."""
    generic = {norm_text(t) for t in GENERIC_BIAS_TERMS}
    merged: dict[str, dict] = {}
    for t, _cat in CATALOGUE_TERMS:
        k = norm_text(t)
        if k in generic:
            continue
        e = merged.setdefault(k, {"term": t.lower(), "sources": []})
        if "catalogue_terms_round2" not in e["sources"]:
            e["sources"].append("catalogue_terms_round2")
    wiki = json.loads(WIKIPEDIA_CATALOGUE.read_text(encoding="utf-8"))
    for w in wiki["terms"]:
        k = norm_text(w["term"])
        if k in generic:
            continue
        e = merged.setdefault(k, {"term": w["term"], "sources": []})
        for rev in w["revisions"]:
            src = f"wikipedia_{rev}"
            if src not in e["sources"]:
                e["sources"].append(src)
    return [merged[k] for k in sorted(merged)]
