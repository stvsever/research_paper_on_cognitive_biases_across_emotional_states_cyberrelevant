# Taxonomy evidence and additions (round 3)

Generated 2026-12-15T22:26:14+0100 by `src/taxonomy_review/16_bottom_up_taxonomy.py`. Extraction analysed: `src/review_stages/24_taxonomy_review_round3/outputs`. Adjudication: adjudication file round3_adjudication.csv. The taxonomy v3 (241 leaves, 41 clusters, 11 families) is kept; this file documents its leaves and proposes additions. Labels of proposed new clusters are provisional.

## Evidence per v3 leaf (leaf_evidence.csv)

- Documentation class of the 241 leaves: round 3 and round 2 sources: 178; round 2 sources: 50; catalogue only: 7; not documented: 6.
- Round 2 (review record, round 2's consolidation): 228 leaves named by at least one included source, 217 by at least two independent sources; by name or alias alone: 219 leaves.
- Round 3: 178 leaves named.
- Searched by name in round 3 (a generic or catalogue search term, or a snowball term, is a name of the leaf): 130 of 241 leaves; the others can only be found through the generic terms or by snowballing (search_terms_round3 in leaf_evidence.csv).
- Catalogue only (7): cryptomnesia (wikipedia_list_current; wikipedia_list_2016_codex_source); telescoping_effect (wikipedia_list_current; wikipedia_list_2016_codex_source); pseudo_certainty_effect (wikipedia_list_current; wikipedia_list_2016_codex_source); scope_insensitivity (wikipedia_list_current); reactive_devaluation (wikipedia_list_current; wikipedia_list_2016_codex_source); false_uniqueness_effect (wikipedia_list_current); state_dependent_memory (wikipedia_list_current).
- Not documented in these sources or catalogues (6): goal_shielding; possibility_effect; inaction_inertia; self_licensing_effect; capture_error; visceral_bias. Catalogues itemised: the Wikipedia list (current revision, whose sections follow the task-by-flavour scheme of Dimara et al. 2020; August 2016 revision, the source of the Cognitive Bias Codex) and the round-2 catalogue list (terms.CATALOGUE_TERMS, which by construction left out the v2 leaves and records no per-entry source). The item lists of Dimara et al. (2020, 154 biases, in the paper's PDF) and Arnott (2006) are not itemised; check the leaves above against them by hand.

## Additional leaves (new_leaf_candidates.csv, taxonomy_candidate.json)

- Names matching no leaf, not excluded, with at least 2 independent included sources: 17; passing the automatic checks: 12; flagged (probable synonym, sub-variant or round-2 rejection): 5.
- Placed in taxonomy_candidate.json: 17 (into existing clusters: 17; into proposed new clusters: 0, 0 cluster(s) of at least 3 leaves). These are pending adjudication (synonym, sub-variant or umbrella of an existing leaf; near_duplicates_shortlist.csv).
- Existing-cluster fit: a candidate fits when its cosine to the cluster centroid is at least 0.484, the 5th percentile of the existing leaves' fit to their own cluster (leave one out).

| leaf | independent sources | cluster | family | flags |
| --- | --- | --- | --- | --- |
| regret aversion | 13 | inertia_delay_and_nonaction | temporal_choice_default_action_and_commitment_biases | rejected at round-2 curation: investment-specific in the included sources; no cyber-relevant decision function documented |
| selective perception | 10 | first_impression_and_surface_inference | trust_source_credibility_and_truth_judgment_biases |  |
| out-of-the-loop phenomenon | 10 | attentional_selection_under_load | attention_salience_and_signal_detection_biases |  |
| ikea effect | 10 | reference_dependence_and_risk_attitude | risk_probability_uncertainty_and_outcome_valuation_biases | definition close to leaf endowment_effect (0.79; synonym or sub-variant?) | rejected at round-2 curation: sub-variant of effort justification and the endowment effect; no cyber function documented |
| zero-price effect | 8 | reference_dependence_and_risk_attitude | risk_probability_uncertainty_and_outcome_valuation_biases |  |
| jumping to conclusions | 7 | confirmatory_processing | evidence_search_hypothesis_testing_and_belief_updating_biases |  |
| probability matching | 6 | certainty_ambiguity_and_probability_weighting | risk_probability_uncertainty_and_outcome_valuation_biases | definition close to leaf ambiguity_aversion (0.76; synonym or sub-variant?) |
| snob effect | 4 | conformity_and_consensus | social_influence_authority_affiliation_and_identity_biases | definition close to leaf selective_exposure (0.75; synonym or sub-variant?) | rejected at round-2 curation: consumer demand effect; no cyber-relevant decision function documented |
| distinction bias | 3 | option_structure_and_order_effects | interface_choice_architecture_automation_and_warning_response_biases |  |
| emotional reasoning | 2 | confirmatory_processing | evidence_search_hypothesis_testing_and_belief_updating_biases |  |
| correlation-causation fallacy | 2 | causal_pattern_and_story_completion | evidence_search_hypothesis_testing_and_belief_updating_biases |  |
| pro-innovation bias | 2 | confidence_calibration_errors | self_assessment_attribution_and_metacognitive_biases |  |
| audience-tuning effect | 2 | salience_prominence_and_vividness | attention_salience_and_signal_detection_biases |  |
| selective adherence | 2 | automation_and_algorithm_reliance | interface_choice_architecture_automation_and_warning_response_biases | definition close to leaf algorithm_appreciation (0.76; synonym or sub-variant?) |
| curiosity gap | 2 | salience_prominence_and_vividness | attention_salience_and_signal_detection_biases |  |
| unity | 2 | self_presentation_visibility_and_audience_misperception | privacy_disclosure_and_self_presentation_biases |  |
| control paradox | 2 | privacy_and_disclosure_tradeoffs | privacy_disclosure_and_self_presentation_biases |  |


## Diagnostic: bottom-up clustering against v3 (does not change the hierarchy)

- 168 name groups with at least 2 independent sources (151 of them v3 leaves); Ward clustering of definition embeddings (sentence-transformers/all-MiniLM-L6-v2): 24 clusters (silhouette 0.1322), 7 families (silhouette 0.1026).
- Bootstrap (200 resamples): ARI clusters 0.461 (0.375 to 0.562), families 0.381; unstable clusters (mean best Jaccard below 0.5): 9 of 24.
- Agreement with v3 over the 151 v3 leaves present: ARI clusters 0.15, families 0.122 (NMI 0.644 and 0.323). Silhouette of v3's own clusters in the same space: -0.0509 (families -0.0066); on the leaf definitions of leaf_definitions.json: -0.0334.

## Files

leaf_evidence.csv, leaf_sources.csv (every included source credited to every leaf, per round, by DOI or OpenAlex id, with the name it used and how it was matched), new_leaf_candidates.csv (column decision), near_duplicates_shortlist.csv (column decision), unmatched_names.csv (every name that matches no leaf, with its nearest leaves; its columns are the adjudication file format: decision synonym or subvariant with leaf, umbrella, not_a_construct, add with cluster and family), taxonomy_candidate.json, clustering_diagnostics.json, definition_embeddings.npz.
