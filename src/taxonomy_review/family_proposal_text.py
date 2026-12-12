"""Text of family_structure_proposal.md. Every number is read from the evidence dictionary of
stage 12 (family_structure_evidence.json); the judgement is the curator's, written after reading
that evidence."""

from __future__ import annotations

SHORT = {
    "attention_salience_and_signal_detection_biases": "Attention and signal detection",
    "trust_source_credibility_and_truth_judgment_biases": "Trust and truth judgment",
    "evidence_search_hypothesis_testing_and_belief_updating_biases": "Evidence search and belief updating",
    "memory_familiarity_and_source_monitoring_biases": "Memory and source monitoring",
    "risk_probability_uncertainty_and_outcome_valuation_biases": "Risk and outcome valuation",
    "temporal_choice_default_action_and_commitment_biases": "Temporal choice, defaults and commitment",
    "social_influence_authority_affiliation_and_identity_biases": "Social influence and identity",
    "self_assessment_attribution_and_metacognitive_biases": "Self-assessment and attribution",
    "interface_choice_architecture_automation_and_warning_response_biases": "Interface, automation and warning response",
    "privacy_disclosure_and_self_presentation_biases": "Privacy disclosure and self-presentation",
    "affective_evaluation_and_mood_congruent_judgment_biases": "Affective evaluation",
}
FUN = {
    "trust_credibility": "trust", "urgency_time_pressure": "urgency", "search_evidence_evaluation": "evidence",
    "privacy_disclosure_self_presentation": "privacy", "compliance_exception_management": "compliance",
    "authority_social_influence": "social", "other": "other",
}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%" if 0 < x < 0.01 else f"{100 * x:.0f}%"


def _evidence_share(r: dict) -> float:
    p = r["function_profile"]
    return p["search_evidence_evaluation"] / max(sum(p.values()), 1)


def render(ev: dict) -> str:
    fam = ev["families"]
    order = sorted(fam, key=lambda f: -fam[f]["sources"])
    tot_fun = sum(ev["function_totals"].values())
    ev_share = ev["function_totals"]["search_evidence_evaluation"] / max(tot_fun, 1)
    inter = fam["interface_choice_architecture_automation_and_warning_response_biases"]
    att = fam["attention_salience_and_signal_detection_biases"]
    aff = fam["affective_evaluation_and_mood_congruent_judgment_biases"]
    auto_src = inter["cluster_sources"].get("automation_and_algorithm_reliance", 0)
    routine_src = inter["cluster_sources"].get("routine_interaction_and_alert_response", 0)
    warn_src = att["cluster_sources"].get("threat_and_warning_signal_processing", 0)

    lines = [
        "# Family-level check of the taxonomy (review round 2)",
        "",
        "Status: proposal only. Taxonomy v3 keeps the 11 families of v2 unchanged; nothing below is applied.",
        "Evidence: `family_structure_evidence.json` (stage 12), computed on the verified construct mentions of",
        f"the {ev['mapped_sources']:,} included sources whose constructs map to a v3 leaf "
        f"({ev['mapped_mentions']:,} mentions; {ev['unmapped_mentions']:,} further mentions map to no leaf).",
        "",
        "## Recommendation",
        "",
        "**Keep the 11 families for the current paper.** Every family has round-2 support, every accepted new",
        "construct fits an existing family (one new cluster was needed, none outside a family), and the frequent",
        "constructs that fit no leaf are not cognitive biases (theories, motivational states, traits and",
        "information-environment structures). Two boundary problems are worth fixing in the next instrument",
        "version, which would require re-scoring the affected families:",
        "",
        f"1. **Warning and alert response is split over two families.** Alarm fatigue, warning habituation, cry-wolf",
        f"   and banner blindness sit in Attention ({warn_src:,} sources in that cluster), while habituation and",
        f"   capture, post-completion and mode errors sit in Interface ({routine_src:,} sources). Proposal: move the routine",
        "   interaction and alert response cluster into the Attention family, renamed to cover warning responses.",
        f"2. **Interface, automation and warning response mixes two mechanisms.** {auto_src:,} of its {inter['sources']:,}",
        f"   sources ({_pct(auto_src / max(inter['sources'], 1))}) concern automation and algorithm reliance, a distinct",
        "   decision function (human-automation trust) with its own literature, while option-structure effects are",
        "   choice-architecture biases. Proposal: a separate family 'Automation and algorithm reliance' (automation",
        "   bias, complacency, algorithm appreciation and aversion, machine heuristic, Eliza effect), with option",
        "   structure and order effects staying as 'Choice architecture'. This would give 12 families.",
        "",
        "No merger of families is supported: the closest pairs by shared sources stay well apart (table below).",
        "",
        "## Coverage per family (v3 leaves, round-2 evidence)",
        "",
        "| Family | Leaves | Leaves with support | Sources | Share of sources | Studied in cyber context | Dominant function |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for f in order:
        r = fam[f]
        lines.append(f"| {SHORT[f]} | {r['leaves_v3']} | {r['leaves_with_round2_support']} | {r['sources']:,} | "
                     f"{_pct(r['share_of_mapped_sources'])} | {_pct(r['share_sources_cyber_context_studied'])} | "
                     f"{FUN.get(r['dominant_function'], r['dominant_function'])} |")
    top3 = order[:3]
    top3_share = sum(fam[f]["share_of_mapped_sources"] for f in top3)
    lines += [
        "",
        f"Reading. Evidence is concentrated: {', '.join(SHORT[f] for f in top3)} hold {_pct(top3_share)} of the",
        f"mapped sources (a source can name several families), while Affective evaluation has {aff['sources']:,}",
        f"sources for {aff['leaves_v3']} leaves. The affective family is thin",
        "because cyber abstracts name emotions (fear, anger, FOMO) rather than affect-based bias constructs; it",
        "remains necessary for this paper, whose question is how emotional states shift bias susceptibility.",
        "",
        "## Do the decision functions separate the families?",
        "",
        f"Across all mapped mentions, {_pct(ev_share)} were assigned to information search and evidence evaluation.",
        "Function profiles therefore overlap strongly (highest cosine similarities below). Families whose",
        "mentions are less than 60% evidence evaluation: "
        + "; ".join(f"{SHORT[f]} ({_pct(_evidence_share(fam[f]))} evidence, dominant other function: "
                    f"{FUN[max((k for k in fam[f]['function_profile'] if k not in ('search_evidence_evaluation', 'other')), key=lambda k: fam[f]['function_profile'][k])]})"
                    for f in order if _evidence_share(fam[f]) < 0.6) + ".",
        "The other families are almost entirely evidence evaluation. The six decision functions of the inclusion",
        "rule describe where a bias matters, not how it works; they are a poor basis for families, and the",
        "current mechanism-based families should stay.",
        "",
        "| Family pair | Cosine (function profile) |",
        "| --- | ---: |",
    ]
    for p in ev["function_profile_similarity_top"][:6]:
        lines.append(f"| {SHORT[p['a']]} / {SHORT[p['b']]} | {p['cosine_function_profile']:.2f} |")
    lines += [
        "",
        "## Overlap: families named together in the same source",
        "",
        "| Family pair | Shared sources | Jaccard |",
        "| --- | ---: | ---: |",
    ]
    for p in ev["source_overlap_top"][:6]:
        lines.append(f"| {SHORT[p['a']]} / {SHORT[p['b']]} | {p['shared_sources']:,} | {p['jaccard_sources']:.2f} |")
    lines += [
        "",
        "## Orphan concepts",
        "",
        "Most frequent names classified as not a cognitive bias (sources):",
        "",
    ]
    lines.append(", ".join(f"{k} ({v})" for k, v in ev["orphans_not_a_bias_top"].items()) + ".")
    lines += [
        "",
        "These are theories (cognitive dissonance, bounded rationality, heuristic processing), motivational or",
        "affective states (fear of missing out, emotional contagion), information-environment structures (echo",
        "chambers), biases of machines rather than people (algorithmic bias), memory outcomes covered by existing",
        "leaves (false memory) and generic labels. None calls for a new family of human judgment biases;",
        "dissonance-driven effects are covered by selective exposure, effort justification and motivated reasoning.",
        "Fear of missing out and emotional contagion belong to the emotion side of the paper (states), not to the",
        "bias taxonomy.",
        "",
        "Candidates with at least two independent sources that were not added, with the reason (number of",
        "included sources naming them):",
        "",
    ]
    for r in ev["rejected_candidates"]:
        lines.append(f"- {r['canonical']} ({r['n_records']}): {r['reason']}")
    lines += [
        "",
        "## Leaves without round-2 support",
        "",
        "Kept under inclusion rule (b); listed so that their status can be reviewed:",
        "",
    ]
    for f in order:
        miss = fam[f]["leaves_without_support"]
        if miss:
            lines.append(f"- {SHORT[f]}: {', '.join(miss)}")
    lines.append("")
    return "\n".join(lines)
