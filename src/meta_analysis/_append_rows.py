"""Append curated extraction rows to data/extractions_curated.tsv.

Not part of the sequential pipeline: a small writer used during the manual
full-record extraction step so that coded rows are appended with a fixed column
order and validated field names.
"""

from __future__ import annotations

import sys
from pathlib import Path

COLS = ("record_id doi first_author year n_total n1 n2 design induction emotion_block "
        "emotion_construct comparison bias_family bias_construct outcome_direction es_type "
        "es_value es_aux sign_note cyber_context quality").split()

TSV = Path(__file__).resolve().parent / "data" / "extractions_curated.tsv"

FAM = {
    "att": "attention_salience_and_signal_detection_biases",
    "tru": "trust_source_credibility_and_truth_judgment_biases",
    "evi": "evidence_search_hypothesis_testing_and_belief_updating_biases",
    "mem": "memory_familiarity_and_source_monitoring_biases",
    "ris": "risk_probability_uncertainty_and_outcome_valuation_biases",
    "tem": "temporal_choice_default_action_and_commitment_biases",
    "soc": "social_influence_authority_affiliation_and_identity_biases",
    "slf": "self_assessment_attribution_and_metacognitive_biases",
    "int": "interface_choice_architecture_automation_and_warning_response_biases",
    "pri": "privacy_disclosure_and_self_presentation_biases",
    "aff": "affective_evaluation_and_mood_congruent_judgment_biases",
}


def add(rows: list[dict]) -> int:
    if not TSV.exists():
        TSV.parent.mkdir(parents=True, exist_ok=True)
        TSV.write_text("\t".join(COLS) + "\n")
    existing = TSV.read_text().rstrip("\n").split("\n")
    out = []
    for r in rows:
        r = dict(r)
        r["bias_family"] = FAM.get(r["bias_family"], r["bias_family"])
        r.setdefault("es_aux", "")
        r.setdefault("sign_note", "")
        r.setdefault("cyber_context", "no")
        r.setdefault("comparison", "neutral")
        r.setdefault("n1", "")
        r.setdefault("n2", "")
        missing = [c for c in COLS if c not in r]
        if missing:
            raise SystemExit(f"row {r.get('record_id')} missing {missing}")
        out.append("\t".join(str(r[c]) for c in COLS))
    TSV.write_text("\n".join(existing + out) + "\n")
    return len(existing) - 1 + len(out)
