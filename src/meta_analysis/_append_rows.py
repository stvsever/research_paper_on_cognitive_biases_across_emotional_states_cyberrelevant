"""Append curated extraction rows to data/extractions_curated.tsv.

Not part of the sequential pipeline: this is the writer used during the manual
full-record extraction step. It reads pipe-delimited rows on stdin, expands the
three-letter bias-family abbreviations, validates every controlled field against
the coding schema before anything is written, and refuses rows whose record and
contrast are already coded.

Field order (21 fields, '|' separated, no header):

  record_id|doi|first_author|year|n_total|n1|n2|design|induction|emotion_block|
  emotion_construct|comparison|bias_family|bias_construct|outcome_direction|
  es_type|es_value|es_aux|sign_note|cyber_context|quality

Usage:
  python3 src/meta_analysis/_append_rows.py <<'EOF'
  R0AB12CD34|10.1037/xge0000123|Lerner|2004|120|60|60|between|film|anger|induced anger|neutral film|ris|risk estimates|1|f|8.44|118||no|high
  EOF
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

COLS = ("record_id doi first_author year n_total n1 n2 design induction emotion_block "
        "emotion_construct comparison bias_family bias_construct outcome_direction es_type "
        "es_value es_aux sign_note cyber_context quality").split()

TSV = Path(__file__).resolve().parent / "data" / "extractions_curated.tsv"
LEX = Path(__file__).resolve().parent / "lexicons" / "emotion_constructs.json"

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
DESIGNS = {"between", "within", "correlational", "quasi"}
ES_TYPES = {"d", "g", "r", "eta2p", "f", "t_ind", "t_paired", "or", "beta", "smd_means"}
INDUCTIONS = {"film", "imagery", "recall", "music", "vignette", "task", "stress_protocol",
              "social", "feedback", "natural", "measured", "scenario", "mixed"}
QUALITY = {"high", "moderate", "low"}


def _blocks() -> set[str]:
    import json
    return set(json.loads(LEX.read_text())["blocks"].keys())


def parse(lines: list[str]) -> list[dict]:
    blocks = _blocks()
    rows, problems = [], []
    for ln, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != len(COLS):
            problems.append(f"line {ln}: {len(parts)} fields, expected {len(COLS)}")
            continue
        r = dict(zip(COLS, parts))
        r["bias_family"] = FAM.get(r["bias_family"], r["bias_family"])
        if r["bias_family"] not in FAM.values():
            problems.append(f"line {ln}: bad bias_family {r['bias_family']}")
        if r["emotion_block"] not in blocks:
            problems.append(f"line {ln}: bad emotion_block {r['emotion_block']}")
        if r["design"] not in DESIGNS:
            problems.append(f"line {ln}: bad design {r['design']}")
        if r["induction"] not in INDUCTIONS:
            problems.append(f"line {ln}: bad induction {r['induction']}")
        if r["es_type"] not in ES_TYPES:
            problems.append(f"line {ln}: bad es_type {r['es_type']}")
        if r["quality"] not in QUALITY:
            problems.append(f"line {ln}: bad quality {r['quality']}")
        if r["outcome_direction"] not in {"1", "-1", "+1"}:
            problems.append(f"line {ln}: bad outcome_direction {r['outcome_direction']}")
        r["outcome_direction"] = "1" if r["outcome_direction"] in {"1", "+1"} else "-1"
        if r["cyber_context"] not in {"yes", "no"}:
            problems.append(f"line {ln}: bad cyber_context {r['cyber_context']}")
        for num in ("year", "n_total", "es_value"):
            try:
                float(r[num])
            except ValueError:
                problems.append(f"line {ln}: {num} not numeric ({r[num]!r})")
        if r["es_type"] == "f" and not r["es_aux"]:
            problems.append(f"line {ln}: F reported without df2 in es_aux")
        rows.append(r)
    if problems:
        raise SystemExit("REJECTED:\n  " + "\n  ".join(problems))
    return rows


def main() -> None:
    if not TSV.exists():
        TSV.parent.mkdir(parents=True, exist_ok=True)
        TSV.write_text("\t".join(COLS) + "\n")
    with open(TSV) as fh:
        existing = list(csv.DictReader(fh, delimiter="\t"))
    seen = {(r["record_id"], r["emotion_block"], r["bias_family"], r["es_value"]) for r in existing}

    rows = parse(sys.stdin.read().splitlines())
    fresh, dupes = [], 0
    for r in rows:
        key = (r["record_id"], r["emotion_block"], r["bias_family"], r["es_value"])
        if key in seen:
            dupes += 1
            continue
        seen.add(key)
        fresh.append(r)

    with open(TSV, "a") as fh:
        for r in fresh:
            fh.write("\t".join(r[c] for c in COLS) + "\n")
    n_studies = len({(r["doi"] or r["record_id"]) for r in existing + fresh})
    print(f"appended {len(fresh)} rows ({dupes} duplicates skipped) | "
          f"table now {len(existing) + len(fresh)} rows, {n_studies} studies")


if __name__ == "__main__":
    main()
