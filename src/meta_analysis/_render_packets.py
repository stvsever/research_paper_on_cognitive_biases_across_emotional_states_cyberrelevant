"""Render evidence packets as compact extraction worksheets.

Not part of the sequential pipeline: this is the reading aid used during the
manual full-record extraction step between Stage 18.5 and Stage 18.6. Each
record is rendered as a fixed block carrying the bibliographic header, the
provisional construct assignments, the sample-size and design evidence, a
trimmed abstract, and the ranked result sentences with their statistics already
parsed, so the coder's attention goes to the judgments rather than to locating
and transcribing numbers.

Usage:
  python3 src/meta_analysis/_render_packets.py --start 0 --n 40
  python3 src/meta_analysis/_render_packets.py --n 40 --skip-coded --require-stats
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import textwrap
from pathlib import Path

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("ma_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)

_FAM_ABBR = {
    "attention_salience_and_signal_detection_biases": "att",
    "trust_source_credibility_and_truth_judgment_biases": "tru",
    "evidence_search_hypothesis_testing_and_belief_updating_biases": "evi",
    "memory_familiarity_and_source_monitoring_biases": "mem",
    "risk_probability_uncertainty_and_outcome_valuation_biases": "ris",
    "temporal_choice_default_action_and_commitment_biases": "tem",
    "social_influence_authority_affiliation_and_identity_biases": "soc",
    "self_assessment_attribution_and_metacognitive_biases": "slf",
    "interface_choice_architecture_automation_and_warning_response_biases": "int",
    "privacy_disclosure_and_self_presentation_biases": "pri",
    "affective_evaluation_and_mood_congruent_judgment_biases": "aff",
}

_STAT_FMT = None


def _fmt(stats: list[dict]) -> str:
    global _STAT_FMT
    if _STAT_FMT is None:
        spec = importlib.util.spec_from_file_location(
            "pk", Path(__file__).resolve().parent / "05_build_evidence_packets.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _STAT_FMT = mod.fmt_stats
    return _STAT_FMT(stats)


REJECTED = lib.DATA_DIR / "extraction_rejected.txt"


def rejected_ids() -> set[str]:
    """Record ids read during extraction and found to carry no codable contrast.

    Keeping them is what makes the full-record exclusion count in the PRISMA flow
    an audited number rather than a residual.
    """
    if not REJECTED.exists():
        return set()
    return {ln.split("#")[0].strip() for ln in REJECTED.read_text().splitlines()
            if ln.strip() and not ln.startswith("#")}


def coded_ids() -> set[str]:
    tsv = lib.DATA_DIR / "extractions_curated.tsv"
    if not tsv.exists():
        return set()
    with open(tsv) as fh:
        return {r["record_id"] for r in csv.DictReader(fh, delimiter="\t")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--abstract-chars", type=int, default=700)
    ap.add_argument("--max-stats", type=int, default=8)
    ap.add_argument("--width", type=int, default=190)
    ap.add_argument("--family", default="")
    ap.add_argument("--block", default="")
    ap.add_argument("--require-stats", action="store_true",
                    help="Only records with at least one parsed statistic")
    ap.add_argument("--require-fulltext", action="store_true")
    ap.add_argument("--skip-coded", action="store_true",
                    help="Skip record ids already present in extractions_curated.tsv")
    ap.add_argument("--min-codability", type=float, default=0.0)
    args = ap.parse_args()

    packets = [json.loads(l) for l in open(lib.OUT / "05_evidence_packets.jsonl")]
    if args.min_codability:
        packets = [p for p in packets if p.get("codability", 0) >= args.min_codability]
    if args.require_fulltext:
        packets = [p for p in packets if p["fulltext_available"]]
    if args.require_stats:
        packets = [p for p in packets if p["fulltext_stats"] or p["abstract_stats"]]
    if args.family:
        packets = [p for p in packets if args.family in p["top_bias_family"]]
    if args.block:
        packets = [p for p in packets if args.block in p["emotion_blocks"]]
    if args.skip_coded:
        done = coded_ids() | rejected_ids()
        packets = [p for p in packets if p["record_id"] not in done]

    sel = packets[args.start: args.start + args.n]
    print(f"### packets {args.start}-{args.start + len(sel) - 1} of {len(packets)} in the filtered pool\n")
    W = args.width
    for p in sel:
        fam = _FAM_ABBR.get(p["top_bias_family"], p["top_bias_family"][:3])
        flags = []
        if p["cyber_context"]:
            flags.append("CYBER")
        if p["core_paradigm"]:
            flags.append(f"core={p['core_paradigm']}")
        if p["fulltext_available"]:
            flags.append(f"FT={p['fulltext_chars']//1000}k")
        print(f"[{p['record_id']}] {p['first_author']} {p['year']} | "
              f"{str(p['venue'])[:44]} | cit={p['citations']} | "
              f"cod={p.get('codability', 0):.1f} | {' '.join(flags)}")
        print(f"  T: {str(p['title'])[:170]}")
        print(f"  fam~{fam} | blocks: {','.join(p['emotion_blocks'][:7])} | doi:{p['doi']}")
        meta = []
        if p["n_candidates"]:
            meta.append("N:" + ",".join(str(n) for n in p["n_candidates"][:6]))
        if p["design_markers"]:
            meta.append("design:" + "/".join(p["design_markers"]))
        if p["induction_markers"]:
            meta.append("induc:" + "/".join(p["induction_markers"][:4]))
        if meta:
            print("  " + " | ".join(meta))
        ab = " ".join(str(p["abstract"]).split())[: args.abstract_chars]
        print(textwrap.fill(f"  A: {ab}", W, subsequent_indent="     "))
        cands = (p["fulltext_stats"] + p["abstract_stats"])[: args.max_stats]
        for i, c in enumerate(cands, 1):
            line = f"  {i}. [{_fmt(c['stats'])}] {' '.join(c['sentence'].split())[:300]}"
            print(textwrap.fill(line, W, subsequent_indent="       "))
        print()


if __name__ == "__main__":
    main()
