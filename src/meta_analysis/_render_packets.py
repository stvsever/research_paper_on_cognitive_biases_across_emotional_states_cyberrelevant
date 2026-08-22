"""Render evidence packets as compact extraction worksheets.

Not part of the sequential pipeline: this is the reading aid used during the
manual full-record extraction step between Stage 18.4 and Stage 18.5.

Usage: python3 src/meta_analysis/_render_packets.py --start 0 --n 25 [--only-stats]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import textwrap
from pathlib import Path

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("ma_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--only-stats", action="store_true")
    ap.add_argument("--abstract-chars", type=int, default=1250)
    ap.add_argument("--max-stats", type=int, default=9)
    ap.add_argument("--family", default="")
    ap.add_argument("--block", default="", help="Restrict to packets tagged with this emotion block")
    args = ap.parse_args()

    packets = [json.loads(l) for l in open(lib.OUT / "04_evidence_packets.jsonl")]
    if args.only_stats:
        packets = [p for p in packets if p["abstract_stats"] or p["fulltext_stats"]]
    if args.family:
        packets = [p for p in packets if args.family in p["top_bias_family"]]
    if args.block:
        packets = [p for p in packets if args.block in p["emotion_blocks"]]
    sel = packets[args.start: args.start + args.n]
    print(f"### packets {args.start}-{args.start + len(sel) - 1} of {len(packets)}\n")
    for p in sel:
        print(f"[{p['record_id']}] {p['first_author']} ({p['year']}) | {p['venue'][:52]} | cит={p['citations']}")
        print(f"  TITLE: {p['title'][:190]}")
        print(f"  FAM~{p['top_bias_family'][:44]} | BLOCKS: {','.join(p['emotion_blocks'][:6])}"
              f"{' | CYBER' if p['cyber_context'] else ''} | doi:{p['doi']}")
        ab = " ".join(p["abstract"].split())[: args.abstract_chars]
        print(textwrap.fill(f"  ABS: {ab}", 175, subsequent_indent="       "))
        hints = set()
        blob = " ".join([p["abstract"]] + p.get("fulltext_samples", []) + p["abstract_stats"])
        for m in re.finditer(r"\b[Nn]\s*=\s*([0-9][0-9,\s]{1,6})", blob):
            hints.add(m.group(1).replace(",", "").replace(" ", ""))
        for m in re.finditer(r"\b([0-9]{2,5})\s+(participants|adults|students|respondents|patients|dyads|volunteers|smokers|women|men)\b", blob):
            hints.add(m.group(1))
        if hints:
            print("  N-hints: " + ", ".join(sorted(hints, key=lambda x: -int(x))[:8]))
        stats = (p["abstract_stats"] + p["fulltext_stats"])[: args.max_stats]
        for s in stats:
            print(textwrap.fill(f"  >> {' '.join(s.split())[:330]}", 175, subsequent_indent="       "))
        print()


if __name__ == "__main__":
    main()
