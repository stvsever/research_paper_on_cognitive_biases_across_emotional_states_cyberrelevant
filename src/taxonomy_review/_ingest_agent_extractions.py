"""Ingest the agent extractions of a bottom-up round (EXTRACTION_PROTOCOL.md).

Reads every outputs/extraction_agent_outputs/batch_XXX.out.jsonl written by the agents, validates each
line against the protocol schema, verifies every construct span and every definition span against
the record's title and abstract with the check of stage 09 (verify.py: the span, or failing that the
name, must occur after normalisation), and writes

  extraction.jsonl       one line per assessed record, in the shape of round 2 that 10_consolidate.py
                         reads (record_id, status, human_judgment, context, constructs[name, span, kind,
                         definition, function, role, verified, verified_by]) plus the round-3 fields
                         (batch, protocol, assessor, source_type, context_round2, note; per construct
                         gloss, definition_span, definition_span_verified)
  eligibility_log.csv    one row per record that passed screening:
                           R1 abstract not retrievable (title-only record)            stage retrieval
                           E1 not assessed (no valid agent output line)
                           E2 no human judgment or decision study
                           E3 outside the review context (not cyber-relevant under the broad definition)
                           E5 not an empirical study or review
                           E4 no named bias construct verified in the title or abstract
                         applied in the order E2, E3, E5, E4 (first failing rule is the reason)
  ingest_report.json     per batch: lines, invalid lines with the error, missing and duplicate records,
                         verified and unverified spans; the batches that need a rerun

A later line for the same record (a rerun of a batch, appended or in a newer file) replaces an
earlier one. Usage:
  python _ingest_agent_extractions.py --stage 24_taxonomy_review_round3 [--agent-dir DIR]
         [--out-dir DIR] [--assessor "claude-haiku agent"]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import OUT, norm_text, now_iso  # noqa: E402
from verify import span_in_text, verify  # noqa: E402

PROTOCOL = "R3-v1"
CONTEXT_CODES = ["security", "privacy", "fraud_scam", "misinformation", "influence_operations", "online_persuasion",
                 "human_automation", "other_digital", "not_cyber_relevant"]
# Round-2 context codes, so that stages 10 and 12 can group round-3 records as before.
CONTEXT_ROUND2 = {"security": "security", "privacy": "privacy", "fraud_scam": "fraud_scam",
                  "misinformation": "misinformation", "influence_operations": "misinformation",
                  "online_persuasion": "other_online", "human_automation": "human_automation",
                  "other_digital": "other_online", "not_cyber_relevant": "offline"}
SOURCE_TYPES = ["empirical", "review", "other"]
KINDS = ["bias", "heuristic", "effect", "fallacy", "illusion", "influence_principle", "other"]
LINE_KEYS = {"record_id", "human_judgment", "context", "source_type", "constructs", "note"}
CONSTRUCT_KEYS = {"name", "span", "kind", "definition_span", "gloss", "role"}
MIN_ABS = 150
RERUN_UNVERIFIED_SHARE = 0.10


_DASHES = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")


def _dash(t: str) -> str:
    return _DASHES.sub("-", t or "")


def _bool(v) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    return None


def validate(obj) -> tuple[dict | None, str, list[str]]:
    """Return (clean line or None, error, warnings)."""
    warn: list[str] = []
    if not isinstance(obj, dict):
        return None, "not a JSON object", warn
    missing = LINE_KEYS - set(obj) - {"note"}
    if missing:
        return None, f"missing keys {sorted(missing)}", warn
    extra = set(obj) - LINE_KEYS
    if extra:
        warn.append(f"extra keys {sorted(extra)}")
    hj = _bool(obj["human_judgment"])
    if hj is None:
        return None, "human_judgment is not true or false", warn
    if obj["context"] not in CONTEXT_CODES:
        return None, f"unknown context {obj['context']!r}", warn
    if obj["source_type"] not in SOURCE_TYPES:
        return None, f"unknown source_type {obj['source_type']!r}", warn
    cons = obj["constructs"]
    if not isinstance(cons, list):
        return None, "constructs is not a list", warn
    clean = []
    for c in cons:
        if not isinstance(c, dict) or not str(c.get("name") or "").strip():
            warn.append("construct without a name dropped")
            continue
        if set(c) - CONSTRUCT_KEYS:
            warn.append(f"extra construct keys {sorted(set(c) - CONSTRUCT_KEYS)}")
        kind = c.get("kind") if c.get("kind") in KINDS else "other"
        if c.get("kind") not in KINDS:
            warn.append(f"unknown kind {c.get('kind')!r} set to other")
        clean.append({"name": str(c["name"]), "span": str(c.get("span") or ""), "kind": kind,
                      "definition_span": str(c.get("definition_span") or ""), "gloss": str(c.get("gloss") or ""),
                      "role": "studied" if c.get("role") == "studied" else "mentioned"})
    return {"record_id": str(obj["record_id"]), "human_judgment": hj, "context": obj["context"],
            "source_type": obj["source_type"], "constructs": clean, "note": str(obj.get("note") or "")[:300]}, "", warn


SPECIFIC_CONSTRUCT_MAX_TIER = 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-dir", default=str(OUT / "extraction_agent_outputs"))
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--assessor", default="claude-haiku agent")
    ap.add_argument("--max-tier", type=int, default=SPECIFIC_CONSTRUCT_MAX_TIER,
                    help="screening tiers assessed (1: multi-word named construct; 2: '<word> bias/heuristic/"
                         "effect' term; 3: single-word, trait or state terms only; 4: generic terms only)")
    args = ap.parse_args()
    agent_dir, out_dir = Path(args.agent_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(OUT / "extraction_batches" / "manifest.csv", dtype=str, keep_default_na=False)
    batch_of = dict(zip(man.record_id, man.batch))
    expected = man.groupby("batch").record_id.apply(list).to_dict()
    rec = pd.read_csv(OUT / "records.csv.gz", dtype=str, keep_default_na=False).set_index("record_id")
    scr = pd.read_csv(OUT / "screening_log.csv.gz", dtype=str, keep_default_na=False)
    passed = scr[scr.decision == "include"]
    # Specific-construct rule (S8): a record is assessed only when its title or abstract names a
    # specific construct (screening tier 1 or 2); records naming only single-word, trait, state or
    # generic bias terms are excluded at screening.
    tier_of = dict(zip(passed.record_id, pd.to_numeric(passed.tier, errors="coerce").fillna(9).astype(int)))
    in_scope = {rid for rid, t in tier_of.items() if t <= args.max_tier}
    man = man[man.record_id.isin(in_scope)]
    batch_of = dict(zip(man.record_id, man.batch))
    expected = man.groupby("batch").record_id.apply(list).to_dict()

    files = sorted(agent_dir.glob("batch_*.out.jsonl"), key=lambda p: (p.stat().st_mtime, p.name))
    report: dict[str, dict] = {}
    lines: dict[str, dict] = {}
    for path in files:
        b = re.sub(r"\.out\.jsonl$", "", path.name)
        r = report.setdefault(b, {"file": path.name, "expected": len(expected.get(b, [])), "lines": 0, "valid": 0,
                                  "invalid": [], "warnings": Counter(), "unknown_record_ids": [],
                                  "other_batch_record_ids": [], "duplicate_records": 0})
        seen_here: set[str] = set()
        with open(path, encoding="utf-8") as fh:
            for i, raw in enumerate(fh, start=1):
                if not raw.strip():
                    continue
                r["lines"] += 1
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError as exc:
                    r["invalid"].append({"line": i, "error": f"invalid JSON: {exc.msg}"})
                    continue
                clean, err, warn = validate(obj)
                for w in warn:
                    r["warnings"][w] += 1
                if clean is None:
                    r["invalid"].append({"line": i, "record_id": (obj or {}).get("record_id") if isinstance(obj, dict) else None,
                                         "error": err})
                    continue
                rid = clean["record_id"]
                if rid in tier_of and rid not in in_scope:
                    continue
                if rid not in rec.index:
                    r["unknown_record_ids"].append(rid)
                    continue
                if batch_of.get(rid) != b:
                    r["other_batch_record_ids"].append(rid)
                if rid in seen_here:
                    r["duplicate_records"] += 1
                seen_here.add(rid)
                r["valid"] += 1
                lines[rid] = {**clean, "batch": b}

    at = now_iso()
    ext_rows = []
    stats: dict[str, Counter] = {}
    for rid, ln in lines.items():
        row = rec.loc[rid]
        # Unicode dashes become hyphens in the text and in every span before the check (common.norm_text
        # folds to ASCII first, which would otherwise drop an en dash that an agent copied as a hyphen).
        text_norm = norm_text(_dash(f"{row['title']} {row['abstract']}"))
        mapped = [{"name": _dash(c["name"]), "span": _dash(c["span"]), "kind": c["kind"], "definition": c["gloss"],
                   "function": "other", "role": c["role"]} for c in ln["constructs"]]
        verified = verify(mapped, text_norm)
        for v, c in zip(verified, ln["constructs"]):
            v["name"] = c["name"].strip().lower()
            v["span"] = c["span"].strip()
            v["gloss"] = c["gloss"][:300]
            v["definition_span"] = c["definition_span"]
            v["definition_span_verified"] = bool(c["definition_span"]) and span_in_text(_dash(c["definition_span"]),
                                                                                         text_norm)
        st = stats.setdefault(ln["batch"], Counter())
        st["constructs"] += len(verified)
        st["verified_by_span"] += sum(v["verified_by"] == "span" for v in verified)
        st["verified_by_name"] += sum(v["verified_by"] == "name" for v in verified)
        st["unverified"] += sum(not v["verified"] for v in verified)
        st["definition_spans_given"] += sum(bool(v["definition_span"]) for v in verified)
        st["definition_spans_verified"] += sum(v["definition_span_verified"] for v in verified)
        ext_rows.append({"record_id": rid, "status": "ok", "at": at, "assessor": args.assessor, "protocol": PROTOCOL,
                         "batch": ln["batch"], "human_judgment": ln["human_judgment"], "context": ln["context"],
                         "context_round2": CONTEXT_ROUND2[ln["context"]], "source_type": ln["source_type"],
                         "note": ln["note"], "constructs": verified})
    with open(out_dir / "extraction.jsonl", "w", encoding="utf-8") as fh:
        for row in sorted(ext_rows, key=lambda x: (x["batch"], x["record_id"])):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_id = {r["record_id"]: r for r in ext_rows}
    elig = []
    for p in passed.itertuples(index=False):
        rid = p.record_id
        if rid not in in_scope:
            elig.append({"record_id": rid, "stage": "screening", "decision": "exclude",
                         "reason": "S8 no specific named construct (single-word, trait, state or generic terms only)",
                         "batch": ""})
            continue
        has_abs = len(rec.at[rid, "abstract"]) >= MIN_ABS
        if not has_abs:
            elig.append({"record_id": rid, "stage": "retrieval", "decision": "not_retrieved",
                         "reason": "R1 abstract not retrievable (title-only record)", "batch": ""})
            continue
        e = by_id.get(rid)
        if e is None:
            elig.append({"record_id": rid, "stage": "eligibility", "decision": "exclude",
                         "reason": "E1 not assessed (no valid agent output line)", "batch": batch_of.get(rid, "")})
            continue
        cons = [c for c in e["constructs"] if c["verified"]]
        if not e["human_judgment"]:
            reason = "E2 no human judgment or decision study"
        elif e["context"] == "not_cyber_relevant":
            reason = "E3 outside the review context (not cyber-relevant under the broad definition)"
        elif e["source_type"] not in ("empirical", "review"):
            reason = "E5 not an empirical study or review"
        elif not cons:
            reason = "E4 no named bias construct verified in the title or abstract"
        else:
            reason = ""
        elig.append({"record_id": rid, "stage": "eligibility", "decision": "include" if not reason else "exclude",
                     "reason": reason, "n_constructs": len(cons), "context": e["context"],
                     "source_type": e["source_type"], "batch": e["batch"]})
    el = pd.DataFrame(elig, columns=["record_id", "stage", "decision", "reason", "n_constructs", "context",
                                     "source_type", "batch"])
    el.to_csv(out_dir / "eligibility_log.csv", index=False)

    rerun = []
    for b, recs in sorted(expected.items()):
        r = report.get(b)
        got = {rid for rid, ln in lines.items() if ln["batch"] == b}
        missing = sorted(set(recs) - got)
        if r is None:
            if recs:
                report[b] = {"file": None, "expected": len(recs), "missing_records": len(missing)}
            continue
        r["missing_records"] = missing
        st = stats.get(b, Counter())
        r.update({k: int(v) for k, v in st.items()})
        r["warnings"] = dict(r["warnings"])
        share = st["unverified"] / st["constructs"] if st["constructs"] else 0.0
        if missing or r["invalid"] or share > RERUN_UNVERIFIED_SHARE:
            rerun.append({"batch": b, "missing": len(missing), "invalid": len(r["invalid"]),
                          "unverified_share": round(share, 3)})
    for r in report.values():
        if isinstance(r.get("warnings"), Counter):
            r["warnings"] = dict(r["warnings"])
    not_started = sorted(b for b in expected if report.get(b, {}).get("file") is None)
    summary = {
        "generated": at, "protocol": PROTOCOL, "agent_dir": str(agent_dir),
        "batch_files_read": len(files), "batches_expected": len(expected), "batches_without_output": not_started,
        "records_with_valid_output": len(lines),
        "constructs_returned": sum(len(r["constructs"]) for r in ext_rows),
        "constructs_verified": sum(c["verified"] for r in ext_rows for c in r["constructs"]),
        "eligibility": el.groupby(["stage", "decision", "reason"]).size().rename("n").reset_index().to_dict("records"),
        "batches_needing_rerun": rerun,
        "batches": report,
    }
    (out_dir / "ingest_report.json").write_text(json.dumps(summary, indent=1, default=list))
    print(json.dumps({k: v for k, v in summary.items() if k != "batches"}, indent=1, default=list))


if __name__ == "__main__":
    main()
