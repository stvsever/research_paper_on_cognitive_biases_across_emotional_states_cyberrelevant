"""Stage 14 (bottom-up rounds): extraction batches for the agent extraction.

Every record that passed title-and-abstract screening (stage 08) and has an abstract (at least 150
characters after stage 07) goes into one batch file:

    outputs/extraction_batches/batch_001.jsonl, batch_002.jsonl, ...
    one JSON object per line: record_id, title, abstract, year, venue

Each record carries compact evidence only: its title and abstract (no full texts were retrieved in
this round). Batches are sized by input tokens, not by a fixed number of records: records are added
to a batch until the next one would take it past --max-tokens (default 60,000) estimated input
tokens. Tokens are estimated as characters of the JSON line divided by 3.5 (English scientific
prose runs at about 4 characters per token, so the estimate errs on the large side); the protocol
(EXTRACTION_PROTOCOL.md, about 4,000 tokens) comes on top for every agent.

Records are ordered by screening tier (1 to 4), then record id. Assignments are append-only: a
rerun keeps every record in its batch and puts records that passed screening since the last run
(a snowball round) into new batches, so agent outputs already produced stay valid.

Also writes
  extraction_batches/manifest.csv             batch, record_id, tier, search_round, abstract_chars,
                                              est_tokens, assessed_in_round2 (the record id has a
                                              round-2 extraction; ids are hashes of the DOI or OpenAlex
                                              id in both rounds)
  extraction_batches/manifest.json            counts and token statistics (read by stage 13)
  screened_in_without_abstract.csv            screened-in records with no abstract after the look-ups
                                              by DOI: reports not retrieved (R1)

Usage: python 14_extraction_batches.py --stage 24_taxonomy_review_round3 [--max-tokens 60000]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import OUT, ROUND_CFG, STAGES_DIR, now_iso, read_jsonl  # noqa: E402

MIN_ABS = 150
CHARS_PER_TOKEN = 3.5
PROTOCOL_TOKENS = 4000
BATCH_DIR = OUT / "extraction_batches"


def record_line(rid: str, r: pd.Series) -> str:
    year = r["year"]
    try:
        year = int(float(year)) if year else None
    except ValueError:
        year = None
    return json.dumps({"record_id": rid, "title": r["title"], "abstract": r["abstract"], "year": year,
                       "venue": r["venue"]}, ensure_ascii=False)


def est_tokens(line: str) -> int:
    return math.ceil(len(line) / CHARS_PER_TOKEN)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=60000, help="estimated input tokens per batch")
    args = ap.parse_args()
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    scr = pd.read_csv(OUT / "screening_log.csv.gz", dtype=str, keep_default_na=False)
    rec = pd.read_csv(OUT / "records.csv.gz", dtype=str, keep_default_na=False).set_index("record_id")
    passed = scr[scr.decision == "include"].copy()
    passed["tier"] = passed["tier"].astype(int)
    has_abs = passed.record_id.map(lambda r: len(rec.at[r, "abstract"]) >= MIN_ABS)
    with_abs = passed[has_abs].sort_values(["tier", "record_id"])
    without = passed[~has_abs]

    man_path = BATCH_DIR / "manifest.csv"
    existing: dict[str, str] = {}
    if man_path.exists():
        for r in csv.DictReader(open(man_path)):
            existing[r["record_id"]] = r["batch"]
    stale = sorted(set(existing) - set(with_abs.record_id))
    new_ids = [r for r in with_abs.record_id if r not in existing]
    n_old = len(set(existing.values()))

    lines = {rid: record_line(rid, rec.loc[rid]) for rid in list(existing) + new_ids if rid in rec.index}
    toks = {rid: est_tokens(line) for rid, line in lines.items()}
    rows = [(b, rid) for rid, b in existing.items()]
    b, used = n_old + 1, 0
    for rid in new_ids:
        if used and used + toks[rid] > args.max_tokens:
            b, used = b + 1, 0
        rows.append((f"batch_{b:03d}", rid))
        used += toks[rid]

    tiers = dict(zip(with_abs.record_id, with_abs.tier))
    prev = ROUND_CFG.get("reuse_from")
    prev_ext = STAGES_DIR / prev / "outputs" / "extraction.jsonl" if prev else None
    assessed_prev = {r["record_id"] for r in read_jsonl(prev_ext) if r.get("status") == "ok"} if prev_ext else set()

    def first_round(rid: str) -> str:
        rounds = str(rec.at[rid, "search_rounds"]) if "search_rounds" in rec.columns else "A"
        return sorted([x.strip() for x in rounds.split(";") if x.strip()] or ["A"])[0]

    by_batch: dict[str, list[str]] = {}
    for bb, rid in rows:
        by_batch.setdefault(bb, []).append(rid)
    written = 0
    for bb, rids in sorted(by_batch.items()):
        path = BATCH_DIR / f"{bb}.jsonl"
        if path.exists() and all(existing.get(r) == bb for r in rids):
            continue            # unchanged batch of an earlier run
        with open(path, "w", encoding="utf-8") as fh:
            for rid in rids:
                fh.write(lines[rid] + "\n")
        written += 1
    with open(man_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["batch", "record_id", "tier", "search_round", "abstract_chars", "est_tokens", "assessed_in_round2"])
        for bb, rid in sorted(rows):
            w.writerow([bb, rid, tiers.get(rid, ""), first_round(rid), len(rec.at[rid, "abstract"]), toks.get(rid, ""),
                        rid in assessed_prev])
    without.assign(doi=without.record_id.map(lambda r: rec.at[r, "doi"]),
                   databases=without.record_id.map(lambda r: rec.at[r, "databases"]))[
        ["record_id", "doi", "openalex_id", "title", "tier", "databases"]].to_csv(
        OUT / "screened_in_without_abstract.csv", index=False)
    per_batch = np.array([sum(toks[r] for r in rids) for rids in by_batch.values()])
    n_rec = np.array([len(rids) for rids in by_batch.values()])
    summary = {
        "generated": now_iso(), "sizing": f"estimated input tokens per batch at most {args.max_tokens:,} "
                                          f"(characters of the JSON line / {CHARS_PER_TOKEN}; one record per batch "
                                          "when a single record is larger)",
        "max_tokens": args.max_tokens, "n_batches": len(by_batch), "records_in_batches": len(rows),
        "records_added_this_run": len(new_ids), "batch_files_written_this_run": written,
        "screened_in_without_abstract": int(len(without)),
        "est_tokens_per_batch": {"median": int(np.median(per_batch)), "min": int(per_batch.min()),
                                 "max": int(per_batch.max())},
        "records_per_batch": {"median": int(np.median(n_rec)), "min": int(n_rec.min()), "max": int(n_rec.max())},
        "est_input_tokens_records_total": int(per_batch.sum()),
        "est_input_tokens_with_protocol": int(per_batch.sum() + PROTOCOL_TOKENS * len(by_batch)),
        "records_in_batches_by_tier": {str(k): int(v) for k, v in with_abs.tier.value_counts().sort_index().items()},
        "records_in_batches_assessed_in_round2": sum(rid in assessed_prev for _, rid in rows),
        "stale_assignments_no_longer_screened_in": stale,
        "fields": ["record_id", "title", "abstract", "year", "venue"],
        "abstract_chars": {"median": int(with_abs.record_id.map(lambda r: len(rec.at[r, "abstract"])).median()),
                           "max": int(with_abs.record_id.map(lambda r: len(rec.at[r, "abstract"])).max())},
    }
    (BATCH_DIR / "manifest.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
