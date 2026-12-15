"""Build the extraction batches for the round-2 extraction agents.

Not part of the sequential pipeline: this runs after Stage 18.5 and prepares the
agent extraction step (EXTRACTION_PROTOCOL.md). For every record with a cached
full text it

  1. applies the deterministic full-text eligibility prefilter of
     _extraction_packets.py (drops a report only when its body cannot contain an
     eligible contrast: no affective state next to an induction or state measure,
     no comparison with a reported statistic, or no bias or judgment outcome term),
     logs the decision and its signals per record, and checks that no record coded
     in round 1 is dropped;
  2. writes an extraction packet per kept record (title and abstract, the method
     passages, and every passage of the body that carries a statistic, each
     labelled with its page, section or passage number) under outputs/_packets/extraction/
     (git-ignored: the packets quote the reports verbatim);
  3. orders the kept records by the Stage 18.5 codability score and fills batches up
     to about --batch-tokens packet tokens (characters / 3.5), so that every batch
     costs an agent about the same.

With --supplement TAG (used by _supplementary_leaf_harvest.py) the existing batches
are kept: only records with a full text that are in no batch yet are processed,
and they go to batch_sTAG_XXX.jsonl with their own log and manifest.

Outputs (outputs/extraction_batches/)
-------------------------------------
batch_XXX.jsonl                    one line per record: record_id, doi, citation, title,
                                   fulltext_path (the cached body, for audit only),
                                   packet_path (the extraction packet the agent reads),
                                   first_author, year, codability, band, prior_status,
                                   packet_tokens
prefilter_log.csv                  every record with full text: kept or dropped, reasons,
                                   signal counts, packet tokens, batch
records.csv                        the batched records (no local paths)
manifest.json                      counts, tokens per batch (median, maximum, total),
                                   estimated input tokens, round-1 validation
round1_extractions_curated.tsv     frozen copy of the round-1 table (first run only)
round1_extraction_rejected.txt     frozen copy of the round-1 rejection log (first run only)
legacy_effects_fulltext.tsv        the round-1 effects, whether their report has a cached
                                   full text, passes the prefilter, and which batch holds it

Usage:  python3 src/meta_analysis/_build_extraction_batches.py [--batch-tokens 60000] [--supplement TAG]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import statistics
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
_spec = importlib.util.spec_from_file_location("ma_lib", _HERE / "_lib.py")
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)
import _extraction_packets as xp  # noqa: E402

BATCH_DIR = lib.OUT / "extraction_batches"
CACHE = lib.OUT / "_fulltext_cache"
PACKETS = lib.OUT / "_packets" / "extraction"  # git-ignored with _packets/
PROTOCOL = _HERE / "EXTRACTION_PROTOCOL.md"
KNOWN_WRONG = {"RE6EBB6054": "Robinson 2015", "R982F7F673": "Schmidt 2014", "RBB6327D1F": "Englich 2009"}


def band(c: float) -> str:
    if c >= 12:
        return "A (>=12)"
    if c >= 9:
        return "B (9-12)"
    if c >= 6:
        return "C (6-9)"
    return "D (<6)"


def citation(p: dict) -> str:
    yr = p.get("year") or "n.d."
    venue = str(p.get("venue") or "").strip()
    title = " ".join(str(p.get("title") or "").split()).rstrip(".")
    return f"{p.get('first_author') or 'Unknown'} ({yr}). {title}." + (f" {venue}." if venue else "")


def process(p: dict) -> dict:
    """Prefilter one record and, if kept, write its extraction packet (worker process)."""
    rid = p["record_id"]
    text = Path(p["fulltext_path"]).read_text(errors="replace")
    keep, reasons, sig = xp.prefilter(text)
    out = {"record_id": rid, "kept": keep, "reasons": ";".join(reasons), **sig, "packet_tokens": 0,
           "packet_path": ""}
    if keep:
        header = (f"RECORD {rid} | {citation(p)} | doi:{p.get('doi') or ''}\n"
                  f"TITLE: {' '.join(str(p.get('title') or '').split())}")
        pk = xp.build_packet(text, header, p.get("abstract") or "")
        path = PACKETS / f"{rid}.txt"
        path.write_text(pk)
        out.update(packet_tokens=xp.tokens(pk), packet_path=str(path.resolve()))
    return out


def round1_tables() -> tuple[pd.DataFrame, set[str]]:
    """The round-1 table and rejection log, frozen on the first run so that a later
    ingest that rewrites data/ does not change what counts as round 1."""
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    frozen_t = BATCH_DIR / "round1_extractions_curated.tsv"
    frozen_r = BATCH_DIR / "round1_extraction_rejected.txt"
    cur_t = lib.DATA_DIR / "extractions_curated.tsv"
    cur_r = lib.DATA_DIR / "extraction_rejected.txt"
    if not frozen_t.exists() and cur_t.exists():
        if "contrast_id" in cur_t.read_text().split("\n", 1)[0]:
            raise SystemExit("data/extractions_curated.tsv is already a round-2 table and no frozen round-1 "
                             "copy exists; restore the round-1 table first")
        shutil.copy2(cur_t, frozen_t)
        if cur_r.exists():
            shutil.copy2(cur_r, frozen_r)
    t = pd.read_csv(frozen_t, sep="\t", dtype=str, keep_default_na=False) if frozen_t.exists() else pd.DataFrame()
    rej = set()
    if frozen_r.exists():
        rej = {ln.split("#")[0].strip() for ln in frozen_r.read_text().splitlines()
               if ln.strip() and not ln.startswith("#")}
    return t, rej


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-tokens", type=int, default=60000, help="target packet tokens per batch")
    ap.add_argument("--supplement", default="", help="keep existing batches; batch only records in none")
    args = ap.parse_args()
    sup = args.supplement.strip()
    sfx = f"_s{sup}" if sup else ""

    packets = [json.loads(ln) for ln in open(lib.OUT / "05_evidence_packets.jsonl")]
    packets.sort(key=lambda p: -float(p.get("codability") or 0))
    r1, r1_rej = round1_tables()
    r1_ids = set(r1["record_id"]) if len(r1) else set()

    with_ft = [p for p in packets if p.get("fulltext_available") and p.get("fulltext_path")]
    if sup:
        done = set()
        for f in BATCH_DIR.glob("prefilter_log*.csv"):
            done |= set(pd.read_csv(f)["record_id"])
        with_ft = [p for p in with_ft if p["record_id"] not in done]
        PACKETS.mkdir(parents=True, exist_ok=True)
    else:
        if PACKETS.exists():
            shutil.rmtree(PACKETS)
        PACKETS.mkdir(parents=True)
        for old in BATCH_DIR.glob("batch_*.jsonl"):
            old.unlink()
    workers = max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(process, with_ft, chunksize=16))
    res = {r["record_id"]: r for r in results}

    # Token-sized batches in codability order.
    batches: list[list[dict]] = []
    cur, cur_tok = [], 0
    for p in with_ft:
        r = res[p["record_id"]]
        if not r["kept"]:
            continue
        rec = {
            "record_id": p["record_id"],
            "doi": p.get("doi") or "",
            "citation": citation(p),
            "title": " ".join(str(p.get("title") or "").split()),
            "fulltext_path": str(Path(p["fulltext_path"]).resolve()),
            "packet_path": r["packet_path"],
            "first_author": p.get("first_author") or "",
            "year": p.get("year"),
            "codability": round(float(p.get("codability") or 0), 3),
            "band": band(float(p.get("codability") or 0)),
            "prior_status": ("round1_coded" if p["record_id"] in r1_ids
                             else "round1_rejected" if p["record_id"] in r1_rej else "new"),
            "packet_tokens": r["packet_tokens"],
        }
        if cur and cur_tok + rec["packet_tokens"] > args.batch_tokens:
            batches.append(cur)
            cur, cur_tok = [], 0
        cur.append(rec)
        cur_tok += rec["packet_tokens"]
    if cur:
        batches.append(cur)
    recs = []
    for k, b in enumerate(batches, 1):
        name = f"batch{sfx}_{k:03d}"
        with open(BATCH_DIR / f"{name}.jsonl", "w") as fh:
            for rec in b:
                fh.write(json.dumps(rec) + "\n")
                recs.append({**rec, "batch": name})
    rec_df = pd.DataFrame(recs, columns=["record_id", "doi", "citation", "title", "fulltext_path", "packet_path",
                                         "first_author", "year", "codability", "band", "prior_status",
                                         "packet_tokens", "batch"])
    rec_df.drop(columns=["fulltext_path", "packet_path"]).to_csv(BATCH_DIR / f"records{sfx}.csv", index=False)
    batch_of = dict(zip(rec_df["record_id"], rec_df["batch"]))

    log = pd.DataFrame(results, columns=["record_id", "kept", "reasons", "n_affect_cues", "n_stat_passages",
                                         "n_compare_stat_passages", "n_outcome_terms", "packet_tokens",
                                         "packet_path"]).drop(columns=["packet_path"])
    log["batch"] = log["record_id"].map(lambda r: batch_of.get(r, ""))
    log["prior_status"] = log["record_id"].map(lambda r: "round1_coded" if r in r1_ids
                                               else "round1_rejected" if r in r1_rej else "new")
    log.to_csv(BATCH_DIR / f"prefilter_log{sfx}.csv", index=False)

    # Round-1 effects: full text, prefilter, batch (the task list for re-extraction).
    leg = pd.DataFrame()
    if len(r1) and not sup:
        prov_p = lib.OUT / "04_fulltext_provenance.csv"
        prov = pd.read_csv(prov_p) if prov_p.exists() else pd.DataFrame(columns=["record_id", "route"])
        route = dict(zip(prov["record_id"], prov["route"].astype(str)))
        leg = r1[["record_id", "first_author", "year", "doi", "emotion_construct", "bias_construct", "es_type",
                  "es_value"]].copy()

        def _has_ft(rid: str) -> bool:
            f = CACHE / f"{rid}.txt"
            return f.exists() and f.stat().st_size >= 4000
        leg["has_fulltext"] = leg["record_id"].map(_has_ft)
        leg["fulltext_route"] = leg["record_id"].map(lambda r: route.get(r, ""))
        leg["prefilter"] = leg["record_id"].map(
            lambda r: ("kept" if res[r]["kept"] else "dropped:" + res[r]["reasons"]) if r in res else "no packet")
        leg["batch"] = leg["record_id"].map(lambda r: batch_of.get(r, ""))
        leg["known_wrong"] = leg["record_id"].map(lambda r: KNOWN_WRONG.get(r, ""))
        leg.to_csv(BATCH_DIR / "legacy_effects_fulltext.tsv", sep="\t", index=False)

    btok = [sum(r["packet_tokens"] for r in b) for b in batches]
    proto_tok = xp.tokens(PROTOCOL.read_text()) if PROTOCOL.exists() else 0
    reasons = Counter(x for r in results if not r["kept"] for x in r["reasons"].split(";"))
    r1_ft = [r for r in results if r["record_id"] in r1_ids]
    manifest = {
        "supplement": sup,
        "n_packets_05": len(packets),
        "n_with_fulltext_processed": len(with_ft),
        "prefilter_kept": int(sum(r["kept"] for r in results)),
        "prefilter_dropped": int(sum(not r["kept"] for r in results)),
        "prefilter_drop_reasons": dict(reasons),
        "round1_validation": {
            "round1_records": len(r1_ids),
            "round1_records_with_fulltext_processed": len(r1_ft),
            "round1_records_dropped_by_prefilter": [r["record_id"] for r in r1_ft if not r["kept"]],
        },
        "batch_tokens_target": args.batch_tokens,
        "chars_per_token_estimate": xp.CHARS_PER_TOKEN,
        "n_batches": len(batches),
        "n_records": len(recs),
        "records_per_batch": {"median": statistics.median(len(b) for b in batches) if batches else 0,
                              "max": max((len(b) for b in batches), default=0)},
        "packet_tokens_per_batch": {"median": statistics.median(btok) if btok else 0,
                                    "max": max(btok, default=0), "total": sum(btok)},
        "packet_tokens_per_record": {"median": statistics.median(r["packet_tokens"] for r in recs) if recs else 0,
                                     "max": max((r["packet_tokens"] for r in recs), default=0)},
        "protocol_tokens": proto_tok,
        "estimated_input_tokens_total": sum(btok) + proto_tok * len(batches),
        "by_band": rec_df["band"].value_counts().sort_index().to_dict(),
        "batches_by_band": rec_df.groupby("band")["batch"].nunique().sort_index().to_dict(),
        "first_batch_of_band": {b: g["batch"].min() for b, g in rec_df.groupby("band")},
        "by_prior_status": rec_df["prior_status"].value_counts().to_dict(),
        "round1_effects": int(len(leg)),
        "round1_effects_with_fulltext": int(leg["has_fulltext"].sum()) if len(leg) else 0,
        "round1_effects_in_batches": int((leg["batch"] != "").sum()) if len(leg) else 0,
        "known_wrong": {v: {"record_id": k, "batch": batch_of.get(k, "")} for k, v in KNOWN_WRONG.items()},
        "protocol": "src/meta_analysis/EXTRACTION_PROTOCOL.md",
        "agent_output_dir": "src/review_stages/18_meta_analytic_calibration/outputs/extraction_agent_out",
    }
    (BATCH_DIR / f"manifest{sfx}.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
