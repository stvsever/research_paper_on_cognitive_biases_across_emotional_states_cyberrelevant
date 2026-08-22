"""Stage 18.2 - Deduplication and record normalisation.

Collapses the multi-source harvest to unique works (DOI first, normalised title
as fallback), retains provenance of every query that retrieved a record, and
writes the PRISMA identification/deduplication counts.

Usage:  python3 src/meta_analysis/02_deduplicate_records.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("ma_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)


def main() -> None:
    parts = sorted(lib.OUT.glob("01_records_raw*.parquet"))
    if not parts:
        raise SystemExit("No harvest output found; run 01_harvest_records.py first")
    raw = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)
    n_raw = len(raw)
    print(f"Merged {len(parts)} harvest phase file(s): {[f.name for f in parts]} -> {n_raw:,} rows")

    raw["doi"] = raw["doi"].fillna("").str.strip().str.lower()
    raw["title"] = raw["title"].fillna("").astype(str)
    raw["abstract"] = raw["abstract"].fillna("").astype(str)
    raw["tkey"] = raw["title"].map(lib.norm_title_key)
    raw["dedup_key"] = raw.apply(lambda r: r["doi"] if r["doi"] else ("T:" + r["tkey"]), axis=1)

    # Records with no usable identifier or no abstract text cannot be screened.
    unusable = raw[(raw["tkey"] == "") | (raw["abstract"].str.len() < 120)]
    work = raw.drop(unusable.index)

    prov = (
        work.groupby("dedup_key")
        .agg(
            n_hits=("query", "size"),
            q_families=("q_family", lambda s: sorted(set(s))),
            q_emotion_groups=("q_emotion_group", lambda s: sorted(set(s))),
            sources=("source_db", lambda s: sorted(set(s))),
        )
        .reset_index()
    )

    # Keep the richest representation of each work (longest abstract, then most citations).
    work = work.assign(_len=work["abstract"].str.len())
    best = (
        work.sort_values(["dedup_key", "_len", "citations"], ascending=[True, False, False])
        .groupby("dedup_key", as_index=False)
        .first()
        .drop(columns=["_len"])
    )
    dedup = best.merge(prov, on="dedup_key", how="left")
    dedup = dedup.drop(columns=["query", "q_family", "q_emotion_group"], errors="ignore")
    # Content-addressed ids: a work keeps the same record_id when the search is
    # widened and new records enter, so the full-text cache and the curated
    # extraction table stay valid across harvest generations.
    dedup["record_id"] = ["R" + hashlib.sha1(k.encode()).hexdigest()[:9].upper()
                          for k in dedup["dedup_key"]]

    dedup.to_parquet(lib.OUT / "02_records_dedup.parquet", index=False)
    summary = {
        "harvest_phases": [f.name for f in parts],
        "n_raw_retrieved": int(n_raw),
        "n_dropped_no_abstract_or_title": int(len(unusable)),
        "n_screenable": int(len(work)),
        "n_unique_records": int(len(dedup)),
        "n_duplicates_removed": int(len(work) - len(dedup)),
        "median_queries_per_record": float(dedup["n_hits"].median()),
        "n_with_doi": int((dedup["doi"] != "").sum()),
        "n_openalex_only": int(dedup["sources"].map(lambda s: s == ["openalex"]).sum()),
        "n_europepmc": int(dedup["sources"].map(lambda s: "europepmc" in s).sum()),
        "year_range": [int(dedup["year"].min()), int(dedup["year"].max())],
    }
    lib.save_json(summary, "02_dedup_summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
