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


def _phase_of(path) -> str:
    return path.stem.replace("01_records_raw_", "").replace("01_records_raw", "all")


def _run_date(phase: str, path) -> str:
    """Run date from the phase summary; for the August files, which predate the field,
    the date the raw file was written."""
    summ = lib.OUT / f"01_harvest_summary_{phase}.json"
    if summ.exists():
        rd = json.loads(summ.read_text()).get("run_date")
        if rd:
            return rd
    import datetime as dt
    return dt.date.fromtimestamp(path.stat().st_mtime).isoformat()


def _first_nonempty(s: pd.Series) -> str:
    for x in s:
        if isinstance(x, str) and x.strip():
            return x.strip()
    return ""


def main() -> None:
    parts = sorted(lib.OUT.glob("01_records_raw*.parquet"))
    if not parts:
        raise SystemExit("No harvest output found; run 01_harvest_records.py first")
    frames, phases = [], []
    for f in parts:
        ph = _phase_of(f)
        d = pd.read_parquet(f)
        d["harvest_phase"] = ph
        d["run_date"] = _run_date(ph, f)
        frames.append(d)
        phases.append({"phase": ph, "file": f.name, "run_date": d["run_date"].iloc[0] if len(d) else "",
                       "n_raw": int(len(d))})
    raw = pd.concat(frames, ignore_index=True)
    n_raw = len(raw)
    print(f"Merged {len(parts)} harvest phase file(s): {[f.name for f in parts]} -> {n_raw:,} rows")
    for c in ("pmcid", "pmid", "venue", "first_author"):
        if c not in raw:
            raw[c] = ""
        raw[c] = raw[c].fillna("").astype(str)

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
            phases=("harvest_phase", lambda s: sorted(set(s))),
            pmcid_any=("pmcid", _first_nonempty),
            pmid_any=("pmid", _first_nonempty),
            venue_any=("venue", _first_nonempty),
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
    # Identifiers are pooled across duplicates: the richest abstract may come from a
    # source that does not carry the PMCID the full-text routes need.
    for c in ("pmcid", "pmid", "venue"):
        dedup[c] = dedup[c].where(dedup[c].astype(str).str.strip() != "", dedup[f"{c}_any"])
    dedup = dedup.drop(columns=["query", "q_family", "q_emotion_group", "pmcid_any", "pmid_any", "venue_any",
                                "harvest_phase", "run_date", "qid", "window", "pub_date"], errors="ignore")
    # Content-addressed ids: a work keeps the same record_id when the search is
    # widened and new records enter, so the full-text cache and the curated
    # extraction table stay valid across harvest generations.
    dedup["record_id"] = ["R" + hashlib.sha1(k.encode()).hexdigest()[:9].upper()
                          for k in dedup["dedup_key"]]

    dedup.to_parquet(lib.OUT / "02_records_dedup.parquet", index=False)
    only = dedup["phases"].map(lambda p: p[0] if len(p) == 1 else "")
    for ph in phases:
        ph["n_unique_records"] = int(dedup["phases"].map(lambda p, x=ph["phase"]: x in p).sum())
        ph["n_found_only_in_this_phase"] = int((only == ph["phase"]).sum())
    summary = {
        "harvest_phases": [f.name for f in parts],
        "phases": phases,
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
