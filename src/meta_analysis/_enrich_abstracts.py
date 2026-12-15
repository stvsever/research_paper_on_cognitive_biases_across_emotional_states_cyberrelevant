"""Abstract enrichment phase: recover abstracts for harvested records that have none.

Stage 18.2 drops every record without an abstract, because title/abstract
screening cannot judge it. In the August 2026 harvest most such rows came from
Crossref, whose deposits often lack abstracts. This phase takes the DOIs that
appear in the raw harvest files but never with an abstract, keeps those whose
title names both an affective state and a bias construct or a judgment outcome
(the Stage 18.3 matchers), and looks each one up in OpenAlex by DOI (single-work
look-ups: free, no search credits; at most ~4.5 requests/s; the run stops if a
look-up is ever charged credits). The recovered records are written as their own
harvest phase, so Stage 18.2 merges them like any other phase.

Outputs: 01_records_raw_abstract_enrichment.parquet, 01_harvest_summary_abstract_enrichment.json

Usage:  python3 src/meta_analysis/_enrich_abstracts.py
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ma_lib", _HERE / "_lib.py")
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)
_spec3 = importlib.util.spec_from_file_location("ma_screen", _HERE / "03_screen_title_abstract.py")
s3 = importlib.util.module_from_spec(_spec3)
_spec3.loader.exec_module(s3)

PHASE = "abstract_enrichment"
URL = "https://api.openalex.org/works/doi:{doi}"
SELECT = ("id,doi,ids,title,publication_year,abstract_inverted_index,cited_by_count,primary_location,"
          "open_access,language,authorships")


def main() -> None:
    parts = [p for p in sorted(lib.OUT.glob("01_records_raw_*.parquet")) if PHASE not in p.name]
    cols = ["doi", "title", "abstract"]
    raw = pd.concat([pd.read_parquet(p, columns=cols) for p in parts], ignore_index=True)
    raw["doi"] = raw["doi"].fillna("").str.strip().str.lower()
    has_abs = set(raw.loc[raw["abstract"].fillna("").str.len() >= 120, "doi"])
    cand = raw[(raw["doi"] != "") & ~raw["doi"].isin(has_abs)].drop_duplicates("doi")

    bias_terms, aligned, emo_terms = s3.build_matchers()
    emo = [t for v in emo_terms.values() for t in v]
    bias = [t for v in bias_terms.values() for t in v] + [t for v in aligned.values() for t in v]

    def promising(title: str) -> bool:
        n = lib.norm_text(title)
        return bool(any(t in n for t in emo) and (any(t in n for t in bias) or s3.JUDGMENT_RE.search(title)))

    todo = cand[cand["title"].fillna("").map(promising).astype(bool)]
    print(f"{len(cand)} DOIs without an abstract in any phase; {len(todo)} with a promising title", flush=True)

    s = requests.Session()
    s.headers.update({"User-Agent": lib.USER_AGENT, "Accept": "application/json"})
    rows, n_found, n_abs, stopped = [], 0, 0, ""
    t0, last = time.time(), 0.0
    for i, doi in enumerate(todo["doi"], 1):
        gap = 1 / 4.5 - (time.time() - last)
        if gap > 0:
            time.sleep(gap)
        last = time.time()
        try:
            r = s.get(URL.format(doi=quote(doi, safe="/")), params={"select": SELECT}, timeout=40)
        except requests.RequestException:
            continue
        used = r.headers.get("x-ratelimit-credits-used")
        if used is not None and float(used or 0) > 0:
            stopped = f"stopped: a single-work look-up was charged credits ({used})"
            print(stopped, flush=True)
            break
        if r.status_code == 429:
            time.sleep(10)
            continue
        if r.status_code != 200:
            continue
        w = r.json()
        n_found += 1
        abstract = lib.invert_abstract(w.get("abstract_inverted_index"))
        if len(abstract) < 120:
            continue
        n_abs += 1
        loc = w.get("primary_location") or {}
        auths = w.get("authorships") or []
        first = ((auths[0].get("author") or {}).get("display_name") or "").split()[-1] if auths else ""
        pmcid = str((w.get("ids") or {}).get("pmcid") or "")
        rows.append({
            "source_db": "openalex", "ext_id": (w.get("id") or "").rsplit("/", 1)[-1], "doi": doi,
            "title": w.get("title") or "", "abstract": abstract, "year": w.get("publication_year"),
            "venue": ((loc.get("source") or {}).get("display_name") or "") if isinstance(loc, dict) else "",
            "citations": w.get("cited_by_count") or 0, "language": w.get("language") or "",
            "oa_status": (w.get("open_access") or {}).get("oa_status") or "", "first_author": first,
            "pmcid": pmcid.rsplit("/", 1)[-1] if pmcid else "", "pmid": "",
            "q_family": "abstract_enrichment", "q_emotion_group": "abstract_enrichment",
            "query": "openalex single-work look-up by DOI",
        })
        if i % 100 == 0:
            print(f"  {i}/{len(todo)} looked up | {n_abs} abstracts | {time.time() - t0:.0f}s", flush=True)

    run_date = dt.date.today().isoformat()
    df = pd.DataFrame(rows)
    if len(df):
        df["run_date"] = run_date
        df.to_parquet(lib.OUT / f"01_records_raw_{PHASE}.parquet", index=False)
    summary = {"phase": PHASE, "run_date": run_date, "n_dois_without_abstract": int(len(cand)),
               "n_promising_titles": int(len(todo)), "n_found_in_openalex": n_found,
               "n_abstracts_recovered": n_abs, "stopped": stopped,
               "elapsed_seconds": round(time.time() - t0, 1)}
    lib.save_json(summary, f"01_harvest_summary_{PHASE}.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
