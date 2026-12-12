"""Stage 07: retrieve missing abstracts for deduplicated records that carry a DOI.

Record management, not screening: every record without an abstract (under 150 characters)
is looked up by DOI in OpenAlex (single-record look-ups are free), Europe PMC (DOI blocks of
40) and the Semantic Scholar batch endpoint (500 DOIs per call). The longest abstract found is
kept and its source recorded. Responses are cached in outputs/raw/enrichment/.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse

import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import OUT, RAW, get_json, norm_doi, openalex_abstract, session, strip_markup  # noqa: E402

CACHE = RAW / "enrichment"
CACHE.mkdir(parents=True, exist_ok=True)
MIN_LEN = 150


def _cache_load(name: str) -> dict[str, str]:
    p = CACHE / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _cache_save(name: str, d: dict[str, str]) -> None:
    (CACHE / f"{name}.json").write_text(json.dumps(d))


def from_openalex(s, dois: list[str]) -> dict[str, str]:
    got = _cache_load("openalex")
    todo = [d for d in dois if d not in got]
    for i, d in enumerate(todo):
        data, _ = get_json(s, f"https://api.openalex.org/works/doi:{urllib.parse.quote(d, safe='/')}",
                           {"select": "doi,abstract_inverted_index"}, min_interval=0.11, retries=3)
        got[d] = openalex_abstract((data or {}).get("abstract_inverted_index")) if data and "_error" not in data else ""
        if i % 500 == 499:
            _cache_save("openalex", got)
            print(f"  openalex {i + 1}/{len(todo)}", flush=True)
    _cache_save("openalex", got)
    return got


def from_europepmc(s, dois: list[str]) -> dict[str, str]:
    """DOI blocks of 40, three blocks in parallel (the service answered in 10 to 30 s per query on
    12 Dec 2026); the cache is saved after every block so an interrupted run resumes."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    got = _cache_load("europepmc")
    todo = [d for d in dois if d not in got]
    lock = threading.Lock()

    def block_fetch(block: list[str]) -> None:
        q = " OR ".join(f'DOI:"{d}"' for d in block)
        data, _ = get_json(s, "https://www.ebi.ac.uk/europepmc/webservices/rest/searchPOST", None,
                           method="POST", data={"query": q, "format": "json", "resultType": "core",
                                                "pageSize": 100}, min_interval=0.1, timeout=120)
        found = {}
        for r in ((data or {}).get("resultList") or {}).get("result", []) if data else []:
            d = norm_doi(r.get("doi"))
            if d in block and len(strip_markup(r.get("abstractText"))) > len(found.get(d, "")):
                found[d] = strip_markup(r.get("abstractText"))
        with lock:
            for d in block:
                got[d] = found.get(d, got.get(d, ""))
            _cache_save("europepmc", got)

    blocks = [todo[i:i + 40] for i in range(0, len(todo), 40)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, _ in enumerate(pool.map(block_fetch, blocks)):
            if i % 10 == 9:
                print(f"  europepmc {min((i + 1) * 40, len(todo))}/{len(todo)}", flush=True)
    return got


def from_s2(s, dois: list[str]) -> dict[str, str]:
    got = _cache_load("semanticscholar")
    todo = [d for d in dois if d not in got]
    for i in range(0, len(todo), 500):
        block = todo[i:i + 500]
        delay = 5.0
        for _ in range(8):
            time.sleep(3)
            try:
                r = s.post("https://api.semanticscholar.org/graph/v1/paper/batch",
                           params={"fields": "abstract,externalIds"}, json={"ids": [f"DOI:{d}" for d in block]},
                           timeout=120)
            except Exception:  # noqa: BLE001
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            if r.status_code == 200:
                for d, item in zip(block, r.json()):
                    got[d] = strip_markup((item or {}).get("abstract")) if item else ""
                break
            time.sleep(delay)
            delay = min(delay * 2, 120)
        _cache_save("semanticscholar", got)
        print(f"  s2 {min(i + 500, len(todo))}/{len(todo)}", flush=True)
    return got


def main() -> None:
    s = session()
    df = pd.read_csv(OUT / "records.csv.gz", dtype=str, keep_default_na=False)
    n_before = int((df["abstract"].str.len() < MIN_LEN).sum())
    missing = df[(df["abstract"].str.len() < MIN_LEN) & (df["doi"] != "")]
    dois = sorted(set(missing["doi"]))
    non_oa = sorted(set(missing.loc[missing["openalex_id"] == "", "doi"]))
    print(f"records without abstract: {int((df['abstract'].str.len() < MIN_LEN).sum())}; with DOI: {len(dois)}", flush=True)
    sources = {
        "openalex": from_openalex(s, non_oa),
        "europepmc": from_europepmc(s, dois),
        "semanticscholar": from_s2(s, dois),
    }
    filled = {k: 0 for k in sources}
    for idx, row in missing.iterrows():
        best, src = row["abstract"], ""
        for name, got in sources.items():
            cand = got.get(row["doi"], "") or ""
            if len(cand) > len(best):
                best, src = cand, name
        if src and len(best) >= MIN_LEN:
            df.at[idx, "abstract"] = best
            df.at[idx, "abstract_source"] = f"enrichment:{src}"
            filled[src] += 1
    df.to_csv(OUT / "records.csv.gz", index=False, compression="gzip")
    out = {"records_without_abstract_before": n_before,
           "missing_with_doi": len(dois), "filled_by_source": filled,
           "records_with_abstract_after": int((df["abstract"].str.len() >= MIN_LEN).sum()),
           "records_without_abstract_after": int((df["abstract"].str.len() < MIN_LEN).sum())}
    (OUT / "enrichment_counts.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
