"""Stage 07: retrieve missing abstracts for deduplicated records that carry a DOI.

Record management, not screening: every record without an abstract (under 150 characters)
is looked up by DOI in OpenAlex (single-record look-ups are free), Europe PMC (DOI blocks of
40) and the Semantic Scholar batch endpoint (500 DOIs per call). The longest abstract found is
kept and its source recorded. Responses are cached in outputs/raw/enrichment/.

Bottom-up rounds (round 3) also look up Crossref (DOI filter blocks; the public pool allows one
request per second and one at a time, so this runs after the Crossref harvest), seed the caches with
the non-empty abstracts found for the same DOIs in round 2 (identical look-ups of 12 Dec 2026;
empty results are looked up again), and list every record still without an abstract in
outputs/records_without_abstract.csv.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
from pathlib import Path

import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import BOTTOM_UP, OUT, RAW, ROUND_CFG, STAGES_DIR, get_json, norm_doi, openalex_abstract, session, strip_markup  # noqa: E402

CACHE = RAW / "enrichment"
CACHE.mkdir(parents=True, exist_ok=True)
MIN_LEN = 150


def _cache_load(name: str) -> dict[str, str]:
    p = CACHE / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _cache_save(name: str, d: dict[str, str]) -> None:
    (CACHE / f"{name}.json").write_text(json.dumps(d))


def from_openalex_batched(s, todo: list[str], got: dict[str, str]) -> dict[str, str]:
    """Bottom-up rounds: DOI filter blocks of 50 (one list page each, 1 credit) instead of free single
    look-ups, which take hours for tens of thousands of DOIs; stops at the 60-credit reserve and leaves
    the rest to single look-ups."""
    remaining = None
    for i in range(0, len(todo), 50):
        if remaining is not None and remaining - 1 < 60:
            print(f"  openalex: credit reserve reached after {i} DOIs; the rest by single look-ups", flush=True)
            return got
        block = todo[i:i + 50]
        data, headers = get_json(s, "https://api.openalex.org/works",
                                 {"filter": "doi:" + "|".join(block), "per_page": 200,
                                  "select": "doi,abstract_inverted_index"}, min_interval=0.12, retries=4)
        h = {k.lower(): v for k, v in headers.items()}
        if "x-ratelimit-remaining" in h:
            remaining = int(float(h["x-ratelimit-remaining"]))
        if not data or "_error" in data:
            continue                              # left uncached: looked up singly below
        found = {norm_doi(r.get("doi")): openalex_abstract(r.get("abstract_inverted_index"))
                 for r in data.get("results", [])}
        for d in block:
            got[d] = found.get(d, "")
        if (i // 50) % 40 == 39:
            _cache_save("openalex", got)
            print(f"  openalex (blocks) {i + 50}/{len(todo)} credits remaining {remaining}", flush=True)
    _cache_save("openalex", got)
    return got


def priority_dois(missing: pd.DataFrame) -> set[str]:
    """DOIs of records whose title passes S1 to S3 and names a context or construct term (stage 08)."""
    import importlib.util
    from common import norm_text
    spec = importlib.util.spec_from_file_location("screen08", Path(__file__).with_name("08_screen.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    out = set()
    for r in missing.itertuples(index=False):
        _, reason, _, _ = m.screen_text(f"{r.title} . ", r.type, r.language, r.title)
        if reason[:2] in ("S1", "S2", "S3"):
            continue
        t = norm_text(r.title)
        if any(rx.search(t) for rx in (m.CTX_RE, m.CAT_RE, m.LEAF_RE, m.PATTERN_RE, m.GEN_RE)):
            out.add(r.doi)
    return out


def from_openalex(s, dois: list[str], single_only: set[str] | None = None) -> dict[str, str]:
    got = _cache_load("openalex")
    todo = [d for d in dois if d not in got]
    if BOTTOM_UP and len(todo) > 500:
        got = from_openalex_batched(s, todo, got)
        todo = [d for d in dois if d not in got]
    if single_only is not None:
        todo = [d for d in todo if d in single_only]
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
                           timeout=(20, 120))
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


def seed_from_previous_round() -> dict[str, dict[str, int]]:
    """Copy the previous round's cached look-ups into this round's caches (bottom-up). OpenAlex single-record
    look-ups are copied with their result, found or not (a failed look-up was retried three times);
    Europe PMC and Semantic Scholar look-ups only when an abstract was found, because a failed block
    of 40 or 500 DOIs was cached as empty for every DOI in it."""
    prev = ROUND_CFG.get("reuse_from")
    seeded: dict[str, dict[str, int]] = {}
    if not prev:
        return seeded
    prev_cache = STAGES_DIR / prev / "outputs" / "raw" / "enrichment"
    for name in ("openalex", "europepmc", "semanticscholar"):
        p = prev_cache / f"{name}.json"
        if not p.exists():
            continue
        old = json.loads(p.read_text())
        got = _cache_load(name)
        n_found = n_empty = 0
        for d, a in old.items():
            if d in got:
                continue
            if a and len(a) >= MIN_LEN:
                got[d] = a
                n_found += 1
            elif name == "openalex":
                got[d] = a or ""
                n_empty += 1
        _cache_save(name, got)
        seeded[name] = {"with_abstract": n_found, "without_abstract": n_empty}
    return seeded


def _crossref_wait(state: dict, interval: float = 1.05) -> None:
    gap = time.monotonic() - state.get("last", 0.0)
    if gap < interval:
        time.sleep(interval - gap)
    state["last"] = time.monotonic()


def from_crossref(s, dois: list[str]) -> dict[str, str]:
    """Crossref abstracts by DOI: blocks of 25 DOIs in one filter (doi:a,doi:b,...), one request at a
    time and at least 1.05 s apart; a block the service refuses is looked up DOI by DOI."""
    got = _cache_load("crossref")
    todo = [d for d in dois if d not in got]
    state: dict = {}
    api = "https://api.crossref.org/works"
    for i in range(0, len(todo), 25):
        block = todo[i:i + 25]
        _crossref_wait(state)
        data, _ = get_json(s, api, {"filter": ",".join(f"doi:{d}" for d in block), "rows": 100,
                                    "select": "DOI,abstract"}, timeout=90)
        if data and "_error" not in data:
            found = {norm_doi(it.get("DOI")): strip_markup(it.get("abstract")) for it in
                     (data.get("message") or {}).get("items", [])}
            for d in block:
                got[d] = found.get(d, "")
        else:
            for d in block:
                _crossref_wait(state)
                one, _ = get_json(s, f"{api}/{urllib.parse.quote(d, safe='/')}", None, timeout=60, retries=3)
                msg = (one or {}).get("message") or {} if one and "_error" not in one else {}
                got[d] = strip_markup(msg.get("abstract")) if msg else ""
        if (i // 25) % 20 == 19:
            _cache_save("crossref", got)
            print(f"  crossref {min(i + 25, len(todo))}/{len(todo)}", flush=True)
    _cache_save("crossref", got)
    return got


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="openalex,europepmc,semanticscholar,crossref",
                    help="look-up services to query in this run (the others are read from the cache only); "
                         "e.g. openalex while the other services are still being harvested")
    args = ap.parse_args()
    live = set(args.sources.split(","))
    s = session()
    seeded = seed_from_previous_round() if BOTTOM_UP else {}
    df = pd.read_csv(OUT / "records.csv.gz", dtype=str, keep_default_na=False)
    n_before = int((df["abstract"].str.len() < MIN_LEN).sum())
    missing = df[(df["abstract"].str.len() < MIN_LEN) & (df["doi"] != "")]
    dois = sorted(set(missing["doi"]))
    non_oa = sorted(set(missing.loc[missing["openalex_id"] == "", "doi"]))
    print(f"records without abstract: {int((df['abstract'].str.len() < MIN_LEN).sum())}; with DOI: {len(dois)}", flush=True)
    prio = set(dois)
    if BOTTOM_UP:
        # Slow services (single OpenAlex look-ups beyond the DOI-filter blocks, Europe PMC, Crossref) are
        # asked only for records whose title passes S1 to S3 and names a context or construct term of the
        # screening lexicons; Semantic Scholar (500 DOIs per call) and the OpenAlex blocks take every DOI.
        prio = priority_dois(missing)
        print(f"DOIs prioritised for the slow services: {len(prio)} of {len(dois)}", flush=True)
    oa_todo = non_oa
    if BOTTOM_UP:
        got_oa = _cache_load("openalex")
        oa_todo = [d for d in non_oa if d in prio or d not in got_oa]
    sources = {
        "openalex": from_openalex(s, oa_todo, single_only=set(prio)) if "openalex" in live else _cache_load("openalex"),
        "europepmc": from_europepmc(s, [d for d in dois if d in prio]) if "europepmc" in live else _cache_load("europepmc"),
        # Semantic Scholar: every DOI in round 3's first enrichment run (stopped after 18,500 of 34,390 when
        # the connection hung during a sleep of the computer); the rest only for the prioritised DOIs.
        "semanticscholar": from_s2(s, [d for d in dois if d in prio]) if "semanticscholar" in live
        else _cache_load("semanticscholar"),
    }
    if BOTTOM_UP:
        still = [d for d in dois if d in prio and
                 max((len(sources[k].get(d, "") or "") for k in sources), default=0) < MIN_LEN]
        sources["crossref"] = from_crossref(s, still) if "crossref" in live else _cache_load("crossref")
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
    if BOTTOM_UP:
        out["cache_seeded_from_previous_round"] = {"round": ROUND_CFG.get("reuse_from"),
                                                   "run_date": ROUND_CFG.get("reuse_run_date"), "abstracts": seeded}
        out["missing_without_doi"] = int(((df["abstract"].str.len() < MIN_LEN) & (df["doi"] == "")).sum())
        out["run_date"] = time.strftime("%Y-%m-%d")
        out["services_queried_this_run"] = sorted(live)
        rest = df[df["abstract"].str.len() < MIN_LEN][["record_id", "doi", "openalex_id", "title", "year",
                                                       "databases"]].copy()
        rest["looked_up"] = ["no DOI" if not d else
                             ("OpenAlex, Europe PMC, Semantic Scholar, Crossref" if d in prio else
                              "OpenAlex DOI blocks (when within the credit reserve) and Semantic Scholar; title names "
                              "neither a context nor a construct term") for d in rest["doi"]]
        rest.to_csv(OUT / "records_without_abstract.csv", index=False)
        out["dois_prioritised_for_slow_services"] = len(prio)
    (OUT / "enrichment_counts.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
