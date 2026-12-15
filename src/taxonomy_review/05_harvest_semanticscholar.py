"""Stage 05: harvest Semantic Scholar (bulk search, Boolean, unauthenticated shared pool).

Bias blocks of 25 head terms x every context (query_grid.csv, database semanticscholar); one
bulk page (up to 1,000 records) per query. Unauthenticated requests share a global rate
limit, so the client waits between calls and backs off on HTTP 429; queries that still fail
are logged and retried on the next run. Resumable (see harvest_lib).

Bottom-up rounds (round 3): when a query matches more than 1,000 papers, the continuation token of
the bulk endpoint is followed until the cap of the grid row (3,000) is reached. The bulk endpoint
stems words and does not rank by relevance, so a block that contains a word with a common stem
(essentialism matches essential, suggestibility matches suggest, declinism matches decline) matches
hundreds of thousands of papers and its first 3,000 are an arbitrary subset. After the grid, every
block query still above its cap is therefore split in halves, recursively, until each part is under
the cap or is a single term (sub-queries Q#####-s1, -s2, -s11, ..., logged like grid rows), so that
only the single over-broad term stays truncated.
"""

from __future__ import annotations

import sys
import time

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import BOTTOM_UP, session  # noqa: E402
from harvest_lib import GridHarvest  # noqa: E402

API = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
FIELDS = "title,abstract,externalIds,year,venue,publicationTypes,authors"
_S = session()


def slim(r: dict) -> dict:
    ext = r.get("externalIds") or {}
    return {
        "s2_id": r.get("paperId"),
        "doi": ext.get("DOI"),
        "title": r.get("title"),
        "abstract": r.get("abstract"),
        "year": r.get("year"),
        "venue": r.get("venue"),
        "pub_types": r.get("publicationTypes") or [],
        "authors": "; ".join(a.get("name", "") for a in (r.get("authors") or [])[:30]),
    }


def _page(query: str, token: str | None) -> tuple[dict | None, str]:
    delay = 5.0
    params = {"query": query, "fields": FIELDS}
    if token:
        params["token"] = token
    for _ in range(9):
        time.sleep(3.0)
        try:
            r = _S.get(API, params=params, timeout=90)
        except Exception:  # noqa: BLE001
            time.sleep(delay)
            delay = min(delay * 2, 120)
            continue
        if r.status_code == 200:
            return r.json(), "ok"
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(delay)
            delay = min(delay * 2, 120)
            continue
        return None, f"error:{r.status_code}"
    return None, "error:rate_limited"


def fetch(g: dict) -> tuple[int | None, list[dict], str]:
    cap = int(g["cap"])
    d, status = _page(g["query"], None)
    if d is None:
        return None, [], status
    recs = [slim(x) for x in d.get("data", [])]
    total = d.get("total")
    token = d.get("token")
    while BOTTOM_UP and token and len(recs) < cap:
        d, status = _page(g["query"], token)
        if d is None:
            return None, [], f"{status}:continuation"
        recs.extend(slim(x) for x in d.get("data", []))
        token = d.get("token")
    return total, recs[:cap], "ok"


def _q(term: str) -> str:
    return f'"{term}"' if (" " in term or "-" in term) else term


def split_truncated(h: GridHarvest) -> None:
    """Split block queries whose hits exceed their cap (bottom-up rounds; see the module docstring)."""
    import csv
    from terms import CONTEXTS
    grid = {g["query_id"]: g for g in h.grid()}
    logged = {}
    for r in csv.DictReader(open(h.log_path, newline="")):
        if r["status"] == "ok":
            logged[r["query_id"]] = r
    todo = []
    for qid, r in logged.items():
        g = grid.get(qid.split("-s")[0])
        if not g or "-s" in qid:
            continue
        hits = int(r["hits_reported"] or 0)
        terms = [t for t in g.get("terms", "").split(" | ") if t]
        if hits > int(g["cap"]) and len(terms) > 1:
            todo.append((g, qid, terms))
    print(f"[semanticscholar] {len(todo)} block queries above their cap: splitting", flush=True)

    def run_part(g: dict, sid: str, terms: list[str]) -> None:
        if sid in h.done:
            r = next((x for x in csv.DictReader(open(h.log_path, newline="")) if x["query_id"] == sid
                      and x["status"] == "ok"), None)
            hits = int(r["hits_reported"] or 0) if r else 0
        else:
            ctx_block = " | ".join(_q(t) for t in CONTEXTS[g["context"]])
            sub = {**g, "query_id": sid, "bias_id": f"{g['bias_id']}/{sid.split('-', 1)[1]}",
                   "query": f"({' | '.join(_q(t) for t in terms)}) + ({ctx_block})", "terms": " | ".join(terms)}
            hits, recs, status = fetch(sub)
            h.record(sub, hits, recs, status)
            if status != "ok":
                return
            print(f"  {sid} {len(terms)} terms hits={hits} kept={len(recs)}", flush=True)
        if hits and hits > int(g["cap"]) and len(terms) > 1:
            mid = len(terms) // 2
            run_part(g, f"{sid}1", terms[:mid])
            run_part(g, f"{sid}2", terms[mid:])

    for g, qid, terms in todo:
        mid = len(terms) // 2
        run_part(g, f"{qid}-s1", terms[:mid])
        run_part(g, f"{qid}-s2", terms[mid:])
    print("[semanticscholar] splitting finished", flush=True)


if __name__ == "__main__":
    harvest = GridHarvest("semanticscholar")
    harvest.run(fetch, workers=1, report_every=20)
    if BOTTOM_UP:
        split_truncated(harvest)
