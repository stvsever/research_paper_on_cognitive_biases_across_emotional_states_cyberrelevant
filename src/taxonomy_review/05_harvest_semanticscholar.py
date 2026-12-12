"""Stage 05: harvest Semantic Scholar (bulk search, Boolean, unauthenticated shared pool).

Bias blocks of 25 head terms x every context (query_grid.csv, database semanticscholar); one
bulk page (up to 1,000 records) per query. Unauthenticated requests share a global rate
limit, so the client waits between calls and backs off on HTTP 429; queries that still fail
are logged and retried on the next run. Resumable (see harvest_lib).
"""

from __future__ import annotations

import sys
import time

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import session  # noqa: E402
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


def fetch(g: dict) -> tuple[int | None, list[dict], str]:
    delay = 5.0
    for _ in range(9):
        time.sleep(3.0)
        try:
            r = _S.get(API, params={"query": g["query"], "fields": FIELDS}, timeout=90)
        except Exception:  # noqa: BLE001
            time.sleep(delay)
            delay = min(delay * 2, 120)
            continue
        if r.status_code == 200:
            d = r.json()
            recs = [slim(x) for x in d.get("data", [])][: int(g["cap"])]
            return d.get("total"), recs, "ok"
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(delay)
            delay = min(delay * 2, 120)
            continue
        return None, [], f"error:{r.status_code}"
    return None, [], "error:rate_limited"


if __name__ == "__main__":
    GridHarvest("semanticscholar").run(fetch, workers=1, report_every=20)
