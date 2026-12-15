"""Stage 03: harvest Europe PMC (title-and-abstract field search, Boolean, no key needed).

Planned: every bias query x every context (3,880 queries). After 546 of them the service answered
in about 10 s per query with intermittent HTTP 5xx, so the remaining per-context rows were
replaced by one query per bias query over all ten context blocks (388 queries, context
'all_contexts'; up to 1,000 records, 5,000 for generic terms, in Europe PMC's order).
Both sets are logged. Resumable (see harvest_lib).

Bottom-up rounds (round 3): one query per bias term over all 13 context blocks, sent with the POST
endpoint (searchPOST) because the combined query is about 3,500 characters long.
"""

from __future__ import annotations

import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import BOTTOM_UP, get_json, session  # noqa: E402
from harvest_lib import GridHarvest  # noqa: E402

API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
API_POST = "https://www.ebi.ac.uk/europepmc/webservices/rest/searchPOST"
_S = session()


def slim(r: dict) -> dict:
    ji = (r.get("journalInfo") or {}).get("journal") or {}
    return {
        "epmc_id": f"{r.get('source')}:{r.get('id')}",
        "doi": r.get("doi"),
        "pmid": r.get("pmid"),
        "title": r.get("title"),
        "abstract": r.get("abstractText"),
        "year": r.get("pubYear"),
        "venue": ji.get("title") or r.get("bookOrReportDetails", {}).get("publisher"),
        "authors": r.get("authorString"),
        "language": r.get("language"),
        "pub_types": ((r.get("pubTypeList") or {}).get("pubType")) or [],
        "keywords": ((r.get("keywordList") or {}).get("keyword")) or [],
        "source_db": r.get("source"),
    }


def fetch(g: dict) -> tuple[int | None, list[dict], str]:
    cap = int(g["cap"])
    cursor, recs, hits = "*", [], None
    while len(recs) < cap:
        params = {"query": g["query"], "format": "json", "resultType": "core",
                  "pageSize": min(cap, 1000), "cursorMark": cursor}
        if BOTTOM_UP:
            data, _ = get_json(_S, API_POST, None, method="POST", data=params, min_interval=0.1, timeout=180)
        else:
            data, _ = get_json(_S, API, params, min_interval=0.1, timeout=120)
        if not data or "_error" in data:
            return None, [], f"error:{(data or {}).get('_error')}"
        hits = data.get("hitCount")
        page = (data.get("resultList") or {}).get("result", [])
        recs.extend(slim(r) for r in page)
        nxt = data.get("nextCursorMark")
        if not page or not nxt or nxt == cursor or len(recs) >= (hits or 0):
            break
        cursor = nxt
    return hits, recs[:cap], "ok"


class EuropePMCHarvest(GridHarvest):
    """Runs the combined-context rows; the per-context rows not run before the switch are skipped
    (logged in run_metadata.json as not executed)."""

    def grid(self) -> list[dict]:
        return [g for g in super().grid() if g["context"] == "all_contexts"]


if __name__ == "__main__":
    EuropePMCHarvest("europepmc").run(fetch, workers=3, report_every=50)
