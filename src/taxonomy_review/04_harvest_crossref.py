"""Stage 04: harvest Crossref (relevance-ranked bibliographic query, records with abstracts).

Crossref has no Boolean operators: each query is the bias head term plus the context headline
(query_grid.csv, database crossref), restricted to records that carry an abstract
(filter has-abstract:true); the top 50 (generic terms) or 10 (leaf and catalogue terms)
records are kept. The public pool allows one request per second without a contact address,
so the harvest runs sequentially. At the observed throughput (about one query per 3.7 s) the
catalogue-term rows of the grid (1,660 queries) were not run: Crossref covers the generic and
leaf terms only; catalogue terms are searched in OpenAlex, Europe PMC and Semantic Scholar.
Resumable (see harvest_lib).

Bottom-up rounds (round 3): every row of the grid is run (generic and catalogue terms x 13 context
headlines). The public pool answers with x-rate-limit-limit 1 per second and x-concurrency-limit 1,
so requests are sequential and at least 1.05 s apart, start to start. Identical queries of round 2
are reused (harvest_lib).
"""

from __future__ import annotations

import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])

import threading  # noqa: E402
import time  # noqa: E402

from common import BOTTOM_UP, get_json, session, strip_markup  # noqa: E402
from harvest_lib import GridHarvest  # noqa: E402

API = "https://api.crossref.org/works"
_S = session()
_GATE = threading.Lock()
_LAST = [0.0]


def _wait_turn(interval: float = 1.05) -> None:
    """At least `interval` seconds between request starts (round 3)."""
    with _GATE:
        gap = time.monotonic() - _LAST[0]
        if gap < interval:
            time.sleep(interval - gap)
        _LAST[0] = time.monotonic()


def slim(r: dict) -> dict:
    pub = (r.get("published") or r.get("issued") or {}).get("date-parts") or [[None]]
    authors = r.get("author") or []
    names = "; ".join(" ".join(x for x in [a.get("family"), a.get("given")] if x) for a in authors[:30])
    return {
        "doi": r.get("DOI"),
        "title": " ".join(r.get("title") or []),
        "abstract": strip_markup(r.get("abstract")),
        "year": pub[0][0] if pub and pub[0] else None,
        "venue": " ".join(r.get("container-title") or []),
        "type": r.get("type"),
        "language": r.get("language"),
        "authors": names,
    }


def fetch(g: dict) -> tuple[int | None, list[dict], str]:
    params = {"query.bibliographic": g["query"], "rows": int(g["cap"]), "filter": "has-abstract:true",
              "select": "DOI,title,abstract,published,issued,container-title,type,author"}
    if BOTTOM_UP:
        _wait_turn()
        data, _ = get_json(_S, API, params, timeout=90)
    else:
        data, _ = get_json(_S, API, params, min_interval=1.05, timeout=90)
    if not data or "_error" in data:
        return None, [], f"error:{(data or {}).get('_error')}"
    msg = data.get("message") or {}
    recs = [slim(r) for r in msg.get("items", [])]
    return msg.get("total-results"), recs, "ok"


class CrossrefHarvest(GridHarvest):
    def grid(self) -> list[dict]:
        if BOTTOM_UP:
            return super().grid()
        return [g for g in super().grid() if g["bias_source"] in ("generic", "leaf")]


if __name__ == "__main__":
    CrossrefHarvest("crossref").run(fetch, workers=1, report_every=200)
