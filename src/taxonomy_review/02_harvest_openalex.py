"""Stage 02: harvest OpenAlex.

Three query kinds, all crossing a bias block with a context block:
  A  keyword x keyword  OpenAlex keyword filters (controlled vocabulary on title and abstract)
  B  keyword x topic    bias keywords x the security, privacy, misinformation, fraud and
                        human-automation topics of the OpenAlex topic classification
  C  text search        title_and_abstract.search Boolean queries from query_grid.csv

Without an API key OpenAlex gives one shared daily budget per IP address (1,000 credits on
12 Dec 2026): a filter page costs 1 credit, a search page 10, vocabulary look-ups are free.
Kinds A and B are therefore harvested exhaustively; kind C pages in relevance order until a
reserve of credits is reached. Every executed request is logged with its cost.

Usage:
    python 02_harvest_openalex.py vocab     # resolve keyword and topic IDs (free)
    python 02_harvest_openalex.py harvest   # run A, B, C (cached per query)

Bottom-up rounds (round 3; add --stage 24_taxonomy_review_round3): the bias keywords come from the
generic and catalogue terms only (query_grid_terms.csv has no leaves), A crosses them with the 13
context blocks, B with the round-2 topics plus TOPIC_ADD_ROUND3 (influence, social media and online
persuasion settings, human-AI and human-robot interaction). A text search that is identical to one
of round 2 (same query string) is not run again: its cached pages are copied under the new query id
and logged as reused with the run date of 12 Dec 2026. Every request and copied page is logged with
its run date. Terms added by a snowball round (search_round B, C, ...) form their own keyword chunks,
so the queries of earlier rounds keep their ids and caches.
"""

from __future__ import annotations

import csv
import json
import sys
import time
import urllib.parse

sys.path.insert(0, __file__.rsplit("/", 1)[0])


from common import (  # noqa: E402
    BOTTOM_UP, OUT, RAW, ROUND_CFG, STAGES_DIR, get_json, norm_text, now_iso, read_jsonl_gz, session, write_jsonl_gz,
)
from terms import CONTEXTS  # noqa: E402

API = "https://api.openalex.org"
VOCAB = OUT / "openalex_vocabulary.json"
LOG = OUT / "query_log_openalex.csv"
RAWDIR = RAW / "openalex"
SELECT = ("id,doi,title,publication_year,type,language,abstract_inverted_index,authorships,"
          "primary_location,keywords,topics")
CREDIT_RESERVE = 60

# Topic phrases searched in the OpenAlex topic vocabulary (free autocomplete); a topic is
# kept when its display name matches one of the inclusion patterns below.
TOPIC_QUERIES = ["phishing", "cyber security", "information security", "cybercrime", "privacy",
                 "misinformation", "fake news", "authentication", "fraud", "deception",
                 "automation", "human-automation", "trust in automation", "artificial intelligence ethics",
                 "explainable artificial intelligence", "social media", "usable security", "spam"]
TOPIC_KEEP = ["phishing", "cyber", "security", "privacy", "misinformation", "fake news", "fraud",
              "deception", "authentication", "automation", "human-ai", "trust", "spam", "crime",
              "ethics and social impacts of ai", "explainable", "social media", "persuasion",
              "digital", "internet"]
TOPIC_DROP = ["food security", "energy", "water", "power system", "network security protocols",
              "cryptograph", "blockchain", "wireless", "iot", "intrusion detection", "smart grid",
              "vehicular", "malware detection", "software", "quantum", "physical layer", "radar",
              "image", "steganograph", "watermark", "biometric identification", "face recognition",
              "chaos", "supply chain", "industrial", "robotic", "manufacturing", "control system",
              "legal", "law and", "criminal justice", "forensic", "finance", "tax", "accounting",
              "money laundering", "corruption", "election", "agricult", "health", "medical"]
# Topics returned by the vocabulary look-up but dropped after inspection (12 Dec 2026): legal,
# clinical, political-science or purely technical topics without a human decision focus.
TOPIC_EXCLUDE_IDS = {
    "T13475": "Digital Transformation in Law",
    "T13048": "Patient Dignity and Privacy",
    "T13364": "Digitalization, Law, and Regulation",
    "T10764": "Privacy-Preserving Technologies in Data",
    "T11504": "Advanced Authentication Protocols Security",
    "T14282": "Security, Politics, and Digital Transformation",
}
# Round 3: topics added for the three new context blocks and for human-AI and human-robot
# interaction, chosen from the topic autocomplete on 15 Dec 2026 (queries: propaganda, dark patterns,
# e-commerce, recommender systems, human-robot interaction, human-computer interaction). Not added,
# because they mostly cover offline settings: news framing and political communication, psychology
# of social influence, consumer behaviour and marketing, advertising strategies, gambling.
TOPIC_ADD_ROUND3 = {
    "T13718": "Media Influence and Politics",
    "T14139": "E-commerce and Technology Innovations",
    "T10803": "Innovative Human-Technology Interaction",
    "T10203": "Recommender Systems and Techniques",
    "T10709": "Social Robot Interaction and HRI",
    "T12128": "AI in Service Interactions",
    "T10470": "Usability and User Interface Design",
}


def _autocomplete(s, entity: str, q: str) -> list[dict]:
    data, _ = get_json(s, f"{API}/autocomplete/{entity}", {"q": q}, min_interval=0.12)
    return (data or {}).get("results", []) if isinstance(data, dict) else []


def _keyword(s, slug: str) -> dict | None:
    data, _ = get_json(s, f"{API}/keywords/{urllib.parse.quote(slug)}", min_interval=0.12, retries=3)
    if not data or "_error" in data or "id" not in data:
        return None
    return data


def resolve_keyword(s, term: str) -> list[str]:
    """Keyword IDs whose display name or alternative equals the term (normalised)."""
    target = norm_text(term)
    found: list[str] = []
    slug = target.replace(" ", "-")
    kw = _keyword(s, slug)
    if kw:
        names = [kw.get("display_name", "")] + list(kw.get("display_name_alternatives") or [])
        if target in {norm_text(n) for n in names}:
            found.append(kw["id"].rsplit("/", 1)[-1])
    for r in _autocomplete(s, "keywords", term)[:10]:
        if norm_text(r.get("display_name", "")) == target:
            kid = r["id"].rsplit("/", 1)[-1]
            if kid not in found:
                found.append(kid)
    return found


def vocab() -> None:
    s = session()
    terms_rows = list(csv.DictReader(open(OUT / "query_grid_terms.csv")))
    # Bottom-up rounds resolve only terms not yet in the vocabulary file, so that a snowball round
    # never changes the keyword chunks (and cached queries) of an earlier round.
    prev = json.loads(VOCAB.read_text()) if (BOTTOM_UP and VOCAB.exists()) else {}
    bias: dict[str, list[str]] = dict(prev.get("bias_terms", {}))
    for row in terms_rows:
        for t in row["terms"].split(" | "):
            if t not in bias:
                bias[t] = resolve_keyword(s, t)
    ctx: dict[str, dict[str, list[str]]] = {c: dict(d) for c, d in prev.get("context_terms", {}).items()}
    for c, cterms in CONTEXTS.items():
        known = ctx.setdefault(c, {})
        for t in cterms:
            if t not in known:
                known[t] = resolve_keyword(s, t)
    topics: dict[str, str] = {}
    for tq in TOPIC_QUERIES:
        for r in _autocomplete(s, "topics", tq):
            name = r.get("display_name", "")
            low = name.lower()
            if any(k in low for k in TOPIC_KEEP) and not any(d in low for d in TOPIC_DROP):
                topics[r["id"].rsplit("/", 1)[-1]] = name
    if prev.get("topics"):
        topics = dict(prev["topics"])
    out = {"resolved_on": prev.get("resolved_on") or now_iso(), "bias_terms": bias, "context_terms": ctx,
           "topics": topics}
    if prev:
        out["updated_on"] = now_iso()
    if BOTTOM_UP:
        for tid, name in TOPIC_ADD_ROUND3.items():
            data, _ = get_json(s, f"{API}/topics/{tid}", {"select": "id,display_name"}, min_interval=0.12, retries=3)
            topics[tid] = (data or {}).get("display_name") or name
        out["topics_added_round3"] = TOPIC_ADD_ROUND3
        out["term_round"] = {t: row.get("search_round", "A") for row in terms_rows for t in row["terms"].split(" | ")}
    VOCAB.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    nb = sum(bool(v) for v in bias.values())
    print(f"bias terms resolved: {nb}/{len(bias)}; unique bias keyword IDs: "
          f"{len({k for v in bias.values() for k in v})}")
    for c, d in ctx.items():
        print(f"  {c}: {sorted({k for v in d.values() for k in v})}")
    print("topics:", json.dumps(topics, indent=1))


# ── Harvest ────────────────────────────────────────────────────────────────────

class Budget:
    def __init__(self) -> None:
        self.remaining: int | None = None
        self.used = 0

    def update(self, headers: dict[str, str]) -> None:
        h = {k.lower(): v for k, v in headers.items()}
        if "x-ratelimit-remaining" in h:
            try:
                self.remaining = int(float(h["x-ratelimit-remaining"]))
            except ValueError:
                pass
        if "x-ratelimit-credits-used" in h:
            try:
                self.used += int(float(h["x-ratelimit-credits-used"]))
            except ValueError:
                pass


def run_query(s, budget: Budget, qid: str, kind: str, params: dict, max_records: int,
              cost_per_page: int, log_rows: list[dict], meta: dict) -> None:
    path = RAWDIR / f"{qid}.jsonl.gz"
    if path.exists():
        cached = read_jsonl_gz(path)
        cnt = cached[0].get("_count", len(cached)) if cached else 0
        log_rows.append({**meta, "query_id": qid, "kind": kind, "params": json.dumps(params),
                         "count_reported": cnt, "retrieved": len(cached),
                         "pages": "", "credits": 0, "status": "cached"})
        return
    # Basic paging (page=1, 2, ...): cursor paging is refused without an API key (HTTP 401),
    # and basic paging reaches the first 10,000 results of a query.
    page, rows, pages, count, credits = 1, [], 0, None, 0
    status = "ok"
    while len(rows) < min(max_records, 10000):
        if budget.remaining is not None and budget.remaining - cost_per_page < CREDIT_RESERVE:
            status = "stopped_credit_reserve"
            break
        p = dict(params, page=page, per_page=200, select=SELECT)
        data, headers = get_json(s, f"{API}/works", p, min_interval=0.15)
        budget.update(headers)
        if not data or "_error" in data:
            status = f"error:{(data or {}).get('_error')}"
            break
        pages += 1
        credits += cost_per_page
        count = data.get("meta", {}).get("count", count)
        res = data.get("results", [])
        rows.extend(res)
        if not res or len(rows) >= (count or 0):
            break
        page += 1
    rows = rows[:max_records]
    for r in rows:
        r["_query_id"] = qid
        r["_count"] = count
    if rows:
        write_jsonl_gz(path, rows)
    log_rows.append({**meta, "query_id": qid, "kind": kind, "params": json.dumps(params),
                     "count_reported": count, "retrieved": len(rows), "pages": pages,
                     "credits": credits, "status": status})
    print(f"  {qid} {kind} {meta.get('context', '')} count={count} kept={len(rows)} pages={pages} "
          f"remaining={budget.remaining} {status}", flush=True)


def harvest() -> None:
    s = session()
    RAWDIR.mkdir(parents=True, exist_ok=True)
    v = json.loads(VOCAB.read_text())
    bias_ids = sorted({k for ids in v["bias_terms"].values() for k in ids})
    ctx_ids = {c: sorted({k for ids in d.values() for k in ids}) for c, d in v["context_terms"].items()}
    # A bias keyword that is itself a context keyword (e.g. none expected) is dropped from the bias side.
    all_ctx = {k for ids in ctx_ids.values() for k in ids}
    bias_ids = [b for b in bias_ids if b not in all_ctx]
    topic_ids = sorted(t for t in v["topics"] if t not in TOPIC_EXCLUDE_IDS)
    chunks = [bias_ids[i:i + 50] for i in range(0, len(bias_ids), 50)]
    budget = Budget()
    log_rows: list[dict] = []
    started = now_iso()

    # A: keyword x keyword
    for c, cids in ctx_ids.items():
        if not cids:
            continue
        for i, ch in enumerate(chunks):
            qid = f"OA-A-{c}-{i + 1:02d}"
            flt = f"keywords.id:{'|'.join(ch)},keywords.id:{'|'.join(cids)}"
            run_query(s, budget, qid, "A_keyword_x_keyword", {"filter": flt}, 100000, 1, log_rows,
                      {"context": c, "bias_block": f"keywords chunk {i + 1}"})
    # B: keyword x topic
    for i, ch in enumerate(chunks):
        qid = f"OA-B-topics-{i + 1:02d}"
        flt = f"keywords.id:{'|'.join(ch)},topics.id:{'|'.join(topic_ids)}"
        run_query(s, budget, qid, "B_keyword_x_topic", {"filter": flt}, 100000, 1, log_rows,
                  {"context": "context_topics", "bias_block": f"keywords chunk {i + 1}"})
    # C: text searches, first page of every query, then further pages while credits last
    grid = [g for g in csv.DictReader(open(OUT / "query_grid.csv")) if g["database"] == "openalex_search"]
    for depth in (200, 400, 600):
        for g in grid:
            qid = f"OA-C-{g['query_id']}-d{depth}"
            prev = f"OA-C-{g['query_id']}-d{depth - 200}"
            if depth > 200:
                prev_log = [r for r in log_rows if r["query_id"] == prev]
                if not prev_log or prev_log[0]["status"] not in ("ok", "cached"):
                    continue
                cnt = prev_log[0].get("count_reported")
                if not cnt or int(cnt) <= depth - 200:
                    continue
            run_search_page(s, budget, qid, g, depth, log_rows)

    with open(LOG, "w", newline="") as fh:
        cols = ["query_id", "kind", "context", "bias_block", "params", "count_reported", "retrieved",
                "pages", "credits", "status"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(log_rows)
    meta = {"started": started, "finished": now_iso(), "credits_used_this_run": budget.used,
            "credits_remaining": budget.remaining, "n_queries": len(log_rows),
            "records_retrieved": sum(int(r["retrieved"] or 0) for r in log_rows)}
    (OUT / "harvest_openalex_meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


def run_search_page(s, budget: Budget, qid: str, g: dict, depth: int, log_rows: list[dict]) -> None:
    """One page (200 records) of a text search at a given relevance depth (page = depth/200)."""
    path = RAWDIR / f"{qid}.jsonl.gz"
    meta = {"context": g["context"], "bias_block": g["bias_id"]}
    params = {"filter": f"title_and_abstract.search:{g['query']}", "page": depth // 200}
    if path.exists():
        cached = read_jsonl_gz(path)
        count = cached[0].get("_count") if cached else ""
        log_rows.append({**meta, "query_id": qid, "kind": "C_text_search", "params": json.dumps(params),
                         "count_reported": count, "retrieved": len(cached), "pages": "", "credits": 0,
                         "status": "cached"})
        return
    if budget.remaining is not None and budget.remaining - 10 < CREDIT_RESERVE:
        log_rows.append({**meta, "query_id": qid, "kind": "C_text_search", "params": json.dumps(params),
                         "count_reported": "", "retrieved": 0, "pages": 0, "credits": 0,
                         "status": "skipped_credit_reserve"})
        return
    p = dict(params, per_page=200, select=SELECT)
    data, headers = get_json(s, f"{API}/works", p, min_interval=0.15)
    budget.update(headers)
    if not data or "_error" in data:
        log_rows.append({**meta, "query_id": qid, "kind": "C_text_search", "params": json.dumps(params),
                         "count_reported": "", "retrieved": 0, "pages": 1, "credits": 10,
                         "status": f"error:{(data or {}).get('_error')}:{(data or {}).get('_text', '')[:120]}"})
        print("  error", qid, (data or {}).get("_text", "")[:200])
        return
    count = data.get("meta", {}).get("count")
    rows = data.get("results", [])
    for r in rows:
        r["_query_id"] = qid
        r["_count"] = count
    if rows:
        write_jsonl_gz(path, rows)
    log_rows.append({**meta, "query_id": qid, "kind": "C_text_search", "params": json.dumps(params),
                     "count_reported": count, "retrieved": len(rows), "pages": 1, "credits": 10,
                     "status": "ok"})
    print(f"  {qid} search {g['context']} {g['bias_id']} count={count} kept={len(rows)} "
          f"remaining={budget.remaining}", flush=True)
    time.sleep(0.1)


# ── Harvest, bottom-up rounds ─────────────────────────────────────────────────

TODAY = time.strftime("%Y-%m-%d")
LOG_COLS_BOTTOM_UP = ["query_id", "kind", "search_round", "context", "bias_block", "params", "count_reported",
                      "retrieved", "pages", "credits", "status", "run_date", "reused_from"]


def _page_meta(path) -> tuple[list[dict], str, str]:
    rows = read_jsonl_gz(path)
    first = rows[0] if rows else {}
    return rows, first.get("_run_date", ""), first.get("_reused_from", "")


def reuse_previous_search_pages(grid: list[dict]) -> int:
    """Copy the cached pages of identical round-2 text searches under the round-3 query ids."""
    prev = ROUND_CFG.get("reuse_from")
    if not prev:
        return 0
    prev_out = STAGES_DIR / prev / "outputs"
    if not (prev_out / "query_grid.csv").exists():
        return 0
    prev_ids = {g["query"]: g["query_id"] for g in csv.DictReader(open(prev_out / "query_grid.csv"))
                if g["database"] == "openalex_search"}
    n = 0
    for g in grid:
        pq = prev_ids.get(g["query"])
        if not pq:
            continue
        for depth in (200, 400, 600):
            src = prev_out / "raw" / "openalex" / f"OA-C-{pq}-d{depth}.jsonl.gz"
            dst = RAWDIR / f"OA-C-{g['query_id']}-d{depth}.jsonl.gz"
            if src.exists() and not dst.exists():
                rows = read_jsonl_gz(src)
                for r in rows:
                    r["_query_id"] = f"OA-C-{g['query_id']}-d{depth}"
                    r["_reused_from"] = f"OA-C-{pq}-d{depth}"
                    r["_run_date"] = ROUND_CFG.get("reuse_run_date", "")
                write_jsonl_gz(dst, rows)
                n += 1
    return n


PAGING_LIMIT = 10000   # basic paging reaches the first 10,000 results of a query


def year_ranges(s, budget: Budget, params: dict) -> list[tuple[int, int, int]]:
    """Contiguous publication-year ranges with at most 9,500 results each (group_by, 1 credit)."""
    data, headers = get_json(s, f"{API}/works", dict(params, group_by="publication_year"), min_interval=0.15)
    budget.update(headers)
    groups = sorted((int(g["key"]), int(g["count"])) for g in (data or {}).get("group_by", [])
                    if str(g.get("key", "")).isdigit())
    ranges, start, cur, last = [], None, 0, None
    for y, c in groups:
        if start is not None and cur + c > 9500:
            ranges.append((start, last, cur))
            start, cur = None, 0
        if start is None:
            start = y
        cur += c
        last = y
    if start is not None:
        ranges.append((start, last, cur))
    return ranges


def run_filter_split(s, budget: Budget, qid: str, kind: str, rnd: str, params: dict, log_rows: list[dict],
                     meta: dict) -> None:
    """A filter query with more than 10,000 results, harvested as publication-year parts (qid-y1, -y2, ...)."""
    ranges = year_ranges(s, budget, params)
    print(f"  {qid}: split into {len(ranges)} year ranges {[(a, b, n) for a, b, n in ranges]}", flush=True)
    for k, (a, b, _n) in enumerate(ranges, start=1):
        part = dict(params, filter=f"{params['filter']},publication_year:{a}-{b}")
        run_filter_bu(s, budget, f"{qid}-y{k}", kind, rnd, part, log_rows, {**meta, "bias_block": f"{meta['bias_block']} {a}-{b}"},
                      allow_split=False)


def run_filter_bu(s, budget: Budget, qid: str, kind: str, rnd: str, params: dict, log_rows: list[dict],
                  meta: dict, allow_split: bool = True) -> None:
    """A or B filter query, exhaustive with basic paging (1 credit per page), cached per query. A query
    with more than 10,000 results is split by publication year (basic paging stops at 10,000)."""
    path = RAWDIR / f"{qid}.jsonl.gz"
    base = {**meta, "query_id": qid, "kind": kind, "search_round": rnd, "params": json.dumps(params)}
    if path.exists():
        rows, run_date, reused = _page_meta(path)
        cnt = rows[0].get("_count", len(rows)) if rows else 0
        truncated = bool(cnt) and int(cnt) > len(rows) and int(cnt) > PAGING_LIMIT
        log_rows.append({**base, "count_reported": cnt, "retrieved": len(rows), "pages": "", "credits": 0,
                         "status": "cached_truncated_superseded_by_year_parts" if truncated else "cached",
                         "run_date": run_date, "reused_from": reused})
        if truncated and allow_split:
            run_filter_split(s, budget, qid, kind, rnd, params, log_rows, meta)
        return
    page, rows, pages, count, credits, status = 1, [], 0, None, 0, "ok"
    while len(rows) < PAGING_LIMIT:
        if budget.remaining is not None and budget.remaining - 1 < CREDIT_RESERVE:
            status = "stopped_credit_reserve"
            break
        p = dict(params, page=page, per_page=200, select=SELECT)
        data, headers = get_json(s, f"{API}/works", p, min_interval=0.15)
        budget.update(headers)
        if not data or "_error" in data:
            status = f"error:{(data or {}).get('_error')}"
            break
        pages += 1
        credits += 1
        count = data.get("meta", {}).get("count", count)
        if allow_split and count and count > PAGING_LIMIT:
            status = "split_by_publication_year"
            break
        res = data.get("results", [])
        rows.extend(res)
        if not res or len(rows) >= (count or 0):
            break
        page += 1
    if status == "split_by_publication_year":
        log_rows.append({**base, "count_reported": count, "retrieved": 0, "pages": pages, "credits": credits,
                         "status": status, "run_date": TODAY, "reused_from": ""})
        run_filter_split(s, budget, qid, kind, rnd, params, log_rows, meta)
        return
    for r in rows:
        r["_query_id"] = qid
        r["_count"] = count
        r["_run_date"] = TODAY
    if rows and status == "ok":
        write_jsonl_gz(path, rows)
    log_rows.append({**base, "count_reported": count, "retrieved": len(rows) if status == "ok" else 0,
                     "pages": pages, "credits": credits, "status": status, "run_date": TODAY, "reused_from": ""})
    print(f"  {qid} {kind} count={count} kept={len(rows)} pages={pages} remaining={budget.remaining} {status}",
          flush=True)


def run_search_bu(s, budget: Budget, qid: str, g: dict, depth: int, log_rows: list[dict]) -> str:
    """One page (200 records) of a text search at a relevance depth; returns the status."""
    path = RAWDIR / f"{qid}.jsonl.gz"
    params = {"filter": f"title_and_abstract.search:{g['query']}", "page": depth // 200}
    base = {"context": g["context"], "bias_block": g["bias_id"], "query_id": qid, "kind": "C_text_search",
            "search_round": g.get("search_round", "A"), "params": json.dumps(params)}
    if path.exists():
        rows, run_date, reused = _page_meta(path)
        log_rows.append({**base, "count_reported": rows[0].get("_count") if rows else "", "retrieved": len(rows),
                         "pages": "", "credits": 0, "status": "reused" if reused else "cached",
                         "run_date": run_date, "reused_from": reused})
        return "reused" if reused else "cached"
    if budget.remaining is not None and budget.remaining - 10 < CREDIT_RESERVE:
        log_rows.append({**base, "count_reported": "", "retrieved": 0, "pages": 0, "credits": 0,
                         "status": "skipped_credit_reserve", "run_date": TODAY, "reused_from": ""})
        return "skipped_credit_reserve"
    data, headers = get_json(s, f"{API}/works", dict(params, per_page=200, select=SELECT), min_interval=0.15)
    budget.update(headers)
    if not data or "_error" in data:
        log_rows.append({**base, "count_reported": "", "retrieved": 0, "pages": 1, "credits": 10,
                         "status": f"error:{(data or {}).get('_error')}:{(data or {}).get('_text', '')[:120]}",
                         "run_date": TODAY, "reused_from": ""})
        print("  error", qid, (data or {}).get("_text", "")[:200], flush=True)
        return "error"
    count = data.get("meta", {}).get("count")
    rows = data.get("results", [])
    for r in rows:
        r["_query_id"] = qid
        r["_count"] = count
        r["_run_date"] = TODAY
    if rows:
        write_jsonl_gz(path, rows)
    log_rows.append({**base, "count_reported": count, "retrieved": len(rows), "pages": 1, "credits": 10,
                     "status": "ok", "run_date": TODAY, "reused_from": ""})
    print(f"  {qid} search {g['context']} {g['bias_id']} count={count} kept={len(rows)} "
          f"remaining={budget.remaining}", flush=True)
    return "ok"


def harvest_bottom_up() -> None:
    s = session()
    RAWDIR.mkdir(parents=True, exist_ok=True)
    v = json.loads(VOCAB.read_text())
    term_round = v.get("term_round", {})
    ctx_ids = {c: sorted({k for ids in d.values() for k in ids}) for c, d in v["context_terms"].items()
               if c in CONTEXTS}
    all_ctx = {k for ids in ctx_ids.values() for k in ids}
    topic_ids = sorted(t for t in v["topics"] if t not in TOPIC_EXCLUDE_IDS)
    rounds = sorted(set(term_round.values()) or {"A"})
    used: set[str] = set(all_ctx)
    chunk_sets: list[tuple[str, int, list[str]]] = []
    for rnd in rounds:
        ids = sorted({k for t, idl in v["bias_terms"].items() if term_round.get(t, "A") == rnd for k in idl} - used)
        used |= set(ids)
        for i in range(0, len(ids), 50):
            chunk_sets.append((rnd, i // 50 + 1, ids[i:i + 50]))
    budget = Budget()
    # A free single-record look-up returns the remaining daily credits in its headers.
    _, h = get_json(s, f"{API}/works/W2741809807", {"select": "id"}, min_interval=0.1)
    budget.update(h)
    budget.used = 0
    start_remaining = budget.remaining
    print(f"credits remaining at start: {start_remaining}; reserve {CREDIT_RESERVE}", flush=True)
    log_rows: list[dict] = []
    started = now_iso()

    def tag(rnd: str, i: int) -> str:
        return f"{i:02d}" if rnd == "A" else f"{rnd}{i:02d}"

    for c, cids in ctx_ids.items():
        if not cids:
            continue
        for rnd, i, ch in chunk_sets:
            flt = f"keywords.id:{'|'.join(ch)},keywords.id:{'|'.join(cids)}"
            run_filter_bu(s, budget, f"OA-A-{c}-{tag(rnd, i)}", "A_keyword_x_keyword", rnd, {"filter": flt}, log_rows,
                          {"context": c, "bias_block": f"keywords chunk {tag(rnd, i)}"})
    for rnd, i, ch in chunk_sets:
        flt = f"keywords.id:{'|'.join(ch)},topics.id:{'|'.join(topic_ids)}"
        run_filter_bu(s, budget, f"OA-B-topics-{tag(rnd, i)}", "B_keyword_x_topic", rnd, {"filter": flt}, log_rows,
                      {"context": "context_topics", "bias_block": f"keywords chunk {tag(rnd, i)}"})
    grid = [g for g in csv.DictReader(open(OUT / "query_grid.csv")) if g["database"] == "openalex_search"]
    n_reused = reuse_previous_search_pages(grid)
    print(f"text-search pages reused from {ROUND_CFG.get('reuse_from')}: {n_reused}", flush=True)
    status: dict[str, str] = {}
    for depth in (200, 400, 600):
        for g in grid:
            qid = f"OA-C-{g['query_id']}-d{depth}"
            if depth > 200:
                prev = status.get(f"OA-C-{g['query_id']}-d{depth - 200}")
                if prev not in ("ok", "cached", "reused"):
                    continue
                prev_rows = read_jsonl_gz(RAWDIR / f"OA-C-{g['query_id']}-d{depth - 200}.jsonl.gz")
                cnt = prev_rows[0].get("_count") if prev_rows else 0
                if not cnt or int(cnt) <= depth - 200:
                    continue
            status[qid] = run_search_bu(s, budget, qid, g, depth, log_rows)

    with open(LOG, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LOG_COLS_BOTTOM_UP, extrasaction="ignore")
        w.writeheader()
        w.writerows(log_rows)
    prev_meta = json.loads((OUT / "harvest_openalex_meta.json").read_text()) if (OUT / "harvest_openalex_meta.json").exists() else {}
    runs = prev_meta.get("runs", [])
    runs.append({"started": started, "finished": now_iso(), "credits_remaining_at_start": start_remaining,
                 "credits_used": budget.used, "credits_remaining_after": budget.remaining,
                 "credit_reserve": CREDIT_RESERVE})
    skipped = [r["query_id"] for r in log_rows if r["status"] in ("skipped_credit_reserve", "stopped_credit_reserve")]
    meta = {"runs": runs, "n_queries_logged": len(log_rows),
            "records_retrieved": sum(int(r["retrieved"] or 0) for r in log_rows),
            "pages_reused_from_previous_round": sum(r["status"] == "reused" for r in log_rows),
            "skipped_for_credit_reserve": skipped,
            "credits_used_this_run": budget.used, "credits_remaining": budget.remaining}
    (OUT / "harvest_openalex_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "skipped_for_credit_reserve"}, indent=1))
    print(f"skipped for the credit reserve: {len(skipped)}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "harvest"
    if cmd == "harvest" and BOTTOM_UP:
        harvest_bottom_up()
    else:
        {"vocab": vocab, "harvest": harvest}[cmd]()
