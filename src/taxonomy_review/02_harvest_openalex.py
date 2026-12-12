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
"""

from __future__ import annotations

import csv
import json
import sys
import time
import urllib.parse

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import OUT, RAW, get_json, norm_text, now_iso, read_jsonl_gz, session, write_jsonl_gz  # noqa: E402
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
    bias: dict[str, list[str]] = {}
    for row in terms_rows:
        for t in row["terms"].split(" | "):
            if t not in bias:
                bias[t] = resolve_keyword(s, t)
    ctx: dict[str, dict[str, list[str]]] = {}
    for c, cterms in CONTEXTS.items():
        ctx[c] = {t: resolve_keyword(s, t) for t in cterms}
    topics: dict[str, str] = {}
    for tq in TOPIC_QUERIES:
        for r in _autocomplete(s, "topics", tq):
            name = r.get("display_name", "")
            low = name.lower()
            if any(k in low for k in TOPIC_KEEP) and not any(d in low for d in TOPIC_DROP):
                topics[r["id"].rsplit("/", 1)[-1]] = name
    out = {"resolved_on": now_iso(), "bias_terms": bias, "context_terms": ctx, "topics": topics}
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


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "harvest"
    {"vocab": vocab, "harvest": harvest}[cmd]()
