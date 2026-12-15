"""Stage 06: merge the four harvests into one record table and remove duplicates.

Counting follows PRISMA 2020:
  retrieved rows      every record returned by every query (a work found by 30 queries counts 30)
  identified          unique records per database (within-database repeats across queries removed)
  duplicates removed  cross-database duplicates, matched first on DOI, then on normalised title
                      (title match only when the DOIs do not conflict and the years are within 1)

Writes outputs/records_identified.csv.gz (one row per unique database record, with the id of
the merged record it belongs to) and outputs/records.csv.gz (one row per deduplicated record).

Bottom-up rounds add the column search_rounds to records.csv.gz: the search rounds (A, B, ...) of
every query that returned the record, read from the full query list (query_ids keeps only 50), so
that the snowball stage can tell in which round a record was first found.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import BOTTOM_UP, OUT, RAW, norm_doi, norm_title, openalex_abstract, read_jsonl, read_jsonl_gz, strip_markup  # noqa: E402


def query_rounds() -> dict[str, str]:
    """Query id -> search round (bottom-up rounds). Grid ids (Q#####, also inside OpenAlex text-search
    ids) from query_grid.csv; OpenAlex filter ids carry their round in the chunk tag (01 = A, B01 = B)."""
    import csv
    out = {}
    path = OUT / "query_grid.csv"
    if path.exists():
        for g in csv.DictReader(open(path)):
            out[g["query_id"]] = g.get("search_round") or "A"
    return out


def round_of(qid: str, grid_rounds: dict[str, str]) -> str:
    if qid.startswith("OA-C-"):
        return grid_rounds.get(qid.split("-")[2], "A")
    if qid.startswith(("OA-A-", "OA-B-")):
        tag = qid.split("-")[3] if len(qid.split("-")) > 3 else "01"      # OA-B-topics-01-y1 -> 01
        return tag[0] if tag[:1].isalpha() else "A"
    return grid_rounds.get(qid.split("-s")[0], "A")                   # Semantic Scholar split parts

DB_ORDER = ["openalex", "europepmc", "semanticscholar", "crossref"]  # metadata precedence


def load_openalex() -> tuple[list[dict], int]:
    rows, n_raw = [], 0
    for p in sorted((RAW / "openalex").glob("*.jsonl.gz")):
        for r in read_jsonl_gz(p):
            n_raw += 1
            auths = r.get("authorships") or []
            loc = (r.get("primary_location") or {}).get("source") or {}
            rows.append({
                "database": "openalex", "db_id": (r.get("id") or "").rsplit("/", 1)[-1],
                "query_id": r.get("_query_id"), "doi": norm_doi(r.get("doi")), "title": r.get("title") or "",
                "abstract": openalex_abstract(r.get("abstract_inverted_index")), "year": r.get("publication_year"),
                "venue": loc.get("display_name") or "", "type": r.get("type") or "", "language": r.get("language") or "",
                "authors": "; ".join((a.get("author") or {}).get("display_name") or "" for a in auths[:30]),
                "author_ids": "; ".join(((a.get("author") or {}).get("id") or "").rsplit("/", 1)[-1] for a in auths[:30]),
                "keywords": "; ".join(k.get("display_name", "") for k in (r.get("keywords") or [])),
                "topics": "; ".join(t.get("display_name", "") for t in (r.get("topics") or [])),
            })
    return rows, n_raw


def load_grid_db(db: str, id_field: str) -> tuple[list[dict], int]:
    """Records of the queries logged as ok; a (query, record) pair is counted once even if an
    interrupted run appended it twice."""
    import csv
    log = OUT / f"query_log_{db}.csv"
    ok = {r["query_id"] for r in csv.DictReader(open(log)) if r["status"] == "ok"} if log.exists() else set()
    rows, seen = [], set()
    raw = []
    for r in read_jsonl(RAW / db / "records.jsonl"):
        if r.get("_query_id") not in ok:
            continue
        k = (r.get("_query_id"), str(r.get(id_field) or norm_doi(r.get("doi")) or norm_title(r.get("title"))))
        if k in seen:
            continue
        seen.add(k)
        raw.append(r)
    for r in raw:
        types = r.get("pub_types") or []
        if isinstance(types, list):
            types = "; ".join(str(t) for t in types)
        kws = r.get("keywords") or []
        rows.append({
            "database": db, "db_id": str(r.get(id_field) or norm_doi(r.get("doi")) or norm_title(r.get("title"))),
            "query_id": r.get("_query_id"), "doi": norm_doi(r.get("doi")), "title": strip_markup(r.get("title")),
            "abstract": strip_markup(r.get("abstract")), "year": r.get("year"), "venue": r.get("venue") or "",
            "type": r.get("type") or types or "", "language": r.get("language") or "",
            "authors": r.get("authors") or "", "author_ids": "",
            "keywords": "; ".join(kws) if isinstance(kws, list) else str(kws), "topics": "",
        })
    return rows, len(raw)


def main() -> None:
    loaded = {"openalex": load_openalex(), "europepmc": load_grid_db("europepmc", "epmc_id"),
              "semanticscholar": load_grid_db("semanticscholar", "s2_id"),
              "crossref": load_grid_db("crossref", "doi")}
    counts = {"retrieved_rows": {}, "identified_unique": {}}
    unique_rows: list[dict] = []
    for db in DB_ORDER:
        rows, n_raw = loaded[db]
        counts["retrieved_rows"][db] = n_raw
        by_id: dict[str, dict] = {}
        for r in rows:
            k = r["db_id"]
            if not k:
                continue
            if k in by_id:
                by_id[k]["query_ids"].add(r["query_id"])
                if len(r["abstract"]) > len(by_id[k]["abstract"]):
                    by_id[k]["abstract"] = r["abstract"]
            else:
                r = dict(r)
                r["query_ids"] = {r.pop("query_id")}
                by_id[k] = r
        counts["identified_unique"][db] = len(by_id)
        unique_rows.extend(by_id.values())

    # Union-find across databases.
    n = len(unique_rows)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    by_doi: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(unique_rows):
        if r["doi"]:
            by_doi[r["doi"]].append(i)
    for idxs in by_doi.values():
        for j in idxs[1:]:
            union(idxs[0], j)
    n_doi_merges = sum(len(v) - 1 for v in by_doi.values())

    by_title: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(unique_rows):
        t = norm_title(r["title"])
        if len(t) >= 25:
            by_title[t].append(i)

    root_dois: dict[int, set[str]] = defaultdict(set)
    for i, r in enumerate(unique_rows):
        if r["doi"]:
            root_dois[find(i)].add(r["doi"])

    title_merges = 0
    for idxs in by_title.values():
        if len(idxs) < 2:
            continue
        for j in idxs[1:]:
            i0 = idxs[0]
            if find(i0) == find(j):
                continue
            a, b = unique_rows[i0], unique_rows[j]
            ya, yb = a.get("year"), b.get("year")
            try:
                if ya and yb and abs(int(ya) - int(yb)) > 1:
                    continue
            except (TypeError, ValueError):
                pass
            ra, rb = find(i0), find(j)
            da, db_ = root_dois.get(ra, set()), root_dois.get(rb, set())
            if da and db_ and not (da & db_):
                continue  # same title, different DOIs: distinct works (e.g. chapters in two books)
            union(i0, j)
            new_root = find(i0)
            root_dois[new_root] = da | db_
            title_merges += 1

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    merged = []
    ident_rows = []
    grid_rounds = query_rounds() if BOTTOM_UP else {}
    for root, idxs in sorted(groups.items()):
        members = sorted((unique_rows[i] for i in idxs), key=lambda r: DB_ORDER.index(r["database"]))
        # Stable record id (unchanged when the harvest is extended): hash of the DOI, else the
        # OpenAlex id, else the database id of the record.
        doi0 = sorted(m["doi"] for m in members if m["doi"])
        oa0 = sorted(m["db_id"] for m in members if m["database"] == "openalex")
        other0 = sorted(f"{m['database']}:{m['db_id']}" for m in members)
        key = f"doi:{doi0[0]}" if doi0 else (f"oa:{oa0[0]}" if oa0 else other0[0])
        rid = "R" + hashlib.sha1(key.encode()).hexdigest()[:12]
        best = members[0]
        abstract = max((m["abstract"] for m in members), key=len)
        rec = {
            "record_id": rid,
            "doi": next((m["doi"] for m in members if m["doi"]), ""),
            "openalex_id": next((m["db_id"] for m in members if m["database"] == "openalex"), ""),
            "title": next((m["title"] for m in members if m["title"]), ""),
            "abstract": abstract,
            "abstract_source": next((m["database"] for m in members if m["abstract"] == abstract and abstract), ""),
            "year": next((m["year"] for m in members if m["year"]), None),
            "venue": next((m["venue"] for m in members if m["venue"]), ""),
            "type": best["type"] or next((m["type"] for m in members if m["type"]), ""),
            "language": next((m["language"] for m in members if m["language"]), ""),
            "authors": next((m["authors"] for m in members if m["authors"]), ""),
            "author_ids": next((m["author_ids"] for m in members if m["author_ids"]), ""),
            "keywords": next((m["keywords"] for m in members if m["keywords"]), ""),
            "topics": next((m["topics"] for m in members if m["topics"]), ""),
            "databases": "; ".join(sorted({m["database"] for m in members})),
            "n_queries": len(set().union(*[m["query_ids"] for m in members])),
            "query_ids": "; ".join(sorted(set().union(*[m["query_ids"] for m in members]))[:50]),
        }
        if BOTTOM_UP:
            rec["search_rounds"] = "; ".join(sorted({round_of(q, grid_rounds)
                                                     for q in set().union(*[m["query_ids"] for m in members])}))
        merged.append(rec)
        for m in members:
            ident_rows.append({"record_id": rid, "database": m["database"], "db_id": m["db_id"], "doi": m["doi"],
                               "title": m["title"], "n_queries": len(m["query_ids"])})

    df = pd.DataFrame(merged)
    assert df.record_id.is_unique, "record id collision"
    df.to_csv(OUT / "records.csv.gz", index=False, compression="gzip")
    pd.DataFrame(ident_rows).to_csv(OUT / "records_identified.csv.gz", index=False, compression="gzip")
    counts["identified_total"] = sum(counts["identified_unique"].values())
    counts["duplicates_removed"] = counts["identified_total"] - len(df)
    counts["duplicate_links_doi"] = n_doi_merges
    counts["duplicate_links_title"] = title_merges
    counts["records_after_deduplication"] = len(df)
    counts["records_with_abstract"] = int((df["abstract"].str.len() >= 150).sum())
    (OUT / "dedup_counts.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
