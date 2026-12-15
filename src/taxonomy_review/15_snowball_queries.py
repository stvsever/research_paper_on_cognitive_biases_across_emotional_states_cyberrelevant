"""Stage 15 (bottom-up rounds): snowball queries from the extracted construct names.

build  Every verified construct name of an included record (eligibility_log.csv, extraction.jsonl of
       the agent ingest) is reduced to its matching key (construct_names.key: case, plural, hyphenation,
       British and American spelling, possessives, a final effect / bias / heuristic). Names whose key
       is already searched (generic, catalogue and earlier snowball terms in query_grid_terms.csv) are
       dropped; names adjudicated as not a construct (optional --exclude CSV with a column 'name') are
       dropped. Each remaining key becomes one bias query of the next search round: its surface forms
       (the sources' own names, most frequent first, at most 5) are the query terms. The new rows are
       appended to query_grid_terms.csv and query_grid.csv (search_round B, C, ...; later query ids,
       so the harvest stages run only them) and listed in snowball_round_<R>_terms.csv.
stats  The stopping rule: the share of construct keys named by included records first found in round
       R that were not named by the included records of earlier rounds. Another round follows when
       the share exceeds 5%.

Usage:
  python 15_snowball_queries.py --stage 24_taxonomy_review_round3 build --round B [--min-records 1]
  python 15_snowball_queries.py --stage 24_taxonomy_review_round3 stats --round B
  python 15_snowball_queries.py --stage 24_taxonomy_review_round3 build --round B --dry-run \\
         --source-stage 21_taxonomy_review_round2 --out FILE      (preview on another round's extraction)
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import OUT, ROOT, STAGES_DIR, now_iso, read_jsonl  # noqa: E402
from construct_names import generic_keys, key, label  # noqa: E402

STOP_SHARE = 0.05


def _grid_module():
    spec = importlib.util.spec_from_file_location("grid01", Path(__file__).with_name("01_query_grid.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def searched_keys() -> dict[str, str]:
    """Key -> search round of every term already in the grid."""
    out: dict[str, str] = {}
    for row in csv.DictReader(open(OUT / "query_grid_terms.csv")):
        for t in row["terms"].split(" | "):
            out.setdefault(key(t), row.get("search_round") or "A")
    return out


def included_mentions(stage_out: Path) -> pd.DataFrame:
    el = pd.read_csv(stage_out / "eligibility_log.csv", dtype=str, keep_default_na=False)
    inc = set(el.loc[el.decision == "include", "record_id"])
    rows = []
    for r in read_jsonl(stage_out / "extraction.jsonl"):
        if r.get("status") != "ok" or r["record_id"] not in inc:
            continue
        for c in r.get("constructs", []):
            if c.get("verified"):
                rows.append({"record_id": r["record_id"], "name": label(c["name"]), "key": key(c["name"])})
    return pd.DataFrame(rows, columns=["record_id", "name", "key"])


def build(args) -> None:
    src_out = (STAGES_DIR / args.source_stage / "outputs") if args.source_stage else OUT
    m = included_mentions(src_out)
    m = m[m.key != ""]
    excluded = set()
    if args.exclude:
        excluded = {key(r["name"]) for r in csv.DictReader(open(args.exclude))}
    searched = searched_keys()
    generic = generic_keys()
    grid_terms = list(csv.DictReader(open(OUT / "query_grid_terms.csv")))
    if any((r.get("search_round") or "A") == args.round for r in grid_terms) and not args.dry_run:
        raise SystemExit(f"query_grid_terms.csv already has round {args.round} terms; nothing appended.")
    rows = []
    for k, sub in m.groupby("key"):
        if k in searched or k in excluded or k in generic:
            continue
        n_rec = sub.record_id.nunique()
        if n_rec < args.min_records:
            continue
        # Surface forms as query terms; characters with a meaning in the search syntax are removed.
        forms = [re.sub(r"\s+", " ", re.sub(r'["()\[\]{}:*?|+]', " ", n)).strip()
                 for n, _ in Counter(sub.name).most_common()]
        forms = [f for f in dict.fromkeys(forms) if len(f) >= 3]
        if not forms:
            continue
        rows.append({"key": k, "head_term": forms[0], "query_terms": " | ".join(forms[:5]),
                     "surface_names": " | ".join(forms), "n_records": n_rec, "n_mentions": len(sub)})
    new = pd.DataFrame(rows, columns=["key", "head_term", "query_terms", "surface_names", "n_records", "n_mentions"])
    new = new.sort_values(["n_records", "key"], ascending=[False, True])
    summary = {"generated": now_iso(), "round": args.round,
               "source": str(src_out.relative_to(ROOT)) if src_out.is_relative_to(ROOT) else str(src_out),
               "included_records": int(m.record_id.nunique()), "verified_mentions": int(len(m)),
               "distinct_keys": int(m.key.nunique()),
               "keys_already_searched": int(m.loc[m.key.isin(searched), "key"].nunique()),
               "keys_excluded_as_not_a_construct": int(len(set(m.key) & excluded)),
               "keys_dropped_as_generic": int(len((set(m.key) & generic) - set(searched))),
               "new_query_terms": int(len(new)), "min_records": args.min_records}
    if args.dry_run:
        out = Path(args.out) if args.out else OUT / f"snowball_round_{args.round}_preview.csv"
        new.to_csv(out, index=False)
        out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))
        return
    new.to_csv(OUT / f"snowball_round_{args.round}_terms.csv", index=False)
    g01 = _grid_module()
    bqs = [{"bias_id": f"S:{r.head_term}", "source": "snowball", "leaf": "", "terms": r.query_terms.split(" | "),
            "catalogue": f"extracted in round {chr(ord(args.round) - 1)}", "search_round": args.round}
           for r in new.itertuples(index=False)]
    grid_rows = list(csv.DictReader(open(OUT / "query_grid.csv")))
    start = max(int(g["query_id"][1:]) for g in grid_rows) + 1
    g01.write_terms(bqs, OUT / "query_grid_terms.csv", bottom_up=True, mode="a")
    grid = g01.grid_bottom_up(bqs, start=start, search_round=args.round)
    g01.write_grid(grid, OUT / "query_grid.csv", g01.GRID_COLS_BOTTOM_UP, mode="a")
    summary["grid_rows_added"] = dict(Counter(g["database"] for g in grid))
    summary["first_query_id"] = f"Q{start:05d}"
    (OUT / f"snowball_round_{args.round}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print("next: vocab and harvest stages 02 to 05, then 06, 07, 08, 14 (new batches only), agents, ingest, "
          f"then `15_snowball_queries.py stats --round {args.round}`")


def stats(args) -> None:
    rec = pd.read_csv(OUT / "records.csv.gz", dtype=str, keep_default_na=False, usecols=["record_id", "search_rounds"])
    first = {r.record_id: sorted([x.strip() for x in r.search_rounds.split(";") if x.strip()] or ["A"])[0]
             for r in rec.itertuples(index=False)}
    m = included_mentions(OUT)
    m["first_round"] = m.record_id.map(first).fillna("A")
    by_round = defaultdict(set)
    for r in m.itertuples(index=False):
        by_round[r.first_round].add(r.key)
    earlier = set().union(*[v for k, v in by_round.items() if k < args.round]) if by_round else set()
    this = by_round.get(args.round, set())
    new_keys = sorted(this - earlier)
    share = len(new_keys) / len(earlier) if earlier else float("nan")
    out = {"generated": now_iso(), "round": args.round, "keys_before_round": len(earlier),
           "keys_in_round_records": len(this), "new_keys": len(new_keys), "new_share": round(share, 4),
           "stop_rule": f"another round when the share exceeds {STOP_SHARE:.0%}",
           "another_round": bool(share > STOP_SHARE), "new_key_examples": new_keys[:60]}
    (OUT / f"snowball_round_{args.round}_stats.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--round", required=True, help="search round to create, e.g. B")
    b.add_argument("--min-records", type=int, default=1)
    b.add_argument("--exclude", default="", help="CSV with a column 'name': names adjudicated as not a construct")
    b.add_argument("--dry-run", action="store_true")
    b.add_argument("--source-stage", default="", help="read the extraction of another stage (preview only)")
    b.add_argument("--out", default="")
    s = sub.add_parser("stats")
    s.add_argument("--round", required=True)
    args = ap.parse_args()
    if args.cmd == "build" and args.source_stage and not args.dry_run:
        raise SystemExit("--source-stage is for previews only (use --dry-run)")
    {"build": build, "stats": stats}[args.cmd](args)


if __name__ == "__main__":
    main()
