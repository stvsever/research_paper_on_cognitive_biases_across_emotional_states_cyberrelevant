"""Supplementary harvest for taxonomy leaves added after the main harvest.

Runs only the leaf-level recall layer of Stage 18.1 for a list of new leaves,
through the same sources and with the same emotion and design blocks, and passes
the records it adds through the unchanged downstream steps:

  1. the term file is validated and stored in lexicons/leaf_supplements/<tag>.json,
     so the screening matcher (R0 lexicon alignment) also knows the new leaves;
  2. harvest phase leaf_supplement_<tag>: Europe PMC title/abstract blocks of 6 to 10
     terms (leaf label, synonyms, plural variants) AND the emotion block AND the
     design block; Crossref one relevance query per term with the anchor "emotion";
     one raw file, one query log with hit counts, one summary with the run date;
  3. Stage 18.2 deduplicates the new phase against everything harvested before
     (record ids are content-addressed, so existing records keep their ids);
  4. Stage 18.3 screens the union with the same rules (now including the new terms);
  5. Stage 18.4 fetches full text (resumable: only records never attempted are
     fetched), Stage 18.5 rebuilds the packets, and _build_extraction_batches.py
     --supplement <tag> prefilters the records that are in no batch yet and writes
     them to extra batches batch_s<tag>_XXX.jsonl.

Term file (JSON): a list of
  {"leaf": "new_leaf_key", "family": "<one of the 11 family keys>",
   "label": "readable leaf name", "synonyms": ["alias one", "alias two"]}

Usage
-----
python3 src/meta_analysis/_supplementary_leaf_harvest.py --terms new_leaves.json --tag 20261216 --dry-run
python3 src/meta_analysis/_supplementary_leaf_harvest.py --terms new_leaves.json --tag 20261216
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ma_lib", _HERE / "_lib.py")
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)
_spec1 = importlib.util.spec_from_file_location("ma_harvest", _HERE / "01_harvest_records.py")
h1 = importlib.util.module_from_spec(_spec1)
_spec1.loader.exec_module(h1)
lt = h1.leaf_terms
PY = sys.executable


def load_terms(path: Path) -> list[dict]:
    entries = json.loads(path.read_text())
    fams = {f for f, _c, _l in lt.taxonomy_leaves()}
    problems = []
    for e in entries:
        if not re.fullmatch(r"[a-z0-9_]+", str(e.get("leaf", ""))):
            problems.append(f"bad leaf key {e.get('leaf')!r}")
        if e.get("family") not in fams:
            problems.append(f"{e.get('leaf')}: unknown family {e.get('family')!r}")
    if problems:
        raise SystemExit("term file rejected:\n  " + "\n  ".join(problems))
    return entries


def queries(entries: list[dict]) -> tuple[list[dict], list[dict]]:
    """(Europe PMC block queries, Crossref per-term queries) for the new leaves."""
    units = [(e["leaf"], lt.supplement_forms(e)) for e in entries]
    known = {f for forms in lt.leaf_forms().values() for f in forms}
    units = [(leaf, [f for f in forms if f not in known]) for leaf, forms in units]
    units = [(leaf, forms) for leaf, forms in units if forms]
    blocks = lt._pack(units) if units else []
    eb = h1.emotion_block()
    ep, cr = [], []
    for i, b in enumerate(blocks, 1):
        bpart = " OR ".join(h1._q(t) for t in b["terms"])
        ep.append({"qid": f"sup{i:03d}", "label": "leaf_supplement", "emotion_group": "all_emotion_terms",
                   "block_id": f"supplement:{i:02d}", "block_leaves": "|".join(b["labels"]),
                   "query": f"TITLE_ABS:({bpart}) AND TITLE_ABS:({eb}) AND TITLE_ABS:({h1.DESIGN_BLOCK})"})
    plurals = set(lt._PLURAL.values())
    seen = set()
    for leaf, forms in units:
        for t in forms:
            w = t.split()
            if (len(w) >= 2 and w[-1] in plurals) or t in seen:
                continue
            seen.add(t)
            cr.append({"qid": f"supcr{len(cr) + 1:03d}", "label": "leaf_supplement", "emotion_group": "anchor_emotion",
                       "block_id": leaf, "block_leaves": leaf, "query": f"{t} {h1.CROSSREF_LEAF_ANCHOR}"})
    return ep, cr


def run(cmd: list[str]) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] $ {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=lib.ROOT).returncode
    if rc != 0:
        raise SystemExit(f"step failed (exit {rc}): {' '.join(cmd)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--terms", required=True, help="JSON list of new leaves (see the module docstring)")
    ap.add_argument("--tag", required=True, help="short label, for example the run date 20261216")
    ap.add_argument("--run-date", default=dt.date.today().isoformat())
    ap.add_argument("--leaf-epmc-cap", type=int, default=2000)
    ap.add_argument("--leaf-crossref-rows", type=int, default=50)
    ap.add_argument("--epmc-workers", type=int, default=8)
    ap.add_argument("--batch-tokens", type=int, default=60000)
    ap.add_argument("--dry-run", action="store_true", help="validate the terms and print the queries only")
    args = ap.parse_args()
    tag = re.sub(r"[^A-Za-z0-9]+", "", args.tag)
    entries = load_terms(Path(args.terms))
    ep, cr = queries(entries)
    print(f"{len(entries)} new leaves -> {len(ep)} Europe PMC block queries, {len(cr)} Crossref queries")
    if args.dry_run:
        for q in ep:
            print(q["qid"], q["block_leaves"], "|", q["query"][:160], "...")
        for q in cr:
            print(q["qid"], "|", q["query"])
        return

    lt.SUPPLEMENT_DIR.mkdir(parents=True, exist_ok=True)
    (lt.SUPPLEMENT_DIR / f"{tag}.json").write_text(json.dumps(entries, indent=1))

    phase = f"leaf_supplement_{tag}"
    rd = args.run_date
    full_bound = f"FIRST_PDATE:[* TO {rd}]"
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.epmc_workers) as pool:
        metas = list(pool.map(lambda it: h1._epmc_task(phase, it, f"({it['query']}) AND HAS_ABSTRACT:Y AND {full_bound}",
                                                       args.leaf_epmc_cap, None, 0, rd), ep))
    for it in cr:  # Crossref public pool: one request at a time
        metas.append(h1._crossref_task(phase, it, it["query"], args.leaf_crossref_rows,
                                       f"until-pub-date:{rd},has-abstract:true", "full", rd, ""))
    failed = [m for m in metas if m.get("status") not in ("ok", "partial")]
    if failed:
        print(f"{len(failed)} queries failed; re-run the same command to retry them (results are cached)")
    settings = {"run_date": rd, "tag": tag, "n_new_leaves": len(entries), "leaf_epmc_cap": args.leaf_epmc_cap,
                "leaf_crossref_rows": args.leaf_crossref_rows, "user_agent": lib.USER_AGENT,
                "emotion_block_leaf_layer": h1.emotion_block(), "design_block_leaf_layer": h1.DESIGN_BLOCK}
    h1.assemble(phase, rd, settings, round(time.time() - t0, 1))

    screened = lib.OUT / "03_records_screened.parquet"
    before = set(pd.read_parquet(screened, columns=["record_id"])["record_id"]) if screened.exists() else set()
    run([PY, "-u", "src/meta_analysis/02_deduplicate_records.py"])
    run([PY, "-u", "src/meta_analysis/03_screen_title_abstract.py"])
    after = pd.read_parquet(screened, columns=["record_id", "screen_decision"])
    new = after[~after["record_id"].isin(before)]
    summ = {"phase": phase, "run_date": rd, "n_new_unique_records": int(len(new)),
            "n_new_included": int((new["screen_decision"] == "include").sum())}
    lib.save_json(summ, f"01_supplement_summary_{tag}.json")
    print(json.dumps(summ, indent=2), flush=True)
    run([PY, "-u", "src/meta_analysis/04_acquire_fulltext.py", "--workers", "24"])
    run([PY, "-u", "src/meta_analysis/05_build_evidence_packets.py"])
    run([PY, "-u", "src/meta_analysis/_build_extraction_batches.py", "--supplement", tag,
         "--batch-tokens", str(args.batch_tokens)])


if __name__ == "__main__":
    main()
