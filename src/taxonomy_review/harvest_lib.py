"""Resumable grid harvesting shared by the Europe PMC, Crossref and Semantic Scholar stages.

Each executed query appends one row to outputs/query_log_<db>.csv and its records (tagged
with the query id) to outputs/raw/<db>/records.jsonl. A rerun skips queries already logged
with status ok, so an interrupted harvest resumes where it stopped.

Bottom-up rounds (round 3) log three more columns: search_round, run_date (the date the query was
executed) and reused_from. A query that is identical to one executed with status ok in the round
named by common.ROUND_CFG["reuse_from"] (same database, query string and cap) is not sent again:
its records are copied from that round's raw file under the new query id, and the row is logged
with the original run date and the original query id in reused_from.
"""

from __future__ import annotations

import csv
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

from common import BOTTOM_UP, OUT, RAW, ROUND_CFG, STAGES_DIR

LOG_COLS = ["query_id", "database", "bias_id", "bias_source", "context", "cap", "hits_reported",
            "retrieved", "status", "query"]
LOG_COLS_BOTTOM_UP = LOG_COLS + ["search_round", "run_date", "reused_from"]


class GridHarvest:
    def __init__(self, db: str) -> None:
        self.db = db
        self.log_path = OUT / f"query_log_{db}.csv"
        self.rec_path = RAW / db / "records.jsonl"
        self.rec_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.done: set[str] = set()
        if self.log_path.exists():
            with open(self.log_path, newline="") as fh:
                reader = csv.DictReader(fh)
                self.cols = list(reader.fieldnames or LOG_COLS)
                for r in reader:
                    if r["status"] == "ok":
                        self.done.add(r["query_id"])
        else:
            self.cols = LOG_COLS_BOTTOM_UP if BOTTOM_UP else LOG_COLS
            with open(self.log_path, "w", newline="") as fh:
                csv.writer(fh).writerow(self.cols)

    def grid(self) -> list[dict]:
        return [g for g in csv.DictReader(open(OUT / "query_grid.csv")) if g["database"] == self.db]

    def record(self, g: dict, hits: int | None, records: list[dict], status: str,
               run_date: str | None = None, reused_from: str = "") -> None:
        with self.lock:
            if status == "ok":
                with open(self.rec_path, "a", encoding="utf-8") as fh:
                    for rec in records:
                        rec["_query_id"] = g["query_id"]
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            row = {"query_id": g["query_id"], "database": self.db, "bias_id": g["bias_id"],
                   "bias_source": g["bias_source"], "context": g["context"], "cap": g["cap"],
                   "hits_reported": "" if hits is None else hits, "retrieved": len(records), "status": status,
                   "query": g["query"], "search_round": g.get("search_round", ""),
                   "run_date": run_date or time.strftime("%Y-%m-%d"), "reused_from": reused_from}
            with open(self.log_path, "a", newline="") as fh:
                csv.writer(fh).writerow([row.get(c, "") for c in self.cols])
            if status == "ok":
                self.done.add(g["query_id"])

    def reuse_previous_round(self) -> int:
        """Copy the results of identical queries of the previous round (bottom-up rounds only)."""
        prev = ROUND_CFG.get("reuse_from")
        if not BOTTOM_UP or not prev:
            return 0
        prev_out = STAGES_DIR / prev / "outputs"
        prev_log = prev_out / f"query_log_{self.db}.csv"
        prev_raw = prev_out / "raw" / self.db / "records.jsonl"
        if not prev_log.exists() or not prev_raw.exists():
            return 0
        ok: dict[tuple[str, str], dict] = {}
        for r in csv.DictReader(open(prev_log, newline="")):
            if r["status"] == "ok":
                ok[(r["query"], str(r["cap"]))] = r
        todo = [(g, ok[(g["query"], str(g["cap"]))]) for g in self.grid()
                if g["query_id"] not in self.done and (g["query"], str(g["cap"])) in ok]
        if not todo:
            return 0
        need = {p["query_id"] for _, p in todo}
        recs: dict[str, list[dict]] = {q: [] for q in need}
        seen: set[str] = set()
        with open(prev_raw, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                qid = r.get("_query_id")
                if qid in need:
                    key = json.dumps(r, sort_keys=True)
                    if key in seen:      # an interrupted run may have appended a query's records twice
                        continue
                    seen.add(key)
                    recs[qid].append(r)
        run_date = ROUND_CFG.get("reuse_run_date", "")
        for g, p in todo:
            copies = [{**r, "_reused_from": p["query_id"]} for r in recs[p["query_id"]]]
            hits = int(p["hits_reported"]) if str(p.get("hits_reported", "")).strip() else None
            self.record(g, hits, copies, "ok", run_date=run_date, reused_from=p["query_id"])
        print(f"[{self.db}] {len(todo)} identical queries reused from {prev} (run {run_date})", flush=True)
        return len(todo)

    def run(self, fetch: Callable[[dict], tuple[int | None, list[dict], str]], workers: int = 1,
            report_every: int = 100) -> None:
        self.reuse_previous_round()
        todo = [g for g in self.grid() if g["query_id"] not in self.done]
        print(f"[{self.db}] {len(todo)} queries to run ({len(self.done)} already done)", flush=True)
        n = 0
        if workers <= 1:
            for g in todo:
                hits, recs, status = fetch(g)
                self.record(g, hits, recs, status)
                n += 1
                if n % report_every == 0:
                    print(f"[{self.db}] {n}/{len(todo)}", flush=True)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(fetch, g): g for g in todo}
                for fut in as_completed(futs):
                    g = futs[fut]
                    try:
                        hits, recs, status = fut.result()
                    except Exception as exc:  # noqa: BLE001 - logged and retried on rerun
                        hits, recs, status = None, [], f"error:{type(exc).__name__}"
                    self.record(g, hits, recs, status)
                    n += 1
                    if n % report_every == 0:
                        print(f"[{self.db}] {n}/{len(todo)}", flush=True)
        print(f"[{self.db}] finished", flush=True)
