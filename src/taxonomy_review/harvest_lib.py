"""Resumable grid harvesting shared by the Europe PMC, Crossref and Semantic Scholar stages.

Each executed query appends one row to outputs/query_log_<db>.csv and its records (tagged
with the query id) to outputs/raw/<db>/records.jsonl. A rerun skips queries already logged
with status ok, so an interrupted harvest resumes where it stopped.
"""

from __future__ import annotations

import csv
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

from common import OUT, RAW

LOG_COLS = ["query_id", "database", "bias_id", "bias_source", "context", "cap", "hits_reported",
            "retrieved", "status", "query"]


class GridHarvest:
    def __init__(self, db: str) -> None:
        self.db = db
        self.log_path = OUT / f"query_log_{db}.csv"
        self.rec_path = RAW / db / "records.jsonl"
        self.rec_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.done: set[str] = set()
        if self.log_path.exists():
            for r in csv.DictReader(open(self.log_path)):
                if r["status"] == "ok":
                    self.done.add(r["query_id"])
        else:
            with open(self.log_path, "w", newline="") as fh:
                csv.writer(fh).writerow(LOG_COLS)

    def grid(self) -> list[dict]:
        return [g for g in csv.DictReader(open(OUT / "query_grid.csv")) if g["database"] == self.db]

    def record(self, g: dict, hits: int | None, records: list[dict], status: str) -> None:
        with self.lock:
            if status == "ok":
                with open(self.rec_path, "a", encoding="utf-8") as fh:
                    for rec in records:
                        rec["_query_id"] = g["query_id"]
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            with open(self.log_path, "a", newline="") as fh:
                csv.writer(fh).writerow([g["query_id"], self.db, g["bias_id"], g["bias_source"], g["context"],
                                         g["cap"], "" if hits is None else hits, len(records), status, g["query"]])
            if status == "ok":
                self.done.add(g["query_id"])

    def run(self, fetch: Callable[[dict], tuple[int | None, list[dict], str]], workers: int = 1,
            report_every: int = 100) -> None:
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
