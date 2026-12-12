"""Shared engine of the rescoring stages (Stage 22 full rescore, Stage 23 leaf-level ECBSS).

Factored out of src/reliability/06_full_rescore.py without a change in behaviour. It holds what a
paid rescoring stage needs, independent of the instrument:

  * Spend: one spend tracker per process; in a full run every call is appended to a ledger on
    disk, so the cap holds over restarts;
  * call(): one chat completion through a pinned OpenRouter endpoint (no fallbacks, no data
    collection, max_price ceiling), optionally with top-20 log-probabilities;
  * the retry ladder (_attempts, retry) with a run-wide stop on exhausted credits, a key limit,
    the account reserve or Ctrl-C;
  * Job: one part of a run with a per-item JSONL cache, so a stopped run resumes without paying
    twice;
  * Dashboard and execute(): models in parallel, each with its own pools, three passes over items
    that still failed, live terminal progress;
  * live endpoint prices (free OpenRouter endpoints) and the account balance check.

Instrument code (prompts, parsing, readout, assembly) stays in the stage scripts.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter

URL = "https://openrouter.ai/api/v1/chat/completions"
UA = {"User-Agent": "cbias-full-rescore/1.0"}


# ── spend tracking ───────────────────────────────────────────────────────────

class Spend:
    """One spend tracker for the stage. In a full run every call is also appended to a ledger on
    disk, so the spend of earlier, interrupted runs counts towards the cap after a restart."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.total = 0.0
        self.prior = 0.0
        self.calls = 0
        self.by: dict[tuple[str, str], dict] = {}
        self.cap: float | None = None
        self.ledger: Path | None = None

    def _bucket(self, key: str, task: str) -> dict:
        return self.by.setdefault((key, task), {"calls": 0, "prompt": 0, "completion": 0, "reasoning": 0, "usd": 0.0})

    def load_ledger(self, path: Path) -> None:
        self.ledger = path
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                b = self._bucket(r["model"], r["task"])
                b["calls"] += 1
                for f in ("prompt", "completion", "reasoning"):
                    b[f] += int(r.get(f) or 0)
                b["usd"] += float(r.get("usd") or 0.0)
                self.prior += float(r.get("usd") or 0.0)
        self.total = self.prior

    def add(self, key: str, task: str, usage: dict) -> None:
        det = usage.get("completion_tokens_details") or {}
        pt, ct = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
        rt, usd = int(det.get("reasoning_tokens") or 0), float(usage.get("cost") or 0.0)
        with self.lock:
            b = self._bucket(key, task)
            b["calls"] += 1
            b["prompt"] += pt
            b["completion"] += ct
            b["reasoning"] += rt
            b["usd"] += usd
            self.total += usd
            self.calls += 1
            if self.ledger is not None:
                with self.ledger.open("a") as fh:
                    fh.write(json.dumps({"t": round(time.time(), 1), "model": key, "task": task, "usd": usd,
                                         "prompt": pt, "completion": ct, "reasoning": rt}) + "\n")

    def over(self) -> bool:
        return self.cap is not None and self.total >= self.cap

    def model_usd(self, key: str) -> float:
        with self.lock:
            return sum(v["usd"] for (k, _), v in self.by.items() if k == key)

    def table(self) -> list[dict]:
        with self.lock:
            return [{"model": k, "task": t, **v} for (k, t), v in sorted(self.by.items())]


SPEND = Spend()


def _api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set (export it, or pass --key-file)")
    return key


def load_key_file(path: str) -> None:
    """Read OPENROUTER_API_KEY from an env file into the environment (the value is never printed)."""
    for line in Path(os.path.expanduser(path)).read_text().splitlines():
        if line.strip().startswith("OPENROUTER_API_KEY="):
            os.environ["OPENROUTER_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")


def _provider(ep: dict) -> dict:
    p = {"only": [ep["provider"]], "allow_fallbacks": False, "data_collection": "deny",
         "require_parameters": True,
         "max_price": {"prompt": round(ep["prompt_usd_m"] * 1.02 + 1e-4, 6),
                       "completion": round(ep["completion_usd_m"] * 1.02 + 1e-4, 6)}}
    if ep.get("quantizations"):
        p["quantizations"] = list(ep["quantizations"])
    return p


_SESSION = requests.Session()
_SESSION.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=256))
STOP = threading.Event()          # set on Ctrl-C, exhausted credits, or the account reserve
STOP_WHY = [""]
RETRIES: dict[str, int] = {}      # per model: attempts that failed and were retried
LAST_ERR: dict[str, str] = {}     # per model: the latest error message


class Stopped(Exception):
    """The run is stopping (cap, reserve, credits or Ctrl-C); no new request is issued."""


def call(m: dict, task: str, ep: dict, system: str, user: str, *, max_tokens: int,
         temperature: float | None, reasoning: dict | None, logprobs: bool = False,
         timeout: int = 120) -> dict:
    """One chat completion through a pinned endpoint; returns the response body."""
    if STOP.is_set() or SPEND.over():
        raise Stopped(STOP_WHY[0] or "spend cap reached")
    payload: dict = {"model": m["model"],
                     "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                     "max_tokens": max_tokens, "response_format": {"type": "json_object"},
                     "provider": _provider(ep), "usage": {"include": True}}
    if temperature is not None:
        payload["temperature"] = temperature
    if ep.get("service_tier"):
        payload["service_tier"] = ep["service_tier"]  # tier rows (flex) need an explicit opt-in
    if reasoning is not None:
        payload["reasoning"] = reasoning
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 20
    r = _SESSION.post(URL, headers={"Authorization": f"Bearer {_api_key()}", **UA}, json=payload, timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:240]}")
    body = r.json()
    if "error" in body:
        raise RuntimeError(str(body["error"])[:240])
    SPEND.add(m["key"], task, body.get("usage") or {})
    return body


def _answer_tokens(body: dict) -> list[dict]:
    """Log-probability tokens of the answer only (after a </think> block, when a model reasons)."""
    toks = (body["choices"][0].get("logprobs") or {}).get("content") or []
    cut = max((i for i, t in enumerate(toks) if "</think>" in str(t.get("token", ""))), default=-1)
    return toks[cut + 1:]


def _content(body: dict) -> str:
    return body["choices"][0]["message"].get("content") or ""


def _json(body: dict) -> dict:
    txt = _content(body).strip()
    if txt.startswith("```"):
        txt = txt.strip("`").split("\n", 1)[-1]
    i, j = txt.find("{"), txt.rfind("}")
    return json.loads(txt[i:j + 1])


def _attempts(key: str, fn, tries: int = 6):
    """Run fn on the retry ladder (jitter; rate limits and server errors back off longer) and
    return its result, or raise the last error. Exhausted credits or a key limit stop the run."""
    msg = ""
    for a in range(tries):
        if STOP.is_set() or SPEND.over():
            raise Stopped(STOP_WHY[0] or "spend cap reached")
        try:
            return fn()
        except Stopped:
            raise
        except Exception as exc:  # noqa: BLE001 - explicit retry ladder
            msg = f"{type(exc).__name__}: {exc}"[:240]
            if "HTTP 402" in msg or ("HTTP 403" in msg and "limit" in msg.lower()):
                STOP_WHY[0] = "OpenRouter refused the request (credits or key limit): " + msg[:140]
                STOP.set()
                raise Stopped(STOP_WHY[0]) from exc
            RETRIES[key] = RETRIES.get(key, 0) + 1
            LAST_ERR[key] = msg
            if a < tries - 1:
                slow = any(c in msg for c in ("429", "502", "503", "504", "Timeout", "timed out"))
                time.sleep((4.0 if slow else 1.5) * 2 ** min(a, 4) * (0.75 + 0.5 * np.random.random()))
    raise RuntimeError(msg)


def retry(fn, tries: int = 6, key: str = "-") -> dict:
    """Item-level wrapper: the result of fn, or a row whose status names the failure."""
    try:
        return _attempts(key, fn, tries)
    except Stopped as exc:
        return {"status": f"stopped: {exc}"}
    except Exception as exc:  # noqa: BLE001
        return {"status": f"error: {str(exc)[:200]}"}


def sign_conditioned(vals: list[int]) -> tuple[float, list[int]]:
    """Sampling analogue of the readout: the modal sign, times the mean magnitude of the samples
    with that sign (the readout keeps the stated sign and averages the magnitude distribution at
    that sign; a stated 0 carries no minus sign, so zero counts with the non-negative side).
    Returns the value and the samples on the chosen side."""
    pos, neg = [v for v in vals if v >= 0], [v for v in vals if v < 0]
    side = pos if len(pos) > len(neg) else neg if len(neg) > len(pos) else (pos if sum(vals) >= 0 else neg)
    return (float(np.mean(side)) if side else 0.0), side


# ── parallel helper ──────────────────────────────────────────────────────────

def par(tasks, worker, label, workers: int):
    out, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(worker, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            out.append(f.result())
            if i % 250 == 0 or i == len(tasks):
                print(f"    {label}: {i}/{len(tasks)} | {time.time()-t0:.0f}s | USD {SPEND.total:.4f}", flush=True)
    return out


# ── live prices ──────────────────────────────────────────────────────────────

def live_endpoints(model: str) -> list[dict]:
    r = requests.get(f"https://openrouter.ai/api/v1/models/{model}/endpoints", headers=UA, timeout=30)
    r.raise_for_status()
    return r.json()["data"]["endpoints"]


def match_endpoint(eps: list[dict], ep: dict) -> dict | None:
    """The cheapest live endpoint of the pinned provider (and quantization) within the price ceiling."""
    cands = []
    for e in eps:
        tag = str(e.get("tag") or "")
        if tag.split("/")[0] != ep["provider"]:
            continue
        if ep.get("quantizations") and e.get("quantization") not in ep["quantizations"]:
            continue
        pin, pout = float(e["pricing"]["prompt"]) * 1e6, float(e["pricing"]["completion"]) * 1e6
        cands.append({"tag": tag, "prompt_usd_m": pin, "completion_usd_m": pout,
                      "logprobs": "logprobs" in (e.get("supported_parameters") or []),
                      "within_ceiling": pin <= ep["prompt_usd_m"] * 1.02 + 1e-4 and pout <= ep["completion_usd_m"] * 1.02 + 1e-4})
    ok = [c for c in cands if c["within_ceiling"]] or cands
    return sorted(ok, key=lambda c: (c["prompt_usd_m"] + 4 * c["completion_usd_m"]))[0] if ok else None


# ── full run: per-item cache, models in parallel, live progress ─────────────

def _py(o):
    """JSON fallback for numpy scalars."""
    return o.item() if hasattr(o, "item") else str(o)


class Job:
    """One part of the run for one model (for example ECBSS, administration 1). Every finished
    item is appended to a JSONL cache at once, so a stopped run resumes without paying twice."""

    def __init__(self, m: dict, name: str, slug: str, items: list, fn, weight: int, pool: str, assemble, output: Path,
                 *, cache_root: Path):
        self.m, self.name, self.slug = m, name, slug
        self.items = items                 # [(item_id, payload)]
        self.fn, self.weight, self.pool = fn, weight, pool
        self.assemble_fn, self.output = assemble, output
        self.done: dict[str, dict] = {}
        self.failed: dict[str, str] = {}
        self.lock = threading.Lock()
        self.assembled = False
        self.cache = cache_root / m["key"] / "cache" / f"{slug}.jsonl"

    def load(self) -> None:
        ids = {i for i, _ in self.items}
        if self.cache.exists():
            for line in self.cache.read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:  # a line cut off by a hard stop
                    continue
                if row.get("_id") in ids:
                    self.done[row["_id"]] = row

    def record(self, iid: str, row: dict) -> None:
        with self.lock:
            if row.get("status") == "ok":
                self.cache.parent.mkdir(parents=True, exist_ok=True)
                with self.cache.open("a") as fh:
                    fh.write(json.dumps({"_id": iid, **row}, default=_py) + "\n")
                self.done[iid] = row
                self.failed.pop(iid, None)
            elif not str(row.get("status", "")).startswith("stopped"):
                self.failed[iid] = str(row.get("status"))

    @property
    def complete(self) -> bool:
        return len(self.done) >= len(self.items)

    def pending(self) -> list:
        return [(i, x) for i, x in self.items if i not in self.done]

    def rows(self) -> list[dict]:
        return [{k: v for k, v in self.done[i].items() if k != "_id"} for i, _ in self.items if i in self.done]

    def assemble(self) -> None:
        with self.lock:
            if self.done:
                self.output.parent.mkdir(parents=True, exist_ok=True)
                self.assemble_fn(self)
            self.assembled = self.complete


def _account() -> dict | None:
    """Account balance and key limit from OpenRouter (free endpoints)."""
    try:
        h = {"Authorization": f"Bearer {_api_key()}", **UA}
        c = _SESSION.get("https://openrouter.ai/api/v1/credits", headers=h, timeout=15).json()["data"]
        k = _SESSION.get("https://openrouter.ai/api/v1/key", headers=h, timeout=15).json()["data"]
        return {"balance": float(c["total_credits"]) - float(c["total_usage"]),
                "key_remaining": float(k["limit_remaining"]) if k.get("limit") is not None else None, "t": time.time()}
    except Exception:  # noqa: BLE001 - informative only
        return None


def account_cap(max_usd: float, reserve_usd: float) -> tuple[float, dict | None]:
    """The effective cap: the approved cap, the account balance minus the reserve, the key limit."""
    acct = _account()
    cap = max_usd
    if acct:
        cap = min(cap, SPEND.total + acct["balance"] - reserve_usd)
        if acct["key_remaining"] is not None:
            cap = min(cap, SPEND.total + acct["key_remaining"] - 0.10)
    return cap, acct


def _hms(sec: float | None) -> str:
    if sec is None or not math.isfinite(sec):
        return "-"
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


class Dashboard:
    """Live progress: one block per model, redrawn in a terminal, also written to progress.txt."""

    def __init__(self, models: list[dict], jobs: list[Job], max_usd: float, reserve: float, acct: dict | None,
                 *, title: str, out_dir: Path):
        self.models, self.jobs, self.max_usd, self.reserve, self.acct = models, jobs, max_usd, reserve, acct
        self.title, self.out_dir = title, out_dir
        self.t0, self.round, self.last_print = time.time(), 1, 0.0
        self.tty = sys.stdout.isatty()
        self.hist: dict[tuple[str, str], deque] = {}

    def _check_account(self) -> None:
        if self.acct is None or time.time() - self.acct["t"] < 120:
            return
        a = _account()
        if a is None:
            return
        self.acct = a
        if a["balance"] <= self.reserve + 0.10:
            STOP_WHY[0] = f"the account balance reached the reserve of USD {self.reserve:.2f}"
            STOP.set()
        if a["key_remaining"] is not None and a["key_remaining"] <= 0.10:
            STOP_WHY[0] = "the key limit is reached"
            STOP.set()

    def _eta(self, key: str, pool: str, js: list[Job], now: float) -> float | None:
        js = [j for j in js if j.pool == pool]
        tot = sum(len(j.items) * j.weight for j in js)
        done = sum(len(j.done) * j.weight for j in js)
        if done >= tot:
            return 0.0
        h = self.hist.setdefault((key, pool), deque())
        h.append((now, done))
        while len(h) > 2 and now - h[1][0] > 120:  # a window of about two minutes
            h.popleft()
        t_old, d_old = h[0]
        rate = (done - d_old) / (now - t_old) if now - t_old > 8 else 0.0
        return (tot - done) / rate if rate > 0 else None

    def text(self) -> str:
        now = time.time()
        L = [f"{self.title}   started {time.strftime('%H:%M', time.localtime(self.t0))}   "
             f"elapsed {_hms(now - self.t0)}   pass {self.round} of 3   {time.strftime('%H:%M:%S')}",
             f"spend USD {SPEND.total:6.2f}  (this run {SPEND.total - SPEND.prior:.2f}, earlier runs {SPEND.prior:.2f})   "
             f"cap USD {SPEND.cap:.2f}  (approved {self.max_usd:.2f}; keeps USD {self.reserve:.2f} on the account)"]
        if self.acct:
            kr = self.acct["key_remaining"]
            L.append(f"OpenRouter: account USD {self.acct['balance']:.2f} left, key limit USD "
                     f"{'-' if kr is None else f'{kr:.2f}'} left (checked {_hms(now - self.acct['t'])} ago)")
        L += ["", f"{'model':21s} {'progress':31s} {'calls':>17s} {'USD':>6s} {'ETA':>8s} {'retries':>8s} {'failed':>7s}",
              "-" * 104]
        all_tot = all_done = 0
        for m in self.models:
            js = [j for j in self.jobs if j.m is m]
            tot = sum(len(j.items) * j.weight for j in js)
            done = sum(len(j.done) * j.weight for j in js)
            all_tot, all_done = all_tot + tot, all_done + done
            etas = [self._eta(m["key"], pool, js, now) for pool in ("scoring", "forecasts")]
            eta = None if any(e is None for e in etas) else max(etas)
            frac = done / tot if tot else 1.0
            bar = "█" * int(round(frac * 22)) + "░" * (22 - int(round(frac * 22)))
            L.append(f"{m['label'][:21]:21s} {bar} {100 * frac:5.1f}%  {done:>8,}/{tot:<8,} {SPEND.model_usd(m['key']):6.2f} "
                     f"{('done' if frac >= 1 else _hms(eta)):>8s} {RETRIES.get(m['key'], 0):>8,} "
                     f"{sum(len(j.failed) for j in js):>7,}")
            act = [f"{j.name} {len(j.done):,}/{len(j.items):,}" for j in js if not j.complete]
            n_ok = sum(1 for j in js if j.complete)
            L.append(f"{'':21s} parts done {n_ok}/{len(js)}   " + ("now: " + " | ".join(act[:3]) if act else "finished"))
            if m["key"] in LAST_ERR and frac < 1:
                L.append(f"{'':21s} last retried error: {LAST_ERR[m['key']][:78]}")
        L += ["-" * 104, f"{'all models':21s} {100 * all_done / max(1, all_tot):5.1f}%   {all_done:,} of {all_tot:,} calls"]
        if STOP.is_set():
            L.append(f"STOPPING: {STOP_WHY[0]}")
        elif SPEND.over():
            L.append("STOPPING: the spend cap is reached")
        L.append("Ctrl-C stops safely: every finished item is cached; the same command resumes.")
        return "\n".join(L)

    def render(self, final: bool = False) -> None:
        self._check_account()
        txt = self.text()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "progress.txt").write_text(txt + "\n")
        if self.tty and not final:
            sys.stdout.write("\033[H\033[2J" + txt + "\n")
            sys.stdout.flush()
        elif final or time.time() - self.last_print >= 60:
            print(txt, flush=True)
            self.last_print = time.time()


def make_pools(models: list[dict], default_workers: int) -> dict[tuple[str, str], ThreadPoolExecutor]:
    """A scoring and a forecast pool per model (sizes from the model's `workers`)."""
    pools = {}
    for m in models:
        w = m.get("workers") or {}
        pools[(m["key"], "scoring")] = ThreadPoolExecutor(int(w.get("scoring", default_workers)))
        pools[(m["key"], "forecasts")] = ThreadPoolExecutor(int(w.get("forecasts", 12)))
    return pools


def execute(jobs: list[Job], dash: Dashboard, pools: dict[tuple[str, str], ThreadPoolExecutor]) -> None:
    """Run every pending item of every job on its model's pool: up to three passes (passes 2 and 3
    retry the items that failed every attempt of pass 1), the dashboard redrawn every 3 s, Ctrl-C
    cancels queued calls and lets calls in flight finish and be cached. Shuts the pools down."""

    def work(j: Job, iid: str, x) -> None:
        if STOP.is_set() or SPEND.over():
            return
        try:
            row = j.fn(x)
        except Exception as exc:  # noqa: BLE001 - a bug in one item must not stop the others
            row = {"status": f"error: {type(exc).__name__}: {exc}"[:200]}
            LAST_ERR[j.m["key"]] = row["status"]
        j.record(iid, row)
        if j.complete and not j.assembled:
            j.assemble()

    try:
        for rnd in range(1, 4):  # pass 2 and 3 retry the items that failed every attempt of pass 1
            dash.round = rnd
            futs = [pools[(j.m["key"], j.pool)].submit(work, j, i, x) for j in jobs for i, x in j.pending()]
            if not futs:
                break
            while True:
                _, not_done = wait(futs, timeout=3)
                dash.render()
                if not not_done:
                    break
            if STOP.is_set() or SPEND.over() or not any(j.failed for j in jobs):
                break
    except KeyboardInterrupt:
        STOP_WHY[0] = "stopped with Ctrl-C"
        STOP.set()
        print("\nStopping: queued calls are cancelled, calls in flight finish and are cached (Ctrl-C again quits at once).",
              flush=True)
        try:
            for pool in pools.values():
                pool.shutdown(wait=False, cancel_futures=True)
            for pool in pools.values():
                pool.shutdown(wait=True)
        except KeyboardInterrupt:
            os._exit(130)
    for pool in pools.values():
        pool.shutdown(wait=True, cancel_futures=True)
