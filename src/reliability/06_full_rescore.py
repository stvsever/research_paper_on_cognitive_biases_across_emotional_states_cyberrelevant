"""Stage 22 - full rescoring with the five-model set (plan, smoke test, run).

    python3 src/reliability/06_full_rescore.py plan                       # live prices, cost table; no paid call
    python3 src/reliability/06_full_rescore.py smoke --max-usd 0.10       # a few real calls per model and task
    python3 src/reliability/06_full_rescore.py run --max-usd 25 [--only v41flash,glm] [--parts scoring,forecasts]

Configuration: config/full_rescore.yaml. Outputs: src/review_stages/22_full_rescore/.

Resolution. Every ECBSS cell and every component rating is an expectation over the model's
answer distribution, not a rounded integer:
  * readout = logprob: one call at temperature 0 with top-20 log-probabilities; the value is the
    stated sign times the probability-weighted mean magnitude of the value token
    (src/cbias/scoring/probability_weighted.py, instrument v2);
  * readout = sample_mean: k independent samples of the same call, averaged (for endpoints that
    return no log-probabilities). The k stated values are stored beside the mean.
The prompts are the unchanged v1 instrument for every model.

Spend control: one tracker over all calls; no request is issued once --max-usd is reached, and
every part resumes from what is already on disk.
"""

from __future__ import annotations

import argparse
import importlib.util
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
import pandas as pd
import requests
import yaml
from requests.adapters import HTTPAdapter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/reliability"))

import _lib as rl  # noqa: E402
from cbias.scoring import probability_weighted as pw  # noqa: E402

CFG = yaml.safe_load((ROOT / "config/full_rescore.yaml").read_text())
STAGE = ROOT / "src/review_stages/22_full_rescore"
OUT, PLAN, SMOKE = STAGE / "outputs", STAGE / "plan", STAGE / "smoke"
URL = "https://openrouter.ai/api/v1/chat/completions"
DIMS = rl.DIMS
FAMS = list(rl.BIAS_FAMILY_DESCRIPTIONS)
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


# ── instrument: one ECBSS cell, one V-A-C-U-S rating, one family profile ─────

def _ecbss_prompt(e: str, fk: str) -> str:
    return rl.ECBSS_USER_TEMPLATE.format(emotion=e, family_name=fk.replace("_", " ").title(),
                                         family_description=rl.BIAS_FAMILY_DESCRIPTIONS[fk][:600])


def score_cell(m: dict, e: str, fk: str, force_sample: dict | None = None) -> dict:
    sc = dict(m["scoring"])
    if force_sample:  # estimator check: the primary scored by k samples instead of the readout
        sc.update({"readout": "sample_mean", "k": force_sample["k"], "temperature": force_sample["temperature"],
                   "max_tokens": 200})
    base = {"emotion": e, "family_key": fk}

    def logprob():
        body = call(m, "ecbss", sc["endpoint"], rl.ECBSS_SYSTEM_PROMPT, _ecbss_prompt(e, fk),
                    max_tokens=int(sc.get("max_tokens", 16)), temperature=sc.get("temperature", 0.0),
                    reasoning=sc.get("reasoning"), logprobs=True)
        toks = _answer_tokens(body)
        vals = pw.read_values(toks, "ecbss")
        if not vals:
            raise ValueError("no ecbss value in the token stream")
        v = vals[0]
        return {**base, "ecbss": max(-1000.0, min(1000.0, v["value"])), "ecbss_stated": v["stated"],
                "p_sign": v["p_sign"], "p_mode": v["p_mode"], "n_candidates": v["n_candidates"],
                "provider": body.get("provider"), "status": "ok"}

    def sample():
        k = int(sc.get("k", 5))

        def draw():  # one paid sample; retried on its own, so a failure never repeats the others
            b = call(m, "estimator_check" if force_sample else "ecbss", sc["endpoint"], rl.ECBSS_SYSTEM_PROMPT,
                     _ecbss_prompt(e, fk), max_tokens=int(sc.get("max_tokens", 200)),
                     temperature=sc.get("temperature"), reasoning=sc.get("reasoning"))
            return int(np.clip(int(_json(b)["ecbss"]), -1000, 1000)), b
        vals = []
        for _ in range(k):
            v, body = _attempts(m["key"], draw)
            vals.append(v)
        # Analogue of the readout: the modal sign, times the mean magnitude of the samples with that sign
        # (the readout keeps the stated sign and averages the magnitude distribution at that sign; a stated
        # 0 carries no minus sign, so zero counts with the non-negative side).
        pos, neg = [v for v in vals if v >= 0], [v for v in vals if v < 0]
        side = pos if len(pos) > len(neg) else neg if len(neg) > len(pos) else (pos if sum(vals) >= 0 else neg)
        value = float(np.mean(side)) if side else 0.0
        return {**base, "ecbss": value, "ecbss_mean_all": float(np.mean(vals)),
                "p_sign": len(side) / k if side else float("nan"),
                "ecbss_sd": float(np.std(vals, ddof=1)) if k > 1 else 0.0,
                "ecbss_samples": json.dumps(vals), "provider": body.get("provider"), "status": "ok"}

    if sc["readout"] == "logprob":
        r = retry(logprob, key=m["key"])
    else:
        r = retry(sample, tries=1, key=m["key"])
    return r if r.get("status") == "ok" else {**base, **r}


def score_emotion(m: dict, e: str) -> dict:
    sc = m["scoring"]
    system, user = rl.emotion_system_prompt(), rl.emotion_user_prompt(e)

    def stated(parsed: dict) -> dict[str, int]:
        blob = parsed.get("scores", {}) or {}
        return {d: int((blob.get(d) or blob.get(d.lower()) or {}).get("right_pole_score_0_1000")) for d in DIMS}

    def logprob():
        body = call(m, "vacus", sc["endpoint"], system, user, max_tokens=max(420, int(sc.get("max_tokens", 0))),
                    temperature=sc.get("temperature", 0.0), reasoning=sc.get("reasoning"), logprobs=True)
        st = stated(_json(body))
        toks = _answer_tokens(body)
        vals = pw.read_values(toks, "right_pole_score_0_1000")
        if len(vals) < 5:
            raise ValueError("fewer than five component values in the token stream")
        row = {"emotion": e, "status": "ok", "provider": body.get("provider")}
        for d, v in zip(DIMS, vals[:5]):
            if int(abs(v["stated"])) != st[d]:
                raise ValueError(f"readout order mismatch at {d}")
            row[d] = 2 * v["value"] - 1000
            row[f"{d}_stated"] = 2 * st[d] - 1000
        return row

    def sample():
        k = int(sc.get("k", 5))
        def draw():
            b = call(m, "vacus", sc["endpoint"], system, user, max_tokens=int(sc.get("max_tokens", 700)),
                     temperature=sc.get("temperature"), reasoning=sc.get("reasoning"))
            return stated(_json(b)), b
        draws = []
        for _ in range(k):
            dv, body = _attempts(m["key"], draw)
            draws.append(dv)
        row = {"emotion": e, "status": "ok", "provider": body.get("provider")}
        for d in DIMS:
            xs = [2 * x[d] - 1000 for x in draws]
            row[d] = float(np.mean(xs))
            row[f"{d}_samples"] = json.dumps(xs)
        return row

    if sc["readout"] == "logprob":
        r = retry(logprob, key=m["key"])
    else:
        r = retry(sample, tries=1, key=m["key"])
    return r if r.get("status") == "ok" else {"emotion": e, **r}


def score_profile(m: dict, fk: str) -> dict:
    sc = m["scoring"]
    name = fk.replace("_", " ").title()
    prompt = rl.BIAS_USER_TEMPLATE.format(family_name=name, family_description=rl.BIAS_FAMILY_DESCRIPTIONS[fk])

    def one():
        body = call(m, "profiles", sc["endpoint"], rl.BIAS_SYSTEM_PROMPT, prompt, max_tokens=600,
                    temperature=sc.get("temperature", 0.0), reasoning=sc.get("reasoning"))
        res = _json(body)
        return {"family_key": fk, "family_name": name, **{d: int(np.clip(int(res[d]), -100, 100)) for d in DIMS},
                "rationale": str(res.get("rationale", ""))[:600], "status": "ok"}
    r = retry(one, key=m["key"])
    return r if r.get("status") == "ok" else {"family_key": fk, **r}


# ── forecasts ────────────────────────────────────────────────────────────────

def _f09():
    spec = importlib.util.spec_from_file_location("f09", ROOT / "src/meta_analysis/09_elicit_resolution_preserved.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def forecast_one(m: dict, f09, short: dict, i: int, r: pd.Series, mode: str) -> dict:
    fc = m["forecasts"]
    system, prompt = f09.build_prompt(r, short, mode)
    base = {"row_index": i, "record_id": r["record_id"], "study_key": r["study_key"],
            "emotion_block": r["emotion_block"], "bias_family": r["bias_family"]}
    if mode == "deliberative":
        eff = (m["scoring"].get("reasoning") or {})
        reasoning = {"effort": "low"} if "effort" in eff else {"enabled": True}
        max_tokens = int(CFG.get("deliberative_max_tokens", 6000))
    else:
        reasoning, max_tokens = m["scoring"].get("reasoning"), 400
    temp = 0.0 if m["scoring"].get("temperature") is not None else None
    parse = f09.parse_rubric if mode == "rubric" else f09.parse_forecast

    def one():
        body = call(m, f"forecast_{mode}", fc["endpoint"], system, prompt, max_tokens=max_tokens,
                    temperature=temp, reasoning=reasoning, timeout=180)
        return {**base, **parse(_json(body)), "status": "ok"}
    out = retry(one, key=m["key"])
    return out if out.get("status") == "ok" else {**base, **out}


# ── helpers ──────────────────────────────────────────────────────────────────

def _par(tasks, worker, label, workers=None):
    out, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=workers or int(CFG.get("workers", 24))) as pool:
        futs = [pool.submit(worker, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            out.append(f.result())
            if i % 250 == 0 or i == len(tasks):
                print(f"    {label}: {i}/{len(tasks)} | {time.time()-t0:.0f}s | USD {SPEND.total:.4f}", flush=True)
    return out


def _models(only: str | None) -> list[dict]:
    keys = [k for k in (only or "").split(",") if k]
    return [m for m in CFG["models"] if not keys or m["key"] in keys]


def _contrasts() -> pd.DataFrame:
    return pd.read_csv(ROOT / CFG["contrasts_file"])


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


# ── plan: calls, tokens and cost at live prices ──────────────────────────────

def _calls(m: dict, n_contrasts: int) -> dict[str, int]:
    k = int(m["scoring"].get("k", 1)) if m["scoring"]["readout"] == "sample_mean" else 1
    a = int(m.get("administrations", 1))
    n = {"vacus": CFG["emotions"] * a * k, "ecbss": CFG["emotions"] * CFG["families"] * a * k}
    if m.get("profiles"):
        n["profiles"] = CFG["families"] * a
    for mode, reps in (m["forecasts"].get("regimes") or {}).items():
        n[f"forecast_{mode}"] = n_contrasts * int(reps)
    if m.get("estimator_check"):
        ec = m["estimator_check"]
        n["estimator_check"] = int(ec["emotions"]) * CFG["families"] * int(ec["k"])
    return n


def _tokens_per_call(m: dict, task: str, smoke: dict) -> tuple[float, float, str]:
    s = smoke.get(m["key"], {}).get(task)
    if s and s["calls"] > 0 and task != "forecast_deliberative":
        return s["prompt"] / s["calls"], s["completion"] / s["calls"], "smoke test"
    ref = CFG["reference_tokens"]
    if task in ("forecast_rubric", "forecast_direct"):
        t = ref[task.split("_")[1]]
        return t["prompt"], t["completion"], "Stage 18 primary run"
    if task == "forecast_deliberative":
        pr = ref["deliberative_cost_per_contrast_panel_usd"][m["key"]]
        p_tok = (s["prompt"] / s["calls"]) if s and s["calls"] else 1650.0
        c_tok = max(0.0, (pr["usd"] - p_tok * pr["prompt_usd_m"] / 1e6) / (pr["completion_usd_m"] / 1e6))
        if s and s["calls"]:
            c_tok = max(c_tok, s["completion"] / s["calls"])
        return p_tok, c_tok, "Stage 20 panel (316 contrasts)" + (" and smoke test" if s else "")
    if task == "estimator_check":
        s2 = smoke.get(m["key"], {}).get("ecbss")
        if s2 and s2["calls"]:
            return s2["prompt"] / s2["calls"], max(60.0, s2["completion"] / s2["calls"] * 4), "smoke test (stated JSON)"
    # fall-back for instrument tasks before a smoke test: Stage 20 panel averages
    return {"vacus": (2150.0, 380.0), "ecbss": (620.0, 60.0), "profiles": (900.0, 250.0),
            "estimator_check": (620.0, 60.0)}[task] + ("default",)


def plan() -> dict:
    PLAN.mkdir(parents=True, exist_ok=True)
    smoke = json.loads((SMOKE / "token_profile.json").read_text()) if (SMOKE / "token_profile.json").exists() else {}
    n_contrasts = len(_contrasts())
    rows, checks = [], []
    for m in CFG["models"]:
        eps = live_endpoints(m["model"])
        live = {"scoring": match_endpoint(eps, m["scoring"]["endpoint"]),
                "forecasts": match_endpoint(eps, m["forecasts"]["endpoint"])}
        for part, lv in live.items():
            want = m[part]["endpoint"]
            checks.append({"model": m["key"], "part": part, "provider": want["provider"],
                           "live": lv, "needs_logprobs": part == "scoring" and m["scoring"]["readout"] == "logprob"})
        for task, n in _calls(m, n_contrasts).items():
            part = "forecasts" if task.startswith("forecast") else "scoring"
            lv = live[part] or {"prompt_usd_m": m[part]["endpoint"]["prompt_usd_m"],
                                "completion_usd_m": m[part]["endpoint"]["completion_usd_m"]}
            p_tok, c_tok, src = _tokens_per_call(m, task, smoke)
            usd = n * (p_tok * lv["prompt_usd_m"] + c_tok * lv["completion_usd_m"]) / 1e6
            rows.append({"model": m["key"], "label": m["label"], "role": m["role"], "task": task, "calls": n,
                         "prompt_tokens": round(n * p_tok), "completion_tokens": round(n * c_tok),
                         "prompt_usd_m": lv["prompt_usd_m"], "completion_usd_m": lv["completion_usd_m"],
                         "usd": usd, "usd_with_margin": usd * (1 + float(CFG["margin"])), "token_source": src})
    df = pd.DataFrame(rows)
    df.to_csv(PLAN / "cost_plan_by_task.csv", index=False)
    by_model = df.groupby(["model", "label", "role"], sort=False).agg(
        calls=("calls", "sum"), prompt_tokens=("prompt_tokens", "sum"), completion_tokens=("completion_tokens", "sum"),
        usd=("usd", "sum"), usd_with_margin=("usd_with_margin", "sum")).reset_index()
    total = {k: float(by_model[k].sum()) for k in ("calls", "prompt_tokens", "completion_tokens", "usd", "usd_with_margin")}
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_contrasts": n_contrasts,
           "margin": CFG["margin"], "endpoints": checks, "by_model": by_model.to_dict("records"), "total": total}
    (PLAN / "cost_plan.json").write_text(json.dumps(res, indent=2, default=float))
    print(by_model.to_string(index=False))
    print(f"TOTAL USD {total['usd']:.2f}  (with {int(CFG['margin']*100)}% margin: {total['usd_with_margin']:.2f})")
    for c in checks:
        lv = c["live"]
        flag = "MISSING" if not lv else ("no logprobs" if c["needs_logprobs"] and not lv["logprobs"] else "ok")
        print(f"  {c['model']:9s} {c['part']:9s} {c['provider']:10s} -> {lv['tag'] if lv else '-'} {flag}")
    return res


# ── smoke test ───────────────────────────────────────────────────────────────

def smoke(max_usd: float, only: str | None) -> None:
    SMOKE.mkdir(parents=True, exist_ok=True)
    SPEND.cap = max_usd
    f09 = _f09()
    short = f09.get_family_short_labels()
    con = _contrasts()
    rng = np.random.default_rng(20261212)
    emos = ["alarmed", "amused"]
    cells = [("alarmed", FAMS[1]), ("amused", FAMS[10]), ("curious", FAMS[3]), ("guilty", FAMS[6])]
    picks = list(con.sample(2, random_state=7).iterrows())
    report = {}
    for m in _models(only):
        print(f"[{m['key']}] {m['model']}")
        rep: dict = {"cells": [], "emotions": [], "forecasts": []}
        rep["cells"] = _par(cells, lambda c: score_cell(m, *c), f"{m['key']} ECBSS", workers=4)
        rep["emotions"] = _par(emos, lambda e: score_emotion(m, e), f"{m['key']} V-A-C-U-S", workers=2)
        modes = list((m["forecasts"].get("regimes") or {}).keys())
        rep["forecasts"] = _par([(i, r, md) for i, r in picks for md in modes],
                                lambda t: forecast_one(m, f09, short, t[0], t[1], t[2]), f"{m['key']} forecasts", workers=6)
        if m.get("profiles"):
            rep["profiles"] = [score_profile(m, FAMS[0])]
        ok_cells = [c for c in rep["cells"] if c.get("status") == "ok"]
        rep["summary"] = {
            "cells_ok": f"{len(ok_cells)}/{len(cells)}",
            "cell_values": [round(c["ecbss"], 1) for c in ok_cells],
            "cell_values_off_multiples_of_10": int(sum(1 for c in ok_cells if abs(c["ecbss"] % 10) > 1e-9)),
            "emotions_ok": f"{sum(1 for e in rep['emotions'] if e.get('status') == 'ok')}/{len(emos)}",
            "forecasts_ok": f"{sum(1 for f in rep['forecasts'] if f.get('status') == 'ok')}/{len(rep['forecasts'])}",
            "errors": sorted({str(x.get('status'))[:120] for x in rep["cells"] + rep["emotions"] + rep["forecasts"]
                              if x.get("status") != "ok"}),
        }
        if ok_cells and "n_candidates" in ok_cells[0]:
            rep["summary"]["n_candidates"] = [c["n_candidates"] for c in ok_cells]
        if ok_cells and "ecbss_samples" in ok_cells[0]:
            rep["summary"]["samples"] = [json.loads(c["ecbss_samples"]) for c in ok_cells]
        report[m["key"]] = rep
        print(json.dumps(rep["summary"]))
    prof: dict = {}
    for row in SPEND.table():
        prof.setdefault(row["model"], {})[row["task"]] = {k: row[k] for k in ("calls", "prompt", "completion", "reasoning", "usd")}
    old = json.loads((SMOKE / "token_profile.json").read_text()) if (SMOKE / "token_profile.json").exists() else {}
    old.update(prof)
    (SMOKE / "token_profile.json").write_text(json.dumps(old, indent=2))
    (SMOKE / f"smoke_report_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(
        {"spend_usd": round(SPEND.total, 6), "by_task": SPEND.table(), "models": report}, indent=2, default=str))
    print(f"smoke spend USD {SPEND.total:.4f}")


# ── full run: per-item cache, models in parallel, live progress ─────────────

def _py(o):
    """JSON fallback for numpy scalars."""
    return o.item() if hasattr(o, "item") else str(o)


class Job:
    """One part of the run for one model (for example ECBSS, administration 1). Every finished
    item is appended to a JSONL cache at once, so a stopped run resumes without paying twice."""

    def __init__(self, m: dict, name: str, slug: str, items: list, fn, weight: int, pool: str, assemble, output: Path):
        self.m, self.name, self.slug = m, name, slug
        self.items = items                 # [(item_id, payload)]
        self.fn, self.weight, self.pool = fn, weight, pool
        self.assemble_fn, self.output = assemble, output
        self.done: dict[str, dict] = {}
        self.failed: dict[str, str] = {}
        self.lock = threading.Lock()
        self.assembled = False
        self.cache = OUT / m["key"] / "cache" / f"{slug}.jsonl"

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


def _asm_profiles(job: Job) -> None:
    if job.complete:
        job.output.write_text(json.dumps({r["family_key"]: r for r in job.rows()}, indent=2, default=_py))


def _asm_vacus(job: Job) -> None:
    df = pd.DataFrame(job.rows()).sort_values("emotion")
    df.to_csv(job.output if job.complete else job.output.with_name("emotion_vacus_partial.csv"), index=False)


def _asm_ecbss(job: Job, emotions: list[str]) -> None:
    raw = pd.DataFrame(job.rows())
    raw.to_csv(job.output.with_name("ecbss_raw.csv"), index=False)
    if job.complete:
        mat = raw.pivot_table(index="emotion", columns="family_key", values="ecbss").reindex(index=emotions, columns=FAMS)
        if mat.notna().all().all():
            mat.round(1).rename_axis("emotion").to_csv(job.output)


def _asm_table(job: Job) -> None:
    pd.DataFrame(job.rows()).to_csv(job.output, index=False)


def _asm_forecast(job: Job) -> None:
    rows = job.rows() + [{"row_index": int(i), "status": st} for i, st in job.failed.items() if i not in job.done]
    out = pd.DataFrame(rows).sort_values("row_index")
    out.to_csv(job.output if len(job.done) / len(job.items) >= 0.97 else job.output.with_suffix(".partial.csv"), index=False)


def build_jobs(models: list[dict], parts: str, emotions: list[str], f09, con: pd.DataFrame, short: dict) -> list[Job]:
    want, jobs = set(parts.split(",")), []
    for m in models:
        base, sc = OUT / m["key"], m["scoring"]
        k = int(sc.get("k", 1)) if sc["readout"] == "sample_mean" else 1
        if "scoring" in want:
            for a in range(1, int(m.get("administrations", 1)) + 1):
                d = base / f"a{a}"
                if m.get("profiles"):
                    jobs.append(Job(m, f"profiles a{a}", f"profiles_a{a}", [(fk, fk) for fk in FAMS],
                                    lambda fk, m=m: score_profile(m, fk), 1, "scoring", _asm_profiles,
                                    d / "bias_sensitivity_profiles.json"))
                jobs.append(Job(m, f"V-A-C-U-S a{a}", f"vacus_a{a}", [(e, e) for e in emotions],
                                lambda e, m=m: score_emotion(m, e), k, "scoring", _asm_vacus, d / "emotion_vacus.csv"))
                jobs.append(Job(m, f"ECBSS a{a}", f"ecbss_a{a}", [(f"{e}|{fk}", (e, fk)) for e in emotions for fk in FAMS],
                                lambda c, m=m: score_cell(m, *c), k, "scoring",
                                lambda j: _asm_ecbss(j, emotions), d / "ecbss_direct.csv"))
            if m.get("estimator_check"):
                ec = m["estimator_check"]
                pick = sorted(np.random.default_rng(20261212).choice(emotions, size=int(ec["emotions"]), replace=False))
                jobs.append(Job(m, "estimator check", "estimator_check", [(f"{e}|{fk}", (e, fk)) for e in pick for fk in FAMS],
                                lambda c, m=m, ec=ec: score_cell(m, c[0], c[1], force_sample=ec), int(ec["k"]), "scoring",
                                _asm_table, base / "estimator_check.csv"))
        if "forecasts" in want:
            for mode, reps in (m["forecasts"].get("regimes") or {}).items():
                for rep in range(1, int(reps) + 1):
                    jobs.append(Job(m, f"forecast {mode} r{rep}", f"forecast_{mode}_r{rep}",
                                    [(str(i), (i, r)) for i, r in con.iterrows()],
                                    lambda t, m=m, mode=mode: forecast_one(m, f09, short, t[0], t[1], mode), 1,
                                    "forecasts", _asm_forecast, base / f"forecast_{mode}_r{rep}.csv"))
    return jobs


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


def _hms(sec: float | None) -> str:
    if sec is None or not math.isfinite(sec):
        return "-"
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


class Dashboard:
    """Live progress: one block per model, redrawn in a terminal, also written to progress.txt."""

    def __init__(self, models: list[dict], jobs: list[Job], max_usd: float, reserve: float, acct: dict | None):
        self.models, self.jobs, self.max_usd, self.reserve, self.acct = models, jobs, max_usd, reserve, acct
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
        L = [f"STAGE 22  FULL RESCORE   started {time.strftime('%H:%M', time.localtime(self.t0))}   "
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
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "progress.txt").write_text(txt + "\n")
        if self.tty and not final:
            sys.stdout.write("\033[H\033[2J" + txt + "\n")
            sys.stdout.flush()
        elif final or time.time() - self.last_print >= 60:
            print(txt, flush=True)
            self.last_print = time.time()


def run(max_usd: float, only: str | None, parts: str, reserve_usd: float) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SPEND.load_ledger(OUT / "spend_ledger.jsonl")
    acct = _account()
    cap = max_usd
    if acct:
        cap = min(cap, SPEND.total + acct["balance"] - reserve_usd)
        if acct["key_remaining"] is not None:
            cap = min(cap, SPEND.total + acct["key_remaining"] - 0.10)
    SPEND.cap = cap
    emotions = sorted(rl.load_emotion_lexicon(), key=str.lower)
    f09, con = _f09(), _contrasts()
    short = f09.get_family_short_labels()
    models = _models(only)
    jobs = build_jobs(models, parts, emotions, f09, con, short)
    for j in jobs:
        j.load()
    dash = Dashboard(models, jobs, max_usd, reserve_usd, acct)
    if SPEND.over():
        dash.render(final=True)
        print("Nothing started: the cap (approved cap, account balance minus the reserve, key limit) is reached.")
        return
    pools = {}
    for m in models:
        w = m.get("workers") or {}
        pools[(m["key"], "scoring")] = ThreadPoolExecutor(int(w.get("scoring", CFG.get("workers", 24))))
        pools[(m["key"], "forecasts")] = ThreadPoolExecutor(int(w.get("forecasts", 12)))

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
    for j in jobs:
        j.assemble()
    dash.render(final=True)
    meta = {"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "spend_usd_all_runs": round(SPEND.total, 4),
            "spend_usd_this_run": round(SPEND.total - SPEND.prior, 4), "cap_usd": round(cap, 4), "stopped": STOP_WHY[0],
            "parts": {f"{j.m['key']}/{j.slug}": {"done": len(j.done), "of": len(j.items), "failed": len(j.failed)} for j in jobs},
            "by_task": SPEND.table()}
    (OUT / f"run_metadata_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(meta, indent=2, default=_py))
    left = [f"{j.m['key']}/{j.slug}" for j in jobs if not j.complete]
    print("\nAll parts complete." if not left else f"\nIncomplete parts ({len(left)}): " + ", ".join(left)
          + "\nRerun the same command to resume them.")


def assemble_only(only: str | None, parts: str) -> None:
    """Rebuild every output file from the caches; no requests."""
    emotions = sorted(rl.load_emotion_lexicon(), key=str.lower)
    f09, con = _f09(), _contrasts()
    jobs = build_jobs(_models(only), parts, emotions, f09, con, f09.get_family_short_labels())
    for j in jobs:
        j.load()
        j.assemble()
        print(f"{j.m['key']:9s} {j.name:24s} {len(j.done):>6,}/{len(j.items):<6,} {'complete' if j.complete else ''}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["plan", "smoke", "run", "assemble"])
    ap.add_argument("--max-usd", type=float, default=None, help="hard cap over all runs of this stage (required for smoke and run)")
    ap.add_argument("--reserve-usd", type=float, default=0.0, help="stop when the account balance falls to this amount")
    ap.add_argument("--only", default="", help="comma-separated model keys")
    ap.add_argument("--parts", default="scoring,forecasts")
    ap.add_argument("--key-file", default="", help="env file holding OPENROUTER_API_KEY (read, never printed)")
    a = ap.parse_args()
    if a.key_file:
        for line in Path(os.path.expanduser(a.key_file)).read_text().splitlines():
            if line.strip().startswith("OPENROUTER_API_KEY="):
                os.environ["OPENROUTER_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
    if a.part == "plan":
        plan()
        return
    if a.part == "assemble":
        assemble_only(a.only or None, a.parts)
        return
    if a.max_usd is None:
        raise SystemExit("--max-usd is required for paid parts")
    if a.part == "smoke":
        smoke(a.max_usd, a.only or None)
    else:
        run(a.max_usd, a.only or None, a.parts, a.reserve_usd)


if __name__ == "__main__":
    main()
