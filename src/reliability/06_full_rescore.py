"""Stage 22 - full rescoring with the five-model set (plan, smoke test, run).

    python3 src/reliability/06_full_rescore.py plan                       # live prices, cost table; no paid call
    python3 src/reliability/06_full_rescore.py smoke --max-usd 0.10       # a few real calls per model and task
    python3 src/reliability/06_full_rescore.py run --max-usd 25 [--only v41flash,glm] [--parts scoring,forecasts]

Configuration: src/reliability/settings/full_rescore.yaml. Outputs: src/review_stages/22_full_rescore/.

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

Engine (spend ledger, pinned calls, retry ladder, per-item cache, dashboard, pass loop):
src/reliability/_rescore_engine.py, shared with Stage 23 (src/reliability/09_leaf_rescore.py).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/reliability"))

import _lib as rl  # noqa: E402
import _rescore_engine as eng  # noqa: E402  (spend ledger, pinned calls, retries, cache, dashboard)
from _rescore_engine import (SPEND, STOP, STOP_WHY, Stopped, _account, _answer_tokens, _attempts,  # noqa: E402,F401
                             _json, _py, call, live_endpoints, match_endpoint, retry)
from cbias.scoring import probability_weighted as pw  # noqa: E402

CFG = yaml.safe_load((ROOT / "src/reliability/settings/full_rescore.yaml").read_text())
STAGE = ROOT / "src/review_stages/22_full_rescore"
OUT, PLAN, SMOKE = STAGE / "outputs", STAGE / "plan", STAGE / "smoke"
DIMS = rl.DIMS
FAMS = list(rl.BIAS_FAMILY_DESCRIPTIONS)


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
        # (_rescore_engine.sign_conditioned; zero counts with the non-negative side).
        value, side = eng.sign_conditioned(vals)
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
    return eng.par(tasks, worker, label, workers or int(CFG.get("workers", 24)))


def _models(only: str | None) -> list[dict]:
    keys = [k for k in (only or "").split(",") if k]
    return [m for m in CFG["models"] if not keys or m["key"] in keys]


def _contrasts() -> pd.DataFrame:
    return pd.read_csv(ROOT / CFG["contrasts_file"])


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

class Job(eng.Job):
    """A Stage 22 job: its cache is outputs/<model>/cache/<slug>.jsonl (see _rescore_engine.Job)."""

    def __init__(self, *args, **kw) -> None:
        super().__init__(*args, cache_root=OUT, **kw)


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


def run(max_usd: float, only: str | None, parts: str, reserve_usd: float) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SPEND.load_ledger(OUT / "spend_ledger.jsonl")
    cap, acct = eng.account_cap(max_usd, reserve_usd)
    SPEND.cap = cap
    emotions = sorted(rl.load_emotion_lexicon(), key=str.lower)
    f09, con = _f09(), _contrasts()
    short = f09.get_family_short_labels()
    models = _models(only)
    jobs = build_jobs(models, parts, emotions, f09, con, short)
    for j in jobs:
        j.load()
    dash = eng.Dashboard(models, jobs, max_usd, reserve_usd, acct, title="STAGE 22  FULL RESCORE", out_dir=OUT)
    if SPEND.over():
        dash.render(final=True)
        print("Nothing started: the cap (approved cap, account balance minus the reserve, key limit) is reached.")
        return
    eng.execute(jobs, dash, eng.make_pools(models, int(CFG.get("workers", 24))))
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
    ap.add_argument("--out-dir", default="", help="write to this stage folder instead of Stage 22 (e.g. the "
                    "forecasts of the rebuilt benchmark: src/review_stages/23_leaf_rescore/forecasts)")
    ap.add_argument("--contrasts", default="", help="contrast file to forecast (default: contrasts_file of the settings)")
    ap.add_argument("--regimes", default="", help="forecast regimes for every model, e.g. deliberative:1")
    a = ap.parse_args()
    if a.key_file:
        eng.load_key_file(a.key_file)
    global OUT, PLAN, SMOKE
    if a.out_dir:
        base = ROOT / a.out_dir
        OUT, PLAN, SMOKE = base / "outputs", base / "plan", base / "smoke"
    if a.contrasts:
        CFG["contrasts_file"] = a.contrasts
    if a.regimes:
        reg = {k: int(v) for k, v in (x.split(":") for x in a.regimes.split(","))}
        for m in CFG["models"]:
            m["forecasts"]["regimes"] = dict(reg)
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
