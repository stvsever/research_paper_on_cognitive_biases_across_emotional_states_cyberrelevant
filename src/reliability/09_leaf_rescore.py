"""Stage 23 - leaf-level ECBSS: every emotion x every leaf bias (plan, smoke test, run, assemble).

    python3 src/reliability/09_leaf_rescore.py plan                    # live prices, cost table, cap check; no paid call
    python3 src/reliability/09_leaf_rescore.py balance --key-file <env file>   # top-up check (free)
    python3 src/reliability/09_leaf_rescore.py smoke --max-usd 0.25 --reserve-usd 2.70 --key-file <env file>
    python3 src/reliability/09_leaf_rescore.py run --max-usd 50 --reserve-usd 2.70 --key-file <env file> [--only v41flash,glm]
    python3 src/reliability/09_leaf_rescore.py assemble                # rebuild outputs from the caches; no call

Configuration: config/leaf_rescore.yaml. Outputs: src/review_stages/23_leaf_rescore/.

Instrument. The family-level ECBSS instrument of Stage 22 (src/reliability/_lib.py), applied to the
leaves of the taxonomy: the same system prompt and rubric (scale, anchors, cyber-relevant decision
context, neutral comparison), with "bias family" read as "bias" in two places. One call scores one
emotion against a batch of at most 20 leaves (241 leaves -> 13 batches of 19 or 18). The user prompt
names the emotion once, then lists the leaves in a drawn order under neutral item codes (i01, i02,
... in presented order), each with its
label and definition; the family is not shown. The answer is JSON without a rationale:
{"scores": [{"item": "i01", "ecbss": <int>}, ...]}.

Randomisation. For every (model, administration or sample, emotion) a fresh permutation of all
leaves is drawn and cut into those batches; the seed is a hash of the stage seed, the model, the
administration or sample tag and the emotion. Every scored cell stores its emotion, leaf, family,
cluster, batch, position in the batch, batch size and call id, so order and batch effects are
randomised and estimable.

Readout. The primary (DeepSeek V4.1 Flash, temperature 0, top-20 log-probabilities) is read with
the probability-weighted readout (src/cbias/scoring/probability_weighted.py) at every "ecbss" value
in order; the call is retried unless the readout finds exactly one value per item and each equals
the value stated in the JSON. Cross-provider coders give k samples per cell, each from its own call
with its own randomised batching; the cell score is the sign-conditioned mean (Stage 22).

Spend control, cache, retries, dashboard: src/reliability/_rescore_engine.py (shared with Stage 22).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/reliability"))

import _lib as rl  # noqa: E402
import _rescore_engine as eng  # noqa: E402
from _rescore_engine import SPEND, STOP_WHY, _answer_tokens, _json, _py, call, retry  # noqa: E402
from cbias.scoring import probability_weighted as pw  # noqa: E402

CFG = yaml.safe_load((ROOT / "config/leaf_rescore.yaml").read_text())
STAGE = ROOT / "src/review_stages/23_leaf_rescore"
OUT, PLAN, SMOKE = STAGE / "outputs", STAGE / "plan", STAGE / "smoke"
TASK = "leaf_ecbss"
TITLE = "STAGE 23  LEAF-LEVEL ECBSS"

# Failed attempts by model and kind (count, split number, order, parse, HTTP ...), for diagnostics.
ERRS: Counter = Counter()
_ERR_LOCK = threading.Lock()


# ── instrument ───────────────────────────────────────────────────────────────

# The Stage 22 system prompt, with the two references to a bias family read as a single bias.
SYSTEM_EDITS = [
    ("modulate susceptibility to cognitive bias\nfamilies in cyber-relevant decision contexts",
     "modulate susceptibility to individual cognitive\nbiases in cyber-relevant decision contexts"),
    ("the direction the bias family predicts", "the direction the bias predicts"),
]

USER_TEMPLATE = """Rate the ECBSS of each of the {n} cognitive biases below for one emotional state.

Emotional state: "{emotion}"

Context: a person experiencing this emotional state is making cybersecurity-relevant decisions.
Compare that person against the same person in an affectively neutral state facing the same
decision.

The biases are listed in random order under neutral item codes. Rate each bias on its own against
the neutral baseline, not relative to the other biases in the list.

{items}

Respond with valid JSON: one entry per item, in the order listed, with no rationale.
{{
  "scores": [
    {{"item": "i01", "ecbss": <integer -1000 to +1000, positive = amplifies bias-consistent responding>}},
    ...
    {{"item": "{last}", "ecbss": <integer -1000 to +1000>}}
  ]
}}"""


def leaf_system_prompt() -> str:
    s = rl.ECBSS_SYSTEM_PROMPT
    for old, new in SYSTEM_EDITS:
        if s.count(old) != 1:
            raise SystemExit(f"the Stage 22 system prompt changed; edit not applicable: {old!r}")
        s = s.replace(old, new)
    return s


def _rel(p: Path) -> str:
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def n_batches(n_leaves: int | None = None) -> int:
    """The fewest batches with at most max_batch_size leaves each (241 leaves, 20 -> 13)."""
    n = int(CFG["expected_leaves"]) if n_leaves is None else n_leaves
    return -(-n // int(CFG["max_batch_size"]))


def code(pos: int) -> str:
    return f"i{pos:02d}"


def taxonomy_path() -> Path:
    for rel in CFG["taxonomy_files"]:
        p = ROOT / rel
        if p.exists():
            return p
    raise SystemExit("no taxonomy file found: " + ", ".join(CFG["taxonomy_files"]))


def load_leaves(path: Path) -> list[dict]:
    """Leaves in taxonomy order: [{leaf_id, family, cluster}] (root -> family -> cluster -> leaves)."""
    raw = json.loads(path.read_text())
    root = raw["cognitive_biases_in_cyber_relevant_contexts"] if "cognitive_biases_in_cyber_relevant_contexts" in raw \
        else (next(iter(raw.values())) if len(raw) == 1 else raw)
    out = []
    for fam, clusters in root.items():
        for cl, leaves in clusters.items():
            ids = list(leaves) if isinstance(leaves, dict) else \
                [x if isinstance(x, str) else (x.get("id") or x.get("leaf_id")) for x in leaves]
            out += [{"leaf_id": i, "family": fam, "cluster": cl} for i in ids]
    seen = Counter(x["leaf_id"] for x in out)
    dup = [k for k, v in seen.items() if v > 1]
    if dup:
        raise SystemExit(f"duplicate leaf ids in {path.name}: {dup[:5]}")
    return out


class Instrument:
    """Leaves, labels, definitions and prompts; `hash` identifies the instrument version (system
    prompt, user template, every label and definition) and is part of every cache id."""

    def __init__(self, require_definitions: bool) -> None:
        self.taxonomy = taxonomy_path()
        self.leaves = load_leaves(self.taxonomy)
        self.ids = [x["leaf_id"] for x in self.leaves]
        if require_definitions and len(self.ids) != int(CFG["expected_leaves"]):
            raise SystemExit(f"{self.taxonomy.name} has {len(self.ids)} leaves, expected {CFG['expected_leaves']}")
        self.def_path = ROOT / CFG["definitions_file"]
        if not self.def_path.exists():
            raise SystemExit(f"{self.def_path} does not exist yet (leaf definitions are required)")
        defs = json.loads(self.def_path.read_text())
        self.meta: dict[str, dict] = {}
        self.missing, self.family_mismatch = [], []
        for x in self.leaves:
            d = defs.get(x["leaf_id"]) or {}
            definition = str(d.get("definition") or "").strip()
            if not definition:
                self.missing.append(x["leaf_id"])
            if d.get("family") and d["family"] != x["family"]:
                self.family_mismatch.append(x["leaf_id"])
            label = str(d.get("label") or "").strip() or x["leaf_id"].replace("_", " ").capitalize()
            self.meta[x["leaf_id"]] = {**x, "label": label, "definition": definition}
        if require_definitions and self.missing:
            raise SystemExit(f"{len(self.missing)} of {len(self.ids)} leaves have no definition in "
                             f"{self.def_path.name}: {', '.join(self.missing[:8])}{' ...' if len(self.missing) > 8 else ''}")
        self.system = leaf_system_prompt()
        self.n_batches = n_batches(len(self.ids))
        blob = json.dumps([self.system, USER_TEMPLATE, {"max_batch_size": int(CFG["max_batch_size"]),
                                                        "n_batches": self.n_batches},
                           [(i, self.meta[i]["label"], self.meta[i]["definition"]) for i in self.ids]])
        self.hash = hashlib.sha1(blob.encode()).hexdigest()[:10]
        self.def_sha1 = hashlib.sha1(self.def_path.read_bytes()).hexdigest()[:12]

    def item_line(self, pos: int, leaf: str) -> str:
        x = self.meta[leaf]
        return f"{code(pos)}. {x['label']}: {x['definition']}" if x["definition"] else f"{code(pos)}. {x['label']}"

    def user_prompt(self, emotion: str, leaves: list[str] | tuple[str, ...]) -> str:
        items = "\n".join(self.item_line(p, leaf) for p, leaf in enumerate(leaves, 1))
        return USER_TEMPLATE.format(n=len(leaves), emotion=emotion, items=items, last=code(len(leaves)))


# ── randomisation ────────────────────────────────────────────────────────────

def rep_tags(m: dict) -> list[tuple[int, int, str]]:
    """(administration, sample, tag) for every independent pass of a model over the matrix."""
    sc = m["scoring"]
    k = int(sc.get("k", 1)) if sc["readout"] == "sample_mean" else 1
    return [(a, s, f"a{a}" if k == 1 else f"a{a}s{s}")
            for a in range(1, int(m.get("administrations", 1)) + 1) for s in range(1, k + 1)]


def draw_batches(model_key: str, tag: str, emotion: str, leaf_ids: list[str], n_batches: int,
                 seed: int | None = None) -> list[list[str]]:
    """A fresh permutation of all leaves cut into n_batches batches (sizes differ by at most one),
    seeded by a hash of the stage seed, model, administration or sample tag and emotion."""
    seed = int(CFG["seed"]) if seed is None else seed
    h = hashlib.sha256(f"{seed}|{model_key}|{tag}|{emotion}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(h[:8], "big"))
    perm = rng.permutation(len(leaf_ids))
    return [[leaf_ids[i] for i in part] for part in np.array_split(perm, n_batches)]


def job_items(m: dict, tag: str, emotions: list[str], inst: Instrument) -> list[tuple[str, tuple]]:
    """[(item id, (emotion, batch number, leaves, call id))]. The id carries a digest of the instrument
    version and the batch content, so a changed taxonomy, definition or seed never reuses a cached answer."""
    items = []
    for e in emotions:
        for b, leaves in enumerate(draw_batches(m["key"], tag, e, inst.ids, inst.n_batches), 1):
            dig = hashlib.sha1(f"{inst.hash}|{','.join(leaves)}".encode()).hexdigest()[:10]
            items.append((f"{e}|b{b:02d}|{dig}", (e, b, tuple(leaves), f"{m['key']}/{tag}/{e}/b{b:02d}")))
    return items


# ── one call: parse, read out, verify ────────────────────────────────────────

def parse_scores(body: dict, codes: list[str]) -> list[tuple[str, int]]:
    """The stated (item, value) pairs in answer order; every presented code exactly once."""
    obj = _json(body)
    sc = obj.get("scores") if isinstance(obj, dict) else None
    if not isinstance(sc, list):
        raise ValueError("parse: no scores list")
    out = []
    for e in sc:
        if not isinstance(e, dict) or "item" not in e or "ecbss" not in e:
            raise ValueError("parse: malformed entry")
        v = e["ecbss"]
        if isinstance(v, str):
            v = v.strip().lstrip("+")
        if isinstance(v, bool):
            raise ValueError("parse: boolean value")
        fv = float(v)
        if fv != int(fv):
            raise ValueError("parse: non-integer value")
        out.append((str(e["item"]).strip(), int(fv)))
    got = [c for c, _ in out]
    if len(got) != len(codes) or set(got) != set(codes):
        raise ValueError(f"count: {len(got)} answers for {len(codes)} items, or item codes differ")
    return out


def verify_readout(stated: list[tuple[str, int]], vals: list[dict]) -> None:
    """The readout must find one value per stated item, in order, each equal to the stated value."""
    if len(vals) != len(stated):
        raise ValueError(f"count: the readout found {len(vals)} values for {len(stated)} items")
    for (c, st), v in zip(stated, vals):
        if int(v["stated"]) != st:
            raise ValueError(f"order: readout mismatch at {c} ({int(v['stated'])} read, {st} stated)")


def _kind(exc: Exception) -> str:
    msg = str(exc)
    if "split across tokens" in msg:
        return "split number"
    for k in ("count", "order", "parse"):
        if msg.startswith(k + ":"):
            return k
    if msg.startswith("HTTP"):
        return msg[:8]
    return type(exc).__name__


def _note(key: str, exc: Exception) -> None:
    with _ERR_LOCK:
        ERRS[(key, _kind(exc))] += 1


def score_batch(m: dict, inst: Instrument, x: tuple, *, smoke: bool = False) -> dict:
    """One call: one emotion against one batch of leaves; a row with one value per leaf, in presented order."""
    e, b, leaves, call_id = x
    leaves = list(leaves)
    sc = m["scoring"]
    codes = [code(p) for p in range(1, len(leaves) + 1)]
    user = inst.user_prompt(e, leaves)
    base = {"emotion": e, "batch": b, "batch_size": len(leaves), "call_id": call_id, "leaves": leaves}
    task = TASK + ("_smoke" if smoke else "")

    def logprob() -> dict:
        try:
            body = call(m, task, sc["endpoint"], inst.system, user, max_tokens=int(sc.get("max_tokens", 640)),
                        temperature=sc.get("temperature", 0.0), reasoning=sc.get("reasoning"), logprobs=True)
            stated = parse_scores(body, codes)
            toks = _answer_tokens(body)
            if not toks:
                raise ValueError("no log-probabilities returned")
            vals = pw.read_values(toks, "ecbss")     # raises when a number is split across tokens
            verify_readout(stated, vals)
        except eng.Stopped:
            raise
        except Exception as exc:
            _note(m["key"], exc)
            raise
        by = {c: (st, v) for (c, st), v in zip(stated, vals)}
        return {**base, "ecbss": [max(-1000.0, min(1000.0, by[c][1]["value"])) for c in codes],
                "stated": [by[c][0] for c in codes], "p_sign": [by[c][1]["p_sign"] for c in codes],
                "p_mode": [by[c][1]["p_mode"] for c in codes], "n_candidates": [by[c][1]["n_candidates"] for c in codes],
                "presented_order": [c for c, _ in stated] == codes, "provider": body.get("provider"),
                "generation_id": body.get("id"), "status": "ok"}

    def sample() -> dict:
        try:
            body = call(m, task, sc["endpoint"], inst.system, user, max_tokens=int(sc.get("max_tokens", 900)),
                        temperature=sc.get("temperature"), reasoning=sc.get("reasoning"))
            pairs = parse_scores(body, codes)
            stated, order = dict(pairs), [c for c, _ in pairs] == codes
        except eng.Stopped:
            raise
        except Exception as exc:
            _note(m["key"], exc)
            raise
        return {**base, "ecbss": [int(np.clip(stated[c], -1000, 1000)) for c in codes], "presented_order": order,
                "provider": body.get("provider"), "generation_id": body.get("id"), "status": "ok"}

    r = retry(logprob if sc["readout"] == "logprob" else sample, key=m["key"])
    return r if r.get("status") == "ok" else {**base, **r}


# ── jobs and assembly ────────────────────────────────────────────────────────

def emotions_list() -> list[str]:
    return sorted(rl.load_emotion_lexicon(), key=str.lower)


def _models(only: str | None) -> list[dict]:
    keys = [k for k in (only or "").split(",") if k]
    return [m for m in CFG["models"] if not keys or m["key"] in keys]


def _noop(job: eng.Job) -> None:
    """Outputs are assembled per model and administration (assemble_outputs), not per job."""


def build_jobs(models: list[dict], emotions: list[str], inst: Instrument) -> list[eng.Job]:
    jobs = []
    for m in models:
        for a, s, tag in rep_tags(m):
            slug = f"leaf_{tag}"
            name = f"leaf a{a}" + (f" sample {s}" if tag != f"a{a}" else "")
            j = eng.Job(m, name, slug, job_items(m, tag, emotions, inst),
                        lambda x, m=m: score_batch(m, inst, x), 1, "scoring", _noop,
                        OUT / m["key"] / f"a{a}" / "cells_long.csv", cache_root=OUT)
            j.adm, j.sample, j.tag = a, s, tag
            jobs.append(j)
    return jobs


def explode(row: dict, inst: Instrument, sample: int | None = None) -> list[dict]:
    """One cached call row -> one row per scored cell, with its randomisation fields."""
    out = []
    for p, leaf in enumerate(row["leaves"], 1):
        x = inst.meta[leaf]
        cell = {"emotion": row["emotion"], "leaf_id": leaf, "family": x["family"], "cluster": x["cluster"]}
        if sample is not None:
            cell["sample"] = sample
        cell.update({"batch": row["batch"], "position": p, "batch_size": row["batch_size"], "item_code": code(p),
                     "call_id": row["call_id"], "ecbss": row["ecbss"][p - 1]})
        if "stated" in row:
            cell.update({"ecbss_stated": row["stated"][p - 1], "p_sign": row["p_sign"][p - 1],
                         "p_mode": row["p_mode"][p - 1], "n_candidates": row["n_candidates"][p - 1]})
        cell.update({"presented_order": row.get("presented_order"), "provider": row.get("provider"),
                     "generation_id": row.get("generation_id")})
        out.append(cell)
    return out


def readout_diagnostics(long: pd.DataFrame, calls: list[dict]) -> dict:
    v, st = long["ecbss"].astype(float), long["ecbss_stated"].astype(int)
    return {
        "cells": int(len(long)), "calls": len(calls),
        "values_read_per_call_equal_batch_size": bool(all(len(c["ecbss"]) == c["batch_size"] for c in calls)),
        "distinct_values_readout": int(v.round(1).nunique()), "distinct_values_stated": int(st.nunique()),
        "stated_share_multiple_of_10": float((st % 10 == 0).mean()),
        "stated_share_multiple_of_50": float((st % 50 == 0).mean()),
        "stated_share_multiple_of_100": float((st % 100 == 0).mean()),
        "r_readout_stated": float(np.corrcoef(v, st)[0, 1]) if len(long) > 2 and st.std() > 0 else None,
        "mean_abs_readout_minus_stated": float((v - st).abs().mean()),
        "n_candidates_mean": float(long["n_candidates"].mean()), "n_candidates_min": int(long["n_candidates"].min()),
        "p_mode_median": float(long["p_mode"].median()), "share_p_sign_below_0_80": float((long["p_sign"] < 0.80).mean()),
        "share_calls_answered_in_presented_order": float(np.mean([bool(c.get("presented_order")) for c in calls])),
        "mean_by_position": long.groupby("position")["ecbss"].mean().round(1).to_dict(),
    }


def assemble_outputs(jobs: list[eng.Job], inst: Instrument, emotions: list[str]) -> list[dict]:
    """Per model and administration: cells_long.csv, cells.csv (coders), ecbss_matrix.csv (complete
    only), for the primary ecbss_stated_matrix.csv and readout_diagnostics.json, and run_metadata.json."""
    groups: dict[tuple[str, int], list[eng.Job]] = {}
    for j in jobs:
        groups.setdefault((j.m["key"], j.adm), []).append(j)
    report = []
    for (key, a), js in groups.items():
        m, d = js[0].m, OUT / key / f"a{a}"
        rows = [(j, r) for j in js for r in j.rows()]
        if not rows:
            continue
        d.mkdir(parents=True, exist_ok=True)
        readout = m["scoring"]["readout"] == "logprob"
        k = len(js)
        cells = [c for j, r in rows for c in explode(r, inst, None if readout else j.sample)]
        long = pd.DataFrame(cells)
        order = {e: i for i, e in enumerate(emotions)}
        lorder = {lf: i for i, lf in enumerate(inst.ids)}
        long = long.assign(_e=long["emotion"].map(order), _l=long["leaf_id"].map(lorder)) \
            .sort_values(["_e", "_l"] + ([] if readout else ["sample"])).drop(columns=["_e", "_l"])
        complete = all(j.complete for j in js)
        if complete:
            for stale in ("cells_long_partial.csv", "cells_partial.csv"):
                (d / stale).unlink(missing_ok=True)
        long.to_csv(d / ("cells_long.csv" if complete else "cells_long_partial.csv"), index=False)
        if readout:
            score = long.set_index(["emotion", "leaf_id"])["ecbss"]
        else:
            agg = []
            for (e, lf), g in long.groupby(["emotion", "leaf_id"], sort=False):
                vals = [int(x) for x in g.sort_values("sample")["ecbss"]]
                value, side = eng.sign_conditioned(vals)
                agg.append({"emotion": e, "leaf_id": lf, "family": g["family"].iat[0], "cluster": g["cluster"].iat[0],
                            "ecbss": value, "ecbss_mean_all": float(np.mean(vals)),
                            "p_sign": len(side) / len(vals) if side else float("nan"),
                            "ecbss_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                            "n_samples": len(vals), "ecbss_samples": json.dumps(vals)})
            cell_df = pd.DataFrame(agg)
            cell_df.to_csv(d / ("cells.csv" if complete else "cells_partial.csv"), index=False)
            full = cell_df[cell_df["n_samples"] == k]
            score = full.set_index(["emotion", "leaf_id"])["ecbss"]
        matrix_ok = False
        if complete and len(score):
            mat = score.unstack("leaf_id").reindex(index=emotions, columns=inst.ids)
            matrix_ok = bool(mat.notna().all().all())
        if matrix_ok:
            mat.round(1).rename_axis("emotion").to_csv(d / "ecbss_matrix.csv")
        meta = {"model": key, "label": m["label"], "model_id": m["model"], "role": m["role"], "administration": a,
                "readout": m["scoring"]["readout"], "samples_k": None if readout else k,
                "endpoint": m["scoring"]["endpoint"], "temperature": m["scoring"].get("temperature"),
                "reasoning": m["scoring"].get("reasoning"), "seed": CFG["seed"],
                "max_batch_size": CFG["max_batch_size"], "batches_per_emotion": inst.n_batches,
                "randomisation_tags": [j.tag for j in js],
                "instrument_hash": inst.hash, "taxonomy_file": _rel(inst.taxonomy),
                "definitions_file": _rel(inst.def_path), "definitions_sha1": inst.def_sha1,
                "leaves": len(inst.ids), "emotions": len(emotions),
                "calls_done": sum(len(j.done) for j in js), "calls_planned": sum(len(j.items) for j in js),
                "cells_long_rows": int(len(long)), "matrix_complete": matrix_ok,
                "providers": sorted({str(p) for p in long["provider"].dropna().unique()}),
                "assembled_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if readout:
            calls = [r for _, r in rows]
            if matrix_ok:
                long.set_index(["emotion", "leaf_id"])["ecbss_stated"].unstack("leaf_id") \
                    .reindex(index=emotions, columns=inst.ids).rename_axis("emotion").to_csv(d / "ecbss_stated_matrix.csv")
            diag = readout_diagnostics(long, calls)
            (d / "readout_diagnostics.json").write_text(json.dumps(diag, indent=2, default=_py))
            meta["readout_summary"] = {k2: diag[k2] for k2 in ("distinct_values_readout", "distinct_values_stated",
                                                                "r_readout_stated", "share_p_sign_below_0_80")}
        (d / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=_py))
        report.append({"model": key, "a": a, "calls": f"{meta['calls_done']}/{meta['calls_planned']}",
                       "cells": int(len(long)), "matrix": matrix_ok})
    return report


# ── plan: calls, tokens and cost at live prices ──────────────────────────────

def calls_per_model(m: dict) -> int:
    return int(CFG["emotions"]) * n_batches() * len(rep_tags(m))


def smoke_spent() -> float:
    """Spend of every smoke test so far (it counts towards the stage cap)."""
    tot = 0.0
    for p in sorted(SMOKE.rglob("smoke_report_*.json")):   # archived smoke tests at earlier batch sizes count too
        try:
            tot += float(json.loads(p.read_text()).get("spend_usd") or 0.0)
        except (json.JSONDecodeError, ValueError):
            continue
    return tot


def _tokens(m: dict, prof: dict) -> tuple[float, float, float, str]:
    meta = prof.get("_batching") or {}
    s = prof.get(m["key"]) if meta.get("max_batch_size") == int(CFG["max_batch_size"]) else None
    if s and s.get("calls"):
        return s["prompt"] / s["calls"], s["completion"] / s["calls"], s["reasoning"] / s["calls"], "smoke test"
    t = CFG["default_tokens"][m["key"]]
    return float(t["prompt"]), float(t["completion"]), 0.0, "estimate (no smoke test yet)"


def plan(write: bool = True, quiet: bool = False) -> dict:
    """Cost of the whole stage at live prices with measured tokens per call; SystemExit when the
    planned spend with margin, plus what the smoke tests spent, exceeds the cap."""
    prof = json.loads((SMOKE / "token_profile.json").read_text()) if (SMOKE / "token_profile.json").exists() else {}
    cap, margin = float(CFG["cap_usd"]), float(CFG["margin"])
    rows, checks = [], []
    per_call = {}
    for m in CFG["models"]:
        ep = m["scoring"]["endpoint"]
        lv = eng.match_endpoint(eng.live_endpoints(m["model"]), ep)
        needs_lp = m["scoring"]["readout"] == "logprob"
        checks.append({"model": m["key"], "provider": ep["provider"], "live": lv,
                       "flag": "MISSING" if not lv else ("no logprobs" if needs_lp and not lv["logprobs"] else
                                                          ("above ceiling" if not lv["within_ceiling"] else "ok"))})
        price = lv or {"prompt_usd_m": ep["prompt_usd_m"], "completion_usd_m": ep["completion_usd_m"]}
        p_tok, c_tok, r_tok, src = _tokens(m, prof)
        usd_call = (p_tok * price["prompt_usd_m"] + c_tok * price["completion_usd_m"]) / 1e6
        per_call[m["key"]] = usd_call
        n = calls_per_model(m)
        reps = len(rep_tags(m))
        rows.append({"model": m["key"], "label": m["label"], "role": m["role"], "readout": m["scoring"]["readout"],
                     "passes": reps, "k": int(m["scoring"].get("k", 1)) if not needs_lp else 1,
                     "administrations": int(m.get("administrations", 1)), "calls": n,
                     "cells": int(CFG["emotions"]) * int(CFG["expected_leaves"]) * reps,
                     "prompt_tokens_per_call": round(p_tok), "completion_tokens_per_call": round(c_tok),
                     "reasoning_tokens_per_call": round(r_tok), "prompt_usd_m": price["prompt_usd_m"],
                     "completion_usd_m": price["completion_usd_m"], "usd_per_call": usd_call,
                     "usd_per_pass": usd_call * int(CFG["emotions"]) * n_batches(),
                     "usd": usd_call * n, "usd_with_margin": usd_call * n * (1 + margin), "token_source": src})
    df = pd.DataFrame(rows)
    smoke_usd = smoke_spent()
    total = float(df["usd"].sum())
    total_m = float(df["usd_with_margin"].sum())
    committed = total_m + smoke_usd
    # the highest k (<= 5) per cross-provider coder that fits: first a common k, then greedy single steps
    coders = [m for m in CFG["models"] if m["scoring"]["readout"] == "sample_mean"]
    fixed = float(df[df["readout"] == "logprob"]["usd_with_margin"].sum()) + smoke_usd
    pass_m = {r["model"]: r["usd_per_pass"] * (1 + margin) for r in rows}
    common = max([k for k in range(0, 6) if fixed + k * sum(pass_m[m["key"]] for m in coders) <= cap] or [0])
    ks = {m["key"]: common for m in coders}
    while True:
        spent = fixed + sum(ks[c] * pass_m[c] for c in ks)
        up = [c for c in sorted(ks, key=lambda c: pass_m[c]) if ks[c] < 5 and spent + pass_m[c] <= cap]
        if not up:
            break
        ks[up[0]] += 1
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cap_usd": cap, "margin": margin,
           "smoke_spent_usd": smoke_usd, "planned_usd": total, "planned_usd_with_margin": total_m,
           "committed_usd": committed, "within_cap": committed <= cap, "endpoints": checks,
           "by_model": df.to_dict("records"), "affordable_k": {"common": common, "greedy": ks}}
    if write:
        PLAN.mkdir(parents=True, exist_ok=True)
        df.to_csv(PLAN / "cost_plan_by_model.csv", index=False)
        (PLAN / "cost_plan.json").write_text(json.dumps(res, indent=2, default=float))
        md = ["| Model | Readout | Passes | Calls | Tokens per call (prompt / completion) | USD per pass | USD | USD with margin |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in rows:
            md.append(f"| {r['label']} | {r['readout']}{'' if r['readout'] == 'logprob' else ', k = ' + str(r['k'])} | "
                      f"{r['passes']} | {r['calls']:,} | {r['prompt_tokens_per_call']:,} / {r['completion_tokens_per_call']:,} | "
                      f"{r['usd_per_pass']:.2f} | {r['usd']:.2f} | {r['usd_with_margin']:.2f} |")
        md.append(f"| **Total** | | | {int(df['calls'].sum()):,} | | | **{total:.2f}** | **{total_m:.2f}** |")
        md += ["", f"Smoke tests spent USD {smoke_usd:.2f}. Committed (plan with {int(margin * 100)}% margin plus smoke "
               f"tests): USD {committed:.2f} of the USD {cap:.2f} cap. Prices checked {res['checked_utc']}; token source: "
               + ", ".join(sorted({r['token_source'] for r in rows})) + ".",
               f"Highest common k for the cross-provider coders within the cap: {common}; greedy per model: "
               + ", ".join(f"{c} {v}" for c, v in ks.items()) + "."]
        (PLAN / "cost_table.md").write_text("\n".join(md) + "\n")
    if not quiet:
        cols = ["model", "readout", "passes", "calls", "prompt_tokens_per_call", "completion_tokens_per_call",
                "usd_per_pass", "usd", "usd_with_margin", "token_source"]
        with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
            print(df[cols].to_string(index=False))
        print(f"TOTAL USD {total:.2f}  (with {int(margin * 100)}% margin: {total_m:.2f}); smoke tests USD {smoke_usd:.2f}; "
              f"committed USD {committed:.2f} of cap USD {cap:.2f}")
        print(f"highest common k within the cap: {common}; greedy per model: {ks}")
        for c in checks:
            lv = c["live"]
            print(f"  {c['model']:9s} {c['provider']:10s} -> {lv['tag'] if lv else '-'}  "
                  f"{(lv['prompt_usd_m'] if lv else float('nan')):.3f}/{(lv['completion_usd_m'] if lv else float('nan')):.3f} "
                  f"per M  {c['flag']}")
    if committed > cap:
        raise SystemExit(f"PLAN EXCEEDS THE CAP: USD {committed:.2f} committed (plan with margin plus smoke tests) "
                         f"> cap USD {cap:.2f}. Lower k in config/leaf_rescore.yaml (affordable: {ks}).")
    bad = [c for c in checks if c["flag"] in ("MISSING", "no logprobs")]
    if bad:
        raise SystemExit("endpoint problem: " + ", ".join(f"{c['model']} {c['flag']}" for c in bad))
    return res


# ── smoke test ───────────────────────────────────────────────────────────────

def smoke(max_usd: float, reserve_usd: float, only: str | None) -> None:
    SMOKE.mkdir(parents=True, exist_ok=True)
    inst = Instrument(require_definitions=False)
    acct = eng._account()
    if acct is None:
        raise SystemExit("smoke test not started: the OpenRouter balance could not be read")
    room = acct["balance"] - reserve_usd
    if acct["key_remaining"] is not None:
        room = min(room, acct["key_remaining"] - 0.10)
    print(f"OpenRouter balance USD {acct['balance']:.2f}; reserve USD {reserve_usd:.2f}; room USD {room:.2f}")
    if room < max_usd:
        raise SystemExit(f"smoke test not started: the balance leaves USD {room:.2f} above the reserve, "
                         f"less than the smoke cap of USD {max_usd:.2f}")
    SPEND.cap = max_usd
    sm = CFG["smoke"]
    nb = inst.n_batches
    largest = -(-len(inst.ids) // nb)
    report: dict = {}
    for m in _models(only):
        a, s, tag = rep_tags(m)[0]
        if m["scoring"]["readout"] == "logprob":
            items = [(e, b, tuple(lv), f"{m['key']}/{tag}/{e}/b{b:02d}") for e in sm["primary_emotions"]
                     for b, lv in enumerate(draw_batches(m["key"], tag, e, inst.ids, nb), 1)]
        else:
            e = sm["coder_emotion"]
            draw = draw_batches(m["key"], tag, e, inst.ids, nb)
            items = [(e, b, tuple(draw[b - 1]), f"{m['key']}/{tag}/{e}/b{b:02d}") for b in sm["coder_batches"]]
        if not any(len(x[2]) == largest for x in items):
            raise SystemExit(f"smoke selection for {m['key']} has no call of the largest batch size ({largest})")
        print(f"[{m['key']}] {m['model']}: {len(items)} calls")
        rows = eng.par(items, lambda x, m=m: score_batch(m, inst, x, smoke=True), f"{m['key']} leaf ECBSS", workers=16)
        ok = [r for r in rows if r.get("status") == "ok"]
        cells = [c for r in ok for c in explode(r, inst)]
        vals = [c["ecbss"] for c in cells]
        summ = {"calls_ok": f"{len(ok)}/{len(items)}",
                "calls_ok_by_batch_size": {str(n): f"{sum(1 for r in ok if r['batch_size'] == n)}/"
                                           f"{sum(1 for x in items if len(x[2]) == n)}"
                                           for n in sorted({len(x[2]) for x in items}, reverse=True)},
                "largest_call_ok": any(r["batch_size"] == largest for r in ok),
                "items_read": f"{sum(len(r['ecbss']) for r in ok)}/{sum(len(x[2]) for x in items)}",
                "every_item_read": all(len(r["ecbss"]) == r["batch_size"] for r in ok) and len(ok) == len(items),
                "answered_in_presented_order": f"{sum(1 for r in ok if r.get('presented_order'))}/{len(ok)}",
                "distinct_values": len({round(float(v), 1) for v in vals}),
                "failed_attempts": {k2: n for (mk, k2), n in ERRS.items() if mk == m["key"]},
                "retries": eng.RETRIES.get(m["key"], 0),
                "errors": sorted({str(r.get("status"))[:160] for r in rows if r.get("status") != "ok"}),
                "providers": sorted({str(r.get("provider")) for r in ok})}
        if ok and "stated" in ok[0]:
            st = [c["ecbss_stated"] for c in cells]
            summ.update({"distinct_values_stated": len(set(st)),
                         "split_number_guard_triggered": ERRS.get((m["key"], "split number"), 0),
                         "stated_share_multiple_of_50": round(float(np.mean([v % 50 == 0 for v in st])), 3),
                         "n_candidates_min": int(min(c["n_candidates"] for c in cells)),
                         "n_candidates_mean": round(float(np.mean([c["n_candidates"] for c in cells])), 2),
                         "p_mode_median": round(float(np.median([c["p_mode"] for c in cells])), 3),
                         "share_p_sign_below_0_80": round(float(np.mean([c["p_sign"] < 0.8 for c in cells])), 3),
                         "mean_abs_readout_minus_stated": round(float(np.mean([abs(c["ecbss"] - c["ecbss_stated"])
                                                                                for c in cells])), 1),
                         "every_leaf_once_per_emotion": all(
                             sorted(c["leaf_id"] for c in cells if c["emotion"] == e) == sorted(inst.ids)
                             for e in sm["primary_emotions"])})
        report[m["key"]] = {"summary": summ, "rows": rows}
        if cells:
            pd.DataFrame(cells).to_csv(SMOKE / f"cells_{m['key']}.csv", index=False)
        print(json.dumps(summ))
    prof: dict = {"_batching": {"max_batch_size": int(CFG["max_batch_size"]), "n_batches": nb,
                                "instrument_hash": inst.hash}}
    for row in SPEND.table():
        prof[row["model"]] = {k2: row[k2] for k2 in ("calls", "prompt", "completion", "reasoning", "usd")}
    old = json.loads((SMOKE / "token_profile.json").read_text()) if (SMOKE / "token_profile.json").exists() else {}
    if (old.get("_batching") or {}).get("max_batch_size") != int(CFG["max_batch_size"]):
        old = {}                                       # measured at another batch size: not reused
    old.update(prof)
    (SMOKE / "token_profile.json").write_text(json.dumps(old, indent=2))
    (SMOKE / f"smoke_report_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(
        {"spend_usd": round(SPEND.total, 6), "cap_usd": max_usd, "instrument_hash": inst.hash,
         "definitions_missing": inst.missing, "family_mismatch": inst.family_mismatch,
         "by_task": SPEND.table(), "models": report}, indent=2, default=_py))
    if inst.missing:
        print(f"note: {len(inst.missing)} leaves had no definition in this smoke test (labels only)")
    print(f"smoke spend USD {SPEND.total:.4f}")


# ── full run ─────────────────────────────────────────────────────────────────

def run(max_usd: float, only: str | None, reserve_usd: float) -> None:
    inst = Instrument(require_definitions=True)
    plan(write=True, quiet=True)                       # live prices; stops when the plan exceeds the cap
    OUT.mkdir(parents=True, exist_ok=True)
    SPEND.load_ledger(OUT / "spend_ledger.jsonl")
    approved = min(max_usd, float(CFG["cap_usd"])) - smoke_spent()   # the smoke tests count towards the stage cap
    cap, acct = eng.account_cap(approved, reserve_usd)
    SPEND.cap = cap
    emotions = emotions_list()
    if len(emotions) != int(CFG["emotions"]):
        raise SystemExit(f"{len(emotions)} emotions in the lexicon, expected {CFG['emotions']}")
    models = _models(only)
    jobs = build_jobs(models, emotions, inst)
    for j in jobs:
        j.load()
    dash = eng.Dashboard(models, jobs, approved, reserve_usd, acct, title=TITLE, out_dir=OUT)
    if SPEND.over():
        dash.render(final=True)
        print("Nothing started: the cap (approved cap minus smoke tests, account balance minus the reserve, key limit) is reached.")
        return
    eng.execute(jobs, dash, eng.make_pools(models, int(CFG.get("workers", 24))))
    rep = assemble_outputs(jobs, inst, emotions)
    dash.render(final=True)
    meta = {"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "spend_usd_all_runs": round(SPEND.total, 4),
            "spend_usd_this_run": round(SPEND.total - SPEND.prior, 4), "cap_usd": round(cap, 4), "stopped": STOP_WHY[0],
            "instrument_hash": inst.hash,
            "parts": {f"{j.m['key']}/{j.slug}": {"done": len(j.done), "of": len(j.items), "failed": len(j.failed)} for j in jobs},
            "failed_attempts": {f"{k}/{kind}": n for (k, kind), n in sorted(ERRS.items())},
            "by_task": SPEND.table(), "assembled": rep}
    (OUT / f"run_metadata_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(meta, indent=2, default=_py))
    left = [f"{j.m['key']}/{j.slug}" for j in jobs if not j.complete]
    print("\nAll parts complete." if not left else f"\nIncomplete parts ({len(left)}): " + ", ".join(left)
          + "\nRerun the same command to resume them.")


def assemble_only(only: str | None) -> None:
    """Rebuild every output file from the caches; no requests."""
    inst = Instrument(require_definitions=False)
    emotions = emotions_list()
    jobs = build_jobs(_models(only), emotions, inst)
    for j in jobs:
        j.load()
        print(f"{j.m['key']:9s} {j.name:22s} {len(j.done):>6,}/{len(j.items):<6,} {'complete' if j.complete else ''}")
    for r in assemble_outputs(jobs, inst, emotions):
        print(r)


def balance(reserve_usd: float) -> None:
    """Top-up check (free): the account room above the reserve against what the run still needs."""
    acct = eng._account()
    if acct is None:
        raise SystemExit("the OpenRouter balance could not be read")
    room = acct["balance"] - reserve_usd
    if acct["key_remaining"] is not None:
        room = min(room, acct["key_remaining"] - 0.10)
    planp = PLAN / "cost_plan.json"
    if not planp.exists():
        raise SystemExit("no plan yet: run the plan subcommand first")
    pl = json.loads(planp.read_text())
    led = OUT / "spend_ledger.jsonl"
    spent = sum(float(json.loads(x).get("usd") or 0) for x in led.read_text().splitlines() if x.strip()) if led.exists() else 0.0
    need = max(0.0, float(pl["planned_usd_with_margin"]) - spent)
    print(f"OpenRouter balance USD {acct['balance']:.2f}; reserve USD {reserve_usd:.2f}; room USD {room:.2f}")
    print(f"plan with margin USD {pl['planned_usd_with_margin']:.2f} (prices of {pl['checked_utc']}); run spend so far "
          f"USD {spent:.2f}; still needed USD {need:.2f}")
    print("ENOUGH: the run can complete within the room" if room >= need else
          f"TOP UP: add at least USD {need - room:.2f} (the run stops at the reserve and resumes after a top-up)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["plan", "balance", "smoke", "run", "assemble"])
    ap.add_argument("--max-usd", type=float, default=None, help="hard cap over all runs of this stage (required for smoke and run)")
    ap.add_argument("--reserve-usd", type=float, default=None, help="keep this amount on the OpenRouter account")
    ap.add_argument("--only", default="", help="comma-separated model keys")
    ap.add_argument("--key-file", default="", help="env file holding OPENROUTER_API_KEY (read, never printed)")
    a = ap.parse_args()
    if a.key_file:
        eng.load_key_file(a.key_file)
    reserve = float(CFG["reserve_usd"]) if a.reserve_usd is None else a.reserve_usd
    if a.part == "plan":
        plan()
        return
    if a.part == "balance":
        balance(reserve)
        return
    if a.part == "assemble":
        assemble_only(a.only or None)
        return
    if a.max_usd is None:
        raise SystemExit("--max-usd is required for paid parts")
    if a.part == "smoke":
        smoke(a.max_usd, reserve, a.only or None)
    else:
        run(a.max_usd, a.only or None, reserve)


if __name__ == "__main__":
    main()
