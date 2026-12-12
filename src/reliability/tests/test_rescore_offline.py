"""Offline checks of the rescoring engine and of Stage 23 (leaf-level ECBSS), with a fake OpenRouter.

    .venv/bin/python src/reliability/tests/test_rescore_offline.py

No request leaves the machine: the engine's HTTP session, the account check and the live price
lookup are replaced by a fake that answers like the pinned endpoints (DeepSeek-style tokens with
top-20 log-probabilities for the readout, plain JSON for the sampled coders). Faults are injected on
the first attempt of some calls (HTTP 500, a number split across tokens, a stated value that differs
from the token stream, a missing item, an answer in shuffled order) to exercise the checks and the
retry ladder. Every output goes to a temporary directory.

Covered: randomisation reproducible and distinct, every leaf exactly once per (emotion,
administration or sample), the batch partition, item-to-leaf mapping, the readout order check, cache
and resume without paying twice, the spend cap, assembly (long CSV, cells, matrices, diagnostics), the
smoke test, the plan, and a Stage 22 run through the refactored engine.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/reliability"))

import _lib as rl  # noqa: E402
import _rescore_engine as eng  # noqa: E402


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


m09 = _load("leaf_rescore", "src/reliability/09_leaf_rescore.py")
m06 = _load("full_rescore", "src/reliability/06_full_rescore.py")

TMP = Path(tempfile.mkdtemp(prefix="rescore_offline_"))
EMOS = ["alarmed", "amused", "curious"]


# ── fake OpenRouter ──────────────────────────────────────────────────────────

def true_value(emotion: str, label: str) -> int:
    """The fake model's answer for a pairing: a multiple of 10 in [-900, 900], fixed per pairing."""
    h = int(hashlib.sha1(f"{emotion}|{label}".encode()).hexdigest()[:8], 16)
    return (h % 181 - 90) * 10


def readout_of(v: int) -> float:
    """What the readout must return for a stated value under the fake's candidate distribution."""
    mag = abs(v)
    ev = 0.6 * mag + 0.4 * (mag - 50 if mag >= 50 else mag + 50)
    return (-1 if v < 0 else 1) * ev


def _tok(t: str, tops: list[tuple[str, float]] | None = None) -> dict:
    return {"token": t, "logprob": 0.0, "top_logprobs": [{"token": x, "logprob": math.log(p)} for x, p in (tops or [])]}


NUM = re.compile(r"(?P<num>(?: ?-)?\d+)|(?P<ws>\s+)|(?P<txt>[^\s\d-]+|-)")


def fake_tokens(content: str, split: bool = False) -> list[dict]:
    """DeepSeek-like tokens: numbers up to three digits are one token (1000 -> 100 + 0), with a
    candidate distribution at every number and a sign alternative before it. split=True writes the
    first ECBSS value of three digits as two tokens, as a tokenizer that splits numbers would."""
    toks: list[dict] = []
    did_split = False
    for mt in NUM.finditer(content):
        if mt.group("num"):
            s = mt.group("num")
            digits = s.lstrip(" -")
            lead = s[: len(s) - len(digits)]
            if lead:
                toks.append(_tok(lead, [(lead, 0.75), (" ", 0.25)]))
            elif toks and toks[-1]["token"] == " ":
                toks[-1] = _tok(" ", [(" ", 0.8), (" -", 0.2)])
            n = int(digits)
            alt = str(n - 50 if n >= 50 else n + 50)
            after_key = content[: mt.start()].rstrip().endswith('"ecbss":')
            if split and after_key and not did_split and len(digits) == 3:
                toks += [_tok(digits[0], [(digits[0], 1.0)]), _tok(digits[1:], [(digits[1:], 1.0)])]
                did_split = True
            elif digits == "1000":
                toks += [_tok("100", [("100", 0.6), ("95", 0.4)]), _tok("0", [("0", 1.0)])]
            elif len(digits) <= 3:
                toks.append(_tok(digits, [(digits, 0.6), (alt, 0.4)]))
            else:
                toks += [_tok(digits[i:i + 3], [(digits[i:i + 3], 1.0)]) for i in range(0, len(digits), 3)]
        else:
            toks.append(_tok(mt.group(0)))
    return toks


class FakeResponse:
    def __init__(self, status: int, body: dict | None = None, text: str = "") -> None:
        self.status_code, self._body, self.text = status, body or {}, text or json.dumps(body or {})

    def json(self) -> dict:
        return self._body


class FakeAPI:
    """Answers chat completions like the pinned endpoints; first-attempt faults on some prompts."""

    FAULTS = ["http500", "split", "mismatch", "missing", "shuffled"]

    def __init__(self, fault_every: int = 6, stop_after: int | None = None, cost: float = 1e-4) -> None:
        self.lock = threading.Lock()
        self.calls = 0
        self.seen: dict[str, int] = {}
        self.first = {True: 0, False: 0}      # first attempts, with and without log-probabilities
        self.faults: dict[str, int] = {}
        self.fault_every, self.stop_after, self.cost = fault_every, stop_after, cost
        self.rng = np.random.default_rng(7)

    def _fault(self, attempt: int, logprobs: bool) -> str | None:
        """Every fault_every-th first attempt fails, the fault kinds in rotation (separately for calls
        with and without log-probabilities, so the readout sees every kind)."""
        if attempt > 0 or not self.fault_every:
            return None
        self.first[logprobs] += 1
        n = self.first[logprobs]
        return None if n % self.fault_every else self.FAULTS[(n // self.fault_every) % len(self.FAULTS)]

    def post(self, url, headers=None, json=None, timeout=None):  # noqa: A002 - requests signature
        p = json
        system, user = p["messages"][0]["content"], p["messages"][1]["content"]
        digest = hashlib.sha1((system + user).encode()).hexdigest()
        with self.lock:
            self.calls += 1
            if self.stop_after is not None and self.calls > self.stop_after:
                return FakeResponse(402, text='{"error": "Insufficient credits"}')
            attempt = self.seen.get(digest, 0)
            self.seen[digest] = attempt + 1
            fault = self._fault(attempt, bool(p.get("logprobs")))
            if fault:
                self.faults[fault] = self.faults.get(fault, 0) + 1
            noise = int(self.rng.choice([-30, 0, 30]))
        if fault == "http500":
            return FakeResponse(500, text="upstream error")
        logprobs = bool(p.get("logprobs"))
        content = self._answer(system, user, fault, noise if not logprobs else 0)
        body = {"id": "gen-" + digest[:12], "provider": "FakeProvider",
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": len(system + user) // 4, "completion_tokens": len(content) // 3,
                          "completion_tokens_details": {"reasoning_tokens": 0}, "cost": self.cost}}
        if logprobs:
            toks = fake_tokens(content, split=fault == "split")
            if fault == "mismatch":  # the token stream differs from the stated JSON at one value
                for t in toks[::-1]:
                    if re.fullmatch(r"\d{2,3}", t["token"]):
                        t["token"] = str(int(t["token"]) + 10)
                        break
            body["choices"][0]["logprobs"] = {"content": toks}
        return FakeResponse(200, body)

    def _answer(self, system: str, user: str, fault: str | None, noise: int) -> str:
        if "Rate the ECBSS of each of the" in user:                      # Stage 23 batch
            emotion = re.search(r'Emotional state: "(.+?)"', user).group(1)
            items = re.findall(r"^(i\d\d)\. ([^:\n]+)", user, re.M)
            vals = [(c, max(-1000, min(1000, true_value(emotion, lab) + noise))) for c, lab in items]
            if fault == "missing":
                vals = vals[:-1]
            if fault == "shuffled":
                vals = vals[1:] + vals[:1]
            return json.dumps({"scores": [{"item": c, "ecbss": v} for c, v in vals]}, indent=2)
        if "Cognitive bias family:" in user:                            # Stage 22 cell
            emotion = re.search(r'Emotional state: "(.+?)"', user).group(1)
            fam = re.search(r'Cognitive bias family: "(.+?)"', user).group(1)
            v = true_value(emotion, fam) + noise
            return json.dumps({"ecbss": v, "direction": "amplify" if v > 0 else "attenuate", "confidence": 70,
                               "rationale": "fake"})
        if "Emotion term:" in user:                                     # Stage 22 V-A-C-U-S
            emotion = user.splitlines()[0].split(":", 1)[1].strip()
            return json.dumps({"emotion": emotion, "scores": {d: {"right_pole_score_0_1000": 100 + 150 * i,
                                                                  "confidence_0_1": 0.8, "note": "fake"}
                                                              for i, d in enumerate(rl.DIMS)}, "rationale": "fake"})
        return json.dumps({**{d: 10 * (i - 2) for i, d in enumerate(rl.DIMS)}, "rationale": "fake"})  # profiles


def fake_endpoints(model: str) -> list[dict]:
    for cfg in (m09.CFG, m06.CFG):
        for m in cfg["models"]:
            if m["model"] == model:
                ep = m["scoring"]["endpoint"]
                return [{"tag": ep["provider"] + "/fp8", "quantization": (ep.get("quantizations") or ["fp8"])[0],
                         "pricing": {"prompt": ep["prompt_usd_m"] / 1e6, "completion": ep["completion_usd_m"] / 1e6},
                         "supported_parameters": ["logprobs", "top_logprobs"]}]
    return []


def install(api: FakeAPI) -> None:
    eng._SESSION.post = api.post                      # type: ignore[method-assign]
    eng._account = lambda: {"balance": 100.0, "key_remaining": None, "t": time.time()}
    eng.live_endpoints = fake_endpoints
    eng.time.sleep = lambda s: None                   # no back-off waits offline
    eng.os.environ["OPENROUTER_API_KEY"] = "offline-test"


def reset() -> None:
    eng.STOP.clear()
    eng.STOP_WHY[0] = ""
    eng.SPEND.__init__()
    eng.RETRIES.clear()
    eng.LAST_ERR.clear()
    m09.ERRS.clear()


def setup_stage23(name: str, k: int = 3) -> Path:
    base = TMP / name
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    leaves = m09.load_leaves(m09.taxonomy_path())
    defs = {x["leaf_id"]: {"label": x["leaf_id"].replace("_", " ").capitalize(),
                           "definition": f"Test definition of the {x['leaf_id'].replace('_', ' ')} pattern.",
                           "family": x["family"], "cluster": x["cluster"]} for x in leaves}
    (base / "leaf_definitions.json").write_text(json.dumps(defs))
    cfg = copy.deepcopy(BASE_CFG)
    cfg["definitions_file"] = str(base / "leaf_definitions.json")
    cfg["emotions"] = len(EMOS)
    for m in cfg["models"]:
        if m["scoring"]["readout"] == "sample_mean":
            m["scoring"]["k"] = k
        m["workers"] = {"scoring": 8}
    m09.CFG = cfg
    m09.OUT, m09.PLAN, m09.SMOKE = base / "outputs", base / "plan", base / "smoke"
    m09.emotions_list = lambda: list(EMOS)
    reset()
    return base


BASE_CFG = copy.deepcopy(m09.CFG)


# ── tests ────────────────────────────────────────────────────────────────────

def test_randomisation_and_partition() -> None:
    ids = [x["leaf_id"] for x in m09.load_leaves(m09.taxonomy_path())]
    assert len(ids) == 241
    a = m09.draw_batches("v41flash", "a1", "alarmed", ids, 16, seed=1)
    assert a == m09.draw_batches("v41flash", "a1", "alarmed", ids, 16, seed=1), "not reproducible"
    sizes = [len(b) for b in a]
    assert sizes == [16] + [15] * 15, sizes
    flat = [x for b in a for x in b]
    assert sorted(flat) == sorted(ids) and len(set(flat)) == 241, "a leaf is missing or repeated"
    others = [m09.draw_batches("v41flash", "a2", "alarmed", ids, 16, seed=1),
              m09.draw_batches("v41flash", "a1", "amused", ids, 16, seed=1),
              m09.draw_batches("haiku", "a1", "alarmed", ids, 16, seed=1),
              m09.draw_batches("v41flash", "a1", "alarmed", ids, 16, seed=2)]
    for o in others:
        assert o != a, "different administration, emotion, model or seed gave the same batching"
        assert sorted(x for b in o for x in b) == sorted(ids)
    # positions spread: over many emotions, each leaf lands in many batches and positions
    pos = {}
    for e in [f"e{i}" for i in range(60)]:
        for bi, b in enumerate(m09.draw_batches("glm", "a1s1", e, ids, 16, seed=3)):
            for p, lf in enumerate(b):
                pos.setdefault(lf, set()).add((bi, p))
    assert np.mean([len(v) for v in pos.values()]) > 40
    # families are mixed within batches
    fam = {x["leaf_id"]: x["family"] for x in m09.load_leaves(m09.taxonomy_path())}
    assert min(len({fam[x] for x in b}) for b in a) >= 5


def test_prompt_and_parse() -> None:
    setup_stage23("prompt")
    inst = m09.Instrument(require_definitions=True)
    leaves = m09.draw_batches("v41flash", "a1", "alarmed", inst.ids, 16)[3]
    user = inst.user_prompt("alarmed", leaves)
    assert user.count('Emotional state: "alarmed"') == 1
    codes = re.findall(r"^(i\d\d)\. ", user, re.M)
    assert codes == [m09.code(p) for p in range(1, len(leaves) + 1)]
    for fk in rl.BIAS_FAMILY_DESCRIPTIONS:  # the family is never shown
        assert fk not in user and fk.replace("_", " ").title() not in user
    assert "bias family" not in inst.system and "Use the full range and intermediate values" in inst.system
    body = {"choices": [{"message": {"content": json.dumps({"scores": [{"item": c, "ecbss": 10} for c in codes]})}}]}
    assert len(m09.parse_scores(body, codes)) == len(codes)
    bad = {"choices": [{"message": {"content": json.dumps({"scores": [{"item": c, "ecbss": 10} for c in codes[:-1]]})}}]}
    try:
        m09.parse_scores(bad, codes)
        raise AssertionError("a missing item passed")
    except ValueError as exc:
        assert str(exc).startswith("count")


def test_readout_checks() -> None:
    from cbias.scoring import probability_weighted as pw
    content = json.dumps({"scores": [{"item": "i01", "ecbss": -350}, {"item": "i02", "ecbss": 420},
                                     {"item": "i03", "ecbss": 0}]}, indent=2)
    vals = pw.read_values(fake_tokens(content), "ecbss")
    assert [v["stated"] for v in vals] == [-350, 420, 0]
    assert abs(vals[0]["value"] - readout_of(-350)) < 1e-9 and abs(vals[1]["value"] - readout_of(420)) < 1e-9
    assert vals[0]["p_sign"] == 0.75 and abs(vals[1]["p_sign"] - 0.8) < 1e-9
    stated = [("i01", -350), ("i02", 420), ("i03", 0)]
    m09.verify_readout(stated, vals)
    for bad, kind in ((stated[:2], "count"), ([("i01", -350), ("i02", 430), ("i03", 0)], "order")):
        try:
            m09.verify_readout(bad, vals)
            raise AssertionError(f"{kind} mismatch passed")
        except ValueError as exc:
            assert str(exc).startswith(kind)
    try:
        pw.read_values(fake_tokens(content, split=True), "ecbss")
        raise AssertionError("split number passed the guard")
    except ValueError as exc:
        assert "split across tokens" in str(exc)


def _check_outputs(base: Path, inst, k: int) -> None:
    out = base / "outputs"
    lab = {i: inst.meta[i]["label"] for i in inst.ids}
    # primary: two administrations, each the readout of every cell; item -> leaf mapping exact
    for a in (1, 2):
        d = out / "v41flash" / f"a{a}"
        long = pd.read_csv(d / "cells_long.csv")
        assert len(long) == len(EMOS) * 241 and not long.duplicated(["emotion", "leaf_id"]).any()
        for col in ("emotion", "leaf_id", "family", "cluster", "batch", "position", "batch_size", "call_id"):
            assert long[col].notna().all(), col
        exp_state = long.apply(lambda r: true_value(r["emotion"], lab[r["leaf_id"]]), axis=1)
        assert (long["ecbss_stated"] == exp_state).all(), "stated value mapped to the wrong leaf"
        exp = long.apply(lambda r: readout_of(true_value(r["emotion"], lab[r["leaf_id"]])), axis=1)
        assert np.allclose(long["ecbss"], exp), "readout value mapped to the wrong leaf"
        # randomisation fields agree with the draw
        for e in EMOS:
            draw = m09.draw_batches("v41flash", f"a{a}", e, inst.ids, 16)
            sub = long[long["emotion"] == e]
            for _, r in sub.iterrows():
                assert draw[r["batch"] - 1][r["position"] - 1] == r["leaf_id"]
                assert r["batch_size"] == len(draw[r["batch"] - 1])
            assert sorted(sub["leaf_id"]) == sorted(inst.ids)
        mat = pd.read_csv(d / "ecbss_matrix.csv", index_col="emotion")
        assert mat.shape == (len(EMOS), 241) and list(mat.columns) == inst.ids and list(mat.index) == EMOS
        assert np.allclose(mat.loc["amused", inst.ids[5]],
                           round(readout_of(true_value("amused", lab[inst.ids[5]])), 1))
        st = pd.read_csv(d / "ecbss_stated_matrix.csv", index_col="emotion")
        assert st.shape == (len(EMOS), 241)
        diag = json.loads((d / "readout_diagnostics.json").read_text())
        assert diag["values_read_per_call_equal_batch_size"] and diag["cells"] == len(EMOS) * 241
        meta = json.loads((d / "run_metadata.json").read_text())
        assert meta["matrix_complete"] and meta["calls_done"] == len(EMOS) * 16
    a1 = pd.read_csv(out / "v41flash/a1/cells_long.csv").set_index(["emotion", "leaf_id"])
    a2 = pd.read_csv(out / "v41flash/a2/cells_long.csv").set_index(["emotion", "leaf_id"])
    assert (a1["call_id"] != a2["call_id"]).all()
    assert (a1["batch"].astype(str) + a1["position"].astype(str) != a2["batch"].astype(str) + a2["position"].astype(str)).mean() > 0.8
    # coders: k samples per cell from k different calls; the cell is the sign-conditioned mean
    for key in ("haiku", "luna", "muse", "glm"):
        d = out / key / "a1"
        long = pd.read_csv(d / "cells_long.csv")
        assert len(long) == len(EMOS) * 241 * k and not long.duplicated(["emotion", "leaf_id", "sample"]).any()
        assert (long.groupby(["emotion", "leaf_id"])["call_id"].nunique() == k).all()
        cells = pd.read_csv(d / "cells.csv")
        assert len(cells) == len(EMOS) * 241 and (cells["n_samples"] == k).all()
        for _, r in cells.sample(40, random_state=1).iterrows():
            vals = json.loads(r["ecbss_samples"])
            assert abs(r["ecbss"] - eng.sign_conditioned(vals)[0]) < 1e-9
            assert abs(r["ecbss_mean_all"] - np.mean(vals)) < 1e-9
            base_v = true_value(r["emotion"], lab[r["leaf_id"]])
            assert all(abs(v - base_v) <= 30 for v in vals), "sample mapped to the wrong leaf"
        mat = pd.read_csv(d / "ecbss_matrix.csv", index_col="emotion")
        assert mat.shape == (len(EMOS), 241)


def test_run_resume_and_assemble() -> None:
    k = 3
    base = setup_stage23("run", k=k)
    inst = m09.Instrument(require_definitions=True)
    total_calls = len(EMOS) * 16 * (2 + 4 * k)
    # run 1: OpenRouter refuses (HTTP 402) after 150 calls -> the run stops; finished items are cached
    api1 = FakeAPI(stop_after=150, fault_every=4)
    install(api1)
    m09.run(max_usd=50, only=None, reserve_usd=2.70)
    assert eng.STOP.is_set() and "credits" in eng.STOP_WHY[0]
    cached = {}
    for p in (base / "outputs").glob("*/cache/*.jsonl"):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            cached[r["_id"] + "|" + p.stem + "|" + p.parent.parent.name] = r
    n1 = len(cached)
    assert 0 < n1 < total_calls, n1
    ledger1 = sum(json.loads(x)["usd"] for x in (base / "outputs/spend_ledger.jsonl").read_text().splitlines())
    # run 2: resumes; no cached item is requested again
    reset()
    kinds1 = {kind for (_, kind) in m09.ERRS}
    api2 = FakeAPI(fault_every=4)
    install(api2)
    m09.run(max_usd=50, only=None, reserve_usd=2.70)
    assert not eng.STOP.is_set(), eng.STOP_WHY[0]
    assert abs(eng.SPEND.prior - ledger1) < 1e-9, "the ledger did not carry the spend over the restart"
    cached_digests = {hashlib.sha1((inst.system + inst.user_prompt(r["emotion"], r["leaves"])).encode()).hexdigest()
                      for r in cached.values()}
    assert not cached_digests & set(api2.seen), "a cached item was requested again"
    assert len(set(api2.seen)) == total_calls - n1, (len(set(api2.seen)), total_calls, n1)
    assert sum(api2.faults.values()) > 0 and set(api2.faults) >= {"http500", "split", "mismatch", "missing"}
    kinds = kinds1 | {kind for (_, kind) in m09.ERRS}
    assert {"split number", "order", "count"} <= kinds, kinds
    _check_outputs(base, inst, k)
    # shuffled answers were mapped by item code (and flagged)
    long = pd.read_csv(base / "outputs/v41flash/a1/cells_long.csv")
    assert (~long["presented_order"]).any() or (~pd.read_csv(base / "outputs/haiku/a1/cells_long.csv")["presented_order"]).any()
    # assemble from the caches alone reproduces the outputs
    before = {p: p.read_bytes() for p in (base / "outputs").glob("*/a*/*") if p.name != "run_metadata.json"}
    m09.assemble_only(None)
    after = {p: p.read_bytes() for p in (base / "outputs").glob("*/a*/*") if p.name != "run_metadata.json"}
    assert before == after, "assemble does not reproduce the run outputs"


def test_spend_cap() -> None:
    base = setup_stage23("cap", k=1)
    api = FakeAPI(fault_every=0, cost=0.05)
    install(api)
    m09.SMOKE.mkdir(parents=True)
    (m09.SMOKE / "smoke_report_x.json").write_text(json.dumps({"spend_usd": 49.0}))   # leaves USD 1.00 of the cap
    m09.run(max_usd=50, only="v41flash", reserve_usd=2.70)
    led = [json.loads(x) for x in (base / "outputs/spend_ledger.jsonl").read_text().splitlines()]
    workers = 8
    assert 20 <= len(led) <= 20 + workers, len(led)
    assert eng.SPEND.over()


def test_plan() -> None:
    setup_stage23("plan", k=5)
    install(FakeAPI())
    m09.CFG["emotions"] = 239
    res = m09.plan(write=True, quiet=True)
    assert res["within_cap"] and (m09.PLAN / "cost_table.md").exists()
    by = {r["model"]: r for r in res["by_model"]}
    assert by["v41flash"]["calls"] == 239 * 16 * 2 and by["haiku"]["calls"] == 239 * 16 * 5
    m09.CFG["cap_usd"] = 1.0
    try:
        m09.plan(write=False, quiet=True)
        raise AssertionError("a plan over the cap passed")
    except SystemExit as exc:
        assert "EXCEEDS THE CAP" in str(exc)


def test_smoke_offline() -> None:
    setup_stage23("smoke", k=5)
    api = FakeAPI()
    install(api)
    m09.smoke(0.25, 2.70, None)
    rep = json.loads(next(m09.SMOKE.glob("smoke_report_*.json")).read_text())
    s = rep["models"]["v41flash"]["summary"]
    assert s["calls_ok"] == "32/32" and s["every_item_read"] and s["every_leaf_once_per_emotion"]
    assert rep["models"]["glm"]["summary"]["calls_ok"] == "4/4"
    prof = json.loads((m09.SMOKE / "token_profile.json").read_text())
    assert prof["v41flash"]["calls"] >= 32


def test_sign_conditioned_matches_stage22_formula() -> None:
    def original(vals):
        pos, neg = [v for v in vals if v >= 0], [v for v in vals if v < 0]
        side = pos if len(pos) > len(neg) else neg if len(neg) > len(pos) else (pos if sum(vals) >= 0 else neg)
        return float(np.mean(side)) if side else 0.0
    rng = np.random.default_rng(0)
    for _ in range(2000):
        vals = [int(x) for x in rng.integers(-1000, 1001, size=int(rng.integers(1, 6)))]
        if rng.random() < 0.2:
            vals[0] = 0
        assert eng.sign_conditioned(vals)[0] == original(vals)


def test_stage22_run_through_engine() -> None:
    reset()
    api = FakeAPI()
    install(api)
    out = TMP / "stage22" / "outputs"
    m06.OUT = out
    m06.CFG["models"][0]["estimator_check"]["emotions"] = 2
    lex = rl.load_emotion_lexicon
    m06.rl.load_emotion_lexicon = lambda: ["alarmed", "amused"]
    try:
        m06.run(max_usd=5, only="v41flash,haiku", parts="scoring", reserve_usd=2.70)
    finally:
        m06.rl.load_emotion_lexicon = lex
    assert not eng.STOP.is_set(), eng.STOP_WHY[0]
    for a in (1, 2):
        mat = pd.read_csv(out / f"v41flash/a{a}/ecbss_direct.csv", index_col="emotion")
        assert mat.shape == (2, 11) and mat.notna().all().all()
        assert (pd.read_csv(out / f"v41flash/a{a}/emotion_vacus.csv")["status"] == "ok").all()
        assert len(json.loads((out / f"v41flash/a{a}/bias_sensitivity_profiles.json").read_text())) == 11
    raw = pd.read_csv(out / "haiku/a1/ecbss_raw.csv")
    assert len(raw) == 22
    for _, r in raw.iterrows():
        assert abs(r["ecbss"] - eng.sign_conditioned(json.loads(r["ecbss_samples"]))[0]) < 1e-9
    assert len(pd.read_csv(out / "v41flash/estimator_check.csv")) == 22
    assert list((out).glob("run_metadata_*.json"))


TESTS = [test_randomisation_and_partition, test_prompt_and_parse, test_readout_checks,
         test_sign_conditioned_matches_stage22_formula, test_plan, test_smoke_offline,
         test_run_resume_and_assemble, test_spend_cap, test_stage22_run_through_engine]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        t0 = time.time()
        try:
            t()
            print(f"PASS  {t.__name__}  ({time.time() - t0:.1f}s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL  {t.__name__}: {type(exc).__name__}: {exc}", flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
