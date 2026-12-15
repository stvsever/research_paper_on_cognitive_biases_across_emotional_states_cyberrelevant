"""Offline checks of the rescoring engine and of Stage 23 (leaf-level ECBSS), with a fake OpenRouter.

    .venv/bin/python src/reliability/tests/test_rescore_offline.py

No request leaves the machine: the engine's HTTP session, the account check and the live price
lookup are replaced by a fake that answers like the pinned endpoints (DeepSeek-style tokens with
top-20 log-probabilities for the readout, plain JSON for the sampled coders). Faults are injected on
the first attempt of some calls (HTTP 500, a number split across tokens, a stated value that differs
from the token stream, a missing item, an answer in shuffled order) to exercise the checks and the
retry ladder. Every output goes to a temporary directory.

Covered: randomisation reproducible and distinct, every leaf exactly once per (emotion, pass), the
batch partition, the retest draw (the same cells for every model, every emotion, reproducible), no
model with a special role, the leaf-stage system prompt (broad cyber context, Stage 22 untouched),
item-to-leaf mapping, the readout order check for scores and weights, cache and resume without paying
twice, the spend cap, assembly (long CSV, cells, matrices, retest cells, weights, component retest),
the smoke test, the plan and its cap check, a Stage 22 run through the shared engine, and the analysis.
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
m10 = _load("leaf_analysis", "src/reliability/10_leaf_analysis.py")

TMP = Path(tempfile.mkdtemp(prefix="rescore_offline_"))
EMOS = ["alarmed", "amused", "curious"]
DIMS = rl.DIMS


# ── fake OpenRouter ──────────────────────────────────────────────────────────

def true_value(emotion: str, label: str) -> int:
    """The fake model's answer for a pairing: a multiple of 10 in [-900, 900], fixed per pairing."""
    h = int(hashlib.sha1(f"{emotion}|{label}".encode()).hexdigest()[:8], 16)
    return (h % 181 - 90) * 10


def true_weights(label: str) -> dict[str, int]:
    """The fake model's sensitivity weights for a leaf: integers in [-90, 90], fixed per leaf."""
    h = hashlib.sha1(f"weights|{label}".encode()).hexdigest()
    return {d: (int(h[4 * i:4 * i + 4], 16) % 181) - 90 for i, d in enumerate(DIMS)}


def readout_of(v: int, step: int = 50) -> float:
    """What the readout must return for a stated value under the fake's candidate distribution."""
    mag = abs(v)
    ev = 0.6 * mag + 0.4 * (mag - step if mag >= step else mag + step)
    return (-1 if v < 0 else 1) * ev


def _tok(t: str, tops: list[tuple[str, float]] | None = None) -> dict:
    return {"token": t, "logprob": 0.0, "top_logprobs": [{"token": x, "logprob": math.log(p)} for x, p in (tops or [])]}


NUM = re.compile(r"(?P<num>(?: ?-)?\d+)|(?P<ws>\s+)|(?P<txt>[^\s\d-]+|-)")
VALUE_KEY = re.compile(r'"(ecbss|V|A|C|U|S)":$')


def fake_tokens(content: str, split: bool = False, step: int = 50) -> list[dict]:
    """DeepSeek-like tokens: numbers up to three digits are one token (1000 -> 100 + 0), with a
    candidate distribution at every number (the stated value and the value `step` away) and a sign
    alternative before it. split=True writes the first value of two or more digits after a value key
    as two tokens, as a tokenizer that splits numbers would."""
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
            alt = str(n - step if n >= step else n + step)
            after_key = bool(VALUE_KEY.search(content[: mt.start()].rstrip()))
            if split and after_key and not did_split and len(digits) >= 2:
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


def prompt_kind(user: str) -> str:
    if "Rate the ECBSS of each of the" in user:
        return "leaf"
    if "Rate how each of the following affective components modulates susceptibility to each of the" in user:
        return "weights"
    if "Cognitive bias family:" in user:
        return "stage22_cell"
    if "Emotion term:" in user:
        return "vacus"
    return "profile"


class FakeAPI:
    """Answers chat completions like the pinned endpoints; first-attempt faults on some prompts."""

    FAULTS = ["http500", "split", "mismatch", "missing", "shuffled"]

    def __init__(self, fault_every: int = 6, stop_after: int | None = None, cost: float = 1e-4,
                 value_fn=None, weight_fn=None, comp_fn=None, call_noise: list[int] | None = None,
                 item_noise: list[int] | None = None) -> None:
        """value_fn(emotion, label) replaces true_value, weight_fn(label) true_weights, comp_fn(emotion)
        the fixed V-A-C-U-S answer; with call_noise or item_noise set, every call (also with
        log-probabilities) gets a shift shared by its items and independent item noise."""
        self.value_fn, self.weight_fn, self.comp_fn = value_fn, weight_fn, comp_fn
        self.call_noise, self.item_noise = call_noise, item_noise
        self.lock = threading.Lock()
        self.calls = 0
        self.by_kind: dict[str, int] = {}
        self.seen: dict[str, int] = {}
        self.kind_of: dict[str, str] = {}
        self.first = {True: 0, False: 0}      # first attempts, with and without log-probabilities
        self.faults: dict[str, int] = {}
        self.fault_every, self.stop_after, self.cost = fault_every, stop_after, cost

    def _fault(self, attempt: int, logprobs: bool, kind: str) -> str | None:
        """Every fault_every-th first attempt fails, the fault kinds in rotation (separately for calls
        with and without log-probabilities, so the readout sees every kind). Component calls (the
        Stage 22 instrument, five samples of one prompt) are never faulted, so their calls can be counted."""
        if attempt > 0 or not self.fault_every or kind == "vacus":
            return None
        self.first[logprobs] += 1
        n = self.first[logprobs]
        return None if n % self.fault_every else self.FAULTS[(n // self.fault_every) % len(self.FAULTS)]

    def post(self, url, headers=None, json=None, timeout=None):  # noqa: A002 - requests signature
        p = json
        system, user = p["messages"][0]["content"], p["messages"][1]["content"]
        digest = hashlib.sha1((system + user).encode()).hexdigest()
        kind = prompt_kind(user)
        with self.lock:
            self.calls += 1
            self.by_kind[kind] = self.by_kind.get(kind, 0) + 1
            if self.stop_after is not None and self.calls > self.stop_after:
                return FakeResponse(402, text='{"error": "Insufficient credits"}')
            attempt = self.seen.get(digest, 0)
            self.seen[digest] = attempt + 1
            self.kind_of[digest] = kind
            fault = self._fault(attempt, bool(p.get("logprobs")), kind)
            if fault:
                self.faults[fault] = self.faults.get(fault, 0) + 1
            rng = np.random.default_rng(int(digest[:12], 16) + attempt)   # per prompt and attempt
            noise = int(rng.choice([-30, 0, 30]))
            if self.call_noise or self.item_noise:
                noise = int(rng.choice(self.call_noise or [0]))
                inoise = rng.choice(self.item_noise or [0], size=25).astype(int).tolist()
            else:
                inoise = [0] * 25
        if fault == "http500":
            return FakeResponse(500, text="upstream error")
        logprobs = bool(p.get("logprobs"))
        shared = noise if (not logprobs or self.call_noise or self.item_noise) else 0
        content = self._answer(kind, system, user, fault, shared, inoise)
        body = {"id": "gen-" + digest[:12], "provider": "FakeProvider",
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": len(system + user) // 4, "completion_tokens": len(content) // 3,
                          "completion_tokens_details": {"reasoning_tokens": 0}, "cost": self.cost}}
        if logprobs:
            toks = fake_tokens(content, split=fault == "split", step=5 if kind == "weights" else 50)
            if fault == "mismatch":  # the token stream differs from the stated JSON at one value
                for t in toks[::-1]:
                    if re.fullmatch(r"\d{2,3}", t["token"]):
                        t["token"] = str(int(t["token"]) + 10)
                        break
            body["choices"][0]["logprobs"] = {"content": toks}
        return FakeResponse(200, body)

    def _answer(self, kind: str, system: str, user: str, fault: str | None, noise: int,
                inoise: list[int] | None = None) -> str:
        inoise = inoise or [0] * 25
        if kind == "leaf":                                             # Stage 23 batch
            vf = self.value_fn or true_value
            emotion = re.search(r'Emotional state: "(.+?)"', user).group(1)
            items = re.findall(r"^(i\d\d)\. ([^:\n]+)", user, re.M)
            vals = [(c, max(-990, min(990, vf(emotion, lab) + noise + inoise[i]))) for i, (c, lab) in enumerate(items)]
            if fault == "missing":
                vals = vals[:-1]
            if fault == "shuffled":
                vals = vals[1:] + vals[:1]
            return json.dumps({"scores": [{"item": c, "ecbss": v} for c, v in vals]}, indent=2)
        if kind == "weights":                                          # Stage 23 leaf weights
            wf = self.weight_fn or true_weights
            items = re.findall(r"^(i\d\d)\. ([^:\n]+)", user, re.M)
            ents = [{"item": c, **{d: int(max(-100, min(100, w + noise // 10))) for d, w in wf(lab).items()}}
                    for c, lab in items]
            if fault == "missing":
                ents = ents[:-1]
            if fault == "shuffled":
                ents = ents[1:] + ents[:1]
            return json.dumps({"weights": ents}, indent=2)
        if kind == "stage22_cell":                                     # Stage 22 cell
            emotion = re.search(r'Emotional state: "(.+?)"', user).group(1)
            fam = re.search(r'Cognitive bias family: "(.+?)"', user).group(1)
            v = true_value(emotion, fam) + noise
            return json.dumps({"ecbss": v, "direction": "amplify" if v > 0 else "attenuate", "confidence": 70,
                               "rationale": "fake"})
        if kind == "vacus":                                            # V-A-C-U-S (Stage 22 instrument)
            emotion = user.splitlines()[0].split(":", 1)[1].strip()
            sc = self.comp_fn(emotion) if self.comp_fn else {d: 100 + 150 * i for i, d in enumerate(DIMS)}
            return json.dumps({"emotion": emotion, "scores": {d: {"right_pole_score_0_1000": int(sc[d]),
                                                                  "confidence_0_1": 0.8, "note": "fake"}
                                                              for d in DIMS}, "rationale": "fake"})
        return json.dumps({**{d: 10 * (i - 2) for i, d in enumerate(DIMS)}, "rationale": "fake"})  # profiles


def fake_endpoints(model: str) -> list[dict]:
    out = []
    for cfg in (m09.CFG, m06.CFG):
        for m in cfg["models"]:
            if m["model"] != model:
                continue
            for part in ("scoring", "forecasts"):
                ep = (m.get(part) or {}).get("endpoint")
                if ep and not any(o["tag"].split("/")[0] == ep["provider"] for o in out):
                    out.append({"tag": ep["provider"] + "/fp8", "quantization": (ep.get("quantizations") or ["fp8"])[0],
                                "pricing": {"prompt": ep["prompt_usd_m"] / 1e6, "completion": ep["completion_usd_m"] / 1e6},
                                "supported_parameters": ["logprobs", "top_logprobs"]})
    return out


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
    m09._PRICES.clear()


def write_stage22(base: Path, emos: list[str], comp: pd.DataFrame | None = None, fam: pd.DataFrame | None = None,
                  rng=None) -> Path:
    """A Stage 22 output folder in its real layout: V-A-C-U-S and the family matrix, two administrations
    for DeepSeek V4.1 Flash and one for each other model (as the run of 12 Dec 2026)."""
    s22 = base / "s22"
    rng = rng or np.random.default_rng(12)
    for m in BASE_CFG["models"]:
        for a in range(1, (2 if m["key"] == "v41flash" else 1) + 1):
            d = s22 / m["key"] / f"a{a}"
            d.mkdir(parents=True)
            c = comp if comp is not None else pd.DataFrame(rng.normal(0, 300, (len(emos), 5)), index=emos, columns=DIMS)
            (c + rng.normal(0, 10, c.shape)).rename_axis("emotion").reset_index().to_csv(d / "emotion_vacus.csv", index=False)
            if fam is not None:
                (fam + rng.normal(0, 15, fam.shape)).rename_axis("emotion").to_csv(d / "ecbss_direct.csv")
    return s22


def setup_stage23(name: str, k: int = 3, emos: list[str] | None = None) -> Path:
    base = TMP / name
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    emos = list(emos or EMOS)
    leaves = m09.load_leaves(m09.taxonomy_path())
    defs = {x["leaf_id"]: {"label": x["leaf_id"].replace("_", " ").capitalize(),
                           "definition": f"Test definition of the {x['leaf_id'].replace('_', ' ')} pattern.",
                           "family": x["family"], "cluster": x["cluster"]} for x in leaves}
    (base / "leaf_definitions.json").write_text(json.dumps(defs))
    cfg = copy.deepcopy(BASE_CFG)
    cfg["definitions_file"] = str(base / "leaf_definitions.json")
    cfg["emotions"] = len(emos)
    cfg["components"]["stage22_outputs"] = str(write_stage22(base, emos))
    for m in cfg["models"]:
        if m["scoring"]["readout"] == "sample_mean":
            m["scoring"]["k"] = k
        m["workers"] = {"scoring": 8}
    m09.CFG = cfg
    m09.OUT, m09.PLAN, m09.SMOKE = base / "outputs", base / "plan", base / "smoke"
    m09.emotions_list = lambda: list(emos)
    reset()
    return base


BASE_CFG = copy.deepcopy(m09.CFG)


# ── tests: instrument and randomisation ──────────────────────────────────────

def test_randomisation_and_partition() -> None:
    ids = [x["leaf_id"] for x in m09.load_leaves(m09.taxonomy_path())]
    assert len(ids) == 241
    nb = m09.n_batches(len(ids))
    assert nb == 13, nb                                   # fewest batches with at most 20 leaves
    a = m09.draw_batches("v41flash", "a1", "alarmed", ids, nb, seed=1)
    assert a == m09.draw_batches("v41flash", "a1", "alarmed", ids, nb, seed=1), "not reproducible"
    sizes = [len(b) for b in a]
    assert sizes == [19] * 7 + [18] * 6 and max(sizes) <= 20, sizes
    flat = [x for b in a for x in b]
    assert sorted(flat) == sorted(ids) and len(set(flat)) == 241, "a leaf is missing or repeated"
    others = [m09.draw_batches("v41flash", "a2", "alarmed", ids, nb, seed=1),
              m09.draw_batches("v41flash", "a1", "amused", ids, nb, seed=1),
              m09.draw_batches("haiku", "a1", "alarmed", ids, nb, seed=1),
              m09.draw_batches("v41flash", "a1", "alarmed", ids, nb, seed=2)]
    for o in others:
        assert o != a, "different pass, emotion, model or seed gave the same batching"
        assert sorted(x for b in o for x in b) == sorted(ids)
    pos = {}
    for e in [f"e{i}" for i in range(60)]:
        for bi, b in enumerate(m09.draw_batches("glm", "a1s1", e, ids, nb, seed=3)):
            for p, lf in enumerate(b):
                pos.setdefault(lf, set()).add((bi, p))
    assert np.mean([len(v) for v in pos.values()]) > 40
    fam = {x["leaf_id"]: x["family"] for x in m09.load_leaves(m09.taxonomy_path())}
    assert min(len({fam[x] for x in b}) for b in a) >= 5
    # a taxonomy of another size is accepted (no fixed leaf count) and batched alike
    assert m09.n_batches(150) == 8 and m09.n_batches(400) == 20


def test_retest_draw() -> None:
    """The retest cells: the same for every model, every emotion covered with 19 leaves, reproducible,
    different across emotions, families in proportion; the presented order differs per model and sample."""
    setup_stage23("retest_draw")
    inst = m09.Instrument(require_definitions=True)
    emos = sorted(rl.load_emotion_lexicon(), key=str.lower)
    assert len(emos) == 239
    sets = {e: m09.retest_set(e, inst.ids) for e in emos}
    assert all(len(s) == 19 and len(set(s)) == 19 for s in sets.values())
    assert sets == {e: m09.retest_set(e, inst.ids) for e in emos}, "the retest draw is not reproducible"
    assert len({tuple(s) for s in sets.values()}) > 230, "the retest sets barely differ across emotions"
    assert sum(len(s) for s in sets.values()) == 239 * 19 == 4541
    assert m09.retest_set("alarmed", inst.ids, seed=1) != sets["alarmed"]
    # the same cells for every model and sample; only the order differs
    cells = {}
    for m in m09.CFG["models"]:
        for s, tag in m09.pass_tags(m, m09.CFG["retest"]["tag"]):
            items = m09.retest_items(m, tag, emos, inst)
            assert len(items) == 239
            cells[(m["key"], tag)] = {(x[1][0], lf) for x in items for lf in x[1][2]}
            for _, (e, b, leaves, _cid) in items:
                assert sorted(leaves) == sorted(sets[e]) and b == 1
    ref = next(iter(cells.values()))
    assert all(c == ref for c in cells.values()) and len(ref) == 4541
    orders = {k: m09.retest_batch(k[0], k[1], "alarmed", inst.ids) for k in cells}
    assert len({tuple(o) for o in orders.values()}) == len(orders), "the presented order repeats across passes"
    # every family in proportion (binomial bands)
    fam = {lf: inst.meta[lf]["family"] for lf in inst.ids}
    nf = pd.Series(fam).value_counts()
    got = pd.Series([fam[lf] for s in sets.values() for lf in s]).value_counts()
    for f, n in nf.items():
        exp = 4541 * n / 241
        sd = math.sqrt(4541 * (n / 241) * (1 - n / 241))
        assert abs(got.get(f, 0) - exp) < 4 * sd, (f, got.get(f, 0), exp)
    assert set(got.index) == set(nf.index), "a family is missing from the retest cells"


def test_no_primary_model() -> None:
    """No model has a special role: no role field, one full pass per model (k samples for the coders),
    the same retest cells; the word does not occur in the Stage 23 configuration or scripts."""
    for m in BASE_CFG["models"]:
        assert "role" not in m and "administrations" not in m, m["key"]
        assert [t for _, t in m09.pass_tags(m, "a1")] == (["a1"] if m["scoring"]["readout"] == "logprob"
                                                           else [f"a1s{s}" for s in range(1, int(m["scoring"]["k"]) + 1)])
    for rel in ("config/leaf_rescore.yaml", "src/reliability/09_leaf_rescore.py", "src/reliability/10_leaf_analysis.py",
                "src/reliability/11_leaf_criterion_validity.py"):
        assert not re.search(r"primary", (ROOT / rel).read_text(), re.I), f"'primary' still occurs in {rel}"
    setup_stage23("noprim", k=2)
    install(FakeAPI(fault_every=0))
    m09.CFG["emotions"] = 239
    res = m09.plan(write=True, quiet=True)
    assert not re.search(r"primary|cross-provider", (m09.PLAN / "cost_plan.json").read_text() +
                         (m09.PLAN / "cost_table.md").read_text() + (m09.PLAN / "cost_plan_by_model.csv").read_text(), re.I)
    by = {(r["model"], r["part"]): r for r in res["by_model"]}
    for m in BASE_CFG["models"]:
        assert by[(m["key"], "a_matrix")]["calls"] == 239 * 13 * m09.k_of(next(x for x in m09.CFG["models"] if x["key"] == m["key"]))


def test_prompt_and_parse() -> None:
    setup_stage23("prompt")
    inst = m09.Instrument(require_definitions=True)
    leaves = m09.draw_batches("v41flash", "a1", "alarmed", inst.ids, inst.n_batches)[3]
    assert len(leaves) == 19
    user = inst.user_prompt("alarmed", leaves)
    assert user.count('Emotional state: "alarmed"') == 1
    codes = re.findall(r"^(i\d\d)\. ", user, re.M)
    assert codes == [m09.code(p) for p in range(1, len(leaves) + 1)]
    for fk in rl.BIAS_FAMILY_DESCRIPTIONS:  # the family is never shown
        assert fk not in user and fk.replace("_", " ").title() not in user
    # the leaf-stage system prompt: single biases, the broad cyber context, otherwise the Stage 22 text
    s = inst.system
    assert "bias family" not in s and "Use the full range and intermediate values" in s
    assert "phishing detection" not in s and "access control decisions" not in s
    for frag in ("digitally mediated environment", "adversaries, platforms or automated", "influence operations",
                 "automated or AI systems", "fraud and"):
        assert frag in s.replace("\n", " "), frag
    assert m09.apply_edits(rl.ECBSS_SYSTEM_PROMPT, m09.SYSTEM_EDITS) == m09.LEAF_SYSTEM_PROMPT
    assert "phishing detection" in rl.ECBSS_SYSTEM_PROMPT, "the archived Stage 22 prompt must stay unchanged"
    assert "cybersecurity-relevant decisions" not in user and "cyber-relevant judgment or decision" in user
    # the instrument hash changed with the prompt (the 12 Dec smoke tests ran e59b5fdc6d)
    assert inst.hash != m09.PREVIOUS_INSTRUMENT["instrument_hash"]
    old = m09.Instrument(require_definitions=False,
                         system=m09.apply_edits(rl.ECBSS_SYSTEM_PROMPT, m09.PREVIOUS_INSTRUMENT["system_edits"]),
                         user_template=m09.PREVIOUS_INSTRUMENT["user_template"])
    assert old.hash != inst.hash
    body = {"choices": [{"message": {"content": json.dumps({"scores": [{"item": c, "ecbss": 10} for c in codes]})}}]}
    assert len(m09.parse_scores(body, codes)) == len(codes)
    bad = {"choices": [{"message": {"content": json.dumps({"scores": [{"item": c, "ecbss": 10} for c in codes[:-1]]})}}]}
    try:
        m09.parse_scores(bad, codes)
        raise AssertionError("a missing item passed")
    except ValueError as exc:
        assert str(exc).startswith("count")
    # the weights prompt: single biases in a batch, item codes, the broad context, no family
    sens = m09.SensitivityInstrument(inst)
    wu = sens.user_prompt(leaves)
    assert re.findall(r"^(i\d\d)\. ", wu, re.M) == codes and "digitally mediated environment" in wu
    assert "bias family" not in wu and "bias family" not in sens.system and "rationale" in wu   # "with no rationale"
    for fk in rl.BIAS_FAMILY_DESCRIPTIONS:
        assert fk not in wu
    ok = {"choices": [{"message": {"content": json.dumps({"weights": [{"item": c, **{d: -5 for d in DIMS}} for c in codes]})}}]}
    assert len(m09.parse_weights(ok, codes)) == len(codes)
    for broken, kind in (({"weights": [{"item": c, "V": 1, "A": 1, "C": 1, "U": 1} for c in codes]}, "parse"),
                         ({"weights": [{"item": c, **{d: 140 for d in DIMS}} for c in codes]}, "parse"),
                         ({"weights": [{"item": c, **{d: 1 for d in DIMS}} for c in codes[1:]]}, "count")):
        try:
            m09.parse_weights({"choices": [{"message": {"content": json.dumps(broken)}}]}, codes)
            raise AssertionError(f"a {kind} error passed")
        except ValueError as exc:
            assert str(exc).startswith(kind), exc
    # the taxonomy checks: a leaf without a definition, family or cluster stops a run; the count is free
    tax = {"cognitive_biases_in_cyber_relevant_contexts": {"fam_a": {"cl_1": {"x_one": {}, "x_two": {}}},
                                                           "fam_b": {"cl_2": ["x_three"]}}}
    p = TMP / "prompt" / "tax_small.json"
    p.write_text(json.dumps(tax))
    m09.CFG["taxonomy_file"] = str(p)
    m09.CFG["definitions_file"] = None
    try:
        m09.Instrument(require_definitions=True)
        raise AssertionError("leaves without definitions passed")
    except SystemExit as exc:
        assert "no definition" in str(exc)
    flat = {"leaves": [{"id": f"y{i}", "family": "f1" if i < 2 else "f2", "cluster": "c1", "label": f"Y {i}",
                        "definition": f"Definition {i}."} for i in range(3)]}
    p.write_text(json.dumps(flat))
    small = m09.Instrument(require_definitions=True)
    assert small.ids == ["y0", "y1", "y2"] and small.n_batches == 1 and len(small.families) == 2
    flat["leaves"][1]["cluster"] = ""
    p.write_text(json.dumps(flat))
    try:
        m09.Instrument(require_definitions=True)
        raise AssertionError("a leaf without a cluster passed")
    except SystemExit as exc:
        assert "without a family or cluster" in str(exc)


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
    # weights: every component read in answer order and checked against the stated JSON
    ws = [{"item": "i01", "V": -35, "A": 60, "C": 0, "U": 100, "S": -8}, {"item": "i02", "V": 12, "A": -100, "C": 45, "U": 7, "S": 0}]
    wcontent = json.dumps({"weights": ws}, indent=2)
    stated_w = [(w["item"], {d: w[d] for d in DIMS}) for w in ws]
    vals_w = m09.read_weights(stated_w, fake_tokens(wcontent, step=5))
    for d in DIMS:
        for (c, st), v in zip(stated_w, vals_w[d]):
            assert int(v["stated"]) == st[d] and abs(v["value"] - min(100.0, abs(readout_of(st[d], 5))) * (-1 if st[d] < 0 else 1)) < 1e-9
    toks = fake_tokens(wcontent, step=5)
    for t in toks[::-1]:
        if t["token"] == "45":
            t["token"] = "55"
            break
    try:
        m09.read_weights(stated_w, toks)
        raise AssertionError("a weight mismatch passed")
    except ValueError as exc:
        assert str(exc).startswith("order")
    try:
        m09.read_weights(stated_w, fake_tokens(wcontent, split=True, step=5))
        raise AssertionError("a split weight passed")
    except ValueError as exc:
        assert "split across tokens" in str(exc)


# ── tests: runner ────────────────────────────────────────────────────────────

def _check_outputs(base: Path, inst, k: int) -> None:
    out = base / "outputs"
    lab = {i: inst.meta[i]["label"] for i in inst.ids}
    rt_cells = {(e, lf) for e in EMOS for lf in m09.retest_set(e, inst.ids)}
    # every model: the full matrix once (k samples for the coders); item -> leaf mapping exact
    d = out / "v41flash" / "a1"
    long = pd.read_csv(d / "cells_long.csv")
    assert len(long) == len(EMOS) * 241 and not long.duplicated(["emotion", "leaf_id"]).any()
    for col in ("emotion", "leaf_id", "family", "cluster", "batch", "position", "batch_size", "call_id"):
        assert long[col].notna().all(), col
    exp_state = long.apply(lambda r: true_value(r["emotion"], lab[r["leaf_id"]]), axis=1)
    assert (long["ecbss_stated"] == exp_state).all(), "stated value mapped to the wrong leaf"
    exp = long.apply(lambda r: readout_of(true_value(r["emotion"], lab[r["leaf_id"]])), axis=1)
    assert np.allclose(long["ecbss"], exp), "readout value mapped to the wrong leaf"
    for e in EMOS:
        draw = m09.draw_batches("v41flash", "a1", e, inst.ids, inst.n_batches)
        sub = long[long["emotion"] == e]
        for _, r in sub.iterrows():
            assert draw[r["batch"] - 1][r["position"] - 1] == r["leaf_id"]
            assert r["batch_size"] == len(draw[r["batch"] - 1])
        assert sorted(sub["leaf_id"]) == sorted(inst.ids)
    mat = pd.read_csv(d / "ecbss_matrix.csv", index_col="emotion")
    assert mat.shape == (len(EMOS), 241) and list(mat.columns) == inst.ids and list(mat.index) == EMOS
    assert np.allclose(mat.loc["amused", inst.ids[5]], round(readout_of(true_value("amused", lab[inst.ids[5]])), 1))
    assert pd.read_csv(d / "ecbss_stated_matrix.csv", index_col="emotion").shape == (len(EMOS), 241)
    diag = json.loads((d / "readout_diagnostics.json").read_text())
    assert diag["values_read_per_call_equal_batch_size"] and diag["cells"] == len(EMOS) * 241
    meta = json.loads((d / "run_metadata.json").read_text())
    assert meta["matrix_complete"] and meta["calls_done"] == len(EMOS) * 13 and meta["instrument_hash"] == inst.hash
    assert not (out / "v41flash" / "a1" / "cells.csv").exists()
    # the retest of every model: the same cells, one call per emotion and sample
    for key in ("v41flash", "haiku", "luna", "muse", "glm"):
        d2 = out / key / "a2"
        rt = pd.read_csv(d2 / "ecbss_retest.csv")
        assert {(e, lf) for e, lf in zip(rt["emotion"], rt["leaf_id"])} == rt_cells and len(rt) == len(rt_cells)
        lg2 = pd.read_csv(d2 / "cells_long.csv")
        kk = 1 if key == "v41flash" else k
        assert len(lg2) == len(rt_cells) * kk and lg2["call_id"].nunique() == len(EMOS) * kk
        assert (lg2["batch_size"] == 19).all() and json.loads((d2 / "run_metadata.json").read_text())["cells_complete"]
        if key == "v41flash":
            assert np.allclose(rt["ecbss"], [readout_of(true_value(e, lab[lf])) for e, lf in zip(rt["emotion"], rt["leaf_id"])])
        else:
            for _, r in rt.sample(10, random_state=1).iterrows():
                assert abs(r["ecbss"] - true_value(r["emotion"], lab[r["leaf_id"]])) <= 30
    a1 = pd.read_csv(out / "v41flash/a1/cells_long.csv").set_index(["emotion", "leaf_id"])
    a2 = pd.read_csv(out / "v41flash/a2/cells_long.csv").set_index(["emotion", "leaf_id"])
    assert (a1.loc[a2.index, "call_id"] != a2["call_id"]).all()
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
        assert pd.read_csv(d / "ecbss_matrix.csv", index_col="emotion").shape == (len(EMOS), 241)
    # leaf weights: every leaf once per pass; the readout read, the coders sign-conditioned
    for key in ("v41flash", "haiku", "luna", "muse", "glm"):
        w = pd.read_csv(out / key / "sensitivity/weights.csv").set_index("leaf_id")
        assert sorted(w.index) == sorted(inst.ids) and w[DIMS].abs().max().max() <= 100
        lw = pd.read_csv(out / key / "sensitivity/cells_long.csv")
        assert len(lw) == 241 * (1 if key == "v41flash" else k) and lw["call_id"].nunique() == 13 * (1 if key == "v41flash" else k)
        for lf in inst.ids[:20]:
            tw = true_weights(lab[lf])
            for dd in DIMS:
                if key == "v41flash":
                    assert abs(w.loc[lf, dd] - readout_of(tw[dd], 5)) < 1e-9, (lf, dd)
                else:
                    assert abs(w.loc[lf, dd] - tw[dd]) <= 3 and abs(w.loc[lf, dd] - eng.sign_conditioned(json.loads(w.loc[lf, f"{dd}_samples"]))[0]) < 1e-9
    # the component retest: Stage 22 instrument, one more administration for every model with one
    for key in ("haiku", "luna", "muse", "glm"):
        v = pd.read_csv(out / key / "components_a2/emotion_vacus.csv")
        assert sorted(v["emotion"]) == sorted(EMOS) and (v["status"] == "ok").all()
        assert np.allclose(v["V"], -800) and all(len(json.loads(s)) == 5 for s in v["V_samples"])
        cm = json.loads((out / key / "components_a2/run_metadata.json").read_text())
        assert cm["reused_stage22_administrations"] == ["a1"] and cm["complete"]
    assert not (out / "v41flash" / "components_a2").exists(), "two Stage 22 administrations exist: nothing to elicit"


def test_run_resume_and_assemble() -> None:
    k = 3
    base = setup_stage23("run", k=k)
    inst = m09.Instrument(require_definitions=True)
    passes = 1 + 4 * k
    n_matrix, n_retest, n_weights = len(EMOS) * 13 * passes, len(EMOS) * passes, 13 * passes
    n_comp_items = 4 * len(EMOS)
    # run 1: OpenRouter refuses (HTTP 402) after 150 calls -> the run stops; finished items are cached
    api1 = FakeAPI(stop_after=150, fault_every=4)
    install(api1)
    m09.run(max_usd=50, only=None, reserve_usd=2.70)
    assert eng.STOP.is_set() and "credits" in eng.STOP_WHY[0]
    cached, cached_comp = {}, set()
    for p in (base / "outputs").glob("*/cache/*.jsonl"):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if p.stem.startswith("vacus"):
                cached_comp.add((p.parent.parent.name, r["_id"]))
            else:
                cached[r["_id"] + "|" + p.stem + "|" + p.parent.parent.name] = r
    n1 = len(cached)
    assert 0 < n1 < n_matrix + n_retest + n_weights, n1
    ledger1 = sum(json.loads(x)["usd"] for x in (base / "outputs/spend_ledger.jsonl").read_text().splitlines())
    # run 2: resumes; no cached item is requested again
    reset()
    kinds1 = {kind for (_, kind) in m09.ERRS}
    api2 = FakeAPI(fault_every=4)
    install(api2)
    m09.run(max_usd=50, only=None, reserve_usd=2.70)
    assert not eng.STOP.is_set(), eng.STOP_WHY[0]
    assert abs(eng.SPEND.prior - ledger1) < 1e-9, "the ledger did not carry the spend over the restart"
    sens = m09.SensitivityInstrument(inst)
    cached_digests = set()
    for r in cached.values():
        if "emotion" in r:
            u = inst.user_prompt(r["emotion"], r["leaves"])
            cached_digests.add(hashlib.sha1((inst.system + u).encode()).hexdigest())
        else:
            cached_digests.add(hashlib.sha1((sens.system + sens.user_prompt(r["leaves"])).encode()).hexdigest())
    seen2 = {dg for dg, kd in api2.kind_of.items() if kd != "vacus"}
    assert not cached_digests & seen2, "a cached item was requested again"
    assert len(seen2) == n_matrix + n_retest + n_weights - n1, (len(seen2), n_matrix + n_retest + n_weights, n1)
    assert api2.by_kind.get("vacus", 0) == 5 * (n_comp_items - len(cached_comp)), (api2.by_kind, len(cached_comp))
    assert sum(api2.faults.values()) > 0 and set(api2.faults) >= {"http500", "split", "mismatch", "missing"}
    kinds = kinds1 | {kind for (_, kind) in m09.ERRS}
    assert {"split number", "order", "count"} <= kinds, kinds
    _check_outputs(base, inst, k)
    long = pd.read_csv(base / "outputs/v41flash/a1/cells_long.csv")
    assert (~long["presented_order"]).any() or (~pd.read_csv(base / "outputs/haiku/a1/cells_long.csv")["presented_order"]).any()
    # no output mentions a special role
    for p in (base / "outputs").rglob("*"):
        if p.is_file() and p.suffix in (".json", ".csv", ".txt") and "cache" not in p.parts:
            assert "primary" not in p.read_text().lower(), p
    # assemble from the caches alone reproduces the outputs
    before = {p: p.read_bytes() for p in (base / "outputs").glob("*/*/*") if p.name != "run_metadata.json" and "cache" not in p.parts}
    m09.assemble_only(None)
    after = {p: p.read_bytes() for p in (base / "outputs").glob("*/*/*") if p.name != "run_metadata.json" and "cache" not in p.parts}
    assert before == after, "assemble does not reproduce the run outputs"


def test_spend_cap() -> None:
    base = setup_stage23("cap", k=1)
    api = FakeAPI(fault_every=0, cost=0.05)
    install(api)
    m09.SMOKE.mkdir(parents=True)
    m09.CFG["benchmark"]["reserve_contrasts"] = 0
    (m09.SMOKE / "smoke_report_x.json").write_text(json.dumps({"spend_usd": 49.0}))   # leaves USD 1.00 of the cap
    m09.run(max_usd=50, only="v41flash", reserve_usd=2.70, parts="matrix")
    led = [json.loads(x) for x in (base / "outputs/spend_ledger.jsonl").read_text().splitlines()]
    workers = 8
    assert 20 <= len(led) <= 20 + workers, len(led)
    assert eng.SPEND.over()
    # with the benchmark reservation the same run does not start at all
    base = setup_stage23("cap2", k=1)
    api = FakeAPI(fault_every=0, cost=0.05)
    install(api)
    m09.SMOKE.mkdir(parents=True)
    (m09.SMOKE / "smoke_report_x.json").write_text(json.dumps({"spend_usd": 49.0}))
    try:
        m09.run(max_usd=50, only="v41flash", reserve_usd=2.70)
        raise AssertionError("a run over the cap started")
    except SystemExit as exc:
        assert "EXCEEDS THE CAP" in str(exc)
    assert api.calls == 0 and not (base / "outputs/spend_ledger.jsonl").exists()


def test_plan() -> None:
    setup_stage23("plan", k=5)
    install(FakeAPI())
    m09.CFG["emotions"] = 239
    m09.CFG["components"]["stage22_outputs"] = BASE_CFG["components"]["stage22_outputs"]   # the real Stage 22 outputs
    res = m09.plan(write=True, quiet=True)
    assert res["within_cap"] and (m09.PLAN / "cost_table.md").exists()
    by = {(r["model"], r["part"]): r for r in res["by_model"]}
    assert by[("v41flash", "a_matrix")]["calls"] == 239 * 13 and by[("haiku", "a_matrix")]["calls"] == 239 * 13 * 5
    assert by[("v41flash", "b_retest")]["calls"] == 239 and by[("glm", "b_retest")]["calls"] == 239 * 5
    assert by[("v41flash", "c_components")]["calls"] == 0 and by[("luna", "c_components")]["calls"] == 239 * 5
    assert by[("v41flash", "d_weights")]["calls"] == 13 and by[("muse", "d_weights")]["calls"] == 13 * 5
    bm = {(r["model"], r["part"]) for r in res["benchmark_by_model"]}
    assert {(m["key"], "e_forecasts_per_100") for m in BASE_CFG["models"]} <= bm
    assert {("v41flash", "f_mapping_per_100"), ("haiku", "f_mapping_per_100")} <= bm
    sizes = [t["contrasts"] for t in res["benchmark"]["totals"]]
    assert sizes == [300, 600, 1000]
    for t in res["benchmark"]["totals"]:
        exp = res["planned_usd"] + res["benchmark"]["per_100_total_usd"] * t["contrasts"] / 100 + res["smoke_spent_usd"]
        assert abs(t["total_usd"] - exp) < 1e-9
    # the formula at leaf count L reproduces (a) at the configured taxonomy
    fm = res["matrix_formula"]
    assert abs(fm["usd_at"][241] - res["parts_usd"]["a_matrix"]) < 1e-6 * max(1.0, res["parts_usd"]["a_matrix"])
    assert res["weights_batching"]["usd_one_leaf_per_call"] > res["weights_batching"]["usd_batched"]
    md = (m09.PLAN / "cost_table.md").read_text()
    for frag in ("(a) Matrix", "(b) Retest", "(c) Component retest", "(d) Leaf weights", "(e) Forecasts per 100 contrasts",
                 "(f) Mapping per 100 contrasts", "USD_matrix(L)", "| 1,000 |"):
        assert frag in md, frag
    assert "—" not in md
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
    assert s["matrix"]["calls_ok"] == "26/26" and s["matrix"]["every_item_read"] and s["matrix"]["every_leaf_once_per_emotion"]
    assert s["matrix"]["calls_ok_by_batch_size"] == {"19": "14/14", "18": "12/12"} and s["matrix"]["largest_call_ok"]
    assert s["retest"]["calls_ok"] == "2/2" and s["weights"]["calls_ok"] == "2/2" and s["retest_cells_are_the_shared_set"]
    for key in ("haiku", "luna", "muse", "glm"):
        g = rep["models"][key]["summary"]
        assert g["matrix"]["calls_ok"] == "4/4" and g["matrix"]["calls_ok_by_batch_size"] == {"19": "2/2", "18": "2/2"}, g
        assert g["retest"]["calls_ok"] == "1/1" and g["weights"]["calls_ok"] == "2/2" and g["weights"]["every_weight_in_range"]
    prof = json.loads((m09.SMOKE / "token_profile.json").read_text())
    assert prof["_batching"]["max_batch_size"] == 20 and prof["_batching"]["instrument_hash"] == m09.Instrument(False).hash
    assert prof["v41flash"]["matrix"]["calls"] >= 26 and prof["v41flash"]["matrix"]["items"] >= 482
    assert prof["haiku"]["sensitivity"]["items"] >= 37 and prof["haiku"]["retest"]["prompt_chars"] > 0
    cal = m09.token_calibration(m09.Instrument(False))
    assert set(cal) == {"v41flash", "haiku", "luna", "muse", "glm"} and all("weights_completion_per_item" in v for v in cal.values())
    for key in ("v41flash", "haiku"):
        assert (m09.SMOKE / f"cells_{key}.csv").exists() and (m09.SMOKE / f"retest_cells_{key}.csv").exists()
        assert (m09.SMOKE / f"weights_{key}.csv").exists()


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


# ── Stage 23 analysis (10_leaf_analysis.py) ──────────────────────────────────

def test_reml_matches_statsmodels() -> None:
    import warnings
    import statsmodels.formula.api as smf
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(3)
    E, L = 25, 18
    e, lf = np.repeat(np.arange(E), L), np.tile(np.arange(L), E)
    call = e * 3 + (lf % 3)
    x = rng.normal(size=E * L)
    y = 1 + 0.5 * x + rng.normal(0, 1.0, E)[e] + rng.normal(0, 0.7, L)[lf] + rng.normal(0, 0.5, E * 3)[call] \
        + rng.normal(0, 0.8, E * L)
    df = pd.DataFrame(dict(y=y, x=x, e=e, l=lf, call=call, one=1))
    X = np.column_stack([np.ones(len(y)), x])
    ours = m10.crossed_reml(y, X, {"emotion": e, "leaf": lf}, ["i", "x"])
    sm = smf.mixedlm("y ~ x", df, groups="one", re_formula="0", vc_formula={"e": "0 + C(e)", "l": "0 + C(l)"}).fit(reml=True)
    assert np.allclose([ours["beta"]["i"], ours["beta"]["x"]], sm.fe_params.values, atol=1e-3)
    assert np.allclose([ours["variance"]["residual"], ours["variance"]["emotion"], ours["variance"]["leaf"]],
                       [sm.scale, *sm.vcomp], rtol=2e-3)
    assert abs(ours["se"]["x"] - sm.bse["x"]) < 1e-3
    ours3 = m10.crossed_reml(y, X, {"emotion": e, "leaf": lf}, ["i", "x"], absorb=("call", call))
    sm3 = smf.mixedlm("y ~ x", df, groups="one", re_formula="0",
                      vc_formula={"e": "0 + C(e)", "l": "0 + C(l)", "c": "0 + C(call)"}).fit(reml=True)
    assert np.allclose([ours3["beta"]["i"], ours3["beta"]["x"]], sm3.fe_params.values, atol=1e-3)
    assert np.allclose([ours3["variance"][k] for k in ("residual", "call", "emotion", "leaf")], [sm3.scale, *sm3.vcomp],
                       rtol=5e-3)
    # three nested levels crossed with the emotion, as the main mixed model: family / cluster / leaf
    E, L = 30, 36
    fam_of_leaf, clu_of_leaf = np.arange(L) // 6, np.arange(L) // 3             # 6 families, 12 clusters, 36 leaves
    e, lf = np.repeat(np.arange(E), L), np.tile(np.arange(L), E)
    z = rng.normal(size=E)
    y = 2 + 0.7 * z[e] + rng.normal(0, 1.0, E)[e] + rng.normal(0, 1.2, 6)[fam_of_leaf[lf]] \
        + rng.normal(0, 0.8, 12)[clu_of_leaf[lf]] + rng.normal(0, 0.6, L)[lf] + rng.normal(0, 0.9, E * L)
    df = pd.DataFrame(dict(y=y, z=z[e], e=e, f=fam_of_leaf[lf], c=clu_of_leaf[lf], l=lf, one=1))
    ours4 = m10.crossed_reml(y, np.column_stack([np.ones(len(y)), z[e]]),
                             {"emotion": e, "family": fam_of_leaf[lf], "cluster": [f"{a}/{b}" for a, b in zip(fam_of_leaf[lf], clu_of_leaf[lf])],
                              "leaf": lf}, ["i", "z"])
    sm4 = smf.mixedlm("y ~ z", df, groups="one", re_formula="0",
                      vc_formula={"c": "0 + C(c)", "e": "0 + C(e)", "f": "0 + C(f)", "l": "0 + C(l)"}).fit(reml=True)
    assert np.allclose([ours4["beta"]["i"], ours4["beta"]["z"]], sm4.fe_params.values, atol=5e-3)
    ref = dict(zip(["cluster", "emotion", "family", "leaf"], sm4.vcomp))
    for kk in ("cluster", "emotion", "family", "leaf"):
        assert abs(ours4["variance"][kk] - ref[kk]) < 0.02 * max(0.5, ref[kk]), (kk, ours4["variance"][kk], ref[kk])
    assert abs(ours4["variance"]["residual"] - sm4.scale) < 0.01 * sm4.scale


def test_agreement_matches_stage19() -> None:
    ma = _load("ma_lib", "src/meta_analysis/_lib.py")
    rng = np.random.default_rng(5)
    x = rng.normal(0, 300, 500)
    y = 0.9 * x + 20 + rng.normal(0, 100, 500)
    ref = ma.icc_two_way(x, y)
    ag = m10.agreement(x, y)
    assert abs(ag["icc21"] - ref["icc21"]) < 1e-12 and abs(ag["icc31"] - ref["icc31"]) < 1e-12
    assert abs(ag["sdc95"] - 1.96 * math.sqrt(2) * ag["sem"]) < 1e-9
    i11, i1k = m10.icc_1(np.column_stack([x, x + rng.normal(0, 1e-6, 500)]))
    assert i11 > 0.999 and i1k > 0.999


def test_analytical_formula_and_levels() -> None:
    """The analytical prediction equals the family-level formula of Stage 22 (ecbss_scorer) applied to
    leaves, and the taxonomy-level decomposition is exact and orthogonal."""
    from analysis.ecbss_scorer import compute_analytical_ecbss
    rng = np.random.default_rng(4)
    emos = [f"e{i}" for i in range(12)]
    vac = pd.DataFrame(rng.uniform(-1000, 1000, (12, 5)), index=emos, columns=DIMS)
    W = pd.DataFrame(rng.integers(-100, 101, (7, 5)), index=[f"l{i}" for i in range(7)], columns=DIMS)
    W.iloc[3] = 0                                                                    # an all-zero leaf
    ref = compute_analytical_ecbss(vac, {lf: W.loc[lf].to_dict() for lf in W.index})
    assert np.allclose(m10.analytic_matrix(vac, W).values, ref.values)
    leaves = [x["leaf_id"] for x in m09.load_leaves(m09.taxonomy_path())]
    meta = pd.DataFrame(m09.load_leaves(m09.taxonomy_path())).set_index("leaf_id")[["family", "cluster"]]
    D = pd.DataFrame(rng.normal(size=(20, len(leaves))), index=[f"e{i}" for i in range(20)], columns=leaves)
    A = D * 0.5 + rng.normal(size=D.shape)
    parts = m10.level_parts(D, meta)
    assert np.abs(sum(parts.values()) - (D.values - D.values.mean())).max() < 1e-9
    res, tab = m10.convergence(D, A, meta)
    assert abs(tab["share_of_cross_product"].sum() - 1) < 1e-9 and res["orthogonality_max_abs_relative"] < 1e-9
    assert abs(sum(v["share_of_cross_product"] for v in res["levels"].values()) - 1) < 1e-9


def test_near_duplicate_pairs_file() -> None:
    df = m10.build_pairs()
    key = {frozenset((a, b)): r for a, b, r in zip(df["leaf_a"], df["leaf_b"], df["relation"])}
    assert key[frozenset(("halo_effect", "horn_effect"))] == "counterpart"
    assert key[frozenset(("correspondence_bias", "fundamental_attribution_error"))] == "near_duplicate"
    assert key[frozenset(("consistency_bias", "commitment_consistency_effect"))] == "distinguished"
    assert key[frozenset(("prominence_effect", "salience_bias"))] == "near_duplicate"
    assert frozenset(("misattribution_of_affect", "misattribution")) not in key
    assert df["flagged_overlap"].sum() == (df["relation"].isin(["near_duplicate", "nested"])).sum() > 30
    on_disk = pd.read_csv(m10.PAIRS)
    assert len(on_disk) == len(df), "near_duplicate_pairs.csv is stale; rebuild with 10_leaf_analysis.py pairs"


def planted_world(n_emo: int = 40, seed: int = 11) -> dict:
    """A synthetic study with known structure: nested family, cluster and leaf intercepts,
    family-specific component slopes (valence with opposite signs across families, S without effect),
    leaf-specific slope deviations, identical leaf parameters within each group of flagged
    near-duplicate pairs, sensitivity weights that follow the planted slopes, and no effect of
    position, batch size or batch-mates."""
    leaves = m09.load_leaves(m09.taxonomy_path())
    ids = [x["leaf_id"] for x in leaves]
    fam_of = {x["leaf_id"]: x["family"] for x in leaves}
    clu_of = {x["leaf_id"]: x["family"] + "/" + x["cluster"] for x in leaves}
    fams = list(dict.fromkeys(fam_of.values()))
    rng = np.random.default_rng(seed)
    emos = [f"emo{i:02d}" for i in range(n_emo)]
    v = rng.normal(size=n_emo)
    c = 0.82 * v + math.sqrt(1 - 0.82 ** 2) * rng.normal(size=n_emo)
    raw = np.column_stack([v, rng.normal(size=n_emo), c, rng.normal(size=n_emo), rng.normal(size=n_emo)]) * 300
    comp = pd.DataFrame(np.clip(raw, -1000, 1000), index=emos, columns=rl.DIMS)
    Z = (comp - comp.mean()) / comp.std(ddof=0)
    slopes = {f: {"V": 120 if i % 2 == 0 else -120, "A": 80 if i < 6 else 0, "C": -60 if i % 3 == 0 else 0,
                  "U": 50 if i % 2 == 1 else 0, "S": 0} for i, f in enumerate(fams)}
    fam_int = {f: rng.normal(0, 120) for f in fams}
    clu_int = {cl: rng.normal(0, 80) for cl in dict.fromkeys(clu_of.values())}
    a = {lf: fam_int[fam_of[lf]] + clu_int[clu_of[lf]] + rng.normal(0, 100) for lf in ids}
    dev = {lf: {"V": rng.normal(0, 30), "A": rng.normal(0, 30)} for lf in ids}
    parent = {lf: lf for lf in ids}

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x
    pairs = pd.read_csv(m10.PAIRS)
    for r in pairs[pairs["flagged_overlap"]].itertuples():
        parent[root(r.leaf_b)] = root(r.leaf_a)
    for lf in ids:
        a[lf], dev[lf] = a[root(lf)], dev[root(lf)]
    eps = rng.normal(0, 25, size=(n_emo, len(ids)))
    truth = {}
    for i, e in enumerate(emos):
        for j, lf in enumerate(ids):
            f = fam_of[lf]
            val = a[lf] + sum((slopes[f][d] + dev[lf].get(d, 0.0)) * Z.loc[e, d] for d in rl.DIMS) + eps[i, j]
            truth[(e, lf)] = int(np.clip(round(val / 10) * 10, -900, 900))
    weights = {lf: {d: int(np.clip(round(0.6 * (slopes[fam_of[lf]][d] + dev[lf].get(d, 0.0))), -100, 100)) for d in rl.DIMS}
               for lf in ids}
    avg_slope = {d: float(np.mean([slopes[fam_of[lf]][d] + dev[lf].get(d, 0.0) for lf in ids])) for d in rl.DIMS}
    return {"emos": emos, "ids": ids, "fam_of": fam_of, "fams": fams, "comp": comp, "slopes": slopes, "truth": truth,
            "weights": weights, "avg_slope": avg_slope, "a": a}


def test_end_to_end_planted_structure() -> None:
    world = planted_world()
    base = setup_stage23("e2e", k=2, emos=world["emos"])
    T = pd.DataFrame({lf: [world["truth"][(e, lf)] for e in world["emos"]] for lf in world["ids"]}, index=world["emos"])
    fam = pd.DataFrame({f: T[[lf for lf in world["ids"] if world["fam_of"][lf] == f]].mean(axis=1) for f in world["fams"]})
    shutil.rmtree(base / "s22")
    s22 = write_stage22(base, world["emos"], comp=world["comp"], fam=fam)
    m09.CFG["components"]["stage22_outputs"] = str(s22)
    lab2id = {lf.replace("_", " ").capitalize(): lf for lf in world["ids"]}
    def jitter(e: str, d: str) -> int:                    # deterministic per term and component (threads share the fake)
        return int(hashlib.sha1(f"{e}|{d}".encode()).hexdigest()[:4], 16) % 21 - 10
    api = FakeAPI(fault_every=0, value_fn=lambda e, lab: world["truth"][(e, lab2id[lab])],
                  weight_fn=lambda lab: world["weights"][lab2id[lab]],
                  comp_fn=lambda e: {d: int(round((world["comp"].loc[e, d] + jitter(e, d) + 1000) / 2)) for d in DIMS},
                  call_noise=[-10, 0, 10], item_noise=[-20, -10, 0, 10, 20])
    install(api)
    m09.run(max_usd=50, only=None, reserve_usd=2.70)
    assert not eng.STOP.is_set(), eng.STOP_WHY[0]
    res = m10.run_analysis(base / "outputs", s22, base / "analysis", n_perm=300)
    E, L, M = len(world["emos"]), 241, m10.MEAN
    # a, b, c: the five-model mean is the main target; the retest runs per model and for the mean
    assert all(v["complete"] and v["shape"] == [E, L] for v in res["a_matrices"].values()) and M in res["a_matrices"]
    assert set(res["b_retest"]) == {M, "v41flash", "haiku", "luna", "muse", "glm"}
    for k, r in res["b_retest"].items():
        assert r["n_cells"] == E * 19 and r["n_emotions"] == E, (k, r["n_cells"])
        assert r["instrument"]["icc21"] > 0.95 and r["leaf_deviations"]["pearson_r"] > 0.8, (k, r["leaf_deviations"])
        c = r["conclusion"]
        assert c["pearson_r_coefficients"] > 0.9 and c["all_within_administration_1_ci"], (k, c["max_abs_delta"])
        assert all(abs(v["estimate"]) < 4 * v["se"] + 3 for v in c["difference_model"].values()), (k, c["difference_model"])
    assert "stated_integers" in res["b_retest"]["v41flash"]
    assert set(res["b_components_retest"]) == {M, "v41flash", "haiku", "luna", "muse", "glm"}
    assert all(v["overall"]["icc21"] > 0.99 for v in res["b_components_retest"].values())
    assert res["c_agreement"]["icc21"] > 0.9 and len(res["c_agreement"]["models"]) == 5
    # d: the leaf means reproduce the planted family scores; leaf deviations exceed the retest error
    for k in (M, "v41flash"):
        d = res["d_leaf_to_family"][k]
        assert d["r_leaf_mean_vs_stage22_family_all_cells"] > 0.95 and d["leaf_x_emotion_reliability"] > 0.8, (k, d)
    # e, main mixed model: common slopes equal the leaf average of the planted slopes; nested variance components
    for k in (M, "v41flash", "glm"):
        mm = res["e_main_model"][k]
        assert mm["converged"] and mm["complete_matrix"] and mm["n_cells"] == E * L
        assert abs(mm["emotion_means_ols_minus_gls_max_abs"]) < 1e-3, mm["emotion_means_ols_minus_gls_max_abs"]
        for dd in DIMS:
            est, planted = mm["fixed"][dd]["estimate"], world["avg_slope"][dd]
            assert abs(est - planted) < 6, (k, dd, est, planted)
            if abs(planted) > 15:
                assert mm["fixed"][dd]["p"] < 0.01 and mm["permutation_freedman_lane"][dd]["p"] < 0.01, (k, dd)
                sp = mm["spearman_partial"][dd]
                assert np.sign(sp["rho"]) == np.sign(planted) and (sp["p"] < 0.01 or dd in ("V", "C")), (k, dd, sp)
                rb = mm["rank_based"]["fixed"][dd]                     # V and C correlate .82: ranks lose power there
                assert np.sign(rb["estimate"]) == np.sign(planted) and rb["p"] < 0.01, (k, dd, rb)
        assert set(mm["variance"]) == {"residual", "emotion", "family", "cluster", "leaf"}
        assert abs(sum(mm["variance_share"].values()) - 1) < 1e-9
        nested = mm["variance"]["family"] + mm["variance"]["cluster"] + mm["variance"]["leaf"]
        a_var = float(np.var(list(world["a"].values()), ddof=1))
        assert 0.6 * a_var < nested < 1.5 * a_var and mm["variance"]["cluster"] > 0 and mm["variance"]["family"] > 0, \
            (k, mm["variance"], a_var)
    mmc = pd.read_csv(base / "analysis/tables/main_model_coefficients.csv")
    assert {"rank_based_p", "spearman_partial_rho", "freedman_lane_p"} <= set(mmc.columns) and set(mmc["target"]) >= {M, "v41flash"}
    vc = pd.read_csv(base / "analysis/tables/main_model_variance_components.csv")
    assert set(vc["level"]) == {"residual", "emotion", "family", "cluster", "leaf"}
    # e, RQ4: the planted family-specific slopes are recovered (signs of valence differ by family)
    for k in (M, "v41flash"):
        e = res["e_components"][k]
        sl = pd.read_csv(base / "analysis/tables/component_slopes_by_family.csv")
        sl = sl[sl["target"] == k]
        est = sl["beta_ols"].values * e["y_sd"]
        planted = np.array([world["slopes"][f][c] for f, c in zip(sl["family"], sl["component"])])
        assert np.corrcoef(est, planted)[0, 1] > 0.97, (k, np.corrcoef(est, planted)[0, 1])
        assert np.abs(est - planted).mean() < 20, np.abs(est - planted).mean()
        assert all(np.sign(world["slopes"][f]["V"]) == sg for f, sg in e["valence_slope_sign_by_family"].items())
        reml_est = sl["beta_reml"].values * e["y_sd"]
        assert np.corrcoef(reml_est, planted)[0, 1] > 0.97
        assert "cluster" in e["crossed_random_intercepts"]["variance"]
        assert e["cv_r2"]["five_components"] > e["cv_r2"]["valence_only"] + 0.05, e["cv_r2"]
        assert e["cv_r2"]["five_components_leaf_slopes"] > e["cv_r2"]["five_components"], e["cv_r2"]
        for c in ("V", "A", "C", "U"):
            assert e["permutation"][c]["p"] < 0.01, (k, c, e["permutation"][c])
        assert e["permutation"]["S"]["delta_r2_within"] < 0.003, e["permutation"]["S"]
        assert e["permutation"]["A+C+U+S beyond V"]["p"] < 0.01
        assert e["vif"]["V"] > 2 and e["vif"]["C"] > 2
    # f: planted near-duplicates agree more than random pairs from the same families
    f = res["f_near_duplicates"][M]
    assert f["r_leaf_deviation"]["flagged_overlap"]["mean_percentile"] > 0.85, f["r_leaf_deviation"]["flagged_overlap"]
    assert f["neg_mean_abs_diff"]["flagged_overlap"]["mean_percentile"] > 0.85, f["neg_mean_abs_diff"]["flagged_overlap"]
    assert f["r_leaf_deviation"]["flagged_overlap"]["wilcoxon_p_percentile_vs_0_5"] < 0.001
    # g: planted position, batch-size and context effects of zero are recovered; the call shift is found
    for k, g in res["g_randomisation"].items():
        for o in ("score", "within_cell_deviation"):
            for t, tv in g[o]["terms"].items():
                assert abs(tv["z"]) < 3.5, (k, o, t, tv)
            assert abs(g[o]["terms"]["position_c"]["estimate"]) < 1.5, (k, o, g[o]["terms"]["position_c"])
        assert ("ctx" in g["score"]["terms"]) == (k != "v41flash"), k          # the context needs k passes
    for k, g in res["g_randomisation"].items():     # planted call shift: variance 66.7
        assert 30 < g["call_shift"]["variance"] < 120, (k, g["call_shift"])
    assert all(v["icc11"] > 0.9 for v in res["g_within_cell_agreement"].values())
    lg = m10.load_stage23(base / "outputs")["glm"]["long"]
    lg["ecbss"] = lg["ecbss"] + 4 * (lg["position"] - lg["position"].mean())
    gp, _ = m10.section_g(lg)
    for o in ("score", "within_cell_deviation"):
        t = gp[o]["terms"]["position_c"]
        assert abs(t["estimate"] - 4) < 3 * t["se"] and t["ci95"][0] > 2, (o, t)
    # h: the analytical prediction from the planted weights converges with the direct scores
    h = res["h_analytical"]
    assert {M, f"{M}_pooled_inputs", "v41flash", "haiku", "luna", "muse", "glm"} <= set(h)
    for k in (M, "v41flash"):
        lv = h[k]["levels"]
        assert abs(sum(v["share_of_cross_product"] for v in lv.values()) - 1) < 1e-9 and h[k]["orthogonality_max_abs_relative"] < 1e-9
        assert lv["family"]["r"] > 0.7 and lv["emotion"]["r"] > 0.9 and h[k]["parts"]["leaf_x_emotion"]["r"] > 0.4, (k, lv)
    assert res["h_weights_agreement"]["by_component"]["all"]["icc21"] > 0.95
    assert (base / "analysis/results.md").exists() and (base / "analysis/leaf_results.json").exists()
    for p in (base / "analysis").rglob("*"):
        if p.is_file() and p.suffix in (".json", ".csv", ".md"):
            assert "primary" not in p.read_text().lower(), p


def test_smoke_analysis_offline() -> None:
    setup_stage23("smoke_an", k=5)
    install(FakeAPI())
    m09.smoke(0.25, 2.70, None)
    out = TMP / "smoke_an" / "analysis"
    r = m10.smoke_analysis(m09.SMOKE, m10.S22_OUT, out)          # real Stage 22 family scores, read only
    assert r["model"] == "v41flash" and r["a_matrix"] == [2, 241] and (out / "results_smoke.md").exists()
    assert "position_c" in r["g_randomisation"]["score"]["terms"] and r["retest_and_weights_rows"]["v41flash"]["weights"] == 37


TESTS = [test_randomisation_and_partition, test_retest_draw, test_no_primary_model, test_prompt_and_parse,
         test_readout_checks, test_sign_conditioned_matches_stage22_formula, test_plan, test_smoke_offline,
         test_run_resume_and_assemble, test_spend_cap, test_stage22_run_through_engine,
         test_reml_matches_statsmodels, test_agreement_matches_stage19, test_analytical_formula_and_levels,
         test_near_duplicate_pairs_file, test_smoke_analysis_offline, test_end_to_end_planted_structure]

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
